"""Run validation-only fixed-gate selection and the frozen 2x2 TSAC ablation."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from enhance_data import read_dataset
from enhance_physics import PowerFlow
from topology_model import TopologyCorrector
from topology_full import HIDDEN_WIDTHS, POLICIES
from ablation_solver import solve_variant

GRID = [(rho, mu) for rho in (.05, .10, .15, .20, .25, .30)
        for mu in (0.0, .2, .4, .6, .8)]
VARIANTS = {
    'A_FPC': (False, False),
    'B_no_SM': (True, False),
    'C_no_NG': (False, True),
    'D_TSAC': (True, True),
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fixed_gate(model, rho, mu):
    eps = 1e-12
    pr = min(max((rho - .03) / .27, eps), 1 - eps)
    pm = min(max(mu / .8, eps), 1 - eps)
    layer = model.gate[-1]
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.copy_(torch.tensor([math.log(pr / (1-pr)), math.log(pm / (1-pm))],
                                      device=layer.bias.device, dtype=layer.bias.dtype))


def model_for(system, checkpoint, device, inner):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = TopologyCorrector(inner=inner, hidden=HIDDEN_WIDTHS[system]).double().to(device)
    model.load_state_dict(payload['model'])
    model.eval()
    return model


def rows_for(meta, topology, split):
    return [i for i, m in enumerate(meta) if m['split'] == split]


def run_cases(model, bus, ys, meta, arrays, indices, steps, memory, batch_size,
              tol, use_secant, rho_mu=None):
    records = []
    top_by_id = {int(t['topology']): t for t in ys['topology_rows']}
    grouped = {}
    for i in indices:
        grouped.setdefault(int(meta[i]['topology']), []).append(i)
    for tid, ids in grouped.items():
        pf = PowerFlow(bus, ys[tid]).to('cuda')
        for start in range(0, len(ids), batch_size):
            chunk = ids[start:start+batch_size]
            initial = pf.pack(arrays['initial'][chunk].cuda())
            spec = pf.pack(arrays['spec'][chunk].cuda())
            if rho_mu is not None:
                fixed_gate(model, *rho_mu)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            state, residual, calls, evals = solve_variant(model, pf, initial, spec,
                steps=steps, tol=tol, memory=memory, use_secant=use_secant)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            for j, i in enumerate(chunk):
                m = meta[i]
                topo = top_by_id[tid]
                records.append({
                    'sample': int(m['sample']), 'topology': tid,
                    'grid_type': 'Grid' if topo['partition'] == 'base' else 'N-1',
                    'region': m['region'], 'split': m['split'],
                    'success': int(torch.isfinite(residual[j]) and residual[j] <= tol),
                    'residual': float(residual[j]), 'outer_iterations': int(calls[j]),
                    'residual_evaluations': int(evals[j]),
                    'batch_seconds_per_case': elapsed / len(chunk),
                    'rho': '' if rho_mu is None else rho_mu[0],
                    'mu': '' if rho_mu is None else rho_mu[1],
                })
    return records


def summarize(records):
    finite = [r for r in records if math.isfinite(r['residual'])]
    def one(part):
        if not part:
            return {'n': 0}
        res = [r['residual'] for r in part if math.isfinite(r['residual'])]
        return {
            'n': len(part), 'success': sum(r['success'] for r in part),
            'success_rate': sum(r['success'] for r in part) / len(part),
            'residual_median': statistics.median(res) if res else None,
            'residual_p95': float(np.percentile(res, 95)) if res else None,
            'residual_max': max(res) if res else None,
            'iterations_mean': statistics.mean(r['outer_iterations'] for r in part),
            'iterations_median': statistics.median(r['outer_iterations'] for r in part),
            'residual_evals_mean': statistics.mean(r['residual_evaluations'] for r in part),
            'seconds_per_case_mean': statistics.mean(r['batch_seconds_per_case'] for r in part),
            'nonfinite': len(part) - len(res),
        }
    groups = {'all': one(records)}
    for grid_type in ('Grid', 'N-1'):
        for region in sorted({r['region'] for r in records}):
            groups[f'{grid_type}_{region}'] = one([r for r in records if r['grid_type'] == grid_type and r['region'] == region])
    return groups


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--system', type=int, choices=POLICIES, required=True)
    p.add_argument('--data', type=Path, default=ROOT/'Data')
    p.add_argument('--run-dir', type=Path, default=ROOT/'Results')
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--selection-per-topology', type=int, default=0,
                   help='Deterministic validation subsample size per topology; 0 uses all validation cases.')
    p.add_argument('--phase', choices=('select', 'test'), required=True)
    args = p.parse_args()
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda')
    system = args.system
    out = args.run_dir / 'ablation' / f'IEEE_{system}'
    out.mkdir(parents=True, exist_ok=True)
    bus, topology, ys, meta, arrays = read_dataset(args.data, system)
    ys['topology_rows'] = topology
    val_ids = rows_for(meta, topology, 'val')
    test_ids = rows_for(meta, topology, 'test')
    total_val_ids = len(val_ids)
    if args.phase == 'select' and args.selection_per_topology > 0:
        by_topology = {}
        for i in val_ids:
            by_topology.setdefault(int(meta[i]['topology']), []).append(i)
        val_ids = []
        for tid in sorted(by_topology):
            group = by_topology[tid]
            picks = np.linspace(0, len(group)-1, min(args.selection_per_topology, len(group)), dtype=int)
            val_ids.extend(group[j] for j in picks)
    policy = POLICIES[system]
    steps, memory, tol = policy['steps'], policy['memory'], 1e-4
    inner = policy['inner']
    checkpoint = args.run_dir / 'RJMNC' / f'IEEE_{system}' / 'model_best.pt'
    run_meta = {'system': system, 'policy': policy, 'tol': tol, 'checkpoint': str(checkpoint),
                'checkpoint_sha256': sha(checkpoint), 'data_complete': json.loads((Path(args.data)/f'IEEE_{system}'/'COMPLETE.json').read_text()),
                'validation_cases_total': total_val_ids, 'validation_cases_used': len(val_ids),
                'selection_per_topology': args.selection_per_topology,
                'test_cases': len(test_ids),
                'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
                'batch_size': args.batch_size, 'variants': {k: {'gate': v[0], 'secant': v[1]} for k,v in VARIANTS.items()}}
    if args.phase == 'select':
        model = model_for(system, checkpoint, device, inner)
        scores = []
        for rho, mu in GRID:
            records = run_cases(model, bus, ys, meta, arrays, val_ids, steps, memory,
                                args.batch_size, tol, False, (rho, mu))
            s = summarize(records)['all']
            row = {'rho': rho, 'mu': mu, **s}
            scores.append(row)
            print(json.dumps({'event':'grid_candidate', **row}), flush=True)
        # Primary criterion: validation success rate. Tie breaks: iterations then wall time.
        best = sorted(scores, key=lambda x: (-x['success_rate'], x['iterations_median'], x['seconds_per_case_mean'], x['rho'], x['mu']))[0]
        run_meta.update({'selection_split':'val', 'selection_metric':'max success rate, then min median outer iterations, then min runtime', 'fixed_gate_candidates':scores, 'selected_rho':best['rho'], 'selected_mu':best['mu']})
        (out/'fixed_gate_selection.json').write_text(json.dumps(run_meta, indent=2))
        return
    selection = json.loads((out/'fixed_gate_selection.json').read_text())
    if selection['checkpoint_sha256'] != run_meta['checkpoint_sha256'] or selection['policy'] != policy:
        raise ValueError('Run the selection phase with the current checkpoint and solver settings')
    rho_mu = (selection['selected_rho'], selection['selected_mu'])
    summaries = {}
    for name, (use_gate, use_secant) in VARIANTS.items():
        model = model_for(system, checkpoint, device, inner)
        chosen = None if use_gate else rho_mu
        rows = run_cases(model, bus, ys, meta, arrays, test_ids, steps, memory,
                         args.batch_size, tol, use_secant, chosen)
        # For learned gate variants, run_cases leaves the trained gates intact.
        write_csv(out/f'{name}_test_cases.csv', rows)
        summary = summarize(rows)
        summaries[name] = summary
        (out/f'{name}_summary.json').write_text(json.dumps({'variant':name,'gate':use_gate,'secant':use_secant,
            'fixed_gate':None if chosen is None else {'rho':chosen[0],'mu':chosen[1]},
            'checkpoint':str(checkpoint),'checkpoint_sha256':run_meta['checkpoint_sha256'],'policy':policy,
            'test_cases':len(rows),'metrics':summary}, indent=2))
        print(json.dumps({'event':'variant_complete','system':system,'variant':name,'metrics':summary}, ensure_ascii=False), flush=True)
    report = {'run':run_meta,'fixed_gate':{'rho':rho_mu[0],'mu':rho_mu[1]},'variants':summaries}
    (out/'ablation_summary.json').write_text(json.dumps(report, indent=2))
    # Compact machine-readable table, one row per method and test stratum.
    flat=[]
    for name, groups in summaries.items():
        for group, values in groups.items(): flat.append({'system':system,'variant':name,'group':group,**values})
    write_csv(out/'ablation_summary.csv', flat)


if __name__ == '__main__':
    main()
