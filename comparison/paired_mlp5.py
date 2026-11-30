"""Compare undamped N-R PF and TSAC on identical held-out cases."""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from DataGen.generate import sdk_workdir, sha256
from enhance_physics import PowerFlow
from topology_batch import solve_batch
from topology_full import HIDDEN_WIDTHS, POLICIES
from topology_model import TopologyCorrector
from paired_stats import summarize


def run_nr(system, cases_dir, meta_path, states_path, tail_arg, work):
    """Pass only test states to the server's C++ driver, in metadata order."""
    result = work / (meta_path.stem + "_nr.csv")
    binary = ROOT / "DataGen" / "nr_compare"
    with result.open("wb") as out, subprocess.Popen(
        ["tail", "-n", tail_arg, states_path], stdout=subprocess.PIPE
    ) as states:
        try:
            subprocess.run([binary, str(system), cases_dir, meta_path], stdin=states.stdout,
                           stdout=out, cwd=sdk_workdir(), check=True)
        finally:
            states.stdout.close()
        if states.wait():
            raise RuntimeError(f"Could not read all states from {states_path}")
    return pd.read_csv(result)


@torch.no_grad()
def tsac_divergence(folder, system, payload, policy):
    bus = np.loadtxt(folder / "bus.csv", delimiter=",", skiprows=1, ndmin=2)
    y = np.zeros((system, system), dtype=np.complex128)
    with (folder / "ybus.csv").open() as stream:
        for row in csv.DictReader(stream):
            if int(row["topology"]) == 0:
                y[int(row["i"]), int(row["j"])] = complex(float(row["g"]), float(row["b"]))
    pf = PowerFlow(bus, torch.from_numpy(y)).cuda()
    admittance = torch.from_numpy(y).cuda()
    model = TopologyCorrector(inner=policy["inner"], hidden=HIDDEN_WIDTHS[system]).cuda().eval()
    model.load_state_dict(payload["model"])
    data = np.loadtxt(folder / "nr_divergence.csv", delimiter=",", skiprows=1).reshape(100, system, 8)
    if not (data[:, :, 0] == np.arange(100)[:, None]).all() or not (data[:, :, 1] == np.arange(system)).all():
        raise ValueError("Divergence sample IDs or bus ordering are invalid")
    records = []
    for offset in range(0, 100, 32):
        batch = torch.from_numpy(data[offset:offset+32]).cuda()
        spec = batch[:, :, 2:4]
        torch.cuda.synchronize()
        start = time.perf_counter()
        state, _, steps = solve_batch(model, pf, pf.pack(batch[:, :, 4:6]), pf.pack(spec),
                                     policy["steps"], 1e-4, policy["memory"])
        full = pf.unpack(state)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        voltage = torch.polar(full[:, :, 1], full[:, :, 0])
        power = voltage * (voltage @ admittance.T).conj()
        error = torch.cat((power.real[:, pf.non] - spec[:, pf.non, 0],
                           power.imag[:, pf.pq] - spec[:, pf.pq, 1]), dim=1).abs().amax(1)
        for i, (residual, calls) in enumerate(zip(error.tolist(), steps.tolist()), start=offset):
            records.append(dict(sample=i, suite="divergence", residual=residual,
                                seconds=elapsed / len(batch), steps_used=calls))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=int, choices=POLICIES, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "Data")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "Results")
    parser.add_argument("--cases", type=Path, default=ROOT / "DataGen" / "cases")
    parser.add_argument("--divergence-only", action="store_true")
    args = parser.parse_args()
    n = args.system
    folder = args.data_root.resolve() / f"IEEE_{n}"
    trained = args.run_dir.resolve() / "RJMNC" / f"IEEE_{n}"
    checkpoint = trained / "model_best.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    policy = dict(POLICIES[n])
    scope = "divergence" if args.divergence_only else "all"
    out = args.run_dir.resolve() / "comparison" / f"IEEE_{n}" / scope
    out.mkdir(parents=True, exist_ok=True)
    expected = {("divergence", i) for i in range(100)}
    nr, tsac = [], []
    torch.set_num_threads(1)

    with tempfile.TemporaryDirectory(dir=out) as temp:
        work = Path(temp)
        if not args.divergence_only:
            # Reuse the synchronized timings and measured residuals from the regular test phase.
            protocol = json.loads((trained / "test_protocol.json").read_text())
            if (protocol["checkpoint_sha256"] != sha256(checkpoint)
                    or protocol["meta_sha256"] != sha256(folder / "meta.csv")
                    or protocol["epoch"] != payload["epoch"] or protocol["system"] != n):
                raise ValueError("Test results and checkpoint or dataset do not match")
            policy = protocol["policy"]
            meta = pd.read_csv(folder / "meta.csv")
            test = meta[meta.split == "test"]
            counts = test.groupby(["test_suite", "region"]).size().to_dict()
            required = {("grid", "ID"): 2000, ("grid", "OOD"): 2000,
                        ("n1", "ID"): 100, ("n1", "OOD"): 100}
            if counts != required or not test.index.equals(meta.tail(4200).index):
                raise ValueError("Expected the 4,000 grid and 200 N-1 cases at the end of the dataset")
            expected.update(zip(test.test_suite, test["sample"]))
            regular = pd.read_csv(trained / "test_cases.csv")
            if (len(regular) != 4200 or not regular.selected_epoch.eq(payload["epoch"]).all()
                    or not regular.max_corrections.eq(policy["steps"]).all()):
                raise ValueError("Complete the test phase with the checkpoint selected for this run")
            regular["seconds"] = regular.batch_seconds / regular.batch_size
            regular = regular.rename(columns={"test_suite": "suite", "iterations": "steps_used"})
            tsac.append(regular[["sample", "suite", "residual", "seconds", "steps_used"]])
            nr.append(run_nr(n, args.cases.resolve(), folder / "meta.csv", folder / "state.csv",
                             str(4200 * n), work))

        div_meta = work / "divergence.csv"
        with div_meta.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["sample","topology","operating_point","split","region","initialization",
                             "reference_residual","test_suite","outage"])
            for i in range(100):
                writer.writerow([i, 0, i, "test", "ID", "perturbed_reference", "", "divergence", -1])
        nr.append(run_nr(n, args.cases.resolve(), div_meta, folder / "nr_divergence.csv", "+2", work))
        tsac.append(tsac_divergence(folder, n, payload, policy))
        nr_rows, tsac_rows = pd.concat(nr, ignore_index=True), pd.concat(tsac, ignore_index=True)
        summary = summarize(n, nr_rows, tsac_rows, expected, payload["epoch"], policy["steps"])
        for name, frame in [("nr_cases", nr_rows), ("tsac_cases", tsac_rows), ("summary", summary)]:
            path = work / f"{name}.csv"
            frame.to_csv(path, index=False)
            path.replace(out / path.name)
    print(out / "summary.csv")


if __name__ == "__main__":
    main()
