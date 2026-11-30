"""Train and evaluate the five-layer TSAC gate on the four benchmark systems."""
import argparse,copy,csv,gc,hashlib,json,math,random,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
from enhance_data import read_dataset
from topology_full import HIDDEN_WIDTHS, POLICIES

def write(p,x):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False));t.replace(p)

class Task:
    def __init__(self,a):
        self.a=a
        bus,ts,ys,meta,arr=read_dataset(a.data_root,a.system)
        self.meta=meta;self.arr=arr;self.bus=bus;self.y=ys[0].cuda()
        if a.phase=='test':self.test_arrays=arr;self.topologies=ts;self.ys=ys
        self.ids={s:np.array([i for i,m in enumerate(meta) if m['split']==s]) for s in ('train','val')}
        expected={14:(10000,500),118:(10000,500),300:(15000,1000),1354:(40000,5000)}
        assert tuple(len(self.ids[s]) for s in ('train','val'))==expected[a.system]
        complete=json.loads((Path(a.data_root)/f'IEEE_{a.system}'/'COMPLETE.json').read_text())
        if complete['version'] != 'strict10_grid20_n1_200_manuscript':
            raise ValueError('Generate the release dataset with DataGen/generate.py')
        assert all(meta[i]['topology']=='0' and meta[i]['region']=='ID' for ids in self.ids.values() for i in ids)
        self.method=a.method;self.dtype=torch.float64
        if a.method=='RJMNC':
            from enhance_physics import PowerFlow
            from topology_model import TopologyCorrector
            from topology_full import loss
            self.pf=PowerFlow(bus,self.y.cpu()).cuda();self.model=TopologyCorrector(hidden=HIDDEN_WIDTHS[a.system]).cuda();self.native_loss=loss
            self.opt=torch.optim.Adam(self.model.parameters(),lr=.003);self.scheduler=None
        # Move only train/validation tensors to GPU; held-out test never enters selection.
        self.tensors={s:{k:arr[k][ids].to(device='cuda',dtype=self.dtype) for k in arr} for s,ids in self.ids.items()}
        del self.arr,arr
        if a.method=='RJMNC':
            gen=torch.Generator(device='cuda').manual_seed(81051)
            ref=self.pf.pack(self.tensors['val']['label'])
            scale=10**torch.empty(len(ref),1,device='cuda',dtype=self.dtype).uniform_(-4,-1.3,generator=gen)
            self.vx=ref+torch.randn(ref.shape,device='cuda',dtype=self.dtype,generator=gen)*scale
        self.initial=copy.deepcopy(self.model.state_dict())
        self.initial_opt=copy.deepcopy(self.opt.state_dict())

    def objective(self,split,ix):
        d={k:v[ix] for k,v in self.tensors[split].items()};s,x,ref=d['spec'],d['initial'],d['label']
        if self.method=='RJMNC':
            r=self.pf.pack(ref)
            if split=='val':z=self.vx[ix]
            else:
                scale=10**torch.empty(len(r),1,device='cuda',dtype=self.dtype).uniform_(-4,-1.3)
                z=r+torch.randn_like(r)*scale
            return self.native_loss(self.model,self.pf,z,self.pf.pack(s))
    def step(self,ix):
        self.opt.zero_grad(set_to_none=True);v=self.objective('train',ix)
        if not torch.isfinite(v):raise RuntimeError('Nonfinite training objective')
        v.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):raise RuntimeError('Nonfinite gradients')
        if self.method!='GIN':torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
        self.opt.step();return v.item()

def probe(t,out):
    total=torch.cuda.get_device_properties(0).total_memory;rows=[];n=len(t.ids['train']);size=1
    while size<=min(n,4096):
        t.model.load_state_dict(t.initial);t.opt.load_state_dict(t.initial_opt);t.model.train();gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        try:
            ix=torch.arange(size,device='cuda');t.step(ix);torch.cuda.synchronize();start=time.perf_counter()
            for _ in range(3):t.step(ix)
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            peak=torch.cuda.max_memory_reserved();row=dict(batch_size=size,samples_per_second=3*size/seconds,peak_reserved_bytes=peak,peak_allocated_bytes=torch.cuda.max_memory_allocated(),safe=peak<.85*total)
            rows.append(row);print(json.dumps(row),flush=True)
            write(out/'probe_progress.json',rows)
            if not row['safe']:break
        except torch.cuda.OutOfMemoryError:
            rows.append(dict(batch_size=size,oom=True));t.opt.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();break
        size*=2
    safe=[r for r in rows if r.get('safe')]
    if not safe:raise RuntimeError('No batch fits with 15 percent memory reserve')
    fastest=max(r['samples_per_second'] for r in safe)
    selected=min((r for r in safe if r['samples_per_second']>=.95*fastest),key=lambda r:r['batch_size'])
    result=dict(method=t.method,system=t.a.system,device=torch.cuda.get_device_name(),total_memory=total,search_cap=min(n,4096),selection='smallest batch within 95% of peak measured throughput and reserved memory below 85%; maximum tested is not claimed as absolute hardware limit',selected_batch=selected['batch_size'],max_safe_tested_batch=max(r['batch_size'] for r in safe),rows=rows)
    write(out/'benchmark.json',result)

def train(t,out,a):
    benchmark=json.loads((out/'benchmark.json').read_text());bs=benchmark['selected_batch'];patience=15 if a.method=='RJMNC' else 8
    protocol=dict(method=a.method,system=a.system,data_root=a.data_root,version='strict10_grid20_n1_200_manuscript',max_epochs=a.epochs,patience=patience,batch_size=bs,train_count=len(t.ids['train']),val_count=len(t.ids['val']),early_stop_metric='validation native objective',min_delta=a.min_delta,precision=str(t.dtype),seed=42,meta_sha256=hashlib.sha256((Path(a.data_root)/f'IEEE_{a.system}'/'meta.csv').read_bytes()).hexdigest())
    source=ROOT
    protocol['architecture']=[7]+[m.out_features for m in t.model.gate if isinstance(m,torch.nn.Linear)]
    protocol['parameter_count']=sum(p.numel() for p in t.model.parameters())
    protocol['max_corrections']=POLICIES[a.system]['steps']
    protocol['source_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.py')}
    protocol['runner_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if getattr(a,'retune_batch',False):protocol['campaign']=a.campaign
    protocol['data_state_sha256']=json.loads((Path(a.data_root)/'DATASET_RULES.json').read_text())['systems'][str(a.system)]['state_sha256']
    write(out/'protocol.json',protocol)
    best=math.inf;bad=0;history=[];start=time.monotonic();prior=0.;timed_out=False
    if (out/'model_last.pt').exists():
        ck=torch.load(out/'model_last.pt',weights_only=False)
        allowed={'max_epochs','runner_sha256','min_delta'}
        if getattr(a,'retune_batch',False):allowed.update(('batch_size','campaign'))
        assert {k:v for k,v in ck['protocol'].items() if k not in allowed}=={k:v for k,v in protocol.items() if k not in allowed}
        t.model.load_state_dict(ck['model']);t.opt.load_state_dict(ck['optimizer']);history=ck['history'];best=ck['best'];bad=ck['bad']
        if t.scheduler:t.scheduler.load_state_dict(ck['scheduler'])
        torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
        prior=ck.get('training_seconds',sum(r['seconds'] for r in history))
        if getattr(a,'retune_batch',False) and ck['protocol'].get('campaign')!=a.campaign:bad=0
    def elapsed():return prior+time.monotonic()-start
    # A freshly initialized model is a valid fallback if an epoch cannot finish.
    if not (out/'model_best.pt').exists():
        t.model.eval();vl=0.
        with torch.no_grad():
            for ix in torch.arange(len(t.ids['val']),device='cuda').split(bs):vl+=t.objective('val',ix).item()*len(ix)
        best=vl/len(t.ids['val'])
        if not math.isfinite(best):raise RuntimeError('Nonfinite initial validation')
        torch.save(dict(model=t.model.state_dict(),epoch=0,validation_loss=best,protocol=protocol),out/'model_best.pt')
    for ep in range(len(history)+1,a.epochs+1):
        if bad>=patience:break
        if (not a.no_time_budget) and elapsed()>=10800:timed_out=True;break
        begin=time.time();t.model.train();value=0.;order=torch.randperm(len(t.ids['train']),device='cuda')
        for ix in order.split(bs):
            if (not a.no_time_budget) and elapsed()>=10800:timed_out=True;break
            value+=t.step(ix)*len(ix)
        if timed_out:break
        t.model.eval();validation=0.
        with torch.no_grad():
            for ix in torch.arange(len(t.ids['val']),device='cuda').split(bs):
                if (not a.no_time_budget) and elapsed()>=10800:timed_out=True;break
                validation+=t.objective('val',ix).item()*len(ix)
        if timed_out:break
        validation/=len(t.ids['val'])
        if not math.isfinite(validation):raise RuntimeError('Nonfinite validation objective')
        if validation<best-a.min_delta:
            best=validation;bad=0
            best_tmp=out/'model_best.tmp';torch.save(dict(model=t.model.state_dict(),epoch=ep,validation_loss=best,protocol=protocol),best_tmp);best_tmp.replace(out/'model_best.pt')
        else:bad+=1
        if t.scheduler:
            if a.method in ('TGN','GIN'):t.scheduler.step(validation)
            else:t.scheduler.step()
        row=dict(epoch=ep,train_loss=value/len(order),validation_loss=validation,bad_epochs=bad,seconds=time.time()-begin,batch_size=bs,samples_visited=len(order));history.append(row)
        tmp=out/'model_last.tmp';torch.save(dict(model=t.model.state_dict(),optimizer=t.opt.state_dict(),scheduler=t.scheduler.state_dict() if t.scheduler else None,protocol=protocol,history=history,best=best,bad=bad,training_seconds=elapsed(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),tmp);tmp.replace(out/'model_last.pt')
        write(out/'training_progress.json',history);print(json.dumps(row),flush=True)
    write(out/'training.json',dict(protocol=protocol,epochs=history,best_validation_loss=best,stop_reason='time_budget' if timed_out else ('patience' if bad>=patience else 'max_epochs'),training_seconds=elapsed()))
    with (out/'history.csv').open('w',newline='') as f:
        if history:
            w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)

def evaluate(t,out,a):
    ck=torch.load(out/'model_best.pt',map_location='cuda',weights_only=False);t.model.load_state_dict(ck['model']);t.model.eval()
    from enhance_physics import PowerFlow
    from topology_batch import solve_batch
    if a.max_corrections is not None and (a.method!='RJMNC' or a.max_corrections<1):raise ValueError('Positive correction cap requires RJMNC')
    policy=dict(POLICIES[a.system]) if a.method=='RJMNC' else None
    if a.max_corrections is not None:policy['steps']=a.max_corrections
    bs=getattr(a,'eval_batch',None) or min(json.loads((out/'benchmark.json').read_text())['selected_batch'],32 if a.method=='RJMNC' else 256)
    identity_path = out / 'test_protocol.json'
    case_dir = Path(a.data_root) / f'IEEE_{a.system}'
    identity = dict(system=a.system, epoch=ck['epoch'], policy=policy, batch_size=bs,
                    checkpoint_sha256=hashlib.sha256((out/'model_best.pt').read_bytes()).hexdigest(),
                    meta_sha256=hashlib.sha256((case_dir/'meta.csv').read_bytes()).hexdigest())
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError('These test results use different inputs or settings. Use a separate run directory.')
    elif (out/'test_cases.csv').exists() or (out/'test_summary.json').exists():
        raise ValueError('Existing test results have no matching protocol. Use a separate run directory.')
    else:
        write(identity_path, identity)
    if (out/'test_summary.json').exists():return
    path=out/'test_cases.csv';done=set();records=[]
    if path.exists():
        records=list(csv.DictReader(path.open()));done={int(r['sample']) for r in records}
    start=time.time();non=np.where(t.bus[:,1]!=3)[0];pq=np.where(t.bus[:,1]==1)[0]
    for topo in t.topologies:
        tid=int(topo['topology']);ids=[i for i,m in enumerate(t.meta) if m['split']=='test' and int(m['topology'])==tid and i not in done]
        if not ids:continue
        yd=t.ys[tid].cuda()
        if a.method=='RJMNC':
            pf=PowerFlow(t.bus,t.ys[tid]).cuda();t.model.inner=policy['inner']
        for offset in range(0,len(ids),bs):
            ii=ids[offset:offset+bs];d={k:v[ii].cuda().to(t.dtype) for k,v in t.test_arrays.items()};s,x,ref=d['spec'],d['initial'],d['label']
            torch.cuda.synchronize();begin=time.perf_counter()
            with torch.no_grad():
                if a.method=='RJMNC':
                    state,_,calls=solve_batch(t.model,pf,pf.pack(x),pf.pack(s),policy['steps'],1e-4,policy['memory']);full=pf.unpack(state);va,vm=full[:,:,0],full[:,:,1]
            torch.cuda.synchronize();seconds=time.perf_counter()-begin
            # All methods scored with original double-precision specified powers/Ybus.
            exact_s=t.test_arrays['spec'][ii].cuda();exact_ref=t.test_arrays['label'][ii].cuda()
            vc=torch.polar(vm.double(),va.double());power=vc*(vc@yd.T).conj()
            residual=torch.cat([power.real[:,non]-exact_s[:,non,0],power.imag[:,pq]-exact_s[:,pq,1]],1).abs().amax(1)
            ae=torch.atan2(torch.sin(va.double()-exact_ref[:,:,0]),torch.cos(va.double()-exact_ref[:,:,0])).abs();ve=(vm.double()-exact_ref[:,:,1]).abs()
            new=[]
            for k,idx in enumerate(ii):
                r={**t.meta[idx], 'method':a.method,'system':a.system,'selected_epoch':ck['epoch'],'residual':residual[k].item(),'success':int(torch.isfinite(residual[k]) and residual[k]<=1e-4),'voltage_max':ve[k].max().item(),'angle_max':ae[k].max().item(),'batch_seconds':seconds,'batch_size':len(ii)};new.append(r)
                if a.method=='RJMNC':r['iterations']=calls[k].item();r['max_corrections']=policy['steps']
            exists=path.exists()
            with path.open('a',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(new[0]));
                if not exists:w.writeheader()
                w.writerows(new)
            records.extend(new);write(out/'test_progress.json',dict(completed=len(records),total=4200,seconds=time.time()-start))
        print(json.dumps(dict(event='topology_tested',topology=tid,completed=len(records))),flush=True)
    assert len(records)==4200 and len({int(r['sample']) for r in records})==4200
    groups={}
    for suite in ('grid','n1'):
        for region in ('ID','OOD'):
            rows=[r for r in records if r['test_suite']==suite and r['region']==region]
            groups[suite+'/'+region]=dict(samples=len(rows),success=sum(int(r['success']) for r in rows),success_rate=sum(int(r['success']) for r in rows)/len(rows))
    write(out/'test_summary.json',dict(method=a.method,system=a.system,selected_epoch=ck['epoch'],threshold=1e-4,policy=policy,groups=groups,seconds_this_run=time.time()-start))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['RJMNC'], default='RJMNC')
    p.add_argument('--system', type=int, choices=POLICIES, required=True)
    p.add_argument('--phase', choices=['probe', 'train', 'test'], required=True)
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--data-root', default=str(ROOT/'Data'))
    p.add_argument('--run-dir', default=str(ROOT/'Results'))
    p.add_argument('--no-time-budget', action='store_true')
    p.add_argument('--min-delta', type=float, default=1e-5)
    p.add_argument('--force-train', action='store_true')
    p.add_argument('--max-corrections', type=int)
    p.add_argument('--eval-batch', type=int, default=32)
    a = p.parse_args()
    torch.set_num_threads(8);torch.manual_seed(42);np.random.seed(42);random.seed(42)
    out=Path(a.run_dir)/a.method/f'IEEE_{a.system}';out.mkdir(parents=True,exist_ok=True)
    t=Task(a)
    if a.phase=='probe':probe(t,out)
    elif a.phase=='test':evaluate(t,out,a)
    elif a.force_train or not (out/'training.json').exists():train(t,out,a)
if __name__=='__main__':main()

