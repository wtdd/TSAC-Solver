"""Verify reference voltages and dataset splits with an independent PYPOWER admittance matrix."""
import argparse,csv,json,hashlib,itertools,collections
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from pypower.makeYbus import makeYbus

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--system',type=int,required=True);a=ap.parse_args()
    p=Path(a.root)/f'IEEE_{a.system}';info=json.loads((p/'COMPLETE.json').read_text());n=a.system
    if info['version'] != 'strict10_grid20_n1_200_manuscript' or info['n1_test'] != 200:
        raise ValueError('Expected the 200-outage release dataset')
    b=np.loadtxt(p/'bus.csv',delimiter=',',skiprows=1,ndmin=2);e=np.loadtxt(p/'branch.csv',delimiter=',',skiprows=1,ndmin=2)
    yr=np.loadtxt(p/'ybus.csv',delimiter=',',skiprows=1,ndmin=2)
    meta=list(csv.DictReader((p/'meta.csv').open()));ts=list(csv.DictReader((p/'topology.csv').open()))
    assert len(meta)==info['samples'] and len(b)==n
    assert len({m['operating_point'] for m in meta})==len(meta)
    assert len({m['problem_hash'] for m in meta})==len(meta)
    bus=np.zeros((n,13));bus[:,0:2]=b[:,0:2];bus[:,4:6]=b[:,6:8]
    branch=np.zeros((len(e),13));branch[:,0:2]=e[:,1:3];branch[:,2:5]=e[:,3:6];branch[:,8:11]=e[:,6:9]
    matrices={};max_y=0.
    for t in ts:
        tid=int(t['topology']);outage=int(t['outage']);br=branch.copy()
        if outage>=0:br[outage,10]=0
        live=br[:,10]!=0;f=br[live,0].astype(int);to=br[live,1].astype(int)
        adjacency=csr_matrix((np.ones(len(f)*2),(np.r_[f,to],np.r_[to,f])),shape=(n,n))
        assert connected_components(adjacency,directed=False,return_labels=False)==1
        actual,_,_=makeYbus(100,bus,br);matrices[tid]=actual
        rows=yr[yr[:,0]==tid];stored=csr_matrix((rows[:,3]+1j*rows[:,4],(rows[:,1].astype(int),rows[:,2].astype(int))),shape=(n,n))
        diff=(actual-stored).data;err=float(np.max(np.abs(diff),initial=0));max_y=max(max_y,err);assert err<1e-10
    counts=collections.Counter((m['split'],m['test_suite'],m['region']) for m in meta)
    assert counts['train','base','ID']==info['train'] and counts['val','base','ID']==info['val']
    assert counts['test','grid','ID']==counts['test','grid','OOD']==info['base_test']//2
    if info['n1_test'] != 200 or any(counts['test','n1',group] != 100 for group in ('ID','OOD')):
        raise ValueError('Expected 200 N-1 cases per system (100 ID and 100 OOD)')
    cells=collections.Counter((int(m['grid_x']),int(m['grid_pq'])) for m in meta if m['test_suite']=='grid')
    assert len(cells)==info['grid_bins']**2 and set(cells.values())=={info['grid_per_cell']}
    non=np.where(b[:,1]!=3)[0];pq=np.where(b[:,1]==1)[0];slack=np.where(b[:,1]==3)[0];pv=np.where(b[:,1]==2)[0]
    pc=non[np.abs(b[non,2])>1e-12];qc=pq[np.abs(b[pq,3])>1e-12]
    max_r=0.;seen=set();offset=0;regions=collections.Counter();max_dp=0.;max_x=0.
    with (p/'state.csv').open() as stream:
        next(stream)
        while True:
            lines=list(itertools.islice(stream,64*n))
            if not lines:break
            raw=np.loadtxt(lines,delimiter=',',ndmin=2)
            assert len(raw)%n==0;raw=raw.reshape(-1,n,8);end=offset+len(raw)
            assert np.array_equal(raw[:,:,0],np.arange(offset,end)[:,None]+np.zeros((1,n)))
            assert np.array_equal(raw[:,:,1],np.arange(n)[None,:]+np.zeros((len(raw),1)))
            assert np.isfinite(raw).all()
            pp,qq,a0,v0,at,vt=[raw[:,:,i] for i in range(2,8)]
            rel=np.concatenate(((pp[:,pc]-b[pc,2])/np.abs(b[pc,2]),(qq[:,qc]-b[qc,3])/np.abs(b[qc,3])),axis=1)
            d=np.abs(rel).max(-1);ps=rel[np.arange(len(raw)),np.abs(rel).argmax(-1)]/.1
            xd=np.concatenate(((a0[:,non]-at[:,non])/.1,(v0[:,pq]-vt[:,pq])/.1),axis=1)
            xs=xd[np.arange(len(raw)),np.abs(xd).argmax(-1)]
            assert np.allclose(vt[:,pv],b[pv,4],atol=1e-13,rtol=0) and np.allclose(v0[:,pv],b[pv,4],atol=1e-13,rtol=0)
            assert np.allclose(at[:,slack],b[slack,5],atol=1e-13,rtol=0) and np.allclose(a0[:,slack],b[slack,5],atol=1e-13,rtol=0)
            assert np.allclose(vt[:,slack],b[slack,4],atol=1e-13,rtol=0) and np.allclose(v0[:,slack],b[slack,4],atol=1e-13,rtol=0)
            tids=np.array([int(m['topology']) for m in meta[offset:end]])
            for tid in np.unique(tids):
                ix=np.where(tids==tid)[0];u=vt[ix]*np.exp(1j*at[ix]);s=u*np.conj((matrices[tid]@u.T).T)
                rr=max(np.max(np.abs(pp[ix][:,non]-s.real[:,non])),np.max(np.abs(qq[ix][:,pq]-s.imag[:,pq])))
                max_r=max(max_r,float(rr));assert rr<=1e-8,(tid,offset,rr)
            for j,m in enumerate(meta[offset:end]):
                actual='OOD' if d[j]>.1 else 'ID';assert d[j]<=.2+1e-12 and actual==m['region']
                assert abs(d[j]-float(m['d_infty']))<1e-12 and abs(ps[j]-float(m['pq_signed']))<1e-10
                assert abs(xs[j]-float(m['x_signed']))<1e-10
                if m['split'] in ('train','val'):assert tids[j]==0 and actual=='ID'
                if m['test_suite']=='grid':
                    assert tids[j]==0 and float(m['x_low'])<=xs[j]<=float(m['x_high'])
                    assert float(m['pq_low'])<=ps[j]<=float(m['pq_high'])
                if m['test_suite']=='n1':assert tids[j]>0
                assert float(m['reference_residual'])<=1e-10
                h=hashlib.sha256(str(tids[j]).encode()+pp[j].tobytes()+qq[j].tobytes()).digest()
                assert h not in seen;seen.add(h);regions[actual]+=1
            max_dp=max(max_dp,float(d.max()));max_x=max(max_x,float(np.abs(xs).max()));offset=end
            if offset%4096==0:print(json.dumps({'system':n,'checked':offset,'total':len(meta)}),flush=True)
    assert offset==len(meta)
    result=dict(system=n,version=info['version'],samples=offset,all_reference_samples_checked=True,max_reference_residual=max_r,
                max_ybus_difference=max_y,all_topologies_connected=True,unique_problems=len(seen),grid_cells=len(cells),
                strict_regions=dict(regions),counts={'/'.join(k):v for k,v in counts.items()},max_injection_relative=max_dp,
                max_x_score=max_x,n1_unique_outages=len({m['outage'] for m in meta if m['test_suite']=='n1'}),reference_library='independent PYPOWER makeYbus',q_limits_enforced=False)
    (p/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
