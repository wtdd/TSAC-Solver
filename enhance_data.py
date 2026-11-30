"""Read AC networks, case metadata, starting voltages, and reference solutions."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch

def read_dataset(root,system):
    p=Path(root)/f'IEEE_{system}'
    complete=json.loads((p/'COMPLETE.json').read_text())
    if complete['n1_test'] != 200 or complete['base_test'] != 4000:
        raise ValueError(f'{p}: expected 4,000 base-grid cases and 200 N-1 cases')
    bus=np.loadtxt(p/'bus.csv',delimiter=',',skiprows=1,ndmin=2)
    with (p/'meta.csv').open() as f:meta=list(csv.DictReader(f))
    groups = Counter((row['test_suite'], row['region']) for row in meta if row['split'] == 'test')
    if groups != {('grid', 'ID'): 2000, ('grid', 'OOD'): 2000,
                  ('n1', 'ID'): 100, ('n1', 'OOD'): 100}:
        raise ValueError(f'{p}: unexpected held-out case counts: {groups}')
    with (p/'topology.csv').open() as f:topology=list(csv.DictReader(f))
    raw=np.loadtxt(p/'state.csv',delimiter=',',skiprows=1,ndmin=2)
    n=len(bus); count=len(meta)
    assert count==complete['samples'] and len(raw)==n*count
    raw=raw.reshape(count,n,8)
    assert np.array_equal(raw[:,:,0],np.arange(count)[:,None]+np.zeros((1,n)))
    assert np.array_equal(raw[:,:,1],np.arange(n)[None,:]+np.zeros((count,1)))
    arrays={k:torch.from_numpy(raw[:,:,cols].copy()) for k,cols in [('spec',[2,3]),('initial',[4,5]),('label',[6,7])]}
    yrows=np.loadtxt(p/'ybus.csv',delimiter=',',skiprows=1,ndmin=2)
    ys={}
    for t in topology:
        tid=int(t['topology']);r=yrows[yrows[:,0]==tid]
        y=np.zeros((n,n),dtype=np.complex128);y[r[:,1].astype(int),r[:,2].astype(int)]=r[:,3]+1j*r[:,4];ys[tid]=torch.from_numpy(y)
    assert len({m['operating_point'] for m in meta})==len(meta),'Operating-point split leakage'
    for m in meta:
        t=topology[int(m['topology'])]
        assert t['partition']=='base' or m['split']==t['partition']
    return bus,topology,ys,meta,arrays
