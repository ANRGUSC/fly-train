"""Precompute only the development releases for the currently verified arm."""
import concurrent.futures as cf
import multiprocessing as mp
import os, sys, json, time
from pathlib import Path
sys.path.insert(0,str(Path('worker.pyz').resolve()))
import numpy as np
import torch
from engine import write,sha
from visual import Vision,digest

def precompute(tid):
    start=time.monotonic()
    dest=cache/f'{tid}.npz'
    meta=dest.with_suffix('.json')
    receipt=out/meta.name
    if not (dest.is_file() and meta.is_file()):
        rec=vision.make(tid,conditions,dest)
        rec['elapsed_s']=time.monotonic()-start
        write(meta,rec)
    rec=json.loads(meta.read_text())
    if receipt.exists():
        old=json.loads(receipt.read_text())
        assert all(rec[k]==old[k] for k in ('texture','bitmap','release')),tid
    else:
        write(receipt,rec)
    assert rec['texture']==tid and list(rec['release'])==conditions
    with np.load(dest) as z:
        assert list(z.files)==conditions and all(digest(z[k])==rec['release'][k] for k in z.files)
        prior=original[str(tid)]
        assert prior['bitmap']==rec['bitmap']
        for key,mark in prior['release'].items():
            assert digest((10+z[key]).clip(0,150))==mark
    print(tid,round(time.monotonic()-start,3),flush=True)
    return rec['bitmap']

if __name__=='__main__':
    original=json.loads(Path("vision_reference.json").read_text())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    arm=json.loads(Path('development_plan.json').read_text())['arm']
    assert arm in ('primary','secondary')
    folds=json.loads(Path('development.json').read_text())['folds']
    ids=[tid for fold in folds for tid in fold['validation']]
    assert len(set(ids))==len(ids)==80
    conditions=['static']+np.load(arm+'.npz').files
    assert (arm=='primary')==any('yaw' in c for c in conditions)
    cache=Path('cache_'+arm)
    out=Path('results')/arm
    for p in (cache,out):p.mkdir(exist_ok=True,parents=True)
    vision=Vision(Path.cwd())
    with cf.ProcessPoolExecutor(min(10,max(1,len(os.sched_getaffinity(0))-1)),mp_context=mp.get_context('fork')) as pool:
        hashes=list(pool.map(precompute,ids))
    assert len(set(hashes))==80
    print('verified',arm,len(hashes),flush=True)
