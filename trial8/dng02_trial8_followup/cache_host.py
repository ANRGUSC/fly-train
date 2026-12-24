"""Build lossless, per-texture development archives on the host. No model fitting."""
import json,sys,hashlib,time,os,shutil,concurrent.futures as cf
from pathlib import Path
import numpy as np
import torch,zlib
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'src'))
from visual import Vision,digest
from engine import prepared
assets=here.parent/'dng02_trial7_study/provenance'
manifest=here.parent/'dng02_trial7_design/development.json'
def read(f):return json.loads(f.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
root=here/'development_cache'
ids=[tid for fold in read(manifest)['folds'] for tid in fold['validation']]
def init():
    global v,conditions,ix,back,prior
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    reg=read(here/'preregistration.v3.json')
    assert sha(manifest)==reg['development_sha256'] and len(set(ids))==len(ids)==80
    assert sha(here/'vision_reference.json')==reg['entry_reference']
    assert sha(here/'src/visual.py')==reg['code']['src/visual.py']
    assert sha(here/'src/trial7_inputs.py')==reg['code']['src/trial7_inputs.py']
    assert all(sha(assets/k)==h for k,h in reg['assets'].items())
    prior=read(here/'vision_reference.json')
    v=Vision(assets)
    conditions=['static']+np.load(assets/'primary.npz').files
    _,ix,back=np.unique(v.data['eye'].astype('int64')*1000000+v.data['src'],return_index=True,return_inverse=True)
    assert len(ix)==8848
    root.mkdir(exist_ok=True)
def make(tid):
    assert tid in ids
    start=time.monotonic()
    out=root/f'{tid}.z'
    mark=root/f'{tid}.json'
    if mark.exists() and out.exists() and sha(out)==read(mark)['sha256']:return tid,'cached'
    assert shutil.disk_usage(root).free>5*1024**3
    dest=root/f'{tid}.npz'
    rec=v.make(tid,conditions,dest)
    t0=time.monotonic()
    rec['elapsed_s']=t0-start
    old=here/f'primary/results/primary/{tid}.json'
    if old.exists():
        check=read(old)
        assert all(rec[k]==check[k] for k in ['texture','bitmap','release']),tid
    ref=prior[str(tid)]
    assert ref['bitmap']==rec['bitmap']
    # Store one common prefix and one column for each distinct eye/source.
    prev=out.with_suffix('.partialz')
    with np.load(dest) as z,prev.open('wb') as f:
        for i,c in enumerate(conditions):
            data=z[c]
            if c in ref['release']:assert digest((10+data).clip(0,150))==ref['release'][c]
            if not i:head=data[:150]
            start_at=150 if i else 0
            a=np.ascontiguousarray(data[start_at:,ix].T)
            encoded=np.diff(a.view('<u4'),axis=1,prepend=np.zeros((len(ix),1),dtype='<u4')).astype('<u4')
            raw=encoded.view('B').reshape(-1,4).T.copy().tobytes()
            b=zlib.compress(raw,1)
            f.write(len(b).to_bytes(4,'little'));f.write(b)
            val=np.frombuffer(zlib.decompress(b),'B').reshape(4,-1).T.copy().view('<u4').reshape(a.shape).cumsum(1,dtype='<u4').view('<f4').T[:,back]
            if i:val=np.vstack([head,val])
            assert digest(val)==rec['release'][c]
    dest.unlink()
    prev.replace(out)
    tmp=mark.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(sha256=sha(out),meta=rec),sort_keys=False))
    tmp.replace(mark)
    return tid,round(t0-start,1),round(time.monotonic()-start,1),out.stat().st_size
if __name__=='__main__':
    import multiprocessing as mp
    limit=int(sys.argv[1]); jobs=int(sys.argv[2])
    with cf.ProcessPoolExecutor(jobs,initializer=init,mp_context=mp.get_context('spawn')) as ex:
        for r in ex.map(make,ids[:limit]):print(r,flush=True)
