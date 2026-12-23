"""Post-hoc physical input audit. No training, yaw-withheld worker access, or test inputs."""
from pathlib import Path
import sys,os,json,numpy as np,pandas as pd,torch
from dispatch import read,old,here,design
sys.path.insert(0,str(here/'src'))
from visual import Vision,digest
from trial7_inputs import bitmap
from concurrent.futures import ProcessPoolExecutor

def init():
    global v,groups,proj
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    v=Vision(old/'provenance')
    g=dict(np.load(old/'provenance/graph.npz'))
    names=pd.read_csv(here.parent/'data/flywire783/fly_neurons_real.csv.gz')
    assert np.array_equal(names.root_id,g['root'])
    idx=g['entry']
    typ=names.primary_type.iloc[idx].to_numpy()
    sides=names.side.iloc[idx].to_numpy()
    groups={}
    for name in sorted(set(typ)):
        for side in ('left','right'):
            groups[name+'|'+side]=(typ==name)&(sides==side)
    proj={}
    for kind in ('H2','LPi14','LPi09'):
        for side in ('left','right'):
            dest=np.flatnonzero((names.primary_type==kind)&(names.side==side))
            take=np.isin(g['post'],dest)
            for sign in (1,-1):
                mask=take&(g['w']*sign>0)
                proj[(kind+'|'+side,sign)]=np.bincount(g['pre'][mask],weights=abs(g['w'][mask]),minlength=len(names))[idx]/len(dest)
def one(tid):
    out=here/'primary/visual'
    path=out/f'{tid}.csv'
    if path.exists():return
    r=read(here/'primary/results/primary'/f'{tid}.json')
    tex=bitmap(tid)
    assert digest(tex)==r['bitmap']
    flat=np.r_[np.float32(.5),tex.ravel()]
    rows=[]
    for name in ['static','yaw_left','yaw_right','regressive']:
        g=v.grid(name)
        movie=flat[np.concatenate([np.repeat(g[:,:1],150,axis=1),g,np.repeat(g[:,-1:],150,axis=1)],axis=1)]
        with torch.inference_mode():
            raw=v.update(torch.tensor(movie),v.grey,raw=True).numpy()
        assert raw.shape==(450,11822)
        match=digest(raw)==r['release'][name]
        if name=='static':initial=raw[:150].copy()
        else:assert np.array_equal(initial,raw[:150])
        for b in (5,10):
            release=np.clip(raw+b,0,150)
            base=release[25:125].mean(0,dtype=np.float64)
            diff=release[175:275].mean(0,dtype=np.float64)-base
            for label,m in groups.items():
                rows.append([tid,name,match,b,label,'entry',base[m].mean(),diff[m].mean()])
            for (label,s),w in proj.items():
                rows.append([tid,name,match,b,label,'exc' if s==1 else 'inh',base@w,diff@w])
    df=pd.DataFrame(rows,columns=['texture','condition','exact','offset','type','mode','premotion','delta'])
    df.to_csv(path.with_suffix('.part'),index=False)
    path.with_suffix('.part').replace(path)
    print(tid,bool(df.exact.all()),flush=True)
if __name__=='__main__':
    ids=[i for f in read(design/'development.json')['folds'] for i in f['validation']]
    assert len(set(ids))==80
    out=here/'primary/visual';out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3,initializer=init) as pool:
        list(pool.map(one,ids))
    t=pd.concat([pd.read_csv(out/f'{i}.csv') for i in ids])
    u=t.pivot(index=['texture','offset','type','mode'],columns='condition',values='delta')
    for c in ['yaw_left','yaw_right','regressive']:u[c]-=u.static
    u['contrast']=u.yaw_right-u.yaw_left
    u['positive']=u.contrast>0
    u.groupby(['offset','type','mode']).mean().to_csv(out/'adjusted.csv')
    print('Exact SHA matches',int(t.groupby(['texture','condition']).exact.first().sum()),'of',len(ids)*4)
