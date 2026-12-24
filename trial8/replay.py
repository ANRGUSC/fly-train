"""Offline replay of development scores and all accepted Adam state transitions."""
import csv, hashlib, json, sys, subprocess
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parent
STUDIES={'v2':'dng02_trial8','v3':'dng02_trial8_followup','v4':'dng02_trial8_expanded'}
VERSION=sys.argv[1] if __name__=='__main__' and len(sys.argv)>1 else 'v2'
sys.path.insert(0,str(ROOT/STUDIES[VERSION]/'src'))
from hard import exact
from score import observe, endpoint
from worker import decision, adam, seeded_batches
from design import models

def read(p):
    return json.loads(p.read_text())

def check(p,h):
    if hashlib.sha256(p.read_bytes()).hexdigest()!=h:
        raise ValueError(f'Hash mismatch in {p}')

def verify(version, directory):
    base=ROOT/directory
    p=base/f'preregistration.{version}.json'
    check(p,p.with_suffix('.sha256').read_text().split()[0])
    v=read(p)
    for name,mark in v['code'].items():
        check(base/name,mark)
    for name,mark in v['assets'].items():
        check(ROOT/'dng02_trial7_study/provenance'/name,mark)
    if 'channels_sha256' in v:
        check(base/'channels.json',v['channels_sha256'])
        check(base/'initial.json',v['initial_checkpoint_sha256'])
    check(base/'approval.json',v['approval_sha256'])
    check(base/'vision_reference.json',v['entry_reference'])
    manifest=ROOT/'dng02_trial7_design/development.json'
    check(manifest,v['development_sha256'])
    folds=read(manifest)['folds']
    ids=[i for f in folds for i in f['validation']]
    assert len(ids)==len(set(ids))==80 and len(folds)==4
    for f in folds:
        assert len(f['validation'])==20 and sorted(f['train']+f['validation'])==sorted(ids)
    print(version,'verified frozen files and four whole-texture folds')
    return folds

def replay_optimizer(d,folds):
    rows=[json.loads(s) for s in (d/'optimizer.jsonl').read_text().splitlines()]
    index={(r['prefix'],r['step']):r for r in rows}
    count=0
    for tag,(size,_,_) in models.items():
        schedule=list(folds)
        if (d/f'f0_M{tag}_terminal.json').exists():
            schedule.append(dict(id=0,train=sorted(t for f in folds for t in f['validation'])))
        for f in schedule:
            n=f['id']
            prefix=f'f{n}_M{tag}'
            x,m,v=[np.zeros(size) for _ in range(3)]
            j=0
            seeds=[1,3,5] if n else [1,3,5,7]
            passes=1 if VERSION=='v4' else len(seeds)
            total=passes*len(f['train'])//4
            for ep in range(1,passes+1):
                for batch in seeded_batches(f['train'],n,ep):
                    j+=1
                    seed=seeds[(j-1)%len(seeds)] if VERSION=='v4' else seeds[ep-1]
                    r=index[prefix,j]
                    assert r['textures']==batch and r['seed']==seed
                    np.testing.assert_allclose(r['gains'],np.exp(x))
                    x,m,v,norm,eta=adam(x,m,v,np.asarray(r['gradient']),j,total)
                    for label,z in [('theta',x),('m',m),('v',v),('post_update_gains',np.exp(x)),('norm',norm),('eta',eta)]:
                        np.testing.assert_allclose(r[label],z,rtol=1e-7,atol=1e-9)
                    count+=1
            np.testing.assert_allclose(read(d/f'{prefix}_terminal.json')['theta'],x)
    assert len(rows)==len(index)==count==read(d/'verified.json')['counts']['updates']
    return count

def replay(arm,folds):
    d=ROOT/'reference'/VERSION/arm
    steps=replay_optimizer(d,folds)
    axes=read(d/'axes.json')
    names=axes['conditions']
    left=np.array(axes['left'],dtype=bool)
    assert ('yaw_left' in names)==(arm=='primary')
    y=dict(np.load(ROOT/f'dng02_trial7_study/provenance/{arm}.npz'))
    assert list(y)==names[1:]
    seen=set()
    with np.load(d/'evaluation.npz') as data, (d/'analysis/scores.csv').open() as csv_file:
        for r in csv.DictReader(csv_file):
            model=r['model']
            epoch=1 if VERSION=='v4' else 3
            key='0' if model=='M0' else f'M{model}_epoch{epoch}' if model in models else model
            stems=[f"f{f['id']}_{key}_{i:02d}" for f in folds for i in range(5)]
            assert not seen.intersection(stems)
            seen.update(stems)
            def join(field):
                return np.concatenate([data[s+'__'+field] for s in stems])
            assert join('texture').tolist()==[i for f in folds for i in f['validation']]
            assert (join('seed')==7).all()
            sp=join('spikes')
            _,z=exact(sp,left,names)
            z['stable']=(z['valid_baseline']&z['valid_drift']&z['valid_recovery']&
                ~join('flagged_groups').any((1,2))&(join('vmin')>=-70.01).all(1)&(join('vmax')<=.01).all(1))
            a=torch.from_numpy(sp.reshape(-1,450,25).transpose(1,2,0)).float()
            z['calcium']=observe(a,torch.from_numpy(left))[1].numpy().reshape(80,len(names),2,450)
            metrics,_=endpoint(z,y,names)
            for k,val in metrics.items():
                if val is not None:
                    np.testing.assert_allclose(float(r[k]),val,rtol=1e-6,atol=1e-8,err_msg=f'{arm}/{model}/{k}')
            if model in models:
                print(arm,model,'paired yaw',metrics['yaw'],'bilateral',metrics['regressive'],'stable',metrics['stable'],'RMSE',round(metrics['mean_rmse'],6))
        assert len(data.files)==6*len(seen)
    assert len(seen)==read(d/'verified.json')['counts']['batches']
    assert decision(read(d/'cv.json'),arm)==read(d/'selection.json')
    print(arm,steps,'optimizer updates and',len(seen),'evaluation batches verified')

if __name__=='__main__':
    if not __debug__: raise SystemExit('Run without Python optimization')
    torch.set_num_threads(1)
    if len(sys.argv)==1:
        for version in STUDIES:
            subprocess.run([sys.executable,__file__,version],check=True)
    else:
        folds=verify(VERSION,STUDIES[VERSION])
        for arm in ('secondary','primary'):
            if (ROOT/'reference'/VERSION/arm/'verified.json').is_file():
                replay(arm,folds)
