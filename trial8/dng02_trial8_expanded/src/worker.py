"""Approved experiment, development jobs only. Each checkpoint is an atomic restart point."""
import sys, time, os, json, math, argparse, traceback
from pathlib import Path
import numpy as np
import torch
from engine import Experiment, log, setup, write, save, sha
from score import endpoint, stats
from design import models
from physiology import ablate,parameters

def combine(blocks):
    return {key:np.concatenate([p[key] for p in blocks],axis=0) for key in blocks[0]}

def seeded_batches(ids,fold,epoch):
    rng=np.random.Generator(np.random.PCG64(2026122000+100*fold+epoch))
    return rng.permutation(ids).reshape(-1,4).tolist()

def adam(theta,m,v,grad,j,total):
    norm=float(np.linalg.norm(grad))
    grad=grad/max(1.,norm)
    eta=.006+.027*(1+math.cos(math.pi*(j-1)/(total-1)))
    m=.9*m+.1*grad
    v=.999*v+.001*grad**2
    u=theta-eta*(m/(1-.9**j))/(np.sqrt(v/(1-.999**j))+1.e-8)
    theta=np.clip(u,-math.log(2),math.log(2))
    return theta,m,v,norm,eta

def score_batches(exp,ids,seed,theta,mode,prefix):
    results=[];loss=[]; rows=[]
    for first in range(0,len(ids),4):
        guard()
        start=first//4
        dest=exp.out/f'{prefix}_{start:02d}.npz'
        meta=dest.with_suffix('.json')
        batch=ids[first:first+4]
        if meta.exists():
            record=json.loads(meta.read_text())
            assert record['digest']==sha(dest) and record['seed']==seed and record['textures']==batch
            assert record["alpha"]==exp.alpha and record["offset"]==exp.offset
            assert record['gains']==np.exp(theta).tolist() and record['mode']==mode
            z=dict(np.load(dest))
        else:
            record,z,_=exp.evaluate(batch,seed,theta,mode)
            record.update(digest=save(dest,**z),prefix=prefix)
            write(meta,record)
            log(record)
        results.append(z)
        rows.append(record)
        loss.append(record['loss'])
    allz=combine(results)
    report,detail=endpoint(allz,exp.target,exp.names)
    report.update(loss=float(np.mean(loss)),gains=np.exp(theta).tolist(),prefix=prefix)
    save(exp.out/f'{prefix}_metrics.npz',**detail)
    write(exp.out/f'{prefix}_summary.json',report)
    return report,allz

def fit(exp,fold,key,steps=None):
    family,alpha,offset=models[key]
    exp.configure(alpha,offset)
    n=fold['id'];ids=fold['train']; prefix=f'f{n}_M{key}'
    seeds=[1,3,5] if n else [1,3,5,7]
    total=len(ids)//4
    theta=np.zeros(family);m=theta.copy();v=m.copy()
    j=0;logparams=[]
    for j,batch in enumerate(seeded_batches(ids,n,1),1):
        seed=seeds[(j-1)%len(seeds)]
        file=exp.out/f'{prefix}_step{j:03d}.json'
        if file.exists():
            old=json.loads(file.read_text())
            assert old['textures']==batch and old['seed']==seed and old['gains']==np.exp(theta).tolist()
            theta,m,v=[np.array(old[k]) for k in ('theta','m','v')]
            assert old['trace_sha256']==sha(file.with_suffix('.npz'))
        else:
            guard()
            r,z,grad=exp.evaluate(batch,seed,theta,train=True)
            theta,m,v,norm,eta=adam(theta,m,v,grad,j,total)
            mark=save(file.with_suffix('.npz'),texture=z['texture'],spikes=z['spikes'],effects=z['effects'],
                      calcium=z['calcium'],drift=z['drift'],recovery=z['recovery'],stable=z['stable'])
            old=dict(**r,arm=exp.arm,prefix=prefix,step=j,eta=eta,gradient=grad.tolist(),
                    norm=norm,theta=theta.tolist(),m=m.tolist(),v=v.tolist(),trace_sha256=mark,
                    post_update_gains=np.exp(theta).tolist())
            write(file,old);log(old)
        logparams.append(theta.copy())
        if steps and j>=steps:return theta
    occupancy=(abs(np.array(logparams))>=math.log(2)-.01).mean(0)
    write(exp.out/f'{prefix}_terminal.json',dict(steps=j,fold=n,family=family,theta=theta.tolist(),
        physical=parameters(theta),gains=np.exp(theta).tolist(),bound_fraction=occupancy.tolist(),flag=(occupancy>=.25).tolist()))
    return theta

def sensitivity(exp,fold,theta,key):
    dest=exp.out/f'f{fold["id"]}_M{key}_sensitivity.json'
    if dest.exists():return
    batch=seeded_batches(fold['train'],fold['id'],1)[0]
    cols=[]
    def probe(t,number):
        path=exp.out/f'f{fold["id"]}_M{key}_probe{number:02d}.json'
        if path.exists():
            record=json.loads(path.read_text())
            assert record['texture']==batch and record['theta']==t.tolist()
            assert record['digest']==sha(path.with_suffix('.npz'))
            with np.load(path.with_suffix('.npz')) as z:return z['values']
        guard()
        _,o,_=exp.evaluate(batch,1,t)
        vals=np.r_[o['effects'][:,1:].ravel()/.5,o['calcium'][:,1:,:,175:275].ravel()/.1]
        assert np.isfinite(vals).all()
        mark=save(path.with_suffix('.npz'),values=vals)
        write(path,dict(digest=mark,texture=batch,theta=t.tolist(),seed=1))
        return vals
    center=probe(theta,0)
    for j in range(len(theta)):
        t=theta.copy()
        t[j]+=.01 if theta[j]+.01<=np.log(2) else -.01
        cols.append((probe(t,j+1)-center)/(t[j]-theta[j]))
    signals=np.array(cols,dtype='float64')
    norms=np.linalg.norm(signals,axis=1)
    sv=np.linalg.svd(signals/np.maximum(norms[:,None],1e-20),compute_uv=False)
    write(dest,dict(texture=batch,singular_values=sv.tolist(),norms=norms.tolist(),
          condition_number=float(sv[0]/sv[-1]) if sv[-1]>0 else None,flag=bool(sv[-1]<=0 or sv[0]>100*sv[-1])))

def decision(scores,arm):
    valid=[key for key in models if scores[key]['stable']==80]
    selected=None
    if valid:
        best=min(valid,key=lambda k:scores[k]['loss'])
        top=scores[best]
        def competitive(z):
            return (z['loss']<=top['loss']+top['se'] and z['regressive']>=top['regressive'] and
                (arm=='secondary' or z['yaw']>=top['yaw']) and z['mean_rmse']<=top['mean_rmse'])
        selected=min((k for k in valid if competitive(scores[k])),key=lambda k:(models[k][0],scores[k]['loss'],k))
    eligible=selected is not None
    if eligible and arm=='primary':
        z=scores[selected]
        eligible=(z['yaw']>=72 and z['regressive']>=64 and z['mean_rmse']<=.90*scores['original']['mean_rmse']
           and z['mean_rmse']<min(scores['december']['mean_rmse'],z['constant_zero'],z['constant_training']))
    return dict(selected=selected,eligible=bool(eligible),arm=arm)

def cv(exp,folds):
    byfamily={};thetas={}
    batch=seeded_batches(folds[0]['train'],1,1)[0]
    first=None
    for seed in [1,3]:
        guard()
        record,z,_=exp.evaluate(batch,seed,np.zeros(0))
        if first is None:first=z['spikes'].copy()
        else:assert np.array_equal(first,z['spikes'])
    write(exp.out/'seeds.json',dict(identical_spikes=True,seeds=[1,3],textures=batch))
    for key in ('original','december','0','E'):
        learner=key in models
        mode=key if key in ('original','december') else 'fit'
        metrics=[];oof=[];thetas[key]=[]
        for fold in folds:
            n=fold['id']
            theta=fit(exp,fold,key) if learner else np.zeros(0)
            thetas[key].append(theta)
            prefix=f'f{n}_M{key}_epoch1' if learner else f'f{n}_{key}'
            r,z=score_batches(exp,fold['validation'],7,theta,mode,prefix)
            metrics.append(r)
            oof.append({k:z[k] for k in ('calcium','stable','yaw','regression','flagged_count','valid_recovery','valid_drift','valid_baseline','saturated','effects') if k in z})
            if learner:sensitivity(exp,fold,theta,key)
        pooled=combine(oof);score,desc=endpoint(pooled,exp.target,exp.names)
        losses=[m['loss'] for m in metrics]
        score.update(loss=float(np.mean(losses)),se=float(np.std(losses,ddof=1)/2),folds=metrics,
            avg_groups_static=float(pooled['flagged_count'][:,0].mean()),
            max_groups_static=int(pooled['flagged_count'][:,0].max()),recovery=int(pooled['valid_recovery'].sum()),
            unsaturated=int((~pooled['saturated'].any(1)).sum()),rates=pooled['effects'].mean(0).tolist())
        byfamily[key]=score
        save(exp.out/f'cv_{key}.npz',**desc)
        write(exp.out/'cv.json',byfamily)
        log(dict(stage='cv',family=key,summary={k:v for k,v in score.items() if k!='folds'}))
    choice=decision(byfamily,exp.arm)
    # Reset mechanism groups, collapse class specificity, then restore all multipliers to unity.
    for key in ['E']:
        size,a,b=models[key]
        for fold,t in zip(folds,thetas[key]):
            for idx in range(6):
                u=ablate(t,idx)
                exp.configure(a,b)
                score_batches(exp,fold['validation'],7,u,'fit',f'f{fold["id"]}_M{key}_reset{idx}')
    write(exp.out/'selection.json',choice)
    if choice['eligible']:
        theta=fit(exp,dict(id=0,train=sorted(exp.allowed)),choice['selected'])
        write(exp.out/'final.json',dict(**choice,theta=theta.tolist(),gains=np.exp(theta).tolist(),alpha=exp.alpha,offset=exp.offset))
    return choice

def guard():
    if time.time()+180>=deadline:
        raise TimeoutError('Budget guard. Preserve progress and stop before test.')

def main():
    global deadline
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--textures',type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads(args.plan.read_text())
    manifest=json.loads(args.textures.read_text())
    assert set(manifest)=={'folds','development_groups','movies'}
    ids=[x for z in manifest['development_groups'] for x in z]
    assert len(ids)==len(set(ids))==80
    for f in manifest['folds']:
        assert sorted(f['train']+f['validation'])==sorted(ids) and len(f['train'])==60
    assert sorted(t for f in manifest['folds'] for t in f['validation'])==sorted(ids)
    arm=cfg['arm'];stage=cfg['stage']
    assert arm in ['primary','secondary'] and stage in ['feasibility','cv']
    if arm=='primary':assert cfg['secondary_decision_sha256']
    deadline=min(time.time()+cfg['seconds'],float(os.environ['FB7_STOP_UTC']))
    guard()
    env=setup()
    assert any(x in env['gpu'] for x in ('A100','H100','L4','T4'))
    write(Path('results')/f'{arm}_{stage}_environment.json',dict(**env,plan=cfg,start=time.time(),deadline=deadline))
    e=Experiment(Path.cwd(),arm,ids)
    report=e.preflight()
    log(dict(device=report))
    write(e.out/'axes.json',dict(conditions=e.names,probe=e.solver.probes,
        dn=e.solver.g['dn'].tolist(),left=e.solver.g['left'].tolist()))
    assert stage=='cv'
    log(cv(e,manifest['folds']))

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        Path('results').mkdir(exist_ok=True)
        log(dict(failure=type(exc).__name__,message=str(exc),stack=traceback.format_exc()))
        raise
