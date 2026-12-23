"""Verify saved out-of-fold results offline. No locked movies or labels are loaded."""
from pathlib import Path
from dispatch import PIN,here,old,sha,read,design,atomic,enc
import sys,json
import numpy as np
sys.path.insert(0,str(here/'src'))
from hard import exact
from worker import seeded_batches,adam,decision
from design import models
from physiology import ablate,parameters
from score import endpoint

def close(x,y):np.testing.assert_allclose(x,y,rtol=1.e-7,atol=2.e-9)

def collect(arm):
    assert arm in ['secondary','primary']
    home=here/arm
    assert sha(here/'preregistration.v4.json')==PIN
    v=read(here/'preregistration.v4.json')
    for k,h in v['code'].items():assert sha(here/k)==h,k
    assert sha(design/'development.json')==v['development_sha256']
    assert sha(home/'release.json')==read(home/'latest.json')['release']
    p=home/'results'/arm
    assert (home/'cv.exit').read_text().strip()=='0'
    assert read(home/'latest.json')['exit']==0 and not read(home/'latest.json')['backlog']
    axes=read(p/'axes.json')
    left=np.array(axes['left'],bool)
    names=axes['conditions']
    graph=np.load(old/'provenance/graph.npz')
    assert np.array_equal(axes['dn'],graph['dn']) and np.array_equal(left,graph['left'])
    env=read(home/'results'/f'{arm}_cv_environment.json')
    assert env['plan']['arm']==arm
    if arm=='primary':
        assert env['plan']['secondary_decision_sha256']==sha(here/'secondary/results/secondary/selection.json')
    assert names[0]=='static' and (arm=='primary')==('yaw_left' in names)
    y=dict(np.load(old/'provenance'/f'{arm}.npz'))
    assert names==['static']+list(y)
    folds=read(design/'development.json')['folds']
    ids=[tid for fold in folds for tid in fold['validation']]
    assert len(set(ids))==len(ids)==80
    assert read(p/'seeds.json')['identical_spikes']
    d=read(p/'device_checks.json')
    assert d['legacy_total']==6248 and d['legacy_different']==0
    assert len(set(read(p/f'{tid}.json')['bitmap'] for tid in ids))==80
    ct={'updates':0,'batches':0}
    def batch(stem,group,seed,mode,theta,a,b,train=False):
        meta=read(p/(stem+'.json'))
        f=p/(stem+'.npz')
        assert sha(f)==meta.get('digest',meta.get('trace_sha256')),stem
        assert meta['textures']==group and meta['seed']==seed and meta['mode']==mode
        close(np.exp(theta),meta['gains'])
        assert meta['alpha']==a and meta['offset']==b and np.isfinite(meta['loss'])
        close(sum(meta['terms'].values()),meta['loss'])
        if arm=='secondary':assert meta['metrics']['yaw'] is None and 'yaw_diff' not in meta['terms']
        with np.load(f) as data:
            assert data['texture'].tolist()==group
            assert np.isfinite(data['calcium']).all()
            hz,flags=exact(data['spikes'],left,names)
            close(hz,data['effects'])
            if not train:
                bad=data['saturated'].any(1)
                assert np.array_equal(bad,(data['flagged_count']>0).any(1))
                assert np.array_equal(data['flagged_count'],np.unpackbits(data['flagged_groups'],axis=-1).sum(-1))
                flags['stable']=(~bad)&flags['valid_baseline']&flags['valid_drift']&flags['valid_recovery']&(data['vmin']>=-70.01).all(1)&(data['vmax']<=.01).all(1)
                for k,t in flags.items():assert np.array_equal(t,data[k]),(stem,k)
                assert np.all(data['seed']==seed)
                flags['calcium']=data['calcium']
                ct['batches']+=1
            else:ct['updates']+=1
            for k,flag in [('yaw','yaw'),('regressive','regression')]:
                if flag in flags:assert int(flags[flag].sum())==meta['metrics'][k]
        return meta,flags
    def fit(key,fold):
        n=fold['id'];pref=f'f{n}_M{key}'
        size,a,b=models[key]
        x,m,vv=[np.zeros(size) for i in range(3)]
        j=0
        seeds=[1,3,5] if n else [1,3,5,7]
        for j,group in enumerate(seeded_batches(fold['train'],n,1),1):
            seed=seeds[(j-1)%len(seeds)]
            meta,_=batch(f'{pref}_step{j:03}',group,seed,'fit',x,a,b,True)
            assert meta['step']==j and meta['prefix']==pref
            x,m,vv,norm,eta=adam(x,m,vv,np.asarray(meta['gradient']),j,15 if n else 20)
            for arr,label in [(x,'theta'),(m,'m'),(vv,'v'),(norm,'norm'),(eta,'eta'),(np.exp(x),'post_update_gains')]:close(arr,meta[label])
            assert np.isfinite(x).all() and np.all(abs(x)<=np.log(2)+1e-12)
        close(x,read(p/(pref+'_terminal.json'))['theta'])
        if n:
            info=read(p/(pref+'_sensitivity.json'))
            assert info['texture']==seeded_batches(fold['train'],n,1)[0]
            values=[]
            for j in range(21):
                path=p/f'{pref}_probe{j:02d}.json'
                record=read(path)
                assert record['digest']==sha(path.with_suffix('.npz')) and record['seed']==1
                t=x.copy()
                if j:t[j-1]+=.01 if x[j-1]+.01<=np.log(2) else -.01
                close(record['theta'],t)
                assert record['texture']==info['texture']
                with np.load(path.with_suffix('.npz')) as z: values.append(z['values'])
            close(np.linalg.norm((np.array(values[1:])-values[0])/.01,axis=1),info['norms'])
        return x
    def evaluate(pref,fold,theta,mode,a,b):
        rows=[];loss=[]
        for j in range(5):
            meta,r=batch(pref+f'_{j:02}',fold['validation'][4*j:4*j+4],7,mode,theta,a,b)
            rows.append(r);loss.append(meta['loss'])
        return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]},np.mean(loss)
    cv=read(p/'cv.json');scores={};weights={}
    for key in ['original','december','0',*models]:
        parts=[];losses=[]
        for fold in folds:
            n=fold['id']
            if key in models:
                x=fit(key,fold);weights[key,n]=x
                _,a,b=models[key];pref=f'f{n}_M{key}_epoch1'
            else:x=np.zeros(0);a,b=0,10;pref=f'f{n}_{key}'
            data,loss=evaluate(pref,fold,x,key if key in ('original','december') else 'fit',a,b)
            parts.append(data);losses.append(loss)
        pool={k:np.concatenate([z[k] for z in parts]) for k in parts[0]}
        m,_=endpoint(pool,y,names)
        m.update(loss=float(np.mean(losses)),se=float(np.std(losses,ddof=1)/2))
        for k,t in m.items():
            if t is not None:close(cv[key][k],t)
        scores[key]=m
    choice=decision(scores,arm)
    assert read(p/'selection.json')==choice
    for key in ['E']:
        size,a,b=models[key]
        for fold in folds:
            n=fold['id']
            for i in range(6):
                x=ablate(weights[key,n],i)
                evaluate(f'f{n}_M{key}_reset{i}',fold,x,'fit',a,b)
    if choice['eligible']:
        xx=fit(choice['selected'],dict(id=0,train=sorted(ids)))
        close(xx,read(p/'final.json')['theta'])
    else:assert not (p/'final.json').exists()
    assert ct['updates']==60+20*int(choice['eligible'])
    report={'decision':sha(p/'selection.json'),'registry':PIN,'scores':scores,'counts':ct,'selection':choice,
            'receipt_hashes':{f.name:sha(f) for f in sorted(p.iterdir()) if f.is_file()}}
    atomic(home/'verified.json',enc(report))
    print(arm,ct,choice)
if __name__=='__main__':collect(sys.argv[1])
