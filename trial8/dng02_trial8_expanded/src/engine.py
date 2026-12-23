import json,hashlib,time,os,subprocess,sys,platform,random
from pathlib import Path
import torch
import numpy as np
from score import stats,activity,endpoint,calcium_metrics
from solver import Solver
from visual import Vision,digest
from verify import check
from design import scaled,sustained
from physiology import SIGMA
from hard import reconcile

def write(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    temp.replace(path)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()

def save(path,**data):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,**data)
    tmp.replace(path)
    return sha(path)

def log(row):
    with open('results/events.jsonl','a') as out:
        out.write(json.dumps(dict(utc=time.time(),**row),allow_nan=False)+'\n')
    print(json.dumps(row,allow_nan=False),flush=True)

def seeding(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def setup():
    import cupy as cp
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    seeding(0)
    Path('results').mkdir(exist_ok=True)
    return dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,
        cupy=cp.__version__,cuda=cp.cuda.runtime.runtimeGetVersion(),
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],text=True).strip())

def prepared(graph):
    g=dict(np.load(graph,allow_pickle=False))
    assert len(g['root'])==139255 and len(g['w'])==2700513
    s=hashlib.sha256(g['pre'].astype('int64').tobytes()+g['post'].astype('int64').tobytes()+g['w'].tobytes())
    assert s.hexdigest()=='2179f9e58dac10ea204d3fef00b46e5e2f74bbf1ae3b06b06b191c1ff3198a97'
    assert np.bincount(g['classes'])[1:].tolist()==[12,5,12,2167]
    assert len(g['entry'])==11822 and g['left'].sum()==13
    return g

class Experiment:
    def __init__(self,directory,arm,allowed,final=False):
        self.path=directory
        self.allowed=set(allowed)
        self.arm=arm
        self.final=final
        self.target=dict(np.load(directory/(arm+'.npz')))
        self.names=['static']+list(self.target)
        assert len(self.names)==(7 if arm=='secondary' else 9)
        assert arm=='primary' or not any('yaw' in k for k in self.names)
        self.cache=directory/('cache_'+arm)
        self.cache.mkdir(exist_ok=True)
        self.kernel=(directory/'circuit.cu').read_text()
        self.visual=Vision(directory)
        self.original=prepared(directory/'graph.npz')
        self.original['channel']=np.array(json.loads((directory/'channels.json').read_text()),dtype='i')
        self.alpha=None
        self.configure(0.,10.)
        self.arrays={}
        self.cp=self.solver.cp
        self.checked={}
        self.generated={}
        self.out=Path('results')/arm
        self.out.mkdir(parents=True,exist_ok=True)
    def configure(self,alpha,offset):
        assert offset in (5,10)
        if self.alpha!=alpha:
            self.solver=Solver(scaled(self.original,alpha),self.kernel)
        self.alpha,self.offset=alpha,offset
    def preflight(self):
        reference=check(self.kernel)
        f=np.load(self.path/'static.npz')
        x=self.cp.ascontiguousarray(self.cp.asarray(f['release'][:,:,None]))
        actual=self.solver.simulate(x,[],'original')
        diff=int(np.sum(actual['spikes'][:,:,0]!=f['spikes']))
        reference.update(legacy_different=diff,legacy_total=int(actual['spikes'].sum()))
        write(self.out/'device_checks.json',reference)
        if diff:raise ValueError('Historical GPU replay failed')
        return reference

    def load(self,ids):
        assert len(ids)==len(set(ids)) and set(ids)<=self.allowed
        start=time.monotonic()
        xp=self.cp
        pieces=[]
        for tid in ids:
            fn=self.cache/f'{tid}.npz'
            if tid not in self.arrays:
                if not fn.exists():
                    rec=self.visual.make(tid,self.names,fn)
                    write(fn.with_suffix('.json'),rec)
                    write(self.out/f'{tid}.json',rec)
                rec=json.loads(fn.with_suffix('.json').read_text())
                assert rec['texture']==tid and self.generated.setdefault(rec['bitmap'],tid)==tid
                with np.load(fn) as z:
                    assert list(z.files)==self.names
                    arr=np.stack([z[key] for key in self.names],axis=2)
                    for j,key in enumerate(self.names):
                        assert digest(arr[:,:,j])==rec['release'][key]
                assert np.all(arr[:150]==arr[:150,:,:1])
                if xp.cuda.runtime.memGetInfo()[1]<32*1024**3 and len(self.arrays)>=6:
                    self.arrays.pop(next(iter(self.arrays)))
                self.arrays[tid]=xp.asarray(arr)
            pieces.append(self.arrays[tid])
        raw=xp.concatenate(pieces,axis=2)
        batch=xp.clip(raw+xp.float32(self.offset),0,150)
        xp.cuda.Stream.null.synchronize()
        return batch,time.monotonic()-start

    def evaluate(self,ids,seed,theta,mode='fit',train=False):
        assert not self.final or not train
        seeding(seed)
        self.cp.random.seed(seed)
        inputs,prep=self.load(ids)
        tic=time.monotonic()
        z=self.solver.simulate(inputs,theta,mode)
        t1=time.monotonic()
        left=self.solver.g['left']
        names=self.names
        n=len(names)
        assert np.array_equal(z['spikes'][:150].reshape(150,25,-1,n),
            np.repeat(z['spikes'][:150].reshape(150,25,-1,n)[:,:,:,:1],n,axis=3))
        loss,obs,deriv=stats(z['spikes'],left,self.target,names,train)
        loss['activity'],excess=activity(z['counts'],self.solver.skip,train)
        limits=self.solver.safety(z)
        m=self.solver
        loss['sustained'],d=sustained(m.rates,m.g['group'],m.groups,m.sizes,train)
        if train:excess+=d
        group_sat=((m.rates[:-1]>=300)&(m.rates[1:]>=300)).any(0)
        obs['flagged_groups']=np.packbits(group_sat,axis=-1).reshape(len(ids),n,-1)
        obs['flagged_count']=group_sat.sum(1).reshape(len(ids),n)
        obs.update({key:v.reshape(-1,n) for key,v in limits.items()})
        obs['stable']=obs['valid_baseline']&obs['valid_drift']&obs['valid_recovery']&~obs['saturated'].any(1)&(obs['vmin']>=-70.01).all(1)&(obs['vmax']<=.01).all(1)
        obs.update(texture=np.asarray(ids),seed=np.full(len(ids),seed),
           spikes=z['spikes'].transpose(2,0,1).reshape(-1,n,450,25).astype(np.uint8),
           voltage_pulse=z['dnstate'].transpose(2,0,1,3).reshape(-1,n,450,25,3),
           probe=z['traces'].transpose(2,0,1).reshape(len(ids),n,450,-1).astype(np.uint8),
           dnmin=z['dnmin'].T.reshape(-1,n,25),dnmax=z['dnmax'].T.reshape(-1,n,25))
        reconcile(obs,obs["spikes"],left,names,mode)
        result,_=endpoint(obs,self.target,names)
        grad=None
        t2=time.monotonic()
        if train:
            grad,spk,counts=self.solver.simulate(inputs,theta,mode,(deriv,excess))
            np.testing.assert_array_equal(spk,z['spikes'])
            np.testing.assert_array_equal(counts,z['counts'])
            prior=SIGMA
            loss['prior']=float(.01*np.sum((theta/prior)**2))
            grad=grad[:len(theta)]+.02*theta/(prior**2)
            assert np.isfinite(grad).all()
        assert all(np.isfinite(v) for v in loss.values())
        row=dict(alpha=self.alpha,offset=self.offset,mean_static_saturated=float(obs['flagged_count'][:,0].mean()),seed=seed,textures=list(ids),mode=mode,gains=np.exp(theta).tolist(),terms=loss,
          loss=sum(loss.values()),metrics=result,prepare_s=prep,forward_s=t1-tic,scoring_s=t2-t1,
          replay_s=time.monotonic()-t2,memory_GB=self.cp.get_default_memory_pool().total_bytes()/1e9)
        return row,obs,grad
