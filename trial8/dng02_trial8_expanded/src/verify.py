"""Independent snnTorch gradient oracle and nonstudy runtime checks."""
import numpy as np
import torch
import snntorch.surrogate
from solver import Solver
import json
from pathlib import Path

def fixture():
    N=64
    a,b=np.meshgrid(np.arange(N),np.arange(N),indexing='ij')
    rng=np.random.default_rng(9940)
    keep=(rng.random(a.shape)<.22)&(b>=5)
    pre,post=a[keep].astype('i'),b[keep].astype('i')
    w=rng.integers(1,38,size=len(pre)).astype('f')*rng.choice([-1.,1.],size=len(pre),p=[.33,.67]).astype('f')
    classes=rng.integers(0,5,size=len(w)).astype(np.int32)
    return dict(region=np.arange(N,dtype=np.int32)%4,root=np.arange(N),entry=np.arange(5),pre=pre,post=post,w=w,classes=classes,
       receptor=np.array([50]),desc=np.arange(5,30),dn=np.arange(5,30),group=np.arange(N),
       group_names=np.arange(N).astype('str'),probe=np.array('{}'))

def oracle(g,release,theta,external,excess):
    N=len(g['root']);B=release.shape[-1]
    entry=torch.tensor(g['entry'])
    mode=torch.tensor(theta,requires_grad=True)
    spike=snntorch.surrogate.fast_sigmoid(slope=25)
    edge=torch.tensor(g['w'])
    scale=torch.ones(N)
    scale[g['desc']]=5
    gain=mode.exp()
    pool=torch.from_numpy(g['region']).long()
    dt=(.05/gain[12+pool])[:,None]
    threshold=(-52+7*torch.sqrt(gain[16+pool]))[:,None]
    weights=torch.cat([torch.ones(1),gain[8:12]])[g['classes']]
    X=torch.zeros((N,N))
    X[g['post'],g['pre']]=weights*edge
    exc=X.clamp_min(0);inh=(-X).clamp_min(0)
    v=torch.full((N,B),-52.); e=torch.zeros_like(v); i=e.clone(); s=e.clone();r=e.clone()
    fast=torch.zeros(N,dtype=torch.bool);fast[g['receptor']]=True
    rows=[];cells=[]
    for f,z in enumerate(torch.tensor(release)):
        count=0
        for t in range(20):
            if t==0 and f%2==0:
                v,e,i,s=[a.detach() for a in (v,e,i,s)]
            source=s.index_copy(0,entry,z*.001)
            e=e+(exc@source)*(1.54*scale[:,None]/52.)*gain[pool,None]
            i=i+(inh@source)*(1.54*scale[:,None]/18.)*gain[4+pool,None]
            k=1+e+i
            eq=(-52-70*i)/k
            raw=eq+(v-eq)*torch.exp(-k*dt)
            raw=torch.where(r>0,-52.,raw)
            s=spike((raw-threshold)/7.)*(r<=0)
            r=torch.where((s>0)&~fast[:,None],2.,(r-1).clamp_min(0))
            e=e*.8187307530779818*(1-s);i=i*.8187307530779818*(1-s)
            v=raw*(1-s)-52*s
            count=count+s
        rows.append(count[g['dn']]);cells.append(count)
    rates=torch.stack(rows); total=torch.stack(cells).sum(0)
    loss=(rates*torch.tensor(external)).sum()+(total*torch.tensor(excess[0])).sum()
    loss.backward()
    return rates.detach().numpy(),mode.grad.numpy()

def check(cuda=None):
    g=fixture(); rng=np.random.default_rng(220)
    z=rng.uniform(0,150,(4,5,4)).astype('f')
    theta=np.linspace(-.065,.065,20,dtype='f')
    dy=rng.normal(size=(4,25,4)).astype('f')
    de=rng.normal(size=(1,64,4)).astype('f')*.01
    expected,dtheta=oracle(g,z,theta,dy,de)
    assert expected.sum()>0 and np.all(np.isfinite(dtheta)) and np.all(abs(dtheta)>0)
    assert not oracle(g,z*0,theta,dy,de)[0].any()
    result=dict(spikes=int(expected.sum()),reference_gradient=dtheta.tolist())
    # Constant conductance exact equilibrium and split-step convergence under decay.
    def solve(dt):
        v=-52.
        for t in np.arange(0.,10.,dt):
            e=20*np.exp(-t/5); i=30*np.exp(-t/5)
            k=1+e+i; eq=(-52-70*i)/k
            v=eq+(v-eq)*np.exp(-dt*k/20)
            assert -70<=v<=0
        return v
    fine=solve(.01)
    assert abs(solve(.5)-fine)<abs(solve(1.)-fine)
    result['step_errors_mv']=[abs(solve(t)-fine) for t in (1.,.5)]
    if cuda:
        m=Solver(g,cuda)
        x=m.cp.asarray(z)
        a=m.simulate(x,theta)
        np.testing.assert_array_equal(a['spikes'],expected)
        grad,s,c=m.simulate(x,theta,derivatives=(dy,de))
        np.testing.assert_array_equal(s,expected)
        np.testing.assert_array_equal(c,a['counts'])
        np.testing.assert_allclose(grad,dtheta,atol=2e-4,rtol=2e-3)
        for j in range(4):
            one=m.simulate(x[:,:,j:j+1].copy(),theta)
            np.testing.assert_array_equal(one['spikes'][:,:,0],s[:,:,j])
        result['gpu_gradient']=grad.tolist()
    return result

if __name__=='__main__':
    print(check())
