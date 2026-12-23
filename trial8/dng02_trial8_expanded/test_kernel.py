"""Run the short-row CUDA source on the CPU as scalar C++ and check it against snnTorch."""
import ctypes as ct
from pathlib import Path
import sys, subprocess, shutil, json
import numpy as np
import pytest
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'src'))
from verify import fixture,oracle
from physiology import ablate,parameters,regions
from engine import prepared
from design import scaled

def test_anatomy():
    graph=prepared(here.parent/'dng02_trial7_study/provenance/graph.npz')
    graph['channel']=np.array(json.loads((here/'channels.json').read_text()))
    x=scaled(graph,.5)
    k=regions(x)
    active=np.ones(len(k),dtype=bool)
    active[x['entry']]=False
    np.testing.assert_array_equal(np.bincount(k[active]),[121673,5417,318,25])
    np.testing.assert_array_equal(np.bincount(graph['channel']),[0,2906,2977,3025,2914])
    np.testing.assert_array_equal(k[x['dn']],3)
    assert np.all(np.sign(x['w'])==np.sign(graph['w']))
    t=np.linspace(-.6,.6,20)
    assert len(parameters(t))==20
    np.testing.assert_allclose(sum(t-ablate(t,j) for j in range(4)),t)
    np.testing.assert_allclose(ablate(t,5),0)
    np.testing.assert_allclose(ablate(t,4)[8:12],t[8:12])
    for i in [0,4,12,16]:
        assert np.std(ablate(t,4)[i:i+4])<1e-8

def host(tmp):
    code=(here/'src/circuit.cu').read_text().split('// Long rows:')[0]
    shim='''
#include <cmath>
using namespace std;
#define __global__
struct dim { int x; };
static dim blockIdx={0}, blockDim={1}, threadIdx={0};
static void atomicOr(unsigned int*dst,unsigned val){*dst|=val;}
extern "C" void index_thread(int i){threadIdx.x=i;}
'''
    cpp=tmp/'host.cpp'
    cpp.write_text(shim+code)
    out=tmp/'host.so'
    subprocess.run(['c++','-std=c++17','-O2','-ffp-contract=off','-shared','-fPIC',str(cpp),'-o',str(out)],check=True)
    return ct.CDLL(str(out))

@pytest.mark.skipif(not shutil.which('c++'),reason='C++ compiler required for scalar CUDA-source test')
def test_kernel(tmp_path):
    lib=host(tmp_path)
    g=fixture()
    N=64;B=4;P=N
    pre,post,w=g['pre'],g['post'],g['w']
    order=np.arange(N,dtype='i')
    assert np.bincount(pre).max()<=128 and np.bincount(post).max()<=128
    def offsets(index):
        return np.r_[0,np.cumsum(np.bincount(index,minlength=N))].astype('i')
    fo=offsets(post)
    bo=offsets(pre)
    row=np.argsort(post,kind='stable')
    info=np.full((N,4),-1,dtype='i')
    pool=g['region']
    info[:,0]=pool<<3
    for j,key in enumerate(['entry','desc','receptor']):
        info[g[key],0]|=1<<j
    info[g['dn'],1]=np.arange(25)
    info[:,2]=order
    pmap=order.copy()
    pmap[g['entry']]=-1-np.arange(5)
    lookup=pmap[pre[row]]
    weights=w[row]
    mask=g['classes'][row]
    rev=(post+N*(w<0)).astype('i')
    def invoke(fn,*args):
        pointers=[ct.c_void_p(x.ctypes.data) if isinstance(x,np.ndarray) else x for x in args]
        for i in range(N*B):
            lib.index_thread(i)
            fn(*pointers)
    rng=np.random.default_rng(220)
    z=rng.uniform(0,150,(4,5,B)).astype('f')
    theta=np.linspace(-.065,.065,20,dtype='f')
    dy=rng.normal(size=(4,25,B)).astype('f')
    de=rng.normal(size=(1,N,B)).astype('f')*.01
    expected,reference=oracle(g,z,theta,dy,de)
    gain=np.exp(theta)
    scale=np.where(info[post,0]&2,5.,1.)
    base=(abs(w)*(1.54*scale/np.where(w<0,18.,52.))).astype('f')
    coeff=base*gain[pool[post]+4*(w<0)]*np.r_[np.float32(1),gain[8:12]][g['classes']]
    def buf(*shape):return np.zeros(shape,'f')
    v=np.full((N,B),-52.,'f')
    e,i=buf(N,B),buf(N,B)
    r=np.zeros((N,B),'B')
    sp=np.zeros((2,N,B),'B')
    tape=buf(40,7,N,B)
    counts=buf(N,B);spikes=buf(4,25,B)
    invalid=np.zeros(1,'I');scratch=buf(2,N,B)
    monitor=buf(1);loggrad=buf(4,N,B);partial=buf(4,P,B)
    for start in [0,40]:
        path=buf(40,4,2,P,B)
        for j in range(40):
            frame,sub=divmod(start+j,20)
            invoke(lib.step,N,B,0,1,j,frame,sub,P,0,fo,lookup,weights,mask,order,info,gain,z[frame],
                   sp[j%2],sp[1-j%2],v,e,i,r,tape,path,counts,spikes,monitor,invalid,ct.c_float(0),scratch)
        gv=buf(N,B);adj=buf(2,2,N,B)
        for j in reversed(range(40)):
            invoke(lib.adjoint,N,B,j,(start+j)//20,P,bo,rev,coeff,order,info,gain,tape,path,dy,de,gv,
                   adj[1-j%2],adj[j%2],loggrad,partial,scratch)
    totals=np.stack([loggrad[:,pool==j].sum((1,2)) for j in range(4)],1)
    grad=np.r_[totals[:2].ravel(),partial.sum((1,2)),totals[2:].ravel()]
    assert not invalid[0] and np.all(abs(reference)>0)
    np.testing.assert_array_equal(spikes,expected)
    np.testing.assert_allclose(grad,reference,rtol=2e-3,atol=2e-4)
    print('CPU fixture spikes',spikes.sum(),'max abs gradient difference',max(abs(reference-grad)))

def test_resume_without_repeating_updates(tmp_path,monkeypatch):
    import worker
    class Mock:
        arm='secondary'
        out=tmp_path
        calls=[]
        def configure(self,a,b):
            assert (a,b)==(.5,5)
        def evaluate(self,batch,seed,theta,train):
            assert train
            self.calls.append((batch,seed))
            grad=np.linspace(-.2,.2,20)+.01*theta
            z={k:np.array(batch) for k in ['texture','spikes','effects','calcium','drift','recovery','stable']}
            return dict(gains=np.exp(theta).tolist(),textures=batch,seed=seed),z,grad
    monkeypatch.setattr(worker,'deadline',float('inf'),raising=False)
    monkeypatch.setattr(worker,'log',lambda x:None)
    f=dict(id=1,train=list(range(60)))
    run=Mock()
    worker.fit(run,f,'E',steps=6)
    assert len(run.calls)==6
    out=worker.fit(run,f,'E')
    assert len(run.calls)==15 and run.calls==list(zip(worker.seeded_batches(f['train'],1,1),[1,3,5]*5))
    assert np.isfinite(out).all() and np.max(abs(out))<=np.log(2)
    np.testing.assert_array_equal(worker.fit(run,f,'E'),out)
    assert len(run.calls)==15
    checkpoint=tmp_path/'f1_ME_step004.npz'
    checkpoint.write_bytes(b'bad')
    with pytest.raises(AssertionError):
        worker.fit(run,f,'E')

def test_sensitivity_restart(tmp_path,monkeypatch):
    import worker
    class Mock:
        out=tmp_path
        calls=0
        def evaluate(self,batch,seed,t):
            assert seed==1 and len(batch)==4 and np.max(abs(t))<=np.log(2)
            self.calls+=1
            return {},dict(effects=np.zeros((4,7,2)),calcium=np.broadcast_to(np.tile(t,25)[None,None,None,:],(4,7,2,500))),None
    monkeypatch.setattr(worker,'deadline',float('inf'),raising=False)
    run=Mock()
    f=dict(id=1,train=list(range(60)))
    theta=np.linspace(-np.log(2),np.log(2),20)
    worker.sensitivity(run,f,theta,'E')
    receipt=tmp_path/'f1_ME_sensitivity.json'
    first=json.loads(receipt.read_text())
    assert len(first['norms'])==20 and min(first['norms'])>0 and run.calls==21
    receipt.rename(tmp_path/'previous.json')
    worker.sensitivity(run,f,theta,'E')
    assert run.calls==21 and first==json.loads(receipt.read_text())
