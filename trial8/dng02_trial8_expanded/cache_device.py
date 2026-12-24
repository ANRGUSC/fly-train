"""Lossless FlyVis cache construction. Accept a movie only on an exact CPU reference hash."""
from pathlib import Path
import hashlib, json, sys, os, time, subprocess, tempfile, ctypes as ct
import numpy as np
import torch
from visual import Vision,digest
from trial7_inputs import bitmap

# One thread owns a postsynaptic cell / eye / movie. Addition order is the frozen
# CPU scatter order within each target, even for signed or repeated edges.
KERNEL=r"""
extern "C" __global__ void vision_step(
    int n,int b,int f,const int *off,const int *src,const float *w,const float *bias,
    const float *scale,const int *pixel,const float *in,const float *prev,float *next){
    int z=blockIdx.x*blockDim.x+threadIdx.x;
    if(z>=n*b)return;
    int row=z/b, col=z%b;
    float sum=0.f;
    for(int k=off[row];k<off[row+1];++k){
        float x=prev[src[k]*b+col];
        sum+=w[k]*(x<0.f?0.f:x);
    }
    float p=(pixel[row]<0)?0.f:in[(f*721+pixel[row])*b+col];
    float a=prev[z];
    next[z]=a+scale[row]*(-a+bias[row]+sum+p)*.02f;
}
"""
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def atomic(path,obj):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,allow_nan=False))
    tmp.replace(path)

def constants(v):
    x=v.data;n=len(x['bias'])
    perm=np.argsort(x['vj'],kind='stable')
    off=np.r_[0,np.bincount(x['vj'],minlength=n).cumsum()].astype('i')
    pixel=np.full(n,-1,'i')
    pixel[x['retina']]=np.arange(721,dtype='i')[None]
    return [off,x['vi'][perm],x['vw'][perm],x['bias'],v.scale.numpy(),pixel]

def film(v,tid,conditions):
    tex=bitmap(tid)
    values=np.r_[np.float32(.5),tex.ravel()]
    clips=[]
    for name in conditions:
        g=v.grid(name)
        ix=np.concatenate([np.repeat(g[:,:1],150,axis=1),g,np.repeat(g[:,-1:],150,axis=1)],axis=1)
        clips.append(values[ix].transpose(1,2,0))
    movies=np.ascontiguousarray(np.concatenate(clips,axis=2),dtype='f')
    init=np.ascontiguousarray(np.tile(v.grey.numpy().T,(1,len(conditions))))
    return digest(tex),movies,init

def cpu_reference_test(v,tid,conditions):
    with tempfile.TemporaryDirectory() as td:
        td=Path(td)
        source=td/'kernel.cpp'
        source.write_text("""
#define __global__
struct dim {int x;} blockIdx={0},blockDim={1},threadIdx={0};
"""+KERNEL+"""
extern "C" void run(int n,int b,int f,const int *off,const int *src,const float *w,
    const float *bias,const float *scale,const int *pixel,const float *in,const float *prev,float *next){
    for(int z=0;z<n*b;z++){
        threadIdx.x=z;
        vision_step(n,b,f,off,src,w,bias,scale,pixel,in,prev,next);
    }
}
""")
        binary=td/'kernel.so'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-shared',str(source),'-o',str(binary)],check=True)
        handle=ct.CDLL(str(binary))
        bits,movies,prev=film(v,tid,conditions)
        state=np.zeros_like(prev)
        n,b=prev.shape
        arrays=constants(v)+[movies]
        out=np.empty((450,len(conditions),len(v.data['src'])),'f')
        for f in range(len(out)):
            handle.run(n,b,f,*[ct.c_void_p(t.ctypes.data) for t in [*arrays,prev,state]])
            for j in range(len(conditions)):
                out[f,j]=20*state[v.data['src'],2*j+v.data['eye']]
            prev,state=state,prev
        return {key:digest(out[:,j]) for j,key in enumerate(conditions)}

def build(root):
    import cupy as cp
    start=time.time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan=read(root/'development_plan.json')
    assert plan['phase']=='development' and plan['stage']=='cv'
    release=read(root/'release.json')
    assert all(sha(root/k)==h for k,h in release['files'].items())
    arm=plan['arm']
    reference=read(root/'cache_index.json')
    assert reference['arm']==release['arm']==arm
    expected=reference['movies']
    ids=[t for fold in read(root/'development.json')['folds'] for t in fold['validation']]
    assert len(set(ids))==80 and set(expected)==set(map(str,ids))
    names=['static']+np.load(root/(arm+'.npz')).files
    assert ('yaw_left' in names)==(arm=='primary')
    dest=root/('cache_'+arm)
    dest.mkdir(exist_ok=True)
    v=Vision(root)
    fixed=[cp.asarray(a) for a in constants(v)]
    step=cp.RawKernel(KERNEL,'vision_step',options=('--std=c++17','--fmad=false','--ftz=false'))
    pos=cp.asarray(v.data['src'][:,None]*len(names)*2+v.data['eye'][:,None]+2*np.arange(len(names),dtype='i'))
    for j,tid in enumerate(ids):
        t=time.monotonic()
        bits,movies,initial=film(v,tid,names)
        target=expected[str(tid)]
        assert target['bitmap']==bits and list(target['release'])==names
        n,b=initial.shape
        x=cp.asarray(movies);prev=cp.asarray(initial);state=cp.empty_like(prev)
        out=cp.empty((450,len(pos),len(names)),dtype='f')
        for f in range(450):
            step(((n*b+255)//256,),(256,),tuple(map(np.int32,[n,b,f]))+(*fixed,x,prev,state))
            out[f]=state.ravel()[pos]*cp.float32(20.)
            prev,state=state,prev
        raw=out.get()
        arrays={key:np.ascontiguousarray(raw[:,:,k]) for k,key in enumerate(names)}
        hashes={k:digest(a) for k,a in arrays.items()}
        if hashes!=target['release']:
            raise ValueError(f'GPU mismatch on development texture {tid}. No unverified values saved.')
        path=dest/f'{tid}.npz'
        tmp=path.with_suffix('.partial')
        with tmp.open('wb') as stream:np.savez(stream,**arrays)
        tmp.replace(path)
        atomic(path.with_suffix('.json'),dict(texture=tid,bitmap=bits,release=hashes,elapsed_s=time.monotonic()-t))
        atomic(root/'cache_progress.json',dict(arm=arm,texture=tid,count=j+1,seconds=time.time()-start,sha256=sha(root/'cache_index.json')))
    print('Verified 80 exact development movies',arm,flush=True)
if __name__=='__main__':build(Path.cwd())
