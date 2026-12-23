"""Frozen FlyVis PPNeuronIGRSynapses forward pass using the exported checkpoint."""
import hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from trial7_inputs import bitmap, led, receptors

def digest(data):
    return hashlib.sha256(memoryview(np.ascontiguousarray(data))).hexdigest()

class Vision:
    def __init__(self, assets):
        self.data=dict(np.load(assets/'vision.npz'))
        d=self.data
        for key in ('vi','vj','vw','bias','tau','retina','src','eye'):
            v=torch.from_numpy(d[key])
            setattr(self,key,v if v.is_floating_point() else v.long())
        self.scale=1/torch.maximum(self.tau,torch.tensor(.02))
        self.grey=self.update(torch.full((2,50,721),.5),self.bias.expand(2,-1),False)
        f=dict(np.load(assets/'fixture.npz'))
        test=self.update(torch.from_numpy(f['movie']),self.grey).numpy()
        np.testing.assert_array_equal(test,f['expected'])
        self.grids={}
    def update(self,movie,activity,save=True,raw=False):
        inputs=torch.zeros((2,len(self.bias)))
        out=[]
        for img in movie.unbind(1):
            inputs[:,self.retina]=img[:,None,:]
            flow=self.vw*torch.relu(torch.index_select(activity,1,self.vi))
            currents=torch.zeros_like(inputs).scatter_add_(1,self.vj.expand(2,-1),flow)
            activity=activity+self.scale*(-activity+self.bias+currents+inputs)*.02
            if save:
                drive=20*activity[self.eye,self.src]
                out.append(drive if raw else (10+drive).clamp(0,150))
        return torch.stack(out) if save else activity
    def grid(self,name):
        if name not in self.grids:
            # Project integer addresses through the same geometry as the monitor.
            ids=np.arange(3200,dtype='float32').reshape(40,80)+1
            frames=[]
            for f in range(150,300):
                image=led(ids,name,f)
                frames.append([receptors(image,r,v).astype('int32') for r,v in zip(self.data['rays'],self.data['valid'])])
            self.grids[name]=np.array(frames).transpose(1,0,2)
        return self.grids[name]
    @torch.inference_mode()
    def make(self,tid,names,path):
        tex=bitmap(tid)
        flat=np.r_[np.float32(.5),tex.ravel()]
        arrays={}
        for k in names:
            g=self.grid(k)
            movie=flat[np.concatenate([np.repeat(g[:,:1],150,axis=1),g,np.repeat(g[:,-1:],150,axis=1)],axis=1)]
            rel=self.update(torch.tensor(movie),self.grey,raw=True).numpy()
            assert np.isfinite(rel).all() and rel.shape==(450,11822)
            if 'static' in arrays:
                np.testing.assert_array_equal(arrays['static'][:150],rel[:150])
            arrays[k]=rel
        tmp=path.with_suffix('.partial')
        with tmp.open('wb') as f:
            np.savez(f,**arrays)
        tmp.replace(path)
        return dict(texture=tid,bitmap=digest(tex),release={k:digest(a) for k,a in arrays.items()})
