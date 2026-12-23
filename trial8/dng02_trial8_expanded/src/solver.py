"""Deterministic CUDA solver for ordered, independent movie columns."""
import numpy as np
import json
from physiology import regions
from pathlib import Path

class Solver:
    def __init__(self,g,kernel,probe=True):
        import cupy as cp
        self.cp=cp
        self.g=g
        off=lambda a: np.r_[0,np.cumsum(np.bincount(a,minlength=self.N))].astype(np.int32)
        self.N=N=len(g['root'])
        row=np.argsort(g['post'],kind='stable')
        assert np.all(g['pre'][1:]>=g['pre'][:-1])
        self.fo=cp.asarray(off(g['post']))
        self.bo=cp.asarray(off(g['pre']))
        # Schedule heavy rows first to avoid ending with long serial rows.
        self.order=[cp.asarray(np.argsort(-np.diff(k.get())).astype(np.int32)) for k in [self.fo,self.bo]]
        lookup=np.arange(N,dtype=np.int32)
        lookup[g['entry']]=-1-np.arange(len(g['entry']))
        self.pre=cp.asarray(lookup[g['pre'][row]])
        self.w=cp.asarray(g['w'][row])
        self.mask=cp.asarray(g['classes'][row],dtype=cp.int32)
        info=np.full((N,4),-1,'i')
        self.region=g['region'] if 'region' in g else regions(g)
        self.region_rows=[cp.asarray(np.flatnonzero(self.region==k).astype('i')) for k in range(4)]
        info[:,0]=self.region<<3
        for bit,key in enumerate(['entry','desc','receptor']): info[g[key],0]|=1<<bit
        info[g['dn'],1]=np.arange(len(g['dn']))
        ps=np.unique(g['post'][g['classes']>0])
        self.P=len(ps)
        info[ps,2]=np.arange(self.P)
        probes=json.loads(str(g['probe']))
        self.probes={k:v for k,v in probes.items() if k not in ['T4b','T5b']} if probe else {}
        hs=[j for z in self.probes.values() for j in z]
        self.H=len(hs)
        info[hs,3]=np.arange(self.H)
        self.info=cp.asarray(info)
        self.post=cp.asarray((g['post']+(g['w']<0)*N).astype('i'))
        self.adjbase=abs(g['w'])*(1.54*np.where(info[g['post'],0]&2,5.,1.)/np.where(g['w']<0,18.,52.))
        self.adjbase=self.adjbase.astype('f')
        self.kernels=cp.RawModule(code=kernel, options=('--std=c++17','--fmad=false'))
        self.forward=self.kernels.get_function('step')
        self.adjoint=self.kernels.get_function('adjoint')
        self.sizes=np.bincount(g['group'])
        self.skip=info[:,0]&1>0
        self.groups=np.where(g['group_names']!='ENTRY')[0]
        self.longrows=self.kernels.get_function('longrows')
        self.longcounts=[int(np.sum(np.diff(k.get())>128)) for k in [self.fo,self.bo]]
        self.use_long=True

    def simulate(self,release,logs,mode='fit',derivatives=None,steps=None):
        # release [frame,entry,batch]. No condition, onset or target arguments.
        cp=self.cp
        B=int(release.shape[2]); N=self.N; P=self.P; H=self.H
        T=steps or (20*len(release))
        assert T%40==0 and T<=9000 and len(release)*20>=T
        frames=T//20
        assert release.shape[1]==len(self.g['entry']) and release.flags.c_contiguous
        store=derivatives is not None
        assert not store or mode=='fit'
        gain=np.ones(20,'f')
        gain[:len(logs)]=np.exp(np.asarray(logs,dtype='f'))
        assert np.isfinite(gain).all() and gain.min()>=.499999 and gain.max()<=2.000001
        g=self.g
        i32=np.int32
        device_gain=cp.asarray(gain)
        if store:
            coeff=self.adjbase*gain[self.region[g['post']]+4*(g['w']<0)]*np.r_[np.float32(1),gain[8:12]][g['classes']]
            coeff=cp.asarray(coeff)
            external=cp.asarray(derivatives[0],dtype='f',order='C')
            excess=cp.asarray(derivatives[1],dtype='f',order='C')
            assert external.shape==(frames,25,B) and excess.shape==((frames+49)//50,N,B)
        legacy=mode in ('original','december')
        pilot=np.float32(-.00027905096067115664 if mode=='december' else 0)
        dims=((N*B+127)//128,),(128,)
        shape=(N,B)
        v=cp.full(shape,-.052 if legacy else -52.,'f')
        e=cp.zeros(shape,'f');i=cp.zeros_like(e)
        r=cp.zeros(shape,'B')
        sp=[cp.zeros_like(r),cp.zeros_like(r)]
        monitor=cp.zeros(2*N*B+(450*25*3+450*H)*B,'f')
        monitor[:N*B]=cp.inf;monitor[N*B:2*N*B]=-cp.inf
        tape=cp.empty((40,7,N,B) if store else 1,'f')
        path=cp.zeros((40,4,2,P,B) if store else 1,'f')
        counts=cp.zeros(((frames+49)//50,N,B),'f')
        spikes=cp.zeros((frames,25,B),'f')
        invalid=cp.zeros(1,'I')
        if store:
            gv=cp.empty(shape,'f');adj=[cp.empty((2,N,B),'f') for _ in range(2)]
            loggrad=cp.zeros((4,N,B),'f');partial=cp.zeros((4,P,B),'f')
        scratch=cp.zeros((2,N,B),'f')
        if not store: external=excess=adj=None
        for first in range(0,T,40):
            if store:path.fill(0.)
            for slot in range(40):
                frame,sub=divmod(first+slot,20)
                if self.longcounts[0] and not legacy:
                    self.longrows((self.longcounts[0],),(256,),tuple(map(i32,[B,0,store,slot,frame,P,N]))+(
                        self.fo,self.pre,self.w,self.mask,self.order[0],self.info,device_gain,release[frame],
                        sp[slot%2],path,scratch,scratch,scratch,scratch),shared_mem=64*B*4)
                self.forward(*dims,tuple(map(i32,[N,B,legacy,store,slot,frame,sub,P,H]))+(
                    self.fo,self.pre,self.w,self.mask,self.order[0],self.info,device_gain,
                    release[frame],sp[slot%2],sp[1-slot%2],v,e,i,r,tape,path,counts,spikes,monitor,invalid,pilot,scratch))
            if store:
                gv.fill(0.);adj[0].fill(0.)
                for slot in reversed(range(40)):
                    if self.longcounts[1] and slot<39:
                        self.longrows((self.longcounts[1],),(256,),tuple(map(i32,[B,1,0,slot,(first+slot)//20,P,N]))+(
                            self.bo,self.post,coeff,self.mask,self.order[1],self.info,device_gain,release[0],
                            sp[0],path,adj[1-slot%2],external,excess,scratch),shared_mem=64*B*4)
                    self.adjoint(*dims,tuple(map(i32,[N,B,slot,(first+slot)//20,P]))+(
                        self.bo,self.post,coeff,self.order[1],self.info,device_gain,tape,path,external,
                        excess,gv,adj[1-slot%2],adj[slot%2],loggrad,partial,scratch))
        assert int(invalid.get()[0])==0,'invalid state'
        if store:
            sums=loggrad.sum(2)
            block=cp.stack([sums[:,ix].sum(1) for ix in self.region_rows],axis=1)
            grad=cp.concatenate([block[:2].reshape(-1),partial.sum((1,2)),block[2:].reshape(-1)]).get()
            assert np.isfinite(grad).all(),'nonfinite gradient'
            return grad,spikes.get(),counts.get()
        lo,hi=monitor[:2*N*B].reshape(2,N,B)
        dn=monitor[2*N*B:2*N*B+450*25*B*3].reshape(450,25,B,3)
        internal=monitor[2*N*B+450*25*B*3:].reshape(450,H,B)
        return dict(spikes=spikes.get(),counts=counts.get(),dnstate=dn[:frames].get()/20.,
             traces=internal[:frames].get(),vmin=lo.min(0).get(),vmax=hi.max(0).get(),
             dnmin=lo[cp.asarray(g['dn'])].get(),dnmax=hi[cp.asarray(g['dn'])].get())

    def safety(self,z):
        n=self.N
        counts=z['counts']
        assert np.all(counts>=0) and np.all(counts<=1000)
        rates=[]
        for bucket in counts:
            rates.append(np.stack([np.bincount(self.g['group'],weights=col)/self.sizes for col in bucket.T]))
        rates=np.array(rates)[:,:,self.groups]
        self.rates=rates
        sat=np.any((rates[:-1]>=300)&(rates[1:]>=300),axis=(0,2))
        return dict(saturated=sat,peak_group=rates.max((0,2)),peak_cell=counts.max((0,1)),
                    vmin=z['vmin'],vmax=z['vmax'])
