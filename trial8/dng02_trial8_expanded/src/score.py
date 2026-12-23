"""Loss and independent hard gates. Only the evaluator sees conditions or targets."""
import numpy as np
import torch

def H(z):
    a=z.abs()
    return torch.where(a<1,a.square()*.5,a-.5).mean()

def observe(spikes,left):
    # [450,25,B] -> [B,2,450]
    rate=torch.stack([spikes[:,m].mean(1).T/.02 for m in (left,~left)],1)
    state=rate[:,:,0]
    seq=[]
    a=float(np.exp(-.02/.30))
    for r in rate.unbind(-1):
        state=a*state+(1-a)*r
        seq.append(5.+state)
    F=torch.stack(seq,-1); f0=F[...,50:150].mean(-1,keepdim=True)
    return rate,F/f0-1

def stats(spikes,left,target,names,train=False):
    assert names[0]=='static' and set(target)==set(names[1:])
    assert len(names)==len(set(names))
    n=len(names)
    y=torch.tensor(np.stack([target[k][25:125].T for k in names[1:]]),dtype=torch.float32)
    raw=torch.tensor(spikes,dtype=torch.float32,requires_grad=train)
    rate,c=observe(raw,torch.tensor(left))
    r=rate.reshape(-1,n,2,450)
    calcium=c.reshape(-1,n,2,450)
    pre=r[...,25:125].mean(-1)
    base=r[...,50:150].mean(-1)
    w=r[...,175:275].mean(-1)
    recovery=r[...,400:450].mean(-1)
    delta=w-pre
    drift=delta[:,0]
    x=delta-drift[:,None]
    dif=x[:,:,1]-x[:,:,0]
    pred=calcium[:,1:,:,175:275].mean(0)
    err=pred-y
    terms=dict(trace=H(err/.1),common=.5*H(err.mean(1)/.1),
               differential=.5*H((err[:,1]-err[:,0])/.2),
               shape=.25*H((err-err.mean(-1,keepdim=True))/.1))
    rg=x[:,names.index('regressive')]
    oriented=[rg]
    reversal=None
    if 'yaw_right' in names:
        right=names.index('yaw_right'); leftward=names.index('yaw_left')
        yaw=torch.stack([x[:,right]*torch.tensor([-1.,1.]),x[:,leftward]*torch.tensor([1.,-1.])],1)
        oriented.append(yaw.flatten(1))
        dd=torch.stack([dif[:,right],-dif[:,leftward]],1)
        terms['yaw_diff']=H(torch.relu(1-dd))
        reversal=(yaw>=.5).all((1,2))&(dd>=1).all(1)
    sign=torch.cat(oriented,1)
    terms.update(sign=H(torch.relu(-sign)/.5),margin=2*H(torch.relu(.5-sign)/.5),
        baseline=.25*H((torch.relu(.1-base)+torch.relu(base-150))/10),drift=.25*H(drift/10),
        recovery=.5*H((recovery-base)/5))
    if train: sum(terms.values()).backward()
    okbase=((base>=.1)&(base<=150)).all((1,2))&((w[:,0]>=.1)&(w[:,0]<=150)).all(1)
    okdrift=(drift.abs()<=10).all(1)
    okrec=((recovery-base).abs()<=torch.clamp((w-base).abs()*.5,min=2)).all((1,2))
    out=dict(effects=x,differential=dif,baseline=base,pre=pre,window=w,drift=drift,recovery=recovery,
          valid_baseline=okbase,valid_drift=okdrift,valid_recovery=okrec,
          calcium=calcium,rate= r,regression=(rg>=.5).all(1),margins=sign)
    if reversal is not None:out['yaw']=reversal
    return ({k:float(v.detach()) for k,v in terms.items()},
            {k:v.detach().numpy() for k,v in out.items()},raw.grad.numpy() if train else None)

def activity(counts,skip,train):
    diff=np.maximum(counts-200.,0)
    diff[:,skip,:]=0
    denom=counts.shape[0]*(~skip).sum()*counts.shape[-1]
    z=diff/50.
    loss=.1*np.where(z<1,.5*z*z,z-.5).sum(dtype='float64')/denom
    return float(loss),np.minimum(z,1)*(.1/(50*denom)) if train else None

def calcium_metrics(pred,y):
    err=pred-y
    ae=abs(err)
    cen=lambda a:a-a.mean(axis=-1,keepdims=True)
    a,b=cen(pred),cen(y)
    den=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    corr=np.divide((a*b).sum(-1),den,where=den>1e-12,out=np.full_like(den,np.nan))
    return dict(rmse=np.sqrt(np.mean(err**2,-1)),
            huber=np.mean(np.where(ae<1,.5*err**2,ae-.5),-1),
            temporal=np.sqrt(np.mean(cen(err)**2,-1)),correlation=corr)

def endpoint(z,targets,names):
    y=np.stack([targets[k][25:125].T for k in names[1:]])
    x=z['calcium'][:,1:,:,175:275].astype('float64')
    m=calcium_metrics(x.mean(0),y)
    return dict(mean_rmse=float(m['rmse'].mean()),mean_huber=float(m['huber'].mean()),
                n=len(x),yaw=int(z['yaw'].sum()) if 'yaw' in z else None,
                regressive=int(z['regression'].sum()),stable=int(z['stable'].sum()),
                constant_zero=float(np.sqrt(np.mean(y*y,-1)).mean()),
                constant_training=float(np.sqrt(np.mean((y-y.mean())**2,-1)).mean())),m

def bootstrap(reference,candidate,target):
    """One row per texture with seeds paired and averaged inside each texture."""
    assert reference.shape==candidate.shape and len(reference)==20
    rng=np.random.default_rng(820261220)
    values=[]
    for _ in range(100):
        ix=rng.integers(0,20,(100,20))
        def metric(z):
            return np.sqrt(np.mean((z[ix].mean(1)-target)**2,axis=-1)).mean(axis=(1,2))
        old,new=metric(reference),metric(candidate)
        values.extend(np.stack((old-new,1-new/old),-1))
    return np.percentile(values,[2.5,97.5],axis=0)
