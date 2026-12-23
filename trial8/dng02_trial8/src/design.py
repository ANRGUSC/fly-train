"""Trial 8 interventions. Grouping and strength are fixed by the original graph."""
import numpy as np

# Degrees of freedom, exponent, visual offset
models={'A':(2,0.,10.),'B':(2,.5,10.),'C':(6,.5,5.)}

def scaled(g,alpha):
    assert alpha in (0.,.5)
    strength=np.bincount(g['post'],weights=np.abs(g['w']),minlength=len(g['root']))
    valid=strength>0
    valid[g['entry']]=False
    q=float(np.quantile(strength[valid],.9))
    assert q==596.
    a=(q/np.maximum(q,strength))**alpha
    a[g['entry']]=1.
    h=dict(g,w=(g['w']*a[g['post']]).astype('f'))
    assert np.array_equal(np.sign(h['w']),np.sign(g['w']))
    assert np.isfinite(h['w']).all()
    return h

def sustained(rates,group,inds,sizes,training):
    """Average Huber of the 16 worst groups per adjacent second pair and movie.
    dL/dcounts goes equally to each group member. Split ties across times.
    """
    a,b=rates[:-1],rates[1:]
    z=np.maximum(np.minimum(a,b)-225.,0.)/50.
    k=min(16,z.shape[2])
    ix=np.argpartition(-z,k-1,axis=2)[:,:,:k]
    peak=np.take_along_axis(z,ix,axis=2)
    loss=np.where(peak<1,.5*peak**2,peak-.5).mean()
    if not training:return float(loss),None
    grad=np.zeros_like(z)
    np.put_along_axis(grad,ix,np.minimum(peak,1.)/(50.*peak.size),axis=2)
    u=np.zeros((len(a)+1,a.shape[1],len(sizes)),dtype='f')
    u[:-1,:,inds]=grad*((a<b)+.5*(a==b))/sizes[inds]
    u[1:,:,inds]+=grad*((b<a)+.5*(a==b))/sizes[inds]
    return float(loss),u.transpose(0,2,1)[:,group,:].copy()
