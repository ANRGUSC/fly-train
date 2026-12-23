"""Trial 8 interventions. Grouping and strength are fixed by the original graph."""
import numpy as np

# Degrees of freedom, exponent, visual offset
models={'E':(20,.5,5.)}

def scaled(g,alpha):
    # Zero is exact historical graph. .5 is D. 1 bypasses recurrent compression.
    # 1.5 bypasses visual afferent equalization. Both controls retain the v2 transform.
    assert alpha in (0.,.5,1.,1.5)
    if alpha==0:return g
    n=len(g['root'])
    pre,post,w=g['pre'],g['post'],g['w']
    entry=np.isin(pre,g['entry'])
    incoming=lambda values:np.bincount(post,weights=values,minlength=n)
    strength=incoming(abs(w))
    valid=strength>0
    valid[g['entry']]=False
    assert np.quantile(strength[valid],.9)==596.
    base=np.sqrt(596/np.maximum(596,strength))
    base[g['entry']]=1.
    w0=w*base[post]
    # For classes represented on both sides, equalize mean positive
    # mapped drive per connected target. Recipient class is defined a priori.
    visual=incoming(np.maximum(w0,0)*entry)
    glabel=g['group_names']
    typ= np.array([name.split('|')[0] for name in glabel])[g['group']]
    side=g['sides']
    vis_gain=np.ones(n)
    use=(visual>0)&np.isin(side,['left','right'])&(typ!='?')&(typ!='ENTRY')
    if alpha!=1.5:
        unique,inverse=np.unique(typ[use],return_inverse=True)
        inv=np.full(n,-1);inv[use]=inverse
        def means(s):
            select=use&(side==s)
            return np.bincount(inv[select],weights=visual[select],minlength=len(unique))/np.maximum(1,np.bincount(inv[select],minlength=len(unique)))
        l,r=means('left'),means('right')
        for lab,denom in [('left',l),('right',r)]:
            ix=use&(side==lab)
            factors=np.where((l>0)&(r>0),np.sqrt(l*r)/np.maximum(denom,1.e-9),1.)
            vis_gain[ix]=np.clip(factors[inv[ix]],.5,2.)
    # Shared postsynaptic factor for both signs of recurrent input.
    # Measure effective excitation after the inherited 5x descending multiplier.
    recurrent=incoming(np.maximum(w0,0)*(~entry))
    recurrent[g['desc']]*=5.
    ratio=150./np.maximum(150.,recurrent) if alpha!=1. else np.ones(n)
    new=(w0*np.where(entry,vis_gain[post],ratio[post])).astype('f')
    assert np.array_equal(np.sign(w),np.sign(new)) and np.isfinite(new).all()
    labels=np.zeros(n,dtype=np.int32)
    labels[g['entry']]=g['channel']
    assert np.all((labels[g['entry']]>=1)&(labels[g['entry']]<=4))
    return dict(g,w=new,classes=labels[pre])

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
