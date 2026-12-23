"""Family E. No stimulus identity or anatomy-free readout."""
import numpy as np

POOLS=('recurrent','visual_recipient','DNg02_afferent','DNg02')
NAMES=tuple('excitatory_'+p for p in POOLS)+tuple('inhibitory_'+p for p in POOLS)+tuple('T4T5_'+c for c in 'abcd')+tuple('membrane_'+p for p in POOLS)+tuple('threshold_gap_'+p for p in POOLS)
SIGMA=np.array([.35]*8+[.25]*4+[.30]*4+[.25]*4)
BLOCKS=(slice(0,8),slice(8,12),slice(12,16),slice(16,20))
def regions(g):
    pre,post=g['pre'],g['post']
    labels=np.zeros(len(g['root']),dtype=np.int32)
    labels[post[np.isin(pre,g['entry'])]]=1
    labels[pre[np.isin(post,g['dn'])]]=2
    labels[g['dn']]=3
    labels[g['entry']]=0  # externally clamped, absent from the ODE
    return labels

def parameters(theta):
    z=np.exp(np.asarray(theta))
    assert z.shape==(20,)
    return dict(zip(NAMES,np.r_[z[:12],20*z[12:16],-52+7*np.sqrt(z[16:])].tolist()))

def ablate(theta,i):
    z=theta.copy()
    if i<4:z[BLOCKS[i]]=0.
    elif i==4:
        # collapse class effects to the four geometric means, preserve channel gains
        for k in (0,4,12,16): z[k:k+4]=z[k:k+4].mean()
    elif i==5:z[:]=0.
    else:raise ValueError(i)
    return z
