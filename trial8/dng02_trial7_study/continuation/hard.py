"""Exact hard endpoints for two-second windows, independent of gradient arithmetic."""
import numpy as np

def exact(spikes,left,names):
    assert spikes.shape[1:]==(len(names),450,25)
    assert names[0]=='static' and len(left)==25 and left.sum()==13 and left.dtype==np.bool_
    assert np.issubdtype(spikes.dtype,np.integer)
    assert (spikes[:,:,:150]==spikes[:,:1,:150]).all()
    cells=np.array([13,12],dtype=np.int64)
    def counts(start,end):
        s=spikes[:,:,start:end].sum(2,dtype=np.int64)
        return np.stack([s[...,m].sum(-1) for m in (left,~left)],axis=-1)
    pre=counts(25,125)
    baseline=counts(50,150)
    win=counts(175,275)
    rec=counts(400,450)
    drift=(win-pre)[:,0]
    adj=win-pre-drift[:,None,:]
    # Signed margin 0.5 Hz/cell in two seconds is exactly one net spike per cell.
    def bounds(q):return (q*5>=cells)&(q<=300*cells)
    data=dict(regression=(adj[:,names.index('regressive')]>=cells).all(1),
         valid_baseline=bounds(baseline).all((1,2))&bounds(win[:,0]).all(1),
         valid_drift=(abs(drift)<=20*cells).all(1),
         valid_recovery=(2*abs(2*rec-baseline)<=np.maximum(8*cells,abs(win-baseline))).all((1,2)))
    if 'yaw_right' in names:
        # Opposite 0.5 margins already imply both signed 1 Hz differential margins.
        yl=adj[:,names.index('yaw_left')]*[1,-1]
        yr=adj[:,names.index('yaw_right')]*[-1,1]
        data['yaw']=(yl>=cells).all(1)&(yr>=cells).all(1)
    return adj/(2*cells),data

def reconcile(z,spikes,left,names,mode):
    hz,flags=exact(spikes,left,names)
    np.testing.assert_allclose(hz,z['effects'],rtol=0,atol=5e-5)
    # Check that the original row agrees with its own signed float comparisons.
    x=z['effects']
    assert np.array_equal(z['regression'],(x[:,names.index('regressive')]>=.5).all(1))
    if 'yaw' in flags:
        yl=x[:,names.index('yaw_left')]
        yr=x[:,names.index('yaw_right')]
        old=(yl[:,0]>=.5)&(yl[:,1]<=-.5)&(yr[:,0]<=-.5)&(yr[:,1]>=.5)&(yr[:,1]-yr[:,0]>=1)&(yl[:,0]-yl[:,1]>=1)
        assert np.array_equal(old,z['yaw'])
    z['worker_effects']=z['effects']
    z['effects']=hz
    if mode in ('original','december'):
        z['vmin']=z['vmin']*1000.;z['vmax']=z['vmax']*1000.
    physiological=(z['vmin']>=-70.01).all(1)&(z['vmax']<=.01).all(1)&~z['saturated'].any(1)
    flags['stable']=physiological&flags['valid_baseline']&flags['valid_drift']&flags['valid_recovery']
    for k,v in flags.items():
        z['worker_'+k]=z[k]
        z[k]=v
    return z
