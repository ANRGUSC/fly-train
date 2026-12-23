from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import json, hashlib
import numpy as np
import torch
from design import sustained,scaled
from engine import prepared
from worker import decision,seeded_batches
from hard import exact,reconcile
from visual import Vision
from verify import check,oracle,fixture
from score import stats
old=Path('../dng02_trial7_study')
files=old/'provenance'
def test_sustained():
    group=np.array([0,0,1,2,2,2]); inds=np.array([0,2]);size=np.bincount(group)
    x=np.array([[300,290,400,256,270,281],[297,320,400,261,270,278],[10,8,400,80,90,75]],float)
    def calc(y,train):
        r=np.stack([np.bincount(group,weights=row)/size for row in y])[:,None,inds]
        return sustained(r,group,inds,size,train)
    v,d=calc(x,True)
    assert v>0 and np.all(d[:,2,:]==0)
    for idx in np.ndindex(x.shape):
        delta=np.zeros_like(x);delta[idx]=1.e-4
        assert np.isclose((calc(x+delta,False)[0]-calc(x-delta,False)[0])/2.e-4,d[idx+(0,)],atol=1e-7)
    assert calc(np.zeros_like(x),False)[0]==0
def test_groups():
    g=prepared(files/'graph.npz');g['channel']=np.array(json.loads(Path('channels.json').read_text()));h=scaled(g,.5)
    assert np.array_equal(g['w'],scaled(g,0.)['w'])
    assert np.array_equal(np.sign(h['w']),np.sign(g['w'])) and np.any(abs(h['w'])<abs(g['w']))
    assert np.array_equal(g['post'],h['post'])
    entry=np.isin(h['pre'],h['entry'])
    assert np.array_equal(h['classes']>0,entry) and set(h['classes'])==set(range(5))
    n=len(h['root'])
    total=lambda w:np.bincount(h['post'],weights=w,minlength=n)
    rec=total(np.maximum(h['w'],0)*(~entry));rec[h['desc']]*=5
    assert rec.max()<150.001
    v=total(np.maximum(h['w'],0)*entry)
    ix=json.loads(str(h['probe']))['H2']
    assert np.isclose(v[ix[0]],v[ix[1]])
    np.testing.assert_array_equal(h['w'][entry],scaled(g,1.)['w'][entry])
    np.testing.assert_array_equal(h['w'][~entry],scaled(g,1.5)['w'][~entry])
def test_visual():
    torch.set_num_threads(1)
    v=Vision(files)
    f=np.load(files/'fixture.npz')
    raw=v.update(torch.from_numpy(f['movie']),v.grey,raw=True).numpy()
    np.testing.assert_array_equal((10+raw).clip(0,150),f['expected'])
    assert np.all((5+raw).clip(0,150)<=f['expected'])
def test_oracle():
    assert len(check()['reference_gradient'])==20
def test_count():
    d=old/'continuation/secondary/results/secondary'
    z=dict(np.load(d/'f1_0_01.npz'))
    axes=json.loads((d/'axes.json').read_text())
    reconcile(z,z['spikes'],np.array(axes['left']),axes['conditions'],'fit')
    j=list(z['texture']).index(77000083)
    assert z['regression'][j] and not z['stable'][j]
def test_choice():
    def s(stable=80,rmse=.09,yaw=72,reg=64):
        return dict(stable=stable,mean_rmse=rmse,yaw=yaw,regressive=reg,constant_zero=.11,constant_training=.11,loss=.3,se=.1)
    scores=dict(original=s(rmse=.1),december=s(rmse=.1001),E=s())
    assert decision(scores,'primary')['selected']=='E' and decision(scores,'primary')['eligible']
    scores['E']=s(yaw=0)
    assert not decision(scores,'primary')['eligible'] and decision(scores,'secondary')['eligible']
    scores['E']=s(stable=79)
    assert decision(scores,'secondary')['selected'] is None
