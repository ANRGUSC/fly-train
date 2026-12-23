import json
from pathlib import Path
import numpy as np
from hard import exact,reconcile
C=Path(__file__).resolve().parent

def test_exact_inclusive_cutoff():
    path=C/'secondary/results/secondary'
    axes=json.loads((path/'axes.json').read_text())
    left=np.array(axes['left'],bool)
    with np.load(path/'f1_0_01.npz') as f:z=dict(f)
    assert z['texture'][3]==77000083
    result=reconcile(z,z['spikes'],left,axes['conditions'],'fit')
    assert result['effects'][3,-1,0]==.5 and result['worker_effects'][3,-1,0]<.5
    assert result['regression'][3] and not result['worker_regression'][3]
    assert not result['stable'][3]

def test_both_yaws_and_one_spike_miss():
    names=['static','regressive','yaw_left','yaw_right']
    a=np.zeros((4,4,450,25),'B')
    left=np.arange(25)<13
    a[:,:,190,:]=2
    a[:,1,190,:]=3
    a[:,2,190]=np.where(left,3,1)
    a[:,3,190]=np.where(left,1,3)
    a[1,3,190,0]+=1
    a[2,1,190,24]-=1
    a[3,2,190,24]+=1
    hz,flags=exact(a,left,names)
    assert flags['yaw'].tolist()==[True,False,True,False]
    assert flags['regression'].tolist()==[True,True,False,True]
    np.testing.assert_array_equal(hz[0,2],[.5,-.5])

def test_recovery_equality():
    a=np.zeros((3,2,450,25),'B')
    a[:,:,60]=2
    a[:,:,190]=2
    a[:,:,401]=3
    a[1,1,401,0]+=1
    a[2,1,190]=14
    a[2,1,401]=4
    hz,flags=exact(a,np.arange(25)<13,['static','regressive'])
    assert flags['valid_recovery'].tolist()==[True,False,True]
