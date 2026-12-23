"""Optimistic post-hoc yaw feasibility diagnostic on development spikes.
Each texture may use any convex mixture on each side, shared for both yaw
directions of that pair. Neither weights nor outputs enter any simulator.
"""
import numpy as np,pandas as pd
from dispatch import here,read,sha
from scipy.optimize import linprog
d=here/'primary/results/primary';a=read(d/'axes.json');left=np.array(a['left'])
names=a['conditions'];rows=[]
for k in ['original','december','0','MA_epoch3','MB_epoch3','MC_epoch3']+['MC_reset'+str(i) for i in range(9)]:
    fs=sorted(d.glob(f'f?_{k}_??.npz'))
    if len(fs)!=20:continue
    for f in fs:
        assert sha(f)==read(f.with_suffix('.json'))['digest']
        with np.load(f) as z:
            sp=z['spikes'].astype(np.int32)
            x=sp[:,:,175:275].sum(2)-sp[:,:,25:125].sum(2)
            x-=x[:,:1].copy()
            for j,tid in enumerate(z['texture']):
                result=dict(key=k,texture=tid,fold=f.name[1])
                for label,mask,sign in [('left',left,1),('right',~left,-1)]:
                    mat=np.stack((x[j,names.index('yaw_left'),mask]*sign,-x[j,names.index('yaw_right'),mask]*sign))
                    n=int(mask.sum())
                    # Maximize the smaller signed margin with a single convex mixture, in net spikes per two seconds.
                    o=linprog(np.r_[np.zeros(n),-1],A_ub=np.column_stack((-mat,np.ones(2))),b_ub=np.zeros(2),
                              A_eq=[np.r_[np.ones(n),0]],b_eq=[1],bounds=[(0,1)]*n+[(None,None)],method='highs')
                    assert o.success
                    result[label]=float(-o.fun/2)
                    assert result[label]>=mat.mean(1).min()/2-1.e-7
                rows.append(result)
t=pd.DataFrame(rows)
t['possible']=(t[['left','right']].min(axis=1)>=.5-1.e-7)
t['any_positive']=(t[['left','right']].min(axis=1)>1.e-7)
out=here/'primary/analysis'
t.to_csv(out/'optimistic_by_texture.csv',index=False)
c=t.groupby('key')[['possible','any_positive']].sum()
c.to_csv(out/'optimistic_limits.csv')
print(c)
