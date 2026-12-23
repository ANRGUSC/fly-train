"""Descriptive within-side vs between-side contrast, no model intervention."""
from pathlib import Path
import numpy as np,pandas as pd
from dispatch import here,old,read
p=here/'primary/visual'
f=pd.concat([pd.read_csv(x) for x in p.glob('77*.csv')])
assert f.exact.all() and f.texture.nunique()==80
g=np.load(old/'provenance/graph.npz')
ix=read(here/'primary/results/primary/axes.json')['probe']['H2']
assert list(g['sides'][ix])==['left','right']
def count(cond):
    return np.bincount(g['post'][cond],weights=abs(g['w'][cond]),minlength=len(g['root']))[ix]
entry=np.isin(g['pre'],g['entry'])
W=count(g['w']!=0)
E=count(entry&(g['w']>0))
rows=[]
for off in [10,5]:
    for ty,mode in [('T4b','entry'),('T5b','entry'),('H2','exc')]:
        z=f[(f.offset==off)&(f['mode']==mode)&(f.type.str.startswith(ty+'|'))].pivot(index='texture',columns=['type','condition'],values='delta')
        l=z[ty+'|left'];r=z[ty+'|right']
        factors={'raw':[1,1]}
        if ty=='H2':factors.update(v2=np.sqrt(596/W),uniform_input=1/E)
        for method,(s,t) in factors.items():
            a=(l.yaw_left-l.static)*s;b=(l.yaw_right-l.static)*s;c=(r.yaw_left-r.static)*t;d=(r.yaw_right-r.static)*t
            rows.append(dict(offset=off,source=ty,measure=mode,method=method,left_weight=s,right_weight=t,
                left_prefers_R_and_right_prefers_L=int(((b>a)&(c>d)).sum()),R_dominates_yawleft=int((c>a).sum()),
                L_dominates_yawright=int((b>d).sum()),paired_order=int(((c>a)&(b>d)).sum())))
r=pd.DataFrame(rows)
print('H2 total and entry excitation',W,E)
print(r.iloc[:,[0,1,3,6,9]].to_string(index=False))
r.to_csv(p/'diagnosis.csv',index=False)
