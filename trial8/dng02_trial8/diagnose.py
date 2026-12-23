"""Explore where the remaining saturation is coming from on development movies."""
from pathlib import Path
import numpy as np,pandas as pd,sys,json
from dispatch import old,here,read
arm=sys.argv[1]
assert arm in ('secondary','primary')
dest=here/arm/'analysis'
sat=pd.read_csv(dest/'saturation.csv')
g=dict(np.load(old/'provenance/graph.npz'))
neur=pd.read_csv(here.parent/'data/flywire783/fly_neurons_real.csv.gz')
assert np.array_equal(neur.root_id,g['root'])
gn=g['group_names'][g['group']]
pre,post,w=g['pre'],g['post'],g['w']
group=g['group'];labels=g['group_names']
entry=np.isin(pre,g['entry'])
neg=neur.nt_type.isin(['GLUT','GABA']).values[pre]
pos=(neur.nt_type=='ACH').values[pre]
typed=neg|pos
contradiction=((w<0)&pos)|((w>0)&neg)
def grouped(arr,weights):
    return np.bincount(arr,weights,minlength=len(labels))
size=grouped(group,None)
def inputs(mask):
    return grouped(group[post[mask]],abs(w[mask]))/size
for tag in sorted(set(sat.model)&{'M0','A','B','C'}):
    rows=sat[(sat.model==tag)&(sat.condition=='static')].set_index('group').n
    counts=rows.reindex(labels,fill_value=0).values
    persist=counts==80
    hot=persist[group[pre]]
    m=dict(group=labels,count=counts,size=size,all_input=inputs(w!=0),positive=inputs(w>0),negative=inputs(w<0),
        from_mapped=inputs(entry),from_persistent_positive=inputs(hot&(w>0)),from_persistent_negative=inputs(hot&(w<0)),
        opposite_prediction=inputs(contradiction),positive_from_predicted_inhibitory=inputs((w>0)&neg))
    df=pd.DataFrame(m)
    df=df[df.group!='ENTRY'].sort_values(['count','from_persistent_positive'],ascending=False)
    df.to_csv(dest/f'group_diagnostic_{tag}.csv',index=False)
    mask=hot&persist[group[post]]&(w>0)
    print(tag,persist.sum(),'always sat. Direct visual groups',int((persist&(m['from_mapped']>0)).sum()),
          'persistent to persistent positive signed count',int(w[mask].sum()),'from negative presynaptic prediction',int(w[mask&neg].sum()))
    rows=pd.DataFrame(dict(source=gn[pre[mask]],destination=gn[post[mask]],neuron_nt=neur.nt_type.values[pre[mask]],signed_weight=w[mask]))
    rows.groupby(['source','destination','neuron_nt'],dropna=False).signed_weight.sum().sort_values(ascending=False).to_csv(dest/f'loops_{tag}.csv')
