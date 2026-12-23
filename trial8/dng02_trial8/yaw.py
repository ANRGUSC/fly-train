"""Measurement decomposition of completed primary development evaluations."""
import numpy as np,pandas as pd
from dispatch import here,old,read
d=here/'primary/results/primary'
a=read(d/'axes.json')
names=a['conditions']
yl,yr=map(names.index,['yaw_left','yaw_right'])
g=dict(np.load(old/'provenance/graph.npz'))
ps=np.concatenate(list(a['probe'].values()))
labels=g['group_names'][g['group'][ps]]
left=g['left']
rows=[]
for key in ['original','december','0','MA_epoch3','MB_epoch3','MC_epoch3']+['MC_reset'+str(k) for k in range(9)]:
    total=[]
    for i in range(1,5):
        if not (d/f'f{i}_{key}_summary.json').exists():continue
        for j in range(5):
            f=d/f'f{i}_{key}_{j:02}'
            r=read(f.with_suffix('.json'))
            with np.load(f.with_suffix('.npz')) as z:
                scale=(r['gains']+[1.,1.])[:2]
                data={k:z[k] for k in ('spikes','probe','calcium','effects','texture','yaw','regression','stable','flagged_count')}
                data['net']=z['voltage_pulse'][:,:,:,:,1]*scale[0]-z['voltage_pulse'][:,:,:,:,2]*scale[1]
                total.append(data)
    if not total:continue
    z={k:np.concatenate([o[k] for o in total]) for k in total[0]}
    def diff(x):
        delta=x[:,:,175:275].mean(2)-x[:,:,25:125].mean(2)
        return delta-delta[:,:1]
    def sides(x):return np.stack([x[:,:,m].mean(-1) for m in (left,~left)],axis=2)
    hz=z['effects'];dif=hz[:,:,1]-hz[:,:,0]
    ca=z['calcium'][:,:,:,175:275].mean(-1)
    margins=np.column_stack((hz[:,yl,0],-hz[:,yl,1],-hz[:,yr,0],hz[:,yr,1]))
    hit=margins>=.5
    assert np.array_equal(hit.all(1),z['yaw'])
    metrics=dict(key=key,n=len(hz),paired=int(z['yaw'].sum()),rollover=int(((dif[:,yl]<0)&(dif[:,yr]>0)).sum()),
      signs=int((margins>0).all(1).sum()),left=int(hit[:,:2].all(1).sum()),right=int(hit[:,2:].all(1).sum()),
      regressive=int(z['regression'].sum()),stable=int(z['stable'].sum()))
    probes=diff(z['probe'])*50
    series={'spikes':hz,'calcium':ca,'input':sides(diff(z['net']))}
    for lab in ['LPi14','H2','LPi09','PS041','PS080','PS249']:
        series[lab]=np.stack([probes[:,:,labels==lab+'|'+s].mean(-1) for s in ('left','right')],axis=2)
    for name,data in series.items():
        for i,cond in [(yl,'yawL'),(yr,'yawR'),(names.index('regressive'),'Rg')]:
            for j,side in [(0,'L'),(1,'R')]:
                metrics[name+'_'+cond+'_'+side]=float(data[:,i,j].mean())
    rows.append(metrics)
out=here/'primary/analysis'
out.mkdir(exist_ok=True)
df=pd.DataFrame(rows)
df.to_csv(out/'direction.csv',index=False)
print(df.iloc[:,:14].round(3).to_string(index=False))
