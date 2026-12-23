"""Development-only descriptive outputs for the frozen v2 protocol."""
from pathlib import Path
import sys,os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from dispatch import read,here,old,sha,design
sys.path.insert(0,str(here/'src'))
from score import calcium_metrics,endpoint
from hard import exact
from design import models

def make(arm):
    assert arm in ['secondary','primary']
    d=here/arm/'results'/arm
    out=here/arm/'analysis';out.mkdir(exist_ok=True)
    if not (d/'axes.json').exists():return
    axes=read(d/'axes.json')
    names=axes['conditions']
    assert (arm=='primary')==('yaw_left' in names)
    target=dict(np.load(old/'provenance'/f'{arm}.npz'))
    y=np.stack([target[k][25:125].T for k in names[1:]])
    train=[];summary=[];raw=[];side=[];cells=[];probes=[];flags=[];folds=[];curves={}
    g=dict(np.load(old/'provenance/graph.npz'))
    left=g['left']
    groups=g['group_names'][g['group_names']!='ENTRY']
    probes_ids=np.concatenate(list(axes['probe'].values()))
    labels=g['group_names'][g['group'][probes_ids]]
    for f in sorted(d.glob('f?_M*_step*.json')):
        r=read(f)
        train.append(dict(model=r['prefix'].split('_M')[1],fold=int(f.stem[1]),step=r['step'],seed=r['seed'],loss=r['loss'],norm=r['norm'],eta=r['eta'],
            elapsed=sum(r[k] for k in ('prepare_s','forward_s','replay_s','scoring_s')),**r['terms'],**{f'gain{i}':v for i,v in enumerate(r['post_update_gains'])}))
    if train:
        ff=pd.DataFrame(train)
        ff.to_csv(out/'training.csv',index=False)
        fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
        for name,df in ff[ff.fold>0].groupby('model'):
            dd=df.groupby('step')[['loss','sustained']].mean()
            for a,k in zip(ax,dd.columns):
                a.plot(dd.index,dd[k],label=name);a.set(title=k.capitalize(),xlabel='Training update');a.legend()
        fig.savefig(out/'learning.png',dpi=165);plt.close(fig)
    keys=['original','december','0']+[f'M{k}_epoch3' for k in models]+sorted({f.stem[3:-8] for f in d.glob('f1_M*_reset*_summary.json')})
    for k in keys:
        tag={'0':'M0','MA_epoch3':'A','MB_epoch3':'B','MC_epoch3':'C','MD_epoch3':'D'}.get(k,k)
        records=[]
        for i in range(1,5):
            for j in range(5):
                path=d/f'f{i}_{k}_{j:02}.json'
                if not path.exists() or not path.with_suffix('.npz').is_file():continue
                r=read(path)
                assert sha(path.with_suffix('.npz'))==r['digest'] and r['seed']==7
                with np.load(path.with_suffix('.npz')) as z:
                    rec={x:z[x] for x in ('texture','spikes','calcium','saturated','baseline','drift','recovery','valid_baseline','valid_drift','valid_recovery','stable','flagged_count','flagged_groups','vmin','vmax','peak_cell','probe')}
                    rec['fold']=np.full(4,i)
                    records.append(rec)
        if len(records)!=20:continue
        z={key:np.concatenate([e[key] for e in records]) for key in records[0]}
        assert len(set(z['texture']))==80
        changes,hard=exact(z['spikes'],left,names)
        z.update(hard)
        for fold in range(1,5):
            sel=z['fold']==fold
            m,_=endpoint({key:t[sel] for key,t in z.items()},target,names)
            folds.append(dict(model=tag,fold=fold,**m))
        m,details=endpoint(z,target,names)
        sat=z['saturated'].any(1)
        summary.append(dict(model=tag,**m,baseline=z['valid_baseline'].sum(),drift=z['valid_drift'].sum(),
            recovery=z['valid_recovery'].sum(),unsaturated=(~sat).sum(),static_groups=z['flagged_count'][:,0].mean(),
            minimum_mV=z['vmin'].min(),maximum_mV=z['vmax'].max(),peak_cell_Hz=z['peak_cell'].max()))
        if 'reset' in k:continue
        c=z['calcium'].astype(float)
        cal=calcium_metrics(c[:,1:,:,175:275],y)
        spikes=z['spikes'].astype(np.int32)
        rates=np.stack([spikes[:,:,:,mask].mean(-1)*50 for mask in (left,~left)],axis=2)
        curves[tag]=(rates.mean(0),c.mean(0))
        flag=np.unpackbits(z['flagged_groups'],axis=2)[:,:,:len(groups)]
        assert np.array_equal(flag.sum(2),z['flagged_count'])
        s=spikes[:,:,175:275].sum(2)-spikes[:,:,25:125].sum(2)
        h=(s-s[:,:1])/2
        p=z['probe'].astype(np.int32)
        t=p[:,:,175:275].sum(2)-p[:,:,25:125].sum(2)
        for j,name in enumerate(names):
            for idx in np.flatnonzero(flag[:,j].sum(0)>0):
                flags.append(dict(model=tag,condition=name,group=groups[idx],n=flag[:,j,idx].sum()))
            for label in np.unique(labels):
                mask=labels==label
                probes.append(dict(model=tag,group=label,condition=name,baseline=p[:,j,50:150,mask].sum()/(160*mask.sum()),
                    adjusted=(t[:,j][:,mask]-t[:,0][:,mask]).mean()/2))
            for ix,index in enumerate(g['dn']):
                cells.append(dict(model=tag,condition=name,root=g['root'][index],index=index,side=g['sides'][index],mean_Hz=h[:,j,ix].mean(),baseline_Hz=spikes[:,j,50:150,ix].sum()/160))
            for l,label in enumerate(['left','right']):
                if j:
                    side.append(dict(model=tag,condition=name,side=label,adjusted=changes[:,j,l].mean(),predicted=c[:,j,l,175:275].mean(),
                      adjusted_calcium=(c[:,j,l,175:275]-c[:,0,l,175:275]).mean(),target=y[j-1,l].mean(),**{k:v[j-1,l] for k,v in details.items()}))
                for i,tid in enumerate(z['texture']):
                    row=dict(model=tag,fold=z['fold'][i],seed=7,texture=tid,condition=name,side=label,
                        baseline=z['baseline'][i,j,l],drift=z['drift'][i,l],recovery=z['recovery'][i,j,l],adjusted=changes[i,j,l],
                        RminusL=changes[i,j,1]-changes[i,j,0],paired_yaw=int(hard['yaw'][i]) if 'yaw' in hard else None,
                        bilateral_regressive=int(hard['regression'][i]),stable=int(z['stable'][i]),saturated_groups=z['flagged_count'][i,j],
                        minimum_mV=z['vmin'][i,j],maximum_mV=z['vmax'][i,j])
                    if j:row.update({k:v[i,j-1,l] for k,v in cal.items()})
                    raw.append(row)
    for key,rows in [('scores',summary),('folds',folds),('trials',raw),('sides',side),('cells',cells),('probes',probes),('saturation',flags)]:
        if rows:pd.DataFrame(rows).to_csv(out/(key+'.csv'),index=False)
    for key,(rate,cal) in curves.items():
        fig,axes=plt.subplots(len(names)-1,2,figsize=(11,2.25*(len(names)-1)),layout='constrained')
        for j,name in enumerate(names[1:],1):
            for a in axes[j-1]:
                a.axvspan(0,3,color='#e5edf0',alpha=.7);a.axhline(0,color='gray',lw=.6)
                a.spines[['top','right']].set_visible(False)
            for l,(lab,color) in enumerate([('Left','#14737e'),('Right','#b34f1b')]):
                d=rate[j,l]-rate[0,l]
                d=d.reshape(90,5).mean(1)
                axes[j-1,0].plot(np.arange(90)/10-2.95,d,color=color,label=lab)
                axes[j-1,1].plot(np.arange(450)/50-3,cal[j,l],color=color,label=lab)
                axes[j-1,1].plot(np.arange(150)/50,target[name][:,l],color=color,ls='--',label=lab+' target')
            axes[j-1,0].set_ylabel(name.replace('_',' ')+'\nΔ Hz/cell')
        axes[0,0].set_title('DNg02 spikes relative to static · 100 ms bins')
        axes[0,1].set_title('Predicted calcium and published means')
        for a in axes[-1]:a.set_xlabel('Time from motion onset (s)')
        for a in axes[0]:a.legend(fontsize=8,ncol=2)
        fig.suptitle(f'Trial 8 follow-up   /   {arm}   /   {key}   /   80 out-of-fold textures, seed 7')
        fig.savefig(out/(key+'.png'),dpi=135);plt.close(fig)
    if summary:print(pd.DataFrame(summary)[['model','n','yaw','regressive','stable','recovery','unsaturated','static_groups','mean_rmse']].to_string(index=False))
if __name__=='__main__':make(sys.argv[1])
