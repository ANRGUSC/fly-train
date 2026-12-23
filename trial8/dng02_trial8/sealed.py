"""Single-access scoring, packaged separately. Requires a release pinned after CV."""
import hashlib, os, json, sys, time
from pathlib import Path
import numpy as np
from engine import sha, save, write, Experiment, setup
from worker import combine
from score import bootstrap, endpoint, calcium_metrics

def evaluate_models(final,registry,folder):
    # The lock record lives on persistent storage, outside ephemeral GPU scratch.
    assert final['registry']==sha(registry)
    spec=json.loads(registry.read_text())
    for name,digest in final['files'].items():
        assert sha(Path(name))==digest
    assert final['primary']['eligible'] and final['primary']['selected'] in ('A','B','C')
    assert final['cv_accepted'] and final['resources_reserved'] and final['integrity_passed']
    assert folder.is_dir()
    record=folder/'CONSUMED.json'
    with record.open('x') as f:
        json.dump({'start':time.time(),'decision':final},f)
        f.flush();os.fsync(f.fileno())
    ids=spec['manifest']['locked_texture_ids']
    seeds=spec['manifest']['neural_seeds']['locked']
    assert len(set(ids))==20 and seeds==[11,13]
    env=setup()
    exp=Experiment(Path.cwd(),'primary',ids,final=True)
    exp.preflight()
    models={'original':[],'december':[],'M0':[],'primary':final['primary']['theta']}
    if final.get('secondary',{}).get('eligible'):models['secondary']=final['secondary']['theta']
    dest=folder/'sealed_raw'
    dest.mkdir(mode=0o700)
    results={}
    for name,t in models.items():
        if name in ('primary','secondary'):
            exp.configure(final[name]['alpha'],final[name]['offset'])
        else:exp.configure(0,10)
        summary={}
        mode=name if name in ('original','december') else 'fit'
        seedblocks=[]
        for seed in seeds:
            parts=[]
            for start in range(0,len(ids),4):
                row,obs,_=exp.evaluate(ids[start:start+4],seed,np.array(t),mode)
                save(dest/f'{name}_{seed}_{start}.npz',**obs)
                write(dest/f'{name}_{seed}_{start}.json',row)
                parts.append({k:v for k,v in obs.items() if k not in ('probe','voltage_pulse')})
            z=combine(parts);seedblocks.append(z)
            summary[str(seed)],detail=endpoint(z,exp.target,exp.names)
            save(dest/f'{name}_{seed}_sides.npz',**detail)
        z=combine(seedblocks)
        summary['pooled'],detail=endpoint(z,exp.target,exp.names)
        save(dest/f'{name}_pooled_sides.npz',**detail)
        y=np.stack([exp.target[k][25:125].T for k in exp.names[1:]])
        x=z['calcium'][:,1:,:,175:275].astype('float64').reshape(2,20,8,2,100)
        save(dest/f'{name}_per_texture.npz',**calcium_metrics(x,y))
        for label in ('yaw','regression'):
            pair=z[label].reshape(2,20).astype(float)
            idx=np.random.default_rng(820261220).integers(0,20,(10000,20))
            summary[label+'_texture_ci']=np.percentile(pair.mean(0)[idx].mean(1),[2.5,97.5]).tolist()
            summary[label+'_agreement']=float(np.mean(pair[0]==pair[1]))
            summary[label+'_leave_one_out']=((pair.sum()-pair.sum(0))/38.).tolist()
        if name=='original':base=x.mean(0)
        summary['rmse_improvement_ci']=bootstrap(base,x.mean(0),y).tolist()
        results[name]=summary
    passed=True
    for key,mult in [('11',1),('13',1),('pooled',2)]:
        a=results['primary'][key]
        passed&=a['yaw']>=18*mult and a['regressive']>=16*mult and a['stable']==20*mult
        passed&=a['mean_rmse']<=.90*results['original'][key]['mean_rmse']
        passed&=a['mean_rmse']<min(a['constant_training'],a['constant_zero'],results['december'][key]['mean_rmse'])
    passed&=results['primary']['rmse_improvement_ci'][0][0]>=0
    zero_shot=all(results['secondary'][k]['yaw']>=18 for k in ['11','13']) if 'secondary' in results else None
    write(folder/'complete.json',dict(primary=passed,secondary_yaw=zero_shot,results=results,environment=env,
                                     hashes={p.name:sha(p) for p in dest.iterdir()}))

if __name__=='__main__':
    path=Path(sys.argv[1])
    if sha(path)!=os.environ['FB7_FINAL_PIN']:raise SystemExit('Final release mismatch')
    evaluate_models(json.loads(path.read_text()),Path(sys.argv[2]),Path(sys.argv[3]))
