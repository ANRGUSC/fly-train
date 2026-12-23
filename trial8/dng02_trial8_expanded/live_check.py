"""Read only current telemetry for the dedicated Colab session and match local checkpoints."""
import json,datetime as dt,sys,hashlib,time,numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from dispatch import cli,read,sha,here,W,account
arm=sys.argv[1]
assert arm in ('primary','secondary')
s='fb8e'+arm
base=here/arm
now=lambda:dt.datetime.now(dt.timezone.utc)
print('UTC',now().isoformat(),flush=True)
print(cli('status','-s',s).strip(),account(),flush=True)
with TemporaryDirectory() as tmp:
    def download(remote):
        p=Path(tmp)/Path(remote).name
        cli('download','-s',s,W+'/'+remote,p,timeout=60)
        return p
    index=download('deliver/index.jsonl')
    latest=json.loads(index.read_text().splitlines()[-1])
    assert latest['release']==sha(base/'release.json')
    print({k:latest[k] for k in ['arm','alive','exit','index','visual','baselines','updates']},'age s',round(time.time()-latest['utc']))
    log=download('gpu_cv.csv').read_text().strip().splitlines()
    print('Last nvidia-smi samples, utilization, memory, watts')
    print('\n'.join(log[-4:]))
    if log and log[-1][0].isdigit():
        sample=dt.datetime.strptime(log[-1].split(',')[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=dt.timezone.utc)
        print('Sample age (s)',round((now()-sample).total_seconds()))
        assert abs((now()-sample).total_seconds())<75,'Stale GPU telemetry'
    records=download('cv.log').read_text().strip().splitlines()
    if records:
        print('Worker',records[-1][:152])
        updates=[json.loads(l) for l in records if l.startswith('{') and '"post_update_gains"' in l and l.endswith('}')]
        checked=[]
        for r in updates[-2:]:
            fn=f'{r["prefix"]}_step{r["step"]:03d}'
            path='results/'+arm+'/'+fn
            rec=read(download(path+'.json'))
            assert rec['step']==r['step'] and rec['theta']==r['theta']
            assert rec['trace_sha256']==sha(download(path+'.npz'))
            local=base/(path+'.npz')
            backed=local.exists() and sha(local)==rec['trace_sha256'] and local.with_suffix('.json').exists() and read(local.with_suffix('.json'))==rec
            print('Checked',fn,rec['trace_sha256'][:14],rec['post_update_gains'],'backed up',backed)
            checked.append(rec)
        if len(updates)>1 and updates[-1]['prefix']==updates[-2]['prefix']:
            assert updates[-2]['step']+1==updates[-1]['step']
            np.testing.assert_allclose(updates[-1]['gains'],updates[-2]['post_update_gains'])
            prev,cur=checked
            g=np.array(cur['gradient'])
            assert np.isfinite(g).all()
            g=g/max(1.,np.linalg.norm(g))
            m=.9*np.array(prev['m'])+.1*g
            v=.999*np.array(prev['v'])+.001*g**2
            j=cur['step']
            theta=np.array(prev['theta'])-cur['eta']*(m/(1-.9**j))/(np.sqrt(v/(1-.999**j))+1.e-8)
            for k,arr in [('m',m),('v',v),('theta',np.clip(theta,-np.log(2),np.log(2)))]:
                np.testing.assert_allclose(cur[k],arr,atol=1e-10)
            print('Adam continuity OK, gains changed',cur['theta']!=prev['theta'])
