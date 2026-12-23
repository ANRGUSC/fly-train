"""Run the paid computation as a foreground notebook task and export sequential shards."""
import json,time,subprocess,sys,os,hashlib,io,zipfile,traceback,contextlib
from pathlib import Path
from snapshot import snapshot
def atomic(p,data):
    f=p.with_suffix('.tmp');f.write_bytes(data);f.replace(p)
def stream(root,arm,pin,seconds):
    w=Path(root);os.chdir(w)
    assert hashlib.sha256((w/'release.json').read_bytes()).hexdigest()==pin
    streamdir=w/'deliver'
    streamdir.mkdir(exist_ok=False)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1',
        FB8_PIN=pin,
        FB7_STOP_UTC=str(time.time()+seconds),FLYBRAIN_APPROVED_RELEASE_SHA256=pin)
    with (w/'cv.log').open('a') as f:
        cmd=[sys.executable,'job.py']
        proc=subprocess.Popen(cmd,cwd=w,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        (w/'cv.pid').write_text(str(proc.pid))
        idx=0;ack=None
        while True:
            ret=proc.poll()
            if ret is not None:atomic(w/'cv.exit',str(ret).encode())
            out=io.StringIO()
            with contextlib.redirect_stdout(out):snapshot(w,arm,pin,ack)
            row=json.loads(out.getvalue().split('FB8SYNC ')[1])
            if row['files']:
                os.replace(w/'snapshot.zip',streamdir/f'{idx:05d}.zip')
                row.update(index=idx,release=pin)
                with (streamdir/'index.jsonl').open('a') as fd:
                    fd.write(json.dumps(row)+'\n')
                print(arm,idx,row['visual'],row['updates'],row['baselines'],row['exit'],flush=True)
                idx+=1
            ack=row['hash']
            if row['backlog']:continue
            if ret is not None:break
            try:proc.wait(timeout=120)
            except subprocess.TimeoutExpired:pass
        if ret:raise RuntimeError('Worker exit '+str(ret))
