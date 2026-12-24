"""Pre-stage the exact registered development tensors when a complete reference is present."""
from pathlib import Path
import hashlib,json,subprocess,time,os
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())

def make_index(home,arm,reference):
    assert arm in ('secondary','primary')
    ids=[i for fold in read(home.parent/'dng02_trial7_design/development.json')['folds'] for i in fold['validation']]
    assert len(ids)==len(set(ids))==80
    movies={}
    for tid in ids:
        if arm=='secondary':
            source=reference/'secondary/results/secondary'/f'{tid}.json'
            if not source.exists():return
            row=read(source)
        else:
            path=reference/'development_cache'/f'{tid}.json'
            if not path.exists():return
            row=read(path)['meta']
        assert row['texture']==tid
        names=list(row['release'])
        assert names[0]=='static' and len(names)==(9 if arm=='primary' else 7)
        assert ('yaw_left' in names)==('yaw_right' in names)==(arm=='primary')
        movies[str(tid)]={k:row[k] for k in ('bitmap','release')}
    return dict(arm=arm,movies=movies)
def prefill(home,arm,name,remote,cli):
    if os.getenv('FB8_SERIAL_INPUTS')=='1':return
    ref=home.parent/'dng02_trial8_followup'
    src=home/'cache_device.py'
    index=home/f'{arm}_cache_index.json'
    if not index.exists():
        docs=make_index(home,arm,ref)
        if not docs:
            print('No complete reference. Use registered CPU preparation.',flush=True)
            return
        index.write_text(json.dumps(docs))
    assert read(index)['arm']==arm
    assert sha(home/'src/visual.py')=='757c721d7c5cc589e50c0128d7b6ba43c266330188d084f60e0d7af19e91a861'
    print('Preparing exact cache',arm,sha(index),flush=True)
    for file,dest in [(src,'cache_device.py'),(index,'cache_index.json')]:
        cli('upload','-s',name,file,remote+'/'+dest,timeout=90)
    code=f"""
import subprocess,sys,hashlib
from pathlib import Path
w8=Path({remote!r})
assert not (w8/'cv.pid').exists()
assert hashlib.sha256((w8/'cache_device.py').read_bytes()).hexdigest()=={sha(src)!r}
assert hashlib.sha256((w8/'cache_index.json').read_bytes()).hexdigest()=={sha(index)!r}
with (w8/'cache.log').open('wb') as f8:
    rc8=subprocess.run([sys.executable,'-u','cache_device.py'],cwd=w8,stdout=f8,stderr=subprocess.STDOUT).returncode
(w8/'cache.status').write_text(str(rc8))
print('cache_ready',rc8)
"""
    output=''
    try:output=cli('exec','-s',name,'--timeout','1050',code=code,timeout=1100)
    except (subprocess.TimeoutExpired,RuntimeError):print('Check cache receipt independently',flush=True)
    root=home/arm
    for attempt in range(6):
        try:
            cli('download','-s',name,remote+'/cache.status',root/'cache.status',timeout=30)
            break
        except (RuntimeError,subprocess.TimeoutExpired):
            if attempt==5:raise
            time.sleep(10)
    cli('download','-s',name,remote+'/cache.log',root/'cache.log',timeout=60)
    if (root/'cache.status').read_text()!='0':
        # The frozen CPU preparer recomputes any missing entries. A file is saved
        # by the accelerator only after all conditions match the original bitwise.
        print('Cache prefill incomplete. Falling back to pinned CPU worker.',flush=True)
        return
    path=root/'cache_progress.json'
    cli('download','-s',name,remote+'/cache_progress.json',path,timeout=45)
    rec=read(path)
    assert rec['count']==80 and rec['arm']==arm and rec['sha256']==sha(index)
    session=max((x for x in root.iterdir() if x.name.isdigit() and (x/'meter.json').exists()),key=lambda x:int(x.name))
    (session/'prefill.json').write_text(json.dumps(dict(**rec,script=sha(src))))
    print('Cached 80/80. All raw tensor hashes verified.',rec['seconds'],flush=True)
