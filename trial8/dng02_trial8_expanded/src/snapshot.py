"""Collect a bounded delta, limited to the registered development job."""
from pathlib import Path
import hashlib, json, time, os, zipfile

def snapshot(root, arm, pin, acknowledged):
    def sha(b):
        return hashlib.sha256(b).hexdigest()
    root=Path(root)
    assert arm in ('secondary','primary') and sha((root/'release.json').read_bytes())==pin
    assert json.loads((root/'development_plan.json').read_text())['arm']==arm
    base=root/'results'/arm
    progress=root/'cv.exit'
    exitcode=int(progress.read_text()) if progress.exists() and progress.stat().st_size else None
    allowed={str(t) for f in json.loads((root/'development.json').read_text())['folds'] for t in f['validation']}
    files=[]
    for p in sorted(base.glob('*.json')):
        assert not p.is_symlink()
        if p.stem.isdigit():assert p.stem in allowed
        if p.name in ('cv.json','selection.json','final.json'):continue
        if p.is_file():
            files.append(p)
            trace=p.with_suffix('.npz')
            if trace.is_file(): files.append(trace)
    for p in sorted(base.glob('*.npz')):
        if not p.with_suffix('.json').is_file() and (p.name.endswith('_metrics.npz') or p.name.startswith('cv_')):
            files.append(p)
    for p in [base/'cv.json',base/'selection.json',base/'final.json', root/'results'/f'{arm}_cv_environment.json',root/'results'/'events.jsonl',root/'gpu_cv.csv',root/'cv.log',progress]:
        if p.exists(): files.append(p)
    checkpoint=root/'sent.json'
    sent=json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
    pending=root/'pending.json'
    if pending.exists():
        last=json.loads(pending.read_text())
        if acknowledged==last['hash']:
            sent.update(last['sent'])
            tmp=checkpoint.with_suffix('.tmp')
            tmp.write_text(json.dumps(sent))
            tmp.replace(checkpoint)
    payload={}
    signatures={}
    total=0
    backlog=False
    for p in files:
        assert p.resolve().is_relative_to(root) and not p.is_symlink()
        path=str(p.relative_to(root))
        st=p.stat()
        key=[st.st_mtime_ns,st.st_size]
        if sent.get(path)==key:continue
        if total and total+st.st_size>23000000:
            backlog=True
            break
        data=p.read_bytes()
        if p.name=='events.jsonl':data=data[:data.rfind(b'\n')+1]
        payload[path]=data
        signatures[path]=key
        total+=len(data)
    pack=root/'snapshot.zip'
    with zipfile.ZipFile(pack,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for path,data in payload.items():z.writestr(path,data)
    mark=sha(pack.read_bytes())
    pending.write_text(json.dumps(dict(hash=mark,sent=signatures)))
    pid=int((root/'cv.pid').read_text())
    gpu=(root/'gpu_cv.csv')
    def tail(p):
        return p.read_text(errors='replace').splitlines()[-1][:230] if p.is_file() and p.stat().st_size else ''
    print('FB8SYNC '+json.dumps(dict(arm=arm,hash=mark,backlog=backlog,bytes=total,files=len(payload),exit=exitcode,alive=Path(f'/proc/{pid}').exists(),utc=time.time(),
           visual=len(list((root/('cache_'+arm)).glob('*.npz'))),updates=len(list(base.glob('f[1-4]_M*_step*.json'))),
           baselines=sum(len(list(base.glob(f'f[1-4]_{m}_[0-9][0-9].json'))) for m in ('0','original','december')),
           records=len(files),last=tail(root/'cv.log'),gpu=tail(gpu),
           exclusive=not any(p.name not in {'.config','sample_data','flybrain8','fb8.zip','.ipynb_checkpoints'} for p in root.parent.iterdir()))))
