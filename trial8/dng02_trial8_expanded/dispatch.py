"""Stage, meter, and back up one development arm. Never includes locked inputs."""
import argparse,sys,os,subprocess,zipfile,time,datetime as dt,hashlib,json,fcntl,shutil,re
from pathlib import Path
from register import old,here,design,sha,read
W='/content/flybrain8'
CLI=str(Path.home()/'.local/bin/colab')
PIN='2310185a7d786832c3ba1e2805186686800c8d3137c863a2af5bb4510aab3e1f'
def enc(o):return json.dumps(o,sort_keys=True,indent=2).encode()
def atomic(p,b):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+'.part')
    tmp.write_bytes(b);tmp.replace(p)
def package(arm):
    assert sha(here/'preregistration.v4.json')==PIN
    v=read(here/'preregistration.v4.json')
    for p,k in v['code'].items():assert sha(here/p)==k
    assert sha(design/'development.json')==v['development_sha256']
    assert sha(here/'vision_reference.json')==v['entry_reference']
    assert sha(here/'approval.json')==v['approval_sha256']
    dst=here/arm;dst.mkdir(exist_ok=True)
    decision=here/'secondary/results/secondary/selection.json'
    if arm=='primary':
        assert read(decision)['arm']=='secondary' and (here/'secondary/verified.json').is_file()
        assert sha(decision)==read(here/'secondary/verified.json')['decision']
    assert sha(here/'channels.json')==v['channels_sha256']
    plan=dict(phase='development',arm=arm,stage='cv',seconds=37800,secondary_decision_sha256=sha(decision) if arm=='primary' else None)
    files={'development.json':(design/'development.json').read_bytes(),
           'channels.json':(here/'channels.json').read_bytes(),'development_plan.json':enc(plan),'vision_reference.json':(here/'vision_reference.json').read_bytes()}
    for path in v['code']:
        if path.startswith('src/'):files[Path(path).name]=(here/path).read_bytes()
    for name in ['static.npz','fixture.npz','vision.npz','graph.npz',arm+'.npz']:
        p=old/'provenance'/name
        assert sha(p)==v['assets'][name]
        files[name]=p.read_bytes()
    data=dict(arm=arm,registry=PIN,files={k:hashlib.sha256(b).hexdigest() for k,b in files.items()})
    files['release.json']=enc(data)
    path=dst/'release.json'
    if path.exists():assert path.read_bytes()==files['release.json']
    else:atomic(path,files['release.json'])
    pack=dst/'fb8.zip'
    with zipfile.ZipFile(pack,'w',zipfile.ZIP_DEFLATED) as z:
        for name,b in files.items():z.writestr(name,b)
    return pack,sha(path)
def cli(*args,code='',timeout=240):
    p=subprocess.run([CLI,*map(str,args)],input=code,text=True,capture_output=True,timeout=timeout,
         env=dict(os.environ,COLAB_CLI_ASSIGN_RETRIES='1'))
    if p.returncode:
        msg=p.stdout+' '+p.stderr
        codes=re.findall(r'\b(?:403|409|429|500|502|503|504)\b',msg)
        reasons=[s for s in ['unavailable','authorize','connect','resource','exhausted','insufficient','capacity','quota','not found'] if s in msg.lower()]
        raise RuntimeError('Colab '+str(args[0])+' failed '+str(p.returncode)+' '+str(codes[-3:])+' '+str(reasons))
    return p.stdout
def account():
    for attempt in range(8):
        try:
            s=cli('usage',timeout=40)
            break
        except (RuntimeError,subprocess.TimeoutExpired):
            if attempt==7:raise
            time.sleep(min(10+attempt*10,45))
    def get(k):return float(re.search(k+r'\s*([\d.]+)',s).group(1))
    return dict(balance=get('Current balance:'),rate=get('Usage rate:'),sessions=int(get('Active assignments:')))
def boot(name,pack,digest,arm,seconds):
    cli('upload','-s',name,pack,'/content/fb8.zip',timeout=360)
    code=f"""
from pathlib import Path
import zipfile,subprocess,sys,hashlib
def setup8():
    w=Path({W!r})
    p=Path('/content/fb8.zip')
    assert hashlib.sha256(p.read_bytes()).hexdigest()=={sha(pack)!r}
    w.mkdir()
    with zipfile.ZipFile(p) as z:z.extractall(w)
    assert hashlib.sha256((w/'release.json').read_bytes()).hexdigest()=={digest!r}
    subprocess.run([sys.executable,'-m','pip','install','-q','--no-deps','snntorch==1.0.0'],check=True)
    import cupy
    print('FB8-ready',subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True).strip())
setup8()
"""
    out=cli('exec','-s',name,'--timeout','180',code=code)
    ready=[r for r in out.splitlines() if 'FB8-ready' in r]
    if not ready:raise RuntimeError('Missing deployment receipt')
    print(ready[-1],flush=True)
    restore(name,arm)
    from cache_loader import prefill
    prefill(here,arm,name,W,cli)
    code=f"""import sys
sys.path.insert(0,{W!r})
from stream import stream
stream({W!r},{arm!r},{digest!r},{seconds})
"""
    with (here/arm/'kernel.log').open('ab') as f:
        proc=subprocess.Popen([CLI,'exec','-s',name,'--timeout','0'],stdin=subprocess.PIPE,stdout=f,stderr=subprocess.DEVNULL,text=True)
        proc.stdin.write(code);proc.stdin.close()
        print('Colab CLI PID',proc.pid,flush=True)
def restore(name,arm):
    base=here/arm/'results'/arm
    if not base.exists():return
    files=[]
    for f in sorted(base.glob('f*.json')):
        r=read(f)
        mark=r.get('digest',r.get('trace_sha256'))
        if mark:
            z=f.with_suffix('.npz')
            if not z.exists():continue
            assert sha(z)==mark
            files.extend([f,z])
        elif 'sensitivity' in f.name:files.append(f)
    if not files:return
    # Stage immutable chunks. A dropped notebook reply must not trigger a second worker.
    parts={}
    expected={str(p.relative_to(here/arm)):sha(p) for p in files}
    while files:
        group=[];size=0
        while files and size<17_000_000:
            p=files.pop(0);group.append(p);size+=p.stat().st_size
        path=here/arm/'recover.zip'
        with zipfile.ZipFile(path,'w') as z:
            for p in group:z.write(p,str(p.relative_to(here/arm)))
        remote='restore%04d.zip'%len(parts)
        parts[remote]=sha(path)
        for attempt in range(3):
            try:
                cli('upload','-s',name,path,W+'/'+remote,timeout=180)
                break
            except (RuntimeError,subprocess.TimeoutExpired):
                if attempt==2:raise
                time.sleep(7)
        print('recovery remaining files',len(files),flush=True)
    marker=hashlib.sha256(enc(expected)).hexdigest()
    code=f"""from pathlib import Path
import hashlib,zipfile,json
def restore8():
    root=Path({W!r})
    assert not (root/'cv.pid').exists() and not (root/'deliver').exists()
    expected={expected!r}
    signatures={{}}
    for name,digest in {parts!r}.items():
        p=root/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
        with zipfile.ZipFile(p) as z:
            for member in z.namelist():
                assert member in expected and member not in signatures
                target=Path(z.extract(member,root))
                assert hashlib.sha256(target.read_bytes()).hexdigest()==expected[member]
                st=target.stat()
                signatures[member]=[st.st_mtime_ns,st.st_size]
    assert signatures.keys()==expected.keys()
    (root/'sent.json').write_text(json.dumps(signatures))
    (root/'recovered.sha256').write_text({marker!r})
restore8()
"""
    receipt=here/arm/'restore-receipt.tmp'
    for attempt in range(3):
        try:
            cli('exec','-s',name,'--timeout','70',code=code,timeout=90)
        except (RuntimeError,subprocess.TimeoutExpired):
            print('Restore reply missed. Checking independent receipt.',flush=True)
        try:
            cli('download','-s',name,W+'/recovered.sha256',receipt,timeout=45)
            assert receipt.read_text()==marker
            receipt.replace(here/arm/'recovered.sha256')
            print('Restored and verified',len(expected),'files',marker,flush=True)
            return
        except (RuntimeError,subprocess.TimeoutExpired):
            if attempt==2:raise
            time.sleep(4)
def unpack(dst,arm,pack,s):
    assert sha(pack)==s['hash']
    with zipfile.ZipFile(pack) as z:
        assert len(z.namelist())==s['files'] and sum(p.file_size for p in z.infolist())==s['bytes']
        for name in z.namelist():
            f=Path(name)
            assert name in ('cv.exit','cv.log','gpu_cv.csv','results/events.jsonl',f'results/{arm}_cv_environment.json') or (f.parent==Path('results')/arm and f.suffix in ['.json','.npz'])
            assert (dst/f).resolve().is_relative_to(dst.resolve())
            b=z.read(name)
            if name.endswith('.json'):json.loads(b)
            atomic(dst/f,b)
def receive(name,arm,pin,session,end):
    dst=here/arm
    offset=session/'next'
    index=int(offset.read_text()) if offset.exists() else 0
    attempts=0
    while time.time()<end+600:
        try:
            listing=session/'index.jsonl'
            cli('download','-s',name,W+'/deliver/index.jsonl',listing,timeout=60)
            seq=[json.loads(l) for l in listing.read_text().splitlines() if l.strip()]
            meter=account()
            if not meter['sessions']:raise SystemExit('assignment lost')
            while index<len(seq):
                s=seq[index]
                assert s['arm']==arm and s['index']==index and s['release']==pin
                pack=dst/'received.zip'
                cli('download','-s',name,W+f'/deliver/{index:05d}.zip',pack,timeout=250)
                unpack(dst,arm,pack,s)
                s.update(**meter,local_utc=dt.datetime.now(dt.timezone.utc).isoformat())
                atomic(dst/'latest.json',enc(s))
                with (session/'monitor.jsonl').open('a') as f:f.write(json.dumps(s)+'\n')
                print(index,s['local_utc'],s['visual'],s['baselines'],s['updates'],meter['balance'],s['exit'],flush=True)
                index+=1;atomic(offset,str(index).encode())
                if s['exit'] is not None and not s['backlog']:return s
            attempts=0
            if meter['balance']<=8.4:raise SystemExit('reserve reached')
            time.sleep(70)
        except (RuntimeError,subprocess.TimeoutExpired,AttributeError,zipfile.BadZipFile,json.JSONDecodeError) as exc:
            attempts+=1
            print('retry',attempts,type(exc).__name__,flush=True)
            if account()['sessions']==0:raise SystemExit('assignment lost')
            if attempts>=8:raise
            time.sleep(10+attempts*5)
    raise TimeoutError('end of allocation')
def run(arm,gpu):
    pack,pin=package(arm)
    name='fb8e'+arm
    dst=here/arm
    assert not (dst/'verified.json').exists()
    session=dst/str(int(time.time()))
    session.mkdir()
    before=account()
    print('Before',before,flush=True)
    assert before['sessions']==0 and before['balance']>9 and shutil.disk_usage(here).free>3*1024**3
    start=time.time()
    cli('new','-s',name,'--gpu',gpu,timeout=300)
    try:
        meter=account()
        print('Allocated',meter,flush=True)
        atomic(session/'meter.json',enc(meter))
        assert meter['sessions']==1 and 0<meter['rate']<=2.73
        duration=min(37800,int((min(63.54,meter['balance'])-8)/meter['rate']*3600)-540)
        assert duration>360
        boot(name,pack,pin,arm,duration)
        time.sleep(12)
        s=receive(name,arm,pin,session,time.time()+duration)
        if s['exit']!=0:raise RuntimeError('Worker exit '+str(s['exit']))
        assert s['exclusive']
        print('Finished arm',arm,flush=True)
    finally:
        print('Release',name,flush=True)
        if account()['sessions']==1:
            cli('stop','-s',name)
        after=account()
        atomic(session/'end.json',enc(dict(before=before,after=after,elapsed=time.time()-start)))
        print('After',after,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['package','run'])
    p.add_argument('arm',choices=['secondary','primary'])
    p.add_argument('--gpu',default='T4',choices=['L4','T4'])
    a=p.parse_args()
    with open('control.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.action=='package':print(package(a.arm))
        else:run(a.arm,a.gpu)
