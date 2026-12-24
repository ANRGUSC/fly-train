"""Copy unsynced Adam pairs to a separate journal without issuing kernel tasks."""
import argparse,fcntl,os,time,json,hashlib,subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from dispatch import cli,here,sha,read,atomic,W
import re
def capture(arm):
    base=here/arm
    name='fb8d'+arm
    root=base/'results'/arm
    pin=sha(base/'release.json')
    out=base/'tail'/pin
    with TemporaryDirectory() as tmp:
        def get(remote):
            temp=Path(tmp)/Path(remote).name
            cli('download','-s',name,W+'/'+remote,temp,timeout=40)
            return temp
        assert sha(get('release.json'))==pin
        records=get('cv.log').read_text(errors='replace').splitlines()
        tail=[json.loads(row) for row in records if row.startswith('{') and row.endswith('}') and '"post_update_gains"' in row]
        for r in tail[-4:]:
            assert r['arm']==arm and re.fullmatch(r'f[0-4]_MD',r['prefix'])
            stem=f'{r["prefix"]}_step{r["step"]:03d}'
            z=stem+'.npz'
            f=stem+'.json'
            if any((d/z).exists() and (d/f).exists() and sha(d/z)==r['trace_sha256'] and read(d/f)==r for d in (root,out)):continue
            meta=get(f'results/{arm}/'+f)
            payload=get(f'results/{arm}/'+z)
            assert read(meta)==r and sha(payload)==r['trace_sha256']
            atomic(out/z,payload.read_bytes())
            atomic(out/f,meta.read_bytes())
            print('Protected',stem,r['trace_sha256'][:16],flush=True)
        if tail:print('Verified through',tail[-1]['prefix'],tail[-1]['step'],flush=True)
def merge(arm):
    base=here/arm
    root=base/'results'/arm
    out=base/'tail'/sha(base/'release.json')
    with (here/'control.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for p in sorted(out.glob('f?_MD_step???.json')):
            meta=read(p)
            assert meta['arm']==arm and meta['trace_sha256']==sha(p.with_suffix('.npz'))
            assert meta['prefix']+'_step%03d'%meta['step']==p.stem
            if meta['step']>1:
                prev=read(root/(meta['prefix']+'_step%03d.json'%(meta['step']-1)))
                assert prev['post_update_gains']==meta['gains']
            for f in (p.with_suffix('.npz'),p):
                dest=root/f.name
                if dest.exists():assert sha(dest)==sha(f)
                else:atomic(dest,f.read_bytes());print('Restored',dest.name)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=['primary','secondary'])
    parser.add_argument('--merge',action='store_true')
    parser.add_argument('--samples',type=int,default=1)
    args=parser.parse_args()
    if args.merge:merge(args.arm)
    else:
        for i in range(args.samples):
            if i:time.sleep(25)
            try:capture(args.arm)
            except (RuntimeError,subprocess.TimeoutExpired) as error:
                print("Backup lag",type(error).__name__,flush=True)
