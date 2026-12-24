"""Make a small, independently scoreable reference from an audited development run."""
from pathlib import Path
import hashlib, json, shutil, sys
import numpy as np

def read(p):
    return json.loads(p.read_text())

def pack(study, target, arms):
    for arm in arms:
        assert arm in ('secondary','primary')
        home=study/arm
        result=home/'results'/arm
        out=target/arm
        out.mkdir(parents=True, exist_ok=True)
        audit=read(home/'verified.json')
        for src in (home/'verified.json', home/'release.json', home/'results'/f'{arm}_cv_environment.json'):
            shutil.copyfile(src,out/src.name)
        (out/'analysis').mkdir(exist_ok=True)
        for src in sorted((home/'analysis').iterdir()):
            if src.suffix in ('.csv','.png'):
                shutil.copyfile(src,out/'analysis'/src.name)
        if (home/'visual/diagnosis.csv').exists():
            (out/'visual').mkdir(exist_ok=True)
            for name in ('adjusted.csv','diagnosis.csv'):
                shutil.copyfile(home/'visual'/name,out/'visual'/name)
        for name in ('axes','cv','device_checks','seeds','selection'):
            shutil.copyfile(result/(name+'.json'),out/(name+'.json'))
        nstep=nbatch=0
        with (out/'optimizer.jsonl').open('w') as steps:
            for path in sorted(result.glob('f*.json')):
                info=read(path)
                if '_probe' in path.stem: continue
                if 'trace_sha256' not in info and 'digest' not in info:
                    if path.name.endswith(('_sensitivity.json','_terminal.json')):
                        shutil.copyfile(path,out/path.name)
                    continue
                raw=path.with_suffix('.npz')
                for file in [path,raw]:
                    assert hashlib.sha256(file.read_bytes()).hexdigest()==audit['receipt_hashes'][file.name]
                if 'trace_sha256' in info:
                    steps.write(json.dumps(info,allow_nan=False,separators=(',',':'))+'\n')
                    nstep+=1
                else:
                    nbatch+=1
        assert audit['counts']==dict(updates=nstep,batches=nbatch)
        data={}
        for path in sorted(result.glob('f*.json')):
            info=read(path)
            if 'digest' not in info or '_probe' in path.stem: continue
            with np.load(path.with_suffix('.npz')) as z:
                for key in ('texture','seed','spikes','vmin','vmax','flagged_groups'):
                    data[path.stem+'__'+key]=z[key]
        np.savez_compressed(out/'evaluation.npz',**data)
        print(arm,nstep,nbatch,flush=True)
if __name__=='__main__':
    pack(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3:] or ['secondary','primary'])
