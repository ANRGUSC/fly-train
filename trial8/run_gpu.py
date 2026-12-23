"""Run a single development study, in order, on an existing Linux GPU."""
import argparse, fcntl, os, subprocess, sys, time, zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STUDIES={'v2':'dng02_trial8','v3':'dng02_trial8_followup','v4':'dng02_trial8_expanded'}
def main():
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise SystemExit('Disable Python optimization to enable integrity checks')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version',choices=STUDIES)
    parser.add_argument('--stage-only',action='store_true',help='Verify and stage the next development arm without GPU execution')
    args=parser.parse_args()
    base=ROOT/STUDIES[args.version]
    sys.path.insert(0,str(base))
    from dispatch import package, sha, read, atomic, enc, PIN
    # Use either this runner or the Colab CLI supervisor in a given checkout.
    with (ROOT/'development.lock').open('a') as shared, (base/'control.lock').open('a') as lock:
        for f in (shared,lock):
            fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in ['secondary','primary']:
            d=base/arm
            audit=d/'verified.json'
            if audit.is_file():
                receipt=read(audit)
                assert receipt['registry']==PIN
                assert sha(d/'results'/arm/'selection.json')==receipt['decision']
                print(arm,'complete, skipping')
                continue
            pack,digest=package(arm)
            with zipfile.ZipFile(pack) as z:
                assert all(Path(k).name==k for k in z.namelist())
                z.extractall(d)
            assert sha(d/'release.json')==digest
            release=read(d/'release.json')
            assert all(sha(d/k)==v for k,v in release['files'].items())
            print('Staged',arm,digest,flush=True)
            if args.stage_only:return
            env=dict(os.environ,FB8_PIN=digest,FB7_STOP_UTC=str(time.time()+37800),
                     OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                     PYTHONUNBUFFERED='1')
            if not (d/'cv.exit').exists() or (d/'cv.exit').read_text().strip()!='0':
                with (d/'cv.log').open('ab') as log:
                    run=subprocess.run([sys.executable,'job.py'],cwd=d,env=env,stdout=log,stderr=subprocess.STDOUT)
                atomic(d/'cv.exit',str(run.returncode).encode())
                atomic(d/'latest.json',enc(dict(arm=arm,release=digest,exit=run.returncode,backlog=False,source='local')))
                if run.returncode:
                    raise SystemExit(f'Check {d}/cv.log before resuming. Previous complete checkpoints are retained.')
            for script in ['audit.py','summarize.py','diagnose.py']:
                subprocess.run([sys.executable,script,arm],check=True,cwd=base)
        print('Development complete. No locked evaluation scheduled.')

if __name__=='__main__':
    main()
