"""Trial 8 development only. Proceed once all receipts are saved and verified."""
import sys,time,fcntl,subprocess,os,shutil
from warm import ready
from pathlib import Path
from dispatch import here,account,read,run,sha,atomic,enc
def offline(script,arm):
    subprocess.run([sys.executable,script,arm],check=True,cwd=here)
def progress(arm):
    d=here/arm/'results'/arm
    return sum(p.with_suffix('.npz').exists() for p in d.glob('f*.json'))
def retain(arm):
    d=here/arm
    latest=max([p for p in d.iterdir() if p.is_dir() and p.name.isdigit() and (p/'meter.json').is_file()],key=lambda p:int(p.name))
    for k in ['cv.log','cv.exit','gpu_cv.csv','kernel.log','latest.json','results/events.jsonl',f'results/{arm}_cv_environment.json']:
        p=d/k
        if p.exists():
            dest=latest/k;dest.parent.mkdir(exist_ok=True)
            if not dest.exists():shutil.copyfile(p,dest)
def complete(arm):
    d=here/arm
    return (d/'latest.json').exists() and read(d/'latest.json')['exit']==0 and not read(d/'latest.json')['backlog']
def proceed(arm):
    d=here/arm
    if (d/'verified.json').exists():
        assert sha(d/'results'/arm/'selection.json')==read(d/'verified.json')['decision']
        return
    for n in range(7):
        if complete(arm):break
        if d.is_dir() and (d/'latest.json').exists():
            retain(arm)
            last=read(d/'latest.json')
            if last['exit'] is not None and last['exit']!=0:
                log=(d/'cv.log').read_text(errors='replace')
                if not any(t in log[-3000:] for t in ('Budget guard','timed out after','TimeoutExpired')):
                    raise RuntimeError('Development failure requires diagnosis before resume. See '+arm+'/cv.log')
        before=ready(arm)
        m=account()
        if m['sessions'] or m['balance']<=10:raise RuntimeError('Check allocations and remaining credits')
        print(time.time(),arm,'verified pairs before allocation',before,m,flush=True)
        for gpu in ('L4','A100','T4'):
            try:
                run(arm,gpu)
                break
            except (RuntimeError,SystemExit,TimeoutError) as e:
                print(time.time(),arm,str(e),flush=True)
                if 'capacity' in str(e).lower():continue
                if progress(arm)<=before:raise
                break
        else:
            raise RuntimeError('All candidate GPU allocations unavailable')
        if not complete(arm) and progress(arm)<=before:raise RuntimeError('No completed batches')
    assert complete(arm)
    ready(arm)
    offline('audit.py',arm)
    offline('summarize.py',arm)
    print(time.time(),arm,read(d/'verified.json')['selection'],flush=True)
def main():
    os.chdir(here)
    with open('advance.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('Waiting for active development allocation to close.',flush=True)
        with open('control.lock','a') as control:
            fcntl.flock(control,fcntl.LOCK_EX)
            for arm in ('secondary','primary'):
                proceed(arm)
            print('Development complete. Test release remains separate.',flush=True)
if __name__=='__main__':main()
