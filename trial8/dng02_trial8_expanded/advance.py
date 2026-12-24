"""Trial 8 development only. Proceed once all receipts are saved and verified."""
import sys,time,fcntl,subprocess,os,shutil
from warm import ready
from pathlib import Path
from dispatch import here,account,read,run,sha,atomic,enc
def await_wake():
    """Avoid allocating on a maintenance wake while the laptop lid is closed."""
    if sys.platform!='darwin':return
    start=None
    previous=None
    warning=False
    while True:
        now=time.time()
        state=subprocess.check_output(['/usr/sbin/ioreg','-r','-k','AppleClamshellState','-d','1'],text=True)
        open_lid='"AppleClamshellState" = No' in state
        # A fresh assignment must survive setup and at least one synchronized shard.
        # No power-management settings are changed.
        power=subprocess.check_output(['/usr/bin/pmset','-g','batt'],text=True)
        import re
        percent=re.search(r'(\d+)%',power)
        low=bool(percent and int(percent[1])<20 and 'discharging' in power)
        if low and not warning:
            print('Low battery and discharging. Waiting without a GPU assignment.',flush=True)
            warning=True
        if low:open_lid=False
        if not open_lid or (previous is not None and now-previous>25):
            start=None
        if open_lid and start is None:
            start=now
        if previous is None:
            print('Checking for 45 s of continuous awake time before allocating. Lid open:',open_lid,flush=True)
        if start is not None and now-start>=45:
            try:
                a=account()
            except (RuntimeError,subprocess.TimeoutExpired,AttributeError):
                start=None
            else:
                if a['sessions']:raise RuntimeError('Existing Colab runtime. No new allocation.')
                if a['balance']<=10:raise RuntimeError('Credit reserve reached')
                if time.time()-now<20:return
                start=None
        previous=now
        time.sleep(10)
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
        await_wake()
        m=account()
        if m['sessions'] or m['balance']<=10:raise RuntimeError('Check allocations and remaining credits')
        print(time.time(),arm,'verified pairs before allocation',before,m,flush=True)
        for gpu in ('T4','L4'):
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
                from reuse import controls
                controls(arm)
                proceed(arm)
            print('Development complete. Test release remains separate.',flush=True)
if __name__=='__main__':main()
