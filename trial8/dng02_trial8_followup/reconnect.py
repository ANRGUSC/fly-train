"""Reattach the backup process to a matching unfinished development deployment."""
import os,sys,time,fcntl,subprocess
from advance import proceed
from dispatch import account,receive,here,read,sha,atomic,enc,cli

def retry(fn):
    for n in range(16):
        try:return fn()
        except (RuntimeError,subprocess.TimeoutExpired,AttributeError) as err:
            print('Network retry',n,type(err).__name__,flush=True)
            if n==15:raise
            time.sleep(min(60,5+10*n))
def continue_existing(arm,folder,runtime):
    name='fb8d'+arm
    assert arm in ('secondary','primary') and folder.isnumeric()
    home=here/arm
    session=home/folder
    assert (session/'meter.json').exists() and (session/'next').exists()
    pin=sha(home/'release.json')
    assert read(home/'latest.json')['release']==pin
    before=retry(account)
    assert before['sessions']==1 and runtime in retry(lambda:cli('status','-s',name,timeout=45))
    print('Reattaching',name,folder,before,flush=True)
    done=None
    for n in range(12):
        try:
            done=receive(name,arm,pin,session,int(folder)+37800+600)
            break
        except (subprocess.TimeoutExpired,RuntimeError,AttributeError) as e:
            meter=retry(account)
            if meter['sessions']==0:break
            assert runtime in retry(lambda:cli('status','-s',name,timeout=45))
            print('Reconnecting',n,type(e).__name__,flush=True)
        except SystemExit as e:
            if 'reserve reached' in str(e):
                if runtime in retry(lambda:cli('status','-s',name,timeout=45)):cli('stop','-s',name)
                raise
            if retry(account)['sessions']==0:break
            raise
    if done:
        assert done['exclusive'] and done['exit'] is not None and not done['backlog']
        if retry(account)['sessions']:
            assert runtime in retry(lambda:cli('status','-s',name,timeout=45))
            cli('stop','-s',name)
        atomic(session/'end.json',enc(dict(reattached=before,after=retry(account),elapsed=time.time()-int(folder))))
    assert retry(account)['sessions']==0
    for next_arm in ('secondary','primary'):
        proceed(next_arm)

if __name__=='__main__':
    with open('advance.lock','a') as lock,open('control.lock','a') as ctrl:
        for f in (lock,ctrl):
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        continue_existing(*sys.argv[1:])
