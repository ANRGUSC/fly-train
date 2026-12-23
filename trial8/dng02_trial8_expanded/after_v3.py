"""Wait without a Colab assignment, then serialize the additional development study."""
from pathlib import Path
import fcntl
from register import here,prior,sha,read
from advance import main
if __name__=='__main__':
    with (prior/'advance.lock').open('a') as lock:
        print('Waiting locally for v3 to release its supervisor lock',flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
        expected=read(here/'preregistration.v4.json')['parent_sha256']
        assert sha(prior/'preregistration.v3.json')==expected
        for arm in ['secondary','primary']:
            p=prior/arm
            if not (p/'verified.json').exists():raise SystemExit('No automatic escalation after an interrupted v3 arm')
            receipt=read(p/'verified.json')
            assert receipt['registry']==expected
            assert sha(p/'results'/arm/'selection.json')==receipt['decision']
        if receipt['selection']['eligible']:raise SystemExit('v3 already qualifies. Preserve resources for its sealed run.')
        main()
