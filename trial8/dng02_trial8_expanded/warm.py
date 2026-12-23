from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dispatch import here,sha,read
import sys
def ready(arm):
    d=here/arm/'results'/arm
    def check(f):
        r=read(f)
        h=r.get('trace_sha256',r.get('digest'))
        if h:
            z=f.with_suffix('.npz')
            if not z.exists():return 0
            assert sha(z)==h
            return 1
        return 0
    with ThreadPoolExecutor(12) as pool:
        counts=list(pool.map(check,sorted(d.glob("*.json"))))
    print('Complete paired receipts',sum(counts),flush=True)
    return sum(counts)
if __name__=='__main__':ready(sys.argv[1])
