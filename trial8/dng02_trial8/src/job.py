"""Execute this development release only, on a clean Colab instance."""
from pathlib import Path
import sys, subprocess, os, time, json, hashlib
def main():
    p=Path('release.json')
    digest=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
    assert digest(p)==os.environ['FB8_PIN']
    r=json.loads(p.read_text())
    for k,h in r['files'].items():assert digest(k)==h,k
    arm=r['arm']
    assert arm in ('primary','secondary')
    assert {x.name for x in Path('.').glob('*.npz')}=={'graph.npz','static.npz','vision.npz','fixture.npz',arm+'.npz'}
    assert not any(Path(k).exists() for k in ['split.json','sealed.py','preregistration.v2.json'])
    cfg=json.loads(Path('development_plan.json').read_text())
    assert cfg['arm']==arm and cfg['phase']=='development'
    end=float(os.environ['FB7_STOP_UTC'])
    with open('gpu_cv.csv','a') as gpu:
        mon=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,utilization.gpu,memory.used,power.draw','--format=csv','-l','10'],stdout=gpu)
        try:
            subprocess.run([sys.executable,'prepare.py'],check=True,timeout=end-time.time()-180)
            subprocess.run([sys.executable,'worker.py','--plan','development_plan.json','--textures','development.json'],check=True,timeout=end-time.time())
        finally:
            mon.terminate()
            mon.wait()
if __name__=='__main__':main()
