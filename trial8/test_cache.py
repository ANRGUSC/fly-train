"""Regression test for optional, hash-gated input staging on restart."""
import json,sys,hashlib,shutil
from pathlib import Path
import torch,pytest,numpy as np
ROOT=Path(__file__).resolve().parent
base=ROOT/'dng02_trial8_followup'
sys.path[:0]=[str(base/'src'),str(base)]
from cache_device import Vision,cpu_reference_test,read
def test_indices():
    ids={str(t) for f in read(ROOT/'dng02_trial7_design/development.json')['folds'] for t in f['validation']}
    prev=None
    for arm,n,digest in [('secondary',7,'def9d4fcad70f8cf9a6536d17416729d326193c14a024e10968b6f9d3efd425e'),('primary',9,'ec4c9f7186c73d4166901af7a46a1cff271a42fc70161885802a35c3ef70fb02')]:
        path=base/f'{arm}_cache_index.json'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        assert path.read_bytes()==(ROOT/'dng02_trial8_expanded'/path.name).read_bytes()
        index=read(path)['movies']
        assert set(index)==ids and len(ids)==80
        for key,r in index.items():
            assert len(r['release'])==n
            assert ('yaw_left' in r['release'])==('yaw_right' in r['release'])==(n==9)
            if prev:
                assert prev[key]['bitmap']==r['bitmap']
                assert all(r['release'][k]==v for k,v in prev[key]['release'].items())
        prev=index
@pytest.mark.skipif(not shutil.which('c++'),reason='C++ compiler required')
def test_scalar_kernel():
    torch.set_num_threads(1)
    v=Vision(ROOT/'dng02_trial7_study/provenance')
    ref=read(base/'primary_cache_index.json')['movies']['77000075']
    result=cpu_reference_test(v,77000075,['static','yaw_right'])
    assert result=={k:ref['release'][k] for k in result}
