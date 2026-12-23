"""Reuse only development control batches with matching frozen data and audited receipts."""
import json
from pathlib import Path
from dispatch import here,sha,read,atomic
def controls(arm):
    assert arm in ('secondary','primary')
    reg=read(here/'preregistration.v4.json')
    v2=here.parent/'dng02_trial8'
    prev=read(v2/'preregistration.v2.json')
    for key in ['assets','development_sha256','entry_reference','loss','positive']:
        assert prev[key]==reg[key]
    for path in ['src/score.py','src/hard.py','src/visual.py','src/trial7_inputs.py']:
        assert prev['code'][path]==reg['code'][path]
    reference=v2/arm
    assert sha(reference/'verified.json')==reg['prior_results'][arm]
    known=read(reference/'verified.json')['receipt_hashes']
    source=reference/'results'/arm
    out=here/arm/'results'/arm
    digests={}
    for fold in range(1,5):
        for mode in ['0','original','december']:
            for j in range(5):
                stem=f'f{fold}_{mode}_{j:02d}'
                meta=read(source/(stem+'.json'))
                assert meta['gains']==[] and meta['alpha']==0 and meta['offset']==10
                assert meta['digest']==known[stem+'.npz']
                for ext in ['.npz','.json']:
                    p=source/(stem+ext)
                    dest=out/p.name
                    mark=known[p.name]
                    assert sha(p)==mark
                    if not dest.exists():atomic(dest,p.read_bytes())
                    assert sha(dest)==mark
                    digests[p.name]=mark
    atomic(here/arm/'reused-controls.json',json.dumps(digests,sort_keys=True,indent=2).encode())
    print('Verified 60 earlier control batches',arm,flush=True)
