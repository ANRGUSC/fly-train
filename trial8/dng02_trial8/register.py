from pathlib import Path
import os,sys,time, hashlib,datetime,json,subprocess
here=Path(__file__).resolve().parent
os.chdir(here)
old=here.parent/'dng02_trial7_study'
design=here.parent/'dng02_trial7_design'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,o):
    with p.open('x') as f:
        json.dump(o,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    p.chmod(0o400)
def register():
    parent=old/'preregistration.v1.json'
    pin='c42595e2a033340fddf03546b20271987e2f81a84fc9e03b0af097e5851c923c'
    assert sha(parent)==pin
    v=read(parent)
    for name,d in v['assets'].items():assert sha(old/'provenance'/name)==d
    for name,d in v['data'].items():assert sha(here.parents[1]/name)==d,name
    manifest=read(design/'development.json')
    assert all(manifest[k]==v['manifest'][k] for k in manifest)
    ids=[i for f in manifest['folds'] for i in f['validation']]
    assert len(ids)==len(set(ids))==80 and not set(ids)&set(v['manifest']['locked_texture_ids'])
    for f in manifest['folds']:
        assert len(f['validation'])==20 and sorted(f['train']+f['validation'])==sorted(ids)
    ref={tid:{k:x for k,x in read(old/f'continuation/secondary/results/secondary/{tid}.json').items() if k!='elapsed_s'} for tid in ids}
    dump(Path('vision_reference.json'),ref)
    auth={'request':'Conduct this next trial, beginning to end','basis':sha(old/'research_followup/RECOMMENDATIONS.md'),
          'constraint':'Fixed anatomy. Existing units only. Preserve scientific thresholds and prior study.'}
    dump(Path('approval.json'),auth)
    for k in ['full_method','approved_packet','feasibility_seconds','runtime_stages','code','code_revision']:v.pop(k,None)
    v.update(version='DNg02 Trial 8 v2.0',parent_sha256=pin,frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
      reason='v1 interrupted during secondary M5. All 80 M2 static controls saturated. Incoming absolute weight median 2290 vs 316 at early diagnostic. Broad drive at left DNg02_e. No test exposure.',
      authorization=auth,approval_sha256=sha(Path('approval.json')),
      inherited='All v1 fixed anatomical, split, stability, positive, calcium and single-use rules persist. v2 supersedes only the specified development interventions and schedule.',
      git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
      code={str(p):sha(p) for p in sorted([*Path('src').glob('*.py'),Path('src/circuit.cu'),Path('sealed.py'),Path('tests.py'),Path('register.py')])},
      families={'A':[2,0,10],'B':[2,.5,10],'C':[6,.5,5]},
      interpretation='[number of learned v1 log-gains, fixed normalization exponent, fixed tonic input in Hz-equivalent]. E and I first. C adds four pathway gains. No independent side weights. All learned factors initialized 1 with v1 log priors.',
      scaling='Multiply signed weight by (596/max(596,W_post))^alpha for non-entry targets. W is sum of absolute original coalesced weights. 596 is the nonzero 90th percentile. Offset before clipping in [0,150]. Fixed 20x slope.',
      activity='Keep original activity loss. Additional mean unit Huber on relu((min(adjacent Hz)-225)/50) for 16 highest such type-by-side non-entry groups per movie and adjacent bin pair. Equal split for equal adjacent counts. Hard gate unchanged.',
      cv='Full fresh folds per arm. Baselines original, December and M0 then A, B, C. All 45 updates in each fold. Score seed 7 after pass three only. Four-fold CV all 80, each trained on 60. No feedback from yaw to secondary. No early stopping on performance.',
      selection='Exclude any stability failure. Among stable families within one SE of lowest validation loss, require >= its pooled yaw (primary), regressive, <= RMSE. Fewest gains then lower loss then alphabetic. Primary requires 72/80 yaw, 64/80 regressive, RMSE <=90% original and better than December and both constants. Frozen 80-step all-development refit only if eligible.',
      ablations='Reset six gains individually in C, then alpha to 0, offset to 10 and four pathways jointly to unity. Reset two separate gains for any other selected model. Sensitivity ±.01 log gain on first training batch. Compare A to v1 M2 in secondary. No re-selection on resets.',
      observation='Keep original fixed observer. Supplement with static-subtracted calcium, unshifted correlations and per-cell contribution. Published individual per-side fluorescence normalization and 3-pair assignment unavailable. No amplitude fitting.',
      safety='No test release unless primary eligible and all checks pass. Unchanged paired texture bootstrap. Same neural seed labels. Compare seed 1 and 3 fixed outputs. Identical repeats are not independent.',
      budget={'opening_balance_units':144.77,'max_additional_units':144.77,'no_purchases':True,'reserve_locked_units':8,'maximum_development_hours_per_allocation':10.5,'gpu':'A100 preferred, other Colab GPU subject to parity, rate cap and resources','max_hourly_units':9.90},
      development_sha256=sha(design/'development.json'),entry_reference=sha(Path('vision_reference.json')),
      historical_hard_erratum=sha(old/'continuation/COUNT_ERRATUM.md'),max_a100_hours=240)
    v['loss']['sustained']=1.
    v['code_revision']=hashlib.sha256(json.dumps(v['code'],sort_keys=True).encode()).hexdigest()
    path=Path('preregistration.v2.json')
    dump(path,v)
    with open('preregistration.v2.sha256','x') as f:f.write(sha(path)+'  '+str(path)+'\n')
    Path('preregistration.v2.sha256').chmod(0o400)
    print(sha(path))
if __name__=='__main__':register()
