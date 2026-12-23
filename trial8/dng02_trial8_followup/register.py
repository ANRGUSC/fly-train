from pathlib import Path
import os,sys,time, hashlib,datetime,json,subprocess
here=Path(__file__).resolve().parent
os.chdir(here)
old=here.parent/'dng02_trial7_study'
prior=here.parent/'dng02_trial8'
design=here.parent/'dng02_trial7_design'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,o):
    with p.open('x') as f:
        json.dump(o,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    p.chmod(0o400)
def register():
    parent=prior/'preregistration.v2.json'
    pin='4e23a4f8234ba2eddeca61d5ffaeb90b2d9c8dfcdacbf3c601afd95a9b876c94'
    assert sha(parent)==pin
    v=read(parent)
    for arm in ['secondary','primary']:
        assert read(prior/arm/'verified.json')['selection']['eligible']==False
    for name,d in v['assets'].items():assert sha(old/'provenance'/name)==d
    assert sha(design/'development.json')==v['development_sha256']
    assert sha(prior/'vision_reference.json')==v['entry_reference']
    for p in ['vision_reference.json','approval.json']:
        with Path(p).open('xb') as f:f.write((prior/p).read_bytes())
        Path(p).chmod(0o400)
    v.update(version='Trial 8 follow-up v3',parent_sha256=pin,frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
      prior_results={arm:sha(prior/arm/'verified.json') for arm in ['primary','secondary']},
      reason='All v2 learned models failed yaw and stability. Group C left 16 groups saturated on all static textures, none with direct entries. Each PS080 local sensitivity was zero in the primary. Entry-to-H2 excitation was 7439 versus 12920. Class balancing and recurrent strength are now tested independently with fewer free factors.',
      inherited='Existing fixed signed graph, ordered spiking dynamics, splits, eligibility, all positive gates, seeds and one-time lock of v2. No fitting of observation parameters. Recompute both CV arms and controls. Only D eligible for selection.',
      code={str(p):sha(p) for p in sorted([*Path('src').glob('*.py'),Path('src/circuit.cu'),Path('sealed.py'),Path('tests.py'),Path('register.py')])},
      families={'D':[3,.5,5]},trainable=['net_positive','net_negative','all_mapped_visual_outputs'],
      interpretation='Three dimensionless log-trained multipliers at unity with bounds 0.5 to 2. E/I shared across all cells plus one gain on all mapped visual outputs. No free left/right difference or changes to the observer, membership or polarity. Fixed offset 5 and exponent .5.',
      scaling='Start from B partial normalization. For each annotated receiving class present on both sides, compute per-side mean positive visual weight among cells with positive mapped input. Scale all visual contacts on each side equally by geometric mean divided by that side mean, limited to [0.5,2]. Other classes unchanged. Separately scale recurrent contacts of either sign by min(1,150/W) where W is total positive non-entry input including any descending multiplier, before learned gains. The 150 effective counts reference is an engineered stress test close to the size of a threshold-crossing packet at prior learned E gains. No firing cap. Alpha in receipts is a configuration code only, 0 legacy, .5 D, 1 recurrent ablation, 1.5 visual ablation.',
      cv='Four fresh 60/20 folds for D, 45 updates each, all controls regenerated, terminal validation seed 7 only. Separate secondary with no yaw, followed by primary. Folds and preprocessing as v2. No performance early stopping.',
      prior_sd=[.35,.35,.25],
      ablations='Per fold reset each of the three gains separately then remove recurrent compression, remove visual balancing, then reset all gains jointly. Retain fixed M0, original and December comparisons, sensitivity on first training batch. No choosing from resets.',
      budget={'opening_balance_max':68.10,'no_purchases':True,'reserve_locked_units':8,'maximum_development_hours_per_allocation':10.5,'max_hourly_units':9.90,'hardware':'L4, A100 or T4 subject to legacy replay, oracle and credit checks.'})
    v['code_revision']=hashlib.sha256(json.dumps(v['code'],sort_keys=True).encode()).hexdigest()
    path=Path('preregistration.v3.json')
    dump(path,v)
    with open('preregistration.v3.sha256','x') as f:f.write(sha(path)+'  '+str(path)+'\n')
    Path('preregistration.v3.sha256').chmod(0o400)
    print(sha(path))
if __name__=='__main__':register()
