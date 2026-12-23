"""Freeze the independent expanded model before training. Never overwrite prior work."""
from pathlib import Path
import datetime, hashlib, sys, os, json
here=Path(__file__).resolve().parent
os.chdir(here)
old=here.parent/'dng02_trial7_study'
prior=here.parent/'dng02_trial8_followup'
design=here.parent/'dng02_trial7_design'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def freeze(path,data):
    with path.open('x') as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write('\n')
    path.chmod(0o400)
def register():
    sys.path.insert(0,str(here/'src'))
    from physiology import NAMES,SIGMA
    pin='56649720f3382b3e9e700c188ac857140bf4bec070dfc6ace87106d564f21cdd'
    parent=prior/'preregistration.v3.json'
    assert sha(parent)==pin
    v=read(parent)
    for name,h in v['assets'].items():assert sha(old/'provenance'/name)==h
    assert sha(here/'vision_reference.json')==v['entry_reference']
    assert sha(design/'development.json')==v['development_sha256']
    auth=dict(scope='User requested more independently varied mechanisms and execution. No additional purchases, no parallel workers. Development only until eligibility.',parent=pin)
    freeze(here/'approval.json',auth)
    paths=[*Path('src').glob('*.py'),Path('src/circuit.cu'),*[Path(p) for p in ['register.py','sealed.py','test_kernel.py','tests.py','reuse.py']]]
    code={str(p):sha(p) for p in sorted(paths)}
    v.update(version='Trial 8 expanded v4',frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        parent_sha256=pin,authorization=auth,approval_sha256=sha(here/'approval.json'),
        reason='V2 failed 80/80 paired yaw and 80/80 stability. Both sides rose during either rotation. Global conductances or a few endpoint pathways cannot represent distinct integration at the visual recipient, direct afferent and DNg02 stages. No v3 fitted effects used to design E.',
        inherited='Preserve v2 and v3 independently. Keep v3 visual equalization, recurrence transform, graph, sign, development folds, loss, fixed observer and all positive gates. Run E if D fails eligibility. Only one final release can consume the same reserved inputs.',
        code=code,code_revision=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest(),
        channels_sha256=sha(here/'channels.json'),families={'E':[20,.5,5]},trainable=list(NAMES),prior_sd=SIGMA.tolist(),
        interpretation='20 dimensionless multipliers g with log Gaussian priors, unit initial values and limits 0.5 to 2. First four excitation, next four inhibition. Next four T4/T5 a,b,c,d presynaptic factors. Last eight are four membrane time constants 20*g ms and four spike thresholds -52+7*sqrt(g) mV. These physical quantities override fixed defaults in E. Threshold surrogate scale stays 7 mV. Other physiology unchanged.',
        regions='Disjoint postsynaptic sets by priority: DNg02 (25), direct DNg02 afferents (318), other recipients of mapped channels (5417), remaining non-entry neurons (121673). Vector order is the reverse. Both sides share each factor. External entry neurons stay clamped. No stimulus identity enters dynamics.',
        scaling=v['scaling'].split(' Alpha in receipts')[0]+' Alpha 0 denotes unmodified controls and 0.5 denotes E.',
        training_order='One PCG64(2026122000+100*fold+1) shuffle. Each texture appears once per fit, in a complete batch of four. Rotate 1,3,5 through 15 batches and 1,3,5,7 through 20 refit batches. Fold 0 means refit.',
        cv='Four 60/20 folds. One pass and 15 updates per fold for E. Previous identical multi-seed replay motivates equal total scheduled step size with three times the step and one third of the updates. Compare estimates descriptively across versions. Use within-E ablations for attribution. Seed 7 validation. No training on primary yaw targets before secondary decision.',
        control_reuse='Use v2 hash-verified development controls for the same arm on this host. Recompute for clean replication. Each batch checked by group, seed, model and data hashes. Identical first 49 v3 secondary control arrays verified before registration.',
        ablations='On each fold reset E/I, visual, membrane time or threshold as four separate blocks. Fifth tie each class-specific mechanism to its geometric mean. Sixth set all factors to one. No selection from ablations.',
        sensitivity='First training batch per fold, seed 1. Perturb each log parameter by +0.01 or -0.01 if needed at bound. Check derivative norms and column-normalized singular values of scaled responses. Report zero sensitivities and condition numbers above 100. No identification claim from surrogate gradients.',
        selection='E only. Same 80/80 stable, 72/80 paired yaw, 64/80 regressive, 10% calcium improvement and all comparator gates. Secondary requires 80 stable. One 20-step refit of an eligible arm on 80 development textures. No locked release unless eligible primary.',
        budget=dict(opening_balance_max=63.54,no_purchases=True,reserve_locked_units=8,maximum_development_hours_per_allocation=10.5,max_hourly_units=2.73,hardware='T4 or L4, one existing-credit assignment, never concurrent with v3',shared_remaining_units=True),
        units='Dimensionless conductance and visual multipliers, membrane in ms and threshold in mV as mapped above.')
    v['optimizer'].update(updates=[15,20],initial_lr=.06,final_lr=.006)
    v.pop('max_a100_hours',None)
    init=here/'initial.json'
    freeze(init,dict(log_gains=[0]*20,adam_m=[0]*20,adam_v=[0]*20,voltage_mv=-52,step=0,spikes=0,refractory=0,conductance=0))
    v['initial_checkpoint_sha256']=sha(init)
    v['initial_state']='20 zero log parameters, zero Adam moments per independent fold. Rest voltage -52 mV, no initial spikes or conductance.'
    path=here/'preregistration.v4.json'
    freeze(path,v)
    h=sha(path)
    path.with_suffix('.sha256').write_text(h+'  '+path.name+'\n')
    path.with_suffix('.sha256').chmod(0o400)
    print(h)
if __name__=='__main__':register()
