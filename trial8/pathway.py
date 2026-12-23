"""Summarize complete development folds only, verifying trace pairs before analysis."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np

def read(p):
    return json.loads(p.read_text())

def batch(p):
    rec=read(p)
    z=p.with_suffix('.npz')
    assert hashlib.sha256(z.read_bytes()).hexdigest()==rec.get('digest',rec.get('trace_sha256'))
    return dict(np.load(z))

def folds(study,arm,learner):
    d=study/arm/'results'/arm
    axes=read(d/'axes.json')
    names=axes['conditions']
    assert names[0]=='static' and ('yaw_left' in names)==(arm=='primary')
    probes=axes['probe']
    for fold in read(study.parent/'dng02_trial7_design/development.json')['folds']:
        idx=fold['id']
        key=f'M{learner}_epoch{1 if learner=="E" else 3}'
        if not (d/f'f{idx}_{key}_summary.json').is_file():continue
        for model in ('0',key):
            stem=f'f{idx}_{model}'
            recs=[batch(d/f'{stem}_{j:02d}.json') for j in range(5)]
            def cat(k):
                return np.concatenate([r[k] for r in recs])
            assert cat('texture').tolist()==fold['validation'] and (cat('seed')==7).all()
            spike=cat('spikes')
            pulse=cat('voltage_pulse')
            report=dict(arm=arm,fold=idx,model=model,texture_count=len(spike),
                        DNg02_spikes=int(spike.sum()),textures_with_any_spike=int(spike.any((1,2,3)).sum()),
                        baseline_pass=int(cat('valid_baseline').sum()),saturation_fail=int(cat('saturated').any(1).sum()),
                        stable=int(cat('stable').sum()),regressive=int(cat('regression').sum()),
                        yaw=int(cat('yaw').sum()) if arm=='primary' else '',
                        max_DNg02_mV=float(cat('dnmax').max()),
                        raw_exc_pulse=float(pulse[...,1].mean(dtype=np.float64)),
                        raw_inh_pulse=float(pulse[...,2].mean(dtype=np.float64)))
            trace=cat('probe')
            a=0
            for name,cells in probes.items():
                b=a+len(cells)
                report[name+'_spikes']=int(trace[...,a:b].sum())
                report[name+'_Hz_per_cell']=float(trace[...,a:b].mean()*50)
                a=b
            assert a==trace.shape[-1]
            yield report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study',type=Path)
    parser.add_argument('arm',choices=['secondary','primary'])
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    key={'dng02_trial8':'C','dng02_trial8_followup':'D','dng02_trial8_expanded':'E'}[args.study.name]
    rows=list(folds(args.study,args.arm,key))
    if not rows:raise SystemExit('No complete validation folds')
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
