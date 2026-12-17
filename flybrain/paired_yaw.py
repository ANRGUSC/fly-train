"""Paired DNg02 input/output experiments using the existing full-graph LIF model.

The optional sparse kernel preserves incoming presynaptic accumulation order
and fused float32 multiply-add. It must pass exact equivalence checks before use.
All physiological updates remain in RealFlyBrain._step.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from numba import njit

from flybrain.neural import ConnectomePaths, RealFlyBrain, load_connectome
from flybrain.trial3_calibration import CalciumParameters, summarize_run, read_paper_hdf5

from flybrain.trial6_data import DEFAULT_DATA, DT, GRAPH, PAPER, FrozenVisuals, dng02_cells
CONDITIONS = ("static", "yaw_right", "yaw_left", "regressive")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


@njit(fastmath={'contract'}, cache=True)
def event_matvec(indptr, post, weight, events):
    """Same pre-index summation order as the coalesced transposed COO matrix."""
    out = np.zeros(events.size, np.float32)
    for pre in range(events.size):
        if events[pre] != 0.:
            for edge in range(indptr[pre], indptr[pre + 1]):
                out[post[edge]] += weight[edge] * events[pre]
    return out


class ObservedBrain(RealFlyBrain):
    def __init__(self, graph, cells, type_gains, threshold_shift_v=0., bias_a=0.,
                 neural_seed=7, fast=True, trace=True, inhibitory_reversal_v=None):
        if not -.002 <= threshold_shift_v <= .002 or not -2e-10 <= bias_a <= 2e-10:
            raise ValueError('Excitability parameter outside declared bounds')
        super().__init__(graph, torch.device('cpu'), model_profile='propagation',
                         synaptic_gain=5.6, random_seed=neural_seed)
        self.dn_input_gain = 5.
        if inhibitory_reversal_v is not None:
            if type_gains:
                raise ValueError('Reversal diagnostic does not combine with efficacy changes')
            self.configure_reversal_bounded_synapses(inhibitory_reversal_v)
        self.cells = cells
        self.cell_indices = np.array([c['index'] for c in cells])
        self.pulse_probe_indices = torch.as_tensor(self.cell_indices)
        self.last_pulse_probe = torch.zeros(len(cells))
        self.fast = fast
        self.trace = trace
        self.bias = torch.zeros(self.n_neurons)
        self.bias[self.cell_indices] = bias_a
        self.v_threshold = torch.full((self.n_neurons,), -.045)
        self.v_threshold[self.cell_indices] += threshold_shift_v
        edges = graph.connectivity.indices().numpy()
        base = graph.connectivity.values().numpy()
        types = graph.neurons.primary_type.fillna('UNLABELLED').astype(str).to_numpy()
        mask = np.isin(edges[1], self.cell_indices)
        self.incoming_positions = np.flatnonzero(mask)
        multipliers = np.ones(len(base), np.float32)
        for kind, gain in type_gains.items():
            if not .5 <= gain <= 2.:
                raise ValueError('Synaptic multiplier outside declared bounds')
            if not np.any(mask & (types[edges[0]] == kind)):
                raise ValueError('Presynaptic type has no DNg02 input edges')
            multipliers[mask & (types[edges[0]] == kind)] = gain
        self.weight = base * multipliers
        if not np.array_equal(np.sign(self.weight), np.sign(base)):
            raise ValueError('Assigned edge sign changed')
        self.indptr = np.searchsorted(edges[0], np.arange(self.n_neurons + 1)).astype(np.int64)
        self.post = edges[1].copy()
        self.changed_edges = int(np.count_nonzero(multipliers != 1))
        # A separate efficacy tensor; the original graph's edge counts stay intact.
        self.conn_t = torch.sparse_coo_tensor(
            graph.connectivity.indices(), torch.from_numpy(self.weight),
            graph.connectivity.shape).coalesce().t().coalesce()
        self.incoming_pre = edges[0, mask].copy()
        self.incoming_weight = self.weight[mask].copy()
        cell_lookup = {int(index): j for j, index in enumerate(self.cell_indices)}
        groups = sorted(set((cell_lookup[int(post)], str(types[pre]))
                            for pre, post in edges[:, mask].T))
        group_lookup = {g: i for i, g in enumerate(groups)}
        self.group_indices = np.array([group_lookup[(cell_lookup[int(post)], str(types[pre]))]
                                       for pre, post in edges[:, mask].T])
        self.groups = [{'cell': c, 'presynaptic_type': kind} for c, kind in groups]
        self.group_cells = np.array([c for c, _ in groups])
        self.group_state = np.zeros(len(groups), np.float64)
        self.group_pulse = np.zeros(len(groups), np.float64)
        self.group_drive = np.zeros(len(groups), np.float64)
        self.reconstruction_error = 0.
        self.steps_checked = 0

    def _propagate_signed_events(self, presynaptic):
        if self.trace:
            events = presynaptic.numpy()[self.incoming_pre]
            # Include both the global synaptic gain and the DN-specific multiplier.
            pulse = events.astype(np.float64) * self.incoming_weight * (self.w_syn * self.synaptic_gain) * self.dn_input_gain
            self.group_pulse = np.bincount(self.group_indices, weights=pulse,
                                           minlength=len(self.groups))
            self.group_state += self.group_pulse
            self.group_drive = self.group_state.copy()
        if self.fast:
            return torch.from_numpy(event_matvec(self.indptr, self.post, self.weight,
                                                 presynaptic.numpy()))
        return super()._propagate_signed_events(presynaptic)

    def observed_step(self, zero):
        self._step(self.bias, zero)
        if self.trace:
            summed = np.bincount(self.group_cells, weights=self.group_pulse,
                                 minlength=len(self.cells))
            self.reconstruction_error = max(self.reconstruction_error,
                                            float(np.max(np.abs(summed - self.last_pulse_probe.numpy()))))
            self.group_state *= self.synaptic_decay
            reset = self.spikes[self.cell_indices].numpy()
            self.group_state[reset[self.group_cells]] = 0.
            self.steps_checked += 1


class Experiment:
    def __init__(self, out, data=DEFAULT_DATA):
        self.out = Path(out)
        torch.set_num_threads(1)
        graph_dir = Path(data) / "flywire783"
        if not (graph_dir / "fly_neurons_real.csv.gz").is_file():
            raise FileNotFoundError(f"{graph_dir} is missing. Run python -m flybrain.fetch_data first.")
        self.graph = load_connectome(ConnectomePaths.from_directory(graph_dir),
                                     torch.device("cpu"), weight_mode="edge_counts")
        self.cells = dng02_cells(self.graph.neurons)
        self.graph_hash = hashlib.sha256(self.graph.connectivity.indices().numpy().tobytes()
                                         + self.graph.connectivity.values().numpy().tobytes()).hexdigest()
        if self.graph_hash != json.loads(GRAPH.read_text())["graph_sha256"]:
            raise ValueError("Graph hash differs from the frozen FlyWire v783 graph")
        self.paper = read_paper_hdf5(PAPER)
        self.visuals = FrozenVisuals(Path(data), self.graph.neurons)

    def visual(self, texture_seed, conditions=CONDITIONS, *, split):
        return self.visuals.load(split, texture_seed, tuple(conditions))

    def verify_kernel(self, targets, release):
        a=ObservedBrain(self.graph,self.cells,{},fast=True,trace=False)
        generator=np.random.default_rng(91827)
        records=[]
        for mode in ('dense','sparse','mixed_visual'):
            x=generator.random(a.n_neurons,dtype=np.float32)
            if mode!='dense':x[x<.9]=0.
            if mode=='mixed_visual':
                x=(x>.9).astype(np.float32);x[targets]=release['static'][70]*.001
            expected=torch.sparse.mm(a.conn_t,torch.from_numpy(x)[:,None])[:,0].numpy()
            actual=event_matvec(a.indptr,a.post,a.weight,x)
            records.append({'mode':mode,'bitwise_equal':np.array_equal(expected,actual),
                            'max_error':float(np.max(np.abs(expected-actual)))})
        if not all(x['bitwise_equal'] for x in records):
            raise RuntimeError('Fast propagation is not equivalent on this platform')
        write_json(self.out/'kernel_validation.json',{'tests':records,'fastmath':'contract only',
                   'note':'No reassociation; fused float32 multiply-add matches torch COO. Full baseline replay is a separate gate.'})

    def run(self, candidate, texture, neural_seed, split, full_trace=False, fast=True,
            conditions=CONDITIONS):
        conditions=tuple(conditions)
        if not conditions or conditions[0]!='static' or len(conditions)!=len(set(conditions)):
            raise ValueError('Conditions must be unique and start with static')
        suffix='' if conditions==CONDITIONS else '__'+hashlib.sha256('|'.join(conditions).encode()).hexdigest()[:8]
        name=f"{candidate['id']}__t{texture}__n{neural_seed}{suffix}"
        path=self.out/'runs'/split/(name+'.json')
        trace_path=path.with_suffix('.npz')
        if path.exists() and (not full_trace or trace_path.exists()):
            saved=json.loads(path.read_text())
            if (saved['candidate']!=candidate or saved['graph_sha256']!=self.graph_hash
                    or saved.get('conditions',list(CONDITIONS))!=list(conditions)):
                raise ValueError('Resume candidate or graph differs from saved run')
            if not trace_path.exists() or digest(trace_path)!=saved['trace_sha256']:
                raise ValueError('Saved trace missing or checksum differs')
            if not full_trace or saved.get('groups'):
                return saved
        targets,release=self.visual(texture, conditions, split=split)
        t0=time.monotonic()
        brain=ObservedBrain(self.graph,self.cells,candidate.get('type_gains',{}),
                 candidate.get('threshold_shift_v',0.),candidate.get('bias_a',0.),
                 neural_seed,fast,full_trace,candidate.get('inhibitory_reversal_v'))
        zero=torch.zeros(brain.n_neurons)
        ci=brain.cell_indices
        ncell=len(ci);ngroup=len(brain.groups)
        recordings={}
        for condition in conditions:
            brain.reset();brain.configure_graded_sources(torch.as_tensor(targets))
            brain.group_state[:]=0
            spikes=np.zeros((300,ncell),np.int16)
            voltage=np.zeros((300,ncell),np.float64)
            pulse=np.zeros((300,ncell),np.float64)
            drive=np.zeros((300,ngroup),np.float64) if full_trace else None
            grouped_pulse=np.zeros((300,ngroup),np.float64) if full_trace else None
            v_min=np.full(ncell,np.inf);v_max=np.full(ncell,-np.inf)
            for frame in range(300):
                brain.set_graded_release_hz(torch.from_numpy(release[condition][frame]))
                for step in range(20):
                    brain.observed_step(zero)
                    spikes[frame]+=brain.spikes[ci].numpy().astype(np.int16)
                    voltage[frame]+=brain.v[ci].numpy()
                    pulse[frame]+=brain.last_pulse_probe.numpy()
                    v_min=np.minimum(v_min,brain.v[ci].numpy());v_max=np.maximum(v_max,brain.v[ci].numpy())
                    if full_trace:
                        drive[frame]+=brain.group_drive
                        grouped_pulse[frame]+=brain.group_pulse
                voltage[frame]/=20
                if full_trace:drive[frame]/=20
            recordings[condition]={'spikes':spikes,'voltage':voltage,'pulse':pulse,
                                   'v_min':v_min,'v_max':v_max}
            if full_trace:recordings[condition].update(drive=drive,grouped_pulse=grouped_pulse)
            print(f"{name} {condition} completed ({time.monotonic()-t0:.1f}s)",flush=True)
        for c in conditions[1:]:
            np.testing.assert_array_equal(recordings[c]['spikes'][:150],recordings['static']['spikes'][:150])
            np.testing.assert_array_equal(recordings[c]['voltage'][:150],recordings['static']['voltage'][:150])
        run={'dt_s':DT,'baseline_s':3.,'stimulus_s':3.,'results':[]}
        side=np.array([c['side'] for c in self.cells])
        for condition,r in recordings.items():
            row={'condition':condition,'per_cell':[{'root_id':str(c['root_id']),'side':c['side'],'type':c['type']}
                                                   for c in self.cells]}
            for s in ('left','right'):
                counts=r['spikes'][:,side==s].sum(axis=1)
                row['spikes_per_frame_'+s]=counts.tolist()
                row[f'baseline_rate_{s}_hz_per_cell']=float(counts[:150].sum()/(3*np.sum(side==s)))
                row[f'stimulus_rate_{s}_hz_per_cell']=float(counts[150:].sum()/(3*np.sum(side==s)))
            run['results'].append(row)
        score=summarize_run(run,self.paper,CalciumParameters())
        effects={c:score['conditions'][c]['window_effect_hz_per_cell_lr']
                 for c in CONDITIONS[1:] if c in conditions}
        yaw=(np.array([-effects['yaw_right'][0],effects['yaw_right'][1],
                       effects['yaw_left'][0],-effects['yaw_left'][1]])
             if 'yaw_right' in effects and 'yaw_left' in effects else np.array([]))
        reg=np.array(effects['regressive']) if 'regressive' in effects else np.array([])
        st=run['results'][0]
        baseline=[st[f'baseline_rate_{s}_hz_per_cell'] for s in ('left','right')]
        drift=[float((recordings['static']['spikes'][175:275,side==s].sum()
                     -recordings['static']['spikes'][25:125,side==s].sum())/(2*np.sum(side==s)))
               for s in ('left','right')]
        stable=all(.1<=x<=150 for x in baseline) and max(abs(x) for x in drift)<=10
        summary={'candidate':candidate,'texture_seed':texture,'neural_seed':neural_seed,'split':split,
                 'conditions':list(conditions),
                 'effects_lr':effects,'yaw_oriented_effects':yaw.tolist(),
                 'm_yaw':float(yaw.min()) if yaw.size else None,
                 'yaw_strict':bool(yaw.size and np.all(yaw>0)),
                 'yaw_margin':bool(yaw.size and np.all(yaw>=.5)),
                 'regressive_strict':bool(reg.size and np.all(reg>0)),
                 'regressive_margin':bool(reg.size and np.all(reg>=.5)),
                 'both_strict':bool(yaw.size and reg.size and np.all(yaw>0) and np.all(reg>0)),
                 'both_margin':bool(yaw.size and reg.size and np.all(yaw>=.5) and np.all(reg>=.5)),
                 'baseline_hz_lr':baseline,'static_drift_hz_lr':drift,'activity_guard_pass':stable,
                 'min_membrane_voltage_v':float(min(r['v_min'].min() for r in recordings.values())),
                 'pulse_reconstruction_max_abs_error_v':brain.reconstruction_error,
                 'changed_edges':brain.changed_edges,'graph_sha256':self.graph_hash,
                 'elapsed_seconds':time.monotonic()-t0,'score':score,'population_run':run,
                 'same_initial_baseline_verified':True,'fast_kernel':fast}
        path.parent.mkdir(parents=True,exist_ok=True)
        # Per-cell input/output retained for every candidate; attribution for full traces.
        arrays={c+'__'+k:v for c,r in recordings.items() for k,v in r.items()}
        np.savez_compressed(trace_path,**arrays)
        summary['trace_sha256']=digest(trace_path)
        summary['cells']=[{k:(str(v) if k=='root_id' else v) for k,v in c.items()} for c in self.cells]
        summary['groups']=brain.groups if full_trace else []
        write_json(path,summary)
        return summary


def static_adjusted(array, static):
    """Per-bin paired control difference, centered on the matched baseline window."""
    a=np.asarray(array,dtype=float);s=np.asarray(static,dtype=float)
    return a-s-(a[25:125]-s[25:125]).mean(axis=0)


def selection_key(runs,candidate):
    """Maximin paired yaw, then median yaw, regressive response, smaller departure."""
    feasible=all(r['activity_guard_pass'] for r in runs)
    margins=[r['m_yaw'] for r in runs]
    reg=[min(r['effects_lr']['regressive']) for r in runs]
    penalty=sum(np.log(v)**2 for v in candidate.get('type_gains',{}).values())
    penalty+=(candidate.get('threshold_shift_v',0.)/.002)**2+(candidate.get('bias_a',0.)/2e-10)**2
    return (int(feasible),min(margins),float(np.median(margins)),float(np.mean(reg)),-float(penalty))
