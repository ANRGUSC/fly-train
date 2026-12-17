"""Differentiable v783 propagation model for Trial 6 feasibility checks."""
from __future__ import annotations

import math

import snntorch.surrogate
import torch


class SparseSurrogateBrain(torch.nn.Module):
    def __init__(self, graph, dng02_indices, neural_dt=0.001):
        super().__init__()
        self.neural_dt = neural_dt
        self.n_neurons = len(graph.neurons)
        self.register_buffer("dng02_indices", torch.as_tensor(dng02_indices, dtype=torch.long))
        self.register_buffer("dn_indices", torch.as_tensor(graph.descending_indices, dtype=torch.long))
        receptor_types = graph.neurons.primary_type.fillna("").isin(["R1-6", "R7", "R8"]).to_numpy()
        self.register_buffer("receptor_mask", torch.as_tensor(receptor_types, dtype=torch.bool))
        self.register_buffer("connectivity", graph.connectivity.t().coalesce())
        self.register_buffer("decay_syn", torch.tensor(math.exp(-neural_dt / 0.005)))
        self.register_buffer("decay_mem", torch.tensor(math.exp(-neural_dt / 0.020)))
        self.register_buffer("coupling", torch.tensor(
            (math.exp(-neural_dt / 0.005) - math.exp(-neural_dt / 0.020)) /
            (1 - 0.020 / 0.005)))
        self.threshold_shift_v = torch.nn.Parameter(torch.tensor(0.0))
        self.bias_a = torch.nn.Parameter(torch.tensor(0.0))
        self.spike_fn = snntorch.surrogate.fast_sigmoid(slope=25)

    def initial_state(self):
        empty = torch.zeros(self.n_neurons, device=self.threshold_shift_v.device)
        return (torch.full_like(empty, -0.052), empty, empty, empty)

    def step(self, state, source_indices, source_release_hz):
        voltage, spikes, synaptic, refractory = state
        refractory = (refractory - self.neural_dt).clamp_min(0)
        presynaptic = spikes.clone()
        presynaptic = presynaptic.index_copy(
            0, source_indices, source_release_hz * self.neural_dt)
        pulse = torch.sparse.mm(self.connectivity, presynaptic[:, None])[:, 0]
        pulse = pulse * (0.275e-3 * 5.6)
        dn_scale = torch.ones_like(pulse).index_fill(0, self.dn_indices, 5.0)
        synaptic = synaptic + pulse * dn_scale
        threshold = torch.full_like(voltage, -0.045).index_add(
            0, self.dng02_indices,
            self.threshold_shift_v.expand(self.dng02_indices.numel()))
        bias = torch.zeros_like(voltage).index_add(
            0, self.dng02_indices,
            self.bias_a.expand(self.dng02_indices.numel()))
        equilibrium = -0.052 + bias * 1e7
        voltage = equilibrium + (voltage - equilibrium) * self.decay_mem
        voltage = voltage + synaptic * self.coupling
        synaptic = synaptic * self.decay_syn
        voltage = torch.where(refractory > 0, torch.full_like(voltage, -0.052), voltage)
        spikes = self.spike_fn((voltage - threshold) / 0.007)
        spikes = spikes * (refractory <= 0).to(spikes.dtype)
        voltage = voltage * (1 - spikes) - 0.052 * spikes
        synaptic = synaptic * (1 - spikes)
        refractory = torch.where(spikes > 0, torch.full_like(refractory, 0.0022), refractory)
        refractory = torch.where((spikes > 0) & self.receptor_mask,
                                 torch.zeros_like(refractory), refractory)
        voltage = voltage.index_fill(0, source_indices, -0.052)
        spikes = spikes.index_fill(0, source_indices, 0)
        synaptic = synaptic.index_fill(0, source_indices, 0)
        refractory = refractory.index_fill(0, source_indices, 0)
        return voltage, spikes, synaptic, refractory

    def forward(self, source_indices, release_frames, steps_per_frame=20, state=None):
        if state is None:
            state = self.initial_state()
        counts = []
        for frame in release_frames:
            count = torch.zeros(self.dng02_indices.numel(), device=frame.device)
            for _ in range(steps_per_frame):
                state = self.step(state, source_indices, frame)
                count = count + state[1][self.dng02_indices]
            counts.append(count)
        return torch.stack(counts), state
