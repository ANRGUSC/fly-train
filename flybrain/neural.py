"""Import-safe FlyWire connectome loader and spiking flight controller."""

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch


@dataclass(frozen=True)
class ConnectomePaths:
    neurons: Path
    synapses: Path

    @classmethod
    def from_directory(cls, directory: Path) -> "ConnectomePaths":
        directory = Path(directory).expanduser().resolve()
        def resolve(name: str) -> Path:
            plain = directory / name
            compressed = directory / f"{name}.gz"
            return plain if plain.is_file() else compressed

        return cls(resolve("fly_neurons_real.csv"), resolve("fly_synapses_real.csv"))

    def validate(self) -> None:
        missing = [str(path) for path in (self.neurons, self.synapses) if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing connectome data: " + ", ".join(missing))


@dataclass
class Connectome:
    connectivity: torch.Tensor
    neurons: pd.DataFrame
    photoreceptor_indices: np.ndarray
    motion_indices: np.ndarray
    descending_indices: np.ndarray


def load_connectome(
    paths: ConnectomePaths,
    device: torch.device,
    synapse_stride: int = 1,
    chunksize: int = 4_000_000,
    weight_mode: str = "legacy",
) -> Connectome:
    if synapse_stride < 1:
        raise ValueError("synapse_stride must be at least 1")
    if weight_mode not in ("legacy", "counts", "edge_counts"):
        raise ValueError("weight_mode must be legacy, counts, or edge_counts")
    if weight_mode != "edge_counts":
        paths.validate()

    neurons = pd.read_csv(paths.neurons)
    required_neuron_columns = {"root_id", "primary_type", "nt_type"}
    missing = required_neuron_columns.difference(neurons.columns)
    if missing:
        raise ValueError(f"Neuron table lacks columns: {sorted(missing)}")

    primary_type = neurons["primary_type"].fillna("")
    photoreceptors = np.flatnonzero(primary_type.isin(["R1-6", "R7", "R8"]).to_numpy())
    motion = np.flatnonzero(primary_type.str.contains(r"^(?:T4|T5|Tm|Mi|Lo)", regex=True).to_numpy())
    descending = np.flatnonzero(primary_type.str.startswith("DN").to_numpy())
    root_to_index = {root_id: index for index, root_id in enumerate(neurons["root_id"].values)}
    inhibitory = neurons["nt_type"].isin(
        ["GABA", "GLUT"] if weight_mode == "counts" else ["GABA"]
    ).to_numpy()

    connection_path = paths.synapses
    usecols = ["pre_root_id", "post_root_id", "size"]
    if weight_mode == "edge_counts":
        source_connections = paths.synapses.parent / "connections.csv.gz"
        if not source_connections.is_file():
            raise FileNotFoundError(
                "edge_counts requires the source connections.csv.gz table"
            )
        connection_path = source_connections
        usecols = ["pre_root_id", "post_root_id", "syn_count", "nt_type"]

    pre_parts, post_parts, size_parts, edge_inhibitory_parts = [], [], [], []
    for chunk in pd.read_csv(
        connection_path,
        usecols=usecols,
        chunksize=chunksize,
        low_memory=False,
    ):
        if weight_mode == "edge_counts":
            chunk = chunk.rename(columns={"syn_count": "size"})
        if synapse_stride > 1:
            chunk = chunk.iloc[::synapse_stride]
        pre = chunk["pre_root_id"].map(root_to_index).fillna(-1).to_numpy(dtype=np.int64)
        post = chunk["post_root_id"].map(root_to_index).fillna(-1).to_numpy(dtype=np.int64)
        valid = (pre >= 0) & (post >= 0)
        pre_parts.append(pre[valid].astype(np.int32))
        post_parts.append(post[valid].astype(np.int32))
        size_parts.append(chunk["size"].to_numpy(dtype=np.float32)[valid])
        if weight_mode == "edge_counts":
            edge_inhibitory_parts.append(
                chunk["nt_type"].isin(["GABA", "GLUT"]).to_numpy()[valid]
            )

    if not pre_parts:
        raise ValueError("Synapse table is empty")
    pre = np.concatenate(pre_parts)
    post = np.concatenate(post_parts)
    sizes = np.concatenate(size_parts)
    if sizes.size == 0:
        raise ValueError("No synapses reference neurons in the neuron table")
    # Count weights sum duplicate pairs without a sampled-maximum normalization
    # or a per-row floor. Legacy behavior is retained for existing live runs.
    weights = (sizes.copy() if weight_mode in ("counts", "edge_counts") else
               np.clip(sizes / (sizes.max() + 1e-6), 0.1, 2.0).astype(np.float32))
    if weight_mode == "edge_counts":
        edge_inhibitory = np.concatenate(edge_inhibitory_parts)
        weights *= np.where(edge_inhibitory, -1.0, 1.0).astype(np.float32)
    else:
        weights *= np.where(inhibitory[pre], -1.0, 1.0).astype(np.float32)
    indices = torch.from_numpy(np.stack([pre, post])).long().to(device)
    values = torch.from_numpy(weights).to(device)
    connectivity = torch.sparse_coo_tensor(
        indices, values, (len(neurons), len(neurons)), device=device,
        check_invariants=True,
    ).coalesce()
    return Connectome(connectivity, neurons, photoreceptors, motion, descending)


MODEL_PROFILES = ("legacy", "voltage", "corrected", "propagation")

# These cells were the only robust early-onset DN responders shared by two
# fixed-seed forward replays at the accepted bounded propagation gains. They
# did not spike in baseline, left, right, looming, or recovery controls. The
# label is therefore empirical (forward-stimulus-associated), not a claim that
# their biological motor function has been independently established.
PROPAGATION_FORWARD_DN_ROOT_IDS = (
    720575940610505006,  # DNp103, right
    720575940611644529,  # DNp06, right
    720575940619191966,  # DNge119, right
)


class RealFlyBrain:
    """Full LIF connectome with the repository's population motor decoder."""

    def __init__(self, connectome: Connectome, device: torch.device, neural_dt=0.001,
                 sensory_gain=1.0, synaptic_gain=1.0, model_profile="legacy",
                 random_seed=7):
        if model_profile not in MODEL_PROFILES:
            raise ValueError(f"model_profile must be one of {MODEL_PROFILES}")
        self.model_profile = model_profile
        self.profile_label = {
            "legacy": "LEGACY — SUBTHRESHOLD",
            "voltage": "VOLTAGE DIAGNOSTIC — CURRENT INPUT",
            "corrected": "CORRECTED EXPERIMENTAL — ACTIVE",
            "propagation": "PROPAGATION EXPERIMENTAL — DN PATHWAY",
        }[model_profile]
        self.poisson_profile = model_profile in ("corrected", "propagation")
        self.input_mode = "poisson_voltage" if self.poisson_profile else "current"
        self.random_seed = int(random_seed)
        if not np.isfinite(neural_dt) or neural_dt <= 0:
            raise ValueError("neural_dt must be finite and positive")
        if not np.isfinite(sensory_gain) or sensory_gain < 0:
            raise ValueError("sensory_gain must be finite and nonnegative")
        self.sensory_gain = float(sensory_gain)
        if not np.isfinite(synaptic_gain) or synaptic_gain < 0:
            raise ValueError("synaptic_gain must be finite and nonnegative")
        self.synaptic_gain = float(synaptic_gain)
        # Optional target-specific compensation used only by the separate
        # propagation experiment. It scales connectome-delivered DN input; it
        # never creates spikes or sensory/motor shortcuts.
        self.dn_input_gain = 1.0
        self.connectome = connectome
        self.device = device
        self.neural_dt = neural_dt
        self.conn_t = connectome.connectivity.t().coalesce()
        self.n_neurons = len(connectome.neurons)
        self.dn_indices = torch.as_tensor(connectome.descending_indices, device=device)
        # Optional diagnostic readout; empty by default and causally inert.
        self.pulse_probe_indices = torch.empty(0, dtype=torch.long, device=device)
        self.last_pulse_probe = torch.empty(0, device=device)
        self.feedback_suppressed_indices = torch.empty(0, dtype=torch.long, device=device)
        self.motion_indices = torch.as_tensor(connectome.motion_indices, device=device)

        primary_type = connectome.neurons["primary_type"].fillna("")
        r16 = np.flatnonzero(primary_type.eq("R1-6").to_numpy())
        r78 = np.flatnonzero(primary_type.isin(["R7", "R8"]).to_numpy())
        midpoint = len(r16) // 2
        self.r16 = torch.as_tensor(r16, device=device)
        if model_profile in ("voltage", "corrected", "propagation"):
            if "side" not in connectome.neurons:
                raise ValueError("voltage profile requires a side annotation column")
            side = connectome.neurons["side"].fillna("").str.strip().str.lower().to_numpy()
            left_r16, right_r16 = r16[side[r16] == "left"], r16[side[r16] == "right"]
            motion = connectome.motion_indices
            left_motion, right_motion = motion[side[motion] == "left"], motion[side[motion] == "right"]
            self.hemisphere_mapping = "side_annotations"
        else:
            left_r16, right_r16 = r16[:midpoint], r16[midpoint:]
            motion = connectome.motion_indices
            left_motion, right_motion = motion[:len(motion)//2], motion[len(motion)//2:]
            self.hemisphere_mapping = "index_proxy"
        # Center/unlabelled neurons receive shared forward/vertical input only;
        # they are excluded from lateral injection and differential yaw decoding.
        self.r16_left = torch.as_tensor(left_r16, device=device)
        self.r16_right = torch.as_tensor(right_r16, device=device)
        self.motion_left = torch.as_tensor(left_motion, device=device)
        self.motion_right = torch.as_tensor(right_motion, device=device)
        self.r78 = torch.as_tensor(r78, device=device)

        receptor_indices = np.unique(np.concatenate([r16, r78])).astype(np.int64)
        self.receptor_indices = torch.as_tensor(receptor_indices, device=device)
        receptor_mask = np.zeros(self.n_neurons, dtype=bool)
        receptor_mask[receptor_indices] = True
        motion_mask = np.zeros(self.n_neurons, dtype=bool)
        motion_mask[connectome.motion_indices] = True
        dn_mask = np.zeros(self.n_neurons, dtype=bool)
        dn_mask[connectome.descending_indices] = True
        internal = np.flatnonzero(~(receptor_mask | motion_mask | dn_mask))
        self.internal_indices = torch.as_tensor(internal, device=device)
        self.receptor_mask = torch.as_tensor(receptor_mask, device=device)

        root_to_index = ({
            int(root_id): index
            for index, root_id in enumerate(connectome.neurons["root_id"].values)
        } if model_profile == "propagation" else {})
        forward_dn = ([
            root_to_index[root_id] for root_id in PROPAGATION_FORWARD_DN_ROOT_IDS
            if root_id in root_to_index
        ] if model_profile == "propagation" else [])
        if model_profile == "propagation" and len(forward_dn) != len(
            PROPAGATION_FORWARD_DN_ROOT_IDS
        ):
            raise ValueError("propagation decoder DN root IDs are absent from metadata")
        self.forward_dn_indices = torch.as_tensor(forward_dn, device=device)
        # Held trials did not produce supported lateral or vertical DN
        # responders. Keep these populations explicitly empty instead of
        # silently substituting motion-neuron activity.
        self.left_dn_indices = torch.empty(0, dtype=torch.long, device=device)
        self.right_dn_indices = torch.empty(0, dtype=torch.long, device=device)
        self.vertical_dn_indices = torch.empty(0, dtype=torch.long, device=device)
        self.pathway_depth_indices = self._build_pathway_depths() if model_profile == "propagation" else []
        self.strongest_selected_dn_inputs = (
            self._strongest_inputs(self.forward_dn_indices, limit=5)
            if model_profile == "propagation" else []
        )

        self.v_rest = -0.052
        self.v_threshold = -0.045
        # Optional diagnostic lower bound for the voltage profile. The default
        # retains prior trial behavior. A bounded inhibitory reversal surrogate
        # prevents raw signed edge counts from driving cells to unphysical
        # negative voltages; it is not a calibrated conductance model.
        self.voltage_floor_v: float | None = None
        # Optional reversal-bounded synapse surrogate, configured explicitly.
        # Edge counts remain uncalibrated; this only prevents a signed-current
        # model from driving voltage indefinitely past an inhibitory reversal.
        self.inhibitory_reversal_v: float | None = None
        # Voltage/corrected profiles expose equivalent whole-cell SI values for
        # auditing while integrating the source model's direct voltage equation.
        # The source specifies tau_m=20 ms, not scalar 10 ohm * 2 uF values.
        self.r_m = 1e7 if model_profile in ("voltage", "corrected", "propagation") else 10.0
        self.c_m = 2e-9 if model_profile in ("voltage", "corrected", "propagation") else 2.0e-6
        self.tau_syn = 5e-3
        self.w_syn = 0.275e-3
        self.tau_ref = 2.2e-3
        # Shiu et al. model.py: r_poi=150 Hz and f_poi=250. PoissonInput
        # writes w_syn*f_poi directly to v. Optic flow only modulates that rate.
        self.poisson_max_rate_hz = 150.0
        self.poisson_factor = 250.0
        self.poisson_weight_v = self.w_syn * self.poisson_factor
        # Existing Webots/Farneback output is nominally [0,1] but controlled
        # trials occupy ~0..0.05. Map the measured <=0.005 baseline band to
        # silence and 0.05 to the source model's 150 Hz activation condition.
        self.poisson_flow_floor = 0.005
        self.poisson_flow_full_scale = 0.05
        self.near_threshold_window_v = 1e-3
        self.synaptic_decay = float(np.exp(-neural_dt / self.tau_syn))
        self.membrane_decay = float(np.exp(-neural_dt / (self.r_m * self.c_m)))
        tau_m = self.r_m * self.c_m
        self.synaptic_voltage_coupling = (
            (self.synaptic_decay - self.membrane_decay) / (1 - tau_m / self.tau_syn)
        )
        self.reset()

    def _build_pathway_depths(self, max_depth: int = 6) -> list[torch.Tensor]:
        """Return sampled-graph BFS layers starting at all photoreceptors."""
        edges = self.connectome.connectivity.indices().detach().cpu().numpy()
        order = np.argsort(edges[0], kind="stable")
        pre = edges[0, order]
        post = edges[1, order]
        starts = np.searchsorted(pre, np.arange(self.n_neurons + 1), side="left")
        depth = np.full(self.n_neurons, -1, dtype=np.int16)
        sources = self.connectome.photoreceptor_indices.astype(np.int64)
        depth[sources] = 0
        queue = deque(int(index) for index in sources)
        while queue:
            source = queue.popleft()
            if depth[source] >= max_depth:
                continue
            for position in range(starts[source], starts[source + 1]):
                target = int(post[position])
                if depth[target] >= 0:
                    continue
                depth[target] = depth[source] + 1
                queue.append(target)
        return [
            torch.as_tensor(np.flatnonzero(depth == level), device=self.device)
            for level in range(max_depth + 1)
        ]

    def _strongest_inputs(self, targets: torch.Tensor, limit: int) -> list[dict]:
        """Describe strongest retained anatomical inputs to selected DNs."""
        edges = self.connectome.connectivity.indices()
        weights = self.connectome.connectivity.values()
        neurons = self.connectome.neurons
        records = []
        for target in targets.tolist():
            positions = torch.nonzero(edges[1] == target, as_tuple=False).flatten()
            if len(positions):
                order = torch.argsort(weights[positions].abs(), descending=True)[:limit]
                positions = positions[order]
            incoming = []
            for position in positions.tolist():
                source = int(edges[0, position])
                incoming.append({
                    "root_id": str(neurons.root_id.iat[source]),
                    "type": str(neurons.primary_type.fillna("UNLABELLED").iat[source]),
                    "side": str(neurons.side.fillna("unknown").iat[source]),
                    "signed_synapses": float(weights[position].item()),
                })
            records.append({
                "root_id": str(neurons.root_id.iat[target]),
                "type": str(neurons.primary_type.fillna("UNLABELLED").iat[target]),
                "side": str(neurons.side.fillna("unknown").iat[target]),
                "incoming": incoming,
            })
        return records

    def reset(self) -> None:
        self.v = torch.full((self.n_neurons,), self.v_rest, device=self.device)
        self.spikes = torch.zeros(self.n_neurons, dtype=torch.bool, device=self.device)
        self.refractory = torch.zeros(self.n_neurons, device=self.device)
        self.synaptic_current = torch.zeros(self.n_neurons, device=self.device)
        self.excitatory_drive = torch.zeros(self.n_neurons, device=self.device)
        self.inhibitory_drive = torch.zeros(self.n_neurons, device=self.device)
        self._pre_reset_receptor_v = torch.full(
            (len(self.receptor_indices),), self.v_rest, device=self.device
        )
        self._random = torch.Generator(device=self.device)
        self._random.manual_seed(self.random_seed)
        # Optional external graded visual output. Reconfigure after each reset.
        self.graded_source_indices = torch.empty(0, dtype=torch.long, device=self.device)
        self.graded_release_hz = torch.empty(0, device=self.device)

    def configure_reversal_bounded_synapses(self, inhibitory_reversal_v: float,
                                            excitatory_reversal_v: float = 0.) -> None:
        """Split signed edges into decaying E/I drives with voltage reversal.

        This is a normalized conductance surrogate, not a calibrated fly
        receptor model. The edge amplitudes match the signed-current model at
        rest; negative drive approaches zero at the declared reversal level.
        """
        if not (inhibitory_reversal_v < self.v_rest < self.v_threshold < excitatory_reversal_v):
            raise ValueError("reversal potentials must bracket rest and spike threshold")
        indices = self.connectome.connectivity.indices()
        values = self.connectome.connectivity.values()
        positive_mask = values > 0
        negative_mask = values < 0
        shape = self.connectome.connectivity.shape
        self.exc_conn_t = torch.sparse_coo_tensor(
            indices[:, positive_mask], values[positive_mask], shape, device=self.device
        ).coalesce().t().coalesce()
        self.inh_conn_t = torch.sparse_coo_tensor(
            indices[:, negative_mask], -values[negative_mask], shape, device=self.device
        ).coalesce().t().coalesce()
        self.inhibitory_reversal_v = float(inhibitory_reversal_v)
        self.excitatory_reversal_v = float(excitatory_reversal_v)
        self.excitatory_drive.zero_()
        self.inhibitory_drive.zero_()

    def configure_graded_sources(self, indices: torch.Tensor) -> None:
        """Replace selected cells' spike output with external continuous release.

        Release is specified as event-equivalent units per second; this is an
        uncalibrated engineering interface, not measured vesicle release.
        Only the voltage-family model supports this experimental handoff.
        """
        if self.model_profile not in ("voltage", "corrected", "propagation"):
            raise ValueError("graded sources require a voltage-family profile")
        indices = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        if indices.ndim != 1 or (indices.numel() and (
            bool((indices < 0).any()) or bool((indices >= self.n_neurons).any())
            or torch.unique(indices).numel() != indices.numel()
        )):
            raise ValueError("graded source indices must be unique and in range")
        self.graded_source_indices = indices.clone()
        self.graded_release_hz = torch.zeros(indices.numel(), device=self.device)
        self.spikes[indices] = False
        self.v[indices] = self.v_rest
        self.synaptic_current[indices] = 0
        self.excitatory_drive[indices] = 0
        self.inhibitory_drive[indices] = 0
        self.refractory[indices] = 0

    def set_graded_release_hz(self, rates: torch.Tensor) -> None:
        """Set finite, nonnegative event-equivalent release for configured cells."""
        rates = torch.as_tensor(rates, dtype=self.v.dtype, device=self.device)
        if rates.shape != self.graded_release_hz.shape or not bool(torch.isfinite(rates).all()) or bool((rates < 0).any()):
            raise ValueError("graded release rates must match sources and be finite, nonnegative")
        self.graded_release_hz.copy_(rates)

    def _step(self, sensory_current: torch.Tensor,
              sensory_rate_hz: Optional[torch.Tensor] = None) -> None:
        self.refractory.sub_(self.neural_dt).clamp_min_(0.0)
        if self.model_profile in ("voltage", "corrected", "propagation"):
            self._voltage_step(sensory_current, sensory_rate_hz)
            return
        propagated = torch.sparse.mm(
            self.conn_t, self.spikes.float().unsqueeze(1)
        ).squeeze() * self.w_syn / self.tau_syn * self.synaptic_gain
        self.synaptic_current.mul_(self.synaptic_decay).add_(propagated)
        total_current = sensory_current + self.synaptic_current
        # Exact passive-membrane update for current held over this step.
        # Euler is unstable here: dt / (R_m * C_m) = 50 at the default dt.
        equilibrium = self.v_rest + total_current * self.r_m
        self.v.sub_(equilibrium).mul_(self.membrane_decay).add_(equilibrium)
        self.v[self.refractory > 0.0] = self.v_rest
        self._pre_reset_receptor_v = self.v[self.receptor_indices].clone()
        self.spikes = (self.v > self.v_threshold) & (self.refractory <= 0.0)
        self.v[self.spikes] = self.v_rest
        self.refractory[self.spikes] = self.tau_ref

    def _propagate_signed_events(self, presynaptic: torch.Tensor) -> torch.Tensor:
        """Signed edge-count sum; subclasses may supply a verified equivalent kernel."""
        return torch.sparse.mm(self.conn_t, presynaptic.unsqueeze(1)).squeeze(1)

    def _voltage_step(self, sensory_current: torch.Tensor,
                      sensory_rate_hz: Optional[torch.Tensor] = None) -> None:
        # synaptic_current stores a voltage drive g in this experimental profile.
        # Previous-step spikes arrive now (one-step delay, not the paper's 1.8 ms).
        presynaptic = self.spikes.float()
        if self.feedback_suppressed_indices.numel():
            presynaptic[self.feedback_suppressed_indices] = 0.
        if self.graded_source_indices.numel():
            presynaptic[self.graded_source_indices] = (
                self.graded_release_hz * self.neural_dt
            )
        if self.inhibitory_reversal_v is None:
            pulse = self._propagate_signed_events(presynaptic)
            pulse.mul_(self.w_syn * self.synaptic_gain)
            if self.model_profile == "propagation" and self.dn_input_gain != 1.0:
                pulse[self.dn_indices] *= self.dn_input_gain
        else:
            exc_pulse = torch.sparse.mm(self.exc_conn_t, presynaptic.unsqueeze(1)).squeeze(1)
            inh_pulse = torch.sparse.mm(self.inh_conn_t, presynaptic.unsqueeze(1)).squeeze(1)
            exc_pulse.mul_(self.w_syn * self.synaptic_gain)
            inh_pulse.mul_(self.w_syn * self.synaptic_gain)
            if self.model_profile == "propagation" and self.dn_input_gain != 1.0:
                exc_pulse[self.dn_indices] *= self.dn_input_gain
                inh_pulse[self.dn_indices] *= self.dn_input_gain
            pulse = exc_pulse - inh_pulse
            self.excitatory_drive.add_(exc_pulse)
            self.inhibitory_drive.add_(inh_pulse)
        if self.pulse_probe_indices.numel():
            self.last_pulse_probe = pulse[self.pulse_probe_indices].detach().clone()
        if self.inhibitory_reversal_v is None:
            self.synaptic_current.add_(pulse)
        else:
            exc_fraction = ((self.excitatory_reversal_v - self.v) /
                            (self.excitatory_reversal_v - self.v_rest)).clamp_min_(0)
            inh_fraction = ((self.v - self.inhibitory_reversal_v) /
                            (self.v_rest - self.inhibitory_reversal_v)).clamp_min_(0)
            self.synaptic_current = self.excitatory_drive * exc_fraction - self.inhibitory_drive * inh_fraction
        equilibrium = self.v_rest + sensory_current * self.r_m
        self.v.sub_(equilibrium).mul_(self.membrane_decay).add_(equilibrium)
        self.v.add_(self.synaptic_current * self.synaptic_voltage_coupling)
        if self.inhibitory_reversal_v is not None:
            # Prevent a finite time step from numerically overshooting the
            # inhibitory reversal during a very large uncalibrated edge event.
            self.v.clamp_min_(self.inhibitory_reversal_v)
        if self.voltage_floor_v is not None:
            self.v.clamp_min_(self.voltage_floor_v)
        self.synaptic_current.mul_(self.synaptic_decay)
        if self.inhibitory_reversal_v is not None:
            self.excitatory_drive.mul_(self.synaptic_decay)
            self.inhibitory_drive.mul_(self.synaptic_decay)
        self.v[self.refractory > 0] = self.v_rest
        if self.poisson_profile:
            if sensory_rate_hz is None:
                raise ValueError("Poisson profile requires sensory Poisson rates")
            probability = -torch.expm1(-sensory_rate_hz * self.neural_dt)
            events = torch.rand(
                probability.shape, device=self.device, generator=self._random
            ) < probability
            self.v[events] += self.poisson_weight_v
        self._pre_reset_receptor_v = self.v[self.receptor_indices].clone()
        self.spikes = (self.v > self.v_threshold) & (self.refractory <= 0)
        self.v[self.spikes] = self.v_rest
        self.synaptic_current[self.spikes] = 0
        if self.inhibitory_reversal_v is not None:
            self.excitatory_drive[self.spikes] = 0
            self.inhibitory_drive[self.spikes] = 0
        self.refractory[self.spikes] = self.tau_ref
        if self.poisson_profile:
            # The source model sets Poisson-target refractory duration to zero.
            receptor_spikes = self.spikes & self.receptor_mask
            self.refractory[receptor_spikes] = 0.0
        if self.graded_source_indices.numel():
            indices = self.graded_source_indices
            self.spikes[indices] = False
            self.v[indices] = self.v_rest
            self.synaptic_current[indices] = 0
            self.excitatory_drive[indices] = 0
            self.inhibitory_drive[indices] = 0
            self.refractory[indices] = 0

    def compute(self, optic_flow: np.ndarray, duration: float) -> Tuple[Dict[str, int], Dict[str, float]]:
        flow = np.clip(np.asarray(optic_flow, dtype=np.float32), 0.0, 1.0)
        if flow.shape != (4,):
            raise ValueError("optic_flow must have shape (4,)")
        substeps = max(1, round(duration / self.neural_dt))
        sensory = self._sensory_current(flow)
        sensory_rates = self._sensory_rate_hz(flow)
        spike_sum = torch.zeros(self.n_neurons, device=self.device)
        receptor_voltage_sum = 0.0
        receptor_voltage_min = float("inf")
        receptor_voltage_max = float("-inf")
        receptor_voltage_peak = torch.full(
            (len(self.receptor_indices),), self.v_rest, device=self.device
        )
        neuron_voltage_peak = torch.full_like(self.v, self.v_rest)
        neuron_drive_peak = torch.zeros_like(self.v)
        max_step_active_percent = 0.0
        for _ in range(substeps):
            self._step(sensory, sensory_rates)
            if not (torch.isfinite(self.v).all() and torch.isfinite(self.synaptic_current).all()):
                raise FloatingPointError("non-finite neural state")
            spike_sum += self.spikes
            receptor_v = self._pre_reset_receptor_v
            receptor_voltage_sum += float(receptor_v.sum().item())
            receptor_voltage_min = min(receptor_voltage_min, float(receptor_v.min().item()))
            receptor_voltage_max = max(receptor_voltage_max, float(receptor_v.max().item()))
            receptor_voltage_peak = torch.maximum(receptor_voltage_peak, receptor_v)
            neuron_voltage_peak = torch.maximum(
                neuron_voltage_peak,
                torch.where(self.spikes, self.v_threshold, self.v),
            )
            neuron_drive_peak = torch.maximum(neuron_drive_peak, self.synaptic_current)
            step_active = 100.0 * float(self.spikes.sum().item()) / self.n_neurons
            max_step_active_percent = max(max_step_active_percent, step_active)
        rate = spike_sum / substeps
        command, metrics = self._decode_activity(rate)
        spikes_per_update = float(spike_sum.sum().item())
        active_neurons = int(torch.count_nonzero(spike_sum).item())
        # Preserve total_spikes' existing meaning for compatibility: average
        # spikes per internal neural step.
        metrics["total_spikes"] = spikes_per_update / substeps
        metrics["spikes_per_update"] = spikes_per_update
        metrics["active_neurons"] = float(active_neurons)
        metrics["active_neuron_percent"] = 100.0 * active_neurons / self.n_neurons
        metrics["neuron_count"] = float(self.n_neurons)
        metrics["substeps"] = float(substeps)
        if self.poisson_profile:
            forward_current = left_current = right_current = vertical_current = 0.0
        else:
            forward_current = float(flow[0]) * 8e-11 * self.sensory_gain
            left_current = float(flow[1]) * 1.2e-10 * self.sensory_gain
            right_current = float(flow[2]) * 1.2e-10 * self.sensory_gain
            vertical_current = float(flow[3]) * 1e-10 * self.sensory_gain
        simulated_duration = substeps * self.neural_dt
        receptor_spikes = float(spike_sum[self.receptor_indices].sum().item())
        internal_spikes = float(spike_sum[self.internal_indices].sum().item())
        motion_spikes = float(spike_sum[self.motion_indices].sum().item())
        dn_spikes = float(spike_sum[self.dn_indices].sum().item())
        receptor_count = max(1, len(self.receptor_indices))
        near_threshold = int(torch.count_nonzero(
            receptor_voltage_peak >= self.v_threshold - self.near_threshold_window_v
        ).item())
        metrics.update({
            "model_profile": self.model_profile,
            "model_profile_label": self.profile_label,
            "sensory_input_mode": self.input_mode,
            "neural_input_forward_a": forward_current,
            "neural_input_left_a": left_current,
            "neural_input_right_a": right_current,
            "neural_input_vertical_a": vertical_current,
            "neural_input_total_a": (
                forward_current * len(self.r16)
                + left_current * len(self.r16_left)
                + right_current * len(self.r16_right)
                + vertical_current * len(self.r78)
            ),
            "poisson_rate_forward_hz": float(self._poisson_channel_rates(flow)[0])
                if self.poisson_profile else 0.0,
            "poisson_rate_left_hz": float(self._poisson_channel_rates(flow)[1])
                if self.poisson_profile else 0.0,
            "poisson_rate_right_hz": float(self._poisson_channel_rates(flow)[2])
                if self.poisson_profile else 0.0,
            "poisson_rate_vertical_hz": float(self._poisson_channel_rates(flow)[3])
                if self.poisson_profile else 0.0,
            "receptor_voltage_mean_v": receptor_voltage_sum / (receptor_count * substeps),
            "receptor_voltage_min_v": receptor_voltage_min,
            "receptor_voltage_max_v": receptor_voltage_max,
            "receptor_threshold_gap_v": max(0.0, self.v_threshold - receptor_voltage_max),
            "receptors_near_threshold": float(near_threshold),
            "receptors_near_threshold_percent": 100.0 * near_threshold / receptor_count,
            "receptor_spike_rate_hz": receptor_spikes / (receptor_count * simulated_duration),
            "r16_left_spike_rate_hz": float(spike_sum[self.r16_left].sum().item()) /
                (max(1, len(self.r16_left)) * simulated_duration),
            "r16_right_spike_rate_hz": float(spike_sum[self.r16_right].sum().item()) /
                (max(1, len(self.r16_right)) * simulated_duration),
            "internal_spike_rate_hz": internal_spikes /
                (max(1, len(self.internal_indices)) * simulated_duration),
            "motion_spike_rate_hz": motion_spikes /
                (max(1, len(self.motion_indices)) * simulated_duration),
            "motion_left_spike_rate_hz": float(spike_sum[self.motion_left].sum().item()) /
                (max(1, len(self.motion_left)) * simulated_duration),
            "motion_right_spike_rate_hz": float(spike_sum[self.motion_right].sum().item()) /
                (max(1, len(self.motion_right)) * simulated_duration),
            "dn_spike_rate_hz": dn_spikes / (max(1, len(self.dn_indices)) * simulated_duration),
            "total_network_spike_rate_hz": float(spike_sum.sum().item()) / simulated_duration,
            "mean_neuron_spike_rate_hz": float(spike_sum.sum().item()) /
                (self.n_neurons * simulated_duration),
            "max_step_active_percent": max_step_active_percent,
            "numerically_stable": 1.0,
            "membrane_resistance_ohm": self.r_m,
            "membrane_capacitance_f": self.c_m,
            "membrane_time_constant_s": self.r_m * self.c_m,
            "synaptic_time_constant_s": self.tau_syn,
            "neural_timestep_s": self.neural_dt,
            "resting_voltage_v": self.v_rest,
            "threshold_voltage_v": self.v_threshold,
            "synaptic_gain": self.synaptic_gain,
            "dn_input_gain": self.dn_input_gain,
        })
        if self.model_profile == "propagation":
            for depth, indices in enumerate(self.pathway_depth_indices):
                depth_spikes = spike_sum[indices] if len(indices) else torch.empty(
                    0, device=self.device
                )
                metrics[f"pathway_depth_{depth}_neurons"] = float(len(indices))
                metrics[f"pathway_depth_{depth}_active"] = float(
                    torch.count_nonzero(depth_spikes).item()
                )
                metrics[f"pathway_depth_{depth}_spike_rate_hz"] = (
                    float(depth_spikes.sum().item()) / simulated_duration
                    if len(indices) else 0.0
                )
            dn_debug = []
            neurons = self.connectome.neurons
            for index in self.forward_dn_indices.tolist():
                peak_voltage = float(neuron_voltage_peak[index].item())
                dn_debug.append({
                    "root_id": str(neurons.root_id.iat[index]),
                    "type": str(neurons.primary_type.fillna("UNLABELLED").iat[index]),
                    "side": str(neurons.side.fillna("unknown").iat[index]),
                    "spikes": int(spike_sum[index].item()),
                    "rate_hz": float(spike_sum[index].item()) / simulated_duration,
                    "peak_voltage_v": peak_voltage,
                    "threshold_gap_v": max(self.v_threshold - peak_voltage, 0.0),
                    "peak_synaptic_drive_v": float(neuron_drive_peak[index].item()),
                })
            metrics["selected_dn_diagnostics_json"] = json.dumps(dn_debug, separators=(",", ":"))
            metrics["selected_dn_strongest_inputs_json"] = json.dumps(
                self.strongest_selected_dn_inputs, separators=(",", ":")
            )
        return command, metrics

    def _sensory_current(self, flow: np.ndarray) -> torch.Tensor:
        """Build model input; also used by offline propagation diagnostics."""
        flow_tensor = torch.from_numpy(flow).to(self.device)
        sensory = torch.zeros(self.n_neurons, device=self.device)
        if self.poisson_profile:
            return sensory
        sensory[self.r16] += flow_tensor[0] * 8e-11
        sensory[self.r16_left] += flow_tensor[1] * 1.2e-10
        sensory[self.r16_right] += flow_tensor[2] * 1.2e-10
        sensory[self.r78] += flow_tensor[3] * 1e-10
        sensory.mul_(self.sensory_gain)
        return sensory

    def _sensory_rate_hz(self, flow: np.ndarray) -> Optional[torch.Tensor]:
        """Map optic flow to source-supported independent Poisson input rates."""
        if not self.poisson_profile:
            return None
        flow_tensor = torch.from_numpy(self._poisson_channel_rates(flow)).to(self.device)
        rate = torch.zeros(self.n_neurons, device=self.device)
        rate[self.r16] += flow_tensor[0]
        rate[self.r16_left] += flow_tensor[1]
        rate[self.r16_right] += flow_tensor[2]
        rate[self.r78] += flow_tensor[3]
        return rate.clamp_(0.0, self.poisson_max_rate_hz)

    def _poisson_channel_rates(self, flow: np.ndarray) -> np.ndarray:
        adjusted = (np.asarray(flow, dtype=np.float32) - self.poisson_flow_floor) / (
            self.poisson_flow_full_scale - self.poisson_flow_floor
        )
        return np.clip(adjusted, 0.0, 1.0) * self.poisson_max_rate_hz

    def _decode_activity(self, rate: torch.Tensor) -> Tuple[Dict[str, int], Dict[str, float]]:
        """Decode per-step activity without issuing flight commands."""
        dn_activity = rate[self.dn_indices]
        n_dn = len(self.dn_indices)
        if self.model_profile == "propagation":
            def population_rate_hz(indices: torch.Tensor) -> torch.Tensor:
                if not len(indices):
                    return torch.zeros((), device=self.device)
                return rate[indices].mean() / self.neural_dt

            forward_rate = population_rate_hz(self.forward_dn_indices)
            left_rate = population_rate_hz(self.left_dn_indices)
            right_rate = population_rate_hz(self.right_dn_indices)
            vertical_rate = population_rate_hz(self.vertical_dn_indices)
            # A positive right-minus-left value maps to the project's positive
            # command, which the stock mixer converts to a negative yaw
            # disturbance (the confirmed right-turn convention).
            forward_raw = torch.clamp(torch.round(forward_rate * 0.2), 0, 20)
            yaw_raw = torch.clamp(torch.round((right_rate - left_rate) * 0.2), -20, 20)
            vertical_raw = torch.clamp(torch.round(vertical_rate * 0.2), -20, 20)
            command = {
                "forward": int(forward_raw.item()),
                "yaw": int(yaw_raw.item()),
                "vertical": int(vertical_raw.item()),
                "roll": 0,
            }
            output_sources = {
                "forward": "DNp103/DNp06/DNge119 forward-stimulus responders",
                "yaw": "unsupported: no validated left/right DN populations",
                "vertical": "unsupported: no validated vertical DN population",
                "lateral": "unsupported: decoder disabled",
            }
        elif n_dn:
            forward = dn_activity.sum() / (n_dn / 100.0)
            turn = (rate[self.motion_left].sum() - rate[self.motion_right].sum()) * 0.1
            # No calibrated tonic baseline exists; silence must be neutral.
            climb = dn_activity.sum() / (n_dn / 50.0)
            command = {
                "forward": int((torch.tanh(forward / 100.0) * 100).clamp(-100, 100).item()),
                "yaw": int((torch.tanh(turn) * 100).clamp(-100, 100).item()),
                "vertical": int((torch.tanh(climb / 50.0) * 100).clamp(-80, 80).item()),
                "roll": 0,
            }
            forward_rate = dn_activity.mean() / self.neural_dt
            left_rate = rate[self.motion_left].mean() / self.neural_dt if len(self.motion_left) else torch.zeros((), device=self.device)
            right_rate = rate[self.motion_right].mean() / self.neural_dt if len(self.motion_right) else torch.zeros((), device=self.device)
            vertical_rate = forward_rate
            output_sources = {
                "forward": "all primary_type DN* neurons",
                "yaw": "motion_left minus motion_right (monitor-only proxy)",
                "vertical": "all primary_type DN* neurons",
                "lateral": "disabled",
            }
        else:
            forward = turn = climb = torch.zeros((), device=self.device)
            command = {"forward": 0, "yaw": 0, "vertical": 0, "roll": 0}
            forward_rate = left_rate = right_rate = vertical_rate = torch.zeros(
                (), device=self.device
            )
            output_sources = {
                "forward": "unsupported: no descending neurons",
                "yaw": "unsupported: no descending neurons",
                "vertical": "unsupported: no descending neurons",
                "lateral": "disabled",
            }
        metrics = {
            "total_spikes": float(rate.sum().item()),
            "dn_activity": float(dn_activity.sum().item()),
            "motion_activity": float(rate[self.motion_indices].sum().item()),
            "photoreceptor_activity": float(rate[self.connectome.photoreceptor_indices].sum().item()),
            "r16_left_activity": float(rate[self.r16_left].sum().item()),
            "r16_right_activity": float(rate[self.r16_right].sum().item()),
            "motion_left_activity": float(rate[self.motion_left].sum().item()),
            "motion_right_activity": float(rate[self.motion_right].sum().item()),
            "dn_forward_rate_hz": float(forward_rate.item()),
            "dn_left_turn_rate_hz": float(left_rate.item()),
            "dn_right_turn_rate_hz": float(right_rate.item()),
            "dn_vertical_rate_hz": float(vertical_rate.item()),
            "raw_forward_source": output_sources["forward"],
            "raw_yaw_source": output_sources["yaw"],
            "raw_vertical_source": output_sources["vertical"],
            "raw_lateral_source": output_sources["lateral"],
        }
        return command, metrics


def build_brain(
    data_directory: Path,
    device_name: Optional[str] = None,
    synapse_stride: int = 1,
    model_profile: str = "legacy",
    random_seed: int = 7,
) -> RealFlyBrain:
    if model_profile not in MODEL_PROFILES:
        raise ValueError(f"model_profile must be one of {MODEL_PROFILES}")
    if model_profile == "propagation" and synapse_stride != 10:
        raise ValueError(
            "propagation profile is validated only at synapse_stride=10"
        )
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    connectome = load_connectome(
        ConnectomePaths.from_directory(data_directory), device, synapse_stride=synapse_stride,
        weight_mode=("edge_counts" if model_profile == "propagation" else
                     "counts" if model_profile in ("voltage", "corrected") else "legacy"),
    )
    brain = RealFlyBrain(
        connectome, device, model_profile=model_profile, random_seed=random_seed,
        synaptic_gain=5.6 if model_profile == "propagation" else 1.0,
    )
    if model_profile == "propagation":
        brain.dn_input_gain = 5.0
    return brain
