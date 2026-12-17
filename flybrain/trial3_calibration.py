"""Trial 3 scoring and constrained observation tools (no motor decoder).

Pure functions deliberately separate saved spikes from measured fluorescence.
The observation model is a hypothesis until its kinetics and baseline are
constrained independently; it cannot turn a sign failure into a circuit pass.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PRIMARY = ("yaw_right", "yaw_left", "regressive")
PAPER_GROUP = {"yaw_right": "Y-", "yaw_left": "Y+", "regressive": "Rg"}
TARGET = {"yaw_right": (-1, 1), "yaw_left": (1, -1), "regressive": (1, 1)}


@dataclass(frozen=True)
class CalciumParameters:
    tau_s: float = 0.30
    gain: float = 1.0
    fluorescence_floor: float = 5.0

    def __post_init__(self) -> None:
        if not (self.tau_s > 0 and self.gain >= 0 and self.fluorescence_floor > 0):
            raise ValueError("calcium kinetics, gain, and fluorescence floor must be physical")


def causal_calcium(rate_hz: np.ndarray, dt_s: float,
                   params: CalciumParameters) -> np.ndarray:
    """Exact discrete update for a first-order causal low-pass calcium proxy."""
    rate = np.asarray(rate_hz, dtype=float)
    if rate.ndim != 1 or dt_s <= 0 or not np.all(np.isfinite(rate)) or np.any(rate < 0):
        raise ValueError("rates must be a finite nonnegative 1D series")
    decay = float(np.exp(-dt_s / params.tau_s))
    state = float(rate[0]) if len(rate) else 0.0
    out = np.empty_like(rate)
    for i, value in enumerate(rate):
        state = decay * state + (1 - decay) * float(value)
        out[i] = params.fluorescence_floor + params.gain * state
    return out


def delta_f_over_f(fluorescence: np.ndarray, onset: int, dt_s: float,
                   baseline_window_s: float = 2.0) -> np.ndarray:
    f = np.asarray(fluorescence, dtype=float)
    n = round(baseline_window_s / dt_s)
    if f.ndim != 1 or onset < n or onset >= len(f) or n < 1:
        raise ValueError("invalid fluorescence baseline window")
    f0 = float(np.mean(f[onset - n:onset]))
    if not np.isfinite(f0) or f0 <= 1e-9:
        raise ValueError("near-zero/nonfinite baseline fluorescence")
    return (f - f0) / f0


def legacy_effect(run: dict, condition: str, side: str) -> float:
    rows = {r["condition"]: r for r in run["results"]}
    if condition not in rows or "static" not in rows:
        raise ValueError("moving condition and static control required")
    def drift(row: dict) -> float:
        return row[f"stimulus_rate_{side}_hz_per_cell"] - row[f"baseline_rate_{side}_hz_per_cell"]
    return float(drift(rows[condition]) - drift(rows["static"]))


def spike_rate_trace(row: dict, side: str, dt_s: float) -> np.ndarray:
    n = sum(c["side"] == side for c in row["per_cell"])
    if not n:
        raise ValueError("empty DNg02 side")
    return np.asarray(row[f"spikes_per_frame_{side}"], dtype=float) / (n * dt_s)


def calcium_trace(run: dict, condition: str, side: str,
                  params: CalciumParameters) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row = next(r for r in run["results"] if r["condition"] == condition)
    dt = float(run["dt_s"])
    onset = round(float(run["baseline_s"]) / dt)
    rate = spike_rate_trace(row, side, dt)
    f = causal_calcium(rate, dt, params)
    relative_time = (np.arange(len(rate)) - onset) * dt
    return relative_time, rate, delta_f_over_f(f, onset, dt)


def summarize_run(run: dict, paper: dict | None = None,
                  calcium: CalciumParameters = CalciumParameters(),
                  margin_spikes: int = 2) -> dict:
    """Strict and finite-resolution sign scores plus descriptive calcium error.

    A 2-spike margin is an engineering resolution rule for the 2 s primary
    window, declared before test evaluation; it is not a biological threshold.
    """
    dt = float(run["dt_s"])
    onset = round(float(run["baseline_s"]) / dt)
    start, end = round(.5 / dt), round(2.5 / dt)
    static = next(r for r in run["results"] if r["condition"] == "static")
    rows = {r["condition"]: r for r in run["results"]}
    result = {"model_measure": "static-adjusted spikes/s/cell in 0.5-2.5 s window",
              "calcium_measure": "illustrative causal first-order observation model, not calibrated GCaMP6f",
              "calcium_parameters": vars(calcium),
              "margin_spikes_per_side": margin_spikes, "conditions": {}}
    for condition in PRIMARY:
        if condition not in rows:
            result["conditions"][condition] = {"status": "unrun"}
            continue
        row = rows[condition]
        effects, margins, calcium_metrics = [], [], {}
        for side in ("left", "right"):
            n_cells = sum(c["side"] == side for c in row["per_cell"])
            def window_count(r: dict) -> int:
                frames = np.asarray(r[f"spikes_per_frame_{side}"])
                return int(frames[onset + start:onset + end].sum()
                           - frames[start:end].sum())
            count = window_count(row) - window_count(static)
            effects.append(count / (n_cells * (end-start) * dt))
            margins.append(count)
            if paper is not None and condition in paper:
                t, rate, dff = calcium_trace(run, condition, side, calcium)
                measured_t = np.asarray(paper[condition]["time_s"])
                measured = np.asarray(paper[condition][side])
                mask = (measured_t >= .5) & (measured_t <= 2.5)
                predicted = np.interp(measured_t[mask], t, dff)
                actual = measured[mask]
                calcium_metrics[side] = {"mae": float(np.mean(np.abs(predicted-actual))),
                                         "rmse": float(np.sqrt(np.mean((predicted-actual)**2))),
                                         "mean_error": float(np.mean(predicted-actual)),
                                         "correlation": (float(np.corrcoef(predicted, actual)[0, 1])
                                                         if len(actual)>2 and np.std(predicted)>1e-12
                                                         and np.std(actual)>1e-12 else None),
                                         "predicted_mean_dff": float(np.mean(predicted)),
                                         "measured_mean_dff": float(np.mean(actual))}
        time_course = {}
        for side in ("left", "right"):
            movement = spike_rate_trace(row, side, dt)
            control = spike_rate_trace(static, side, dt)
            net = movement - control
            smooth = np.convolve(net, np.ones(5)/5, mode="same")
            wanted_side = TARGET[condition][0 if side == "left" else 1]
            above = wanted_side * smooth[onset:] >= 1.0
            first = next((i for i in range(max(0, len(above)-4))
                          if np.all(above[i:i+5])), None)
            time_course[side] = {
                "baseline_hz_per_cell": float(np.mean(movement[:onset])),
                "static_control_baseline_drift_last_minus_first_second_hz_per_cell":
                    float(np.mean(control[onset-round(1/dt):onset])
                          - np.mean(control[:round(1/dt)])),
                "first_sustained_threshold_crossing_s_after_onset":
                    float(first*dt) if first is not None else None,
                "threshold_rule": "5 consecutive 20-ms bins of 5-bin smoothed static-adjusted rate at least 1 Hz/cell in target direction; descriptive",
                "late_1p5_to_2p5_s_static_adjusted_mean_hz_per_cell":
                    float(np.mean(net[onset+round(1.5/dt):onset+round(2.5/dt)])),
                "offset_latency": None,
                "offset_note": "No post-motion recording in this six-second simulated run"}
        signs = tuple(int(np.sign(x)) for x in effects)
        wanted = TARGET[condition]
        result["conditions"][condition] = {
            "status": "evaluated", "window_effect_hz_per_cell_lr": effects,
            "window_count_lr": margins, "strict_pass": signs == wanted,
            "margin_pass": all(margins[i] * wanted[i] >= margin_spikes for i in range(2)),
            "legacy_3s_effect_hz_per_cell_lr": [legacy_effect(run, condition, side)
                                                  for side in ("left", "right")],
            "calcium": calcium_metrics, "time_course": time_course}
    result["strict_pass_count"] = sum(v.get("strict_pass", False) for v in result["conditions"].values())
    result["margin_pass_count"] = sum(v.get("margin_pass", False) for v in result["conditions"].values())
    return result


def read_paper_hdf5(path: Path) -> dict:
    import h5py
    out = {}
    with h5py.File(path, "r") as f:
        for condition, group_name in PAPER_GROUP.items():
            group = f[f"fig4D {group_name}"]
            out[condition] = {"time_s": group["xF"][()].astype(float).tolist(),
                              "left": group["yFLgrandMn"][()].astype(float).tolist(),
                              "right": group["yFRgrandMn"][()].astype(float).tolist(),
                              "trace_columns_untyped": int(group["yFLs"].shape[1])}
    return out


def validate_split(manifest: dict) -> None:
    seeds = [(manifest[name]["texture_seed"], manifest[name]["neural_seed"])
             for name in ("training", "development", "locked_stimulus_test")]
    if len(set(seeds)) != 3:
        raise ValueError("split leakage: duplicate scene/neural seed pair")
    if not manifest.get("created_before_trial3_fit"):
        raise ValueError("split was not frozen before fitting")


def validate_parameter_registry(registry: dict, values: dict) -> None:
    declared = {p["name"]: p for p in registry["parameters"]}
    if set(values) - declared.keys():
        raise ValueError("undeclared parameter")
    for name, value in values.items():
        p = declared[name]
        if not np.isfinite(value) or not p["bounds"][0] <= value <= p["bounds"][1]:
            raise ValueError(f"{name} outside predeclared bounds")
        if "left" in name or "right" in name or "condition" in name:
            raise ValueError("side/condition-specific fitting forbidden")


def verify_fixed_signed_topology(original_indices: np.ndarray, original_weights: np.ndarray,
                                 candidate_indices: np.ndarray, candidate_weights: np.ndarray) -> None:
    """Guard a physiological efficacy change against adjacency or sign edits.

    Indices must be in the same coalesced order. Multipliers may change
    magnitudes; synapse counts remain in the original saved graph tensor.
    """
    a = np.asarray(original_indices)
    b = np.asarray(candidate_indices)
    x = np.asarray(original_weights, float)
    y = np.asarray(candidate_weights, float)
    if a.shape != b.shape or not np.array_equal(a, b) or x.shape != y.shape:
        raise ValueError("anatomical adjacency changed")
    if not np.all(np.isfinite(y)) or not np.array_equal(np.sign(x), np.sign(y)):
        raise ValueError("edge sign changed or nonfinite efficacy")
