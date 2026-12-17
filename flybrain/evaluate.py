#!/usr/bin/env python3
"""Development check and frozen fresh-texture test for the deadline pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from flybrain.paired_yaw import Experiment, digest, write_json
from flybrain.trial3_calibration import CalciumParameters, calcium_trace
from flybrain.trial6_data import DEFAULT_DATA, GROUPS, PROTOCOL, ROOT, paper_targets

BASELINE = ROOT / "models/baseline.json"
PUBLISHED = ROOT / "models/trial6-threshold.json"


def calcium_metrics(runs, conditions, targets):
    rows = []
    for condition in conditions:
        for side_index, side in enumerate(("left", "right")):
            predictions = []
            for run in runs:
                times, _, predicted = calcium_trace(run["population_run"], condition,
                                                    side, CalciumParameters())
                predictions.append(np.interp(np.arange(150) * 0.02, times, predicted))
            average = np.stack(predictions).mean(axis=0)
            observed = targets[condition][:, side_index]
            difference = average[25:125] - observed[25:125]
            rows.append({"condition": condition, "side": side,
                         "mae": float(np.mean(np.abs(difference))),
                         "rmse": float(np.sqrt(np.mean(difference ** 2))),
                         "huber": float(np.mean(np.where(np.abs(difference) < 1,
                                                          0.5 * difference ** 2,
                                                          np.abs(difference) - 0.5)))})
    return {"rows": rows,
            "mean_huber": float(np.mean([row["huber"] for row in rows])),
            "mean_rmse": float(np.mean([row["rmse"] for row in rows]))}


def run_stage(stage, parameters, output, data, protocol_file=PROTOCOL):
    protocol = json.loads(protocol_file.read_text())
    candidate = json.loads(parameters.read_text())
    baseline = json.loads(BASELINE.read_text())
    if candidate["id"] == baseline["id"]:
        raise ValueError("Use a distinct candidate ID for comparison with the baseline")
    identity = {
        "parameters_sha256": digest(parameters),
        "baseline_sha256": digest(BASELINE),
        "protocol_sha256": digest(protocol_file),
    }
    if stage == "locked":
        frozen_path = output / "frozen_checkpoint.json"
        if not frozen_path.exists():
            raise ValueError("Development must freeze the checkpoint before locked access")
        frozen = json.loads(frozen_path.read_text())
        if frozen["identity"] != identity:
            raise ValueError("Frozen checkpoint or protocol changed")
        conditions = ("static", *GROUPS)
        textures = protocol["locked_texture_seeds"]
    else:
        conditions = ("static", *protocol["training_conditions"])
        textures = protocol["development_texture_seeds"]
    experiment = Experiment(output, data)
    if experiment.graph_hash != protocol["graph_sha256"]:
        raise ValueError("Evaluation graph differs from pilot protocol")
    targets = paper_targets()
    result = {}
    all_runs = {}
    for model in (baseline, candidate):
        runs = [experiment.run(model, texture, protocol["neural_seed"], stage,
                               full_trace=False, conditions=conditions)
                for texture in textures]
        all_runs[model["id"]] = runs
        scored = [condition for condition in conditions if condition != "static"]
        result[model["id"]] = {
            "candidate": model,
            "calcium": calcium_metrics(runs, scored, targets),
            "baseline_hz_lr": [run["baseline_hz_lr"] for run in runs],
            "static_drift_hz_lr": [run["static_drift_hz_lr"] for run in runs],
            "minimum_voltage_v": [run["min_membrane_voltage_v"] for run in runs],
            "runs": [{"texture": run["texture_seed"], "effects_lr": run["effects_lr"],
                      "yaw_strict": run["yaw_strict"], "yaw_margin": run["yaw_margin"],
                      "regressive_strict": run["regressive_strict"],
                      "regressive_margin": run["regressive_margin"],
                      "both_strict": run["both_strict"], "both_margin": run["both_margin"],
                      "m_yaw": run["m_yaw"]} for run in runs],
        }
        write_json(output / f"{stage}_progress.json", result)
    write_json(output / f"{stage}_summary.json", {
        "status": "small historically informed pilot, not the 100-texture four-fold study",
        "stage": stage, "textures": textures, "conditions": list(conditions),
        "models": result,
    })
    if stage == "development":
        write_json(output / "frozen_checkpoint.json", {
            "identity": identity,
            "candidate": candidate,
            "selection": "Single predeclared candidate; no tuning after development",
            "development_mean_huber": result[candidate["id"]]["calcium"]["mean_huber"],
            "frozen_before_locked": True,
        })
    else:
        figure, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
        for axis, condition in zip(axes, ("yaw_right", "yaw_left", "regressive")):
            for model_index, model_id in enumerate(("baseline", candidate["id"])):
                values = np.array([run["effects_lr"][condition]
                                   for run in result[model_id]["runs"]])
                for texture_index, pair in enumerate(values):
                    positions = np.array([0, 1]) + (model_index - 0.5) * 0.31
                    axis.scatter(positions, pair, marker="o" if texture_index == 0 else "s",
                                 color="#137c8b" if model_index == 0 else "#cb5d3f",
                                 s=45, alpha=0.8,
                                 label=model_id if condition == "yaw_right" and texture_index == 0 else None)
                axis.plot(np.array([0, 1]) + (model_index - 0.5) * 0.31,
                          values.mean(axis=0), color="#137c8b" if model_index == 0 else "#cb5d3f",
                          linewidth=2)
            axis.axhline(0, color="black", linewidth=0.7)
            axis.set_title(condition.replace("_", " "))
            axis.set_xticks([0, 1], ["Left", "Right"])
            axis.grid(alpha=0.2)
        axes[0].set_ylabel("Static-adjusted spikes/s/cell")
        figure.legend(loc="lower center", bbox_to_anchor=(0.5, 0.01),
                      ncol=2, frameon=False)
        figure.suptitle("Deadline pilot: two fresh textures per condition")
        figure.tight_layout(rect=[0, 0.10, 1, 0.92])
        figure.savefig(output / "locked_primary_responses.png", dpi=160)
        plt.close(figure)
        for side_index, side in enumerate(("left", "right")):
            figure, axes = plt.subplots(4, 2, figsize=(11, 12), sharex=True)
            times = np.arange(150) * 0.02
            for axis, condition in zip(axes.flat, GROUPS):
                axis.plot(times, targets[condition][:, side_index], color="black",
                          linewidth=1.8, label="published" if condition == "yaw_right" else None)
                for model_id, color in (("baseline", "#137c8b"),
                                        (candidate["id"], "#cb5d3f")):
                    predictions = []
                    for run in all_runs[model_id]:
                        neural_time, _, predicted = calcium_trace(
                            run["population_run"], condition, side, CalciumParameters())
                        predictions.append(np.interp(times, neural_time, predicted))
                    axis.plot(times, np.stack(predictions).mean(axis=0), color=color,
                              linewidth=1.3,
                              label=model_id if condition == "yaw_right" else None)
                axis.axhline(0, color="#777777", linewidth=0.6)
                axis.set_title(condition.replace("_", " "))
                axis.set_ylabel("ΔF/F")
                axis.grid(alpha=0.2)
            for axis in axes[-1]:
                axis.set_xlabel("Seconds after motion onset")
            figure.legend(loc="lower center", bbox_to_anchor=(0.5, 0.01),
                          ncol=3, frameon=False)
            figure.suptitle(f"Deadline pilot: {side} DNg02 calcium proxy versus published mean")
            figure.tight_layout(rect=[0, 0.04, 1, 0.96])
            figure.savefig(output / f"locked_calcium_{side}.png", dpi=160)
            plt.close(figure)
    print(json.dumps({model_id: {"mean_calcium_huber": data["calcium"]["mean_huber"],
                                  "yaw_passes": (sum(run["yaw_strict"] for run in data["runs"])
                                                 if stage == "locked" else None),
                                  "both_passes": (sum(run["both_strict"] for run in data["runs"])
                                                  if stage == "locked" else None)}
                      for model_id, data in result.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "locked"))
    parser.add_argument("--parameters", type=Path, default=PUBLISHED)
    parser.add_argument("--out", type=Path, default=Path("runs/published-evaluation"))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    args = parser.parse_args()
    run_stage(args.stage, args.parameters, args.out, args.data, args.protocol)
