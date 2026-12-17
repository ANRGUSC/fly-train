#!/usr/bin/env python3
"""Resumable exploratory truncated-BPTT calibration on mapped v783 movies."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

from flybrain.paired_yaw import Experiment, digest, write_json
from flybrain.trial6_data import DEFAULT_DATA, PROTOCOL, paper_targets
from flybrain.trial6_snn import SparseSurrogateBrain

DECAY = float(np.exp(-0.02 / 0.3))


def side_rates(counts, left_mask, right_mask):
    return torch.stack((counts[:, left_mask].sum(dim=1) / (left_mask.sum() * 0.02),
                        counts[:, right_mask].sum(dim=1) / (right_mask.sum() * 0.02)), dim=1)


def calcium_baseline(rates):
    calcium = rates[0]
    history = []
    for rate in rates:
        calcium = DECAY * calcium + (1 - DECAY) * rate
        history.append(5.0 + calcium)
    baseline = torch.stack(history)[50:150].mean(dim=0)
    return calcium, baseline


def detached(state):
    return tuple(value.detach() for value in state)


def warmup(model, targets, static_release, left_mask, right_mask):
    with torch.no_grad():
        counts, state = model(targets, static_release[:150])
        calcium, baseline = calcium_baseline(side_rates(counts, left_mask, right_mask))
    return detached(state), calcium.detach(), baseline.detach()


def process_batch(model, optimizer, experiment, condition, texture_batch,
                  paper, chunk_frames, device):
    examples = []
    for texture in texture_batch:
        source_indices, release = experiment.visual(texture, ("static", condition), split="training")
        source_indices = torch.as_tensor(source_indices, dtype=torch.long, device=device)
        static = torch.as_tensor(release["static"], dtype=torch.float32, device=device)
        motion = torch.as_tensor(release[condition], dtype=torch.float32, device=device)
        examples.append({"texture": texture, "sources": source_indices,
                         "static": static, "motion": motion})
    sides = np.array([cell["side"] for cell in experiment.cells])
    left_mask = torch.as_tensor(sides == "left", device=device)
    right_mask = torch.as_tensor(sides == "right", device=device)
    for example in examples:
        example["state"], example["calcium"], example["f0"] = warmup(
            model, example["sources"], example["static"], left_mask, right_mask)
        with torch.no_grad():
            counts, state = model(example["sources"], example["motion"][150:175],
                                  state=example["state"])
            calcium = example["calcium"]
            for rate in side_rates(counts, left_mask, right_mask):
                calcium = DECAY * calcium + (1 - DECAY) * rate
            example["state"] = detached(state)
            example["calcium"] = calcium.detach()
    optimizer.zero_grad(set_to_none=True)
    losses = []
    stop = 125
    total_frames = stop - 25
    for start in range(25, stop, chunk_frames):
        end = min(start + chunk_frames, stop)
        movie_predictions = []
        for example in examples:
            counts, state = model(example["sources"],
                                  example["motion"][150 + start:150 + end],
                                  state=example["state"])
            calcium = example["calcium"]
            predicted = []
            for rate in side_rates(counts, left_mask, right_mask):
                calcium = DECAY * calcium + (1 - DECAY) * rate
                predicted.append((5.0 + calcium - example["f0"]) / example["f0"])
            movie_predictions.append(torch.stack(predicted))
            example["state"] = detached(state)
            example["calcium"] = calcium.detach()
        prediction = torch.stack(movie_predictions).mean(dim=0)
        target = torch.as_tensor(paper[condition][start:end], dtype=torch.float32,
                                 device=device)
        loss = functional.smooth_l1_loss(prediction, target, reduction="sum") / (2 * total_frames)
        loss.backward()
        losses.append(float(loss.detach()))
    optimizer.step()
    with torch.no_grad():
        model.threshold_shift_v.clamp_(-0.002, 0.002)
        model.bias_a.clamp_(-2e-10, 2e-10)
    return {
        "condition": condition, "textures": texture_batch,
        "huber_loss": float(sum(losses)),
        "threshold_shift_v": float(model.threshold_shift_v.detach()),
        "bias_a": float(model.bias_a.detach()),
        "frames_supervised": total_frames,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=Path("runs/pilot-training"))
    parser.add_argument("--protocol", type=Path, default=PROTOCOL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--chunk-frames", type=int, default=2)
    parser.add_argument("--family", choices=("threshold", "bias", "combined"), default="threshold")
    parser.add_argument("--max-batches", type=int, help="Stop after this many batches in this invocation")
    args = parser.parse_args()
    if min(args.epochs, args.chunk_frames, args.max_batches or 1) < 1 or args.max_batches == 0:
        parser.error("Epochs, chunk frames, and the optional batch cap must be positive")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be finite and positive")

    protocol = json.loads(args.protocol.read_text())
    train_textures = protocol["training_texture_seeds"]
    development = protocol["development_texture_seeds"]
    locked = protocol["locked_texture_seeds"]
    if len(set(train_textures + development + locked)) != len(train_textures + development + locked):
        raise ValueError("Texture splits must be disjoint")
    if set(protocol["training_conditions"]) & set(protocol["heldout_conditions"]):
        raise ValueError("A held out condition appears in training")
    config = {
        "protocol_sha256": digest(args.protocol), "graph_sha256": protocol["graph_sha256"],
        "device": args.device, "epochs": args.epochs, "chunk_frames": args.chunk_frames,
        "family": args.family, "learning_rate": args.learning_rate, "batch_size": 2,
    }
    checkpoint_path = args.out / "checkpoint.pt"
    saved = (torch.load(checkpoint_path, map_location=args.device, weights_only=True)
             if checkpoint_path.is_file() else None)
    if saved is not None and saved["config"] != config:
        raise ValueError("Resume configuration changed. Choose a new output directory.")
    if args.out.joinpath("parameters.json").exists() and saved is None:
        raise ValueError("Existing parameters have no training checkpoint in this directory")

    experiment = Experiment(args.out, args.data)
    if experiment.graph_hash != config["graph_sha256"]:
        raise ValueError("Training graph hash differs from protocol")
    device = torch.device(args.device)
    model = SparseSurrogateBrain(experiment.graph, [cell["index"] for cell in experiment.cells]).to(device)
    model.threshold_shift_v.requires_grad_(args.family in ("threshold", "combined"))
    model.bias_a.requires_grad_(args.family in ("bias", "combined"))
    groups = []
    if model.threshold_shift_v.requires_grad:
        groups.append({"params": [model.threshold_shift_v], "lr": args.learning_rate})
    if model.bias_a.requires_grad:
        groups.append({"params": [model.bias_a], "lr": args.learning_rate * 1e-7})
    optimizer = torch.optim.Adam(groups)
    history = []
    if saved is not None:
        with torch.no_grad():
            model.threshold_shift_v.copy_(saved["threshold_shift_v"])
            model.bias_a.copy_(saved["bias_a"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]

    paper = paper_targets()
    batches = []
    for epoch in range(args.epochs):
        epoch_batches = [(condition, train_textures[index:index + 2])
                         for condition in protocol["training_conditions"]
                         for index in range(0, len(train_textures), 2)]
        random.Random(713 + epoch).shuffle(epoch_batches)
        batches.extend(epoch_batches)
    start_index = len(history)
    stop_index = (len(batches) if args.max_batches is None else
                  min(len(batches), start_index + args.max_batches))
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "config.json", config)
    for batch_index in range(start_index, stop_index):
        condition, textures = batches[batch_index]
        start = time.monotonic()
        result = process_batch(model, optimizer, experiment, condition, textures,
                               paper, args.chunk_frames, device)
        result.update(batch_index=batch_index, elapsed_s=time.monotonic() - start)
        history.append(result)
        temp = checkpoint_path.with_suffix(".tmp")
        torch.save({"config": config, "history": history, "optimizer": optimizer.state_dict(),
                    "threshold_shift_v": model.threshold_shift_v.detach().cpu(),
                    "bias_a": model.bias_a.detach().cpu()}, temp)
        temp.replace(checkpoint_path)
        write_json(args.out / "training.json", history)
        print(json.dumps(result), flush=True)
    if len(history) == len(batches):
        write_json(args.out / "parameters.json", {
            "id": "retrained_" + args.family, "family": args.family, "type_gains": {},
            "threshold_shift_v": float(model.threshold_shift_v.detach()),
            "bias_a": float(model.bias_a.detach()),
        })


if __name__ == "__main__":
    main()
