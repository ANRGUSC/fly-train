"""Generate FlyVis release arrays from the Trial 6 synthetic visual arena."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree

from flybrain.fetch_data import sha256
from flybrain.trial6_data import DEFAULT_DATA, DT, GROUPS, MAPPING, ONSET, ROOT

WIDTH, HEIGHT = 96, 32
DEG_PER_PIXEL = 2.25
AZIMUTH = math.radians(WIDTH * DEG_PER_PIXEL)
ELEVATION = math.radians(HEIGHT * DEG_PER_PIXEL)  # inferred square pixels


def starfield(az, el, seed=314159, cell_deg=4.5):
    """Deterministic high-contrast angular stars; texture is an assumption."""
    # Hash angular cells so images stay stationary under continuous motion.
    u = np.floor((az + math.pi) / math.radians(cell_deg)).astype(np.int64)
    v = np.floor((el + math.pi / 2) / math.radians(cell_deg)).astype(np.int64)
    h = ((u * 73856093) ^ (v * 19349663) ^ seed) & 0x7fffffff
    return np.where((h % 13) < 3, .95, .08).astype(np.float32)


def rotation(kind, angle):
    c, s = math.cos(angle), math.sin(angle)
    if kind == "roll":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if kind == "pitch":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def sample_rays(rays, condition, elapsed, speed_deg_s, seed, cell_deg=4.5):
    """Return brightness for a viewing ray as LED scene evolves."""
    t = max(0., elapsed)
    world = np.asarray(rays)
    screen_az = np.arctan2(world[:, 1], world[:, 0])
    screen_el = np.arcsin(np.clip(world[:, 2], -1, 1))
    inside_screen = (np.abs(screen_az) <= AZIMUTH / 2) & (np.abs(screen_el) <= ELEVATION / 2)
    # Each receptor sees a sampled LED pixel, rather than an infinite-resolution sky.
    step = math.radians(DEG_PER_PIXEL)
    pixel_az = (np.floor(screen_az / step) + .5) * step
    pixel_el = (np.floor(screen_el / step) + .5) * step
    world = np.column_stack((np.cos(pixel_el) * np.cos(pixel_az),
                             np.cos(pixel_el) * np.sin(pixel_az), np.sin(pixel_el)))
    sign = -1 if condition in ("roll_left", "pitch_up", "yaw_left") else 1
    if condition.startswith(("roll", "pitch", "yaw")):
        axis = condition.split("_")[0]
        world = world @ rotation(axis, sign * math.radians(speed_deg_s) * t).T
    elif condition in ("progressive", "regressive"):
        # Approximate finite-distance translation; distance and speed assumed.
        distance = 4.0
        disp = (.35 if condition == "progressive" else -.35) * t
        position = np.array([disp, 0., 0.])
        projection = world @ position
        radial = -projection + np.sqrt(np.maximum(0, projection ** 2 + distance ** 2 - disp ** 2))
        world = (position + radial[:, None] * world) / distance
    az = np.arctan2(world[:, 1], world[:, 0])
    el = np.arcsin(np.clip(world[:, 2], -1, 1))
    value = starfield(az, el, seed, cell_deg)
    if condition == "expansion" and t > 0:
        angle = np.arccos(np.clip(rays[:, 0], -1, 1))
        value[angle < math.radians(3 + 18 * t)] = .04
    value[~inside_screen] = .5
    return value


def sample_receptor_luminance(rays, condition, elapsed, speed_deg_s, seed,
                              cell_deg=4.5, acceptance_deg=0.):
    """Average a 3x3 angular patch when a finite receptor acceptance is set.

    This quadrature is an optical anti-aliasing approximation, not a measured
    Drosophila point-spread function.  A zero width reproduces Trial 1.
    """
    if acceptance_deg <= 0:
        return sample_rays(rays, condition, elapsed, speed_deg_s, seed, cell_deg)
    az = np.arctan2(rays[:, 1], rays[:, 0])
    el = np.arcsin(np.clip(rays[:, 2], -1., 1.))
    offsets = np.deg2rad(np.array([-acceptance_deg / 2, 0., acceptance_deg / 2]))
    samples = []
    for da in offsets:
        for de in offsets:
            aa = az + da
            ee = np.clip(el + de, -np.pi / 2, np.pi / 2)
            shifted = np.column_stack((np.cos(ee) * np.cos(aa),
                                       np.cos(ee) * np.sin(aa), np.sin(ee)))
            samples.append(sample_rays(shifted, condition, elapsed,
                                       speed_deg_s, seed, cell_deg))
    return np.mean(samples, axis=0)



def eye_vectors(model_nodes, side: str, graph_dir: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    names = np.asarray(model_nodes.type[:]).astype(str)
    u = np.asarray(model_nodes.u[:], dtype=float)
    v = np.asarray(model_nodes.v[:], dtype=float)
    receptors = np.flatnonzero(names == "R1")
    if len(receptors) != 721:
        raise ValueError("expected 721 FlyVis hex photoreceptors")
    expected_order = np.asarray([
        (a, b) for a in range(-15, 16)
        for b in range(max(-15, -15 - a), min(15, 15 - a) + 1)
    ])
    if not np.array_equal(np.column_stack((u[receptors], v[receptors])),
                          expected_order):
        raise ValueError("FlyVis R1 order differs from BoxEye hex ordering")
    columns = pd.read_csv(graph_dir / "column_assignment.csv.gz",
                          dtype={"root_id": str})
    eye = pd.read_csv(graph_dir / f"archive_783_{side}.csv",
                      dtype={"rootid": str})
    local = columns[(columns.hemisphere.eq(side)) & columns.type.eq("Mi1")]
    anchors = eye.merge(local, left_on="rootid", right_on="root_id",
                        validate="one_to_one", suffixes=("_eye", ""))
    grid = anchors[["p", "q"]].to_numpy(dtype=float)
    target = np.column_stack((-u[receptors] * (18 / 15),
                              v[receptors] * (17 / 15)))
    distance, nearest = cKDTree(grid).query(target)
    valid = distance <= 2.5
    vectors = anchors[["x_eye", "y_eye", "z"]].to_numpy()[nearest]
    return vectors, valid, {"side": side, "model_hex": len(receptors),
                     "mapped_model_hex_within_2p5": int(valid.sum()),
                     "unmapped_hex_set_to_constant_gray": int((~valid).sum()),
                     "median_nearest_distance_hex": float(np.median(distance)),
                     "max_nearest_distance_hex": float(np.max(distance)),
                     "unique_eye_columns_used": int(len(np.unique(nearest))),
                     "coordinate_rule": "FlyVis (u,v) to local (p,q)=(-u*18/15,v*17/15)"}


def generate(data: Path, texture: int, conditions: tuple[str, ...], output: Path) -> None:
    import flyvis
    from flyvis import NetworkView

    if output.exists():
        raise FileExistsError(f"Choose a new output file: {output}")
    torch.set_num_threads(1)
    metadata = json.loads((ROOT / "data/provenance/flyvis.json").read_text())
    directory = flyvis.results_dir / metadata["source_flyvis_checkpoint"]
    if (sha256(directory / "best_chkpt") != metadata["best_checkpoint_sha256"]
            or sha256(directory / "_meta.yaml") != metadata["network_metadata_sha256"]):
        raise ValueError("FlyVis checkpoint or metadata does not match Trial 6")
    model = NetworkView(directory).init_network()
    views = [eye_vectors(model.connectome.nodes, side, data / "flywire783")
             for side in ("left", "right")]
    mapping = pd.read_csv(MAPPING, dtype={"root_id": str})
    sources = mapping.flyvis_source_index.to_numpy(dtype=np.int64)
    names = np.asarray(model.connectome.nodes.type[:]).astype(str)
    np.testing.assert_array_equal(names[sources], mapping.primary_type.to_numpy())
    sides = np.where(mapping.side.eq("left"), 0, 1)
    release = {}
    for condition in conditions:
        movies = []
        for directions, valid, _ in views:
            frames = []
            for frame in range(2 * ONSET):
                luminance = sample_receptor_luminance(
                    directions, condition if frame >= ONSET else "static",
                    max(frame - ONSET, 0) * DT, 30.0, texture, 4.5, 0.0,
                )
                luminance[~valid] = 0.5
                frames.append(luminance)
            movies.append(np.stack(frames))
        movie = torch.as_tensor(np.stack(movies)[:, :, None, :], dtype=torch.float32)
        with torch.inference_mode():
            response = model.simulate(movie, DT).cpu()
        release[condition] = (10.0 + 20.0 * response[sides, :, sources].T).clamp(0, 150).numpy()
        np.testing.assert_array_equal(release[condition][:ONSET], release["static"][:ONSET])
        print(f"Generated {condition} for texture {texture}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as target:
        np.savez_compressed(target, targets=mapping.tensor_index.to_numpy(dtype=np.int64), **release)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texture", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--conditions", choices=GROUPS, nargs="+", default=tuple(GROUPS))
    args = parser.parse_args()
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("Specify each condition once")
    generate(args.data, args.texture, ("static", *args.conditions), args.out)
