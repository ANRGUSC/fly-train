"""Frozen Trial 6 data, condition targets, and anatomical readout."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "config/pilot.json"
DEFAULT_DATA = ROOT / ".data"
PAPER = ROOT / "data/namiki_2022/fig4D_dataset.hdf5"
MAPPING = ROOT / "data/provenance/flyvis_to_flywire.csv.gz"
GRAPH = ROOT / "data/provenance/graph.json"
GROUPS = {
    "yaw_right": "Y-", "yaw_left": "Y+", "roll_right": "R-",
    "roll_left": "R+", "pitch_down": "P-", "pitch_up": "P+",
    "progressive": "Pg", "regressive": "Rg",
}
DT = 0.02
ONSET = 150


def paper_targets() -> dict[str, np.ndarray]:
    path = PAPER.with_name("condition_means.json")
    data = json.loads(path.read_text())
    return {condition: np.asarray(values, dtype=np.float64)
            for condition, values in data["targets"].items()}


def dng02_cells(neurons) -> list[dict]:
    anatomy = json.loads(GRAPH.read_text())["dng02"]
    actual = []
    for cell in anatomy:
        row = neurons.iloc[cell["index"]]
        if (str(row.root_id) != cell["root_id"] or row.side != cell["side"]
                or not row.primary_type.startswith("DNg02_")):
            raise ValueError(f"DNg02 membership or graph ordering changed at {cell}")
        actual.append({**cell, "type": row.primary_type})
    return actual


class FrozenVisuals:
    """Read the exact mapped FlyVis release arrays used by the original pilot."""

    def __init__(self, data: Path, neurons):
        self.root = data / "visual"
        mapping = pd.read_csv(MAPPING, dtype={"root_id": str})
        self.target = mapping.tensor_index.to_numpy(dtype=np.int64)
        cells = neurons.iloc[self.target]
        for got, expected in ((cells.root_id.astype(str), mapping.root_id),
                              (cells.primary_type, mapping.primary_type),
                              (cells.side, mapping.side)):
            np.testing.assert_array_equal(got.to_numpy(), expected.to_numpy())

    def load(self, split: str, texture: int, conditions: tuple[str, ...]):
        if not conditions or conditions[0] != "static" or len(set(conditions)) != len(conditions):
            raise ValueError("Visual conditions must be unique and start with static")
        path = self.root / split / f"{texture}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run python -m flybrain.fetch_data first.")
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["targets"], self.target)
            release = {condition: archive[condition] for condition in conditions}
        static = release["static"]
        for condition, values in release.items():
            if values.shape != (2 * ONSET, self.target.size) or values.dtype != np.float32:
                raise ValueError(f"Unexpected data shape or dtype in {path}, {condition}")
            if condition != "static":
                np.testing.assert_array_equal(values[:ONSET], static[:ONSET])
        return self.target, release
