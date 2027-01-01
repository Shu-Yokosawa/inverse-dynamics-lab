"""Read exactly one pinned M1 data split, without importing the plant generator."""

import json
from hashlib import sha256
from pathlib import Path

import g1_model
from trial_record import UNITS, digest, read_arrays


CASES = tuple(f"case_{i}" for i in range(4))
TRAJECTORIES = {"train": ("slow", "fast"), "validation": ("medium",), "final": ("smooth",)}
DT = 0.002
STEPS = 1250


def load_split(directory: Path, urdf: bytes, split: str) -> dict[str, list[dict]]:
    index = json.loads((directory / "index.json").read_bytes())
    if index["nominal_sha256"] != sha256(urdf).hexdigest():
        raise ValueError("nominal model mismatch")
    if index["units"] != UNITS or index["dt_s"] != DT or index["steps"] != STEPS:
        raise ValueError("unexpected units or sampling grid")
    if index["joint_names"] != json.loads((g1_model.MODEL / "model.json").read_bytes())["active"]:
        raise ValueError("unexpected joint order")
    names = TRAJECTORIES[split]
    hashes = index["files_sha256"]
    if set(hashes) != {f"{case}/{name}" for case in CASES for name in names}:
        raise ValueError(f"expected complete {split} split")
    result = {case: [] for case in CASES}
    for case in CASES:
        for name in names:
            path = directory / case / f"{name}.npz"
            if digest(path) != hashes[f"{case}/{name}"]:
                raise ValueError(f"observation hash mismatch: {case}/{name}")
            result[case].append(read_arrays(path, index))
    return result
