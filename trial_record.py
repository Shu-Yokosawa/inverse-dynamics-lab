"""On-disk contract for the G1 headless trial."""

import json
import math
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

import g1_model


UNITS = {"time": "s", "q": "rad", "dq": "rad/s", "ddq": "rad/s^2", "tau": "N*m"}
ATOL = 1e-10


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def read_config(path: Path) -> dict:
    cfg = json.loads(path.read_bytes())
    fields = {"experiment", "seed", "steps", "dt_s", "timeout_s", "joint_names", "q0", "units"}
    if not isinstance(cfg, dict) or set(cfg) != fields or cfg["experiment"] != "g1_smoke_v1":
        raise ValueError("invalid experiment or configuration fields")
    if cfg["units"] != UNITS:
        raise ValueError(f"unit mismatch: expected {UNITS}")
    active = json.loads((g1_model.MODEL / "model.json").read_bytes())["active"]
    if cfg["joint_names"] != active:
        raise ValueError("joint_names must match the ordered G1 right arm")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if type(cfg["steps"]) is not int or not 2 <= cfg["steps"] <= 100_000:
        raise ValueError("steps must be an integer in [2, 100000]")
    for key, upper in (("dt_s", 0.01), ("timeout_s", 300)):
        if type(cfg[key]) not in (float, int) or not 0 < cfg[key] <= upper:
            raise ValueError(f"{key} must be in (0, {upper}]")
    q0 = cfg["q0"]
    if (not isinstance(q0, list) or len(q0) != len(active)
            or not all(type(x) in (float, int) and math.isfinite(x) for x in q0)):
        raise ValueError("q0 must contain seven finite angles")
    return cfg


def read_arrays(path: Path, cfg: dict) -> dict:
    try:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("expected an NPZ archive")
        with archive:
            if sorted(archive.files) != sorted(UNITS):
                raise ValueError("unexpected observation fields")
            arrays = {name: archive[name] for name in UNITS}
    except (BadZipFile, EOFError, ValueError) as exc:
        raise ValueError(f"invalid observation archive: {exc}") from exc
    for key, values in arrays.items():
        shape = (cfg["steps"],) if key == "time" else (cfg["steps"], 7)
        if values.shape != shape or values.dtype != np.float64 or not np.isfinite(values).all():
            raise ValueError(f"invalid {key} observations")
    t = arrays["time"]
    if not np.all(np.diff(t) > 0):
        raise ValueError("simulation time must be strictly increasing")
    if not np.allclose(t, np.arange(cfg["steps"]) * cfg["dt_s"], rtol=1e-11, atol=1e-14):
        raise ValueError("simulation time does not match dt_s")
    return arrays


def observations(directory: Path, cfg: dict) -> dict:
    arrays = read_arrays(directory / "observations.npz", cfg)
    if not np.array_equal(arrays["q"][0], cfg["q0"]) or np.any(arrays["dq"][0]):
        raise ValueError("initial state mismatch")
    return arrays


def load_run(directory: Path):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if manifest["reason"] != "completed":
        raise ValueError("reference trial did not complete")
    for name in ("config.json", "observations.npz"):
        if digest(directory / name) != manifest["sha256"][name]:
            raise ValueError(f"{name} hash mismatch")
    cfg = read_config(directory / "config.json")
    if manifest["seed"] != cfg["seed"] or manifest["samples"] != cfg["steps"]:
        raise ValueError("recorded seed or sample count differs from config")
    arrays = observations(directory, cfg)
    return manifest, cfg, arrays


def compare(reference, candidate) -> dict:
    old, cfg, expected = reference
    new, other, actual = candidate
    if old["sha256"]["urdf"] != new["sha256"]["urdf"]:
        raise ValueError("model hash mismatch")
    if cfg != other:
        raise ValueError("experiment configuration mismatch")
    errors = {key: float(np.max(np.abs(expected[key] - actual[key]))) for key in UNITS}
    return {"max_abs_error": errors, "atol": ATOL, "passed": max(errors.values()) <= ATOL}
