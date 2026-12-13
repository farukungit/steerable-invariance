"""Requirements schema: what a user asks for, validated before any design decision.

Example (requirements_examples/cifar_six.yaml):

    task: classification
    dataset: cifar10
    transformations:
      - {name: rotation, range: [-45, 45], control: switchable}
      - {name: hue, range: [-0.4, 0.4], control: switchable}
    targets: {I_ignore: 0.85, S_respond: 0.6, max_interference: 0.05, min_accuracy: 0.8}
    budget: {gpu: T4, hours: 2}

control: switchable (a bit of c), ignore (always invariant) or respond (always sensitive).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import yaml

SUPPORTED = {
    # name: (parameter dims, hard limits per dim, default range)
    "rotation": (1, (-180.0, 180.0), ([-45.0], [45.0])),
    "scale": (1, (0.3, 3.0), ([0.75], [1.25])),
    "translation": (2, (-16.0, 16.0), ([-4.0, -4.0], [4.0, 4.0])),
    "hue": (1, (-0.5, 0.5), ([-0.4], [0.4])),
    "brightness": (1, (0.1, 3.0), ([0.6], [1.4])),
    "blur": (1, (0.0, 4.0), ([0.0], [1.5])),
}
ALIASES = {"rotate": "rotation", "rotations": "rotation", "zoom": "scale", "scaling": "scale",
           "shift": "translation", "translate": "translation", "colour": "hue", "color": "hue",
           "hue shift": "hue", "brightness change": "brightness", "illumination": "brightness",
           "gaussian blur": "blur", "defocus": "blur"}
DATASETS = {"cifar10": {"size": 32, "classes": 10, "n_train": 50000},
            "fmnist": {"size": 32, "classes": 10, "n_train": 60000}}
GPU_SPEED = {"T4": 1.0, "P100": 1.6, "V100": 2.4, "L4": 1.5, "A100": 4.0, "CPU": 0.02}


class RequirementError(ValueError):
    pass


@dataclass
class TransformReq:
    name: str
    low: List[float]
    high: List[float]
    control: str = "switchable"


@dataclass
class Requirements:
    task: str
    dataset: str
    transforms: List[TransformReq]
    targets: Dict[str, float] = field(default_factory=dict)
    budget: Dict[str, object] = field(default_factory=dict)
    heldout_combinations: Optional[int] = None
    notes: List[str] = field(default_factory=list)

    @property
    def switchable(self) -> List[TransformReq]:
        return [t for t in self.transforms if t.control == "switchable"]


DEFAULT_TARGETS = {"I_ignore": 0.85, "S_respond": 0.6, "max_interference": 0.05, "min_accuracy": 0.8}


def _canon(name: str) -> str:
    n = str(name).strip().lower()
    return ALIASES.get(n, n)


def _range(name: str, r) -> Tuple[List[float], List[float]]:
    dims, (lo_lim, hi_lim), default = SUPPORTED[name]
    if r is None:
        return list(default[0]), list(default[1])
    if isinstance(r, (int, float)):                      # symmetric magnitude, e.g. 30 -> [-30, 30]
        r = [-abs(float(r)), abs(float(r))]
    if len(r) != 2:
        raise RequirementError(f"{name}: range must be [low, high]")
    lo, hi = r
    lo = [float(lo)] * dims if not isinstance(lo, (list, tuple)) else [float(v) for v in lo]
    hi = [float(hi)] * dims if not isinstance(hi, (list, tuple)) else [float(v) for v in hi]
    for a, b in zip(lo, hi):
        if not a < b:
            raise RequirementError(f"{name}: empty range [{a}, {b}]")
        if a < lo_lim or b > hi_lim:
            raise RequirementError(f"{name}: range [{a}, {b}] outside the supported [{lo_lim}, {hi_lim}]")
    return lo, hi


def parse(obj: dict) -> Requirements:
    if not isinstance(obj, dict):
        raise RequirementError("requirements must be a mapping")
    task = obj.get("task", "classification")
    if task != "classification":
        raise RequirementError(f"task '{task}' not supported (classification only)")
    ds = str(obj.get("dataset", "cifar10")).lower().replace("-", "")
    if ds not in DATASETS:
        raise RequirementError(f"dataset '{ds}' not supported; one of {sorted(DATASETS)}")
    trs, seen = [], set()
    for t in obj.get("transformations", []):
        if isinstance(t, str):
            t = {"name": t}
        name = _canon(t.get("name", ""))
        if name not in SUPPORTED:
            raise RequirementError(f"transformation '{t.get('name')}' not supported; one of {sorted(SUPPORTED)}")
        if name in seen:
            raise RequirementError(f"transformation '{name}' listed twice")
        seen.add(name)
        ctl = str(t.get("control", "switchable")).lower()
        if ctl not in ("switchable", "ignore", "respond"):
            raise RequirementError(f"{name}: control must be switchable, ignore or respond")
        lo, hi = _range(name, t.get("range"))
        trs.append(TransformReq(name, lo, hi, ctl))
    if not trs:
        raise RequirementError("no transformations given")
    targets = {**DEFAULT_TARGETS, **(obj.get("targets") or {})}
    for k, v in targets.items():
        if k not in DEFAULT_TARGETS:
            raise RequirementError(f"unknown target '{k}'; one of {sorted(DEFAULT_TARGETS)}")
        if not 0.0 <= float(v) <= 1.0:
            raise RequirementError(f"target {k} must be in [0, 1]")
    budget = {"gpu": "T4", "hours": 2.0, **(obj.get("budget") or {})}
    if str(budget["gpu"]) not in GPU_SPEED:
        raise RequirementError(f"gpu '{budget['gpu']}' unknown; one of {sorted(GPU_SPEED)}")
    if float(budget["hours"]) <= 0:
        raise RequirementError("budget.hours must be positive")
    return Requirements(task, ds, trs, {k: float(v) for k, v in targets.items()}, budget,
                        obj.get("heldout_combinations"), list(obj.get("notes", [])))


def load(path: str) -> Requirements:
    with open(path, encoding="utf-8") as f:
        return parse(yaml.safe_load(f))
