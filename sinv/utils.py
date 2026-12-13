"""Config loading (with `base:` inheritance), seeding and small helpers."""
from __future__ import annotations

import copy
import os
import random
from typing import Any, Dict

import numpy as np
import torch
import yaml


def deep_update(base: Dict, over: Dict) -> Dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str, overrides: Dict[str, Any] | None = None) -> Dict:
    """Load a YAML config. A `base:` key names a parent config (relative to this file)."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "base" in cfg:
        parent = os.path.join(os.path.dirname(path), cfg.pop("base"))
        cfg = deep_update(load_config(parent), cfg)
    if overrides:
        cfg = deep_update(cfg, overrides)
    return cfg


def set_override(cfg: Dict, dotted: str, value: str) -> None:
    """Apply `a.b.c=value` (value parsed as YAML) in place."""
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def add_set_arg(ap) -> None:
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config entry (YAML value), e.g. --set train.epochs=1")


def apply_sets(cfg: Dict, sets) -> Dict:
    for kv in sets or []:
        k, v = kv.split("=", 1)
        set_override(cfg, k, v)
    return cfg
