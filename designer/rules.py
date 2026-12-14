"""Rule engine: requirements -> resolved training config, with the reason for every choice.

Each rule appends a `Decision(topic, choice, reason)`; design_report.md lists them, so a
reader can trace any value in the resolved config back to a requirement or a measurement.
The rules are deliberately simple and explicit; anything learned from our own runs is
cited by the README design decision it comes from.
"""
from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .schema import DATASETS, GPU_SPEED, SUPPORTED, Requirements

GEOMETRIC = ("rotation", "scale", "translation")
# Measured / estimated seconds per epoch on a T4 (fp16 AMP, batch 256, 45k CIFAR images,
# every image forwarded twice: x and its transformed partner). Width 64 is the standard
# ResNet-18. Recalibrate with `--set` once a run's history.jsonl gives the real time.
T4_SEC_PER_EPOCH = {64: 70.0, 32: 25.0}
EVAL_MIN_T4 = {"loop": 3.0, "final": 12.0}     # minutes: quick val check, full test suite
MAX_EPOCHS = 60
FIX_SHARE = 0.25                                # each fix round fine-tunes for 25% of the epochs
NOINT_COST = 1.5                                # epoch time with the non-interference term on (RTX 3050, width 64)


@dataclass
class Decision:
    topic: str
    choice: str
    reason: str


class Design:
    def __init__(self, req: Requirements, cfg: dict, decisions: List[Decision], plan: dict):
        self.req, self.cfg, self.decisions, self.plan = req, cfg, decisions, plan


# --------------------------------------------------------------------------- held-out settings
def _ok_pairwise(rows: np.ndarray) -> bool:
    """Every pair of free bits takes all four joint values somewhere in the held-out set."""
    K = rows.shape[1]
    for i, j in itertools.combinations(range(K), 2):
        if len({(a, b) for a, b in zip(rows[:, i], rows[:, j])}) < 4:
            return False
    return True


def heldout_settings(K_free: int, n: Optional[int] = None, seed: int = 0, tries: int = 20000
                     ) -> Tuple[List[str], str]:
    """Pick held-out settings over K_free switchable bits.

    Constraints (in priority order): Hamming weight in [2, K-2] (neither near-all-ignore nor
    near-all-respond, which are the easy corners), no two held-out settings 1 bit apart (each
    one's nearest training neighbours are all present), every bit is 1 in about half of them,
    and every pair of bits shows all four joint values (so compositional failure can be
    attributed to a pair). Seeded random search; returns the first set meeting all
    constraints, or the best one found with a note.
    """
    total = 2 ** K_free
    if n is None:
        n = total // 8 if K_free >= 4 else 0
    if n <= 0:
        return [], f"{K_free} switchable bit(s): {total} settings is too few to hold any out"
    n = min(n, total // 4)
    cand = [s for s in ("".join(b) for b in itertools.product("01", repeat=K_free))
            if 2 <= s.count("1") <= K_free - 2] or \
           ["".join(b) for b in itertools.product("01", repeat=K_free)]
    rng = np.random.default_rng(seed)
    best, best_score = None, -1
    for _ in range(tries):
        pick = [cand[i] for i in rng.choice(len(cand), size=min(n, len(cand)), replace=False)]
        rows = np.array([[int(ch) for ch in s] for s in pick])
        adj = any(sum(a != b for a, b in zip(p, q)) == 1 for p, q in itertools.combinations(pick, 2))
        counts = rows.sum(0)
        balanced = counts.max() - counts.min() <= 1 and abs(counts.mean() - n / 2) <= 1
        pair = _ok_pairwise(rows) if n >= 4 else True
        score = (not adj) * 4 + balanced * 2 + pair
        if score > best_score:
            best, best_score = sorted(pick), score
        if score == 7:
            return best, "all constraints met"
    return best, f"best of {tries} draws (constraint score {best_score}/7)"


def _check_heldout(lst: Sequence[str], K: int) -> bool:
    if not lst or any(len(s) != K for s in lst):
        return False
    rows = np.array([[int(ch) for ch in s] for s in lst])
    adj = any(sum(a != b for a, b in zip(p, q)) == 1 for p, q in itertools.combinations(lst, 2))
    w = rows.sum(1)
    return not adj and w.min() >= 2 and w.max() <= K - 2 and _ok_pairwise(rows)


# --------------------------------------------------------------------------- compute
def epochs_for(width: int, hours: float, speed: float, n_train: int, rounds: int) -> int:
    """Epochs that fit: budget minus evaluation, shared between the main run and fix rounds."""
    sec = T4_SEC_PER_EPOCH[width] * n_train / 45000 / speed
    eval_sec = (EVAL_MIN_T4["final"] + EVAL_MIN_T4["loop"] * (rounds + 1)) * 60 / speed
    avail = hours * 3600 - eval_sec
    # fix rounds are budgeted at the cost with the non-interference term, which they may turn on
    return max(0, int(avail / (sec * (1 + FIX_SHARE * rounds * NOINT_COST))))


def ood_intervals(name: str, lo: List[float], hi: List[float]) -> List[List[float]]:
    """Out-of-range test intervals: one third of the half-width beyond each end, clipped to
    what the transformation supports."""
    lim_lo, lim_hi = SUPPORTED[name][1]
    a, b = min(lo), max(hi)
    ext = (b - a) / 6
    out = []
    if b < lim_hi:
        out.append([b, min(b + ext, lim_hi)])
    if a > lim_lo:
        out.append([max(a - ext, lim_lo), a])
    return out


# --------------------------------------------------------------------------- the rules
def design(req: Requirements, base_cfg: dict, max_fix_rounds: int = 2, name: str = "design") -> Design:
    cfg = copy.deepcopy(base_cfg)
    D: List[Decision] = []
    names = [t.name for t in req.transforms]
    K = len(names)

    # data
    cfg["data"]["dataset"] = req.dataset
    D.append(Decision("data", f"{req.dataset}, train split for training, {cfg['data']['val_size']} "
                      "train images held back for the verify/fix loop, test split only for the final report",
                      "tuning the loss weights on test pairs would make the reported numbers optimistic"))

    # transformations and ranges
    cfg["transforms"]["names"] = names
    cfg["transforms"]["ranges"] = {t.name: [t.low, t.high] for t in req.transforms}
    default_ood = base_cfg["transforms"].get("ood", {})
    base_ranges = base_cfg["transforms"].get("ranges", {})
    ood = {}
    for t in req.transforms:
        if t.name in default_ood and base_ranges.get(t.name) == [t.low, t.high]:
            ood[t.name] = default_ood[t.name]
        else:
            ood[t.name] = ood_intervals(t.name, t.low, t.high)
    cfg["transforms"]["ood"] = ood
    same_pairs = (names == base_cfg["transforms"]["names"] and cfg["transforms"]["ranges"] == base_ranges
                  and ood == default_ood and req.dataset == base_cfg["data"]["dataset"])
    # the fixed test pairs depend on the transformations, so a new set gets its own file
    cfg["data"]["heldout_path"] = (base_cfg["data"]["heldout_path"] if same_pairs
                                   else f"designs/{name}/heldout_test.pt")
    D.append(Decision("transformations", ", ".join(f"{t.name} [{', '.join(map(str, t.low))}] .. "
                                                   f"[{', '.join(map(str, t.high))}] ({t.control})"
                                                   for t in req.transforms),
                      "taken from the requirements; out-of-range robustness intervals extend each range "
                      "by a third of its half-width"))

    geo = [n for n in names if n in GEOMETRIC]
    if geo:
        cfg["transforms"]["mask_radius"] = 16.0
        D.append(Decision("circular mask", "radius 16 px, reflection padding",
                          f"{', '.join(geo)} move image content past the borders; with zero padding an MLP "
                          "reads the parameter off the corners (|theta| R^2 0.89 in our probe test, <0.05 "
                          "masked; README design decision 1), so sensitivity would not be about content"))
    else:
        cfg["transforms"]["mask_radius"] = None
        D.append(Decision("circular mask", "off", "only photometric transformations: no border shortcut exists"))

    # controls: fixed bits and held-out settings
    fixed = {t.name: (1 if t.control == "respond" else 0) for t in req.transforms if t.control != "switchable"}
    cfg["controls"]["fixed_bits"] = fixed
    free = [i for i, n in enumerate(names) if n not in fixed]
    if fixed:
        D.append(Decision("fixed controls", ", ".join(f"{n}={v}" for n, v in fixed.items()),
                          "these transformations are always ignored (0) / always responded to (1); they stay "
                          "in the transformation set, so the training pairs still teach the behaviour, but "
                          "their bits are never sampled otherwise"))
    if not free:
        raise ValueError("no switchable transformation: train a fixed model (train.method=fixed) instead")
    base_ho = base_cfg["controls"].get("heldout", [])
    if not fixed and names == base_cfg["transforms"]["names"] and _check_heldout(base_ho, K) \
            and req.heldout_combinations in (None, len(base_ho)):
        held, why = list(base_ho), "the base config's list already meets every constraint"
    else:
        sub, why = heldout_settings(len(free), req.heldout_combinations, seed=cfg.get("seed", 0))
        held = []
        for s in sub:
            bits = ["0"] * K
            for n, v in fixed.items():
                bits[names.index(n)] = str(v)
            for i, ch in zip(free, s):
                bits[i] = ch
            held.append("".join(bits))
    cfg["controls"]["heldout"] = held
    D.append(Decision("held-out settings", ", ".join(held) or "none",
                      f"never sampled in training, used to test compositional generalisation ({why}); "
                      "constraints: Hamming weight 2..K-2, no two 1 bit apart, balanced bits, all pairwise "
                      "joint values"))

    # model
    ctype = "hyper" if len(free) > 8 else "mlp"
    cfg["model"]["control_type"] = ctype
    D.append(Decision("control encoder", ctype,
                      "MLP over the bits (interactions between controls can be represented)" if ctype == "mlp" else
                      f"{len(free)} switchable bits: an additive per-bit code keeps the parameter count linear in K"))

    # budget -> width and epochs
    gpu, hours = str(req.budget["gpu"]), float(req.budget["hours"])
    speed = GPU_SPEED[gpu]
    n_train = DATASETS[req.dataset]["n_train"] - cfg["data"]["val_size"]
    e64 = epochs_for(64, hours, speed, n_train, max_fix_rounds)
    e32 = epochs_for(32, hours, speed, n_train, max_fix_rounds)
    if e64 >= 30:
        width, epochs = 64, min(e64, MAX_EPOCHS)
        why = f"{e64} epochs fit at width 64 (>= 30 needed for ResNet-18 on CIFAR to converge)"
    elif e32 >= 15:
        width, epochs = 32, min(e32, MAX_EPOCHS)
        why = f"only {e64} epochs fit at width 64; width 32 (~2.8x faster, ~4x fewer parameters) fits {e32}"
    else:
        width, epochs = 32, max(e32, 1)
        why = (f"budget fits only {e32} epochs even at width 32: expect the accuracy target to be missed; "
               "raise budget.hours or use a faster GPU")
    cfg["model"]["width"] = width
    cfg["train"]["epochs"] = epochs
    cfg["train"]["warmup_epochs"] = min(2, max(0, epochs // 10))
    if gpu == "CPU":
        cfg["train"]["amp"] = False
    D.append(Decision("capacity and schedule", f"width {width}, {epochs} epochs, batch 256, AdamW 1e-3 cosine",
                      f"{gpu} for {hours:g} h ({speed:g}x T4); {why}; "
                      f"{int(FIX_SHARE * 100)}% of the main run reserved per fix round"))

    # loss weights
    t = req.targets
    lam_inv = float(cfg["train"].get("lambda_inv", 5.0))
    lam_resp = float(cfg["train"].get("lambda_resp", 5.0) or 5.0)
    if t["I_ignore"] >= 0.95:
        lam_inv *= 2
    cfg["train"]["lambda_inv"] = lam_inv
    cfg["train"]["lambda_resp"] = lam_resp
    cfg["train"]["lambda_sen"] = 1.0
    D.append(Decision("loss weights", f"lambda_inv {lam_inv:g}, lambda_resp {lam_resp:g}, lambda_sen 1, "
                      f"margin {cfg['train'].get('margin', 0.5):g}",
                      "the respond hinge is required: without it the network meets both terms with one "
                      "c-independent embedding (README design decision 9); weights 5 from the pilot (decision 10)"
                      + ("; invariance target >= 0.95 doubles lambda_inv" if t["I_ignore"] >= 0.95 else "")))

    # where things go
    cfg["train"]["ckpt_dir"] = f"checkpoints/{name}/round0"
    cfg["eval"]["out_dir"] = f"results/{name}"

    rounds_time = epochs * (1 + FIX_SHARE * max_fix_rounds * NOINT_COST) * T4_SEC_PER_EPOCH[width] * n_train / 45000 / speed
    plan = {"gpu": gpu, "hours": hours, "est_train_hours": round(rounds_time / 3600, 2),
            "max_fix_rounds": max_fix_rounds, "fix_epochs": max(2, round(FIX_SHARE * epochs)),
            "targets": dict(t)}
    return Design(req, cfg, D, plan)


# --------------------------------------------------------------------------- verify -> fix
NOINT_START = 10.0


def shortfall(verdict: Dict[str, Tuple[float, float, bool]]) -> Tuple[int, float]:
    """(failed targets, summed relative miss); lower is better. Used to keep the best round."""
    n, miss = 0, 0.0
    for k, (v, tgt, ok) in verdict.items():
        if ok or not math.isfinite(v):
            continue
        n += 1
        if k == "max_interference":
            miss += (v - tgt) / max(tgt, 1e-3)
        else:
            miss += (tgt - v) / max(abs(tgt), 1e-3)
    return n, miss


def best_round(rounds) -> int:
    """Index of the round with the fewest failed targets, ties broken by the smaller relative
    miss and then by the earlier round."""
    return min(range(len(rounds)), key=lambda i: (*shortfall(rounds[i]["verdict"]), i))


def check(metrics: Dict[str, float], targets: Dict[str, float]) -> Dict[str, Tuple[float, float, bool]]:
    """Compare validation metrics with the targets: name -> (value, target, passed)."""
    vals = [abs(v) for v in (metrics.get("M_I"), metrics.get("M_S")) if v is not None and math.isfinite(v)]
    # No pair of scored settings differing in one bit -> interference is not measured; that is
    # not a failure (it used to read as one and trigger pointless fix rounds).
    interf = max(vals) if vals else float("nan")
    rows = {"I_ignore": (metrics["I_ignored"], targets["I_ignore"], metrics["I_ignored"] >= targets["I_ignore"]),
            "S_respond": (metrics["S_responded"], targets["S_respond"], metrics["S_responded"] >= targets["S_respond"]),
            "max_interference": (interf, targets["max_interference"],
                                 not vals or interf <= targets["max_interference"]),
            "min_accuracy": (metrics["acc"], targets["min_accuracy"], metrics["acc"] >= targets["min_accuracy"])}
    return rows


def fix(cfg: dict, verdict: Dict[str, Tuple[float, float, bool]]) -> Tuple[dict, List[Decision]]:
    """One round of adjustments for the failed targets. Each action targets one failure; the
    accuracy rule runs last so that it can soften the invariance/sensitivity pushes."""
    cfg = copy.deepcopy(cfg)
    t = cfg["train"]
    acts: List[Decision] = []
    if not verdict["I_ignore"][2]:
        t["lambda_inv"] = round(t["lambda_inv"] * 2, 4)
        acts.append(Decision("fix", f"lambda_inv -> {t['lambda_inv']:g}", "ignored pairs not invariant enough"))
    if not verdict["S_respond"][2]:
        t["lambda_sen"] = round(t["lambda_sen"] * 2, 4)
        t["lambda_resp"] = round(t["lambda_resp"] * 2, 4)
        acts.append(Decision("fix", f"lambda_sen -> {t['lambda_sen']:g}, lambda_resp -> {t['lambda_resp']:g}",
                             "responded transformations not decodable enough"))
    if not verdict["max_interference"][2]:
        cur = float(t.get("lambda_noint", 0.0) or 0.0)
        t["lambda_noint"] = round(cur * 2, 4) if cur > 0 else NOINT_START
        acts.append(Decision("fix", f"lambda_noint -> {t['lambda_noint']:g}",
                             "flipping one bit moves other transformations' pair distances: penalise that "
                             "change directly (raising the per-bit weights made it worse, README decision 17)"))
    if not verdict["min_accuracy"][2]:
        for k in ("lambda_inv", "lambda_sen", "lambda_resp"):
            t[k] = round(t[k] * 0.7, 4)
        acts.append(Decision("fix", "all pair-loss weights x0.7",
                             "accuracy below target: give the classification term more weight"))
    return cfg, acts
