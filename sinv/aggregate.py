"""Combine evaluation folders: seeds -> mean and 95% CI, one comparison table for all methods.

    python -m sinv.aggregate --results results --out results/summary

Every sub-folder of --results with a results.json is a run. Runs named <group>_s<seed> are
pooled into <group> (mean and 95% t-interval over seeds); other runs are single-seed.

Headline numbers per run (all on the held-out test pairs, averaged over the control
settings it was evaluated on):
    I_ign  invariance to the factors c switches off         (high is good)
    S_rsp  sensitivity to the factors c switches on         (high is good)
    S_ign  residual sensitivity to switched-off factors     (low is good)
    I_rsp  invariance to switched-on factors                (low means the pair moves apart)
    acc    linear content probe accuracy
    |M|    largest off-diagonal non-interference entry, I and S
For per-setting models, the comparison at their own setting is reported separately.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List

import numpy as np

from .metrics import mean_ci

KEYS = ("I_ignored", "S_responded", "S_ignored", "I_responded")


def load_runs(root: str) -> Dict[str, dict]:
    runs = {}
    for name in sorted(os.listdir(root)):
        p = os.path.join(root, name, "results.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                runs[name] = json.load(f)
    return runs


def headline(res: dict, settings: List[str] = None) -> Dict[str, float]:
    st = res["settings"]
    keys = settings or list(st)
    out = {}
    for k in KEYS:
        v = [st[s]["fidelity"][k] for s in keys if s in st and np.isfinite(st[s]["fidelity"][k])]
        out[k] = float(np.mean(v)) if v else float("nan")
    out["acc"] = float(np.mean([st[s]["acc"] for s in keys if s in st]))
    ni = res["summary"]["noninterference"]
    out["M_I"] = ni["I"]["max_abs_offdiag"]
    out["M_S"] = ni["S"]["max_abs_offdiag"]
    comp = res["summary"].get("compositional", {})
    for g in ("seen", "heldout"):
        if comp.get(g):
            out[f"{g}_I_ign"] = comp[g]["I_ignored"]
            out[f"{g}_S_rsp"] = comp[g]["S_responded"]
    return out


def group_runs(runs: Dict[str, dict]) -> Dict[str, List[str]]:
    groups: Dict[str, List[str]] = {}
    for name in runs:
        m = re.match(r"(.+)_s(\d+)$", name)
        groups.setdefault(m.group(1) if m else name, []).append(name)
    return groups


def fmt(m, h=None, d=3):
    if m is None or not np.isfinite(m):
        return "-"
    return f"{m:.{d}f}" if not h else f"{m:.{d}f} +- {h:.{d}f}"


def summarize_all(runs: Dict[str, dict]) -> dict:
    groups = group_runs(runs)
    table = {}
    for g, names in groups.items():
        hs = [headline(runs[n]) for n in names]
        table[g] = {"n_seeds": len(names), "runs": names,
                    **{k: mean_ci([h[k] for h in hs]) for k in hs[0]}}
    # per-setting models against the steerable model at the same setting
    own = {}
    ref = groups.get("steerable", [])
    for g, names in groups.items():
        m = re.match(r"fixed_([01]+)$", g)
        if not m:
            continue
        s = m.group(1)
        mine = headline(runs[names[0]], [s])
        theirs = [headline(runs[n], [s]) for n in ref]
        own[s] = {"per_setting_model": {k: mine[k] for k in (*KEYS, "acc")},
                  "steerable": {k: mean_ci([t[k] for t in theirs]) for k in (*KEYS, "acc")} if theirs else None}
    return {"table": table, "own_setting": own}


def markdown(summ: dict) -> str:
    L = ["# Summary (held-out test pairs; mean +- 95% CI over seeds where n > 1)", "",
         "| method | seeds | I_ign (hi) | S_rsp (hi) | S_ign (lo) | I_rsp (lo) | acc | max off-diag M_I | max off-diag M_S |"
         " held-out c: I_ign / S_rsp |", "|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(summ["table"], key=lambda g: (g != "steerable", g))
    for g in order:
        r = summ["table"][g]
        ho = (f"{fmt(*r['heldout_I_ign'])} / {fmt(*r['heldout_S_rsp'])}"
              if "heldout_I_ign" in r else "-")
        L.append(f"| {g} | {r['n_seeds']} | {fmt(*r['I_ignored'])} | {fmt(*r['S_responded'])} | "
                 f"{fmt(*r['S_ignored'])} | {fmt(*r['I_responded'])} | {fmt(*r['acc'])} | "
                 f"{fmt(*r['M_I'])} | {fmt(*r['M_S'])} | {ho} |")
    if summ["own_setting"]:
        L += ["", "## Per-setting models vs the single steerable model, at the model's own setting", "",
              "| c | model | I_ign (hi) | S_rsp (hi) | S_ign (lo) | acc |", "|---|---|---|---|---|---|"]
        for s, r in sorted(summ["own_setting"].items()):
            p = r["per_setting_model"]
            L.append(f"| {s} | per-setting | {fmt(p['I_ignored'])} | {fmt(p['S_responded'])} | "
                     f"{fmt(p['S_ignored'])} | {fmt(p['acc'])} |")
            if r["steerable"]:
                q = r["steerable"]
                L.append(f"| {s} | steerable | {fmt(*q['I_ignored'])} | {fmt(*q['S_responded'])} | "
                         f"{fmt(*q['S_ignored'])} | {fmt(*q['acc'])} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Aggregate evaluation folders into one table")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/summary")
    args = ap.parse_args()
    runs = load_runs(args.results)
    runs = {k: v for k, v in runs.items() if k != os.path.basename(args.out)}
    if not runs:
        raise SystemExit(f"no results.json under {args.results}")
    summ = summarize_all(runs)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summ, f, indent=1)
    md = markdown(summ)
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)


if __name__ == "__main__":
    main()
