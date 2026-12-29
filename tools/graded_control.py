"""Is a control bit a switch or a dial?

The model was trained with control vectors in {0, 1}^K only. The control encoder takes real
numbers, so nothing stops us from asking for c_k = 0.5. This script sweeps one control value
through [0, 1] (and a little past both ends) while the other bits stay fixed, and measures at
every step, on the same image pairs:

  I_k   invariance to factor k            (as in sinv/metrics.py)
  S_k   R^2 of a fresh ridge probe        (as in sinv/metrics.py)
  acc   linear-probe class accuracy of the untransformed images

The sweep runs twice, with the other five bits at Ignore and at Respond. A third test checks
that c_k = 0.5 leaves the invariance to the other factors where the two trained ends put it.

Inference only. The factors are independent; --workers runs several at once on a CPU.

    python tools/graded_control.py --ckpt checkpoints/steerable_s0/model.pt --out results/analysis
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis import Embedder, to_json  # noqa: E402
from sinv import metrics as Mx  # noqa: E402
from sinv.data import ensure_heldout, load_split, to_float  # noqa: E402
from sinv.train import load_model  # noqa: E402
from sinv.transforms import TransformSet  # noqa: E402

FINE = (-0.5, 0.0, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5)
COARSE = (0.0, 0.25, 0.5, 0.75, 1.0)
NAMES = TransformSet().names


def control(K, k, value, background):
    c = [float(background)] * K
    c[k] = float(value)
    return c


def pair_distance(z, zt, seed=0):
    """||z - z'|| per pair, in units of the mean distance between unrelated images."""
    perm = np.random.RandomState(seed).permutation(len(z))
    perm = np.where(perm == np.arange(len(z)), (perm + 1) % len(z), perm)
    return np.linalg.norm(z - zt, axis=1) / np.linalg.norm(z - z[perm], axis=1).mean()


def halfway(values, curve):
    """Control value in [0, 1] at which `curve` first crosses the middle of its two ends."""
    v, y = np.asarray(values, float), np.asarray(curve, float)
    keep = (v >= 0) & (v <= 1)
    v, y = v[keep], y[keep]
    if abs(y[-1] - y[0]) < 1e-9:
        return float("nan")
    p = (y - y[0]) / (y[-1] - y[0])
    i = int(np.argmax(p >= 0.5))
    return float(v[i - 1] + (0.5 - p[i - 1]) / (p[i] - p[i - 1]) * (v[i] - v[i - 1]))


def sweep(emb, tset, raw, labels, k, values, background, thetas, seed=0):
    """Turn control k through `values`: I, S, acc at every step, and per-pair behaviour."""
    x0 = tset.apply_mask(raw)
    xt = tset.apply_mask(tset.apply(raw, k, thetas[k]))
    dist, S, acc = [], [], []
    for v in values:
        c = control(tset.K, k, v, background)
        z0, zt = emb(x0, c), emb(xt, c)
        dist.append(pair_distance(z0, zt, seed))
        S.append(Mx.sensitivity_score(z0, zt, thetas[k].numpy(), seed=seed))
        acc.append(Mx.linear_probe_accuracy(z0, labels, seed=seed))
    dist = np.stack(dist)
    v = np.asarray(values)
    lo, mid, hi = (dist[int(np.where(v == t)[0][0])] for t in (0.0, 0.5, 1.0))
    inside = dist[(v >= 0) & (v <= 1)].mean(1)
    return {
        "I": (1.0 - dist.mean(1)).tolist(), "S": S, "acc": acc,
        "I_monotone": bool((np.diff(inside) > 0).all()),
        "halfway_I": halfway(values, 1.0 - dist.mean(1)),
        # share of single pairs whose distance at 0.5 lies between its two trained ends
        "pairs_between": float(((mid > np.minimum(lo, hi)) & (mid < np.maximum(lo, hi))).mean()),
    }


def all_invariances(emb, tset, raw, c, thetas, seed=0):
    """I_j of every factor j under one control vector c."""
    z0 = emb(tset.apply_mask(raw), c)
    return np.array([1.0 - pair_distance(z0, emb(tset.apply_mask(tset.apply(raw, j, thetas[j])), c),
                                         seed).mean() for j in range(tset.K)])


def cross_summary(I0, half, full):
    """I_j (columns) while control k (rows) is at 0.5 or 1; off-diagonal = the other factors."""
    I0, half, full = map(np.asarray, (I0, half, full))
    off = ~np.eye(len(I0), dtype=bool)
    outside = np.maximum(np.minimum(I0, full) - half, half - np.maximum(I0, full)).clip(min=0)
    return {"I_all_ignore": I0, "I_half": half, "I_full": full,
            "max_change_half": float(np.abs(half - I0)[off].max()),
            "max_change_full": float(np.abs(full - I0)[off].max()),
            "max_outside_ends": float(outside[off].max())}


def load(ckpt, n, device, threads):
    torch.set_num_threads(threads)
    device = torch.device(device)
    model, cfg = load_model(ckpt, device)
    tset = TransformSet.from_config(cfg)
    idx = ensure_heldout(cfg)["index"][:n]
    x_test, y_test = load_split(cfg["data"]["dataset"], train=False, root=cfg["data"].get("root", "data"))
    g = torch.Generator().manual_seed(0)
    thetas = {k: tset.sample(k, len(idx), g) for k in range(tset.K)}
    return Embedder(model, device), tset, to_float(x_test[idx]), np.asarray(y_test[idx]), thetas


def factor_job(k, *load_args, loaded=None):
    """Everything that turns control k; the factors are independent, so they can run in parallel."""
    emb, tset, raw, y, thetas = loaded or load(*load_args)
    return (sweep(emb, tset, raw, y, k, FINE, 0, thetas),
            sweep(emb, tset, raw, y, k, COARSE, 1, thetas),
            all_invariances(emb, tset, raw, control(tset.K, k, 0.5, 0), thetas),
            all_invariances(emb, tset, raw, control(tset.K, k, 1.0, 0), thetas))


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sinv.plots import GRID, TEXT2
    IGN, RESP = "#8C98A6", "#2350C8"
    fine, coarse = res["others_ignore"], res["others_respond"]
    vf, vc = np.asarray(res["values_fine"]), np.asarray(res["values_coarse"])
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.8), sharex=True, sharey="row",
                             constrained_layout=True)
    for i, name in enumerate(fine):
        for row, key in enumerate(("I", "S")):
            ax = axes[row, i]
            ax.axvspan(vf.min(), 0, color=GRID, alpha=0.6, lw=0)
            ax.axvspan(1, vf.max(), color=GRID, alpha=0.6, lw=0)
            ax.plot(vf, fine[name][key], color=RESP, lw=2, label="others Ignore")
            ax.plot(vc, coarse[name][key], color=IGN, lw=2, ls=(0, (4, 2)), label="others Respond")
            ends = np.isin(vf, (0.0, 1.0))
            ax.plot(vf[ends], np.asarray(fine[name][key])[ends], "o", color=RESP, ms=5)
            ax.set_xlim(vf.min(), vf.max())
            ax.set_xticks([0, 0.5, 1])
            ax.yaxis.grid(True, color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[0, i].set_title(name, loc="left", fontsize=10)
        axes[1, i].set_xlabel("control value", fontsize=8, color=TEXT2)
    axes[0, 0].set_ylabel("invariance I")
    axes[1, 0].set_ylabel("sensitivity S (probe R²)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, loc="upper right", ncol=2, fontsize=8.5)
    fig.suptitle("Turning one control from Ignore (0) to Respond (1)", x=0.02, ha="left", fontsize=11)
    fig.text(0.02, -0.04, "Dots: the two values used in training. Everything between them, and the "
             "grey areas beyond, was never seen by the network.", fontsize=8, color=TEXT2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default="checkpoints/steerable_s0/model.pt")
    ap.add_argument("--out", default="results/analysis")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads per worker")
    ap.add_argument("--workers", type=int, default=1, help="factors processed in parallel")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    load_args = (args.ckpt, args.n, args.device, args.threads)
    if args.workers > 1:            # each worker holds its own model and data, about 2 GB of memory
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(factor_job, k, *load_args) for k in range(len(NAMES))]
            rows = [j.result() for j in jobs]
    else:
        shared = load(*load_args)
        rows = [factor_job(k, *load_args, loaded=shared) for k in range(len(NAMES))]
    names = NAMES
    fine, coarse, half, full = zip(*rows)

    I0 = [r["I"][FINE.index(0.0)] for r in fine]
    res = {"ckpt": os.path.basename(os.path.dirname(args.ckpt)), "n_images": args.n,
           "values_fine": list(FINE), "values_coarse": list(COARSE),
           "others_ignore": dict(zip(names, fine)), "others_respond": dict(zip(names, coarse)),
           "cross_factor": cross_summary(I0, half, full)}
    with open(os.path.join(args.out, "graded_control.json"), "w") as f:
        json.dump(to_json(res), f, indent=1)
    plot(res, os.path.join(args.out, "graded_control.png"))
    for tag in ("others_ignore", "others_respond"):
        print(tag)
        for n, r in res[tag].items():
            print(f"  {n:12s} I {np.round(r['I'], 2)} S {np.round(r['S'], 2)} acc {np.round(r['acc'], 2)} "
                  f"half {r['halfway_I']:.2f} between {r['pairs_between']:.2f} mono {r['I_monotone']}")
    print({k: v for k, v in res["cross_factor"].items() if k.startswith("max")})
    print(f"done in {time.time() - t0:.0f} s on {args.device}")


if __name__ == "__main__":
    main()
