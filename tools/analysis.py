"""Extra analyses of a trained steerable model, beyond the verification suite.

1. Two transformations at once. Each test pair differs in factor a AND factor b. With a set
   to Ignore and b to Respond, theta_b should stay decodable and theta_a should not; with both
   set to Respond, both should be decodable. This is the case the one-factor protocol of
   `sinv/evaluate.py` cannot see: selective invariance when nuisances are mixed in.
2. Response curves. One factor is swept across its training range (and past it) on the same
   images; the embedding distance from the untransformed image is plotted for Ignore and for
   Respond, in units of the distance between unrelated images.

Only inference; a few seconds on a laptop GPU, a few minutes on CPU.

    python tools/analysis.py --ckpt checkpoints/steerable_s0/model.pt --out results/analysis
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sinv import metrics as Mx  # noqa: E402
from sinv.data import ensure_heldout, load_split, to_float  # noqa: E402
from sinv.model import normalize_input  # noqa: E402
from sinv.train import load_model  # noqa: E402
from sinv.transforms import IDENTITY, TransformSet  # noqa: E402

SHORT = {"rotation": "rot", "scale": "scale", "translation": "trans", "hue": "hue",
         "brightness": "bright", "blur": "blur"}


def onehot(K, *ks):
    c = [0.0] * K
    for k in ks:
        c[k] = 1.0
    return c


def setting_str(c):
    return "".join(str(int(v)) for v in c)


class Embedder:
    def __init__(self, model, device, batch=256):
        self.model, self.device, self.batch = model, device, batch

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, c) -> np.ndarray:
        out = []
        cc = torch.tensor(c, dtype=torch.float32, device=self.device)
        for i in range(0, len(x), self.batch):
            xb = x[i:i + self.batch].to(self.device).float()
            z = self.model(normalize_input(xb), cc.expand(len(xb), -1))
            out.append(z.float().cpu())
        return torch.cat(out).numpy()


def unrelated_rms(z: np.ndarray, seed: int = 0) -> float:
    perm = np.random.RandomState(seed).permutation(len(z))
    perm = np.where(perm == np.arange(len(z)), (perm + 1) % len(z), perm)
    return float(np.sqrt(((z - z[perm]) ** 2).sum(1).mean()))


# --------------------------------------------------------------------------- 1. two factors
def two_factor(emb: Embedder, tset: TransformSet, raw: torch.Tensor, heldout, seed: int = 0):
    K, names = tset.K, tset.names
    g = torch.Generator().manual_seed(seed)
    n = len(raw)
    x0 = tset.apply_mask(raw)
    thetas = {k: tset.sample(k, n, g) for k in range(K)}
    base_cache = {}

    def base(c):
        s = setting_str(c)
        if s not in base_cache:
            base_cache[s] = emb(x0, c)
        return base_cache[s]

    # reference: one factor only, b responded
    single = np.full(K, np.nan)
    for b in range(K):
        c = onehot(K, b)
        xt = tset.apply_mask(tset.apply(raw, b, thetas[b]))
        single[b] = Mx.sensitivity_score(base(c), emb(xt, c), thetas[b].numpy(), seed=seed)

    keys = ("S_b_a_ignored", "S_a_a_ignored", "S_b_both", "S_a_both", "S_a_alone")
    out = {k: np.full((K, K), np.nan) for k in keys}
    # reference for the leak: only a changes, setting still b = Respond (the usual S_ignored)
    for a in range(K):
        xa = tset.apply_mask(tset.apply(raw, a, thetas[a]))
        for b in range(K):
            if a != b:
                c = onehot(K, b)
                out["S_a_alone"][a, b] = Mx.sensitivity_score(base(c), emb(xa, c), thetas[a].numpy(), seed=seed)
    for a in range(K):
        for b in range(K):
            if a == b:
                continue
            xt = tset.apply_mask(tset.apply(tset.apply(raw, a, thetas[a]), b, thetas[b]))
            for c, tag in ((onehot(K, b), "a_ignored"), (onehot(K, a, b), "both")):
                z0, zt = base(c), emb(xt, c)
                out[f"S_b_{tag}"][a, b] = Mx.sensitivity_score(z0, zt, thetas[b].numpy(), seed=seed)
                out[f"S_a_{tag}"][a, b] = Mx.sensitivity_score(z0, zt, thetas[a].numpy(), seed=seed)
    off = ~np.eye(K, dtype=bool)
    summary = {
        "n_images": n,
        "S_target_single_factor": float(np.mean(single)),
        "S_target_with_ignored_nuisance": float(out["S_b_a_ignored"][off].mean()),
        "S_nuisance_leak_when_ignored": float(out["S_a_a_ignored"][off].mean()),
        "S_nuisance_alone_when_ignored": float(out["S_a_alone"][off].mean()),
        "S_both_responded_mean": float(np.mean([out["S_b_both"][off].mean(), out["S_a_both"][off].mean()])),
        "both_settings_in_heldout": sorted({setting_str(onehot(K, a, b)) for a in range(K)
                                            for b in range(a + 1, K)} & set(heldout)),
    }
    return {"names": names, "single": single, **out, "summary": summary}


# --------------------------------------------------------------------------- 2. response curves
def sweep_values(tset: TransformSet, k: int, steps: int, extend: float):
    name = tset.names[k]
    lo, hi = tset.low[name][0].item(), tset.high[name][0].item()
    span = hi - lo
    v = np.linspace(lo - extend * span, hi + extend * span, steps)
    if name in ("scale", "blur"):            # keep the parameter physical
        v = v[v > (0.05 if name == "scale" else -1e-9)]
    if name == "blur":
        v = np.clip(v, 0.0, None)
    return v, (lo, hi)


def response_curves(emb: Embedder, tset: TransformSet, raw: torch.Tensor, steps: int = 25,
                    extend: float = 0.25):
    K, names = tset.K, tset.names
    x0 = tset.apply_mask(raw)
    out = {}
    for k, name in enumerate(names):
        vals, rng = sweep_values(tset, k, steps, extend)
        curves = {}
        for tag, c in (("ignore", [0.0] * K), ("respond", onehot(K, k))):
            z0 = emb(x0, c)
            rms = unrelated_rms(z0)
            mean, q1, q3 = [], [], []
            for v in vals:
                th = torch.tensor([list(IDENTITY[name])], dtype=torch.float32).repeat(len(raw), 1)
                th[:, 0] = float(v)
                zt = emb(tset.apply_mask(tset.apply(raw, k, th)), c)
                d = np.linalg.norm(z0 - zt, axis=1) / rms
                mean.append(float(d.mean()))
                q1.append(float(np.quantile(d, 0.25)))
                q3.append(float(np.quantile(d, 0.75)))
            curves[tag] = {"mean": mean, "q1": q1, "q3": q3}
        out[name] = {"values": vals.tolist(), "range": rng, **curves}
    return out


# --------------------------------------------------------------------------- figures
def plot_two_factor(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [SHORT.get(n, n) for n in res["names"]]
    K = len(names)
    panels = [("S_b_a_ignored", "target b decodable\n(a = Ignore, b = Respond)"),
              ("S_a_alone", "a decodable, only a changes\n(a = Ignore, b = Respond)"),
              ("S_a_a_ignored", "a decodable, both change\n(a = Ignore, b = Respond)"),
              ("S_a_both", "a decodable\n(a and b = Respond)")]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.7), constrained_layout=True)
    for i, (ax, (key, title)) in enumerate(zip(axes, panels)):
        M = res[key]
        im = ax.imshow(np.where(np.eye(K, dtype=bool), np.nan, M), cmap="Blues", vmin=0, vmax=1)
        for a in range(K):
            for b in range(K):
                if a != b:
                    ax.text(b, a, f"{M[a, b]:.2f}", ha="center", va="center", fontsize=7.5,
                            color="white" if M[a, b] > 0.6 else "#191919")
        ax.set_xticks(range(K), names, rotation=45, ha="right")
        ax.set_yticks(range(K), names if i == 0 else [])
        ax.set_xlabel("b (second transformation)")
        if i == 0:
            ax.set_ylabel("a (first transformation)")
        ax.set_title(title, fontsize=9.5)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.8, label="probe R²")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_curves(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sinv.plots import GRID, TEXT2
    IGN, RESP = "#8C98A6", "#2350C8"
    units = {"rotation": "degrees", "scale": "factor", "translation": "x shift (px)",
             "hue": "hue shift (turns)", "brightness": "factor", "blur": "sigma (px)"}
    names = list(res)
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), constrained_layout=True)
    for ax, name in zip(axes.flat, names):
        r = res[name]
        v = np.asarray(r["values"])
        lo, hi = r["range"]
        ax.axvspan(v.min(), lo, color=GRID, alpha=0.6, lw=0)
        ax.axvspan(hi, v.max(), color=GRID, alpha=0.6, lw=0)
        ax.axhline(1.0, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
        for tag, col, lab in (("ignore", IGN, "Ignore"), ("respond", RESP, "Respond")):
            c = r[tag]
            ax.fill_between(v, c["q1"], c["q3"], color=col, alpha=0.18, lw=0)
            ax.plot(v, c["mean"], color=col, lw=2, label=lab)
        ax.set_title(name, loc="left", fontsize=10)
        ax.set_xlabel(units.get(name, ""), fontsize=8, color=TEXT2)
        ax.set_xlim(v.min(), v.max())
        ax.set_ylim(0, max(1.15, max(r["respond"]["q3"]) * 1.08))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].set_ylabel("distance to the original\n(unrelated pair = 1)")
    axes[1, 0].set_ylabel("distance to the original\n(unrelated pair = 1)")
    axes[0, 0].legend(frameon=False, loc="upper left")
    fig.suptitle("One image, one transformation swept: how far the embedding moves", x=0.02,
                 ha="left", fontsize=11)
    fig.text(0.02, -0.03, "Lines: mean over 256 test images; bands: interquartile range. Grey: "
             "outside the training range. Dashed: distance between two unrelated images.",
             fontsize=8, color=TEXT2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def to_json(o):
    if isinstance(o, np.ndarray):
        return [[None if not np.isfinite(v) else round(float(v), 4) for v in row] if np.ndim(row) else
                (None if not np.isfinite(row) else round(float(row), 4)) for row in o]
    if isinstance(o, dict):
        return {k: to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if isinstance(o, float):
        return round(o, 4)
    return o


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default="checkpoints/steerable_s0/model.pt")
    ap.add_argument("--out", default="results/analysis")
    ap.add_argument("--n", type=int, default=1000, help="images for the two-factor test")
    ap.add_argument("--n-curve", type=int, default=256, help="images for the response curves")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    device = torch.device(args.device)
    model, cfg = load_model(args.ckpt, device)
    tset = TransformSet.from_config(cfg)
    ho = ensure_heldout(cfg)
    x_test, _ = load_split(cfg["data"]["dataset"], train=False, root=cfg["data"].get("root", "data"))
    idx = ho["index"]                      # the same test images as the held-out set
    raw = to_float(x_test[idx[:max(args.n, args.n_curve)]])
    emb = Embedder(model, device)
    heldout = cfg["controls"].get("heldout", [])

    tf = two_factor(emb, tset, raw[:args.n], heldout)
    rc = response_curves(emb, tset, raw[:args.n_curve])
    plot_two_factor(tf, os.path.join(args.out, "two_factor.png"))
    plot_curves(rc, os.path.join(args.out, "response_curves.png"))
    with open(os.path.join(args.out, "analysis.json"), "w") as f:
        json.dump(to_json({"ckpt": os.path.basename(os.path.dirname(args.ckpt)),
                           "two_factor": tf, "response_curves": rc}), f, indent=1)
    s = tf["summary"]
    print(json.dumps(to_json(s), indent=1))
    print(f"done in {time.time() - t0:.0f} s on {device}")


if __name__ == "__main__":
    main()
