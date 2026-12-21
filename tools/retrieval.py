"""Steerable retrieval: the same query and gallery, searched under Ignore and under Respond.

Every gallery image (and every query) is a CIFAR-10 test image under one transformation k
with a random in-range parameter. Under Ignore the nearest neighbours should match the
query's content whatever their parameter; under Respond they should also match its parameter.
For each factor we report, over the top-10 neighbours of each query:

  mismatch   mean |theta_neighbour - theta_query| / width of the training range
             (two independent uniform draws give 1/3 for a 1-D factor)
  precision  fraction of neighbours with the query's class

Inference only; about a minute on a laptop GPU.

    python tools/retrieval.py --ckpt checkpoints/steerable_s0/model.pt --out results/analysis
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis import Embedder, onehot  # noqa: E402
from sinv.data import ensure_heldout, load_split, to_float  # noqa: E402
from sinv.train import load_model  # noqa: E402
from sinv.transforms import TransformSet  # noqa: E402

CLASSES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def transformed(tset, raw, k, g):
    th = tset.sample(k, len(raw), g)
    return tset.apply_mask(tset.apply(raw, k, th)), th


def topk(zq, zg, k):
    zq, zg = torch.from_numpy(zq), torch.from_numpy(zg)
    d = torch.cdist(zq, zg)
    return d.topk(k, largest=False).indices.numpy()


def run(emb, tset, raw_g, y_g, raw_q, y_q, k_top=10, seed=0):
    K = tset.K
    out = {}
    examples = {}
    for k, name in enumerate(tset.names):
        g = torch.Generator().manual_seed(seed + k)
        xg, thg = transformed(tset, raw_g, k, g)
        xq, thq = transformed(tset, raw_q, k, g)
        width = (tset.high[name] - tset.low[name]).numpy()
        res = {}
        for tag, c in (("ignore", [0.0] * K), ("respond", onehot(K, k))):
            nn = topk(emb(xq, c), emb(xg, c), k_top)
            mis = (np.abs(thg.numpy()[nn] - thq.numpy()[:, None, :]) / width).mean(-1)
            prec = (y_g.numpy()[nn] == y_q.numpy()[:, None]).mean()
            res[tag] = {"mismatch": float(mis.mean()), "precision": float(prec)}
            examples.setdefault(name, {"q": xq, "thq": thq, "g": xg, "thg": thg})[tag] = nn
        res["chance_mismatch"] = 1.0 / 3.0       # E|u - v| for independent uniforms, per dimension
        out[name] = res
    return out, examples


def plot_bars(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sinv.plots import GRID, TEXT2
    IGN, RESP = "#8C98A6", "#2350C8"
    names = list(res)
    x = np.arange(len(names))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    for ax, key, title in ((axes[0], "mismatch", "parameter mismatch of the top-10 (lower = matches the query)"),
                           (axes[1], "precision", "same class as the query in the top-10")):
        for off, tag, col, lab in ((-w / 2, "ignore", IGN, "Ignore"), (w / 2, "respond", RESP, "Respond")):
            v = [res[n][tag][key] for n in names]
            ax.bar(x + off, v, w - 0.04, color=col, label=lab)
            for xi, vi in zip(x + off, v):
                ax.text(xi, vi + 0.01, f"{vi:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT2)
        if key == "mismatch":
            ax.axhline(1 / 3, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
            ax.text(-0.55, 1 / 3 + 0.006, "random", ha="left", va="bottom", fontsize=7.5,
                    color=TEXT2)
            ax.set_ylim(0, 0.42)
        else:
            ax.set_ylim(0, 1.0)
        ax.set_xticks(x, names)
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.08))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fmt_theta(name, th):
    th = th.numpy() if hasattr(th, "numpy") else th
    if name == "rotation":
        return f"{th[0]:+.0f}°"
    if name == "hue":
        return f"{th[0]:+.2f}"
    if name == "translation":
        return f"{th[0]:+.0f},{th[1]:+.0f}"
    return f"{th[0]:.2f}"


def plot_examples(examples, y_g, y_q, path, factors=("rotation", "scale", "blur"), qi=None, n_show=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sinv.plots import TEXT2
    rows = [(f, tag) for f in factors for tag in ("ignore", "respond")]
    fig, axes = plt.subplots(len(rows), n_show + 1, figsize=(1.25 * (n_show + 1) + 0.6, 1.5 * len(rows)))
    for r, (f, tag) in enumerate(rows):
        ex = examples[f]
        q = qi[f] if qi else 0
        img = lambda t: t.permute(1, 2, 0).clamp(0, 1).numpy()  # noqa: E731
        ax = axes[r, 0]
        ax.imshow(img(ex["q"][q]))
        ax.set_title(f"query  {fmt_theta(f, ex['thq'][q])}", fontsize=7.5)
        ax.set_ylabel(f"{f}\n{'Ignore' if tag == 'ignore' else 'Respond'}", fontsize=8.5,
                      color="#2350C8" if tag == "respond" else TEXT2, rotation=0, ha="right",
                      va="center", labelpad=8)
        for j in range(n_show):
            gi = ex[tag][q, j]
            a = axes[r, j + 1]
            a.imshow(img(ex["g"][gi]))
            a.set_title(f"{fmt_theta(f, ex['thg'][gi])}  {CLASSES[int(y_g[gi])]}", fontsize=7)
        for a in axes[r]:
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_visible(False)
    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default="checkpoints/steerable_s0/model.pt")
    ap.add_argument("--out", default="results/analysis")
    ap.add_argument("--gallery", type=int, default=3000)
    ap.add_argument("--queries", type=int, default=500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device(args.device)
    model, cfg = load_model(args.ckpt, device)
    tset = TransformSet.from_config(cfg)
    ho = ensure_heldout(cfg)
    x_test, y_test = load_split(cfg["data"]["dataset"], train=False, root=cfg["data"].get("root", "data"))
    idx = ho["index"]
    ng, nq = args.gallery, args.queries
    raw_g, y_g = to_float(x_test[idx[:ng]]), y_test[idx[:ng]]
    raw_q, y_q = to_float(x_test[idx[ng:ng + nq]]), y_test[idx[ng:ng + nq]]
    emb = Embedder(model, device)
    res, examples = run(emb, tset, raw_g, y_g, raw_q, y_q)
    with open(os.path.join(args.out, "retrieval.json"), "w") as f:
        json.dump({"gallery": ng, "queries": nq, "top_k": 10, "factors": res}, f, indent=1)
    plot_bars(res, os.path.join(args.out, "retrieval.png"))
    # example query: the first one whose parameter is far from identity in every shown factor
    qi = {}
    for f in ("rotation", "scale", "blur"):
        k = tset.names.index(f)
        th = examples[f]["thq"][:, 0].numpy()
        lo, hi = tset.low[f][0].item(), tset.high[f][0].item()
        far = np.where(np.abs(th - (lo + hi) / 2) > 0.35 * (hi - lo))[0]
        if f == "hue" and len(far):          # a hue shift is invisible on a grey image
            sat = (raw_q.amax(1) - raw_q.amin(1)).mean((1, 2)).numpy()
            far = far[np.argsort(-sat[far])]
        qi[f] = int(far[0]) if len(far) else 0
    plot_examples(examples, y_g, y_q, os.path.join(args.out, "retrieval_examples.png"), qi=qi)
    for n, r in res.items():
        print(f"{n:12s} mismatch ign {r['ignore']['mismatch']:.3f} rsp {r['respond']['mismatch']:.3f} | "
              f"prec ign {r['ignore']['precision']:.3f} rsp {r['respond']['precision']:.3f}")


if __name__ == "__main__":
    main()
