"""Interactive demo: flip Ignore/Respond per transformation and watch the representation change.

    python app.py --ckpt checkpoints/main/model.pt [--results results/main] [--port 7860]

Runs on CPU. Nothing is retrained: every control change is one forward pass with a new c.
Panels:
  * controls: Ignore/Respond per transformation (the bits of c) and one slider per parameter
  * query: a held-out test image, untransformed and with the slider transformations applied
  * distance bars: d_k = ||z(x) - z(T_k(x, theta_k))|| / (rms distance of unrelated images),
    one bar per transformation, under the current c
  * parameter readout: the model's own linear head g_k decoding theta_k from the pair
  * neighbours: top-8 nearest neighbours of the transformed query among 2000 test images,
    each shown with a random single transformation, under the current c
  * verification: the I/S table of the current setting and the non-interference heatmap, read
    from the evaluation results (if --results is given); a banner marks held-out settings
"""
from __future__ import annotations

import argparse
import io
import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from sinv.data import ensure_heldout, to_float
from sinv.model import normalize_input
from sinv.train import load_model
from sinv.transforms import IDENTITY, TransformSet, bits_to_str



class Explorer:
    """Model + gallery + per-setting caches. Independent of the UI so it can be tested."""

    def __init__(self, ckpt: str, results: Optional[str] = None, n_gallery: int = 2000,
                 device: str = "cpu", seed: int = 0):
        self.device = torch.device(device)
        self.model, self.cfg = load_model(ckpt, self.device)
        self.model.eval()
        self.method = self.cfg["train"].get("method", "steerable")
        self.tset = TransformSet.from_config(self.cfg)
        self.names = self.tset.names
        self.K = self.tset.K
        self.heldout = set(self.cfg["controls"].get("heldout", []))
        ho = ensure_heldout(self.cfg)
        n_pairs = ho["meta"]["n_pairs"]
        n_gallery = min(n_gallery, n_pairs)
        g = torch.Generator().manual_seed(seed)
        ks = torch.randint(self.K, (n_gallery,), generator=g)
        xs, th = [], []
        for i in range(n_gallery):            # gallery item i: base i under one random transformation
            p = ho["pairs"][self.names[int(ks[i])]]
            xs.append(p["xt"][i])
            th.append(p["theta"][i])
        self.gx = torch.stack(xs)
        self.gk, self.gtheta = ks, th
        self.gy = ho["y"][:n_gallery]
        # queries come from bases that are not in the gallery
        self.qx = ho["x"][n_pairs:] if ho["x"].shape[0] > n_pairs else ho["x"][n_gallery:]
        self.qy = ho["y"][n_pairs:] if ho["x"].shape[0] > n_pairs else ho["y"][n_gallery:]
        self.classes = CLASSES.get(self.cfg["data"]["dataset"], [str(i) for i in range(10)])
        self._cache: Dict[str, Dict[str, torch.Tensor]] = {}
        self.results = self._load_results(results)

    # ---- model ---------------------------------------------------------------------
    @torch.no_grad()        # grad mode is per thread; the UI calls from worker threads
    def embed(self, x_u8: torch.Tensor, c: Sequence[float], bs: int = 500) -> torch.Tensor:
        out = []
        cc = torch.tensor(list(c), dtype=torch.float32, device=self.device)
        for i in range(0, x_u8.shape[0], bs):
            xb = normalize_input(to_float(x_u8[i:i + bs].to(self.device)))
            if self.method == "steerable":
                z = self.model(xb, cc.expand(xb.shape[0], -1))
            elif self.method == "subspace":
                z = self.model.embed(xb, cc)
            else:
                z = self.model(xb)
            out.append(z.float())
        return torch.cat(out)

    @torch.no_grad()
    def gallery(self, c: Sequence[float]) -> Dict[str, torch.Tensor]:
        key = bits_to_str(c)
        if key not in self._cache:
            z = self.embed(self.gx, c)
            g = torch.Generator().manual_seed(1)
            a = torch.randint(len(z), (2000,), generator=g)
            b = (a + 1 + torch.randint(len(z) - 1, (2000,), generator=g)) % len(z)
            rms = ((z[a] - z[b]).pow(2).sum(1).mean()).sqrt()
            self._cache[key] = {"z": z, "rms": rms}
            if len(self._cache) > 16:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]

    @torch.no_grad()
    def transform(self, x_u8: torch.Tensor, thetas: Dict[str, List[float]], only: Optional[int] = None):
        """Apply the slider transformations (all, or only transformation `only`) to one image."""
        x = to_float(x_u8[None].to(self.device))
        for k, n in enumerate(self.names):
            if only is not None and k != only:
                continue
            th = torch.tensor(thetas[n], dtype=torch.float32, device=self.device)[None]
            if torch.allclose(th, torch.tensor(IDENTITY[n], device=self.device)[None]):
                continue
            x = self.tset.apply(x, k, th)
        x = self.tset.apply_mask(x)
        return (x.clamp(0, 1) * 255).round().to(torch.uint8)[0]

    @torch.no_grad()
    def query(self, idx: int, c: Sequence[float], thetas: Dict[str, List[float]]) -> Dict:
        x = self.qx[idx]
        gal = self.gallery(c)
        z0 = self.embed(x[None], c)
        rows = []
        for k, n in enumerate(self.names):
            xt = self.transform(x, thetas, only=k)
            zt = self.embed(xt[None], c)
            d = float((z0 - zt).norm() / gal["rms"])
            row = {"name": n, "bit": int(c[k]), "d": d, "theta": thetas[n], "theta_hat": None}
            if self.method == "steerable" and hasattr(self.model, "heads"):
                f = torch.cat([z0, zt, z0 - zt], 1) / gal["rms"]
                pred = self.model.predict_theta_f(f, torch.tensor([k], device=self.device))[:, :self.tset.dim(k)]
                row["theta_hat"] = self.tset.denormalize(k, pred.float())[0].tolist()
            rows.append(row)
        xq = self.transform(x, thetas)
        zq = self.embed(xq[None], c)
        dist = (gal["z"] - zq).norm(dim=1) / gal["rms"]
        nn_idx = dist.argsort()[:8].tolist()
        neigh = [{"i": i, "label": self.classes[int(self.gy[i])], "k": self.names[int(self.gk[i])],
                  "theta": [round(float(v), 2) for v in self.gtheta[i]], "d": float(dist[i])} for i in nn_idx]
        return {"x": x, "xq": xq, "rows": rows, "neighbours": neigh, "label": self.classes[int(self.qy[idx])],
                "setting": bits_to_str(c), "heldout": bits_to_str(c) in self.heldout}

    # ---- stored verification results --------------------------------------------------
    def _load_results(self, path: Optional[str]):
        if not path:
            return None
        p = os.path.join(path, "results.json") if os.path.isdir(path) else path
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    def setting_table(self, setting: str) -> List[List]:
        if not self.results or setting not in self.results.get("settings", {}):
            return []
        r = self.results["settings"][setting]
        return [[n, "Respond" if setting[k] == "1" else "Ignore", round(r["I"][k], 3), round(r["S"][k], 3)]
                for k, n in enumerate(self.names)]


CLASSES = {"cifar10": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
           "fmnist": ["t-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "boot"]}


# --------------------------------------------------------------------------- figures
def _fig_to_image(fig):
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=120)
    buf.seek(0)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return Image.open(buf)


def distance_figure(rows: List[Dict]):
    import matplotlib.pyplot as plt

    from sinv.plots import SERIES, TEXT2
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    names = [r["name"] for r in rows]
    vals = [r["d"] for r in rows]
    cols = [SERIES[1] if r["bit"] else SERIES[0] for r in rows]
    ax.barh(names[::-1], vals[::-1], color=cols[::-1], height=0.6)
    for y, (v, r) in enumerate(zip(vals[::-1], rows[::-1])):
        ax.text(v + 0.01, y, f"{v:.2f}  ({'respond' if r['bit'] else 'ignore'})", va="center", fontsize=8,
                color=TEXT2)
    ax.set_xlim(0, max(0.6, max(vals) * 1.45))
    ax.set_xlabel("d_k = ||z(x) - z(T_k x)|| / rms unrelated distance")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Each transformation alone, under the current controls", fontsize=9)
    return _fig_to_image(fig)


def image_strip(imgs: List[torch.Tensor], captions: List[str], scale: int = 4):
    import matplotlib.pyplot as plt
    n = len(imgs)
    fig, axes = plt.subplots(1, n, figsize=(1.25 * n, 1.55))
    axes = np.atleast_1d(axes)
    for ax, im, cap in zip(axes, imgs, captions):
        ax.imshow(im.permute(1, 2, 0).cpu().numpy(), interpolation="nearest")
        ax.set_title(cap, fontsize=6.5)
        ax.axis("off")
    return _fig_to_image(fig)


# --------------------------------------------------------------------------- UI
def build_ui(ex: Explorer):
    import gradio as gr

    ranges = {n: (ex.tset.low[n].tolist(), ex.tset.high[n].tolist()) for n in ex.names}
    heatmap = None
    if ex.results is not None:
        p = os.path.join(os.path.dirname(os.path.abspath(ex.results.get("_path", ""))), "noninterference.png")
        heatmap = p if os.path.exists(p) else None

    with gr.Blocks(title="Steerable invariance") as demo:
        gr.Markdown("## Steerable invariance: one network, a switch per transformation\n"
                    "Flip a control and the embedding changes immediately (no retraining). "
                    "Bars show how far each transformation alone moves the embedding.")
        with gr.Row():
            with gr.Column(scale=1):
                ctrls, sliders = [], []
                for n in ex.names:
                    ctrls.append(gr.Radio(["Ignore", "Respond"], value="Ignore", label=n))
                gr.Markdown("**Transformation applied to the query**")
                for n in ex.names:
                    lo, hi = ranges[n]
                    idt = IDENTITY[n]
                    for d in range(len(idt)):
                        lab = n if len(idt) == 1 else f"{n} {'xy'[d]}"
                        sliders.append(gr.Slider(lo[d], hi[d], value=idt[d], step=(hi[d] - lo[d]) / 100, label=lab))
                idx = gr.Slider(0, len(ex.qx) - 1, value=0, step=1, label="query image (held-out test images)")
            with gr.Column(scale=2):
                banner = gr.Markdown()
                strip = gr.Image(label="query: original | all slider transformations", type="pil")
                bars = gr.Image(label="distance per transformation", type="pil")
                readout = gr.Dataframe(headers=["transformation", "control", "theta (slider)", "theta decoded by g_k"],
                                       label="parameter readout")
                neigh = gr.Image(label="top-8 neighbours of the transformed query (gallery of 2000)", type="pil")
                table = gr.Dataframe(headers=["transformation", "control", "I_k", "S_k"],
                                     label="verification for this setting (held-out test pairs)")
                if heatmap:
                    gr.Image(heatmap, label="non-interference: change of I_k / S_k when bit j flips")

        def update(*vals):
            c = [1.0 if v == "Respond" else 0.0 for v in vals[:ex.K]]
            svals = list(vals[ex.K:-1])
            thetas, j = {}, 0
            for n in ex.names:
                d = len(IDENTITY[n])
                thetas[n] = [float(v) for v in svals[j:j + d]]
                j += d
            q = ex.query(int(vals[-1]), c, thetas)
            msg = f"**Setting c = {q['setting']}**" + (
                "  -  HELD-OUT: this combination was never seen in training" if q["heldout"] else
                "  -  seen in training")
            s = image_strip([q["x"], q["xq"]], [f"original ({q['label']})", "transformed"])
            nb = image_strip([ex.gx[n["i"]] for n in q["neighbours"]],
                             [f"{n['label']}\n{n['k']} {n['theta']}" for n in q["neighbours"]])
            ro = [[r["name"], "Respond" if r["bit"] else "Ignore", str([round(v, 2) for v in r["theta"]]),
                   "-" if r["theta_hat"] is None else str([round(v, 2) for v in r["theta_hat"]])] for r in q["rows"]]
            return msg, s, distance_figure(q["rows"]), ro, nb, ex.setting_table(q["setting"])

        inputs = ctrls + sliders + [idx]
        outputs = [banner, strip, bars, readout, neigh, table]
        for comp in inputs:
            comp.change(update, inputs, outputs)
        demo.load(update, inputs, outputs)
    return demo


def main():
    ap = argparse.ArgumentParser(description="Interactive steerable-invariance demo (CPU)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--results", default=None, help="results folder of `sinv.evaluate` for the I/S table")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    ex = Explorer(args.ckpt, args.results, device=args.device)
    if ex.results is not None:
        ex.results["_path"] = os.path.join(args.results, "results.json") if os.path.isdir(args.results) else args.results
    build_ui(ex).launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
