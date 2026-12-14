"""Interactive demo: flip Ignore/Respond per transformation and watch the representation change.

    python app.py --ckpt checkpoints/main/model.pt [--results results/main] [--port 7860]

Runs on CPU. Nothing is retrained: every control change is one forward pass with a new c.
Panels:
  * controls: Ignore/Respond per transformation (the bits of c) and one slider per parameter
  * query: a held-out test image, untransformed and with the slider transformations applied
  * distance bars: d_k = ||z(x) - z(T_k(x, theta_k))|| / (rms distance of unrelated images),
    one bar per transformation, under the current c
  * parameter readout: the model's own linear head g_k decoding theta_k from the pair
  * neighbours: top-8 nearest neighbours of the transformed query among --gallery test images,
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
from sinv.transforms import IDENTITY, TransformSet, bits_to_str, str_to_bits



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
        self.rms_mixed = self._mixed_rms() if self.method == "steerable" else None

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
    def _mixed_rms(self, n: int = 512) -> torch.Tensor:
        """Unrelated-pair rms with a different training setting per image, as in a training batch.
        The theta heads were fit on pair features divided by this scale; a single setting's rms
        is smaller and would inflate the decoded parameters."""
        g = torch.Generator().manual_seed(2)
        train_s = [s for s in (format(i, f"0{self.K}b") for i in range(2 ** self.K)) if s not in self.heldout]
        n = min(n, len(self.gx))
        pick = torch.randint(len(train_s), (n,), generator=g)
        cs = torch.tensor([str_to_bits(train_s[int(i)]) for i in pick], dtype=torch.float32, device=self.device)
        z = self.model(normalize_input(to_float(self.gx[:n].to(self.device))), cs).float()
        return ((z - z.roll(1, dims=0)) ** 2).sum(1).mean().sqrt()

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
                f = torch.cat([z0, zt, z0 - zt], 1) / self.rms_mixed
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


# --------------------------------------------------------------------------- look
INK = "#1B2430"          # text
INK2 = "#5B6675"         # secondary text
FOG = "#EEF1F3"          # page
PANEL = "#FFFFFF"
LINE = "#D5DBE1"
STEEL = "#8C98A6"        # Ignore
COBALT = "#2350C8"       # Respond
SIGNAL = "#C2410C"       # held-out marker

PARAM_LABELS = {"rotation": ["degrees"], "scale": ["factor"], "translation": ["dx (px)", "dy (px)"],
                "hue": ["hue shift"], "brightness": ["factor"], "blur": ["sigma (px)"]}
UNITS = {"rotation": "degrees", "scale": "zoom factor", "translation": "dx, dy in pixels",
         "hue": "turn of the hue circle", "brightness": "multiplier", "blur": "Gaussian sigma, pixels"}


# --------------------------------------------------------------------------- figures
def _fig_to_image(fig):
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=150, facecolor=PANEL)
    buf.seek(0)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return Image.open(buf)


def distance_figure(rows: List[Dict]):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    fig.patch.set_facecolor(PANEL)
    names = [r["name"] for r in rows][::-1]
    vals = [r["d"] for r in rows][::-1]
    bits = [r["bit"] for r in rows][::-1]
    xmax = max(0.6, max(vals) * 1.35)
    ax.barh(names, [xmax] * len(vals), color=FOG, height=0.62)
    ax.barh(names, vals, color=[COBALT if b else STEEL for b in bits], height=0.62)
    for y, v in enumerate(vals):
        ax.text(v + xmax * 0.015, y, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
    ax.set_xlim(0, xmax)
    ax.tick_params(axis="y", length=0, labelsize=9, labelcolor=INK)
    ax.tick_params(axis="x", labelsize=7.5, colors=INK2)
    ax.set_xlabel("embedding shift d_k (1 = as far as an unrelated image)", fontsize=8, color=INK2)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return _fig_to_image(fig)


def image_strip(imgs: List[torch.Tensor], captions: List[str], scale: int = 4):
    import matplotlib.pyplot as plt
    n = len(imgs)
    fig, axes = plt.subplots(1, n, figsize=(1.3 * n, 1.65))
    fig.patch.set_facecolor(PANEL)
    axes = np.atleast_1d(axes)
    for ax, im, cap in zip(axes, imgs, captions):
        ax.imshow(im.permute(1, 2, 0).cpu().numpy(), interpolation="nearest")
        ax.set_title(cap, fontsize=7, color=INK, pad=4)
        ax.axis("off")
    return _fig_to_image(fig)


def setting_html(setting: str, names: List[str], heldout: bool) -> str:
    cells = "".join(
        f'<div class="bit {"on" if b == "1" else "off"}"><span class="v">{b}</span>'
        f'<span class="n">{n}</span></div>' for b, n in zip(setting, names))
    tag = ('<p class="tag held">Held out: this combination never appeared in training.</p>' if heldout else
           '<p class="tag">Seen in training (56 of the 64 settings are).</p>')
    return f'<div class="setting"><div class="c">c =</div><div class="bits">{cells}</div></div>{tag}'


CSS = f"""
.gradio-container {{ max-width: 1320px !important; margin: 0 auto !important; }}
#masthead h1 {{ font-size: 2.1rem; font-weight: 650; letter-spacing: -0.02em; margin: 0.4rem 0 0.2rem;
  color: {INK}; font-stretch: 92%; }}
#masthead p {{ color: {INK2}; max-width: 68ch; margin: 0 0 0.6rem; font-size: 0.98rem; line-height: 1.5; }}
.console {{ gap: 6px !important; position: sticky; top: 10px; align-self: flex-start; }}
.strip {{ background: {PANEL}; border: 1px solid {LINE}; border-left: 5px solid {STEEL};
  border-radius: 4px; padding: 8px 12px 6px !important; gap: 2px !important; }}
.strip .head {{ align-items: center !important; justify-content: space-between !important; }}
.strip .params {{ gap: 14px !important; }}
.strip .params label span, .strip .params .head span {{ font-size: 0.8rem; color: {INK2}; }}
.strip input[type=number] {{ width: 64px !important; }}
.strip:has(input[value="Respond"]:checked) {{ border-left-color: {COBALT}; }}
.strip .name {{ min-width: 92px !important; flex-grow: 1 !important; }}
.strip .nm {{ font-weight: 600; color: {INK}; margin: 0; font-size: 0.98rem; }}
.strip .unit {{ font-weight: 400; color: {INK2}; font-size: 0.8rem; margin-left: 8px; }}
.strip .seg {{ min-width: 168px !important; flex-grow: 0 !important; }}
.seg .wrap {{ gap: 0 !important; display: flex !important; }}
.seg label {{ border: 1px solid {LINE} !important; border-radius: 0 !important; padding: 5px 12px !important;
  background: {PANEL} !important; box-shadow: none !important; margin: 0 !important; }}
.seg label:first-child {{ border-radius: 4px 0 0 4px !important; }}
.seg label:last-child {{ border-radius: 0 4px 4px 0 !important; border-left: 0 !important; }}
.seg input {{ display: none !important; }}
.seg label:has(input[value="Ignore"]:checked) {{ background: {STEEL} !important; color: #fff !important;
  border-color: {STEEL} !important; }}
.seg label:has(input[value="Respond"]:checked) {{ background: {COBALT} !important; color: #fff !important;
  border-color: {COBALT} !important; }}
.setting {{ display: flex; align-items: center; gap: 14px; }}
.setting .c {{ font-size: 1.4rem; color: {INK2}; }}
.bits {{ display: flex; gap: 6px; }}
.bit {{ display: flex; flex-direction: column; align-items: center; width: 74px; padding: 4px 0 6px;
  border-radius: 4px; transition: background-color .25s ease; }}
.bit .v {{ font-size: 2rem; font-weight: 650; line-height: 1.1; font-variant-numeric: tabular-nums; }}
.bit .n {{ font-size: 0.74rem; }}
.bit.off {{ background: #E3E7EB; color: {INK2}; }}
.bit.on {{ background: {COBALT}; color: #fff; }}
.tag {{ margin: 8px 0 0; color: {INK2}; font-size: 0.92rem; }}
.tag.held {{ color: {SIGNAL}; font-weight: 600; }}
h3.sec {{ font-size: 1.02rem; font-weight: 650; color: {INK}; margin: 0.7rem 0 0.1rem; }}
p.note {{ color: {INK2}; font-size: 0.88rem; margin: 0 0 0.3rem; max-width: 70ch; }}
footer {{ display: none !important; }}
.table-wrap, table, td, th, .cell-wrap span {{ font-family: inherit !important; font-variant-numeric: tabular-nums; }}
th {{ font-weight: 600 !important; color: {INK2} !important; }}
@media (prefers-reduced-motion: reduce) {{ .bit {{ transition: none; }} }}
"""


def make_theme():
    import gradio as gr
    font = [gr.themes.GoogleFont("Instrument Sans"), "Segoe UI", "system-ui", "sans-serif"]
    return gr.themes.Base(font=font, font_mono=font, radius_size=gr.themes.sizes.radius_sm).set(
        body_background_fill=FOG, body_text_color=INK, block_background_fill=PANEL,
        block_border_color=LINE, block_border_width="1px", block_shadow="none",
        block_label_text_color=INK2, block_label_background_fill=PANEL, block_title_text_color=INK2,
        slider_color=INK, color_accent=COBALT, input_background_fill=PANEL,
        table_border_color=LINE, table_even_background_fill=PANEL, table_odd_background_fill="#F6F8F9")


# --------------------------------------------------------------------------- UI
def build_ui(ex: Explorer):
    import gradio as gr

    ranges = {n: (ex.tset.low[n].tolist(), ex.tset.high[n].tolist()) for n in ex.names}
    heatmap = None
    if ex.results is not None:
        p = os.path.join(os.path.dirname(os.path.abspath(ex.results.get("_path", ""))), "noninterference.png")
        heatmap = p if os.path.exists(p) else None

    with gr.Blocks(title="Steerable invariance") as demo:
        gr.HTML('<div id="masthead"><h1>Steerable invariance</h1><p>One network, one switch per image '
                'transformation. Set a switch to Ignore and that change should not move the embedding; '
                'set it to Respond and the change should be readable from it. The weights never change: '
                'each switch only changes the FiLM modulation inside the network.</p></div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes=["console"]):
                ctrls, sliders = [], []
                for n in ex.names:
                    lo, hi = ranges[n]
                    idt = IDENTITY[n]
                    with gr.Column(elem_classes=["strip"]):
                        with gr.Row(elem_classes=["head"]):
                            gr.HTML(f'<p class="nm">{n}<span class="unit">{UNITS.get(n, "")}</span></p>',
                                    elem_classes=["name"])
                            ctrls.append(gr.Radio(["Ignore", "Respond"], value="Ignore", show_label=False,
                                                  container=False, elem_classes=["seg"]))
                        with gr.Row(elem_classes=["params"]):
                            for d in range(len(idt)):
                                a, b = round(lo[d], 3), round(hi[d], 3)
                                sliders.append(gr.Slider(a, b, value=idt[d], step=round((b - a) / 100, 4),
                                                         label=PARAM_LABELS.get(n, [n, n])[d], buttons=[],
                                                         container=False, min_width=120))
                idx = gr.Slider(0, len(ex.qx) - 1, value=0, step=1, label="query image (test set)", buttons=[])
                gr.HTML('<p class="note">Sliders transform the query image only. Set them back to the '
                        'middle value for no change.</p>')
            with gr.Column(scale=7):
                banner = gr.HTML()
                with gr.Row(equal_height=False):
                    with gr.Column(scale=2, min_width=220):
                        gr.HTML('<h3 class="sec">Query</h3><p class="note">Before and after the sliders.</p>')
                        strip = gr.Image(type="pil", show_label=False, buttons=[], container=False)
                    with gr.Column(scale=3):
                        gr.HTML('<h3 class="sec">Embedding shift per transformation</h3><p class="note">Each '
                                'slider applied alone. Grey bars should stay short, blue ones may grow.</p>')
                        bars = gr.Image(type="pil", show_label=False, buttons=[], container=False)
                gr.HTML('<h3 class="sec">What the model reads back</h3><p class="note">The parameter decoded '
                        'from the embedding pair by the model\'s own heads.</p>')
                readout = gr.Dataframe(headers=["transformation", "switch", "set by slider", "read back"],
                                       show_label=False, interactive=False, buttons=[],
                                       column_widths=["28%", "22%", "25%", "25%"], wrap=True)
                gr.HTML(f'<h3 class="sec">Nearest neighbours</h3><p class="note">Closest of {len(ex.gx)} test '
                        'images, each shown with the transformation it carries.</p>')
                neigh = gr.Image(type="pil", show_label=False, buttons=[], container=False)
                gr.HTML('<h3 class="sec">Measured on held-out test pairs</h3><p class="note">Values for '
                        'this setting from the evaluation run. I_k near 1: the embedding ignores k. '
                        'S_k near 1: k can be read back.</p>')
                table = gr.Dataframe(headers=["transformation", "switch", "I_k", "S_k"], show_label=False,
                                     interactive=False, buttons=[],
                                     column_widths=["34%", "26%", "20%", "20%"], wrap=True)
                if heatmap:
                    gr.HTML('<p class="note">Flipping one switch (rows) and the change it causes in every '
                            'factor (columns). Off-diagonal cells are interference.</p>')
                    gr.Image(heatmap, show_label=False, buttons=[], container=False)

        def update(*vals):
            c = [1.0 if v == "Respond" else 0.0 for v in vals[:ex.K]]
            svals = list(vals[ex.K:-1])
            thetas, j = {}, 0
            for n in ex.names:
                d = len(IDENTITY[n])
                thetas[n] = [float(v) for v in svals[j:j + d]]
                j += d
            q = ex.query(int(vals[-1]), c, thetas)
            s = image_strip([q["x"], q["xq"]], [f"original ({q['label']})", "transformed"])
            nb = image_strip([ex.gx[n["i"]] for n in q["neighbours"]],
                             [f"{n['label']}\n{n['k']} {n['theta']}" for n in q["neighbours"]])
            ro = [[r["name"], "Respond" if r["bit"] else "Ignore", str([round(v, 2) for v in r["theta"]]),
                   "-" if r["theta_hat"] is None else str([round(v, 2) for v in r["theta_hat"]])] for r in q["rows"]]
            return (setting_html(q["setting"], ex.names, q["heldout"]), s, distance_figure(q["rows"]), ro, nb,
                    ex.setting_table(q["setting"]))

        inputs = ctrls + sliders + [idx]
        outputs = [banner, strip, bars, readout, neigh, table]
        for comp in ctrls:
            comp.change(update, inputs, outputs, show_progress="hidden")
        for comp in sliders + [idx]:
            comp.release(update, inputs, outputs, show_progress="hidden")
        demo.load(update, inputs, outputs, show_progress="hidden")
    return demo


def main():
    ap = argparse.ArgumentParser(description="Interactive steerable-invariance demo (CPU)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--results", default=None, help="results folder of `sinv.evaluate` for the I/S table")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gallery", type=int, default=1000, help="test images searched for neighbours")
    args = ap.parse_args()
    ex = Explorer(args.ckpt, args.results, n_gallery=args.gallery, device=args.device)
    if ex.results is not None:
        ex.results["_path"] = os.path.join(args.results, "results.json") if os.path.isdir(args.results) else args.results
    build_ui(ex).launch(server_port=args.port, share=args.share, theme=make_theme(), css=CSS)


if __name__ == "__main__":
    main()
