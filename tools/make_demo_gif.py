"""Render the demo script (docs/demo_script.md) as an animated GIF without a browser.

Each scene sets the six controls and the slider values, calls the same Explorer.query that
the Gradio app uses, and composes the app's own panels (banner, query strip, distance bars,
parameter readout, neighbours) into one frame.

    python tools/make_demo_gif.py --ckpt checkpoints/steerable_s0/model.pt \
        --results results/steerable_s0 --out docs/demo.gif
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from app import Explorer, distance_figure, image_strip  # noqa: E402
from sinv.transforms import IDENTITY  # noqa: E402

NAMES = ["rotation", "scale", "translation", "hue", "brightness", "blur"]

# (caption, control bits, slider overrides)
SCENES = [
    ("All controls Ignore. Rotate the query by 30 deg: the embedding barely moves.",
     "000000", {"rotation": [30.0]}),
    ("Flip rotation to Respond, same weights: the embedding moves and g_k decodes the angle.",
     "100000", {"rotation": [30.0]}),
    ("Hue shift 0.3 under Ignore: invariant.",
     "000000", {"hue": [0.3]}),
    ("Hue to Respond: hue now moves z; the other five distances stay where they were.",
     "000100", {"hue": [0.3]}),
    ("c = 001100 (translation + hue respond) was never seen in training; shift (3, -2) px, hue 0.3.",
     "001100", {"translation": [3.0, -2.0], "hue": [0.3]}),
]


def font(size):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def fit_width(im, w):
    return im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)


def readout_panel(rows, w):
    f = font(15)
    lh = 22
    im = Image.new("RGB", (w, lh * (len(rows) + 1) + 10), "white")
    d = ImageDraw.Draw(im)
    cols = [10, 140, 260, 420]
    for x, h in zip(cols, ["transformation", "control", "theta applied", "theta decoded"]):
        d.text((x, 4), h, fill=(90, 90, 90), font=f)
    for i, r in enumerate(rows, 1):
        vals = [r["name"], "Respond" if r["bit"] else "Ignore", str([round(v, 2) for v in r["theta"]]),
                "-" if r["theta_hat"] is None else str([round(v, 2) for v in r["theta_hat"]])]
        for x, v in zip(cols, vals):
            d.text((x, 4 + lh * i), v, fill=(20, 20, 20), font=f)
    return im


def frame(ex, idx, caption, bits, over, W=900):
    c = [float(b) for b in bits]
    thetas = {n: list(IDENTITY[n]) for n in NAMES}
    thetas.update(over)
    q = ex.query(idx, c, thetas)
    head = Image.new("RGB", (W, 74), "white")
    d = ImageDraw.Draw(head)
    tag = "HELD-OUT combination" if q["heldout"] else "seen in training"
    d.text((14, 8), f"Setting c = {q['setting']}   ({tag})", fill=(20, 20, 20), font=font(22))
    d.text((14, 42), caption, fill=(60, 60, 60), font=font(16))
    strip = image_strip([q["x"], q["xq"]], [f"original ({q['label']})", "transformed"])
    bars = distance_figure(q["rows"])
    top = Image.new("RGB", (W, 1), "white")
    left = fit_width(strip, 260)
    right = fit_width(bars, W - 280)
    h = max(left.height, right.height)
    top = Image.new("RGB", (W, h), "white")
    top.paste(left, (10, (h - left.height) // 2))
    top.paste(right, (280, 0))
    nb = fit_width(image_strip([ex.gx[n["i"]] for n in q["neighbours"]],
                               [f"{n['label']}\n{n['k']} {n['theta']}" for n in q["neighbours"]]), W - 20)
    ro = readout_panel(q["rows"], W)
    parts = [head, top, ro, nb]
    out = Image.new("RGB", (W, sum(p.height for p in parts) + 10), "white")
    y = 0
    for p in parts:
        out.paste(p, ((W - p.width) // 2, y))
        y += p.height
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default="docs/demo.gif")
    ap.add_argument("--idx", type=int, default=3)
    ap.add_argument("--n_gallery", type=int, default=2000)
    ap.add_argument("--ms", type=int, default=3500, help="milliseconds per scene")
    a = ap.parse_args()
    ex = Explorer(a.ckpt, a.results, n_gallery=a.n_gallery)
    frames = []
    for cap, bits, over in SCENES:
        print("scene", bits, over, flush=True)
        frames.append(frame(ex, a.idx, cap, bits, over))
    W = max(f.width for f in frames)
    H = max(f.height for f in frames)
    canv = []
    for f in frames:
        c = Image.new("RGB", (W, H), "white")
        c.paste(f, (0, 0))
        canv.append(c.convert("P", palette=Image.ADAPTIVE, colors=128))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    canv[0].save(a.out, save_all=True, append_images=canv[1:], duration=a.ms, loop=0, optimize=True)
    for i, f in enumerate(frames):
        f.save(os.path.splitext(a.out)[0] + f"_{i}.png")
    print("wrote", a.out, os.path.getsize(a.out) // 1024, "KB")


if __name__ == "__main__":
    main()
