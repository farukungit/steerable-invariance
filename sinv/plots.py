"""Matplotlib figures for the reports (PNG, small). Colours: blue <-> grey <-> red diverging
for signed changes, fixed categorical order for series."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e5e5e5"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#1757ac", "#84b9f3", "#efefef", "#f18a8a", "#b8282a"])

plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID,
                     "axes.titlesize": 10, "figure.dpi": 150})


def _short(names: Sequence[str]) -> List[str]:
    abbrev = {"rotation": "rot", "scale": "scale", "translation": "trans", "hue": "hue",
              "brightness": "bright", "blur": "blur"}
    return [abbrev.get(n, n[:6]) for n in names]


def heatmap_panel(ax, M: np.ndarray, names: Sequence[str], title: str, vmax: float, ylabel: bool = True):
    K = M.shape[0]
    off = M.copy()
    np.fill_diagonal(off, np.nan)
    ax.imshow(np.where(np.eye(K, dtype=bool), np.nan, off), cmap=DIVERGING, vmin=-vmax, vmax=vmax)
    ax.imshow(np.where(np.eye(K, dtype=bool), 0.0, np.nan), cmap="Greys", vmin=0, vmax=4)
    for j in range(K):
        for k in range(K):
            v = M[j, k]
            if not np.isfinite(v):
                continue
            txt = f"({v:+.2f})" if j == k else f"{v:+.2f}"
            strong = j != k and abs(v) > 0.6 * vmax
            ax.text(k, j, txt, ha="center", va="center", fontsize=7,
                    color="#ffffff" if strong else (TEXT2 if j == k else TEXT))
    ax.set_xticks(range(K), _short(names))
    ax.set_yticks(range(K), _short(names))
    ax.set_xlabel("measured factor k")
    if ylabel:
        ax.set_ylabel("flipped control j (Ignore -> Respond)")
    ax.set_title(title, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)


def plot_noninterference(ni: Dict, names: Sequence[str], path: str, caption: str = "") -> None:
    MI, MS = ni["I"]["mean"], ni["S"]["mean"]
    od = np.concatenate([np.abs(MI[~np.eye(len(names), dtype=bool)]),
                         np.abs(MS[~np.eye(len(names), dtype=bool)])])
    vmax = max(0.05, float(np.nanmax(od)) if od.size else 0.05)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2))
    heatmap_panel(axes[0], MI, names, "Change in invariance I_k", vmax)
    heatmap_panel(axes[1], MS, names, "Change in sensitivity S_k", vmax, ylabel=False)
    sm = plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(-vmax, vmax))
    cb = fig.colorbar(sm, ax=axes, shrink=0.75, pad=0.02)
    cb.outline.set_visible(False)
    cb.set_label("off-diagonal change (0 = no interference)", color=TEXT2)
    fig.suptitle("Effect of flipping one control on every factor, mean over base settings; "
                 "diagonal (grey) = intended effect", x=0.02, ha="left", fontsize=10)
    if caption:
        fig.text(0.02, 0.01, caption, color=TEXT2, fontsize=7)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_cka(cka: Dict[str, Dict[str, float]], path: str, title: str) -> None:
    """cka[series][layer] = CKA between settings that differ in one bit; one line per series."""
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    layers = None
    for i, (series, vals) in enumerate(cka.items()):
        layers = list(vals.keys())
        ax.plot(range(len(layers)), list(vals.values()), marker="o", ms=4, lw=2,
                color=SERIES[i % len(SERIES)], label=series)
    if layers:
        ax.set_xticks(range(len(layers)), layers, rotation=30, ha="right")
    ax.set_ylabel("linear CKA (1 = unchanged)")
    ax.set_ylim(None, 1.02)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_fidelity(per_setting: Dict[str, Dict], path: str, heldout: Sequence[str]) -> None:
    """Mean I over ignored factors vs mean S over responded factors, one dot per setting."""
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for grp, color, label in ((False, SERIES[0], "seen in training"), (True, SERIES[1], "held-out combination")):
        pts = [(v["fidelity"]["I_ignored"], v["fidelity"]["S_responded"])
               for s, v in per_setting.items() if (s in heldout) == grp]
        pts = [p for p in pts if np.isfinite(p[0]) and np.isfinite(p[1])]
        if pts:
            a = np.array(pts)
            ax.scatter(a[:, 0], a[:, 1], s=36, color=color, edgecolor="#ffffff", lw=1.2, label=label)
    ax.set_xlabel("mean I_k over ignored factors")
    ax.set_ylabel("mean S_k over responded factors")
    ax.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Control fidelity per setting", loc="left")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
