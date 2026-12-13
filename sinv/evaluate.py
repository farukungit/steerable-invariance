"""Verification suite: every metric on the fixed held-out test pairs, for every control setting.

The suite only needs an `embed_fn(x, c) -> z` (x: float images in [0, 1] on the device,
c: list of K floats), so the conditioned model, the unconditioned baselines and the
per-setting models are all measured by exactly the same code.
"""
from __future__ import annotations

import json
import os
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from . import metrics as Mx
from .data import to_float
from .transforms import str_to_bits

EmbedFn = Callable[[torch.Tensor, List[float]], torch.Tensor]


# --------------------------------------------------------------------------- embedding
@torch.no_grad()
def embed_images(embed_fn: EmbedFn, x_u8: torch.Tensor, c: List[float], batch_size: int = 500,
                 device="cpu") -> np.ndarray:
    out = []
    for i in range(0, x_u8.shape[0], batch_size):
        xb = to_float(x_u8[i:i + batch_size].to(device))
        out.append(embed_fn(xb, c).float().cpu())
    return torch.cat(out).numpy()


def embed_setting(embed_fn: EmbedFn, ho: Dict, c: List[float], batch_size: int = 500,
                  device="cpu", include_ood: bool = True) -> Dict:
    emb = {"base": embed_images(embed_fn, ho["x"], c, batch_size, device), "pairs": {}, "ood": {}}
    for name in ho["meta"]["names"]:
        emb["pairs"][name] = embed_images(embed_fn, ho["pairs"][name]["xt"], c, batch_size, device)
        if include_ood and "ood" in ho and name in ho["ood"]:
            emb["ood"][name] = embed_images(embed_fn, ho["ood"][name]["xt"], c, batch_size, device)
    return emb


# --------------------------------------------------------------------------- scoring
def score_setting(emb: Dict, ho: Dict, alphas: Sequence[float] = Mx.DEFAULT_ALPHAS,
                  probe_seed: int = 0, content: bool = True) -> Dict:
    """All per-setting numbers from precomputed embeddings (pure numpy, no model)."""
    names = ho["meta"]["names"]
    zb = emb["base"]
    un = ho["unrelated"].numpy()
    za, zu = zb[un[:, 0]], zb[un[:, 1]]
    res = {"I": [], "S": [], "I_ood": [], "S_ood": [], "extrap_err": []}
    ranges = ho["meta"].get("ranges", {})
    for name in names:
        zt = emb["pairs"][name]
        z = zb[: len(zt)]
        th = ho["pairs"][name]["theta"].numpy()
        res["I"].append(Mx.invariance_score(z, zt, za, zu))
        res["S"].append(Mx.sensitivity_score(z, zt, th, seed=probe_seed, alphas=alphas))
        if name in emb.get("ood", {}):
            zo = emb["ood"][name]
            z0 = zb[: len(zo)]
            tho = ho["ood"][name]["theta"].numpy()
            res["I_ood"].append(Mx.invariance_score(z0, zo, za, zu))
            # (a) is theta still decodable out of range? fresh probe, same protocol as S_k
            res["S_ood"].append(Mx.sensitivity_score(z0, zo, tho, seed=probe_seed, alphas=alphas))
            # (b) does the in-range probe extrapolate? mean |error| / width of the training range
            # (R^2 is not used here: one-sided narrow OOD intervals make its denominator tiny)
            probe = Mx.fit_sensitivity_probe(z, zt, th, alphas)
            err = np.abs(probe.predict(Mx.pair_features(z0, zo)) - tho.reshape(len(tho), -1))
            width = (np.asarray(ranges[name][1]) - np.asarray(ranges[name][0])) if name in ranges else 1.0
            res["extrap_err"].append(float((err / width).mean()))
    if content:
        res["acc"] = Mx.linear_probe_accuracy(zb, ho["y"].numpy(), seed=probe_seed)
    return res


def noise_floor(emb: Dict, ho: Dict, alphas=Mx.DEFAULT_ALPHAS, n_boot: int = 200) -> Dict:
    """Sampling noise of I_k (bootstrap) and S_k (probe re-splits) for one setting."""
    zb = emb["base"]
    un = ho["unrelated"].numpy()
    out = {"I_std": [], "S_std": []}
    for name in ho["meta"]["names"]:
        zt = emb["pairs"][name]
        z = zb[: len(zt)]
        th = ho["pairs"][name]["theta"].numpy()
        out["I_std"].append(Mx.bootstrap_invariance_std(z, zt, zb[un[:, 0]], zb[un[:, 1]], n_boot))
        out["S_std"].append(Mx.split_sensitivity_std(z, zt, th, 5, alphas))
    return out


def summarize(per_setting: Dict[str, Dict], names: Sequence[str], heldout: Sequence[str]) -> Dict:
    K = len(names)
    for s, r in per_setting.items():
        r["fidelity"] = Mx.setting_fidelity(s, r["I"], r["S"])
        r["heldout"] = s in heldout
    ni = Mx.noninterference({s: {"I": r["I"], "S": r["S"]} for s, r in per_setting.items()}, K)
    summ = {"noninterference": {m: {"mean": ni[m]["mean"].tolist(), "std": ni[m]["std"].tolist(),
                                    "n": ni[m]["n"].tolist(), **Mx.interference_summary(ni[m]["mean"])}
                                for m in ni}}
    # per-factor: I when ignored, S when responding (averaged over settings)
    per_factor = {}
    for k, name in enumerate(names):
        g = lambda bit, m: [r[m][k] for s, r in per_setting.items() if s[k] == bit]  # noqa: E731
        per_factor[name] = {"I_ignore": float(np.mean(g("0", "I"))) if g("0", "I") else None,
                            "I_respond": float(np.mean(g("1", "I"))) if g("1", "I") else None,
                            "S_ignore": float(np.mean(g("0", "S"))) if g("0", "S") else None,
                            "S_respond": float(np.mean(g("1", "S"))) if g("1", "S") else None}
        if all(len(r.get("I_ood", [])) == K for r in per_setting.values()):
            per_factor[name].update({
                "I_ood_ignore": float(np.mean(g("0", "I_ood"))) if g("0", "I_ood") else None,
                "S_ood_respond": float(np.mean(g("1", "S_ood"))) if g("1", "S_ood") else None})
    summ["per_factor"] = per_factor
    accs = [r["acc"] for r in per_setting.values() if "acc" in r]
    if accs:
        summ["accuracy"] = {"mean": float(np.mean(accs)), "min": float(np.min(accs)),
                            "max": float(np.max(accs)), "spread": float(np.max(accs) - np.min(accs))}

    def group(keys):
        rs = [per_setting[s] for s in keys]
        if not rs:
            return None
        def f(m):
            v = [r["fidelity"][m] for r in rs if np.isfinite(r["fidelity"][m])]
            return float(np.mean(v)) if v else float("nan")
        return {"n": len(rs), "I_ignored": f("I_ignored"), "S_responded": f("S_responded"),
                "S_ignored": f("S_ignored"), "I_responded": f("I_responded"),
                "acc": float(np.mean([r["acc"] for r in rs])) if "acc" in rs[0] else None}

    seen = [s for s in per_setting if s not in heldout]
    held = [s for s in per_setting if s in heldout]
    summ["compositional"] = {"seen": group(seen), "heldout": group(held)}
    return summ


def evaluate_settings(embed_fn: EmbedFn, ho: Dict, settings: Sequence[str],
                      heldout: Sequence[str] = (), batch_size: int = 500, device="cpu",
                      alphas=Mx.DEFAULT_ALPHAS, include_ood: bool = True,
                      noise_setting: Optional[str] = None, log=print,
                      c_independent: bool = False) -> Dict:
    """Score every setting. c_independent=True (unconditioned models) embeds and scores once
    and reuses the numbers for every setting; only the fidelity to each c then differs."""
    import copy

    names = ho["meta"]["names"]
    per_setting: Dict[str, Dict] = {}
    noise = None
    t0 = time.time()
    cache = None
    for i, s in enumerate(settings):
        if cache is None or not c_independent:
            emb = embed_setting(embed_fn, ho, str_to_bits(s), batch_size, device, include_ood)
            cache = score_setting(emb, ho, alphas)
        per_setting[s] = copy.deepcopy(cache)
        if noise_setting is not None and s == noise_setting:
            noise = noise_floor(emb, ho, alphas)
        if log and (i % 8 == 0 or i == len(settings) - 1):
            r = per_setting[s]
            log(f"[eval] {i + 1}/{len(settings)} c={s} acc={r.get('acc', float('nan')):.3f} "
                f"I={np.round(r['I'], 2).tolist()} S={np.round(r['S'], 2).tolist()} "
                f"({time.time() - t0:.0f}s)")
    res = {"names": list(names), "heldout_settings": list(heldout), "settings": per_setting,
           "summary": summarize(per_setting, names, heldout)}
    if noise is not None:
        res["noise_floor"] = {"setting": noise_setting, **noise}
    return res


# --------------------------------------------------------------------------- reports
def _fmt(v, d=3):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def results_markdown(res: Dict, title: str = "Results") -> str:
    names = res["names"]
    summ = res["summary"]
    L = [f"# {title}", ""]
    L += ["## Per factor (mean over the settings where the bit is 0 / 1)", "",
          "| factor | I when ignored | I when responding | S when ignored | S when responding |",
          "|---|---|---|---|---|"]
    for n in names:
        p = summ["per_factor"][n]
        L.append(f"| {n} | {_fmt(p['I_ignore'])} | {_fmt(p['I_respond'])} | "
                 f"{_fmt(p['S_ignore'])} | {_fmt(p['S_respond'])} |")
    L += ["", "## Non-interference", ""]
    for m in ("I", "S"):
        ni = summ["noninterference"][m]
        L.append(f"- {m}: mean |off-diagonal| = {ni['mean_abs_offdiag']:.4f}, "
                 f"max |off-diagonal| = {ni['max_abs_offdiag']:.4f}, mean diagonal = {ni['mean_diag']:+.3f}")
    if "noise_floor" in res:
        nf = res["noise_floor"]
        L.append(f"- sampling noise (setting {nf['setting']}): I std = {np.mean(nf['I_std']):.4f}, "
                 f"S std = {np.mean(nf['S_std']):.4f}")
    if "accuracy" in summ:
        a = summ["accuracy"]
        L += ["", f"## Content: linear-probe accuracy mean {a['mean']:.3f}, range "
                  f"[{a['min']:.3f}, {a['max']:.3f}] (spread {100 * a['spread']:.1f} points)"]
    c = summ["compositional"]
    if c["heldout"]:
        L += ["", "## Compositional generalisation", "",
              "| group | n | I ignored | S responded | S ignored | acc |", "|---|---|---|---|---|---|"]
        for g in ("seen", "heldout"):
            r = c[g]
            L.append(f"| {g} | {r['n']} | {_fmt(r['I_ignored'])} | {_fmt(r['S_responded'])} | "
                     f"{_fmt(r['S_ignored'])} | {_fmt(r['acc'])} |")
    L += ["", "## Every setting", "",
          "| c | held-out | acc | " + " | ".join(f"I_{n[:5]}" for n in names) + " | "
          + " | ".join(f"S_{n[:5]}" for n in names) + " |",
          "|" + "---|" * (3 + 2 * len(names))]
    for s, r in res["settings"].items():
        L.append(f"| {s} | {'yes' if r.get('heldout') else ''} | {_fmt(r.get('acc'))} | "
                 + " | ".join(_fmt(v, 2) for v in r["I"]) + " | "
                 + " | ".join(_fmt(v, 2) for v in r["S"]) + " |")
    return "\n".join(L) + "\n"


class _NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def write_reports(res: Dict, out_dir: str, title: str = "Results") -> None:
    from .plots import plot_fidelity, plot_noninterference

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, cls=_NpEncoder)
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as f:
        f.write(results_markdown(res, title))
    ni = res["summary"]["noninterference"]
    nim = {m: {"mean": np.asarray(ni[m]["mean"])} for m in ni}
    n_base = int(min(ni["I"]["n"])) if ni["I"]["n"] else 0
    plot_noninterference(nim, res["names"], os.path.join(out_dir, "noninterference.png"),
                         caption=f"Held-out test-split pairs; each cell averages {n_base} base settings.")
    plot_fidelity(res["settings"], os.path.join(out_dir, "fidelity.png"), res["heldout_settings"])


# --------------------------------------------------------------------------- model wrappers
def model_embed_fn(model, method: str = "steerable") -> EmbedFn:
    """Wrap a trained network as embed_fn(x in [0, 1], c) -> z."""
    from .model import normalize_input

    def fn(x: torch.Tensor, c: List[float]) -> torch.Tensor:
        xin = normalize_input(x)
        if method == "steerable":
            return model(xin, torch.tensor(c, device=x.device).expand(x.shape[0], -1))
        if method == "subspace":
            return model.embed(xin, torch.tensor(c, device=x.device))
        return model(xin)                       # unconditioned: c has no effect by construction
    return fn


@torch.no_grad()
def cka_bit_flips(model, ho: Dict, n: int = 500, device="cpu") -> Dict[str, Dict[str, float]]:
    """Layer-wise CKA between f(x; 0...0) and f(x; e_k) on the same test images, per bit k,
    plus 0...0 vs 1...1. Values below 1 mean the control changes that layer's activations."""
    from .cka import layerwise_cka
    from .model import normalize_input

    names = ho["meta"]["names"]
    K = len(names)
    x = normalize_input(to_float(ho["x"][:n].to(device)))

    def feats(c):
        cc = torch.tensor(c, device=device).expand(x.shape[0], -1)
        _, f = model(x, cc, return_feats=True)
        return {k: v.float().cpu() for k, v in f.items()}

    base = feats([0.0] * K)
    out = {}
    for k, name in enumerate(names):
        c = [0.0] * K
        c[k] = 1.0
        out[f"flip {name}"] = layerwise_cka(base, feats(c))
    out["all 0 vs all 1"] = layerwise_cka(base, feats([1.0] * K))
    return out


def select_settings(spec: str, K: int, heldout: Sequence[str]) -> List[str]:
    from .transforms import all_settings
    every = all_settings(K)
    if spec == "all":
        return every
    if spec == "heldout":
        return list(heldout)
    if spec.startswith("sample:"):          # sample:N -> N seen settings + all held-out
        rng = np.random.default_rng(0)
        seen = [s for s in every if s not in heldout]
        pick = sorted(rng.choice(len(seen), int(spec.split(":")[1]), replace=False))
        return [seen[i] for i in pick] + list(heldout)
    return spec.split(",")


def main():
    import argparse

    from .data import ensure_heldout
    from .train import load_model
    from .utils import add_set_arg, apply_sets, get_device, load_config

    ap = argparse.ArgumentParser(description="Run the verification suite on a trained model")
    ap.add_argument("--ckpt", required=True, help="model.pt (or last.pt) written by sinv.train")
    ap.add_argument("--config", default=None, help="config for the held-out set (default: the checkpoint's)")
    ap.add_argument("--settings", default="all", help="all | heldout | sample:N | comma list of bit strings")
    ap.add_argument("--out", default=None, help="output folder (default eval.out_dir)")
    ap.add_argument("--no-ood", action="store_true")
    ap.add_argument("--device", default="auto")
    add_set_arg(ap)
    args = ap.parse_args()

    device = get_device(args.device)
    model, ck_cfg = load_model(args.ckpt, device)
    cfg = apply_sets(load_config(args.config) if args.config else ck_cfg, args.set)
    method = ck_cfg["train"].get("method", "steerable")
    ho = ensure_heldout(cfg)
    names = ho["meta"]["names"]
    heldout = cfg["controls"].get("heldout", [])
    # an unconditioned model gives the same embedding for every c; scoring it against every
    # setting shows how far a single fixed representation is from each requirement
    settings = select_settings(args.settings, len(names), heldout)
    out_dir = args.out or cfg["eval"]["out_dir"]
    ev = cfg["eval"]
    res = evaluate_settings(model_embed_fn(model, method), ho, settings, heldout,
                            ev.get("batch_size", 500), device, ev.get("ridge_alphas", Mx.DEFAULT_ALPHAS),
                            include_ood=not args.no_ood, noise_setting=settings[0],
                            c_independent=method not in ("steerable", "subspace"))
    res["method"] = method
    res["ckpt"] = args.ckpt
    if method == "steerable":
        from .plots import plot_cka
        cka = cka_bit_flips(model, ho, ev.get("cka_n", 500), device)
        res["cka"] = cka
        os.makedirs(out_dir, exist_ok=True)
        plot_cka(cka, os.path.join(out_dir, "cka.png"),
                 "Layer-wise CKA, f(x; 000000) vs one bit flipped (test images)")
    write_reports(res, out_dir, title=f"Verification: {method} ({os.path.basename(args.ckpt)})")
    print(f"[eval] wrote {out_dir}")
    print(results_markdown(res).split("## Every setting")[0])


if __name__ == "__main__":
    main()
