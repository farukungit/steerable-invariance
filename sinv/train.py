"""Training loop: one FiLM-conditioned network for all control settings (or a baseline).

    python -m sinv.train --config configs/default.yaml [--set train.epochs=1 --set ...]

Data stay as a uint8 tensor on the device; pairs are generated on-device each step (one
random transformation k_i per sample, fresh theta). Controls are sampled uniformly from the
56 training settings (the 8 held-out settings in `controls.heldout` are never used), per
sample by default. A full checkpoint (model, optimiser, scaler, scheduler, RNG) is written
atomically to `<ckpt_dir>/last.pt` after every epoch and training resumes from it
automatically, so a Colab disconnect costs at most one epoch.

Methods (`train.method`):
    steerable  conditioned network, random c per sample (the proposed model)
    fixed      unconditioned network trained for one setting `train.fixed_setting`
               ("000000" = all-invariant baseline; any string = per-setting model)
    plain      unconditioned network, classification only (no-aug baseline; flips only)
    subspace   LooC-style unconditioned network with K+1 sub-embeddings (sinv.baselines)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional

import torch

from .data import load_split, to_float
from .losses import noninterference_loss, steerable_loss
from .model import build_model, count_params, normalize_input
from .transforms import TransformSet, all_settings, str_to_bits
from .utils import add_set_arg, apply_sets, get_device, load_config, set_seed


# --------------------------------------------------------------------------- data split
def split_train_val(n: int, val_size: int, seed: int = 0):
    """Fixed split of the TRAIN set; validation images never enter training. Validation is
    used for monitoring and by the designer's verify/fix loop, never the test split."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    return perm[val_size:], perm[:val_size]


def training_settings(K: int, heldout: List[str], fixed_bits: Optional[Dict[int, int]] = None) -> List[str]:
    """Settings sampled in training: all 2^K minus the held-out ones, restricted to those that
    agree with `fixed_bits` (bit index -> 0/1) for transformations the requirements pin to
    always-ignore or always-respond."""
    held = set(heldout)
    fixed_bits = fixed_bits or {}
    return [s for s in all_settings(K) if s not in held
            and all(int(s[k]) == v for k, v in fixed_bits.items())]


def fixed_bit_indices(cfg: dict) -> Dict[int, int]:
    names = cfg["transforms"]["names"]
    return {names.index(n): int(v) for n, v in (cfg["controls"].get("fixed_bits") or {}).items()}


class ControlSampler:
    def __init__(self, cfg: dict, K: int, device):
        t = cfg["train"]
        self.method = t.get("method", "steerable")
        self.per_sample = t.get("control_sampling", "per_sample") == "per_sample"
        self.settings = torch.tensor([str_to_bits(s) for s in
                                      training_settings(K, cfg["controls"].get("heldout", []),
                                                        fixed_bit_indices(cfg))],
                                     device=device)
        fixed = t.get("fixed_setting", "0" * K)
        self.fixed = torch.tensor(str_to_bits(fixed), device=device)
        self.K, self.device = K, device
        self.pow2 = 2 ** torch.arange(K - 1, -1, -1, device=device)
        self.allowed = torch.zeros(2 ** K, dtype=torch.bool, device=device)
        self.allowed[(self.settings.long() * self.pow2).sum(1)] = True

    def flip_partner(self, c: torch.Tensor, ks: torch.Tensor):
        """For each sample, c with one bit j != ks flipped such that the result is a training
        setting (not held out, fixed bits respected); j uniform over the allowed bits.
        Returns (c', valid)."""
        B, K = c.shape
        eye = torch.eye(K, dtype=c.dtype, device=c.device)
        cand = (c[:, None, :] + eye[None]) % 2                          # (B, K, K): bit j flipped
        ok = self.allowed[(cand.long() * self.pow2).sum(-1)]                 # (B, K)
        ok[torch.arange(B, device=c.device), ks] = False
        valid = ok.any(1)
        score = torch.rand(B, K, device=c.device).masked_fill(~ok, -1.0)
        c2 = cand[torch.arange(B, device=c.device), score.argmax(1)]
        return torch.where(valid[:, None], c2, c), valid

    def __call__(self, B: int) -> torch.Tensor:
        if self.method in ("fixed", "plain", "subspace"):
            return self.fixed.expand(B, -1)
        n = len(self.settings)
        idx = torch.randint(n, (B,) if self.per_sample else (1,), device=self.device)
        return self.settings[idx].expand(B, -1) if not self.per_sample else self.settings[idx]


# --------------------------------------------------------------------------- schedule
def lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))
    return f


# --------------------------------------------------------------------------- monitoring
@torch.no_grad()
def quick_val(model, tset: TransformSet, xv: torch.Tensor, yv: torch.Tensor, device, conditioned: bool,
              n: int = 1000, bs: int = 500) -> Dict:
    """Cheap per-epoch check on validation images: I_k at c = all-0 and all-1, and accuracy.
    Final numbers come from sinv.evaluate on the test-split pairs, not from here."""
    model.eval()
    g = torch.Generator().manual_seed(0)
    xr = to_float(xv[:n].to(device))
    y = yv[:n].to(device)
    K = tset.K
    out = {}
    combos = [("c0", torch.zeros(K)), ("c1", torch.ones(K))] if conditioned else [("c", None)]
    for tag, c in combos:
        def emb(x):
            zs = []
            for i in range(0, x.shape[0], bs):
                xb = normalize_input(x[i:i + bs])
                cc = None if c is None else c.to(device).expand(xb.shape[0], -1)
                zs.append(model(xb, cc).float())
            return torch.cat(zs)
        x0 = tset.apply_mask(xr)
        z0 = emb(x0)
        logits = model.cls(z0)
        out[f"acc_{tag}"] = round(float((logits.argmax(1) == y).float().mean()), 4)
        du = (z0 - z0.roll(1, 0)).norm(dim=1).mean()
        I = []
        for k in range(K):
            th = tset.sample(k, xr.shape[0], g).to(device)
            zt = emb(tset.apply_mask(tset.apply(xr, k, th)))
            I.append(float(1.0 - (z0 - zt).norm(dim=1).mean() / du))
        out[f"I_{tag}"] = [round(v, 3) for v in I]
    model.train()
    return out


# --------------------------------------------------------------------------- checkpoint
def save_atomic(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def export_model(model, cfg: dict, path: str, extra: Optional[dict] = None) -> None:
    """Weights-only file for evaluation and the app (fp16 to keep it small)."""
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
    save_atomic({"model": sd, "cfg": cfg, "method": cfg["train"].get("method", "steerable"),
                 **(extra or {})}, path)


def load_model(path: str, device="cpu"):
    """Load an exported model (or a last.pt training checkpoint) for evaluation."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    method = cfg["train"].get("method", "steerable")
    if method == "subspace":
        from .baselines import build_subspace_model
        model = build_subspace_model(cfg)
    else:
        model = build_model(cfg, conditioned=(method == "steerable"))
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()}
    model.load_state_dict(sd)
    return model.to(device).eval(), cfg


# --------------------------------------------------------------------------- main loop
def train(cfg: dict, log=print) -> str:
    t = cfg["train"]
    set_seed(cfg.get("seed", 0))
    device = get_device(t.get("device", "auto"))
    method = t.get("method", "steerable")
    tset = TransformSet.from_config(cfg)
    K = tset.K

    d = cfg["data"]
    X, Y = load_split(d["dataset"], train=True, root=d.get("root", "data"))
    tr_idx, va_idx = split_train_val(len(X), d.get("val_size", 5000), d.get("split_seed", 0))
    if d.get("train_subset"):
        tr_idx = tr_idx[: d["train_subset"]]
    Xtr, Ytr = X[tr_idx].to(device), Y[tr_idx].to(device)
    Xva, Yva = X[va_idx], Y[va_idx]
    del X, Y

    if method == "subspace":
        from .baselines import build_subspace_model, subspace_loss
        model = build_subspace_model(cfg).to(device)
    else:
        model = build_model(cfg, conditioned=(method == "steerable")).to(device)
    conditioned = method == "steerable"
    sampler = ControlSampler(cfg, K, device)

    bs = t["batch_size"]
    steps_per_epoch = len(Xtr) // bs
    if t.get("max_steps_per_epoch"):
        steps_per_epoch = min(steps_per_epoch, t["max_steps_per_epoch"])
    total = t["epochs"] * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t.get("weight_decay", 5e-4))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(t.get("warmup_epochs", 2) * steps_per_epoch, total))
    use_amp = bool(t.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    lam = {"cls": t.get("lambda_cls", 1.0), "inv": t.get("lambda_inv", 1.0),
           "sen": t.get("lambda_sen", 1.0), "var": t.get("lambda_var", 1.0),
           "resp": t.get("lambda_resp", 0.0), "adv": t.get("lambda_adv", 0.0),
           "noint": t.get("lambda_noint", 0.0)}
    if method == "plain":
        lam.update(inv=0.0, sen=0.0, var=0.0, resp=0.0, adv=0.0)
    if method != "steerable":
        lam["noint"] = 0.0
    n_noint = max(64, int(round(t.get("noint_frac", 0.5) * t["batch_size"])))

    if t.get("init_from"):                  # warm start (designer fix rounds): weights only
        model.load_state_dict(torch.load(t["init_from"], map_location="cpu", weights_only=False)["model"])
        model.float()

    ckdir = t["ckpt_dir"]
    os.makedirs(ckdir, exist_ok=True)
    last = os.path.join(ckdir, "last.pt")
    hist_path = os.path.join(ckdir, "history.jsonl")
    start = 0
    if os.path.exists(last) and t.get("resume", True):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng_cpu"])
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(ck["rng_cuda"])
        start = ck["epoch"] + 1
        log(f"[train] resumed from {last} at epoch {start}")
    if start == 0:
        open(hist_path, "w").close()
        log(f"[train] method={method} device={device} params={count_params(model)} "
            f"train={len(Xtr)} val={len(Xva)} steps/epoch={steps_per_epoch} amp={use_amp}")

    model.train()
    for ep in range(start, t["epochs"]):
        t0 = time.time()
        perm = torch.randperm(len(Xtr), device=device)
        agg: Dict[str, float] = {}
        for it in range(steps_per_epoch):
            idx = perm[it * bs:(it + 1) * bs]
            xr, y = to_float(Xtr[idx]), Ytr[idx]
            if t.get("hflip", True):
                flip = torch.rand(len(idx), device=device) < 0.5
                xr = torch.where(flip[:, None, None, None], xr.flip(3), xr)
            ks = torch.randint(K, (len(idx),), device=device)
            if method == "plain":
                x = tset.apply_mask(xr)
                xt, th, dm = x, torch.zeros(len(idx), 2, device=device), torch.zeros(len(idx), 2, device=device)
                mag = torch.zeros(len(idx), device=device)
            else:
                x, xt, th, dm, mag = tset.make_mixed_pairs(xr, ks, return_mag=True)
            c = sampler(len(idx))
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                if method == "subspace":
                    out = subspace_loss(model, normalize_input(x), normalize_input(xt), y, ks, th, dm, lam,
                                        t.get("sen_loss", "smooth_l1"), mag, t.get("margin", 0.5))
                else:
                    cc = torch.cat([c, c]) if conditioned else None
                    zz = model(normalize_input(torch.cat([x, xt])), cc)
                    z, zt = zz.chunk(2)
                    logits = model.cls(zz)
                    out = steerable_loss(model, z, zt, *logits.chunk(2), y, c, ks, th, dm, lam,
                                         t.get("sen_loss", "smooth_l1"), mag, t.get("margin", 0.5))
                    if lam["noint"] > 0:
                        n = min(n_noint, len(idx))
                        c2, valid = sampler.flip_partner(c[:n], ks[:n])
                        zz2 = model(normalize_input(torch.cat([x[:n], xt[:n]])), torch.cat([c2, c2]))
                        z2, zt2 = zz2.chunk(2)
                        l_ni = noninterference_loss(z, zt, z2, zt2, valid)
                        out["loss"] = out["loss"] + lam["noint"] * l_ni
                        out["noint"] = l_ni.detach()
            opt.zero_grad(set_to_none=True)
            scaler.scale(out["loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t.get("grad_clip", 5.0))
            scaler.step(opt)
            scaler.update()
            sched.step()
            for k, v in out.items():
                agg[k] = agg.get(k, 0.0) + float(v.detach())
            if t.get("log_every") and (it + 1) % t["log_every"] == 0:
                log(f"[train] ep {ep} it {it + 1}/{steps_per_epoch} " +
                    " ".join(f"{k}={agg[k] / (it + 1):.3f}" for k in ("loss", "cls", "inv", "resp", "sen", "adv", "noint", "var", "d_ign", "d_rsp", "acc")
                             if k in agg))
        rec = {"epoch": ep, "lr": sched.get_last_lr()[0], "time": round(time.time() - t0, 1),
               **{k: round(v / steps_per_epoch, 4) for k, v in agg.items()}}
        if method != "subspace":
            rec.update(quick_val(model, tset, Xva, Yva, device, conditioned, n=t.get("val_n", 1000)))
        with open(hist_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"[train] epoch {ep} " + json.dumps(rec))
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "scaler": scaler.state_dict(), "epoch": ep, "cfg": cfg,
                     "rng_cpu": torch.get_rng_state(),
                     "rng_cuda": torch.cuda.get_rng_state() if device.type == "cuda" else None}, last)
    out_path = os.path.join(ckdir, "model.pt")
    export_model(model, cfg, out_path, {"epochs": t["epochs"]})
    log(f"[train] done -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Train the steerable network or a baseline")
    ap.add_argument("--config", default="configs/default.yaml")
    add_set_arg(ap)
    args = ap.parse_args()
    train(apply_sets(load_config(args.config), args.set))


if __name__ == "__main__":
    main()
