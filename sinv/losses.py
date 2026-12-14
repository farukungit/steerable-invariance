"""Two-sided training objective.

For a pair (x, x' = T_k(x, theta)) and controls c, per sample i with transformation k_i,
with d = ||z - z'|| / sg(rms distance between random pairs in the batch):

    L = L_cls
        + lambda_inv  * (1 - c_k) * d^2                          ignore: pull together
        + lambda_resp * c_k * relu(m * r(theta) - d)^2           respond: keep apart
        + lambda_sen  * c_k * l(g_k(f), theta_k)                 respond: theta decodable
        + lambda_adv  * (1 - c_k) * corr(a_k(f), theta_k)^2      ignore: theta not decodable
        + lambda_var  * L_var
        + lambda_noint * (d(c) - d(c'))^2                         non-interference

f = [z, z', z - z'] / sg(rms distance), r(theta) in [0, 1] is the distance of theta from the
identity relative to the range, and m is a margin. c' is c with one bit flipped, never the bit
of the applied transformation k (and never into a held-out setting or against a fixed bit).

Why each term:
* Distances are divided by the typical distance between unrelated images, the same
  normalisation as the verification score I_k, so shrinking z changes nothing.
* The planned objective (inv + sen only) has a degenerate solution, found in the smoke runs:
  a c-independent representation whose pair differences are small (low invariance loss) yet
  linearly decodable through large head weights (low sensitivity loss). The control then
  has nothing to do. The respond hinge removes it: under "respond" the pair must move apart
  in proportion to the size of the transformation, which a representation that is also
  invariant under "ignore" can only satisfy by using c.
* The adversary a_k is a linear read-out trained (on detached features) to predict theta
  from ignored pairs; the encoder minimises the squared correlation of its prediction with
  theta (bounded in [0, 1], unlike gradient reversal on a regression loss). This targets
  what S_k measures: under "ignore", theta should not be linearly decodable.
* The non-interference term is the training counterpart of the M_I check: flipping bit j
  should not change how far the pair for transformation k != j moves, measured in units of
  the unrelated-pair distance under each setting. The per-bit terms do not constrain this
  ratio (the unrelated spread changes with c), and the Designer run showed that raising them
  makes interference worse.
* L_var is the VICReg variance hinge, which rules out collapse.
Every term is averaged over the samples it applies to.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F


def variance_loss(z: torch.Tensor, eps: float = 1e-4, target: float = 1.0) -> torch.Tensor:
    std = torch.sqrt(z.float().var(dim=0) + eps)
    return F.relu(target - std).mean()


def unrelated_sqdist(z: torch.Tensor) -> torch.Tensor:
    """Mean squared distance between each sample and a shifted (different) sample."""
    z = z.float()
    return ((z - z.roll(1, dims=0)) ** 2).sum(1).mean()


def sensitivity_loss(pred: torch.Tensor, target: torch.Tensor, dmask: torch.Tensor,
                     kind: str = "smooth_l1") -> torch.Tensor:
    """Per-sample loss over the valid theta dimensions. Returns (B,)."""
    pred, target = pred.float(), target.float()
    if kind == "smooth_l1":
        el = F.smooth_l1_loss(pred, target, reduction="none", beta=0.1)
    elif kind == "mse":
        el = (pred - target) ** 2
    else:
        raise ValueError(kind)
    return (el * dmask).sum(1) / dmask.sum(1).clamp_min(1.0)


def _masked_mean(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (w * v).sum() / w.sum().clamp_min(1.0)


def adversary_losses(model, f: torch.Tensor, ks: torch.Tensor, theta_n: torch.Tensor,
                     dmask: torch.Tensor, ign: torch.Tensor, min_n: int = 8):
    """(adversary fit loss on detached features, encoder decorrelation loss)."""
    fit, dec, cnt = f.new_zeros(()), f.new_zeros(()), 0
    for k, head in enumerate(model.adv_heads):
        sel = ((ks == k) & (ign > 0.5)).nonzero(as_tuple=True)[0]
        if sel.numel() < min_n:
            continue
        fk, tk, mk = f[sel].float(), theta_n[sel].float(), dmask[sel]
        fit = fit + sensitivity_loss(head(fk.detach()), tk, mk, "mse").mean()
        pred = F.linear(fk, head.weight.detach().float(), head.bias.detach().float())
        for j in range(int(mk[0].sum().item())):
            p, t = pred[:, j] - pred[:, j].mean(), tk[:, j] - tk[:, j].mean()
            corr = (p * t).sum() / (p.norm() * t.norm() + 1e-6)
            dec = dec + corr ** 2
        cnt += 1
    if cnt:
        fit, dec = fit / cnt, dec / cnt
    return fit, dec


def steerable_loss(model, z: torch.Tensor, zt: torch.Tensor, logits: torch.Tensor,
                   logits_t: torch.Tensor, y: torch.Tensor, c: torch.Tensor, ks: torch.Tensor,
                   theta_n: torch.Tensor, dmask: torch.Tensor, lam: Dict[str, float],
                   sen_kind: str = "smooth_l1", mag: torch.Tensor = None,
                   margin: float = 0.5) -> Dict[str, torch.Tensor]:
    """Returns a dict with 'loss' and the detached components for logging."""
    B = z.shape[0]
    ck = c[torch.arange(B, device=c.device), ks].float()          # bit of the applied transform
    ign, rsp = 1.0 - ck, ck
    z32, zt32 = z.float(), zt.float()

    l_cls = 0.5 * (F.cross_entropy(logits.float(), y) + F.cross_entropy(logits_t.float(), y))

    rms = unrelated_sqdist(z32).detach().clamp_min(1e-6).sqrt()
    d = (z32 - zt32).norm(dim=1) / rms
    l_inv = _masked_mean(d ** 2, ign)
    zero = z32.new_zeros(())

    l_resp = zero
    if lam.get("resp", 0.0) > 0:
        r = mag if mag is not None else torch.ones(B, device=z.device)
        l_resp = _masked_mean(F.relu(margin * r - d) ** 2, rsp)

    f = torch.cat([z32, zt32, z32 - zt32], dim=1) / rms
    l_sen = zero
    if lam.get("sen", 0.0) > 0:
        pred = model.predict_theta_f(f, ks)
        l_sen = _masked_mean(sensitivity_loss(pred, theta_n, dmask, sen_kind), rsp)

    l_fit, l_adv = zero, zero
    if lam.get("adv", 0.0) > 0 and hasattr(model, "adv_heads"):
        l_fit, l_adv = adversary_losses(model, f, ks, theta_n, dmask, ign)

    l_var = 0.5 * (variance_loss(z32) + variance_loss(zt32))

    loss = (lam.get("cls", 1.0) * l_cls + lam.get("inv", 1.0) * l_inv + lam.get("resp", 0.0) * l_resp
            + lam.get("sen", 1.0) * l_sen + lam.get("adv", 0.0) * l_adv + l_fit
            + lam.get("var", 1.0) * l_var)
    with torch.no_grad():
        acc = (logits.argmax(1) == y).float().mean()
    return {"loss": loss, "cls": l_cls.detach(), "inv": l_inv.detach(), "resp": l_resp.detach(),
            "sen": l_sen.detach(), "adv": l_adv.detach(), "var": l_var.detach(), "acc": acc,
            "d_ign": _masked_mean(d, ign).detach(), "d_rsp": _masked_mean(d, rsp).detach()}


def noninterference_loss(z: torch.Tensor, zt: torch.Tensor, z2: torch.Tensor, zt2: torch.Tensor,
                         valid: torch.Tensor) -> torch.Tensor:
    """Squared change of the normalised pair distance between settings c (z, zt; full batch)
    and c' (z2, zt2; the first n samples, one bit flipped). `valid` (n,) masks samples without
    an allowed flip."""
    n = z2.shape[0]
    z, zt, z2, zt2 = z.float(), zt.float(), z2.float(), zt2.float()
    rms1 = unrelated_sqdist(z).detach().clamp_min(1e-6).sqrt()
    rms2 = unrelated_sqdist(z2).detach().clamp_min(1e-6).sqrt()
    d1 = (z[:n] - zt[:n]).norm(dim=1) / rms1
    d2 = (z2 - zt2).norm(dim=1) / rms2
    return _masked_mean((d1 - d2) ** 2, valid.float())
