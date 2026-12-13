"""Baselines that are not just a config change of the main network.

Subspace masking (LooC-style, Xiao et al. 2021): an unconditioned ResNet-18 with K + 1
projection heads. Head 0 is trained invariant to every transformation (it also carries the
content classifier); head k is trained invariant to every transformation except k, and to
respond to k (same respond hinge and theta read-out as the main model). For a control
setting c the embedding is [h_0, c_1 h_1, ..., c_K h_K]: the "respond" subspaces are kept
and the "ignore" subspaces are zeroed. Steering is therefore a fixed mask on one
representation, not a change of the representation; the comparison isolates what FiLM
conditioning adds.

The total embedding size equals the main model's embed_dim (each head gets embed_dim //
(K + 1) dims), so neither model gets more output dimensions.

The other baselines are configurations of sinv.train (configs/baselines/):
    plain                 unconditioned, classification only (no pair losses)
    fixed 000000          unconditioned, all-invariant
    fixed <c>             one unconditioned model per setting c (per-setting models)
    steerable, lambda_sen = lambda_resp = 0   ablation of the respond side
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import _masked_mean, sensitivity_loss, unrelated_sqdist, variance_loss
from .model import SteerableNet
from .transforms import IDENTITY, MAX_DIM


class SubspaceNet(nn.Module):
    def __init__(self, K: int, num_classes: int = 10, width: int = 64, embed_dim: int = 128,
                 blocks=(2, 2, 2, 2)):
        super().__init__()
        self.K = K
        self.backbone = SteerableNet(K, [1] * K, num_classes, width, embed_dim, conditioned=False,
                                     blocks=blocks)
        self.backbone.proj = nn.Identity()           # heads replace the projection
        self.backbone.cls = nn.Identity()
        self.backbone.heads = nn.ModuleList()
        self.backbone.adv_heads = nn.ModuleList()
        fd = self.backbone.feat_dim
        self.hd = max(8, embed_dim // (K + 1))
        self.proj = nn.ModuleList([nn.Sequential(nn.Linear(fd, fd), nn.BatchNorm1d(fd), nn.ReLU(),
                                                 nn.Linear(fd, self.hd)) for _ in range(K + 1)])
        self.cls = nn.Linear(self.hd, num_classes)
        self.heads = nn.ModuleList([nn.Linear(3 * self.hd, MAX_DIM) for _ in range(K)])

    def subspaces(self, x: torch.Tensor):
        h = self.backbone(x)                         # pooled features (proj is identity)
        return [p(h) for p in self.proj]

    def embed(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        hs = self.subspaces(x)
        c = c.to(x.device).float().view(-1)
        return torch.cat([hs[0]] + [hs[k + 1] * c[k] for k in range(self.K)], dim=1)

    def forward(self, x: torch.Tensor, c=None) -> torch.Tensor:
        if c is None:
            c = torch.ones(self.K, device=x.device)
        return self.embed(x, c)


def build_subspace_model(cfg: dict) -> SubspaceNet:
    m = cfg["model"]
    return SubspaceNet(len(cfg["transforms"]["names"]), m.get("num_classes", 10), m.get("width", 64),
                       m.get("embed_dim", 128), tuple(m.get("blocks", (2, 2, 2, 2))))


def subspace_loss(model: SubspaceNet, x: torch.Tensor, xt: torch.Tensor, y: torch.Tensor,
                  ks: torch.Tensor, theta_n: torch.Tensor, dmask: torch.Tensor, lam: Dict[str, float],
                  sen_kind: str = "smooth_l1", mag: torch.Tensor = None, margin: float = 0.5):
    B = x.shape[0]
    hs = model.subspaces(torch.cat([x, xt]))
    logits = model.cls(hs[0])
    l_cls = F.cross_entropy(logits.float(), torch.cat([y, y]))
    r = mag if mag is not None else torch.ones(B, device=x.device)
    l_inv = l_resp = l_sen = l_var = hs[0].new_zeros((), dtype=torch.float32)
    d_ign_sum = d_rsp_sum = 0.0
    for j, h in enumerate(hs):
        z, zt = h.float().chunk(2)
        rms = unrelated_sqdist(z).detach().clamp_min(1e-6).sqrt()
        d = (z - zt).norm(dim=1) / rms
        rsp = (ks + 1 == j).float()                  # head j responds to transformation j - 1
        ign = 1.0 - rsp
        l_inv = l_inv + _masked_mean(d ** 2, ign)
        if j > 0:
            l_resp = l_resp + _masked_mean(F.relu(margin * r - d) ** 2, rsp)
            f = torch.cat([z, zt, z - zt], 1) / rms
            pred = model.heads[j - 1](f)
            l_sen = l_sen + _masked_mean(sensitivity_loss(pred, theta_n, dmask, sen_kind), rsp)
            d_rsp_sum += float(_masked_mean(d, rsp).detach())
        d_ign_sum += float(_masked_mean(d, ign).detach())
        l_var = l_var + 0.5 * (variance_loss(z) + variance_loss(zt))
    n = len(hs)
    l_inv, l_var = l_inv / n, l_var / n
    l_resp, l_sen = l_resp / (n - 1), l_sen / (n - 1)
    loss = (lam.get("cls", 1.0) * l_cls + lam.get("inv", 1.0) * l_inv + lam.get("resp", 0.0) * l_resp
            + lam.get("sen", 1.0) * l_sen + lam.get("var", 1.0) * l_var)
    acc = (logits[:B].argmax(1) == y).float().mean()
    return {"loss": loss, "cls": l_cls.detach(), "inv": l_inv.detach(), "resp": l_resp.detach(),
            "sen": l_sen.detach(), "var": l_var.detach(), "acc": acc.detach(),
            "d_ign": torch.tensor(d_ign_sum / n), "d_rsp": torch.tensor(d_rsp_sum / (n - 1))}
