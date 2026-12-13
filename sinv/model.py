"""FiLM-conditioned CIFAR ResNet-18: one network f(x; c) for all 2^K control settings.

c in {0, 1}^K (1 = respond to transformation k, 0 = ignore it) is encoded once by a small
control network; every residual block from `film_from_block` on gets its own linear map from
that code to per-channel (gamma, beta), applied after each BatchNorm of the block.

FiLM is initialised to the identity (gamma = 1, beta = 0, zero-initialised output layer),
so at step 0 the network is a plain ResNet-18 and c has no effect; any dependence on c is
learned. The sensitivity heads g_k read [z, z', z - z'] linearly by default, the same
function class as the ridge probe used in verification (see README, design decisions).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transforms import MAX_DIM


# --------------------------------------------------------------------------- control code
class ControlEncoder(nn.Module):
    """c (B, K) -> control code e (B, H).

    mlp:      2-layer MLP on the bits.
    additive: one learned vector per bit, summed (c_k * u_k), then a nonlinearity and a
              linear layer; parameters grow linearly in K, used for large K.
    """

    def __init__(self, K: int, hidden: int = 64, kind: str = "mlp"):
        super().__init__()
        self.K, self.kind = K, kind
        if kind == "mlp":
            self.net = nn.Sequential(nn.Linear(K, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        elif kind in ("additive", "hyper"):
            self.bits = nn.Parameter(torch.randn(K, hidden) * 0.5)
            self.bias = nn.Parameter(torch.zeros(hidden))
            self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        else:
            raise ValueError(f"unknown control_type '{kind}'")

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        if self.kind == "mlp":
            return self.net(c)
        return self.out(c @ self.bits + self.bias)


class FiLM(nn.Module):
    """Per-channel affine modulation from the control code; identity at init."""

    def __init__(self, code_dim: int, channels: int):
        super().__init__()
        self.lin = nn.Linear(code_dim, 2 * channels)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        dg, b = self.lin(e).chunk(2, dim=1)
        return h * (1.0 + dg)[:, :, None, None] + b[:, :, None, None]


# --------------------------------------------------------------------------- backbone
class FiLMBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, code_dim: Optional[int]):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        self.film1 = FiLM(code_dim, cout) if code_dim else None
        self.film2 = FiLM(code_dim, cout) if code_dim else None

    def forward(self, x: torch.Tensor, e: Optional[torch.Tensor]) -> torch.Tensor:
        h = self.bn1(self.conv1(x))
        if self.film1 is not None:
            h = self.film1(h, e)
        h = self.bn2(self.conv2(F.relu(h)))
        if self.film2 is not None:
            h = self.film2(h, e)
        return F.relu(h + (x if self.short is None else self.short(x)))


class SteerableNet(nn.Module):
    """f(x; c) -> z, plus a content classifier on z and K sensitivity heads."""

    def __init__(self, K: int, theta_dims: Sequence[int], num_classes: int = 10, width: int = 64,
                 embed_dim: int = 128, control_hidden: int = 64, control_type: str = "mlp",
                 film_from_block: int = 0, probe_hidden: int = 0, conditioned: bool = True,
                 blocks: Sequence[int] = (2, 2, 2, 2)):
        super().__init__()
        self.K, self.conditioned = K, conditioned
        self.theta_dims = list(theta_dims)
        self.control = ControlEncoder(K, control_hidden, control_type) if conditioned else None
        code = control_hidden if conditioned else None

        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU())
        layers: List[FiLMBlock] = []
        self.stage_end: List[int] = []
        cin, idx = width, 0
        for s, n in enumerate(blocks):
            cout = width * 2 ** s
            for b in range(n):
                use = code if (conditioned and idx >= film_from_block) else None
                layers.append(FiLMBlock(cin, cout, 2 if (b == 0 and s > 0) else 1, use))
                cin, idx = cout, idx + 1
            self.stage_end.append(idx - 1)
        self.blocks = nn.ModuleList(layers)
        self.feat_dim = cin
        self.proj = nn.Sequential(nn.Linear(cin, cin), nn.BatchNorm1d(cin), nn.ReLU(), nn.Linear(cin, embed_dim))
        self.cls = nn.Linear(embed_dim, num_classes)
        # one readout per transformation on [z, z', z - z'] -> theta (normalised, padded to MAX_DIM)
        d_in = 3 * embed_dim
        if probe_hidden and probe_hidden > 0:
            self.heads = nn.ModuleList([nn.Sequential(nn.Linear(d_in, probe_hidden), nn.ReLU(),
                                                      nn.Linear(probe_hidden, MAX_DIM)) for _ in range(K)])
        else:
            self.heads = nn.ModuleList([nn.Linear(d_in, MAX_DIM) for _ in range(K)])
        # linear adversaries for ignored pairs (only trained when lambda_adv > 0)
        self.adv_heads = nn.ModuleList([nn.Linear(d_in, MAX_DIM) for _ in range(K)])

    # ---- forward ------------------------------------------------------------------
    def code(self, c: Optional[torch.Tensor], B: int, device) -> Optional[torch.Tensor]:
        if not self.conditioned:
            return None
        if c is None:
            raise ValueError("conditioned model needs c")
        c = c.to(device=device, dtype=torch.float32)
        if c.dim() == 1:
            c = c.unsqueeze(0).expand(B, -1)
        return self.control(c)

    def forward(self, x: torch.Tensor, c: Optional[torch.Tensor] = None, return_feats: bool = False):
        """x: images normalised by `normalize_input`; c: (B, K) or (K,). Returns z (B, D)."""
        e = self.code(c, x.shape[0], x.device)
        h = self.stem(x)
        feats: Dict[str, torch.Tensor] = {"stem": h} if return_feats else {}
        for i, blk in enumerate(self.blocks):
            h = blk(h, e)
            if return_feats and i in self.stage_end:
                feats[f"stage{self.stage_end.index(i) + 1}"] = h
        pooled = F.adaptive_avg_pool2d(h, 1).flatten(1)
        z = self.proj(pooled)
        if return_feats:
            feats["pooled"] = pooled
            feats["z"] = z
            return z, feats
        return z

    def predict_theta(self, z: torch.Tensor, zt: torch.Tensor, ks: torch.Tensor) -> torch.Tensor:
        """Head g_{k_i} applied to sample i on raw pair features. Returns (B, MAX_DIM)."""
        return self.predict_theta_f(torch.cat([z, zt, z - zt], dim=1), ks)

    def predict_theta_f(self, f: torch.Tensor, ks: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(f.shape[0], MAX_DIM, device=f.device, dtype=f.dtype)
        for k in range(self.K):
            sel = (ks == k).nonzero(as_tuple=True)[0]
            if sel.numel():
                out[sel] = self.heads[k](f[sel].to(self.heads[k].weight.dtype)).to(out.dtype)
        return out


# --------------------------------------------------------------------------- helpers
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def normalize_input(x: torch.Tensor) -> torch.Tensor:
    """Per-channel standardisation of [0, 1] images (fixed constants, so hue/brightness
    changes are not undone by input statistics)."""
    m = torch.tensor(CIFAR_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(CIFAR_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s


def build_model(cfg: dict, conditioned: bool = True) -> SteerableNet:
    from .transforms import IDENTITY
    m = cfg["model"]
    names = cfg["transforms"]["names"]
    return SteerableNet(K=len(names), theta_dims=[len(IDENTITY[n]) for n in names],
                        num_classes=m.get("num_classes", 10), width=m.get("width", 64),
                        embed_dim=m.get("embed_dim", 128), control_hidden=m.get("control_hidden", 64),
                        control_type=m.get("control_type", "mlp"),
                        film_from_block=m.get("film_from_block", 0),
                        probe_hidden=m.get("probe_hidden", 0), conditioned=conditioned,
                        blocks=tuple(m.get("blocks", (2, 2, 2, 2))))


def count_params(model: nn.Module) -> Dict[str, int]:
    tot = sum(p.numel() for p in model.parameters())
    ctrl = sum(p.numel() for n, p in model.named_parameters() if "film" in n or n.startswith("control"))
    return {"total": tot, "control_and_film": ctrl}
