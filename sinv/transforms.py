"""Parameterised image transformations, the circular mask, and pair generation.

Every op is a batched torch op that runs on the device of its input, with one parameter
vector per sample. Images are float tensors in [0, 1] of shape (B, 3, H, W) with H == W.

Conventions
-----------
rotation     theta = angle in degrees, positive = counter-clockwise on screen
scale        theta = zoom factor, > 1 enlarges the content (zoom in)
translation  theta = (dx, dy) in pixels, positive dx moves content right, dy moves it down
hue          theta = shift as a fraction of the hue circle (HSV)
brightness   theta = multiplicative factor, result clamped to [0, 1]
blur         theta = gaussian sigma in pixels (0 = identity)

Geometric transforms resample with reflection padding, and every image (original and
transformed) is multiplied by a fixed circular mask, so that neither black borders nor
corner content can reveal the transformation parameter (see tests/test_mask_shortcut.py).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

NAMES: List[str] = ["rotation", "scale", "translation", "hue", "brightness", "blur"]

DEFAULT_RANGES: Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...]]] = {
    "rotation": ((-45.0,), (45.0,)),
    "scale": ((0.75,), (1.25,)),
    "translation": ((-4.0, -4.0), (4.0, 4.0)),
    "hue": ((-0.4,), (0.4,)),
    "brightness": ((0.6,), (1.4,)),
    "blur": ((0.0,), (1.5,)),
}

DEFAULT_OOD: Dict[str, List[Tuple[float, float]]] = {
    "rotation": [(45.0, 60.0), (-60.0, -45.0)],
    "scale": [(0.65, 0.75), (1.25, 1.35)],
    "translation": [(4.0, 6.0), (-6.0, -4.0)],
    "hue": [(0.4, 0.45), (-0.45, -0.4)],
    "brightness": [(0.4, 0.6), (1.4, 1.6)],
    "blur": [(1.5, 2.0)],
}

IDENTITY: Dict[str, Tuple[float, ...]] = {
    "rotation": (0.0,),
    "scale": (1.0,),
    "translation": (0.0, 0.0),
    "hue": (0.0,),
    "brightness": (1.0,),
    "blur": (0.0,),
}

MAX_DIM = 2  # widest parameter vector (translation)


# --------------------------------------------------------------------------- mask
def circular_mask(size: int, radius: Optional[float] = None, device=None) -> torch.Tensor:
    """Hard circular mask (1, 1, size, size): 1 inside the circle, 0 outside.

    The radius is measured from the image centre to pixel centres; the default is the
    inscribed circle (size / 2), which zeros the four corners.
    """
    r = size / 2.0 if radius is None else float(radius)
    c = (size - 1) / 2.0
    yy, xx = torch.meshgrid(torch.arange(size, dtype=torch.float32),
                            torch.arange(size, dtype=torch.float32), indexing="ij")
    m = (((yy - c) ** 2 + (xx - c) ** 2) <= r * r).float()
    return m.view(1, 1, size, size).to(device) if device is not None else m.view(1, 1, size, size)


# --------------------------------------------------------------------------- geometry
def affine(x: torch.Tensor, angle_deg: torch.Tensor, scale: torch.Tensor,
           shift_px: torch.Tensor) -> torch.Tensor:
    """Rotate (CCW, degrees), zoom (scale) and translate (pixels) each image about its centre.

    Output pixel q samples the input at  p = (1/s) * R(angle)^-1 (q - t)  with reflection
    padding, which moves content by +t and rotates it counter-clockwise on screen.
    """
    B, _, H, W = x.shape
    assert H == W, "affine() assumes square images (normalised coords are isotropic)"
    a = angle_deg.float() * (math.pi / 180.0)
    cos, sin = torch.cos(a), torch.sin(a)
    inv_s = 1.0 / scale.float()
    # inverse of the screen-CCW rotation [[c, s], [-s, c]] (y axis points down)
    A = torch.stack([torch.stack([cos, -sin], -1), torch.stack([sin, cos], -1)], -2)
    A = A * inv_s[:, None, None]
    t = shift_px.float() * (2.0 / W)  # pixels -> normalised coords (align_corners=False)
    b = -(A @ t.unsqueeze(-1)).squeeze(-1)
    theta = torch.cat([A, b.unsqueeze(-1)], dim=-1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="reflection",
                         align_corners=False)


# --------------------------------------------------------------------------- colour
def rgb_to_hsv(x: torch.Tensor) -> torch.Tensor:
    r, g, b = x.unbind(1)
    maxc, _ = x.max(1)
    minc, _ = x.min(1)
    delta = maxc - minc
    s = torch.where(maxc > 0, delta / maxc.clamp_min(1e-12), torch.zeros_like(maxc))
    dc = torch.where(delta > 0, delta, torch.ones_like(delta))
    rc, gc, bc = (maxc - r) / dc, (maxc - g) / dc, (maxc - b) / dc
    h = torch.where(maxc == r, bc - gc, torch.where(maxc == g, 2.0 + rc - bc, 4.0 + gc - rc))
    h = torch.where(delta > 0, (h / 6.0) % 1.0, torch.zeros_like(h))
    return torch.stack([h, s, maxc], 1)


def hsv_to_rgb(x: torch.Tensor) -> torch.Tensor:
    h, s, v = x.unbind(1)
    i = torch.floor(h * 6.0)
    f = h * 6.0 - i
    i = i.long() % 6
    p = (v * (1.0 - s)).clamp(0, 1)
    q = (v * (1.0 - s * f)).clamp(0, 1)
    t = (v * (1.0 - s * (1.0 - f))).clamp(0, 1)
    r = torch.stack([v, q, p, p, t, v], 1)
    g = torch.stack([t, v, v, q, p, p], 1)
    b = torch.stack([p, p, t, v, v, q], 1)
    idx = i.unsqueeze(1)
    return torch.cat([r.gather(1, idx), g.gather(1, idx), b.gather(1, idx)], 1)


def hue_shift(x: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    hsv = rgb_to_hsv(x.float())
    h = (hsv[:, 0] + shift.float().view(-1, 1, 1)) % 1.0
    return hsv_to_rgb(torch.stack([h, hsv[:, 1], hsv[:, 2]], 1))


def brightness(x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    return (x.float() * factor.float().view(-1, 1, 1, 1)).clamp(0.0, 1.0)


def gaussian_blur(x: torch.Tensor, sigma: torch.Tensor, ksize: int = 9) -> torch.Tensor:
    """Separable gaussian blur with one sigma per sample and reflection padding.

    sigma -> 0 gives the identity (the kernel collapses to a delta).
    """
    B, C, H, W = x.shape
    r = ksize // 2
    xs = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    sig = sigma.float().clamp_min(1e-3).view(-1, 1)
    k = torch.exp(-(xs.view(1, -1) ** 2) / (2.0 * sig ** 2))
    k = k / k.sum(1, keepdim=True)                       # (B, ksize)
    k = k.repeat_interleave(C, dim=0)                     # (B*C, ksize)
    y = x.float().reshape(1, B * C, H, W)
    y = F.pad(y, (r, r, 0, 0), mode="reflect")
    y = F.conv2d(y, k.view(B * C, 1, 1, ksize), groups=B * C)
    y = F.pad(y, (0, 0, r, r), mode="reflect")
    y = F.conv2d(y, k.view(B * C, 1, ksize, 1), groups=B * C)
    return y.view(B, C, H, W)


# --------------------------------------------------------------------------- registry
class TransformSet:
    """The K parameterised transformations with their ranges, sampling and normalisation."""

    def __init__(self, names: Sequence[str] = NAMES,
                 ranges: Optional[Dict[str, Sequence[Sequence[float]]]] = None,
                 ood: Optional[Dict[str, Sequence[Sequence[float]]]] = None,
                 mask_radius: Optional[float] = None, blur_kernel: int = 9, size: int = 32):
        for n in names:
            if n not in IDENTITY:
                raise ValueError(f"unknown transformation '{n}'")
        self.names = list(names)
        self.K = len(self.names)
        ranges = ranges or {}
        ood = ood or {}
        self.low: Dict[str, torch.Tensor] = {}
        self.high: Dict[str, torch.Tensor] = {}
        self.ood: Dict[str, List[Tuple[float, float]]] = {}
        for n in self.names:
            lo, hi = ranges.get(n, DEFAULT_RANGES[n])
            self.low[n] = torch.tensor(lo, dtype=torch.float32)
            self.high[n] = torch.tensor(hi, dtype=torch.float32)
            if self.low[n].numel() != len(IDENTITY[n]):
                raise ValueError(f"range of '{n}' must have {len(IDENTITY[n])} dims")
            if bool((self.high[n] <= self.low[n]).any()):
                raise ValueError(f"empty range for '{n}'")
            self.ood[n] = [tuple(map(float, iv)) for iv in ood.get(n, DEFAULT_OOD[n])]
        self.size = size
        self.mask_radius = mask_radius
        self.blur_kernel = blur_kernel
        self._mask_cache: Dict[str, torch.Tensor] = {}

    @classmethod
    def from_config(cls, cfg: dict) -> "TransformSet":
        t = cfg["transforms"]
        return cls(t["names"], t.get("ranges"), t.get("ood"), t.get("mask_radius"),
                   t.get("blur_kernel", 9))

    def dim(self, k: int) -> int:
        return len(IDENTITY[self.names[k]])

    def index(self, name: str) -> int:
        return self.names.index(name)

    def mask(self, device) -> torch.Tensor:
        key = str(device)
        if key not in self._mask_cache:
            self._mask_cache[key] = circular_mask(self.size, self.mask_radius, device)
        return self._mask_cache[key]

    def apply_mask(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.mask(x.device)

    # ---- sampling -------------------------------------------------------------
    def sample(self, k: int, n: int, generator: Optional[torch.Generator] = None,
               device="cpu") -> torch.Tensor:
        """Uniform in-range parameters, shape (n, dim_k)."""
        name = self.names[k]
        u = torch.rand(n, self.dim(k), generator=generator)
        th = self.low[name] + u * (self.high[name] - self.low[name])
        return th.to(device)

    def sample_ood(self, k: int, n: int, generator: Optional[torch.Generator] = None,
                   device="cpu") -> torch.Tensor:
        """Out-of-range parameters: pick one interval per sample and dimension, then uniform."""
        ivs = torch.tensor(self.ood[self.names[k]], dtype=torch.float32)
        d = self.dim(k)
        which = torch.randint(len(ivs), (n, d), generator=generator)
        u = torch.rand(n, d, generator=generator)
        lo, hi = ivs[which, 0], ivs[which, 1]
        return (lo + u * (hi - lo)).to(device)

    def identity(self, k: int, n: int, device="cpu") -> torch.Tensor:
        return torch.tensor(IDENTITY[self.names[k]], device=device).expand(n, -1).clone()

    # ---- normalisation ----------------------------------------------------------
    def normalize(self, k: int, theta: torch.Tensor) -> torch.Tensor:
        """Map the in-range interval to [-1, 1] (out-of-range values fall outside)."""
        n = self.names[k]
        lo, hi = self.low[n].to(theta.device), self.high[n].to(theta.device)
        return 2.0 * (theta - lo) / (hi - lo) - 1.0

    def denormalize(self, k: int, theta_n: torch.Tensor) -> torch.Tensor:
        n = self.names[k]
        lo, hi = self.low[n].to(theta_n.device), self.high[n].to(theta_n.device)
        return (theta_n + 1.0) * 0.5 * (hi - lo) + lo

    def magnitude(self, k: int, theta: torch.Tensor) -> torch.Tensor:
        """How far theta is from the identity, in [0, 1] over the in-range interval
        (max over dims of |theta - id| / largest in-range |theta - id|). Shape (B,)."""
        n = self.names[k]
        idt = torch.tensor(IDENTITY[n], device=theta.device)
        lo, hi = self.low[n].to(theta.device), self.high[n].to(theta.device)
        far = torch.maximum((hi - idt).abs(), (idt - lo).abs())
        return ((theta.view(theta.shape[0], -1) - idt).abs() / far).amax(1)

    # ---- application ------------------------------------------------------------
    def apply(self, x: torch.Tensor, k: int, theta: torch.Tensor) -> torch.Tensor:
        """T_k(x, theta) on unmasked images; theta has shape (B, dim_k). No mask applied."""
        name = self.names[k]
        B = x.shape[0]
        theta = theta.to(x.device).float().view(B, -1)
        if name == "rotation":
            return affine(x, theta[:, 0], torch.ones(B, device=x.device),
                          torch.zeros(B, 2, device=x.device))
        if name == "scale":
            return affine(x, torch.zeros(B, device=x.device), theta[:, 0],
                          torch.zeros(B, 2, device=x.device))
        if name == "translation":
            return affine(x, torch.zeros(B, device=x.device), torch.ones(B, device=x.device),
                          theta[:, :2])
        if name == "hue":
            return hue_shift(x, theta[:, 0])
        if name == "brightness":
            return brightness(x, theta[:, 0])
        if name == "blur":
            return gaussian_blur(x, theta[:, 0], self.blur_kernel)
        raise ValueError(name)

    def make_pairs(self, x_raw: torch.Tensor, k: int, theta: torch.Tensor):
        """(mask(x), mask(T_k(x, theta))) from raw (unmasked) images in [0, 1]."""
        x_raw = x_raw.float()
        return self.apply_mask(x_raw), self.apply_mask(self.apply(x_raw, k, theta))

    def make_mixed_pairs(self, x_raw: torch.Tensor, ks: torch.Tensor,
                         generator: Optional[torch.Generator] = None, return_mag: bool = False):
        """One transformation per sample (index ks[i]) with freshly sampled in-range theta.

        Returns x, x', theta_norm (B, MAX_DIM, zero padded) and a dim mask (B, MAX_DIM);
        with return_mag also the magnitude in [0, 1] (see `magnitude`).
        """
        B = x_raw.shape[0]
        dev = x_raw.device
        x_raw = x_raw.float()
        xt = torch.empty_like(x_raw)
        theta_n = torch.zeros(B, MAX_DIM, device=dev)
        dmask = torch.zeros(B, MAX_DIM, device=dev)
        mag = torch.zeros(B, device=dev)
        for k in range(self.K):
            sel = (ks == k).nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            th = self.sample(k, sel.numel(), generator).to(dev)
            xt[sel] = self.apply(x_raw[sel], k, th)
            d = self.dim(k)
            theta_n[sel, :d] = self.normalize(k, th)
            dmask[sel, :d] = 1.0
            mag[sel] = self.magnitude(k, th)
        if return_mag:
            return self.apply_mask(x_raw), self.apply_mask(xt), theta_n, dmask, mag
        return self.apply_mask(x_raw), self.apply_mask(xt), theta_n, dmask


def bits_to_str(c: Sequence[float]) -> str:
    return "".join(str(int(round(float(v)))) for v in c)


def str_to_bits(s: str) -> List[float]:
    return [float(ch) for ch in s]


def all_settings(K: int) -> List[str]:
    return [format(i, f"0{K}b") for i in range(2 ** K)]
