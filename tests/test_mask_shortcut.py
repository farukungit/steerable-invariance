"""A tiny probe that sees only the four corner patches must not recover the transformation.

Control experiment: on unmasked, zero-padded rotations the same probe recovers the rotation
magnitude from the black wedges in the corners (R^2 ~ 0.9), so the test has the power to
detect the shortcut. With the circular mask it is at chance for every transformation.
"""
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor

from sinv.transforms import IDENTITY, TransformSet
from tests.conftest import smooth_images

T = TransformSet()
P = 4        # corner patch size (4x4 lies entirely outside the inscribed circle of a 32x32 image)
N, NTR = 1500, 1000


def corners(x):
    return torch.cat([x[..., :P, :P], x[..., :P, -P:], x[..., -P:, :P], x[..., -P:, -P:]],
                     dim=-1).flatten(1).numpy()


def probe_r2(feats, y):
    """Tiny non-linear probe (one hidden layer of 64), R^2 on held-out images."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = MLPRegressor((64,), max_iter=600, random_state=0).fit(feats[:NTR], y[:NTR])
    return float(r2_score(y[NTR:], m.predict(feats[NTR:]).reshape(len(feats) - NTR, -1)))


def zero_padded_rotation(x, deg):
    a = deg * torch.pi / 180
    c, s = torch.cos(a), torch.sin(a)
    A = torch.stack([torch.stack([c, -s, torch.zeros_like(c)], -1),
                     torch.stack([s, c, torch.zeros_like(c)], -1)], -2)
    grid = F.affine_grid(A, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


def test_corner_probe_cannot_read_any_transform_on_masked_images():
    x = smooth_images(N, seed=3)
    g = torch.Generator().manual_seed(0)
    for k, name in enumerate(T.names):
        th = T.sample(k, N, g)
        _, xt = T.make_pairs(x, k, th)
        f = corners(xt)
        mag = (th - torch.tensor(IDENTITY[name])).abs().numpy()   # what a border leak reveals
        for target in (th.numpy(), mag):
            r2 = probe_r2(f, target)
            assert r2 < 0.05, (name, r2)


def test_corner_probe_detects_shortcut_without_mask():
    x = smooth_images(N, seed=3)
    th = T.sample(T.index("rotation"), N, torch.Generator().manual_seed(0))
    r2 = probe_r2(corners(zero_padded_rotation(x, th[:, 0])), np.abs(th.numpy()))
    assert r2 > 0.5, r2
