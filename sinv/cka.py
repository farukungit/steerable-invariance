"""Linear centred kernel alignment (Kornblith et al., 2019).

CKA(X, Y) = ||Y_c^T X_c||_F^2 / (||X_c^T X_c||_F ||Y_c^T Y_c||_F), invariant to orthogonal
transforms and isotropic scaling of either representation, 1 for identical representations.
Used to show that flipping one control bit changes intermediate activations from the
first residual block on (the control acts on the representation, not on a read-out).
"""
from __future__ import annotations

from typing import Dict

import torch


def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    X = torch.as_tensor(X).reshape(X.shape[0], -1).double()
    Y = torch.as_tensor(Y).reshape(Y.shape[0], -1).double()
    assert X.shape[0] == Y.shape[0], "CKA needs the same examples in both representations"
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    n = X.shape[0]
    if X.shape[1] + Y.shape[1] > 2 * n:      # wide activations: Gram (n x n) form is cheaper
        K, L = X @ X.T, Y @ Y.T
        hsic, nx, ny = (K * L).sum(), (K * K).sum().sqrt(), (L * L).sum().sqrt()
    else:
        hsic = (Y.T @ X).pow(2).sum()
        nx, ny = (X.T @ X).pow(2).sum().sqrt(), (Y.T @ Y).pow(2).sum().sqrt()
    if nx == 0 or ny == 0:
        return float("nan")
    return float(hsic / (nx * ny))


def layerwise_cka(feats_a: Dict[str, torch.Tensor], feats_b: Dict[str, torch.Tensor]) -> Dict[str, float]:
    return {name: linear_cka(feats_a[name], feats_b[name]) for name in feats_a if name in feats_b}
