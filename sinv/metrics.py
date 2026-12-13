"""Model-agnostic verification metrics on frozen embeddings (numpy in, floats out).

I_k  invariance   1 - mean ||z - z'|| / mean ||z_a - z_b||  (pairs differing only by T_k vs
                  random unrelated pairs). 1 = perfectly invariant, 0 = a transformed image
                  is as far as an unrelated one.
S_k  sensitivity  R^2 of a FRESH ridge probe predicting theta_k from [z, z', z - z'],
                  fitted on one half of the held-out pairs and scored on the other half.
                  Features are standardised, so even tiny residual differences count: an
                  embedding scores S ~ 0 only if theta is genuinely not linearly decodable.
M[j, k]          non-interference: mean change of I_k (or S_k) when only bit j flips 0 -> 1,
                  averaged over all settings of the other bits.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

DEFAULT_ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


def _np(a) -> np.ndarray:
    if hasattr(a, "detach"):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=np.float64)


# --------------------------------------------------------------------------- invariance
def invariance_score(z, zp, za, zb) -> float:
    z, zp, za, zb = map(_np, (z, zp, za, zb))
    num = np.linalg.norm(z - zp, axis=1).mean()
    den = np.linalg.norm(za - zb, axis=1).mean()
    if den <= 0:
        return float("nan")
    return float(1.0 - num / den)


# --------------------------------------------------------------------------- sensitivity
def pair_features(z, zp) -> np.ndarray:
    z, zp = _np(z), _np(zp)
    return np.concatenate([z, zp, z - zp], axis=1)


def split_indices(n: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    perm = np.random.RandomState(seed).permutation(n)
    return perm[: n // 2], perm[n // 2:]


class RidgeProbe:
    """Standardise -> RidgeCV. Fitted on frozen pair features; never sees the model's heads."""

    def __init__(self, alphas: Sequence[float] = DEFAULT_ALPHAS):
        self.alphas = tuple(alphas)

    def fit(self, X, y):
        y = _np(y)
        self.scaler = StandardScaler().fit(X)
        self.model = RidgeCV(alphas=self.alphas).fit(self.scaler.transform(X), y)
        return self

    def predict(self, X) -> np.ndarray:
        p = self.model.predict(self.scaler.transform(X))
        return p.reshape(len(X), -1)

    def r2(self, X, y) -> float:
        y = _np(y).reshape(len(X), -1)
        return float(r2_score(y, self.predict(X), multioutput="uniform_average"))


def sensitivity_score(z, zp, theta, seed: int = 0,
                      alphas: Sequence[float] = DEFAULT_ALPHAS) -> float:
    X = pair_features(z, zp)
    y = _np(theta).reshape(len(X), -1)
    tr, te = split_indices(len(X), seed)
    return RidgeProbe(alphas).fit(X[tr], y[tr]).r2(X[te], y[te])


def fit_sensitivity_probe(z, zp, theta, alphas: Sequence[float] = DEFAULT_ALPHAS) -> RidgeProbe:
    X = pair_features(z, zp)
    return RidgeProbe(alphas).fit(X, _np(theta).reshape(len(X), -1))


# --------------------------------------------------------------------------- content
def linear_probe_accuracy(feats, labels, seed: int = 0, C: float = 1.0) -> float:
    """Logistic-regression accuracy, fitted on a stratified half and scored on the other."""
    X = _np(feats)
    y = np.asarray(labels).astype(int)
    rng = np.random.RandomState(seed)
    tr, te = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        tr.append(idx[: len(idx) // 2])
        te.append(idx[len(idx) // 2:])
    tr, te = np.concatenate(tr), np.concatenate(te)
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[tr]), y[tr])
    return float((clf.predict(sc.transform(X[te])) == y[te]).mean())


# --------------------------------------------------------------------------- non-interference
def flip(setting: str, j: int, bit: str) -> str:
    return setting[:j] + bit + setting[j + 1:]


def noninterference(scores: Dict[str, Dict[str, Sequence[float]]], K: int,
                    metrics: Iterable[str] = ("I", "S")) -> Dict[str, Dict[str, np.ndarray]]:
    """M[metric]["mean"][j, k] = E_base[ metric_k(base with c_j=1) - metric_k(base with c_j=0) ].

    Only bases whose both versions are present in `scores` are used; "std" and "n" are
    the spread and count over those bases. Diagonal = intended effect of bit j on factor j,
    off-diagonal = interference.
    """
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for m in metrics:
        mean = np.full((K, K), np.nan)
        std = np.full((K, K), np.nan)
        cnt = np.zeros(K, dtype=int)
        for j in range(K):
            deltas = []
            for s in scores:
                if s[j] != "0":
                    continue
                s1 = flip(s, j, "1")
                if s1 in scores:
                    deltas.append(np.asarray(scores[s1][m], float) - np.asarray(scores[s][m], float))
            if deltas:
                d = np.stack(deltas)
                mean[j], std[j], cnt[j] = d.mean(0), d.std(0), len(d)
        out[m] = {"mean": mean, "std": std, "n": cnt}
    return out


def offdiag(M: np.ndarray) -> np.ndarray:
    return M[~np.eye(M.shape[0], dtype=bool)]


def interference_summary(M: np.ndarray) -> Dict[str, float]:
    od = np.abs(offdiag(M))
    if not np.isfinite(od).any():
        return {"mean_abs_offdiag": float("nan"), "max_abs_offdiag": float("nan"), "mean_diag": float("nan")}
    return {"mean_abs_offdiag": float(np.nanmean(od)), "max_abs_offdiag": float(np.nanmax(od)),
            "mean_diag": float(np.nanmean(np.diag(M))) if np.isfinite(np.diag(M)).any() else float("nan")}


# --------------------------------------------------------------------------- per-setting fidelity
def setting_fidelity(setting: str, I: Sequence[float], S: Sequence[float]) -> Dict[str, float]:
    """Mean I over ignored factors and mean S over responded factors for one setting."""
    ign = [i for i, b in enumerate(setting) if b == "0"]
    res = [i for i, b in enumerate(setting) if b == "1"]
    return {"I_ignored": float(np.mean([I[i] for i in ign])) if ign else float("nan"),
            "S_responded": float(np.mean([S[i] for i in res])) if res else float("nan"),
            "S_ignored": float(np.mean([S[i] for i in ign])) if ign else float("nan"),
            "I_responded": float(np.mean([I[i] for i in res])) if res else float("nan")}


# --------------------------------------------------------------------------- statistics
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
         9: 2.262, 10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042}


def t_quantile_975(df: int) -> float:
    if df in _T975:
        return _T975[df]
    keys = sorted(_T975)
    for k in keys:
        if df < k:
            return _T975[k]
    return 1.96


def mean_ci(values: Sequence[float]) -> Tuple[float, float]:
    """Mean and half-width of the 95% t-interval (half-width 0 for a single value)."""
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), 0.0
    return float(v.mean()), float(t_quantile_975(len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def bootstrap_invariance_std(z, zp, za, zb, n_boot: int = 200, seed: int = 0) -> float:
    """Sampling noise of I_k: std over bootstrap resamples of the pairs."""
    z, zp, za, zb = map(_np, (z, zp, za, zb))
    rng = np.random.RandomState(seed)
    d = np.linalg.norm(z - zp, axis=1)
    du = np.linalg.norm(za - zb, axis=1)
    vals = []
    for _ in range(n_boot):
        i = rng.randint(len(d), size=len(d))
        u = rng.randint(len(du), size=len(du))
        vals.append(1.0 - d[i].mean() / du[u].mean())
    return float(np.std(vals))


def split_sensitivity_std(z, zp, theta, n_splits: int = 5,
                          alphas: Sequence[float] = DEFAULT_ALPHAS) -> float:
    """Sampling noise of S_k: std over random probe train/test splits."""
    return float(np.std([sensitivity_score(z, zp, theta, seed=s, alphas=alphas)
                         for s in range(n_splits)]))
