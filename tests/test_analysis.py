"""tools/analysis.py runs end to end on a tiny untrained model and returns well-formed output."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import analysis as A  # noqa: E402
from sinv.model import SteerableNet  # noqa: E402
from sinv.transforms import TransformSet  # noqa: E402

from .conftest import smooth_images  # noqa: E402


def _setup(n=24):
    torch.manual_seed(0)
    m = SteerableNet(K=6, theta_dims=[1, 1, 2, 1, 1, 1], width=8, embed_dim=16,
                     control_hidden=8).eval()
    return A.Embedder(m, torch.device("cpu"), batch=16), TransformSet(), smooth_images(n)


def test_two_factor_shapes_and_diagonal():
    emb, tset, raw = _setup()
    res = A.two_factor(emb, tset, raw, heldout=["001100"])
    for key in ("S_b_a_ignored", "S_a_a_ignored", "S_b_both", "S_a_both", "S_a_alone"):
        M = res[key]
        assert M.shape == (6, 6)
        assert np.isnan(np.diag(M)).all() and np.isfinite(M[~np.eye(6, dtype=bool)]).all()
    assert res["summary"]["both_settings_in_heldout"] == ["001100"]


def test_response_curve_is_zero_at_identity():
    emb, tset, raw = _setup(8)
    res = A.response_curves(emb, tset, raw, steps=5, extend=0.0)
    for name in tset.names:
        v = np.asarray(res[name]["values"])
        assert v.min() >= 0 or name not in ("scale", "blur")
        assert min(res[name]["ignore"]["mean"]) >= 0
    # rotation swept over [-45, 45] in 5 steps hits 0 degrees: no movement there
    assert abs(res["rotation"]["respond"]["mean"][2]) < 1e-4


def test_retrieval_runs_and_bounds_metrics():
    import retrieval as R
    emb, tset, raw = _setup(20)
    y = torch.arange(20) % 3
    res, ex = R.run(emb, tset, raw[:14], y[:14], raw[14:], y[14:], k_top=3)
    assert set(res) == set(tset.names)
    for name in tset.names:
        for tag in ("ignore", "respond"):
            assert 0.0 <= res[name][tag]["mismatch"] <= 1.0
            assert 0.0 <= res[name][tag]["precision"] <= 1.0
        assert ex[name]["respond"].shape == (6, 3)


def test_graded_control_agrees_with_the_cross_factor_view():
    import graded_control as G
    emb, tset, raw = _setup(20)
    g = torch.Generator().manual_seed(0)
    th = {k: tset.sample(k, len(raw), g) for k in range(6)}
    y = np.arange(20) % 2
    r = G.sweep(emb, tset, raw, y, 2, (0.0, 0.5, 1.0), 0, th)
    assert len(r["I"]) == len(r["S"]) == len(r["acc"]) == 3
    assert 0.0 <= r["pairs_between"] <= 1.0
    for i, v in enumerate((0.0, 0.5, 1.0)):
        assert np.isclose(r["I"][i], G.all_invariances(emb, tset, raw, G.control(6, 2, v, 0), th)[2])


def test_cross_summary_ignores_the_turned_factor():
    import graded_control as G
    half, full = np.full((2, 2), 0.8), np.full((2, 2), 0.9)
    np.fill_diagonal(half, 0.1)                      # the turned factor itself moves a lot
    out = G.cross_summary([0.85, 0.85], half, full)
    assert np.isclose(out["max_change_half"], 0.05) and np.isclose(out["max_change_full"], 0.05)
    assert np.isclose(out["max_outside_ends"], 0.05)  # 0.80 lies below both ends


def test_halfway_point():
    import graded_control as G
    assert np.isclose(G.halfway([0, 0.5, 1], [1.0, 0.5, 0.0]), 0.5)
    assert np.isclose(G.halfway([-0.5, 0, 0.5, 1, 1.5], [9, 0.0, 0.8, 1.0, 9]), 0.3125)
    assert np.isnan(G.halfway([0, 1], [0.3, 0.3]))
