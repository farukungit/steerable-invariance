"""Metric sanity checks on synthetic embeddings with known ground truth."""
import numpy as np
import pytest
import torch

from sinv import metrics as Mx
from sinv.cka import linear_cka
from sinv.evaluate import score_setting, summarize, write_reports
from sinv.transforms import all_settings

rng = np.random.RandomState(0)


def unit(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def test_perfect_invariance_gives_I_one_and_S_zero():
    z = unit(rng.randn(2000, 128))
    th = rng.uniform(-1, 1, (2000, 1))
    perm = rng.permutation(2000)
    assert Mx.invariance_score(z, z.copy(), z, z[perm]) == 1.0
    assert Mx.sensitivity_score(z, z.copy(), th) < 0.05


def test_perfect_sensitivity_gives_S_one():
    z = unit(rng.randn(2000, 128))
    th = rng.uniform(-1, 1, (2000, 2))
    W = rng.randn(2, 128) * 0.1
    zp = z + th @ W
    assert Mx.sensitivity_score(z, zp, th) > 0.99
    assert Mx.invariance_score(z, zp, z, z[rng.permutation(2000)]) < 1.0


def test_unrelated_pairs_give_I_zero_and_S_zero():
    z = unit(rng.randn(4000, 64))
    a, b = z[:2000], z[2000:]
    th = rng.uniform(-1, 1, (2000, 1))
    assert abs(Mx.invariance_score(a, b, a, b[rng.permutation(2000)])) < 0.03
    assert Mx.sensitivity_score(a, b, th) < 0.05


def test_nonlinear_but_present_information_is_partly_found():
    z = unit(rng.randn(2000, 32))
    th = rng.uniform(-1, 1, (2000, 1))
    zp = z.copy()
    zp[:, 0] += np.sin(1.5 * th[:, 0])   # monotone on [-1, 1]
    assert Mx.sensitivity_score(z, zp, th) > 0.9


def test_linear_probe_accuracy():
    y = np.repeat(np.arange(10), 100)
    centres = rng.randn(10, 16) * 3
    assert Mx.linear_probe_accuracy(centres[y] + rng.randn(1000, 16), y) > 0.9
    assert Mx.linear_probe_accuracy(rng.randn(1000, 16), y) < 0.2


def _scores(fn):
    return {s: {"I": [fn(s, k)[0] for k in range(6)], "S": [fn(s, k)[1] for k in range(6)]}
            for s in all_settings(6)}


def test_noninterference_factorised_vs_entangled():
    fact = _scores(lambda s, k: (1 - 0.6 * int(s[k]), 0.9 * int(s[k])))
    ni = Mx.noninterference(fact, 6)
    assert np.allclose(np.diag(ni["I"]["mean"]), -0.6) and np.allclose(np.diag(ni["S"]["mean"]), 0.9)
    assert np.abs(Mx.offdiag(ni["I"]["mean"])).max() == 0
    assert np.abs(Mx.offdiag(ni["S"]["mean"])).max() == 0
    assert (ni["I"]["n"] == 32).all()
    # entangled: responding to factor k+1 also destroys invariance to factor k
    ent = _scores(lambda s, k: (1 - 0.6 * int(s[k]) - 0.3 * int(s[(k + 1) % 6]), 0.9 * int(s[k])))
    M = Mx.noninterference(ent, 6)["I"]["mean"]
    for j in range(6):
        assert M[j, (j - 1) % 6] == pytest.approx(-0.3)
    assert Mx.interference_summary(M)["max_abs_offdiag"] == pytest.approx(0.3)


def test_mean_ci():
    m, h = Mx.mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and h == pytest.approx(4.303 / np.sqrt(3), rel=1e-3)
    assert Mx.mean_ci([0.5]) == (0.5, 0.0)


# ---------------------------------------------------------------- end-to-end on an oracle
def _oracle_heldout(n_base=600, n_pairs=400, n_ood=200, K=6):
    names = ["rotation", "scale", "translation", "hue", "brightness", "blur"][:K]
    dims = {"translation": 2}
    g = torch.Generator().manual_seed(0)
    ho = {"meta": {"names": names}, "y": torch.randint(10, (n_base,), generator=g),
          "pairs": {}, "ood": {},
          "unrelated": torch.stack([torch.arange(n_pairs), (torch.arange(n_pairs) + 7) % n_pairs], 1)}
    for n in names:
        d = dims.get(n, 1)
        ho["pairs"][n] = {"theta": torch.rand(n_pairs, d, generator=g) * 2 - 1}
        ho["ood"][n] = {"theta": torch.rand(n_ood, d, generator=g) * 0.5 + 1}
    return ho


def _oracle_embed(ho, setting, D=64):
    """Ideal steerable model: content from the label, factor k written iff c_k = 1."""
    r = np.random.RandomState(1)
    centres = r.randn(10, D) * 2
    W = {n: r.randn(2, D) * 0.5 for n in ho["meta"]["names"]}
    zb = centres[ho["y"].numpy()] + r.randn(len(ho["y"]), D)
    emb = {"base": zb, "pairs": {}, "ood": {}}
    for k, n in enumerate(ho["meta"]["names"]):
        for part in ("pairs", "ood"):
            th = ho[part][n]["theta"].numpy()
            z = zb[: len(th)]
            emb[part][n] = z + (th @ W[n][: th.shape[1]] if setting[k] == "1" else 0.0)
    return emb


def test_full_suite_on_oracle(tmp_path):
    ho = _oracle_heldout()
    held = ["001100", "011101", "000011", "111000", "100101", "101011", "010110", "110010"]
    per = {s: score_setting(_oracle_embed(ho, s), ho) for s in all_settings(6)}
    summ = summarize(per, ho["meta"]["names"], held)
    for n, p in summ["per_factor"].items():
        assert p["I_ignore"] == pytest.approx(1.0) and p["I_respond"] < 0.95, n
        assert p["S_respond"] > 0.97 and p["S_ignore"] < 0.05, n
        assert p["S_ood_respond"] > 0.9, n           # information present out of range
    for m in ("I", "S"):
        assert summ["noninterference"][m]["max_abs_offdiag"] < 0.03, m
    assert summ["accuracy"]["min"] > 0.9
    c = summ["compositional"]
    assert c["seen"]["n"] == 56 and c["heldout"]["n"] == 8
    res = {"names": ho["meta"]["names"], "heldout_settings": held, "settings": per, "summary": summ}
    write_reports(res, str(tmp_path))
    for f in ("results.json", "results.md", "noninterference.png", "fidelity.png"):
        assert (tmp_path / f).stat().st_size > 0


# ---------------------------------------------------------------- CKA
def test_cka_properties():
    X = torch.randn(300, 40, dtype=torch.float64)
    Q, _ = torch.linalg.qr(torch.randn(40, 40, dtype=torch.float64))
    assert linear_cka(X, X) == pytest.approx(1.0)
    assert linear_cka(X, 3.0 * X @ Q + 5.0) == pytest.approx(1.0)
    assert linear_cka(X, torch.randn(300, 40, dtype=torch.float64)) < 0.25
    wide_a, wide_b = torch.randn(50, 4, 8, 8), torch.randn(50, 4, 8, 8)   # Gram path
    narrow = linear_cka(wide_a.flatten(1)[:, :20], wide_b.flatten(1)[:, :20])
    assert 0 <= linear_cka(wide_a, wide_b) <= 1 and 0 <= narrow <= 1
    assert linear_cka(wide_a, wide_a) == pytest.approx(1.0)
