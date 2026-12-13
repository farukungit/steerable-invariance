import torch

from sinv.data import _tint_colors, build_heldout, load_heldout, save_heldout, to_uint8
from sinv.evaluate import evaluate_settings
from sinv.transforms import TransformSet, circular_mask
from tests.conftest import smooth_images

T = TransformSet()


def _fake_split(n=150):
    x = to_uint8(smooth_images(n, seed=5))
    y = torch.arange(n) % 10
    return x, y


def _build(seed=11):
    x, y = _fake_split()
    return build_heldout(x, y, T, n_base=120, n_pairs=80, n_unrelated=60, n_ood=40, seed=seed, chunk=50)


def test_heldout_is_deterministic_and_well_formed(tmp_path):
    a, b = _build(), _build()
    assert torch.equal(a["x"], b["x"]) and torch.equal(a["index"], b["index"])
    m = circular_mask(32)
    assert a["x"].shape == (120, 3, 32, 32) and a["x"].dtype == torch.uint8
    assert (a["x"].float() * (1 - m)).abs().max() == 0
    for k, n in enumerate(T.names):
        p, o = a["pairs"][n], a["ood"][n]
        assert torch.equal(p["xt"], b["pairs"][n]["xt"])
        assert p["xt"].shape[0] == 80 and p["theta"].shape == (80, T.dim(k))
        assert (p["theta"] >= T.low[n]).all() and (p["theta"] <= T.high[n]).all()
        assert ((o["theta"] < T.low[n]) | (o["theta"] > T.high[n])).all()
        assert (p["xt"].float() * (1 - m)).abs().max() == 0
    u = a["unrelated"]
    assert (u[:, 0] != u[:, 1]).all() and u.max() < 80
    assert not torch.equal(_build(seed=12)["pairs"]["hue"]["theta"], a["pairs"]["hue"]["theta"])
    path = str(tmp_path / "ho.pt")
    save_heldout(a, path)
    c = load_heldout(path)
    assert torch.equal(c["pairs"]["blur"]["xt"], a["pairs"]["blur"]["xt"])


def test_tint_colours_deterministic():
    a, b = _tint_colors(20, 7), _tint_colors(20, 7)
    assert torch.equal(a, b) and a.min() >= 0 and a.max() <= 1


def test_evaluate_settings_plumbing_with_pixel_embedder():
    """A fixed pixel-statistics embedder: no control, so I/S cannot depend on c."""
    ho = _build()

    def embed(x, c):
        return torch.nn.functional.adaptive_avg_pool2d(x, 4).flatten(1)

    res = evaluate_settings(embed, ho, ["000000", "100000"], heldout=["100000"], batch_size=50, log=None,
                            noise_setting="000000")
    a, b = res["settings"]["000000"], res["settings"]["100000"]
    assert a["I"] == b["I"] and a["S"] == b["S"]
    ib = res["names"].index("brightness")
    assert a["I"][ib] < 0.9                         # pixel means move with brightness
    assert len(res["noise_floor"]["I_std"]) == 6
