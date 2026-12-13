"""The demo's core (no UI): a control change is one forward pass and changes the outputs."""
import os

import pytest

from tests.test_train_paths import tiny_cfg

pytestmark = pytest.mark.skipif(not os.path.isdir("data/FashionMNIST"), reason="Fashion-MNIST not downloaded")


def test_explorer_query(tmp_path):
    from app import Explorer, distance_figure, image_strip
    from sinv.train import train
    path = train(tiny_cfg(tmp_path, "steerable"), log=lambda *_: None)
    ex = Explorer(path, n_gallery=100)
    th = {"rotation": [30.0], "scale": [1.0], "translation": [0.0, 0.0], "hue": [0.1], "brightness": [1.0],
          "blur": [0.0]}
    held = sorted(ex.heldout)[0]
    q0 = ex.query(0, [0.0] * 6, th)
    q1 = ex.query(0, [float(b) for b in held], th)
    assert len(q0["neighbours"]) == 8 and len(q0["rows"]) == 6
    assert q1["heldout"] and not q0["heldout"]
    assert [r["d"] for r in q0["rows"]] != [r["d"] for r in q1["rows"]]
    assert q0["rows"][1]["d"] == 0.0                       # identity slider: no change
    assert all(r["theta_hat"] is not None for r in q0["rows"])
    distance_figure(q0["rows"])
    image_strip([q0["x"], q0["xq"]], ["a", "b"])
