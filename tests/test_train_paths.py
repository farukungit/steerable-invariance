"""Every training method runs a few steps, writes a loadable model and resumes (needs FMNIST data)."""
import json
import os

import pytest
import torch

from sinv.evaluate import model_embed_fn
from sinv.train import load_model, train
from sinv.utils import apply_sets, load_config

pytestmark = pytest.mark.skipif(not os.path.isdir("data/FashionMNIST"), reason="Fashion-MNIST not downloaded")


def tiny_cfg(tmp_path, method, **extra):
    sets = [f"train.method={method}", "train.epochs=1", "train.max_steps_per_epoch=3", "train.batch_size=32",
            "data.train_subset=200", "data.val_size=100", "train.val_n=50", "train.log_every=0",
            "model.width=8", "model.embed_dim=16", "model.control_hidden=16", "train.device=cpu",
            f"train.ckpt_dir={tmp_path.as_posix()}/{method}"] + [f"{k}={v}" for k, v in extra.items()]
    return apply_sets(load_config("configs/smoke.yaml"), sets)


@pytest.mark.parametrize("method,extra", [("steerable", {}), ("steerable", {"train.lambda_noint": 2.0}),
                                          ("plain", {}),
                                          ("fixed", {"train.fixed_setting": "'101000'"}), ("subspace", {})])
def test_method_trains_and_loads(tmp_path, method, extra):
    path = train(tiny_cfg(tmp_path, method, **extra), log=lambda *_: None)
    model, cfg = load_model(path, "cpu")
    x = torch.rand(4, 3, 32, 32)
    fn = model_embed_fn(model, method)
    with torch.no_grad():
        z0, z1 = fn(x, [0.0] * 6), fn(x, [1.0] * 6)
    assert torch.isfinite(z0).all()
    if method == "plain" or method == "fixed":
        assert torch.equal(z0, z1)                       # unconditioned: c has no effect
    if method == "subspace":
        assert z0.shape == z1.shape and not torch.equal(z0, z1)   # masked sub-embeddings differ
    hist = [json.loads(l) for l in open(os.path.join(cfg["train"]["ckpt_dir"], "history.jsonl"))]
    assert len(hist) == 1 and all(v == v for v in hist[0].values() if isinstance(v, float))


def test_resume_and_warm_start(tmp_path):
    cfg = tiny_cfg(tmp_path, "steerable")
    train(cfg, log=lambda *_: None)
    cfg2 = apply_sets(cfg, ["train.epochs=2"])
    logs = []
    train(cfg2, log=logs.append)
    assert any("resumed" in l for l in logs)
    hist = open(os.path.join(cfg["train"]["ckpt_dir"], "history.jsonl")).read().strip().splitlines()
    assert len(hist) == 2
    warm = apply_sets(cfg, [f"train.init_from={cfg['train']['ckpt_dir']}/model.pt",
                            f"train.ckpt_dir={tmp_path.as_posix()}/warm"])
    assert os.path.exists(train(warm, log=lambda *_: None))
