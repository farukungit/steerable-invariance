"""Model and loss: shapes, identity FiLM at init, control actually steers, gradients flow."""
import torch

from sinv.losses import steerable_loss, variance_loss
from sinv.model import SteerableNet, normalize_input
from sinv.transforms import TransformSet


def tiny(conditioned=True, **kw):
    return SteerableNet(K=6, theta_dims=[1, 1, 2, 1, 1, 1], width=8, embed_dim=16,
                        control_hidden=8, conditioned=conditioned, **kw)


def test_shapes_and_features():
    m = tiny().eval()
    x = torch.rand(4, 3, 32, 32)
    z, f = m(normalize_input(x), torch.ones(6), return_feats=True)
    assert z.shape == (4, 16)
    assert set(f) == {"stem", "stage1", "stage2", "stage3", "stage4", "pooled", "z"}
    assert f["stage4"].shape[-1] == 4


def test_film_is_identity_at_init():
    torch.manual_seed(0)
    m = tiny().eval()
    x = normalize_input(torch.rand(4, 3, 32, 32))
    assert torch.allclose(m(x, torch.zeros(6)), m(x, torch.ones(6)))


def test_film_from_block_skips_early_blocks():
    m = tiny(film_from_block=3)
    assert [b.film1 is None for b in m.blocks] == [True] * 3 + [False] * 5


def test_unconditioned_has_no_control():
    m = tiny(conditioned=False).eval()
    assert m.control is None and all(b.film1 is None for b in m.blocks)
    assert m(torch.rand(2, 3, 32, 32)).shape == (2, 16)


def test_one_step_trains_control_and_heads():
    torch.manual_seed(0)
    m = tiny()
    tset = TransformSet()
    xr = torch.rand(16, 3, 32, 32)
    ks = torch.arange(16) % 6
    x, xt, th, dm = tset.make_mixed_pairs(xr, ks)
    c = torch.randint(0, 2, (16, 6)).float()
    zz = m(normalize_input(torch.cat([x, xt])), torch.cat([c, c]))
    z, zt = zz.chunk(2)
    lg = m.cls(zz)
    out = steerable_loss(m, z, zt, *lg.chunk(2), torch.randint(0, 10, (16,)), c, ks, th, dm,
                         {"cls": 1, "inv": 1, "sen": 1, "var": 1})
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    # FiLM output layers start at zero, so they get gradient through the activations
    assert m.blocks[0].film1.lin.weight.grad.abs().sum() > 0
    assert sum(h.weight.grad.abs().sum() for h in m.heads) > 0


def test_after_training_steps_control_changes_output():
    torch.manual_seed(0)
    m = tiny()
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    tset = TransformSet()
    xr = torch.rand(32, 3, 32, 32)
    for _ in range(5):
        ks = torch.randint(0, 6, (32,))
        x, xt, th, dm = tset.make_mixed_pairs(xr, ks)
        c = torch.randint(0, 2, (32, 6)).float()
        zz = m(normalize_input(torch.cat([x, xt])), torch.cat([c, c]))
        z, zt = zz.chunk(2)
        out = steerable_loss(m, z, zt, *m.cls(zz).chunk(2), torch.randint(0, 10, (32,)), c, ks, th, dm,
                             {"cls": 1, "inv": 1, "sen": 1, "var": 1})
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    m.eval()
    x = normalize_input(torch.rand(4, 3, 32, 32))
    assert not torch.allclose(m(x, torch.zeros(6)), m(x, torch.ones(6)))


def test_variance_loss_detects_collapse():
    assert variance_loss(torch.zeros(64, 8)) > 0.9
    assert variance_loss(torch.randn(4096, 8) * 3) < 1e-3
