"""Non-interference term: the flip partner stays in the training settings, the loss is zero
when the setting change does not move the pair."""
import torch

from sinv.losses import noninterference_loss
from sinv.train import ControlSampler
from sinv.utils import load_config


def _sampler(heldout, fixed_bits=None):
    cfg = load_config("configs/default.yaml")
    cfg["controls"]["heldout"] = heldout
    if fixed_bits:
        cfg["controls"]["fixed_bits"] = fixed_bits
    return ControlSampler(cfg, 6, torch.device("cpu"))


def test_flip_partner_one_bit_never_k_never_heldout():
    torch.manual_seed(0)
    held = ["110000", "001100", "000011"]
    s = _sampler(held)
    c = s(512)
    ks = torch.randint(6, (512,))
    c2, valid = s.flip_partner(c, ks)
    diff = (c2 != c).sum(1)
    assert valid.float().mean() > 0.9
    assert (diff[valid] == 1).all() and (diff[~valid] == 0).all()
    assert (c2[torch.arange(512), ks] == c[torch.arange(512), ks]).all()
    held_rows = {tuple(int(b) for b in h) for h in held}
    assert not any(tuple(r.tolist()) in held_rows for r in c2)


def test_flip_partner_respects_fixed_bits():
    torch.manual_seed(1)
    s = _sampler([], {"hue": 1, "brightness": 0})
    c = s(256)
    c2, _ = s.flip_partner(c, torch.randint(6, (256,)))
    assert (c2[:, 3] == 1).all() and (c2[:, 4] == 0).all()


def test_noninterference_loss_zero_for_identical_and_scale_free():
    torch.manual_seed(2)
    z, zt = torch.randn(64, 16), torch.randn(64, 16)
    valid = torch.ones(32, dtype=torch.bool)
    assert noninterference_loss(z, zt, z[:32], zt[:32], valid) < 0.05
    assert noninterference_loss(z, zt, 3 * z[:32], 3 * zt[:32], valid) < 0.05
    far = noninterference_loss(z, zt, z[:32], z[:32] + 5 * (zt[:32] - z[:32]), valid)
    assert far > 1.0
