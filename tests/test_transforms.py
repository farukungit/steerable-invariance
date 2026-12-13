import math
import os

import pytest
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

from sinv.transforms import (NAMES, TransformSet, affine, all_settings, bits_to_str,
                             circular_mask, gaussian_blur, hsv_to_rgb, rgb_to_hsv, str_to_bits)

T = TransformSet()


def test_identity_parameters_are_identity(imgs):
    for k in range(T.K):
        out = T.apply(imgs, k, T.identity(k, len(imgs)))
        assert torch.allclose(out, imgs, atol=1e-5), NAMES[k]


def test_hsv_round_trip(imgs):
    assert torch.allclose(hsv_to_rgb(rgb_to_hsv(imgs)), imgs, atol=1e-5)


def test_rotation_90_matches_torchvision(imgs):
    ours = T.apply(imgs, T.index("rotation"), torch.full((len(imgs), 1), 90.0))
    ref = TF.rotate(imgs, 90.0, interpolation=InterpolationMode.BILINEAR)
    m = circular_mask(32, 15.0)  # inside the circle both are exact pixel permutations
    assert torch.allclose(ours * m, ref * m, atol=1e-5)


def test_rotation_sign_is_counter_clockwise():
    x = torch.zeros(1, 3, 32, 32)
    x[..., 15:17, 24:28] = 1.0               # blob right of centre
    out = T.apply(x, T.index("rotation"), torch.tensor([[90.0]]))
    ys, xs = torch.nonzero(out[0, 0] > 0.5, as_tuple=True)
    assert ys.float().mean() < 12 and abs(xs.float().mean() - 15.5) < 1.5  # moved to the top


def test_rotation_round_trip(imgs):
    k = T.index("rotation")
    th = torch.full((len(imgs), 1), 33.0)
    back = T.apply(T.apply(imgs, k, th), k, -th)
    m = circular_mask(32, 12.0)
    assert ((back - imgs).abs() * m).max() < 0.06


@pytest.mark.parametrize("dx,dy", [(3, 0), (-4, 2), (0, -3)])
def test_translation_moves_content_by_pixels(dx, dy):
    x = torch.zeros(1, 3, 32, 32)
    x[..., 16, 16] = 1.0
    out = T.apply(x, T.index("translation"), torch.tensor([[float(dx), float(dy)]]))
    assert out[0, 0, 16 + dy, 16 + dx] == pytest.approx(1.0, abs=1e-5)
    assert out.sum() == pytest.approx(3.0, abs=1e-4)


def test_scale_zooms_in():
    c = 15.5
    yy, xx = torch.meshgrid(torch.arange(32.0), torch.arange(32.0), indexing="ij")
    ramp = (xx - c).abs() / 16.0                          # linear in |x| -> exact under bilinear
    x = ramp.expand(1, 3, 32, 32).clone()
    for s in (0.8, 1.25):
        out = T.apply(x, T.index("scale"), torch.tensor([[s]]))
        cols = [4, 8, 23, 27]                             # away from the kink at the centre
        assert torch.allclose(out[0, 0, 16, cols], ramp[16, cols] / s, atol=1e-4)


def test_hue_matches_torchvision(imgs):
    th = torch.linspace(-0.4, 0.4, len(imgs)).view(-1, 1)
    ours = T.apply(imgs, T.index("hue"), th)
    ref = torch.stack([TF.adjust_hue(im, float(t)) for im, t in zip(imgs, th[:, 0])])
    assert torch.allclose(ours, ref, atol=1e-4)


def test_hue_full_turn_is_identity(imgs):
    out = T.apply(T.apply(imgs, T.index("hue"), torch.full((len(imgs), 1), 0.3)),
                  T.index("hue"), torch.full((len(imgs), 1), 0.7))
    assert torch.allclose(out, imgs, atol=1e-4)


def test_brightness_matches_torchvision(imgs):
    th = torch.linspace(0.6, 1.4, len(imgs)).view(-1, 1)
    ours = T.apply(imgs, T.index("brightness"), th)
    ref = torch.stack([TF.adjust_brightness(im, float(t)) for im, t in zip(imgs, th[:, 0])])
    assert torch.allclose(ours, ref, atol=1e-6)


def test_blur_matches_torchvision(imgs):
    for s in (0.5, 1.0, 1.5):
        ours = gaussian_blur(imgs, torch.full((len(imgs),), s), 9)
        ref = TF.gaussian_blur(imgs, kernel_size=9, sigma=s)
        assert torch.allclose(ours, ref, atol=1e-5), s


def test_blur_monotone_in_sigma(imgs):
    k = T.index("blur")
    energy = [T.apply(imgs, k, torch.full((len(imgs), 1), s)).diff(dim=-1).abs().mean().item()
              for s in (0.0, 0.5, 1.0, 1.5)]
    assert all(a > b for a, b in zip(energy, energy[1:]))


def test_per_sample_parameters(imgs):
    x = imgs[:1].expand(4, -1, -1, -1).clone()
    for k in range(T.K):
        lo, hi = T.low[NAMES[k]], T.high[NAMES[k]]
        th = lo + torch.tensor([0.1, 0.4, 0.7, 0.95]).view(4, 1) * (hi - lo)   # well separated
        batched = T.apply(x, k, th)
        single = torch.cat([T.apply(x[i:i + 1], k, th[i:i + 1]) for i in range(4)])
        assert torch.allclose(batched, single, atol=1e-5), NAMES[k]
        assert (batched[0] - batched[1]).abs().max() > 1e-3, NAMES[k]


def test_sampling_ranges_and_normalisation():
    g = torch.Generator().manual_seed(0)
    for k, n in enumerate(T.names):
        th = T.sample(k, 2000, g)
        assert th.shape == (2000, T.dim(k))
        assert (th >= T.low[n]).all() and (th <= T.high[n]).all()
        tn = T.normalize(k, th)
        assert tn.min() >= -1 and tn.max() <= 1 and tn.min() < -0.95 and tn.max() > 0.95
        assert torch.allclose(T.denormalize(k, tn), th, atol=1e-5)
        o = T.sample_ood(k, 500, g)
        assert ((o < T.low[n] - 1e-6) | (o > T.high[n] + 1e-6)).all(), n


def test_mixed_pairs_and_mask():
    x = torch.rand(60, 3, 32, 32)
    ks = torch.arange(60) % T.K
    xa, xb, tn, dm = T.make_mixed_pairs(x, ks, torch.Generator().manual_seed(0))
    assert xa.shape == xb.shape == x.shape
    m = circular_mask(32)
    assert (xa * (1 - m)).abs().max() == 0 and (xb * (1 - m)).abs().max() == 0
    assert dm.sum(1).tolist() == [float(T.dim(int(k))) for k in ks]
    assert (tn.abs() <= 1).all()


def test_mask_geometry():
    m = circular_mask(32)
    assert m[0, 0, 0, 0] == 0 and m[0, 0, 16, 16] == 1
    assert m[0, 0, :4, :4].sum() == 0                     # 4x4 corner patches are fully masked
    assert abs(m.mean().item() - math.pi / 4) < 0.02


def test_settings_helpers():
    s = all_settings(6)
    assert len(s) == 64 and s[0] == "000000" and s[-1] == "111111"
    assert bits_to_str(str_to_bits("010011")) == "010011"


def _cuda_usable():
    # opt-in: some laptop GPUs fail intermittently inside a long CPU-heavy test session
    if os.environ.get("SINV_TEST_CUDA") != "1" or not torch.cuda.is_available():
        return False
    try:
        torch.zeros(1, device="cuda")
        return True
    except Exception:   # e.g. laptop GPUs that report CUDA but cannot create a context
        return False


@pytest.mark.skipif(not _cuda_usable(), reason="no usable CUDA device")
def test_cuda_matches_cpu(imgs):
    for k in range(T.K):
        th = T.sample(k, len(imgs), torch.Generator().manual_seed(1))
        a = T.apply(imgs, k, th)
        b = T.apply(imgs.cuda(), k, th.cuda()).cpu()
        assert torch.allclose(a, b, atol=1e-4), NAMES[k]
