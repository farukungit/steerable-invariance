import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def smooth_images(n: int, seed: int = 0, size: int = 32) -> torch.Tensor:
    """Natural-ish test images: upsampled low-res colour noise in [0, 1]."""
    g = torch.Generator().manual_seed(seed)
    low = torch.rand(n, 3, 6, 6, generator=g)
    x = F.interpolate(low, size=(size, size), mode="bicubic", align_corners=False)
    return x.clamp(0, 1)


@pytest.fixture
def imgs():
    return smooth_images(16)
