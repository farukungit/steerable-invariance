"""Datasets as uint8 tensors, and the fixed held-out evaluation set.

Images are kept as uint8 tensors (N, 3, 32, 32) and moved to the GPU in batches; all
augmentation and pair generation happens on-device (see sinv.transforms).

Held-out set (built once from the TEST split with a fixed seed, saved as .pt):
    x          uint8 (n_base, 3, 32, 32)  masked test images; the first n_pairs are the
               pair bases and the app's neighbour gallery, all n_base feed the content probe
    y          int64 labels
    index      positions in the test split
    pairs[k]   {"xt": uint8 (n_pairs, ...), "theta": float (n_pairs, dim_k)}
               xt = mask(T_k(x_raw, theta)); x is the matching masked original
    ood[k]     same, n_ood pairs with out-of-range theta (bases = first n_ood images)
    unrelated  int64 (n_unrelated, 2): random pairs of distinct bases (denominator of I_k)
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, Tuple

import torch

from .transforms import TransformSet
from .utils import add_set_arg, apply_sets, load_config


# --------------------------------------------------------------------------- raw data
def _tint_colors(n: int, seed: int) -> torch.Tensor:
    """Deterministic saturated colours, one per image (makes hue meaningful on grey data)."""
    g = torch.Generator().manual_seed(seed)
    h = torch.rand(n, generator=g)
    from .transforms import hsv_to_rgb
    hsv = torch.stack([h, torch.full_like(h, 0.8), torch.ones_like(h)], 1).view(n, 3, 1, 1)
    return hsv_to_rgb(hsv).view(n, 3)


def load_split(dataset: str, train: bool, root: str = "data") -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (uint8 images (N, 3, 32, 32), int64 labels)."""
    import torchvision

    if dataset == "cifar10":
        ds = torchvision.datasets.CIFAR10(root, train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()
        y = torch.tensor(ds.targets, dtype=torch.long)
        return x, y
    if dataset == "fmnist":
        ds = torchvision.datasets.FashionMNIST(root, train=train, download=True)
        n = len(ds.data)
        col = _tint_colors(n, seed=7 if train else 8)
        x = torch.empty(n, 3, 32, 32, dtype=torch.uint8)
        # chunked: the full float tensor (~0.7 GB) exhausts memory on small machines
        for s in range(0, n, 5000):
            g = torch.nn.functional.pad(ds.data[s:s + 5000].float() / 255.0, (2, 2, 2, 2))
            x[s:s + 5000] = (g.unsqueeze(1) * col[s:s + 5000].view(-1, 3, 1, 1) * 255.0).round().to(torch.uint8)
        return x, ds.targets.clone().long()
    raise ValueError(f"unknown dataset '{dataset}'")


def to_float(x: torch.Tensor) -> torch.Tensor:
    return x.float().div_(255.0)


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(0, 1) * 255.0).round().to(torch.uint8)


# --------------------------------------------------------------------------- held-out
@torch.no_grad()
def build_heldout(images: torch.Tensor, labels: torch.Tensor, tset: TransformSet,
                  n_base: int = 5000, n_pairs: int = 2000, n_unrelated: int = 2000,
                  n_ood: int = 1000, seed: int = 1234, chunk: int = 500) -> Dict:
    """Build the fixed held-out evaluation set from (test-split) uint8 images."""
    N = images.shape[0]
    n_base = min(n_base, N)
    n_pairs = min(n_pairs, n_base)
    n_ood = min(n_ood, n_base)
    g = torch.Generator().manual_seed(seed)
    index = torch.randperm(N, generator=g)[:n_base]
    raw = images[index]
    out: Dict = {
        "meta": {"names": tset.names, "seed": seed, "n_base": n_base, "n_pairs": n_pairs,
                 "n_ood": n_ood, "ranges": {n: (tset.low[n].tolist(), tset.high[n].tolist())
                                            for n in tset.names},
                 "ood_ranges": tset.ood, "mask_radius": tset.mask_radius, "version": 1},
        "x": torch.cat([to_uint8(tset.apply_mask(to_float(raw[i:i + chunk])))
                        for i in range(0, n_base, chunk)]),
        "y": labels[index].clone(),
        "index": index,
        "pairs": {},
        "ood": {},
    }
    for k, name in enumerate(tset.names):
        for part, n, sampler in (("pairs", n_pairs, tset.sample), ("ood", n_ood, tset.sample_ood)):
            theta = sampler(k, n, g)
            xt = []
            for i in range(0, n, chunk):
                xr = to_float(raw[i:min(i + chunk, n)])
                xt.append(to_uint8(tset.apply_mask(tset.apply(xr, k, theta[i:i + chunk]))))
            out[part][name] = {"xt": torch.cat(xt), "theta": theta}
    a = torch.randint(n_pairs, (n_unrelated,), generator=g)
    b = (a + 1 + torch.randint(n_pairs - 1, (n_unrelated,), generator=g)) % n_pairs
    out["unrelated"] = torch.stack([a, b], 1)
    return out


def save_heldout(obj: Dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(obj, path)


def load_heldout(path: str) -> Dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def ensure_heldout(cfg: dict) -> Dict:
    """Load the held-out set named in the config, building it if absent. The pairs come from
    the test split, or with `data.heldout_source: val` from the validation part of the TRAIN
    split (the designer's verify/fix loop tunes on these so the test split stays untouched)."""
    d = cfg["data"]
    path = d["heldout_path"]
    if os.path.exists(path):
        return load_heldout(path)
    tset = TransformSet.from_config(cfg)
    if d.get("heldout_source", "test") == "val":
        from .train import split_train_val
        x, y = load_split(d["dataset"], train=True, root=d.get("root", "data"))
        _, va = split_train_val(len(x), d.get("val_size", 5000), d.get("split_seed", 0))
        x, y = x[va], y[va]
    else:
        x, y = load_split(d["dataset"], train=False, root=d.get("root", "data"))
    obj = build_heldout(x, y, tset, d["n_base"], d["n_pairs"], d["n_unrelated"], d["n_ood"],
                        d.get("heldout_seed", 1234))
    save_heldout(obj, path)
    return obj


def main():
    ap = argparse.ArgumentParser(description="Build the fixed held-out pair set from the test split")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--force", action="store_true", help="rebuild even if the file exists")
    add_set_arg(ap)
    args = ap.parse_args()
    cfg = apply_sets(load_config(args.config), args.set)
    path = cfg["data"]["heldout_path"]
    if args.force and os.path.exists(path):
        os.remove(path)
    obj = ensure_heldout(cfg)
    size = os.path.getsize(path) / 2 ** 20
    print(f"held-out set: {path} ({size:.1f} MiB), bases={obj['x'].shape[0]}, "
          f"pairs/k={obj['meta']['n_pairs']}, ood/k={obj['meta']['n_ood']}")


if __name__ == "__main__":
    main()
