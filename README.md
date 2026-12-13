# Steerable Invariance Designer

One encoder `f(x; c)` whose invariances are switched at test time. Each of K = 6 image
transformations (rotation, scale, translation, hue, brightness, blur) has one control bit:
`c_k = 0` means *Ignore this change* (the embedding must not move), `c_k = 1` means
*Respond to this change* (the transformation parameter must be decodable from the embedding
pair). The control enters every residual block through FiLM, so it changes the active
representation, not a read-out. A requirements-driven Designer proposes the architecture and
training strategy, trains, verifies against acceptance thresholds and adjusts.

> Status: work in progress (milestone M1: transforms, held-out pairs, verification suite).

## Quick start (local, CPU or small GPU)

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; `source .venv/bin/activate` elsewhere
pip install -r requirements.txt
pytest                            # unit tests, about a minute on CPU
python -m sinv.data --config configs/default.yaml   # builds the held-out CIFAR-10 test pairs
```

## Verification protocol (implemented in `sinv/metrics.py`, `sinv/evaluate.py`)

All numbers are computed on a fixed held-out set built from the CIFAR-10 **test** split
(seeded, saved as `.pt`): 2,000 single-factor pairs per transformation, 1,000 out-of-range
pairs per transformation, 2,000 random unrelated pairs and 5,000 masked test images for the
content probe.

| quantity | definition |
|---|---|
| invariance I_k(c) | 1 - mean ‖z − z′‖ / mean ‖z_a − z_b‖ (transformed vs unrelated pairs) |
| sensitivity S_k(c) | R² of a fresh ridge probe predicting θ_k from [z, z′, z − z′], fitted on one half of the pairs, scored on the other; features standardised |
| non-interference M[j,k] | mean change of I_k (and S_k) when only bit j flips 0 → 1, averaged over the 32 settings of the other bits |
| content | logistic-regression probe accuracy per setting (stratified 50/50 split) |
| compositional generalisation | all of the above on 8 control settings never used in training vs the 56 seen ones |
| representation change | layer-wise linear CKA between activations under settings that differ in one bit |

## Design decisions

1. **Circular mask on every image + reflection padding.** Rotation, scale and translation
   would otherwise be readable from black corners. A unit test (`tests/test_mask_shortcut.py`)
   trains a small MLP on the four 4×4 corner patches. On unmasked zero-padded rotations it
   recovers |θ| with R² ≈ 0.89. On masked images R² < 0.05 for θ and |θ| for all six
   transformations. A linear probe is not enough as the positive control: the corners turn
   black for any |θ| ≳ 5°, so the cue carries magnitude but not sign.
2. **Transforms are batched torch ops on the GPU**, one parameter per sample
   (`affine_grid/grid_sample`, an HSV round trip, a separable per-sample Gaussian). They are
   checked against torchvision's reference implementations in the tests.
3. **Fashion-MNIST is tinted with a fixed random colour per image** for smoke tests, so that
   hue is a meaningful transformation there too.
4. **Sensitivity probe features are standardised.** This makes S_k a strict test of
   invariance as well: a model whose embedding moves only a little but in a θ-dependent way
   still gets a high S_k. I_k and S_k therefore answer different questions (how far vs.
   how informative), and the report shows both.
5. **Out-of-range sensitivity is reported two ways:** S_ood uses a fresh probe on the
   out-of-range pairs (is θ still decodable?), and `extrap_err` is the mean absolute error of
   the in-range probe on out-of-range pairs, divided by the width of the training range (does
   the readout extrapolate?). R² is not used for extrapolation: with a narrow one-sided
   interval (blur σ ∈ [1.5, 2.0]) its denominator is tiny, and a raw-pixel reference gave
   R² = −15 although the error itself was moderate.
6. **Held-out control settings** (`configs/default.yaml`): 8 of 64, Hamming weight 2–4, each
   bit set in exactly 4 of them, every pair of bits seen in all four joint values, no two
   held-out settings one bit apart. All-Ignore and all-Respond stay in training because they
   are the reference points for the baselines.
7. **Pinned versions** for everything except torch/torchvision, which are given as ranges so
   that Colab keeps its preinstalled CUDA build (tested locally with torch 2.14.1 and
   torchvision 0.29.1).
8. **No base crop augmentation by default** (horizontal flip only): random crops are a
   translation and would push translation invariance regardless of the control bit.

## Repository layout

```
sinv/        transforms, data, metrics, evaluation, CKA, plots (model and training follow)
configs/     default.yaml (main experiment)
tests/       pytest suite
```
