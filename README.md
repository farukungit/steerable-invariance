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

9. **The planned loss has a degenerate solution; a respond hinge fixes it.** With only
   "pull ignored pairs together" plus "predict θ when the bit is 1", one c-independent
   embedding satisfies both: pair distances small but θ still linearly decodable. In a CPU
   pilot (FMNIST, 5 epochs) I and S were identical for c = 0 and c = 1 (gap ≤ 0.015) and the
   FiLM scales for the two settings differed by ~0.04; λ_inv = 10 destabilised training
   (accuracy 0.1–0.2) without separating them. Two additions were tested: (A) a hinge on
   responded pairs, relu(m·r(θ) − d)², asking the embedding to move by at least a margin
   m = 0.5 times the normalised magnitude r(θ) ∈ [0, 1] of the transformation; (B) A plus a
   linear adversary that tries to read θ from ignored pairs. On the GPU pilot below, A
   separates the two modes; B gave no extra gain on CPU and costs a second head per factor,
   so it is implemented (`train.lambda_adv`) but off.
10. **Loss weights from a pilot, not from the test set.** Fashion-MNIST (tinted), width 32,
    12 epochs, RTX 3050 laptop GPU, scored on held-out pairs over 16 settings (8 seen,
    8 held-out); λ_inv = λ_resp:

    | | I ignored | I responded | S ignored | S responded | acc | max off-diag M_I / M_S |
    |---|---|---|---|---|---|---|
    | λ = 1 | 0.877 | 0.782 | 0.881 | 0.976 | 0.916 | 0.034 / 0.32 |
    | λ = 5 | 0.928 | 0.695 | 0.588 | 0.971 | 0.918 | 0.037 / 0.20 |

    Means over all (setting, factor) cells with that bit value, hue excluded (see 15).
    λ = 5 widens the ignore/respond gap from 0.10 to 0.23 in I and from 0.10 to 0.38 in S
    at no accuracy cost, and held-out settings behave like seen ones (S responded 0.79 vs
    0.83, I ignored 0.94 vs 0.93), so it is the default. Ignored factors stay partly
    decodable (S 0.59): the representation is not fully invariant, and the report says so. The Designer's verify/fix loop can change it per
    request, on validation pairs only.
11. **Scale-free distances in the loss.** Pair distances are divided by the (stop-gradient)
    rms distance between unrelated images in the batch, so "small" and "large" are relative
    to how far apart different images are. Without this the network can satisfy the
    invariance term by shrinking the whole embedding; a VICReg-style variance hinge guards
    the same failure from the other side.
12. **Validation split from TRAIN.** 5,000 training images are held back
    (`data.val_size`); per-epoch monitoring and the Designer's verify/fix loop use pairs built
    from them. The test split is touched once per final model.
13. **Linear sensitivity heads.** The training heads g_k are linear, the same function class
    as the ridge probe that measures S_k, so the training objective and the metric agree.
14. **Per-sample controls.** Each sample in a batch gets its own c drawn from the 56 training
    settings, and one random transformation k; FiLM sees all settings in every step.
15. **Known limitation: hue sensitivity is not linearly decodable on tinted FMNIST.** S_hue
    stays ≈ −0.08 for both bit values, although I_hue drops from 0.97 to 0.60 when the bit
    is 1 (the embedding moves, but not linearly in θ). The tint hue is uniform on the
    circle, so θ is an angular difference whose relation to the endpoint features wraps
    around; a linear read-out cannot represent it. CIFAR-10 hues are concentrated (sky,
    foliage), which the main run will show; the report gives S_hue as measured.

## Repository layout

```
sinv/        transforms, data, metrics, evaluation, CKA, plots (model and training follow)
configs/     default.yaml (main experiment)
tests/       pytest suite
```
