# Steerable Invariance Designer

One encoder `f(x; c)` whose invariances are switched at test time. Each of K = 6 image
transformations (rotation, scale, translation, hue, brightness, blur) has one control bit:
`c_k = 0` means *Ignore this change* (the embedding must not move), `c_k = 1` means
*Respond to this change* (the transformation parameter must be decodable from the embedding
pair). The control enters every residual block through FiLM, so it changes the active
representation, not a read-out. A requirements-driven Designer proposes the architecture and
training strategy, trains, verifies against acceptance thresholds and adjusts.

> Status: code, tests, designer and demo app complete; Fashion-MNIST pilot and one CIFAR-10
> seed done (numbers below). The CIFAR-10 main runs (3 seeds + baselines) are run with
> `notebooks/colab_train.ipynb`; their tables are produced by `sinv.aggregate`.

## Quick start (local, CPU or small GPU)

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; `source .venv/bin/activate` elsewhere
pip install -r requirements.txt
pytest                            # 68 tests, a few minutes on CPU
python -m designer.run --req requirements_examples/cifar_six.yaml --dry-run   # design only
python app.py --ckpt checkpoints/<run>/model.pt --results results/<run>      # demo, CPU is fine
```

## Running it

| step | command |
|---|---|
| held-out test pairs (once) | `python -m sinv.data --config configs/default.yaml` |
| train the main model | `python -m sinv.train --config configs/default.yaml --set seed=0` |
| train a baseline | `python -m sinv.train --config configs/baselines/<name>.yaml` |
| verify | `python -m sinv.evaluate --ckpt checkpoints/<run>/model.pt --out results/<run>` |
| seeds -> mean, 95% CI | `python -m sinv.aggregate --results results --out results/summary` |
| designer, end to end | `python -m designer.run --req requirements_examples/cifar_six.yaml` |
| designer, free text | `python -m designer.run --text "ignore rotation up to 30 degrees, respond to hue, 1 hour on a T4"` |
| demo | `python app.py --ckpt ... --results ...` |

Any config entry can be overridden with `--set key=value` (YAML value), e.g.
`--set train.epochs=1 --set data.train_subset=2000` for a smoke run. Training writes
`<ckpt_dir>/last.pt` atomically after every epoch and resumes from it.

**Real training runs on Colab** (`notebooks/colab_train.ipynb`, T4): it mounts Drive, keeps
checkpoints, the held-out set and results there, skips finished runs and resumes interrupted
ones. A width-64 run of 60 epochs takes about 70 min on a T4; the three main seeds take
~3.5 h, the 11 baselines ~13 h (split over sessions, or use an A100). The same notebook has a
cell that runs the designer loop.

## Method

`f(x; c)` is a CIFAR ResNet-18 (`sinv/model.py`) whose BatchNorm outputs in every residual
block are modulated by FiLM, `γ(c) ⊙ h + β(c)`, with γ, β produced from the control bits
c ∈ {0,1}^6 by a small MLP (zero-initialised, so the network starts as an ordinary ResNet).
Each minibatch sample gets its own c (from the 56 training settings) and one random
transformation k with a random parameter θ. With d the pair distance divided by the rms
distance between unrelated images in the batch, the loss is

```
L = CE(classifier(z), y)
  + λ_inv  · d²                         on pairs whose bit c_k = 0   (ignore)
  + λ_resp · relu(m · r(θ) − d)²         on pairs whose bit c_k = 1   (respond: move with θ)
  + λ_sen  · ‖g_k([z, z′, z − z′]) − θ‖²  on pairs whose bit c_k = 1   (θ linearly decodable)
  + λ_var  · VICReg variance hinge
```

with m = 0.5, r(θ) ∈ [0, 1] the normalised size of the transformation, linear heads g_k and
λ_inv = λ_resp = 5, λ_sen = λ_var = 1 (decisions 9-13). Eight control settings are never
used in training and test compositional generalisation.

**Baselines** (`configs/baselines/`, `sinv/baselines.py`): (1) `plain`, classification only,
no pair losses (no augmentation beyond flips); (2) `all_invariant`, one unconditioned model
invariant to all six; (3) `fixed_<c>`, one unconditioned model per setting, for six
representative settings including two held-out ones; (4) `subspace`, LooC-style: one
unconditioned network with an invariant head and one head per transformation, steered by
masking subspaces; (5) `no_sensitivity`, the steerable model with λ_sen = λ_resp = 0. The
comparison asks whether one FiLM-conditioned network matches dedicated models and whether
conditioning beats masking a fixed representation.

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

**Representation change.** Steering is not a read-out trick: the app and the CKA plots
compare the activations of every block under settings that differ in one bit. CKA < 1 in the
intermediate layers means the computation itself changes with the control, which a masked
or re-weighted output (baseline 4) cannot do.

## The Designer (`designer/`)

Input: a requirements YAML (`requirements_examples/`) or a sentence. Free text is parsed by
Gemini when `GEMINI_API_KEY` is set (model from `GEMINI_MODEL`), otherwise by a keyword
parser. The key is read from the environment only. Output, in `designs/<name>/`:
`config.yaml` (resolved, runnable with `sinv.train`) and `design_report.md`, one row per
decision with its reason, plus the per-round verify/fix table after training.

Rules (`designer/rules.py`): ranges and out-of-range intervals from the request; circular
mask only when a geometric transformation is present; transformations marked `ignore` or
`respond` get a fixed bit, only `switchable` ones a control; held-out settings searched to
meet the constraints of decision 6 (none if fewer than four switchable bits); width and
epochs from the GPU and hours (width 64 if at least 30 epochs fit, else 32); λ_inv doubled
for an invariance target ≥ 0.95.

Loop: train → evaluate on **validation** pairs (from the training split) → compare with the
targets → fix and continue from the last checkpoint for 25% of the main epochs at 0.3× the
learning rate, at most two extra rounds. Fixes: invariance short → λ_inv × 2; sensitivity
short → λ_sen, λ_resp × 2; interference too high → λ_inv, λ_resp × 1.5; accuracy short →
all pair weights × 0.7. The test pairs are used once, for the final report. Targets that are
still missed are listed as not met.

## Demo app (`app.py`)

Gradio, runs on CPU (~0.6 s per query). For each transformation: an Ignore/Respond switch
and a slider for its parameter. The app shows the query image and its transformed version,
the embedding distance per transformation (bars), the parameter decoded by the sensitivity
head, the top-8 neighbours of the transformed query in a 2,000-image gallery embedded under
the current setting, the measured I/S row for that setting from `results.json`, the
non-interference heatmap, and a marker when the setting is one of the 8 held out from
training. Switching a control re-embeds with the same weights; nothing is retrained.

![demo](docs/demo.gif)

`docs/demo.gif` walks through `docs/demo_script.md` with the seed-0 CIFAR-10 model: rotation
30 deg under Ignore and then Respond, hue under Ignore and Respond (the other five distances stay
at zero), and the held-out setting 001100. It is produced from the same `Explorer.query` calls the
app makes: `python tools/make_demo_gif.py --ckpt checkpoints/steerable_s0/model.pt --results results/steerable_s0`.

## First CIFAR-10 result (seed 0, local RTX 3050, 60 epochs)

One seed trained locally while the three-seed runs and baselines run on Colab; full output in
`results/steerable_s0/`. All numbers on the held-out **test** pairs, all 64 settings.

| factor | I ignored | I responded | S ignored | S responded | S_ood responded | S_ood ignored |
|---|---|---|---|---|---|---|
| rotation | 0.809 | 0.535 | 0.519 | 0.770 | 0.41 | 0.37 |
| scale | 0.841 | 0.582 | 0.807 | 0.947 | 0.93 | 0.83 |
| translation | 0.815 | 0.501 | 0.548 | 0.895 | 0.79 | 0.52 |
| hue | 0.908 | 0.301 | 0.191 | 0.623 | 0.45 | 0.10 |
| brightness | 0.943 | 0.561 | 0.901 | 0.986 | 0.99 | 0.91 |
| blur | 0.895 | 0.491 | 0.343 | 0.966 | 0.53 | 0.21 |

- **Steering works for every factor:** I drops by 0.27-0.61 when a bit is switched to
  Respond, S rises by 0.09-0.62, and accuracy is 0.914-0.923 in every setting.
- **Compositional generalisation:** the 8 held-out settings match the 56 seen ones
  (I ignored 0.869 vs 0.868, S responded 0.863 vs 0.864, accuracy 0.918 both).
- **Non-interference:** S off-diagonal max 0.048 (mean 0.009). I off-diagonal max **0.064**
  (mean 0.031), above the 0.05 target. The pattern is systematic: switching any bit to Respond
  makes the *other* factors slightly more invariant (+0.04-0.06), because I is measured
  relative to the spread of unrelated images, which grows when a factor is given room.
- **Residual information:** ignored brightness and scale stay decodable (S 0.90, 0.81); the
  embedding barely moves for them (I 0.94, 0.84) but the movement is linear in θ. Ignore
  therefore means "does not move much", not "carries no information".
- **Where the representation changes:** the projection head is not conditioned, yet CKA
  between all-Ignore and all-Respond embeddings of the same clean images is 0.29, so the
  difference is produced inside the backbone by FiLM. In linear-CKA terms the backbone
  activations change little (≥ 0.98 at every stage): the control acts on low-variance
  directions that the projection then amplifies.

## Pilot results (tinted Fashion-MNIST, RTX 3050 laptop GPU)

Width 32, 12 epochs, scored on held-out test pairs over 16 settings (8 seen, 8 held-out).
Full outputs: `results/pilot_fmnist_lam1/`, `results/pilot_fmnist_lam5/`.

| | I ignored | I responded | S ignored | S responded | acc | max off-diag M_I / M_S |
|---|---|---|---|---|---|---|
| λ = 1 | 0.877 | 0.782 | 0.881 | 0.976 | 0.916 | 0.034 / 0.32 |
| λ = 5 (default) | 0.928 | 0.695 | 0.588 | 0.971 | 0.918 | 0.037 / 0.20 |

Held-out vs seen settings (λ = 5): I ignored 0.939 vs 0.932, S responded 0.787 vs 0.833.
Interference: the largest off-diagonal effect is on sensitivity. Flipping the brightness or
scale bit lowers rotation S by 0.20 and 0.16, from 16 settings, so these are noisy estimates;
invariance interference stays below 0.04. Hue is excluded from the means (decision 15).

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
sinv/          transforms, data and held-out pairs, model (FiLM ResNet-18), losses, training,
               baselines, metrics, CKA, evaluation, plots, seed aggregation
designer/      requirements schema, LLM / keyword parsing, rule engine, run loop
configs/       default.yaml (main experiment), smoke.yaml, baselines/
requirements_examples/   two requirement files for the designer
designs/       designer outputs (dry runs of the two examples)
results/       pilot results (FMNIST); CIFAR-10 results come from the notebook
notebooks/     colab_train.ipynb
app.py         Gradio demo
docs/          tech_note.md (method, results, related work), demo_script.md, demo.gif
tools/         make_colab_bundle.py (single-file Colab notebook), make_demo_gif.py
tests/         pytest suite
```
