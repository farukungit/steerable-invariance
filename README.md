# Steerable Invariance Designer

[![tests](https://github.com/farukungit/steerable-invariance/actions/workflows/tests.yml/badge.svg)](https://github.com/farukungit/steerable-invariance/actions/workflows/tests.yml)

One encoder `f(x; c)` whose invariances are switched at test time. Each of K = 6 image
transformations (rotation, scale, translation, hue, brightness, blur) has one control bit:
`c_k = 0` means *Ignore this change* (the embedding must not move), `c_k = 1` means
*Respond to this change* (the transformation parameter must be decodable from the embedding
pair). The control enters every residual block through FiLM, so it changes the active
representation, not a read-out. A requirements-driven Designer proposes the architecture and
training strategy, trains, verifies against acceptance thresholds and adjusts.

[![Demo: click for the full video](docs/demo.gif)](docs/demo.mp4)

**Demo video (1:53):** [`docs/demo.mp4`](docs/demo.mp4). The app in use, the Designer dry run
and the results.

> Status: complete. CIFAR-10 main model over 3 seeds, 11 baselines and one Designer run
> (Colab A100, `notebooks/colab_train.ipynb`), plus a local seed and an adversary ablation
> (RTX 3050). Tables below; raw outputs in `results/colab/` and `results/`.

**Added after submission** ([Further analysis](#further-analysis-mixed-transformations-response-curves-retrieval-graded-control)):
- Two transformations at once. An ignored nuisance costs the responded factor little (probe R²
  0.84 → 0.82), and what is left of the ignored factor halves once a responded one changes too
  (0.50 → 0.25).
- Response curves over each parameter, inside and beyond the training range.
- Steerable retrieval. One index, one control vector per query: with a factor's bit set, the
  top-10 neighbours' parameter mismatch drops from chance (≈0.30) to 0.09-0.21, and class
  precision holds at 0.80-0.87.
- Graded control. Trained on 0/1 only, each bit also works as a dial: at 0.5 a factor has
  85-98% of its gain in probe R² but only 26-49% of its loss of invariance.

## Quick start (local, CPU or small GPU)

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; `source .venv/bin/activate` elsewhere
pip install -r requirements.txt
pytest                            # 80 tests, a few minutes on CPU
python -m designer.run --req requirements_examples/cifar_six.yaml --dry-run   # design only

# demo with the trained seed-0 model (24 MB, from the v1.0 release; no training needed)
mkdir -p checkpoints/steerable_s0
curl -L -o checkpoints/steerable_s0/model.pt \
  https://github.com/farukungit/steerable-invariance/releases/download/v1.0/steerable_s0.pt
python app.py --ckpt checkpoints/steerable_s0/model.pt --results results/steerable_s0
```

If the repository is not public, `curl` cannot fetch the file; use the GitHub CLI instead:
`gh release download v1.0 -p steerable_s0.pt -O checkpoints/steerable_s0/model.pt`.
The first launch downloads CIFAR-10 (~170 MB) into `data/` and builds the fixed held-out pair
set once (`data/heldout_cifar10.pt`); later launches reuse both. The app runs on CPU and opens at
http://127.0.0.1:7860. A recording of it is in [`docs/demo.mp4`](docs/demo.mp4).

Everything else can be inspected without running anything: per-run numbers and plots are in
`results/` (Colab runs in `results/colab/`, cross-seed table in `results/colab/summary/`), the
method and results in `docs/tech_note.md`, and the Designer's outputs in `designs/`.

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
short → λ_sen, λ_resp × 2; interference too high → turn on the non-interference term
(λ_noint = 10, then × 2; decision 17); accuracy short → all pair weights × 0.7. After the
last round the loop keeps the **best** round, not the last: fewest failed validation
targets, then the smallest summed relative miss (`rules.best_round`). The test pairs are
used once, for the final report, on the kept round. Targets that are still missed are
listed as not met.

**Example run: `colour_photometric`** (local RTX 3050, ~1 h 15 min; report in
`designs/colour_photometric/design_report.md`, test-split verification in
`results/colour_photometric/`). Request: hue always respond, brightness always ignore,
rotation / translation / blur switchable; targets I_ign ≥ 0.85, S_rsp ≥ 0.5,
max interference ≤ 0.05, accuracy ≥ 0.8.

| round | λ_inv = λ_resp | I_ignore | S_respond | max interference | acc |
|---|---|---|---|---|---|
| 0 (60 ep) | 5 | 0.896 | 0.700 | 0.186 | 0.889 |
| 1 (+15 ep) | 7.5 | 0.899 | 0.697 | 0.218 | 0.895 |
| 2 (+15 ep) | 11.25 | 0.902 | 0.697 | 0.266 | 0.894 |
| test split | | 0.903 | 0.741 | M_I 0.239 / M_S 0.121 | 0.888 |

Three of four targets are met; interference is not, and the report says so. The excess is
almost entirely one entry: I of the always-respond hue factor rises from 0.21 to 0.47-0.57
when translation or rotation is switched to respond, while S_hue stays at 0.62-0.64. Hue
information is unchanged; what changes is hue's distance relative to the unrelated-pair
distance, which grows when more factors spread the embedding. The per-bit loss terms do not
constrain that ratio, so raising them (the old fix rule) made it worse, and the loop then
kept the last, worst round. Both are fixed: the fix for interference is now a term on the
cross-setting quantity itself, and the loop keeps the best round (decision 17).

**Same request with the non-interference term.** To isolate the term, the request was run
twice with one fixed design: no fix rounds, which leaves room for width 64 and 38 epochs
in the 1 h budget. The only difference between the two runs is λ_noint
(`designs/cp_noint0/`, `designs/cp_noint10/`, test verification in `results/cp_noint*/`):

| run | I_ignore | S_respond | max interference (val) | test M_I / M_S | mean diagonal I / S | acc (test) |
|---|---|---|---|---|---|---|
| round 0 above (width 32, 60 ep) | 0.896 | 0.700 | 0.186 | 0.239 / 0.121 | −0.307 / +0.456 | 0.888 |
| width 64, 38 ep, λ_noint = 0 | 0.911 | 0.729 | 0.167 | 0.153 / 0.059 | −0.219 / +0.474 | 0.906 |
| width 64, 38 ep, λ_noint = 10 | 0.924 | 0.735 | 0.107 | 0.072 / 0.049 | −0.165 / +0.367 | 0.908 |

With the design held fixed, the term halves invariance interference on test (0.153 →
0.072) and leaves accuracy unchanged. The gain in accuracy over the first run comes from
the larger width, not from the term. The remaining miss against the 0.05 target is still
I_hue (0.56 → 0.70 across settings). The term has two costs. First, a smaller
ignore/respond contrast: the mean diagonal falls from −0.22 to −0.17 in I and from +0.47
to +0.37 in S, although S still separates clearly (0.45 → 0.86 for translation, 0.42 →
0.96 for blur). Second, epochs are 1.5× slower (79 s vs 54 s on the RTX 3050).

On the full main configuration (width 64, 60 epochs, seed 0, Colab A100) the term changes
little, because interference is already low there: max off-diagonal M_I goes from 0.062 to
0.052 and M_S from 0.039 to 0.068, with mean |off-diagonal| almost unchanged (I 0.029 →
0.027, S 0.013 → 0.012) and accuracy 0.911 → 0.906 (`results/colab/steerable_s0/` vs
`results/colab/steerable_noint_s0/`). The term pays off on smaller or shorter runs like the
designer's; it is off by default and the designer turns it on only when val interference
misses the target. Only seed 0 was run with the term at full scale.

## Demo app (`app.py`)

Gradio, runs on CPU (~0.6 s per query). For each transformation: an Ignore/Respond switch
and a slider for its parameter. The app shows the query image and its transformed version,
the embedding distance per transformation (bars), the parameter decoded by the sensitivity
head, the top-8 neighbours of the transformed query in a gallery of test images (`--gallery`,
1,000 by default) embedded under the current setting, the measured I/S row for that setting from `results.json`, the
non-interference heatmap, and a marker when the setting is one of the 8 held out from
training. Switching a control re-embeds with the same weights; nothing is retrained.

The decoded parameter uses the same pair features as training, `[z, z', z - z']` divided by the
unrelated-pair distance of a batch with mixed settings; a single setting's distance is about
2.6x smaller and would inflate the readout. Decoded values have the right sign and order of
magnitude but tend to be shrunk toward zero: over ten query images, 30 deg of rotation read
back as 16-35 deg for eight of them and 3-9 deg for two. The first query under a new setting
embeds the gallery (a few seconds on CPU); later queries under that setting are cached.

**Video:** [`docs/demo.mp4`](docs/demo.mp4) (1:53, 1080p): the app in use, the designer dry run,
and the main results.

![demo](docs/demo.gif)

`docs/demo.gif` walks through `docs/demo_script.md` with the seed-0 CIFAR-10 model: rotation
30 deg under Ignore and then Respond, hue under Ignore and Respond (the other five distances stay
at zero), and the held-out setting 001100. It is produced from the same `Explorer.query` calls the
app makes: `python tools/make_demo_gif.py --ckpt checkpoints/steerable_s0/model.pt --results results/steerable_s0`.

## CIFAR-10 results (3 seeds + baselines, Colab A100, 60 epochs)

All numbers on the held-out **test** pairs (5,000 base images), all 64 settings for the
steerable model; mean ± 95% CI over seeds 0-2. Columns marked (hi) should be high, (lo) low.
Generated by `python -m sinv.aggregate`; source `results/colab/summary/summary.md`.

| method | seeds | I_ign (hi) | S_rsp (hi) | S_ign (lo) | I_rsp (lo) | acc | max off-diag M_I | max off-diag M_S | held-out c: I_ign / S_rsp |
|---|---|---|---|---|---|---|---|---|---|
| steerable | 3 | 0.869 +- 0.003 | 0.859 +- 0.005 | 0.574 +- 0.026 | 0.487 +- 0.026 | 0.913 +- 0.004 | 0.066 +- 0.010 | 0.039 +- 0.019 | 0.870 +- 0.003 / 0.857 +- 0.004 |
| all_invariant | 1 | 0.918 | 0.245 | 0.245 | 0.918 | 0.873 | 0.000 | 0.000 | 0.919 / 0.250 |
| fixed_000011 | 1 | 0.823 | 0.453 | 0.453 | 0.823 | 0.916 | 0.000 | 0.000 | 0.824 / 0.455 |
| fixed_001100 | 1 | 0.799 | 0.399 | 0.399 | 0.799 | 0.923 | 0.000 | 0.000 | 0.798 / 0.411 |
| fixed_010000 | 1 | 0.868 | 0.354 | 0.354 | 0.868 | 0.905 | 0.000 | 0.000 | 0.870 / 0.351 |
| fixed_100000 | 1 | 0.865 | 0.304 | 0.304 | 0.865 | 0.901 | 0.000 | 0.000 | 0.866 / 0.300 |
| fixed_110010 | 1 | 0.793 | 0.521 | 0.521 | 0.793 | 0.918 | 0.000 | 0.000 | 0.791 / 0.513 |
| fixed_111000 | 1 | 0.785 | 0.587 | 0.587 | 0.785 | 0.896 | 0.000 | 0.000 | 0.789 / 0.573 |
| fixed_111111 | 1 | 0.433 | 0.864 | 0.864 | 0.433 | 0.914 | 0.000 | 0.000 | 0.440 / 0.863 |
| no_sensitivity | 1 | 0.897 | 0.092 | 0.091 | 0.896 | 0.920 | 0.005 | 0.027 | 0.898 / 0.092 |
| plain | 1 | 0.745 | 0.364 | 0.364 | 0.745 | 0.880 | 0.000 | 0.000 | 0.748 / 0.368 |
| subspace | 1 | 0.916 | 0.870 | 0.183 | 0.791 | 0.910 | 0.020 | 0.342 | 0.917 / 0.868 |

Per factor, steerable model, mean ± sd over the 3 seeds:

| factor | I ignored | I responded | S ignored | S responded |
|---|---|---|---|---|
| rotation | 0.810 ± 0.003 | 0.518 ± 0.018 | 0.405 ± 0.035 | 0.758 ± 0.014 |
| scale | 0.841 ± 0.001 | 0.599 ± 0.016 | 0.794 ± 0.014 | 0.944 ± 0.001 |
| translation | 0.818 ± 0.002 | 0.513 ± 0.021 | 0.545 ± 0.027 | 0.899 ± 0.001 |
| hue | 0.908 ± 0.001 | 0.327 ± 0.026 | 0.161 ± 0.016 | 0.599 ± 0.005 |
| brightness | 0.942 ± 0.000 | 0.559 ± 0.009 | 0.844 ± 0.027 | 0.986 ± 0.001 |
| blur | 0.900 ± 0.001 | 0.542 ± 0.018 | 0.709 ± 0.037 | 0.967 ± 0.001 |

The single steerable model against one dedicated model per setting, each scored at that
model's own setting:

| c | model | I_ign (hi) | S_rsp (hi) | S_ign (lo) | acc |
|---|---|---|---|---|---|
| 000011 | per-setting | 0.917 | 0.979 | 0.189 | 0.916 |
| 000011 | steerable | 0.852 +- 0.010 | 0.976 +- 0.003 | 0.506 +- 0.043 | 0.914 +- 0.007 |
| 001100 | per-setting | 0.923 | 0.827 | 0.186 | 0.923 |
| 001100 | steerable | 0.868 +- 0.008 | 0.750 +- 0.006 | 0.666 +- 0.055 | 0.910 +- 0.004 |
| 010000 | per-setting | 0.921 | 0.978 | 0.230 | 0.905 |
| 010000 | steerable | 0.867 +- 0.002 | 0.938 +- 0.004 | 0.559 +- 0.031 | 0.916 +- 0.009 |
| 100000 | per-setting | 0.935 | 0.869 | 0.190 | 0.901 |
| 100000 | steerable | 0.884 +- 0.002 | 0.752 +- 0.038 | 0.605 +- 0.054 | 0.915 +- 0.010 |
| 110010 | per-setting | 0.931 | 0.931 | 0.112 | 0.918 |
| 110010 | steerable | 0.875 +- 0.002 | 0.894 +- 0.010 | 0.474 +- 0.032 | 0.914 +- 0.008 |
| 111000 | per-setting | 0.945 | 0.911 | 0.263 | 0.896 |
| 111000 | steerable | 0.908 +- 0.004 | 0.865 +- 0.011 | 0.564 +- 0.063 | 0.913 +- 0.009 |
| 111111 | per-setting | - | 0.864 | - | 0.914 |
| 111111 | steerable | - | 0.860 +- 0.002 | - | 0.914 +- 0.003 |

- **One network, both behaviours.** The steerable model reaches I_ign 0.869 and S_rsp 0.859
  at once. The fixed models trade one for the other along a line set by their bits
  (`all_invariant` I 0.918 / S 0.245, `fixed_111111` I 0.433 / S 0.864). Steering costs
  about 0.05 of invariance against the all-invariant model and nothing in sensitivity against
  the all-respond model, at the same accuracy (0.913 vs 0.914; `all_invariant` 0.873).
- **Against per-setting specialists:** at their own setting the specialists are 0.04-0.06
  more invariant and equally or more sensitive (largest gap: rotation-only, S_rsp 0.752 vs
  0.869). The clear difference is residual information: ignored factors stay decodable in
  the steerable model (S_ign 0.47-0.67) and much less so in the specialists (0.11-0.26).
  "Ignore" in a shared network means "the embedding moves little", not "θ is gone".
- **Compositional generalisation holds:** held-out settings 0.870 / 0.857 vs 0.869 / 0.859
  over all settings, across all three seeds.
- **Sensitivity needs its own term.** `no_sensitivity` (λ_sen = λ_resp = 0) is invariant
  everywhere (I 0.897) and decodes nothing (S 0.09): without the respond terms the control
  bits are ignored.
- **Conditioning vs masking.** The LooC-style `subspace` baseline scores higher on the
  headline cells (I_ign 0.916, S_rsp 0.870, S_ign 0.183) because each factor owns a head and
  "Ignore" just drops it. It pays in non-interference: max off-diagonal M_S 0.342 against
  0.039 for the steerable model, i.e. switching one subspace changes how well other factors
  can be read. The steerable model changes the representation itself, inside the backbone
  (CKA below), and its bits act independently.
- **Non-interference:** M_S max 0.039 ± 0.019 meets the 0.05 target; M_I max 0.066 ± 0.010
  does not. The excess is the systematic pattern described for seed 0 below (other factors
  become slightly more invariant when a bit responds).
- **Seed agreement:** the local seed-0 run (next section) matches the Colab seeds within
  ~0.02 on every headline number except S ignored for blur (0.34 locally vs 0.71 ± 0.04).

### Adversary ablation (λ_adv = 1, seed 0, RTX 3050)

Decision 9 left the linear adversary off after the pilot. On CIFAR-10, with everything else
as in the local seed-0 run (`results/steerable_adv_s0/`):

| | I ignored | S responded | S ignored | acc | max off-diag M_I / M_S |
|---|---|---|---|---|---|
| λ_adv = 0 (default) | 0.868 | 0.864 | 0.553 | 0.918 | 0.064 / 0.048 |
| λ_adv = 1 | 0.841 | 0.772 | 0.486 | 0.891 | 0.065 / 0.055 |

The adversary removes hue from ignored pairs almost completely (S_ign 0.19 → 0.01) and lowers
rotation and translation (0.52 → 0.37, 0.55 → 0.38), but it raises blur (0.34 → 0.56), costs
2.7 points of accuracy and lowers sensitivity where it is wanted (rotation S_rsp 0.77 → 0.63,
translation 0.90 → 0.65). It stays off by default.

## Further analysis: mixed transformations, response curves, retrieval, graded control

The verification protocol changes one factor per pair. Real nuisances come mixed, so
`tools/analysis.py` asks two further questions of the seed-0 model (inference only, about
80 s on a laptop GPU; output in `results/analysis/`).

**Two transformations at once.** Each test pair now differs in factor *a* and factor *b*,
both drawn from their training ranges (1,000 CIFAR-10 test images per cell, linear probe
R² on held-out halves, as for S_k).

![two-factor pairs](results/analysis/two_factor.png)

| question (mean over the 30 ordered factor pairs) | probe R² |
|---|---|
| target *b* decodable, only *b* changes (b = Respond) | 0.843 |
| target *b* decodable while an ignored *a* also changes | 0.816 |
| ignored *a* decodable, only *a* changes | 0.498 |
| ignored *a* decodable while a responded *b* also changes | 0.247 |
| both decodable, both set to Respond | 0.782 |

- An ignored nuisance costs the target almost nothing (0.843 → 0.816). Hue is the hardest
  target (0.54-0.58), as it is alone.
- What is left of an ignored factor is weaker than the one-factor protocol suggests: once a
  responded factor changes too, it halves (0.50 → 0.25). Hue and blur are then essentially
  gone (R² ≤ 0.10). The exception is brightness (0.32-0.57), which also has the highest
  S_ignored in the one-factor tables (0.84).
- With both bits on, both parameters can be read (0.78). Brightness and blur stay high
  (0.80-0.97) and hue stays where it is alone (0.53-0.58). Rotation, scale and translation
  read up to 0.38 lower than alone (0.70 / 0.94 / 0.88): two responded changes
  partly compete.
- Two of these settings, `001100` and `000011`, were never seen in training; their cells
  look like the rest.

**Response curves.** One factor is swept across its training range and a quarter of the
range beyond, on 256 test images. The plot shows the distance from the untransformed
embedding, in units of the distance between two unrelated images.

![response curves](results/analysis/response_curves.png)

- Under Ignore the embedding moves at most 0.3 of an unrelated-pair distance inside the
  training range. Outside it, the movement grows slowly, up to 0.5 at 65° of rotation.
- Under Respond the distance grows with the parameter across the training range for all
  six factors (hue levels off near its ends).
- Beyond the range, the photometric factors keep growing. The geometric factors and hue
  peak near the range edge and then fall back: the response was learned for the training
  range and does not extrapolate. This is the same picture as S_ood and the extrapolation
  error in the next section.
- Blur below σ ≈ 0.35 px does not change the image (the 9-tap kernel is then a delta), which
  is why that curve starts flat.

**Steerable retrieval** (`tools/retrieval.py`). The same embedding is used as a search
index. A gallery of 3000 held-out test images and 500 queries each get a random in-range
value of one factor. For each query we take the 10 nearest gallery images under Ignore
(all bits 0) and under Respond (only that factor's bit set). Mismatch is the mean |Δθ|
between query and neighbours, divided by the range width (random neighbours give 1/3).

| factor | mismatch, Ignore | mismatch, Respond | class precision@10, Ignore / Respond |
|---|---|---|---|
| rotation | 0.292 | 0.162 | 0.81 / 0.81 |
| scale | 0.290 | 0.163 | 0.86 / 0.87 |
| translation | 0.311 | 0.208 | 0.85 / 0.83 |
| hue | 0.321 | 0.182 | 0.85 / 0.80 |
| brightness | 0.306 | 0.185 | 0.87 / 0.86 |
| blur | 0.315 | 0.086 | 0.84 / 0.84 |

![retrieval](results/analysis/retrieval.png)

- Under Ignore the neighbours' parameter is close to random (0.29-0.32 against 0.33): the
  search finds the same class and does not care how the image was transformed.
- Setting one bit roughly halves the mismatch (blur: by almost 4x), and the class precision
  stays within 0.05 of the Ignore value. The same index serves both queries; only the
  control vector changes.

![retrieval examples](results/analysis/retrieval_examples.png)

Each pair of rows shows one query and its top 6 neighbours, labelled with their parameter
and class. Under Ignore the neighbours are the same class at any angle, scale or blur; under
Respond they are also matched on that parameter.

**Graded control** (`tools/graded_control.py`, about 100 s on a laptop GPU). Training only ever
used control bits 0 and 1, but the control encoder accepts any real number. Here one control is
turned from 0 to 1 in steps, on the same 1,000 held-out test pairs per factor, with the other
five bits at Ignore (blue) or at Respond (grey).

![graded control](results/analysis/graded_control.png)

| factor (others Ignore) | I at 0 / 0.5 / 1 | S at 0 / 0.5 / 1 | I drop reached at 0.5 | S gain reached at 0.5 |
|---|---|---|---|---|
| rotation | 0.82 / 0.61 / 0.35 | 0.46 / 0.69 / 0.70 | 46% | 95% |
| scale | 0.88 / 0.73 / 0.48 | 0.78 / 0.93 / 0.94 | 37% | 94% |
| translation | 0.85 / 0.69 / 0.40 | 0.60 / 0.84 / 0.88 | 36% | 85% |
| hue | 0.90 / 0.70 / 0.12 | 0.20 / 0.54 / 0.58 | 26% | 90% |
| brightness | 0.95 / 0.69 / 0.41 | 0.93 / 0.98 / 0.98 | 49% | 92% |
| blur | 0.91 / 0.60 / 0.20 | 0.35 / 0.95 / 0.97 | 43% | 98% |

- The bit is a dial, not a switch. I falls at every step between 0 and 1 for all six factors,
  with either background, and nothing jumps. The dial is not linear: half of the I drop is
  reached at a control value of 0.51-0.67.
- S rises much earlier than I falls. A small movement of the embedding is enough for a linear
  probe, and the rest of the turn adds distance rather than information. A value near 0.5 is
  therefore a useful third setting: the parameter is readable and the embedding moves less.
  With the other bits at Respond the pattern is the same but weaker (S gain 74-90%, I drop
  26-42%).
- It also holds for single pairs, not only on average: for 86-100% of the pairs the distance at
  0.5 lies between its values at 0 and 1 (83-99% with the others at Respond).
- The other factors are not disturbed. With one control at 0.5, I of the other five changes by
  at most 0.04, and never leaves the range set by the two trained ends by more than 0.002.
  Linear-probe class accuracy stays at 0.90-0.92 over the whole sweep.
- Outside [0, 1] there is nothing to gain. At 1.5 the embedding moves further but S stays
  flat; at -0.5 no factor becomes clearly more invariant, and rotation becomes less so.
- One model (seed 0) and one factor turned at a time; several controls at intermediate values
  together were not tested.

## Single local seed (seed 0, RTX 3050, 60 epochs)

Trained locally before the Colab runs; this is the model the demo app and `docs/demo.gif`
use. Full output in `results/steerable_s0/`. All numbers on the held-out **test** pairs, all 64 settings.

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
   so it is implemented (`train.lambda_adv`) but off. The CIFAR-10 ablation (results section)
   confirms it: λ_adv = 1 costs 2.7 points of accuracy and 0.09 of S responded for a mixed
   effect on residual information.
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
    foliage): on CIFAR-10 S_hue responded is 0.60 ± 0.01 over three seeds, the lowest of the
    six factors but well above chance.

16. **Unmeasured interference is not a failure.** The first Designer run (Colab) scored
    validation on 8 sampled settings after dropping those that contradict the fixed bits;
    no two remaining settings differed in one bit, so M_I / M_S were NaN, which `check()`
    read as a miss and answered with two needless fix rounds. Fix: validation scores all
    allowed settings by default (`--val-settings all`, every one-bit neighbour present),
    and a NaN interference is reported as unmeasured, not failed
    (`tests/test_designer.py::test_check_unmeasured_interference_is_not_a_failure`). The
    rerun above is with the fix; the Colab output is kept in
    `results/colab/designer_colour_photometric/` for reference.

17. **Non-interference term and best-round selection.** The ×1.5 rule on λ_inv/λ_resp
    could not reduce interference (it rose 0.186 → 0.266 over two fix rounds), because the
    excess was a change of one factor's *normalised* distance when another bit flips, which
    no per-bit term sees. New term (`sinv/losses.py::noninterference_loss`): for a pair
    transformed in factor k under control c, draw c′ = c with one other allowed bit j ≠ k
    flipped (never a held-out setting, fixed bits respected; `ControlSampler.flip_partner`)
    and penalise (d_k(c) − d_k(c′))², d normalised by each setting's unrelated-pair rms.
    It needs a second forward pass on half the batch (`noint_frac`), 1.5× epoch time at
    width 64 on the RTX 3050 (fix rounds are budgeted at that cost). Off by default (`lambda_noint: 0`); the Designer turns it on at 10 when
    validation interference misses (10 is the value tested above). The loop now keeps the
    round with the fewest failed validation targets, then the smallest summed relative miss
    (`rules.best_round`), so a fix round that hurts can no longer become the final model.
    Tests: `tests/test_noninterference.py`,
    `tests/test_designer.py::test_best_round_prefers_fewer_failures_then_smaller_miss`.

18. **Demo gallery of 1,000 images instead of 2,000.** The plan asked for a 2,000-image
neighbour gallery. On CPU, embedding it under a new setting took about 10 s, which makes the
switches feel broken; 1,000 images roughly halve that.
`python app.py --gallery 2000` restores the planned size.

## Repository layout

```
sinv/          transforms, data and held-out pairs, model (FiLM ResNet-18), losses, training,
               baselines, metrics, CKA, evaluation, plots, seed aggregation
designer/      requirements schema, LLM / keyword parsing, rule engine, run loop
configs/       default.yaml (main experiment), smoke.yaml, baselines/
requirements_examples/   two requirement files for the designer
designs/       designer outputs (colour_photometric: full run; the other example: dry run)
results/       local runs (pilot, seed 0, adversary ablation, designer); colab/ = notebook
               outputs (3 seeds, baselines, summary tables)
notebooks/     colab_train.ipynb
app.py         Gradio demo
docs/          tech_note.md (method, results, related work), demo_script.md, demo.gif, demo.mp4
tools/         make_colab_bundle.py (single-file Colab notebook), make_demo_gif.py,
               analysis.py (two-factor pairs, response curves), retrieval.py (steerable search),
               graded_control.py (control values between 0 and 1)
tests/         pytest suite
```
