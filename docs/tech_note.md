# Steerable invariance with one conditioned encoder: technical note

## Problem

Which changes of an input a representation should ignore depends on the task. Hue is
irrelevant for shape-based retrieval but decisive for ripeness grading. Rotation is a
nuisance for natural photographs but carries the signal for orientation estimation. The
usual fix is to train one model per invariance profile, which multiplies cost by the number
of profiles (2^K for K binary choices) and gives no single representation in which the
choices can be compared. We ask whether one network `f(x; c)` can provide all 2^K profiles,
with each control bit `c_k` deciding at test time whether transformation k is ignored (the
embedding does not move) or answered (the embedding moves, and the transformation parameter
can be read from the pair). The network must do this without retraining, also for settings it
never saw, and without one control changing the effect of another.

## Method

The encoder is a CIFAR ResNet-18 whose BatchNorm outputs in every residual block are
modulated by FiLM parameters (γ, β) computed from c by a two-layer MLP. The MLP's output
layer is zero-initialised, so training starts from an ordinary ResNet. Because the control
enters every block, a change of c changes the intermediate computation, not only a final
projection. The six transformations are rotation (±45°), scale (0.75–1.25), translation
(±4 px), hue (±0.4), brightness (0.6–1.4) and Gaussian blur (σ 0–1.5). They are implemented
as batched per-sample GPU operations. Every image is cut to a central disk with reflection
padding, because otherwise an MLP on the four corner patches recovers |θ| of a rotation with
R² = 0.89. With the mask it recovers less than 0.05 for every transformation.

Each training sample draws its own control setting from 56 of the 64 settings and one random
transformation with a random parameter. Distances d are measured relative to the rms
distance between unrelated images in the batch (stop-gradient), so shrinking the embedding
does not count as invariance. The loss combines:

- cross-entropy on the clean view;
- λ_inv·d² for ignored pairs;
- a respond hinge λ_resp·relu(m·r(θ) − d)² that requires answered pairs to move at least in
  proportion to the size of the transformation;
- a linear head that regresses θ from [z, z′, z − z′] for answered pairs;
- a VICReg variance term against collapse.

The respond hinge is our addition to the original plan. Without it, ignore and respond are
met by a single c-independent embedding: pair distances stay small while θ remains linearly
decodable. A pilot showed exactly this, with I and S equal for both bit values to within
0.015. The weights λ_inv = λ_resp = 5 were chosen on the pilot, never on test data.

## Verification

All reported numbers come from a fixed, seeded held-out set built from the CIFAR-10 test
split. It holds 2,000 single-transformation pairs per factor, 1,000 out-of-range pairs per
factor and 2,000 unrelated pairs. The following are measured for every control setting:

- **Invariance:** I_k = 1 − mean pair distance / mean unrelated distance.
- **Sensitivity:** S_k = held-out R² of a fresh ridge probe that predicts θ_k from the
  standardised pair features. The probe is not the training head.
- **Content:** accuracy of a logistic-regression probe.
- **Out of range:** S_ood, a fresh probe on out-of-range pairs, and the extrapolation error
  of the in-range probe.

Flipping one bit while holding the other five fixed, averaged over the 32 contexts, gives the
non-interference matrices M_I and M_S. The diagonal should be large (negative for I, positive
for S) and the off-diagonal near zero. The eight held-out settings are balanced, each bit
appears in four of them, and every pair of bits takes all four joint values. They are
compared against the 56 training settings. Layer-wise linear CKA between activations under
settings one bit apart shows where in the network the representation changes. Main results
are given as mean and 95% CI over three seeds. The baselines are:

- a plain classifier;
- an all-invariant model;
- dedicated per-setting models;
- a LooC-style subspace model, one invariant head plus one head per factor, steered by
  masking;
- the steerable model without the respond terms.

The Designer turns a requirements file or a sentence into this configuration. Its verify/fix
loop works only on validation pairs from the training split, so the test pairs are used once.

## Results

*Pilot (tinted Fashion-MNIST, width 32, 12 epochs).* We scored 16 settings: 8 seen and 8
held out. Raising λ_inv = λ_resp from 1 to 5 widened the ignore/respond gap from 0.10 to 0.23
in I (0.928 vs 0.695) and from 0.10 to 0.38 in S (0.59 vs 0.97), with unchanged accuracy
(0.918). Held-out settings behaved like seen ones:

- I ignored: 0.939 held-out vs 0.932 seen;
- S responded: 0.787 held-out vs 0.833 seen.

Off-diagonal invariance interference stayed below 0.04. Sensitivity interference was larger:
flipping the brightness or scale bit reduced rotation S by up to 0.20. Ignored factors stay
partly decodable (S 0.59), so the ignore mode reduces information about θ but does not
remove it. Hue is not linearly decodable on this dataset (S ≈ −0.08 for both bit values),
although the embedding does move with hue when the bit is on (I drops from 0.97 to 0.60).
The tint hue is uniform on the circle, and a linear read-out cannot represent the
wrap-around.

*CIFAR-10, first seed (60 epochs).* On the test pairs over all 64 settings, switching a bit to
Respond lowers I for that factor by 0.27-0.61 and raises S by 0.09-0.62, while accuracy stays
within 0.914-0.923 in every setting. The eight held-out settings are indistinguishable from
the 56 seen ones (I ignored 0.869 vs 0.868, S responded 0.863 vs 0.864). Sensitivity
interference is small (max 0.048), but invariance interference reaches 0.064, above the 0.05
target. It is systematic: responding to one factor makes the others slightly more invariant,
since I is relative to the spread of unrelated images. Ignored brightness and scale remain
linearly decodable (S 0.90, 0.81) although their embeddings barely move. The projection head
is unconditioned, yet the all-Ignore and all-Respond embeddings of the same images have CKA
0.29; the steering is therefore done by FiLM inside the backbone, in low-variance directions
(backbone CKA ≥ 0.98). Three-seed means with 95% CIs and the baseline comparison come from
`notebooks/colab_train.ipynb` and `sinv.aggregate` (`results/summary/summary.md`).

## Related work

**Amortised invariance learning.** Chavhan et al. (2023, arXiv 2302.12712) is the closest
work. It pre-trains one feature extractor parameterised by invariance hyperparameters, and
these are fitted per downstream task together with a linear head. Our controls are set by
the user rather than fitted. We also test compositional generalisation to unseen settings and
interference between controls, and require the answered transformation to be decodable, not
just not suppressed.

**Multiple embedding spaces.** LooC (Xiao et al., 2021, arXiv 2008.05659) learns one
embedding space per augmentation, each invariant to all others. Our subspace baseline is
this idea in a supervised setting. It steers by selecting a fixed representation, whereas
FiLM changes the representation itself, and the CKA analysis measures the difference.

**Augmentation-aware and equivariant SSL.** CASSLE (Przewięźlikowski et al., 2023, arXiv
2306.06082) conditions the projector on augmentation parameters so that the backbone keeps
augmentation information. SIE (Garrido et al., 2023, arXiv 2302.10283) splits the
representation into an invariant and an equivariant part, with a predictor conditioned on
the transformation. E-SSL (Dangovski et al., 2022, arXiv 2111.00899) adds prediction of the
transformation as an equivariance objective. Wang et al. (NeurIPS 2024, arXiv 2411.06508)
analyse why equivariant objectives help and when the transformation should be predictable.
These works fix, per model, which factors are kept. Here that choice is an input.

**Learned and genuine invariance.** Augerino (Benton et al., 2020, arXiv 2010.11882) learns
the extent of invariance from data. Moskalev et al. (2023) show that invariance learned from
augmentation is often not genuine: it holds on average but fails as a property of the
function. Our verification follows that view and measures invariance and decodability per
transformation on held-out pairs, not through the training loss.

**Weak supervision with paired data.** Locatello et al. (2020, arXiv 2002.02886) show that
pairs differing in a few factors make disentanglement identifiable. Our single-transformation
pairs are such pairs with known factor and parameter. This is why per-factor control can be
trained and verified without full disentanglement.

## Limitations

- Controls are binary and the transformation set is fixed. A new transformation needs a new
  bit and retraining.
- Sensitivity is defined through a linear read-out, which understates non-linear
  sensitivity, as the hue case shows.
- Ignore mode leaves residual information about θ.
- The 64 settings make exhaustive evaluation cheap at K = 6. The designer switches to an
  additive or hypernetwork encoder for K > 8, but larger K has not been tested.
