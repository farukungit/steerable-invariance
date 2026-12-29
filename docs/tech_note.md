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

*CIFAR-10, three seeds (60 epochs, test pairs, all 64 settings).* One steerable network reaches
I ignored 0.869 ± 0.003 and S responded 0.859 ± 0.005 (95% CI) at accuracy 0.913. Switching a
bit to Respond lowers that factor's I by 0.27-0.61 and raises its S by 0.09-0.62, and accuracy
stays within 0.91-0.92 in every setting. Fixed-setting networks trade invariance against
sensitivity along their bits (all-ignore: I 0.918 / S 0.245; all-respond: I 0.433 / S 0.864).
Against a dedicated network per setting, the steerable model is 0.04-0.06 less invariant at
equal or slightly lower sensitivity. The main difference is residual information: ignored
factors remain linearly decodable (S ignored 0.47-0.67 against 0.11-0.26 for the
specialists). Without the respond and sensitivity terms the bits are ignored (S 0.09). A
LooC-style subspace model, which masks per-factor heads, scores higher on the headline cells
but its subspaces interfere (max off-diagonal M_S 0.342 against 0.039). The eight held-out
settings match the seen ones (0.870 / 0.857 vs 0.869 / 0.859). Invariance interference
(M_I max 0.066 ± 0.010) exceeds the 0.05 target. It is systematic: when one factor responds,
the others become slightly more invariant, because I is measured relative to the spread of
unrelated images. The projection head is unconditioned, yet all-Ignore and all-Respond
embeddings of the same images have CKA 0.29 while backbone CKA stays ≥ 0.98, so FiLM steers
in low-variance directions inside the backbone.

*Adversary ablation.* A linear adversary on ignored pairs (λ_adv = 1) removes ignored hue
almost completely (S 0.19 → 0.01). It costs 2.7 points of accuracy and 0.09 of S responded,
and blur becomes more decodable, so it stays off.

*Designer run.* The request was hue respond, brightness ignore, and three switchable factors.
The run met the invariance (0.903), sensitivity (0.741) and accuracy (0.888) targets on the
test split, but not the interference target (M_I 0.239). The violation is concentrated in
the always-respond hue factor: its relative distance changes with the other bits, while its
decodability does not. Raising the per-bit loss weights, the loop's original fix, made it worse.
We therefore added a non-interference term. For a pair transformed in factor k, it
penalises the change of the normalised distance d_k when one other control bit is flipped.
In a matched comparison (width 64, 38 epochs, same design), λ_noint = 10 cut test M_I
from 0.153 to 0.072 and M_S from 0.059 to 0.049, with unchanged accuracy (0.908 vs 0.906).
The cost is a smaller ignore/respond contrast: the mean diagonal fell from −0.22 to −0.17 in
I and from +0.47 to +0.37 in S. Epochs are also 1.5× slower, because the term needs a second
forward pass. The Designer now applies this term when
interference misses its target, and it keeps the best round instead of the last.

## Limitations

- Controls are trained as binary. Values in between do work at test time (README, graded
  control), but the scale is not calibrated: half of the change in I is reached at 0.51-0.67,
  depending on the factor.
- The transformation set is fixed. A new transformation needs a new bit and retraining.
- Sensitivity is defined through a linear read-out, which understates non-linear
  sensitivity, as the hue case shows.
- Ignore mode leaves residual information about θ; an adversary removes some of it at a cost
  in accuracy and sensitivity.
- The non-interference term brings interference close to target (M_I 0.072 against 0.05),
  but it narrows the ignore/respond contrast and costs 1.5× per epoch. On the full
  60-epoch model, where interference is already low, it trades a lower M_I (0.062 → 0.052)
  for a higher M_S (0.039 → 0.068); this was run for one seed only.
- The 64 settings make exhaustive evaluation cheap at K = 6. The designer switches to an
  additive or hypernetwork encoder for K > 8, but larger K has not been tested.
