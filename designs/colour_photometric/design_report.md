# Design report: colour_photometric

Generated 2026-12-14 02:45. Requirements read by: YAML (requirements_examples/colour_photometric.yaml).

## Requirements

| transformation | range | control |
|---|---|---|
| hue | [-0.3] .. [0.3] | respond |
| brightness | [0.5] .. [1.5] | ignore |
| rotation | [-30.0] .. [30.0] | switchable |
| translation | [-4.0, -4.0] .. [4.0, 4.0] | switchable |
| blur | [0.0] .. [1.5] | switchable |

Targets: I_ignore >= 0.85, S_respond >= 0.5, max_interference <= 0.05, min_accuracy >= 0.8.
Budget: T4 for 1 h.

Notes: hue range narrower than default so that colour classes stay distinguishable

## Decisions

| topic | choice | reason |
|---|---|---|
| data | cifar10, train split for training, 5000 train images held back for the verify/fix loop, test split only for the final report | tuning the loss weights on test pairs would make the reported numbers optimistic |
| transformations | hue [-0.3] .. [0.3] (respond), brightness [0.5] .. [1.5] (ignore), rotation [-30.0] .. [30.0] (switchable), translation [-4.0, -4.0] .. [4.0, 4.0] (switchable), blur [0.0] .. [1.5] (switchable) | taken from the requirements; out-of-range robustness intervals extend each range by a third of its half-width |
| circular mask | radius 16 px, reflection padding | rotation, translation move image content past the borders; with zero padding an MLP reads the parameter off the corners (|theta| R^2 0.89 in our probe test, <0.05 masked; README design decision 1), so sensitivity would not be about content |
| fixed controls | hue=1, brightness=0 | these transformations are always ignored (0) / always responded to (1); they stay in the transformation set, so the training pairs still teach the behaviour, but their bits are never sampled otherwise |
| held-out settings | none | never sampled in training, used to test compositional generalisation (3 switchable bit(s): 8 settings is too few to hold any out); constraints: Hamming weight 2..K-2, no two 1 bit apart, balanced bits, all pairwise joint values |
| control encoder | mlp | MLP over the bits (interactions between controls can be represented) |
| capacity and schedule | width 32, 60 epochs, batch 256, AdamW 1e-3 cosine | T4 for 1 h (1x T4); only 22 epochs fit at width 64; width 32 (~2.8x faster, ~4x fewer parameters) fits 62; 25% of the main run reserved per fix round |
| loss weights | lambda_inv 5, lambda_resp 5, lambda_sen 1, margin 0.5 | the respond hinge is required: without it the network meets both terms with one c-independent embedding (README design decision 9); weights 5 from the pilot (decision 10) |

Estimated training time: 0.62 h on T4 including up to 2 fix rounds of 15 epochs each.

## Verify / fix rounds (validation pairs from the train split)

| round | target | value | required | status |
|---|---|---|---|---|
| 0 | I_ignore | 0.896 | >= 0.85 | pass |
| 0 | S_respond | 0.700 | >= 0.5 | pass |
| 0 | max_interference | 0.186 | <= 0.05 | FAIL |
| 0 | min_accuracy | 0.889 | >= 0.8 | pass |
| 1 | I_ignore | 0.899 | >= 0.85 | pass |
| 1 | S_respond | 0.697 | >= 0.5 | pass |
| 1 | max_interference | 0.218 | <= 0.05 | FAIL |
| 1 | min_accuracy | 0.895 | >= 0.8 | pass |
| 2 | I_ignore | 0.902 | >= 0.85 | pass |
| 2 | S_respond | 0.697 | >= 0.5 | pass |
| 2 | max_interference | 0.266 | <= 0.05 | FAIL |
| 2 | min_accuracy | 0.894 | >= 0.8 | pass |

| round | epochs | lambda_inv | lambda_resp | lambda_sen | checkpoint |
|---|---|---|---|---|---|
| 0 | 60 | 5 | 5 | 1 | round0 |
| 1 | 15 | 7.5 | 7.5 | 1 | round1 |
| 2 | 15 | 11.25 | 11.25 | 1 | round2 |

Round 0 -> 1: lambda_inv -> 7.5, lambda_resp -> 7.5 (flipping one bit moves other transformations' I/S: tighten both per-bit terms so each bit's behaviour is pinned regardless of the others)

Round 1 -> 2: lambda_inv -> 11.25, lambda_resp -> 11.25 (flipping one bit moves other transformations' I/S: tighten both per-bit terms so each bit's behaviour is pinned regardless of the others)

Not met after the last round: max_interference. The final model is reported as is, with the test-split numbers below.

## Final model on the test split

| metric | value |
|---|---|
| I_ignored | 0.903 |
| S_responded | 0.741 |
| S_ignored | 0.420 |
| I_responded | 0.460 |
| acc | 0.888 |
| M_I | 0.239 |
| M_S | 0.121 |
| seen_I_ign | 0.903 |
| seen_S_rsp | 0.741 |

Full verification report: `results\colour_photometric/results.md` (heatmaps, CKA, every setting).
