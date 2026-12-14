# Design report: cp_noint10

Generated 2026-12-14 14:57. Requirements read by: YAML (requirements_examples/colour_photometric.yaml).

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
| capacity and schedule | width 64, 38 epochs, batch 256, AdamW 1e-3 cosine | T4 for 1 h (1x T4); 38 epochs fit at width 64 (>= 30 needed for ResNet-18 on CIFAR to converge); 25% of the main run reserved per fix round |
| loss weights | lambda_inv 5, lambda_resp 5, lambda_sen 1, margin 0.5 | the respond hinge is required: without it the network meets both terms with one c-independent embedding (README design decision 9); weights 5 from the pilot (decision 10) |

Estimated training time: 0.74 h on T4 including up to 0 fix rounds of 10 epochs each.

## Verify / fix rounds (validation pairs from the train split)

| round | target | value | required | status |
|---|---|---|---|---|
| 0 | I_ignore | 0.924 | >= 0.85 | pass |
| 0 | S_respond | 0.735 | >= 0.5 | pass |
| 0 | max_interference | 0.107 | <= 0.05 | FAIL |
| 0 | min_accuracy | 0.914 | >= 0.8 | pass |

| round | epochs | lambda_inv | lambda_resp | lambda_sen | lambda_noint | checkpoint |
|---|---|---|---|---|---|---|
| 0 | 38 | 5 | 5 | 1 | 10 | round0 |

Not met after the last round: max_interference.

Kept round 0: fewest failed targets on validation, then the smallest relative miss (a later fix round is not always better).

## Final model on the test split

| metric | value |
|---|---|
| I_ignored | 0.924 |
| S_responded | 0.778 |
| S_ignored | 0.482 |
| I_responded | 0.676 |
| acc | 0.908 |
| M_I | 0.072 |
| M_S | 0.049 |
| seen_I_ign | 0.924 |
| seen_S_rsp | 0.778 |

Full verification report: `results\cp_noint10/results.md` (heatmaps, CKA, every setting).
