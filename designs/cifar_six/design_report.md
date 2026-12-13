# Design report: cifar_six

Generated 2026-12-13 21:41. Requirements read by: YAML (requirements_examples/cifar_six.yaml).

## Requirements

| transformation | range | control |
|---|---|---|
| rotation | [-45.0] .. [45.0] | switchable |
| scale | [0.75] .. [1.25] | switchable |
| translation | [-4.0, -4.0] .. [4.0, 4.0] | switchable |
| hue | [-0.4] .. [0.4] | switchable |
| brightness | [0.6] .. [1.4] | switchable |
| blur | [0.0] .. [1.5] | switchable |

Targets: I_ignore >= 0.85, S_respond >= 0.6, max_interference <= 0.05, min_accuracy >= 0.8.
Budget: T4 for 3 h.

## Decisions

| topic | choice | reason |
|---|---|---|
| data | cifar10, train split for training, 5000 train images held back for the verify/fix loop, test split only for the final report | tuning the loss weights on test pairs would make the reported numbers optimistic |
| transformations | rotation [-45.0] .. [45.0] (switchable), scale [0.75] .. [1.25] (switchable), translation [-4.0, -4.0] .. [4.0, 4.0] (switchable), hue [-0.4] .. [0.4] (switchable), brightness [0.6] .. [1.4] (switchable), blur [0.0] .. [1.5] (switchable) | taken from the requirements; out-of-range robustness intervals extend each range by a third of its half-width |
| circular mask | radius 16 px, reflection padding | rotation, scale, translation move image content past the borders; with zero padding an MLP reads the parameter off the corners (|theta| R^2 0.89 in our probe test, <0.05 masked; README design decision 1), so sensitivity would not be about content |
| held-out settings | 001100, 011101, 000011, 111000, 100101, 101011, 010110, 110010 | never sampled in training, used to test compositional generalisation (the base config's list already meets every constraint); constraints: Hamming weight 2..K-2, no two 1 bit apart, balanced bits, all pairwise joint values |
| control encoder | mlp | MLP over the bits (interactions between controls can be represented) |
| capacity and schedule | width 64, 60 epochs, batch 256, AdamW 1e-3 cosine | T4 for 3 h (1x T4); 90 epochs fit at width 64 (>= 30 needed for ResNet-18 on CIFAR to converge); 25% of the main run reserved per fix round |
| loss weights | lambda_inv 5, lambda_resp 5, lambda_sen 1, margin 0.5 | the respond hinge is required: without it the network meets both terms with one c-independent embedding (README design decision 9); weights 5 from the pilot (decision 10) |

Estimated training time: 1.75 h on T4 including up to 2 fix rounds of 15 epochs each.

Dry run: nothing was trained. Train with `python -m sinv.train --config designs\cifar_six\config.yaml`.
