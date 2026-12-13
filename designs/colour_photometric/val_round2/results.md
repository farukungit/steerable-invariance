# Verification (val_round2)

## Per factor (mean over the settings where the bit is 0 / 1)

| factor | I when ignored | I when responding | S when ignored | S when responding |
|---|---|---|---|---|
| hue | - | 0.353 | - | 0.545 |
| brightness | 0.951 | - | 0.245 | - |
| rotation | 0.844 | 0.563 | 0.351 | 0.685 |
| translation | 0.823 | 0.533 | 0.234 | 0.837 |
| blur | 0.923 | 0.529 | 0.204 | 0.962 |

## Non-interference

- I: mean |off-diagonal| = 0.0471, max |off-diagonal| = 0.2656, mean diagonal = -0.322
- S: mean |off-diagonal| = 0.0387, max |off-diagonal| = 0.1321, mean diagonal = +0.565
- sampling noise (setting 10000): I std = 0.0067, S std = 0.0291

## Content: linear-probe accuracy mean 0.894, range [0.892, 0.899] (spread 0.8 points)

## Every setting

| c | held-out | acc | I_hue | I_brigh | I_rotat | I_trans | I_blur | S_hue | S_brigh | S_rotat | S_trans | S_blur |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10000 |  | 0.893 | 0.15 | 0.95 | 0.88 | 0.86 | 0.94 | 0.55 | 0.23 | 0.36 | 0.26 | 0.19 |
| 10001 |  | 0.894 | 0.17 | 0.95 | 0.84 | 0.82 | 0.44 | 0.55 | 0.33 | 0.38 | 0.21 | 0.96 |
| 10010 |  | 0.895 | 0.44 | 0.95 | 0.84 | 0.53 | 0.93 | 0.56 | 0.10 | 0.36 | 0.84 | 0.27 |
| 10011 |  | 0.899 | 0.45 | 0.95 | 0.82 | 0.51 | 0.59 | 0.56 | 0.05 | 0.31 | 0.83 | 0.96 |
| 10100 |  | 0.892 | 0.27 | 0.95 | 0.50 | 0.83 | 0.92 | 0.55 | 0.29 | 0.68 | 0.25 | 0.05 |
| 10101 |  | 0.892 | 0.29 | 0.95 | 0.49 | 0.79 | 0.51 | 0.54 | 0.33 | 0.68 | 0.21 | 0.96 |
| 10110 |  | 0.894 | 0.52 | 0.95 | 0.64 | 0.56 | 0.92 | 0.52 | 0.29 | 0.69 | 0.84 | 0.31 |
| 10111 |  | 0.895 | 0.54 | 0.95 | 0.62 | 0.53 | 0.58 | 0.52 | 0.34 | 0.69 | 0.84 | 0.96 |
