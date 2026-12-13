# Verification (val_round1)

## Per factor (mean over the settings where the bit is 0 / 1)

| factor | I when ignored | I when responding | S when ignored | S when responding |
|---|---|---|---|---|
| hue | - | 0.401 | - | 0.552 |
| brightness | 0.949 | - | 0.303 | - |
| rotation | 0.840 | 0.590 | 0.385 | 0.674 |
| translation | 0.821 | 0.557 | 0.296 | 0.835 |
| blur | 0.920 | 0.569 | 0.244 | 0.962 |

## Non-interference

- I: mean |off-diagonal| = 0.0387, max |off-diagonal| = 0.2176, mean diagonal = -0.288
- S: mean |off-diagonal| = 0.0330, max |off-diagonal| = 0.1144, mean diagonal = +0.515
- sampling noise (setting 10000): I std = 0.0061, S std = 0.0346

## Content: linear-probe accuracy mean 0.895, range [0.893, 0.898] (spread 0.5 points)

## Every setting

| c | held-out | acc | I_hue | I_brigh | I_rotat | I_trans | I_blur | S_hue | S_brigh | S_rotat | S_trans | S_blur |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10000 |  | 0.894 | 0.23 | 0.95 | 0.87 | 0.86 | 0.93 | 0.55 | 0.31 | 0.40 | 0.33 | 0.27 |
| 10001 |  | 0.893 | 0.26 | 0.95 | 0.84 | 0.81 | 0.49 | 0.56 | 0.41 | 0.43 | 0.28 | 0.96 |
| 10010 |  | 0.896 | 0.47 | 0.95 | 0.84 | 0.56 | 0.92 | 0.56 | 0.06 | 0.35 | 0.84 | 0.24 |
| 10011 |  | 0.894 | 0.48 | 0.95 | 0.81 | 0.53 | 0.61 | 0.56 | 0.20 | 0.36 | 0.83 | 0.96 |
| 10100 |  | 0.895 | 0.33 | 0.95 | 0.54 | 0.83 | 0.91 | 0.56 | 0.35 | 0.67 | 0.30 | 0.12 |
| 10101 |  | 0.895 | 0.35 | 0.95 | 0.53 | 0.79 | 0.55 | 0.55 | 0.30 | 0.67 | 0.27 | 0.96 |
| 10110 |  | 0.895 | 0.54 | 0.95 | 0.65 | 0.58 | 0.91 | 0.53 | 0.39 | 0.67 | 0.84 | 0.34 |
| 10111 |  | 0.898 | 0.55 | 0.95 | 0.64 | 0.56 | 0.62 | 0.54 | 0.40 | 0.68 | 0.83 | 0.97 |
