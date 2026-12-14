# Verification (val_round0)

## Per factor (mean over the settings where the bit is 0 / 1)

| factor | I when ignored | I when responding | S when ignored | S when responding |
|---|---|---|---|---|
| hue | - | 0.501 | - | 0.593 |
| brightness | 0.955 | - | 0.225 | - |
| rotation | 0.854 | 0.660 | 0.327 | 0.723 |
| translation | 0.850 | 0.615 | 0.397 | 0.862 |
| blur | 0.926 | 0.665 | 0.188 | 0.961 |

## Non-interference

- I: mean |off-diagonal| = 0.0310, max |off-diagonal| = 0.1666, mean diagonal = -0.230
- S: mean |off-diagonal| = 0.0332, max |off-diagonal| = 0.1286, mean diagonal = +0.545
- sampling noise (setting 10000): I std = 0.0051, S std = 0.0331

## Content: linear-probe accuracy mean 0.912, range [0.910, 0.912] (spread 0.2 points)

## Every setting

| c | held-out | acc | I_hue | I_brigh | I_rotat | I_trans | I_blur | S_hue | S_brigh | S_rotat | S_trans | S_blur |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10000 |  | 0.912 | 0.37 | 0.96 | 0.88 | 0.88 | 0.94 | 0.59 | 0.34 | 0.38 | 0.44 | 0.20 |
| 10001 |  | 0.911 | 0.39 | 0.96 | 0.85 | 0.84 | 0.59 | 0.59 | 0.20 | 0.37 | 0.37 | 0.96 |
| 10010 |  | 0.910 | 0.55 | 0.95 | 0.85 | 0.60 | 0.93 | 0.59 | 0.22 | 0.28 | 0.86 | 0.11 |
| 10011 |  | 0.912 | 0.56 | 0.96 | 0.83 | 0.60 | 0.69 | 0.60 | 0.06 | 0.28 | 0.86 | 0.96 |
| 10100 |  | 0.911 | 0.45 | 0.95 | 0.63 | 0.86 | 0.92 | 0.59 | 0.33 | 0.73 | 0.40 | 0.24 |
| 10101 |  | 0.912 | 0.47 | 0.95 | 0.62 | 0.83 | 0.65 | 0.59 | 0.16 | 0.73 | 0.37 | 0.96 |
| 10110 |  | 0.912 | 0.60 | 0.95 | 0.70 | 0.63 | 0.92 | 0.59 | 0.27 | 0.72 | 0.86 | 0.20 |
| 10111 |  | 0.912 | 0.62 | 0.95 | 0.69 | 0.63 | 0.73 | 0.60 | 0.22 | 0.72 | 0.86 | 0.96 |
