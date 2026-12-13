# Verification (val_round0)

## Per factor (mean over the settings where the bit is 0 / 1)

| factor | I when ignored | I when responding | S when ignored | S when responding |
|---|---|---|---|---|
| hue | - | 0.443 | - | 0.562 |
| brightness | 0.947 | - | 0.404 | - |
| rotation | 0.834 | 0.618 | 0.399 | 0.673 |
| translation | 0.816 | 0.578 | 0.384 | 0.834 |
| blur | 0.916 | 0.598 | 0.384 | 0.963 |

## Non-interference

- I: mean |off-diagonal| = 0.0333, max |off-diagonal| = 0.1857, mean diagonal = -0.257
- S: mean |off-diagonal| = 0.0311, max |off-diagonal| = 0.1244, mean diagonal = +0.434
- sampling noise (setting 10000): I std = 0.0056, S std = 0.0298

## Content: linear-probe accuracy mean 0.889, range [0.886, 0.890] (spread 0.5 points)

## Every setting

| c | held-out | acc | I_hue | I_brigh | I_rotat | I_trans | I_blur | S_hue | S_brigh | S_rotat | S_trans | S_blur |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10000 |  | 0.887 | 0.30 | 0.95 | 0.86 | 0.85 | 0.93 | 0.56 | 0.33 | 0.43 | 0.40 | 0.36 |
| 10001 |  | 0.890 | 0.32 | 0.95 | 0.83 | 0.80 | 0.53 | 0.56 | 0.45 | 0.44 | 0.35 | 0.96 |
| 10010 |  | 0.889 | 0.50 | 0.95 | 0.83 | 0.57 | 0.92 | 0.56 | 0.21 | 0.37 | 0.84 | 0.43 |
| 10011 |  | 0.890 | 0.51 | 0.95 | 0.81 | 0.56 | 0.63 | 0.52 | 0.38 | 0.36 | 0.83 | 0.96 |
| 10100 |  | 0.888 | 0.38 | 0.95 | 0.58 | 0.82 | 0.91 | 0.57 | 0.47 | 0.68 | 0.41 | 0.30 |
| 10101 |  | 0.890 | 0.40 | 0.95 | 0.57 | 0.79 | 0.59 | 0.57 | 0.43 | 0.67 | 0.38 | 0.96 |
| 10110 |  | 0.886 | 0.56 | 0.95 | 0.66 | 0.60 | 0.91 | 0.58 | 0.52 | 0.67 | 0.84 | 0.45 |
| 10111 |  | 0.888 | 0.57 | 0.95 | 0.66 | 0.58 | 0.65 | 0.59 | 0.45 | 0.67 | 0.83 | 0.96 |
