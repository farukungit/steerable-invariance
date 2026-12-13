# Verification (colour_photometric)

## Per factor (mean over the settings where the bit is 0 / 1)

| factor | I when ignored | I when responding | S when ignored | S when responding |
|---|---|---|---|---|
| hue | - | 0.400 | - | 0.630 |
| brightness | 0.950 | - | 0.434 | - |
| rotation | 0.846 | 0.568 | 0.519 | 0.726 |
| translation | 0.831 | 0.563 | 0.305 | 0.836 |
| blur | 0.922 | 0.547 | 0.333 | 0.962 |

## Non-interference

- I: mean |off-diagonal| = 0.0429, max |off-diagonal| = 0.2393, mean diagonal = -0.307
- S: mean |off-diagonal| = 0.0235, max |off-diagonal| = 0.1209, mean diagonal = +0.456
- sampling noise (setting 10000): I std = 0.0048, S std = 0.0289

## Content: linear-probe accuracy mean 0.888, range [0.886, 0.890] (spread 0.4 points)

## Every setting

| c | held-out | acc | I_hue | I_brigh | I_rotat | I_trans | I_blur | S_hue | S_brigh | S_rotat | S_trans | S_blur |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10000 |  | 0.887 | 0.21 | 0.95 | 0.88 | 0.87 | 0.93 | 0.63 | 0.32 | 0.54 | 0.33 | 0.34 |
| 10001 |  | 0.887 | 0.24 | 0.95 | 0.85 | 0.82 | 0.47 | 0.63 | 0.39 | 0.55 | 0.28 | 0.96 |
| 10010 |  | 0.888 | 0.47 | 0.95 | 0.84 | 0.56 | 0.92 | 0.62 | 0.42 | 0.50 | 0.83 | 0.31 |
| 10011 |  | 0.886 | 0.48 | 0.95 | 0.82 | 0.54 | 0.60 | 0.62 | 0.47 | 0.49 | 0.83 | 0.96 |
| 10100 |  | 0.887 | 0.32 | 0.95 | 0.51 | 0.84 | 0.91 | 0.63 | 0.39 | 0.72 | 0.32 | 0.29 |
| 10101 |  | 0.886 | 0.35 | 0.95 | 0.50 | 0.80 | 0.53 | 0.62 | 0.39 | 0.72 | 0.29 | 0.96 |
| 10110 |  | 0.890 | 0.55 | 0.95 | 0.64 | 0.59 | 0.91 | 0.64 | 0.56 | 0.73 | 0.84 | 0.39 |
| 10111 |  | 0.890 | 0.57 | 0.95 | 0.63 | 0.56 | 0.59 | 0.64 | 0.53 | 0.74 | 0.84 | 0.96 |
