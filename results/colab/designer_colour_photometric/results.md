# Verification (colour_photometric)

## Per factor (mean over the settings where the bit is 0 / 1)

| factor | I when ignored | I when responding | S when ignored | S when responding |
|---|---|---|---|---|
| hue | - | 0.371 | - | 0.591 |
| brightness | 0.948 | - | 0.410 | - |
| rotation | 0.840 | 0.554 | 0.392 | 0.709 |
| translation | 0.826 | 0.555 | 0.325 | 0.816 |
| blur | 0.916 | 0.498 | 0.323 | 0.965 |

## Non-interference

- I: mean |off-diagonal| = 0.0443, max |off-diagonal| = 0.2416, mean diagonal = -0.325
- S: mean |off-diagonal| = 0.0254, max |off-diagonal| = 0.0909, mean diagonal = +0.483
- sampling noise (setting 10000): I std = 0.0049, S std = 0.0291

## Content: linear-probe accuracy mean 0.890, range [0.888, 0.892] (spread 0.5 points)

## Every setting

| c | held-out | acc | I_hue | I_brigh | I_rotat | I_trans | I_blur | S_hue | S_brigh | S_rotat | S_trans | S_blur |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10000 |  | 0.891 | 0.20 | 0.95 | 0.87 | 0.86 | 0.93 | 0.58 | 0.38 | 0.44 | 0.35 | 0.31 |
| 10001 |  | 0.890 | 0.20 | 0.95 | 0.84 | 0.82 | 0.39 | 0.58 | 0.40 | 0.41 | 0.31 | 0.96 |
| 10010 |  | 0.889 | 0.45 | 0.95 | 0.83 | 0.56 | 0.92 | 0.60 | 0.41 | 0.38 | 0.81 | 0.41 |
| 10011 |  | 0.888 | 0.46 | 0.95 | 0.81 | 0.53 | 0.57 | 0.60 | 0.42 | 0.34 | 0.81 | 0.97 |
| 10100 |  | 0.890 | 0.29 | 0.95 | 0.50 | 0.83 | 0.91 | 0.58 | 0.34 | 0.70 | 0.34 | 0.20 |
| 10101 |  | 0.890 | 0.31 | 0.95 | 0.48 | 0.79 | 0.49 | 0.59 | 0.34 | 0.70 | 0.30 | 0.96 |
| 10110 |  | 0.890 | 0.52 | 0.95 | 0.63 | 0.59 | 0.91 | 0.60 | 0.51 | 0.71 | 0.82 | 0.38 |
| 10111 |  | 0.892 | 0.55 | 0.94 | 0.61 | 0.54 | 0.54 | 0.60 | 0.49 | 0.72 | 0.82 | 0.97 |
