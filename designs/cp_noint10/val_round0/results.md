# Verification (val_round0)

## Per factor (mean over the settings where the bit is 0 / 1)

| factor | I when ignored | I when responding | S when ignored | S when responding |
|---|---|---|---|---|
| hue | - | 0.610 | - | 0.606 |
| brightness | 0.961 | - | 0.384 | - |
| rotation | 0.872 | 0.734 | 0.499 | 0.723 |
| translation | 0.874 | 0.679 | 0.416 | 0.865 |
| blur | 0.936 | 0.742 | 0.299 | 0.963 |

## Non-interference

- I: mean |off-diagonal| = 0.0192, max |off-diagonal| = 0.0803, mean diagonal = -0.175
- S: mean |off-diagonal| = 0.0280, max |off-diagonal| = 0.1075, mean diagonal = +0.446
- sampling noise (setting 10000): I std = 0.0041, S std = 0.0347

## Content: linear-probe accuracy mean 0.914, range [0.912, 0.917] (spread 0.5 points)

## Every setting

| c | held-out | acc | I_hue | I_brigh | I_rotat | I_trans | I_blur | S_hue | S_brigh | S_rotat | S_trans | S_blur |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10000 |  | 0.914 | 0.53 | 0.96 | 0.89 | 0.89 | 0.94 | 0.60 | 0.42 | 0.56 | 0.47 | 0.36 |
| 10001 |  | 0.914 | 0.54 | 0.96 | 0.87 | 0.87 | 0.70 | 0.61 | 0.38 | 0.56 | 0.41 | 0.96 |
| 10010 |  | 0.912 | 0.62 | 0.96 | 0.87 | 0.66 | 0.94 | 0.61 | 0.28 | 0.42 | 0.87 | 0.26 |
| 10011 |  | 0.914 | 0.63 | 0.96 | 0.86 | 0.66 | 0.75 | 0.62 | 0.51 | 0.45 | 0.87 | 0.96 |
| 10100 |  | 0.914 | 0.60 | 0.96 | 0.71 | 0.88 | 0.93 | 0.60 | 0.31 | 0.73 | 0.42 | 0.30 |
| 10101 |  | 0.917 | 0.61 | 0.96 | 0.72 | 0.86 | 0.74 | 0.60 | 0.41 | 0.73 | 0.36 | 0.96 |
| 10110 |  | 0.912 | 0.67 | 0.96 | 0.75 | 0.69 | 0.93 | 0.61 | 0.31 | 0.72 | 0.87 | 0.27 |
| 10111 |  | 0.916 | 0.68 | 0.96 | 0.75 | 0.69 | 0.78 | 0.61 | 0.45 | 0.72 | 0.86 | 0.96 |
