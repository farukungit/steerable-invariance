# Verification (cp_noint10)

## Per factor (mean over the settings where the bit is 0 / 1)

| factor | I when ignored | I when responding | S when ignored | S when responding |
|---|---|---|---|---|
| hue | - | 0.638 | - | 0.682 |
| brightness | 0.961 | - | 0.466 | - |
| rotation | 0.873 | 0.738 | 0.620 | 0.771 |
| translation | 0.874 | 0.697 | 0.448 | 0.860 |
| blur | 0.936 | 0.752 | 0.424 | 0.963 |

## Non-interference

- I: mean |off-diagonal| = 0.0176, max |off-diagonal| = 0.0723, mean diagonal = -0.165
- S: mean |off-diagonal| = 0.0176, max |off-diagonal| = 0.0487, mean diagonal = +0.367
- sampling noise (setting 10000): I std = 0.0028, S std = 0.0194

## Content: linear-probe accuracy mean 0.908, range [0.907, 0.910] (spread 0.3 points)

## Every setting

| c | held-out | acc | I_hue | I_brigh | I_rotat | I_trans | I_blur | S_hue | S_brigh | S_rotat | S_trans | S_blur |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10000 |  | 0.908 | 0.56 | 0.96 | 0.89 | 0.89 | 0.94 | 0.68 | 0.46 | 0.65 | 0.49 | 0.51 |
| 10001 |  | 0.907 | 0.57 | 0.96 | 0.88 | 0.87 | 0.71 | 0.68 | 0.46 | 0.65 | 0.44 | 0.96 |
| 10010 |  | 0.908 | 0.65 | 0.96 | 0.87 | 0.68 | 0.94 | 0.66 | 0.48 | 0.59 | 0.86 | 0.43 |
| 10011 |  | 0.909 | 0.66 | 0.96 | 0.86 | 0.68 | 0.76 | 0.68 | 0.48 | 0.59 | 0.86 | 0.96 |
| 10100 |  | 0.908 | 0.63 | 0.96 | 0.72 | 0.88 | 0.93 | 0.69 | 0.43 | 0.77 | 0.45 | 0.36 |
| 10101 |  | 0.910 | 0.64 | 0.96 | 0.72 | 0.86 | 0.75 | 0.69 | 0.45 | 0.77 | 0.41 | 0.96 |
| 10110 |  | 0.908 | 0.69 | 0.96 | 0.76 | 0.71 | 0.93 | 0.69 | 0.47 | 0.77 | 0.86 | 0.39 |
| 10111 |  | 0.908 | 0.70 | 0.96 | 0.76 | 0.71 | 0.79 | 0.69 | 0.50 | 0.77 | 0.86 | 0.96 |
