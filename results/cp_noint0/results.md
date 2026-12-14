# Verification (cp_noint0)

## Per factor (mean over the settings where the bit is 0 / 1)

| factor | I when ignored | I when responding | S when ignored | S when responding |
|---|---|---|---|---|
| hue | - | 0.535 | - | 0.638 |
| brightness | 0.955 | - | 0.417 | - |
| rotation | 0.855 | 0.665 | 0.390 | 0.763 |
| translation | 0.852 | 0.635 | 0.415 | 0.856 |
| blur | 0.926 | 0.676 | 0.355 | 0.963 |

## Non-interference

- I: mean |off-diagonal| = 0.0293, max |off-diagonal| = 0.1529, mean diagonal = -0.219
- S: mean |off-diagonal| = 0.0156, max |off-diagonal| = 0.0589, mean diagonal = +0.474
- sampling noise (setting 10000): I std = 0.0037, S std = 0.0264

## Content: linear-probe accuracy mean 0.906, range [0.903, 0.908] (spread 0.4 points)

## Every setting

| c | held-out | acc | I_hue | I_brigh | I_rotat | I_trans | I_blur | S_hue | S_brigh | S_rotat | S_trans | S_blur |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10000 |  | 0.905 | 0.41 | 0.96 | 0.88 | 0.88 | 0.93 | 0.64 | 0.38 | 0.38 | 0.45 | 0.32 |
| 10001 |  | 0.903 | 0.43 | 0.96 | 0.86 | 0.84 | 0.61 | 0.64 | 0.43 | 0.37 | 0.40 | 0.96 |
| 10010 |  | 0.906 | 0.58 | 0.95 | 0.85 | 0.62 | 0.93 | 0.64 | 0.41 | 0.40 | 0.85 | 0.30 |
| 10011 |  | 0.906 | 0.59 | 0.95 | 0.83 | 0.62 | 0.69 | 0.64 | 0.45 | 0.41 | 0.85 | 0.96 |
| 10100 |  | 0.905 | 0.49 | 0.95 | 0.64 | 0.86 | 0.92 | 0.64 | 0.38 | 0.76 | 0.40 | 0.40 |
| 10101 |  | 0.905 | 0.51 | 0.95 | 0.63 | 0.83 | 0.67 | 0.63 | 0.44 | 0.76 | 0.40 | 0.96 |
| 10110 |  | 0.907 | 0.63 | 0.95 | 0.70 | 0.65 | 0.92 | 0.64 | 0.39 | 0.76 | 0.86 | 0.40 |
| 10111 |  | 0.908 | 0.64 | 0.95 | 0.69 | 0.65 | 0.74 | 0.64 | 0.45 | 0.77 | 0.86 | 0.96 |
