# Full REVE and supervised EEGNet on matched trials

## val · balanced accuracy (%)

| Model and window | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
|---|---:|---:|---:|---:|
| REVE 0s4s | 60.70 | 60.21 | 59.47 | 60.12 ± 0.62 |
| REVE 1s5s | 46.43 | 43.60 | 25.24 | 38.43 ± 11.50 |
| EEGNet 0s4s | 57.87 | 56.27 | 57.44 | 57.19 ± 0.83 |
| EEGNet 1s5s | 47.97 | 48.40 | 47.48 | 47.95 ± 0.46 |

| Paired difference (pp) | Seed 0 | Seed 1 | Seed 2 | Mean | 95% subject bootstrap CI |
|---|---:|---:|---:|---:|---:|
| REVE 1s5s − REVE 0s4s | -14.26 | -16.61 | -34.22 | -21.70 | [-25.92, -17.21] |
| EEGNet 1s5s − EEGNet 0s4s | -9.90 | -7.87 | -9.96 | -9.24 | [-13.80, -4.61] |
| REVE 0s4s − EEGNet 0s4s | +2.82 | +3.94 | +2.03 | +2.93 | [+0.72, +5.33] |
| REVE 1s5s − EEGNet 1s5s | -1.54 | -4.80 | -22.24 | -9.52 | [-12.97, -6.15] |

Separate seed 2 repeat: 43.43%. Substituting it gives 44.49 ± 1.69% across three seeds.

## test · balanced accuracy (%)

| Model and window | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
|---|---:|---:|---:|---:|
| REVE 0s4s | 66.03 | 64.26 | 65.10 | 65.13 ± 0.88 |
| REVE 1s5s | 49.26 | 44.61 | 25.65 | 39.84 ± 12.51 |
| EEGNet 0s4s | 61.04 | 61.62 | 61.39 | 61.35 ± 0.29 |
| EEGNet 1s5s | 47.29 | 46.06 | 46.65 | 46.66 ± 0.61 |

| Paired difference (pp) | Seed 0 | Seed 1 | Seed 2 | Mean | 95% subject bootstrap CI |
|---|---:|---:|---:|---:|---:|
| REVE 1s5s − REVE 0s4s | -16.77 | -19.65 | -39.45 | -25.29 | [-28.85, -21.57] |
| EEGNet 1s5s − EEGNet 0s4s | -13.75 | -15.56 | -14.74 | -14.69 | [-20.63, -8.85] |
| REVE 0s4s − EEGNet 0s4s | +4.99 | +2.64 | +3.71 | +3.78 | [+1.87, +5.59] |
| REVE 1s5s − EEGNet 1s5s | +1.97 | -1.45 | -20.99 | -6.82 | [-10.35, -3.16] |

Separate seed 2 repeat: 43.78%. Substituting it gives 45.88 ± 2.96% across three seeds.

