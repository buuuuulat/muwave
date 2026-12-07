# Post-hoc sensitivity using seeds 0 and 1

| Split | Model | 0–4 s | 1–5 s | Shift (pp) |
|---|---|---:|---:|---:|
| val | REVE | 60.45 | 45.02 | -15.44 |
| val | EEGNet | 57.07 | 48.19 | -8.88 |
| test | REVE | 65.14 | 46.94 | -18.21 |
| test | EEGNet | 61.33 | 46.67 | -14.66 |

| Split | Window | REVE minus EEGNet (pp) |
|---|---|---:|
| val | 0s4s | +3.38 |
| val | 1s5s | -3.17 |
| test | 0s4s | +3.81 |
| test | 1s5s | +0.26 |
