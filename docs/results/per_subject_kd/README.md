# Effect of distillation on individual test participants

The recorded system was an Apple M3 Pro with 18 GB of memory. The evaluation ran on CPU with macOS 27.2.1, Python 3.13.18 and PyTorch 2.10.0.

Run from the project root.

```bash
uv run muwave research per-subject
```

The analysis covers all 1,803 trials from 20 test participants, including the early recording runs. CPU inference in dataset order matched 14 of 15 student logit archives row by row (absolute and relative tolerances of 0.001). The analysis used archived logits for the 14 matching runs and recomputed logits for the remaining run. For each participant, balanced accuracy gives equal weight to each of the four classes. Student scores average the three training seeds. We evaluated REVE seed 0 on CPU in batches of eight. Its pooled balanced accuracy (65.17%) matches the archived score.

| configuration | mean_pct | min_pct | q25_pct | median_pct | max_pct | below_50 |
| --- | --- | --- | --- | --- | --- | --- |
| EEGNet-17k KD | 63.57 | 40.94 | 51.62 | 66.61 | 92.27 | 3 |
| EEGNet-17k hard | 62.71 | 41.50 | 51.37 | 63.51 | 92.25 | 4 |
| EEGNet-4k KD | 62.54 | 40.16 | 50.77 | 64.99 | 93.70 | 5 |
| EEGNet-4k hard | 61.86 | 41.34 | 51.59 | 63.49 | 90.50 | 4 |
| EEGNet-8,2 | 59.62 | 34.17 | 48.09 | 62.39 | 91.86 | 6 |
| REVE-Base | 65.05 | 41.29 | 51.61 | 63.75 | 93.30 | 3 |

Paired differences in pp. Percentile intervals resample 20 participants 10,000 times with NumPy seed 0, after averaging matched seeds. Counts compare unrounded values (numerical ties within 1e-10 pp).

| configuration | mean_pp | median_pp | low_pp | high_pp | improved | unchanged | declined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EEGNet-17k KD minus EEGNet-17k hard | 0.86 | 0.53 | -0.03 | 1.73 | 13 | 0 | 7 |
| EEGNet-4k KD minus EEGNet-4k hard | 0.68 | 0.19 | -0.20 | 1.56 | 12 | 0 | 8 |
| EEGNet-17k KD minus EEGNet-8,2 | 3.95 | 3.53 | 2.14 | 5.83 | 16 | 0 | 4 |
