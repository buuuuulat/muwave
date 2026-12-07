# Participant-specific batch normalization

The recorded system was an Apple M3 Pro with 18 GB of memory. The evaluation ran on CPU with macOS 27.2.1, Python 3.13.18 and PyTorch 2.10.0.

Run from the project root.

```bash
uv run muwave research adabn
```

The episode assignments and predictions with zero adaptation matched the [one-shot head evaluation](../one_shot_kd_vs_hard/). Each calibration set supplied per-channel batch normalization (BN) means and biased variances. Dropout was disabled and each preceding BN layer used its target statistics. Each mixture started from the checkpoint. Temporal and spatial projections were cached on four CPU threads. For the first validation participant at each checkpoint, a separate PyTorch forward pass checked the cached statistics and the query logits. `sanity.csv` gives the mean absolute change in the running mean of each of the three BN layers on the first draw at λ=1.

The all-unlabeled variant used every early trial once per participant (30–38 on validation and 24–38 on test). The one-shot evaluation supplied the head-only scores. For each variant and checkpoint, validation selected the highest mean participant balanced accuracy (BA). Ties favored the smaller mixing weight λ, then the smaller learning rate.

Of the 15 checkpoints, nine scored below baseline at their best validation setting with AdaBN alone, nine with AdaBN and a head update, and one with all unlabeled trials. [Validation grid](validation_grid.csv)

Test BA (%) with sample SD over three seeds.

| configuration | before_pct_mean | before_pct_std | head_only_pct_mean | head_only_pct_std | adabn_pct_mean | adabn_pct_std | adabn+head_pct_mean | adabn+head_pct_std | adabn-unlabeled-all_pct_mean | adabn-unlabeled-all_pct_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGNet-17k KD | 62.00 | 0.24 | 62.03 | 0.23 | 62.54 | 0.24 | 62.59 | 0.23 | 63.01 | 0.48 |
| EEGNet-17k hard | 61.24 | 0.05 | 61.43 | 0.22 | 61.83 | 0.14 | 61.90 | 0.09 | 62.07 | 0.17 |
| EEGNet-4k KD | 60.97 | 0.42 | 60.94 | 0.48 | 61.08 | 0.53 | 61.07 | 0.57 | 61.19 | 0.54 |
| EEGNet-4k hard | 60.58 | 0.43 | 60.53 | 0.45 | 60.70 | 0.48 | 60.73 | 0.47 | 61.19 | 0.94 |
| EEGNet-8,2 | 58.28 | 0.02 | 58.26 | 0.03 | 58.73 | 0.13 | 58.75 | 0.13 | 59.21 | 0.57 |

Test gain vs before (pp), with 95% percentile intervals over 10,000 paired resamples of 20 participants, averaging the three matched seeds within participant. Counts use numerical ties within 1e-10 pp.

| configuration | variant | mean_pp | median_pp | low_pp | high_pp | improved | unchanged | declined |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGNet-17k KD | head_only | 0.03 | 0.00 | -0.02 | 0.08 | 4 | 15 | 1 |
| EEGNet-17k KD | adabn | 0.53 | 0.41 | -0.00 | 1.19 | 14 | 0 | 6 |
| EEGNet-17k KD | adabn+head | 0.59 | 0.51 | 0.03 | 1.29 | 14 | 0 | 6 |
| EEGNet-17k KD | adabn-unlabeled-all | 1.01 | 0.61 | 0.06 | 2.24 | 12 | 1 | 7 |
| EEGNet-17k hard | head_only | 0.20 | 0.09 | 0.06 | 0.34 | 13 | 3 | 4 |
| EEGNet-17k hard | adabn | 0.59 | 0.38 | 0.04 | 1.23 | 12 | 0 | 8 |
| EEGNet-17k hard | adabn+head | 0.67 | 0.19 | 0.05 | 1.41 | 12 | 0 | 8 |
| EEGNet-17k hard | adabn-unlabeled-all | 0.83 | 0.58 | 0.10 | 1.78 | 15 | 0 | 5 |
| EEGNet-4k KD | head_only | -0.03 | 0.00 | -0.08 | 0.02 | 1 | 14 | 5 |
| EEGNet-4k KD | adabn | 0.11 | 0.08 | -0.62 | 0.86 | 11 | 0 | 9 |
| EEGNet-4k KD | adabn+head | 0.10 | 0.05 | -0.62 | 0.87 | 10 | 0 | 10 |
| EEGNet-4k KD | adabn-unlabeled-all | 0.22 | -0.17 | -0.65 | 1.13 | 8 | 1 | 11 |
| EEGNet-4k hard | head_only | -0.05 | -0.01 | -0.17 | 0.07 | 7 | 3 | 10 |
| EEGNet-4k hard | adabn | 0.12 | 0.17 | -0.33 | 0.60 | 11 | 0 | 9 |
| EEGNet-4k hard | adabn+head | 0.14 | 0.17 | -0.34 | 0.67 | 10 | 0 | 10 |
| EEGNet-4k hard | adabn-unlabeled-all | 0.60 | 0.52 | -0.38 | 1.60 | 12 | 2 | 6 |
| EEGNet-8,2 | head_only | -0.02 | 0.03 | -0.14 | 0.10 | 11 | 0 | 9 |
| EEGNet-8,2 | adabn | 0.45 | 0.22 | -0.25 | 1.25 | 11 | 0 | 9 |
| EEGNet-8,2 | adabn+head | 0.47 | 0.15 | -0.25 | 1.32 | 11 | 1 | 8 |
| EEGNet-8,2 | adabn-unlabeled-all | 0.93 | 0.57 | 0.13 | 1.87 | 13 | 1 | 6 |
