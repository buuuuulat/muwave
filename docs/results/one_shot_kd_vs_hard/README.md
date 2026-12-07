# Distillation and one-shot head adaptation

The recorded system was an Apple M3 Pro with 18 GB of memory. The evaluation ran on CPU with macOS 27.2.1, Python 3.13.18 and PyTorch 2.10.0.

Run from the project root.

```bash
uv run muwave research one-shot
```

Each participant contributed 20 calibration draws with one trial per class. For each draw, one SGD step updated the classifier head. Feature extraction used four CPU threads and batches of eight. Validation selected the learning rate for each checkpoint. The episode assignments, predictions before and after adaptation, balanced accuracy, gains and learning rates matched the historical MPS evaluation for both reference checkpoints.

Test balanced accuracy (BA) weights participants equally. Scores are percentages, gains are percentage points (pp), and SD is the sample standard deviation over three training seeds.

| configuration | before_pct_mean | before_pct_std | after_pct_mean | after_pct_std | gain_pp_mean | gain_pp_std |
| --- | --- | --- | --- | --- | --- | --- |
| EEGNet-17k KD | 62.00 | 0.24 | 62.03 | 0.23 | 0.03 | 0.02 |
| EEGNet-17k hard | 61.24 | 0.05 | 61.43 | 0.22 | 0.20 | 0.19 |
| EEGNet-4k KD | 60.97 | 0.42 | 60.94 | 0.48 | -0.03 | 0.06 |
| EEGNet-4k hard | 60.58 | 0.43 | 60.53 | 0.45 | -0.05 | 0.08 |
| EEGNet-8,2 | 58.28 | 0.02 | 58.26 | 0.03 | -0.02 | 0.05 |

Paired differences average the three matched seeds within each participant. The 95% intervals use 10,000 participant bootstrap resamples with NumPy seed 0.

| contrast | metric | mean_pp | median_pp | low_pp | high_pp | improved | unchanged | declined |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EEGNet-17k KD minus EEGNet-17k hard | before_pct | 0.76 | 0.63 | -0.22 | 1.75 | 13 | 0 | 7 |
| EEGNet-17k KD minus EEGNet-17k hard | after_pct | 0.60 | 0.58 | -0.43 | 1.63 | 12 | 0 | 8 |
| EEGNet-17k KD minus EEGNet-17k hard | gain_pp | -0.17 | -0.09 | -0.33 | -0.01 | 6 | 2 | 12 |
| EEGNet-4k KD minus EEGNet-4k hard | before_pct | 0.39 | -0.05 | -0.58 | 1.41 | 9 | 1 | 10 |
| EEGNet-4k KD minus EEGNet-4k hard | after_pct | 0.41 | -0.02 | -0.52 | 1.42 | 10 | 0 | 10 |
| EEGNet-4k KD minus EEGNet-4k hard | gain_pp | 0.03 | 0.01 | -0.10 | 0.15 | 10 | 2 | 8 |
| EEGNet-17k KD minus EEGNet-8,2 | after_pct | 3.77 | 3.89 | 1.47 | 6.23 | 14 | 0 | 6 |

Per-checkpoint scores and selected learning rates are in `per_checkpoint.csv`. The evaluator writes balanced accuracy as a fraction in `evaluation/summary.csv`. Git includes the episode manifests, numeric summaries and prediction digests for the reference checks. The optional Hugging Face `one-shot` group restores the individual NPZ predictions. [Artifact guide](../../artifacts.md)
