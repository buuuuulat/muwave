# Original 0–4 s student diagnostics

The two count files are sufficient to recompute paired participant-bootstrap intervals with a fresh MuWave checkout. The largest v2 student gain over the original EEGNet-8,2 is **+3.98 percentage points** for EEGNet-17k with a coordinate MLP and KD 0.5. Resampling gives a 95% interval of **+2.19 to +5.83 points**. The four-class endpoint pools trials within class and averages the class recalls. Each model retains its original training seeds.

From the MuWave root, rerun the six exploratory v1 contrasts and seventeen v2 contrasts.

```bash
for series in v1 v2; do
    uv run python scripts/diagnostics_bootstrap.py compare "$series" \
        "docs/results/diagnostics/${series}_counts.csv" "runs/diagnostics/${series}_contrasts.csv"
    diff "docs/results/diagnostics/${series}_contrasts.csv" "runs/diagnostics/${series}_contrasts.csv"
done
```

Each row of `*_counts.csv` represents one model configuration and test participant. The four `trials_` columns count trials once. The four `correct_` columns sum correct predictions across the listed seeds. The ensemble row uses the argmax of each trial's mean teacher probabilities. Test participants are paired across configurations. Every resample draws 20 participants with replacement, pools their class counts, averages balanced accuracy over the archived seeds and takes the difference A minus B. `delta_ba`, `ci_low` and `ci_high` are fractions. Defaults are 10,000 resamples, NumPy seed 0 and the 2.5th and 97.5th percentiles. The original journal omits the bootstrap RNG seed and replicate count, so its rounded interval endpoints can differ slightly.

To regenerate counts from the experiment outputs, supply the matching student runs and prepared test dataset.

```bash
for series in v1 v2; do
    uv run python scripts/diagnostics_bootstrap.py collect "runs/students_$series" \
        data/physionet_mi/test.npz "runs/diagnostics/${series}_counts.csv"
    diff "docs/results/diagnostics/${series}_counts.csv" "runs/diagnostics/${series}_counts.csv"
done
```

The published counts use 61 completed v1 runs and 42 completed v2 runs. All 103 test archives matched the recorded trial count, accuracy, balanced accuracy and negative log likelihood. Legacy archives store logits in dataset order. The collector checks the digest of ordered trial IDs and labels against the original test cohort before accepting these archives. New keyed archives are joined by trial ID and checked against the dataset labels.

## Spatial-filter diagnostics

`v2_filters.csv` contains one row for each of the 24 EEGNet checkpoints. Ordinary least squares with an intercept estimates the fraction of across-electrode weight variance explained by a linear function of the three coordinates, separately for each spatial filter. The CSV averages this R² over varying filters and reports the share of total squared weight on the 11 motor electrodes used in the original swap experiment.

```bash
uv run python scripts/diagnostics_filters.py runs/students_v2 runs/diagnostics/v2_filters.csv
```

Across the 12 coordinate-MLP runs, the per-checkpoint mean R² ranges from 0.474 to 0.656 and the share of motor-electrode energy from 14.1% to 17.6%. Free-weight runs have mean R² from 0.041 to 0.093. These figures specify the averaging convention for the filter observation in the journal. Energy measures the fitted weights. To measure changes in predictions when parts of the EEG are replaced, use the test recordings and v2 checkpoints with the original commands below.

```bash
uv run python scripts/check_input_reliance.py runs/students_v2
uv run python scripts/check_input_reliance.py runs/students_v2 --same-class
```

The journal identifies the 11 rim and 11 motor electrodes for the main occlusion protocol. Its separate exploratory posterior check reports the group size without the exact channel list. [Experiment log](../../../EXPERIMENTS.md#2026-11-20--what-the-students-look-at)

## MiniREVE pooling attention

Render all 18 scalp maps and time-patch histograms from the archived test-set means.

```bash
uv run python scripts/plot_pooling_attention.py \
    --archive docs/results/diagnostics/pooling_attention.json \
    --out runs/diagnostics/pooling_attention.png
```

The archive contains the 64 electrode coordinates, sampling window and a 64 × 4 mean attention matrix per seed and configuration, averaged over 1,803 trials. The effective token count is the trial average of exp(entropy) of its 256 pooling weights. The 68k-parameter MiniREVE with REVE positions used 16, 36 and 18 effective tokens across seeds 0–2. The first patch received 93%, 89% and 89% of the weight.

To re-extract these summaries from the original checkpoints and test split, run
`uv run python scripts/plot_pooling_attention.py runs/students_v2 --save-archive runs/diagnostics/pooling_attention.json --out runs/diagnostics/pooling_attention.png`.
