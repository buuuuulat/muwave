# Matched four-second windows

The original experiment fits three independently initialized models at each combination of architecture (full REVE or supervised EEGNet-17k) and window (0–4 s or 1–5 s). Every comparison uses the same trials on both windows. The separate REVE seed 2 repeat at 1–5 s is labelled `repeat2`.

`participant_confusions.csv` is a compact reduction of the saved validation and test predictions. Each row gives the counts predicted in each class for one subject, true class, seed, model and window. The aggregation checked the ordered trial IDs and labels against the paired-trial manifest and the resulting balanced accuracy against the metric for each checkpoint. The table supports the original subject-level paired bootstrap and both figures without a model download.

Run `uv run python scripts/paired_report.py docs/results/paired_windows --out build/report/paired_windows` from the project root. For a fresh training run, pass its output directory containing `trials.csv` in place of the archive. The report includes the original paired comparison, separate seed 2 repeat when available, and post-hoc first-two-seed sensitivity. See the [experiment log](../../../EXPERIMENTS.md) for cohort selection and hardware requirements.
