# Full REVE trained on 0–4 s and 1–4 s

Each of the three full REVE models per window uses all 70 training subjects. `per_seed.csv` contains the uncalibrated validation and test balanced accuracy from the six archived best checkpoints. The two windows use the same historical trial IDs and labels. `cohort.json` records the participants, trial counts and SHA-256 of sorted key/label lines for each split.

Run `uv run python scripts/full_window_report.py docs/results/full_reve_windows/per_seed.csv --out build/report/full_reve_windows` to rebuild the paired table. To read results of new training runs, replace the CSV with the directory containing `physio_mixup_last_ft10` and `physio_mixup_last_ft10_1s4s`.
