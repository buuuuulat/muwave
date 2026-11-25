# MuWave

Distilling the REVE EEG foundation model (69M parameters) into tiny students on PhysioNet-MI.

- `EXPERIMENTS.md`: setup, commands for every experiment, results.
- `src/muwave/models/students.py`: all students (EEGNet, MiniREVE) and their position-encoding variants.
- `src/muwave/train.py`: training and distillation sweeps; `src/muwave/summarize.py`: results table over seeds.
- `src/muwave/data.py`, `metrics.py`, `plots.py`: data loading and checks, metrics, diagnostics plots.
- `scripts/`: building the dataset folder (`preprocess_physionet_mi.py`, then `build_dataset.py`), the paper's
  figures (`plot_main_figure.py`), and what the trained students look at (`plot_pooling_attention.py`,
  `check_input_reliance.py`).

For the **equal-length 0–4 s versus 1–5 s comparison**, see the [full REVE and supervised EEGNet protocol](EXPERIMENTS.md#2026-11-25--equal-length-windows-for-full-reve-and-supervised-eegnet). One server launcher prepares both datasets, trains each model on three seeds and writes the paired report. The experiment log also records the separate repeat of REVE seed 2 on the 1–5 s window.

For the **1–4 s** experiment, follow the two GPU stages in
[EXPERIMENTS.md](EXPERIMENTS.md#2026-11-21--retraining-on-14-s-after-the-cue). The first prepares the EDFs, trains
the cross-fitted teachers and packages the results. Start the second after reviewing the teachers.

For the original **0–4 s** students, training reads only `data/physionet_mi/` (trials and teacher labels, 1.9 GB). `data/source/` holds what
it is built from and `data/teachers/` the archived teacher runs; neither is needed on the training machine.

```bash
uv sync
uv run python -m muwave.train --smoke --exp smoke   # quick check of the whole pipeline
uv run python -m muwave.train --exp students_v1     # the full sweep, see EXPERIMENTS.md
```
