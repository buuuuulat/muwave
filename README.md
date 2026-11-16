# MuWave

Distilling the REVE EEG foundation model (69M parameters) into tiny students on PhysioNet-MI.

- `EXPERIMENTS.md`: setup, commands for every experiment, results.
- `src/muwave/models/students.py`: all students (EEGNet, MiniREVE) and their position-encoding variants.
- `src/muwave/train.py`: training and distillation sweeps; `src/muwave/summarize.py`: results table over seeds.
- `src/muwave/data.py`, `metrics.py`, `plots.py`: data loading and checks, metrics, diagnostics plots.
- `scripts/`: dataset preprocessing and merging of the teachers' soft labels.

```bash
uv sync
uv run python -m muwave.train --smoke --exp smoke   # quick check of the whole pipeline
uv run python -m muwave.train --exp students_v1     # the full sweep, see EXPERIMENTS.md
```
