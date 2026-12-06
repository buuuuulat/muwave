# Repository Guidelines

## Project structure

MuWave distills the REVE EEG model into smaller classifiers for PhysioNet motor imagery trials. The Python package lives in `src/muwave/`. Add student architectures in `models/students.py`. Use `data.py` for dataset loading, `train.py` for training sweeps, and `summarize.py` to aggregate results across seeds.

Use `scripts/` for dataset preparation, evaluation, and figure generation. The ESP32-S3 inference benchmark lives in `benchmarks/esp32s3/`. Keep datasets in `data/` and checkpoints and raw experiment output in `runs/`. Archive selected figures and tables in `docs/results/` and record their commands and interpretation in `EXPERIMENTS.md`.

## Development commands

Run these commands from the repository root with Python 3.13 or newer.

- `uv sync` creates the project environment from `uv.lock`. Use `uv sync --extra prep` for dataset preparation.
- `uv build` builds the Python source distribution and wheel.
- `uv run python -m muwave.train --smoke --exp smoke_my_change` checks the training pipeline against the prepared dataset in `data/physionet_mi/`. Choose a fresh experiment name for each code revision because training skips completed runs.

## Coding style

Use four spaces for Python indentation, `snake_case` for functions and modules, `PascalCase` for classes, and `UPPER_CASE` for constants. Ruff’s configuration in `pyproject.toml` sets a 120-character line limit and groups imports. Run `ruff check` on the Python files you change.

## Testing and validation

The project uses smoke runs and benchmark verifiers. It has no configured unit-test suite or coverage threshold. After a smoke run, inspect the per-seed `metrics.json` and experiment-level `summary.csv`. Use validation balanced accuracy to select checkpoints. For ESP32-S3 inference changes, follow the host verification steps in `benchmarks/esp32s3/README.md` to compare logits and predicted classes with the reference fixtures.

## Commits and pull requests

Write imperative commit subjects in English, following examples such as `Evaluate one-shot EEG adaptation on Apple Silicon`. In a pull request, describe the change and how you checked it. For experimental results, include the dataset window, seeds, and relevant metrics or figures. Agents must obtain explicit approval before committing, pushing, merging, deploying, or publishing.
