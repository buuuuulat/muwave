# Repository Guidelines

## Project structure

MuWave distills the REVE EEG model into smaller classifiers for PhysioNet motor imagery trials. The Python package lives in `src/muwave/`. Add student architectures in `models/students.py`. Use `data.py` for dataset loading, `train.py` for training sweeps, and `summarize.py` to aggregate results across seeds.

Use `scripts/` for dataset preparation, evaluation, and figure generation. The ESP32-S3 inference benchmark lives in `benchmarks/esp32s3/`. Keep datasets in `data/` and checkpoints and raw experiment output in `runs/`. Archive selected figures and tables in `docs/results/` and record their commands and interpretation in `EXPERIMENTS.md`.

## Development commands

Run these commands from the repository root with Python 3.13 or newer.

- `uv sync --locked` creates the project environment. Use `uv sync --locked --extra prep` for preprocessing.
- `uv run muwave list` shows available workflows. See [the command guide](docs/commands.md) for inputs and examples.
- `uv build` builds the Python source distribution and wheel.
- `uv run muwave train --smoke --device cpu --models eegnet-4k --pos mlp --alpha 0.5 --exp smoke_my_change` checks the training pipeline against the prepared dataset in `data/physionet_mi/`. Choose a fresh experiment name for each code revision because training skips completed runs.

## Coding style

Use four spaces for Python indentation, `snake_case` for functions and modules, `PascalCase` for classes, and `UPPER_CASE` for constants. Ruff’s configuration in `pyproject.toml` sets a 120-character line limit and groups imports. Run `ruff check` on the Python files you change.

## Testing and validation

Run `uv run --extra prep muwave verify` for the offline unittest suite. It covers the REVE gitlink, report generation, synthetic training, participant analyses and native ESP32-S3 verification. Use `uv run muwave report` to rebuild the archived results. After a smoke run, inspect the per-seed `metrics.json` and experiment-level `summary.csv`. Use validation balanced accuracy to select checkpoints. For ESP32-S3 inference changes, follow the host verification steps in `benchmarks/esp32s3/README.md` to compare logits and predicted classes with the reference fixtures.

## Commits and pull requests

Write imperative commit subjects in English, following examples such as `Evaluate one-shot EEG adaptation on Apple Silicon`. In a pull request, describe the change and how you checked it. For experimental results, include the dataset window, seeds, and relevant metrics or figures. Agents must obtain explicit approval before committing, pushing, merging, deploying, or publishing.
