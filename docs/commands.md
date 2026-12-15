# Command guide

Run commands from the MuWave checkout after the [initial setup](../README.md#quickstart). Examples use `uv run muwave` to select the project environment. With `.venv` active you can type `muwave` directly.

## Find a command

| Command | What it does |
| --- | --- |
| `uv run muwave list` | Browse workflows with descriptions and example invocations. |
| `uv run muwave -h` | Show the top-level syntax and command groups. |
| `uv run muwave run prepare --help` | Show arguments for one data recipe. Use the same pattern for a training recipe, research task or benchmark. |

## Check the project and rebuild results

```sh
uv run --extra prep muwave verify
uv run muwave report
```

`verify` uses synthetic EEG, short CPU fits and archived measurements. The `prep` extra enables the LMDB and preprocessing checks. A C++ compiler enables the native firmware checks. `report` rebuilds the published student comparisons, window comparisons, participant analyses and ESP32-S3 results in `build/report/`. Supply `--out DIR` to choose another output directory. Both commands work offline after setup.

To package the Python code, run `uv build`. It writes a wheel and source archive to `dist/`. Use the Git checkout for workflows that read the experiment scripts and archived measurements.

## Prepare data and train

To train on the prepared 0–4 s splits, download the [PhysioNet-MI dataset](https://huggingface.co/datasets/buuuuulat/muwave-physionet-mi) with `uv run --extra hub muwave download buuuuulat/muwave-physionet-mi`. Add `--revision COMMIT` to select a specific release. The other route builds the splits from the PhysioNet recordings and three sets of teacher targets. [Quickstart](../README.md#quickstart) · [Release files](artifacts.md)

Each recipe below follows `uv run muwave run`. Teachers use REVE-Base and its electrode positions on a Linux/CUDA machine. The launchers prepare the locked environments. Check access to the upstream [REVE-Base weights](https://huggingface.co/brain-bzh/reve-base) before training teachers. Student recipes use an existing dataset and default to CUDA. Full training recipes can take hours. [REVE setup and assets](reve.md)

| Recipe | Inputs and result |
| --- | --- |
| `prepare --teachers data/source/teacher_labels` | Build the original 0–4 s student dataset from EEGMMIDB and three saved sets of soft labels. Creates `data/physionet_mi/`. With existing cross-fitting runs in `runs/teachers_0s4s/`, use `prepare`. |
| `crossfit` | Train five subject-wise folds for each of three seeds, then build `data/physionet_mi/` from their predictions. |
| `teachers` | Fine-tune the three full-data 0–4 s teacher baselines in `data/teachers/physio_mixup_last_ft10/`. |
| `students-v1`, `students-v2` | Repeat the completed exploratory fits or the three-seed comparison on the original data. Outputs go to `runs/students_v1/` or `runs/students_v2/`. |
| `full-1s4s`, `crossfit-1s4s`, `students-1s4s` | Train the full-data teacher baseline, generate new soft labels and data, or train students on the cropped 1–4 s window. Run cross-fitting before training students. |
| `paired-prepare` | Prepare the matching 0–4 s and 1–5 s trials under `data/source/paired_0s4s_1s5s/` on Linux. |
| `paired-windows` | Prepare those paired trials, train REVE and EEGNet, and write the comparison under `runs/physionet_mi_paired_0s4s_1s5s/`. |
| `paired-repeat` | Repeat the 1–5 s REVE seed 2 and update the comparison after the paired run. |

For a quick check on your own prepared dataset, fit a single small student for two epochs on 256 trials. Use a fresh experiment name when changing the inputs or training settings.

```sh
uv run muwave train --smoke --device cpu --models eegnet-4k --pos mlp --alpha 0.5 --exp smoke_local
uv run muwave summarize runs/smoke_local
```

`train` saves checkpoints, per-seed metrics and a sweep summary under `runs/<exp>/`. `summarize` rebuilds the CSV, Markdown and plot from completed runs, including historical metric archives. For paired-window recipes, `--out DIR` starts a separate series when the data or REVE revision has changed. Use `uv run muwave train --help` for model, seed, device and optimizer options. [Training protocol and data layout](../EXPERIMENTS.md)

## Evaluate adaptation

Use the prepared 0–4 s dataset. For comparisons including the REVE teacher, install its environment and restore its checkpoint with the matching Hydra config. These are the three checkpoints used in the published comparison. Run the examples in the same shell.

```sh
uv sync --locked --project reve_eeg
student17=runs/students_v2/eegnet-17k_pos-mlp_kd0.5/seed0
student4=runs/students_v2/eegnet-4k_pos-mlp_kd0.5/seed2
teacher=data/teachers/physio_mixup_last_ft10/seed0
uv run muwave one-shot --runs "$student17" "$student4" "$teacher" --device mps --out runs/repro/one_shot
```

`one-shot` updates the last layer using one labelled trial per class and measures performance on later trials from the same participant. It writes the shared draws, predictions and per-participant scores under `--out`. Use `--device cpu` for a CPU run. Use a fresh output directory for a new evaluation.

```sh
uv run muwave run few-shot runs/repro/few_shot mps
uv run muwave few-shot --runs "$student17" "$student4" "$teacher" --device mps --shots 6 --out runs/repro/few_shot/6shot
```

`run few-shot` repeats the registered Mac experiment with the three checkpoints above. It compares head-only and full-model updates for one trial per class, extending to two and three if the stopping rule calls for it. Use `uv run muwave run few-shot runs/few_shot_cpu cpu` for a separate CPU series. The `few-shot` command runs a chosen number of shots on your selected checkpoints. The six-shot run above completes the published series. [Protocol and stopping rule](results/few_shot_0s4s_mps/README.md)

To plot fresh results, build the wider learning-rate reference used by the few-shot comparison, then run the plotters.

```sh
uv run muwave one-shot --runs "$student17" "$student4" "$teacher" --device mps \
  --rates 0.0001 0.001 0.01 0.03 0.1 --out runs/repro/wide_head
uv run python scripts/plot_one_shot.py runs/repro/one_shot --labels EEGNet-17k EEGNet-4k REVE-Base
uv run python scripts/plot_few_shot.py runs/repro/few_shot \
  --wide-head runs/repro/wide_head --labels EEGNet-17k EEGNet-4k REVE-Base \
  --out runs/repro/few_shot/figures
```

## Research analyses

Each task follows `uv run muwave research`. The report works directly from the archive. For new evaluations, restore the dataset and checkpoints listed in the [research guide](../experiments/README.md).

| Task | Result |
| --- | --- |
| `report` | Write 11 figures as PDF and PNG and eight CSV tables to `build/research/`. |
| `collect` | Extract compact report inputs from the original full 0–4 s experiment runs into `build/research_inputs/`. |
| `one-shot` | Compare knowledge distillation with hard labels on shared calibration trials for 15 student checkpoints. |
| `adabn` | Evaluate participant-specific batch normalization using the preceding one-shot results. |
| `per-subject` | Compare test accuracy across participants for each model. |
| `cpu` | Measure inference latency and memory in fresh processes on an idle Mac. |

The four evaluations write to `runs/research/`. To use them in a report, run `uv run muwave research report --research-results runs/research --out build/research-new`. See the separate [student diagnostics](results/diagnostics/README.md) for bootstrap comparisons, electrode filters, input reliance and attention plots.

## ESP32-S3

Each task follows `uv run muwave benchmark`. Only serial capture and firmware upload require a connected board. The [hardware guide](../benchmarks/esp32s3/README.md) has the full commands, board configuration and reference tolerances.

| Task | Inputs and result |
| --- | --- |
| `report` | Rebuild batch and streaming CSVs from recorded UART logs into `build/esp32s3/report/`. |
| `export` | Export FP32 firmware fixtures from trained EEGNet checkpoints and the validation dataset. |
| `precision` | Export reduced-precision fixtures, calibrate on training trials and score the validation set. |
| `impulse` | Measure checkpoint sensitivity to impulses at the edges of the window. |
| `host` | Compile and run all three native C++ checks after `export` and `precision`. |
| `capture PORT LOG` | Save serial output from a board running the benchmark to a fresh log. Requires pyserial. |
| `streaming-summary UART_LOG BATCH_CSV OUT_CSV` | Validate a streaming log and summarize it against the batch measurements. |
