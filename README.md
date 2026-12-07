# MuWave

MuWave distills REVE-Base, a 69-million-parameter EEG model, into small classifiers for four motor imagery tasks on PhysioNet-MI. The repository includes the training code, a pinned fork of the REVE teacher, and an ESP32-S3 inference benchmark.

## Quickstart

With Git, uv and GitHub read access to MuWave and its REVE fork, clone the project and install its locked Python 3.13 environment. Run the remaining commands from the repository root. [SSH setup](docs/reve.md#get-the-teacher-source)

```sh
git clone --recurse-submodules https://github.com/buuuuulat/muwave.git
cd muwave
git config --local submodule.recurse true
uv sync --locked --extra prep --python 3.13
```

**Rebuild the figures and run the checks.** The measurements needed for the report are included in Git. These commands work offline after their dependencies are installed. The tests use short CPU runs. Install a C++ compiler to include the native ESP32-S3 checks.

```sh
uv run muwave report                  # figures and tables in build/report/
uv run --extra prep muwave verify      # regression tests
uv run muwave list                    # browse available commands
```

**Run a student on the prepared data.** Access to the prepared splits requires a Hugging Face account with read permission on the private dataset. Sign in once from the checkout. The download installs the prepared 0–4 s splits and teacher targets in `data/physionet_mi/` (about 1.9 GiB). The smoke run trains one model for two epochs on a subset. Its metrics and summary are written to `runs/quickstart/`.

```sh
export HF_HOME="$PWD/.cache/huggingface"
uv run --extra hub hf auth login
MUWAVE_HF_REPO=buuuuulat/muwave-physionet-mi
uv run --extra hub muwave download "$MUWAVE_HF_REPO" --revision 2c2deef6e7ed6cac8454cf3b739f984741582443
uv run muwave train --smoke --device cpu --models eegnet-4k --pos mlp --alpha 0.5 --exp quickstart
```

**Build the dataset from source instead.** If you have the original soft labels for seeds 0–2 in `data/source/teacher_labels/`, the following command fetches the PhysioNet recordings, verifies them, preprocesses the EEG and joins the labels. Then run the student smoke test above.

```sh
uv run muwave run prepare --teachers data/source/teacher_labels
```

To generate the labels from scratch, run `uv run muwave run crossfit` on a Linux/CUDA machine with access to the REVE weights. This trains 15 teachers and prepares the student data. [Teacher setup](docs/reve.md) · [Data and download guide](docs/artifacts.md)

**Use a trained student.** With access to the private model repository, download the checkpoint used for the EEGNet-17k board benchmark. The archive also contains EEGNet-4k, the full student sweep, three baseline teachers and fifteen cross-fitting teachers. [Model archive](https://huggingface.co/buuuuulat/muwave-models) · [Dataset](https://huggingface.co/datasets/buuuuulat/muwave-physionet-mi)

```sh
uv run --extra hub hf download buuuuulat/muwave-models --revision b6643ae310334f62a1438a0fe5a2cd056f27b253 \
  --include 'students/eegnet-17k_pos-mlp_kd0.5/seed0/*' --include 'students/LICENSE' --local-dir build/models
```

## Results

[Browse the figure gallery](docs/results/README.md) for dataset balance, accuracy, participant adaptation and hardware measurements.

![Test balanced accuracy versus parameter count for EEGNet and MiniREVE students, the REVE teacher and its ensemble](docs/results/students_v2/pareto.png)

The distilled EEGNet-17k has 16,228 parameters and averaged **63.6% test balanced accuracy** across three seeds on the original 0–4 s window. Swapping the first second between trials reduced accuracy to around chance. Cue-related eye movements are a likely confound. [Student results](docs/results/students_v2/) · [Input-reliance experiment](EXPERIMENTS.md#2026-11-20--what-the-students-look-at)

![Batch and streaming decision latency for EEGNet-4k and EEGNet-17k on an ESP32-S3](docs/results/esp32s3/esp_stream.png)

On the ESP32-S3, the 95th-percentile delay from the final scheduled sample to a prediction was **3.669 ms** for EEGNet-4k and **49.537 ms** for EEGNet-17k. Each measurement used 100 streaming replays of prepared input. [Timing protocol and results](docs/results/esp32s3/streaming.md)

## Documentation

- [Command guide](docs/commands.md) — prerequisites, options and outputs for each workflow.
- [Experiment log](EXPERIMENTS.md) — training protocols, measurements and limitations.
- [Research figures and tables](experiments/README.md) — figure inputs, participant analyses and CPU measurements.
- [ESP32-S3 benchmark](benchmarks/esp32s3/README.md) — native verification, firmware build and board measurements.

MuWave code and all 42 student checkpoints are MIT-licensed. Teacher weights, data and third-party components have their own terms. [Software license](LICENSE) · [Student weights license](docs/artifacts/student-weights-LICENSE) · [Sources and asset terms](docs/sources.md)
