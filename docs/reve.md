# REVE teacher integration

MuWave records the REVE teacher source in the `reve_eeg` Git submodule. The
student models, distillation loop, data preparation and experiment launchers
live in MuWave. Training students from a prepared teacher-labelled dataset
requires only the MuWave environment.

## Get the teacher source

Clone the complete checkout for teacher training or evaluation.

```bash
git clone --recurse-submodules https://github.com/buuuuulat/muwave.git
cd muwave
git submodule status -- reve_eeg
```

GitHub access to the MuWave fork is required. If you use SSH credentials, clone the parent and configure the submodule URL locally before the first update.

```bash
git clone git@github.com:buuuuulat/muwave.git
cd muwave
git config --local submodule.reve_eeg.url git@github.com:buuuuulat/reve_eeg.git
git submodule update --init --recursive
git config --local submodule.recurse true
```

In an existing MuWave clone, run the following from the repository root.

```bash
git submodule update --init --recursive -- reve_eeg
```

For the registered HTTPS URL, pull the parent branch, sync its
registered URL and check out the revision recorded by the parent.

```bash
git pull --ff-only
git submodule sync --recursive
git submodule update --init --recursive
```

To make routine pulls in this clone recurse into initialized submodules, run
`git config --local submodule.recurse true` once. For a single pull, use
`git pull --ff-only --recurse-submodules`.

A leading space in `git submodule status` means the checked-out revision
matches MuWave. A leading `-` means the module needs initialization. A
leading `+` means the checkout is at another revision. Use
`git -C reve_eeg status` to inspect work in the module before updating.
Detached HEAD is the normal state of a freshly initialized submodule.

## Runtime and assets

The teacher code has a separate lockfile. Install its environment from the
repository root when preparing to run full REVE.

```bash
uv sync --project reve_eeg --locked --python 3.13
```

Fine-tuning and cross-fitting start from `brain-bzh/reve-base` and look up the
electrode montage in `brain-bzh/reve-positions`. Request access with your own
Hugging Face account where required and supply credentials through your local
Hugging Face setup. The historical trainer loads both by Hub ID without an
explicit Hub revision. Record the resolved snapshot IDs together with the
Git revision when reproducing a run. Consult the model card for the terms
covering weights and derivatives. [REVE-Base model card](https://huggingface.co/brain-bzh/reve-base)

The matching source checkout and Python environment are sufficient to
construct the REVE classifier from an existing Hydra config and full
fine-tuned checkpoint for the MuWave adaptation scripts. Data, teacher
checkpoints and the generated `.venv` are local assets. Experiment-specific
inputs and commands are in the [MuWave experiment log](../EXPERIMENTS.md).

## Code provenance

The historical teacher workflows use the MuWave author's REVE fork. Its
revision `8e9ecf5bac8b561249eb823f933aafbd5f66762d` descends from the
upstream revision `06a7059a07c3dabd80aee60c3dbc1eca4bdbe1c7`. The current
pin for any MuWave checkout can be inspected with
`git ls-files --stage -- reve_eeg`. The `160000` entry contains the fork
commit. [Upstream REVE](https://github.com/elouayas/reve_eeg) · [Fork changes](https://github.com/buuuuulat/reve_eeg/compare/06a7059...8e9ecf5)

| Component | Origin and role |
| --- | --- |
| Encoder, classifier, position bank, pretraining and downstream tasks | REVE upstream supplies the model definitions, data loaders and Hydra config tree. |
| `src/dt_cross_fitting.py` and `src/configs/config_dt_cross_fitting.yaml` in the fork | The fork trains teachers on subject-wise folds, saves out-of-fold predictions on train, and ensembles the teachers on validation and test. |
| `src/training_plots.py` and `EXPERIMENTS.md` in the fork | The fork produces diagnostics and records teacher ablations, soft-label quality and the original commands. |
| `src/dt.py` and `src/downstream_tasks/position_utils.py` in the fork | The fork adjusts gradient scaling, applies head dropout by training stage and resolves model cache paths across Hydra working directories. |

The upstream code includes its MIT notice and citation metadata. Historical
0–4 s cross-fitting manifests record a working tree with local changes.
Keep the original manifests and keyed predictions when comparing new runs.
[REVE license](../reve_eeg/LICENSE) · [REVE citation](../reve_eeg/CITATION.cff) · [Historical teacher experiments](../reve_eeg/EXPERIMENTS.md)
