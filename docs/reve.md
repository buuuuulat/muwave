# REVE teacher integration

MuWave records the REVE teacher source in the `reve_eeg` Git submodule. The
student models, distillation loop, data preparation and experiment launchers
live in MuWave. Training students from a prepared teacher-labelled dataset
requires only the MuWave environment.

## Get the teacher source

The [MuWave quickstart](../README.md#quickstart) clones the pinned teacher source along with the project. If you already cloned MuWave without submodules, run this once from the repository root.

```sh
git submodule update --init --recursive
git config --local submodule.recurse true
```

With this setting, `git pull --ff-only` also updates the initialized teacher submodule to the revision recorded by MuWave.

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
