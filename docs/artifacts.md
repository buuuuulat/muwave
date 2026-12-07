# Research files on Hugging Face

MuWave keeps scripts, summary tables and figures in Git. The prepared EEG splits and individual prediction arrays are distributed separately. The offline report and regression suite run directly from the checkout.

## Download

Both Hugging Face repositories are private. Sign in with an account that has read access, then run these commands from the MuWave checkout. [Dataset](https://huggingface.co/datasets/buuuuulat/muwave-physionet-mi) · [Model weights](https://huggingface.co/buuuuulat/muwave-models)

```sh
MUWAVE_HF_REPO=buuuuulat/muwave-physionet-mi
uv run --extra hub muwave download "$MUWAVE_HF_REPO"
uv run --extra hub muwave download "$MUWAVE_HF_REPO" --group one-shot
```

| Group | Download | Destination and use |
| --- | ---: | --- |
| `dataset` (default) | 2.02 GB | Three original 0–4 s EEG splits and two metadata files in `data/physionet_mi/`. Ready for student training and evaluation. |
| `one-shot` | 0.52 MB | Predictions for 15 student checkpoints on validation and test, restored under `docs/results/one_shot_kd_vs_hard/evaluation/`. |

Append `--revision COMMIT` to select an immutable Hub revision. For restricted datasets, supply a read token via the `HF_TOKEN` environment variable. The client keeps its download state in the project’s `.cache/` by default. [Hub downloads and revisions](https://huggingface.co/docs/huggingface_hub/guides/download)

Rerun the same command after an interruption. MuWave checks existing files, downloads missing files, verifies sizes and SHA-256 digests, and then installs them. A matching historical dataset gains the missing metadata. A conflicting local file stops the command before installation. The manifest identifies the exact release bytes expected by this checkout. [File manifest](artifacts/files.csv)

## Prepare the dataset repository

From a checkout with the original prepared splits and one-shot predictions, assemble a fresh local directory.

```sh
uv run python scripts/stage_hf_dataset.py --out build/hf-dataset
```

The command stages the manifest files, verifies their digests and includes the dataset card and its class-distribution figure. To refresh the figure after changing the prepared splits, run `uv run python scripts/plot_dataset_distribution.py --out docs/artifacts/figures/class-distribution.png` before staging. The directory preserves the relative paths used by the downloader. Model checkpoints are distributed in the separate private model repository. Raw EDFs, caches and the manuscript are excluded from the dataset bundle. Keep the PhysioNet attribution with the data. Before distributing the teacher probabilities, confirm the applicable REVE terms for the model revision used to generate them. The fork preserves the historical model card. [Dataset card](artifacts/dataset-card.md) · [Historical REVE terms](../reve_eeg/hf/reve-base/README.md) · [Current REVE model card](https://huggingface.co/brain-bzh/reve-base)
