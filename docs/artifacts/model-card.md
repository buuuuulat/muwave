---
license: other
license_name: terms-by-component
license_link: https://huggingface.co/buuuuulat/muwave-models#license
base_model: brain-bzh/reve-base
tags:
- eeg
- motor-imagery
---

# MuWave PhysioNet-MI checkpoints

[MuWave on GitHub](https://github.com/buuuuulat/muwave) · [PhysioNet-MI dataset](https://huggingface.co/datasets/buuuuulat/muwave-physionet-mi) · [Results gallery](https://github.com/buuuuulat/muwave/blob/main/docs/results/README.md)

These research checkpoints classify four imagined movements from a 0–4 s EEG window (64 channels at 200 Hz). Labels 0–3 correspond to left fist, right fist, both fists and both feet. Cue-related eye movements can influence accuracy.

![Test balanced accuracy against parameter count for EEGNet and MiniREVE, with REVE teacher reference scores](./figures/main_figure.png)

Each point shows the mean across three training seeds. Error bars show one standard deviation. On the 0–4 s test set, the distilled EEGNet-17k averaged 63.6% balanced accuracy with 16,228 parameters. [Figure gallery](https://github.com/buuuuulat/muwave/blob/main/docs/results/README.md#student-accuracy-and-training)

| Directory | Contents |
| --- | --- |
| `students/` | All 42 validation-selected checkpoints from the final EEGNet and MiniREVE sweep, with training configs and evaluation metrics. |
| `teachers/` | Three validation-selected REVE-Base classifiers fine-tuned on the full training split. Seed 0 is the reference teacher for the adaptation comparison. |
| `crossfit/` | Fifteen REVE classifiers across three seeds and five subject-wise folds. Fold manifests document the construction of the out-of-fold soft labels. |

## Run a checkpoint

From the [MuWave checkout](https://github.com/buuuuulat/muwave#quickstart), download the prepared dataset and the EEGNet-17k checkpoint, then run one-shot evaluation on CPU.

```sh
uv run --extra hub muwave download buuuuulat/muwave-physionet-mi
uv run --extra hub hf download buuuuulat/muwave-models --include 'students/eegnet-17k_pos-mlp_kd0.5/seed0/*' --include 'students/LICENSE' --local-dir build/models
uv run muwave one-shot --device cpu --runs build/models/students/eegnet-17k_pos-mlp_kd0.5/seed0 --out runs/repro/student17
```

The board benchmark uses the above EEGNet-17k and `students/eegnet-4k_pos-mlp_kd0.5/seed2/`. For full-model adaptation use `teachers/seed0/` with the REVE environment described in MuWave. Training configs can contain paths from the original training machine.

## License

- **Teachers and cross-fit checkpoints** (`teachers/`, `crossfit/`). MuWave adapted REVE-Base by linear probing and fine-tuning on PhysioNet EEGMMIDB. The upstream model is by the BRAIN team at IMT Atlantique and collaborators. The training records identify the model but omit its exact Hub revision. The historical terms require permission to redistribute weights or derivatives. MuWave has not confirmed which redistribution terms apply to these teacher checkpoints. [REVE-Base](https://huggingface.co/brain-bzh/reve-base) · [Archived historical terms](https://huggingface.co/buuuuulat/muwave-models/blob/main/notices/REVE-historical-model-card.md) · [Archived REVE Responsible Use License](https://huggingface.co/buuuuulat/muwave-models/blob/main/notices/REVE-LICENSE.md)
- **Student checkpoints** (`students/`). MuWave releases all 42 EEGNet and MiniREVE student checkpoints under the MIT license. All students were trained from scratch. Twelve used imagery labels alone and thirty used REVE teacher predictions during training. Include the MIT notice when redistributing the weights. [Student weights license](https://huggingface.co/buuuuulat/muwave-models/blob/main/students/LICENSE) · [Training data and citation](https://physionet.org/content/eegmmidb/1.0.0/)
- **Software.** The MuWave training and evaluation code is available under the MIT license. [MuWave software license](https://github.com/buuuuulat/muwave/blob/main/LICENSE)
