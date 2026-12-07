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

These research checkpoints classify four imagined movements from a 0–4 s EEG window (64 channels at 200 Hz). Labels 0–3 correspond to left fist, right fist, both fists and both feet. Cue-related eye movements can influence accuracy.

| Directory | Contents |
| --- | --- |
| `students/` | All 42 validation-selected checkpoints from the final EEGNet and MiniREVE sweep, with training configs and evaluation metrics. |
| `teachers/` | Three validation-selected REVE-Base classifiers fine-tuned on the full training split. Seed 0 is the reference teacher for the adaptation comparison. |
| `crossfit/` | Fifteen REVE classifiers across three seeds and five subject-wise folds. Fold manifests document the construction of the out-of-fold soft labels. |

## Run a checkpoint

From the [MuWave checkout](https://github.com/buuuuulat/muwave), download the prepared [dataset](https://huggingface.co/datasets/buuuuulat/muwave-physionet-mi) and a single student. Use a Hub login with read access.

```sh
uv run --extra hub muwave download buuuuulat/muwave-physionet-mi
uv run --extra hub hf download buuuuulat/muwave-models --include 'students/eegnet-17k_pos-mlp_kd0.5/seed0/*' --local-dir build/models
uv run muwave one-shot --device cpu --runs build/models/students/eegnet-17k_pos-mlp_kd0.5/seed0 --out runs/repro/student17
```

The board benchmark uses the above EEGNet-17k and `students/eegnet-4k_pos-mlp_kd0.5/seed2/`. For full-model adaptation use `teachers/seed0/` with the REVE environment described in MuWave. Training configs can contain paths from the original training machine.

## License

- **Teachers and cross-fit checkpoints** (`teachers/`, `crossfit/`). MuWave adapted REVE-Base by linear probing and fine-tuning on PhysioNet EEGMMIDB. The upstream model is by the BRAIN team at IMT Atlantique and collaborators. The training records identify the model but omit its exact Hub revision. The historical terms require permission to redistribute weights or derivatives. Public redistribution of these checkpoints is pending confirmation of the applicable terms. [REVE-Base](https://huggingface.co/brain-bzh/reve-base) · [Archived historical terms](https://huggingface.co/buuuuulat/muwave-models/blob/main/notices/REVE-historical-model-card.md) · [Archived REVE Responsible Use License](https://huggingface.co/buuuuulat/muwave-models/blob/main/notices/REVE-LICENSE.md)
- **Student checkpoints** (`students/`). MuWave trained EEGNet and MiniREVE students on imagery labels. Distilled runs also used predictions from the REVE teachers. This private release grants no separate redistribution license for the student weights. [Training data and citation](https://physionet.org/content/eegmmidb/1.0.0/)
- **Software.** The MuWave training and evaluation code is available under the MIT license. [MuWave software license](https://github.com/buuuuulat/muwave/blob/main/LICENSE)
