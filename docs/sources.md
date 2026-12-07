# Sources and research assets

MuWave code is released under the [MIT license](../LICENSE). The table records the
sources and terms for the other components.

| Component | Origin and reuse information |
| --- | --- |
| Teacher training and inference | MuWave uses a modified fork of REVE. The submodule carries the upstream copyright, MIT license and citation. [Fork provenance](reve.md) · [License](../reve_eeg/LICENSE) · [Citation](../reve_eeg/CITATION.cff) |
| Pretrained teacher weights and electrode positions | REVE-Base and its position bank are obtained from the model publisher. The local model card records access and redistribution conditions for weights and derivatives. The 64 coordinates in MuWave's montage follow the REVE position bank. [Model card](../reve_eeg/hf/reve-base/README.md) · [Position bank](../reve_eeg/hf/reve-positions/README.md) |
| Motor imagery trials | PhysioNet EEG Motor Movement/Imagery Dataset, release 1.0.0. Download the source EDFs from the release and cite the authors and PhysioNet as requested there. [Release, citation and usage terms](https://physionet.org/content/eegmmidb/1.0.0/) |
| Preprocessing | The PhysioNet script adapts CBraMod via REVE. The MuWave license retains both copyright notices. [Implementation](../scripts/preprocess_physionet_mi.py) · [CBraMod license](https://github.com/wjq-learning/CBraMod/blob/main/LICENSE) · [REVE license](../reve_eeg/LICENSE) |
| MuWave measurements and training artifacts | Git contains the aggregate measurements and compact inputs for the offline reports. Prepared trial arrays and one-shot prediction files can be restored separately. The artifact guide lists the contents and prerequisites for each group. [Dataset license terms](artifacts/dataset-card.md#license) · [Checkpoint license terms](artifacts/model-card.md#license) · [Artifact guide](artifacts.md) |

Use the historical environment and protocol recorded for each measurement when interpreting
numerical differences. In particular, the student, REVE and Mac timing environments have separate
dependency records. [CPU benchmark environment](results/cpu_benchmark/environment.json)
