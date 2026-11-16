"""Preprocess the PhysioNet EEG Motor Movement/Imagery dataset (eegmmidb) into an LMDB of 4 s motor imagery trials.

Adapted from https://github.com/wjq-learning/CBraMod (via the REVE fork's preprocessing_physio.py, "reve" variant).
The output is identical to that script, so teacher soft labels can be joined by key.

    uv run --extra prep python scripts/preprocess_physionet_mi.py \
        --raw data/downstream/PhysioNet-MI/raw --out data/downstream/PhysioNet-MI/processed

Subjects S001..S109 sorted by name: first 70 train, next 19 val, last 20 test. Motor imagery runs only:
04/08/12 (left fist, right fist -> labels 0, 1) and 06/10/14 (both fists, both feet -> labels 2, 3); rest (T0) is
dropped. Each record: key f"{subject}R{run}-{i}" with i the epoch index within the run (rest epochs included),
value pickle.dumps({"sample": float64 [64, 800] in uV at 200 Hz, "label": int}). The record "__keys__" holds
pickle.dumps({"train": [...], "val": [...], "test": [...]}) with the keys in insertion order.
"""

import argparse
import os
import pickle

import lmdb
import mne


RUNS = ["04", "06", "08", "10", "12", "14"]
LEFT_RIGHT_RUNS = ["04", "08", "12"]  # events 2, 3 = left, right fist; the other runs: 2, 3 = both fists, both feet
REST_EVENT = 1

# EDF channel names are padded with dots to 4 characters, e.g. "Fc5.", "C3..", "T10."
CHANNELS = [
    f"{name:.<4}"
    for name in [
        "Fc5",
        "Fc3",
        "Fc1",
        "Fcz",
        "Fc2",
        "Fc4",
        "Fc6",
        "C5",
        "C3",
        "C1",
        "Cz",
        "C2",
        "C4",
        "C6",
        "Cp5",
        "Cp3",
        "Cp1",
        "Cpz",
        "Cp2",
        "Cp4",
        "Cp6",
        "Fp1",
        "Fpz",
        "Fp2",
        "Af7",
        "Af3",
        "Afz",
        "Af4",
        "Af8",
        "F7",
        "F5",
        "F3",
        "F1",
        "Fz",
        "F2",
        "F4",
        "F6",
        "F8",
        "Ft7",
        "Ft8",
        "T7",
        "T8",
        "T9",
        "T10",
        "Tp7",
        "Tp8",
        "P7",
        "P5",
        "P3",
        "P1",
        "Pz",
        "P2",
        "P4",
        "P6",
        "P8",
        "Po7",
        "Po3",
        "Poz",
        "Po4",
        "Po8",
        "O1",
        "Oz",
        "O2",
        "Iz",
    ]
]
SFREQ = 200
N_SAMPLES = 800  # 4 s at 200 Hz
MAP_SIZE = 8 << 30  # the full dataset takes about 4.2 GB


def load_run(path: str):
    """Returns the epochs of one run as (data [n_epochs, 64, 800] in uV, event codes [n_epochs])."""
    raw = mne.io.read_raw_edf(path, preload=True)
    raw.pick_channels(CHANNELS, ordered=True)
    if raw.info["bads"]:
        raw.interpolate_bads()
    raw.set_eeg_reference(ref_channels="average")
    raw.filter(l_freq=0.3, h_freq=None)
    raw.notch_filter(60)
    raw.resample(SFREQ)
    events, event_id = mne.events_from_annotations(raw)
    epochs = mne.Epochs(raw, events, event_id, tmin=0, tmax=4.0 - 1.0 / raw.info["sfreq"], baseline=None, preload=True)
    return epochs.get_data(units="uV")[:, :, -N_SAMPLES:], epochs.events[:, 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", required=True, help="directory with the subject folders S001..S109")
    parser.add_argument("--out", required=True, help="output LMDB directory (must be empty or missing)")
    args = parser.parse_args()

    if os.path.isdir(args.out) and os.listdir(args.out):
        raise SystemExit(f"output directory {args.out} is not empty")
    os.makedirs(args.out, exist_ok=True)
    mne.set_log_level("WARNING")

    subjects = sorted(d for d in os.listdir(args.raw) if d.startswith("S") and len(d) == 4)
    splits = {"train": subjects[:70], "val": subjects[70:89], "test": subjects[89:109]}
    keys = {split: [] for split in splits}

    db = lmdb.open(args.out, map_size=MAP_SIZE)
    for split, split_subjects in splits.items():
        for subject in split_subjects:
            for run in RUNS:
                path = os.path.join(args.raw, subject, f"{subject}R{run}.edf")
                if not os.path.exists(path):
                    print(f"{path} does not exist, skipping")
                    continue
                data, events = load_run(path)
                with db.begin(write=True) as txn:
                    for i, (sample, event) in enumerate(zip(data, events)):
                        if event == REST_EVENT:
                            continue
                        key = f"{subject}R{run}-{i}"
                        label = event - 2 if run in LEFT_RIGHT_RUNS else event
                        txn.put(key.encode(), pickle.dumps({"sample": sample, "label": label}))
                        keys[split].append(key)
            print(f"{split} {subject}: {len(keys[split])} {split} trials so far")

    with db.begin(write=True) as txn:
        txn.put(b"__keys__", pickle.dumps(keys))
    db.close()
    print({split: len(k) for split, k in keys.items()})


if __name__ == "__main__":
    main()
