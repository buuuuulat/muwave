"""Build matching [0,4) and [1,5) PhysioNet-MI datasets from continuous EDFs."""

import argparse
import csv
import json
import pickle
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import lmdb
import mne
import numpy as np
from preprocess_physionet_mi import (
    CHANNELS,
    LEFT_RIGHT_RUNS,
    MAP_SIZE,
    N_SAMPLES,
    RUNS,
    SFREQ,
    SUBJECTS,
    continuous_run,
    download_runs,
)


WINDOWS = {"0s4s": 0, "1s5s": SFREQ}
SPLITS = {"train": SUBJECTS[:70], "val": SUBJECTS[70:89], "test": SUBJECTS[89:]}
EVENT_CODES = {"T0": 1, "T1": 2, "T2": 3}
FIELDS = ["split", "key", "label", "cue_sample", "cue_duration_s", "run_samples", "next_rest_sample",
          "next_cue_sample", "status"]
# Independent inventory of the official v1.0.0 EDF annotations (including recording boundaries).
EXPECTED_PAIRS = {"train": 5892, "val": 1626, "test": 1696}


def trials(raw, run, subject, split):
    events, _ = mne.events_from_annotations(raw, event_id=EVENT_CODES)
    annotations = raw.annotations
    if list(events[:, 2]) != [EVENT_CODES[name] for name in annotations.description]:
        raise ValueError(f"{subject}R{run}: unexpected annotation order")
    for i, (sample, _, code) in enumerate(events):
        if code == EVENT_CODES["T0"]:
            continue
        cue = int(sample - raw.first_samp)
        following = events[i + 1:]
        next_cues = following[following[:, 2] != EVENT_CODES["T0"], 0] - raw.first_samp
        next_cue = int(next_cues[0]) if len(next_cues) else None
        next_rest = None
        if len(following) and following[0, 2] == EVENT_CODES["T0"]:
            next_rest = int(following[0, 0] - raw.first_samp)
        stop = cue + max(WINDOWS.values()) + N_SAMPLES
        if cue + N_SAMPLES > raw.n_times:
            status = "end_before_4s"
        elif stop > raw.n_times:
            status = "end_before_5s"
        elif next_cue is not None and next_cue < stop:
            status = "next_cue_in_window"
        else:
            status = "paired"
        yield {
            "split": split,
            "key": f"{subject}R{run}-{i}",
            "label": int(code - 2 if run in LEFT_RIGHT_RUNS else code),
            "cue_sample": cue,
            "cue_duration_s": float(annotations.duration[i]),
            "run_samples": raw.n_times,
            "next_rest_sample": next_rest,
            "next_cue_sample": next_cue,
            "status": status,
        }


def prepare(raw_dir, out):
    keys = {split: [] for split in SPLITS}
    counts = {split: Counter() for split in SPLITS}
    with ExitStack() as stack:
        dbs = {}
        for name in WINDOWS:
            path = out / name
            path.mkdir()
            dbs[name] = stack.enter_context(lmdb.open(str(path), map_size=MAP_SIZE))
        manifest = csv.DictWriter(stack.enter_context((out / "trials.csv").open("w", newline="")), fieldnames=FIELDS)
        manifest.writeheader()
        for split, subjects in SPLITS.items():
            for subject in subjects:
                for run in RUNS:
                    raw = continuous_run(raw_dir / subject / f"{subject}R{run}.edf")
                    with ExitStack() as run_stack:
                        txns = {name: run_stack.enter_context(db.begin(write=True)) for name, db in dbs.items()}
                        for row in trials(raw, run, subject, split):
                            manifest.writerow(row)
                            counts[split][row["status"]] += 1
                            if row["status"] != "paired":
                                continue
                            key, cue = row["key"], row["cue_sample"]
                            block = raw.get_data(start=cue, stop=cue + max(WINDOWS.values()) + N_SAMPLES, units="uV")
                            for name, start in WINDOWS.items():
                                signal = block[:, start:start + N_SAMPLES]
                                if signal.shape != (len(CHANNELS), N_SAMPLES) or not np.isfinite(signal).all():
                                    raise ValueError(f"{key} {name}: invalid EEG")
                                record = pickle.dumps({"sample": signal, "label": row["label"]})
                                if not txns[name].put(key.encode(), record, overwrite=False):
                                    raise ValueError(f"Duplicate key {key}")
                            keys[split].append(key)
                print(f"{split} {subject}: {len(keys[split])} paired trials so far", flush=True)
            if len(keys[split]) != EXPECTED_PAIRS[split] or {key[:4] for key in keys[split]} != set(subjects):
                raise ValueError(f"{split}: unexpected cohort or trial count {counts[split]}")
        for name, db in dbs.items():
            with db.begin(write=True) as txn:
                txn.put(b"__keys__", pickle.dumps(keys))
            start = WINDOWS[name]
            window = dict(start_sample=start, stop_sample=start + N_SAMPLES, sfreq=SFREQ)
            (out / name / "window.json").write_text(json.dumps(window) + "\n")
    (out / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error(f"{args.out} must be empty")
    mne.set_log_level("WARNING")
    if args.download:
        download_runs(args.raw)
    prepare(args.raw, args.out)


if __name__ == "__main__":
    main()
