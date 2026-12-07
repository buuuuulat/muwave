"""Verify the paired-window inputs and training protocol before resuming an existing run."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_FILES = (
    "scripts/physionet_paired_windows.sh", "scripts/eval_paired_reve.py", "uv.lock",
    "src/muwave/train.py", "src/muwave/data.py", "src/muwave/metrics.py", "src/muwave/models/students.py",
    "src/muwave/montage.json",
)


def verify(data, out, revision=None, source=ROOT):
    # The caller holds the pipeline lock and has verified SHA256SUMS against the LMDBs.
    inputs = {name: (data / name).read_bytes() for name in ("SHA256SUMS", "trials.csv", "counts.json")}
    if revision is not None:
        hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in PROTOCOL_FILES}
        protocol = {
            "reve_revision": revision,
            "data_sha256": hashlib.sha256(inputs["SHA256SUMS"]).hexdigest(),
            "source_sha256": hashes,
        }
        inputs["protocol.json"] = (json.dumps(protocol, indent=2) + "\n").encode()
        inputs["reve_revision.txt"] = (revision + "\n").encode()
        if not (out / "protocol.json").is_file() and any((out / w).exists() for w in ("0s4s", "1s5s")):
            raise ValueError(f"{out}: existing runs have no verified training protocol. Use --out NEW_DIRECTORY.")
    for name, content in inputs.items():
        previous = out / name
        if previous.exists() and previous.read_bytes() != content:
            raise ValueError(f"{previous}: inputs or training protocol changed. Use --out NEW_DIRECTORY.")
    for name, content in inputs.items():
        destination = out / name
        if not destination.exists():
            tmp = destination.with_suffix(destination.suffix + ".tmp")
            tmp.write_bytes(content)
            tmp.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--revision", help="REVE revision, required for training or evaluation")
    args = parser.parse_args()
    verify(args.data, args.out, args.revision)
