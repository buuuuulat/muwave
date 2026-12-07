"""Assemble the verified MuWave dataset release for a separate Hugging Face dataset repository."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from muwave.artifacts import GROUPS, read_files, verify_file
from muwave.data import trial_window
from muwave.metrics import classification_metrics


def stage(root, output):
    if output.exists():
        raise ValueError(f"{output} already exists. Choose a new --out directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "dataset"
        bundle.mkdir()
        shutil.copyfile(root / "docs/artifacts/dataset-card.md", bundle / "README.md")
        (bundle / "figures").mkdir()
        figure = Path("figures/class-distribution.png")
        shutil.copyfile(root / "docs/artifacts" / figure, bundle / figure)
        for group in GROUPS:
            for path, expected in read_files(root, group).items():
                source, dest = root / path, bundle / path
                dest.parent.mkdir(parents=True, exist_ok=True)
                # The original 0–4 s splits predate these two dataset metadata files.
                if not source.exists() and path.name == "window.json":
                    dest.write_text(json.dumps(trial_window(source.parent)) + "\n")
                elif not source.exists() and path.name == "teacher_references.json":
                    with np.load(source.parent / "test.npz") as data:
                        metrics = classification_metrics(data["teacher"], data["y"])
                    dest.write_text(json.dumps({"15-teacher ensemble": metrics["balanced_acc"]}, indent=2) + "\n")
                else:
                    shutil.copyfile(source, dest)
                verify_file(dest, *expected)
        bundle.rename(output)
    print(f"Dataset release staged in {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/hf-dataset"), help="New directory for the release")
    stage(Path.cwd(), parser.parse_args().out)
