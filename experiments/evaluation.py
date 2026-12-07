"""Shared paths, paired participant summaries and report formatting."""

import os
import platform
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_one_shot as one  # noqa: E402 -- shared protocol in the repository scripts directory


RESULTS = Path(os.environ.get("MUWAVE_RESEARCH_RESULTS", ROOT / "runs/research"))
REFERENCE = Path(os.environ.get("MUWAVE_ONE_SHOT_REFERENCE", ROOT / "docs/results/one_shot_kd_vs_hard/evaluation"))
STUDENTS = ROOT / "runs/students_v2"
TEACHER = ROOT / "data/teachers/physio_mixup_last_ft10/seed0"
DATA = ROOT / "data/physionet_mi"
CONFIGS = {
    "EEGNet-17k KD": "eegnet-17k_pos-mlp_kd0.5",
    "EEGNet-17k hard": "eegnet-17k_pos-mlp_hard",
    "EEGNet-4k KD": "eegnet-4k_pos-mlp_kd0.5",
    "EEGNet-4k hard": "eegnet-4k_pos-mlp_hard",
    "EEGNet-8,2": "eegnet-4k_pos-none_hard",
}
PAIRS = [(k, k.replace("KD", "hard")) for k in CONFIGS if k.endswith("KD")]
PAIRS.append(("EEGNet-17k KD", "EEGNet-8,2"))
ENV = (
    f"{platform.system()} {platform.release()}, {platform.machine()}, Python {platform.python_version()}, "
    f"PyTorch {one.torch.__version__}, CPU."
)


def paired(delta):
    """Input is one percentage-point difference per participant, in participant order."""
    delta = np.asarray(delta)
    assert delta.shape == (20,) and np.isfinite(delta).all()
    idx = np.random.default_rng(0).integers(0, len(delta), (10000, len(delta)))
    low, high = np.percentile(delta[idx].mean(axis=1), [2.5, 97.5])
    same = np.isclose(delta, 0, rtol=0, atol=1e-10)
    return {
        "mean_pp": delta.mean(),
        "median_pp": np.median(delta),
        "low_pp": low,
        "high_pp": high,
        "improved": int(((delta > 0) & ~same).sum()),
        "unchanged": int(same.sum()),
        "declined": int(((delta < 0) & ~same).sum()),
    }


def table(frame):
    def fmt(x):
        return f"{x:.2f}" if isinstance(x, float) else str(x)

    rows = [frame.columns, ["---"] * len(frame.columns), *frame.itertuples(index=False, name=None)]
    return "\n".join("| " + " | ".join(map(fmt, row)) + " |" for row in rows)


def report(out, title, command, body):
    (out / "README.md").write_text(
        f"# {title}\n\n{ENV}\n\nRun from the project root.\n\n```bash\n{command}\n```\n\n{body}\n"
    )
