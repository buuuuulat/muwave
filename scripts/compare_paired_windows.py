"""Rebuild the comparison and its figures in the original paired experiment directory."""

import sys
from pathlib import Path

from paired_report import main as report


def main(root):
    report([str(root), "--out", str(root)])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
