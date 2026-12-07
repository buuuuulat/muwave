#!/usr/bin/env bash
# Run the registered 0–4 s sensitivity analysis, resuming completed participant files on retry.
set -euo pipefail
cd "$(dirname "$0")/.."
usage() { echo "Usage: bash scripts/physionet_few_shot.sh [OUTPUT_ROOT [mps|cpu]]"; }
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    --) shift ;;
    -*) usage >&2; exit 2 ;;
esac
if (($# > 2)); then usage >&2; exit 2; fi
py=reve_eeg/.venv/bin/python
out=${1:-runs/few_shot_0s4s_mps}
device=${2:-mps}
case "$device" in mps|cpu) ;; *) usage >&2; exit 2 ;; esac
runs=(runs/students_v2/eegnet-17k_pos-mlp_kd0.5/seed0
      runs/students_v2/eegnet-4k_pos-mlp_kd0.5/seed2
      data/teachers/physio_mixup_last_ft10/seed0)
evaluate() {
    "$py" scripts/eval_few_shot.py --device "$device" --runs "${runs[@]}" --shots "$1" --out "$out/${1}shot"
}
evaluate 1
decision=$("$py" - "$out/1shot/summary.csv" <<'PY'
import csv
import sys
with open(sys.argv[1]) as f:
    scores = [r for r in csv.DictReader(f) if r["split"] == "test" and r["selected"] == "True"]
if len(scores) != 6:
    raise ValueError("Expected test results for all three models and both scopes")
print("stop" if any(float(r["gain_pp"]) >= 1 and float(r["ci_low"]) > 0 for r in scores) else "extend")
PY
)
echo "One-shot decision: $decision"
if [[ $decision == extend ]]; then
    evaluate 2
    evaluate 3
fi
