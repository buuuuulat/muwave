#!/usr/bin/env bash
# Two independent launch stages for the [1, 4) s PhysioNet-MI experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
source_dir="$root/data/source"
processed="$source_dir/processed_1s4s"
dataset=data/physionet_mi_1s4s
teachers=runs/teachers_1s4s
students=students_v2_1s4s

case "${1:-}" in
    teachers|students) stage=$1 ;;
    *) echo "Usage: bash scripts/physionet_1s4s.sh teachers|students" >&2; exit 2 ;;
esac
mkdir -p runs
exec 9>runs/.physionet_1s4s.lock
flock -n 9 || { echo "Another 1–4 s stage is running" >&2; exit 1; }
export UV_CACHE_DIR="${UV_CACHE_DIR:-$root/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$root/.cache/uv-python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$root/.cache/matplotlib}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$root/.cache/huggingface/modules}"
export PYTHONUNBUFFERED=1

# Verify the cue-relative interval even when reusing an existing dataset.
check_window() {
    .venv/bin/python -c '
import json, sys
from pathlib import Path
window = json.loads((Path(sys.argv[1]) / "window.json").read_text())
if window != {"start_sample": 200, "stop_sample": 800, "sfreq": 200}:
    sys.exit(f"Expected samples [200, 800) at 200 Hz, found {window}")
' "$1"
}

if [[ $stage == students ]]; then
    if [[ ! -s $dataset/teacher_references.json ]]; then
        echo "Prepare the teachers or extract the completed teacher bundle in $root first." >&2
        exit 1
    fi
    uv sync --locked
    check_window "$dataset"
    train=(.venv/bin/python -m muwave.train --device cuda --exp "$students" --data "$dataset" --seeds 0 1 2)
    "${train[@]}" --models eegnet-4k eegnet-17k --pos none mlp --alpha 0 0.5
    "${train[@]}" --models reve-4k reve-17k reve-68k --pos mlp reve --alpha 1
    .venv/bin/python scripts/plot_main_figure.py "runs/$students"
    exit 0
fi

uv sync --locked --extra prep
mkdir -p "$source_dir" "$teachers" .cache
work=$(mktemp -d "$root/data/.physionet_1s4s.XXXXXX")
trap 'rm -rf -- "$work"' EXIT

# The historical cross-fitting trainer is in a separate fork with its own lockfile.
revision=8e9ecf5bac8b561249eb823f933aafbd5f66762d
fork="$root/.cache/reve_eeg-$revision"
if [[ ! -d $fork ]]; then
    git clone --no-checkout https://github.com/buuuuulat/reve_eeg.git "$work/reve_eeg"
    git -C "$work/reve_eeg" checkout --detach "$revision"
    mv "$work/reve_eeg" "$fork"
fi
if [[ $(git -C "$fork" rev-parse HEAD) != "$revision" ]]; then
    echo "Unexpected REVE revision in $fork" >&2
    exit 1
fi
(cd "$fork" && uv sync --locked --python 3.13)
"$fork/.venv/bin/python" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else "CUDA unavailable")'

if [[ ! -d $processed ]]; then
    .venv/bin/python scripts/preprocess_physionet_mi.py --download --drop-first-second \
        --raw "$source_dir/raw" --out "$work/processed"
    mv "$work/processed" "$processed"
fi
check_window "$processed"

for seed in 0 1 2; do
    run="$teachers/seed$seed"
    if [[ -f $run/manifest.json ]] && .venv/bin/python -c '
import json, sys
with open(sys.argv[1]) as f:
    sys.exit(0 if json.load(f)["status"] == "finished" else 1)
' "$run/manifest.json"; then
        echo "Completed teacher seed $seed, skipping"
    else
        if [[ -d $run ]]; then
            # The fork resumes only at seed boundaries. Preserve the interrupted attempt.
            mv "$run" "$(mktemp -d "$teachers/interrupted_seed${seed}.XXXXXX")/"
        fi
        (
            cd "$fork"
            .venv/bin/torchrun --standalone --nproc_per_node=1 src/dt_cross_fitting.py \
                task=physio "task.data_loader.dataset.path=$processed" task.duration=3 \
                pretrained_path=hf:brain-bzh/reve-base training_mode=lp+ft "seed=$seed" \
                task.linear_probing.mixup=true task.fine_tuning.mixup=true task.fine_tuning.n_epochs=10 \
                task.classifier.pooling=last cross_fitting.n_folds=5 cross_fitting.group_by=subject \
                "cross_fitting.output_root=$root/$teachers" "cross_fitting.run_name=seed$seed"
        )
    fi
    for fold in 0 1 2 3 4; do
        [[ -s $run/models/fold_$fold/teacher.pth ]] || { echo "Missing teacher in $run/fold_$fold" >&2; exit 1; }
    done
done

.venv/bin/python scripts/build_dataset.py --lmdb "$processed" --cross-fitting-runs "$teachers" --out "$work/dataset"
mkdir -p "$dataset"
mv "$work/dataset/"* "$dataset/"
bundle=runs/physionet_1s4s_teachers.tar
tar -cf "$bundle.part" "$teachers"/seed{0,1,2} "$dataset"
mv "$bundle.part" "$bundle"
echo "Download $bundle. Review $dataset/README.md and $teachers/seed*/README.md before starting students."
