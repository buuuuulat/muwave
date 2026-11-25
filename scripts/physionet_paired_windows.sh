#!/usr/bin/env bash
# Run on the GPU server from any working directory.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
stage=${1:-all}
case "$stage" in
    prepare|train|all) ;;
    *) echo "Usage: bash scripts/physionet_paired_windows.sh [prepare|train|all]" >&2; exit 2 ;;
esac
src=$root/data/source
data=$src/paired_0s4s_1s5s
out=$root/runs/physionet_mi_paired_0s4s_1s5s
revision=8e9ecf5bac8b561249eb823f933aafbd5f66762d
mkdir -p "$out" "$src" "$root/.cache"
exec 9>"$out/.lock"
flock -n 9 || { echo "Another paired-window stage is active" >&2; exit 1; }
exec > >(tee -a "$out/pipeline.log") 2>&1
export UV_CACHE_DIR="${UV_CACHE_DIR:-$root/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$root/.cache/uv-python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$root/.cache/mpl}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$root/.cache/hf_modules}"
# The pinned REVE environment uses the standard Hugging Face downloader.
export HF_HUB_ENABLE_HF_TRANSFER=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
py=$root/.venv/bin/python
notify() {
    if [[ -n ${NTFY_TOPIC:-} ]]; then
        curl -fsS --max-time 10 --retry 1 -o /dev/null --data "PhysioNet paired windows: $*" \
            "https://ntfy.sh/$NTFY_TOPIC" || echo "ntfy delivery failed" >&2
    fi
}
step() {
    local label=$1
    shift
    echo "$(date -Is) $label"
    "$@"
    notify "$label OK"
}
work=
cleanup() {
    local rc=$?
    if [[ -n $work && -d $work ]]; then rm -rf -- "$work"; fi
    if ((rc)); then notify "FAILED ($stage, exit $rc). See pipeline.log and per-seed logs."; fi
}
trap cleanup EXIT
step "MuWave environment" uv sync --locked --extra prep --python 3.13

if [[ $stage != prepare ]]; then
    step "EEGNet CUDA check" "$py" -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
fi
if [[ $stage != train && ! -d $data ]]; then
    work=$(mktemp -d "$src/.paired.XXXXXX")
    step "EDF verification and paired preprocessing" "$py" scripts/prepare_paired_windows.py \
        --download --raw "$src/raw" --out "$work"
    (cd "$work" && sha256sum {0s4s,1s5s}/{data.mdb,window.json} trials.csv counts.json > SHA256SUMS)
    mv "$work" "$data"
fi
(cd "$data" && sha256sum -c SHA256SUMS)
cp "$data"/{trials.csv,counts.json,SHA256SUMS} "$out/"
if [[ $stage == prepare ]]; then exit 0; fi

fork=$root/reve_eeg
if [[ ! -d $fork/.git ]] || [[ $(git -C "$fork" rev-parse HEAD) != "$revision" ]] || ! git -C "$fork" diff --quiet HEAD; then
    fork=$root/.cache/reve_eeg-$revision
    if [[ ! -d $fork ]]; then
        tmpfork=$(mktemp -d "$root/.cache/reve-clone.XXXXXX")
        fork_source=https://github.com/buuuuulat/reve_eeg.git
        if [[ -f $root/runs/reve_eeg.bundle ]]; then fork_source=$root/runs/reve_eeg.bundle; fi
        git clone --no-checkout "$fork_source" "$tmpfork"
        git -C "$tmpfork" checkout --detach "$revision"
        mv "$tmpfork" "$fork"
    fi
fi
[[ $(git -C "$fork" rev-parse HEAD) == "$revision" ]] && git -C "$fork" diff --quiet HEAD || {
    echo "Expected clean pinned REVE fork in $fork"; exit 1;
}
# Store the code used on the server, including uncommitted MuWave changes.
tar --exclude='__pycache__' -czf "$out/muwave_source.tar.gz" \
    .python-version pyproject.toml uv.lock src scripts README.md EXPERIMENTS.md
echo "$revision" > "$out/reve_revision.txt"
(cd "$fork" && step "REVE environment" uv sync --locked --python "$py")
rpy=$fork/.venv/bin/python
step "REVE CUDA check" "$rpy" -c 'import torch; print(torch.cuda.get_device_name(0))'
(cd "$fork" && PYTHONPATH=src "$rpy" -c '
from models.encoder import REVE
from downstream_tasks.position_utils import load_positions
model, query = REVE.from_pretrained("brain-bzh/reve-base", cache_dir=".cache")
assert query is not None and load_positions(electrode_names=["F7", "F8"]).shape == (2, 3)
')
for window in 0s4s 1s5s; do
    db=$data/$window
    for seed in 0 1 2; do
        run=$out/$window/reve/seed$seed
        mkdir -p "$run"
        if [[ ! -f $run/.trained ]]; then
            (cd "$fork" && step "REVE train $window seed $seed" .venv/bin/torchrun --standalone --nproc_per_node=1 \
                src/dt.py task=physio "task.data_loader.dataset.path=$db" task.duration=4 \
                pretrained_path=hf:brain-bzh/reve-base training_mode=lp+ft "seed=$seed" \
                task.linear_probing.mixup=true task.fine_tuning.mixup=true task.fine_tuning.n_epochs=10 \
                task.classifier.pooling=last "hydra.run.dir=$run") >"$run/train.log" 2>&1
            [[ -s $run/model_best.pth && -s $run/model_final.pth ]]
            touch "$run/.trained"
        fi
        if [[ ! -f $run/.evaluated ]]; then
            (cd "$fork" && export PYTHONPATH="$fork/src" && step "REVE eval $window seed $seed" \
                "$rpy" "$root/scripts/eval_paired_reve.py" "$run") >"$run/eval.log" 2>&1
            touch "$run/.evaluated"
        fi
    done
    step "EEGNet hard train and eval $window" "$py" -m muwave.train --device cuda --data "$db" \
        --runs-dir "$out/$window" --exp eegnet --models eegnet-17k --pos mlp --alpha 0 --seeds 0 1 2
done
step "Paired comparison" "$py" scripts/compare_paired_windows.py "$out"
echo "Results ready in $out"
