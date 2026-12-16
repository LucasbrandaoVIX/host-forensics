#!/usr/bin/env bash
# Run or resume the locked HoSTBench history queue from the repository root.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
d=eval_results/global_v1/history
workers=${HOSTBENCH_WORKERS:-5}
visual_only=${HOSTBENCH_VISUAL_ONLY:-1}
if [[ ! "$workers" =~ ^[1-6]$ ]]; then
    echo "Set HOSTBENCH_WORKERS to a number from 1 to 6." >&2
    exit 2
fi
mkdir -p "$d"
if tmux -L host-global-v1 has-session -t history 2>/dev/null; then
    echo "The history queue is already running."
    exit 0
fi
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OPENCV_LOG_LEVEL=ERROR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
rm -rf "$d/runtime"
snapshot=$(mktemp -d "$d/snapshot.XXXXXX")
mkdir -p "$snapshot"/{src,scripts,configs}
cp -R src/host_forensics "$snapshot/src/"
cp scripts/{run_global_history,audit_global_overlap,hostbench}.py "$snapshot/scripts/"
cp configs/{benchmark_v1,benchmark_history,hostbench}.json "$snapshot/configs/"
mv -T "$snapshot" "$d/runtime"
export PYTHONPATH="data/v5/runtime:$d/runtime/src"
if [[ ! -f "$d/overlap.json" ]]; then
    .venv/bin/python "$d/runtime/scripts/audit_global_overlap.py"
fi
extra_flags=""
if [[ "$visual_only" == "1" ]]; then
    extra_flags="--visual-only"
fi
tmux -L host-global-v1 new-session -d -s history -c "$PWD" \
    "umask 077 && exec .venv/bin/python -u $d/runtime/scripts/run_global_history.py --parallel $workers $extra_flags >> $d/queue.log 2>&1"
