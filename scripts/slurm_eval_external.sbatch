#!/bin/bash
#SBATCH --job-name=host-ext-sota
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/cluster-nfs/resultados/lubrandao/ext_sota_eval/slurm-%x-%j.out

set -euo pipefail

MODELS="${MODELS:?Set MODELS env var (space-separated external model names)}"
BASE="${BASE_DIR:-${HOME}/ext_eval}"
NFS_OUT="${NFS_OUT_DIR:-/mnt/cluster-nfs/resultados/${USER}/ext_sota_eval}"
CONTAINER="/mnt/cluster-slurm/images/pytorch25-cuda128.sif"

echo "=== HoSTBench External SOTA Eval (Job ${SLURM_JOB_ID}) on $(hostname) ==="
echo "Models: ${MODELS}"
date -u
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

mkdir -p "${BASE}/pydeps" "${BASE}/out" "${BASE}/cache" "${BASE}/hf_cache" "${NFS_OUT}"

# Install lightweight extra Python deps into isolated pydeps without shadowing container torch/numpy/scipy.
apptainer exec --nv \
    -B "${HOME}:${HOME}" \
    -B "/mnt/cluster-nfs:/mnt/cluster-nfs" \
    "${CONTAINER}" \
    bash -lc "
        set -euo pipefail
        if [ ! -f '${BASE}/pydeps/.ready_w2' ]; then
            rm -rf '${BASE}/pydeps' && mkdir -p '${BASE}/pydeps'
            PIP_CONFIG_FILE=/dev/null pip install --no-cache-dir --no-deps \
                --index-url https://pypi.org/simple \
                --target '${BASE}/pydeps' \
                'av' \
                'opencv-python-headless==4.10.0.84' \
                'transformers==4.57.6' \
                'huggingface-hub==0.34.4' \
                'tokenizers==0.22.2' \
                'timm==1.0.15' \
                'efficientnet_pytorch' \
                'ftfy' \
                'wcwidth' \
                'fvcore' \
                'iopath' \
                'portalocker' \
                'tabulate' \
                'termcolor' \
                'yacs' \
                'parameterized' \
                'pytorchvideo'
            touch '${BASE}/pydeps/.ready_w2'
        fi

        cd '${BASE}/repo'
        export PYTHONPATH='${BASE}/pydeps:${BASE}/repo/src'
        export HF_HOME='${BASE}/hf_cache'
        export HF_HUB_CACHE='${BASE}/hf_cache'
        export TORCH_HOME='${BASE}/torch_cache'
        export OMP_NUM_THREADS=1
        export OPENBLAS_NUM_THREADS=1
        export MKL_NUM_THREADS=1
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

        python3 -u scripts/run_external_baselines.py \
            --config '${BASE}/benchmark_slurm.json' \
            --lock '${BASE}/full.json' \
            --models ${MODELS} \
            --weights-root '${BASE}/weights' \
            --repos-root '${BASE}/repos' \
            --out-dir '${BASE}/out' \
            --cache '${BASE}/cache' \
            --overwrite

        for m in ${MODELS}; do
            cp -f '${BASE}/out/'\"\${m}.json\" '${NFS_OUT}/'\"\${m}.json\"
        done
    "

echo "=== Completed ${MODELS} at $(date -u) ==="
