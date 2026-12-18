#!/bin/bash
#SBATCH --job-name=host-v66-ffpp
#SBATCH --partition=gpu
#SBATCH --nodelist=SCISERVER02
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=16:00:00
#SBATCH --output=host-v66-%j.out

set -euo pipefail

echo "=== HoST v6.6 (FF++ c23) Slurm Job ${SLURM_JOB_ID} on $(hostname) ==="
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

BASE="${HOME}/host_v66"
REPO="${BASE}/repo"
OUT_NVME="${BASE}/checkpoints/v66_flagship"
OUT_NFS="/mnt/cluster-nfs/resultados/${USER}/host_v66/${SLURM_JOB_ID}"
CONTAINER="/mnt/cluster-slurm/images/pytorch25-cuda128.sif"
SHM_DIR=$(mktemp -d "/tmp/host_v66_shm_${SLURM_JOB_ID}_XXXXXX")

mkdir -p "${OUT_NVME}"
mkdir -p "${OUT_NFS}" 2>/dev/null || true

cleanup_and_sync() {
    rm -rf "${SHM_DIR}" 2>/dev/null || true
    echo "Syncing lightweight checkpoints, manifest, and reports to ${OUT_NFS}..."
    mkdir -p "${OUT_NFS}" 2>/dev/null || true
    for f in calibrated.pt calibrated_last.pt best.pt complete.json config.json manifest.json; do
        if [[ -f "${OUT_NVME}/${f}" ]]; then
            cp -f "${OUT_NVME}/${f}" "${OUT_NFS}/${f}" || echo "Warning: NFS copy skipped for ${f}"
        fi
    done
    cp -f "${OUT_NVME}"/dev-*.json "${OUT_NFS}/" 2>/dev/null || true
}
trap cleanup_and_sync EXIT

apptainer exec --nv \
    -B "${HOME}:${HOME}" \
    -B "/mnt/cluster-nfs:/mnt/cluster-nfs" \
    -B "${SHM_DIR}:/dev/shm" \
    "${CONTAINER}" \
    bash -lc "
        set -euo pipefail
        cd '${REPO}'
        export PYTHONPATH='${BASE}/pydeps:${REPO}/src'
        export HF_HOME='${BASE}/hf_cache'
        export HF_HUB_CACHE='${BASE}/hf_cache'
        export HF_HUB_OFFLINE=1
        export OMP_NUM_THREADS=1
        export OPENBLAS_NUM_THREADS=1
        export MKL_NUM_THREADS=1
        python3 -u scripts/train_v66.py \
            --out '${OUT_NVME}' \
            --ffpp-root '${BASE}/data/ffpp' \
            --yunet-path '${BASE}/data/yunet.onnx' \
            --paired-steps 1500 \
            --local-steps 3500 \
            --eval-every 250 \
            --min-select-step 1500 \
            --groups 16 \
            --micro 8 \
            --workers 8 \
            --ctx-size 320 \
            --vision-chunk 64 \
            --width 256 \
            --lr 2.0e-4 \
            --ln-lr 1.0e-4 \
            --dino-drop 0.15 \
            --sem-drop 0.15 \
            --fuse-tau 1.5 \
            --splice-prob-p1 0.20 \
            --splice-prob-p2 0.28 \
            --sbv-prob-p1 0.30 \
            --sbv-prob-p2 0.40 \
            --perturb-prob 0.50 \
            --segment-perturb-frac 0.50 \
            --webcam-prob 0.12 \
            --ranking 0.25 \
            --tail-weight 0.40 \
            --mask-weight 0.20 \
            --anchor-weight 0.30 \
            --align-weight 0.15 \
            --aux-fast-weight 0.25 \
            --ln-reg-weight 0.05 \
            --grad-clip 2.0 \
            --seed 17
    "

echo "=== Completed HoST v6.6 Job ${SLURM_JOB_ID} ==="
date -u
