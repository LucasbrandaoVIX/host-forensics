#!/bin/bash
#SBATCH --job-name=host-v7-omnihost
#SBATCH --partition=gpu
#SBATCH --nodelist=SCISERVER01
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=23:30:00
#SBATCH --output=host-v7-%j.out

set -euo pipefail

echo "=== HoST v7 (OmniHost) Slurm Job ${SLURM_JOB_ID} on $(hostname) ==="
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

BASE="${HOME}/host_v7"
REPO="${BASE}/repo"
OUT_NVME="${BASE}/checkpoints/v7_omnihost"
OUT_NFS="/mnt/cluster-nfs/resultados/${USER}/host_v7/${SLURM_JOB_ID}"
CONTAINER="/mnt/cluster-slurm/images/pytorch25-cuda128.sif"

mkdir -p "${OUT_NVME}" "${OUT_NFS}"

sync_artifacts() {
    echo "Syncing lightweight checkpoints & reports to ${OUT_NFS}..."
    for f in calibrated.pt calibrated_last.pt best.pt complete.json config.json; do
        if [[ -f "${OUT_NVME}/${f}" ]]; then
            cp -f "${OUT_NVME}/${f}" "${OUT_NFS}/${f}"
        fi
    done
    cp -f "${OUT_NVME}"/dev-*.json "${OUT_NFS}/" 2>/dev/null || true
}
trap sync_artifacts EXIT

apptainer exec --nv \
    -B "${HOME}:${HOME}" \
    -B "/mnt/cluster-nfs:/mnt/cluster-nfs" \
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
        python3 -u scripts/train_v7.py \
            --out '${OUT_NVME}' \
            --data-root '${BASE}/data/v5' \
            --ext-root '${BASE}/data/v7_ext' \
            --lav-root '${BASE}/data/lavdf' \
            --lav-meta '${BASE}/data/lavdf/metadata.min.json' \
            --ffpp-root '${BASE}/data/ffpp' \
            --phase1-steps 1500 \
            --phase2-steps 4500 \
            --groups 12 \
            --micro 6 \
            --workers 8 \
            --vision-chunk 48 \
            --width 256 \
            --img-size 320 \
            --lora-rank 8 \
            --lora-start-block 4 \
            --principal-rank 256 \
            --lr 2.5e-4 \
            --backbone-lr 4e-5 \
            --sbv-prob 0.35 \
            --real-host-sbv-prob 0.85 \
            --perturb-prob 0.45 \
            --webcam-prob 0.14 \
            --benign-shift-prob 0.12 \
            --spatial-weight 0.40 \
            --temporal-weight 0.70 \
            --pair-weight 0.35 \
            --seed 17
    "

echo "=== Completed HoST v7 Job ${SLURM_JOB_ID} ==="
date -u
