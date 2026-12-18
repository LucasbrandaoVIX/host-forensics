#!/bin/bash
#SBATCH --job-name=host-v65-flagship
#SBATCH --partition=gpu
#SBATCH --nodelist=SCISERVER01
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --output=host-v65-%j.out

set -euo pipefail

echo "=== HoST v6.5 Slurm Job ${SLURM_JOB_ID} on $(hostname) ==="
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

BASE="${HOME}/host_v6"
REPO="${BASE}/repo"
OUT_NVME="${BASE}/checkpoints/v65_flagship"
OUT_NFS="/mnt/cluster-nfs/resultados/${USER}/host_v65/${SLURM_JOB_ID}"
CONTAINER="/mnt/cluster-slurm/images/pytorch25-cuda128.sif"

mkdir -p "${OUT_NVME}"
mkdir -p "${OUT_NFS}" 2>/dev/null || true

sync_artifacts() {
    echo "Syncing checkpoints, manifest, and reports to ${OUT_NFS}..."
    mkdir -p "${OUT_NFS}" 2>/dev/null || true
    for f in calibrated.pt calibrated_last.pt best.pt complete.json config.json manifest.json; do
        if [[ -f "${OUT_NVME}/${f}" ]]; then
            cp -f "${OUT_NVME}/${f}" "${OUT_NFS}/${f}" || echo "Warning: NFS copy skipped for ${f}"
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
        python3 -u scripts/train_v65.py \
            --out '${OUT_NVME}' \
            --data-root '${BASE}/data/v5' \
            --lav-root '${BASE}/data/lavdf' \
            --lav-meta '${BASE}/data/lavdf/metadata.min.json' \
            --ffpp-root '${BASE}/data/ffpp' \
            --paired-steps 2500 \
            --local-steps 7500 \
            --groups 16 \
            --micro 8 \
            --workers 8 \
            --ctx-size 320 \
            --vision-chunk 64 \
            --width 256 \
            --mode paired \
            --lora-rank 8 \
            --lora-blocks 8 \
            --principal-rank 512 \
            --lora-lr 5e-5 \
            --dino-drop 0.15 \
            --sem-drop 0.15 \
            --sbv-prob 0.35 \
            --perturb-prob 0.45 \
            --webcam-prob 0.12 \
            --ranking 0.25 \
            --pol-weight 0.60 \
            --mask-weight 0.25 \
            --anchor-weight 0.40 \
            --align-weight 0.20 \
            --aux-fast-weight 0.25 \
            --lr 2.5e-4 \
            --seed 17
    "

echo "=== Completed HoST v6.5 Job ${SLURM_JOB_ID} ==="
date -u
