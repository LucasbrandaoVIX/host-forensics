#!/bin/bash
#SBATCH --job-name=host-v6-flagship
#SBATCH --partition=gpu
#SBATCH --nodelist=SCISERVER01
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=18:00:00
#SBATCH --output=/mnt/cluster-nfs/resultados/lubrandao/host_v6/host-v6-%j.out

set -euo pipefail

echo "=== HoST v6 Slurm Job ${SLURM_JOB_ID} on $(hostname) ==="
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

BASE="/home/lubrandao/host_v6"
REPO="${BASE}/repo"
OUT_NVME="${BASE}/checkpoints/v6_flagship"
OUT_NFS="/mnt/cluster-nfs/resultados/lubrandao/host_v6/${SLURM_JOB_ID}"
CONTAINER="/mnt/cluster-slurm/images/pytorch25-cuda128.sif"

mkdir -p "${OUT_NVME}" "${OUT_NFS}"

sync_artifacts() {
    echo "Syncing lightweight checkpoints & reports to ${OUT_NFS}..."
    for f in calibrated.pt best.pt complete.json config.json; do
        if [[ -f "${OUT_NVME}/${f}" ]]; then
            cp -f "${OUT_NVME}/${f}" "${OUT_NFS}/${f}"
        fi
    done
    cp -f "${OUT_NVME}"/dev-*.json "${OUT_NFS}/" 2>/dev/null || true
}
trap sync_artifacts EXIT

apptainer exec --nv \
    -B "/home/lubrandao:/home/lubrandao" \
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
        python3 -u scripts/train_v6.py \
            --out '${OUT_NVME}' \
            --data-root '${BASE}/data/v5' \
            --lav-root '${BASE}/data/lavdf' \
            --lav-meta '${BASE}/data/lavdf/metadata.min.json' \
            --ffpp-root '${BASE}/data/ffpp' \
            --paired-steps 2500 \
            --local-steps 5500 \
            --groups 16 \
            --workers 8 \
            --vision-chunk 128 \
            --width 256 \
            --mode paired \
            --lora-rank 8 \
            --lora-blocks 6 \
            --principal-rank 64 \
            --lora-lr 2e-5 \
            --sbv-prob 0.35 \
            --launder-prob 0.20 \
            --ranking 0.25 \
            --pol-weight 0.40 \
            --mask-weight 0.25 \
            --lr 2.5e-4 \
            --seed 17
    "

echo "=== Completed HoST v6 Job ${SLURM_JOB_ID} ==="
date -u
