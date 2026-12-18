#!/bin/bash
#SBATCH --job-name=host-v66-eval
#SBATCH --partition=gpu
#SBATCH --nodelist=SCISERVER00
#SBATCH --gres=gpu:rtx5090:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=host-v66-eval-%j.out

set -euo pipefail

echo "=== HoST v6.6 Parallel HoSTBench Eval Job ${SLURM_JOB_ID} on $(hostname) ==="
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

BASE="${HOME}/host_v66"
REPO="${BASE}/repo"
HB="${HOME}/hostbench_v1"
CKPT_DIR="${BASE}/checkpoints/v66_flagship"
OUT_NVME="${BASE}/eval_out"
OUT_NFS="/mnt/cluster-nfs/resultados/${USER}/host_v66/eval"
CACHE_NVME="${BASE}/eval_cache"
CONTAINER="/mnt/cluster-slurm/images/pytorch25-cuda128.sif"
SHM_DIR=$(mktemp -d "/tmp/host_v66_eval_shm_${SLURM_JOB_ID}_XXXXXX")

mkdir -p "${OUT_NVME}" "${OUT_NFS}" "${CACHE_NVME}"

cleanup_and_sync() {
    rm -rf "${SHM_DIR}" 2>/dev/null || true
    mkdir -p "${OUT_NFS}" 2>/dev/null || true
    for f in v6.6.json v6.6-last.json; do
        if [[ -f "${OUT_NVME}/${f}" ]]; then
            cp -f "${OUT_NVME}/${f}" "${OUT_NFS}/${f}" || echo "Warning: NFS copy skipped for ${f}"
        fi
    done
    cp -f "${HOME}/host-v66-eval-${SLURM_JOB_ID}.out" "${OUT_NFS}/" 2>/dev/null || true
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

        echo '--- 1. Verify locked HoSTBench v1 media on SCISERVER00 ---'
        python3 -u scripts/global_benchmark.py \
            --config '${HB}/benchmark_v1_sciserver01.json' \
            verify --lock '${HB}/full.json'

        echo '--- 2. Parallel HoSTBench eval on calibrated.pt (best dev) with 6 CUDA workers ---'
        rm -f '${OUT_NVME}/v6.6.json'
        python3 -u scripts/eval_hostbench_parallel.py \
            --config '${HB}/benchmark_v1_sciserver01.json' \
            --lock '${HB}/full.json' \
            --checkpoint '${CKPT_DIR}/calibrated.pt' \
            --name v6.6 \
            --exposure 'Visual-only HoST v6.6 trained strictly on FF++ c23 (<720 train, 720..799 dev, 800..859 cal; zero overlap with test >=860; zero external corpora/controls; native FF++ temporal splicing + MultiFamilyVisualSBV66)' \
            --cache '${CACHE_NVME}' \
            --workers 6 \
            --skip-verify \
            --out '${OUT_NVME}/v6.6.json'

        echo '--- 3. Check if calibrated_last.pt differs from calibrated.pt ---'
        python3 -u -c \"
import json, pathlib, subprocess, sys
c = json.loads(pathlib.Path('${CKPT_DIR}/complete.json').read_text())
if int(c.get('selected', -1)) != int(c.get('steps', -1)):
    print(f'Evaluating calibrated_last.pt (step={c[\"steps\"]} != best={c[\"selected\"]})...', flush=True)
    out_last = pathlib.Path('${OUT_NVME}/v6.6-last.json')
    out_last.unlink(missing_ok=True)
    subprocess.run([
        sys.executable, '-u', 'scripts/eval_hostbench_parallel.py',
        '--config', '${HB}/benchmark_v1_sciserver01.json',
        '--lock', '${HB}/full.json',
        '--checkpoint', '${CKPT_DIR}/calibrated_last.pt',
        '--name', 'v6.6-last',
        '--exposure', 'Visual-only HoST v6.6 (last step 5000) trained strictly on FF++ c23 (<720 train, 720..799 dev, 800..859 cal)',
        '--cache', '${CACHE_NVME}',
        '--workers', '6',
        '--skip-verify',
        '--out', str(out_last),
    ], check=True)
else:
    print('calibrated_last.pt == calibrated.pt (same step); skipping duplicate eval.', flush=True)
\"
    "

echo "=== Completed HoST v6.6 Eval Job ${SLURM_JOB_ID} ==="
date -u
