#!/bin/bash
#SBATCH --job-name=wavesim-hpc-1n2g
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=6
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=1
#SBATCH --time=00:25:00
#SBATCH --output=reports/hpc/slurm_1n2g_%j.out

set -euo pipefail

# Activate Python environment (replace <ENV> with your conda/venv setup)
# Example: source ~/.bashrc && conda activate <ENV>
<ENV>

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
# Avoid UCX 1.14.x FUSE VFS background thread racing with post-MPI_Init env updates
export UCX_VFS_ENABLE=n

mkdir -p reports/hpc

# 1 node x 2 GPUs: parity (off/on/auto), device binding, UCX host-staging, scaling, O(N/P) memory, abort
srun --mpi=pmix --ntasks=2 --gpus-per-node=2 python tools/hpc_validate.py \
    --gpu-grid 2x1 \
    --modes off,on,auto \
    --cpu-ranks 1,2,4,6 \
    --device cuda \
    --abort-timeout 60 \
    --out reports/hpc/hpc_1n2g.json

# Real MPI CPU rank sweep (1, 2, 4, 6 ranks) required by Gate G11
# (--skip-abort avoids nested 2-rank launch inside 1-rank steps; clean abort already ran above)
for r in 1 2 4 6; do
    srun --mpi=pmix --ntasks="${r}" --gpus=0 python tools/hpc_validate.py \
        --gpu-grid auto \
        --modes off \
        --cpu-ranks "${r}" \
        --device cpu \
        --skip-abort \
        --out "reports/hpc/hpc_cpu_${r}r.json"
done
