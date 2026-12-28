#!/bin/bash
#SBATCH --job-name=wavesim-hpc-2n2g
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=4
#SBATCH --time=00:25:00
#SBATCH --output=reports/hpc/slurm_2n2g_%j.out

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

# 2 nodes x 2 GPUs (4 ranks): inter-node CUDA-aware MPI off/on/auto + UCX fallback + scaling + O(N/P)
srun --mpi=pmix python tools/hpc_validate.py \
    --gpu-grid 2x2 \
    --modes off,on,auto \
    --device cuda \
    --abort-timeout 60 \
    --out reports/hpc/hpc_2n2g.json
