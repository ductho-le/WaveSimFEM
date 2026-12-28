# Multi-GPU and MPI Slurm examples

This folder provides starter Slurm batch scripts for checking distributed 3D WaveSimFEM runs on a Linux GPU cluster. Each script runs `tools/hpc_validate.py` to verify numerical agreement against a single rank, GPU device assignment, CUDA-aware MPI fallback behavior, scaling, and clean shutdown if a rank fails.

## Included Slurm scripts

| Script | Cluster layout | Process grid | Walltime limit | Output report |
| :-- | :-- | :-- | :-- | :-- |
| `run_1n2g.sbatch` | 1 node with 2 GPUs, plus CPU MPI sweeps across 1, 2, 4, and 6 ranks | `2x1` and `auto` | 25 min | `reports/hpc/hpc_1n2g.json` and `hpc_cpu_*.json` |
| `run_2n2g.sbatch` | 2 nodes with 2 GPUs per node (4 ranks total) | `2x2` | 25 min | `reports/hpc/hpc_2n2g.json` |
| `run_2n4g.sbatch` | 2 nodes with 4 GPUs per node (8 ranks total) | `4x2` | 25 min | `reports/hpc/hpc_2n4g.json` |

## Running on a Slurm cluster

Before submitting a job, open the `.sbatch` file that matches your cluster allocation and replace its three placeholders. Set `<ACCOUNT>` to your Slurm account, `<PARTITION>` to your GPU partition, and `<ENV>` to the command that activates your Python or Conda environment with `wavesimfem[cuda,mpi]` installed. On full-node GPU clusters (such as Alliance Trillium, which requires 1 GPU or multiples of 4 GPUs per node), request 4 GPUs per node (`--gpus-per-node=4` / `--gpu-grid 2x2` for 1 node or `run_2n4g.sbatch` for 2 nodes). Each script also sets `UCX_VFS_ENABLE=n` to avoid a known UCX 1.14.x VFS thread race with post-`MPI_Init` environment changes. Submit the updated script from the repository root with `sbatch`. When the job completes, inspect the JSON report written under `reports/hpc/` and confirm that `"passed"` is `true` along with the reported parity error, memory per rank, and scaling timings.

```sh
sbatch tools/hpc/run_1n2g.sbatch
sbatch tools/hpc/run_2n2g.sbatch
sbatch tools/hpc/run_2n4g.sbatch
```

## Single-workstation dry run

You can test the same MPI verification workflow locally on one machine without installing `mpi4py`. Passing `--local-test` runs the multi-rank domain decomposition in process on CPU or a single GPU and writes a summary report to the requested path.

```sh
python tools/hpc_validate.py --local-test --modes off,auto --device auto --out reports/hpc/local_report.json
```
