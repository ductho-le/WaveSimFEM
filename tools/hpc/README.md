# Multi-GPU and MPI Slurm examples

This folder provides starter Slurm batch scripts for checking distributed 3D WaveSimFEM runs on a Linux GPU cluster. Each script runs `tools/hpc_validate.py` to verify numerical agreement against a single rank, GPU device assignment, CUDA-aware MPI fallback behavior, scaling, and clean shutdown if a rank fails. Distributed 3D runs support structured elastic, acoustic, coupled fluid-solid, and Biot-JKD/JCA poroelastic layered domains with optional disk-backed receiver histories.

## Included Slurm scripts

| Script | Cluster layout | Process grid | Walltime limit | Output report |
| :-- | :-- | :-- | :-- | :-- |
| `run_1n2g.sbatch` | 1 node with 2 GPUs, plus CPU MPI sweeps across 1, 2, 4, and 6 ranks | `2x1` and `auto` | 25 min | `reports/hpc/hpc_1n2g.json` and `hpc_cpu_*.json` |
| `run_2n2g.sbatch` | 2 nodes with 2 GPUs per node (4 ranks total) | `2x2` | 25 min | `reports/hpc/hpc_2n2g.json` |
| `run_2n4g.sbatch` | 2 nodes with 4 GPUs per node (8 ranks total) | `4x2` | 25 min | `reports/hpc/hpc_2n4g.json` |

## Running on a Slurm cluster

Before submitting a job, open the `.sbatch` file that matches your cluster allocation and replace its three placeholders. Set `<ACCOUNT>` to your Slurm account, `<PARTITION>` to your GPU partition, and `<ENV>` to the command that activates your Python or Conda environment with `wavesimfem[cuda,mpi]` installed. On full-node clusters such as Alliance Trillium, nodes allocate one GPU or multiples of four GPUs. Request four GPUs per node with `--gpus-per-node=4` and `--gpu-grid 2x2` on one node, or launch `run_2n4g.sbatch` across two nodes. Each script sets `UCX_VFS_ENABLE=n` to avoid a known UCX 1.14.x virtual-filesystem thread race after `MPI_Init`. Submit the updated script from the repository root with `sbatch`. When the job completes, inspect the JSON report under `reports/hpc/` to confirm that `"passed"` is `true` and review the reported parity error, memory per rank, and scaling timings.

```sh
sbatch tools/hpc/run_1n2g.sbatch
sbatch tools/hpc/run_2n2g.sbatch
sbatch tools/hpc/run_2n4g.sbatch
```

## Single-workstation dry run

You can run the same MPI verification workflow on one workstation without installing `mpi4py`. Passing `--local-test` executes the multi-rank Cartesian decomposition in process on CPU or one GPU. It writes the exact same JSON summary report to the requested output path, and `tests/solvers/test_mpi_smoke.py` provides a quick multi-rank check covering elastic, coupled fluid-solid, and Biot poroelastic sponge runs.

```sh
python tools/hpc_validate.py --local-test --modes off,auto --device auto --out reports/hpc/local_report.json
```
