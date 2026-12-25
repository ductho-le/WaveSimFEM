# WaveSimFEM HPC Multi-GPU & MPI Validation Kit (WS7.2 / Gate G11)

This directory provides Slurm batch templates for running `tools/hpc_validate.py`
on a multi-GPU HPC cluster to generate the Gate G11 validation report
(`reports/hpc/*.json`).

## Included templates

| Script | Topology | Process grid | Walltime limit | Output report |
| :-- | :-- | :-- | :-- | :-- |
| `run_1n2g.sbatch` | 1 node × 2 GPUs (+ real MPI CPU 1/2/4/6 ranks) | `2x1` (+ `auto`) | 25 min | `reports/hpc/hpc_1n2g.json`, `hpc_cpu_{1,2,4,6}r.json` |
| `run_2n2g.sbatch` | 2 nodes × 2 GPUs each (4 ranks) | `2x2` | 25 min | `reports/hpc/hpc_2n2g.json` |
| `run_2n4g.sbatch` | 2 nodes × 4 GPUs each (8 ranks) | `4x2` | 25 min | `reports/hpc/hpc_2n4g.json` |

## Usage

1. Edit the placeholders in the desired `.sbatch` file:
   - `<ACCOUNT>`: your Slurm allocation / project account
   - `<PARTITION>`: your GPU partition name
   - `<ENV>`: your Conda environment or virtualenv activation command
2. Submit from the repository root:

```sh
sbatch tools/hpc/run_1n2g.sbatch
sbatch tools/hpc/run_2n2g.sbatch
sbatch tools/hpc/run_2n4g.sbatch
```

3. Inspect `"passed": true` and per-check parity/scaling/memory metrics in the
   generated JSON reports under `reports/hpc/`, then commit the passing report
   matching the release commit's `HEAD:src` and `HEAD:tests` tree hashes.

## Single-workstation dry run

To verify every validation code path locally without `mpi4py`:

```sh
python tools/hpc_validate.py --local-test --modes off,auto --device auto --out reports/hpc/local_report.json
```
