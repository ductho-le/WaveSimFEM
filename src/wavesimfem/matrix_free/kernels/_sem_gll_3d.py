"""Compiled CUDA C kernels for structured 3D collocated GLL spectral elements (Q1-Q5).

Architecture (verified live on RTX 3060 Ti CC 8.6)
--------------------------------------------------
* **Pure 8-color deterministic node-per-thread batched-cell scatter:**
  ``KC_MAP_3D = {1: 32, 2: 8, 3: 4, 4: 2, 5: 1}`` giving ``256, 216, 256, 250, 216``
  threads/block with **3 shared-memory arrays** (``<= 6.00 KB`` FP64 / ``<= 3.00 KB`` FP32).
* ``__launch_bounds__(BLOCK_SIZE, min_blks)`` on FP64 (``min_blks=2`` for ``Q5``
  and specialized variants, ``3`` for standard ``Q1-Q4``) achieves **0 B local spills**
  across ``Q1-Q5`` on Ampere (SM 8.6) and Hopper (SM 9.0, CUDA 13.x).
* Optional ``__constant__`` region Voigt tables (``use_const_reg=True``) capped at
  ``MAX_CONST_REGIONS = 64`` (``21.5 KB`` FP64, safely inside CUDA's 64 KB constant
  limit); :class:`MatrixFreeCUDAExecutor3D` keeps ``use_const_reg=False`` (global
  memory) so concurrent streams never clobber module-global constant symbols.
* Even-``nx`` / even-``nz`` periodic wrap (``PERIODIC_X`` / ``PERIODIC_Z``) keeps pure
  8-color launches race-free with zero atomics and zero extra wrap-color passes.
* ``#if HAS_S_DIR`` applies factored 3-component solid Dirichlet masks ``(free_ux, free_uy, free_uz)``
  directly inside the coalesced 1D nodal updates and operator reads.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from wavesimfem.materials import _gll_1d
from wavesimfem.matrix_free.kernels._sem_gll_3d_aux_src import _SEM_GLL_3D_AUX_SRC
from wavesimfem.matrix_free.kernels._sem_gll_3d_ops_src import _SEM_GLL_3D_OPS_SRC
from wavesimfem.matrix_free.model_3d import MAX_CONST_REGIONS_3D

__all__ = [
    "SEM_GLL_3D_CELLS_PER_BLOCK",
    "compile_sem_gll_3d_module",
    "get_sem_gll_3d_cuda_source",
    "sem_gll_3d_block_size",
]

SEM_GLL_3D_CELLS_PER_BLOCK: dict[int, int] = {
    1: 32,  # 32 * 8   = 256 threads
    2: 8,  # 8  * 27  = 216 threads
    3: 4,  # 4  * 64  = 256 threads
    4: 2,  # 2  * 125 = 250 threads
    5: 1,  # 1  * 216 = 216 threads
}


def sem_gll_3d_block_size(degree: int) -> tuple[int, int]:
    """Return ``(kc, block_threads)`` for 3D collocated GLL element ``degree`` (1..5)."""
    deg = int(degree)
    if deg not in SEM_GLL_3D_CELLS_PER_BLOCK:
        raise ValueError(f"3D collocated GLL CUDA kernels support Q1-Q5 only, got degree={degree}")
    kc = SEM_GLL_3D_CELLS_PER_BLOCK[deg]
    p1 = deg + 1
    return kc, kc * p1 * p1 * p1


def _format_const_tables_3d(degree: int, dtype_name: str, use_const_reg: bool) -> str:
    _, weights, d1 = _gll_1d(int(degree))
    p1 = int(degree) + 1
    suffix = "f" if dtype_name == "float32" else ""
    w_entries = ", ".join(f"{float(v):.17e}{suffix}" for v in weights)
    d_rows = ["    {" + ", ".join(f"{float(v):.17e}{suffix}" for v in row) + "}" for row in d1]
    d_body = ",\n".join(d_rows)
    out = (
        f"__device__ __constant__ REAL GLL_W[{p1}] = {{{w_entries}}};\n"
        f"__device__ __constant__ REAL GLL_D[{p1}][{p1}] = {{\n{d_body}\n}};\n"
    )
    if use_const_reg:
        out += (
            f"__device__ __constant__ REAL C_REG[{MAX_CONST_REGIONS_3D}][21];\n"
            f"__device__ __constant__ REAL CV_REG[{MAX_CONST_REGIONS_3D}][21];\n"
        )
    return out


_SEM_GLL_3D_BODY = _SEM_GLL_3D_OPS_SRC + _SEM_GLL_3D_AUX_SRC


def get_sem_gll_3d_cuda_source(
    degree: int,
    dtype_name: str,
    *,
    use_const_reg: bool = True,
    cell_hetero: bool = False,
    periodic_x: bool = False,
    periodic_z: bool = False,
    has_s_dir: bool = False,
    has_s_visco: bool = True,
    has_s_beta_sp: bool = True,
    has_f_dir: bool = True,
    has_f_rad: bool = True,
    has_f_beta_sp: bool = True,
    has_iface: bool = True,
) -> str:
    """Return specialized CUDA C source for 3D collocated GLL ``degree`` (1..5)."""
    kc, blk = sem_gll_3d_block_size(degree)
    if dtype_name not in ("float32", "float64"):
        raise ValueError(f"Unsupported CUDA dtype_name={dtype_name!r}")
    real = "float" if dtype_name == "float32" else "double"
    p1 = int(degree) + 1
    # Verified on SM 8.6 (RTX 3060 Ti) & SM 9.0 (H100, CUDA 13.2):
    # - Standard Q1-Q4 fit cleanly in 80 regs (min_blks=3, 0 B spills on both SM 8.6 & SM 9.0).
    # - Q5 (7 warps/block -> 80-reg cap at min_blks=3) and specialized variants (cell_hetero,
    #   global-memory Voigt, Dirichlet masks) use min_blks=2 (128 regs -> 0 B spills).
    if dtype_name == "float64":
        min_blks = 2 if (int(degree) >= 5 or cell_hetero or not use_const_reg or has_s_dir) else 3
        lb_op = f"__launch_bounds__({blk}, {min_blks})"
    else:
        lb_op = ""
    macros = (
        f"#define DEG {int(degree)}\n"
        f"#define P1 {p1}\n"
        f"#define KC {kc}\n"
        f"#define BLOCK_SIZE {blk}\n"
        f"#define REAL {real}\n"
        f"#define LAUNCH_BOUNDS_OP {lb_op}\n"
        f"#define USE_CONST_REG {1 if use_const_reg else 0}\n"
        f"#define CELL_HETERO {1 if cell_hetero else 0}\n"
        f"#define PERIODIC_X {1 if periodic_x else 0}\n"
        f"#define PERIODIC_Z {1 if periodic_z else 0}\n"
        f"#define HAS_S_DIR {1 if has_s_dir else 0}\n"
        f"#define HAS_S_VISCO {1 if has_s_visco else 0}\n"
        f"#define HAS_S_BETA_SP {1 if has_s_beta_sp else 0}\n"
        f"#define HAS_F_DIR {1 if has_f_dir else 0}\n"
        f"#define HAS_F_RAD {1 if has_f_rad else 0}\n"
        f"#define HAS_F_BETA_SP {1 if has_f_beta_sp else 0}\n"
        f"#define HAS_IFACE {1 if has_iface else 0}\n"
    )
    consts = _format_const_tables_3d(int(degree), dtype_name, use_const_reg)
    return macros + consts + '\nextern "C" {\n' + _SEM_GLL_3D_BODY + '\n}  // extern "C"\n'


@lru_cache(maxsize=128)
def compile_sem_gll_3d_module(
    degree: int,
    dtype_name: str,
    device_id: int = 0,
    *,
    use_const_reg: bool = True,
    cell_hetero: bool = False,
    periodic_x: bool = False,
    periodic_z: bool = False,
    has_s_dir: bool = False,
    has_s_visco: bool = True,
    has_s_beta_sp: bool = True,
    has_f_dir: bool = True,
    has_f_rad: bool = True,
    has_f_beta_sp: bool = True,
    has_iface: bool = True,
) -> Any:
    """Compile and cache the CuPy RawModule for 3D collocated GLL spectral elements."""
    from wavesimfem.device import ensure_cuda_dll_directories

    ensure_cuda_dll_directories()
    import cupy as cp

    src = get_sem_gll_3d_cuda_source(
        degree,
        dtype_name,
        use_const_reg=use_const_reg,
        cell_hetero=cell_hetero,
        periodic_x=periodic_x,
        periodic_z=periodic_z,
        has_s_dir=has_s_dir,
        has_s_visco=has_s_visco,
        has_s_beta_sp=has_s_beta_sp,
        has_f_dir=has_f_dir,
        has_f_rad=has_f_rad,
        has_f_beta_sp=has_f_beta_sp,
        has_iface=has_iface,
    )
    with cp.cuda.Device(device_id):
        mod = cp.RawModule(code=src, options=("--std=c++11",))
        for name in (
            "sem_gll_3d_solid_op",
            "sem_gll_3d_fluid_op",
            "sem_gll_3d_rk4_solid_update",
            "sem_gll_3d_rk4_fluid_update",
            "sem_gll_3d_wave_rk4_solid_update",
            "sem_gll_3d_wave_rk4_fluid_update",
            "sem_gll_3d_rkl2_solid_stage",
            "sem_gll_3d_rkl2_fluid_stage",
            "sem_gll_3d_fluid_energy_kernel",
            "sem_gll_3d_fluid_energy_finalize_kernel",
            "sample_sensors_3d_kernel",
            "bump_counters_3d_kernel",
            "sem_gll_3d_cd2_solid_update",
            "sem_gll_3d_cd2_fluid_update",
            "sem_gll_3d_cd2_sync_vel",
            "sem_gll_3d_rk4_fluid_range_update",
            "sem_gll_3d_lts_collar_op",
        ):
            mod.get_function(name)
    return mod
