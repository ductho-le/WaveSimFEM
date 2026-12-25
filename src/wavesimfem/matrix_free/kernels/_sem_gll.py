"""Compiled CUDA C kernels for structured collocated GLL spectral elements (Q1-Q5).

Architecture
------------
* **4-color deterministic node-per-thread batched-cell scatter** assigns one
  GPU thread per GLL node ``(iy, ix)`` inside ``KC`` cells per thread block
  (``Q1: 32x4=128``, ``Q2: 16x9=144``, ``Q3: 16x16=256``, ``Q4: 8x25=200``,
  ``Q5: 6x36=216`` threads/block; ``< 6.2 KB`` shared memory at Q5 FP64).
* Cells are partitioned into 4 node-disjoint colors ``(ex & 1, ey_loc & 1)``,
  eliminating all ``atomicAdd`` calls and halo recomputation while preserving
  bit-reproducible summation and full CUDA Graph compatibility.
* In collocated GLL, all mass matrices (interior, lateral/vertical mass-sponge,
  exterior radiation edges, and 1D fluid-solid interface coupling) are strictly
  diagonal, enabling single-pass nodal updates for RK4, CD2, Slab LTS-RK4,
  and Proposition 2 ``Strang(RKL2, Wave-RK4, RKL2)``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from wavesimfem.materials import _gll_1d
from wavesimfem.matrix_free.kernels._sem_gll_aux_src import _SEM_GLL_AUX_SRC
from wavesimfem.matrix_free.kernels._sem_gll_ops_src import _SEM_GLL_OPS_SRC

__all__ = [
    "SEM_GLL_CELLS_PER_BLOCK",
    "compile_sem_gll_module",
    "get_sem_gll_cuda_source",
    "sem_gll_block_size",
]

SEM_GLL_CELLS_PER_BLOCK: dict[int, int] = {
    1: 32,  # 32 * 4  = 128 threads
    2: 16,  # 16 * 9  = 144 threads
    3: 16,  # 16 * 16 = 256 threads
    4: 8,  # 8  * 25 = 200 threads
    5: 6,  # 6  * 36 = 216 threads
}


def sem_gll_block_size(degree: int) -> tuple[int, int]:
    """Return ``(kc, block_threads)`` for collocated GLL element ``degree``."""
    deg = int(degree)
    if deg not in SEM_GLL_CELLS_PER_BLOCK:
        raise ValueError(f"Collocated GLL CUDA kernels support Q1-Q5 only, got degree={degree}")
    kc = SEM_GLL_CELLS_PER_BLOCK[deg]
    p1 = deg + 1
    return kc, kc * p1 * p1


def _format_const_tables(degree: int, dtype_name: str) -> str:
    """Emit exact compile-time IEEE-754 GLL weights and differentiation matrix."""
    _, weights, d1 = _gll_1d(int(degree))
    p1 = int(degree) + 1
    suffix = "f" if dtype_name == "float32" else ""
    w_entries = ", ".join(f"{float(v):.17e}{suffix}" for v in weights)
    d_rows = []
    for row in d1:
        d_rows.append("    {" + ", ".join(f"{float(v):.17e}{suffix}" for v in row) + "}")
    d_body = ",\n".join(d_rows)
    return (
        f"__device__ __constant__ REAL GLL_W[{p1}] = {{{w_entries}}};\n"
        f"__device__ __constant__ REAL GLL_D[{p1}][{p1}] = {{\n{d_body}\n}};\n"
    )


_SEM_GLL_BODY = _SEM_GLL_OPS_SRC + _SEM_GLL_AUX_SRC


def get_sem_gll_cuda_source(
    degree: int,
    dtype_name: str,
    *,
    has_s_visco: bool = True,
    has_s_mono: bool = True,
    has_s_beta_sp: bool = True,
    has_f_dir: bool = True,
    has_f_rad: bool = True,
    has_f_beta_sp: bool = True,
    has_iface: bool = True,
) -> str:
    """Return specialized CUDA C source for collocated GLL ``degree`` (1..5)."""
    kc, blk = sem_gll_block_size(degree)
    if dtype_name not in ("float32", "float64"):
        raise ValueError(
            f"Unsupported CUDA kernel dtype_name={dtype_name!r}; expected 'float32' or 'float64'"
        )
    real = "float" if dtype_name == "float32" else "double"
    p1 = int(degree) + 1
    macros = (
        f"#define DEG {int(degree)}\n"
        f"#define P1 {p1}\n"
        f"#define KC {kc}\n"
        f"#define BLOCK_SIZE {blk}\n"
        f"#define REAL {real}\n"
        f"#define HAS_S_VISCO {1 if has_s_visco else 0}\n"
        f"#define HAS_S_MONO {1 if has_s_mono else 0}\n"
        f"#define HAS_S_BETA_SP {1 if has_s_beta_sp else 0}\n"
        f"#define HAS_F_DIR {1 if has_f_dir else 0}\n"
        f"#define HAS_F_RAD {1 if has_f_rad else 0}\n"
        f"#define HAS_F_BETA_SP {1 if has_f_beta_sp else 0}\n"
        f"#define HAS_IFACE {1 if has_iface else 0}\n"
    )
    consts = _format_const_tables(int(degree), dtype_name)
    return macros + consts + '\nextern "C" {\n' + _SEM_GLL_BODY + '\n}  // extern "C"\n'


@lru_cache(maxsize=256)
def compile_sem_gll_module(
    degree: int,
    dtype_name: str,
    device_id: int = 0,
    *,
    has_s_visco: bool = True,
    has_s_mono: bool = True,
    has_s_beta_sp: bool = True,
    has_f_dir: bool = True,
    has_f_rad: bool = True,
    has_f_beta_sp: bool = True,
    has_iface: bool = True,
) -> Any:
    """Compile and cache the CuPy RawModule for collocated GLL spectral elements."""
    from wavesimfem.device import ensure_cuda_dll_directories

    ensure_cuda_dll_directories()
    import cupy as cp

    src = get_sem_gll_cuda_source(
        degree,
        dtype_name,
        has_s_visco=has_s_visco,
        has_s_mono=has_s_mono,
        has_s_beta_sp=has_s_beta_sp,
        has_f_dir=has_f_dir,
        has_f_rad=has_f_rad,
        has_f_beta_sp=has_f_beta_sp,
        has_iface=has_iface,
    )
    with cp.cuda.Device(device_id):
        mod = cp.RawModule(code=src, options=("--std=c++11",))
        for name in (
            "sem_gll_solid_op",
            "sem_gll_fluid_op",
            "sem_gll_rk4_solid_update",
            "sem_gll_rk4_fluid_update",
            "sem_gll_cd2_solid_update",
            "sem_gll_cd2_fluid_update",
            "sem_gll_wave_rk4_solid_update",
            "sem_gll_wave_rk4_fluid_update",
            "sem_gll_rkl2_solid_stage",
            "sem_gll_rkl2_fluid_stage",
            "sem_gll_scaled_finish_solid",
            "sem_gll_scaled_finish_fluid",
            "sem_gll_fluid_energy_kernel",
            "sample_sensors_kernel",
            "sample_velocity_blend_kernel",
            "fluid_collar_save_y0",
            "fluid_collar_prepare",
            "fluid_collar_poly_step",
            "fluid_collar_restore",
            "bump_counters_kernel",
            "zero_energy_row_kernel",
        ):
            mod.get_function(name)
    return mod
