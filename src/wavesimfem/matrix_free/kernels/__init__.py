"""Compiled CUDA C kernels (via CuPy RawModule) for 2D structured exact-GL Q1/Q2 and collocated GLL Q1-Q5 matrix-free engines.

Architecture
------------
* **Cell-centered cooperative shared-memory Q1/Q2 tiles (zero global atomics)**
  assign one GPU thread per cell ``(ey, ex)`` across a tile of cells covering
  each ``(BY x BX)`` output-node block (`Q1: 31x7`, `Q2: 62x14`, 100% of 8 warps
  active), evaluating full 2D sum-factorized element contractions once per cell.
* **Exact Q1/Q2 even-odd symmetry basis algebra** exploits the symmetric and
  centrosymmetric structure of 1D Lagrange reference matrices ``M1, K1, G1, G1^T``
  with sequential 9-register Kronecker factoring and zero constant-memory loads.
* **Warp-shuffle X-combine + 2-color Y-scatter** uses ``__shfl_up_sync`` across
  adjacent warp lanes to eliminate x-collisions in registers, cutting shared-memory
  RMWs by 33% and ``__syncthreads()`` barriers in half (4 -> 2 per pass).
* **Compile-time physics specialization** strips inactive viscoelasticity, sponge,
  Dirichlet, radiation, and interface branches at NVRTC compile time (cached by
  feature bitmask), while runtime ``I_base == NULL`` eliminates dead ``P_int``
  traffic whenever ``observable != "particle_velocity"`` and ``record_energy=False``.
* **Shared-memory warp-reduced fluid energy kernel** caches ``(32 x 8)`` cell
  tiles once in shared memory and reduces in ``double`` via warp shuffles.
* **CUDA-Graph compatible** device counters and GPU-resident forcing tables
  capture multi-step blocks plus sensor/energy sampling into single launches.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from wavesimfem.matrix_free.kernels._aux import AUX_KERNELS
from wavesimfem.matrix_free.kernels._cd2 import CD2_KERNELS
from wavesimfem.matrix_free.kernels._cell_ops import CELL_OPS
from wavesimfem.matrix_free.kernels._common import HEADER_PRELUDE, SCATTER_AND_IFACE_OPS
from wavesimfem.matrix_free.kernels._rk4 import RK4_KERNELS
from wavesimfem.matrix_free.kernels._sem_gll import (
    SEM_GLL_CELLS_PER_BLOCK,
    compile_sem_gll_module,
    get_sem_gll_cuda_source,
    sem_gll_block_size,
)

# Thread-block sizes: standard 256-thread (8 warps x 32 lanes, up to 32x8 cells)
# and thin-slab 64-thread (2 warps, 16x4 cells) for thin waveguides / high-SM GPUs.
BLOCK_THREADS = 256
BLOCK_THREADS_THIN = 64

_COMMON_HEADER = HEADER_PRELUDE + CELL_OPS[1:] + SCATTER_AND_IFACE_OPS[1:]
_KERNELS_BODY = (
    '\nextern "C" {\n\n'
    + RK4_KERNELS[1:]
    + AUX_KERNELS[1:]
    + CD2_KERNELS[1:]
    + '}  // extern "C"\n'
)

__all__ = [
    "BLOCK_THREADS",
    "BLOCK_THREADS_THIN",
    "SEM_GLL_CELLS_PER_BLOCK",
    "block_threads",
    "compile_cuda_module",
    "compile_sem_gll_module",
    "get_cuda_source",
    "get_sem_gll_cuda_source",
    "sem_gll_block_size",
    "tile_dims",
]


def block_threads(*, tile_thin: bool = False) -> int:
    """Return thread-block width for standard (256) or thin-slab (64) tile geometry."""
    return BLOCK_THREADS_THIN if tile_thin else BLOCK_THREADS


def tile_dims(degree: int, *, tile_thin: bool = False) -> tuple[int, int]:
    """Return output-node tile ``(bx, by)`` for Q1/Q2 and standard or thin-slab geometry."""
    if degree == 1:
        return (15, 3) if tile_thin else (31, 7)
    if degree == 2:
        return (30, 6) if tile_thin else (62, 14)
    raise ValueError(f"Matrix-free CUDA kernels support Q1 and Q2 only, got degree={degree}")


def get_cuda_source(
    degree: int,
    dtype_name: str,
    *,
    has_s_visco: bool = True,
    has_s_gx: bool = True,
    has_s_gy: bool = True,
    has_s_mono: bool = True,
    has_f_dir: bool = True,
    has_f_rad: bool = True,
    has_iface: bool = True,
    tile_thin: bool = False,
    batched: bool = False,
) -> str:
    """Return specialized CUDA C source for polynomial ``degree``, scalar dtype, and physics flags."""
    if degree not in (1, 2):
        raise ValueError(f"Matrix-free CUDA kernels support Q1 and Q2 only, got degree={degree}")
    if dtype_name not in ("float32", "float64"):
        raise ValueError(
            f"Unsupported CUDA kernel dtype_name={dtype_name!r}; expected 'float32' or 'float64'"
        )
    real = "float" if dtype_name == "float32" else "double"
    is_fp32 = 1 if dtype_name == "float32" else 0
    macros = (
        f"#define DEG {degree}\n"
        f"#define REAL {real}\n"
        f"#define IS_FP32 {is_fp32}\n"
        f"#define TILE_THIN {1 if tile_thin else 0}\n"
        f"#define BATCHED {1 if batched else 0}\n"
        f"#define HAS_S_VISCO {1 if has_s_visco else 0}\n"
        f"#define HAS_S_GX {1 if has_s_gx else 0}\n"
        f"#define HAS_S_GY {1 if has_s_gy else 0}\n"
        f"#define HAS_S_MONO {1 if has_s_mono else 0}\n"
        f"#define HAS_F_DIR {1 if has_f_dir else 0}\n"
        f"#define HAS_F_RAD {1 if has_f_rad else 0}\n"
        f"#define HAS_IFACE {1 if has_iface else 0}\n"
    )
    return macros + _COMMON_HEADER + _KERNELS_BODY


@lru_cache(maxsize=256)
def compile_cuda_module(
    degree: int,
    dtype_name: str,
    device_id: int = 0,
    *,
    has_s_visco: bool = True,
    has_s_gx: bool = True,
    has_s_gy: bool = True,
    has_s_mono: bool = True,
    has_f_dir: bool = True,
    has_f_rad: bool = True,
    has_iface: bool = True,
    tile_thin: bool = False,
    batched: bool = False,
) -> Any:
    """Compile and cache the CuPy RawModule for ``(degree, dtype_name, device_id, physics_flags, tile_thin, batched)``."""
    from wavesimfem.device import ensure_cuda_dll_directories

    ensure_cuda_dll_directories()
    import cupy as cp

    src = get_cuda_source(
        degree,
        dtype_name,
        has_s_visco=has_s_visco,
        has_s_gx=has_s_gx,
        has_s_gy=has_s_gy,
        has_s_mono=has_s_mono,
        has_f_dir=has_f_dir,
        has_f_rad=has_f_rad,
        has_iface=has_iface,
        tile_thin=tile_thin,
        batched=batched,
    )
    with cp.cuda.Device(device_id):
        mod = cp.RawModule(code=src, options=("--std=c++11",))
        # Touch entry points once to force clean compilation at startup.
        for name in (
            "solid_rk4_stage",
            "fluid_rk4_stage",
            "solid_cd2_step",
            "fluid_cd2_step",
            "solid_scaled_matvec",
            "fluid_scaled_matvec",
            "sample_sensors_kernel",
            "sample_velocity_blend_kernel",
            "fluid_energy_cells_kernel",
            "bump_counters_kernel",
            "zero_energy_row_kernel",
        ):
            mod.get_function(name)
        if not batched:
            for name in (
                "fluid_collar_save_y0",
                "fluid_collar_prepare",
                "fluid_collar_poly_step",
                "fluid_collar_restore",
                "rkl2_axpby_kernel",
                "wave_rk4_solid_update_exact",
                "wave_rk4_fluid_update_exact",
            ):
                mod.get_function(name)
    return mod
