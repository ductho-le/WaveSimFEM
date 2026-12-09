"""Compiled CUDA C kernels (via CuPy RawKernel) for the structured Q1/Q2 matrix-free engine.

Architecture
------------
* **Cell-centered cooperative shared-memory Q1/Q2 tiles (zero global atomics)**
  assign one GPU thread per cell ``(ey, ex)`` across a tile of cells covering
  each ``(BY x BX)`` output-node block (`Q1: 31x7`, `Q2: 62x14`, 100% of 8 warps
  active), evaluating full 2D sum-factorized element contractions once per cell.
* **Exact Q1/Q2 even-odd symmetry basis algebra** exploits the symmetric and
  centrosymmetric structure of 1D Lagrange reference matrices ``M1, K1, G1, G1^T``
  (e.g., ``K1*v`` in 5 FLOPs vs 15, ``M1*v`` in 9 FLOPs vs 15) with sequential
  9-register Kronecker factoring — cutting Q2 cell FLOPs by ~2x with zero
  constant-memory loads and bit-exact algebra.
* **Warp-shuffle X-combine + 2-color Y-scatter** uses ``__shfl_up_sync`` across
  adjacent warp lanes to eliminate x-collisions in registers, cutting shared-memory
  RMWs by 33% and ``__syncthreads()`` barriers in half (4 -> 2 per pass).
* **Compile-time physics specialization** strips inactive viscoelasticity, sponge,
  Dirichlet, and radiation branches at NVRTC compile time (cached by feature
  bitmask), while runtime ``I_base == NULL`` eliminates dead ``P_int`` traffic
  whenever ``observable != "particle_velocity"`` and ``record_energy=False``.
* **Shared-memory warp-reduced fluid energy kernel** caches ``(32 x 8)`` cell
  tiles once in shared memory, evaluates consistent ``M_p`` and ``K_p`` forms
  with exact even-odd contractions in ``REAL``, and reduces in ``double`` via
  warp shuffles + a single ``atomicAdd`` per block.
* **Stride-1 coalesced node epilogue & compact row-band forcing** read/write
  state arrays in stride-1 coalesced order and only touch load arrays inside
  ``[load_row_lo, load_row_hi]``.
* **CUDA-Graph compatible** device counters (``d_step``, ``d_row``,
  ``d_sample_idx``) and GPU-resident forcing tables capture multi-step blocks +
  sensor/energy sampling into single ``graph.launch()`` calls.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

# Thread-block sizes: standard 256-thread (8 warps x 32 lanes, up to 32x8 cells)
# and thin-slab 64-thread (2 warps, 16x4 cells) for thin waveguides / high-SM GPUs.
BLOCK_THREADS = 256
BLOCK_THREADS_THIN = 64
TILE_BX = 62
TILE_BY = 14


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


_COMMON_HEADER = r"""
#define P1 (DEG + 1)
#if TILE_THIN
#define BLOCK_THREADS 64
#define TILE_NX 16
#define TILE_NY 4
#define TILE_TX_MASK 15
#define TILE_TY_SHIFT 4
#if BATCHED
#define FLUID_FP32_MIN_BLOCKS 12
#else
#define FLUID_FP32_MIN_BLOCKS 16
#endif
#if DEG == 1
#define BX 15
#define BY 3
#define SX 19
#define SY 7
#else
#define BX 30
#define BY 6
#define SX 35
#define SY 11
#endif
#else
#define BLOCK_THREADS 256
#define TILE_NX 32
#define TILE_NY 8
#define TILE_TX_MASK 31
#define TILE_TY_SHIFT 5
#if BATCHED
#define FLUID_FP32_MIN_BLOCKS 3
#else
#define FLUID_FP32_MIN_BLOCKS 4
#endif
#if DEG == 1
#define BX 31
#define BY 7
#define SX 35
#define SY 11
#else
#define BX 62
#define BY 14
#define SX 67
#define SY 19
#endif
#endif
// Shared-memory dimensions for fluid_energy_cells_kernel (always 256 threads = 32x8 cells)
#if DEG == 1
#define SX_E 35
#define SY_E 17
#else
#define SX_E 67
#define SY_E 25
#endif

// Exact 1D reference matrices on [0, 1] for Q1 (DEG=1) and Q2 (DEG=2):
//   M1[a][b] = int_0^1 L_a(xi) L_b(xi) dxi
//   K1[a][b] = int_0^1 L_a'(xi) L_b'(xi) dxi
//   G1[a][b] = int_0^1 L_a(xi) L_b'(xi) dxi
#if DEG == 1
__device__ __constant__ REAL c_M1[2][2] = {
    {(REAL)(1.0 / 3.0), (REAL)(1.0 / 6.0)},
    {(REAL)(1.0 / 6.0), (REAL)(1.0 / 3.0)}
};
__device__ __constant__ REAL c_K1[2][2] = {
    {(REAL)(1.0), (REAL)(-1.0)},
    {(REAL)(-1.0), (REAL)(1.0)}
};
__device__ __constant__ REAL c_G1[2][2] = {
    {(REAL)(-0.5), (REAL)(0.5)},
    {(REAL)(-0.5), (REAL)(0.5)}
};
#else
__device__ __constant__ REAL c_M1[3][3] = {
    {(REAL)(4.0 / 30.0), (REAL)(2.0 / 30.0), (REAL)(-1.0 / 30.0)},
    {(REAL)(2.0 / 30.0), (REAL)(16.0 / 30.0), (REAL)(2.0 / 30.0)},
    {(REAL)(-1.0 / 30.0), (REAL)(2.0 / 30.0), (REAL)(4.0 / 30.0)}
};
__device__ __constant__ REAL c_K1[3][3] = {
    {(REAL)(7.0 / 3.0), (REAL)(-8.0 / 3.0), (REAL)(1.0 / 3.0)},
    {(REAL)(-8.0 / 3.0), (REAL)(16.0 / 3.0), (REAL)(-8.0 / 3.0)},
    {(REAL)(1.0 / 3.0), (REAL)(-8.0 / 3.0), (REAL)(7.0 / 3.0)}
};
__device__ __constant__ REAL c_G1[3][3] = {
    {(REAL)(-3.0 / 6.0), (REAL)(4.0 / 6.0), (REAL)(-1.0 / 6.0)},
    {(REAL)(-4.0 / 6.0), (REAL)(0.0), (REAL)(4.0 / 6.0)},
    {(REAL)(1.0 / 6.0), (REAL)(-4.0 / 6.0), (REAL)(3.0 / 6.0)}
};
#endif

// ---------------------------------------------------------------------------
// Exact 1D Even-Odd Symmetry Reference Operators (Zero Constant-Cache Loads)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void apply_M1_arr(const REAL v[P1], REAL o[P1]) {
#if DEG == 1
    const REAL tm = (REAL)(0.25) * (v[0] + v[1]);
    const REAL dm = (REAL)(1.0 / 12.0) * (v[0] - v[1]);
    o[0] = tm + dm;
    o[1] = tm - dm;
#else
    const REAL s = v[0] + v[2];
    const REAL d = v[0] - v[2];
    const REAL tm = (REAL)(1.0 / 20.0) * s + (REAL)(1.0 / 15.0) * v[1];
    const REAL dm = (REAL)(1.0 / 12.0) * d;
    o[0] = tm + dm;
    o[1] = (REAL)(1.0 / 15.0) * s + (REAL)(8.0 / 15.0) * v[1];
    o[2] = tm - dm;
#endif
}

__device__ __forceinline__ void apply_K1_arr(const REAL v[P1], REAL o[P1]) {
#if DEG == 1
    const REAL d = v[0] - v[1];
    o[0] = d;
    o[1] = -d;
#else
    const REAL s = v[0] + v[2];
    const REAL d = v[0] - v[2];
    const REAL tk = (REAL)(4.0 / 3.0) * (s - (REAL)2.0 * v[1]);
    o[0] = tk + d;
    o[1] = (REAL)(-2.0) * tk;
    o[2] = tk - d;
#endif
}

__device__ __forceinline__ void apply_G1_arr(const REAL v[P1], REAL o[P1]) {
#if DEG == 1
    const REAL g = (REAL)(-0.5) * (v[0] - v[1]);
    o[0] = g;
    o[1] = g;
#else
    const REAL s2m = (v[0] + v[2]) - (REAL)2.0 * v[1];
    const REAL d = v[0] - v[2];
    const REAL ge = (REAL)(-1.0 / 3.0) * s2m;
    const REAL go = (REAL)(-1.0 / 6.0) * d;
    o[0] = ge + go;
    o[1] = (REAL)(4.0) * go;
    o[2] = go - ge;
#endif
}

__device__ __forceinline__ void apply_G1T_arr(const REAL v[P1], REAL o[P1]) {
#if DEG == 1
    const REAL g = (REAL)(-0.5) * (v[0] + v[1]);
    o[0] = g;
    o[1] = -g;
#else
    const REAL s = v[0] + v[2];
    const REAL d = v[0] - v[2];
    const REAL gte = (REAL)(-1.0 / 6.0) * s + (REAL)(-2.0 / 3.0) * v[1];
    const REAL gto = (REAL)(-1.0 / 3.0) * d;
    o[0] = gte + gto;
    o[1] = (REAL)(2.0 / 3.0) * d;
    o[2] = gto - gte;
#endif
}

// ---------------------------------------------------------------------------
// Sum-Factorized Full-Cell Contractions (Even-Odd Kronecker Factoring)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void cell_solid_ref_add(
    const REAL sh1[SY][SX], const REAL sh2[SY][SX],
    int ly0, int lx0,
    REAL hx, REAL hy,
    REAL D11, REAL D12, REAL D16, REAL D22, REAL D26, REAL D66,
    REAL loc_r1[P1][P1], REAL loc_r2[P1][P1]
) {
    const REAL hy_hx = hy / hx;
    const REAL hx_hy = hx / hy;
    const REAL c11 = D11 * hy_hx;
    const REAL c66_y = D66 * hx_hy;
    const REAL c66_x = D66 * hy_hx;
    const REAL c22 = D22 * hx_hy;
#if HAS_S_MONO
    const int has_mono = (D16 != (REAL)0.0 || D26 != (REAL)0.0);
    const REAL c16_x = D16 * hy_hx;
    const REAL c26_y = D26 * hx_hy;
#endif

    REAL t[P1][P1];

    // ---- Component 1 (u1 / v1) ----
    // 1) km = (M_y x K_x) * u1
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh1[ly0 + by][lx0 + bx];
        apply_K1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_M1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r1[ay][ax] += c11 * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r2[ay][ax] += c16_x * out[ay];
#endif
        }
    }

    // 2) mk = (K_y x M_x) * u1
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh1[ly0 + by][lx0 + bx];
        apply_M1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_K1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r1[ay][ax] += c66_y * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r2[ay][ax] += c26_y * out[ay];
#endif
        }
    }

    // 3) ggt = (G_y^T x G_x) * u1
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh1[ly0 + by][lx0 + bx];
        apply_G1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_G1T_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r2[ay][ax] += D12 * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r1[ay][ax] += D16 * out[ay];
#endif
        }
    }

    // 4) gtg = (G_y x G_x^T) * u1
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh1[ly0 + by][lx0 + bx];
        apply_G1T_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_G1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r2[ay][ax] += D66 * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r1[ay][ax] += D16 * out[ay];
#endif
        }
    }

    // ---- Component 2 (u2 / v2) ----
    // 1) km = (M_y x K_x) * u2
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh2[ly0 + by][lx0 + bx];
        apply_K1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_M1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r2[ay][ax] += c66_x * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r1[ay][ax] += c16_x * out[ay];
#endif
        }
    }

    // 2) mk = (K_y x M_x) * u2
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh2[ly0 + by][lx0 + bx];
        apply_M1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_K1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r2[ay][ax] += c22 * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r1[ay][ax] += c26_y * out[ay];
#endif
        }
    }

    // 3) ggt = (G_y^T x G_x) * u2
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh2[ly0 + by][lx0 + bx];
        apply_G1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_G1T_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r1[ay][ax] += D66 * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r2[ay][ax] += D26 * out[ay];
#endif
        }
    }

    // 4) gtg = (G_y x G_x^T) * u2
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh2[ly0 + by][lx0 + bx];
        apply_G1T_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_G1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r1[ay][ax] += D12 * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r2[ay][ax] += D26 * out[ay];
#endif
        }
    }
}

#if HAS_S_GX
__device__ __forceinline__ void cell_solid_xsp_add(
    const REAL sh1[SY][SX], const REAL sh2[SY][SX],
    int ly0, int lx0,
    const REAL* __restrict__ sx_m,
    const REAL* __restrict__ sx_k,
    const REAL* __restrict__ sx_g,
    int xsoff,
    REAL hx, REAL hy, REAL alpha_mass, REAL beta_sp,
    REAL D11, REAL D12, REAL D16, REAL D22, REAL D26, REAL D66,
    REAL loc_r1[P1][P1], REAL loc_r2[P1][P1]
) {
    const REAL hy_hx = hy / hx;
    const REAL hx_hy = hx / hy;
#if HAS_S_MONO
    const int has_mono = (D16 != (REAL)0.0 || D26 != (REAL)0.0);
#endif
    const int do_mass = (alpha_mass != (REAL)0.0);
    const int do_stiff = (beta_sp != (REAL)0.0);

    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL xm[P1], xk[P1], xg[P1], xgt[P1];
        REAL o_m[P1], o_k[P1], o_g[P1], o_gt[P1];
        // Component 1
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL sm = (REAL)0.0, sk = (REAL)0.0, sg = (REAL)0.0, sgt = (REAL)0.0;
            const int sy = ly0 + by;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                const REAL v = sh1[sy][lx0 + bx];
                sm += sx_m[xsoff + ax * P1 + bx] * v;
                if (do_stiff) {
                    sk  += sx_k[xsoff + ax * P1 + bx] * v;
                    sg  += sx_g[xsoff + ax * P1 + bx] * v;
                    sgt += sx_g[xsoff + bx * P1 + ax] * v;
                }
            }
            xm[by] = sm; xk[by] = sk; xg[by] = sg; xgt[by] = sgt;
        }
        if (do_mass) {
            apply_M1_arr(xm, o_m);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) loc_r1[ay][ax] += alpha_mass * o_m[ay];
        }
        if (do_stiff) {
            apply_M1_arr(xk, o_m);
            apply_K1_arr(xm, o_k);
            apply_G1_arr(xgt, o_g);
            apply_G1T_arr(xg, o_gt);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                const REAL km = o_m[ay] * hy_hx;
                const REAL mk = o_k[ay] * hx_hy;
                loc_r1[ay][ax] += beta_sp * (D11 * km + D66 * mk);
                loc_r2[ay][ax] += beta_sp * (D12 * o_gt[ay] + D66 * o_g[ay]);
#if HAS_S_MONO
                if (has_mono) {
                    loc_r1[ay][ax] += beta_sp * (D16 * (o_g[ay] + o_gt[ay]));
                    loc_r2[ay][ax] += beta_sp * (D16 * km + D26 * mk);
                }
#endif
            }
        }
        // Component 2
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL sm = (REAL)0.0, sk = (REAL)0.0, sg = (REAL)0.0, sgt = (REAL)0.0;
            const int sy = ly0 + by;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                const REAL v = sh2[sy][lx0 + bx];
                sm += sx_m[xsoff + ax * P1 + bx] * v;
                if (do_stiff) {
                    sk  += sx_k[xsoff + ax * P1 + bx] * v;
                    sg  += sx_g[xsoff + ax * P1 + bx] * v;
                    sgt += sx_g[xsoff + bx * P1 + ax] * v;
                }
            }
            xm[by] = sm; xk[by] = sk; xg[by] = sg; xgt[by] = sgt;
        }
        if (do_mass) {
            apply_M1_arr(xm, o_m);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) loc_r2[ay][ax] += alpha_mass * o_m[ay];
        }
        if (do_stiff) {
            apply_M1_arr(xk, o_m);
            apply_K1_arr(xm, o_k);
            apply_G1_arr(xgt, o_g);
            apply_G1T_arr(xg, o_gt);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                const REAL km = o_m[ay] * hy_hx;
                const REAL mk = o_k[ay] * hx_hy;
                loc_r1[ay][ax] += beta_sp * (D12 * o_g[ay] + D66 * o_gt[ay]);
                loc_r2[ay][ax] += beta_sp * (D66 * km + D22 * mk);
#if HAS_S_MONO
                if (has_mono) {
                    loc_r1[ay][ax] += beta_sp * (D16 * km + D26 * mk);
                    loc_r2[ay][ax] += beta_sp * (D26 * (o_g[ay] + o_gt[ay]));
                }
#endif
            }
        }
    }
}
#endif

#if HAS_S_GY
__device__ __forceinline__ void cell_solid_ysp_add(
    const REAL sh1[SY][SX], const REAL sh2[SY][SX],
    int ly0, int lx0,
    const REAL* __restrict__ sy_m,
    const REAL* __restrict__ sy_k,
    const REAL* __restrict__ sy_g,
    int ysoff,
    REAL hx, REAL hy, REAL alpha_mass, REAL beta_sp,
    REAL D11, REAL D12, REAL D16, REAL D22, REAL D26, REAL D66,
    REAL loc_r1[P1][P1], REAL loc_r2[P1][P1]
) {
    const REAL hy_hx = hy / hx;
    const REAL hx_hy = hx / hy;
#if HAS_S_MONO
    const int has_mono = (D16 != (REAL)0.0 || D26 != (REAL)0.0);
#endif
    const int do_mass = (alpha_mass != (REAL)0.0);
    const int do_stiff = (beta_sp != (REAL)0.0);

    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL xm[P1], xk[P1], xg[P1], xgt[P1];
        // Component 1
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL sm = (REAL)0.0, sk = (REAL)0.0, sg = (REAL)0.0, sgt = (REAL)0.0;
            const int sy = ly0 + by;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                const REAL v = sh1[sy][lx0 + bx];
                sm += c_M1[ax][bx] * v;
                if (do_stiff) {
                    sk  += c_K1[ax][bx] * v;
                    sg  += c_G1[ax][bx] * v;
                    sgt += c_G1[bx][ax] * v;
                }
            }
            xm[by] = sm; xk[by] = sk; xg[by] = sg; xgt[by] = sgt;
        }
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            if (do_mass) {
                REAL mm = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) mm += sy_m[ysoff + ay * P1 + by] * xm[by];
                loc_r1[ay][ax] += alpha_mass * mm;
            }
            if (do_stiff) {
                REAL km = (REAL)0.0, mk = (REAL)0.0, gtg = (REAL)0.0, ggt = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) {
                    km  += sy_m[ysoff + ay * P1 + by] * xk[by];
                    mk  += sy_k[ysoff + ay * P1 + by] * xm[by];
                    gtg += sy_g[ysoff + ay * P1 + by] * xgt[by];
                    ggt += sy_g[ysoff + by * P1 + ay] * xg[by];
                }
                km *= hy_hx;
                mk *= hx_hy;
                loc_r1[ay][ax] += beta_sp * (D11 * km + D66 * mk);
                loc_r2[ay][ax] += beta_sp * (D12 * ggt + D66 * gtg);
#if HAS_S_MONO
                if (has_mono) {
                    loc_r1[ay][ax] += beta_sp * (D16 * (gtg + ggt));
                    loc_r2[ay][ax] += beta_sp * (D16 * km + D26 * mk);
                }
#endif
            }
        }
        // Component 2
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL sm = (REAL)0.0, sk = (REAL)0.0, sg = (REAL)0.0, sgt = (REAL)0.0;
            const int sy = ly0 + by;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                const REAL v = sh2[sy][lx0 + bx];
                sm += c_M1[ax][bx] * v;
                if (do_stiff) {
                    sk  += c_K1[ax][bx] * v;
                    sg  += c_G1[ax][bx] * v;
                    sgt += c_G1[bx][ax] * v;
                }
            }
            xm[by] = sm; xk[by] = sk; xg[by] = sg; xgt[by] = sgt;
        }
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            if (do_mass) {
                REAL mm = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) mm += sy_m[ysoff + ay * P1 + by] * xm[by];
                loc_r2[ay][ax] += alpha_mass * mm;
            }
            if (do_stiff) {
                REAL km = (REAL)0.0, mk = (REAL)0.0, gtg = (REAL)0.0, ggt = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) {
                    km  += sy_m[ysoff + ay * P1 + by] * xk[by];
                    mk  += sy_k[ysoff + ay * P1 + by] * xm[by];
                    gtg += sy_g[ysoff + ay * P1 + by] * xgt[by];
                    ggt += sy_g[ysoff + by * P1 + ay] * xg[by];
                }
                km *= hy_hx;
                mk *= hx_hy;
                loc_r1[ay][ax] += beta_sp * (D12 * gtg + D66 * ggt);
                loc_r2[ay][ax] += beta_sp * (D66 * km + D22 * mk);
#if HAS_S_MONO
                if (has_mono) {
                    loc_r1[ay][ax] += beta_sp * (D16 * km + D26 * mk);
                    loc_r2[ay][ax] += beta_sp * (D26 * (gtg + ggt));
                }
#endif
            }
        }
    }
}
#endif

__device__ __forceinline__ void cell_fluid_ref_set(
    const REAL sh[SY][SX], int ly0, int lx0,
    REAL hy_hx_ir, REAL hx_hy_ir,
    REAL loc_r[P1][P1]
) {
    REAL t[P1][P1];
    // 1) (M_y x K_x) * p
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh[ly0 + by][lx0 + bx];
        apply_K1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_M1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) loc_r[ay][ax] = hy_hx_ir * out[ay];
    }
    // 2) (K_y x M_x) * p
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh[ly0 + by][lx0 + bx];
        apply_M1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_K1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) loc_r[ay][ax] += hx_hy_ir * out[ay];
    }
}

__device__ __forceinline__ void cell_fluid_mass_set(
    const REAL sh[SY][SX], int ly0, int lx0,
    REAL factor,
    REAL loc_r[P1][P1]
) {
    REAL t[P1][P1];
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh[ly0 + by][lx0 + bx];
        apply_M1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_M1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) loc_r[ay][ax] = factor * out[ay];
    }
}

__device__ __forceinline__ void cell_fluid_xsp_add(
    const REAL sh[SY][SX], int ly0, int lx0,
    const REAL* __restrict__ sx_m, const REAL* __restrict__ sx_k, int xsoff,
    REAL alpha_mass, REAL beta_hy_hx_ir, REAL beta_hx_hy_ir,
    REAL loc_r[P1][P1]
) {
    const int do_mass = (alpha_mass != (REAL)0.0);
    const int do_stiff = (beta_hy_hx_ir != (REAL)0.0 || beta_hx_hy_ir != (REAL)0.0);
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL xm[P1], xk[P1], o_m[P1], o_k[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL sm = (REAL)0.0, sk = (REAL)0.0;
            const int sy = ly0 + by;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                const REAL pv = sh[sy][lx0 + bx];
                sm += sx_m[xsoff + ax * P1 + bx] * pv;
                if (do_stiff) sk += sx_k[xsoff + ax * P1 + bx] * pv;
            }
            xm[by] = sm;
            xk[by] = sk;
        }
        if (do_mass) {
            apply_M1_arr(xm, o_m);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) loc_r[ay][ax] += alpha_mass * o_m[ay];
        }
        if (do_stiff) {
            apply_M1_arr(xk, o_m);
            apply_K1_arr(xm, o_k);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                loc_r[ay][ax] += beta_hy_hx_ir * o_m[ay] + beta_hx_hy_ir * o_k[ay];
            }
        }
    }
}

__device__ __forceinline__ void cell_fluid_ysp_add(
    const REAL sh[SY][SX], int ly0, int lx0,
    const REAL* __restrict__ sy_m, const REAL* __restrict__ sy_k, int ysoff,
    REAL alpha_mass, REAL beta_hy_hx_ir, REAL beta_hx_hy_ir,
    REAL loc_r[P1][P1]
) {
    const int do_mass = (alpha_mass != (REAL)0.0);
    const int do_stiff = (beta_hy_hx_ir != (REAL)0.0 || beta_hx_hy_ir != (REAL)0.0);
    REAL t[P1][P1];
    // 1) x-mass contraction M_x * p (used for both alpha_mass * M_y^sp and beta * K_y^sp)
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh[ly0 + by][lx0 + bx];
        apply_M1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            if (do_mass) {
                REAL mm = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) mm += sy_m[ysoff + ay * P1 + by] * t[by][ax];
                loc_r[ay][ax] += alpha_mass * mm;
            }
            if (do_stiff) {
                REAL mk = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) mk += sy_k[ysoff + ay * P1 + by] * t[by][ax];
                loc_r[ay][ax] += beta_hx_hy_ir * mk;
            }
        }
    }
    // 2) x-stiffness contraction K_x * p (reuses t[P1][P1]!)
    if (do_stiff) {
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh[ly0 + by][lx0 + bx];
            apply_K1_arr(row, t[by]);
        }
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                REAL km = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) km += sy_m[ysoff + ay * P1 + by] * t[by][ax];
                loc_r[ay][ax] += beta_hy_hx_ir * km;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Warp-Shuffle X-Combine + 2-Color Y-Scatter (2 Barriers Instead of 4!)
// ---------------------------------------------------------------------------
// Adjacent x-cells live in lanes tx-1 and tx of the same warp. Combining the
// shared x-corner node via __shfl_up_sync removes all x-conflicts so only 2
// y-colors (ey & 1) are required, cutting __syncthreads() in half and shared
// RMW scatter writes by 33%. Handles sparse Pass-2 damping boundaries safely
// via prev_active propagation without extra register buffers.
__device__ __forceinline__ void scatter_solid_2color(
    REAL loc_r1[P1][P1], REAL loc_r2[P1][P1],
    int in_cell, int active, int ey, int ybase, int xbase,
    int tx, int n_cx, int i0, int j0,
    REAL sh_r1[BY][BX], REAL sh_r2[BY][BX]
) {
    const int prev_active = __shfl_up_sync(0xffffffffu, active, 1);
    const int recv_left = (in_cell && tx > 0 && prev_active);
    #pragma unroll
    for (int ay = 0; ay < P1; ++ay) {
        const REAL r1_hi = active ? loc_r1[ay][DEG] : (REAL)0.0;
        const REAL r2_hi = active ? loc_r2[ay][DEG] : (REAL)0.0;
        const REAL p1 = __shfl_up_sync(0xffffffffu, r1_hi, 1);
        const REAL p2 = __shfl_up_sync(0xffffffffu, r2_hi, 1);
        if (recv_left) {
            loc_r1[ay][0] = active ? (loc_r1[ay][0] + p1) : p1;
            loc_r2[ay][0] = active ? (loc_r2[ay][0] + p2) : p2;
        }
    }
    const int my_ycolor = (active || recv_left) ? (ey & 1) : -1;
    #pragma unroll
    for (int yc = 0; yc < 2; ++yc) {
        if (my_ycolor == yc) {
            if (active) {
                #pragma unroll
                for (int ay = 0; ay < P1; ++ay) {
                    const int oy = (ybase + ay) - j0;
                    if (oy >= 0 && oy < BY) {
                        #pragma unroll
                        for (int ax = 0; ax < DEG; ++ax) {
                            const int ox = (xbase + ax) - i0;
                            if (ox >= 0 && ox < BX) {
                                sh_r1[oy][ox] += loc_r1[ay][ax];
                                sh_r2[oy][ox] += loc_r2[ay][ax];
                            }
                        }
                        if (tx == n_cx - 1) {
                            const int ox = (xbase + DEG) - i0;
                            if (ox >= 0 && ox < BX) {
                                sh_r1[oy][ox] += loc_r1[ay][DEG];
                                sh_r2[oy][ox] += loc_r2[ay][DEG];
                            }
                        }
                    }
                }
            } else {
                const int ox = xbase - i0;
                if (ox >= 0 && ox < BX) {
                    #pragma unroll
                    for (int ay = 0; ay < P1; ++ay) {
                        const int oy = (ybase + ay) - j0;
                        if (oy >= 0 && oy < BY) {
                            sh_r1[oy][ox] += loc_r1[ay][0];
                            sh_r2[oy][ox] += loc_r2[ay][0];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void scatter_fluid_2color(
    REAL loc_r[P1][P1],
    int in_cell, int active, int ey, int ybase, int xbase,
    int tx, int n_cx, int i0, int j0,
    REAL sh_r[BY][BX]
) {
    const int prev_active = __shfl_up_sync(0xffffffffu, active, 1);
    const int recv_left = (in_cell && tx > 0 && prev_active);
    #pragma unroll
    for (int ay = 0; ay < P1; ++ay) {
        const REAL r_hi = active ? loc_r[ay][DEG] : (REAL)0.0;
        const REAL pv = __shfl_up_sync(0xffffffffu, r_hi, 1);
        if (recv_left) {
            loc_r[ay][0] = active ? (loc_r[ay][0] + pv) : pv;
        }
    }
    const int my_ycolor = (active || recv_left) ? (ey & 1) : -1;
    #pragma unroll
    for (int yc = 0; yc < 2; ++yc) {
        if (my_ycolor == yc) {
            if (active) {
                #pragma unroll
                for (int ay = 0; ay < P1; ++ay) {
                    const int oy = (ybase + ay) - j0;
                    if (oy >= 0 && oy < BY) {
                        #pragma unroll
                        for (int ax = 0; ax < DEG; ++ax) {
                            const int ox = (xbase + ax) - i0;
                            if (ox >= 0 && ox < BX) {
                                sh_r[oy][ox] += loc_r[ay][ax];
                            }
                        }
                        if (tx == n_cx - 1) {
                            const int ox = (xbase + DEG) - i0;
                            if (ox >= 0 && ox < BX) {
                                sh_r[oy][ox] += loc_r[ay][DEG];
                            }
                        }
                    }
                }
            } else {
                const int ox = xbase - i0;
                if (ox >= 0 && ox < BX) {
                    #pragma unroll
                    for (int ay = 0; ay < P1; ++ay) {
                        const int oy = (ybase + ay) - j0;
                        if (oy >= 0 && oy < BY) {
                            sh_r[oy][ox] += loc_r[ay][0];
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// 1D consistent mass contraction along x for horizontal interface / radiation rows.
__device__ __forceinline__ REAL contract_1d_x_row(
    const REAL* __restrict__ field_row,
    const REAL* __restrict__ inv_sqrt_wx,
    REAL inv_sqrt_wy_val,
    int i, int Nx, int nx, REAL hx
) {
    const int ex_lo = (i % DEG == 0) ? ((i > 0) ? (i / DEG - 1) : 0) : (i / DEG);
    const int ex_hi = (i % DEG == 0) ? ((i / DEG < nx) ? (i / DEG) : (nx - 1)) : (i / DEG);
    REAL acc = (REAL)0.0;
    for (int ex = ex_lo; ex <= ex_hi; ++ex) {
        const int base = ex * DEG;
        const int ax = i - base;
        REAL s = (REAL)0.0;
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) {
            const int col = base + bx;
            const REAL val = field_row[col] * (inv_sqrt_wx[col] * inv_sqrt_wy_val);
            s += c_M1[ax][bx] * val;
        }
        acc += hx * s;
    }
    return acc;
}

#if HAS_F_DIR
__device__ __forceinline__ REAL contract_1d_x_row_masked(
    const REAL* __restrict__ field_row,
    const signed char* __restrict__ free_row,
    const REAL* __restrict__ inv_sqrt_wx,
    REAL inv_sqrt_wy_val,
    int i, int Nx, int nx, REAL hx
) {
    const int ex_lo = (i % DEG == 0) ? ((i > 0) ? (i / DEG - 1) : 0) : (i / DEG);
    const int ex_hi = (i % DEG == 0) ? ((i / DEG < nx) ? (i / DEG) : (nx - 1)) : (i / DEG);
    REAL acc = (REAL)0.0;
    for (int ex = ex_lo; ex <= ex_hi; ++ex) {
        const int base = ex * DEG;
        const int ax = i - base;
        REAL s = (REAL)0.0;
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) {
            const int col = base + bx;
            const REAL val = free_row[col]
                ? (field_row[col] * (inv_sqrt_wx[col] * inv_sqrt_wy_val))
                : (REAL)0.0;
            s += c_M1[ax][bx] * val;
        }
        acc += hx * s;
    }
    return acc;
}
#endif
"""

_KERNELS_BODY = r"""
extern "C" {

// ---------------------------------------------------------------------------
// Fused Solid RK4 Stage Kernel (cell-centered even-odd tile, 2-color scatter)
// ---------------------------------------------------------------------------
__global__ void solid_rk4_stage(
    const REAL* __restrict__ U1_base, const REAL* __restrict__ U2_base,
    const REAL* __restrict__ V1_base, const REAL* __restrict__ V2_base,
    const REAL* __restrict__ U1_in,   const REAL* __restrict__ U2_in,
    const REAL* __restrict__ V1_in,   const REAL* __restrict__ V2_in,
    REAL* __restrict__ U1_out,        REAL* __restrict__ U2_out,
    REAL* __restrict__ V1_out,        REAL* __restrict__ V2_out,
    REAL* __restrict__ acc_u1,        REAL* __restrict__ acc_u2,
    REAL* __restrict__ acc_v1,        REAL* __restrict__ acc_v2,
    const REAL* __restrict__ P_in,            // NULL if uncoupled
    REAL* __restrict__ au2_iface,             // NULL if uncoupled, shape [n_ifaces, Nx]
    const REAL* __restrict__ load_u1,         // NULL or compact [load_row_hi - load_row_lo + 1, Nx]
    const REAL* __restrict__ load_u2,
    int load_row_lo,
    int load_row_hi,
    const REAL* __restrict__ src_table,       // NULL or [n_steps, 4, n_terms]
    const int*  __restrict__ d_step,          // NULL or [1]
    int step_offset,
    int src_stride_terms,
    int stage_idx,
    REAL dt,
    int Nx, int Ny_s, int nx,
#if BATCHED
    const REAL* __restrict__ hx_arr,
    const REAL* __restrict__ alpha_sp_arr,
    const REAL* __restrict__ beta_sp_arr,
#else
    REAL hx,
    REAL alpha_sp, REAL beta_sp,
#endif
    const REAL* __restrict__ inv_sqrt_wx,     // [Nx]
    const REAL* __restrict__ inv_sqrt_wy_s,   // [Ny_s]
    const REAL* __restrict__ inv_sqrt_wy_p,   // NULL or [Ny_f]
    const int*  __restrict__ cell_lo,         // [Ny_s]
    const int*  __restrict__ cell_hi,         // [Ny_s]
    const int*  __restrict__ cell_node_base,  // [ny_s_cells]
    const REAL* __restrict__ cell_hy,         // [ny_s_cells]
    const REAL* __restrict__ cell_rho,        // [ny_s_cells]
    const REAL* __restrict__ cell_D,          // [ny_s_cells, 6]
    const REAL* __restrict__ cell_Dv,         // [ny_s_cells, 6]
    const signed char* __restrict__ cell_has_visco, // [ny_s_cells]
    const signed char* __restrict__ cell_has_gy,    // [ny_s_cells]
    const REAL* __restrict__ sy_m,            // [ny_s_cells, P1, P1]
    const REAL* __restrict__ sy_k,            // [ny_s_cells, P1, P1]
    const REAL* __restrict__ sy_g,            // [ny_s_cells, P1, P1]
    const signed char* __restrict__ col_has_gx,     // [nx]
    const REAL* __restrict__ sx_m,            // [nx, P1, P1]
    const REAL* __restrict__ sx_k,            // [nx, P1, P1]
    const REAL* __restrict__ sx_g,            // [nx, P1, P1]
    const int*  __restrict__ iface_fluid_row, // [Ny_s], -1 if none
    const int*  __restrict__ iface_slot,      // [Ny_s], -1 if none
    const REAL* __restrict__ iface_sign,      // [Ny_s], 0, +1, or -1
    int has_any_damping,
    REAL s_force_direct
#if BATCHED
    , int Ny_f, int ny_s_cells, int n_ifaces, long long src_b_stride
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _ns = (size_t)Ny_s * (size_t)Nx;
    U1_base += _b * _ns; U2_base += _b * _ns; V1_base += _b * _ns; V2_base += _b * _ns;
    U1_in   += _b * _ns; U2_in   += _b * _ns; V1_in   += _b * _ns; V2_in   += _b * _ns;
    U1_out  += _b * _ns; U2_out  += _b * _ns; V1_out  += _b * _ns; V2_out  += _b * _ns;
    acc_u1  += _b * _ns; acc_u2  += _b * _ns; acc_v1  += _b * _ns; acc_v2  += _b * _ns;
#if HAS_IFACE
    if (P_in != 0) P_in += _b * (size_t)Ny_f * (size_t)Nx;
    if (au2_iface != 0) au2_iface += _b * (size_t)n_ifaces * (size_t)Nx;
    if (inv_sqrt_wy_p != 0) inv_sqrt_wy_p += _b * (size_t)Ny_f;
#endif
    const size_t _lstride = (load_row_lo <= load_row_hi)
        ? ((size_t)(load_row_hi - load_row_lo + 1) * (size_t)Nx) : 0;
    if (load_u1 != 0) load_u1 += _b * _lstride;
    if (load_u2 != 0) load_u2 += _b * _lstride;
    if (src_table != 0) src_table += _b * (size_t)src_b_stride;
    const REAL hx = hx_arr[_b];
    const REAL alpha_sp = alpha_sp_arr[_b];
    const REAL beta_sp = beta_sp_arr[_b];
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy_s += _b * (size_t)Ny_s;
    const size_t _ncs = (size_t)ny_s_cells;
    cell_hy += _b * _ncs;
    cell_rho += _b * _ncs;
    cell_D += _b * _ncs * 6;
    cell_Dv += _b * _ncs * 6;
    cell_has_visco += _b * _ncs;
    cell_has_gy += _b * _ncs;
    sy_m += _b * _ncs * (P1 * P1);
    sy_k += _b * _ncs * (P1 * P1);
    sy_g += _b * _ncs * (P1 * P1);
    col_has_gx += _b * (size_t)nx;
    sx_m += _b * (size_t)nx * (P1 * P1);
    sx_k += _b * (size_t)nx * (P1 * P1);
    sx_g += _b * (size_t)nx * (P1 * P1);
#endif
    __shared__ REAL sh_f1[SY][SX];
    __shared__ REAL sh_f2[SY][SX];
    __shared__ REAL sh_r1[BY][BX];
    __shared__ REAL sh_r2[BY][BX];
#if HAS_S_VISCO || HAS_S_GX || HAS_S_GY
    __shared__ int blk_has_damp;
#endif

    const int tid = threadIdx.x;
    const int tx = tid & TILE_TX_MASK;
    const int ty = tid >> TILE_TY_SHIFT;
    const int i0 = blockIdx.x * BX;
    const int j0 = blockIdx.y * BY;
    const int i_end = (i0 + BX < Nx) ? (i0 + BX - 1) : (Nx - 1);
    const int j_end = (j0 + BY < Ny_s) ? (j0 + BY - 1) : (Ny_s - 1);

    const int ex_b0 = (i0 % DEG == 0) ? ((i0 > 0) ? (i0 / DEG - 1) : 0) : (i0 / DEG);
    const int ex_b1 = (i_end % DEG == 0) ? ((i_end / DEG < nx) ? (i_end / DEG) : (nx - 1)) : (i_end / DEG);
    const int ey_b0 = cell_lo[j0];
    const int ey_b1 = cell_hi[j_end];
    const int n_cx = ex_b1 - ex_b0 + 1;
    const int n_cy = ey_b1 - ey_b0 + 1;

    const int x_min = ex_b0 * DEG;
    const int x_max = ex_b1 * DEG + DEG;
    const int y_min = cell_node_base[ey_b0];
    const int y_max = cell_node_base[ey_b1] + DEG;
    const int load_nx = x_max - x_min + 1;
    const int load_ny = y_max - y_min + 1;

#if HAS_S_VISCO || HAS_S_GX || HAS_S_GY
    if (tid == 0) {
        int hd = 0;
        if (has_any_damping) {
#if HAS_S_VISCO || HAS_S_GY
            for (int ey = ey_b0; ey <= ey_b1; ++ey) {
                if (
#if HAS_S_VISCO
                    cell_has_visco[ey]
#else
                    0
#endif
                    ||
#if HAS_S_GY
                    cell_has_gy[ey]
#else
                    0
#endif
                ) {
                    hd = 1;
                    break;
                }
            }
#endif
#if HAS_S_GX
            if (!hd) {
                for (int ex = ex_b0; ex <= ex_b1; ++ex) {
                    if (col_has_gx[ex]) {
                        hd = 1;
                        break;
                    }
                }
            }
#endif
        }
        blk_has_damp = hd;
    }
#endif
    for (int ly = ty; ly < load_ny; ly += TILE_NY) {
        const int gy = y_min + ly;
        const REAL inv_y = inv_sqrt_wy_s[gy];
        const int roff = gy * Nx + x_min;
        for (int lx = tx; lx < load_nx; lx += TILE_NX) {
            const REAL inv_s = inv_sqrt_wx[x_min + lx] * inv_y;
            sh_f1[ly][lx] = U1_in[roff + lx] * inv_s;
            sh_f2[ly][lx] = U2_in[roff + lx] * inv_s;
        }
    }
    for (int oy = ty; oy < BY; oy += TILE_NY) {
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            sh_r1[oy][ox] = (REAL)0.0;
            sh_r2[oy][ox] = (REAL)0.0;
        }
    }
    __syncthreads();

    // Pass 1: Elastic stiffness K_s * u
    for (int cy_base = 0; cy_base < n_cy; cy_base += TILE_NY) {
        const int cy = cy_base + ty;
        const int in_cell = (cy < n_cy && tx < n_cx);
        int ey = 0, ybase = 0, xbase = 0;
        REAL loc_r1[P1][P1], loc_r2[P1][P1];
        if (in_cell) {
            ey = ey_b0 + cy;
            const int ex = ex_b0 + tx;
            ybase = cell_node_base[ey];
            xbase = ex * DEG;
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                #pragma unroll
                for (int ax = 0; ax < P1; ++ax) {
                    loc_r1[ay][ax] = (REAL)0.0;
                    loc_r2[ay][ax] = (REAL)0.0;
                }
            }
            const int doff = ey * 6;
            cell_solid_ref_add(
                sh_f1, sh_f2, ybase - y_min, xbase - x_min,
                hx, cell_hy[ey],
                cell_D[doff + 0], cell_D[doff + 1], cell_D[doff + 2],
                cell_D[doff + 3], cell_D[doff + 4], cell_D[doff + 5],
                loc_r1, loc_r2
            );
        }
        scatter_solid_2color(
            loc_r1, loc_r2, in_cell, in_cell, ey, ybase, xbase,
            tx, n_cx, i0, j0, sh_r1, sh_r2
        );
    }

#if HAS_S_VISCO || HAS_S_GX || HAS_S_GY
    // Pass 2: Damping D_s * v (compiled only for enabled terms, skipped on undamped blocks)
    if (blk_has_damp) {
        for (int ly = ty; ly < load_ny; ly += TILE_NY) {
            const int gy = y_min + ly;
            const REAL inv_y = inv_sqrt_wy_s[gy];
            const int roff = gy * Nx + x_min;
            for (int lx = tx; lx < load_nx; lx += TILE_NX) {
                const REAL inv_s = inv_sqrt_wx[x_min + lx] * inv_y;
                sh_f1[ly][lx] = V1_in[roff + lx] * inv_s;
                sh_f2[ly][lx] = V2_in[roff + lx] * inv_s;
            }
        }
        __syncthreads();

        for (int cy_base = 0; cy_base < n_cy; cy_base += TILE_NY) {
            const int cy = cy_base + ty;
            const int in_cell = (cy < n_cy && tx < n_cx);
            int active = 0;
            int ey = 0, ybase = 0, xbase = 0;
            REAL loc_r1[P1][P1], loc_r2[P1][P1];
            if (in_cell) {
                ey = ey_b0 + cy;
                const int ex = ex_b0 + tx;
                ybase = cell_node_base[ey];
                xbase = ex * DEG;
#if HAS_S_VISCO
                const int h_visco = (int)cell_has_visco[ey];
#else
                const int h_visco = 0;
#endif
#if HAS_S_GX
                const int h_gx = (int)col_has_gx[ex];
#else
                const int h_gx = 0;
#endif
#if HAS_S_GY
                const int h_gy = (int)cell_has_gy[ey];
#else
                const int h_gy = 0;
#endif
                if (h_visco || h_gx || h_gy) {
                    active = 1;
                    const int ly0 = ybase - y_min;
                    const int lx0 = xbase - x_min;
                    const REAL hy = cell_hy[ey];
                    const int doff = ey * 6;
                    #pragma unroll
                    for (int ay = 0; ay < P1; ++ay) {
                        #pragma unroll
                        for (int ax = 0; ax < P1; ++ax) {
                            loc_r1[ay][ax] = (REAL)0.0;
                            loc_r2[ay][ax] = (REAL)0.0;
                        }
                    }
#if HAS_S_VISCO
                    if (h_visco) {
                        cell_solid_ref_add(
                            sh_f1, sh_f2, ly0, lx0, hx, hy,
                            cell_Dv[doff + 0], cell_Dv[doff + 1], cell_Dv[doff + 2],
                            cell_Dv[doff + 3], cell_Dv[doff + 4], cell_Dv[doff + 5],
                            loc_r1, loc_r2
                        );
                    }
#endif
#if HAS_S_GX
                    if (h_gx) {
                        cell_solid_xsp_add(
                            sh_f1, sh_f2, ly0, lx0, sx_m, sx_k, sx_g, ex * P1 * P1,
                            hx, hy, alpha_sp * cell_rho[ey] * hx * hy, beta_sp,
                            cell_D[doff + 0], cell_D[doff + 1], cell_D[doff + 2],
                            cell_D[doff + 3], cell_D[doff + 4], cell_D[doff + 5],
                            loc_r1, loc_r2
                        );
                    }
#endif
#if HAS_S_GY
                    if (h_gy) {
                        cell_solid_ysp_add(
                            sh_f1, sh_f2, ly0, lx0, sy_m, sy_k, sy_g, ey * P1 * P1,
                            hx, hy, alpha_sp * cell_rho[ey] * hx * hy, beta_sp,
                            cell_D[doff + 0], cell_D[doff + 1], cell_D[doff + 2],
                            cell_D[doff + 3], cell_D[doff + 4], cell_D[doff + 5],
                            loc_r1, loc_r2
                        );
                    }
#endif
                }
            }
            scatter_solid_2color(
                loc_r1, loc_r2, in_cell, active, ey, ybase, xbase,
                tx, n_cx, i0, j0, sh_r1, sh_r2
            );
        }
    }
#endif

    // Stride-1 coalesced node epilogue: interface coupling, compact forcing, fused RK4 update.
    const REAL sf_val = (load_row_lo <= load_row_hi)
        ? ((src_table != 0)
            ? src_table[(((size_t)(d_step[0] + step_offset)) * 4 + (size_t)stage_idx) * (size_t)src_stride_terms + 0]
            : s_force_direct)
        : (REAL)0.0;

    for (int oy = ty; oy < BY; oy += TILE_NY) {
        const int gj = j0 + oy;
        if (gj >= Ny_s) continue;
#if HAS_IFACE
        const int frow = (P_in != 0) ? iface_fluid_row[gj] : -1;
#endif
        const REAL inv_wy = inv_sqrt_wy_s[gj];
        const int row_has_load = (sf_val != (REAL)0.0 && gj >= load_row_lo && gj <= load_row_hi);
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            const int gi = i0 + ox;
            if (gi >= Nx) continue;

            REAL r1 = sh_r1[oy][ox];
            REAL r2 = sh_r2[oy][ox];

#if HAS_IFACE
            if (frow >= 0) {
                const REAL cp = contract_1d_x_row(
                    P_in + frow * Nx, inv_sqrt_wx, inv_sqrt_wy_p[frow], gi, Nx, nx, hx
                );
                r2 += iface_sign[gj] * cp;
            }
#endif

            const int goff = gj * Nx + gi;
            const REAL inv_s = inv_sqrt_wx[gi] * inv_wy;
            REAL a1 = -r1 * inv_s;
            REAL a2 = -r2 * inv_s;

            if (row_has_load) {
                const int loff = (gj - load_row_lo) * Nx + gi;
                if (load_u1 != 0) a1 += sf_val * load_u1[loff];
                if (load_u2 != 0) a2 += sf_val * load_u2[loff];
            }

#if HAS_IFACE
            if (au2_iface != 0 && frow >= 0) {
                const int slot = iface_slot[gj];
                au2_iface[slot * Nx + gi] = a2 * inv_s;
            }
#endif

            const REAL vs1 = V1_in[goff];
            const REAL vs2 = V2_in[goff];
            if (stage_idx == 0) {
                acc_u1[goff] = vs1;
                acc_u2[goff] = vs2;
                acc_v1[goff] = a1;
                acc_v2[goff] = a2;
                const REAL h = (REAL)0.5 * dt;
                U1_out[goff] = U1_base[goff] + h * vs1;
                U2_out[goff] = U2_base[goff] + h * vs2;
                V1_out[goff] = vs1 + h * a1;
                V2_out[goff] = vs2 + h * a2;
            } else if (stage_idx == 1) {
                acc_u1[goff] += (REAL)2.0 * vs1;
                acc_u2[goff] += (REAL)2.0 * vs2;
                acc_v1[goff] += (REAL)2.0 * a1;
                acc_v2[goff] += (REAL)2.0 * a2;
                const REAL h = (REAL)0.5 * dt;
                U1_out[goff] = U1_base[goff] + h * vs1;
                U2_out[goff] = U2_base[goff] + h * vs2;
                V1_out[goff] = V1_base[goff] + h * a1;
                V2_out[goff] = V2_base[goff] + h * a2;
            } else if (stage_idx == 2) {
                acc_u1[goff] += (REAL)2.0 * vs1;
                acc_u2[goff] += (REAL)2.0 * vs2;
                acc_v1[goff] += (REAL)2.0 * a1;
                acc_v2[goff] += (REAL)2.0 * a2;
                U1_out[goff] = U1_base[goff] + dt * vs1;
                U2_out[goff] = U2_base[goff] + dt * vs2;
                V1_out[goff] = V1_base[goff] + dt * a1;
                V2_out[goff] = V2_base[goff] + dt * a2;
            } else {
                const REAL c6 = dt / (REAL)6.0;
                U1_out[goff] = U1_base[goff] + c6 * (acc_u1[goff] + vs1);
                U2_out[goff] = U2_base[goff] + c6 * (acc_u2[goff] + vs2);
                V1_out[goff] = V1_base[goff] + c6 * (acc_v1[goff] + a1);
                V2_out[goff] = V2_base[goff] + c6 * (acc_v2[goff] + a2);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Acoustic Fluid RK4 Stage Kernel (cell-centered even-odd tile, 2-color)
// ---------------------------------------------------------------------------
#if IS_FP32
__launch_bounds__(BLOCK_THREADS, FLUID_FP32_MIN_BLOCKS)
#endif
__global__ void fluid_rk4_stage(
    const REAL* __restrict__ P_base, const REAL* __restrict__ W_base, const REAL* __restrict__ I_base,
    const REAL* __restrict__ P_in,   const REAL* __restrict__ W_in,
    REAL* __restrict__ P_out,        REAL* __restrict__ W_out,        REAL* __restrict__ I_out,
    REAL* __restrict__ acc_p,        REAL* __restrict__ acc_w,        REAL* __restrict__ acc_I,
    const REAL* __restrict__ au2_iface,      // NULL if uncoupled, [n_ifaces, Nx]
    const REAL* __restrict__ load_p0,        // NULL or compact [load_row_hi - load_row_lo + 1, Nx]
    const REAL* __restrict__ load_dp,        // NULL or compact [load_row_hi - load_row_lo + 1, Nx]
    int load_row_lo,
    int load_row_hi,
    const REAL* __restrict__ src_table,      // NULL or [n_steps, 4, n_terms]
    const int*  __restrict__ d_step,         // NULL or [1]
    int step_offset,
    int src_stride_terms,
    int stage_idx,
    REAL dt,
    int Nx, int Ny_f, int nx,
#if BATCHED
    const REAL* __restrict__ hx_arr,
    const REAL* __restrict__ alpha_sp_arr,
    const REAL* __restrict__ beta_sp_arr,
#else
    REAL hx,
    REAL alpha_sp, REAL beta_sp,
#endif
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const int*  __restrict__ cell_lo,
    const int*  __restrict__ cell_hi,
    const int*  __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_inv_K,
    const REAL* __restrict__ cell_inv_rho,
    const signed char* __restrict__ cell_has_gy,
    const REAL* __restrict__ sy_m,
    const REAL* __restrict__ sy_k,
    const signed char* __restrict__ col_has_gx,
    const REAL* __restrict__ sx_m,
    const REAL* __restrict__ sx_k,
    const REAL* __restrict__ rad_horiz,
    const REAL* __restrict__ rad_left,
    const REAL* __restrict__ rad_right,
    const int*  __restrict__ iface_slot,
    const REAL* __restrict__ iface_sign,
    int has_any_damping,
    REAL s_p0_direct,
    REAL s_dp_direct
#if BATCHED
    , int ny_f_cells, int n_ifaces, long long src_b_stride
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nf = (size_t)Ny_f * (size_t)Nx;
    P_base += _b * _nf; W_base += _b * _nf;
    if (I_base != 0) I_base += _b * _nf;
    P_in   += _b * _nf; W_in   += _b * _nf;
    P_out  += _b * _nf; W_out  += _b * _nf;
    if (I_out != 0) I_out += _b * _nf;
    acc_p  += _b * _nf; acc_w  += _b * _nf;
    if (acc_I != 0) acc_I += _b * _nf;
#if HAS_F_DIR
    free_mask += _b * _nf;
#endif
#if HAS_IFACE
    if (au2_iface != 0) au2_iface += _b * (size_t)n_ifaces * (size_t)Nx;
#endif
    const size_t _lstride = (load_row_lo <= load_row_hi)
        ? ((size_t)(load_row_hi - load_row_lo + 1) * (size_t)Nx) : 0;
    if (load_p0 != 0) load_p0 += _b * _lstride;
    if (load_dp != 0) load_dp += _b * _lstride;
    if (src_table != 0) src_table += _b * (size_t)src_b_stride;
    const REAL hx = hx_arr[_b];
    const REAL alpha_sp = alpha_sp_arr[_b];
    const REAL beta_sp = beta_sp_arr[_b];
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy_p += _b * (size_t)Ny_f;
    const size_t _ncf = (size_t)ny_f_cells;
    cell_hy += _b * _ncf;
    cell_inv_K += _b * _ncf;
    cell_inv_rho += _b * _ncf;
    cell_has_gy += _b * _ncf;
    sy_m += _b * _ncf * (P1 * P1);
    sy_k += _b * _ncf * (P1 * P1);
    col_has_gx += _b * (size_t)nx;
    sx_m += _b * (size_t)nx * (P1 * P1);
    sx_k += _b * (size_t)nx * (P1 * P1);
    rad_horiz += _b * (size_t)Ny_f;
    rad_left += _b * _ncf;
    rad_right += _b * _ncf;
#endif
    __shared__ REAL sh_f[SY][SX];
    __shared__ REAL sh_r[BY][BX];
    __shared__ int blk_has_damp;

    const int tid = threadIdx.x;
    const int tx = tid & TILE_TX_MASK;
    const int ty = tid >> TILE_TY_SHIFT;
    const int i0 = blockIdx.x * BX;
    const int j0 = blockIdx.y * BY;
    const int i_end = (i0 + BX < Nx) ? (i0 + BX - 1) : (Nx - 1);
    const int j_end = (j0 + BY < Ny_f) ? (j0 + BY - 1) : (Ny_f - 1);

    const int ex_b0 = (i0 % DEG == 0) ? ((i0 > 0) ? (i0 / DEG - 1) : 0) : (i0 / DEG);
    const int ex_b1 = (i_end % DEG == 0) ? ((i_end / DEG < nx) ? (i_end / DEG) : (nx - 1)) : (i_end / DEG);
    const int ey_b0 = cell_lo[j0];
    const int ey_b1 = cell_hi[j_end];
    const int n_cx = ex_b1 - ex_b0 + 1;
    const int n_cy = ey_b1 - ey_b0 + 1;

    const int x_min = ex_b0 * DEG;
    const int x_max = ex_b1 * DEG + DEG;
    const int y_min = cell_node_base[ey_b0];
    const int y_max = cell_node_base[ey_b1] + DEG;
    const int load_nx = x_max - x_min + 1;
    const int load_ny = y_max - y_min + 1;

    if (tid == 0) {
        int hd = 0;
        if (has_any_damping) {
            for (int ey = ey_b0; ey <= ey_b1; ++ey) {
                if (cell_has_gy[ey]
#if HAS_F_RAD
                    || (ex_b0 == 0 && rad_left[ey] != (REAL)0.0)
                    || (ex_b1 == nx - 1 && rad_right[ey] != (REAL)0.0)
#endif
                ) {
                    hd = 1;
                    break;
                }
            }
            if (!hd) {
                for (int ex = ex_b0; ex <= ex_b1; ++ex) {
                    if (col_has_gx[ex]) {
                        hd = 1;
                        break;
                    }
                }
            }
        }
        blk_has_damp = hd;
    }
    for (int ly = ty; ly < load_ny; ly += TILE_NY) {
        const int gy = y_min + ly;
        const REAL inv_y = inv_sqrt_wy_p[gy];
        const int roff = gy * Nx + x_min;
        for (int lx = tx; lx < load_nx; lx += TILE_NX) {
            const int off = roff + lx;
#if HAS_F_DIR
            sh_f[ly][lx] = free_mask[off]
                ? (P_in[off] * (inv_sqrt_wx[x_min + lx] * inv_y))
                : (REAL)0.0;
#else
            sh_f[ly][lx] = P_in[off] * (inv_sqrt_wx[x_min + lx] * inv_y);
#endif
        }
    }
    for (int oy = ty; oy < BY; oy += TILE_NY) {
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            sh_r[oy][ox] = (REAL)0.0;
        }
    }
    __syncthreads();

    // Pass 1: Fluid stiffness K_p * p
    for (int cy_base = 0; cy_base < n_cy; cy_base += TILE_NY) {
        const int cy = cy_base + ty;
        const int in_cell = (cy < n_cy && tx < n_cx);
        int ey = 0, ybase = 0, xbase = 0;
        REAL loc_r[P1][P1];
        if (in_cell) {
            ey = ey_b0 + cy;
            const int ex = ex_b0 + tx;
            ybase = cell_node_base[ey];
            xbase = ex * DEG;
            const REAL hy = cell_hy[ey];
            const REAL inv_rho = cell_inv_rho[ey];
            cell_fluid_ref_set(
                sh_f, ybase - y_min, xbase - x_min,
                (hy / hx) * inv_rho, (hx / hy) * inv_rho,
                loc_r
            );
        }
        scatter_fluid_2color(
            loc_r, in_cell, in_cell, ey, ybase, xbase,
            tx, n_cx, i0, j0, sh_r
        );
    }

    // Pass 2: Fluid damping D_p * w (sponges + vertical radiation), skipped on interior blocks
    if (blk_has_damp) {
        for (int ly = ty; ly < load_ny; ly += TILE_NY) {
            const int gy = y_min + ly;
            const REAL inv_y = inv_sqrt_wy_p[gy];
            const int roff = gy * Nx + x_min;
            for (int lx = tx; lx < load_nx; lx += TILE_NX) {
                const int off = roff + lx;
#if HAS_F_DIR
                sh_f[ly][lx] = free_mask[off]
                    ? (W_in[off] * (inv_sqrt_wx[x_min + lx] * inv_y))
                    : (REAL)0.0;
#else
                sh_f[ly][lx] = W_in[off] * (inv_sqrt_wx[x_min + lx] * inv_y);
#endif
            }
        }
        __syncthreads();

        for (int cy_base = 0; cy_base < n_cy; cy_base += TILE_NY) {
            const int cy = cy_base + ty;
            const int in_cell = (cy < n_cy && tx < n_cx);
            int active = 0;
            int ey = 0, ybase = 0, xbase = 0;
            REAL loc_r[P1][P1];
            if (in_cell) {
                ey = ey_b0 + cy;
                const int ex = ex_b0 + tx;
                ybase = cell_node_base[ey];
                xbase = ex * DEG;
                const int h_gx = (int)col_has_gx[ex];
                const int h_gy = (int)cell_has_gy[ey];
#if HAS_F_RAD
                const int h_rl = (ex == 0 && rad_left[ey] != (REAL)0.0);
                const int h_rr = (ex == nx - 1 && rad_right[ey] != (REAL)0.0);
#else
                const int h_rl = 0;
                const int h_rr = 0;
#endif
                if (h_gx || h_gy || h_rl || h_rr) {
                    active = 1;
                    const int ly0 = ybase - y_min;
                    const int lx0 = xbase - x_min;
                    const REAL hy = cell_hy[ey];
                    const REAL inv_rho = cell_inv_rho[ey];
                    const REAL beta_hy_hx_ir = beta_sp * (hy / hx) * inv_rho;
                    const REAL beta_hx_hy_ir = beta_sp * (hx / hy) * inv_rho;
                    const REAL alpha_mass = alpha_sp * cell_inv_K[ey] * hx * hy;
                    #pragma unroll
                    for (int ay = 0; ay < P1; ++ay) {
                        #pragma unroll
                        for (int ax = 0; ax < P1; ++ax) loc_r[ay][ax] = (REAL)0.0;
                    }
                    if (h_gx) {
                        cell_fluid_xsp_add(
                            sh_f, ly0, lx0, sx_m, sx_k, ex * P1 * P1,
                            alpha_mass, beta_hy_hx_ir, beta_hx_hy_ir, loc_r
                        );
                    }
                    if (h_gy) {
                        cell_fluid_ysp_add(
                            sh_f, ly0, lx0, sy_m, sy_k, ey * P1 * P1,
                            alpha_mass, beta_hy_hx_ir, beta_hx_hy_ir, loc_r
                        );
                    }
#if HAS_F_RAD
                    if (h_rl) {
                        const REAL fac = rad_left[ey] * hy;
                        REAL col[P1], out[P1];
                        #pragma unroll
                        for (int by = 0; by < P1; ++by) col[by] = sh_f[ly0 + by][lx0];
                        apply_M1_arr(col, out);
                        #pragma unroll
                        for (int ay = 0; ay < P1; ++ay) loc_r[ay][0] += fac * out[ay];
                    }
                    if (h_rr) {
                        const REAL fac = rad_right[ey] * hy;
                        REAL col[P1], out[P1];
                        #pragma unroll
                        for (int by = 0; by < P1; ++by) col[by] = sh_f[ly0 + by][lx0 + DEG];
                        apply_M1_arr(col, out);
                        #pragma unroll
                        for (int ay = 0; ay < P1; ++ay) loc_r[ay][DEG] += fac * out[ay];
                    }
#endif
                }
            }
            scatter_fluid_2color(
                loc_r, in_cell, active, ey, ybase, xbase,
                tx, n_cx, i0, j0, sh_r
            );
        }
    }

    // Stride-1 coalesced node epilogue: horizontal radiation, coupling, compact forcing, RK4.
    const REAL s0_val = (load_row_lo <= load_row_hi)
        ? ((src_table != 0)
            ? src_table[(((size_t)(d_step[0] + step_offset)) * 4 + (size_t)stage_idx) * (size_t)src_stride_terms + 0]
            : s_p0_direct)
        : (REAL)0.0;
    const REAL s2_val = (load_row_lo <= load_row_hi)
        ? ((src_table != 0 && src_stride_terms > 2)
            ? src_table[(((size_t)(d_step[0] + step_offset)) * 4 + (size_t)stage_idx) * (size_t)src_stride_terms + 2]
            : s_dp_direct)
        : (REAL)0.0;
    const int track_I = (I_base != 0);

    for (int oy = ty; oy < BY; oy += TILE_NY) {
        const int gj = j0 + oy;
        if (gj >= Ny_f) continue;
        const REAL inv_wy = inv_sqrt_wy_p[gj];
#if HAS_F_RAD
        const REAL rad_h = has_any_damping ? rad_horiz[gj] : (REAL)0.0;
#else
        const REAL rad_h = (REAL)0.0;
#endif
#if HAS_IFACE
        const int slot = (au2_iface != 0) ? iface_slot[gj] : -1;
#endif
        const int row_has_load = (gj >= load_row_lo && gj <= load_row_hi);
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            const int gi = i0 + ox;
            if (gi >= Nx) continue;

            const int goff = gj * Nx + gi;
#if HAS_F_DIR
            if (!free_mask[goff]) {
                if (stage_idx == 0) {
                    acc_p[goff] = (REAL)0.0;
                    acc_w[goff] = (REAL)0.0;
                    if (track_I) acc_I[goff] = (REAL)0.0;
                    P_out[goff] = (REAL)0.0;
                    W_out[goff] = (REAL)0.0;
                } else if (stage_idx < 3) {
                    P_out[goff] = (REAL)0.0;
                    W_out[goff] = (REAL)0.0;
                } else {
                    P_out[goff] = (REAL)0.0;
                    W_out[goff] = (REAL)0.0;
                    if (track_I) I_out[goff] = (REAL)0.0;
                }
                continue;
            }
#endif

            REAL rp = sh_r[oy][ox];

#if HAS_F_RAD
            if (rad_h != (REAL)0.0) {
                const REAL rw = contract_1d_x_row(
                    W_in + gj * Nx, inv_sqrt_wx, inv_wy, gi, Nx, nx, hx
                );
                rp += rad_h * rw;
            }
#endif

#if HAS_IFACE
            if (slot >= 0) {
                const int ex_lo = (gi % DEG == 0) ? ((gi > 0) ? (gi / DEG - 1) : 0) : (gi / DEG);
                const int ex_hi = (gi % DEG == 0) ? ((gi / DEG < nx) ? (gi / DEG) : (nx - 1)) : (gi / DEG);
                const REAL* arow = au2_iface + slot * Nx;
                REAL ct_au = (REAL)0.0;
                for (int ex = ex_lo; ex <= ex_hi; ++ex) {
                    const int base = ex * DEG;
                    const int ax = gi - base;
                    REAL s = (REAL)0.0;
                    #pragma unroll
                    for (int bx = 0; bx < P1; ++bx) s += c_M1[ax][bx] * arow[base + bx];
                    ct_au += hx * s;
                }
                rp -= iface_sign[gj] * ct_au;
            }
#endif

            const REAL inv_s = inv_sqrt_wx[gi] * inv_wy;
            REAL ap = -rp * inv_s;

            if (row_has_load) {
                const int loff = (gj - load_row_lo) * Nx + gi;
                if (load_p0 != 0 && s0_val != (REAL)0.0) ap += s0_val * load_p0[loff];
                if (load_dp != 0 && s2_val != (REAL)0.0) ap += s2_val * load_dp[loff];
            }

            const REAL ws = W_in[goff];
            if (stage_idx == 0) {
                const REAL ps = P_in[goff];
                acc_p[goff] = ws;
                acc_w[goff] = ap;
                if (track_I) acc_I[goff] = ps;
                const REAL h = (REAL)0.5 * dt;
                P_out[goff] = ps + h * ws;
                W_out[goff] = ws + h * ap;
            } else if (stage_idx == 1) {
                acc_p[goff] += (REAL)2.0 * ws;
                acc_w[goff] += (REAL)2.0 * ap;
                if (track_I) acc_I[goff] += (REAL)2.0 * P_in[goff];
                const REAL h = (REAL)0.5 * dt;
                P_out[goff] = P_base[goff] + h * ws;
                W_out[goff] = W_base[goff] + h * ap;
            } else if (stage_idx == 2) {
                acc_p[goff] += (REAL)2.0 * ws;
                acc_w[goff] += (REAL)2.0 * ap;
                if (track_I) acc_I[goff] += (REAL)2.0 * P_in[goff];
                P_out[goff] = P_base[goff] + dt * ws;
                W_out[goff] = W_base[goff] + dt * ap;
            } else {
                const REAL c6 = dt / (REAL)6.0;
                P_out[goff] = P_base[goff] + c6 * (acc_p[goff] + ws);
                W_out[goff] = W_base[goff] + c6 * (acc_w[goff] + ap);
                if (track_I) I_out[goff] = I_base[goff] + c6 * (acc_I[goff] + P_in[goff]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Standalone Matrix-Free Operator Kernels (for Lanczos spectral-radius bound)
// ---------------------------------------------------------------------------
// mode == 0: scaled stiffness M^{-1/2} K M^{-1/2} x
// mode == 1: scaled damping   M^{-1/2} D M^{-1/2} x
__global__ void solid_scaled_matvec(
    const REAL* __restrict__ X1, const REAL* __restrict__ X2,
    REAL* __restrict__ Y1,       REAL* __restrict__ Y2,
    int mode,
    int Nx, int Ny_s, int nx,
#if BATCHED
    const REAL* __restrict__ hx_arr,
    const REAL* __restrict__ alpha_sp_arr,
    const REAL* __restrict__ beta_sp_arr,
#else
    REAL hx,
    REAL alpha_sp, REAL beta_sp,
#endif
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const int*  __restrict__ cell_lo,
    const int*  __restrict__ cell_hi,
    const int*  __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_rho,
    const REAL* __restrict__ cell_D,
    const REAL* __restrict__ cell_Dv,
    const signed char* __restrict__ cell_has_visco,
    const signed char* __restrict__ cell_has_gy,
    const REAL* __restrict__ sy_m,
    const REAL* __restrict__ sy_k,
    const REAL* __restrict__ sy_g,
    const signed char* __restrict__ col_has_gx,
    const REAL* __restrict__ sx_m,
    const REAL* __restrict__ sx_k,
    const REAL* __restrict__ sx_g
#if BATCHED
    , int ny_s_cells
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _ns = (size_t)Ny_s * (size_t)Nx;
    X1 += _b * _ns; X2 += _b * _ns;
    Y1 += _b * _ns; Y2 += _b * _ns;
    const REAL hx = hx_arr[_b];
    const REAL alpha_sp = alpha_sp_arr[_b];
    const REAL beta_sp = beta_sp_arr[_b];
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy_s += _b * (size_t)Ny_s;
    const size_t _ncs = (size_t)ny_s_cells;
    cell_hy += _b * _ncs;
    cell_rho += _b * _ncs;
    cell_D += _b * _ncs * 6;
    cell_Dv += _b * _ncs * 6;
    cell_has_visco += _b * _ncs;
    cell_has_gy += _b * _ncs;
    sy_m += _b * _ncs * (P1 * P1);
    sy_k += _b * _ncs * (P1 * P1);
    sy_g += _b * _ncs * (P1 * P1);
    col_has_gx += _b * (size_t)nx;
    sx_m += _b * (size_t)nx * (P1 * P1);
    sx_k += _b * (size_t)nx * (P1 * P1);
    sx_g += _b * (size_t)nx * (P1 * P1);
#endif
    __shared__ REAL sh_f1[SY][SX];
    __shared__ REAL sh_f2[SY][SX];
    __shared__ REAL sh_r1[BY][BX];
    __shared__ REAL sh_r2[BY][BX];

    const int tid = threadIdx.x;
    const int tx = tid & TILE_TX_MASK;
    const int ty = tid >> TILE_TY_SHIFT;
    const int i0 = blockIdx.x * BX;
    const int j0 = blockIdx.y * BY;
    const int i_end = (i0 + BX < Nx) ? (i0 + BX - 1) : (Nx - 1);
    const int j_end = (j0 + BY < Ny_s) ? (j0 + BY - 1) : (Ny_s - 1);

    const int ex_b0 = (i0 % DEG == 0) ? ((i0 > 0) ? (i0 / DEG - 1) : 0) : (i0 / DEG);
    const int ex_b1 = (i_end % DEG == 0) ? ((i_end / DEG < nx) ? (i_end / DEG) : (nx - 1)) : (i_end / DEG);
    const int ey_b0 = cell_lo[j0];
    const int ey_b1 = cell_hi[j_end];
    const int n_cx = ex_b1 - ex_b0 + 1;
    const int n_cy = ey_b1 - ey_b0 + 1;

    const int x_min = ex_b0 * DEG;
    const int x_max = ex_b1 * DEG + DEG;
    const int y_min = cell_node_base[ey_b0];
    const int y_max = cell_node_base[ey_b1] + DEG;
    const int load_nx = x_max - x_min + 1;
    const int load_ny = y_max - y_min + 1;

    for (int ly = ty; ly < load_ny; ly += TILE_NY) {
        const int gy = y_min + ly;
        const REAL inv_y = inv_sqrt_wy_s[gy];
        const int roff = gy * Nx + x_min;
        for (int lx = tx; lx < load_nx; lx += TILE_NX) {
            const REAL inv_s = inv_sqrt_wx[x_min + lx] * inv_y;
            sh_f1[ly][lx] = X1[roff + lx] * inv_s;
            sh_f2[ly][lx] = X2[roff + lx] * inv_s;
        }
    }
    for (int oy = ty; oy < BY; oy += TILE_NY) {
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            sh_r1[oy][ox] = (REAL)0.0;
            sh_r2[oy][ox] = (REAL)0.0;
        }
    }
    __syncthreads();

    for (int cy_base = 0; cy_base < n_cy; cy_base += TILE_NY) {
        const int cy = cy_base + ty;
        const int in_cell = (cy < n_cy && tx < n_cx);
        int active = 0;
        int ey = 0, ybase = 0, xbase = 0;
        REAL loc_r1[P1][P1], loc_r2[P1][P1];
        if (in_cell) {
            ey = ey_b0 + cy;
            const int ex = ex_b0 + tx;
            ybase = cell_node_base[ey];
            xbase = ex * DEG;
            const int ly0 = ybase - y_min;
            const int lx0 = xbase - x_min;
            const REAL hy = cell_hy[ey];
            const int doff = ey * 6;
            if (mode == 0) {
                active = 1;
                #pragma unroll
                for (int ay = 0; ay < P1; ++ay) {
                    #pragma unroll
                    for (int ax = 0; ax < P1; ++ax) {
                        loc_r1[ay][ax] = (REAL)0.0;
                        loc_r2[ay][ax] = (REAL)0.0;
                    }
                }
                cell_solid_ref_add(
                    sh_f1, sh_f2, ly0, lx0, hx, hy,
                    cell_D[doff + 0], cell_D[doff + 1], cell_D[doff + 2],
                    cell_D[doff + 3], cell_D[doff + 4], cell_D[doff + 5],
                    loc_r1, loc_r2
                );
            } else {
#if HAS_S_VISCO
                const int h_visco = (int)cell_has_visco[ey];
#else
                const int h_visco = 0;
#endif
#if HAS_S_GX
                const int h_gx = (int)col_has_gx[ex];
#else
                const int h_gx = 0;
#endif
#if HAS_S_GY
                const int h_gy = (int)cell_has_gy[ey];
#else
                const int h_gy = 0;
#endif
                if (h_visco || h_gx || h_gy) {
                    active = 1;
                    #pragma unroll
                    for (int ay = 0; ay < P1; ++ay) {
                        #pragma unroll
                        for (int ax = 0; ax < P1; ++ax) {
                            loc_r1[ay][ax] = (REAL)0.0;
                            loc_r2[ay][ax] = (REAL)0.0;
                        }
                    }
#if HAS_S_VISCO
                    if (h_visco) {
                        cell_solid_ref_add(
                            sh_f1, sh_f2, ly0, lx0, hx, hy,
                            cell_Dv[doff + 0], cell_Dv[doff + 1], cell_Dv[doff + 2],
                            cell_Dv[doff + 3], cell_Dv[doff + 4], cell_Dv[doff + 5],
                            loc_r1, loc_r2
                        );
                    }
#endif
#if HAS_S_GX
                    if (h_gx) {
                        cell_solid_xsp_add(
                            sh_f1, sh_f2, ly0, lx0, sx_m, sx_k, sx_g, ex * P1 * P1,
                            hx, hy, alpha_sp * cell_rho[ey] * hx * hy, beta_sp,
                            cell_D[doff + 0], cell_D[doff + 1], cell_D[doff + 2],
                            cell_D[doff + 3], cell_D[doff + 4], cell_D[doff + 5],
                            loc_r1, loc_r2
                        );
                    }
#endif
#if HAS_S_GY
                    if (h_gy) {
                        cell_solid_ysp_add(
                            sh_f1, sh_f2, ly0, lx0, sy_m, sy_k, sy_g, ey * P1 * P1,
                            hx, hy, alpha_sp * cell_rho[ey] * hx * hy, beta_sp,
                            cell_D[doff + 0], cell_D[doff + 1], cell_D[doff + 2],
                            cell_D[doff + 3], cell_D[doff + 4], cell_D[doff + 5],
                            loc_r1, loc_r2
                        );
                    }
#endif
                }
            }
        }
        scatter_solid_2color(
            loc_r1, loc_r2, in_cell, active, ey, ybase, xbase,
            tx, n_cx, i0, j0, sh_r1, sh_r2
        );
    }

    for (int oy = ty; oy < BY; oy += TILE_NY) {
        const int gj = j0 + oy;
        if (gj >= Ny_s) continue;
        const REAL inv_wy = inv_sqrt_wy_s[gj];
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            const int gi = i0 + ox;
            if (gi >= Nx) continue;
            const int goff = gj * Nx + gi;
            const REAL inv_s = inv_sqrt_wx[gi] * inv_wy;
            Y1[goff] = sh_r1[oy][ox] * inv_s;
            Y2[goff] = sh_r2[oy][ox] * inv_s;
        }
    }
}

__global__ void fluid_scaled_matvec(
    const REAL* __restrict__ X,
    REAL* __restrict__ Y,
    int mode, // 0=Kp, 1=Dp, 2=Mp (consistent mass)
    int Nx, int Ny_f, int nx,
#if BATCHED
    const REAL* __restrict__ hx_arr,
    const REAL* __restrict__ alpha_sp_arr,
    const REAL* __restrict__ beta_sp_arr,
#else
    REAL hx,
    REAL alpha_sp, REAL beta_sp,
#endif
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const int*  __restrict__ cell_lo,
    const int*  __restrict__ cell_hi,
    const int*  __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_inv_K,
    const REAL* __restrict__ cell_inv_rho,
    const signed char* __restrict__ cell_has_gy,
    const REAL* __restrict__ sy_m,
    const REAL* __restrict__ sy_k,
    const signed char* __restrict__ col_has_gx,
    const REAL* __restrict__ sx_m,
    const REAL* __restrict__ sx_k,
    const REAL* __restrict__ rad_horiz,
    const REAL* __restrict__ rad_left,
    const REAL* __restrict__ rad_right
#if BATCHED
    , int ny_f_cells
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nf = (size_t)Ny_f * (size_t)Nx;
    X += _b * _nf;
    Y += _b * _nf;
#if HAS_F_DIR
    free_mask += _b * _nf;
#endif
    const REAL hx = hx_arr[_b];
    const REAL alpha_sp = alpha_sp_arr[_b];
    const REAL beta_sp = beta_sp_arr[_b];
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy_p += _b * (size_t)Ny_f;
    const size_t _ncf = (size_t)ny_f_cells;
    cell_hy += _b * _ncf;
    cell_inv_K += _b * _ncf;
    cell_inv_rho += _b * _ncf;
    cell_has_gy += _b * _ncf;
    sy_m += _b * _ncf * (P1 * P1);
    sy_k += _b * _ncf * (P1 * P1);
    col_has_gx += _b * (size_t)nx;
    sx_m += _b * (size_t)nx * (P1 * P1);
    sx_k += _b * (size_t)nx * (P1 * P1);
    rad_horiz += _b * (size_t)Ny_f;
    rad_left += _b * _ncf;
    rad_right += _b * _ncf;
#endif
    __shared__ REAL sh_f[SY][SX];
    __shared__ REAL sh_r[BY][BX];

    const int tid = threadIdx.x;
    const int tx = tid & TILE_TX_MASK;
    const int ty = tid >> TILE_TY_SHIFT;
    const int i0 = blockIdx.x * BX;
    const int j0 = blockIdx.y * BY;
    const int i_end = (i0 + BX < Nx) ? (i0 + BX - 1) : (Nx - 1);
    const int j_end = (j0 + BY < Ny_f) ? (j0 + BY - 1) : (Ny_f - 1);

    const int ex_b0 = (i0 % DEG == 0) ? ((i0 > 0) ? (i0 / DEG - 1) : 0) : (i0 / DEG);
    const int ex_b1 = (i_end % DEG == 0) ? ((i_end / DEG < nx) ? (i_end / DEG) : (nx - 1)) : (i_end / DEG);
    const int ey_b0 = cell_lo[j0];
    const int ey_b1 = cell_hi[j_end];
    const int n_cx = ex_b1 - ex_b0 + 1;
    const int n_cy = ey_b1 - ey_b0 + 1;

    const int x_min = ex_b0 * DEG;
    const int x_max = ex_b1 * DEG + DEG;
    const int y_min = cell_node_base[ey_b0];
    const int y_max = cell_node_base[ey_b1] + DEG;
    const int load_nx = x_max - x_min + 1;
    const int load_ny = y_max - y_min + 1;

    for (int ly = ty; ly < load_ny; ly += TILE_NY) {
        const int gy = y_min + ly;
        const REAL inv_y = inv_sqrt_wy_p[gy];
        const int roff = gy * Nx + x_min;
        for (int lx = tx; lx < load_nx; lx += TILE_NX) {
            const int off = roff + lx;
#if HAS_F_DIR
            if (mode == 2 || free_mask[off]) {
                sh_f[ly][lx] = X[off] * (inv_sqrt_wx[x_min + lx] * inv_y);
            } else {
                sh_f[ly][lx] = (REAL)0.0;
            }
#else
            sh_f[ly][lx] = X[off] * (inv_sqrt_wx[x_min + lx] * inv_y);
#endif
        }
    }
    for (int oy = ty; oy < BY; oy += TILE_NY) {
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            sh_r[oy][ox] = (REAL)0.0;
        }
    }
    __syncthreads();

    for (int cy_base = 0; cy_base < n_cy; cy_base += TILE_NY) {
        const int cy = cy_base + ty;
        const int in_cell = (cy < n_cy && tx < n_cx);
        int active = 0;
        int ey = 0, ybase = 0, xbase = 0;
        REAL loc_r[P1][P1];
        if (in_cell) {
            ey = ey_b0 + cy;
            const int ex = ex_b0 + tx;
            ybase = cell_node_base[ey];
            xbase = ex * DEG;
            const int ly0 = ybase - y_min;
            const int lx0 = xbase - x_min;
            const REAL hy = cell_hy[ey];
            const REAL inv_rho = cell_inv_rho[ey];
            if (mode == 0) {
                active = 1;
                cell_fluid_ref_set(sh_f, ly0, lx0, (hy / hx) * inv_rho, (hx / hy) * inv_rho, loc_r);
            } else if (mode == 2) {
                active = 1;
                cell_fluid_mass_set(sh_f, ly0, lx0, cell_inv_K[ey] * hx * hy, loc_r);
            } else {
                const int h_gx = (int)col_has_gx[ex];
                const int h_gy = (int)cell_has_gy[ey];
#if HAS_F_RAD
                const int h_rl = (ex == 0 && rad_left[ey] != (REAL)0.0);
                const int h_rr = (ex == nx - 1 && rad_right[ey] != (REAL)0.0);
#else
                const int h_rl = 0;
                const int h_rr = 0;
#endif
                if (h_gx || h_gy || h_rl || h_rr) {
                    active = 1;
                    const REAL beta_hy_hx_ir = beta_sp * (hy / hx) * inv_rho;
                    const REAL beta_hx_hy_ir = beta_sp * (hx / hy) * inv_rho;
                    const REAL alpha_mass = alpha_sp * cell_inv_K[ey] * hx * hy;
                    #pragma unroll
                    for (int ay = 0; ay < P1; ++ay) {
                        #pragma unroll
                        for (int ax = 0; ax < P1; ++ax) loc_r[ay][ax] = (REAL)0.0;
                    }
                    if (h_gx) {
                        cell_fluid_xsp_add(
                            sh_f, ly0, lx0, sx_m, sx_k, ex * P1 * P1,
                            alpha_mass, beta_hy_hx_ir, beta_hx_hy_ir, loc_r
                        );
                    }
                    if (h_gy) {
                        cell_fluid_ysp_add(
                            sh_f, ly0, lx0, sy_m, sy_k, ey * P1 * P1,
                            alpha_mass, beta_hy_hx_ir, beta_hx_hy_ir, loc_r
                        );
                    }
#if HAS_F_RAD
                    if (h_rl) {
                        const REAL fac = rad_left[ey] * hy;
                        REAL col[P1], out[P1];
                        #pragma unroll
                        for (int by = 0; by < P1; ++by) col[by] = sh_f[ly0 + by][lx0];
                        apply_M1_arr(col, out);
                        #pragma unroll
                        for (int ay = 0; ay < P1; ++ay) loc_r[ay][0] += fac * out[ay];
                    }
                    if (h_rr) {
                        const REAL fac = rad_right[ey] * hy;
                        REAL col[P1], out[P1];
                        #pragma unroll
                        for (int by = 0; by < P1; ++by) col[by] = sh_f[ly0 + by][lx0 + DEG];
                        apply_M1_arr(col, out);
                        #pragma unroll
                        for (int ay = 0; ay < P1; ++ay) loc_r[ay][DEG] += fac * out[ay];
                    }
#endif
                }
            }
        }
        scatter_fluid_2color(
            loc_r, in_cell, active, ey, ybase, xbase,
            tx, n_cx, i0, j0, sh_r
        );
    }

    for (int oy = ty; oy < BY; oy += TILE_NY) {
        const int gj = j0 + oy;
        if (gj >= Ny_f) continue;
        const REAL inv_wy = inv_sqrt_wy_p[gj];
#if HAS_F_RAD
        const REAL rad_h = (mode == 1) ? rad_horiz[gj] : (REAL)0.0;
#else
        const REAL rad_h = (REAL)0.0;
#endif
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            const int gi = i0 + ox;
            if (gi >= Nx) continue;
            const int goff = gj * Nx + gi;
#if HAS_F_DIR
            if (mode != 2 && !free_mask[goff]) {
                Y[goff] = (REAL)0.0;
                continue;
            }
#endif
            REAL r = sh_r[oy][ox];
#if HAS_F_RAD
            if (rad_h != (REAL)0.0) {
#if HAS_F_DIR
                r += rad_h * contract_1d_x_row_masked(
                    X + gj * Nx, free_mask + gj * Nx, inv_sqrt_wx, inv_wy, gi, Nx, nx, hx
                );
#else
                r += rad_h * contract_1d_x_row(X + gj * Nx, inv_sqrt_wx, inv_wy, gi, Nx, nx, hx);
#endif
            }
#endif
            const REAL inv_s = inv_sqrt_wx[gi] * inv_wy;
            Y[goff] = r * inv_s;
        }
    }
}

// ---------------------------------------------------------------------------
// GPU Sensor Sampling Kernel (displacement, solid velocity, pressure, AND fluid particle velocity!)
// ---------------------------------------------------------------------------
__global__ void sample_sensors_kernel(
    const REAL* __restrict__ F1,
    const REAL* __restrict__ F2,            // NULL if obs_mode != 0
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy,
    const int*  __restrict__ sens_xbase,    // [n_sensors]
    const int*  __restrict__ sens_ybase,    // [n_sensors]
    const REAL* __restrict__ sens_wx,       // [n_sensors, P1]
    const REAL* __restrict__ sens_wy,       // [n_sensors, P1]
    const REAL* __restrict__ sens_dwx,      // NULL or [n_sensors, P1]
    const REAL* __restrict__ sens_dwy,      // NULL or [n_sensors, P1]
    const REAL* __restrict__ pres_val,      // NULL or [n_sensors]
    const REAL* __restrict__ pres_grad_x,   // NULL or [n_sensors]
    const REAL* __restrict__ pres_grad_y,   // NULL or [n_sensors]
    const REAL* __restrict__ pres_hist,     // NULL or [n_samples]
    REAL* __restrict__ ring,                // [chunk_rows, n_cols]
    const int*  __restrict__ d_row,         // [1]
    const int*  __restrict__ d_sample_idx,  // NULL or [1]
    int row_offset,
    int Nx, int n_sensors, int obs_mode
#if BATCHED
    , int Ny_field, int chunk_rows, int pres_hist_b_stride
#endif
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sensors) return;
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nfield = (size_t)Ny_field * (size_t)Nx;
    F1 += _b * _nfield;
    if (F2 != 0) F2 += _b * _nfield;
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy += _b * (size_t)Ny_field;
    sens_xbase += _b * (size_t)n_sensors;
    sens_ybase += _b * (size_t)n_sensors;
    sens_wx += _b * (size_t)n_sensors * P1;
    sens_wy += _b * (size_t)n_sensors * P1;
    if (sens_dwx != 0) sens_dwx += _b * (size_t)n_sensors * P1;
    if (sens_dwy != 0) sens_dwy += _b * (size_t)n_sensors * P1;
    if (pres_val != 0) pres_val += _b * (size_t)n_sensors;
    if (pres_grad_x != 0) pres_grad_x += _b * (size_t)n_sensors;
    if (pres_grad_y != 0) pres_grad_y += _b * (size_t)n_sensors;
    if (pres_hist != 0) pres_hist += _b * (size_t)pres_hist_b_stride;
    ring += _b * (size_t)chunk_rows * (size_t)((obs_mode == 1) ? n_sensors : (2 * n_sensors));
#endif
    const int xb = sens_xbase[k];
    const int yb = sens_ybase[k];
    const int row = d_row[0] + row_offset;
    const REAL* wx = sens_wx + k * P1;
    const REAL* wy = sens_wy + k * P1;

    if (obs_mode == 0) {
        REAL v1 = (REAL)0.0, v2 = (REAL)0.0;
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            const int gj = yb + by;
            const REAL wy_s = wy[by] * inv_sqrt_wy[gj];
            const int roff = gj * Nx + xb;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                const REAL w = wy_s * wx[bx] * inv_sqrt_wx[xb + bx];
                v1 += w * F1[roff + bx];
                v2 += w * F2[roff + bx];
            }
        }
        ring[row * (2 * n_sensors) + 2 * k + 0] = v1;
        ring[row * (2 * n_sensors) + 2 * k + 1] = v2;
    } else if (obs_mode == 1) {
        REAL vp = (REAL)0.0;
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            const int gj = yb + by;
            const REAL wy_s = wy[by] * inv_sqrt_wy[gj];
            const int roff = gj * Nx + xb;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                vp += (wy_s * wx[bx] * inv_sqrt_wx[xb + bx]) * F1[roff + bx];
            }
        }
        if (pres_val != 0 && pres_hist != 0) {
            vp += pres_hist[d_sample_idx[0] + row_offset] * pres_val[k];
        }
        ring[row * n_sensors + k] = vp;
    } else {
        const REAL* dwx = sens_dwx + k * P1;
        const REAL* dwy = sens_dwy + k * P1;
        REAL vx = (REAL)0.0, vy = (REAL)0.0;
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            const int gj = yb + by;
            const REAL inv_y = inv_sqrt_wy[gj];
            const REAL wyb = wy[by] * inv_y;
            const REAL dwyb = dwy[by] * inv_y;
            const int roff = gj * Nx + xb;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                const REAL val = F1[roff + bx] * inv_sqrt_wx[xb + bx];
                vx += (wyb * dwx[bx]) * val;
                vy += (dwyb * wx[bx]) * val;
            }
        }
        if (pres_grad_x != 0 && pres_hist != 0) {
            const REAL gI = pres_hist[d_sample_idx[0] + row_offset];
            vx += gI * pres_grad_x[k];
            vy += gI * pres_grad_y[k];
        }
        ring[row * (2 * n_sensors) + 2 * k + 0] = vx;
        ring[row * (2 * n_sensors) + 2 * k + 1] = vy;
    }
}

// ---------------------------------------------------------------------------
// Shared-Memory Tile + Warp-Reduced Consistent Fluid Energy Accumulator
// Computes 0.5 * p^T M_p p and 0.5 * I^T K_p I on (32 x 8) cell tiles.
// ---------------------------------------------------------------------------
__global__ void fluid_energy_cells_kernel(
    const REAL* __restrict__ P_in,
    const REAL* __restrict__ I_in,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const REAL* __restrict__ pres_field,
    const REAL* __restrict__ pres_g_hist,
    const REAL* __restrict__ pres_I_hist,
    const int*  __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_inv_K,
    const REAL* __restrict__ cell_inv_rho,
    double* __restrict__ energy_ring,
    const int* __restrict__ d_row,
    const int* __restrict__ d_sample_idx,
    int row_offset,
    int Nx, int nx, int ny_f_cells,
#if BATCHED
    const REAL* __restrict__ hx_arr,
    int Ny_f, int chunk_rows, int pres_hist_b_stride
#else
    REAL hx
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nf = (size_t)Ny_f * (size_t)Nx;
    P_in += _b * _nf;
    I_in += _b * _nf;
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy_p += _b * (size_t)Ny_f;
    if (pres_field != 0) pres_field += _b * _nf;
    if (pres_g_hist != 0) pres_g_hist += _b * (size_t)pres_hist_b_stride;
    if (pres_I_hist != 0) pres_I_hist += _b * (size_t)pres_hist_b_stride;
    const size_t _ncf = (size_t)ny_f_cells;
    cell_hy += _b * _ncf;
    cell_inv_K += _b * _ncf;
    cell_inv_rho += _b * _ncf;
    energy_ring += _b * (size_t)chunk_rows * 2;
    const REAL hx = hx_arr[_b];
#endif
    __shared__ REAL sh_p[SY_E][SX_E];
    __shared__ REAL sh_i[SY_E][SX_E];
    __shared__ double sh_wep[8];
    __shared__ double sh_wek[8];

    const int tid = threadIdx.x;
    const int tx = tid & 31;
    const int ty = tid >> 5;
    const int ex0 = blockIdx.x * 32;
    const int ey0 = blockIdx.y * 8;
    const int ex1 = (ex0 + 31 < nx) ? (ex0 + 31) : (nx - 1);
    const int ey1 = (ey0 + 7 < ny_f_cells) ? (ey0 + 7) : (ny_f_cells - 1);

    const int x_min = ex0 * DEG;
    const int x_max = ex1 * DEG + DEG;
    const int y_min = cell_node_base[ey0];
    const int y_max = cell_node_base[ey1] + DEG;
    const int load_nx = x_max - x_min + 1;
    const int load_ny = y_max - y_min + 1;

    const int sidx = (pres_field != 0 && (pres_g_hist != 0 || pres_I_hist != 0))
        ? (d_sample_idx[0] + row_offset) : 0;
    const REAL g_val = (pres_field != 0 && pres_g_hist != 0) ? pres_g_hist[sidx] : (REAL)0.0;
    const REAL i_val = (pres_field != 0 && pres_I_hist != 0) ? pres_I_hist[sidx] : (REAL)0.0;

    for (int ly = ty; ly < load_ny; ly += 8) {
        const int gy = y_min + ly;
        const REAL inv_y = inv_sqrt_wy_p[gy];
        const int roff = gy * Nx + x_min;
        for (int lx = tx; lx < load_nx; lx += 32) {
            const int off = roff + lx;
            const REAL inv_s = inv_sqrt_wx[x_min + lx] * inv_y;
            REAL pv = P_in[off] * inv_s;
            REAL iv = I_in[off] * inv_s;
            if (pres_field != 0) {
                const REAL pd = pres_field[off];
                pv += g_val * pd;
                iv += i_val * pd;
            }
            sh_p[ly][lx] = pv;
            sh_i[ly][lx] = iv;
        }
    }
    __syncthreads();

    double ep = 0.0;
    double ek = 0.0;
    const int ex = ex0 + tx;
    const int ey = ey0 + ty;
    if (ex < nx && ey < ny_f_cells) {
        const int ly0 = cell_node_base[ey] - y_min;
        const int lx0 = tx * DEG;
        const REAL hy = cell_hy[ey];
        const REAL inv_K = cell_inv_K[ey];
        const REAL inv_rho = cell_inv_rho[ey];

        REAL t[P1][P1];
        // 1) p^T (M_y x M_x) p
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh_p[ly0 + by][lx0 + bx];
            apply_M1_arr(row, t[by]);
        }
        REAL mp_sum = (REAL)0.0;
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            REAL col[P1], out[P1];
            #pragma unroll
            for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
            apply_M1_arr(col, out);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) mp_sum += sh_p[ly0 + ay][lx0 + ax] * out[ay];
        }

        // 2) I^T (M_y x K_x) I
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh_i[ly0 + by][lx0 + bx];
            apply_K1_arr(row, t[by]);
        }
        REAL kp_km = (REAL)0.0;
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            REAL col[P1], out[P1];
            #pragma unroll
            for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
            apply_M1_arr(col, out);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) kp_km += sh_i[ly0 + ay][lx0 + ax] * out[ay];
        }

        // 3) I^T (K_y x M_x) I
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh_i[ly0 + by][lx0 + bx];
            apply_M1_arr(row, t[by]);
        }
        REAL kp_mk = (REAL)0.0;
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            REAL col[P1], out[P1];
            #pragma unroll
            for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
            apply_K1_arr(col, out);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) kp_mk += sh_i[ly0 + ay][lx0 + ax] * out[ay];
        }

        ep = 0.5 * (double)inv_K * (double)hx * (double)hy * (double)mp_sum;
        ek = 0.5 * (double)inv_rho * (
            ((double)hy / (double)hx) * (double)kp_km + ((double)hx / (double)hy) * (double)kp_mk
        );
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ep += __shfl_down_sync(0xffffffffu, ep, off);
        ek += __shfl_down_sync(0xffffffffu, ek, off);
    }
    if (tx == 0) {
        sh_wep[ty] = ep;
        sh_wek[ty] = ek;
    }
    __syncthreads();
    if (tid == 0) {
        double sep = 0.0, sek = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sep += sh_wep[w];
            sek += sh_wek[w];
        }
        const int row = d_row[0] + row_offset;
        atomicAdd(&energy_ring[row * 2 + 0], sep);
        atomicAdd(&energy_ring[row * 2 + 1], sek);
    }
}

__global__ void bump_int_kernel(int* __restrict__ counter, int delta) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        counter[0] += delta;
    }
}

__global__ void bump_counters_kernel(
    int* __restrict__ d_step, int step_delta,
    int* __restrict__ d_row, int row_delta,
    int* __restrict__ d_sample_idx, int sample_delta
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (d_step != 0 && step_delta != 0) d_step[0] += step_delta;
        if (d_row != 0 && row_delta != 0) d_row[0] += row_delta;
        if (d_sample_idx != 0 && sample_delta != 0) d_sample_idx[0] += sample_delta;
    }
}

__global__ void zero_energy_row_kernel(
    double* __restrict__ energy_ring,
    const int* __restrict__ d_row,
    int row_offset,
    int count
#if BATCHED
    , int chunk_rows
#endif
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) {
#if BATCHED
        energy_ring += (size_t)blockIdx.z * (size_t)chunk_rows * 2;
#endif
        const int row = d_row[0] + row_offset + k;
        energy_ring[row * 2 + 0] = 0.0;
        energy_ring[row * 2 + 1] = 0.0;
    }
}

// ---------------------------------------------------------------------------
// Fused Solid Leapfrog / Central-Difference Step Kernel (1 eval/step, 8 arrays)
// ---------------------------------------------------------------------------
__global__ void solid_cd2_step(
    const REAL* __restrict__ U1_in,   const REAL* __restrict__ U2_in,
    const REAL* __restrict__ V1_in,   const REAL* __restrict__ V2_in,
    REAL* __restrict__ U1_out,        REAL* __restrict__ U2_out,
    REAL* __restrict__ V1_out,        REAL* __restrict__ V2_out,
    const REAL* __restrict__ P_in,            // NULL if uncoupled
    REAL* __restrict__ au2_iface,             // NULL if uncoupled, shape [n_ifaces, Nx]
    const REAL* __restrict__ load_u1,         // NULL or compact [load_row_hi - load_row_lo + 1, Nx]
    const REAL* __restrict__ load_u2,
    int load_row_lo,
    int load_row_hi,
    const REAL* __restrict__ src_table,       // [n_steps, n_terms]
    const int*  __restrict__ d_step,          // [1]
    int step_offset,
    int src_stride_terms,
    REAL dt_v,
    REAL dt_u,
    int Nx, int Ny_s, int nx,
#if BATCHED
    const REAL* __restrict__ hx_arr,
    const REAL* __restrict__ alpha_sp_arr,
    const REAL* __restrict__ beta_sp_arr,
#else
    REAL hx,
    REAL alpha_sp, REAL beta_sp,
#endif
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const int*  __restrict__ cell_lo,
    const int*  __restrict__ cell_hi,
    const int*  __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_rho,
    const REAL* __restrict__ cell_D,
    const REAL* __restrict__ cell_Dv,
    const signed char* __restrict__ cell_has_visco,
    const signed char* __restrict__ cell_has_gy,
    const REAL* __restrict__ sy_m,
    const REAL* __restrict__ sy_k,
    const REAL* __restrict__ sy_g,
    const signed char* __restrict__ col_has_gx,
    const REAL* __restrict__ sx_m,
    const REAL* __restrict__ sx_k,
    const REAL* __restrict__ sx_g,
    const int*  __restrict__ iface_fluid_row,
    const int*  __restrict__ iface_slot,
    const REAL* __restrict__ iface_sign,
    int has_any_damping
#if BATCHED
    , int Ny_f, int ny_s_cells, int n_ifaces, long long src_b_stride
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _ns = (size_t)Ny_s * (size_t)Nx;
    U1_in  += _b * _ns; U2_in  += _b * _ns; V1_in  += _b * _ns; V2_in  += _b * _ns;
    U1_out += _b * _ns; U2_out += _b * _ns; V1_out += _b * _ns; V2_out += _b * _ns;
#if HAS_IFACE
    if (P_in != 0) P_in += _b * (size_t)Ny_f * (size_t)Nx;
    if (au2_iface != 0) au2_iface += _b * (size_t)n_ifaces * (size_t)Nx;
    if (inv_sqrt_wy_p != 0) inv_sqrt_wy_p += _b * (size_t)Ny_f;
#endif
    const size_t _lstride = (load_row_lo <= load_row_hi)
        ? ((size_t)(load_row_hi - load_row_lo + 1) * (size_t)Nx) : 0;
    if (load_u1 != 0) load_u1 += _b * _lstride;
    if (load_u2 != 0) load_u2 += _b * _lstride;
    if (src_table != 0) src_table += _b * (size_t)src_b_stride;
    const REAL hx = hx_arr[_b];
    const REAL alpha_sp = alpha_sp_arr[_b];
    const REAL beta_sp = beta_sp_arr[_b];
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy_s += _b * (size_t)Ny_s;
    const size_t _ncs = (size_t)ny_s_cells;
    cell_hy += _b * _ncs;
    cell_rho += _b * _ncs;
    cell_D += _b * _ncs * 6;
    cell_Dv += _b * _ncs * 6;
    cell_has_visco += _b * _ncs;
    cell_has_gy += _b * _ncs;
    sy_m += _b * _ncs * (P1 * P1);
    sy_k += _b * _ncs * (P1 * P1);
    sy_g += _b * _ncs * (P1 * P1);
    col_has_gx += _b * (size_t)nx;
    sx_m += _b * (size_t)nx * (P1 * P1);
    sx_k += _b * (size_t)nx * (P1 * P1);
    sx_g += _b * (size_t)nx * (P1 * P1);
#endif
    __shared__ REAL sh_f1[SY][SX];
    __shared__ REAL sh_f2[SY][SX];
    __shared__ REAL sh_r1[BY][BX];
    __shared__ REAL sh_r2[BY][BX];
#if HAS_S_VISCO || HAS_S_GX || HAS_S_GY
    __shared__ int blk_has_damp;
#endif

    const int tid = threadIdx.x;
    const int tx = tid & TILE_TX_MASK;
    const int ty = tid >> TILE_TY_SHIFT;
    const int i0 = blockIdx.x * BX;
    const int j0 = blockIdx.y * BY;
    const int i_end = (i0 + BX < Nx) ? (i0 + BX - 1) : (Nx - 1);
    const int j_end = (j0 + BY < Ny_s) ? (j0 + BY - 1) : (Ny_s - 1);

    const int ex_b0 = (i0 % DEG == 0) ? ((i0 > 0) ? (i0 / DEG - 1) : 0) : (i0 / DEG);
    const int ex_b1 = (i_end % DEG == 0) ? ((i_end / DEG < nx) ? (i_end / DEG) : (nx - 1)) : (i_end / DEG);
    const int ey_b0 = cell_lo[j0];
    const int ey_b1 = cell_hi[j_end];
    const int n_cx = ex_b1 - ex_b0 + 1;
    const int n_cy = ey_b1 - ey_b0 + 1;

    const int x_min = ex_b0 * DEG;
    const int x_max = ex_b1 * DEG + DEG;
    const int y_min = cell_node_base[ey_b0];
    const int y_max = cell_node_base[ey_b1] + DEG;
    const int load_nx = x_max - x_min + 1;
    const int load_ny = y_max - y_min + 1;

#if HAS_S_VISCO || HAS_S_GX || HAS_S_GY
    if (tid == 0) {
        int hd = 0;
        if (has_any_damping) {
#if HAS_S_VISCO || HAS_S_GY
            for (int ey = ey_b0; ey <= ey_b1; ++ey) {
                if (
#if HAS_S_VISCO
                    cell_has_visco[ey]
#else
                    0
#endif
                    ||
#if HAS_S_GY
                    cell_has_gy[ey]
#else
                    0
#endif
                ) {
                    hd = 1;
                    break;
                }
            }
#endif
#if HAS_S_GX
            if (!hd) {
                for (int ex = ex_b0; ex <= ex_b1; ++ex) {
                    if (col_has_gx[ex]) {
                        hd = 1;
                        break;
                    }
                }
            }
#endif
        }
        blk_has_damp = hd;
    }
#endif
    for (int ly = ty; ly < load_ny; ly += TILE_NY) {
        const int gy = y_min + ly;
        const REAL inv_y = inv_sqrt_wy_s[gy];
        const int roff = gy * Nx + x_min;
        for (int lx = tx; lx < load_nx; lx += TILE_NX) {
            const REAL inv_s = inv_sqrt_wx[x_min + lx] * inv_y;
            sh_f1[ly][lx] = U1_in[roff + lx] * inv_s;
            sh_f2[ly][lx] = U2_in[roff + lx] * inv_s;
        }
    }
    for (int oy = ty; oy < BY; oy += TILE_NY) {
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            sh_r1[oy][ox] = (REAL)0.0;
            sh_r2[oy][ox] = (REAL)0.0;
        }
    }
    __syncthreads();

    // Pass 1: Elastic stiffness K_s * u^n
    for (int cy_base = 0; cy_base < n_cy; cy_base += TILE_NY) {
        const int cy = cy_base + ty;
        const int in_cell = (cy < n_cy && tx < n_cx);
        int ey = 0, ybase = 0, xbase = 0;
        REAL loc_r1[P1][P1], loc_r2[P1][P1];
        if (in_cell) {
            ey = ey_b0 + cy;
            const int ex = ex_b0 + tx;
            ybase = cell_node_base[ey];
            xbase = ex * DEG;
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                #pragma unroll
                for (int ax = 0; ax < P1; ++ax) {
                    loc_r1[ay][ax] = (REAL)0.0;
                    loc_r2[ay][ax] = (REAL)0.0;
                }
            }
            const int doff = ey * 6;
            cell_solid_ref_add(
                sh_f1, sh_f2, ybase - y_min, xbase - x_min,
                hx, cell_hy[ey],
                cell_D[doff + 0], cell_D[doff + 1], cell_D[doff + 2],
                cell_D[doff + 3], cell_D[doff + 4], cell_D[doff + 5],
                loc_r1, loc_r2
            );
        }
        scatter_solid_2color(
            loc_r1, loc_r2, in_cell, in_cell, ey, ybase, xbase,
            tx, n_cx, i0, j0, sh_r1, sh_r2
        );
    }

#if HAS_S_VISCO || HAS_S_GX || HAS_S_GY
    // Pass 2: Damping D_s * v^{n-1/2}
    if (blk_has_damp) {
        for (int ly = ty; ly < load_ny; ly += TILE_NY) {
            const int gy = y_min + ly;
            const REAL inv_y = inv_sqrt_wy_s[gy];
            const int roff = gy * Nx + x_min;
            for (int lx = tx; lx < load_nx; lx += TILE_NX) {
                const REAL inv_s = inv_sqrt_wx[x_min + lx] * inv_y;
                sh_f1[ly][lx] = V1_in[roff + lx] * inv_s;
                sh_f2[ly][lx] = V2_in[roff + lx] * inv_s;
            }
        }
        __syncthreads();

        for (int cy_base = 0; cy_base < n_cy; cy_base += TILE_NY) {
            const int cy = cy_base + ty;
            const int in_cell = (cy < n_cy && tx < n_cx);
            int active = 0;
            int ey = 0, ybase = 0, xbase = 0;
            REAL loc_r1[P1][P1], loc_r2[P1][P1];
            if (in_cell) {
                ey = ey_b0 + cy;
                const int ex = ex_b0 + tx;
                ybase = cell_node_base[ey];
                xbase = ex * DEG;
#if HAS_S_VISCO
                const int h_visco = (int)cell_has_visco[ey];
#else
                const int h_visco = 0;
#endif
#if HAS_S_GX
                const int h_gx = (int)col_has_gx[ex];
#else
                const int h_gx = 0;
#endif
#if HAS_S_GY
                const int h_gy = (int)cell_has_gy[ey];
#else
                const int h_gy = 0;
#endif
                if (h_visco || h_gx || h_gy) {
                    active = 1;
                    const int ly0 = ybase - y_min;
                    const int lx0 = xbase - x_min;
                    const REAL hy = cell_hy[ey];
                    const int doff = ey * 6;
                    #pragma unroll
                    for (int ay = 0; ay < P1; ++ay) {
                        #pragma unroll
                        for (int ax = 0; ax < P1; ++ax) {
                            loc_r1[ay][ax] = (REAL)0.0;
                            loc_r2[ay][ax] = (REAL)0.0;
                        }
                    }
#if HAS_S_VISCO
                    if (h_visco) {
                        cell_solid_ref_add(
                            sh_f1, sh_f2, ly0, lx0, hx, hy,
                            cell_Dv[doff + 0], cell_Dv[doff + 1], cell_Dv[doff + 2],
                            cell_Dv[doff + 3], cell_Dv[doff + 4], cell_Dv[doff + 5],
                            loc_r1, loc_r2
                        );
                    }
#endif
#if HAS_S_GX
                    if (h_gx) {
                        cell_solid_xsp_add(
                            sh_f1, sh_f2, ly0, lx0, sx_m, sx_k, sx_g, ex * P1 * P1,
                            hx, hy, alpha_sp * cell_rho[ey] * hx * hy, beta_sp,
                            cell_D[doff + 0], cell_D[doff + 1], cell_D[doff + 2],
                            cell_D[doff + 3], cell_D[doff + 4], cell_D[doff + 5],
                            loc_r1, loc_r2
                        );
                    }
#endif
#if HAS_S_GY
                    if (h_gy) {
                        cell_solid_ysp_add(
                            sh_f1, sh_f2, ly0, lx0, sy_m, sy_k, sy_g, ey * P1 * P1,
                            hx, hy, alpha_sp * cell_rho[ey] * hx * hy, beta_sp,
                            cell_D[doff + 0], cell_D[doff + 1], cell_D[doff + 2],
                            cell_D[doff + 3], cell_D[doff + 4], cell_D[doff + 5],
                            loc_r1, loc_r2
                        );
                    }
#endif
                }
            }
            scatter_solid_2color(
                loc_r1, loc_r2, in_cell, active, ey, ybase, xbase,
                tx, n_cx, i0, j0, sh_r1, sh_r2
            );
        }
    }
#endif

    // Stride-1 coalesced leapfrog update: v^{n+1/2} = v^{n-1/2} + dt_v * a^n, u^{n+1} = u^n + dt_u * v^{n+1/2}
    const REAL sf_val = (load_row_lo <= load_row_hi && src_table != 0)
        ? src_table[(size_t)(d_step[0] + step_offset) * (size_t)src_stride_terms + 0]
        : (REAL)0.0;

    for (int oy = ty; oy < BY; oy += TILE_NY) {
        const int gj = j0 + oy;
        if (gj >= Ny_s) continue;
#if HAS_IFACE
        const int frow = (P_in != 0) ? iface_fluid_row[gj] : -1;
#endif
        const REAL inv_wy = inv_sqrt_wy_s[gj];
        const int row_has_load = (sf_val != (REAL)0.0 && gj >= load_row_lo && gj <= load_row_hi);
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            const int gi = i0 + ox;
            if (gi >= Nx) continue;

            REAL r1 = sh_r1[oy][ox];
            REAL r2 = sh_r2[oy][ox];

#if HAS_IFACE
            if (frow >= 0) {
                const REAL cp = contract_1d_x_row(
                    P_in + frow * Nx, inv_sqrt_wx, inv_sqrt_wy_p[frow], gi, Nx, nx, hx
                );
                r2 += iface_sign[gj] * cp;
            }
#endif

            const int goff = gj * Nx + gi;
            const REAL inv_s = inv_sqrt_wx[gi] * inv_wy;
            REAL a1 = -r1 * inv_s;
            REAL a2 = -r2 * inv_s;

            if (row_has_load) {
                const int loff = (gj - load_row_lo) * Nx + gi;
                if (load_u1 != 0) a1 += sf_val * load_u1[loff];
                if (load_u2 != 0) a2 += sf_val * load_u2[loff];
            }

#if HAS_IFACE
            if (au2_iface != 0 && frow >= 0) {
                const int slot = iface_slot[gj];
                au2_iface[slot * Nx + gi] = a2 * inv_s;
            }
#endif

            const REAL vn1 = V1_in[goff] + dt_v * a1;
            const REAL vn2 = V2_in[goff] + dt_v * a2;
            V1_out[goff] = vn1;
            V2_out[goff] = vn2;
            U1_out[goff] = U1_in[goff] + dt_u * vn1;
            U2_out[goff] = U2_in[goff] + dt_u * vn2;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Acoustic Fluid Leapfrog / Central-Difference Step Kernel (4 arrays!)
// ---------------------------------------------------------------------------
#if IS_FP32
__launch_bounds__(BLOCK_THREADS, FLUID_FP32_MIN_BLOCKS)
#endif
__global__ void fluid_cd2_step(
    const REAL* __restrict__ P_in,   const REAL* __restrict__ W_in,
    REAL* __restrict__ P_out,        REAL* __restrict__ W_out,
    REAL* __restrict__ I_inout,              // NULL if not needed; in-place trapezoidal update
    const REAL* __restrict__ au2_iface,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    int load_row_lo,
    int load_row_hi,
    const REAL* __restrict__ src_table,      // [n_steps, n_terms]
    const int*  __restrict__ d_step,         // [1]
    int step_offset,
    int src_stride_terms,
    REAL dt_v,
    REAL dt_u,
    int Nx, int Ny_f, int nx,
#if BATCHED
    const REAL* __restrict__ hx_arr,
    const REAL* __restrict__ alpha_sp_arr,
    const REAL* __restrict__ beta_sp_arr,
#else
    REAL hx,
    REAL alpha_sp, REAL beta_sp,
#endif
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const int*  __restrict__ cell_lo,
    const int*  __restrict__ cell_hi,
    const int*  __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_inv_K,
    const REAL* __restrict__ cell_inv_rho,
    const signed char* __restrict__ cell_has_gy,
    const REAL* __restrict__ sy_m,
    const REAL* __restrict__ sy_k,
    const signed char* __restrict__ col_has_gx,
    const REAL* __restrict__ sx_m,
    const REAL* __restrict__ sx_k,
    const REAL* __restrict__ rad_horiz,
    const REAL* __restrict__ rad_left,
    const REAL* __restrict__ rad_right,
    const int*  __restrict__ iface_slot,
    const REAL* __restrict__ iface_sign,
    int has_any_damping
#if BATCHED
    , int ny_f_cells, int n_ifaces, long long src_b_stride
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nf = (size_t)Ny_f * (size_t)Nx;
    P_in  += _b * _nf; W_in  += _b * _nf;
    P_out += _b * _nf; W_out += _b * _nf;
    if (I_inout != 0) I_inout += _b * _nf;
#if HAS_F_DIR
    free_mask += _b * _nf;
#endif
#if HAS_IFACE
    if (au2_iface != 0) au2_iface += _b * (size_t)n_ifaces * (size_t)Nx;
#endif
    const size_t _lstride = (load_row_lo <= load_row_hi)
        ? ((size_t)(load_row_hi - load_row_lo + 1) * (size_t)Nx) : 0;
    if (load_p0 != 0) load_p0 += _b * _lstride;
    if (load_dp != 0) load_dp += _b * _lstride;
    if (src_table != 0) src_table += _b * (size_t)src_b_stride;
    const REAL hx = hx_arr[_b];
    const REAL alpha_sp = alpha_sp_arr[_b];
    const REAL beta_sp = beta_sp_arr[_b];
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy_p += _b * (size_t)Ny_f;
    const size_t _ncf = (size_t)ny_f_cells;
    cell_hy += _b * _ncf;
    cell_inv_K += _b * _ncf;
    cell_inv_rho += _b * _ncf;
    cell_has_gy += _b * _ncf;
    sy_m += _b * _ncf * (P1 * P1);
    sy_k += _b * _ncf * (P1 * P1);
    col_has_gx += _b * (size_t)nx;
    sx_m += _b * (size_t)nx * (P1 * P1);
    sx_k += _b * (size_t)nx * (P1 * P1);
    rad_horiz += _b * (size_t)Ny_f;
    rad_left += _b * _ncf;
    rad_right += _b * _ncf;
#endif
    __shared__ REAL sh_f[SY][SX];
    __shared__ REAL sh_r[BY][BX];
    __shared__ int blk_has_damp;

    const int tid = threadIdx.x;
    const int tx = tid & TILE_TX_MASK;
    const int ty = tid >> TILE_TY_SHIFT;
    const int i0 = blockIdx.x * BX;
    const int j0 = blockIdx.y * BY;
    const int i_end = (i0 + BX < Nx) ? (i0 + BX - 1) : (Nx - 1);
    const int j_end = (j0 + BY < Ny_f) ? (j0 + BY - 1) : (Ny_f - 1);

    const int ex_b0 = (i0 % DEG == 0) ? ((i0 > 0) ? (i0 / DEG - 1) : 0) : (i0 / DEG);
    const int ex_b1 = (i_end % DEG == 0) ? ((i_end / DEG < nx) ? (i_end / DEG) : (nx - 1)) : (i_end / DEG);
    const int ey_b0 = cell_lo[j0];
    const int ey_b1 = cell_hi[j_end];
    const int n_cx = ex_b1 - ex_b0 + 1;
    const int n_cy = ey_b1 - ey_b0 + 1;

    const int x_min = ex_b0 * DEG;
    const int x_max = ex_b1 * DEG + DEG;
    const int y_min = cell_node_base[ey_b0];
    const int y_max = cell_node_base[ey_b1] + DEG;
    const int load_nx = x_max - x_min + 1;
    const int load_ny = y_max - y_min + 1;

    if (tid == 0) {
        int hd = 0;
        if (has_any_damping) {
            for (int ey = ey_b0; ey <= ey_b1; ++ey) {
                if (cell_has_gy[ey]
#if HAS_F_RAD
                    || (ex_b0 == 0 && rad_left[ey] != (REAL)0.0)
                    || (ex_b1 == nx - 1 && rad_right[ey] != (REAL)0.0)
#endif
                ) {
                    hd = 1;
                    break;
                }
            }
            if (!hd) {
                for (int ex = ex_b0; ex <= ex_b1; ++ex) {
                    if (col_has_gx[ex]) {
                        hd = 1;
                        break;
                    }
                }
            }
        }
        blk_has_damp = hd;
    }
    for (int ly = ty; ly < load_ny; ly += TILE_NY) {
        const int gy = y_min + ly;
        const REAL inv_y = inv_sqrt_wy_p[gy];
        const int roff = gy * Nx + x_min;
        for (int lx = tx; lx < load_nx; lx += TILE_NX) {
            const int off = roff + lx;
#if HAS_F_DIR
            sh_f[ly][lx] = free_mask[off]
                ? (P_in[off] * (inv_sqrt_wx[x_min + lx] * inv_y))
                : (REAL)0.0;
#else
            sh_f[ly][lx] = P_in[off] * (inv_sqrt_wx[x_min + lx] * inv_y);
#endif
        }
    }
    for (int oy = ty; oy < BY; oy += TILE_NY) {
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            sh_r[oy][ox] = (REAL)0.0;
        }
    }
    __syncthreads();

    // Pass 1: Fluid stiffness K_p * p^n
    for (int cy_base = 0; cy_base < n_cy; cy_base += TILE_NY) {
        const int cy = cy_base + ty;
        const int in_cell = (cy < n_cy && tx < n_cx);
        int ey = 0, ybase = 0, xbase = 0;
        REAL loc_r[P1][P1];
        if (in_cell) {
            ey = ey_b0 + cy;
            const int ex = ex_b0 + tx;
            ybase = cell_node_base[ey];
            xbase = ex * DEG;
            const REAL hy = cell_hy[ey];
            const REAL inv_rho = cell_inv_rho[ey];
            cell_fluid_ref_set(
                sh_f, ybase - y_min, xbase - x_min,
                (hy / hx) * inv_rho, (hx / hy) * inv_rho,
                loc_r
            );
        }
        scatter_fluid_2color(
            loc_r, in_cell, in_cell, ey, ybase, xbase,
            tx, n_cx, i0, j0, sh_r
        );
    }

    // Pass 2: Fluid damping D_p * w^{n-1/2}
    if (blk_has_damp) {
        for (int ly = ty; ly < load_ny; ly += TILE_NY) {
            const int gy = y_min + ly;
            const REAL inv_y = inv_sqrt_wy_p[gy];
            const int roff = gy * Nx + x_min;
            for (int lx = tx; lx < load_nx; lx += TILE_NX) {
                const int off = roff + lx;
#if HAS_F_DIR
                sh_f[ly][lx] = free_mask[off]
                    ? (W_in[off] * (inv_sqrt_wx[x_min + lx] * inv_y))
                    : (REAL)0.0;
#else
                sh_f[ly][lx] = W_in[off] * (inv_sqrt_wx[x_min + lx] * inv_y);
#endif
            }
        }
        __syncthreads();

        for (int cy_base = 0; cy_base < n_cy; cy_base += TILE_NY) {
            const int cy = cy_base + ty;
            const int in_cell = (cy < n_cy && tx < n_cx);
            int active = 0;
            int ey = 0, ybase = 0, xbase = 0;
            REAL loc_r[P1][P1];
            if (in_cell) {
                ey = ey_b0 + cy;
                const int ex = ex_b0 + tx;
                ybase = cell_node_base[ey];
                xbase = ex * DEG;
                const int h_gx = (int)col_has_gx[ex];
                const int h_gy = (int)cell_has_gy[ey];
#if HAS_F_RAD
                const int h_rl = (ex == 0 && rad_left[ey] != (REAL)0.0);
                const int h_rr = (ex == nx - 1 && rad_right[ey] != (REAL)0.0);
#else
                const int h_rl = 0;
                const int h_rr = 0;
#endif
                if (h_gx || h_gy || h_rl || h_rr) {
                    active = 1;
                    const int ly0 = ybase - y_min;
                    const int lx0 = xbase - x_min;
                    const REAL hy = cell_hy[ey];
                    const REAL inv_rho = cell_inv_rho[ey];
                    const REAL beta_hy_hx_ir = beta_sp * (hy / hx) * inv_rho;
                    const REAL beta_hx_hy_ir = beta_sp * (hx / hy) * inv_rho;
                    const REAL alpha_mass = alpha_sp * cell_inv_K[ey] * hx * hy;
                    #pragma unroll
                    for (int ay = 0; ay < P1; ++ay) {
                        #pragma unroll
                        for (int ax = 0; ax < P1; ++ax) loc_r[ay][ax] = (REAL)0.0;
                    }
                    if (h_gx) {
                        cell_fluid_xsp_add(
                            sh_f, ly0, lx0, sx_m, sx_k, ex * P1 * P1,
                            alpha_mass, beta_hy_hx_ir, beta_hx_hy_ir, loc_r
                        );
                    }
                    if (h_gy) {
                        cell_fluid_ysp_add(
                            sh_f, ly0, lx0, sy_m, sy_k, ey * P1 * P1,
                            alpha_mass, beta_hy_hx_ir, beta_hx_hy_ir, loc_r
                        );
                    }
#if HAS_F_RAD
                    if (h_rl) {
                        const REAL fac = rad_left[ey] * hy;
                        REAL col[P1], out[P1];
                        #pragma unroll
                        for (int by = 0; by < P1; ++by) col[by] = sh_f[ly0 + by][lx0];
                        apply_M1_arr(col, out);
                        #pragma unroll
                        for (int ay = 0; ay < P1; ++ay) loc_r[ay][0] += fac * out[ay];
                    }
                    if (h_rr) {
                        const REAL fac = rad_right[ey] * hy;
                        REAL col[P1], out[P1];
                        #pragma unroll
                        for (int by = 0; by < P1; ++by) col[by] = sh_f[ly0 + by][lx0 + DEG];
                        apply_M1_arr(col, out);
                        #pragma unroll
                        for (int ay = 0; ay < P1; ++ay) loc_r[ay][DEG] += fac * out[ay];
                    }
#endif
                }
            }
            scatter_fluid_2color(
                loc_r, in_cell, active, ey, ybase, xbase,
                tx, n_cx, i0, j0, sh_r
            );
        }
    }

    const REAL s0_val = (load_row_lo <= load_row_hi && src_table != 0)
        ? src_table[(size_t)(d_step[0] + step_offset) * (size_t)src_stride_terms + 0]
        : (REAL)0.0;
    const REAL s2_val = (load_row_lo <= load_row_hi && src_table != 0 && src_stride_terms > 2)
        ? src_table[(size_t)(d_step[0] + step_offset) * (size_t)src_stride_terms + 2]
        : (REAL)0.0;

    for (int oy = ty; oy < BY; oy += TILE_NY) {
        const int gj = j0 + oy;
        if (gj >= Ny_f) continue;
        const REAL inv_wy = inv_sqrt_wy_p[gj];
#if HAS_F_RAD
        const REAL rad_h = has_any_damping ? rad_horiz[gj] : (REAL)0.0;
#else
        const REAL rad_h = (REAL)0.0;
#endif
#if HAS_IFACE
        const int slot = (au2_iface != 0) ? iface_slot[gj] : -1;
#endif
        const int row_has_load = (gj >= load_row_lo && gj <= load_row_hi);
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            const int gi = i0 + ox;
            if (gi >= Nx) continue;

            const int goff = gj * Nx + gi;
#if HAS_F_DIR
            if (!free_mask[goff]) {
                P_out[goff] = (REAL)0.0;
                W_out[goff] = (REAL)0.0;
                if (I_inout != 0) I_inout[goff] = (REAL)0.0;
                continue;
            }
#endif

            REAL rp = sh_r[oy][ox];

#if HAS_F_RAD
            if (rad_h != (REAL)0.0) {
                const REAL rw = contract_1d_x_row(
                    W_in + gj * Nx, inv_sqrt_wx, inv_wy, gi, Nx, nx, hx
                );
                rp += rad_h * rw;
            }
#endif

#if HAS_IFACE
            if (slot >= 0) {
                const int ex_lo = (gi % DEG == 0) ? ((gi > 0) ? (gi / DEG - 1) : 0) : (gi / DEG);
                const int ex_hi = (gi % DEG == 0) ? ((gi / DEG < nx) ? (gi / DEG) : (nx - 1)) : (gi / DEG);
                const REAL* arow = au2_iface + slot * Nx;
                REAL ct_au = (REAL)0.0;
                for (int ex = ex_lo; ex <= ex_hi; ++ex) {
                    const int base = ex * DEG;
                    const int ax = gi - base;
                    REAL s = (REAL)0.0;
                    #pragma unroll
                    for (int bx = 0; bx < P1; ++bx) s += c_M1[ax][bx] * arow[base + bx];
                    ct_au += hx * s;
                }
                rp -= iface_sign[gj] * ct_au;
            }
#endif

            const REAL inv_s = inv_sqrt_wx[gi] * inv_wy;
            REAL ap = -rp * inv_s;

            if (row_has_load) {
                const int loff = (gj - load_row_lo) * Nx + gi;
                if (load_p0 != 0 && s0_val != (REAL)0.0) ap += s0_val * load_p0[loff];
                if (load_dp != 0 && s2_val != (REAL)0.0) ap += s2_val * load_dp[loff];
            }

            const REAL p_old = P_in[goff];
            const REAL wn = W_in[goff] + dt_v * ap;
            const REAL pn = p_old + dt_u * wn;
            W_out[goff] = wn;
            P_out[goff] = pn;
            if (I_inout != 0) {
                I_inout[goff] += (REAL)0.5 * dt_u * (p_old + pn);
            }
        }
    }
}

// 2nd-order integer-time velocity sensor sampler for leapfrog (c_curr * V_curr + c_prev * V_prev)
__global__ void sample_velocity_blend_kernel(
    const REAL* __restrict__ F1_curr,
    const REAL* __restrict__ F2_curr,
    const REAL* __restrict__ F1_prev,
    const REAL* __restrict__ F2_prev,
    REAL c_curr,
    REAL c_prev,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy,
    const int*  __restrict__ sens_xbase,
    const int*  __restrict__ sens_ybase,
    const REAL* __restrict__ sens_wx,
    const REAL* __restrict__ sens_wy,
    REAL* __restrict__ ring,
    const int*  __restrict__ d_row,
    int row_offset,
    int Nx, int n_sensors
#if BATCHED
    , int Ny_field, int chunk_rows
#endif
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sensors) return;
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nfield = (size_t)Ny_field * (size_t)Nx;
    F1_curr += _b * _nfield;
    F2_curr += _b * _nfield;
    if (F1_prev != 0) F1_prev += _b * _nfield;
    if (F2_prev != 0) F2_prev += _b * _nfield;
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy += _b * (size_t)Ny_field;
    sens_xbase += _b * (size_t)n_sensors;
    sens_ybase += _b * (size_t)n_sensors;
    sens_wx += _b * (size_t)n_sensors * P1;
    sens_wy += _b * (size_t)n_sensors * P1;
    ring += _b * (size_t)chunk_rows * (size_t)(2 * n_sensors);
#endif
    const int xb = sens_xbase[k];
    const int yb = sens_ybase[k];
    const int row = d_row[0] + row_offset;
    const REAL* wx = sens_wx + k * P1;
    const REAL* wy = sens_wy + k * P1;

    REAL v1 = (REAL)0.0, v2 = (REAL)0.0;
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        const int gj = yb + by;
        const REAL wy_s = wy[by] * inv_sqrt_wy[gj];
        const int roff = gj * Nx + xb;
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) {
            const REAL w = wy_s * wx[bx] * inv_sqrt_wx[xb + bx];
            const int idx = roff + bx;
            REAL s1 = c_curr * F1_curr[idx];
            REAL s2 = c_curr * F2_curr[idx];
            if (F1_prev != 0 && c_prev != (REAL)0.0) {
                s1 += c_prev * F1_prev[idx];
                s2 += c_prev * F2_prev[idx];
            }
            v1 += w * s1;
            v2 += w * s2;
        }
    }
    ring[row * (2 * n_sensors) + 2 * k + 0] = v1;
    ring[row * (2 * n_sensors) + 2 * k + 1] = v2;
}

}  // extern "C"
"""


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
            "bump_int_kernel",
            "bump_counters_kernel",
            "zero_energy_row_kernel",
        ):
            mod.get_function(name)
    return mod
