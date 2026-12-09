"""CUDA device prelude: tile macros, 1D even-odd basis algebra, warp-shuffle scatter, and interface helpers."""

from __future__ import annotations

HEADER_PRELUDE = r"""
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

"""

SCATTER_AND_IFACE_OPS = r"""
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
