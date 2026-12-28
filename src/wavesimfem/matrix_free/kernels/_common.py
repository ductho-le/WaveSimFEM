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

// Exact 1D reference mass matrix on [0, 1] for Q1 (DEG=1) and Q2 (DEG=2):
//   M1[a][b] = int_0^1 L_a(xi) L_b(xi) dxi
#if DEG == 1
__device__ __constant__ REAL c_M1[2][2] = {
    {(REAL)(1.0 / 3.0), (REAL)(1.0 / 6.0)},
    {(REAL)(1.0 / 6.0), (REAL)(1.0 / 3.0)}
};
#else
__device__ __constant__ REAL c_M1[3][3] = {
    {(REAL)(4.0 / 30.0), (REAL)(2.0 / 30.0), (REAL)(-1.0 / 30.0)},
    {(REAL)(2.0 / 30.0), (REAL)(16.0 / 30.0), (REAL)(2.0 / 30.0)},
    {(REAL)(-1.0 / 30.0), (REAL)(2.0 / 30.0), (REAL)(4.0 / 30.0)}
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

// 1D consistent mass contraction on already-physical row values (e.g. au2_iface).
__device__ __forceinline__ REAL contract_1d_x_row_raw(
    const REAL* __restrict__ arow, int i, int nx, REAL hx
) {
    const int ex_lo = (i % DEG == 0) ? ((i > 0) ? (i / DEG - 1) : 0) : (i / DEG);
    const int ex_hi = (i % DEG == 0) ? ((i / DEG < nx) ? (i / DEG) : (nx - 1)) : (i / DEG);
    REAL acc = (REAL)0.0;
    for (int ex = ex_lo; ex <= ex_hi; ++ex) {
        const int base = ex * DEG;
        const int ax = i - base;
        REAL s = (REAL)0.0;
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) s += c_M1[ax][bx] * arow[base + bx];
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

SOLID_TWO_PASS_BODY = r"""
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
    const int sp_active = (alpha_sp != (REAL)0.0 || beta_sp != (REAL)0.0);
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
                    (sp_active && cell_has_gy[ey])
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
            if (!hd && sp_active) {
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
        const size_t roff = (size_t)gy * (size_t)Nx + (size_t)x_min;
        for (int lx = tx; lx < load_nx; lx += TILE_NX) {
            const REAL inv_s = inv_sqrt_wx[x_min + lx] * inv_y;
            sh_f1[ly][lx] = U1_in[roff + (size_t)lx] * inv_s;
            sh_f2[ly][lx] = U2_in[roff + (size_t)lx] * inv_s;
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
            const size_t doff = (size_t)ey * 6;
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
            const size_t roff = (size_t)gy * (size_t)Nx + (size_t)x_min;
            for (int lx = tx; lx < load_nx; lx += TILE_NX) {
                const REAL inv_s = inv_sqrt_wx[x_min + lx] * inv_y;
                sh_f1[ly][lx] = V1_in[roff + (size_t)lx] * inv_s;
                sh_f2[ly][lx] = V2_in[roff + (size_t)lx] * inv_s;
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
                const int h_gx = (sp_active && col_has_gx[ex]);
#else
                const int h_gx = 0;
#endif
#if HAS_S_GY
                const int h_gy = (sp_active && cell_has_gy[ey]);
#else
                const int h_gy = 0;
#endif
                if (h_visco || h_gx || h_gy) {
                    active = 1;
                    const int ly0 = ybase - y_min;
                    const int lx0 = xbase - x_min;
                    const REAL hy = cell_hy[ey];
                    const size_t doff = (size_t)ey * 6;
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
                            sh_f1, sh_f2, ly0, lx0, sx_m, sx_k, sx_g, (size_t)ex * (size_t)(P1 * P1),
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
                            sh_f1, sh_f2, ly0, lx0, sy_m, sy_k, sy_g, (size_t)ey * (size_t)(P1 * P1),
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
"""

FLUID_TWO_PASS_BODY = r"""
    __shared__ REAL sh_f[SY][SX];
    __shared__ REAL sh_r[BY][BX];
    __shared__ int blk_has_damp;

    const int tid = threadIdx.x;
    const int tx = tid & TILE_TX_MASK;
    const int ty = tid >> TILE_TY_SHIFT;
    const int i0 = blockIdx.x * BX;
    const int j0 = j_row_lo + blockIdx.y * BY;
    if (j0 >= j_row_hi) return;
    const int i_end = (i0 + BX < Nx) ? (i0 + BX - 1) : (Nx - 1);
    const int j_end = (j0 + BY < j_row_hi) ? (j0 + BY - 1) : (j_row_hi - 1);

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

    const int sp_active = (alpha_sp != (REAL)0.0 || beta_sp != (REAL)0.0);
    if (tid == 0) {
        int hd = 0;
        if (has_any_damping) {
            for (int ey = ey_b0; ey <= ey_b1; ++ey) {
                if ((sp_active && cell_has_gy[ey])
#if HAS_F_RAD
                    || (ex_b0 == 0 && rad_left[ey] != (REAL)0.0)
                    || (ex_b1 == nx - 1 && rad_right[ey] != (REAL)0.0)
#endif
                ) {
                    hd = 1;
                    break;
                }
            }
            if (!hd && sp_active) {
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
        const size_t roff = (size_t)gy * (size_t)Nx + (size_t)x_min;
        for (int lx = tx; lx < load_nx; lx += TILE_NX) {
            const size_t off = roff + (size_t)lx;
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
            const size_t roff = (size_t)gy * (size_t)Nx + (size_t)x_min;
            for (int lx = tx; lx < load_nx; lx += TILE_NX) {
                const size_t off = roff + (size_t)lx;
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
                const int h_gx = (sp_active && col_has_gx[ex]);
                const int h_gy = (sp_active && cell_has_gy[ey]);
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
                            sh_f, ly0, lx0, sx_m, sx_k, (size_t)ex * (size_t)(P1 * P1),
                            alpha_mass, beta_hy_hx_ir, beta_hx_hy_ir, loc_r
                        );
                    }
                    if (h_gy) {
                        cell_fluid_ysp_add(
                            sh_f, ly0, lx0, sy_m, sy_k, (size_t)ey * (size_t)(P1 * P1),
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
"""
