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


_SEM_GLL_BODY = r"""
// ---------------------------------------------------------------------------
// 4-Color Node-per-Thread Collocated GLL Spatial Operators (Zero Atomics)
// ---------------------------------------------------------------------------
// mode == 0: stiffness K_s u
// mode == 1: non-diagonal damping D_s v (viscoelastic + beta-sponge)
// mode == 2: fused K_s u + D_s v
__global__ void sem_gll_solid_op(
    const REAL* __restrict__ U1_in,
    const REAL* __restrict__ U2_in,
    const REAL* __restrict__ V1_in,
    const REAL* __restrict__ V2_in,
    REAL* __restrict__ R1_acc,
    REAL* __restrict__ R2_acc,
    int mode,
    int cx,
    int n_x_c,
    int n_y_c,
    const int* __restrict__ ey_list,
    int Nx,
    REAL hx,
    REAL beta_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ s_gy_node,
    const int* __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_D,
    const REAL* __restrict__ cell_Dv,
    const signed char* __restrict__ cell_has_visco
) {
    __shared__ REAL sh_a[KC][P1][P1];
    __shared__ REAL sh_b[KC][P1][P1];
    __shared__ REAL sh_c[KC][P1][P1];

    const int c = threadIdx.x / (P1 * P1);
    const int nloc = threadIdx.x - c * (P1 * P1);
    const int iy = nloc / P1;
    const int ix = nloc - iy * P1;

    const int n_cells_c = n_x_c * n_y_c;
    const int cell_id = blockIdx.x * KC + c;
    const int active = (cell_id < n_cells_c);

    int ey = 0, gi = 0, gj = 0, doff = 0;
    size_t off = 0;
    REAL hy = (REAL)1.0, inv_hx = (REAL)1.0, inv_hy = (REAL)1.0, inv_s = (REAL)0.0;
    if (active) {
        const int iy_idx = cell_id / n_x_c;
        const int ix_idx = cell_id - iy_idx * n_x_c;
        ey = ey_list[iy_idx];
        const int ex = ix_idx * 2 + cx;
        gi = ex * DEG + ix;
        gj = cell_node_base[ey] + iy;
        off = (size_t)gj * (size_t)Nx + (size_t)gi;
        hy = cell_hy[ey];
        inv_hx = (REAL)1.0 / hx;
        inv_hy = (REAL)1.0 / hy;
        inv_s = inv_sqrt_wx[gi] * inv_sqrt_wy_s[gj];
        doff = ey * 6;
    }

    const REAL w_q = GLL_W[ix] * GLL_W[iy];
    REAL w_sxx = (REAL)0.0, w_syy = (REAL)0.0, w_sxy = (REAL)0.0;

    if (mode == 0 || mode == 2) {
        if (active) {
            sh_a[c][iy][ix] = U1_in[off] * inv_s;
            sh_b[c][iy][ix] = U2_in[off] * inv_s;
        }
        __syncthreads();
        if (active) {
            REAL du1_x = (REAL)0.0, du1_y = (REAL)0.0;
            REAL du2_x = (REAL)0.0, du2_y = (REAL)0.0;
            #pragma unroll
            for (int k = 0; k < P1; ++k) {
                const REAL dx = GLL_D[ix][k];
                du1_x += dx * sh_a[c][iy][k];
                du2_x += dx * sh_b[c][iy][k];
                const REAL dy = GLL_D[iy][k];
                du1_y += dy * sh_a[c][k][ix];
                du2_y += dy * sh_b[c][k][ix];
            }
            const REAL exx = du1_x * inv_hx;
            const REAL eyy = du2_y * inv_hy;
            const REAL gxy = du1_y * inv_hy + du2_x * inv_hx;
            const REAL D11 = cell_D[doff + 0];
            const REAL D12 = cell_D[doff + 1];
            const REAL D22 = cell_D[doff + 3];
            const REAL D66 = cell_D[doff + 5];
            REAL sxx = D11 * exx + D12 * eyy;
            REAL syy = D12 * exx + D22 * eyy;
            REAL sxy = D66 * gxy;
#if HAS_S_MONO
            const REAL D16 = cell_D[doff + 2];
            const REAL D26 = cell_D[doff + 4];
            sxx += D16 * gxy;
            syy += D26 * gxy;
            sxy += D16 * exx + D26 * eyy;
#endif
            w_sxx = w_q * sxx;
            w_syy = w_q * syy;
            w_sxy = w_q * sxy;
        }
    }

    if (mode == 1 || mode == 2) {
        if (mode == 2) __syncthreads();
        if (active) {
            sh_a[c][iy][ix] = V1_in[off] * inv_s;
            sh_b[c][iy][ix] = V2_in[off] * inv_s;
        }
        __syncthreads();
        if (active) {
#if HAS_S_VISCO
            const int h_visco = (int)cell_has_visco[ey];
#else
            const int h_visco = 0;
#endif
#if HAS_S_BETA_SP
            const REAL g_sp = gx_node[gi] + s_gy_node[gj];
            const int h_bsp = (beta_sp != (REAL)0.0 && g_sp != (REAL)0.0);
#else
            const REAL g_sp = (REAL)0.0;
            const int h_bsp = 0;
#endif
            if (h_visco || h_bsp) {
                REAL dv1_x = (REAL)0.0, dv1_y = (REAL)0.0;
                REAL dv2_x = (REAL)0.0, dv2_y = (REAL)0.0;
                #pragma unroll
                for (int k = 0; k < P1; ++k) {
                    const REAL dx = GLL_D[ix][k];
                    dv1_x += dx * sh_a[c][iy][k];
                    dv2_x += dx * sh_b[c][iy][k];
                    const REAL dy = GLL_D[iy][k];
                    dv1_y += dy * sh_a[c][k][ix];
                    dv2_y += dy * sh_b[c][k][ix];
                }
                const REAL exx = dv1_x * inv_hx;
                const REAL eyy = dv2_y * inv_hy;
                const REAL gxy = dv1_y * inv_hy + dv2_x * inv_hx;
#if HAS_S_VISCO
                if (h_visco) {
                    const REAL V11 = cell_Dv[doff + 0];
                    const REAL V12 = cell_Dv[doff + 1];
                    const REAL V22 = cell_Dv[doff + 3];
                    const REAL V66 = cell_Dv[doff + 5];
                    REAL sxx = V11 * exx + V12 * eyy;
                    REAL syy = V12 * exx + V22 * eyy;
                    REAL sxy = V66 * gxy;
#if HAS_S_MONO
                    const REAL V16 = cell_Dv[doff + 2];
                    const REAL V26 = cell_Dv[doff + 4];
                    sxx += V16 * gxy;
                    syy += V26 * gxy;
                    sxy += V16 * exx + V26 * eyy;
#endif
                    w_sxx += w_q * sxx;
                    w_syy += w_q * syy;
                    w_sxy += w_q * sxy;
                }
#endif
#if HAS_S_BETA_SP
                if (h_bsp) {
                    const REAL wb = w_q * beta_sp * g_sp;
                    const REAL D11 = cell_D[doff + 0];
                    const REAL D12 = cell_D[doff + 1];
                    const REAL D22 = cell_D[doff + 3];
                    const REAL D66 = cell_D[doff + 5];
                    REAL sxx = D11 * exx + D12 * eyy;
                    REAL syy = D12 * exx + D22 * eyy;
                    REAL sxy = D66 * gxy;
#if HAS_S_MONO
                    const REAL D16 = cell_D[doff + 2];
                    const REAL D26 = cell_D[doff + 4];
                    sxx += D16 * gxy;
                    syy += D26 * gxy;
                    sxy += D16 * exx + D26 * eyy;
#endif
                    w_sxx += wb * sxx;
                    w_syy += wb * syy;
                    w_sxy += wb * sxy;
                }
#endif
            }
        }
    }

    __syncthreads();
    if (active) {
        sh_a[c][iy][ix] = w_sxx;
        sh_b[c][iy][ix] = w_syy;
        sh_c[c][iy][ix] = w_sxy;
    }
    __syncthreads();
    if (active) {
        REAL r1_x = (REAL)0.0, r1_y = (REAL)0.0;
        REAL r2_x = (REAL)0.0, r2_y = (REAL)0.0;
        #pragma unroll
        for (int k = 0; k < P1; ++k) {
            const REAL dtx = GLL_D[k][ix];
            r1_x += dtx * sh_a[c][iy][k];
            r2_x += dtx * sh_c[c][iy][k];
            const REAL dty = GLL_D[k][iy];
            r1_y += dty * sh_c[c][k][ix];
            r2_y += dty * sh_b[c][k][ix];
        }
        R1_acc[off] += hy * r1_x + hx * r1_y;
        R2_acc[off] += hy * r2_x + hx * r2_y;
    }
}

// mode == 0: stiffness K_p p
// mode == 1: non-diagonal damping D_p w (beta-sponge)
// mode == 2: fused K_p p + D_p w
__global__ void sem_gll_fluid_op(
    const REAL* __restrict__ P_in,
    const REAL* __restrict__ W_in,
    REAL* __restrict__ R_acc,
    int mode,
    int cx,
    int n_x_c,
    int n_y_c,
    const int* __restrict__ ey_list,
    int r_lo,
    int r_hi,
    int Nx,
    REAL hx,
    REAL beta_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ f_gy_node,
    const int* __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_inv_rho
) {
    __shared__ REAL sh_a[KC][P1][P1];
    __shared__ REAL sh_b[KC][P1][P1];

    const int c = threadIdx.x / (P1 * P1);
    const int nloc = threadIdx.x - c * (P1 * P1);
    const int iy = nloc / P1;
    const int ix = nloc - iy * P1;

    const int n_cells_c = n_x_c * n_y_c;
    const int cell_id = blockIdx.x * KC + c;
    const int active = (cell_id < n_cells_c);

    int ey = 0, gi = 0, gj = 0;
    size_t off = 0;
    REAL hy_hx_ir = (REAL)0.0, hx_hy_ir = (REAL)0.0, inv_s = (REAL)0.0;
    int is_free = 1;
    if (active) {
        const int iy_idx = cell_id / n_x_c;
        const int ix_idx = cell_id - iy_idx * n_x_c;
        ey = ey_list[iy_idx];
        const int ex = ix_idx * 2 + cx;
        gi = ex * DEG + ix;
        gj = cell_node_base[ey] + iy;
        off = (size_t)gj * (size_t)Nx + (size_t)gi;
        const REAL hy = cell_hy[ey];
        const REAL inv_rho = cell_inv_rho[ey];
        hy_hx_ir = (hy / hx) * inv_rho;
        hx_hy_ir = (hx / hy) * inv_rho;
        inv_s = inv_sqrt_wx[gi] * inv_sqrt_wy_p[gj];
#if HAS_F_DIR
        is_free = (int)free_mask[off];
#endif
    }

    const REAL w_q = GLL_W[ix] * GLL_W[iy];
    REAL fx = (REAL)0.0, fy = (REAL)0.0;

    if (mode == 0 || mode == 2) {
        if (active) {
            sh_a[c][iy][ix] = is_free ? (P_in[off] * inv_s) : (REAL)0.0;
        }
        __syncthreads();
        if (active) {
            REAL dp_x = (REAL)0.0, dp_y = (REAL)0.0;
            #pragma unroll
            for (int k = 0; k < P1; ++k) {
                dp_x += GLL_D[ix][k] * sh_a[c][iy][k];
                dp_y += GLL_D[iy][k] * sh_a[c][k][ix];
            }
            fx = (w_q * hy_hx_ir) * dp_x;
            fy = (w_q * hx_hy_ir) * dp_y;
        }
    }

#if HAS_F_BETA_SP
    if ((mode == 1 || mode == 2) && beta_sp != (REAL)0.0) {
        if (mode == 2) __syncthreads();
        if (active) {
            sh_a[c][iy][ix] = is_free ? (W_in[off] * inv_s) : (REAL)0.0;
        }
        __syncthreads();
        if (active) {
            const REAL g_sp = gx_node[gi] + f_gy_node[gj];
            if (g_sp != (REAL)0.0) {
                REAL dw_x = (REAL)0.0, dw_y = (REAL)0.0;
                #pragma unroll
                for (int k = 0; k < P1; ++k) {
                    dw_x += GLL_D[ix][k] * sh_a[c][iy][k];
                    dw_y += GLL_D[iy][k] * sh_a[c][k][ix];
                }
                const REAL wb = w_q * beta_sp * g_sp;
                fx += (wb * hy_hx_ir) * dw_x;
                fy += (wb * hx_hy_ir) * dw_y;
            }
        }
    }
#endif

    __syncthreads();
    if (active) {
        sh_a[c][iy][ix] = fx;
        sh_b[c][iy][ix] = fy;
    }
    __syncthreads();
    if (active && gj >= r_lo && gj < r_hi) {
        REAL r = (REAL)0.0;
        #pragma unroll
        for (int k = 0; k < P1; ++k) {
            r += GLL_D[k][ix] * sh_a[c][iy][k] + GLL_D[k][iy] * sh_b[c][k][ix];
        }
        R_acc[off] += r;
    }
}

// ---------------------------------------------------------------------------
// Collocated GLL Nodal Updates: RK4, CD2, Wave-RK4, RKL2, and Scaled Matvec
// Every nodal finish kernel consumes and clears R_acc[off] = 0 for the next stage.
// ---------------------------------------------------------------------------
__global__ void sem_gll_rk4_solid_update(
    REAL* __restrict__ U1_base, REAL* __restrict__ U2_base,
    REAL* __restrict__ V1_base, REAL* __restrict__ V2_base,
    const REAL* __restrict__ U1_in, const REAL* __restrict__ U2_in,
    const REAL* __restrict__ V1_in, const REAL* __restrict__ V2_in,
    REAL* __restrict__ U1_out, REAL* __restrict__ U2_out,
    REAL* __restrict__ V1_out, REAL* __restrict__ V2_out,
    REAL* __restrict__ acc_u1, REAL* __restrict__ acc_u2,
    REAL* __restrict__ acc_v1, REAL* __restrict__ acc_v2,
    REAL* __restrict__ R1_acc, REAL* __restrict__ R2_acc,
    const REAL* __restrict__ P_in,
    REAL* __restrict__ au2_iface,
    const REAL* __restrict__ load_u1,
    const REAL* __restrict__ load_u2,
    int load_row_lo, int load_row_hi,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int src_stride_terms,
    int stage_idx, REAL dt,
    int Nx, int Ny_s,
    REAL alpha_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ s_gy_node,
    const int* __restrict__ s_iface_frow,
    const int* __restrict__ s_iface_slot,
    const REAL* __restrict__ s_iface_scale,
    int apply_alpha
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)Ny_s * (size_t)Nx;
    if (idx >= n) return;
    const int gj = (int)(idx / (size_t)Nx);
    const int gi = (int)(idx - (size_t)gj * (size_t)Nx);

    const REAL inv_s = inv_sqrt_wx[gi] * inv_sqrt_wy_s[gj];
    REAL a1 = -R1_acc[idx] * inv_s;
    REAL a2 = -R2_acc[idx] * inv_s;
    R1_acc[idx] = (REAL)0.0;
    R2_acc[idx] = (REAL)0.0;

    const REAL v1s = V1_in[idx];
    const REAL v2s = V2_in[idx];
    if (apply_alpha && alpha_sp != (REAL)0.0) {
        const REAL d_a = alpha_sp * (gx_node[gi] + s_gy_node[gj]);
        if (d_a != (REAL)0.0) {
            a1 -= d_a * v1s;
            a2 -= d_a * v2s;
        }
    }

#if HAS_IFACE
    if (P_in != 0) {
        const int frow = s_iface_frow[gj];
        if (frow >= 0) {
            a2 -= s_iface_scale[gj] * P_in[(size_t)frow * (size_t)Nx + (size_t)gi];
        }
    }
#endif

    if (load_row_lo <= load_row_hi && gj >= load_row_lo && gj <= load_row_hi && src_table != 0) {
        const size_t s_base = (size_t)((d_step[0] + step_offset) * 4 + stage_idx) * (size_t)src_stride_terms;
        const REAL sf = src_table[s_base + 0];
        if (sf != (REAL)0.0) {
            const size_t loff = (size_t)(gj - load_row_lo) * (size_t)Nx + (size_t)gi;
            if (load_u1 != 0) a1 += sf * load_u1[loff];
            if (load_u2 != 0) a2 += sf * load_u2[loff];
        }
    }

#if HAS_IFACE
    if (au2_iface != 0) {
        const int slot = s_iface_slot[gj];
        if (slot >= 0) {
            au2_iface[(size_t)slot * (size_t)Nx + (size_t)gi] = a2;
        }
    }
#endif

    if (stage_idx == 0) {
        acc_u1[idx] = v1s; acc_u2[idx] = v2s;
        acc_v1[idx] = a1;  acc_v2[idx] = a2;
        const REAL h = (REAL)0.5 * dt;
        U1_out[idx] = U1_in[idx] + h * v1s;
        U2_out[idx] = U2_in[idx] + h * v2s;
        V1_out[idx] = v1s + h * a1;
        V2_out[idx] = v2s + h * a2;
    } else if (stage_idx == 1) {
        acc_u1[idx] += (REAL)2.0 * v1s; acc_u2[idx] += (REAL)2.0 * v2s;
        acc_v1[idx] += (REAL)2.0 * a1;  acc_v2[idx] += (REAL)2.0 * a2;
        const REAL h = (REAL)0.5 * dt;
        U1_out[idx] = U1_base[idx] + h * v1s;
        U2_out[idx] = U2_base[idx] + h * v2s;
        V1_out[idx] = V1_base[idx] + h * a1;
        V2_out[idx] = V2_base[idx] + h * a2;
    } else if (stage_idx == 2) {
        acc_u1[idx] += (REAL)2.0 * v1s; acc_u2[idx] += (REAL)2.0 * v2s;
        acc_v1[idx] += (REAL)2.0 * a1;  acc_v2[idx] += (REAL)2.0 * a2;
        U1_out[idx] = U1_base[idx] + dt * v1s;
        U2_out[idx] = U2_base[idx] + dt * v2s;
        V1_out[idx] = V1_base[idx] + dt * a1;
        V2_out[idx] = V2_base[idx] + dt * a2;
    } else {
        const REAL c6 = dt / (REAL)6.0;
        U1_base[idx] += c6 * (acc_u1[idx] + v1s);
        U2_base[idx] += c6 * (acc_u2[idx] + v2s);
        V1_base[idx] += c6 * (acc_v1[idx] + a1);
        V2_base[idx] += c6 * (acc_v2[idx] + a2);
    }
}

__global__ void sem_gll_rk4_fluid_update(
    REAL* __restrict__ P_base, REAL* __restrict__ W_base,
    REAL* __restrict__ I_inout,
    const REAL* __restrict__ P_in, const REAL* __restrict__ W_in,
    REAL* __restrict__ P_out, REAL* __restrict__ W_out,
    REAL* __restrict__ acc_p, REAL* __restrict__ acc_w,
    REAL* __restrict__ acc_I,
    REAL* __restrict__ R_acc,
    const REAL* __restrict__ au2_iface,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    int load_row_lo, int load_row_hi,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int src_stride_terms,
    int stage_idx, REAL dt,
    int Nx, int r_lo, int r_hi,
    REAL alpha_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ f_gy_node,
    const REAL* __restrict__ rad_horiz_diag,
    const REAL* __restrict__ rad_left_diag,
    const REAL* __restrict__ rad_right_diag,
    const int* __restrict__ f_iface_slot,
    const REAL* __restrict__ f_iface_scale,
    int apply_diag_damp,
    REAL* __restrict__ collar_k_out,
    int collar_row_lo,
    int collar_n_rows,
    const REAL* __restrict__ poly_c0,
    int poly_row0,
    const REAL* __restrict__ poly_c1,
    int poly_row1,
    REAL poly_s_frac
) {
    const size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)(r_hi - r_lo) * (size_t)Nx;
    if (tid >= n) return;
    const int gj = r_lo + (int)(tid / (size_t)Nx);
    const int gi = (int)(tid % (size_t)Nx);
    const size_t idx = (size_t)gj * (size_t)Nx + (size_t)gi;

    const REAL r_val = R_acc[idx];
    R_acc[idx] = (REAL)0.0;

    // Fused collar polynomial row (Slab LTS fine stage)
    const REAL* pc = (gj == poly_row0) ? poly_c0 : ((gj == poly_row1) ? poly_c1 : (const REAL*)0);
    if (pc != 0) {
        const size_t nx_sz = (size_t)Nx;
        const REAL kp = pc[0 * nx_sz + (size_t)gi]
            + poly_s_frac * (pc[2 * nx_sz + (size_t)gi] + poly_s_frac * pc[4 * nx_sz + (size_t)gi]);
        const REAL kw = pc[1 * nx_sz + (size_t)gi]
            + poly_s_frac * (pc[3 * nx_sz + (size_t)gi] + poly_s_frac * pc[5 * nx_sz + (size_t)gi]);
        if (stage_idx == 0) {
            acc_p[idx] = kp; acc_w[idx] = kw;
            const REAL h = (REAL)0.5 * dt;
            P_out[idx] = P_base[idx] + h * kp;
            W_out[idx] = W_base[idx] + h * kw;
        } else if (stage_idx == 1) {
            acc_p[idx] += (REAL)2.0 * kp; acc_w[idx] += (REAL)2.0 * kw;
            const REAL h = (REAL)0.5 * dt;
            P_out[idx] = P_base[idx] + h * kp;
            W_out[idx] = W_base[idx] + h * kw;
        } else if (stage_idx == 2) {
            acc_p[idx] += (REAL)2.0 * kp; acc_w[idx] += (REAL)2.0 * kw;
            P_out[idx] = P_base[idx] + dt * kp;
            W_out[idx] = W_base[idx] + dt * kw;
        } else {
            const REAL c6 = dt / (REAL)6.0;
            P_base[idx] += c6 * (acc_p[idx] + kp);
            W_base[idx] += c6 * (acc_w[idx] + kw);
        }
        return;
    }

#if HAS_F_DIR
    if (!free_mask[idx]) {
        if (stage_idx < 3) {
            P_out[idx] = (REAL)0.0;
            W_out[idx] = (REAL)0.0;
        }
        return;
    }
#endif

    const REAL inv_p = inv_sqrt_wx[gi] * inv_sqrt_wy_p[gj];
    REAL ap = -r_val * inv_p;
    const REAL ws = W_in[idx];

    if (apply_diag_damp) {
        REAL d_diag = (alpha_sp != (REAL)0.0) ? (alpha_sp * (gx_node[gi] + f_gy_node[gj])) : (REAL)0.0;
#if HAS_F_RAD
        d_diag += rad_horiz_diag[gj];
        if (gi == 0) d_diag += rad_left_diag[gj];
        if (gi == Nx - 1) d_diag += rad_right_diag[gj];
#endif
        if (d_diag != (REAL)0.0) ap -= d_diag * ws;
    }

#if HAS_IFACE
    if (au2_iface != 0) {
        const int slot = f_iface_slot[gj];
        if (slot >= 0) {
            ap += f_iface_scale[gj] * au2_iface[(size_t)slot * (size_t)Nx + (size_t)gi];
        }
    }
#endif

    if (load_row_lo <= load_row_hi && gj >= load_row_lo && gj <= load_row_hi && src_table != 0) {
        const size_t s_base = (size_t)((d_step[0] + step_offset) * 4 + stage_idx) * (size_t)src_stride_terms;
        const REAL s0 = src_table[s_base + 0];
        const size_t loff = (size_t)(gj - load_row_lo) * (size_t)Nx + (size_t)gi;
        if (load_p0 != 0 && s0 != (REAL)0.0) ap += s0 * load_p0[loff];
        if (src_stride_terms > 1 && load_dp != 0) {
            const REAL s1 = src_table[s_base + 1];
            if (s1 != (REAL)0.0) ap += s1 * load_dp[loff];
        }
    }

    if (collar_k_out != 0 && gj >= collar_row_lo && gj < collar_row_lo + collar_n_rows) {
        const size_t ck_stride = (size_t)collar_n_rows * (size_t)Nx;
        const size_t ck_idx = (size_t)(gj - collar_row_lo) * (size_t)Nx + (size_t)gi;
        collar_k_out[((size_t)stage_idx * 2 + 0) * ck_stride + ck_idx] = ws;
        collar_k_out[((size_t)stage_idx * 2 + 1) * ck_stride + ck_idx] = ap;
    }

    const int track_I = (I_inout != 0 && acc_I != 0);
    if (stage_idx == 0) {
        const REAL ps = P_in[idx];
        acc_p[idx] = ws;
        acc_w[idx] = ap;
        if (track_I) acc_I[idx] = ps;
        const REAL h = (REAL)0.5 * dt;
        P_out[idx] = ps + h * ws;
        W_out[idx] = ws + h * ap;
    } else if (stage_idx == 1) {
        acc_p[idx] += (REAL)2.0 * ws;
        acc_w[idx] += (REAL)2.0 * ap;
        if (track_I) acc_I[idx] += (REAL)2.0 * P_in[idx];
        const REAL h = (REAL)0.5 * dt;
        P_out[idx] = P_base[idx] + h * ws;
        W_out[idx] = W_base[idx] + h * ap;
    } else if (stage_idx == 2) {
        acc_p[idx] += (REAL)2.0 * ws;
        acc_w[idx] += (REAL)2.0 * ap;
        if (track_I) acc_I[idx] += (REAL)2.0 * P_in[idx];
        P_out[idx] = P_base[idx] + dt * ws;
        W_out[idx] = W_base[idx] + dt * ap;
    } else {
        const REAL c6 = dt / (REAL)6.0;
        P_base[idx] += c6 * (acc_p[idx] + ws);
        W_base[idx] += c6 * (acc_w[idx] + ap);
        if (track_I) I_inout[idx] += c6 * (acc_I[idx] + P_in[idx]);
    }
}

// ---------------------------------------------------------------------------
// Collocated GLL Central-Difference (Leapfrog) Nodal Updates
// ---------------------------------------------------------------------------
__global__ void sem_gll_cd2_solid_update(
    const REAL* __restrict__ U1_in, const REAL* __restrict__ U2_in,
    const REAL* __restrict__ V1_in, const REAL* __restrict__ V2_in,
    REAL* __restrict__ U1_out, REAL* __restrict__ U2_out,
    REAL* __restrict__ V1_out, REAL* __restrict__ V2_out,
    REAL* __restrict__ R1_acc, REAL* __restrict__ R2_acc,
    const REAL* __restrict__ P_in,
    REAL* __restrict__ au2_iface,
    const REAL* __restrict__ load_u1,
    const REAL* __restrict__ load_u2,
    int load_row_lo, int load_row_hi,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int src_stride_terms,
    REAL dt_v, REAL dt_u,
    int Nx, int Ny_s,
    REAL alpha_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ s_gy_node,
    const int* __restrict__ s_iface_frow,
    const int* __restrict__ s_iface_slot,
    const REAL* __restrict__ s_iface_scale,
    int apply_alpha
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)Ny_s * (size_t)Nx;
    if (idx >= n) return;
    const int gj = (int)(idx / (size_t)Nx);
    const int gi = (int)(idx - (size_t)gj * (size_t)Nx);

    const REAL inv_s = inv_sqrt_wx[gi] * inv_sqrt_wy_s[gj];
    REAL a1 = -R1_acc[idx] * inv_s;
    REAL a2 = -R2_acc[idx] * inv_s;
    R1_acc[idx] = (REAL)0.0;
    R2_acc[idx] = (REAL)0.0;

    const REAL v1s = V1_in[idx];
    const REAL v2s = V2_in[idx];
    if (apply_alpha && alpha_sp != (REAL)0.0) {
        const REAL d_a = alpha_sp * (gx_node[gi] + s_gy_node[gj]);
        if (d_a != (REAL)0.0) {
            a1 -= d_a * v1s;
            a2 -= d_a * v2s;
        }
    }
#if HAS_IFACE
    if (P_in != 0) {
        const int frow = s_iface_frow[gj];
        if (frow >= 0) {
            a2 -= s_iface_scale[gj] * P_in[(size_t)frow * (size_t)Nx + (size_t)gi];
        }
    }
#endif
    if (load_row_lo <= load_row_hi && gj >= load_row_lo && gj <= load_row_hi && src_table != 0) {
        const REAL sf = src_table[(size_t)(d_step[0] + step_offset) * (size_t)src_stride_terms + 0];
        if (sf != (REAL)0.0) {
            const size_t loff = (size_t)(gj - load_row_lo) * (size_t)Nx + (size_t)gi;
            if (load_u1 != 0) a1 += sf * load_u1[loff];
            if (load_u2 != 0) a2 += sf * load_u2[loff];
        }
    }
#if HAS_IFACE
    if (au2_iface != 0) {
        const int slot = s_iface_slot[gj];
        if (slot >= 0) {
            au2_iface[(size_t)slot * (size_t)Nx + (size_t)gi] = a2;
        }
    }
#endif
    const REAL v1n = v1s + dt_v * a1;
    const REAL v2n = v2s + dt_v * a2;
    V1_out[idx] = v1n;
    V2_out[idx] = v2n;
    U1_out[idx] = U1_in[idx] + dt_u * v1n;
    U2_out[idx] = U2_in[idx] + dt_u * v2n;
}

__global__ void sem_gll_cd2_fluid_update(
    const REAL* __restrict__ P_in, const REAL* __restrict__ W_in,
    REAL* __restrict__ P_out, REAL* __restrict__ W_out,
    REAL* __restrict__ I_inout,
    REAL* __restrict__ R_acc,
    const REAL* __restrict__ au2_iface,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    int load_row_lo, int load_row_hi,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int src_stride_terms,
    REAL dt_v, REAL dt_u,
    int Nx, int Ny_f,
    REAL alpha_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ f_gy_node,
    const REAL* __restrict__ rad_horiz_diag,
    const REAL* __restrict__ rad_left_diag,
    const REAL* __restrict__ rad_right_diag,
    const int* __restrict__ f_iface_slot,
    const REAL* __restrict__ f_iface_scale,
    int apply_diag_damp
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)Ny_f * (size_t)Nx;
    if (idx >= n) return;
    const int gj = (int)(idx / (size_t)Nx);
    const int gi = (int)(idx - (size_t)gj * (size_t)Nx);

    const REAL r_val = R_acc[idx];
    R_acc[idx] = (REAL)0.0;
#if HAS_F_DIR
    if (!free_mask[idx]) {
        P_out[idx] = (REAL)0.0;
        W_out[idx] = (REAL)0.0;
        return;
    }
#endif
    const REAL inv_p = inv_sqrt_wx[gi] * inv_sqrt_wy_p[gj];
    REAL ap = -r_val * inv_p;
    const REAL ws = W_in[idx];
    if (apply_diag_damp) {
        REAL d_diag = (alpha_sp != (REAL)0.0) ? (alpha_sp * (gx_node[gi] + f_gy_node[gj])) : (REAL)0.0;
#if HAS_F_RAD
        d_diag += rad_horiz_diag[gj];
        if (gi == 0) d_diag += rad_left_diag[gj];
        if (gi == Nx - 1) d_diag += rad_right_diag[gj];
#endif
        if (d_diag != (REAL)0.0) ap -= d_diag * ws;
    }
#if HAS_IFACE
    if (au2_iface != 0) {
        const int slot = f_iface_slot[gj];
        if (slot >= 0) {
            ap += f_iface_scale[gj] * au2_iface[(size_t)slot * (size_t)Nx + (size_t)gi];
        }
    }
#endif
    if (load_row_lo <= load_row_hi && gj >= load_row_lo && gj <= load_row_hi && src_table != 0) {
        const size_t s_base = (size_t)(d_step[0] + step_offset) * (size_t)src_stride_terms;
        const REAL s0 = src_table[s_base + 0];
        const size_t loff = (size_t)(gj - load_row_lo) * (size_t)Nx + (size_t)gi;
        if (load_p0 != 0 && s0 != (REAL)0.0) ap += s0 * load_p0[loff];
        if (src_stride_terms > 1 && load_dp != 0) {
            const REAL s1 = src_table[s_base + 1];
            if (s1 != (REAL)0.0) ap += s1 * load_dp[loff];
        }
    }
    const REAL p_old = P_in[idx];
    const REAL wn = ws + dt_v * ap;
    const REAL pn = p_old + dt_u * wn;
    W_out[idx] = wn;
    P_out[idx] = pn;
    if (I_inout != 0) {
        I_inout[idx] += (REAL)0.5 * dt_u * (p_old + pn);
    }
}

// ---------------------------------------------------------------------------
// Proposition 2 Strang(RKL2, Wave-RK4, RKL2) Collocated GLL Nodal Updates
// ---------------------------------------------------------------------------
// Wave-RK4 Solid Stage (undamped, reads P_in directly on interface)
__global__ void sem_gll_wave_rk4_solid_update(
    REAL* __restrict__ U1_base, REAL* __restrict__ U2_base,
    REAL* __restrict__ V1_base, REAL* __restrict__ V2_base,
    const REAL* __restrict__ U1_in, const REAL* __restrict__ U2_in,
    const REAL* __restrict__ V1_in, const REAL* __restrict__ V2_in,
    REAL* __restrict__ U1_out, REAL* __restrict__ U2_out,
    REAL* __restrict__ V1_out, REAL* __restrict__ V2_out,
    REAL* __restrict__ acc_u1, REAL* __restrict__ acc_u2,
    REAL* __restrict__ acc_v1, REAL* __restrict__ acc_v2,
    REAL* __restrict__ R1_acc, REAL* __restrict__ R2_acc,
    const REAL* __restrict__ P_in,
    const REAL* __restrict__ load_u1,
    const REAL* __restrict__ load_u2,
    int load_row_lo, int load_row_hi,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int src_stride_terms,
    int stage_idx, REAL dt,
    int Nx, int Ny_s,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const int* __restrict__ s_iface_frow,
    const REAL* __restrict__ s_iface_scale
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)Ny_s * (size_t)Nx;
    if (idx >= n) return;
    const int gj = (int)(idx / (size_t)Nx);
    const int gi = (int)(idx - (size_t)gj * (size_t)Nx);

    const REAL inv_s = inv_sqrt_wx[gi] * inv_sqrt_wy_s[gj];
    REAL a1 = -R1_acc[idx] * inv_s;
    REAL a2 = -R2_acc[idx] * inv_s;
    R1_acc[idx] = (REAL)0.0;
    R2_acc[idx] = (REAL)0.0;

#if HAS_IFACE
    if (P_in != 0) {
        const int frow = s_iface_frow[gj];
        if (frow >= 0) {
            a2 -= s_iface_scale[gj] * P_in[(size_t)frow * (size_t)Nx + (size_t)gi];
        }
    }
#endif
    if (load_row_lo <= load_row_hi && gj >= load_row_lo && gj <= load_row_hi && src_table != 0) {
        const size_t s_base = (size_t)((d_step[0] + step_offset) * 4 + stage_idx) * (size_t)src_stride_terms;
        const REAL sf = src_table[s_base + 0];
        if (sf != (REAL)0.0) {
            const size_t loff = (size_t)(gj - load_row_lo) * (size_t)Nx + (size_t)gi;
            if (load_u1 != 0) a1 += sf * load_u1[loff];
            if (load_u2 != 0) a2 += sf * load_u2[loff];
        }
    }

    const REAL v1s = V1_in[idx];
    const REAL v2s = V2_in[idx];
    if (stage_idx == 0) {
        acc_u1[idx] = v1s; acc_u2[idx] = v2s;
        acc_v1[idx] = a1;  acc_v2[idx] = a2;
        const REAL h = (REAL)0.5 * dt;
        U1_out[idx] = U1_in[idx] + h * v1s;
        U2_out[idx] = U2_in[idx] + h * v2s;
        V1_out[idx] = v1s + h * a1;
        V2_out[idx] = v2s + h * a2;
    } else if (stage_idx == 1) {
        acc_u1[idx] += (REAL)2.0 * v1s; acc_u2[idx] += (REAL)2.0 * v2s;
        acc_v1[idx] += (REAL)2.0 * a1;  acc_v2[idx] += (REAL)2.0 * a2;
        const REAL h = (REAL)0.5 * dt;
        U1_out[idx] = U1_base[idx] + h * v1s;
        U2_out[idx] = U2_base[idx] + h * v2s;
        V1_out[idx] = V1_base[idx] + h * a1;
        V2_out[idx] = V2_base[idx] + h * a2;
    } else if (stage_idx == 2) {
        acc_u1[idx] += (REAL)2.0 * v1s; acc_u2[idx] += (REAL)2.0 * v2s;
        acc_v1[idx] += (REAL)2.0 * a1;  acc_v2[idx] += (REAL)2.0 * a2;
        U1_out[idx] = U1_base[idx] + dt * v1s;
        U2_out[idx] = U2_base[idx] + dt * v2s;
        V1_out[idx] = V1_base[idx] + dt * a1;
        V2_out[idx] = V2_base[idx] + dt * a2;
    } else {
        const REAL c6 = dt / (REAL)6.0;
        U1_base[idx] += c6 * (acc_u1[idx] + v1s);
        U2_base[idx] += c6 * (acc_u2[idx] + v2s);
        V1_base[idx] += c6 * (acc_v1[idx] + a1);
        V2_base[idx] += c6 * (acc_v2[idx] + a2);
    }
}

// Wave-RK4 Fluid Stage (undamped, pressure-impulse (Z, P): dZ/dt = P, dP/dt = -Kp Z + C^T V2 + F_p + H0)
__global__ void sem_gll_wave_rk4_fluid_update(
    REAL* __restrict__ Z_base, REAL* __restrict__ P_base,
    const REAL* __restrict__ Z_in, const REAL* __restrict__ P_in,
    REAL* __restrict__ Z_out, REAL* __restrict__ P_out,
    REAL* __restrict__ acc_z, REAL* __restrict__ acc_p,
    REAL* __restrict__ R_acc,
    const REAL* __restrict__ V2_in,
    const REAL* __restrict__ H0,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    int load_row_lo, int load_row_hi,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int src_stride_terms,
    int stage_idx, REAL dt,
    int Nx, int Ny_f,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const int* __restrict__ f_iface_srow,
    const REAL* __restrict__ f_iface_scale
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)Ny_f * (size_t)Nx;
    if (idx >= n) return;
    const int gj = (int)(idx / (size_t)Nx);
    const int gi = (int)(idx - (size_t)gj * (size_t)Nx);

    const REAL r_val = R_acc[idx];
    R_acc[idx] = (REAL)0.0;
#if HAS_F_DIR
    if (!free_mask[idx]) {
        if (stage_idx < 3) {
            Z_out[idx] = (REAL)0.0;
            P_out[idx] = (REAL)0.0;
        }
        return;
    }
#endif
    const REAL inv_p = inv_sqrt_wx[gi] * inv_sqrt_wy_p[gj];
    REAL dp = -r_val * inv_p;
#if HAS_IFACE
    if (V2_in != 0) {
        const int srow = f_iface_srow[gj];
        if (srow >= 0) {
            dp += f_iface_scale[gj] * V2_in[(size_t)srow * (size_t)Nx + (size_t)gi];
        }
    }
#endif
    if (H0 != 0) dp += H0[idx];
    if (load_row_lo <= load_row_hi && gj >= load_row_lo && gj <= load_row_hi && src_table != 0) {
        const size_t s_base = (size_t)((d_step[0] + step_offset) * 4 + stage_idx) * (size_t)src_stride_terms;
        const size_t loff = (size_t)(gj - load_row_lo) * (size_t)Nx + (size_t)gi;
        // Impulse-mode table columns: [amp*g, amp*I_g] (2 cols) or [amp*g, amp*I_g, -amp*(g-g0)] (3 cols)
        if (load_p0 != 0 && src_stride_terms >= 2) {
            const REAL s_ig = src_table[s_base + 1];
            if (s_ig != (REAL)0.0) dp += s_ig * load_p0[loff];
        }
        if (load_dp != 0 && src_stride_terms >= 3) {
            const REAL s_dp = src_table[s_base + 2];
            if (s_dp != (REAL)0.0) dp += s_dp * load_dp[loff];
        }
    }

    const REAL ps = P_in[idx];
    if (stage_idx == 0) {
        acc_z[idx] = ps;
        acc_p[idx] = dp;
        const REAL h = (REAL)0.5 * dt;
        Z_out[idx] = Z_in[idx] + h * ps;
        P_out[idx] = ps + h * dp;
    } else if (stage_idx == 1) {
        acc_z[idx] += (REAL)2.0 * ps;
        acc_p[idx] += (REAL)2.0 * dp;
        const REAL h = (REAL)0.5 * dt;
        Z_out[idx] = Z_base[idx] + h * ps;
        P_out[idx] = P_base[idx] + h * dp;
    } else if (stage_idx == 2) {
        acc_z[idx] += (REAL)2.0 * ps;
        acc_p[idx] += (REAL)2.0 * dp;
        Z_out[idx] = Z_base[idx] + dt * ps;
        P_out[idx] = P_base[idx] + dt * dp;
    } else {
        const REAL c6 = dt / (REAL)6.0;
        Z_base[idx] += c6 * (acc_z[idx] + ps);
        P_base[idx] += c6 * (acc_p[idx] + dp);
    }
}

// RKL2 Stage Update for Solid (2-component V1, V2; Y_out may alias Y_0 on final stage j == s)
__global__ void sem_gll_rkl2_solid_stage(
    const REAL* Y1_0, const REAL* Y2_0,
    REAL* __restrict__ L1_0, REAL* __restrict__ L2_0,
    const REAL* __restrict__ Y1_jm1, const REAL* __restrict__ Y2_jm1,
    const REAL* __restrict__ Y1_jm2, const REAL* __restrict__ Y2_jm2,
    REAL* Y1_out, REAL* Y2_out,
    REAL* __restrict__ R1_acc, REAL* __restrict__ R2_acc,
    int is_first_stage,
    REAL mu_j, REAL nu_j, REAL c_y0, REAL c_lcur, REAL c_l0,
    int Nx, int Ny_s,
    REAL alpha_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ s_gy_node,
    int has_nondiag
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)Ny_s * (size_t)Nx;
    if (idx >= n) return;
    const int gj = (int)(idx / (size_t)Nx);
    const int gi = (int)(idx - (size_t)gj * (size_t)Nx);

    REAL l1 = (REAL)0.0, l2 = (REAL)0.0;
    if (has_nondiag) {
        const REAL inv_s = inv_sqrt_wx[gi] * inv_sqrt_wy_s[gj];
        l1 = -R1_acc[idx] * inv_s;
        l2 = -R2_acc[idx] * inv_s;
        R1_acc[idx] = (REAL)0.0;
        R2_acc[idx] = (REAL)0.0;
    }
    const REAL y1_cur = Y1_jm1[idx];
    const REAL y2_cur = Y2_jm1[idx];
    if (alpha_sp != (REAL)0.0) {
        const REAL d_a = alpha_sp * (gx_node[gi] + s_gy_node[gj]);
        if (d_a != (REAL)0.0) {
            l1 -= d_a * y1_cur;
            l2 -= d_a * y2_cur;
        }
    }
    if (is_first_stage) {
        L1_0[idx] = l1;
        L2_0[idx] = l2;
        Y1_out[idx] = Y1_0[idx] + c_lcur * l1;
        Y2_out[idx] = Y2_0[idx] + c_lcur * l2;
    } else {
        Y1_out[idx] = mu_j * y1_cur + nu_j * Y1_jm2[idx] + c_y0 * Y1_0[idx]
            + c_lcur * l1 + c_l0 * L1_0[idx];
        Y2_out[idx] = mu_j * y2_cur + nu_j * Y2_jm2[idx] + c_y0 * Y2_0[idx]
            + c_lcur * l2 + c_l0 * L2_0[idx];
    }
}

// RKL2 Stage Update for Fluid (1-component P; Y_out may alias Y_0 on final stage j == s)
__global__ void sem_gll_rkl2_fluid_stage(
    const REAL* Y_0,
    REAL* __restrict__ L_0,
    const REAL* __restrict__ Y_jm1,
    const REAL* __restrict__ Y_jm2,
    REAL* Y_out,
    REAL* __restrict__ R_acc,
    int is_first_stage,
    REAL mu_j, REAL nu_j, REAL c_y0, REAL c_lcur, REAL c_l0,
    int Nx, int Ny_f,
    REAL alpha_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ f_gy_node,
    const REAL* __restrict__ rad_horiz_diag,
    const REAL* __restrict__ rad_left_diag,
    const REAL* __restrict__ rad_right_diag,
    int has_nondiag
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)Ny_f * (size_t)Nx;
    if (idx >= n) return;
    const int gj = (int)(idx / (size_t)Nx);
    const int gi = (int)(idx - (size_t)gj * (size_t)Nx);

    REAL lp = (REAL)0.0;
    if (has_nondiag) {
        const REAL inv_p = inv_sqrt_wx[gi] * inv_sqrt_wy_p[gj];
        lp = -R_acc[idx] * inv_p;
        R_acc[idx] = (REAL)0.0;
    }
#if HAS_F_DIR
    if (!free_mask[idx]) {
        if (is_first_stage) L_0[idx] = (REAL)0.0;
        Y_out[idx] = (REAL)0.0;
        return;
    }
#endif
    const REAL y_cur = Y_jm1[idx];
    REAL d_diag = (alpha_sp != (REAL)0.0) ? (alpha_sp * (gx_node[gi] + f_gy_node[gj])) : (REAL)0.0;
#if HAS_F_RAD
    d_diag += rad_horiz_diag[gj];
    if (gi == 0) d_diag += rad_left_diag[gj];
    if (gi == Nx - 1) d_diag += rad_right_diag[gj];
#endif
    if (d_diag != (REAL)0.0) lp -= d_diag * y_cur;

    if (is_first_stage) {
        L_0[idx] = lp;
        Y_out[idx] = Y_0[idx] + c_lcur * lp;
    } else {
        Y_out[idx] = mu_j * y_cur + nu_j * Y_jm2[idx] + c_y0 * Y_0[idx]
            + c_lcur * lp + c_l0 * L_0[idx];
    }
}

// Scaled matvec finish kernels (for Lanczos / diagnostic testing)
__global__ void sem_gll_scaled_finish_solid(
    const REAL* __restrict__ X1, const REAL* __restrict__ X2,
    REAL* __restrict__ R1_acc, REAL* __restrict__ R2_acc,
    REAL* __restrict__ Y1, REAL* __restrict__ Y2,
    int mode, int Nx, int Ny_s, REAL alpha_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ s_gy_node
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)Ny_s * (size_t)Nx;
    if (idx >= n) return;
    const int gj = (int)(idx / (size_t)Nx);
    const int gi = (int)(idx - (size_t)gj * (size_t)Nx);
    const REAL inv_s = inv_sqrt_wx[gi] * inv_sqrt_wy_s[gj];
    REAL y1 = R1_acc[idx] * inv_s;
    REAL y2 = R2_acc[idx] * inv_s;
    R1_acc[idx] = (REAL)0.0;
    R2_acc[idx] = (REAL)0.0;
    if (mode == 1 && alpha_sp != (REAL)0.0) {
        const REAL d_a = alpha_sp * (gx_node[gi] + s_gy_node[gj]);
        y1 += d_a * X1[idx];
        y2 += d_a * X2[idx];
    }
    Y1[idx] = y1;
    Y2[idx] = y2;
}

__global__ void sem_gll_scaled_finish_fluid(
    const REAL* __restrict__ X,
    REAL* __restrict__ R_acc,
    REAL* __restrict__ Y,
    int mode, int Nx, int Ny_f, REAL alpha_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ f_gy_node,
    const REAL* __restrict__ rad_horiz_diag,
    const REAL* __restrict__ rad_left_diag,
    const REAL* __restrict__ rad_right_diag
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)Ny_f * (size_t)Nx;
    if (idx >= n) return;
    const int gj = (int)(idx / (size_t)Nx);
    const int gi = (int)(idx - (size_t)gj * (size_t)Nx);
    const REAL r_val = R_acc[idx];
    R_acc[idx] = (REAL)0.0;
#if HAS_F_DIR
    if (!free_mask[idx]) {
        Y[idx] = (REAL)0.0;
        return;
    }
#endif
    REAL y = r_val * (inv_sqrt_wx[gi] * inv_sqrt_wy_p[gj]);
    if (mode == 1) {
        REAL d_diag = (alpha_sp != (REAL)0.0) ? (alpha_sp * (gx_node[gi] + f_gy_node[gj])) : (REAL)0.0;
#if HAS_F_RAD
        d_diag += rad_horiz_diag[gj];
        if (gi == 0) d_diag += rad_left_diag[gj];
        if (gi == Nx - 1) d_diag += rad_right_diag[gj];
#endif
        y += d_diag * X[idx];
    }
    Y[idx] = y;
}

// ---------------------------------------------------------------------------
// Collocated GLL Fluid Energy Accumulator (Lumped M_{p,L} + Exact GLL K_p)
// ---------------------------------------------------------------------------
__global__ void sem_gll_fluid_energy_kernel(
    const REAL* __restrict__ P_in,
    const REAL* __restrict__ I_in,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const REAL* __restrict__ pres_field,
    const REAL* __restrict__ pres_g_hist,
    const REAL* __restrict__ pres_I_hist,
    const int* __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_inv_K,
    const REAL* __restrict__ cell_inv_rho,
    double* __restrict__ energy_ring,
    const int* __restrict__ d_row,
    const int* __restrict__ d_sample_idx,
    int row_offset,
    int Nx, int nx, int ny_f_cells,
    REAL hx
) {
    __shared__ REAL sh_i[KC][P1][P1];
    __shared__ double sh_ep[256];
    __shared__ double sh_ek[256];

    const int tid = threadIdx.x;
    const int c = tid / (P1 * P1);
    const int nloc = tid - c * (P1 * P1);
    const int iy = nloc / P1;
    const int ix = nloc - iy * P1;

    const int total_cells = nx * ny_f_cells;
    const int cell_id = blockIdx.x * KC + c;
    const int active = (cell_id < total_cells);

    const int sidx = (pres_field != 0 && (pres_g_hist != 0 || pres_I_hist != 0))
        ? (d_sample_idx[0] + row_offset) : 0;
    const REAL g_val = (pres_field != 0 && pres_g_hist != 0) ? pres_g_hist[sidx] : (REAL)0.0;
    const REAL i_val = (pres_field != 0 && pres_I_hist != 0) ? pres_I_hist[sidx] : (REAL)0.0;

    double ep = 0.0, ek = 0.0;
    REAL hy = (REAL)1.0, inv_rho = (REAL)0.0;
    const double w_q = (double)GLL_W[ix] * (double)GLL_W[iy];

    if (active) {
        const int ey = cell_id / nx;
        const int ex = cell_id - ey * nx;
        const int gi = ex * DEG + ix;
        const int gj = cell_node_base[ey] + iy;
        const size_t off = (size_t)gj * (size_t)Nx + (size_t)gi;
        const REAL inv_s = inv_sqrt_wx[gi] * inv_sqrt_wy_p[gj];
        REAL pv = P_in[off] * inv_s;
        REAL iv = I_in[off] * inv_s;
        if (pres_field != 0) {
            const REAL pd = pres_field[off];
            pv += g_val * pd;
            iv += i_val * pd;
        }
        sh_i[c][iy][ix] = iv;
        hy = cell_hy[ey];
        inv_rho = cell_inv_rho[ey];
        ep = 0.5 * (double)cell_inv_K[ey] * (double)hx * (double)hy * w_q * (double)pv * (double)pv;
    }
    __syncthreads();
    if (active) {
        REAL di_x = (REAL)0.0, di_y = (REAL)0.0;
        #pragma unroll
        for (int k = 0; k < P1; ++k) {
            di_x += GLL_D[ix][k] * sh_i[c][iy][k];
            di_y += GLL_D[iy][k] * sh_i[c][k][ix];
        }
        const double gx2 = ((double)hy / (double)hx) * (double)di_x * (double)di_x;
        const double gy2 = ((double)hx / (double)hy) * (double)di_y * (double)di_y;
        ek = 0.5 * (double)inv_rho * w_q * (gx2 + gy2);
    }

    sh_ep[tid] = ep;
    sh_ek[tid] = ek;
    if (tid + BLOCK_SIZE < 256) {
        sh_ep[tid + BLOCK_SIZE] = 0.0;
        sh_ek[tid + BLOCK_SIZE] = 0.0;
    }
    __syncthreads();
    #pragma unroll
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sh_ep[tid] += sh_ep[tid + s];
            sh_ek[tid] += sh_ek[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int row = d_row[0] + row_offset;
        atomicAdd(&energy_ring[row * 2 + 0], sh_ep[0]);
        atomicAdd(&energy_ring[row * 2 + 1], sh_ek[0]);
    }
}

// ---------------------------------------------------------------------------
// Sensor Samplers, Collar Helpers, and Graph Counter Utilities
// ---------------------------------------------------------------------------
__global__ void sample_sensors_kernel(
    const REAL* __restrict__ F1,
    const REAL* __restrict__ F2,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy,
    const int* __restrict__ sens_xbase,
    const int* __restrict__ sens_ybase,
    const REAL* __restrict__ sens_wx,
    const REAL* __restrict__ sens_wy,
    const REAL* __restrict__ sens_dwx,
    const REAL* __restrict__ sens_dwy,
    const REAL* __restrict__ pres_val,
    const REAL* __restrict__ pres_grad_x,
    const REAL* __restrict__ pres_grad_y,
    const REAL* __restrict__ pres_hist,
    REAL* __restrict__ ring,
    const int* __restrict__ d_row,
    const int* __restrict__ d_sample_idx,
    int row_offset,
    int Nx, int n_sensors, int obs_mode
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sensors) return;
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
            const size_t roff = (size_t)gj * (size_t)Nx + (size_t)xb;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                const REAL w = wy_s * wx[bx] * inv_sqrt_wx[xb + bx];
                v1 += w * F1[roff + bx];
                v2 += w * F2[roff + bx];
            }
        }
        ring[(size_t)row * (size_t)(2 * n_sensors) + (size_t)(2 * k + 0)] = v1;
        ring[(size_t)row * (size_t)(2 * n_sensors) + (size_t)(2 * k + 1)] = v2;
    } else if (obs_mode == 1) {
        REAL vp = (REAL)0.0;
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            const int gj = yb + by;
            const REAL wy_s = wy[by] * inv_sqrt_wy[gj];
            const size_t roff = (size_t)gj * (size_t)Nx + (size_t)xb;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                vp += (wy_s * wx[bx] * inv_sqrt_wx[xb + bx]) * F1[roff + bx];
            }
        }
        if (pres_val != 0 && pres_hist != 0) {
            vp += pres_hist[d_sample_idx[0] + row_offset] * pres_val[k];
        }
        ring[(size_t)row * (size_t)n_sensors + (size_t)k] = vp;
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
            const size_t roff = (size_t)gj * (size_t)Nx + (size_t)xb;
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
        ring[(size_t)row * (size_t)(2 * n_sensors) + (size_t)(2 * k + 0)] = vx;
        ring[(size_t)row * (size_t)(2 * n_sensors) + (size_t)(2 * k + 1)] = vy;
    }
}

__global__ void sample_velocity_blend_kernel(
    const REAL* __restrict__ F1_curr, const REAL* __restrict__ F2_curr,
    const REAL* __restrict__ F1_prev, const REAL* __restrict__ F2_prev,
    REAL c_curr, REAL c_prev,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy,
    const int* __restrict__ sens_xbase,
    const int* __restrict__ sens_ybase,
    const REAL* __restrict__ sens_wx,
    const REAL* __restrict__ sens_wy,
    REAL* __restrict__ ring,
    const int* __restrict__ d_row,
    int row_offset,
    int Nx, int n_sensors
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sensors) return;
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
        const size_t roff = (size_t)gj * (size_t)Nx + (size_t)xb;
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) {
            const REAL w = wy_s * wx[bx] * inv_sqrt_wx[xb + bx];
            const size_t idx = roff + (size_t)bx;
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
    const size_t out_off = (size_t)row * (size_t)(2 * n_sensors) + (size_t)(2 * k);
    ring[out_off + 0] = v1;
    ring[out_off + 1] = v2;
}

__global__ void fluid_collar_save_y0(
    const REAL* __restrict__ P_base, const REAL* __restrict__ W_base,
    REAL* __restrict__ collar_y0, int collar_row, int Nx
) {
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= Nx) return;
    const size_t goff = (size_t)collar_row * (size_t)Nx + (size_t)gi;
    collar_y0[gi] = P_base[goff];
    collar_y0[(size_t)Nx + (size_t)gi] = W_base[goff];
}

__global__ void fluid_collar_prepare(
    REAL* __restrict__ P_base, REAL* __restrict__ W_base,
    const REAL* __restrict__ collar_y0, REAL* __restrict__ collar_y1,
    const REAL* __restrict__ collar_k, REAL* __restrict__ collar_c,
    int collar_row, int Nx
) {
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= Nx) return;
    const size_t n = (size_t)Nx;
    const size_t goff = (size_t)collar_row * n + (size_t)gi;
    collar_y1[gi] = P_base[goff];
    collar_y1[n + (size_t)gi] = W_base[goff];
    P_base[goff] = collar_y0[gi];
    W_base[goff] = collar_y0[n + (size_t)gi];
    #pragma unroll
    for (int comp = 0; comp < 2; ++comp) {
        const REAL k0 = collar_k[(0 * 2 + comp) * n + (size_t)gi];
        const REAL k1 = collar_k[(1 * 2 + comp) * n + (size_t)gi];
        const REAL k2 = collar_k[(2 * 2 + comp) * n + (size_t)gi];
        const REAL k3 = collar_k[(3 * 2 + comp) * n + (size_t)gi];
        collar_c[(0 * 2 + comp) * n + (size_t)gi] = k0;
        collar_c[(1 * 2 + comp) * n + (size_t)gi] = (REAL)(-3.0) * k0 + (REAL)2.0 * (k1 + k2) - k3;
        collar_c[(2 * 2 + comp) * n + (size_t)gi] = (REAL)2.0 * (k0 - k1 - k2 + k3);
    }
}

__global__ void fluid_collar_poly_step(
    REAL* __restrict__ P_base, REAL* __restrict__ W_base,
    REAL* __restrict__ P_out, REAL* __restrict__ W_out,
    REAL* __restrict__ acc_p, REAL* __restrict__ acc_w,
    const REAL* __restrict__ collar_c,
    int collar_row, int Nx, int stage_idx, REAL s_frac, REAL dt_f
) {
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= Nx) return;
    const size_t n = (size_t)Nx;
    const REAL kp = collar_c[0 * n + (size_t)gi]
        + s_frac * (collar_c[2 * n + (size_t)gi] + s_frac * collar_c[4 * n + (size_t)gi]);
    const REAL kw = collar_c[1 * n + (size_t)gi]
        + s_frac * (collar_c[3 * n + (size_t)gi] + s_frac * collar_c[5 * n + (size_t)gi]);
    const size_t goff = (size_t)collar_row * n + (size_t)gi;
    if (stage_idx == 0) {
        acc_p[goff] = kp; acc_w[goff] = kw;
        const REAL h = (REAL)0.5 * dt_f;
        P_out[goff] = P_base[goff] + h * kp;
        W_out[goff] = W_base[goff] + h * kw;
    } else if (stage_idx == 1) {
        acc_p[goff] += (REAL)2.0 * kp; acc_w[goff] += (REAL)2.0 * kw;
        const REAL h = (REAL)0.5 * dt_f;
        P_out[goff] = P_base[goff] + h * kp;
        W_out[goff] = W_base[goff] + h * kw;
    } else if (stage_idx == 2) {
        acc_p[goff] += (REAL)2.0 * kp; acc_w[goff] += (REAL)2.0 * kw;
        P_out[goff] = P_base[goff] + dt_f * kp;
        W_out[goff] = W_base[goff] + dt_f * kw;
    } else {
        const REAL c6 = dt_f / (REAL)6.0;
        P_base[goff] += c6 * (acc_p[goff] + kp);
        W_base[goff] += c6 * (acc_w[goff] + kw);
    }
}

__global__ void fluid_collar_restore(
    REAL* __restrict__ P_base, REAL* __restrict__ W_base,
    const REAL* __restrict__ collar_y1, int collar_row, int Nx
) {
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= Nx) return;
    const size_t goff = (size_t)collar_row * (size_t)Nx + (size_t)gi;
    P_base[goff] = collar_y1[gi];
    W_base[goff] = collar_y1[(size_t)Nx + (size_t)gi];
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
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) {
        const int row = d_row[0] + row_offset + k;
        energy_ring[row * 2 + 0] = 0.0;
        energy_ring[row * 2 + 1] = 0.0;
    }
}
"""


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
