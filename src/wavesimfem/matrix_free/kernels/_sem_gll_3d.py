"""Compiled CUDA C kernels for structured 3D collocated GLL spectral elements (Q1-Q5).

Architecture (verified live on RTX 3060 Ti CC 8.6)
--------------------------------------------------
* **Pure 8-color deterministic node-per-thread batched-cell scatter:**
  ``KC_MAP_3D = {1: 32, 2: 8, 3: 4, 4: 2, 5: 1}`` giving ``256, 216, 256, 250, 216``
  threads/block with **3 shared-memory arrays** (``<= 6.00 KB`` FP64 / ``<= 3.00 KB`` FP32).
* ``__launch_bounds__(BLOCK_SIZE, min_blks)`` on FP64 (``min_blks=3`` for Q4 and
  256-thread ``cell_hetero`` Q1/Q3, ``4`` otherwise) achieves **0 B local spills**
  across ``Q1-Q5`` for global-memory Voigt and heterogeneous isotropic operators.
* ``__constant__`` region Voigt tables capped at ``MAX_CONST_REGIONS = 64``
  (``21.5 KB`` FP64, safely inside CUDA's 64 KB constant limit) with automatic
  global-memory fallback when ``n_solid_regions > 64``.
* Even-``nx`` / even-``nz`` periodic wrap (``PERIODIC_X`` / ``PERIODIC_Z``) keeps pure
  8-color launches race-free with zero atomics and zero extra wrap-color passes.
* ``#if HAS_S_DIR`` applies factored 3-component solid Dirichlet masks ``(free_ux, free_uy, free_uz)``
  directly inside the coalesced 1D nodal updates and operator reads.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from wavesimfem.materials import _gll_1d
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


_SEM_GLL_3D_BODY = r"""
// Helper macro for 21-Voigt stress evaluation from IEEE-176 strains
// Order: 0..5 = (00,01,02,03,04,05), 6..10 = (11,12,13,14,15),
//        11..14 = (22,23,24,25), 15..17 = (33,34,35), 18..19 = (44,45), 20 = (55)
#define APPLY_VOIGT21_ACC(CPTR, WT, E0, E1, E2, E3, E4, E5, S0, S1, S2, S3, S4, S5) \
    do {                                                                             \
        const REAL _c00 = (CPTR)[0],  _c01 = (CPTR)[1],  _c02 = (CPTR)[2];           \
        const REAL _c03 = (CPTR)[3],  _c04 = (CPTR)[4],  _c05 = (CPTR)[5];           \
        const REAL _c11 = (CPTR)[6],  _c12 = (CPTR)[7],  _c13 = (CPTR)[8];           \
        const REAL _c14 = (CPTR)[9],  _c15 = (CPTR)[10];                             \
        const REAL _c22 = (CPTR)[11], _c23 = (CPTR)[12], _c24 = (CPTR)[13];          \
        const REAL _c25 = (CPTR)[14];                                                \
        const REAL _c33 = (CPTR)[15], _c34 = (CPTR)[16], _c35 = (CPTR)[17];          \
        const REAL _c44 = (CPTR)[18], _c45 = (CPTR)[19], _c55 = (CPTR)[20];          \
        (S0) += (WT) * (_c00*(E0) + _c01*(E1) + _c02*(E2) + _c03*(E3) + _c04*(E4) + _c05*(E5)); \
        (S1) += (WT) * (_c01*(E0) + _c11*(E1) + _c12*(E2) + _c13*(E3) + _c14*(E4) + _c15*(E5)); \
        (S2) += (WT) * (_c02*(E0) + _c12*(E1) + _c22*(E2) + _c23*(E3) + _c24*(E4) + _c25*(E5)); \
        (S3) += (WT) * (_c03*(E0) + _c13*(E1) + _c23*(E2) + _c33*(E3) + _c34*(E4) + _c35*(E5)); \
        (S4) += (WT) * (_c04*(E0) + _c14*(E1) + _c24*(E2) + _c34*(E3) + _c44*(E4) + _c45*(E5)); \
        (S5) += (WT) * (_c05*(E0) + _c15*(E1) + _c25*(E2) + _c35*(E3) + _c45*(E4) + _c55*(E5)); \
    } while (0)

#define APPLY_CELL_ISO_ACC(LAM, MU, WT, E0, E1, E2, E3, E4, E5, S0, S1, S2, S3, S4, S5) \
    do {                                                                                 \
        const REAL _tr = (E0) + (E1) + (E2);                                             \
        const REAL _lt = (LAM) * _tr;                                                    \
        const REAL _2m = (REAL)2.0 * (MU);                                               \
        (S0) += (WT) * (_lt + _2m * (E0));                                               \
        (S1) += (WT) * (_lt + _2m * (E1));                                               \
        (S2) += (WT) * (_lt + _2m * (E2));                                               \
        (S3) += (WT) * ((MU) * (E3));                                                    \
        (S4) += (WT) * ((MU) * (E4));                                                    \
        (S5) += (WT) * ((MU) * (E5));                                                    \
    } while (0)

// ---------------------------------------------------------------------------
// 8-Color 3-Shared-Array Collocated GLL 3D Solid Spatial Operator
// ---------------------------------------------------------------------------
// mode == 0: K_s u; mode == 1: non-diagonal D_s v (visco + beta-sponge); mode == 2: fused
__global__ LAUNCH_BOUNDS_OP void sem_gll_3d_solid_op(
    const REAL* __restrict__ U1_in,
    const REAL* __restrict__ U2_in,
    const REAL* __restrict__ U3_in,
    const REAL* __restrict__ V1_in,
    const REAL* __restrict__ V2_in,
    const REAL* __restrict__ V3_in,
    REAL* __restrict__ R1_acc,
    REAL* __restrict__ R2_acc,
    REAL* __restrict__ R3_acc,
    int mode,
    int cx,
    int cz,
    int n_x_c,
    int n_z_c,
    int n_y_c,
    const int* __restrict__ ey_list,
    int Nx,
    int Nz,
    int Ny_s,
    REAL hx,
    REAL hz,
    REAL beta_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const signed char* __restrict__ free_ux,
    const signed char* __restrict__ free_uy,
    const signed char* __restrict__ free_uz,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ gz_node,
    const REAL* __restrict__ s_gy_node,
    const int* __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const int* __restrict__ cell_reg,
    const REAL* __restrict__ cell_D,
    const REAL* __restrict__ cell_Dv,
    const signed char* __restrict__ cell_has_visco
) {
    __shared__ REAL sh0[KC][P1][P1][P1];
    __shared__ REAL sh1[KC][P1][P1][P1];
    __shared__ REAL sh2[KC][P1][P1][P1];

    const int nloc_tot = P1 * P1 * P1;
    const int c = threadIdx.x / nloc_tot;
    const int nloc = threadIdx.x - c * nloc_tot;
    const int iy = nloc / (P1 * P1);
    const int rem = nloc - iy * (P1 * P1);
    const int iz = rem / P1;
    const int ix = rem - iz * P1;

    const int n_cells_c = n_y_c * n_z_c * n_x_c;
    const int cell_id = blockIdx.x * KC + c;
    const int active = (cell_id < n_cells_c);

    int ey = 0, ex = 0, ez = 0, gi = 0, gj = 0, gk = 0, reg_id = 0;
    size_t off = 0;
    REAL hy = (REAL)1.0, inv_hx = (REAL)1.0, inv_hy = (REAL)1.0, inv_hz = (REAL)1.0;
    REAL inv_s = (REAL)0.0;
    REAL m1 = (REAL)1.0, m2 = (REAL)1.0, m3 = (REAL)1.0;
    if (active) {
        const int nzx = n_z_c * n_x_c;
        const int iy_idx = cell_id / nzx;
        const int rem_c = cell_id - iy_idx * nzx;
        const int iz_idx = rem_c / n_x_c;
        const int ix_idx = rem_c - iz_idx * n_x_c;
        ey = ey_list[iy_idx];
        ex = ix_idx * 2 + cx;
        ez = iz_idx * 2 + cz;
#if PERIODIC_X
        gi = ex * DEG + ix;
        if (gi >= Nx) gi -= Nx;
#else
        gi = ex * DEG + ix;
#endif
#if PERIODIC_Z
        gk = ez * DEG + iz;
        if (gk >= Nz) gk -= Nz;
#else
        gk = ez * DEG + iz;
#endif
        gj = cell_node_base[ey] + iy;
        off = ((size_t)gj * (size_t)Nz + (size_t)gk) * (size_t)Nx + (size_t)gi;
        hy = cell_hy[ey];
        inv_hx = (REAL)1.0 / hx;
        inv_hy = (REAL)1.0 / hy;
        inv_hz = (REAL)1.0 / hz;
        inv_s = inv_sqrt_wx[gi] * inv_sqrt_wz[gk] * inv_sqrt_wy_s[gj];
        reg_id = cell_reg[ey];
#if HAS_S_DIR
        m1 = (REAL)(free_uy[gj] & free_uz[gk] & free_ux[gi]);
        m2 = (REAL)(free_uy[(size_t)Ny_s + gj] & free_uz[(size_t)Nz + gk] & free_ux[(size_t)Nx + gi]);
        m3 = (REAL)(free_uy[2 * (size_t)Ny_s + gj] & free_uz[2 * (size_t)Nz + gk] & free_ux[2 * (size_t)Nx + gi]);
#endif
    }

    const REAL w_vol = GLL_W[iy] * GLL_W[iz] * GLL_W[ix] * (hx * hy * hz);
    REAL s0 = (REAL)0.0, s1 = (REAL)0.0, s2 = (REAL)0.0;
    REAL s3 = (REAL)0.0, s4 = (REAL)0.0, s5 = (REAL)0.0;

    if (mode == 0 || mode == 2) {
        if (active) {
            sh0[c][iy][iz][ix] = (U1_in[off] * inv_s) * m1;
            sh1[c][iy][iz][ix] = (U2_in[off] * inv_s) * m2;
            sh2[c][iy][iz][ix] = (U3_in[off] * inv_s) * m3;
        }
        __syncthreads();
        if (active) {
            REAL du1x = (REAL)0.0, du1y = (REAL)0.0, du1z = (REAL)0.0;
            REAL du2x = (REAL)0.0, du2y = (REAL)0.0, du2z = (REAL)0.0;
            REAL du3x = (REAL)0.0, du3y = (REAL)0.0, du3z = (REAL)0.0;
            #pragma unroll
            for (int k = 0; k < P1; ++k) {
                const REAL dx = GLL_D[ix][k];
                du1x += dx * sh0[c][iy][iz][k];
                du2x += dx * sh1[c][iy][iz][k];
                du3x += dx * sh2[c][iy][iz][k];
                const REAL dy = GLL_D[iy][k];
                du1y += dy * sh0[c][k][iz][ix];
                du2y += dy * sh1[c][k][iz][ix];
                du3y += dy * sh2[c][k][iz][ix];
                const REAL dz = GLL_D[iz][k];
                du1z += dz * sh0[c][iy][k][ix];
                du2z += dz * sh1[c][iy][k][ix];
                du3z += dz * sh2[c][iy][k][ix];
            }
            const REAL e0 = du1x * inv_hx;
            const REAL e1 = du2y * inv_hy;
            const REAL e2 = du3z * inv_hz;
            const REAL e3 = du2z * inv_hz + du3y * inv_hy;
            const REAL e4 = du1z * inv_hz + du3x * inv_hx;
            const REAL e5 = du1y * inv_hy + du2x * inv_hx;
#if CELL_HETERO
            const int _nx_tot = PERIODIC_X ? (Nx / DEG) : ((Nx - 1) / DEG);
            const int _nz_tot = PERIODIC_Z ? (Nz / DEG) : ((Nz - 1) / DEG);
            const size_t _c3 = ((size_t)ey * (size_t)_nz_tot + (size_t)ez) * (size_t)_nx_tot + (size_t)ex;
            const REAL _lam = cell_D[_c3 * 2 + 0];
            const REAL _mu = cell_D[_c3 * 2 + 1];
            APPLY_CELL_ISO_ACC(_lam, _mu, w_vol, e0, e1, e2, e3, e4, e5, s0, s1, s2, s3, s4, s5);
#elif USE_CONST_REG
            const REAL* cptr = C_REG[reg_id];
            APPLY_VOIGT21_ACC(cptr, w_vol, e0, e1, e2, e3, e4, e5, s0, s1, s2, s3, s4, s5);
#else
            const REAL* cptr = cell_D + (size_t)ey * 21;
            APPLY_VOIGT21_ACC(cptr, w_vol, e0, e1, e2, e3, e4, e5, s0, s1, s2, s3, s4, s5);
#endif
        }
    }

    if (mode == 1 || mode == 2) {
        if (mode == 2) __syncthreads();
        if (active) {
            sh0[c][iy][iz][ix] = (V1_in[off] * inv_s) * m1;
            sh1[c][iy][iz][ix] = (V2_in[off] * inv_s) * m2;
            sh2[c][iy][iz][ix] = (V3_in[off] * inv_s) * m3;
        }
        __syncthreads();
        if (active) {
#if HAS_S_VISCO
            const int h_visco = (int)cell_has_visco[ey];
#else
            const int h_visco = 0;
#endif
#if HAS_S_BETA_SP
            const REAL g_sp = gx_node[gi] + gz_node[gk] + s_gy_node[gj];
            const int h_bsp = (beta_sp != (REAL)0.0 && g_sp != (REAL)0.0);
#else
            const REAL g_sp = (REAL)0.0;
            const int h_bsp = 0;
#endif
            if (h_visco || h_bsp) {
                REAL dv1x = (REAL)0.0, dv1y = (REAL)0.0, dv1z = (REAL)0.0;
                REAL dv2x = (REAL)0.0, dv2y = (REAL)0.0, dv2z = (REAL)0.0;
                REAL dv3x = (REAL)0.0, dv3y = (REAL)0.0, dv3z = (REAL)0.0;
                #pragma unroll
                for (int k = 0; k < P1; ++k) {
                    const REAL dx = GLL_D[ix][k];
                    dv1x += dx * sh0[c][iy][iz][k];
                    dv2x += dx * sh1[c][iy][iz][k];
                    dv3x += dx * sh2[c][iy][iz][k];
                    const REAL dy = GLL_D[iy][k];
                    dv1y += dy * sh0[c][k][iz][ix];
                    dv2y += dy * sh1[c][k][iz][ix];
                    dv3y += dy * sh2[c][k][iz][ix];
                    const REAL dz = GLL_D[iz][k];
                    dv1z += dz * sh0[c][iy][k][ix];
                    dv2z += dz * sh1[c][iy][k][ix];
                    dv3z += dz * sh2[c][iy][k][ix];
                }
                const REAL e0 = dv1x * inv_hx;
                const REAL e1 = dv2y * inv_hy;
                const REAL e2 = dv3z * inv_hz;
                const REAL e3 = dv2z * inv_hz + dv3y * inv_hy;
                const REAL e4 = dv1z * inv_hz + dv3x * inv_hx;
                const REAL e5 = dv1y * inv_hy + dv2x * inv_hx;
#if HAS_S_VISCO
                if (h_visco) {
#if USE_CONST_REG
                    const REAL* vptr = CV_REG[reg_id];
#else
                    const REAL* vptr = cell_Dv + (size_t)ey * 21;
#endif
                    APPLY_VOIGT21_ACC(vptr, w_vol, e0, e1, e2, e3, e4, e5, s0, s1, s2, s3, s4, s5);
                }
#endif
#if HAS_S_BETA_SP
                if (h_bsp) {
                    const REAL wb = w_vol * beta_sp * g_sp;
#if CELL_HETERO
                    const int _nx_tot = PERIODIC_X ? (Nx / DEG) : ((Nx - 1) / DEG);
                    const int _nz_tot = PERIODIC_Z ? (Nz / DEG) : ((Nz - 1) / DEG);
                    const size_t _c3 = ((size_t)ey * (size_t)_nz_tot + (size_t)ez) * (size_t)_nx_tot + (size_t)ex;
                    const REAL _lam = cell_D[_c3 * 2 + 0];
                    const REAL _mu = cell_D[_c3 * 2 + 1];
                    APPLY_CELL_ISO_ACC(_lam, _mu, wb, e0, e1, e2, e3, e4, e5, s0, s1, s2, s3, s4, s5);
#elif USE_CONST_REG
                    const REAL* cptr = C_REG[reg_id];
                    APPLY_VOIGT21_ACC(cptr, wb, e0, e1, e2, e3, e4, e5, s0, s1, s2, s3, s4, s5);
#else
                    const REAL* cptr = cell_D + (size_t)ey * 21;
                    APPLY_VOIGT21_ACC(cptr, wb, e0, e1, e2, e3, e4, e5, s0, s1, s2, s3, s4, s5);
#endif
                }
#endif
            }
        }
    }

    // 2-pass transpose contraction using only 3 shared arrays (sh0, sh1, sh2)
    __syncthreads();
    if (active) {
        sh0[c][iy][iz][ix] = s0;  // sxx
        sh1[c][iy][iz][ix] = s5;  // sxy
        sh2[c][iy][iz][ix] = s4;  // sxz
    }
    __syncthreads();
    REAL r1 = (REAL)0.0, r2 = (REAL)0.0, r3 = (REAL)0.0;
    if (active) {
        REAL r1x = (REAL)0.0, r1y = (REAL)0.0, r1z = (REAL)0.0;
        REAL r2x = (REAL)0.0, r3x = (REAL)0.0;
        #pragma unroll
        for (int k = 0; k < P1; ++k) {
            const REAL dtx = GLL_D[k][ix];
            r1x += dtx * sh0[c][iy][iz][k];
            r2x += dtx * sh1[c][iy][iz][k];
            r3x += dtx * sh2[c][iy][iz][k];
            r1y += GLL_D[k][iy] * sh1[c][k][iz][ix];
            r1z += GLL_D[k][iz] * sh2[c][iy][k][ix];
        }
        r1 = r1x * inv_hx + r1y * inv_hy + r1z * inv_hz;
        r2 = r2x * inv_hx;
        r3 = r3x * inv_hx;
    }
    __syncthreads();
    if (active) {
        sh0[c][iy][iz][ix] = s1;  // syy
        sh1[c][iy][iz][ix] = s2;  // szz
        sh2[c][iy][iz][ix] = s3;  // syz
    }
    __syncthreads();
    if (active) {
        REAL r2y = (REAL)0.0, r2z = (REAL)0.0;
        REAL r3y = (REAL)0.0, r3z = (REAL)0.0;
        #pragma unroll
        for (int k = 0; k < P1; ++k) {
            const REAL dty = GLL_D[k][iy];
            r2y += dty * sh0[c][k][iz][ix];
            r3y += dty * sh2[c][k][iz][ix];
            const REAL dtz = GLL_D[k][iz];
            r2z += dtz * sh2[c][iy][k][ix];
            r3z += dtz * sh1[c][iy][k][ix];
        }
        r2 += r2y * inv_hy + r2z * inv_hz;
        r3 += r3y * inv_hy + r3z * inv_hz;
        R1_acc[off] += r1;
        R2_acc[off] += r2;
        R3_acc[off] += r3;
    }
}

// ---------------------------------------------------------------------------
// 8-Color 3-Shared-Array Collocated GLL 3D Fluid Spatial Operator
// ---------------------------------------------------------------------------
__global__ LAUNCH_BOUNDS_OP void sem_gll_3d_fluid_op(
    const REAL* __restrict__ P_in,
    const REAL* __restrict__ W_in,
    REAL* __restrict__ R_acc,
    int mode,
    int cx,
    int cz,
    int n_x_c,
    int n_z_c,
    int n_y_c,
    const int* __restrict__ ey_list,
    int Nx,
    int Nz,
    REAL hx,
    REAL hz,
    REAL beta_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ gz_node,
    const REAL* __restrict__ f_gy_node,
    const int* __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_inv_rho
) {
    __shared__ REAL sh0[KC][P1][P1][P1];
    __shared__ REAL sh1[KC][P1][P1][P1];
    __shared__ REAL sh2[KC][P1][P1][P1];

    const int nloc_tot = P1 * P1 * P1;
    const int c = threadIdx.x / nloc_tot;
    const int nloc = threadIdx.x - c * nloc_tot;
    const int iy = nloc / (P1 * P1);
    const int rem = nloc - iy * (P1 * P1);
    const int iz = rem / P1;
    const int ix = rem - iz * P1;

    const int n_cells_c = n_y_c * n_z_c * n_x_c;
    const int cell_id = blockIdx.x * KC + c;
    const int active = (cell_id < n_cells_c);

    int ey = 0, gi = 0, gj = 0, gk = 0;
    size_t off = 0;
    REAL hy = (REAL)1.0, inv_hx = (REAL)1.0, inv_hy = (REAL)1.0, inv_hz = (REAL)1.0;
    REAL inv_rho = (REAL)0.0, inv_s = (REAL)0.0;
    int is_free = 1;
    if (active) {
        const int nzx = n_z_c * n_x_c;
        const int iy_idx = cell_id / nzx;
        const int rem_c = cell_id - iy_idx * nzx;
        const int iz_idx = rem_c / n_x_c;
        const int ix_idx = rem_c - iz_idx * n_x_c;
        ey = ey_list[iy_idx];
        const int ex = ix_idx * 2 + cx;
        const int ez = iz_idx * 2 + cz;
#if PERIODIC_X
        gi = ex * DEG + ix;
        if (gi >= Nx) gi -= Nx;
#else
        gi = ex * DEG + ix;
#endif
#if PERIODIC_Z
        gk = ez * DEG + iz;
        if (gk >= Nz) gk -= Nz;
#else
        gk = ez * DEG + iz;
#endif
        gj = cell_node_base[ey] + iy;
        off = ((size_t)gj * (size_t)Nz + (size_t)gk) * (size_t)Nx + (size_t)gi;
        hy = cell_hy[ey];
        inv_hx = (REAL)1.0 / hx;
        inv_hy = (REAL)1.0 / hy;
        inv_hz = (REAL)1.0 / hz;
        inv_rho = cell_inv_rho[ey];
        inv_s = inv_sqrt_wx[gi] * inv_sqrt_wz[gk] * inv_sqrt_wy_p[gj];
#if HAS_F_DIR
        is_free = (int)free_mask[off];
#endif
    }

    const REAL w_vol = GLL_W[iy] * GLL_W[iz] * GLL_W[ix] * (hx * hy * hz) * inv_rho;
    REAL fx = (REAL)0.0, fy = (REAL)0.0, fz = (REAL)0.0;

    if (mode == 0 || mode == 2) {
        if (active) {
            sh0[c][iy][iz][ix] = is_free ? (P_in[off] * inv_s) : (REAL)0.0;
        }
        __syncthreads();
        if (active) {
            REAL dpx = (REAL)0.0, dpy = (REAL)0.0, dpz = (REAL)0.0;
            #pragma unroll
            for (int k = 0; k < P1; ++k) {
                dpx += GLL_D[ix][k] * sh0[c][iy][iz][k];
                dpy += GLL_D[iy][k] * sh0[c][k][iz][ix];
                dpz += GLL_D[iz][k] * sh0[c][iy][k][ix];
            }
            fx = w_vol * (dpx * inv_hx);
            fy = w_vol * (dpy * inv_hy);
            fz = w_vol * (dpz * inv_hz);
        }
    }

#if HAS_F_BETA_SP
    if ((mode == 1 || mode == 2) && beta_sp != (REAL)0.0) {
        if (mode == 2) __syncthreads();
        if (active) {
            sh0[c][iy][iz][ix] = is_free ? (W_in[off] * inv_s) : (REAL)0.0;
        }
        __syncthreads();
        if (active) {
            const REAL g_sp = gx_node[gi] + gz_node[gk] + f_gy_node[gj];
            if (g_sp != (REAL)0.0) {
                REAL dwx = (REAL)0.0, dwy = (REAL)0.0, dwz = (REAL)0.0;
                #pragma unroll
                for (int k = 0; k < P1; ++k) {
                    dwx += GLL_D[ix][k] * sh0[c][iy][iz][k];
                    dwy += GLL_D[iy][k] * sh0[c][k][iz][ix];
                    dwz += GLL_D[iz][k] * sh0[c][iy][k][ix];
                }
                const REAL wb = w_vol * beta_sp * g_sp;
                fx += wb * (dwx * inv_hx);
                fy += wb * (dwy * inv_hy);
                fz += wb * (dwz * inv_hz);
            }
        }
    }
#endif

    __syncthreads();
    if (active) {
        sh0[c][iy][iz][ix] = fx;
        sh1[c][iy][iz][ix] = fy;
        sh2[c][iy][iz][ix] = fz;
    }
    __syncthreads();
    if (active) {
        REAL rx = (REAL)0.0, ry = (REAL)0.0, rz = (REAL)0.0;
        #pragma unroll
        for (int k = 0; k < P1; ++k) {
            rx += GLL_D[k][ix] * sh0[c][iy][iz][k];
            ry += GLL_D[k][iy] * sh1[c][k][iz][ix];
            rz += GLL_D[k][iz] * sh2[c][iy][k][ix];
        }
        R_acc[off] += rx * inv_hx + ry * inv_hy + rz * inv_hz;
    }
}

// ---------------------------------------------------------------------------
// Coalesced 1D Nodal Update Kernels (RK4, Wave-RK4, RKL2)
// ---------------------------------------------------------------------------
__global__ void sem_gll_3d_rk4_solid_update(
    REAL* __restrict__ U1_base, REAL* __restrict__ U2_base, REAL* __restrict__ U3_base,
    REAL* __restrict__ V1_base, REAL* __restrict__ V2_base, REAL* __restrict__ V3_base,
    const REAL* V1_in, const REAL* V2_in, const REAL* V3_in,
    REAL* __restrict__ R1_acc, REAL* __restrict__ R2_acc, REAL* __restrict__ R3_acc,
    REAL* __restrict__ U1_out, REAL* __restrict__ U2_out, REAL* __restrict__ U3_out,
    REAL* V1_out, REAL* V2_out, REAL* V3_out,
    REAL* __restrict__ acc_u1, REAL* __restrict__ acc_u2, REAL* __restrict__ acc_u3,
    REAL* __restrict__ acc_v1, REAL* __restrict__ acc_v2, REAL* __restrict__ acc_v3,
    const REAL* __restrict__ P_in,
    REAL* __restrict__ A2_iface,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const signed char* __restrict__ free_ux,
    const signed char* __restrict__ free_uy,
    const signed char* __restrict__ free_uz,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ gz_node,
    const REAL* __restrict__ s_gy_node,
    const int* __restrict__ s_iface_frow,
    const int* __restrict__ s_iface_slot,
    const REAL* __restrict__ s_iface_c,
    const REAL* __restrict__ load_u1,
    const REAL* __restrict__ load_u2,
    const REAL* __restrict__ load_u3,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset,
    int stage_idx,
    int src_stride,
    int Nx, int Nz, int Ny_s,
    REAL dt, REAL alpha_sp
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t nzx = (size_t)Nz * (size_t)Nx;
    const size_t total = (size_t)Ny_s * nzx;
    if (idx >= total) return;

    const int gj = (int)(idx / nzx);
    const size_t rem = idx - (size_t)gj * nzx;
    const int gk = (int)(rem / (size_t)Nx);
    const int gi = (int)(rem - (size_t)gk * (size_t)Nx);

    const REAL inv_s = inv_sqrt_wx[gi] * inv_sqrt_wz[gk] * inv_sqrt_wy_s[gj];
    REAL a1 = -R1_acc[idx] * inv_s;
    REAL a2 = -R2_acc[idx] * inv_s;
    REAL a3 = -R3_acc[idx] * inv_s;
    R1_acc[idx] = (REAL)0.0;
    R2_acc[idx] = (REAL)0.0;
    R3_acc[idx] = (REAL)0.0;

    const REAL v1i = V1_in[idx];
    const REAL v2i = V2_in[idx];
    const REAL v3i = V3_in[idx];

    if (alpha_sp != (REAL)0.0) {
        const REAL d_a = alpha_sp * (gx_node[gi] + gz_node[gk] + s_gy_node[gj]);
        if (d_a != (REAL)0.0) {
            a1 -= d_a * v1i;
            a2 -= d_a * v2i;
            a3 -= d_a * v3i;
        }
    }

#if HAS_IFACE
    const int f_row = s_iface_frow[gj];
    if (f_row >= 0 && P_in != 0) {
        const size_t f_off = ((size_t)f_row * (size_t)Nz + (size_t)gk) * (size_t)Nx + (size_t)gi;
        a2 -= s_iface_c[gj] * P_in[f_off];
    }
#endif

    const REAL sf = src_table[((size_t)(d_step[0] + step_offset) * 4 + (size_t)stage_idx) * (size_t)src_stride];
    if (sf != (REAL)0.0) {
        if (load_u1 != 0) a1 += sf * load_u1[idx];
        if (load_u2 != 0) a2 += sf * load_u2[idx];
        if (load_u3 != 0) a3 += sf * load_u3[idx];
    }

#if HAS_S_DIR
    const REAL m1 = (REAL)(free_uy[gj] & free_uz[gk] & free_ux[gi]);
    const REAL m2 = (REAL)(free_uy[(size_t)Ny_s + gj] & free_uz[(size_t)Nz + gk] & free_ux[(size_t)Nx + gi]);
    const REAL m3 = (REAL)(free_uy[2 * (size_t)Ny_s + gj] & free_uz[2 * (size_t)Nz + gk] & free_ux[2 * (size_t)Nx + gi]);
    a1 *= m1;
    a2 *= m2;
    a3 *= m3;
#endif

#if HAS_IFACE
    if (f_row >= 0 && A2_iface != 0) {
        const int slot = s_iface_slot[gj];
        A2_iface[(size_t)slot * nzx + rem] = a2;
    }
#endif

    if (stage_idx == 0) {
        acc_u1[idx] = v1i; acc_u2[idx] = v2i; acc_u3[idx] = v3i;
        acc_v1[idx] = a1;  acc_v2[idx] = a2;  acc_v3[idx] = a3;
        const REAL h = (REAL)0.5 * dt;
        U1_out[idx] = U1_base[idx] + h * v1i;
        U2_out[idx] = U2_base[idx] + h * v2i;
        U3_out[idx] = U3_base[idx] + h * v3i;
        V1_out[idx] = V1_base[idx] + h * a1;
        V2_out[idx] = V2_base[idx] + h * a2;
        V3_out[idx] = V3_base[idx] + h * a3;
    } else if (stage_idx == 1) {
        acc_u1[idx] += (REAL)2.0 * v1i; acc_u2[idx] += (REAL)2.0 * v2i; acc_u3[idx] += (REAL)2.0 * v3i;
        acc_v1[idx] += (REAL)2.0 * a1;  acc_v2[idx] += (REAL)2.0 * a2;  acc_v3[idx] += (REAL)2.0 * a3;
        const REAL h = (REAL)0.5 * dt;
        U1_out[idx] = U1_base[idx] + h * v1i;
        U2_out[idx] = U2_base[idx] + h * v2i;
        U3_out[idx] = U3_base[idx] + h * v3i;
        V1_out[idx] = V1_base[idx] + h * a1;
        V2_out[idx] = V2_base[idx] + h * a2;
        V3_out[idx] = V3_base[idx] + h * a3;
    } else if (stage_idx == 2) {
        acc_u1[idx] += (REAL)2.0 * v1i; acc_u2[idx] += (REAL)2.0 * v2i; acc_u3[idx] += (REAL)2.0 * v3i;
        acc_v1[idx] += (REAL)2.0 * a1;  acc_v2[idx] += (REAL)2.0 * a2;  acc_v3[idx] += (REAL)2.0 * a3;
        U1_out[idx] = U1_base[idx] + dt * v1i;
        U2_out[idx] = U2_base[idx] + dt * v2i;
        U3_out[idx] = U3_base[idx] + dt * v3i;
        V1_out[idx] = V1_base[idx] + dt * a1;
        V2_out[idx] = V2_base[idx] + dt * a2;
        V3_out[idx] = V3_base[idx] + dt * a3;
    } else {
        const REAL c6 = dt / (REAL)6.0;
        U1_base[idx] += c6 * (acc_u1[idx] + v1i);
        U2_base[idx] += c6 * (acc_u2[idx] + v2i);
        U3_base[idx] += c6 * (acc_u3[idx] + v3i);
        V1_base[idx] += c6 * (acc_v1[idx] + a1);
        V2_base[idx] += c6 * (acc_v2[idx] + a2);
        V3_base[idx] += c6 * (acc_v3[idx] + a3);
    }
}

__global__ void sem_gll_3d_rk4_fluid_update(
    REAL* __restrict__ P_base, REAL* __restrict__ W_base, REAL* __restrict__ I_base,
    const REAL* P_in, const REAL* W_in,
    REAL* __restrict__ R_acc,
    REAL* P_out, REAL* W_out,
    REAL* __restrict__ acc_p, REAL* __restrict__ acc_w, REAL* __restrict__ acc_I,
    const REAL* __restrict__ A2_iface,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ gz_node,
    const REAL* __restrict__ f_gy_node,
    const REAL* __restrict__ rad_y_diag,
    const REAL* __restrict__ rad_left_diag,
    const REAL* __restrict__ rad_right_diag,
    const REAL* __restrict__ rad_back_diag,
    const REAL* __restrict__ rad_front_diag,
    const int* __restrict__ f_iface_slot,
    const REAL* __restrict__ f_iface_c,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset,
    int stage_idx,
    int src_stride,
    int Nx, int Nz, int Ny_f,
    REAL dt, REAL alpha_sp
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t nzx = (size_t)Nz * (size_t)Nx;
    const size_t total = (size_t)Ny_f * nzx;
    if (idx >= total) return;

    const int gj = (int)(idx / nzx);
    const size_t rem = idx - (size_t)gj * nzx;
    const int gk = (int)(rem / (size_t)Nx);
    const int gi = (int)(rem - (size_t)gk * (size_t)Nx);

    const REAL r_val = R_acc[idx];
    R_acc[idx] = (REAL)0.0;

#if HAS_F_DIR
    if (!free_mask[idx]) {
        if (stage_idx < 3) {
            P_out[idx] = (REAL)0.0;
            W_out[idx] = (REAL)0.0;
        }
        return;
    }
#endif

    const REAL inv_p = inv_sqrt_wx[gi] * inv_sqrt_wz[gk] * inv_sqrt_wy_p[gj];
    const REAL pi = P_in[idx];
    const REAL wi = W_in[idx];
    REAL ap = -r_val * inv_p;

    REAL d_diag = (alpha_sp != (REAL)0.0) ? (alpha_sp * (gx_node[gi] + gz_node[gk] + f_gy_node[gj])) : (REAL)0.0;
#if HAS_F_RAD
    d_diag += rad_y_diag[gj];
    if (gi == 0) d_diag += rad_left_diag[gj];
    if (gi == Nx - 1) d_diag += rad_right_diag[gj];
    if (gk == 0) d_diag += rad_back_diag[gj];
    if (gk == Nz - 1) d_diag += rad_front_diag[gj];
#endif
    if (d_diag != (REAL)0.0) ap -= d_diag * wi;

#if HAS_IFACE
    const int slot = f_iface_slot[gj];
    if (slot >= 0 && A2_iface != 0) {
        ap += f_iface_c[gj] * A2_iface[(size_t)slot * nzx + rem];
    }
#endif

    const size_t s_off = ((size_t)(d_step[0] + step_offset) * 4 + (size_t)stage_idx) * (size_t)src_stride;
    const REAL s0 = src_table[s_off];
    if (load_p0 != 0 && s0 != (REAL)0.0) ap += s0 * load_p0[idx];
    if (src_stride > 1 && load_dp != 0) {
        const REAL s1 = src_table[s_off + 1];
        if (s1 != (REAL)0.0) ap += s1 * load_dp[idx];
    }

    const int track_I = (I_base != 0 && acc_I != 0);
    if (stage_idx == 0) {
        acc_p[idx] = wi; acc_w[idx] = ap;
        if (track_I) acc_I[idx] = pi;
        const REAL h = (REAL)0.5 * dt;
        P_out[idx] = P_base[idx] + h * wi;
        W_out[idx] = W_base[idx] + h * ap;
    } else if (stage_idx == 1) {
        acc_p[idx] += (REAL)2.0 * wi; acc_w[idx] += (REAL)2.0 * ap;
        if (track_I) acc_I[idx] += (REAL)2.0 * pi;
        const REAL h = (REAL)0.5 * dt;
        P_out[idx] = P_base[idx] + h * wi;
        W_out[idx] = W_base[idx] + h * ap;
    } else if (stage_idx == 2) {
        acc_p[idx] += (REAL)2.0 * wi; acc_w[idx] += (REAL)2.0 * ap;
        if (track_I) acc_I[idx] += (REAL)2.0 * pi;
        P_out[idx] = P_base[idx] + dt * wi;
        W_out[idx] = W_base[idx] + dt * ap;
    } else {
        const REAL c6 = dt / (REAL)6.0;
        P_base[idx] += c6 * (acc_p[idx] + wi);
        W_base[idx] += c6 * (acc_w[idx] + ap);
        if (track_I) I_base[idx] += c6 * (acc_I[idx] + pi);
    }
}

// ---------------------------------------------------------------------------
// Proposition 2 Wave-RK4 & RKL2 Damping Stage Kernels
// ---------------------------------------------------------------------------
__global__ void sem_gll_3d_wave_rk4_solid_update(
    REAL* __restrict__ U1_base, REAL* __restrict__ U2_base, REAL* __restrict__ U3_base,
    REAL* __restrict__ V1_base, REAL* __restrict__ V2_base, REAL* __restrict__ V3_base,
    const REAL* V1_in, const REAL* V2_in, const REAL* V3_in,
    REAL* __restrict__ R1_acc, REAL* __restrict__ R2_acc, REAL* __restrict__ R3_acc,
    REAL* __restrict__ U1_out, REAL* __restrict__ U2_out, REAL* __restrict__ U3_out,
    REAL* V1_out, REAL* V2_out, REAL* V3_out,
    REAL* __restrict__ acc_u1, REAL* __restrict__ acc_u2, REAL* __restrict__ acc_u3,
    REAL* __restrict__ acc_v1, REAL* __restrict__ acc_v2, REAL* __restrict__ acc_v3,
    const REAL* __restrict__ P_in,
    REAL* __restrict__ V2_iface,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const signed char* __restrict__ free_ux,
    const signed char* __restrict__ free_uy,
    const signed char* __restrict__ free_uz,
    const int* __restrict__ s_iface_frow,
    const int* __restrict__ s_iface_slot,
    const REAL* __restrict__ s_iface_c,
    const REAL* __restrict__ load_u1,
    const REAL* __restrict__ load_u2,
    const REAL* __restrict__ load_u3,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset,
    int stage_idx,
    int src_stride,
    int Nx, int Nz, int Ny_s,
    REAL dt
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t nzx = (size_t)Nz * (size_t)Nx;
    const size_t total = (size_t)Ny_s * nzx;
    if (idx >= total) return;

    const int gj = (int)(idx / nzx);
    const size_t rem = idx - (size_t)gj * nzx;
    const int gk = (int)(rem / (size_t)Nx);
    const int gi = (int)(rem - (size_t)gk * (size_t)Nx);

    const REAL inv_s = inv_sqrt_wx[gi] * inv_sqrt_wz[gk] * inv_sqrt_wy_s[gj];
    REAL a1 = -R1_acc[idx] * inv_s;
    REAL a2 = -R2_acc[idx] * inv_s;
    REAL a3 = -R3_acc[idx] * inv_s;
    R1_acc[idx] = (REAL)0.0;
    R2_acc[idx] = (REAL)0.0;
    R3_acc[idx] = (REAL)0.0;

    const REAL v1i = V1_in[idx];
    const REAL v2i = V2_in[idx];
    const REAL v3i = V3_in[idx];

#if HAS_IFACE
    const int f_row = s_iface_frow[gj];
    if (f_row >= 0) {
        if (V2_iface != 0) {
            V2_iface[(size_t)s_iface_slot[gj] * nzx + rem] = v2i;
        }
        if (P_in != 0) {
            const size_t f_off = ((size_t)f_row * (size_t)Nz + (size_t)gk) * (size_t)Nx + (size_t)gi;
            a2 -= s_iface_c[gj] * P_in[f_off];
        }
    }
#endif

    const REAL sf = src_table[((size_t)(d_step[0] + step_offset) * 4 + (size_t)stage_idx) * (size_t)src_stride];
    if (sf != (REAL)0.0) {
        if (load_u1 != 0) a1 += sf * load_u1[idx];
        if (load_u2 != 0) a2 += sf * load_u2[idx];
        if (load_u3 != 0) a3 += sf * load_u3[idx];
    }

#if HAS_S_DIR
    const REAL m1 = (REAL)(free_uy[gj] & free_uz[gk] & free_ux[gi]);
    const REAL m2 = (REAL)(free_uy[(size_t)Ny_s + gj] & free_uz[(size_t)Nz + gk] & free_ux[(size_t)Nx + gi]);
    const REAL m3 = (REAL)(free_uy[2 * (size_t)Ny_s + gj] & free_uz[2 * (size_t)Nz + gk] & free_ux[2 * (size_t)Nx + gi]);
    a1 *= m1;
    a2 *= m2;
    a3 *= m3;
#endif

    if (stage_idx == 0) {
        acc_u1[idx] = v1i; acc_u2[idx] = v2i; acc_u3[idx] = v3i;
        acc_v1[idx] = a1;  acc_v2[idx] = a2;  acc_v3[idx] = a3;
        const REAL h = (REAL)0.5 * dt;
        U1_out[idx] = U1_base[idx] + h * v1i;
        U2_out[idx] = U2_base[idx] + h * v2i;
        U3_out[idx] = U3_base[idx] + h * v3i;
        V1_out[idx] = V1_base[idx] + h * a1;
        V2_out[idx] = V2_base[idx] + h * a2;
        V3_out[idx] = V3_base[idx] + h * a3;
    } else if (stage_idx == 1) {
        acc_u1[idx] += (REAL)2.0 * v1i; acc_u2[idx] += (REAL)2.0 * v2i; acc_u3[idx] += (REAL)2.0 * v3i;
        acc_v1[idx] += (REAL)2.0 * a1;  acc_v2[idx] += (REAL)2.0 * a2;  acc_v3[idx] += (REAL)2.0 * a3;
        const REAL h = (REAL)0.5 * dt;
        U1_out[idx] = U1_base[idx] + h * v1i;
        U2_out[idx] = U2_base[idx] + h * v2i;
        U3_out[idx] = U3_base[idx] + h * v3i;
        V1_out[idx] = V1_base[idx] + h * a1;
        V2_out[idx] = V2_base[idx] + h * a2;
        V3_out[idx] = V3_base[idx] + h * a3;
    } else if (stage_idx == 2) {
        acc_u1[idx] += (REAL)2.0 * v1i; acc_u2[idx] += (REAL)2.0 * v2i; acc_u3[idx] += (REAL)2.0 * v3i;
        acc_v1[idx] += (REAL)2.0 * a1;  acc_v2[idx] += (REAL)2.0 * a2;  acc_v3[idx] += (REAL)2.0 * a3;
        U1_out[idx] = U1_base[idx] + dt * v1i;
        U2_out[idx] = U2_base[idx] + dt * v2i;
        U3_out[idx] = U3_base[idx] + dt * v3i;
        V1_out[idx] = V1_base[idx] + dt * a1;
        V2_out[idx] = V2_base[idx] + dt * a2;
        V3_out[idx] = V3_base[idx] + dt * a3;
    } else {
        const REAL c6 = dt / (REAL)6.0;
        U1_base[idx] += c6 * (acc_u1[idx] + v1i);
        U2_base[idx] += c6 * (acc_u2[idx] + v2i);
        U3_base[idx] += c6 * (acc_u3[idx] + v3i);
        V1_base[idx] += c6 * (acc_v1[idx] + a1);
        V2_base[idx] += c6 * (acc_v2[idx] + a2);
        V3_base[idx] += c6 * (acc_v3[idx] + a3);
    }
}

__global__ void sem_gll_3d_wave_rk4_fluid_update(
    REAL* __restrict__ Z_base, REAL* __restrict__ P_base,
    const REAL* P_in,
    REAL* __restrict__ R_acc,
    REAL* __restrict__ Z_out, REAL* P_out,
    REAL* __restrict__ acc_z, REAL* __restrict__ acc_p,
    const REAL* __restrict__ V2_iface,
    const REAL* __restrict__ h0_vec,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const int* __restrict__ f_iface_slot,
    const REAL* __restrict__ f_iface_c,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset,
    int stage_idx,
    int src_stride,
    int Nx, int Nz, int Ny_f,
    REAL dt
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t nzx = (size_t)Nz * (size_t)Nx;
    const size_t total = (size_t)Ny_f * nzx;
    if (idx >= total) return;

    const int gj = (int)(idx / nzx);
    const size_t rem = idx - (size_t)gj * nzx;
    const int gk = (int)(rem / (size_t)Nx);
    const int gi = (int)(rem - (size_t)gk * (size_t)Nx);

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

    const REAL inv_p = inv_sqrt_wx[gi] * inv_sqrt_wz[gk] * inv_sqrt_wy_p[gj];
    const REAL pi = P_in[idx];
    REAL dp = -r_val * inv_p;

#if HAS_IFACE
    const int slot = f_iface_slot[gj];
    if (slot >= 0 && V2_iface != 0) {
        dp += f_iface_c[gj] * V2_iface[(size_t)slot * nzx + rem];
    }
#endif
    if (h0_vec != 0) dp += h0_vec[idx];

    const size_t s_off = ((size_t)(d_step[0] + step_offset) * 4 + (size_t)stage_idx) * (size_t)src_stride;
    if (src_stride >= 2 && load_p0 != 0) {
        const REAL s_ig = src_table[s_off + 1];
        if (s_ig != (REAL)0.0) dp += s_ig * load_p0[idx];
    }
    if (src_stride >= 3 && load_dp != 0) {
        const REAL s_dp = src_table[s_off + 2];
        if (s_dp != (REAL)0.0) dp += s_dp * load_dp[idx];
    }

    if (stage_idx == 0) {
        acc_z[idx] = pi; acc_p[idx] = dp;
        const REAL h = (REAL)0.5 * dt;
        Z_out[idx] = Z_base[idx] + h * pi;
        P_out[idx] = P_base[idx] + h * dp;
    } else if (stage_idx == 1) {
        acc_z[idx] += (REAL)2.0 * pi; acc_p[idx] += (REAL)2.0 * dp;
        const REAL h = (REAL)0.5 * dt;
        Z_out[idx] = Z_base[idx] + h * pi;
        P_out[idx] = P_base[idx] + h * dp;
    } else if (stage_idx == 2) {
        acc_z[idx] += (REAL)2.0 * pi; acc_p[idx] += (REAL)2.0 * dp;
        Z_out[idx] = Z_base[idx] + dt * pi;
        P_out[idx] = P_base[idx] + dt * dp;
    } else {
        const REAL c6 = dt / (REAL)6.0;
        Z_base[idx] += c6 * (acc_z[idx] + pi);
        P_base[idx] += c6 * (acc_p[idx] + dp);
    }
}

__global__ void sem_gll_3d_rkl2_solid_stage(
    const REAL* Y1_0, const REAL* Y2_0, const REAL* Y3_0,
    const REAL* __restrict__ Y1_m1, const REAL* __restrict__ Y2_m1, const REAL* __restrict__ Y3_m1,
    const REAL* __restrict__ Y1_m2, const REAL* __restrict__ Y2_m2, const REAL* __restrict__ Y3_m2,
    REAL* __restrict__ L1_0, REAL* __restrict__ L2_0, REAL* __restrict__ L3_0,
    REAL* __restrict__ R1_acc, REAL* __restrict__ R2_acc, REAL* __restrict__ R3_acc,
    REAL* Y1_out, REAL* Y2_out, REAL* Y3_out,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const signed char* __restrict__ free_ux,
    const signed char* __restrict__ free_uy,
    const signed char* __restrict__ free_uz,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ gz_node,
    const REAL* __restrict__ s_gy_node,
    int Nx, int Nz, int Ny_s,
    int is_first_stage,
    REAL alpha_sp,
    REAL mj, REAL nj, REAL cy0, REAL cl, REAL cl0
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t nzx = (size_t)Nz * (size_t)Nx;
    const size_t total = (size_t)Ny_s * nzx;
    if (idx >= total) return;

    const int gj = (int)(idx / nzx);
    const size_t rem = idx - (size_t)gj * nzx;
    const int gk = (int)(rem / (size_t)Nx);
    const int gi = (int)(rem - (size_t)gk * (size_t)Nx);

    const REAL inv_s = inv_sqrt_wx[gi] * inv_sqrt_wz[gk] * inv_sqrt_wy_s[gj];
    REAL l1 = -R1_acc[idx] * inv_s;
    REAL l2 = -R2_acc[idx] * inv_s;
    REAL l3 = -R3_acc[idx] * inv_s;
    R1_acc[idx] = (REAL)0.0;
    R2_acc[idx] = (REAL)0.0;
    R3_acc[idx] = (REAL)0.0;

    const REAL y1c = is_first_stage ? Y1_0[idx] : Y1_m1[idx];
    const REAL y2c = is_first_stage ? Y2_0[idx] : Y2_m1[idx];
    const REAL y3c = is_first_stage ? Y3_0[idx] : Y3_m1[idx];
    if (alpha_sp != (REAL)0.0) {
        const REAL d_a = alpha_sp * (gx_node[gi] + gz_node[gk] + s_gy_node[gj]);
        if (d_a != (REAL)0.0) {
            l1 -= d_a * y1c;
            l2 -= d_a * y2c;
            l3 -= d_a * y3c;
        }
    }
#if HAS_S_DIR
    const REAL m1 = (REAL)(free_uy[gj] & free_uz[gk] & free_ux[gi]);
    const REAL m2 = (REAL)(free_uy[(size_t)Ny_s + gj] & free_uz[(size_t)Nz + gk] & free_ux[(size_t)Nx + gi]);
    const REAL m3 = (REAL)(free_uy[2 * (size_t)Ny_s + gj] & free_uz[2 * (size_t)Nz + gk] & free_ux[2 * (size_t)Nx + gi]);
    l1 *= m1; l2 *= m2; l3 *= m3;
#endif
    if (is_first_stage) {
        L1_0[idx] = l1; L2_0[idx] = l2; L3_0[idx] = l3;
        Y1_out[idx] = y1c + cl * l1;
        Y2_out[idx] = y2c + cl * l2;
        Y3_out[idx] = y3c + cl * l3;
    } else {
        Y1_out[idx] = mj * y1c + nj * Y1_m2[idx] + cy0 * Y1_0[idx] + cl * l1 + cl0 * L1_0[idx];
        Y2_out[idx] = mj * y2c + nj * Y2_m2[idx] + cy0 * Y2_0[idx] + cl * l2 + cl0 * L2_0[idx];
        Y3_out[idx] = mj * y3c + nj * Y3_m2[idx] + cy0 * Y3_0[idx] + cl * l3 + cl0 * L3_0[idx];
    }
}

__global__ void sem_gll_3d_rkl2_fluid_stage(
    const REAL* Y_0,
    const REAL* __restrict__ Y_m1,
    const REAL* __restrict__ Y_m2,
    REAL* __restrict__ L_0,
    REAL* __restrict__ R_acc,
    REAL* Y_out,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ gz_node,
    const REAL* __restrict__ f_gy_node,
    const REAL* __restrict__ rad_y_diag,
    const REAL* __restrict__ rad_left_diag,
    const REAL* __restrict__ rad_right_diag,
    const REAL* __restrict__ rad_back_diag,
    const REAL* __restrict__ rad_front_diag,
    int Nx, int Nz, int Ny_f,
    int is_first_stage,
    REAL alpha_sp,
    REAL mj, REAL nj, REAL cy0, REAL cl, REAL cl0
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t nzx = (size_t)Nz * (size_t)Nx;
    const size_t total = (size_t)Ny_f * nzx;
    if (idx >= total) return;

    const int gj = (int)(idx / nzx);
    const size_t rem = idx - (size_t)gj * nzx;
    const int gk = (int)(rem / (size_t)Nx);
    const int gi = (int)(rem - (size_t)gk * (size_t)Nx);

    const REAL r_val = R_acc[idx];
    R_acc[idx] = (REAL)0.0;
#if HAS_F_DIR
    if (!free_mask[idx]) {
        if (is_first_stage) L_0[idx] = (REAL)0.0;
        Y_out[idx] = (REAL)0.0;
        return;
    }
#endif
    const REAL inv_p = inv_sqrt_wx[gi] * inv_sqrt_wz[gk] * inv_sqrt_wy_p[gj];
    const REAL yc = is_first_stage ? Y_0[idx] : Y_m1[idx];
    REAL lp = -r_val * inv_p;
    REAL d_diag = (alpha_sp != (REAL)0.0) ? (alpha_sp * (gx_node[gi] + gz_node[gk] + f_gy_node[gj])) : (REAL)0.0;
#if HAS_F_RAD
    d_diag += rad_y_diag[gj];
    if (gi == 0) d_diag += rad_left_diag[gj];
    if (gi == Nx - 1) d_diag += rad_right_diag[gj];
    if (gk == 0) d_diag += rad_back_diag[gj];
    if (gk == Nz - 1) d_diag += rad_front_diag[gj];
#endif
    if (d_diag != (REAL)0.0) lp -= d_diag * yc;

    if (is_first_stage) {
        L_0[idx] = lp;
        Y_out[idx] = yc + cl * lp;
    } else {
        Y_out[idx] = mj * yc + nj * Y_m2[idx] + cy0 * Y_0[idx] + cl * lp + cl0 * L_0[idx];
    }
}

// ---------------------------------------------------------------------------
// 3D Fluid Energy Accumulator & 3D Sensor Sampler & Counter Helpers
// ---------------------------------------------------------------------------
__global__ void sem_gll_3d_fluid_energy_kernel(
    const REAL* __restrict__ P_in,
    const REAL* __restrict__ I_in,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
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
    int Nx, int Nz, int nx, int nz, int ny_f_cells,
    REAL hx, REAL hz
) {
    __shared__ REAL sh_i[KC][P1][P1][P1];
    __shared__ double sh_ep[256];
    __shared__ double sh_ek[256];

    const int tid = threadIdx.x;
    const int nloc_tot = P1 * P1 * P1;
    const int c = tid / nloc_tot;
    const int nloc = tid - c * nloc_tot;
    const int iy = nloc / (P1 * P1);
    const int rem = nloc - iy * (P1 * P1);
    const int iz = rem / P1;
    const int ix = rem - iz * P1;

    const int total_cells = ny_f_cells * nz * nx;
    const int cell_id = blockIdx.x * KC + c;
    const int active = (cell_id < total_cells);

    const int sidx = (pres_field != 0 && (pres_g_hist != 0 || pres_I_hist != 0))
        ? (d_sample_idx[0] + row_offset) : 0;
    const REAL g_val = (pres_field != 0 && pres_g_hist != 0) ? pres_g_hist[sidx] : (REAL)0.0;
    const REAL i_val = (pres_field != 0 && pres_I_hist != 0) ? pres_I_hist[sidx] : (REAL)0.0;

    double ep = 0.0, ek = 0.0;
    double hy_d = 1.0, inv_rho_d = 0.0;
    const double w3 = (double)GLL_W[iy] * (double)GLL_W[iz] * (double)GLL_W[ix];

    if (active) {
        const int ey = cell_id / (nz * nx);
        const int rem_c = cell_id - ey * (nz * nx);
        const int ez = rem_c / nx;
        const int ex = rem_c - ez * nx;
#if PERIODIC_X
        int gi = ex * DEG + ix;
        if (gi >= Nx) gi -= Nx;
#else
        const int gi = ex * DEG + ix;
#endif
#if PERIODIC_Z
        int gk = ez * DEG + iz;
        if (gk >= Nz) gk -= Nz;
#else
        const int gk = ez * DEG + iz;
#endif
        const int gj = cell_node_base[ey] + iy;
        const size_t off = ((size_t)gj * (size_t)Nz + (size_t)gk) * (size_t)Nx + (size_t)gi;
        const REAL inv_s = inv_sqrt_wx[gi] * inv_sqrt_wz[gk] * inv_sqrt_wy_p[gj];
        REAL pv = P_in[off] * inv_s;
        REAL iv = I_in[off] * inv_s;
        if (pres_field != 0) {
            const REAL pd = pres_field[off];
            pv += g_val * pd;
            iv += i_val * pd;
        }
        sh_i[c][iy][iz][ix] = iv;
        hy_d = (double)cell_hy[ey];
        inv_rho_d = (double)cell_inv_rho[ey];
        const double vol = (double)hx * hy_d * (double)hz;
        ep = 0.5 * (double)cell_inv_K[ey] * vol * w3 * (double)pv * (double)pv;
    }
    __syncthreads();
    if (active) {
        REAL dix = (REAL)0.0, diy = (REAL)0.0, diz = (REAL)0.0;
        #pragma unroll
        for (int k = 0; k < P1; ++k) {
            dix += GLL_D[ix][k] * sh_i[c][iy][iz][k];
            diy += GLL_D[iy][k] * sh_i[c][k][iz][ix];
            diz += GLL_D[iz][k] * sh_i[c][iy][k][ix];
        }
        const double gx = (double)dix / (double)hx;
        const double gy = (double)diy / hy_d;
        const double gz = (double)diz / (double)hz;
        const double vol = (double)hx * hy_d * (double)hz;
        ek = 0.5 * inv_rho_d * vol * w3 * (gx * gx + gy * gy + gz * gz);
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

__global__ void sample_sensors_3d_kernel(
    const REAL* __restrict__ F1,
    const REAL* __restrict__ F2,
    const REAL* __restrict__ F3,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
    const REAL* __restrict__ inv_sqrt_wy,
    const int* __restrict__ sens_xbase,
    const int* __restrict__ sens_ybase,
    const int* __restrict__ sens_zbase,
    const REAL* __restrict__ sens_wx,
    const REAL* __restrict__ sens_wy,
    const REAL* __restrict__ sens_wz,
    const REAL* __restrict__ sens_dwx,
    const REAL* __restrict__ sens_dwy,
    const REAL* __restrict__ sens_dwz,
    const REAL* __restrict__ pres_val,
    const REAL* __restrict__ pres_grad_x,
    const REAL* __restrict__ pres_grad_y,
    const REAL* __restrict__ pres_grad_z,
    const REAL* __restrict__ pres_hist,
    REAL* __restrict__ ring,
    const int* __restrict__ d_row,
    const int* __restrict__ d_sample_idx,
    int row_offset,
    int Nx, int Nz, int n_sensors, int obs_mode
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sensors) return;
    const int xb = sens_xbase[k];
    const int yb = sens_ybase[k];
    const int zb = sens_zbase[k];
    const int row = d_row[0] + row_offset;
    const REAL* wx = sens_wx + k * P1;
    const REAL* wy = sens_wy + k * P1;
    const REAL* wz = sens_wz + k * P1;

    if (obs_mode == 0) {
        REAL v1 = (REAL)0.0, v2 = (REAL)0.0, v3 = (REAL)0.0;
        for (int by = 0; by < P1; ++by) {
            const int gj = yb + by;
            const REAL wy_s = wy[by] * inv_sqrt_wy[gj];
            const size_t yoff = (size_t)gj * (size_t)Nz;
            for (int bz = 0; bz < P1; ++bz) {
                int gk = zb + bz;
#if PERIODIC_Z
                if (gk >= Nz) gk -= Nz;
#endif
                const REAL wyz_s = wy_s * wz[bz] * inv_sqrt_wz[gk];
                const size_t zyoff = (yoff + (size_t)gk) * (size_t)Nx;
                #pragma unroll
                for (int bx = 0; bx < P1; ++bx) {
                    int gi = xb + bx;
#if PERIODIC_X
                    if (gi >= Nx) gi -= Nx;
#endif
                    const REAL wt = wyz_s * wx[bx] * inv_sqrt_wx[gi];
                    const size_t idx = zyoff + (size_t)gi;
                    v1 += wt * F1[idx];
                    v2 += wt * F2[idx];
                    v3 += wt * F3[idx];
                }
            }
        }
        const size_t base = (size_t)row * (3 * (size_t)n_sensors) + 3 * (size_t)k;
        ring[base + 0] = v1;
        ring[base + 1] = v2;
        ring[base + 2] = v3;
    } else if (obs_mode == 1) {
        REAL vp = (REAL)0.0;
        for (int by = 0; by < P1; ++by) {
            const int gj = yb + by;
            const REAL wy_s = wy[by] * inv_sqrt_wy[gj];
            const size_t yoff = (size_t)gj * (size_t)Nz;
            for (int bz = 0; bz < P1; ++bz) {
                int gk = zb + bz;
#if PERIODIC_Z
                if (gk >= Nz) gk -= Nz;
#endif
                const REAL wyz_s = wy_s * wz[bz] * inv_sqrt_wz[gk];
                const size_t zyoff = (yoff + (size_t)gk) * (size_t)Nx;
                #pragma unroll
                for (int bx = 0; bx < P1; ++bx) {
                    int gi = xb + bx;
#if PERIODIC_X
                    if (gi >= Nx) gi -= Nx;
#endif
                    vp += (wyz_s * wx[bx] * inv_sqrt_wx[gi]) * F1[zyoff + (size_t)gi];
                }
            }
        }
        if (pres_val != 0 && pres_hist != 0) {
            vp += pres_hist[d_sample_idx[0] + row_offset] * pres_val[k];
        }
        ring[(size_t)row * (size_t)n_sensors + (size_t)k] = vp;
    } else {
        const REAL* dwx = sens_dwx + k * P1;
        const REAL* dwy = sens_dwy + k * P1;
        const REAL* dwz = sens_dwz + k * P1;
        REAL vx = (REAL)0.0, vy = (REAL)0.0, vz = (REAL)0.0;
        for (int by = 0; by < P1; ++by) {
            const int gj = yb + by;
            const REAL inv_y = inv_sqrt_wy[gj];
            const REAL wyb = wy[by] * inv_y;
            const REAL dwyb = dwy[by] * inv_y;
            const size_t yoff = (size_t)gj * (size_t)Nz;
            for (int bz = 0; bz < P1; ++bz) {
                int gk = zb + bz;
#if PERIODIC_Z
                if (gk >= Nz) gk -= Nz;
#endif
                const REAL inv_z = inv_sqrt_wz[gk];
                const REAL wzb = wz[bz] * inv_z;
                const REAL dwzb = dwz[bz] * inv_z;
                const size_t zyoff = (yoff + (size_t)gk) * (size_t)Nx;
                #pragma unroll
                for (int bx = 0; bx < P1; ++bx) {
                    int gi = xb + bx;
#if PERIODIC_X
                    if (gi >= Nx) gi -= Nx;
#endif
                    const REAL val = F1[zyoff + (size_t)gi] * inv_sqrt_wx[gi];
                    vx += (wyb * wzb * dwx[bx]) * val;
                    vy += (dwyb * wzb * wx[bx]) * val;
                    vz += (wyb * dwzb * wx[bx]) * val;
                }
            }
        }
        if (pres_grad_x != 0 && pres_hist != 0) {
            const REAL gI = pres_hist[d_sample_idx[0] + row_offset];
            vx += gI * pres_grad_x[k];
            vy += gI * pres_grad_y[k];
            vz += gI * pres_grad_z[k];
        }
        const size_t base = (size_t)row * (3 * (size_t)n_sensors) + 3 * (size_t)k;
        ring[base + 0] = vx;
        ring[base + 1] = vy;
        ring[base + 2] = vz;
    }
}

__global__ void bump_counters_3d_kernel(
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

__global__ void zero_energy_row_3d_kernel(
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

// ---------------------------------------------------------------------------
// 3D Central-Difference (Leapfrog) Nodal Update & Velocity Sync Kernels
// ---------------------------------------------------------------------------
__global__ void sem_gll_3d_cd2_solid_update(
    REAL* __restrict__ U1, REAL* __restrict__ U2, REAL* __restrict__ U3,
    REAL* __restrict__ V1, REAL* __restrict__ V2, REAL* __restrict__ V3,
    REAL* __restrict__ V1_prev, REAL* __restrict__ V2_prev, REAL* __restrict__ V3_prev,
    REAL* __restrict__ R1_acc, REAL* __restrict__ R2_acc, REAL* __restrict__ R3_acc,
    const REAL* __restrict__ P_in,
    REAL* __restrict__ A2_iface,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const signed char* __restrict__ free_ux,
    const signed char* __restrict__ free_uy,
    const signed char* __restrict__ free_uz,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ gz_node,
    const REAL* __restrict__ s_gy_node,
    const int* __restrict__ s_iface_frow,
    const int* __restrict__ s_iface_slot,
    const REAL* __restrict__ s_iface_c,
    const REAL* __restrict__ load_u1,
    const REAL* __restrict__ load_u2,
    const REAL* __restrict__ load_u3,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset,
    int src_stride,
    int Nx, int Nz, int Ny_s,
    REAL dt, REAL dt_v, REAL alpha_sp
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t nzx = (size_t)Nz * (size_t)Nx;
    const size_t total = (size_t)Ny_s * nzx;
    if (idx >= total) return;

    const int gj = (int)(idx / nzx);
    const size_t rem = idx - (size_t)gj * nzx;
    const int gk = (int)(rem / (size_t)Nx);
    const int gi = (int)(rem - (size_t)gk * (size_t)Nx);

    const REAL inv_s = inv_sqrt_wx[gi] * inv_sqrt_wz[gk] * inv_sqrt_wy_s[gj];
    REAL a1 = -R1_acc[idx] * inv_s;
    REAL a2 = -R2_acc[idx] * inv_s;
    REAL a3 = -R3_acc[idx] * inv_s;
    R1_acc[idx] = (REAL)0.0;
    R2_acc[idx] = (REAL)0.0;
    R3_acc[idx] = (REAL)0.0;

    const REAL v1i = V1[idx];
    const REAL v2i = V2[idx];
    const REAL v3i = V3[idx];

    if (alpha_sp != (REAL)0.0) {
        const REAL d_a = alpha_sp * (gx_node[gi] + gz_node[gk] + s_gy_node[gj]);
        if (d_a != (REAL)0.0) {
            a1 -= d_a * v1i;
            a2 -= d_a * v2i;
            a3 -= d_a * v3i;
        }
    }

#if HAS_IFACE
    const int f_row = s_iface_frow[gj];
    if (f_row >= 0 && P_in != 0) {
        const size_t f_off = ((size_t)f_row * (size_t)Nz + (size_t)gk) * (size_t)Nx + (size_t)gi;
        a2 -= s_iface_c[gj] * P_in[f_off];
    }
#endif

    const REAL sf = src_table[(size_t)(d_step[0] + step_offset) * (size_t)src_stride];
    if (sf != (REAL)0.0) {
        if (load_u1 != 0) a1 += sf * load_u1[idx];
        if (load_u2 != 0) a2 += sf * load_u2[idx];
        if (load_u3 != 0) a3 += sf * load_u3[idx];
    }

#if HAS_S_DIR
    const REAL m1 = (REAL)(free_uy[gj] & free_uz[gk] & free_ux[gi]);
    const REAL m2 = (REAL)(free_uy[(size_t)Ny_s + gj] & free_uz[(size_t)Nz + gk] & free_ux[(size_t)Nx + gi]);
    const REAL m3 = (REAL)(free_uy[2 * (size_t)Ny_s + gj] & free_uz[2 * (size_t)Nz + gk] & free_ux[2 * (size_t)Nx + gi]);
    a1 *= m1;
    a2 *= m2;
    a3 *= m3;
#endif

#if HAS_IFACE
    if (f_row >= 0 && A2_iface != 0) {
        A2_iface[(size_t)s_iface_slot[gj] * nzx + rem] = a2;
    }
#endif

    if (V1_prev != 0) {
        V1_prev[idx] = v1i;
        V2_prev[idx] = v2i;
        V3_prev[idx] = v3i;
    }
    const REAL v1n = v1i + dt_v * a1;
    const REAL v2n = v2i + dt_v * a2;
    const REAL v3n = v3i + dt_v * a3;
    V1[idx] = v1n;
    V2[idx] = v2n;
    V3[idx] = v3n;
    U1[idx] += dt * v1n;
    U2[idx] += dt * v2n;
    U3[idx] += dt * v3n;
}

__global__ void sem_gll_3d_cd2_fluid_update(
    REAL* __restrict__ P, REAL* __restrict__ W, REAL* __restrict__ P_int,
    REAL* __restrict__ R_acc,
    const REAL* __restrict__ A2_iface,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ gz_node,
    const REAL* __restrict__ f_gy_node,
    const REAL* __restrict__ rad_y_diag,
    const REAL* __restrict__ rad_left_diag,
    const REAL* __restrict__ rad_right_diag,
    const REAL* __restrict__ rad_back_diag,
    const REAL* __restrict__ rad_front_diag,
    const int* __restrict__ f_iface_slot,
    const REAL* __restrict__ f_iface_c,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset,
    int src_stride,
    int Nx, int Nz, int Ny_f,
    REAL dt, REAL dt_v, REAL alpha_sp
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t nzx = (size_t)Nz * (size_t)Nx;
    const size_t total = (size_t)Ny_f * nzx;
    if (idx >= total) return;

    const int gj = (int)(idx / nzx);
    const size_t rem = idx - (size_t)gj * nzx;
    const int gk = (int)(rem / (size_t)Nx);
    const int gi = (int)(rem - (size_t)gk * (size_t)Nx);

    const REAL r_val = R_acc[idx];
    R_acc[idx] = (REAL)0.0;

#if HAS_F_DIR
    if (!free_mask[idx]) return;
#endif

    const REAL inv_p = inv_sqrt_wx[gi] * inv_sqrt_wz[gk] * inv_sqrt_wy_p[gj];
    const REAL p_old = P[idx];
    const REAL wi = W[idx];
    REAL ap = -r_val * inv_p;

    REAL d_diag = (alpha_sp != (REAL)0.0) ? (alpha_sp * (gx_node[gi] + gz_node[gk] + f_gy_node[gj])) : (REAL)0.0;
#if HAS_F_RAD
    d_diag += rad_y_diag[gj];
    if (gi == 0) d_diag += rad_left_diag[gj];
    if (gi == Nx - 1) d_diag += rad_right_diag[gj];
    if (gk == 0) d_diag += rad_back_diag[gj];
    if (gk == Nz - 1) d_diag += rad_front_diag[gj];
#endif
    if (d_diag != (REAL)0.0) ap -= d_diag * wi;

#if HAS_IFACE
    const int slot = f_iface_slot[gj];
    if (slot >= 0 && A2_iface != 0) {
        ap += f_iface_c[gj] * A2_iface[(size_t)slot * nzx + rem];
    }
#endif

    const size_t s_off = (size_t)(d_step[0] + step_offset) * (size_t)src_stride;
    const REAL s0 = src_table[s_off];
    if (load_p0 != 0 && s0 != (REAL)0.0) ap += s0 * load_p0[idx];
    if (src_stride > 1 && load_dp != 0) {
        const REAL s1 = src_table[s_off + 1];
        if (s1 != (REAL)0.0) ap += s1 * load_dp[idx];
    }

    const REAL wn = wi + dt_v * ap;
    const REAL pn = p_old + dt * wn;
    W[idx] = wn;
    P[idx] = pn;
    if (P_int != 0) {
        P_int[idx] += (REAL)0.5 * dt * (p_old + pn);
    }
}

__global__ void sem_gll_3d_cd2_sync_vel(
    const REAL* __restrict__ V1, const REAL* __restrict__ V2, const REAL* __restrict__ V3,
    const REAL* __restrict__ V1_prev, const REAL* __restrict__ V2_prev, const REAL* __restrict__ V3_prev,
    REAL* __restrict__ S1, REAL* __restrict__ S2, REAL* __restrict__ S3,
    size_t total, REAL c_cur, REAL c_prev
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) return;
    S1[idx] = c_cur * V1[idx] + c_prev * V1_prev[idx];
    S2[idx] = c_cur * V2[idx] + c_prev * V2_prev[idx];
    S3[idx] = c_cur * V3[idx] + c_prev * V3_prev[idx];
}

// ---------------------------------------------------------------------------
// 3D Horizontal-Slab LTS-RK4 Range & Collar Kernels
// ---------------------------------------------------------------------------
__global__ void sem_gll_3d_rk4_fluid_range_update(
    REAL* __restrict__ P_base, REAL* __restrict__ W_base, REAL* __restrict__ I_base,
    const REAL* __restrict__ P_in, const REAL* __restrict__ W_in,
    const REAL* __restrict__ R_acc,
    REAL* __restrict__ P_out, REAL* __restrict__ W_out,
    REAL* __restrict__ acc_p, REAL* __restrict__ acc_w, REAL* __restrict__ acc_I,
    const REAL* __restrict__ A2_iface,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wz,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ gz_node,
    const REAL* __restrict__ f_gy_node,
    const REAL* __restrict__ rad_y_diag,
    const REAL* __restrict__ rad_left_diag,
    const REAL* __restrict__ rad_right_diag,
    const REAL* __restrict__ rad_back_diag,
    const REAL* __restrict__ rad_front_diag,
    const int* __restrict__ f_iface_slot,
    const REAL* __restrict__ f_iface_c,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_mul,
    int step_offset,
    int stage_idx,
    int src_stride,
    int Nx, int Nz, int r_lo, int r_hi,
    int collar_row,
    REAL* __restrict__ collar_k,
    REAL dt, REAL alpha_sp
) {
    const size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t nzx = (size_t)Nz * (size_t)Nx;
    const size_t total = (size_t)(r_hi - r_lo) * nzx;
    if (tid >= total) return;

    const int gj = r_lo + (int)(tid / nzx);
    const size_t rem = tid - (size_t)(gj - r_lo) * nzx;
    const int gk = (int)(rem / (size_t)Nx);
    const int gi = (int)(rem - (size_t)gk * (size_t)Nx);
    const size_t idx = (size_t)gj * nzx + rem;

#if HAS_F_DIR
    const int is_free = (int)free_mask[idx];
#else
    const int is_free = 1;
#endif
    REAL pi = is_free ? P_in[idx] : (REAL)0.0;
    REAL wi = is_free ? W_in[idx] : (REAL)0.0;
    REAL ap = (REAL)0.0;
    if (is_free) {
        const REAL inv_p = inv_sqrt_wx[gi] * inv_sqrt_wz[gk] * inv_sqrt_wy_p[gj];
        ap = -R_acc[idx] * inv_p;
        REAL d_diag = (alpha_sp != (REAL)0.0)
            ? (alpha_sp * (gx_node[gi] + gz_node[gk] + f_gy_node[gj]))
            : (REAL)0.0;
#if HAS_F_RAD
        d_diag += rad_y_diag[gj];
        if (gi == 0) d_diag += rad_left_diag[gj];
        if (gi == Nx - 1) d_diag += rad_right_diag[gj];
        if (gk == 0) d_diag += rad_back_diag[gj];
        if (gk == Nz - 1) d_diag += rad_front_diag[gj];
#endif
        if (d_diag != (REAL)0.0) ap -= d_diag * wi;
#if HAS_IFACE
        const int slot = f_iface_slot[gj];
        if (slot >= 0 && A2_iface != 0) {
            ap += f_iface_c[gj] * A2_iface[(size_t)slot * nzx + rem];
        }
#endif
        const size_t s_off = ((size_t)(d_step[0] * step_mul + step_offset) * 4 + (size_t)stage_idx) * (size_t)src_stride;
        const REAL s0 = src_table[s_off];
        if (load_p0 != 0 && s0 != (REAL)0.0) ap += s0 * load_p0[idx];
        if (src_stride > 1 && load_dp != 0) {
            const REAL s1 = src_table[s_off + 1];
            if (s1 != (REAL)0.0) ap += s1 * load_dp[idx];
        }
    }

    if (gj == collar_row && collar_k != 0) {
        const size_t ck_base = ((size_t)stage_idx * 2) * nzx + rem;
        collar_k[ck_base] = wi;
        collar_k[ck_base + nzx] = ap;
    }

    const int track_I = (I_base != 0 && acc_I != 0);
    if (stage_idx == 0) {
        acc_p[idx] = wi; acc_w[idx] = ap;
        if (track_I) acc_I[idx] = pi;
        const REAL h = (REAL)0.5 * dt;
        P_out[idx] = pi + h * wi;
        W_out[idx] = wi + h * ap;
    } else if (stage_idx == 1) {
        acc_p[idx] += (REAL)2.0 * wi; acc_w[idx] += (REAL)2.0 * ap;
        if (track_I) acc_I[idx] += (REAL)2.0 * pi;
        const REAL h = (REAL)0.5 * dt;
        P_out[idx] = P_base[idx] + h * wi;
        W_out[idx] = W_base[idx] + h * ap;
    } else if (stage_idx == 2) {
        acc_p[idx] += (REAL)2.0 * wi; acc_w[idx] += (REAL)2.0 * ap;
        if (track_I) acc_I[idx] += (REAL)2.0 * pi;
        P_out[idx] = P_base[idx] + dt * wi;
        W_out[idx] = W_base[idx] + dt * ap;
    } else {
        const REAL c6 = dt / (REAL)6.0;
        const REAL fm = (REAL)is_free;
        P_base[idx] = (P_base[idx] + c6 * (acc_p[idx] + wi)) * fm;
        W_base[idx] = (W_base[idx] + c6 * (acc_w[idx] + ap)) * fm;
        if (track_I) I_base[idx] = (I_base[idx] + c6 * (acc_I[idx] + pi)) * fm;
    }
}

__global__ void sem_gll_3d_lts_collar_op(
    REAL* __restrict__ P_base, REAL* __restrict__ W_base,
    REAL* __restrict__ P_out, REAL* __restrict__ W_out,
    REAL* __restrict__ acc_p, REAL* __restrict__ acc_w,
    REAL* __restrict__ collar_y0,
    REAL* __restrict__ collar_y1,
    const REAL* __restrict__ collar_k,
    REAL* __restrict__ collar_c,
    size_t nzx, int collar_row, int mode, int stage_idx, REAL sf, REAL dt_f
) {
    const size_t rem = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (rem >= nzx) return;
    const size_t idx = (size_t)collar_row * nzx + rem;
    if (mode == 0) {
        // Save y^n on collar plane
        collar_y0[rem] = P_base[idx];
        collar_y0[nzx + rem] = W_base[idx];
    } else if (mode == 1) {
        // Save y^{n+1}, restore y^n, compute cubic Hermite derivative coeffs c0, c1, c2
        collar_y1[rem] = P_base[idx];
        collar_y1[nzx + rem] = W_base[idx];
        P_base[idx] = collar_y0[rem];
        W_base[idx] = collar_y0[nzx + rem];
        for (int comp = 0; comp < 2; ++comp) {
            const size_t c_off = (size_t)comp * nzx + rem;
            const REAL k0 = collar_k[0 * (2 * nzx) + c_off];
            const REAL k1 = collar_k[1 * (2 * nzx) + c_off];
            const REAL k2 = collar_k[2 * (2 * nzx) + c_off];
            const REAL k3 = collar_k[3 * (2 * nzx) + c_off];
            collar_c[0 * (2 * nzx) + c_off] = k0;
            collar_c[1 * (2 * nzx) + c_off] = (REAL)(-3.0) * k0 + (REAL)2.0 * (k1 + k2) - k3;
            collar_c[2 * (2 * nzx) + c_off] = (REAL)2.0 * (k0 - k1 - k2 + k3);
        }
    } else if (mode == 2) {
        // Fine sub-step cubic polynomial evaluation on collar plane
        const size_t off0 = rem;
        const size_t off1 = nzx + rem;
        const REAL kp = collar_c[off0] + sf * (collar_c[2 * nzx + off0] + sf * collar_c[4 * nzx + off0]);
        const REAL kw = collar_c[off1] + sf * (collar_c[2 * nzx + off1] + sf * collar_c[4 * nzx + off1]);
        if (stage_idx == 0) {
            acc_p[idx] = kp; acc_w[idx] = kw;
            const REAL h = (REAL)0.5 * dt_f;
            P_out[idx] = P_base[idx] + h * kp;
            W_out[idx] = W_base[idx] + h * kw;
        } else if (stage_idx == 1) {
            acc_p[idx] += (REAL)2.0 * kp; acc_w[idx] += (REAL)2.0 * kw;
            const REAL h = (REAL)0.5 * dt_f;
            P_out[idx] = P_base[idx] + h * kp;
            W_out[idx] = W_base[idx] + h * kw;
        } else if (stage_idx == 2) {
            acc_p[idx] += (REAL)2.0 * kp; acc_w[idx] += (REAL)2.0 * kw;
            P_out[idx] = P_base[idx] + dt_f * kp;
            W_out[idx] = W_base[idx] + dt_f * kw;
        } else {
            const REAL c6 = dt_f / (REAL)6.0;
            P_base[idx] += c6 * (acc_p[idx] + kp);
            W_base[idx] += c6 * (acc_w[idx] + kw);
        }
    } else {
        // Restore exact y^{n+1} on collar plane
        P_base[idx] = collar_y1[rem];
        W_base[idx] = collar_y1[nzx + rem];
    }
}
"""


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
    # Verified on RTX 3060 Ti CC 8.6: min_blks=3 for Q4 (and 256-thread cell_hetero Q1/Q3) -> 0 B FP64 spills
    if dtype_name == "float64":
        min_blks = 3 if (int(degree) == 4 or (cell_hetero and blk == 256)) else 4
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
            "sample_sensors_3d_kernel",
            "bump_counters_3d_kernel",
            "zero_energy_row_3d_kernel",
            "sem_gll_3d_cd2_solid_update",
            "sem_gll_3d_cd2_fluid_update",
            "sem_gll_3d_cd2_sync_vel",
            "sem_gll_3d_rk4_fluid_range_update",
            "sem_gll_3d_lts_collar_op",
        ):
            mod.get_function(name)
    return mod
