"""Matrix-free 3D collocated GLL discrete-adjoint RK4 engine (Q1-Q5, CPU & CUDA).

Provides zero-CSR-matrix forward and exact checkpointed reverse-mode
differentiation for :class:`~wavesimfem.matrix_free.StructuredWaveModel3D`
across ``Q1-Q5`` on both CPU (NumPy) and CUDA GPUs (CuPy + zero-copy PyTorch
DLPack).

All stiffness (``scalar``, ``isotropic`` Lamé, full 21-component ``voigt``),
density, viscoelastic damping, fluid bulk/density, and ``source_waveform``
sensitivities are computed directly via element-level sum-factorized strain and
gradient inner products — eliminating the $O(p^9)$ CSR fill-in and 21-matrix
basis RAM wall on high-order 3D FWI.
"""

from __future__ import annotations

import copy
import math
from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np

from wavesimfem.constitutive_3d import lame_voigt_3d, voigt21_to_matrix
from wavesimfem.device import CPU_DEVICE, DeviceInfo, ensure_cuda_dll_directories, select_device
from wavesimfem.materials import _gll_1d, sampled_time_grid
from wavesimfem.matrix_free.bounds_3d import (
    matrix_free_certified_bounds_3d,
    matrix_free_gershgorin_bounds_3d,
)
from wavesimfem.matrix_free.kernels._sem_gll_3d import (
    compile_sem_gll_3d_module,
    sem_gll_3d_block_size,
)
from wavesimfem.matrix_free.model import _normalize_precision, _precompute_source_table
from wavesimfem.matrix_free.model_3d import (
    StructuredWaveModel3D,
    _apply_fluid_phys_op_3d,
    _apply_solid_phys_op_3d,
    _gather_cell_axis_indices,
)
from wavesimfem.solvers_gpu import _CupyBackend, make_backend

__all__ = ["MatrixFreeAdjoint3D"]

# Symmetric 6x6 upper-triangle Voigt pair table matching IEEE-176 21-Voigt order
_VOIGT21_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (1, 1),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (2, 2),
    (2, 3),
    (2, 4),
    (2, 5),
    (3, 3),
    (3, 4),
    (3, 5),
    (4, 4),
    (4, 5),
    (5, 5),
)


# ---------------------------------------------------------------------------
# Compiled 3-Shared-Array CUDA Adjoint Sensitivity Kernels (Q1-Q5, 0 spills)
# ---------------------------------------------------------------------------
_MF_ADJ_3D_CUDA_BODY = r"""
#define P3 (P1 * P1 * P1)

extern "C" {
#define REDUCE_CELL_STORE(VAL_EXPR, OUT_EXPR)                  \
    do {                                                       \
        sh_red[tid] = (VAL_EXPR);                              \
        __syncthreads();                                       \
        if (active && nloc == 0) {                             \
            double _cs = 0.0;                                  \
            for (int _q = 0; _q < P3; ++_q) _cs += sh_red[c_off + _q]; \
            (OUT_EXPR) = -_cs;                                 \
        }                                                      \
        __syncthreads();                                       \
    } while (0)

#define REDUCE_CELL_SUB(VAL_EXPR, OUT_EXPR)                    \
    do {                                                       \
        sh_red[tid] = (VAL_EXPR);                              \
        __syncthreads();                                       \
        if (active && nloc == 0) {                             \
            double _cs = 0.0;                                  \
            for (int _q = 0; _q < P3; ++_q) _cs += sh_red[c_off + _q]; \
            (OUT_EXPR) -= _cs;                                 \
        }                                                      \
        __syncthreads();                                       \
    } while (0)

// Write exact deterministic per-cell bilinear strain inner products into g_out (FP64, zero atomics):
//   param_mode == 0: scalar stiffness -> g_out[cell_id]       = -w * (e_nu^T D_base[reg] e_u)
//   param_mode == 1: isotropic Lame   -> g_out[2*cell_id+0,1] = -w * (lam, mu) inner products
//   param_mode == 2: full 21-Voigt    -> g_out[21*cell_id+m]  = -w * sym_outer(e_nu, e_u)[m]
//   param_mode == 3: visco damping    -> g_out[cell_id]       = -w * (e_nu^T Dv_base[reg] e_u)
//   param_mode == 4: cell-hetero Lame -> g_out[2*cell_id+0,1] -= w * (lam, mu) inner products
// weight_mode == 0: plain volume weight (K_s or D_visc)
// weight_mode == 1: beta-sponge weight beta_sp * (gy + gz + gx) (D_ksponge)
__global__ LAUNCH_BOUNDS_ADJ void sem_gll_3d_solid_grad_op(
    const REAL* __restrict__ U1,
    const REAL* __restrict__ U2,
    const REAL* __restrict__ U3,
    const REAL* __restrict__ NV1,
    const REAL* __restrict__ NV2,
    const REAL* __restrict__ NV3,
    double* __restrict__ g_out,
    int param_mode,
    int weight_mode,
    int nx,
    int nz,
    int ny_cells,
    int Nx,
    int Nz,
    int Ny_s,
    REAL hx,
    REAL hz,
    REAL beta_sp,
    const signed char* __restrict__ free_ux,
    const signed char* __restrict__ free_uy,
    const signed char* __restrict__ free_uz,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ gz_node,
    const REAL* __restrict__ s_gy_node,
    const int* __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const int* __restrict__ cell_reg,
    const REAL* __restrict__ reg_mat_base
) {
    __shared__ REAL sh0[KC][P1][P1][P1];
    __shared__ REAL sh1[KC][P1][P1][P1];
    __shared__ REAL sh2[KC][P1][P1][P1];
    __shared__ double sh_red[KC * P3];

    const int tid = threadIdx.x;
    const int c = tid / P3;
    const int nloc = tid - c * P3;
    const int iy = nloc / (P1 * P1);
    const int rem = nloc - iy * (P1 * P1);
    const int iz = rem / P1;
    const int ix = rem - iz * P1;

    const int total_cells = ny_cells * nz * nx;
    const int cell_id = blockIdx.x * KC + c;
    const int active = (cell_id < total_cells);

    int ey = 0, gi = 0, gj = 0, gk = 0, reg_id = 0;
    size_t off = 0;
    REAL hy = (REAL)1.0, inv_hx = (REAL)1.0, inv_hy = (REAL)1.0, inv_hz = (REAL)1.0;
    REAL m1 = (REAL)1.0, m2 = (REAL)1.0, m3 = (REAL)1.0;
    if (active) {
        const int nzx = nz * nx;
        ey = cell_id / nzx;
        const int rem_c = cell_id - ey * nzx;
        const int ez = rem_c / nx;
        const int ex = rem_c - ez * nx;
        gi = ex * DEG + ix;
#if PERIODIC_X
        if (gi >= Nx) gi -= Nx;
#endif
        gk = ez * DEG + iz;
#if PERIODIC_Z
        if (gk >= Nz) gk -= Nz;
#endif
        gj = cell_node_base[ey] + iy;
        off = ((size_t)gj * (size_t)Nz + (size_t)gk) * (size_t)Nx + (size_t)gi;
        hy = cell_hy[ey];
        inv_hx = (REAL)1.0 / hx;
        inv_hy = (REAL)1.0 / hy;
        inv_hz = (REAL)1.0 / hz;
        reg_id = cell_reg[ey];
#if HAS_S_DIR
        m1 = (REAL)(free_uy[gj] & free_uz[gk] & free_ux[gi]);
        m2 = (REAL)(free_uy[(size_t)Ny_s + gj] & free_uz[(size_t)Nz + gk] & free_ux[(size_t)Nx + gi]);
        m3 = (REAL)(free_uy[(size_t)(2 * Ny_s) + gj] & free_uz[(size_t)(2 * Nz) + gk] & free_ux[(size_t)(2 * Nx) + gi]);
#endif
    }

    double w_q = 0.0;
    if (active) {
        w_q = (double)(GLL_W[iy] * GLL_W[iz] * GLL_W[ix]) * (double)hx * (double)hy * (double)hz;
        if (weight_mode == 1) {
            const double g_sp = (double)s_gy_node[gj] + (double)gz_node[gk] + (double)gx_node[gi];
            w_q *= (double)beta_sp * g_sp;
        }
    }

    // Pass 1: forward strains e_u[0..5]
    if (active) {
        sh0[c][iy][iz][ix] = U1[off] * m1;
        sh1[c][iy][iz][ix] = U2[off] * m2;
        sh2[c][iy][iz][ix] = U3[off] * m3;
    } else {
        sh0[c][iy][iz][ix] = (REAL)0.0;
        sh1[c][iy][iz][ix] = (REAL)0.0;
        sh2[c][iy][iz][ix] = (REAL)0.0;
    }
    __syncthreads();

    double eu0 = 0.0, eu1 = 0.0, eu2 = 0.0, eu3 = 0.0, eu4 = 0.0, eu5 = 0.0;
    if (active) {
        REAL du1_x = (REAL)0.0, du2_x = (REAL)0.0, du3_x = (REAL)0.0;
        REAL du1_y = (REAL)0.0, du2_y = (REAL)0.0, du3_y = (REAL)0.0;
        REAL du1_z = (REAL)0.0, du2_z = (REAL)0.0, du3_z = (REAL)0.0;
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            const REAL dx = GLL_D[ix][a];
            du1_x += dx * sh0[c][iy][iz][a];
            du2_x += dx * sh1[c][iy][iz][a];
            du3_x += dx * sh2[c][iy][iz][a];
            const REAL dy = GLL_D[iy][a];
            du1_y += dy * sh0[c][a][iz][ix];
            du2_y += dy * sh1[c][a][iz][ix];
            du3_y += dy * sh2[c][a][iz][ix];
            const REAL dz = GLL_D[iz][a];
            du1_z += dz * sh0[c][iy][a][ix];
            du2_z += dz * sh1[c][iy][a][ix];
            du3_z += dz * sh2[c][iy][a][ix];
        }
        eu0 = (double)(du1_x * inv_hx);
        eu1 = (double)(du2_y * inv_hy);
        eu2 = (double)(du3_z * inv_hz);
        eu3 = (double)(du2_z * inv_hz + du3_y * inv_hy);
        eu4 = (double)(du1_z * inv_hz + du3_x * inv_hx);
        eu5 = (double)(du1_y * inv_hy + du2_x * inv_hx);
    }

    // Pass 2: adjoint strains en0..en5 in registers (0 B local spills!)
    __syncthreads();
    if (active) {
        sh0[c][iy][iz][ix] = NV1[off] * m1;
        sh1[c][iy][iz][ix] = NV2[off] * m2;
        sh2[c][iy][iz][ix] = NV3[off] * m3;
    } else {
        sh0[c][iy][iz][ix] = (REAL)0.0;
        sh1[c][iy][iz][ix] = (REAL)0.0;
        sh2[c][iy][iz][ix] = (REAL)0.0;
    }
    __syncthreads();

    double en0 = 0.0, en1 = 0.0, en2 = 0.0, en3 = 0.0, en4 = 0.0, en5 = 0.0;
    if (active) {
        REAL dn1_x = (REAL)0.0, dn2_x = (REAL)0.0, dn3_x = (REAL)0.0;
        REAL dn1_y = (REAL)0.0, dn2_y = (REAL)0.0, dn3_y = (REAL)0.0;
        REAL dn1_z = (REAL)0.0, dn2_z = (REAL)0.0, dn3_z = (REAL)0.0;
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            const REAL dx = GLL_D[ix][a];
            dn1_x += dx * sh0[c][iy][iz][a];
            dn2_x += dx * sh1[c][iy][iz][a];
            dn3_x += dx * sh2[c][iy][iz][a];
            const REAL dy = GLL_D[iy][a];
            dn1_y += dy * sh0[c][a][iz][ix];
            dn2_y += dy * sh1[c][a][iz][ix];
            dn3_y += dy * sh2[c][a][iz][ix];
            const REAL dz = GLL_D[iz][a];
            dn1_z += dz * sh0[c][iy][a][ix];
            dn2_z += dz * sh1[c][iy][a][ix];
            dn3_z += dz * sh2[c][iy][a][ix];
        }
        en0 = (double)(dn1_x * inv_hx);
        en1 = (double)(dn2_y * inv_hy);
        en2 = (double)(dn3_z * inv_hz);
        en3 = (double)(dn2_z * inv_hz + dn3_y * inv_hy);
        en4 = (double)(dn1_z * inv_hz + dn3_x * inv_hx);
        en5 = (double)(dn1_y * inv_hy + dn2_x * inv_hx);
    }

    const int c_off = c * P3;
    const double w_act = (active && w_q != 0.0) ? w_q : 0.0;
    if (param_mode == 0 || param_mode == 3) {
        double val = 0.0;
        if (w_act != 0.0) {
            const REAL* D = reg_mat_base + (size_t)reg_id * 21;
            const double acc =
                  (double)D[0]  * (en0 * eu0)
                + (double)D[1]  * (en0 * eu1 + en1 * eu0)
                + (double)D[2]  * (en0 * eu2 + en2 * eu0)
                + (double)D[3]  * (en0 * eu3 + en3 * eu0)
                + (double)D[4]  * (en0 * eu4 + en4 * eu0)
                + (double)D[5]  * (en0 * eu5 + en5 * eu0)
                + (double)D[6]  * (en1 * eu1)
                + (double)D[7]  * (en1 * eu2 + en2 * eu1)
                + (double)D[8]  * (en1 * eu3 + en3 * eu1)
                + (double)D[9]  * (en1 * eu4 + en4 * eu1)
                + (double)D[10] * (en1 * eu5 + en5 * eu1)
                + (double)D[11] * (en2 * eu2)
                + (double)D[12] * (en2 * eu3 + en3 * eu2)
                + (double)D[13] * (en2 * eu4 + en4 * eu2)
                + (double)D[14] * (en2 * eu5 + en5 * eu2)
                + (double)D[15] * (en3 * eu3)
                + (double)D[16] * (en3 * eu4 + en4 * eu3)
                + (double)D[17] * (en3 * eu5 + en5 * eu3)
                + (double)D[18] * (en4 * eu4)
                + (double)D[19] * (en4 * eu5 + en5 * eu4)
                + (double)D[20] * (en5 * eu5);
            val = w_act * acc;
        }
        REDUCE_CELL_STORE(val, g_out[(size_t)cell_id]);
    } else if (param_mode == 1) {
        const size_t c_base = (size_t)cell_id * 2;
        REDUCE_CELL_STORE(w_act * (en0 + en1 + en2) * (eu0 + eu1 + eu2), g_out[c_base + 0]);
        REDUCE_CELL_STORE(
            w_act * (2.0 * (en0 * eu0 + en1 * eu1 + en2 * eu2) + en3 * eu3 + en4 * eu4 + en5 * eu5),
            g_out[c_base + 1]
        );
    } else if (param_mode == 4) {
        const size_t c_base = (size_t)cell_id * 2;
        REDUCE_CELL_SUB(w_act * (en0 + en1 + en2) * (eu0 + eu1 + eu2), g_out[c_base + 0]);
        REDUCE_CELL_SUB(
            w_act * (2.0 * (en0 * eu0 + en1 * eu1 + en2 * eu2) + en3 * eu3 + en4 * eu4 + en5 * eu5),
            g_out[c_base + 1]
        );
    } else {
        const size_t base21 = (size_t)cell_id * 21;
        REDUCE_CELL_STORE(w_act * (en0 * eu0), g_out[base21 + 0]);
        REDUCE_CELL_STORE(w_act * (en0 * eu1 + en1 * eu0), g_out[base21 + 1]);
        REDUCE_CELL_STORE(w_act * (en0 * eu2 + en2 * eu0), g_out[base21 + 2]);
        REDUCE_CELL_STORE(w_act * (en0 * eu3 + en3 * eu0), g_out[base21 + 3]);
        REDUCE_CELL_STORE(w_act * (en0 * eu4 + en4 * eu0), g_out[base21 + 4]);
        REDUCE_CELL_STORE(w_act * (en0 * eu5 + en5 * eu0), g_out[base21 + 5]);
        REDUCE_CELL_STORE(w_act * (en1 * eu1), g_out[base21 + 6]);
        REDUCE_CELL_STORE(w_act * (en1 * eu2 + en2 * eu1), g_out[base21 + 7]);
        REDUCE_CELL_STORE(w_act * (en1 * eu3 + en3 * eu1), g_out[base21 + 8]);
        REDUCE_CELL_STORE(w_act * (en1 * eu4 + en4 * eu1), g_out[base21 + 9]);
        REDUCE_CELL_STORE(w_act * (en1 * eu5 + en5 * eu1), g_out[base21 + 10]);
        REDUCE_CELL_STORE(w_act * (en2 * eu2), g_out[base21 + 11]);
        REDUCE_CELL_STORE(w_act * (en2 * eu3 + en3 * eu2), g_out[base21 + 12]);
        REDUCE_CELL_STORE(w_act * (en2 * eu4 + en4 * eu2), g_out[base21 + 13]);
        REDUCE_CELL_STORE(w_act * (en2 * eu5 + en5 * eu2), g_out[base21 + 14]);
        REDUCE_CELL_STORE(w_act * (en3 * eu3), g_out[base21 + 15]);
        REDUCE_CELL_STORE(w_act * (en3 * eu4 + en4 * eu3), g_out[base21 + 16]);
        REDUCE_CELL_STORE(w_act * (en3 * eu5 + en5 * eu3), g_out[base21 + 17]);
        REDUCE_CELL_STORE(w_act * (en4 * eu4), g_out[base21 + 18]);
        REDUCE_CELL_STORE(w_act * (en4 * eu5 + en5 * eu4), g_out[base21 + 19]);
        REDUCE_CELL_STORE(w_act * (en5 * eu5), g_out[base21 + 20]);
    }
}

__global__ LAUNCH_BOUNDS_ADJ void sem_gll_3d_fluid_grad_op(
    const REAL* __restrict__ P_in,
    const REAL* __restrict__ NW_in,
    double* __restrict__ g_out,
    int weight_mode,
    int nx,
    int nz,
    int ny_cells,
    int Nx,
    int Nz,
    REAL hx,
    REAL hz,
    REAL beta_sp,
    const signed char* __restrict__ free_p_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ gz_node,
    const REAL* __restrict__ f_gy_node,
    const int* __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const int* __restrict__ cell_freg,
    const REAL* __restrict__ cell_inv_rho_base,
    const double* __restrict__ freg_scale
) {
    __shared__ REAL sh0[KC][P1][P1][P1];
    __shared__ REAL sh1[KC][P1][P1][P1];
    __shared__ double sh_red[KC * P3];

    const int tid = threadIdx.x;
    const int c = tid / P3;
    const int nloc = tid - c * P3;
    const int iy = nloc / (P1 * P1);
    const int rem = nloc - iy * (P1 * P1);
    const int iz = rem / P1;
    const int ix = rem - iz * P1;

    const int total_cells = ny_cells * nz * nx;
    const int cell_id = blockIdx.x * KC + c;
    const int active = (cell_id < total_cells);

    int ey = 0, gi = 0, gj = 0, gk = 0, freg_id = 0;
    size_t off = 0;
    REAL hy = (REAL)1.0, inv_hx = (REAL)1.0, inv_hy = (REAL)1.0, inv_hz = (REAL)1.0;
    if (active) {
        const int nzx = nz * nx;
        ey = cell_id / nzx;
        const int rem_c = cell_id - ey * nzx;
        const int ez = rem_c / nx;
        const int ex = rem_c - ez * nx;
        gi = ex * DEG + ix;
#if PERIODIC_X
        if (gi >= Nx) gi -= Nx;
#endif
        gk = ez * DEG + iz;
#if PERIODIC_Z
        if (gk >= Nz) gk -= Nz;
#endif
        gj = cell_node_base[ey] + iy;
        off = ((size_t)gj * (size_t)Nz + (size_t)gk) * (size_t)Nx + (size_t)gi;
        hy = cell_hy[ey];
        inv_hx = (REAL)1.0 / hx;
        inv_hy = (REAL)1.0 / hy;
        inv_hz = (REAL)1.0 / hz;
        freg_id = cell_freg[ey];
        const REAL fp = (REAL)free_p_mask[off];
        sh0[c][iy][iz][ix] = P_in[off] * fp;
        sh1[c][iy][iz][ix] = NW_in[off] * fp;
    } else {
        sh0[c][iy][iz][ix] = (REAL)0.0;
        sh1[c][iy][iz][ix] = (REAL)0.0;
    }
    __syncthreads();

    double val = 0.0;
    if (active) {
        double w_q = (double)(GLL_W[iy] * GLL_W[iz] * GLL_W[ix]) * (double)hx * (double)hy * (double)hz
                     * (double)cell_inv_rho_base[ey];
        if (weight_mode == 1) {
            const double g_sp = (double)f_gy_node[gj] + (double)gz_node[gk] + (double)gx_node[gi];
            w_q *= (double)beta_sp * g_sp;
        }
        if (w_q != 0.0) {
            REAL dp_x = (REAL)0.0, dp_y = (REAL)0.0, dp_z = (REAL)0.0;
            REAL dn_x = (REAL)0.0, dn_y = (REAL)0.0, dn_z = (REAL)0.0;
            #pragma unroll
            for (int a = 0; a < P1; ++a) {
                const REAL dx = GLL_D[ix][a];
                dp_x += dx * sh0[c][iy][iz][a];
                dn_x += dx * sh1[c][iy][iz][a];
                const REAL dy = GLL_D[iy][a];
                dp_y += dy * sh0[c][a][iz][ix];
                dn_y += dy * sh1[c][a][iz][ix];
                const REAL dz = GLL_D[iz][a];
                dp_z += dz * sh0[c][iy][a][ix];
                dn_z += dz * sh1[c][iy][a][ix];
            }
            const double dot_g = (double)(dp_x * inv_hx) * (double)(dn_x * inv_hx)
                               + (double)(dp_y * inv_hy) * (double)(dn_y * inv_hy)
                               + (double)(dp_z * inv_hz) * (double)(dn_z * inv_hz);
            val = w_q * dot_g * freg_scale[freg_id];
        }
    }
    sh_red[tid] = val;
    __syncthreads();
    if (active && nloc == 0) {
        const int c_off = c * P3;
        double csum = 0.0;
        for (int q = 0; q < P3; ++q) csum += sh_red[c_off + q];
        g_out[(size_t)cell_id] = csum;
    }
}
}  // extern "C"
"""


@lru_cache(maxsize=64)
def _compile_mf_adj_3d_module(
    degree: int,
    dtype_name: str,
    device_id: int = 0,
    *,
    periodic_x: bool = False,
    periodic_z: bool = False,
    has_s_dir: bool = False,
) -> Any:
    ensure_cuda_dll_directories()
    import cupy as cp

    kc, blk = sem_gll_3d_block_size(degree)
    p1 = int(degree) + 1
    real = "float" if dtype_name == "float32" else "double"
    sfx = "f" if dtype_name == "float32" else ""
    _, weights, d1 = _gll_1d(int(degree))
    w_entries = ", ".join(f"{float(v):.17e}{sfx}" for v in weights)
    d_rows = ["    {" + ", ".join(f"{float(v):.17e}{sfx}" for v in row) + "}" for row in d1]
    d_body = ",\n".join(d_rows)
    lb = f"__launch_bounds__({blk}, 2)" if dtype_name == "float64" else ""
    src = (
        f"#define DEG {int(degree)}\n"
        f"#define P1 {p1}\n"
        f"#define KC {kc}\n"
        f"#define REAL {real}\n"
        f"#define LAUNCH_BOUNDS_ADJ {lb}\n"
        f"#define PERIODIC_X {1 if periodic_x else 0}\n"
        f"#define PERIODIC_Z {1 if periodic_z else 0}\n"
        f"#define HAS_S_DIR {1 if has_s_dir else 0}\n"
        f"__device__ __constant__ REAL GLL_W[{p1}] = {{{w_entries}}};\n"
        f"__device__ __constant__ REAL GLL_D[{p1}][{p1}] = {{\n{d_body}\n}};\n"
        + _MF_ADJ_3D_CUDA_BODY
    )
    with cp.cuda.Device(device_id):
        mod = cp.RawModule(code=src, options=("--std=c++14",), backend="nvrtc")
        mod.compile()
    return mod


# ---------------------------------------------------------------------------
# Matrix-Free 3D GLL Adjoint Engine (Zero CSR Matrices)
# ---------------------------------------------------------------------------
class MatrixFreeAdjoint3D:
    """Zero-CSR-matrix checkpointed 3D GLL discrete-adjoint RK4 engine (``Q1-Q5``).

    Matches the exact physical-coordinate API and numerical semantics of
    :class:`~wavesimfem.autograd.DifferentiableWaveSolver` while operating
    directly on structured 3D ``(Ny, Nz, Nx)`` GLL arrays on CPU and CUDA.
    """

    def __init__(
        self,
        model: StructuredWaveModel3D,
        *,
        device: DeviceInfo | str | None = None,
        precision: str = "double",
        max_stiffness_scale: float = 2.0,
        min_density_scale: float = 0.5,
        max_damping_scale: float = 2.0,
        max_fluid_bulk_scale: float = 2.0,
        min_fluid_density_scale: float = 0.5,
        cfl: float | None = None,
        dt: float | None = None,
        n_steps: int | None = None,
        sample_every: int | None = None,
        checkpoint_every: int | None = None,
        out_of_box_mode: str = "raise",
        step_bound: str = "certified",
        parameterization: str = "auto",
    ) -> None:
        if not isinstance(model, StructuredWaveModel3D):
            raise ValueError(
                "MatrixFreeAdjoint3D requires a 3D StructuredWaveModel3D (Q1-Q5 collocated GLL)"
            )
        if out_of_box_mode not in ("raise", "nan", "inf"):
            raise ValueError(
                f"out_of_box_mode must be 'raise', 'nan', or 'inf', got {out_of_box_mode!r}"
            )
        if checkpoint_every is not None and (
            isinstance(checkpoint_every, (bool, np.bool_)) or int(checkpoint_every) < 1
        ):
            raise ValueError(
                f"checkpoint_every must be a positive integer, got {checkpoint_every!r}"
            )
        self.model = model
        self.cfg = model.cfg
        self.dim = 3
        self.degree = model.degree
        self.precision = _normalize_precision(precision)
        self.out_of_box_mode = out_of_box_mode
        self.step_bound = step_bound

        req_param = str(parameterization).strip().lower()
        self.parameterization = "scalar" if req_param == "auto" else req_param
        if self.parameterization not in ("scalar", "isotropic", "voigt"):
            raise ValueError(
                f"3D MatrixFreeAdjoint3D parameterization must be 'auto', 'scalar', "
                f"'isotropic', or 'voigt', got {parameterization!r}"
            )
        self._n_voigt = 21
        self._n_k_basis = (
            1
            if self.parameterization == "scalar"
            else (2 if self.parameterization == "isotropic" else 21)
        )

        if isinstance(device, DeviceInfo):
            self.device_info = device
        else:
            req = self.cfg.get("device", "cpu") if device is None else str(device)
            self.device_info = CPU_DEVICE if req == "cpu" else select_device(req)
        self.backend = make_backend(self.device_info, self.precision)
        self.is_cuda = isinstance(self.backend, _CupyBackend)
        self.device_id = self.backend.device_id if self.is_cuda else -1

        self.observable = str(model.observable)
        self.n_sensors = len(model.sensor_x)
        self.Ny_s, self.Ny_f, self.Nz, self.Nx = model.Ny_s, model.Ny_f, model.Nz, model.Nx
        self.has_solid = self.Ny_s > 0
        self.has_fluid = self.Ny_f > 0
        self.need_p_int = bool(self.has_fluid and self.observable == "particle_velocity")
        self.has_pres_field = model.pres_field is not None

        # Partition regions into solid_regions / fluid_regions matching RegionOperatorBasis ordering
        self._solid_regions = [rs for rs in model.regions if not rs.is_fluid]
        self._fluid_regions = [rs for rs in model.regions if rs.is_fluid]
        self.n_solid_regions = len(self._solid_regions)
        self.n_fluid_regions = len(self._fluid_regions)
        self._s_reg_ey_slices = [
            slice(rs.cell_row_start, rs.cell_row_end) for rs in self._solid_regions
        ]
        self._f_reg_ey_slices = [
            slice(rs.cell_row_start, rs.cell_row_end) for rs in self._fluid_regions
        ]

        # Precompute per-region baseline D, Dv, rho, inv_K, inv_rho, and 1D y-mass/radiation vectors
        _, gll_w, d1 = _gll_1d(model.degree)
        self._gll_w = gll_w
        self._d1 = d1
        self._w3 = np.einsum("a,b,c->abc", gll_w, gll_w, gll_w)
        p1 = model.degree + 1

        self._s_reg_D_base = np.zeros((self.n_solid_regions, 21), dtype=np.float64)
        self._s_reg_Dv_base = np.zeros((self.n_solid_regions, 21), dtype=np.float64)
        self._s_reg_has_visco = np.zeros(self.n_solid_regions, dtype=bool)
        self._s_reg_rho_base = np.zeros(self.n_solid_regions, dtype=np.float64)
        self._wy_s_reg = np.zeros((self.n_solid_regions, self.Ny_s), dtype=np.float64)
        self._s_cell_reg = np.zeros(model.ny_s_cells, dtype=np.int32)
        for r_idx, rs in enumerate(self._solid_regions):
            c0, c1 = rs.cell_row_start, rs.cell_row_end
            self._s_cell_reg[c0:c1] = r_idx
            self._s_reg_D_base[r_idx] = model.s_cell_D[c0]
            self._s_reg_Dv_base[r_idx] = model.s_cell_Dv[c0]
            self._s_reg_has_visco[r_idx] = bool(np.any(model.s_cell_Dv[c0] != 0.0))
            self._s_reg_rho_base[r_idx] = float(model.s_cell_rho[c0])
            for ey in range(c0, c1):
                yb = int(model.s_cell_node_base[ey])
                self._wy_s_reg[r_idx, yb : yb + p1] += (
                    float(model.s_cell_hy[ey]) * float(model.s_cell_rho[ey]) * gll_w
                )

        self._f_reg_inv_K_base = np.zeros(self.n_fluid_regions, dtype=np.float64)
        self._f_reg_inv_rho_base = np.zeros(self.n_fluid_regions, dtype=np.float64)
        self._wy_p_reg = np.zeros((self.n_fluid_regions, self.Ny_f), dtype=np.float64)
        self._f_cell_reg = np.zeros(model.ny_f_cells, dtype=np.int32)
        # Per-fluid-region physical radiation face weights (multiplied by 1/sqrt(K_sc*rho_sc))
        self._rad_y_reg = np.zeros((self.n_fluid_regions, self.Ny_f), dtype=np.float64)
        self._rad_x_left_reg = np.zeros((self.n_fluid_regions, self.Ny_f), dtype=np.float64)
        self._rad_x_right_reg = np.zeros((self.n_fluid_regions, self.Ny_f), dtype=np.float64)
        self._rad_z_back_reg = np.zeros((self.n_fluid_regions, self.Ny_f), dtype=np.float64)
        self._rad_z_front_reg = np.zeros((self.n_fluid_regions, self.Ny_f), dtype=np.float64)
        abcs = self.cfg.get("acoustic_boundaries") or {}
        for r_idx, rs in enumerate(self._fluid_regions):
            c0, c1 = rs.cell_row_start, rs.cell_row_end
            self._f_cell_reg[c0:c1] = r_idx
            self._f_reg_inv_K_base[r_idx] = float(model.f_cell_inv_K[c0])
            self._f_reg_inv_rho_base[r_idx] = float(model.f_cell_inv_rho[c0])
            imp = 1.0 / (float(rs.region["rho"]) * float(rs.region["c_fluid"]))
            wy_imp_r = np.zeros(self.Ny_f, dtype=np.float64)
            for ey in range(c0, c1):
                yb = int(model.f_cell_node_base[ey])
                hy = float(model.f_cell_hy[ey])
                self._wy_p_reg[r_idx, yb : yb + p1] += hy * float(model.f_cell_inv_K[ey]) * gll_w
                wy_imp_r[yb : yb + p1] += imp * hy * gll_w
            if model.regions[0] is rs and abcs.get("bottom") == "radiation":
                self._rad_y_reg[r_idx, 0] = imp
            if model.regions[-1] is rs and abcs.get("top") == "radiation":
                self._rad_y_reg[r_idx, self.Ny_f - 1] = imp
            if not model.periodic_x:
                if abcs.get("left") == "radiation":
                    self._rad_x_left_reg[r_idx] = wy_imp_r
                if abcs.get("right") == "radiation":
                    self._rad_x_right_reg[r_idx] = wy_imp_r
            if not model.periodic_z:
                if abcs.get("back") == "radiation":
                    self._rad_z_back_reg[r_idx] = wy_imp_r
                if abcs.get("front") == "radiation":
                    self._rad_z_front_reg[r_idx] = wy_imp_r

        # Baseline stiffness basis weights per solid region
        if self.parameterization == "scalar":
            self._basis_base = np.ones((self.n_solid_regions, 1), dtype=np.float64)
        elif self.parameterization == "isotropic":
            lame_rows = []
            for r_idx, rs in enumerate(self._solid_regions):
                C_ref = voigt21_to_matrix(self._s_reg_D_base[r_idx])
                lam0, mu0 = float(C_ref[0, 1]), float(C_ref[3, 3])
                C_iso = lame_voigt_3d(lam0, mu0)
                if float(np.max(np.abs(C_ref - C_iso))) > 1e-8 * max(
                    float(np.max(np.abs(C_ref))), 1.0
                ):
                    raise ValueError(
                        f"Solid region '{rs.name}' is anisotropic and cannot use "
                        "parameterization='isotropic'; use 'scalar' or 'voigt'."
                    )
                lame_rows.append((lam0, mu0))
            self._basis_base = (
                np.array(lame_rows, dtype=np.float64) if lame_rows else np.zeros((0, 2))
            )
        else:
            self._basis_base = self._s_reg_D_base.copy()

        # Per-sensor fluid region indices (for multi-fluid particle_velocity -1/rho_f scaling)
        self._sens_freg_indices: tuple[int, ...] = ()
        self._sens_by_fregion: list[tuple[int, np.ndarray]] = []
        if self.observable == "particle_velocity" and self.n_sensors > 0:
            name_to_fidx = {rs.name: r_idx for r_idx, rs in enumerate(self._fluid_regions)}
            s_names = getattr(model, "sensor_regions", None)
            if (
                s_names
                and len(s_names) == self.n_sensors
                and all(name in name_to_fidx for name in s_names)
            ):
                idx_list = [name_to_fidx[name] for name in s_names]
            else:
                idx_list = []
                for yb in model.sens_ybase:
                    yb_i = int(yb)
                    hit = next(
                        (
                            r_idx
                            for r_idx, rs in enumerate(self._fluid_regions)
                            if rs.node_row_start <= yb_i < rs.node_row_end
                        ),
                        -1,
                    )
                    if hit < 0:
                        break
                    idx_list.append(hit)
                if len(idx_list) != self.n_sensors:
                    s_name = str(model.sensor_region["name"])
                    if s_name not in name_to_fidx:
                        raise ValueError(
                            f"Could not map particle_velocity sensor region {s_name!r}"
                        )
                    idx_list = [name_to_fidx[s_name]] * self.n_sensors
            self._sens_freg_indices = tuple(idx_list)
            f_groups: dict[int, list[int]] = {}
            for si, r_idx in enumerate(self._sens_freg_indices):
                f_groups.setdefault(r_idx, []).append(si)
            self._sens_by_fregion = [
                (r_idx, np.asarray(s_idx, dtype=np.int64))
                for r_idx, s_idx in sorted(f_groups.items())
            ]

        # Physical forcing vectors (un-energy-scaled from StructuredWaveModel3D)
        if self.has_solid:
            sqrt_ms = np.sqrt(
                model.wy_s[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
            )
            self._fs1_h = model.load_u1 * sqrt_ms if model.load_u1 is not None else None
            self._fs2_h = model.load_u2 * sqrt_ms if model.load_u2 is not None else None
            self._fs3_h = model.load_u3 * sqrt_ms if model.load_u3 is not None else None
            self._s_mask_h = np.stack(
                [
                    (
                        model.free_uy[c][:, None, None]
                        & model.free_uz[c][None, :, None]
                        & model.free_ux[c][None, None, :]
                    ).astype(np.float64)
                    for c in range(3)
                ],
                axis=0,
            )  # (3, Ny_s, Nz, Nx)
        else:
            self._fs1_h = self._fs2_h = self._fs3_h = self._s_mask_h = None

        if self.has_fluid:
            sqrt_mp = np.sqrt(
                model.wy_p[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
            )
            self._fp0_h = model.load_p0 * sqrt_mp if model.load_p0 is not None else None
            self._fpd_h = model.load_dp * sqrt_mp if model.load_dp is not None else None
            self._f_mask_h = model.free_p_mask.astype(np.float64)
        else:
            self._fp0_h = self._fpd_h = self._f_mask_h = None

        # Precompute sensor cell index tables (periodic-safe)
        self._sens_x_idx = (
            (model.sens_xbase[:, None] + np.arange(p1, dtype=np.int64)[None, :]) % self.Nx
            if self.n_sensors > 0
            else np.empty((0, p1), dtype=np.int64)
        )
        self._sens_z_idx = (
            (model.sens_zbase[:, None] + np.arange(p1, dtype=np.int64)[None, :]) % self.Nz
            if self.n_sensors > 0
            else np.empty((0, p1), dtype=np.int64)
        )
        self._sens_y_idx = (
            model.sens_ybase[:, None] + np.arange(p1, dtype=np.int64)[None, :]
            if self.n_sensors > 0
            else np.empty((0, p1), dtype=np.int64)
        )
        # Partition sensors into disjoint node-support groups for deterministic CUDA scatter
        self._sens_scatter_groups: list[np.ndarray] = []
        if self.n_sensors > 0:
            group_lists: list[list[int]] = []
            group_nodes: list[set[int]] = []
            for s in range(self.n_sensors):
                nodes_s = set(
                    (
                        (
                            self._sens_y_idx[s, :, None, None] * self.Nz
                            + self._sens_z_idx[s, None, :, None]
                        )
                        * self.Nx
                        + self._sens_x_idx[s, None, None, :]
                    )
                    .ravel()
                    .tolist()
                )
                placed = False
                for gl, gn in zip(group_lists, group_nodes, strict=True):
                    if gn.isdisjoint(nodes_s):
                        gl.append(s)
                        gn.update(nodes_s)
                        placed = True
                        break
                if not placed:
                    group_lists.append([s])
                    group_nodes.append(nodes_s)
            self._sens_scatter_groups = [np.asarray(gl, dtype=np.int64) for gl in group_lists]

        # Proposition 1 worst-case stability bound across the optimization box (ZERO CSR!)
        self.box_bounds = self._trial_bounds(
            basis_weights=(max_stiffness_scale * self._basis_base).reshape(
                self.n_solid_regions, self._n_k_basis
            ),
            density_scale=np.full(self.n_solid_regions, min_density_scale, dtype=np.float64),
            damping_scale=np.full(self.n_solid_regions, max_damping_scale, dtype=np.float64),
            fluid_bulk_scale=np.full(self.n_fluid_regions, max_fluid_bulk_scale, dtype=np.float64),
            fluid_density_scale=np.full(
                self.n_fluid_regions, min_fluid_density_scale, dtype=np.float64
            ),
        )
        dt_limit_box = float(self.box_bounds["dt_limit"])
        cfl_use = float(self.cfg["CFL"] if cfl is None else cfl)
        if dt is not None and n_steps is not None:
            self.dt = float(dt)
            self.n_steps = int(n_steps)
            self.sample_every = int(1 if sample_every is None else sample_every)
        else:
            req_dt = float(dt if dt is not None else cfl_use * dt_limit_box)
            if req_dt > dt_limit_box * (1.0 + 1e-12):
                raise ValueError(
                    f"Requested dt={req_dt:g} exceeds box Proposition 1 stability limit {dt_limit_box:g}"
                )
            dt_g, n_g, stride_g = sampled_time_grid(self.cfg, model.layout, req_dt)
            self.dt = float(dt_g)
            self.n_steps = int(n_steps if n_steps is not None else n_g)
            self.sample_every = int(sample_every if sample_every is not None else stride_g)
        if self.dt > dt_limit_box * (1.0 + 1e-12):
            raise ValueError(
                f"Configured dt={self.dt:g} exceeds box Proposition 1 stability limit {dt_limit_box:g}"
            )
        if self.n_steps < 1 or self.sample_every < 1:
            raise ValueError("n_steps and sample_every must be positive integers")

        self.n_samples = self.n_steps // self.sample_every + 1
        self.times = np.arange(self.n_samples, dtype=np.float64) * (self.sample_every * self.dt)
        self.checkpoint_every = int(
            max(1, round(math.sqrt(self.n_steps / 6.0)))
            if checkpoint_every is None
            else checkpoint_every
        )
        self._out_shape = (
            (self.n_samples, self.n_sensors)
            if self.observable == "pressure"
            else (self.n_samples, self.n_sensors, 3)
        )

        src_tbl, pres_g, pres_I = _precompute_source_table(
            self.cfg, self.dt, self.n_steps, bool(model.field_layout), n_stages=4
        )
        self._default_src_table = src_tbl
        self._pres_g_steps = pres_g
        self._pres_I_steps = pres_I

        # Sponge presence flags
        self._has_s_beta = bool(
            self.has_solid
            and model.beta_sp != 0.0
            and (
                np.any(model.col_has_gx) or np.any(model.col_has_gz) or np.any(model.s_cell_has_gy)
            )
        )
        self._has_f_beta = bool(
            self.has_fluid
            and model.beta_sp != 0.0
            and (
                np.any(model.col_has_gx) or np.any(model.col_has_gz) or np.any(model.f_cell_has_gy)
            )
        )

        self._init_device_state()

    def _init_device_state(self) -> None:
        m = self.model
        bk = self.backend
        xp = bk.xp
        dt = bk.dtype

        with bk.context():
            self._wx_d = bk.from_host(m.wx)
            self._wz_d = bk.from_host(m.wz)
            self._wzx_d = self._wz_d[:, None] * self._wx_d[None, :]  # (Nz, Nx)
            self._gx_d = bk.from_host(m.gx_node)
            self._gz_d = bk.from_host(m.gz_node)

            if self.has_solid:
                self._s_gy_d = bk.from_host(m.s_gy_node)
                self._s_g_tot_d = (
                    self._s_gy_d[:, None, None]
                    + self._gz_d[None, :, None]
                    + self._gx_d[None, None, :]
                )
                self._s_mask_d = bk.from_host(self._s_mask_h)
                self._fs1_d = bk.from_host(self._fs1_h) if self._fs1_h is not None else None
                self._fs2_d = bk.from_host(self._fs2_h) if self._fs2_h is not None else None
                self._fs3_d = bk.from_host(self._fs3_h) if self._fs3_h is not None else None
                self._wy_s_reg_d = [
                    bk.from_host(self._wy_s_reg[r]) for r in range(self.n_solid_regions)
                ]
            else:
                self._s_gy_d = self._s_g_tot_d = self._s_mask_d = None
                self._fs1_d = self._fs2_d = self._fs3_d = None
                self._wy_s_reg_d = []

            if self.has_fluid:
                self._f_gy_d = bk.from_host(m.f_gy_node)
                self._f_g_tot_d = (
                    self._f_gy_d[:, None, None]
                    + self._gz_d[None, :, None]
                    + self._gx_d[None, None, :]
                )
                self._f_mask_d = bk.from_host(self._f_mask_h)
                self._fp0_d = bk.from_host(self._fp0_h) if self._fp0_h is not None else None
                self._fpd_d = bk.from_host(self._fpd_h) if self._fpd_h is not None else None
                self._wy_p_reg_d = [
                    bk.from_host(self._wy_p_reg[r]) for r in range(self.n_fluid_regions)
                ]
                self._rad_y_reg_d = [
                    bk.from_host(self._rad_y_reg[r]) for r in range(self.n_fluid_regions)
                ]
                self._rad_xl_reg_d = [
                    bk.from_host(self._rad_x_left_reg[r]) for r in range(self.n_fluid_regions)
                ]
                self._rad_xr_reg_d = [
                    bk.from_host(self._rad_x_right_reg[r]) for r in range(self.n_fluid_regions)
                ]
                self._rad_zb_reg_d = [
                    bk.from_host(self._rad_z_back_reg[r]) for r in range(self.n_fluid_regions)
                ]
                self._rad_zf_reg_d = [
                    bk.from_host(self._rad_z_front_reg[r]) for r in range(self.n_fluid_regions)
                ]
            else:
                self._f_gy_d = self._f_g_tot_d = self._f_mask_d = None
                self._fp0_d = self._fpd_d = None
                self._wy_p_reg_d = []
                self._rad_y_reg_d = self._rad_xl_reg_d = self._rad_xr_reg_d = []
                self._rad_zb_reg_d = self._rad_zf_reg_d = []

            # Sensor weights on device (compact (n_sensors, P1, P1, P1))
            if self.n_sensors > 0:
                wy, wz, wx = m.sens_wy, m.sens_wz, m.sens_wx
                w3 = np.einsum("sa,sb,sc->sabc", wy, wz, wx)
                self._sens_w3_d = bk.from_host(w3)
                self._sens_yi_d = xp.asarray(self._sens_y_idx, dtype=xp.int64)
                self._sens_zi_d = xp.asarray(self._sens_z_idx, dtype=xp.int64)
                self._sens_xi_d = xp.asarray(self._sens_x_idx, dtype=xp.int64)
                self._sens_by_fregion_d = [
                    (r, xp.asarray(s_idx, dtype=xp.int64)) for r, s_idx in self._sens_by_fregion
                ]
                self._sens_group_idx_d = [
                    (
                        xp.asarray(self._sens_y_idx[g], dtype=xp.int64)[:, :, None, None],
                        xp.asarray(self._sens_z_idx[g], dtype=xp.int64)[:, None, :, None],
                        xp.asarray(self._sens_x_idx[g], dtype=xp.int64)[:, None, None, :],
                        xp.asarray(g, dtype=xp.int64),
                    )
                    for g in self._sens_scatter_groups
                ]
                if self.observable == "particle_velocity":
                    assert (
                        m.sens_dwx is not None and m.sens_dwy is not None and m.sens_dwz is not None
                    )
                    self._sens_dw3x_d = bk.from_host(
                        np.einsum("sa,sb,sc->sabc", wy, wz, m.sens_dwx)
                    )
                    self._sens_dw3y_d = bk.from_host(
                        np.einsum("sa,sb,sc->sabc", m.sens_dwy, wz, wx)
                    )
                    self._sens_dw3z_d = bk.from_host(
                        np.einsum("sa,sb,sc->sabc", wy, m.sens_dwz, wx)
                    )
                else:
                    self._sens_dw3x_d = self._sens_dw3y_d = self._sens_dw3z_d = None
                self._sens_pv_d = (
                    bk.from_host(m.sens_pres_val) if m.sens_pres_val is not None else None
                )
                if (
                    m.sens_pres_grad_x is not None
                    and m.sens_pres_grad_y is not None
                    and m.sens_pres_grad_z is not None
                ):
                    self._sens_pg_d = bk.from_host(
                        np.stack(
                            [m.sens_pres_grad_x, m.sens_pres_grad_y, m.sens_pres_grad_z], axis=1
                        )
                    )
                else:
                    self._sens_pg_d = None
            else:
                self._sens_w3_d = self._sens_dw3x_d = self._sens_dw3y_d = self._sens_dw3z_d = None
                self._sens_pv_d = self._sens_pg_d = None
                self._sens_by_fregion_d = []
                self._sens_group_idx_d = []

            if self.is_cuda:
                import cupy as cp

                self._kc, self._op_blk = sem_gll_3d_block_size(m.degree)
                # Compile 8-color forward/adjoint spatial op with use_const_reg=False (re-entrant!)
                self._op_mod = compile_sem_gll_3d_module(
                    m.degree,
                    dt.name,
                    self.device_id,
                    periodic_x=m.periodic_x,
                    periodic_z=m.periodic_z,
                    has_s_dir=m.has_s_dir,
                    use_const_reg=False,
                )
                self._k_s_op = self._op_mod.get_function("sem_gll_3d_solid_op")
                self._k_f_op = self._op_mod.get_function("sem_gll_3d_fluid_op")
                self._op_mod_hetero: Any = None
                self._k_s_op_hetero: Any = None
                self._adj_mod = _compile_mf_adj_3d_module(
                    m.degree,
                    dt.name,
                    self.device_id,
                    periodic_x=m.periodic_x,
                    periodic_z=m.periodic_z,
                    has_s_dir=m.has_s_dir,
                )
                self._k_s_grad = self._adj_mod.get_function("sem_gll_3d_solid_grad_op")
                self._k_f_grad = self._adj_mod.get_function("sem_gll_3d_fluid_grad_op")

                # Unit inv_sqrt vectors so sem_gll_3d_*_op evaluates pure physical K/D!
                self._d_ones_x = cp.ones(self.Nx, dtype=dt)
                self._d_ones_z = cp.ones(self.Nz, dtype=dt)
                self._d_ones_ys = cp.ones(max(1, self.Ny_s), dtype=dt)
                self._d_ones_yf = cp.ones(max(1, self.Ny_f), dtype=dt)

                self._d_free_ux = cp.asarray(m.free_ux.ravel(), dtype=np.int8)
                self._d_free_uy = cp.asarray(m.free_uy.ravel(), dtype=np.int8)
                self._d_free_uz = cp.asarray(m.free_uz.ravel(), dtype=np.int8)
                self._d_free_p_i8 = cp.asarray(m.free_p_mask, dtype=np.int8)

                # Precompute 2-color y-cell lists for 8-color launches
                s_ey_even = np.arange(0, m.ny_s_cells, 2, dtype=np.int32)
                s_ey_odd = np.arange(1, m.ny_s_cells, 2, dtype=np.int32)
                f_ey_even = np.arange(0, m.ny_f_cells, 2, dtype=np.int32)
                f_ey_odd = np.arange(1, m.ny_f_cells, 2, dtype=np.int32)
                self._d_s_ey_colors = [cp.asarray(s_ey_even), cp.asarray(s_ey_odd)]
                self._d_f_ey_colors = [cp.asarray(f_ey_even), cp.asarray(f_ey_odd)]
                self._d_s_nb = cp.asarray(m.s_cell_node_base, dtype=np.int32)
                self._d_s_hy = cp.asarray(m.s_cell_hy, dtype=dt)
                self._d_s_reg = cp.asarray(self._s_cell_reg, dtype=np.int32)
                self._d_s_reg_D_base = cp.asarray(self._s_reg_D_base, dtype=dt)
                self._d_s_reg_Dv_base = cp.asarray(self._s_reg_Dv_base, dtype=dt)
                self._d_f_nb = cp.asarray(m.f_cell_node_base, dtype=np.int32)
                self._d_f_hy = cp.asarray(m.f_cell_hy, dtype=dt)
                self._d_f_reg = cp.asarray(self._f_cell_reg, dtype=np.int32)
                self._d_f_irho_base = cp.asarray(m.f_cell_inv_rho, dtype=dt)
                self._d_s_grad_scratch: dict[int, Any] = {}
                self._d_f_grad_scratch: Any = None

    # ------------------------------------------------------------------
    # Trial Model / Parameter Expansion & Certified Stability Bounds
    # ------------------------------------------------------------------
    def _expand_solid_D_21(self, basis_weights: np.ndarray) -> np.ndarray:
        """Map ``(n_solid_regions, _n_k_basis)`` parameter matrix -> ``(n_solid_regions, 21)``."""
        if self.n_solid_regions == 0:
            return np.zeros((0, 21), dtype=np.float64)
        if self.parameterization == "scalar":
            return basis_weights[:, 0:1] * self._s_reg_D_base
        if self.parameterization == "isotropic":
            out = np.zeros((self.n_solid_regions, 21), dtype=np.float64)
            for r in range(self.n_solid_regions):
                C6 = lame_voigt_3d(float(basis_weights[r, 0]), float(basis_weights[r, 1]))
                out[r] = [C6[a, b] for a, b in _VOIGT21_PAIRS]
            return out
        return np.asarray(basis_weights, dtype=np.float64).copy()

    def _build_trial_model_view(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> StructuredWaveModel3D:
        """Construct a lightweight O(ny) shallow copy of ``model`` with trial material arrays."""
        m = copy.copy(self.model)
        D_reg = self._expand_solid_D_21(basis_weights)
        if self.has_solid:
            m.s_cell_D = np.ascontiguousarray(D_reg[self._s_cell_reg], dtype=np.float64)
            Dv_reg = damping_scale[:, None] * self._s_reg_Dv_base
            m.s_cell_Dv = np.ascontiguousarray(Dv_reg[self._s_cell_reg], dtype=np.float64)
            m.s_cell_has_visco = np.any(m.s_cell_Dv != 0.0, axis=1).astype(np.int8)
            m.s_cell_rho = np.ascontiguousarray(
                (density_scale * self._s_reg_rho_base)[self._s_cell_reg], dtype=np.float64
            )
            wy_s = np.sum(density_scale[:, None] * self._wy_s_reg, axis=0)
            m.wy_s = wy_s
            m.inv_sqrt_wy_s = 1.0 / np.sqrt(wy_s)
        if self.has_fluid:
            inv_K_reg = self._f_reg_inv_K_base / fluid_bulk_scale
            inv_rho_reg = self._f_reg_inv_rho_base / fluid_density_scale
            m.f_cell_inv_K = np.ascontiguousarray(inv_K_reg[self._f_cell_reg], dtype=np.float64)
            m.f_cell_inv_rho = np.ascontiguousarray(inv_rho_reg[self._f_cell_reg], dtype=np.float64)
            wy_p = np.sum((1.0 / fluid_bulk_scale)[:, None] * self._wy_p_reg, axis=0)
            m.wy_p = wy_p
            m.inv_sqrt_wy_p = 1.0 / np.sqrt(wy_p)
            rad_sc = 1.0 / np.sqrt(fluid_bulk_scale * fluid_density_scale)
            m.rad_y_diag = np.sum(rad_sc[:, None] * self._rad_y_reg, axis=0) / wy_p
            m.rad_left_diag = np.sum(rad_sc[:, None] * self._rad_x_left_reg, axis=0) / (
                wy_p * m.wx[0]
            )
            m.rad_right_diag = np.sum(rad_sc[:, None] * self._rad_x_right_reg, axis=0) / (
                wy_p * m.wx[-1]
            )
            m.rad_back_diag = np.sum(rad_sc[:, None] * self._rad_z_back_reg, axis=0) / (
                wy_p * m.wz[0]
            )
            m.rad_front_diag = np.sum(rad_sc[:, None] * self._rad_z_front_reg, axis=0) / (
                wy_p * m.wz[-1]
            )
            m.has_f_rad = bool(
                np.any(m.rad_y_diag != 0.0)
                or np.any(m.rad_left_diag != 0.0)
                or np.any(m.rad_right_diag != 0.0)
                or np.any(m.rad_back_diag != 0.0)
                or np.any(m.rad_front_diag != 0.0)
            )
        if m.n_ifaces > 0:
            new_ifaces = []
            for slot, s_row, f_row, sign, _ in m.interfaces:
                c_hat = sign * float(m.inv_sqrt_wy_s[s_row] * m.inv_sqrt_wy_p[f_row])
                new_ifaces.append((slot, s_row, f_row, sign, c_hat))
            m.interfaces = new_ifaces
        # Update RegionSlice dicts so matrix_free_certified_bounds_3d evaluates exact trial materials!
        new_regions = []
        s_idx = f_idx = 0
        for rs in self.model.regions:
            reg_d = dict(rs.region)
            if rs.is_fluid:
                reg_d["K"] = float(fluid_bulk_scale[f_idx]) / float(self._f_reg_inv_K_base[f_idx])
                reg_d["rho"] = float(fluid_density_scale[f_idx]) / float(
                    self._f_reg_inv_rho_base[f_idx]
                )
                reg_d["c_fluid"] = math.sqrt(reg_d["K"] / reg_d["rho"])
                f_idx += 1
            else:
                reg_d["rho"] = float(density_scale[s_idx]) * float(self._s_reg_rho_base[s_idx])
                reg_d["C_mat"] = voigt21_to_matrix(D_reg[s_idx])
                if self._s_reg_has_visco[s_idx] and float(damping_scale[s_idx]) != 0.0:
                    reg_d["Cv_mat"] = voigt21_to_matrix(
                        float(damping_scale[s_idx]) * self._s_reg_Dv_base[s_idx]
                    )
                else:
                    reg_d["Cv_mat"] = None
                s_idx += 1
            new_regions.append(replace(rs, region=reg_d))
        m.regions = new_regions
        return m

    def _trial_bounds(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> dict[str, float]:
        trial_m = self._build_trial_model_view(
            basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        if self.step_bound == "certified":
            return matrix_free_certified_bounds_3d(trial_m)
        return matrix_free_gershgorin_bounds_3d(trial_m)

    def _validate_trial_stability(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> str | None:
        for label, arr, strict_pos in (
            ("density_scale", density_scale, True),
            ("damping_scale", damping_scale, False),
            ("fluid_bulk_scale", fluid_bulk_scale, True),
            ("fluid_density_scale", fluid_density_scale, True),
        ):
            if arr.size > 0:
                if not np.all(np.isfinite(arr)):
                    return f"Non-finite {label}"
                if strict_pos and np.any(arr <= 0.0):
                    return f"{label} must be strictly positive"
                if not strict_pos and np.any(arr < 0.0):
                    return f"{label} must be non-negative"
        for r in range(self.n_solid_regions):
            if not np.all(np.isfinite(basis_weights[r])):
                return f"Non-finite elasticity parameters in solid region {r}"
            if self.parameterization == "scalar":
                if float(basis_weights[r, 0]) <= 0.0:
                    return f"Non-positive stiffness_scale in solid region {r}"
            elif self.parameterization == "isotropic":
                lam_r, mu_r = float(basis_weights[r, 0]), float(basis_weights[r, 1])
                if mu_r <= 0.0 or (3.0 * lam_r + 2.0 * mu_r) <= 0.0:
                    return f"Non-positive-definite isotropic Lame parameters in solid region {r}"
            else:
                mat = voigt21_to_matrix(basis_weights[r])
                if float(np.linalg.eigvalsh(mat)[0]) <= 0.0:
                    return f"Non-positive-definite elasticity tensor in solid region {r}"

        trial_m = self._build_trial_model_view(
            basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        b_cert = matrix_free_certified_bounds_3d(trial_m)
        if self.dt <= float(b_cert["dt_limit"]) * (1.0 + 1e-12):
            return None
        return (
            f"Trial parameters violate Proposition 1 stability: "
            f"fixed dt={self.dt:.4e} > active dt_limit={float(b_cert['dt_limit']):.4e}"
        )

    # ------------------------------------------------------------------
    # Active Trial Context (Device Arrays & Lightweight CPU View)
    # ------------------------------------------------------------------
    def _prepare_trial_ctx(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> dict[str, Any]:
        bk = self.backend
        dt = bk.dtype
        trial_m = self._build_trial_model_view(
            basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        ctx: dict[str, Any] = {"model": trial_m}
        if self.has_solid:
            ms_3d = (
                trial_m.wy_s[:, None, None]
                * self.model.wz[None, :, None]
                * self.model.wx[None, None, :]
            )
            ctx["inv_ms"] = bk.from_host(1.0 / ms_3d)
            ctx["ms_alpha"] = (
                bk.from_host(self.model.alpha_sp * ms_3d) * self._s_g_tot_d
                if self.model.alpha_sp != 0.0
                else None
            )
            ctx["s_has_d_nondiag"] = bool(np.any(trial_m.s_cell_has_visco != 0) or self._has_s_beta)
            if self.is_cuda:
                import cupy as cp

                ctx["d_s_D"] = cp.asarray(trial_m.s_cell_D, dtype=dt)
                ctx["d_s_Dv"] = cp.asarray(trial_m.s_cell_Dv, dtype=dt)
                ctx["d_s_visco"] = cp.asarray(trial_m.s_cell_has_visco, dtype=np.int8)
        if self.has_fluid:
            mp_3d = (
                trial_m.wy_p[:, None, None]
                * self.model.wz[None, :, None]
                * self.model.wx[None, None, :]
            )
            ctx["inv_mp"] = bk.from_host(1.0 / mp_3d)
            # Combined diagonal fluid damping D_diag = alpha*g*M_p + D_rad (physical!)
            d_diag = np.zeros((self.Ny_f, self.Nz, self.Nx), dtype=np.float64)
            if self.model.alpha_sp != 0.0:
                g_tot = (
                    self.model.f_gy_node[:, None, None]
                    + self.model.gz_node[None, :, None]
                    + self.model.gx_node[None, None, :]
                )
                d_diag += self.model.alpha_sp * g_tot * mp_3d
            rad_sc = 1.0 / np.sqrt(fluid_bulk_scale * fluid_density_scale)
            ry = np.sum(rad_sc[:, None] * self._rad_y_reg, axis=0)
            if np.any(ry != 0.0):
                d_diag += ry[:, None, None] * (
                    self.model.wz[None, :, None] * self.model.wx[None, None, :]
                )
            rxl = np.sum(rad_sc[:, None] * self._rad_x_left_reg, axis=0)
            if np.any(rxl != 0.0):
                d_diag[:, :, 0] += rxl[:, None] * self.model.wz[None, :]
            rxr = np.sum(rad_sc[:, None] * self._rad_x_right_reg, axis=0)
            if np.any(rxr != 0.0):
                d_diag[:, :, -1] += rxr[:, None] * self.model.wz[None, :]
            rzb = np.sum(rad_sc[:, None] * self._rad_z_back_reg, axis=0)
            if np.any(rzb != 0.0):
                d_diag[:, 0, :] += rzb[:, None] * self.model.wx[None, :]
            rzf = np.sum(rad_sc[:, None] * self._rad_z_front_reg, axis=0)
            if np.any(rzf != 0.0):
                d_diag[:, -1, :] += rzf[:, None] * self.model.wx[None, :]
            ctx["f_d_diag"] = bk.from_host(d_diag) if np.any(d_diag != 0.0) else None
            if self.is_cuda:
                import cupy as cp

                ctx["d_f_irho"] = cp.asarray(trial_m.f_cell_inv_rho, dtype=dt)
        return ctx

    # ------------------------------------------------------------------
    # Physical Matrix-Free Spatial Operators (CPU & 8-Color CUDA)
    # ------------------------------------------------------------------
    def _apply_solid_op(
        self,
        tctx: dict[str, Any],
        u1: Any,
        u2: Any,
        u3: Any,
        v1: Any | None,
        v2: Any | None,
        v3: Any | None,
        *,
        include_k: bool,
        include_d: bool,
    ) -> tuple[Any, Any, Any]:
        """Apply physical ``K_s u`` and/or non-diagonal ``D_s v`` (visco + beta-sponge)."""
        bk = self.backend
        xp = bk.xp
        dt = bk.dtype
        m = self.model
        if not self.is_cuda:
            if tctx.get("cell_hetero", False):
                return self._apply_solid_cell_hetero_cpu(
                    tctx,
                    u1,
                    u2,
                    u3,
                    v1,
                    v2,
                    v3,
                    include_k=include_k,
                    include_d=include_d,
                )
            tm = tctx["model"]
            r1 = np.zeros((self.Ny_s, self.Nz, self.Nx), dtype=np.float64)
            r2 = np.zeros_like(r1)
            r3 = np.zeros_like(r1)
            if include_k:
                k1, k2, k3 = _apply_solid_phys_op_3d(
                    tm,
                    u1.astype(np.float64, copy=False),
                    u2.astype(np.float64, copy=False),
                    u3.astype(np.float64, copy=False),
                    include_k=True,
                    include_d=False,
                )
                r1 += k1
                r2 += k2
                r3 += k3
            if include_d and tctx["s_has_d_nondiag"] and v1 is not None:
                assert v2 is not None and v3 is not None
                # Temporarily disable alpha_sp since alpha diagonal is applied nodally
                tm_no_a = copy.copy(tm)
                tm_no_a.alpha_sp = 0.0
                d1, d2, d3 = _apply_solid_phys_op_3d(
                    tm_no_a,
                    v1.astype(np.float64, copy=False),
                    v2.astype(np.float64, copy=False),
                    v3.astype(np.float64, copy=False),
                    include_k=False,
                    include_d=True,
                )
                r1 += d1
                r2 += d2
                r3 += d3
            return r1.astype(dt, copy=False), r2.astype(dt, copy=False), r3.astype(dt, copy=False)

        # 8-color zero-atomic CUDA spatial operator with unit inv_sqrt -> pure physical K/D!
        sc = dt.type
        r1 = xp.zeros((self.Ny_s, self.Nz, self.Nx), dtype=dt)
        r2 = xp.zeros_like(r1)
        r3 = xp.zeros_like(r1)
        do_d = bool(include_d and tctx["s_has_d_nondiag"] and v1 is not None)
        if not include_k and not do_d:
            return r1, r2, r3
        mode = 2 if (include_k and do_d) else (0 if include_k else 1)
        u1a = u1 if include_k else np.uint64(0)
        u2a = u2 if include_k else np.uint64(0)
        u3a = u3 if include_k else np.uint64(0)
        v1a = v1 if do_d else np.uint64(0)
        v2a = v2 if do_d else np.uint64(0)
        v3a = v3 if do_d else np.uint64(0)
        is_hetero = bool(tctx.get("cell_hetero", False))
        k_fn = self._get_cuda_hetero_solid_op() if is_hetero else self._k_s_op
        for cy in range(2):
            d_ey = self._d_s_ey_colors[cy]
            ny_c = int(d_ey.size)
            if ny_c == 0:
                continue
            for cz in range(2):
                nz_c = (m.nz - cz + 1) // 2
                if nz_c <= 0:
                    continue
                for cx in range(2):
                    nx_c = (m.nx - cx + 1) // 2
                    if nx_c <= 0:
                        continue
                    n_cells = ny_c * nz_c * nx_c
                    grid = ((n_cells + self._kc - 1) // self._kc,)
                    k_fn(
                        grid,
                        (self._op_blk,),
                        (
                            u1a,
                            u2a,
                            u3a,
                            v1a,
                            v2a,
                            v3a,
                            r1,
                            r2,
                            r3,
                            np.int32(mode),
                            np.int32(cx),
                            np.int32(cz),
                            np.int32(nx_c),
                            np.int32(nz_c),
                            np.int32(ny_c),
                            d_ey,
                            np.int32(self.Nx),
                            np.int32(self.Nz),
                            np.int32(self.Ny_s),
                            sc(m.hx),
                            sc(m.hz),
                            sc(m.beta_sp),
                            self._d_ones_x,
                            self._d_ones_z,
                            self._d_ones_ys,
                            self._d_free_ux,
                            self._d_free_uy,
                            self._d_free_uz,
                            self._gx_d,
                            self._gz_d,
                            self._s_gy_d,
                            self._d_s_nb,
                            self._d_s_hy,
                            self._d_s_reg,
                            tctx["d_s_D"],
                            tctx["d_s_Dv"],
                            tctx["d_s_visco"],
                        ),
                    )
        return r1, r2, r3

    def _apply_fluid_op(
        self,
        tctx: dict[str, Any],
        p: Any,
        w: Any | None,
        *,
        include_k: bool,
        include_d: bool,
    ) -> Any:
        """Apply physical ``K_p p`` and/or non-diagonal beta-sponge ``D_p w``."""
        bk = self.backend
        xp = bk.xp
        dt = bk.dtype
        m = self.model
        if not self.is_cuda:
            tm = tctx["model"]
            rp = np.zeros((self.Ny_f, self.Nz, self.Nx), dtype=np.float64)
            if include_k:
                rp += _apply_fluid_phys_op_3d(
                    tm, p.astype(np.float64, copy=False), include_k=True, include_d=False
                )
            if include_d and self._has_f_beta and w is not None:
                tm_no_diag = copy.copy(tm)
                tm_no_diag.alpha_sp = 0.0
                tm_no_diag.has_f_rad = False
                rp += _apply_fluid_phys_op_3d(
                    tm_no_diag, w.astype(np.float64, copy=False), include_k=False, include_d=True
                )
            return rp.astype(dt, copy=False)

        sc = dt.type
        rp = xp.zeros((self.Ny_f, self.Nz, self.Nx), dtype=dt)
        do_d = bool(include_d and self._has_f_beta and w is not None)
        if not include_k and not do_d:
            return rp
        mode = 2 if (include_k and do_d) else (0 if include_k else 1)
        pa = p if include_k else np.uint64(0)
        wa = w if do_d else np.uint64(0)
        for cy in range(2):
            d_ey = self._d_f_ey_colors[cy]
            ny_c = int(d_ey.size)
            if ny_c == 0:
                continue
            for cz in range(2):
                nz_c = (m.nz - cz + 1) // 2
                if nz_c <= 0:
                    continue
                for cx in range(2):
                    nx_c = (m.nx - cx + 1) // 2
                    if nx_c <= 0:
                        continue
                    n_cells = ny_c * nz_c * nx_c
                    grid = ((n_cells + self._kc - 1) // self._kc,)
                    self._k_f_op(
                        grid,
                        (self._op_blk,),
                        (
                            pa,
                            wa,
                            rp,
                            np.int32(mode),
                            np.int32(cx),
                            np.int32(cz),
                            np.int32(nx_c),
                            np.int32(nz_c),
                            np.int32(ny_c),
                            d_ey,
                            np.int32(self.Nx),
                            np.int32(self.Nz),
                            sc(m.hx),
                            sc(m.hz),
                            sc(m.beta_sp),
                            self._d_ones_x,
                            self._d_ones_z,
                            self._d_ones_yf,
                            self._d_free_p_i8,
                            self._gx_d,
                            self._gz_d,
                            self._f_gy_d,
                            self._d_f_nb,
                            self._d_f_hy,
                            tctx["d_f_irho"],
                        ),
                    )
        return rp

    # ------------------------------------------------------------------
    # Physical Forward & Adjoint RK4 Stage Operators
    # ------------------------------------------------------------------
    def _zeros_state(self) -> list[Any]:
        xp = self.backend.xp
        dt = self.backend.dtype
        # Compact state tuple: [u1, u2, u3, v1, v2, v3, p, w] (None for absent phase)
        s = (
            [xp.zeros((self.Ny_s, self.Nz, self.Nx), dtype=dt) for _ in range(6)]
            if self.has_solid
            else [None] * 6
        )
        f = (
            [xp.zeros((self.Ny_f, self.Nz, self.Nx), dtype=dt) for _ in range(2)]
            if self.has_fluid
            else [None, None]
        )
        return s + f

    def _copy_state(self, st: list[Any]) -> list[Any]:
        return [a.copy() if a is not None else None for a in st]

    def _rhs_forward(
        self, tctx: dict[str, Any], st: list[Any], c0: float, c2: float
    ) -> tuple[list[Any], tuple[Any, Any, Any] | None, Any | None]:
        dt_s = self.backend.dtype.type
        u1, u2, u3, v1, v2, v3, p, w = st
        dz: list[Any] = [None] * 8
        a_u: tuple[Any, Any, Any] | None = None
        a_p: Any | None = None

        if self.has_solid:
            dz[0], dz[1], dz[2] = v1, v2, v3
            r1, r2, r3 = self._apply_solid_op(
                tctx, u1, u2, u3, v1, v2, v3, include_k=True, include_d=True
            )
            rs1 = -r1
            rs2 = -r2
            rs3 = -r3
            ms_a = tctx["ms_alpha"]
            if ms_a is not None:
                rs1 -= ms_a * v1
                rs2 -= ms_a * v2
                rs3 -= ms_a * v3
            if c0 != 0.0:
                sc0 = dt_s(c0)
                fs1_d = tctx.get("fs1_d", self._fs1_d)
                fs2_d = tctx.get("fs2_d", self._fs2_d)
                fs3_d = tctx.get("fs3_d", self._fs3_d)
                if fs1_d is not None:
                    rs1 += sc0 * fs1_d
                if fs2_d is not None:
                    rs2 += sc0 * fs2_d
                if fs3_d is not None:
                    rs3 += sc0 * fs3_d
            if self.has_fluid and self.model.n_ifaces > 0:
                for _, s_row, f_row, sign, _ in self.model.interfaces:
                    rs2[s_row] -= dt_s(sign) * self._wzx_d * p[f_row]
            inv_ms = tctx["inv_ms"]
            a1 = inv_ms * rs1
            a2 = inv_ms * rs2
            a3 = inv_ms * rs3
            if self.model.has_s_dir:
                a1 *= self._s_mask_d[0]
                a2 *= self._s_mask_d[1]
                a3 *= self._s_mask_d[2]
            dz[3], dz[4], dz[5] = a1, a2, a3
            a_u = (a1, a2, a3)

        if self.has_fluid:
            dz[6] = w
            rp = -self._apply_fluid_op(tctx, p, w, include_k=True, include_d=True)
            f_dd = tctx["f_d_diag"]
            if f_dd is not None:
                rp -= f_dd * w
            fp0_d = tctx.get("fp0_d", self._fp0_d)
            if c0 != 0.0 and fp0_d is not None:
                rp += dt_s(c0) * fp0_d
            if c2 != 0.0 and self._fpd_d is not None:
                rp += dt_s(c2) * self._fpd_d
            if a_u is not None and self.model.n_ifaces > 0:
                a2 = a_u[1]
                for _, s_row, f_row, sign, _ in self.model.interfaces:
                    rp[f_row] += dt_s(sign) * self._wzx_d * a2[s_row]
            a_p = tctx["inv_mp"] * rp * self._f_mask_d
            dz[7] = a_p

        return dz, a_u, a_p

    def _rk4_step_forward(
        self,
        tctx: dict[str, Any],
        st: list[Any],
        p_int: Any | None,
        src_step: np.ndarray,
        *,
        record_stages: bool = False,
        save_au: bool = True,
        save_ap: bool = True,
    ) -> tuple[list[Any], Any | None, list[tuple[list[Any], Any, Any]] | None]:
        dt_s = self.backend.dtype.type
        dt = self.dt
        h_vals = (dt_s(0.5 * dt), dt_s(0.5 * dt), dt_s(dt), dt_s(0.0))
        weights = (dt_s(1.0), dt_s(2.0), dt_s(2.0), dt_s(1.0))
        dt6 = dt_s(dt / 6.0)

        stages: list[tuple[list[Any], Any, Any]] | None = [] if record_stages else None
        cur = st
        z_tot: list[Any] = [None] * 8
        I_tot = None
        for j in range(4):
            c0 = float(src_step[j, 0])
            c2 = float(src_step[j, 1]) if src_step.shape[1] > 1 else 0.0
            k_j, a_u, a_p = self._rhs_forward(tctx, cur, c0, c2)
            if stages is not None:
                stages.append(
                    (
                        self._copy_state(cur) if j == 0 else cur,
                        a_u if save_au else None,
                        a_p if save_ap else None,
                    )
                )
            if j == 0:
                z_tot = [a.copy() if a is not None else None for a in k_j]
                if p_int is not None:
                    I_tot = cur[6].copy()
            else:
                wj = weights[j]
                for idx in range(8):
                    if k_j[idx] is not None:
                        z_tot[idx] += wj * k_j[idx]
                if p_int is not None and I_tot is not None:
                    I_tot += wj * cur[6]
            if j < 3:
                hj = h_vals[j]
                cur = [
                    (st[idx] + hj * k_j[idx]) if st[idx] is not None else None for idx in range(8)
                ]

        st_next = [
            (st[idx] + dt6 * z_tot[idx]) if st[idx] is not None else None for idx in range(8)
        ]
        I_next = (p_int + dt6 * I_tot) if (p_int is not None and I_tot is not None) else None
        return st_next, I_next, stages

    def _rhs_adjoint(
        self, tctx: dict[str, Any], k_bar: list[Any]
    ) -> tuple[list[Any], tuple[Any, Any, Any] | None, Any | None]:
        """Exact reversed-coupling adjoint operator ``G^T k_bar`` in physical coordinates."""
        dt_s = self.backend.dtype.type
        ku1, ku2, ku3, kv1, kv2, kv3, kp, kw = k_bar
        s_bar = self._zeros_state()
        nu_v: tuple[Any, Any, Any] | None = None
        nu_w: Any | None = None

        if self.has_fluid:
            nu_w = tctx["inv_mp"] * kw * self._f_mask_d

        if self.has_solid:
            kv2_eff = kv2.copy() if (self.has_fluid and self.model.n_ifaces > 0) else kv2
            if self.has_fluid and self.model.n_ifaces > 0:
                for _, s_row, f_row, sign, _ in self.model.interfaces:
                    kv2_eff[s_row] += dt_s(sign) * self._wzx_d * nu_w[f_row]
            inv_ms = tctx["inv_ms"]
            nv1 = inv_ms * kv1
            nv2 = inv_ms * kv2_eff
            nv3 = inv_ms * kv3
            if self.model.has_s_dir:
                nv1 *= self._s_mask_d[0]
                nv2 *= self._s_mask_d[1]
                nv3 *= self._s_mask_d[2]
            nu_v = (nv1, nv2, nv3)

            ku_r1, ku_r2, ku_r3 = self._apply_solid_op(
                tctx, nv1, nv2, nv3, None, None, None, include_k=True, include_d=False
            )
            s_bar[0] = -ku_r1
            s_bar[1] = -ku_r2
            s_bar[2] = -ku_r3
            dv_r1, dv_r2, dv_r3 = self._apply_solid_op(
                tctx, None, None, None, nv1, nv2, nv3, include_k=False, include_d=True
            )
            sv1 = ku1 - dv_r1
            sv2 = ku2 - dv_r2
            sv3 = ku3 - dv_r3
            ms_a = tctx["ms_alpha"]
            if ms_a is not None:
                sv1 -= ms_a * nv1
                sv2 -= ms_a * nv2
                sv3 -= ms_a * nv3
            if self.model.has_s_dir:
                s_bar[0] *= self._s_mask_d[0]
                s_bar[1] *= self._s_mask_d[1]
                s_bar[2] *= self._s_mask_d[2]
                sv1 *= self._s_mask_d[0]
                sv2 *= self._s_mask_d[1]
                sv3 *= self._s_mask_d[2]
            s_bar[3], s_bar[4], s_bar[5] = sv1, sv2, sv3

        if self.has_fluid:
            assert nu_w is not None
            sp_b = -self._apply_fluid_op(tctx, nu_w, None, include_k=True, include_d=False)
            if nu_v is not None and self.model.n_ifaces > 0:
                nv2 = nu_v[1]
                for _, s_row, f_row, sign, _ in self.model.interfaces:
                    sp_b[f_row] -= dt_s(sign) * self._wzx_d * nv2[s_row]
            sw_b = kp - self._apply_fluid_op(tctx, None, nu_w, include_k=False, include_d=True)
            f_dd = tctx["f_d_diag"]
            if f_dd is not None:
                sw_b -= f_dd * nu_w
            s_bar[6] = sp_b * self._f_mask_d
            s_bar[7] = sw_b * self._f_mask_d

        return s_bar, nu_v, nu_w

    # ------------------------------------------------------------------
    # Element-Level Adjoint Parameter Inner Products (Zero CSR!)
    # ------------------------------------------------------------------
    def _accum_solid_strain_grad(
        self,
        u1: Any,
        u2: Any,
        u3: Any,
        nv1: Any,
        nv2: Any,
        nv3: Any,
        g_out: Any,
        *,
        param_mode: int,
        weight_mode: int,
    ) -> None:
        """Accumulate ``- <nu_v, d(K_s or D_s)/d(param) u>`` across all solid cells."""
        m = self.model
        if weight_mode == 1 and not self._has_s_beta:
            return
        if self.is_cuda:
            import cupy as cp

            sc = self.backend.dtype.type
            total_cells = m.ny_s_cells * m.nz * m.nx
            grid = ((total_cells + self._kc - 1) // self._kc,)
            reg_mat = self._d_s_reg_Dv_base if param_mode == 3 else self._d_s_reg_D_base
            if param_mode == 4:
                k_out = g_out
            else:
                n_p = 1 if param_mode in (0, 3) else (2 if param_mode == 1 else 21)
                k_out = self._d_s_grad_scratch.get(n_p)
                if k_out is None:
                    buf_shape = (
                        (m.ny_s_cells, m.nz * m.nx)
                        if n_p == 1
                        else (m.ny_s_cells, m.nz * m.nx, n_p)
                    )
                    k_out = cp.empty(buf_shape, dtype=cp.float64)
                    self._d_s_grad_scratch[n_p] = k_out
            self._k_s_grad(
                grid,
                (self._op_blk,),
                (
                    u1,
                    u2,
                    u3,
                    nv1,
                    nv2,
                    nv3,
                    k_out,
                    np.int32(param_mode),
                    np.int32(weight_mode),
                    np.int32(m.nx),
                    np.int32(m.nz),
                    np.int32(m.ny_s_cells),
                    np.int32(self.Nx),
                    np.int32(self.Nz),
                    np.int32(self.Ny_s),
                    sc(m.hx),
                    sc(m.hz),
                    sc(m.beta_sp),
                    self._d_free_ux,
                    self._d_free_uy,
                    self._d_free_uz,
                    self._gx_d,
                    self._gz_d,
                    self._s_gy_d,
                    self._d_s_nb,
                    self._d_s_hy,
                    self._d_s_reg,
                    reg_mat,
                ),
            )
            if param_mode != 4:
                ey_sums = k_out.sum(axis=1)
                for r, ey_sl in enumerate(self._s_reg_ey_slices):
                    g_out[r] += ey_sums[ey_sl].sum(axis=0)
            return

        # Vectorized NumPy CPU oracle (matches CUDA kernel bit-for-bit to < 1e-13)
        deg = m.degree
        p1 = deg + 1
        d1 = self._d1
        d1_t = d1.T
        w3 = self._w3
        idx_x = _gather_cell_axis_indices(m.nx, deg, self.Nx, m.periodic_x)
        idx_z = _gather_cell_axis_indices(m.nz, deg, self.Nz, m.periodic_z)
        inv_hx, inv_hz = 1.0 / m.hx, 1.0 / m.hz
        gx_c = m.gx_node[idx_x]
        gz_c = m.gz_node[idx_z]
        u1f, u2f, u3f = (
            u1.astype(np.float64, copy=False),
            u2.astype(np.float64, copy=False),
            u3.astype(np.float64, copy=False),
        )
        n1f, n2f, n3f = (
            nv1.astype(np.float64, copy=False),
            nv2.astype(np.float64, copy=False),
            nv3.astype(np.float64, copy=False),
        )

        def _strains(
            f1: np.ndarray, f2: np.ndarray, f3: np.ndarray, yb_arg: int, inv_hy_arg: float
        ) -> tuple[np.ndarray, ...]:
            c1 = f1[yb_arg : yb_arg + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
            c2 = f2[yb_arg : yb_arg + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
            c3 = f3[yb_arg : yb_arg + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
            e0 = (c1 @ d1_t) * inv_hx
            e1 = np.einsum("qb,efbzk->efqzk", d1, c2) * inv_hy_arg
            e2 = np.einsum("qb,efybj->efyqj", d1, c3) * inv_hz
            e3 = (
                np.einsum("qb,efybj->efyqj", d1, c2) * inv_hz
                + np.einsum("qb,efbzk->efqzk", d1, c3) * inv_hy_arg
            )
            e4 = np.einsum("qb,efybj->efyqj", d1, c1) * inv_hz + (c3 @ d1_t) * inv_hx
            e5 = np.einsum("qb,efbzk->efqzk", d1, c1) * inv_hy_arg + (c2 @ d1_t) * inv_hx
            return e0, e1, e2, e3, e4, e5

        for ey in range(m.ny_s_cells):
            reg = int(self._s_cell_reg[ey])
            if param_mode == 3 and not self._s_reg_has_visco[reg]:
                continue
            yb = int(m.s_cell_node_base[ey])
            hy = float(m.s_cell_hy[ey])
            inv_hy = 1.0 / hy
            vol = m.hx * hy * m.hz
            if weight_mode == 1:
                gy_c = m.s_gy_node[yb : yb + p1]
                g_sp = (
                    gy_c[None, None, :, None, None]
                    + gz_c[:, None, None, :, None]
                    + gx_c[None, :, None, None, :]
                )
                if not np.any(g_sp != 0.0):
                    continue
                wq = (w3 * (vol * m.beta_sp)) * g_sp
            else:
                wq = w3 * vol

            eu = _strains(u1f, u2f, u3f, yb, inv_hy)
            en = _strains(n1f, n2f, n3f, yb, inv_hy)
            if param_mode in (0, 3):
                D = self._s_reg_Dv_base[reg] if param_mode == 3 else self._s_reg_D_base[reg]
                acc = 0.0
                for idx_m, (a, b) in enumerate(_VOIGT21_PAIRS):
                    dm = float(D[idx_m])
                    if dm == 0.0:
                        continue
                    term = (en[a] * eu[a]) if a == b else (en[a] * eu[b] + en[b] * eu[a])
                    acc += dm * float(np.sum(wq * term))
                g_out[reg] -= acc
            elif param_mode == 1:
                tr_u = eu[0] + eu[1] + eu[2]
                tr_n = en[0] + en[1] + en[2]
                g_out[reg, 0] -= float(np.sum(wq * tr_n * tr_u))
                g_out[reg, 1] -= float(
                    np.sum(
                        wq
                        * (
                            2.0 * (en[0] * eu[0] + en[1] * eu[1] + en[2] * eu[2])
                            + en[3] * eu[3]
                            + en[4] * eu[4]
                            + en[5] * eu[5]
                        )
                    )
                )
            elif param_mode == 4:
                tr_u = eu[0] + eu[1] + eu[2]
                tr_n = en[0] + en[1] + en[2]
                g_out[ey, :, :, 0] -= np.sum(wq * tr_n * tr_u, axis=(2, 3, 4))
                g_out[ey, :, :, 1] -= np.sum(
                    wq
                    * (
                        2.0 * (en[0] * eu[0] + en[1] * eu[1] + en[2] * eu[2])
                        + en[3] * eu[3]
                        + en[4] * eu[4]
                        + en[5] * eu[5]
                    ),
                    axis=(2, 3, 4),
                )
            else:
                for idx_m, (a, b) in enumerate(_VOIGT21_PAIRS):
                    term = (en[a] * eu[a]) if a == b else (en[a] * eu[b] + en[b] * eu[a])
                    g_out[reg, idx_m] -= float(np.sum(wq * term))

    def _accum_fluid_grad_op(
        self,
        p_in: Any,
        nw_in: Any,
        g_fdens_d: Any,
        freg_scale_d: Any,
        *,
        weight_mode: int,
    ) -> None:
        """Accumulate ``+ (1/rho_sc^2) <nu_w, (K_p or D_ksponge) p_in>`` per fluid region."""
        m = self.model
        if weight_mode == 1 and not self._has_f_beta:
            return
        if self.is_cuda:
            import cupy as cp

            sc = self.backend.dtype.type
            total_cells = m.ny_f_cells * m.nz * m.nx
            grid = ((total_cells + self._kc - 1) // self._kc,)
            if self._d_f_grad_scratch is None:
                self._d_f_grad_scratch = cp.empty((m.ny_f_cells, m.nz * m.nx), dtype=cp.float64)
            self._k_f_grad(
                grid,
                (self._op_blk,),
                (
                    p_in,
                    nw_in,
                    self._d_f_grad_scratch,
                    np.int32(weight_mode),
                    np.int32(m.nx),
                    np.int32(m.nz),
                    np.int32(m.ny_f_cells),
                    np.int32(self.Nx),
                    np.int32(self.Nz),
                    sc(m.hx),
                    sc(m.hz),
                    sc(m.beta_sp),
                    self._d_free_p_i8,
                    self._gx_d,
                    self._gz_d,
                    self._f_gy_d,
                    self._d_f_nb,
                    self._d_f_hy,
                    self._d_f_reg,
                    self._d_f_irho_base,
                    freg_scale_d,
                ),
            )
            ey_sums = self._d_f_grad_scratch.sum(axis=1)
            for r, ey_sl in enumerate(self._f_reg_ey_slices):
                g_fdens_d[r] += ey_sums[ey_sl].sum(axis=0)
            return

        deg = m.degree
        p1 = deg + 1
        d1 = self._d1
        d1_t = d1.T
        w3 = self._w3
        idx_x = _gather_cell_axis_indices(m.nx, deg, self.Nx, m.periodic_x)
        idx_z = _gather_cell_axis_indices(m.nz, deg, self.Nz, m.periodic_z)
        inv_hx, inv_hz = 1.0 / m.hx, 1.0 / m.hz
        gx_c = m.gx_node[idx_x]
        gz_c = m.gz_node[idx_z]
        pf = p_in.astype(np.float64, copy=False) * self._f_mask_h
        nf = nw_in.astype(np.float64, copy=False) * self._f_mask_h
        for ey in range(m.ny_f_cells):
            freg = int(self._f_cell_reg[ey])
            yb = int(m.f_cell_node_base[ey])
            hy = float(m.f_cell_hy[ey])
            inv_hy = 1.0 / hy
            vol = m.hx * hy * m.hz * float(m.f_cell_inv_rho[ey])
            if weight_mode == 1:
                gy_c = m.f_gy_node[yb : yb + p1]
                g_sp = (
                    gy_c[None, None, :, None, None]
                    + gz_c[:, None, None, :, None]
                    + gx_c[None, :, None, None, :]
                )
                if not np.any(g_sp != 0.0):
                    continue
                wq = (w3 * (vol * m.beta_sp)) * g_sp
            else:
                wq = w3 * vol
            cp_c = pf[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
            cn_c = nf[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
            dp_x, dn_x = (cp_c @ d1_t) * inv_hx, (cn_c @ d1_t) * inv_hx
            dp_y = np.einsum("qb,efbzk->efqzk", d1, cp_c) * inv_hy
            dn_y = np.einsum("qb,efbzk->efqzk", d1, cn_c) * inv_hy
            dp_z = np.einsum("qb,efybj->efyqj", d1, cp_c) * inv_hz
            dn_z = np.einsum("qb,efybj->efyqj", d1, cn_c) * inv_hz
            dot_g = dp_x * dn_x + dp_y * dn_y + dp_z * dn_z
            g_fdens_d[freg] += float(freg_scale_d[freg]) * float(np.sum(wq * dot_g))

    # ------------------------------------------------------------------
    # Sensor Evaluation & Adjoint Sensor Injection (Zero CSR!)
    # ------------------------------------------------------------------
    def _sample_field_patch(self, field: Any) -> Any:
        # Gather (n_sensors, P1_y, P1_z, P1_x) from (Ny, Nz, Nx)
        return field[
            self._sens_yi_d[:, :, None, None],
            self._sens_zi_d[:, None, :, None],
            self._sens_xi_d[:, None, None, :],
        ]

    def _sensor_inv_rho_dev(self, fluid_density_scale: np.ndarray) -> Any | None:
        """Per-sensor ``1 / fluid_density_scale[r(k)]`` column vector ``(n_sensors, 1)``."""
        if self.observable != "particle_velocity" or not self._sens_freg_indices:
            return None
        inv_arr = np.array(
            [1.0 / float(fluid_density_scale[r]) for r in self._sens_freg_indices],
            dtype=np.float64,
        )
        if np.all(inv_arr == 1.0):
            return None
        return self.backend.from_host(inv_arr)[:, None]

    def _sample_row_dev(
        self, st: list[Any], p_int: Any | None, step: int, inv_sens_rho_d: Any | None
    ) -> Any:
        xp = self.backend.xp
        dt = self.backend.dtype
        dt_s = dt.type
        if self.n_sensors == 0:
            return xp.empty((0,) if self.observable == "pressure" else (0, 3), dtype=dt)

        if self.observable in ("displacement", "velocity"):
            f1, f2, f3 = (
                (st[0], st[1], st[2])
                if self.observable == "displacement"
                else (st[3], st[4], st[5])
            )
            w3 = self._sens_w3_d
            o1 = xp.sum(w3 * self._sample_field_patch(f1), axis=(1, 2, 3))
            o2 = xp.sum(w3 * self._sample_field_patch(f2), axis=(1, 2, 3))
            o3 = xp.sum(w3 * self._sample_field_patch(f3), axis=(1, 2, 3))
            return xp.stack([o1, o2, o3], axis=1)

        if self.observable == "pressure":
            out = xp.sum(self._sens_w3_d * self._sample_field_patch(st[6]), axis=(1, 2, 3))
            if self._sens_pv_d is not None and self._pres_g_steps is not None:
                gk = float(self._pres_g_steps[step])
                if gk != 0.0:
                    out = out + dt_s(gk) * self._sens_pv_d
            return out

        assert p_int is not None
        patch = self._sample_field_patch(p_int)
        vx = xp.sum(self._sens_dw3x_d * patch, axis=(1, 2, 3))
        vy = xp.sum(self._sens_dw3y_d * patch, axis=(1, 2, 3))
        vz = xp.sum(self._sens_dw3z_d * patch, axis=(1, 2, 3))
        out = xp.stack([vx, vy, vz], axis=1)
        if self._sens_pg_d is not None and self._pres_I_steps is not None:
            Ik = float(self._pres_I_steps[step])
            if Ik != 0.0:
                out = out + dt_s(Ik) * self._sens_pg_d
        if inv_sens_rho_d is not None:
            out = out * inv_sens_rho_d
        return out

    def _inject_sensor(
        self,
        lam: list[Any],
        lam_I: Any | None,
        gy_row: Any,
        p_int_at_step: Any | None,
        step: int,
        inv_sens_rho_d: Any | None,
        fluid_density_scale: np.ndarray | None,
        g_fdens_d: Any | None,
    ) -> None:
        if self.n_sensors == 0:
            return
        xp = self.backend.xp

        def _scatter(target: Any, vals: Any) -> None:
            for yi_g, zi_g, xi_g, g_idx in self._sens_group_idx_d:
                target[yi_g, zi_g, xi_g] += vals[g_idx]

        if self.observable in ("displacement", "velocity"):
            off = 0 if self.observable == "displacement" else 3
            w3 = self._sens_w3_d
            for c in range(3):
                _scatter(lam[off + c], gy_row[:, c, None, None, None] * w3)
        elif self.observable == "pressure":
            _scatter(lam[6], gy_row[:, None, None, None] * self._sens_w3_d)
        else:
            assert lam_I is not None
            gy_sc = gy_row * inv_sens_rho_d if inv_sens_rho_d is not None else gy_row
            vals = (
                gy_sc[:, 0, None, None, None] * self._sens_dw3x_d
                + gy_sc[:, 1, None, None, None] * self._sens_dw3y_d
                + gy_sc[:, 2, None, None, None] * self._sens_dw3z_d
            )
            _scatter(lam_I, vals)
            if (
                g_fdens_d is not None
                and p_int_at_step is not None
                and fluid_density_scale is not None
                and self._sens_by_fregion_d
            ):
                base_out = self._sample_row_dev([None] * 8, p_int_at_step, step, None)
                gy_f64 = gy_row.astype(xp.float64)
                base_f64 = base_out.astype(xp.float64)
                for r, s_idx_d in self._sens_by_fregion_d:
                    inv_rf = 1.0 / float(fluid_density_scale[r])
                    g_fdens_d[r] -= (inv_rf * inv_rf) * xp.sum(gy_f64[s_idx_d] * base_f64[s_idx_d])

    # ------------------------------------------------------------------
    # Forward & Backward Core (Matching DifferentiableWaveSolver API)
    # ------------------------------------------------------------------
    def _run_forward_core(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
        src_table: np.ndarray,
    ) -> tuple[Any, list[tuple[list[Any], Any | None]]]:
        xp = self.backend.xp
        dt = self.backend.dtype
        tctx = self._prepare_trial_ctx(
            basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        inv_sens_rho_d = self._sensor_inv_rho_dev(fluid_density_scale)
        out_dev = xp.zeros(self._out_shape, dtype=dt)
        st = self._zeros_state()
        p_int = xp.zeros((self.Ny_f, self.Nz, self.Nx), dtype=dt) if self.need_p_int else None
        out_dev[0] = self._sample_row_dev(st, p_int, 0, inv_sens_rho_d)

        ckpts: list[tuple[list[Any], Any | None]] = []
        K = self.checkpoint_every
        for step_idx in range(self.n_steps):
            if step_idx % K == 0:
                ckpts.append((self._copy_state(st), p_int.copy() if p_int is not None else None))
            st, p_int, _ = self._rk4_step_forward(
                tctx, st, p_int, src_table[step_idx], record_stages=False
            )
            step = step_idx + 1
            if step % self.sample_every == 0:
                out_dev[step // self.sample_every] = self._sample_row_dev(
                    st, p_int, step, inv_sens_rho_d
                )
        return out_dev, ckpts

    def _run_backward_core(
        self,
        grad_out_dev: Any,
        ckpts: list[tuple[list[Any], Any | None]],
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
        src_table: np.ndarray,
        *,
        need_stiff: bool,
        need_basis: bool,
        need_basis_mask: np.ndarray | None,
        need_dens: bool,
        need_damp: bool,
        need_fbulk: bool,
        need_fdens: bool,
        need_src: bool,
    ) -> dict[str, np.ndarray | None]:
        bk = self.backend
        xp = bk.xp
        dt = bk.dtype
        dt_s = dt.type
        tctx = self._prepare_trial_ctx(
            basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        inv_sens_rho_d = self._sensor_inv_rho_dev(fluid_density_scale)

        g_y = grad_out_dev.reshape(self._out_shape)
        g_stiff_d = xp.zeros(self.n_solid_regions, dtype=xp.float64) if need_stiff else None
        g_basis_d = (
            xp.zeros((self.n_solid_regions, self._n_k_basis), dtype=xp.float64)
            if need_basis
            else None
        )
        g_dens_d = xp.zeros(self.n_solid_regions, dtype=xp.float64) if need_dens else None
        g_damp_d = xp.zeros(self.n_solid_regions, dtype=xp.float64) if need_damp else None
        g_fbulk_d = xp.zeros(self.n_fluid_regions, dtype=xp.float64) if need_fbulk else None
        g_fdens_d = xp.zeros(self.n_fluid_regions, dtype=xp.float64) if need_fdens else None
        g_src_d = xp.zeros((self.n_steps, 4), dtype=xp.float64) if need_src else None

        fbulk_inv2 = (
            [1.0 / (float(fluid_bulk_scale[r]) ** 2) for r in range(self.n_fluid_regions)]
            if need_fbulk
            else []
        )
        fbulk_rad_w = (
            [
                0.5
                / (
                    float(fluid_bulk_scale[r])
                    * math.sqrt(float(fluid_bulk_scale[r]) * float(fluid_density_scale[r]))
                )
                for r in range(self.n_fluid_regions)
            ]
            if need_fbulk
            else []
        )
        fdens_inv2 = (
            [1.0 / (float(fluid_density_scale[r]) ** 2) for r in range(self.n_fluid_regions)]
            if need_fdens
            else []
        )
        fdens_rad_w = (
            [
                0.5
                / (
                    float(fluid_density_scale[r])
                    * math.sqrt(float(fluid_bulk_scale[r]) * float(fluid_density_scale[r]))
                )
                for r in range(self.n_fluid_regions)
            ]
            if need_fdens
            else []
        )
        fdens_inv2_d = xp.asarray(fdens_inv2, dtype=xp.float64) if need_fdens else None

        lam = self._zeros_state()
        lam_I = xp.zeros((self.Ny_f, self.Nz, self.Nx), dtype=dt) if self.need_p_int else None
        dt6 = dt_s(self.dt / 6.0)
        w_st = (dt_s(1.0), dt_s(2.0), dt_s(2.0), dt_s(1.0))
        a_prev = (dt_s(0.0), dt_s(0.5 * self.dt), dt_s(0.5 * self.dt), dt_s(self.dt))
        K = self.checkpoint_every
        alpha_sp = self.model.alpha_sp

        # Solid/fluid parameterization mode for strain kernel
        basis_param_mode = 1 if self.parameterization == "isotropic" else 2

        for seg_idx in range(len(ckpts) - 1, -1, -1):
            seg_start = seg_idx * K
            seg_end = min(self.n_steps, seg_start + K)
            st_cur, I_cur = ckpts[seg_idx]
            st_cur = self._copy_state(st_cur)
            I_cur = I_cur.copy() if I_cur is not None else None

            seg_stages: list[list[tuple[list[Any], Any, Any]]] = []
            seg_end_I: list[Any | None] = []
            for s_idx_step in range(seg_start, seg_end):
                st_cur, I_cur, st_list = self._rk4_step_forward(
                    tctx,
                    st_cur,
                    I_cur,
                    src_table[s_idx_step],
                    record_stages=True,
                    save_au=need_dens,
                    save_ap=need_fbulk,
                )
                assert st_list is not None
                seg_stages.append(st_list)
                seg_end_I.append(I_cur)

            for loc in range(seg_end - seg_start - 1, -1, -1):
                step_idx = seg_start + loc
                step = step_idx + 1
                stages = seg_stages.pop()
                end_I = seg_end_I.pop()
                if step % self.sample_every == 0:
                    self._inject_sensor(
                        lam,
                        lam_I,
                        g_y[step // self.sample_every],
                        end_I,
                        step,
                        inv_sens_rho_d,
                        fluid_density_scale,
                        g_fdens_d,
                    )
                z_bar = self._copy_state(lam)
                k_bar = [(dt6 * a) if a is not None else None for a in lam]
                for j in (3, 2, 1, 0):
                    s_j, a_u_j, a_p_j = stages[j]
                    s_bar, nu_v, nu_w = self._rhs_adjoint(tctx, k_bar)
                    if self.need_p_int and lam_I is not None:
                        s_bar[6] += (dt6 * w_st[j]) * lam_I * self._f_mask_d

                    if nu_v is not None:
                        nv1, nv2, nv3 = nu_v
                        su1, su2, su3, sv1, sv2, sv3 = (
                            s_j[0],
                            s_j[1],
                            s_j[2],
                            s_j[3],
                            s_j[4],
                            s_j[5],
                        )
                        if g_stiff_d is not None:
                            self._accum_solid_strain_grad(
                                su1, su2, su3, nv1, nv2, nv3, g_stiff_d, param_mode=0, weight_mode=0
                            )
                            if self._has_s_beta:
                                self._accum_solid_strain_grad(
                                    sv1,
                                    sv2,
                                    sv3,
                                    nv1,
                                    nv2,
                                    nv3,
                                    g_stiff_d,
                                    param_mode=0,
                                    weight_mode=1,
                                )
                        if g_basis_d is not None:
                            self._accum_solid_strain_grad(
                                su1,
                                su2,
                                su3,
                                nv1,
                                nv2,
                                nv3,
                                g_basis_d,
                                param_mode=basis_param_mode,
                                weight_mode=0,
                            )
                            if self._has_s_beta:
                                self._accum_solid_strain_grad(
                                    sv1,
                                    sv2,
                                    sv3,
                                    nv1,
                                    nv2,
                                    nv3,
                                    g_basis_d,
                                    param_mode=basis_param_mode,
                                    weight_mode=1,
                                )
                        if g_dens_d is not None and a_u_j is not None:
                            au1, au2, au3 = a_u_j
                            # Collapse (Nz, Nx) weighted by wz*wx -> 1D (Ny_s,) vector!
                            wzx_f64 = self._wzx_d.astype(xp.float64)
                            prod_a = (
                                nv1.astype(xp.float64) * au1.astype(xp.float64)
                                + nv2.astype(xp.float64) * au2.astype(xp.float64)
                                + nv3.astype(xp.float64) * au3.astype(xp.float64)
                            )
                            y_a = xp.sum(prod_a * wzx_f64[None, :, :], axis=(1, 2))
                            y_sp = None
                            if alpha_sp != 0.0:
                                prod_v = (
                                    nv1.astype(xp.float64) * sv1.astype(xp.float64)
                                    + nv2.astype(xp.float64) * sv2.astype(xp.float64)
                                    + nv3.astype(xp.float64) * sv3.astype(xp.float64)
                                )
                                y_sp = xp.sum(
                                    prod_v
                                    * (alpha_sp * self._s_g_tot_d.astype(xp.float64))
                                    * wzx_f64[None, :, :],
                                    axis=(1, 2),
                                )
                            for r in range(self.n_solid_regions):
                                wyr = self._wy_s_reg_d[r].astype(xp.float64)
                                acc_d = xp.dot(wyr, y_a)
                                if y_sp is not None:
                                    acc_d = acc_d + xp.dot(wyr, y_sp)
                                g_dens_d[r] -= acc_d
                        if g_damp_d is not None and any(self._s_reg_has_visco):
                            self._accum_solid_strain_grad(
                                sv1, sv2, sv3, nv1, nv2, nv3, g_damp_d, param_mode=3, weight_mode=0
                            )
                        if g_src_d is not None:
                            s_acc = xp.zeros((), dtype=xp.float64)
                            if self._fs1_d is not None:
                                s_acc = s_acc + xp.sum(
                                    nv1.astype(xp.float64) * self._fs1_d.astype(xp.float64)
                                )
                            if self._fs2_d is not None:
                                s_acc = s_acc + xp.sum(
                                    nv2.astype(xp.float64) * self._fs2_d.astype(xp.float64)
                                )
                            if self._fs3_d is not None:
                                s_acc = s_acc + xp.sum(
                                    nv3.astype(xp.float64) * self._fs3_d.astype(xp.float64)
                                )
                            g_src_d[step_idx, j] += s_acc

                    if nu_w is not None:
                        sp_j, sw_j = s_j[6], s_j[7]
                        nw_f64 = nu_w.astype(xp.float64)
                        sw_f64 = sw_j.astype(xp.float64)
                        wzx_f64 = self._wzx_d.astype(xp.float64)
                        # Shared radiation contractions <nu_w, D_rad_r w> when needed
                        rad_dots: list[Any] | None = None
                        if (
                            g_fbulk_d is not None or g_fdens_d is not None
                        ) and self.model.has_f_rad:
                            rad_dots = []
                            nw_sw = nw_f64 * sw_f64
                            y_face = xp.sum(nw_sw * wzx_f64[None, :, :], axis=(1, 2))
                            y_xl = xp.sum(
                                nw_sw[:, :, 0] * self._wz_d.astype(xp.float64)[None, :], axis=1
                            )
                            y_xr = xp.sum(
                                nw_sw[:, :, -1] * self._wz_d.astype(xp.float64)[None, :], axis=1
                            )
                            y_zb = xp.sum(
                                nw_sw[:, 0, :] * self._wx_d.astype(xp.float64)[None, :], axis=1
                            )
                            y_zf = xp.sum(
                                nw_sw[:, -1, :] * self._wx_d.astype(xp.float64)[None, :], axis=1
                            )
                            for r in range(self.n_fluid_regions):
                                rd = (
                                    xp.dot(self._rad_y_reg_d[r].astype(xp.float64), y_face)
                                    + xp.dot(self._rad_xl_reg_d[r].astype(xp.float64), y_xl)
                                    + xp.dot(self._rad_xr_reg_d[r].astype(xp.float64), y_xr)
                                    + xp.dot(self._rad_zb_reg_d[r].astype(xp.float64), y_zb)
                                    + xp.dot(self._rad_zf_reg_d[r].astype(xp.float64), y_zf)
                                )
                                rad_dots.append(rd)

                        if g_fbulk_d is not None and a_p_j is not None:
                            y_ap = xp.sum(
                                nw_f64 * a_p_j.astype(xp.float64) * wzx_f64[None, :, :], axis=(1, 2)
                            )
                            y_fsp = (
                                xp.sum(
                                    nw_f64
                                    * sw_f64
                                    * (alpha_sp * self._f_g_tot_d.astype(xp.float64))
                                    * wzx_f64[None, :, :],
                                    axis=(1, 2),
                                )
                                if alpha_sp != 0.0
                                else None
                            )
                            for r in range(self.n_fluid_regions):
                                wyr = self._wy_p_reg_d[r].astype(xp.float64)
                                acc_k = xp.dot(wyr, y_ap)
                                if y_fsp is not None:
                                    acc_k = acc_k + xp.dot(wyr, y_fsp)
                                g_fbulk_d[r] += fbulk_inv2[r] * acc_k
                                if rad_dots is not None:
                                    g_fbulk_d[r] += fbulk_rad_w[r] * rad_dots[r]

                        if g_fdens_d is not None:
                            assert fdens_inv2_d is not None
                            self._accum_fluid_grad_op(
                                sp_j, nu_w, g_fdens_d, fdens_inv2_d, weight_mode=0
                            )
                            if self._has_f_beta:
                                self._accum_fluid_grad_op(
                                    sw_j, nu_w, g_fdens_d, fdens_inv2_d, weight_mode=1
                                )
                            if rad_dots is not None:
                                for r in range(self.n_fluid_regions):
                                    g_fdens_d[r] += fdens_rad_w[r] * rad_dots[r]

                        if g_src_d is not None and self._fp0_d is not None:
                            g_src_d[step_idx, j] += xp.sum(nw_f64 * self._fp0_d.astype(xp.float64))

                    for idx in range(8):
                        if z_bar[idx] is not None:
                            z_bar[idx] += s_bar[idx]
                    if j > 0:
                        c_lam = dt6 * w_st[j - 1]
                        c_prev = a_prev[j]
                        k_bar = [
                            (c_lam * lam[idx] + c_prev * s_bar[idx])
                            if lam[idx] is not None
                            else None
                            for idx in range(8)
                        ]
                lam = z_bar

        if (
            g_fdens_d is not None
            and self.observable == "particle_velocity"
            and self._sens_by_fregion_d
            and self._sens_pg_d is not None
            and self._pres_I_steps is not None
            and float(self._pres_I_steps[0]) != 0.0
        ):
            I0 = float(self._pres_I_steps[0])
            gy0_f64 = g_y[0].astype(xp.float64)
            pg_f64 = self._sens_pg_d.astype(xp.float64)
            for r, s_idx_d in self._sens_by_fregion_d:
                inv_rf = 1.0 / float(fluid_density_scale[r])
                g_fdens_d[r] -= (inv_rf * inv_rf) * I0 * xp.sum(gy0_f64[s_idx_d] * pg_f64[s_idx_d])

        if g_basis_d is not None and need_basis_mask is not None:
            g_basis_d = g_basis_d * bk.from_host(need_basis_mask.astype(np.float64))

        return {
            "stiffness_scale": bk.to_host(g_stiff_d) if g_stiff_d is not None else None,
            "basis_eff": bk.to_host(g_basis_d) if g_basis_d is not None else None,
            "density_scale": bk.to_host(g_dens_d) if g_dens_d is not None else None,
            "damping_scale": bk.to_host(g_damp_d) if g_damp_d is not None else None,
            "fluid_bulk_scale": bk.to_host(g_fbulk_d) if g_fbulk_d is not None else None,
            "fluid_density_scale": bk.to_host(g_fdens_d) if g_fdens_d is not None else None,
            "source_waveform": bk.to_host(g_src_d) if g_src_d is not None else None,
        }

    # ------------------------------------------------------------------
    # 3D Per-Cell Heterogeneous Isotropic Voxel-Field Forward & Adjoint
    # ------------------------------------------------------------------
    def _get_cuda_hetero_solid_op(self) -> Any:
        if self._k_s_op_hetero is None:
            m = self.model
            self._op_mod_hetero = compile_sem_gll_3d_module(
                m.degree,
                self.backend.dtype.name,
                self.device_id,
                use_const_reg=False,
                cell_hetero=True,
                periodic_x=m.periodic_x,
                periodic_z=m.periodic_z,
                has_s_dir=m.has_s_dir,
                has_s_visco=False,
                has_s_beta_sp=self._has_s_beta,
            )
            self._k_s_op_hetero = self._op_mod_hetero.get_function("sem_gll_3d_solid_op")
        return self._k_s_op_hetero

    def _assemble_cell_mass_3d(self, cell_rho: np.ndarray) -> np.ndarray:
        """Assemble exact collocated GLL diagonal lumped mass ``M_s(Ny_s, Nz, Nx)`` from ``cell_rho``."""
        m = self.model
        deg = m.degree
        p1 = deg + 1
        idx_x = _gather_cell_axis_indices(m.nx, deg, self.Nx, m.periodic_x)
        idx_z = _gather_cell_axis_indices(m.nz, deg, self.Nz, m.periodic_z)
        w1 = self._gll_w
        wzx_cell = w1[:, None] * w1[None, :]  # (p1_z, p1_x)
        ms = np.zeros((self.Ny_s, self.Nz, self.Nx), dtype=np.float64)
        for ey in range(m.ny_s_cells):
            yb = int(m.s_cell_node_base[ey])
            vol = m.hx * float(m.s_cell_hy[ey]) * m.hz
            # 2D (Nz, Nx) nodal slab for this ey slice
            slab = np.zeros((self.Nz, self.Nx), dtype=np.float64)
            # (nz, nx, p1_z, p1_x) -> scatter onto (Nz, Nx)
            rho_ey = cell_rho[ey] * vol  # (nz, nx)
            contrib = rho_ey[:, :, None, None] * wzx_cell[None, None, :, :]
            np.add.at(
                slab,
                (idx_z[:, None, :, None], idx_x[None, :, None, :]),
                contrib,
            )
            ms[yb : yb + p1] += w1[:, None, None] * slab[None, :, :]
        return ms

    def _reduce_cell_mass_grad_3d(self, g_ms_node: np.ndarray) -> np.ndarray:
        """Exact adjoint reduction from nodal ``dJ/dM_s`` to per-cell ``dJ/d(cell_rho)``."""
        m = self.model
        deg = m.degree
        p1 = deg + 1
        idx_x = _gather_cell_axis_indices(m.nx, deg, self.Nx, m.periodic_x)
        idx_z = _gather_cell_axis_indices(m.nz, deg, self.Nz, m.periodic_z)
        w3 = self._w3  # (p1_y, p1_z, p1_x)
        g_rho = np.zeros((m.ny_s_cells, m.nz, m.nx), dtype=np.float64)
        for ey in range(m.ny_s_cells):
            yb = int(m.s_cell_node_base[ey])
            vol = m.hx * float(m.s_cell_hy[ey]) * m.hz
            # Gather (nz, nx, p1_y, p1_z, p1_x)
            patch = g_ms_node[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
            g_rho[ey] = vol * np.sum(patch * w3[None, None, :, :, :], axis=(2, 3, 4))
        return g_rho

    def _apply_solid_cell_hetero_cpu(
        self,
        tctx: dict[str, Any],
        u1: Any,
        u2: Any,
        u3: Any,
        v1: Any | None,
        v2: Any | None,
        v3: Any | None,
        *,
        include_k: bool,
        include_d: bool,
    ) -> tuple[Any, Any, Any]:
        """Vectorized NumPy CPU operator for per-3D-cell isotropic ``(lambda, mu)`` fields."""
        m = self.model
        dt = self.backend.dtype
        deg = m.degree
        p1 = deg + 1
        d1 = self._d1
        d1_t = d1.T
        w3 = self._w3
        idx_x = _gather_cell_axis_indices(m.nx, deg, self.Nx, m.periodic_x)
        idx_z = _gather_cell_axis_indices(m.nz, deg, self.Nz, m.periodic_z)
        inv_hx, inv_hz = 1.0 / m.hx, 1.0 / m.hz
        gx_c = m.gx_node[idx_x]
        gz_c = m.gz_node[idx_z]
        cell_lame = tctx["cell_lame"]  # (ny_s_cells, nz, nx, 2)

        r1 = np.zeros((self.Ny_s, self.Nz, self.Nx), dtype=np.float64)
        r2 = np.zeros_like(r1)
        r3 = np.zeros_like(r1)
        do_d = bool(include_d and self._has_s_beta and v1 is not None)
        if not include_k and not do_d:
            return r1.astype(dt), r2.astype(dt), r3.astype(dt)

        def _eval_strains(f1: np.ndarray, f2: np.ndarray, f3: np.ndarray, yb: int, inv_hy: float):
            c1 = f1[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
            c2 = f2[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
            c3 = f3[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
            e0 = (c1 @ d1_t) * inv_hx
            e1 = np.einsum("qb,efbzk->efqzk", d1, c2) * inv_hy
            e2 = np.einsum("qb,efybj->efyqj", d1, c3) * inv_hz
            e3 = (
                np.einsum("qb,efybj->efyqj", d1, c2) * inv_hz
                + np.einsum("qb,efbzk->efqzk", d1, c3) * inv_hy
            )
            e4 = np.einsum("qb,efybj->efyqj", d1, c1) * inv_hz + (c3 @ d1_t) * inv_hx
            e5 = np.einsum("qb,efbzk->efqzk", d1, c1) * inv_hy + (c2 @ d1_t) * inv_hx
            return e0, e1, e2, e3, e4, e5

        u1f = u1.astype(np.float64, copy=False) if include_k else None
        u2f = u2.astype(np.float64, copy=False) if include_k else None
        u3f = u3.astype(np.float64, copy=False) if include_k else None
        v1f = v1.astype(np.float64, copy=False) if do_d else None
        v2f = v2.astype(np.float64, copy=False) if do_d else None
        v3f = v3.astype(np.float64, copy=False) if do_d else None
        if self.model.has_s_dir:
            if include_k:
                assert u1f is not None and u2f is not None and u3f is not None
                u1f = u1f * self._s_mask_h[0]
                u2f = u2f * self._s_mask_h[1]
                u3f = u3f * self._s_mask_h[2]
            if do_d:
                assert v1f is not None and v2f is not None and v3f is not None
                v1f = v1f * self._s_mask_h[0]
                v2f = v2f * self._s_mask_h[1]
                v3f = v3f * self._s_mask_h[2]

        for ey in range(m.ny_s_cells):
            yb = int(m.s_cell_node_base[ey])
            hy = float(m.s_cell_hy[ey])
            inv_hy = 1.0 / hy
            vol = m.hx * hy * m.hz
            lam = cell_lame[ey, :, :, 0][:, :, None, None, None]
            mu = cell_lame[ey, :, :, 1][:, :, None, None, None]
            two_mu = 2.0 * mu
            wq = w3[None, None, :, :, :] * vol

            s0 = s1 = s2 = s3 = s4 = s5 = None
            if include_k:
                assert u1f is not None and u2f is not None and u3f is not None
                e0, e1, e2, e3, e4, e5 = _eval_strains(u1f, u2f, u3f, yb, inv_hy)
                lt = lam * (e0 + e1 + e2)
                s0 = wq * (lt + two_mu * e0)
                s1 = wq * (lt + two_mu * e1)
                s2 = wq * (lt + two_mu * e2)
                s3 = wq * (mu * e3)
                s4 = wq * (mu * e4)
                s5 = wq * (mu * e5)
            if do_d:
                gy_c = m.s_gy_node[yb : yb + p1]
                g_sp = (
                    gy_c[None, None, :, None, None]
                    + gz_c[:, None, None, :, None]
                    + gx_c[None, :, None, None, :]
                )
                if np.any(g_sp != 0.0):
                    assert v1f is not None and v2f is not None and v3f is not None
                    e0, e1, e2, e3, e4, e5 = _eval_strains(v1f, v2f, v3f, yb, inv_hy)
                    wb = wq * (m.beta_sp * g_sp)
                    lt = lam * (e0 + e1 + e2)
                    if s0 is None:
                        s0 = wb * (lt + two_mu * e0)
                        s1 = wb * (lt + two_mu * e1)
                        s2 = wb * (lt + two_mu * e2)
                        s3 = wb * (mu * e3)
                        s4 = wb * (mu * e4)
                        s5 = wb * (mu * e5)
                    else:
                        s0 = s0 + wb * (lt + two_mu * e0)
                        s1 = s1 + wb * (lt + two_mu * e1)
                        s2 = s2 + wb * (lt + two_mu * e2)
                        s3 = s3 + wb * (mu * e3)
                        s4 = s4 + wb * (mu * e4)
                        s5 = s5 + wb * (mu * e5)
            if s0 is None:
                continue

            # Transpose B^T sigma contraction back onto (nz, nx, p1_y, p1_z, p1_x)
            f1_c = (
                (s0 @ d1) * inv_hx
                + np.einsum("qa,efqzk->efazk", d1, s5) * inv_hy
                + np.einsum("qa,efyqj->efyaj", d1, s4) * inv_hz
            )
            f2_c = (
                (s5 @ d1) * inv_hx
                + np.einsum("qa,efqzk->efazk", d1, s1) * inv_hy
                + np.einsum("qa,efyqj->efyaj", d1, s3) * inv_hz
            )
            f3_c = (
                (s4 @ d1) * inv_hx
                + np.einsum("qa,efqzk->efazk", d1, s3) * inv_hy
                + np.einsum("qa,efyqj->efyaj", d1, s2) * inv_hz
            )
            # Scatter (nz, nx, p1_y, p1_z, p1_x) -> (p1_y, Nz, Nx)
            for iy in range(p1):
                np.add.at(
                    r1[yb + iy],
                    (idx_z[:, None, :, None], idx_x[None, :, None, :]),
                    f1_c[:, :, iy, :, :],
                )
                np.add.at(
                    r2[yb + iy],
                    (idx_z[:, None, :, None], idx_x[None, :, None, :]),
                    f2_c[:, :, iy, :, :],
                )
                np.add.at(
                    r3[yb + iy],
                    (idx_z[:, None, :, None], idx_x[None, :, None, :]),
                    f3_c[:, :, iy, :, :],
                )

        if self.model.has_s_dir:
            r1 *= self._s_mask_h[0]
            r2 *= self._s_mask_h[1]
            r3 *= self._s_mask_h[2]
        return r1.astype(dt, copy=False), r2.astype(dt, copy=False), r3.astype(dt, copy=False)

    def _check_cell_field_stability(
        self, cell_lame: np.ndarray, cell_rho: np.ndarray
    ) -> str | None:
        """Certified Proposition 1 stability check for 3D heterogeneous ``(lambda, mu, rho)``."""
        lam = cell_lame[..., 0]
        mu = cell_lame[..., 1]
        k_bulk = lam + (2.0 / 3.0) * mu
        if not (
            np.all(np.isfinite(lam)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(cell_rho))
        ):
            return "Non-finite cell material values"
        if (
            float(np.min(mu)) <= 0.0
            or float(np.min(k_bulk)) <= 0.0
            or float(np.min(cell_rho)) <= 0.0
        ):
            return "Non-positive-definite isotropic elasticity (mu <= 0, K <= 0, or rho <= 0)"

        from wavesimfem.matrix_free.bounds_3d import (
            _collocated_gll_3d_elem_operators,
            _elem_stiffness_matrix_solid_3d,
        )
        from wavesimfem.numerics import RK4_STABILITY_RADIUS, coupled_spectral_radius

        m = self.model
        max_gx = float(np.max(m.gx_node)) if np.any(m.col_has_gx) else 0.0
        max_gz = float(np.max(m.gz_node)) if np.any(m.col_has_gz) else 0.0
        rk_s = 0.0
        rd_s = 0.0
        # Group by unique hy values for O(n_layers) certified Weyl bound
        unique_hy = np.unique(m.s_cell_hy)
        for hy in unique_hy:
            mask = np.abs(m.s_cell_hy - hy) <= 1e-12 * max(1.0, float(hy))
            ey_idx = np.nonzero(mask)[0]
            vol = m.hx * float(hy) * m.hz
            m_ref, d_dx, d_dy, d_dz = _collocated_gll_3d_elem_operators(
                m.hx, float(hy), m.hz, m.degree
            )
            inv_sqrt_m = np.repeat(1.0 / np.sqrt(vol * m_ref), 3)
            # PSD decomposition K_e = K_bulk * K_vol + mu * K_dev -> max(K/rho) & max(mu/rho)
            kb_max = float(np.max(k_bulk[ey_idx] / cell_rho[ey_idx]))
            mu_max = float(np.max(mu[ey_idx] / cell_rho[ey_idx]))
            lam_eff = kb_max - (2.0 / 3.0) * mu_max
            C_max = lame_voigt_3d(lam_eff, mu_max)
            ke = _elem_stiffness_matrix_solid_3d(m_ref, d_dx, d_dy, d_dz, vol, C_max)
            ke_hat = (inv_sqrt_m[:, None] * ke) * inv_sqrt_m[None, :]
            k_eig = float(np.linalg.eigvalsh(ke_hat)[-1])
            rk_s = max(rk_s, k_eig)
            # Sponge upper bound on these cells
            max_gy = 0.0
            for ey in ey_idx:
                yb = int(m.s_cell_node_base[ey])
                max_gy = max(max_gy, float(np.max(m.s_gy_node[yb : yb + m.degree + 1])))
            g_max = max_gx + max_gz + max_gy
            d_eig = m.alpha_sp * g_max + m.beta_sp * g_max * k_eig
            rd_s = max(rd_s, d_eig)

        # Combine with fluid & interface bounds from base model (fluid unchanged, min solid mass!)
        base_b = matrix_free_certified_bounds_3d(m)
        B_K = max(rk_s, float(base_b.get("stiffness_fluid", base_b["stiffness"])))
        B_D = max(rd_s, float(base_b.get("damping_fluid", base_b["damping"])))
        g_gamma = float(base_b["coupling"])
        if g_gamma > 0.0:
            # Conservative interface scaling for minimum cell density ratio relative to base
            min_rho_ratio = float(np.min(cell_rho / m.s_cell_rho[:, None, None]))
            g_gamma = g_gamma / math.sqrt(max(min_rho_ratio, 1e-30))
        omega = coupled_spectral_radius(B_K, B_D, g_gamma)
        dt_lim = RK4_STABILITY_RADIUS / omega if omega > 0.0 else float("inf")
        if self.dt <= dt_lim * (1.0 + 1e-12):
            return None
        return (
            f"Heterogeneous 3D trial violates Proposition 1 stability: "
            f"fixed dt={self.dt:.4e} > certified dt_limit={dt_lim:.4e}"
        )

    def _prepare_cell_field_ctx(
        self,
        cell_lame: np.ndarray,
        cell_rho: np.ndarray,
        *,
        load_p0: np.ndarray | None = None,
        load_u: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None = None,
    ) -> dict[str, Any]:
        bk = self.backend
        dt = bk.dtype
        ctx = self._prepare_trial_ctx(
            self._basis_base.reshape(self.n_solid_regions, self._n_k_basis),
            np.ones(self.n_solid_regions, dtype=np.float64),
            np.zeros(self.n_solid_regions, dtype=np.float64),
            np.ones(self.n_fluid_regions, dtype=np.float64),
            np.ones(self.n_fluid_regions, dtype=np.float64),
        )
        ctx["cell_hetero"] = True
        ctx["cell_lame"] = np.ascontiguousarray(cell_lame, dtype=np.float64)
        ctx["cell_rho"] = np.ascontiguousarray(cell_rho, dtype=np.float64)
        ms_3d = self._assemble_cell_mass_3d(ctx["cell_rho"])
        ctx["inv_ms"] = bk.from_host(1.0 / ms_3d)
        ctx["ms_alpha"] = (
            bk.from_host(self.model.alpha_sp * ms_3d) * self._s_g_tot_d
            if self.model.alpha_sp != 0.0
            else None
        )
        ctx["s_has_d_nondiag"] = bool(self._has_s_beta)
        if self.is_cuda:
            import cupy as cp

            ctx["d_s_D"] = cp.asarray(ctx["cell_lame"], dtype=dt)
        if load_p0 is not None:
            ctx["fp0_d"] = bk.from_host(np.ascontiguousarray(load_p0, dtype=np.float64))
        if load_u is not None:
            if load_u[0] is not None:
                ctx["fs1_d"] = bk.from_host(np.ascontiguousarray(load_u[0], dtype=np.float64))
            if load_u[1] is not None:
                ctx["fs2_d"] = bk.from_host(np.ascontiguousarray(load_u[1], dtype=np.float64))
            if load_u[2] is not None:
                ctx["fs3_d"] = bk.from_host(np.ascontiguousarray(load_u[2], dtype=np.float64))
        return ctx

    def make_acoustic_point_load(
        self,
        x0: float,
        y0: float,
        z0: float,
        width: float,
        amplitude: float = 1.0,
    ) -> np.ndarray:
        """Build physical fluid volume-source vector ``load_p0(Ny_f, Nz, Nx)`` for multi-shot FWI."""
        m = self.model
        if not self.has_fluid:
            raise ValueError("Model has no fluid phase for acoustic point source")
        if (
            isinstance(width, (bool, np.bool_))
            or not math.isfinite(float(width))
            or float(width) <= 0.0
        ):
            raise ValueError(f"width must be finite and positive, got {width!r}")
        deg = m.degree
        # Fluid nodal coordinates along x, z, y (_gll_1d returns nodes in [0, 1])
        u_gll, _, _ = _gll_1d(deg)
        x_nodes = np.empty(self.Nx, dtype=np.float64)
        for ex in range(m.nx):
            for ix in range(deg + 1):
                gi = (ex * deg + ix) % self.Nx if m.periodic_x else ex * deg + ix
                x_nodes[gi] = (ex + u_gll[ix]) * m.hx
        z_nodes = np.empty(self.Nz, dtype=np.float64)
        for ez in range(m.nz):
            for iz in range(deg + 1):
                gk = (ez * deg + iz) % self.Nz if m.periodic_z else ez * deg + iz
                z_nodes[gk] = (ez + u_gll[iz]) * m.hz
        y_nodes = np.empty(self.Ny_f, dtype=np.float64)
        for rs in m.regions:
            if not rs.is_fluid:
                continue
            for ey_loc in range(rs.ny):
                base = rs.node_row_start + ey_loc * deg
                for iy in range(deg + 1):
                    y_nodes[base + iy] = rs.y_bot + (ey_loc + u_gll[iy]) * rs.hy

        sigma = float(width) / 3.0
        inv_2s2 = 0.5 / (sigma * sigma)
        gx = np.exp(-((x_nodes - float(x0)) ** 2) * inv_2s2)
        gz = np.exp(-((z_nodes - float(z0)) ** 2) * inv_2s2)
        gy = np.exp(-((y_nodes - float(y0)) ** 2) * inv_2s2)
        # Physical integrated volume load: int phi_i * G(x) dV = w_vol_i * G(x_i)
        # In fluid, wy_p = (vol_y / K) * w_y -> recover pure geometric volume weight!
        wy_geom = np.zeros(self.Ny_f, dtype=np.float64)
        w1 = self._gll_w
        for ey in range(m.ny_f_cells):
            yb = int(m.f_cell_node_base[ey])
            wy_geom[yb : yb + deg + 1] += float(m.f_cell_hy[ey]) * w1
        vol_3d = wy_geom[:, None, None] * m.wz[None, :, None] * m.wx[None, None, :]
        g3 = gy[:, None, None] * gz[None, :, None] * gx[None, None, :]
        # Normalize Gaussian spatial integral to unit monopole strength
        denom = float(np.sum(g3 * vol_3d))
        if denom > 0.0:
            load = (float(amplitude) / denom) * (g3 * vol_3d) * self._f_mask_h
        else:
            load = np.zeros_like(g3)
        return load

    def forward_cell_field(
        self,
        cell_lame: Any,
        cell_rho: Any | None = None,
        *,
        source_waveform: Any | None = None,
        load_p0: np.ndarray | None = None,
        load_u: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None = None,
        check_stability: bool = True,
    ) -> Any:
        """Differentiable 3D forward pass over per-cell isotropic ``(lambda, mu)`` and ``rho`` fields.

        Parameters
        ----------
        cell_lame : torch.Tensor
            Shape ``(ny_s_cells, nz, nx, 2)`` containing ``(lambda, mu)`` per 3D solid cell [Pa].
        cell_rho : torch.Tensor, optional
            Shape ``(ny_s_cells, nz, nx)`` containing density per 3D solid cell [kg/m^3].
            Defaults to the base model's solid cell densities.
        source_waveform : np.ndarray or torch.Tensor, optional
            Stage-sampled source table ``(n_steps, 4)`` or ``(n_steps, 4, 2)`` (or 1D ``(n_steps,)``).
        load_p0 : np.ndarray, optional
            Override physical fluid volume load ``(Ny_f, Nz, Nx)`` for multi-shot FWI.
        load_u : tuple of 3 optional np.ndarray, optional
            Override physical solid volume loads ``(fs1, fs2, fs3)``.
        """
        import torch

        from wavesimfem.autograd import StabilityBoundError, _wrap_torch_cuda_stream

        m = self.model
        if not self.has_solid:
            raise ValueError("forward_cell_field requires a solid phase")
        if np.any(self._s_reg_has_visco):
            raise ValueError(
                "forward_cell_field does not support viscoelastic solid regions (Cv != 0)"
            )
        if isinstance(source_waveform, torch.Tensor) and source_waveform.requires_grad:
            raise ValueError(
                "forward_cell_field does not support differentiating with respect to "
                "source_waveform; detach source_waveform or use forward() for source inversion."
            )
        if self.has_pres_field and source_waveform is not None:
            raise ValueError(
                "Overriding source_waveform with a Dirichlet-lifted acoustic_pressure source is "
                "not supported in forward_cell_field; use acoustic_volume or "
                "acoustic_normal_acceleration."
            )
        expected_lame = (m.ny_s_cells, m.nz, m.nx, 2)
        expected_rho = (m.ny_s_cells, m.nz, m.nx)
        t_dtype = torch.float32 if self.precision == "single" else torch.float64
        t_dev = torch.device(f"cuda:{self.device_id}") if self.is_cuda else torch.device("cpu")

        if cell_rho is None:
            rho_default = np.broadcast_to(m.s_cell_rho[:, None, None], expected_rho).copy()
            cell_rho_t = torch.as_tensor(rho_default, dtype=t_dtype, device=t_dev)
        else:
            cell_rho_t = cell_rho

        if tuple(cell_lame.shape) != expected_lame:
            raise ValueError(
                f"cell_lame must have shape {expected_lame}, got {tuple(cell_lame.shape)}"
            )
        if tuple(cell_rho_t.shape) != expected_rho:
            raise ValueError(
                f"cell_rho must have shape {expected_rho}, got {tuple(cell_rho_t.shape)}"
            )

        if source_waveform is None:
            src_tbl = self._default_src_table
        else:
            sw = (
                source_waveform.detach().to(device="cpu", dtype=torch.float64).numpy()
                if isinstance(source_waveform, torch.Tensor)
                else np.asarray(source_waveform, dtype=np.float64)
            )
            if sw.ndim == 1:
                if sw.shape != (self.n_steps,):
                    raise ValueError(
                        f"Expected 1D source_waveform shape {(self.n_steps,)}, got {sw.shape}"
                    )
                src_tbl = np.zeros((self.n_steps, 4, 2), dtype=np.float64)
                src_tbl[:, :, 0] = sw[:, None]
            elif sw.ndim == 2:
                if sw.shape != (self.n_steps, 4):
                    raise ValueError(
                        f"Expected 2D source_waveform shape {(self.n_steps, 4)}, got {sw.shape}"
                    )
                src_tbl = np.zeros((self.n_steps, 4, 2), dtype=np.float64)
                src_tbl[:, :, 0] = sw
            elif sw.ndim == 3 and sw.shape[0] == self.n_steps and sw.shape[1] == 4:
                src_tbl = np.asarray(sw, dtype=np.float64)
            else:
                raise ValueError(
                    f"Expected source_waveform shape {(self.n_steps,)}, {(self.n_steps, 4)}, "
                    f"or {(self.n_steps, 4, 2)}, got {sw.shape}"
                )

        solver = self

        class _CellFieldAdjointFn3D(torch.autograd.Function):
            @staticmethod
            def forward(ctx: Any, lame_in: Any, rho_in: Any) -> Any:
                lame_np = (
                    lame_in.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
                )
                rho_np = rho_in.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
                msg: str | None = (
                    "Non-finite source_waveform" if not np.all(np.isfinite(src_tbl)) else None
                )
                if msg is None and check_stability:
                    msg = solver._check_cell_field_stability(lame_np, rho_np)
                if msg is not None:
                    if solver.out_of_box_mode == "raise":
                        raise StabilityBoundError(msg)
                    ctx.oob = True
                    ctx.oob_mode = solver.out_of_box_mode
                    ctx.lame_meta = (lame_in.shape, lame_in.dtype, lame_in.device)
                    ctx.rho_meta = (rho_in.shape, rho_in.dtype, rho_in.device)
                    fill_val = float("inf") if solver.out_of_box_mode == "inf" else float("nan")
                    return torch.full(solver._out_shape, fill_val, dtype=t_dtype, device=t_dev)

                ctx.oob = False
                ctx.lame_np = lame_np
                ctx.rho_np = rho_np
                ctx.lame_meta = (lame_in.shape, lame_in.dtype, lame_in.device)
                ctx.rho_meta = (rho_in.shape, rho_in.dtype, rho_in.device)

                bk = solver.backend
                xp = bk.xp
                dt = bk.dtype
                with bk.context():
                    stream_ctx = (
                        _wrap_torch_cuda_stream(
                            xp, torch.cuda.current_stream(solver.device_id), solver.device_id
                        )
                        if solver.is_cuda
                        else nullcontext()
                    )
                    with stream_ctx:
                        tctx = solver._prepare_cell_field_ctx(
                            lame_np, rho_np, load_p0=load_p0, load_u=load_u
                        )
                        out_dev = xp.zeros(solver._out_shape, dtype=dt)
                        st = solver._zeros_state()
                        p_int = (
                            xp.zeros((solver.Ny_f, solver.Nz, solver.Nx), dtype=dt)
                            if solver.need_p_int
                            else None
                        )
                        out_dev[0] = solver._sample_row_dev(st, p_int, 0, None)
                        ckpts: list[tuple[list[Any], Any | None]] = []
                        K = solver.checkpoint_every
                        for step_idx in range(solver.n_steps):
                            if step_idx % K == 0:
                                ckpts.append(
                                    (
                                        solver._copy_state(st),
                                        p_int.copy() if p_int is not None else None,
                                    )
                                )
                            st, p_int, _ = solver._rk4_step_forward(
                                tctx, st, p_int, src_tbl[step_idx], record_stages=False
                            )
                            step = step_idx + 1
                            if step % solver.sample_every == 0:
                                out_dev[step // solver.sample_every] = solver._sample_row_dev(
                                    st, p_int, step, None
                                )
                        ctx.ckpts = ckpts
                        if solver.is_cuda:
                            return torch.from_dlpack(xp.ascontiguousarray(out_dev))
                        return torch.from_numpy(np.ascontiguousarray(out_dev)).clone()

            @staticmethod
            def backward(ctx: Any, grad_output: Any) -> tuple[Any, Any]:
                need_lame, need_rho = ctx.needs_input_grad
                if ctx.oob:
                    g_fill = 0.0 if getattr(ctx, "oob_mode", "nan") == "inf" else float("nan")
                    gl = (
                        torch.full(
                            ctx.lame_meta[0],
                            g_fill,
                            dtype=ctx.lame_meta[1],
                            device=ctx.lame_meta[2],
                        )
                        if need_lame
                        else None
                    )
                    gr = (
                        torch.full(
                            ctx.rho_meta[0],
                            g_fill,
                            dtype=ctx.rho_meta[1],
                            device=ctx.rho_meta[2],
                        )
                        if need_rho
                        else None
                    )
                    return gl, gr

                bk = solver.backend
                xp = bk.xp
                dt = bk.dtype
                dt_s = dt.type
                alpha_sp = solver.model.alpha_sp

                g_out_t = (
                    grad_output.detach().to(device=t_dev, dtype=t_dtype).contiguous()
                    if solver.is_cuda
                    else None
                )
                with bk.context():
                    stream_ctx = (
                        _wrap_torch_cuda_stream(
                            xp, torch.cuda.current_stream(solver.device_id), solver.device_id
                        )
                        if solver.is_cuda
                        else nullcontext()
                    )
                    with stream_ctx:
                        if solver.is_cuda:
                            assert g_out_t is not None
                            grad_dev = xp.from_dlpack(g_out_t)
                        else:
                            grad_dev = (
                                grad_output.detach()
                                .to(device="cpu", dtype=t_dtype)
                                .contiguous()
                                .numpy()
                            )
                        tctx = solver._prepare_cell_field_ctx(
                            ctx.lame_np, ctx.rho_np, load_p0=load_p0, load_u=load_u
                        )
                        g_y = grad_dev.reshape(solver._out_shape)
                        g_lame_d = (
                            xp.zeros((m.ny_s_cells, m.nz, m.nx, 2), dtype=xp.float64)
                            if need_lame
                            else None
                        )
                        g_ms_node_d = (
                            xp.zeros((solver.Ny_s, solver.Nz, solver.Nx), dtype=xp.float64)
                            if need_rho
                            else None
                        )
                        lam = solver._zeros_state()
                        lam_I = (
                            xp.zeros((solver.Ny_f, solver.Nz, solver.Nx), dtype=dt)
                            if solver.need_p_int
                            else None
                        )
                        dt6 = dt_s(solver.dt / 6.0)
                        w_st = (dt_s(1.0), dt_s(2.0), dt_s(2.0), dt_s(1.0))
                        a_prev = (
                            dt_s(0.0),
                            dt_s(0.5 * solver.dt),
                            dt_s(0.5 * solver.dt),
                            dt_s(solver.dt),
                        )
                        K = solver.checkpoint_every
                        ckpts = ctx.ckpts

                        for seg_idx in range(len(ckpts) - 1, -1, -1):
                            seg_start = seg_idx * K
                            seg_end = min(solver.n_steps, seg_start + K)
                            st_cur, I_cur = ckpts[seg_idx]
                            st_cur = solver._copy_state(st_cur)
                            I_cur = I_cur.copy() if I_cur is not None else None
                            seg_stages = []
                            seg_end_I = []
                            for s_idx_step in range(seg_start, seg_end):
                                st_cur, I_cur, st_list = solver._rk4_step_forward(
                                    tctx,
                                    st_cur,
                                    I_cur,
                                    src_tbl[s_idx_step],
                                    record_stages=True,
                                    save_au=need_rho,
                                    save_ap=False,
                                )
                                seg_stages.append(st_list)
                                seg_end_I.append(I_cur)

                            for loc in range(seg_end - seg_start - 1, -1, -1):
                                step_idx = seg_start + loc
                                step = step_idx + 1
                                stages = seg_stages.pop()
                                end_I = seg_end_I.pop()
                                if step % solver.sample_every == 0:
                                    solver._inject_sensor(
                                        lam,
                                        lam_I,
                                        g_y[step // solver.sample_every],
                                        end_I,
                                        step,
                                        None,
                                        None,
                                        None,
                                    )
                                z_bar = solver._copy_state(lam)
                                k_bar = [(dt6 * a) if a is not None else None for a in lam]
                                for j in (3, 2, 1, 0):
                                    s_j, a_u_j, _ = stages[j]
                                    s_bar, nu_v, _ = solver._rhs_adjoint(tctx, k_bar)
                                    if solver.need_p_int and lam_I is not None:
                                        s_bar[6] += (dt6 * w_st[j]) * lam_I * solver._f_mask_d
                                    if nu_v is not None:
                                        nv1, nv2, nv3 = nu_v
                                        su1, su2, su3, sv1, sv2, sv3 = (
                                            s_j[0],
                                            s_j[1],
                                            s_j[2],
                                            s_j[3],
                                            s_j[4],
                                            s_j[5],
                                        )
                                        if g_lame_d is not None:
                                            solver._accum_solid_strain_grad(
                                                su1,
                                                su2,
                                                su3,
                                                nv1,
                                                nv2,
                                                nv3,
                                                g_lame_d,
                                                param_mode=4,
                                                weight_mode=0,
                                            )
                                            if solver._has_s_beta:
                                                solver._accum_solid_strain_grad(
                                                    sv1,
                                                    sv2,
                                                    sv3,
                                                    nv1,
                                                    nv2,
                                                    nv3,
                                                    g_lame_d,
                                                    param_mode=4,
                                                    weight_mode=1,
                                                )
                                        if g_ms_node_d is not None and a_u_j is not None:
                                            au1, au2, au3 = a_u_j
                                            g_ms_node_d -= (
                                                nv1.astype(xp.float64) * au1.astype(xp.float64)
                                                + nv2.astype(xp.float64) * au2.astype(xp.float64)
                                                + nv3.astype(xp.float64) * au3.astype(xp.float64)
                                            )
                                            if alpha_sp != 0.0:
                                                g_ms_node_d -= (
                                                    alpha_sp * solver._s_g_tot_d.astype(xp.float64)
                                                ) * (
                                                    nv1.astype(xp.float64) * sv1.astype(xp.float64)
                                                    + nv2.astype(xp.float64)
                                                    * sv2.astype(xp.float64)
                                                    + nv3.astype(xp.float64)
                                                    * sv3.astype(xp.float64)
                                                )
                                    for idx in range(8):
                                        if z_bar[idx] is not None:
                                            z_bar[idx] += s_bar[idx]
                                    if j > 0:
                                        c_lam = dt6 * w_st[j - 1]
                                        c_prev = a_prev[j]
                                        k_bar = [
                                            (c_lam * lam[idx] + c_prev * s_bar[idx])
                                            if lam[idx] is not None
                                            else None
                                            for idx in range(8)
                                        ]
                                lam = z_bar

                        g_lame_out = None
                        if g_lame_d is not None:
                            g_lame_h = bk.to_host(g_lame_d)
                            g_lame_out = torch.as_tensor(
                                g_lame_h, dtype=ctx.lame_meta[1], device=ctx.lame_meta[2]
                            ).reshape(ctx.lame_meta[0])
                        g_rho_out = None
                        if g_ms_node_d is not None:
                            g_rho_h = solver._reduce_cell_mass_grad_3d(bk.to_host(g_ms_node_d))
                            g_rho_out = torch.as_tensor(
                                g_rho_h, dtype=ctx.rho_meta[1], device=ctx.rho_meta[2]
                            ).reshape(ctx.rho_meta[0])
                        return g_lame_out, g_rho_out

        return _CellFieldAdjointFn3D.apply(cell_lame, cell_rho_t)
