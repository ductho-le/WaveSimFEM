"""CUDA RawModule kernels and Voigt index tables for 3D matrix-free adjoint."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from wavesimfem.device import ensure_cuda_dll_directories
from wavesimfem.materials import _gll_1d
from wavesimfem.matrix_free.kernels._sem_gll_3d import sem_gll_3d_block_size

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
    # min_blks=1 avoids hard 128-reg spills on Hopper SM 9.0 / CUDA 13.x while
    # allowing 2 blocks/SM dynamically whenever the compiler fits within 128 regs.
    lb = f"__launch_bounds__({blk}, 1)" if dtype_name == "float64" else ""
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
