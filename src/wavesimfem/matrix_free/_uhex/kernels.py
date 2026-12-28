"""On-the-fly curved Jacobian 3-shared-array CUDA C kernels and compiler for Q1-Q4 hex3d."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from wavesimfem.device import DeviceInfo, ensure_cuda_dll_directories
from wavesimfem.matrix_free._uhex.mesh import _gll_1d_m11
from wavesimfem.matrix_free.kernels._sem_gll_3d import sem_gll_3d_block_size

# ---------------------------------------------------------------------------
# On-the-Fly Curved Jacobian 3-Shared-Array CUDA Kernel Source (Q1-Q4)
# ---------------------------------------------------------------------------
_UHEX_3D_CUDA_BODY = r"""
#define P3 (P1 * P1 * P1)

__device__ __forceinline__ void invert_3x3(
    REAL j00, REAL j01, REAL j02,
    REAL j10, REAL j11, REAL j12,
    REAL j20, REAL j21, REAL j22,
    REAL &det,
    REAL &i00, REAL &i01, REAL &i02,
    REAL &i10, REAL &i11, REAL &i12,
    REAL &i20, REAL &i21, REAL &i22
) {
    const REAL c00 = j11 * j22 - j12 * j21;
    const REAL c01 = -(j10 * j22 - j12 * j20);
    const REAL c02 = j10 * j21 - j11 * j20;
    const REAL c10 = -(j01 * j22 - j02 * j21);
    const REAL c11 = j00 * j22 - j02 * j20;
    const REAL c12 = -(j00 * j21 - j01 * j20);
    const REAL c20 = j01 * j12 - j02 * j11;
    const REAL c21 = -(j00 * j12 - j02 * j10);
    const REAL c22 = j00 * j11 - j01 * j10;
    det = j00 * c00 + j01 * c01 + j02 * c02;
    const REAL inv_d = (REAL)1.0 / det;
    i00 = c00 * inv_d; i01 = c10 * inv_d; i02 = c20 * inv_d;
    i10 = c01 * inv_d; i11 = c11 * inv_d; i12 = c21 * inv_d;
    i20 = c02 * inv_d; i21 = c12 * inv_d; i22 = c22 * inv_d;
}

__global__ LAUNCH_BOUNDS_OP void uhex_3d_solid_op(
    const REAL* __restrict__ U1, const REAL* __restrict__ U2, const REAL* __restrict__ U3,
    const REAL* __restrict__ V1, const REAL* __restrict__ V2, const REAL* __restrict__ V3,
    REAL* __restrict__ R1, REAL* __restrict__ R2, REAL* __restrict__ R3,
    const REAL* __restrict__ coords,
    const int* __restrict__ conn,
    const int* __restrict__ color_cells,
    const int* __restrict__ cell_reg,
    const signed char* __restrict__ cell_visco,
    const signed char* __restrict__ cell_sponge,
    const REAL* __restrict__ reg_D,
    const REAL* __restrict__ reg_Dv,
    const REAL* __restrict__ inv_sqrt_m,
    const signed char* __restrict__ free_u,
    const REAL* __restrict__ gamma_node,
    int n_color_cells,
    int mode,  // 0=K(U), 1=D(V), 2=K(U)+D(V)
    REAL beta_sp
) {
    __shared__ REAL sh0[KC * P3];
    __shared__ REAL sh1[KC * P3];
    __shared__ REAL sh2[KC * P3];

    const int tid = threadIdx.x;
    const int lc = tid / P3;
    const int lnode = tid - lc * P3;
    const int c_slot = blockIdx.x * KC + lc;
    const int valid = (c_slot < n_color_cells);

    const int iz = lnode / (P1 * P1);
    const int rem_z = lnode - iz * (P1 * P1);
    const int iy = rem_z / P1;
    const int ix = rem_z - iy * P1;
    const int c_base = lc * P3;

    int cid = 0;
    int nid = 0;
    if (valid) {
        cid = color_cells[c_slot];
        nid = conn[(size_t)cid * P3 + lnode];
        #if PER_CELL_COORDS
        const size_t c_idx = ((size_t)cid * P3 + lnode) * 3;
        sh0[tid] = coords[c_idx + 0];
        sh1[tid] = coords[c_idx + 1];
        sh2[tid] = coords[c_idx + 2];
        #else
        sh0[tid] = coords[(size_t)nid * 3 + 0];
        sh1[tid] = coords[(size_t)nid * 3 + 1];
        sh2[tid] = coords[(size_t)nid * 3 + 2];
        #endif
    } else {
        sh0[tid] = (REAL)0.0; sh1[tid] = (REAL)0.0; sh2[tid] = (REAL)0.0;
    }
    __syncthreads();

    // Compute curved 3x3 Jacobian J and inverse on-the-fly in registers!
    REAL j00 = (REAL)0.0, j01 = (REAL)0.0, j02 = (REAL)0.0;
    REAL j10 = (REAL)0.0, j11 = (REAL)0.0, j12 = (REAL)0.0;
    REAL j20 = (REAL)0.0, j21 = (REAL)0.0, j22 = (REAL)0.0;
    if (valid) {
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            const REAL dx = GLL_D[ix * P1 + a];
            const int idx_x = c_base + (iz * P1 + iy) * P1 + a;
            j00 += dx * sh0[idx_x]; j10 += dx * sh1[idx_x]; j20 += dx * sh2[idx_x];

            const REAL dy = GLL_D[iy * P1 + a];
            const int idx_y = c_base + (iz * P1 + a) * P1 + ix;
            j01 += dy * sh0[idx_y]; j11 += dy * sh1[idx_y]; j21 += dy * sh2[idx_y];

            const REAL dz = GLL_D[iz * P1 + a];
            const int idx_z = c_base + (a * P1 + iy) * P1 + ix;
            j02 += dz * sh0[idx_z]; j12 += dz * sh1[idx_z]; j22 += dz * sh2[idx_z];
        }
    }
    REAL det = (REAL)1.0;
    REAL i00 = (REAL)1.0, i01 = (REAL)0.0, i02 = (REAL)0.0;
    REAL i10 = (REAL)0.0, i11 = (REAL)1.0, i12 = (REAL)0.0;
    REAL i20 = (REAL)0.0, i21 = (REAL)0.0, i22 = (REAL)1.0;
    if (valid) {
        invert_3x3(j00, j01, j02, j10, j11, j12, j20, j21, j22,
                   det, i00, i01, i02, i10, i11, i12, i20, i21, i22);
    }

    REAL p00 = (REAL)0.0, p01 = (REAL)0.0, p02 = (REAL)0.0;
    REAL p10 = (REAL)0.0, p11 = (REAL)0.0, p12 = (REAL)0.0;
    REAL p20 = (REAL)0.0, p21 = (REAL)0.0, p22 = (REAL)0.0;

    const int reg = valid ? cell_reg[cid] : 0;
    const REAL inv_m = valid ? inv_sqrt_m[nid] : (REAL)0.0;
    const REAL m0 = (valid && HAS_S_DIR) ? (REAL)free_u[(size_t)nid * 3 + 0] : (REAL)1.0;
    const REAL m1 = (valid && HAS_S_DIR) ? (REAL)free_u[(size_t)nid * 3 + 1] : (REAL)1.0;
    const REAL m2 = (valid && HAS_S_DIR) ? (REAL)free_u[(size_t)nid * 3 + 2] : (REAL)1.0;
    const REAL wdet = valid ? (GLL_W[ix] * GLL_W[iy] * GLL_W[iz] * det) : (REAL)0.0;

    // Pass 1: Stiffness K(U)
    if (mode == 0 || mode == 2) {
        __syncthreads();
        if (valid) {
            sh0[tid] = U1[nid] * inv_m * m0;
            sh1[tid] = U2[nid] * inv_m * m1;
            sh2[tid] = U3[nid] * inv_m * m2;
        }
        __syncthreads();
        if (valid) {
            REAL ux_x = (REAL)0.0, ux_y = (REAL)0.0, ux_z = (REAL)0.0;
            REAL uy_x = (REAL)0.0, uy_y = (REAL)0.0, uy_z = (REAL)0.0;
            REAL uz_x = (REAL)0.0, uz_y = (REAL)0.0, uz_z = (REAL)0.0;
            #pragma unroll
            for (int a = 0; a < P1; ++a) {
                const REAL dx = GLL_D[ix * P1 + a];
                const int idx_x = c_base + (iz * P1 + iy) * P1 + a;
                ux_x += dx * sh0[idx_x]; uy_x += dx * sh1[idx_x]; uz_x += dx * sh2[idx_x];

                const REAL dy = GLL_D[iy * P1 + a];
                const int idx_y = c_base + (iz * P1 + a) * P1 + ix;
                ux_y += dy * sh0[idx_y]; uy_y += dy * sh1[idx_y]; uz_y += dy * sh2[idx_y];

                const REAL dz = GLL_D[iz * P1 + a];
                const int idx_z = c_base + (a * P1 + iy) * P1 + ix;
                ux_z += dz * sh0[idx_z]; uy_z += dz * sh1[idx_z]; uz_z += dz * sh2[idx_z];
            }
            const REAL g00 = ux_x * i00 + ux_y * i10 + ux_z * i20;
            const REAL g01 = ux_x * i01 + ux_y * i11 + ux_z * i21;
            const REAL g02 = ux_x * i02 + ux_y * i12 + ux_z * i22;
            const REAL g10 = uy_x * i00 + uy_y * i10 + uy_z * i20;
            const REAL g11 = uy_x * i01 + uy_y * i11 + uy_z * i21;
            const REAL g12 = uy_x * i02 + uy_y * i12 + uy_z * i22;
            const REAL g20 = uz_x * i00 + uz_y * i10 + uz_z * i20;
            const REAL g21 = uz_x * i01 + uz_y * i11 + uz_z * i21;
            const REAL g22 = uz_x * i02 + uz_y * i12 + uz_z * i22;

            const REAL e0 = g00, e1 = g11, e2 = g22;
            const REAL e3 = g12 + g21, e4 = g02 + g20, e5 = g01 + g10;
            const REAL* D = reg_D + reg * 21;
            const REAL s0 = D[0]*e0 + D[1]*e1 + D[2]*e2 + D[3]*e3 + D[4]*e4 + D[5]*e5;
            const REAL s1 = D[1]*e0 + D[6]*e1 + D[7]*e2 + D[8]*e3 + D[9]*e4 + D[10]*e5;
            const REAL s2 = D[2]*e0 + D[7]*e1 + D[11]*e2 + D[12]*e3 + D[13]*e4 + D[14]*e5;
            const REAL s3 = D[3]*e0 + D[8]*e1 + D[12]*e2 + D[15]*e3 + D[16]*e4 + D[17]*e5;
            const REAL s4 = D[4]*e0 + D[9]*e1 + D[13]*e2 + D[16]*e3 + D[18]*e4 + D[19]*e5;
            const REAL s5 = D[5]*e0 + D[10]*e1 + D[14]*e2 + D[17]*e3 + D[19]*e4 + D[20]*e5;

            p00 += wdet * (s0 * i00 + s5 * i01 + s4 * i02);
            p01 += wdet * (s0 * i10 + s5 * i11 + s4 * i12);
            p02 += wdet * (s0 * i20 + s5 * i21 + s4 * i22);
            p10 += wdet * (s5 * i00 + s1 * i01 + s3 * i02);
            p11 += wdet * (s5 * i10 + s1 * i11 + s3 * i12);
            p12 += wdet * (s5 * i20 + s1 * i21 + s3 * i22);
            p20 += wdet * (s4 * i00 + s3 * i01 + s2 * i02);
            p21 += wdet * (s4 * i10 + s3 * i11 + s2 * i12);
            p22 += wdet * (s4 * i20 + s3 * i21 + s2 * i22);
        }
    }

    // Pass 2: Viscoelastic + beta-sponge damping D(V)
    if (mode == 1 || mode == 2) {
        const int hv = valid ? (int)cell_visco[cid] : 0;
        const int hsp = valid ? (int)cell_sponge[cid] : 0;
        const REAL bg = (valid && hsp != 0 && beta_sp != (REAL)0.0)
            ? (beta_sp * gamma_node[nid])
            : (REAL)0.0;
        __syncthreads();
        if (valid) {
            sh0[tid] = V1[nid] * inv_m * m0;
            sh1[tid] = V2[nid] * inv_m * m1;
            sh2[tid] = V3[nid] * inv_m * m2;
        }
        __syncthreads();
        if (valid && (hv != 0 || bg != (REAL)0.0)) {
            REAL vx_x = (REAL)0.0, vx_y = (REAL)0.0, vx_z = (REAL)0.0;
            REAL vy_x = (REAL)0.0, vy_y = (REAL)0.0, vy_z = (REAL)0.0;
            REAL vz_x = (REAL)0.0, vz_y = (REAL)0.0, vz_z = (REAL)0.0;
            #pragma unroll
            for (int a = 0; a < P1; ++a) {
                const REAL dx = GLL_D[ix * P1 + a];
                const int idx_x = c_base + (iz * P1 + iy) * P1 + a;
                vx_x += dx * sh0[idx_x]; vy_x += dx * sh1[idx_x]; vz_x += dx * sh2[idx_x];

                const REAL dy = GLL_D[iy * P1 + a];
                const int idx_y = c_base + (iz * P1 + a) * P1 + ix;
                vx_y += dy * sh0[idx_y]; vy_y += dy * sh1[idx_y]; vz_y += dy * sh2[idx_y];

                const REAL dz = GLL_D[iz * P1 + a];
                const int idx_z = c_base + (a * P1 + iy) * P1 + ix;
                vx_z += dz * sh0[idx_z]; vy_z += dz * sh1[idx_z]; vz_z += dz * sh2[idx_z];
            }
            const REAL g00 = vx_x * i00 + vx_y * i10 + vx_z * i20;
            const REAL g01 = vx_x * i01 + vx_y * i11 + vx_z * i21;
            const REAL g02 = vx_x * i02 + vx_y * i12 + vx_z * i22;
            const REAL g10 = vy_x * i00 + vy_y * i10 + vy_z * i20;
            const REAL g11 = vy_x * i01 + vy_y * i11 + vy_z * i21;
            const REAL g12 = vy_x * i02 + vy_y * i12 + vy_z * i22;
            const REAL g20 = vz_x * i00 + vz_y * i10 + vz_z * i20;
            const REAL g21 = vz_x * i01 + vz_y * i11 + vz_z * i21;
            const REAL g22 = vz_x * i02 + vz_y * i12 + vz_z * i22;
            const REAL e0 = g00, e1 = g11, e2 = g22;
            const REAL e3 = g12 + g21, e4 = g02 + g20, e5 = g01 + g10;
            REAL s0 = (REAL)0.0, s1 = (REAL)0.0, s2 = (REAL)0.0;
            REAL s3 = (REAL)0.0, s4 = (REAL)0.0, s5 = (REAL)0.0;
            if (hv != 0) {
                const REAL* Dv = reg_Dv + reg * 21;
                s0 += Dv[0]*e0 + Dv[1]*e1 + Dv[2]*e2 + Dv[3]*e3 + Dv[4]*e4 + Dv[5]*e5;
                s1 += Dv[1]*e0 + Dv[6]*e1 + Dv[7]*e2 + Dv[8]*e3 + Dv[9]*e4 + Dv[10]*e5;
                s2 += Dv[2]*e0 + Dv[7]*e1 + Dv[11]*e2 + Dv[12]*e3 + Dv[13]*e4 + Dv[14]*e5;
                s3 += Dv[3]*e0 + Dv[8]*e1 + Dv[12]*e2 + Dv[15]*e3 + Dv[16]*e4 + Dv[17]*e5;
                s4 += Dv[4]*e0 + Dv[9]*e1 + Dv[13]*e2 + Dv[16]*e3 + Dv[18]*e4 + Dv[19]*e5;
                s5 += Dv[5]*e0 + Dv[10]*e1 + Dv[14]*e2 + Dv[17]*e3 + Dv[19]*e4 + Dv[20]*e5;
            }
            if (bg != (REAL)0.0) {
                const REAL* D = reg_D + reg * 21;
                s0 += bg * (D[0]*e0 + D[1]*e1 + D[2]*e2 + D[3]*e3 + D[4]*e4 + D[5]*e5);
                s1 += bg * (D[1]*e0 + D[6]*e1 + D[7]*e2 + D[8]*e3 + D[9]*e4 + D[10]*e5);
                s2 += bg * (D[2]*e0 + D[7]*e1 + D[11]*e2 + D[12]*e3 + D[13]*e4 + D[14]*e5);
                s3 += bg * (D[3]*e0 + D[8]*e1 + D[12]*e2 + D[15]*e3 + D[16]*e4 + D[17]*e5);
                s4 += bg * (D[4]*e0 + D[9]*e1 + D[13]*e2 + D[16]*e3 + D[18]*e4 + D[19]*e5);
                s5 += bg * (D[5]*e0 + D[10]*e1 + D[14]*e2 + D[17]*e3 + D[19]*e4 + D[20]*e5);
            }
            p00 += wdet * (s0 * i00 + s5 * i01 + s4 * i02);
            p01 += wdet * (s0 * i10 + s5 * i11 + s4 * i12);
            p02 += wdet * (s0 * i20 + s5 * i21 + s4 * i22);
            p10 += wdet * (s5 * i00 + s1 * i01 + s3 * i02);
            p11 += wdet * (s5 * i10 + s1 * i11 + s3 * i12);
            p12 += wdet * (s5 * i20 + s1 * i21 + s3 * i22);
            p20 += wdet * (s4 * i00 + s3 * i01 + s2 * i02);
            p21 += wdet * (s4 * i10 + s3 * i11 + s2 * i12);
            p22 += wdet * (s4 * i20 + s3 * i21 + s2 * i22);
        }
    }

    // Contract P[comp, ref] with D^T across 3 shared-memory passes (1 comp/pass -> 3 arrays)
    REAL out0 = (REAL)0.0, out1 = (REAL)0.0, out2 = (REAL)0.0;
    __syncthreads();
    sh0[tid] = p00; sh1[tid] = p01; sh2[tid] = p02;
    __syncthreads();
    if (valid) {
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            out0 += GLL_D[a * P1 + ix] * sh0[c_base + (iz * P1 + iy) * P1 + a];
            out0 += GLL_D[a * P1 + iy] * sh1[c_base + (iz * P1 + a) * P1 + ix];
            out0 += GLL_D[a * P1 + iz] * sh2[c_base + (a * P1 + iy) * P1 + ix];
        }
    }
    __syncthreads();
    sh0[tid] = p10; sh1[tid] = p11; sh2[tid] = p12;
    __syncthreads();
    if (valid) {
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            out1 += GLL_D[a * P1 + ix] * sh0[c_base + (iz * P1 + iy) * P1 + a];
            out1 += GLL_D[a * P1 + iy] * sh1[c_base + (iz * P1 + a) * P1 + ix];
            out1 += GLL_D[a * P1 + iz] * sh2[c_base + (a * P1 + iy) * P1 + ix];
        }
    }
    __syncthreads();
    sh0[tid] = p20; sh1[tid] = p21; sh2[tid] = p22;
    __syncthreads();
    if (valid) {
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            out2 += GLL_D[a * P1 + ix] * sh0[c_base + (iz * P1 + iy) * P1 + a];
            out2 += GLL_D[a * P1 + iy] * sh1[c_base + (iz * P1 + a) * P1 + ix];
            out2 += GLL_D[a * P1 + iz] * sh2[c_base + (a * P1 + iy) * P1 + ix];
        }
        R1[nid] += out0;
        R2[nid] += out1;
        R3[nid] += out2;
    }
}

__global__ LAUNCH_BOUNDS_OP void uhex_3d_fluid_op(
    const REAL* __restrict__ P,
    const REAL* __restrict__ W,
    REAL* __restrict__ R,
    const REAL* __restrict__ coords,
    const int* __restrict__ conn,
    const int* __restrict__ color_cells,
    const REAL* __restrict__ cell_inv_rho,
    const signed char* __restrict__ cell_sponge,
    const REAL* __restrict__ inv_sqrt_m,
    const signed char* __restrict__ free_p,
    const REAL* __restrict__ gamma_node,
    int n_color_cells,
    int mode,  // 0=K(P), 1=D_beta(W), 2=K(P)+D_beta(W)
    REAL beta_sp
) {
    __shared__ REAL sh0[KC * P3];
    __shared__ REAL sh1[KC * P3];
    __shared__ REAL sh2[KC * P3];

    const int tid = threadIdx.x;
    const int lc = tid / P3;
    const int lnode = tid - lc * P3;
    const int c_slot = blockIdx.x * KC + lc;
    const int valid = (c_slot < n_color_cells);

    const int iz = lnode / (P1 * P1);
    const int rem_z = lnode - iz * (P1 * P1);
    const int iy = rem_z / P1;
    const int ix = rem_z - iy * P1;
    const int c_base = lc * P3;

    int cid = 0;
    int nid = 0;
    if (valid) {
        cid = color_cells[c_slot];
        nid = conn[(size_t)cid * P3 + lnode];
        #if PER_CELL_COORDS
        const size_t c_idx = ((size_t)cid * P3 + lnode) * 3;
        sh0[tid] = coords[c_idx + 0];
        sh1[tid] = coords[c_idx + 1];
        sh2[tid] = coords[c_idx + 2];
        #else
        sh0[tid] = coords[(size_t)nid * 3 + 0];
        sh1[tid] = coords[(size_t)nid * 3 + 1];
        sh2[tid] = coords[(size_t)nid * 3 + 2];
        #endif
    } else {
        sh0[tid] = (REAL)0.0; sh1[tid] = (REAL)0.0; sh2[tid] = (REAL)0.0;
    }
    __syncthreads();

    REAL j00 = (REAL)0.0, j01 = (REAL)0.0, j02 = (REAL)0.0;
    REAL j10 = (REAL)0.0, j11 = (REAL)0.0, j12 = (REAL)0.0;
    REAL j20 = (REAL)0.0, j21 = (REAL)0.0, j22 = (REAL)0.0;
    if (valid) {
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            const REAL dx = GLL_D[ix * P1 + a];
            const int idx_x = c_base + (iz * P1 + iy) * P1 + a;
            j00 += dx * sh0[idx_x]; j10 += dx * sh1[idx_x]; j20 += dx * sh2[idx_x];
            const REAL dy = GLL_D[iy * P1 + a];
            const int idx_y = c_base + (iz * P1 + a) * P1 + ix;
            j01 += dy * sh0[idx_y]; j11 += dy * sh1[idx_y]; j21 += dy * sh2[idx_y];
            const REAL dz = GLL_D[iz * P1 + a];
            const int idx_z = c_base + (a * P1 + iy) * P1 + ix;
            j02 += dz * sh0[idx_z]; j12 += dz * sh1[idx_z]; j22 += dz * sh2[idx_z];
        }
    }
    REAL det = (REAL)1.0;
    REAL i00 = (REAL)1.0, i01 = (REAL)0.0, i02 = (REAL)0.0;
    REAL i10 = (REAL)0.0, i11 = (REAL)1.0, i12 = (REAL)0.0;
    REAL i20 = (REAL)0.0, i21 = (REAL)0.0, i22 = (REAL)1.0;
    if (valid) {
        invert_3x3(j00, j01, j02, j10, j11, j12, j20, j21, j22,
                   det, i00, i01, i02, i10, i11, i12, i20, i21, i22);
    }

    const REAL inv_m = valid ? inv_sqrt_m[nid] : (REAL)0.0;
    const REAL fp = (valid && HAS_F_DIR) ? (REAL)free_p[nid] : (REAL)1.0;
    const REAL irho = valid ? cell_inv_rho[cid] : (REAL)0.0;
    const REAL wdet = valid ? (GLL_W[ix] * GLL_W[iy] * GLL_W[iz] * det * irho) : (REAL)0.0;

    REAL q0 = (REAL)0.0, q1 = (REAL)0.0, q2 = (REAL)0.0;
    if (mode == 0 || mode == 2) {
        __syncthreads();
        sh0[tid] = valid ? (P[nid] * inv_m * fp) : (REAL)0.0;
        __syncthreads();
        if (valid) {
            REAL px = (REAL)0.0, py = (REAL)0.0, pz = (REAL)0.0;
            #pragma unroll
            for (int a = 0; a < P1; ++a) {
                px += GLL_D[ix * P1 + a] * sh0[c_base + (iz * P1 + iy) * P1 + a];
                py += GLL_D[iy * P1 + a] * sh0[c_base + (iz * P1 + a) * P1 + ix];
                pz += GLL_D[iz * P1 + a] * sh0[c_base + (a * P1 + iy) * P1 + ix];
            }
            const REAL gx = px * i00 + py * i10 + pz * i20;
            const REAL gy = px * i01 + py * i11 + pz * i21;
            const REAL gz = px * i02 + py * i12 + pz * i22;
            q0 += wdet * (gx * i00 + gy * i01 + gz * i02);
            q1 += wdet * (gx * i10 + gy * i11 + gz * i12);
            q2 += wdet * (gx * i20 + gy * i21 + gz * i22);
        }
    }
    if ((mode == 1 || mode == 2) && beta_sp != (REAL)0.0) {
        const int hsp = valid ? (int)cell_sponge[cid] : 0;
        const REAL bg = (valid && hsp != 0) ? (beta_sp * gamma_node[nid]) : (REAL)0.0;
        __syncthreads();
        sh0[tid] = valid ? (W[nid] * inv_m * fp) : (REAL)0.0;
        __syncthreads();
        if (valid && bg != (REAL)0.0) {
            REAL wx = (REAL)0.0, wy = (REAL)0.0, wz = (REAL)0.0;
            #pragma unroll
            for (int a = 0; a < P1; ++a) {
                wx += GLL_D[ix * P1 + a] * sh0[c_base + (iz * P1 + iy) * P1 + a];
                wy += GLL_D[iy * P1 + a] * sh0[c_base + (iz * P1 + a) * P1 + ix];
                wz += GLL_D[iz * P1 + a] * sh0[c_base + (a * P1 + iy) * P1 + ix];
            }
            const REAL gx = wx * i00 + wy * i10 + wz * i20;
            const REAL gy = wx * i01 + wy * i11 + wz * i21;
            const REAL gz = wx * i02 + wy * i12 + wz * i22;
            const REAL wb = wdet * bg;
            q0 += wb * (gx * i00 + gy * i01 + gz * i02);
            q1 += wb * (gx * i10 + gy * i11 + gz * i12);
            q2 += wb * (gx * i20 + gy * i21 + gz * i22);
        }
    }
    __syncthreads();
    sh0[tid] = q0; sh1[tid] = q1; sh2[tid] = q2;
    __syncthreads();
    if (valid) {
        REAL out = (REAL)0.0;
        #pragma unroll
        for (int a = 0; a < P1; ++a) {
            out += GLL_D[a * P1 + ix] * sh0[c_base + (iz * P1 + iy) * P1 + a];
            out += GLL_D[a * P1 + iy] * sh1[c_base + (iz * P1 + a) * P1 + ix];
            out += GLL_D[a * P1 + iz] * sh2[c_base + (a * P1 + iy) * P1 + ix];
        }
        R[nid] += out;
    }
}

__global__ void uhex_3d_iface_s_coupling(
    REAL* __restrict__ A1, REAL* __restrict__ A2, REAL* __restrict__ A3,
    const REAL* __restrict__ P_in,
    const int* __restrict__ iface_s,
    const int* __restrict__ iface_f,
    const REAL* __restrict__ iface_c,
    int n_iface
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_iface) return;
    const int sn = iface_s[k];
    const REAL pf = P_in[iface_f[k]];
    A1[sn] -= iface_c[(size_t)k * 3 + 0] * pf;
    A2[sn] -= iface_c[(size_t)k * 3 + 1] * pf;
    A3[sn] -= iface_c[(size_t)k * 3 + 2] * pf;
}

__global__ void uhex_3d_iface_f_coupling(
    REAL* __restrict__ AP,
    const REAL* __restrict__ S1, const REAL* __restrict__ S2, const REAL* __restrict__ S3,
    const int* __restrict__ iface_s,
    const int* __restrict__ iface_f,
    const REAL* __restrict__ iface_c,
    int n_iface
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_iface) return;
    const int sn = iface_s[k];
    const int fn = iface_f[k];
    AP[fn] += iface_c[(size_t)k * 3 + 0] * S1[sn]
            + iface_c[(size_t)k * 3 + 1] * S2[sn]
            + iface_c[(size_t)k * 3 + 2] * S3[sn];
}

__global__ void uhex_3d_solid_accel(
    REAL* __restrict__ A1, REAL* __restrict__ A2, REAL* __restrict__ A3,
    REAL* __restrict__ R1, REAL* __restrict__ R2, REAL* __restrict__ R3,
    const REAL* __restrict__ V1_in, const REAL* __restrict__ V2_in, const REAL* __restrict__ V3_in,
    const REAL* __restrict__ inv_sqrt_m,
    const signed char* __restrict__ free_u,
    const REAL* __restrict__ gamma_node,
    const REAL* __restrict__ load_u1,
    const REAL* __restrict__ load_u2,
    const REAL* __restrict__ load_u3,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int stage_idx, int src_stride,
    int n_nodes, REAL alpha_sp, int with_alpha
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    const REAL inv_m = inv_sqrt_m[i];
    REAL a1 = -R1[i] * inv_m;
    REAL a2 = -R2[i] * inv_m;
    REAL a3 = -R3[i] * inv_m;
    R1[i] = (REAL)0.0; R2[i] = (REAL)0.0; R3[i] = (REAL)0.0;
    if (with_alpha && alpha_sp != (REAL)0.0) {
        const REAL da = alpha_sp * gamma_node[i];
        a1 -= da * V1_in[i];
        a2 -= da * V2_in[i];
        a3 -= da * V3_in[i];
    }
    const size_t s_row_idx = (size_t)(d_step[0] + step_offset) * 4 + (size_t)stage_idx;
    const REAL sf = src_table[s_row_idx * (size_t)src_stride];
    if (sf != (REAL)0.0) {
        if (load_u1 != 0) a1 += sf * load_u1[i];
        if (load_u2 != 0) a2 += sf * load_u2[i];
        if (load_u3 != 0) a3 += sf * load_u3[i];
    }
    if (HAS_S_DIR) {
        a1 *= (REAL)free_u[(size_t)i * 3 + 0];
        a2 *= (REAL)free_u[(size_t)i * 3 + 1];
        a3 *= (REAL)free_u[(size_t)i * 3 + 2];
    }
    A1[i] = a1; A2[i] = a2; A3[i] = a3;
}

__global__ void uhex_3d_solid_rk4_step(
    REAL* __restrict__ U1_b, REAL* __restrict__ U2_b, REAL* __restrict__ U3_b,
    REAL* __restrict__ V1_b, REAL* __restrict__ V2_b, REAL* __restrict__ V3_b,
    const REAL* V1_in, const REAL* V2_in, const REAL* V3_in,
    const REAL* __restrict__ A1, const REAL* __restrict__ A2, const REAL* __restrict__ A3,
    REAL* __restrict__ U1_o, REAL* __restrict__ U2_o, REAL* __restrict__ U3_o,
    REAL* V1_o, REAL* V2_o, REAL* V3_o,
    REAL* __restrict__ acc_u1, REAL* __restrict__ acc_u2, REAL* __restrict__ acc_u3,
    REAL* __restrict__ acc_v1, REAL* __restrict__ acc_v2, REAL* __restrict__ acc_v3,
    const signed char* __restrict__ free_u,
    int stage_idx, int n_nodes, REAL dt
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    REAL a1 = A1[i], a2 = A2[i], a3 = A3[i];
    if (HAS_S_DIR) {
        a1 *= (REAL)free_u[(size_t)i * 3 + 0];
        a2 *= (REAL)free_u[(size_t)i * 3 + 1];
        a3 *= (REAL)free_u[(size_t)i * 3 + 2];
    }
    const REAL v1 = V1_in[i], v2 = V2_in[i], v3 = V3_in[i];
    if (stage_idx == 0) {
        acc_u1[i] = v1; acc_u2[i] = v2; acc_u3[i] = v3;
        acc_v1[i] = a1; acc_v2[i] = a2; acc_v3[i] = a3;
        const REAL h = (REAL)0.5 * dt;
        U1_o[i] = U1_b[i] + h * v1; U2_o[i] = U2_b[i] + h * v2; U3_o[i] = U3_b[i] + h * v3;
        V1_o[i] = V1_b[i] + h * a1; V2_o[i] = V2_b[i] + h * a2; V3_o[i] = V3_b[i] + h * a3;
    } else if (stage_idx == 1) {
        acc_u1[i] += (REAL)2.0 * v1; acc_u2[i] += (REAL)2.0 * v2; acc_u3[i] += (REAL)2.0 * v3;
        acc_v1[i] += (REAL)2.0 * a1; acc_v2[i] += (REAL)2.0 * a2; acc_v3[i] += (REAL)2.0 * a3;
        const REAL h = (REAL)0.5 * dt;
        U1_o[i] = U1_b[i] + h * v1; U2_o[i] = U2_b[i] + h * v2; U3_o[i] = U3_b[i] + h * v3;
        V1_o[i] = V1_b[i] + h * a1; V2_o[i] = V2_b[i] + h * a2; V3_o[i] = V3_b[i] + h * a3;
    } else if (stage_idx == 2) {
        acc_u1[i] += (REAL)2.0 * v1; acc_u2[i] += (REAL)2.0 * v2; acc_u3[i] += (REAL)2.0 * v3;
        acc_v1[i] += (REAL)2.0 * a1; acc_v2[i] += (REAL)2.0 * a2; acc_v3[i] += (REAL)2.0 * a3;
        U1_o[i] = U1_b[i] + dt * v1; U2_o[i] = U2_b[i] + dt * v2; U3_o[i] = U3_b[i] + dt * v3;
        V1_o[i] = V1_b[i] + dt * a1; V2_o[i] = V2_b[i] + dt * a2; V3_o[i] = V3_b[i] + dt * a3;
    } else {
        const REAL c6 = dt / (REAL)6.0;
        U1_b[i] += c6 * (acc_u1[i] + v1);
        U2_b[i] += c6 * (acc_u2[i] + v2);
        U3_b[i] += c6 * (acc_u3[i] + v3);
        V1_b[i] += c6 * (acc_v1[i] + a1);
        V2_b[i] += c6 * (acc_v2[i] + a2);
        V3_b[i] += c6 * (acc_v3[i] + a3);
    }
}

__global__ void uhex_3d_fluid_accel(
    REAL* __restrict__ AP,
    REAL* __restrict__ RP,
    const REAL* __restrict__ W_in,
    const REAL* __restrict__ inv_sqrt_m,
    const signed char* __restrict__ free_p,
    const REAL* __restrict__ rad_diag,
    const REAL* __restrict__ gamma_node,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    const REAL* __restrict__ h0,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int stage_idx, int src_stride,
    int n_nodes, REAL alpha_sp, int wave_mode
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    const REAL r_val = RP[i];
    RP[i] = (REAL)0.0;
    if (HAS_F_DIR && !free_p[i]) {
        AP[i] = (REAL)0.0;
        return;
    }
    REAL ap = -r_val * inv_sqrt_m[i];
    if (!wave_mode) {
        const REAL dd = rad_diag[i] + alpha_sp * gamma_node[i];
        if (dd != (REAL)0.0) ap -= dd * W_in[i];
        const size_t s_row = (size_t)(d_step[0] + step_offset) * 4 + (size_t)stage_idx;
        const size_t s_off = s_row * (size_t)src_stride;
        if (load_p0 != 0) ap += src_table[s_off] * load_p0[i];
        if (src_stride > 1 && load_dp != 0) ap += src_table[s_off + 1] * load_dp[i];
    } else {
        if (h0 != 0) ap += h0[i];
        const size_t s_row = (size_t)(d_step[0] + step_offset) * 4 + (size_t)stage_idx;
        const size_t s_off = s_row * (size_t)src_stride;
        if (src_stride >= 2 && load_p0 != 0) ap += src_table[s_off + 1] * load_p0[i];
        if (src_stride >= 3 && load_dp != 0) ap += src_table[s_off + 2] * load_dp[i];
    }
    AP[i] = ap;
}

__global__ void uhex_3d_phased_fluid_add(
    REAL* __restrict__ AP,
    const signed char* __restrict__ free_p,
    const int* __restrict__ ph_nodes,
    const REAL* __restrict__ ph_weights,
    const int* __restrict__ ph_elem,
    const REAL* __restrict__ ph_src,
    const int* __restrict__ d_step,
    int step_offset, int stage_idx, int n_steps_4, int n_entries
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_entries) return;
    const int nid = ph_nodes[idx];
    if (HAS_F_DIR && !free_p[nid]) return;
    const int eid = ph_elem[idx];
    const size_t t_idx = (size_t)(d_step[0] + step_offset) * 4 + (size_t)stage_idx;
    const REAL sf = ph_src[(size_t)eid * (size_t)n_steps_4 + t_idx];
    if (sf != (REAL)0.0) atomicAdd(&AP[nid], sf * ph_weights[idx]);
}

__global__ void uhex_3d_fluid_rk4_step(
    REAL* __restrict__ P_b, REAL* __restrict__ W_b, REAL* __restrict__ I_b,
    const REAL* P_in, const REAL* W_in,
    const REAL* __restrict__ AP,
    REAL* P_o, REAL* W_o,
    REAL* __restrict__ acc_p, REAL* __restrict__ acc_w, REAL* __restrict__ acc_I,
    const signed char* __restrict__ free_p,
    int stage_idx, int n_nodes, REAL dt, int wave_mode
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    if (HAS_F_DIR && !free_p[i]) {
        if (stage_idx < 3) { P_o[i] = (REAL)0.0; W_o[i] = (REAL)0.0; }
        return;
    }
    const REAL ap = AP[i];
    if (!wave_mode) {
        const REAL pi = P_in[i], wi = W_in[i];
        if (stage_idx == 0) {
            acc_p[i] = wi; acc_w[i] = ap; acc_I[i] = pi;
            const REAL h = (REAL)0.5 * dt;
            P_o[i] = P_b[i] + h * wi; W_o[i] = W_b[i] + h * ap;
        } else if (stage_idx == 1) {
            acc_p[i] += (REAL)2.0 * wi; acc_w[i] += (REAL)2.0 * ap; acc_I[i] += (REAL)2.0 * pi;
            const REAL h = (REAL)0.5 * dt;
            P_o[i] = P_b[i] + h * wi; W_o[i] = W_b[i] + h * ap;
        } else if (stage_idx == 2) {
            acc_p[i] += (REAL)2.0 * wi; acc_w[i] += (REAL)2.0 * ap; acc_I[i] += (REAL)2.0 * pi;
            P_o[i] = P_b[i] + dt * wi; W_o[i] = W_b[i] + dt * ap;
        } else {
            const REAL c6 = dt / (REAL)6.0;
            P_b[i] += c6 * (acc_p[i] + wi);
            W_b[i] += c6 * (acc_w[i] + ap);
            I_b[i] += c6 * (acc_I[i] + pi);
        }
    } else {
        // Wave-RK4: W_b holds z (=I), P_b holds p; dz/dt = p, dp/dt = AP
        const REAL pi = P_in[i];
        if (stage_idx == 0) {
            acc_w[i] = pi; acc_p[i] = ap;
            const REAL h = (REAL)0.5 * dt;
            W_o[i] = W_b[i] + h * pi; P_o[i] = P_b[i] + h * ap;
        } else if (stage_idx == 1) {
            acc_w[i] += (REAL)2.0 * pi; acc_p[i] += (REAL)2.0 * ap;
            const REAL h = (REAL)0.5 * dt;
            W_o[i] = W_b[i] + h * pi; P_o[i] = P_b[i] + h * ap;
        } else if (stage_idx == 2) {
            acc_w[i] += (REAL)2.0 * pi; acc_p[i] += (REAL)2.0 * ap;
            W_o[i] = W_b[i] + dt * pi; P_o[i] = P_b[i] + dt * ap;
        } else {
            const REAL c6 = dt / (REAL)6.0;
            W_b[i] += c6 * (acc_w[i] + pi);
            P_b[i] += c6 * (acc_p[i] + ap);
        }
    }
}

__global__ void uhex_3d_rkl2_solid_stage(
    const REAL* Y0_1, const REAL* Y0_2, const REAL* Y0_3,
    const REAL* YM1_1, const REAL* YM1_2, const REAL* YM1_3,
    const REAL* YM2_1, const REAL* YM2_2, const REAL* YM2_3,
    REAL* __restrict__ L0_1, REAL* __restrict__ L0_2, REAL* __restrict__ L0_3,
    REAL* __restrict__ R1, REAL* __restrict__ R2, REAL* __restrict__ R3,
    REAL* YN_1, REAL* YN_2, REAL* YN_3,
    const REAL* __restrict__ inv_sqrt_m,
    const signed char* __restrict__ free_u,
    const REAL* __restrict__ gamma_node,
    int n_nodes, int is_first, REAL alpha_sp,
    REAL c_mu, REAL c_nu, REAL c_0, REAL c_mt, REAL c_gt
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    const REAL inv_m = inv_sqrt_m[i];
    const REAL da = alpha_sp * gamma_node[i];
    REAL l1 = -R1[i] * inv_m - da * YM1_1[i];
    REAL l2 = -R2[i] * inv_m - da * YM1_2[i];
    REAL l3 = -R3[i] * inv_m - da * YM1_3[i];
    R1[i] = (REAL)0.0; R2[i] = (REAL)0.0; R3[i] = (REAL)0.0;
    if (HAS_S_DIR) {
        l1 *= (REAL)free_u[(size_t)i * 3 + 0];
        l2 *= (REAL)free_u[(size_t)i * 3 + 1];
        l3 *= (REAL)free_u[(size_t)i * 3 + 2];
    }
    if (is_first) {
        L0_1[i] = l1; L0_2[i] = l2; L0_3[i] = l3;
        YN_1[i] = Y0_1[i] + c_mt * l1;
        YN_2[i] = Y0_2[i] + c_mt * l2;
        YN_3[i] = Y0_3[i] + c_mt * l3;
    } else {
        YN_1[i] = c_mu * YM1_1[i] + c_nu * YM2_1[i] + c_0 * Y0_1[i] + c_mt * l1 + c_gt * L0_1[i];
        YN_2[i] = c_mu * YM1_2[i] + c_nu * YM2_2[i] + c_0 * Y0_2[i] + c_mt * l2 + c_gt * L0_2[i];
        YN_3[i] = c_mu * YM1_3[i] + c_nu * YM2_3[i] + c_0 * Y0_3[i] + c_mt * l3 + c_gt * L0_3[i];
    }
}

__global__ void uhex_3d_rkl2_fluid_stage(
    const REAL* Y0, const REAL* YM1, const REAL* YM2,
    REAL* __restrict__ L0, REAL* __restrict__ RP, REAL* YN,
    const REAL* __restrict__ inv_sqrt_m,
    const signed char* __restrict__ free_p,
    const REAL* __restrict__ rad_diag,
    const REAL* __restrict__ gamma_node,
    int n_nodes, int is_first, REAL alpha_sp,
    REAL c_mu, REAL c_nu, REAL c_0, REAL c_mt, REAL c_gt
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_nodes) return;
    const REAL r_val = RP[i];
    RP[i] = (REAL)0.0;
    if (HAS_F_DIR && !free_p[i]) {
        if (is_first) L0[i] = (REAL)0.0;
        YN[i] = (REAL)0.0;
        return;
    }
    const REAL lp = -r_val * inv_sqrt_m[i] - (rad_diag[i] + alpha_sp * gamma_node[i]) * YM1[i];
    if (is_first) {
        L0[i] = lp;
        YN[i] = Y0[i] + c_mt * lp;
    } else {
        YN[i] = c_mu * YM1[i] + c_nu * YM2[i] + c_0 * Y0[i] + c_mt * lp + c_gt * L0[i];
    }
}

__global__ void uhex_3d_sample_sensors(
    const REAL* __restrict__ F1, const REAL* __restrict__ F2, const REAL* __restrict__ F3,
    const REAL* __restrict__ inv_sqrt_m,
    const int* __restrict__ sens_nodes,
    const REAL* __restrict__ sens_w,
    const REAL* __restrict__ sens_dwx,
    const REAL* __restrict__ sens_dwy,
    const REAL* __restrict__ sens_dwz,
    const REAL* __restrict__ pres_val,
    const REAL* __restrict__ pres_gx,
    const REAL* __restrict__ pres_gy,
    const REAL* __restrict__ pres_gz,
    const REAL* __restrict__ pres_hist,
    REAL* __restrict__ ring,
    const int* __restrict__ d_row,
    const int* __restrict__ d_sample_idx,
    int n_sensors, int obs_mode
) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_sensors) return;
    const int row = d_row[0];
    const size_t base = (size_t)s * P3;
    if (obs_mode == 0) {
        REAL o1 = (REAL)0.0, o2 = (REAL)0.0, o3 = (REAL)0.0;
        for (int q = 0; q < P3; ++q) {
            const int nid = sens_nodes[base + q];
            const REAL wt = sens_w[base + q] * inv_sqrt_m[nid];
            o1 += wt * F1[nid]; o2 += wt * F2[nid]; o3 += wt * F3[nid];
        }
        const size_t ro = (size_t)row * (size_t)(3 * n_sensors) + (size_t)(3 * s);
        ring[ro + 0] = o1; ring[ro + 1] = o2; ring[ro + 2] = o3;
    } else if (obs_mode == 1) {
        REAL op = (REAL)0.0;
        for (int q = 0; q < P3; ++q) {
            const int nid = sens_nodes[base + q];
            op += sens_w[base + q] * inv_sqrt_m[nid] * F1[nid];
        }
        if (pres_val != 0 && pres_hist != 0) op += pres_hist[d_sample_idx[0]] * pres_val[s];
        ring[(size_t)row * (size_t)n_sensors + (size_t)s] = op;
    } else {
        REAL vx = (REAL)0.0, vy = (REAL)0.0, vz = (REAL)0.0;
        for (int q = 0; q < P3; ++q) {
            const int nid = sens_nodes[base + q];
            const REAL pv = F1[nid] * inv_sqrt_m[nid];
            vx += sens_dwx[base + q] * pv;
            vy += sens_dwy[base + q] * pv;
            vz += sens_dwz[base + q] * pv;
        }
        if (pres_gx != 0 && pres_hist != 0) {
            const REAL gI = pres_hist[d_sample_idx[0]];
            vx += gI * pres_gx[s]; vy += gI * pres_gy[s]; vz += gI * pres_gz[s];
        }
        const size_t ro = (size_t)row * (size_t)(3 * n_sensors) + (size_t)(3 * s);
        ring[ro + 0] = vx; ring[ro + 1] = vy; ring[ro + 2] = vz;
    }
}

__global__ void uhex_3d_bump_counters(
    int* __restrict__ d_step, int ds,
    int* __restrict__ d_row, int dr,
    int* __restrict__ d_sample_idx, int dsi
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (d_step != 0 && ds != 0) d_step[0] += ds;
        if (d_row != 0 && dr != 0) d_row[0] += dr;
        if (d_sample_idx != 0 && dsi != 0) d_sample_idx[0] += dsi;
    }
}
"""


@lru_cache(maxsize=64)
def _compile_uhex_3d_module(
    degree: int,
    dtype_name: str,
    device_id: int = 0,
    *,
    has_s_dir: bool = False,
    has_f_dir: bool = True,
    per_cell_coords: bool = False,
) -> Any:
    ensure_cuda_dll_directories()
    import cupy as cp

    kc, blk = sem_gll_3d_block_size(degree)
    real = "float" if dtype_name == "float32" else "double"
    p1 = int(degree) + 1
    _, w_gll, D_gll = _gll_1d_m11(degree)
    sfx = "f" if dtype_name == "float32" else ""
    d_vals = ", ".join(f"{float(v):.17e}{sfx}" for v in D_gll.ravel())
    w_vals = ", ".join(f"{float(v):.17e}{sfx}" for v in w_gll.ravel())
    # min_blks=1 prevents hard 128-reg spills across Q1-Q4 FP64 on SM 8.x & SM 9.0
    lb_op = f"__launch_bounds__({blk}, 1)" if dtype_name == "float64" else ""
    src = (
        f"#define DEG {int(degree)}\n"
        f"#define P1 {p1}\n"
        f"#define KC {kc}\n"
        f"#define BLOCK_SIZE {blk}\n"
        f"#define REAL {real}\n"
        f"#define LAUNCH_BOUNDS_OP {lb_op}\n"
        f"#define HAS_S_DIR {1 if has_s_dir else 0}\n"
        f"#define HAS_F_DIR {1 if has_f_dir else 0}\n"
        f"#define PER_CELL_COORDS {1 if per_cell_coords else 0}\n"
        f"__constant__ REAL GLL_D[{p1 * p1}] = {{{d_vals}}};\n"
        f"__constant__ REAL GLL_W[{p1}] = {{{w_vals}}};\n"
        'extern "C" {\n' + _UHEX_3D_CUDA_BODY + '\n}  // extern "C"\n'
    )
    with cp.cuda.Device(device_id):
        mod = cp.RawModule(code=src, options=("--std=c++11",))
        for name in (
            "uhex_3d_solid_op",
            "uhex_3d_fluid_op",
            "uhex_3d_iface_s_coupling",
            "uhex_3d_iface_f_coupling",
            "uhex_3d_solid_accel",
            "uhex_3d_solid_rk4_step",
            "uhex_3d_fluid_accel",
            "uhex_3d_fluid_rk4_step",
            "uhex_3d_rkl2_solid_stage",
            "uhex_3d_rkl2_fluid_stage",
            "uhex_3d_sample_sensors",
            "uhex_3d_bump_counters",
        ):
            mod.get_function(name)
    return mod


def _cuda_device_id(device: DeviceInfo) -> int:
    """Parse CUDA device ordinal from ``DeviceInfo.device`` (e.g. ``'cuda:1' -> 1``)."""
    return int(device.device.split(":", 1)[1]) if ":" in device.device else 0
