"""3D GLL SEM CUDA kernel sources: RKL2, energy, sensors, CD2, and slab-LTS."""

from __future__ import annotations

_SEM_GLL_3D_AUX_SRC = r"""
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
    double* __restrict__ block_sums,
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
        block_sums[(size_t)blockIdx.x * 2ULL + 0ULL] = sh_ep[0];
        block_sums[(size_t)blockIdx.x * 2ULL + 1ULL] = sh_ek[0];
    }
}

__global__ void sem_gll_3d_fluid_energy_finalize_kernel(
    const double* __restrict__ block_sums,
    int n_blocks,
    double* __restrict__ energy_ring,
    const int* __restrict__ d_row,
    int row_offset
) {
    __shared__ double sh_ep[256];
    __shared__ double sh_ek[256];
    const int tid = threadIdx.x;
    double ep = 0.0, ek = 0.0;
    for (int b = tid; b < n_blocks; b += 256) {
        ep += block_sums[(size_t)b * 2ULL + 0ULL];
        ek += block_sums[(size_t)b * 2ULL + 1ULL];
    }
    sh_ep[tid] = ep;
    sh_ek[tid] = ek;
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
        const size_t row = (size_t)d_row[0] + (size_t)row_offset;
        energy_ring[row * 2ULL + 0ULL] = sh_ep[0];
        energy_ring[row * 2ULL + 1ULL] = sh_ek[0];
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
