"""2D GLL SEM CUDA kernel sources: wave-RK4, RKL2, energy, sensors, and LTS collar."""

from __future__ import annotations

_SEM_GLL_AUX_SRC = r"""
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
        const size_t s_base = (
            ((size_t)d_step[0] + (size_t)step_offset) * 4ULL + (size_t)stage_idx
        ) * (size_t)src_stride_terms;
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
        const size_t s_base = (
            ((size_t)d_step[0] + (size_t)step_offset) * 4ULL + (size_t)stage_idx
        ) * (size_t)src_stride_terms;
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
    double* __restrict__ block_sums,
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

    const size_t total_cells = (size_t)nx * (size_t)ny_f_cells;
    const size_t cell_id = (size_t)blockIdx.x * (size_t)KC + (size_t)c;
    const int active = (cell_id < total_cells);

    const size_t sidx = (pres_field != 0 && (pres_g_hist != 0 || pres_I_hist != 0))
        ? ((size_t)d_sample_idx[0] + (size_t)row_offset) : 0ULL;
    const REAL g_val = (pres_field != 0 && pres_g_hist != 0) ? pres_g_hist[sidx] : (REAL)0.0;
    const REAL i_val = (pres_field != 0 && pres_I_hist != 0) ? pres_I_hist[sidx] : (REAL)0.0;

    double ep = 0.0, ek = 0.0;
    REAL hy = (REAL)1.0, inv_rho = (REAL)0.0;
    const double w_q = (double)GLL_W[ix] * (double)GLL_W[iy];

    if (active) {
        const size_t ey_sz = cell_id / (size_t)nx;
        const size_t ex_sz = cell_id - ey_sz * (size_t)nx;
        const int ey = (int)ey_sz;
        const int ex = (int)ex_sz;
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
        const size_t bid = (size_t)blockIdx.x;
        block_sums[bid * 2ULL + 0] = sh_ep[0];
        block_sums[bid * 2ULL + 1] = sh_ek[0];
    }
}

__global__ void fluid_energy_reduce_kernel(
    const double* __restrict__ block_sums,
    int n_blocks,
    double* __restrict__ energy_ring,
    const int* __restrict__ d_row,
    int row_offset
) {
    __shared__ double sh_ep[256];
    __shared__ double sh_ek[256];
    const int tid = threadIdx.x;
    double sep = 0.0, sek = 0.0;
    for (size_t i = (size_t)tid; i < (size_t)n_blocks; i += 256ULL) {
        sep += block_sums[i * 2ULL + 0];
        sek += block_sums[i * 2ULL + 1];
    }
    sh_ep[tid] = sep;
    sh_ek[tid] = sek;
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
        energy_ring[row * 2ULL + 0] = sh_ep[0];
        energy_ring[row * 2ULL + 1] = sh_ek[0];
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
    const size_t row = (size_t)d_row[0] + (size_t)row_offset;
    const REAL* wx = sens_wx + (size_t)k * (size_t)P1;
    const REAL* wy = sens_wy + (size_t)k * (size_t)P1;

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
        const size_t out_off = row * (2ULL * (size_t)n_sensors) + 2ULL * (size_t)k;
        ring[out_off + 0] = v1;
        ring[out_off + 1] = v2;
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
            vp += pres_hist[(size_t)d_sample_idx[0] + (size_t)row_offset] * pres_val[k];
        }
        ring[row * (size_t)n_sensors + (size_t)k] = vp;
    } else {
        const REAL* dwx = sens_dwx + (size_t)k * (size_t)P1;
        const REAL* dwy = sens_dwy + (size_t)k * (size_t)P1;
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
            const REAL gI = pres_hist[(size_t)d_sample_idx[0] + (size_t)row_offset];
            vx += gI * pres_grad_x[k];
            vy += gI * pres_grad_y[k];
        }
        const size_t out_off = row * (2ULL * (size_t)n_sensors) + 2ULL * (size_t)k;
        ring[out_off + 0] = vx;
        ring[out_off + 1] = vy;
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
    const size_t row = (size_t)d_row[0] + (size_t)row_offset;
    const REAL* wx = sens_wx + (size_t)k * (size_t)P1;
    const REAL* wy = sens_wy + (size_t)k * (size_t)P1;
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
    const size_t out_off = row * (2ULL * (size_t)n_sensors) + 2ULL * (size_t)k;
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
        const size_t row = (size_t)d_row[0] + (size_t)row_offset + (size_t)k;
        energy_ring[row * 2ULL + 0] = 0.0;
        energy_ring[row * 2ULL + 1] = 0.0;
    }
}
"""
