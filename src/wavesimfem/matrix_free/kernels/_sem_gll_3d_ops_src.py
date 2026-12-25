"""3D GLL SEM CUDA kernel sources: solid/fluid operators, RK4, and wave-RK4 updates."""

from __future__ import annotations

_SEM_GLL_3D_OPS_SRC = r"""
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
"""
