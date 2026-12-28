"""Auxiliary CUDA kernels: Lanczos scaled matvecs, sensor sampling, fluid energy reduction, and counter bumps."""

from __future__ import annotations

AUX_KERNELS = r"""
// ---------------------------------------------------------------------------
// Standalone Matrix-Free Operator Kernels (for Lanczos spectral-radius bound)
// ---------------------------------------------------------------------------
// mode == 0: scaled stiffness M^{-1/2} K M^{-1/2} x
// mode == 1: scaled damping   M^{-1/2} D M^{-1/2} x
__global__ void solid_scaled_matvec(
    const REAL* __restrict__ X1, const REAL* __restrict__ X2,
    REAL* __restrict__ Y1,       REAL* __restrict__ Y2,
    int mode,
    int Nx, int Ny_s, int nx,
#if BATCHED
    const REAL* __restrict__ hx_arr,
    const REAL* __restrict__ alpha_sp_arr,
    const REAL* __restrict__ beta_sp_arr,
#else
    REAL hx,
    REAL alpha_sp, REAL beta_sp,
#endif
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const int*  __restrict__ cell_lo,
    const int*  __restrict__ cell_hi,
    const int*  __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_rho,
    const REAL* __restrict__ cell_D,
    const REAL* __restrict__ cell_Dv,
    const signed char* __restrict__ cell_has_visco,
    const signed char* __restrict__ cell_has_gy,
    const REAL* __restrict__ sy_m,
    const REAL* __restrict__ sy_k,
    const REAL* __restrict__ sy_g,
    const signed char* __restrict__ col_has_gx,
    const REAL* __restrict__ sx_m,
    const REAL* __restrict__ sx_k,
    const REAL* __restrict__ sx_g
#if BATCHED
    , int ny_s_cells
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _ns = (size_t)Ny_s * (size_t)Nx;
    X1 += _b * _ns; X2 += _b * _ns;
    Y1 += _b * _ns; Y2 += _b * _ns;
    const REAL hx = hx_arr[_b];
    const REAL alpha_sp = alpha_sp_arr[_b];
    const REAL beta_sp = beta_sp_arr[_b];
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy_s += _b * (size_t)Ny_s;
    const size_t _ncs = (size_t)ny_s_cells;
    cell_hy += _b * _ncs;
    cell_rho += _b * _ncs;
    cell_D += _b * _ncs * 6;
    cell_Dv += _b * _ncs * 6;
    cell_has_visco += _b * _ncs;
    cell_has_gy += _b * _ncs;
    sy_m += _b * _ncs * (P1 * P1);
    sy_k += _b * _ncs * (P1 * P1);
    sy_g += _b * _ncs * (P1 * P1);
    col_has_gx += _b * (size_t)nx;
    sx_m += _b * (size_t)nx * (P1 * P1);
    sx_k += _b * (size_t)nx * (P1 * P1);
    sx_g += _b * (size_t)nx * (P1 * P1);
#endif
    __shared__ REAL sh_f1[SY][SX];
    __shared__ REAL sh_f2[SY][SX];
    __shared__ REAL sh_r1[BY][BX];
    __shared__ REAL sh_r2[BY][BX];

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

    for (int ly = ty; ly < load_ny; ly += TILE_NY) {
        const int gy = y_min + ly;
        const REAL inv_y = inv_sqrt_wy_s[gy];
        const size_t roff = (size_t)gy * (size_t)Nx + (size_t)x_min;
        for (int lx = tx; lx < load_nx; lx += TILE_NX) {
            const REAL inv_s = inv_sqrt_wx[x_min + lx] * inv_y;
            sh_f1[ly][lx] = X1[roff + (size_t)lx] * inv_s;
            sh_f2[ly][lx] = X2[roff + (size_t)lx] * inv_s;
        }
    }
    for (int oy = ty; oy < BY; oy += TILE_NY) {
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            sh_r1[oy][ox] = (REAL)0.0;
            sh_r2[oy][ox] = (REAL)0.0;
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
            const int ly0 = ybase - y_min;
            const int lx0 = xbase - x_min;
            const REAL hy = cell_hy[ey];
            const size_t doff = (size_t)ey * 6;
            if (mode == 0) {
                active = 1;
                #pragma unroll
                for (int ay = 0; ay < P1; ++ay) {
                    #pragma unroll
                    for (int ax = 0; ax < P1; ++ax) {
                        loc_r1[ay][ax] = (REAL)0.0;
                        loc_r2[ay][ax] = (REAL)0.0;
                    }
                }
                cell_solid_ref_add(
                    sh_f1, sh_f2, ly0, lx0, hx, hy,
                    cell_D[doff + 0], cell_D[doff + 1], cell_D[doff + 2],
                    cell_D[doff + 3], cell_D[doff + 4], cell_D[doff + 5],
                    loc_r1, loc_r2
                );
            } else {
#if HAS_S_VISCO
                const int h_visco = (int)cell_has_visco[ey];
#else
                const int h_visco = 0;
#endif
#if HAS_S_GX
                const int h_gx = (int)col_has_gx[ex];
#else
                const int h_gx = 0;
#endif
#if HAS_S_GY
                const int h_gy = (int)cell_has_gy[ey];
#else
                const int h_gy = 0;
#endif
                if (h_visco || h_gx || h_gy) {
                    active = 1;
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
        }
        scatter_solid_2color(
            loc_r1, loc_r2, in_cell, active, ey, ybase, xbase,
            tx, n_cx, i0, j0, sh_r1, sh_r2
        );
    }

    for (int oy = ty; oy < BY; oy += TILE_NY) {
        const int gj = j0 + oy;
        if (gj >= Ny_s) continue;
        const REAL inv_wy = inv_sqrt_wy_s[gj];
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            const int gi = i0 + ox;
            if (gi >= Nx) continue;
            const size_t goff = (size_t)gj * (size_t)Nx + (size_t)gi;
            const REAL inv_s = inv_sqrt_wx[gi] * inv_wy;
            Y1[goff] = sh_r1[oy][ox] * inv_s;
            Y2[goff] = sh_r2[oy][ox] * inv_s;
        }
    }
}

__global__ void fluid_scaled_matvec(
    const REAL* __restrict__ X,
    REAL* __restrict__ Y,
    int mode, // 0=Kp, 1=Dp, 2=Mp (consistent mass)
    int Nx, int Ny_f, int nx,
#if BATCHED
    const REAL* __restrict__ hx_arr,
    const REAL* __restrict__ alpha_sp_arr,
    const REAL* __restrict__ beta_sp_arr,
#else
    REAL hx,
    REAL alpha_sp, REAL beta_sp,
#endif
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const int*  __restrict__ cell_lo,
    const int*  __restrict__ cell_hi,
    const int*  __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_inv_K,
    const REAL* __restrict__ cell_inv_rho,
    const signed char* __restrict__ cell_has_gy,
    const REAL* __restrict__ sy_m,
    const REAL* __restrict__ sy_k,
    const signed char* __restrict__ col_has_gx,
    const REAL* __restrict__ sx_m,
    const REAL* __restrict__ sx_k,
    const REAL* __restrict__ rad_horiz,
    const REAL* __restrict__ rad_left,
    const REAL* __restrict__ rad_right
#if BATCHED
    , int ny_f_cells
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nf = (size_t)Ny_f * (size_t)Nx;
    X += _b * _nf;
    Y += _b * _nf;
#if HAS_F_DIR
    free_mask += _b * _nf;
#endif
    const REAL hx = hx_arr[_b];
    const REAL alpha_sp = alpha_sp_arr[_b];
    const REAL beta_sp = beta_sp_arr[_b];
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy_p += _b * (size_t)Ny_f;
    const size_t _ncf = (size_t)ny_f_cells;
    cell_hy += _b * _ncf;
    cell_inv_K += _b * _ncf;
    cell_inv_rho += _b * _ncf;
    cell_has_gy += _b * _ncf;
    sy_m += _b * _ncf * (P1 * P1);
    sy_k += _b * _ncf * (P1 * P1);
    col_has_gx += _b * (size_t)nx;
    sx_m += _b * (size_t)nx * (P1 * P1);
    sx_k += _b * (size_t)nx * (P1 * P1);
    rad_horiz += _b * (size_t)Ny_f;
    rad_left += _b * _ncf;
    rad_right += _b * _ncf;
#endif
    __shared__ REAL sh_f[SY][SX];
    __shared__ REAL sh_r[BY][BX];

    const int tid = threadIdx.x;
    const int tx = tid & TILE_TX_MASK;
    const int ty = tid >> TILE_TY_SHIFT;
    const int i0 = blockIdx.x * BX;
    const int j0 = blockIdx.y * BY;
    const int i_end = (i0 + BX < Nx) ? (i0 + BX - 1) : (Nx - 1);
    const int j_end = (j0 + BY < Ny_f) ? (j0 + BY - 1) : (Ny_f - 1);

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

    for (int ly = ty; ly < load_ny; ly += TILE_NY) {
        const int gy = y_min + ly;
        const REAL inv_y = inv_sqrt_wy_p[gy];
        const size_t roff = (size_t)gy * (size_t)Nx + (size_t)x_min;
        for (int lx = tx; lx < load_nx; lx += TILE_NX) {
            const size_t off = roff + (size_t)lx;
#if HAS_F_DIR
            if (free_mask[off]) {
                sh_f[ly][lx] = X[off] * (inv_sqrt_wx[x_min + lx] * inv_y);
            } else {
                sh_f[ly][lx] = (REAL)0.0;
            }
#else
            sh_f[ly][lx] = X[off] * (inv_sqrt_wx[x_min + lx] * inv_y);
#endif
        }
    }
    for (int oy = ty; oy < BY; oy += TILE_NY) {
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            sh_r[oy][ox] = (REAL)0.0;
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
            const int ly0 = ybase - y_min;
            const int lx0 = xbase - x_min;
            const REAL hy = cell_hy[ey];
            const REAL inv_rho = cell_inv_rho[ey];
            if (mode == 0) {
                active = 1;
                cell_fluid_ref_set(sh_f, ly0, lx0, (hy / hx) * inv_rho, (hx / hy) * inv_rho, loc_r);
            } else {
                const int sp_active = (alpha_sp != (REAL)0.0 || beta_sp != (REAL)0.0);
                const int h_gx = sp_active ? (int)col_has_gx[ex] : 0;
                const int h_gy = sp_active ? (int)cell_has_gy[ey] : 0;
#if HAS_F_RAD
                const int h_rl = (ex == 0 && rad_left[ey] != (REAL)0.0);
                const int h_rr = (ex == nx - 1 && rad_right[ey] != (REAL)0.0);
#else
                const int h_rl = 0;
                const int h_rr = 0;
#endif
                if (h_gx || h_gy || h_rl || h_rr) {
                    active = 1;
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
        }
        scatter_fluid_2color(
            loc_r, in_cell, active, ey, ybase, xbase,
            tx, n_cx, i0, j0, sh_r
        );
    }

    for (int oy = ty; oy < BY; oy += TILE_NY) {
        const int gj = j0 + oy;
        if (gj >= Ny_f) continue;
        const REAL inv_wy = inv_sqrt_wy_p[gj];
#if HAS_F_RAD
        const REAL rad_h = (mode == 1) ? rad_horiz[gj] : (REAL)0.0;
#else
        const REAL rad_h = (REAL)0.0;
#endif
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            const int gi = i0 + ox;
            if (gi >= Nx) continue;
            const size_t goff = (size_t)gj * (size_t)Nx + (size_t)gi;
#if HAS_F_DIR
            if (!free_mask[goff]) {
                Y[goff] = (REAL)0.0;
                continue;
            }
#endif
            REAL r = sh_r[oy][ox];
#if HAS_F_RAD
            if (rad_h != (REAL)0.0) {
#if HAS_F_DIR
                r += rad_h * contract_1d_x_row_masked(
                    X + (size_t)gj * (size_t)Nx,
                    free_mask + (size_t)gj * (size_t)Nx,
                    inv_sqrt_wx,
                    inv_wy,
                    gi,
                    Nx,
                    nx,
                    hx
                );
#else
                r += rad_h * contract_1d_x_row(
                    X + (size_t)gj * (size_t)Nx, inv_sqrt_wx, inv_wy, gi, Nx, nx, hx
                );
#endif
            }
#endif
            const REAL inv_s = inv_sqrt_wx[gi] * inv_wy;
            Y[goff] = r * inv_s;
        }
    }
}

// ---------------------------------------------------------------------------
// GPU Sensor Sampling Kernel (displacement, solid velocity, pressure, AND fluid particle velocity!)
// ---------------------------------------------------------------------------
__global__ void sample_sensors_kernel(
    const REAL* __restrict__ F1,
    const REAL* __restrict__ F2,            // NULL if obs_mode != 0
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy,
    const int*  __restrict__ sens_xbase,    // [n_sensors]
    const int*  __restrict__ sens_ybase,    // [n_sensors]
    const REAL* __restrict__ sens_wx,       // [n_sensors, P1]
    const REAL* __restrict__ sens_wy,       // [n_sensors, P1]
    const REAL* __restrict__ sens_dwx,      // NULL or [n_sensors, P1]
    const REAL* __restrict__ sens_dwy,      // NULL or [n_sensors, P1]
    const REAL* __restrict__ pres_val,      // NULL or [n_sensors]
    const REAL* __restrict__ pres_grad_x,   // NULL or [n_sensors]
    const REAL* __restrict__ pres_grad_y,   // NULL or [n_sensors]
    const REAL* __restrict__ pres_hist,     // NULL or [n_samples]
    REAL* __restrict__ ring,                // [chunk_rows, n_cols]
    const int*  __restrict__ d_row,         // [1]
    const int*  __restrict__ d_sample_idx,  // NULL or [1]
    int row_offset,
    int Nx, int n_sensors, int obs_mode
#if BATCHED
    , int Ny_field, int chunk_rows, int pres_hist_b_stride
#endif
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sensors) return;
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nfield = (size_t)Ny_field * (size_t)Nx;
    F1 += _b * _nfield;
    if (F2 != 0) F2 += _b * _nfield;
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy += _b * (size_t)Ny_field;
    sens_xbase += _b * (size_t)n_sensors;
    sens_ybase += _b * (size_t)n_sensors;
    sens_wx += _b * (size_t)n_sensors * P1;
    sens_wy += _b * (size_t)n_sensors * P1;
    if (sens_dwx != 0) sens_dwx += _b * (size_t)n_sensors * P1;
    if (sens_dwy != 0) sens_dwy += _b * (size_t)n_sensors * P1;
    if (pres_val != 0) pres_val += _b * (size_t)n_sensors;
    if (pres_grad_x != 0) pres_grad_x += _b * (size_t)n_sensors;
    if (pres_grad_y != 0) pres_grad_y += _b * (size_t)n_sensors;
    if (pres_hist != 0) pres_hist += _b * (size_t)pres_hist_b_stride;
    ring += _b * (size_t)chunk_rows * ((obs_mode == 1) ? (size_t)n_sensors : ((size_t)2 * (size_t)n_sensors));
#endif
    const int xb = sens_xbase[k];
    const int yb = sens_ybase[k];
    const size_t row = (size_t)d_row[0] + (size_t)row_offset;
    const REAL* wx = sens_wx + (size_t)k * P1;
    const REAL* wy = sens_wy + (size_t)k * P1;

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
                v1 += w * F1[roff + (size_t)bx];
                v2 += w * F2[roff + (size_t)bx];
            }
        }
        const size_t out_off = row * ((size_t)2 * (size_t)n_sensors) + (size_t)2 * (size_t)k;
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
                vp += (wy_s * wx[bx] * inv_sqrt_wx[xb + bx]) * F1[roff + (size_t)bx];
            }
        }
        if (pres_val != 0 && pres_hist != 0) {
            vp += pres_hist[(size_t)d_sample_idx[0] + (size_t)row_offset] * pres_val[k];
        }
        ring[row * (size_t)n_sensors + (size_t)k] = vp;
    } else {
        const REAL* dwx = sens_dwx + (size_t)k * P1;
        const REAL* dwy = sens_dwy + (size_t)k * P1;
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
                const REAL val = F1[roff + (size_t)bx] * inv_sqrt_wx[xb + bx];
                vx += (wyb * dwx[bx]) * val;
                vy += (dwyb * wx[bx]) * val;
            }
        }
        if (pres_grad_x != 0 && pres_hist != 0) {
            const REAL gI = pres_hist[(size_t)d_sample_idx[0] + (size_t)row_offset];
            vx += gI * pres_grad_x[k];
            vy += gI * pres_grad_y[k];
        }
        const size_t out_off = row * ((size_t)2 * (size_t)n_sensors) + (size_t)2 * (size_t)k;
        ring[out_off + 0] = vx;
        ring[out_off + 1] = vy;
    }
}

// ---------------------------------------------------------------------------
// Deterministic 2-Pass Consistent Fluid Energy Reduction (Zero Cross-Block Atomics)
// Pass 1 computes per-block (ep, ek) on (32 x 8) cell tiles; Pass 2 reduces blocks
// in deterministic block-index order into energy_ring.
// ---------------------------------------------------------------------------
__global__ void fluid_energy_cells_kernel(
    const REAL* __restrict__ P_in,
    const REAL* __restrict__ I_in,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const REAL* __restrict__ pres_field,
    const REAL* __restrict__ pres_g_hist,
    const REAL* __restrict__ pres_I_hist,
    const int*  __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_inv_K,
    const REAL* __restrict__ cell_inv_rho,
    double* __restrict__ block_sums,
    const int* __restrict__ d_sample_idx,
    int row_offset,
    int Nx, int nx, int ny_f_cells,
#if BATCHED
    const REAL* __restrict__ hx_arr,
    int Ny_f, int pres_hist_b_stride
#else
    REAL hx
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nf = (size_t)Ny_f * (size_t)Nx;
    P_in += _b * _nf;
    I_in += _b * _nf;
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy_p += _b * (size_t)Ny_f;
    if (pres_field != 0) pres_field += _b * _nf;
    if (pres_g_hist != 0) pres_g_hist += _b * (size_t)pres_hist_b_stride;
    if (pres_I_hist != 0) pres_I_hist += _b * (size_t)pres_hist_b_stride;
    const size_t _ncf = (size_t)ny_f_cells;
    cell_hy += _b * _ncf;
    cell_inv_K += _b * _ncf;
    cell_inv_rho += _b * _ncf;
    const size_t _n_blocks = (size_t)gridDim.x * (size_t)gridDim.y;
    block_sums += _b * _n_blocks * 2ULL;
    const REAL hx = hx_arr[_b];
#endif
    __shared__ REAL sh_p[SY_E][SX_E];
    __shared__ REAL sh_i[SY_E][SX_E];
    __shared__ double sh_wep[8];
    __shared__ double sh_wek[8];

    const int tid = threadIdx.x;
    const int tx = tid & 31;
    const int ty = tid >> 5;
    const int ex0 = blockIdx.x * 32;
    const int ey0 = blockIdx.y * 8;
    const int ex1 = (ex0 + 31 < nx) ? (ex0 + 31) : (nx - 1);
    const int ey1 = (ey0 + 7 < ny_f_cells) ? (ey0 + 7) : (ny_f_cells - 1);

    const int x_min = ex0 * DEG;
    const int x_max = ex1 * DEG + DEG;
    const int y_min = cell_node_base[ey0];
    const int y_max = cell_node_base[ey1] + DEG;
    const int load_nx = x_max - x_min + 1;
    const int load_ny = y_max - y_min + 1;

    const size_t sidx = (pres_field != 0 && (pres_g_hist != 0 || pres_I_hist != 0))
        ? ((size_t)d_sample_idx[0] + (size_t)row_offset) : 0;
    const REAL g_val = (pres_field != 0 && pres_g_hist != 0) ? pres_g_hist[sidx] : (REAL)0.0;
    const REAL i_val = (pres_field != 0 && pres_I_hist != 0) ? pres_I_hist[sidx] : (REAL)0.0;

    for (int ly = ty; ly < load_ny; ly += 8) {
        const int gy = y_min + ly;
        const REAL inv_y = inv_sqrt_wy_p[gy];
        const size_t roff = (size_t)gy * (size_t)Nx + (size_t)x_min;
        for (int lx = tx; lx < load_nx; lx += 32) {
            const size_t off = roff + (size_t)lx;
            const REAL inv_s = inv_sqrt_wx[x_min + lx] * inv_y;
            REAL pv = P_in[off] * inv_s;
            REAL iv = I_in[off] * inv_s;
            if (pres_field != 0) {
                const REAL pd = pres_field[off];
                pv += g_val * pd;
                iv += i_val * pd;
            }
            sh_p[ly][lx] = pv;
            sh_i[ly][lx] = iv;
        }
    }
    __syncthreads();

    double ep = 0.0;
    double ek = 0.0;
    const int ex = ex0 + tx;
    const int ey = ey0 + ty;
    if (ex < nx && ey < ny_f_cells) {
        const int ly0 = cell_node_base[ey] - y_min;
        const int lx0 = tx * DEG;
        const REAL hy = cell_hy[ey];
        const REAL inv_K = cell_inv_K[ey];
        const REAL inv_rho = cell_inv_rho[ey];

        REAL t[P1][P1];
        // 1) p^T (M_y x M_x) p
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh_p[ly0 + by][lx0 + bx];
            apply_M1_arr(row, t[by]);
        }
        REAL mp_sum = (REAL)0.0;
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            REAL col[P1], out[P1];
            #pragma unroll
            for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
            apply_M1_arr(col, out);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) mp_sum += sh_p[ly0 + ay][lx0 + ax] * out[ay];
        }

        // 2) I^T (M_y x K_x) I
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh_i[ly0 + by][lx0 + bx];
            apply_K1_arr(row, t[by]);
        }
        REAL kp_km = (REAL)0.0;
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            REAL col[P1], out[P1];
            #pragma unroll
            for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
            apply_M1_arr(col, out);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) kp_km += sh_i[ly0 + ay][lx0 + ax] * out[ay];
        }

        // 3) I^T (K_y x M_x) I
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh_i[ly0 + by][lx0 + bx];
            apply_M1_arr(row, t[by]);
        }
        REAL kp_mk = (REAL)0.0;
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            REAL col[P1], out[P1];
            #pragma unroll
            for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
            apply_K1_arr(col, out);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) kp_mk += sh_i[ly0 + ay][lx0 + ax] * out[ay];
        }

        ep = 0.5 * (double)inv_K * (double)hx * (double)hy * (double)mp_sum;
        ek = 0.5 * (double)inv_rho * (
            ((double)hy / (double)hx) * (double)kp_km + ((double)hx / (double)hy) * (double)kp_mk
        );
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ep += __shfl_down_sync(0xffffffffu, ep, off);
        ek += __shfl_down_sync(0xffffffffu, ek, off);
    }
    if (tx == 0) {
        sh_wep[ty] = ep;
        sh_wek[ty] = ek;
    }
    __syncthreads();
    if (tid == 0) {
        double sep = 0.0, sek = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sep += sh_wep[w];
            sek += sh_wek[w];
        }
        const size_t bid = (size_t)blockIdx.y * (size_t)gridDim.x + (size_t)blockIdx.x;
        block_sums[bid * 2ULL + 0] = sep;
        block_sums[bid * 2ULL + 1] = sek;
    }
}

__global__ void fluid_energy_reduce_kernel(
    const double* __restrict__ block_sums,
    int n_blocks,
    double* __restrict__ energy_ring,
    const int* __restrict__ d_row,
    int row_offset
#if BATCHED
    , int chunk_rows
#endif
) {
    __shared__ double sh_ep[256];
    __shared__ double sh_ek[256];
    const int tid = threadIdx.x;
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    block_sums += _b * (size_t)n_blocks * 2ULL;
    energy_ring += _b * (size_t)chunk_rows * 2ULL;
#endif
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
#if BATCHED
    , int chunk_rows
#endif
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) {
#if BATCHED
        energy_ring += (size_t)blockIdx.z * (size_t)chunk_rows * 2;
#endif
        const size_t row = (size_t)d_row[0] + (size_t)row_offset + (size_t)k;
        energy_ring[row * 2 + 0] = 0.0;
        energy_ring[row * 2 + 1] = 0.0;
    }
}

#if !BATCHED
// ---------------------------------------------------------------------------
// Proposition 2 Strang(RKL2, Wave-RK4, RKL2) Nodal Helpers for Exact-GL Q1/Q2
// ---------------------------------------------------------------------------
// Y_out may alias Y_0 on the final RKL2 stage (j == s); omit __restrict__ on that pair.
__global__ void rkl2_axpby_kernel(
    const REAL* Y_0,
    REAL* __restrict__ L_0,
    const REAL* __restrict__ Y_jm1,
    const REAL* __restrict__ Y_jm2,
    const REAL* __restrict__ DY_cur,
    REAL* Y_out,
    int is_first_stage,
    REAL mu_j, REAL nu_j, REAL c_y0, REAL c_lcur, REAL c_l0,
    size_t n
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) return;
    const REAL l_cur = -DY_cur[idx];
    if (is_first_stage) {
        L_0[idx] = l_cur;
        Y_out[idx] = Y_0[idx] + c_lcur * l_cur;
    } else {
        Y_out[idx] = mu_j * Y_jm1[idx] + nu_j * Y_jm2[idx] + c_y0 * Y_0[idx]
            + c_lcur * l_cur + c_l0 * L_0[idx];
    }
}

__global__ void wave_rk4_solid_update_exact(
    REAL* __restrict__ U1_base, REAL* __restrict__ U2_base,
    REAL* __restrict__ V1_base, REAL* __restrict__ V2_base,
    const REAL* __restrict__ U1_in, const REAL* __restrict__ U2_in,
    const REAL* __restrict__ V1_in, const REAL* __restrict__ V2_in,
    REAL* __restrict__ U1_out, REAL* __restrict__ U2_out,
    REAL* __restrict__ V1_out, REAL* __restrict__ V2_out,
    REAL* __restrict__ acc_u1, REAL* __restrict__ acc_u2,
    REAL* __restrict__ acc_v1, REAL* __restrict__ acc_v2,
    const REAL* __restrict__ KU1, const REAL* __restrict__ KU2,
    const REAL* __restrict__ P_in,
    const REAL* __restrict__ load_u1,
    const REAL* __restrict__ load_u2,
    int load_row_lo, int load_row_hi,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int src_stride_terms,
    int stage_idx, REAL dt,
    int Nx, int Ny_s, int nx, REAL hx,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const int* __restrict__ s_iface_frow,
    const REAL* __restrict__ s_iface_sign
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)Ny_s * (size_t)Nx;
    if (idx >= n) return;
    const int gj = (int)(idx / (size_t)Nx);
    const int gi = (int)(idx - (size_t)gj * (size_t)Nx);

    REAL a1 = -KU1[idx];
    REAL a2 = -KU2[idx];
#if HAS_IFACE
    if (P_in != 0) {
        const int frow = s_iface_frow[gj];
        if (frow >= 0) {
            const REAL c_p = s_iface_sign[gj] * contract_1d_x_row(
                P_in + (size_t)frow * (size_t)Nx, inv_sqrt_wx, inv_sqrt_wy_p[frow], gi, Nx, nx, hx
            );
            a2 -= c_p * (inv_sqrt_wx[gi] * inv_sqrt_wy_s[gj]);
        }
    }
#endif
    if (load_row_lo <= load_row_hi && gj >= load_row_lo && gj <= load_row_hi && src_table != 0) {
        const size_t s_base = ((((size_t)d_step[0] + (size_t)step_offset) * 4) + (size_t)stage_idx) * (size_t)src_stride_terms;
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

__global__ void wave_rk4_fluid_update_exact(
    REAL* __restrict__ Z_base, REAL* __restrict__ P_base,
    const REAL* __restrict__ Z_in, const REAL* __restrict__ P_in,
    REAL* __restrict__ Z_out, REAL* __restrict__ P_out,
    REAL* __restrict__ acc_z, REAL* __restrict__ acc_p,
    const REAL* __restrict__ KZ,
    const REAL* __restrict__ V2_in,
    const REAL* __restrict__ H0,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    int load_row_lo, int load_row_hi,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int src_stride_terms,
    int stage_idx, REAL dt,
    int Nx, int Ny_f, int nx, REAL hx,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const signed char* __restrict__ free_mask,
    const int* __restrict__ f_iface_srow,
    const REAL* __restrict__ f_iface_sign
) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)Ny_f * (size_t)Nx;
    if (idx >= n) return;
    const int gj = (int)(idx / (size_t)Nx);
    const int gi = (int)(idx - (size_t)gj * (size_t)Nx);

#if HAS_F_DIR
    if (!free_mask[idx]) {
        if (stage_idx < 3) {
            Z_out[idx] = (REAL)0.0;
            P_out[idx] = (REAL)0.0;
        }
        return;
    }
#endif
    REAL dp = -KZ[idx];
#if HAS_IFACE
    if (V2_in != 0) {
        const int srow = f_iface_srow[gj];
        if (srow >= 0) {
            const REAL c_v = f_iface_sign[gj] * contract_1d_x_row(
                V2_in + (size_t)srow * (size_t)Nx, inv_sqrt_wx, inv_sqrt_wy_s[srow], gi, Nx, nx, hx
            );
            dp += c_v * (inv_sqrt_wx[gi] * inv_sqrt_wy_p[gj]);
        }
    }
#endif
    if (H0 != 0) dp += H0[idx];
    if (load_row_lo <= load_row_hi && gj >= load_row_lo && gj <= load_row_hi && src_table != 0) {
        const size_t s_base = ((((size_t)d_step[0] + (size_t)step_offset) * 4) + (size_t)stage_idx) * (size_t)src_stride_terms;
        const size_t loff = (size_t)(gj - load_row_lo) * (size_t)Nx + (size_t)gi;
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
#endif

"""
