"""Fused solid and acoustic fluid RK4 stage CUDA kernels."""

from __future__ import annotations

RK4_KERNELS = r"""
// ---------------------------------------------------------------------------
// Fused Solid RK4 Stage Kernel (cell-centered even-odd tile, 2-color scatter)
// ---------------------------------------------------------------------------
__global__ void solid_rk4_stage(
    const REAL* __restrict__ U1_base, const REAL* __restrict__ U2_base,
    const REAL* __restrict__ V1_base, const REAL* __restrict__ V2_base,
    const REAL* __restrict__ U1_in,   const REAL* __restrict__ U2_in,
    const REAL* __restrict__ V1_in,   const REAL* __restrict__ V2_in,
    REAL* __restrict__ U1_out,        REAL* __restrict__ U2_out,
    REAL* __restrict__ V1_out,        REAL* __restrict__ V2_out,
    REAL* __restrict__ acc_u1,        REAL* __restrict__ acc_u2,
    REAL* __restrict__ acc_v1,        REAL* __restrict__ acc_v2,
    const REAL* __restrict__ P_in,            // NULL if uncoupled
    REAL* __restrict__ au2_iface,             // NULL if uncoupled, shape [n_ifaces, Nx]
    const REAL* __restrict__ load_u1,         // NULL or compact [load_row_hi - load_row_lo + 1, Nx]
    const REAL* __restrict__ load_u2,
    int load_row_lo,
    int load_row_hi,
    const REAL* __restrict__ src_table,       // NULL or [n_steps, 4, n_terms]
    const int*  __restrict__ d_step,          // NULL or [1]
    int step_offset,
    int src_stride_terms,
    int stage_idx,
    REAL dt,
    int Nx, int Ny_s, int nx,
#if BATCHED
    const REAL* __restrict__ hx_arr,
    const REAL* __restrict__ alpha_sp_arr,
    const REAL* __restrict__ beta_sp_arr,
#else
    REAL hx,
    REAL alpha_sp, REAL beta_sp,
#endif
    const REAL* __restrict__ inv_sqrt_wx,     // [Nx]
    const REAL* __restrict__ inv_sqrt_wy_s,   // [Ny_s]
    const REAL* __restrict__ inv_sqrt_wy_p,   // NULL or [Ny_f]
    const int*  __restrict__ cell_lo,         // [Ny_s]
    const int*  __restrict__ cell_hi,         // [Ny_s]
    const int*  __restrict__ cell_node_base,  // [ny_s_cells]
    const REAL* __restrict__ cell_hy,         // [ny_s_cells]
    const REAL* __restrict__ cell_rho,        // [ny_s_cells]
    const REAL* __restrict__ cell_D,          // [ny_s_cells, 6]
    const REAL* __restrict__ cell_Dv,         // [ny_s_cells, 6]
    const signed char* __restrict__ cell_has_visco, // [ny_s_cells]
    const signed char* __restrict__ cell_has_gy,    // [ny_s_cells]
    const REAL* __restrict__ sy_m,            // [ny_s_cells, P1, P1]
    const REAL* __restrict__ sy_k,            // [ny_s_cells, P1, P1]
    const REAL* __restrict__ sy_g,            // [ny_s_cells, P1, P1]
    const signed char* __restrict__ col_has_gx,     // [nx]
    const REAL* __restrict__ sx_m,            // [nx, P1, P1]
    const REAL* __restrict__ sx_k,            // [nx, P1, P1]
    const REAL* __restrict__ sx_g,            // [nx, P1, P1]
    const int*  __restrict__ iface_fluid_row, // [Ny_s], -1 if none
    const int*  __restrict__ iface_slot,      // [Ny_s], -1 if none
    const REAL* __restrict__ iface_sign,      // [Ny_s], 0, +1, or -1
    int has_any_damping,
    REAL s_force_direct
#if BATCHED
    , int Ny_f, int ny_s_cells, int n_ifaces, long long src_b_stride
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _ns = (size_t)Ny_s * (size_t)Nx;
    U1_base += _b * _ns; U2_base += _b * _ns; V1_base += _b * _ns; V2_base += _b * _ns;
    U1_in   += _b * _ns; U2_in   += _b * _ns; V1_in   += _b * _ns; V2_in   += _b * _ns;
    U1_out  += _b * _ns; U2_out  += _b * _ns; V1_out  += _b * _ns; V2_out  += _b * _ns;
    acc_u1  += _b * _ns; acc_u2  += _b * _ns; acc_v1  += _b * _ns; acc_v2  += _b * _ns;
#if HAS_IFACE
    if (P_in != 0) P_in += _b * (size_t)Ny_f * (size_t)Nx;
    if (au2_iface != 0) au2_iface += _b * (size_t)n_ifaces * (size_t)Nx;
    if (inv_sqrt_wy_p != 0) inv_sqrt_wy_p += _b * (size_t)Ny_f;
#endif
    const size_t _lstride = (load_row_lo <= load_row_hi)
        ? ((size_t)(load_row_hi - load_row_lo + 1) * (size_t)Nx) : 0;
    if (load_u1 != 0) load_u1 += _b * _lstride;
    if (load_u2 != 0) load_u2 += _b * _lstride;
    if (src_table != 0) src_table += _b * (size_t)src_b_stride;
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
                    cell_has_gy[ey]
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
            if (!hd) {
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
        const int roff = gy * Nx + x_min;
        for (int lx = tx; lx < load_nx; lx += TILE_NX) {
            const REAL inv_s = inv_sqrt_wx[x_min + lx] * inv_y;
            sh_f1[ly][lx] = U1_in[roff + lx] * inv_s;
            sh_f2[ly][lx] = U2_in[roff + lx] * inv_s;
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
            const int doff = ey * 6;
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
            const int roff = gy * Nx + x_min;
            for (int lx = tx; lx < load_nx; lx += TILE_NX) {
                const REAL inv_s = inv_sqrt_wx[x_min + lx] * inv_y;
                sh_f1[ly][lx] = V1_in[roff + lx] * inv_s;
                sh_f2[ly][lx] = V2_in[roff + lx] * inv_s;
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
                    const int ly0 = ybase - y_min;
                    const int lx0 = xbase - x_min;
                    const REAL hy = cell_hy[ey];
                    const int doff = ey * 6;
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
                            sh_f1, sh_f2, ly0, lx0, sx_m, sx_k, sx_g, ex * P1 * P1,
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
                            sh_f1, sh_f2, ly0, lx0, sy_m, sy_k, sy_g, ey * P1 * P1,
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

    // Stride-1 coalesced node epilogue: interface coupling, compact forcing, fused RK4 update.
    const REAL sf_val = (load_row_lo <= load_row_hi)
        ? ((src_table != 0)
            ? src_table[(((size_t)(d_step[0] + step_offset)) * 4 + (size_t)stage_idx) * (size_t)src_stride_terms + 0]
            : s_force_direct)
        : (REAL)0.0;

    for (int oy = ty; oy < BY; oy += TILE_NY) {
        const int gj = j0 + oy;
        if (gj >= Ny_s) continue;
#if HAS_IFACE
        const int frow = (P_in != 0) ? iface_fluid_row[gj] : -1;
#endif
        const REAL inv_wy = inv_sqrt_wy_s[gj];
        const int row_has_load = (sf_val != (REAL)0.0 && gj >= load_row_lo && gj <= load_row_hi);
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            const int gi = i0 + ox;
            if (gi >= Nx) continue;

            REAL r1 = sh_r1[oy][ox];
            REAL r2 = sh_r2[oy][ox];

#if HAS_IFACE
            if (frow >= 0) {
                const REAL cp = contract_1d_x_row(
                    P_in + frow * Nx, inv_sqrt_wx, inv_sqrt_wy_p[frow], gi, Nx, nx, hx
                );
                r2 += iface_sign[gj] * cp;
            }
#endif

            const int goff = gj * Nx + gi;
            const REAL inv_s = inv_sqrt_wx[gi] * inv_wy;
            REAL a1 = -r1 * inv_s;
            REAL a2 = -r2 * inv_s;

            if (row_has_load) {
                const int loff = (gj - load_row_lo) * Nx + gi;
                if (load_u1 != 0) a1 += sf_val * load_u1[loff];
                if (load_u2 != 0) a2 += sf_val * load_u2[loff];
            }

#if HAS_IFACE
            if (au2_iface != 0 && frow >= 0) {
                const int slot = iface_slot[gj];
                au2_iface[slot * Nx + gi] = a2 * inv_s;
            }
#endif

            const REAL vs1 = V1_in[goff];
            const REAL vs2 = V2_in[goff];
            if (stage_idx == 0) {
                acc_u1[goff] = vs1;
                acc_u2[goff] = vs2;
                acc_v1[goff] = a1;
                acc_v2[goff] = a2;
                const REAL h = (REAL)0.5 * dt;
                U1_out[goff] = U1_base[goff] + h * vs1;
                U2_out[goff] = U2_base[goff] + h * vs2;
                V1_out[goff] = vs1 + h * a1;
                V2_out[goff] = vs2 + h * a2;
            } else if (stage_idx == 1) {
                acc_u1[goff] += (REAL)2.0 * vs1;
                acc_u2[goff] += (REAL)2.0 * vs2;
                acc_v1[goff] += (REAL)2.0 * a1;
                acc_v2[goff] += (REAL)2.0 * a2;
                const REAL h = (REAL)0.5 * dt;
                U1_out[goff] = U1_base[goff] + h * vs1;
                U2_out[goff] = U2_base[goff] + h * vs2;
                V1_out[goff] = V1_base[goff] + h * a1;
                V2_out[goff] = V2_base[goff] + h * a2;
            } else if (stage_idx == 2) {
                acc_u1[goff] += (REAL)2.0 * vs1;
                acc_u2[goff] += (REAL)2.0 * vs2;
                acc_v1[goff] += (REAL)2.0 * a1;
                acc_v2[goff] += (REAL)2.0 * a2;
                U1_out[goff] = U1_base[goff] + dt * vs1;
                U2_out[goff] = U2_base[goff] + dt * vs2;
                V1_out[goff] = V1_base[goff] + dt * a1;
                V2_out[goff] = V2_base[goff] + dt * a2;
            } else {
                const REAL c6 = dt / (REAL)6.0;
                U1_out[goff] = U1_base[goff] + c6 * (acc_u1[goff] + vs1);
                U2_out[goff] = U2_base[goff] + c6 * (acc_u2[goff] + vs2);
                V1_out[goff] = V1_base[goff] + c6 * (acc_v1[goff] + a1);
                V2_out[goff] = V2_base[goff] + c6 * (acc_v2[goff] + a2);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Acoustic Fluid RK4 Stage Kernel (cell-centered even-odd tile, 2-color)
// ---------------------------------------------------------------------------
#if IS_FP32
__launch_bounds__(BLOCK_THREADS, FLUID_FP32_MIN_BLOCKS)
#endif
__global__ void fluid_rk4_stage(
    const REAL* __restrict__ P_base, const REAL* __restrict__ W_base, const REAL* __restrict__ I_base,
    const REAL* __restrict__ P_in,   const REAL* __restrict__ W_in,
    REAL* __restrict__ P_out,        REAL* __restrict__ W_out,        REAL* __restrict__ I_out,
    REAL* __restrict__ acc_p,        REAL* __restrict__ acc_w,        REAL* __restrict__ acc_I,
    const REAL* __restrict__ au2_iface,      // NULL if uncoupled, [n_ifaces, Nx]
    const REAL* __restrict__ load_p0,        // NULL or compact [load_row_hi - load_row_lo + 1, Nx]
    const REAL* __restrict__ load_dp,        // NULL or compact [load_row_hi - load_row_lo + 1, Nx]
    int load_row_lo,
    int load_row_hi,
    const REAL* __restrict__ src_table,      // NULL or [n_steps, 4, n_terms]
    const int*  __restrict__ d_step,         // NULL or [1]
    int step_offset,
    int src_stride_terms,
    int stage_idx,
    REAL dt,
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
    const REAL* __restrict__ rad_right,
    const int*  __restrict__ iface_slot,
    const REAL* __restrict__ iface_sign,
    int has_any_damping,
    REAL s_p0_direct,
    REAL s_dp_direct
#if BATCHED
    , int ny_f_cells, int n_ifaces, long long src_b_stride
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nf = (size_t)Ny_f * (size_t)Nx;
    P_base += _b * _nf; W_base += _b * _nf;
    if (I_base != 0) I_base += _b * _nf;
    P_in   += _b * _nf; W_in   += _b * _nf;
    P_out  += _b * _nf; W_out  += _b * _nf;
    if (I_out != 0) I_out += _b * _nf;
    acc_p  += _b * _nf; acc_w  += _b * _nf;
    if (acc_I != 0) acc_I += _b * _nf;
#if HAS_F_DIR
    free_mask += _b * _nf;
#endif
#if HAS_IFACE
    if (au2_iface != 0) au2_iface += _b * (size_t)n_ifaces * (size_t)Nx;
#endif
    const size_t _lstride = (load_row_lo <= load_row_hi)
        ? ((size_t)(load_row_hi - load_row_lo + 1) * (size_t)Nx) : 0;
    if (load_p0 != 0) load_p0 += _b * _lstride;
    if (load_dp != 0) load_dp += _b * _lstride;
    if (src_table != 0) src_table += _b * (size_t)src_b_stride;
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
    __shared__ int blk_has_damp;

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

    if (tid == 0) {
        int hd = 0;
        if (has_any_damping) {
            for (int ey = ey_b0; ey <= ey_b1; ++ey) {
                if (cell_has_gy[ey]
#if HAS_F_RAD
                    || (ex_b0 == 0 && rad_left[ey] != (REAL)0.0)
                    || (ex_b1 == nx - 1 && rad_right[ey] != (REAL)0.0)
#endif
                ) {
                    hd = 1;
                    break;
                }
            }
            if (!hd) {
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
        const int roff = gy * Nx + x_min;
        for (int lx = tx; lx < load_nx; lx += TILE_NX) {
            const int off = roff + lx;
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
            const int roff = gy * Nx + x_min;
            for (int lx = tx; lx < load_nx; lx += TILE_NX) {
                const int off = roff + lx;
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
                const int h_gx = (int)col_has_gx[ex];
                const int h_gy = (int)cell_has_gy[ey];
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
                            sh_f, ly0, lx0, sx_m, sx_k, ex * P1 * P1,
                            alpha_mass, beta_hy_hx_ir, beta_hx_hy_ir, loc_r
                        );
                    }
                    if (h_gy) {
                        cell_fluid_ysp_add(
                            sh_f, ly0, lx0, sy_m, sy_k, ey * P1 * P1,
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

    // Stride-1 coalesced node epilogue: horizontal radiation, coupling, compact forcing, RK4.
    const REAL s0_val = (load_row_lo <= load_row_hi)
        ? ((src_table != 0)
            ? src_table[(((size_t)(d_step[0] + step_offset)) * 4 + (size_t)stage_idx) * (size_t)src_stride_terms + 0]
            : s_p0_direct)
        : (REAL)0.0;
    const REAL s2_val = (load_row_lo <= load_row_hi)
        ? ((src_table != 0 && src_stride_terms > 2)
            ? src_table[(((size_t)(d_step[0] + step_offset)) * 4 + (size_t)stage_idx) * (size_t)src_stride_terms + 2]
            : s_dp_direct)
        : (REAL)0.0;
    const int track_I = (I_base != 0);

    for (int oy = ty; oy < BY; oy += TILE_NY) {
        const int gj = j0 + oy;
        if (gj >= Ny_f) continue;
        const REAL inv_wy = inv_sqrt_wy_p[gj];
#if HAS_F_RAD
        const REAL rad_h = has_any_damping ? rad_horiz[gj] : (REAL)0.0;
#else
        const REAL rad_h = (REAL)0.0;
#endif
#if HAS_IFACE
        const int slot = (au2_iface != 0) ? iface_slot[gj] : -1;
#endif
        const int row_has_load = (gj >= load_row_lo && gj <= load_row_hi);
        for (int ox = tx; ox < BX; ox += TILE_NX) {
            const int gi = i0 + ox;
            if (gi >= Nx) continue;

            const int goff = gj * Nx + gi;
#if HAS_F_DIR
            if (!free_mask[goff]) {
                if (stage_idx == 0) {
                    acc_p[goff] = (REAL)0.0;
                    acc_w[goff] = (REAL)0.0;
                    if (track_I) acc_I[goff] = (REAL)0.0;
                    P_out[goff] = (REAL)0.0;
                    W_out[goff] = (REAL)0.0;
                } else if (stage_idx < 3) {
                    P_out[goff] = (REAL)0.0;
                    W_out[goff] = (REAL)0.0;
                } else {
                    P_out[goff] = (REAL)0.0;
                    W_out[goff] = (REAL)0.0;
                    if (track_I) I_out[goff] = (REAL)0.0;
                }
                continue;
            }
#endif

            REAL rp = sh_r[oy][ox];

#if HAS_F_RAD
            if (rad_h != (REAL)0.0) {
                const REAL rw = contract_1d_x_row(
                    W_in + gj * Nx, inv_sqrt_wx, inv_wy, gi, Nx, nx, hx
                );
                rp += rad_h * rw;
            }
#endif

#if HAS_IFACE
            if (slot >= 0) {
                const int ex_lo = (gi % DEG == 0) ? ((gi > 0) ? (gi / DEG - 1) : 0) : (gi / DEG);
                const int ex_hi = (gi % DEG == 0) ? ((gi / DEG < nx) ? (gi / DEG) : (nx - 1)) : (gi / DEG);
                const REAL* arow = au2_iface + slot * Nx;
                REAL ct_au = (REAL)0.0;
                for (int ex = ex_lo; ex <= ex_hi; ++ex) {
                    const int base = ex * DEG;
                    const int ax = gi - base;
                    REAL s = (REAL)0.0;
                    #pragma unroll
                    for (int bx = 0; bx < P1; ++bx) s += c_M1[ax][bx] * arow[base + bx];
                    ct_au += hx * s;
                }
                rp -= iface_sign[gj] * ct_au;
            }
#endif

            const REAL inv_s = inv_sqrt_wx[gi] * inv_wy;
            REAL ap = -rp * inv_s;

            if (row_has_load) {
                const int loff = (gj - load_row_lo) * Nx + gi;
                if (load_p0 != 0 && s0_val != (REAL)0.0) ap += s0_val * load_p0[loff];
                if (load_dp != 0 && s2_val != (REAL)0.0) ap += s2_val * load_dp[loff];
            }

            const REAL ws = W_in[goff];
            if (stage_idx == 0) {
                const REAL ps = P_in[goff];
                acc_p[goff] = ws;
                acc_w[goff] = ap;
                if (track_I) acc_I[goff] = ps;
                const REAL h = (REAL)0.5 * dt;
                P_out[goff] = ps + h * ws;
                W_out[goff] = ws + h * ap;
            } else if (stage_idx == 1) {
                acc_p[goff] += (REAL)2.0 * ws;
                acc_w[goff] += (REAL)2.0 * ap;
                if (track_I) acc_I[goff] += (REAL)2.0 * P_in[goff];
                const REAL h = (REAL)0.5 * dt;
                P_out[goff] = P_base[goff] + h * ws;
                W_out[goff] = W_base[goff] + h * ap;
            } else if (stage_idx == 2) {
                acc_p[goff] += (REAL)2.0 * ws;
                acc_w[goff] += (REAL)2.0 * ap;
                if (track_I) acc_I[goff] += (REAL)2.0 * P_in[goff];
                P_out[goff] = P_base[goff] + dt * ws;
                W_out[goff] = W_base[goff] + dt * ap;
            } else {
                const REAL c6 = dt / (REAL)6.0;
                P_out[goff] = P_base[goff] + c6 * (acc_p[goff] + ws);
                W_out[goff] = W_base[goff] + c6 * (acc_w[goff] + ap);
                if (track_I) I_out[goff] = I_base[goff] + c6 * (acc_I[goff] + P_in[goff]);
            }
        }
    }
}

"""
