"""Fused solid and acoustic fluid RK4 stage CUDA kernels."""

from __future__ import annotations

from wavesimfem.matrix_free.kernels._common import FLUID_TWO_PASS_BODY, SOLID_TWO_PASS_BODY

RK4_KERNELS = (
    r"""
// ---------------------------------------------------------------------------
// Fused Solid RK4 Stage Kernel (cell-centered even-odd tile, 2-color scatter)
// ---------------------------------------------------------------------------
__global__ void solid_rk4_stage(
    REAL* __restrict__ U1_base, REAL* __restrict__ U2_base,
    REAL* __restrict__ V1_base, REAL* __restrict__ V2_base,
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
    int has_any_damping
#if BATCHED
    , int Ny_f, int ny_s_cells, int n_ifaces, long long src_b_stride
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _ns = (size_t)Ny_s * (size_t)Nx;
    U1_base += _b * _ns; U2_base += _b * _ns; V1_base += _b * _ns; V2_base += _b * _ns;
    U1_in   += _b * _ns; U2_in   += _b * _ns; V1_in   += _b * _ns; V2_in   += _b * _ns;
    if (U1_out != 0) {
        U1_out += _b * _ns; U2_out += _b * _ns; V1_out += _b * _ns; V2_out += _b * _ns;
    }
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
"""
    + SOLID_TWO_PASS_BODY
    + r"""
    // Stride-1 coalesced node epilogue: interface coupling, compact forcing, fused RK4 update.
    const REAL sf_val = (load_row_lo <= load_row_hi && src_table != 0)
        ? src_table[((((size_t)d_step[0] + (size_t)step_offset) * 4) + (size_t)stage_idx) * (size_t)src_stride_terms + 0]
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
                    P_in + (size_t)frow * (size_t)Nx, inv_sqrt_wx, inv_sqrt_wy_p[frow], gi, Nx, nx, hx
                );
                r2 += iface_sign[gj] * cp;
            }
#endif

            const size_t goff = (size_t)gj * (size_t)Nx + (size_t)gi;
            const REAL inv_s = inv_sqrt_wx[gi] * inv_wy;
            REAL a1 = -r1 * inv_s;
            REAL a2 = -r2 * inv_s;

            if (row_has_load) {
                const size_t loff = (size_t)(gj - load_row_lo) * (size_t)Nx + (size_t)gi;
                if (load_u1 != 0) a1 += sf_val * load_u1[loff];
                if (load_u2 != 0) a2 += sf_val * load_u2[loff];
            }

#if HAS_IFACE
            if (au2_iface != 0 && frow >= 0) {
                const int slot = iface_slot[gj];
                au2_iface[(size_t)slot * (size_t)Nx + (size_t)gi] = a2 * inv_s;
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
                U1_out[goff] = U1_in[goff] + h * vs1;
                U2_out[goff] = U2_in[goff] + h * vs2;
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
                U1_base[goff] += c6 * (acc_u1[goff] + vs1);
                U2_base[goff] += c6 * (acc_u2[goff] + vs2);
                V1_base[goff] += c6 * (acc_v1[goff] + a1);
                V2_base[goff] += c6 * (acc_v2[goff] + a2);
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
    REAL* __restrict__ P_base, REAL* __restrict__ W_base, REAL* __restrict__ I_inout,
    const REAL* __restrict__ P_in,   const REAL* __restrict__ W_in,
    REAL* __restrict__ P_out,        REAL* __restrict__ W_out,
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
    int has_any_damping
#if BATCHED
    , int ny_f_cells, int n_ifaces, long long src_b_stride
#else
    , int row_lo, int row_hi, REAL* __restrict__ collar_k_out, int collar_row_lo, int collar_n_rows,
    const REAL* __restrict__ poly_c0, int poly_row0,
    const REAL* __restrict__ poly_c1, int poly_row1,
    REAL poly_s_frac
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nf = (size_t)Ny_f * (size_t)Nx;
    P_base += _b * _nf; W_base += _b * _nf;
    if (I_inout != 0) I_inout += _b * _nf;
    P_in   += _b * _nf; W_in   += _b * _nf;
    if (P_out != 0) {
        P_out += _b * _nf; W_out += _b * _nf;
    }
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
    const int j_row_lo = 0;
    const int j_row_hi = Ny_f;
#else
    const int j_row_lo = row_lo;
    const int j_row_hi = row_hi;
#endif
"""
    + FLUID_TWO_PASS_BODY
    + r"""
    // Stride-1 coalesced node epilogue: horizontal radiation, coupling, compact forcing, RK4.
    const REAL s0_val = (load_row_lo <= load_row_hi && src_table != 0)
        ? src_table[((((size_t)d_step[0] + (size_t)step_offset) * 4) + (size_t)stage_idx) * (size_t)src_stride_terms + 0]
        : (REAL)0.0;
    const REAL s1_val = (load_row_lo <= load_row_hi && src_table != 0 && src_stride_terms > 1)
        ? src_table[((((size_t)d_step[0] + (size_t)step_offset) * 4) + (size_t)stage_idx) * (size_t)src_stride_terms + 1]
        : (REAL)0.0;
    const int track_I = (I_inout != 0);

    for (int oy = ty; oy < BY; oy += TILE_NY) {
        const int gj = j0 + oy;
        if (gj >= j_row_hi) continue;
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

            const size_t goff = (size_t)gj * (size_t)Nx + (size_t)gi;
#if !BATCHED
            if ((poly_c0 != 0 && gj == poly_row0) || (poly_c1 != 0 && gj == poly_row1)) {
                const REAL* pc = (poly_c0 != 0 && gj == poly_row0) ? poly_c0 : poly_c1;
                const size_t n = (size_t)Nx;
                const REAL kp = pc[0 * n + (size_t)gi]
                    + poly_s_frac * (pc[2 * n + (size_t)gi] + poly_s_frac * pc[4 * n + (size_t)gi]);
                const REAL kw = pc[1 * n + (size_t)gi]
                    + poly_s_frac * (pc[3 * n + (size_t)gi] + poly_s_frac * pc[5 * n + (size_t)gi]);
                if (stage_idx == 0) {
                    acc_p[goff] = kp;
                    acc_w[goff] = kw;
                    const REAL h = (REAL)0.5 * dt;
                    P_out[goff] = P_base[goff] + h * kp;
                    W_out[goff] = W_base[goff] + h * kw;
                } else if (stage_idx == 1) {
                    acc_p[goff] += (REAL)2.0 * kp;
                    acc_w[goff] += (REAL)2.0 * kw;
                    const REAL h = (REAL)0.5 * dt;
                    P_out[goff] = P_base[goff] + h * kp;
                    W_out[goff] = W_base[goff] + h * kw;
                } else if (stage_idx == 2) {
                    acc_p[goff] += (REAL)2.0 * kp;
                    acc_w[goff] += (REAL)2.0 * kw;
                    P_out[goff] = P_base[goff] + dt * kp;
                    W_out[goff] = W_base[goff] + dt * kw;
                } else {
                    const REAL c6 = dt / (REAL)6.0;
                    P_base[goff] += c6 * (acc_p[goff] + kp);
                    W_base[goff] += c6 * (acc_w[goff] + kw);
                }
                continue;
            }
#endif
#if HAS_F_DIR
            if (!free_mask[goff]) {
#if !BATCHED
                if (collar_k_out != 0 && gj >= collar_row_lo && gj < collar_row_lo + collar_n_rows) {
                    const size_t ck_stride = (size_t)collar_n_rows * (size_t)Nx;
                    const size_t ck_idx = (size_t)(gj - collar_row_lo) * (size_t)Nx + (size_t)gi;
                    collar_k_out[((size_t)stage_idx * 2 + 0) * ck_stride + ck_idx] = (REAL)0.0;
                    collar_k_out[((size_t)stage_idx * 2 + 1) * ck_stride + ck_idx] = (REAL)0.0;
                }
#endif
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
                    P_base[goff] = (REAL)0.0;
                    W_base[goff] = (REAL)0.0;
                    if (track_I) I_inout[goff] = (REAL)0.0;
                }
                continue;
            }
#endif

            REAL rp = sh_r[oy][ox];

#if HAS_F_RAD
            if (rad_h != (REAL)0.0) {
                const REAL rw = contract_1d_x_row(
                    W_in + (size_t)gj * (size_t)Nx, inv_sqrt_wx, inv_wy, gi, Nx, nx, hx
                );
                rp += rad_h * rw;
            }
#endif

#if HAS_IFACE
            if (slot >= 0) {
                rp -= iface_sign[gj] * contract_1d_x_row_raw(
                    au2_iface + (size_t)slot * (size_t)Nx, gi, nx, hx
                );
            }
#endif

            const REAL inv_s = inv_sqrt_wx[gi] * inv_wy;
            REAL ap = -rp * inv_s;

            if (row_has_load) {
                const size_t loff = (size_t)(gj - load_row_lo) * (size_t)Nx + (size_t)gi;
                if (load_p0 != 0 && s0_val != (REAL)0.0) ap += s0_val * load_p0[loff];
                if (load_dp != 0 && s1_val != (REAL)0.0) ap += s1_val * load_dp[loff];
            }

            const REAL ws = W_in[goff];
#if !BATCHED
            if (collar_k_out != 0 && gj >= collar_row_lo && gj < collar_row_lo + collar_n_rows) {
                const size_t ck_stride = (size_t)collar_n_rows * (size_t)Nx;
                const size_t ck_idx = (size_t)(gj - collar_row_lo) * (size_t)Nx + (size_t)gi;
                collar_k_out[((size_t)stage_idx * 2 + 0) * ck_stride + ck_idx] = ws;
                collar_k_out[((size_t)stage_idx * 2 + 1) * ck_stride + ck_idx] = ap;
            }
#endif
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
                P_base[goff] += c6 * (acc_p[goff] + ws);
                W_base[goff] += c6 * (acc_w[goff] + ap);
                if (track_I) I_inout[goff] += c6 * (acc_I[goff] + P_in[goff]);
            }
        }
    }
}

#if !BATCHED
// ---------------------------------------------------------------------------
// 2-Level Horizontal-Slab LTS-RK4 Fluid Collar Helpers (1 vertex row per cut)
// ---------------------------------------------------------------------------
__global__ void fluid_collar_save_y0(
    const REAL* __restrict__ P_base,
    const REAL* __restrict__ W_base,
    REAL* __restrict__ collar_y0,
    int collar_row, int Nx
) {
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= Nx) return;
    const size_t goff = (size_t)collar_row * (size_t)Nx + (size_t)gi;
    collar_y0[gi] = P_base[goff];
    collar_y0[(size_t)Nx + (size_t)gi] = W_base[goff];
}

__global__ void fluid_collar_prepare(
    REAL* __restrict__ P_base,
    REAL* __restrict__ W_base,
    const REAL* __restrict__ collar_y0,
    REAL* __restrict__ collar_y1,
    const REAL* __restrict__ collar_k,
    REAL* __restrict__ collar_c,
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
    REAL* __restrict__ P_out,  REAL* __restrict__ W_out,
    REAL* __restrict__ acc_p,  REAL* __restrict__ acc_w,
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
        acc_p[goff] = kp;
        acc_w[goff] = kw;
        const REAL h = (REAL)0.5 * dt_f;
        P_out[goff] = P_base[goff] + h * kp;
        W_out[goff] = W_base[goff] + h * kw;
    } else if (stage_idx == 1) {
        acc_p[goff] += (REAL)2.0 * kp;
        acc_w[goff] += (REAL)2.0 * kw;
        const REAL h = (REAL)0.5 * dt_f;
        P_out[goff] = P_base[goff] + h * kp;
        W_out[goff] = W_base[goff] + h * kw;
    } else if (stage_idx == 2) {
        acc_p[goff] += (REAL)2.0 * kp;
        acc_w[goff] += (REAL)2.0 * kw;
        P_out[goff] = P_base[goff] + dt_f * kp;
        W_out[goff] = W_base[goff] + dt_f * kw;
    } else {
        const REAL c6 = dt_f / (REAL)6.0;
        P_base[goff] += c6 * (acc_p[goff] + kp);
        W_base[goff] += c6 * (acc_w[goff] + kw);
    }
}

__global__ void fluid_collar_restore(
    REAL* __restrict__ P_base,
    REAL* __restrict__ W_base,
    const REAL* __restrict__ collar_y1,
    int collar_row, int Nx
) {
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= Nx) return;
    const size_t goff = (size_t)collar_row * (size_t)Nx + (size_t)gi;
    P_base[goff] = collar_y1[gi];
    W_base[goff] = collar_y1[(size_t)Nx + (size_t)gi];
}
#endif

"""
)
