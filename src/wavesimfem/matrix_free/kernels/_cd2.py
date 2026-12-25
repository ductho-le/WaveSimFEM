"""Fused solid and acoustic fluid 2nd-order central-difference (leapfrog) CUDA kernels."""

from __future__ import annotations

from wavesimfem.matrix_free.kernels._common import FLUID_TWO_PASS_BODY, SOLID_TWO_PASS_BODY

CD2_KERNELS = (
    r"""
// ---------------------------------------------------------------------------
// Fused Solid Leapfrog / Central-Difference Step Kernel (1 eval/step, 8 arrays)
// ---------------------------------------------------------------------------
__global__ void solid_cd2_step(
    const REAL* __restrict__ U1_in,   const REAL* __restrict__ U2_in,
    const REAL* __restrict__ V1_in,   const REAL* __restrict__ V2_in,
    REAL* __restrict__ U1_out,        REAL* __restrict__ U2_out,
    REAL* __restrict__ V1_out,        REAL* __restrict__ V2_out,
    const REAL* __restrict__ P_in,            // NULL if uncoupled
    REAL* __restrict__ au2_iface,             // NULL if uncoupled, shape [n_ifaces, Nx]
    const REAL* __restrict__ load_u1,         // NULL or compact [load_row_hi - load_row_lo + 1, Nx]
    const REAL* __restrict__ load_u2,
    int load_row_lo,
    int load_row_hi,
    const REAL* __restrict__ src_table,       // [n_steps, n_terms]
    const int*  __restrict__ d_step,          // [1]
    int step_offset,
    int src_stride_terms,
    REAL dt_v,
    REAL dt_u,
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
    const REAL* __restrict__ inv_sqrt_wy_p,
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
    const REAL* __restrict__ sx_g,
    const int*  __restrict__ iface_fluid_row,
    const int*  __restrict__ iface_slot,
    const REAL* __restrict__ iface_sign,
    int has_any_damping
#if BATCHED
    , int Ny_f, int ny_s_cells, int n_ifaces, long long src_b_stride
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _ns = (size_t)Ny_s * (size_t)Nx;
    U1_in  += _b * _ns; U2_in  += _b * _ns; V1_in  += _b * _ns; V2_in  += _b * _ns;
    U1_out += _b * _ns; U2_out += _b * _ns; V1_out += _b * _ns; V2_out += _b * _ns;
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
    // Stride-1 coalesced leapfrog update: v^{n+1/2} = v^{n-1/2} + dt_v * a^n, u^{n+1} = u^n + dt_u * v^{n+1/2}
    const REAL sf_val = (load_row_lo <= load_row_hi && src_table != 0)
        ? src_table[((size_t)d_step[0] + (size_t)step_offset) * (size_t)src_stride_terms + 0]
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

            const REAL vn1 = V1_in[goff] + dt_v * a1;
            const REAL vn2 = V2_in[goff] + dt_v * a2;
            V1_out[goff] = vn1;
            V2_out[goff] = vn2;
            U1_out[goff] = U1_in[goff] + dt_u * vn1;
            U2_out[goff] = U2_in[goff] + dt_u * vn2;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Acoustic Fluid Leapfrog / Central-Difference Step Kernel (4 arrays!)
// ---------------------------------------------------------------------------
#if IS_FP32
__launch_bounds__(BLOCK_THREADS, FLUID_FP32_MIN_BLOCKS)
#endif
__global__ void fluid_cd2_step(
    const REAL* __restrict__ P_in,   const REAL* __restrict__ W_in,
    REAL* __restrict__ P_out,        REAL* __restrict__ W_out,
    REAL* __restrict__ I_inout,              // NULL if not needed; in-place trapezoidal update
    const REAL* __restrict__ au2_iface,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    int load_row_lo,
    int load_row_hi,
    const REAL* __restrict__ src_table,      // [n_steps, n_terms]
    const int*  __restrict__ d_step,         // [1]
    int step_offset,
    int src_stride_terms,
    REAL dt_v,
    REAL dt_u,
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
#endif
) {
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nf = (size_t)Ny_f * (size_t)Nx;
    P_in  += _b * _nf; W_in  += _b * _nf;
    P_out += _b * _nf; W_out += _b * _nf;
    if (I_inout != 0) I_inout += _b * _nf;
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
    const int j_row_lo = 0;
    const int j_row_hi = Ny_f;
"""
    + FLUID_TWO_PASS_BODY
    + r"""
    const REAL s0_val = (load_row_lo <= load_row_hi && src_table != 0)
        ? src_table[((size_t)d_step[0] + (size_t)step_offset) * (size_t)src_stride_terms + 0]
        : (REAL)0.0;
    const REAL s1_val = (load_row_lo <= load_row_hi && src_table != 0 && src_stride_terms > 1)
        ? src_table[((size_t)d_step[0] + (size_t)step_offset) * (size_t)src_stride_terms + 1]
        : (REAL)0.0;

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

            const size_t goff = (size_t)gj * (size_t)Nx + (size_t)gi;
#if HAS_F_DIR
            if (!free_mask[goff]) {
                P_out[goff] = (REAL)0.0;
                W_out[goff] = (REAL)0.0;
                if (I_inout != 0) I_inout[goff] = (REAL)0.0;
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

            const REAL p_old = P_in[goff];
            const REAL wn = W_in[goff] + dt_v * ap;
            const REAL pn = p_old + dt_u * wn;
            W_out[goff] = wn;
            P_out[goff] = pn;
            if (I_inout != 0) {
                I_inout[goff] += (REAL)0.5 * dt_u * (p_old + pn);
            }
        }
    }
}

// 2nd-order integer-time velocity sensor sampler for leapfrog (c_curr * V_curr + c_prev * V_prev)
__global__ void sample_velocity_blend_kernel(
    const REAL* __restrict__ F1_curr,
    const REAL* __restrict__ F2_curr,
    const REAL* __restrict__ F1_prev,
    const REAL* __restrict__ F2_prev,
    REAL c_curr,
    REAL c_prev,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy,
    const int*  __restrict__ sens_xbase,
    const int*  __restrict__ sens_ybase,
    const REAL* __restrict__ sens_wx,
    const REAL* __restrict__ sens_wy,
    REAL* __restrict__ ring,
    const int*  __restrict__ d_row,
    int row_offset,
    int Nx, int n_sensors
#if BATCHED
    , int Ny_field, int chunk_rows
#endif
) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_sensors) return;
#if BATCHED
    const size_t _b = (size_t)blockIdx.z;
    const size_t _nfield = (size_t)Ny_field * (size_t)Nx;
    F1_curr += _b * _nfield;
    F2_curr += _b * _nfield;
    if (F1_prev != 0) F1_prev += _b * _nfield;
    if (F2_prev != 0) F2_prev += _b * _nfield;
    inv_sqrt_wx += _b * (size_t)Nx;
    inv_sqrt_wy += _b * (size_t)Ny_field;
    sens_xbase += _b * (size_t)n_sensors;
    sens_ybase += _b * (size_t)n_sensors;
    sens_wx += _b * (size_t)n_sensors * P1;
    sens_wy += _b * (size_t)n_sensors * P1;
    ring += _b * (size_t)chunk_rows * ((size_t)2 * (size_t)n_sensors);
#endif
    const int xb = sens_xbase[k];
    const int yb = sens_ybase[k];
    const size_t row = (size_t)d_row[0] + (size_t)row_offset;
    const REAL* wx = sens_wx + (size_t)k * P1;
    const REAL* wy = sens_wy + (size_t)k * P1;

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
    const size_t out_off = row * ((size_t)2 * (size_t)n_sensors) + (size_t)2 * (size_t)k;
    ring[out_off + 0] = v1;
    ring[out_off + 1] = v2;
}
"""
)
