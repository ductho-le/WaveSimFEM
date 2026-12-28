"""2D GLL SEM CUDA kernel sources: solid/fluid operators, RK4, and CD2 updates."""

from __future__ import annotations

_SEM_GLL_OPS_SRC = r"""
// ---------------------------------------------------------------------------
// 4-Color Node-per-Thread Collocated GLL Spatial Operators (Zero Atomics)
// ---------------------------------------------------------------------------
// mode == 0: stiffness K_s u
// mode == 1: non-diagonal damping D_s v (viscoelastic + beta-sponge)
// mode == 2: fused K_s u + D_s v
__global__ void sem_gll_solid_op(
    const REAL* __restrict__ U1_in,
    const REAL* __restrict__ U2_in,
    const REAL* __restrict__ V1_in,
    const REAL* __restrict__ V2_in,
    REAL* __restrict__ R1_acc,
    REAL* __restrict__ R2_acc,
    int mode,
    int cx,
    int n_x_c,
    int n_y_c,
    const int* __restrict__ ey_list,
    int Nx,
    REAL hx,
    REAL beta_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ s_gy_node,
    const int* __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_D,
    const REAL* __restrict__ cell_Dv,
    const signed char* __restrict__ cell_has_visco
) {
    __shared__ REAL sh_a[KC][P1][P1];
    __shared__ REAL sh_b[KC][P1][P1];
    __shared__ REAL sh_c[KC][P1][P1];

    const int c = threadIdx.x / (P1 * P1);
    const int nloc = threadIdx.x - c * (P1 * P1);
    const int iy = nloc / P1;
    const int ix = nloc - iy * P1;

    const size_t n_cells_c = (size_t)n_x_c * (size_t)n_y_c;
    const size_t cell_id = (size_t)blockIdx.x * (size_t)KC + (size_t)c;
    const int active = (cell_id < n_cells_c);

    int ey = 0, gi = 0, gj = 0;
    size_t doff = 0;
    size_t off = 0;
    REAL hy = (REAL)1.0, inv_hx = (REAL)1.0, inv_hy = (REAL)1.0, inv_s = (REAL)0.0;
    if (active) {
        const size_t iy_idx = cell_id / (size_t)n_x_c;
        const size_t ix_idx = cell_id - iy_idx * (size_t)n_x_c;
        ey = ey_list[iy_idx];
        const int ex = (int)ix_idx * 2 + cx;
        gi = ex * DEG + ix;
        gj = cell_node_base[ey] + iy;
        off = (size_t)gj * (size_t)Nx + (size_t)gi;
        hy = cell_hy[ey];
        inv_hx = (REAL)1.0 / hx;
        inv_hy = (REAL)1.0 / hy;
        inv_s = inv_sqrt_wx[gi] * inv_sqrt_wy_s[gj];
        doff = (size_t)ey * 6ULL;
    }

    const REAL w_q = GLL_W[ix] * GLL_W[iy];
    REAL w_sxx = (REAL)0.0, w_syy = (REAL)0.0, w_sxy = (REAL)0.0;

    if (mode == 0 || mode == 2) {
        if (active) {
            sh_a[c][iy][ix] = U1_in[off] * inv_s;
            sh_b[c][iy][ix] = U2_in[off] * inv_s;
        }
        __syncthreads();
        if (active) {
            REAL du1_x = (REAL)0.0, du1_y = (REAL)0.0;
            REAL du2_x = (REAL)0.0, du2_y = (REAL)0.0;
            #pragma unroll
            for (int k = 0; k < P1; ++k) {
                const REAL dx = GLL_D[ix][k];
                du1_x += dx * sh_a[c][iy][k];
                du2_x += dx * sh_b[c][iy][k];
                const REAL dy = GLL_D[iy][k];
                du1_y += dy * sh_a[c][k][ix];
                du2_y += dy * sh_b[c][k][ix];
            }
            const REAL exx = du1_x * inv_hx;
            const REAL eyy = du2_y * inv_hy;
            const REAL gxy = du1_y * inv_hy + du2_x * inv_hx;
            const REAL D11 = cell_D[doff + 0];
            const REAL D12 = cell_D[doff + 1];
            const REAL D22 = cell_D[doff + 3];
            const REAL D66 = cell_D[doff + 5];
            REAL sxx = D11 * exx + D12 * eyy;
            REAL syy = D12 * exx + D22 * eyy;
            REAL sxy = D66 * gxy;
#if HAS_S_MONO
            const REAL D16 = cell_D[doff + 2];
            const REAL D26 = cell_D[doff + 4];
            sxx += D16 * gxy;
            syy += D26 * gxy;
            sxy += D16 * exx + D26 * eyy;
#endif
            w_sxx = w_q * sxx;
            w_syy = w_q * syy;
            w_sxy = w_q * sxy;
        }
    }

    if (mode == 1 || mode == 2) {
        if (mode == 2) __syncthreads();
        if (active) {
            sh_a[c][iy][ix] = V1_in[off] * inv_s;
            sh_b[c][iy][ix] = V2_in[off] * inv_s;
        }
        __syncthreads();
        if (active) {
#if HAS_S_VISCO
            const int h_visco = (int)cell_has_visco[ey];
#else
            const int h_visco = 0;
#endif
#if HAS_S_BETA_SP
            const REAL g_sp = gx_node[gi] + s_gy_node[gj];
            const int h_bsp = (beta_sp != (REAL)0.0 && g_sp != (REAL)0.0);
#else
            const REAL g_sp = (REAL)0.0;
            const int h_bsp = 0;
#endif
            if (h_visco || h_bsp) {
                REAL dv1_x = (REAL)0.0, dv1_y = (REAL)0.0;
                REAL dv2_x = (REAL)0.0, dv2_y = (REAL)0.0;
                #pragma unroll
                for (int k = 0; k < P1; ++k) {
                    const REAL dx = GLL_D[ix][k];
                    dv1_x += dx * sh_a[c][iy][k];
                    dv2_x += dx * sh_b[c][iy][k];
                    const REAL dy = GLL_D[iy][k];
                    dv1_y += dy * sh_a[c][k][ix];
                    dv2_y += dy * sh_b[c][k][ix];
                }
                const REAL exx = dv1_x * inv_hx;
                const REAL eyy = dv2_y * inv_hy;
                const REAL gxy = dv1_y * inv_hy + dv2_x * inv_hx;
#if HAS_S_VISCO
                if (h_visco) {
                    const REAL V11 = cell_Dv[doff + 0];
                    const REAL V12 = cell_Dv[doff + 1];
                    const REAL V22 = cell_Dv[doff + 3];
                    const REAL V66 = cell_Dv[doff + 5];
                    REAL sxx = V11 * exx + V12 * eyy;
                    REAL syy = V12 * exx + V22 * eyy;
                    REAL sxy = V66 * gxy;
#if HAS_S_MONO
                    const REAL V16 = cell_Dv[doff + 2];
                    const REAL V26 = cell_Dv[doff + 4];
                    sxx += V16 * gxy;
                    syy += V26 * gxy;
                    sxy += V16 * exx + V26 * eyy;
#endif
                    w_sxx += w_q * sxx;
                    w_syy += w_q * syy;
                    w_sxy += w_q * sxy;
                }
#endif
#if HAS_S_BETA_SP
                if (h_bsp) {
                    const REAL wb = w_q * beta_sp * g_sp;
                    const REAL D11 = cell_D[doff + 0];
                    const REAL D12 = cell_D[doff + 1];
                    const REAL D22 = cell_D[doff + 3];
                    const REAL D66 = cell_D[doff + 5];
                    REAL sxx = D11 * exx + D12 * eyy;
                    REAL syy = D12 * exx + D22 * eyy;
                    REAL sxy = D66 * gxy;
#if HAS_S_MONO
                    const REAL D16 = cell_D[doff + 2];
                    const REAL D26 = cell_D[doff + 4];
                    sxx += D16 * gxy;
                    syy += D26 * gxy;
                    sxy += D16 * exx + D26 * eyy;
#endif
                    w_sxx += wb * sxx;
                    w_syy += wb * syy;
                    w_sxy += wb * sxy;
                }
#endif
            }
        }
    }

    __syncthreads();
    if (active) {
        sh_a[c][iy][ix] = w_sxx;
        sh_b[c][iy][ix] = w_syy;
        sh_c[c][iy][ix] = w_sxy;
    }
    __syncthreads();
    if (active) {
        REAL r1_x = (REAL)0.0, r1_y = (REAL)0.0;
        REAL r2_x = (REAL)0.0, r2_y = (REAL)0.0;
        #pragma unroll
        for (int k = 0; k < P1; ++k) {
            const REAL dtx = GLL_D[k][ix];
            r1_x += dtx * sh_a[c][iy][k];
            r2_x += dtx * sh_c[c][iy][k];
            const REAL dty = GLL_D[k][iy];
            r1_y += dty * sh_c[c][k][ix];
            r2_y += dty * sh_b[c][k][ix];
        }
        R1_acc[off] += hy * r1_x + hx * r1_y;
        R2_acc[off] += hy * r2_x + hx * r2_y;
    }
}

// mode == 0: stiffness K_p p
// mode == 1: non-diagonal damping D_p w (beta-sponge)
// mode == 2: fused K_p p + D_p w
__global__ void sem_gll_fluid_op(
    const REAL* __restrict__ P_in,
    const REAL* __restrict__ W_in,
    REAL* __restrict__ R_acc,
    int mode,
    int cx,
    int n_x_c,
    int n_y_c,
    const int* __restrict__ ey_list,
    int r_lo,
    int r_hi,
    int Nx,
    REAL hx,
    REAL beta_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ f_gy_node,
    const int* __restrict__ cell_node_base,
    const REAL* __restrict__ cell_hy,
    const REAL* __restrict__ cell_inv_rho
) {
    __shared__ REAL sh_a[KC][P1][P1];
    __shared__ REAL sh_b[KC][P1][P1];

    const int c = threadIdx.x / (P1 * P1);
    const int nloc = threadIdx.x - c * (P1 * P1);
    const int iy = nloc / P1;
    const int ix = nloc - iy * P1;

    const size_t n_cells_c = (size_t)n_x_c * (size_t)n_y_c;
    const size_t cell_id = (size_t)blockIdx.x * (size_t)KC + (size_t)c;
    const int active = (cell_id < n_cells_c);

    int ey = 0, gi = 0, gj = 0;
    size_t off = 0;
    REAL hy_hx_ir = (REAL)0.0, hx_hy_ir = (REAL)0.0, inv_s = (REAL)0.0;
    int is_free = 1;
    if (active) {
        const size_t iy_idx = cell_id / (size_t)n_x_c;
        const size_t ix_idx = cell_id - iy_idx * (size_t)n_x_c;
        ey = ey_list[iy_idx];
        const int ex = (int)ix_idx * 2 + cx;
        gi = ex * DEG + ix;
        gj = cell_node_base[ey] + iy;
        off = (size_t)gj * (size_t)Nx + (size_t)gi;
        const REAL hy = cell_hy[ey];
        const REAL inv_rho = cell_inv_rho[ey];
        hy_hx_ir = (hy / hx) * inv_rho;
        hx_hy_ir = (hx / hy) * inv_rho;
        inv_s = inv_sqrt_wx[gi] * inv_sqrt_wy_p[gj];
#if HAS_F_DIR
        is_free = (int)free_mask[off];
#endif
    }

    const REAL w_q = GLL_W[ix] * GLL_W[iy];
    REAL fx = (REAL)0.0, fy = (REAL)0.0;

    if (mode == 0 || mode == 2) {
        if (active) {
            sh_a[c][iy][ix] = is_free ? (P_in[off] * inv_s) : (REAL)0.0;
        }
        __syncthreads();
        if (active) {
            REAL dp_x = (REAL)0.0, dp_y = (REAL)0.0;
            #pragma unroll
            for (int k = 0; k < P1; ++k) {
                dp_x += GLL_D[ix][k] * sh_a[c][iy][k];
                dp_y += GLL_D[iy][k] * sh_a[c][k][ix];
            }
            fx = (w_q * hy_hx_ir) * dp_x;
            fy = (w_q * hx_hy_ir) * dp_y;
        }
    }

#if HAS_F_BETA_SP
    if ((mode == 1 || mode == 2) && beta_sp != (REAL)0.0) {
        if (mode == 2) __syncthreads();
        if (active) {
            sh_a[c][iy][ix] = is_free ? (W_in[off] * inv_s) : (REAL)0.0;
        }
        __syncthreads();
        if (active) {
            const REAL g_sp = gx_node[gi] + f_gy_node[gj];
            if (g_sp != (REAL)0.0) {
                REAL dw_x = (REAL)0.0, dw_y = (REAL)0.0;
                #pragma unroll
                for (int k = 0; k < P1; ++k) {
                    dw_x += GLL_D[ix][k] * sh_a[c][iy][k];
                    dw_y += GLL_D[iy][k] * sh_a[c][k][ix];
                }
                const REAL wb = w_q * beta_sp * g_sp;
                fx += (wb * hy_hx_ir) * dw_x;
                fy += (wb * hx_hy_ir) * dw_y;
            }
        }
    }
#endif

    __syncthreads();
    if (active) {
        sh_a[c][iy][ix] = fx;
        sh_b[c][iy][ix] = fy;
    }
    __syncthreads();
    if (active && gj >= r_lo && gj < r_hi) {
        REAL r = (REAL)0.0;
        #pragma unroll
        for (int k = 0; k < P1; ++k) {
            r += GLL_D[k][ix] * sh_a[c][iy][k] + GLL_D[k][iy] * sh_b[c][k][ix];
        }
        R_acc[off] += r;
    }
}

// ---------------------------------------------------------------------------
// Collocated GLL Nodal Updates: RK4, CD2, Wave-RK4, RKL2, and Scaled Matvec
// Every nodal finish kernel consumes and clears R_acc[off] = 0 for the next stage.
// ---------------------------------------------------------------------------
__global__ void sem_gll_rk4_solid_update(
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
    REAL* __restrict__ au2_iface,
    const REAL* __restrict__ load_u1,
    const REAL* __restrict__ load_u2,
    int load_row_lo, int load_row_hi,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int src_stride_terms,
    int stage_idx, REAL dt,
    int Nx, int Ny_s,
    REAL alpha_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ s_gy_node,
    const int* __restrict__ s_iface_frow,
    const int* __restrict__ s_iface_slot,
    const REAL* __restrict__ s_iface_scale,
    int apply_alpha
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

    const REAL v1s = V1_in[idx];
    const REAL v2s = V2_in[idx];
    if (apply_alpha && alpha_sp != (REAL)0.0) {
        const REAL d_a = alpha_sp * (gx_node[gi] + s_gy_node[gj]);
        if (d_a != (REAL)0.0) {
            a1 -= d_a * v1s;
            a2 -= d_a * v2s;
        }
    }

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

#if HAS_IFACE
    if (au2_iface != 0) {
        const int slot = s_iface_slot[gj];
        if (slot >= 0) {
            au2_iface[(size_t)slot * (size_t)Nx + (size_t)gi] = a2;
        }
    }
#endif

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

__global__ void sem_gll_rk4_fluid_update(
    REAL* __restrict__ P_base, REAL* __restrict__ W_base,
    REAL* __restrict__ I_inout,
    const REAL* __restrict__ P_in, const REAL* __restrict__ W_in,
    REAL* __restrict__ P_out, REAL* __restrict__ W_out,
    REAL* __restrict__ acc_p, REAL* __restrict__ acc_w,
    REAL* __restrict__ acc_I,
    REAL* __restrict__ R_acc,
    const REAL* __restrict__ au2_iface,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    int load_row_lo, int load_row_hi,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int src_stride_terms,
    int stage_idx, REAL dt,
    int Nx, int r_lo, int r_hi,
    REAL alpha_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_p,
    const signed char* __restrict__ free_mask,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ f_gy_node,
    const REAL* __restrict__ rad_horiz_diag,
    const REAL* __restrict__ rad_left_diag,
    const REAL* __restrict__ rad_right_diag,
    const int* __restrict__ f_iface_slot,
    const REAL* __restrict__ f_iface_scale,
    int apply_diag_damp,
    REAL* __restrict__ collar_k_out,
    int collar_row_lo,
    int collar_n_rows,
    const REAL* __restrict__ poly_c0,
    int poly_row0,
    const REAL* __restrict__ poly_c1,
    int poly_row1,
    REAL poly_s_frac
) {
    const size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t n = (size_t)(r_hi - r_lo) * (size_t)Nx;
    if (tid >= n) return;
    const int gj = r_lo + (int)(tid / (size_t)Nx);
    const int gi = (int)(tid % (size_t)Nx);
    const size_t idx = (size_t)gj * (size_t)Nx + (size_t)gi;

    const REAL r_val = R_acc[idx];
    R_acc[idx] = (REAL)0.0;

    // Fused collar polynomial row (Slab LTS fine stage)
    const REAL* pc = (gj == poly_row0) ? poly_c0 : ((gj == poly_row1) ? poly_c1 : (const REAL*)0);
    if (pc != 0) {
        const size_t nx_sz = (size_t)Nx;
        const REAL kp = pc[0 * nx_sz + (size_t)gi]
            + poly_s_frac * (pc[2 * nx_sz + (size_t)gi] + poly_s_frac * pc[4 * nx_sz + (size_t)gi]);
        const REAL kw = pc[1 * nx_sz + (size_t)gi]
            + poly_s_frac * (pc[3 * nx_sz + (size_t)gi] + poly_s_frac * pc[5 * nx_sz + (size_t)gi]);
        if (stage_idx == 0) {
            acc_p[idx] = kp; acc_w[idx] = kw;
            const REAL h = (REAL)0.5 * dt;
            P_out[idx] = P_base[idx] + h * kp;
            W_out[idx] = W_base[idx] + h * kw;
        } else if (stage_idx == 1) {
            acc_p[idx] += (REAL)2.0 * kp; acc_w[idx] += (REAL)2.0 * kw;
            const REAL h = (REAL)0.5 * dt;
            P_out[idx] = P_base[idx] + h * kp;
            W_out[idx] = W_base[idx] + h * kw;
        } else if (stage_idx == 2) {
            acc_p[idx] += (REAL)2.0 * kp; acc_w[idx] += (REAL)2.0 * kw;
            P_out[idx] = P_base[idx] + dt * kp;
            W_out[idx] = W_base[idx] + dt * kw;
        } else {
            const REAL c6 = dt / (REAL)6.0;
            P_base[idx] += c6 * (acc_p[idx] + kp);
            W_base[idx] += c6 * (acc_w[idx] + kw);
        }
        return;
    }

#if HAS_F_DIR
    if (!free_mask[idx]) {
        if (collar_k_out != 0 && gj >= collar_row_lo && gj < collar_row_lo + collar_n_rows) {
            const size_t ck_stride = (size_t)collar_n_rows * (size_t)Nx;
            const size_t ck_idx = (size_t)(gj - collar_row_lo) * (size_t)Nx + (size_t)gi;
            collar_k_out[((size_t)stage_idx * 2ULL + 0ULL) * ck_stride + ck_idx] = (REAL)0.0;
            collar_k_out[((size_t)stage_idx * 2ULL + 1ULL) * ck_stride + ck_idx] = (REAL)0.0;
        }
        if (stage_idx < 3) {
            P_out[idx] = (REAL)0.0;
            W_out[idx] = (REAL)0.0;
        }
        return;
    }
#endif

    const REAL inv_p = inv_sqrt_wx[gi] * inv_sqrt_wy_p[gj];
    REAL ap = -r_val * inv_p;
    const REAL ws = W_in[idx];

    if (apply_diag_damp) {
        REAL d_diag = (alpha_sp != (REAL)0.0) ? (alpha_sp * (gx_node[gi] + f_gy_node[gj])) : (REAL)0.0;
#if HAS_F_RAD
        d_diag += rad_horiz_diag[gj];
        if (gi == 0) d_diag += rad_left_diag[gj];
        if (gi == Nx - 1) d_diag += rad_right_diag[gj];
#endif
        if (d_diag != (REAL)0.0) ap -= d_diag * ws;
    }

#if HAS_IFACE
    if (au2_iface != 0) {
        const int slot = f_iface_slot[gj];
        if (slot >= 0) {
            ap += f_iface_scale[gj] * au2_iface[(size_t)slot * (size_t)Nx + (size_t)gi];
        }
    }
#endif

    if (load_row_lo <= load_row_hi && gj >= load_row_lo && gj <= load_row_hi && src_table != 0) {
        const size_t s_base = (
            ((size_t)d_step[0] + (size_t)step_offset) * 4ULL + (size_t)stage_idx
        ) * (size_t)src_stride_terms;
        const REAL s0 = src_table[s_base + 0];
        const size_t loff = (size_t)(gj - load_row_lo) * (size_t)Nx + (size_t)gi;
        if (load_p0 != 0 && s0 != (REAL)0.0) ap += s0 * load_p0[loff];
        if (src_stride_terms > 1 && load_dp != 0) {
            const REAL s1 = src_table[s_base + 1];
            if (s1 != (REAL)0.0) ap += s1 * load_dp[loff];
        }
    }

    if (collar_k_out != 0 && gj >= collar_row_lo && gj < collar_row_lo + collar_n_rows) {
        const size_t ck_stride = (size_t)collar_n_rows * (size_t)Nx;
        const size_t ck_idx = (size_t)(gj - collar_row_lo) * (size_t)Nx + (size_t)gi;
        collar_k_out[((size_t)stage_idx * 2 + 0) * ck_stride + ck_idx] = ws;
        collar_k_out[((size_t)stage_idx * 2 + 1) * ck_stride + ck_idx] = ap;
    }

    const int track_I = (I_inout != 0 && acc_I != 0);
    if (stage_idx == 0) {
        const REAL ps = P_in[idx];
        acc_p[idx] = ws;
        acc_w[idx] = ap;
        if (track_I) acc_I[idx] = ps;
        const REAL h = (REAL)0.5 * dt;
        P_out[idx] = ps + h * ws;
        W_out[idx] = ws + h * ap;
    } else if (stage_idx == 1) {
        acc_p[idx] += (REAL)2.0 * ws;
        acc_w[idx] += (REAL)2.0 * ap;
        if (track_I) acc_I[idx] += (REAL)2.0 * P_in[idx];
        const REAL h = (REAL)0.5 * dt;
        P_out[idx] = P_base[idx] + h * ws;
        W_out[idx] = W_base[idx] + h * ap;
    } else if (stage_idx == 2) {
        acc_p[idx] += (REAL)2.0 * ws;
        acc_w[idx] += (REAL)2.0 * ap;
        if (track_I) acc_I[idx] += (REAL)2.0 * P_in[idx];
        P_out[idx] = P_base[idx] + dt * ws;
        W_out[idx] = W_base[idx] + dt * ap;
    } else {
        const REAL c6 = dt / (REAL)6.0;
        P_base[idx] += c6 * (acc_p[idx] + ws);
        W_base[idx] += c6 * (acc_w[idx] + ap);
        if (track_I) I_inout[idx] += c6 * (acc_I[idx] + P_in[idx]);
    }
}

// ---------------------------------------------------------------------------
// Collocated GLL Central-Difference (Leapfrog) Nodal Updates
// ---------------------------------------------------------------------------
__global__ void sem_gll_cd2_solid_update(
    const REAL* __restrict__ U1_in, const REAL* __restrict__ U2_in,
    const REAL* __restrict__ V1_in, const REAL* __restrict__ V2_in,
    REAL* __restrict__ U1_out, REAL* __restrict__ U2_out,
    REAL* __restrict__ V1_out, REAL* __restrict__ V2_out,
    REAL* __restrict__ R1_acc, REAL* __restrict__ R2_acc,
    const REAL* __restrict__ P_in,
    REAL* __restrict__ au2_iface,
    const REAL* __restrict__ load_u1,
    const REAL* __restrict__ load_u2,
    int load_row_lo, int load_row_hi,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int src_stride_terms,
    REAL dt_v, REAL dt_u,
    int Nx, int Ny_s,
    REAL alpha_sp,
    const REAL* __restrict__ inv_sqrt_wx,
    const REAL* __restrict__ inv_sqrt_wy_s,
    const REAL* __restrict__ gx_node,
    const REAL* __restrict__ s_gy_node,
    const int* __restrict__ s_iface_frow,
    const int* __restrict__ s_iface_slot,
    const REAL* __restrict__ s_iface_scale,
    int apply_alpha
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

    const REAL v1s = V1_in[idx];
    const REAL v2s = V2_in[idx];
    if (apply_alpha && alpha_sp != (REAL)0.0) {
        const REAL d_a = alpha_sp * (gx_node[gi] + s_gy_node[gj]);
        if (d_a != (REAL)0.0) {
            a1 -= d_a * v1s;
            a2 -= d_a * v2s;
        }
    }
#if HAS_IFACE
    if (P_in != 0) {
        const int frow = s_iface_frow[gj];
        if (frow >= 0) {
            a2 -= s_iface_scale[gj] * P_in[(size_t)frow * (size_t)Nx + (size_t)gi];
        }
    }
#endif
    if (load_row_lo <= load_row_hi && gj >= load_row_lo && gj <= load_row_hi && src_table != 0) {
        const REAL sf = src_table[((size_t)d_step[0] + (size_t)step_offset) * (size_t)src_stride_terms + 0];
        if (sf != (REAL)0.0) {
            const size_t loff = (size_t)(gj - load_row_lo) * (size_t)Nx + (size_t)gi;
            if (load_u1 != 0) a1 += sf * load_u1[loff];
            if (load_u2 != 0) a2 += sf * load_u2[loff];
        }
    }
#if HAS_IFACE
    if (au2_iface != 0) {
        const int slot = s_iface_slot[gj];
        if (slot >= 0) {
            au2_iface[(size_t)slot * (size_t)Nx + (size_t)gi] = a2;
        }
    }
#endif
    const REAL v1n = v1s + dt_v * a1;
    const REAL v2n = v2s + dt_v * a2;
    V1_out[idx] = v1n;
    V2_out[idx] = v2n;
    U1_out[idx] = U1_in[idx] + dt_u * v1n;
    U2_out[idx] = U2_in[idx] + dt_u * v2n;
}

__global__ void sem_gll_cd2_fluid_update(
    const REAL* __restrict__ P_in, const REAL* __restrict__ W_in,
    REAL* __restrict__ P_out, REAL* __restrict__ W_out,
    REAL* __restrict__ I_inout,
    REAL* __restrict__ R_acc,
    const REAL* __restrict__ au2_iface,
    const REAL* __restrict__ load_p0,
    const REAL* __restrict__ load_dp,
    int load_row_lo, int load_row_hi,
    const REAL* __restrict__ src_table,
    const int* __restrict__ d_step,
    int step_offset, int src_stride_terms,
    REAL dt_v, REAL dt_u,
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
    const int* __restrict__ f_iface_slot,
    const REAL* __restrict__ f_iface_scale,
    int apply_diag_damp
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
        P_out[idx] = (REAL)0.0;
        W_out[idx] = (REAL)0.0;
        return;
    }
#endif
    const REAL inv_p = inv_sqrt_wx[gi] * inv_sqrt_wy_p[gj];
    REAL ap = -r_val * inv_p;
    const REAL ws = W_in[idx];
    if (apply_diag_damp) {
        REAL d_diag = (alpha_sp != (REAL)0.0) ? (alpha_sp * (gx_node[gi] + f_gy_node[gj])) : (REAL)0.0;
#if HAS_F_RAD
        d_diag += rad_horiz_diag[gj];
        if (gi == 0) d_diag += rad_left_diag[gj];
        if (gi == Nx - 1) d_diag += rad_right_diag[gj];
#endif
        if (d_diag != (REAL)0.0) ap -= d_diag * ws;
    }
#if HAS_IFACE
    if (au2_iface != 0) {
        const int slot = f_iface_slot[gj];
        if (slot >= 0) {
            ap += f_iface_scale[gj] * au2_iface[(size_t)slot * (size_t)Nx + (size_t)gi];
        }
    }
#endif
    if (load_row_lo <= load_row_hi && gj >= load_row_lo && gj <= load_row_hi && src_table != 0) {
        const size_t s_base = ((size_t)d_step[0] + (size_t)step_offset) * (size_t)src_stride_terms;
        const REAL s0 = src_table[s_base + 0];
        const size_t loff = (size_t)(gj - load_row_lo) * (size_t)Nx + (size_t)gi;
        if (load_p0 != 0 && s0 != (REAL)0.0) ap += s0 * load_p0[loff];
        if (src_stride_terms > 1 && load_dp != 0) {
            const REAL s1 = src_table[s_base + 1];
            if (s1 != (REAL)0.0) ap += s1 * load_dp[loff];
        }
    }
    const REAL p_old = P_in[idx];
    const REAL wn = ws + dt_v * ap;
    const REAL pn = p_old + dt_u * wn;
    W_out[idx] = wn;
    P_out[idx] = pn;
    if (I_inout != 0) {
        I_inout[idx] += (REAL)0.5 * dt_u * (p_old + pn);
    }
}
"""
