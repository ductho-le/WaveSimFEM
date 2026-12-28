"""Sum-factorized even-odd CUDA device cell contractions for solid and acoustic fluid slabs."""

from __future__ import annotations

CELL_OPS = r"""
// ---------------------------------------------------------------------------
// Sum-Factorized Full-Cell Contractions (Even-Odd Kronecker Factoring)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void cell_solid_ref_add(
    const REAL sh1[SY][SX], const REAL sh2[SY][SX],
    int ly0, int lx0,
    REAL hx, REAL hy,
    REAL D11, REAL D12, REAL D16, REAL D22, REAL D26, REAL D66,
    REAL loc_r1[P1][P1], REAL loc_r2[P1][P1]
) {
    const REAL hy_hx = hy / hx;
    const REAL hx_hy = hx / hy;
    const REAL c11 = D11 * hy_hx;
    const REAL c66_y = D66 * hx_hy;
    const REAL c66_x = D66 * hy_hx;
    const REAL c22 = D22 * hx_hy;
#if HAS_S_MONO
    const int has_mono = (D16 != (REAL)0.0 || D26 != (REAL)0.0);
    const REAL c16_x = D16 * hy_hx;
    const REAL c26_y = D26 * hx_hy;
#endif

    REAL t[P1][P1];

    // ---- Component 1 (u1 / v1) ----
    // 1) km = (M_y x K_x) * u1
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh1[ly0 + by][lx0 + bx];
        apply_K1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_M1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r1[ay][ax] += c11 * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r2[ay][ax] += c16_x * out[ay];
#endif
        }
    }

    // 2) mk = (K_y x M_x) * u1
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh1[ly0 + by][lx0 + bx];
        apply_M1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_K1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r1[ay][ax] += c66_y * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r2[ay][ax] += c26_y * out[ay];
#endif
        }
    }

    // 3) ggt = (G_y^T x G_x) * u1
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh1[ly0 + by][lx0 + bx];
        apply_G1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_G1T_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r2[ay][ax] += D12 * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r1[ay][ax] += D16 * out[ay];
#endif
        }
    }

    // 4) gtg = (G_y x G_x^T) * u1
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh1[ly0 + by][lx0 + bx];
        apply_G1T_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_G1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r2[ay][ax] += D66 * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r1[ay][ax] += D16 * out[ay];
#endif
        }
    }

    // ---- Component 2 (u2 / v2) ----
    // 1) km = (M_y x K_x) * u2
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh2[ly0 + by][lx0 + bx];
        apply_K1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_M1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r2[ay][ax] += c66_x * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r1[ay][ax] += c16_x * out[ay];
#endif
        }
    }

    // 2) mk = (K_y x M_x) * u2
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh2[ly0 + by][lx0 + bx];
        apply_M1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_K1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r2[ay][ax] += c22 * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r1[ay][ax] += c26_y * out[ay];
#endif
        }
    }

    // 3) ggt = (G_y^T x G_x) * u2
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh2[ly0 + by][lx0 + bx];
        apply_G1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_G1T_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r1[ay][ax] += D66 * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r2[ay][ax] += D26 * out[ay];
#endif
        }
    }

    // 4) gtg = (G_y x G_x^T) * u2
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh2[ly0 + by][lx0 + bx];
        apply_G1T_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_G1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            loc_r1[ay][ax] += D12 * out[ay];
#if HAS_S_MONO
            if (has_mono) loc_r2[ay][ax] += D26 * out[ay];
#endif
        }
    }
}

#if HAS_S_GX
__device__ __forceinline__ void cell_solid_xsp_add(
    const REAL sh1[SY][SX], const REAL sh2[SY][SX],
    int ly0, int lx0,
    const REAL* __restrict__ sx_m,
    const REAL* __restrict__ sx_k,
    const REAL* __restrict__ sx_g,
    size_t xsoff,
    REAL hx, REAL hy, REAL alpha_mass, REAL beta_sp,
    REAL D11, REAL D12, REAL D16, REAL D22, REAL D26, REAL D66,
    REAL loc_r1[P1][P1], REAL loc_r2[P1][P1]
) {
    const REAL hy_hx = hy / hx;
    const REAL hx_hy = hx / hy;
#if HAS_S_MONO
    const int has_mono = (D16 != (REAL)0.0 || D26 != (REAL)0.0);
#endif
    const int do_mass = (alpha_mass != (REAL)0.0);
    const int do_stiff = (beta_sp != (REAL)0.0);

    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL xm[P1], xk[P1], xg[P1], xgt[P1];
        REAL o_m[P1], o_k[P1], o_g[P1], o_gt[P1];
        // Component 1
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL sm = (REAL)0.0, sk = (REAL)0.0, sg = (REAL)0.0, sgt = (REAL)0.0;
            const int sy = ly0 + by;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                const REAL v = sh1[sy][lx0 + bx];
                sm += sx_m[xsoff + ax * P1 + bx] * v;
                if (do_stiff) {
                    sk  += sx_k[xsoff + ax * P1 + bx] * v;
                    sg  += sx_g[xsoff + ax * P1 + bx] * v;
                    sgt += sx_g[xsoff + bx * P1 + ax] * v;
                }
            }
            xm[by] = sm; xk[by] = sk; xg[by] = sg; xgt[by] = sgt;
        }
        if (do_mass) {
            apply_M1_arr(xm, o_m);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) loc_r1[ay][ax] += alpha_mass * o_m[ay];
        }
        if (do_stiff) {
            apply_M1_arr(xk, o_m);
            apply_K1_arr(xm, o_k);
            apply_G1_arr(xgt, o_g);
            apply_G1T_arr(xg, o_gt);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                const REAL km = o_m[ay] * hy_hx;
                const REAL mk = o_k[ay] * hx_hy;
                loc_r1[ay][ax] += beta_sp * (D11 * km + D66 * mk);
                loc_r2[ay][ax] += beta_sp * (D12 * o_gt[ay] + D66 * o_g[ay]);
#if HAS_S_MONO
                if (has_mono) {
                    loc_r1[ay][ax] += beta_sp * (D16 * (o_g[ay] + o_gt[ay]));
                    loc_r2[ay][ax] += beta_sp * (D16 * km + D26 * mk);
                }
#endif
            }
        }
        // Component 2
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL sm = (REAL)0.0, sk = (REAL)0.0, sg = (REAL)0.0, sgt = (REAL)0.0;
            const int sy = ly0 + by;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                const REAL v = sh2[sy][lx0 + bx];
                sm += sx_m[xsoff + ax * P1 + bx] * v;
                if (do_stiff) {
                    sk  += sx_k[xsoff + ax * P1 + bx] * v;
                    sg  += sx_g[xsoff + ax * P1 + bx] * v;
                    sgt += sx_g[xsoff + bx * P1 + ax] * v;
                }
            }
            xm[by] = sm; xk[by] = sk; xg[by] = sg; xgt[by] = sgt;
        }
        if (do_mass) {
            apply_M1_arr(xm, o_m);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) loc_r2[ay][ax] += alpha_mass * o_m[ay];
        }
        if (do_stiff) {
            apply_M1_arr(xk, o_m);
            apply_K1_arr(xm, o_k);
            apply_G1_arr(xgt, o_g);
            apply_G1T_arr(xg, o_gt);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                const REAL km = o_m[ay] * hy_hx;
                const REAL mk = o_k[ay] * hx_hy;
                loc_r1[ay][ax] += beta_sp * (D12 * o_g[ay] + D66 * o_gt[ay]);
                loc_r2[ay][ax] += beta_sp * (D66 * km + D22 * mk);
#if HAS_S_MONO
                if (has_mono) {
                    loc_r1[ay][ax] += beta_sp * (D16 * km + D26 * mk);
                    loc_r2[ay][ax] += beta_sp * (D26 * (o_g[ay] + o_gt[ay]));
                }
#endif
            }
        }
    }
}
#endif

#if HAS_S_GY
__device__ __forceinline__ void cell_solid_ysp_add(
    const REAL sh1[SY][SX], const REAL sh2[SY][SX],
    int ly0, int lx0,
    const REAL* __restrict__ sy_m,
    const REAL* __restrict__ sy_k,
    const REAL* __restrict__ sy_g,
    size_t ysoff,
    REAL hx, REAL hy, REAL alpha_mass, REAL beta_sp,
    REAL D11, REAL D12, REAL D16, REAL D22, REAL D26, REAL D66,
    REAL loc_r1[P1][P1], REAL loc_r2[P1][P1]
) {
    const REAL hy_hx = hy / hx;
    const REAL hx_hy = hx / hy;
#if HAS_S_MONO
    const int has_mono = (D16 != (REAL)0.0 || D26 != (REAL)0.0);
#endif
    const int do_mass = (alpha_mass != (REAL)0.0);
    const int do_stiff = (beta_sp != (REAL)0.0);
    REAL t[P1][P1];

    // Component 1: M_x pass (mass + D66/D26 stiffness)
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh1[ly0 + by][lx0 + bx];
        apply_M1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            if (do_mass) {
                REAL mm = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) mm += sy_m[ysoff + ay * P1 + by] * t[by][ax];
                loc_r1[ay][ax] += alpha_mass * mm;
            }
            if (do_stiff) {
                REAL mk = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) mk += sy_k[ysoff + ay * P1 + by] * t[by][ax];
                mk *= hx_hy;
                loc_r1[ay][ax] += beta_sp * D66 * mk;
#if HAS_S_MONO
                if (has_mono) loc_r2[ay][ax] += beta_sp * D26 * mk;
#endif
            }
        }
    }
    if (do_stiff) {
        // Component 1: K_x pass
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh1[ly0 + by][lx0 + bx];
            apply_K1_arr(row, t[by]);
        }
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                REAL km = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) km += sy_m[ysoff + ay * P1 + by] * t[by][ax];
                km *= hy_hx;
                loc_r1[ay][ax] += beta_sp * D11 * km;
#if HAS_S_MONO
                if (has_mono) loc_r2[ay][ax] += beta_sp * D16 * km;
#endif
            }
        }
        // Component 1: G_x pass (sy_g^T x G_x)
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh1[ly0 + by][lx0 + bx];
            apply_G1_arr(row, t[by]);
        }
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                REAL ggt = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) ggt += sy_g[ysoff + by * P1 + ay] * t[by][ax];
                loc_r2[ay][ax] += beta_sp * D12 * ggt;
#if HAS_S_MONO
                if (has_mono) loc_r1[ay][ax] += beta_sp * D16 * ggt;
#endif
            }
        }
        // Component 1: G_x^T pass (sy_g x G_x^T)
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh1[ly0 + by][lx0 + bx];
            apply_G1T_arr(row, t[by]);
        }
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                REAL gtg = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) gtg += sy_g[ysoff + ay * P1 + by] * t[by][ax];
                loc_r2[ay][ax] += beta_sp * D66 * gtg;
#if HAS_S_MONO
                if (has_mono) loc_r1[ay][ax] += beta_sp * D16 * gtg;
#endif
            }
        }
    }

    // Component 2: M_x pass (mass + D22/D26 stiffness)
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh2[ly0 + by][lx0 + bx];
        apply_M1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            if (do_mass) {
                REAL mm = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) mm += sy_m[ysoff + ay * P1 + by] * t[by][ax];
                loc_r2[ay][ax] += alpha_mass * mm;
            }
            if (do_stiff) {
                REAL mk = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) mk += sy_k[ysoff + ay * P1 + by] * t[by][ax];
                mk *= hx_hy;
                loc_r2[ay][ax] += beta_sp * D22 * mk;
#if HAS_S_MONO
                if (has_mono) loc_r1[ay][ax] += beta_sp * D26 * mk;
#endif
            }
        }
    }
    if (do_stiff) {
        // Component 2: K_x pass
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh2[ly0 + by][lx0 + bx];
            apply_K1_arr(row, t[by]);
        }
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                REAL km = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) km += sy_m[ysoff + ay * P1 + by] * t[by][ax];
                km *= hy_hx;
                loc_r2[ay][ax] += beta_sp * D66 * km;
#if HAS_S_MONO
                if (has_mono) loc_r1[ay][ax] += beta_sp * D16 * km;
#endif
            }
        }
        // Component 2: G_x pass (sy_g^T x G_x)
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh2[ly0 + by][lx0 + bx];
            apply_G1_arr(row, t[by]);
        }
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                REAL ggt = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) ggt += sy_g[ysoff + by * P1 + ay] * t[by][ax];
                loc_r1[ay][ax] += beta_sp * D66 * ggt;
#if HAS_S_MONO
                if (has_mono) loc_r2[ay][ax] += beta_sp * D26 * ggt;
#endif
            }
        }
        // Component 2: G_x^T pass (sy_g x G_x^T)
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh2[ly0 + by][lx0 + bx];
            apply_G1T_arr(row, t[by]);
        }
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                REAL gtg = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) gtg += sy_g[ysoff + ay * P1 + by] * t[by][ax];
                loc_r1[ay][ax] += beta_sp * D12 * gtg;
#if HAS_S_MONO
                if (has_mono) loc_r2[ay][ax] += beta_sp * D26 * gtg;
#endif
            }
        }
    }
}
#endif

__device__ __forceinline__ void cell_fluid_ref_set(
    const REAL sh[SY][SX], int ly0, int lx0,
    REAL hy_hx_ir, REAL hx_hy_ir,
    REAL loc_r[P1][P1]
) {
    REAL t[P1][P1];
    // 1) (M_y x K_x) * p
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh[ly0 + by][lx0 + bx];
        apply_K1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_M1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) loc_r[ay][ax] = hy_hx_ir * out[ay];
    }
    // 2) (K_y x M_x) * p
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh[ly0 + by][lx0 + bx];
        apply_M1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL col[P1], out[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) col[by] = t[by][ax];
        apply_K1_arr(col, out);
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) loc_r[ay][ax] += hx_hy_ir * out[ay];
    }
}

__device__ __forceinline__ void cell_fluid_xsp_add(
    const REAL sh[SY][SX], int ly0, int lx0,
    const REAL* __restrict__ sx_m, const REAL* __restrict__ sx_k, size_t xsoff,
    REAL alpha_mass, REAL beta_hy_hx_ir, REAL beta_hx_hy_ir,
    REAL loc_r[P1][P1]
) {
    const int do_mass = (alpha_mass != (REAL)0.0);
    const int do_stiff = (beta_hy_hx_ir != (REAL)0.0 || beta_hx_hy_ir != (REAL)0.0);
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        REAL xm[P1], xk[P1], o_m[P1], o_k[P1];
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL sm = (REAL)0.0, sk = (REAL)0.0;
            const int sy = ly0 + by;
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) {
                const REAL pv = sh[sy][lx0 + bx];
                sm += sx_m[xsoff + ax * P1 + bx] * pv;
                if (do_stiff) sk += sx_k[xsoff + ax * P1 + bx] * pv;
            }
            xm[by] = sm;
            xk[by] = sk;
        }
        if (do_mass) {
            apply_M1_arr(xm, o_m);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) loc_r[ay][ax] += alpha_mass * o_m[ay];
        }
        if (do_stiff) {
            apply_M1_arr(xk, o_m);
            apply_K1_arr(xm, o_k);
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                loc_r[ay][ax] += beta_hy_hx_ir * o_m[ay] + beta_hx_hy_ir * o_k[ay];
            }
        }
    }
}

__device__ __forceinline__ void cell_fluid_ysp_add(
    const REAL sh[SY][SX], int ly0, int lx0,
    const REAL* __restrict__ sy_m, const REAL* __restrict__ sy_k, size_t ysoff,
    REAL alpha_mass, REAL beta_hy_hx_ir, REAL beta_hx_hy_ir,
    REAL loc_r[P1][P1]
) {
    const int do_mass = (alpha_mass != (REAL)0.0);
    const int do_stiff = (beta_hy_hx_ir != (REAL)0.0 || beta_hx_hy_ir != (REAL)0.0);
    REAL t[P1][P1];
    // 1) x-mass contraction M_x * p (used for both alpha_mass * M_y^sp and beta * K_y^sp)
    #pragma unroll
    for (int by = 0; by < P1; ++by) {
        REAL row[P1];
        #pragma unroll
        for (int bx = 0; bx < P1; ++bx) row[bx] = sh[ly0 + by][lx0 + bx];
        apply_M1_arr(row, t[by]);
    }
    #pragma unroll
    for (int ax = 0; ax < P1; ++ax) {
        #pragma unroll
        for (int ay = 0; ay < P1; ++ay) {
            if (do_mass) {
                REAL mm = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) mm += sy_m[ysoff + ay * P1 + by] * t[by][ax];
                loc_r[ay][ax] += alpha_mass * mm;
            }
            if (do_stiff) {
                REAL mk = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) mk += sy_k[ysoff + ay * P1 + by] * t[by][ax];
                loc_r[ay][ax] += beta_hx_hy_ir * mk;
            }
        }
    }
    // 2) x-stiffness contraction K_x * p (reuses t[P1][P1]!)
    if (do_stiff) {
        #pragma unroll
        for (int by = 0; by < P1; ++by) {
            REAL row[P1];
            #pragma unroll
            for (int bx = 0; bx < P1; ++bx) row[bx] = sh[ly0 + by][lx0 + bx];
            apply_K1_arr(row, t[by]);
        }
        #pragma unroll
        for (int ax = 0; ax < P1; ++ax) {
            #pragma unroll
            for (int ay = 0; ay < P1; ++ay) {
                REAL km = (REAL)0.0;
                #pragma unroll
                for (int by = 0; by < P1; ++by) km += sy_m[ysoff + ay * P1 + by] * t[by][ax];
                loc_r[ay][ax] += beta_hy_hx_ir * km;
            }
        }
    }
}

"""
