"""2-level horizontal-slab LTS-RK4 CUDA runner for 2D matrix-free execution."""

from __future__ import annotations

import time as pytime
from collections.abc import Callable
from typing import Any

import numpy as np

from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu.graphs import (
    capture_cuda_graph,
    check_arrays_finite_gpu,
    history_ring_rows,
)
from wavesimfem.matrix_free._cuda.common import (
    _check_vtk_fields_finite,
    _effective_chunk_bytes,
    _null_or_arr,
    _synced_stream,
)
from wavesimfem.storage import HistoryStore


def run_lts(
    self: Any,
    dt_c: float,
    n_coarse: int,
    stride: int,
    partition: Any,
    *,
    record_energy: bool = True,
    history_store: HistoryStore | None = None,
    report_every: int | None = None,
    log_func: Callable[[str], None] | None = None,
    stream: Any | None = None,
    vtk_writer: Any | None = None,
    save_every: int = 1,
) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
    """Run 2-level horizontal-slab LTS-RK4 on CUDA with CUDA Graphs."""
    import cupy as cp

    from wavesimfem.lts import precompute_lts_source_tables
    from wavesimfem.matrix_free.kernels import block_threads, compile_cuda_module, tile_dims

    m = self.model
    p = int(partition.p)
    dt_f = float(dt_c) / p
    self.used_cuda_graphs = False
    fallbacks: list[str] = []
    self._last_fallbacks = fallbacks
    dt_t = self.dtype
    sc = self._scalar
    src_coarse_h, src_fine_h, pres_g_steps, pres_I_steps = precompute_lts_source_tables(
        m.cfg, dt_c, n_coarse, p, m.field_layout
    )
    n_samples = n_coarse // stride + 1
    times = np.arange(n_samples, dtype=np.float64) * (stride * dt_c)
    ncomp = 1 if m.observable == "pressure" else 2
    n_sensors = len(m.sensor_x)
    obs_mode = (
        0
        if m.observable in ("displacement", "velocity")
        else (1 if m.observable == "pressure" else 2)
    )
    do_energy = bool(record_energy and m.Ny_f > 0)
    alloc = history_store.zeros if history_store is not None else np.zeros
    histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
    fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

    sample_cols = ncomp * n_sensors
    sample_bytes = max(1, sample_cols * dt_t.itemsize + (16 if do_energy else 0))
    chunk_rows = history_ring_rows(
        max(1, n_samples - 1),
        sample_bytes,
        chunk_bytes=_effective_chunk_bytes(),
    )

    # Select thin-slab fluid kernel for thin fine fluid strips to keep SMs saturated
    if not self._is_gll:
        k_fluid_fine = self._k_fluid
        bx_fine, by_fine = self._tile_bx_f, self._tile_by_f
        block_fine = self._block_f
        if not self._tile_thin_f:
            fine_std_blocks = sum(
                ((m.Nx + self._tile_bx_f - 1) // self._tile_bx_f)
                * ((max(1, hi - lo + 2) + self._tile_by_f - 1) // self._tile_by_f)
                for lo, hi in partition.fine_fluid_ranges
            )
            if fine_std_blocks < self._sm_count:
                mod_thin = compile_cuda_module(
                    m.degree,
                    self.dtype.name,
                    self.device_id,
                    tile_thin=True,
                    **self._mod_kwargs,
                )
                k_fluid_fine = mod_thin.get_function("fluid_rk4_stage")
                bx_fine, by_fine = tile_dims(m.degree, tile_thin=True)
                block_fine = (block_threads(tile_thin=True),)

        def _grid_f_rows(r_lo: int, r_hi: int, *, fine: bool = False) -> tuple[int, int]:
            n_rows = max(1, r_hi - r_lo)
            bx = bx_fine if fine else self._tile_bx_f
            by = by_fine if fine else self._tile_by_f
            return (
                (m.Nx + bx - 1) // bx,
                (n_rows + by - 1) // by,
            )
    else:
        k_fluid_fine = None
        block_fine = self._block_1d

        def _grid_f_rows(r_lo: int, r_hi: int, *, fine: bool = False) -> tuple[int, int]:
            del r_lo, r_hi, fine
            return (1, 1)

    # Fuse collar polynomial updates directly into adjacent fine fluid launches (zero extra launches!)
    fine_specs: list[tuple[int, int, list[int]]] = []
    attached_cuts: set[int] = set()
    for f_lo, f_hi in partition.fine_fluid_ranges:
        e_lo, e_hi = int(f_lo), int(f_hi)
        local_cuts: list[int] = []
        for ci, cut in enumerate(partition.cuts):
            if ci in attached_cuts or len(local_cuts) >= 2:
                continue
            if cut.collar_row == e_lo - 1:
                e_lo -= 1
                local_cuts.append(ci)
                attached_cuts.add(ci)
            elif cut.collar_row == e_hi:
                e_hi += 1
                local_cuts.append(ci)
                attached_cuts.add(ci)
        fine_specs.append((e_lo, e_hi, local_cuts))
    unattached_cuts = [ci for ci in range(len(partition.cuts)) if ci not in attached_cuts]

    collar_grid = ((m.Nx + 127) // 128,)
    collar_block = (128,)
    c_st = (0.0, 0.5, 0.5, 1.0)

    with self.device_context():
        active_stream = stream if stream is not None else cp.cuda.Stream(non_blocking=True)
        with _synced_stream(active_stream):
            d_src_coarse = self._to_dev(cp, src_coarse_h, dt_t)
            d_src_fine = self._to_dev(
                cp, src_fine_h.reshape(n_coarse * p, 4, src_fine_h.shape[3]), dt_t
            )
            src_stride_terms = int(src_coarse_h.shape[2])

            d_pres_g_hist = None
            d_pres_I_hist = None
            if pres_g_steps is not None and pres_I_steps is not None:
                sample_steps = np.arange(n_samples, dtype=np.int64) * stride
                d_pres_g_hist = self._to_dev(cp, pres_g_steps[sample_steps], dt_t)
                d_pres_I_hist = self._to_dev(cp, pres_I_steps[sample_steps], dt_t)

            ns = m.Ny_s * m.Nx
            nf = m.Ny_f * m.Nx
            U1, U2, V1, V2 = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
            U1_a, U2_a, V1_a, V2_a = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
            U1_b, U2_b, V1_b, V2_b = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
            acc_u1, acc_u2, acc_v1, acc_v2 = (cp.zeros(ns, dtype=dt_t) for _ in range(4))
            R1_acc = cp.zeros(ns, dtype=dt_t) if self._is_gll else None
            R2_acc = cp.zeros(ns, dtype=dt_t) if self._is_gll else None
            solid_state_vecs = (U1, U2, V1, V2)

            need_p_int = bool(m.observable == "particle_velocity" or do_energy)
            P, W = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
            P_a, W_a = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
            P_b, W_b = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
            acc_p, acc_w = (cp.zeros(nf, dtype=dt_t) for _ in range(2))
            Rp_acc = cp.zeros(nf, dtype=dt_t) if self._is_gll else None
            if need_p_int:
                P_int = cp.zeros(nf, dtype=dt_t)
                acc_I = cp.zeros(nf, dtype=dt_t)
                fluid_state_vecs: tuple[Any, ...] = (P, W, P_int)
            else:
                P_int = None
                acc_I = None
                fluid_state_vecs = (P, W)

            gll_range_cache: dict[tuple[int, int], tuple[list[Any], list[int]]] = {}
            if self._is_gll:
                for cut in partition.cuts:
                    for s_i in range(4):
                        rng = cut.coarse_stage_range(s_i)
                        if rng not in gll_range_cache:
                            gll_range_cache[rng] = self._gll_fluid_ey_for_range(cp, rng[0], rng[1])
                for e_lo, e_hi, _ in fine_specs:
                    rng = (e_lo, e_hi)
                    if rng not in gll_range_cache:
                        gll_range_cache[rng] = self._gll_fluid_ey_for_range(cp, e_lo, e_hi)

            n_cuts = len(partition.cuts)
            collar_y0 = [cp.zeros(2 * m.Nx, dtype=dt_t) for _ in range(n_cuts)]
            collar_y1 = [cp.zeros(2 * m.Nx, dtype=dt_t) for _ in range(n_cuts)]
            collar_k = [cp.zeros(8 * m.Nx, dtype=dt_t) for _ in range(n_cuts)]
            collar_c = [cp.zeros(6 * m.Nx, dtype=dt_t) for _ in range(n_cuts)]

            d_au2_iface = cp.zeros(m.n_ifaces * m.Nx, dtype=dt_t) if m.n_ifaces > 0 else None
            d_ring = cp.zeros((chunk_rows, max(1, sample_cols)), dtype=dt_t)
            d_energy_ring = cp.zeros((chunk_rows, 2), dtype=cp.float64) if do_energy else None

            d_step = cp.zeros(1, dtype=cp.int32)
            d_fstep = cp.zeros(1, dtype=cp.int32)
            d_row = cp.zeros(1, dtype=cp.int32)
            d_sample_idx = cp.zeros(1, dtype=cp.int32)

            def _launch_bump(step_d: int, row_d: int, sidx_d: int) -> None:
                self._k_bump_all(
                    (1,),
                    (1,),
                    (
                        d_step if step_d else np.uint64(0),
                        np.int32(step_d),
                        d_row if row_d else np.uint64(0),
                        np.int32(row_d),
                        d_sample_idx if sidx_d else np.uint64(0),
                        np.int32(sidx_d),
                    ),
                )
                if step_d:
                    self._k_bump_all(
                        (1,),
                        (1,),
                        (
                            d_fstep,
                            np.int32(step_d * p),
                            np.uint64(0),
                            np.int32(0),
                            np.uint64(0),
                            np.int32(0),
                        ),
                    )

            def _launch_zero_energy(row_offset: int, count: int) -> None:
                zgrid = ((count + 127) // 128,)
                self._k_zero_e(
                    zgrid,
                    (128,),
                    (d_energy_ring, d_row, np.int32(row_offset), np.int32(count)),
                )

            def _stage_bufs(
                stage_idx: int,
            ) -> tuple[
                tuple[Any, Any, Any, Any],
                tuple[Any, Any, Any, Any],
                tuple[Any, Any],
                tuple[Any, Any],
            ]:
                if stage_idx == 0:
                    return (U1, U2, V1, V2), (U1_a, U2_a, V1_a, V2_a), (P, W), (P_a, W_a)
                if stage_idx == 1:
                    return (
                        (U1_a, U2_a, V1_a, V2_a),
                        (U1_b, U2_b, V1_b, V2_b),
                        (P_a, W_a),
                        (P_b, W_b),
                    )
                if stage_idx == 2:
                    return (
                        (U1_b, U2_b, V1_b, V2_b),
                        (U1_a, U2_a, V1_a, V2_a),
                        (P_b, W_b),
                        (P_a, W_a),
                    )
                return (
                    (U1_a, U2_a, V1_a, V2_a),
                    (None, None, None, None),
                    (P_a, W_a),
                    (None, None),
                )

            def _launch_fluid_rows(
                stage_idx: int,
                dt_stage: float,
                d_src: Any,
                d_cnt: Any,
                step_off: int,
                r_lo: int,
                r_hi: int,
                au2_arg: Any,
                collar_k_arg: Any,
                collar_row_lo: int,
                collar_n_rows: int,
                *,
                fine: bool = False,
                poly_c0: Any = None,
                poly_row0: int = -1,
                poly_c1: Any = None,
                poly_row1: int = -1,
                poly_s_frac: float = 0.0,
            ) -> None:
                _, _, fp_in, fp_out = _stage_bufs(stage_idx)
                if self._is_gll:
                    f_mode = 2 if (m.fluid_has_damping and self._f_has_nondiag_damp) else 0
                    self._launch_gll_fluid_op(
                        fp_in[0],
                        fp_in[1] if f_mode == 2 else None,
                        Rp_acc,
                        mode=f_mode,
                        r_lo=r_lo,
                        r_hi=r_hi,
                        ey_spec=gll_range_cache[(r_lo, r_hi)],
                    )
                    n_rows_sub = max(0, r_hi - r_lo) * m.Nx
                    if n_rows_sub > 0:
                        self._k_sem_rk4_fluid(
                            ((n_rows_sub + 255) // 256,),
                            self._block_1d,
                            (
                                P,
                                W,
                                _null_or_arr(P_int),
                                fp_in[0],
                                fp_in[1],
                                _null_or_arr(fp_out[0]),
                                _null_or_arr(fp_out[1]),
                                acc_p,
                                acc_w,
                                _null_or_arr(acc_I),
                                Rp_acc,
                                _null_or_arr(au2_arg),
                                _null_or_arr(self._d_load_p0),
                                _null_or_arr(self._d_load_dp),
                                np.int32(self._f_load_row_lo),
                                np.int32(self._f_load_row_hi),
                                d_src,
                                d_cnt,
                                np.int32(step_off),
                                np.int32(src_stride_terms),
                                np.int32(stage_idx),
                                sc(dt_stage),
                                np.int32(m.Nx),
                                np.int32(r_lo),
                                np.int32(r_hi),
                                sc(m.alpha_sp),
                                self._d_inv_sqrt_wx,
                                self._d_inv_sqrt_wy_p,
                                self._d_free_p,
                                self._d_gx_node,
                                self._d_f_gy_node,
                                self._d_rad_horiz_diag,
                                self._d_rad_left_diag,
                                self._d_rad_right_diag,
                                self._d_f_iface_slot,
                                self._d_f_iface_scale,
                                np.int32(1 if m.fluid_has_damping else 0),
                                _null_or_arr(collar_k_arg),
                                np.int32(collar_row_lo),
                                np.int32(collar_n_rows),
                                _null_or_arr(poly_c0),
                                np.int32(poly_row0),
                                _null_or_arr(poly_c1),
                                np.int32(poly_row1),
                                sc(poly_s_frac),
                            ),
                        )
                    return
                kern = k_fluid_fine if fine else self._k_fluid
                blk = block_fine if fine else self._block_f
                kern(
                    _grid_f_rows(r_lo, r_hi, fine=fine),
                    blk,
                    (
                        P,
                        W,
                        _null_or_arr(P_int),
                        fp_in[0],
                        fp_in[1],
                        _null_or_arr(fp_out[0]),
                        _null_or_arr(fp_out[1]),
                        acc_p,
                        acc_w,
                        _null_or_arr(acc_I),
                        _null_or_arr(au2_arg),
                        _null_or_arr(self._d_load_p0),
                        _null_or_arr(self._d_load_dp),
                        np.int32(self._f_load_row_lo),
                        np.int32(self._f_load_row_hi),
                        d_src,
                        d_cnt,
                        np.int32(step_off),
                        np.int32(src_stride_terms),
                        np.int32(stage_idx),
                        sc(dt_stage),
                        np.int32(m.Nx),
                        np.int32(m.Ny_f),
                        np.int32(m.nx),
                        sc(m.hx),
                        sc(m.alpha_sp),
                        sc(m.beta_sp),
                        self._d_inv_sqrt_wx,
                        self._d_inv_sqrt_wy_p,
                        self._d_free_p,
                        self._d_f_cell_lo,
                        self._d_f_cell_hi,
                        self._d_f_cell_node_base,
                        self._d_f_cell_hy,
                        self._d_f_cell_inv_K,
                        self._d_f_cell_inv_rho,
                        self._d_f_cell_has_gy,
                        self._d_f_sy_m,
                        self._d_f_sy_k,
                        self._d_col_has_gx,
                        self._d_sx_m,
                        self._d_sx_k,
                        self._d_rad_horiz,
                        self._d_rad_left,
                        self._d_rad_right,
                        self._d_f_iface_slot,
                        self._d_f_iface_sign,
                        np.int32(1 if m.fluid_has_damping else 0),
                        np.int32(r_lo),
                        np.int32(r_hi),
                        _null_or_arr(collar_k_arg),
                        np.int32(collar_row_lo),
                        np.int32(collar_n_rows),
                        _null_or_arr(poly_c0),
                        np.int32(poly_row0),
                        _null_or_arr(poly_c1),
                        np.int32(poly_row1),
                        sc(poly_s_frac),
                    ),
                )

            def _launch_one_macro_step(c_off: int) -> None:
                # 1. Save y^n on each collar row
                for ci, cut in enumerate(partition.cuts):
                    self._k_collar_save(
                        collar_grid,
                        collar_block,
                        (P, W, collar_y0[ci], np.int32(cut.collar_row), np.int32(m.Nx)),
                    )

                # 2. Four coarse RK4 stages on shrinking H U C slabs
                for s_i in range(4):
                    for ci, cut in enumerate(partition.cuts):
                        r_lo, r_hi = cut.coarse_stage_range(s_i)
                        _launch_fluid_rows(
                            s_i,
                            dt_c,
                            d_src_coarse,
                            d_step,
                            c_off,
                            r_lo,
                            r_hi,
                            None,
                            collar_k[ci],
                            cut.collar_row,
                            1,
                        )

                # 3. Save y^{n+1}|_{dC}, restore y^n|_{dC}, build cubic collar derivative
                for ci, cut in enumerate(partition.cuts):
                    self._k_collar_prep(
                        collar_grid,
                        collar_block,
                        (
                            P,
                            W,
                            collar_y0[ci],
                            collar_y1[ci],
                            collar_k[ci],
                            collar_c[ci],
                            np.int32(cut.collar_row),
                            np.int32(m.Nx),
                        ),
                    )

                # 4. p fine RK4 sub-steps on solid + fine fluid ranges + collar polynomial
                for sub_m in range(p):
                    f_off = c_off * p + sub_m
                    for s_i in range(4):
                        su_in, su_out, fp_in, fp_out = _stage_bufs(s_i)
                        if self._is_gll:
                            s_mode = 2 if (m.solid_has_damping and self._s_has_nondiag_damp) else 0
                            self._launch_gll_solid_op(
                                su_in[0],
                                su_in[1],
                                su_in[2] if s_mode == 2 else None,
                                su_in[3] if s_mode == 2 else None,
                                R1_acc,
                                R2_acc,
                                mode=s_mode,
                            )
                            self._k_sem_rk4_solid(
                                ((ns + 255) // 256,),
                                self._block_1d,
                                (
                                    U1,
                                    U2,
                                    V1,
                                    V2,
                                    su_in[0],
                                    su_in[1],
                                    su_in[2],
                                    su_in[3],
                                    _null_or_arr(su_out[0]),
                                    _null_or_arr(su_out[1]),
                                    _null_or_arr(su_out[2]),
                                    _null_or_arr(su_out[3]),
                                    acc_u1,
                                    acc_u2,
                                    acc_v1,
                                    acc_v2,
                                    R1_acc,
                                    R2_acc,
                                    fp_in[0],
                                    _null_or_arr(d_au2_iface),
                                    _null_or_arr(self._d_load_u1),
                                    _null_or_arr(self._d_load_u2),
                                    np.int32(self._s_load_row_lo),
                                    np.int32(self._s_load_row_hi),
                                    d_src_fine,
                                    d_fstep,
                                    np.int32(f_off),
                                    np.int32(src_stride_terms),
                                    np.int32(s_i),
                                    sc(dt_f),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_s),
                                    sc(m.alpha_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_s,
                                    self._d_gx_node,
                                    self._d_s_gy_node,
                                    self._d_s_iface_frow,
                                    self._d_s_iface_slot,
                                    self._d_s_iface_scale,
                                    np.int32(1 if m.solid_has_damping else 0),
                                ),
                            )
                        else:
                            self._k_solid(
                                self._grid_s,
                                self._block_s,
                                (
                                    U1,
                                    U2,
                                    V1,
                                    V2,
                                    su_in[0],
                                    su_in[1],
                                    su_in[2],
                                    su_in[3],
                                    _null_or_arr(su_out[0]),
                                    _null_or_arr(su_out[1]),
                                    _null_or_arr(su_out[2]),
                                    _null_or_arr(su_out[3]),
                                    acc_u1,
                                    acc_u2,
                                    acc_v1,
                                    acc_v2,
                                    fp_in[0],
                                    _null_or_arr(d_au2_iface),
                                    _null_or_arr(self._d_load_u1),
                                    _null_or_arr(self._d_load_u2),
                                    np.int32(self._s_load_row_lo),
                                    np.int32(self._s_load_row_hi),
                                    d_src_fine,
                                    d_fstep,
                                    np.int32(f_off),
                                    np.int32(src_stride_terms),
                                    np.int32(s_i),
                                    sc(dt_f),
                                    np.int32(m.Nx),
                                    np.int32(m.Ny_s),
                                    np.int32(m.nx),
                                    sc(m.hx),
                                    sc(m.alpha_sp),
                                    sc(m.beta_sp),
                                    self._d_inv_sqrt_wx,
                                    self._d_inv_sqrt_wy_s,
                                    self._d_inv_sqrt_wy_p,
                                    self._d_s_cell_lo,
                                    self._d_s_cell_hi,
                                    self._d_s_cell_node_base,
                                    self._d_s_cell_hy,
                                    self._d_s_cell_rho,
                                    self._d_s_cell_D,
                                    self._d_s_cell_Dv,
                                    self._d_s_cell_has_visco,
                                    self._d_s_cell_has_gy,
                                    self._d_s_sy_m,
                                    self._d_s_sy_k,
                                    self._d_s_sy_g,
                                    self._d_col_has_gx,
                                    self._d_sx_m,
                                    self._d_sx_k,
                                    self._d_sx_g,
                                    self._d_s_iface_frow,
                                    self._d_s_iface_slot,
                                    self._d_s_iface_sign,
                                    np.int32(1 if m.solid_has_damping else 0),
                                ),
                            )
                        s_frac_val = (sub_m + c_st[s_i]) / p
                        for e_lo, e_hi, loc_cuts in fine_specs:
                            pc0 = collar_c[loc_cuts[0]] if len(loc_cuts) >= 1 else None
                            pr0 = (
                                partition.cuts[loc_cuts[0]].collar_row if len(loc_cuts) >= 1 else -1
                            )
                            pc1 = collar_c[loc_cuts[1]] if len(loc_cuts) >= 2 else None
                            pr1 = (
                                partition.cuts[loc_cuts[1]].collar_row if len(loc_cuts) >= 2 else -1
                            )
                            _launch_fluid_rows(
                                s_i,
                                dt_f,
                                d_src_fine,
                                d_fstep,
                                f_off,
                                e_lo,
                                e_hi,
                                d_au2_iface,
                                None,
                                0,
                                0,
                                fine=True,
                                poly_c0=pc0,
                                poly_row0=pr0,
                                poly_c1=pc1,
                                poly_row1=pr1,
                                poly_s_frac=s_frac_val,
                            )
                        if unattached_cuts:
                            s_frac = sc(s_frac_val)
                            for ci in unattached_cuts:
                                cut = partition.cuts[ci]
                                self._k_collar_poly(
                                    collar_grid,
                                    collar_block,
                                    (
                                        P,
                                        W,
                                        _null_or_arr(fp_out[0]),
                                        _null_or_arr(fp_out[1]),
                                        acc_p,
                                        acc_w,
                                        collar_c[ci],
                                        np.int32(cut.collar_row),
                                        np.int32(m.Nx),
                                        np.int32(s_i),
                                        s_frac,
                                        sc(dt_f),
                                    ),
                                )

                # 5. Restore exact y^{n+1}|_{dC} on every collar row
                for ci, cut in enumerate(partition.cuts):
                    self._k_collar_rest(
                        collar_grid,
                        collar_block,
                        (P, W, collar_y1[ci], np.int32(cut.collar_row), np.int32(m.Nx)),
                    )

            if obs_mode == 0:
                f1_sens = U1 if m.observable == "displacement" else V1
                f2_sens = U2 if m.observable == "displacement" else V2
                inv_wy_sens = self._d_inv_sqrt_wy_s
                pres_hist_sens = None
            elif obs_mode == 1:
                f1_sens = P
                f2_sens = None
                inv_wy_sens = self._d_inv_sqrt_wy_p
                pres_hist_sens = d_pres_g_hist
            else:
                f1_sens = P_int
                f2_sens = None
                inv_wy_sens = self._d_inv_sqrt_wy_p
                pres_hist_sens = d_pres_I_hist

            sens_grid = ((n_sensors + 127) // 128,) if n_sensors > 0 else (1,)

            def _launch_record(
                row_offset: int = 0,
                *,
                zero_energy: bool = True,
                bump: bool = False,
            ) -> None:
                if n_sensors > 0:
                    self._k_sample(
                        sens_grid,
                        (128,),
                        (
                            f1_sens,
                            _null_or_arr(f2_sens),
                            self._d_inv_sqrt_wx,
                            inv_wy_sens,
                            self._d_sens_xbase,
                            self._d_sens_ybase,
                            self._d_sens_wx,
                            self._d_sens_wy,
                            _null_or_arr(self._d_sens_dwx),
                            _null_or_arr(self._d_sens_dwy),
                            _null_or_arr(self._d_sens_pres_val),
                            _null_or_arr(self._d_sens_pres_gx),
                            _null_or_arr(self._d_sens_pres_gy),
                            _null_or_arr(pres_hist_sens),
                            d_ring,
                            d_row,
                            d_sample_idx,
                            np.int32(row_offset),
                            np.int32(m.Nx),
                            np.int32(n_sensors),
                            np.int32(obs_mode),
                        ),
                    )
                if do_energy:
                    if zero_energy:
                        _launch_zero_energy(row_offset, 1)
                    self._launch_energy_eval(
                        P,
                        P_int,
                        d_pres_g_hist,
                        d_pres_I_hist,
                        d_energy_ring,
                        d_row,
                        d_sample_idx,
                        row_offset,
                    )
                if bump:
                    _launch_bump(0, 1, 1)

            inv_s_host = (
                (m.inv_sqrt_wy_s[:, None] * m.inv_sqrt_wx[None, :])
                if vtk_writer is not None
                else None
            )
            inv_p_host = (
                (m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :])
                if vtk_writer is not None
                else None
            )
            last_vtk_step = -1

            def _emit_vtk_gpu(step_now: int) -> None:
                nonlocal last_vtk_step
                if vtk_writer is None:
                    return
                active_stream.synchronize()
                assert inv_s_host is not None and inv_p_host is not None
                u1_h = cp.asnumpy(U1).reshape(m.Ny_s, m.Nx) * inv_s_host
                u2_h = cp.asnumpy(U2).reshape(m.Ny_s, m.Nx) * inv_s_host
                v1_h = cp.asnumpy(V1).reshape(m.Ny_s, m.Nx) * inv_s_host
                v2_h = cp.asnumpy(V2).reshape(m.Ny_s, m.Nx) * inv_s_host
                p_h = cp.asnumpy(P).reshape(m.Ny_f, m.Nx) * inv_p_host
                if pres_g_steps is not None and m.pres_field is not None:
                    gk = float(pres_g_steps[step_now])
                    if gk != 0.0:
                        p_h = p_h + gk * m.pres_field
                _check_vtk_fields_finite(
                    step_now, u1_h, u2_h, v1_h, v2_h, p_h, label="2D CUDA slab LTS"
                )
                vtk_writer.write_step(
                    step_now, step_now * dt_c, u1=u1_h, u2=u2_h, v1=v1_h, v2=v2_h, p=p_h
                )
                last_vtk_step = step_now

            _launch_record(0, zero_energy=True, bump=True)
            active_stream.synchronize()
            if n_sensors > 0:
                init_host = cp.asnumpy(d_ring[0, :sample_cols])
                if ncomp == 1:
                    histories[0][0] = init_host
                else:
                    histories[0][0] = init_host[0::2]
                    histories[1][0] = init_host[1::2]
            if do_energy:
                assert d_energy_ring is not None
                fluid_energy[0] = cp.asnumpy(d_energy_ring[0])
            _emit_vtk_gpu(0)

            if n_coarse == 0:
                return times, histories, fluid_energy, 0.0

            # Warm up all LTS kernels once, then reset buffers cleanly before graph capture
            _launch_one_macro_step(0)
            _launch_bump(1, 0, 0)
            active_stream.synchronize()
            for vec in (
                *solid_state_vecs,
                U1_a,
                U2_a,
                V1_a,
                V2_a,
                U1_b,
                U2_b,
                V1_b,
                V2_b,
                acc_u1,
                acc_u2,
                acc_v1,
                acc_v2,
                *fluid_state_vecs,
                P_a,
                W_a,
                P_b,
                W_b,
                acc_p,
                acc_w,
                *collar_y0,
                *collar_y1,
                *collar_k,
                *collar_c,
            ):
                vec.fill(0)
            for r_vec in (R1_acc, R2_acc, Rp_acc):
                if r_vec is not None:
                    r_vec.fill(0)
            if acc_I is not None:
                acc_I.fill(0)
            d_step.fill(0)
            d_fstep.fill(0)
            d_row.fill(0)
            d_sample_idx.fill(1)
            active_stream.synchronize()

            sample_graph = None
            batch_graph = None
            batch_samples = 1
            total_rec_samples = n_samples - 1
            n_fine_r = len(fine_specs)
            op_mult = 5 if self._is_gll else 1
            nodes_per_macro = (3 + 4 * op_mult) * n_cuts + p * 4 * (
                op_mult * (1 + n_fine_r) + len(unattached_cuts)
            )
            nodes_per_sample = stride * max(1, nodes_per_macro) + 6
            if self.cuda_graphs_requested and total_rec_samples > 0:
                max_batch_nodes = max(1, 4096 // max(1, nodes_per_sample))
                target_batch = max(
                    1,
                    min(
                        chunk_rows,
                        total_rec_samples,
                        max(1, 64 // max(1, stride)),
                        max_batch_nodes,
                    ),
                )

                def _emit_sample() -> None:
                    if do_energy:
                        _launch_zero_energy(0, 1)
                    for c_off in range(stride):
                        _launch_one_macro_step(c_off)
                    _launch_record(0, zero_energy=False, bump=False)
                    _launch_bump(stride, 1, 1)

                sample_graph = capture_cuda_graph(
                    _emit_sample,
                    stream=active_stream,
                    est_nodes=nodes_per_sample,
                    max_nodes=4096,
                    warn_prefix="Slab LTS CUDA Graph capture",
                    fallbacks=fallbacks,
                )
                if sample_graph is not None and target_batch > 1:

                    def _emit_batch() -> None:
                        if do_energy:
                            _launch_zero_energy(0, target_batch)
                        for r_off in range(target_batch):
                            base_off = r_off * stride
                            for k in range(stride):
                                _launch_one_macro_step(base_off + k)
                            _launch_record(r_off, zero_energy=False, bump=False)
                        _launch_bump(target_batch * stride, target_batch, target_batch)

                    batch_graph = capture_cuda_graph(
                        _emit_batch,
                        stream=active_stream,
                        est_nodes=target_batch * nodes_per_sample,
                        max_nodes=4096,
                        warn_prefix="Slab LTS CUDA Graph capture",
                        fallbacks=fallbacks,
                    )
                    if batch_graph is not None:
                        batch_samples = target_batch
                if sample_graph is None:
                    self.used_cuda_graphs = False

            save_every_eff = max(1, int(save_every))
            next_vtk_step = save_every_eff if vtk_writer is not None else n_coarse + 1
            rep = max(1, int(report_every)) if report_every is not None else max(1, n_coarse // 10)
            next_report = rep
            samples_done = 0
            pending = 0
            write_cursor = 1

            def _flush_ring() -> None:
                nonlocal pending, write_cursor
                if pending == 0:
                    return
                active_stream.synchronize()
                if n_sensors > 0:
                    vals_h = cp.asnumpy(d_ring[:pending, :sample_cols])
                    end = write_cursor + pending
                    if ncomp == 1:
                        histories[0][write_cursor:end] = vals_h
                    else:
                        histories[0][write_cursor:end] = vals_h[:, 0::2]
                        histories[1][write_cursor:end] = vals_h[:, 1::2]
                if do_energy:
                    assert d_energy_ring is not None
                    fluid_energy[write_cursor : write_cursor + pending] = cp.asnumpy(
                        d_energy_ring[:pending]
                    )
                write_cursor += pending
                pending = 0
                d_row.fill(0)

            def _check_finite(step_now: int) -> None:
                if not check_arrays_finite_gpu(*solid_state_vecs, *fluid_state_vecs):
                    raise NonFiniteStateError(
                        f"Non-finite GPU slab LTS state at step {step_now}/{n_coarse}"
                    )

            t_loop = pytime.perf_counter()
            while samples_done < total_rec_samples:
                remaining_total = total_rec_samples - samples_done
                remaining_ring = chunk_rows - pending
                step_base = samples_done * stride
                steps_to_vtk = next_vtk_step - step_base
                if (
                    batch_graph is not None
                    and remaining_total >= batch_samples
                    and remaining_ring >= batch_samples
                    and (vtk_writer is None or steps_to_vtk >= batch_samples * stride)
                ):
                    batch_graph.launch(stream=active_stream)
                    self.used_cuda_graphs = True
                    samples_done += batch_samples
                    pending += batch_samples
                elif sample_graph is not None and (vtk_writer is None or steps_to_vtk >= stride):
                    sample_graph.launch(stream=active_stream)
                    self.used_cuda_graphs = True
                    samples_done += 1
                    pending += 1
                else:
                    for c_off in range(stride):
                        _launch_one_macro_step(c_off)
                        step_cur = step_base + c_off + 1
                        if vtk_writer is not None and step_cur == next_vtk_step:
                            _emit_vtk_gpu(step_cur)
                            next_vtk_step += save_every_eff
                    _launch_record(0, zero_energy=True, bump=False)
                    _launch_bump(stride, 1, 1)
                    samples_done += 1
                    pending += 1

                step_now = samples_done * stride
                if vtk_writer is not None and step_now == next_vtk_step:
                    _emit_vtk_gpu(step_now)
                    next_vtk_step += save_every_eff
                if pending >= chunk_rows:
                    _flush_ring()
                if step_now >= next_report or samples_done == total_rec_samples:
                    _flush_ring()
                    _check_finite(step_now)
                    if log_func is not None and step_now >= next_report:
                        elapsed = pytime.perf_counter() - t_loop
                        eta = elapsed / step_now * (n_coarse - step_now)
                        log_func(
                            f"  [{100.0 * step_now / n_coarse:5.1f}%]  "
                            f"step {step_now}/{n_coarse} (LTS p={p})  "
                            f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                        )
                    while next_report <= step_now:
                        next_report += rep

            tail_base = total_rec_samples * stride
            tail_steps = n_coarse - tail_base
            for t_off in range(tail_steps):
                _launch_one_macro_step(t_off)
                step_cur = tail_base + t_off + 1
                if vtk_writer is not None and step_cur == next_vtk_step:
                    _emit_vtk_gpu(step_cur)
                    next_vtk_step += save_every_eff
            if tail_steps > 0:
                _launch_bump(tail_steps, 0, 0)
                active_stream.synchronize()
                _check_finite(n_coarse)
            if vtk_writer is not None and last_vtk_step != n_coarse:
                _emit_vtk_gpu(n_coarse)
            _flush_ring()
            active_stream.synchronize()
            loop_seconds = pytime.perf_counter() - t_loop

    return times, histories, fluid_energy, loop_seconds
