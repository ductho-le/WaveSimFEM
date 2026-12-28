"""CuPy CUDA-Graph executor for curved unstructured 3D GLL hexahedra (Q1-Q4)."""

from __future__ import annotations

import sys
import time as pytime
from collections.abc import Callable
from typing import Any

import numpy as np

from wavesimfem.device import DeviceInfo, ensure_cuda_dll_directories
from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu import graphs as _gpu_graphs
from wavesimfem.gpu.graphs import (
    check_arrays_finite_gpu,
    history_ring_rows,
    validate_rkl2_stages,
)
from wavesimfem.matrix_free._uhex.cpu import UnstructuredHexCPUExecutor3D
from wavesimfem.matrix_free._uhex.kernels import _compile_uhex_3d_module, _cuda_device_id
from wavesimfem.matrix_free._uhex.mesh import _apply_uhex_fluid_op_cpu_raw, _gll_1d_m11
from wavesimfem.matrix_free._uhex.model import UnstructuredHexModel3D, unstructured_hex3d_bounds
from wavesimfem.matrix_free.cuda import _null_or_arr, _synced_stream
from wavesimfem.matrix_free.kernels._sem_gll_3d import sem_gll_3d_block_size
from wavesimfem.matrix_free.model import _normalize_precision, _precompute_source_table
from wavesimfem.numerics import (
    rkl2_coefficients,
    rkl2_stage_count,
)
from wavesimfem.reporting import warn
from wavesimfem.storage import HistoryStore

_MAX_GRAPH_NODES = 32768


def _resolve_uhex_warn() -> Callable[[str], None]:
    facade = sys.modules.get("wavesimfem.matrix_free.unstructured_hex3d")
    return getattr(facade, "warn", warn) if facade is not None else warn


def _max_graph_nodes() -> int:
    facade = sys.modules.get("wavesimfem.matrix_free.unstructured_hex3d")
    return (
        int(getattr(facade, "_MAX_GRAPH_NODES", _MAX_GRAPH_NODES))
        if facade is not None
        else _MAX_GRAPH_NODES
    )


def _estimate_uhex_step_graph_nodes(
    *,
    ns: int,
    nf: int,
    n_s_col: int,
    n_f_col: int,
    n_ifaces: int,
    ph_n_entries: int,
    is_rkl2: bool,
    s_s: int,
    s_p: int,
    has_s_nondiag_damp: bool,
    has_f_nondiag_damp: bool,
) -> int:
    """Exact CUDA Graph kernel-node count emitted by one ``_emit_step`` call."""
    n_if_stage = 2 if (n_ifaces > 0 and ns > 0 and nf > 0) else 0
    step_nodes = 4 * (
        (n_s_col + 2 if ns > 0 else 0)
        + (n_f_col + 2 if nf > 0 else 0)
        + n_if_stage
        + (1 if (ph_n_entries > 0 and nf > 0) else 0)
    )
    if is_rkl2:
        if s_s >= 3 and ns > 0:
            step_nodes += 2 * s_s * (1 + (n_s_col if has_s_nondiag_damp else 0))
        if s_p >= 3 and nf > 0:
            step_nodes += 2 * s_p * (1 + (n_f_col if has_f_nondiag_damp else 0))
    return step_nodes


class UnstructuredHexCUDAExecutor3D:
    """CuPy CUDA-Graph executor for curved unstructured 3D GLL hexahedra (``Q1-Q4``)."""

    def __init__(
        self,
        model: UnstructuredHexModel3D,
        device: DeviceInfo,
        *,
        precision: str = "double",
        cuda_graphs: bool = True,
    ) -> None:
        ensure_cuda_dll_directories()
        import cupy as cp

        self.model = model
        self.device = device
        self.device_id = _cuda_device_id(device)
        prec = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
        self.precision = prec
        self.cuda_graphs_requested = bool(cuda_graphs)
        self.used_cuda_graphs = False
        self._last_fallbacks: list[str] = []
        self.engine_name = "matrix_free_uhex_cuda_3d"
        self._kc, self._op_blk = sem_gll_3d_block_size(model.degree)
        self._scalar = np.float32 if self.dtype == np.float32 else np.float64

        self._per_cell_coords = self.dtype == np.float32
        self._mod = _compile_uhex_3d_module(
            model.degree,
            self.dtype.name,
            self.device_id,
            has_s_dir=model.has_s_dir,
            has_f_dir=model.has_f_dir,
            per_cell_coords=self._per_cell_coords,
        )
        self._k_s_op = self._mod.get_function("uhex_3d_solid_op")
        self._k_f_op = self._mod.get_function("uhex_3d_fluid_op")
        self._k_if_s = self._mod.get_function("uhex_3d_iface_s_coupling")
        self._k_if_f = self._mod.get_function("uhex_3d_iface_f_coupling")
        self._k_s_acc = self._mod.get_function("uhex_3d_solid_accel")
        self._k_s_rk4 = self._mod.get_function("uhex_3d_solid_rk4_step")
        self._k_f_acc = self._mod.get_function("uhex_3d_fluid_accel")
        self._k_f_phased = self._mod.get_function("uhex_3d_phased_fluid_add")
        self._k_f_rk4 = self._mod.get_function("uhex_3d_fluid_rk4_step")
        self._k_rkl_s = self._mod.get_function("uhex_3d_rkl2_solid_stage")
        self._k_rkl_f = self._mod.get_function("uhex_3d_rkl2_fluid_stage")
        self._k_sample = self._mod.get_function("uhex_3d_sample_sensors")
        self._k_bump = self._mod.get_function("uhex_3d_bump_counters")

        with cp.cuda.Device(self.device_id):
            dt = self.dtype
            # In FP32, subtract each cell's local corner origin in FP64 before casting so
            # both far-translated single bodies AND widely separated multi-cluster meshes
            # avoid Jacobian cancellation; in FP64, global mean-centering suffices at 1/P3 RAM.
            if model.n_solid_nodes:
                if self._per_cell_coords:
                    s_xyz = model.s_nodes_gll[model.s_conn]
                    self._d_s_coords = cp.asarray(s_xyz - s_xyz[:, :1, :], dtype=dt)
                else:
                    self._d_s_coords = cp.asarray(
                        model.s_nodes_gll - model.s_nodes_gll.mean(axis=0), dtype=dt
                    )
            else:
                self._d_s_coords = None
            self._d_s_conn = (
                cp.asarray(model.s_conn, dtype=np.int32) if model.n_solid_nodes else None
            )
            self._d_s_colors = [cp.asarray(c, dtype=np.int32) for c in model.s_color_cells]
            self._d_s_reg = (
                cp.asarray(model.s_cell_reg, dtype=np.int32) if model.n_solid_nodes else None
            )
            self._d_s_visco = (
                cp.asarray(model.s_cell_has_visco, dtype=np.int8) if model.n_solid_nodes else None
            )
            self._d_s_sponge = (
                cp.asarray(model.s_cell_sponge, dtype=np.int8) if model.n_solid_nodes else None
            )
            self._d_s_D = cp.asarray(model.s_reg_D, dtype=dt) if len(model.s_reg_D) else None
            self._d_s_Dv = cp.asarray(model.s_reg_Dv, dtype=dt) if len(model.s_reg_Dv) else None
            self._d_inv_ms = (
                cp.asarray(model.inv_sqrt_ms, dtype=dt) if model.n_solid_nodes else None
            )
            self._d_free_u = (
                cp.asarray(model.free_u, dtype=np.int8) if model.n_solid_nodes else None
            )
            self._d_s_gam = cp.asarray(model.s_gamma, dtype=dt) if model.n_solid_nodes else None
            self._d_s_gam_alpha = (
                self._d_s_gam
                if model.s_gamma_alpha is model.s_gamma
                else (cp.asarray(model.s_gamma_alpha, dtype=dt) if model.n_solid_nodes else None)
            )
            self._d_lu1 = cp.asarray(model.load_u1, dtype=dt) if model.load_u1 is not None else None
            self._d_lu2 = cp.asarray(model.load_u2, dtype=dt) if model.load_u2 is not None else None
            self._d_lu3 = cp.asarray(model.load_u3, dtype=dt) if model.load_u3 is not None else None

            if model.n_fluid_nodes:
                if self._per_cell_coords:
                    f_xyz = model.f_nodes_gll[model.f_conn]
                    self._d_f_coords = cp.asarray(f_xyz - f_xyz[:, :1, :], dtype=dt)
                else:
                    self._d_f_coords = cp.asarray(
                        model.f_nodes_gll - model.f_nodes_gll.mean(axis=0), dtype=dt
                    )
            else:
                self._d_f_coords = None
            self._d_f_conn = (
                cp.asarray(model.f_conn, dtype=np.int32) if model.n_fluid_nodes else None
            )
            self._d_f_colors = [cp.asarray(c, dtype=np.int32) for c in model.f_color_cells]
            self._d_f_irho = (
                cp.asarray(model.f_cell_inv_rho, dtype=dt) if model.n_fluid_nodes else None
            )
            self._d_f_sponge = (
                cp.asarray(model.f_cell_sponge, dtype=np.int8) if model.n_fluid_nodes else None
            )
            self._d_inv_mp = (
                cp.asarray(model.inv_sqrt_mp, dtype=dt) if model.n_fluid_nodes else None
            )
            self._d_free_p = (
                cp.asarray(model.free_p, dtype=np.int8) if model.n_fluid_nodes else None
            )
            self._d_f_rad = cp.asarray(model.f_rad_diag, dtype=dt) if model.n_fluid_nodes else None
            self._d_f_gam = cp.asarray(model.f_gamma, dtype=dt) if model.n_fluid_nodes else None
            self._d_f_gam_alpha = (
                self._d_f_gam
                if model.f_gamma_alpha is model.f_gamma
                else (cp.asarray(model.f_gamma_alpha, dtype=dt) if model.n_fluid_nodes else None)
            )
            self._d_lp0 = cp.asarray(model.load_p0, dtype=dt) if model.load_p0 is not None else None
            self._d_ldp = cp.asarray(model.load_dp, dtype=dt) if model.load_dp is not None else None

            self._d_if_s = (
                cp.asarray(model.iface_s_nodes, dtype=np.int32) if model.n_ifaces else None
            )
            self._d_if_f = (
                cp.asarray(model.iface_f_nodes, dtype=np.int32) if model.n_ifaces else None
            )
            self._d_if_c = cp.asarray(model.iface_c, dtype=dt) if model.n_ifaces else None

            self._n_sensors = len(model.sensor_coords)
            if self._n_sensors > 0:
                self._d_sn = cp.asarray(model.sens_nodes, dtype=np.int32)
                self._d_sw = cp.asarray(model.sens_w, dtype=dt)
                self._d_sdwx = (
                    cp.asarray(model.sens_dwx, dtype=dt) if model.sens_dwx is not None else None
                )
                self._d_sdwy = (
                    cp.asarray(model.sens_dwy, dtype=dt) if model.sens_dwy is not None else None
                )
                self._d_sdwz = (
                    cp.asarray(model.sens_dwz, dtype=dt) if model.sens_dwz is not None else None
                )
                self._d_spv = (
                    cp.asarray(model.sens_pres_val, dtype=dt)
                    if model.sens_pres_val is not None
                    else None
                )
                self._d_spgx = (
                    cp.asarray(model.sens_pres_grad_x, dtype=dt)
                    if model.sens_pres_grad_x is not None
                    else None
                )
                self._d_spgy = (
                    cp.asarray(model.sens_pres_grad_y, dtype=dt)
                    if model.sens_pres_grad_y is not None
                    else None
                )
                self._d_spgz = (
                    cp.asarray(model.sens_pres_grad_z, dtype=dt)
                    if model.sens_pres_grad_z is not None
                    else None
                )

    def _capture_graph(self, cp: Any, est_nodes: int, emit_fn: Callable[[], None]) -> Any:
        """Capture a stride CUDA Graph within the node cap, cleaning up and warning on failure."""
        cap = _max_graph_nodes()
        facade_warn = _resolve_uhex_warn()
        fallbacks: list[str] | None = getattr(self, "_last_fallbacks", None)
        graphs_mod: Any = _gpu_graphs
        prev_warn = graphs_mod.warn
        if facade_warn is not prev_warn:
            graphs_mod.warn = facade_warn
        try:
            if est_nodes > cap or cp is None:
                graph = _gpu_graphs.capture_cuda_graph(
                    emit_fn,
                    max_nodes=cap,
                    warn_prefix="3D uhex CUDA Graph capture",
                    est_nodes=est_nodes,
                    warn_on_node_cap=True,
                    fallbacks=fallbacks,
                )
            else:
                cp.cuda.get_current_stream().synchronize()
                cap_stream = cp.cuda.Stream(non_blocking=True)
                with cap_stream:
                    graph = _gpu_graphs.capture_cuda_graph(
                        emit_fn,
                        max_nodes=cap,
                        warn_prefix="3D uhex CUDA Graph capture",
                        stream=cap_stream,
                        est_nodes=est_nodes,
                        warn_on_node_cap=True,
                        fallbacks=fallbacks,
                    )
        finally:
            if facade_warn is not prev_warn:
                graphs_mod.warn = prev_warn
        self.used_cuda_graphs = graph is not None
        return graph

    def _launch_solid_colors(
        self,
        u1: Any,
        u2: Any,
        u3: Any,
        v1: Any,
        v2: Any,
        v3: Any,
        r1: Any,
        r2: Any,
        r3: Any,
        mode: int,
    ) -> None:
        m = self.model
        sc = self._scalar
        for d_cells in self._d_s_colors:
            nc = int(d_cells.size)
            if nc == 0:
                continue
            grid = ((nc + self._kc - 1) // self._kc,)
            self._k_s_op(
                grid,
                (self._op_blk,),
                (
                    _null_or_arr(u1),
                    _null_or_arr(u2),
                    _null_or_arr(u3),
                    _null_or_arr(v1),
                    _null_or_arr(v2),
                    _null_or_arr(v3),
                    r1,
                    r2,
                    r3,
                    self._d_s_coords,
                    self._d_s_conn,
                    d_cells,
                    self._d_s_reg,
                    self._d_s_visco,
                    self._d_s_sponge,
                    self._d_s_D,
                    self._d_s_Dv,
                    self._d_inv_ms,
                    self._d_free_u,
                    self._d_s_gam,
                    np.int32(nc),
                    np.int32(mode),
                    sc(m.beta_sp),
                ),
            )

    def _launch_fluid_colors(self, p: Any, w: Any, rp: Any, mode: int) -> None:
        m = self.model
        sc = self._scalar
        for d_cells in self._d_f_colors:
            nc = int(d_cells.size)
            if nc == 0:
                continue
            grid = ((nc + self._kc - 1) // self._kc,)
            self._k_f_op(
                grid,
                (self._op_blk,),
                (
                    _null_or_arr(p),
                    _null_or_arr(w),
                    rp,
                    self._d_f_coords,
                    self._d_f_conn,
                    d_cells,
                    self._d_f_irho,
                    self._d_f_sponge,
                    self._d_inv_mp,
                    self._d_free_p,
                    self._d_f_gam,
                    np.int32(nc),
                    np.int32(mode),
                    sc(m.beta_sp),
                ),
            )

    def run(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        integrator: str = "rk4",
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
        stream: Any | None = None,
        initial_p: np.ndarray | None = None,
        initial_u: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        s_solid: int | None = None,
        s_fluid: int | None = None,
        phased_fluid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        import cupy as cp

        if integrator not in ("rk4", "rkl2_split"):
            raise ValueError(
                f"UnstructuredHexCUDAExecutor3D supports 'rk4' or 'rkl2_split', got {integrator!r}"
            )
        m = self.model
        dt_t = self.dtype
        sc = self._scalar
        is_rkl2 = integrator == "rkl2_split"
        s_s = s_p = 0
        rkl_s = rkl_p = None
        if is_rkl2:
            if s_solid is None or s_fluid is None:
                b = unstructured_hex3d_bounds(m)
                if s_solid is None:
                    s_solid = rkl2_stage_count(dt, b["damping_solid"]) if m.solid_has_damping else 0
                if s_fluid is None:
                    s_fluid = rkl2_stage_count(dt, b["damping_fluid"]) if m.fluid_has_damping else 0
            s_s, s_p = validate_rkl2_stages(
                s_solid,
                s_fluid,
                has_solid_damping=m.solid_has_damping,
                has_fluid_damping=m.fluid_has_damping,
            )
            rkl_s = rkl2_coefficients(s_s) if s_s >= 3 else None
            rkl_p = rkl2_coefficients(s_p) if s_p >= 3 else None

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4, impulse_mode=is_rkl2
        )
        src_stride = int(src_table.shape[2])
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = self._n_sensors
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        nth = 256
        ns, nf = m.n_solid_nodes, m.n_fluid_nodes
        s_grid = ((ns + nth - 1) // nth,)
        f_grid = ((nf + nth - 1) // nth,)
        if_grid = ((m.n_ifaces + nth - 1) // nth,)

        pres_ep_const = 0.0
        pres_ek_const = 0.0
        if record_energy and nf > 0 and m.pres_field is not None:
            pres_ep_const = 0.5 * float(np.sum(m.mass_p * m.pres_field * m.pres_field))
            _, w1_e, D_e = _gll_1d_m11(m.degree)
            kp_pd_e = _apply_uhex_fluid_op_cpu_raw(
                m.f_nodes_gll,
                m.f_conn,
                m.f_cell_inv_rho,
                m.f_gamma,
                m.degree,
                D_e,
                w1_e,
                m.pres_field,
                include_k=True,
                include_d=False,
                beta_sp=0.0,
            )
            pres_ek_const = 0.5 * float(np.sum(m.pres_field * kp_pd_e))

        cpu_vtk = (
            UnstructuredHexCPUExecutor3D(m, precision=self.precision)
            if vtk_writer is not None
            else None
        )
        has_s_nondiag_damp = bool(
            ns > 0
            and (
                np.any(m.s_cell_has_visco != 0)
                or (m.beta_sp > 0.0 and np.any(m.s_cell_sponge != 0) and np.any(m.s_gamma > 0.0))
            )
        )
        has_f_nondiag_damp = bool(
            nf > 0 and m.beta_sp > 0.0 and np.any(m.f_cell_sponge != 0) and np.any(m.f_gamma > 0.0)
        )

        with (
            cp.cuda.Device(self.device_id),
            _synced_stream(cp.cuda.Stream.null if stream is None else stream),
        ):
            d_src = cp.asarray(np.ascontiguousarray(src_table, dtype=dt_t))
            d_ph_nodes = d_ph_weights = d_ph_elem = d_ph_src = None
            ph_n_entries = 0
            ph_n_steps_4 = int(n_steps) * 4
            ph_grid = (1,)
            if phased_fluid is not None and nf > 0:
                ph_nodes_h, ph_weights_h, ph_elem_h, ph_src_h = phased_fluid
                ph_n_entries = len(ph_nodes_h)
                if ph_n_entries > 0:
                    d_ph_nodes = cp.asarray(np.ascontiguousarray(ph_nodes_h, dtype=np.int32))
                    d_ph_weights = cp.asarray(np.ascontiguousarray(ph_weights_h, dtype=dt_t))
                    d_ph_elem = cp.asarray(np.ascontiguousarray(ph_elem_h, dtype=np.int32))
                    d_ph_src = cp.asarray(np.ascontiguousarray(ph_src_h, dtype=dt_t))
                    ph_n_steps_4 = (
                        int(d_ph_src.shape[1])
                        if d_ph_src.ndim == 2
                        else int(d_ph_src.shape[1] * d_ph_src.shape[2])
                    )
                    ph_grid = ((ph_n_entries + nth - 1) // nth,)
            d_pres_g = (
                cp.asarray(np.ascontiguousarray(pres_g_steps[::stride], dtype=dt_t))
                if pres_g_steps is not None
                else None
            )
            d_pres_I = (
                cp.asarray(np.ascontiguousarray(pres_I_steps[::stride], dtype=dt_t))
                if pres_I_steps is not None
                else None
            )

            if ns > 0:
                u1, u2, u3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                if initial_u is not None:
                    u1.set(
                        np.ascontiguousarray(
                            (np.asarray(initial_u[0], dtype=np.float64) / m.inv_sqrt_ms).astype(
                                dt_t
                            )
                            * m.free_u[:, 0].astype(dt_t)
                        )
                    )
                    u2.set(
                        np.ascontiguousarray(
                            (np.asarray(initial_u[1], dtype=np.float64) / m.inv_sqrt_ms).astype(
                                dt_t
                            )
                            * m.free_u[:, 1].astype(dt_t)
                        )
                    )
                    u3.set(
                        np.ascontiguousarray(
                            (np.asarray(initial_u[2], dtype=np.float64) / m.inv_sqrt_ms).astype(
                                dt_t
                            )
                            * m.free_u[:, 2].astype(dt_t)
                        )
                    )
                v1, v2, v3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                tu1, tu2, tu3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                tv1, tv2, tv3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                au1, au2, au3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                av1, av2, av3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                r1, r2, r3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
                a1, a2, a3 = (
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                    cp.zeros(ns, dtype=dt_t),
                )
            else:
                u1 = u2 = u3 = v1 = v2 = v3 = tu1 = tu2 = tu3 = tv1 = tv2 = tv3 = None
                au1 = au2 = au3 = av1 = av2 = av3 = r1 = r2 = r3 = a1 = a2 = a3 = None

            if nf > 0:
                p = cp.zeros(nf, dtype=dt_t)
                if initial_p is not None:
                    p.set(
                        np.ascontiguousarray(
                            (np.asarray(initial_p, dtype=np.float64) / m.inv_sqrt_mp).astype(dt_t)
                            * m.free_p.astype(dt_t)
                        )
                    )
                w = cp.zeros(nf, dtype=dt_t)  # holds z in rkl2_split
                p_int = cp.zeros(nf, dtype=dt_t) if not is_rkl2 else w
                tp, tw = cp.zeros(nf, dtype=dt_t), cp.zeros(nf, dtype=dt_t)
                acc_p, acc_w, acc_I = (
                    cp.zeros(nf, dtype=dt_t),
                    cp.zeros(nf, dtype=dt_t),
                    cp.zeros(nf, dtype=dt_t),
                )
                rp, ap = cp.zeros(nf, dtype=dt_t), cp.zeros(nf, dtype=dt_t)
                d_h0 = None
                if is_rkl2 and initial_p is not None and np.any(initial_p != 0.0):
                    p_ph = cp.asnumpy(p).astype(np.float64) * m.inv_sqrt_mp
                    _, w1, D = _gll_1d_m11(m.degree)
                    dp0 = (
                        _apply_uhex_fluid_op_cpu_raw(
                            m.f_nodes_gll,
                            m.f_conn,
                            m.f_cell_inv_rho,
                            m.f_gamma,
                            m.degree,
                            D,
                            w1,
                            p_ph,
                            include_k=False,
                            include_d=True,
                            beta_sp=m.beta_sp,
                            f_cell_sponge=m.f_cell_sponge,
                        )
                        if has_f_nondiag_damp
                        else np.zeros_like(p_ph)
                    )
                    dd = m.f_rad_diag + m.alpha_sp * m.f_gamma_alpha
                    h0_host = (
                        dp0 * m.inv_sqrt_mp + dd * cp.asnumpy(p).astype(np.float64)
                    ) * m.free_p
                    d_h0 = cp.asarray(h0_host, dtype=dt_t)
            else:
                p = w = p_int = tp = tw = acc_p = acc_w = acc_I = rp = ap = d_h0 = None

            ring_rows = history_ring_rows(
                n_samples, max(1, n_sensors * ncomp) * dt_t.itemsize, max_rows=256
            )
            d_ring = cp.zeros((ring_rows, max(1, n_sensors * ncomp)), dtype=dt_t)
            d_e_ring = (
                cp.zeros((ring_rows, 2), dtype=cp.float64) if (record_energy and nf > 0) else None
            )
            d_step = cp.zeros((1,), dtype=np.int32)
            d_row = cp.zeros((1,), dtype=np.int32)
            d_sidx = cp.zeros((1,), dtype=np.int32)

            dt_half_f = 0.5 * dt

            def _emit_rkl2_s() -> None:
                if rkl_s is None or ns == 0:
                    return
                mu_t1, mu, nu, mu_t, gamma_t = rkl_s
                L0 = (au1, au2, au3)
                bufs = [(tu1, tu2, tu3), (tv1, tv2, tv3), (av1, av2, av3)]
                if has_s_nondiag_damp:
                    self._launch_solid_colors(None, None, None, v1, v2, v3, r1, r2, r3, 1)
                self._k_rkl_s(
                    s_grid,
                    (nth,),
                    (
                        v1,
                        v2,
                        v3,
                        v1,
                        v2,
                        v3,
                        v1,
                        v2,
                        v3,
                        L0[0],
                        L0[1],
                        L0[2],
                        r1,
                        r2,
                        r3,
                        bufs[0][0],
                        bufs[0][1],
                        bufs[0][2],
                        self._d_inv_ms,
                        self._d_free_u,
                        self._d_s_gam_alpha,
                        np.int32(ns),
                        np.int32(1),
                        sc(m.alpha_sp),
                        sc(0.0),
                        sc(0.0),
                        sc(0.0),
                        sc(mu_t1 * dt_half_f),
                        sc(0.0),
                    ),
                )
                ym2 = (v1, v2, v3)
                ym1 = bufs[0]
                ring_b = [bufs[1], bufs[2], bufs[0]]
                for j in range(s_s - 1):
                    yout = (v1, v2, v3) if j == s_s - 2 else ring_b[j % 3]
                    if has_s_nondiag_damp:
                        self._launch_solid_colors(
                            None, None, None, ym1[0], ym1[1], ym1[2], r1, r2, r3, 1
                        )
                    self._k_rkl_s(
                        s_grid,
                        (nth,),
                        (
                            v1,
                            v2,
                            v3,
                            ym1[0],
                            ym1[1],
                            ym1[2],
                            ym2[0],
                            ym2[1],
                            ym2[2],
                            L0[0],
                            L0[1],
                            L0[2],
                            r1,
                            r2,
                            r3,
                            yout[0],
                            yout[1],
                            yout[2],
                            self._d_inv_ms,
                            self._d_free_u,
                            self._d_s_gam_alpha,
                            np.int32(ns),
                            np.int32(0),
                            sc(m.alpha_sp),
                            sc(mu[j]),
                            sc(nu[j]),
                            sc(1.0 - mu[j] - nu[j]),
                            sc(mu_t[j] * dt_half_f),
                            sc(gamma_t[j] * dt_half_f),
                        ),
                    )
                    ym2, ym1 = ym1, yout

            def _emit_rkl2_f() -> None:
                if rkl_p is None or nf == 0:
                    return
                mu_t1, mu, nu, mu_t, gamma_t = rkl_p
                L0, b0, b1, b2 = acc_w, tp, tw, acc_p
                if has_f_nondiag_damp:
                    self._launch_fluid_colors(None, p, rp, 1)
                self._k_rkl_f(
                    f_grid,
                    (nth,),
                    (
                        p,
                        p,
                        p,
                        L0,
                        rp,
                        b0,
                        self._d_inv_mp,
                        self._d_free_p,
                        self._d_f_rad,
                        self._d_f_gam_alpha,
                        np.int32(nf),
                        np.int32(1),
                        sc(m.alpha_sp),
                        sc(0.0),
                        sc(0.0),
                        sc(0.0),
                        sc(mu_t1 * dt_half_f),
                        sc(0.0),
                    ),
                )
                ym2, ym1 = p, b0
                ring_b = [b1, b2, b0]
                for j in range(s_p - 1):
                    yout = p if j == s_p - 2 else ring_b[j % 3]
                    if has_f_nondiag_damp:
                        self._launch_fluid_colors(None, ym1, rp, 1)
                    self._k_rkl_f(
                        f_grid,
                        (nth,),
                        (
                            p,
                            ym1,
                            ym2,
                            L0,
                            rp,
                            yout,
                            self._d_inv_mp,
                            self._d_free_p,
                            self._d_f_rad,
                            self._d_f_gam_alpha,
                            np.int32(nf),
                            np.int32(0),
                            sc(m.alpha_sp),
                            sc(mu[j]),
                            sc(nu[j]),
                            sc(1.0 - mu[j] - nu[j]),
                            sc(mu_t[j] * dt_half_f),
                            sc(gamma_t[j] * dt_half_f),
                        ),
                    )
                    ym2, ym1 = ym1, yout

            def _emit_step(step_offset: int) -> None:
                if is_rkl2:
                    _emit_rkl2_s()
                    _emit_rkl2_f()
                s_mode = 0 if is_rkl2 else (2 if has_s_nondiag_damp else 0)
                f_mode = 0 if is_rkl2 else (2 if has_f_nondiag_damp else 0)
                for stg in range(4):
                    u1i, u2i, u3i = (u1, u2, u3) if stg == 0 else (tu1, tu2, tu3)
                    v1i, v2i, v3i = (v1, v2, v3) if stg == 0 else (tv1, tv2, tv3)
                    pi, wi = (p, w) if stg == 0 else (tp, tw)
                    if ns > 0:
                        self._launch_solid_colors(u1i, u2i, u3i, v1i, v2i, v3i, r1, r2, r3, s_mode)
                        self._k_s_acc(
                            s_grid,
                            (nth,),
                            (
                                a1,
                                a2,
                                a3,
                                r1,
                                r2,
                                r3,
                                v1i,
                                v2i,
                                v3i,
                                self._d_inv_ms,
                                self._d_free_u,
                                self._d_s_gam_alpha,
                                _null_or_arr(self._d_lu1),
                                _null_or_arr(self._d_lu2),
                                _null_or_arr(self._d_lu3),
                                d_src,
                                d_step,
                                np.int32(step_offset),
                                np.int32(stg),
                                np.int32(src_stride),
                                np.int32(ns),
                                sc(m.alpha_sp),
                                np.int32(0 if is_rkl2 else 1),
                            ),
                        )
                        if m.n_ifaces > 0 and nf > 0:
                            self._k_if_s(
                                if_grid,
                                (nth,),
                                (
                                    a1,
                                    a2,
                                    a3,
                                    pi,
                                    self._d_if_s,
                                    self._d_if_f,
                                    self._d_if_c,
                                    np.int32(m.n_ifaces),
                                ),
                            )
                    if nf > 0:
                        self._launch_fluid_colors(
                            wi if is_rkl2 else pi, None if is_rkl2 else wi, rp, f_mode
                        )
                        self._k_f_acc(
                            f_grid,
                            (nth,),
                            (
                                ap,
                                rp,
                                wi,
                                self._d_inv_mp,
                                self._d_free_p,
                                self._d_f_rad,
                                self._d_f_gam_alpha,
                                _null_or_arr(self._d_lp0),
                                _null_or_arr(self._d_ldp),
                                _null_or_arr(d_h0),
                                d_src,
                                d_step,
                                np.int32(step_offset),
                                np.int32(stg),
                                np.int32(src_stride),
                                np.int32(nf),
                                sc(m.alpha_sp),
                                np.int32(1 if is_rkl2 else 0),
                            ),
                        )
                        if ph_n_entries > 0:
                            self._k_f_phased(
                                ph_grid,
                                (nth,),
                                (
                                    ap,
                                    self._d_free_p,
                                    d_ph_nodes,
                                    d_ph_weights,
                                    d_ph_elem,
                                    d_ph_src,
                                    d_step,
                                    np.int32(step_offset),
                                    np.int32(stg),
                                    np.int32(ph_n_steps_4),
                                    np.int32(ph_n_entries),
                                ),
                            )
                        if m.n_ifaces > 0 and ns > 0:
                            s1c, s2c, s3c = (v1i, v2i, v3i) if is_rkl2 else (a1, a2, a3)
                            self._k_if_f(
                                if_grid,
                                (nth,),
                                (
                                    ap,
                                    s1c,
                                    s2c,
                                    s3c,
                                    self._d_if_s,
                                    self._d_if_f,
                                    self._d_if_c,
                                    np.int32(m.n_ifaces),
                                ),
                            )
                    if ns > 0:
                        self._k_s_rk4(
                            s_grid,
                            (nth,),
                            (
                                u1,
                                u2,
                                u3,
                                v1,
                                v2,
                                v3,
                                v1i,
                                v2i,
                                v3i,
                                a1,
                                a2,
                                a3,
                                tu1,
                                tu2,
                                tu3,
                                tv1,
                                tv2,
                                tv3,
                                au1,
                                au2,
                                au3,
                                av1,
                                av2,
                                av3,
                                self._d_free_u,
                                np.int32(stg),
                                np.int32(ns),
                                sc(dt),
                            ),
                        )
                    if nf > 0:
                        self._k_f_rk4(
                            f_grid,
                            (nth,),
                            (
                                p,
                                w,
                                p_int,
                                pi,
                                wi,
                                ap,
                                tp,
                                tw,
                                acc_p,
                                acc_w,
                                acc_I,
                                self._d_free_p,
                                np.int32(stg),
                                np.int32(nf),
                                sc(dt),
                                np.int32(1 if is_rkl2 else 0),
                            ),
                        )
                if is_rkl2:
                    _emit_rkl2_s()
                    _emit_rkl2_f()

            def _emit_sample() -> None:
                if n_sensors == 0:
                    return
                obs = m.observable
                if obs == "displacement":
                    f1, f2, f3, inv_m, om, ph = u1, u2, u3, self._d_inv_ms, 0, None
                elif obs == "velocity":
                    f1, f2, f3, inv_m, om, ph = v1, v2, v3, self._d_inv_ms, 0, None
                elif obs == "pressure":
                    f1, f2, f3, inv_m, om, ph = p, None, None, self._d_inv_mp, 1, d_pres_g
                else:
                    f1, f2, f3, inv_m, om, ph = p_int, None, None, self._d_inv_mp, 2, d_pres_I
                self._k_sample(
                    ((n_sensors + 127) // 128,),
                    (128,),
                    (
                        _null_or_arr(f1),
                        _null_or_arr(f2),
                        _null_or_arr(f3),
                        inv_m,
                        self._d_sn,
                        self._d_sw,
                        _null_or_arr(self._d_sdwx),
                        _null_or_arr(self._d_sdwy),
                        _null_or_arr(self._d_sdwz),
                        _null_or_arr(self._d_spv),
                        _null_or_arr(self._d_spgx),
                        _null_or_arr(self._d_spgy),
                        _null_or_arr(self._d_spgz),
                        _null_or_arr(ph),
                        d_ring,
                        d_row,
                        d_sidx,
                        np.int32(n_sensors),
                        np.int32(om),
                    ),
                )

            def _record_fluid_energy_gpu(r_slot: int, gk: float, Ik: float) -> None:
                assert d_e_ring is not None and p is not None and p_int is not None
                assert rp is not None and tp is not None and self._d_inv_mp is not None
                p64 = p if dt_t == np.float64 else p.astype(cp.float64)
                ep_d = 0.5 * cp.dot(p64, p64)
                if pres_ep_const != 0.0 and gk != 0.0:
                    ep_d = ep_d + (gk * gk * pres_ep_const)
                self._launch_fluid_colors(p_int, None, rp, 0)
                cp.multiply(p_int, self._d_inv_mp, out=tp)
                tp64 = tp if dt_t == np.float64 else tp.astype(cp.float64)
                rp64 = rp if dt_t == np.float64 else rp.astype(cp.float64)
                ek_d = 0.5 * cp.dot(tp64, rp64)
                rp.fill(0)
                if Ik != 0.0 and m.pres_field is not None:
                    if self._d_lp0 is not None:
                        pi64 = p_int if dt_t == np.float64 else p_int.astype(cp.float64)
                        lp064 = (
                            self._d_lp0 if dt_t == np.float64 else self._d_lp0.astype(cp.float64)
                        )
                        ek_d = ek_d - Ik * cp.dot(pi64, lp064)
                    if pres_ek_const != 0.0:
                        ek_d = ek_d + (Ik * Ik * pres_ek_const)
                d_e_ring[r_slot, 0] = ep_d
                d_e_ring[r_slot, 1] = ek_d

            sample_cursor = 0
            ring_fill = 0

            def _flush_ring() -> None:
                nonlocal sample_cursor, ring_fill
                if ring_fill == 0:
                    return
                if n_sensors > 0:
                    h_chunk = cp.asnumpy(d_ring[:ring_fill])
                    if ncomp == 1:
                        histories[0][sample_cursor : sample_cursor + ring_fill] = h_chunk[
                            :, :n_sensors
                        ]
                    else:
                        h3 = h_chunk[:, : 3 * n_sensors].reshape(ring_fill, n_sensors, 3)
                        for c_i in range(3):
                            histories[c_i][sample_cursor : sample_cursor + ring_fill] = h3[
                                :, :, c_i
                            ]
                if d_e_ring is not None:
                    fluid_energy[sample_cursor : sample_cursor + ring_fill] = cp.asnumpy(
                        d_e_ring[:ring_fill]
                    )
                sample_cursor += ring_fill
                ring_fill = 0
                d_row.fill(0)

            _emit_sample()
            self._k_bump(
                (1,), (1,), (np.uint64(0), np.int32(0), d_row, np.int32(1), d_sidx, np.int32(1))
            )
            g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
            I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
            if d_e_ring is not None:
                _record_fluid_energy_gpu(0, g0, I0)
            ring_fill = 1
            _flush_ring()

            if cpu_vtk is not None:
                cpu_vtk._emit_vtk(
                    vtk_writer,
                    0,
                    dt,
                    g0,
                    cp.asnumpy(u1) if u1 is not None else None,
                    cp.asnumpy(u2) if u2 is not None else None,
                    cp.asnumpy(u3) if u3 is not None else None,
                    cp.asnumpy(v1) if v1 is not None else None,
                    cp.asnumpy(v2) if v2 is not None else None,
                    cp.asnumpy(v3) if v3 is not None else None,
                    cp.asnumpy(p) if p is not None else None,
                )

            save_every_use = max(1, int(save_every))
            rep = report_every if report_every is not None else max(1, n_steps // 10)
            stride_graph = None
            self.used_cuda_graphs = False
            self._last_fallbacks = []
            can_graph = (
                self.cuda_graphs_requested
                and n_steps >= stride
                and (vtk_writer is None or save_every_use % stride == 0)
            )
            if can_graph:
                n_s_col = sum(1 for d_c in self._d_s_colors if int(d_c.size) > 0) if ns > 0 else 0
                n_f_col = sum(1 for d_c in self._d_f_colors if int(d_c.size) > 0) if nf > 0 else 0
                step_nodes = _estimate_uhex_step_graph_nodes(
                    ns=ns,
                    nf=nf,
                    n_s_col=n_s_col,
                    n_f_col=n_f_col,
                    n_ifaces=m.n_ifaces,
                    ph_n_entries=ph_n_entries,
                    is_rkl2=is_rkl2,
                    s_s=s_s if rkl_s is not None else 0,
                    s_p=s_p if rkl_p is not None else 0,
                    has_s_nondiag_damp=has_s_nondiag_damp,
                    has_f_nondiag_damp=has_f_nondiag_damp,
                )

                def _emit_run_graph() -> None:
                    for off_s in range(stride):
                        _emit_step(off_s)
                    _emit_sample()
                    self._k_bump(
                        (1,),
                        (1,),
                        (d_step, np.int32(stride), d_row, np.int32(1), d_sidx, np.int32(1)),
                    )

                stride_graph = self._capture_graph(cp, stride * step_nodes + 4, _emit_run_graph)

            cp.cuda.get_current_stream().synchronize()
            t_loop = pytime.perf_counter()
            step = 0
            next_rep = rep
            while step < n_steps:
                if stride_graph is not None and (n_steps - step) >= stride:
                    stride_graph.launch()
                    step += stride
                    if d_e_ring is not None:
                        gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                        Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                        _record_fluid_energy_gpu(ring_fill, gk, Ik)
                    ring_fill += 1
                    if ring_fill == ring_rows:
                        _flush_ring()
                else:
                    _emit_step(0)
                    self._k_bump(
                        (1,),
                        (1,),
                        (d_step, np.int32(1), np.uint64(0), np.int32(0), np.uint64(0), np.int32(0)),
                    )
                    step += 1
                    if step % stride == 0:
                        _emit_sample()
                        self._k_bump(
                            (1,),
                            (1,),
                            (np.uint64(0), np.int32(0), d_row, np.int32(1), d_sidx, np.int32(1)),
                        )
                        if d_e_ring is not None:
                            gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                            Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                            _record_fluid_energy_gpu(ring_fill, gk, Ik)
                        ring_fill += 1
                        if ring_fill == ring_rows:
                            _flush_ring()
                need_vtk = cpu_vtk is not None and (step % save_every_use == 0 or step == n_steps)
                need_rep = step >= next_rep or step == n_steps
                if need_rep or need_vtk:
                    if need_rep:
                        while next_rep <= step:
                            next_rep += rep
                    if not check_arrays_finite_gpu(u1, u2, u3, v1, v2, v3, p, w):
                        raise NonFiniteStateError(
                            f"Non-finite 3D CUDA uhex state at step {step}/{n_steps}"
                        )
                if need_vtk and cpu_vtk is not None:
                    gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                    cpu_vtk._emit_vtk(
                        vtk_writer,
                        step,
                        dt,
                        gk,
                        cp.asnumpy(u1) if u1 is not None else None,
                        cp.asnumpy(u2) if u2 is not None else None,
                        cp.asnumpy(u3) if u3 is not None else None,
                        cp.asnumpy(v1) if v1 is not None else None,
                        cp.asnumpy(v2) if v2 is not None else None,
                        cp.asnumpy(v3) if v3 is not None else None,
                        cp.asnumpy(p) if p is not None else None,
                    )
                if need_rep and log_func is not None:
                    elapsed = pytime.perf_counter() - t_loop
                    log_func(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                        f"elapsed {elapsed:.1f}s"
                    )

            _flush_ring()
            cp.cuda.get_current_stream().synchronize()
            loop_seconds = pytime.perf_counter() - t_loop

        return times, histories, fluid_energy, loop_seconds
