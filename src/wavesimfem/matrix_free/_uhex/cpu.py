"""Pure-NumPy CPU executor for curved unstructured 3D GLL hexahedra (Q1-Q4)."""

from __future__ import annotations

import math
import time as pytime
from collections.abc import Callable
from typing import Any, cast

import numpy as np

from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu.graphs import validate_rkl2_stages
from wavesimfem.matrix_free._uhex.mesh import (
    _apply_uhex_fluid_op_cpu_raw,
    _apply_uhex_solid_op_cpu,
    _gll_1d_m11,
)
from wavesimfem.matrix_free._uhex.model import (
    UnstructuredHexModel3D,
    unstructured_hex3d_bounds,
)
from wavesimfem.matrix_free.model import _normalize_precision, _precompute_source_table
from wavesimfem.numerics import rkl2_coefficients, rkl2_stage_count
from wavesimfem.storage import HistoryStore


def _validate_uhex_run_args(
    dt: float,
    n_steps: int,
    stride: int,
    initial_u: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    initial_p: np.ndarray | None,
    m: UnstructuredHexModel3D,
    dt_t: np.dtype[Any],
) -> tuple[float, int, int, tuple[np.ndarray, np.ndarray, np.ndarray] | None, np.ndarray | None]:
    """Validate run scalars and pre-scale/check optional initial states against target dtype."""
    if isinstance(dt, (bool, np.bool_)) or not math.isfinite(float(dt)) or float(dt) <= 0.0:
        raise ValueError(f"dt must be finite and positive, got {dt!r}")
    if isinstance(n_steps, (bool, np.bool_)) or int(n_steps) < 0:
        raise ValueError(f"n_steps must be an integer >= 0, got {n_steps!r}")
    if isinstance(stride, (bool, np.bool_)) or int(stride) < 1:
        raise ValueError(f"stride must be an integer >= 1, got {stride!r}")

    limit = float(np.finfo(dt_t).max)
    scaled_u: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if initial_u is not None and m.n_solid_nodes > 0:
        if len(initial_u) != 3:
            raise ValueError(f"initial_u must be a 3-tuple of arrays, got length {len(initial_u)}")
        comps: list[np.ndarray] = []
        for idx, comp in enumerate(initial_u):
            arr = np.asarray(comp, dtype=np.float64)
            if arr.shape != (m.n_solid_nodes,):
                raise ValueError(
                    f"initial_u[{idx}] shape {arr.shape} does not match "
                    f"n_solid_nodes ({m.n_solid_nodes},)"
                )
            if not np.isfinite(arr).all():
                raise NonFiniteStateError(f"initial_u[{idx}] contains non-finite values")
            scaled64 = (arr / m.inv_sqrt_ms) * m.free_u[:, idx]
            if not np.isfinite(scaled64).all() or float(np.max(np.abs(scaled64))) > limit:
                raise NonFiniteStateError(f"initial_u[{idx}] overflows target dtype {dt_t}")
            comps.append(np.ascontiguousarray(scaled64, dtype=dt_t))
        scaled_u = (comps[0], comps[1], comps[2])

    scaled_p: np.ndarray | None = None
    if initial_p is not None and m.n_fluid_nodes > 0:
        arr_p = np.asarray(initial_p, dtype=np.float64)
        if arr_p.shape != (m.n_fluid_nodes,):
            raise ValueError(
                f"initial_p shape {arr_p.shape} does not match n_fluid_nodes ({m.n_fluid_nodes},)"
            )
        if not np.isfinite(arr_p).all():
            raise NonFiniteStateError("initial_p contains non-finite values")
        scaled64_p = (arr_p / m.inv_sqrt_mp) * m.free_p
        if not np.isfinite(scaled64_p).all() or float(np.max(np.abs(scaled64_p))) > limit:
            raise NonFiniteStateError(f"initial_p overflows target dtype {dt_t}")
        scaled_p = np.ascontiguousarray(scaled64_p, dtype=dt_t)

    return float(dt), int(n_steps), int(stride), scaled_u, scaled_p


# ---------------------------------------------------------------------------
# Vectorized NumPy CPU Executor
# ---------------------------------------------------------------------------
class UnstructuredHexCPUExecutor3D:
    """Pure-NumPy CPU executor for curved unstructured 3D GLL hexahedra (``Q1-Q4``)."""

    def __init__(self, model: UnstructuredHexModel3D, precision: str = "double") -> None:
        self.model = model
        prec = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
        self.precision = prec
        self.engine_name = "matrix_free_uhex_cpu_3d"
        self.used_cuda_graphs = False
        self._last_fallbacks: list[str] = []
        _, self._w1, self._D = _gll_1d_m11(model.degree)
        dt_t = self.dtype
        # Precompute invariant flags & cast arrays once instead of allocating every RK4/RKL2 stage.
        self._has_s_nondiag = bool(
            model.n_solid_nodes > 0
            and (
                np.any(model.s_cell_has_visco != 0)
                or (
                    model.beta_sp > 0.0
                    and np.any(model.s_cell_sponge != 0)
                    and np.any(model.s_gamma > 0.0)
                )
            )
        )
        self._has_f_nondiag = bool(
            model.n_fluid_nodes > 0
            and model.beta_sp > 0.0
            and np.any(model.f_cell_sponge != 0)
            and np.any(model.f_gamma > 0.0)
        )
        self._free_u64 = (
            model.free_u.astype(np.float64) if model.n_solid_nodes > 0 else np.empty((0, 3))
        )
        self._free_u_t = (
            model.free_u.astype(dt_t) if model.n_solid_nodes > 0 else np.empty((0, 3), dtype=dt_t)
        )
        self._free_p64 = model.free_p.astype(np.float64) if model.n_fluid_nodes > 0 else np.empty(0)
        self._free_p_t = (
            model.free_p.astype(dt_t) if model.n_fluid_nodes > 0 else np.empty(0, dtype=dt_t)
        )
        self._s_alpha_t: np.ndarray | None = (
            (model.alpha_sp * model.s_gamma_alpha).astype(dt_t)
            if (
                model.n_solid_nodes > 0
                and model.alpha_sp > 0.0
                and np.any(model.s_gamma_alpha > 0.0)
            )
            else None
        )
        if model.n_fluid_nodes > 0:
            f_dd = model.f_rad_diag.copy()
            if model.alpha_sp > 0.0:
                f_dd += model.alpha_sp * model.f_gamma_alpha
            self._f_ddiag_t: np.ndarray | None = f_dd.astype(dt_t) if np.any(f_dd > 0.0) else None
        else:
            self._f_ddiag_t = None
        self._iface_c_t: np.ndarray | None = (
            model.iface_c.astype(dt_t) if model.n_ifaces > 0 else None
        )
        self._lu1_t = model.load_u1.astype(dt_t) if model.load_u1 is not None else None
        self._lu2_t = model.load_u2.astype(dt_t) if model.load_u2 is not None else None
        self._lu3_t = model.load_u3.astype(dt_t) if model.load_u3 is not None else None
        self._lp0_t = model.load_p0.astype(dt_t) if model.load_p0 is not None else None
        self._ldp_t = model.load_dp.astype(dt_t) if model.load_dp is not None else None

    def _stage_rhs(
        self,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        u3: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        v3: np.ndarray | None,
        p: np.ndarray | None,
        w: np.ndarray | None,
        s_row: np.ndarray,
        *,
        ph_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
        ph_t_idx: int = 0,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        m = self.model
        dt_t = self.dtype
        a1 = a2 = a3 = ap = None
        if m.n_solid_nodes > 0:
            assert u1 is not None and u2 is not None and u3 is not None
            assert v1 is not None and v2 is not None and v3 is not None
            inv_s = m.inv_sqrt_ms
            fm = self._free_u64
            u1_p = u1.astype(np.float64) * fm[:, 0] * inv_s
            u2_p = u2.astype(np.float64) * fm[:, 1] * inv_s
            u3_p = u3.astype(np.float64) * fm[:, 2] * inv_s
            r1, r2, r3 = _apply_uhex_solid_op_cpu(
                m, u1_p, u2_p, u3_p, include_k=True, include_d=False
            )
            if self._has_s_nondiag:
                v1_p = v1.astype(np.float64) * fm[:, 0] * inv_s
                v2_p = v2.astype(np.float64) * fm[:, 1] * inv_s
                v3_p = v3.astype(np.float64) * fm[:, 2] * inv_s
                d1, d2, d3 = _apply_uhex_solid_op_cpu(
                    m, v1_p, v2_p, v3_p, include_k=False, include_d=True
                )
                r1 += d1
                r2 += d2
                r3 += d3
            a1 = (-r1 * inv_s).astype(dt_t)
            a2 = (-r2 * inv_s).astype(dt_t)
            a3 = (-r3 * inv_s).astype(dt_t)
            if self._s_alpha_t is not None:
                a1 -= self._s_alpha_t * v1
                a2 -= self._s_alpha_t * v2
                a3 -= self._s_alpha_t * v3
            if self._iface_c_t is not None and p is not None:
                pf = p[m.iface_f_nodes]
                np.add.at(a1, m.iface_s_nodes, -self._iface_c_t[:, 0] * pf)
                np.add.at(a2, m.iface_s_nodes, -self._iface_c_t[:, 1] * pf)
                np.add.at(a3, m.iface_s_nodes, -self._iface_c_t[:, 2] * pf)
            sf = dt_t.type(s_row[0])
            if sf != 0.0:
                if self._lu1_t is not None:
                    a1 += sf * self._lu1_t
                if self._lu2_t is not None:
                    a2 += sf * self._lu2_t
                if self._lu3_t is not None:
                    a3 += sf * self._lu3_t
            if m.has_s_dir:
                a1 *= self._free_u_t[:, 0]
                a2 *= self._free_u_t[:, 1]
                a3 *= self._free_u_t[:, 2]

        if m.n_fluid_nodes > 0:
            assert p is not None and w is not None
            inv_p = m.inv_sqrt_mp
            fp = self._free_p64
            p_p = p.astype(np.float64) * fp * inv_p
            rp = _apply_uhex_fluid_op_cpu_raw(
                m.f_nodes_gll,
                m.f_conn,
                m.f_cell_inv_rho,
                m.f_gamma,
                m.degree,
                self._D,
                self._w1,
                p_p,
                include_k=True,
                include_d=False,
                beta_sp=m.beta_sp,
            )
            if self._has_f_nondiag:
                w_p = w.astype(np.float64) * fp * inv_p
                rp += _apply_uhex_fluid_op_cpu_raw(
                    m.f_nodes_gll,
                    m.f_conn,
                    m.f_cell_inv_rho,
                    m.f_gamma,
                    m.degree,
                    self._D,
                    self._w1,
                    w_p,
                    include_k=False,
                    include_d=True,
                    beta_sp=m.beta_sp,
                    f_cell_sponge=m.f_cell_sponge,
                )
            ap = (-rp * inv_p).astype(dt_t)
            if self._f_ddiag_t is not None:
                ap -= self._f_ddiag_t * w
            if self._iface_c_t is not None and a1 is not None and a2 is not None and a3 is not None:
                c_dot_a = (
                    self._iface_c_t[:, 0] * a1[m.iface_s_nodes]
                    + self._iface_c_t[:, 1] * a2[m.iface_s_nodes]
                    + self._iface_c_t[:, 2] * a3[m.iface_s_nodes]
                )
                np.add.at(ap, m.iface_f_nodes, c_dot_a)
            s0 = dt_t.type(s_row[0])
            if self._lp0_t is not None and s0 != 0.0:
                ap += s0 * self._lp0_t
            if len(s_row) > 1 and self._ldp_t is not None:
                s1 = dt_t.type(s_row[1])
                if s1 != 0.0:
                    ap += s1 * self._ldp_t
            if ph_data is not None:
                ph_nodes, ph_weights, ph_elem, ph_src = ph_data
                np.add.at(ap, ph_nodes, ph_src[ph_elem, ph_t_idx] * ph_weights)
            if m.has_f_dir:
                ap *= self._free_p_t
        return a1, a2, a3, ap

    def sample_sensors(
        self,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        u3: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        v3: np.ndarray | None,
        p: np.ndarray | None,
        p_int: np.ndarray | None,
        pres_g: float,
        pres_I: float,
    ) -> list[np.ndarray]:
        m = self.model
        dt = self.dtype
        n_s = len(m.sensor_coords)
        ncomp = 1 if m.observable == "pressure" else 3
        if n_s == 0:
            return [np.empty(0, dtype=dt) for _ in range(ncomp)]
        sn = m.sens_nodes
        sw = m.sens_w.astype(dt)
        if m.observable in ("displacement", "velocity"):
            f1, f2, f3 = (u1, u2, u3) if m.observable == "displacement" else (v1, v2, v3)
            assert f1 is not None and f2 is not None and f3 is not None
            inv_s = m.inv_sqrt_ms.astype(dt)
            w_eff = sw * inv_s[sn]
            return [
                np.sum(w_eff * f1[sn], axis=1),
                np.sum(w_eff * f2[sn], axis=1),
                np.sum(w_eff * f3[sn], axis=1),
            ]
        if m.observable == "pressure":
            assert p is not None
            inv_p = m.inv_sqrt_mp.astype(dt)
            out = np.sum((sw * inv_p[sn]) * p[sn], axis=1)
            if m.sens_pres_val is not None and pres_g != 0.0:
                out += dt.type(pres_g) * m.sens_pres_val.astype(dt)
            return [out]
        assert p_int is not None
        assert m.sens_dwx is not None and m.sens_dwy is not None and m.sens_dwz is not None
        inv_p = m.inv_sqrt_mp.astype(dt)
        pv = p_int[sn] * inv_p[sn]
        vx = np.sum(m.sens_dwx.astype(dt) * pv, axis=1)
        vy = np.sum(m.sens_dwy.astype(dt) * pv, axis=1)
        vz = np.sum(m.sens_dwz.astype(dt) * pv, axis=1)
        if (
            m.sens_pres_grad_x is not None
            and m.sens_pres_grad_y is not None
            and m.sens_pres_grad_z is not None
            and pres_I != 0.0
        ):
            cI = dt.type(pres_I)
            vx += cI * m.sens_pres_grad_x.astype(dt)
            vy += cI * m.sens_pres_grad_y.astype(dt)
            vz += cI * m.sens_pres_grad_z.astype(dt)
        return [vx, vy, vz]

    def fluid_energy(
        self, p: np.ndarray | None, p_int: np.ndarray | None, pres_g: float, pres_I: float
    ) -> tuple[float, float]:
        m = self.model
        if m.n_fluid_nodes == 0 or p is None or p_int is None:
            return 0.0, 0.0
        p_ph = p.astype(np.float64) * m.inv_sqrt_mp
        I_ph = p_int.astype(np.float64) * m.inv_sqrt_mp
        if m.pres_field is not None:
            if pres_g != 0.0:
                p_ph = p_ph + pres_g * m.pres_field
            if pres_I != 0.0:
                I_ph = I_ph + pres_I * m.pres_field
        ep = 0.5 * float(np.sum(m.mass_p * p_ph * p_ph))
        kI = _apply_uhex_fluid_op_cpu_raw(
            m.f_nodes_gll,
            m.f_conn,
            m.f_cell_inv_rho,
            m.f_gamma,
            m.degree,
            self._D,
            self._w1,
            I_ph,
            include_k=True,
            include_d=False,
            beta_sp=0.0,
        )
        ek = 0.5 * float(np.sum(I_ph * kI))
        return ep, ek

    def total_energy(
        self,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        u3: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        v3: np.ndarray | None,
        p: np.ndarray | None,
        p_int: np.ndarray | None,
        pres_g: float = 0.0,
        pres_I: float = 0.0,
    ) -> float:
        m = self.model
        e_tot = 0.0
        if m.n_solid_nodes > 0 and u1 is not None and v1 is not None:
            assert u2 is not None and u3 is not None and v2 is not None and v3 is not None
            e_tot += 0.5 * float(
                np.sum(v1.astype(np.float64) ** 2)
                + np.sum(v2.astype(np.float64) ** 2)
                + np.sum(v3.astype(np.float64) ** 2)
            )
            inv_s = m.inv_sqrt_ms
            u1_p = u1.astype(np.float64) * inv_s
            u2_p = u2.astype(np.float64) * inv_s
            u3_p = u3.astype(np.float64) * inv_s
            k1, k2, k3 = _apply_uhex_solid_op_cpu(
                m, u1_p, u2_p, u3_p, include_k=True, include_d=False
            )
            e_tot += 0.5 * float(np.sum(u1_p * k1 + u2_p * k2 + u3_p * k3))
        ep, ek = self.fluid_energy(p, p_int, pres_g, pres_I)
        return e_tot + ep + ek

    def _emit_vtk(
        self,
        vtk_writer: Any | None,
        step: int,
        dt: float,
        gk: float,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        u3: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        v3: np.ndarray | None,
        p: np.ndarray | None,
    ) -> None:
        if vtk_writer is None:
            return
        for arr in (u1, u2, u3, v1, v2, v3, p):
            if arr is not None and not np.isfinite(arr).all():
                raise NonFiniteStateError(
                    f"Non-finite 3D uhex state before VTK snapshot at step {step}"
                )
        m = self.model
        u1_p = (
            m.resample_gll_to_equidistant(u1 * m.inv_sqrt_ms, is_solid=True)
            if u1 is not None
            else None
        )
        u2_p = (
            m.resample_gll_to_equidistant(u2 * m.inv_sqrt_ms, is_solid=True)
            if u2 is not None
            else None
        )
        u3_p = (
            m.resample_gll_to_equidistant(u3 * m.inv_sqrt_ms, is_solid=True)
            if u3 is not None
            else None
        )
        v1_p = (
            m.resample_gll_to_equidistant(v1 * m.inv_sqrt_ms, is_solid=True)
            if v1 is not None
            else None
        )
        v2_p = (
            m.resample_gll_to_equidistant(v2 * m.inv_sqrt_ms, is_solid=True)
            if v2 is not None
            else None
        )
        v3_p = (
            m.resample_gll_to_equidistant(v3 * m.inv_sqrt_ms, is_solid=True)
            if v3 is not None
            else None
        )
        if p is not None:
            pp = p * m.inv_sqrt_mp
            if m.pres_field is not None and gk != 0.0:
                pp = pp + gk * m.pres_field
            p_p = m.resample_gll_to_equidistant(pp, is_solid=False)
        else:
            p_p = None
        vtk_writer.write_step(
            step, step * dt, u1=u1_p, u2=u2_p, u3=u3_p, v1=v1_p, v2=v2_p, v3=v3_p, p=p_p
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
        initial_p: np.ndarray | None = None,
        initial_u: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        s_solid: int | None = None,
        s_fluid: int | None = None,
        phased_fluid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        if integrator == "rkl2_split":
            return self._run_rkl2_split(
                dt,
                n_steps,
                stride,
                record_energy=record_energy,
                history_store=history_store,
                report_every=report_every,
                log_func=log_func,
                vtk_writer=vtk_writer,
                save_every=save_every,
                initial_p=initial_p,
                initial_u=initial_u,
                s_solid=s_solid,
                s_fluid=s_fluid,
                phased_fluid=phased_fluid,
            )
        if integrator != "rk4":
            raise ValueError(
                f"UnstructuredHexCPUExecutor3D supports 'rk4' or 'rkl2_split', got {integrator!r}"
            )
        m = self.model
        dt_t = self.dtype
        dt, n_steps, stride, scaled_u, scaled_p = _validate_uhex_run_args(
            dt, n_steps, stride, initial_u, initial_p, m, dt_t
        )
        dt_s = dt_t.type(dt)
        half_dt = dt_t.type(0.5 * dt)
        dt6 = dt_t.type(dt / 6.0)
        two = dt_t.type(2.0)

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4
        )
        ph_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        if phased_fluid is not None and m.n_fluid_nodes > 0:
            ph_nodes_h, ph_weights_h, ph_elem_h, ph_src_h = phased_fluid
            if len(ph_nodes_h) > 0:
                ph_src_arr = np.ascontiguousarray(ph_src_h, dtype=dt_t)
                ph_data = (
                    np.ascontiguousarray(ph_nodes_h, dtype=np.int32),
                    np.ascontiguousarray(ph_weights_h, dtype=dt_t),
                    np.ascontiguousarray(ph_elem_h, dtype=np.int32),
                    ph_src_arr.reshape(ph_src_arr.shape[0], -1),
                )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = len(m.sensor_coords)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        u1 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        u2 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        u3 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        v1 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        v2 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        v3 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        if scaled_u is not None and u1 is not None and u2 is not None and u3 is not None:
            u1[:] = scaled_u[0]
            u2[:] = scaled_u[1]
            u3[:] = scaled_u[2]
        p = np.zeros(m.n_fluid_nodes, dtype=dt_t) if m.n_fluid_nodes > 0 else None
        w = np.zeros(m.n_fluid_nodes, dtype=dt_t) if m.n_fluid_nodes > 0 else None
        p_int = np.zeros(m.n_fluid_nodes, dtype=dt_t) if m.n_fluid_nodes > 0 else None
        if scaled_p is not None and p is not None:
            p[:] = scaled_p

        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        for c_i, val in enumerate(self.sample_sensors(u1, u2, u3, v1, v2, v3, p, p_int, g0, I0)):
            histories[c_i][0] = val
        if record_energy and m.n_fluid_nodes > 0:
            fluid_energy[0] = self.fluid_energy(p, p_int, g0, I0)
        self._emit_vtk(vtk_writer, 0, dt, g0, u1, u2, u3, v1, v2, v3, p)
        save_every_use = max(1, int(save_every))
        rep = max(1, int(report_every)) if report_every is not None else max(1, n_steps // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            st = src_table[step_idx]
            a1_1, a2_1, a3_1, ap_1 = self._stage_rhs(
                u1, u2, u3, v1, v2, v3, p, w, st[0], ph_data=ph_data, ph_t_idx=step_idx * 4 + 0
            )
            if m.n_solid_nodes > 0:
                assert u1 is not None and u2 is not None and u3 is not None
                assert v1 is not None and v2 is not None and v3 is not None
                assert a1_1 is not None and a2_1 is not None and a3_1 is not None
                acc_u1, acc_u2, acc_u3 = v1.copy(), v2.copy(), v3.copy()
                acc_v1, acc_v2, acc_v3 = a1_1.copy(), a2_1.copy(), a3_1.copy()
                tu1, tu2, tu3 = u1 + half_dt * v1, u2 + half_dt * v2, u3 + half_dt * v3
                tv1, tv2, tv3 = v1 + half_dt * a1_1, v2 + half_dt * a2_1, v3 + half_dt * a3_1
            else:
                tu1 = tu2 = tu3 = tv1 = tv2 = tv3 = None
            if m.n_fluid_nodes > 0:
                assert p is not None and w is not None and ap_1 is not None
                acc_p, acc_w, acc_I = w.copy(), ap_1.copy(), p.copy()
                tp, tw = p + half_dt * w, w + half_dt * ap_1
            else:
                tp = tw = None

            a1_2, a2_2, a3_2, ap_2 = self._stage_rhs(
                tu1,
                tu2,
                tu3,
                tv1,
                tv2,
                tv3,
                tp,
                tw,
                st[1],
                ph_data=ph_data,
                ph_t_idx=step_idx * 4 + 1,
            )
            if m.n_solid_nodes > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_2 is not None and a2_2 is not None and a3_2 is not None
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_u3 += two * tv3
                acc_v1 += two * a1_2
                acc_v2 += two * a2_2
                acc_v3 += two * a3_2
                tu1, tu2, tu3 = u1 + half_dt * tv1, u2 + half_dt * tv2, u3 + half_dt * tv3
                tv1, tv2, tv3 = v1 + half_dt * a1_2, v2 + half_dt * a2_2, v3 + half_dt * a3_2
            if m.n_fluid_nodes > 0:
                assert tp is not None and tw is not None and ap_2 is not None
                acc_p += two * tw
                acc_w += two * ap_2
                acc_I += two * tp
                tp, tw = p + half_dt * tw, w + half_dt * ap_2

            a1_3, a2_3, a3_3, ap_3 = self._stage_rhs(
                tu1,
                tu2,
                tu3,
                tv1,
                tv2,
                tv3,
                tp,
                tw,
                st[2],
                ph_data=ph_data,
                ph_t_idx=step_idx * 4 + 2,
            )
            if m.n_solid_nodes > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_3 is not None and a2_3 is not None and a3_3 is not None
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_u3 += two * tv3
                acc_v1 += two * a1_3
                acc_v2 += two * a2_3
                acc_v3 += two * a3_3
                tu1, tu2, tu3 = u1 + dt_s * tv1, u2 + dt_s * tv2, u3 + dt_s * tv3
                tv1, tv2, tv3 = v1 + dt_s * a1_3, v2 + dt_s * a2_3, v3 + dt_s * a3_3
            if m.n_fluid_nodes > 0:
                assert tp is not None and tw is not None and ap_3 is not None
                acc_p += two * tw
                acc_w += two * ap_3
                acc_I += two * tp
                tp, tw = p + dt_s * tw, w + dt_s * ap_3

            a1_4, a2_4, a3_4, ap_4 = self._stage_rhs(
                tu1,
                tu2,
                tu3,
                tv1,
                tv2,
                tv3,
                tp,
                tw,
                st[3],
                ph_data=ph_data,
                ph_t_idx=step_idx * 4 + 3,
            )
            if m.n_solid_nodes > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_4 is not None and a2_4 is not None and a3_4 is not None
                u1 += dt6 * (acc_u1 + tv1)
                u2 += dt6 * (acc_u2 + tv2)
                u3 += dt6 * (acc_u3 + tv3)
                v1 += dt6 * (acc_v1 + a1_4)
                v2 += dt6 * (acc_v2 + a2_4)
                v3 += dt6 * (acc_v3 + a3_4)
            if m.n_fluid_nodes > 0:
                assert p_int is not None and tp is not None and tw is not None and ap_4 is not None
                p += dt6 * (acc_p + tw)
                w += dt6 * (acc_w + ap_4)
                p_int += dt6 * (acc_I + tp)

            step = step_idx + 1
            gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            if step % stride == 0:
                row = step // stride
                Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                for c_i, val in enumerate(
                    self.sample_sensors(u1, u2, u3, v1, v2, v3, p, p_int, gk_step, Ik)
                ):
                    histories[c_i][row] = val
                if record_energy and m.n_fluid_nodes > 0:
                    fluid_energy[row] = self.fluid_energy(p, p_int, gk_step, Ik)
            need_vtk = vtk_writer is not None and (step % save_every_use == 0 or step == n_steps)
            if step % rep == 0 or step == n_steps or need_vtk:
                for arr in (u1, u2, u3, v1, v2, v3, p, w, p_int):
                    if arr is not None and not np.isfinite(arr).all():
                        raise NonFiniteStateError(
                            f"Non-finite 3D uhex state at step {step}/{n_steps}"
                        )
            if need_vtk:
                self._emit_vtk(vtk_writer, step, dt, gk_step, u1, u2, u3, v1, v2, v3, p)
            if log_func is not None and step % rep == 0:
                elapsed = pytime.perf_counter() - t_loop
                log_func(
                    f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                    f"elapsed {elapsed:.1f}s"
                )

        self._last_state = (u1, u2, u3, v1, v2, v3, p, w, p_int)
        return times, histories, fluid_energy, pytime.perf_counter() - t_loop

    def _run_rkl2_split(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        *,
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
        initial_p: np.ndarray | None = None,
        initial_u: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        s_solid: int | None = None,
        s_fluid: int | None = None,
        phased_fluid: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        m = self.model
        dt_t = self.dtype
        dt, n_steps, stride, scaled_u, scaled_p = _validate_uhex_run_args(
            dt, n_steps, stride, initial_u, initial_p, m, dt_t
        )
        dt_s = dt_t.type(dt)
        half_dt = dt_t.type(0.5 * dt)
        dt6 = dt_t.type(dt / 6.0)
        two = dt_t.type(2.0)

        if s_solid is None or s_fluid is None:
            b = unstructured_hex3d_bounds(m)
            if s_solid is None:
                s_solid = rkl2_stage_count(dt, b["damping_solid"]) if m.solid_has_damping else 0
            if s_fluid is None:
                s_fluid = rkl2_stage_count(dt, b["damping_fluid"]) if m.fluid_has_damping else 0
        validate_rkl2_stages(s_solid, s_fluid)
        s_s = int(s_solid) if m.solid_has_damping else 0
        s_p = int(s_fluid) if m.fluid_has_damping else 0
        rkl_s = rkl2_coefficients(s_s) if s_s >= 3 else None
        rkl_p = rkl2_coefficients(s_p) if s_p >= 3 else None

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4, impulse_mode=True
        )
        ph_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        if phased_fluid is not None and m.n_fluid_nodes > 0:
            ph_nodes_h, ph_weights_h, ph_elem_h, ph_src_h = phased_fluid
            if len(ph_nodes_h) > 0:
                ph_src_arr = np.ascontiguousarray(ph_src_h, dtype=dt_t)
                ph_data = (
                    np.ascontiguousarray(ph_nodes_h, dtype=np.int32),
                    np.ascontiguousarray(ph_weights_h, dtype=dt_t),
                    np.ascontiguousarray(ph_elem_h, dtype=np.int32),
                    ph_src_arr.reshape(ph_src_arr.shape[0], -1),
                )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = len(m.sensor_coords)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        u1 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        u2 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        u3 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        v1 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        v2 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        v3 = np.zeros(m.n_solid_nodes, dtype=dt_t) if m.n_solid_nodes > 0 else None
        if scaled_u is not None and u1 is not None and u2 is not None and u3 is not None:
            u1[:] = scaled_u[0]
            u2[:] = scaled_u[1]
            u3[:] = scaled_u[2]
        p = np.zeros(m.n_fluid_nodes, dtype=dt_t) if m.n_fluid_nodes > 0 else None
        z = np.zeros(m.n_fluid_nodes, dtype=dt_t) if m.n_fluid_nodes > 0 else None
        if scaled_p is not None and p is not None:
            p[:] = scaled_p
        h0 = None
        if rkl_p is not None and p is not None and np.any(p != 0.0):
            # H0 = D_p p(0) for exact initial-pressure first-integral conservation
            p_ph = p.astype(np.float64) * m.inv_sqrt_mp
            dp0 = np.zeros_like(p_ph)
            if self._has_f_nondiag:
                dp0 += _apply_uhex_fluid_op_cpu_raw(
                    m.f_nodes_gll,
                    m.f_conn,
                    m.f_cell_inv_rho,
                    m.f_gamma,
                    m.degree,
                    self._D,
                    self._w1,
                    p_ph,
                    include_k=False,
                    include_d=True,
                    beta_sp=m.beta_sp,
                    f_cell_sponge=m.f_cell_sponge,
                )
            d_diag = m.f_rad_diag + m.alpha_sp * m.f_gamma_alpha
            h0 = ((dp0 * m.inv_sqrt_mp + d_diag * p.astype(np.float64)) * m.free_p).astype(dt_t)

        has_s_nondiag_damp = self._has_s_nondiag
        has_f_nondiag_damp = self._has_f_nondiag

        def _damp_solid(
            x1: np.ndarray, x2: np.ndarray, x3: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            inv_s = m.inv_sqrt_ms
            if has_s_nondiag_damp:
                fm = self._free_u64
                d1, d2, d3 = _apply_uhex_solid_op_cpu(
                    m,
                    x1.astype(np.float64) * fm[:, 0] * inv_s,
                    x2.astype(np.float64) * fm[:, 1] * inv_s,
                    x3.astype(np.float64) * fm[:, 2] * inv_s,
                    include_k=False,
                    include_d=True,
                )
                l1 = (-d1 * inv_s).astype(dt_t)
                l2 = (-d2 * inv_s).astype(dt_t)
                l3 = (-d3 * inv_s).astype(dt_t)
            else:
                l1 = np.zeros(m.n_solid_nodes, dtype=dt_t)
                l2 = np.zeros(m.n_solid_nodes, dtype=dt_t)
                l3 = np.zeros(m.n_solid_nodes, dtype=dt_t)
            if self._s_alpha_t is not None:
                l1 -= self._s_alpha_t * x1
                l2 -= self._s_alpha_t * x2
                l3 -= self._s_alpha_t * x3
            if m.has_s_dir:
                l1 *= self._free_u_t[:, 0]
                l2 *= self._free_u_t[:, 1]
                l3 *= self._free_u_t[:, 2]
            return l1, l2, l3

        def _damp_fluid(xp: np.ndarray) -> np.ndarray:
            inv_p = m.inv_sqrt_mp
            if has_f_nondiag_damp:
                fp = self._free_p64
                rp = _apply_uhex_fluid_op_cpu_raw(
                    m.f_nodes_gll,
                    m.f_conn,
                    m.f_cell_inv_rho,
                    m.f_gamma,
                    m.degree,
                    self._D,
                    self._w1,
                    xp.astype(np.float64) * fp * inv_p,
                    include_k=False,
                    include_d=True,
                    beta_sp=m.beta_sp,
                    f_cell_sponge=m.f_cell_sponge,
                )
                lp = (-rp * inv_p).astype(dt_t)
            else:
                lp = np.zeros(m.n_fluid_nodes, dtype=dt_t)
            if self._f_ddiag_t is not None:
                lp -= self._f_ddiag_t * xp
            if m.has_f_dir:
                lp *= self._free_p_t
            return cast(np.ndarray, lp)

        def _rkl2_half_solid(
            x1: np.ndarray | None, x2: np.ndarray | None, x3: np.ndarray | None
        ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            if rkl_s is None or x1 is None or x2 is None or x3 is None:
                return x1, x2, x3
            mu_t1, mu, nu, mu_t, gamma_t = rkl_s
            dt_h = 0.5 * dt
            l1_0, l2_0, l3_0 = _damp_solid(x1, x2, x3)
            ym2 = (x1, x2, x3)
            c1 = dt_t.type(mu_t1 * dt_h)
            ym1 = (x1 + c1 * l1_0, x2 + c1 * l2_0, x3 + c1 * l3_0)
            for j in range(s_s - 1):
                lj1, lj2, lj3 = _damp_solid(ym1[0], ym1[1], ym1[2])
                c_mu = dt_t.type(mu[j])
                c_nu = dt_t.type(nu[j])
                c_0 = dt_t.type(1.0 - mu[j] - nu[j])
                c_mt = dt_t.type(mu_t[j] * dt_h)
                c_gt = dt_t.type(gamma_t[j] * dt_h)
                yn = (
                    c_mu * ym1[0] + c_nu * ym2[0] + c_0 * x1 + c_mt * lj1 + c_gt * l1_0,
                    c_mu * ym1[1] + c_nu * ym2[1] + c_0 * x2 + c_mt * lj2 + c_gt * l2_0,
                    c_mu * ym1[2] + c_nu * ym2[2] + c_0 * x3 + c_mt * lj3 + c_gt * l3_0,
                )
                ym2, ym1 = ym1, yn
            return ym1

        def _rkl2_half_fluid(xp: np.ndarray | None) -> np.ndarray | None:
            if rkl_p is None or xp is None:
                return xp
            mu_t1, mu, nu, mu_t, gamma_t = rkl_p
            dt_h = 0.5 * dt
            l0 = _damp_fluid(xp)
            ym2 = xp
            ym1 = xp + dt_t.type(mu_t1 * dt_h) * l0
            for j in range(s_p - 1):
                lj = _damp_fluid(ym1)
                yn = (
                    dt_t.type(mu[j]) * ym1
                    + dt_t.type(nu[j]) * ym2
                    + dt_t.type(1.0 - mu[j] - nu[j]) * xp
                    + dt_t.type(mu_t[j] * dt_h) * lj
                    + dt_t.type(gamma_t[j] * dt_h) * l0
                )
                ym2, ym1 = ym1, yn
            return cast("np.ndarray | None", ym1)

        def _wave_rhs(
            u1_i: np.ndarray | None,
            u2_i: np.ndarray | None,
            u3_i: np.ndarray | None,
            v1_i: np.ndarray | None,
            v2_i: np.ndarray | None,
            v3_i: np.ndarray | None,
            z_i: np.ndarray | None,
            p_i: np.ndarray | None,
            s_row: np.ndarray,
            ph_t_idx: int = 0,
        ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            a1 = a2 = a3 = dp = None
            if m.n_solid_nodes > 0:
                assert u1_i is not None and u2_i is not None and u3_i is not None
                inv_s = m.inv_sqrt_ms
                fm = self._free_u64
                r1, r2, r3 = _apply_uhex_solid_op_cpu(
                    m,
                    u1_i.astype(np.float64) * fm[:, 0] * inv_s,
                    u2_i.astype(np.float64) * fm[:, 1] * inv_s,
                    u3_i.astype(np.float64) * fm[:, 2] * inv_s,
                    include_k=True,
                    include_d=False,
                )
                a1 = (-r1 * inv_s).astype(dt_t)
                a2 = (-r2 * inv_s).astype(dt_t)
                a3 = (-r3 * inv_s).astype(dt_t)
                if self._iface_c_t is not None and p_i is not None:
                    pf = p_i[m.iface_f_nodes]
                    np.add.at(a1, m.iface_s_nodes, -self._iface_c_t[:, 0] * pf)
                    np.add.at(a2, m.iface_s_nodes, -self._iface_c_t[:, 1] * pf)
                    np.add.at(a3, m.iface_s_nodes, -self._iface_c_t[:, 2] * pf)
                sf = dt_t.type(s_row[0])
                if sf != 0.0:
                    if self._lu1_t is not None:
                        a1 += sf * self._lu1_t
                    if self._lu2_t is not None:
                        a2 += sf * self._lu2_t
                    if self._lu3_t is not None:
                        a3 += sf * self._lu3_t
                if m.has_s_dir:
                    a1 *= self._free_u_t[:, 0]
                    a2 *= self._free_u_t[:, 1]
                    a3 *= self._free_u_t[:, 2]
            if m.n_fluid_nodes > 0:
                assert z_i is not None
                inv_p = m.inv_sqrt_mp
                fp = self._free_p64
                rz = _apply_uhex_fluid_op_cpu_raw(
                    m.f_nodes_gll,
                    m.f_conn,
                    m.f_cell_inv_rho,
                    m.f_gamma,
                    m.degree,
                    self._D,
                    self._w1,
                    z_i.astype(np.float64) * fp * inv_p,
                    include_k=True,
                    include_d=False,
                    beta_sp=0.0,
                )
                dp = (-rz * inv_p).astype(dt_t)
                if (
                    self._iface_c_t is not None
                    and v1_i is not None
                    and v2_i is not None
                    and v3_i is not None
                ):
                    c_dot_v = (
                        self._iface_c_t[:, 0] * v1_i[m.iface_s_nodes]
                        + self._iface_c_t[:, 1] * v2_i[m.iface_s_nodes]
                        + self._iface_c_t[:, 2] * v3_i[m.iface_s_nodes]
                    )
                    np.add.at(dp, m.iface_f_nodes, c_dot_v)
                if h0 is not None:
                    dp += h0
                if len(s_row) >= 2 and self._lp0_t is not None:
                    s_ig = dt_t.type(s_row[1])
                    if s_ig != 0.0:
                        dp += s_ig * self._lp0_t
                if len(s_row) >= 3 and self._ldp_t is not None:
                    s_dp = dt_t.type(s_row[2])
                    if s_dp != 0.0:
                        dp += s_dp * self._ldp_t
                if ph_data is not None:
                    ph_nodes, ph_weights, ph_elem, ph_src = ph_data
                    np.add.at(dp, ph_nodes, ph_src[ph_elem, ph_t_idx] * ph_weights)
                if m.has_f_dir:
                    dp *= self._free_p_t
            return a1, a2, a3, dp

        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        for c_i, val in enumerate(self.sample_sensors(u1, u2, u3, v1, v2, v3, p, z, g0, I0)):
            histories[c_i][0] = val
        if record_energy and m.n_fluid_nodes > 0:
            fluid_energy[0] = self.fluid_energy(p, z, g0, I0)
        self._emit_vtk(vtk_writer, 0, dt, g0, u1, u2, u3, v1, v2, v3, p)
        save_every_use = max(1, int(save_every))
        rep = max(1, int(report_every)) if report_every is not None else max(1, n_steps // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            v1, v2, v3 = _rkl2_half_solid(v1, v2, v3)
            p = _rkl2_half_fluid(p)
            st = src_table[step_idx]
            a1_1, a2_1, a3_1, dp_1 = _wave_rhs(
                u1, u2, u3, v1, v2, v3, z, p, st[0], step_idx * 4 + 0
            )
            if m.n_solid_nodes > 0:
                assert u1 is not None and u2 is not None and u3 is not None
                assert v1 is not None and v2 is not None and v3 is not None
                assert a1_1 is not None and a2_1 is not None and a3_1 is not None
                acc_u1, acc_u2, acc_u3 = v1.copy(), v2.copy(), v3.copy()
                acc_v1, acc_v2, acc_v3 = a1_1.copy(), a2_1.copy(), a3_1.copy()
                tu1, tu2, tu3 = u1 + half_dt * v1, u2 + half_dt * v2, u3 + half_dt * v3
                tv1, tv2, tv3 = v1 + half_dt * a1_1, v2 + half_dt * a2_1, v3 + half_dt * a3_1
            else:
                tu1 = tu2 = tu3 = tv1 = tv2 = tv3 = None
            if m.n_fluid_nodes > 0:
                assert z is not None and p is not None and dp_1 is not None
                acc_z, acc_p = p.copy(), dp_1.copy()
                tz, tp = z + half_dt * p, p + half_dt * dp_1
            else:
                tz = tp = None

            a1_2, a2_2, a3_2, dp_2 = _wave_rhs(
                tu1, tu2, tu3, tv1, tv2, tv3, tz, tp, st[1], step_idx * 4 + 1
            )
            if m.n_solid_nodes > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_2 is not None and a2_2 is not None and a3_2 is not None
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_u3 += two * tv3
                acc_v1 += two * a1_2
                acc_v2 += two * a2_2
                acc_v3 += two * a3_2
                tu1, tu2, tu3 = u1 + half_dt * tv1, u2 + half_dt * tv2, u3 + half_dt * tv3
                tv1, tv2, tv3 = v1 + half_dt * a1_2, v2 + half_dt * a2_2, v3 + half_dt * a3_2
            if m.n_fluid_nodes > 0:
                assert tp is not None and dp_2 is not None
                acc_z += two * tp
                acc_p += two * dp_2
                tz, tp = z + half_dt * tp, p + half_dt * dp_2

            a1_3, a2_3, a3_3, dp_3 = _wave_rhs(
                tu1, tu2, tu3, tv1, tv2, tv3, tz, tp, st[2], step_idx * 4 + 2
            )
            if m.n_solid_nodes > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_3 is not None and a2_3 is not None and a3_3 is not None
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_u3 += two * tv3
                acc_v1 += two * a1_3
                acc_v2 += two * a2_3
                acc_v3 += two * a3_3
                tu1, tu2, tu3 = u1 + dt_s * tv1, u2 + dt_s * tv2, u3 + dt_s * tv3
                tv1, tv2, tv3 = v1 + dt_s * a1_3, v2 + dt_s * a2_3, v3 + dt_s * a3_3
            if m.n_fluid_nodes > 0:
                assert tp is not None and dp_3 is not None
                acc_z += two * tp
                acc_p += two * dp_3
                tz, tp = z + dt_s * tp, p + dt_s * dp_3

            a1_4, a2_4, a3_4, dp_4 = _wave_rhs(
                tu1, tu2, tu3, tv1, tv2, tv3, tz, tp, st[3], step_idx * 4 + 3
            )
            if m.n_solid_nodes > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_4 is not None and a2_4 is not None and a3_4 is not None
                u1 += dt6 * (acc_u1 + tv1)
                u2 += dt6 * (acc_u2 + tv2)
                u3 += dt6 * (acc_u3 + tv3)
                v1 += dt6 * (acc_v1 + a1_4)
                v2 += dt6 * (acc_v2 + a2_4)
                v3 += dt6 * (acc_v3 + a3_4)
            if m.n_fluid_nodes > 0:
                assert tp is not None and dp_4 is not None
                z += dt6 * (acc_z + tp)
                p += dt6 * (acc_p + dp_4)

            v1, v2, v3 = _rkl2_half_solid(v1, v2, v3)
            p = _rkl2_half_fluid(p)

            step = step_idx + 1
            gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            if step % stride == 0:
                row = step // stride
                Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                for c_i, val in enumerate(
                    self.sample_sensors(u1, u2, u3, v1, v2, v3, p, z, gk_step, Ik)
                ):
                    histories[c_i][row] = val
                if record_energy and m.n_fluid_nodes > 0:
                    fluid_energy[row] = self.fluid_energy(p, z, gk_step, Ik)
            need_vtk = vtk_writer is not None and (step % save_every_use == 0 or step == n_steps)
            if step % rep == 0 or step == n_steps or need_vtk:
                for arr in (u1, u2, u3, v1, v2, v3, p, z):
                    if arr is not None and not np.isfinite(arr).all():
                        raise NonFiniteStateError(
                            f"Non-finite 3D uhex RKL2 state at step {step}/{n_steps}"
                        )
            if need_vtk:
                self._emit_vtk(vtk_writer, step, dt, gk_step, u1, u2, u3, v1, v2, v3, p)
            if log_func is not None and step % rep == 0:
                elapsed = pytime.perf_counter() - t_loop
                log_func(
                    f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                    f"elapsed {elapsed:.1f}s"
                )

        self._last_state = (u1, u2, u3, v1, v2, v3, p, None, z)
        return times, histories, fluid_energy, pytime.perf_counter() - t_loop
