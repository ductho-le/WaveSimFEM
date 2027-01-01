"""NumPy CPU executor for the structured Q1-Q5 matrix-free explicit engine."""

from __future__ import annotations

import time as pytime
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu.graphs import validate_rkl2_stages
from wavesimfem.matrix_free.model import (
    StructuredWaveModel,
    _apply_1d_mass_x,
    _apply_fluid_phys_op,
    _apply_solid_phys_op,
    _fluid_cells_contract,
    _mass_cells_contract,
    _normalize_precision,
    _precompute_source_table,
    _ref_1d_basis,
)
from wavesimfem.numerics import rkl2_coefficients, rkl2_stage_count
from wavesimfem.storage import HistoryStore

__all__ = ["MatrixFreeCPUExecutor"]


def _expand_initial_p(m: StructuredWaveModel, initial_p: np.ndarray) -> np.ndarray:
    """Normalize ``initial_p`` (either full ``(Ny_f, Nx)`` grid or ``(n_fluid_dofs,)`` free DOFs)."""
    arr = np.asarray(initial_p, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise NonFiniteStateError("initial_p contains non-finite values (NaN/Inf)")
    if arr.shape == (m.Ny_f, m.Nx) or arr.size == m.Ny_f * m.Nx:
        res: np.ndarray = arr.reshape(m.Ny_f, m.Nx) * m.free_p_mask
        return res
    if arr.size == m.n_fluid_dofs:
        out = np.zeros((m.Ny_f, m.Nx), dtype=np.float64)
        out[m.free_p_mask > 0.5] = arr.ravel()
        return out
    raise ValueError(
        f"initial_p size {arr.size} matches neither full grid ({m.Ny_f * m.Nx}) "
        f"nor free fluid DOFs ({m.n_fluid_dofs})"
    )


def _cast_checked_cpu(
    arr: np.ndarray, dtype: np.dtype[Any], precision: str, label: str
) -> np.ndarray:
    """Validate finiteness before and after casting ``arr`` to ``dtype``."""
    raw = np.asarray(arr)
    if np.issubdtype(raw.dtype, np.floating) and not np.isfinite(raw).all():
        raise NonFiniteStateError(f"Matrix-free {label} contains non-finite values (NaN/Inf)")
    with np.errstate(over="ignore"):
        casted = np.asarray(raw, dtype=dtype)
    if np.issubdtype(casted.dtype, np.floating) and not np.isfinite(casted).all():
        raise ValueError(
            f"Matrix-free {label} exceeds the requested floating-point precision ({precision})"
        )
    return casted


# ---------------------------------------------------------------------------
# Vectorized CPU Matrix-Free Executor (Exact Reference + Fast CPU Backend)
# ---------------------------------------------------------------------------
class MatrixFreeCPUExecutor:
    """Vectorized NumPy matrix-free explicit executor (RK4, CD2, LTS-RK4, RKL2-split; FP64 or FP32)."""

    def __init__(self, model: StructuredWaveModel, precision: str = "double") -> None:
        self.model = model
        prec = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
        self.precision = prec
        self.engine_name = "matrix_free_cpu"
        self.used_cuda_graphs = False
        self._last_fallbacks: list[str] = []

        # Precompute 2D scaling factors & loads in working precision with overflow validation
        self._inv_s = (
            _cast_checked_cpu(
                model.inv_sqrt_wy_s[:, None] * model.inv_sqrt_wx[None, :],
                self.dtype,
                self.precision,
                "solid mass scaling",
            )
            if model.Ny_s > 0
            else None
        )
        self._inv_p = (
            _cast_checked_cpu(
                model.inv_sqrt_wy_p[:, None] * model.inv_sqrt_wx[None, :],
                self.dtype,
                self.precision,
                "fluid mass scaling",
            )
            if model.Ny_f > 0
            else None
        )
        self._free_p = model.free_p_mask.astype(self.dtype) if model.Ny_f > 0 else None
        self._load_u1 = (
            _cast_checked_cpu(model.load_u1, self.dtype, self.precision, "solid load u1")
            if model.load_u1 is not None
            else None
        )
        self._load_u2 = (
            _cast_checked_cpu(model.load_u2, self.dtype, self.precision, "solid load u2")
            if model.load_u2 is not None
            else None
        )
        self._load_p0 = (
            _cast_checked_cpu(model.load_p0, self.dtype, self.precision, "fluid load p0")
            if model.load_p0 is not None
            else None
        )
        self._load_dp = (
            _cast_checked_cpu(model.load_dp, self.dtype, self.precision, "fluid load dp")
            if model.load_dp is not None
            else None
        )

    def _stage_rhs(
        self,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        p: np.ndarray | None,
        w: np.ndarray | None,
        s_row: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Compute energy-scaled accelerations ``(a1, a2, ap)`` for one RK4 stage."""
        m = self.model
        dt_t = self.dtype
        a1 = a2 = ap = None
        au2_phys_ifaces: dict[int, np.ndarray] = {}

        if m.Ny_s > 0:
            assert u1 is not None and u2 is not None and v1 is not None and v2 is not None
            assert self._inv_s is not None
            inv_s = self._inv_s
            u1_ph = (u1 * inv_s).astype(np.float64, copy=False)
            u2_ph = (u2 * inv_s).astype(np.float64, copy=False)
            r1, r2 = _apply_solid_phys_op(m, u1_ph, u2_ph, include_k=True, include_d=False)
            if m.solid_has_damping:
                v1_ph = (v1 * inv_s).astype(np.float64, copy=False)
                v2_ph = (v2 * inv_s).astype(np.float64, copy=False)
                d1, d2 = _apply_solid_phys_op(m, v1_ph, v2_ph, include_k=False, include_d=True)
                r1 += d1
                r2 += d2
            if m.n_ifaces > 0 and p is not None and self._inv_p is not None:
                for _, s_r, f_r, sign in m.interfaces:
                    p_row_ph = (p[f_r] * self._inv_p[f_r]).astype(np.float64, copy=False)
                    r2[s_r] += sign * _apply_1d_mass_x(
                        p_row_ph, m.degree, m.nx, m.hx, quadrature=m.quadrature
                    )
            a1 = (-r1.astype(dt_t, copy=False)) * inv_s
            a2 = (-r2.astype(dt_t, copy=False)) * inv_s
            sf = dt_t.type(s_row[0])
            if sf != 0.0:
                if self._load_u1 is not None:
                    a1 = a1 + sf * self._load_u1
                if self._load_u2 is not None:
                    a2 = a2 + sf * self._load_u2
            for slot, s_r, _, _ in m.interfaces:
                au2_phys_ifaces[slot] = (a2[s_r] * inv_s[s_r]).astype(np.float64, copy=False)

        if m.Ny_f > 0:
            assert (
                p is not None
                and w is not None
                and self._inv_p is not None
                and self._free_p is not None
            )
            inv_p = self._inv_p
            p_ph = (p * inv_p).astype(np.float64, copy=False)
            rp = _apply_fluid_phys_op(m, p_ph, include_k=True, include_d=False)
            if m.fluid_has_damping:
                w_ph = (w * inv_p).astype(np.float64, copy=False)
                rp += _apply_fluid_phys_op(m, w_ph, include_k=False, include_d=True)
            for slot, _, f_r, sign in m.interfaces:
                if slot in au2_phys_ifaces:
                    rp[f_r] -= sign * _apply_1d_mass_x(
                        au2_phys_ifaces[slot], m.degree, m.nx, m.hx, quadrature=m.quadrature
                    )
            ap = ((-rp.astype(dt_t, copy=False)) * inv_p) * self._free_p
            s0 = dt_t.type(s_row[0])
            if self._load_p0 is not None and s0 != 0.0:
                ap = ap + s0 * self._load_p0
            if len(s_row) > 1 and self._load_dp is not None:
                s1 = dt_t.type(s_row[1])
                if s1 != 0.0:
                    ap = ap + s1 * self._load_dp
            ap *= self._free_p

        return a1, a2, ap

    def sample_sensors(
        self,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        p: np.ndarray | None,
        p_int: np.ndarray | None,
        pres_g: float,
        pres_I: float,
    ) -> list[np.ndarray]:
        """Sample configured sensors directly from energy-scaled state arrays."""
        m = self.model
        n_s = len(m.sensor_x)
        ncomp = 1 if m.observable == "pressure" else 2
        if n_s == 0:
            return [np.empty(0, dtype=self.dtype) for _ in range(ncomp)]
        p1 = m.degree + 1
        xb = m.sens_xbase
        yb = m.sens_ybase
        wx = m.sens_wx
        wy = m.sens_wy

        if m.observable in ("displacement", "velocity"):
            f1 = u1 if m.observable == "displacement" else v1
            f2 = u2 if m.observable == "displacement" else v2
            assert f1 is not None and f2 is not None and self._inv_s is not None
            out1 = np.zeros(n_s, dtype=self.dtype)
            out2 = np.zeros(n_s, dtype=self.dtype)
            inv_s = self._inv_s
            for by in range(p1):
                gy = yb + by
                wy_b = wy[:, by]
                for bx in range(p1):
                    gx = xb + bx
                    w_tot = (wy_b * wx[:, bx]).astype(self.dtype) * inv_s[gy, gx]
                    out1 += w_tot * f1[gy, gx]
                    out2 += w_tot * f2[gy, gx]
            return [out1, out2]

        if m.observable == "pressure":
            assert p is not None and self._inv_p is not None
            out_p = np.zeros(n_s, dtype=self.dtype)
            inv_p = self._inv_p
            for by in range(p1):
                gy = yb + by
                wy_b = wy[:, by]
                for bx in range(p1):
                    gx = xb + bx
                    w_tot = (wy_b * wx[:, bx]).astype(self.dtype) * inv_p[gy, gx]
                    out_p += w_tot * p[gy, gx]
            if m.sens_pres_val is not None and pres_g != 0.0:
                out_p += self.dtype.type(pres_g) * m.sens_pres_val.astype(self.dtype)
            return [out_p]

        # particle_velocity = -(1/rho_f) * grad(I)
        assert p_int is not None and self._inv_p is not None
        assert m.sens_dwx is not None and m.sens_dwy is not None
        vx = np.zeros(n_s, dtype=self.dtype)
        vy = np.zeros(n_s, dtype=self.dtype)
        inv_p = self._inv_p
        dwx = m.sens_dwx
        dwy = m.sens_dwy
        for by in range(p1):
            gy = yb + by
            wy_b = wy[:, by]
            dwy_b = dwy[:, by]
            for bx in range(p1):
                gx = xb + bx
                val = p_int[gy, gx] * inv_p[gy, gx]
                vx += (wy_b * dwx[:, bx]).astype(self.dtype) * val
                vy += (dwy_b * wx[:, bx]).astype(self.dtype) * val
        if m.sens_pres_grad_x is not None and m.sens_pres_grad_y is not None and pres_I != 0.0:
            vx += self.dtype.type(pres_I) * m.sens_pres_grad_x.astype(self.dtype)
            vy += self.dtype.type(pres_I) * m.sens_pres_grad_y.astype(self.dtype)
        return [vx, vy]

    def fluid_energy(
        self, p: np.ndarray | None, p_int: np.ndarray | None, pres_g: float, pres_I: float
    ) -> tuple[float, float]:
        """Exact matrix-free consistent fluid energy ``(0.5 p^T M_p p, 0.5 I^T K_p I)``."""
        m = self.model
        if m.Ny_f == 0 or p is None or p_int is None:
            return 0.0, 0.0
        inv_p = m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :]
        p_ph = p.astype(np.float64) * inv_p
        I_ph = p_int.astype(np.float64) * inv_p
        if m.pres_field is not None:
            if pres_g != 0.0:
                p_ph = p_ph + pres_g * m.pres_field
            if pres_I != 0.0:
                I_ph = I_ph + pres_I * m.pres_field

        deg = m.degree
        p1 = deg + 1
        hx = m.hx
        _, _, m1, k1, _ = _ref_1d_basis(deg, m.quadrature)
        ep = 0.0
        ek = 0.0
        for slab in m.fluid_slabs:
            c0, c1 = slab.cell_row_start, slab.cell_row_end
            r0, r1 = slab.node_row_start, slab.node_row_end + 1
            hy = m.f_cell_hy[c0:c1]
            inv_K = m.f_cell_inv_K[c0:c1]
            inv_rho = m.f_cell_inv_rho[c0:c1]

            p_cells = sliding_window_view(p_ph[r0:r1], (p1, p1))[::deg, ::deg]
            mp_cells = _mass_cells_contract(p_cells, m1, m1, inv_K * hx * hy)
            ep += 0.5 * float(np.sum(p_cells * mp_cells))

            I_cells = sliding_window_view(I_ph[r0:r1], (p1, p1))[::deg, ::deg]
            kp_cells = _fluid_cells_contract(I_cells, m1, k1, m1, k1, hx, hy, inv_rho)
            ek += 0.5 * float(np.sum(I_cells * kp_cells))
        return ep, ek

    def _emit_vtk_snapshot(
        self,
        vtk_writer: Any | None,
        step_now: int,
        dt: float,
        gk_val: float,
        u1: np.ndarray | None,
        u2: np.ndarray | None,
        v1: np.ndarray | None,
        v2: np.ndarray | None,
        p: np.ndarray | None,
    ) -> None:
        if vtk_writer is None:
            return
        with np.errstate(over="ignore", invalid="ignore"):
            u1_p = (u1 * self._inv_s) if u1 is not None else None
            u2_p = (u2 * self._inv_s) if u2 is not None else None
            v1_p = (v1 * self._inv_s) if v1 is not None else None
            v2_p = (v2 * self._inv_s) if v2 is not None else None
            if p is not None:
                p_p = p * self._inv_p
                if self.model.pres_field is not None and gk_val != 0.0:
                    p_p = p_p + gk_val * self.model.pres_field
            else:
                p_p = None
        for arr in (u1_p, u2_p, v1_p, v2_p, p_p):
            if arr is not None and not np.isfinite(arr).all():
                raise NonFiniteStateError(
                    f"Non-finite state before VTK snapshot at step {step_now}"
                )
        vtk_writer.write_step(step_now, step_now * dt, u1=u1_p, u2=u2_p, v1=v1_p, v2=v2_p, p=p_p)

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
        s_solid: int | None = None,
        s_fluid: int | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run explicit time integration (``'rk4'``, ``'central_diff'``, or ``'rkl2_split'``) on CPU."""
        if integrator == "central_diff":
            return self._run_central_diff(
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
            )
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
                s_solid=s_solid,
                s_fluid=s_fluid,
            )
        if integrator != "rk4":
            raise ValueError(
                f"Unknown integrator {integrator!r}; choose 'rk4', 'central_diff', or 'rkl2_split'"
            )
        m = self.model
        self.used_cuda_graphs = False
        self._last_fallbacks = []
        dt_t = self.dtype
        dt_s = dt_t.type(dt)
        half_dt = dt_t.type(0.5 * dt)
        dt6 = dt_t.type(dt / 6.0)
        two = dt_t.type(2.0)

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4
        )
        src_table = _cast_checked_cpu(src_table, dt_t, self.precision, "source table")
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 2
        n_sensors = len(m.sensor_x)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        u1 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        u2 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v1 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v2 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        p = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
        if initial_p is not None and p is not None:
            p_phys = _expand_initial_p(m, initial_p)
            p[:] = _cast_checked_cpu(
                p_phys / (m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :]),
                dt_t,
                self.precision,
                "initial_p",
            )
        w = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
        p_int = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None

        # Initial sample t = 0
        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        init_vals = self.sample_sensors(u1, u2, v1, v2, p, p_int, g0, I0)
        for c_i in range(ncomp):
            histories[c_i][0] = init_vals[c_i]
        if record_energy and m.Ny_f > 0:
            fluid_energy[0] = self.fluid_energy(p, p_int, g0, I0)

        self._emit_vtk_snapshot(vtk_writer, 0, dt, g0, u1, u2, v1, v2, p)
        save_every_use = max(1, int(save_every))
        rep = max(1, int(report_every)) if report_every is not None else max(1, n_steps // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            st = src_table[step_idx]
            # Stage 1
            a1_1, a2_1, ap_1 = self._stage_rhs(u1, u2, v1, v2, p, w, st[0])
            if m.Ny_s > 0:
                assert (
                    u1 is not None
                    and u2 is not None
                    and v1 is not None
                    and v2 is not None
                    and a1_1 is not None
                    and a2_1 is not None
                )
                acc_u1 = v1.copy()
                acc_u2 = v2.copy()
                acc_v1 = a1_1.copy()
                acc_v2 = a2_1.copy()
                tu1: np.ndarray | None = u1 + half_dt * v1
                tu2: np.ndarray | None = u2 + half_dt * v2
                tv1: np.ndarray | None = v1 + half_dt * a1_1
                tv2: np.ndarray | None = v2 + half_dt * a2_1
            else:
                tu1 = tu2 = tv1 = tv2 = None
            if m.Ny_f > 0:
                assert p is not None and w is not None and p_int is not None and ap_1 is not None
                acc_p = w.copy()
                acc_w = ap_1.copy()
                acc_I = p.copy()
                tp: np.ndarray | None = p + half_dt * w
                tw: np.ndarray | None = w + half_dt * ap_1
            else:
                tp = tw = None

            # Stage 2
            a1_2, a2_2, ap_2 = self._stage_rhs(tu1, tu2, tv1, tv2, tp, tw, st[1])
            if m.Ny_s > 0:
                assert (
                    u1 is not None
                    and u2 is not None
                    and v1 is not None
                    and v2 is not None
                    and tv1 is not None
                    and tv2 is not None
                    and a1_2 is not None
                    and a2_2 is not None
                )
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_v1 += two * a1_2
                acc_v2 += two * a2_2
                tu1 = u1 + half_dt * tv1
                tu2 = u2 + half_dt * tv2
                tv1 = v1 + half_dt * a1_2
                tv2 = v2 + half_dt * a2_2
            if m.Ny_f > 0:
                assert (
                    p is not None
                    and w is not None
                    and tp is not None
                    and tw is not None
                    and ap_2 is not None
                )
                acc_p += two * tw
                acc_w += two * ap_2
                acc_I += two * tp
                tp = p + half_dt * tw
                tw = w + half_dt * ap_2

            # Stage 3
            a1_3, a2_3, ap_3 = self._stage_rhs(tu1, tu2, tv1, tv2, tp, tw, st[2])
            if m.Ny_s > 0:
                assert (
                    u1 is not None
                    and u2 is not None
                    and v1 is not None
                    and v2 is not None
                    and tv1 is not None
                    and tv2 is not None
                    and a1_3 is not None
                    and a2_3 is not None
                )
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_v1 += two * a1_3
                acc_v2 += two * a2_3
                tu1 = u1 + dt_s * tv1
                tu2 = u2 + dt_s * tv2
                tv1 = v1 + dt_s * a1_3
                tv2 = v2 + dt_s * a2_3
            if m.Ny_f > 0:
                assert (
                    p is not None
                    and w is not None
                    and tp is not None
                    and tw is not None
                    and ap_3 is not None
                )
                acc_p += two * tw
                acc_w += two * ap_3
                acc_I += two * tp
                tp = p + dt_s * tw
                tw = w + dt_s * ap_3

            # Stage 4
            a1_4, a2_4, ap_4 = self._stage_rhs(tu1, tu2, tv1, tv2, tp, tw, st[3])
            if m.Ny_s > 0:
                assert (
                    u1 is not None
                    and u2 is not None
                    and v1 is not None
                    and v2 is not None
                    and tv1 is not None
                    and tv2 is not None
                    and a1_4 is not None
                    and a2_4 is not None
                )
                u1 += dt6 * (acc_u1 + tv1)
                u2 += dt6 * (acc_u2 + tv2)
                v1 += dt6 * (acc_v1 + a1_4)
                v2 += dt6 * (acc_v2 + a2_4)
            if m.Ny_f > 0:
                assert (
                    p is not None
                    and w is not None
                    and p_int is not None
                    and tp is not None
                    and tw is not None
                    and ap_4 is not None
                )
                p += dt6 * (acc_p + tw)
                w += dt6 * (acc_w + ap_4)
                p_int += dt6 * (acc_I + tp)

            step = step_idx + 1
            gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            if step % stride == 0:
                row = step // stride
                Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                vals = self.sample_sensors(u1, u2, v1, v2, p, p_int, gk_step, Ik)
                for c_i in range(ncomp):
                    histories[c_i][row] = vals[c_i]
                if record_energy and m.Ny_f > 0:
                    fluid_energy[row] = self.fluid_energy(p, p_int, gk_step, Ik)

            need_vtk = vtk_writer is not None and (step % save_every_use == 0 or step == n_steps)
            if step % rep == 0 or step == n_steps or need_vtk:
                for arr in (u1, u2, v1, v2, p, w, p_int):
                    if arr is not None and not np.isfinite(arr).all():
                        raise NonFiniteStateError(f"Non-finite state at step {step}/{n_steps}")
            if need_vtk:
                self._emit_vtk_snapshot(vtk_writer, step, dt, gk_step, u1, u2, v1, v2, p)

            if log_func is not None and step % rep == 0:
                elapsed = pytime.perf_counter() - t_loop
                eta = elapsed / step * (n_steps - step)
                log_func(
                    f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                    f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                )

        loop_seconds = pytime.perf_counter() - t_loop
        self._last_U1 = u1
        self._last_U2 = u2
        self._last_V1 = v1
        self._last_V2 = v2
        self._last_P = p
        self._last_W = w
        self._last_P_int = p_int
        return times, histories, fluid_energy, loop_seconds

    def _solid_only_rhs(
        self,
        u1: np.ndarray,
        u2: np.ndarray,
        v1: np.ndarray,
        v2: np.ndarray,
        p: np.ndarray,
        s_row: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
        m = self.model
        dt_t = self.dtype
        assert self._inv_s is not None and self._inv_p is not None
        inv_s = self._inv_s
        u1_ph = (u1 * inv_s).astype(np.float64, copy=False)
        u2_ph = (u2 * inv_s).astype(np.float64, copy=False)
        r1, r2 = _apply_solid_phys_op(m, u1_ph, u2_ph, include_k=True, include_d=False)
        if m.solid_has_damping:
            v1_ph = (v1 * inv_s).astype(np.float64, copy=False)
            v2_ph = (v2 * inv_s).astype(np.float64, copy=False)
            d1, d2 = _apply_solid_phys_op(m, v1_ph, v2_ph, include_k=False, include_d=True)
            r1 += d1
            r2 += d2
        for _, s_r, f_r, sign in m.interfaces:
            p_row_ph = (p[f_r] * self._inv_p[f_r]).astype(np.float64, copy=False)
            r2[s_r] += sign * _apply_1d_mass_x(
                p_row_ph, m.degree, m.nx, m.hx, quadrature=m.quadrature
            )
        a1 = (-r1.astype(dt_t, copy=False)) * inv_s
        a2 = (-r2.astype(dt_t, copy=False)) * inv_s
        sf = dt_t.type(s_row[0])
        if sf != 0.0:
            if self._load_u1 is not None:
                a1 = a1 + sf * self._load_u1
            if self._load_u2 is not None:
                a2 = a2 + sf * self._load_u2
        au2_ifaces = {
            slot: (a2[s_r] * inv_s[s_r]).astype(np.float64, copy=False)
            for slot, s_r, _, _ in m.interfaces
        }
        return a1, a2, au2_ifaces

    def _fluid_only_rhs(
        self,
        p: np.ndarray,
        w: np.ndarray,
        s_row: np.ndarray,
        au2_phys_ifaces: dict[int, np.ndarray],
    ) -> np.ndarray:
        m = self.model
        dt_t = self.dtype
        assert self._inv_p is not None and self._free_p is not None
        inv_p = self._inv_p
        p_ph = (p * inv_p).astype(np.float64, copy=False)
        rp = _apply_fluid_phys_op(m, p_ph, include_k=True, include_d=False)
        if m.fluid_has_damping:
            w_ph = (w * inv_p).astype(np.float64, copy=False)
            rp += _apply_fluid_phys_op(m, w_ph, include_k=False, include_d=True)
        for slot, _, f_r, sign in m.interfaces:
            if slot in au2_phys_ifaces:
                rp[f_r] -= sign * _apply_1d_mass_x(
                    au2_phys_ifaces[slot], m.degree, m.nx, m.hx, quadrature=m.quadrature
                )
        ap: np.ndarray = ((-rp.astype(dt_t, copy=False)) * inv_p) * self._free_p
        s0 = dt_t.type(s_row[0])
        if self._load_p0 is not None and s0 != 0.0:
            ap = ap + s0 * self._load_p0
        if len(s_row) > 1 and self._load_dp is not None:
            s1 = dt_t.type(s_row[1])
            if s1 != 0.0:
                ap = ap + s1 * self._load_dp
        ap *= self._free_p
        return ap

    def run_lts(
        self,
        dt_c: float,
        n_coarse: int,
        stride: int,
        partition: Any,
        *,
        record_energy: bool = True,
        history_store: HistoryStore | None = None,
        report_every: int | None = None,
        log_func: Callable[[str], None] | None = None,
        vtk_writer: Any | None = None,
        save_every: int = 1,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run 2-level horizontal-slab LTS-RK4 on CPU with exact CUDA parity."""
        from wavesimfem.lts import precompute_lts_source_tables

        m = self.model
        p_ratio = int(partition.p)
        dt_f = float(dt_c) / p_ratio
        self.used_cuda_graphs = False
        self._last_fallbacks = []
        dt_t = self.dtype
        two = dt_t.type(2.0)
        three_neg = dt_t.type(-3.0)
        h_c = (dt_t.type(0.5 * dt_c), dt_t.type(0.5 * dt_c), dt_t.type(dt_c), dt_t.type(0.0))
        h_f = (dt_t.type(0.5 * dt_f), dt_t.type(0.5 * dt_f), dt_t.type(dt_f), dt_t.type(0.0))
        dt_c6 = dt_t.type(dt_c / 6.0)
        dt_f6 = dt_t.type(dt_f / 6.0)
        c_st = (0.0, 0.5, 0.5, 1.0)

        src_coarse, src_fine, pres_g_steps, pres_I_steps = precompute_lts_source_tables(
            m.cfg, dt_c, n_coarse, p_ratio, m.field_layout
        )
        src_coarse = _cast_checked_cpu(src_coarse, dt_t, self.precision, "coarse source table")
        src_fine = _cast_checked_cpu(src_fine, dt_t, self.precision, "fine source table")
        n_samples = n_coarse // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt_c)
        ncomp = 1 if m.observable == "pressure" else 2
        n_sensors = len(m.sensor_x)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        u1 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t)
        u2 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t)
        v1 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t)
        v2 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t)
        u1_a = np.zeros_like(u1)
        u2_a = np.zeros_like(u2)
        v1_a = np.zeros_like(v1)
        v2_a = np.zeros_like(v2)
        u1_b = np.zeros_like(u1)
        u2_b = np.zeros_like(u2)
        v1_b = np.zeros_like(v1)
        v2_b = np.zeros_like(v2)
        acc_u1 = np.zeros_like(u1)
        acc_u2 = np.zeros_like(u2)
        acc_v1 = np.zeros_like(v1)
        acc_v2 = np.zeros_like(v2)

        p = np.zeros((m.Ny_f, m.Nx), dtype=dt_t)
        w = np.zeros((m.Ny_f, m.Nx), dtype=dt_t)
        p_int = np.zeros((m.Ny_f, m.Nx), dtype=dt_t)
        p_a = np.zeros_like(p)
        w_a = np.zeros_like(w)
        p_b = np.zeros_like(p)
        w_b = np.zeros_like(w)
        acc_p = np.zeros_like(p)
        acc_w = np.zeros_like(w)
        acc_I = np.zeros_like(p_int)
        assert self._free_p is not None

        n_cuts = len(partition.cuts)
        collar_y0 = [np.zeros((2, m.Nx), dtype=dt_t) for _ in range(n_cuts)]
        collar_y1 = [np.zeros((2, m.Nx), dtype=dt_t) for _ in range(n_cuts)]
        collar_k = [np.zeros((4, 2, m.Nx), dtype=dt_t) for _ in range(n_cuts)]
        collar_c = [np.zeros((3, 2, m.Nx), dtype=dt_t) for _ in range(n_cuts)]

        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        init_vals = self.sample_sensors(u1, u2, v1, v2, p, p_int, g0, I0)
        for c_i in range(ncomp):
            histories[c_i][0] = init_vals[c_i]
        if record_energy:
            fluid_energy[0] = self.fluid_energy(p, p_int, g0, I0)
        self._emit_vtk_snapshot(vtk_writer, 0, dt_c, g0, u1, u2, v1, v2, p)

        save_every_use = max(1, int(save_every))
        rep = max(1, int(report_every)) if report_every is not None else max(1, n_coarse // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_coarse):
            # 1. Save y^n on each collar row
            for ci, cut in enumerate(partition.cuts):
                r_c = cut.collar_row
                collar_y0[ci][0] = p[r_c]
                collar_y0[ci][1] = w[r_c]

            # 2. Four coarse RK4 stages on shrinking H U C slabs
            st_c = src_coarse[step_idx]
            for s_i in range(4):
                if s_i == 0:
                    pin, win, pout, wout = p, w, p_a, w_a
                elif s_i == 1:
                    pin, win, pout, wout = p_a, w_a, p_b, w_b
                elif s_i == 2:
                    pin, win, pout, wout = p_b, w_b, p_a, w_a
                else:
                    pin, win, pout, wout = p_a, w_a, None, None
                ap = self._fluid_only_rhs(pin, win, st_c[s_i], {})
                for ci, cut in enumerate(partition.cuts):
                    r_lo, r_hi = cut.coarse_stage_range(s_i)
                    ws_sl = win[r_lo:r_hi] * self._free_p[r_lo:r_hi]
                    ap_sl = ap[r_lo:r_hi]
                    ps_sl = pin[r_lo:r_hi] * self._free_p[r_lo:r_hi]
                    r_c = cut.collar_row
                    collar_k[ci][s_i, 0] = win[r_c] * self._free_p[r_c]
                    collar_k[ci][s_i, 1] = ap[r_c]
                    if s_i == 0:
                        acc_p[r_lo:r_hi] = ws_sl
                        acc_w[r_lo:r_hi] = ap_sl
                        acc_I[r_lo:r_hi] = ps_sl
                        assert pout is not None and wout is not None
                        pout[r_lo:r_hi] = ps_sl + h_c[0] * ws_sl
                        wout[r_lo:r_hi] = ws_sl + h_c[0] * ap_sl
                    elif s_i < 3:
                        acc_p[r_lo:r_hi] += two * ws_sl
                        acc_w[r_lo:r_hi] += two * ap_sl
                        acc_I[r_lo:r_hi] += two * ps_sl
                        assert pout is not None and wout is not None
                        pout[r_lo:r_hi] = p[r_lo:r_hi] + h_c[s_i] * ws_sl
                        wout[r_lo:r_hi] = w[r_lo:r_hi] + h_c[s_i] * ap_sl
                    else:
                        p[r_lo:r_hi] = (
                            p[r_lo:r_hi] + dt_c6 * (acc_p[r_lo:r_hi] + ws_sl)
                        ) * self._free_p[r_lo:r_hi]
                        w[r_lo:r_hi] = (
                            w[r_lo:r_hi] + dt_c6 * (acc_w[r_lo:r_hi] + ap_sl)
                        ) * self._free_p[r_lo:r_hi]
                        p_int[r_lo:r_hi] = (
                            p_int[r_lo:r_hi] + dt_c6 * (acc_I[r_lo:r_hi] + ps_sl)
                        ) * self._free_p[r_lo:r_hi]

            # 3. Save y^{n+1}|_{dC}, restore y^n|_{dC}, compute cubic collar derivative
            for ci, cut in enumerate(partition.cuts):
                r_c = cut.collar_row
                collar_y1[ci][0] = p[r_c]
                collar_y1[ci][1] = w[r_c]
                p[r_c] = collar_y0[ci][0]
                w[r_c] = collar_y0[ci][1]
                k0, k1, k2, k3 = collar_k[ci][0], collar_k[ci][1], collar_k[ci][2], collar_k[ci][3]
                collar_c[ci][0] = k0
                collar_c[ci][1] = three_neg * k0 + two * (k1 + k2) - k3
                collar_c[ci][2] = two * (k0 - k1 - k2 + k3)

            # 4. p fine RK4 sub-steps on solid + fine fluid ranges + collar polynomial
            st_f_macro = src_fine[step_idx]
            for sub_m in range(p_ratio):
                for s_i in range(4):
                    if s_i == 0:
                        su_in, su_out = (u1, u2, v1, v2), (u1_a, u2_a, v1_a, v2_a)
                        pin, win, pout, wout = p, w, p_a, w_a
                    elif s_i == 1:
                        su_in, su_out = (u1_a, u2_a, v1_a, v2_a), (u1_b, u2_b, v1_b, v2_b)
                        pin, win, pout, wout = p_a, w_a, p_b, w_b
                    elif s_i == 2:
                        su_in, su_out = (u1_b, u2_b, v1_b, v2_b), (u1_a, u2_a, v1_a, v2_a)
                        pin, win, pout, wout = p_b, w_b, p_a, w_a
                    else:
                        su_in, su_out = (u1_a, u2_a, v1_a, v2_a), None
                        pin, win, pout, wout = p_a, w_a, None, None

                    st_f = st_f_macro[sub_m, s_i]
                    a1, a2, au2_ifaces = self._solid_only_rhs(
                        su_in[0], su_in[1], su_in[2], su_in[3], pin, st_f
                    )
                    ap = self._fluid_only_rhs(pin, win, st_f, au2_ifaces)

                    if s_i == 0:
                        acc_u1[:] = su_in[2]
                        acc_u2[:] = su_in[3]
                        acc_v1[:] = a1
                        acc_v2[:] = a2
                        assert su_out is not None
                        su_out[0][:] = su_in[0] + h_f[0] * su_in[2]
                        su_out[1][:] = su_in[1] + h_f[0] * su_in[3]
                        su_out[2][:] = su_in[2] + h_f[0] * a1
                        su_out[3][:] = su_in[3] + h_f[0] * a2
                    elif s_i < 3:
                        acc_u1 += two * su_in[2]
                        acc_u2 += two * su_in[3]
                        acc_v1 += two * a1
                        acc_v2 += two * a2
                        assert su_out is not None
                        su_out[0][:] = u1 + h_f[s_i] * su_in[2]
                        su_out[1][:] = u2 + h_f[s_i] * su_in[3]
                        su_out[2][:] = v1 + h_f[s_i] * a1
                        su_out[3][:] = v2 + h_f[s_i] * a2
                    else:
                        u1 += dt_f6 * (acc_u1 + su_in[2])
                        u2 += dt_f6 * (acc_u2 + su_in[3])
                        v1 += dt_f6 * (acc_v1 + a1)
                        v2 += dt_f6 * (acc_v2 + a2)

                    for f_lo, f_hi in partition.fine_fluid_ranges:
                        ws_sl = win[f_lo:f_hi] * self._free_p[f_lo:f_hi]
                        ap_sl = ap[f_lo:f_hi]
                        ps_sl = pin[f_lo:f_hi] * self._free_p[f_lo:f_hi]
                        if s_i == 0:
                            acc_p[f_lo:f_hi] = ws_sl
                            acc_w[f_lo:f_hi] = ap_sl
                            acc_I[f_lo:f_hi] = ps_sl
                            assert pout is not None and wout is not None
                            pout[f_lo:f_hi] = ps_sl + h_f[0] * ws_sl
                            wout[f_lo:f_hi] = ws_sl + h_f[0] * ap_sl
                        elif s_i < 3:
                            acc_p[f_lo:f_hi] += two * ws_sl
                            acc_w[f_lo:f_hi] += two * ap_sl
                            acc_I[f_lo:f_hi] += two * ps_sl
                            assert pout is not None and wout is not None
                            pout[f_lo:f_hi] = p[f_lo:f_hi] + h_f[s_i] * ws_sl
                            wout[f_lo:f_hi] = w[f_lo:f_hi] + h_f[s_i] * ap_sl
                        else:
                            p[f_lo:f_hi] = (
                                p[f_lo:f_hi] + dt_f6 * (acc_p[f_lo:f_hi] + ws_sl)
                            ) * self._free_p[f_lo:f_hi]
                            w[f_lo:f_hi] = (
                                w[f_lo:f_hi] + dt_f6 * (acc_w[f_lo:f_hi] + ap_sl)
                            ) * self._free_p[f_lo:f_hi]
                            p_int[f_lo:f_hi] = (
                                p_int[f_lo:f_hi] + dt_f6 * (acc_I[f_lo:f_hi] + ps_sl)
                            ) * self._free_p[f_lo:f_hi]

                    sf = dt_t.type((sub_m + c_st[s_i]) / p_ratio)
                    for ci, cut in enumerate(partition.cuts):
                        r_c = cut.collar_row
                        cc = collar_c[ci]
                        kp = cc[0, 0] + sf * (cc[1, 0] + sf * cc[2, 0])
                        kw = cc[0, 1] + sf * (cc[1, 1] + sf * cc[2, 1])
                        if s_i == 0:
                            acc_p[r_c] = kp
                            acc_w[r_c] = kw
                            assert pout is not None and wout is not None
                            pout[r_c] = p[r_c] + h_f[0] * kp
                            wout[r_c] = w[r_c] + h_f[0] * kw
                        elif s_i < 3:
                            acc_p[r_c] += two * kp
                            acc_w[r_c] += two * kw
                            assert pout is not None and wout is not None
                            pout[r_c] = p[r_c] + h_f[s_i] * kp
                            wout[r_c] = w[r_c] + h_f[s_i] * kw
                        else:
                            p[r_c] += dt_f6 * (acc_p[r_c] + kp)
                            w[r_c] += dt_f6 * (acc_w[r_c] + kw)

            # 5. Restore exact y^{n+1}|_{dC} on every collar row
            for ci, cut in enumerate(partition.cuts):
                r_c = cut.collar_row
                p[r_c] = collar_y1[ci][0]
                w[r_c] = collar_y1[ci][1]

            step = step_idx + 1
            gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            if step % stride == 0:
                row = step // stride
                Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                vals = self.sample_sensors(u1, u2, v1, v2, p, p_int, gk_step, Ik)
                for c_i in range(ncomp):
                    histories[c_i][row] = vals[c_i]
                if record_energy:
                    fluid_energy[row] = self.fluid_energy(p, p_int, gk_step, Ik)

            need_vtk = vtk_writer is not None and (step % save_every_use == 0 or step == n_coarse)
            if step % rep == 0 or step == n_coarse or need_vtk:
                for arr in (u1, u2, v1, v2, p, w, p_int):
                    if not np.isfinite(arr).all():
                        raise NonFiniteStateError(
                            f"Non-finite slab LTS state at step {step}/{n_coarse}"
                        )
            if need_vtk:
                self._emit_vtk_snapshot(vtk_writer, step, dt_c, gk_step, u1, u2, v1, v2, p)

            if log_func is not None and step % rep == 0:
                elapsed = pytime.perf_counter() - t_loop
                eta = elapsed / step * (n_coarse - step)
                log_func(
                    f"  [{100.0 * step / n_coarse:5.1f}%]  step {step}/{n_coarse} "
                    f"(LTS p={p_ratio})  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                )

        loop_seconds = pytime.perf_counter() - t_loop
        self._last_U1 = u1
        self._last_U2 = u2
        self._last_V1 = v1
        self._last_V2 = v2
        self._last_P = p
        self._last_W = w
        self._last_P_int = p_int
        return times, histories, fluid_energy, loop_seconds

    def _run_central_diff(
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
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run leapfrog with lagged velocity for damping in central-difference time integration on CPU."""
        m = self.model
        self.used_cuda_graphs = False
        self._last_fallbacks = []
        dt_t = self.dtype
        dt_s = dt_t.type(dt)
        half_dt = dt_t.type(0.5 * dt)
        c15 = dt_t.type(1.5)
        c05 = dt_t.type(-0.5)
        c20 = dt_t.type(2.0)

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=1
        )
        src_table = _cast_checked_cpu(src_table, dt_t, self.precision, "source table")
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 2
        n_sensors = len(m.sensor_x)
        do_energy = bool(record_energy and m.Ny_f > 0)
        need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        u1 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        u2 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v1 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v2 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        need_v_prev = m.Ny_s > 0 and (m.observable == "velocity" or vtk_writer is not None)
        v1_prev = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if need_v_prev else None
        v2_prev = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if need_v_prev else None
        p = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
        if initial_p is not None and p is not None:
            p_phys = _expand_initial_p(m, initial_p)
            p[:] = _cast_checked_cpu(
                p_phys / (m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :]),
                dt_t,
                self.precision,
                "initial_p",
            )
        w = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
        p_int = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if need_p_int else None

        # Initial sample t = 0
        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        init_vals = self.sample_sensors(u1, u2, v1, v2, p, p_int, g0, I0)
        for c_i in range(ncomp):
            histories[c_i][0] = init_vals[c_i]
        if do_energy:
            fluid_energy[0] = self.fluid_energy(p, p_int, g0, I0)

        def _sync_cd_vel(step_now: int) -> tuple[np.ndarray | None, np.ndarray | None]:
            if v1 is None or v2 is None or step_now == 0:
                return v1, v2
            if step_now == 1:
                return c20 * v1, c20 * v2
            assert v1_prev is not None and v2_prev is not None
            return c15 * v1 + c05 * v1_prev, c15 * v2 + c05 * v2_prev

        self._emit_vtk_snapshot(vtk_writer, 0, dt, g0, u1, u2, v1, v2, p)
        save_every_use = max(1, int(save_every))
        rep = max(1, int(report_every)) if report_every is not None else max(1, n_steps // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            dt_v = half_dt if step_idx == 0 else dt_s
            a1, a2, ap = self._stage_rhs(u1, u2, v1, v2, p, w, src_table[step_idx, 0])
            if m.Ny_s > 0:
                assert (
                    u1 is not None
                    and u2 is not None
                    and v1 is not None
                    and v2 is not None
                    and a1 is not None
                    and a2 is not None
                )
                if v1_prev is not None and v2_prev is not None:
                    v1_prev[:] = v1
                    v2_prev[:] = v2
                v1 = v1 + dt_v * a1
                v2 = v2 + dt_v * a2
                u1 = u1 + dt_s * v1
                u2 = u2 + dt_s * v2
            if m.Ny_f > 0:
                assert p is not None and w is not None and ap is not None
                p_old = p
                w = w + dt_v * ap
                p = p_old + dt_s * w
                if p_int is not None:
                    p_int += half_dt * (p_old + p)

            step = step_idx + 1
            gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            if step % stride == 0:
                row = step // stride
                Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                if m.observable == "velocity" and v1 is not None and v2 is not None:
                    if step == 1:
                        sv1, sv2 = c20 * v1, c20 * v2
                    else:
                        assert v1_prev is not None and v2_prev is not None
                        sv1 = c15 * v1 + c05 * v1_prev
                        sv2 = c15 * v2 + c05 * v2_prev
                    vals = self.sample_sensors(u1, u2, sv1, sv2, p, p_int, gk_step, Ik)
                else:
                    vals = self.sample_sensors(u1, u2, v1, v2, p, p_int, gk_step, Ik)
                for c_i in range(ncomp):
                    histories[c_i][row] = vals[c_i]
                if do_energy:
                    fluid_energy[row] = self.fluid_energy(p, p_int, gk_step, Ik)

            need_vtk = vtk_writer is not None and (step % save_every_use == 0 or step == n_steps)
            if step % rep == 0 or step == n_steps or need_vtk:
                for arr in (u1, u2, v1, v2, p, w, p_int):
                    if arr is not None and not np.isfinite(arr).all():
                        raise NonFiniteStateError(f"Non-finite state at step {step}/{n_steps}")
            if need_vtk:
                sv1, sv2 = _sync_cd_vel(step)
                self._emit_vtk_snapshot(vtk_writer, step, dt, gk_step, u1, u2, sv1, sv2, p)

            if log_func is not None and step % rep == 0:
                elapsed = pytime.perf_counter() - t_loop
                eta = elapsed / step * (n_steps - step)
                log_func(
                    f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                    f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                )

        loop_seconds = pytime.perf_counter() - t_loop
        self._last_U1 = u1
        self._last_U2 = u2
        self._last_V1 = v1
        self._last_V2 = v2
        self._last_P = p
        self._last_W = w
        self._last_P_int = p_int
        return times, histories, fluid_energy, loop_seconds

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
        s_solid: int | None = None,
        s_fluid: int | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run Proposition 2 ``Strang(RKL2, Wave-RK4, RKL2)`` on CPU."""
        from wavesimfem.matrix_free.bounds import matrix_free_lanczos_bounds

        m = self.model
        self.used_cuda_graphs = False
        self._last_fallbacks = []
        dt_t = self.dtype
        dt_s = dt_t.type(dt)
        half_dt = dt_t.type(0.5 * dt)
        dt6 = dt_t.type(dt / 6.0)
        two = dt_t.type(2.0)

        if s_solid is None or s_fluid is None:
            bounds = matrix_free_lanczos_bounds(m)
            if s_solid is None:
                s_solid = (
                    rkl2_stage_count(dt, bounds["damping_solid"])
                    if (m.Ny_s > 0 and m.solid_has_damping)
                    else 0
                )
            if s_fluid is None:
                s_fluid = (
                    rkl2_stage_count(dt, bounds["damping_fluid"])
                    if (m.Ny_f > 0 and m.fluid_has_damping)
                    else 0
                )
        s_s, s_p = validate_rkl2_stages(
            s_solid,
            s_fluid,
            has_solid_damping=(m.Ny_s > 0 and m.solid_has_damping),
            has_fluid_damping=(m.Ny_f > 0 and m.fluid_has_damping),
        )

        rkl_s = rkl2_coefficients(s_s) if s_s >= 3 else None
        rkl_p = rkl2_coefficients(s_p) if s_p >= 3 else None
        dt_half_f = 0.5 * float(dt)

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4, impulse_mode=True
        )
        src_table = _cast_checked_cpu(src_table, dt_t, self.precision, "source table")
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 2
        n_sensors = len(m.sensor_x)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        u1 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        u2 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v1 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v2 = np.zeros((m.Ny_s, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        z = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
        p = np.zeros((m.Ny_f, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
        h0: np.ndarray | None = None
        if initial_p is not None and p is not None:
            inv_p_f64 = m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :]
            p_phys = _expand_initial_p(m, initial_p)
            p[:] = _cast_checked_cpu(p_phys / inv_p_f64, dt_t, self.precision, "initial_p")
            if s_p >= 3:
                dp_p0 = _apply_fluid_phys_op(m, p_phys, include_k=False, include_d=True)
                h0_arr = _cast_checked_cpu(
                    dp_p0 * inv_p_f64 * m.free_p_mask, dt_t, self.precision, "initial_p damping"
                )
                if np.any(h0_arr != 0.0):
                    h0 = h0_arr

        def _rkl2_half_solid(
            v1_in: np.ndarray | None, v2_in: np.ndarray | None
        ) -> tuple[np.ndarray | None, np.ndarray | None]:
            if s_s < 3 or v1_in is None or v2_in is None:
                return v1_in, v2_in
            assert rkl_s is not None and self._inv_s is not None
            mu_t1, mu, nu, mu_t, gamma_t = rkl_s
            inv_s = self._inv_s

            def _apply_l(y1: np.ndarray, y2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                y1_ph = (y1 * inv_s).astype(np.float64, copy=False)
                y2_ph = (y2 * inv_s).astype(np.float64, copy=False)
                d1, d2 = _apply_solid_phys_op(m, y1_ph, y2_ph, include_k=False, include_d=True)
                return (-d1.astype(dt_t, copy=False)) * inv_s, (
                    -d2.astype(dt_t, copy=False)
                ) * inv_s

            y1_0, y2_0 = v1_in, v2_in
            l1_0, l2_0 = _apply_l(y1_0, y2_0)
            c1 = dt_t.type(mu_t1 * dt_half_f)
            y1_jm2, y2_jm2 = y1_0, y2_0
            y1_jm1 = y1_0 + c1 * l1_0
            y2_jm1 = y2_0 + c1 * l2_0
            for idx_j in range(s_s - 1):
                l1_c, l2_c = _apply_l(y1_jm1, y2_jm1)
                mj = dt_t.type(mu[idx_j])
                nj = dt_t.type(nu[idx_j])
                cy0 = dt_t.type(1.0 - mu[idx_j] - nu[idx_j])
                cl = dt_t.type(mu_t[idx_j] * dt_half_f)
                cl0 = dt_t.type(gamma_t[idx_j] * dt_half_f)
                y1_j = mj * y1_jm1 + nj * y1_jm2 + cy0 * y1_0 + cl * l1_c + cl0 * l1_0
                y2_j = mj * y2_jm1 + nj * y2_jm2 + cy0 * y2_0 + cl * l2_c + cl0 * l2_0
                y1_jm2, y2_jm2 = y1_jm1, y2_jm1
                y1_jm1, y2_jm1 = y1_j, y2_j
            return y1_jm1, y2_jm1

        def _rkl2_half_fluid(p_in: np.ndarray | None) -> np.ndarray | None:
            if s_p < 3 or p_in is None:
                return p_in
            assert rkl_p is not None and self._inv_p is not None and self._free_p is not None
            mu_t1, mu, nu, mu_t, gamma_t = rkl_p
            inv_p = self._inv_p
            free_p = self._free_p

            def _apply_l(y: np.ndarray) -> np.ndarray:
                y_ph = (y * inv_p).astype(np.float64, copy=False)
                dp = _apply_fluid_phys_op(m, y_ph, include_k=False, include_d=True)
                res: np.ndarray = ((-dp.astype(dt_t, copy=False)) * inv_p) * free_p
                return res

            y0 = p_in
            l0 = _apply_l(y0)
            c1 = dt_t.type(mu_t1 * dt_half_f)
            y_jm2 = y0
            y_jm1: np.ndarray = (y0 + c1 * l0) * free_p
            for idx_j in range(s_p - 1):
                lc = _apply_l(y_jm1)
                mj = dt_t.type(mu[idx_j])
                nj = dt_t.type(nu[idx_j])
                cy0 = dt_t.type(1.0 - mu[idx_j] - nu[idx_j])
                cl = dt_t.type(mu_t[idx_j] * dt_half_f)
                cl0 = dt_t.type(gamma_t[idx_j] * dt_half_f)
                y_j: np.ndarray = (mj * y_jm1 + nj * y_jm2 + cy0 * y0 + cl * lc + cl0 * l0) * free_p
                y_jm2 = y_jm1
                y_jm1 = y_j
            return y_jm1

        def _wave_rhs(
            u1_i: np.ndarray | None,
            u2_i: np.ndarray | None,
            v2_i: np.ndarray | None,
            z_i: np.ndarray | None,
            p_i: np.ndarray | None,
            s_row: np.ndarray,
        ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            a1 = a2 = dp = None
            if m.Ny_s > 0:
                assert u1_i is not None and u2_i is not None and self._inv_s is not None
                inv_s = self._inv_s
                u1_ph = (u1_i * inv_s).astype(np.float64, copy=False)
                u2_ph = (u2_i * inv_s).astype(np.float64, copy=False)
                r1, r2 = _apply_solid_phys_op(m, u1_ph, u2_ph, include_k=True, include_d=False)
                if m.n_ifaces > 0 and p_i is not None and self._inv_p is not None:
                    for _, s_r, f_r, sign in m.interfaces:
                        p_row_ph = (p_i[f_r] * self._inv_p[f_r]).astype(np.float64, copy=False)
                        r2[s_r] += sign * _apply_1d_mass_x(
                            p_row_ph, m.degree, m.nx, m.hx, quadrature=m.quadrature
                        )
                a1 = (-r1.astype(dt_t, copy=False)) * inv_s
                a2 = (-r2.astype(dt_t, copy=False)) * inv_s
                sf = dt_t.type(s_row[0])
                if sf != 0.0:
                    if self._load_u1 is not None:
                        a1 = a1 + sf * self._load_u1
                    if self._load_u2 is not None:
                        a2 = a2 + sf * self._load_u2
            if m.Ny_f > 0:
                assert z_i is not None and self._inv_p is not None and self._free_p is not None
                inv_p = self._inv_p
                z_ph = (z_i * inv_p).astype(np.float64, copy=False)
                rz = _apply_fluid_phys_op(m, z_ph, include_k=True, include_d=False)
                if m.n_ifaces > 0 and v2_i is not None and self._inv_s is not None:
                    for _, s_r, f_r, sign in m.interfaces:
                        v2_row_ph = (v2_i[s_r] * self._inv_s[s_r]).astype(np.float64, copy=False)
                        rz[f_r] -= sign * _apply_1d_mass_x(
                            v2_row_ph, m.degree, m.nx, m.hx, quadrature=m.quadrature
                        )
                dp = ((-rz.astype(dt_t, copy=False)) * inv_p) * self._free_p
                if h0 is not None:
                    dp = dp + h0
                if len(s_row) >= 2 and self._load_p0 is not None:
                    s_ig = dt_t.type(s_row[1])
                    if s_ig != 0.0:
                        dp = dp + s_ig * self._load_p0
                if len(s_row) >= 3 and self._load_dp is not None:
                    s_dp = dt_t.type(s_row[2])
                    if s_dp != 0.0:
                        dp = dp + s_dp * self._load_dp
                dp *= self._free_p
            return a1, a2, dp

        # Initial sample t = 0
        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        init_vals = self.sample_sensors(u1, u2, v1, v2, p, z, g0, I0)
        for c_i in range(ncomp):
            histories[c_i][0] = init_vals[c_i]
        if record_energy and m.Ny_f > 0:
            fluid_energy[0] = self.fluid_energy(p, z, g0, I0)

        self._emit_vtk_snapshot(vtk_writer, 0, dt, g0, u1, u2, v1, v2, p)
        save_every_use = max(1, int(save_every))
        rep = max(1, int(report_every)) if report_every is not None else max(1, n_steps // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            # Half-step RKL2 damping
            v1, v2 = _rkl2_half_solid(v1, v2)
            p = _rkl2_half_fluid(p)

            # Full-step undamped coupled Wave-RK4
            st = src_table[step_idx]
            a1_1, a2_1, dp_1 = _wave_rhs(u1, u2, v2, z, p, st[0])
            if m.Ny_s > 0:
                assert u1 is not None and u2 is not None and v1 is not None and v2 is not None
                assert a1_1 is not None and a2_1 is not None
                acc_u1 = v1.copy()
                acc_u2 = v2.copy()
                acc_v1 = a1_1.copy()
                acc_v2 = a2_1.copy()
                tu1 = u1 + half_dt * v1
                tu2 = u2 + half_dt * v2
                tv1 = v1 + half_dt * a1_1
                tv2 = v2 + half_dt * a2_1
            else:
                tu1 = tu2 = tv1 = tv2 = None
            if m.Ny_f > 0:
                assert z is not None and p is not None and dp_1 is not None
                acc_z = p.copy()
                acc_p = dp_1.copy()
                tz = z + half_dt * p
                tp = p + half_dt * dp_1
            else:
                tz = tp = None

            a1_2, a2_2, dp_2 = _wave_rhs(tu1, tu2, tv2, tz, tp, st[1])
            if m.Ny_s > 0:
                assert u1 is not None and u2 is not None and v1 is not None and v2 is not None
                assert tv1 is not None and tv2 is not None and a1_2 is not None and a2_2 is not None
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_v1 += two * a1_2
                acc_v2 += two * a2_2
                tu1 = u1 + half_dt * tv1
                tu2 = u2 + half_dt * tv2
                tv1 = v1 + half_dt * a1_2
                tv2 = v2 + half_dt * a2_2
            if m.Ny_f > 0:
                assert z is not None and p is not None and tp is not None and dp_2 is not None
                acc_z += two * tp
                acc_p += two * dp_2
                tz = z + half_dt * tp
                tp = p + half_dt * dp_2

            a1_3, a2_3, dp_3 = _wave_rhs(tu1, tu2, tv2, tz, tp, st[2])
            if m.Ny_s > 0:
                assert u1 is not None and u2 is not None and v1 is not None and v2 is not None
                assert tv1 is not None and tv2 is not None and a1_3 is not None and a2_3 is not None
                acc_u1 += two * tv1
                acc_u2 += two * tv2
                acc_v1 += two * a1_3
                acc_v2 += two * a2_3
                tu1 = u1 + dt_s * tv1
                tu2 = u2 + dt_s * tv2
                tv1 = v1 + dt_s * a1_3
                tv2 = v2 + dt_s * a2_3
            if m.Ny_f > 0:
                assert z is not None and p is not None and tp is not None and dp_3 is not None
                acc_z += two * tp
                acc_p += two * dp_3
                tz = z + dt_s * tp
                tp = p + dt_s * dp_3

            a1_4, a2_4, dp_4 = _wave_rhs(tu1, tu2, tv2, tz, tp, st[3])
            if m.Ny_s > 0:
                assert u1 is not None and u2 is not None and v1 is not None and v2 is not None
                assert tv1 is not None and tv2 is not None and a1_4 is not None and a2_4 is not None
                u1 += dt6 * (acc_u1 + tv1)
                u2 += dt6 * (acc_u2 + tv2)
                v1 += dt6 * (acc_v1 + a1_4)
                v2 += dt6 * (acc_v2 + a2_4)
            if m.Ny_f > 0:
                assert z is not None and p is not None and tp is not None and dp_4 is not None
                z += dt6 * (acc_z + tp)
                p += dt6 * (acc_p + dp_4)

            # Second half-step RKL2 damping
            v1, v2 = _rkl2_half_solid(v1, v2)
            p = _rkl2_half_fluid(p)

            step = step_idx + 1
            gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            if step % stride == 0:
                row = step // stride
                Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                vals = self.sample_sensors(u1, u2, v1, v2, p, z, gk_step, Ik)
                for c_i in range(ncomp):
                    histories[c_i][row] = vals[c_i]
                if record_energy and m.Ny_f > 0:
                    fluid_energy[row] = self.fluid_energy(p, z, gk_step, Ik)

            need_vtk = vtk_writer is not None and (step % save_every_use == 0 or step == n_steps)
            if step % rep == 0 or step == n_steps or need_vtk:
                for arr in (u1, u2, v1, v2, z, p):
                    if arr is not None and not np.isfinite(arr).all():
                        raise NonFiniteStateError(
                            f"Non-finite RKL2-split state at step {step}/{n_steps}"
                        )
            if need_vtk:
                self._emit_vtk_snapshot(vtk_writer, step, dt, gk_step, u1, u2, v1, v2, p)

            if log_func is not None and step % rep == 0:
                elapsed = pytime.perf_counter() - t_loop
                eta = elapsed / step * (n_steps - step)
                log_func(
                    f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps} "
                    f"(RKL2 s=({s_s},{s_p}))  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                )

        loop_seconds = pytime.perf_counter() - t_loop
        self._last_U1 = u1
        self._last_U2 = u2
        self._last_V1 = v1
        self._last_V2 = v2
        self._last_P = p
        self._last_W = None
        self._last_P_int = z
        return times, histories, fluid_energy, loop_seconds
