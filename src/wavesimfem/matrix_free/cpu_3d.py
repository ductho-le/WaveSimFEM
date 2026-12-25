"""Vectorized NumPy CPU executor for the structured 3D collocated GLL engine (Q1-Q5)."""

from __future__ import annotations

import time as pytime
from collections.abc import Callable
from typing import Any

import numpy as np

from wavesimfem.materials import _gll_1d
from wavesimfem.matrix_free.bounds_3d import matrix_free_certified_bounds_3d
from wavesimfem.matrix_free.model import _normalize_precision, _precompute_source_table
from wavesimfem.matrix_free.model_3d import (
    StructuredWaveModel3D,
    _apply_fluid_phys_op_3d,
    _apply_solid_phys_op_3d,
    _gather_cell_axis_indices,
)
from wavesimfem.numerics import rkl2_coefficients, rkl2_stage_count
from wavesimfem.storage import HistoryStore

__all__ = ["MatrixFreeCPUExecutor3D"]


def _expand_initial_p_3d(m: StructuredWaveModel3D, initial_p: np.ndarray) -> np.ndarray:
    """Normalize ``initial_p`` (either full ``(Ny_f, Nz, Nx)`` grid or ``(n_fluid_dofs,)``)."""
    arr = np.asarray(initial_p, dtype=np.float64)
    full_shape = (m.Ny_f, m.Nz, m.Nx)
    if arr.shape == full_shape or arr.size == m.n_fluid_all_dofs:
        return arr.reshape(full_shape) * m.free_p_mask
    if arr.size == m.n_fluid_dofs:
        out = np.zeros(full_shape, dtype=np.float64)
        out[m.free_p_mask > 0.5] = arr.ravel()
        return out
    raise ValueError(
        f"initial_p size {arr.size} matches neither full 3D grid ({m.n_fluid_all_dofs}) "
        f"nor free fluid DOFs ({m.n_fluid_dofs})"
    )


class MatrixFreeCPUExecutor3D:
    """Vectorized NumPy 3D collocated GLL executor supporting ``rk4`` and ``rkl2_split``."""

    def __init__(self, model: StructuredWaveModel3D, precision: str = "double") -> None:
        self.model = model
        prec = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
        self.precision = prec
        self.engine_name = "matrix_free_cpu_3d"
        self.used_cuda_graphs = False

        # Rank-1 scaling factors in working precision
        self._inv_wx = model.inv_sqrt_wx.astype(self.dtype)
        self._inv_wz = model.inv_sqrt_wz.astype(self.dtype)
        self._inv_wy_s = model.inv_sqrt_wy_s.astype(self.dtype) if model.Ny_s > 0 else None
        self._inv_wy_p = model.inv_sqrt_wy_p.astype(self.dtype) if model.Ny_f > 0 else None

        self._free_p = model.free_p_mask.astype(self.dtype) if model.Ny_f > 0 else None
        self._load_u1 = model.load_u1.astype(self.dtype) if model.load_u1 is not None else None
        self._load_u2 = model.load_u2.astype(self.dtype) if model.load_u2 is not None else None
        self._load_u3 = model.load_u3.astype(self.dtype) if model.load_u3 is not None else None
        self._load_p0 = model.load_p0.astype(self.dtype) if model.load_p0 is not None else None
        self._load_dp = model.load_dp.astype(self.dtype) if model.load_dp is not None else None

        for name, arr in (
            ("solid mass scaling y", self._inv_wy_s),
            ("fluid mass scaling y", self._inv_wy_p),
            ("load u1", self._load_u1),
            ("load u2", self._load_u2),
            ("load u3", self._load_u3),
            ("load p0", self._load_p0),
            ("load dp", self._load_dp),
        ):
            if arr is not None and not np.isfinite(arr).all():
                raise ValueError(
                    f"Matrix-free 3D {name} exceeds requested precision ({self.precision})"
                )

        # Cache full-3D scaling & Dirichlet masks once to avoid per-stage reallocations
        self._inv_s_cache = (
            self._inv_wy_s[:, None, None]
            * self._inv_wz[None, :, None]
            * self._inv_wx[None, None, :]
            if self._inv_wy_s is not None
            else None
        )
        self._inv_p_cache = (
            self._inv_wy_p[:, None, None]
            * self._inv_wz[None, :, None]
            * self._inv_wx[None, None, :]
            if self._inv_wy_p is not None
            else None
        )
        if model.Ny_s > 0 and model.has_s_dir:
            self._s_masks: tuple[np.ndarray, np.ndarray, np.ndarray] | None = (
                (
                    model.free_uy[0, :, None, None]
                    & model.free_uz[0, None, :, None]
                    & model.free_ux[0, None, None, :]
                ).astype(self.dtype),
                (
                    model.free_uy[1, :, None, None]
                    & model.free_uz[1, None, :, None]
                    & model.free_ux[1, None, None, :]
                ).astype(self.dtype),
                (
                    model.free_uy[2, :, None, None]
                    & model.free_uz[2, None, :, None]
                    & model.free_ux[2, None, None, :]
                ).astype(self.dtype),
            )
        else:
            self._s_masks = None

    def _inv_s_3d(self) -> np.ndarray:
        assert self._inv_s_cache is not None
        return self._inv_s_cache

    def _inv_p_3d(self) -> np.ndarray:
        assert self._inv_p_cache is not None
        return self._inv_p_cache

    def _mask_solid(
        self, f1: np.ndarray, f2: np.ndarray, f3: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._s_masks is None:
            return f1, f2, f3
        m1, m2, m3 = self._s_masks
        return f1 * m1, f2 * m2, f3 * m3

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
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Compute energy-scaled 3D accelerations ``(a1, a2, a3, ap)`` for one RK4 stage."""
        m = self.model
        dt_t = self.dtype
        a1 = a2 = a3 = ap = None
        a2_ifaces: dict[int, np.ndarray] = {}

        if m.Ny_s > 0:
            assert u1 is not None and u2 is not None and u3 is not None
            assert v1 is not None and v2 is not None and v3 is not None
            inv_s = self._inv_s_3d()
            u1_m, u2_m, u3_m = self._mask_solid(u1, u2, u3)
            r1, r2, r3 = _apply_solid_phys_op_3d(
                m,
                (u1_m * inv_s).astype(np.float64, copy=False),
                (u2_m * inv_s).astype(np.float64, copy=False),
                (u3_m * inv_s).astype(np.float64, copy=False),
                include_k=True,
                include_d=False,
            )
            if m.solid_has_damping:
                v1_m, v2_m, v3_m = self._mask_solid(v1, v2, v3)
                d1, d2, d3 = _apply_solid_phys_op_3d(
                    m,
                    (v1_m * inv_s).astype(np.float64, copy=False),
                    (v2_m * inv_s).astype(np.float64, copy=False),
                    (v3_m * inv_s).astype(np.float64, copy=False),
                    include_k=False,
                    include_d=True,
                )
                r1 += d1
                r2 += d2
                r3 += d3
            a1 = (-r1.astype(dt_t, copy=False)) * inv_s
            a2 = (-r2.astype(dt_t, copy=False)) * inv_s
            a3 = (-r3.astype(dt_t, copy=False)) * inv_s
            if m.n_ifaces > 0 and p is not None:
                for _, s_r, f_r, _, c_hat in m.interfaces:
                    a2[s_r] -= dt_t.type(c_hat) * p[f_r]
            sf = dt_t.type(s_row[0])
            if sf != 0.0:
                if self._load_u1 is not None:
                    a1 = a1 + sf * self._load_u1
                if self._load_u2 is not None:
                    a2 = a2 + sf * self._load_u2
                if self._load_u3 is not None:
                    a3 = a3 + sf * self._load_u3
            a1, a2, a3 = self._mask_solid(a1, a2, a3)
            for slot, s_r, _, _, _ in m.interfaces:
                a2_ifaces[slot] = a2[s_r]

        if m.Ny_f > 0:
            assert p is not None and w is not None and self._free_p is not None
            inv_p = self._inv_p_3d()
            p_m = p * self._free_p
            rp = _apply_fluid_phys_op_3d(
                m, (p_m * inv_p).astype(np.float64, copy=False), include_k=True, include_d=False
            )
            if m.fluid_has_damping:
                w_m = w * self._free_p
                rp += _apply_fluid_phys_op_3d(
                    m, (w_m * inv_p).astype(np.float64, copy=False), include_k=False, include_d=True
                )
            ap = ((-rp.astype(dt_t, copy=False)) * inv_p) * self._free_p
            for slot, _, f_r, _, c_hat in m.interfaces:
                if slot in a2_ifaces:
                    ap[f_r] += dt_t.type(c_hat) * a2_ifaces[slot]
            s0 = dt_t.type(s_row[0])
            if self._load_p0 is not None and s0 != 0.0:
                ap = ap + s0 * self._load_p0
            if len(s_row) > 1 and self._load_dp is not None:
                s1 = dt_t.type(s_row[1])
                if s1 != 0.0:
                    ap = ap + s1 * self._load_dp
            ap *= self._free_p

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
        """Sample configured 3D sensors directly from energy-scaled state arrays."""
        m = self.model
        n_s = len(m.sensor_x)
        ncomp = 1 if m.observable == "pressure" else 3
        if n_s == 0:
            return [np.empty(0, dtype=self.dtype) for _ in range(ncomp)]
        p1 = m.degree + 1
        xb = m.sens_xbase
        yb = m.sens_ybase
        zb = m.sens_zbase
        wx, wy, wz = m.sens_wx, m.sens_wy, m.sens_wz
        dt = self.dtype

        if m.observable in ("displacement", "velocity"):
            f1 = u1 if m.observable == "displacement" else v1
            f2 = u2 if m.observable == "displacement" else v2
            f3 = u3 if m.observable == "displacement" else v3
            assert (
                f1 is not None and f2 is not None and f3 is not None and self._inv_wy_s is not None
            )
            out1 = np.zeros(n_s, dtype=dt)
            out2 = np.zeros(n_s, dtype=dt)
            out3 = np.zeros(n_s, dtype=dt)
            for by in range(p1):
                gy = yb + by
                wy_s = wy[:, by].astype(dt) * self._inv_wy_s[gy]
                for bz in range(p1):
                    gz = (zb + bz) % m.Nz if m.periodic_z else zb + bz
                    wyz_s = wy_s * wz[:, bz].astype(dt) * self._inv_wz[gz]
                    for bx in range(p1):
                        gx = (xb + bx) % m.Nx if m.periodic_x else xb + bx
                        wt = wyz_s * wx[:, bx].astype(dt) * self._inv_wx[gx]
                        out1 += wt * f1[gy, gz, gx]
                        out2 += wt * f2[gy, gz, gx]
                        out3 += wt * f3[gy, gz, gx]
            return [out1, out2, out3]

        if m.observable == "pressure":
            assert p is not None and self._inv_wy_p is not None
            out_p = np.zeros(n_s, dtype=dt)
            for by in range(p1):
                gy = yb + by
                wy_s = wy[:, by].astype(dt) * self._inv_wy_p[gy]
                for bz in range(p1):
                    gz = (zb + bz) % m.Nz if m.periodic_z else zb + bz
                    wyz_s = wy_s * wz[:, bz].astype(dt) * self._inv_wz[gz]
                    for bx in range(p1):
                        gx = (xb + bx) % m.Nx if m.periodic_x else xb + bx
                        wt = wyz_s * wx[:, bx].astype(dt) * self._inv_wx[gx]
                        out_p += wt * p[gy, gz, gx]
            if m.sens_pres_val is not None and pres_g != 0.0:
                out_p += dt.type(pres_g) * m.sens_pres_val.astype(dt)
            return [out_p]

        # particle_velocity = -(1/rho_f) * grad(I)
        assert p_int is not None and self._inv_wy_p is not None
        assert m.sens_dwx is not None and m.sens_dwy is not None and m.sens_dwz is not None
        vx = np.zeros(n_s, dtype=dt)
        vy = np.zeros(n_s, dtype=dt)
        vz = np.zeros(n_s, dtype=dt)
        dwx, dwy, dwz = m.sens_dwx, m.sens_dwy, m.sens_dwz
        for by in range(p1):
            gy = yb + by
            inv_y = self._inv_wy_p[gy]
            wy_b = wy[:, by].astype(dt) * inv_y
            dwy_b = dwy[:, by].astype(dt) * inv_y
            for bz in range(p1):
                gz = (zb + bz) % m.Nz if m.periodic_z else zb + bz
                inv_z = self._inv_wz[gz]
                wz_b = wz[:, bz].astype(dt) * inv_z
                dwz_b = dwz[:, bz].astype(dt) * inv_z
                for bx in range(p1):
                    gx = (xb + bx) % m.Nx if m.periodic_x else xb + bx
                    val = p_int[gy, gz, gx] * self._inv_wx[gx]
                    vx += (wy_b * wz_b * dwx[:, bx].astype(dt)) * val
                    vy += (dwy_b * wz_b * wx[:, bx].astype(dt)) * val
                    vz += (wy_b * dwz_b * wx[:, bx].astype(dt)) * val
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
        """Exact 3D collocated GLL fluid energy ``(0.5 p^T M_p p, 0.5 I^T K_p I)`` [J]."""
        m = self.model
        if m.Ny_f == 0 or p is None or p_int is None:
            return 0.0, 0.0
        inv_p = (
            m.inv_sqrt_wy_p[:, None, None]
            * m.inv_sqrt_wz[None, :, None]
            * m.inv_sqrt_wx[None, None, :]
        )
        p_ph = p.astype(np.float64) * inv_p
        I_ph = p_int.astype(np.float64) * inv_p
        if m.pres_field is not None:
            if pres_g != 0.0:
                p_ph = p_ph + pres_g * m.pres_field
            if pres_I != 0.0:
                I_ph = I_ph + pres_I * m.pres_field

        m_diag = m.wy_p[:, None, None] * m.wz[None, :, None] * m.wx[None, None, :]
        ep = 0.5 * float(np.sum(m_diag * p_ph * p_ph))

        deg = m.degree
        p1 = deg + 1
        _, gll_w, d1 = _gll_1d(deg)
        d1_t = d1.T
        w3 = np.einsum("a,b,c->abc", gll_w, gll_w, gll_w)
        idx_x = _gather_cell_axis_indices(m.nx, deg, m.Nx, m.periodic_x)
        idx_z = _gather_cell_axis_indices(m.nz, deg, m.Nz, m.periodic_z)
        inv_hx, inv_hz = 1.0 / m.hx, 1.0 / m.hz
        ek = 0.0
        for ey in range(m.ny_f_cells):
            yb = int(m.f_cell_node_base[ey])
            hy = float(m.f_cell_hy[ey])
            inv_hy = 1.0 / hy
            vol = m.hx * hy * m.hz
            inv_rho = float(m.f_cell_inv_rho[ey])
            c = I_ph[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
            dx = (c @ d1_t) * inv_hx
            dz = np.einsum("qb,efybj->efyqj", d1, c) * inv_hz
            dy = np.einsum("qb,efbzk->efqzk", d1, c) * inv_hy
            ek += 0.5 * vol * inv_rho * float(np.sum(w3 * (dx * dx + dy * dy + dz * dz)))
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
        """Exact total 3D discrete energy ``E_h = E_s,kin + E_s,pot + E_p,pres + E_p,kin`` [J]."""
        m = self.model
        e_tot = 0.0
        if m.Ny_s > 0 and u1 is not None and v1 is not None:
            assert u2 is not None and u3 is not None and v2 is not None and v3 is not None
            # Kinetic energy in energy-scaled variables is simply 0.5 * ||v_hat||^2!
            v1_m, v2_m, v3_m = self._mask_solid(v1, v2, v3)
            e_tot += 0.5 * float(
                np.sum(v1_m.astype(np.float64) ** 2)
                + np.sum(v2_m.astype(np.float64) ** 2)
                + np.sum(v3_m.astype(np.float64) ** 2)
            )
            inv_s = (
                m.inv_sqrt_wy_s[:, None, None]
                * m.inv_sqrt_wz[None, :, None]
                * m.inv_sqrt_wx[None, None, :]
            )
            u1_m, u2_m, u3_m = self._mask_solid(u1, u2, u3)
            u1_ph = u1_m.astype(np.float64) * inv_s
            u2_ph = u2_m.astype(np.float64) * inv_s
            u3_ph = u3_m.astype(np.float64) * inv_s
            ku1, ku2, ku3 = _apply_solid_phys_op_3d(
                m, u1_ph, u2_ph, u3_ph, include_k=True, include_d=False
            )
            e_tot += 0.5 * float(np.sum(u1_ph * ku1 + u2_ph * ku2 + u3_ph * ku3))
        if m.Ny_f > 0 and p is not None and p_int is not None:
            ep, ek = self.fluid_energy(p, p_int, pres_g, pres_I)
            e_tot += ep + ek
        return e_tot

    def _emit_vtk_snapshot(
        self,
        vtk_writer: Any | None,
        step_now: int,
        dt: float,
        gk_val: float,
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
        inv_s = self._inv_s_3d() if self.model.Ny_s > 0 else None
        inv_p = self._inv_p_3d() if self.model.Ny_f > 0 else None
        u1_p = (u1 * inv_s) if (u1 is not None and inv_s is not None) else None
        u2_p = (u2 * inv_s) if (u2 is not None and inv_s is not None) else None
        u3_p = (u3 * inv_s) if (u3 is not None and inv_s is not None) else None
        v1_p = (v1 * inv_s) if (v1 is not None and inv_s is not None) else None
        v2_p = (v2 * inv_s) if (v2 is not None and inv_s is not None) else None
        v3_p = (v3 * inv_s) if (v3 is not None and inv_s is not None) else None
        if p is not None and inv_p is not None:
            p_p = p * inv_p
            if self.model.pres_field is not None and gk_val != 0.0:
                p_p = p_p + gk_val * self.model.pres_field
        else:
            p_p = None
        vtk_writer.write_step(
            step_now,
            step_now * dt,
            u1=u1_p,
            u2=u2_p,
            u3=u3_p,
            v1=v1_p,
            v2=v2_p,
            v3=v3_p,
            p=p_p,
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
        s_solid: int | None = None,
        s_fluid: int | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        """Run 3D explicit time integration (``'rk4'``, ``'central_diff'``, or ``'rkl2_split'``) on CPU."""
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
                f"3D structured matrix-free supports 'rk4', 'central_diff', or 'rkl2_split', got {integrator!r}"
            )

        m = self.model
        dt_t = self.dtype
        dt_s = dt_t.type(dt)
        half_dt = dt_t.type(0.5 * dt)
        dt6 = dt_t.type(dt / 6.0)
        two = dt_t.type(2.0)

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4
        )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = len(m.sensor_x)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        s_shape = (m.Ny_s, m.Nz, m.Nx)
        f_shape = (m.Ny_f, m.Nz, m.Nx)
        u1 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        u2 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        u3 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        v1 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        v2 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        v3 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        p = np.zeros(f_shape, dtype=dt_t) if m.Ny_f > 0 else None
        if initial_p is not None and p is not None:
            p_phys = _expand_initial_p_3d(m, initial_p)
            inv_p_f64 = (
                m.inv_sqrt_wy_p[:, None, None]
                * m.inv_sqrt_wz[None, :, None]
                * m.inv_sqrt_wx[None, None, :]
            )
            p[:] = (p_phys / inv_p_f64).astype(dt_t)
        w = np.zeros(f_shape, dtype=dt_t) if m.Ny_f > 0 else None
        p_int = np.zeros(f_shape, dtype=dt_t) if m.Ny_f > 0 else None

        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        init_vals = self.sample_sensors(u1, u2, u3, v1, v2, v3, p, p_int, g0, I0)
        for c_i in range(ncomp):
            histories[c_i][0] = init_vals[c_i]
        if record_energy and m.Ny_f > 0:
            fluid_energy[0] = self.fluid_energy(p, p_int, g0, I0)

        self._emit_vtk_snapshot(vtk_writer, 0, dt, g0, u1, u2, u3, v1, v2, v3, p)
        save_every_use = max(1, int(save_every))
        rep = report_every if report_every is not None else max(1, n_steps // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            st = src_table[step_idx]
            a1_1, a2_1, a3_1, ap_1 = self._stage_rhs(u1, u2, u3, v1, v2, v3, p, w, st[0])
            if m.Ny_s > 0:
                assert u1 is not None and u2 is not None and u3 is not None
                assert v1 is not None and v2 is not None and v3 is not None
                assert a1_1 is not None and a2_1 is not None and a3_1 is not None
                acc_u1, acc_u2, acc_u3 = v1.copy(), v2.copy(), v3.copy()
                acc_v1, acc_v2, acc_v3 = a1_1.copy(), a2_1.copy(), a3_1.copy()
                tu1, tu2, tu3 = u1 + half_dt * v1, u2 + half_dt * v2, u3 + half_dt * v3
                tv1, tv2, tv3 = v1 + half_dt * a1_1, v2 + half_dt * a2_1, v3 + half_dt * a3_1
            else:
                tu1 = tu2 = tu3 = tv1 = tv2 = tv3 = None
            if m.Ny_f > 0:
                assert p is not None and w is not None and ap_1 is not None
                acc_p, acc_w, acc_I = w.copy(), ap_1.copy(), p.copy()
                tp, tw = p + half_dt * w, w + half_dt * ap_1
            else:
                tp = tw = None

            a1_2, a2_2, a3_2, ap_2 = self._stage_rhs(tu1, tu2, tu3, tv1, tv2, tv3, tp, tw, st[1])
            if m.Ny_s > 0:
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
            if m.Ny_f > 0:
                assert tp is not None and tw is not None and ap_2 is not None
                acc_p += two * tw
                acc_w += two * ap_2
                acc_I += two * tp
                tp, tw = p + half_dt * tw, w + half_dt * ap_2

            a1_3, a2_3, a3_3, ap_3 = self._stage_rhs(tu1, tu2, tu3, tv1, tv2, tv3, tp, tw, st[2])
            if m.Ny_s > 0:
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
            if m.Ny_f > 0:
                assert tp is not None and tw is not None and ap_3 is not None
                acc_p += two * tw
                acc_w += two * ap_3
                acc_I += two * tp
                tp, tw = p + dt_s * tw, w + dt_s * ap_3

            a1_4, a2_4, a3_4, ap_4 = self._stage_rhs(tu1, tu2, tu3, tv1, tv2, tv3, tp, tw, st[3])
            if m.Ny_s > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_4 is not None and a2_4 is not None and a3_4 is not None
                u1 += dt6 * (acc_u1 + tv1)
                u2 += dt6 * (acc_u2 + tv2)
                u3 += dt6 * (acc_u3 + tv3)
                v1 += dt6 * (acc_v1 + a1_4)
                v2 += dt6 * (acc_v2 + a2_4)
                v3 += dt6 * (acc_v3 + a3_4)
            if m.Ny_f > 0:
                assert tp is not None and tw is not None and ap_4 is not None and p_int is not None
                p += dt6 * (acc_p + tw)
                w += dt6 * (acc_w + ap_4)
                p_int += dt6 * (acc_I + tp)

            step = step_idx + 1
            gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            if step % stride == 0:
                row = step // stride
                Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                vals = self.sample_sensors(u1, u2, u3, v1, v2, v3, p, p_int, gk_step, Ik)
                for c_i in range(ncomp):
                    histories[c_i][row] = vals[c_i]
                if record_energy and m.Ny_f > 0:
                    fluid_energy[row] = self.fluid_energy(p, p_int, gk_step, Ik)

            if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                self._emit_vtk_snapshot(vtk_writer, step, dt, gk_step, u1, u2, u3, v1, v2, v3, p)

            if step % rep == 0 or step == n_steps:
                for arr in (u1, u2, u3, v1, v2, v3, p, w, p_int):
                    if arr is not None and not np.isfinite(arr).all():
                        raise FloatingPointError(f"Non-finite 3D state at step {step}/{n_steps}")
                if log_func is not None and step % rep == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_steps - step)
                    log_func(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                        f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )

        loop_seconds = pytime.perf_counter() - t_loop
        self._last_state = (u1, u2, u3, v1, v2, v3, p, w, p_int)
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
        """Proposition 2 ``Strang(RKL2, Wave-RK4, RKL2)`` 3D CPU executor."""
        m = self.model
        dt_t = self.dtype
        dt_s = dt_t.type(dt)
        half_dt = dt_t.type(0.5 * dt)
        dt6 = dt_t.type(dt / 6.0)
        two = dt_t.type(2.0)

        if s_solid is None or s_fluid is None:
            bounds = matrix_free_certified_bounds_3d(m)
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
        s_s = int(s_solid) if (m.Ny_s > 0 and m.solid_has_damping) else 0
        s_p = int(s_fluid) if (m.Ny_f > 0 and m.fluid_has_damping) else 0
        for label, s_val in (("s_solid", s_s), ("s_fluid", s_p)):
            if s_val != 0 and (s_val < 3 or s_val % 2 == 0):
                raise ValueError(f"{label} must be 0 or an odd integer >= 3, got {s_val}")

        rkl_s = rkl2_coefficients(s_s) if s_s >= 3 else None
        rkl_p = rkl2_coefficients(s_p) if s_p >= 3 else None
        dt_half_f = 0.5 * float(dt)

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4, impulse_mode=True
        )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = len(m.sensor_x)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        s_shape = (m.Ny_s, m.Nz, m.Nx)
        f_shape = (m.Ny_f, m.Nz, m.Nx)
        u1 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        u2 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        u3 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        v1 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        v2 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        v3 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        z = np.zeros(f_shape, dtype=dt_t) if m.Ny_f > 0 else None
        p = np.zeros(f_shape, dtype=dt_t) if m.Ny_f > 0 else None
        h0: np.ndarray | None = None
        if initial_p is not None and p is not None:
            inv_p_f64 = (
                m.inv_sqrt_wy_p[:, None, None]
                * m.inv_sqrt_wz[None, :, None]
                * m.inv_sqrt_wx[None, None, :]
            )
            p_phys = _expand_initial_p_3d(m, initial_p)
            p[:] = (p_phys / inv_p_f64).astype(dt_t)
            if m.fluid_has_damping:
                dp_p0 = _apply_fluid_phys_op_3d(m, p_phys, include_k=False, include_d=True)
                h0_arr = (dp_p0 * inv_p_f64 * m.free_p_mask).astype(dt_t)
                if np.any(h0_arr != 0.0):
                    h0 = h0_arr

        inv_s = self._inv_s_3d() if m.Ny_s > 0 else None
        inv_p = self._inv_p_3d() if m.Ny_f > 0 else None

        def _rkl2_half_solid(
            v1_i: np.ndarray | None, v2_i: np.ndarray | None, v3_i: np.ndarray | None
        ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            if s_s < 3 or v1_i is None or v2_i is None or v3_i is None:
                return v1_i, v2_i, v3_i
            assert rkl_s is not None and inv_s is not None
            mu_t1, mu, nu, mu_t, gamma_t = rkl_s

            def _apply_l(
                y1: np.ndarray, y2: np.ndarray, y3: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                y1m, y2m, y3m = self._mask_solid(y1, y2, y3)
                d1, d2, d3 = _apply_solid_phys_op_3d(
                    m,
                    (y1m * inv_s).astype(np.float64, copy=False),
                    (y2m * inv_s).astype(np.float64, copy=False),
                    (y3m * inv_s).astype(np.float64, copy=False),
                    include_k=False,
                    include_d=True,
                )
                return self._mask_solid(
                    (-d1.astype(dt_t, copy=False)) * inv_s,
                    (-d2.astype(dt_t, copy=False)) * inv_s,
                    (-d3.astype(dt_t, copy=False)) * inv_s,
                )

            y1_0, y2_0, y3_0 = v1_i, v2_i, v3_i
            l1_0, l2_0, l3_0 = _apply_l(y1_0, y2_0, y3_0)
            c1 = dt_t.type(mu_t1 * dt_half_f)
            y1_m2, y2_m2, y3_m2 = y1_0, y2_0, y3_0
            y1_m1, y2_m1, y3_m1 = y1_0 + c1 * l1_0, y2_0 + c1 * l2_0, y3_0 + c1 * l3_0
            for j in range(s_s - 1):
                l1_c, l2_c, l3_c = _apply_l(y1_m1, y2_m1, y3_m1)
                mj, nj = dt_t.type(mu[j]), dt_t.type(nu[j])
                cy0 = dt_t.type(1.0 - mu[j] - nu[j])
                cl, cl0 = dt_t.type(mu_t[j] * dt_half_f), dt_t.type(gamma_t[j] * dt_half_f)
                y1_j = mj * y1_m1 + nj * y1_m2 + cy0 * y1_0 + cl * l1_c + cl0 * l1_0
                y2_j = mj * y2_m1 + nj * y2_m2 + cy0 * y2_0 + cl * l2_c + cl0 * l2_0
                y3_j = mj * y3_m1 + nj * y3_m2 + cy0 * y3_0 + cl * l3_c + cl0 * l3_0
                y1_m2, y2_m2, y3_m2 = y1_m1, y2_m1, y3_m1
                y1_m1, y2_m1, y3_m1 = y1_j, y2_j, y3_j
            return self._mask_solid(y1_m1, y2_m1, y3_m1)

        def _rkl2_half_fluid(p_i: np.ndarray | None) -> np.ndarray | None:
            if s_p < 3 or p_i is None:
                return p_i
            assert rkl_p is not None and inv_p is not None and self._free_p is not None
            mu_t1, mu, nu, mu_t, gamma_t = rkl_p
            fp = self._free_p

            def _apply_l(y: np.ndarray) -> np.ndarray:
                dp = _apply_fluid_phys_op_3d(
                    m,
                    ((y * fp) * inv_p).astype(np.float64, copy=False),
                    include_k=False,
                    include_d=True,
                )
                return ((-dp.astype(dt_t, copy=False)) * inv_p) * fp

            y0 = p_i
            l0 = _apply_l(y0)
            c1 = dt_t.type(mu_t1 * dt_half_f)
            y_m2 = y0
            y_m1 = (y0 + c1 * l0) * fp
            for j in range(s_p - 1):
                lc = _apply_l(y_m1)
                mj, nj = dt_t.type(mu[j]), dt_t.type(nu[j])
                cy0 = dt_t.type(1.0 - mu[j] - nu[j])
                cl, cl0 = dt_t.type(mu_t[j] * dt_half_f), dt_t.type(gamma_t[j] * dt_half_f)
                y_j = (mj * y_m1 + nj * y_m2 + cy0 * y0 + cl * lc + cl0 * l0) * fp
                y_m2, y_m1 = y_m1, y_j
            return y_m1

        def _wave_rhs(
            u1_i: np.ndarray | None,
            u2_i: np.ndarray | None,
            u3_i: np.ndarray | None,
            v2_i: np.ndarray | None,
            z_i: np.ndarray | None,
            p_i: np.ndarray | None,
            s_row: np.ndarray,
        ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            a1 = a2 = a3 = dp = None
            if m.Ny_s > 0:
                assert (
                    u1_i is not None and u2_i is not None and u3_i is not None and inv_s is not None
                )
                u1m, u2m, u3m = self._mask_solid(u1_i, u2_i, u3_i)
                r1, r2, r3 = _apply_solid_phys_op_3d(
                    m,
                    (u1m * inv_s).astype(np.float64, copy=False),
                    (u2m * inv_s).astype(np.float64, copy=False),
                    (u3m * inv_s).astype(np.float64, copy=False),
                    include_k=True,
                    include_d=False,
                )
                a1 = (-r1.astype(dt_t, copy=False)) * inv_s
                a2 = (-r2.astype(dt_t, copy=False)) * inv_s
                a3 = (-r3.astype(dt_t, copy=False)) * inv_s
                if m.n_ifaces > 0 and p_i is not None:
                    for _, s_r, f_r, _, c_hat in m.interfaces:
                        a2[s_r] -= dt_t.type(c_hat) * p_i[f_r]
                sf = dt_t.type(s_row[0])
                if sf != 0.0:
                    if self._load_u1 is not None:
                        a1 = a1 + sf * self._load_u1
                    if self._load_u2 is not None:
                        a2 = a2 + sf * self._load_u2
                    if self._load_u3 is not None:
                        a3 = a3 + sf * self._load_u3
                a1, a2, a3 = self._mask_solid(a1, a2, a3)
            if m.Ny_f > 0:
                assert z_i is not None and inv_p is not None and self._free_p is not None
                rz = _apply_fluid_phys_op_3d(
                    m,
                    ((z_i * self._free_p) * inv_p).astype(np.float64, copy=False),
                    include_k=True,
                    include_d=False,
                )
                dp = ((-rz.astype(dt_t, copy=False)) * inv_p) * self._free_p
                if m.n_ifaces > 0 and v2_i is not None:
                    for _, s_r, f_r, _, c_hat in m.interfaces:
                        dp[f_r] += dt_t.type(c_hat) * v2_i[s_r]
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
            return a1, a2, a3, dp

        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        init_vals = self.sample_sensors(u1, u2, u3, v1, v2, v3, p, z, g0, I0)
        for c_i in range(ncomp):
            histories[c_i][0] = init_vals[c_i]
        if record_energy and m.Ny_f > 0:
            fluid_energy[0] = self.fluid_energy(p, z, g0, I0)

        self._emit_vtk_snapshot(vtk_writer, 0, dt, g0, u1, u2, u3, v1, v2, v3, p)
        save_every_use = max(1, int(save_every))
        rep = report_every if report_every is not None else max(1, n_steps // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            v1, v2, v3 = _rkl2_half_solid(v1, v2, v3)
            p = _rkl2_half_fluid(p)

            st = src_table[step_idx]
            a1_1, a2_1, a3_1, dp_1 = _wave_rhs(u1, u2, u3, v2, z, p, st[0])
            if m.Ny_s > 0:
                assert u1 is not None and u2 is not None and u3 is not None
                assert v1 is not None and v2 is not None and v3 is not None
                assert a1_1 is not None and a2_1 is not None and a3_1 is not None
                acc_u1, acc_u2, acc_u3 = v1.copy(), v2.copy(), v3.copy()
                acc_v1, acc_v2, acc_v3 = a1_1.copy(), a2_1.copy(), a3_1.copy()
                tu1, tu2, tu3 = u1 + half_dt * v1, u2 + half_dt * v2, u3 + half_dt * v3
                tv1, tv2, tv3 = v1 + half_dt * a1_1, v2 + half_dt * a2_1, v3 + half_dt * a3_1
            else:
                tu1 = tu2 = tu3 = tv1 = tv2 = tv3 = None
            if m.Ny_f > 0:
                assert z is not None and p is not None and dp_1 is not None
                acc_z, acc_p = p.copy(), dp_1.copy()
                tz, tp = z + half_dt * p, p + half_dt * dp_1
            else:
                tz = tp = None

            a1_2, a2_2, a3_2, dp_2 = _wave_rhs(tu1, tu2, tu3, tv2, tz, tp, st[1])
            if m.Ny_s > 0:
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
            if m.Ny_f > 0:
                assert tp is not None and dp_2 is not None
                acc_z += two * tp
                acc_p += two * dp_2
                tz, tp = z + half_dt * tp, p + half_dt * dp_2

            a1_3, a2_3, a3_3, dp_3 = _wave_rhs(tu1, tu2, tu3, tv2, tz, tp, st[2])
            if m.Ny_s > 0:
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
            if m.Ny_f > 0:
                assert tp is not None and dp_3 is not None
                acc_z += two * tp
                acc_p += two * dp_3
                tz, tp = z + dt_s * tp, p + dt_s * dp_3

            a1_4, a2_4, a3_4, dp_4 = _wave_rhs(tu1, tu2, tu3, tv2, tz, tp, st[3])
            if m.Ny_s > 0:
                assert tv1 is not None and tv2 is not None and tv3 is not None
                assert a1_4 is not None and a2_4 is not None and a3_4 is not None
                u1 += dt6 * (acc_u1 + tv1)
                u2 += dt6 * (acc_u2 + tv2)
                u3 += dt6 * (acc_u3 + tv3)
                v1 += dt6 * (acc_v1 + a1_4)
                v2 += dt6 * (acc_v2 + a2_4)
                v3 += dt6 * (acc_v3 + a3_4)
            if m.Ny_f > 0:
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
                vals = self.sample_sensors(u1, u2, u3, v1, v2, v3, p, z, gk_step, Ik)
                for c_i in range(ncomp):
                    histories[c_i][row] = vals[c_i]
                if record_energy and m.Ny_f > 0:
                    fluid_energy[row] = self.fluid_energy(p, z, gk_step, Ik)

            if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                self._emit_vtk_snapshot(vtk_writer, step, dt, gk_step, u1, u2, u3, v1, v2, v3, p)

            if step % rep == 0 or step == n_steps:
                for arr in (u1, u2, u3, v1, v2, v3, z, p):
                    if arr is not None and not np.isfinite(arr).all():
                        raise FloatingPointError(
                            f"Non-finite 3D RKL2-split state at step {step}/{n_steps}"
                        )
                if log_func is not None and step % rep == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_steps - step)
                    log_func(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps} "
                        f"(RKL2 s=({s_s},{s_p}))  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )

        loop_seconds = pytime.perf_counter() - t_loop
        self._last_state = (u1, u2, u3, v1, v2, v3, p, None, z)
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
        """Run 3D leapfrog central-difference time integration on CPU."""
        m = self.model
        self.used_cuda_graphs = False
        dt_t = self.dtype
        dt_s = dt_t.type(dt)
        half_dt = dt_t.type(0.5 * dt)
        c15 = dt_t.type(1.5)
        c05 = dt_t.type(-0.5)
        c20 = dt_t.type(2.0)

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=1
        )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = len(m.sensor_x)
        do_energy = bool(record_energy and m.Ny_f > 0)
        need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        s_shape = (m.Ny_s, m.Nz, m.Nx)
        f_shape = (m.Ny_f, m.Nz, m.Nx)
        u1 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        u2 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        u3 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        v1 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        v2 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        v3 = np.zeros(s_shape, dtype=dt_t) if m.Ny_s > 0 else None
        need_v_prev = m.Ny_s > 0 and (m.observable == "velocity" or vtk_writer is not None)
        v1_prev = np.zeros(s_shape, dtype=dt_t) if need_v_prev else None
        v2_prev = np.zeros(s_shape, dtype=dt_t) if need_v_prev else None
        v3_prev = np.zeros(s_shape, dtype=dt_t) if need_v_prev else None
        p = np.zeros(f_shape, dtype=dt_t) if m.Ny_f > 0 else None
        if initial_p is not None and p is not None:
            p_phys = _expand_initial_p_3d(m, initial_p)
            inv_p_f64 = (
                m.inv_sqrt_wy_p[:, None, None]
                * m.inv_sqrt_wz[None, :, None]
                * m.inv_sqrt_wx[None, None, :]
            )
            p[:] = (p_phys / inv_p_f64).astype(dt_t)
        w = np.zeros(f_shape, dtype=dt_t) if m.Ny_f > 0 else None
        p_int = np.zeros(f_shape, dtype=dt_t) if need_p_int else None

        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        init_vals = self.sample_sensors(u1, u2, u3, v1, v2, v3, p, p_int, g0, I0)
        for c_i in range(ncomp):
            histories[c_i][0] = init_vals[c_i]
        if do_energy:
            fluid_energy[0] = self.fluid_energy(p, p_int, g0, I0)

        def _sync_cd_vel(
            step_now: int,
        ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            if v1 is None or v2 is None or v3 is None or step_now == 0:
                return v1, v2, v3
            if step_now == 1:
                return c20 * v1, c20 * v2, c20 * v3
            assert v1_prev is not None and v2_prev is not None and v3_prev is not None
            return (
                c15 * v1 + c05 * v1_prev,
                c15 * v2 + c05 * v2_prev,
                c15 * v3 + c05 * v3_prev,
            )

        self._emit_vtk_snapshot(vtk_writer, 0, dt, g0, u1, u2, u3, v1, v2, v3, p)
        save_every_use = max(1, int(save_every))
        rep = report_every if report_every is not None else max(1, n_steps // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            dt_v = half_dt if step_idx == 0 else dt_s
            a1, a2, a3, ap = self._stage_rhs(u1, u2, u3, v1, v2, v3, p, w, src_table[step_idx, 0])
            if m.Ny_s > 0:
                assert u1 is not None and u2 is not None and u3 is not None
                assert v1 is not None and v2 is not None and v3 is not None
                assert a1 is not None and a2 is not None and a3 is not None
                if v1_prev is not None and v2_prev is not None and v3_prev is not None:
                    v1_prev[:] = v1
                    v2_prev[:] = v2
                    v3_prev[:] = v3
                v1 = v1 + dt_v * a1
                v2 = v2 + dt_v * a2
                v3 = v3 + dt_v * a3
                u1 = u1 + dt_s * v1
                u2 = u2 + dt_s * v2
                u3 = u3 + dt_s * v3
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
                if m.observable == "velocity":
                    sv1, sv2, sv3 = _sync_cd_vel(step)
                    vals = self.sample_sensors(u1, u2, u3, sv1, sv2, sv3, p, p_int, gk_step, Ik)
                else:
                    vals = self.sample_sensors(u1, u2, u3, v1, v2, v3, p, p_int, gk_step, Ik)
                for c_i in range(ncomp):
                    histories[c_i][row] = vals[c_i]
                if do_energy:
                    fluid_energy[row] = self.fluid_energy(p, p_int, gk_step, Ik)

            if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                sv1, sv2, sv3 = _sync_cd_vel(step)
                self._emit_vtk_snapshot(vtk_writer, step, dt, gk_step, u1, u2, u3, sv1, sv2, sv3, p)

            if step % rep == 0 or step == n_steps:
                for arr in (u1, u2, u3, v1, v2, v3, p, w, p_int):
                    if arr is not None and not np.isfinite(arr).all():
                        raise FloatingPointError(
                            f"Non-finite 3D central_diff state at step {step}/{n_steps}"
                        )
                if log_func is not None and step % rep == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_steps - step)
                    log_func(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                        f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )

        loop_seconds = pytime.perf_counter() - t_loop
        self._last_state = (u1, u2, u3, v1, v2, v3, p, w, p_int)
        return times, histories, fluid_energy, loop_seconds

    def _solid_only_rhs(
        self,
        u1: np.ndarray,
        u2: np.ndarray,
        u3: np.ndarray,
        v1: np.ndarray,
        v2: np.ndarray,
        v3: np.ndarray,
        p: np.ndarray,
        s_row: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
        m = self.model
        dt_t = self.dtype
        inv_s = self._inv_s_3d()
        u1_m, u2_m, u3_m = self._mask_solid(u1, u2, u3)
        r1, r2, r3 = _apply_solid_phys_op_3d(
            m,
            (u1_m * inv_s).astype(np.float64, copy=False),
            (u2_m * inv_s).astype(np.float64, copy=False),
            (u3_m * inv_s).astype(np.float64, copy=False),
            include_k=True,
            include_d=False,
        )
        if m.solid_has_damping:
            v1_m, v2_m, v3_m = self._mask_solid(v1, v2, v3)
            d1, d2, d3 = _apply_solid_phys_op_3d(
                m,
                (v1_m * inv_s).astype(np.float64, copy=False),
                (v2_m * inv_s).astype(np.float64, copy=False),
                (v3_m * inv_s).astype(np.float64, copy=False),
                include_k=False,
                include_d=True,
            )
            r1 += d1
            r2 += d2
            r3 += d3
        a1 = (-r1.astype(dt_t, copy=False)) * inv_s
        a2 = (-r2.astype(dt_t, copy=False)) * inv_s
        a3 = (-r3.astype(dt_t, copy=False)) * inv_s
        for _, s_r, f_r, _, c_hat in m.interfaces:
            a2[s_r] -= dt_t.type(c_hat) * p[f_r]
        sf = dt_t.type(s_row[0])
        if sf != 0.0:
            if self._load_u1 is not None:
                a1 = a1 + sf * self._load_u1
            if self._load_u2 is not None:
                a2 = a2 + sf * self._load_u2
            if self._load_u3 is not None:
                a3 = a3 + sf * self._load_u3
        a1, a2, a3 = self._mask_solid(a1, a2, a3)
        a2_ifaces = {slot: a2[s_r] for slot, s_r, _, _, _ in m.interfaces}
        return a1, a2, a3, a2_ifaces

    def _fluid_only_rhs(
        self,
        p: np.ndarray,
        w: np.ndarray,
        s_row: np.ndarray,
        a2_ifaces: dict[int, np.ndarray],
        *,
        cell_rows: list[int] | None = None,
    ) -> np.ndarray:
        m = self.model
        dt_t = self.dtype
        assert self._free_p is not None
        inv_p = self._inv_p_3d()
        p_m = p * self._free_p
        rp = _apply_fluid_phys_op_3d(
            m,
            (p_m * inv_p).astype(np.float64, copy=False),
            include_k=True,
            include_d=False,
            cell_rows=cell_rows,
        )
        if m.fluid_has_damping:
            w_m = w * self._free_p
            rp += _apply_fluid_phys_op_3d(
                m,
                (w_m * inv_p).astype(np.float64, copy=False),
                include_k=False,
                include_d=True,
                cell_rows=cell_rows,
            )
        ap = ((-rp.astype(dt_t, copy=False)) * inv_p) * self._free_p
        for slot, _, f_r, _, c_hat in m.interfaces:
            if slot in a2_ifaces:
                ap[f_r] += dt_t.type(c_hat) * a2_ifaces[slot]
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
        """Run 3D 2-level horizontal-slab LTS-RK4 on CPU with exact CUDA parity."""
        from wavesimfem.lts import precompute_lts_source_tables

        m = self.model
        p_ratio = int(partition.p)
        dt_f = float(dt_c) / p_ratio
        self.used_cuda_graphs = False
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
        n_samples = n_coarse // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt_c)
        ncomp = 1 if m.observable == "pressure" else 3
        n_sensors = len(m.sensor_x)
        alloc = history_store.zeros if history_store is not None else np.zeros
        histories = [alloc((n_samples, n_sensors), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        s_shape = (m.Ny_s, m.Nz, m.Nx)
        f_shape = (m.Ny_f, m.Nz, m.Nx)
        u1 = np.zeros(s_shape, dtype=dt_t)
        u2 = np.zeros(s_shape, dtype=dt_t)
        u3 = np.zeros(s_shape, dtype=dt_t)
        v1 = np.zeros(s_shape, dtype=dt_t)
        v2 = np.zeros(s_shape, dtype=dt_t)
        v3 = np.zeros(s_shape, dtype=dt_t)
        u1_a, u2_a, u3_a = np.zeros_like(u1), np.zeros_like(u2), np.zeros_like(u3)
        v1_a, v2_a, v3_a = np.zeros_like(v1), np.zeros_like(v2), np.zeros_like(v3)
        u1_b, u2_b, u3_b = np.zeros_like(u1), np.zeros_like(u2), np.zeros_like(u3)
        v1_b, v2_b, v3_b = np.zeros_like(v1), np.zeros_like(v2), np.zeros_like(v3)
        acc_u1, acc_u2, acc_u3 = np.zeros_like(u1), np.zeros_like(u2), np.zeros_like(u3)
        acc_v1, acc_v2, acc_v3 = np.zeros_like(v1), np.zeros_like(v2), np.zeros_like(v3)

        p = np.zeros(f_shape, dtype=dt_t)
        w = np.zeros(f_shape, dtype=dt_t)
        p_int = np.zeros(f_shape, dtype=dt_t)
        p_a, w_a = np.zeros_like(p), np.zeros_like(w)
        p_b, w_b = np.zeros_like(p), np.zeros_like(w)
        acc_p, acc_w, acc_I = np.zeros_like(p), np.zeros_like(w), np.zeros_like(p_int)
        assert self._free_p is not None

        n_cuts = len(partition.cuts)
        collar_y0 = [np.zeros((2, m.Nz, m.Nx), dtype=dt_t) for _ in range(n_cuts)]
        collar_y1 = [np.zeros((2, m.Nz, m.Nx), dtype=dt_t) for _ in range(n_cuts)]
        collar_k = [np.zeros((4, 2, m.Nz, m.Nx), dtype=dt_t) for _ in range(n_cuts)]
        collar_c = [np.zeros((3, 2, m.Nz, m.Nx), dtype=dt_t) for _ in range(n_cuts)]

        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        init_vals = self.sample_sensors(u1, u2, u3, v1, v2, v3, p, p_int, g0, I0)
        for c_i in range(ncomp):
            histories[c_i][0] = init_vals[c_i]
        if record_energy:
            fluid_energy[0] = self.fluid_energy(p, p_int, g0, I0)
        self._emit_vtk_snapshot(vtk_writer, 0, dt_c, g0, u1, u2, u3, v1, v2, v3, p)

        # Precompute touching fluid cell rows per coarse stage and fine range (mirrors CUDA LTS)
        def _fluid_cells_for_ranges(ranges: list[tuple[int, int]]) -> list[int]:
            deg = m.degree
            return [
                ey
                for ey in range(m.ny_f_cells)
                if any(
                    int(m.f_cell_node_base[ey]) < hi and (int(m.f_cell_node_base[ey]) + deg) >= lo
                    for lo, hi in ranges
                )
            ]

        coarse_cell_rows = [
            _fluid_cells_for_ranges([cut.coarse_stage_range(s_i) for cut in partition.cuts])
            for s_i in range(4)
        ]
        fine_cell_rows = _fluid_cells_for_ranges(list(partition.fine_fluid_ranges))

        save_every_use = max(1, int(save_every))
        rep = report_every if report_every is not None else max(1, n_coarse // 10)
        t_loop = pytime.perf_counter()

        for step_idx in range(n_coarse):
            # 1. Save y^n on each collar plane (Nz, Nx)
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
                ap = self._fluid_only_rhs(pin, win, st_c[s_i], {}, cell_rows=coarse_cell_rows[s_i])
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

            # 4. p_ratio fine RK4 sub-steps on solid + fine fluid ranges + collar polynomial
            st_f_macro = src_fine[step_idx]
            for sub_m in range(p_ratio):
                for s_i in range(4):
                    if s_i == 0:
                        su_in = (u1, u2, u3, v1, v2, v3)
                        su_out = (u1_a, u2_a, u3_a, v1_a, v2_a, v3_a)
                        pin, win, pout, wout = p, w, p_a, w_a
                    elif s_i == 1:
                        su_in = (u1_a, u2_a, u3_a, v1_a, v2_a, v3_a)
                        su_out = (u1_b, u2_b, u3_b, v1_b, v2_b, v3_b)
                        pin, win, pout, wout = p_a, w_a, p_b, w_b
                    elif s_i == 2:
                        su_in = (u1_b, u2_b, u3_b, v1_b, v2_b, v3_b)
                        su_out = (u1_a, u2_a, u3_a, v1_a, v2_a, v3_a)
                        pin, win, pout, wout = p_b, w_b, p_a, w_a
                    else:
                        su_in = (u1_a, u2_a, u3_a, v1_a, v2_a, v3_a)
                        su_out = None
                        pin, win, pout, wout = p_a, w_a, None, None

                    st_f = st_f_macro[sub_m, s_i]
                    a1, a2, a3, a2_ifaces = self._solid_only_rhs(
                        su_in[0], su_in[1], su_in[2], su_in[3], su_in[4], su_in[5], pin, st_f
                    )
                    ap = self._fluid_only_rhs(pin, win, st_f, a2_ifaces, cell_rows=fine_cell_rows)

                    if s_i == 0:
                        acc_u1[:] = su_in[3]
                        acc_u2[:] = su_in[4]
                        acc_u3[:] = su_in[5]
                        acc_v1[:] = a1
                        acc_v2[:] = a2
                        acc_v3[:] = a3
                        assert su_out is not None
                        su_out[0][:] = su_in[0] + h_f[0] * su_in[3]
                        su_out[1][:] = su_in[1] + h_f[0] * su_in[4]
                        su_out[2][:] = su_in[2] + h_f[0] * su_in[5]
                        su_out[3][:] = su_in[3] + h_f[0] * a1
                        su_out[4][:] = su_in[4] + h_f[0] * a2
                        su_out[5][:] = su_in[5] + h_f[0] * a3
                    elif s_i < 3:
                        acc_u1 += two * su_in[3]
                        acc_u2 += two * su_in[4]
                        acc_u3 += two * su_in[5]
                        acc_v1 += two * a1
                        acc_v2 += two * a2
                        acc_v3 += two * a3
                        assert su_out is not None
                        su_out[0][:] = u1 + h_f[s_i] * su_in[3]
                        su_out[1][:] = u2 + h_f[s_i] * su_in[4]
                        su_out[2][:] = u3 + h_f[s_i] * su_in[5]
                        su_out[3][:] = v1 + h_f[s_i] * a1
                        su_out[4][:] = v2 + h_f[s_i] * a2
                        su_out[5][:] = v3 + h_f[s_i] * a3
                    else:
                        u1 += dt_f6 * (acc_u1 + su_in[3])
                        u2 += dt_f6 * (acc_u2 + su_in[4])
                        u3 += dt_f6 * (acc_u3 + su_in[5])
                        v1 += dt_f6 * (acc_v1 + a1)
                        v2 += dt_f6 * (acc_v2 + a2)
                        v3 += dt_f6 * (acc_v3 + a3)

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

            # 5. Restore exact y^{n+1}|_{dC} on every collar plane
            for ci, cut in enumerate(partition.cuts):
                r_c = cut.collar_row
                p[r_c] = collar_y1[ci][0]
                w[r_c] = collar_y1[ci][1]

            step = step_idx + 1
            gk_step = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            if step % stride == 0:
                row = step // stride
                Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                vals = self.sample_sensors(u1, u2, u3, v1, v2, v3, p, p_int, gk_step, Ik)
                for c_i in range(ncomp):
                    histories[c_i][row] = vals[c_i]
                if record_energy:
                    fluid_energy[row] = self.fluid_energy(p, p_int, gk_step, Ik)

            if vtk_writer is not None and (step % save_every_use == 0 or step == n_coarse):
                self._emit_vtk_snapshot(vtk_writer, step, dt_c, gk_step, u1, u2, u3, v1, v2, v3, p)

            if step % rep == 0 or step == n_coarse:
                for arr in (u1, u2, u3, v1, v2, v3, p, w, p_int):
                    if not np.isfinite(arr).all():
                        raise FloatingPointError(
                            f"Non-finite 3D slab LTS state at step {step}/{n_coarse}"
                        )
                if log_func is not None and step % rep == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_coarse - step)
                    log_func(
                        f"  [{100.0 * step / n_coarse:5.1f}%]  step {step}/{n_coarse} "
                        f"(LTS p={p_ratio})  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )

        loop_seconds = pytime.perf_counter() - t_loop
        self._last_state = (u1, u2, u3, v1, v2, v3, p, w, p_int)
        return times, histories, fluid_energy, loop_seconds
