"""Vectorized NumPy CPU executor for the structured 3D collocated GLL engine (Q1-Q5)."""

from __future__ import annotations

import time as pytime
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from wavesimfem.errors import NonFiniteStateError
from wavesimfem.matrix_free._cpu_3d_ops import FluidGroupPlan, OperatorCache3D, outer3
from wavesimfem.matrix_free.bounds_3d import matrix_free_certified_bounds_3d
from wavesimfem.matrix_free.model import _normalize_precision, _precompute_source_table
from wavesimfem.matrix_free.model_3d import (
    StructuredWaveModel3D,
    _apply_fluid_phys_op_3d,  # noqa: F401  (re-exported for oracle tests)
)
from wavesimfem.numerics import rkl2_coefficients, rkl2_stage_count
from wavesimfem.storage import HistoryStore

__all__ = ["MatrixFreeCPUExecutor3D"]


def _cast_checked_cpu(
    arr: np.ndarray, dtype: np.dtype[Any], precision: str, label: str
) -> np.ndarray:
    """Validate finiteness before and after casting ``arr`` to ``dtype``."""
    raw = np.asarray(arr)
    if np.issubdtype(raw.dtype, np.floating) and not np.isfinite(raw).all():
        raise NonFiniteStateError(f"Matrix-free 3D {label} contains non-finite values (NaN/Inf)")
    with np.errstate(over="ignore"):
        out = np.asarray(raw, dtype=dtype)
    if np.issubdtype(out.dtype, np.floating) and not np.isfinite(out).all():
        raise ValueError(f"Matrix-free 3D {label} exceeds requested precision ({precision})")
    return out


def _expand_initial_p_3d(m: StructuredWaveModel3D, initial_p: np.ndarray) -> np.ndarray:
    """Normalize ``initial_p`` (either full ``(Ny_f, Nz, Nx)`` grid or ``(n_fluid_dofs,)``)."""
    arr = np.asarray(initial_p, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise NonFiniteStateError("initial_p contains non-finite values")
    full_shape = (m.Ny_f, m.Nz, m.Nx)
    if arr.shape == full_shape or arr.size == m.n_fluid_all_dofs:
        return np.asarray(arr.reshape(full_shape) * m.free_p_mask)
    if arr.size == m.n_fluid_dofs:
        out = np.zeros(full_shape, dtype=np.float64)
        out[m.free_p_mask > 0.5] = arr.ravel()
        return out
    raise ValueError(
        f"initial_p size {arr.size} matches neither full 3D grid ({m.n_fluid_all_dofs}) "
        f"nor free fluid DOFs ({m.n_fluid_dofs})"
    )


def _alloc_bufs(
    active: bool, shape: tuple[int, ...], dt_t: np.dtype[Any], n_z: int, n_e: int
) -> tuple[np.ndarray | None, ...]:
    if not active:
        return (None,) * (n_z + n_e)
    return tuple(np.zeros(shape, dtype=dt_t) for _ in range(n_z)) + tuple(
        np.empty(shape, dtype=dt_t) for _ in range(n_e)
    )


def _rk4_stage_step(
    s_i: int,
    two: Any,
    dt6: Any,
    h_st: tuple[Any, ...],
    y: np.ndarray,
    k: np.ndarray,
    acc: np.ndarray,
    tmp: np.ndarray | None,
) -> None:
    """In-place 4-stage RK4 accumulation and intermediate state update."""
    if s_i == 0:
        np.copyto(acc, k)
    elif s_i < 3:
        acc += two * k
    else:
        acc += k
        acc *= dt6
        y += acc
    if s_i < 3 and tmp is not None:
        np.multiply(k, h_st[s_i], out=tmp)
        tmp += y


def _rkl2_half_step(
    y0: np.ndarray | None,
    s_val: int,
    rkl: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    dt_half: float,
    dt_t: np.dtype[Any],
    apply_l: Callable[[np.ndarray], np.ndarray],
    mask: np.ndarray | None,
) -> np.ndarray | None:
    if s_val < 3 or y0 is None:
        return y0
    assert rkl is not None
    mu_t1, mu, nu, mu_t, gamma_t = rkl
    l0 = apply_l(y0)
    y_m2: np.ndarray = y0
    y_m1: np.ndarray = np.asarray(y0 + dt_t.type(mu_t1 * dt_half) * l0)
    if mask is not None:
        y_m1 *= mask
    for j in range(s_val - 1):
        lc = apply_l(y_m1)
        yj: np.ndarray = np.asarray(
            dt_t.type(mu[j]) * y_m1
            + dt_t.type(nu[j]) * y_m2
            + dt_t.type(1.0 - mu[j] - nu[j]) * y0
            + dt_t.type(mu_t[j] * dt_half) * lc
            + dt_t.type(gamma_t[j] * dt_half) * l0
        )
        if mask is not None:
            yj *= mask
        y_m2, y_m1 = y_m1, yj
    return y_m1


@dataclass(slots=True)
class _RunCtx:
    dt: float
    n_steps: int
    stride: int
    save_every: int
    rep: int
    t_loop: float
    record_energy: bool
    pres_g: np.ndarray | None
    pres_I: np.ndarray | None
    times: np.ndarray
    histories: list[np.ndarray]
    fluid_energy: np.ndarray
    vtk_writer: Any | None
    log_func: Callable[[str], None] | None
    err_label: str
    log_tag: str = ""


class MatrixFreeCPUExecutor3D:
    """Vectorized NumPy 3D GLL executor (``rk4``, ``central_diff``, ``rkl2_split``, LTS)."""

    def __init__(self, model: StructuredWaveModel3D, precision: str = "double") -> None:
        self.model = model
        prec = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if prec == "single" else np.float64)
        self.precision = prec
        self.engine_name = "matrix_free_cpu_3d"
        self.used_cuda_graphs = False

        dt = self.dtype
        self._inv_wx = _cast_checked_cpu(model.inv_sqrt_wx, dt, prec, "horizontal mass scaling x")
        self._inv_wz = _cast_checked_cpu(model.inv_sqrt_wz, dt, prec, "horizontal mass scaling z")
        self._inv_wy_s = (
            _cast_checked_cpu(model.inv_sqrt_wy_s, dt, prec, "solid mass scaling y")
            if model.Ny_s > 0
            else None
        )
        self._inv_wy_p = (
            _cast_checked_cpu(model.inv_sqrt_wy_p, dt, prec, "fluid mass scaling y")
            if model.Ny_f > 0
            else None
        )
        self._free_p = model.free_p_mask.astype(dt) if model.Ny_f > 0 else None
        self._load_u1 = (
            _cast_checked_cpu(model.load_u1, dt, prec, "load u1")
            if model.load_u1 is not None
            else None
        )
        self._load_u2 = (
            _cast_checked_cpu(model.load_u2, dt, prec, "load u2")
            if model.load_u2 is not None
            else None
        )
        self._load_u3 = (
            _cast_checked_cpu(model.load_u3, dt, prec, "load u3")
            if model.load_u3 is not None
            else None
        )
        self._load_p0 = (
            _cast_checked_cpu(model.load_p0, dt, prec, "load p0")
            if model.load_p0 is not None
            else None
        )
        self._load_dp = (
            _cast_checked_cpu(model.load_dp, dt, prec, "load dp")
            if model.load_dp is not None
            else None
        )

        if any(a is not None for a in (self._load_u1, self._load_u2, self._load_u3)):
            lu = np.zeros((3, model.Ny_s, model.Nz, model.Nx), dtype=dt)
            for k, arr in enumerate((self._load_u1, self._load_u2, self._load_u3)):
                if arr is not None:
                    lu[k] = arr
            self._load_u: np.ndarray | None = lu
        else:
            self._load_u = None

        self._inv_s_cache = (
            np.ascontiguousarray(outer3(self._inv_wy_s, self._inv_wz, self._inv_wx))
            if self._inv_wy_s is not None
            else None
        )
        self._inv_p_cache = (
            np.ascontiguousarray(outer3(self._inv_wy_p, self._inv_wz, self._inv_wx))
            if self._inv_wy_p is not None
            else None
        )
        self._s_mask_arr: np.ndarray | None = (
            np.ascontiguousarray(
                (
                    model.free_uy[:, :, None, None]
                    & model.free_uz[:, None, :, None]
                    & model.free_ux[:, None, None, :]
                ).astype(dt)
            )
            if (model.Ny_s > 0 and model.has_s_dir)
            else None
        )
        self._s_mask_f64: np.ndarray | None = (
            (self._s_mask_arr * self._inv_s_cache[None]).astype(np.float64)
            if (self._s_mask_arr is not None and self._inv_s_cache is not None)
            else None
        )
        self._f_scale_f64: np.ndarray | None = (
            np.ascontiguousarray((self._free_p * self._inv_p_cache).astype(np.float64))
            if (self._free_p is not None and self._inv_p_cache is not None)
            else None
        )
        self._ops = OperatorCache3D(model)
        self._init_sensor_cache()

    def _init_sensor_cache(self) -> None:
        m = self.model
        self._n_sensors = len(m.sensor_x)
        if self._n_sensors == 0:
            return
        dt, off = self.dtype, np.arange(self._ops.p1, dtype=np.intp)[None, :]
        gy = m.sens_ybase[:, None] + off
        gz = (m.sens_zbase[:, None] + off) % m.Nz if m.periodic_z else m.sens_zbase[:, None] + off
        gx = (m.sens_xbase[:, None] + off) % m.Nx if m.periodic_x else m.sens_xbase[:, None] + off
        self._sens_gy = gy[:, :, None, None]
        self._sens_gz = gz[:, None, :, None]
        self._sens_gx = gx[:, None, None, :]
        wx_s = m.sens_wx.astype(dt) * self._inv_wx[gx]
        wz_s = m.sens_wz.astype(dt) * self._inv_wz[gz]
        inv_wy = self._inv_wy_s if m.observable in ("displacement", "velocity") else self._inv_wy_p
        assert inv_wy is not None
        wy_s = m.sens_wy.astype(dt) * inv_wy[gy]
        self._sens_w3 = np.ascontiguousarray(
            wy_s[:, :, None, None] * wz_s[:, None, :, None] * wx_s[:, None, None, :]
        )
        self._sens_pres_val = m.sens_pres_val.astype(dt) if m.sens_pres_val is not None else None
        if m.observable == "particle_velocity":
            assert m.sens_dwx is not None and m.sens_dwy is not None and m.sens_dwz is not None
            dwx_s = m.sens_dwx.astype(dt) * self._inv_wx[gx]
            dwz_s = m.sens_dwz.astype(dt) * self._inv_wz[gz]
            dwy_s = m.sens_dwy.astype(dt) * inv_wy[gy]
            self._sens_dwx3 = np.ascontiguousarray(
                wy_s[:, :, None, None] * wz_s[:, None, :, None] * dwx_s[:, None, None, :]
            )
            self._sens_dwy3 = np.ascontiguousarray(
                dwy_s[:, :, None, None] * wz_s[:, None, :, None] * wx_s[:, None, None, :]
            )
            self._sens_dwz3 = np.ascontiguousarray(
                wy_s[:, :, None, None] * dwz_s[:, None, :, None] * wx_s[:, None, None, :]
            )
            self._sens_pgx = (
                m.sens_pres_grad_x.astype(dt) if m.sens_pres_grad_x is not None else None
            )
            self._sens_pgy = (
                m.sens_pres_grad_y.astype(dt) if m.sens_pres_grad_y is not None else None
            )
            self._sens_pgz = (
                m.sens_pres_grad_z.astype(dt) if m.sens_pres_grad_z is not None else None
            )

    def _pack_solid_phys(self, u_arr: np.ndarray, dst: np.ndarray) -> None:
        assert self._inv_s_cache is not None
        scale = self._s_mask_f64 if self._s_mask_f64 is not None else self._inv_s_cache[None]
        np.multiply(u_arr, scale, out=dst[:, :, : self.model.Nz, : self.model.Nx])
        if self._ops.is_periodic:
            self._ops.pad_periodic(dst)

    def _pack_fluid_phys(self, p: np.ndarray, dst: np.ndarray) -> None:
        assert self._f_scale_f64 is not None
        np.multiply(p, self._f_scale_f64, out=dst[:, : self.model.Nz, : self.model.Nx])
        if self._ops.is_periodic:
            self._ops.pad_periodic(dst)

    def _eval_solid_accel(
        self,
        u_arr: np.ndarray,
        v_arr: np.ndarray | None,
        p: np.ndarray | None,
        s_row: np.ndarray,
        *,
        include_d: bool,
        out: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        m, dt_t, ops = self.model, self.dtype, self._ops
        assert self._inv_s_cache is not None
        assert ops.s_u_phys is not None and ops.s_r_phys is not None
        self._pack_solid_phys(u_arr, ops.s_u_phys)
        ops.apply_solid(ops.s_u_phys, ops.s_r_phys, include_k=True, include_d=False)
        if include_d and m.solid_has_damping and v_arr is not None:
            assert ops.s_d_phys is not None
            self._pack_solid_phys(v_arr, ops.s_d_phys)
            ops.apply_solid(
                ops.s_d_phys, ops.s_r_phys, include_k=False, include_d=True, accumulate=True
            )
        a = np.empty_like(u_arr) if out is None else out
        np.multiply(
            -ops.s_r_phys[:, :, : m.Nz, : m.Nx].astype(dt_t, copy=False),
            self._inv_s_cache[None],
            out=a,
        )
        if m.n_ifaces > 0 and p is not None:
            for _, s_r, f_r, _, c_hat in m.interfaces:
                a[1, s_r] -= dt_t.type(c_hat) * p[f_r]
        if dt_t.type(s_row[0]) != 0.0 and self._load_u is not None:
            a += dt_t.type(s_row[0]) * self._load_u
        if self._s_mask_arr is not None:
            a *= self._s_mask_arr
        return a, {slot: a[1, s_r] for slot, s_r, _, _, _ in m.interfaces}

    def _eval_fluid_accel(
        self,
        p: np.ndarray,
        w: np.ndarray | None,
        s_row: np.ndarray,
        a2_ifaces: dict[int, np.ndarray],
        *,
        include_d: bool,
        groups: list[FluidGroupPlan] | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        m, dt_t, ops = self.model, self.dtype, self._ops
        assert self._free_p is not None and self._inv_p_cache is not None
        assert ops.f_p_phys is not None and ops.f_r_phys is not None
        self._pack_fluid_phys(p, ops.f_p_phys)
        ops.apply_fluid(ops.f_p_phys, ops.f_r_phys, include_k=True, include_d=False, groups=groups)
        if include_d and m.fluid_has_damping and w is not None:
            assert ops.f_d_phys is not None
            self._pack_fluid_phys(w, ops.f_d_phys)
            ops.apply_fluid(
                ops.f_d_phys,
                ops.f_r_phys,
                include_k=False,
                include_d=True,
                accumulate=True,
                groups=groups,
            )
        ap = np.empty_like(p) if out is None else out
        np.multiply(
            -ops.f_r_phys[:, : m.Nz, : m.Nx].astype(dt_t, copy=False), self._inv_p_cache, out=ap
        )
        ap *= self._free_p
        for slot, _, f_r, _, c_hat in m.interfaces:
            if slot in a2_ifaces:
                ap[f_r] += dt_t.type(c_hat) * a2_ifaces[slot]
        if self._load_p0 is not None and dt_t.type(s_row[0]) != 0.0:
            ap += dt_t.type(s_row[0]) * self._load_p0
        if len(s_row) > 1 and self._load_dp is not None and dt_t.type(s_row[1]) != 0.0:
            ap += dt_t.type(s_row[1]) * self._load_dp
        ap *= self._free_p
        return ap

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
        m, dt = self.model, self.dtype
        ncomp = 1 if m.observable == "pressure" else 3
        if self._n_sensors == 0:
            return [np.empty(0, dtype=dt) for _ in range(ncomp)]
        gy, gz, gx, w3 = self._sens_gy, self._sens_gz, self._sens_gx, self._sens_w3
        if m.observable in ("displacement", "velocity"):
            fs = (u1, u2, u3) if m.observable == "displacement" else (v1, v2, v3)
            return [
                np.asarray(np.sum(w3 * f[gy, gz, gx], axis=(1, 2, 3), dtype=dt))
                for f in fs
                if f is not None
            ]
        if m.observable == "pressure":
            assert p is not None
            out_p = np.asarray(np.sum(w3 * p[gy, gz, gx], axis=(1, 2, 3), dtype=dt))
            if self._sens_pres_val is not None and pres_g != 0.0:
                out_p = out_p + dt.type(pres_g) * self._sens_pres_val
            return [out_p]
        assert p_int is not None
        patch = p_int[gy, gz, gx]
        vx = np.asarray(np.sum(self._sens_dwx3 * patch, axis=(1, 2, 3), dtype=dt))
        vy = np.asarray(np.sum(self._sens_dwy3 * patch, axis=(1, 2, 3), dtype=dt))
        vz = np.asarray(np.sum(self._sens_dwz3 * patch, axis=(1, 2, 3), dtype=dt))
        if (
            self._sens_pgx is not None
            and self._sens_pgy is not None
            and self._sens_pgz is not None
            and pres_I != 0.0
        ):
            cI = dt.type(pres_I)
            vx, vy, vz = (
                vx + cI * self._sens_pgx,
                vy + cI * self._sens_pgy,
                vz + cI * self._sens_pgz,
            )
        return [vx, vy, vz]

    def fluid_energy(
        self, p: np.ndarray | None, p_int: np.ndarray | None, pres_g: float, pres_I: float
    ) -> tuple[float, float]:
        """Exact 3D collocated GLL fluid energy ``(0.5 p^T M_p p, 0.5 I^T K_p I)`` [J]."""
        m, ops = self.model, self._ops
        if m.Ny_f == 0 or p is None or p_int is None:
            return 0.0, 0.0
        inv_p = outer3(m.inv_sqrt_wy_p, m.inv_sqrt_wz, m.inv_sqrt_wx)
        p_ph, I_ph = p.astype(np.float64) * inv_p, p_int.astype(np.float64) * inv_p
        if m.pres_field is not None:
            if pres_g != 0.0:
                p_ph = p_ph + pres_g * m.pres_field
            if pres_I != 0.0:
                I_ph = I_ph + pres_I * m.pres_field
        ep = 0.5 * float(np.sum(outer3(m.wy_p, m.wz, m.wx) * p_ph * p_ph))
        assert ops.f_p_phys is not None
        ops.f_p_phys[:, : m.Nz, : m.Nx] = I_ph
        if ops.is_periodic:
            ops.pad_periodic(ops.f_p_phys)
        ek = 0.0
        for g in ops.fluid_groups:
            _, dpx, dpy, dpz, _ = g.bufs
            ops.eval_grad(ops.f_p_phys[g.yb0 : g.yb0 + g.ny * ops.deg + 1], g)
            ek += 0.5 * float(np.sum(g.wv * (dpx * dpx + dpy * dpy + dpz * dpz)))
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
        m, ops = self.model, self._ops
        e_tot = 0.0
        if m.Ny_s > 0 and u1 is not None and v1 is not None:
            assert u2 is not None and u3 is not None and v2 is not None and v3 is not None
            assert ops.s_u_phys is not None and ops.s_r_phys is not None
            u_arr, v_arr = np.stack((u1, u2, u3), axis=0), np.stack((v1, v2, v3), axis=0)
            if self._s_mask_arr is not None:
                u_arr, v_arr = u_arr * self._s_mask_arr, v_arr * self._s_mask_arr
            e_tot += 0.5 * float(np.sum(v_arr.astype(np.float64) ** 2))
            core = ops.s_u_phys[:, :, : m.Nz, : m.Nx]
            core[:] = (
                u_arr.astype(np.float64)
                * outer3(m.inv_sqrt_wy_s, m.inv_sqrt_wz, m.inv_sqrt_wx)[None]
            )
            if ops.is_periodic:
                ops.pad_periodic(ops.s_u_phys)
            ops.apply_solid(ops.s_u_phys, ops.s_r_phys, include_k=True, include_d=False)
            e_tot += 0.5 * float(np.sum(core * ops.s_r_phys[:, :, : m.Nz, : m.Nx]))
        if m.Ny_f > 0 and p is not None and p_int is not None:
            ep, ek = self.fluid_energy(p, p_int, pres_g, pres_I)
            e_tot += ep + ek
        return e_tot

    def _emit_vtk(
        self,
        vtk: Any | None,
        step: int,
        dt: float,
        gk: float,
        u: np.ndarray | None,
        v: np.ndarray | None,
        p: np.ndarray | None,
    ) -> None:
        if vtk is None:
            return
        for arr in (u, v, p):
            if arr is not None and not np.isfinite(arr).all():
                raise NonFiniteStateError(f"Non-finite 3D state before VTK snapshot at step {step}")
        u_p = (
            (u * self._inv_s_cache[None])
            if (u is not None and self._inv_s_cache is not None)
            else None
        )
        v_p = (
            (v * self._inv_s_cache[None])
            if (v is not None and self._inv_s_cache is not None)
            else None
        )
        p_p = None
        if p is not None and self._inv_p_cache is not None:
            p_p = p * self._inv_p_cache
            if self.model.pres_field is not None and gk != 0.0:
                p_p = p_p + gk * self.model.pres_field
        vtk.write_step(
            step,
            step * dt,
            u1=u_p[0] if u_p is not None else None,
            u2=u_p[1] if u_p is not None else None,
            u3=u_p[2] if u_p is not None else None,
            v1=v_p[0] if v_p is not None else None,
            v2=v_p[1] if v_p is not None else None,
            v3=v_p[2] if v_p is not None else None,
            p=p_p,
        )

    def _init_p_from_initial(self, p: np.ndarray | None, initial_p: np.ndarray | None) -> None:
        if initial_p is None or p is None:
            return
        m = self.model
        p_phys = _expand_initial_p_3d(m, initial_p)
        inv_p = outer3(m.inv_sqrt_wy_p, m.inv_sqrt_wz, m.inv_sqrt_wx)
        with np.errstate(over="ignore"):
            p_scaled = p_phys / inv_p
        if not np.isfinite(p_scaled).all():
            raise ValueError(
                f"Matrix-free 3D initial_p exceeds requested precision ({self.precision})"
            )
        p[:] = _cast_checked_cpu(p_scaled, self.dtype, self.precision, "initial_p")

    def _sample_packed(self, state: tuple[Any, ...], g: float, g_int: float) -> list[np.ndarray]:
        u, v, p, p_int = state
        u_t = (u[0], u[1], u[2]) if u is not None else (None, None, None)
        v_t = (v[0], v[1], v[2]) if v is not None else (None, None, None)
        return self.sample_sensors(
            u_t[0], u_t[1], u_t[2], v_t[0], v_t[1], v_t[2], p, p_int, g, g_int
        )

    def _begin_run(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        pres_g: np.ndarray | None,
        pres_I: np.ndarray | None,
        state: tuple[Any, ...],
        opts: dict[str, Any],
        err_label: str,
        log_tag: str = "",
    ) -> _RunCtx:
        m = self.model
        if pres_g is not None:
            _cast_checked_cpu(pres_g, self.dtype, self.precision, "prescribed pressure table")
        if pres_I is not None:
            _cast_checked_cpu(
                pres_I, self.dtype, self.precision, "prescribed pressure integral table"
            )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        hs = opts["history_store"]
        alloc = hs.zeros if hs is not None else np.zeros
        histories = [alloc((n_samples, len(m.sensor_x)), dtype=self.dtype) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)
        g0 = float(pres_g[0]) if pres_g is not None else 0.0
        I0 = float(pres_I[0]) if pres_I is not None else 0.0
        for c_i, val in enumerate(self._sample_packed(state, g0, I0)):
            histories[c_i][0] = val
        if opts["record_energy"] and m.Ny_f > 0:
            fluid_energy[0] = self.fluid_energy(state[2], state[3], g0, I0)
        self._emit_vtk(opts["vtk_writer"], 0, dt, g0, state[0], state[1], state[2])
        rep = opts["report_every"]
        return _RunCtx(
            dt,
            n_steps,
            stride,
            max(1, int(opts["save_every"])),
            max(1, int(rep)) if rep is not None else max(1, n_steps // 10),
            pytime.perf_counter(),
            bool(opts["record_energy"]),
            pres_g,
            pres_I,
            times,
            histories,
            fluid_energy,
            opts["vtk_writer"],
            opts["log_func"],
            err_label,
            log_tag,
        )

    def _finish_step(
        self,
        ctx: _RunCtx,
        step: int,
        state: tuple[Any, ...],
        w: np.ndarray | None,
        v_samp: np.ndarray | None = None,
    ) -> None:
        u, v, p, p_int = state
        vs = v if v_samp is None else v_samp
        gk = float(ctx.pres_g[step]) if ctx.pres_g is not None else 0.0
        if step % ctx.stride == 0:
            row = step // ctx.stride
            Ik = float(ctx.pres_I[step]) if ctx.pres_I is not None else 0.0
            for c_i, val in enumerate(self._sample_packed((u, vs, p, p_int), gk, Ik)):
                ctx.histories[c_i][row] = val
            if ctx.record_energy and self.model.Ny_f > 0:
                ctx.fluid_energy[row] = self.fluid_energy(p, p_int, gk, Ik)
        need_vtk = ctx.vtk_writer is not None and (
            step % ctx.save_every == 0 or step == ctx.n_steps
        )
        if step % ctx.rep == 0 or step == ctx.n_steps or need_vtk:
            for arr in (u, v, p, w, p_int):
                if arr is not None and not np.isfinite(arr).all():
                    raise NonFiniteStateError(
                        f"Non-finite {ctx.err_label} at step {step}/{ctx.n_steps}"
                    )
        if need_vtk:
            self._emit_vtk(ctx.vtk_writer, step, ctx.dt, gk, u, vs, p)
        if ctx.log_func is not None and step % ctx.rep == 0:
            elapsed = pytime.perf_counter() - ctx.t_loop
            tag = f" {ctx.log_tag}" if ctx.log_tag else ""
            ctx.log_func(
                f"  [{100.0 * step / ctx.n_steps:5.1f}%]  step {step}/{ctx.n_steps}{tag}  "
                f"elapsed {elapsed:.1f}s  ETA {elapsed / step * (ctx.n_steps - step):.1f}s"
            )

    def _store_last_state(
        self,
        u: np.ndarray | None,
        v: np.ndarray | None,
        p: np.ndarray | None,
        w: np.ndarray | None,
        p_int: np.ndarray | None,
    ) -> None:
        u_t = (u[0], u[1], u[2]) if u is not None else (None, None, None)
        v_t = (v[0], v[1], v[2]) if v is not None else (None, None, None)
        self._last_state = (*u_t, *v_t, p, w, p_int)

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
        """Run 3D explicit time integration on CPU (``rk4``, ``central_diff``, ``rkl2_split``)."""
        opts: dict[str, Any] = {
            "record_energy": record_energy,
            "history_store": history_store,
            "report_every": report_every,
            "log_func": log_func,
            "vtk_writer": vtk_writer,
            "save_every": save_every,
            "initial_p": initial_p,
        }
        if integrator == "central_diff":
            return self._run_central_diff(dt, n_steps, stride, opts)
        if integrator == "rkl2_split":
            return self._run_rkl2_split(dt, n_steps, stride, opts, s_solid, s_fluid)
        if integrator != "rk4":
            raise ValueError(
                "3D structured matrix-free supports 'rk4', 'central_diff', or 'rkl2_split', "
                f"got {integrator!r}"
            )

        m, dt_t = self.model, self.dtype
        dt_s, half_dt, dt6, two = (
            dt_t.type(dt),
            dt_t.type(0.5 * dt),
            dt_t.type(dt / 6.0),
            dt_t.type(2.0),
        )
        src_table, pres_g, pres_I = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4
        )
        _cast_checked_cpu(src_table, dt_t, self.precision, "source table")
        u, v, acc_u, acc_v, tu, tv, a_buf = _alloc_bufs(
            m.Ny_s > 0, (3, m.Ny_s, m.Nz, m.Nx), dt_t, 2, 5
        )
        p, w, p_int, acc_p, acc_w, acc_I, tp, tw, ap_buf = _alloc_bufs(
            m.Ny_f > 0, (m.Ny_f, m.Nz, m.Nx), dt_t, 3, 6
        )
        self._init_p_from_initial(p, initial_p)

        ctx = self._begin_run(
            dt, n_steps, stride, pres_g, pres_I, (u, v, p, p_int), opts, "3D state"
        )
        h_st = (half_dt, half_dt, dt_s)

        for step_idx in range(n_steps):
            st = src_table[step_idx]
            for s_i in range(4):
                su, sv, sp_, sw_ = (u, v, p, w) if s_i == 0 else (tu, tv, tp, tw)
                a2_if: dict[int, np.ndarray] = {}
                if u is not None:
                    assert (
                        v is not None
                        and su is not None
                        and sv is not None
                        and acc_u is not None
                        and acc_v is not None
                        and a_buf is not None
                    )
                    a_s, a2_if = self._eval_solid_accel(
                        su, sv, sp_, st[s_i], include_d=True, out=a_buf
                    )
                    _rk4_stage_step(s_i, two, dt6, h_st, u, sv, acc_u, tu)
                    _rk4_stage_step(s_i, two, dt6, h_st, v, a_s, acc_v, tv)
                if p is not None:
                    assert (
                        w is not None
                        and p_int is not None
                        and sp_ is not None
                        and sw_ is not None
                        and acc_p is not None
                        and acc_w is not None
                        and acc_I is not None
                        and ap_buf is not None
                    )
                    ap = self._eval_fluid_accel(
                        sp_, sw_, st[s_i], a2_if, include_d=True, out=ap_buf
                    )
                    # Update p_int BEFORE p overwrites tp (sp_ aliases tp on stages 1..3).
                    _rk4_stage_step(s_i, two, dt6, h_st, p_int, sp_, acc_I, None)
                    _rk4_stage_step(s_i, two, dt6, h_st, p, sw_, acc_p, tp)
                    _rk4_stage_step(s_i, two, dt6, h_st, w, ap, acc_w, tw)
            self._finish_step(ctx, step_idx + 1, (u, v, p, p_int), w)

        loop_s = pytime.perf_counter() - ctx.t_loop
        self._store_last_state(u, v, p, w, p_int)
        return ctx.times, ctx.histories, ctx.fluid_energy, loop_s

    def _run_rkl2_split(
        self,
        dt: float,
        n_steps: int,
        stride: int,
        opts: dict[str, Any],
        s_solid: int | None,
        s_fluid: int | None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        m, dt_t, ops = self.model, self.dtype, self._ops
        dt_s, half_dt, dt6, two = (
            dt_t.type(dt),
            dt_t.type(0.5 * dt),
            dt_t.type(dt / 6.0),
            dt_t.type(2.0),
        )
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
        from wavesimfem.gpu.graphs import validate_rkl2_stages

        s_s, s_p = validate_rkl2_stages(
            s_solid,
            s_fluid,
            has_solid_damping=bool(m.Ny_s > 0 and m.solid_has_damping),
            has_fluid_damping=bool(m.Ny_f > 0 and m.fluid_has_damping),
        )

        rkl_s = rkl2_coefficients(s_s) if s_s >= 3 else None
        rkl_p = rkl2_coefficients(s_p) if s_p >= 3 else None
        dt_half_f = 0.5 * float(dt)
        src_table, pres_g, pres_I = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4, impulse_mode=True
        )
        _cast_checked_cpu(src_table, dt_t, self.precision, "source table")
        u, v, acc_u, acc_v, tu, tv, a_buf = _alloc_bufs(
            m.Ny_s > 0, (3, m.Ny_s, m.Nz, m.Nx), dt_t, 2, 5
        )
        z, p, acc_z, acc_p, tz, tp, dp_buf = _alloc_bufs(
            m.Ny_f > 0, (m.Ny_f, m.Nz, m.Nx), dt_t, 2, 5
        )

        h0: np.ndarray | None = None
        if opts["initial_p"] is not None and p is not None:
            inv_p = outer3(m.inv_sqrt_wy_p, m.inv_sqrt_wz, m.inv_sqrt_wx)
            p_phys = _expand_initial_p_3d(m, opts["initial_p"])
            with np.errstate(over="ignore"):
                p_scaled = p_phys / inv_p
            if not np.isfinite(p_scaled).all():
                raise ValueError(
                    f"Matrix-free 3D initial_p exceeds requested precision ({self.precision})"
                )
            p[:] = _cast_checked_cpu(p_scaled, dt_t, self.precision, "initial_p")
            if s_p >= 3:
                assert ops.f_p_phys is not None and ops.f_r_phys is not None
                ops.f_p_phys[:, : m.Nz, : m.Nx] = p_phys
                if ops.is_periodic:
                    ops.pad_periodic(ops.f_p_phys)
                ops.apply_fluid(ops.f_p_phys, ops.f_r_phys, include_k=False, include_d=True)
                with np.errstate(over="ignore"):
                    h0_f64 = ops.f_r_phys[:, : m.Nz, : m.Nx] * inv_p * m.free_p_mask
                if not np.isfinite(h0_f64).all():
                    raise ValueError(
                        "Matrix-free 3D RKL2 initial_p damping exceeds requested "
                        f"precision ({self.precision})"
                    )
                h0_arr = _cast_checked_cpu(h0_f64, dt_t, self.precision, "RKL2 initial_p damping")
                if np.any(h0_arr != 0.0):
                    h0 = h0_arr

        def _apply_ls(y: np.ndarray) -> np.ndarray:
            assert (
                ops.s_u_phys is not None
                and ops.s_r_phys is not None
                and self._inv_s_cache is not None
            )
            self._pack_solid_phys(y, ops.s_u_phys)
            ops.apply_solid(ops.s_u_phys, ops.s_r_phys, include_k=False, include_d=True)
            out = (
                -ops.s_r_phys[:, :, : m.Nz, : m.Nx].astype(dt_t, copy=False)
            ) * self._inv_s_cache[None]
            return np.asarray(out * self._s_mask_arr if self._s_mask_arr is not None else out)

        def _apply_lf(y: np.ndarray) -> np.ndarray:
            assert (
                ops.f_p_phys is not None
                and ops.f_r_phys is not None
                and self._inv_p_cache is not None
                and self._free_p is not None
            )
            self._pack_fluid_phys(y, ops.f_p_phys)
            ops.apply_fluid(ops.f_p_phys, ops.f_r_phys, include_k=False, include_d=True)
            return np.asarray(
                ((-ops.f_r_phys[:, : m.Nz, : m.Nx].astype(dt_t, copy=False)) * self._inv_p_cache)
                * self._free_p
            )

        def _wave_dp(
            z_i: np.ndarray, v_i: np.ndarray | None, s_row: np.ndarray, out_dp: np.ndarray
        ) -> np.ndarray:
            assert (
                ops.f_p_phys is not None
                and ops.f_r_phys is not None
                and self._inv_p_cache is not None
                and self._free_p is not None
            )
            self._pack_fluid_phys(z_i, ops.f_p_phys)
            ops.apply_fluid(ops.f_p_phys, ops.f_r_phys, include_k=True, include_d=False)
            np.multiply(
                -ops.f_r_phys[:, : m.Nz, : m.Nx].astype(dt_t, copy=False),
                self._inv_p_cache,
                out=out_dp,
            )
            out_dp *= self._free_p
            if m.n_ifaces > 0 and v_i is not None:
                for _, s_r, f_r, _, c_hat in m.interfaces:
                    out_dp[f_r] += dt_t.type(c_hat) * v_i[1, s_r]
            if h0 is not None:
                out_dp += h0
            if len(s_row) >= 2 and self._load_p0 is not None and dt_t.type(s_row[1]) != 0.0:
                out_dp += dt_t.type(s_row[1]) * self._load_p0
            if len(s_row) >= 3 and self._load_dp is not None and dt_t.type(s_row[2]) != 0.0:
                out_dp += dt_t.type(s_row[2]) * self._load_dp
            out_dp *= self._free_p
            return out_dp

        ctx = self._begin_run(
            dt,
            n_steps,
            stride,
            pres_g,
            pres_I,
            (u, v, p, z),
            opts,
            "3D RKL2-split state",
            f"(RKL2 s=({s_s},{s_p}))",
        )
        h_st = (half_dt, half_dt, dt_s)

        for step_idx in range(n_steps):
            v = _rkl2_half_step(v, s_s, rkl_s, dt_half_f, dt_t, _apply_ls, self._s_mask_arr)
            p = _rkl2_half_step(p, s_p, rkl_p, dt_half_f, dt_t, _apply_lf, self._free_p)
            st = src_table[step_idx]
            for s_i in range(4):
                su, sv, sz_, sp_ = (u, v, z, p) if s_i == 0 else (tu, tv, tz, tp)
                a_s = (
                    self._eval_solid_accel(su, None, sp_, st[s_i], include_d=False, out=a_buf)[0]
                    if (su is not None and a_buf is not None)
                    else None
                )
                dp_ = (
                    _wave_dp(sz_, sv, st[s_i], dp_buf)
                    if (sz_ is not None and dp_buf is not None)
                    else None
                )
                if u is not None and a_s is not None:
                    assert (
                        v is not None and sv is not None and acc_u is not None and acc_v is not None
                    )
                    _rk4_stage_step(s_i, two, dt6, h_st, u, sv, acc_u, tu)
                    _rk4_stage_step(s_i, two, dt6, h_st, v, a_s, acc_v, tv)
                if z is not None and dp_ is not None:
                    assert (
                        p is not None
                        and sp_ is not None
                        and acc_z is not None
                        and acc_p is not None
                    )
                    _rk4_stage_step(s_i, two, dt6, h_st, z, sp_, acc_z, tz)
                    _rk4_stage_step(s_i, two, dt6, h_st, p, dp_, acc_p, tp)
            v = _rkl2_half_step(v, s_s, rkl_s, dt_half_f, dt_t, _apply_ls, self._s_mask_arr)
            p = _rkl2_half_step(p, s_p, rkl_p, dt_half_f, dt_t, _apply_lf, self._free_p)
            self._finish_step(ctx, step_idx + 1, (u, v, p, z), None)

        loop_s = pytime.perf_counter() - ctx.t_loop
        self._store_last_state(u, v, p, None, z)
        return ctx.times, ctx.histories, ctx.fluid_energy, loop_s

    def _run_central_diff(
        self, dt: float, n_steps: int, stride: int, opts: dict[str, Any]
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        m, dt_t = self.model, self.dtype
        self.used_cuda_graphs = False
        dt_s, half_dt = dt_t.type(dt), dt_t.type(0.5 * dt)
        c15, c05, c20 = dt_t.type(1.5), dt_t.type(-0.5), dt_t.type(2.0)
        src_table, pres_g, pres_I = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=1
        )
        _cast_checked_cpu(src_table, dt_t, self.precision, "source table")
        do_energy = bool(opts["record_energy"] and m.Ny_f > 0)
        opts_cd = {**opts, "record_energy": do_energy}
        need_p_int = bool(m.Ny_f > 0 and (m.observable == "particle_velocity" or do_energy))

        u = np.zeros((3, m.Ny_s, m.Nz, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v = np.zeros((3, m.Ny_s, m.Nz, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
        v_prev = (
            np.zeros_like(v)
            if (v is not None and (m.observable == "velocity" or opts["vtk_writer"] is not None))
            else None
        )
        p = np.zeros((m.Ny_f, m.Nz, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
        self._init_p_from_initial(p, opts["initial_p"])
        w = np.zeros((m.Ny_f, m.Nz, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
        p_int = np.zeros((m.Ny_f, m.Nz, m.Nx), dtype=dt_t) if need_p_int else None
        p_old = np.empty_like(p) if (p is not None and p_int is not None) else None

        ctx = self._begin_run(
            dt, n_steps, stride, pres_g, pres_I, (u, v, p, p_int), opts_cd, "3D central_diff state"
        )
        for step_idx in range(n_steps):
            dt_v, s_row = (half_dt if step_idx == 0 else dt_s), src_table[step_idx, 0]
            a2_if: dict[int, np.ndarray] = {}
            a_s = None
            if u is not None and v is not None:
                a_s, a2_if = self._eval_solid_accel(u, v, p, s_row, include_d=True)
            ap = (
                self._eval_fluid_accel(p, w, s_row, a2_if, include_d=True)
                if p is not None
                else None
            )
            if u is not None and v is not None and a_s is not None:
                if v_prev is not None:
                    np.copyto(v_prev, v)
                v += dt_v * a_s
                u += dt_s * v
            if p is not None and w is not None and ap is not None:
                if p_old is not None:
                    np.copyto(p_old, p)
                w += dt_v * ap
                p += dt_s * w
                if p_int is not None and p_old is not None:
                    p_old += p
                    p_old *= half_dt
                    p_int += p_old
            step = step_idx + 1
            need_sync = v is not None and (
                (m.observable == "velocity" and step % ctx.stride == 0)
                or (ctx.vtk_writer is not None and (step % ctx.save_every == 0 or step == n_steps))
            )
            v_samp: np.ndarray | None = v
            if need_sync and v is not None:
                if step == 1:
                    v_samp = np.asarray(c20 * v)
                else:
                    assert v_prev is not None
                    v_samp = np.asarray(c15 * v + c05 * v_prev)
            self._finish_step(ctx, step, (u, v, p, p_int), w, v_samp)

        loop_s = pytime.perf_counter() - ctx.t_loop
        self._store_last_state(u, v, p, w, p_int)
        return ctx.times, ctx.histories, ctx.fluid_energy, loop_s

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

        m, dt_t = self.model, self.dtype
        if m.Ny_s == 0 or m.Ny_f == 0:
            raise ValueError("3D horizontal-slab LTS-RK4 requires coupled solid and fluid phases")
        p_ratio, dt_f = int(partition.p), float(dt_c) / int(partition.p)
        self.used_cuda_graphs = False
        two, three_neg = dt_t.type(2.0), dt_t.type(-3.0)
        h_c = (dt_t.type(0.5 * dt_c), dt_t.type(0.5 * dt_c), dt_t.type(dt_c), dt_t.type(0.0))
        h_f = (dt_t.type(0.5 * dt_f), dt_t.type(0.5 * dt_f), dt_t.type(dt_f), dt_t.type(0.0))
        dt_c6, dt_f6, c_st = dt_t.type(dt_c / 6.0), dt_t.type(dt_f / 6.0), (0.0, 0.5, 0.5, 1.0)
        src_coarse, src_fine, pres_g, pres_I = precompute_lts_source_tables(
            m.cfg, dt_c, n_coarse, p_ratio, m.field_layout
        )
        _cast_checked_cpu(src_coarse, dt_t, self.precision, "LTS coarse source table")
        _cast_checked_cpu(src_fine, dt_t, self.precision, "LTS fine source table")

        u = np.zeros((3, m.Ny_s, m.Nz, m.Nx), dtype=dt_t)
        v = np.zeros((3, m.Ny_s, m.Nz, m.Nx), dtype=dt_t)
        u_a, v_a, u_b, v_b, acc_u, acc_v = (np.zeros_like(u) for _ in range(6))
        p, w, p_int = (np.zeros((m.Ny_f, m.Nz, m.Nx), dtype=dt_t) for _ in range(3))
        p_a, w_a, p_b, w_b, acc_p, acc_w, acc_I = (np.zeros_like(p) for _ in range(7))
        assert self._free_p is not None

        n_cuts = len(partition.cuts)
        collar_y0 = [np.zeros((2, m.Nz, m.Nx), dtype=dt_t) for _ in range(n_cuts)]
        collar_y1 = [np.zeros((2, m.Nz, m.Nx), dtype=dt_t) for _ in range(n_cuts)]
        collar_k = [np.zeros((4, 2, m.Nz, m.Nx), dtype=dt_t) for _ in range(n_cuts)]
        collar_c = [np.zeros((3, 2, m.Nz, m.Nx), dtype=dt_t) for _ in range(n_cuts)]

        opts = {
            "record_energy": record_energy,
            "history_store": history_store,
            "report_every": report_every,
            "log_func": log_func,
            "vtk_writer": vtk_writer,
            "save_every": save_every,
        }
        ctx = self._begin_run(
            dt_c,
            n_coarse,
            stride,
            pres_g,
            pres_I,
            (u, v, p, p_int),
            opts,
            "3D slab LTS state",
            f"(LTS p={p_ratio})",
        )

        def _groups_for(ranges: list[tuple[int, int]]) -> list[FluidGroupPlan]:
            return self._ops.build_fluid_groups(
                [
                    ey
                    for ey in range(m.ny_f_cells)
                    if any(
                        int(m.f_cell_node_base[ey]) < hi
                        and (int(m.f_cell_node_base[ey]) + m.degree) >= lo
                        for lo, hi in ranges
                    )
                ]
            )

        coarse_groups = [
            _groups_for([cut.coarse_stage_range(s_i) for cut in partition.cuts]) for s_i in range(4)
        ]
        fine_groups = _groups_for(list(partition.fine_fluid_ranges))
        f_bufs = (
            (p, w, p_a, w_a),
            (p_a, w_a, p_b, w_b),
            (p_b, w_b, p_a, w_a),
            (p_a, w_a, None, None),
        )
        s_bufs = (
            (u, v, u_a, v_a),
            (u_a, v_a, u_b, v_b),
            (u_b, v_b, u_a, v_a),
            (u_a, v_a, None, None),
        )

        def _upd_f(
            r_lo: int, r_hi: int, s_i: int, ap_arr: np.ndarray, h_v: tuple[Any, ...], dt6_v: Any
        ) -> None:
            assert self._free_p is not None
            pin, win, pout, wout = f_bufs[s_i]
            fp_sl = self._free_p[r_lo:r_hi]
            ws_sl, ap_sl, ps_sl = win[r_lo:r_hi] * fp_sl, ap_arr[r_lo:r_hi], pin[r_lo:r_hi] * fp_sl
            if s_i == 0:
                acc_p[r_lo:r_hi], acc_w[r_lo:r_hi], acc_I[r_lo:r_hi] = ws_sl, ap_sl, ps_sl
                assert pout is not None and wout is not None
                pout[r_lo:r_hi], wout[r_lo:r_hi] = ps_sl + h_v[0] * ws_sl, ws_sl + h_v[0] * ap_sl
            elif s_i < 3:
                acc_p[r_lo:r_hi] += two * ws_sl
                acc_w[r_lo:r_hi] += two * ap_sl
                acc_I[r_lo:r_hi] += two * ps_sl
                assert pout is not None and wout is not None
                pout[r_lo:r_hi], wout[r_lo:r_hi] = (
                    p[r_lo:r_hi] + h_v[s_i] * ws_sl,
                    w[r_lo:r_hi] + h_v[s_i] * ap_sl,
                )
            else:
                p[r_lo:r_hi] = (p[r_lo:r_hi] + dt6_v * (acc_p[r_lo:r_hi] + ws_sl)) * fp_sl
                w[r_lo:r_hi] = (w[r_lo:r_hi] + dt6_v * (acc_w[r_lo:r_hi] + ap_sl)) * fp_sl
                p_int[r_lo:r_hi] = (p_int[r_lo:r_hi] + dt6_v * (acc_I[r_lo:r_hi] + ps_sl)) * fp_sl

        for step_idx in range(n_coarse):
            for ci, cut in enumerate(partition.cuts):
                r_c = cut.collar_row
                collar_y0[ci][0], collar_y0[ci][1] = p[r_c], w[r_c]
            st_c = src_coarse[step_idx]
            for s_i, (pin, win, _, _) in enumerate(f_bufs):
                ap = self._eval_fluid_accel(
                    pin, win, st_c[s_i], {}, include_d=True, groups=coarse_groups[s_i]
                )
                for ci, cut in enumerate(partition.cuts):
                    r_lo, r_hi = cut.coarse_stage_range(s_i)
                    r_c = cut.collar_row
                    collar_k[ci][s_i, 0], collar_k[ci][s_i, 1] = (
                        win[r_c] * self._free_p[r_c],
                        ap[r_c],
                    )
                    _upd_f(r_lo, r_hi, s_i, ap, h_c, dt_c6)
            for ci, cut in enumerate(partition.cuts):
                r_c = cut.collar_row
                collar_y1[ci][0], collar_y1[ci][1] = p[r_c], w[r_c]
                p[r_c], w[r_c] = collar_y0[ci][0], collar_y0[ci][1]
                k0, k1, k2, k3 = collar_k[ci][0], collar_k[ci][1], collar_k[ci][2], collar_k[ci][3]
                collar_c[ci][0] = k0
                collar_c[ci][1] = three_neg * k0 + two * (k1 + k2) - k3
                collar_c[ci][2] = two * (k0 - k1 - k2 + k3)

            st_f_macro = src_fine[step_idx]
            for sub_m in range(p_ratio):
                for s_i in range(4):
                    su, sv, su_o, sv_o = s_bufs[s_i]
                    pin, win, pout, wout = f_bufs[s_i]
                    st_f = st_f_macro[sub_m, s_i]
                    a_s, a2_if = self._eval_solid_accel(su, sv, pin, st_f, include_d=True)
                    ap = self._eval_fluid_accel(
                        pin, win, st_f, a2_if, include_d=True, groups=fine_groups
                    )
                    _rk4_stage_step(s_i, two, dt_f6, h_f, u, sv, acc_u, su_o)
                    _rk4_stage_step(s_i, two, dt_f6, h_f, v, a_s, acc_v, sv_o)
                    for f_lo, f_hi in partition.fine_fluid_ranges:
                        _upd_f(f_lo, f_hi, s_i, ap, h_f, dt_f6)
                    sf = dt_t.type((sub_m + c_st[s_i]) / p_ratio)
                    for ci, cut in enumerate(partition.cuts):
                        r_c, cc = cut.collar_row, collar_c[ci]
                        kp = cc[0, 0] + sf * (cc[1, 0] + sf * cc[2, 0])
                        kw = cc[0, 1] + sf * (cc[1, 1] + sf * cc[2, 1])
                        _rk4_stage_step(
                            s_i,
                            two,
                            dt_f6,
                            h_f,
                            p[r_c],
                            kp,
                            acc_p[r_c],
                            pout[r_c] if pout is not None else None,
                        )
                        _rk4_stage_step(
                            s_i,
                            two,
                            dt_f6,
                            h_f,
                            w[r_c],
                            kw,
                            acc_w[r_c],
                            wout[r_c] if wout is not None else None,
                        )
            for ci, cut in enumerate(partition.cuts):
                r_c = cut.collar_row
                p[r_c], w[r_c] = collar_y1[ci][0], collar_y1[ci][1]
            self._finish_step(ctx, step_idx + 1, (u, v, p, p_int), w)

        loop_s = pytime.perf_counter() - ctx.t_loop
        self._store_last_state(u, v, p, w, p_int)
        return ctx.times, ctx.histories, ctx.fluid_energy, loop_s
