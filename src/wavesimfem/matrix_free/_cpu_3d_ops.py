"""Vectorized BLAS GLL operator cache and kernels for 3D structured CPU execution."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import as_strided

from wavesimfem.constitutive_3d import voigt21_to_matrix
from wavesimfem.materials import _gll_1d
from wavesimfem.matrix_free.model_3d import StructuredWaveModel3D


def outer3(vy: np.ndarray, vz: np.ndarray, vx: np.ndarray) -> np.ndarray:
    """Compute 3D separable outer product ``vy * vz * vx`` on broadcast axes."""
    return np.asarray(vy[:, None, None] * vz[None, :, None] * vx[None, None, :])


def sum3(vy: np.ndarray, vz: np.ndarray, vx: np.ndarray) -> np.ndarray:
    """Compute 3D separable sum ``vy[:, None, None] + vz[None, :, None] + vx[None, None, :]``."""
    return np.asarray(vy[:, None, None] + vz[None, :, None] + vx[None, None, :])


def is_cubic_voigt21(v: np.ndarray) -> bool:
    """Return True if a 21-component Voigt vector has axis-aligned cubic (or isotropic) symmetry.

    Cubic materials satisfy ``C11 = C22 = C33``, ``C12 = C13 = C23``,
    ``C44 = C55 = C66`` with all other entries zero. The 3D CPU fast-path uses
    ``v[15]`` (``C44``) directly for shear components, so it is exact for both
    isotropic and axis-aligned cubic crystals (e.g., Silicon with Zener A != 1).
    """
    nz = set(np.flatnonzero(v != 0.0).tolist())
    return bool(
        nz <= {0, 1, 2, 6, 7, 11, 15, 18, 20}
        and v[0] == v[6] == v[11]
        and v[1] == v[2] == v[7]
        and v[15] == v[18] == v[20]
    )


def is_isotropic_voigt21(v: np.ndarray) -> bool:
    """Return True if a 21-component symmetric Voigt vector is strictly isotropic."""
    if not is_cubic_voigt21(v):
        return False
    scale = max(abs(float(v[0])), abs(float(v[1])), abs(float(v[15])), 1.0)
    return bool(
        np.isclose(float(v[15]), 0.5 * (float(v[0]) - float(v[1])), rtol=1e-12, atol=1e-12 * scale)
    )


def strided_gy(gy_node: np.ndarray, yb0: int, ny_g: int, deg: int, p1: int) -> np.ndarray:
    """Gather vertical sponge profile per cell row into a contiguous ``(ny_g, p1)`` array."""
    sl = gy_node[yb0 : yb0 + ny_g * deg + 1]
    s = sl.strides[0]
    return np.ascontiguousarray(as_strided(sl, shape=(ny_g, p1), strides=(s * deg, s)))


def group_runs(
    rows: Sequence[int], bases: np.ndarray, deg: int, key_fn: Callable[[int], tuple[Any, ...]]
) -> list[tuple[int, int, int]]:
    """Coalesce contiguous cell rows sharing material/spacing key into ``(ey0, yb0, ny_g)`` runs."""
    out: list[tuple[int, int, int]] = []
    idx, n_rows = 0, len(rows)
    while idx < n_rows:
        ey0 = int(rows[idx])
        yb0, key0 = int(bases[ey0]), key_fn(ey0)
        end = idx + 1
        while (
            end < n_rows
            and int(rows[end]) == int(rows[end - 1]) + 1
            and int(bases[rows[end]]) == yb0 + (end - idx) * deg
            and key_fn(int(rows[end])) == key0
        ):
            end += 1
        out.append((ey0, yb0, end - idx))
        idx = end
    return out


def scatter_octants_3d(
    out_slab: np.ndarray, rc: np.ndarray, ny: int, nz: int, nx: int, deg: int
) -> None:
    """Accumulate ``rc`` of shape ``(C, ny, nz, nx, p1, p1, p1)`` via 8 disjoint octants."""
    nc, nyd, nzd, nxd = out_slab.shape[0], ny * deg, nz * deg, nx * deg
    rt = rc.transpose(0, 1, 4, 2, 5, 3, 6)
    out_slab[:, :nyd, :nzd, :nxd] += rt[:, :, :deg, :, :deg, :, :deg].reshape(nc, nyd, nzd, nxd)
    out_slab[:, :nyd, :nzd, deg::deg] += rt[:, :, :deg, :, :deg, :, deg].reshape(nc, nyd, nzd, nx)
    out_slab[:, :nyd, deg::deg, :nxd] += rt[:, :, :deg, :, deg, :, :deg].reshape(nc, nyd, nz, nxd)
    out_slab[:, :nyd, deg::deg, deg::deg] += rt[:, :, :deg, :, deg, :, deg].reshape(nc, nyd, nz, nx)
    out_slab[:, deg::deg, :nzd, :nxd] += rt[:, :, deg, :, :deg, :, :deg].reshape(nc, ny, nzd, nxd)
    out_slab[:, deg::deg, :nzd, deg::deg] += rt[:, :, deg, :, :deg, :, deg].reshape(nc, ny, nzd, nx)
    out_slab[:, deg::deg, deg::deg, :nxd] += rt[:, :, deg, :, deg, :, :deg].reshape(nc, ny, nz, nxd)
    out_slab[:, deg::deg, deg::deg, deg::deg] += rt[:, :, deg, :, deg, :, deg]


@dataclass(slots=True)
class SolidGroupPlan:
    """Cached per-layer BLAS differentiation matrices and scratch buffers for 3D solid cells."""

    yb0: int
    ny: int
    d1_y: np.ndarray
    d1_yt: np.ndarray
    wv: np.ndarray
    c_mat: np.ndarray
    cv_mat: np.ndarray | None
    iso: tuple[float, float, np.ndarray] | None
    gy_c: np.ndarray | None
    bufs: tuple[np.ndarray, ...]  # (c_buf, dux, duy, duz, s_buf, rc_buf)


@dataclass(slots=True)
class FluidGroupPlan:
    """Cached per-layer BLAS differentiation matrices and scratch buffers for 3D fluid cells."""

    yb0: int
    ny: int
    d1_y: np.ndarray
    d1_yt: np.ndarray
    wv: np.ndarray
    gy_c: np.ndarray | None
    bufs: tuple[np.ndarray, ...]  # (c_buf, dpx, dpy, dpz, rc_buf)


class OperatorCache3D:
    """Precomputed BLAS-vectorized 3D collocated GLL stiffness/damping operator cache."""

    def __init__(self, model: StructuredWaveModel3D) -> None:
        self.model = model
        deg, p1 = model.degree, model.degree + 1
        _, gll_w, d1 = _gll_1d(deg)
        d1 = np.ascontiguousarray(d1, dtype=np.float64)
        d1_t = np.ascontiguousarray(d1.T, dtype=np.float64)
        self.deg, self.p1, self.d1, self.d1_t = deg, p1, d1, d1_t
        self.w3 = np.ascontiguousarray(outer3(gll_w, gll_w, gll_w), dtype=np.float64)
        self.d1_x = np.ascontiguousarray(d1 / model.hx)
        self.d1_xt = np.ascontiguousarray(d1_t / model.hx)
        self.d1_z = np.ascontiguousarray(d1 / model.hz)
        self.d1_zt = np.ascontiguousarray(d1_t / model.hz)
        self.nz_pad = model.Nz + 1 if model.periodic_z else model.Nz
        self.nx_pad = model.Nx + 1 if model.periodic_x else model.Nx
        self.is_periodic = bool(model.periodic_x or model.periodic_z)

        off = np.arange(p1, dtype=np.intp)[None, :]
        ix = np.arange(model.nx, dtype=np.intp)[:, None] * deg + off
        iz = np.arange(model.nz, dtype=np.intp)[:, None] * deg + off
        self.gx_c = np.ascontiguousarray(model.gx_node[ix % model.Nx if model.periodic_x else ix])
        self.gz_c = np.ascontiguousarray(model.gz_node[iz % model.Nz if model.periodic_z else iz])
        self.has_horz_sp = bool(np.any(model.col_has_gx) or np.any(model.col_has_gz))

        self.s_alpha_diag: np.ndarray | None = None
        self.s_u_phys: np.ndarray | None = None
        self.s_r_phys: np.ndarray | None = None
        self.s_d_phys: np.ndarray | None = None
        self.s_has_visco = False
        self.need_s_beta = False
        self.solid_groups: list[SolidGroupPlan] = []
        if model.Ny_s > 0:
            if model.alpha_sp != 0.0:
                a_m = np.ascontiguousarray(
                    model.alpha_sp
                    * sum3(model.s_gy_node, model.gz_node, model.gx_node)
                    * outer3(model.wy_s, model.wz, model.wx)
                )
                if np.any(a_m != 0.0):
                    self.s_alpha_diag = a_m
            self.s_has_visco = bool(np.any(model.s_cell_has_visco))
            self.need_s_beta = bool(
                model.beta_sp != 0.0 and (self.has_horz_sp or bool(np.any(model.s_cell_has_gy)))
            )
            self.solid_groups = self.build_solid_groups()
            s_pad = (3, model.Ny_s, self.nz_pad, self.nx_pad)
            self.s_u_phys, self.s_r_phys = np.empty(s_pad), np.empty(s_pad)
            if model.solid_has_damping:
                self.s_d_phys = np.empty(s_pad)

        self.f_diag_d: np.ndarray | None = None
        self.f_p_phys: np.ndarray | None = None
        self.f_r_phys: np.ndarray | None = None
        self.f_d_phys: np.ndarray | None = None
        self.need_f_beta = False
        self.fluid_groups: list[FluidGroupPlan] = []
        if model.Ny_f > 0:
            m_diag = outer3(model.wy_p, model.wz, model.wx)
            f_diag = np.zeros((model.Ny_f, model.Nz, model.Nx), dtype=np.float64)
            if model.alpha_sp != 0.0:
                f_diag += (
                    model.alpha_sp * sum3(model.f_gy_node, model.gz_node, model.gx_node) * m_diag
                )
            if model.has_f_rad:
                if np.any(model.rad_y_diag != 0.0):
                    f_diag += model.rad_y_diag[:, None, None] * m_diag
                for sl_idx, rad in (
                    ((slice(None), slice(None), 0), model.rad_left_diag),
                    ((slice(None), slice(None), -1), model.rad_right_diag),
                    ((slice(None), 0, slice(None)), model.rad_back_diag),
                    ((slice(None), -1, slice(None)), model.rad_front_diag),
                ):
                    if np.any(rad != 0.0):
                        f_diag[sl_idx] += rad[:, None] * m_diag[sl_idx]
            if np.any(f_diag != 0.0):
                self.f_diag_d = np.ascontiguousarray(f_diag)
            self.need_f_beta = bool(
                model.beta_sp != 0.0 and (self.has_horz_sp or bool(np.any(model.f_cell_has_gy)))
            )
            self.fluid_groups = self.build_fluid_groups(range(model.ny_f_cells))
            f_pad = (model.Ny_f, self.nz_pad, self.nx_pad)
            self.f_p_phys, self.f_r_phys = np.empty(f_pad), np.empty(f_pad)
            if model.fluid_has_damping:
                self.f_d_phys = np.empty(f_pad)

    def build_solid_groups(self) -> list[SolidGroupPlan]:
        m, deg, p1 = self.model, self.deg, self.p1
        runs = group_runs(
            range(m.ny_s_cells),
            m.s_cell_node_base,
            deg,
            lambda e: (float(m.s_cell_hy[e]), int(m.s_cell_reg[e])),
        )
        out: list[SolidGroupPlan] = []
        for ey, yb0, ny_g in runs:
            hy, v21 = float(m.s_cell_hy[ey]), m.s_cell_D[ey]
            wv = np.ascontiguousarray(self.w3 * (m.hx * hy * m.hz))
            has_b = bool(
                m.beta_sp != 0.0
                and (self.has_horz_sp or bool(np.any(m.s_cell_has_gy[ey : ey + ny_g])))
            )
            sh = (3, ny_g, m.nz, m.nx, p1, p1, p1)
            cv_m = (
                np.ascontiguousarray(voigt21_to_matrix(m.s_cell_Dv[ey]))
                if bool(m.s_cell_has_visco[ey])
                else None
            )
            # Fast-path uses C11=v[0], C12=v[1], and independent C44=v[15] for shear,
            # so it is exact for both strictly isotropic and axis-aligned cubic crystals.
            iso = (
                (float(v21[0]), float(v21[1]), np.ascontiguousarray(wv * float(v21[15])))
                if is_cubic_voigt21(v21)
                else None
            )
            gy_c = strided_gy(m.s_gy_node, yb0, ny_g, deg, p1) if has_b else None
            out.append(
                SolidGroupPlan(
                    yb0=yb0,
                    ny=ny_g,
                    d1_y=np.ascontiguousarray(self.d1 / hy),
                    d1_yt=np.ascontiguousarray(self.d1_t / hy),
                    wv=wv,
                    c_mat=np.ascontiguousarray(voigt21_to_matrix(v21)),
                    cv_mat=cv_m,
                    iso=iso,
                    gy_c=gy_c,
                    bufs=tuple(np.empty(sh) for _ in range(6)),
                )
            )
        return out

    def build_fluid_groups(self, cell_rows: Sequence[int]) -> list[FluidGroupPlan]:
        m, deg, p1 = self.model, self.deg, self.p1
        runs = group_runs(
            cell_rows,
            m.f_cell_node_base,
            deg,
            lambda e: (float(m.f_cell_hy[e]), float(m.f_cell_inv_rho[e])),
        )
        out: list[FluidGroupPlan] = []
        for ey, yb0, ny_g in runs:
            hy, inv_rho = float(m.f_cell_hy[ey]), float(m.f_cell_inv_rho[ey])
            has_b = bool(
                m.beta_sp != 0.0
                and (self.has_horz_sp or bool(np.any(m.f_cell_has_gy[ey : ey + ny_g])))
            )
            sh = (ny_g, m.nz, m.nx, p1, p1, p1)
            gy_c = strided_gy(m.f_gy_node, yb0, ny_g, deg, p1) if has_b else None
            out.append(
                FluidGroupPlan(
                    yb0=yb0,
                    ny=ny_g,
                    d1_y=np.ascontiguousarray(self.d1 / hy),
                    d1_yt=np.ascontiguousarray(self.d1_t / hy),
                    wv=np.ascontiguousarray(self.w3 * (m.hx * hy * m.hz * inv_rho)),
                    gy_c=gy_c,
                    bufs=tuple(np.empty(sh) for _ in range(5)),
                )
            )
        return out

    def pad_periodic(self, buf: np.ndarray) -> None:
        m = self.model
        if m.periodic_z:
            buf[..., m.Nz, : m.Nx] = buf[..., 0, : m.Nx]
        if m.periodic_x:
            buf[..., :, m.Nx] = buf[..., :, 0]

    def fold_periodic(self, buf: np.ndarray) -> None:
        m = self.model
        if m.periodic_x:
            buf[..., :, 0] += buf[..., :, m.Nx]
        if m.periodic_z:
            buf[..., 0, : m.Nx] += buf[..., m.Nz, : m.Nx]

    def clear_out(self, r_pad: np.ndarray, accumulate: bool) -> None:
        if not accumulate:
            r_pad.fill(0.0)
        elif self.is_periodic:
            if self.model.periodic_z:
                r_pad[..., self.model.Nz, :] = 0.0
            if self.model.periodic_x:
                r_pad[..., :, self.model.Nx] = 0.0

    def eval_grad(self, src: np.ndarray, g: SolidGroupPlan | FluidGroupPlan) -> None:
        """Gather cell views from ``src`` and compute ``(dx, dy, dz)`` via BLAS ``matmul``."""
        deg, p1 = self.deg, self.p1
        c_buf, dx, dy, dz = g.bufs[0], g.bufs[1], g.bufs[2], g.bufs[3]
        strides: tuple[int, ...]
        if c_buf.ndim == 7:
            sc, sy, sz, sx = src.strides
            strides = (sc, sy * deg, sz * deg, sx * deg, sy, sz, sx)
            batch_y = 3 * g.ny * self.model.nz * self.model.nx
        else:
            sy, sz, sx = src.strides
            strides = (sy * deg, sz * deg, sx * deg, sy, sz, sx)
            batch_y = g.ny * self.model.nz * self.model.nx
        np.copyto(c_buf, as_strided(src, shape=c_buf.shape, strides=strides))
        np.matmul(c_buf.reshape(-1, p1), self.d1_xt, out=dx.reshape(-1, p1))
        np.matmul(self.d1_z, c_buf, out=dz)
        np.matmul(g.d1_y, c_buf.reshape(batch_y, p1, p1 * p1), out=dy.reshape(batch_y, p1, p1 * p1))

    def apply_solid(
        self,
        u_pad: np.ndarray,
        r_pad: np.ndarray,
        *,
        include_k: bool,
        include_d: bool,
        accumulate: bool = False,
    ) -> None:
        """Apply physical 3D solid stiffness and/or damping operator into ``r_pad``."""
        m, deg, p1 = self.model, self.deg, self.p1
        p1_2, nz, nx, beta = p1 * p1, m.nz, m.nx, m.beta_sp
        self.clear_out(r_pad, accumulate)
        if include_d and self.s_alpha_diag is not None:
            r_pad[:, :, : m.Nz, : m.Nx] += self.s_alpha_diag * u_pad[:, :, : m.Nz, : m.Nx]
        if not include_k and not self.s_has_visco and not self.need_s_beta:
            return

        for g in self.solid_groups:
            do_k = include_k
            do_v = include_d and g.cv_mat is not None
            do_b = include_d and g.gy_c is not None
            if not (do_k or do_v or do_b):
                continue
            _, dux, duy, duz, s_buf, rc_buf = g.bufs
            self.eval_grad(u_pad[:, g.yb0 : g.yb0 + g.ny * deg + 1], g)
            e0, e1, e2 = dux[0], duy[1], duz[2]
            e3, e4, e5 = duz[1] + duy[2], duz[0] + dux[2], duy[0] + dux[1]

            if do_k and not do_v and not do_b and g.iso is not None:
                c00, c01, wv_c33 = g.iso
                tr, cm = c01 * (e0 + e1 + e2), c00 - c01
                ws0 = g.wv * (tr + cm * e0)
                ws1 = g.wv * (tr + cm * e1)
                ws2 = g.wv * (tr + cm * e2)
                ws3, ws4, ws5 = wv_c33 * e3, wv_c33 * e4, wv_c33 * e5
            else:
                e_vec = np.stack((e0, e1, e2, e3, e4, e5), axis=-1)
                e_2d = e_vec.reshape(-1, 6)
                s_vec: np.ndarray | None = (
                    (e_2d @ g.c_mat).reshape(e_vec.shape) * g.wv[..., None] if do_k else None
                )
                if do_v and g.cv_mat is not None:
                    sv = (e_2d @ g.cv_mat).reshape(e_vec.shape) * g.wv[..., None]
                    s_vec = sv if s_vec is None else (s_vec + sv)
                if do_b and g.gy_c is not None:
                    g_sp = (
                        g.gy_c[:, None, None, :, None, None]
                        + self.gz_c[None, :, None, None, :, None]
                        + self.gx_c[None, None, :, None, None, :]
                    )
                    if np.any(g_sp != 0.0):
                        sb = (e_2d @ g.c_mat).reshape(e_vec.shape) * ((g.wv * beta) * g_sp)[
                            ..., None
                        ]
                        s_vec = sb if s_vec is None else (s_vec + sb)
                if s_vec is None:
                    continue
                ws0, ws1, ws2, ws3, ws4, ws5 = (s_vec[..., k] for k in range(6))

            batch_y = 3 * g.ny * nz * nx
            s_buf[0], s_buf[1], s_buf[2] = ws0, ws5, ws4
            np.matmul(s_buf.reshape(-1, p1), self.d1_x, out=rc_buf.reshape(-1, p1))
            s_buf[0], s_buf[1], s_buf[2] = ws5, ws1, ws3
            rc_buf += np.matmul(g.d1_yt, s_buf.reshape(batch_y, p1, p1_2)).reshape(rc_buf.shape)
            s_buf[0], s_buf[1], s_buf[2] = ws4, ws3, ws2
            rc_buf += np.matmul(self.d1_zt, s_buf)
            scatter_octants_3d(r_pad[:, g.yb0 : g.yb0 + g.ny * deg + 1], rc_buf, g.ny, nz, nx, deg)
        if self.is_periodic:
            self.fold_periodic(r_pad)

    def apply_fluid(
        self,
        p_pad: np.ndarray,
        r_pad: np.ndarray,
        *,
        include_k: bool,
        include_d: bool,
        accumulate: bool = False,
        groups: list[FluidGroupPlan] | None = None,
    ) -> None:
        """Apply physical 3D fluid stiffness and/or damping operator into ``r_pad``."""
        m, deg, p1 = self.model, self.deg, self.p1
        p1_2, nz, nx, beta = p1 * p1, m.nz, m.nx, m.beta_sp
        self.clear_out(r_pad, accumulate)
        if include_d and self.f_diag_d is not None:
            r_pad[:, : m.Nz, : m.Nx] += self.f_diag_d * p_pad[:, : m.Nz, : m.Nx]
        if not include_k and not self.need_f_beta:
            return

        for g in self.fluid_groups if groups is None else groups:
            do_k, do_b = include_k, include_d and g.gy_c is not None
            if not (do_k or do_b):
                continue
            _, dpx, dpy, dpz, rc_buf = g.bufs
            self.eval_grad(p_pad[g.yb0 : g.yb0 + g.ny * deg + 1], g)
            if do_k and not do_b:
                wt = g.wv
            elif do_b and g.gy_c is not None:
                g_sp = (
                    g.gy_c[:, None, None, :, None, None]
                    + self.gz_c[None, :, None, None, :, None]
                    + self.gx_c[None, None, :, None, None, :]
                )
                if do_k:
                    wt = g.wv * (1.0 + beta * g_sp)
                elif np.any(g_sp != 0.0):
                    wt = (g.wv * beta) * g_sp
                else:
                    continue
            else:
                continue
            dpx *= wt
            dpy *= wt
            dpz *= wt
            n_cells = g.ny * nz * nx
            np.matmul(dpx.reshape(-1, p1), self.d1_x, out=rc_buf.reshape(-1, p1))
            rc_buf += np.matmul(g.d1_yt, dpy.reshape(n_cells, p1, p1_2)).reshape(rc_buf.shape)
            rc_buf += np.matmul(self.d1_zt, dpz)
            scatter_octants_3d(
                r_pad[None, g.yb0 : g.yb0 + g.ny * deg + 1], rc_buf[None], g.ny, nz, nx, deg
            )
        if self.is_periodic:
            self.fold_periodic(r_pad)
