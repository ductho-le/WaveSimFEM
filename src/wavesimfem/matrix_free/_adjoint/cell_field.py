"""3D per-cell heterogeneous isotropic voxel-field forward and adjoint methods."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from wavesimfem.constitutive_3d import lame_voigt_3d
from wavesimfem.errors import NonFiniteStateError
from wavesimfem.matrix_free._adjoint.stepping import _arrays_finite
from wavesimfem.matrix_free.bounds_3d import matrix_free_certified_bounds_3d
from wavesimfem.matrix_free.kernels._sem_gll_3d import compile_sem_gll_3d_module
from wavesimfem.matrix_free.model_3d import _gather_cell_axis_indices, node_coordinates_3d


# ------------------------------------------------------------------
# 3D Per-Cell Heterogeneous Isotropic Voxel-Field Forward & Adjoint
# ------------------------------------------------------------------
def _get_cuda_hetero_solid_op(self: Any) -> Any:
    if self._k_s_op_hetero is None:
        m = self.model
        self._op_mod_hetero = compile_sem_gll_3d_module(
            m.degree,
            self.backend.dtype.name,
            self.device_id,
            use_const_reg=False,
            cell_hetero=True,
            periodic_x=m.periodic_x,
            periodic_z=m.periodic_z,
            has_s_dir=m.has_s_dir,
            has_s_visco=False,
            has_s_beta_sp=self._has_s_beta,
        )
        self._k_s_op_hetero = self._op_mod_hetero.get_function("sem_gll_3d_solid_op")
    return self._k_s_op_hetero


def _assemble_cell_mass_3d(self: Any, cell_rho: np.ndarray) -> np.ndarray:
    """Assemble exact collocated GLL diagonal lumped mass ``M_s(Ny_s, Nz, Nx)`` from ``cell_rho``."""
    m = self.model
    deg = m.degree
    p1 = deg + 1
    idx_x = _gather_cell_axis_indices(m.nx, deg, self.Nx, m.periodic_x)
    idx_z = _gather_cell_axis_indices(m.nz, deg, self.Nz, m.periodic_z)
    w1 = self._gll_w
    wzx_cell = w1[:, None] * w1[None, :]  # (p1_z, p1_x)
    ms = np.zeros((self.Ny_s, self.Nz, self.Nx), dtype=np.float64)
    for ey in range(m.ny_s_cells):
        yb = int(m.s_cell_node_base[ey])
        vol = m.hx * float(m.s_cell_hy[ey]) * m.hz
        # 2D (Nz, Nx) nodal slab for this ey slice
        slab = np.zeros((self.Nz, self.Nx), dtype=np.float64)
        # (nz, nx, p1_z, p1_x) -> scatter onto (Nz, Nx)
        rho_ey = cell_rho[ey] * vol  # (nz, nx)
        contrib = rho_ey[:, :, None, None] * wzx_cell[None, None, :, :]
        np.add.at(
            slab,
            (idx_z[:, None, :, None], idx_x[None, :, None, :]),
            contrib,
        )
        ms[yb : yb + p1] += w1[:, None, None] * slab[None, :, :]
    return ms


def _reduce_cell_mass_grad_3d(self: Any, g_ms_node: np.ndarray) -> np.ndarray:
    """Exact adjoint reduction from nodal ``dJ/dM_s`` to per-cell ``dJ/d(cell_rho)``."""
    m = self.model
    deg = m.degree
    p1 = deg + 1
    idx_x = _gather_cell_axis_indices(m.nx, deg, self.Nx, m.periodic_x)
    idx_z = _gather_cell_axis_indices(m.nz, deg, self.Nz, m.periodic_z)
    w3 = self._w3  # (p1_y, p1_z, p1_x)
    g_rho = np.zeros((m.ny_s_cells, m.nz, m.nx), dtype=np.float64)
    for ey in range(m.ny_s_cells):
        yb = int(m.s_cell_node_base[ey])
        vol = m.hx * float(m.s_cell_hy[ey]) * m.hz
        # Gather (nz, nx, p1_y, p1_z, p1_x)
        patch = g_ms_node[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
        g_rho[ey] = vol * np.sum(patch * w3[None, None, :, :, :], axis=(2, 3, 4))
    return g_rho


def _apply_solid_cell_hetero_cpu(
    self: Any,
    tctx: dict[str, Any],
    u1: Any,
    u2: Any,
    u3: Any,
    v1: Any | None,
    v2: Any | None,
    v3: Any | None,
    *,
    include_k: bool,
    include_d: bool,
) -> tuple[Any, Any, Any]:
    """Vectorized NumPy CPU operator for per-3D-cell isotropic ``(lambda, mu)`` fields."""
    m = self.model
    dt = self.backend.dtype
    deg = m.degree
    p1 = deg + 1
    d1 = self._d1
    d1_t = d1.T
    w3 = self._w3
    idx_x = _gather_cell_axis_indices(m.nx, deg, self.Nx, m.periodic_x)
    idx_z = _gather_cell_axis_indices(m.nz, deg, self.Nz, m.periodic_z)
    inv_hx, inv_hz = 1.0 / m.hx, 1.0 / m.hz
    gx_c = m.gx_node[idx_x]
    gz_c = m.gz_node[idx_z]
    cell_lame = tctx["cell_lame"]  # (ny_s_cells, nz, nx, 2)

    r1 = np.zeros((self.Ny_s, self.Nz, self.Nx), dtype=np.float64)
    r2 = np.zeros_like(r1)
    r3 = np.zeros_like(r1)
    do_d = bool(include_d and self._has_s_beta and v1 is not None)
    if not include_k and not do_d:
        return r1.astype(dt), r2.astype(dt), r3.astype(dt)

    def _eval_strains(
        f1: np.ndarray, f2: np.ndarray, f3: np.ndarray, yb: int, inv_hy: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c1 = f1[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
        c2 = f2[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
        c3 = f3[yb : yb + p1][:, idx_z, :][:, :, :, idx_x].transpose(1, 3, 0, 2, 4)
        e0 = (c1 @ d1_t) * inv_hx
        e1 = np.einsum("qb,efbzk->efqzk", d1, c2) * inv_hy
        e2 = np.einsum("qb,efybj->efyqj", d1, c3) * inv_hz
        e3 = (
            np.einsum("qb,efybj->efyqj", d1, c2) * inv_hz
            + np.einsum("qb,efbzk->efqzk", d1, c3) * inv_hy
        )
        e4 = np.einsum("qb,efybj->efyqj", d1, c1) * inv_hz + (c3 @ d1_t) * inv_hx
        e5 = np.einsum("qb,efbzk->efqzk", d1, c1) * inv_hy + (c2 @ d1_t) * inv_hx
        return e0, e1, e2, e3, e4, e5

    u1f = u1.astype(np.float64, copy=False) if include_k else None
    u2f = u2.astype(np.float64, copy=False) if include_k else None
    u3f = u3.astype(np.float64, copy=False) if include_k else None
    if do_d:
        assert v1 is not None and v2 is not None and v3 is not None
        v1f: Any | None = v1.astype(np.float64, copy=False)
        v2f: Any | None = v2.astype(np.float64, copy=False)
        v3f: Any | None = v3.astype(np.float64, copy=False)
    else:
        v1f = v2f = v3f = None
    if self.model.has_s_dir:
        if include_k:
            assert u1f is not None and u2f is not None and u3f is not None
            u1f = u1f * self._s_mask_h[0]
            u2f = u2f * self._s_mask_h[1]
            u3f = u3f * self._s_mask_h[2]
        if do_d:
            assert v1f is not None and v2f is not None and v3f is not None
            v1f = v1f * self._s_mask_h[0]
            v2f = v2f * self._s_mask_h[1]
            v3f = v3f * self._s_mask_h[2]

    for ey in range(m.ny_s_cells):
        yb = int(m.s_cell_node_base[ey])
        hy = float(m.s_cell_hy[ey])
        inv_hy = 1.0 / hy
        vol = m.hx * hy * m.hz
        lam = cell_lame[ey, :, :, 0][:, :, None, None, None]
        mu = cell_lame[ey, :, :, 1][:, :, None, None, None]
        two_mu = 2.0 * mu
        wq = w3[None, None, :, :, :] * vol

        s0 = s1 = s2 = s3 = s4 = s5 = None
        if include_k:
            assert u1f is not None and u2f is not None and u3f is not None
            e0, e1, e2, e3, e4, e5 = _eval_strains(u1f, u2f, u3f, yb, inv_hy)
            lt = lam * (e0 + e1 + e2)
            s0 = wq * (lt + two_mu * e0)
            s1 = wq * (lt + two_mu * e1)
            s2 = wq * (lt + two_mu * e2)
            s3 = wq * (mu * e3)
            s4 = wq * (mu * e4)
            s5 = wq * (mu * e5)
        if do_d:
            gy_c = m.s_gy_node[yb : yb + p1]
            g_sp = (
                gy_c[None, None, :, None, None]
                + gz_c[:, None, None, :, None]
                + gx_c[None, :, None, None, :]
            )
            if np.any(g_sp != 0.0):
                assert v1f is not None and v2f is not None and v3f is not None
                e0, e1, e2, e3, e4, e5 = _eval_strains(v1f, v2f, v3f, yb, inv_hy)
                wb = wq * (m.beta_sp * g_sp)
                lt = lam * (e0 + e1 + e2)
                if s0 is None:
                    s0 = wb * (lt + two_mu * e0)
                    s1 = wb * (lt + two_mu * e1)
                    s2 = wb * (lt + two_mu * e2)
                    s3 = wb * (mu * e3)
                    s4 = wb * (mu * e4)
                    s5 = wb * (mu * e5)
                else:
                    s0 = s0 + wb * (lt + two_mu * e0)
                    s1 = s1 + wb * (lt + two_mu * e1)
                    s2 = s2 + wb * (lt + two_mu * e2)
                    s3 = s3 + wb * (mu * e3)
                    s4 = s4 + wb * (mu * e4)
                    s5 = s5 + wb * (mu * e5)
        if s0 is None:
            continue
        assert (
            s1 is not None
            and s2 is not None
            and s3 is not None
            and s4 is not None
            and s5 is not None
        )

        # Transpose B^T sigma contraction back onto (nz, nx, p1_y, p1_z, p1_x)
        f1_c = (
            (s0 @ d1) * inv_hx
            + np.einsum("qa,efqzk->efazk", d1, s5) * inv_hy
            + np.einsum("qa,efyqj->efyaj", d1, s4) * inv_hz
        )
        f2_c = (
            (s5 @ d1) * inv_hx
            + np.einsum("qa,efqzk->efazk", d1, s1) * inv_hy
            + np.einsum("qa,efyqj->efyaj", d1, s3) * inv_hz
        )
        f3_c = (
            (s4 @ d1) * inv_hx
            + np.einsum("qa,efqzk->efazk", d1, s3) * inv_hy
            + np.einsum("qa,efyqj->efyaj", d1, s2) * inv_hz
        )
        # Scatter (nz, nx, p1_y, p1_z, p1_x) -> (p1_y, Nz, Nx)
        for iy in range(p1):
            np.add.at(
                r1[yb + iy],
                (idx_z[:, None, :, None], idx_x[None, :, None, :]),
                f1_c[:, :, iy, :, :],
            )
            np.add.at(
                r2[yb + iy],
                (idx_z[:, None, :, None], idx_x[None, :, None, :]),
                f2_c[:, :, iy, :, :],
            )
            np.add.at(
                r3[yb + iy],
                (idx_z[:, None, :, None], idx_x[None, :, None, :]),
                f3_c[:, :, iy, :, :],
            )

    if self.model.has_s_dir:
        r1 *= self._s_mask_h[0]
        r2 *= self._s_mask_h[1]
        r3 *= self._s_mask_h[2]
    return r1.astype(dt, copy=False), r2.astype(dt, copy=False), r3.astype(dt, copy=False)


def _check_cell_field_stability(
    self: Any, cell_lame: np.ndarray, cell_rho: np.ndarray
) -> str | None:
    """Certified Proposition 1 stability check for 3D heterogeneous ``(lambda, mu, rho)``."""
    lam = cell_lame[..., 0]
    mu = cell_lame[..., 1]
    k_bulk = lam + (2.0 / 3.0) * mu
    if not (np.all(np.isfinite(lam)) and np.all(np.isfinite(mu)) and np.all(np.isfinite(cell_rho))):
        return "Non-finite cell material values"
    if float(np.min(mu)) <= 0.0 or float(np.min(k_bulk)) <= 0.0 or float(np.min(cell_rho)) <= 0.0:
        return "Non-positive-definite isotropic elasticity (mu <= 0, K <= 0, or rho <= 0)"

    from wavesimfem.matrix_free.bounds_3d import (
        _collocated_gll_3d_elem_operators,
        _elem_stiffness_matrix_solid_3d,
    )
    from wavesimfem.numerics import RK4_STABILITY_RADIUS, coupled_spectral_radius

    m = self.model
    max_gx = float(np.max(m.gx_node)) if np.any(m.col_has_gx) else 0.0
    max_gz = float(np.max(m.gz_node)) if np.any(m.col_has_gz) else 0.0
    rk_s = 0.0
    rd_s = 0.0
    # Group by unique hy values for O(n_layers) certified Weyl bound
    unique_hy = np.unique(m.s_cell_hy)
    for hy in unique_hy:
        mask = np.abs(m.s_cell_hy - hy) <= 1e-12 * max(1.0, float(hy))
        ey_idx = np.nonzero(mask)[0]
        vol = m.hx * float(hy) * m.hz
        m_ref, d_dx, d_dy, d_dz = _collocated_gll_3d_elem_operators(m.hx, float(hy), m.hz, m.degree)
        inv_sqrt_m = np.repeat(1.0 / np.sqrt(vol * m_ref), 3)
        # PSD decomposition K_e = K_bulk * K_vol + mu * K_dev -> max(K/rho) & max(mu/rho)
        kb_max = float(np.max(k_bulk[ey_idx] / cell_rho[ey_idx]))
        mu_max = float(np.max(mu[ey_idx] / cell_rho[ey_idx]))
        lam_eff = kb_max - (2.0 / 3.0) * mu_max
        C_max = lame_voigt_3d(lam_eff, mu_max)
        ke = _elem_stiffness_matrix_solid_3d(m_ref, d_dx, d_dy, d_dz, vol, C_max)
        ke_hat = (inv_sqrt_m[:, None] * ke) * inv_sqrt_m[None, :]
        k_eig = float(np.linalg.eigvalsh(ke_hat)[-1])
        rk_s = max(rk_s, k_eig)
        # Sponge upper bound on these cells
        max_gy = 0.0
        for ey in ey_idx:
            yb = int(m.s_cell_node_base[ey])
            max_gy = max(max_gy, float(np.max(m.s_gy_node[yb : yb + m.degree + 1])))
        g_max = max_gx + max_gz + max_gy
        d_eig = m.alpha_sp * g_max + m.beta_sp * g_max * k_eig
        rd_s = max(rd_s, d_eig)

    # Combine with fluid & interface bounds from base model (fluid unchanged, min solid mass!)
    base_b = matrix_free_certified_bounds_3d(m)
    B_K = max(rk_s, float(base_b.get("stiffness_fluid", base_b["stiffness"])))
    B_D = max(rd_s, float(base_b.get("damping_fluid", base_b["damping"])))
    g_gamma = float(base_b["coupling"])
    if g_gamma > 0.0:
        # Conservative interface scaling for minimum cell density ratio relative to base
        min_rho_ratio = float(np.min(cell_rho / m.s_cell_rho[:, None, None]))
        g_gamma = g_gamma / math.sqrt(max(min_rho_ratio, 1e-30))
    omega = coupled_spectral_radius(B_K, B_D, g_gamma)
    dt_lim = RK4_STABILITY_RADIUS / omega if omega > 0.0 else float("inf")
    if self.dt <= dt_lim * (1.0 + 1e-12):
        return None
    return (
        f"Heterogeneous 3D trial violates Proposition 1 stability: "
        f"fixed dt={self.dt:.4e} > certified dt_limit={dt_lim:.4e}"
    )


def _prepare_cell_field_ctx(
    self: Any,
    cell_lame: np.ndarray,
    cell_rho: np.ndarray,
    *,
    load_p0: np.ndarray | None = None,
    load_u: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None = None,
) -> dict[str, Any]:
    bk = self.backend
    dt = bk.dtype
    ctx: dict[str, Any] = self._prepare_trial_ctx(
        self._basis_base.reshape(self.n_solid_regions, self._n_k_basis),
        np.ones(self.n_solid_regions, dtype=np.float64),
        np.zeros(self.n_solid_regions, dtype=np.float64),
        np.ones(self.n_fluid_regions, dtype=np.float64),
        np.ones(self.n_fluid_regions, dtype=np.float64),
    )
    ctx["cell_hetero"] = True
    ctx["cell_lame"] = np.ascontiguousarray(cell_lame, dtype=np.float64)
    ctx["cell_rho"] = np.ascontiguousarray(cell_rho, dtype=np.float64)
    ms_3d = self._assemble_cell_mass_3d(ctx["cell_rho"])
    if not np.all(np.isfinite(ms_3d)) or np.any(ms_3d <= 0.0):
        raise ValueError("cell_rho must produce strictly positive finite nodal mass")
    ctx["inv_ms"] = bk.from_host(1.0 / ms_3d)
    ctx["ms_alpha"] = (
        bk.from_host(self.model.alpha_sp * ms_3d) * self._s_g_tot_d
        if self.model.alpha_sp != 0.0
        else None
    )
    ctx["s_has_d_nondiag"] = bool(self._has_s_beta)
    if self.is_cuda:
        import cupy as cp

        ctx["d_s_D"] = cp.asarray(ctx["cell_lame"], dtype=dt)
    if load_p0 is not None:
        ctx["fp0_d"] = bk.from_host(np.ascontiguousarray(load_p0, dtype=np.float64))
    if load_u is not None:
        for k, key in enumerate(("fs1_d", "fs2_d", "fs3_d")):
            ctx[key] = (
                bk.from_host(np.ascontiguousarray(load_u[k], dtype=np.float64))
                if load_u[k] is not None
                else None
            )
    return ctx


def make_acoustic_point_load(
    self: Any,
    x0: float,
    y0: float,
    z0: float,
    width: float,
    amplitude: float = 1.0,
) -> np.ndarray:
    """Build physical fluid volume-source vector ``load_p0(Ny_f, Nz, Nx)`` for multi-shot FWI."""
    m = self.model
    if not self.has_fluid:
        raise ValueError("Model has no fluid phase for acoustic point source")
    for label, val in (("x0", x0), ("y0", y0), ("z0", z0), ("amplitude", amplitude)):
        if isinstance(val, (bool, np.bool_)) or not math.isfinite(float(val)):
            raise ValueError(f"{label} must be finite, got {val!r}")
    if (
        isinstance(width, (bool, np.bool_))
        or not math.isfinite(float(width))
        or float(width) <= 0.0
    ):
        raise ValueError(f"width must be finite and positive, got {width!r}")
    deg = m.degree
    x_nodes, _, y_nodes, z_nodes = node_coordinates_3d(m)

    dx = x_nodes - float(x0)
    if m.periodic_x and m.nx * m.hx > 0.0:
        lx = m.nx * m.hx
        dx = dx - lx * np.round(dx / lx)
    dz = z_nodes - float(z0)
    if m.periodic_z and m.nz * m.hz > 0.0:
        lz = m.nz * m.hz
        dz = dz - lz * np.round(dz / lz)
    dy = y_nodes - float(y0)

    sigma = float(width) / 3.0
    inv_2s2 = 0.5 / (sigma * sigma)
    gx = np.exp(-(dx * dx) * inv_2s2)
    gz = np.exp(-(dz * dz) * inv_2s2)
    gy = np.exp(-(dy * dy) * inv_2s2)
    # Physical integrated volume load: int phi_i * G(x) dV = w_vol_i * G(x_i)
    # In fluid, wy_p = (vol_y / K) * w_y -> recover pure geometric volume weight!
    wy_geom = np.zeros(self.Ny_f, dtype=np.float64)
    w1 = self._gll_w
    for ey in range(m.ny_f_cells):
        yb = int(m.f_cell_node_base[ey])
        wy_geom[yb : yb + deg + 1] += float(m.f_cell_hy[ey]) * w1
    vol_3d = wy_geom[:, None, None] * m.wz[None, :, None] * m.wx[None, None, :]
    g3 = gy[:, None, None] * gz[None, :, None] * gx[None, None, :]
    # Normalize Gaussian spatial integral to unit monopole strength
    denom = float(np.sum(g3 * vol_3d))
    if denom > 0.0:
        load: np.ndarray = (float(amplitude) / denom) * (g3 * vol_3d) * self._f_mask_h
        return load
    zeros: np.ndarray = np.zeros_like(g3)
    return zeros


def forward_cell_field(
    self: Any,
    cell_lame: Any,
    cell_rho: Any | None = None,
    *,
    source_waveform: Any | None = None,
    load_p0: np.ndarray | None = None,
    load_u: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None = None,
    check_stability: bool = True,
) -> Any:
    """Differentiable 3D forward pass over per-cell isotropic ``(lambda, mu)`` and ``rho`` fields.

    Parameters
    ----------
    cell_lame : torch.Tensor
        Shape ``(ny_s_cells, nz, nx, 2)`` containing ``(lambda, mu)`` per 3D solid cell [Pa].
    cell_rho : torch.Tensor, optional
        Shape ``(ny_s_cells, nz, nx)`` containing density per 3D solid cell [kg/m^3].
        Defaults to the base model's solid cell densities.
    source_waveform : np.ndarray or torch.Tensor, optional
        Stage-sampled source table ``(n_steps, 4)`` or ``(n_steps, 4, 2)`` (or 1D ``(n_steps,)``).
    load_p0 : np.ndarray, optional
        Override physical fluid volume load ``(Ny_f, Nz, Nx)`` for multi-shot FWI.
    load_u : tuple of 3 optional np.ndarray, optional
        Override physical solid volume loads ``(fs1, fs2, fs3)``.
    """
    import torch

    from wavesimfem.autograd import StabilityBoundError, _wrap_torch_cuda_stream

    m = self.model
    if not self.has_solid:
        raise ValueError("forward_cell_field requires a solid phase")
    if np.any(self._s_reg_has_visco):
        raise ValueError("forward_cell_field does not support viscoelastic solid regions (Cv != 0)")
    if isinstance(source_waveform, torch.Tensor) and source_waveform.requires_grad:
        raise ValueError(
            "forward_cell_field does not support differentiating with respect to "
            "source_waveform; detach source_waveform or use forward() for source inversion."
        )
    if self.has_pres_field and (source_waveform is not None or load_p0 is not None):
        raise ValueError(
            "Overriding source_waveform or load_p0 with a Dirichlet-lifted acoustic_pressure "
            "source is not supported in forward_cell_field; use acoustic_volume or "
            "acoustic_normal_acceleration."
        )
    expected_lame = (m.ny_s_cells, m.nz, m.nx, 2)
    expected_rho = (m.ny_s_cells, m.nz, m.nx)
    t_dtype = torch.float32 if self.precision == "single" else torch.float64
    t_dev = torch.device(f"cuda:{self.device_id}") if self.is_cuda else torch.device("cpu")

    if cell_rho is None:
        rho_default = np.broadcast_to(m.s_cell_rho[:, None, None], expected_rho).copy()
        cell_rho_t = torch.as_tensor(rho_default, dtype=t_dtype, device=t_dev)
    else:
        cell_rho_t = cell_rho

    if tuple(cell_lame.shape) != expected_lame:
        raise ValueError(f"cell_lame must have shape {expected_lame}, got {tuple(cell_lame.shape)}")
    if tuple(cell_rho_t.shape) != expected_rho:
        raise ValueError(f"cell_rho must have shape {expected_rho}, got {tuple(cell_rho_t.shape)}")

    def _snapshot_load_array(arr: Any, label: str, expected: tuple[int, int, int]) -> np.ndarray:
        if isinstance(arr, torch.Tensor):
            if arr.requires_grad:
                raise ValueError(
                    f"forward_cell_field does not support differentiating with respect to "
                    f"{label}; detach {label} before passing."
                )
            out = np.array(
                arr.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy(),
                dtype=np.float64,
                copy=True,
                order="C",
            )
        else:
            out = np.array(arr, dtype=np.float64, copy=True, order="C")
        if out.shape != expected:
            raise ValueError(f"{label} must have shape {expected}, got {out.shape}")
        if not np.all(np.isfinite(out)):
            raise ValueError(f"{label} must contain only finite values")
        return out

    lp0_snap: np.ndarray | None = None
    if load_p0 is not None:
        if not self.has_fluid:
            raise ValueError("load_p0 requires a fluid phase")
        lp0_snap = _snapshot_load_array(load_p0, "load_p0", (self.Ny_f, self.Nz, self.Nx))
    lu_snap: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None = None
    if load_u is not None:
        if not isinstance(load_u, (tuple, list)) or len(load_u) != 3:
            raise ValueError("load_u must be a 3-element tuple/list of optional arrays")
        expected_u = (self.Ny_s, self.Nz, self.Nx)
        lu_list: list[np.ndarray | None] = []
        for k, lu_k in enumerate(load_u):
            lu_list.append(
                None if lu_k is None else _snapshot_load_array(lu_k, f"load_u[{k}]", expected_u)
            )
        lu_snap = (lu_list[0], lu_list[1], lu_list[2])

    if source_waveform is None:
        src_tbl = self._default_src_table
    else:
        sw = (
            source_waveform.detach().to(device="cpu", dtype=torch.float64).numpy()
            if isinstance(source_waveform, torch.Tensor)
            else np.asarray(source_waveform, dtype=np.float64)
        )
        if sw.ndim == 1:
            if sw.shape != (self.n_steps,):
                raise ValueError(
                    f"Expected 1D source_waveform shape {(self.n_steps,)}, got {sw.shape}"
                )
            src_tbl = np.zeros((self.n_steps, 4, 2), dtype=np.float64)
            src_tbl[:, :, 0] = sw[:, None]
        elif sw.ndim == 2:
            if sw.shape != (self.n_steps, 4):
                raise ValueError(
                    f"Expected 2D source_waveform shape {(self.n_steps, 4)}, got {sw.shape}"
                )
            src_tbl = np.zeros((self.n_steps, 4, 2), dtype=np.float64)
            src_tbl[:, :, 0] = sw
        elif (
            sw.ndim == 3
            and sw.shape[0] == self.n_steps
            and sw.shape[1] == 4
            and sw.shape[2] in (1, 2)
        ):
            src_tbl = np.asarray(sw, dtype=np.float64)
        else:
            raise ValueError(
                f"Expected source_waveform shape {(self.n_steps,)}, {(self.n_steps, 4)}, "
                f"or {(self.n_steps, 4, 2)}, got {sw.shape}"
            )

    solver = self

    if TYPE_CHECKING:

        class _TorchFnBase:
            @classmethod
            def apply(cls, *args: Any, **kwargs: Any) -> Any: ...
    else:
        _TorchFnBase = torch.autograd.Function

    class _CellFieldAdjointFn3D(_TorchFnBase):
        @staticmethod
        def forward(ctx: Any, lame_in: Any, rho_in: Any) -> Any:
            lame_np = lame_in.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
            rho_np = rho_in.detach().to(device="cpu", dtype=torch.float64).contiguous().numpy()
            msg: str | None = (
                "Non-finite source_waveform" if not np.all(np.isfinite(src_tbl)) else None
            )
            if msg is None and check_stability:
                msg = solver._check_cell_field_stability(lame_np, rho_np)
            if msg is not None:
                if solver.out_of_box_mode == "raise":
                    raise StabilityBoundError(msg)
                ctx.oob = True
                ctx.oob_mode = solver.out_of_box_mode
                ctx.lame_meta = (lame_in.shape, lame_in.dtype, lame_in.device)
                ctx.rho_meta = (rho_in.shape, rho_in.dtype, rho_in.device)
                fill_val = float("inf") if solver.out_of_box_mode == "inf" else float("nan")
                return torch.full(solver._out_shape, fill_val, dtype=t_dtype, device=t_dev)

            ctx.oob = False
            ctx.lame_np = lame_np
            ctx.rho_np = rho_np
            ctx.lame_meta = (lame_in.shape, lame_in.dtype, lame_in.device)
            ctx.rho_meta = (rho_in.shape, rho_in.dtype, rho_in.device)

            bk = solver.backend
            xp = bk.xp
            dt = bk.dtype
            with bk.context():
                stream_ctx = (
                    _wrap_torch_cuda_stream(
                        xp, torch.cuda.current_stream(solver.device_id), solver.device_id
                    )
                    if solver.is_cuda
                    else nullcontext()
                )
                with stream_ctx:
                    tctx = solver._prepare_cell_field_ctx(
                        lame_np, rho_np, load_p0=lp0_snap, load_u=lu_snap
                    )
                    out_dev = xp.zeros(solver._out_shape, dtype=dt)
                    st = solver._zeros_state()
                    p_int = (
                        xp.zeros((solver.Ny_f, solver.Nz, solver.Nx), dtype=dt)
                        if solver.need_p_int
                        else None
                    )
                    out_dev[0] = solver._sample_row_dev(st, p_int, 0, None)
                    ckpts: list[tuple[list[Any], Any | None]] = []
                    K = solver.checkpoint_every
                    rep = max(50, solver.n_steps // 10)
                    for step_idx in range(solver.n_steps):
                        if step_idx % K == 0:
                            ckpts.append(
                                (
                                    solver._copy_state(st),
                                    p_int.copy() if p_int is not None else None,
                                )
                            )
                        st, p_int, _ = solver._rk4_step_forward(
                            tctx, st, p_int, src_tbl[step_idx], record_stages=False
                        )
                        step = step_idx + 1
                        if step % solver.sample_every == 0:
                            out_dev[step // solver.sample_every] = solver._sample_row_dev(
                                st, p_int, step, None
                            )
                        if step % rep == 0 or step == solver.n_steps:
                            extra = (out_dev,) if step == solver.n_steps else ()
                            if not _arrays_finite(solver.is_cuda, *st, p_int, *extra):
                                raise NonFiniteStateError(
                                    "Non-finite cell-field adjoint forward state "
                                    f"at step {step}/{solver.n_steps}"
                                )
                    ctx.ckpts = ckpts
                    if solver.is_cuda:
                        return cast(Any, torch).from_dlpack(xp.ascontiguousarray(out_dev))
                    return torch.from_numpy(np.ascontiguousarray(out_dev)).clone()

        @staticmethod
        def backward(ctx: Any, grad_output: Any) -> tuple[Any, Any]:
            need_lame, need_rho = ctx.needs_input_grad
            if ctx.oob:
                g_fill = 0.0 if getattr(ctx, "oob_mode", "nan") == "inf" else float("nan")
                gl = (
                    torch.full(
                        ctx.lame_meta[0],
                        g_fill,
                        dtype=ctx.lame_meta[1],
                        device=ctx.lame_meta[2],
                    )
                    if need_lame
                    else None
                )
                gr = (
                    torch.full(
                        ctx.rho_meta[0],
                        g_fill,
                        dtype=ctx.rho_meta[1],
                        device=ctx.rho_meta[2],
                    )
                    if need_rho
                    else None
                )
                return gl, gr

            bk = solver.backend
            xp = bk.xp
            dt = bk.dtype
            dt_s = dt.type
            alpha_sp = solver.model.alpha_sp

            g_out_t = (
                grad_output.detach().to(device=t_dev, dtype=t_dtype).contiguous()
                if solver.is_cuda
                else None
            )
            with bk.context():
                stream_ctx = (
                    _wrap_torch_cuda_stream(
                        xp, torch.cuda.current_stream(solver.device_id), solver.device_id
                    )
                    if solver.is_cuda
                    else nullcontext()
                )
                with stream_ctx:
                    if solver.is_cuda:
                        assert g_out_t is not None
                        grad_dev = xp.from_dlpack(g_out_t)
                    else:
                        grad_dev = (
                            grad_output.detach()
                            .to(device="cpu", dtype=t_dtype)
                            .contiguous()
                            .numpy()
                        )
                    tctx = solver._prepare_cell_field_ctx(
                        ctx.lame_np, ctx.rho_np, load_p0=lp0_snap, load_u=lu_snap
                    )
                    g_y = grad_dev.reshape(solver._out_shape)
                    if not _arrays_finite(solver.is_cuda, g_y):
                        raise NonFiniteStateError(
                            "Non-finite grad_output passed to cell-field adjoint backward"
                        )
                    rep = max(50, solver.n_steps // 10)
                    g_lame_d = (
                        xp.zeros((m.ny_s_cells, m.nz, m.nx, 2), dtype=xp.float64)
                        if need_lame
                        else None
                    )
                    g_ms_node_d = (
                        xp.zeros((solver.Ny_s, solver.Nz, solver.Nx), dtype=xp.float64)
                        if need_rho
                        else None
                    )
                    lam = solver._zeros_state()
                    lam_I = (
                        xp.zeros((solver.Ny_f, solver.Nz, solver.Nx), dtype=dt)
                        if solver.need_p_int
                        else None
                    )
                    dt6 = dt_s(solver.dt / 6.0)
                    w_st = (dt_s(1.0), dt_s(2.0), dt_s(2.0), dt_s(1.0))
                    a_prev = (
                        dt_s(0.0),
                        dt_s(0.5 * solver.dt),
                        dt_s(0.5 * solver.dt),
                        dt_s(solver.dt),
                    )
                    K = solver.checkpoint_every
                    ckpts = ctx.ckpts

                    for seg_idx in range(len(ckpts) - 1, -1, -1):
                        seg_start = seg_idx * K
                        seg_end = min(solver.n_steps, seg_start + K)
                        st_cur, I_cur = ckpts[seg_idx]
                        st_cur = solver._copy_state(st_cur)
                        I_cur = I_cur.copy() if I_cur is not None else None
                        seg_stages = []
                        seg_end_I = []
                        for s_idx_step in range(seg_start, seg_end):
                            st_cur, I_cur, st_list = solver._rk4_step_forward(
                                tctx,
                                st_cur,
                                I_cur,
                                src_tbl[s_idx_step],
                                record_stages=True,
                                save_au=need_rho,
                                save_ap=False,
                            )
                            seg_stages.append(st_list)
                            seg_end_I.append(I_cur)

                        for loc in range(seg_end - seg_start - 1, -1, -1):
                            step_idx = seg_start + loc
                            step = step_idx + 1
                            stages = seg_stages.pop()
                            end_I = seg_end_I.pop()
                            if step % solver.sample_every == 0:
                                solver._inject_sensor(
                                    lam,
                                    lam_I,
                                    g_y[step // solver.sample_every],
                                    end_I,
                                    step,
                                    None,
                                    None,
                                    None,
                                )
                            z_bar = solver._copy_state(lam)
                            k_bar = [(dt6 * a) if a is not None else None for a in lam]
                            for j in (3, 2, 1, 0):
                                s_j, a_u_j, _ = stages[j]
                                s_bar, nu_v, _ = solver._rhs_adjoint(tctx, k_bar)
                                if solver.need_p_int and lam_I is not None:
                                    s_bar[6] += (dt6 * w_st[j]) * lam_I * solver._f_mask_d
                                if nu_v is not None:
                                    nv1, nv2, nv3 = nu_v
                                    su1, su2, su3, sv1, sv2, sv3 = (
                                        s_j[0],
                                        s_j[1],
                                        s_j[2],
                                        s_j[3],
                                        s_j[4],
                                        s_j[5],
                                    )
                                    if g_lame_d is not None:
                                        solver._accum_solid_strain_grad(
                                            su1,
                                            su2,
                                            su3,
                                            nv1,
                                            nv2,
                                            nv3,
                                            g_lame_d,
                                            param_mode=4,
                                            weight_mode=0,
                                        )
                                        if solver._has_s_beta:
                                            solver._accum_solid_strain_grad(
                                                sv1,
                                                sv2,
                                                sv3,
                                                nv1,
                                                nv2,
                                                nv3,
                                                g_lame_d,
                                                param_mode=4,
                                                weight_mode=1,
                                            )
                                    if g_ms_node_d is not None and a_u_j is not None:
                                        au1, au2, au3 = a_u_j
                                        g_ms_node_d -= (
                                            nv1.astype(xp.float64) * au1.astype(xp.float64)
                                            + nv2.astype(xp.float64) * au2.astype(xp.float64)
                                            + nv3.astype(xp.float64) * au3.astype(xp.float64)
                                        )
                                        if alpha_sp != 0.0:
                                            g_ms_node_d -= (
                                                alpha_sp * solver._s_g_tot_d.astype(xp.float64)
                                            ) * (
                                                nv1.astype(xp.float64) * sv1.astype(xp.float64)
                                                + nv2.astype(xp.float64) * sv2.astype(xp.float64)
                                                + nv3.astype(xp.float64) * sv3.astype(xp.float64)
                                            )
                                for idx in range(8):
                                    if z_bar[idx] is not None:
                                        z_bar[idx] += s_bar[idx]
                                if j > 0:
                                    c_lam = dt6 * w_st[j - 1]
                                    c_prev = a_prev[j]
                                    k_bar = [
                                        (c_lam * lam[idx] + c_prev * s_bar[idx])
                                        if lam[idx] is not None
                                        else None
                                        for idx in range(8)
                                    ]
                            lam = z_bar
                            bwd_step = solver.n_steps - step_idx
                            if (
                                bwd_step % rep == 0
                                and bwd_step < solver.n_steps
                                and not _arrays_finite(
                                    solver.is_cuda, *lam, lam_I, g_lame_d, g_ms_node_d
                                )
                            ):
                                raise NonFiniteStateError(
                                    "Non-finite cell-field adjoint backward state or gradient "
                                    f"at step {step}/{solver.n_steps}"
                                )

                    if not _arrays_finite(solver.is_cuda, *lam, lam_I, g_lame_d, g_ms_node_d):
                        raise NonFiniteStateError(
                            "Non-finite cell-field adjoint backward state or accumulated gradient"
                        )

                    g_lame_out = None
                    if g_lame_d is not None:
                        g_lame_h = bk.to_host(g_lame_d)
                        g_lame_out = torch.as_tensor(
                            g_lame_h, dtype=ctx.lame_meta[1], device=ctx.lame_meta[2]
                        ).reshape(ctx.lame_meta[0])
                    g_rho_out = None
                    if g_ms_node_d is not None:
                        g_rho_h = solver._reduce_cell_mass_grad_3d(bk.to_host(g_ms_node_d))
                        g_rho_out = torch.as_tensor(
                            g_rho_h, dtype=ctx.rho_meta[1], device=ctx.rho_meta[2]
                        ).reshape(ctx.rho_meta[0])
                    return g_lame_out, g_rho_out

    return _CellFieldAdjointFn3D.apply(cell_lame, cell_rho_t)
