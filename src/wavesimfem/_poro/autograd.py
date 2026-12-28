"""Checkpointed PyTorch reverse-mode discrete adjoint for Biot poroelasticity (CPU & CUDA).

Supports 2D and 3D structured layered (matrix-free tensor-product GLL) and
unstructured (per-region sparse COO) :class:`PoroWaveModel` instances.
Uses ``torch.utils.checkpoint`` over segments of ``checkpoint_every`` leapfrog
steps for ``O(sqrt(N_steps))`` memory with exact discrete reverse-mode gradients
through:
  - Per-region ``stiffness_scale``, ``lame_scale``, ``lame_params``, ``voigt_scale``,
    ``voigt_C``, ``density_scale``, ``damping_scale``, ``fluid_bulk_scale``,
    ``fluid_density_scale``, ``source_waveform``
  - Per-region Biot-specific ``porosity_scale``, ``tortuosity_scale``, ``grain_bulk_scale``
  - Biot-Gassmann coupling (``alpha_B`` scalar or anisotropic tensor, ``M``, ``m_biot``, ``rho_bulk``)
  - Isotropic & rotated anisotropic permeability/tortuosity tensors
  - Passive JKD viscous & Champoux-Allard gas-saturated thermal relaxation poles
  - Kelvin-Voigt frame damping ``Cv``, ALID sponges, radiation BCs, and imperfect ``kappa_s``
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import numpy as np
import scipy.sparse as sp

from wavesimfem._autograd.helpers import StabilityBoundError, _import_torch
from wavesimfem._poro.explicit import _build_source_tables, _SparsePoroBackend, _StructuredMFBackend
from wavesimfem._poro.model import PoroWaveModel
from wavesimfem._poro.physics import eval_graded_poro_at_s, eval_poro_params_at_coords
from wavesimfem._unstructured.assembly import (
    build_sponge_evaluator,
    compute_element_lumped_mass,
    resolve_lumping,
)
from wavesimfem._unstructured.types import _DimOps
from wavesimfem.device import CPU_DEVICE, DeviceInfo, select_device
from wavesimfem.materials import sampled_time_grid
from wavesimfem.spec import resolve_unstructured_regions

# Upper-triangular Voigt index tables matching _voigt6_to_3x3 (2D) & voigt21_to_matrix (3D)
_VOIGT_PAIRS_2D: tuple[tuple[int, int], ...] = (
    (0, 0),
    (0, 1),
    (0, 2),
    (1, 1),
    (1, 2),
    (2, 2),
)
_VOIGT_PAIRS_3D: tuple[tuple[int, int], ...] = tuple((i, j) for i in range(6) for j in range(i, 6))


def _csr_to_torch_coo(mat: sp.csr_matrix, device: Any, dtype: Any) -> Any:
    torch = _import_torch()
    coo = mat.tocoo()
    if coo.nnz == 0:
        idx = torch.zeros((2, 0), dtype=torch.int64, device=device)
        vals = torch.zeros((0,), dtype=dtype, device=device)
    else:
        idx = torch.as_tensor(
            np.vstack([coo.row, coo.col]).astype(np.int64, copy=False),
            dtype=torch.int64,
            device=device,
        )
        vals = torch.as_tensor(np.array(coo.data, copy=True), dtype=dtype, device=device)
    ctx = (
        torch.sparse.check_sparse_tensor_invariants(False)
        if hasattr(torch.sparse, "check_sparse_tensor_invariants")
        else contextlib.nullcontext()
    )
    with ctx:
        return torch.sparse_coo_tensor(
            idx, vals, size=coo.shape, dtype=dtype, device=device
        ).coalesce()


def _spmm_vec(mat_t: Any, vec_t: Any) -> Any:
    torch = _import_torch()
    if mat_t.shape[0] == 0 or mat_t.shape[1] == 0:
        return torch.zeros((mat_t.shape[0],), dtype=vec_t.dtype, device=vec_t.device)
    return torch.sparse.mm(mat_t, vec_t.unsqueeze(1)).squeeze(1)


def _invert_spd_batch_t(A: Any, free_2d: Any) -> Any:
    """Differentiable closed-form 2x2 / 3x3 SPD inverse with Dirichlet projection (cuBLAS-free)."""
    torch = _import_torch()
    dim = A.shape[-1]
    eye = torch.eye(dim, dtype=A.dtype, device=A.device)
    F = free_2d
    M = A * (F.unsqueeze(-1) * F.unsqueeze(-2)) + (1.0 - F).unsqueeze(-1) * eye.unsqueeze(0)
    if dim == 2:
        a00, a01 = M[:, 0, 0], M[:, 0, 1]
        a10, a11 = M[:, 1, 0], M[:, 1, 1]
        det = a00 * a11 - a01 * a10
        inv_d = torch.where(det > 0.0, 1.0 / torch.clamp(det, min=1e-30), torch.zeros_like(det))
        row0 = torch.stack([a11 * inv_d, -a01 * inv_d], dim=-1)
        row1 = torch.stack([-a10 * inv_d, a00 * inv_d], dim=-1)
        inv = torch.stack([row0, row1], dim=-2)
    else:
        a00, a01, a02 = M[:, 0, 0], M[:, 0, 1], M[:, 0, 2]
        a10, a11, a12 = M[:, 1, 0], M[:, 1, 1], M[:, 1, 2]
        a20, a21, a22 = M[:, 2, 0], M[:, 2, 1], M[:, 2, 2]
        c00 = a11 * a22 - a12 * a21
        c01 = -(a10 * a22 - a12 * a20)
        c02 = a10 * a21 - a11 * a20
        c10 = -(a01 * a22 - a02 * a21)
        c11 = a00 * a22 - a02 * a20
        c12 = -(a00 * a21 - a01 * a20)
        c20 = a01 * a12 - a02 * a11
        c21 = -(a00 * a12 - a02 * a10)
        c22 = a00 * a11 - a01 * a10
        det = a00 * c00 + a01 * c01 + a02 * c02
        inv_d = torch.where(det > 0.0, 1.0 / torch.clamp(det, min=1e-30), torch.zeros_like(det))
        row0 = torch.stack([c00 * inv_d, c10 * inv_d, c20 * inv_d], dim=-1)
        row1 = torch.stack([c01 * inv_d, c11 * inv_d, c21 * inv_d], dim=-1)
        row2 = torch.stack([c02 * inv_d, c12 * inv_d, c22 * inv_d], dim=-1)
        inv = torch.stack([row0, row1, row2], dim=-2)
    return inv * (F.unsqueeze(-1) * F.unsqueeze(-2))


def _lame_to_voigt_t(lam: Any, mu: Any, dim: int) -> Any:
    """Differentiably map ``(lam, mu)`` tensors of shape ``(...)`` -> Voigt matrix ``(..., nv, nv)``."""
    torch = _import_torch()
    z = torch.zeros_like(lam)
    p = lam + 2.0 * mu
    if dim == 2:
        r0 = torch.stack([p, lam, z], dim=-1)
        r1 = torch.stack([lam, p, z], dim=-1)
        r2 = torch.stack([z, z, mu], dim=-1)
        return torch.stack([r0, r1, r2], dim=-2)
    r0 = torch.stack([p, lam, lam, z, z, z], dim=-1)
    r1 = torch.stack([lam, p, lam, z, z, z], dim=-1)
    r2 = torch.stack([lam, lam, p, z, z, z], dim=-1)
    r3 = torch.stack([z, z, z, mu, z, z], dim=-1)
    r4 = torch.stack([z, z, z, z, mu, z], dim=-1)
    r5 = torch.stack([z, z, z, z, z, mu], dim=-1)
    return torch.stack([r0, r1, r2, r3, r4, r5], dim=-2)


def _voigt_vec_to_mat_t(v: Any, dim: int) -> Any:
    """Differentiably map upper-triangular Voigt vector ``(..., n_voigt)`` -> ``(..., nv, nv)``."""
    torch = _import_torch()
    nv = 3 if dim == 2 else 6
    pairs = _VOIGT_PAIRS_2D if dim == 2 else _VOIGT_PAIRS_3D
    grid: list[list[Any]] = [[None for _ in range(nv)] for _ in range(nv)]
    for k, (i, j) in enumerate(pairs):
        entry = v[..., k]
        grid[i][j] = entry
        grid[j][i] = entry
    return torch.stack([torch.stack(row, dim=-1) for row in grid], dim=-2)


def _mat_to_voigt_vec_t(C: Any, dim: int) -> Any:
    """Extract upper-triangular Voigt entries ``(..., n_voigt)`` from ``(..., nv, nv)``."""
    torch = _import_torch()
    pairs = _VOIGT_PAIRS_2D if dim == 2 else _VOIGT_PAIRS_3D
    return torch.stack([C[..., i, j] for i, j in pairs], dim=-1)


def _kb_from_C_t(C: Any, dim: int) -> Any:
    """Differentiable Voigt bulk modulus ``Kb`` matching PoroSCM & physics.py."""
    if dim == 3:
        return (
            C[..., 0, 0]
            + C[..., 1, 1]
            + C[..., 2, 2]
            + 2.0 * (C[..., 0, 1] + C[..., 0, 2] + C[..., 1, 2])
        ) / 9.0
    c11, c12, c22, c66 = C[..., 0, 0], C[..., 0, 1], C[..., 1, 1], C[..., 2, 2]
    c23 = c22 - 2.0 * c66
    return (c11 + 2.0 * c22 + 4.0 * c12 + 2.0 * c23) / 9.0


def _alpha_B_voigt_t(C: Any, inv_Kg: Any, dim: int) -> Any:
    """Differentiable Cheng (1997) Biot-Willis Voigt vector ``(..., nv)``."""
    torch = _import_torch()
    eye_v = torch.as_tensor(
        [1.0, 1.0, 0.0] if dim == 2 else [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        dtype=C.dtype,
        device=C.device,
    )
    if dim == 3:
        s_bulk = torch.sum(C * eye_v, dim=-1)
    else:
        c11, c12, c16 = C[..., 0, 0], C[..., 0, 1], C[..., 0, 2]
        c22, c26, c66 = C[..., 1, 1], C[..., 1, 2], C[..., 2, 2]
        c23 = c22 - 2.0 * c66
        s_bulk = torch.stack([c11 + 2.0 * c12, c12 + c22 + c23, c16 + c26], dim=-1)
    return eye_v - s_bulk * (inv_Kg.unsqueeze(-1) / 3.0)


class PoroDifferentiableDelegate:
    """Internal PyTorch differentiable Biot poroelastic delegate for ``DifferentiableWaveSolver``."""

    def __init__(
        self,
        model: PoroWaveModel,
        *,
        device: DeviceInfo | str | None = None,
        precision: str = "double",
        max_stiffness_scale: float = 2.0,
        min_density_scale: float = 0.5,
        max_damping_scale: float = 2.0,
        max_fluid_bulk_scale: float = 2.0,
        min_fluid_density_scale: float = 0.5,
        cfl: float | None = None,
        dt: float | None = None,
        n_steps: int | None = None,
        sample_every: int | None = None,
        checkpoint_every: int | None = None,
        out_of_box_mode: str = "raise",
        parameterization: str = "auto",
    ) -> None:
        torch = _import_torch()
        self.model = model
        self.cfg = model.cfg
        self.dim = int(model.dim)
        self.nv = 3 if self.dim == 2 else 6
        self.n_voigt = 6 if self.dim == 2 else 21
        self.precision = str(precision).strip().lower()
        self.out_of_box_mode = out_of_box_mode
        self.parameterization = str(parameterization).strip().lower()
        if self.parameterization == "auto":
            self.parameterization = "scalar"

        if isinstance(device, DeviceInfo):
            self.device_info = device
        else:
            req = self.cfg.get("device", "auto") if device is None else str(device)
            self.device_info = CPU_DEVICE if req == "cpu" else select_device(str(req))
        self.is_cuda = bool(self.device_info.is_gpu)
        self.device_id = (
            int(self.device_info.device.split(":", 1)[1])
            if (self.is_cuda and ":" in self.device_info.device)
            else (0 if self.is_cuda else -1)
        )
        self.t_device = (
            torch.device(f"cuda:{self.device_id}") if self.is_cuda else torch.device("cpu")
        )
        self.t_dtype = torch.float32 if self.precision == "single" else torch.float64

        self.is_structured = not model.is_unstructured
        self.engine = "poro_matrix_free_torch" if self.is_structured else "poro_sparse_torch"
        self.observable = str(model.observable)
        self.n_sensors = len(model.sensor_coords)
        self.need_p_int = False
        self._has_pres_field = bool(model.pres_dir_idx is not None and len(model.pres_dir_idx) > 0)

        all_regs = list(model.summary["all_regions"])
        self.solid_regions = [r for r in all_regs if not r.get("is_acoustic", False)]
        self.fluid_regions = [
            r for r in all_regs if r.get("is_acoustic", False) or r.get("is_poroelastic", False)
        ]
        self.n_solid_regions = len(self.solid_regions)
        self.n_fluid_regions = len(self.fluid_regions)
        self._solid_reg_idx = {str(r["name"]): i for i, r in enumerate(self.solid_regions)}
        self._fluid_reg_idx = {str(r["name"]): i for i, r in enumerate(self.fluid_regions)}
        self._sreg_to_freg = [
            self._fluid_reg_idx[str(r["name"])] if r.get("is_poroelastic", False) else -1
            for r in self.solid_regions
        ]
        self._freg_to_sreg = [
            self._solid_reg_idx[str(r["name"])] if r.get("is_poroelastic", False) else -1
            for r in self.fluid_regions
        ]

        # Baseline per-solid-region Voigt C0 & isotropic flag
        self._sreg_iso = [
            bool(r.get("frame_isotropic", True))
            if r.get("is_poroelastic", False)
            else (str(r.get("material_model", "isotropic")).lower() == "isotropic")
            for r in self.solid_regions
        ]
        s_C0_reg = np.zeros((max(self.n_solid_regions, 1), self.nv, self.nv), dtype=np.float64)
        s_lam0_reg = np.zeros(max(self.n_solid_regions, 1), dtype=np.float64)
        s_mu0_reg = np.zeros(max(self.n_solid_regions, 1), dtype=np.float64)
        for ri, reg in enumerate(self.solid_regions):
            if "C_mat" in reg:
                C_m = np.asarray(reg["C_mat"], dtype=np.float64)
            else:
                lm, mu = float(reg["lmbda"]), float(reg["mu"])
                if self.dim == 2:
                    C_m = np.array([[lm + 2 * mu, lm, 0.0], [lm, lm + 2 * mu, 0.0], [0.0, 0.0, mu]])
                else:
                    from wavesimfem.constitutive_3d import lame_voigt_3d

                    C_m = lame_voigt_3d(lm, mu)
            s_C0_reg[ri] = C_m
            if self._sreg_iso[ri]:
                s_lam0_reg[ri] = float(reg.get("lmbda", C_m[0, 1]))
                s_mu0_reg[ri] = float(reg.get("mu", reg.get("Ns", C_m[-1, -1])))
        self._sreg_C0 = torch.as_tensor(
            s_C0_reg[: self.n_solid_regions], dtype=self.t_dtype, device=self.t_device
        )
        self._sreg_lam0 = torch.as_tensor(
            s_lam0_reg[: self.n_solid_regions], dtype=self.t_dtype, device=self.t_device
        )
        self._sreg_mu0 = torch.as_tensor(
            s_mu0_reg[: self.n_solid_regions], dtype=self.t_dtype, device=self.t_device
        )

        # Compute conservative box-safe explicit stability limit
        if self.is_structured:
            bk_cpu: Any = _StructuredMFBackend(model, np, is_gpu=False, dtype=np.float64)
        else:
            bk_cpu = _SparsePoroBackend(
                model, model.ensure_sparse_operators(), np, is_gpu=False, dtype=np.float64
            )
        omega_0, gamma_0 = bk_cpu.compute_stability_bounds()
        speed_boost = math.sqrt(
            max(max_stiffness_scale, max_fluid_bulk_scale, 1.0)
            / max(min(min_density_scale, min_fluid_density_scale, 1.0), 1e-12)
        )
        omega_box = omega_0 * speed_boost
        gamma_box = gamma_0 * (max(max_damping_scale, 1.0) / max(min_density_scale, 1e-12))
        self.dt_limit = 4.0 / (
            math.sqrt(gamma_box * gamma_box + 4.0 * omega_box * omega_box) + gamma_box
        )
        self.box_bounds = {
            "max_stiffness_scale": max_stiffness_scale,
            "min_density_scale": min_density_scale,
            "max_damping_scale": max_damping_scale,
            "max_fluid_bulk_scale": max_fluid_bulk_scale,
            "min_fluid_density_scale": min_fluid_density_scale,
            "dt_limit": self.dt_limit,
        }

        cfl_val = float(self.cfg.get("CFL") or 0.7) if cfl is None else float(cfl)
        req_dt = (
            float(dt)
            if dt is not None
            else (
                float(self.cfg["dt"]) if self.cfg.get("dt") is not None else cfl_val * self.dt_limit
            )
        )
        if req_dt > self.dt_limit * (1.0 + 1e-12):
            raise StabilityBoundError(
                f"Requested dt={req_dt:g} exceeds poroelastic autograd box limit {self.dt_limit:g}"
            )
        layout_any: Any = model.layout
        if n_steps is not None:
            self.dt = float(req_dt)
            self.n_steps = int(n_steps)
            self.sample_every = int(sample_every) if sample_every is not None else 1
        else:
            dt_g, ns_g, str_g = sampled_time_grid(self.cfg, layout_any, req_dt)
            self.dt = float(dt_g)
            self.n_steps = int(ns_g)
            self.sample_every = int(sample_every) if sample_every is not None else int(str_g)
        self.n_samples = self.n_steps // self.sample_every + 1
        self.times = np.arange(self.n_samples, dtype=np.float64) * (self.sample_every * self.dt)
        self.checkpoint_every = (
            int(checkpoint_every)
            if checkpoint_every is not None
            else max(1, math.isqrt(max(self.n_steps, 1)))
        )
        self._out_shape = (
            (self.n_samples, self.n_sensors)
            if self.observable == "pressure"
            else (self.n_samples, self.n_sensors, self.dim)
        )

        # Default source tables
        s_u, s_p, s_pdir = _build_source_tables(model, self.dt, self.n_steps)
        self._s_u_base = s_u
        self._s_p_base = s_p
        self._s_pdir_base = s_pdir
        self._default_src_table = (
            s_u
            if s_u is not None
            else (
                s_p
                if s_p is not None
                else (s_pdir if s_pdir is not None else np.zeros(self.n_steps + 1))
            )
        )

        # Upload sensor sparse matrices to PyTorch device
        self._S_u_t = (
            _csr_to_torch_coo(model.S_u, self.t_device, self.t_dtype)
            if model.S_u is not None
            else None
        )
        self._S_p_t = (
            _csr_to_torch_coo(model.S_p, self.t_device, self.t_dtype)
            if model.S_p is not None
            else None
        )
        self._S_q_t = (
            _csr_to_torch_coo(model.S_q_pts, self.t_device, self.t_dtype)
            if model.S_q_pts is not None
            else None
        )
        self._sensor_is_poro_t = (
            torch.as_tensor(model.sensor_is_poro, dtype=torch.bool, device=self.t_device)
            if model.sensor_is_poro is not None
            else None
        )
        self._sensor_phi_base = (
            torch.as_tensor(model.sensor_phi, dtype=self.t_dtype, device=self.t_device)
            if model.sensor_phi is not None
            else None
        )

        # Thermal relaxation pole tables (shared by structured & unstructured)
        self.n_th_groups = len(model.thermal_groups)
        self._th_weights_t = [
            torch.as_tensor(
                np.array(g.weights, copy=True), dtype=self.t_dtype, device=self.t_device
            )
            for g in model.thermal_groups
        ]
        self._th_poles_t = [
            torch.as_tensor(np.array(g.poles, copy=True), dtype=self.t_dtype, device=self.t_device)
            for g in model.thermal_groups
        ]

        if self.is_structured:
            self._init_structured()
        else:
            self._init_unstructured()

    # ------------------------------------------------------------------
    # Structured initialization
    # ------------------------------------------------------------------
    def _init_structured(self) -> None:
        torch = _import_torch()
        assert self.model.mf_data is not None
        mf = self.model.mf_data
        dev, dt = self.t_device, self.t_dtype
        self.mf = mf
        self.p1 = mf.degree + 1
        self.n_s_rows = len(mf.s_row_node_base)
        self.n_p_rows = len(mf.p_row_node_base)
        self.D1 = torch.as_tensor(np.array(mf.gll_D1, copy=True), dtype=dt, device=dev)
        self.D1_T = self.D1.transpose(0, 1).contiguous()
        self.gw = torch.as_tensor(np.array(mf.gll_weights, copy=True), dtype=dt, device=dev)
        self.inv_hx = 1.0 / float(mf.hx)
        self.inv_hz = (1.0 / float(mf.hz)) if self.dim == 3 else 0.0

        ny_list = self.model.layout.ny_per_region
        hy_list = self.model.layout.h_y_per_region
        all_regs = list(self.model.summary["all_regions"])
        s_row_reg: list[int] = []
        p_row_reg: list[int] = []
        for reg, ny_r in zip(all_regs, ny_list, strict=True):
            rname = str(reg["name"])
            if not reg.get("is_acoustic", False):
                s_row_reg.extend([self._solid_reg_idx[rname]] * int(ny_r))
            if reg.get("is_acoustic", False) or reg.get("is_poroelastic", False):
                p_row_reg.extend([self._fluid_reg_idx[rname]] * int(ny_r))
        self._s_row_sreg = torch.as_tensor(s_row_reg, dtype=torch.int64, device=dev)
        self._p_row_freg = torch.as_tensor(p_row_reg, dtype=torch.int64, device=dev)
        s_row_freg = [self._sreg_to_freg[i] for i in s_row_reg]
        p_row_sreg = [self._freg_to_sreg[i] for i in p_row_reg]
        self._s_row_freg = torch.as_tensor(s_row_freg, dtype=torch.int64, device=dev)
        self._p_row_sreg = torch.as_tensor(p_row_sreg, dtype=torch.int64, device=dev)

        gll_nodes = mf.gll_nodes
        s_phi = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_rho_s = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_rho_f = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_Kb = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_lam = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_mu = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_inv_Kg = np.zeros((self.n_s_rows, self.p1), dtype=np.float64)
        s_is_po = np.zeros(self.n_s_rows, dtype=bool)
        s_aniso_bw = np.zeros(self.n_s_rows, dtype=bool)

        p_phi = np.ones((self.n_p_rows, self.p1), dtype=np.float64)
        p_alpha = np.ones((self.n_p_rows, self.p1), dtype=np.float64)
        p_alpha_vec = np.ones((self.n_p_rows, self.p1, self.dim), dtype=np.float64)
        p_Kf = np.zeros((self.n_p_rows, self.p1), dtype=np.float64)
        p_Kb = np.zeros((self.n_p_rows, self.p1), dtype=np.float64)
        p_inv_Kg = np.zeros((self.n_p_rows, self.p1), dtype=np.float64)
        p_rho_f0 = np.zeros((self.n_p_rows, self.p1), dtype=np.float64)
        p_aniso_bw = np.zeros(self.n_p_rows, dtype=bool)

        sc_r = 0
        pc_r = 0
        for reg, ny_r, hy_r in zip(all_regs, ny_list, hy_list, strict=True):
            is_fl = bool(reg.get("is_acoustic", False))
            is_po = bool(reg.get("is_poroelastic", False))
            if is_po:
                if reg.get("is_graded", False):
                    g_sp = reg["graded_spec"]
                    c_top = float(g_sp["coord_top"])
                    span = max(c_top - float(g_sp["coord_bot"]), 1e-30)
                    y_q = (
                        float(reg["y_bot"])
                        + np.arange(int(ny_r), dtype=np.float64)[:, None] * float(hy_r)
                        + float(hy_r) * gll_nodes[None, :]
                    )
                    for iy in range(int(ny_r)):
                        s_is_po[sc_r] = True
                        for a in range(self.p1):
                            s_val = float(np.clip((c_top - y_q[iy, a]) / span, 0.0, 1.0))
                            ev_pt = eval_graded_poro_at_s(reg, s_val)
                            kg = ev_pt.get("K_grain")
                            inv_kg = (1.0 / float(kg)) if kg is not None else 0.0
                            s_phi[sc_r, a] = float(ev_pt["phi"])
                            s_rho_s[sc_r, a] = float(ev_pt["rho_s"])
                            s_rho_f[sc_r, a] = float(ev_pt["rho_f"])
                            s_Kb[sc_r, a] = float(ev_pt["Kb"])
                            s_mu[sc_r, a] = float(ev_pt["Ns"])
                            s_lam[sc_r, a] = float(ev_pt["Kb"]) - (2.0 / 3.0) * float(ev_pt["Ns"])
                            s_inv_Kg[sc_r, a] = inv_kg
                            p_phi[pc_r, a] = float(ev_pt["phi"])
                            p_alpha[pc_r, a] = float(ev_pt["alpha"])
                            p_alpha_vec[pc_r, a] = float(ev_pt["alpha"])
                            p_Kf[pc_r, a] = float(ev_pt["Kf"])
                            p_Kb[pc_r, a] = float(ev_pt["Kb"])
                            p_inv_Kg[pc_r, a] = inv_kg
                            p_rho_f0[pc_r, a] = float(ev_pt["rho_f"])
                        sc_r += 1
                        pc_r += 1
                else:
                    kg = reg.get("K_grain")
                    inv_kg = (1.0 / float(kg)) if kg is not None else 0.0
                    abw = bool(reg.get("has_aniso_alpha_B", False))
                    avec = np.asarray(
                        reg.get("alpha_vec", np.full(self.dim, float(reg["alpha"]))),
                        dtype=np.float64,
                    )
                    for _ in range(int(ny_r)):
                        s_is_po[sc_r] = True
                        s_aniso_bw[sc_r] = abw
                        s_phi[sc_r] = float(reg["phi"])
                        s_rho_s[sc_r] = float(reg["rho_s"])
                        s_rho_f[sc_r] = float(reg["rho_f"])
                        s_Kb[sc_r] = float(reg["Kb"])
                        s_mu[sc_r] = float(reg["Ns"])
                        s_lam[sc_r] = float(reg["Kb"]) - (2.0 / 3.0) * float(reg["Ns"])
                        s_inv_Kg[sc_r] = inv_kg
                        p_aniso_bw[pc_r] = abw
                        p_phi[pc_r] = float(reg["phi"])
                        p_alpha[pc_r] = float(reg["alpha"])
                        p_alpha_vec[pc_r] = avec[None, :]
                        p_Kf[pc_r] = float(reg["Kf"])
                        p_Kb[pc_r] = float(reg["Kb"])
                        p_inv_Kg[pc_r] = inv_kg
                        p_rho_f0[pc_r] = float(reg["rho_f"])
                        sc_r += 1
                        pc_r += 1
            elif is_fl:
                for _ in range(int(ny_r)):
                    p_Kf[pc_r] = float(reg["K"])
                    p_rho_f0[pc_r] = float(reg["rho"])
                    pc_r += 1
            else:
                for _ in range(int(ny_r)):
                    s_rho_s[sc_r] = float(reg["rho"])
                    if "lmbda" in reg and "mu" in reg:
                        s_lam[sc_r] = float(reg["lmbda"])
                        s_mu[sc_r] = float(reg["mu"])
                    sc_r += 1

        self._normal_voigt_mask = torch.as_tensor(
            [1.0, 1.0, 0.0] if self.dim == 2 else [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            dtype=dt,
            device=dev,
        )
        self._s_phi0 = torch.as_tensor(s_phi, dtype=dt, device=dev)
        self._s_rho_s0 = torch.as_tensor(s_rho_s, dtype=dt, device=dev)
        self._s_rho_f0 = torch.as_tensor(s_rho_f, dtype=dt, device=dev)
        self._s_Kb0 = torch.as_tensor(s_Kb, dtype=dt, device=dev)
        self._s_lam0 = torch.as_tensor(s_lam, dtype=dt, device=dev)
        self._s_mu0 = torch.as_tensor(s_mu, dtype=dt, device=dev)
        self._s_inv_Kg0 = torch.as_tensor(s_inv_Kg, dtype=dt, device=dev)
        self._s_is_po = torch.as_tensor(s_is_po, dtype=torch.bool, device=dev)
        self._s_aniso_bw = torch.as_tensor(s_aniso_bw, dtype=torch.bool, device=dev)

        self._p_phi0 = torch.as_tensor(p_phi, dtype=dt, device=dev)
        self._p_alpha0 = torch.as_tensor(p_alpha, dtype=dt, device=dev)
        self._p_alpha_vec0 = torch.as_tensor(p_alpha_vec, dtype=dt, device=dev)
        self._p_Kf0 = torch.as_tensor(p_Kf, dtype=dt, device=dev)
        self._p_Kb0 = torch.as_tensor(p_Kb, dtype=dt, device=dev)
        self._p_inv_Kg0 = torch.as_tensor(p_inv_Kg, dtype=dt, device=dev)
        self._p_rho_f0 = torch.as_tensor(p_rho_f0, dtype=dt, device=dev)
        self._p_is_po = torch.as_tensor(mf.p_row_is_poro, dtype=torch.bool, device=dev)
        self._p_aniso_bw = torch.as_tensor(p_aniso_bw, dtype=torch.bool, device=dev)

        bk = _StructuredMFBackend(self.model, np, is_gpu=False, dtype=np.float64)
        self._s_inv_hy = torch.as_tensor(bk._s_inv_hy, dtype=dt, device=dev)
        self._p_inv_hy = torch.as_tensor(bk._p_inv_hy, dtype=dt, device=dev)
        self._s_vol = torch.as_tensor(bk._s_vol, dtype=dt, device=dev)
        self._p_vol = torch.as_tensor(bk._p_vol, dtype=dt, device=dev)
        self._s_gsp = torch.as_tensor(bk._s_gsp, dtype=dt, device=dev)
        self._p_gsp = torch.as_tensor(bk._p_gsp, dtype=dt, device=dev)
        self._s_C0 = torch.as_tensor(mf.s_row_C, dtype=dt, device=dev)
        self._s_Cv0 = (
            torch.as_tensor(mf.s_row_Cv, dtype=dt, device=dev) if mf.s_row_Cv is not None else None
        )
        self._p_b0 = torch.as_tensor(mf.p_row_b, dtype=dt, device=dev)
        self._p_inv_M0 = torch.as_tensor(mf.p_row_inv_M, dtype=dt, device=dev)
        self._p_m0 = torch.as_tensor(mf.p_row_m, dtype=dt, device=dev)
        self._p_rho_f_row0 = torch.as_tensor(mf.p_row_rho_f, dtype=dt, device=dev)
        self._s_rho_row0 = torch.as_tensor(mf.s_row_rho, dtype=dt, device=dev)
        self._s_alphaB_row0 = torch.as_tensor(mf.s_row_alpha_B, dtype=dt, device=dev)
        self._p_alphaB_row0 = torch.as_tensor(mf.p_row_alpha_B, dtype=dt, device=dev)

        self.has_aniso_pores = bool(
            self.model.has_anisotropic_pores
            and mf.p_row_m_vec is not None
            and mf.p_row_b_vec is not None
            and mf.p_row_jkd_idx_vec is not None
            and mf.p_row_pore_R is not None
        )
        self._p_m_vec0 = (
            torch.as_tensor(mf.p_row_m_vec, dtype=dt, device=dev)
            if self.has_aniso_pores and mf.p_row_m_vec is not None
            else None
        )
        self._p_b_vec0 = (
            torch.as_tensor(mf.p_row_b_vec, dtype=dt, device=dev)
            if self.has_aniso_pores and mf.p_row_b_vec is not None
            else None
        )
        self._p_jkd_idx_vec = (
            torch.as_tensor(mf.p_row_jkd_idx_vec, dtype=torch.int64, device=dev)
            if self.has_aniso_pores and mf.p_row_jkd_idx_vec is not None
            else None
        )
        self._p_pore_R = (
            torch.as_tensor(mf.p_row_pore_R, dtype=dt, device=dev)
            if self.has_aniso_pores and mf.p_row_pore_R is not None
            else None
        )
        self.has_aniso_ab = bool(self.model.has_aniso_alpha_B)
        # Map each p_row -> s_row for matching anisotropic C on poro rows
        p_to_s_row = np.full(self.n_p_rows, -1, dtype=np.int64)
        s_base_to_row = {int(mf.s_row_node_base[ir]): ir for ir in range(self.n_s_rows)}
        for ip in range(self.n_p_rows):
            sb = int(mf.p_row_s_node_base[ip])
            if sb >= 0 and sb in s_base_to_row:
                p_to_s_row[ip] = s_base_to_row[sb]
        self._p_to_s_row = torch.as_tensor(p_to_s_row, dtype=torch.int64, device=dev)

        # Thermal relaxation per-(group, fluid_region) lumped mass weights for differentiable scaling
        self._s_th_by_gf: list[list[tuple[int, Any]]] = [[] for _ in range(self.n_th_groups)]
        if self.n_th_groups > 0 and mf.M_p_th_by_grp is not None:
            # Build per-fluid-region thermal mass weights by reusing GLL weights on rows
            # (matches M_p_th_by_grp identically at unit scale while scaling as s_phi / s_fbulk!)
            for g_i in range(self.n_th_groups):
                m_g_full = torch.as_tensor(mf.M_p_th_by_grp[g_i], dtype=dt, device=dev)
                # Find contributing gas fluid region(s)
                gas_fregs = [
                    fi for fi, r in enumerate(self.fluid_regions) if r.get("is_gas_jca", False)
                ]
                if len(gas_fregs) == 1:
                    self._s_th_by_gf[g_i].append((gas_fregs[0], m_g_full))
                else:
                    # Partition exact node mass across gas regions using per-region c_th
                    w_tot = torch.zeros_like(m_g_full)
                    per_r: list[tuple[int, Any]] = []
                    for fi in gas_fregs:
                        reg = self.fluid_regions[fi]
                        mask_r = (self._p_row_freg == fi).to(dt)[:, None]
                        cth_r = mask_r * float(reg.get("c_th", 0.0))
                        m_r = self._scatter_p_scalar(self._p_vol * self._expand_y(cth_r))
                        per_r.append((fi, m_r))
                        w_tot = w_tot + m_r
                    scale_fix = torch.where(
                        w_tot > 0.0,
                        m_g_full / torch.clamp(w_tot, min=1e-30),
                        torch.zeros_like(m_g_full),
                    )
                    for fi, m_r in per_r:
                        self._s_th_by_gf[g_i].append((fi, m_r * scale_fix))

        self._s_flat_idx = torch.as_tensor(bk._s_flat_idx, dtype=torch.int64, device=dev)
        self._p_flat_idx = torch.as_tensor(bk._p_flat_idx, dtype=torch.int64, device=dev)
        self._ps_flat_idx = torch.as_tensor(bk._ps_flat_idx, dtype=torch.int64, device=dev)
        self._sp_flat_idx = torch.as_tensor(bk._sp_flat_idx, dtype=torch.int64, device=dev)
        self._poro_pt_idx = torch.as_tensor(bk._poro_pt_idx, dtype=torch.int64, device=dev)
        self._poro_s_target = torch.as_tensor(bk._poro_s_target, dtype=torch.int64, device=dev)

        self._free_s_2d = torch.as_tensor(
            mf.free_s_grid.reshape(self.model.n_solid_nodes, self.dim), dtype=dt, device=dev
        )
        self._free_p_1d = torch.as_tensor(mf.free_p_grid.ravel(), dtype=dt, device=dev)
        self._w_area_flat = torch.as_tensor(bk._w_area.ravel(), dtype=dt, device=dev)
        self._D_p_rad_extra = torch.as_tensor(
            np.maximum(
                mf.D_p_diag_grid.ravel()
                - bk._scatter_p_scalar(
                    mf.alpha_sp * bk._p_gsp * bk._p_vol * bk._expand_p_y(mf.p_row_inv_M)
                ),
                0.0,
            ),
            dtype=dt,
            device=dev,
        )

        self.max_poles = bk.max_poles
        self._jkd_w_tab = torch.as_tensor(bk._jkd_w_tab, dtype=dt, device=dev)
        self._jkd_th_tab = torch.as_tensor(bk._jkd_th_tab, dtype=dt, device=dev)
        self._p_jkd_idx = torch.as_tensor(mf.p_row_jkd_idx, dtype=torch.int64, device=dev)

        self._F_u = (
            torch.as_tensor(
                self.model.F_u_vec.reshape(self.model.n_solid_nodes, self.dim), dtype=dt, device=dev
            )
            if self.model.F_u_vec is not None
            else None
        )
        self._F_p = (
            torch.as_tensor(self.model.F_p_vec, dtype=dt, device=dev)
            if self.model.F_p_vec is not None
            else None
        )
        self._pdir_idx = (
            torch.as_tensor(self.model.pres_dir_idx, dtype=torch.int64, device=dev)
            if self.model.pres_dir_idx is not None and len(self.model.pres_dir_idx) > 0
            else None
        )
        self._pdir_vals = (
            torch.as_tensor(self.model.pres_dir_vals, dtype=dt, device=dev)
            if self._pdir_idx is not None and self.model.pres_dir_vals is not None
            else None
        )
        self._cell_shape_s = bk._cell_shape_s()
        self._cell_shape_p = bk._cell_shape_p()
        self.q_shape = bk.q_shape

    # ------------------------------------------------------------------
    # Unstructured per-region initialization
    # ------------------------------------------------------------------
    def _init_unstructured(self) -> None:
        torch = _import_torch()
        dev, dt = self.t_device, self.t_dtype
        ops = self.model.ensure_sparse_operators()
        self._ops = ops
        dim = self.dim
        N_u = self.model.n_solid_all_dofs
        N_p = self.model.n_fluid_all_dofs

        self._G_p_t = tuple(_csr_to_torch_coo(g, dev, dt) for g in ops.G_p)
        self._G_p_T_t = tuple(_csr_to_torch_coo(g.T.tocsr(), dev, dt) for g in ops.G_p)
        self._free_s_u = torch.as_tensor(self.model.free_s_mask, dtype=dt, device=dev)
        self._free_p_u = torch.as_tensor(self.model.free_p_mask, dtype=dt, device=dev)
        self._q_vol = torch.as_tensor(ops.q_vol, dtype=dt, device=dev)
        self._q_rho_f0 = torch.as_tensor(ops.q_rho_f, dtype=dt, device=dev)
        self._q_m0 = torch.as_tensor(ops.q_m, dtype=dt, device=dev)
        self._q_b0 = torch.as_tensor(ops.q_b, dtype=dt, device=dev)
        self._q_alpha_sp = torch.as_tensor(ops.q_alpha_sp, dtype=dt, device=dev)
        self._q_jkd_idx = torch.as_tensor(ops.q_jkd_idx, dtype=torch.int64, device=dev)
        poro_mask = ops.q_s_node >= 0
        self._u_poro_pt = torch.as_tensor(np.flatnonzero(poro_mask), dtype=torch.int64, device=dev)
        self._u_poro_sn = torch.as_tensor(ops.q_s_node[poro_mask], dtype=torch.int64, device=dev)

        self.has_aniso_pores = bool(
            self.model.has_anisotropic_pores
            and ops.q_m_vec is not None
            and ops.q_b_vec is not None
            and ops.q_jkd_idx_vec is not None
            and ops.q_pore_R is not None
        )
        self._q_m_vec0 = (
            torch.as_tensor(ops.q_m_vec, dtype=dt, device=dev)
            if self.has_aniso_pores and ops.q_m_vec is not None
            else None
        )
        self._q_b_vec0 = (
            torch.as_tensor(ops.q_b_vec, dtype=dt, device=dev)
            if self.has_aniso_pores and ops.q_b_vec is not None
            else None
        )
        self._q_jkd_idx_vec = (
            torch.as_tensor(ops.q_jkd_idx_vec, dtype=torch.int64, device=dev)
            if self.has_aniso_pores and ops.q_jkd_idx_vec is not None
            else None
        )
        self._q_pore_R = (
            torch.as_tensor(ops.q_pore_R, dtype=dt, device=dev)
            if self.has_aniso_pores and ops.q_pore_R is not None
            else None
        )
        self.has_aniso_ab = bool(self.model.has_aniso_alpha_B)

        self.max_poles = max((len(g.poles) for g in self.model.jkd_groups), default=0)
        n_grp = len(self.model.jkd_groups) + 1
        w_tab = np.zeros((n_grp, self.max_poles), dtype=np.float64)
        th_tab = np.zeros((n_grp, self.max_poles), dtype=np.float64)
        for gi, grp in enumerate(self.model.jkd_groups, start=1):
            L = len(grp.poles)
            w_tab[gi, :L] = grp.weights
            th_tab[gi, :L] = grp.poles
        self._jkd_w_tab = torch.as_tensor(w_tab, dtype=dt, device=dev)
        self._jkd_th_tab = torch.as_tensor(th_tab, dtype=dt, device=dev)

        self._imp_ia = torch.as_tensor(ops.imp_idx_a, dtype=torch.int64, device=dev)
        self._imp_ib = torch.as_tensor(ops.imp_idx_b, dtype=torch.int64, device=dev)
        self._imp_wk = torch.as_tensor(ops.imp_w_kappa, dtype=dt, device=dev)
        self._F_u = (
            torch.as_tensor(self.model.F_u_vec, dtype=dt, device=dev)
            if self.model.F_u_vec is not None
            else None
        )
        self._F_p = (
            torch.as_tensor(self.model.F_p_vec, dtype=dt, device=dev)
            if self.model.F_p_vec is not None
            else None
        )
        self._pdir_idx = (
            torch.as_tensor(self.model.pres_dir_idx, dtype=torch.int64, device=dev)
            if self.model.pres_dir_idx is not None and len(self.model.pres_dir_idx) > 0
            else None
        )
        self._pdir_vals = (
            torch.as_tensor(self.model.pres_dir_vals, dtype=dt, device=dev)
            if self._pdir_idx is not None and self.model.pres_dir_vals is not None
            else None
        )

        # Assemble exact per-region unstructured operator decomposition (K_u, D_u, Q_unit, C_if, M_u_vol, M_p_vol, q_freg/sreg)
        mesh = self.model.mesh
        spec = self.model.spec
        assert mesh is not None and spec is not None
        if dim == 2:
            from wavesimfem._unstructured.elements_2d import OPS_2D

            dim_ops: _DimOps = OPS_2D
        else:
            from wavesimfem._unstructured.elements_3d import OPS_3D

            dim_ops = OPS_3D
        binding = resolve_unstructured_regions(spec, mesh)
        cell_tag_to_reg = dict(binding.cell_tag_to_region)
        region_tags = {str(r["name"]): tag for tag, r in cell_tag_to_reg.items()}
        sponge_eval, sponge_region_tags = build_sponge_evaluator(
            spec.sponge, mesh, region_tags, dim=dim
        )
        alpha_sp = float(self.cfg.get("absorb_alpha", 0.0))
        beta_sp = float(self.cfg.get("absorb_beta", 0.0))
        lumping = resolve_lumping(mesh.cell_type, spec.lumping, dim=dim)
        vquad = dim_ops.volume_quad(mesh.cell_type, False)
        nquad = dim_ops.nodal_quad(mesh.cell_type, lumping)
        n_loc = mesh.cells.shape[1]

        tag_to_cells: dict[int, list[int]] = {}
        for ci, ct in enumerate(mesh.cell_tags):
            tag_to_cells.setdefault(int(ct), []).append(ci)
        p_cell_pos = {int(ci): pos for pos, ci in enumerate(self.model.fluid_cells)}
        p_cell_conn = self.model.fluid_cell_conn
        assert p_cell_conn is not None
        global_to_solid = self.model.global_to_solid

        K_sreg_list: list[sp.csr_matrix] = [
            sp.csr_matrix((N_u, N_u), dtype=np.float64) for _ in range(self.n_solid_regions)
        ]
        D_cv_sreg_list: list[sp.csr_matrix] = [
            sp.csr_matrix((N_u, N_u), dtype=np.float64) for _ in range(self.n_solid_regions)
        ]
        D_sp_sreg_list: list[sp.csr_matrix] = [
            sp.csr_matrix((N_u, N_u), dtype=np.float64) for _ in range(self.n_solid_regions)
        ]
        Q_unit_sreg_list: list[sp.csr_matrix] = [
            sp.csr_matrix((N_u, N_p), dtype=np.float64) for _ in range(self.n_solid_regions)
        ]
        Q_alpha0_total = sp.csr_matrix((N_u, N_p), dtype=np.float64)
        M_u_vol_sreg = np.zeros((self.n_solid_regions, N_u), dtype=np.float64)
        M_u_spvol_sreg = np.zeros((self.n_solid_regions, N_u), dtype=np.float64)
        M_p_vol_freg = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)
        M_p_spvol_freg = np.zeros((self.n_fluid_regions, N_p), dtype=np.float64)

        n_q = len(ops.q_vol)
        q_freg = np.zeros(n_q, dtype=np.int64)
        q_sreg = np.full(n_q, -1, dtype=np.int64)
        q_is_po = np.zeros(n_q, dtype=bool)
        q_phi0 = np.ones(n_q, dtype=np.float64)
        q_alpha0 = np.ones(n_q, dtype=np.float64)
        q_alpha_vec0 = np.ones((n_q, dim), dtype=np.float64)
        q_Kf0 = np.ones(n_q, dtype=np.float64)
        q_Kb0 = np.zeros(n_q, dtype=np.float64)
        q_inv_Kg0 = np.zeros(n_q, dtype=np.float64)
        q_rho_f0_u = np.zeros(n_q, dtype=np.float64)

        # Save mesh geometry handles for optional lazy Voigt basis construction
        self._u_mesh_ctx = (
            mesh,
            dim_ops,
            cell_tag_to_reg,
            tag_to_cells,
            vquad,
            global_to_solid,
            sponge_eval,
            sponge_region_tags,
            beta_sp,
            p_cell_pos,
            p_cell_conn,
        )
        self._u_voigt_basis: list[list[Any]] | None = None
        self._u_voigt_sp_basis: list[list[Any]] | None = None
        self._u_q_voigt_basis: list[list[Any]] | None = None
        self._u_q_voigt_T_basis: list[list[Any]] | None = None

        # Solid-active cells per region
        for tag, reg in sorted(cell_tag_to_reg.items()):
            if reg.get("is_acoustic", False):
                continue
            c_idx = np.asarray(tag_to_cells.get(tag, []), dtype=np.int64)
            if len(c_idx) == 0:
                continue
            rname = str(reg["name"])
            sr = self._solid_reg_idx[rname]
            is_po = bool(reg.get("is_poroelastic", False))
            in_sp = (not sponge_region_tags) or (tag in sponge_region_tags)
            chunk = max(1, dim_ops.solid_chunk_size(n_loc))
            k_ch, dcv_ch, dsp_ch, qu_ch, qa_ch = [], [], [], [], []
            for st in range(0, len(c_idx), chunk):
                sub = c_idx[st : st + chunk]
                E = len(sub)
                g_nodes = mesh.cells[sub]
                s_nodes = global_to_solid[g_nodes]
                coords_e = mesh.nodes[g_nodes]
                detJ, grads = dim_ops.eval_detJ_and_grads(coords_e, vquad)
                wdet = detJ * vquad.w[None, :]
                pts_q = np.einsum("qa,ead->eqd", vquad.N, coords_e)
                g_q = sponge_eval(pts_q) if in_sp else np.zeros((E, len(vquad.w)))
                B = dim_ops.build_strain_B(grads, E, len(vquad.w), n_loc)
                vol_nod = compute_element_lumped_mass(
                    lumping,
                    1.0,
                    None,
                    coords_e,
                    nod_quad=nquad,
                    ops=dim_ops,
                    N_m=vquad.N,
                    wdet_m=wdet,
                    cell_type=mesh.cell_type,
                    phase_label="solid",
                )
                g_nod = sponge_eval(coords_e) if in_sp else np.zeros((E, n_loc))
                nd = dim * n_loc
                s_dofs = (
                    s_nodes[:, :, None] * dim + np.arange(dim, dtype=np.int64)[None, None, :]
                ).reshape(E, nd)
                rr = np.repeat(s_dofs, nd, axis=1).ravel()
                cc = np.tile(s_dofs, (1, nd)).ravel()

                vol_rep = np.broadcast_to(vol_nod[:, :, None], (E, n_loc, dim)).reshape(E, nd)
                np.add.at(M_u_vol_sreg[sr], s_dofs.ravel(), vol_rep.ravel())
                if alpha_sp > 0.0 and in_sp:
                    spv_rep = np.broadcast_to(
                        (alpha_sp * g_nod * vol_nod)[:, :, None], (E, n_loc, dim)
                    ).reshape(E, nd)
                    np.add.at(M_u_spvol_sreg[sr], s_dofs.ravel(), spv_rep.ravel())

                if is_po:
                    ev_q = eval_poro_params_at_coords(reg, pts_q)
                    C_q = ev_q["C_mat"]
                    Ke = np.einsum("eq,eqia,eqij,eqjb->eab", wdet, B, C_q, B, optimize=True)
                    k_ch.append(sp.csr_matrix((Ke.ravel(), (rr, cc)), shape=(N_u, N_u)))
                    if "Cv_mat" in ev_q and np.any(ev_q["Cv_mat"] != 0.0):
                        De_cv = np.einsum(
                            "eq,eqia,eqij,eqjb->eab", wdet, B, ev_q["Cv_mat"], B, optimize=True
                        )
                        dcv_ch.append(sp.csr_matrix((De_cv.ravel(), (rr, cc)), shape=(N_u, N_u)))
                    if beta_sp > 0.0 and np.any(g_q > 0.0):
                        De_sp = np.einsum(
                            "eq,eqia,eqij,eqjb->eab", beta_sp * g_q * wdet, B, C_q, B, optimize=True
                        )
                        dsp_ch.append(sp.csr_matrix((De_sp.ravel(), (rr, cc)), shape=(N_u, N_u)))
                    p_nodes = np.array(
                        [p_cell_conn[p_cell_pos[int(ci)]] for ci in sub], dtype=np.int64
                    )
                    qr = np.repeat(s_dofs, n_loc, axis=1).ravel()
                    qc = np.tile(p_nodes, (1, nd)).ravel()
                    div_u = np.zeros((E, len(vquad.w), nd), dtype=np.float64)
                    for d_i in range(dim):
                        div_u[:, :, d_i::dim] = grads[d_i]
                    Qu_e = np.einsum("eq,eqa,qb->eab", wdet, div_u, vquad.N, optimize=True)
                    qu_ch.append(sp.csr_matrix((Qu_e.ravel(), (qr, qc)), shape=(N_u, N_p)))
                    if reg.get("has_aniso_alpha_B", False):
                        b_ab = np.einsum("eqi,eqia->eqa", ev_q["alpha_B_voigt"], B)
                        Qa_e = np.einsum("eq,eqa,qb->eab", wdet, b_ab, vquad.N, optimize=True)
                    else:
                        Qa_e = np.einsum(
                            "eq,eqa,qb->eab", wdet * ev_q["alpha_B"], div_u, vquad.N, optimize=True
                        )
                    qa_ch.append(sp.csr_matrix((Qa_e.ravel(), (qr, qc)), shape=(N_u, N_p)))
                else:
                    C_r = self._sreg_C0[sr].cpu().numpy()
                    Ke = np.einsum("eq,eqia,ij,eqjb->eab", wdet, B, C_r, B, optimize=True)
                    k_ch.append(sp.csr_matrix((Ke.ravel(), (rr, cc)), shape=(N_u, N_u)))
                    Cv_r = reg.get("Cv_mat")
                    if Cv_r is not None and np.any(Cv_r != 0.0):
                        De_cv = np.einsum("eq,eqia,ij,eqjb->eab", wdet, B, Cv_r, B, optimize=True)
                        dcv_ch.append(sp.csr_matrix((De_cv.ravel(), (rr, cc)), shape=(N_u, N_u)))
                    if beta_sp > 0.0 and np.any(g_q > 0.0):
                        De_sp = np.einsum(
                            "eq,eqia,ij,eqjb->eab", beta_sp * g_q * wdet, B, C_r, B, optimize=True
                        )
                        dsp_ch.append(sp.csr_matrix((De_sp.ravel(), (rr, cc)), shape=(N_u, N_u)))

            if k_ch:
                K_sreg_list[sr] = (K_sreg_list[sr] + sum(k_ch, sp.csr_matrix((N_u, N_u)))).tocsr()
            if dcv_ch:
                D_cv_sreg_list[sr] = (
                    D_cv_sreg_list[sr] + sum(dcv_ch, sp.csr_matrix((N_u, N_u)))
                ).tocsr()
            if dsp_ch:
                D_sp_sreg_list[sr] = (
                    D_sp_sreg_list[sr] + sum(dsp_ch, sp.csr_matrix((N_u, N_u)))
                ).tocsr()
            if qu_ch:
                Q_unit_sreg_list[sr] = (
                    Q_unit_sreg_list[sr] + sum(qu_ch, sp.csr_matrix((N_u, N_p)))
                ).tocsr()
            if qa_ch:
                Q_alpha0_total = (Q_alpha0_total + sum(qa_ch, sp.csr_matrix((N_u, N_p)))).tocsr()

        # Geometric interface matrix C_if = Q_alpha0 - B_tot (exact!)
        C_if_csr = (Q_alpha0_total - ops.B_tot).tocsr()
        C_if_csr.eliminate_zeros()

        # Pressure-active cells per fluid/poro region
        for tag, reg in sorted(cell_tag_to_reg.items()):
            if not (reg.get("is_acoustic", False) or reg.get("is_poroelastic", False)):
                continue
            c_idx = np.asarray(tag_to_cells.get(tag, []), dtype=np.int64)
            if len(c_idx) == 0:
                continue
            rname = str(reg["name"])
            fr = self._fluid_reg_idx[rname]
            is_po = bool(reg.get("is_poroelastic", False))
            sr_m = self._solid_reg_idx[rname] if is_po else -1
            in_sp = (not sponge_region_tags) or (tag in sponge_region_tags)
            chunk = max(1, dim_ops.fluid_chunk_size(n_loc))
            for st in range(0, len(c_idx), chunk):
                sub = c_idx[st : st + chunk]
                E = len(sub)
                pos_arr = np.array([p_cell_pos[int(ci)] for ci in sub], dtype=np.int64)
                g_nodes = mesh.cells[sub]
                p_nodes = p_cell_conn[pos_arr]
                coords_e = mesh.nodes[g_nodes]
                detJ_v, _ = dim_ops.eval_detJ_and_grads(coords_e, vquad)
                wdet_v = detJ_v * vquad.w[None, :]
                vol_nod = compute_element_lumped_mass(
                    lumping,
                    1.0,
                    None,
                    coords_e,
                    nod_quad=nquad,
                    ops=dim_ops,
                    N_m=vquad.N,
                    wdet_m=wdet_v,
                    cell_type=mesh.cell_type,
                    phase_label="fluid",
                )
                g_nod = sponge_eval(coords_e) if in_sp else np.zeros((E, n_loc))
                np.add.at(M_p_vol_freg[fr], p_nodes.ravel(), vol_nod.ravel())
                if alpha_sp > 0.0 and in_sp:
                    np.add.at(
                        M_p_spvol_freg[fr], p_nodes.ravel(), (alpha_sp * g_nod * vol_nod).ravel()
                    )

                pt_idx = (
                    pos_arr[:, None] * n_loc + np.arange(n_loc, dtype=np.int64)[None, :]
                ).ravel()
                q_freg[pt_idx] = fr
                q_sreg[pt_idx] = sr_m
                q_is_po[pt_idx] = is_po
                if is_po:
                    kg = reg.get("K_grain")
                    q_phi0[pt_idx] = float(reg["phi"])
                    q_alpha0[pt_idx] = float(reg["alpha"])
                    q_alpha_vec0[pt_idx] = np.asarray(
                        reg.get("alpha_vec", np.full(dim, float(reg["alpha"]))), dtype=np.float64
                    )
                    q_Kf0[pt_idx] = float(reg["Kf"])
                    q_Kb0[pt_idx] = float(reg["Kb"])
                    q_inv_Kg0[pt_idx] = (1.0 / float(kg)) if kg is not None else 0.0
                    q_rho_f0_u[pt_idx] = float(reg["rho_f"])
                else:
                    q_Kf0[pt_idx] = float(reg["K"])
                    q_rho_f0_u[pt_idx] = float(reg["rho"])

        # Per-region baseline solid/fluid scalar params for vectorized region evaluation
        s_is_po_r = np.array(
            [bool(r.get("is_poroelastic", False)) for r in self.solid_regions], dtype=bool
        )
        s_phi0_r = np.array(
            [
                float(r["phi"]) if r.get("is_poroelastic", False) else 0.0
                for r in self.solid_regions
            ],
            dtype=np.float64,
        )
        s_rhos0_r = np.array(
            [
                float(r["rho_s"]) if r.get("is_poroelastic", False) else float(r["rho"])
                for r in self.solid_regions
            ],
            dtype=np.float64,
        )
        s_rhof0_r = np.array(
            [
                float(r["rho_f"]) if r.get("is_poroelastic", False) else 0.0
                for r in self.solid_regions
            ],
            dtype=np.float64,
        )
        s_Kb0_r = np.array(
            [float(r["Kb"]) if r.get("is_poroelastic", False) else 0.0 for r in self.solid_regions],
            dtype=np.float64,
        )
        s_invKg0_r = np.array(
            [
                (1.0 / float(r["K_grain"]))
                if (r.get("is_poroelastic", False) and r.get("K_grain") is not None)
                else 0.0
                for r in self.solid_regions
            ],
            dtype=np.float64,
        )
        s_abw_r = np.array(
            [bool(r.get("has_aniso_alpha_B", False)) for r in self.solid_regions], dtype=bool
        )

        f_is_po_r = np.array(
            [bool(r.get("is_poroelastic", False)) for r in self.fluid_regions], dtype=bool
        )
        f_phi0_r = np.array(
            [
                float(r["phi"]) if r.get("is_poroelastic", False) else 1.0
                for r in self.fluid_regions
            ],
            dtype=np.float64,
        )
        f_Kf0_r = np.array(
            [
                float(r["Kf"]) if r.get("is_poroelastic", False) else float(r["K"])
                for r in self.fluid_regions
            ],
            dtype=np.float64,
        )
        f_Kb0_r = np.array(
            [float(r["Kb"]) if r.get("is_poroelastic", False) else 0.0 for r in self.fluid_regions],
            dtype=np.float64,
        )
        f_invKg0_r = np.array(
            [
                (1.0 / float(r["K_grain"]))
                if (r.get("is_poroelastic", False) and r.get("K_grain") is not None)
                else 0.0
                for r in self.fluid_regions
            ],
            dtype=np.float64,
        )
        f_invM0_r = np.array(
            [
                (1.0 / float(r["M"])) if r.get("is_poroelastic", False) else (1.0 / float(r["K"]))
                for r in self.fluid_regions
            ],
            dtype=np.float64,
        )

        # Residual radiation BC damping on pressure nodes (independent of sponge scaling)
        D_p_sp_base = (
            np.sum(M_p_spvol_freg * f_invM0_r[:, None], axis=0)
            if self.n_fluid_regions > 0
            else np.zeros(N_p)
        )
        self._u_D_p_rad_extra = torch.as_tensor(
            np.maximum(ops.D_p_diag - D_p_sp_base, 0.0), dtype=dt, device=dev
        )

        # Upload per-region unstructured operators to PyTorch
        self._u_K_sreg_t = [_csr_to_torch_coo(m, dev, dt) for m in K_sreg_list]
        self._u_Dcv_sreg_t = [_csr_to_torch_coo(m, dev, dt) for m in D_cv_sreg_list]
        self._u_Dcv_has = [m.nnz > 0 for m in D_cv_sreg_list]
        self._u_Dsp_sreg_t = [_csr_to_torch_coo(m, dev, dt) for m in D_sp_sreg_list]
        self._u_Dsp_has = [m.nnz > 0 for m in D_sp_sreg_list]
        self._u_Qunit_sreg_t = [_csr_to_torch_coo(m, dev, dt) for m in Q_unit_sreg_list]
        self._u_Qunit_T_sreg_t = [_csr_to_torch_coo(m.T.tocsr(), dev, dt) for m in Q_unit_sreg_list]
        self._u_Qunit_has = [m.nnz > 0 for m in Q_unit_sreg_list]
        self._u_Cif_t = _csr_to_torch_coo(C_if_csr, dev, dt)
        self._u_Cif_T_t = _csr_to_torch_coo(C_if_csr.T.tocsr(), dev, dt)
        self._u_Cif_has = C_if_csr.nnz > 0
        self._u_Btot0_t = _csr_to_torch_coo(ops.B_tot, dev, dt)
        self._u_Btot0_T_t = _csr_to_torch_coo(ops.B_tot.T.tocsr(), dev, dt)

        self._u_Mu_vol = torch.as_tensor(M_u_vol_sreg, dtype=dt, device=dev)
        self._u_Mu_spvol = torch.as_tensor(M_u_spvol_sreg, dtype=dt, device=dev)
        self._u_Mp_vol = torch.as_tensor(M_p_vol_freg, dtype=dt, device=dev)
        self._u_Mp_spvol = torch.as_tensor(M_p_spvol_freg, dtype=dt, device=dev)

        self._u_s_is_po = torch.as_tensor(s_is_po_r, dtype=torch.bool, device=dev)
        self._u_s_phi0 = torch.as_tensor(s_phi0_r, dtype=dt, device=dev)
        self._u_s_rhos0 = torch.as_tensor(s_rhos0_r, dtype=dt, device=dev)
        self._u_s_rhof0 = torch.as_tensor(s_rhof0_r, dtype=dt, device=dev)
        self._u_s_Kb0 = torch.as_tensor(s_Kb0_r, dtype=dt, device=dev)
        self._u_s_invKg0 = torch.as_tensor(s_invKg0_r, dtype=dt, device=dev)
        self._u_s_abw = torch.as_tensor(s_abw_r, dtype=torch.bool, device=dev)
        self._u_sreg_to_freg_safe = torch.as_tensor(
            [max(i, 0) for i in self._sreg_to_freg], dtype=torch.int64, device=dev
        )

        self._u_f_is_po = torch.as_tensor(f_is_po_r, dtype=torch.bool, device=dev)
        self._u_f_phi0 = torch.as_tensor(f_phi0_r, dtype=dt, device=dev)
        self._u_f_Kf0 = torch.as_tensor(f_Kf0_r, dtype=dt, device=dev)
        self._u_f_Kb0 = torch.as_tensor(f_Kb0_r, dtype=dt, device=dev)
        self._u_f_invKg0 = torch.as_tensor(f_invKg0_r, dtype=dt, device=dev)
        self._u_freg_to_sreg_safe = torch.as_tensor(
            [max(i, 0) for i in self._freg_to_sreg], dtype=torch.int64, device=dev
        )

        self._u_q_freg = torch.as_tensor(q_freg, dtype=torch.int64, device=dev)
        self._u_q_sreg_safe = torch.as_tensor(np.maximum(q_sreg, 0), dtype=torch.int64, device=dev)
        self._u_q_is_po = torch.as_tensor(q_is_po, dtype=torch.bool, device=dev)
        self._u_q_phi0 = torch.as_tensor(q_phi0, dtype=dt, device=dev)
        self._u_q_alpha0 = torch.as_tensor(q_alpha0, dtype=dt, device=dev)
        self._u_q_alpha_vec0 = torch.as_tensor(q_alpha_vec0, dtype=dt, device=dev)
        self._u_q_rho_f0 = torch.as_tensor(q_rho_f0_u, dtype=dt, device=dev)

        # Unstructured thermal relaxation per-(group, fluid_region) mass weights
        self._u_th_by_gf: list[list[tuple[int, Any]]] = [[] for _ in range(self.n_th_groups)]
        if self.n_th_groups > 0 and ops.M_p_th_by_grp is not None:
            gas_fregs = [
                fi for fi, r in enumerate(self.fluid_regions) if r.get("is_gas_jca", False)
            ]
            for g_i in range(self.n_th_groups):
                m_g_full = torch.as_tensor(ops.M_p_th_by_grp[g_i], dtype=dt, device=dev)
                if len(gas_fregs) == 1:
                    self._u_th_by_gf[g_i].append((gas_fregs[0], m_g_full))
                else:
                    w_tot = torch.zeros_like(m_g_full)
                    per_r_u: list[tuple[int, Any]] = []
                    for fi in gas_fregs:
                        m_r = self._u_Mp_vol[fi] * float(self.fluid_regions[fi].get("c_th", 0.0))
                        per_r_u.append((fi, m_r))
                        w_tot = w_tot + m_r
                    sf = torch.where(
                        w_tot > 0.0,
                        m_g_full / torch.clamp(w_tot, min=1e-30),
                        torch.zeros_like(m_g_full),
                    )
                    for fi, m_r in per_r_u:
                        self._u_th_by_gf[g_i].append((fi, m_r * sf))

    def _ensure_unstructured_voigt_basis(self) -> None:
        """Lazily assemble per-region Voigt stiffness (and sponge) sparse bases for Lame/Voigt inversion."""
        if self._u_voigt_basis is not None:
            return
        (
            mesh,
            dim_ops,
            cell_tag_to_reg,
            tag_to_cells,
            vquad,
            global_to_solid,
            sponge_eval,
            sponge_region_tags,
            beta_sp,
            p_cell_pos,
            p_cell_conn,
        ) = self._u_mesh_ctx
        dim = self.dim
        nv = self.nv
        n_v = self.n_voigt
        pairs = _VOIGT_PAIRS_2D if dim == 2 else _VOIGT_PAIRS_3D
        N_u = self.model.n_solid_all_dofs
        N_p = self.model.n_fluid_all_dofs
        n_loc = mesh.cells.shape[1]
        dev, dt = self.t_device, self.t_dtype

        k_acc = [
            [sp.csr_matrix((N_u, N_u), dtype=np.float64) for _ in range(n_v)]
            for _ in range(self.n_solid_regions)
        ]
        dsp_acc = [
            [sp.csr_matrix((N_u, N_u), dtype=np.float64) for _ in range(n_v)]
            for _ in range(self.n_solid_regions)
        ]
        qv_acc = [
            [sp.csr_matrix((N_u, N_p), dtype=np.float64) for _ in range(nv)]
            for _ in range(self.n_solid_regions)
        ]

        # Unit symmetric basis tensors E_k (nv, nv) for upper-triangular Voigt entry k
        E_basis = np.zeros((n_v, nv, nv), dtype=np.float64)
        for k, (i, j) in enumerate(pairs):
            E_basis[k, i, j] = 1.0
            E_basis[k, j, i] = 1.0

        for tag, reg in sorted(cell_tag_to_reg.items()):
            if reg.get("is_acoustic", False):
                continue
            c_idx = np.asarray(tag_to_cells.get(tag, []), dtype=np.int64)
            if len(c_idx) == 0:
                continue
            sr = self._solid_reg_idx[str(reg["name"])]
            is_po = bool(reg.get("is_poroelastic", False))
            in_sp = (not sponge_region_tags) or (tag in sponge_region_tags)
            chunk = max(1, dim_ops.solid_chunk_size(n_loc))
            for st in range(0, len(c_idx), chunk):
                sub = c_idx[st : st + chunk]
                E = len(sub)
                g_nodes = mesh.cells[sub]
                s_nodes = global_to_solid[g_nodes]
                coords_e = mesh.nodes[g_nodes]
                detJ, grads = dim_ops.eval_detJ_and_grads(coords_e, vquad)
                wdet = detJ * vquad.w[None, :]
                pts_q = np.einsum("qa,ead->eqd", vquad.N, coords_e)
                g_q = sponge_eval(pts_q) if in_sp else np.zeros((E, len(vquad.w)))
                B = dim_ops.build_strain_B(grads, E, len(vquad.w), n_loc)
                nd = dim * n_loc
                s_dofs = (
                    s_nodes[:, :, None] * dim + np.arange(dim, dtype=np.int64)[None, None, :]
                ).reshape(E, nd)
                rr = np.repeat(s_dofs, nd, axis=1).ravel()
                cc = np.tile(s_dofs, (1, nd)).ravel()
                for k in range(n_v):
                    Ke = np.einsum("eq,eqia,ij,eqjb->eab", wdet, B, E_basis[k], B, optimize=True)
                    k_acc[sr][k] = (
                        k_acc[sr][k] + sp.csr_matrix((Ke.ravel(), (rr, cc)), shape=(N_u, N_u))
                    ).tocsr()
                    if beta_sp > 0.0 and np.any(g_q > 0.0):
                        De = np.einsum(
                            "eq,eqia,ij,eqjb->eab",
                            beta_sp * g_q * wdet,
                            B,
                            E_basis[k],
                            B,
                            optimize=True,
                        )
                        dsp_acc[sr][k] = (
                            dsp_acc[sr][k] + sp.csr_matrix((De.ravel(), (rr, cc)), shape=(N_u, N_u))
                        ).tocsr()
                if is_po and reg.get("has_aniso_alpha_B", False):
                    p_nodes = np.array(
                        [p_cell_conn[p_cell_pos[int(ci)]] for ci in sub], dtype=np.int64
                    )
                    qr = np.repeat(s_dofs, n_loc, axis=1).ravel()
                    qc = np.tile(p_nodes, (1, nd)).ravel()
                    for vi in range(nv):
                        Qe_i = np.einsum(
                            "eq,eqa,qb->eab", wdet, B[:, :, vi, :], vquad.N, optimize=True
                        )
                        qv_acc[sr][vi] = (
                            qv_acc[sr][vi]
                            + sp.csr_matrix((Qe_i.ravel(), (qr, qc)), shape=(N_u, N_p))
                        ).tocsr()

        self._u_voigt_basis = [[_csr_to_torch_coo(m, dev, dt) for m in row] for row in k_acc]
        self._u_voigt_sp_basis = [[_csr_to_torch_coo(m, dev, dt) for m in row] for row in dsp_acc]
        self._u_q_voigt_basis = [[_csr_to_torch_coo(m, dev, dt) for m in row] for row in qv_acc]
        self._u_q_voigt_T_basis = [
            [_csr_to_torch_coo(m.T.tocsr(), dev, dt) for m in row] for row in qv_acc
        ]

    # ------------------------------------------------------------------
    # Structured tensor-product helpers in PyTorch (cuBLAS-free on CUDA)
    # ------------------------------------------------------------------
    def _d1_fwd(self, arr: Any, axis: int) -> Any:
        torch = _import_torch()
        if self.is_cuda:
            a = arr if axis == -1 else torch.movedim(arr, axis, -1)
            out = torch.sum(a.unsqueeze(-2) * self.D1, dim=-1)
            return out if axis == -1 else torch.movedim(out, -1, axis)
        out = torch.tensordot(arr, self.D1, dims=([axis], [1]))
        return out if axis == -1 else torch.movedim(out, -1, axis)

    def _d1_adj(self, arr: Any, axis: int) -> Any:
        torch = _import_torch()
        if self.is_cuda:
            a = arr if axis == -1 else torch.movedim(arr, axis, -1)
            out = torch.sum(a.unsqueeze(-2) * self.D1_T, dim=-1)
            return out if axis == -1 else torch.movedim(out, -1, axis)
        out = torch.tensordot(arr, self.D1, dims=([axis], [0]))
        return out if axis == -1 else torch.movedim(out, -1, axis)

    def _expand_y(self, arr_ry: Any) -> Any:
        tail = (slice(None),) * (arr_ry.ndim - 2)
        if self.dim == 2:
            return arr_ry[(slice(None), None, slice(None), None, *tail)]
        return arr_ry[(slice(None), None, None, slice(None), None, None, *tail)]

    def _scatter_s_scalar(self, vals: Any) -> Any:
        torch = _import_torch()
        out = torch.zeros((self.model.n_solid_nodes,), dtype=self.t_dtype, device=self.t_device)
        if self.model.n_solid_nodes > 0:
            out = out.index_add(0, self._s_flat_idx, vals.reshape(-1))
        return out

    def _scatter_s_vec(self, vec: Any) -> Any:
        torch = _import_torch()
        out = torch.zeros(
            (self.model.n_solid_nodes, self.dim), dtype=self.t_dtype, device=self.t_device
        )
        if self.model.n_solid_nodes > 0:
            out = out.index_add(0, self._s_flat_idx, vec.reshape(-1, self.dim))
        return out

    def _scatter_p_scalar(self, vals: Any) -> Any:
        torch = _import_torch()
        out = torch.zeros((self.model.n_pressure_nodes,), dtype=self.t_dtype, device=self.t_device)
        if self.model.n_pressure_nodes > 0:
            out = out.index_add(0, self._p_flat_idx, vals.reshape(-1))
        return out

    def _grad_p_t(self, p_flat: Any) -> Any:
        torch = _import_torch()
        p_cell = p_flat[self._p_flat_idx].reshape(self._cell_shape_p)
        if self.dim == 2:
            gx = self._d1_fwd(p_cell, -1) * self.inv_hx
            gy = self._d1_fwd(p_cell, -2) * self._p_inv_hy[:, None, None, None]
            return torch.stack([gx, gy], dim=-1)
        gx = self._d1_fwd(p_cell, -1) * self.inv_hx
        gy = self._d1_fwd(p_cell, -3) * self._p_inv_hy[:, None, None, None, None, None]
        gz = self._d1_fwd(p_cell, -2) * self.inv_hz
        return torch.stack([gx, gy, gz], dim=-1)

    def _div_flux_p_t(self, wq_cell: Any) -> Any:
        if self.dim == 2:
            rx = self._d1_adj(wq_cell[..., 0], -1) * self.inv_hx
            ry = self._d1_adj(wq_cell[..., 1], -2) * self._p_inv_hy[:, None, None, None]
            return self._scatter_p_scalar(rx + ry)
        rx = self._d1_adj(wq_cell[..., 0], -1) * self.inv_hx
        ry = self._d1_adj(wq_cell[..., 1], -3) * self._p_inv_hy[:, None, None, None, None, None]
        rz = self._d1_adj(wq_cell[..., 2], -2) * self.inv_hz
        return self._scatter_p_scalar(rx + ry + rz)

    def _strain_cell_t(self, vec: Any, flat_idx: Any, c_sh: tuple[int, ...], inv_hy: Any) -> Any:
        torch = _import_torch()
        uc = vec[flat_idx].reshape((*c_sh, self.dim))
        if self.dim == 2:
            ux, uy = uc[..., 0], uc[..., 1]
            ihy = inv_hy[:, None, None, None]
            return torch.stack(
                [
                    self._d1_fwd(ux, -1) * self.inv_hx,
                    self._d1_fwd(uy, -2) * ihy,
                    self._d1_fwd(ux, -2) * ihy + self._d1_fwd(uy, -1) * self.inv_hx,
                ],
                dim=-1,
            )
        ux, uy, uz = uc[..., 0], uc[..., 1], uc[..., 2]
        ihy = inv_hy[:, None, None, None, None, None]
        return torch.stack(
            [
                self._d1_fwd(ux, -1) * self.inv_hx,
                self._d1_fwd(uy, -3) * ihy,
                self._d1_fwd(uz, -2) * self.inv_hz,
                self._d1_fwd(uy, -2) * self.inv_hz + self._d1_fwd(uz, -3) * ihy,
                self._d1_fwd(ux, -2) * self.inv_hz + self._d1_fwd(uz, -1) * self.inv_hx,
                self._d1_fwd(ux, -3) * ihy + self._d1_fwd(uy, -1) * self.inv_hx,
            ],
            dim=-1,
        )

    def _solid_internal_t(
        self,
        u: Any,
        v: Any,
        p: Any,
        s_C: Any,
        s_Cv: Any | None,
        s_alpha_B: Any,
        s_alpha_B_voigt: Any | None,
    ) -> Any:
        torch = _import_torch()
        if self.n_s_rows == 0:
            return torch.zeros((0, self.dim), dtype=self.t_dtype, device=self.t_device)
        c_sh = self._cell_shape_s
        C_exp = self._expand_y(s_C)
        sig = torch.sum(
            C_exp * self._strain_cell_t(u, self._s_flat_idx, c_sh, self._s_inv_hy).unsqueeze(-2),
            dim=-1,
        )
        if s_Cv is not None or (self.mf.beta_sp > 0.0 and self.model.has_stiffness_sponge):
            eps_v = self._strain_cell_t(v, self._s_flat_idx, c_sh, self._s_inv_hy)
            if s_Cv is not None:
                sig = sig + torch.sum(self._expand_y(s_Cv) * eps_v.unsqueeze(-2), dim=-1)
            if self.mf.beta_sp > 0.0 and self.model.has_stiffness_sponge:
                sig = sig + (self.mf.beta_sp * self._s_gsp.unsqueeze(-1)) * torch.sum(
                    C_exp * eps_v.unsqueeze(-2), dim=-1
                )
        if self.n_p_rows > 0:
            p_on_s = p[self._sp_flat_idx].reshape(c_sh)
            if s_alpha_B_voigt is not None:
                sig = sig - self._expand_y(s_alpha_B_voigt) * p_on_s.unsqueeze(-1)
            else:
                ab_p = self._expand_y(s_alpha_B) * p_on_s
                sig = sig - ab_p.unsqueeze(-1) * self._normal_voigt_mask

        wsig = sig * self._s_vol.unsqueeze(-1)
        if self.dim == 2:
            ihy = self._s_inv_hy[:, None, None, None]
            fx = self._d1_adj(wsig[..., 0], -1) * self.inv_hx + self._d1_adj(wsig[..., 2], -2) * ihy
            fy = self._d1_adj(wsig[..., 2], -1) * self.inv_hx + self._d1_adj(wsig[..., 1], -2) * ihy
            res = self._scatter_s_vec(torch.stack([fx, fy], dim=-1))
        else:
            ihy = self._s_inv_hy[:, None, None, None, None, None]
            fx = (
                self._d1_adj(wsig[..., 0], -1) * self.inv_hx
                + self._d1_adj(wsig[..., 5], -3) * ihy
                + self._d1_adj(wsig[..., 4], -2) * self.inv_hz
            )
            fy = (
                self._d1_adj(wsig[..., 5], -1) * self.inv_hx
                + self._d1_adj(wsig[..., 1], -3) * ihy
                + self._d1_adj(wsig[..., 3], -2) * self.inv_hz
            )
            fz = (
                self._d1_adj(wsig[..., 4], -1) * self.inv_hx
                + self._d1_adj(wsig[..., 3], -3) * ihy
                + self._d1_adj(wsig[..., 2], -2) * self.inv_hz
            )
            res = self._scatter_s_vec(torch.stack([fx, fy, fz], dim=-1))

        if self.mf.sf_interfaces:
            n_plane = self.mf.Nz * self.mf.Nx
            p_rows = p.reshape(self.mf.Ny_f, n_plane)
            add_y = torch.zeros((self.mf.Ny_s, n_plane), dtype=self.t_dtype, device=self.t_device)
            for s_r, p_r, sign_y in self.mf.sf_interfaces:
                add_y[s_r] = add_y[s_r] + sign_y * self._w_area_flat * p_rows[p_r]
            delta = torch.zeros_like(res)
            delta[:, 1] = add_y.reshape(-1)
            res = res + delta
        return res

    def _biot_div_v_t(self, v: Any, p_alpha_B: Any, p_alpha_B_voigt: Any | None) -> Any:
        torch = _import_torch()
        if self.n_p_rows == 0:
            return torch.zeros((0,), dtype=self.t_dtype, device=self.t_device)
        out = torch.zeros((self.model.n_pressure_nodes,), dtype=self.t_dtype, device=self.t_device)
        if self.n_s_rows > 0:
            c_sh = self._cell_shape_p
            if p_alpha_B_voigt is not None:
                eps_v = self._strain_cell_t(v, self._ps_flat_idx, c_sh, self._p_inv_hy)
                ab_eps = torch.sum(self._expand_y(p_alpha_B_voigt) * eps_v, dim=-1)
                out = self._scatter_p_scalar(self._p_vol * ab_eps)
            else:
                vc = v[self._ps_flat_idx].reshape((*c_sh, self.dim))
                if self.dim == 2:
                    div_v = (
                        self._d1_fwd(vc[..., 0], -1) * self.inv_hx
                        + self._d1_fwd(vc[..., 1], -2) * self._p_inv_hy[:, None, None, None]
                    )
                else:
                    ihy = self._p_inv_hy[:, None, None, None, None, None]
                    div_v = (
                        self._d1_fwd(vc[..., 0], -1) * self.inv_hx
                        + self._d1_fwd(vc[..., 1], -3) * ihy
                        + self._d1_fwd(vc[..., 2], -2) * self.inv_hz
                    )
                out = self._scatter_p_scalar(self._p_vol * self._expand_y(p_alpha_B) * div_v)
        if self.mf.sf_interfaces and self.n_s_rows > 0:
            n_plane = self.mf.Nz * self.mf.Nx
            v_rows = v.reshape(self.mf.Ny_s, n_plane, self.dim)
            sub_p = torch.zeros((self.mf.Ny_f, n_plane), dtype=self.t_dtype, device=self.t_device)
            for s_r, p_r, sign_y in self.mf.sf_interfaces:
                sub_p[p_r] = sub_p[p_r] + sign_y * self._w_area_flat * v_rows[s_r, :, 1]
            out = out - sub_p.reshape(-1)
        return out

    def _sample_t(self, u: Any, v_avg: Any, p: Any, q_avg: Any, phi_sens: Any | None) -> Any:
        obs = self.observable
        dim = self.dim
        if obs == "displacement":
            assert self._S_u_t is not None
            return _spmm_vec(self._S_u_t, u.reshape(-1)).reshape(self.n_sensors, dim)
        if obs == "velocity":
            assert self._S_u_t is not None
            return _spmm_vec(self._S_u_t, v_avg.reshape(-1)).reshape(self.n_sensors, dim)
        if obs == "pressure":
            assert self._S_p_t is not None
            return _spmm_vec(self._S_p_t, p)
        torch = _import_torch()
        assert self._S_q_t is not None
        qf = q_avg.reshape(-1, dim)
        q_s = torch.stack([_spmm_vec(self._S_q_t, qf[:, d]) for d in range(dim)], dim=-1)
        if obs == "darcy_velocity":
            return q_s
        if self._sensor_is_poro_t is not None and bool(self._sensor_is_poro_t.any()):
            assert self._S_u_t is not None and phi_sens is not None
            v_s = _spmm_vec(self._S_u_t, v_avg.reshape(-1)).reshape(self.n_sensors, dim)
            return torch.where(
                self._sensor_is_poro_t.unsqueeze(-1), v_s + q_s / phi_sens.unsqueeze(-1), q_s
            )
        return q_s

    def _to_param_tensor(self, val: Any | None, n_reg: int, default_val: float = 1.0) -> Any:
        torch = _import_torch()
        if val is None:
            return torch.full((n_reg,), default_val, dtype=self.t_dtype, device=self.t_device)
        t = val if isinstance(val, torch.Tensor) else torch.as_tensor(val)
        t = t.to(device=self.t_device, dtype=self.t_dtype)
        if t.ndim == 0:
            return t.expand(n_reg)
        if t.numel() == 1 and n_reg > 1:
            return t.reshape(1).expand(n_reg)
        return t.reshape(n_reg)

    def _to_param_2d(self, val: Any, n_reg: int, width: int) -> Any:
        torch = _import_torch()
        t = val if isinstance(val, torch.Tensor) else torch.as_tensor(val)
        t = t.to(device=self.t_device, dtype=self.t_dtype)
        if t.ndim == 1 and t.numel() == width:
            return t.unsqueeze(0).expand(n_reg, width)
        return t.reshape(n_reg, width)

    def _resolve_elasticity_mode(
        self,
        stiffness_scale: Any | None,
        lame_scale: Any | None,
        lame_params: Any | None,
        voigt_scale: Any | None,
        voigt_C: Any | None,
    ) -> tuple[str, Any]:
        """Validate mutually exclusive elasticity inputs and return ``(mode, tensor)``."""
        provided = [
            (name, val)
            for name, val in (
                ("stiffness_scale", stiffness_scale),
                ("lame_scale", lame_scale),
                ("lame_params", lame_params),
                ("voigt_scale", voigt_scale),
                ("voigt_C", voigt_C),
            )
            if val is not None
        ]
        if len(provided) > 1:
            names = [n for n, _ in provided]
            raise ValueError(f"Specify at most one elasticity parameterization, got {names}")
        if not provided:
            return "stiffness_scale", self._to_param_tensor(None, self.n_solid_regions, 1.0)
        mode, val = provided[0]
        if mode == "stiffness_scale":
            return mode, self._to_param_tensor(val, self.n_solid_regions, 1.0)
        if mode in ("lame_scale", "lame_params"):
            if not all(self._sreg_iso):
                bad = [
                    str(r["name"])
                    for r, is_iso in zip(self.solid_regions, self._sreg_iso, strict=True)
                    if not is_iso
                ]
                raise ValueError(
                    f"{mode!r} requires isotropic solid/poroelastic frames; anisotropic region(s) "
                    f"{bad} must use 'stiffness_scale', 'voigt_scale', or 'voigt_C'."
                )
            return mode, self._to_param_2d(val, self.n_solid_regions, 2)
        return mode, self._to_param_2d(val, self.n_solid_regions, self.n_voigt)

    def _build_thermal_t(
        self,
        th_by_gf: list[list[tuple[int, Any]]],
        s_phi: Any,
        s_fbulk: Any,
        half_dt: float,
        n_p: int,
    ) -> tuple[Any, list[tuple[Any, Any, Any, Any]]]:
        """Build differentiable Crank-Nicolson thermal relaxation coefficients."""
        torch = _import_torch()
        D_th = torch.zeros((n_p,), dtype=self.t_dtype, device=self.t_device)
        groups_t: list[tuple[Any, Any, Any, Any]] = []
        for g_i in range(self.n_th_groups):
            m_g = torch.zeros((n_p,), dtype=self.t_dtype, device=self.t_device)
            for fi, m_base in th_by_gf[g_i]:
                # c_th = phi * (gamma - 1) / (gamma * P0) scales as s_phi / s_fbulk!
                m_g = m_g + (s_phi[fi] / s_fbulk[fi]) * m_base
            w_g = self._th_weights_t[g_i]
            th_g = self._th_poles_t[g_i]
            c_k = 1.0 / (1.0 + half_dt * th_g)
            a_k = 2.0 * c_k - 1.0
            b_k = 1.0 - c_k
            wt_c = w_g * th_g * c_k
            D_th = D_th + m_g * torch.sum(wt_c)
            groups_t.append((m_g, wt_c, a_k, b_k))
        return D_th, groups_t

    def forward(
        self,
        *,
        stiffness_scale: Any | None = None,
        lame_scale: Any | None = None,
        lame_params: Any | None = None,
        voigt_scale: Any | None = None,
        voigt_C: Any | None = None,
        density_scale: Any | None = None,
        damping_scale: Any | None = None,
        fluid_bulk_scale: Any | None = None,
        fluid_density_scale: Any | None = None,
        source_waveform: Any | None = None,
        porosity_scale: Any | None = None,
        tortuosity_scale: Any | None = None,
        grain_bulk_scale: Any | None = None,
    ) -> Any:
        """Differentiable checkpointed Biot poroelastic forward pass returning PyTorch tensor."""
        torch = _import_torch()
        from torch.utils.checkpoint import checkpoint

        el_mode, el_val = self._resolve_elasticity_mode(
            stiffness_scale, lame_scale, lame_params, voigt_scale, voigt_C
        )
        s_dens = self._to_param_tensor(density_scale, self.n_solid_regions, 1.0)
        s_damp = self._to_param_tensor(damping_scale, self.n_solid_regions, 1.0)
        s_fbulk = self._to_param_tensor(fluid_bulk_scale, self.n_fluid_regions, 1.0)
        s_fdens = self._to_param_tensor(fluid_density_scale, self.n_fluid_regions, 1.0)
        s_phi = self._to_param_tensor(porosity_scale, self.n_fluid_regions, 1.0)
        s_alpha = self._to_param_tensor(tortuosity_scale, self.n_fluid_regions, 1.0)
        s_kgrain = self._to_param_tensor(grain_bulk_scale, self.n_fluid_regions, 1.0)

        def _src_t(base: np.ndarray | None, override: Any | None, length: int) -> Any | None:
            if base is None:
                return None
            if override is not None:
                t = override if isinstance(override, torch.Tensor) else torch.as_tensor(override)
                t = t.to(device=self.t_device, dtype=self.t_dtype).reshape(-1)
                if t.numel() >= length:
                    return t[:length]
                return torch.cat(
                    [
                        t,
                        torch.zeros(
                            (length - t.numel(),), dtype=self.t_dtype, device=self.t_device
                        ),
                    ]
                )
            return torch.as_tensor(base, dtype=self.t_dtype, device=self.t_device)

        s_u_t = _src_t(
            self._s_u_base, source_waveform if self._F_u is not None else None, self.n_steps + 1
        )
        s_p_t = _src_t(
            self._s_p_base,
            source_waveform if (self._F_p is not None and self._F_u is None) else None,
            self.n_steps,
        )
        s_pdir_t = _src_t(
            self._s_pdir_base,
            source_waveform
            if (self._pdir_idx is not None and self._F_u is None and self._F_p is None)
            else None,
            self.n_steps + 1,
        )

        if not self.is_structured:
            return self._forward_unstructured(
                el_mode,
                el_val,
                s_dens,
                s_damp,
                s_fbulk,
                s_fdens,
                s_phi,
                s_alpha,
                s_kgrain,
                s_u_t,
                s_p_t,
                s_pdir_t,
                checkpoint,
            )

        return self._forward_structured(
            el_mode,
            el_val,
            s_dens,
            s_damp,
            s_fbulk,
            s_fdens,
            s_phi,
            s_alpha,
            s_kgrain,
            s_u_t,
            s_p_t,
            s_pdir_t,
            checkpoint,
        )

    # ------------------------------------------------------------------
    # Structured forward pass (2D & 3D, isotropic/anisotropic/graded/JCA)
    # ------------------------------------------------------------------
    def _forward_structured(
        self,
        el_mode: str,
        el_val: Any,
        s_dens: Any,
        s_damp: Any,
        s_fbulk: Any,
        s_fdens: Any,
        s_phi: Any,
        s_alpha: Any,
        s_kgrain: Any,
        s_u_t: Any | None,
        s_p_t: Any | None,
        s_pdir_t: Any | None,
        checkpoint: Any,
    ) -> Any:
        torch = _import_torch()
        dt_f = float(self.dt)
        half_dt = 0.5 * dt_f
        n_s = self.model.n_solid_nodes
        n_p = self.model.n_pressure_nodes

        # Build per-(s_row, a_y, nv, nv) drained elasticity tensor s_C and per-(row, a_y) Kb
        if el_mode == "stiffness_scale":
            s_st_r = el_val[self._s_row_sreg]
            s_C = self._s_C0 * s_st_r[:, None, None, None]
            s_Kb = self._s_Kb0 * s_st_r[:, None]
            p_sreg_safe = torch.clamp(self._p_row_sreg, min=0)
            p_Kb = self._p_Kb0 * el_val[p_sreg_safe][:, None]
        elif el_mode == "lame_scale":
            ls_r = el_val[self._s_row_sreg]  # (n_s_rows, 2)
            lam_s = self._s_lam0 * ls_r[:, 0:1]
            mu_s = self._s_mu0 * ls_r[:, 1:2]
            s_C = _lame_to_voigt_t(lam_s, mu_s, self.dim)
            s_Kb = lam_s + (2.0 / 3.0) * mu_s
            p_s_idx = torch.clamp(self._p_to_s_row, min=0)
            p_Kb = torch.where(self._p_to_s_row[:, None] >= 0, s_Kb[p_s_idx], self._p_Kb0)
        elif el_mode == "lame_params":
            lp_r = el_val[self._s_row_sreg]  # (n_s_rows, 2)
            lam_s = lp_r[:, 0:1].expand_as(self._s_lam0)
            mu_s = lp_r[:, 1:2].expand_as(self._s_mu0)
            s_C = _lame_to_voigt_t(lam_s, mu_s, self.dim)
            s_Kb = lam_s + (2.0 / 3.0) * mu_s
            p_s_idx = torch.clamp(self._p_to_s_row, min=0)
            p_Kb = torch.where(self._p_to_s_row[:, None] >= 0, s_Kb[p_s_idx], self._p_Kb0)
        elif el_mode == "voigt_scale":
            vs_r = el_val[self._s_row_sreg]  # (n_s_rows, n_voigt)
            v0 = _mat_to_voigt_vec_t(self._s_C0, self.dim)  # (n_s_rows, p1, n_voigt)
            s_C = _voigt_vec_to_mat_t(v0 * vs_r[:, None, :], self.dim)
            s_Kb = _kb_from_C_t(s_C, self.dim)
            p_s_idx = torch.clamp(self._p_to_s_row, min=0)
            p_Kb = torch.where(self._p_to_s_row[:, None] >= 0, s_Kb[p_s_idx], self._p_Kb0)
        else:  # voigt_C
            vc_r = el_val[self._s_row_sreg]  # (n_s_rows, n_voigt)
            s_C = _voigt_vec_to_mat_t(
                vc_r[:, None, :].expand(self.n_s_rows, self.p1, self.n_voigt), self.dim
            )
            s_Kb = _kb_from_C_t(s_C, self.dim)
            p_s_idx = torch.clamp(self._p_to_s_row, min=0)
            p_Kb = torch.where(self._p_to_s_row[:, None] >= 0, s_Kb[p_s_idx], self._p_Kb0)

        s_dn_r = s_dens[self._s_row_sreg]
        s_dp_r = s_damp[self._s_row_sreg]
        s_freg_safe = torch.clamp(self._s_row_freg, min=0)
        s_fd_r = s_fdens[s_freg_safe]
        s_ph_r = s_phi[s_freg_safe]
        s_kg_r = s_kgrain[s_freg_safe]
        s_Cv = (self._s_Cv0 * s_dp_r[:, None, None, None]) if self._s_Cv0 is not None else None

        is_po_s = self._s_is_po[:, None]
        phi_s = self._s_phi0 * s_ph_r[:, None]
        rho_s_eff = (1.0 - phi_s) * (self._s_rho_s0 * s_dn_r[:, None]) + phi_s * (
            self._s_rho_f0 * s_fd_r[:, None]
        )
        s_rho = torch.where(is_po_s, rho_s_eff, self._s_rho_row0 * s_dn_r[:, None])
        inv_Kg_s = self._s_inv_Kg0 / s_kg_r[:, None]
        s_alpha_B = torch.where(is_po_s, 1.0 - s_Kb * inv_Kg_s, self._s_alphaB_row0)

        p_fb_r = s_fbulk[self._p_row_freg]
        p_fd_r = s_fdens[self._p_row_freg]
        p_ph_r = s_phi[self._p_row_freg]
        p_al_r = s_alpha[self._p_row_freg]
        p_kg_r = s_kgrain[self._p_row_freg]
        p_sreg_safe = torch.clamp(self._p_row_sreg, min=0)
        p_dp_r = s_damp[p_sreg_safe]

        is_po_p = self._p_is_po[:, None]
        phi_p = self._p_phi0 * p_ph_r[:, None]
        alpha_p = self._p_alpha0 * p_al_r[:, None]
        Kf_p = self._p_Kf0 * p_fb_r[:, None]
        inv_Kg_p = self._p_inv_Kg0 / p_kg_r[:, None]
        rho_f_p = self._p_rho_f0 * p_fd_r[:, None]

        inv_M_po = (1.0 - phi_p - p_Kb * inv_Kg_p) * inv_Kg_p + phi_p / torch.clamp(Kf_p, min=1e-30)
        inv_M_fl = self._p_inv_M0 / p_fb_r[:, None]
        p_inv_M = torch.where(is_po_p, inv_M_po, inv_M_fl)
        p_alpha_B = torch.where(is_po_p, 1.0 - p_Kb * inv_Kg_p, self._p_alphaB_row0)
        p_rho_f = torch.where(is_po_p, rho_f_p, self._p_rho_f_row0)

        if self.has_aniso_ab:
            s_ab_v_an = _alpha_B_voigt_t(s_C, inv_Kg_s, self.dim)
            s_ab_v_sc = s_alpha_B.unsqueeze(-1) * self._normal_voigt_mask
            s_ab_v = torch.where(self._s_aniso_bw[:, None, None], s_ab_v_an, s_ab_v_sc)
            p_s_idx_safe = torch.clamp(self._p_to_s_row, min=0)
            p_ab_v_sc = p_alpha_B.unsqueeze(-1) * self._normal_voigt_mask
            s_alpha_B_voigt: Any | None = s_ab_v
            p_alpha_B_voigt: Any | None = torch.where(
                self._p_aniso_bw[:, None, None], s_ab_v[p_s_idx_safe], p_ab_v_sc
            )
        else:
            s_alpha_B_voigt = p_alpha_B_voigt = None

        M_u_rho = self._scatter_s_scalar(self._s_vol * self._expand_y(s_rho))
        M_u_sp = (
            self._scatter_s_scalar(
                self.mf.alpha_sp * self._s_gsp * self._s_vol * self._expand_y(s_rho)
            )
            if self.mf.alpha_sp > 0.0
            else torch.zeros_like(M_u_rho)
        )
        M_p_lump = self._scatter_p_scalar(self._p_vol * self._expand_y(p_inv_M))
        D_p_sp = self._scatter_p_scalar(
            self.mf.alpha_sp * self._p_gsp * self._p_vol * self._expand_y(p_inv_M)
        )
        D_th_diag, th_groups_t = self._build_thermal_t(
            self._s_th_by_gf, s_phi, s_fbulk, half_dt, n_p
        )
        D_p_diag = D_p_sp + self._D_p_rad_extra + D_th_diag

        rf_cell = self._expand_y(p_rho_f)
        aniso_p = (
            self.has_aniso_pores
            and self._p_m_vec0 is not None
            and self._p_b_vec0 is not None
            and self._p_jkd_idx_vec is not None
            and self._p_pore_R is not None
        )
        if aniso_p:
            assert (
                self._p_m_vec0 is not None
                and self._p_b_vec0 is not None
                and self._p_jkd_idx_vec is not None
                and self._p_pore_R is not None
            )
            alpha_vp = self._p_alpha_vec0 * p_al_r[:, None, None]
            p_m_vec = torch.where(
                is_po_p.unsqueeze(-1),
                alpha_vp * rho_f_p.unsqueeze(-1) / torch.clamp(phi_p.unsqueeze(-1), min=1e-30),
                self._p_m_vec0 * p_fd_r[:, None, None],
            )
            p_b_vec = torch.where(
                is_po_p.unsqueeze(-1), self._p_b_vec0 * p_dp_r[:, None, None], self._p_b_vec0
            )
            m_loc_cell = self._expand_y(p_m_vec)
            b_loc_cell = self._expand_y(p_b_vec)
            if self.max_poles > 0:
                w_p = self._jkd_w_tab[self._p_jkd_idx_vec]
                th_p = self._jkd_th_tab[self._p_jkd_idx_vec]
                c_k = 1.0 / (1.0 + half_dt * th_p)
                b_ac = p_b_vec.unsqueeze(-1) * w_p * c_k
                b_eff_loc = self._expand_y(p_b_vec + torch.sum(b_ac, dim=-1))
                b_ac_exp = self._expand_y(b_ac)
                zeta_a_exp = self._expand_y(2.0 * c_k - 1.0)
                zeta_b_exp = self._expand_y(1.0 - c_k)
            else:
                b_eff_loc = b_loc_cell
                b_ac_exp = zeta_a_exp = zeta_b_exp = None
            d_q_loc = b_eff_loc + (self.mf.alpha_sp * self._p_gsp.unsqueeze(-1)) * m_loc_cell
            inv_m_eff_loc = 1.0 / (m_loc_cell + half_dt * d_q_loc)
            dt_inv_meff_loc = dt_f * inv_m_eff_loc
            rf_inv_meff_loc = rf_cell.unsqueeze(-1) * inv_m_eff_loc
            R_exp = (
                self._p_pore_R[:, None, None, None, :, :]
                if self.dim == 2
                else self._p_pore_R[:, None, None, None, None, None, :, :]
            )
            eye_d = torch.eye(self.dim, dtype=self.t_dtype, device=self.t_device)
            M_hat_mat = (M_u_rho + half_dt * M_u_sp)[:, None, None] * eye_d.unsqueeze(0)
            if n_s > 0 and n_p > 0 and self._poro_pt_idx.numel() > 0:
                inv_m_g = torch.sum(
                    (R_exp * inv_m_eff_loc.unsqueeze(-2)).unsqueeze(-2) * R_exp.unsqueeze(-3),
                    dim=-1,
                )
                sub_m = (
                    (self._p_vol * (rf_cell * rf_cell)).unsqueeze(-1).unsqueeze(-1) * inv_m_g
                ).reshape(-1, self.dim, self.dim)[self._poro_pt_idx]
                M_hat_mat = M_hat_mat.index_add(0, self._poro_s_target, -sub_m)
            inv_M_hat_mat = _invert_spd_batch_t(M_hat_mat, self._free_s_2d)
            R_poro = (
                torch.broadcast_to(R_exp, (*self._cell_shape_p, self.dim, self.dim)).reshape(
                    -1, self.dim, self.dim
                )[self._poro_pt_idx]
                if (n_s > 0 and n_p > 0 and self._poro_pt_idx.numel() > 0)
                else None
            )
            rf_invm_loc_poro = (
                torch.broadcast_to(rf_inv_meff_loc, (*self._cell_shape_p, self.dim)).reshape(
                    -1, self.dim
                )[self._poro_pt_idx]
                if (n_s > 0 and n_p > 0 and self._poro_pt_idx.numel() > 0)
                else None
            )
            d_q = dt_inv_meff = rf_inv_meff = inv_M_hat_eff = rf_invm_poro = None
        else:
            p_m = torch.where(
                is_po_p,
                alpha_p * rho_f_p / torch.clamp(phi_p, min=1e-30),
                self._p_m0 * p_fd_r[:, None],
            )
            p_b = torch.where(is_po_p, self._p_b0 * p_dp_r[:, None], self._p_b0)
            m_cell = self._expand_y(p_m)
            b_cell = self._expand_y(p_b)
            if self.max_poles > 0:
                w_p = self._jkd_w_tab[self._p_jkd_idx]
                th_p = self._jkd_th_tab[self._p_jkd_idx]
                c_k = 1.0 / (1.0 + half_dt * th_p)
                b_ac = p_b.unsqueeze(-1) * w_p * c_k
                b_eff_cell = self._expand_y(p_b + torch.sum(b_ac, dim=-1))
                zeta_a = 2.0 * c_k - 1.0
                zeta_b = 1.0 - c_k
                if self.dim == 2:
                    b_ac_exp = b_ac[:, None, :, None, None, :]
                    zeta_a_exp = zeta_a[:, None, :, None, None, :]
                    zeta_b_exp = zeta_b[:, None, :, None, None, :]
                else:
                    b_ac_exp = b_ac[:, None, None, :, None, None, None, :]
                    zeta_a_exp = zeta_a[:, None, None, :, None, None, None, :]
                    zeta_b_exp = zeta_b[:, None, None, :, None, None, None, :]
            else:
                b_eff_cell = b_cell
                b_ac_exp = zeta_a_exp = zeta_b_exp = None

            d_q = b_eff_cell + (self.mf.alpha_sp * self._p_gsp) * m_cell
            inv_m_eff = 1.0 / (m_cell + half_dt * d_q)
            dt_inv_meff = dt_f * inv_m_eff
            rf_inv_meff = rf_cell * inv_m_eff

            M_hat_eff = M_u_rho + half_dt * M_u_sp
            if n_s > 0 and n_p > 0 and self._poro_pt_idx.numel() > 0:
                sub_eff = (self._p_vol * (rf_cell * rf_cell) * inv_m_eff).reshape(-1)[
                    self._poro_pt_idx
                ]
                M_hat_eff = M_hat_eff.index_add(0, self._poro_s_target, -sub_eff)
            inv_M_hat_eff = (
                torch.where(
                    M_hat_eff > 0.0,
                    1.0 / torch.clamp(M_hat_eff, min=1e-30),
                    torch.zeros_like(M_hat_eff),
                ).unsqueeze(-1)
                * self._free_s_2d
            )
            rf_invm_poro = (
                torch.broadcast_to(rf_inv_meff, self._cell_shape_p).reshape(-1)[self._poro_pt_idx]
                if (n_s > 0 and n_p > 0 and self._poro_pt_idx.numel() > 0)
                else None
            )
            d_q_loc = dt_inv_meff_loc = R_exp = inv_M_hat_mat = R_poro = rf_invm_loc_poro = None

        p_den = M_p_lump + half_dt * D_p_diag
        p_decay = (
            torch.where(
                p_den > 0.0,
                (M_p_lump - half_dt * D_p_diag) / torch.clamp(p_den, min=1e-30),
                torch.zeros_like(p_den),
            )
            * self._free_p_1d
        )
        p_scale = (
            torch.where(p_den > 0.0, dt_f / torch.clamp(p_den, min=1e-30), torch.zeros_like(p_den))
            * self._free_p_1d
        )

        imp_pairs = []
        if self.mf.imp_interfaces:
            n_plane = self.mf.Nz * self.mf.Nx
            for pa_r, pb_r, ks in self.mf.imp_interfaces:
                ia = torch.arange(n_plane, dtype=torch.int64, device=self.t_device) + pa_r * n_plane
                ib = torch.arange(n_plane, dtype=torch.int64, device=self.t_device) + pb_r * n_plane
                wk = ks * self._w_area_flat
                aaa = M_p_lump[ia] + half_dt * (D_p_diag[ia] + wk)
                abb = M_p_lump[ib] + half_dt * (D_p_diag[ib] + wk)
                aab = -half_dt * wk
                imp_pairs.append((ia, ib, wk, aaa, abb, aab, 1.0 / (aaa * abb - aab * aab)))

        w_rf_poro = (
            (self._p_vol * rf_cell).reshape(-1)[self._poro_pt_idx]
            if (n_s > 0 and n_p > 0 and self._poro_pt_idx.numel() > 0)
            else None
        )
        phi_sens = None
        if self._sensor_phi_base is not None and self._sensor_is_poro_t is not None:
            sens_freg = torch.as_tensor(
                [self._fluid_reg_idx.get(rn, 0) for rn in self.model.sensor_regions],
                dtype=torch.int64,
                device=self.t_device,
            )
            phi_sens = self._sensor_phi_base * s_phi[sens_freg]

        def _kick(
            step_i: int, u_s: Any, v_s: Any, p_s: Any, q_s: Any, z_s: Any, upd_z: bool
        ) -> tuple[Any, Any, Any]:
            if n_s > 0:
                ru = -self._solid_internal_t(u_s, v_s, p_s, s_C, s_Cv, s_alpha_B, s_alpha_B_voigt)
                if self._F_u is not None and s_u_t is not None:
                    ru = ru + s_u_t[step_i] * self._F_u
                rhs_v = dt_f * (ru - M_u_sp.unsqueeze(-1) * v_s)
            else:
                rhs_v = None

            q_loc = dq_star_loc = None
            if n_p > 0:
                gp = self._grad_p_t(p_s)
                if (
                    aniso_p
                    and R_exp is not None
                    and dt_inv_meff_loc is not None
                    and d_q_loc is not None
                ):
                    gp_loc = torch.sum(R_exp * gp.unsqueeze(-1), dim=-2)
                    q_loc = torch.sum(R_exp * q_s.unsqueeze(-1), dim=-2)
                    if self.max_poles > 0 and b_ac_exp is not None:
                        h_mem = torch.sum(b_ac_exp * z_s, dim=-1)
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc + h_mem)
                    else:
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc)
                    dq_star = torch.sum(R_exp * dq_star_loc.unsqueeze(-2), dim=-1)
                else:
                    assert dt_inv_meff is not None and d_q is not None
                    if self.max_poles > 0 and b_ac_exp is not None:
                        h_mem = torch.sum(b_ac_exp * z_s, dim=-1)
                        dq_star = dt_inv_meff.unsqueeze(-1) * (
                            -gp - d_q.unsqueeze(-1) * q_s + h_mem
                        )
                    else:
                        dq_star = dt_inv_meff.unsqueeze(-1) * (-gp - d_q.unsqueeze(-1) * q_s)
                if rhs_v is not None and w_rf_poro is not None:
                    dqs_p = dq_star.reshape(-1, self.dim)[self._poro_pt_idx]
                    rhs_v = rhs_v.index_add(
                        0, self._poro_s_target, -w_rf_poro.unsqueeze(-1) * dqs_p
                    )
            else:
                dq_star = None

            if n_s > 0 and rhs_v is not None:
                if aniso_p and inv_M_hat_mat is not None:
                    dv = torch.sum(inv_M_hat_mat * rhs_v.unsqueeze(-2), dim=-1)
                else:
                    dv = rhs_v * inv_M_hat_eff
                v_n = v_s + dv
            else:
                dv = None
                v_n = v_s

            if n_p > 0 and dq_star is not None:
                if aniso_p and R_exp is not None and dq_star_loc is not None and q_loc is not None:
                    dq_loc = dq_star_loc
                    if dv is not None and R_poro is not None and rf_invm_loc_poro is not None:
                        dv_p = dv[self._poro_s_target]
                        dv_loc = torch.sum(R_poro * dv_p.unsqueeze(-1), dim=-2)
                        corr = torch.zeros_like(dq_loc.reshape(-1, self.dim))
                        corr = corr.index_add(0, self._poro_pt_idx, -rf_invm_loc_poro * dv_loc)
                        dq_loc = dq_loc + corr.reshape(dq_loc.shape)
                    q_n_loc = q_loc + dq_loc
                    q_n = torch.sum(R_exp * q_n_loc.unsqueeze(-2), dim=-1)
                    if (
                        upd_z
                        and self.max_poles > 0
                        and zeta_a_exp is not None
                        and zeta_b_exp is not None
                    ):
                        z_n = zeta_a_exp * z_s + zeta_b_exp * (q_n_loc + q_loc).unsqueeze(-1)
                    else:
                        z_n = z_s
                else:
                    dq = dq_star
                    if dv is not None and rf_invm_poro is not None:
                        dv_p = dv[self._poro_s_target]
                        corr = torch.zeros_like(dq.reshape(-1, self.dim))
                        corr = corr.index_add(
                            0, self._poro_pt_idx, -rf_invm_poro.unsqueeze(-1) * dv_p
                        )
                        dq = dq + corr.reshape(dq.shape)
                    q_n = q_s + dq
                    if (
                        upd_z
                        and self.max_poles > 0
                        and zeta_a_exp is not None
                        and zeta_b_exp is not None
                    ):
                        z_n = zeta_a_exp * z_s + zeta_b_exp * (q_n + q_s).unsqueeze(-1)
                    else:
                        z_n = z_s
            else:
                q_n, z_n = q_s, z_s
            return v_n, q_n, z_n

        # Pack thermal states into a single flat tensor (total_th_poles, n_p) for checkpointing
        th_slices: list[tuple[int, int]] = []
        tot_th = 0
        for g_i in range(self.n_th_groups):
            lg = len(self._th_poles_t[g_i])
            th_slices.append((tot_th, tot_th + lg))
            tot_th += lg

        def _advance_chunk(
            s0: int, s1: int, u_s: Any, v_s: Any, p_s: Any, q_s: Any, z_s: Any, xi_s: Any
        ) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
            rec: list[Any] = []
            for st in range(s0, s1):
                vp, qp = v_s, q_s
                v_s, q_s, z_s = _kick(st, u_s, vp, p_s, qp, z_s, True)
                if st > 0 and st % self.sample_every == 0:
                    rec.append(
                        self._sample_t(u_s, 0.5 * (vp + v_s), p_s, 0.5 * (qp + q_s), phi_sens)
                    )
                if n_s > 0:
                    u_s = u_s + dt_f * v_s
                if n_p > 0:
                    rp = -self._biot_div_v_t(v_s, p_alpha_B, p_alpha_B_voigt) + self._div_flux_p_t(
                        self._p_vol.unsqueeze(-1) * q_s
                    )
                    if self._F_p is not None and s_p_t is not None:
                        rp = rp + s_p_t[st] * self._F_p
                    if tot_th > 0:
                        for g_i, (m_g, wt_c, _, _) in enumerate(th_groups_t):
                            a0, a1 = th_slices[g_i]
                            rp = rp + m_g * torch.sum(wt_c.unsqueeze(-1) * xi_s[a0:a1], dim=0)
                    p_old = p_s
                    p_s = p_decay * p_old + p_scale * rp
                    if imp_pairs:
                        p_upd = p_s.clone()
                        for ia, ib, wk, aaa, abb, aab, inv_det in imp_pairs:
                            pa0, pb0 = p_old[ia], p_old[ib]
                            diff0 = pa0 - pb0
                            ra = (
                                (M_p_lump[ia] - half_dt * D_p_diag[ia]) * pa0
                                + dt_f * rp[ia]
                                - half_dt * wk * diff0
                            )
                            rb = (
                                (M_p_lump[ib] - half_dt * D_p_diag[ib]) * pb0
                                + dt_f * rp[ib]
                                + half_dt * wk * diff0
                            )
                            p_upd[ia] = ((abb * ra - aab * rb) * inv_det) * self._free_p_1d[ia]
                            p_upd[ib] = ((aaa * rb - aab * ra) * inv_det) * self._free_p_1d[ib]
                        p_s = p_upd
                    if (
                        self._pdir_idx is not None
                        and self._pdir_vals is not None
                        and s_pdir_t is not None
                    ):
                        p_s = p_s.clone()
                        p_s[self._pdir_idx] = self._pdir_vals * s_pdir_t[st + 1]
                    if tot_th > 0:
                        p_sum = p_s + p_old
                        xi_parts = []
                        for g_i, (_, _, a_k, b_k) in enumerate(th_groups_t):
                            a0, a1 = th_slices[g_i]
                            xi_parts.append(
                                a_k.unsqueeze(-1) * xi_s[a0:a1]
                                + b_k.unsqueeze(-1) * p_sum.unsqueeze(0)
                            )
                        xi_s = torch.cat(xi_parts, dim=0)
            out_c = (
                torch.stack(rec, dim=0)
                if rec
                else torch.zeros(
                    (0, *self._out_shape[1:]), dtype=self.t_dtype, device=self.t_device
                )
            )
            return u_s, v_s, p_s, q_s, z_s, xi_s, out_c

        u = torch.zeros((n_s, self.dim), dtype=self.t_dtype, device=self.t_device)
        v = torch.zeros((n_s, self.dim), dtype=self.t_dtype, device=self.t_device)
        p = torch.zeros((n_p,), dtype=self.t_dtype, device=self.t_device)
        q = torch.zeros(self.q_shape, dtype=self.t_dtype, device=self.t_device)
        z = (
            torch.zeros((*self.q_shape, self.max_poles), dtype=self.t_dtype, device=self.t_device)
            if self.max_poles > 0
            else torch.zeros((1,), dtype=self.t_dtype, device=self.t_device)
        )
        xi = (
            torch.zeros((tot_th, n_p), dtype=self.t_dtype, device=self.t_device)
            if tot_th > 0
            else torch.zeros((1,), dtype=self.t_dtype, device=self.t_device)
        )
        if self._pdir_idx is not None and self._pdir_vals is not None and s_pdir_t is not None:
            p = p.clone()
            p[self._pdir_idx] = self._pdir_vals * s_pdir_t[0]

        chunks_out: list[Any] = [self._sample_t(u, v, p, q, phi_sens).unsqueeze(0)]
        K = max(1, self.checkpoint_every)
        use_ckpt = torch.is_grad_enabled() and self.n_steps > K
        for s0 in range(0, self.n_steps, K):
            s1 = min(s0 + K, self.n_steps)
            if use_ckpt:
                u, v, p, q, z, xi, out_c = checkpoint(
                    lambda uu, vv, pp, qq, zz, xx, a=s0, b=s1: _advance_chunk(
                        a, b, uu, vv, pp, qq, zz, xx
                    ),
                    u,
                    v,
                    p,
                    q,
                    z,
                    xi,
                    use_reentrant=False,
                )
            else:
                u, v, p, q, z, xi, out_c = _advance_chunk(s0, s1, u, v, p, q, z, xi)
            if out_c.shape[0] > 0:
                chunks_out.append(out_c)

        if self.n_steps > 0 and self.n_steps % self.sample_every == 0:
            if self.observable in ("velocity", "darcy_velocity", "particle_velocity"):
                vp, qp = v, q
                v_e, q_e, _ = _kick(self.n_steps, u, vp, p, qp, z, False)
                chunks_out.append(
                    self._sample_t(u, 0.5 * (vp + v_e), p, 0.5 * (qp + q_e), phi_sens).unsqueeze(0)
                )
            else:
                chunks_out.append(self._sample_t(u, v, p, q, phi_sens).unsqueeze(0))

        return torch.cat(chunks_out, dim=0)

    # ------------------------------------------------------------------
    # Unstructured per-region forward pass (full Biot + Lame/Voigt + JCA + aniso)
    # ------------------------------------------------------------------
    def _forward_unstructured(
        self,
        el_mode: str,
        el_val: Any,
        s_dens: Any,
        s_damp: Any,
        s_fbulk: Any,
        s_fdens: Any,
        s_phi: Any,
        s_alpha: Any,
        s_kgrain: Any,
        s_u_t: Any | None,
        s_p_t: Any | None,
        s_pdir_t: Any | None,
        checkpoint: Any,
    ) -> Any:
        torch = _import_torch()
        dt_f = float(self.dt)
        half_dt = 0.5 * dt_f
        dim = self.dim
        N_u = self.model.n_solid_all_dofs
        N_p = self.model.n_fluid_all_dofs
        n_q = len(self._ops.q_vol)

        # Resolve per-solid-region elasticity tensors C_r (n_solid_regions, nv, nv) & Kb_r
        use_voigt_basis = el_mode != "stiffness_scale"
        if use_voigt_basis or self.has_aniso_ab:
            self._ensure_unstructured_voigt_basis()
        if el_mode == "stiffness_scale":
            s_stiff = el_val  # (n_sreg,)
            s_C_reg = self._sreg_C0 * s_stiff[:, None, None]
            s_Kb_reg = self._u_s_Kb0 * s_stiff
            s_voigt_w = None
        elif el_mode == "lame_scale":
            lam_r = self._sreg_lam0 * el_val[:, 0]
            mu_r = self._sreg_mu0 * el_val[:, 1]
            s_C_reg = _lame_to_voigt_t(lam_r, mu_r, dim)
            s_Kb_reg = lam_r + (2.0 / 3.0) * mu_r
            s_voigt_w = _mat_to_voigt_vec_t(s_C_reg, dim)
            s_stiff = None
        elif el_mode == "lame_params":
            lam_r, mu_r = el_val[:, 0], el_val[:, 1]
            s_C_reg = _lame_to_voigt_t(lam_r, mu_r, dim)
            s_Kb_reg = lam_r + (2.0 / 3.0) * mu_r
            s_voigt_w = _mat_to_voigt_vec_t(s_C_reg, dim)
            s_stiff = None
        elif el_mode == "voigt_scale":
            v0_r = _mat_to_voigt_vec_t(self._sreg_C0, dim)
            s_voigt_w = v0_r * el_val
            s_C_reg = _voigt_vec_to_mat_t(s_voigt_w, dim)
            s_Kb_reg = _kb_from_C_t(s_C_reg, dim)
            s_stiff = None
        else:  # voigt_C
            s_voigt_w = el_val
            s_C_reg = _voigt_vec_to_mat_t(s_voigt_w, dim)
            s_Kb_reg = _kb_from_C_t(s_C_reg, dim)
            s_stiff = None

        # Per-solid-region Biot-Gassmann rho_bulk, alpha_B (scalar & optional Voigt)
        s_phi_r = self._u_s_phi0 * s_phi[self._u_sreg_to_freg_safe]
        s_rhof_r = self._u_s_rhof0 * s_fdens[self._u_sreg_to_freg_safe]
        s_rho_r = torch.where(
            self._u_s_is_po,
            (1.0 - s_phi_r) * (self._u_s_rhos0 * s_dens) + s_phi_r * s_rhof_r,
            self._u_s_rhos0 * s_dens,
        )
        s_invKg_r = self._u_s_invKg0 / s_kgrain[self._u_sreg_to_freg_safe]
        s_ab_r = torch.where(
            self._u_s_is_po, 1.0 - s_Kb_reg * s_invKg_r, torch.zeros_like(s_Kb_reg)
        )
        s_ab_voigt_r = _alpha_B_voigt_t(s_C_reg, s_invKg_r, dim) if self.has_aniso_ab else None

        # Per-fluid-region Biot-Gassmann 1/M
        f_phi_r = self._u_f_phi0 * s_phi
        f_Kf_r = self._u_f_Kf0 * s_fbulk
        f_Kb_r = torch.where(
            self._u_f_is_po,
            s_Kb_reg[self._u_freg_to_sreg_safe] if self.n_solid_regions > 0 else self._u_f_Kb0,
            self._u_f_Kb0,
        )
        f_invKg_r = self._u_f_invKg0 / s_kgrain
        f_invM_r = torch.where(
            self._u_f_is_po,
            (1.0 - f_phi_r - f_Kb_r * f_invKg_r) * f_invKg_r
            + f_phi_r / torch.clamp(f_Kf_r, min=1e-30),
            1.0 / torch.clamp(f_Kf_r, min=1e-30),
        )

        # Exact per-region lumped solid & pressure masses
        M_u_l = (
            torch.sum(self._u_Mu_vol * s_rho_r.unsqueeze(-1), dim=0)
            if self.n_solid_regions > 0
            else torch.zeros((N_u,), dtype=self.t_dtype, device=self.t_device)
        )
        M_u_sp = (
            torch.sum(self._u_Mu_spvol * s_rho_r.unsqueeze(-1), dim=0)
            if self.n_solid_regions > 0
            else torch.zeros((N_u,), dtype=self.t_dtype, device=self.t_device)
        )
        M_p_l = (
            torch.sum(self._u_Mp_vol * f_invM_r.unsqueeze(-1), dim=0)
            if self.n_fluid_regions > 0
            else torch.zeros((N_p,), dtype=self.t_dtype, device=self.t_device)
        )
        D_p_sp = (
            torch.sum(self._u_Mp_spvol * f_invM_r.unsqueeze(-1), dim=0)
            if self.n_fluid_regions > 0
            else torch.zeros((N_p,), dtype=self.t_dtype, device=self.t_device)
        )
        D_th_diag, th_groups_t = self._build_thermal_t(
            self._u_th_by_gf, s_phi, s_fbulk, half_dt, N_p
        )
        D_p_d = D_p_sp + self._u_D_p_rad_extra + D_th_diag

        # Per-q-point differentiable Biot Darcy/JKD parameters
        q_fd = s_fdens[self._u_q_freg]
        q_ph = s_phi[self._u_q_freg]
        q_al = s_alpha[self._u_q_freg]
        q_dp = (
            s_damp[self._u_q_sreg_safe]
            if self.n_solid_regions > 0
            else torch.ones((n_q,), dtype=self.t_dtype, device=self.t_device)
        )
        q_rf_full = self._u_q_rho_f0 * q_fd
        q_rf = torch.where(self._u_q_is_po, q_rf_full, self._q_rho_f0)
        q_phi_pt = self._u_q_phi0 * q_ph

        aniso_p = (
            self.has_aniso_pores
            and self._q_m_vec0 is not None
            and self._q_b_vec0 is not None
            and self._q_jkd_idx_vec is not None
            and self._q_pore_R is not None
        )
        if aniso_p and n_q > 0:
            assert (
                self._q_m_vec0 is not None
                and self._q_b_vec0 is not None
                and self._q_jkd_idx_vec is not None
                and self._q_pore_R is not None
            )
            q_m_vec = torch.where(
                self._u_q_is_po.unsqueeze(-1),
                (self._u_q_alpha_vec0 * q_al.unsqueeze(-1))
                * q_rf_full.unsqueeze(-1)
                / torch.clamp(q_phi_pt.unsqueeze(-1), min=1e-30),
                self._q_m_vec0 * q_fd.unsqueeze(-1),
            )
            q_b_vec = torch.where(
                self._u_q_is_po.unsqueeze(-1), self._q_b_vec0 * q_dp.unsqueeze(-1), self._q_b_vec0
            )
            if self.max_poles > 0:
                w_p = self._jkd_w_tab[self._q_jkd_idx_vec]
                th_p = self._jkd_th_tab[self._q_jkd_idx_vec]
                c_k = 1.0 / (1.0 + half_dt * th_p)
                b_ac = q_b_vec.unsqueeze(-1) * w_p * c_k
                b_eff_loc = q_b_vec + torch.sum(b_ac, dim=-1)
                zeta_a = 2.0 * c_k - 1.0
                zeta_b = 1.0 - c_k
            else:
                b_eff_loc = q_b_vec
                b_ac = zeta_a = zeta_b = None
            d_q_loc = b_eff_loc + self._q_alpha_sp.unsqueeze(-1) * q_m_vec
            inv_m_eff_loc = 1.0 / (q_m_vec + half_dt * d_q_loc)
            dt_inv_meff_loc = dt_f * inv_m_eff_loc
            n_s_nodes = self.model.n_solid_nodes
            eye_d = torch.eye(dim, dtype=self.t_dtype, device=self.t_device)
            m_u_n = (
                (M_u_l + half_dt * M_u_sp).reshape(n_s_nodes, dim)[:, 0]
                if n_s_nodes > 0
                else torch.zeros((0,), dtype=self.t_dtype, device=self.t_device)
            )
            M_hat_mat = m_u_n[:, None, None] * eye_d.unsqueeze(0)
            if N_u > 0 and self._u_poro_pt.numel() > 0:
                R_p = self._q_pore_R[self._u_poro_pt]
                inv_m_p = inv_m_eff_loc[self._u_poro_pt]
                inv_m_g = torch.sum(
                    (R_p * inv_m_p.unsqueeze(-2)).unsqueeze(-2) * R_p.unsqueeze(-3), dim=-1
                )
                sub_m = (self._q_vol * (q_rf * q_rf))[self._u_poro_pt, None, None] * inv_m_g
                M_hat_mat = M_hat_mat.index_add(0, self._u_poro_sn, -sub_m)
            inv_M_hat_mat = (
                _invert_spd_batch_t(M_hat_mat, self._free_s_u.reshape(n_s_nodes, dim))
                if n_s_nodes > 0
                else None
            )
            R_poro_u = self._q_pore_R[self._u_poro_pt] if self._u_poro_pt.numel() > 0 else None
            rf_invm_loc_u = (
                (q_rf.unsqueeze(-1) * inv_m_eff_loc)[self._u_poro_pt]
                if self._u_poro_pt.numel() > 0
                else None
            )
            d_q = dt_inv_meff = inv_M_hat = rf_invm_p = None
        else:
            q_m = torch.where(
                self._u_q_is_po,
                (self._u_q_alpha0 * q_al) * q_rf_full / torch.clamp(q_phi_pt, min=1e-30),
                self._q_m0 * q_fd,
            )
            q_b = torch.where(self._u_q_is_po, self._q_b0 * q_dp, self._q_b0)
            if self.max_poles > 0 and n_q > 0:
                w_p = self._jkd_w_tab[self._q_jkd_idx]
                th_p = self._jkd_th_tab[self._q_jkd_idx]
                c_k = 1.0 / (1.0 + half_dt * th_p)
                b_ac = q_b.unsqueeze(-1) * w_p * c_k
                b_eff = q_b + torch.sum(b_ac, dim=-1)
                zeta_a = 2.0 * c_k - 1.0
                zeta_b = 1.0 - c_k
            else:
                b_eff = q_b
                b_ac = zeta_a = zeta_b = None
            d_q = b_eff + self._q_alpha_sp * q_m
            inv_m_eff = 1.0 / (q_m + half_dt * d_q)
            dt_inv_meff = dt_f * inv_m_eff
            M_hat_eff = M_u_l + half_dt * M_u_sp
            if N_u > 0 and self._u_poro_pt.numel() > 0:
                sub = (self._q_vol * (q_rf * q_rf) * inv_m_eff)[self._u_poro_pt]
                for d in range(dim):
                    M_hat_eff = M_hat_eff.index_add(0, self._u_poro_sn * dim + d, -sub)
            inv_M_hat = (
                torch.where(
                    M_hat_eff > 0.0,
                    1.0 / torch.clamp(M_hat_eff, min=1e-30),
                    torch.zeros_like(M_hat_eff),
                )
                * self._free_s_u
            )
            rf_invm_p = (q_rf * inv_m_eff)[self._u_poro_pt] if self._u_poro_pt.numel() > 0 else None
            d_q_loc = dt_inv_meff_loc = inv_M_hat_mat = R_poro_u = rf_invm_loc_u = None

        p_den = M_p_l + half_dt * D_p_d
        p_decay = (
            torch.where(
                p_den > 0.0,
                (M_p_l - half_dt * D_p_d) / torch.clamp(p_den, min=1e-30),
                torch.zeros_like(p_den),
            )
            * self._free_p_u
        )
        p_scale = (
            torch.where(p_den > 0.0, dt_f / torch.clamp(p_den, min=1e-30), torch.zeros_like(p_den))
            * self._free_p_u
        )

        has_imp = self._imp_ia.numel() > 0
        if has_imp:
            ia, ib, wk = self._imp_ia, self._imp_ib, self._imp_wk
            imp_aaa = M_p_l[ia] + half_dt * (D_p_d[ia] + wk)
            imp_abb = M_p_l[ib] + half_dt * (D_p_d[ib] + wk)
            imp_aab = -half_dt * wk
            imp_inv_det = 1.0 / (imp_aaa * imp_abb - imp_aab * imp_aab)
        else:
            ia = ib = wk = imp_aaa = imp_abb = imp_aab = imp_inv_det = None

        w_rf_p = (self._q_vol * q_rf)[self._u_poro_pt] if self._u_poro_pt.numel() > 0 else None
        phi_sens_u = None
        if self._sensor_phi_base is not None and self._sensor_is_poro_t is not None:
            sens_freg = torch.as_tensor(
                [self._fluid_reg_idx.get(rn, 0) for rn in self.model.sensor_regions],
                dtype=torch.int64,
                device=self.t_device,
            )
            phi_sens_u = self._sensor_phi_base * s_phi[sens_freg]

        def _apply_Ku_Du(u_s: Any, v_s: Any) -> Any:
            acc = torch.zeros((N_u,), dtype=self.t_dtype, device=self.t_device)
            if use_voigt_basis:
                assert (
                    self._u_voigt_basis is not None
                    and self._u_voigt_sp_basis is not None
                    and s_voigt_w is not None
                )
                for sr in range(self.n_solid_regions):
                    for k in range(self.n_voigt):
                        acc = acc - s_voigt_w[sr, k] * _spmm_vec(self._u_voigt_basis[sr][k], u_s)
                        if self._u_Dsp_has[sr]:
                            acc = acc - s_voigt_w[sr, k] * _spmm_vec(
                                self._u_voigt_sp_basis[sr][k], v_s
                            )
                    if self._u_Dcv_has[sr]:
                        acc = acc - s_damp[sr] * _spmm_vec(self._u_Dcv_sreg_t[sr], v_s)
            else:
                assert s_stiff is not None
                for sr in range(self.n_solid_regions):
                    acc = acc - s_stiff[sr] * _spmm_vec(self._u_K_sreg_t[sr], u_s)
                    if self._u_Dsp_has[sr]:
                        acc = acc - s_stiff[sr] * _spmm_vec(self._u_Dsp_sreg_t[sr], v_s)
                    if self._u_Dcv_has[sr]:
                        acc = acc - s_damp[sr] * _spmm_vec(self._u_Dcv_sreg_t[sr], v_s)
            return acc

        def _apply_Btot(p_s: Any) -> Any:
            acc = (
                -_spmm_vec(self._u_Cif_t, p_s)
                if self._u_Cif_has
                else torch.zeros((N_u,), dtype=self.t_dtype, device=self.t_device)
            )
            for sr in range(self.n_solid_regions):
                if not self._u_Qunit_has[sr]:
                    continue
                if bool(self._u_s_abw[sr]) and s_ab_voigt_r is not None:
                    assert self._u_q_voigt_basis is not None
                    for vi in range(self.nv):
                        acc = acc + s_ab_voigt_r[sr, vi] * _spmm_vec(
                            self._u_q_voigt_basis[sr][vi], p_s
                        )
                else:
                    acc = acc + s_ab_r[sr] * _spmm_vec(self._u_Qunit_sreg_t[sr], p_s)
            return acc

        def _apply_Btot_T(v_s: Any) -> Any:
            acc = (
                -_spmm_vec(self._u_Cif_T_t, v_s)
                if self._u_Cif_has
                else torch.zeros((N_p,), dtype=self.t_dtype, device=self.t_device)
            )
            for sr in range(self.n_solid_regions):
                if not self._u_Qunit_has[sr]:
                    continue
                if bool(self._u_s_abw[sr]) and s_ab_voigt_r is not None:
                    assert self._u_q_voigt_T_basis is not None
                    for vi in range(self.nv):
                        acc = acc + s_ab_voigt_r[sr, vi] * _spmm_vec(
                            self._u_q_voigt_T_basis[sr][vi], v_s
                        )
                else:
                    acc = acc + s_ab_r[sr] * _spmm_vec(self._u_Qunit_T_sreg_t[sr], v_s)
            return acc

        def _kick_u(
            st: int, u_s: Any, v_s: Any, p_s: Any, q_s: Any, z_s: Any, upd_z: bool
        ) -> tuple[Any, Any, Any]:
            if N_u > 0:
                ru = _apply_Ku_Du(u_s, v_s) + _apply_Btot(p_s)
                if self._F_u is not None and s_u_t is not None:
                    ru = ru + s_u_t[st] * self._F_u
                rhs_v = dt_f * (ru - M_u_sp * v_s)
            else:
                rhs_v = None

            q_loc = dq_star_loc = None
            if n_q > 0:
                if (
                    aniso_p
                    and self._q_pore_R is not None
                    and dt_inv_meff_loc is not None
                    and d_q_loc is not None
                ):
                    gp_all = torch.stack(
                        [_spmm_vec(self._G_p_t[d], p_s) for d in range(dim)], dim=-1
                    )
                    gp_loc = torch.sum(self._q_pore_R * gp_all.unsqueeze(-1), dim=-2)
                    q_loc = torch.sum(self._q_pore_R * q_s.unsqueeze(-1), dim=-2)
                    if self.max_poles > 0 and b_ac is not None:
                        h_mem = torch.sum(b_ac * z_s, dim=-1)
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc + h_mem)
                    else:
                        dq_star_loc = dt_inv_meff_loc * (-gp_loc - d_q_loc * q_loc)
                    dq_star = torch.sum(self._q_pore_R * dq_star_loc.unsqueeze(-2), dim=-1)
                else:
                    h_mem = (
                        torch.sum(b_ac.unsqueeze(1) * z_s, dim=-1)
                        if (self.max_poles > 0 and b_ac is not None)
                        else None
                    )
                    cols = []
                    for d in range(dim):
                        gpd = _spmm_vec(self._G_p_t[d], p_s)
                        term = -gpd - d_q * q_s[:, d] + (h_mem[:, d] if h_mem is not None else 0.0)
                        cols.append(dt_inv_meff * term)
                    dq_star = torch.stack(cols, dim=-1)
                if rhs_v is not None and w_rf_p is not None:
                    for d in range(dim):
                        rhs_v = rhs_v.index_add(
                            0, self._u_poro_sn * dim + d, -w_rf_p * dq_star[self._u_poro_pt, d]
                        )
            else:
                dq_star = None

            if N_u > 0 and rhs_v is not None:
                if aniso_p and inv_M_hat_mat is not None:
                    dv = torch.sum(
                        inv_M_hat_mat * rhs_v.reshape(self.model.n_solid_nodes, dim).unsqueeze(-2),
                        dim=-1,
                    ).reshape(N_u)
                else:
                    dv = rhs_v * inv_M_hat
                v_n = v_s + dv
            else:
                dv, v_n = None, v_s

            if n_q > 0 and dq_star is not None:
                if (
                    aniso_p
                    and self._q_pore_R is not None
                    and dq_star_loc is not None
                    and q_loc is not None
                ):
                    dq_loc = dq_star_loc
                    if dv is not None and R_poro_u is not None and rf_invm_loc_u is not None:
                        dv_p = dv.reshape(self.model.n_solid_nodes, dim)[self._u_poro_sn]
                        dv_loc = torch.sum(R_poro_u * dv_p.unsqueeze(-1), dim=-2)
                        corr = torch.zeros_like(dq_loc).index_add(
                            0, self._u_poro_pt, -rf_invm_loc_u * dv_loc
                        )
                        dq_loc = dq_loc + corr
                    q_n_loc = q_loc + dq_loc
                    q_n = torch.sum(self._q_pore_R * q_n_loc.unsqueeze(-2), dim=-1)
                    if upd_z and self.max_poles > 0 and zeta_a is not None and zeta_b is not None:
                        z_n = zeta_a * z_s + zeta_b * (q_n_loc + q_loc).unsqueeze(-1)
                    else:
                        z_n = z_s
                else:
                    dq = dq_star
                    if dv is not None and rf_invm_p is not None:
                        corr_cols = [
                            torch.zeros((n_q,), dtype=self.t_dtype, device=self.t_device).index_add(
                                0, self._u_poro_pt, -rf_invm_p * dv[self._u_poro_sn * dim + d]
                            )
                            for d in range(dim)
                        ]
                        dq = dq + torch.stack(corr_cols, dim=-1)
                    q_n = q_s + dq
                    if upd_z and self.max_poles > 0 and zeta_a is not None and zeta_b is not None:
                        z_n = zeta_a.unsqueeze(1) * z_s + zeta_b.unsqueeze(1) * (
                            q_n + q_s
                        ).unsqueeze(-1)
                    else:
                        z_n = z_s
            else:
                q_n, z_n = q_s, z_s
            return v_n, q_n, z_n

        th_slices: list[tuple[int, int]] = []
        tot_th = 0
        for g_i in range(self.n_th_groups):
            lg = len(self._th_poles_t[g_i])
            th_slices.append((tot_th, tot_th + lg))
            tot_th += lg

        def _chunk_u(
            s0: int, s1: int, u_s: Any, v_s: Any, p_s: Any, q_s: Any, z_s: Any, xi_s: Any
        ) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
            rec: list[Any] = []
            for st in range(s0, s1):
                vp, qp = v_s, q_s
                v_s, q_s, z_s = _kick_u(st, u_s, vp, p_s, qp, z_s, True)
                if st > 0 and st % self.sample_every == 0:
                    rec.append(
                        self._sample_t(u_s, 0.5 * (vp + v_s), p_s, 0.5 * (qp + q_s), phi_sens_u)
                    )
                if N_u > 0:
                    u_s = u_s + dt_f * v_s
                if N_p > 0:
                    rp = (
                        -_apply_Btot_T(v_s)
                        if N_u > 0
                        else torch.zeros((N_p,), dtype=self.t_dtype, device=self.t_device)
                    )
                    for d in range(dim):
                        rp = rp + _spmm_vec(self._G_p_T_t[d], self._q_vol * q_s[:, d])
                    if self._F_p is not None and s_p_t is not None:
                        rp = rp + s_p_t[st] * self._F_p
                    if tot_th > 0:
                        for g_i, (m_g, wt_c, _, _) in enumerate(th_groups_t):
                            a0, a1 = th_slices[g_i]
                            rp = rp + m_g * torch.sum(wt_c.unsqueeze(-1) * xi_s[a0:a1], dim=0)
                    p_old = p_s
                    p_s = p_decay * p_old + p_scale * rp
                    if has_imp and ia is not None and ib is not None and wk is not None:
                        pa0, pb0 = p_old[ia], p_old[ib]
                        diff0 = pa0 - pb0
                        ra = (
                            (M_p_l[ia] - half_dt * D_p_d[ia]) * pa0
                            + dt_f * rp[ia]
                            - half_dt * wk * diff0
                        )
                        rb = (
                            (M_p_l[ib] - half_dt * D_p_d[ib]) * pb0
                            + dt_f * rp[ib]
                            + half_dt * wk * diff0
                        )
                        p_upd = p_s.clone()
                        p_upd[ia] = ((imp_abb * ra - imp_aab * rb) * imp_inv_det) * self._free_p_u[
                            ia
                        ]
                        p_upd[ib] = ((imp_aaa * rb - imp_aab * ra) * imp_inv_det) * self._free_p_u[
                            ib
                        ]
                        p_s = p_upd
                    if (
                        self._pdir_idx is not None
                        and self._pdir_vals is not None
                        and s_pdir_t is not None
                    ):
                        p_s = p_s.clone()
                        p_s[self._pdir_idx] = self._pdir_vals * s_pdir_t[st + 1]
                    if tot_th > 0:
                        p_sum = p_s + p_old
                        xi_parts = []
                        for g_i, (_, _, a_k, b_k) in enumerate(th_groups_t):
                            a0, a1 = th_slices[g_i]
                            xi_parts.append(
                                a_k.unsqueeze(-1) * xi_s[a0:a1]
                                + b_k.unsqueeze(-1) * p_sum.unsqueeze(0)
                            )
                        xi_s = torch.cat(xi_parts, dim=0)
            out_c = (
                torch.stack(rec, dim=0)
                if rec
                else torch.zeros(
                    (0, *self._out_shape[1:]), dtype=self.t_dtype, device=self.t_device
                )
            )
            return u_s, v_s, p_s, q_s, z_s, xi_s, out_c

        u = torch.zeros((N_u,), dtype=self.t_dtype, device=self.t_device)
        v = torch.zeros((N_u,), dtype=self.t_dtype, device=self.t_device)
        p = torch.zeros((N_p,), dtype=self.t_dtype, device=self.t_device)
        q = torch.zeros((n_q, dim), dtype=self.t_dtype, device=self.t_device)
        z = (
            torch.zeros((n_q, dim, self.max_poles), dtype=self.t_dtype, device=self.t_device)
            if self.max_poles > 0
            else torch.zeros((1,), dtype=self.t_dtype, device=self.t_device)
        )
        xi = (
            torch.zeros((tot_th, N_p), dtype=self.t_dtype, device=self.t_device)
            if tot_th > 0
            else torch.zeros((1,), dtype=self.t_dtype, device=self.t_device)
        )
        if self._pdir_idx is not None and self._pdir_vals is not None and s_pdir_t is not None:
            p = p.clone()
            p[self._pdir_idx] = self._pdir_vals * s_pdir_t[0]
        chunks_out: list[Any] = [self._sample_t(u, v, p, q, phi_sens_u).unsqueeze(0)]
        K = max(1, self.checkpoint_every)
        use_ckpt = torch.is_grad_enabled() and self.n_steps > K
        for s0 in range(0, self.n_steps, K):
            s1 = min(s0 + K, self.n_steps)
            if use_ckpt:
                u, v, p, q, z, xi, out_c = checkpoint(
                    lambda uu, vv, pp, qq, zz, xx, a=s0, b=s1: _chunk_u(
                        a, b, uu, vv, pp, qq, zz, xx
                    ),
                    u,
                    v,
                    p,
                    q,
                    z,
                    xi,
                    use_reentrant=False,
                )
            else:
                u, v, p, q, z, xi, out_c = _chunk_u(s0, s1, u, v, p, q, z, xi)
            if out_c.shape[0] > 0:
                chunks_out.append(out_c)
        if self.n_steps > 0 and self.n_steps % self.sample_every == 0:
            if self.observable in ("velocity", "darcy_velocity", "particle_velocity"):
                vp, qp = v, q
                v_e, q_e, _ = _kick_u(self.n_steps, u, vp, p, qp, z, False)
                chunks_out.append(
                    self._sample_t(u, 0.5 * (vp + v_e), p, 0.5 * (qp + q_e), phi_sens_u).unsqueeze(
                        0
                    )
                )
            else:
                chunks_out.append(self._sample_t(u, v, p, q, phi_sens_u).unsqueeze(0))
        return torch.cat(chunks_out, dim=0)
