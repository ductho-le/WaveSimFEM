"""Core :class:`MatrixFreeAdjoint3D` setup, trial context, and method bindings."""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from typing import Any

import numpy as np

from wavesimfem.constitutive_3d import lame_voigt_3d, voigt21_to_matrix
from wavesimfem.device import CPU_DEVICE, DeviceInfo, select_device
from wavesimfem.errors import StabilityBoundError
from wavesimfem.materials import _gll_1d, sampled_time_grid
from wavesimfem.matrix_free._adjoint.cell_field import (
    _apply_solid_cell_hetero_cpu as _cf_apply_solid_cell_hetero_cpu,
)
from wavesimfem.matrix_free._adjoint.cell_field import (
    _assemble_cell_mass_3d as _cf_assemble_cell_mass_3d,
)
from wavesimfem.matrix_free._adjoint.cell_field import (
    _check_cell_field_stability as _cf_check_cell_field_stability,
)
from wavesimfem.matrix_free._adjoint.cell_field import (
    _get_cuda_hetero_solid_op as _cf_get_cuda_hetero_solid_op,
)
from wavesimfem.matrix_free._adjoint.cell_field import (
    _prepare_cell_field_ctx as _cf_prepare_cell_field_ctx,
)
from wavesimfem.matrix_free._adjoint.cell_field import (
    _reduce_cell_mass_grad_3d as _cf_reduce_cell_mass_grad_3d,
)
from wavesimfem.matrix_free._adjoint.cell_field import (
    forward_cell_field as _cf_forward_cell_field,
)
from wavesimfem.matrix_free._adjoint.cell_field import (
    make_acoustic_point_load as _cf_make_acoustic_point_load,
)
from wavesimfem.matrix_free._adjoint.kernels import (
    _VOIGT21_PAIRS,
    _compile_mf_adj_3d_module,
)
from wavesimfem.matrix_free._adjoint.operators import (
    _accum_fluid_grad_op as _op_accum_fluid_grad_op,
)
from wavesimfem.matrix_free._adjoint.operators import (
    _accum_solid_strain_grad as _op_accum_solid_strain_grad,
)
from wavesimfem.matrix_free._adjoint.operators import (
    _apply_fluid_op as _op_apply_fluid_op,
)
from wavesimfem.matrix_free._adjoint.operators import (
    _apply_solid_op as _op_apply_solid_op,
)
from wavesimfem.matrix_free._adjoint.operators import (
    _inject_sensor as _op_inject_sensor,
)
from wavesimfem.matrix_free._adjoint.operators import (
    _sample_field_patch as _op_sample_field_patch,
)
from wavesimfem.matrix_free._adjoint.operators import (
    _sample_row_dev as _op_sample_row_dev,
)
from wavesimfem.matrix_free._adjoint.operators import (
    _sensor_inv_rho_dev as _op_sensor_inv_rho_dev,
)
from wavesimfem.matrix_free._adjoint.stepping import (
    _copy_state as _st_copy_state,
)
from wavesimfem.matrix_free._adjoint.stepping import (
    _rhs_adjoint as _st_rhs_adjoint,
)
from wavesimfem.matrix_free._adjoint.stepping import (
    _rhs_forward as _st_rhs_forward,
)
from wavesimfem.matrix_free._adjoint.stepping import (
    _rk4_step_forward as _st_rk4_step_forward,
)
from wavesimfem.matrix_free._adjoint.stepping import (
    _run_backward_core as _st_run_backward_core,
)
from wavesimfem.matrix_free._adjoint.stepping import (
    _run_forward_core as _st_run_forward_core,
)
from wavesimfem.matrix_free._adjoint.stepping import (
    _zeros_state as _st_zeros_state,
)
from wavesimfem.matrix_free.bounds_3d import (
    matrix_free_certified_bounds_3d,
    matrix_free_gershgorin_bounds_3d,
)
from wavesimfem.matrix_free.kernels._sem_gll_3d import (
    compile_sem_gll_3d_module,
    sem_gll_3d_block_size,
)
from wavesimfem.matrix_free.model import _normalize_precision, _precompute_source_table
from wavesimfem.matrix_free.model_3d import StructuredWaveModel3D
from wavesimfem.solvers_gpu import _CupyBackend, make_backend


# ---------------------------------------------------------------------------
# Matrix-Free 3D GLL Adjoint Engine (Zero CSR Matrices)
# ---------------------------------------------------------------------------
class MatrixFreeAdjoint3D:
    """Zero-CSR-matrix checkpointed 3D GLL discrete-adjoint RK4 engine (``Q1-Q5``).

    Matches the exact physical-coordinate API and numerical semantics of
    :class:`~wavesimfem.autograd.DifferentiableWaveSolver` while operating
    directly on structured 3D ``(Ny, Nz, Nx)`` GLL arrays on CPU and CUDA.
    """

    def __init__(
        self,
        model: StructuredWaveModel3D,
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
        step_bound: str = "certified",
        parameterization: str = "auto",
    ) -> None:
        if not isinstance(model, StructuredWaveModel3D):
            raise ValueError(
                "MatrixFreeAdjoint3D requires a 3D StructuredWaveModel3D (Q1-Q5 collocated GLL)"
            )
        if out_of_box_mode not in ("raise", "nan", "inf"):
            raise ValueError(
                f"out_of_box_mode must be 'raise', 'nan', or 'inf', got {out_of_box_mode!r}"
            )
        if step_bound not in ("gershgorin", "certified"):
            raise ValueError(f"step_bound must be 'gershgorin' or 'certified', got {step_bound!r}")
        if checkpoint_every is not None and (
            isinstance(checkpoint_every, (bool, np.bool_))
            or not isinstance(checkpoint_every, (int, np.integer))
            or int(checkpoint_every) < 1
        ):
            raise ValueError(
                f"checkpoint_every must be a positive integer, got {checkpoint_every!r}"
            )
        for name, val in (
            ("max_stiffness_scale", max_stiffness_scale),
            ("min_density_scale", min_density_scale),
            ("max_damping_scale", max_damping_scale),
            ("max_fluid_bulk_scale", max_fluid_bulk_scale),
            ("min_fluid_density_scale", min_fluid_density_scale),
        ):
            if (
                isinstance(val, (bool, np.bool_))
                or not math.isfinite(float(val))
                or float(val) <= 0.0
            ):
                raise ValueError(f"{name} must be finite and positive, got {val!r}")
        self.model = model
        self.cfg = model.cfg
        self.dim = 3
        self.degree = model.degree
        self.precision = _normalize_precision(precision)
        self.out_of_box_mode = out_of_box_mode
        self.step_bound = step_bound

        req_param = str(parameterization).strip().lower()
        self.parameterization = "scalar" if req_param == "auto" else req_param
        if self.parameterization not in ("scalar", "isotropic", "voigt"):
            raise ValueError(
                f"3D MatrixFreeAdjoint3D parameterization must be 'auto', 'scalar', "
                f"'isotropic', or 'voigt', got {parameterization!r}"
            )
        self._n_voigt = 21
        self._n_k_basis = (
            1
            if self.parameterization == "scalar"
            else (2 if self.parameterization == "isotropic" else 21)
        )

        if isinstance(device, DeviceInfo):
            self.device_info = device
        else:
            req = self.cfg.get("device", "cpu") if device is None else str(device)
            self.device_info = CPU_DEVICE if req == "cpu" else select_device(req)
        self.backend = make_backend(self.device_info, self.precision)
        self.is_cuda = isinstance(self.backend, _CupyBackend)
        if self.is_cuda:
            if model.periodic_x and (model.nx < 2 or model.nx % 2 != 0):
                raise ValueError(
                    "3D matrix-free CUDA adjoint requires even nx >= 2 for periodic x; "
                    f"got nx={model.nx}"
                )
            if model.periodic_z and (model.nz < 2 or model.nz % 2 != 0):
                raise ValueError(
                    "3D matrix-free CUDA adjoint requires even nz >= 2 for periodic z; "
                    f"got nz={model.nz}"
                )
        self.device_id = self.backend.device_id if isinstance(self.backend, _CupyBackend) else -1

        self.observable = str(model.observable)
        self.n_sensors = len(model.sensor_x)
        self.Ny_s, self.Ny_f, self.Nz, self.Nx = model.Ny_s, model.Ny_f, model.Nz, model.Nx
        self.has_solid = self.Ny_s > 0
        self.has_fluid = self.Ny_f > 0
        self.need_p_int = bool(self.has_fluid and self.observable == "particle_velocity")
        self.has_pres_field = model.pres_field is not None

        # Partition regions into solid_regions / fluid_regions matching RegionOperatorBasis ordering
        self._solid_regions = [rs for rs in model.regions if not rs.is_fluid]
        self._fluid_regions = [rs for rs in model.regions if rs.is_fluid]
        self.n_solid_regions = len(self._solid_regions)
        self.n_fluid_regions = len(self._fluid_regions)
        self._s_reg_ey_slices = [
            slice(rs.cell_row_start, rs.cell_row_end) for rs in self._solid_regions
        ]
        self._f_reg_ey_slices = [
            slice(rs.cell_row_start, rs.cell_row_end) for rs in self._fluid_regions
        ]

        # Precompute per-region baseline D, Dv, rho, inv_K, inv_rho, and 1D y-mass/radiation vectors
        _, gll_w, d1 = _gll_1d(model.degree)
        self._gll_w = gll_w
        self._d1 = d1
        self._w3 = np.einsum("a,b,c->abc", gll_w, gll_w, gll_w)
        p1 = model.degree + 1

        self._s_reg_D_base = np.zeros((self.n_solid_regions, 21), dtype=np.float64)
        self._s_reg_Dv_base = np.zeros((self.n_solid_regions, 21), dtype=np.float64)
        self._s_reg_has_visco = np.zeros(self.n_solid_regions, dtype=bool)
        self._s_reg_rho_base = np.zeros(self.n_solid_regions, dtype=np.float64)
        self._wy_s_reg = np.zeros((self.n_solid_regions, self.Ny_s), dtype=np.float64)
        self._s_cell_reg = np.zeros(model.ny_s_cells, dtype=np.int32)
        for r_idx, rs in enumerate(self._solid_regions):
            c0, c1 = rs.cell_row_start, rs.cell_row_end
            self._s_cell_reg[c0:c1] = r_idx
            self._s_reg_D_base[r_idx] = model.s_cell_D[c0]
            self._s_reg_Dv_base[r_idx] = model.s_cell_Dv[c0]
            self._s_reg_has_visco[r_idx] = bool(np.any(model.s_cell_Dv[c0] != 0.0))
            self._s_reg_rho_base[r_idx] = float(model.s_cell_rho[c0])
            for ey in range(c0, c1):
                yb = int(model.s_cell_node_base[ey])
                self._wy_s_reg[r_idx, yb : yb + p1] += (
                    float(model.s_cell_hy[ey]) * float(model.s_cell_rho[ey]) * gll_w
                )

        self._f_reg_inv_K_base = np.zeros(self.n_fluid_regions, dtype=np.float64)
        self._f_reg_inv_rho_base = np.zeros(self.n_fluid_regions, dtype=np.float64)
        self._wy_p_reg = np.zeros((self.n_fluid_regions, self.Ny_f), dtype=np.float64)
        self._f_cell_reg = np.zeros(model.ny_f_cells, dtype=np.int32)
        # Per-fluid-region physical radiation face weights (multiplied by 1/sqrt(K_sc*rho_sc))
        self._rad_y_reg = np.zeros((self.n_fluid_regions, self.Ny_f), dtype=np.float64)
        self._rad_x_left_reg = np.zeros((self.n_fluid_regions, self.Ny_f), dtype=np.float64)
        self._rad_x_right_reg = np.zeros((self.n_fluid_regions, self.Ny_f), dtype=np.float64)
        self._rad_z_back_reg = np.zeros((self.n_fluid_regions, self.Ny_f), dtype=np.float64)
        self._rad_z_front_reg = np.zeros((self.n_fluid_regions, self.Ny_f), dtype=np.float64)
        has_rad_bot = bool(self.Ny_f > 0 and model.rad_y_diag[0] != 0.0)
        has_rad_top = bool(self.Ny_f > 0 and model.rad_y_diag[self.Ny_f - 1] != 0.0)
        has_rad_left = bool(not model.periodic_x and np.any(model.rad_left_diag != 0.0))
        has_rad_right = bool(not model.periodic_x and np.any(model.rad_right_diag != 0.0))
        has_rad_back = bool(not model.periodic_z and np.any(model.rad_back_diag != 0.0))
        has_rad_front = bool(not model.periodic_z and np.any(model.rad_front_diag != 0.0))
        for r_idx, rs in enumerate(self._fluid_regions):
            c0, c1 = rs.cell_row_start, rs.cell_row_end
            self._f_cell_reg[c0:c1] = r_idx
            self._f_reg_inv_K_base[r_idx] = float(model.f_cell_inv_K[c0])
            self._f_reg_inv_rho_base[r_idx] = float(model.f_cell_inv_rho[c0])
            imp = 1.0 / (float(rs.region["rho"]) * float(rs.region["c_fluid"]))
            wy_imp_r = np.zeros(self.Ny_f, dtype=np.float64)
            for ey in range(c0, c1):
                yb = int(model.f_cell_node_base[ey])
                hy = float(model.f_cell_hy[ey])
                self._wy_p_reg[r_idx, yb : yb + p1] += hy * float(model.f_cell_inv_K[ey]) * gll_w
                wy_imp_r[yb : yb + p1] += imp * hy * gll_w
            if model.regions[0] is rs and has_rad_bot:
                self._rad_y_reg[r_idx, 0] = imp
            if model.regions[-1] is rs and has_rad_top:
                self._rad_y_reg[r_idx, self.Ny_f - 1] = imp
            if has_rad_left:
                self._rad_x_left_reg[r_idx] = wy_imp_r
            if has_rad_right:
                self._rad_x_right_reg[r_idx] = wy_imp_r
            if has_rad_back:
                self._rad_z_back_reg[r_idx] = wy_imp_r
            if has_rad_front:
                self._rad_z_front_reg[r_idx] = wy_imp_r

        # Baseline stiffness basis weights per solid region
        if self.parameterization == "scalar":
            self._basis_base = np.ones((self.n_solid_regions, 1), dtype=np.float64)
        elif self.parameterization == "isotropic":
            lame_rows = []
            for r_idx, rs in enumerate(self._solid_regions):
                C_ref = voigt21_to_matrix(self._s_reg_D_base[r_idx])
                lam0, mu0 = float(C_ref[0, 1]), float(C_ref[3, 3])
                C_iso = lame_voigt_3d(lam0, mu0)
                if float(np.max(np.abs(C_ref - C_iso))) > 1e-8 * max(
                    float(np.max(np.abs(C_ref))), 1.0
                ):
                    raise ValueError(
                        f"Solid region '{rs.name}' is anisotropic and cannot use "
                        "parameterization='isotropic'; use 'scalar' or 'voigt'."
                    )
                lame_rows.append((lam0, mu0))
            self._basis_base = (
                np.array(lame_rows, dtype=np.float64) if lame_rows else np.zeros((0, 2))
            )
        else:
            self._basis_base = self._s_reg_D_base.copy()

        # Per-sensor fluid region indices (for multi-fluid particle_velocity -1/rho_f scaling)
        self._sens_freg_indices: tuple[int, ...] = ()
        self._sens_by_fregion: list[tuple[int, np.ndarray]] = []
        if self.observable == "particle_velocity" and self.n_sensors > 0:
            name_to_fidx = {rs.name: r_idx for r_idx, rs in enumerate(self._fluid_regions)}
            s_names = getattr(model, "sensor_regions", None)
            if (
                s_names
                and len(s_names) == self.n_sensors
                and all(name in name_to_fidx for name in s_names)
            ):
                idx_list = [name_to_fidx[name] for name in s_names]
            else:
                idx_list = []
                for yb in model.sens_ybase:
                    yb_i = int(yb)
                    hit = next(
                        (
                            r_idx
                            for r_idx, rs in enumerate(self._fluid_regions)
                            if rs.node_row_start <= yb_i < rs.node_row_end
                        ),
                        -1,
                    )
                    if hit < 0:
                        break
                    idx_list.append(hit)
                if len(idx_list) != self.n_sensors:
                    s_name = str(model.sensor_region["name"])
                    if s_name not in name_to_fidx:
                        raise ValueError(
                            f"Could not map particle_velocity sensor region {s_name!r}"
                        )
                    idx_list = [name_to_fidx[s_name]] * self.n_sensors
            self._sens_freg_indices = tuple(idx_list)
            f_groups: dict[int, list[int]] = {}
            for si, r_idx in enumerate(self._sens_freg_indices):
                f_groups.setdefault(r_idx, []).append(si)
            self._sens_by_fregion = [
                (r_idx, np.asarray(s_idx, dtype=np.int64))
                for r_idx, s_idx in sorted(f_groups.items())
            ]

        # Physical forcing vectors (un-energy-scaled from StructuredWaveModel3D)
        self._s_mask_h: np.ndarray | None
        if self.has_solid:
            sqrt_ms = np.sqrt(
                model.wy_s[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
            )
            self._fs1_h = model.load_u1 * sqrt_ms if model.load_u1 is not None else None
            self._fs2_h = model.load_u2 * sqrt_ms if model.load_u2 is not None else None
            self._fs3_h = model.load_u3 * sqrt_ms if model.load_u3 is not None else None
            self._s_mask_h = np.stack(
                [
                    (
                        model.free_uy[c][:, None, None]
                        & model.free_uz[c][None, :, None]
                        & model.free_ux[c][None, None, :]
                    ).astype(np.float64)
                    for c in range(3)
                ],
                axis=0,
            )  # (3, Ny_s, Nz, Nx)
        else:
            self._fs1_h = self._fs2_h = self._fs3_h = self._s_mask_h = None

        self._f_mask_h: np.ndarray | None
        if self.has_fluid:
            sqrt_mp = np.sqrt(
                model.wy_p[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
            )
            self._fp0_h = model.load_p0 * sqrt_mp if model.load_p0 is not None else None
            self._fpd_h = model.load_dp * sqrt_mp if model.load_dp is not None else None
            self._f_mask_h = model.free_p_mask.astype(np.float64)
        else:
            self._fp0_h = self._fpd_h = self._f_mask_h = None

        # Precompute sensor cell index tables (periodic-safe)
        self._sens_x_idx = (
            (model.sens_xbase[:, None] + np.arange(p1, dtype=np.int64)[None, :]) % self.Nx
            if self.n_sensors > 0
            else np.empty((0, p1), dtype=np.int64)
        )
        self._sens_z_idx = (
            (model.sens_zbase[:, None] + np.arange(p1, dtype=np.int64)[None, :]) % self.Nz
            if self.n_sensors > 0
            else np.empty((0, p1), dtype=np.int64)
        )
        self._sens_y_idx = (
            model.sens_ybase[:, None] + np.arange(p1, dtype=np.int64)[None, :]
            if self.n_sensors > 0
            else np.empty((0, p1), dtype=np.int64)
        )
        # Partition sensors into disjoint node-support groups for deterministic CUDA scatter
        self._sens_scatter_groups: list[np.ndarray] = []
        if self.n_sensors > 0:
            group_lists: list[list[int]] = []
            group_nodes: list[set[int]] = []
            for s in range(self.n_sensors):
                nodes_s = set(
                    (
                        (
                            self._sens_y_idx[s, :, None, None] * self.Nz
                            + self._sens_z_idx[s, None, :, None]
                        )
                        * self.Nx
                        + self._sens_x_idx[s, None, None, :]
                    )
                    .ravel()
                    .tolist()
                )
                placed = False
                for gl, gn in zip(group_lists, group_nodes, strict=True):
                    if gn.isdisjoint(nodes_s):
                        gl.append(s)
                        gn.update(nodes_s)
                        placed = True
                        break
                if not placed:
                    group_lists.append([s])
                    group_nodes.append(nodes_s)
            self._sens_scatter_groups = [np.asarray(gl, dtype=np.int64) for gl in group_lists]

        # Proposition 1 worst-case stability bound across the optimization box (ZERO CSR!)
        self.box_bounds = self._trial_bounds(
            basis_weights=(max_stiffness_scale * self._basis_base).reshape(
                self.n_solid_regions, self._n_k_basis
            ),
            density_scale=np.full(self.n_solid_regions, min_density_scale, dtype=np.float64),
            damping_scale=np.full(self.n_solid_regions, max_damping_scale, dtype=np.float64),
            fluid_bulk_scale=np.full(self.n_fluid_regions, max_fluid_bulk_scale, dtype=np.float64),
            fluid_density_scale=np.full(
                self.n_fluid_regions, min_fluid_density_scale, dtype=np.float64
            ),
        )
        dt_limit_box = float(self.box_bounds["dt_limit"])
        if dt is not None and (
            isinstance(dt, (bool, np.bool_)) or not math.isfinite(float(dt)) or float(dt) <= 0.0
        ):
            raise ValueError(f"dt must be finite and positive, got {dt!r}")
        if cfl is not None and (
            isinstance(cfl, (bool, np.bool_)) or not math.isfinite(float(cfl)) or float(cfl) <= 0.0
        ):
            raise ValueError(f"cfl must be finite and positive, got {cfl!r}")
        for arg_name, arg_val in (("n_steps", n_steps), ("sample_every", sample_every)):
            if arg_val is not None and (
                isinstance(arg_val, (bool, np.bool_))
                or not isinstance(arg_val, (int, np.integer))
                or int(arg_val) < 1
            ):
                raise ValueError(f"{arg_name} must be a positive integer, got {arg_val!r}")
        if dt is not None and n_steps is not None:
            self.dt = float(dt)
            self.n_steps = int(n_steps)
            self.sample_every = int(1 if sample_every is None else sample_every)
        else:
            if dt is not None:
                req_dt = float(dt)
            else:
                raw_cfl = self.cfg.get("CFL") if cfl is None else cfl
                if (
                    raw_cfl is None
                    or isinstance(raw_cfl, (bool, np.bool_))
                    or not math.isfinite(float(raw_cfl))
                    or float(raw_cfl) <= 0.0
                ):
                    raise ValueError(f"cfl must be finite and positive, got {raw_cfl!r}")
                req_dt = float(raw_cfl) * dt_limit_box
            if req_dt > dt_limit_box * (1.0 + 1e-12):
                raise StabilityBoundError(
                    f"Requested dt={req_dt:g} exceeds box Proposition 1 stability limit {dt_limit_box:g}"
                )
            dt_g, n_g, stride_g = sampled_time_grid(self.cfg, model.layout, req_dt)
            self.dt = float(dt_g)
            self.n_steps = int(n_steps if n_steps is not None else n_g)
            self.sample_every = int(sample_every if sample_every is not None else stride_g)
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError(f"Configured dt must be finite and positive, got {self.dt!r}")
        if self.dt > dt_limit_box * (1.0 + 1e-12):
            raise StabilityBoundError(
                f"Configured dt={self.dt:g} exceeds box Proposition 1 stability limit {dt_limit_box:g}"
            )
        if self.n_steps < 1 or self.sample_every < 1:
            raise ValueError("n_steps and sample_every must be positive integers")

        self.n_samples = self.n_steps // self.sample_every + 1
        self.times = np.arange(self.n_samples, dtype=np.float64) * (self.sample_every * self.dt)
        self.checkpoint_every = int(
            max(1, round(math.sqrt(self.n_steps / 6.0)))
            if checkpoint_every is None
            else checkpoint_every
        )
        self._out_shape = (
            (self.n_samples, self.n_sensors)
            if self.observable == "pressure"
            else (self.n_samples, self.n_sensors, 3)
        )

        src_tbl, pres_g, pres_I = _precompute_source_table(
            self.cfg, self.dt, self.n_steps, bool(model.field_layout), n_stages=4
        )
        self._default_src_table = src_tbl
        self._pres_g_steps = pres_g
        self._pres_I_steps = pres_I

        # Sponge presence flags
        self._has_s_beta = bool(
            self.has_solid
            and model.beta_sp != 0.0
            and (
                np.any(model.col_has_gx) or np.any(model.col_has_gz) or np.any(model.s_cell_has_gy)
            )
        )
        self._has_f_beta = bool(
            self.has_fluid
            and model.beta_sp != 0.0
            and (
                np.any(model.col_has_gx) or np.any(model.col_has_gz) or np.any(model.f_cell_has_gy)
            )
        )

        self._init_device_state()

    def _init_device_state(self) -> None:
        m = self.model
        bk = self.backend
        xp = bk.xp
        dt = bk.dtype

        with bk.context():
            self._wx_d = bk.from_host(m.wx)
            self._wz_d = bk.from_host(m.wz)
            self._wzx_d = self._wz_d[:, None] * self._wx_d[None, :]  # (Nz, Nx)
            self._gx_d = bk.from_host(m.gx_node)
            self._gz_d = bk.from_host(m.gz_node)

            if self.has_solid:
                self._s_gy_d = bk.from_host(m.s_gy_node)
                self._s_g_tot_d = (
                    self._s_gy_d[:, None, None]
                    + self._gz_d[None, :, None]
                    + self._gx_d[None, None, :]
                )
                assert self._s_mask_h is not None
                self._s_mask_d = bk.from_host(self._s_mask_h)
                self._fs1_d = bk.from_host(self._fs1_h) if self._fs1_h is not None else None
                self._fs2_d = bk.from_host(self._fs2_h) if self._fs2_h is not None else None
                self._fs3_d = bk.from_host(self._fs3_h) if self._fs3_h is not None else None
                self._wy_s_reg_d = [
                    bk.from_host(self._wy_s_reg[r]) for r in range(self.n_solid_regions)
                ]
            else:
                self._s_gy_d = self._s_g_tot_d = self._s_mask_d = None
                self._fs1_d = self._fs2_d = self._fs3_d = None
                self._wy_s_reg_d = []

            if self.has_fluid:
                self._f_gy_d = bk.from_host(m.f_gy_node)
                self._f_g_tot_d = (
                    self._f_gy_d[:, None, None]
                    + self._gz_d[None, :, None]
                    + self._gx_d[None, None, :]
                )
                assert self._f_mask_h is not None
                self._f_mask_d = bk.from_host(self._f_mask_h)
                self._fp0_d = bk.from_host(self._fp0_h) if self._fp0_h is not None else None
                self._fpd_d = bk.from_host(self._fpd_h) if self._fpd_h is not None else None
                self._wy_p_reg_d = [
                    bk.from_host(self._wy_p_reg[r]) for r in range(self.n_fluid_regions)
                ]
                self._rad_y_reg_d = [
                    bk.from_host(self._rad_y_reg[r]) for r in range(self.n_fluid_regions)
                ]
                self._rad_xl_reg_d = [
                    bk.from_host(self._rad_x_left_reg[r]) for r in range(self.n_fluid_regions)
                ]
                self._rad_xr_reg_d = [
                    bk.from_host(self._rad_x_right_reg[r]) for r in range(self.n_fluid_regions)
                ]
                self._rad_zb_reg_d = [
                    bk.from_host(self._rad_z_back_reg[r]) for r in range(self.n_fluid_regions)
                ]
                self._rad_zf_reg_d = [
                    bk.from_host(self._rad_z_front_reg[r]) for r in range(self.n_fluid_regions)
                ]
            else:
                self._f_gy_d = self._f_g_tot_d = self._f_mask_d = None
                self._fp0_d = self._fpd_d = None
                self._wy_p_reg_d = []
                self._rad_y_reg_d = self._rad_xl_reg_d = self._rad_xr_reg_d = []
                self._rad_zb_reg_d = self._rad_zf_reg_d = []

            # Sensor weights on device (compact (n_sensors, P1, P1, P1))
            if self.n_sensors > 0:
                wy, wz, wx = m.sens_wy, m.sens_wz, m.sens_wx
                w3 = np.einsum("sa,sb,sc->sabc", wy, wz, wx)
                self._sens_w3_d = bk.from_host(w3)
                self._sens_yi_d = xp.asarray(self._sens_y_idx, dtype=xp.int64)
                self._sens_zi_d = xp.asarray(self._sens_z_idx, dtype=xp.int64)
                self._sens_xi_d = xp.asarray(self._sens_x_idx, dtype=xp.int64)
                self._sens_by_fregion_d = [
                    (r, xp.asarray(s_idx, dtype=xp.int64)) for r, s_idx in self._sens_by_fregion
                ]
                self._sens_group_idx_d = [
                    (
                        xp.asarray(self._sens_y_idx[g], dtype=xp.int64)[:, :, None, None],
                        xp.asarray(self._sens_z_idx[g], dtype=xp.int64)[:, None, :, None],
                        xp.asarray(self._sens_x_idx[g], dtype=xp.int64)[:, None, None, :],
                        xp.asarray(g, dtype=xp.int64),
                    )
                    for g in self._sens_scatter_groups
                ]
                if self.observable == "particle_velocity":
                    assert (
                        m.sens_dwx is not None and m.sens_dwy is not None and m.sens_dwz is not None
                    )
                    self._sens_dw3x_d = bk.from_host(
                        np.einsum("sa,sb,sc->sabc", wy, wz, m.sens_dwx)
                    )
                    self._sens_dw3y_d = bk.from_host(
                        np.einsum("sa,sb,sc->sabc", m.sens_dwy, wz, wx)
                    )
                    self._sens_dw3z_d = bk.from_host(
                        np.einsum("sa,sb,sc->sabc", wy, m.sens_dwz, wx)
                    )
                else:
                    self._sens_dw3x_d = self._sens_dw3y_d = self._sens_dw3z_d = None
                self._sens_pv_d = (
                    bk.from_host(m.sens_pres_val) if m.sens_pres_val is not None else None
                )
                if (
                    m.sens_pres_grad_x is not None
                    and m.sens_pres_grad_y is not None
                    and m.sens_pres_grad_z is not None
                ):
                    self._sens_pg_d = bk.from_host(
                        np.stack(
                            [m.sens_pres_grad_x, m.sens_pres_grad_y, m.sens_pres_grad_z], axis=1
                        )
                    )
                else:
                    self._sens_pg_d = None
            else:
                self._sens_w3_d = self._sens_dw3x_d = self._sens_dw3y_d = self._sens_dw3z_d = None
                self._sens_pv_d = self._sens_pg_d = None
                self._sens_by_fregion_d = []
                self._sens_group_idx_d = []

            if self.is_cuda:
                import cupy as cp

                self._kc, self._op_blk = sem_gll_3d_block_size(m.degree)
                # Compile 8-color forward/adjoint spatial op with use_const_reg=False (re-entrant!)
                self._op_mod = compile_sem_gll_3d_module(
                    m.degree,
                    dt.name,
                    self.device_id,
                    periodic_x=m.periodic_x,
                    periodic_z=m.periodic_z,
                    has_s_dir=m.has_s_dir,
                    use_const_reg=False,
                )
                self._k_s_op = self._op_mod.get_function("sem_gll_3d_solid_op")
                self._k_f_op = self._op_mod.get_function("sem_gll_3d_fluid_op")
                self._op_mod_hetero: Any = None
                self._k_s_op_hetero: Any = None
                self._adj_mod = _compile_mf_adj_3d_module(
                    m.degree,
                    dt.name,
                    self.device_id,
                    periodic_x=m.periodic_x,
                    periodic_z=m.periodic_z,
                    has_s_dir=m.has_s_dir,
                )
                self._k_s_grad = self._adj_mod.get_function("sem_gll_3d_solid_grad_op")
                self._k_f_grad = self._adj_mod.get_function("sem_gll_3d_fluid_grad_op")

                # Unit inv_sqrt vectors so sem_gll_3d_*_op evaluates pure physical K/D!
                self._d_ones_x = cp.ones(self.Nx, dtype=dt)
                self._d_ones_z = cp.ones(self.Nz, dtype=dt)
                self._d_ones_ys = cp.ones(max(1, self.Ny_s), dtype=dt)
                self._d_ones_yf = cp.ones(max(1, self.Ny_f), dtype=dt)

                self._d_free_ux = cp.asarray(m.free_ux.ravel(), dtype=np.int8)
                self._d_free_uy = cp.asarray(m.free_uy.ravel(), dtype=np.int8)
                self._d_free_uz = cp.asarray(m.free_uz.ravel(), dtype=np.int8)
                self._d_free_p_i8 = cp.asarray(m.free_p_mask, dtype=np.int8)

                # Precompute 2-color y-cell lists for 8-color launches
                s_ey_even = np.arange(0, m.ny_s_cells, 2, dtype=np.int32)
                s_ey_odd = np.arange(1, m.ny_s_cells, 2, dtype=np.int32)
                f_ey_even = np.arange(0, m.ny_f_cells, 2, dtype=np.int32)
                f_ey_odd = np.arange(1, m.ny_f_cells, 2, dtype=np.int32)
                self._d_s_ey_colors = [cp.asarray(s_ey_even), cp.asarray(s_ey_odd)]
                self._d_f_ey_colors = [cp.asarray(f_ey_even), cp.asarray(f_ey_odd)]
                self._d_s_nb = cp.asarray(m.s_cell_node_base, dtype=np.int32)
                self._d_s_hy = cp.asarray(m.s_cell_hy, dtype=dt)
                self._d_s_reg = cp.asarray(self._s_cell_reg, dtype=np.int32)
                self._d_s_reg_D_base = cp.asarray(self._s_reg_D_base, dtype=dt)
                self._d_s_reg_Dv_base = cp.asarray(self._s_reg_Dv_base, dtype=dt)
                self._d_f_nb = cp.asarray(m.f_cell_node_base, dtype=np.int32)
                self._d_f_hy = cp.asarray(m.f_cell_hy, dtype=dt)
                self._d_f_reg = cp.asarray(self._f_cell_reg, dtype=np.int32)
                self._d_f_irho_base = cp.asarray(m.f_cell_inv_rho, dtype=dt)
                self._d_s_grad_scratch: dict[int, Any] = {}
                self._d_f_grad_scratch: Any = None
                cp.cuda.get_current_stream().synchronize()

    # ------------------------------------------------------------------
    # Trial Model / Parameter Expansion & Certified Stability Bounds
    # ------------------------------------------------------------------
    def _expand_solid_D_21(self, basis_weights: np.ndarray) -> np.ndarray:
        """Map ``(n_solid_regions, _n_k_basis)`` parameter matrix -> ``(n_solid_regions, 21)``."""
        if self.n_solid_regions == 0:
            return np.zeros((0, 21), dtype=np.float64)
        if self.parameterization == "scalar":
            scaled: np.ndarray = basis_weights[:, 0:1] * self._s_reg_D_base
            return scaled
        if self.parameterization == "isotropic":
            out = np.zeros((self.n_solid_regions, 21), dtype=np.float64)
            for r in range(self.n_solid_regions):
                C6 = lame_voigt_3d(float(basis_weights[r, 0]), float(basis_weights[r, 1]))
                out[r] = [C6[a, b] for a, b in _VOIGT21_PAIRS]
            return out
        return np.asarray(basis_weights, dtype=np.float64).copy()

    def _build_trial_model_view(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> StructuredWaveModel3D:
        """Construct a lightweight O(ny) shallow copy of ``model`` with trial material arrays."""
        m = copy.copy(self.model)
        D_reg = self._expand_solid_D_21(basis_weights)
        if self.has_solid:
            m.s_cell_D = np.ascontiguousarray(D_reg[self._s_cell_reg], dtype=np.float64)
            Dv_reg = damping_scale[:, None] * self._s_reg_Dv_base
            m.s_cell_Dv = np.ascontiguousarray(Dv_reg[self._s_cell_reg], dtype=np.float64)
            m.s_cell_has_visco = np.any(m.s_cell_Dv != 0.0, axis=1).astype(np.int8)
            m.s_cell_rho = np.ascontiguousarray(
                (density_scale * self._s_reg_rho_base)[self._s_cell_reg], dtype=np.float64
            )
            wy_s = np.sum(density_scale[:, None] * self._wy_s_reg, axis=0)
            m.wy_s = wy_s
            m.inv_sqrt_wy_s = 1.0 / np.sqrt(wy_s)
        if self.has_fluid:
            inv_K_reg = self._f_reg_inv_K_base / fluid_bulk_scale
            inv_rho_reg = self._f_reg_inv_rho_base / fluid_density_scale
            m.f_cell_inv_K = np.ascontiguousarray(inv_K_reg[self._f_cell_reg], dtype=np.float64)
            m.f_cell_inv_rho = np.ascontiguousarray(inv_rho_reg[self._f_cell_reg], dtype=np.float64)
            wy_p = np.sum((1.0 / fluid_bulk_scale)[:, None] * self._wy_p_reg, axis=0)
            m.wy_p = wy_p
            m.inv_sqrt_wy_p = 1.0 / np.sqrt(wy_p)
            rad_sc = 1.0 / np.sqrt(fluid_bulk_scale * fluid_density_scale)
            m.rad_y_diag = np.sum(rad_sc[:, None] * self._rad_y_reg, axis=0) / wy_p
            m.rad_left_diag = np.sum(rad_sc[:, None] * self._rad_x_left_reg, axis=0) / (
                wy_p * m.wx[0]
            )
            m.rad_right_diag = np.sum(rad_sc[:, None] * self._rad_x_right_reg, axis=0) / (
                wy_p * m.wx[-1]
            )
            m.rad_back_diag = np.sum(rad_sc[:, None] * self._rad_z_back_reg, axis=0) / (
                wy_p * m.wz[0]
            )
            m.rad_front_diag = np.sum(rad_sc[:, None] * self._rad_z_front_reg, axis=0) / (
                wy_p * m.wz[-1]
            )
            m.has_f_rad = bool(
                np.any(m.rad_y_diag != 0.0)
                or np.any(m.rad_left_diag != 0.0)
                or np.any(m.rad_right_diag != 0.0)
                or np.any(m.rad_back_diag != 0.0)
                or np.any(m.rad_front_diag != 0.0)
            )
        if m.n_ifaces > 0:
            new_ifaces = []
            for slot, s_row, f_row, sign, _ in m.interfaces:
                c_hat = sign * float(m.inv_sqrt_wy_s[s_row] * m.inv_sqrt_wy_p[f_row])
                new_ifaces.append((slot, s_row, f_row, sign, c_hat))
            m.interfaces = new_ifaces
        # Update RegionSlice dicts so matrix_free_certified_bounds_3d evaluates exact trial materials!
        new_regions = []
        s_idx = f_idx = 0
        for rs in self.model.regions:
            reg_d = dict(rs.region)
            if rs.is_fluid:
                reg_d["K"] = float(fluid_bulk_scale[f_idx]) / float(self._f_reg_inv_K_base[f_idx])
                reg_d["rho"] = float(fluid_density_scale[f_idx]) / float(
                    self._f_reg_inv_rho_base[f_idx]
                )
                reg_d["c_fluid"] = math.sqrt(reg_d["K"] / reg_d["rho"])
                f_idx += 1
            else:
                reg_d["rho"] = float(density_scale[s_idx]) * float(self._s_reg_rho_base[s_idx])
                reg_d["C_mat"] = voigt21_to_matrix(D_reg[s_idx])
                if self._s_reg_has_visco[s_idx] and float(damping_scale[s_idx]) != 0.0:
                    reg_d["Cv_mat"] = voigt21_to_matrix(
                        float(damping_scale[s_idx]) * self._s_reg_Dv_base[s_idx]
                    )
                else:
                    reg_d["Cv_mat"] = None
                s_idx += 1
            new_regions.append(replace(rs, region=reg_d))
        m.regions = new_regions
        return m

    def _trial_bounds(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> dict[str, float]:
        trial_m = self._build_trial_model_view(
            basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        if self.step_bound == "certified":
            return matrix_free_certified_bounds_3d(trial_m)
        return matrix_free_gershgorin_bounds_3d(trial_m)

    def _validate_trial_stability(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> str | None:
        for label, arr, strict_pos in (
            ("density_scale", density_scale, True),
            ("damping_scale", damping_scale, False),
            ("fluid_bulk_scale", fluid_bulk_scale, True),
            ("fluid_density_scale", fluid_density_scale, True),
        ):
            if arr.size > 0:
                if not np.all(np.isfinite(arr)):
                    return f"Non-finite {label}"
                if strict_pos and np.any(arr <= 0.0):
                    return f"{label} must be strictly positive"
                if not strict_pos and np.any(arr < 0.0):
                    return f"{label} must be non-negative"
        for r in range(self.n_solid_regions):
            if not np.all(np.isfinite(basis_weights[r])):
                return f"Non-finite elasticity parameters in solid region {r}"
            if self.parameterization == "scalar":
                if float(basis_weights[r, 0]) <= 0.0:
                    return f"Non-positive stiffness_scale in solid region {r}"
            elif self.parameterization == "isotropic":
                lam_r, mu_r = float(basis_weights[r, 0]), float(basis_weights[r, 1])
                if mu_r <= 0.0 or (3.0 * lam_r + 2.0 * mu_r) <= 0.0:
                    return f"Non-positive-definite isotropic Lame parameters in solid region {r}"
            else:
                mat = voigt21_to_matrix(basis_weights[r])
                if float(np.linalg.eigvalsh(mat)[0]) <= 0.0:
                    return f"Non-positive-definite elasticity tensor in solid region {r}"

        trial_m = self._build_trial_model_view(
            basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        b_cert = matrix_free_certified_bounds_3d(trial_m)
        if self.dt <= float(b_cert["dt_limit"]) * (1.0 + 1e-12):
            return None
        return (
            f"Trial parameters violate Proposition 1 stability: "
            f"fixed dt={self.dt:.4e} > active dt_limit={float(b_cert['dt_limit']):.4e}"
        )

    # ------------------------------------------------------------------
    # Active Trial Context (Device Arrays & Lightweight CPU View)
    # ------------------------------------------------------------------
    def _prepare_trial_ctx(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> dict[str, Any]:
        bk = self.backend
        dt = bk.dtype
        trial_m = self._build_trial_model_view(
            basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        ctx: dict[str, Any] = {"model": trial_m}
        if self.has_solid:
            ms_3d = (
                trial_m.wy_s[:, None, None]
                * self.model.wz[None, :, None]
                * self.model.wx[None, None, :]
            )
            ctx["inv_ms"] = bk.from_host(1.0 / ms_3d)
            ctx["ms_alpha"] = (
                bk.from_host(self.model.alpha_sp * ms_3d) * self._s_g_tot_d
                if self.model.alpha_sp != 0.0
                else None
            )
            ctx["s_has_d_nondiag"] = bool(np.any(trial_m.s_cell_has_visco != 0) or self._has_s_beta)
            if self.is_cuda:
                import cupy as cp

                ctx["d_s_D"] = cp.asarray(trial_m.s_cell_D, dtype=dt)
                ctx["d_s_Dv"] = cp.asarray(trial_m.s_cell_Dv, dtype=dt)
                ctx["d_s_visco"] = cp.asarray(trial_m.s_cell_has_visco, dtype=np.int8)
        if self.has_fluid:
            mp_3d = (
                trial_m.wy_p[:, None, None]
                * self.model.wz[None, :, None]
                * self.model.wx[None, None, :]
            )
            ctx["inv_mp"] = bk.from_host(1.0 / mp_3d)
            # Combined diagonal fluid damping D_diag = alpha*g*M_p + D_rad (physical!)
            d_diag = np.zeros((self.Ny_f, self.Nz, self.Nx), dtype=np.float64)
            if self.model.alpha_sp != 0.0:
                g_tot = (
                    self.model.f_gy_node[:, None, None]
                    + self.model.gz_node[None, :, None]
                    + self.model.gx_node[None, None, :]
                )
                d_diag += self.model.alpha_sp * g_tot * mp_3d
            rad_sc = 1.0 / np.sqrt(fluid_bulk_scale * fluid_density_scale)
            ry = np.sum(rad_sc[:, None] * self._rad_y_reg, axis=0)
            if np.any(ry != 0.0):
                d_diag += ry[:, None, None] * (
                    self.model.wz[None, :, None] * self.model.wx[None, None, :]
                )
            rxl = np.sum(rad_sc[:, None] * self._rad_x_left_reg, axis=0)
            if np.any(rxl != 0.0):
                d_diag[:, :, 0] += rxl[:, None] * self.model.wz[None, :]
            rxr = np.sum(rad_sc[:, None] * self._rad_x_right_reg, axis=0)
            if np.any(rxr != 0.0):
                d_diag[:, :, -1] += rxr[:, None] * self.model.wz[None, :]
            rzb = np.sum(rad_sc[:, None] * self._rad_z_back_reg, axis=0)
            if np.any(rzb != 0.0):
                d_diag[:, 0, :] += rzb[:, None] * self.model.wx[None, :]
            rzf = np.sum(rad_sc[:, None] * self._rad_z_front_reg, axis=0)
            if np.any(rzf != 0.0):
                d_diag[:, -1, :] += rzf[:, None] * self.model.wx[None, :]
            ctx["f_d_diag"] = bk.from_host(d_diag) if np.any(d_diag != 0.0) else None
            if self.is_cuda:
                import cupy as cp

                ctx["d_f_irho"] = cp.asarray(trial_m.f_cell_inv_rho, dtype=dt)
        return ctx

    # Delegated spatial operators, gradient accumulators, and sensor ops
    _apply_solid_op = _op_apply_solid_op
    _apply_fluid_op = _op_apply_fluid_op
    _accum_solid_strain_grad = _op_accum_solid_strain_grad
    _accum_fluid_grad_op = _op_accum_fluid_grad_op
    _sample_field_patch = _op_sample_field_patch
    _sensor_inv_rho_dev = _op_sensor_inv_rho_dev
    _sample_row_dev = _op_sample_row_dev
    _inject_sensor = _op_inject_sensor

    # Delegated RK4 forward/adjoint stepping and checkpointing
    _zeros_state = _st_zeros_state
    _copy_state = _st_copy_state
    _rhs_forward = _st_rhs_forward
    _rk4_step_forward = _st_rk4_step_forward
    _rhs_adjoint = _st_rhs_adjoint
    _run_forward_core = _st_run_forward_core
    _run_backward_core = _st_run_backward_core

    # Delegated per-cell heterogeneous isotropic voxel-field methods
    _get_cuda_hetero_solid_op = _cf_get_cuda_hetero_solid_op
    _assemble_cell_mass_3d = _cf_assemble_cell_mass_3d
    _reduce_cell_mass_grad_3d = _cf_reduce_cell_mass_grad_3d
    _apply_solid_cell_hetero_cpu = _cf_apply_solid_cell_hetero_cpu
    _check_cell_field_stability = _cf_check_cell_field_stability
    _prepare_cell_field_ctx = _cf_prepare_cell_field_ctx

    def make_acoustic_point_load(
        self,
        x0: float,
        y0: float,
        z0: float,
        width: float,
        amplitude: float = 1.0,
    ) -> np.ndarray:
        """Build physical fluid volume-source vector ``load_p0(Ny_f, Nz, Nx)`` for multi-shot FWI."""
        return _cf_make_acoustic_point_load(self, x0, y0, z0, width, amplitude=amplitude)

    def forward_cell_field(
        self,
        cell_lame: Any,
        cell_rho: Any | None = None,
        *,
        source_waveform: Any | None = None,
        load_p0: np.ndarray | None = None,
        load_u: tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None] | None = None,
        check_stability: bool = True,
    ) -> Any:
        """Differentiable 3D forward pass over per-cell isotropic ``(lambda, mu)`` and ``rho`` fields."""
        return _cf_forward_cell_field(
            self,
            cell_lame,
            cell_rho,
            source_waveform=source_waveform,
            load_p0=load_p0,
            load_u=load_u,
            check_stability=check_stability,
        )
