"""Checkpointed zero-copy PyTorch discrete adjoint solver for WaveSimFEM.

# shortcut: single-rate RK4 adjoint only; upgrade to LTS-adjoint only if graded-crack FWI becomes step-bound
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import scipy.sparse as sp

from wavesimfem._autograd.helpers import (
    StabilityBoundError as StabilityBoundError,
)
from wavesimfem._autograd.helpers import (
    _DeviceUnionCSR as _DeviceUnionCSR,
)
from wavesimfem._autograd.helpers import (
    _import_torch as _import_torch,
)
from wavesimfem._autograd.helpers import (
    _UnionCSRBuilder as _UnionCSRBuilder,
)
from wavesimfem._autograd.helpers import (
    _voigt6_to_3x3 as _voigt6_to_3x3,
)
from wavesimfem._autograd.helpers import (
    _wrap_torch_cuda_stream as _wrap_torch_cuda_stream,
)
from wavesimfem._autograd.runtime import forward_differentiable, run_backward_core
from wavesimfem.config import normalize_subcycling
from wavesimfem.constitutive_3d import lame_voigt_3d, voigt21_to_matrix
from wavesimfem.device import CPU_DEVICE, DeviceInfo, select_device
from wavesimfem.errors import NonFiniteStateError
from wavesimfem.gpu.graphs import check_arrays_finite_gpu
from wavesimfem.materials import sampled_time_grid
from wavesimfem.matrix_free.model import _precompute_source_table
from wavesimfem.solvers_gpu import _CupyBackend, make_backend
from wavesimfem.sparse_ops import (
    RegionOperatorBasis,
    SparseWaveOperators,
    assemble_region_basis,
    coupled_bounds_from_sparse,
    coupled_lanczos_bounds_from_sparse,
)

__all__ = ["DifferentiableWaveSolver", "StabilityBoundError"]


class DifferentiableWaveSolver:
    """Checkpointed zero-copy ``torch.autograd`` discrete-adjoint explicit solver.

    Works in physical coordinates so sensor matrices and spatial load vectors
    have zero material-parameter dependence (``z = [u; v; p; w]`` for elastic /
    viscoelastic / coupled acoustic models via explicit RK4, or ``[u; w; v; q]``
    for poroelastic models via damped leapfrog). Uses
    :math:`O(\\sqrt{N_{\\mathrm{steps}}})` checkpointing on CPU or CUDA (with
    zero-copy DLPack tensors on CUDA sharing PyTorch's active CUDA stream).

    Notes
    -----
    The CSR backend executes single-rate explicit RK4 stages through direct
    CuPy/cuSPARSE kernel calls without CUDA Graph capture, whereas the
    structured matrix-free backend runs fused CUDA kernels. Very long step
    counts on small CSR meshes are therefore bounded by Python launch overhead.
    """

    def __init__(
        self,
        model: Any,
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
        backend: str = "auto",
    ) -> None:
        if out_of_box_mode not in ("raise", "nan", "inf"):
            raise ValueError(
                f"out_of_box_mode must be 'raise', 'nan', or 'inf', got {out_of_box_mode!r}"
            )
        if checkpoint_every is not None and (
            isinstance(checkpoint_every, (bool, np.bool_))
            or not isinstance(checkpoint_every, (int, np.integer))
            or int(checkpoint_every) < 1
        ):
            raise ValueError(
                f"checkpoint_every must be a positive integer, got {checkpoint_every!r}"
            )
        if step_bound not in ("gershgorin", "certified"):
            raise ValueError(f"step_bound must be 'gershgorin' or 'certified', got {step_bound!r}")
        backend_req = str(backend).strip().lower().replace("-", "_")
        if backend_req not in ("auto", "csr", "matrix_free"):
            raise ValueError(f"backend must be 'auto', 'csr', or 'matrix_free', got {backend!r}")
        for name, val in (
            ("max_stiffness_scale", max_stiffness_scale),
            ("min_density_scale", min_density_scale),
            ("max_damping_scale", max_damping_scale),
            ("max_fluid_bulk_scale", max_fluid_bulk_scale),
            ("min_fluid_density_scale", min_fluid_density_scale),
        ):
            if isinstance(val, (bool, np.bool_)) or not np.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {val!r}")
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

        self.model = model
        self.cfg = model.cfg
        self.dim = int(getattr(model, "dim", self.cfg.get("dimension", 2)))
        # shortcut: DifferentiableWaveSolver implements single-rate explicit RK4 adjoint only
        solver_type = str(self.cfg.get("solver_type", "explicit")).lower().strip()
        if solver_type != "explicit":
            raise ValueError(
                f"DifferentiableWaveSolver requires solver.type='explicit', got {solver_type!r}"
            )
        mpi_grid = self.cfg.get("mpi_grid")
        if mpi_grid not in (None, "auto", [1, 1], (1, 1), "1x1"):
            raise ValueError(
                f"DifferentiableWaveSolver is single-process only; MPI domain decomposition "
                f"(mpi_grid={mpi_grid!r}) is not supported."
            )

        if getattr(model, "is_poroelastic", False):
            from wavesimfem._poro.autograd import PoroDifferentiableDelegate

            poro_d = PoroDifferentiableDelegate(
                model,
                device=device,
                precision=precision,
                max_stiffness_scale=max_stiffness_scale,
                min_density_scale=min_density_scale,
                max_damping_scale=max_damping_scale,
                max_fluid_bulk_scale=max_fluid_bulk_scale,
                min_fluid_density_scale=min_fluid_density_scale,
                cfl=cfl,
                dt=dt,
                n_steps=n_steps,
                sample_every=sample_every,
                checkpoint_every=checkpoint_every,
                out_of_box_mode=out_of_box_mode,
                parameterization=parameterization,
            )
            self._poro: Any = poro_d
            self._mf: Any = None
            self.engine = poro_d.engine
            self.parameterization = poro_d.parameterization
            self.precision = poro_d.precision
            self.out_of_box_mode = poro_d.out_of_box_mode
            self.step_bound = step_bound
            self.device_info = poro_d.device_info
            self.is_cuda = poro_d.is_cuda
            self.device_id = poro_d.device_id
            self.n_solid_regions = poro_d.n_solid_regions
            self.n_fluid_regions = poro_d.n_fluid_regions
            self.observable = poro_d.observable
            self.n_sensors = poro_d.n_sensors
            self.need_p_int = poro_d.need_p_int
            self.box_bounds = poro_d.box_bounds
            self.dt = poro_d.dt
            self.n_steps = poro_d.n_steps
            self.sample_every = poro_d.sample_every
            self.n_samples = poro_d.n_samples
            self.times = poro_d.times
            self.checkpoint_every = poro_d.checkpoint_every
            self._default_src_table = poro_d._default_src_table
            self._out_shape = poro_d._out_shape
            self._has_pres_field = poro_d._has_pres_field
            return
        self._poro = None

        integrator = str(self.cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
        if integrator != "rk4":
            raise ValueError(
                f"DifferentiableWaveSolver supports explicit integrator='rk4' only, "
                f"got {integrator!r}"
            )
        subcycling = normalize_subcycling(self.cfg.get("subcycling", "off"))
        if subcycling != "off":
            raise ValueError(
                f"DifferentiableWaveSolver requires single-rate RK4 (solver.subcycling='off'), "
                f"got subcycling={subcycling!r}"
            )
        if type(model).__name__ == "UnstructuredHexModel3D" or hasattr(model, "s_color_cells"):
            raise ValueError(
                "DifferentiableWaveSolver does not support matrix-free UnstructuredHexModel3D; "
                "rebuild the 3D hex model with engine='csr' (supported for degree <= 2)."
            )

        from wavesimfem.matrix_free.model_3d import StructuredWaveModel3D

        is_struct_3d = isinstance(model, StructuredWaveModel3D)
        if backend_req == "matrix_free":
            if not is_struct_3d:
                raise ValueError(
                    "backend='matrix_free' requires a 3D StructuredWaveModel3D (Q1-Q5); "
                    "use backend='csr' or 'auto' for 2D or unstructured meshes."
                )
            use_mf = True
        elif backend_req == "auto":
            use_mf = is_struct_3d and int(model.degree) >= 3
        else:
            if is_struct_3d and int(model.degree) >= 3:
                raise ValueError(
                    f"backend='csr' is unsupported for 3D structured degree={model.degree} (Q3-Q5); "
                    "use backend='matrix_free' or 'auto'."
                )
            use_mf = False

        if use_mf:
            from wavesimfem.matrix_free.adjoint_3d import MatrixFreeAdjoint3D

            mf = MatrixFreeAdjoint3D(
                model,
                device=device,
                precision=precision,
                max_stiffness_scale=max_stiffness_scale,
                min_density_scale=min_density_scale,
                max_damping_scale=max_damping_scale,
                max_fluid_bulk_scale=max_fluid_bulk_scale,
                min_fluid_density_scale=min_fluid_density_scale,
                cfl=cfl,
                dt=dt,
                n_steps=n_steps,
                sample_every=sample_every,
                checkpoint_every=checkpoint_every,
                out_of_box_mode=out_of_box_mode,
                step_bound=step_bound,
                parameterization=parameterization,
            )
            self.engine = "matrix_free"
            self._mf = mf
            self.parameterization = mf.parameterization
            self._n_voigt = mf._n_voigt
            self._n_k_basis = mf._n_k_basis
            self.precision = mf.precision
            self.out_of_box_mode = mf.out_of_box_mode
            self.step_bound = mf.step_bound
            self.device_info = mf.device_info
            self.backend = mf.backend
            self.is_cuda = mf.is_cuda
            self.device_id = mf.device_id
            self.n_solid_regions = mf.n_solid_regions
            self.n_fluid_regions = mf.n_fluid_regions
            self.observable = mf.observable
            self.n_sensors = mf.n_sensors
            self.need_p_int = mf.need_p_int
            self._basis_base = mf._basis_base
            self.box_bounds = mf.box_bounds
            self.dt = mf.dt
            self.n_steps = mf.n_steps
            self.sample_every = mf.sample_every
            self.n_samples = mf.n_samples
            self.times = mf.times
            self.checkpoint_every = mf.checkpoint_every
            self._default_src_table = mf._default_src_table
            self._out_shape = mf._out_shape
            self._has_pres_field = mf.has_pres_field
            return

        self.engine = "csr"
        self._mf = None
        req_param = str(parameterization).strip().lower()
        if self.dim == 2:
            if req_param not in ("auto", "voigt"):
                raise ValueError(
                    f"2D DifferentiableWaveSolver supports parameterization='auto' or 'voigt', "
                    f"got {parameterization!r}"
                )
            self.parameterization = "voigt"
        else:
            if req_param == "auto":
                self.parameterization = "scalar"
            elif req_param in ("scalar", "isotropic", "voigt"):
                self.parameterization = req_param
            else:
                raise ValueError(
                    f"3D DifferentiableWaveSolver parameterization must be 'auto', 'scalar', "
                    f"'isotropic', or 'voigt', got {parameterization!r}"
                )
        self._n_voigt = 21 if self.dim == 3 else 6
        self._n_k_basis = (
            1
            if self.parameterization == "scalar"
            else (2 if self.parameterization == "isotropic" else self._n_voigt)
        )
        self.precision = str(precision).lower().strip()
        self.out_of_box_mode = out_of_box_mode
        self.step_bound = step_bound

        if isinstance(device, DeviceInfo):
            self.device_info = device
        else:
            req = self.cfg.get("device", "cpu") if device is None else str(device)
            self.device_info = CPU_DEVICE if req == "cpu" else select_device(req)
        self.backend = make_backend(self.device_info, self.precision)
        self.is_cuda = isinstance(self.backend, _CupyBackend)
        self.device_id = self.backend.device_id if isinstance(self.backend, _CupyBackend) else -1

        self.basis: RegionOperatorBasis = assemble_region_basis(
            model, parameterization=self.parameterization
        )
        self.ops: SparseWaveOperators = self.basis.ops
        self._has_pres_field = self.ops.pres_vec is not None
        self.ns = self.ops.n_solid_dofs
        self.np_ = self.ops.n_fluid_dofs
        self.n_total = 2 * self.ns + 2 * self.np_
        self.n_solid_regions = len(self.basis.solid_regions)
        self.n_fluid_regions = len(self.basis.fluid_regions)
        self.observable = str(model.observable)
        self.n_sensors = len(model.sensor_x)
        self.need_p_int = bool(self.np_ > 0 and self.observable == "particle_velocity")
        self._sens_f_indices: tuple[int, ...] | None = None
        self._sens_rows_by_fregion: list[tuple[int, np.ndarray]] = []
        if self.observable == "particle_velocity" and self.n_sensors > 0:
            sf_idx = self.basis.sensor_fluid_region_indices
            if sf_idx is None and self.basis.sensor_fluid_region_idx is not None:
                sf_idx = (int(self.basis.sensor_fluid_region_idx),) * self.n_sensors
            if (
                sf_idx is None
                or len(sf_idx) != self.n_sensors
                or any(r < 0 or r >= self.n_fluid_regions for r in sf_idx)
            ):
                raise ValueError(
                    "particle_velocity observable requires every sensor to map to a valid "
                    "fluid region"
                )
            self._sens_f_indices = tuple(int(r) for r in sf_idx)
            row_groups: dict[int, list[int]] = {}
            for si, r in enumerate(self._sens_f_indices):
                row_groups.setdefault(r, []).extend(range(self.dim * si, self.dim * si + self.dim))
            self._sens_rows_by_fregion = [
                (r, np.asarray(rows, dtype=np.int64)) for r, rows in sorted(row_groups.items())
            ]

        # Baseline stiffness basis weights per solid region
        if self.parameterization == "scalar":
            self._basis_base = np.ones((self.n_solid_regions, 1), dtype=np.float64)
            self._lame_base = np.zeros((self.n_solid_regions, 2), dtype=np.float64)
        elif self.parameterization == "isotropic":
            lame_rows = []
            for sr in self.basis.solid_regions:
                C_ref = voigt21_to_matrix(sr.D_base)
                lam0 = float(C_ref[0, 1])
                mu0 = float(C_ref[3, 3])
                C_iso = lame_voigt_3d(lam0, mu0)
                scale_c = max(float(np.max(np.abs(C_ref))), 1.0)
                if float(np.max(np.abs(C_ref - C_iso))) > 1e-8 * scale_c:
                    raise ValueError(
                        f"Solid region '{sr.name}' is anisotropic and cannot use "
                        "parameterization='isotropic'; use 'scalar' or 'voigt'."
                    )
                lame_rows.append((lam0, mu0))
            self._lame_base = (
                np.array(lame_rows, dtype=np.float64)
                if lame_rows
                else np.zeros((0, 2), dtype=np.float64)
            )
            self._basis_base = self._lame_base.copy()
        else:
            self._basis_base = (
                np.array([sr.D_base for sr in self.basis.solid_regions], dtype=np.float64)
                if self.n_solid_regions > 0
                else np.zeros((0, self._n_voigt), dtype=np.float64)
            )
            self._lame_base = np.zeros((self.n_solid_regions, 2), dtype=np.float64)

        # Build union-pattern CSR tables on host & device
        self._ks_matrices: list[sp.csr_matrix] = []
        self._ds_matrices: list[sp.csr_matrix] = []
        for sr in self.basis.solid_regions:
            if self.parameterization == "scalar":
                self._ks_matrices.append(sr.K)
                self._ds_matrices.append(sr.D_visc)
                self._ds_matrices.append(sr.D_msponge)
                self._ds_matrices.append(sr.D_ksponge)
            else:
                self._ks_matrices.extend(sr.K_voigt_unit)
                self._ds_matrices.append(sr.D_visc)
                self._ds_matrices.append(sr.D_msponge)
                if sr.D_ksponge_voigt_unit is not None:
                    self._ds_matrices.extend(sr.D_ksponge_voigt_unit)
                else:
                    self._ds_matrices.extend(
                        sp.csr_matrix((self.ns, self.ns), dtype=np.float64)
                        for _ in range(self._n_k_basis)
                    )

        self._kp_matrices = [fr.K for fr in self.basis.fluid_regions]
        self._dp_matrices: list[sp.csr_matrix] = []
        for fr in self.basis.fluid_regions:
            self._dp_matrices.extend((fr.D_msponge, fr.D_ksponge, fr.D_rad))

        self._ks_union_h = _UnionCSRBuilder((self.ns, self.ns), self._ks_matrices)
        self._ds_union_h = _UnionCSRBuilder((self.ns, self.ns), self._ds_matrices)
        self._kp_union_h = _UnionCSRBuilder((self.np_, self.np_), self._kp_matrices)
        self._dp_union_h = _UnionCSRBuilder((self.np_, self.np_), self._dp_matrices)

        # Compute worst-case Proposition 1 stability bound across the optimization box
        box_ops = self._build_host_ops(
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
        self.box_bounds = (
            coupled_lanczos_bounds_from_sparse(box_ops, backend=self.backend)
            if step_bound == "certified"
            else coupled_bounds_from_sparse(box_ops)
        )
        dt_limit_box = float(self.box_bounds["dt_limit"])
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
        if self.dt > dt_limit_box * (1.0 + 1e-12):
            raise StabilityBoundError(
                f"Configured dt={self.dt:g} exceeds box Proposition 1 stability limit {dt_limit_box:g}"
            )
        if self.n_steps < 1 or self.sample_every < 1:
            raise ValueError("n_steps and sample_every must be positive integers")

        self.n_samples = self.n_steps // self.sample_every + 1
        self.times = np.arange(self.n_samples, dtype=np.float64) * (self.sample_every * self.dt)
        # Optimal O(sqrt(N)) stride minimizing peak checkpoint + stage replay memory
        # ceil(N / K) + 6 * K => K* = sqrt(N / 6).
        self.checkpoint_every = int(
            max(1, round(math.sqrt(self.n_steps / 6.0)))
            if checkpoint_every is None
            else checkpoint_every
        )

        # Precompute baseline source table
        src_tbl, pres_g, pres_I = _precompute_source_table(
            self.cfg, self.dt, self.n_steps, bool(model.field_layout), n_stages=4
        )
        self._default_src_table = src_tbl
        self._pres_g_steps = pres_g
        self._pres_I_steps = pres_I

        # Build physical sensor operator S (and S^T)
        self._build_sensor_host()
        self._upload_device_operators()

    def _build_sensor_host(self) -> None:
        obs = self.observable
        ops = self.ops
        n_s = self.n_sensors
        dim = self.dim
        self._s_pres_h: np.ndarray | None = None
        if obs in ("displacement", "velocity"):
            S_base = ops.S_disp if obs == "displacement" else ops.S_vel
            assert S_base is not None
            self._S_h = S_base.tocsr()
            self._out_shape = (self.n_samples, n_s, dim)
        elif obs == "pressure":
            assert ops.S_pres is not None
            self._S_h = ops.S_pres.tocsr()
            self._s_pres_h = ops.sens_pres_val
            self._out_shape = (self.n_samples, n_s)
        else:
            assert ops.S_pvel_x is not None and ops.S_pvel_y is not None
            comps = [ops.S_pvel_x.tocoo(), ops.S_pvel_y.tocoo()]
            if dim == 3:
                assert ops.S_pvel_z is not None
                comps.append(ops.S_pvel_z.tocoo())
            self._S_h = sp.coo_matrix(
                (
                    np.concatenate([c.data for c in comps]),
                    (
                        np.concatenate([dim * c.row + idx for idx, c in enumerate(comps)]),
                        np.concatenate([c.col for c in comps]),
                    ),
                ),
                shape=(dim * n_s, self.np_),
            ).tocsr()
            if ops.sens_pres_grad_x is not None and ops.sens_pres_grad_y is not None:
                sp_g = np.zeros(dim * n_s, dtype=np.float64)
                sp_g[0::dim] = ops.sens_pres_grad_x
                sp_g[1::dim] = ops.sens_pres_grad_y
                if dim == 3 and ops.sens_pres_grad_z is not None:
                    sp_g[2::dim] = ops.sens_pres_grad_z
                self._s_pres_h = sp_g
            self._out_shape = (self.n_samples, n_s, dim)
        self._S_h.eliminate_zeros()
        self._ST_h = self._S_h.T.tocsr()

    def _upload_device_operators(self) -> None:
        bk = self.backend
        with bk.context():
            self._ks_union_d = _DeviceUnionCSR(self._ks_union_h, bk)
            self._ds_union_d = _DeviceUnionCSR(self._ds_union_h, bk)
            self._kp_union_d = _DeviceUnionCSR(self._kp_union_h, bk)
            self._dp_union_d = _DeviceUnionCSR(self._dp_union_h, bk)

            self._C_d = bk.csr(self.ops.C) if self.ops.C.nnz > 0 else None
            self._CT_d = bk.csr(self.ops.C.T.tocsr()) if self.ops.C.nnz > 0 else None
            self._S_d = bk.csr(self._S_h) if self._S_h.nnz > 0 else None
            self._ST_d = bk.csr(self._ST_h) if self._ST_h.nnz > 0 else None
            self._s_pres_d = bk.from_host(self._s_pres_h) if self._s_pres_h is not None else None
            self._sens_rows_by_fregion_d = [
                (r, bk.xp.asarray(rows, dtype=bk.xp.int64))
                for r, rows in self._sens_rows_by_fregion
            ]

            self._fs_d = bk.from_host(self.ops.F_s_vec) if self.ops.F_s_vec is not None else None
            self._fp0_d = bk.from_host(self.ops.F_p0_vec) if self.ops.F_p0_vec is not None else None
            self._fpd_d = (
                bk.from_host(self.ops.F_p_dp_vec) if self.ops.F_p_dp_vec is not None else None
            )

            # Compact per-region basis matrices on device for fast exact adjoint contractions
            self._solid_dev = []
            for sr in self.basis.solid_regions:
                self._solid_dev.append(
                    {
                        "M_L": bk.from_host(sr.M_L),
                        "K": bk.csr(sr.K) if sr.K.nnz > 0 else None,
                        "K_voigt": [bk.csr(m) if m.nnz > 0 else None for m in sr.K_voigt_unit],
                        "D_visc": bk.csr(sr.D_visc) if sr.D_visc.nnz > 0 else None,
                        "D_msponge": bk.csr(sr.D_msponge) if sr.D_msponge.nnz > 0 else None,
                        "D_ksponge": bk.csr(sr.D_ksponge) if sr.D_ksponge.nnz > 0 else None,
                        "D_ksponge_voigt": (
                            [bk.csr(m) if m.nnz > 0 else None for m in sr.D_ksponge_voigt_unit]
                            if sr.D_ksponge_voigt_unit is not None
                            else None
                        ),
                    }
                )
            self._fluid_dev = []
            for fr in self.basis.fluid_regions:
                self._fluid_dev.append(
                    {
                        "M_L": bk.from_host(fr.M_L),
                        "K": bk.csr(fr.K) if fr.K.nnz > 0 else None,
                        "D_msponge": bk.csr(fr.D_msponge) if fr.D_msponge.nnz > 0 else None,
                        "D_ksponge": bk.csr(fr.D_ksponge) if fr.D_ksponge.nnz > 0 else None,
                        "D_rad": bk.csr(fr.D_rad) if fr.D_rad.nnz > 0 else None,
                    }
                )
            if self.is_cuda:
                import cupy as cp

                cp.cuda.get_current_stream().synchronize()

    def _coeffs_from_params(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        ks_c: list[float] = []
        ds_c: list[float] = []
        for r in range(self.n_solid_regions):
            bw = [float(basis_weights[r, c]) for c in range(self._n_k_basis)]
            ks_c.extend(bw)
            ds_c.append(float(damping_scale[r]))
            ds_c.append(float(density_scale[r]))
            ds_c.extend(bw)
        kp_c = [1.0 / float(fluid_density_scale[r]) for r in range(self.n_fluid_regions)]
        dp_c: list[float] = []
        for r in range(self.n_fluid_regions):
            kf = float(fluid_bulk_scale[r])
            rf = float(fluid_density_scale[r])
            dp_c.extend((1.0 / kf, 1.0 / rf, 1.0 / math.sqrt(kf * rf)))
        return ks_c, ds_c, kp_c, dp_c

    def _build_host_ops(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> SparseWaveOperators:
        ks_c, ds_c, kp_c, dp_c = self._coeffs_from_params(
            basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        ms_l = (
            sum(float(density_scale[r]) * sr.M_L for r, sr in enumerate(self.basis.solid_regions))
            if self.ns > 0
            else np.empty(0, dtype=np.float64)
        )
        mp_l = (
            sum(
                (1.0 / float(fluid_bulk_scale[r])) * fr.M_L
                for r, fr in enumerate(self.basis.fluid_regions)
            )
            if self.np_ > 0
            else np.empty(0, dtype=np.float64)
        )
        K_s = self._ks_union_h.combine_host(ks_c)
        D_s = self._ds_union_h.combine_host(ds_c)
        K_p = self._kp_union_h.combine_host(kp_c)
        D_p = self._dp_union_h.combine_host(dp_c)
        o = self.ops
        return SparseWaveOperators(
            model=o.model,
            M_s=o.M_s,
            M_s_lump=np.asarray(ms_l, dtype=np.float64),
            K_s=K_s,
            D_s=D_s,
            M_p=o.M_p,
            M_p_lump=np.asarray(mp_l, dtype=np.float64),
            K_p=K_p,
            D_p=D_p,
            M_p_full=o.M_p_full,
            K_p_full=o.K_p_full,
            D_p_full=o.D_p_full,
            free_p_idx=o.free_p_idx,
            C=o.C,
            C_full=o.C_full,
            F_s_vec=o.F_s_vec,
            F_p0_vec=o.F_p0_vec,
            F_p_ddp_vec=o.F_p_ddp_vec,
            F_p_dp_vec=o.F_p_dp_vec,
            pres_vec=o.pres_vec,
            S_disp=o.S_disp,
            S_vel=o.S_vel,
            S_pres=o.S_pres,
            S_pvel_x=o.S_pvel_x,
            S_pvel_y=o.S_pvel_y,
            S_pvel_z=o.S_pvel_z,
            sens_pres_val=o.sens_pres_val,
            sens_pres_grad_x=o.sens_pres_grad_x,
            sens_pres_grad_y=o.sens_pres_grad_y,
            sens_pres_grad_z=o.sens_pres_grad_z,
            x_coords=o.x_coords,
            y_solid=o.y_solid,
            y_fluid=o.y_fluid,
            z_coords=o.z_coords,
            dim=o.dim,
            element_bounds=None,
        )

    def _validate_trial_stability(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> str | None:
        """Return error message if trial parameters violate positivity or Proposition 1 stability."""
        if self._mf is not None:
            msg: str | None = self._mf._validate_trial_stability(
                basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
            )
            return msg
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
                lam_r = float(basis_weights[r, 0])
                mu_r = float(basis_weights[r, 1])
                if mu_r <= 0.0 or (3.0 * lam_r + 2.0 * mu_r) <= 0.0:
                    return f"Non-positive-definite isotropic Lame parameters in solid region {r}"
            else:
                mat = (
                    voigt21_to_matrix(basis_weights[r])
                    if self.dim == 3
                    else _voigt6_to_3x3(basis_weights[r])
                )
                if float(np.linalg.eigvalsh(mat)[0]) <= 0.0:
                    return f"Non-positive-definite elasticity tensor in solid region {r}"

        trial_ops = self._build_host_ops(
            basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        gersh = coupled_bounds_from_sparse(trial_ops)
        if self.dt <= float(gersh["dt_limit"]) * (1.0 + 1e-12):
            return None
        cert = coupled_lanczos_bounds_from_sparse(trial_ops, backend=self.backend)
        if self.dt <= float(cert["dt_limit"]) * (1.0 + 1e-12):
            return None
        return (
            f"Trial parameters violate Proposition 1 stability: "
            f"fixed dt={self.dt:.4e} > active dt_limit={float(cert['dt_limit']):.4e}"
        )

    def _activate_device_ops(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        bk = self.backend
        xp = bk.xp
        dt_s = bk.dtype.type
        ks_c, ds_c, kp_c, dp_c = self._coeffs_from_params(
            basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        K_s_d = self._ks_union_d.update(ks_c)
        D_s_d = self._ds_union_d.update(ds_c)
        K_p_d = self._kp_union_d.update(kp_c)
        D_p_d = self._dp_union_d.update(dp_c)

        if self.ns > 0:
            ms_l = xp.zeros(self.ns, dtype=bk.dtype)
            for r in range(self.n_solid_regions):
                ms_l += dt_s(density_scale[r]) * self._solid_dev[r]["M_L"]
            inv_ms = dt_s(1.0) / ms_l
        else:
            inv_ms = None
        if self.np_ > 0:
            mp_l = xp.zeros(self.np_, dtype=bk.dtype)
            for r in range(self.n_fluid_regions):
                mp_l += dt_s(1.0 / float(fluid_bulk_scale[r])) * self._fluid_dev[r]["M_L"]
            inv_mp = dt_s(1.0) / mp_l
        else:
            inv_mp = None
        return inv_ms, K_s_d, D_s_d, inv_mp, K_p_d, D_p_d

    def _rhs_forward(
        self,
        z_stage: Any,
        c0: float,
        c2: float,
        inv_ms: Any,
        K_s_d: Any,
        D_s_d: Any,
        inv_mp: Any,
        K_p_d: Any,
        D_p_d: Any,
    ) -> tuple[Any, Any, Any]:
        """Physical-coordinate forward RHS returning ``(dz, a_u, a_p)``."""
        bk = self.backend
        xp = bk.xp
        dt_s = bk.dtype.type
        ns, np_ = self.ns, self.np_
        dz = xp.empty(self.n_total, dtype=bk.dtype)
        a_u = None
        a_p = None

        if ns > 0:
            su = z_stage[:ns]
            sv = z_stage[ns : 2 * ns]
            dz[:ns] = sv
            rs = xp.zeros(ns, dtype=bk.dtype)
            if self._fs_d is not None and c0 != 0.0:
                rs += dt_s(c0) * self._fs_d
            if K_s_d is not None:
                rs -= bk.spmv(K_s_d, su)
            if D_s_d is not None:
                rs -= bk.spmv(D_s_d, sv)
            if self._C_d is not None and np_ > 0:
                rs -= bk.spmv(self._C_d, z_stage[2 * ns : 2 * ns + np_])
            a_u = inv_ms * rs
            dz[ns : 2 * ns] = a_u

        if np_ > 0:
            sp_v = z_stage[2 * ns : 2 * ns + np_]
            sw = z_stage[2 * ns + np_ :]
            dz[2 * ns : 2 * ns + np_] = sw
            rp = xp.zeros(np_, dtype=bk.dtype)
            if self._fp0_d is not None and c0 != 0.0:
                rp += dt_s(c0) * self._fp0_d
            if self._fpd_d is not None and c2 != 0.0:
                rp += dt_s(c2) * self._fpd_d
            if K_p_d is not None:
                rp -= bk.spmv(K_p_d, sp_v)
            if D_p_d is not None:
                rp -= bk.spmv(D_p_d, sw)
            if self._CT_d is not None and a_u is not None:
                rp += bk.spmv(self._CT_d, a_u)
            a_p = inv_mp * rp
            dz[2 * ns + np_ :] = a_p

        return dz, a_u, a_p

    def _rk4_step_forward(
        self,
        z: Any,
        p_int: Any | None,
        src_step: np.ndarray,
        inv_ms: Any,
        K_s_d: Any,
        D_s_d: Any,
        inv_mp: Any,
        K_p_d: Any,
        D_p_d: Any,
        *,
        record_stages: bool = False,
        save_au: bool = True,
        save_ap: bool = True,
    ) -> tuple[Any, Any | None, list[tuple[Any, Any, Any]] | None]:
        bk = self.backend
        dt_s = bk.dtype.type
        dt = self.dt
        ns, np_ = self.ns, self.np_
        h_vals = (dt_s(0.5 * dt), dt_s(0.5 * dt), dt_s(dt), dt_s(0.0))
        weights = (dt_s(1.0), dt_s(2.0), dt_s(2.0), dt_s(1.0))
        dt6 = dt_s(dt / 6.0)

        stages: list[tuple[Any, Any, Any]] | None = [] if record_stages else None
        stage = z
        z_tot = None
        I_tot = None
        for j in range(4):
            c0 = float(src_step[j, 0])
            c2 = float(src_step[j, 1]) if src_step.shape[1] > 1 else 0.0
            k_j, a_u, a_p = self._rhs_forward(
                stage, c0, c2, inv_ms, K_s_d, D_s_d, inv_mp, K_p_d, D_p_d
            )
            if stages is not None:
                stages.append((stage, a_u if save_au else None, a_p if save_ap else None))
            if j == 0:
                z_tot = k_j.copy()
                if p_int is not None:
                    I_tot = stage[2 * ns : 2 * ns + np_].copy()
            else:
                z_tot += weights[j] * k_j
                if p_int is not None and I_tot is not None:
                    I_tot += weights[j] * stage[2 * ns : 2 * ns + np_]
            if j < 3:
                stage = z + h_vals[j] * k_j

        z_next = z + dt6 * z_tot
        I_next = (p_int + dt6 * I_tot) if (p_int is not None and I_tot is not None) else None
        return z_next, I_next, stages

    def _rhs_adjoint(
        self,
        k_bar: Any,
        inv_ms: Any,
        K_s_d: Any,
        D_s_d: Any,
        inv_mp: Any,
        K_p_d: Any,
        D_p_d: Any,
    ) -> tuple[Any, Any, Any]:
        """Exact reversed-coupling adjoint operator ``G^T k_bar``, returning ``(s_bar, nu_v, nu_w)``."""
        bk = self.backend
        xp = bk.xp
        ns, np_ = self.ns, self.np_
        s_bar = xp.zeros(self.n_total, dtype=bk.dtype)
        nu_w = None
        nu_v = None

        if np_ > 0:
            nu_w = inv_mp * k_bar[2 * ns + np_ :]
        if ns > 0:
            kv = k_bar[ns : 2 * ns]
            if self._C_d is not None and nu_w is not None:
                kv = kv + bk.spmv(self._C_d, nu_w)
            nu_v = inv_ms * kv

            if K_s_d is not None:
                s_bar[:ns] = -bk.spmv(K_s_d, nu_v)
            s_bar[ns : 2 * ns] = k_bar[:ns]
            if D_s_d is not None:
                s_bar[ns : 2 * ns] -= bk.spmv(D_s_d, nu_v)

        if np_ > 0:
            assert nu_w is not None
            if self._CT_d is not None and nu_v is not None:
                s_bar[2 * ns : 2 * ns + np_] -= bk.spmv(self._CT_d, nu_v)
            if K_p_d is not None:
                s_bar[2 * ns : 2 * ns + np_] -= bk.spmv(K_p_d, nu_w)
            s_bar[2 * ns + np_ :] = k_bar[2 * ns : 2 * ns + np_]
            if D_p_d is not None:
                s_bar[2 * ns + np_ :] -= bk.spmv(D_p_d, nu_w)

        return s_bar, nu_v, nu_w

    def _sensor_inv_rho_row_dev(self, fluid_density_scale: np.ndarray) -> Any | None:
        """Per-sensor-row ``1 / fluid_density_scale[r(si)]`` vector for ``particle_velocity``."""
        if self.observable != "particle_velocity" or self._sens_f_indices is None:
            return None
        dim = self.dim
        row_scale = np.empty(dim * self.n_sensors, dtype=np.float64)
        all_unit = True
        for si, r in enumerate(self._sens_f_indices):
            inv_rf = 1.0 / float(fluid_density_scale[r])
            if inv_rf != 1.0:
                all_unit = False
            row_scale[dim * si : dim * si + dim] = inv_rf
        if all_unit:
            return None
        return self.backend.from_host(row_scale)

    def _sample_row_dev(
        self,
        z: Any,
        p_int: Any | None,
        step: int,
        inv_sens_row_d: Any | None,
    ) -> Any:
        bk = self.backend
        xp = bk.xp
        dt_s = bk.dtype.type
        n_rows = self._S_h.shape[0]
        if n_rows == 0:
            return xp.empty(0, dtype=bk.dtype)
        ns, np_ = self.ns, self.np_
        if self.observable == "displacement":
            state = z[:ns]
        elif self.observable == "velocity":
            state = z[ns : 2 * ns]
        elif self.observable == "pressure":
            state = z[2 * ns : 2 * ns + np_]
        else:
            assert p_int is not None
            state = p_int

        out = (
            bk.spmv(self._S_d, state) if self._S_d is not None else xp.zeros(n_rows, dtype=bk.dtype)
        )
        if self._s_pres_d is not None:
            if self.observable == "pressure" and self._pres_g_steps is not None:
                gk = float(self._pres_g_steps[step])
                if gk != 0.0:
                    out = out + dt_s(gk) * self._s_pres_d
            elif self.observable == "particle_velocity" and self._pres_I_steps is not None:
                Ik = float(self._pres_I_steps[step])
                if Ik != 0.0:
                    out = out + dt_s(Ik) * self._s_pres_d
        if inv_sens_row_d is not None:
            out = out * inv_sens_row_d
        return out

    def _run_forward_core(
        self,
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
        src_table: np.ndarray,
    ) -> tuple[Any, list[tuple[Any, Any | None]]]:
        if self._mf is not None:
            fwd_out: tuple[Any, list[tuple[Any, Any | None]]] = self._mf._run_forward_core(
                basis_weights,
                density_scale,
                damping_scale,
                fluid_bulk_scale,
                fluid_density_scale,
                src_table,
            )
            return fwd_out
        bk = self.backend
        xp = bk.xp
        inv_ms, K_s_d, D_s_d, inv_mp, K_p_d, D_p_d = self._activate_device_ops(
            basis_weights, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        inv_sens_row_d = self._sensor_inv_rho_row_dev(fluid_density_scale)

        n_s_rows = self._S_h.shape[0]
        y_dev = xp.zeros((self.n_samples, n_s_rows), dtype=bk.dtype)
        z = xp.zeros(self.n_total, dtype=bk.dtype)
        p_int = xp.zeros(self.np_, dtype=bk.dtype) if self.need_p_int else None

        y_dev[0] = self._sample_row_dev(z, p_int, 0, inv_sens_row_d)
        ckpts: list[tuple[Any, Any | None]] = []
        K = self.checkpoint_every
        rep = max(50, self.n_steps // 10)

        for step_idx in range(self.n_steps):
            if step_idx % K == 0:
                ckpts.append((z.copy(), p_int.copy() if p_int is not None else None))
            z, p_int, _ = self._rk4_step_forward(
                z,
                p_int,
                src_table[step_idx],
                inv_ms,
                K_s_d,
                D_s_d,
                inv_mp,
                K_p_d,
                D_p_d,
                record_stages=False,
            )
            step = step_idx + 1
            if step % self.sample_every == 0:
                row = step // self.sample_every
                y_dev[row] = self._sample_row_dev(z, p_int, step, inv_sens_row_d)
            if step % rep == 0 or step == self.n_steps:
                extra = (y_dev,) if step == self.n_steps else ()
                if not check_arrays_finite_gpu(z, p_int, *extra):
                    raise NonFiniteStateError(
                        f"Non-finite CSR adjoint forward state at step {step}/{self.n_steps}"
                    )

        if self.observable == "pressure":
            out_dev = y_dev
        else:
            out_dev = y_dev.reshape(self.n_samples, self.n_sensors, self.dim)
        return out_dev, ckpts

    def _run_backward_core(
        self,
        grad_out_dev: Any,
        ckpts: list[tuple[Any, Any | None]],
        basis_weights: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
        src_table: np.ndarray,
        *,
        need_stiff: bool,
        need_basis: bool,
        need_basis_mask: np.ndarray | None,
        need_dens: bool,
        need_damp: bool,
        need_fbulk: bool,
        need_fdens: bool,
        need_src: bool,
    ) -> dict[str, np.ndarray | None]:
        return run_backward_core(
            self,
            grad_out_dev,
            ckpts,
            basis_weights,
            density_scale,
            damping_scale,
            fluid_bulk_scale,
            fluid_density_scale,
            src_table,
            need_stiff=need_stiff,
            need_basis=need_basis,
            need_basis_mask=need_basis_mask,
            need_dens=need_dens,
            need_damp=need_damp,
            need_fbulk=need_fbulk,
            need_fdens=need_fdens,
            need_src=need_src,
        )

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
        """Evaluate differentiable sensor histories with exact checkpointed adjoint."""
        if getattr(self, "_poro", None) is not None:
            return self._poro.forward(
                stiffness_scale=stiffness_scale,
                lame_scale=lame_scale,
                lame_params=lame_params,
                voigt_scale=voigt_scale,
                voigt_C=voigt_C,
                density_scale=density_scale,
                damping_scale=damping_scale,
                fluid_bulk_scale=fluid_bulk_scale,
                fluid_density_scale=fluid_density_scale,
                source_waveform=source_waveform,
                porosity_scale=porosity_scale,
                tortuosity_scale=tortuosity_scale,
                grain_bulk_scale=grain_bulk_scale,
            )
        if (
            porosity_scale is not None
            or tortuosity_scale is not None
            or grain_bulk_scale is not None
        ):
            raise ValueError(
                "porosity_scale, tortuosity_scale, and grain_bulk_scale apply only to "
                "poroelastic models"
            )
        return forward_differentiable(
            self,
            stiffness_scale=stiffness_scale,
            lame_scale=lame_scale,
            lame_params=lame_params,
            voigt_scale=voigt_scale,
            voigt_C=voigt_C,
            density_scale=density_scale,
            damping_scale=damping_scale,
            fluid_bulk_scale=fluid_bulk_scale,
            fluid_density_scale=fluid_density_scale,
            source_waveform=source_waveform,
        )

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
        """Differentiable 3D per-cell heterogeneous isotropic voxel-field forward pass."""
        if self._mf is None:
            raise NotImplementedError(
                "forward_cell_field requires the 3D matrix-free GLL engine (backend='matrix_free')"
            )
        return self._mf.forward_cell_field(
            cell_lame,
            cell_rho,
            source_waveform=source_waveform,
            load_p0=load_p0,
            load_u=load_u,
            check_stability=check_stability,
        )

    __call__ = forward
