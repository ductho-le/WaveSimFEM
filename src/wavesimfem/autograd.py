"""Checkpointed zero-copy PyTorch discrete adjoint solver for WaveSimFEM.

# shortcut: single-rate RK4 adjoint only; upgrade to LTS-adjoint only if graded-crack FWI becomes step-bound
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp

from wavesimfem.device import CPU_DEVICE, DeviceInfo, select_device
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

__all__ = ["DifferentiableWaveSolver"]


def _import_torch() -> Any:
    """Lazy PyTorch import so core WaveSimFEM never requires torch."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional dependency guard
        raise ImportError(
            "PyTorch is required for DifferentiableWaveSolver. "
            "Install it with: pip install 'wavesimfem[torch]'"
        ) from exc
    return torch


def _wrap_torch_cuda_stream(cp: Any, t_stream: Any, device_id: int) -> Any:
    """Wrap a PyTorch CUDA stream for CuPy across PyTorch 2.x and CuPy 13-14.

    CuPy 14's ``Stream.from_external`` requires the CUDA stream protocol
    (``__cuda_stream__``), which PyTorch added in 2.10+. Older PyTorch 2.x
    releases (e.g., 2.9 on HPC clusters) expose only the raw ``cuda_stream``
    pointer, which works with ``cp.cuda.ExternalStream``.
    """
    if hasattr(cp.cuda.Stream, "from_external") and hasattr(t_stream, "__cuda_stream__"):
        return cp.cuda.Stream.from_external(t_stream)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return cp.cuda.ExternalStream(int(t_stream.cuda_stream), device_id=int(device_id))


def _voigt6_to_3x3(v: np.ndarray) -> np.ndarray:
    return np.array(
        [[v[0], v[1], v[2]], [v[1], v[3], v[4]], [v[2], v[4], v[5]]],
        dtype=np.float64,
    )


class _UnionCSRBuilder:
    """Shared-pattern CSR union enabling zero-allocation in-place GPU linear combinations."""

    def __init__(self, shape: tuple[int, int], matrices: list[sp.csr_matrix]) -> None:
        self.shape = shape
        n_rows, n_cols = shape
        non_empty = [m for m in matrices if m.nnz > 0]
        if n_rows == 0 or n_cols == 0 or not non_empty:
            self.indptr = np.zeros(n_rows + 1, dtype=np.int32)
            self.indices = np.empty(0, dtype=np.int32)
            self.nnz = 0
            self.slots_list = [np.empty(0, dtype=np.int64) for _ in matrices]
            self.vals_list = [np.empty(0, dtype=np.float64) for _ in matrices]
            return

        pat = sp.csr_matrix(shape, dtype=np.float64)
        for m in non_empty:
            pm = sp.csr_matrix(
                (np.ones(m.nnz, dtype=np.float64), m.indices.copy(), m.indptr.copy()),
                shape=shape,
            )
            pat = (pat + pm).tocsr()
        pat.sort_indices()
        pat.eliminate_zeros()

        idx_dtype = np.int32 if pat.nnz < 2**31 else np.int64
        self.indptr = pat.indptr.astype(idx_dtype, copy=False)
        self.indices = pat.indices.astype(idx_dtype, copy=False)
        self.nnz = int(pat.nnz)

        row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(self.indptr))
        union_keys = row_ids * np.int64(n_cols) + self.indices.astype(np.int64)

        self.slots_list: list[np.ndarray] = []
        self.vals_list: list[np.ndarray] = []
        for m in matrices:
            if m.nnz == 0:
                self.slots_list.append(np.empty(0, dtype=idx_dtype))
                self.vals_list.append(np.empty(0, dtype=np.float64))
                continue
            mc = m.tocsr()
            mc.sort_indices()
            r_m = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(mc.indptr))
            k_m = r_m * np.int64(n_cols) + mc.indices.astype(np.int64)
            slots = np.searchsorted(union_keys, k_m).astype(idx_dtype, copy=False)
            self.slots_list.append(slots)
            self.vals_list.append(np.ascontiguousarray(mc.data, dtype=np.float64))

    def combine_host(self, coeffs: list[float]) -> sp.csr_matrix:
        if self.nnz == 0:
            return sp.csr_matrix(self.shape, dtype=np.float64)
        data = np.zeros(self.nnz, dtype=np.float64)
        for c, sl, val in zip(coeffs, self.slots_list, self.vals_list, strict=True):
            if c != 0.0 and len(sl) > 0:
                data[sl] += float(c) * val
        return sp.csr_matrix((data, self.indices, self.indptr), shape=self.shape, copy=False)


class _DeviceUnionCSR:
    """Device-resident shared-pattern CSR matrix updated in-place from basis weights."""

    def __init__(self, builder: _UnionCSRBuilder, backend: Any) -> None:
        self.builder = builder
        self.backend = backend
        self.nnz = builder.nnz
        self.shape = builder.shape
        xp = backend.xp
        dt = backend.dtype
        if isinstance(backend, _CupyBackend):
            import cupyx.scipy.sparse as csp

            self.d_indptr = xp.asarray(builder.indptr)
            self.d_indices = xp.asarray(builder.indices)
            self.d_data = (
                xp.zeros(max(1, self.nnz), dtype=dt) if self.nnz > 0 else xp.empty(0, dtype=dt)
            )
            self.d_slots = [xp.asarray(sl) if len(sl) > 0 else None for sl in builder.slots_list]
            self.d_vals = [
                xp.asarray(v, dtype=dt) if len(v) > 0 else None for v in builder.vals_list
            ]
            self.mat = (
                csp.csr_matrix((self.d_data, self.d_indices, self.d_indptr), shape=self.shape)
                if self.nnz > 0
                else None
            )
        else:
            self.d_indptr = builder.indptr
            self.d_indices = builder.indices
            self.d_data = np.zeros(self.nnz, dtype=dt)
            self.d_slots = [sl if len(sl) > 0 else None for sl in builder.slots_list]
            self.d_vals = [
                v.astype(dt, copy=False) if len(v) > 0 else None for v in builder.vals_list
            ]
            self.mat = (
                sp.csr_matrix(
                    (self.d_data, self.d_indices, self.d_indptr), shape=self.shape, copy=False
                )
                if self.nnz > 0
                else None
            )

    def update(self, coeffs: list[float]) -> Any:
        if self.nnz == 0 or self.mat is None:
            return None
        dt_s = self.backend.dtype.type
        self.d_data.fill(0)
        for c, sl, val in zip(coeffs, self.d_slots, self.d_vals, strict=True):
            if c != 0.0 and sl is not None and val is not None:
                self.d_data[sl] += dt_s(c) * val
        return self.mat


class DifferentiableWaveSolver:
    """Checkpointed zero-copy ``torch.autograd`` discrete-adjoint explicit RK4 solver.

    Works in physical coordinates ``z = [u; v; p; w]`` so sensor matrices and
    spatial load vectors have zero material-parameter dependence. Uses
    :math:`O(\\sqrt{N_{\\mathrm{steps}}})` checkpointing on CPU or CUDA (with
    zero-copy DLPack tensors on CUDA sharing PyTorch's active CUDA stream).

    Notes
    -----
    v1.3.0 executes single-rate explicit RK4 stages through direct CuPy/cuSPARSE
    kernel calls (without CUDA Graph capture). Very long step counts on small
    meshes are therefore bounded by Python launch overhead rather than CUDA
    Graph throughput.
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
    ) -> None:
        if out_of_box_mode not in ("raise", "nan"):
            raise ValueError(f"out_of_box_mode must be 'raise' or 'nan', got {out_of_box_mode!r}")
        if step_bound not in ("gershgorin", "certified"):
            raise ValueError(f"step_bound must be 'gershgorin' or 'certified', got {step_bound!r}")
        for name, val in (
            ("max_stiffness_scale", max_stiffness_scale),
            ("min_density_scale", min_density_scale),
            ("max_damping_scale", max_damping_scale),
            ("max_fluid_bulk_scale", max_fluid_bulk_scale),
            ("min_fluid_density_scale", min_fluid_density_scale),
        ):
            if isinstance(val, bool) or not np.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {val!r}")

        self.model = model
        self.cfg = model.cfg
        # shortcut: DifferentiableWaveSolver implements single-rate explicit RK4 adjoint only
        solver_type = str(self.cfg.get("solver_type", "explicit")).lower().strip()
        if solver_type != "explicit":
            raise ValueError(
                f"DifferentiableWaveSolver requires solver.type='explicit', got {solver_type!r}"
            )
        integrator = str(self.cfg.get("integrator", "rk4")).lower().strip().replace("-", "_")
        if integrator != "rk4":
            raise ValueError(
                f"DifferentiableWaveSolver supports explicit integrator='rk4' only, "
                f"got {integrator!r}"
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
        self.device_id = self.backend.device_id if self.is_cuda else -1

        self.basis: RegionOperatorBasis = assemble_region_basis(model)
        self.ops: SparseWaveOperators = self.basis.ops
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
                row_groups.setdefault(r, []).extend((2 * si, 2 * si + 1))
            self._sens_rows_by_fregion = [
                (r, np.asarray(rows, dtype=np.int64)) for r, rows in sorted(row_groups.items())
            ]

        # Build union-pattern CSR tables on host & device
        self._ks_matrices: list[sp.csr_matrix] = []
        self._ds_matrices: list[sp.csr_matrix] = []
        for sr in self.basis.solid_regions:
            self._ks_matrices.extend(sr.K_voigt_unit)
            self._ds_matrices.append(sr.D_visc)
            self._ds_matrices.append(sr.D_msponge)
            if sr.D_ksponge_voigt_unit is not None:
                self._ds_matrices.extend(sr.D_ksponge_voigt_unit)
            else:
                self._ds_matrices.extend(
                    sp.csr_matrix((self.ns, self.ns), dtype=np.float64) for _ in range(6)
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
            voigt_eff=np.array(
                [max_stiffness_scale * sr.D_base for sr in self.basis.solid_regions],
                dtype=np.float64,
            ).reshape(self.n_solid_regions, 6),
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
        cfl_use = float(self.cfg["CFL"] if cfl is None else cfl)
        if dt is not None and n_steps is not None:
            self.dt = float(dt)
            self.n_steps = int(n_steps)
            self.sample_every = int(1 if sample_every is None else sample_every)
        else:
            req_dt = float(dt if dt is not None else cfl_use * dt_limit_box)
            if req_dt > dt_limit_box * (1.0 + 1e-12):
                raise ValueError(
                    f"Requested dt={req_dt:g} exceeds box Proposition 1 stability limit {dt_limit_box:g}"
                )
            dt_g, n_g, stride_g = sampled_time_grid(self.cfg, model.layout, req_dt)
            self.dt = float(dt_g)
            self.n_steps = int(n_steps if n_steps is not None else n_g)
            self.sample_every = int(sample_every if sample_every is not None else stride_g)
        if self.dt > dt_limit_box * (1.0 + 1e-12):
            raise ValueError(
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
            else max(1, checkpoint_every)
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
        self._s_pres_h: np.ndarray | None = None
        if obs in ("displacement", "velocity"):
            S_base = ops.S_disp if obs == "displacement" else ops.S_vel
            assert S_base is not None
            self._S_h = S_base.tocsr()
            self._out_shape = (self.n_samples, n_s, 2)
        elif obs == "pressure":
            assert ops.S_pres is not None
            self._S_h = ops.S_pres.tocsr()
            self._s_pres_h = ops.sens_pres_val
            self._out_shape = (self.n_samples, n_s)
        else:
            assert ops.S_pvel_x is not None and ops.S_pvel_y is not None
            sx = ops.S_pvel_x.tocoo()
            sy = ops.S_pvel_y.tocoo()
            self._S_h = sp.coo_matrix(
                (
                    np.concatenate([sx.data, sy.data]),
                    (
                        np.concatenate([2 * sx.row, 2 * sy.row + 1]),
                        np.concatenate([sx.col, sy.col]),
                    ),
                ),
                shape=(2 * n_s, self.np_),
            ).tocsr()
            if ops.sens_pres_grad_x is not None and ops.sens_pres_grad_y is not None:
                sp_g = np.empty(2 * n_s, dtype=np.float64)
                sp_g[0::2] = ops.sens_pres_grad_x
                sp_g[1::2] = ops.sens_pres_grad_y
                self._s_pres_h = sp_g
            self._out_shape = (self.n_samples, n_s, 2)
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

    def _coeffs_from_params(
        self,
        voigt_eff: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> tuple[list[float], list[float], list[float], list[float]]:
        ks_c: list[float] = []
        ds_c: list[float] = []
        for r in range(self.n_solid_regions):
            dv = [float(voigt_eff[r, c]) for c in range(6)]
            ks_c.extend(dv)
            ds_c.append(float(damping_scale[r]))
            ds_c.append(float(density_scale[r]))
            ds_c.extend(dv)
        kp_c = [1.0 / float(fluid_density_scale[r]) for r in range(self.n_fluid_regions)]
        dp_c: list[float] = []
        for r in range(self.n_fluid_regions):
            kf = float(fluid_bulk_scale[r])
            rf = float(fluid_density_scale[r])
            dp_c.extend((1.0 / kf, 1.0 / rf, 1.0 / math.sqrt(kf * rf)))
        return ks_c, ds_c, kp_c, dp_c

    def _build_host_ops(
        self,
        voigt_eff: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> SparseWaveOperators:
        ks_c, ds_c, kp_c, dp_c = self._coeffs_from_params(
            voigt_eff, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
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
            sens_pres_val=o.sens_pres_val,
            sens_pres_grad_x=o.sens_pres_grad_x,
            sens_pres_grad_y=o.sens_pres_grad_y,
            x_coords=o.x_coords,
            y_solid=o.y_solid,
            y_fluid=o.y_fluid,
            element_bounds=None,
        )

    def _validate_trial_stability(
        self,
        voigt_eff: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> str | None:
        """Return error message if trial parameters violate positivity or Proposition 1 stability."""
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
            if not np.all(np.isfinite(voigt_eff[r])):
                return f"Non-finite Voigt elasticity in region {r}"
            if float(np.linalg.eigvalsh(_voigt6_to_3x3(voigt_eff[r]))[0]) <= 0.0:
                return f"Non-positive-definite elasticity tensor in solid region {r}"

        trial_ops = self._build_host_ops(
            voigt_eff, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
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
        voigt_eff: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        bk = self.backend
        xp = bk.xp
        dt_s = bk.dtype.type
        ks_c, ds_c, kp_c, dp_c = self._coeffs_from_params(
            voigt_eff, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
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
        row_scale = np.empty(2 * self.n_sensors, dtype=np.float64)
        all_unit = True
        for si, r in enumerate(self._sens_f_indices):
            inv_rf = 1.0 / float(fluid_density_scale[r])
            if inv_rf != 1.0:
                all_unit = False
            row_scale[2 * si] = inv_rf
            row_scale[2 * si + 1] = inv_rf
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
        voigt_eff: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
        src_table: np.ndarray,
    ) -> tuple[Any, list[tuple[Any, Any | None]]]:
        bk = self.backend
        xp = bk.xp
        inv_ms, K_s_d, D_s_d, inv_mp, K_p_d, D_p_d = self._activate_device_ops(
            voigt_eff, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        inv_sens_row_d = self._sensor_inv_rho_row_dev(fluid_density_scale)

        n_s_rows = self._S_h.shape[0]
        y_dev = xp.zeros((self.n_samples, n_s_rows), dtype=bk.dtype)
        z = xp.zeros(self.n_total, dtype=bk.dtype)
        p_int = xp.zeros(self.np_, dtype=bk.dtype) if self.need_p_int else None

        y_dev[0] = self._sample_row_dev(z, p_int, 0, inv_sens_row_d)
        ckpts: list[tuple[Any, Any | None]] = []
        K = self.checkpoint_every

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

        if self.observable == "pressure":
            out_dev = y_dev
        else:
            out_dev = y_dev.reshape(self.n_samples, self.n_sensors, 2)
        return out_dev, ckpts

    def _run_backward_core(
        self,
        grad_out_dev: Any,
        ckpts: list[tuple[Any, Any | None]],
        voigt_eff: np.ndarray,
        density_scale: np.ndarray,
        damping_scale: np.ndarray,
        fluid_bulk_scale: np.ndarray,
        fluid_density_scale: np.ndarray,
        src_table: np.ndarray,
        *,
        need_stiff: bool,
        need_voigt: bool,
        need_voigt_mask: np.ndarray | None,
        need_dens: bool,
        need_damp: bool,
        need_fbulk: bool,
        need_fdens: bool,
        need_src: bool,
    ) -> dict[str, np.ndarray | None]:
        bk = self.backend
        xp = bk.xp
        dt_s = bk.dtype.type
        dt = self.dt
        ns, np_ = self.ns, self.np_
        K = self.checkpoint_every

        inv_ms, K_s_d, D_s_d, inv_mp, K_p_d, D_p_d = self._activate_device_ops(
            voigt_eff, density_scale, damping_scale, fluid_bulk_scale, fluid_density_scale
        )
        inv_sens_row_d = self._sensor_inv_rho_row_dev(fluid_density_scale)

        g_y = grad_out_dev.reshape(self.n_samples, self._S_h.shape[0])

        # Accumulate all parameter gradients on-device (ZERO CPU-GPU sync stalls inside loop!)
        g_stiff_d = xp.zeros(self.n_solid_regions, dtype=xp.float64) if need_stiff else None
        g_voigt_d = xp.zeros((self.n_solid_regions, 6), dtype=xp.float64) if need_voigt else None
        g_dens_d = xp.zeros(self.n_solid_regions, dtype=xp.float64) if need_dens else None
        g_damp_d = xp.zeros(self.n_solid_regions, dtype=xp.float64) if need_damp else None
        g_fbulk_d = xp.zeros(self.n_fluid_regions, dtype=xp.float64) if need_fbulk else None
        g_fdens_d = xp.zeros(self.n_fluid_regions, dtype=xp.float64) if need_fdens else None
        g_src_d = xp.zeros((self.n_steps, 4), dtype=xp.float64) if need_src else None

        lam = xp.zeros(self.n_total, dtype=bk.dtype)
        lam_I = xp.zeros(np_, dtype=bk.dtype) if self.need_p_int else None

        dt6 = dt_s(dt / 6.0)
        w_st = (dt_s(1.0), dt_s(2.0), dt_s(2.0), dt_s(1.0))
        a_prev = (dt_s(0.0), dt_s(0.5 * dt), dt_s(0.5 * dt), dt_s(dt))

        # Precompute fluid chain-rule scalar weights on host
        fbulk_inv2 = (
            [1.0 / (float(fluid_bulk_scale[r]) ** 2) for r in range(self.n_fluid_regions)]
            if need_fbulk
            else []
        )
        fbulk_rad_w = (
            [
                0.5
                / (
                    float(fluid_bulk_scale[r])
                    * math.sqrt(float(fluid_bulk_scale[r]) * float(fluid_density_scale[r]))
                )
                for r in range(self.n_fluid_regions)
            ]
            if need_fbulk
            else []
        )
        fdens_inv2 = (
            [1.0 / (float(fluid_density_scale[r]) ** 2) for r in range(self.n_fluid_regions)]
            if need_fdens
            else []
        )
        fdens_rad_w = (
            [
                0.5
                / (
                    float(fluid_density_scale[r])
                    * math.sqrt(float(fluid_bulk_scale[r]) * float(fluid_density_scale[r]))
                )
                for r in range(self.n_fluid_regions)
            ]
            if need_fdens
            else []
        )

        def _inject_sensor(row: int, p_int_at_step: Any | None, step: int) -> None:
            if self._ST_d is None:
                return
            gy_r = g_y[row]
            if self.observable == "displacement":
                lam[:ns] += bk.spmv(self._ST_d, gy_r)
            elif self.observable == "velocity":
                lam[ns : 2 * ns] += bk.spmv(self._ST_d, gy_r)
            elif self.observable == "pressure":
                lam[2 * ns : 2 * ns + np_] += bk.spmv(self._ST_d, gy_r)
            else:
                assert lam_I is not None
                gy_scaled = gy_r * inv_sens_row_d if inv_sens_row_d is not None else gy_r
                lam_I[:] += bk.spmv(self._ST_d, gy_scaled)
                if (
                    g_fdens_d is not None
                    and p_int_at_step is not None
                    and self._sens_rows_by_fregion_d
                ):
                    base_out = bk.spmv(self._S_d, p_int_at_step)
                    if self._s_pres_d is not None and self._pres_I_steps is not None:
                        Ik = float(self._pres_I_steps[step])
                        if Ik != 0.0:
                            base_out = base_out + dt_s(Ik) * self._s_pres_d
                    for r, rows_d in self._sens_rows_by_fregion_d:
                        inv_rf = 1.0 / float(fluid_density_scale[r])
                        g_fdens_d[r] -= (inv_rf * inv_rf) * xp.dot(gy_r[rows_d], base_out[rows_d])

        # Single forward replay per checkpoint segment storing stages directly (2x forward total!)
        for seg_idx in range(len(ckpts) - 1, -1, -1):
            seg_start = seg_idx * K
            seg_end = min(self.n_steps, seg_start + K)
            z_cur, I_cur = ckpts[seg_idx]
            z_cur = z_cur.copy()
            I_cur = I_cur.copy() if I_cur is not None else None

            seg_stages: list[list[tuple[Any, Any, Any]]] = []
            seg_end_I: list[Any | None] = []
            for s_idx_step in range(seg_start, seg_end):
                z_cur, I_cur, st_list = self._rk4_step_forward(
                    z_cur,
                    I_cur,
                    src_table[s_idx_step],
                    inv_ms,
                    K_s_d,
                    D_s_d,
                    inv_mp,
                    K_p_d,
                    D_p_d,
                    record_stages=True,
                    save_au=need_dens,
                    save_ap=need_fbulk,
                )
                assert st_list is not None
                seg_stages.append(st_list)
                seg_end_I.append(I_cur)

            for loc in range(seg_end - seg_start - 1, -1, -1):
                step_idx = seg_start + loc
                step = step_idx + 1
                stages = seg_stages.pop()
                end_I = seg_end_I.pop()
                if step % self.sample_every == 0:
                    _inject_sensor(step // self.sample_every, end_I, step)
                z_bar = lam.copy()
                k_bar = dt6 * lam  # stage 3 (weight 1)
                for j in (3, 2, 1, 0):
                    s_j, a_u_j, a_p_j = stages[j]
                    s_bar, nu_v, nu_w = self._rhs_adjoint(
                        k_bar, inv_ms, K_s_d, D_s_d, inv_mp, K_p_d, D_p_d
                    )
                    if self.need_p_int and lam_I is not None:
                        s_bar[2 * ns : 2 * ns + np_] += (dt6 * w_st[j]) * lam_I

                    # Exact on-device parameter inner products for stage j (zero syncs!)
                    if nu_v is not None:
                        su_j = s_j[:ns]
                        sv_j = s_j[ns : 2 * ns]
                        if g_stiff_d is not None:
                            for r in range(self.n_solid_regions):
                                sd = self._solid_dev[r]
                                if sd["K"] is not None:
                                    g_stiff_d[r] -= xp.dot(nu_v, bk.spmv(sd["K"], su_j))
                                if sd["D_ksponge"] is not None:
                                    g_stiff_d[r] -= xp.dot(nu_v, bk.spmv(sd["D_ksponge"], sv_j))
                        if g_voigt_d is not None:
                            for r in range(self.n_solid_regions):
                                sd = self._solid_dev[r]
                                kv = sd["K_voigt"]
                                dksv = sd["D_ksponge_voigt"]
                                for c in range(6):
                                    if need_voigt_mask is not None and not need_voigt_mask[r, c]:
                                        continue
                                    if kv[c] is not None:
                                        g_voigt_d[r, c] -= xp.dot(nu_v, bk.spmv(kv[c], su_j))
                                    if dksv is not None and dksv[c] is not None:
                                        g_voigt_d[r, c] -= xp.dot(nu_v, bk.spmv(dksv[c], sv_j))
                        if g_dens_d is not None and a_u_j is not None:
                            for r in range(self.n_solid_regions):
                                sd = self._solid_dev[r]
                                g_dens_d[r] -= xp.dot(nu_v, sd["M_L"] * a_u_j)
                                if sd["D_msponge"] is not None:
                                    g_dens_d[r] -= xp.dot(nu_v, bk.spmv(sd["D_msponge"], sv_j))
                        if g_damp_d is not None:
                            for r in range(self.n_solid_regions):
                                sd = self._solid_dev[r]
                                if sd["D_visc"] is not None:
                                    g_damp_d[r] -= xp.dot(nu_v, bk.spmv(sd["D_visc"], sv_j))
                        if g_src_d is not None and self._fs_d is not None:
                            g_src_d[step_idx, j] += xp.dot(nu_v, self._fs_d)

                    if nu_w is not None:
                        sp_j = s_j[2 * ns : 2 * ns + np_]
                        sw_j = s_j[2 * ns + np_ :]
                        if g_fbulk_d is not None and a_p_j is not None:
                            for r in range(self.n_fluid_regions):
                                fd = self._fluid_dev[r]
                                acc_k = xp.dot(nu_w, fd["M_L"] * a_p_j)
                                if fd["D_msponge"] is not None:
                                    acc_k = acc_k + xp.dot(nu_w, bk.spmv(fd["D_msponge"], sw_j))
                                g_fbulk_d[r] += fbulk_inv2[r] * acc_k
                                if fd["D_rad"] is not None:
                                    g_fbulk_d[r] += fbulk_rad_w[r] * xp.dot(
                                        nu_w, bk.spmv(fd["D_rad"], sw_j)
                                    )
                        if g_fdens_d is not None:
                            for r in range(self.n_fluid_regions):
                                fd = self._fluid_dev[r]
                                acc_r = None
                                if fd["K"] is not None:
                                    acc_r = xp.dot(nu_w, bk.spmv(fd["K"], sp_j))
                                if fd["D_ksponge"] is not None:
                                    t_ks = xp.dot(nu_w, bk.spmv(fd["D_ksponge"], sw_j))
                                    acc_r = t_ks if acc_r is None else (acc_r + t_ks)
                                if acc_r is not None:
                                    g_fdens_d[r] += fdens_inv2[r] * acc_r
                                if fd["D_rad"] is not None:
                                    g_fdens_d[r] += fdens_rad_w[r] * xp.dot(
                                        nu_w, bk.spmv(fd["D_rad"], sw_j)
                                    )
                        if g_src_d is not None and self._fp0_d is not None:
                            g_src_d[step_idx, j] += xp.dot(nu_w, self._fp0_d)

                    z_bar += s_bar
                    if j > 0:
                        k_bar = (dt6 * w_st[j - 1]) * lam + a_prev[j] * s_bar

                lam = z_bar

        if (
            g_fdens_d is not None
            and self.observable == "particle_velocity"
            and self._sens_rows_by_fregion_d
            and self._s_pres_d is not None
            and self._pres_I_steps is not None
            and float(self._pres_I_steps[0]) != 0.0
        ):
            I0 = float(self._pres_I_steps[0])
            for r, rows_d in self._sens_rows_by_fregion_d:
                inv_rf = 1.0 / float(fluid_density_scale[r])
                g_fdens_d[r] -= (
                    (inv_rf * inv_rf) * I0 * xp.dot(g_y[0, rows_d], self._s_pres_d[rows_d])
                )

        return {
            "stiffness_scale": bk.to_host(g_stiff_d) if g_stiff_d is not None else None,
            "voigt_eff": bk.to_host(g_voigt_d) if g_voigt_d is not None else None,
            "density_scale": bk.to_host(g_dens_d) if g_dens_d is not None else None,
            "damping_scale": bk.to_host(g_damp_d) if g_damp_d is not None else None,
            "fluid_bulk_scale": bk.to_host(g_fbulk_d) if g_fbulk_d is not None else None,
            "fluid_density_scale": bk.to_host(g_fdens_d) if g_fdens_d is not None else None,
            "source_waveform": bk.to_host(g_src_d) if g_src_d is not None else None,
        }

    def forward(
        self,
        *,
        stiffness_scale: Any | None = None,
        voigt_scale: Any | None = None,
        voigt_C: Any | None = None,
        density_scale: Any | None = None,
        damping_scale: Any | None = None,
        fluid_bulk_scale: Any | None = None,
        fluid_density_scale: Any | None = None,
        source_waveform: Any | None = None,
    ) -> Any:
        """Evaluate differentiable sensor histories with exact checkpointed RK4 adjoint."""
        torch = _import_torch()
        stiff_args = sum(x is not None for x in (stiffness_scale, voigt_scale, voigt_C))
        if stiff_args > 1:
            raise ValueError("Pass at most one of stiffness_scale, voigt_scale, or voigt_C")
        if self.ops.pres_vec is not None and (
            fluid_bulk_scale is not None
            or fluid_density_scale is not None
            or source_waveform is not None
        ):
            raise ValueError(
                "Differentiating fluid material scales or source_waveform with a Dirichlet-lifted "
                "acoustic_pressure source is not supported; use acoustic_volume or "
                "acoustic_normal_acceleration."
            )

        solver = self

        class _WaveRK4AdjointFn(torch.autograd.Function):
            @staticmethod
            def forward(
                ctx: Any,
                stiff_t: Any,
                voigt_sc_t: Any,
                voigt_c_t: Any,
                dens_t: Any,
                damp_t: Any,
                fbulk_t: Any,
                fdens_t: Any,
                src_t: Any,
            ) -> Any:
                # Extract numpy parameter vectors on host
                def _vec_np(t: Any, n: int, default: float) -> np.ndarray:
                    if t is None:
                        return np.full(n, default, dtype=np.float64)
                    arr = t.detach().to(device="cpu", dtype=torch.float64).numpy().reshape(-1)
                    if len(arr) != n:
                        raise ValueError(f"Expected parameter length {n}, got {len(arr)}")
                    return arr.copy()

                d_base = (
                    np.array([sr.D_base for sr in solver.basis.solid_regions], dtype=np.float64)
                    if solver.n_solid_regions > 0
                    else np.zeros((0, 6), dtype=np.float64)
                )
                if stiff_t is not None:
                    sc = _vec_np(stiff_t, solver.n_solid_regions, 1.0)
                    voigt_eff = sc[:, None] * d_base
                elif voigt_sc_t is not None:
                    vs = voigt_sc_t.detach().to(device="cpu", dtype=torch.float64).numpy()
                    if vs.shape != (solver.n_solid_regions, 6):
                        raise ValueError(
                            f"Expected voigt_scale shape {(solver.n_solid_regions, 6)}, got {vs.shape}"
                        )
                    voigt_eff = vs * d_base
                elif voigt_c_t is not None:
                    vc = voigt_c_t.detach().to(device="cpu", dtype=torch.float64).numpy()
                    if vc.shape != (solver.n_solid_regions, 6):
                        raise ValueError(
                            f"Expected voigt_C shape {(solver.n_solid_regions, 6)}, got {vc.shape}"
                        )
                    voigt_eff = vc.copy()
                else:
                    voigt_eff = d_base.copy()

                dens = _vec_np(dens_t, solver.n_solid_regions, 1.0)
                damp = _vec_np(damp_t, solver.n_solid_regions, 1.0)
                fbulk = _vec_np(fbulk_t, solver.n_fluid_regions, 1.0)
                fdens = _vec_np(fdens_t, solver.n_fluid_regions, 1.0)

                src_ndim = 0
                if src_t is not None:
                    src_np = src_t.detach().to(device="cpu", dtype=torch.float64).numpy()
                    if src_np.shape == (solver.n_steps, 4):
                        src_ndim = 2
                        src_table = src_np[:, :, None].copy()
                    elif src_np.shape == (solver.n_steps,):
                        src_ndim = 1
                        src_table = np.broadcast_to(
                            src_np[:, None, None], (solver.n_steps, 4, 1)
                        ).copy()
                    else:
                        raise ValueError(
                            f"Expected source_waveform shape {(solver.n_steps, 4)} or "
                            f"{(solver.n_steps,)}, got {src_np.shape}"
                        )
                else:
                    src_table = solver._default_src_table

                # Verify Proposition 1 stability on trial parameters
                err_msg = solver._validate_trial_stability(voigt_eff, dens, damp, fbulk, fdens)
                t_dtype = (
                    torch.float32 if solver.backend.dtype == np.dtype(np.float32) else torch.float64
                )
                t_dev = (
                    torch.device(f"cuda:{solver.device_id}")
                    if solver.is_cuda
                    else torch.device("cpu")
                )
                if err_msg is not None:
                    if solver.out_of_box_mode == "raise":
                        raise ValueError(err_msg)
                    ctx.invalid_trial = True
                    ctx.input_metas = [
                        (x.shape, x.dtype, x.device) if x is not None else None
                        for x in (
                            stiff_t,
                            voigt_sc_t,
                            voigt_c_t,
                            dens_t,
                            damp_t,
                            fbulk_t,
                            fdens_t,
                            src_t,
                        )
                    ]
                    return torch.full(solver._out_shape, float("nan"), dtype=t_dtype, device=t_dev)

                ctx.invalid_trial = False
                ctx.saved_params = (
                    voigt_eff,
                    dens,
                    damp,
                    fbulk,
                    fdens,
                    src_table,
                    src_ndim,
                    d_base,
                )
                ctx.input_metas = [
                    (x.shape, x.dtype, x.device) if x is not None else None
                    for x in (
                        stiff_t,
                        voigt_sc_t,
                        voigt_c_t,
                        dens_t,
                        damp_t,
                        fbulk_t,
                        fdens_t,
                        src_t,
                    )
                ]

                if solver.is_cuda:
                    import cupy as cp

                    with solver.backend.context():
                        t_stream = torch.cuda.current_stream(solver.device_id)
                        cp_stream = _wrap_torch_cuda_stream(cp, t_stream, solver.device_id)
                        with cp_stream:
                            out_dev, ckpts = solver._run_forward_core(
                                voigt_eff, dens, damp, fbulk, fdens, src_table
                            )
                            out_t = torch.from_dlpack(cp.ascontiguousarray(out_dev))
                else:
                    out_dev, ckpts = solver._run_forward_core(
                        voigt_eff, dens, damp, fbulk, fdens, src_table
                    )
                    out_t = torch.from_numpy(np.ascontiguousarray(out_dev)).clone()

                ctx.ckpts = ckpts
                return out_t

            @staticmethod
            def backward(ctx: Any, grad_output: Any) -> tuple[Any, ...]:
                metas = ctx.input_metas
                needs = ctx.needs_input_grad
                if getattr(ctx, "invalid_trial", False):
                    return tuple(
                        (
                            torch.full(m[0], float("nan"), dtype=m[1], device=m[2])
                            if (m is not None and needs[i])
                            else None
                        )
                        for i, m in enumerate(metas)
                    )

                voigt_eff, dens, damp, fbulk, fdens, src_table, src_ndim, d_base = ctx.saved_params
                ckpts = ctx.ckpts
                t_dtype = (
                    torch.float32 if solver.backend.dtype == np.dtype(np.float32) else torch.float64
                )

                need_stiff = bool(needs[0] and metas[0] is not None)
                need_voigt_sc = bool(needs[1] and metas[1] is not None)
                need_voigt_c = bool(needs[2] and metas[2] is not None)
                need_voigt = need_voigt_sc or need_voigt_c
                need_voigt_mask = (d_base != 0.0) if (need_voigt_sc and not need_voigt_c) else None
                need_dens = bool(needs[3] and metas[3] is not None)
                need_damp = bool(needs[4] and metas[4] is not None)
                need_fbulk = bool(needs[5] and metas[5] is not None)
                need_fdens = bool(needs[6] and metas[6] is not None)
                need_src = bool(needs[7] and metas[7] is not None)

                if solver.is_cuda:
                    import cupy as cp

                    g_t = (
                        grad_output.detach()
                        .to(device=torch.device(f"cuda:{solver.device_id}"), dtype=t_dtype)
                        .contiguous()
                    )
                    with solver.backend.context():
                        t_stream = torch.cuda.current_stream(solver.device_id)
                        cp_stream = _wrap_torch_cuda_stream(cp, t_stream, solver.device_id)
                        with cp_stream:
                            grad_dev = cp.from_dlpack(g_t)
                            grads = solver._run_backward_core(
                                grad_dev,
                                ckpts,
                                voigt_eff,
                                dens,
                                damp,
                                fbulk,
                                fdens,
                                src_table,
                                need_stiff=need_stiff,
                                need_voigt=need_voigt,
                                need_voigt_mask=need_voigt_mask,
                                need_dens=need_dens,
                                need_damp=need_damp,
                                need_fbulk=need_fbulk,
                                need_fdens=need_fdens,
                                need_src=need_src,
                            )
                else:
                    grad_np = (
                        grad_output.detach().to(device="cpu", dtype=t_dtype).contiguous().numpy()
                    )
                    grads = solver._run_backward_core(
                        grad_np,
                        ckpts,
                        voigt_eff,
                        dens,
                        damp,
                        fbulk,
                        fdens,
                        src_table,
                        need_stiff=need_stiff,
                        need_voigt=need_voigt,
                        need_voigt_mask=need_voigt_mask,
                        need_dens=need_dens,
                        need_damp=need_damp,
                        need_fbulk=need_fbulk,
                        need_fdens=need_fdens,
                        need_src=need_src,
                    )

                def _pack(arr: np.ndarray | None, idx: int) -> Any:
                    if arr is None or not needs[idx] or metas[idx] is None:
                        return None
                    shape, dtype, dev = metas[idx]
                    return torch.as_tensor(arr, dtype=dtype, device=dev).reshape(shape)

                g_voigt_eff = grads["voigt_eff"]
                g_voigt_sc = (
                    (g_voigt_eff * d_base)
                    if (g_voigt_eff is not None and metas[1] is not None)
                    else None
                )
                g_voigt_c = (
                    g_voigt_eff if (g_voigt_eff is not None and metas[2] is not None) else None
                )
                g_src = grads["source_waveform"]
                if g_src is not None and src_ndim == 1:
                    g_src = np.sum(g_src, axis=1)

                return (
                    _pack(grads["stiffness_scale"], 0),
                    _pack(g_voigt_sc, 1),
                    _pack(g_voigt_c, 2),
                    _pack(grads["density_scale"], 3),
                    _pack(grads["damping_scale"], 4),
                    _pack(grads["fluid_bulk_scale"], 5),
                    _pack(grads["fluid_density_scale"], 6),
                    _pack(g_src, 7),
                )

        return _WaveRK4AdjointFn.apply(
            stiffness_scale,
            voigt_scale,
            voigt_C,
            density_scale,
            damping_scale,
            fluid_bulk_scale,
            fluid_density_scale,
            source_waveform,
        )

    __call__ = forward
