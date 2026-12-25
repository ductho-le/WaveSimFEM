"""Distributed 3D matrix-free executor (CPU & 8-color CUDA, RK4 & RKL2-split)."""

from __future__ import annotations

import contextlib
import time as pytime
from typing import TYPE_CHECKING, Any

import numpy as np

from wavesimfem.device import CPU_DEVICE, DeviceInfo, ensure_cuda_dll_directories
from wavesimfem.errors import ConfigError, NonFiniteStateError
from wavesimfem.gpu.graphs import check_arrays_finite_gpu
from wavesimfem.matrix_free._mpi.halo import _halo_exchange_add_gpu, _halo_exchange_add_host
from wavesimfem.matrix_free.cuda import _synced_stream
from wavesimfem.matrix_free.kernels._sem_gll_3d import (
    compile_sem_gll_3d_module,
    sem_gll_3d_block_size,
)
from wavesimfem.matrix_free.model import (
    SlabSlice,
    _normalize_precision,
    _precompute_source_table,
)
from wavesimfem.matrix_free.model_3d import (
    _apply_fluid_phys_op_3d,
    _apply_solid_phys_op_3d,
)
from wavesimfem.numerics import rkl2_coefficients
from wavesimfem.storage import HISTORY_CHUNK_BYTES, HistoryStore

if TYPE_CHECKING:
    from wavesimfem.matrix_free._mpi.decomp import LocalSubmodelBundle3D
    from wavesimfem.matrix_free._mpi.vtk import ParallelStructuredVTKWriter


class MPIMatrixFreeExecutor3D:
    """Rank-local distributed 3D collocated GLL executor with exact additive seam halos."""

    def __init__(
        self,
        bundle: LocalSubmodelBundle3D,
        comm: Any,
        *,
        device: DeviceInfo = CPU_DEVICE,
        precision: str = "double",
        cuda_aware: bool = False,
    ) -> None:
        self.bundle = bundle
        self.model = bundle.model
        self.decomp = bundle.decomp
        self.comm = comm
        self.device = device
        self.is_gpu = bool(device.is_gpu)
        self.cuda_aware = bool(cuda_aware and self.is_gpu)
        self.precision = _normalize_precision(precision)
        self.dtype = np.dtype(np.float32 if self.precision == "single" else np.float64)
        self.engine_name = "matrix_free_mpi_cuda_3d" if self.is_gpu else "matrix_free_mpi_cpu_3d"

        m = self.model
        self._inv_ms: np.ndarray | None = (
            (
                m.inv_sqrt_wy_s[:, None, None]
                * m.inv_sqrt_wz[None, :, None]
                * m.inv_sqrt_wx[None, None, :]
            ).astype(self.dtype)
            if m.Ny_s > 0
            else None
        )
        self._inv_mp: np.ndarray | None = (
            (
                m.inv_sqrt_wy_p[:, None, None]
                * m.inv_sqrt_wz[None, :, None]
                * m.inv_sqrt_wx[None, None, :]
            ).astype(self.dtype)
            if m.Ny_f > 0
            else None
        )
        self._s_mask: np.ndarray | None
        self._s_g_tot: np.ndarray | None
        if m.Ny_s > 0:
            self._s_mask = np.stack(
                [
                    (
                        m.free_uy[c][:, None, None]
                        & m.free_uz[c][None, :, None]
                        & m.free_ux[c][None, None, :]
                    ).astype(self.dtype)
                    for c in range(3)
                ],
                axis=0,
            )
            self._s_g_tot = (
                m.s_gy_node[:, None, None] + m.gz_node[None, :, None] + m.gx_node[None, None, :]
            ).astype(self.dtype)
        else:
            self._s_mask = None
            self._s_g_tot = None

        self._f_mask: np.ndarray | None
        self._f_d_diag: np.ndarray | None
        if m.Ny_f > 0:
            self._f_mask = m.free_p_mask.astype(self.dtype)
            d_diag = np.zeros((m.Ny_f, m.Nz, m.Nx), dtype=np.float64)
            if m.alpha_sp > 0.0:
                d_diag += m.alpha_sp * (
                    m.f_gy_node[:, None, None] + m.gz_node[None, :, None] + m.gx_node[None, None, :]
                )
            if m.has_f_rad:
                if np.any(m.rad_y_diag != 0.0):
                    d_diag += m.rad_y_diag[:, None, None]
                if np.any(m.rad_left_diag != 0.0):
                    d_diag[:, :, 0] += m.rad_left_diag[:, None]
                if np.any(m.rad_right_diag != 0.0):
                    d_diag[:, :, -1] += m.rad_right_diag[:, None]
                if np.any(m.rad_back_diag != 0.0):
                    d_diag[:, 0, :] += m.rad_back_diag[:, None]
                if np.any(m.rad_front_diag != 0.0):
                    d_diag[:, -1, :] += m.rad_front_diag[:, None]
            self._f_d_diag = d_diag.astype(self.dtype) if np.any(d_diag != 0.0) else None
        else:
            self._f_mask = None
            self._f_d_diag = None

        if self.is_gpu:
            self._init_gpu()

    def _init_gpu(self) -> None:
        ensure_cuda_dll_directories()
        import cupy as cp

        m = self.model
        dt = self.dtype
        self._dev_id = int(self.device.device.split(":", 1)[1]) if ":" in self.device.device else 0
        self._kc, self._op_blk = sem_gll_3d_block_size(m.degree)
        with cp.cuda.Device(self._dev_id):
            self._mod = compile_sem_gll_3d_module(
                m.degree,
                dt.name,
                self._dev_id,
                periodic_x=m.periodic_x,
                periodic_z=m.periodic_z,
                has_s_dir=m.has_s_dir,
                has_f_dir=m.has_f_dir,
                use_const_reg=False,  # Thread-safe for multi-rank LocalMPIComm on shared GPU!
            )
            self._k_s_op = self._mod.get_function("sem_gll_3d_solid_op")
            self._k_f_op = self._mod.get_function("sem_gll_3d_fluid_op")
            self._d_inv_wx = cp.asarray(m.inv_sqrt_wx, dtype=dt)
            self._d_inv_wz = cp.asarray(m.inv_sqrt_wz, dtype=dt)
            self._d_inv_wys = (
                cp.asarray(m.inv_sqrt_wy_s, dtype=dt) if m.Ny_s else cp.ones(1, dtype=dt)
            )
            self._d_inv_wyp = (
                cp.asarray(m.inv_sqrt_wy_p, dtype=dt) if m.Ny_f else cp.ones(1, dtype=dt)
            )
            self._d_inv_ms = cp.asarray(self._inv_ms) if self._inv_ms is not None else None
            self._d_inv_mp = cp.asarray(self._inv_mp) if self._inv_mp is not None else None
            self._d_gx = cp.asarray(m.gx_node, dtype=dt)
            self._d_gz = cp.asarray(m.gz_node, dtype=dt)
            self._d_s_gy = cp.asarray(m.s_gy_node, dtype=dt) if m.Ny_s else cp.zeros(1, dtype=dt)
            self._d_f_gy = cp.asarray(m.f_gy_node, dtype=dt) if m.Ny_f else cp.zeros(1, dtype=dt)
            self._d_s_gtot = cp.asarray(self._s_g_tot) if self._s_g_tot is not None else None
            self._d_s_mask = cp.asarray(self._s_mask) if self._s_mask is not None else None
            self._d_f_mask = cp.asarray(self._f_mask) if self._f_mask is not None else None
            self._d_f_ddiag = cp.asarray(self._f_d_diag) if self._f_d_diag is not None else None
            self._d_free_ux = cp.asarray(m.free_ux.ravel(), dtype=np.int8)
            self._d_free_uy = cp.asarray(m.free_uy.ravel(), dtype=np.int8)
            self._d_free_uz = cp.asarray(m.free_uz.ravel(), dtype=np.int8)
            self._d_free_p_i8 = cp.asarray(m.free_p_mask, dtype=np.int8)

            def _slab_y_colors(slabs: list[SlabSlice]) -> list[Any]:
                lists: list[list[int]] = [[], []]
                for sl in slabs:
                    for e_loc, ey in enumerate(range(sl.cell_row_start, sl.cell_row_end)):
                        lists[e_loc & 1].append(ey)
                return [cp.asarray(lst, dtype=np.int32) for lst in lists]

            self._d_s_ey = _slab_y_colors(m.solid_slabs)
            self._d_f_ey = _slab_y_colors(m.fluid_slabs)
            self._d_s_nb = cp.asarray(m.s_cell_node_base, dtype=np.int32)
            self._d_s_hy = cp.asarray(m.s_cell_hy, dtype=dt)
            self._d_s_reg = cp.asarray(m.s_cell_reg, dtype=np.int32)
            self._d_s_D = cp.asarray(m.s_cell_D, dtype=dt)
            self._d_s_Dv = cp.asarray(m.s_cell_Dv, dtype=dt)
            self._d_s_visco = cp.asarray(m.s_cell_has_visco, dtype=np.int8)
            self._d_f_nb = cp.asarray(m.f_cell_node_base, dtype=np.int32)
            self._d_f_hy = cp.asarray(m.f_cell_hy, dtype=dt)
            self._d_f_irho = cp.asarray(m.f_cell_inv_rho, dtype=dt)
            self._d_lu1 = cp.asarray(m.load_u1, dtype=dt) if m.load_u1 is not None else None
            self._d_lu2 = cp.asarray(m.load_u2, dtype=dt) if m.load_u2 is not None else None
            self._d_lu3 = cp.asarray(m.load_u3, dtype=dt) if m.load_u3 is not None else None
            self._d_lp0 = cp.asarray(m.load_p0, dtype=dt) if m.load_p0 is not None else None
            self._d_ldp = cp.asarray(m.load_dp, dtype=dt) if m.load_dp is not None else None

    def _xp(self) -> Any:
        if self.is_gpu:
            import cupy as cp

            return cp
        return np

    def _halo_add(self, arr: Any) -> None:
        if self.is_gpu:
            _halo_exchange_add_gpu(arr, self.decomp, self.comm, cuda_aware=self.cuda_aware)
        else:
            _halo_exchange_add_host(arr, self.decomp, self.comm)

    def _apply_solid_nondiag_halo(
        self,
        u1: Any | None,
        u2: Any | None,
        u3: Any | None,
        v1: Any | None,
        v2: Any | None,
        v3: Any | None,
        *,
        include_k: bool,
        include_d: bool,
    ) -> tuple[Any, Any, Any]:
        """Compute local 3D solid operator + exact 2-pass seam halo sum, returning raw residual."""
        m = self.model
        dt = self.dtype
        xp = self._xp()
        if not self.is_gpu:
            assert self._inv_ms is not None and self._s_mask is not None
            inv_s = self._inv_ms.astype(np.float64)
            m0 = self._s_mask[0].astype(np.float64) if m.has_s_dir else None
            m1 = self._s_mask[1].astype(np.float64) if m.has_s_dir else None
            m2 = self._s_mask[2].astype(np.float64) if m.has_s_dir else None
            r1 = np.zeros((m.Ny_s, m.Nz, m.Nx), dtype=np.float64)
            r2 = np.zeros_like(r1)
            r3 = np.zeros_like(r1)
            if include_k and u1 is not None and u2 is not None and u3 is not None:
                pu1 = u1.astype(np.float64) * inv_s
                pu2 = u2.astype(np.float64) * inv_s
                pu3 = u3.astype(np.float64) * inv_s
                if m0 is not None:
                    pu1 *= m0
                    pu2 *= m1
                    pu3 *= m2
                k1, k2, k3 = _apply_solid_phys_op_3d(
                    m,
                    pu1,
                    pu2,
                    pu3,
                    include_k=True,
                    include_d=False,
                )
                r1 += k1
                r2 += k2
                r3 += k3
            if (
                include_d
                and m.solid_has_damping
                and v1 is not None
                and v2 is not None
                and v3 is not None
            ):
                import copy

                m_no_a = copy.copy(m)
                m_no_a.alpha_sp = 0.0
                pv1 = v1.astype(np.float64) * inv_s
                pv2 = v2.astype(np.float64) * inv_s
                pv3 = v3.astype(np.float64) * inv_s
                if m0 is not None:
                    pv1 *= m0
                    pv2 *= m1
                    pv3 *= m2
                d1, d2, d3 = _apply_solid_phys_op_3d(
                    m_no_a,
                    pv1,
                    pv2,
                    pv3,
                    include_k=False,
                    include_d=True,
                )
                r1 += d1
                r2 += d2
                r3 += d3
            r1_t, r2_t, r3_t = r1.astype(dt), r2.astype(dt), r3.astype(dt)
            self._halo_add(r1_t)
            self._halo_add(r2_t)
            self._halo_add(r3_t)
            return r1_t, r2_t, r3_t

        # 8-color CUDA spatial operator
        sc = dt.type
        r1 = xp.zeros((m.Ny_s, m.Nz, m.Nx), dtype=dt)
        r2 = xp.zeros_like(r1)
        r3 = xp.zeros_like(r1)
        do_d = bool(include_d and m.solid_has_damping and v1 is not None)
        if not include_k and not do_d:
            return r1, r2, r3
        mode = 2 if (include_k and do_d) else (0 if include_k else 1)
        null_ptr = np.uint64(0)
        u1a, u2a, u3a = (u1, u2, u3) if include_k else (null_ptr, null_ptr, null_ptr)
        v1a, v2a, v3a = (v1, v2, v3) if do_d else (null_ptr, null_ptr, null_ptr)
        for cy in range(2):
            d_ey = self._d_s_ey[cy]
            ny_c = int(d_ey.size)
            if ny_c == 0:
                continue
            for cz in range(2):
                nz_c = (m.nz - cz + 1) // 2
                if nz_c <= 0:
                    continue
                for cx in range(2):
                    nx_c = (m.nx - cx + 1) // 2
                    if nx_c <= 0:
                        continue
                    grid = (((ny_c * nz_c * nx_c) + self._kc - 1) // self._kc,)
                    self._k_s_op(
                        grid,
                        (self._op_blk,),
                        (
                            u1a,
                            u2a,
                            u3a,
                            v1a,
                            v2a,
                            v3a,
                            r1,
                            r2,
                            r3,
                            np.int32(mode),
                            np.int32(cx),
                            np.int32(cz),
                            np.int32(nx_c),
                            np.int32(nz_c),
                            np.int32(ny_c),
                            d_ey,
                            np.int32(m.Nx),
                            np.int32(m.Nz),
                            np.int32(m.Ny_s),
                            sc(m.hx),
                            sc(m.hz),
                            sc(m.beta_sp),
                            self._d_inv_wx,
                            self._d_inv_wz,
                            self._d_inv_wys,
                            self._d_free_ux,
                            self._d_free_uy,
                            self._d_free_uz,
                            self._d_gx,
                            self._d_gz,
                            self._d_s_gy,
                            self._d_s_nb,
                            self._d_s_hy,
                            self._d_s_reg,
                            self._d_s_D,
                            self._d_s_Dv,
                            self._d_s_visco,
                        ),
                    )
        self._halo_add(r1)
        self._halo_add(r2)
        self._halo_add(r3)
        return r1, r2, r3

    def _apply_fluid_nondiag_halo(
        self, p: Any | None, w: Any | None, *, include_k: bool, include_d: bool
    ) -> Any:
        """Compute local 3D fluid operator + exact 2-pass seam halo sum, returning raw residual."""
        m = self.model
        dt = self.dtype
        xp = self._xp()
        if not self.is_gpu:
            assert self._inv_mp is not None and self._f_mask is not None
            inv_p = self._inv_mp.astype(np.float64)
            fm = self._f_mask.astype(np.float64) if m.has_f_dir else None
            rp = np.zeros((m.Ny_f, m.Nz, m.Nx), dtype=np.float64)
            if include_k and p is not None:
                pp = p.astype(np.float64) * inv_p
                if fm is not None:
                    pp *= fm
                rp += _apply_fluid_phys_op_3d(m, pp, include_k=True, include_d=False)
            if include_d and m.beta_sp > 0.0 and w is not None:
                import copy

                m_nd = copy.copy(m)
                m_nd.alpha_sp = 0.0
                m_nd.has_f_rad = False
                pw = w.astype(np.float64) * inv_p
                if fm is not None:
                    pw *= fm
                rp += _apply_fluid_phys_op_3d(m_nd, pw, include_k=False, include_d=True)
            rp_t = rp.astype(dt)
            self._halo_add(rp_t)
            return rp_t

        sc = dt.type
        rp = xp.zeros((m.Ny_f, m.Nz, m.Nx), dtype=dt)
        do_d = bool(include_d and m.beta_sp > 0.0 and w is not None)
        if not include_k and not do_d:
            return rp
        mode = 2 if (include_k and do_d) else (0 if include_k else 1)
        null_ptr = np.uint64(0)
        pa = p if include_k else null_ptr
        wa = w if do_d else null_ptr
        for cy in range(2):
            d_ey = self._d_f_ey[cy]
            ny_c = int(d_ey.size)
            if ny_c == 0:
                continue
            for cz in range(2):
                nz_c = (m.nz - cz + 1) // 2
                if nz_c <= 0:
                    continue
                for cx in range(2):
                    nx_c = (m.nx - cx + 1) // 2
                    if nx_c <= 0:
                        continue
                    grid = (((ny_c * nz_c * nx_c) + self._kc - 1) // self._kc,)
                    self._k_f_op(
                        grid,
                        (self._op_blk,),
                        (
                            pa,
                            wa,
                            rp,
                            np.int32(mode),
                            np.int32(cx),
                            np.int32(cz),
                            np.int32(nx_c),
                            np.int32(nz_c),
                            np.int32(ny_c),
                            d_ey,
                            np.int32(m.Nx),
                            np.int32(m.Nz),
                            sc(m.hx),
                            sc(m.hz),
                            sc(m.beta_sp),
                            self._d_inv_wx,
                            self._d_inv_wz,
                            self._d_inv_wyp,
                            self._d_free_p_i8,
                            self._d_gx,
                            self._d_gz,
                            self._d_f_gy,
                            self._d_f_nb,
                            self._d_f_hy,
                            self._d_f_irho,
                        ),
                    )
        self._halo_add(rp)
        return rp

    def _to_host(self, arr: Any | None) -> np.ndarray | None:
        if arr is None:
            return None
        if self.is_gpu:
            import cupy as cp

            return np.asarray(cp.asnumpy(arr))
        return np.asarray(arr)

    def _check_state_finite(self, *arrays: Any) -> bool:
        """Check local state finiteness (GPU or CPU) and reduce globally via ``allreduce_min``."""
        if self.is_gpu:
            local_ok = check_arrays_finite_gpu(*arrays)
        else:
            local_ok = all(
                bool(np.isfinite(arr).all())
                for arr in arrays
                if arr is not None and getattr(arr, "size", 0) > 0
            )
        return float(self.comm.allreduce_min(1.0 if local_ok else 0.0)) >= 1.0

    def _sample_local_sensors(
        self,
        u1: Any | None,
        u2: Any | None,
        u3: Any | None,
        v1: Any | None,
        v2: Any | None,
        v3: Any | None,
        p: Any | None,
        p_int: Any | None,
        gk: float,
        Ik: float,
    ) -> list[np.ndarray]:
        m = self.model
        dt = self.dtype
        n_s = len(m.sensor_x)
        ncomp = 1 if m.observable == "pressure" else 3
        if n_s == 0:
            return [np.empty(0, dtype=dt) for _ in range(ncomp)]
        p1 = m.degree + 1
        if m.observable in ("displacement", "velocity"):
            f1 = self._to_host(u1 if m.observable == "displacement" else v1)
            f2 = self._to_host(u2 if m.observable == "displacement" else v2)
            f3 = self._to_host(u3 if m.observable == "displacement" else v3)
            inv_s = self._inv_ms
            assert f1 is not None and f2 is not None and f3 is not None and inv_s is not None
            o1, o2, o3 = np.empty(n_s, dtype=dt), np.empty(n_s, dtype=dt), np.empty(n_s, dtype=dt)
            for k in range(n_s):
                yi = m.sens_ybase[k] + np.arange(p1)
                zi = (m.sens_zbase[k] + np.arange(p1)) % m.Nz
                xi = (m.sens_xbase[k] + np.arange(p1)) % m.Nx
                idx = np.ix_(yi, zi, xi)
                w3 = np.einsum("a,b,c->abc", m.sens_wy[k], m.sens_wz[k], m.sens_wx[k]) * inv_s[idx]
                o1[k] = np.sum(w3 * f1[idx])
                o2[k] = np.sum(w3 * f2[idx])
                o3[k] = np.sum(w3 * f3[idx])
            return [o1, o2, o3]

        if m.observable == "pressure":
            pf = self._to_host(p)
            inv_p = self._inv_mp
            assert pf is not None and inv_p is not None
            out = np.empty(n_s, dtype=dt)
            for k in range(n_s):
                yi = m.sens_ybase[k] + np.arange(p1)
                zi = (m.sens_zbase[k] + np.arange(p1)) % m.Nz
                xi = (m.sens_xbase[k] + np.arange(p1)) % m.Nx
                idx = np.ix_(yi, zi, xi)
                w3 = np.einsum("a,b,c->abc", m.sens_wy[k], m.sens_wz[k], m.sens_wx[k]) * inv_p[idx]
                out[k] = np.sum(w3 * pf[idx])
            if m.sens_pres_val is not None and gk != 0.0:
                out += dt.type(gk) * m.sens_pres_val.astype(dt)
            return [out]

        pif = self._to_host(p_int)
        inv_p = self._inv_mp
        assert pif is not None and inv_p is not None
        assert m.sens_dwx is not None and m.sens_dwy is not None and m.sens_dwz is not None
        vx, vy, vz = np.empty(n_s, dtype=dt), np.empty(n_s, dtype=dt), np.empty(n_s, dtype=dt)
        for k in range(n_s):
            yi = m.sens_ybase[k] + np.arange(p1)
            zi = (m.sens_zbase[k] + np.arange(p1)) % m.Nz
            xi = (m.sens_xbase[k] + np.arange(p1)) % m.Nx
            idx = np.ix_(yi, zi, xi)
            patch = pif[idx] * inv_p[idx]
            vx[k] = np.einsum("a,b,c,abc->", m.sens_wy[k], m.sens_wz[k], m.sens_dwx[k], patch)
            vy[k] = np.einsum("a,b,c,abc->", m.sens_dwy[k], m.sens_wz[k], m.sens_wx[k], patch)
            vz[k] = np.einsum("a,b,c,abc->", m.sens_wy[k], m.sens_dwz[k], m.sens_wx[k], patch)
        if m.sens_pres_grad_x is not None and Ik != 0.0:
            assert m.sens_pres_grad_y is not None and m.sens_pres_grad_z is not None
            cI = dt.type(Ik)
            vx += cI * m.sens_pres_grad_x.astype(dt)
            vy += cI * m.sens_pres_grad_y.astype(dt)
            vz += cI * m.sens_pres_grad_z.astype(dt)
        return [vx, vy, vz]

    def _global_fluid_energy(
        self, p: Any | None, p_int: Any | None, gk: float, Ik: float
    ) -> np.ndarray:
        m = self.model
        if m.Ny_f == 0 or p is None or p_int is None:
            return np.zeros(2, dtype=np.float64)
        p_host = self._to_host(p)
        I_host = self._to_host(p_int)
        assert p_host is not None and I_host is not None
        p_h = p_host.astype(np.float64)
        I_h = I_host.astype(np.float64)
        inv_p = (
            m.inv_sqrt_wy_p[:, None, None]
            * m.inv_sqrt_wz[None, :, None]
            * m.inv_sqrt_wx[None, None, :]
        )
        p_ph = p_h * inv_p
        I_ph = I_h * inv_p
        if m.pres_field is not None:
            if gk != 0.0:
                p_ph = p_ph + gk * m.pres_field
            if Ik != 0.0:
                I_ph = I_ph + Ik * m.pres_field
        # Multiplicity-weighted local potential energy -> exact Allreduce sum!
        w_mult = self.bundle.mult_z[None, :, None] * self.bundle.mult_x[None, None, :]
        m_p = m.wy_p[:, None, None] * m.wz[None, :, None] * m.wx[None, None, :]
        ep_loc = 0.5 * float(np.sum(w_mult * m_p * p_ph * p_ph))
        # Element-owned kinetic energy (NO halo sum!) -> exact Allreduce sum across disjoint cells!
        kI_loc = _apply_fluid_phys_op_3d(m, I_ph, include_k=True, include_d=False)
        ek_loc = 0.5 * float(np.sum(I_ph * kI_loc))
        return np.asarray(self.comm.allreduce_sum(np.array([ep_loc, ek_loc], dtype=np.float64)))

    def _emit_vtk(
        self,
        vtk_writer: ParallelStructuredVTKWriter | None,
        step: int,
        dt: float,
        gk: float,
        u1: Any | None,
        u2: Any | None,
        u3: Any | None,
        v1: Any | None,
        v2: Any | None,
        v3: Any | None,
        p: Any | None,
    ) -> None:
        if vtk_writer is None:
            return
        m = self.model
        inv_s = self._inv_ms
        inv_p = self._inv_mp

        def _phys(arr: Any | None, scale: np.ndarray | None) -> np.ndarray | None:
            if arr is None:
                return None
            host = self._to_host(arr)
            assert host is not None and scale is not None
            return np.asarray(host * scale)

        u1_p = _phys(u1, inv_s)
        u2_p = _phys(u2, inv_s)
        u3_p = _phys(u3, inv_s)
        v1_p = _phys(v1, inv_s)
        v2_p = _phys(v2, inv_s)
        v3_p = _phys(v3, inv_s)
        p_p = _phys(p, inv_p)
        if p_p is not None and m.pres_field is not None and gk != 0.0:
            p_p = p_p + gk * m.pres_field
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
        vtk_writer: ParallelStructuredVTKWriter | None = None,
        save_every: int = 1,
        s_solid: int = 0,
        s_fluid: int = 0,
        report_every: int | None = None,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        if integrator not in ("rk4", "rkl2_split"):
            raise ConfigError(f"MPI 3D engine supports 'rk4' or 'rkl2_split', got {integrator!r}")
        m = self.model
        xp = self._xp()
        dt_t = self.dtype
        sc = dt_t.type
        is_rkl2 = integrator == "rkl2_split"
        rkl_s = rkl2_coefficients(s_solid) if (is_rkl2 and s_solid >= 3) else None
        rkl_p = rkl2_coefficients(s_fluid) if (is_rkl2 and s_fluid >= 3) else None

        src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
            m.cfg, dt, n_steps, m.field_layout, n_stages=4, impulse_mode=is_rkl2
        )
        n_samples = n_steps // stride + 1
        times = np.arange(n_samples, dtype=np.float64) * (stride * dt)
        ncomp = 1 if m.observable == "pressure" else 3
        n_s_loc = len(m.sensor_x)
        loc_hist = [np.zeros((n_samples, n_s_loc), dtype=dt_t) for _ in range(ncomp)]
        fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

        inv_ms = self._d_inv_ms if self.is_gpu else self._inv_ms
        inv_mp = self._d_inv_mp if self.is_gpu else self._inv_mp
        s_mask = self._d_s_mask if self.is_gpu else self._s_mask
        f_mask = self._d_f_mask if self.is_gpu else self._f_mask
        s_gtot = self._d_s_gtot if self.is_gpu else self._s_g_tot
        f_ddiag = self._d_f_ddiag if self.is_gpu else self._f_d_diag
        lu1 = (
            self._d_lu1
            if self.is_gpu
            else (m.load_u1.astype(dt_t) if m.load_u1 is not None else None)
        )
        lu2 = (
            self._d_lu2
            if self.is_gpu
            else (m.load_u2.astype(dt_t) if m.load_u2 is not None else None)
        )
        lu3 = (
            self._d_lu3
            if self.is_gpu
            else (m.load_u3.astype(dt_t) if m.load_u3 is not None else None)
        )
        lp0 = (
            self._d_lp0
            if self.is_gpu
            else (m.load_p0.astype(dt_t) if m.load_p0 is not None else None)
        )
        ldp = (
            self._d_ldp
            if self.is_gpu
            else (m.load_dp.astype(dt_t) if m.load_dp is not None else None)
        )

        ctx = contextlib.ExitStack()
        if self.is_gpu:
            import cupy as cp

            ctx.enter_context(cp.cuda.Device(self._dev_id))
            ctx.enter_context(_synced_stream(cp.cuda.Stream(non_blocking=True)))

        with ctx:
            u1 = xp.zeros((m.Ny_s, m.Nz, m.Nx), dtype=dt_t) if m.Ny_s > 0 else None
            u2 = xp.zeros_like(u1) if u1 is not None else None
            u3 = xp.zeros_like(u1) if u1 is not None else None
            v1 = xp.zeros_like(u1) if u1 is not None else None
            v2 = xp.zeros_like(u1) if u1 is not None else None
            v3 = xp.zeros_like(u1) if u1 is not None else None
            p = xp.zeros((m.Ny_f, m.Nz, m.Nx), dtype=dt_t) if m.Ny_f > 0 else None
            w = xp.zeros_like(p) if p is not None else None  # holds z = I in rkl2_split
            p_int = (xp.zeros_like(p) if not is_rkl2 else w) if p is not None else None

            def _damp_solid(x1: Any, x2: Any, x3: Any) -> tuple[Any, Any, Any]:
                assert inv_ms is not None
                r1, r2, r3 = self._apply_solid_nondiag_halo(
                    None, None, None, x1, x2, x3, include_k=False, include_d=True
                )
                l1 = -r1 * inv_ms
                l2 = -r2 * inv_ms
                l3 = -r3 * inv_ms
                if m.alpha_sp > 0.0:
                    assert s_gtot is not None
                    da = sc(m.alpha_sp) * s_gtot
                    l1 -= da * x1
                    l2 -= da * x2
                    l3 -= da * x3
                if m.has_s_dir:
                    assert s_mask is not None
                    l1 *= s_mask[0]
                    l2 *= s_mask[1]
                    l3 *= s_mask[2]
                return l1, l2, l3

            def _damp_fluid(xp_in: Any) -> Any:
                assert inv_mp is not None
                rp = self._apply_fluid_nondiag_halo(None, xp_in, include_k=False, include_d=True)
                lp = -rp * inv_mp
                if f_ddiag is not None:
                    lp -= f_ddiag * xp_in
                if m.has_f_dir:
                    assert f_mask is not None
                    lp *= f_mask
                return lp

            def _rkl2_half_solid(
                x1: Any | None, x2: Any | None, x3: Any | None
            ) -> tuple[Any | None, Any | None, Any | None]:
                if rkl_s is None or x1 is None:
                    return x1, x2, x3
                mu_t1, mu, nu, mu_t, gamma_t = rkl_s
                dt_h = 0.5 * dt
                l0 = _damp_solid(x1, x2, x3)
                ym2 = (x1, x2, x3)
                c1 = sc(mu_t1 * dt_h)
                ym1 = (x1 + c1 * l0[0], x2 + c1 * l0[1], x3 + c1 * l0[2])
                for j in range(s_solid - 1):
                    lj = _damp_solid(ym1[0], ym1[1], ym1[2])
                    c_mu, c_nu, c_0 = sc(mu[j]), sc(nu[j]), sc(1.0 - mu[j] - nu[j])
                    c_mt, c_gt = sc(mu_t[j] * dt_h), sc(gamma_t[j] * dt_h)
                    yn = (
                        c_mu * ym1[0] + c_nu * ym2[0] + c_0 * x1 + c_mt * lj[0] + c_gt * l0[0],
                        c_mu * ym1[1] + c_nu * ym2[1] + c_0 * x2 + c_mt * lj[1] + c_gt * l0[1],
                        c_mu * ym1[2] + c_nu * ym2[2] + c_0 * x3 + c_mt * lj[2] + c_gt * l0[2],
                    )
                    ym2, ym1 = ym1, yn
                return ym1

            def _rkl2_half_fluid(xp_in: Any | None) -> Any | None:
                if rkl_p is None or xp_in is None:
                    return xp_in
                mu_t1, mu, nu, mu_t, gamma_t = rkl_p
                dt_h = 0.5 * dt
                l0 = _damp_fluid(xp_in)
                ym2 = xp_in
                ym1 = xp_in + sc(mu_t1 * dt_h) * l0
                for j in range(s_fluid - 1):
                    lj = _damp_fluid(ym1)
                    yn = (
                        sc(mu[j]) * ym1
                        + sc(nu[j]) * ym2
                        + sc(1.0 - mu[j] - nu[j]) * xp_in
                        + sc(mu_t[j] * dt_h) * lj
                        + sc(gamma_t[j] * dt_h) * l0
                    )
                    ym2, ym1 = ym1, yn
                return ym1

            def _stage_rhs(
                u1i: Any | None,
                u2i: Any | None,
                u3i: Any | None,
                v1i: Any | None,
                v2i: Any | None,
                v3i: Any | None,
                pi: Any | None,
                wi: Any | None,
                s_row: np.ndarray,
            ) -> tuple[Any | None, Any | None, Any | None, Any | None]:
                a1 = a2 = a3 = ap = None
                if m.Ny_s > 0:
                    assert inv_ms is not None
                    r1, r2, r3 = self._apply_solid_nondiag_halo(
                        u1i, u2i, u3i, v1i, v2i, v3i, include_k=True, include_d=(not is_rkl2)
                    )
                    a1 = -r1 * inv_ms
                    a2 = -r2 * inv_ms
                    a3 = -r3 * inv_ms
                    if (not is_rkl2) and m.alpha_sp > 0.0:
                        assert (
                            s_gtot is not None
                            and v1i is not None
                            and v2i is not None
                            and v3i is not None
                        )
                        da = sc(m.alpha_sp) * s_gtot
                        a1 -= da * v1i
                        a2 -= da * v2i
                        a3 -= da * v3i
                    if m.n_ifaces > 0 and pi is not None:
                        for _, s_row_i, f_row_i, _, c_hat in m.interfaces:
                            a2[s_row_i] -= sc(c_hat) * pi[f_row_i]
                    sf = sc(s_row[0])
                    if sf != 0.0:
                        if lu1 is not None:
                            a1 += sf * lu1
                        if lu2 is not None:
                            a2 += sf * lu2
                        if lu3 is not None:
                            a3 += sf * lu3
                    if m.has_s_dir:
                        assert s_mask is not None
                        a1 *= s_mask[0]
                        a2 *= s_mask[1]
                        a3 *= s_mask[2]

                if m.Ny_f > 0:
                    assert inv_mp is not None
                    rp = self._apply_fluid_nondiag_halo(
                        wi if is_rkl2 else pi,
                        None if is_rkl2 else wi,
                        include_k=True,
                        include_d=(not is_rkl2),
                    )
                    ap = -rp * inv_mp
                    if (not is_rkl2) and f_ddiag is not None:
                        assert wi is not None
                        ap -= f_ddiag * wi
                    if m.n_ifaces > 0:
                        s_src = v2i if is_rkl2 else a2
                        if s_src is not None:
                            for _, s_row_i, f_row_i, _, c_hat in m.interfaces:
                                ap[f_row_i] += sc(c_hat) * s_src[s_row_i]
                    if not is_rkl2:
                        s0 = sc(s_row[0])
                        if lp0 is not None and s0 != 0.0:
                            ap += s0 * lp0
                        if len(s_row) > 1 and ldp is not None:
                            s1 = sc(s_row[1])
                            if s1 != 0.0:
                                ap += s1 * ldp
                    else:
                        if len(s_row) >= 2 and lp0 is not None and s_row[1] != 0.0:
                            ap += sc(s_row[1]) * lp0
                        if len(s_row) >= 3 and ldp is not None and s_row[2] != 0.0:
                            ap += sc(s_row[2]) * ldp
                    if m.has_f_dir:
                        assert f_mask is not None
                        ap *= f_mask
                return a1, a2, a3, ap

            g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
            I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
            for ci, val in enumerate(
                self._sample_local_sensors(u1, u2, u3, v1, v2, v3, p, p_int, g0, I0)
            ):
                loc_hist[ci][0] = val
            if record_energy and m.Ny_f > 0:
                fluid_energy[0] = self._global_fluid_energy(p, p_int, g0, I0)
            self._emit_vtk(vtk_writer, 0, dt, g0, u1, u2, u3, v1, v2, v3, p)

            half_dt = sc(0.5 * dt)
            dt_s = sc(dt)
            dt6 = sc(dt / 6.0)
            two = sc(2.0)
            save_every_use = max(1, int(save_every))
            rep = max(1, int(report_every)) if report_every is not None else max(1, n_steps // 10)

            self.comm.Barrier()
            t_loop = pytime.perf_counter()

            for step_idx in range(n_steps):
                if is_rkl2:
                    v1, v2, v3 = _rkl2_half_solid(v1, v2, v3)
                    p = _rkl2_half_fluid(p)
                st = src_table[step_idx]
                # 4-stage RK4 (standard or Proposition 2 wave-RK4)
                a1_1, a2_1, a3_1, ap_1 = _stage_rhs(u1, u2, u3, v1, v2, v3, p, w, st[0])
                if m.Ny_s > 0:
                    assert (
                        u1 is not None
                        and u2 is not None
                        and u3 is not None
                        and v1 is not None
                        and v2 is not None
                        and v3 is not None
                        and a1_1 is not None
                        and a2_1 is not None
                        and a3_1 is not None
                    )
                    au1, au2, au3 = v1.copy(), v2.copy(), v3.copy()
                    av1, av2, av3 = a1_1.copy(), a2_1.copy(), a3_1.copy()
                    tu1, tu2, tu3 = u1 + half_dt * v1, u2 + half_dt * v2, u3 + half_dt * v3
                    tv1, tv2, tv3 = v1 + half_dt * a1_1, v2 + half_dt * a2_1, v3 + half_dt * a3_1
                else:
                    tu1 = tu2 = tu3 = tv1 = tv2 = tv3 = None
                if m.Ny_f > 0:
                    assert p is not None and w is not None and ap_1 is not None
                    if not is_rkl2:
                        acc_p, acc_w, acc_I = w.copy(), ap_1.copy(), p.copy()
                        tp, tw = p + half_dt * w, w + half_dt * ap_1
                    else:
                        acc_p, acc_w = ap_1.copy(), p.copy()
                        tp, tw = p + half_dt * ap_1, w + half_dt * p
                else:
                    tp = tw = None

                a1_2, a2_2, a3_2, ap_2 = _stage_rhs(tu1, tu2, tu3, tv1, tv2, tv3, tp, tw, st[1])
                if m.Ny_s > 0:
                    assert (
                        u1 is not None
                        and u2 is not None
                        and u3 is not None
                        and v1 is not None
                        and v2 is not None
                        and v3 is not None
                        and tv1 is not None
                        and tv2 is not None
                        and tv3 is not None
                        and a1_2 is not None
                        and a2_2 is not None
                        and a3_2 is not None
                    )
                    au1 += two * tv1
                    au2 += two * tv2
                    au3 += two * tv3
                    av1 += two * a1_2
                    av2 += two * a2_2
                    av3 += two * a3_2
                    tu1, tu2, tu3 = u1 + half_dt * tv1, u2 + half_dt * tv2, u3 + half_dt * tv3
                    tv1, tv2, tv3 = v1 + half_dt * a1_2, v2 + half_dt * a2_2, v3 + half_dt * a3_2
                if m.Ny_f > 0:
                    assert (
                        p is not None
                        and w is not None
                        and tp is not None
                        and tw is not None
                        and ap_2 is not None
                    )
                    if not is_rkl2:
                        acc_p += two * tw
                        acc_w += two * ap_2
                        acc_I += two * tp
                        tp, tw = p + half_dt * tw, w + half_dt * ap_2
                    else:
                        acc_p += two * ap_2
                        acc_w += two * tp
                        tp, tw = p + half_dt * ap_2, w + half_dt * tp

                a1_3, a2_3, a3_3, ap_3 = _stage_rhs(tu1, tu2, tu3, tv1, tv2, tv3, tp, tw, st[2])
                if m.Ny_s > 0:
                    assert (
                        u1 is not None
                        and u2 is not None
                        and u3 is not None
                        and v1 is not None
                        and v2 is not None
                        and v3 is not None
                        and tv1 is not None
                        and tv2 is not None
                        and tv3 is not None
                        and a1_3 is not None
                        and a2_3 is not None
                        and a3_3 is not None
                    )
                    au1 += two * tv1
                    au2 += two * tv2
                    au3 += two * tv3
                    av1 += two * a1_3
                    av2 += two * a2_3
                    av3 += two * a3_3
                    tu1, tu2, tu3 = u1 + dt_s * tv1, u2 + dt_s * tv2, u3 + dt_s * tv3
                    tv1, tv2, tv3 = v1 + dt_s * a1_3, v2 + dt_s * a2_3, v3 + dt_s * a3_3
                if m.Ny_f > 0:
                    assert (
                        p is not None
                        and w is not None
                        and tp is not None
                        and tw is not None
                        and ap_3 is not None
                    )
                    if not is_rkl2:
                        acc_p += two * tw
                        acc_w += two * ap_3
                        acc_I += two * tp
                        tp, tw = p + dt_s * tw, w + dt_s * ap_3
                    else:
                        acc_p += two * ap_3
                        acc_w += two * tp
                        tp, tw = p + dt_s * ap_3, w + dt_s * tp

                a1_4, a2_4, a3_4, ap_4 = _stage_rhs(tu1, tu2, tu3, tv1, tv2, tv3, tp, tw, st[3])
                if m.Ny_s > 0:
                    assert (
                        u1 is not None
                        and u2 is not None
                        and u3 is not None
                        and v1 is not None
                        and v2 is not None
                        and v3 is not None
                        and tv1 is not None
                        and tv2 is not None
                        and tv3 is not None
                        and a1_4 is not None
                        and a2_4 is not None
                        and a3_4 is not None
                    )
                    u1 += dt6 * (au1 + tv1)
                    u2 += dt6 * (au2 + tv2)
                    u3 += dt6 * (au3 + tv3)
                    v1 += dt6 * (av1 + a1_4)
                    v2 += dt6 * (av2 + a2_4)
                    v3 += dt6 * (av3 + a3_4)
                if m.Ny_f > 0:
                    assert (
                        p is not None
                        and w is not None
                        and tp is not None
                        and tw is not None
                        and ap_4 is not None
                    )
                    if not is_rkl2:
                        assert p_int is not None
                        p += dt6 * (acc_p + tw)
                        w += dt6 * (acc_w + ap_4)
                        p_int += dt6 * (acc_I + tp)
                    else:
                        p += dt6 * (acc_p + ap_4)
                        w += dt6 * (acc_w + tp)
                if is_rkl2:
                    v1, v2, v3 = _rkl2_half_solid(v1, v2, v3)
                    p = _rkl2_half_fluid(p)

                step = step_idx + 1
                gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
                if step % stride == 0:
                    row = step // stride
                    Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
                    for ci, val in enumerate(
                        self._sample_local_sensors(u1, u2, u3, v1, v2, v3, p, p_int, gk, Ik)
                    ):
                        loc_hist[ci][row] = val
                    if record_energy and m.Ny_f > 0:
                        fluid_energy[row] = self._global_fluid_energy(p, p_int, gk, Ik)
                if vtk_writer is not None and (step % save_every_use == 0 or step == n_steps):
                    self._emit_vtk(vtk_writer, step, dt, gk, u1, u2, u3, v1, v2, v3, p)
                if step % rep == 0 or step == n_steps:
                    state_arrays = (
                        (u1, u2, u3, v1, v2, v3, p, w)
                        if p_int is w
                        else (u1, u2, u3, v1, v2, v3, p, w, p_int)
                    )
                    if not self._check_state_finite(*state_arrays):
                        raise NonFiniteStateError(
                            f"Non-finite 3D MPI state at step {step}/{n_steps}"
                        )

            if self.is_gpu:
                import cupy as cp

                cp.cuda.get_current_stream().synchronize()
            self.comm.Barrier()
            loop_seconds = pytime.perf_counter() - t_loop

        # Gather rank-local sensor columns onto rank 0 ONLY via zero-pickle buffer Gatherv
        # in bounded time chunks (supporting disk-backed HistoryStore on rank 0 and O(1)
        # history allocation on non-root ranks).
        n_glob_s = self.bundle.n_sensors_global
        is_root = self.decomp.rank == 0
        loc_s_ids = np.ascontiguousarray(self.bundle.local_sensor_ids, dtype=np.int64)
        n_loc_s = len(loc_s_ids)
        counts_s_list = self.comm.gather(n_loc_s, root=0)
        if is_root:
            assert counts_s_list is not None
            counts_s = np.asarray(counts_s_list, dtype=np.int64)
            displs_s = np.zeros(len(counts_s), dtype=np.int64)
            if len(counts_s) > 1:
                np.cumsum(counts_s[:-1], out=displs_s[1:])
            total_s = int(counts_s.sum())
            all_s_ids = np.empty(total_s, dtype=np.int64)
            recv_ids: Any = (all_s_ids, (counts_s, displs_s))
        else:
            counts_s = np.empty(0, dtype=np.int64)
            displs_s = np.empty(0, dtype=np.int64)
            total_s = 0
            all_s_ids = np.empty(0, dtype=np.int64)
            recv_ids = None
        self.comm.Gatherv(loc_s_ids, recv_ids, root=0)

        if is_root:
            alloc = history_store.zeros if history_store is not None else np.zeros
            global_hist = [alloc((n_samples, n_glob_s), dtype=dt_t) for _ in range(ncomp)]
        else:
            global_hist = [np.zeros((n_samples, 0), dtype=dt_t) for _ in range(ncomp)]

        if n_glob_s > 0 and n_samples > 0:
            row_bytes = max(1, n_glob_s * dt_t.itemsize)
            chunk_rows = max(1, min(n_samples, HISTORY_CHUNK_BYTES // row_bytes))
            for ci in range(ncomp):
                for r0 in range(0, n_samples, chunk_rows):
                    r1 = min(n_samples, r0 + chunk_rows)
                    nr = r1 - r0
                    send_blk = np.ascontiguousarray(loc_hist[ci][r0:r1].T, dtype=dt_t).ravel()
                    if is_root:
                        recv_blk = np.empty(total_s * nr, dtype=dt_t)
                        recv_spec: Any = (recv_blk, (counts_s * nr, displs_s * nr))
                    else:
                        recv_blk = np.empty(0, dtype=dt_t)
                        recv_spec = None
                    self.comm.Gatherv(send_blk, recv_spec, root=0)
                    if is_root and total_s > 0:
                        global_hist[ci][r0:r1, all_s_ids] = recv_blk.reshape(total_s, nr).T
        return times, global_hist, fluid_energy, loop_seconds
