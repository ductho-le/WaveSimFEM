"""Single-process explicit CSR RK4 engine for CPU (SciPy) and CUDA (CuPy).

Design
------
* **One integrator, many backends.** The RK4 recurrence is written once
  (:func:`integrate_explicit_rk4` for pure elastic solids and
  :func:`integrate_coupled_explicit_rk4` for general coupled fluid-solid and
  field-aware acoustic problems) against a minimal backend protocol (sparse
  mat-vec, fused-free axpy updates, host transfer).
* **Stacked operator.** The state ``z = [u; v]`` is advanced with a single
  sparse product ``[K | C] @ z`` per stage instead of two.
* **Mass-normalized coupled operators.** For fluid-solid problems, every field
  block is symmetrically normalized by ``M_L^{-1/2}`` in float64 before optional
  float32 conversion, eliminating tiny acoustic SI mass underflow.
* **Device-resident telemetry.** Sensor samples (decimated to the configured
  sample rate) and consistent fluid energies are written into bounded on-device
  ring buffers and flushed to host memory in large chunks.
* **Lazy imports.** CuPy is only imported when a CUDA backend is selected.
"""

from __future__ import annotations

import contextlib
import time as pytime
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp

if TYPE_CHECKING:
    from wavesimfem.device import DeviceInfo
    from wavesimfem.lts import LTSPartition
    from wavesimfem.sparse_ops import SparseWaveOperators
    from wavesimfem.storage import HistoryStore

CsrLike = sp.spmatrix | sp.sparray | tuple[np.ndarray, np.ndarray, np.ndarray]
SnapshotCallback = Callable[[int, float, np.ndarray], None]

DEFAULT_HISTORY_CHUNK_BYTES = 64 * 1024**2
_RK4_STAGES = ((0.0, 1.0), (0.5, 2.0), (0.5, 2.0), (1.0, 1.0))


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class _NumpyLikeBackend:
    """Backend for array libraries following the NumPy ufunc API (NumPy, CuPy)."""

    name = "scipy"
    needs_scratch = True

    def __init__(self, dtype: np.dtype) -> None:
        self.dtype = np.dtype(dtype)
        self.xp: Any = np

    # -- lifecycle -----------------------------------------------------------
    def context(self) -> contextlib.AbstractContextManager[Any]:
        # Divergence is reported by the periodic finite check, not per-op warnings.
        return np.errstate(over="ignore", invalid="ignore")

    def synchronize(self) -> None:
        return None

    # -- data movement -------------------------------------------------------
    def from_host(self, array: np.ndarray) -> Any:
        return self.xp.asarray(np.ascontiguousarray(array, dtype=self.dtype))

    def csr(self, matrix: sp.csr_matrix) -> Any:
        return matrix.astype(self.dtype, copy=False)

    def zeros(self, shape: int | tuple[int, ...]) -> Any:
        return self.xp.zeros(shape, dtype=self.dtype)

    def to_host(self, array: Any) -> np.ndarray:
        return np.array(array, copy=True)

    # -- arithmetic ----------------------------------------------------------
    def spmv(self, matrix: Any, vector: Any) -> Any:
        return matrix @ vector

    def axpy(self, out: Any, x: Any, a: float, y: Any) -> None:
        """``out = x + a*y`` (``out`` must not alias ``x`` or ``y``)."""
        self.xp.multiply(y, self.dtype.type(a), out=out)
        self.xp.add(out, x, out=out)

    def add_scaled(self, acc: Any, a: float, y: Any, scratch: Any) -> None:
        """``acc += a*y`` using ``scratch`` (same shape) as workspace."""
        self.xp.multiply(y, self.dtype.type(a), out=scratch)
        self.xp.add(acc, scratch, out=acc)

    def add_inplace(self, acc: Any, y: Any) -> None:
        """``acc += y`` in place without workspace."""
        self.xp.add(acc, y, out=acc)

    def force_balance(self, out: Any, f: float, load: Any, r: Any, inv_mass: Any) -> None:
        """``out = (f*load - r) * inv_mass``."""
        if f == 0.0:
            self.xp.negative(r, out=out)
        else:
            self.xp.multiply(load, self.dtype.type(f), out=out)
            self.xp.subtract(out, r, out=out)
        self.xp.multiply(out, inv_mass, out=out)

    def all_finite(self, array: Any) -> bool:
        return bool(self.xp.isfinite(array).all())


class _CupyBackend(_NumpyLikeBackend):
    name = "cupy"
    needs_scratch = False

    def __init__(self, dtype: np.dtype, device_id: int = 0) -> None:
        super().__init__(dtype)
        from wavesimfem.device import ensure_cuda_dll_directories

        ensure_cuda_dll_directories()
        import cupy as cp
        import cupyx.scipy.sparse as cpsp

        self.xp = cp
        self._cpsp = cpsp
        self.device_id = device_id
        c_type = "float32" if self.dtype == np.dtype(np.float32) else "float64"
        self._axpy_kernel = cp.ElementwiseKernel(
            f"{c_type} x, {c_type} a, {c_type} y",
            f"{c_type} out",
            "out = x + a * y",
            f"wavesim_axpy_{c_type}",
        )
        self._add_scaled_kernel = cp.ElementwiseKernel(
            f"{c_type} a, {c_type} y",
            f"{c_type} acc",
            "acc += a * y",
            f"wavesim_add_scaled_{c_type}",
        )
        self._force_balance_kernel = cp.ElementwiseKernel(
            f"{c_type} f, {c_type} load, {c_type} r, {c_type} inv_mass",
            f"{c_type} out",
            "out = (f * load - r) * inv_mass",
            f"wavesim_force_balance_{c_type}",
        )
        self._force_balance_zero_kernel = cp.ElementwiseKernel(
            f"{c_type} r, {c_type} inv_mass",
            f"{c_type} out",
            "out = -r * inv_mass",
            f"wavesim_force_balance_zero_{c_type}",
        )

    def context(self) -> contextlib.AbstractContextManager[Any]:
        return self.xp.cuda.Device(self.device_id)

    def synchronize(self) -> None:
        self.xp.cuda.get_current_stream().synchronize()

    def csr(self, matrix: sp.csr_matrix) -> Any:
        return self._cpsp.csr_matrix(matrix.astype(self.dtype, copy=False))

    def to_host(self, array: Any) -> np.ndarray:
        return self.xp.asnumpy(array)

    def axpy(self, out: Any, x: Any, a: float, y: Any) -> None:
        self._axpy_kernel(x, self.dtype.type(a), y, out)

    def add_scaled(self, acc: Any, a: float, y: Any, scratch: Any = None) -> None:
        self._add_scaled_kernel(self.dtype.type(a), y, acc)

    def _csr_graph_kernels(self) -> dict[str, Any]:
        """Compile and cache zero-allocation fused CSR RK4 kernels for CUDA Graphs."""
        cached = getattr(self, "_graph_kernels", None)
        if cached is not None:
            return cached
        cp = self.xp
        t = "float" if self.dtype == np.dtype(np.float32) else "double"
        suf = "f32" if t == "float" else "f64"
        code = f"""
        extern "C" {{
        __global__ void wavesim_csr_solid_rhs_{suf}(
            const int* __restrict__ s_indptr,
            const int* __restrict__ s_indices,
            const {t}* __restrict__ s_data,
            const {t}* __restrict__ stage_sp,
            const {t}* __restrict__ stage_v,
            const {t}* __restrict__ fs,
            const {t}* __restrict__ src_table,
            const int* __restrict__ d_step,
            int s_off, int stage_idx, int src_cols, int has_snnz, int has_fs,
            {t}* __restrict__ du_d,
            {t}* __restrict__ dv_d,
            int ns
        ) {{
            int row = (blockIdx.x << 5) + (threadIdx.x >> 3);
            int lane = threadIdx.x & 7;
            if (row >= ns) return;
            {t} sum = ({t})0.0;
            if (has_snnz) {{
                int r0 = s_indptr[row];
                int r1 = s_indptr[row + 1];
                for (int k = r0 + lane; k < r1; k += 8) {{
                    sum -= s_data[k] * stage_sp[s_indices[k]];
                }}
            }}
            unsigned submask = 0xFFu << (threadIdx.x & 24);
            sum += __shfl_down_sync(submask, sum, 4, 8);
            sum += __shfl_down_sync(submask, sum, 2, 8);
            sum += __shfl_down_sync(submask, sum, 1, 8);
            if (lane == 0) {{
                du_d[row] = stage_v[row];
                if (has_fs) {{
                    long long base = ((long long)d_step[0] + (long long)s_off)
                                     * (4LL * (long long)src_cols)
                                     + (long long)stage_idx * (long long)src_cols;
                    sum += src_table[base] * fs[row];
                }}
                dv_d[row] = sum;
            }}
        }}

        __global__ void wavesim_csr_fluid_rhs_{suf}(
            const int* __restrict__ p_indptr,
            const int* __restrict__ p_indices,
            const {t}* __restrict__ p_data,
            const {t}* __restrict__ stage_pw,
            const {t}* __restrict__ stage_w,
            const int* __restrict__ c_indptr,
            const int* __restrict__ c_indices,
            const {t}* __restrict__ c_data,
            const {t}* __restrict__ dv_d,
            const {t}* __restrict__ fp0,
            const {t}* __restrict__ fpd,
            const {t}* __restrict__ src_table,
            const int* __restrict__ d_step,
            int s_off, int stage_idx, int src_cols,
            int has_pnnz, int has_coup, int has_fp0, int has_fpd,
            {t}* __restrict__ dp_d,
            {t}* __restrict__ dpdot_d,
            int np_
        ) {{
            int row = (blockIdx.x << 5) + (threadIdx.x >> 3);
            int lane = threadIdx.x & 7;
            if (row >= np_) return;
            {t} sum = ({t})0.0;
            if (has_pnnz) {{
                int p0 = p_indptr[row];
                int p1 = p_indptr[row + 1];
                for (int k = p0 + lane; k < p1; k += 8) {{
                    sum -= p_data[k] * stage_pw[p_indices[k]];
                }}
            }}
            if (has_coup) {{
                int c0 = c_indptr[row];
                int c1 = c_indptr[row + 1];
                for (int k = c0 + lane; k < c1; k += 8) {{
                    sum += c_data[k] * dv_d[c_indices[k]];
                }}
            }}
            unsigned submask = 0xFFu << (threadIdx.x & 24);
            sum += __shfl_down_sync(submask, sum, 4, 8);
            sum += __shfl_down_sync(submask, sum, 2, 8);
            sum += __shfl_down_sync(submask, sum, 1, 8);
            if (lane == 0) {{
                dp_d[row] = stage_w[row];
                if (has_fp0 || has_fpd) {{
                    long long base = ((long long)d_step[0] + (long long)s_off)
                                     * (4LL * (long long)src_cols)
                                     + (long long)stage_idx * (long long)src_cols;
                    if (has_fp0) sum += src_table[base] * fp0[row];
                    if (has_fpd && src_cols > 1) sum += src_table[base + 1LL] * fpd[row];
                }}
                dpdot_d[row] = sum;
            }}
        }}

        __global__ void wavesim_csr_pint_update_{suf}(
            {t}* __restrict__ p_int,
            {t}* __restrict__ p_int_total,
            const {t}* __restrict__ stage_p,
            int stage_idx, {t} dt_sixth, int np_
        ) {{
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            if (i >= np_) return;
            {t} p = stage_p[i];
            if (stage_idx == 0) {{
                p_int_total[i] = p;
            }} else if (stage_idx < 3) {{
                p_int_total[i] += ({t})2.0 * p;
            }} else {{
                p_int[i] += dt_sixth * (p_int_total[i] + p);
            }}
        }}

        __global__ void wavesim_csr_rk4_update_{suf}(
            {t}* __restrict__ z,
            {t}* __restrict__ z_stage,
            {t}* __restrict__ z_total,
            const {t}* __restrict__ z_deriv,
            int stage_idx, {t} h, {t} dt_sixth, int n
        ) {{
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            if (i >= n) return;
            {t} k = z_deriv[i];
            if (stage_idx == 0) {{
                z_total[i] = k;
                z_stage[i] = z[i] + h * k;
            }} else if (stage_idx < 3) {{
                z_total[i] += ({t})2.0 * k;
                z_stage[i] = z[i] + h * k;
            }} else {{
                z[i] += dt_sixth * (z_total[i] + k);
            }}
        }}

        __global__ void wavesim_csr_write_sample_{suf}(
            const int* __restrict__ s_indptr,
            const int* __restrict__ s_indices,
            const {t}* __restrict__ s_data,
            const {t}* __restrict__ sens_state,
            const {t}* __restrict__ s_pres,
            const {t}* __restrict__ pres_steps,
            const int* __restrict__ d_step,
            const int* __restrict__ d_row,
            int step_off, int row_off, int has_nnz, int has_pres,
            {t}* __restrict__ ring,
            int n_rows
        ) {{
            int row = blockDim.x * blockIdx.x + threadIdx.x;
            if (row >= n_rows) return;
            {t} val = ({t})0.0;
            if (has_nnz) {{
                int r0 = s_indptr[row];
                int r1 = s_indptr[row + 1];
                for (int k = r0; k < r1; ++k) {{
                    val += s_data[k] * sens_state[s_indices[k]];
                }}
            }}
            if (has_pres) {{
                long long idx = (long long)d_step[0] + (long long)step_off;
                val += pres_steps[idx] * s_pres[row];
            }}
            long long out_row = (long long)d_row[0] + (long long)row_off;
            ring[out_row * (long long)n_rows + (long long)row] = val;
        }}

        __global__ void wavesim_csr_zero_energy_{suf}(
            const int* __restrict__ d_row,
            int row_off,
            {t}* __restrict__ e_ring
        ) {{
            if (blockIdx.x == 0 && threadIdx.x == 0) {{
                long long out_row = (long long)d_row[0] + (long long)row_off;
                e_ring[out_row * 2LL] = ({t})0.0;
                e_ring[out_row * 2LL + 1LL] = ({t})0.0;
            }}
        }}

        __global__ void wavesim_csr_energy_accum_{suf}(
            const int* __restrict__ mp_indptr,
            const int* __restrict__ mp_indices,
            const {t}* __restrict__ mp_data,
            const int* __restrict__ kp_indptr,
            const int* __restrict__ kp_indices,
            const {t}* __restrict__ kp_data,
            const {t}* __restrict__ p_vec,
            const {t}* __restrict__ p_int,
            const int* __restrict__ d_row,
            int row_off, int has_mpnnz, int has_kpnnz,
            {t}* __restrict__ e_ring,
            int np_
        ) {{
            __shared__ {t} sh_ep[32];
            __shared__ {t} sh_ek[32];
            int row = (blockIdx.x << 5) + (threadIdx.x >> 3);
            int lane = threadIdx.x & 7;
            int sw = threadIdx.x >> 3;
            {t} my_ep = ({t})0.0;
            {t} my_ek = ({t})0.0;
            if (row < np_) {{
                {t} ep_sum = ({t})0.0;
                if (has_mpnnz) {{
                    int r0 = mp_indptr[row];
                    int r1 = mp_indptr[row + 1];
                    for (int k = r0 + lane; k < r1; k += 8) {{
                        ep_sum += mp_data[k] * p_vec[mp_indices[k]];
                    }}
                }}
                {t} ek_sum = ({t})0.0;
                if (has_kpnnz) {{
                    int r0 = kp_indptr[row];
                    int r1 = kp_indptr[row + 1];
                    for (int k = r0 + lane; k < r1; k += 8) {{
                        ek_sum += kp_data[k] * p_int[kp_indices[k]];
                    }}
                }}
                unsigned submask = 0xFFu << (threadIdx.x & 24);
                ep_sum += __shfl_down_sync(submask, ep_sum, 4, 8);
                ep_sum += __shfl_down_sync(submask, ep_sum, 2, 8);
                ep_sum += __shfl_down_sync(submask, ep_sum, 1, 8);
                ek_sum += __shfl_down_sync(submask, ek_sum, 4, 8);
                ek_sum += __shfl_down_sync(submask, ek_sum, 2, 8);
                ek_sum += __shfl_down_sync(submask, ek_sum, 1, 8);
                if (lane == 0) {{
                    my_ep = ({t})0.5 * p_vec[row] * ep_sum;
                    my_ek = ({t})0.5 * p_int[row] * ek_sum;
                }}
            }}
            if (lane == 0) {{
                sh_ep[sw] = my_ep;
                sh_ek[sw] = my_ek;
            }}
            __syncthreads();
            if (threadIdx.x == 0) {{
                {t} bep = ({t})0.0;
                {t} bek = ({t})0.0;
                for (int s = 0; s < 32; ++s) {{
                    bep += sh_ep[s];
                    bek += sh_ek[s];
                }}
                long long out_row = (long long)d_row[0] + (long long)row_off;
                atomicAdd(&e_ring[out_row * 2LL], bep);
                atomicAdd(&e_ring[out_row * 2LL + 1LL], bek);
            }}
        }}

        __global__ void wavesim_csr_bump_{suf}(
            int* __restrict__ d_step,
            int* __restrict__ d_row,
            int delta_steps, int delta_rows
        ) {{
            if (blockIdx.x == 0 && threadIdx.x == 0) {{
                d_step[0] += delta_steps;
                d_row[0] += delta_rows;
            }}
        }}
        }}
        """
        mod = cp.RawModule(code=code, options=("--std=c++11",))
        cached = {
            "solid_rhs": mod.get_function(f"wavesim_csr_solid_rhs_{suf}"),
            "fluid_rhs": mod.get_function(f"wavesim_csr_fluid_rhs_{suf}"),
            "pint_update": mod.get_function(f"wavesim_csr_pint_update_{suf}"),
            "rk4_update": mod.get_function(f"wavesim_csr_rk4_update_{suf}"),
            "write_sample": mod.get_function(f"wavesim_csr_write_sample_{suf}"),
            "zero_energy": mod.get_function(f"wavesim_csr_zero_energy_{suf}"),
            "energy_accum": mod.get_function(f"wavesim_csr_energy_accum_{suf}"),
            "bump": mod.get_function(f"wavesim_csr_bump_{suf}"),
        }
        self._graph_kernels = cached
        return cached

    def _csr_rkl2_kernels(self) -> dict[str, Any]:
        """Compile and cache fused CSR Proposition 2 RKL2-split kernels for CUDA Graphs."""
        cached = getattr(self, "_rkl2_kernels", None)
        if cached is not None:
            return cached
        cp = self.xp
        t = "float" if self.dtype == np.dtype(np.float32) else "double"
        suf = "f32" if t == "float" else "f64"
        code = f"""
        extern "C" {{
        __global__ void wavesim_csr_rkl2_stage_{suf}(
            const int* __restrict__ d_indptr,
            const int* __restrict__ d_indices,
            const {t}* __restrict__ d_data,
            const {t}* y0,
            {t}* __restrict__ l0,
            const {t}* __restrict__ y_jm1,
            const {t}* __restrict__ y_jm2,
            {t}* y_out,
            int is_first,
            {t} mu_j, {t} nu_j, {t} c_y0, {t} c_lcur, {t} c_l0,
            int has_nnz, int n
        ) {{
            int row = (blockIdx.x << 5) + (threadIdx.x >> 3);
            int lane = threadIdx.x & 7;
            if (row >= n) return;
            {t} sum = ({t})0.0;
            if (has_nnz) {{
                int r0 = d_indptr[row];
                int r1 = d_indptr[row + 1];
                for (int k = r0 + lane; k < r1; k += 8) {{
                    sum -= d_data[k] * y_jm1[d_indices[k]];
                }}
            }}
            unsigned submask = 0xFFu << (threadIdx.x & 24);
            sum += __shfl_down_sync(submask, sum, 4, 8);
            sum += __shfl_down_sync(submask, sum, 2, 8);
            sum += __shfl_down_sync(submask, sum, 1, 8);
            if (lane == 0) {{
                if (is_first) {{
                    l0[row] = sum;
                    y_out[row] = y0[row] + c_lcur * sum;
                }} else {{
                    y_out[row] = mu_j * y_jm1[row] + nu_j * y_jm2[row] + c_y0 * y0[row]
                        + c_lcur * sum + c_l0 * l0[row];
                }}
            }}
        }}

        __global__ void wavesim_csr_wave_solid_rhs_{suf}(
            const int* __restrict__ k_indptr,
            const int* __restrict__ k_indices,
            const {t}* __restrict__ k_data,
            const int* __restrict__ c_indptr,
            const int* __restrict__ c_indices,
            const {t}* __restrict__ c_data,
            const {t}* __restrict__ u_in,
            const {t}* __restrict__ v_in,
            const {t}* __restrict__ p_in,
            const {t}* __restrict__ fs,
            const {t}* __restrict__ src_table,
            const int* __restrict__ d_step,
            int s_off, int stage_idx, int src_cols,
            int has_k, int has_c, int has_fs,
            {t}* __restrict__ du_d,
            {t}* __restrict__ dv_d,
            int ns
        ) {{
            int row = (blockIdx.x << 5) + (threadIdx.x >> 3);
            int lane = threadIdx.x & 7;
            if (row >= ns) return;
            {t} sum = ({t})0.0;
            if (has_k) {{
                int r0 = k_indptr[row];
                int r1 = k_indptr[row + 1];
                for (int k = r0 + lane; k < r1; k += 8) {{
                    sum -= k_data[k] * u_in[k_indices[k]];
                }}
            }}
            if (has_c) {{
                int c0 = c_indptr[row];
                int c1 = c_indptr[row + 1];
                for (int k = c0 + lane; k < c1; k += 8) {{
                    sum -= c_data[k] * p_in[c_indices[k]];
                }}
            }}
            unsigned submask = 0xFFu << (threadIdx.x & 24);
            sum += __shfl_down_sync(submask, sum, 4, 8);
            sum += __shfl_down_sync(submask, sum, 2, 8);
            sum += __shfl_down_sync(submask, sum, 1, 8);
            if (lane == 0) {{
                du_d[row] = v_in[row];
                if (has_fs) {{
                    long long base = ((long long)d_step[0] + (long long)s_off)
                                     * (4LL * (long long)src_cols)
                                     + (long long)stage_idx * (long long)src_cols;
                    sum += src_table[base] * fs[row];
                }}
                dv_d[row] = sum;
            }}
        }}

        __global__ void wavesim_csr_wave_fluid_rhs_{suf}(
            const int* __restrict__ kp_indptr,
            const int* __restrict__ kp_indices,
            const {t}* __restrict__ kp_data,
            const int* __restrict__ ct_indptr,
            const int* __restrict__ ct_indices,
            const {t}* __restrict__ ct_data,
            const {t}* __restrict__ z_in,
            const {t}* __restrict__ p_in,
            const {t}* __restrict__ v_in,
            const {t}* __restrict__ h0,
            const {t}* __restrict__ fp0,
            const {t}* __restrict__ fpd,
            const {t}* __restrict__ src_table,
            const int* __restrict__ d_step,
            int s_off, int stage_idx, int src_cols,
            int has_kp, int has_ct, int has_h0, int has_fp0, int has_fpd,
            {t}* __restrict__ dz_d,
            {t}* __restrict__ dp_d,
            int np_
        ) {{
            int row = (blockIdx.x << 5) + (threadIdx.x >> 3);
            int lane = threadIdx.x & 7;
            if (row >= np_) return;
            {t} sum = ({t})0.0;
            if (has_kp) {{
                int r0 = kp_indptr[row];
                int r1 = kp_indptr[row + 1];
                for (int k = r0 + lane; k < r1; k += 8) {{
                    sum -= kp_data[k] * z_in[kp_indices[k]];
                }}
            }}
            if (has_ct) {{
                int c0 = ct_indptr[row];
                int c1 = ct_indptr[row + 1];
                for (int k = c0 + lane; k < c1; k += 8) {{
                    sum += ct_data[k] * v_in[ct_indices[k]];
                }}
            }}
            unsigned submask = 0xFFu << (threadIdx.x & 24);
            sum += __shfl_down_sync(submask, sum, 4, 8);
            sum += __shfl_down_sync(submask, sum, 2, 8);
            sum += __shfl_down_sync(submask, sum, 1, 8);
            if (lane == 0) {{
                dz_d[row] = p_in[row];
                if (has_h0) sum += h0[row];
                if (has_fp0 || has_fpd) {{
                    long long base = ((long long)d_step[0] + (long long)s_off)
                                     * (4LL * (long long)src_cols)
                                     + (long long)stage_idx * (long long)src_cols;
                    if (has_fp0 && src_cols >= 2) sum += src_table[base + 1LL] * fp0[row];
                    if (has_fpd && src_cols >= 3) sum += src_table[base + 2LL] * fpd[row];
                }}
                dp_d[row] = sum;
            }}
        }}
        }}
        """
        mod = cp.RawModule(code=code, options=("--std=c++11",))
        cached = {
            "rkl2_stage": mod.get_function(f"wavesim_csr_rkl2_stage_{suf}"),
            "wave_solid_rhs": mod.get_function(f"wavesim_csr_wave_solid_rhs_{suf}"),
            "wave_fluid_rhs": mod.get_function(f"wavesim_csr_wave_fluid_rhs_{suf}"),
        }
        self._rkl2_kernels = cached
        return cached

    def _csr_lts_kernels(self) -> dict[str, Any]:
        """Compile and cache compact 2-level LTS-RK4 helper kernels for CUDA Graphs."""
        cached = getattr(self, "_lts_kernels", None)
        if cached is not None:
            return cached
        cp = self.xp
        t = "float" if self.dtype == np.dtype(np.float32) else "double"
        suf = "f32" if t == "float" else "f64"
        code = f"""
        extern "C" {{
        __global__ void wavesim_lts_prep_{suf}(
            const {t}* __restrict__ z,
            {t}* __restrict__ z_stage,
            {t}* __restrict__ z_f,
            int ns, int np_, int ns_fin, int np_fin, int ns_fdc, int np_fdc
        ) {{
            int idx = blockDim.x * blockIdx.x + threadIdx.x;
            int n_f_tot = 2 * ns_fdc + 2 * np_fdc;
            if (idx >= n_f_tot) return;
            int g = 0;
            int sync_stage = 0;
            if (idx < ns_fdc) {{
                g = idx;
                sync_stage = (idx < ns_fin);
            }} else if (idx < 2 * ns_fdc) {{
                int j = idx - ns_fdc;
                g = ns + j;
                sync_stage = (j < ns_fin);
            }} else if (idx < 2 * ns_fdc + np_fdc) {{
                int j = idx - 2 * ns_fdc;
                g = 2 * ns + j;
                sync_stage = (j < np_fin);
            }} else {{
                int j = idx - 2 * ns_fdc - np_fdc;
                g = 2 * ns + np_ + j;
                sync_stage = (j < np_fin);
            }}
            {t} val = z[g];
            z_f[idx] = val;
            if (sync_stage) z_stage[g] = val;
        }}

        __global__ void wavesim_lts_coarse_rk4_{suf}(
            {t}* __restrict__ z,
            {t}* __restrict__ z_stage,
            {t}* __restrict__ z_c_total,
            {t}* __restrict__ dc_k,
            const {t}* __restrict__ du_ch,
            const {t}* __restrict__ dv_ch,
            const {t}* __restrict__ dp_ch,
            const {t}* __restrict__ dw_ch,
            int ns, int np_, int ns_fin, int ns_h, int ns_dc, int ns_ch, int ns_c,
            int np_fin, int np_h, int np_dc, int np_ch, int np_c,
            int stage_idx, {t} h, {t} dt_sixth
        ) {{
            int idx = blockDim.x * blockIdx.x + threadIdx.x;
            int n_ch_tot = 2 * ns_ch + 2 * np_ch;
            if (idx >= n_ch_tot) return;
            int j, g, n_h, n_dc, c_base, dc_base;
            {t} k;
            if (idx < ns_ch) {{
                j = idx; g = ns_fin + j;
                n_h = ns_h; n_dc = ns_dc; c_base = 0; dc_base = 0;
                k = du_ch[j];
            }} else if (idx < 2 * ns_ch) {{
                j = idx - ns_ch; g = ns + ns_fin + j;
                n_h = ns_h; n_dc = ns_dc; c_base = ns_c; dc_base = ns_dc;
                k = dv_ch[j];
            }} else if (idx < 2 * ns_ch + np_ch) {{
                j = idx - 2 * ns_ch; g = 2 * ns + np_fin + j;
                n_h = np_h; n_dc = np_dc; c_base = 2 * ns_c; dc_base = 2 * ns_dc;
                k = dp_ch[j];
            }} else {{
                j = idx - 2 * ns_ch - np_ch; g = 2 * ns + np_ + np_fin + j;
                n_h = np_h; n_dc = np_dc; c_base = 2 * ns_c + np_c; dc_base = 2 * ns_dc + np_dc;
                k = dw_ch[j];
            }}
            if (stage_idx < 3) {{
                z_stage[g] = z[g] + h * k;
            }}
            if (j >= n_h) {{
                int cj = j - n_h;
                int ci = c_base + cj;
                if (stage_idx == 0) {{
                    z_c_total[ci] = k;
                }} else if (stage_idx < 3) {{
                    z_c_total[ci] += ({t})2.0 * k;
                }} else {{
                    z[g] += dt_sixth * (z_c_total[ci] + k);
                }}
                if (cj < n_dc) {{
                    long long n_dc_tot = (long long)(2 * ns_dc + 2 * np_dc);
                    dc_k[(long long)stage_idx * n_dc_tot + (long long)(dc_base + cj)] = k;
                }}
            }}
        }}

        __global__ void wavesim_lts_collar_poly_{suf}(
            const {t}* __restrict__ dc_k,
            {t}* __restrict__ dc_c1,
            {t}* __restrict__ dc_c2,
            {t}* __restrict__ dc_c3,
            int n_dc_tot
        ) {{
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            if (i >= n_dc_tot) return;
            long long n = (long long)n_dc_tot;
            {t} k0 = dc_k[i];
            {t} k1 = dc_k[n + i];
            {t} k2 = dc_k[2 * n + i];
            {t} k3 = dc_k[3 * n + i];
            dc_c1[i] = k0;
            dc_c2[i] = ({t})(-3.0) * k0 + ({t})2.0 * (k1 + k2) - k3;
            dc_c3[i] = ({t})2.0 * (k0 - k1 - k2 + k3);
        }}

        __global__ void wavesim_lts_collar_deriv_{suf}(
            const {t}* __restrict__ dc_c1,
            const {t}* __restrict__ dc_c2,
            const {t}* __restrict__ dc_c3,
            {t}* __restrict__ z_f_deriv,
            {t} s_frac,
            int ns_f, int ns_dc, int ns_fdc, int np_f, int np_dc, int np_fdc
        ) {{
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            int n_dc_tot = 2 * ns_dc + 2 * np_dc;
            if (i >= n_dc_tot) return;
            {t} val = dc_c1[i] + s_frac * (dc_c2[i] + s_frac * dc_c3[i]);
            int dst;
            if (i < ns_dc) {{
                dst = ns_f + i;
            }} else if (i < 2 * ns_dc) {{
                dst = ns_fdc + ns_f + (i - ns_dc);
            }} else if (i < 2 * ns_dc + np_dc) {{
                dst = 2 * ns_fdc + np_f + (i - 2 * ns_dc);
            }} else {{
                dst = 2 * ns_fdc + np_fdc + np_f + (i - 2 * ns_dc - np_dc);
            }}
            z_f_deriv[dst] = val;
        }}

        __global__ void wavesim_lts_scatter_f_{suf}(
            const {t}* __restrict__ z_f,
            {t}* __restrict__ z,
            int ns, int np_, int ns_f, int ns_fdc, int np_f, int np_fdc
        ) {{
            int i = blockDim.x * blockIdx.x + threadIdx.x;
            int n_f_only = 2 * ns_f + 2 * np_f;
            if (i >= n_f_only) return;
            int src, dst;
            if (i < ns_f) {{
                src = i; dst = i;
            }} else if (i < 2 * ns_f) {{
                int j = i - ns_f;
                src = ns_fdc + j; dst = ns + j;
            }} else if (i < 2 * ns_f + np_f) {{
                int j = i - 2 * ns_f;
                src = 2 * ns_fdc + j; dst = 2 * ns + j;
            }} else {{
                int j = i - 2 * ns_f - np_f;
                src = 2 * ns_fdc + np_fdc + j; dst = 2 * ns + np_ + j;
            }}
            z[dst] = z_f[src];
        }}

        __global__ void wavesim_lts_bump_{suf}(
            int* __restrict__ d_step,
            int* __restrict__ d_fstep,
            int* __restrict__ d_row,
            int delta_c, int delta_f, int delta_rows
        ) {{
            if (blockIdx.x == 0 && threadIdx.x == 0) {{
                d_step[0] += delta_c;
                d_fstep[0] += delta_f;
                d_row[0] += delta_rows;
            }}
        }}
        }}
        """
        mod = cp.RawModule(code=code, options=("--std=c++11",))
        cached = {
            "prep": mod.get_function(f"wavesim_lts_prep_{suf}"),
            "coarse_rk4": mod.get_function(f"wavesim_lts_coarse_rk4_{suf}"),
            "collar_poly": mod.get_function(f"wavesim_lts_collar_poly_{suf}"),
            "collar_deriv": mod.get_function(f"wavesim_lts_collar_deriv_{suf}"),
            "scatter_f": mod.get_function(f"wavesim_lts_scatter_f_{suf}"),
            "bump": mod.get_function(f"wavesim_lts_bump_{suf}"),
        }
        self._lts_kernels = cached
        return cached

    def force_balance(self, out: Any, f: float, load: Any, r: Any, inv_mass: Any) -> None:
        if f == 0.0:
            self._force_balance_zero_kernel(r, inv_mass, out)
        else:
            self._force_balance_kernel(self.dtype.type(f), load, r, inv_mass, out)


def resolve_precision(precision: str) -> np.dtype:
    """Map ``'double'``/``'single'`` to a NumPy dtype."""
    p = str(precision).lower()
    if p not in ("double", "single"):
        raise ValueError(f"precision must be 'double' or 'single', got '{precision}'")
    return np.dtype(np.float32 if p == "single" else np.float64)


def make_backend(
    device_info: DeviceInfo,
    precision: str = "double",
    log_func: Callable[[str], None] | None = None,
) -> _NumpyLikeBackend:
    """Instantiate the array backend for a resolved device."""
    dtype = resolve_precision(precision)
    if device_info.backend == "cupy":
        dev_id = int(device_info.device.split(":")[1]) if ":" in device_info.device else 0
        return _CupyBackend(dtype, dev_id)
    if device_info.backend == "scipy":
        return _NumpyLikeBackend(dtype)
    raise ValueError(f"Unknown backend '{device_info.backend}'")


# ---------------------------------------------------------------------------
# Pure Elastic Explicit CSR RK4 Integrator
# ---------------------------------------------------------------------------
def _as_csr(matrix: CsrLike, n_cols: int, *, n_rows: int | None = None) -> sp.csr_matrix:
    if isinstance(matrix, tuple):
        indptr, indices, data = matrix
        for name, values in (("indptr", indptr), ("indices", indices)):
            values = np.asarray(values)
            if values.ndim != 1 or values.dtype.kind not in "iu":
                raise ValueError(f"CSR {name} must be a one-dimensional integer array")
        inferred_rows = len(indptr) - 1 if n_rows is None else n_rows
        if inferred_rows < 0:
            raise ValueError("CSR indptr must contain at least one element")
        matrix = sp.csr_matrix((data, indices, indptr), shape=(inferred_rows, n_cols))
    else:
        matrix = sp.csr_matrix(matrix, copy=True)
    matrix.check_format(full_check=True)
    if np.iscomplexobj(matrix.data) or not np.isfinite(matrix.data).all():
        raise ValueError("CSR coefficients must be real and finite")
    return matrix


def _integer_parameter(value: int, name: str, minimum: int) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or value < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


@dataclass(frozen=True)
class ExplicitRK4Result:
    """Output of :func:`integrate_explicit_rk4`."""

    times: np.ndarray
    sensor_data_x: np.ndarray
    sensor_data_y: np.ndarray
    loop_seconds: float


def integrate_explicit_rk4(
    stiffness: CsrLike,
    damping: CsrLike,
    inv_mass: np.ndarray,
    load_shape: np.ndarray,
    sensor_matrix: sp.spmatrix | sp.sparray,
    dt: float,
    n_steps: int,
    source: Callable[[float], float],
    backend: _NumpyLikeBackend,
    save_every: int = 1,
    snapshot_callback: SnapshotCallback | None = None,
    report_interval: int = 0,
    log_func: Callable[[str], None] | None = None,
    history_chunk_bytes: int = DEFAULT_HISTORY_CHUNK_BYTES,
    sample_every: int = 1,
    history_callback: Callable[[np.ndarray, np.ndarray], None] | None = None,
    retain_history: bool = True,
    vtk_writer: Any | None = None,
    solid_grid_shape: tuple[int, int] | None = None,
) -> ExplicitRK4Result:
    """Integrate ``M_L ü + C u̇ + K u = s(t) f`` from rest with classical RK4."""
    n_steps = _integer_parameter(n_steps, "n_steps", 1)
    if not isinstance(retain_history, bool) or (not retain_history and history_callback is None):
        raise ValueError("retain_history=False requires a history_callback")
    sample_every = _integer_parameter(sample_every, "sample_every", 1)
    save_every = _integer_parameter(save_every, "save_every", 1)
    report_interval = _integer_parameter(report_interval, "report_interval", 0)
    history_chunk_bytes = _integer_parameter(history_chunk_bytes, "history_chunk_bytes", 1)
    if isinstance(dt, (bool, np.bool_)) or not np.isscalar(dt) or not (np.isfinite(dt) and dt > 0):
        raise ValueError("dt must be finite and positive")
    inv_mass, load_shape = np.asarray(inv_mass), np.asarray(load_shape)
    for name, vector in (("inv_mass", inv_mass), ("load_shape", load_shape)):
        if (
            vector.ndim != 1
            or vector.size == 0
            or np.iscomplexobj(vector)
            or not np.isfinite(vector).all()
        ):
            raise ValueError(f"{name} must be a nonempty, finite real vector")
    if np.any(inv_mass <= 0):
        raise ValueError("inv_mass must be strictly positive")
    log = log_func or (lambda _msg: None)
    n = len(inv_mass)
    K = _as_csr(stiffness, n, n_rows=n)
    C = _as_csr(damping, n, n_rows=n)
    S = _as_csr(sensor_matrix, n)
    if K.shape != (n, n) or C.shape != (n, n) or len(load_shape) != n or S.shape[1] != n:
        raise ValueError("Inconsistent operator dimensions")
    n_rows = S.shape[0]
    if n_rows % 2:
        raise ValueError("sensor_matrix must have paired x/y rows")
    n_sensors = n_rows // 2
    stacked = sp.hstack([K, C], format="csr")
    stacked.eliminate_zeros()
    stacked_nnz = stacked.nnz

    n_samples = n_steps // sample_every + 1
    times = np.arange(n_samples, dtype=np.float64) * (sample_every * dt)
    host_hist = np.zeros((n_samples if retain_history else 0, n_rows), dtype=backend.dtype)
    check_every = report_interval if report_interval > 0 else max(n_steps // 20, 1)
    h2 = 0.5 * dt

    with backend.context():
        t_setup = pytime.perf_counter()
        A = backend.csr(stacked)
        S_dev = backend.csr(S) if n_rows else None
        del K, C, S, stacked
        inv_m = backend.from_host(inv_mass)
        load = backend.from_host(load_shape)
        if not (
            backend.all_finite(A.data)
            and backend.all_finite(inv_m)
            and backend.all_finite(load)
            and (S_dev is None or backend.all_finite(S_dev.data))
            and bool((inv_m > 0).all())
        ):
            raise ValueError(
                "Operators or inverse mass overflow/underflow the requested floating-point precision"
            )

        z = backend.zeros(2 * n)
        zt = backend.zeros(2 * n)
        acc = backend.zeros(2 * n)
        scratch = backend.zeros(2 * n) if getattr(backend, "needs_scratch", True) else None
        a = backend.zeros(n)
        u, v = z[:n], z[n:]
        ut, vt = zt[:n], zt[n:]
        du, dv = acc[:n], acc[n:]
        u_scr = scratch[:n] if scratch is not None else None
        a_scr = scratch[n:] if scratch is not None else None

        sample_bytes = n_rows * backend.dtype.itemsize if n_rows else times.dtype.itemsize
        chunk_rows = int(min(n_samples - 1 or 1, max(1, history_chunk_bytes // sample_bytes)))
        ring = backend.zeros((chunk_rows, n_rows)) if n_rows else None
        backend.synchronize()
        log(
            f"  [{backend.name}] {backend.dtype.name} | DOFs: {n:,} | operator nnz: "
            f"{stacked_nnz:,} | sensors: {n_sensors} | setup "
            f"{(pytime.perf_counter() - t_setup) * 1e3:.1f} ms"
        )

        def acceleration(state: Any, force_scale: float) -> None:
            r = backend.spmv(A, state)
            backend.force_balance(a, force_scale, load, r, inv_m)

        def flush(last_row: int, count: int) -> None:
            if count:
                first = last_row - count + 1
                values = (
                    backend.to_host(ring[:count])
                    if ring is not None
                    else np.empty((count, 0), dtype=backend.dtype)
                )
                if retain_history:
                    host_hist[first : last_row + 1] = values
                if history_callback is not None:
                    history_callback(times[first : last_row + 1].copy(), values)

        def emit_vtk(step_idx: int, t_snap: float) -> None:
            if vtk_writer is None or solid_grid_shape is None:
                return
            u_h = backend.to_host(u)
            v_h = backend.to_host(v)
            ny_s, nx_s = solid_grid_shape
            vtk_writer.write_step(
                step_idx,
                t_snap,
                u1=u_h[0::2].reshape(ny_s, nx_s),
                u2=u_h[1::2].reshape(ny_s, nx_s),
                v1=v_h[0::2].reshape(ny_s, nx_s),
                v2=v_h[1::2].reshape(ny_s, nx_s),
            )

        if history_callback is not None:
            history_callback(times[:1].copy(), np.zeros((1, n_rows), dtype=backend.dtype))
        if snapshot_callback is not None:
            snapshot_callback(0, 0.0, backend.to_host(u))
        emit_vtk(0, 0.0)

        t_loop = pytime.perf_counter()
        pending = 0
        row = 0
        for step in range(n_steps):
            t = step * dt
            s0 = float(source(t))
            s_mid = float(source(t + h2))
            s1 = float(source(t + dt))
            # Stage 1
            acceleration(z, s0)
            du[...] = v
            dv[...] = a
            # Stage 2
            backend.axpy(ut, u, h2, v)
            backend.axpy(vt, v, h2, a)
            acceleration(zt, s_mid)
            backend.add_scaled(du, 2.0, vt, u_scr)
            backend.add_scaled(dv, 2.0, a, a_scr)
            # Stage 3
            backend.axpy(ut, u, h2, vt)
            backend.axpy(vt, v, h2, a)
            acceleration(zt, s_mid)
            backend.add_scaled(du, 2.0, vt, u_scr)
            backend.add_scaled(dv, 2.0, a, a_scr)
            # Stage 4
            backend.axpy(ut, u, dt, vt)
            backend.axpy(vt, v, dt, a)
            acceleration(zt, s1)
            backend.add_inplace(du, vt)
            backend.add_inplace(dv, a)
            backend.add_scaled(z, dt / 6.0, acc, scratch)

            if (step + 1) % sample_every == 0:
                if ring is not None:
                    ring[pending] = backend.spmv(S_dev, u)
                pending += 1
                row += 1
                if pending == chunk_rows:
                    flush(row, pending)
                    pending = 0

            completed = step + 1
            if (snapshot_callback is not None or vtk_writer is not None) and (
                completed % save_every == 0 or completed == n_steps
            ):
                if snapshot_callback is not None:
                    snapshot_callback(completed, completed * dt, backend.to_host(u))
                emit_vtk(completed, completed * dt)

            if (step + 1) % check_every == 0 or step + 1 == n_steps:
                if not backend.all_finite(z):
                    raise FloatingPointError(
                        f"Non-finite state at step {step + 1}/{n_steps} (t = {t + dt:.3e} s); "
                        "reduce dt/CFL or check material and damping parameters."
                    )
                if report_interval > 0:
                    elapsed = pytime.perf_counter() - t_loop
                    rate = (step + 1) / max(elapsed, 1e-12)
                    log(
                        f"  [{100.0 * (step + 1) / n_steps:5.1f}%]  step {step + 1}/{n_steps} | "
                        f"{rate:8.1f} steps/s | elapsed {elapsed:6.1f} s | "
                        f"ETA {(n_steps - step - 1) / rate:6.1f} s"
                    )
        flush(row, pending)
        backend.synchronize()
        loop_seconds = pytime.perf_counter() - t_loop

    log(
        f"  [{backend.name}] RK4 loop complete: {loop_seconds:.2f} s "
        f"({n_steps / max(loop_seconds, 1e-12):.1f} steps/s)"
    )
    return ExplicitRK4Result(
        times=times,
        sensor_data_x=np.ascontiguousarray(host_hist[:, 0::2]),
        sensor_data_y=np.ascontiguousarray(host_hist[:, 1::2]),
        loop_seconds=loop_seconds,
    )


def solve_explicit_rk4_device(
    K_csr: CsrLike,
    C_csr: CsrLike,
    M_inv_np: np.ndarray,
    f_spatial_np: np.ndarray,
    sensor_mat_csr: sp.spmatrix | sp.sparray,
    dt: float,
    Nsteps: int,
    source_func: Callable[[float], float],
    device_info: DeviceInfo,
    precision: str = "double",
    save_freq: int = 1,
    snapshot_callback: SnapshotCallback | None = None,
    report_interval: int = 0,
    log_func: Callable[[str], None] | None = None,
    sample_every: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the explicit RK4 engine on ``device_info``; return ``(times, u_x, u_y)``."""
    backend = make_backend(device_info, precision, log_func)
    result = integrate_explicit_rk4(
        K_csr,
        C_csr,
        M_inv_np,
        f_spatial_np,
        sensor_mat_csr,
        dt=dt,
        n_steps=Nsteps,
        source=source_func,
        backend=backend,
        save_every=save_freq,
        snapshot_callback=snapshot_callback,
        report_interval=report_interval,
        log_func=log_func,
        sample_every=sample_every,
    )
    return result.times, result.sensor_data_x, result.sensor_data_y


# ---------------------------------------------------------------------------
# Coupled / Field-Aware Explicit CSR RK4 Integrator (Pure SciPy / CuPy)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CoupledExplicitRK4Result:
    """Output of :func:`integrate_coupled_explicit_rk4`."""

    times: np.ndarray
    histories: list[np.ndarray]
    fluid_energy: np.ndarray
    loop_seconds: float
    used_cuda_graphs: bool = False


def integrate_coupled_explicit_rk4(
    ops: SparseWaveOperators,
    dt: float,
    n_steps: int,
    backend: _NumpyLikeBackend,
    *,
    sample_every: int = 1,
    save_every: int = 1,
    record_energy: bool = True,
    history_store: HistoryStore | None = None,
    vtk_writer: Any | None = None,
    report_interval: int = 0,
    log_func: Callable[[str], None] | None = None,
    history_chunk_bytes: int = DEFAULT_HISTORY_CHUNK_BYTES,
    cuda_graphs: bool = True,
) -> CoupledExplicitRK4Result:
    """Mass-normalized explicit RK4 on :class:`SparseWaveOperators` (CPU SciPy or CUDA CuPy).

    Handles pure solid, pure fluid, and coupled fluid-solid models with all 4
    source kinds, all 4 sensor observables, consistent fluid energy, and
    optional native VTK snapshots.
    """
    from wavesimfem.matrix_free.model import _precompute_source_table

    n_steps = _integer_parameter(n_steps, "n_steps", 1)
    sample_every = _integer_parameter(sample_every, "sample_every", 1)
    save_every = _integer_parameter(save_every, "save_every", 1)
    report_interval = _integer_parameter(report_interval, "report_interval", 0)
    history_chunk_bytes = _integer_parameter(history_chunk_bytes, "history_chunk_bytes", 1)
    if isinstance(dt, (bool, np.bool_)) or not np.isscalar(dt) or not (np.isfinite(dt) and dt > 0):
        raise ValueError("dt must be finite and positive")

    m = ops.model
    dim = int(getattr(m, "dim", m.cfg.get("dimension", 2)))
    ns, np_ = ops.n_solid_dofs, ops.n_fluid_dofs
    if ns > 0 and (not np.isfinite(ops.M_s_lump).all() or np.any(np.asarray(ops.M_s_lump) <= 0.0)):
        raise ValueError("M_s_lump must be finite and strictly positive")
    if np_ > 0 and (not np.isfinite(ops.M_p_lump).all() or np.any(np.asarray(ops.M_p_lump) <= 0.0)):
        raise ValueError("M_p_lump must be finite and strictly positive")
    n_total = 2 * ns + 2 * np_
    n_samples = n_steps // sample_every + 1
    times = np.arange(n_samples, dtype=np.float64) * (sample_every * dt)
    ncomp = 1 if m.observable == "pressure" else dim
    n_sensors = len(m.sensor_x)
    alloc = history_store.zeros if history_store is not None else np.zeros
    histories = [alloc((n_samples, n_sensors), dtype=backend.dtype) for _ in range(ncomp)]
    fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

    src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
        m.cfg, dt, n_steps, field_layout=bool(m.field_layout), n_stages=4
    )
    inv_sqrt_ms = 1.0 / np.sqrt(ops.M_s_lump) if ns > 0 else np.empty(0, dtype=np.float64)
    inv_sqrt_mp = 1.0 / np.sqrt(ops.M_p_lump) if np_ > 0 else np.empty(0, dtype=np.float64)

    def _norm_csr(mat: sp.csr_matrix, left: np.ndarray, right: np.ndarray) -> sp.csr_matrix:
        if mat.shape[0] == 0 or mat.shape[1] == 0 or mat.nnz == 0:
            return sp.csr_matrix(mat.shape, dtype=np.float64)
        out = mat.copy()
        rows = np.repeat(np.arange(out.shape[0], dtype=np.intp), np.diff(out.indptr))
        out.data *= left[rows] * right[out.indices]
        out.eliminate_zeros()
        return out

    ks_h = _norm_csr(ops.K_s, inv_sqrt_ms, inv_sqrt_ms)
    ds_h = _norm_csr(ops.D_s, inv_sqrt_ms, inv_sqrt_ms)
    kp_h = _norm_csr(ops.K_p, inv_sqrt_mp, inv_sqrt_mp)
    dp_h = _norm_csr(ops.D_p, inv_sqrt_mp, inv_sqrt_mp)
    c_h = _norm_csr(ops.C, inv_sqrt_ms, inv_sqrt_mp)

    # Sensor operator acting on the mass-normalized state vector
    obs = m.observable
    s_pres_h: np.ndarray | None = None
    if obs in ("displacement", "velocity"):
        S_base = ops.S_disp if obs == "displacement" else ops.S_vel
        assert S_base is not None
        s_host = (S_base @ sp.diags(inv_sqrt_ms, shape=(ns, ns))).tocsr()
    elif obs == "pressure":
        assert ops.S_pres is not None
        s_host = (ops.S_pres @ sp.diags(inv_sqrt_mp, shape=(np_, np_))).tocsr()
        s_pres_h = ops.sens_pres_val
    else:
        # Interleave S_pvel_{x,y[,z]} rows -> (dim * n_sensors, np_)
        assert ops.S_pvel_x is not None and ops.S_pvel_y is not None
        pvel_mats = [ops.S_pvel_x, ops.S_pvel_y]
        if dim == 3:
            assert ops.S_pvel_z is not None
            pvel_mats.append(ops.S_pvel_z)
        coo_parts = [(pm @ sp.diags(inv_sqrt_mp, shape=(np_, np_))).tocoo() for pm in pvel_mats]
        s_host = sp.coo_matrix(
            (
                np.concatenate([p.data for p in coo_parts]),
                (
                    np.concatenate([dim * p.row + c for c, p in enumerate(coo_parts)]),
                    np.concatenate([p.col for p in coo_parts]),
                ),
            ),
            shape=(dim * n_sensors, np_),
        ).tocsr()
        if ops.sens_pres_grad_x is not None and ops.sens_pres_grad_y is not None:
            s_pres_h = np.empty(dim * n_sensors, dtype=np.float64)
            s_pres_h[0::dim] = ops.sens_pres_grad_x
            s_pres_h[1::dim] = ops.sens_pres_grad_y
            if dim == 3 and ops.sens_pres_grad_z is not None:
                s_pres_h[2::dim] = ops.sens_pres_grad_z
    s_host.eliminate_zeros()
    n_sensor_rows = s_host.shape[0]

    # Consistent fluid energy operators in mass-normalized coordinates
    want_energy = bool(record_energy and m.Ny_f > 0)
    mp_norm_h = _norm_csr(ops.M_p, inv_sqrt_mp, inv_sqrt_mp) if (want_energy and np_ > 0) else None
    kp_norm_h = kp_h if (want_energy and np_ > 0) else None
    m_cross_h: np.ndarray | None = None
    k_cross_h: np.ndarray | None = None
    m_dd = 0.0
    k_dd = 0.0
    if want_energy and ops.pres_vec is not None:
        d_e = ops.pres_vec
        md = ops.M_p_full @ d_e
        kd = ops.K_p_full @ d_e
        m_dd = float(np.dot(d_e, md))
        k_dd = float(np.dot(d_e, kd))
        if np_ > 0:
            mc = md[ops.free_p_idx] * inv_sqrt_mp
            kc = kd[ops.free_p_idx] * inv_sqrt_mp
            if np.any(mc != 0.0):
                m_cross_h = mc
            if np.any(kc != 0.0):
                k_cross_h = kc

    # Lumped-mass forcing vectors (no M_{p,fD} term since GLL mass lumping is diagonal)
    fs_norm_h = (ops.F_s_vec * inv_sqrt_ms) if (ops.F_s_vec is not None and ns > 0) else None
    fp0_norm_h = (ops.F_p0_vec * inv_sqrt_mp) if (ops.F_p0_vec is not None and np_ > 0) else None
    fpd_norm_h = (
        (ops.F_p_dp_vec * inv_sqrt_mp) if (ops.F_p_dp_vec is not None and np_ > 0) else None
    )

    with backend.context():
        xp = backend.xp
        dt_scalar = backend.dtype.type

        def _upload_csr(mat: sp.csr_matrix) -> Any:
            dev_m = backend.csr(mat)
            if dev_m.nnz > 0 and not backend.all_finite(dev_m.data):
                raise ValueError("Operator exceeds the requested floating-point precision")
            return dev_m

        def _upload_vec(vec: np.ndarray | None) -> Any:
            if vec is None:
                return None
            dev_v = backend.from_host(vec)
            if not backend.all_finite(dev_v):
                raise ValueError("Vector exceeds the requested floating-point precision")
            return dev_v

        if ns > 0:
            solid_blocks = [ks_h, ds_h] + ([c_h] if np_ > 0 else [])
            solid_h = sp.hstack(solid_blocks, format="csr")
            solid_h.eliminate_zeros()
            solid_op = _upload_csr(solid_h)
        else:
            solid_op = None

        if np_ > 0:
            pressure_h = sp.hstack([kp_h, dp_h], format="csr")
            pressure_h.eliminate_zeros()
            pressure_op = _upload_csr(pressure_h)
        else:
            pressure_op = None

        coupling_t = _upload_csr(c_h.T.tocsr()) if (ns > 0 and np_ > 0 and c_h.nnz > 0) else None
        sensor_op = _upload_csr(s_host) if n_sensor_rows > 0 else None
        s_pres_dev = _upload_vec(s_pres_h)
        sensor_scratch = (
            backend.zeros(n_sensor_rows)
            if (s_pres_dev is not None and getattr(backend, "needs_scratch", True))
            else None
        )

        fs_dev = _upload_vec(fs_norm_h)
        fp0_dev = _upload_vec(fp0_norm_h)
        fpd_dev = _upload_vec(fpd_norm_h)

        mp_op = _upload_csr(mp_norm_h) if mp_norm_h is not None else None
        kp_op = _upload_csr(kp_norm_h) if kp_norm_h is not None else None
        m_cross_dev = _upload_vec(m_cross_h)
        k_cross_dev = _upload_vec(k_cross_h)

        z = backend.zeros(n_total)
        z_stage = backend.zeros(n_total)
        z_total = backend.zeros(n_total)
        z_deriv = backend.zeros(n_total)
        z_scratch = backend.zeros(n_total) if getattr(backend, "needs_scratch", True) else None
        need_p_int = bool(np_ > 0 and (obs == "particle_velocity" or want_energy))
        p_int = backend.zeros(np_) if need_p_int else None
        p_int_total = backend.zeros(np_) if need_p_int else None

        du_d = z_deriv[:ns]
        dv_d = z_deriv[ns : 2 * ns]
        dp_d = z_deriv[2 * ns : 2 * ns + np_]
        dpdot_d = z_deriv[2 * ns + np_ :]
        scr_p = z_scratch[2 * ns : 2 * ns + np_] if z_scratch is not None else None

        if obs == "displacement":
            sens_state = z[:ns]
        elif obs == "velocity":
            sens_state = z[ns : 2 * ns]
        elif obs == "pressure":
            sens_state = z[2 * ns : 2 * ns + np_]
        else:
            sens_state = p_int if p_int is not None else backend.zeros(0)

        energy_cols = 2 if want_energy else 0
        sample_bytes = max(1, (n_sensor_rows + energy_cols) * backend.dtype.itemsize)
        chunk_rows = int(min(max(1, n_samples - 1), max(1, history_chunk_bytes // sample_bytes)))
        ring = backend.zeros((chunk_rows, n_sensor_rows)) if n_sensor_rows > 0 else None
        e_ring = backend.zeros((chunk_rows, 2)) if want_energy else None
        e_dd_buf = (
            np.zeros((chunk_rows, 2), dtype=np.float64)
            if (want_energy and (m_dd != 0.0 or k_dd != 0.0))
            else None
        )

        def _accel(state_z: Any, s_row: np.ndarray, out_au: Any, out_ap: Any) -> None:
            c0 = float(s_row[0])
            c2 = float(s_row[1]) if len(s_row) > 1 else 0.0
            if ns > 0:
                res_s = backend.spmv(solid_op, state_z[: 2 * ns + np_])
                if fs_dev is not None and c0 != 0.0:
                    xp.multiply(fs_dev, dt_scalar(c0), out=out_au)
                    out_au -= res_s
                else:
                    xp.negative(res_s, out=out_au)
            if np_ > 0:
                res_p = backend.spmv(pressure_op, state_z[2 * ns :])
                has_fp = False
                if fp0_dev is not None and c0 != 0.0:
                    xp.multiply(fp0_dev, dt_scalar(c0), out=out_ap)
                    has_fp = True
                if fpd_dev is not None and c2 != 0.0:
                    if not has_fp:
                        xp.multiply(fpd_dev, dt_scalar(c2), out=out_ap)
                        has_fp = True
                    else:
                        backend.add_scaled(out_ap, c2, fpd_dev, scr_p)
                if has_fp:
                    out_ap -= res_p
                else:
                    xp.negative(res_p, out=out_ap)
                if coupling_t is not None:
                    out_ap += backend.spmv(coupling_t, out_au)

        pending = 0
        write_cursor = 1

        def _flush() -> None:
            nonlocal pending, write_cursor
            if pending == 0:
                return
            count = pending
            end = write_cursor + count
            if ring is not None:
                vals = backend.to_host(ring[:count])
                if ncomp == 1:
                    histories[0][write_cursor:end] = vals
                else:
                    for c_i in range(ncomp):
                        histories[c_i][write_cursor:end] = vals[:, c_i::ncomp]
            if e_ring is not None:
                en = backend.to_host(e_ring[:count]).astype(np.float64, copy=False)
                if e_dd_buf is not None:
                    en = en + e_dd_buf[:count]
                fluid_energy[write_cursor:end] = en
            write_cursor = end
            pending = 0

        def _record_sample(gk: float, Ik: float, *, into_row0: bool = False) -> None:
            nonlocal pending
            if sensor_op is not None:
                sample = (
                    backend.spmv(sensor_op, sens_state)
                    if sensor_op.nnz > 0
                    else backend.zeros(n_sensor_rows)
                )
                pres_scale = (
                    gk if obs == "pressure" else (Ik if obs == "particle_velocity" else 0.0)
                )
                if s_pres_dev is not None and pres_scale != 0.0:
                    backend.add_scaled(sample, pres_scale, s_pres_dev, sensor_scratch)
                if into_row0:
                    vh = backend.to_host(sample)
                    if ncomp == 1:
                        histories[0][0] = vh
                    else:
                        for c_i in range(ncomp):
                            histories[c_i][0] = vh[c_i::ncomp]
                else:
                    assert ring is not None
                    ring[pending] = sample

            if want_energy:
                if mp_op is not None and kp_op is not None:
                    p_dev = z[2 * ns : 2 * ns + np_]
                    ep = dt_scalar(0.5) * xp.dot(p_dev, backend.spmv(mp_op, p_dev))
                    ek = dt_scalar(0.5) * xp.dot(p_int, backend.spmv(kp_op, p_int))
                    if m_cross_dev is not None and gk != 0.0:
                        ep = ep + dt_scalar(gk) * xp.dot(m_cross_dev, p_dev)
                    if k_cross_dev is not None and Ik != 0.0:
                        ek = ek + dt_scalar(Ik) * xp.dot(k_cross_dev, p_int)
                else:
                    ep = dt_scalar(0.0)
                    ek = dt_scalar(0.0)
                if into_row0:
                    fluid_energy[0, 0] = float(backend.to_host(ep)) + 0.5 * gk * gk * m_dd
                    fluid_energy[0, 1] = float(backend.to_host(ek)) + 0.5 * Ik * Ik * k_dd
                else:
                    assert e_ring is not None
                    e_ring[pending, 0] = ep
                    e_ring[pending, 1] = ek
                    if e_dd_buf is not None:
                        e_dd_buf[pending, 0] = 0.5 * gk * gk * m_dd
                        e_dd_buf[pending, 1] = 0.5 * Ik * Ik * k_dd

            if not into_row0:
                pending += 1
                if pending == chunk_rows:
                    _flush()

        def _emit_vtk(step_idx: int, gk: float) -> None:
            if vtk_writer is None:
                return
            is_unstruct = bool(getattr(m, "is_unstructured", False))
            u1_h = u2_h = u3_h = v1_h = v2_h = v3_h = p_h = None
            if ns > 0:
                u_ph = backend.to_host(z[:ns]).astype(np.float64, copy=False) * inv_sqrt_ms
                v_ph = backend.to_host(z[ns : 2 * ns]).astype(np.float64, copy=False) * inv_sqrt_ms
                if is_unstruct or hasattr(m, "free_s_idx"):
                    n_all_s = int(getattr(m, "n_solid_all_dofs", ns))
                    u_full = np.zeros(n_all_s, dtype=np.float64)
                    v_full = np.zeros(n_all_s, dtype=np.float64)
                    u_full[m.free_s_idx] = u_ph
                    v_full[m.free_s_idx] = v_ph
                else:
                    u_full, v_full = u_ph, v_ph
                if is_unstruct:
                    u1_h, u2_h = u_full[0::dim], u_full[1::dim]
                    v1_h, v2_h = v_full[0::dim], v_full[1::dim]
                    if dim == 3:
                        u3_h, v3_h = u_full[2::3], v_full[2::3]
                elif dim == 3:
                    shape_s = (m.Ny_s, m.Nz, m.Nx)
                    u1_h = u_full[0::3].reshape(shape_s)
                    u2_h = u_full[1::3].reshape(shape_s)
                    u3_h = u_full[2::3].reshape(shape_s)
                    v1_h = v_full[0::3].reshape(shape_s)
                    v2_h = v_full[1::3].reshape(shape_s)
                    v3_h = v_full[2::3].reshape(shape_s)
                else:
                    u1_h = u_full[0::2].reshape(m.Ny_s, m.Nx)
                    u2_h = u_full[1::2].reshape(m.Ny_s, m.Nx)
                    v1_h = v_full[0::2].reshape(m.Ny_s, m.Nx)
                    v2_h = v_full[1::2].reshape(m.Ny_s, m.Nx)
            if m.Ny_f > 0:
                p_full = np.zeros(m.n_fluid_all_dofs, dtype=np.float64)
                if np_ > 0:
                    p_free = (
                        backend.to_host(z[2 * ns : 2 * ns + np_]).astype(np.float64, copy=False)
                        * inv_sqrt_mp
                    )
                    p_full[ops.free_p_idx] = p_free
                if ops.pres_vec is not None and gk != 0.0:
                    p_full += gk * ops.pres_vec
                if is_unstruct:
                    p_h = p_full
                elif dim == 3:
                    p_h = p_full.reshape(m.Ny_f, m.Nz, m.Nx)
                else:
                    p_h = p_full.reshape(m.Ny_f, m.Nx)
            kw: dict[str, Any] = {"u1": u1_h, "u2": u2_h, "v1": v1_h, "v2": v2_h, "p": p_h}
            if dim == 3:
                kw["u3"] = u3_h
                kw["v3"] = v3_h
            vtk_writer.write_step(step_idx, step_idx * dt, **kw)

        # Initial t = 0 recording
        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        _record_sample(g0, I0, into_row0=True)
        _emit_vtk(0, g0)

        check_every = report_interval if report_interval > 0 else max(1, n_steps // 10)
        log = log_func or (lambda _msg: None)
        used_cuda_graphs = False

        def _is_int32_csr(mat: Any) -> bool:
            if mat is None:
                return True
            return bool(mat.indptr.dtype == np.int32 and mat.indices.dtype == np.int32)

        # Multi-step zero-allocation fused CSR CUDA Graph path (eliminates launch floor)
        can_use_gpu_graph = (
            isinstance(backend, _CupyBackend)
            and bool(cuda_graphs)
            and not (want_energy and ops.pres_vec is not None)
            and _is_int32_csr(solid_op)
            and _is_int32_csr(pressure_op)
            and _is_int32_csr(coupling_t)
            and _is_int32_csr(sensor_op)
            and _is_int32_csr(mp_op)
            and _is_int32_csr(kp_op)
        )
        if can_use_gpu_graph:
            from wavesimfem.reporting import warn

            assert isinstance(backend, _CupyBackend)
            kernels = backend._csr_graph_kernels()
            threads = 256
            grid_s_sw = ((ns + 31) // 32,) if ns > 0 else (1,)
            grid_p_sw = ((np_ + 31) // 32,) if np_ > 0 else (1,)
            grid_p = ((np_ + threads - 1) // threads,) if np_ > 0 else (1,)
            grid_tot = ((n_total + threads - 1) // threads,) if n_total > 0 else (1,)
            grid_sens = ((n_sensor_rows + threads - 1) // threads,) if n_sensor_rows > 0 else (1,)

            src_cols = int(src_table.shape[2])
            d_src_table = backend.from_host(src_table.reshape(-1))
            d_step = xp.zeros(1, dtype=xp.int32)
            d_row = xp.zeros(1, dtype=xp.int32)
            dummy_vec = backend.zeros(1)
            dummy_i32 = xp.zeros(1, dtype=xp.int32)

            def _csr_args(mat: Any) -> tuple[Any, Any, Any, int]:
                if mat is None or mat.nnz == 0:
                    return dummy_i32, dummy_i32, dummy_vec, 0
                return mat.indptr, mat.indices, mat.data, 1

            s_indptr, s_indices, s_data, has_snnz = _csr_args(solid_op)
            p_indptr, p_indices, p_data, has_pnnz = _csr_args(pressure_op)
            c_indptr, c_indices, c_data, has_coup = _csr_args(coupling_t)
            sens_indptr, sens_indices, sens_data, has_sens_nnz = _csr_args(sensor_op)
            mp_indptr, mp_indices, mp_data, has_mpnnz = _csr_args(mp_op)
            kp_indptr, kp_indices, kp_data, has_kpnnz = _csr_args(kp_op)
            sens_state_arg = sens_state if sens_state.size > 0 else dummy_vec

            fs_arg = fs_dev if fs_dev is not None else dummy_vec
            fp0_arg = fp0_dev if fp0_dev is not None else dummy_vec
            fpd_arg = fpd_dev if fpd_dev is not None else dummy_vec
            s_pres_arg = s_pres_dev if s_pres_dev is not None else dummy_vec
            pres_steps_host = (
                pres_g_steps
                if obs == "pressure"
                else (pres_I_steps if obs == "particle_velocity" else None)
            )
            has_pres_sens = int(s_pres_dev is not None and pres_steps_host is not None)
            d_pres_steps = (
                backend.from_host(pres_steps_host)
                if (has_pres_sens and pres_steps_host is not None)
                else dummy_vec
            )
            dt_sixth_val = dt_scalar(dt / 6.0)
            h_vals = (dt_scalar(0.5 * dt), dt_scalar(0.5 * dt), dt_scalar(dt), dt_scalar(0.0))

            # Ensure default-stream uploads complete before launching on the non-blocking stream
            backend.synchronize()
            active_stream = xp.cuda.Stream(non_blocking=True)
            with active_stream:

                def _launch_one_step(s_off: int) -> None:
                    stage = z
                    for s_i in range(4):
                        if ns > 0:
                            kernels["solid_rhs"](
                                grid_s_sw,
                                (threads,),
                                (
                                    s_indptr,
                                    s_indices,
                                    s_data,
                                    stage[: 2 * ns + np_],
                                    stage[ns : 2 * ns],
                                    fs_arg,
                                    d_src_table,
                                    d_step,
                                    np.int32(s_off),
                                    np.int32(s_i),
                                    np.int32(src_cols),
                                    np.int32(has_snnz),
                                    np.int32(1 if fs_dev is not None else 0),
                                    du_d,
                                    dv_d,
                                    np.int32(ns),
                                ),
                            )
                        if np_ > 0:
                            kernels["fluid_rhs"](
                                grid_p_sw,
                                (threads,),
                                (
                                    p_indptr,
                                    p_indices,
                                    p_data,
                                    stage[2 * ns :],
                                    stage[2 * ns + np_ :],
                                    c_indptr,
                                    c_indices,
                                    c_data,
                                    dv_d,
                                    fp0_arg,
                                    fpd_arg,
                                    d_src_table,
                                    d_step,
                                    np.int32(s_off),
                                    np.int32(s_i),
                                    np.int32(src_cols),
                                    np.int32(has_pnnz),
                                    np.int32(has_coup),
                                    np.int32(1 if fp0_dev is not None else 0),
                                    np.int32(1 if fpd_dev is not None else 0),
                                    dp_d,
                                    dpdot_d,
                                    np.int32(np_),
                                ),
                            )
                        if need_p_int and p_int is not None and p_int_total is not None:
                            # Read stage_p BEFORE rk4_update overwrites z_stage or z
                            kernels["pint_update"](
                                grid_p,
                                (threads,),
                                (
                                    p_int,
                                    p_int_total,
                                    stage[2 * ns : 2 * ns + np_],
                                    np.int32(s_i),
                                    dt_sixth_val,
                                    np.int32(np_),
                                ),
                            )
                        kernels["rk4_update"](
                            grid_tot,
                            (threads,),
                            (
                                z,
                                z_stage,
                                z_total,
                                z_deriv,
                                np.int32(s_i),
                                h_vals[s_i],
                                dt_sixth_val,
                                np.int32(n_total),
                            ),
                        )
                        stage = z_stage

                def _launch_record(step_off: int, row_off: int) -> None:
                    if sensor_op is not None and ring is not None and n_sensor_rows > 0:
                        kernels["write_sample"](
                            grid_sens,
                            (threads,),
                            (
                                sens_indptr,
                                sens_indices,
                                sens_data,
                                sens_state_arg,
                                s_pres_arg,
                                d_pres_steps,
                                d_step,
                                d_row,
                                np.int32(step_off),
                                np.int32(row_off),
                                np.int32(has_sens_nnz),
                                np.int32(has_pres_sens),
                                ring,
                                np.int32(n_sensor_rows),
                            ),
                        )
                    if want_energy and e_ring is not None:
                        kernels["zero_energy"](
                            (1,),
                            (1,),
                            (d_row, np.int32(row_off), e_ring),
                        )
                        if (
                            mp_op is not None
                            and kp_op is not None
                            and p_int is not None
                            and np_ > 0
                        ):
                            kernels["energy_accum"](
                                grid_p_sw,
                                (threads,),
                                (
                                    mp_indptr,
                                    mp_indices,
                                    mp_data,
                                    kp_indptr,
                                    kp_indices,
                                    kp_data,
                                    z[2 * ns : 2 * ns + np_],
                                    p_int,
                                    d_row,
                                    np.int32(row_off),
                                    np.int32(has_mpnnz),
                                    np.int32(has_kpnnz),
                                    e_ring,
                                    np.int32(np_),
                                ),
                            )

                def _launch_bump(delta_steps: int, delta_rows: int) -> None:
                    kernels["bump"](
                        (1,),
                        (1,),
                        (d_step, d_row, np.int32(delta_steps), np.int32(delta_rows)),
                    )

                def _flush_gpu() -> None:
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    _flush()
                    d_row.fill(0)

                # Warm up kernels on active_stream, then reset state to zero before capture
                _launch_one_step(0)
                if n_samples > 1:
                    _launch_record(1, 0)
                _launch_bump(1, 1)
                active_stream.synchronize()
                z.fill(0)
                z_stage.fill(0)
                z_total.fill(0)
                z_deriv.fill(0)
                if p_int is not None:
                    p_int.fill(0)
                if p_int_total is not None:
                    p_int_total.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                active_stream.synchronize()

                # Capture single-sample and multi-sample CUDA Graphs (cap nodes <= 4096)
                sample_graph = None
                batch_graph = None
                batch_samples = 1
                total_rec_samples = n_samples - 1
                nodes_per_step = 4 * (
                    (1 if ns > 0 else 0) + (1 if np_ > 0 else 0) + 1 + (1 if need_p_int else 0)
                )
                nodes_per_sample = (
                    sample_every * max(1, nodes_per_step) + 2 + (2 if want_energy else 0)
                )
                if total_rec_samples > 0 and nodes_per_sample <= 4096:
                    capturing = False
                    try:
                        max_batch = max(1, 4096 // nodes_per_sample)
                        target_batch = max(
                            1,
                            min(
                                chunk_rows,
                                total_rec_samples,
                                max(1, 128 // max(1, sample_every)),
                                max_batch,
                            ),
                        )
                        active_stream.begin_capture()
                        capturing = True
                        for s_off in range(sample_every):
                            _launch_one_step(s_off)
                        _launch_record(sample_every, 0)
                        _launch_bump(sample_every, 1)
                        sample_graph = active_stream.end_capture()
                        capturing = False

                        if target_batch > 1:
                            batch_samples = target_batch
                            active_stream.begin_capture()
                            capturing = True
                            for r_off in range(batch_samples):
                                base_off = r_off * sample_every
                                for k in range(sample_every):
                                    _launch_one_step(base_off + k)
                                _launch_record(base_off + sample_every, r_off)
                            _launch_bump(batch_samples * sample_every, batch_samples)
                            batch_graph = active_stream.end_capture()
                            capturing = False
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(
                            f"CSR CUDA Graph capture unavailable ({exc}); "
                            "falling back to direct CSR CUDA launches."
                        )
                        sample_graph = None
                        batch_graph = None
                        batch_samples = 1

                next_vtk_step = save_every if vtk_writer is not None else n_steps + 1
                last_vtk_step = 0
                next_check = check_every
                samples_done = 0

                active_stream.synchronize()
                t_loop = pytime.perf_counter()

                while samples_done < total_rec_samples:
                    remaining_total = total_rec_samples - samples_done
                    remaining_ring = chunk_rows - pending
                    step_base = samples_done * sample_every
                    steps_to_vtk = next_vtk_step - step_base
                    if (
                        batch_graph is not None
                        and remaining_total >= batch_samples
                        and remaining_ring >= batch_samples
                        and (vtk_writer is None or steps_to_vtk >= batch_samples * sample_every)
                    ):
                        batch_graph.launch(stream=active_stream)
                        used_cuda_graphs = True
                        samples_done += batch_samples
                        pending += batch_samples
                    elif sample_graph is not None and (
                        vtk_writer is None or steps_to_vtk >= sample_every
                    ):
                        sample_graph.launch(stream=active_stream)
                        used_cuda_graphs = True
                        samples_done += 1
                        pending += 1
                    else:
                        for s_off in range(sample_every):
                            _launch_one_step(s_off)
                            step_cur = step_base + s_off + 1
                            if vtk_writer is not None and step_cur == next_vtk_step:
                                active_stream.synchronize()
                                gk_cur = (
                                    float(pres_g_steps[step_cur])
                                    if pres_g_steps is not None
                                    else 0.0
                                )
                                _emit_vtk(step_cur, gk_cur)
                                last_vtk_step = step_cur
                                next_vtk_step += save_every
                        _launch_record(sample_every, 0)
                        _launch_bump(sample_every, 1)
                        samples_done += 1
                        pending += 1

                    step_now = samples_done * sample_every
                    if vtk_writer is not None and step_now == next_vtk_step:
                        active_stream.synchronize()
                        gk_now = float(pres_g_steps[step_now]) if pres_g_steps is not None else 0.0
                        _emit_vtk(step_now, gk_now)
                        last_vtk_step = step_now
                        next_vtk_step += save_every
                    if pending >= chunk_rows:
                        _flush_gpu()
                    if step_now >= next_check or samples_done == total_rec_samples:
                        _flush_gpu()
                        active_stream.synchronize()
                        if not backend.all_finite(z) or (
                            p_int is not None and not backend.all_finite(p_int)
                        ):
                            raise FloatingPointError(
                                f"Non-finite coupled CSR state at step {step_now}/{n_steps}"
                            )
                        if report_interval > 0 and step_now >= next_check:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / step_now * (n_steps - step_now)
                            log(
                                f"  [{100.0 * step_now / n_steps:5.1f}%]  "
                                f"step {step_now}/{n_steps}  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                        while next_check <= step_now:
                            next_check += check_every

                tail_base = total_rec_samples * sample_every
                tail_steps = n_steps - tail_base
                for t_off in range(tail_steps):
                    _launch_one_step(t_off)
                    step_cur = tail_base + t_off + 1
                    if vtk_writer is not None and step_cur == next_vtk_step:
                        active_stream.synchronize()
                        gk_cur = float(pres_g_steps[step_cur]) if pres_g_steps is not None else 0.0
                        _emit_vtk(step_cur, gk_cur)
                        last_vtk_step = step_cur
                        next_vtk_step += save_every
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0)
                    active_stream.synchronize()
                    if not backend.all_finite(z) or (
                        p_int is not None and not backend.all_finite(p_int)
                    ):
                        raise FloatingPointError(
                            f"Non-finite coupled CSR state at step {n_steps}/{n_steps}"
                        )
                if vtk_writer is not None and last_vtk_step != n_steps:
                    active_stream.synchronize()
                    gk_end = float(pres_g_steps[n_steps]) if pres_g_steps is not None else 0.0
                    _emit_vtk(n_steps, gk_end)
                _flush_gpu()
                active_stream.synchronize()
                loop_seconds = pytime.perf_counter() - t_loop

            return CoupledExplicitRK4Result(
                times=times,
                histories=histories,
                fluid_energy=fluid_energy,
                loop_seconds=loop_seconds,
                used_cuda_graphs=used_cuda_graphs,
            )

        backend.synchronize()
        t_loop = pytime.perf_counter()

        for step_idx in range(n_steps):
            st = src_table[step_idx]
            stage = z
            for s_i, (_, weight) in enumerate(_RK4_STAGES):
                if ns > 0:
                    du_d[...] = stage[ns : 2 * ns]
                if np_ > 0:
                    dp_d[...] = stage[2 * ns + np_ :]
                _accel(stage, st[s_i], dv_d, dpdot_d)
                stage_p = stage[2 * ns : 2 * ns + np_]
                if s_i == 0:
                    z_total[...] = z_deriv
                    if p_int_total is not None:
                        p_int_total[...] = stage_p
                elif weight == 1.0:
                    backend.add_inplace(z_total, z_deriv)
                    if p_int_total is not None:
                        backend.add_inplace(p_int_total, stage_p)
                else:
                    backend.add_scaled(z_total, weight, z_deriv, z_scratch)
                    if p_int_total is not None:
                        backend.add_scaled(p_int_total, weight, stage_p, scr_p)
                if s_i < 3:
                    h = (0.5 if s_i < 2 else 1.0) * dt
                    backend.axpy(z_stage, z, h, z_deriv)
                    stage = z_stage
            backend.add_scaled(z, dt / 6.0, z_total, z_scratch)
            if p_int is not None and p_int_total is not None:
                backend.add_scaled(p_int, dt / 6.0, p_int_total, scr_p)

            step = step_idx + 1
            gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
            if step % sample_every == 0:
                _record_sample(gk, Ik)
            if vtk_writer is not None and (step % save_every == 0 or step == n_steps):
                _emit_vtk(step, gk)
            if step % check_every == 0 or step == n_steps:
                if not backend.all_finite(z) or (
                    p_int is not None and not backend.all_finite(p_int)
                ):
                    raise FloatingPointError(
                        f"Non-finite coupled CSR state at step {step}/{n_steps}"
                    )
                if report_interval > 0 and step % check_every == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_steps - step)
                    log(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps}  "
                        f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )
        _flush()
        backend.synchronize()
        loop_seconds = pytime.perf_counter() - t_loop

    return CoupledExplicitRK4Result(
        times=times,
        histories=histories,
        fluid_energy=fluid_energy,
        loop_seconds=loop_seconds,
    )


def integrate_coupled_explicit_rk4_lts(
    ops: SparseWaveOperators,
    dt_c: float,
    n_coarse: int,
    partition: LTSPartition,
    backend: _NumpyLikeBackend,
    *,
    sample_every: int = 1,
    save_every: int = 1,
    record_energy: bool = True,
    history_store: HistoryStore | None = None,
    vtk_writer: Any | None = None,
    report_interval: int = 0,
    log_func: Callable[[str], None] | None = None,
    history_chunk_bytes: int = DEFAULT_HISTORY_CHUNK_BYTES,
    cuda_graphs: bool = True,
) -> CoupledExplicitRK4Result:
    """2-level collar-only Grote-Mitkova LTS-RK4 on :class:`SparseWaveOperators` (CPU SciPy or CUDA Graph)."""
    from wavesimfem.lts import precompute_lts_source_tables

    n_coarse = _integer_parameter(n_coarse, "n_coarse", 1)
    sample_every = _integer_parameter(sample_every, "sample_every", 1)
    save_every = _integer_parameter(save_every, "save_every", 1)
    report_interval = _integer_parameter(report_interval, "report_interval", 0)
    history_chunk_bytes = _integer_parameter(history_chunk_bytes, "history_chunk_bytes", 1)
    if (
        isinstance(dt_c, (bool, np.bool_))
        or not np.isscalar(dt_c)
        or not (np.isfinite(dt_c) and dt_c > 0)
    ):
        raise ValueError("dt_c must be finite and positive")

    m = ops.model
    dim = int(getattr(m, "dim", m.cfg.get("dimension", 2)))
    ns, np_ = ops.n_solid_dofs, ops.n_fluid_dofs
    p = int(partition.p)
    dt_f = float(dt_c) / p
    perm_s, inv_perm_s = partition.perm_s, partition.inv_perm_s
    perm_p, inv_perm_p = partition.perm_p, partition.inv_perm_p
    ns_fin, ns_h, ns_dc, ns_c = (
        partition.n_s_fin,
        partition.n_s_h,
        partition.n_s_dc,
        partition.n_s_c,
    )
    ns_f, ns_ch, ns_fdc = partition.n_s_f, partition.n_s_ch, partition.n_s_fdc
    np_fin, np_h, np_dc, np_c = (
        partition.n_p_fin,
        partition.n_p_h,
        partition.n_p_dc,
        partition.n_p_c,
    )
    np_f, np_ch, np_fdc = partition.n_p_f, partition.n_p_ch, partition.n_p_fdc
    n_total = 2 * ns + 2 * np_
    n_f_total = 2 * ns_fdc + 2 * np_fdc
    n_dc_tot = 2 * ns_dc + 2 * np_dc

    n_samples = n_coarse // sample_every + 1
    times = np.arange(n_samples, dtype=np.float64) * (sample_every * dt_c)
    obs = m.observable
    ncomp = 1 if obs == "pressure" else dim
    n_sensors = len(m.sensor_x)
    alloc = history_store.zeros if history_store is not None else np.zeros
    histories = [alloc((n_samples, n_sensors), dtype=backend.dtype) for _ in range(ncomp)]
    fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

    src_coarse, src_fine, pres_g_steps, pres_I_steps = precompute_lts_source_tables(
        m.cfg, dt_c, n_coarse, p, field_layout=bool(m.field_layout)
    )

    inv_sqrt_ms = (1.0 / np.sqrt(ops.M_s_lump))[perm_s] if ns > 0 else np.empty(0, dtype=np.float64)
    inv_sqrt_mp = (
        (1.0 / np.sqrt(ops.M_p_lump))[perm_p] if np_ > 0 else np.empty(0, dtype=np.float64)
    )

    def _perm_norm(
        mat: sp.csr_matrix, pr: np.ndarray, pc: np.ndarray, left: np.ndarray, right: np.ndarray
    ) -> sp.csr_matrix:
        if mat.shape[0] == 0 or mat.shape[1] == 0 or mat.nnz == 0:
            return sp.csr_matrix(mat.shape, dtype=np.float64)
        out = mat[pr][:, pc].tocsr()
        rows = np.repeat(np.arange(out.shape[0], dtype=np.intp), np.diff(out.indptr))
        out.data = out.data * (left[rows] * right[out.indices])
        out.eliminate_zeros()
        return out

    ks_h = _perm_norm(ops.K_s, perm_s, perm_s, inv_sqrt_ms, inv_sqrt_ms)
    ds_h = _perm_norm(ops.D_s, perm_s, perm_s, inv_sqrt_ms, inv_sqrt_ms)
    kp_h = _perm_norm(ops.K_p, perm_p, perm_p, inv_sqrt_mp, inv_sqrt_mp)
    dp_h = _perm_norm(ops.D_p, perm_p, perm_p, inv_sqrt_mp, inv_sqrt_mp)
    c_h = _perm_norm(ops.C, perm_s, perm_p, inv_sqrt_ms, inv_sqrt_mp)

    # Sensor operator in permuted mass-normalized coordinates
    s_pres_h: np.ndarray | None = None
    if obs in ("displacement", "velocity"):
        S_base = ops.S_disp if obs == "displacement" else ops.S_vel
        assert S_base is not None
        s_host = (S_base[:, perm_s] @ sp.diags(inv_sqrt_ms, shape=(ns, ns))).tocsr()
    elif obs == "pressure":
        assert ops.S_pres is not None
        s_host = (ops.S_pres[:, perm_p] @ sp.diags(inv_sqrt_mp, shape=(np_, np_))).tocsr()
        s_pres_h = ops.sens_pres_val
    else:
        assert ops.S_pvel_x is not None and ops.S_pvel_y is not None
        pvel_mats = [ops.S_pvel_x, ops.S_pvel_y]
        if dim == 3:
            assert ops.S_pvel_z is not None
            pvel_mats.append(ops.S_pvel_z)
        coo_parts = [
            (pm[:, perm_p] @ sp.diags(inv_sqrt_mp, shape=(np_, np_))).tocoo() for pm in pvel_mats
        ]
        s_host = sp.coo_matrix(
            (
                np.concatenate([p.data for p in coo_parts]),
                (
                    np.concatenate([dim * p.row + c for c, p in enumerate(coo_parts)]),
                    np.concatenate([p.col for p in coo_parts]),
                ),
            ),
            shape=(dim * n_sensors, np_),
        ).tocsr()
        if ops.sens_pres_grad_x is not None and ops.sens_pres_grad_y is not None:
            s_pres_h = np.empty(dim * n_sensors, dtype=np.float64)
            s_pres_h[0::dim] = ops.sens_pres_grad_x
            s_pres_h[1::dim] = ops.sens_pres_grad_y
            if dim == 3 and ops.sens_pres_grad_z is not None:
                s_pres_h[2::dim] = ops.sens_pres_grad_z
    s_host.eliminate_zeros()
    n_sensor_rows = s_host.shape[0]

    want_energy = bool(record_energy and m.Ny_f > 0)
    mp_norm_h = (
        _perm_norm(ops.M_p, perm_p, perm_p, inv_sqrt_mp, inv_sqrt_mp)
        if (want_energy and np_ > 0)
        else None
    )
    kp_norm_h = kp_h if (want_energy and np_ > 0) else None
    m_cross_h = k_cross_h = None
    m_dd = k_dd = 0.0
    if want_energy and ops.pres_vec is not None:
        d_e = ops.pres_vec
        md = ops.M_p_full @ d_e
        kd = ops.K_p_full @ d_e
        m_dd = float(np.dot(d_e, md))
        k_dd = float(np.dot(d_e, kd))
        if np_ > 0:
            mc = md[ops.free_p_idx][perm_p] * inv_sqrt_mp
            kc = kd[ops.free_p_idx][perm_p] * inv_sqrt_mp
            if np.any(mc != 0.0):
                m_cross_h = mc
            if np.any(kc != 0.0):
                k_cross_h = kc

    fs_norm_h = (
        (ops.F_s_vec[perm_s] * inv_sqrt_ms) if (ops.F_s_vec is not None and ns > 0) else None
    )
    fp0_norm_h = (
        (ops.F_p0_vec[perm_p] * inv_sqrt_mp) if (ops.F_p0_vec is not None and np_ > 0) else None
    )
    fpd_norm_h = (
        (ops.F_p_dp_vec[perm_p] * inv_sqrt_mp) if (ops.F_p_dp_vec is not None and np_ > 0) else None
    )

    with backend.context():
        xp = backend.xp
        dt_scalar = backend.dtype.type

        def _upload_csr(mat: sp.csr_matrix) -> Any:
            dev_m = backend.csr(mat)
            if dev_m.nnz > 0 and not backend.all_finite(dev_m.data):
                raise ValueError("Operator exceeds the requested floating-point precision")
            return dev_m

        def _upload_vec(vec: np.ndarray | None) -> Any:
            if vec is None:
                return None
            dev_v = backend.from_host(vec)
            if not backend.all_finite(dev_v):
                raise ValueError("Vector exceeds the requested floating-point precision")
            return dev_v

        # Coarse (H U C) compact CSR blocks (columns index full global state)
        if ns_ch > 0:
            s_ch_blocks = [ks_h[ns_fin:, :], ds_h[ns_fin:, :]] + (
                [c_h[ns_fin:, :]] if np_ > 0 else []
            )
            solid_ch_h = sp.hstack(s_ch_blocks, format="csr")
            solid_ch_h.eliminate_zeros()
            solid_op_ch = _upload_csr(solid_ch_h)
        else:
            solid_op_ch = None

        if np_ch > 0:
            p_ch_h = sp.hstack([kp_h[np_fin:, :], dp_h[np_fin:, :]], format="csr")
            p_ch_h.eliminate_zeros()
            pressure_op_ch = _upload_csr(p_ch_h)
        else:
            pressure_op_ch = None

        c_ch_h = (
            c_h[ns_fin:, np_fin:].T.tocsr() if (ns_ch > 0 and np_ch > 0 and c_h.nnz > 0) else None
        )
        if c_ch_h is not None:
            c_ch_h.eliminate_zeros()
        coupling_t_ch = _upload_csr(c_ch_h) if (c_ch_h is not None and c_ch_h.nnz > 0) else None

        # Fine (F reading F U dC) compact CSR blocks
        if ns_f > 0:
            s_f_blocks = [ks_h[:ns_f, :ns_fdc], ds_h[:ns_f, :ns_fdc]] + (
                [c_h[:ns_f, :np_fdc]] if np_fdc > 0 else []
            )
            solid_f_h = sp.hstack(s_f_blocks, format="csr")
            solid_f_h.eliminate_zeros()
            solid_op_f = _upload_csr(solid_f_h)
        else:
            solid_op_f = None

        if np_f > 0:
            p_f_h = sp.hstack([kp_h[:np_f, :np_fdc], dp_h[:np_f, :np_fdc]], format="csr")
            p_f_h.eliminate_zeros()
            pressure_op_f = _upload_csr(p_f_h)
        else:
            pressure_op_f = None

        c_f_h = c_h[:ns_f, :np_f].T.tocsr() if (ns_f > 0 and np_f > 0 and c_h.nnz > 0) else None
        if c_f_h is not None:
            c_f_h.eliminate_zeros()
        coupling_t_f = _upload_csr(c_f_h) if (c_f_h is not None and c_f_h.nnz > 0) else None

        fs_ch_dev = (
            _upload_vec(fs_norm_h[ns_fin:]) if (fs_norm_h is not None and ns_ch > 0) else None
        )
        fp0_ch_dev = (
            _upload_vec(fp0_norm_h[np_fin:]) if (fp0_norm_h is not None and np_ch > 0) else None
        )
        fpd_ch_dev = (
            _upload_vec(fpd_norm_h[np_fin:]) if (fpd_norm_h is not None and np_ch > 0) else None
        )
        fs_f_dev = _upload_vec(fs_norm_h[:ns_f]) if (fs_norm_h is not None and ns_f > 0) else None
        fp0_f_dev = (
            _upload_vec(fp0_norm_h[:np_f]) if (fp0_norm_h is not None and np_f > 0) else None
        )
        fpd_f_dev = (
            _upload_vec(fpd_norm_h[:np_f]) if (fpd_norm_h is not None and np_f > 0) else None
        )

        sensor_op = _upload_csr(s_host) if n_sensor_rows > 0 else None
        s_pres_dev = _upload_vec(s_pres_h)
        sensor_scratch = (
            backend.zeros(n_sensor_rows)
            if (s_pres_dev is not None and getattr(backend, "needs_scratch", True))
            else None
        )
        mp_op = _upload_csr(mp_norm_h) if mp_norm_h is not None else None
        kp_op = _upload_csr(kp_norm_h) if kp_norm_h is not None else None
        m_cross_dev = _upload_vec(m_cross_h)
        k_cross_dev = _upload_vec(k_cross_h)

        # State buffers
        z = backend.zeros(n_total)
        z_stage = backend.zeros(n_total)
        z_c_total = backend.zeros(max(1, 2 * ns_c + 2 * np_c))
        du_ch = backend.zeros(max(1, ns_ch))
        dv_ch = backend.zeros(max(1, ns_ch))
        dp_ch = backend.zeros(max(1, np_ch))
        dw_ch = backend.zeros(max(1, np_ch))

        dc_k = backend.zeros((4, max(1, n_dc_tot)))
        dc_c1 = backend.zeros(max(1, n_dc_tot))
        dc_c2 = backend.zeros(max(1, n_dc_tot))
        dc_c3 = backend.zeros(max(1, n_dc_tot))

        z_f = backend.zeros(max(1, n_f_total))
        z_f_stage = backend.zeros(max(1, n_f_total))
        z_f_total = backend.zeros(max(1, n_f_total))
        z_f_deriv = backend.zeros(max(1, n_f_total))
        z_f_scratch = (
            backend.zeros(max(1, n_f_total)) if getattr(backend, "needs_scratch", True) else None
        )

        need_p_int = bool(np_ > 0 and (obs == "particle_velocity" or want_energy))
        p_int = backend.zeros(np_) if need_p_int else None
        p_int_c_tot = backend.zeros(max(1, np_c)) if need_p_int else None
        p_int_f_tot = backend.zeros(max(1, np_f)) if need_p_int else None

        if obs == "displacement":
            sens_state = z[:ns]
        elif obs == "velocity":
            sens_state = z[ns : 2 * ns]
        elif obs == "pressure":
            sens_state = z[2 * ns : 2 * ns + np_]
        else:
            sens_state = p_int if p_int is not None else backend.zeros(0)

        energy_cols = 2 if want_energy else 0
        sample_bytes = max(1, (n_sensor_rows + energy_cols) * backend.dtype.itemsize)
        chunk_rows = int(min(max(1, n_samples - 1), max(1, history_chunk_bytes // sample_bytes)))
        ring = backend.zeros((chunk_rows, n_sensor_rows)) if n_sensor_rows > 0 else None
        e_ring = backend.zeros((chunk_rows, 2)) if want_energy else None
        e_dd_buf = (
            np.zeros((chunk_rows, 2), dtype=np.float64)
            if (want_energy and (m_dd != 0.0 or k_dd != 0.0))
            else None
        )

        pending = 0
        write_cursor = 1

        def _flush() -> None:
            nonlocal pending, write_cursor
            if pending == 0:
                return
            count = pending
            end = write_cursor + count
            if ring is not None:
                vals = backend.to_host(ring[:count])
                if ncomp == 1:
                    histories[0][write_cursor:end] = vals
                else:
                    for c_i in range(ncomp):
                        histories[c_i][write_cursor:end] = vals[:, c_i::ncomp]
            if e_ring is not None:
                en = backend.to_host(e_ring[:count]).astype(np.float64, copy=False)
                if e_dd_buf is not None:
                    en = en + e_dd_buf[:count]
                fluid_energy[write_cursor:end] = en
            write_cursor = end
            pending = 0

        def _record_sample(gk: float, Ik: float, *, into_row0: bool = False) -> None:
            nonlocal pending
            if sensor_op is not None:
                sample = (
                    backend.spmv(sensor_op, sens_state)
                    if sensor_op.nnz > 0
                    else backend.zeros(n_sensor_rows)
                )
                pres_scale = (
                    gk if obs == "pressure" else (Ik if obs == "particle_velocity" else 0.0)
                )
                if s_pres_dev is not None and pres_scale != 0.0:
                    backend.add_scaled(sample, pres_scale, s_pres_dev, sensor_scratch)
                if into_row0:
                    vh = backend.to_host(sample)
                    if ncomp == 1:
                        histories[0][0] = vh
                    else:
                        for c_i in range(ncomp):
                            histories[c_i][0] = vh[c_i::ncomp]
                else:
                    assert ring is not None
                    ring[pending] = sample

            if want_energy:
                if mp_op is not None and kp_op is not None:
                    p_dev = z[2 * ns : 2 * ns + np_]
                    ep = dt_scalar(0.5) * xp.dot(p_dev, backend.spmv(mp_op, p_dev))
                    ek = dt_scalar(0.5) * xp.dot(p_int, backend.spmv(kp_op, p_int))
                    if m_cross_dev is not None and gk != 0.0:
                        ep = ep + dt_scalar(gk) * xp.dot(m_cross_dev, p_dev)
                    if k_cross_dev is not None and Ik != 0.0:
                        ek = ek + dt_scalar(Ik) * xp.dot(k_cross_dev, p_int)
                else:
                    ep = dt_scalar(0.0)
                    ek = dt_scalar(0.0)
                if into_row0:
                    fluid_energy[0, 0] = float(backend.to_host(ep)) + 0.5 * gk * gk * m_dd
                    fluid_energy[0, 1] = float(backend.to_host(ek)) + 0.5 * Ik * Ik * k_dd
                else:
                    assert e_ring is not None
                    e_ring[pending, 0] = ep
                    e_ring[pending, 1] = ek
                    if e_dd_buf is not None:
                        e_dd_buf[pending, 0] = 0.5 * gk * gk * m_dd
                        e_dd_buf[pending, 1] = 0.5 * Ik * Ik * k_dd

            if not into_row0:
                pending += 1
                if pending == chunk_rows:
                    _flush()

        def _emit_vtk(step_idx: int, gk: float) -> None:
            if vtk_writer is None:
                return
            is_unstruct = bool(getattr(m, "is_unstructured", False))
            u1_h = u2_h = u3_h = v1_h = v2_h = v3_h = p_h = None
            if ns > 0:
                u_ph = (backend.to_host(z[:ns]).astype(np.float64, copy=False) * inv_sqrt_ms)[
                    inv_perm_s
                ]
                v_ph = (
                    backend.to_host(z[ns : 2 * ns]).astype(np.float64, copy=False) * inv_sqrt_ms
                )[inv_perm_s]
                if is_unstruct or hasattr(m, "free_s_idx"):
                    n_all_s = int(getattr(m, "n_solid_all_dofs", ns))
                    u_full = np.zeros(n_all_s, dtype=np.float64)
                    v_full = np.zeros(n_all_s, dtype=np.float64)
                    u_full[m.free_s_idx] = u_ph
                    v_full[m.free_s_idx] = v_ph
                else:
                    u_full, v_full = u_ph, v_ph
                if is_unstruct:
                    u1_h, u2_h = u_full[0::dim], u_full[1::dim]
                    v1_h, v2_h = v_full[0::dim], v_full[1::dim]
                    if dim == 3:
                        u3_h, v3_h = u_full[2::3], v_full[2::3]
                elif dim == 3:
                    shape_s = (m.Ny_s, m.Nz, m.Nx)
                    u1_h = u_full[0::3].reshape(shape_s)
                    u2_h = u_full[1::3].reshape(shape_s)
                    u3_h = u_full[2::3].reshape(shape_s)
                    v1_h = v_full[0::3].reshape(shape_s)
                    v2_h = v_full[1::3].reshape(shape_s)
                    v3_h = v_full[2::3].reshape(shape_s)
                else:
                    u1_h = u_full[0::2].reshape(m.Ny_s, m.Nx)
                    u2_h = u_full[1::2].reshape(m.Ny_s, m.Nx)
                    v1_h = v_full[0::2].reshape(m.Ny_s, m.Nx)
                    v2_h = v_full[1::2].reshape(m.Ny_s, m.Nx)
            if m.Ny_f > 0:
                p_full = np.zeros(m.n_fluid_all_dofs, dtype=np.float64)
                if np_ > 0:
                    p_free = (
                        backend.to_host(z[2 * ns : 2 * ns + np_]).astype(np.float64, copy=False)
                        * inv_sqrt_mp
                    )[inv_perm_p]
                    p_full[ops.free_p_idx] = p_free
                if ops.pres_vec is not None and gk != 0.0:
                    p_full += gk * ops.pres_vec
                if is_unstruct:
                    p_h = p_full
                elif dim == 3:
                    p_h = p_full.reshape(m.Ny_f, m.Nz, m.Nx)
                else:
                    p_h = p_full.reshape(m.Ny_f, m.Nx)
            kw: dict[str, Any] = {"u1": u1_h, "u2": u2_h, "v1": v1_h, "v2": v2_h, "p": p_h}
            if dim == 3:
                kw["u3"] = u3_h
                kw["v3"] = v3_h
            vtk_writer.write_step(step_idx, step_idx * dt_c, **kw)

        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        _record_sample(g0, I0, into_row0=True)
        _emit_vtk(0, g0)

        check_every = report_interval if report_interval > 0 else max(1, n_coarse // 10)
        log = log_func or (lambda _msg: None)
        used_cuda_graphs = False

        def _is_int32_csr(mat: Any) -> bool:
            if mat is None:
                return True
            return bool(mat.indptr.dtype == np.int32 and mat.indices.dtype == np.int32)

        can_use_gpu_graph = (
            isinstance(backend, _CupyBackend)
            and bool(cuda_graphs)
            and not (want_energy and ops.pres_vec is not None)
            and _is_int32_csr(solid_op_ch)
            and _is_int32_csr(pressure_op_ch)
            and _is_int32_csr(coupling_t_ch)
            and _is_int32_csr(solid_op_f)
            and _is_int32_csr(pressure_op_f)
            and _is_int32_csr(coupling_t_f)
            and _is_int32_csr(sensor_op)
            and _is_int32_csr(mp_op)
            and _is_int32_csr(kp_op)
        )
        if can_use_gpu_graph:
            from wavesimfem.reporting import warn

            assert isinstance(backend, _CupyBackend)
            kernels = backend._csr_graph_kernels()
            lts_k = backend._csr_lts_kernels()
            threads = 256
            grid_s_ch = ((ns_ch + 31) // 32,) if ns_ch > 0 else (1,)
            grid_p_ch = ((np_ch + 31) // 32,) if np_ch > 0 else (1,)
            grid_s_f = ((ns_f + 31) // 32,) if ns_f > 0 else (1,)
            grid_p_f = ((np_f + 31) // 32,) if np_f > 0 else (1,)
            grid_p_sw = ((np_ + 31) // 32,) if np_ > 0 else (1,)
            grid_p_c = ((np_c + threads - 1) // threads,) if np_c > 0 else (1,)
            grid_p_f1 = ((np_f + threads - 1) // threads,) if np_f > 0 else (1,)
            grid_ch_tot = ((2 * ns_ch + 2 * np_ch + threads - 1) // threads,)
            grid_f_tot = ((max(1, n_f_total) + threads - 1) // threads,)
            grid_dc = ((max(1, n_dc_tot) + threads - 1) // threads,)
            grid_f_only = ((max(1, 2 * ns_f + 2 * np_f) + threads - 1) // threads,)
            grid_sens = ((n_sensor_rows + threads - 1) // threads,) if n_sensor_rows > 0 else (1,)

            src_cols = int(src_coarse.shape[2])
            d_src_coarse = backend.from_host(src_coarse.reshape(-1))
            d_src_fine = backend.from_host(src_fine.reshape(-1))
            d_step = xp.zeros(1, dtype=xp.int32)
            d_fstep = xp.zeros(1, dtype=xp.int32)
            d_row = xp.zeros(1, dtype=xp.int32)
            dummy_vec = backend.zeros(1)
            dummy_i32 = xp.zeros(1, dtype=xp.int32)

            def _csr_args(mat: Any) -> tuple[Any, Any, Any, int]:
                if mat is None or mat.nnz == 0:
                    return dummy_i32, dummy_i32, dummy_vec, 0
                return mat.indptr, mat.indices, mat.data, 1

            sch_ip, sch_ix, sch_da, has_sch = _csr_args(solid_op_ch)
            pch_ip, pch_ix, pch_da, has_pch = _csr_args(pressure_op_ch)
            cch_ip, cch_ix, cch_da, has_cch = _csr_args(coupling_t_ch)
            sf_ip, sf_ix, sf_da, has_sf = _csr_args(solid_op_f)
            pf_ip, pf_ix, pf_da, has_pf = _csr_args(pressure_op_f)
            cf_ip, cf_ix, cf_da, has_cf = _csr_args(coupling_t_f)
            sens_ip, sens_ix, sens_da, has_sens = _csr_args(sensor_op)
            mp_ip, mp_ix, mp_da, has_mp = _csr_args(mp_op)
            kp_ip, kp_ix, kp_da, has_kp = _csr_args(kp_op)
            sens_state_arg = sens_state if sens_state.size > 0 else dummy_vec

            fs_ch_arg = fs_ch_dev if fs_ch_dev is not None else dummy_vec
            fp0_ch_arg = fp0_ch_dev if fp0_ch_dev is not None else dummy_vec
            fpd_ch_arg = fpd_ch_dev if fpd_ch_dev is not None else dummy_vec
            fs_f_arg = fs_f_dev if fs_f_dev is not None else dummy_vec
            fp0_f_arg = fp0_f_dev if fp0_f_dev is not None else dummy_vec
            fpd_f_arg = fpd_f_dev if fpd_f_dev is not None else dummy_vec
            s_pres_arg = s_pres_dev if s_pres_dev is not None else dummy_vec
            pres_steps_host = (
                pres_g_steps
                if obs == "pressure"
                else (pres_I_steps if obs == "particle_velocity" else None)
            )
            has_pres_sens = int(s_pres_dev is not None and pres_steps_host is not None)
            d_pres_steps = (
                backend.from_host(pres_steps_host)
                if (has_pres_sens and pres_steps_host is not None)
                else dummy_vec
            )

            dt_c_6 = dt_scalar(dt_c / 6.0)
            h_c_vals = (
                dt_scalar(0.5 * dt_c),
                dt_scalar(0.5 * dt_c),
                dt_scalar(dt_c),
                dt_scalar(0.0),
            )
            dt_f_6 = dt_scalar(dt_f / 6.0)
            h_f_vals = (
                dt_scalar(0.5 * dt_f),
                dt_scalar(0.5 * dt_f),
                dt_scalar(dt_f),
                dt_scalar(0.0),
            )
            c_st = (0.0, 0.5, 0.5, 1.0)

            du_f_view = z_f_deriv[:ns_f] if ns_f > 0 else dummy_vec
            dv_f_view = z_f_deriv[ns_fdc : ns_fdc + ns_f] if ns_f > 0 else dummy_vec
            dp_f_view = z_f_deriv[2 * ns_fdc : 2 * ns_fdc + np_f] if np_f > 0 else dummy_vec
            dw_f_view = (
                z_f_deriv[2 * ns_fdc + np_fdc : 2 * ns_fdc + np_fdc + np_f]
                if np_f > 0
                else dummy_vec
            )

            backend.synchronize()
            active_stream = xp.cuda.Stream(non_blocking=True)
            with active_stream:

                def _launch_one_macro_step(c_off: int) -> None:
                    # 1. Prep z_f from z (F U dC) and sync z_stage on F_in
                    if n_f_total > 0:
                        lts_k["prep"](
                            grid_f_tot,
                            (threads,),
                            (
                                z,
                                z_stage,
                                z_f,
                                np.int32(ns),
                                np.int32(np_),
                                np.int32(ns_fin),
                                np.int32(np_fin),
                                np.int32(ns_fdc),
                                np.int32(np_fdc),
                            ),
                        )

                    # 2. Four coarse RK4 stages on H U C (updating only C at stage 3)
                    stage = z
                    for s_i in range(4):
                        if ns_ch > 0:
                            kernels["solid_rhs"](
                                grid_s_ch,
                                (threads,),
                                (
                                    sch_ip,
                                    sch_ix,
                                    sch_da,
                                    stage[: 2 * ns + np_],
                                    stage[ns + ns_fin : 2 * ns],
                                    fs_ch_arg,
                                    d_src_coarse,
                                    d_step,
                                    np.int32(c_off),
                                    np.int32(s_i),
                                    np.int32(src_cols),
                                    np.int32(has_sch),
                                    np.int32(1 if fs_ch_dev is not None else 0),
                                    du_ch,
                                    dv_ch,
                                    np.int32(ns_ch),
                                ),
                            )
                        if np_ch > 0:
                            kernels["fluid_rhs"](
                                grid_p_ch,
                                (threads,),
                                (
                                    pch_ip,
                                    pch_ix,
                                    pch_da,
                                    stage[2 * ns :],
                                    stage[2 * ns + np_ + np_fin :],
                                    cch_ip,
                                    cch_ix,
                                    cch_da,
                                    dv_ch,
                                    fp0_ch_arg,
                                    fpd_ch_arg,
                                    d_src_coarse,
                                    d_step,
                                    np.int32(c_off),
                                    np.int32(s_i),
                                    np.int32(src_cols),
                                    np.int32(has_pch),
                                    np.int32(has_cch),
                                    np.int32(1 if fp0_ch_dev is not None else 0),
                                    np.int32(1 if fpd_ch_dev is not None else 0),
                                    dp_ch,
                                    dw_ch,
                                    np.int32(np_ch),
                                ),
                            )
                        if (
                            need_p_int
                            and np_c > 0
                            and p_int is not None
                            and p_int_c_tot is not None
                        ):
                            kernels["pint_update"](
                                grid_p_c,
                                (threads,),
                                (
                                    p_int[np_f:],
                                    p_int_c_tot,
                                    stage[2 * ns + np_f : 2 * ns + np_],
                                    np.int32(s_i),
                                    dt_c_6,
                                    np.int32(np_c),
                                ),
                            )
                        lts_k["coarse_rk4"](
                            grid_ch_tot,
                            (threads,),
                            (
                                z,
                                z_stage,
                                z_c_total,
                                dc_k,
                                du_ch,
                                dv_ch,
                                dp_ch,
                                dw_ch,
                                np.int32(ns),
                                np.int32(np_),
                                np.int32(ns_fin),
                                np.int32(ns_h),
                                np.int32(ns_dc),
                                np.int32(ns_ch),
                                np.int32(ns_c),
                                np.int32(np_fin),
                                np.int32(np_h),
                                np.int32(np_dc),
                                np.int32(np_ch),
                                np.int32(np_c),
                                np.int32(s_i),
                                h_c_vals[s_i],
                                dt_c_6,
                            ),
                        )
                        stage = z_stage

                    # 3. Collar cubic polynomial coefficients on dC
                    if n_dc_tot > 0:
                        lts_k["collar_poly"](
                            grid_dc,
                            (threads,),
                            (dc_k, dc_c1, dc_c2, dc_c3, np.int32(n_dc_tot)),
                        )

                    # 4. p fine RK4 sub-steps on compact z_f (F U dC)
                    for sub_m in range(p):
                        f_off = c_off * p + sub_m
                        stage_f = z_f
                        for s_i in range(4):
                            if ns_f > 0:
                                kernels["solid_rhs"](
                                    grid_s_f,
                                    (threads,),
                                    (
                                        sf_ip,
                                        sf_ix,
                                        sf_da,
                                        stage_f[: 2 * ns_fdc + np_fdc],
                                        stage_f[ns_fdc : ns_fdc + ns_f],
                                        fs_f_arg,
                                        d_src_fine,
                                        d_fstep,
                                        np.int32(f_off),
                                        np.int32(s_i),
                                        np.int32(src_cols),
                                        np.int32(has_sf),
                                        np.int32(1 if fs_f_dev is not None else 0),
                                        du_f_view,
                                        dv_f_view,
                                        np.int32(ns_f),
                                    ),
                                )
                            if np_f > 0:
                                kernels["fluid_rhs"](
                                    grid_p_f,
                                    (threads,),
                                    (
                                        pf_ip,
                                        pf_ix,
                                        pf_da,
                                        stage_f[2 * ns_fdc :],
                                        stage_f[2 * ns_fdc + np_fdc : 2 * ns_fdc + np_fdc + np_f],
                                        cf_ip,
                                        cf_ix,
                                        cf_da,
                                        dv_f_view,
                                        fp0_f_arg,
                                        fpd_f_arg,
                                        d_src_fine,
                                        d_fstep,
                                        np.int32(f_off),
                                        np.int32(s_i),
                                        np.int32(src_cols),
                                        np.int32(has_pf),
                                        np.int32(has_cf),
                                        np.int32(1 if fp0_f_dev is not None else 0),
                                        np.int32(1 if fpd_f_dev is not None else 0),
                                        dp_f_view,
                                        dw_f_view,
                                        np.int32(np_f),
                                    ),
                                )
                            if n_dc_tot > 0:
                                s_frac = dt_scalar((sub_m + c_st[s_i]) / p)
                                lts_k["collar_deriv"](
                                    grid_dc,
                                    (threads,),
                                    (
                                        dc_c1,
                                        dc_c2,
                                        dc_c3,
                                        z_f_deriv,
                                        s_frac,
                                        np.int32(ns_f),
                                        np.int32(ns_dc),
                                        np.int32(ns_fdc),
                                        np.int32(np_f),
                                        np.int32(np_dc),
                                        np.int32(np_fdc),
                                    ),
                                )
                            if (
                                need_p_int
                                and np_f > 0
                                and p_int is not None
                                and p_int_f_tot is not None
                            ):
                                kernels["pint_update"](
                                    grid_p_f1,
                                    (threads,),
                                    (
                                        p_int[:np_f],
                                        p_int_f_tot,
                                        stage_f[2 * ns_fdc : 2 * ns_fdc + np_f],
                                        np.int32(s_i),
                                        dt_f_6,
                                        np.int32(np_f),
                                    ),
                                )
                            kernels["rk4_update"](
                                grid_f_tot,
                                (threads,),
                                (
                                    z_f,
                                    z_f_stage,
                                    z_f_total,
                                    z_f_deriv,
                                    np.int32(s_i),
                                    h_f_vals[s_i],
                                    dt_f_6,
                                    np.int32(n_f_total),
                                ),
                            )
                            stage_f = z_f_stage

                    # 5. Write synchronized F back into global z
                    if 2 * ns_f + 2 * np_f > 0:
                        lts_k["scatter_f"](
                            grid_f_only,
                            (threads,),
                            (
                                z_f,
                                z,
                                np.int32(ns),
                                np.int32(np_),
                                np.int32(ns_f),
                                np.int32(ns_fdc),
                                np.int32(np_f),
                                np.int32(np_fdc),
                            ),
                        )

                def _launch_record(step_off: int, row_off: int) -> None:
                    if sensor_op is not None and ring is not None and n_sensor_rows > 0:
                        kernels["write_sample"](
                            grid_sens,
                            (threads,),
                            (
                                sens_ip,
                                sens_ix,
                                sens_da,
                                sens_state_arg,
                                s_pres_arg,
                                d_pres_steps,
                                d_step,
                                d_row,
                                np.int32(step_off),
                                np.int32(row_off),
                                np.int32(has_sens),
                                np.int32(has_pres_sens),
                                ring,
                                np.int32(n_sensor_rows),
                            ),
                        )
                    if want_energy and e_ring is not None:
                        kernels["zero_energy"]((1,), (1,), (d_row, np.int32(row_off), e_ring))
                        if (
                            mp_op is not None
                            and kp_op is not None
                            and p_int is not None
                            and np_ > 0
                        ):
                            kernels["energy_accum"](
                                grid_p_sw,
                                (threads,),
                                (
                                    mp_ip,
                                    mp_ix,
                                    mp_da,
                                    kp_ip,
                                    kp_ix,
                                    kp_da,
                                    z[2 * ns : 2 * ns + np_],
                                    p_int,
                                    d_row,
                                    np.int32(row_off),
                                    np.int32(has_mp),
                                    np.int32(has_kp),
                                    e_ring,
                                    np.int32(np_),
                                ),
                            )

                def _launch_bump(delta_c: int, delta_rows: int) -> None:
                    lts_k["bump"](
                        (1,),
                        (1,),
                        (
                            d_step,
                            d_fstep,
                            d_row,
                            np.int32(delta_c),
                            np.int32(delta_c * p),
                            np.int32(delta_rows),
                        ),
                    )

                def _flush_gpu() -> None:
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    _flush()
                    d_row.fill(0)

                # Warm up once, then reset all state to zero before capture
                _launch_one_macro_step(0)
                if n_samples > 1:
                    _launch_record(1, 0)
                _launch_bump(1, 1)
                active_stream.synchronize()
                for arr in (
                    z,
                    z_stage,
                    z_c_total,
                    du_ch,
                    dv_ch,
                    dp_ch,
                    dw_ch,
                    dc_k,
                    dc_c1,
                    dc_c2,
                    dc_c3,
                    z_f,
                    z_f_stage,
                    z_f_total,
                    z_f_deriv,
                ):
                    arr.fill(0)
                if p_int is not None:
                    p_int.fill(0)
                if p_int_c_tot is not None:
                    p_int_c_tot.fill(0)
                if p_int_f_tot is not None:
                    p_int_f_tot.fill(0)
                d_step.fill(0)
                d_fstep.fill(0)
                d_row.fill(0)
                active_stream.synchronize()

                sample_graph = None
                batch_graph = None
                batch_samples = 1
                total_rec_samples = n_samples - 1
                nodes_per_macro = 19 + 20 * p
                nodes_per_sample = sample_every * nodes_per_macro + 4
                if total_rec_samples > 0 and nodes_per_sample <= 4096:
                    capturing = False
                    try:
                        max_batch = max(1, 4096 // nodes_per_sample)
                        target_batch = max(
                            1,
                            min(
                                chunk_rows,
                                total_rec_samples,
                                max(1, 64 // max(1, sample_every)),
                                max_batch,
                            ),
                        )
                        active_stream.begin_capture()
                        capturing = True
                        for c_off in range(sample_every):
                            _launch_one_macro_step(c_off)
                        _launch_record(sample_every, 0)
                        _launch_bump(sample_every, 1)
                        sample_graph = active_stream.end_capture()
                        capturing = False

                        if target_batch > 1:
                            batch_samples = target_batch
                            active_stream.begin_capture()
                            capturing = True
                            for r_off in range(batch_samples):
                                base_off = r_off * sample_every
                                for k in range(sample_every):
                                    _launch_one_macro_step(base_off + k)
                                _launch_record(base_off + sample_every, r_off)
                            _launch_bump(batch_samples * sample_every, batch_samples)
                            batch_graph = active_stream.end_capture()
                            capturing = False
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(
                            f"CSR LTS CUDA Graph capture unavailable ({exc}); "
                            "falling back to direct CSR LTS CUDA launches."
                        )
                        sample_graph = None
                        batch_graph = None
                        batch_samples = 1

                next_vtk_step = save_every if vtk_writer is not None else n_coarse + 1
                last_vtk_step = 0
                next_check = check_every
                samples_done = 0

                active_stream.synchronize()
                t_loop = pytime.perf_counter()

                while samples_done < total_rec_samples:
                    remaining_total = total_rec_samples - samples_done
                    remaining_ring = chunk_rows - pending
                    step_base = samples_done * sample_every
                    steps_to_vtk = next_vtk_step - step_base
                    if (
                        batch_graph is not None
                        and remaining_total >= batch_samples
                        and remaining_ring >= batch_samples
                        and (vtk_writer is None or steps_to_vtk >= batch_samples * sample_every)
                    ):
                        batch_graph.launch(stream=active_stream)
                        used_cuda_graphs = True
                        samples_done += batch_samples
                        pending += batch_samples
                    elif sample_graph is not None and (
                        vtk_writer is None or steps_to_vtk >= sample_every
                    ):
                        sample_graph.launch(stream=active_stream)
                        used_cuda_graphs = True
                        samples_done += 1
                        pending += 1
                    else:
                        for c_off in range(sample_every):
                            _launch_one_macro_step(c_off)
                            step_cur = step_base + c_off + 1
                            if vtk_writer is not None and step_cur == next_vtk_step:
                                active_stream.synchronize()
                                gk_cur = (
                                    float(pres_g_steps[step_cur])
                                    if pres_g_steps is not None
                                    else 0.0
                                )
                                _emit_vtk(step_cur, gk_cur)
                                last_vtk_step = step_cur
                                next_vtk_step += save_every
                        _launch_record(sample_every, 0)
                        _launch_bump(sample_every, 1)
                        samples_done += 1
                        pending += 1

                    step_now = samples_done * sample_every
                    if vtk_writer is not None and step_now == next_vtk_step:
                        active_stream.synchronize()
                        gk_now = float(pres_g_steps[step_now]) if pres_g_steps is not None else 0.0
                        _emit_vtk(step_now, gk_now)
                        last_vtk_step = step_now
                        next_vtk_step += save_every
                    if pending >= chunk_rows:
                        _flush_gpu()
                    if step_now >= next_check or samples_done == total_rec_samples:
                        _flush_gpu()
                        active_stream.synchronize()
                        if not backend.all_finite(z) or (
                            p_int is not None and not backend.all_finite(p_int)
                        ):
                            raise FloatingPointError(
                                f"Non-finite CSR LTS state at step {step_now}/{n_coarse}"
                            )
                        if report_interval > 0 and step_now >= next_check:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / step_now * (n_coarse - step_now)
                            log(
                                f"  [{100.0 * step_now / n_coarse:5.1f}%]  "
                                f"step {step_now}/{n_coarse} (LTS p={p})  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                        while next_check <= step_now:
                            next_check += check_every

                tail_base = total_rec_samples * sample_every
                tail_steps = n_coarse - tail_base
                for t_off in range(tail_steps):
                    _launch_one_macro_step(t_off)
                    step_cur = tail_base + t_off + 1
                    if vtk_writer is not None and step_cur == next_vtk_step:
                        active_stream.synchronize()
                        gk_cur = float(pres_g_steps[step_cur]) if pres_g_steps is not None else 0.0
                        _emit_vtk(step_cur, gk_cur)
                        last_vtk_step = step_cur
                        next_vtk_step += save_every
                if tail_steps > 0:
                    _launch_bump(tail_steps, 0)
                    active_stream.synchronize()
                    if not backend.all_finite(z) or (
                        p_int is not None and not backend.all_finite(p_int)
                    ):
                        raise FloatingPointError(
                            f"Non-finite CSR LTS state at step {n_coarse}/{n_coarse}"
                        )
                if vtk_writer is not None and last_vtk_step != n_coarse:
                    active_stream.synchronize()
                    gk_end = float(pres_g_steps[n_coarse]) if pres_g_steps is not None else 0.0
                    _emit_vtk(n_coarse, gk_end)
                _flush_gpu()
                active_stream.synchronize()
                loop_seconds = pytime.perf_counter() - t_loop

            return CoupledExplicitRK4Result(
                times=times,
                histories=histories,
                fluid_energy=fluid_energy,
                loop_seconds=loop_seconds,
                used_cuda_graphs=used_cuda_graphs,
            )

        # CPU / direct-backend exact parity loop
        def _rhs_block(
            s_op: Any,
            p_op: Any,
            c_t: Any,
            stage_sp: Any,
            stage_v: Any,
            stage_pw: Any,
            stage_w: Any,
            fs_d: Any,
            fp0_d: Any,
            fpd_d: Any,
            s_row: np.ndarray,
            n_s_blk: int,
            n_p_blk: int,
            out_du: Any,
            out_dv: Any,
            out_dp: Any,
            out_dw: Any,
        ) -> None:
            c0 = float(s_row[0])
            c2 = float(s_row[1]) if len(s_row) > 1 else 0.0
            if n_s_blk > 0:
                out_du[:] = stage_v
                res_s = backend.spmv(s_op, stage_sp)
                if fs_d is not None and c0 != 0.0:
                    xp.multiply(fs_d, dt_scalar(c0), out=out_dv)
                    out_dv -= res_s
                else:
                    xp.negative(res_s, out=out_dv)
            if n_p_blk > 0:
                out_dp[:] = stage_w
                res_p = backend.spmv(p_op, stage_pw)
                has_fp = False
                if fp0_d is not None and c0 != 0.0:
                    xp.multiply(fp0_d, dt_scalar(c0), out=out_dw)
                    has_fp = True
                if fpd_d is not None and c2 != 0.0:
                    if not has_fp:
                        xp.multiply(fpd_d, dt_scalar(c2), out=out_dw)
                        has_fp = True
                    else:
                        out_dw += dt_scalar(c2) * fpd_d
                if has_fp:
                    out_dw -= res_p
                else:
                    xp.negative(res_p, out=out_dw)
                if c_t is not None:
                    out_dw += backend.spmv(c_t, out_dv)

        c_st = (0.0, 0.5, 0.5, 1.0)
        h_c_list = (0.5 * dt_c, 0.5 * dt_c, dt_c, 0.0)
        h_f_list = (0.5 * dt_f, 0.5 * dt_f, dt_f, 0.0)
        du_ch_v = du_ch[:ns_ch]
        dv_ch_v = dv_ch[:ns_ch]
        dp_ch_v = dp_ch[:np_ch]
        dw_ch_v = dw_ch[:np_ch]

        backend.synchronize()
        t_loop = pytime.perf_counter()

        for step_idx in range(n_coarse):
            # 1. Prep z_f from z (F U dC) and sync z_stage on F_in
            if ns_fdc > 0:
                z_f[:ns_fdc] = z[:ns_fdc]
                z_f[ns_fdc : 2 * ns_fdc] = z[ns : ns + ns_fdc]
            if np_fdc > 0:
                z_f[2 * ns_fdc : 2 * ns_fdc + np_fdc] = z[2 * ns : 2 * ns + np_fdc]
                z_f[2 * ns_fdc + np_fdc : n_f_total] = z[2 * ns + np_ : 2 * ns + np_ + np_fdc]
            if ns_fin > 0:
                z_stage[:ns_fin] = z[:ns_fin]
                z_stage[ns : ns + ns_fin] = z[ns : ns + ns_fin]
            if np_fin > 0:
                z_stage[2 * ns : 2 * ns + np_fin] = z[2 * ns : 2 * ns + np_fin]
                z_stage[2 * ns + np_ : 2 * ns + np_ + np_fin] = z[
                    2 * ns + np_ : 2 * ns + np_ + np_fin
                ]

            # 2. Four coarse stages on H U C
            st_c = src_coarse[step_idx]
            stage = z
            for s_i, (_, weight) in enumerate(_RK4_STAGES):
                _rhs_block(
                    solid_op_ch,
                    pressure_op_ch,
                    coupling_t_ch,
                    stage[: 2 * ns + np_],
                    stage[ns + ns_fin : 2 * ns],
                    stage[2 * ns :],
                    stage[2 * ns + np_ + np_fin :],
                    fs_ch_dev,
                    fp0_ch_dev,
                    fpd_ch_dev,
                    st_c[s_i],
                    ns_ch,
                    np_ch,
                    du_ch_v,
                    dv_ch_v,
                    dp_ch_v,
                    dw_ch_v,
                )
                if need_p_int and np_c > 0 and p_int is not None and p_int_c_tot is not None:
                    sp_c = stage[2 * ns + np_f : 2 * ns + np_]
                    if s_i == 0:
                        p_int_c_tot[:np_c] = sp_c
                    elif s_i < 3:
                        p_int_c_tot[:np_c] += dt_scalar(2.0) * sp_c
                    else:
                        p_int[np_f:] += dt_scalar(dt_c / 6.0) * (p_int_c_tot[:np_c] + sp_c)

                if s_i < 3:
                    hc = dt_scalar(h_c_list[s_i])
                    if ns_ch > 0:
                        z_stage[ns_fin:ns] = z[ns_fin:ns] + hc * du_ch_v
                        z_stage[ns + ns_fin : 2 * ns] = z[ns + ns_fin : 2 * ns] + hc * dv_ch_v
                    if np_ch > 0:
                        z_stage[2 * ns + np_fin : 2 * ns + np_] = (
                            z[2 * ns + np_fin : 2 * ns + np_] + hc * dp_ch_v
                        )
                        z_stage[2 * ns + np_ + np_fin : n_total] = (
                            z[2 * ns + np_ + np_fin : n_total] + hc * dw_ch_v
                        )

                # Accumulate C and record dC derivatives
                if ns_c > 0:
                    kc_u, kc_v = du_ch_v[ns_h:], dv_ch_v[ns_h:]
                    if s_i == 0:
                        z_c_total[:ns_c] = kc_u
                        z_c_total[ns_c : 2 * ns_c] = kc_v
                    elif s_i < 3:
                        z_c_total[:ns_c] += dt_scalar(weight) * kc_u
                        z_c_total[ns_c : 2 * ns_c] += dt_scalar(weight) * kc_v
                    else:
                        c6 = dt_scalar(dt_c / 6.0)
                        z[ns_f:ns] += c6 * (z_c_total[:ns_c] + kc_u)
                        z[ns + ns_f : 2 * ns] += c6 * (z_c_total[ns_c : 2 * ns_c] + kc_v)
                    if ns_dc > 0:
                        dc_k[s_i, :ns_dc] = kc_u[:ns_dc]
                        dc_k[s_i, ns_dc : 2 * ns_dc] = kc_v[:ns_dc]
                if np_c > 0:
                    kc_p, kc_w = dp_ch_v[np_h:], dw_ch_v[np_h:]
                    if s_i == 0:
                        z_c_total[2 * ns_c : 2 * ns_c + np_c] = kc_p
                        z_c_total[2 * ns_c + np_c : 2 * ns_c + 2 * np_c] = kc_w
                    elif s_i < 3:
                        z_c_total[2 * ns_c : 2 * ns_c + np_c] += dt_scalar(weight) * kc_p
                        z_c_total[2 * ns_c + np_c : 2 * ns_c + 2 * np_c] += dt_scalar(weight) * kc_w
                    else:
                        c6 = dt_scalar(dt_c / 6.0)
                        z[2 * ns + np_f : 2 * ns + np_] += c6 * (
                            z_c_total[2 * ns_c : 2 * ns_c + np_c] + kc_p
                        )
                        z[2 * ns + np_ + np_f : n_total] += c6 * (
                            z_c_total[2 * ns_c + np_c : 2 * ns_c + 2 * np_c] + kc_w
                        )
                    if np_dc > 0:
                        dc_k[s_i, 2 * ns_dc : 2 * ns_dc + np_dc] = kc_p[:np_dc]
                        dc_k[s_i, 2 * ns_dc + np_dc : n_dc_tot] = kc_w[:np_dc]
                stage = z_stage

            # 3. Collar cubic polynomial on dC
            if n_dc_tot > 0:
                k0, k1, k2, k3 = (
                    dc_k[0, :n_dc_tot],
                    dc_k[1, :n_dc_tot],
                    dc_k[2, :n_dc_tot],
                    dc_k[3, :n_dc_tot],
                )
                dc_c1[:n_dc_tot] = k0
                dc_c2[:n_dc_tot] = dt_scalar(-3.0) * k0 + dt_scalar(2.0) * (k1 + k2) - k3
                dc_c3[:n_dc_tot] = dt_scalar(2.0) * (k0 - k1 - k2 + k3)

            # 4. p fine RK4 sub-steps on compact z_f (F U dC)
            st_f_macro = src_fine[step_idx]
            for sub_m in range(p):
                stage_f = z_f
                for s_i, (_, weight) in enumerate(_RK4_STAGES):
                    _rhs_block(
                        solid_op_f,
                        pressure_op_f,
                        coupling_t_f,
                        stage_f[: 2 * ns_fdc + np_fdc],
                        stage_f[ns_fdc : ns_fdc + ns_f],
                        stage_f[2 * ns_fdc : n_f_total],
                        stage_f[2 * ns_fdc + np_fdc : 2 * ns_fdc + np_fdc + np_f],
                        fs_f_dev,
                        fp0_f_dev,
                        fpd_f_dev,
                        st_f_macro[sub_m, s_i],
                        ns_f,
                        np_f,
                        z_f_deriv[:ns_f],
                        z_f_deriv[ns_fdc : ns_fdc + ns_f],
                        z_f_deriv[2 * ns_fdc : 2 * ns_fdc + np_f],
                        z_f_deriv[2 * ns_fdc + np_fdc : 2 * ns_fdc + np_fdc + np_f],
                    )
                    if n_dc_tot > 0:
                        sf = dt_scalar((sub_m + c_st[s_i]) / p)
                        g_dc = dc_c1[:n_dc_tot] + sf * (dc_c2[:n_dc_tot] + sf * dc_c3[:n_dc_tot])
                        if ns_dc > 0:
                            z_f_deriv[ns_f:ns_fdc] = g_dc[:ns_dc]
                            z_f_deriv[ns_fdc + ns_f : 2 * ns_fdc] = g_dc[ns_dc : 2 * ns_dc]
                        if np_dc > 0:
                            z_f_deriv[2 * ns_fdc + np_f : 2 * ns_fdc + np_fdc] = g_dc[
                                2 * ns_dc : 2 * ns_dc + np_dc
                            ]
                            z_f_deriv[2 * ns_fdc + np_fdc + np_f : n_f_total] = g_dc[
                                2 * ns_dc + np_dc : n_dc_tot
                            ]
                    if need_p_int and np_f > 0 and p_int is not None and p_int_f_tot is not None:
                        sp_f = stage_f[2 * ns_fdc : 2 * ns_fdc + np_f]
                        if s_i == 0:
                            p_int_f_tot[:np_f] = sp_f
                        elif s_i < 3:
                            p_int_f_tot[:np_f] += dt_scalar(2.0) * sp_f
                        else:
                            p_int[:np_f] += dt_scalar(dt_f / 6.0) * (p_int_f_tot[:np_f] + sp_f)
                    if s_i == 0:
                        z_f_total[:n_f_total] = z_f_deriv[:n_f_total]
                    elif weight == 1.0:
                        backend.add_inplace(z_f_total[:n_f_total], z_f_deriv[:n_f_total])
                    else:
                        backend.add_scaled(
                            z_f_total[:n_f_total],
                            weight,
                            z_f_deriv[:n_f_total],
                            z_f_scratch[:n_f_total] if z_f_scratch is not None else None,
                        )
                    if s_i < 3:
                        backend.axpy(
                            z_f_stage[:n_f_total],
                            z_f[:n_f_total],
                            h_f_list[s_i],
                            z_f_deriv[:n_f_total],
                        )
                        stage_f = z_f_stage
                backend.add_scaled(
                    z_f[:n_f_total],
                    dt_f / 6.0,
                    z_f_total[:n_f_total],
                    z_f_scratch[:n_f_total] if z_f_scratch is not None else None,
                )

            # 5. Write synchronized F back into global z
            if ns_f > 0:
                z[:ns_f] = z_f[:ns_f]
                z[ns : ns + ns_f] = z_f[ns_fdc : ns_fdc + ns_f]
            if np_f > 0:
                z[2 * ns : 2 * ns + np_f] = z_f[2 * ns_fdc : 2 * ns_fdc + np_f]
                z[2 * ns + np_ : 2 * ns + np_ + np_f] = z_f[
                    2 * ns_fdc + np_fdc : 2 * ns_fdc + np_fdc + np_f
                ]

            step = step_idx + 1
            gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
            if step % sample_every == 0:
                _record_sample(gk, Ik)
            if vtk_writer is not None and (step % save_every == 0 or step == n_coarse):
                _emit_vtk(step, gk)
            if step % check_every == 0 or step == n_coarse:
                if not backend.all_finite(z) or (
                    p_int is not None and not backend.all_finite(p_int)
                ):
                    raise FloatingPointError(f"Non-finite CSR LTS state at step {step}/{n_coarse}")
                if report_interval > 0 and step % check_every == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_coarse - step)
                    log(
                        f"  [{100.0 * step / n_coarse:5.1f}%]  step {step}/{n_coarse} (LTS p={p})  "
                        f"elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )
        _flush()
        backend.synchronize()
        loop_seconds = pytime.perf_counter() - t_loop

    return CoupledExplicitRK4Result(
        times=times,
        histories=histories,
        fluid_energy=fluid_energy,
        loop_seconds=loop_seconds,
    )


# ---------------------------------------------------------------------------
# Proposition 2 Strang(RKL2, Wave-RK4, RKL2) CSR Integrator (SciPy + CuPy)
# ---------------------------------------------------------------------------
def integrate_coupled_rkl2_split(
    ops: SparseWaveOperators,
    dt: float,
    n_steps: int,
    backend: _NumpyLikeBackend,
    *,
    s_solid: int = 0,
    s_fluid: int = 0,
    sample_every: int = 1,
    save_every: int = 1,
    record_energy: bool = True,
    history_store: HistoryStore | None = None,
    vtk_writer: Any | None = None,
    report_interval: int = 0,
    log_func: Callable[[str], None] | None = None,
    history_chunk_bytes: int = DEFAULT_HISTORY_CHUNK_BYTES,
    cuda_graphs: bool = True,
    initial_p: np.ndarray | None = None,
) -> CoupledExplicitRK4Result:
    """Proposition 2 pressure-impulse ``Strang(RKL2, Wave-RK4, RKL2)`` on CSR operators.

    Supports pure solid, pure fluid, and coupled fluid-solid structured or
    unstructured models on CPU (SciPy) and GPU (CuPy with CUDA Graphs).
    """
    from wavesimfem.matrix_free.model import _precompute_source_table
    from wavesimfem.numerics import rkl2_coefficients

    n_steps = _integer_parameter(n_steps, "n_steps", 1)
    sample_every = _integer_parameter(sample_every, "sample_every", 1)
    save_every = _integer_parameter(save_every, "save_every", 1)
    report_interval = _integer_parameter(report_interval, "report_interval", 0)
    history_chunk_bytes = _integer_parameter(history_chunk_bytes, "history_chunk_bytes", 1)
    if isinstance(dt, (bool, np.bool_)) or not np.isscalar(dt) or not (np.isfinite(dt) and dt > 0):
        raise ValueError("dt must be finite and positive")

    m = ops.model
    dim = int(getattr(m, "dim", m.cfg.get("dimension", 2)))
    ns, np_ = ops.n_solid_dofs, ops.n_fluid_dofs
    if ns > 0 and (not np.isfinite(ops.M_s_lump).all() or np.any(np.asarray(ops.M_s_lump) <= 0.0)):
        raise ValueError("M_s_lump must be finite and strictly positive")
    if np_ > 0 and (not np.isfinite(ops.M_p_lump).all() or np.any(np.asarray(ops.M_p_lump) <= 0.0)):
        raise ValueError("M_p_lump must be finite and strictly positive")

    s_s = int(s_solid) if (ns > 0 and ops.D_s.nnz > 0) else 0
    s_p = int(s_fluid) if (np_ > 0 and ops.D_p.nnz > 0) else 0
    for label, s_val in (("s_solid", s_s), ("s_fluid", s_p)):
        if s_val != 0 and (s_val < 3 or s_val % 2 == 0):
            raise ValueError(f"{label} must be 0 or an odd integer >= 3, got {s_val}")
    rkl_s = rkl2_coefficients(s_s) if s_s >= 3 else None
    rkl_p = rkl2_coefficients(s_p) if s_p >= 3 else None
    dt_half = 0.5 * float(dt)

    n_total = 2 * ns + 2 * np_
    n_samples = n_steps // sample_every + 1
    times = np.arange(n_samples, dtype=np.float64) * (sample_every * dt)
    ncomp = 1 if m.observable == "pressure" else dim
    n_sensors = len(m.sensor_x)
    alloc = history_store.zeros if history_store is not None else np.zeros
    histories = [alloc((n_samples, n_sensors), dtype=backend.dtype) for _ in range(ncomp)]
    fluid_energy = np.zeros((n_samples, 2), dtype=np.float64)

    src_table, pres_g_steps, pres_I_steps = _precompute_source_table(
        m.cfg, dt, n_steps, field_layout=bool(m.field_layout), n_stages=4, impulse_mode=True
    )
    inv_sqrt_ms = 1.0 / np.sqrt(ops.M_s_lump) if ns > 0 else np.empty(0, dtype=np.float64)
    inv_sqrt_mp = 1.0 / np.sqrt(ops.M_p_lump) if np_ > 0 else np.empty(0, dtype=np.float64)

    def _norm_csr(mat: sp.csr_matrix, left: np.ndarray, right: np.ndarray) -> sp.csr_matrix:
        if mat.shape[0] == 0 or mat.shape[1] == 0 or mat.nnz == 0:
            return sp.csr_matrix(mat.shape, dtype=np.float64)
        out = mat.copy()
        rows = np.repeat(np.arange(out.shape[0], dtype=np.intp), np.diff(out.indptr))
        out.data *= left[rows] * right[out.indices]
        out.eliminate_zeros()
        return out

    ks_h = _norm_csr(ops.K_s, inv_sqrt_ms, inv_sqrt_ms)
    ds_h = _norm_csr(ops.D_s, inv_sqrt_ms, inv_sqrt_ms)
    kp_h = _norm_csr(ops.K_p, inv_sqrt_mp, inv_sqrt_mp)
    dp_h = _norm_csr(ops.D_p, inv_sqrt_mp, inv_sqrt_mp)
    c_h = _norm_csr(ops.C, inv_sqrt_ms, inv_sqrt_mp)
    ct_h = c_h.T.tocsr() if (ns > 0 and np_ > 0 and c_h.nnz > 0) else sp.csr_matrix((np_, ns))

    obs = m.observable
    s_pres_h: np.ndarray | None = None
    if obs in ("displacement", "velocity"):
        S_base = ops.S_disp if obs == "displacement" else ops.S_vel
        assert S_base is not None
        s_host = (S_base @ sp.diags(inv_sqrt_ms, shape=(ns, ns))).tocsr()
    elif obs == "pressure":
        assert ops.S_pres is not None
        s_host = (ops.S_pres @ sp.diags(inv_sqrt_mp, shape=(np_, np_))).tocsr()
        s_pres_h = ops.sens_pres_val
    else:
        assert ops.S_pvel_x is not None and ops.S_pvel_y is not None
        pvel_mats = [ops.S_pvel_x, ops.S_pvel_y]
        if dim == 3:
            assert ops.S_pvel_z is not None
            pvel_mats.append(ops.S_pvel_z)
        coo_parts = [(pm @ sp.diags(inv_sqrt_mp, shape=(np_, np_))).tocoo() for pm in pvel_mats]
        s_host = sp.coo_matrix(
            (
                np.concatenate([p.data for p in coo_parts]),
                (
                    np.concatenate([dim * p.row + c for c, p in enumerate(coo_parts)]),
                    np.concatenate([p.col for p in coo_parts]),
                ),
            ),
            shape=(dim * n_sensors, np_),
        ).tocsr()
        if ops.sens_pres_grad_x is not None and ops.sens_pres_grad_y is not None:
            s_pres_h = np.empty(dim * n_sensors, dtype=np.float64)
            s_pres_h[0::dim] = ops.sens_pres_grad_x
            s_pres_h[1::dim] = ops.sens_pres_grad_y
            if dim == 3 and ops.sens_pres_grad_z is not None:
                s_pres_h[2::dim] = ops.sens_pres_grad_z
    s_host.eliminate_zeros()
    n_sensor_rows = s_host.shape[0]

    want_energy = bool(record_energy and m.Ny_f > 0)
    mp_norm_h = _norm_csr(ops.M_p, inv_sqrt_mp, inv_sqrt_mp) if (want_energy and np_ > 0) else None
    kp_norm_h = kp_h if (want_energy and np_ > 0) else None
    m_cross_h: np.ndarray | None = None
    k_cross_h: np.ndarray | None = None
    m_dd = 0.0
    k_dd = 0.0
    if want_energy and ops.pres_vec is not None:
        d_e = ops.pres_vec
        md = ops.M_p_full @ d_e
        kd = ops.K_p_full @ d_e
        m_dd = float(np.dot(d_e, md))
        k_dd = float(np.dot(d_e, kd))
        if np_ > 0:
            mc = md[ops.free_p_idx] * inv_sqrt_mp
            kc = kd[ops.free_p_idx] * inv_sqrt_mp
            if np.any(mc != 0.0):
                m_cross_h = mc
            if np.any(kc != 0.0):
                k_cross_h = kc

    fs_norm_h = (ops.F_s_vec * inv_sqrt_ms) if (ops.F_s_vec is not None and ns > 0) else None
    fp0_norm_h = (ops.F_p0_vec * inv_sqrt_mp) if (ops.F_p0_vec is not None and np_ > 0) else None
    fpd_norm_h = (
        (ops.F_p_dp_vec * inv_sqrt_mp) if (ops.F_p_dp_vec is not None and np_ > 0) else None
    )

    p0_scaled_h: np.ndarray | None = None
    h0_norm_h: np.ndarray | None = None
    if initial_p is not None and np_ > 0:
        p_raw = np.asarray(initial_p, dtype=np.float64).ravel()
        p_free = p_raw[ops.free_p_idx] if len(p_raw) == m.n_fluid_all_dofs else p_raw
        p0_scaled_h = p_free / inv_sqrt_mp
        if dp_h.nnz > 0:
            h0_cand = np.asarray(dp_h @ p0_scaled_h, dtype=np.float64)
            if np.any(h0_cand != 0.0):
                h0_norm_h = h0_cand

    with backend.context():
        xp = backend.xp
        dt_scalar = backend.dtype.type

        def _upload_csr(mat: sp.csr_matrix) -> Any:
            dev_m = backend.csr(mat)
            if dev_m.nnz > 0 and not backend.all_finite(dev_m.data):
                raise ValueError("Operator exceeds the requested floating-point precision")
            return dev_m

        def _upload_vec(vec: np.ndarray | None) -> Any:
            if vec is None:
                return None
            dev_v = backend.from_host(vec)
            if not backend.all_finite(dev_v):
                raise ValueError("Vector exceeds the requested floating-point precision")
            return dev_v

        ks_op = _upload_csr(ks_h) if ns > 0 else None
        ds_op = _upload_csr(ds_h) if (ns > 0 and s_s >= 3) else None
        kp_op_w = _upload_csr(kp_h) if np_ > 0 else None
        dp_op = _upload_csr(dp_h) if (np_ > 0 and s_p >= 3) else None
        c_op = _upload_csr(c_h) if (ns > 0 and np_ > 0 and c_h.nnz > 0) else None
        ct_op = _upload_csr(ct_h) if (ns > 0 and np_ > 0 and ct_h.nnz > 0) else None
        sensor_op = _upload_csr(s_host) if n_sensor_rows > 0 else None
        s_pres_dev = _upload_vec(s_pres_h)
        sensor_scratch = (
            backend.zeros(n_sensor_rows)
            if (s_pres_dev is not None and getattr(backend, "needs_scratch", True))
            else None
        )

        fs_dev = _upload_vec(fs_norm_h)
        fp0_dev = _upload_vec(fp0_norm_h)
        fpd_dev = _upload_vec(fpd_norm_h)
        h0_dev = _upload_vec(h0_norm_h)
        p0_dev = _upload_vec(p0_scaled_h)

        mp_op = _upload_csr(mp_norm_h) if mp_norm_h is not None else None
        kp_op_e = _upload_csr(kp_norm_h) if kp_norm_h is not None else None
        m_cross_dev = _upload_vec(m_cross_h)
        k_cross_dev = _upload_vec(k_cross_h)

        # State layout: z = [U (ns), V (ns), Z=p_int (np_), P (np_)]
        z = backend.zeros(n_total)
        if p0_dev is not None and np_ > 0:
            z[2 * ns + np_ :] = p0_dev
        z_stage = backend.zeros(n_total)
        z_total = backend.zeros(n_total)
        z_deriv = backend.zeros(n_total)
        z_scratch = backend.zeros(n_total) if getattr(backend, "needs_scratch", True) else None

        du_d = z_deriv[:ns]
        dv_d = z_deriv[ns : 2 * ns]
        dz_d = z_deriv[2 * ns : 2 * ns + np_]
        dp_d = z_deriv[2 * ns + np_ :]
        scr_p = z_scratch[2 * ns + np_ :] if z_scratch is not None else None

        if obs == "displacement":
            sens_state = z[:ns]
        elif obs == "velocity":
            sens_state = z[ns : 2 * ns]
        elif obs == "pressure":
            sens_state = z[2 * ns + np_ :]
        else:
            sens_state = z[2 * ns : 2 * ns + np_]

        energy_cols = 2 if want_energy else 0
        sample_bytes = max(1, (n_sensor_rows + energy_cols) * backend.dtype.itemsize)
        chunk_rows = int(min(max(1, n_samples - 1), max(1, history_chunk_bytes // sample_bytes)))
        ring = backend.zeros((chunk_rows, n_sensor_rows)) if n_sensor_rows > 0 else None
        e_ring = backend.zeros((chunk_rows, 2)) if want_energy else None
        e_dd_buf = (
            np.zeros((chunk_rows, 2), dtype=np.float64)
            if (want_energy and (m_dd != 0.0 or k_dd != 0.0))
            else None
        )

        pending = 0
        write_cursor = 1

        def _flush() -> None:
            nonlocal pending, write_cursor
            if pending == 0:
                return
            count = pending
            end = write_cursor + count
            if ring is not None:
                vals = backend.to_host(ring[:count])
                if ncomp == 1:
                    histories[0][write_cursor:end] = vals
                else:
                    for c_i in range(ncomp):
                        histories[c_i][write_cursor:end] = vals[:, c_i::ncomp]
            if e_ring is not None:
                en = backend.to_host(e_ring[:count]).astype(np.float64, copy=False)
                if e_dd_buf is not None:
                    en = en + e_dd_buf[:count]
                fluid_energy[write_cursor:end] = en
            write_cursor = end
            pending = 0

        def _record_sample(gk: float, Ik: float, *, into_row0: bool = False) -> None:
            nonlocal pending
            if sensor_op is not None:
                sample = (
                    backend.spmv(sensor_op, sens_state)
                    if sensor_op.nnz > 0
                    else backend.zeros(n_sensor_rows)
                )
                pres_scale = (
                    gk if obs == "pressure" else (Ik if obs == "particle_velocity" else 0.0)
                )
                if s_pres_dev is not None and pres_scale != 0.0:
                    backend.add_scaled(sample, pres_scale, s_pres_dev, sensor_scratch)
                if into_row0:
                    vh = backend.to_host(sample)
                    if ncomp == 1:
                        histories[0][0] = vh
                    else:
                        for c_i in range(ncomp):
                            histories[c_i][0] = vh[c_i::ncomp]
                else:
                    assert ring is not None
                    ring[pending] = sample

            if want_energy:
                if mp_op is not None and kp_op_e is not None:
                    z_dev = z[2 * ns : 2 * ns + np_]
                    p_dev = z[2 * ns + np_ :]
                    ep = dt_scalar(0.5) * xp.dot(p_dev, backend.spmv(mp_op, p_dev))
                    ek = dt_scalar(0.5) * xp.dot(z_dev, backend.spmv(kp_op_e, z_dev))
                    if m_cross_dev is not None and gk != 0.0:
                        ep = ep + dt_scalar(gk) * xp.dot(m_cross_dev, p_dev)
                    if k_cross_dev is not None and Ik != 0.0:
                        ek = ek + dt_scalar(Ik) * xp.dot(k_cross_dev, z_dev)
                else:
                    ep = dt_scalar(0.0)
                    ek = dt_scalar(0.0)
                if into_row0:
                    fluid_energy[0, 0] = float(backend.to_host(ep)) + 0.5 * gk * gk * m_dd
                    fluid_energy[0, 1] = float(backend.to_host(ek)) + 0.5 * Ik * Ik * k_dd
                else:
                    assert e_ring is not None
                    e_ring[pending, 0] = ep
                    e_ring[pending, 1] = ek
                    if e_dd_buf is not None:
                        e_dd_buf[pending, 0] = 0.5 * gk * gk * m_dd
                        e_dd_buf[pending, 1] = 0.5 * Ik * Ik * k_dd

            if not into_row0:
                pending += 1
                if pending == chunk_rows:
                    _flush()

        def _emit_vtk(step_idx: int, gk: float) -> None:
            if vtk_writer is None:
                return
            is_unstruct = bool(getattr(m, "is_unstructured", False))
            u1_h = u2_h = u3_h = v1_h = v2_h = v3_h = p_h = None
            if ns > 0:
                u_ph = backend.to_host(z[:ns]).astype(np.float64, copy=False) * inv_sqrt_ms
                v_ph = backend.to_host(z[ns : 2 * ns]).astype(np.float64, copy=False) * inv_sqrt_ms
                if is_unstruct or hasattr(m, "free_s_idx"):
                    n_all_s = int(getattr(m, "n_solid_all_dofs", ns))
                    u_full = np.zeros(n_all_s, dtype=np.float64)
                    v_full = np.zeros(n_all_s, dtype=np.float64)
                    u_full[m.free_s_idx] = u_ph
                    v_full[m.free_s_idx] = v_ph
                else:
                    u_full, v_full = u_ph, v_ph
                if is_unstruct:
                    u1_h, u2_h = u_full[0::dim], u_full[1::dim]
                    v1_h, v2_h = v_full[0::dim], v_full[1::dim]
                    if dim == 3:
                        u3_h, v3_h = u_full[2::3], v_full[2::3]
                elif dim == 3:
                    shape_s = (m.Ny_s, m.Nz, m.Nx)
                    u1_h = u_full[0::3].reshape(shape_s)
                    u2_h = u_full[1::3].reshape(shape_s)
                    u3_h = u_full[2::3].reshape(shape_s)
                    v1_h = v_full[0::3].reshape(shape_s)
                    v2_h = v_full[1::3].reshape(shape_s)
                    v3_h = v_full[2::3].reshape(shape_s)
                else:
                    u1_h = u_full[0::2].reshape(m.Ny_s, m.Nx)
                    u2_h = u_full[1::2].reshape(m.Ny_s, m.Nx)
                    v1_h = v_full[0::2].reshape(m.Ny_s, m.Nx)
                    v2_h = v_full[1::2].reshape(m.Ny_s, m.Nx)
            if m.Ny_f > 0:
                p_full = np.zeros(m.n_fluid_all_dofs, dtype=np.float64)
                if np_ > 0:
                    p_free = (
                        backend.to_host(z[2 * ns + np_ :]).astype(np.float64, copy=False)
                        * inv_sqrt_mp
                    )
                    p_full[ops.free_p_idx] = p_free
                if ops.pres_vec is not None and gk != 0.0:
                    p_full += gk * ops.pres_vec
                if is_unstruct:
                    p_h = p_full
                elif dim == 3:
                    p_h = p_full.reshape(m.Ny_f, m.Nz, m.Nx)
                else:
                    p_h = p_full.reshape(m.Ny_f, m.Nx)
            kw: dict[str, Any] = {"u1": u1_h, "u2": u2_h, "v1": v1_h, "v2": v2_h, "p": p_h}
            if dim == 3:
                kw["u3"] = u3_h
                kw["v3"] = v3_h
            vtk_writer.write_step(step_idx, step_idx * dt, **kw)

        g0 = float(pres_g_steps[0]) if pres_g_steps is not None else 0.0
        I0 = float(pres_I_steps[0]) if pres_I_steps is not None else 0.0
        _record_sample(g0, I0, into_row0=True)
        _emit_vtk(0, g0)

        check_every = report_interval if report_interval > 0 else max(1, n_steps // 10)
        log = log_func or (lambda _msg: None)
        used_cuda_graphs = False

        def _is_int32_csr(mat: Any) -> bool:
            if mat is None:
                return True
            return bool(mat.indptr.dtype == np.int32 and mat.indices.dtype == np.int32)

        can_use_gpu_graph = (
            isinstance(backend, _CupyBackend)
            and bool(cuda_graphs)
            and not (want_energy and ops.pres_vec is not None)
            and _is_int32_csr(ks_op)
            and _is_int32_csr(ds_op)
            and _is_int32_csr(kp_op_w)
            and _is_int32_csr(dp_op)
            and _is_int32_csr(c_op)
            and _is_int32_csr(ct_op)
            and _is_int32_csr(sensor_op)
            and _is_int32_csr(mp_op)
            and _is_int32_csr(kp_op_e)
        )
        if can_use_gpu_graph:
            from wavesimfem.reporting import warn

            assert isinstance(backend, _CupyBackend)
            kernels = backend._csr_graph_kernels()
            rkl_kernels = backend._csr_rkl2_kernels()
            threads = 256
            grid_s_sw = ((ns + 31) // 32,) if ns > 0 else (1,)
            grid_p_sw = ((np_ + 31) // 32,) if np_ > 0 else (1,)
            grid_tot = ((n_total + threads - 1) // threads,) if n_total > 0 else (1,)
            grid_sens = ((n_sensor_rows + threads - 1) // threads,) if n_sensor_rows > 0 else (1,)

            src_cols = int(src_table.shape[2])
            d_src_table = backend.from_host(src_table.reshape(-1))
            d_step = xp.zeros(1, dtype=xp.int32)
            d_row = xp.zeros(1, dtype=xp.int32)
            dummy_vec = backend.zeros(1)
            dummy_i32 = xp.zeros(1, dtype=xp.int32)

            def _csr_args(mat: Any) -> tuple[Any, Any, Any, int]:
                if mat is None or mat.nnz == 0:
                    return dummy_i32, dummy_i32, dummy_vec, 0
                return mat.indptr, mat.indices, mat.data, 1

            ks_ip, ks_ix, ks_da, has_ks = _csr_args(ks_op)
            ds_ip, ds_ix, ds_da, has_ds = _csr_args(ds_op)
            kp_ip, kp_ix, kp_da, has_kp = _csr_args(kp_op_w)
            dp_ip, dp_ix, dp_da, has_dp = _csr_args(dp_op)
            c_ip, c_ix, c_da, has_c = _csr_args(c_op)
            ct_ip, ct_ix, ct_da, has_ct = _csr_args(ct_op)
            sens_ip, sens_ix, sens_da, has_sens = _csr_args(sensor_op)
            mp_ip, mp_ix, mp_da, has_mp = _csr_args(mp_op)
            kpe_ip, kpe_ix, kpe_da, has_kpe = _csr_args(kp_op_e)

            sens_state_arg = sens_state if sens_state.size > 0 else dummy_vec
            fs_arg = fs_dev if fs_dev is not None else dummy_vec
            fp0_arg = fp0_dev if fp0_dev is not None else dummy_vec
            fpd_arg = fpd_dev if fpd_dev is not None else dummy_vec
            h0_arg = h0_dev if h0_dev is not None else dummy_vec
            s_pres_arg = s_pres_dev if s_pres_dev is not None else dummy_vec
            pres_steps_host = (
                pres_g_steps
                if obs == "pressure"
                else (pres_I_steps if obs == "particle_velocity" else None)
            )
            has_pres_sens = int(s_pres_dev is not None and pres_steps_host is not None)
            d_pres_steps = (
                backend.from_host(pres_steps_host)
                if (has_pres_sens and pres_steps_host is not None)
                else dummy_vec
            )
            dt_sixth_val = dt_scalar(dt / 6.0)
            h_vals = (dt_scalar(0.5 * dt), dt_scalar(0.5 * dt), dt_scalar(dt), dt_scalar(0.0))

            # RKL2 scratch slices reusing z_stage / z_total / z_deriv
            # Solid: L0 = z_stage[:ns], ring = (z_stage[ns:2*ns], z_total[ns:2*ns], z_deriv[ns:2*ns])
            # Fluid: L0 = z_stage[2*ns:2*ns+np_], ring = (z_stage[2*ns+np_:], z_total[2*ns+np_:], z_deriv[2*ns+np_:])
            backend.synchronize()
            active_stream = xp.cuda.Stream(non_blocking=True)
            with active_stream:

                def _launch_rkl2_half(
                    s_cnt: int,
                    coeffs: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
                    d_ip: Any,
                    d_ix: Any,
                    d_da: Any,
                    has_d: int,
                    y0: Any,
                    l0: Any,
                    ring_bufs: tuple[Any, Any, Any],
                    n_dim: int,
                    grid_sw: tuple[int],
                ) -> None:
                    if s_cnt < 3 or n_dim == 0 or coeffs is None:
                        return
                    mu_t1, mu, nu, mu_t, gamma_t = coeffs
                    jm2 = y0
                    jm1 = y0
                    r_next = 0
                    for j in range(1, s_cnt + 1):
                        is_first = 1 if j == 1 else 0
                        if j == 1:
                            out = ring_bufs[0]
                            r_next = 1
                            mu_j = dt_scalar(1.0)
                            nu_j = dt_scalar(0.0)
                            c_y0 = dt_scalar(0.0)
                            c_lcur = dt_scalar(mu_t1 * dt_half)
                            c_l0 = dt_scalar(0.0)
                        else:
                            idx_j = j - 2
                            if j == s_cnt:
                                out = y0
                            else:
                                out = ring_bufs[r_next]
                                r_next = (r_next + 1) % 3
                            mu_j = dt_scalar(mu[idx_j])
                            nu_j = dt_scalar(nu[idx_j])
                            c_y0 = dt_scalar(1.0 - mu[idx_j] - nu[idx_j])
                            c_lcur = dt_scalar(mu_t[idx_j] * dt_half)
                            c_l0 = dt_scalar(gamma_t[idx_j] * dt_half)
                        rkl_kernels["rkl2_stage"](
                            grid_sw,
                            (threads,),
                            (
                                d_ip,
                                d_ix,
                                d_da,
                                y0,
                                l0,
                                jm1,
                                jm2,
                                out,
                                np.int32(is_first),
                                mu_j,
                                nu_j,
                                c_y0,
                                c_lcur,
                                c_l0,
                                np.int32(has_d),
                                np.int32(n_dim),
                            ),
                        )
                        jm2 = jm1
                        jm1 = out

                def _launch_one_step(s_off: int) -> None:
                    if s_s >= 3 and ns > 0:
                        _launch_rkl2_half(
                            s_s,
                            rkl_s,
                            ds_ip,
                            ds_ix,
                            ds_da,
                            has_ds,
                            z[ns : 2 * ns],
                            z_stage[:ns],
                            (z_stage[ns : 2 * ns], z_total[ns : 2 * ns], z_deriv[ns : 2 * ns]),
                            ns,
                            grid_s_sw,
                        )
                    if s_p >= 3 and np_ > 0:
                        _launch_rkl2_half(
                            s_p,
                            rkl_p,
                            dp_ip,
                            dp_ix,
                            dp_da,
                            has_dp,
                            z[2 * ns + np_ :],
                            z_stage[2 * ns : 2 * ns + np_],
                            (
                                z_stage[2 * ns + np_ :],
                                z_total[2 * ns + np_ :],
                                z_deriv[2 * ns + np_ :],
                            ),
                            np_,
                            grid_p_sw,
                        )
                    stage = z
                    for s_i in range(4):
                        if ns > 0:
                            rkl_kernels["wave_solid_rhs"](
                                grid_s_sw,
                                (threads,),
                                (
                                    ks_ip,
                                    ks_ix,
                                    ks_da,
                                    c_ip,
                                    c_ix,
                                    c_da,
                                    stage[:ns],
                                    stage[ns : 2 * ns],
                                    stage[2 * ns + np_ :] if np_ > 0 else dummy_vec,
                                    fs_arg,
                                    d_src_table,
                                    d_step,
                                    np.int32(s_off),
                                    np.int32(s_i),
                                    np.int32(src_cols),
                                    np.int32(has_ks),
                                    np.int32(has_c),
                                    np.int32(1 if fs_dev is not None else 0),
                                    du_d,
                                    dv_d,
                                    np.int32(ns),
                                ),
                            )
                        if np_ > 0:
                            rkl_kernels["wave_fluid_rhs"](
                                grid_p_sw,
                                (threads,),
                                (
                                    kp_ip,
                                    kp_ix,
                                    kp_da,
                                    ct_ip,
                                    ct_ix,
                                    ct_da,
                                    stage[2 * ns : 2 * ns + np_],
                                    stage[2 * ns + np_ :],
                                    stage[ns : 2 * ns] if ns > 0 else dummy_vec,
                                    h0_arg,
                                    fp0_arg,
                                    fpd_arg,
                                    d_src_table,
                                    d_step,
                                    np.int32(s_off),
                                    np.int32(s_i),
                                    np.int32(src_cols),
                                    np.int32(has_kp),
                                    np.int32(has_ct),
                                    np.int32(1 if h0_dev is not None else 0),
                                    np.int32(1 if fp0_dev is not None else 0),
                                    np.int32(1 if fpd_dev is not None else 0),
                                    dz_d,
                                    dp_d,
                                    np.int32(np_),
                                ),
                            )
                        kernels["rk4_update"](
                            grid_tot,
                            (threads,),
                            (
                                z,
                                z_stage,
                                z_total,
                                z_deriv,
                                np.int32(s_i),
                                h_vals[s_i],
                                dt_sixth_val,
                                np.int32(n_total),
                            ),
                        )
                        stage = z_stage
                    if s_s >= 3 and ns > 0:
                        _launch_rkl2_half(
                            s_s,
                            rkl_s,
                            ds_ip,
                            ds_ix,
                            ds_da,
                            has_ds,
                            z[ns : 2 * ns],
                            z_stage[:ns],
                            (z_stage[ns : 2 * ns], z_total[ns : 2 * ns], z_deriv[ns : 2 * ns]),
                            ns,
                            grid_s_sw,
                        )
                    if s_p >= 3 and np_ > 0:
                        _launch_rkl2_half(
                            s_p,
                            rkl_p,
                            dp_ip,
                            dp_ix,
                            dp_da,
                            has_dp,
                            z[2 * ns + np_ :],
                            z_stage[2 * ns : 2 * ns + np_],
                            (
                                z_stage[2 * ns + np_ :],
                                z_total[2 * ns + np_ :],
                                z_deriv[2 * ns + np_ :],
                            ),
                            np_,
                            grid_p_sw,
                        )

                def _launch_record(step_off: int, row_off: int) -> None:
                    if n_sensor_rows > 0 and ring is not None:
                        kernels["write_sample"](
                            grid_sens,
                            (threads,),
                            (
                                sens_ip,
                                sens_ix,
                                sens_da,
                                sens_state_arg,
                                s_pres_arg,
                                d_pres_steps,
                                d_step,
                                d_row,
                                np.int32(step_off),
                                np.int32(row_off),
                                np.int32(has_sens),
                                np.int32(has_pres_sens),
                                ring,
                                np.int32(n_sensor_rows),
                            ),
                        )
                    if want_energy and e_ring is not None:
                        kernels["zero_energy"]((1,), (1,), (d_row, np.int32(row_off), e_ring))
                        if np_ > 0:
                            kernels["energy_accum"](
                                grid_p_sw,
                                (threads,),
                                (
                                    mp_ip,
                                    mp_ix,
                                    mp_da,
                                    kpe_ip,
                                    kpe_ix,
                                    kpe_da,
                                    z[2 * ns + np_ :],
                                    z[2 * ns : 2 * ns + np_],
                                    d_row,
                                    np.int32(row_off),
                                    np.int32(has_mp),
                                    np.int32(has_kpe),
                                    e_ring,
                                    np.int32(np_),
                                ),
                            )

                def _launch_bump(delta_steps: int, delta_rows: int) -> None:
                    kernels["bump"](
                        (1,),
                        (1,),
                        (d_step, d_row, np.int32(delta_steps), np.int32(delta_rows)),
                    )

                # Warmup and restore initial state cleanly
                _launch_one_step(0)
                _launch_record(1, 0)
                active_stream.synchronize()
                z.fill(0)
                if p0_dev is not None and np_ > 0:
                    z[2 * ns + np_ :] = p0_dev
                z_stage.fill(0)
                z_total.fill(0)
                z_deriv.fill(0)
                d_step.fill(0)
                d_row.fill(0)
                active_stream.synchronize()

                total_rec_samples = n_samples - 1
                kernels_per_step = max(
                    1,
                    2 * (s_s + s_p) + 4 * ((1 if ns > 0 else 0) + (1 if np_ > 0 else 0) + 1),
                )
                sample_graph = None
                batch_graph = None
                batch_samples = 1
                if total_rec_samples > 0 and sample_every * kernels_per_step <= 4096:
                    capturing = False
                    try:
                        max_batch_nodes = max(1, 4096 // max(1, sample_every * kernels_per_step))
                        target_batch = max(
                            1,
                            min(
                                chunk_rows,
                                total_rec_samples,
                                max(1, 64 // max(1, sample_every)),
                                max_batch_nodes,
                            ),
                        )
                        active_stream.begin_capture()
                        capturing = True
                        for s_off in range(sample_every):
                            _launch_one_step(s_off)
                        _launch_record(sample_every, 0)
                        _launch_bump(sample_every, 1)
                        sample_graph = active_stream.end_capture()
                        capturing = False
                        if target_batch > 1:
                            batch_samples = target_batch
                            active_stream.begin_capture()
                            capturing = True
                            for r_off in range(batch_samples):
                                base_off = r_off * sample_every
                                for k in range(sample_every):
                                    _launch_one_step(base_off + k)
                                _launch_record(base_off + sample_every, r_off)
                            _launch_bump(batch_samples * sample_every, batch_samples)
                            batch_graph = active_stream.end_capture()
                            capturing = False
                    except Exception as exc:
                        if capturing:
                            with contextlib.suppress(Exception):
                                active_stream.end_capture()
                        warn(
                            f"CSR RKL2-split CUDA Graph capture unavailable ({exc}); "
                            "falling back to direct CSR CUDA launches."
                        )
                        sample_graph = None
                        batch_graph = None
                        batch_samples = 1

                def _flush_gpu() -> None:
                    nonlocal pending, write_cursor
                    if pending == 0:
                        return
                    active_stream.synchronize()
                    count = pending
                    end = write_cursor + count
                    if ring is not None:
                        vals = backend.to_host(ring[:count])
                        if ncomp == 1:
                            histories[0][write_cursor:end] = vals
                        else:
                            for c_i in range(ncomp):
                                histories[c_i][write_cursor:end] = vals[:, c_i::ncomp]
                    if e_ring is not None:
                        fluid_energy[write_cursor:end] = backend.to_host(e_ring[:count]).astype(
                            np.float64, copy=False
                        )
                    write_cursor = end
                    pending = 0
                    d_row.fill(0)

                save_every_eff = max(1, int(save_every))
                next_vtk_step = save_every_eff if vtk_writer is not None else n_steps + 1
                next_report = check_every
                samples_done = 0
                last_vtk_step = 0
                t_loop = pytime.perf_counter()

                while samples_done < total_rec_samples:
                    remaining_total = total_rec_samples - samples_done
                    remaining_ring = chunk_rows - pending
                    step_base = samples_done * sample_every
                    steps_to_vtk = next_vtk_step - step_base
                    if (
                        batch_graph is not None
                        and remaining_total >= batch_samples
                        and remaining_ring >= batch_samples
                        and (vtk_writer is None or steps_to_vtk >= batch_samples * sample_every)
                    ):
                        batch_graph.launch(stream=active_stream)
                        used_cuda_graphs = True
                        samples_done += batch_samples
                        pending += batch_samples
                    elif sample_graph is not None and (
                        vtk_writer is None or steps_to_vtk >= sample_every
                    ):
                        sample_graph.launch(stream=active_stream)
                        used_cuda_graphs = True
                        samples_done += 1
                        pending += 1
                    else:
                        for s_off in range(sample_every):
                            _launch_one_step(s_off)
                            step_cur = step_base + s_off + 1
                            if vtk_writer is not None and step_cur == next_vtk_step:
                                active_stream.synchronize()
                                gk_v = (
                                    float(pres_g_steps[step_cur])
                                    if pres_g_steps is not None
                                    else 0.0
                                )
                                _emit_vtk(step_cur, gk_v)
                                last_vtk_step = step_cur
                                next_vtk_step += save_every_eff
                        _launch_record(sample_every, 0)
                        _launch_bump(sample_every, 1)
                        samples_done += 1
                        pending += 1

                    step_now = samples_done * sample_every
                    if vtk_writer is not None and step_now == next_vtk_step:
                        active_stream.synchronize()
                        gk_v = float(pres_g_steps[step_now]) if pres_g_steps is not None else 0.0
                        _emit_vtk(step_now, gk_v)
                        last_vtk_step = step_now
                        next_vtk_step += save_every_eff
                    if pending >= chunk_rows:
                        _flush_gpu()
                    if step_now >= next_report or samples_done == total_rec_samples:
                        _flush_gpu()
                        if not backend.all_finite(z):
                            raise FloatingPointError(
                                f"Non-finite GPU CSR RKL2-split state at step {step_now}/{n_steps}"
                            )
                        if report_interval > 0 and step_now >= next_report:
                            elapsed = pytime.perf_counter() - t_loop
                            eta = elapsed / step_now * (n_steps - step_now)
                            log(
                                f"  [{100.0 * step_now / n_steps:5.1f}%]  step {step_now}/{n_steps} "
                                f"(RKL2 s=({s_s},{s_p}))  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                            )
                            while next_report <= step_now:
                                next_report += check_every

                tail_base = total_rec_samples * sample_every
                for t_off in range(n_steps - tail_base):
                    _launch_one_step(t_off)
                if n_steps - tail_base > 0:
                    _launch_bump(n_steps - tail_base, 0)
                    active_stream.synchronize()
                    if not backend.all_finite(z):
                        raise FloatingPointError(
                            f"Non-finite GPU CSR RKL2-split state at step {n_steps}/{n_steps}"
                        )
                if vtk_writer is not None and last_vtk_step != n_steps:
                    active_stream.synchronize()
                    gk_v = float(pres_g_steps[n_steps]) if pres_g_steps is not None else 0.0
                    _emit_vtk(n_steps, gk_v)
                _flush_gpu()
                active_stream.synchronize()
                loop_seconds = pytime.perf_counter() - t_loop

            return CoupledExplicitRK4Result(
                times=times,
                histories=histories,
                fluid_energy=fluid_energy,
                loop_seconds=loop_seconds,
                used_cuda_graphs=used_cuda_graphs,
            )

        # Generic backend-agnostic path (CPU SciPy or fallback GPU without CUDA Graphs)
        def _rkl2_half_vec(
            y_vec: Any,
            d_op: Any,
            s_cnt: int,
            coeffs: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
        ) -> None:
            if s_cnt < 3 or d_op is None or coeffs is None or y_vec.size == 0:
                return
            mu_t1, mu, nu, mu_t, gamma_t = coeffs
            y0 = y_vec.copy()
            l0 = -backend.spmv(d_op, y0)
            y_jm2 = y0
            y_jm1 = y0 + dt_scalar(mu_t1 * dt_half) * l0
            for idx_j in range(s_cnt - 1):
                l_cur = -backend.spmv(d_op, y_jm1)
                y_j = (
                    dt_scalar(mu[idx_j]) * y_jm1
                    + dt_scalar(nu[idx_j]) * y_jm2
                    + dt_scalar(1.0 - mu[idx_j] - nu[idx_j]) * y0
                    + dt_scalar(mu_t[idx_j] * dt_half) * l_cur
                    + dt_scalar(gamma_t[idx_j] * dt_half) * l0
                )
                y_jm2 = y_jm1
                y_jm1 = y_j
            y_vec[:] = y_jm1

        def _wave_rhs_cpu(state_z: Any, s_row: np.ndarray) -> None:
            c0 = float(s_row[0])
            c_ig = float(s_row[1]) if len(s_row) >= 2 else 0.0
            c_dp = float(s_row[2]) if len(s_row) >= 3 else 0.0
            if ns > 0:
                du_d[:] = state_z[ns : 2 * ns]
                res_s = backend.spmv(ks_op, state_z[:ns])
                if c_op is not None:
                    res_s = res_s + backend.spmv(c_op, state_z[2 * ns + np_ :])
                if fs_dev is not None and c0 != 0.0:
                    xp.multiply(fs_dev, dt_scalar(c0), out=dv_d)
                    xp.subtract(dv_d, res_s, out=dv_d)
                else:
                    xp.negative(res_s, out=dv_d)
            if np_ > 0:
                dz_d[:] = state_z[2 * ns + np_ :]
                res_p = backend.spmv(kp_op_w, state_z[2 * ns : 2 * ns + np_])
                xp.negative(res_p, out=dp_d)
                if ct_op is not None:
                    xp.add(dp_d, backend.spmv(ct_op, state_z[ns : 2 * ns]), out=dp_d)
                if h0_dev is not None:
                    xp.add(dp_d, h0_dev, out=dp_d)
                if fp0_dev is not None and c_ig != 0.0:
                    backend.add_scaled(dp_d, c_ig, fp0_dev, scr_p)
                if fpd_dev is not None and c_dp != 0.0:
                    backend.add_scaled(dp_d, c_dp, fpd_dev, scr_p)

        h_list = (0.5 * dt, 0.5 * dt, dt, 0.0)
        t_loop = pytime.perf_counter()
        for step_idx in range(n_steps):
            if s_s >= 3 and ns > 0:
                _rkl2_half_vec(z[ns : 2 * ns], ds_op, s_s, rkl_s)
            if s_p >= 3 and np_ > 0:
                _rkl2_half_vec(z[2 * ns + np_ :], dp_op, s_p, rkl_p)

            st = src_table[step_idx]
            stage = z
            for s_i, (_, weight) in enumerate(_RK4_STAGES):
                _wave_rhs_cpu(stage, st[s_i])
                if s_i == 0:
                    z_total[:] = z_deriv
                elif weight == 1.0:
                    backend.add_inplace(z_total, z_deriv)
                else:
                    backend.add_scaled(z_total, weight, z_deriv, z_scratch)
                if s_i < 3:
                    backend.axpy(z_stage, z, h_list[s_i], z_deriv)
                    stage = z_stage
            backend.add_scaled(z, dt / 6.0, z_total, z_scratch)

            if s_s >= 3 and ns > 0:
                _rkl2_half_vec(z[ns : 2 * ns], ds_op, s_s, rkl_s)
            if s_p >= 3 and np_ > 0:
                _rkl2_half_vec(z[2 * ns + np_ :], dp_op, s_p, rkl_p)

            step = step_idx + 1
            gk = float(pres_g_steps[step]) if pres_g_steps is not None else 0.0
            Ik = float(pres_I_steps[step]) if pres_I_steps is not None else 0.0
            if step % sample_every == 0:
                _record_sample(gk, Ik)
            if vtk_writer is not None and (step % save_every == 0 or step == n_steps):
                _emit_vtk(step, gk)
            if step % check_every == 0 or step == n_steps:
                if not backend.all_finite(z):
                    raise FloatingPointError(
                        f"Non-finite CSR RKL2-split state at step {step}/{n_steps}"
                    )
                if report_interval > 0 and step % check_every == 0:
                    elapsed = pytime.perf_counter() - t_loop
                    eta = elapsed / step * (n_steps - step)
                    log(
                        f"  [{100.0 * step / n_steps:5.1f}%]  step {step}/{n_steps} "
                        f"(RKL2 s=({s_s},{s_p}))  elapsed {elapsed:.1f}s  ETA {eta:.1f}s"
                    )
        _flush()
        backend.synchronize()
        loop_seconds = pytime.perf_counter() - t_loop

    return CoupledExplicitRK4Result(
        times=times,
        histories=histories,
        fluid_energy=fluid_energy,
        loop_seconds=loop_seconds,
        used_cuda_graphs=used_cuda_graphs,
    )
