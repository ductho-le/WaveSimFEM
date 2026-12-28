"""Array backends, fused CSR CUDA kernels, and result dataclasses for CSR solvers."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import numpy as np
import scipy.sparse as sp

if TYPE_CHECKING:
    from wavesimfem.device import DeviceInfo

CsrLike: TypeAlias = sp.spmatrix | sp.sparray | tuple[np.ndarray, np.ndarray, np.ndarray]
SnapshotCallback: TypeAlias = Callable[[int, float, np.ndarray], None]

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
        self._det_spmv_kernel: Any = None

    def context(self) -> contextlib.AbstractContextManager[Any]:
        return cast(contextlib.AbstractContextManager[Any], self.xp.cuda.Device(self.device_id))

    def synchronize(self) -> None:
        self.xp.cuda.get_current_stream().synchronize()

    def csr(self, matrix: sp.csr_matrix) -> Any:
        return self._cpsp.csr_matrix(matrix.astype(self.dtype, copy=False))

    def to_host(self, array: Any) -> np.ndarray:
        return cast(np.ndarray, self.xp.asnumpy(array))

    def _get_det_spmv_kernel(self) -> Any:
        """Compile and cache the deterministic 8-lane sub-warp CSR SpMV RawKernel."""
        if self._det_spmv_kernel is not None:
            return self._det_spmv_kernel
        raw_kernel = getattr(self.xp, "RawKernel", None)
        if raw_kernel is None:
            return None
        t = "float" if self.dtype == np.dtype(np.float32) else "double"
        suf = "f32" if t == "float" else "f64"
        self._det_spmv_kernel = raw_kernel(
            f"""
            extern "C" __global__ void wavesim_det_csr_spmv_{suf}(
                const int* __restrict__ indptr,
                const int* __restrict__ indices,
                const {t}* __restrict__ data,
                const {t}* __restrict__ x,
                {t}* __restrict__ y,
                int n_rows
            ) {{
                int row = (blockIdx.x << 5) + (threadIdx.x >> 3);
                int lane = threadIdx.x & 7;
                if (row >= n_rows) return;
                int r0 = indptr[row];
                int r1 = indptr[row + 1];
                {t} sum = ({t})0.0;
                for (int k = r0 + lane; k < r1; k += 8) {{
                    sum += data[k] * x[indices[k]];
                }}
                unsigned submask = 0xFFu << (threadIdx.x & 24);
                sum += __shfl_down_sync(submask, sum, 4, 8);
                sum += __shfl_down_sync(submask, sum, 2, 8);
                sum += __shfl_down_sync(submask, sum, 1, 8);
                if (lane == 0) {{
                    y[row] = sum;
                }}
            }}
            """,
            f"wavesim_det_csr_spmv_{suf}",
        )
        return self._det_spmv_kernel

    def spmv(self, matrix: Any, vector: Any) -> Any:
        """Deterministic sub-warp CSR SpMV (zero atomics, bit-identical across runs)."""
        kernel = self._get_det_spmv_kernel()
        if (
            kernel is not None
            and getattr(matrix, "format", None) == "csr"
            and getattr(vector, "ndim", 0) == 1
            and matrix.dtype == self.dtype
            and matrix.indptr.dtype == np.int32
            and matrix.indices.dtype == np.int32
        ):
            n_rows, n_cols = matrix.shape
            if vector.shape[0] != n_cols:
                raise ValueError(
                    f"Dimension mismatch in CSR spmv: matrix {matrix.shape} vs vector {vector.shape}"
                )
            if n_rows == 0:
                return self.xp.empty(0, dtype=self.dtype)
            if matrix.nnz == 0:
                return self.xp.zeros(n_rows, dtype=self.dtype)
            x = self.xp.ascontiguousarray(vector, dtype=self.dtype)
            out = self.xp.empty(n_rows, dtype=self.dtype)
            kernel(
                ((n_rows + 31) // 32,),
                (256,),
                (matrix.indptr, matrix.indices, matrix.data, x, out, np.int32(n_rows)),
            )
            return out
        return matrix @ vector

    def axpy(self, out: Any, x: Any, a: float, y: Any) -> None:
        self._axpy_kernel(x, self.dtype.type(a), y, out)

    def add_scaled(self, acc: Any, a: float, y: Any, scratch: Any = None) -> None:
        self._add_scaled_kernel(self.dtype.type(a), y, acc)

    def _csr_graph_kernels(self) -> dict[str, Any]:
        """Compile and cache zero-allocation fused CSR RK4 kernels for CUDA Graphs."""
        cached: dict[str, Any] | None = getattr(self, "_graph_kernels", None)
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
            int has_mpnnz, int has_kpnnz,
            {t}* __restrict__ block_sums,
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
                block_sums[(long long)blockIdx.x * 2LL] = bep;
                block_sums[(long long)blockIdx.x * 2LL + 1LL] = bek;
            }}
        }}

        __global__ void wavesim_csr_energy_finalize_{suf}(
            const {t}* __restrict__ block_sums,
            int n_blocks,
            const int* __restrict__ d_row,
            int row_off,
            {t}* __restrict__ e_ring
        ) {{
            __shared__ {t} sh_ep[256];
            __shared__ {t} sh_ek[256];
            int tid = threadIdx.x;
            {t} ep = ({t})0.0;
            {t} ek = ({t})0.0;
            for (int b = tid; b < n_blocks; b += 256) {{
                ep += block_sums[(long long)b * 2LL];
                ek += block_sums[(long long)b * 2LL + 1LL];
            }}
            sh_ep[tid] = ep;
            sh_ek[tid] = ek;
            __syncthreads();
            for (int s = 128; s > 0; s >>= 1) {{
                if (tid < s) {{
                    sh_ep[tid] += sh_ep[tid + s];
                    sh_ek[tid] += sh_ek[tid + s];
                }}
                __syncthreads();
            }}
            if (tid == 0) {{
                long long out_row = (long long)d_row[0] + (long long)row_off;
                e_ring[out_row * 2LL] = sh_ep[0];
                e_ring[out_row * 2LL + 1LL] = sh_ek[0];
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
            "energy_finalize": mod.get_function(f"wavesim_csr_energy_finalize_{suf}"),
            "bump": mod.get_function(f"wavesim_csr_bump_{suf}"),
        }
        self._graph_kernels = cached
        return cached

    def _csr_rkl2_kernels(self) -> dict[str, Any]:
        """Compile and cache fused CSR Proposition 2 RKL2-split kernels for CUDA Graphs."""
        cached: dict[str, Any] | None = getattr(self, "_rkl2_kernels", None)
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
        cached: dict[str, Any] | None = getattr(self, "_lts_kernels", None)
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
        csr_mat = sp.csr_matrix((data, indices, indptr), shape=(inferred_rows, n_cols))
    else:
        csr_mat = sp.csr_matrix(matrix, copy=True)
    csr_mat.check_format(full_check=True)
    if np.iscomplexobj(csr_mat.data) or not np.isfinite(csr_mat.data).all():
        raise ValueError("CSR coefficients must be real and finite")
    return csr_mat


def _positive_float_parameter(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be finite and positive")
    try:
        val = float(cast(Any, value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be finite and positive") from exc
    if not (np.isfinite(val) and val > 0.0):
        raise ValueError(f"{name} must be finite and positive")
    return val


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


@dataclass(frozen=True)
class CoupledExplicitRK4Result:
    """Output of :func:`integrate_coupled_explicit_rk4`."""

    times: np.ndarray
    histories: list[np.ndarray]
    fluid_energy: np.ndarray
    loop_seconds: float
    used_cuda_graphs: bool = False
    fallbacks: tuple[str, ...] = ()
