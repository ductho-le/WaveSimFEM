"""2-pass dimension-split additive seam halo exchanges for host and CUDA arrays."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from wavesimfem.matrix_free._mpi.comm import _TAG_XM, _TAG_XP, _TAG_ZM, _TAG_ZP

if TYPE_CHECKING:
    from wavesimfem.matrix_free._mpi.decomp import CartesianDecomp3D


def _halo_exchange_add_host(arr: np.ndarray, decomp: CartesianDecomp3D, comm: Any) -> None:
    """In-place exact 2-pass additive seam halo exchange on ``(Ny, Nz_loc, Nx_loc)``."""
    _halo_exchange_add_host_many((arr,), decomp, comm)


def _halo_exchange_add_host_many(
    arrs: Sequence[np.ndarray], decomp: CartesianDecomp3D, comm: Any
) -> None:
    """In-place exact 2-pass additive seam halo exchange packed across 3D host arrays."""
    active = [a for a in arrs if a is not None and a.size > 0]
    if not active or decomp.size == 1:
        return
    dtype = active[0].dtype
    nz = int(active[0].shape[1])
    nx = int(active[0].shape[2])
    ny_tot = sum(int(a.shape[0]) for a in active)

    # Pass 1: x-faces packed into (sum(Ny_i), Nz_loc)
    if decomp.px > 1 and (decomp.nbr_xm >= 0 or decomp.nbr_xp >= 0):
        reqs = []
        recv_xm = np.empty((ny_tot, nz), dtype=dtype) if decomp.nbr_xm >= 0 else None
        recv_xp = np.empty((ny_tot, nz), dtype=dtype) if decomp.nbr_xp >= 0 else None
        if recv_xm is not None:
            reqs.append(comm.Irecv(recv_xm, source=decomp.nbr_xm, tag=_TAG_XP))
        if recv_xp is not None:
            reqs.append(comm.Irecv(recv_xp, source=decomp.nbr_xp, tag=_TAG_XM))
        if decomp.nbr_xm >= 0:
            send_xm = np.empty((ny_tot, nz), dtype=dtype)
            off = 0
            for a in active:
                ny = int(a.shape[0])
                send_xm[off : off + ny] = a[:, :, 0]
                off += ny
            reqs.append(comm.Isend(send_xm, dest=decomp.nbr_xm, tag=_TAG_XM))
        if decomp.nbr_xp >= 0:
            send_xp = np.empty((ny_tot, nz), dtype=dtype)
            off = 0
            for a in active:
                ny = int(a.shape[0])
                send_xp[off : off + ny] = a[:, :, -1]
                off += ny
            reqs.append(comm.Isend(send_xp, dest=decomp.nbr_xp, tag=_TAG_XP))
        comm.Waitall(reqs)
        if recv_xm is not None:
            off = 0
            for a in active:
                ny = int(a.shape[0])
                a[:, :, 0] += recv_xm[off : off + ny]
                off += ny
        if recv_xp is not None:
            off = 0
            for a in active:
                ny = int(a.shape[0])
                a[:, :, -1] += recv_xp[off : off + ny]
                off += ny

    # Pass 2: z-faces packed into (sum(Ny_i), Nx_loc) — sums all 4-way corner edges
    if decomp.pz > 1 and (decomp.nbr_zm >= 0 or decomp.nbr_zp >= 0):
        reqs = []
        recv_zm = np.empty((ny_tot, nx), dtype=dtype) if decomp.nbr_zm >= 0 else None
        recv_zp = np.empty((ny_tot, nx), dtype=dtype) if decomp.nbr_zp >= 0 else None
        if recv_zm is not None:
            reqs.append(comm.Irecv(recv_zm, source=decomp.nbr_zm, tag=_TAG_ZP))
        if recv_zp is not None:
            reqs.append(comm.Irecv(recv_zp, source=decomp.nbr_zp, tag=_TAG_ZM))
        if decomp.nbr_zm >= 0:
            send_zm = np.empty((ny_tot, nx), dtype=dtype)
            off = 0
            for a in active:
                ny = int(a.shape[0])
                send_zm[off : off + ny] = a[:, 0, :]
                off += ny
            reqs.append(comm.Isend(send_zm, dest=decomp.nbr_zm, tag=_TAG_ZM))
        if decomp.nbr_zp >= 0:
            send_zp = np.empty((ny_tot, nx), dtype=dtype)
            off = 0
            for a in active:
                ny = int(a.shape[0])
                send_zp[off : off + ny] = a[:, -1, :]
                off += ny
            reqs.append(comm.Isend(send_zp, dest=decomp.nbr_zp, tag=_TAG_ZP))
        comm.Waitall(reqs)
        if recv_zm is not None:
            off = 0
            for a in active:
                ny = int(a.shape[0])
                a[:, 0, :] += recv_zm[off : off + ny]
                off += ny
        if recv_zp is not None:
            off = 0
            for a in active:
                ny = int(a.shape[0])
                a[:, -1, :] += recv_zp[off : off + ny]
                off += ny


_GpuHaloBuffers = tuple[Any, Any, Any, Any, Any, Any, Any, Any]


def _get_gpu_halo_buffers(
    scratch: dict[tuple[Any, ...], _GpuHaloBuffers] | None,
    key: tuple[Any, ...],
    shape: tuple[int, int],
    dtype: Any,
    *,
    need_m: bool,
    need_p: bool,
    cuda_aware: bool,
) -> _GpuHaloBuffers:
    """Return reusable (d_sm, d_sp, d_rm, d_rp, h_sm, h_sp, h_rm, h_rp) halo buffers."""
    import cupy as cp

    if scratch is not None and key in scratch:
        return scratch[key]
    d_sm = cp.empty(shape, dtype=dtype) if need_m else None
    d_sp = cp.empty(shape, dtype=dtype) if need_p else None
    d_rm = cp.empty(shape, dtype=dtype) if need_m else None
    d_rp = cp.empty(shape, dtype=dtype) if need_p else None
    if cuda_aware:
        h_sm = h_sp = h_rm = h_rp = None
    else:
        h_sm = np.empty(shape, dtype=dtype) if need_m else None
        h_sp = np.empty(shape, dtype=dtype) if need_p else None
        h_rm = np.empty(shape, dtype=dtype) if need_m else None
        h_rp = np.empty(shape, dtype=dtype) if need_p else None
    bufs = (d_sm, d_sp, d_rm, d_rp, h_sm, h_sp, h_rm, h_rp)
    if scratch is not None:
        scratch[key] = bufs
    return bufs


def _halo_exchange_add_gpu(
    arr: Any, decomp: CartesianDecomp3D, comm: Any, *, cuda_aware: bool
) -> None:
    """In-place 2-pass additive seam halo exchange on a CuPy ``(Ny, Nz_loc, Nx_loc)`` array."""
    _halo_exchange_add_gpu_many((arr,), decomp, comm, cuda_aware=cuda_aware)


def _halo_exchange_add_gpu_many(
    arrs: Sequence[Any],
    decomp: CartesianDecomp3D,
    comm: Any,
    *,
    cuda_aware: bool,
    scratch: dict[tuple[Any, ...], _GpuHaloBuffers] | None = None,
) -> None:
    """In-place packed 2-pass additive seam halo exchange across 3D CuPy arrays.

    Packing ``(r1, r2, r3, rp)`` into one contiguous ``(sum(Ny_i), Nz_loc)`` /
    ``(sum(Ny_i), Nx_loc)`` transfer per pass reduces GPU-MPI barriers 4x on
    coupled 2D Cartesian grids while preserving exact 4-way corner summation.
    """
    import cupy as cp

    active = [a for a in arrs if a is not None and a.size > 0]
    if not active or decomp.size == 1:
        return
    dtype = active[0].dtype
    nz = int(active[0].shape[1])
    nx = int(active[0].shape[2])
    ny_tot = sum(int(a.shape[0]) for a in active)
    stream = cp.cuda.get_current_stream()

    # Pass 1: x-faces
    if decomp.px > 1 and (decomp.nbr_xm >= 0 or decomp.nbr_xp >= 0):
        need_xm = decomp.nbr_xm >= 0
        need_xp = decomp.nbr_xp >= 0
        d_sxm, d_sxp, d_rxm, d_rxp, h_sxm, h_sxp, h_rxm, h_rxp = _get_gpu_halo_buffers(
            scratch,
            ("x", ny_tot, nz, dtype.str, need_xm, need_xp, cuda_aware),
            (ny_tot, nz),
            dtype,
            need_m=need_xm,
            need_p=need_xp,
            cuda_aware=cuda_aware,
        )
        off = 0
        for a in active:
            ny = int(a.shape[0])
            if d_sxm is not None:
                d_sxm[off : off + ny] = a[:, :, 0]
            if d_sxp is not None:
                d_sxp[off : off + ny] = a[:, :, -1]
            off += ny
        if cuda_aware:
            stream.synchronize()
            reqs = []
            if d_rxm is not None:
                reqs.append(comm.Irecv(d_rxm, source=decomp.nbr_xm, tag=_TAG_XP))
            if d_rxp is not None:
                reqs.append(comm.Irecv(d_rxp, source=decomp.nbr_xp, tag=_TAG_XM))
            if d_sxm is not None:
                reqs.append(comm.Isend(d_sxm, dest=decomp.nbr_xm, tag=_TAG_XM))
            if d_sxp is not None:
                reqs.append(comm.Isend(d_sxp, dest=decomp.nbr_xp, tag=_TAG_XP))
            comm.Waitall(reqs)
        else:
            if d_sxm is not None:
                d_sxm.get(stream=stream, out=h_sxm, blocking=False)
            if d_sxp is not None:
                d_sxp.get(stream=stream, out=h_sxp, blocking=False)
            stream.synchronize()
            reqs = []
            if h_rxm is not None:
                reqs.append(comm.Irecv(h_rxm, source=decomp.nbr_xm, tag=_TAG_XP))
            if h_rxp is not None:
                reqs.append(comm.Irecv(h_rxp, source=decomp.nbr_xp, tag=_TAG_XM))
            if h_sxm is not None:
                reqs.append(comm.Isend(h_sxm, dest=decomp.nbr_xm, tag=_TAG_XM))
            if h_sxp is not None:
                reqs.append(comm.Isend(h_sxp, dest=decomp.nbr_xp, tag=_TAG_XP))
            comm.Waitall(reqs)
            if d_rxm is not None:
                d_rxm.set(h_rxm, stream=stream)
            if d_rxp is not None:
                d_rxp.set(h_rxp, stream=stream)
        off = 0
        for a in active:
            ny = int(a.shape[0])
            if d_rxm is not None:
                a[:, :, 0] += d_rxm[off : off + ny]
            if d_rxp is not None:
                a[:, :, -1] += d_rxp[off : off + ny]
            off += ny

    # Pass 2: z-faces (automatically sums all 4-way corner edges!)
    if decomp.pz > 1 and (decomp.nbr_zm >= 0 or decomp.nbr_zp >= 0):
        need_zm = decomp.nbr_zm >= 0
        need_zp = decomp.nbr_zp >= 0
        d_szm, d_szp, d_rzm, d_rzp, h_szm, h_szp, h_rzm, h_rzp = _get_gpu_halo_buffers(
            scratch,
            ("z", ny_tot, nx, dtype.str, need_zm, need_zp, cuda_aware),
            (ny_tot, nx),
            dtype,
            need_m=need_zm,
            need_p=need_zp,
            cuda_aware=cuda_aware,
        )
        off = 0
        for a in active:
            ny = int(a.shape[0])
            if d_szm is not None:
                d_szm[off : off + ny] = a[:, 0, :]
            if d_szp is not None:
                d_szp[off : off + ny] = a[:, -1, :]
            off += ny
        if cuda_aware:
            stream.synchronize()
            reqs = []
            if d_rzm is not None:
                reqs.append(comm.Irecv(d_rzm, source=decomp.nbr_zm, tag=_TAG_ZP))
            if d_rzp is not None:
                reqs.append(comm.Irecv(d_rzp, source=decomp.nbr_zp, tag=_TAG_ZM))
            if d_szm is not None:
                reqs.append(comm.Isend(d_szm, dest=decomp.nbr_zm, tag=_TAG_ZM))
            if d_szp is not None:
                reqs.append(comm.Isend(d_szp, dest=decomp.nbr_zp, tag=_TAG_ZP))
            comm.Waitall(reqs)
        else:
            if d_szm is not None:
                d_szm.get(stream=stream, out=h_szm, blocking=False)
            if d_szp is not None:
                d_szp.get(stream=stream, out=h_szp, blocking=False)
            stream.synchronize()
            reqs = []
            if h_rzm is not None:
                reqs.append(comm.Irecv(h_rzm, source=decomp.nbr_zm, tag=_TAG_ZP))
            if h_rzp is not None:
                reqs.append(comm.Irecv(h_rzp, source=decomp.nbr_zp, tag=_TAG_ZM))
            if h_szm is not None:
                reqs.append(comm.Isend(h_szm, dest=decomp.nbr_zm, tag=_TAG_ZM))
            if h_szp is not None:
                reqs.append(comm.Isend(h_szp, dest=decomp.nbr_zp, tag=_TAG_ZP))
            comm.Waitall(reqs)
            if d_rzm is not None:
                d_rzm.set(h_rzm, stream=stream)
            if d_rzp is not None:
                d_rzp.set(h_rzp, stream=stream)
        off = 0
        for a in active:
            ny = int(a.shape[0])
            if d_rzm is not None:
                a[:, 0, :] += d_rzm[off : off + ny]
            if d_rzp is not None:
                a[:, -1, :] += d_rzp[off : off + ny]
            off += ny
