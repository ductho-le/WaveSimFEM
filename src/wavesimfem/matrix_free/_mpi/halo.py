"""2-pass dimension-split additive seam halo exchanges for host and CUDA arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from wavesimfem.matrix_free._mpi.comm import _TAG_XM, _TAG_XP, _TAG_ZM, _TAG_ZP

if TYPE_CHECKING:
    from wavesimfem.matrix_free._mpi.decomp import CartesianDecomp3D


def _halo_exchange_add_host(arr: np.ndarray, decomp: CartesianDecomp3D, comm: Any) -> None:
    """In-place exact 2-pass additive seam halo exchange on ``(Ny, Nz_loc, Nx_loc)``."""
    if arr.size == 0 or decomp.size == 1:
        return
    # Pass 1: x-faces (Ny, Nz_loc)
    if decomp.px > 1 and (decomp.nbr_xm >= 0 or decomp.nbr_xp >= 0):
        reqs = []
        recv_xm = recv_xp = None
        if decomp.nbr_xm >= 0:
            recv_xm = np.empty(arr.shape[:2], dtype=arr.dtype)
            reqs.append(comm.Irecv(recv_xm, source=decomp.nbr_xm, tag=_TAG_XP))
        if decomp.nbr_xp >= 0:
            recv_xp = np.empty(arr.shape[:2], dtype=arr.dtype)
            reqs.append(comm.Irecv(recv_xp, source=decomp.nbr_xp, tag=_TAG_XM))
        if decomp.nbr_xm >= 0:
            reqs.append(
                comm.Isend(np.ascontiguousarray(arr[:, :, 0]), dest=decomp.nbr_xm, tag=_TAG_XM)
            )
        if decomp.nbr_xp >= 0:
            reqs.append(
                comm.Isend(np.ascontiguousarray(arr[:, :, -1]), dest=decomp.nbr_xp, tag=_TAG_XP)
            )
        comm.Waitall(reqs)
        if recv_xm is not None:
            arr[:, :, 0] += recv_xm
        if recv_xp is not None:
            arr[:, :, -1] += recv_xp

    # Pass 2: z-faces (Ny, Nx_loc) — automatically sums all 4-way corner edges!
    if decomp.pz > 1 and (decomp.nbr_zm >= 0 or decomp.nbr_zp >= 0):
        reqs = []
        recv_zm = recv_zp = None
        if decomp.nbr_zm >= 0:
            recv_zm = np.empty((arr.shape[0], arr.shape[2]), dtype=arr.dtype)
            reqs.append(comm.Irecv(recv_zm, source=decomp.nbr_zm, tag=_TAG_ZP))
        if decomp.nbr_zp >= 0:
            recv_zp = np.empty((arr.shape[0], arr.shape[2]), dtype=arr.dtype)
            reqs.append(comm.Irecv(recv_zp, source=decomp.nbr_zp, tag=_TAG_ZM))
        if decomp.nbr_zm >= 0:
            reqs.append(
                comm.Isend(np.ascontiguousarray(arr[:, 0, :]), dest=decomp.nbr_zm, tag=_TAG_ZM)
            )
        if decomp.nbr_zp >= 0:
            reqs.append(
                comm.Isend(np.ascontiguousarray(arr[:, -1, :]), dest=decomp.nbr_zp, tag=_TAG_ZP)
            )
        comm.Waitall(reqs)
        if recv_zm is not None:
            arr[:, 0, :] += recv_zm
        if recv_zp is not None:
            arr[:, -1, :] += recv_zp


def _halo_exchange_add_gpu(
    arr: Any, decomp: CartesianDecomp3D, comm: Any, *, cuda_aware: bool
) -> None:
    """In-place 2-pass additive seam halo exchange on a CuPy ``(Ny, Nz_loc, Nx_loc)`` array."""
    import cupy as cp

    if arr.size == 0 or decomp.size == 1:
        return
    # Pass 1: x-faces
    if decomp.px > 1 and (decomp.nbr_xm >= 0 or decomp.nbr_xp >= 0):
        s_xm = cp.ascontiguousarray(arr[:, :, 0]) if decomp.nbr_xm >= 0 else None
        s_xp = cp.ascontiguousarray(arr[:, :, -1]) if decomp.nbr_xp >= 0 else None
        if cuda_aware:
            cp.cuda.get_current_stream().synchronize()
            r_xm = cp.empty_like(s_xm) if s_xm is not None else None
            r_xp = cp.empty_like(s_xp) if s_xp is not None else None
            reqs = []
            if r_xm is not None:
                reqs.append(comm.Irecv(r_xm, source=decomp.nbr_xm, tag=_TAG_XP))
            if r_xp is not None:
                reqs.append(comm.Irecv(r_xp, source=decomp.nbr_xp, tag=_TAG_XM))
            if s_xm is not None:
                reqs.append(comm.Isend(s_xm, dest=decomp.nbr_xm, tag=_TAG_XM))
            if s_xp is not None:
                reqs.append(comm.Isend(s_xp, dest=decomp.nbr_xp, tag=_TAG_XP))
            comm.Waitall(reqs)
            if r_xm is not None:
                arr[:, :, 0] += r_xm
            if r_xp is not None:
                arr[:, :, -1] += r_xp
        else:
            h_sxm = cp.asnumpy(s_xm) if s_xm is not None else None
            h_sxp = cp.asnumpy(s_xp) if s_xp is not None else None
            h_rxm = np.empty_like(h_sxm) if h_sxm is not None else None
            h_rxp = np.empty_like(h_sxp) if h_sxp is not None else None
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
            if h_rxm is not None:
                arr[:, :, 0] += cp.asarray(h_rxm)
            if h_rxp is not None:
                arr[:, :, -1] += cp.asarray(h_rxp)

    # Pass 2: z-faces (automatically sums all 4-way corner edges!)
    if decomp.pz > 1 and (decomp.nbr_zm >= 0 or decomp.nbr_zp >= 0):
        s_zm = cp.ascontiguousarray(arr[:, 0, :]) if decomp.nbr_zm >= 0 else None
        s_zp = cp.ascontiguousarray(arr[:, -1, :]) if decomp.nbr_zp >= 0 else None
        if cuda_aware:
            cp.cuda.get_current_stream().synchronize()
            r_zm = cp.empty_like(s_zm) if s_zm is not None else None
            r_zp = cp.empty_like(s_zp) if s_zp is not None else None
            reqs = []
            if r_zm is not None:
                reqs.append(comm.Irecv(r_zm, source=decomp.nbr_zm, tag=_TAG_ZP))
            if r_zp is not None:
                reqs.append(comm.Irecv(r_zp, source=decomp.nbr_zp, tag=_TAG_ZM))
            if s_zm is not None:
                reqs.append(comm.Isend(s_zm, dest=decomp.nbr_zm, tag=_TAG_ZM))
            if s_zp is not None:
                reqs.append(comm.Isend(s_zp, dest=decomp.nbr_zp, tag=_TAG_ZP))
            comm.Waitall(reqs)
            if r_zm is not None:
                arr[:, 0, :] += r_zm
            if r_zp is not None:
                arr[:, -1, :] += r_zp
        else:
            h_szm = cp.asnumpy(s_zm) if s_zm is not None else None
            h_szp = cp.asnumpy(s_zp) if s_zp is not None else None
            h_rzm = np.empty_like(h_szm) if h_szm is not None else None
            h_rzp = np.empty_like(h_szp) if h_szp is not None else None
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
            if h_rzm is not None:
                arr[:, 0, :] += cp.asarray(h_rzm)
            if h_rzp is not None:
                arr[:, -1, :] += cp.asarray(h_rzp)
