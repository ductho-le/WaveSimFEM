"""Multi-GPU CUDA-aware MPI 3D Cartesian slab/pencil domain-decomposition engine (Q1-Q5).

Decomposes a global structured 3D collocated GLL grid ``(nx, nz)`` across a 1D
or 2D Cartesian process grid ``(Px, Pz)`` with ``P = Px * Pz`` ranks:
  - Strictly ``O(N_global / P)`` memory per rank (no global 3D arrays allocated)
  - Exact shared-seam global collocated GLL mass weights ``wx``, ``wz`` and
    exact 2-pass dimension-split additive residual halo exchange (``x`` then
    ``z``), automatically summing all 4-way corner edge lines to machine
    precision without explicit diagonal corner messages
  - Full support for periodic ``x``/``z`` ring halos, coupled fluid-solid
    interfaces, 21-component anisotropic & viscoelastic solids, 6-face solid
    Dirichlet & fluid radiation BCs, 3D ALID sponges, ``rk4`` & Proposition 2
    ``rkl2_split``, CPU & 8-color CUDA execution
  - Transparent support for both real ``mpi4py`` (with automatic CUDA-aware
    detection and safe host-staging fallback) and an in-process deterministic
    :class:`LocalMPIComm` for live multi-rank parity testing on single-GPU nodes
  - Native ParaView Parallel RectilinearGrid (``.pvtr`` + per-rank ``.vtr`` +
    ``.pvd``) wavefield exporter.
"""

from __future__ import annotations

import contextlib
import math
import os
import threading
import time as pytime
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from wavesimfem._publishing import (
    MatrixFreeAcousticResult,
    MatrixFreeSolveResult,
    package_solve_result,
)
from wavesimfem.config import (
    normalize_mpi_grid,
    normalize_subcycling,
    parse_and_resolve_config,
)
from wavesimfem.constitutive_3d import matrix_to_voigt21
from wavesimfem.device import CPU_DEVICE, DeviceInfo, ensure_cuda_dll_directories, select_device
from wavesimfem.materials import (
    _gll_1d,
    compute_mesh_layout,
    mesh_vertical_tolerance,
    resolve_quadrature,
    resolve_sensor_region,
    sampled_time_grid,
    structure_from_config,
)
from wavesimfem.matrix_free.bounds_3d import (
    matrix_free_certified_bounds_3d,
    matrix_free_gershgorin_bounds_3d,
)
from wavesimfem.matrix_free.cuda import _synced_stream
from wavesimfem.matrix_free.kernels._sem_gll_3d import (
    compile_sem_gll_3d_module,
    sem_gll_3d_block_size,
)
from wavesimfem.matrix_free.model import (
    RegionSlice,
    SlabSlice,
    _eval_lagrange_1d,
    _normalize_precision,
    _precompute_source_table,
    _quadrature_1d,
    _uses_field_layout_mf,
)
from wavesimfem.matrix_free.model_3d import (
    StructuredWaveModel3D,
    _apply_fluid_phys_op_3d,
    _apply_solid_phys_op_3d,
    _gather_cell_axis_indices,
    _voigt21,
)
from wavesimfem.numerics import (
    RK4_STABILITY_RADIUS,
    coupled_spectral_radius,
    normalize_step_bound,
    rkl2_coefficients,
    rkl2_stage_count,
    strang_split_dt_limit,
)
from wavesimfem.reporting import log, warn
from wavesimfem.storage import HistoryStore, all_finite_history
from wavesimfem.units import fmt_time

__all__ = [
    "CartesianDecomp3D",
    "LocalMPIComm",
    "MPIMatrixFreeExecutor3D",
    "ParallelStructuredVTKWriter",
    "build_local_submodel_3d",
    "run_local_mpi_3d",
    "solve_matrix_free_mpi_3d",
]

# Distinct MPI tags so Px==2 or Pz==2 periodic rings never collide!
_TAG_XM = 10  # sending left face (ix=0) to nbr_xm -> received as right face (buf_xp)
_TAG_XP = 11  # sending right face (ix=-1) to nbr_xp -> received as left face (buf_xm)
_TAG_ZM = 20  # sending back face (iz=0) to nbr_zm -> received as front face (buf_zp)
_TAG_ZP = 21  # sending front face (iz=-1) to nbr_zp -> received as back face (buf_zm)


# ---------------------------------------------------------------------------
# Communicator Abstraction: Real mpi4py + In-Process Deterministic LocalMPIComm
# ---------------------------------------------------------------------------
_MISSING = object()


class _LocalRequest:
    def __init__(self, event: threading.Event, recv_target: np.ndarray | None = None) -> None:
        self._event = event
        self._recv_target = recv_target

    def Wait(self) -> None:
        self._event.wait()


class _LocalMPIFabric:
    """Thread-safe in-memory point-to-point and collective broker for ``LocalMPIComm``."""

    def __init__(self, size: int) -> None:
        self.size = int(size)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        # (src, dst, tag) -> list[np.ndarray] (FIFO per channel)
        self._mailboxes: dict[tuple[int, int, int], list[np.ndarray]] = {}
        self._barrier = threading.Barrier(self.size)
        self._coll_lock = threading.Lock()
        self._coll_slots: dict[int, list[Any]] = {}
        self._coll_events: dict[int, threading.Event] = {}
        self._coll_seq = [0] * self.size

    def send_buf(self, src: int, dst: int, tag: int, buf: np.ndarray) -> _LocalRequest:
        copy_arr = np.array(buf, copy=True)
        with self._cond:
            self._mailboxes.setdefault((src, dst, tag), []).append(copy_arr)
            self._cond.notify_all()
        ev = threading.Event()
        ev.set()
        return _LocalRequest(ev)

    def recv_into(self, src: int, dst: int, tag: int, out_buf: np.ndarray) -> _LocalRequest:
        ev = threading.Event()

        def _waiter() -> None:
            key = (src, dst, tag)
            with self._cond:
                while not self._mailboxes.get(key):
                    self._cond.wait()
                data = self._mailboxes[key].pop(0)
            np.copyto(out_buf, data)
            ev.set()

        # Fast path if already arrived
        key = (src, dst, tag)
        with self._cond:
            if self._mailboxes.get(key):
                data = self._mailboxes[key].pop(0)
                np.copyto(out_buf, data)
                ev.set()
                return _LocalRequest(ev, out_buf)
        t = threading.Thread(target=_waiter, daemon=True)
        t.start()
        return _LocalRequest(ev, out_buf)

    def collective_exchange(self, rank: int, payload: Any) -> list[Any]:
        with self._coll_lock:
            seq = self._coll_seq[rank]
            self._coll_seq[rank] = seq + 1
            if seq not in self._coll_slots:
                self._coll_slots[seq] = [_MISSING] * self.size
                self._coll_events[seq] = threading.Event()
            slots = self._coll_slots[seq]
            slots[rank] = payload
            ev = self._coll_events[seq]
            if all(v is not _MISSING for v in slots):
                ev.set()
        ev.wait()
        self._barrier.wait()
        result = list(slots)
        if rank == 0:
            with self._coll_lock:
                self._coll_slots.pop(seq, None)
                self._coll_events.pop(seq, None)
        return result


class LocalMPIComm:
    """In-process deterministic MPI-like communicator for multi-rank CPU/GPU execution & testing."""

    def __init__(self, rank: int, size: int, fabric: _LocalMPIFabric) -> None:
        self._rank = int(rank)
        self._size = int(size)
        self._fabric = fabric

    @classmethod
    def create_group(cls, size: int) -> list[LocalMPIComm]:
        """Create ``size`` peer :class:`LocalMPIComm` handles sharing one in-memory fabric."""
        if size < 1:
            raise ValueError(f"MPI group size must be >= 1, got {size}")
        fabric = _LocalMPIFabric(size)
        return [cls(r, size, fabric) for r in range(size)]

    def Get_rank(self) -> int:
        return self._rank

    def Get_size(self) -> int:
        return self._size

    def Isend(self, buf: np.ndarray, dest: int, tag: int = 0) -> _LocalRequest:
        return self._fabric.send_buf(self._rank, int(dest), int(tag), buf)

    def Irecv(self, buf: np.ndarray, source: int, tag: int = 0) -> _LocalRequest:
        return self._fabric.recv_into(int(source), self._rank, int(tag), buf)

    def Waitall(self, reqs: list[_LocalRequest]) -> None:
        for req in reqs:
            req.Wait()

    def Barrier(self) -> None:
        self._fabric._barrier.wait()

    def allreduce_sum(self, value: Any) -> Any:
        gathered = self._fabric.collective_exchange(self._rank, value)
        if isinstance(value, np.ndarray):
            out = np.zeros_like(value)
            for g in gathered:
                out += g
            return out
        return sum(gathered)

    def allreduce_min(self, value: float) -> float:
        gathered = self._fabric.collective_exchange(self._rank, float(value))
        return float(min(gathered))

    def allreduce_max(self, value: float) -> float:
        gathered = self._fabric.collective_exchange(self._rank, float(value))
        return float(max(gathered))

    def gather(self, value: Any, root: int = 0) -> list[Any] | None:
        gathered = self._fabric.collective_exchange(self._rank, value)
        return gathered if self._rank == root else None

    def bcast(self, value: Any, root: int = 0) -> Any:
        gathered = self._fabric.collective_exchange(self._rank, value if self._rank == root else 0)
        return gathered[root]


class _MPI4PyWrapper:
    """Thin adapter normalizing ``mpi4py.MPI.Comm`` to WaveSimFEM's communicator interface."""

    def __init__(self, mpi_comm: Any, *, cuda_aware: str | bool = "auto") -> None:
        from mpi4py import MPI

        self._MPI = MPI
        self._comm = mpi_comm
        self.cuda_aware = _resolve_cuda_aware(cuda_aware)

    def Get_rank(self) -> int:
        return int(self._comm.Get_rank())

    def Get_size(self) -> int:
        return int(self._comm.Get_size())

    def Isend(self, buf: Any, dest: int, tag: int = 0) -> Any:
        return self._comm.Isend(buf, dest=int(dest), tag=int(tag))

    def Irecv(self, buf: Any, source: int, tag: int = 0) -> Any:
        return self._comm.Irecv(buf, source=int(source), tag=int(tag))

    def Waitall(self, reqs: list[Any]) -> None:
        if reqs:
            self._MPI.Request.Waitall(reqs)

    def Barrier(self) -> None:
        self._comm.Barrier()

    def allreduce_sum(self, value: Any) -> Any:
        return self._comm.allreduce(value, op=self._MPI.SUM)

    def allreduce_min(self, value: float) -> float:
        return float(self._comm.allreduce(float(value), op=self._MPI.MIN))

    def allreduce_max(self, value: float) -> float:
        return float(self._comm.allreduce(float(value), op=self._MPI.MAX))

    def gather(self, value: Any, root: int = 0) -> list[Any] | None:
        return self._comm.gather(value, root=int(root))

    def bcast(self, value: Any, root: int = 0) -> Any:
        return self._comm.bcast(value, root=int(root))


def _resolve_cuda_aware(cuda_aware: str | bool) -> bool:
    """Detect whether the active MPI runtime supports direct CUDA device-pointer transfers."""
    if isinstance(cuda_aware, bool):
        return cuda_aware
    mode = str(cuda_aware).strip().lower()
    if mode in ("true", "1", "yes", "on"):
        return True
    if mode in ("false", "0", "no", "off"):
        return False
    # Parse UCX_TLS tokens first so explicit ^cuda* exclusions always win
    ucx = os.environ.get("UCX_TLS", "").strip().lower()
    if ucx:
        tokens = [t.strip() for t in ucx.split(",") if t.strip()]
        if any(t.startswith("^cuda") for t in tokens):
            return False
        if any(t.startswith("cuda") for t in tokens):
            return True
    # Auto-detect common CUDA-aware MPI environments (MPICH/OpenMPI/Cray)
    if os.environ.get("MPICH_GPU_SUPPORT_ENABLED") == "1":
        return True
    return (
        os.environ.get("OMPI_MCA_opal_cuda_support") == "1"  # noqa: SIM112
        or os.environ.get("OMPI_MCA_OPAL_CUDA_SUPPORT") == "1"
    )


def _probe_cuda_aware_mpi(comm: Any, dev_id: int) -> bool:
    """Probe a 1-element CuPy device Isend/Irecv across all ranks with safe host-staging fallback."""
    import cupy as cp

    rank = int(comm.Get_rank())
    local_ok = 1
    err_msg = ""
    try:
        with cp.cuda.Device(dev_id):
            send_buf = cp.ones(1, dtype=np.float64)
            recv_buf = cp.zeros(1, dtype=np.float64)
            cp.cuda.get_current_stream().synchronize()
            req_r = comm.Irecv(recv_buf, source=rank, tag=999)
            req_s = comm.Isend(send_buf, dest=rank, tag=999)
            comm.Waitall([req_r, req_s])
            if float(cp.asnumpy(recv_buf)[0]) != 1.0:
                local_ok = 0
                err_msg = "device self-send/recv returned mismatched value"
    except Exception as exc:
        local_ok = 0
        err_msg = str(exc)
    all_ok = int(comm.allreduce_min(float(local_ok))) == 1
    if not all_ok and rank == 0:
        warn(
            "CUDA-aware MPI probe failed"
            + (f" ({err_msg})" if err_msg else "")
            + "; falling back to host-staged GPU halo exchanges."
        )
    return all_ok


def _detect_local_rank(wcomm: Any) -> int:
    """Derive node-local MPI rank for multi-node GPU device binding."""
    for env_var in (
        "SLURM_LOCALID",
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "PMI_LOCAL_RANK",
        "MV2_COMM_WORLD_LOCAL_RANK",
    ):
        val = os.environ.get(env_var)
        if val is not None:
            try:
                return int(val)
            except ValueError:
                pass
    if isinstance(wcomm, _MPI4PyWrapper):
        shared = None
        try:
            shared = wcomm._comm.Split_type(wcomm._MPI.COMM_TYPE_SHARED)
            return int(shared.Get_rank())
        except Exception:
            pass
        finally:
            if shared is not None:
                with contextlib.suppress(Exception):
                    shared.Free()
    return int(wcomm.Get_rank())


def _wrap_comm(comm: Any | None, *, cuda_aware: str | bool = "auto") -> Any:
    if comm is None:
        try:
            from mpi4py import MPI
        except ImportError as exc:
            raise ImportError(
                "Multi-GPU MPI execution requires 'mpi4py' (install with "
                "`pip install 'wavesimfem[mpi]'`) or an explicit LocalMPIComm."
            ) from exc
        return _MPI4PyWrapper(MPI.COMM_WORLD, cuda_aware=cuda_aware)
    if isinstance(comm, (LocalMPIComm, _MPI4PyWrapper)):
        return comm
    return _MPI4PyWrapper(comm, cuda_aware=cuda_aware)


# ---------------------------------------------------------------------------
# 2D Cartesian (Px, Pz) Decomposition Descriptor
# ---------------------------------------------------------------------------
def _choose_mpi_grid(
    size: int, nx: int, nz: int, mpi_grid: str | tuple[int, int] | list[int]
) -> tuple[int, int]:
    """Choose ``(Px, Pz)`` with ``Px * Pz == size``, ``Px <= nx``, and ``Pz <= nz``."""
    norm_grid = normalize_mpi_grid(mpi_grid)
    if norm_grid != "auto":
        assert isinstance(norm_grid, list)
        px, pz = norm_grid[0], norm_grid[1]
        if px * pz != size:
            raise ValueError(
                f"mpi_grid=({px}, {pz}) product {px * pz} does not match communicator size {size}"
            )
        if px > nx or pz > nz:
            raise ValueError(
                f"mpi_grid=({px}, {pz}) exceeds mesh element counts (nx={nx}, nz={nz})"
            )
        return px, pz

    best: tuple[int, int] | None = None
    best_cost = float("inf")
    for px in range(1, size + 1):
        if size % px != 0:
            continue
        pz = size // px
        if px > nx or pz > nz:
            continue
        # Minimize halo perimeter: (nx/px) * (pz>1) + (nz/pz) * (px>1)
        halo_cost = (nz / pz) * (2 if px > 1 else 0) + (nx / px) * (2 if pz > 1 else 0)
        aspect_pen = abs((nx / px) - (nz / pz)) * 1e-3
        cost = halo_cost + aspect_pen
        if cost < best_cost:
            best_cost = cost
            best = (px, pz)
    if best is None:
        raise ValueError(
            f"Cannot factor {size} MPI ranks onto 3D mesh (nx={nx}, nz={nz}); "
            "require at least 1 element per rank along both x and z."
        )
    return best


def _split_range(n_global: int, p_dim: int, coord: int) -> tuple[int, int]:
    """Balanced contiguous partition of ``0..n_global`` across ``p_dim`` slabs."""
    base = n_global // p_dim
    rem = n_global % p_dim
    start = coord * base + min(coord, rem)
    end = start + base + (1 if coord < rem else 0)
    return start, end


@dataclass(frozen=True)
class CartesianDecomp3D:
    """2D Cartesian ``(Px, Pz)`` domain decomposition metadata for one MPI rank."""

    rank: int
    size: int
    px: int
    pz: int
    rx: int
    rz: int
    nx_global: int
    nz_global: int
    ex0: int
    ex1: int
    ez0: int
    ez1: int
    degree: int
    periodic_x: bool
    periodic_z: bool
    nbr_xm: int  # -1 if global exterior non-periodic
    nbr_xp: int
    nbr_zm: int
    nbr_zp: int

    @property
    def nx_loc(self) -> int:
        return self.ex1 - self.ex0

    @property
    def nz_loc(self) -> int:
        return self.ez1 - self.ez0

    @property
    def local_periodic_x(self) -> bool:
        return bool(self.periodic_x and self.px == 1)

    @property
    def local_periodic_z(self) -> bool:
        return bool(self.periodic_z and self.pz == 1)

    @property
    def Nx_loc(self) -> int:
        return self.degree * self.nx_loc if self.local_periodic_x else self.degree * self.nx_loc + 1

    @property
    def Nz_loc(self) -> int:
        return self.degree * self.nz_loc if self.local_periodic_z else self.degree * self.nz_loc + 1

    @property
    def ix0(self) -> int:
        return self.degree * self.ex0

    @property
    def iz0(self) -> int:
        return self.degree * self.ez0

    @property
    def Nx_global(self) -> int:
        return self.degree * self.nx_global if self.periodic_x else self.degree * self.nx_global + 1

    @property
    def Nz_global(self) -> int:
        return self.degree * self.nz_global if self.periodic_z else self.degree * self.nz_global + 1

    @classmethod
    def build(
        cls,
        rank: int,
        size: int,
        nx_global: int,
        nz_global: int,
        degree: int,
        *,
        periodic_x: bool = False,
        periodic_z: bool = False,
        mpi_grid: str | tuple[int, int] | list[int] = "auto",
    ) -> CartesianDecomp3D:
        px, pz = _choose_mpi_grid(size, nx_global, nz_global, mpi_grid)
        rz = rank // px
        rx = rank % px
        ex0, ex1 = _split_range(nx_global, px, rx)
        ez0, ez1 = _split_range(nz_global, pz, rz)

        def _r(cx: int, cz: int) -> int:
            return cz * px + cx

        nbr_xm = _r((rx - 1) % px, rz) if (px > 1 and (rx > 0 or periodic_x)) else -1
        nbr_xp = _r((rx + 1) % px, rz) if (px > 1 and (rx < px - 1 or periodic_x)) else -1
        nbr_zm = _r(rx, (rz - 1) % pz) if (pz > 1 and (rz > 0 or periodic_z)) else -1
        nbr_zp = _r(rx, (rz + 1) % pz) if (pz > 1 and (rz < pz - 1 or periodic_z)) else -1

        return cls(
            rank=rank,
            size=size,
            px=px,
            pz=pz,
            rx=rx,
            rz=rz,
            nx_global=nx_global,
            nz_global=nz_global,
            ex0=ex0,
            ex1=ex1,
            ez0=ez0,
            ez1=ez1,
            degree=degree,
            periodic_x=periodic_x,
            periodic_z=periodic_z,
            nbr_xm=nbr_xm,
            nbr_xp=nbr_xp,
            nbr_zm=nbr_zm,
            nbr_zp=nbr_zp,
        )


# ---------------------------------------------------------------------------
# 2-Pass Dimension-Split Additive Residual Halo Exchange (CPU & CUDA-Aware)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Local O(N_global / P) Submodel Builder
# ---------------------------------------------------------------------------
def _build_1d_gaussian_load_slice(
    degree: int,
    e0: int,
    n_loc: int,
    n_glob: int,
    h: float,
    x0: float,
    sigma: float,
    *,
    local_periodic: bool,
    global_periodic: bool,
    normalized: bool = False,
) -> np.ndarray:
    """Integrate 1D Gaussian load on elements ``[e0, e0 + n_loc)`` matching ``model_3d.py``."""
    nq = 4 + degree
    tq, wq, L_q, _ = _quadrature_1d(degree, nq)
    starts = np.arange(e0, e0 + n_loc, dtype=np.float64) * h
    x_q = starts[:, None] + h * tq[None, :]
    dx = x_q - x0
    if global_periodic:
        L = n_glob * h
        if L > 0.0:
            dx = dx - L * np.round(dx / L)
    pref = 1.0 / math.sqrt(2.0 * math.pi * sigma * sigma) if normalized else 1.0
    prof = pref * np.exp(-(dx * dx) / (2.0 * sigma * sigma))
    elem_load = (prof * (h * wq[None, :])) @ L_q  # (n_loc, P1)
    N_loc = degree * n_loc if local_periodic else degree * n_loc + 1
    out = np.zeros(N_loc, dtype=np.float64)
    idx = _gather_cell_axis_indices(n_loc, degree, N_loc, local_periodic)
    for a in range(degree + 1):
        np.add.at(out, idx[:, a], elem_load[:, a])
    return out


def _build_2d_piston_load_slice(
    degree: int,
    ea0: int,
    na_loc: int,
    eb0: int,
    nb_loc: int,
    na_glob: int,
    nb_glob: int,
    ha: float,
    hb: float,
    a0: float,
    b0: float,
    radius: float,
    *,
    start_a: float = 0.0,
    start_b: float = 0.0,
    local_periodic_a: bool = False,
    local_periodic_b: bool = False,
    global_periodic_a: bool = False,
    global_periodic_b: bool = False,
) -> np.ndarray:
    """Integrate circular piston indicator ``r <= radius`` on ``(Nb_loc, Na_loc)`` matching ``model_3d``."""
    nq = max(8, 2 * degree + 2)
    tq, wq, L_q, _ = _quadrature_1d(degree, nq)
    La, Lb = na_glob * ha, nb_glob * hb
    Na_loc = degree * na_loc if local_periodic_a else degree * na_loc + 1
    Nb_loc = degree * nb_loc if local_periodic_b else degree * nb_loc + 1
    out = np.zeros((Nb_loc, Na_loc), dtype=np.float64)
    p1 = degree + 1
    r2 = radius * radius

    for eb_l in range(nb_loc):
        b_q = start_b + (eb0 + eb_l + tq) * hb
        db = b_q - b0
        if global_periodic_b and Lb > 0.0:
            db = db - Lb * np.round(db / Lb)
        if float(np.min(db * db)) > r2:
            continue
        for ea_l in range(na_loc):
            a_q = start_a + (ea0 + ea_l + tq) * ha
            da = a_q - a0
            if global_periodic_a and La > 0.0:
                da = da - La * np.round(da / La)
            dist2 = db[:, None] ** 2 + da[None, :] ** 2
            if not np.any(dist2 <= r2):
                continue
            ind = (dist2 <= r2).astype(np.float64)
            w_ind = (ha * hb) * (wq[:, None] * wq[None, :] * ind)
            loc = L_q.T @ w_ind @ L_q  # (P1, P1)
            for ib in range(p1):
                gb = (eb_l * degree + ib) % Nb_loc if local_periodic_b else eb_l * degree + ib
                for ia in range(p1):
                    ga = (ea_l * degree + ia) % Na_loc if local_periodic_a else ea_l * degree + ia
                    out[gb, ga] += loc[ib, ia]
    return out


@dataclass
class LocalSubmodelBundle3D:
    """Rank-local 3D model slice plus global sensor & multiplicity metadata."""

    model: StructuredWaveModel3D
    decomp: CartesianDecomp3D
    x_coords_loc: np.ndarray
    z_coords_loc: np.ndarray
    x_coords_global: np.ndarray
    z_coords_global: np.ndarray
    n_sensors_global: int
    local_sensor_ids: np.ndarray  # (n_local_sensors,) int64 into 0..n_sensors_global
    global_sensor_coords: np.ndarray
    mult_x: np.ndarray  # (Nx_loc,) 1.0 interior, 0.5 shared seam
    mult_z: np.ndarray  # (Nz_loc,) 1.0 interior, 0.5 shared seam
    ndofs_global: int
    n_solid_dofs_global: int = 0
    n_fluid_dofs_global: int = 0


def build_local_submodel_3d(
    cfg: Mapping[str, Any],
    decomp: CartesianDecomp3D,
    comm: Any,
    summary: Mapping[str, Any] | None = None,
) -> LocalSubmodelBundle3D:
    """Build rank-local ``StructuredWaveModel3D`` with exact global seam masses & forcing."""
    from itertools import pairwise

    cfg_dict = dict(cfg) if "_config_source" in cfg else parse_and_resolve_config(custom_cfg=cfg)
    if int(cfg_dict.get("dimension", 2)) != 3:
        raise ValueError("build_local_submodel_3d requires geometry.dimension=3")
    if str(cfg_dict.get("mesh_source", "layered")).strip().lower() != "layered":
        raise ValueError("Multi-GPU MPI 3D engine supports structured layered 3D meshes only")
    summary_dict = dict(summary) if summary is not None else structure_from_config(cfg_dict)
    degree = int(cfg_dict["degree"])
    quadrature = resolve_quadrature(degree, cfg_dict.get("quadrature", "auto"), dim=3)
    if quadrature != "gll":
        raise ValueError("Multi-GPU MPI 3D engine requires collocated GLL quadrature")

    layout = compute_mesh_layout(cfg_dict, summary_dict)
    field_layout = _uses_field_layout_mf(cfg_dict, summary_dict)
    tol = mesh_vertical_tolerance(cfg_dict, summary_dict)
    regions_raw = summary_dict["all_regions"]

    sbcs = cfg_dict.get("solid_boundaries") or {
        s: "free" for s in ("top", "bottom", "left", "right", "back", "front")
    }
    abcs = cfg_dict.get("acoustic_boundaries") or {
        s: "rigid" for s in ("top", "bottom", "left", "right", "back", "front")
    }

    hx, hz = float(layout.h_x), float(layout.h_z)
    p1 = degree + 1
    gll_x, gll_w, _ = _gll_1d(degree)
    nx_loc, nz_loc = decomp.nx_loc, decomp.nz_loc
    Nx_loc, Nz_loc = decomp.Nx_loc, decomp.Nz_loc
    loc_px, loc_pz = decomp.local_periodic_x, decomp.local_periodic_z

    # 1. Partition vertical regions into solid & fluid slabs (full vertical column per rank!)
    regions: list[RegionSlice] = []
    solid_slabs: list[SlabSlice] = []
    fluid_slabs: list[SlabSlice] = []
    s_cell_cursor = s_node_cursor = f_cell_cursor = f_node_cursor = 0
    prev_is_fluid: bool | None = None
    cur_slab_cell_start = cur_slab_node_start = 0

    def _close_slab(is_fluid: bool) -> None:
        target = fluid_slabs if is_fluid else solid_slabs
        target.append(
            SlabSlice(
                slab_id=len(target),
                is_fluid=is_fluid,
                cell_row_start=cur_slab_cell_start,
                cell_row_end=f_cell_cursor if is_fluid else s_cell_cursor,
                node_row_start=cur_slab_node_start,
                node_row_end=(f_node_cursor if is_fluid else s_node_cursor) - 1,
            )
        )

    for idx, (reg, ny_r, hy_r) in enumerate(
        zip(regions_raw, layout.ny_per_region, layout.h_y_per_region, strict=True)
    ):
        is_fl = bool(reg.get("fluid_formulation") == "acoustic")
        if prev_is_fluid is not None and is_fl != prev_is_fluid:
            _close_slab(prev_is_fluid)
        starting = prev_is_fluid is None or is_fl != prev_is_fluid
        if is_fl:
            if starting:
                cur_slab_cell_start, cur_slab_node_start = f_cell_cursor, f_node_cursor
                node_start = f_node_cursor
                f_node_cursor += degree * ny_r + 1
            else:
                node_start = f_node_cursor - 1
                f_node_cursor += degree * ny_r
            c_start = f_cell_cursor
            f_cell_cursor += ny_r
            slab_id, node_end, c_end = len(fluid_slabs), f_node_cursor - 1, f_cell_cursor
        else:
            if starting:
                cur_slab_cell_start, cur_slab_node_start = s_cell_cursor, s_node_cursor
                node_start = s_node_cursor
                s_node_cursor += degree * ny_r + 1
            else:
                node_start = s_node_cursor - 1
                s_node_cursor += degree * ny_r
            c_start = s_cell_cursor
            s_cell_cursor += ny_r
            slab_id, node_end, c_end = len(solid_slabs), s_node_cursor - 1, s_cell_cursor
        regions.append(
            RegionSlice(
                index=idx,
                name=str(reg["name"]),
                is_fluid=is_fl,
                y_bot=float(reg["y_bot"]),
                y_top=float(reg["y_top"]),
                ny=int(ny_r),
                hy=float(hy_r),
                slab_id=slab_id,
                cell_row_start=c_start,
                cell_row_end=c_end,
                node_row_start=node_start,
                node_row_end=node_end,
                region=reg,
            )
        )
        prev_is_fluid = is_fl
    if prev_is_fluid is not None:
        _close_slab(prev_is_fluid)

    Ny_s, Ny_f = s_node_cursor, f_node_cursor
    ny_s_cells, ny_f_cells = s_cell_cursor, f_cell_cursor

    def _build_slab_maps(
        slabs: list[SlabSlice], n_nodes: int, n_cells: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cell_lo = np.zeros(n_nodes, dtype=np.int32)
        cell_hi = np.zeros(n_nodes, dtype=np.int32)
        cell_nb = np.zeros(n_cells, dtype=np.int32)
        for slab in slabs:
            c0, c1 = slab.cell_row_start, slab.cell_row_end
            r0 = slab.node_row_start
            ny_slab = c1 - c0
            for e_loc in range(ny_slab):
                cell_nb[c0 + e_loc] = r0 + e_loc * degree
            for j_loc in range(degree * ny_slab + 1):
                gj = r0 + j_loc
                e_loc = j_loc // degree
                if j_loc % degree == 0:
                    cell_lo[gj] = c0 + max(0, e_loc - 1)
                    cell_hi[gj] = c0 + min(ny_slab - 1, e_loc)
                else:
                    cell_lo[gj] = cell_hi[gj] = c0 + e_loc
        return cell_lo, cell_hi, cell_nb

    s_cell_lo, s_cell_hi, s_cell_nb = _build_slab_maps(solid_slabs, Ny_s, ny_s_cells)
    f_cell_lo, f_cell_hi, f_cell_nb = _build_slab_maps(fluid_slabs, Ny_f, ny_f_cells)

    # 2. Per-cell material arrays & vertical masses
    s_cell_hy = np.zeros(ny_s_cells, dtype=np.float64)
    s_cell_rho = np.zeros(ny_s_cells, dtype=np.float64)
    s_cell_reg = np.zeros(ny_s_cells, dtype=np.int32)
    s_cell_D = np.zeros((ny_s_cells, 21), dtype=np.float64)
    s_cell_Dv = np.zeros((ny_s_cells, 21), dtype=np.float64)
    s_cell_has_visco = np.zeros(ny_s_cells, dtype=np.int8)
    s_reg_D_list: list[np.ndarray] = []
    s_reg_Dv_list: list[np.ndarray] = []
    s_reg_hv_list: list[int] = []
    f_cell_hy = np.zeros(ny_f_cells, dtype=np.float64)
    f_cell_inv_K = np.zeros(ny_f_cells, dtype=np.float64)
    f_cell_inv_rho = np.zeros(ny_f_cells, dtype=np.float64)
    wy_s = np.zeros(Ny_s, dtype=np.float64)
    wy_p = np.zeros(Ny_f, dtype=np.float64)

    for rs in regions:
        c0, c1 = rs.cell_row_start, rs.cell_row_end
        if rs.is_fluid:
            f_cell_hy[c0:c1] = rs.hy
            inv_K = 1.0 / float(rs.region["K"])
            f_cell_inv_K[c0:c1] = inv_K
            f_cell_inv_rho[c0:c1] = 1.0 / float(rs.region["rho"])
            for e in range(rs.ny):
                b = rs.node_row_start + e * degree
                wy_p[b : b + p1] += rs.hy * inv_K * gll_w
        else:
            reg_id = len(s_reg_D_list)
            D21 = _voigt21(rs.region)
            if rs.region["material_model"] == "viscoelastic":
                Dv21 = matrix_to_voigt21(np.asarray(rs.region["Cv_mat"], dtype=np.float64))
                hv = 1
            else:
                Dv21 = np.zeros(21, dtype=np.float64)
                hv = 0
            s_reg_D_list.append(D21)
            s_reg_Dv_list.append(Dv21)
            s_reg_hv_list.append(hv)
            rho_v = float(rs.region["rho"])
            s_cell_hy[c0:c1] = rs.hy
            s_cell_rho[c0:c1] = rho_v
            s_cell_reg[c0:c1] = reg_id
            s_cell_D[c0:c1] = D21
            s_cell_Dv[c0:c1] = Dv21
            s_cell_has_visco[c0:c1] = 1 if hv else 0
            for e in range(rs.ny):
                b = rs.node_row_start + e * degree
                wy_s[b : b + p1] += rs.hy * rho_v * gll_w

    s_reg_D = np.asarray(s_reg_D_list, dtype=np.float64) if s_reg_D_list else np.zeros((0, 21))
    s_reg_Dv = np.asarray(s_reg_Dv_list, dtype=np.float64) if s_reg_Dv_list else np.zeros((0, 21))
    s_reg_has_visco = np.asarray(s_reg_hv_list, dtype=np.int8)

    # Exact global seam mass weights along x and z!
    wx = np.zeros(Nx_loc, dtype=np.float64)
    idx_x_c = _gather_cell_axis_indices(nx_loc, degree, Nx_loc, loc_px)
    for a in range(p1):
        np.add.at(wx, idx_x_c[:, a], hx * gll_w[a])
    if decomp.nbr_xm >= 0:
        wx[0] += hx * gll_w[-1]
    if decomp.nbr_xp >= 0:
        wx[-1] += hx * gll_w[0]

    wz = np.zeros(Nz_loc, dtype=np.float64)
    idx_z_c = _gather_cell_axis_indices(nz_loc, degree, Nz_loc, loc_pz)
    for a in range(p1):
        np.add.at(wz, idx_z_c[:, a], hz * gll_w[a])
    if decomp.nbr_zm >= 0:
        wz[0] += hz * gll_w[-1]
    if decomp.nbr_zp >= 0:
        wz[-1] += hz * gll_w[0]

    inv_sqrt_wx = 1.0 / np.sqrt(wx)
    inv_sqrt_wz = 1.0 / np.sqrt(wz)
    inv_sqrt_wy_s = 1.0 / np.sqrt(wy_s) if Ny_s > 0 else np.empty(0, dtype=np.float64)
    inv_sqrt_wy_p = 1.0 / np.sqrt(wy_p) if Ny_f > 0 else np.empty(0, dtype=np.float64)

    # Local & global 1D coordinates along x and z
    def _axis_coords(e0: int, n_e: int, h_e: float, per: bool) -> np.ndarray:
        n_n = degree * n_e if per else degree * n_e + 1
        arr = np.empty(n_n, dtype=np.float64)
        for a in range(degree):
            arr[a : degree * n_e : degree] = (np.arange(e0, e0 + n_e) + gll_x[a]) * h_e
        if not per:
            arr[-1] = (e0 + n_e) * h_e
        return arr

    x_loc = _axis_coords(decomp.ex0, nx_loc, hx, loc_px)
    z_loc = _axis_coords(decomp.ez0, nz_loc, hz, loc_pz)
    x_glob = _axis_coords(0, decomp.nx_global, hx, decomp.periodic_x)
    z_glob = _axis_coords(0, decomp.nz_global, hz, decomp.periodic_z)

    # Multiplicity weights for exact global fluid energy Allreduce
    mult_x = np.ones(Nx_loc, dtype=np.float64)
    if decomp.nbr_xm >= 0:
        mult_x[0] = 0.5
    if decomp.nbr_xp >= 0:
        mult_x[-1] = 0.5
    mult_z = np.ones(Nz_loc, dtype=np.float64)
    if decomp.nbr_zm >= 0:
        mult_z[0] = 0.5
    if decomp.nbr_zp >= 0:
        mult_z[-1] = 0.5

    # 3. 3D ALID sponge profiles evaluated at exact global coordinates
    alpha_sp = float(cfg_dict["absorb_alpha"])
    beta_sp = float(cfg_dict["absorb_beta"])
    L_abs = float(cfg_dict["absorb_length"])
    L_tot = float(layout.plate_length)
    W_abs = float(cfg_dict["absorb_width"])
    W_tot = float(layout.plate_width)

    def _axis_sponge(coords: np.ndarray, abs_w: float, tot_w: float) -> np.ndarray:
        out = np.zeros_like(coords)
        if abs_w <= 0.0:
            return out
        ml = coords < abs_w
        if np.any(ml):
            out[ml] += ((abs_w - coords[ml]) / abs_w) ** 5
        mr = coords > (tot_w - abs_w)
        if np.any(mr):
            out[mr] += ((coords[mr] - (tot_w - abs_w)) / abs_w) ** 5
        return out

    gx_node = (
        np.zeros(Nx_loc, dtype=np.float64)
        if decomp.periodic_x
        else _axis_sponge(x_loc, L_abs, L_tot)
    )
    gz_node = (
        np.zeros(Nz_loc, dtype=np.float64)
        if decomp.periodic_z
        else _axis_sponge(z_loc, W_abs, W_tot)
    )

    has_bot_hs = summary_dict["bottom_halfspace"] is not None
    has_top_hs = summary_dict["top_halfspace"] is not None
    bot_depth = float(summary_dict["bottom_halfspace"]["absorb_depth"]) if has_bot_hs else 0.0
    top_depth = float(summary_dict["top_halfspace"]["absorb_depth"]) if has_top_hs else 0.0
    y_min, y_max = float(summary_dict["y_min"]), float(summary_dict["y_max"])

    def _gy_fn(yq: np.ndarray) -> np.ndarray:
        out = np.zeros_like(yq)
        if has_bot_hs and bot_depth > 0.0:
            edge = y_min + bot_depth
            m_b = yq < edge
            if np.any(m_b):
                out[m_b] += ((edge - yq[m_b]) / bot_depth) ** 5
        if has_top_hs and top_depth > 0.0:
            edge = y_max - top_depth
            m_t = yq > edge
            if np.any(m_t):
                out[m_t] += ((yq[m_t] - edge) / top_depth) ** 5
        return out

    s_gy_node = np.zeros(Ny_s, dtype=np.float64)
    f_gy_node = np.zeros(Ny_f, dtype=np.float64)
    for rs in regions:
        arr_y = f_gy_node if rs.is_fluid else s_gy_node
        for e in range(rs.ny):
            b = rs.node_row_start + e * degree
            arr_y[b : b + p1] = _gy_fn(rs.y_bot + (e + gll_x) * rs.hy)

    col_has_gx = np.any(gx_node[idx_x_c] != 0.0, axis=1).astype(np.int8)
    col_has_gz = np.any(gz_node[idx_z_c] != 0.0, axis=1).astype(np.int8)
    s_cell_has_gy = np.array(
        [np.any(s_gy_node[b : b + p1] != 0.0) for b in s_cell_nb], dtype=np.int8
    )
    f_cell_has_gy = np.array(
        [np.any(f_gy_node[b : b + p1] != 0.0) for b in f_cell_nb], dtype=np.int8
    )

    # 4. 6-face solid Dirichlet masks (lateral faces ONLY on true global exterior ranks!)
    free_ux = np.ones((3, Nx_loc), dtype=np.int8)
    free_uy = np.ones((3, Ny_s), dtype=np.int8)
    free_uz = np.ones((3, Nz_loc), dtype=np.int8)
    if Ny_s > 0:

        def _constrain(arr: np.ndarray, idx_pos: int, kind: str) -> None:
            if kind == "fixed":
                arr[:, idx_pos] = 0
            elif kind == "roller_x":
                arr[0, idx_pos] = 0
            elif kind == "roller_y":
                arr[1, idx_pos] = 0
            elif kind == "roller_z":
                arr[2, idx_pos] = 0

        if not decomp.periodic_x:
            if decomp.rx == 0:
                _constrain(free_ux, 0, sbcs.get("left", "free"))
            if decomp.rx == decomp.px - 1:
                _constrain(free_ux, Nx_loc - 1, sbcs.get("right", "free"))
        if not decomp.periodic_z:
            if decomp.rz == 0:
                _constrain(free_uz, 0, sbcs.get("back", "free"))
            if decomp.rz == decomp.pz - 1:
                _constrain(free_uz, Nz_loc - 1, sbcs.get("front", "free"))
        if not regions[0].is_fluid:
            _constrain(free_uy, 0, sbcs.get("bottom", "free"))
        if not regions[-1].is_fluid:
            _constrain(free_uy, Ny_s - 1, sbcs.get("top", "free"))

    has_s_dir = bool(
        Ny_s > 0 and (np.any(free_ux == 0) or np.any(free_uy == 0) or np.any(free_uz == 0))
    )
    n_solid_dofs_loc = (
        int(
            sum(
                int(np.count_nonzero(free_uy[c]))
                * int(np.count_nonzero(free_uz[c]))
                * int(np.count_nonzero(free_ux[c]))
                for c in range(3)
            )
        )
        if Ny_s > 0
        else 0
    )

    # 5. Fluid-solid horizontal interfaces (identical diagonal c_hat on every rank!)
    s_iface_fluid_row = np.full(Ny_s, -1, dtype=np.int32)
    s_iface_c = np.zeros(Ny_s, dtype=np.float64)
    f_iface_solid_row = np.full(Ny_f, -1, dtype=np.int32)
    f_iface_c = np.zeros(Ny_f, dtype=np.float64)
    interfaces: list[tuple[int, int, int, float, float]] = []
    for low, high in pairwise(regions):
        if low.is_fluid != high.is_fluid:
            slot = len(interfaces)
            if not low.is_fluid and high.is_fluid:
                s_row, f_row, sign = low.node_row_end, high.node_row_start, 1.0
            else:
                s_row, f_row, sign = high.node_row_start, low.node_row_end, -1.0
            c_hat = sign * float(inv_sqrt_wy_s[s_row] * inv_sqrt_wy_p[f_row])
            s_iface_fluid_row[s_row] = f_row
            s_iface_c[s_row] = c_hat
            f_iface_solid_row[f_row] = s_row
            f_iface_c[f_row] = c_hat
            interfaces.append((slot, s_row, f_row, sign, c_hat))

    # 6. 6-face exterior acoustic BCs (lateral faces ONLY on true global exterior ranks!)
    free_p_mask = np.ones((Ny_f, Nz_loc, Nx_loc), dtype=np.int8)
    rad_y_diag = np.zeros(Ny_f, dtype=np.float64)
    rad_left_diag = np.zeros(Ny_f, dtype=np.float64)
    rad_right_diag = np.zeros(Ny_f, dtype=np.float64)
    rad_back_diag = np.zeros(Ny_f, dtype=np.float64)
    rad_front_diag = np.zeros(Ny_f, dtype=np.float64)

    if Ny_f > 0:
        if regions[0].is_fluid:
            bc_bot = abcs.get("bottom", "rigid")
            if bc_bot == "pressure_release":
                free_p_mask[0, :, :] = 0
            elif bc_bot == "radiation":
                imp = 1.0 / (float(regions[0].region["rho"]) * float(regions[0].region["c_fluid"]))
                rad_y_diag[0] = imp / wy_p[0]
        if regions[-1].is_fluid:
            bc_top = abcs.get("top", "rigid")
            if bc_top == "pressure_release":
                free_p_mask[Ny_f - 1, :, :] = 0
            elif bc_top == "radiation":
                imp = 1.0 / (
                    float(regions[-1].region["rho"]) * float(regions[-1].region["c_fluid"])
                )
                rad_y_diag[Ny_f - 1] = imp / wy_p[Ny_f - 1]

        bc_left, bc_right = abcs.get("left", "rigid"), abcs.get("right", "rigid")
        bc_back, bc_front = abcs.get("back", "rigid"), abcs.get("front", "rigid")
        wy_imp = np.zeros(Ny_f, dtype=np.float64)
        for rs in regions:
            if not rs.is_fluid:
                continue
            imp = 1.0 / (float(rs.region["rho"]) * float(rs.region["c_fluid"]))
            if not decomp.periodic_x:
                if decomp.rx == 0 and bc_left == "pressure_release":
                    free_p_mask[rs.node_row_start : rs.node_row_end + 1, :, 0] = 0
                if decomp.rx == decomp.px - 1 and bc_right == "pressure_release":
                    free_p_mask[rs.node_row_start : rs.node_row_end + 1, :, Nx_loc - 1] = 0
            if not decomp.periodic_z:
                if decomp.rz == 0 and bc_back == "pressure_release":
                    free_p_mask[rs.node_row_start : rs.node_row_end + 1, 0, :] = 0
                if decomp.rz == decomp.pz - 1 and bc_front == "pressure_release":
                    free_p_mask[rs.node_row_start : rs.node_row_end + 1, Nz_loc - 1, :] = 0
            for e in range(rs.ny):
                b = rs.node_row_start + e * degree
                wy_imp[b : b + p1] += imp * rs.hy * gll_w

        if not decomp.periodic_x:
            if decomp.rx == 0 and bc_left == "radiation":
                rad_left_diag = wy_imp / (wy_p * wx[0])
            if decomp.rx == decomp.px - 1 and bc_right == "radiation":
                rad_right_diag = wy_imp / (wy_p * wx[-1])
        if not decomp.periodic_z:
            if decomp.rz == 0 and bc_back == "radiation":
                rad_back_diag = wy_imp / (wy_p * wz[0])
            if decomp.rz == decomp.pz - 1 and bc_front == "radiation":
                rad_front_diag = wy_imp / (wy_p * wz[-1])

    has_f_rad = bool(
        Ny_f > 0
        and (
            np.any(rad_y_diag != 0.0)
            or np.any(rad_left_diag != 0.0)
            or np.any(rad_right_diag != 0.0)
            or np.any(rad_back_diag != 0.0)
            or np.any(rad_front_diag != 0.0)
        )
    )
    solid_has_damping = bool(
        Ny_s > 0
        and (
            np.any(s_cell_has_visco)
            or (
                (alpha_sp > 0.0 or beta_sp > 0.0)
                and (L_abs > 0.0 or W_abs > 0.0 or bot_depth > 0.0 or top_depth > 0.0)
            )
        )
    )
    fluid_has_damping = bool(
        Ny_f > 0
        and (
            (
                (alpha_sp > 0.0 or beta_sp > 0.0)
                and (L_abs > 0.0 or W_abs > 0.0 or bot_depth > 0.0 or top_depth > 0.0)
            )
            or has_f_rad
            or any(
                abcs.get(side) == "radiation"
                for side in ("top", "bottom", "left", "right", "back", "front")
            )
        )
    )

    model = StructuredWaveModel3D(
        cfg=cfg_dict,
        summary=summary_dict,
        layout=layout,
        field_layout=field_layout,
        degree=degree,
        quadrature=quadrature,
        dim=3,
        nx=nx_loc,
        nz=nz_loc,
        Nx=Nx_loc,
        Nz=Nz_loc,
        hx=hx,
        hz=hz,
        periodic_x=loc_px,
        periodic_z=loc_pz,
        Ny_s=Ny_s,
        Ny_f=Ny_f,
        ny_s_cells=ny_s_cells,
        ny_f_cells=ny_f_cells,
        n_solid_dofs=n_solid_dofs_loc,
        n_fluid_dofs=0,
        n_fluid_all_dofs=Ny_f * Nz_loc * Nx_loc,
        regions=regions,
        solid_slabs=solid_slabs,
        fluid_slabs=fluid_slabs,
        wx=wx,
        wz=wz,
        wy_s=wy_s,
        wy_p=wy_p,
        inv_sqrt_wx=inv_sqrt_wx,
        inv_sqrt_wz=inv_sqrt_wz,
        inv_sqrt_wy_s=inv_sqrt_wy_s,
        inv_sqrt_wy_p=inv_sqrt_wy_p,
        s_cell_lo=s_cell_lo,
        s_cell_hi=s_cell_hi,
        s_cell_node_base=s_cell_nb,
        s_cell_hy=s_cell_hy,
        s_cell_rho=s_cell_rho,
        s_cell_reg=s_cell_reg,
        s_cell_D=s_cell_D,
        s_cell_Dv=s_cell_Dv,
        s_cell_has_visco=s_cell_has_visco,
        s_reg_D=s_reg_D,
        s_reg_Dv=s_reg_Dv,
        s_reg_has_visco=s_reg_has_visco,
        free_ux=free_ux,
        free_uy=free_uy,
        free_uz=free_uz,
        has_s_dir=has_s_dir,
        f_cell_lo=f_cell_lo,
        f_cell_hi=f_cell_hi,
        f_cell_node_base=f_cell_nb,
        f_cell_hy=f_cell_hy,
        f_cell_inv_K=f_cell_inv_K,
        f_cell_inv_rho=f_cell_inv_rho,
        free_p_mask=free_p_mask,
        has_f_dir=False,
        rad_y_diag=rad_y_diag,
        rad_left_diag=rad_left_diag,
        rad_right_diag=rad_right_diag,
        rad_back_diag=rad_back_diag,
        rad_front_diag=rad_front_diag,
        has_f_rad=has_f_rad,
        alpha_sp=alpha_sp,
        beta_sp=beta_sp,
        gx_node=gx_node,
        gz_node=gz_node,
        s_gy_node=s_gy_node,
        f_gy_node=f_gy_node,
        col_has_gx=col_has_gx,
        col_has_gz=col_has_gz,
        s_cell_has_gy=s_cell_has_gy,
        f_cell_has_gy=f_cell_has_gy,
        solid_has_damping=solid_has_damping,
        fluid_has_damping=fluid_has_damping,
        n_ifaces=len(interfaces),
        s_iface_fluid_row=s_iface_fluid_row,
        s_iface_c=s_iface_c,
        f_iface_solid_row=f_iface_solid_row,
        f_iface_c=f_iface_c,
        interfaces=interfaces,
        load_u1=None,
        load_u2=None,
        load_u3=None,
        load_p0=None,
        load_dp=None,
        pres_field=None,
        load_y=0.0,
        sensor_x=np.empty(0),
        sensor_y=0.0,
        sensor_z=0.0,
        sensor_coords=np.empty((0, 3)),
        sensor_grid_shape=None,
        sensor_region=regions_raw[-1],
        observable="displacement",
        sens_xbase=np.empty(0, dtype=np.int32),
        sens_ybase=np.empty(0, dtype=np.int32),
        sens_zbase=np.empty(0, dtype=np.int32),
        sens_wx=np.empty((0, p1)),
        sens_wy=np.empty((0, p1)),
        sens_wz=np.empty((0, p1)),
        sens_dwx=None,
        sens_dwy=None,
        sens_dwz=None,
        sens_pres_val=None,
        sens_pres_grad_x=None,
        sens_pres_grad_y=None,
        sens_pres_grad_z=None,
    )

    # 7. Exact local spatial forcing + 2-pass halo sum on seams
    source_kind = cfg_dict.get("source_kind", "traction")
    source_face = cfg_dict.get("source_boundary", "auto")
    if source_face == "auto":
        source_face = "interface" if source_kind == "traction" and has_top_hs else "top"
    source_y_cfg = cfg_dict.get("source_y")
    if source_kind == "acoustic_volume":
        load_y = float(source_y_cfg) if source_y_cfg is not None else 0.5 * (y_min + y_max)
    elif source_face == "interface":
        load_y = float(summary_dict["H_plate"] if source_y_cfg is None else source_y_cfg)
    else:
        face_y_map = {"bottom": y_min, "top": y_max}
        load_y = (
            float(face_y_map[source_face]) if source_face in face_y_map else 0.5 * (y_min + y_max)
        )

    source_region_name = cfg_dict.get("source_region")
    target_regions = [
        rs for rs in regions if source_region_name is None or rs.name == source_region_name
    ]

    def _touching(want_fluid: bool) -> list[RegionSlice]:
        return [
            rs
            for rs in target_regions
            if rs.is_fluid == want_fluid
            and (
                source_face in ("left", "right", "back", "front")
                or (rs.y_bot - tol <= load_y <= rs.y_top + tol)
            )
        ]

    sigma = float(cfg_dict["excitation_width"]) / 3.0
    source_x = float(cfg_dict["source_x"])
    source_z = float(cfg_dict["source_z"])
    profile = str(cfg_dict.get("spatial_profile", "gaussian")).strip().lower()
    piston_r = (
        float(cfg_dict["piston_radius"]) if cfg_dict.get("piston_radius") is not None else 0.0
    )

    raw_ls1 = np.zeros((Ny_s, Nz_loc, Nx_loc), dtype=np.float64)
    raw_ls2 = np.zeros((Ny_s, Nz_loc, Nx_loc), dtype=np.float64)
    raw_ls3 = np.zeros((Ny_s, Nz_loc, Nx_loc), dtype=np.float64)
    raw_lp = np.zeros((Ny_f, Nz_loc, Nx_loc), dtype=np.float64)
    raw_lp_dp = np.zeros((Ny_f, Nz_loc, Nx_loc), dtype=np.float64)
    pres_field: np.ndarray | None = None

    wx_own = np.zeros(Nx_loc, dtype=np.float64)
    wz_own = np.zeros(Nz_loc, dtype=np.float64)
    for a in range(p1):
        np.add.at(wx_own, idx_x_c[:, a], hx * gll_w[a])
        np.add.at(wz_own, idx_z_c[:, a], hz * gll_w[a])

    def _region_y_unit_load(rs: RegionSlice) -> np.ndarray:
        n_rows = rs.node_row_end - rs.node_row_start + 1
        wy_reg = np.zeros(n_rows, dtype=np.float64)
        for a in range(p1):
            wy_reg[a : a + degree * rs.ny : degree] += rs.hy * gll_w[a]
        return wy_reg

    def _region_y_nodes(rs: RegionSlice) -> np.ndarray:
        n_rows = rs.node_row_end - rs.node_row_start + 1
        yn = np.empty(n_rows, dtype=np.float64)
        for e in range(rs.ny):
            b = e * degree
            yn[b : b + p1] = rs.y_bot + (e + gll_x) * rs.hy
        return yn

    def _xz_face_load_local() -> np.ndarray:
        """Return element-owned ``(Nz_loc, Nx_loc)`` face load (BEFORE halo sum)."""
        if profile == "uniform":
            return wz_own[:, None] * wx_own[None, :]
        if profile == "line_z":
            gx_l = _build_1d_gaussian_load_slice(
                degree,
                decomp.ex0,
                nx_loc,
                decomp.nx_global,
                hx,
                source_x,
                sigma,
                local_periodic=loc_px,
                global_periodic=decomp.periodic_x,
            )
            return wz_own[:, None] * gx_l[None, :]
        if profile == "piston":
            return _build_2d_piston_load_slice(
                degree,
                decomp.ex0,
                nx_loc,
                decomp.ez0,
                nz_loc,
                decomp.nx_global,
                decomp.nz_global,
                hx,
                hz,
                source_x,
                source_z,
                piston_r,
                local_periodic_a=loc_px,
                local_periodic_b=loc_pz,
                global_periodic_a=decomp.periodic_x,
                global_periodic_b=decomp.periodic_z,
            )
        gx_l = _build_1d_gaussian_load_slice(
            degree,
            decomp.ex0,
            nx_loc,
            decomp.nx_global,
            hx,
            source_x,
            sigma,
            local_periodic=loc_px,
            global_periodic=decomp.periodic_x,
        )
        gz_l = _build_1d_gaussian_load_slice(
            degree,
            decomp.ez0,
            nz_loc,
            decomp.nz_global,
            hz,
            source_z,
            sigma,
            local_periodic=loc_pz,
            global_periodic=decomp.periodic_z,
        )
        return gz_l[:, None] * gx_l[None, :]

    def _yz_face_load_local(rs: RegionSlice, y_center: float) -> np.ndarray:
        """Return element-owned ``(Ny_rs, Nz_loc)`` face load for left/right faces."""
        wy_reg = _region_y_unit_load(rs)
        if profile in ("uniform", "line_z"):
            return wy_reg[:, None] * wz_own[None, :]
        if profile == "piston":
            return _build_2d_piston_load_slice(
                degree,
                decomp.ez0,
                nz_loc,
                0,
                rs.ny,
                decomp.nz_global,
                rs.ny,
                hz,
                rs.hy,
                source_z,
                y_center,
                piston_r,
                start_a=0.0,
                start_b=rs.y_bot,
                local_periodic_a=loc_pz,
                local_periodic_b=False,
                global_periodic_a=decomp.periodic_z,
                global_periodic_b=False,
            )
        gz_l = _build_1d_gaussian_load_slice(
            degree,
            decomp.ez0,
            nz_loc,
            decomp.nz_global,
            hz,
            source_z,
            sigma,
            local_periodic=loc_pz,
            global_periodic=decomp.periodic_z,
        )
        return wy_reg[:, None] * gz_l[None, :]

    def _yx_face_load_local(rs: RegionSlice, y_center: float) -> np.ndarray:
        """Return element-owned ``(Ny_rs, Nx_loc)`` face load for back/front faces."""
        wy_reg = _region_y_unit_load(rs)
        if profile == "uniform":
            return wy_reg[:, None] * wx_own[None, :]
        if profile == "piston":
            return _build_2d_piston_load_slice(
                degree,
                decomp.ex0,
                nx_loc,
                0,
                rs.ny,
                decomp.nx_global,
                rs.ny,
                hx,
                rs.hy,
                source_x,
                y_center,
                piston_r,
                start_a=0.0,
                start_b=rs.y_bot,
                local_periodic_a=loc_px,
                local_periodic_b=False,
                global_periodic_a=decomp.periodic_x,
                global_periodic_b=False,
            )
        gx_l = _build_1d_gaussian_load_slice(
            degree,
            decomp.ex0,
            nx_loc,
            decomp.nx_global,
            hx,
            source_x,
            sigma,
            local_periodic=loc_px,
            global_periodic=decomp.periodic_x,
        )
        return wy_reg[:, None] * gx_l[None, :]

    def _lateral_load_y(elig: list[RegionSlice]) -> float:
        y_lo = min(r.y_bot for r in elig)
        y_hi = max(r.y_top for r in elig)
        if source_y_cfg is not None:
            yv = float(source_y_cfg)
            if not (y_lo - tol <= yv <= y_hi + tol):
                raise ValueError(
                    f"source_y={yv:g} m lies outside eligible lateral region range "
                    f"[{y_lo:g}, {y_hi:g}] m"
                )
            return yv
        return 0.5 * (y_lo + y_hi)

    if source_kind == "traction":
        eligible = _touching(want_fluid=False)
        if not eligible:
            raise ValueError(f"Traction source at y={load_y:g} does not touch any solid region")
        if source_face in ("left", "right", "back", "front"):
            load_y = _lateral_load_y(eligible)
        orient = str(cfg_dict.get("source_orientation", "global")).strip().lower()
        if orient == "global":
            fx, fy, fz = (
                float(cfg_dict["source_fx"]),
                float(cfg_dict["source_fy"]),
                float(cfg_dict["source_fz"]),
            )
            fnorm = math.hypot(fx, math.hypot(fy, fz))
            fx, fy, fz = fx / fnorm, fy / fnorm, fz / fnorm
        else:
            s_out = -1.0 if orient == "inward_normal" else 1.0
            n_map = {
                "top": (0.0, 1.0, 0.0),
                "bottom": (0.0, -1.0, 0.0),
                "left": (-1.0, 0.0, 0.0),
                "right": (1.0, 0.0, 0.0),
                "back": (0.0, 0.0, -1.0),
                "front": (0.0, 0.0, 1.0),
                "interface": (0.0, 1.0, 0.0),
            }
            nx_n, ny_n, nz_n = n_map.get(source_face, (0.0, 1.0, 0.0))
            fx, fy, fz = s_out * nx_n, s_out * ny_n, s_out * nz_n

        if source_face in ("top", "bottom", "interface"):
            f_xz = _xz_face_load_local()
            for rs in eligible:
                row = rs.node_row_end if abs(rs.y_top - load_y) <= tol else rs.node_row_start
                raw_ls1[row] += fx * f_xz
                raw_ls2[row] += fy * f_xz
                raw_ls3[row] += fz * f_xz
                break
        elif source_face in ("left", "right"):
            if (source_face == "left" and decomp.rx == 0) or (
                source_face == "right" and decomp.rx == decomp.px - 1
            ):
                col = 0 if source_face == "left" else Nx_loc - 1
                for rs in eligible:
                    fl = _yz_face_load_local(rs, load_y)
                    r0, r1 = rs.node_row_start, rs.node_row_end + 1
                    raw_ls1[r0:r1, :, col] += fx * fl
                    raw_ls2[r0:r1, :, col] += fy * fl
                    raw_ls3[r0:r1, :, col] += fz * fl
        else:
            if (source_face == "back" and decomp.rz == 0) or (
                source_face == "front" and decomp.rz == decomp.pz - 1
            ):
                sl = 0 if source_face == "back" else Nz_loc - 1
                for rs in eligible:
                    fl = _yx_face_load_local(rs, load_y)
                    r0, r1 = rs.node_row_start, rs.node_row_end + 1
                    raw_ls1[r0:r1, sl, :] += fx * fl
                    raw_ls2[r0:r1, sl, :] += fy * fl
                    raw_ls3[r0:r1, sl, :] += fz * fl
        _halo_exchange_add_host(raw_ls1, decomp, comm)
        _halo_exchange_add_host(raw_ls2, decomp, comm)
        _halo_exchange_add_host(raw_ls3, decomp, comm)

    elif source_kind == "acoustic_volume":
        if profile == "piston":
            raise ValueError(
                "spatial_profile='piston' is a 2D face profile and does not apply to "
                "source_kind='acoustic_volume'; use 'gaussian', 'line_z', or 'uniform'"
            )
        eligible = [rs for rs in target_regions if rs.is_fluid]
        if not eligible:
            raise ValueError("acoustic_volume source requires an acoustic fluid source_region")
        rs = eligible[0]
        load_y = float(source_y_cfg) if source_y_cfg is not None else 0.5 * (rs.y_bot + rs.y_top)
        if not (rs.y_bot - tol <= load_y <= rs.y_top + tol):
            raise ValueError(
                f"acoustic_volume source at y={load_y:g} lies outside fluid region {rs.name!r}"
            )
        sl = slice(rs.node_row_start, rs.node_row_end + 1)
        if profile == "uniform":
            wy_reg = _region_y_unit_load(rs)
            vol_reg = (rs.y_top - rs.y_bot) * L_tot * W_tot
            raw_lp[sl] += (
                wy_reg[:, None, None] * wz_own[None, :, None] * wx_own[None, None, :]
            ) / vol_reg
        elif profile == "line_z":
            wy_reg = _region_y_unit_load(rs)
            gx_l = _build_1d_gaussian_load_slice(
                degree,
                decomp.ex0,
                nx_loc,
                decomp.nx_global,
                hx,
                source_x,
                sigma,
                local_periodic=loc_px,
                global_periodic=decomp.periodic_x,
            )
            raw_lp[sl] += wy_reg[:, None, None] * wz_own[None, :, None] * gx_l[None, None, :]
        else:
            gx_l = _build_1d_gaussian_load_slice(
                degree,
                decomp.ex0,
                nx_loc,
                decomp.nx_global,
                hx,
                source_x,
                sigma,
                local_periodic=loc_px,
                global_periodic=decomp.periodic_x,
                normalized=True,
            )
            gz_l = _build_1d_gaussian_load_slice(
                degree,
                decomp.ez0,
                nz_loc,
                decomp.nz_global,
                hz,
                source_z,
                sigma,
                local_periodic=loc_pz,
                global_periodic=decomp.periodic_z,
                normalized=True,
            )
            nq = 4 + degree
            tq, wq, L_q, _ = _quadrature_1d(degree, nq)
            pref_y = 1.0 / math.sqrt(2.0 * math.pi * sigma * sigma)
            y_starts = rs.y_bot + np.arange(rs.ny, dtype=np.float64) * rs.hy
            yq = y_starts[:, None] + rs.hy * tq[None, :]
            prof_y = pref_y * np.exp(-((yq - load_y) ** 2) / (2.0 * sigma * sigma))
            elem_y = (prof_y * (rs.hy * wq[None, :])) @ L_q
            ly = np.zeros(rs.node_row_end - rs.node_row_start + 1, dtype=np.float64)
            for a in range(p1):
                ly[a : a + degree * rs.ny : degree] += elem_y[:, a]
            raw_lp[sl] += ly[:, None, None] * gz_l[None, :, None] * gx_l[None, None, :]
        _halo_exchange_add_host(raw_lp, decomp, comm)

    elif source_kind == "acoustic_normal_acceleration":
        eligible = _touching(want_fluid=True)
        if not eligible:
            raise ValueError(
                f"acoustic_normal_acceleration at y={load_y:g} touches no fluid region"
            )
        if source_face in ("left", "right", "back", "front"):
            load_y = _lateral_load_y(eligible)
        if source_face in ("top", "bottom", "interface"):
            f_xz = _xz_face_load_local()
            for rs in eligible:
                row = rs.node_row_end if abs(rs.y_top - load_y) <= tol else rs.node_row_start
                raw_lp[row] += f_xz
                break
        elif source_face in ("left", "right"):
            if (source_face == "left" and decomp.rx == 0) or (
                source_face == "right" and decomp.rx == decomp.px - 1
            ):
                col = 0 if source_face == "left" else Nx_loc - 1
                for rs in eligible:
                    raw_lp[rs.node_row_start : rs.node_row_end + 1, :, col] += _yz_face_load_local(
                        rs, load_y
                    )
        else:
            if (source_face == "back" and decomp.rz == 0) or (
                source_face == "front" and decomp.rz == decomp.pz - 1
            ):
                sl = 0 if source_face == "back" else Nz_loc - 1
                for rs in eligible:
                    raw_lp[rs.node_row_start : rs.node_row_end + 1, sl, :] += _yx_face_load_local(
                        rs, load_y
                    )
        _halo_exchange_add_host(raw_lp, decomp, comm)

    elif source_kind == "acoustic_pressure":
        eligible = _touching(want_fluid=True)
        if not eligible:
            raise ValueError(f"acoustic_pressure at y={load_y:g} touches no fluid region")
        if source_face in ("left", "right", "back", "front"):
            load_y = _lateral_load_y(eligible)
        pres_field = np.zeros((Ny_f, Nz_loc, Nx_loc), dtype=np.float64)
        drive = np.zeros((Ny_f, Nz_loc, Nx_loc), dtype=bool)
        dx_loc = x_loc - source_x
        if decomp.periodic_x and L_tot > 0.0:
            dx_loc = dx_loc - L_tot * np.round(dx_loc / L_tot)
        dz_loc = z_loc - source_z
        if decomp.periodic_z and W_tot > 0.0:
            dz_loc = dz_loc - W_tot * np.round(dz_loc / W_tot)
        if source_face in ("top", "bottom", "interface"):
            if profile == "uniform":
                prof_xz = np.ones((Nz_loc, Nx_loc), dtype=np.float64)
            elif profile == "line_z":
                prof_xz = np.broadcast_to(
                    np.exp(-0.5 * (dx_loc / sigma) ** 2)[None, :], (Nz_loc, Nx_loc)
                ).copy()
            elif profile == "piston":
                prof_xz = ((dz_loc[:, None] ** 2 + dx_loc[None, :] ** 2) <= piston_r**2).astype(
                    np.float64
                )
            else:
                prof_xz = np.exp(
                    -0.5 * (dz_loc[:, None] ** 2 + dx_loc[None, :] ** 2) / (sigma * sigma)
                )
            for rs in eligible:
                row = rs.node_row_end if abs(rs.y_top - load_y) <= tol else rs.node_row_start
                drive[row] = True
                pres_field[row] = prof_xz
                break
        elif source_face in ("left", "right"):
            if (source_face == "left" and decomp.rx == 0) or (
                source_face == "right" and decomp.rx == decomp.px - 1
            ):
                col = 0 if source_face == "left" else Nx_loc - 1
                for rs in eligible:
                    r0, r1 = rs.node_row_start, rs.node_row_end + 1
                    drive[r0:r1, :, col] = True
                    if profile in ("uniform", "line_z"):
                        pres_field[r0:r1, :, col] = 1.0
                    elif profile == "piston":
                        dy_r = _region_y_nodes(rs) - load_y
                        pres_field[r0:r1, :, col] = (
                            (dy_r[:, None] ** 2 + dz_loc[None, :] ** 2) <= piston_r**2
                        ).astype(np.float64)
                    else:
                        pres_field[r0:r1, :, col] = np.exp(-0.5 * (dz_loc / sigma) ** 2)[None, :]
        else:
            if (source_face == "back" and decomp.rz == 0) or (
                source_face == "front" and decomp.rz == decomp.pz - 1
            ):
                sl = 0 if source_face == "back" else Nz_loc - 1
                for rs in eligible:
                    r0, r1 = rs.node_row_start, rs.node_row_end + 1
                    drive[r0:r1, sl, :] = True
                    if profile == "uniform":
                        pres_field[r0:r1, sl, :] = 1.0
                    elif profile == "piston":
                        dy_r = _region_y_nodes(rs) - load_y
                        pres_field[r0:r1, sl, :] = (
                            (dy_r[:, None] ** 2 + dx_loc[None, :] ** 2) <= piston_r**2
                        ).astype(np.float64)
                    else:
                        pres_field[r0:r1, sl, :] = np.exp(-0.5 * (dx_loc / sigma) ** 2)[None, :]

        if np.any(drive & (free_p_mask == 0)):
            raise ValueError(
                "Driven pressure intersects a pressure-release boundary; "
                "prescribe compatible boundary data on shared nodes"
            )
        free_p_mask[drive] = 0
        for _, s_row, f_row, sign, _ in interfaces:
            if np.any(pres_field[f_row] != 0.0):
                raw_ls2[s_row] -= sign * (wz[:, None] * wx[None, :]) * pres_field[f_row]
        lift_kp = _apply_fluid_phys_op_3d(model, pres_field, include_k=True, include_d=False)
        _halo_exchange_add_host(lift_kp, decomp, comm)
        raw_lp -= lift_kp
        if fluid_has_damping:
            # Diagonal part is already exact globally; only non-diagonal beta-sponge needs halo sum!
            lift_dp_nondiag = _apply_fluid_phys_op_3d(
                model, pres_field, include_k=False, include_d=True
            )
            # Subtract diagonal part before halo exchange, then add back once!
            m_diag = wy_p[:, None, None] * wz[None, :, None] * wx[None, None, :]
            diag_part = np.zeros_like(pres_field)
            if alpha_sp != 0.0:
                g_tot = f_gy_node[:, None, None] + gz_node[None, :, None] + gx_node[None, None, :]
                diag_part += (alpha_sp * g_tot * m_diag) * pres_field
            if has_f_rad:
                if np.any(rad_y_diag != 0.0):
                    diag_part += (rad_y_diag[:, None, None] * m_diag) * pres_field
                if np.any(rad_left_diag != 0.0):
                    diag_part[:, :, 0] += (rad_left_diag[:, None] * m_diag[:, :, 0]) * pres_field[
                        :, :, 0
                    ]
                if np.any(rad_right_diag != 0.0):
                    diag_part[:, :, -1] += (
                        rad_right_diag[:, None] * m_diag[:, :, -1]
                    ) * pres_field[:, :, -1]
                if np.any(rad_back_diag != 0.0):
                    diag_part[:, 0, :] += (rad_back_diag[:, None] * m_diag[:, 0, :]) * pres_field[
                        :, 0, :
                    ]
                if np.any(rad_front_diag != 0.0):
                    diag_part[:, -1, :] += (
                        rad_front_diag[:, None] * m_diag[:, -1, :]
                    ) * pres_field[:, -1, :]
            beta_part = lift_dp_nondiag - diag_part
            _halo_exchange_add_host(beta_part, decomp, comm)
            raw_lp_dp = diag_part + beta_part
    else:
        raise ValueError(f"Unsupported 3D MPI source_kind {source_kind!r}")

    model.load_y = float(load_y)
    model.n_fluid_dofs = int(np.count_nonzero(free_p_mask))
    model.has_f_dir = bool(Ny_f > 0 and model.n_fluid_dofs < model.n_fluid_all_dofs)
    model.pres_field = pres_field

    if Ny_s > 0:
        inv_ms_3d = (
            inv_sqrt_wy_s[:, None, None] * inv_sqrt_wz[None, :, None] * inv_sqrt_wx[None, None, :]
        )
        m1 = (
            free_uy[0][:, None, None] & free_uz[0][None, :, None] & free_ux[0][None, None, :]
        ).astype(np.float64)
        m2 = (
            free_uy[1][:, None, None] & free_uz[1][None, :, None] & free_ux[1][None, None, :]
        ).astype(np.float64)
        m3 = (
            free_uy[2][:, None, None] & free_uz[2][None, :, None] & free_ux[2][None, None, :]
        ).astype(np.float64)
        lu1 = raw_ls1 * m1 * inv_ms_3d
        lu2 = raw_ls2 * m2 * inv_ms_3d
        lu3 = raw_ls3 * m3 * inv_ms_3d
        model.load_u1 = lu1 if np.any(lu1 != 0.0) else None
        model.load_u2 = lu2 if np.any(lu2 != 0.0) else None
        model.load_u3 = lu3 if np.any(lu3 != 0.0) else None
    if Ny_f > 0:
        inv_mp_3d = (
            inv_sqrt_wy_p[:, None, None] * inv_sqrt_wz[None, :, None] * inv_sqrt_wx[None, None, :]
        )
        lp0 = (raw_lp * free_p_mask) * inv_mp_3d
        ldp = (raw_lp_dp * free_p_mask) * inv_mp_3d
        model.load_p0 = lp0 if np.any(lp0 != 0.0) else None
        model.load_dp = ldp if np.any(ldp != 0.0) else None

    # 8. Resolve global sensors (exact parity with model_3d.py) and partition to unique owning rank
    custom_3d_sensors = (
        cfg_dict.get("sensor_points") is not None or cfg_dict.get("sensor_layout") is not None
    )
    if custom_3d_sensors:
        from wavesimfem.geometry_spec import generate_sensor_coordinates

        s_spec = generate_sensor_coordinates(cfg_dict)
        pts_all = np.asarray(s_spec.coords, dtype=np.float64).reshape(-1, 3)
        sx_all, sy_all, sz_all = pts_all[:, 0], pts_all[:, 1], pts_all[:, 2]
        model.sensor_grid_shape = s_spec.grid_shape
        ref_y = float(sy_all[0]) if len(pts_all) > 0 else float(load_y)
        if field_layout:
            _, observable, selected_reg = resolve_sensor_region(
                {**cfg_dict, "sensor_y": ref_y}, summary_dict
            )
        else:
            observable = "displacement"
            _, _, selected_reg = resolve_sensor_region(
                {**cfg_dict, "sensor_y": ref_y, "sensor_observable": "displacement"}, summary_dict
            )
        global_sensor_y: float | np.ndarray = (
            float(ref_y) if len(pts_all) == 0 or np.allclose(sy_all, ref_y) else sy_all.copy()
        )
        global_sensor_z: float | np.ndarray = (
            float(sz_all[0])
            if len(pts_all) > 0 and np.allclose(sz_all, sz_all[0])
            else (sz_all.copy() if len(pts_all) > 0 else 0.5 * W_tot)
        )
    else:
        n_s_glob = int(cfg_dict["n_sensors"])
        sx_all = (
            float(cfg_dict["source_x"])
            + float(cfg_dict["sensor_offset"])
            + np.arange(n_s_glob, dtype=np.float64) * float(cfg_dict["sensor_pitch"])
        )
        if field_layout:
            default_sy, observable, selected_reg = resolve_sensor_region(cfg_dict, summary_dict)
        else:
            default_sy = float(
                cfg_dict["sensor_y"]
                if cfg_dict.get("sensor_y") is not None
                else (summary_dict["H_plate"] if has_top_hs else y_max)
            )
            observable = "displacement"
            _, _, selected_reg = resolve_sensor_region(
                {**cfg_dict, "sensor_y": default_sy, "sensor_observable": "displacement"},
                summary_dict,
            )
        sensor_z_scalar = float(
            cfg_dict["sensor_z"] if cfg_dict.get("sensor_z") is not None else 0.5 * W_tot
        )
        sy_all = np.full(n_s_glob, default_sy, dtype=np.float64)
        sz_all = np.full(n_s_glob, sensor_z_scalar, dtype=np.float64)
        pts_all = np.column_stack([sx_all, sy_all, sz_all])
        global_sensor_y = float(default_sy)
        global_sensor_z = float(sensor_z_scalar)

    n_sensors_global = len(pts_all)
    model.sensor_region = dict(selected_reg)
    model.observable = observable

    all_ybase = np.empty(n_sensors_global, dtype=np.int32)
    all_eta = np.empty(n_sensors_global, dtype=np.float64)
    all_hy = np.empty(n_sensors_global, dtype=np.float64)
    all_rho = np.empty(n_sensors_global, dtype=np.float64)
    if n_sensors_global > 0:
        want_fluid = observable in ("pressure", "particle_velocity")
        pref_reg_name = cfg_dict.get("sensor_region")
        for k in range(n_sensors_global):
            yk = float(sy_all[k])
            cands = [
                rs
                for rs in regions
                if rs.is_fluid == want_fluid
                and rs.y_bot - tol <= yk <= rs.y_top + tol
                and (pref_reg_name is None or rs.name == pref_reg_name)
            ]
            if not cands:
                raise ValueError(
                    f"3D sensor[{k}] at y={yk:g} m does not lie inside any compatible "
                    f"{'acoustic' if want_fluid else 'solid'} region"
                )
            rs_k = cands[0]
            u_y = (yk - rs_k.y_bot) / rs_k.hy
            ey_loc = math.floor(u_y)
            if ey_loc >= 1 and math.isclose(u_y, ey_loc, rel_tol=0.0, abs_tol=1e-12):
                ey_loc -= 1
            ey_loc = int(np.clip(ey_loc, 0, rs_k.ny - 1))
            all_ybase[k] = rs_k.node_row_start + ey_loc * degree
            all_eta[k] = float(np.clip((yk - (rs_k.y_bot + ey_loc * rs_k.hy)) / rs_k.hy, 0.0, 1.0))
            all_hy[k] = rs_k.hy
            all_rho[k] = float(rs_k.region["rho"])

        u_x = sx_all / hx
        ex_all = np.floor(u_x).astype(np.int64)
        on_xf = (ex_all >= 1) & np.isclose(u_x, ex_all, rtol=0.0, atol=1e-12)
        ex_all = np.clip(np.where(on_xf, ex_all - 1, ex_all), 0, decomp.nx_global - 1)

        u_z = sz_all / hz
        ez_all = np.floor(u_z).astype(np.int64)
        on_zf = (ez_all >= 1) & np.isclose(u_z, ez_all, rtol=0.0, atol=1e-12)
        ez_all = np.clip(np.where(on_zf, ez_all - 1, ez_all), 0, decomp.nz_global - 1)

        owned_mask = (
            (ex_all >= decomp.ex0)
            & (ex_all < decomp.ex1)
            & (ez_all >= decomp.ez0)
            & (ez_all < decomp.ez1)
        )
        local_sensor_ids = np.flatnonzero(owned_mask).astype(np.int64)
    else:
        ex_all = ez_all = np.empty(0, dtype=np.int64)
        local_sensor_ids = np.empty(0, dtype=np.int64)

    n_loc_s = len(local_sensor_ids)
    model.sensor_coords = pts_all[local_sensor_ids] if n_loc_s > 0 else np.empty((0, 3))
    model.sensor_x = model.sensor_coords[:, 0].copy() if n_loc_s > 0 else np.empty(0)
    model.sensor_y = global_sensor_y
    model.sensor_z = global_sensor_z

    if n_loc_s > 0:
        sx_l = sx_all[local_sensor_ids]
        sz_l = sz_all[local_sensor_ids]
        ex_l = ex_all[local_sensor_ids]
        ez_l = ez_all[local_sensor_ids]
        xi_s = np.clip((sx_l - ex_l * hx) / hx, 0.0, 1.0)
        zeta_s = np.clip((sz_l - ez_l * hz) / hz, 0.0, 1.0)
        eta_s = all_eta[local_sensor_ids]
        hy_l = all_hy[local_sensor_ids]
        rho_l = all_rho[local_sensor_ids]

        model.sens_xbase = ((ex_l - decomp.ex0) * degree).astype(np.int32)
        model.sens_zbase = ((ez_l - decomp.ez0) * degree).astype(np.int32)
        model.sens_ybase = all_ybase[local_sensor_ids]
        wx_s, dwx_ref = _eval_lagrange_1d(degree, xi_s)
        wy_s_arr, dwy_ref = _eval_lagrange_1d(degree, eta_s)
        wz_s, dwz_ref = _eval_lagrange_1d(degree, zeta_s)
        model.sens_wx, model.sens_wy, model.sens_wz = wx_s, wy_s_arr, wz_s

        if observable == "particle_velocity":
            inv_rf = -1.0 / rho_l
            model.sens_dwx = (inv_rf / hx)[:, None] * dwx_ref
            model.sens_dwy = (inv_rf / hy_l)[:, None] * dwy_ref
            model.sens_dwz = (inv_rf / hz)[:, None] * dwz_ref
            if pres_field is not None:
                pgx = np.zeros(n_loc_s, dtype=np.float64)
                pgy = np.zeros(n_loc_s, dtype=np.float64)
                pgz = np.zeros(n_loc_s, dtype=np.float64)
                for k in range(n_loc_s):
                    yi = model.sens_ybase[k] + np.arange(p1)
                    zi = (model.sens_zbase[k] + np.arange(p1)) % Nz_loc
                    xi = (model.sens_xbase[k] + np.arange(p1)) % Nx_loc
                    patch = pres_field[np.ix_(yi, zi, xi)]
                    pgx[k] = float(
                        np.einsum("a,b,c,abc->", wy_s_arr[k], wz_s[k], model.sens_dwx[k], patch)
                    )
                    pgy[k] = float(
                        np.einsum("a,b,c,abc->", model.sens_dwy[k], wz_s[k], wx_s[k], patch)
                    )
                    pgz[k] = float(
                        np.einsum("a,b,c,abc->", wy_s_arr[k], model.sens_dwz[k], wx_s[k], patch)
                    )
                if np.any(pgx != 0.0) or np.any(pgy != 0.0) or np.any(pgz != 0.0):
                    model.sens_pres_grad_x, model.sens_pres_grad_y, model.sens_pres_grad_z = (
                        pgx,
                        pgy,
                        pgz,
                    )
        elif observable == "pressure" and pres_field is not None:
            pval = np.zeros(n_loc_s, dtype=np.float64)
            for k in range(n_loc_s):
                yi = model.sens_ybase[k] + np.arange(p1)
                zi = (model.sens_zbase[k] + np.arange(p1)) % Nz_loc
                xi = (model.sens_xbase[k] + np.arange(p1)) % Nx_loc
                patch = pres_field[np.ix_(yi, zi, xi)]
                pval[k] = float(np.einsum("a,b,c,abc->", wy_s_arr[k], wz_s[k], wx_s[k], patch))
            if np.any(pval != 0.0):
                model.sens_pres_val = pval

    # Global active solid & fluid DOF counts via exact multiplicity-weighted Allreduce
    w_mult = mult_z[:, None] * mult_x[None, :]
    loc_solid_dofs = 0.0
    if Ny_s > 0:
        for c in range(3):
            fm = (
                free_uy[c][:, None, None] & free_uz[c][None, :, None] & free_ux[c][None, None, :]
            ).astype(np.float64)
            loc_solid_dofs += float(np.sum(fm * w_mult[None, :, :]))
    loc_fluid_dofs = (
        float(np.sum(free_p_mask.astype(np.float64) * w_mult[None, :, :])) if Ny_f > 0 else 0.0
    )
    glob_counts = np.asarray(
        comm.allreduce_sum(np.array([loc_solid_dofs, loc_fluid_dofs], dtype=np.float64))
    )
    n_solid_dofs_global = round(float(glob_counts[0]))
    n_fluid_dofs_global = round(float(glob_counts[1]))
    ndofs_global = n_solid_dofs_global + n_fluid_dofs_global
    if ndofs_global == 0:
        raise ValueError("The configured 3D wave system has no active unknowns")

    return LocalSubmodelBundle3D(
        model=model,
        decomp=decomp,
        x_coords_loc=x_loc,
        z_coords_loc=z_loc,
        x_coords_global=x_glob,
        z_coords_global=z_glob,
        n_sensors_global=n_sensors_global,
        local_sensor_ids=local_sensor_ids,
        global_sensor_coords=pts_all,
        mult_x=mult_x,
        mult_z=mult_z,
        ndofs_global=ndofs_global,
        n_solid_dofs_global=n_solid_dofs_global,
        n_fluid_dofs_global=n_fluid_dofs_global,
    )


# ---------------------------------------------------------------------------
# Parallel VTK .pvtr + Per-Rank .vtr Writer
# ---------------------------------------------------------------------------
class ParallelStructuredVTKWriter:
    """ParaView Parallel RectilinearGrid (``.pvtr`` + per-rank ``.vtr`` + ``.pvd``) exporter."""

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        bundle: LocalSubmodelBundle3D,
        comm: Any,
        *,
        dtype: str | np.dtype[Any] = "float32",
        compression_level: int = 1,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.snap_dir = self.output_dir / "vtk_snapshots"
        self.bundle = bundle
        self.model = bundle.model
        self.decomp = bundle.decomp
        self.comm = comm
        self.field_dtype = np.dtype(dtype)
        self.compression_level = int(compression_level)
        vtk_mode = str(self.model.cfg.get("vtk_mode", "auto")).strip().lower()
        if vtk_mode in ("slices", "surface") and self.decomp.rank == 0:
            warn(
                f"output.vtk_mode={vtk_mode!r} is not supported by ParallelStructuredVTKWriter "
                "under MPI; writing full 3D volume .pvtr/.vtr snapshots instead."
            )
        if self.decomp.rank == 0:
            self.snap_dir.mkdir(parents=True, exist_ok=True)
        comm.Barrier()

        # Precompute y coordinates matching StructuredVTKWriter
        m = self.model
        deg = m.degree
        gll_x, _, _ = _gll_1d(deg)
        self.y_solid = np.zeros(m.Ny_s, dtype=np.float64)
        self.y_fluid = np.zeros(m.Ny_f, dtype=np.float64)
        for rs in m.regions:
            arr = self.y_fluid if rs.is_fluid else self.y_solid
            for e in range(rs.ny):
                b = rs.node_row_start + e * deg
                arr[b : b + deg + 1] = rs.y_bot + (e + gll_x) * rs.hy

        self._solid_entries: list[tuple[float, int, str]] = []
        self._fluid_entries: list[tuple[float, int, str]] = []

    def __enter__(self) -> ParallelStructuredVTKWriter:
        return self

    def __exit__(self, *_: Any) -> None:
        self.flush_pvd()

    def _piece_extent(self, ny_slab: int) -> tuple[int, int, int, int, int, int]:
        d = self.decomp
        ix0 = d.ix0
        ix1 = ix0 + d.degree * d.nx_loc
        iz0 = d.iz0
        iz1 = iz0 + d.degree * d.nz_loc
        return (ix0, ix1, 0, ny_slab - 1, iz0, iz1)

    def _close_loc_periodic(self, arr: np.ndarray) -> np.ndarray:
        out = arr
        if self.decomp.local_periodic_z:
            out = np.concatenate([out, out[:, :1, ...]], axis=1)
        if self.decomp.local_periodic_x:
            out = np.concatenate([out, out[:, :, :1, ...]], axis=2)
        perm = (1, 0, 2, 3) if out.ndim == 4 else (1, 0, 2)
        return np.ascontiguousarray(out.transpose(perm))

    def _loc_coords_closed(self) -> tuple[np.ndarray, np.ndarray]:
        xc = self.bundle.x_coords_loc
        zc = self.bundle.z_coords_loc
        if self.decomp.local_periodic_x:
            xc = np.concatenate([xc, [float(self.model.layout.plate_length)]])
        if self.decomp.local_periodic_z:
            zc = np.concatenate([zc, [float(self.model.layout.plate_width)]])
        return xc, zc

    def _write_pvtr_master(
        self,
        path: Path,
        whole_extent: tuple[int, int, int, int, int, int],
        piece_specs: list[tuple[tuple[int, int, int, int, int, int], str]],
        point_fields: list[tuple[str, int]],
    ) -> None:
        from wavesimfem.vtk_export import _VTK_TYPE_MAP

        vtype = _VTK_TYPE_MAP[self.field_dtype.newbyteorder("<")]
        we = " ".join(str(v) for v in whole_extent)
        lines = [
            '<?xml version="1.0" encoding="utf-8"?>',
            '<VTKFile type="PRectilinearGrid" version="1.0" byte_order="LittleEndian">',
            f'  <PRectilinearGrid WholeExtent="{we}" GhostLevel="0">',
            "    <PCoordinates>",
            '      <PDataArray type="Float64" Name="x"/>',
            '      <PDataArray type="Float64" Name="y"/>',
            '      <PDataArray type="Float64" Name="z"/>',
            "    </PCoordinates>",
            "    <PPointData>",
            *(
                f'      <PDataArray type="{vtype}" Name="{name}" NumberOfComponents="{ncomp}"/>'
                for name, ncomp in point_fields
            ),
            "    </PPointData>",
            *(
                f'    <Piece Extent="{" ".join(str(v) for v in ext)}" Source="{src}"/>'
                for ext, src in piece_specs
            ),
            "  </PRectilinearGrid>",
            "</VTKFile>",
            "",
        ]
        path.write_text("\n".join(lines), encoding="utf-8")

    def write_step(
        self,
        step: int,
        time_val: float,
        *,
        u1: np.ndarray | None = None,
        u2: np.ndarray | None = None,
        u3: np.ndarray | None = None,
        v1: np.ndarray | None = None,
        v2: np.ndarray | None = None,
        v3: np.ndarray | None = None,
        p: np.ndarray | None = None,
    ) -> None:
        from wavesimfem.vtk_export import _write_vtr_file

        m = self.model
        d = self.decomp
        dt = self.field_dtype
        xc, zc = self._loc_coords_closed()
        nx_end = d.degree * d.nx_global
        nz_end = d.degree * d.nz_global

        if m.Ny_s > 0 and u1 is not None and u2 is not None and u3 is not None:
            for slab in m.solid_slabs:
                r0, r1 = slab.node_row_start, slab.node_row_end + 1
                ny_slab = r1 - r0
                disp = np.stack([u1[r0:r1], u2[r0:r1], u3[r0:r1]], axis=-1).astype(dt)
                arrs: list[tuple[str, np.ndarray, int]] = [
                    ("displacement", self._close_loc_periodic(disp), 3)
                ]
                pfields = [("displacement", 3)]
                if v1 is not None and v2 is not None and v3 is not None:
                    vel = np.stack([v1[r0:r1], v2[r0:r1], v3[r0:r1]], axis=-1).astype(dt)
                    arrs.append(("velocity", self._close_loc_periodic(vel), 3))
                    pfields.append(("velocity", 3))
                piece_name = f"solid_step{step:07d}_slab{slab.slab_id}_r{d.rank:04d}.vtr"
                ext = self._piece_extent(ny_slab)
                _write_vtr_file(
                    self.snap_dir / piece_name,
                    xc,
                    self.y_solid[r0:r1],
                    arrs,
                    z_coords=zc,
                    compression_level=self.compression_level,
                    extent=ext,
                )
                gathered = self.comm.gather((ext, piece_name), root=0)
                if d.rank == 0 and gathered is not None:
                    pvtr_name = f"solid_step{step:07d}_slab{slab.slab_id}.pvtr"
                    self._write_pvtr_master(
                        self.snap_dir / pvtr_name,
                        (0, nx_end, 0, ny_slab - 1, 0, nz_end),
                        gathered,
                        pfields,
                    )
                    self._solid_entries.append(
                        (float(time_val), slab.slab_id, f"vtk_snapshots/{pvtr_name}")
                    )

        if m.Ny_f > 0 and p is not None:
            for slab in m.fluid_slabs:
                r0, r1 = slab.node_row_start, slab.node_row_end + 1
                ny_slab = r1 - r0
                pres_vtr = self._close_loc_periodic(np.asarray(p[r0:r1], dtype=dt))
                piece_name = f"fluid_step{step:07d}_slab{slab.slab_id}_r{d.rank:04d}.vtr"
                ext = self._piece_extent(ny_slab)
                _write_vtr_file(
                    self.snap_dir / piece_name,
                    xc,
                    self.y_fluid[r0:r1],
                    [("pressure", pres_vtr, 1)],
                    z_coords=zc,
                    compression_level=self.compression_level,
                    extent=ext,
                )
                gathered = self.comm.gather((ext, piece_name), root=0)
                if d.rank == 0 and gathered is not None:
                    pvtr_name = f"fluid_step{step:07d}_slab{slab.slab_id}.pvtr"
                    self._write_pvtr_master(
                        self.snap_dir / pvtr_name,
                        (0, nx_end, 0, ny_slab - 1, 0, nz_end),
                        gathered,
                        [("pressure", 1)],
                    )
                    self._fluid_entries.append(
                        (float(time_val), slab.slab_id, f"vtk_snapshots/{pvtr_name}")
                    )

        self.comm.Barrier()
        if d.rank == 0:
            self.flush_pvd()

    def flush_pvd(self) -> None:
        if self.decomp.rank != 0:
            return
        for fname, entries in (
            ("solid_wavefield.pvd", self._solid_entries),
            ("fluid_pressure.pvd", self._fluid_entries),
        ):
            if not entries:
                continue
            lines = [
                '<?xml version="1.0" encoding="utf-8"?>',
                '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
                "  <Collection>",
                *(
                    f'    <DataSet timestep="{t:.12g}" group="" part="{part}" file="{rel}"/>'
                    for t, part, rel in entries
                ),
                "  </Collection>",
                "</VTKFile>",
                "",
            ]
            (self.output_dir / fname).write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Distributed 3D Matrix-Free Executor (CPU & 8-Color CUDA, RK4 & RKL2-Split)
# ---------------------------------------------------------------------------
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
        self._inv_ms = (
            (
                m.inv_sqrt_wy_s[:, None, None]
                * m.inv_sqrt_wz[None, :, None]
                * m.inv_sqrt_wx[None, None, :]
            ).astype(self.dtype)
            if m.Ny_s > 0
            else None
        )
        self._inv_mp = (
            (
                m.inv_sqrt_wy_p[:, None, None]
                * m.inv_sqrt_wz[None, :, None]
                * m.inv_sqrt_wx[None, None, :]
            ).astype(self.dtype)
            if m.Ny_f > 0
            else None
        )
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
            self._s_mask = self._s_g_tot = None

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
            self._f_mask = self._f_d_diag = None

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

            return cp.asnumpy(arr)
        return np.asarray(arr)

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
            assert f1 is not None and f2 is not None and f3 is not None
            inv_s = self._inv_ms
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
            assert pf is not None
            inv_p = self._inv_mp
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
        assert pif is not None
        assert m.sens_dwx is not None and m.sens_dwy is not None and m.sens_dwz is not None
        inv_p = self._inv_mp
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
        p_h = self._to_host(p).astype(np.float64)
        I_h = self._to_host(p_int).astype(np.float64)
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
        u1_p = (self._to_host(u1) * inv_s) if u1 is not None else None
        u2_p = (self._to_host(u2) * inv_s) if u2 is not None else None
        u3_p = (self._to_host(u3) * inv_s) if u3 is not None else None
        v1_p = (self._to_host(v1) * inv_s) if v1 is not None else None
        v2_p = (self._to_host(v2) * inv_s) if v2 is not None else None
        v3_p = (self._to_host(v3) * inv_s) if v3 is not None else None
        if p is not None:
            p_p = self._to_host(p) * inv_p
            if m.pres_field is not None and gk != 0.0:
                p_p = p_p + gk * m.pres_field
        else:
            p_p = None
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
        vtk_writer: ParallelStructuredVTKWriter | None = None,
        save_every: int = 1,
        s_solid: int = 0,
        s_fluid: int = 0,
    ) -> tuple[np.ndarray, list[np.ndarray], np.ndarray, float]:
        if integrator not in ("rk4", "rkl2_split"):
            raise ValueError(f"MPI 3D engine supports 'rk4' or 'rkl2_split', got {integrator!r}")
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
                r1, r2, r3 = self._apply_solid_nondiag_halo(
                    None, None, None, x1, x2, x3, include_k=False, include_d=True
                )
                l1 = -r1 * inv_ms
                l2 = -r2 * inv_ms
                l3 = -r3 * inv_ms
                if m.alpha_sp > 0.0:
                    da = sc(m.alpha_sp) * s_gtot
                    l1 -= da * x1
                    l2 -= da * x2
                    l3 -= da * x3
                if m.has_s_dir:
                    l1 *= s_mask[0]
                    l2 *= s_mask[1]
                    l3 *= s_mask[2]
                return l1, l2, l3

            def _damp_fluid(xp_in: Any) -> Any:
                rp = self._apply_fluid_nondiag_halo(None, xp_in, include_k=False, include_d=True)
                lp = -rp * inv_mp
                if f_ddiag is not None:
                    lp -= f_ddiag * xp_in
                if m.has_f_dir:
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
                    r1, r2, r3 = self._apply_solid_nondiag_halo(
                        u1i, u2i, u3i, v1i, v2i, v3i, include_k=True, include_d=(not is_rkl2)
                    )
                    a1 = -r1 * inv_ms
                    a2 = -r2 * inv_ms
                    a3 = -r3 * inv_ms
                    if (not is_rkl2) and m.alpha_sp > 0.0:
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
                        a1 *= s_mask[0]
                        a2 *= s_mask[1]
                        a3 *= s_mask[2]

                if m.Ny_f > 0:
                    rp = self._apply_fluid_nondiag_halo(
                        wi if is_rkl2 else pi,
                        None if is_rkl2 else wi,
                        include_k=True,
                        include_d=(not is_rkl2),
                    )
                    ap = -rp * inv_mp
                    if (not is_rkl2) and f_ddiag is not None:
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
                    au1, au2, au3 = v1.copy(), v2.copy(), v3.copy()
                    av1, av2, av3 = a1_1.copy(), a2_1.copy(), a3_1.copy()
                    tu1, tu2, tu3 = u1 + half_dt * v1, u2 + half_dt * v2, u3 + half_dt * v3
                    tv1, tv2, tv3 = v1 + half_dt * a1_1, v2 + half_dt * a2_1, v3 + half_dt * a3_1
                else:
                    tu1 = tu2 = tu3 = tv1 = tv2 = tv3 = None
                if m.Ny_f > 0:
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
                    au1 += two * tv1
                    au2 += two * tv2
                    au3 += two * tv3
                    av1 += two * a1_2
                    av2 += two * a2_2
                    av3 += two * a3_2
                    tu1, tu2, tu3 = u1 + half_dt * tv1, u2 + half_dt * tv2, u3 + half_dt * tv3
                    tv1, tv2, tv3 = v1 + half_dt * a1_2, v2 + half_dt * a2_2, v3 + half_dt * a3_2
                if m.Ny_f > 0:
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
                    au1 += two * tv1
                    au2 += two * tv2
                    au3 += two * tv3
                    av1 += two * a1_3
                    av2 += two * a2_3
                    av3 += two * a3_3
                    tu1, tu2, tu3 = u1 + dt_s * tv1, u2 + dt_s * tv2, u3 + dt_s * tv3
                    tv1, tv2, tv3 = v1 + dt_s * a1_3, v2 + dt_s * a2_3, v3 + dt_s * a3_3
                if m.Ny_f > 0:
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
                    u1 += dt6 * (au1 + tv1)
                    u2 += dt6 * (au2 + tv2)
                    u3 += dt6 * (au3 + tv3)
                    v1 += dt6 * (av1 + a1_4)
                    v2 += dt6 * (av2 + a2_4)
                    v3 += dt6 * (av3 + a3_4)
                if m.Ny_f > 0:
                    if not is_rkl2:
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

            if self.is_gpu:
                import cupy as cp

                cp.cuda.get_current_stream().synchronize()
            self.comm.Barrier()
            loop_seconds = pytime.perf_counter() - t_loop

        # Gather rank-local sensor columns into exact global sensor ordering on all ranks
        n_glob_s = self.bundle.n_sensors_global
        gathered = self.comm.gather((self.bundle.local_sensor_ids, loc_hist), root=0)
        if self.decomp.rank == 0:
            assert gathered is not None
            global_hist = [np.zeros((n_samples, n_glob_s), dtype=dt_t) for _ in range(ncomp)]
            for s_ids, h_list in gathered:
                if len(s_ids) > 0:
                    for ci in range(ncomp):
                        global_hist[ci][:, s_ids] = h_list[ci]
        else:
            global_hist = None
        global_hist = self.comm.bcast(global_hist, root=0)
        return times, global_hist, fluid_energy, loop_seconds


# ---------------------------------------------------------------------------
# High-Level MPI Entry Points
# ---------------------------------------------------------------------------
def solve_matrix_free_mpi_3d(
    cfg: Mapping[str, Any],
    *,
    comm: Any | None = None,
    mpi_grid: str | tuple[int, int] | list[int] | None = None,
    cuda_aware: str | bool | None = None,
    device: DeviceInfo | str | None = None,
    history_store: HistoryStore | None = None,
    quiet: bool = False,
    vtk_writer: ParallelStructuredVTKWriter | None = None,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """Solve a structured 3D model across ``P = Px * Pz`` MPI ranks (CPU or multi-GPU)."""
    _ = history_store  # Reserved for API parity with solve_matrix_free
    cfg_dict = dict(cfg) if "_config_source" in cfg else parse_and_resolve_config(custom_cfg=cfg)
    integrator = str(cfg_dict.get("integrator", "rk4")).lower().strip().replace("-", "_")
    if integrator not in ("rk4", "rkl2_split"):
        raise ValueError(f"MPI 3D engine supports 'rk4' or 'rkl2_split', got {integrator!r}")
    if normalize_subcycling(cfg_dict.get("subcycling", "off")) != "off":
        raise ValueError(
            "solver.subcycling is not supported with 3D MPI execution (--mpi); "
            "set solver.subcycling='off'."
        )
    grid_opt = normalize_mpi_grid(
        cfg_dict.get("mpi_grid", "auto") if mpi_grid is None else mpi_grid
    )
    ca_opt = cfg_dict.get("cuda_aware_mpi", "auto") if cuda_aware is None else cuda_aware
    wcomm = _wrap_comm(comm, cuda_aware=ca_opt)
    rank = wcomm.Get_rank()
    size = wcomm.Get_size()

    summary = structure_from_config(cfg_dict)
    layout = compute_mesh_layout(cfg_dict, summary)
    has_solid = any(not r.get("is_acoustic", False) for r in summary["all_regions"])
    has_acoustic = bool(summary.get("has_acoustic", False))
    sbcs = cfg_dict.get("solid_boundaries") or {}
    abcs = cfg_dict.get("acoustic_boundaries") or {}
    periodic_x = (has_solid and sbcs.get("left") == "periodic") or (
        has_acoustic and abcs.get("left") == "periodic"
    )
    periodic_z = (has_solid and sbcs.get("back") == "periodic") or (
        has_acoustic and abcs.get("back") == "periodic"
    )
    if periodic_x and (int(layout.nx) < 2 or int(layout.nx) % 2 != 0):
        raise ValueError(
            f"Periodic x-axis requires an even element count mesh.nx >= 2 (got {int(layout.nx)})"
        )
    if periodic_z and (int(layout.nz) < 2 or int(layout.nz) % 2 != 0):
        raise ValueError(
            f"Periodic z-axis requires an even element count mesh.nz >= 2 (got {int(layout.nz)})"
        )
    decomp = CartesianDecomp3D.build(
        rank,
        size,
        int(layout.nx),
        int(layout.nz),
        int(cfg_dict["degree"]),
        periodic_x=periodic_x,
        periodic_z=periodic_z,
        mpi_grid=grid_opt,
    )

    if isinstance(device, DeviceInfo):
        dev = device
    else:
        req = str(cfg_dict.get("device", "auto") if device is None else device)
        if req == "cpu":
            dev = CPU_DEVICE
        elif req in ("auto", "cuda"):
            local_rank = _detect_local_rank(wcomm)
            n_gpus = 0
            try:
                ensure_cuda_dll_directories()
                import cupy as cp

                n_gpus = int(cp.cuda.runtime.getDeviceCount())
            except Exception:
                n_gpus = 0
            if n_gpus > 0:
                gid = local_rank % n_gpus
                dev = select_device(f"cuda:{gid}", log_func=None if (quiet or rank != 0) else log)
            else:
                dev = select_device(req, log_func=None if (quiet or rank != 0) else log)
        else:
            dev = select_device(req, log_func=None if (quiet or rank != 0) else log)

    t_setup = pytime.perf_counter()
    bundle = build_local_submodel_3d(cfg_dict, decomp, wcomm, summary)
    m = bundle.model
    step_bound = normalize_step_bound(cfg_dict.get("step_bound", "gershgorin"))
    precision = _normalize_precision(str(cfg_dict.get("precision", "double")))
    record_energy = bool(cfg_dict.get("record_energy", True))

    loc_bounds = (
        matrix_free_certified_bounds_3d(m)
        if step_bound == "certified"
        else matrix_free_gershgorin_bounds_3d(m)
    )
    # Take exact global maximum spectral bounds across all ranks so dt_limit & RKL2 stages match 1-rank bit-for-bit
    bk_glob = wcomm.allreduce_max(loc_bounds["stiffness"])
    bd_glob = wcomm.allreduce_max(loc_bounds["damping"])
    bds_glob = wcomm.allreduce_max(loc_bounds["damping_solid"])
    bdf_glob = wcomm.allreduce_max(loc_bounds["damping_fluid"])
    bc_glob = wcomm.allreduce_max(loc_bounds["coupling"]) if m.field_layout else 0.0
    dt_limit = (
        strang_split_dt_limit(bk_glob, bc_glob)
        if integrator == "rkl2_split"
        else RK4_STABILITY_RADIUS / coupled_spectral_radius(bk_glob, bd_glob, bc_glob)
    )

    requested_dt = float(cfg_dict["dt"] or float(cfg_dict["CFL"]) * dt_limit)
    if requested_dt > dt_limit * (1.0 + 1e-12):
        raise ValueError(
            f"Requested dt={requested_dt:g} exceeds 3D MPI stability limit {dt_limit:g}"
        )
    dt_val, n_steps, stride = sampled_time_grid(cfg_dict, layout, requested_dt)
    s_solid = (
        rkl2_stage_count(dt_val, bds_glob)
        if (integrator == "rkl2_split" and m.solid_has_damping)
        else 0
    )
    s_fluid = (
        rkl2_stage_count(dt_val, bdf_glob)
        if (integrator == "rkl2_split" and m.fluid_has_damping)
        else 0
    )

    ca_active = bool(getattr(wcomm, "cuda_aware", False) and dev.is_gpu)
    ca_is_auto = ca_opt is None or (isinstance(ca_opt, str) and ca_opt.strip().lower() == "auto")
    if ca_active and ca_is_auto:
        dev_id = int(dev.device.split(":", 1)[1]) if ":" in dev.device else 0
        ca_active = _probe_cuda_aware_mpi(wcomm, dev_id)
    executor = MPIMatrixFreeExecutor3D(
        bundle, wcomm, device=dev, precision=precision, cuda_aware=ca_active
    )
    setup_seconds = pytime.perf_counter() - t_setup

    if rank == 0 and not quiet:
        log(
            f"  3D MPI Matrix-Free ({decomp.px}x{decomp.pz} = {size} ranks, Q{m.degree}, "
            f"{'CUDA-aware' if ca_active else 'staged'}): {bundle.ndofs_global:,} global DOFs, "
            f"dt={fmt_time(dt_val)}, {n_steps} steps on {dev.summary()}"
        )

    save_every = max(1, n_steps // int(cfg_dict["target_snapshots"]))
    want_vtk = bool(cfg_dict.get("write_vtk", False) or cfg_dict.get("write_vtx", False))
    with contextlib.ExitStack() as stack:
        active_vtk = vtk_writer
        if active_vtk is None and want_vtk:
            out_dir = cfg_dict.get("output_dir") or "results_wavesim_mpi_3d"
            active_vtk = stack.enter_context(ParallelStructuredVTKWriter(out_dir, bundle, wcomm))
        times, histories, fluid_energy, loop_seconds = executor.run(
            dt_val,
            n_steps,
            stride,
            integrator=integrator,
            record_energy=record_energy,
            vtk_writer=active_vtk,
            save_every=save_every,
            s_solid=s_solid,
            s_fluid=s_fluid,
        )

    if not all(all_finite_history(h) for h in histories) or not np.isfinite(fluid_energy).all():
        raise FloatingPointError("Non-finite histories in 3D MPI matrix-free simulation")

    runtime: dict[str, Any] = {
        "integrator": "RKL2-split" if integrator == "rkl2_split" else "RK4",
        "engine": executor.engine_name,
        "device": dev.device,
        "precision": executor.dtype.name,
        "quadrature": "gll",
        "step_bound": step_bound,
        "mpi_ranks": size,
        "mpi_grid": [decomp.px, decomp.pz],
        "cuda_aware_mpi": ca_active,
        "stiffness_bound": bk_glob,
        "damping_bound": bd_glob,
        "dt_limit": dt_limit,
        "sample_stride": stride,
    }
    if integrator == "rkl2_split":
        runtime["rkl2_stages_solid"] = int(s_solid)
        runtime["rkl2_stages_fluid"] = int(s_fluid)

    # Restore global sensor arrays & global DOF counts on model for clean result packaging
    m.sensor_coords = bundle.global_sensor_coords
    m.sensor_x = (
        bundle.global_sensor_coords[:, 0].copy() if bundle.n_sensors_global > 0 else np.empty(0)
    )
    m.n_solid_dofs = bundle.n_solid_dofs_global
    m.n_fluid_dofs = bundle.n_fluid_dofs_global
    res = package_solve_result(
        m,
        times=times,
        histories=histories,
        dt=dt_val,
        n_steps=n_steps,
        setup_seconds=setup_seconds,
        loop_seconds=loop_seconds,
        runtime=runtime,
        fluid_energy=fluid_energy,
        coupling_bound=bc_glob if m.field_layout else None,
    )
    if rank == 0:
        res._mpi_model_meta = SimpleNamespace(  # type: ignore[attr-defined]
            cfg=cfg_dict,
            summary=summary,
            layout=layout,
            dim=3,
            is_unstructured=False,
            field_layout=m.field_layout,
            observable=m.observable,
            sensor_region=m.sensor_region,
            sensor_x=m.sensor_x,
            sensor_y=m.sensor_y,
            sensor_z=m.sensor_z,
            sensor_coords=m.sensor_coords,
            sensor_grid_shape=m.sensor_grid_shape,
            load_y=m.load_y,
            ndofs_global=bundle.ndofs_global,
            n_solid_dofs=bundle.n_solid_dofs_global,
            n_fluid_dofs=bundle.n_fluid_dofs_global,
        )
    return res


def run_local_mpi_3d(
    cfg: Mapping[str, Any],
    *,
    mpi_grid: tuple[int, int] = (2, 1),
    device: DeviceInfo | str | None = None,
    quiet: bool = True,
) -> MatrixFreeSolveResult | MatrixFreeAcousticResult:
    """Execute a genuine multi-rank 3D MPI solve in-process via :class:`LocalMPIComm` threads."""
    px, pz = int(mpi_grid[0]), int(mpi_grid[1])
    size = px * pz
    comms = LocalMPIComm.create_group(size)
    results: list[Any] = [None] * size
    errors: list[BaseException | None] = [None] * size

    def _worker(r: int) -> None:
        try:
            results[r] = solve_matrix_free_mpi_3d(
                cfg,
                comm=comms[r],
                mpi_grid=(px, pz),
                device=device,
                quiet=quiet or (r != 0),
            )
        except BaseException as exc:  # pragma: no cover - surfaced on main thread
            errors[r] = exc

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for err in errors:
        if err is not None:
            raise err
    assert results[0] is not None
    return results[0]
