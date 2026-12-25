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
from wavesimfem.device import CPU_DEVICE, DeviceInfo, ensure_cuda_dll_directories, select_device
from wavesimfem.materials import (
    _gll_1d,
    compute_mesh_layout,
    resolve_quadrature,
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
    SlabSlice,
    _normalize_precision,
    _precompute_source_table,
)
from wavesimfem.matrix_free.model_3d import (
    StructuredWaveModel3D,
    _apply_fluid_phys_op_3d,
    _apply_solid_phys_op_3d,
    _build_structured_model_3d_window,
    _cell_gll_coords_1d,
    _HorizontalWindow3D,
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
from wavesimfem.spec import resolve_structured_boundaries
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
    boundary_spec = resolve_structured_boundaries(cfg_dict, summary_dict, layout)
    hx, hz = float(layout.h_x), float(layout.h_z)
    window = _HorizontalWindow3D(
        ex0=decomp.ex0,
        nx_loc=decomp.nx_loc,
        nx_glob=decomp.nx_global,
        ez0=decomp.ez0,
        nz_loc=decomp.nz_loc,
        nz_glob=decomp.nz_global,
        local_periodic_x=decomp.local_periodic_x,
        local_periodic_z=decomp.local_periodic_z,
        global_periodic_x=decomp.periodic_x,
        global_periodic_z=decomp.periodic_z,
        owns_left=(decomp.rx == 0),
        owns_right=(decomp.rx == decomp.px - 1),
        owns_back=(decomp.rz == 0),
        owns_front=(decomp.rz == decomp.pz - 1),
        has_xm_nbr=(decomp.nbr_xm >= 0),
        has_xp_nbr=(decomp.nbr_xp >= 0),
        has_zm_nbr=(decomp.nbr_zm >= 0),
        has_zp_nbr=(decomp.nbr_zp >= 0),
        is_global_domain=False,
    )

    model, local_sensor_ids, pts_all, x_loc, z_loc = _build_structured_model_3d_window(
        cfg_dict,
        summary_dict,
        layout,
        boundary_spec,
        window,
        degree=degree,
        quadrature=quadrature,
        halo_add=lambda arr: _halo_exchange_add_host(arr, decomp, comm),
    )

    x_glob = _cell_gll_coords_1d(degree, decomp.nx_global, hx, periodic=decomp.periodic_x)
    z_glob = _cell_gll_coords_1d(degree, decomp.nz_global, hz, periodic=decomp.periodic_z)

    # Multiplicity weights for exact global fluid energy & DOF Allreduce
    mult_x = np.ones(decomp.Nx_loc, dtype=np.float64)
    if decomp.nbr_xm >= 0:
        mult_x[0] = 0.5
    if decomp.nbr_xp >= 0:
        mult_x[-1] = 0.5
    mult_z = np.ones(decomp.Nz_loc, dtype=np.float64)
    if decomp.nbr_zm >= 0:
        mult_z[0] = 0.5
    if decomp.nbr_zp >= 0:
        mult_z[-1] = 0.5

    # Global active solid & fluid DOF counts via exact multiplicity-weighted Allreduce
    w_mult = mult_z[:, None] * mult_x[None, :]
    loc_solid_dofs = 0.0
    if model.Ny_s > 0:
        for c in range(3):
            fm = (
                model.free_uy[c][:, None, None]
                & model.free_uz[c][None, :, None]
                & model.free_ux[c][None, None, :]
            ).astype(np.float64)
            loc_solid_dofs += float(np.sum(fm * w_mult[None, :, :]))
    loc_fluid_dofs = (
        float(np.sum(model.free_p_mask.astype(np.float64) * w_mult[None, :, :]))
        if model.Ny_f > 0
        else 0.0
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
        n_sensors_global=len(pts_all),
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
