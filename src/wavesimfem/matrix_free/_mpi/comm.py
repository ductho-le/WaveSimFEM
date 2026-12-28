"""MPI communicator wrappers, local in-process fabric, and CUDA-aware detection."""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import threading
from typing import Any

import numpy as np

from wavesimfem.errors import MPIError, _MissingDependencyError
from wavesimfem.reporting import logger, warn

# Distinct MPI tags so Px==2 or Pz==2 periodic rings never collide!
_TAG_XM = 10  # sending left face (ix=0) to nbr_xm -> received as right face (buf_xp)
_TAG_XP = 11  # sending right face (ix=-1) to nbr_xp -> received as left face (buf_xm)
_TAG_ZM = 20  # sending back face (iz=0) to nbr_zm -> received as front face (buf_zp)
_TAG_ZP = 21  # sending front face (iz=-1) to nbr_zp -> received as back face (buf_zm)


# ---------------------------------------------------------------------------
# Communicator Abstraction: Real mpi4py + In-Process Deterministic LocalMPIComm
# ---------------------------------------------------------------------------
_MISSING = object()


class _LocalMPIAbortedError(MPIError):
    """Raised on peer ranks when another rank in ``LocalMPIComm`` aborts the fabric."""


class _LocalRequest:
    def __init__(
        self,
        event: threading.Event | None = None,
        recv_target: np.ndarray | None = None,
        *,
        fabric: _LocalMPIFabric | None = None,
        recv_key: tuple[int, int, int] | None = None,
    ) -> None:
        self._event = event
        self._recv_target = recv_target
        self._fabric = fabric
        self._recv_key = recv_key
        self._completed = event is not None and event.is_set()

    def Wait(self) -> None:
        if self._completed:
            if self._fabric is not None:
                self._fabric._raise_if_aborted()
            return
        if (
            self._fabric is not None
            and self._recv_key is not None
            and self._recv_target is not None
        ):
            data = self._fabric._wait_recv(self._recv_key)
            np.copyto(self._recv_target, data)
            self._completed = True
            return
        if self._event is not None:
            self._event.wait()
            self._completed = True
        if self._fabric is not None:
            self._fabric._raise_if_aborted()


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
        self._aborted = False
        self._abort_exc: BaseException | None = None

    def abort(self, exc: BaseException | None = None) -> None:
        """Poison the fabric and immediately wake every blocked peer rank."""
        with self._cond:
            self._aborted = True
            if (
                exc is not None
                and not isinstance(exc, _LocalMPIAbortedError)
                and self._abort_exc is None
            ):
                self._abort_exc = exc
            self._cond.notify_all()
        with self._coll_lock:
            for ev in self._coll_events.values():
                ev.set()
        self._barrier.abort()

    def _raise_if_aborted(self) -> None:
        if self._aborted:
            if self._abort_exc is not None:
                raise _LocalMPIAbortedError(
                    f"LocalMPIComm aborted by peer rank: {self._abort_exc}"
                ) from self._abort_exc
            raise _LocalMPIAbortedError("LocalMPIComm aborted by peer rank")

    def _wait_recv(self, key: tuple[int, int, int]) -> np.ndarray:
        with self._cond:
            while not self._aborted and not self._mailboxes.get(key):
                self._cond.wait()
            self._raise_if_aborted()
            return self._mailboxes[key].pop(0)

    def send_buf(self, src: int, dst: int, tag: int, buf: np.ndarray) -> _LocalRequest:
        copy_arr = np.array(buf, copy=True)
        with self._cond:
            self._raise_if_aborted()
            self._mailboxes.setdefault((src, dst, tag), []).append(copy_arr)
            self._cond.notify_all()
        ev = threading.Event()
        ev.set()
        return _LocalRequest(ev, fabric=self)

    def recv_into(self, src: int, dst: int, tag: int, out_buf: np.ndarray) -> _LocalRequest:
        key = (src, dst, tag)
        with self._cond:
            self._raise_if_aborted()
            if self._mailboxes.get(key):
                data = self._mailboxes[key].pop(0)
                np.copyto(out_buf, data)
                ev = threading.Event()
                ev.set()
                return _LocalRequest(ev, out_buf, fabric=self)
        return _LocalRequest(None, out_buf, fabric=self, recv_key=key)

    def collective_exchange(self, rank: int, payload: Any) -> list[Any]:
        with self._coll_lock:
            self._raise_if_aborted()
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
        self._raise_if_aborted()
        try:
            self._barrier.wait()
        except threading.BrokenBarrierError as exc:
            self._raise_if_aborted()
            raise MPIError("LocalMPIComm collective barrier broken unexpectedly") from exc
        self._raise_if_aborted()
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
            raise MPIError(f"MPI group size must be >= 1, got {size}")
        fabric = _LocalMPIFabric(size)
        return [cls(r, size, fabric) for r in range(size)]

    def _abort(self, exc: BaseException | None = None) -> None:
        """Abort the shared local fabric so peer ranks wake immediately."""
        self._fabric.abort(exc)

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
        self._fabric._raise_if_aborted()
        try:
            self._fabric._barrier.wait()
        except threading.BrokenBarrierError as exc:
            self._fabric._raise_if_aborted()
            raise MPIError("LocalMPIComm barrier broken unexpectedly") from exc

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

    def Gatherv(self, sendbuf: Any, recvbuf: Any, root: int = 0) -> None:
        """Buffer-based variable-count gather matching ``mpi4py.MPI.Comm.Gatherv``."""
        send_flat = np.ascontiguousarray(sendbuf).ravel()
        gathered = self._fabric.collective_exchange(self._rank, send_flat)
        if self._rank != int(root):
            return
        if recvbuf is None:
            raise MPIError("LocalMPIComm.Gatherv requires a receive buffer on root rank")
        if isinstance(recvbuf, np.ndarray):
            recv_arr = recvbuf.ravel()
            counts = [len(g) for g in gathered]
            displs = [int(sum(counts[:i])) for i in range(len(counts))]
        elif isinstance(recvbuf, (tuple, list)):
            recv_arr = np.asarray(recvbuf[0]).ravel()
            if len(recvbuf) == 2:
                spec = recvbuf[1]
                if (
                    isinstance(spec, (tuple, list))
                    and len(spec) == 2
                    and isinstance(spec[0], (tuple, list, np.ndarray))
                    and isinstance(spec[1], (tuple, list, np.ndarray))
                ):
                    counts = [int(c) for c in spec[0]]
                    displs = [int(d) for d in spec[1]]
                else:
                    counts = [int(c) for c in spec]
                    displs = [int(sum(counts[:i])) for i in range(len(counts))]
            elif len(recvbuf) >= 3:
                counts = [int(c) for c in recvbuf[1]]
                displs = [int(d) for d in recvbuf[2]]
            else:
                raise MPIError("Unsupported recvbuf specification for LocalMPIComm.Gatherv")
        else:
            raise MPIError("Unsupported recvbuf specification for LocalMPIComm.Gatherv")
        if len(counts) != self._size or len(displs) != self._size:
            raise MPIError(
                f"Gatherv counts/displs length mismatch: expected {self._size}, "
                f"got ({len(counts)}, {len(displs)})"
            )
        for r, arr in enumerate(gathered):
            cnt = counts[r]
            if len(arr) != cnt:
                raise MPIError(
                    f"Gatherv rank {r} sendbuf size {len(arr)} does not match count {cnt}"
                )
            if cnt > 0:
                d0 = displs[r]
                np.copyto(recv_arr[d0 : d0 + cnt], arr)

    def bcast(self, value: Any, root: int = 0) -> Any:
        gathered = self._fabric.collective_exchange(self._rank, value if self._rank == root else 0)
        return gathered[root]


class _MPI4PyWrapper:
    """Thin adapter normalizing ``mpi4py.MPI.Comm`` to WaveSimFEM's communicator interface."""

    def __init__(self, mpi_comm: Any, *, cuda_aware: str | bool = "auto") -> None:
        try:
            from mpi4py import MPI
        except ImportError as exc:
            raise _MissingDependencyError(
                "Multi-GPU MPI execution requires 'mpi4py' (install with "
                "`pip install 'wavesimfem[mpi]'`) or an explicit LocalMPIComm."
            ) from exc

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
        res: list[Any] | None = self._comm.gather(value, root=int(root))
        return res

    def Gatherv(self, sendbuf: Any, recvbuf: Any, root: int = 0) -> None:
        """Buffer-based variable-count gather delegating directly to ``mpi4py``."""
        self._comm.Gatherv(sendbuf, recvbuf, root=int(root))

    def bcast(self, value: Any, root: int = 0) -> Any:
        return self._comm.bcast(value, root=int(root))

    def Abort(self, errorcode: int = 1) -> None:
        self._comm.Abort(int(errorcode))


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
    # Auto-detect common CUDA-aware MPI environments (MPICH/OpenMPI/Cray/UCX-CUDA)
    if os.environ.get("MPICH_GPU_SUPPORT_ENABLED") == "1":
        return True
    if (
        os.environ.get("OMPI_MCA_opal_cuda_support") == "1"  # noqa: SIM112
        or os.environ.get("OMPI_MCA_OPAL_CUDA_SUPPORT") == "1"
    ):
        return True
    if "cuda" in os.environ.get("UCX_MODULE_DIR", "").strip().lower():
        return True
    # Query loaded OpenMPI library when mpi4py is active in-process (POSIX dlopen(NULL))
    if "mpi4py" in sys.modules and os.name != "nt":
        with contextlib.suppress(OSError, AttributeError, TypeError):
            query = getattr(ctypes.CDLL(None), "MPIX_Query_cuda_support", None)
            if query is not None:
                query.restype = ctypes.c_int
                if int(query()) == 1:
                    return True
    return False


def _probe_cuda_aware_mpi(comm: Any, dev_id: int, *, fallbacks: list[str] | None = None) -> bool:
    """Probe 1-element CuPy device Isend/Irecv across ranks with host-staging fallback."""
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
    except Exception as exc:  # noqa: BLE001 — CUDA/MPI probe errors vary by driver and MPI stack
        local_ok = 0
        err_msg = str(exc)
    all_ok = int(comm.allreduce_min(float(local_ok))) == 1
    if not all_ok:
        reason = (
            "CUDA-aware MPI probe failed"
            + (f" ({err_msg})" if err_msg else "")
            + "; falling back to host-staged GPU halo exchanges."
        )
        if fallbacks is not None:
            fallbacks.append(reason)
        if rank == 0:
            warn(reason)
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
            with contextlib.suppress(ValueError):
                return int(val)
    if isinstance(wcomm, _MPI4PyWrapper):
        shared = None
        try:
            shared = wcomm._comm.Split_type(wcomm._MPI.COMM_TYPE_SHARED)
            return int(shared.Get_rank())
        except (AttributeError, RuntimeError) as exc:
            logger.debug(
                "MPI COMM_TYPE_SHARED local-rank detection unavailable (%s); "
                "falling back to global rank",
                exc,
            )
        finally:
            if shared is not None:
                with contextlib.suppress(AttributeError, RuntimeError):
                    shared.Free()
    return int(wcomm.Get_rank())


def _wrap_comm(comm: Any | None, *, cuda_aware: str | bool = "auto") -> Any:
    if comm is None:
        try:
            from mpi4py import MPI
        except ImportError as exc:
            raise _MissingDependencyError(
                "Multi-GPU MPI execution requires 'mpi4py' (install with "
                "`pip install 'wavesimfem[mpi]'`) or an explicit LocalMPIComm."
            ) from exc
        return _MPI4PyWrapper(MPI.COMM_WORLD, cuda_aware=cuda_aware)
    if isinstance(comm, LocalMPIComm):
        return comm
    if isinstance(comm, _MPI4PyWrapper):
        ca_is_auto = isinstance(cuda_aware, str) and cuda_aware.strip().lower() == "auto"
        if not ca_is_auto:
            resolved = _resolve_cuda_aware(cuda_aware)
            if resolved != comm.cuda_aware:
                return type(comm)(comm._comm, cuda_aware=cuda_aware)
        return comm
    return _MPI4PyWrapper(comm, cuda_aware=cuda_aware)
