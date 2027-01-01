"""Shared CUDA Graph capture, ring-buffer sizing, finiteness, and RKL2 helpers.

These utilities are imported lazily across :mod:`wavesimfem.gpu` and
:mod:`wavesimfem.matrix_free._cuda` (and future GPU executors) so every GPU
engine shares one capture/cleanup guard, one ring-buffer cap, one single-sync
finiteness reduction, and one RKL2 stage validator.  No CuPy import happens at
module import time so minimal CPU-only installations stay clean.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from typing import Any

import numpy as np

from wavesimfem import storage as _storage
from wavesimfem.reporting import warn

DEFAULT_MAX_GRAPH_NODES = 4096


def capture_cuda_graph(
    fn: Callable[[], None],
    *,
    max_nodes: int = DEFAULT_MAX_GRAPH_NODES,
    warmup_fn: Callable[[], None] | None = None,
    warn_prefix: str = "CUDA Graph capture",
    stream: Any | None = None,
    est_nodes: int | None = None,
    warn_on_node_cap: bool = False,
    fallbacks: list[str] | None = None,
) -> Any | None:
    """Capture ``fn()`` into a CUDA Graph with node-cap, warmup, and error cleanup.

    Parameters
    ----------
    fn:
        Zero-argument callable emitting the CUDA kernels to capture on the
        active capture stream.
    max_nodes:
        Maximum estimated graph node count permitted for capture.
    warmup_fn:
        Optional zero-argument callable executed and synchronized on the
        capture stream before ``begin_capture()``.
    warn_prefix:
        Prefix used in the fallback warning emitted if capture fails (or if
        ``warn_on_node_cap=True`` and ``est_nodes > max_nodes``).
    stream:
        Existing active CUDA stream (already entered by the caller) to capture
        on.  When ``None``, a fresh non-blocking CuPy stream is allocated after
        synchronizing the current stream.
    est_nodes:
        Optional estimated number of graph nodes; if greater than
        ``max_nodes``, capture is skipped and ``None`` is returned.
    warn_on_node_cap:
        If ``True``, emit a warning when skipping capture due to ``max_nodes``.
    fallbacks:
        Optional list that receives a human-readable fallback note whenever
        CUDA Graph capture is skipped or falls back to direct launches.

    Returns
    -------
    Any | None
        The captured CuPy CUDA Graph handle, or ``None`` if capture was skipped
        or failed (in which case any partial capture is terminated cleanly).
    """
    if est_nodes is not None and est_nodes > max_nodes:
        reason = (
            f"Skipping {warn_prefix} ({est_nodes} nodes > {max_nodes}); "
            "falling back to direct kernel launches."
        )
        if fallbacks is not None:
            fallbacks.append(reason)
        if warn_on_node_cap:
            warn(reason)
        return None

    if stream is None:
        import cupy as cp

        cp.cuda.get_current_stream().synchronize()
        cap_stream: Any = cp.cuda.Stream(non_blocking=True)
        stream_ctx: contextlib.AbstractContextManager[Any] = cap_stream
    else:
        cap_stream = stream
        stream_ctx = contextlib.nullcontext()

    capturing = False
    try:
        with stream_ctx:
            if warmup_fn is not None:
                warmup_fn()
                cap_stream.synchronize()
            cap_stream.begin_capture()
            capturing = True
            fn()
            graph = cap_stream.end_capture()
            capturing = False
        return graph
    except Exception as exc:  # noqa: BLE001 — CuPy/CUDA driver capture errors vary by backend
        if capturing:
            with contextlib.suppress(Exception):  # best-effort capture teardown
                cap_stream.end_capture()
        reason = f"{warn_prefix} unavailable ({exc}); falling back to direct kernel launches."
        if fallbacks is not None:
            fallbacks.append(reason)
        warn(reason)
        return None


def history_ring_rows(
    n_samples: int,
    row_bytes: int,
    max_rows: int | None = 256,
    *,
    chunk_bytes: int | None = None,
) -> int:
    """Compute a bounded on-device history ring-buffer row count.

    Parameters
    ----------
    n_samples:
        Maximum number of buffered sample rows needed (clamped to ``>= 1``).
    row_bytes:
        Byte footprint of one buffered row (clamped to ``>= 1``).
    max_rows:
        Optional hard upper cap on rows (default ``256``; pass ``None`` for
        byte-budget-only sizing, e.g. streaming ``history_callback`` chunks).
    chunk_bytes:
        Byte budget override; defaults to
        :data:`wavesimfem.storage.HISTORY_CHUNK_BYTES`.
    """
    budget = _storage.HISTORY_CHUNK_BYTES if chunk_bytes is None else int(chunk_bytes)
    rb = max(1, int(row_bytes))
    n = max(1, int(n_samples))
    rows = min(n, max(1, budget // rb))
    if max_rows is not None:
        rows = min(rows, max(1, int(max_rows)))
    return int(max(1, rows))


def check_arrays_finite_gpu(*arrays: Any) -> bool:
    """Return ``True`` iff every non-``None``, non-empty array is finite.

    For CuPy device arrays, per-array device-side reductions are combined
    asynchronously on the active CUDA stream with ``cupy.logical_and`` so only
    a **single** device-to-host synchronization occurs regardless of the number
    of arrays checked. Mixed NumPy/CuPy inputs are supported cleanly.
    """
    active = [a for a in arrays if a is not None and getattr(a, "size", 0) > 0]
    if not active:
        return True
    host = [a for a in active if isinstance(a, np.ndarray)]
    dev = [a for a in active if not isinstance(a, np.ndarray)]
    if host and not all(bool(np.isfinite(a).all()) for a in host):
        return False
    if not dev:
        return True
    import cupy as cp

    acc = cp.isfinite(dev[0]).all()
    for arr in dev[1:]:
        acc = cp.logical_and(acc, cp.isfinite(arr).all())
    return bool(acc)


def validate_rkl2_stages(
    s_solid: int,
    s_fluid: int,
    *,
    has_solid_damping: bool = True,
    has_fluid_damping: bool = True,
) -> tuple[int, int]:
    """Validate and mask Proposition 2 RKL2 stage counts for solid and fluid blocks.

    Returns ``(s_s, s_p)`` where each active stage count is either ``0`` or an
    odd integer ``>= 3``.
    """
    for label, raw in (("s_solid", s_solid), ("s_fluid", s_fluid)):
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
            raise ValueError(f"{label} must be an integer, got {raw!r}")
    s_s = int(s_solid) if has_solid_damping else 0
    s_p = int(s_fluid) if has_fluid_damping else 0
    for label, s_val in (("s_solid", s_s), ("s_fluid", s_p)):
        if s_val != 0 and (s_val < 3 or s_val % 2 == 0):
            raise ValueError(f"{label} must be 0 or an odd integer >= 3, got {s_val}")
    return s_s, s_p


__all__ = [
    "DEFAULT_MAX_GRAPH_NODES",
    "capture_cuda_graph",
    "check_arrays_finite_gpu",
    "history_ring_rows",
    "validate_rkl2_stages",
]
