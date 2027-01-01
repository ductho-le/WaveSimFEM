"""Hardware detection and device selection for the single-process explicit engine.

Device requests are canonical strings:

``auto``
    First available CuPy CUDA device, else CPU.
``cpu``
    Host CPU via SciPy sparse kernels.
``cuda`` / ``cuda:N``
    NVIDIA GPU *N* (default 0) via CuPy.

Explicit accelerator requests that cannot be honored raise
:class:`DeviceUnavailableError` instead of silently running on the CPU.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import logging
import os
import re
import sys
import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wavesimfem.errors import BackendUnavailableError

logger = logging.getLogger(__name__)

_CUDA_DLL_DIRS: tuple[str, ...] | None = None
_CUDA_DLL_DIR_HANDLES: list[Any] = []
_CUDA_DLL_LOCK = threading.Lock()
_CUPY_PROBE_LOCK = threading.Lock()


def _get_win32_path() -> str:
    if sys.platform != "win32":
        return ""
    k32 = ctypes.windll.kernel32
    n = int(k32.GetEnvironmentVariableW("PATH", None, 0))
    if n <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(n)
    k32.GetEnvironmentVariableW("PATH", buf, n)
    return buf.value


def ensure_cuda_dll_directories() -> None:
    """Register pip-installed NVIDIA CUDA wheel ``bin`` directories on Windows.

    ``cupy-cuda12x[ctk]`` loads ``nvrtc64_*.dll`` via ``cuda-pathfinder``, but
    NVRTC itself subsequently loads ``nvrtc-builtins64_*.dll`` via standard
    Win32 ``LoadLibrary`` (which searches the native Win32 ``PATH``). Native
    extensions such as ``gmsh`` can also truncate the Win32 ``PATH`` without
    updating Python's ``os.environ``. Registering ``site-packages/nvidia/*/bin``
    via :func:`os.add_dll_directory` and verifying/restoring the live Win32
    ``PATH`` keeps standalone ``pip install wavesimfem[cuda]`` working reliably
    on Windows hosts without a system-wide CUDA Toolkit.
    """
    global _CUDA_DLL_DIRS
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return

    with _CUDA_DLL_LOCK:
        if _CUDA_DLL_DIRS is None:
            discovered: list[str] = []
            spec = importlib.util.find_spec("nvidia")
            if spec is not None and spec.submodule_search_locations:
                seen: set[str] = set()
                for loc in spec.submodule_search_locations:
                    root = Path(loc)
                    for pattern in ("*/bin", "*/bin/x64"):
                        for bin_dir in sorted(root.glob(pattern)):
                            if not bin_dir.is_dir():
                                continue
                            resolved = str(bin_dir.resolve())
                            norm = os.path.normcase(os.path.normpath(resolved))
                            if norm in seen:
                                continue
                            seen.add(norm)
                            discovered.append(resolved)
                            try:
                                _CUDA_DLL_DIR_HANDLES.append(os.add_dll_directory(resolved))
                            except OSError:
                                logger.debug("Could not register CUDA DLL directory: %s", resolved)
            _CUDA_DLL_DIRS = tuple(discovered)

        if not _CUDA_DLL_DIRS:
            return

        # Verify live Win32 PEB PATH (not just Python's cached os.environ dict).
        win_path = _get_win32_path()
        win_entries = [p for p in win_path.split(os.pathsep) if p]
        win_norm = {os.path.normcase(os.path.normpath(p)) for p in win_entries}
        missing = [
            d for d in _CUDA_DLL_DIRS if os.path.normcase(os.path.normpath(d)) not in win_norm
        ]
        if not missing:
            return

        # Merge any entries lost from Win32 PATH (e.g. after external gmsh.initialize())
        # back from Python's os.environ['PATH'] and prepend missing CUDA wheel dirs.
        py_entries = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        merged: list[str] = []
        merged_norm: set[str] = set()
        for p in (*missing, *win_entries, *py_entries):
            norm = os.path.normcase(os.path.normpath(p))
            if norm not in merged_norm:
                merged_norm.add(norm)
                merged.append(p)
        new_path = os.pathsep.join(merged)
        ctypes.windll.kernel32.SetEnvironmentVariableW("PATH", new_path)
        os.environ["PATH"] = new_path


DEVICE_CHOICES_HELP = "auto, cpu, cuda, cuda:N"
_DEVICE_RE = re.compile(r"^(auto|cpu|cuda(:\d+)?)$")


class DeviceUnavailableError(BackendUnavailableError):
    """An explicitly requested compute device is not available."""


@dataclass(frozen=True)
class DeviceInfo:
    """Hardware device descriptor."""

    backend: str  # 'cupy' or 'scipy'
    device: str  # e.g. 'cuda:0', 'cpu'
    name: str  # e.g. 'NVIDIA GeForce RTX 4090', 'Host CPU'
    total_memory_bytes: int | None = None
    compute_capability: tuple[int, int] | None = None

    @property
    def is_gpu(self) -> bool:
        return self.backend == "cupy" and self.device != "cpu"

    @property
    def memory_gb(self) -> float | None:
        if self.total_memory_bytes is None:
            return None
        return self.total_memory_bytes / (1024**3)

    def summary(self) -> str:
        if not self.is_gpu:
            return f"CPU engine ({self.backend})"
        mem_str = f" ({self.memory_gb:.1f} GB)" if self.memory_gb is not None else ""
        cc_str = (
            f" [SM {self.compute_capability[0]}.{self.compute_capability[1]}]"
            if self.compute_capability
            else ""
        )
        return f"{self.name} [{self.backend} → {self.device}]{mem_str}{cc_str}"


CPU_DEVICE = DeviceInfo(backend="scipy", device="cpu", name="Host CPU")


def normalize_device_request(requested: object) -> str:
    """Validate and canonicalize a device request string.

    Raises
    ------
    ValueError
        If the request is not one of ``auto``, ``cpu``, ``cuda``, ``cuda:N``.
    """
    req = str(requested).strip().lower() if requested is not None else "auto"
    if not _DEVICE_RE.match(req):
        raise ValueError(f"Invalid device '{requested}'. Choose from: {DEVICE_CHOICES_HELP}.")
    if req == "cuda":
        return "cuda:0"
    if req.startswith("cuda:"):
        return f"cuda:{int(req.split(':', 1)[1])}"
    return req


def is_cupy_available() -> bool:
    """Return True if CuPy is installed and sees at least one CUDA device."""
    ensure_cuda_dll_directories()
    # Upstream CuPy's cp.cuda.is_available() writes global ``_available = False``
    # before querying ``getDeviceCount()``, so concurrent first-init threads can
    # observe a spurious False. Serialize the availability probe under its own lock.
    with _CUPY_PROBE_LOCK:
        try:
            # On Windows pip-wheel installs (cupy-cuda12x[ctk]), CuPy's
            # _setup_win32_dll_directory() emits a UserWarning because splayed
            # site-packages/nvidia/* wheels have no single CUDA_PATH root, even
            # after ensure_cuda_dll_directories() registers every nvidia/*/bin
            # directory. Silence only that exact warning when pip wheel dirs are
            # active and no system CUDA_PATH is configured.
            with contextlib.ExitStack() as warn_stack:
                if (
                    sys.platform == "win32"
                    and not os.environ.get("CUDA_PATH")
                    and bool(_CUDA_DLL_DIRS)
                ):
                    warn_stack.enter_context(warnings.catch_warnings())
                    warnings.filterwarnings(
                        "ignore",
                        message=r"^CUDA path could not be detected\.",
                        category=UserWarning,
                    )
                import cupy as cp

            avail = bool(cp.cuda.is_available() and cp.cuda.runtime.getDeviceCount() > 0)
            if avail:
                # Preload cupyx on an empty GPU stack: CuPy's first ufunc lazily imports
                # cupyx.optimizing -> optuna, whose module-level try_import() retains
                # deferred ImportError tracebacks and would otherwise pin the first
                # GPU executor/arrays on the call stack in VRAM.
                with contextlib.suppress(ImportError):
                    import cupyx  # noqa: F401
            return avail
        except ImportError:
            return False
        except Exception as exc:  # noqa: BLE001 — CUDA driver/runtime probe may raise backend-specific errors
            logger.debug("CuPy present but unusable: %s", exc)
            return False


def detect_available_devices() -> list[DeviceInfo]:
    """Scan the environment and return all usable compute devices (CPU last)."""
    devices: list[DeviceInfo] = []

    if is_cupy_available():
        import cupy as cp

        for i in range(cp.cuda.runtime.getDeviceCount()):
            try:
                props = cp.cuda.runtime.getDeviceProperties(i)
                name = props["name"]
                major, minor = props.get("major"), props.get("minor")
                cc = (int(major), int(minor)) if major is not None and minor is not None else None
                devices.append(
                    DeviceInfo(
                        backend="cupy",
                        device=f"cuda:{i}",
                        name=name.decode("utf-8") if isinstance(name, bytes) else str(name),
                        total_memory_bytes=props.get("totalGlobalMem"),
                        compute_capability=cc,
                    )
                )
            except Exception as exc:  # noqa: BLE001 — CUDA device property probe may raise driver errors
                logger.debug("Failed querying CuPy device %d: %s", i, exc)

    devices.append(CPU_DEVICE)
    return devices


def select_device(
    requested: str = "auto",
    log_func: Callable[[str], None] | None = None,
) -> DeviceInfo:
    """Resolve a device request to a concrete :class:`DeviceInfo`.

    ``auto`` falls back to the CPU when no accelerator is present. Explicit
    accelerator requests (``cuda``, ``cuda:N``) raise
    :class:`DeviceUnavailableError` when they cannot be satisfied.
    """
    req = normalize_device_request(requested)

    def _log(msg: str) -> None:
        if log_func is not None:
            log_func(msg)

    if req == "cpu":
        return CPU_DEVICE

    avail = detect_available_devices()
    if req == "auto":
        gpus = [d for d in avail if d.is_gpu]
        if gpus:
            _log(f"  [Device] Auto-selected accelerator: {gpus[0].summary()}")
            return gpus[0]
        _log("  [Device] No supported accelerator found; using the host CPU engine.")
        return CPU_DEVICE

    matches = [d for d in avail if d.device == req]
    if matches:
        _log(f"  [Device] Selected {matches[0].summary()}")
        return matches[0]

    available = ", ".join(d.device for d in avail)
    if any(d.is_gpu for d in avail):
        hint = ""
    elif importlib.util.find_spec("cupy") is not None:
        hint = " CuPy is installed, but no compatible CUDA GPU/driver was detected."
    else:
        hint = " Install CuPy (pip install cupy-cuda12x) with a compatible CUDA driver."
    raise DeviceUnavailableError(
        f"Requested device '{req}' is not available (available: {available}).{hint}"
    )
