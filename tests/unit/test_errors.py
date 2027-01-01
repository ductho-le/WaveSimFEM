"""Unit tests for the WaveSimFEM structured exception hierarchy (WS5.1)."""

from __future__ import annotations

import pytest

from wavesimfem.device import DeviceUnavailableError
from wavesimfem.errors import (
    BackendUnavailableError,
    ConfigError,
    ConvergenceError,
    MeshError,
    MPIError,
    NonFiniteStateError,
    StabilityBoundError,
    WaveSimFEMError,
)


@pytest.mark.ci
@pytest.mark.parametrize(
    ("exc_cls", "builtin_base"),
    [
        (ConfigError, ValueError),
        (MeshError, ValueError),
        (StabilityBoundError, ValueError),
        (ConvergenceError, RuntimeError),
        (NonFiniteStateError, FloatingPointError),
        (BackendUnavailableError, RuntimeError),
        (DeviceUnavailableError, RuntimeError),
        (MPIError, RuntimeError),
    ],
)
def test_error_hierarchy_and_builtin_compat(
    exc_cls: type[Exception],
    builtin_base: type[Exception],
) -> None:
    """Every domain exception subclasses WaveSimFEMError and its legacy built-in base."""
    assert issubclass(exc_cls, WaveSimFEMError)
    assert issubclass(exc_cls, builtin_base)

    err = exc_cls("synthetic failure message")
    assert isinstance(err, WaveSimFEMError)
    assert isinstance(err, builtin_base)
    assert str(err) == "synthetic failure message"

    with pytest.raises(WaveSimFEMError):
        raise err
    with pytest.raises(builtin_base):
        raise exc_cls("catchable as builtin")


@pytest.mark.ci
def test_device_unavailable_error_is_backend_unavailable_subclass() -> None:
    """DeviceUnavailableError subclasses BackendUnavailableError and keeps its name."""
    assert issubclass(DeviceUnavailableError, BackendUnavailableError)
    assert DeviceUnavailableError.__name__ == "DeviceUnavailableError"
    err = DeviceUnavailableError("CUDA requested but unavailable")
    assert isinstance(err, BackendUnavailableError)
    assert isinstance(err, WaveSimFEMError)
    assert isinstance(err, RuntimeError)


@pytest.mark.ci
def test_errors_module_all_exports_complete() -> None:
    """wavesimfem.errors.__all__ lists every domain exception class."""
    import wavesimfem.errors as errors

    expected = {
        "WaveSimFEMError",
        "ConfigError",
        "MeshError",
        "StabilityBoundError",
        "ConvergenceError",
        "NonFiniteStateError",
        "BackendUnavailableError",
        "MPIError",
    }
    assert set(errors.__all__) == expected
    for name in expected:
        cls = getattr(errors, name)
        assert issubclass(cls, WaveSimFEMError)


@pytest.mark.ci
def test_is_cupy_available_serializes_concurrent_first_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent threads probing CuPy availability must not see upstream _available=False race."""
    import sys
    import threading
    import time
    import types

    import wavesimfem.device as device

    available_state: dict[str, bool | None] = {"value": None}
    probe_started = threading.Event()
    release_probe = threading.Event()

    def _racy_is_available() -> bool:
        # Mirror upstream CuPy: write _available=False before querying getDeviceCount().
        if available_state["value"] is None:
            available_state["value"] = False
            probe_started.set()
            release_probe.wait(timeout=2.0)
            available_state["value"] = True
        return bool(available_state["value"])

    fake_runtime = types.SimpleNamespace(getDeviceCount=lambda: 1)
    fake_cuda = types.SimpleNamespace(is_available=_racy_is_available, runtime=fake_runtime)
    fake_cupy = types.ModuleType("cupy")
    fake_cupy.cuda = fake_cuda  # type: ignore[attr-defined]
    fake_cupyx = types.ModuleType("cupyx")

    monkeypatch.setattr(device, "ensure_cuda_dll_directories", lambda: None)
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)
    monkeypatch.setitem(sys.modules, "cupyx", fake_cupyx)

    results: list[bool] = []
    errors_seen: list[BaseException] = []

    def _worker() -> None:
        try:
            results.append(device.is_cupy_available())
        except BaseException as exc:  # pragma: no cover - defensive
            errors_seen.append(exc)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    assert probe_started.wait(timeout=2.0)
    t2.start()
    time.sleep(0.03)
    release_probe.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert not errors_seen
    assert results == [True, True]


@pytest.mark.ci
def test_is_cupy_available_filters_pip_wheel_cuda_path_warning_only_when_appropriate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Suppress CuPy's pip-wheel CUDA_PATH UserWarning only on win32 with wheel DLLs and unset CUDA_PATH."""
    import importlib
    import sys
    import types
    import warnings

    import wavesimfem.device as device

    def _run_probe(
        *,
        platform: str,
        cuda_path_env: str | None,
        dll_dirs: tuple[str, ...],
        extra_warning: str | None = None,
    ) -> list[str]:
        class _FakeLoader:
            def create_module(self, spec: object) -> types.ModuleType:
                return types.ModuleType("cupy")

            def exec_module(self, mod: types.ModuleType) -> None:
                warnings.warn(
                    "CUDA path could not be detected. Set CUDA_PATH environment variable if CuPy fails to load.",
                    UserWarning,
                    stacklevel=2,
                )
                if extra_warning is not None:
                    warnings.warn(extra_warning, UserWarning, stacklevel=2)
                mod.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
                    is_available=lambda: True,
                    runtime=types.SimpleNamespace(getDeviceCount=lambda: 1),
                )

        class _FakeFinder:
            def find_spec(self, fullname: str, path: object = None, target: object = None):
                if fullname == "cupy":
                    return importlib.machinery.ModuleSpec("cupy", _FakeLoader())
                return None

        monkeypatch.setattr(device.sys, "platform", platform)
        monkeypatch.setattr(device, "_CUDA_DLL_DIRS", dll_dirs)
        monkeypatch.setattr(device, "ensure_cuda_dll_directories", lambda: None)
        if cuda_path_env is None:
            monkeypatch.delenv("CUDA_PATH", raising=False)
        else:
            monkeypatch.setenv("CUDA_PATH", cuda_path_env)
        monkeypatch.delitem(sys.modules, "cupy", raising=False)
        monkeypatch.setitem(sys.modules, "cupyx", types.ModuleType("cupyx"))
        finder = _FakeFinder()
        monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert device.is_cupy_available() is True
        return [str(w.message) for w in caught]

    # 1. Windows + pip wheel DLLs + unset CUDA_PATH: exact warning filtered, unrelated warning kept
    msgs = _run_probe(
        platform="win32",
        cuda_path_env=None,
        dll_dirs=(r"C:\venv\Lib\site-packages\nvidia\cuda_nvrtc\bin",),
        extra_warning="unrelated cupy notice",
    )
    assert msgs == ["unrelated cupy notice"]

    # 2. System CUDA_PATH set: warning is NOT suppressed
    msgs_sys = _run_probe(
        platform="win32",
        cuda_path_env=r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4",
        dll_dirs=(r"C:\venv\Lib\site-packages\nvidia\cuda_nvrtc\bin",),
    )
    assert len(msgs_sys) == 1 and msgs_sys[0].startswith("CUDA path could not be detected.")

    # 3. No pip wheel DLL dirs registered: warning is NOT suppressed
    msgs_no_wheel = _run_probe(platform="win32", cuda_path_env=None, dll_dirs=())
    assert len(msgs_no_wheel) == 1 and msgs_no_wheel[0].startswith(
        "CUDA path could not be detected."
    )

    # 4. Non-Windows platform: warning is NOT suppressed
    msgs_linux = _run_probe(
        platform="linux",
        cuda_path_env=None,
        dll_dirs=("/venv/lib/site-packages/nvidia/cuda_nvrtc/bin",),
    )
    assert len(msgs_linux) == 1 and msgs_linux[0].startswith("CUDA path could not be detected.")
