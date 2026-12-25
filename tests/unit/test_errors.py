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
