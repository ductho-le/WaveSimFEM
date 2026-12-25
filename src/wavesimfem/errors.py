"""Structured exception hierarchy for WaveSimFEM (WS5.1).

Every domain exception inherits both from :class:`WaveSimFEMError` and from the
built-in exception type it replaces (``ValueError``, ``RuntimeError``, or
``FloatingPointError``), so existing callers catching built-in exceptions keep
working unchanged while new callers can catch :class:`WaveSimFEMError` or a
specific subclass.
"""

from __future__ import annotations


class WaveSimFEMError(Exception):
    """Base class for all WaveSimFEM domain errors."""


class ConfigError(WaveSimFEMError, ValueError):
    """Invalid, unsupported, or inconsistent simulation configuration."""


class MeshError(WaveSimFEMError, ValueError):
    """Invalid geometry, mesh topology, Physical Group binding, or element quality."""


class StabilityBoundError(WaveSimFEMError, ValueError):
    """Requested time step exceeds the certified explicit stability bound."""


class ConvergenceError(WaveSimFEMError, RuntimeError):
    """Iterative linear/nonlinear solver failed to converge within tolerance."""


class NonFiniteStateError(WaveSimFEMError, FloatingPointError):
    """Non-finite (NaN or Inf) state detected during time integration or assembly."""


class BackendUnavailableError(WaveSimFEMError, RuntimeError):
    """Requested compute device or optional backend dependency is unavailable."""


class _MissingDependencyError(BackendUnavailableError, ImportError):
    """Internal optional-dependency error matching both ImportError and BackendUnavailableError."""


class MPIError(WaveSimFEMError, RuntimeError):
    """Distributed MPI decomposition, communicator, or halo-exchange failure."""


__all__ = [
    "BackendUnavailableError",
    "ConfigError",
    "ConvergenceError",
    "MPIError",
    "MeshError",
    "NonFiniteStateError",
    "StabilityBoundError",
    "WaveSimFEMError",
]
