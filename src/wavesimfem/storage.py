"""Atomic file replacement and optional disk-backed measurement histories."""

from __future__ import annotations

import contextlib
import os
import stat
import tempfile
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import KW_ONLY, dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, BinaryIO, TextIO

import numpy as np
import yaml

HISTORY_CHUNK_BYTES = 8 * 1024**2
SUPPORTED_ARCHIVE_SCHEMA_VERSIONS: tuple[int, ...] = (1, 2)

_ARCHIVE_OBSERVABLE_SPEC: dict[str, tuple[str | None, str, str]] = {
    "displacement": ("sensor_data_x", "sensor_data_y", "m"),
    "pressure": (None, "sensor_data_pressure", "Pa"),
    "velocity": ("sensor_data_vx", "sensor_data_vy", "m/s"),
    "particle_velocity": ("sensor_data_vx", "sensor_data_vy", "m/s"),
    "darcy_velocity": ("sensor_data_qx", "sensor_data_qy", "m/s"),
}

_ARCHIVE_OBSERVABLE_Z_KEY: dict[str, str | None] = {
    "displacement": "sensor_data_z",
    "pressure": None,
    "velocity": "sensor_data_vz",
    "particle_velocity": "sensor_data_vz",
    "darcy_velocity": "sensor_data_qz",
}


def _read_umask() -> int:
    # The only portable query sets and restores the mask, so do it once at
    # import rather than racing other threads that create files.
    mask = os.umask(0)
    os.umask(mask)
    return mask


_UMASK = _read_umask()


def _output_mode(target: Path) -> int:
    """Permission bits for a replacement: keep an existing file's, else honour umask.

    ``mkstemp`` always creates ``0600`` files and ``os.replace`` preserves that,
    which would make every result unreadable to collaborators on shared systems.
    """
    try:
        return stat.S_IMODE(target.stat().st_mode)
    except FileNotFoundError:
        return 0o666 & ~_UMASK


@contextlib.contextmanager
def atomic_output(path: str | os.PathLike[str], *, binary: bool = False) -> Iterator[Any]:
    """Write beside the destination, then atomically replace it after flushing.

    Failure before replacement leaves the previous file intact. The temporary
    file is on the same filesystem, so replacement never becomes a copy. The
    result keeps the permissions of the file it replaces, or follows the umask.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    stream: BinaryIO | TextIO | None = None
    try:
        if hasattr(os, "fchmod"):
            os.fchmod(fd, _output_mode(target))
        stream = os.fdopen(fd, "wb") if binary else os.fdopen(fd, "w", encoding="utf-8")
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, target)
    finally:
        if stream is None:
            os.close(fd)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(name)


class HistoryStore:
    """Own memory maps for one simulation, closing them before scratch cleanup.

    Disk mode bounds measurement allocations, not OS page cache, solver
    workspace, timestamps, or the separate FFT postprocessing stage.
    """

    def __init__(self, mode: str = "memory", directory: str | None = None) -> None:
        if mode not in ("memory", "disk"):
            raise ValueError("history storage must be 'memory' or 'disk'")
        self.mode = mode
        if mode == "disk" and directory is not None:
            Path(directory).mkdir(parents=True, exist_ok=True)
        self._scratch = (
            tempfile.TemporaryDirectory(prefix=".wavesim-history-", dir=directory)
            if mode == "disk"
            else None
        )
        self._maps: list[np.memmap] = []
        self._closed = False

    def __enter__(self) -> HistoryStore:
        return self

    def close(self) -> None:
        """Close all memory maps and remove the temporary scratch directory."""
        self._closed = True
        first_error: BaseException | None = None
        try:
            for array in self._maps:
                # Closing the mapping also releases its file descriptor. No durable
                # flush is needed: these are scratch files and the archive is saved.
                # Contract: callers must not use these arrays (or views of them)
                # after exit; copy anything that has to outlive the store.
                mapping = getattr(array, "_mmap", None)
                if mapping is not None:
                    try:
                        mapping.close()
                    except BaseException as exc:  # noqa: BLE001 — close() preserves first error and re-raises
                        if first_error is None:
                            first_error = exc
        finally:
            self._maps.clear()
            if self._scratch is not None:
                try:
                    self._scratch.cleanup()
                except BaseException as exc:  # noqa: BLE001 — close() preserves first error and re-raises
                    if first_error is None:
                        first_error = exc
                finally:
                    self._scratch = None
        if first_error is not None:
            raise first_error

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def zeros(self, shape: tuple[int, int], dtype: Any = np.float64) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Cannot allocate history arrays on a closed HistoryStore")
        if self._scratch is None or 0 in shape:
            return np.zeros(shape, dtype=dtype)
        path = Path(self._scratch.name) / f"history-{len(self._maps)}.bin"
        result = np.memmap(path, mode="w+", dtype=dtype, shape=shape)
        # Newly extended files read as zeros without touching every memory page.
        self._maps.append(result)
        return result


def all_finite_history(array: np.ndarray, chunk_bytes: int = HISTORY_CHUNK_BYTES) -> bool:
    """Check recorded values without allocating a full-history boolean array."""
    arr = np.asarray(array)
    if not arr.size:
        return True
    if arr.ndim == 0:
        return bool(np.isfinite(arr))
    row_width = int(np.prod(arr.shape[1:])) or 1
    rows = max(1, chunk_bytes // max(1, row_width * arr.dtype.itemsize))
    return all(np.isfinite(arr[first : first + rows]).all() for first in range(0, len(arr), rows))


def _scalar(data: Mapping[str, Any], key: str, default: Any = None) -> Any:
    """Extract a 0-D / 1-element scalar from an archive mapping, decoding bytes."""
    if key not in data:
        return default
    value = np.asarray(data[key])
    if value.size != 1:
        return default
    value = value.item()
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _number(data: Mapping[str, Any], key: str, *, positive: bool = False) -> float | None:
    """Extract a finite float scalar from an archive mapping, or ``None``."""
    value = _scalar(data, key)
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if np.isfinite(result) and (not positive or result > 0) else None


def resolve_archive_observable(data: Mapping[str, Any]) -> tuple[str, str | None, str, str]:
    """Return ``(observable, key_x, key_y, si_unit)`` for a sensor archive mapping."""
    raw_obs = _scalar(data, "sensor_observable", None)
    if raw_obs is None:
        observable = (
            "pressure"
            if "sensor_data_pressure" in data and "sensor_data_y" not in data
            else "displacement"
        )
    else:
        observable = str(raw_obs)
    if observable not in _ARCHIVE_OBSERVABLE_SPEC:
        raise ValueError(f"Unsupported sensor observable {observable!r}")
    key_x, key_y, unit = _ARCHIVE_OBSERVABLE_SPEC[observable]
    return observable, key_x, key_y, unit


def resolve_archive_observable_components(
    data: Mapping[str, Any],
) -> tuple[str, tuple[str | None, str, str | None], str]:
    """Return ``(observable, (key_x, key_y, key_z), si_unit)`` for a 2D or 3D archive."""
    observable, key_x, key_y, unit = resolve_archive_observable(data)
    cand_z = _ARCHIVE_OBSERVABLE_Z_KEY[observable]
    key_z = cand_z if (cand_z is not None and cand_z in data) else None
    return observable, (key_x, key_y, key_z), unit


def _parse_int_field(raw: Any, name: str) -> int:
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"Invalid archive {name}: expected integer, got boolean {raw!r}")
    try:
        val_f = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid archive {name}: {raw!r}") from exc
    if not np.isfinite(val_f) or int(val_f) != val_f:
        raise ValueError(f"Invalid archive {name}: {raw!r}")
    return int(val_f)


@dataclass(frozen=True)
class ArchiveRecord(Mapping[str, Any]):
    """Typed, read-only record for a WaveSimFEM ``sensor_data.npz`` archive (v1/v2, 2D/3D).

    Implements :class:`collections.abc.Mapping` over ``data`` so existing readers
    that accept archive dicts work seamlessly alongside typed attribute access.
    """

    schema_version: int
    dimension: int
    observable: str
    units: str
    times: np.ndarray
    sensor_x: np.ndarray
    sensor_coords: np.ndarray
    data: Mapping[str, Any]
    _: KW_ONLY
    config: dict[str, Any] | None = None
    x_component: np.ndarray | None = None
    y_component: np.ndarray | None = None
    z_component: np.ndarray | None = None
    pressure: np.ndarray | None = None
    key_x: str | None = None
    key_y: str = ""
    key_z: str | None = None
    source_path: Path | None = None

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def scalar(self, key: str, default: Any = None) -> Any:
        """Return a 0-D scalar metadata value from the archive, decoding bytes."""
        return _scalar(self.data, key, default)

    def number(self, key: str, *, positive: bool = False) -> float | None:
        """Return a finite float metadata value from the archive, or ``None``."""
        return _number(self.data, key, positive=positive)


def _normalize_sensor_coords(
    data: Mapping[str, Any], sensor_x: np.ndarray, dimension: int
) -> np.ndarray:
    n_s = len(sensor_x)
    if "sensor_coords" in data:
        coords = np.asarray(data["sensor_coords"], dtype=np.float64)
        if coords.ndim == 2 and coords.shape == (n_s, dimension):
            return coords
        raise ValueError(
            f"Archive 'sensor_coords' shape {coords.shape} is incompatible with "
            f"dimension={dimension} and {n_s} sensors"
        )
    y_raw = data.get("sensor_y")
    if y_raw is None:
        y_vec = np.zeros(n_s, dtype=np.float64)
    else:
        y_arr = np.asarray(y_raw, dtype=np.float64)
        if y_arr.size == 1:
            y_vec = np.full(n_s, float(y_arr.item()), dtype=np.float64)
        elif y_arr.shape == (n_s,):
            y_vec = y_arr
        else:
            raise ValueError(
                f"Archive 'sensor_y' shape {y_arr.shape} is incompatible with {n_s} sensors"
            )
    if dimension == 3:
        z_raw = data.get("sensor_z")
        if z_raw is None:
            z_vec = np.zeros(n_s, dtype=np.float64)
        else:
            z_arr = np.asarray(z_raw, dtype=np.float64)
            if z_arr.size == 1:
                z_vec = np.full(n_s, float(z_arr.item()), dtype=np.float64)
            elif z_arr.shape == (n_s,):
                z_vec = z_arr
            else:
                raise ValueError(
                    f"Archive 'sensor_z' shape {z_arr.shape} is incompatible with {n_s} sensors"
                )
        return np.column_stack((sensor_x, y_vec, z_vec))
    return np.column_stack((sensor_x, y_vec))


def read_archive(
    source: str | os.PathLike[str] | Mapping[str, Any] | ArchiveRecord,
) -> ArchiveRecord:
    """Load and validate a WaveSimFEM ``sensor_data.npz`` archive into an :class:`ArchiveRecord`.

    Accepts a ``.npz`` file path, an output directory containing ``sensor_data.npz``,
    an open :class:`numpy.lib.npyio.NpzFile`, a :class:`Mapping`, or an existing
    :class:`ArchiveRecord` (returned unchanged).

    Raises
    ------
    FileNotFoundError
        If a path source (or ``<dir>/sensor_data.npz``) does not exist.
    ValueError
        If the archive is corrupt, uses an unsupported ``schema_version`` or
        ``dimension``, is missing required keys (``times``, ``sensor_x``, or the
        primary observable array), or has inconsistent history shapes.
    """
    if isinstance(source, ArchiveRecord):
        return source

    source_path: Path | None = None
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.is_dir():
            path = path / "sensor_data.npz"
        if not path.exists():
            raise FileNotFoundError(f"Archive file {path} not found.")
        source_path = path.resolve()
        try:
            loaded = np.load(path, allow_pickle=False)
            try:
                if not hasattr(loaded, "files"):
                    raise ValueError(f"Archive {path} is not a valid .npz mapping")
                raw: dict[str, Any] = {k: loaded[k] for k in loaded.files}
            finally:
                close = getattr(loaded, "close", None)
                if callable(close):
                    close()
        except (OSError, ValueError, zipfile.BadZipFile, EOFError) as exc:
            raise ValueError(f"Corrupt or unreadable archive {path}: {exc}") from exc
    elif isinstance(source, Mapping):
        raw = {str(k): source[k] for k in source}
    else:
        raise TypeError(
            f"read_archive expects a path, Mapping, or ArchiveRecord; got {type(source).__name__}"
        )

    # 1. Validate schema_version (v1 archives may omit schema_version)
    if "schema_version" in raw:
        sv_raw = _scalar(raw, "schema_version", None)
        if sv_raw is None:
            raise ValueError("Invalid archive schema_version: must be a scalar integer")
        schema_version = _parse_int_field(sv_raw, "schema_version")
    else:
        schema_version = 1
    if schema_version not in SUPPORTED_ARCHIVE_SCHEMA_VERSIONS:
        raise ValueError(
            f"Unsupported archive schema_version {schema_version!r}; "
            f"supported versions: {SUPPORTED_ARCHIVE_SCHEMA_VERSIONS}"
        )

    # 2. Resolve observable and verify required core arrays
    observable, (key_x, key_y, key_z), unit = resolve_archive_observable_components(raw)
    raw_units = _scalar(raw, "sensor_units", None)
    if raw_units is not None:
        raw_units_str = str(raw_units).strip()
        if raw_units_str and raw_units_str != unit:
            raise ValueError(
                f"Archive 'sensor_units' {raw_units_str!r} contradicts observable "
                f"{observable!r} (expected {unit!r})"
            )
    missing = {"times", "sensor_x", key_y} - raw.keys()
    if missing:
        raise ValueError(f"Archive is missing required key(s): {sorted(missing)}")

    times = np.asarray(raw["times"], dtype=np.float64)
    sensor_x = np.asarray(raw["sensor_x"], dtype=np.float64)
    if times.ndim != 1:
        raise ValueError(f"Archive 'times' must be 1D; got shape {times.shape}")
    if sensor_x.ndim != 1:
        raise ValueError(f"Archive 'sensor_x' must be 1D; got shape {sensor_x.shape}")

    expected_shape = (len(times), len(sensor_x))
    y_arr = np.asarray(raw[key_y], dtype=np.float64)
    if y_arr.shape != expected_shape:
        raise ValueError(
            f"Archive '{key_y}' shape {y_arr.shape} does not match expected shape {expected_shape}"
        )

    x_arr: np.ndarray | None = None
    if key_x is not None and key_x in raw:
        x_arr = np.asarray(raw[key_x], dtype=np.float64)
        if x_arr.shape != expected_shape:
            raise ValueError(
                f"Archive '{key_x}' shape {x_arr.shape} does not match expected shape {expected_shape}"
            )

    z_arr: np.ndarray | None = None
    if key_z is not None and key_z in raw:
        z_arr = np.asarray(raw[key_z], dtype=np.float64)
        if z_arr.shape != expected_shape:
            raise ValueError(
                f"Archive '{key_z}' shape {z_arr.shape} does not match expected shape {expected_shape}"
            )

    # 3. Validate or infer spatial dimension (2 or 3)
    if "dimension" in raw:
        dim_raw = _scalar(raw, "dimension", None)
        if dim_raw is None:
            raise ValueError("Invalid archive dimension: must be a scalar integer")
        dimension = _parse_int_field(dim_raw, "dimension")
    else:
        coords_raw = raw.get("sensor_coords")
        has_3d_coords = (
            coords_raw is not None
            and np.asarray(coords_raw).ndim == 2
            and np.asarray(coords_raw).shape[1] == 3
        )
        dimension = 3 if (z_arr is not None or "sensor_z" in raw or has_3d_coords) else 2
    if dimension not in (2, 3):
        raise ValueError(f"Unsupported archive dimension {dimension!r}; expected 2 or 3")
    if dimension == 2 and z_arr is not None:
        raise ValueError(f"Archive declares dimension=2 but contains 3D component '{key_z}'")

    sensor_coords = _normalize_sensor_coords(raw, sensor_x, dimension)

    # 4. Optional archived YAML provenance config
    config: dict[str, Any] | None = None
    if "simulation_config_yaml" in raw and raw["simulation_config_yaml"] is not None:
        raw_yaml = _scalar(raw, "simulation_config_yaml", None)
        if not isinstance(raw_yaml, str):
            raise ValueError("Invalid archived simulation_config_yaml")
        if raw_yaml != "":
            try:
                parsed = yaml.safe_load(raw_yaml)
            except (yaml.YAMLError, TypeError) as exc:
                raise ValueError("Invalid archived simulation_config_yaml") from exc
            if not isinstance(parsed, Mapping):
                raise ValueError("Archived simulation_config_yaml must contain a mapping")
            config = dict(parsed)

    pressure = y_arr if observable == "pressure" else None
    y_component = None if observable == "pressure" else y_arr

    return ArchiveRecord(
        schema_version=schema_version,
        dimension=dimension,
        observable=observable,
        units=unit,
        times=times,
        sensor_x=sensor_x,
        sensor_coords=sensor_coords,
        data=MappingProxyType(raw),
        config=config,
        x_component=x_arr,
        y_component=y_component,
        z_component=z_arr,
        pressure=pressure,
        key_x=key_x,
        key_y=key_y,
        key_z=key_z,
        source_path=source_path,
    )
