"""Fault Mode 5: Disk-full (ENOSPC) and PermissionError during archive and atomic file writes.

Contract:
  1. Injecting ``OSError(errno.ENOSPC, ...)`` or ``PermissionError`` into ``os.replace``,
     file ``write``/``fsync``, ``np.savez``/``np.savez_compressed``, ``os.chmod``, or
     ``dump_config`` inside ``storage.atomic_output`` / ``_publishing.publish_archive``
     MUST raise cleanly.
  2. NO partial ``sensor_data.npz`` and NO stray temporary staging file (``.*.tmp``) or
     staging directory (``.wavesim-output-*`` / ``.wavesim-history-*``) may be left behind.
  3. Any pre-existing archive (``sensor_data.npz`` and ``simulation_config.yaml``) MUST
     remain byte-for-byte intact.
"""

from __future__ import annotations

import errno
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.robustness._fixtures import tiny_2d_solid_cfg

from wavesimfem import _publishing, solvers, storage


def _dir_snapshot(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(directory.iterdir()) if p.is_file()}


def _assert_no_stray_temps(directory: Path) -> None:
    names = [p.name for p in directory.iterdir()]
    stray = [n for n in names if n.startswith(".") or n.endswith(".tmp")]
    assert not stray, f"Stray temporary staging files/dirs left behind: {stray}"


# ---------------------------------------------------------------------------
# storage.atomic_output fault injection
# ---------------------------------------------------------------------------
@pytest.mark.ci
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: OSError(errno.ENOSPC, "No space left on device"),
        lambda: PermissionError(errno.EACCES, "Permission denied"),
    ],
    ids=["enospc", "permission_error"],
)
def test_atomic_output_write_failure_preserves_existing_and_cleans_tmp(
    tmp_path: Path, exc_factory: Any
) -> None:
    target = tmp_path / "result.bin"
    target.write_bytes(b"PREEXISTING_VALID_BYTES")

    with (
        pytest.raises((OSError, PermissionError)),
        storage.atomic_output(target, binary=True) as stream,
    ):
        stream.write(b"PARTIAL_CORRUPT")
        raise exc_factory()

    assert target.read_bytes() == b"PREEXISTING_VALID_BYTES"
    assert list(tmp_path.iterdir()) == [target]
    _assert_no_stray_temps(tmp_path)


@pytest.mark.ci
def test_atomic_output_fsync_enospc_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "fresh.bin"
    monkeypatch.setattr(
        storage.os,
        "fsync",
        lambda _fd: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left on device")),
    )
    with (
        pytest.raises(OSError) as exc_info,
        storage.atomic_output(target, binary=True) as stream,
    ):
        stream.write(b"DATA_BEFORE_FSYNC_FAIL")

    assert exc_info.value.errno == errno.ENOSPC
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.ci
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: OSError(errno.ENOSPC, "No space left on device"),
        lambda: PermissionError(errno.EACCES, "Permission denied"),
    ],
    ids=["enospc", "permission_error"],
)
def test_atomic_output_replace_failure_preserves_existing_and_cleans_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc_factory: Any
) -> None:
    target = tmp_path / "archive.dat"
    target.write_bytes(b"OLD_ARCHIVE")
    monkeypatch.setattr(storage.os, "replace", lambda _s, _d: (_ for _ in ()).throw(exc_factory()))
    with (
        pytest.raises((OSError, PermissionError)),
        storage.atomic_output(target, binary=True) as stream,
    ):
        stream.write(b"NEW_ARCHIVE")

    assert target.read_bytes() == b"OLD_ARCHIVE"
    assert list(tmp_path.iterdir()) == [target]
    _assert_no_stray_temps(tmp_path)


# ---------------------------------------------------------------------------
# _publishing.publish_archive fault injection
# ---------------------------------------------------------------------------
@pytest.mark.ci
@pytest.mark.parametrize("compressed", [False, True], ids=["uncompressed", "compressed"])
@pytest.mark.parametrize("has_existing", [False, True], ids=["fresh_dir", "preexisting_archive"])
def test_publish_archive_savez_enospc_cleans_staging_and_preserves_existing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    compressed: bool,
    has_existing: bool,
) -> None:
    out_dir = tmp_path / "out"
    if has_existing:
        _publishing.publish_archive(
            {"compress_output": compressed, "runtime": {"run_id": "v1"}},
            {"run_id": "v1", "sensor_data_y": np.array([1.0, 2.0])},
            str(out_dir),
        )
        before = _dir_snapshot(out_dir)
    else:
        out_dir.mkdir()
        before = {}

    def _fail_savez(stream: Any, **_arrays: Any) -> None:
        stream.write(b"TRUNCATED_ZIP_HEADER")
        raise OSError(errno.ENOSPC, "No space left on device")

    fn_name = "savez_compressed" if compressed else "savez"
    monkeypatch.setattr(_publishing.np, fn_name, _fail_savez)

    with pytest.raises(OSError) as exc_info:
        _publishing.publish_archive(
            {"compress_output": compressed, "runtime": {"run_id": "v2"}},
            {"run_id": "v2", "sensor_data_y": np.array([9.0, 9.0])},
            str(out_dir),
        )
    assert exc_info.value.errno == errno.ENOSPC
    _assert_no_stray_temps(out_dir)
    assert _dir_snapshot(out_dir) == before
    if not has_existing:
        assert not (out_dir / "sensor_data.npz").exists()
        assert not (out_dir / "simulation_config.yaml").exists()


@pytest.mark.ci
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: OSError(errno.ENOSPC, "No space left on device"),
        lambda: PermissionError(errno.EACCES, "Permission denied"),
    ],
    ids=["enospc", "permission_error"],
)
def test_publish_archive_replace_npz_failure_preserves_existing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc_factory: Any
) -> None:
    out_dir = tmp_path / "out"
    _publishing.publish_archive(
        {"compress_output": False, "runtime": {"run_id": "orig"}},
        {"run_id": "orig", "sensor_data_y": np.array([3.0, 4.0])},
        str(out_dir),
    )
    before = _dir_snapshot(out_dir)

    orig_replace = os.replace

    def _fail_commit(src: Any, dst: Any) -> None:
        if Path(dst) == out_dir / "sensor_data.npz":
            raise exc_factory()
        orig_replace(src, dst)

    monkeypatch.setattr(_publishing.os, "replace", _fail_commit)

    with pytest.raises((OSError, PermissionError)):
        _publishing.publish_archive(
            {"compress_output": False, "runtime": {"run_id": "new"}},
            {"run_id": "new", "sensor_data_y": np.array([99.0])},
            str(out_dir),
        )

    _assert_no_stray_temps(out_dir)
    assert _dir_snapshot(out_dir) == before


@pytest.mark.ci
def test_publish_archive_dump_config_enospc_cleans_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "out"
    _publishing.publish_archive(
        {"compress_output": False, "runtime": {"run_id": "orig"}},
        {"run_id": "orig"},
        str(out_dir),
    )
    before = _dir_snapshot(out_dir)

    monkeypatch.setattr(
        _publishing,
        "dump_config",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left on device")),
    )
    with pytest.raises(OSError) as exc_info:
        _publishing.publish_archive(
            {"compress_output": False, "runtime": {"run_id": "new"}},
            {"run_id": "new"},
            str(out_dir),
        )
    assert exc_info.value.errno == errno.ENOSPC
    _assert_no_stray_temps(out_dir)
    assert _dir_snapshot(out_dir) == before


@pytest.mark.ci
@pytest.mark.skipif(
    os.name == "nt", reason="POSIX mode mirroring via os.chmod is skipped on Windows"
)
def test_publish_archive_chmod_permission_error_cleans_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "out"
    _publishing.publish_archive(
        {"compress_output": False, "runtime": {"run_id": "orig"}},
        {"run_id": "orig"},
        str(out_dir),
    )
    before = _dir_snapshot(out_dir)

    monkeypatch.setattr(
        _publishing.os,
        "chmod",
        lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError(errno.EACCES, "chmod denied")),
    )
    with pytest.raises(PermissionError, match="chmod denied"):
        _publishing.publish_archive(
            {"compress_output": False, "runtime": {"run_id": "new"}},
            {"run_id": "new"},
            str(out_dir),
        )
    _assert_no_stray_temps(out_dir)
    assert _dir_snapshot(out_dir) == before


# ---------------------------------------------------------------------------
# End-to-end run_simulation & HistoryStore disk fault injection
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_run_simulation_disk_full_preserves_prior_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "sim_out"
    cfg = tiny_2d_solid_cfg(engine="matrix_free")
    cfg["output"]["output_dir"] = str(out_dir)

    # First run succeeds and writes valid archive
    npz_path, _ = solvers.run_simulation(cfg=cfg)
    assert Path(npz_path).exists()
    before = _dir_snapshot(out_dir)

    # Second run hits ENOSPC inside np.savez
    def _enospc(stream: Any, **_arrays: Any) -> None:
        stream.write(b"PARTIAL")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(_publishing.np, "savez", _enospc)
    with pytest.raises(OSError) as exc_info:
        solvers.run_simulation(cfg=cfg)
    assert exc_info.value.errno == errno.ENOSPC

    _assert_no_stray_temps(out_dir)
    assert _dir_snapshot(out_dir) == before


@pytest.mark.ci
def test_history_store_disk_cleans_up_scratch_on_enospc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disk-mode ``HistoryStore`` closes mappings and removes scratch dirs if allocation fails."""
    orig_memmap = storage.np.memmap
    calls = [0]

    def _fail_second_memmap(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        if calls[0] == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_memmap(*args, **kwargs)

    monkeypatch.setattr(storage.np, "memmap", _fail_second_memmap)
    first_arr = None
    with pytest.raises(OSError) as exc_info, storage.HistoryStore("disk", str(tmp_path)) as store:
        first_arr = store.zeros((8, 3), dtype=np.float64)
        store.zeros((8, 3), dtype=np.float64)

    assert exc_info.value.errno == errno.ENOSPC
    assert first_arr is not None and first_arr._mmap.closed
    assert list(tmp_path.iterdir()) == []
