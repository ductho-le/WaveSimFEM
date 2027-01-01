"""Unit tests for the shared typed archive reader ``storage.read_archive`` (WS8.4)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import wavesimfem as wf
from wavesimfem.storage import SUPPORTED_ARCHIVE_SCHEMA_VERSIONS, ArchiveRecord, read_archive

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
ALL_FROZEN_ARCHIVES = sorted(
    [
        *(FIXTURES_DIR / "v140" / "archives").glob("*.npz"),
        *(FIXTURES_DIR / "v150" / "archives").glob("*.npz"),
    ]
)
assert len(ALL_FROZEN_ARCHIVES) >= 9, f"Expected >= 9 frozen archives, found {ALL_FROZEN_ARCHIVES}"


def _minimal_v1_2d_dict() -> dict[str, Any]:
    t = np.linspace(0.0, 2e-6, 40)
    x = np.linspace(1e-3, 5e-3, 5)
    ux = np.sin(2.0 * np.pi * 1e6 * t[:, None]) * np.ones((1, len(x)))
    uy = np.cos(2.0 * np.pi * 1e6 * t[:, None]) * np.ones((1, len(x)))
    return {
        "times": t,
        "sensor_x": x,
        "sensor_y": 2.0e-3,
        "sensor_data_x": ux,
        "sensor_data_y": uy,
        "f_center": 1.0e6,
        "c_L": 6100.0,
        "c_T": 3100.0,
    }


@pytest.mark.ci
def test_public_exports_match_storage_module() -> None:
    """``ArchiveRecord`` and ``read_archive`` are exported at top-level ``wavesimfem``."""
    assert wf.ArchiveRecord is ArchiveRecord
    assert wf.read_archive is read_archive


@pytest.mark.ci
@pytest.mark.parametrize(
    "npz_path",
    ALL_FROZEN_ARCHIVES,
    ids=lambda p: f"{p.parent.parent.name}_{p.stem}",
)
def test_read_archive_loads_every_frozen_v140_and_v150_archive(npz_path: Path) -> None:
    """``read_archive`` normalizes every v1.4.0 & v1.5.0 archive cleanly into ``ArchiveRecord``."""
    rec = read_archive(npz_path)
    assert isinstance(rec, ArchiveRecord)
    assert rec.schema_version in SUPPORTED_ARCHIVE_SCHEMA_VERSIONS
    assert rec.dimension in (2, 3)
    assert rec.source_path == npz_path.resolve()
    assert rec.times.ndim == 1 and len(rec.times) > 0
    assert rec.sensor_x.ndim == 1 and len(rec.sensor_x) > 0
    assert rec.sensor_coords.ndim == 2 and rec.sensor_coords.shape[0] == len(rec.sensor_x)
    assert rec.sensor_coords.shape[1] in (2, 3)

    expected_shape = (len(rec.times), len(rec.sensor_x))
    if rec.observable == "pressure":
        assert rec.pressure is not None and rec.pressure.shape == expected_shape
        assert rec.y_component is None and rec.units == "Pa"
    else:
        assert rec.y_component is not None and rec.y_component.shape == expected_shape
        assert rec.pressure is None
        assert rec.x_component is not None and rec.x_component.shape == expected_shape
        if rec.dimension == 3:
            assert rec.z_component is not None and rec.z_component.shape == expected_shape

    # Read-only Mapping interface works seamlessly with structure_profile
    assert "times" in rec and len(rec) == len(rec.data)
    np.testing.assert_array_equal(rec["times"], rec.times)
    prof = wf.structure_profile(rec)
    assert prof["family"] and prof["title"]

    # Idempotent on ArchiveRecord
    assert read_archive(rec) is rec


@pytest.mark.ci
def test_read_archive_accepts_all_input_forms(tmp_path: Path) -> None:
    """``read_archive`` accepts file path, str, directory, NpzFile, Mapping, and ArchiveRecord."""
    raw = _minimal_v1_2d_dict()
    run_dir = tmp_path / "run_out"
    run_dir.mkdir()
    npz_path = run_dir / "sensor_data.npz"
    np.savez(npz_path, **raw)

    r_path = read_archive(npz_path)
    r_str = read_archive(str(npz_path))
    r_dir = read_archive(run_dir)
    r_dict = read_archive(raw)
    with np.load(npz_path, allow_pickle=False) as npz_handle:
        r_npz = read_archive(npz_handle)

    for rec in (r_path, r_str, r_dir, r_dict, r_npz):
        assert rec.schema_version == 1
        assert rec.dimension == 2
        assert rec.observable == "displacement"
        assert rec.units == "m"
        assert rec.sensor_coords.shape == (5, 2)
        np.testing.assert_allclose(rec.sensor_coords[:, 1], 2.0e-3)
        assert rec.x_component is not None and rec.y_component is not None
        assert rec.z_component is None and rec.pressure is None
        assert rec.config is None

    assert r_dir.source_path == npz_path.resolve()
    assert r_dict.source_path is None
    assert read_archive(r_path) is r_path


@pytest.mark.ci
def test_read_archive_normalizes_v2_3d_and_is_immutable() -> None:
    """v2 3D archives infer/validate 3D coordinates, z_component, and enforce read-only record."""
    t = np.linspace(0.0, 1e-6, 16)
    x = np.linspace(0.0, 4e-3, 4)
    z = np.full(4, 2e-3)
    vx = np.ones((16, 4))
    vy = 2.0 * np.ones((16, 4))
    vz = 3.0 * np.ones((16, 4))
    raw = {
        "schema_version": 2,
        "dimension": 3,
        "sensor_observable": "particle_velocity",
        "times": t,
        "sensor_x": x,
        "sensor_y": 1.5e-3,
        "sensor_z": z,
        "sensor_data_vx": vx,
        "sensor_data_vy": vy,
        "sensor_data_vz": vz,
        "simulation_config_yaml": "geometry:\n  dimension: 3\n",
    }
    rec = read_archive(raw)
    assert rec.schema_version == 2
    assert rec.dimension == 3
    assert rec.observable == "particle_velocity"
    assert rec.units == "m/s"
    assert rec.sensor_coords.shape == (4, 3)
    np.testing.assert_allclose(rec.sensor_coords[:, 2], 2e-3)
    assert (
        rec.x_component is not None and rec.y_component is not None and rec.z_component is not None
    )
    assert rec.config == {"geometry": {"dimension": 3}}

    # Immutability: frozen dataclass + MappingProxyType data
    with pytest.raises(dataclasses.FrozenInstanceError):
        rec.dimension = 2  # type: ignore[misc]
    with pytest.raises(TypeError):
        rec.data["dimension"] = 2  # type: ignore[index]


@pytest.mark.ci
def test_read_archive_rejects_missing_corrupt_and_invalid_archives(tmp_path: Path) -> None:
    """Missing files, corrupt bytes, missing keys, bad schema/dimension/shapes fail clearly."""
    # Missing file and empty directory without sensor_data.npz
    with pytest.raises(FileNotFoundError):
        read_archive(tmp_path / "does_not_exist.npz")
    empty_dir = tmp_path / "empty_run"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        read_archive(empty_dir)

    # Corrupt non-zip bytes
    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"not a valid npz archive")
    with pytest.raises(ValueError, match="Corrupt"):
        read_archive(corrupt)

    # Missing required keys (each error names the missing key)
    base = _minimal_v1_2d_dict()
    for drop_key in ("times", "sensor_x", "sensor_data_y"):
        bad = {k: v for k, v in base.items() if k != drop_key}
        with pytest.raises(ValueError, match=drop_key):
            read_archive(bad)

    # Missing pressure key when observable == pressure
    with pytest.raises(ValueError, match="sensor_data_pressure"):
        read_archive(
            {"times": base["times"], "sensor_x": base["sensor_x"], "sensor_observable": "pressure"}
        )

    # Unsupported / invalid schema_version
    for bad_sv in (0, -1, 99, True, "v9"):
        with pytest.raises(ValueError, match="schema_version"):
            read_archive({**base, "schema_version": bad_sv})

    # Invalid dimension
    for bad_dim in (1, 4, False):
        with pytest.raises(ValueError, match="dimension"):
            read_archive({**base, "dimension": bad_dim})

    # Unsupported observable
    with pytest.raises(ValueError, match="Unsupported sensor observable"):
        read_archive({**base, "sensor_observable": "temperature"})

    # Mismatched history shape
    with pytest.raises(ValueError, match="shape"):
        read_archive({**base, "sensor_data_y": base["sensor_data_y"].T})

    # Corrupt simulation_config_yaml
    with pytest.raises(ValueError, match="simulation_config_yaml"):
        read_archive({**base, "simulation_config_yaml": "- not_a_mapping\n"})

    # Non-string or multi-element simulation_config_yaml raises ValueError (never AttributeError)
    for bad_yaml in (np.array(42), np.array(["a: 1\n", "b: 2\n"])):
        with pytest.raises(ValueError, match="simulation_config_yaml"):
            read_archive({**base, "simulation_config_yaml": bad_yaml})

    # Plain .npy file (not .npz archive) raises ValueError (never TypeError)
    npy_path = tmp_path / "plain_array.npy"
    np.save(npy_path, np.arange(5))
    with pytest.raises(ValueError, match=r"not a valid \.npz|Corrupt"):
        read_archive(npy_path)

    # Invalid source type
    with pytest.raises(TypeError, match="read_archive expects"):
        read_archive(12345)  # type: ignore[arg-type]


@pytest.mark.ci
def test_read_archive_rejects_dimension_coords_z_and_units_mismatch() -> None:
    """``read_archive`` rejects contradictory dimension/coords width, dim=2+z_component, and units."""
    base = _minimal_v1_2d_dict()
    n_s = len(base["sensor_x"])

    # dimension=3 with 2D (N, 2) sensor_coords
    with pytest.raises(ValueError, match="sensor_coords"):
        read_archive(
            {
                **base,
                "dimension": 3,
                "sensor_data_z": np.zeros_like(base["sensor_data_y"]),
                "sensor_coords": np.zeros((n_s, 2), dtype=np.float64),
            }
        )

    # dimension=2 with 3D sensor_data_z populated
    with pytest.raises(ValueError, match="dimension=2"):
        read_archive(
            {
                **base,
                "dimension": 2,
                "sensor_data_z": np.zeros_like(base["sensor_data_y"]),
            }
        )

    # Contradictory sensor_units vs observable
    with pytest.raises(ValueError, match="sensor_units"):
        read_archive(
            {
                "times": base["times"],
                "sensor_x": base["sensor_x"],
                "sensor_observable": "pressure",
                "sensor_data_pressure": base["sensor_data_y"],
                "sensor_units": "m",
            }
        )


@pytest.mark.ci
def test_archive_number_rejects_booleans() -> None:
    """``ArchiveRecord.number`` rejects Python/NumPy booleans rather than coercing to 0/1."""
    base = _minimal_v1_2d_dict()
    rec = read_archive(
        {
            **base,
            "flag_py": True,
            "flag_np": np.bool_(True),
            "flag_false": False,
        }
    )
    assert rec.number("flag_py") is None
    assert rec.number("flag_np") is None
    assert rec.number("flag_false") is None
    assert rec.number("f_center", positive=True) == pytest.approx(float(base["f_center"]))
