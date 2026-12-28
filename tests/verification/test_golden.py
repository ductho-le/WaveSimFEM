"""CPU FP64 golden regression suite.

Re-runs every case frozen in ``tests/golden/manifest.json`` on CPU FP64 and
asserts exact bit-identity (``np.array_equal``) against the stored decimated
sensor histories, energies, and time-grid metadata. Cases whose manifest entry
explicitly documents cross-process floating-point jitter (with a recorded
``tolerance_reason``) are checked within their recorded ``rtol <= 1e-12``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = REPO_ROOT / "tests" / "golden"
MANIFEST_PATH = GOLDEN_DIR / "manifest.json"
MAX_TOTAL_BYTES = 20 * 1024 * 1024

HAS_GMSH = importlib.util.find_spec("gmsh") is not None


def _load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        return {"cases": []}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _decimate_indices(n_samples: int, max_samples: int) -> np.ndarray:
    if n_samples <= max_samples:
        return np.arange(n_samples, dtype=np.int64)
    stride = max(1, math.ceil(n_samples / max_samples))
    idx = np.arange(0, n_samples, stride, dtype=np.int64)
    if idx[-1] != n_samples - 1:
        idx = np.append(idx, n_samples - 1)
    return idx


def _build_raw_cfg(entry: dict[str, Any]) -> dict[str, Any]:
    from wavesimfem.config import flatten_config, load_config

    if entry.get("config_file") is not None:
        raw = flatten_config(load_config(str(REPO_ROOT / entry["config_file"])))
        for k, v in (entry.get("overrides") or {}).items():
            if (
                k == "parametric"
                and isinstance(v, dict)
                and isinstance(raw.get("parametric"), dict)
            ):
                merged = dict(raw["parametric"])
                merged.update(v)
                raw["parametric"] = merged
            else:
                raw[k] = v
    else:
        raw = flatten_config(entry["config"])

    raw["device"] = "cpu"
    raw["precision"] = "double"
    raw["run_postprocess"] = False
    raw["write_vtk"] = False
    raw["quick_plot"] = False
    raw["save_mesh"] = False
    raw.pop("write_vtx", None)
    raw.pop("output_dir", None)

    frozen_mesh = entry.get("frozen_mesh")
    if frozen_mesh is not None:
        raw["mesh_source"] = "msh"
        raw["mesh_file"] = str((REPO_ROOT / frozen_mesh).resolve())
        raw.pop("parametric", None)
        raw.pop("cracks", None)

    return raw


def _run_golden_case(entry: dict[str, Any]) -> dict[str, np.ndarray]:
    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.device import CPU_DEVICE
    from wavesimfem.reporting import logger as ws_logger
    from wavesimfem.reporting import set_verbosity
    from wavesimfem.solvers import build_problem, solve_explicit, solve_implicit

    prev_level = ws_logger.level
    set_verbosity("ERROR")
    try:
        raw = _build_raw_cfg(entry)
        resolved = parse_and_resolve_config(custom_cfg=raw)
        model = build_problem(resolved)
        if resolved["solver_type"] == "implicit":
            res = solve_implicit(model, device=CPU_DEVICE, quiet=True)
        else:
            res = solve_explicit(model, device=CPU_DEVICE, quiet=True)
    finally:
        set_verbosity(prev_level)

    times_full = np.asarray(res.times, dtype=np.float64)
    idx = _decimate_indices(len(times_full), int(entry["decimate_max_samples"]))

    arrays: dict[str, np.ndarray] = {
        "times": times_full[idx],
        "dt": np.array(float(res.dt), dtype=np.float64),
        "n_steps": np.array(int(res.n_steps), dtype=np.int64),
        "n_samples_raw": np.array(len(times_full), dtype=np.int64),
        "decimate_indices": idx,
    }
    if hasattr(res, "histories"):
        for key in sorted(res.histories):
            arrays[key] = np.asarray(res.histories[key], dtype=np.float64)[idx]
    else:
        for key, val in (
            ("sensor_data_x", res.sensor_data_x),
            ("sensor_data_y", res.sensor_data_y),
            ("sensor_data_z", getattr(res, "sensor_data_z", None)),
        ):
            if val is not None:
                arrays[key] = np.asarray(val, dtype=np.float64)[idx]

    if hasattr(res, "fluid_energy"):
        fe = np.asarray(res.fluid_energy, dtype=np.float64)
        if fe.size > 0:
            arrays["fluid_energy"] = fe[idx] if fe.shape[0] == len(times_full) else fe

    return arrays


def _build_params() -> list[Any]:
    manifest = _load_manifest()
    params = []
    for entry in manifest.get("cases", []):
        marks: list[Any] = []
        for m in entry.get("markers", []):
            if m == "ci":
                marks.append(pytest.mark.ci)
            elif m == "slow":
                marks.append(pytest.mark.slow)
            else:
                raise ValueError(f"Unsupported marker {m!r} in manifest for {entry['id']}")
        if entry.get("requires_gmsh") and not HAS_GMSH:
            marks.append(pytest.mark.skip(reason="gmsh is not installed"))
        params.append(pytest.param(entry, id=entry["id"], marks=marks))
    return params


@pytest.mark.ci
def test_golden_manifest_integrity() -> None:
    """Verify golden manifest completeness, hashes, CI subset size, and <20 MB budget."""
    assert MANIFEST_PATH.is_file(), f"Missing golden manifest: {MANIFEST_PATH}"
    manifest = _load_manifest()
    cases = manifest["cases"]
    assert len(cases) >= 50
    assert manifest["n_cases"] == len(cases)

    # Every shipped configs/*.yaml must have a golden archive
    shipped = {f"configs/{p.name}" for p in (REPO_ROOT / "configs").glob("*.yaml")}
    covered = {c["config_file"] for c in cases if c.get("config_file")}
    assert shipped <= covered, f"Shipped configs missing from goldens: {sorted(shipped - covered)}"

    # Exactly 5 smallest cases tagged ci
    ci_cases = [c["id"] for c in cases if "ci" in c.get("markers", [])]
    assert len(ci_cases) == 5, f"Expected 5 ci golden cases, found {len(ci_cases)}: {ci_cases}"

    # Total golden directory size under 20 MB
    total_bytes = sum(p.stat().st_size for p in GOLDEN_DIR.rglob("*") if p.is_file())
    assert total_bytes < MAX_TOTAL_BYTES, (
        f"tests/golden/ size {total_bytes / (1024**2):.2f} MB >= 20 MB cap"
    )

    # Verify every NPZ hash, stored config hash, and frozen mesh hash
    for entry in cases:
        npz_path = GOLDEN_DIR / entry["npz_file"]
        if entry.get("local_only") and not npz_path.is_file():
            continue
        assert npz_path.is_file(), f"Missing golden archive {npz_path}"
        assert _sha256_file(npz_path) == entry["npz_sha256"], (
            f"SHA-256 mismatch for {entry['npz_file']}"
        )
        with np.load(npz_path, allow_pickle=False) as z:
            stored_yaml = str(z["resolved_config_yaml"].item())
        assert hashlib.sha256(stored_yaml.encode("utf-8")).hexdigest() == entry["config_sha256"]

        if entry.get("frozen_mesh") is not None:
            mesh_path = REPO_ROOT / entry["frozen_mesh"]
            assert mesh_path.is_file(), f"Missing frozen mesh {mesh_path}"
            assert _sha256_file(mesh_path) == entry["frozen_mesh_sha256"]


def _installed_gmsh_version() -> str | None:
    if not HAS_GMSH:
        return None
    try:
        import gmsh

        ver = getattr(gmsh, "__version__", getattr(gmsh, "GMSH_API_VERSION", None))
        return str(ver) if ver is not None else None
    except Exception:
        return None


_BLAS_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _current_blas_threads() -> int | None:
    """Return the active pinned BLAS/OpenMP thread count when uniformly set, else ``None``."""
    vals: set[int] = set()
    for var in _BLAS_THREAD_ENV_VARS:
        raw = os.environ.get(var)
        if raw is None or not raw.strip():
            return None
        try:
            n = int(raw.strip())
        except ValueError:
            return None
        if n <= 0:
            return None
        vals.add(n)
    return next(iter(vals)) if len(vals) == 1 else None


def _is_reference_platform(manifest: dict[str, Any]) -> bool:
    """True only when OS/Python/NumPy/SciPy and BLAS thread policy match the golden manifest."""
    manifest_threads = manifest.get("blas_threads")
    if manifest_threads is None:
        # Legacy manifests frozen without a recorded BLAS thread policy cannot guarantee
        # exact bit-identity under single-thread BLAS execution; enforce Gate G1 rtol=1e-12
        # plus exact integer metadata instead.
        return False
    return (
        platform.platform() == manifest.get("platform")
        and platform.python_version() == manifest.get("python")
        and np.__version__ == manifest.get("numpy")
        and scipy.__version__ == manifest.get("scipy")
        and _current_blas_threads() == int(manifest_threads)
    )


@pytest.mark.parametrize("entry", _build_params())
def test_golden_regression(entry: dict[str, Any]) -> None:
    """Re-run one CPU FP64 golden case and verify exact (or cross-platform <=1e-12) agreement."""
    manifest = _load_manifest()
    npz_path = GOLDEN_DIR / entry["npz_file"]
    if entry.get("local_only") and not npz_path.is_file():
        got = _run_golden_case(entry)
        hist_keys = [k for k in got if k.startswith("sensor_data_")]
        assert hist_keys, f"{entry['id']}: no sensor_data_* arrays produced"
        assert all(np.isfinite(got[k]).all() for k in hist_keys)
        assert max(float(np.max(np.abs(got[k]))) for k in hist_keys if got[k].size) > 0.0
        pytest.skip(
            f"{entry['id']}: local-only golden archive {entry['npz_file']} not present "
            "(smoke solve passed; offline golden comparison skipped)"
        )
    with np.load(npz_path, allow_pickle=False) as z:
        expected = {k: z[k] for k in z.files if k != "resolved_config_yaml"}

    got = _run_golden_case(entry)

    assert sorted(got.keys()) == sorted(expected.keys()), (
        f"{entry['id']}: array keys changed: got={sorted(got.keys())} vs exp={sorted(expected.keys())}"
    )

    # Confirm non-trivial finite sensor output
    hist_keys = [k for k in got if k.startswith("sensor_data_")]
    assert hist_keys, f"{entry['id']}: no sensor_data_* arrays produced"
    peak = 0.0
    for k in hist_keys:
        assert np.isfinite(got[k]).all(), f"{entry['id']}: non-finite values in {k}"
        if got[k].size:
            peak = max(peak, float(np.max(np.abs(got[k]))))
    assert peak > 0.0, f"{entry['id']}: all sensor waveforms are identically zero"

    # Live-meshed unstructured Gmsh cases (frozen_mesh=None) cannot match node-for-node
    # across different Gmsh versions or OS/compiler builds because Delaunay/OCC meshes differ;
    # the live mesh + solve above still verifies finite non-zero waveforms and key schema,
    # then skips explicitly so CI/audit output never records an unverified golden as PASS.
    manifest_gmsh = manifest.get("gmsh")
    manifest_os = str(manifest.get("platform") or "").split("-", 1)[0]
    if entry.get("requires_gmsh") and entry.get("frozen_mesh") is None:
        if manifest_gmsh is not None and _installed_gmsh_version() != manifest_gmsh:
            assert float(got["dt"]) > 0.0 and int(got["n_steps"]) > 0
            pytest.skip(
                f"{entry['id']}: live-meshed Gmsh version {_installed_gmsh_version()!r} != "
                f"manifest {manifest_gmsh!r} (smoke solve passed; exact golden comparison skipped)"
            )
        if manifest_os and manifest_os != platform.system():
            assert float(got["dt"]) > 0.0 and int(got["n_steps"]) > 0
            pytest.skip(
                f"{entry['id']}: live-meshed Gmsh OS {platform.system()!r} != "
                f"manifest {manifest_os!r} (smoke solve passed; exact golden comparison skipped)"
            )

    det = entry["determinism"]
    assert det in ("bit_identical", "rtol"), f"{entry['id']}: invalid determinism mode {det!r}"
    if det == "bit_identical" and _is_reference_platform(manifest):
        for k in sorted(expected):
            assert np.array_equal(got[k], expected[k]), (
                f"{entry['id']}: '{k}' is not bit-identical to golden archive "
                f"(max abs diff={float(np.max(np.abs(got[k] - expected[k]))):.3e})"
            )
    else:
        if det == "rtol":
            rtol = float(entry["rtol"])
            assert 0.0 < rtol <= 1e-12, f"{entry['id']}: invalid rtol={rtol}"
            assert entry.get("tolerance_reason"), f"{entry['id']}: missing tolerance_reason"
        else:
            # Cross-OS / cross-BLAS / cross-libm FP64 builds can differ by a few ULPs
            # (1e-16..1e-14); enforce exact integer metadata and Gate G1 <= 1e-12 rel L-inf.
            rtol = 1e-12
        for k in ("n_steps", "n_samples_raw", "decimate_indices"):
            assert np.array_equal(got[k], expected[k]), (
                f"{entry['id']}: integer field '{k}' differs"
            )
        for k in sorted(expected):
            if k in ("n_steps", "n_samples_raw", "decimate_indices"):
                continue
            va, vb = got[k], expected[k]
            assert va.shape == vb.shape, f"{entry['id']}: shape mismatch in '{k}'"
            floor = peak if k.startswith("sensor_data_") else 0.0
            denom = max(float(np.max(np.abs(vb))), floor, 1e-30)
            rel_err = float(np.max(np.abs(va - vb))) / denom
            assert rel_err <= rtol, (
                f"{entry['id']}: '{k}' rel L-inf error {rel_err:.3e} > rtol={rtol:.3e}"
            )


@pytest.mark.ci
def test_gmsh_version_mismatch_skips_explicitly_not_silent_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpinned live-Gmsh golden replay must call pytest.skip on Gmsh version mismatch."""
    fake_npz = tmp_path / "live_gmsh.npz"
    arrays = {
        "times": np.array([0.0, 1e-7], dtype=np.float64),
        "dt": np.array(1e-7, dtype=np.float64),
        "n_steps": np.array(1, dtype=np.int64),
        "n_samples_raw": np.array(2, dtype=np.int64),
        "decimate_indices": np.array([0, 1], dtype=np.int64),
        "sensor_data_pressure": np.array([[0.0], [1.0]], dtype=np.float64),
        "resolved_config_yaml": np.array("solver: {}\n"),
    }
    np.savez(fake_npz, **arrays)

    entry = {
        "id": "synthetic_live_gmsh",
        "npz_file": "live_gmsh.npz",
        "requires_gmsh": True,
        "frozen_mesh": None,
        "determinism": "bit_identical",
        "rtol": 0.0,
    }
    manifest = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "gmsh": "4.15.2",
        "blas_threads": 1,
    }
    got = {k: v for k, v in arrays.items() if k != "resolved_config_yaml"}
    got["sensor_data_pressure"] = np.array([[0.0], [2.5]], dtype=np.float64)

    mod = sys.modules[__name__]
    monkeypatch.setattr(mod, "GOLDEN_DIR", tmp_path)
    monkeypatch.setattr(mod, "_load_manifest", lambda: manifest)
    monkeypatch.setattr(mod, "_run_golden_case", lambda _e: got)
    monkeypatch.setattr(mod, "_installed_gmsh_version", lambda: "4.99.0")

    with pytest.raises(pytest.skip.Exception, match="live-meshed Gmsh version"):
        test_golden_regression(entry)

    # Same Gmsh version on a different OS must also skip explicitly for live-meshed cases
    monkeypatch.setattr(mod, "_installed_gmsh_version", lambda: "4.15.2")
    other_os = "Windows-10" if platform.system() != "Windows" else "Linux-6.0"
    monkeypatch.setattr(mod, "_load_manifest", lambda: {**manifest, "platform": other_os})
    with pytest.raises(pytest.skip.Exception, match="live-meshed Gmsh OS"):
        test_golden_regression(entry)


@pytest.mark.ci
def test_manifest_records_blas_thread_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """make_goldens pins single-thread BLAS, and _is_reference_platform enforces thread policy."""
    import runpy

    mg = runpy.run_path(str(REPO_ROOT / "tools" / "make_goldens.py"))
    assert mg["GOLDEN_BLAS_THREADS"] == 1
    assert set(mg["GOLDEN_THREAD_ENV"]) == set(_BLAS_THREAD_ENV_VARS)
    assert all(v == "1" for v in mg["GOLDEN_THREAD_ENV"].values())

    base_manifest = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    # Legacy manifest without blas_threads must not claim exact reference bit-identity
    for var in _BLAS_THREAD_ENV_VARS:
        monkeypatch.setenv(var, "1")
    assert _is_reference_platform(base_manifest) is False

    # Manifest with matching blas_threads=1 matches when all BLAS thread vars are pinned to 1
    pinned_manifest = {**base_manifest, "blas_threads": 1}
    assert _is_reference_platform(pinned_manifest) is True

    # Mismatched or unpinned thread env disables strict bit-identity and falls back to Gate G1 rtol
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    assert _is_reference_platform(pinned_manifest) is False
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert _is_reference_platform(pinned_manifest) is False

    # _build_raw_cfg must disable save_mesh just like tools/make_goldens.py
    manifest = _load_manifest()
    sample_entry = manifest["cases"][0]
    assert _build_raw_cfg(sample_entry)["save_mesh"] is False
