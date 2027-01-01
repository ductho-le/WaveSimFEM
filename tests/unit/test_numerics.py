"""Independent numerical checks for WaveSimFEM core utilities and operators."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import eigvalsh, expm

from wavesimfem import (
    dispersion_spectrum,
    dump_config,
    load_config,
    parse_and_resolve_config,
    rk4_step,
    validate_tensor,
)


def test_damped_rk4_convergence():
    exact = expm(np.array([[0.0, 1.0], [-4.0, -1.0]])) @ [1.0, 0.0]
    errors = []
    for n in (20, 40, 80):
        u, v = np.array([1.0]), np.array([0.0])
        for i in range(n):
            u, v = rk4_step(u, v, i / n, 1 / n, lambda u, v, t: -4 * u - v)
        errors.append(np.linalg.norm(np.array([u[0], v[0]]) - exact))
    assert np.all(np.log2(np.array(errors[:-1]) / errors[1:]) > 3.8)


def test_forward_spectrum_physical_coordinates():
    t = np.arange(256) * 1e-7
    x = np.arange(64) * 0.0005
    frequency, wave = 625000.0, 2 * np.pi * 8 / (64 * 0.0005)
    signal = np.cos(2 * np.pi * frequency * t[:, None] - wave * x[None, :])
    f, k, power = dispersion_spectrum(signal, t, x)
    fi, ki = np.unravel_index(power.argmax(), power.shape)
    assert abs(f[fi] - frequency) < f[1] - f[0]  # Hz
    assert abs(k[ki] - wave) < k[1] - k[0]  # rad/m
    assert k[-1] == pytest.approx(np.pi / 0.0005)


def test_csr_row_abs_sums_handles_empty_rows():
    from wavesimfem.numerics import csr_row_abs_sums

    indptr = np.array([0, 2, 2, 3, 3])
    values = np.array([-1.0, 2.0, -4.0])
    np.testing.assert_array_equal(csr_row_abs_sums(indptr, values), [3.0, 0.0, 4.0, 0.0])


@pytest.mark.parametrize("duration,dt", [(0.0, 1e-9), (1e-6, 0.0), (np.inf, 1e-9), (1e-6, np.nan)])
def test_time_grid_rejects_invalid(duration, dt):
    from wavesimfem.numerics import time_grid

    with pytest.raises(ValueError, match="finite and positive"):
        time_grid(duration, dt)


def test_time_grid_exact_divisible_and_bool_guard():
    from wavesimfem.numerics import time_grid

    dt, steps = time_grid(3e-5, 1e-6)
    assert steps == 30 and dt == pytest.approx(1e-6)
    assert dt <= 1e-6
    with pytest.raises(ValueError, match="finite and positive"):
        time_grid(True, 1e-6)


def test_time_grid_fits_duration_exactly():
    from wavesimfem.numerics import time_grid

    dt, steps = time_grid(1e-5, 3e-8)
    assert steps * dt == pytest.approx(1e-5, rel=1e-15)
    assert dt <= 3e-8


def test_material_energy():
    with pytest.raises(ValueError, match="positive"):
        validate_tensor([1, 2, 0, 1, 0, 1], "C")
    np.testing.assert_array_equal(validate_tensor([0] * 6, "Cv", positive=False), np.zeros((3, 3)))


def test_boolean_provenance(tmp_path):
    path = str(tmp_path / "config.yaml")
    dump_config({"enabled": True, "disabled": False}, path)
    result = load_config(path)
    assert result["enabled"] is True and result["disabled"] is False


def test_plot_limits_do_not_stretch_fft(tmp_path, monkeypatch):
    import wavesimfem as ws

    t, x = np.arange(256) * 1e-7, np.arange(16) * 0.001
    signal = np.sin(2 * np.pi * 5e5 * t[:, None] - 1000 * x[None, :])
    path = tmp_path / "signal.npz"
    np.savez(
        path,
        times=t,
        sensor_x=x,
        sensor_data_y=signal,
        sensor_data_x=signal,
        f_center=5e5,
        c_L=6000.0,
        c_T=3000.0,
    )
    extents = []

    def inspect_save(fig, *args, **kwargs):
        for ax in fig.axes:
            extents.extend(image.get_extent() for image in ax.images)

    monkeypatch.setattr("matplotlib.figure.Figure.savefig", inspect_save)
    ws.plot_full_analysis(str(path), str(tmp_path), k_max="10 rad/mm")
    assert extents[1][1] < 3.3  # Nyquist ~pi rad/mm, NOT the requested 10


def test_shipped_examples_cover_every_structure_mode():
    """configs/ holds valid examples covering every supported structure mode."""
    from collections import Counter
    from pathlib import Path

    from wavesimfem.materials import STRUCTURE_MODES, structure_from_config

    paths = sorted(
        p
        for p in (Path(__file__).resolve().parents[2] / "configs").glob("*")
        if p.suffix in (".yaml", ".yml", ".json", ".toml")
    )
    modes = Counter()
    for path in paths:
        cfg = parse_and_resolve_config(str(path))
        summary = structure_from_config(cfg)
        assert summary["H_domain"] > 0
        modes[cfg["structure_mode"]] += 1
    assert set(STRUCTURE_MODES).issubset(modes), (
        f"Missing modes: {set(STRUCTURE_MODES) - set(modes)}"
    )


def test_assembled_operator_bound():
    from wavesimfem.matrix_free import build_matrix_free_model
    from wavesimfem.sparse_ops import assemble_sparse_operators, operator_bound

    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6},
            "geometry": {"sensing_length": 1.0, "absorb_length": 0.0},
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "water",
                    "thickness": 1.0,
                    "material_model": "fluid",
                    "rho": 1.0,
                    "c": 1.0,
                },
            },
            "excitation": {
                "f_center": 1.0,
                "source_kind": "acoustic_volume",
                "source_region": "water",
                "source_amplitude": 1.0,
            },
            "mesh": {"nx": 3, "ny_per_region": [3], "degree": 1, "max_frequency": 2.0},
            "sensors": {
                "observable": "pressure",
                "n_sensors": 2,
                "sensor_offset": 0.1,
                "sensor_pitch": 0.2,
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    ops = assemble_sparse_operators(build_matrix_free_model(cfg))
    exact = float(eigvalsh(ops.K_p.toarray(), np.diag(ops.M_p_lump))[-1])
    assert operator_bound(ops.K_p, ops.M_p_lump) >= exact * (1 - 1e-12)


def test_package_namespace_exports():
    from importlib.metadata import version

    import wavesimfem as ws

    assert ws.__version__ == version("wavesimfem")
    assert set(ws.__all__) <= set(dir(ws))
    assert set(ws.__all__) == {"__version__", *ws._EXPORTS}
    with pytest.raises(AttributeError):
        ws.does_not_exist
    for name in (
        "run_simulation",
        "build_problem",
        "solve_explicit",
        "solve_explicit_csr",
        "solve_implicit",
        "assemble_sparse_operators",
        "build_matrix_free_model",
        "solve_matrix_free",
        "run_batched_sweep",
        "StructuredVTKWriter",
        "plot_full_analysis",
        "load_config",
        "dump_config",
        "parse_and_resolve_config",
        "preflight_estimate",
        "rk4_step",
        "operator_bound",
        "time_grid",
        "validate_tensor",
        "dispersion_spectrum",
    ):
        assert hasattr(ws, name) and callable(getattr(ws, name))


@pytest.mark.parametrize(
    "indptr,values,expected",
    [
        ([0], [], []),
        ([0, 0, 0], [], [0.0, 0.0]),
        ([0, 0, 2, 2, 3, 3], [-1.0, 2.5, -4.0], [0.0, 3.5, 0.0, 4.0, 0.0]),
    ],
)
def test_csr_row_abs_sums_edge_cases(indptr, values, expected):
    from wavesimfem.numerics import csr_row_abs_sums

    np.testing.assert_allclose(
        csr_row_abs_sums(np.asarray(indptr), np.asarray(values, dtype=float)),
        np.asarray(expected, dtype=float),
    )


def test_history_store_close_cleans_scratch_even_if_mmap_close_fails(tmp_path):
    import types
    from pathlib import Path

    from wavesimfem.storage import HistoryStore

    store = HistoryStore("disk", tmp_path)
    arr = store.zeros((4, 3))
    assert arr.shape == (4, 3)
    scratch_path = Path(store._scratch.name)
    assert scratch_path.exists()

    class BrokenMmap:
        def close(self) -> None:
            raise OSError("close failed")

    store._maps.append(types.SimpleNamespace(_mmap=BrokenMmap()))
    with pytest.raises(OSError, match="close failed"):
        store.close()
    assert not scratch_path.exists()
    assert store._scratch is None


def test_dispersion_spectrum_rejects_non_1d_axes():
    from wavesimfem.numerics import dispersion_spectrum

    vals = np.ones((4, 4))
    with pytest.raises(ValueError, match=r"1D|2D array"):
        dispersion_spectrum(vals, np.zeros((4, 1)), np.arange(4.0))
    with pytest.raises(ValueError, match=r"1D|2D array"):
        dispersion_spectrum(vals, np.arange(4.0), np.zeros((4, 1)))


def test_validate_tensor_rejects_tiny_negative_eigenvalues():
    from wavesimfem.numerics import validate_tensor

    # Purely negative small viscosity tensor must never pass PSD validation.
    with pytest.raises(ValueError, match="positive semidefinite"):
        validate_tensor([-1e-13, 0.0, 0.0, 0.0, 0.0, 0.0], "Cv", positive=False)
    # Zero tensor is still valid PSD.
    mat = validate_tensor([0.0] * 6, "Cv", positive=False)
    assert mat.shape == (3, 3)


@pytest.mark.parametrize(("nt", "nx"), [(32, 16), (33, 15)])
def test_dispersion_spectrum_rfft_matches_full_fft2_oracle(nt, nx):
    from wavesimfem.numerics import dispersion_spectrum

    rng = np.random.default_rng(1234 + nt * 100 + nx)
    times = np.arange(nt) * 1e-7
    positions = np.arange(nx) * 1e-3
    data = rng.standard_normal((nt, nx))

    freqs, k_vals, power = dispersion_spectrum(data, times, positions)
    # Complex input exercises the general fft2/fftshift fallback on identical values.
    ref_freqs, ref_k, ref_power = dispersion_spectrum(data.astype(np.complex128), times, positions)

    np.testing.assert_allclose(freqs, ref_freqs, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(k_vals, ref_k, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(power, ref_power, rtol=1e-13, atol=1e-13)


def test_operator_bound_unified_validation_and_dense():
    import scipy.sparse as sp

    import wavesimfem as ws
    from wavesimfem.numerics import operator_bound as num_bound
    from wavesimfem.sparse_ops import operator_bound as sp_bound

    assert ws.operator_bound is num_bound
    assert sp_bound is num_bound

    dense = np.array([[2.0, -1.0], [-1.0, 4.0]], dtype=np.float64)
    mass = np.array([0.5, 2.0], dtype=np.float64)
    assert num_bound(dense, mass) == pytest.approx(6.0)
    assert num_bound(sp.csr_matrix(dense), mass) == pytest.approx(6.0)
    assert num_bound(np.empty((0, 0)), np.empty(0)) == 0.0

    with pytest.raises(ValueError, match="positive"):
        num_bound(dense, np.array([0.5, 0.0]))
    with pytest.raises(ValueError, match="positive"):
        num_bound(dense, np.array([0.5, np.nan]))
    with pytest.raises(ValueError, match="positive"):
        num_bound(dense, np.array([1.0]))
    with pytest.raises(ValueError, match="two-dimensional"):
        num_bound(np.array([1.0, 2.0]), np.array([1.0, 1.0]))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "gershgorin"),
        ("Gershgorin", "gershgorin"),
        ("certified", "certified"),
        (" CERTIFIED ", "certified"),
        ("lanczos", "certified"),  # legacy alias from releases <= 1.1.3
    ],
)
def test_normalize_step_bound(value, expected):
    from wavesimfem.numerics import normalize_step_bound

    assert normalize_step_bound(value) == expected


def test_normalize_step_bound_rejects_unknown():
    from wavesimfem.numerics import normalize_step_bound

    with pytest.raises(ValueError, match="step_bound must be one of"):
        normalize_step_bound("arnoldi")


@pytest.mark.parametrize("alias", ["certified", "lanczos"])
def test_config_step_bound_alias_resolves_to_certified(alias):
    from pathlib import Path

    from wavesimfem.config import flatten_config

    path = Path(__file__).resolve().parents[2] / "configs" / "01_plate_aluminum_lamb.yaml"
    raw = flatten_config(load_config(str(path)))
    raw["step_bound"] = alias
    cfg = parse_and_resolve_config(custom_cfg=raw)
    assert cfg["step_bound"] == "certified"


def test_validate_tensor_rejects_relative_singular_and_bools():
    """validate_tensor enforces relative PD floor 1e-12*eig_max and rejects bools (MAT-F003)."""
    # Rank-deficient 1e11 Pa tensor with tiny numerical-noise min eigenvalue (~3.8e-6)
    with pytest.raises(ValueError, match="positive definite"):
        validate_tensor([1.0e11, 1.0e11, 0.0, 1.0e11, 0.0, 1.0e-5], "C", positive=True)
    # Direct bools & mixed bool/float lists rejected
    with pytest.raises(ValueError, match="non-boolean"):
        validate_tensor([True, 0.0, 0.0, 1.0, 0.0, 1.0], "C", positive=True)
    with pytest.raises(ValueError, match="non-boolean"):
        validate_tensor(np.array([True, False, False, True, False, True]), "C", positive=True)
    # Passing control: well-conditioned isotropic tensor passes
    mat = validate_tensor([1.0e11, 4.0e10, 0.0, 1.0e11, 0.0, 3.0e10], "C", positive=True)
    assert mat.shape == (3, 3)


def test_central_diff_damped_banner_notes_first_order_lagged_damping(capsys):
    """central_diff banner notes 1st-order lagged-damping accuracy when damping > 0 (TIME-F003)."""
    from wavesimfem.matrix_free import build_matrix_free_model, solve_matrix_free

    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {
                "type": "explicit",
                "integrator": "central_diff",
                "CFL": 0.5,
                "duration": 1.0e-7,
                "device": "cpu",
            },
            "geometry": {"sensing_length": 0.008, "absorb_length": 0.002},
            "absorbing_boundaries": {"alpha": 2.0e5, "beta": 0.0},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "al",
                    "thickness": 0.001,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "excitation": {"source_kind": "traction", "f_center": 4.0e5, "source_x": 0.005},
            "mesh": {"nx": 4, "ny_per_region": [1], "degree": 1},
            "sensors": {"n_sensors": 2, "sensor_offset": 0.001, "sensor_pitch": 0.001},
            "postprocess": {"run_postprocess": False},
        }
    )
    capsys.readouterr()
    solve_matrix_free(build_matrix_free_model(cfg), device="cpu", quiet=False)
    out = capsys.readouterr().out
    assert "1st-order in damped regions" in out


def test_csr_row_abs_sums_overallocated_and_float32():
    from wavesimfem.numerics import csr_row_abs_sums

    indptr = np.array([0, 2, 2, 3], dtype=np.int32)
    values_over = np.array([-1.0, 2.0, -4.0, 999.0, 888.0], dtype=np.float64)
    np.testing.assert_allclose(csr_row_abs_sums(indptr, values_over), [3.0, 0.0, 4.0])

    values_f32 = np.array([1.0, 1e-8] * 1000, dtype=np.float32)
    indptr_f32 = np.array([0, len(values_f32)], dtype=np.int32)
    expected = float(np.sum(np.abs(values_f32.astype(np.float64))))
    assert float(csr_row_abs_sums(indptr_f32, values_f32)[0]) == pytest.approx(expected, rel=1e-15)


def test_coupled_spectral_radius_rejects_nan():
    from wavesimfem.numerics import coupled_spectral_radius, strang_split_dt_limit

    for args in ((np.nan, 0.0, 0.0), (1.0, np.nan, 0.0), (1.0, 0.0, np.nan)):
        with pytest.raises(ValueError, match="NaN"):
            coupled_spectral_radius(*args)
    with pytest.raises(ValueError, match="NaN"):
        strang_split_dt_limit(np.nan, 0.0)


def test_check_grid_index_bounds_accepts_numpy_integers_without_int32_wrap():
    """check_grid_index_bounds accepts np.integer scalars and avoids int32 product wraparound."""
    from wavesimfem.errors import ConfigError
    from wavesimfem.numerics import check_grid_index_bounds

    check_grid_index_bounds(
        nx=np.int64(10),
        ny=np.int32(20),
        nz=np.int16(2),
        degree=np.int8(2),
        dim=np.int64(3),
        n_dofs=np.int64(1000),
        buffer_bytes=np.int64(8000),
        grid_dims=(np.int32(4), np.int64(8)),
    )
    # np.int32(50000) * np.int32(50000) would wrap negative in int32 if not promoted to Python int
    with pytest.raises(ConfigError, match="exceeds"):
        check_grid_index_bounds(nx=np.int32(50_000), ny=np.int32(50_000))
    with pytest.raises(ConfigError, match="non-negative integer"):
        check_grid_index_bounds(nx=np.bool_(True))  # type: ignore[arg-type]
