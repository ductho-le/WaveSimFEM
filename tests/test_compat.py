"""Backward-compatibility tests for v1.4.0 and v1.5.0 configs, archives, and APIs (WS8.5)."""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import wavesimfem as wf

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
V140_CONFIGS = sorted((FIXTURES_DIR / "v140" / "configs").glob("*.yaml"))
V150_CONFIGS = sorted((FIXTURES_DIR / "v150" / "configs").glob("*.yaml"))
V140_ARCHIVES = sorted((FIXTURES_DIR / "v140" / "archives").glob("*.npz"))
V150_ARCHIVES = sorted((FIXTURES_DIR / "v150" / "archives").glob("*.npz"))
V150_REPLAY_CONFIGS = sorted((FIXTURES_DIR / "v150" / "replay_configs").glob("*.yaml"))


def _base_valid_2d() -> dict[str, Any]:
    return {
        "solver": {"type": "explicit", "CFL": 0.45, "duration": 2e-7, "device": "cpu"},
        "geometry": {"sensing_length": 6e-3, "absorb_length": 1e-3},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "Al",
                "thickness": 2e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            },
        },
        "excitation": {"source_kind": "traction", "f_center": 1e6, "source_x": 3e-3},
        "mesh": {"nx": 6, "ny_per_region": [2], "degree": 2},
        "sensors": {
            "n_sensors": 3,
            "sensor_y": 2e-3,
            "sensor_offset": 0.5e-3,
            "sensor_pitch": 0.5e-3,
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }


def _base_valid_3d() -> dict[str, Any]:
    return {
        "solver": {"type": "explicit", "CFL": 0.45, "duration": 2e-7, "device": "cpu"},
        "geometry": {
            "dimension": 3,
            "sensing_length": 6e-3,
            "absorb_length": 0.0,
            "sensing_width": 6e-3,
            "absorb_width": 0.0,
        },
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "Al",
                "thickness": 2e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            },
        },
        "solid_boundaries": {
            s: "free" for s in ("top", "bottom", "left", "right", "back", "front")
        },
        "excitation": {
            "source_kind": "traction",
            "source_boundary": "top",
            "f_center": 1e6,
            "source_x": 3e-3,
            "source_z": 3e-3,
        },
        "mesh": {"nx": 4, "ny_per_region": [1], "nz": 2, "degree": 2, "quadrature": "gll"},
        "sensors": {
            "observable": "displacement",
            "points": [[2e-3, 1e-3, 3e-3], [4e-3, 1e-3, 3e-3]],
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False},
    }


@pytest.mark.ci
def test_compat_fixtures_present_and_within_size_budget() -> None:
    """Frozen v1.4.0 and v1.5.0 fixture directories are complete and total size < 3 MB."""
    assert len(V140_CONFIGS) == 10
    assert len(V150_CONFIGS) == 15
    assert len(V140_ARCHIVES) >= 3
    assert len(V150_ARCHIVES) >= 6
    assert len(V150_REPLAY_CONFIGS) >= 5
    total_bytes = sum(
        p.stat().st_size
        for sub in ("v140", "v150")
        for p in (FIXTURES_DIR / sub).rglob("*")
        if p.is_file()
    )
    assert total_bytes < 3_000_000, (
        f"Compatibility fixtures exceed 3 MB cap: {total_bytes / 1e6:.2f} MB"
    )


@pytest.mark.ci
@pytest.mark.parametrize("cfg_path", V140_CONFIGS, ids=lambda p: p.name)
def test_v140_configs_resolve_cleanly(cfg_path: Path) -> None:
    """Every shipped v1.4.0 YAML config resolves cleanly on current code."""
    raw = wf.load_config(str(cfg_path))
    resolved = wf.parse_and_resolve_config(custom_cfg=raw)
    assert int(resolved.get("dimension", 2)) == 2
    assert float(resolved["f_center"]) > 0.0
    summary = wf.structure_from_config(resolved)
    assert summary["all_regions"]


@pytest.mark.ci
@pytest.mark.parametrize("cfg_path", V150_CONFIGS, ids=lambda p: p.name)
def test_v150_configs_resolve_cleanly(cfg_path: Path) -> None:
    """Every shipped v1.5.0 YAML config (2D & 3D) resolves cleanly on current code."""
    raw = wf.load_config(str(cfg_path))
    resolved = wf.parse_and_resolve_config(custom_cfg=raw)
    expected_dim = 3 if cfg_path.name.startswith(("11_", "12_", "13_", "14_", "15_")) else 2
    assert int(resolved.get("dimension", 2)) == expected_dim
    assert float(resolved["f_center"]) > 0.0
    summary = wf.structure_from_config(resolved)
    assert summary["all_regions"]


@pytest.mark.ci
@pytest.mark.parametrize(
    "npz_path",
    [*V140_ARCHIVES, *V150_ARCHIVES],
    ids=lambda p: f"{p.parent.parent.name}_{p.stem}",
)
def test_frozen_v140_and_v150_archives_load_across_all_readers(
    npz_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every frozen v1.4.0 & v1.5.0 archive loads cleanly across all analysis & report readers."""
    monkeypatch.setenv("MPLBACKEND", "Agg")
    import matplotlib

    matplotlib.use("Agg", force=True)

    with np.load(npz_path, allow_pickle=False) as arc:
        data = {k: arc[k] for k in arc.files}

    # 1. structure_profile & reference_dispersion
    profile = wf.structure_profile(data)
    assert isinstance(profile, dict) and profile.get("family") and profile.get("title")
    freqs = np.linspace(0.2e6, 2.0e6, 12)
    ref_modes = wf.reference_dispersion(profile, freqs)
    assert isinstance(ref_modes, list)
    for mode in ref_modes:
        assert "label" in mode

    # 2. measure_packets (direct call on archive histories, using archive observable resolver)
    from wavesimfem.structure_analysis import resolve_archive_observable_components

    times = np.asarray(data["times"], dtype=np.float64)
    positions = np.asarray(data["sensor_x"], dtype=np.float64)
    obs, (key_x, key_y, key_z), _ = resolve_archive_observable_components(data)
    uy_arr = np.asarray(data[key_y], dtype=np.float64)
    ux_arr = (
        np.asarray(data[key_x], dtype=np.float64)
        if (key_x and key_x in data)
        else np.zeros_like(uy_arr)
    )
    uz_arr = np.asarray(data[key_z], dtype=np.float64) if (key_z and key_z in data) else None
    assert obs in ("displacement", "velocity", "pressure", "particle_velocity")
    assert np.isfinite(times).all() and np.isfinite(uy_arr).all()
    assert float(np.max(np.abs(uy_arr))) > 0.0

    pkt_summary, pkt_rec = wf.measure_packets(
        times, positions, ux_arr, uy_arr, uz=uz_arr, as_record=True
    )
    assert isinstance(pkt_summary, dict)
    assert pkt_rec.times.shape == times.shape
    assert pkt_rec.uy.shape == uy_arr.shape
    if uz_arr is not None:
        assert pkt_rec.uz is not None and pkt_rec.uz.shape == uz_arr.shape

    # 3. write_structure_report
    rep_dir = tmp_path / "report"
    rep = wf.write_structure_report(str(npz_path), rep_dir, formats=("png",), usetex=False)
    assert isinstance(rep, dict) and rep
    assert list(rep_dir.rglob("*.png")), (
        f"No PNG generated by write_structure_report for {npz_path}"
    )

    # 4. write_characterisation
    char_dir = tmp_path / "char"
    ch = wf.write_characterisation(str(npz_path), char_dir, formats=("png",), usetex=False)
    assert isinstance(ch, dict) and ch
    assert list(char_dir.rglob("*.png")), (
        f"No PNG generated by write_characterisation for {npz_path}"
    )

    # 5. plot_full_analysis (all structured 2D/3D archives; unstructured archives omit c_L by design)
    geom_mode = str(data["geometry_mode"].item()) if "geometry_mode" in data else "structured"
    pa_dir = tmp_path / "full_analysis"
    if geom_mode == "unstructured":
        with pytest.raises(ValueError, match="c_L"):
            wf.plot_full_analysis(
                str(npz_path), output_dir=str(pa_dir), formats=("png",), usetex=False, dpi=72
            )
    else:
        out_img = wf.plot_full_analysis(
            str(npz_path), output_dir=str(pa_dir), formats=("png",), usetex=False, dpi=72
        )
        assert out_img and list(pa_dir.rglob("*.png"))


@pytest.mark.ci
@pytest.mark.parametrize("replay_cfg_path", V150_REPLAY_CONFIGS, ids=lambda p: p.stem)
def test_v150_replay_matches_frozen_archive(replay_cfg_path: Path) -> None:
    """Re-running v1.5.0 configs on current HEAD reproduces frozen v1.5.0 archive histories."""
    raw = wf.load_config(str(replay_cfg_path))
    cfg = wf.parse_and_resolve_config(custom_cfg=raw)
    model = wf.build_problem(cfg)
    res = wf.solve_matrix_free(model, device="cpu", quiet=True)

    frozen_npz = FIXTURES_DIR / "v150" / "archives" / f"{replay_cfg_path.stem}.npz"
    with np.load(frozen_npz, allow_pickle=False) as arc:
        frozen = {k: arc[k] for k in arc.files}

    np.testing.assert_allclose(res.times, frozen["times"], rtol=1e-13, atol=1e-18)

    if hasattr(res, "histories") and res.histories is not None:
        key_map = {
            "p": "sensor_pressure",
            "pressure": "sensor_pressure",
            "ux": "sensor_data_x",
            "uy": "sensor_data_y",
            "uz": "sensor_data_z",
            "vx": "sensor_pvel_x" if "sensor_pvel_x" in frozen else "sensor_velocity_x",
            "vy": "sensor_pvel_y" if "sensor_pvel_y" in frozen else "sensor_velocity_y",
            "vz": "sensor_pvel_z" if "sensor_pvel_z" in frozen else "sensor_velocity_z",
        }
        pairs = [
            (
                k,
                np.asarray(v, dtype=np.float64),
                np.asarray(frozen[k if k in frozen else key_map[k]], dtype=np.float64),
            )
            for k, v in sorted(res.histories.items())
        ]
    else:
        pairs = [
            (
                "sensor_data_x",
                np.asarray(res.sensor_data_x, dtype=np.float64),
                np.asarray(frozen["sensor_data_x"], dtype=np.float64),
            ),
            (
                "sensor_data_y",
                np.asarray(res.sensor_data_y, dtype=np.float64),
                np.asarray(frozen["sensor_data_y"], dtype=np.float64),
            ),
        ]
        if getattr(res, "sensor_data_z", None) is not None:
            pairs.append(
                (
                    "sensor_data_z",
                    np.asarray(res.sensor_data_z, dtype=np.float64),
                    np.asarray(frozen["sensor_data_z"], dtype=np.float64),
                )
            )

    peak = max(float(np.max(np.abs(ref))) for _, _, ref in pairs)
    assert peak > 0.0
    for name, live, ref in pairs:
        rel_err = float(np.max(np.abs(live - ref))) / peak
        assert rel_err <= 1e-12, (
            f"[{replay_cfg_path.stem}:{name}] v1.5.0 replay drift {rel_err:.3e} > 1e-12"
        )


@pytest.mark.ci
def test_v140_and_v150_public_api_call_patterns(tmp_path: Path) -> None:
    """Replay authentic v1.4.0 & v1.5.0 public API & positional dataclass call patterns."""
    from wavesimfem.characterisation import PacketRecord
    from wavesimfem.geometry_spec import (
        BoundarySpec,
        CrackSpec,
        PhysicalRegionSpec,
        SpongeSpec,
    )
    from wavesimfem.materials import MeshLayout
    from wavesimfem.unstructured_ops import UnstructuredLayout

    # 1. Exact v1.4.0 / v1.5.0 positional dataclass constructors
    sp = SpongeSpec("regions", None, (0, 0, 0, 0), (0, 0), 0.0, 0.0, ("sponge",), "iface", 0.01)
    assert sp.region_names == ("sponge",)
    assert sp.distance_from == "iface"
    assert sp.region_thickness == 0.01
    assert sp.cylindrical_axis == (0.0, 0.0, 1.0)
    assert SpongeSpec("none").kind == "none"

    lay = UnstructuredLayout(1e-5, 250e3, 0.03, 1e-3, 2e-3, 30, 6, (6,), 1e-3, (1e-3,))
    assert lay.ny_per_region == (6,)
    assert lay.h_x == 1e-3
    assert lay.h_y_per_region == (1e-3,)
    assert lay.nz is None

    ml = MeshLayout(1e6, 5e-4, [5e-4], 10e-3, 20, [4], 5e-4, 5e-6)
    assert ml.dim == 2 and ml.nz == 1 and ml.h_z is None

    dev_pos = wf.DeviceInfo("numpy", "cpu", "CPU")
    dev_kw = wf.DeviceInfo(device="cpu", backend="numpy", name="CPU")
    assert dev_pos == dev_kw and not dev_pos.is_gpu

    reg = PhysicalRegionSpec("solid", {"rho": 2700.0})
    bc = BoundarySpec("top", "radiation", "fluid")
    crk = CrackSpec("slit", endpoints=((0.0, 0.0), (1e-3, 0.0)))
    assert reg.name == "solid" and bc.kind == "radiation" and crk.name == "slit"

    # v1.4.0 7-argument positional SolveResult / MatrixFreeSolveResult & AcousticSolveResult
    t_arr = np.linspace(0.0, 1e-6, 11)
    z2 = np.zeros((11, 2))
    sr = wf.SolveResult(t_arr, z2, z2, 1e-7, 10, 0.01, 0.02)
    mfsr = wf.MatrixFreeSolveResult(t_arr, z2, z2, 1e-7, 10, 0.01, 0.02)
    asr = wf.AcousticSolveResult(t_arr, {"p": z2}, 1e-7, 10, 0.01, 0.02)
    mfasr = wf.MatrixFreeAcousticResult(t_arr, {"p": z2}, 1e-7, 10, 0.01, 0.02)
    assert sr.sensor_data_z is None and mfsr.sensor_data_z is None
    assert asr.histories["p"].shape == (11, 2) and mfasr.n_steps == 10

    # 2. Units, sources, constitutive_3d, lamb, scattering, device, config helpers
    assert wf.parse_quantity("1.5 MHz", "frequency") == pytest.approx(1.5e6)
    assert wf.parse_quantity("3 rad/mm", "wavenumber") == pytest.approx(3000.0)
    assert np.asarray(wf.ricker(t_arr, 1e6, 0.5e-6)).shape == t_arr.shape
    assert np.asarray(wf.tone_burst(t_arr, 1e6, 3)).shape == t_arr.shape
    assert np.asarray(wf.source_signal(t_arr, "ricker", 1e6)).shape == t_arr.shape

    c_iso = wf.isotropic_voigt_3d(70e9, 0.33)
    c_lame = wf.lame_voigt_3d(51.08e9, 26.32e9)
    r_y = wf.rotation_matrix_y(25.0)
    r_bunge = wf.bunge_zxz_rotation_matrix(15.0, 30.0, 45.0)
    assert wf.rotate_voigt_3d(c_iso, r_y).shape == (6, 6)
    assert wf.rotate_voigt_3d(c_lame, r_bunge).shape == (6, 6)
    speeds, pols = wf.christoffel_speeds_3d(c_iso, 2700.0, np.array([1.0, 0.0, 0.0]))
    assert speeds.shape == (3,) and pols.shape == (3, 3)
    c_min, c_max = wf.mandel_speed_bounds_3d(c_iso, 2700.0)
    assert 0.0 < c_min <= c_max

    c_r = wf.compute_rayleigh_speed(3100.0, c_L=6100.0)
    assert 2700.0 < c_r < 3100.0
    assert wf.sh_phase_velocity(np.array([1e6]), 2e-3, 3100.0, mode=0)[0] == pytest.approx(3100.0)
    assert wf.sh_group_velocity(np.array([1e6]), 2e-3, 3100.0, mode=0)[0] == pytest.approx(3100.0)
    assert wf.sh_dispersion_curves(np.linspace(0.5e6, 2e6, 5), 2e-3, 3100.0, max_mode=1)

    assert wf.select_device("cpu").backend == "scipy"
    assert wf.detect_available_devices()
    tmpl_path = tmp_path / "template_compat.yaml"
    wf.generate_template_config(tmpl_path)
    assert "solver:" in tmpl_path.read_text(encoding="utf-8")
    flat = wf.flatten_config(_base_valid_2d())
    assert "f_center" in flat

    # Scattering modal coefficients & form functions
    assert wf.rigid_cylinder_modal_coefficients(np.array([1500.0]), 1e-3, 4).shape == (5, 1)
    assert wf.rigid_sphere_modal_coefficients(np.array([1500.0]), 1e-3, 4).shape == (5, 1)
    assert wf.faran_form_function(
        np.array([5e5]),
        np.array([0.0]),
        radius=1e-3,
        rho_s=2700.0,
        c_L=6100.0,
        c_T=3100.0,
        rho_f=1000.0,
        c_f=1480.0,
        n_max=6,
    ).shape == (1, 1)
    assert wf.faran_sphere_form_function(
        np.array([5e5]),
        np.array([0.0]),
        radius=1e-3,
        rho_s=2700.0,
        c_L=6100.0,
        c_T=3100.0,
        rho_f=1000.0,
        c_f=1480.0,
        n_max=6,
    ).shape == (1, 1)

    # 3. End-to-end 2D & 3D solver + MPI public entrypoints (CPU-only, tiny meshes)
    c2 = wf.parse_and_resolve_config(custom_cfg=_base_valid_2d())
    m2 = wf.build_problem(c2)
    r2_mf = wf.solve_matrix_free(m2, device="cpu", quiet=True)
    r2_csr = wf.solve_explicit_csr(m2, device="cpu", quiet=True)
    assert r2_mf.n_steps == r2_csr.n_steps and r2_mf.n_steps > 0
    np.testing.assert_allclose(r2_mf.sensor_data_y, r2_csr.sensor_data_y, rtol=1e-11, atol=1e-20)

    c3 = wf.parse_and_resolve_config(custom_cfg=_base_valid_3d())
    m3 = wf.build_problem(c3)
    r3_mf = wf.solve_matrix_free(m3, device="cpu", quiet=True)
    r3_mpi = wf.run_local_mpi_3d(c3, mpi_grid=(2, 1), device="cpu", quiet=True)
    for comp in sorted(r3_mf.histories):
        np.testing.assert_allclose(
            r3_mf.histories[comp], r3_mpi.histories[comp], rtol=1e-11, atol=1e-20
        )

    # 4. measure_packets API compatibility: PacketRecord (as_record=True), legacy 5-tuple,
    # and legacy 6-tuple with uz (emits DeprecationWarning).
    t_p = np.linspace(0.0, 4e-6, 128)
    pos_p = np.array([1e-3, 2e-3, 3e-3, 4e-3])
    env_p = np.exp(-(((t_p[:, None] - (1e-6 + pos_p[None, :] / 3000.0)) / 3e-7) ** 2))
    sig_p = env_p * np.sin(2.0 * np.pi * 1e6 * t_p[:, None])
    _, rec = wf.measure_packets(t_p, pos_p, sig_p, sig_p, uz=0.5 * sig_p, as_record=True)
    assert isinstance(rec, PacketRecord) and rec.uz is not None
    with warnings.catch_warnings(record=True) as caught_5:
        warnings.simplefilter("always")
        _, tup5 = wf.measure_packets(t_p, pos_p, sig_p, sig_p, as_record=False)
    assert isinstance(tup5, tuple) and len(tup5) == 5
    assert not [w for w in caught_5 if issubclass(w.category, DeprecationWarning)]
    with pytest.warns(DeprecationWarning):
        _, tup6 = wf.measure_packets(t_p, pos_p, sig_p, sig_p, uz=0.5 * sig_p, as_record=False)
    assert isinstance(tup6, tuple) and len(tup6) == 6


@pytest.mark.ci
@pytest.mark.parametrize(
    ("label", "base_dim", "mutate", "expected_key"),
    [
        (
            "top_level_typo",
            2,
            lambda d: d.__setitem__("geometery", {}),
            "geometery",
        ),
        (
            "solver_cfl_typo",
            2,
            lambda d: d["solver"].__setitem__("cfl_num", 0.5),
            "cfl_num",
        ),
        (
            "geometry_length_typo",
            2,
            lambda d: d["geometry"].__setitem__("sensing_len", 5e-3),
            "sensing_len",
        ),
        (
            "mesh_degree_typo",
            2,
            lambda d: d["mesh"].__setitem__("deg", 2),
            "deg",
        ),
        (
            "excitation_fcenter_typo",
            2,
            lambda d: d["excitation"].__setitem__("f_centr", 1e6),
            "f_centr",
        ),
        (
            "sensors_obs_typo",
            2,
            lambda d: d["sensors"].__setitem__("obs", "displacement"),
            "obs",
        ),
        (
            "absorbing_alpha_typo",
            2,
            lambda d: d.__setitem__("absorbing_boundaries", {"alfa": 1e5}),
            "alfa",
        ),
        (
            "postprocess_fmax_typo",
            2,
            lambda d: d["postprocess"].__setitem__("fmax", 2e6),
            "fmax",
        ),
        (
            "layer_young_typo",
            2,
            lambda d: d["structure"]["single_layer"].__setitem__("yung_modulus", 70e9),
            "yung_modulus",
        ),
        (
            "solid_bc_face_typo",
            3,
            lambda d: d["solid_boundaries"].__setitem__("botom", "fixed"),
            "botom",
        ),
        (
            "parametric_h_plate_typo",
            3,
            lambda d: d.update(
                {
                    "geometry": {"dimension": 3},
                    "solid_boundaries": {},
                    "mesh": {"source": "parametric_defect", "element_type": "tet", "degree": 1},
                    "structure": {
                        "mode": "custom_mesh",
                        "parametric": {
                            "geometry": "plate_with_defect_3d",
                            "length": 10e-3,
                            "width": 10e-3,
                            "thickness": 2e-3,
                            "h_plate": 2e-3,
                        },
                        "regions": [
                            {
                                "name": "solid",
                                "physical_tag": 1,
                                "material_model": "isotropic",
                                "rho": 2700.0,
                                "E": 70e9,
                                "nu": 0.33,
                            }
                        ],
                    },
                }
            ),
            "h_plate",
        ),
    ],
    ids=lambda x: x if isinstance(x, str) else None,
)
def test_known_bad_typo_configs_raise_value_error_naming_key(
    label: str, base_dim: int, mutate: Any, expected_key: str
) -> None:
    """Known-bad typo configs raise ValueError (future ConfigError) naming the offending key."""
    cfg = copy.deepcopy(_base_valid_3d() if base_dim == 3 else _base_valid_2d())
    mutate(cfg)
    with pytest.raises(ValueError, match=expected_key) as exc_info:
        wf.parse_and_resolve_config(custom_cfg=cfg)
    assert expected_key in str(exc_info.value), (
        f"[{label}] Error message did not name offending key {expected_key!r}: {exc_info.value}"
    )
