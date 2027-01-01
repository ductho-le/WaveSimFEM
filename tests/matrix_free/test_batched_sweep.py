"""Concurrent 3D-grid CUDA/CPU batched sweep and compatibility tests."""

from __future__ import annotations

import numpy as np
import pytest

from wavesimfem import (
    build_matrix_free_model,
    parse_and_resolve_config,
    run_batched_sweep,
    solve_matrix_free,
)
from wavesimfem.device import is_cupy_available

from ._helpers import _base_plate_cfg, _pure_fluid_prescribed_cfg, _trilayer_coupled_cfg


def test_run_batched_sweep_matches_individual_runs(tmp_path):
    freqs = [4e5, 5e5, 6e5]
    cfgs = []
    for f0 in freqs:
        c = _base_plate_cfg(tmp_path / f"f_{int(f0)}", degree=1, nx=10, ny=2)
        c["f_center"] = f0
        cfgs.append(c)
    results = run_batched_sweep(cfgs, device="cpu", precision="double")
    assert len(results) == 3
    for cfg, res in zip(cfgs, results, strict=True):
        ref = solve_matrix_free(build_matrix_free_model(cfg), device="cpu", quiet=True)
        np.testing.assert_allclose(res.sensor_data_y, ref.sensor_data_y, rtol=1e-13, atol=0.0)


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_batched_sweep_reuses_module_without_vram_leak(tmp_path):
    import gc

    import cupy as cp

    from wavesimfem.matrix_free.kernels import compile_cuda_module

    cp.cuda.Device().synchronize()
    gc.collect()
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    used_before = pool.used_bytes()

    cfgs = []
    for idx in range(10):
        c = _base_plate_cfg(tmp_path / f"s_{idx}", degree=2, nx=14, ny=2)
        c["f_center"] = 4.5e5 + idx * 1.5e4
        cfgs.append(c)

    # 1. Sequential mode (batch_size=1): compiles once, 9 cache hits, 0 B leak
    compile_cuda_module.cache_clear()
    results_seq = run_batched_sweep(
        cfgs,
        device="cuda",
        precision="single",
        step_bound="lanczos",
        cuda_graphs=True,
        batch_size=1,
    )
    assert len(results_seq) == 10
    assert all(
        r.runtime["engine"] == "matrix_free_cuda"
        and r.runtime["cuda_graphs"]
        and r.runtime["batched"] is False
        and r.runtime["batch_size"] == 1
        for r in results_seq
    )
    cinfo_seq = compile_cuda_module.cache_info()
    assert cinfo_seq.misses == 1 and cinfo_seq.hits == 9
    del results_seq
    cp.cuda.Device().synchronize()
    gc.collect()
    pool.free_all_blocks()
    assert pool.used_bytes() <= used_before

    # 2. Concurrent 3D-grid batched mode (batch_size="auto"): compiles once, batched=True, 0 B leak
    compile_cuda_module.cache_clear()
    results_b = run_batched_sweep(
        cfgs,
        device="cuda",
        precision="single",
        step_bound="lanczos",
        cuda_graphs=True,
        batch_size="auto",
    )
    assert len(results_b) == 10
    assert all(
        r.runtime["engine"] == "matrix_free_cuda"
        and r.runtime["cuda_graphs"]
        and r.runtime["batched"] is True
        and r.runtime["batch_size"] == 10
        for r in results_b
    )
    cinfo_b = compile_cuda_module.cache_info()
    assert cinfo_b.misses == 1
    del results_b
    cp.cuda.Device().synchronize()
    gc.collect()
    pool.free_all_blocks()
    assert pool.used_bytes() <= used_before


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
@pytest.mark.parametrize("integrator", ["rk4", "central_diff"])
@pytest.mark.parametrize("precision", ["double", "single"])
def test_cuda_batched_sweep_heterogeneous_parity_solid_and_coupled(tmp_path, integrator, precision):
    import copy
    import gc

    import cupy as cp

    tol = 1e-13 if precision == "double" else 1e-6

    def _assert_rel_l2(a: np.ndarray, b: np.ndarray) -> None:
        denom = max(float(np.linalg.norm(b)), 1e-20)
        assert float(np.linalg.norm(a - b)) / denom < tol

    # 1. Solid elastic (Ex. 01 style) varying f_center, E, rho, and thickness
    solid_cfgs = []
    for idx in range(8):
        c = _base_plate_cfg(tmp_path / f"sol_{idx}", degree=2, nx=18, ny=3)
        c["f_center"] = 4.2e5 + idx * 2.5e4
        c["single_layer"] = dict(c["single_layer"])
        c["single_layer"]["E"] = 70e9 * (0.92 + 0.025 * idx)
        c["single_layer"]["rho"] = 2700.0 * (1.05 - 0.015 * idx)
        c["single_layer"]["thickness"] = 0.001 * (0.94 + 0.018 * idx)
        solid_cfgs.append(c)

    res_b = run_batched_sweep(
        solid_cfgs,
        device="cuda",
        precision=precision,
        integrator=integrator,
        step_bound="lanczos",
        record_energy=False,
        cuda_graphs=True,
        batch_size=8,
    )
    assert len(res_b) == 8
    assert all(r.runtime["batched"] is True and r.runtime["batch_size"] == 8 for r in res_b)
    dt_batch = res_b[0].dt
    solid_cfgs_matched = [{**copy.deepcopy(c), "dt": dt_batch} for c in solid_cfgs]
    res_seq = run_batched_sweep(
        solid_cfgs_matched,
        device="cuda",
        precision=precision,
        integrator=integrator,
        step_bound="lanczos",
        record_energy=False,
        cuda_graphs=True,
        batch_size=1,
    )
    for rb, rs in zip(res_b, res_seq, strict=True):
        assert rb.n_steps == rs.n_steps
        np.testing.assert_array_equal(rb.times, rs.times)
        assert float(np.linalg.norm(rs.sensor_data_y)) > 0.0
        _assert_rel_l2(rb.sensor_data_x, rs.sensor_data_x)
        _assert_rel_l2(rb.sensor_data_y, rs.sensor_data_y)

    # 2. Coupled fluid-solid (Ex. 08 style) varying f_center, E, rho, and thickness (+ energy!)
    coupled_cfgs = []
    for idx in range(8):
        c = _trilayer_coupled_cfg(tmp_path / f"cpl_{idx}", degree=2)
        c["f_center"] = 4.5e5 + idx * 2.0e4
        c["layers"] = [dict(c["layers"][0])]
        scale_c = 0.93 + 0.02 * idx
        c["layers"][0]["C"] = [v * scale_c for v in c["layers"][0]["C"]]
        c["layers"][0]["rho"] = 1600.0 * (1.04 - 0.012 * idx)
        c["layers"][0]["thickness"] = 0.001 * (0.95 + 0.015 * idx)
        # Keep sensor_y inside top surface of plate (updated to match thickness!)
        c["source_y"] = c["layers"][0]["thickness"]
        c["sensor_y"] = c["layers"][0]["thickness"]
        coupled_cfgs.append(c)

    res_cb = run_batched_sweep(
        coupled_cfgs,
        device="cuda",
        precision=precision,
        integrator=integrator,
        step_bound="lanczos",
        record_energy=True,
        cuda_graphs=True,
        batch_size=8,
    )
    assert len(res_cb) == 8
    assert all(r.runtime["batched"] is True and r.runtime["batch_size"] == 8 for r in res_cb)
    dt_cb = res_cb[0].dt
    coupled_cfgs_matched = [{**copy.deepcopy(c), "dt": dt_cb} for c in coupled_cfgs]
    res_cs = run_batched_sweep(
        coupled_cfgs_matched,
        device="cuda",
        precision=precision,
        integrator=integrator,
        step_bound="lanczos",
        record_energy=True,
        cuda_graphs=True,
        batch_size=1,
    )
    for rb, rs in zip(res_cb, res_cs, strict=True):
        assert rb.n_steps == rs.n_steps
        for k in rs.histories:
            assert float(np.linalg.norm(rs.histories[k])) > 0.0
            _assert_rel_l2(rb.histories[k], rs.histories[k])
        assert float(np.linalg.norm(rs.fluid_energy)) > 0.0
        _assert_rel_l2(rb.fluid_energy, rs.fluid_energy)

    del res_b, res_seq, res_cb, res_cs
    gc.collect()
    assert cp.get_default_memory_pool().used_bytes() >= 0


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_batched_sweep_mixed_topology_fallback_and_dt_bucketing(tmp_path):
    from wavesimfem.matrix_free import MatrixFreeSolveResult

    # Mix two topologies (nx=12 elastic, nx=16 elastic, and coupled acoustic) + >2x stiffness jump
    c_a0 = _base_plate_cfg(tmp_path / "a0", degree=2, nx=12, ny=2)
    c_a1 = _base_plate_cfg(tmp_path / "a1", degree=2, nx=12, ny=2)
    c_a1["f_center"] = 5.5e5
    c_b_only = _base_plate_cfg(tmp_path / "b0", degree=2, nx=16, ny=2)
    c_cpl = _trilayer_coupled_cfg(tmp_path / "cpl", degree=2)
    # Very stiff sample (16x E => 4x smaller dt_limit) in same nx=12 topology -> separate bucket!
    c_stiff = _base_plate_cfg(tmp_path / "stiff", degree=2, nx=12, ny=2)
    c_stiff["single_layer"] = dict(c_stiff["single_layer"], E=70e9 * 16.0)

    mixed = [c_a0, c_b_only, c_cpl, c_a1, c_stiff]
    res = run_batched_sweep(
        mixed,
        device="cuda",
        precision="double",
        step_bound="gershgorin",
        cuda_graphs=True,
        batch_size="auto",
    )
    assert len(res) == 5
    # c_a0 (idx 0) and c_a1 (idx 3) batched together; c_b_only (1), c_cpl (2), c_stiff (4) solo fallback!
    assert res[0].runtime["batched"] is True and res[0].runtime["batch_size"] == 2
    assert res[3].runtime["batched"] is True and res[3].runtime["batch_size"] == 2
    assert res[1].runtime["batched"] is False and res[1].runtime["batch_size"] == 1
    assert res[2].runtime["batched"] is False and res[2].runtime["batch_size"] == 1
    assert res[4].runtime["batched"] is False and res[4].runtime["batch_size"] == 1
    # Soft samples were NOT slowed down by stiff sample!
    assert res[0].dt > 2.5 * res[4].dt
    # Verify exact parity with sequential for every entry in original order
    seq = run_batched_sweep(
        mixed,
        device="cuda",
        precision="double",
        step_bound="gershgorin",
        cuda_graphs=True,
        batch_size=1,
    )
    for rb, rs in zip(res, seq, strict=True):
        assert type(rb) is type(rs)
        if isinstance(rs, MatrixFreeSolveResult):
            denom = max(float(np.linalg.norm(rs.sensor_data_y)), 1e-20)
            assert float(np.linalg.norm(rb.sensor_data_y - rs.sensor_data_y)) / denom < 1e-13
        else:
            for k in rs.histories:
                denom = max(float(np.linalg.norm(rs.histories[k])), 1e-20)
                assert float(np.linalg.norm(rb.histories[k] - rs.histories[k])) / denom < 1e-13


def test_batch_compat_key_handles_auto_duration_and_max_freq_and_rejects_vtk(tmp_path):
    from wavesimfem.matrix_free import (
        _estimate_batch_sample_bytes,
        _model_batch_compat_key,
        run_batched_sweep,
    )

    # Auto-sized duration=None and max_frequency=None must never crash _model_batch_compat_key
    base = _base_plate_cfg(tmp_path / "auto_dur", degree=2, nx=12, ny=2)
    base["duration"] = None
    base["max_frequency"] = None
    cfg_a = parse_and_resolve_config(custom_cfg=base)
    cfg_b = parse_and_resolve_config(custom_cfg={**base, "source_x": base["source_x"] + 1e-4})
    # Changing f_center with max_frequency=None alters layout.mesh_frequency (and auto duration)
    cfg_c = parse_and_resolve_config(custom_cfg={**base, "f_center": base["f_center"] * 1.2})

    m_a = build_matrix_free_model(cfg_a)
    m_b = build_matrix_free_model(cfg_b)
    m_c = build_matrix_free_model(cfg_c)

    # Certified non-iterative bounds allocate no extra GPU Lanczos buffers.
    assert _estimate_batch_sample_bytes(
        m_a, "single", "central_diff", False, "lanczos"
    ) == _estimate_batch_sample_bytes(m_a, "single", "central_diff", False, "gershgorin")

    k_a = _model_batch_compat_key(m_a, "double", "rk4", "gershgorin", False, True)
    k_b = _model_batch_compat_key(m_b, "double", "rk4", "gershgorin", False, True)
    k_c = _model_batch_compat_key(m_c, "double", "rk4", "gershgorin", False, True)
    assert k_a == k_b
    assert k_a != k_c

    # write_vtk=True must be rejected consistently before any batched CUDA dispatch
    vtk_cfg = _base_plate_cfg(tmp_path / "vtk_batch", degree=2, nx=12, ny=2)
    vtk_cfg["write_vtk"] = True
    with pytest.raises(ValueError, match="write_vtk=True is not supported"):
        run_batched_sweep([vtk_cfg, vtk_cfg], device="cpu", batch_size="auto")

    # solver_type='implicit' must be rejected consistently in run_batched_sweep
    imp_cfg = _base_plate_cfg(tmp_path / "imp_batch", degree=2, nx=12, ny=2)
    imp_cfg["solver_type"] = "implicit"
    with pytest.raises(ValueError, match=r"solver\.type='explicit' only"):
        run_batched_sweep([imp_cfg], device="cpu", batch_size="auto")


def test_batched_chunk_time_grid_uses_strictest_nyquist_across_chunk(tmp_path):
    from wavesimfem.materials import sampled_time_grid
    from wavesimfem.matrix_free import _batched_chunk_time_grid, _model_batch_compat_key

    base = _base_plate_cfg(tmp_path / "nyq", degree=2, nx=16, ny=4)
    base.update(
        {"f_center": 100e3, "max_frequency": 300e3, "duration": 20e-6, "sensor_sample_rate": 1e6}
    )
    c_lo = parse_and_resolve_config(custom_cfg={**base, "disp_f_max": 300e3})
    c_hi = parse_and_resolve_config(custom_cfg={**base, "disp_f_max": 1.2e6})
    m_lo, m_hi = build_matrix_free_model(c_lo), build_matrix_free_model(c_hi)

    assert _model_batch_compat_key(m_lo, "double", "rk4", "gershgorin", False, True) == (
        _model_batch_compat_key(m_hi, "double", "rk4", "gershgorin", False, True)
    )
    _, _, stride_lo = sampled_time_grid(m_lo.cfg, m_lo.layout, 1e-8)
    _, _, stride_hi = sampled_time_grid(m_hi.cfg, m_hi.layout, 1e-8)
    assert stride_hi < stride_lo

    _, _, stride_chunk = _batched_chunk_time_grid([m_lo, m_hi], 1e-8)
    assert stride_chunk == stride_hi


def test_run_batched_sweep_accepts_sectioned_yaml_dicts_and_overrides(tmp_path):
    """Verify run_batched_sweep flattens sectioned YAML configs before applying kwarg overrides."""
    import copy

    from wavesimfem.config import load_config
    from wavesimfem.matrix_free import run_batched_sweep

    raw = load_config("configs/01_plate_aluminum_lamb.yaml")
    raw["mesh"]["nx"] = 16
    raw["mesh"]["ny_per_region"] = [2]
    raw["solver"]["duration"] = 2.0e-6
    raw["sensors"]["n_sensors"] = 4
    raw["output"]["quick_plot"] = True
    raw["output"]["output_dir"] = str(tmp_path / "sect_sweep")

    cfgs = []
    for f0 in (0.8e6, 1.0e6):
        c = copy.deepcopy(raw)
        c["excitation"]["f_center"] = f0
        cfgs.append(c)

    results = run_batched_sweep(
        cfgs,
        device="cpu",
        precision="single",
        integrator="rk4",
        step_bound="gershgorin",
        batch_size=1,
        quiet=True,
    )
    assert len(results) == 2
    assert all(r.runtime["precision"] == "float32" for r in results)


def test_run_batched_sweep_overrides_csr_engine_and_rejects_unstructured(tmp_path):
    from wavesimfem.matrix_free import run_batched_sweep

    # Explicit engine='csr' config overridden with integrator='central_diff' succeeds
    cfg = _base_plate_cfg(tmp_path / "csr_cd2", degree=2, nx=12, ny=2)
    cfg["engine"] = "csr"
    res = run_batched_sweep([cfg], device="cpu", integrator="central_diff", batch_size=1)
    assert len(res) == 1 and res[0].runtime["integrator"] == "central_diff"

    # Non-layered custom_mesh rejected cleanly
    unstruct = {
        "solver": {"type": "explicit", "CFL": 0.5, "device": "cpu", "duration": 1e-6},
        "structure": {
            "mode": "custom_mesh",
            "regions": [{"name": "plate", "rho": 2700.0, "E": 70e9, "nu": 0.33}],
            "parametric": {
                "geometry": "plate_with_defect",
                "length": 0.02,
                "thickness": 0.004,
                "h_mesh": 0.003,
            },
        },
        "mesh": {"source": "parametric_defect", "degree": 1},
        "excitation": {"f_center": 250e3},
        "sensors": {"observable": "displacement", "points": [[0.01, 0.002]]},
    }
    with pytest.raises(ValueError, match="layered"):
        run_batched_sweep([unstruct], device="cpu")


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_batched_heterogeneous_sources_bcs_visco_and_remainder_lanczos(tmp_path):
    """Heterogeneous 3-model batch with batch_size=2 exercises mixed physics and remainder-1 Lanczos."""
    from wavesimfem.matrix_free import run_batched_sweep

    # 3 topology-compatible pure-fluid models: mixed source_kind, mixed BCs, mixed hx (sensing_length)
    base_f = _pure_fluid_prescribed_cfg(tmp_path / "het_f", degree=2, observable="pressure")
    base_f["duration"] = 3.0e-6
    f_pres = {
        **base_f,
        "source_kind": "acoustic_pressure",
        "source_boundary": "left",
        "source_x": 0.0,
        "acoustic_boundaries": {
            "left": "rigid",
            "right": "pressure_release",
            "top": "rigid",
            "bottom": "rigid",
        },
    }
    f_vol = {
        **base_f,
        "source_kind": "acoustic_volume",
        "source_boundary": "auto",
        "source_region": "water",
        "source_x": 0.006,
        "source_y": None,
        "acoustic_boundaries": {
            "left": "rigid",
            "right": "radiation",
            "top": "rigid",
            "bottom": "rigid",
        },
    }
    f_hx = {
        **base_f,
        "sensing_length": 0.014,
        "acoustic_boundaries": {
            "left": "rigid",
            "right": "radiation",
            "top": "rigid",
            "bottom": "pressure_release",
        },
    }
    batched_f = run_batched_sweep(
        [f_pres, f_vol, f_hx],
        device="cuda",
        precision="double",
        integrator="rk4",
        step_bound="lanczos",
        batch_size=2,
    )
    seq_f = run_batched_sweep(
        [f_pres, f_vol, f_hx],
        device="cuda",
        precision="double",
        integrator="rk4",
        step_bound="lanczos",
        batch_size=1,
    )
    from scipy.interpolate import CubicSpline

    for rb, rs in zip(batched_f, seq_f, strict=True):
        pb = rb.histories["sensor_data_pressure"]
        # Use cubic spline so 1-step grid differences between batched min-dt and solo runs
        # do not introduce O(dt^2) piecewise-linear interpolation error on a 20-sample window.
        ps = CubicSpline(rs.times, rs.histories["sensor_data_pressure"], axis=0)(rb.times)
        assert float(np.linalg.norm(pb - ps) / max(float(np.linalg.norm(ps)), 1e-20)) < 1e-3

    # Mixed isotropic + viscoelastic solid batch (tests heterogeneous damping + sp_active guard)
    s_iso = _base_plate_cfg(tmp_path / "het_iso", degree=2, nx=14, ny=2)
    s_iso["duration"] = 2.5e-6
    s_visco = {
        **s_iso,
        "single_layer": {
            "name": "visco",
            "thickness": 0.002,
            "material_model": "viscoelastic",
            "rho": 1600.0,
            "C": [42e9, 10e9, 2.0e9, 14e9, -1.0e9, 6.5e9],
            "Cv": [40.0, 5.0, 1.0, 12.0, -0.5, 6.0],
        },
    }
    s_nodamp = {**s_iso, "absorb_alpha": 0.0, "absorb_beta": 0.0}
    batched_s = run_batched_sweep(
        [s_iso, s_visco, s_nodamp],
        device="cuda",
        precision="single",
        integrator="central_diff",
        step_bound="lanczos",
        batch_size=2,
    )
    assert len(batched_s) == 3
    assert all(np.isfinite(r.sensor_data_y).all() for r in batched_s)


def test_batch_compat_key_includes_quadrature_and_runtime_records_quadrature(tmp_path):
    """CU2-F001/CU2-F006: compat key distinguishes exact vs GLL, runtime records quadrature, mixed 2D+3D works on CPU."""
    from wavesimfem.matrix_free import _model_batch_compat_key, build_matrix_free_model_3d

    c_exact = _base_plate_cfg(tmp_path / "q2_exact", degree=2, nx=10, ny=2)
    c_exact["quadrature"] = "exact"
    c_gll = _base_plate_cfg(tmp_path / "q2_gll", degree=2, nx=10, ny=2)
    c_gll["quadrature"] = "gll"

    m_exact = build_matrix_free_model(c_exact)
    m_gll = build_matrix_free_model(c_gll)
    k_exact = _model_batch_compat_key(m_exact, "double", "rk4", "gershgorin", False, True)
    k_gll = _model_batch_compat_key(m_gll, "double", "rk4", "gershgorin", False, True)
    assert k_exact != k_gll

    res = run_batched_sweep([c_exact, c_gll], device="cpu", precision="double", batch_size="auto")
    assert len(res) == 2
    assert res[0].runtime["quadrature"] == "exact"
    assert res[1].runtime["quadrature"] == "gll"
    ref_exact = solve_matrix_free(m_exact, device="cpu", quiet=True)
    ref_gll = solve_matrix_free(m_gll, device="cpu", quiet=True)
    np.testing.assert_allclose(res[0].sensor_data_y, ref_exact.sensor_data_y, rtol=1e-13, atol=0.0)
    np.testing.assert_allclose(res[1].sensor_data_y, ref_gll.sensor_data_y, rtol=1e-13, atol=0.0)

    # Mixed 2D + 3D sweep on CPU succeeds without error and matches standalone solves
    cfg_3d = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.012,
                "absorb_length": 0.0,
                "sensing_width": 0.012,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "al",
                    "thickness": 0.004,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"degree": 1, "quadrature": "gll", "nx": 3, "nz": 3, "ny_per_region": [1]},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e5,
                "source_x": 0.006,
                "source_z": 0.006,
                "excitation_width": 0.003,
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.004,
                "sensor_z": 0.006,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "engine": "matrix_free",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.6,
                "duration": 2.0e-7,
                "device": "cpu",
            },
            "postprocess": {"run_postprocess": False},
            "output": {
                "output_dir": str(tmp_path / "m3d"),
                "write_vtk": False,
                "quick_plot": False,
            },
        }
    )
    mixed_cpu = run_batched_sweep([c_exact, cfg_3d], device="cpu", precision="double")
    assert len(mixed_cpu) == 2
    ref_3d = solve_matrix_free(build_matrix_free_model_3d(cfg_3d), device="cpu", quiet=True)
    np.testing.assert_allclose(
        mixed_cpu[1].histories["sensor_data_y"],
        ref_3d.histories["sensor_data_y"],
        rtol=1e-13,
        atol=0.0,
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_batched_sweep_quadrature_gll_rkl2_and_mixed_2d_3d_fallback(tmp_path):
    """CU2-F001/CU2-F006: exact+GLL never mix, Q4 GLL and rkl2_split fall back cleanly, 2D still batches in mixed 2D+3D."""
    from wavesimfem.matrix_free import build_matrix_free_model_3d

    # 1. Mixed exact Q2 + GLL Q2 on GPU must NOT be batched together and must match standalone GLL
    c_exact = _base_plate_cfg(tmp_path / "g_exact", degree=2, nx=12, ny=2)
    c_exact["quadrature"] = "exact"
    c_gll = _base_plate_cfg(tmp_path / "g_gll", degree=2, nx=12, ny=2)
    c_gll["quadrature"] = "gll"
    res_qg = run_batched_sweep(
        [c_exact, c_gll], device="cuda", precision="double", batch_size="auto"
    )
    assert res_qg[0].runtime["batched"] is False and res_qg[0].runtime["quadrature"] == "exact"
    assert res_qg[1].runtime["batched"] is False and res_qg[1].runtime["quadrature"] == "gll"
    ref_gll = solve_matrix_free(build_matrix_free_model(c_gll), device="cuda", quiet=True)
    np.testing.assert_allclose(
        res_qg[1].sensor_data_y,
        ref_gll.sensor_data_y,
        rtol=1e-12,
        atol=1e-12 * max(float(np.max(np.abs(ref_gll.sensor_data_y))), 1e-20),
    )

    # 2. 2x Q4 GLL on GPU falls back cleanly to sequential GPU without raising ValueError
    c_q4a = _base_plate_cfg(tmp_path / "q4a", degree=4, nx=8, ny=2)
    c_q4a["quadrature"] = "gll"
    c_q4b = _base_plate_cfg(tmp_path / "q4b", degree=4, nx=8, ny=2)
    c_q4b["quadrature"] = "gll"
    c_q4b["f_center"] = 5.5e5
    res_q4 = run_batched_sweep([c_q4a, c_q4b], device="cuda", precision="double", batch_size="auto")
    assert len(res_q4) == 2
    assert all(r.runtime["batched"] is False and r.runtime["quadrature"] == "gll" for r in res_q4)

    # 3. 2x rkl2_split on GPU falls back cleanly to sequential GPU without raising ValueError
    c_rk_a = _base_plate_cfg(tmp_path / "rk_a", degree=2, nx=12, ny=2)
    c_rk_b = _base_plate_cfg(tmp_path / "rk_b", degree=2, nx=12, ny=2)
    c_rk_b["f_center"] = 5.5e5
    res_rkl2 = run_batched_sweep(
        [c_rk_a, c_rk_b],
        device="cuda",
        precision="double",
        integrator="rkl2_split",
        batch_size="auto",
    )
    assert len(res_rkl2) == 2
    assert all(
        r.runtime["batched"] is False and r.runtime["integrator"] == "RKL2-split" for r in res_rkl2
    )

    # 4. Mixed [2D a, 3D, 2D b] on GPU still batches the two compatible 2D items!
    c_2da = _base_plate_cfg(tmp_path / "m2da", degree=2, nx=12, ny=2)
    c_2db = _base_plate_cfg(tmp_path / "m2db", degree=2, nx=12, ny=2)
    c_2db["f_center"] = 5.5e5
    cfg_3d = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.012,
                "absorb_length": 0.0,
                "sensing_width": 0.012,
                "absorb_width": 0.0,
            },
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "al",
                    "thickness": 0.004,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"degree": 1, "quadrature": "gll", "nx": 3, "nz": 3, "ny_per_region": [1]},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e5,
                "source_x": 0.006,
                "source_z": 0.006,
                "excitation_width": 0.003,
                "source_fx": 0.0,
                "source_fy": -1.0,
                "source_fz": 0.0,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sensor_y": 0.004,
                "sensor_z": 0.006,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "solver": {
                "type": "explicit",
                "engine": "matrix_free",
                "integrator": "rk4",
                "step_bound": "certified",
                "CFL": 0.6,
                "duration": 2.0e-7,
                "device": "cuda",
            },
            "postprocess": {"run_postprocess": False},
            "output": {
                "output_dir": str(tmp_path / "m3dg"),
                "write_vtk": False,
                "quick_plot": False,
            },
        }
    )
    res_mix = run_batched_sweep(
        [c_2da, cfg_3d, c_2db], device="cuda", precision="double", batch_size="auto"
    )
    assert len(res_mix) == 3
    assert res_mix[0].runtime["batched"] is True and res_mix[0].runtime["batch_size"] == 2
    assert res_mix[2].runtime["batched"] is True and res_mix[2].runtime["batch_size"] == 2
    assert res_mix[1].runtime["batched"] is False
    ref_3d = solve_matrix_free(build_matrix_free_model_3d(cfg_3d), device="cuda", quiet=True)
    ref_y = ref_3d.histories["sensor_data_y"]
    np.testing.assert_allclose(
        res_mix[1].histories["sensor_data_y"],
        ref_y,
        rtol=1e-12,
        atol=1e-12 * max(float(np.max(np.abs(ref_y))), 1e-20),
    )


def test_batched_sweep_precision_normalization_and_dt_helper(tmp_path):
    """_estimate_batch_sample_bytes normalizes precision and _resolve_requested_dt rejects bad dt/CFL."""
    from wavesimfem.matrix_free import _estimate_batch_sample_bytes
    from wavesimfem.matrix_free.runner import _resolve_requested_dt

    m = build_matrix_free_model(_base_plate_cfg(tmp_path / "pnorm", degree=2, nx=10, ny=2))
    assert _estimate_batch_sample_bytes(m, "Single ", "rk4", False) == _estimate_batch_sample_bytes(
        m, "single", "rk4", False
    )
    assert _estimate_batch_sample_bytes(m, "DOUBLE", "rk4", False) == _estimate_batch_sample_bytes(
        m, "double", "rk4", False
    )
    assert _resolve_requested_dt({"dt": None, "CFL": 0.5}, 1e-8) == pytest.approx(5e-9)
    assert _resolve_requested_dt({"dt": 2e-9, "CFL": 0.5}, 1e-8) == pytest.approx(2e-9)
    for bad in (
        {"dt": 0.0, "CFL": 0.5},
        {"dt": float("nan"), "CFL": 0.5},
        {"dt": True, "CFL": 0.5},
        {"dt": None, "CFL": 0.0},
        {"dt": None, "CFL": float("nan")},
        {"dt": None, "CFL": True},
    ):
        with pytest.raises(ValueError):
            _resolve_requested_dt(bad, 1e-8)
