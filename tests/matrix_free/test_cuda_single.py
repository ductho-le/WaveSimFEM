"""Live CUDA single-run matrix-free RK4, central_diff, CUDA Graph, and thin-tile tests."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from wavesimfem import (
    build_matrix_free_model,
    load_config,
    matrix_free_gershgorin_bounds,
    matrix_free_lanczos_bounds,
    parse_and_resolve_config,
    run_simulation,
    solve_matrix_free,
)
from wavesimfem.device import is_cupy_available
from wavesimfem.matrix_free import bounds as mf_bounds

from ._helpers import _base_plate_cfg, _pure_fluid_prescribed_cfg, _trilayer_coupled_cfg


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
@pytest.mark.parametrize("cuda_graphs", [True, False])
@pytest.mark.parametrize("precision", ["double", "single"])
def test_cuda_matrix_free_matches_cpu_reference_on_gpu(tmp_path, cuda_graphs, precision):
    cfg_cpu = _trilayer_coupled_cfg(tmp_path / "cpu", degree=2)
    cfg_cpu.update(engine="matrix_free", device="cpu", precision="double")
    p_cpu, _ = run_simulation(cfg=cfg_cpu)

    cfg_gpu = _trilayer_coupled_cfg(tmp_path / "gpu", degree=2)
    cfg_gpu.update(
        engine="matrix_free",
        device="cuda",
        precision=precision,
        cuda_graphs=cuda_graphs,
    )
    p_gpu, _ = run_simulation(cfg=cfg_gpu)

    saved = load_config(str(tmp_path / "gpu" / "simulation_config.yaml"))
    assert saved["runtime"]["engine"] == "matrix_free_cuda"
    assert saved["runtime"]["cuda_graphs"] is cuda_graphs

    tol = 1e-11 if precision == "double" else 5e-4
    with np.load(p_cpu) as d_cpu, np.load(p_gpu) as d_gpu:
        for key in ("sensor_data_vx", "sensor_data_vy"):
            peak = max(float(np.max(np.abs(d_cpu[key]))), 1e-20)
            np.testing.assert_allclose(d_gpu[key], d_cpu[key], rtol=tol, atol=tol * peak)
        for ekey in ("fluid_pressure_energy", "fluid_kinetic_energy"):
            epeak = max(float(np.max(np.abs(d_cpu[ekey]))), 1e-30)
            np.testing.assert_allclose(d_gpu[ekey], d_cpu[ekey], rtol=tol, atol=tol * epeak)


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_auto_engine_and_lanczos_on_gpu(tmp_path):
    cfg_gpu = _pure_fluid_prescribed_cfg(tmp_path / "gpu", degree=2, observable="particle_velocity")
    cfg_gpu.update(device="cuda", engine="auto", step_bound="lanczos")
    p_gpu, _ = run_simulation(cfg=cfg_gpu)
    saved = load_config(str(tmp_path / "gpu" / "simulation_config.yaml"))
    assert saved["runtime"]["engine"] == "matrix_free_cuda"
    assert saved["runtime"]["step_bound"] == "certified"
    assert saved["runtime"]["cuda_graphs"] is True
    with np.load(p_gpu) as data:
        assert np.isfinite(data["sensor_data_vy"]).all()
        assert float(np.max(np.abs(data["sensor_data_vy"]))) > 0.0


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_graph_strides_tail_steps_and_ring_multiflush_exact(tmp_path, monkeypatch):
    import wavesimfem.matrix_free.cuda as mf_cuda
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCPUExecutor, MatrixFreeCUDAExecutor

    dev = select_device("cuda")
    model = build_matrix_free_model(_trilayer_coupled_cfg(tmp_path, degree=2))
    dt = 0.7 * matrix_free_gershgorin_bounds(model)["dt_limit"]

    # stride == 1, stride == 7 (non-divisor of 64), stride == 80 (> 64), and tail steps (145 % 7 != 0)
    for stride, n_steps in ((1, 100), (7, 140), (80, 160), (7, 145)):
        ex_g = MatrixFreeCUDAExecutor(model, dev, precision="double", cuda_graphs=True)
        ex_ng = MatrixFreeCUDAExecutor(model, dev, precision="double", cuda_graphs=False)
        tg, hg, eg, _ = ex_g.run(dt, n_steps, stride, record_energy=True)
        tng, hng, eng, _ = ex_ng.run(dt, n_steps, stride, record_energy=True)
        assert ex_g.used_cuda_graphs is True
        assert ex_ng.used_cuda_graphs is False
        np.testing.assert_array_equal(tg, tng)
        for a, b in zip(hg, hng, strict=True):
            peak = max(float(np.max(np.abs(b))), 1e-20)
            np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13 * peak)
        epeak = max(float(np.max(np.abs(eng))), 1e-30)
        np.testing.assert_allclose(eg, eng, rtol=1e-13, atol=1e-13 * epeak)

    # Tiny ring buffer forcing multiple _flush_ring() + d_row resets mid-graph-loop,
    # including prescribed-pressure sensors on the driven top boundary (d_sample_idx tracking).
    pres_cfg = _pure_fluid_prescribed_cfg(tmp_path / "pres", degree=2, observable="pressure")
    pres_cfg["sensor_y"] = 0.0025  # on driven top boundary so sens_pres_val != 0
    m_pres = build_matrix_free_model(pres_cfg)
    assert m_pres.sens_pres_val is not None
    dt_p = 0.75 * matrix_free_gershgorin_bounds(m_pres)["dt_limit"]
    monkeypatch.setattr(
        mf_cuda, "HISTORY_CHUNK_BYTES", 168
    )  # chunk_rows = 3 for 5 sensors + energy
    ex_pg = MatrixFreeCUDAExecutor(m_pres, dev, precision="double", cuda_graphs=True)
    ex_pc = MatrixFreeCPUExecutor(m_pres, precision="double")
    _, hpg, epg, _ = ex_pg.run(dt_p, 120, 3, record_energy=True)
    _, hpc, epc, _ = ex_pc.run(dt_p, 120, 3, record_energy=True)
    assert ex_pg.used_cuda_graphs is True
    np.testing.assert_allclose(
        hpg[0], hpc[0], rtol=1e-12, atol=1e-12 * max(float(np.max(np.abs(hpc[0]))), 1e-20)
    )
    np.testing.assert_allclose(
        epg, epc, rtol=1e-12, atol=1e-12 * max(float(np.max(np.abs(epc))), 1e-30)
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_disk_history_and_record_energy_toggle(tmp_path):
    cfg_on = _trilayer_coupled_cfg(tmp_path / "on", degree=2)
    cfg_on.update(device="cuda", engine="matrix_free", record_energy=True, history_storage="memory")
    p_on, _ = run_simulation(cfg=cfg_on)

    cfg_off = _trilayer_coupled_cfg(tmp_path / "off", degree=2)
    cfg_off.update(device="cuda", engine="matrix_free", record_energy=False, history_storage="disk")
    p_off, _ = run_simulation(cfg=cfg_off)

    with np.load(p_on) as d_on, np.load(p_off) as d_off:
        np.testing.assert_array_equal(d_off["sensor_data_vx"], d_on["sensor_data_vx"])
        np.testing.assert_array_equal(d_off["sensor_data_vy"], d_on["sensor_data_vy"])
        assert float(np.max(np.abs(d_on["fluid_pressure_energy"]))) > 0.0
        assert float(np.max(np.abs(d_off["fluid_pressure_energy"]))) == 0.0
        assert float(np.max(np.abs(d_off["fluid_kinetic_energy"]))) == 0.0
    assert not list((tmp_path / "off").glob(".wavesim-history-*"))


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_fp32_lanczos_runs_on_gpu_and_matches_fp64_bounds(tmp_path, monkeypatch):
    import wavesimfem.matrix_free.model as mf_model
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCUDAExecutor

    dev = select_device("cuda")
    model = build_matrix_free_model(_trilayer_coupled_cfg(tmp_path, degree=2))
    ex64 = MatrixFreeCUDAExecutor(model, dev, precision="double")
    ex32 = MatrixFreeCUDAExecutor(model, dev, precision="single")

    b_g = matrix_free_gershgorin_bounds(model)
    b_64 = matrix_free_lanczos_bounds(model, cuda_executor=ex64)

    # Ensure FP32 GPU bounds do NOT invoke iterative CPU physical operator evaluation
    def _forbid_cpu(*_args, **_kwargs):
        raise AssertionError("matrix_free_lanczos_bounds unexpectedly called CPU operator!")

    monkeypatch.setattr(mf_model, "_apply_solid_phys_op", _forbid_cpu)
    monkeypatch.setattr(mf_model, "_apply_fluid_phys_op", _forbid_cpu)
    b_32 = matrix_free_lanczos_bounds(model, cuda_executor=ex32)

    assert b_32["dt_limit"] > 1.25 * b_g["dt_limit"]
    assert b_32["stiffness"] <= b_g["stiffness"] * (1.0 + 1e-12)
    assert b_32["damping"] <= b_g["damping"] * (1.0 + 1e-12)
    assert b_32["dt_limit"] == pytest.approx(b_64["dt_limit"], rel=1e-12)


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_cli_matrix_free_fast_path(tmp_path):
    from wavesimfem.config import dump_config

    cfg_path = tmp_path / "plate.yaml"
    out_dir = tmp_path / "out"
    raw = _base_plate_cfg(out_dir, degree=2, nx=12, ny=2)
    dump_config(raw, cfg_path)

    code = (
        "from wavesimfem.cli import main\n"
        f"main(['-c', {str(cfg_path)!r}, '--device', 'cuda', '--engine', 'matrix_free', "
        f"'--step-bound', 'lanczos', '--no-postprocess', '--output', {str(out_dir)!r}, '-q'])\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    saved = load_config(str(out_dir / "simulation_config.yaml"))
    assert saved["runtime"]["engine"] == "matrix_free_cuda"
    assert saved["runtime"]["step_bound"] == "certified"
    assert saved["runtime"]["cuda_graphs"] is True
    assert (out_dir / "sensor_data.npz").is_file()


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_compact_row_band_forcing_horizontal_and_vertical(tmp_path):
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCPUExecutor, MatrixFreeCUDAExecutor

    dev = select_device("cuda")

    # 1. Single-row horizontal traction on solid plate: compact band collapses to 1 row
    cfg_h = _base_plate_cfg(tmp_path / "horiz", degree=2, nx=12, ny=4)
    m_h = build_matrix_free_model(cfg_h)
    ex_h = MatrixFreeCUDAExecutor(m_h, dev, precision="double", cuda_graphs=True)
    assert ex_h._s_load_row_lo == ex_h._s_load_row_hi == m_h.Ny_s - 1
    assert ex_h._d_load_u2 is not None and ex_h._d_load_u2.size == m_h.Nx

    # 2. Full-height vertical traction on right edge: band spans full height, matches CPU
    cfg_v = _base_plate_cfg(tmp_path / "vert", degree=2, nx=10, ny=3)
    cfg_v["source_boundary"] = "right"
    cfg_v["source_x"] = None
    cfg_v["sensor_offset"] = None
    cfg_v["source_fx"] = 0.4
    cfg_v["source_fy"] = -0.6
    m_v = build_matrix_free_model(cfg_v)
    ex_vg = MatrixFreeCUDAExecutor(m_v, dev, precision="double", cuda_graphs=True)
    ex_vc = MatrixFreeCPUExecutor(m_v, precision="double")
    assert ex_vg._s_load_row_lo == 0 and ex_vg._s_load_row_hi == m_v.Ny_s - 1
    dt_v = 0.7 * matrix_free_gershgorin_bounds(m_v)["dt_limit"]
    _, h_vg, _, _ = ex_vg.run(dt_v, 60, 2, record_energy=False)
    _, h_vc, _, _ = ex_vc.run(dt_v, 60, 2, record_energy=False)
    for a, b in zip(h_vg, h_vc, strict=True):
        peak = max(float(np.max(np.abs(b))), 1e-20)
        assert peak > 0.0
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12 * peak)

    # 3. Fluid left-wall normal acceleration (vertical fluid band) matches CPU
    cfg_f = _pure_fluid_prescribed_cfg(tmp_path / "fluid_left", degree=2, observable="pressure")
    cfg_f["source_kind"] = "acoustic_normal_acceleration"
    cfg_f["source_boundary"] = "left"
    cfg_f["source_x"] = None
    cfg_f["sensor_offset"] = None
    cfg_f["acoustic_boundaries"] = {
        "top": "radiation",
        "bottom": "radiation",
        "left": "rigid",
        "right": "radiation",
    }
    m_f = build_matrix_free_model(cfg_f)
    ex_fg = MatrixFreeCUDAExecutor(m_f, dev, precision="double", cuda_graphs=True)
    ex_fc = MatrixFreeCPUExecutor(m_f, precision="double")
    assert ex_fg._f_load_row_lo == 0 and ex_fg._f_load_row_hi == m_f.Ny_f - 1
    dt_f = 0.7 * matrix_free_gershgorin_bounds(m_f)["dt_limit"]
    _, h_fg, e_fg, _ = ex_fg.run(dt_f, 60, 2, record_energy=True)
    _, h_fc, e_fc, _ = ex_fc.run(dt_f, 60, 2, record_energy=True)
    peak = max(float(np.max(np.abs(h_fc[0]))), 1e-20)
    assert peak > 0.0
    np.testing.assert_allclose(h_fg[0], h_fc[0], rtol=1e-12, atol=1e-12 * peak)
    epeak = max(float(np.max(np.abs(e_fc))), 1e-30)
    np.testing.assert_allclose(e_fg, e_fc, rtol=1e-12, atol=1e-12 * epeak)


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_central_diff_graphs_strides_flush_observables_and_cli(tmp_path, monkeypatch):
    import wavesimfem.matrix_free.cuda as mf_cuda
    from wavesimfem.config import dump_config
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCPUExecutor, MatrixFreeCUDAExecutor

    dev = select_device("cuda")

    # 1. All 4 observables, even/odd/large strides, tail steps, minimal runs, graph == no-graph == CPU
    for obs, sy, sreg in (
        ("displacement", 0.0005, "plate"),
        ("velocity", 0.001, "plate"),
        ("pressure", -0.0006, "water_bot"),
        ("particle_velocity", 0.0016, "oil_top"),
    ):
        cfg = _trilayer_coupled_cfg(tmp_path / obs, degree=2)
        cfg["sensor_observable"] = obs
        cfg["sensor_y"] = sy
        cfg["sensor_region"] = sreg
        m = build_matrix_free_model(cfg)
        dt = 0.7 * mf_bounds._central_diff_dt_limit(matrix_free_gershgorin_bounds(m), coupled=True)
        ex_g = MatrixFreeCUDAExecutor(m, dev, precision="double", cuda_graphs=True)
        ex_ng = MatrixFreeCUDAExecutor(m, dev, precision="double", cuda_graphs=False)
        ex_c = MatrixFreeCPUExecutor(m, precision="double")
        cases = (
            ((1, 40), (2, 40), (7, 145), (80, 160), (1, 1), (10, 5))
            if obs == "velocity"
            else ((1, 40), (7, 145))
        )
        for stride, n_steps in cases:
            tg, hg, eg, _ = ex_g.run(
                dt, n_steps, stride, integrator="central_diff", record_energy=True
            )
            tng, hng, eng, _ = ex_ng.run(
                dt, n_steps, stride, integrator="central_diff", record_energy=True
            )
            _, hc, ec, _ = ex_c.run(
                dt, n_steps, stride, integrator="central_diff", record_energy=True
            )
            np.testing.assert_array_equal(tg, tng)
            for a, b, c in zip(hg, hng, hc, strict=True):
                peak = max(float(np.max(np.abs(c))), 1e-20)
                np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-13 * peak)
                np.testing.assert_allclose(a, c, rtol=1e-12, atol=1e-12 * peak)
            epeak = max(float(np.max(np.abs(ec))), 1e-30)
            np.testing.assert_allclose(eg, eng, rtol=1e-13, atol=1e-13 * epeak)
            np.testing.assert_allclose(eg, ec, rtol=1e-12, atol=1e-12 * epeak)

    # 2. Dead-P_int skip (record_energy=False on pressure observable) matches record_energy=True bit-identically
    cfg_p = _trilayer_coupled_cfg(tmp_path / "no_pint", degree=2)
    cfg_p["sensor_observable"] = "pressure"
    cfg_p["sensor_y"] = -0.0006
    cfg_p["sensor_region"] = "water_bot"
    mp = build_matrix_free_model(cfg_p)
    dtp = 0.7 * mf_bounds._central_diff_dt_limit(matrix_free_gershgorin_bounds(mp), coupled=True)
    ex_p = MatrixFreeCUDAExecutor(mp, dev, precision="double", cuda_graphs=True)
    _, h_on, e_on, _ = ex_p.run(dtp, 60, 3, integrator="central_diff", record_energy=True)
    _, h_off, e_off, _ = ex_p.run(dtp, 60, 3, integrator="central_diff", record_energy=False)
    np.testing.assert_array_equal(h_on[0], h_off[0])
    assert float(np.max(np.abs(e_on))) > 0.0
    assert float(np.max(np.abs(e_off))) == 0.0

    # 3. Ring-buffer multi-flush (chunk_rows=1, 2, 3) with prescribed boundary pressure
    pres_cfg = _pure_fluid_prescribed_cfg(tmp_path / "pres_cd2", degree=2, observable="pressure")
    pres_cfg["sensor_y"] = 0.0025
    m_pres = build_matrix_free_model(pres_cfg)
    dt_pr = 0.75 * mf_bounds._central_diff_dt_limit(
        matrix_free_gershgorin_bounds(m_pres), coupled=True
    )
    for cr in (1, 2, 3):
        monkeypatch.setattr(mf_cuda, "HISTORY_CHUNK_BYTES", cr * (5 * 8 + 16))
        ex_pg = MatrixFreeCUDAExecutor(m_pres, dev, precision="double", cuda_graphs=True)
        ex_pc = MatrixFreeCPUExecutor(m_pres, precision="double")
        _, hpg, epg, _ = ex_pg.run(dt_pr, 91, 3, integrator="central_diff", record_energy=True)
        _, hpc, epc, _ = ex_pc.run(dt_pr, 91, 3, integrator="central_diff", record_energy=True)
        np.testing.assert_allclose(
            hpg[0], hpc[0], rtol=1e-12, atol=1e-12 * max(float(np.max(np.abs(hpc[0]))), 1e-20)
        )
        np.testing.assert_allclose(
            epg, epc, rtol=1e-12, atol=1e-12 * max(float(np.max(np.abs(epc))), 1e-30)
        )

    # 4. CLI --integrator central_diff --step-bound lanczos fast path
    cfg_path = tmp_path / "cd2_cli.yaml"
    out_dir = tmp_path / "cd2_cli_out"
    dump_config(_base_plate_cfg(out_dir, degree=2, nx=12, ny=2), cfg_path)
    code = (
        "from wavesimfem.cli import main\n"
        f"main(['-c', {str(cfg_path)!r}, '--device', 'cuda', '--integrator', 'central_diff', "
        f"'--step-bound', 'lanczos', '--no-postprocess', '--output', {str(out_dir)!r}, '-q'])\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    saved = load_config(str(out_dir / "simulation_config.yaml"))
    assert saved["runtime"]["integrator"] == "central_diff"
    assert saved["runtime"]["engine"] == "matrix_free_cuda"
    assert saved["runtime"]["cuda_graphs"] is True
    assert (out_dir / "sensor_data.npz").is_file()


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_tile_thin_parity_q1_q2_odd_even_and_physics(tmp_path):
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCPUExecutor, MatrixFreeCUDAExecutor

    dev = select_device("cuda")

    def _assert_rel_l2(a: np.ndarray, b: np.ndarray, tol: float = 1e-13) -> None:
        denom = max(float(np.linalg.norm(b)), 1e-20)
        assert float(np.linalg.norm(a - b)) / denom < tol

    # 1. Q1 & Q2 odd/even nx/ny monoclinic viscoelastic solid with sponges (RK4 + CD2 + Lanczos)
    for deg, nx, ny in ((1, 33, 5), (2, 33, 5), (2, 32, 4)):
        cfg = _base_plate_cfg(tmp_path / f"visco_q{deg}_{nx}_{ny}", degree=deg, nx=nx, ny=ny)
        cfg["structure_mode"] = "1_layer"
        cfg["single_layer"] = {
            "name": "mono_visco",
            "thickness": 0.002,
            "material_model": "viscoelastic",
            "rho": 1600.0,
            "C": [42e9, 10e9, 3.5e9, 14e9, -1.8e9, 6.5e9],
            "Cv": [60.0, 10.0, 4.0, 18.0, -2.5e0, 8.0],
        }
        m = build_matrix_free_model(cfg)
        ex_std = MatrixFreeCUDAExecutor(
            m, dev, precision="double", cuda_graphs=True, tile_thin=False
        )
        ex_thin = MatrixFreeCUDAExecutor(
            m, dev, precision="double", cuda_graphs=True, tile_thin=True
        )
        ex_cpu = MatrixFreeCPUExecutor(m, precision="double")

        b_std = matrix_free_lanczos_bounds(m, cuda_executor=ex_std)
        b_thin = matrix_free_lanczos_bounds(m, cuda_executor=ex_thin)
        assert b_thin["dt_limit"] == pytest.approx(b_std["dt_limit"], rel=1e-12)

        for integ in ("rk4", "central_diff"):
            dt_lim = (
                mf_bounds._central_diff_dt_limit(b_std, coupled=False)
                if integ == "central_diff"
                else b_std["dt_limit"]
            )
            dt = 0.7 * dt_lim
            _, h_std, _, _ = ex_std.run(dt, 45, 3, integrator=integ, record_energy=False)
            _, h_thin, _, _ = ex_thin.run(dt, 45, 3, integrator=integ, record_energy=False)
            _, h_cpu, _, _ = ex_cpu.run(dt, 45, 3, integrator=integ, record_energy=False)
            for a, b, c in zip(h_thin, h_std, h_cpu, strict=True):
                assert float(np.linalg.norm(c)) > 0.0
                _assert_rel_l2(a, b, 1e-13)
                _assert_rel_l2(a, c, 1e-12)

    # 2. Pure fluid with Dirichlet + radiation BCs (Q1 & Q2)
    for deg in (1, 2):
        cfg_f = _pure_fluid_prescribed_cfg(
            tmp_path / f"fluid_q{deg}", degree=deg, observable="pressure"
        )
        cfg_f["nx"] = 33
        cfg_f["ny_per_region"] = [5]
        m_f = build_matrix_free_model(cfg_f)
        dt_f = 0.7 * matrix_free_gershgorin_bounds(m_f)["dt_limit"]
        ex_std = MatrixFreeCUDAExecutor(
            m_f, dev, precision="double", cuda_graphs=True, tile_thin=False
        )
        ex_thin = MatrixFreeCUDAExecutor(
            m_f, dev, precision="double", cuda_graphs=True, tile_thin=True
        )
        _, h_s, e_s, _ = ex_std.run(dt_f, 40, 2, record_energy=True)
        _, h_t, e_t, _ = ex_thin.run(dt_f, 40, 2, record_energy=True)
        _assert_rel_l2(h_t[0], h_s[0], 1e-13)
        _assert_rel_l2(e_t, e_s, 1e-13)

    # 3. Coupled trilayer with mixed independent tiles (solid=thin, fluid=std) and (thin, thin)
    cfg_c = _trilayer_coupled_cfg(tmp_path / "coupled_mixed", degree=2)
    cfg_c["nx"] = 33
    cfg_c["ny_per_region"] = [5, 3, 5]
    m_c = build_matrix_free_model(cfg_c)
    dt_c = 0.7 * matrix_free_gershgorin_bounds(m_c)["dt_limit"]
    ex_00 = MatrixFreeCUDAExecutor(
        m_c, dev, precision="double", cuda_graphs=True, tile_thin=(False, False)
    )
    ex_10 = MatrixFreeCUDAExecutor(
        m_c, dev, precision="double", cuda_graphs=True, tile_thin=(True, False)
    )
    ex_11 = MatrixFreeCUDAExecutor(
        m_c, dev, precision="double", cuda_graphs=True, tile_thin=(True, True)
    )
    assert ex_10._tile_thin_s is True and ex_10._tile_thin_f is False
    _, h00, e00, _ = ex_00.run(dt_c, 42, 3, record_energy=True)
    for ex_x in (ex_10, ex_11):
        _, hx, ex_e, _ = ex_x.run(dt_c, 42, 3, record_energy=True)
        for a, b in zip(hx, h00, strict=True):
            _assert_rel_l2(a, b, 1e-13)
        _assert_rel_l2(ex_e, e00, 1e-13)


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_zero_steps_and_batched_invalid_integrator(tmp_path):
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import BatchedMatrixFreeCUDAExecutor, MatrixFreeCUDAExecutor

    dev = select_device("cuda")
    cfg = parse_and_resolve_config(
        custom_cfg=_base_plate_cfg(tmp_path / "zstep", degree=2, nx=12, ny=2)
    )
    m = build_matrix_free_model(cfg)
    ex = MatrixFreeCUDAExecutor(m, dev, precision="double")
    for integ in ("rk4", "central_diff"):
        t, h, fe, ls = ex.run(1e-8, 0, 1, integrator=integ)
        assert len(t) == 1 and ls == 0.0 and fe.shape == (1, 2)
        assert all(arr.shape == (1, len(m.sensor_x)) and np.all(arr == 0.0) for arr in h)

    bex = BatchedMatrixFreeCUDAExecutor([m, m], dev, precision="double")
    for integ in ("rk4", "central_diff"):
        t, hl, fel, ls = bex.run(1e-8, 0, 1, integrator=integ)
        assert len(t) == 1 and ls == 0.0 and len(hl) == 2 and len(fel) == 2
    with pytest.raises(ValueError, match="Unknown integrator"):
        bex.run(1e-8, 2, 1, integrator="invalid_scheme")


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_audit_regressions_has_f_dir_masked_rad_batched_validation_and_graph_recovery(
    tmp_path, monkeypatch
):
    """Live-CUDA regression suite for HAS_F_DIR, masked rad matvec, batched validation, Lanczos, and graph fallback."""
    import copy

    import cupy as cp

    import wavesimfem.matrix_free.kernels as mf_kern
    from wavesimfem.config import load_config
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import (
        BatchedMatrixFreeCUDAExecutor,
        MatrixFreeCUDAExecutor,
        _batched_lanczos_max_eig,
        run_batched_sweep,
    )

    dev = select_device("cuda")

    # 1. HAS_F_DIR must be False on pure-rigid/radiation fluid (previously ~int8(1) == -2 made it always True)
    cfg_rad = parse_and_resolve_config(
        custom_cfg={
            **_pure_fluid_prescribed_cfg(tmp_path / "rad_nodir", degree=2),
            "source_kind": "acoustic_volume",
            "source_boundary": "auto",
            "source_region": "water",
            "acoustic_boundaries": {
                "left": "rigid",
                "right": "rigid",
                "top": "radiation",
                "bottom": "radiation",
            },
        }
    )
    m_rad = build_matrix_free_model(cfg_rad)
    assert np.all(m_rad.free_p_mask == 1)
    seen_has_f_dir: list[bool] = []
    orig_compile = mf_kern.compile_cuda_module

    def _spy_compile(*a, **kw):
        seen_has_f_dir.append(bool(kw.get("has_f_dir", True)))
        return orig_compile(*a, **kw)

    monkeypatch.setattr(mf_kern, "compile_cuda_module", _spy_compile)
    ex_rad = MatrixFreeCUDAExecutor(m_rad, dev, precision="double")
    assert ex_rad._mod_f is not None
    assert seen_has_f_dir == [False]
    monkeypatch.setattr(mf_kern, "compile_cuda_module", orig_compile)
    # Verify exact parity with CPU reference on radiation-only fluid with HAS_F_DIR=0
    res_gpu_rad = solve_matrix_free(m_rad, device=dev, quiet=True)
    res_cpu_rad = solve_matrix_free(m_rad, device="cpu", quiet=True)
    p_gpu = res_gpu_rad.histories["sensor_data_pressure"]
    p_cpu = res_cpu_rad.histories["sensor_data_pressure"]
    assert float(np.linalg.norm(p_gpu - p_cpu) / np.linalg.norm(p_cpu)) < 1e-13

    # 2. Masked horizontal radiation in fluid_scaled_matvec (mode==1) with non-zero Dirichlet garbage
    cfg_dir = parse_and_resolve_config(
        custom_cfg={
            **_pure_fluid_prescribed_cfg(tmp_path / "rad_dir", degree=2),
            "source_kind": "acoustic_volume",
            "source_boundary": "auto",
            "source_region": "water",
            "acoustic_boundaries": {
                "left": "pressure_release",
                "right": "rigid",
                "top": "radiation",
                "bottom": "rigid",
            },
        }
    )
    m_dir = build_matrix_free_model(cfg_dir)
    assert np.any(m_dir.free_p_mask == 0)
    ex_dir = MatrixFreeCUDAExecutor(m_dir, dev, precision="double")
    rng = np.random.default_rng(77)
    x_clean = rng.standard_normal((m_dir.Ny_f, m_dir.Nx)) * m_dir.free_p_mask.astype(np.float64)
    x_dirty = x_clean.copy()
    x_dirty[m_dir.free_p_mask == 0] = 1e6  # huge non-zero values on constrained nodes
    y_clean = cp.asnumpy(ex_dir._scaled_fluid_matvec(cp.asarray(x_clean.ravel()), mode=1))
    y_dirty = cp.asnumpy(ex_dir._scaled_fluid_matvec(cp.asarray(x_dirty.ravel()), mode=1))
    assert np.max(np.abs(y_clean - y_dirty)) < 1e-14

    # 3. BatchedMatrixFreeCUDAExecutor rejects mismatched topology/observable and invalid precision
    m_plate_a = build_matrix_free_model(
        parse_and_resolve_config(custom_cfg=_base_plate_cfg(tmp_path / "ba", degree=2, nx=12, ny=2))
    )
    m_plate_b = build_matrix_free_model(
        parse_and_resolve_config(custom_cfg=_base_plate_cfg(tmp_path / "bb", degree=2, nx=14, ny=2))
    )
    with pytest.raises(ValueError, match="does not share topology"):
        BatchedMatrixFreeCUDAExecutor([m_plate_a, m_plate_b], dev, precision="double")
    with pytest.raises(ValueError, match="precision must be 'double' or 'single'"):
        BatchedMatrixFreeCUDAExecutor([m_plate_a, m_plate_a], dev, precision="bfloat16")

    # 4. _batched_lanczos_max_eig with zero-cap lane + tiny-eigenvalue lane (no Inf/NaN overflow)
    diag_small = cp.linspace(1e-7, 1e-6, 32, dtype=cp.float64)
    diag_big = cp.linspace(1e2, 1e4, 32, dtype=cp.float64)
    diag_batch = cp.stack([cp.zeros(32, dtype=cp.float64), diag_small, diag_big], axis=0)
    v0_b = cp.asarray(rng.standard_normal((3, 32)), dtype=cp.float64)
    ests = _batched_lanczos_max_eig(
        lambda x: diag_batch * x,
        v0_b,
        cp,
        [0.0, 2e-6, 2e4],
    )
    assert ests[0] == 0.0
    assert 0.999e-6 <= ests[1] <= 1.02e-6
    assert 0.999e4 <= ests[2] <= 1.02e4

    # 5. CUDA Graph capture failure recovery leaves stream usable and matches non-graph exactly
    ex_rec = MatrixFreeCUDAExecutor(m_plate_a, dev, precision="double", cuda_graphs=True)
    ex_ref = MatrixFreeCUDAExecutor(m_plate_a, dev, precision="double", cuda_graphs=False)
    dt_test = 1e-8
    _, h_ref, _, _ = ex_ref.run(dt_test, 10, 2, integrator="rk4")

    class _TrackedCaptureStream:
        def __init__(self, inner):
            self._inner = inner
            self._in_cap = False
            self._end_calls = 0

        def __enter__(self):
            return self._inner.__enter__()

        def __exit__(self, *a):
            return self._inner.__exit__(*a)

        def begin_capture(self):
            self._inner.begin_capture()
            self._in_cap = True

        def end_capture(self):
            self._end_calls += 1
            self._in_cap = False
            return self._inner.end_capture()

        def synchronize(self):
            return self._inner.synchronize()

        def __getattr__(self, name):
            return getattr(self._inner, name)

    raw_stream = cp.cuda.Stream(non_blocking=True)
    wrapped_stream = _TrackedCaptureStream(raw_stream)
    orig_bump = ex_rec._k_bump_all
    failed_once = {"flag": False}

    def _fail_mid_capture(*a, **kw):
        if wrapped_stream._in_cap and not failed_once["flag"]:
            failed_once["flag"] = True
            raise RuntimeError("injected mid-capture kernel launch failure")
        return orig_bump(*a, **kw)

    ex_rec._k_bump_all = _fail_mid_capture
    try:
        _, h_rec, _, _ = ex_rec.run(dt_test, 10, 2, integrator="rk4", stream=wrapped_stream)
    finally:
        ex_rec._k_bump_all = orig_bump
    assert failed_once["flag"] is True
    assert ex_rec.used_cuda_graphs is False
    assert wrapped_stream._in_cap is False
    assert wrapped_stream._end_calls >= 1
    assert float(np.linalg.norm(h_rec[1] - h_ref[1]) / max(np.linalg.norm(h_ref[1]), 1e-30)) < 1e-14

    # 6. run_batched_sweep on GPU with raw sectioned YAML dicts executes concurrently
    raw_yaml = load_config("configs/01_plate_aluminum_lamb.yaml")
    raw_yaml["mesh"]["nx"] = 24
    raw_yaml["mesh"]["ny_per_region"] = [2]
    raw_yaml["solver"]["duration"] = 2.0e-6
    raw_yaml["sensors"]["n_sensors"] = 4
    raw_yaml["output"]["output_dir"] = str(tmp_path / "gpu_sect")
    y_cfgs = []
    for f0 in (0.9e6, 1.0e6, 1.1e6):
        c = copy.deepcopy(raw_yaml)
        c["excitation"]["f_center"] = f0
        y_cfgs.append(c)
    res_gpu_sect = run_batched_sweep(
        y_cfgs,
        device=dev,
        precision="double",
        integrator="rk4",
        step_bound="lanczos",
        batch_size="auto",
    )
    assert len(res_gpu_sect) == 3
    assert all(r.runtime["batched"] is True and r.runtime["batch_size"] == 3 for r in res_gpu_sect)


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_vtk_exact_cadence_cd2_velocity_sync_and_odd_stride_small_ring(tmp_path, monkeypatch):
    import wavesimfem.matrix_free.cuda as mf_cuda
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCPUExecutor, MatrixFreeCUDAExecutor

    dev = select_device("cuda")
    cfg = parse_and_resolve_config(
        custom_cfg=_base_plate_cfg(tmp_path / "vtk_gpu", degree=2, nx=12, ny=2)
    )
    m = build_matrix_free_model(cfg)
    dt = 0.5 * mf_bounds._central_diff_dt_limit(matrix_free_gershgorin_bounds(m), coupled=False)

    class _Recorder:
        def __init__(self) -> None:
            self.frames: list[tuple[int, np.ndarray, np.ndarray]] = []

        def write_step(self, step, _time, *, u1=None, u2=None, v1=None, v2=None, p=None):
            self.frames.append(
                (
                    int(step),
                    np.asarray(u2, dtype=np.float64).copy(),
                    np.asarray(v2, dtype=np.float64).copy(),
                )
            )

    ex_cpu = MatrixFreeCPUExecutor(m, precision="double")
    ex_gpu = MatrixFreeCUDAExecutor(m, dev, precision="double", cuda_graphs=True)

    # 1. Exact VTK cadence when save_every=5 is not divisible by stride=3 (both RK4 and CD2)
    for integ in ("rk4", "central_diff"):
        rc, rg = _Recorder(), _Recorder()
        ex_cpu.run(dt, 12, 3, integrator=integ, vtk_writer=rc, save_every=5)
        ex_gpu.run(dt, 12, 3, integrator=integ, vtk_writer=rg, save_every=5)
        assert [f[0] for f in rg.frames] == [0, 5, 10, 12]
        assert [f[0] for f in rg.frames] == [f[0] for f in rc.frames]
        for (_, uc, vc), (_, ug, vg) in zip(rc.frames, rg.frames, strict=True):
            np.testing.assert_allclose(
                ug, uc, rtol=1e-12, atol=1e-12 * max(float(np.max(np.abs(uc))), 1e-20)
            )
            np.testing.assert_allclose(
                vg, vc, rtol=1e-12, atol=1e-12 * max(float(np.max(np.abs(vc))), 1e-20)
            )

        # n_steps == 0 still writes step 0 VTK snapshot on GPU
        rz = _Recorder()
        ex_gpu.run(dt, 0, 1, integrator=integ, vtk_writer=rz, save_every=1)
        assert [f[0] for f in rz.frames] == [0]

    # 2. CD2 odd stride=1 + chunk_rows==2 ring deadlock fixed: graphs launch and match CPU
    ncomp = 2
    n_sens = len(m.sensor_x)
    monkeypatch.setattr(mf_cuda, "HISTORY_CHUNK_BYTES", 2 * ncomp * n_sens * 8)
    ex_ring = MatrixFreeCUDAExecutor(m, dev, precision="double", cuda_graphs=True)
    _, h_gpu, _, _ = ex_ring.run(dt, 10, 1, integrator="central_diff")
    _, h_cpu, _, _ = ex_cpu.run(dt, 10, 1, integrator="central_diff")
    assert ex_ring.used_cuda_graphs is True
    for a, b in zip(h_gpu, h_cpu, strict=True):
        np.testing.assert_allclose(
            a, b, rtol=1e-12, atol=1e-12 * max(float(np.max(np.abs(b))), 1e-20)
        )


def test_cu2_64bit_kernel_source_and_batched_bounds_guards():
    """CU2-F002/CU2-F004/CU2-F006 (CPU): verify 64-bit offsets, deterministic 2-pass energy kernels, and GLL collar masking."""
    import inspect

    from wavesimfem.matrix_free import batched as mf_batched
    from wavesimfem.matrix_free.kernels import get_cuda_source, get_sem_gll_cuda_source

    for batched_flag in (False, True):
        src = get_cuda_source(
            2,
            "float64",
            has_f_dir=True,
            batched=batched_flag,
        )
        assert "int xsoff" not in src and "int ysoff" not in src
        assert "size_t xsoff" in src and "size_t ysoff" in src
        assert "(size_t)ex * (size_t)(P1 * P1)" in src
        assert "(size_t)ey * (size_t)(P1 * P1)" in src
        assert "fluid_energy_reduce_kernel" in src
        # Cross-block atomicAdd removed from fluid_energy_cells_kernel
        e_start = src.index("fluid_energy_cells_kernel")
        e_end = src.index("fluid_energy_reduce_kernel")
        assert "atomicAdd" not in src[e_start:e_end]

    gll_src = get_sem_gll_cuda_source(4, "float64")
    assert "(size_t)d_step[0]" in gll_src
    assert "(size_t)ey * 6ULL" in gll_src
    assert "2ULL * (size_t)n_sensors" in gll_src
    assert "fluid_energy_reduce_kernel" in gll_src
    ge_start = gll_src.index("sem_gll_fluid_energy_kernel")
    ge_end = gll_src.index("fluid_energy_reduce_kernel")
    assert "atomicAdd" not in gll_src[ge_start:ge_end]
    # Explicit collar_k_out zeroing in !free_mask[idx] branch of sem_gll_rk4_fluid_update
    rk4_f_start = gll_src.index("sem_gll_rk4_fluid_update")
    rk4_f_end = gll_src.index("sem_gll_cd2_solid_update")
    rk4_f_body = gll_src[rk4_f_start:rk4_f_end]
    f_dir_start = rk4_f_body.index("if (!free_mask[idx])")
    f_dir_end = rk4_f_body.index("#endif", f_dir_start)
    assert (
        "collar_k_out[((size_t)stage_idx * 2ULL + 0ULL) * ck_stride + ck_idx] = (REAL)0.0;"
        in (rk4_f_body[f_dir_start:f_dir_end])
    )
    assert (
        "collar_k_out[((size_t)stage_idx * 2ULL + 1ULL) * ck_stride + ck_idx] = (REAL)0.0;"
        in (rk4_f_body[f_dir_start:f_dir_end])
    )

    # BatchedMatrixFreeCUDAExecutor.__init__ invokes check_grid_index_bounds
    init_src = inspect.getsource(mf_batched.BatchedMatrixFreeCUDAExecutor.__init__)
    assert "check_grid_index_bounds(" in init_src


def test_cuda_to_device_checked_nan_raises_non_finite_state_error():
    """FAULT-F004 (CPU): _to_device_checked raises NonFiniteStateError on NaN/Inf and ValueError on FP32 overflow."""
    from wavesimfem.errors import NonFiniteStateError
    from wavesimfem.matrix_free._cuda.common import _to_device_checked

    class _FakeCp:
        @staticmethod
        def asarray(arr, dtype=None):
            return np.asarray(arr, dtype=dtype)

    with pytest.raises(NonFiniteStateError, match="non-finite"):
        _to_device_checked(
            _FakeCp(), np.array([1.0, np.nan]), np.dtype(np.float32), "single", label="u_nan"
        )

    with pytest.raises(NonFiniteStateError, match="non-finite"):
        _to_device_checked(
            _FakeCp(), np.array([1.0, np.inf]), np.dtype(np.float64), "double", label="u_inf"
        )

    with pytest.raises(ValueError, match="exceeds requested floating-point precision"):
        _to_device_checked(
            _FakeCp(),
            np.array([1e300], dtype=np.float64),
            np.dtype(np.float32),
            "single",
            label="u_big",
        )

    ok = _to_device_checked(
        _FakeCp(), np.array([1.5, -2.5]), np.dtype(np.float32), "single", label="u_ok"
    )
    assert ok.dtype == np.dtype(np.float32)
    np.testing.assert_allclose(ok, [1.5, -2.5])


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_quiet_mode_finite_check_cadence_matches_logged_mode(tmp_path, monkeypatch):
    """CU2-F003: quiet mode (log_func=None) must advance next_report identically to logged mode."""
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import MatrixFreeCUDAExecutor
    from wavesimfem.matrix_free._cuda import central_diff as cuda_cd
    from wavesimfem.matrix_free._cuda import exact as cuda_exact
    from wavesimfem.matrix_free._cuda import rkl2 as cuda_rkl2

    dev = select_device("cuda")
    m = build_matrix_free_model(_base_plate_cfg(tmp_path / "quiet_cad", degree=2, nx=12, ny=2))
    dt = 0.6 * mf_bounds._central_diff_dt_limit(matrix_free_gershgorin_bounds(m), coupled=False)
    ex = MatrixFreeCUDAExecutor(m, dev, precision="double", cuda_graphs=False)

    for integ, mod in (
        ("rk4", cuda_exact),
        ("central_diff", cuda_cd),
        ("rkl2_split", cuda_rkl2),
    ):
        counts: dict[str, int] = {"logged": 0, "quiet": 0}
        orig_check = mod.check_arrays_finite_gpu

        for label, log_fn in (("logged", lambda _msg: None), ("quiet", None)):

            def _spy(*a, _counts=counts, _label=label, _orig=orig_check, **kw):
                _counts[_label] += 1
                return _orig(*a, **kw)

            monkeypatch.setattr(mod, "check_arrays_finite_gpu", _spy)
            ex.run(
                dt, 60, 2, integrator=integ, report_every=20, log_func=log_fn, record_energy=False
            )
            monkeypatch.setattr(mod, "check_arrays_finite_gpu", orig_check)

        assert counts["quiet"] == counts["logged"], (
            f"{integ}: quiet mode called check_arrays_finite_gpu {counts['quiet']} times "
            f"vs {counts['logged']} times when logged"
        )
        assert counts["quiet"] <= 6


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_fluid_energy_two_pass_bit_exact_determinism(tmp_path):
    """CU2-F004: 2-pass deterministic energy reduction produces bit-identical fluid_energy on exact, GLL, and batched CUDA."""
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import (
        BatchedMatrixFreeCUDAExecutor,
        MatrixFreeCPUExecutor,
        MatrixFreeCUDAExecutor,
    )

    dev = select_device("cuda")

    # 1. Exact-GL coupled single GPU: bit-identical across repeated runs and matches CPU
    m_ex = build_matrix_free_model(_trilayer_coupled_cfg(tmp_path / "det_ex", degree=2))
    dt_ex = 0.7 * matrix_free_gershgorin_bounds(m_ex)["dt_limit"]
    ex_cpu = MatrixFreeCPUExecutor(m_ex, precision="double")
    _, _, e_cpu, _ = ex_cpu.run(dt_ex, 40, 2, record_energy=True)
    ex_g1 = MatrixFreeCUDAExecutor(m_ex, dev, precision="double", cuda_graphs=True)
    ex_g2 = MatrixFreeCUDAExecutor(m_ex, dev, precision="double", cuda_graphs=True)
    _, _, e_g1, _ = ex_g1.run(dt_ex, 40, 2, record_energy=True)
    _, _, e_g2, _ = ex_g2.run(dt_ex, 40, 2, record_energy=True)
    assert float(np.max(np.abs(e_g1))) > 0.0
    np.testing.assert_array_equal(e_g1, e_g2)
    epeak = max(float(np.max(np.abs(e_cpu))), 1e-30)
    np.testing.assert_allclose(e_g1, e_cpu, rtol=1e-12, atol=1e-12 * epeak)

    # 2. GLL coupled single GPU: bit-identical across repeated runs and matches CPU
    cfg_gll = _trilayer_coupled_cfg(tmp_path / "det_gll", degree=3)
    cfg_gll["quadrature"] = "gll"
    m_gll = build_matrix_free_model(cfg_gll)
    dt_gll = 0.7 * matrix_free_gershgorin_bounds(m_gll)["dt_limit"]
    _, _, eg_cpu, _ = MatrixFreeCPUExecutor(m_gll, precision="double").run(
        dt_gll, 30, 2, record_energy=True
    )
    _, _, eg_1, _ = MatrixFreeCUDAExecutor(m_gll, dev, precision="double", cuda_graphs=True).run(
        dt_gll, 30, 2, record_energy=True
    )
    _, _, eg_2, _ = MatrixFreeCUDAExecutor(m_gll, dev, precision="double", cuda_graphs=True).run(
        dt_gll, 30, 2, record_energy=True
    )
    assert float(np.max(np.abs(eg_1))) > 0.0
    np.testing.assert_array_equal(eg_1, eg_2)
    egpeak = max(float(np.max(np.abs(eg_cpu))), 1e-30)
    np.testing.assert_allclose(eg_1, eg_cpu, rtol=1e-12, atol=1e-12 * egpeak)

    # 3. Batched coupled GPU (B=3): bit-identical across repeated runs and matches single GPU
    bex1 = BatchedMatrixFreeCUDAExecutor([m_ex, m_ex, m_ex], dev, precision="double")
    bex2 = BatchedMatrixFreeCUDAExecutor([m_ex, m_ex, m_ex], dev, precision="double")
    _, _, eb1, _ = bex1.run(dt_ex, 40, 2, record_energy=True)
    _, _, eb2, _ = bex2.run(dt_ex, 40, 2, record_energy=True)
    for idx in range(3):
        np.testing.assert_array_equal(eb1[idx], eb2[idx])
        np.testing.assert_array_equal(eb1[idx], e_g1)


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_2d_vtk_finite_guard_cd2_single_step_report_every_zero_and_batched_fp32_overflow(
    tmp_path,
):
    """Live-CUDA regressions: VTK finite guard, CD2 n_steps=1 finite check, report_every=0, batched FP32 overflow."""
    import warnings

    import cupy as cp

    from wavesimfem.device import select_device
    from wavesimfem.errors import NonFiniteStateError
    from wavesimfem.lts import build_slab_lts_partition
    from wavesimfem.matrix_free import (
        BatchedMatrixFreeCUDAExecutor,
        MatrixFreeCUDAExecutor,
    )

    dev = select_device("cuda")
    m = build_matrix_free_model(_base_plate_cfg(tmp_path / "cu_guard", degree=2, nx=10, ny=2))
    dt_ok = 0.25 * matrix_free_gershgorin_bounds(m)["dt_limit"]
    ex = MatrixFreeCUDAExecutor(m, dev, precision="double", cuda_graphs=False)

    class _SpyVTK:
        def __init__(self) -> None:
            self.steps: list[int] = []

        def write_step(self, step_idx: int, _t_now: float, **kw) -> None:
            for arr in kw.values():
                if arr is not None:
                    assert np.isfinite(arr).all(), (
                        f"Non-finite array reached VTK at step {step_idx}"
                    )
            self.steps.append(int(step_idx))

    # 1. All 2D CUDA runners abort with NonFiniteStateError before VTK writer sees NaN/Inf
    for integ in ("rk4", "central_diff", "rkl2_split"):
        spy = _SpyVTK()
        extra = {"s_solid": 3} if integ == "rkl2_split" else {}
        with (
            np.errstate(over="ignore", invalid="ignore"),
            pytest.raises(NonFiniteStateError, match="before VTK snapshot"),
        ):
            ex.run(
                1.0e100,
                4,
                2,
                integrator=integ,
                vtk_writer=spy,
                save_every=1,
                report_every=10,
                **extra,
            )
        assert 0 in spy.steps and len(spy.steps) < 5

    # Also verify slab LTS CUDA VTK finite guard (thick water halfspaces guarantee a partition)
    cfg_lts = _trilayer_coupled_cfg(tmp_path / "cu_lts_vtk", degree=1)
    cfg_lts["ny_per_region"] = [14, 2, 14]
    cfg_lts["bottom_halfspace"] = {
        **cfg_lts["bottom_halfspace"],
        "thickness": 0.02,
        "absorb_depth": 0.005,
    }
    cfg_lts["top_halfspace"] = {
        **cfg_lts["top_halfspace"],
        "thickness": 0.02,
        "absorb_depth": 0.005,
    }
    m_tri = build_matrix_free_model(cfg_lts)
    b_tri = matrix_free_gershgorin_bounds(m_tri)
    part = build_slab_lts_partition(m_tri, b_tri, subcycling=2)
    assert part is not None
    ex_tri = MatrixFreeCUDAExecutor(m_tri, dev, precision="double", cuda_graphs=False)
    spy_lts = _SpyVTK()
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(NonFiniteStateError, match="before VTK snapshot"),
    ):
        ex_tri.run_lts(1.0e100, 4, 2, part, vtk_writer=spy_lts, save_every=1, report_every=10)
    assert 0 in spy_lts.steps and len(spy_lts.steps) < 5

    # 2. CD2 n_steps=1, stride>1 must still run _check_finite (single + batched; dt^2 overflows fp64 on step 0)
    with pytest.raises(NonFiniteStateError):
        ex.run(1.0e200, 1, 2, integrator="central_diff")
    bex = BatchedMatrixFreeCUDAExecutor([m, m], dev, precision="double", cuda_graphs=False)
    with pytest.raises(NonFiniteStateError):
        bex.run(1.0e200, 1, 2, integrator="central_diff")

    # 3. report_every=0 must not hang in an infinite loop on any 2D CUDA runner
    for integ in ("rk4", "central_diff", "rkl2_split"):
        t, h, _, _ = ex.run(dt_ok, 2, 1, integrator=integ, report_every=0)
        assert len(t) == 3 and all(np.isfinite(arr).all() for arr in h)

    # 4. Batched _stack_opt float64->float32 overflow raises ValueError without RuntimeWarning
    bex_f32 = BatchedMatrixFreeCUDAExecutor([m, m], dev, precision="single", cuda_graphs=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="exceeds requested floating-point precision"):
            bex_f32._stack_opt(
                cp, [np.array([1e300], dtype=np.float64), None], (1,), dtype=np.dtype(np.float32)
            )
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    # 5. CUDA RKL2 with s_fluid=0 on damped fluid + nonzero initial_p must not inject phantom +d_H0
    for quad in ("exact", "gll"):
        cfg_fd = _pure_fluid_prescribed_cfg(tmp_path / f"cu_rkl2_h0_{quad}", degree=2)
        cfg_fd.pop("source_boundary", None)
        cfg_fd["quadrature"] = quad
        cfg_fd["absorb_length"] = 0.0
        cfg_fd["source_kind"] = "acoustic_volume"
        cfg_fd["source_region"] = "water"
        cfg_fd["source_amplitude"] = 0.0
        cfg_fd["acoustic_boundaries"] = {
            "top": "radiation",
            "bottom": "radiation",
            "left": "radiation",
            "right": "radiation",
        }
        m_fd = build_matrix_free_model(cfg_fd)
        assert m_fd.fluid_has_damping
        cfg_fu = {
            **cfg_fd,
            "output_dir": str(tmp_path / f"cu_rkl2_h0_undamp_{quad}"),
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": "rigid",
                "left": "rigid",
                "right": "rigid",
            },
        }
        m_fu = build_matrix_free_model(cfg_fu)
        assert not m_fu.fluid_has_damping

        dt_fd = 0.5 * matrix_free_gershgorin_bounds(m_fd)["dt_limit"]
        p_const = np.ones((m_fd.Ny_f, m_fd.Nx), dtype=np.float64)
        ex_fd = MatrixFreeCUDAExecutor(m_fd, dev, precision="double", cuda_graphs=True)
        ex_fu = MatrixFreeCUDAExecutor(m_fu, dev, precision="double", cuda_graphs=True)

        _, hc_gpu, _, _ = ex_fd.run(
            dt_fd, 30, 1, integrator="rkl2_split", s_fluid=0, initial_p=p_const
        )
        np.testing.assert_allclose(hc_gpu[0], 1.0, rtol=1e-13, atol=1e-13)

        yy, xx = np.meshgrid(
            np.linspace(0.0, 1.0, m_fd.Ny_f),
            np.linspace(0.0, 1.0, m_fd.Nx),
            indexing="ij",
        )
        p_var = 1.0 + 0.5 * np.cos(np.pi * xx) * np.cos(np.pi * yy)
        _, hv_gpu, _, _ = ex_fd.run(
            dt_fd, 25, 1, integrator="rkl2_split", s_fluid=0, initial_p=p_var
        )
        _, hv_ref, _, _ = ex_fu.run(
            dt_fd, 25, 1, integrator="rkl2_split", s_fluid=0, initial_p=p_var
        )
        np.testing.assert_allclose(hv_gpu[0], hv_ref[0], rtol=1e-13, atol=1e-13)


@pytest.mark.gpu
@pytest.mark.skipif(
    not is_cupy_available(), reason="CuPy CUDA GPU required for live GPU verification"
)
def test_cuda_scaled_matvecs_enter_device_context_and_match_cpu_exact_and_gll(tmp_path):
    """scaled_solid_matvec and scaled_fluid_matvec enter device_context() and match CPU on exact & GLL."""
    import contextlib

    import cupy as cp

    from wavesimfem.device import select_device
    from wavesimfem.matrix_free import (
        MatrixFreeCUDAExecutor,
        _apply_fluid_phys_op,
        _apply_solid_phys_op,
    )

    dev = select_device("cuda")
    rng = np.random.default_rng(2027)
    for deg, quad in ((2, "exact"), (3, "gll")):
        cfg = _trilayer_coupled_cfg(tmp_path / f"mv_{quad}", degree=deg)
        cfg["quadrature"] = quad
        cfg["nx"] = 4
        cfg["ny_per_region"] = [2, 2, 2]
        m = build_matrix_free_model(cfg)
        ex = MatrixFreeCUDAExecutor(m, dev, precision="double")

        ctx_entries = 0
        orig_ctx = ex.device_context

        @contextlib.contextmanager
        def _counted_ctx(_orig=orig_ctx):
            nonlocal ctx_entries
            ctx_entries += 1
            with _orig():
                yield

        ex.device_context = _counted_ctx  # type: ignore[method-assign]
        inv_s = m.inv_sqrt_wy_s[:, None] * m.inv_sqrt_wx[None, :]
        inv_p = m.inv_sqrt_wy_p[:, None] * m.inv_sqrt_wx[None, :]
        u1 = rng.standard_normal((m.Ny_s, m.Nx))
        u2 = rng.standard_normal((m.Ny_s, m.Nx))
        p = rng.standard_normal((m.Ny_f, m.Nx)) * m.free_p_mask

        for mode in (0, 1):
            r1, r2 = _apply_solid_phys_op(
                m, u1 * inv_s, u2 * inv_s, include_k=(mode == 0), include_d=(mode == 1)
            )
            ys_ref = np.concatenate([(r1 * inv_s).ravel(), (r2 * inv_s).ravel()])
            ys_gpu = cp.asnumpy(
                ex._scaled_solid_matvec(
                    cp.asarray(np.concatenate([u1.ravel(), u2.ravel()])), mode=mode
                )
            )
            np.testing.assert_allclose(
                ys_gpu, ys_ref, rtol=1e-12, atol=1e-12 * max(float(np.linalg.norm(ys_ref)), 1e-20)
            )

            rp = _apply_fluid_phys_op(m, p * inv_p, include_k=(mode == 0), include_d=(mode == 1))
            yp_ref = ((rp * m.free_p_mask) * inv_p).ravel()
            yp_gpu = cp.asnumpy(ex._scaled_fluid_matvec(cp.asarray(p.ravel()), mode=mode))
            np.testing.assert_allclose(
                yp_gpu, yp_ref, rtol=1e-12, atol=1e-12 * max(float(np.linalg.norm(yp_ref)), 1e-20)
            )
        assert ctx_entries == 4
