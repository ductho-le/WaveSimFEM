"""Matrix-free benchmark script export, plotting, and audit-hardening tests."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from wavesimfem import (
    parse_and_resolve_config,
)

from ._helpers import _base_plate_cfg


def test_benchmark_matrix_free_plot_only_and_exports(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    tool_path = Path(__file__).resolve().parents[2] / "tools" / "benchmark_matrix_free.py"
    spec = importlib.util.spec_from_file_location("benchmark_matrix_free", tool_path)
    assert spec is not None and spec.loader is not None
    bmf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bmf
    try:
        spec.loader.exec_module(bmf)
    finally:
        sys.modules.pop(spec.name, None)

    # Synthetic multi-case dataset verifying CSV, Markdown tables, and all 4 figures on CPU-only hosts
    def _rec(case: str, mode: str, ndofs: int, steps: int, setup: float, loop: float, vram: float):
        window_s = 1.0e-5
        return {
            "case": case,
            "mode": mode,
            "cold_setup_s": setup * 1.1,
            "window_duration": window_s,
            "warm": {
                "ndofs": ndofs,
                "n_steps": steps,
                "dt": window_s / steps,
                "setup_s": setup,
                "loop_s": loop,
                "wall_s": setup + loop,
                "ms_per_step": 1000.0 * loop / steps,
                "steps_per_s": steps / loop,
                "pool_vram_mb": vram,
                "dev_vram_mb": vram + 12.0,
                "cuda_graphs": mode.startswith(("mf_", "cd2_")),
            },
        }

    payload = {
        "schema_version": 1,
        "metadata": {
            "gpu_name": "Synthetic GPU",
            "compute_capability": "8.6",
            "vram_gb": 8.0,
            "wavesimfem": "1.1.0",
            "cupy": "14.0",
            "cuda_runtime": "12.9",
        },
        "records": [
            _rec("01_alum_144k", "csr_cpu_fp64", 144050, 1000, 0.5, 20.0, 0.0),
            _rec("01_alum_144k", "csr_gpu_fp64", 144050, 1000, 0.5, 1.0, 80.0),
            _rec("01_alum_144k", "csr_gpu_fp32_noE", 144050, 1000, 0.5, 0.6, 55.0),
            _rec("01_alum_144k", "mf_gpu_fp64_graph", 144050, 1000, 0.02, 0.7, 25.0),
            _rec("01_alum_144k", "mf_gpu_fp64_lanczos_noE", 144050, 620, 0.04, 0.43, 25.0),
            _rec("01_alum_144k", "mf_gpu_fp32_gersh_noE", 144050, 1000, 0.02, 0.085, 20.0),
            _rec("01_alum_144k", "mf_gpu_fp32_lanczos_noE", 144050, 620, 0.04, 0.053, 20.0),
            _rec("01_alum_144k", "cd2_gpu_fp64_lanczos_noE", 144050, 880, 0.04, 0.14, 20.0),
            _rec("01_alum_144k", "cd2_gpu_fp32_gersh_noE", 144050, 1450, 0.02, 0.025, 18.0),
            _rec("01_alum_144k", "cd2_gpu_fp32_lanczos_noE", 144050, 880, 0.04, 0.015, 18.0),
            _rec("08_acoustic_686k", "csr_gpu_fp64", 685961, 1000, 6.5, 5.1, 508.0),
            _rec("08_acoustic_686k", "csr_gpu_fp32_noE", 685961, 1000, 6.0, 3.0, 170.0),
            _rec("08_acoustic_686k", "mf_gpu_fp64_graph", 685961, 1000, 0.07, 2.5, 65.0),
            _rec("08_acoustic_686k", "mf_gpu_fp64_lanczos_noE", 685961, 620, 0.20, 1.5, 79.0),
            _rec("08_acoustic_686k", "mf_gpu_fp32_gersh_noE", 685961, 1000, 0.06, 0.43, 32.0),
            _rec("08_acoustic_686k", "mf_gpu_fp32_lanczos_noE", 685961, 620, 0.18, 0.27, 56.0),
            _rec("08_acoustic_686k", "cd2_gpu_fp64_lanczos_noE", 685961, 800, 0.20, 0.46, 58.0),
            _rec("08_acoustic_686k", "cd2_gpu_fp32_gersh_noE", 685961, 1280, 0.07, 0.10, 21.0),
            _rec("08_acoustic_686k", "cd2_gpu_fp32_lanczos_noE", 685961, 800, 0.18, 0.066, 45.0),
        ],
        "accuracy": {
            "cases": [
                {
                    "case": "08_acoustic_686k",
                    "cfl": 0.8,
                    "dt_ns": 5.84,
                    "duration_us": 32.0,
                    "waveform_rel_l2": 1.2e-2,
                    "fk_rel_l2": 4.5e-3,
                },
                {
                    "case": "01_alum_144k",
                    "cfl": 0.8,
                    "dt_ns": 10.3,
                    "duration_us": 125.0,
                    "waveform_rel_l2": 9.3e-2,
                    "fk_rel_l2": 2.9e-2,
                },
            ],
            "cfl_convergence": [
                {
                    "case": "01_alum_144k",
                    "cfl": 0.8,
                    "dt_ns": 10.3,
                    "duration_us": 125.0,
                    "waveform_rel_l2": 9.3e-2,
                    "fk_rel_l2": 2.9e-2,
                },
                {
                    "case": "01_alum_144k",
                    "cfl": 0.4,
                    "dt_ns": 5.16,
                    "duration_us": 125.0,
                    "waveform_rel_l2": 2.4e-2,
                    "fk_rel_l2": 7.6e-3,
                },
                {
                    "case": "01_alum_144k",
                    "cfl": 0.2,
                    "dt_ns": 2.58,
                    "duration_us": 125.0,
                    "waveform_rel_l2": 6.5e-3,
                    "fk_rel_l2": 2.1e-3,
                },
            ],
        },
    }
    in_json = tmp_path / "synthetic.json"
    out_dir = tmp_path / "out"
    in_json.write_text(json.dumps(payload), encoding="utf-8")

    rc = bmf.main(["--plot-only", str(in_json), "--output", str(out_dir), "--formats", "png"])
    assert rc == 0
    for name in (
        "benchmark_summary.csv",
        "benchmark_tables.md",
        "fig1_speedup_vs_dofs.png",
        "fig2_vram_and_setup.png",
        "fig3_optimization_progression.png",
        "fig4_cd2_accuracy_convergence.png",
    ):
        p = out_dir / name
        assert p.is_file() and p.stat().st_size > 100
    md_text = (out_dir / "benchmark_tables.md").read_text(encoding="utf-8")
    assert (
        "Synthetic GPU" in md_text
        and "08_acoustic_686k" in md_text
        and "Empirical Order" in md_text
    )


def test_audit_hardenings_upfront_validation_hyphen_normalization_and_benchmark_signal(tmp_path):
    import importlib.util
    from pathlib import Path

    from wavesimfem import matrix_free as mf
    from wavesimfem.device import CPU_DEVICE
    from wavesimfem.materials import preflight_estimate
    from wavesimfem.solvers import _resolve_explicit_engine

    assert "BatchedMatrixFreeCUDAExecutor" in mf.__all__

    # Upfront rejection in run_matrix_free_simulation must not create output_dir
    out_q6 = tmp_path / "should_not_exist_q6"
    cfg_q6 = _base_plate_cfg(out_q6, degree=6, nx=12, ny=2)
    with pytest.raises(ValueError, match=r"1\.\.5"):
        mf.run_matrix_free_simulation(cfg_q6, device="cpu")
    assert not out_q6.exists()

    # Hyphenated engine / integrator names must normalize consistently outside parse_and_resolve_config
    raw_ok = parse_and_resolve_config(
        custom_cfg=_base_plate_cfg(tmp_path / "hyph", degree=2, nx=12, ny=2)
    )
    est = preflight_estimate({**raw_ok, "engine": "matrix-free", "integrator": "rk4"}, rank=1)
    assert est["engine_est"] == "matrix_free"
    assert (
        _resolve_explicit_engine({**raw_ok, "engine": "matrix-free"}, "explicit", CPU_DEVICE)
        == "matrix_free"
    )
    assert (
        _resolve_explicit_engine({**raw_ok, "integrator": "central-diff"}, "explicit", CPU_DEVICE)
        == "matrix_free"
    )

    # tools/benchmark_matrix_free.py:_extract_primary_signal must prefer vertical / pressure keys
    spec = importlib.util.spec_from_file_location(
        "benchmark_matrix_free_extract_test",
        Path(__file__).resolve().parents[2] / "tools" / "benchmark_matrix_free.py",
    )
    assert spec is not None and spec.loader is not None
    bmod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bmod
    try:
        spec.loader.exec_module(bmod)
    finally:
        sys.modules.pop(spec.name, None)

    class _FakeRes:
        def __init__(self, histories):
            self.histories = histories

    x_arr = np.ones((4, 3))
    y_arr = np.full((4, 3), 2.0)
    p_arr = np.full((4, 3), 3.0)
    assert np.array_equal(
        bmod._extract_primary_signal(_FakeRes({"sensor_data_x": x_arr, "sensor_data_y": y_arr})),
        y_arr,
    )
    assert np.array_equal(
        bmod._extract_primary_signal(_FakeRes({"sensor_data_vx": x_arr, "sensor_data_vy": y_arr})),
        y_arr,
    )
    assert np.array_equal(
        bmod._extract_primary_signal(_FakeRes({"sensor_data_pressure": p_arr})),
        p_arr,
    )


def test_benchmark_tool_panel_a_plots_nonzero_lanczos_bars(tmp_path):
    """PERF-F005: matched-window Lanczos modes plot non-zero Panel (a) speedups & distinguish step vs stage GDOF/s."""
    import importlib.util
    from pathlib import Path

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tool_path = Path(__file__).resolve().parents[2] / "tools" / "benchmark_matrix_free.py"
    spec = importlib.util.spec_from_file_location("benchmark_matrix_free_panel_a", tool_path)
    assert spec is not None and spec.loader is not None
    bmf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bmf
    try:
        spec.loader.exec_module(bmf)
    finally:
        sys.modules.pop(spec.name, None)

    def _rec(case: str, mode: str, ndofs: int, steps: int, setup: float, loop: float, vram: float):
        window_s = 1.0e-5
        return {
            "case": case,
            "mode": mode,
            "cold_setup_s": setup * 1.1,
            "window_duration": window_s,
            "warm": {
                "ndofs": ndofs,
                "n_steps": steps,
                "dt": window_s / steps,
                "setup_s": setup,
                "loop_s": loop,
                "wall_s": setup + loop,
                "ms_per_step": 1000.0 * loop / steps,
                "steps_per_s": steps / loop,
                "pool_vram_mb": vram,
                "dev_vram_mb": vram + 12.0,
                "cuda_graphs": mode.startswith(("mf_", "cd2_")),
            },
        }

    records = [
        _rec("01_alum_144k", "csr_gpu_fp64", 144050, 1000, 0.5, 1.0, 80.0),
        _rec("01_alum_144k", "csr_gpu_fp32_noE", 144050, 1000, 0.5, 0.6, 55.0),
        _rec("01_alum_144k", "mf_gpu_fp64_lanczos_noE", 144050, 620, 0.04, 0.43, 25.0),
        _rec("01_alum_144k", "cd2_gpu_fp64_lanczos_noE", 144050, 880, 0.04, 0.14, 20.0),
        _rec("01_alum_144k", "mf_gpu_fp32_lanczos_noE", 144050, 620, 0.04, 0.053, 20.0),
        _rec("01_alum_144k", "cd2_gpu_fp32_lanczos_noE", 144050, 880, 0.04, 0.015, 18.0),
    ]
    rows = {r["mode"]: r for r in bmf.build_summary_rows({"records": records})}
    for mkey in (
        "mf_gpu_fp64_lanczos_noE",
        "cd2_gpu_fp64_lanczos_noE",
        "mf_gpu_fp32_lanczos_noE",
        "cd2_gpu_fp32_lanczos_noE",
    ):
        assert rows[mkey]["wall_speedup_vs_csr64"] is not None
        assert rows[mkey]["wall_speedup_vs_csr64"] > 1.0

    # RK4 stage-GDOF/s is 4x step-GDOF/s, while CD2 stage-GDOF/s equals 1x step-GDOF/s
    assert rows["mf_gpu_fp64_lanczos_noE"]["stage_gdof_per_s"] == pytest.approx(
        4.0 * rows["mf_gpu_fp64_lanczos_noE"]["step_gdof_per_s"]
    )
    assert rows["cd2_gpu_fp64_lanczos_noE"]["stage_gdof_per_s"] == pytest.approx(
        rows["cd2_gpu_fp64_lanczos_noE"]["step_gdof_per_s"]
    )

    # Intercept Fig 1 axes before closing to prove Panel (a) Lanczos bars are non-zero
    captured_heights: list[float] = []
    orig_save = bmf._save_fig

    def _spy_save(fig, out_dir, stem, formats):
        ax1 = fig.axes[0]
        captured_heights.extend(float(p.get_height()) for p in ax1.patches)
        return orig_save(fig, out_dir, stem, formats)

    bmf._save_fig = _spy_save
    try:
        bmf._plot_fig1_speedup(
            bmf._index_records(records), ["01_alum_144k"], "Synthetic", tmp_path, ("png",)
        )
    finally:
        bmf._save_fig = orig_save
        plt.close("all")

    assert len(captured_heights) == 4
    assert all(h > 1.0 for h in captured_heights), (
        f"Expected non-zero Panel (a) bars, got {captured_heights}"
    )
