"""Matrix-free model, operator parity, kernel source, and spectral-bound tests."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from wavesimfem import (
    build_matrix_free_model,
    matrix_free_gershgorin_bounds,
    matrix_free_lanczos_bounds,
    parse_and_resolve_config,
    solve_matrix_free,
)
from wavesimfem.matrix_free import _apply_fluid_phys_op, _apply_solid_phys_op
from wavesimfem.matrix_free.kernels import get_cuda_source

from ._helpers import _base_plate_cfg, _pure_fluid_prescribed_cfg, _trilayer_coupled_cfg


def test_matrix_free_import_is_standalone_and_lightweight():
    code = "import sys\nimport wavesimfem.matrix_free\nassert 'matplotlib' not in sys.modules\n"
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize("dtype_name", ["float64", "float32"])
def test_cuda_kernel_source_generation_sanity(degree, dtype_name):
    src = get_cuda_source(degree, dtype_name)
    assert f"#define DEG {degree}" in src
    assert f"#define REAL {'float' if dtype_name == 'float32' else 'double'}" in src
    for entry in (
        "solid_rk4_stage",
        "fluid_rk4_stage",
        "solid_cd2_step",
        "fluid_cd2_step",
        "solid_scaled_matvec",
        "fluid_scaled_matvec",
        "sample_sensors_kernel",
        "sample_velocity_blend_kernel",
        "fluid_energy_cells_kernel",
        "bump_counters_kernel",
        "zero_energy_row_kernel",
    ):
        assert f"__global__ void {entry}(" in src
    assert src.count("{") == src.count("}")


@pytest.mark.parametrize("degree", [1, 2])
def test_coupled_monoclinic_visco_operators_and_bounds_match_sparse_ops(tmp_path, degree):
    from wavesimfem.sparse_ops import assemble_sparse_operators, coupled_bounds_from_sparse

    cfg = parse_and_resolve_config(custom_cfg=_trilayer_coupled_cfg(tmp_path, degree=degree))
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)

    assert model.n_solid_dofs == ops.M_s.shape[0]
    assert model.n_fluid_dofs == ops.M_p.shape[0]

    # 1. Exact pre-elimination lumped masses
    ms_mf_grid = (model.wy_s[:, None] * model.wx[None, :]).ravel()
    np.testing.assert_allclose(ms_mf_grid, ops.M_s_lump[0::2], rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(ms_mf_grid, ops.M_s_lump[1::2], rtol=1e-14, atol=0.0)

    mp_mf_grid = (model.wy_p[:, None] * model.wx[None, :]).ravel()[ops.free_p_idx]
    np.testing.assert_allclose(mp_mf_grid, ops.M_p_lump, rtol=1e-14, atol=0.0)

    # 2. Exact Ks, Ds (monoclinic + visco + 4-side sponges), Kp, Dp (sponges + radiation)
    rng = np.random.default_rng(42)
    u1 = rng.standard_normal((model.Ny_s, model.Nx))
    u2 = rng.standard_normal((model.Ny_s, model.Nx))
    u_vec = np.empty(model.n_solid_dofs, dtype=np.float64)
    u_vec[0::2] = u1.ravel()
    u_vec[1::2] = u2.ravel()

    r1_k, r2_k = _apply_solid_phys_op(model, u1, u2, include_k=True, include_d=False)
    ks_csr = ops.K_s @ u_vec
    ks_tol = 1e-12 * float(np.linalg.norm(ks_csr))
    np.testing.assert_allclose(r1_k.ravel(), ks_csr[0::2], rtol=1e-12, atol=ks_tol)
    np.testing.assert_allclose(r2_k.ravel(), ks_csr[1::2], rtol=1e-12, atol=ks_tol)

    r1_d, r2_d = _apply_solid_phys_op(model, u1, u2, include_k=False, include_d=True)
    ds_csr = ops.D_s @ u_vec
    np.testing.assert_allclose(r1_d.ravel(), ds_csr[0::2], rtol=1e-13, atol=1e-6)
    np.testing.assert_allclose(r2_d.ravel(), ds_csr[1::2], rtol=1e-13, atol=1e-6)

    p_grid = rng.standard_normal((model.Ny_f, model.Nx)) * model.free_p_mask
    p_free = p_grid.ravel()[ops.free_p_idx]

    rp_k = _apply_fluid_phys_op(model, p_grid, include_k=True, include_d=False)
    kp_csr = ops.K_p @ p_free
    np.testing.assert_allclose(rp_k.ravel()[ops.free_p_idx], kp_csr, rtol=1e-13, atol=1e-12)

    rp_d = _apply_fluid_phys_op(model, p_grid, include_k=False, include_d=True)
    dp_csr = ops.D_p @ p_free
    np.testing.assert_allclose(rp_d.ravel()[ops.free_p_idx], dp_csr, rtol=1e-13, atol=1e-12)

    # 3. Exact spatial traction load on internal interface
    assert ops.F_s_vec is not None
    sqrt_ms = np.sqrt(model.wy_s[:, None] * model.wx[None, :])
    np.testing.assert_allclose(
        (model.load_u1 * sqrt_ms).ravel(), ops.F_s_vec[0::2], rtol=1e-13, atol=1e-14
    )
    np.testing.assert_allclose(
        (model.load_u2 * sqrt_ms).ravel(), ops.F_s_vec[1::2], rtol=1e-13, atol=1e-14
    )

    # 4. Exact Gershgorin bounds parity
    b_csr = coupled_bounds_from_sparse(ops)
    b_mf = matrix_free_gershgorin_bounds(model)
    for key in ("stiffness", "damping", "coupling", "radius", "dt_limit"):
        np.testing.assert_allclose(b_mf[key], b_csr[key], rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("degree", [1, 2])
def test_prescribed_pressure_lifting_and_bounds_match_sparse_ops(tmp_path, degree):
    from wavesimfem.sparse_ops import assemble_sparse_operators, coupled_bounds_from_sparse

    cfg = parse_and_resolve_config(custom_cfg=_pure_fluid_prescribed_cfg(tmp_path, degree=degree))
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    assert model.n_fluid_dofs == ops.M_p.shape[0]
    sqrt_mp = np.sqrt(model.wy_p[:, None] * model.wx[None, :])

    # Check press_0 = -Kp * p_D and lift_dp = Dp * p_D
    assert ops.F_p0_vec is not None and ops.F_p_dp_vec is not None
    p0_mf = (model.load_p0 * sqrt_mp).ravel()[ops.free_p_idx]
    np.testing.assert_allclose(p0_mf, ops.F_p0_vec, rtol=1e-13, atol=1e-12)

    dp_mf = (model.load_dp * sqrt_mp).ravel()[ops.free_p_idx]
    np.testing.assert_allclose(dp_mf, ops.F_p_dp_vec, rtol=1e-13, atol=1e-12)

    b_csr = coupled_bounds_from_sparse(ops)
    b_mf = matrix_free_gershgorin_bounds(model)
    for key in ("stiffness", "damping", "coupling", "radius", "dt_limit"):
        np.testing.assert_allclose(b_mf[key], b_csr[key], rtol=1e-13, atol=0.0)


@pytest.mark.parametrize(
    "source_kind,source_boundary",
    [
        ("acoustic_normal_acceleration", "top"),
        ("acoustic_normal_acceleration", "left"),
        ("acoustic_volume", "auto"),
        ("acoustic_pressure", "left"),
    ],
)
def test_all_acoustic_source_kinds_match_sparse_ops(tmp_path, source_kind, source_boundary):
    from wavesimfem.sparse_ops import assemble_sparse_operators

    cfg_raw = _pure_fluid_prescribed_cfg(tmp_path, degree=2)
    cfg_raw["source_kind"] = source_kind
    cfg_raw["source_boundary"] = source_boundary
    cfg_raw["acoustic_boundaries"] = {
        "top": "rigid",
        "bottom": "rigid",
        "left": "rigid",
        "right": "radiation",
    }
    if source_boundary == "left":
        cfg_raw["source_x"] = 0.0
    if source_kind == "acoustic_volume":
        cfg_raw["source_region"] = "water"
        cfg_raw["source_boundary"] = "auto"

    cfg = parse_and_resolve_config(custom_cfg=cfg_raw)
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    sqrt_mp = np.sqrt(model.wy_p[:, None] * model.wx[None, :])
    assert ops.F_p0_vec is not None
    p0_mf = (model.load_p0 * sqrt_mp).ravel()[ops.free_p_idx]
    np.testing.assert_allclose(p0_mf, ops.F_p0_vec, rtol=1e-13, atol=1e-14)


def test_lanczos_bound_tighter_than_gershgorin_and_certified_above_exact_rho(tmp_path):
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh

    from wavesimfem.sparse_ops import assemble_sparse_operators

    # Test on Q2 coupled trilayer where Gershgorin overestimates substantially
    cfg = parse_and_resolve_config(custom_cfg=_trilayer_coupled_cfg(tmp_path, degree=2))
    model = build_matrix_free_model(cfg)
    b_g = matrix_free_gershgorin_bounds(model)
    b_l = matrix_free_lanczos_bounds(model)

    # Lanczos must be strictly <= Gershgorin and noticeably larger dt_limit on Q2!
    assert b_l["stiffness"] <= b_g["stiffness"] * (1.0 + 1e-12)
    assert b_l["damping"] <= b_g["damping"] * (1.0 + 1e-12)
    assert b_l["coupling"] <= b_g["coupling"] * (1.0 + 1e-12)
    assert b_l["dt_limit"] > 1.25 * b_g["dt_limit"]

    # Verify Lanczos >= exact top eigenvalue of M_L^{-1/2} K M_L^{-1/2}
    ops = assemble_sparse_operators(model)
    for csr, mass, key in (
        (ops.K_s, ops.M_s_lump, "stiffness_solid"),
        (ops.D_s, ops.M_s_lump, "damping_solid"),
        (ops.K_p, ops.M_p_lump, "stiffness_fluid"),
        (ops.D_p, ops.M_p_lump, "damping_fluid"),
    ):
        inv_s = sp.diags(1.0 / np.sqrt(mass))
        sym = (inv_s @ csr @ inv_s).tocsr()
        exact_rho = float(eigsh(sym, k=1, which="LA", return_eigenvectors=False)[0])
        assert b_l[key] >= exact_rho * (1.0 - 1e-6), f"{key}: {b_l[key]} < {exact_rho}"
        assert b_l[key] <= b_g[key] * (1.0 + 1e-12)

    # Verify RK4 with step_bound="lanczos" runs stably with fewer steps and matches Gershgorin!
    res_g = solve_matrix_free(model, device="cpu", quiet=True)
    cfg_l = parse_and_resolve_config(
        custom_cfg={**_trilayer_coupled_cfg(tmp_path / "l", degree=2), "step_bound": "certified"}
    )
    res_l = solve_matrix_free(build_matrix_free_model(cfg_l), device="cpu", quiet=True)
    assert res_l.n_steps < res_g.n_steps
    assert np.isfinite(res_l.histories["sensor_data_vy"]).all()
    # Interpolate coarse-step Lanczos waveform onto Gershgorin times: RK4 is O(dt^4) accurate!
    interp_l = np.interp(res_g.times, res_l.times, res_l.histories["sensor_data_vy"][:, 0])
    peak = float(np.max(np.abs(res_g.histories["sensor_data_vy"][:, 0])))
    rel_diff = float(np.max(np.abs(interp_l - res_g.histories["sensor_data_vy"][:, 0]))) / peak
    assert rel_diff < 5e-3


def test_lanczos_nonfinite_matvec_falls_back_to_gershgorin_cap():
    from wavesimfem.matrix_free import _lanczos_max_eig

    v0 = np.array([1.0, -1.0, 0.5, 0.25], dtype=np.float64)
    cap = 123.45
    assert _lanczos_max_eig(lambda x: x * np.inf, v0, np, cap) == cap
    assert _lanczos_max_eig(lambda x: x * np.nan, v0, np, cap) == cap


def test_central_diff_coupled_damped_dt_limit_certificate():
    """Verify _central_diff_dt_limit is sharp & strictly stable (rho <= 1) under damping + coupling."""
    from wavesimfem.matrix_free import _central_diff_dt_limit

    def _coupled_leapfrog_rho(
        ks: float, kp: float, ds: float, dp: float, g: float, dt: float
    ) -> float:
        # Exact discrete state transition [u, v, p, w] of MatrixFreeCPUExecutor._run_central_diff
        # and CUDA solid_cd2_step / fluid_cd2_step:
        #   a_s = -ks*u - ds*v - g*p;   v_new = v + dt*a_s;  u_new = u + dt*v_new
        #   a_p = -kp*p - dp*w + g*a_s; w_new = w + dt*a_p;  p_new = p + dt*w_new
        M = np.zeros((4, 4), dtype=np.float64)
        for j in range(4):
            e = np.zeros(4, dtype=np.float64)
            e[j] = 1.0
            u, v, p, w = e
            a_s = -ks * u - ds * v - g * p
            v_new = v + dt * a_s
            u_new = u + dt * v_new
            a_p = -kp * p - dp * w + g * a_s
            w_new = w + dt * a_p
            p_new = p + dt * w_new
            M[:, j] = [u_new, v_new, p_new, w_new]
        return float(np.max(np.abs(np.linalg.eigvals(M))))

    # Critical corner cases including simultaneous damping + coupling where old bound exploded (rho ~ 1.55-1.99)
    corners = [
        (0.0, 0.0, 1.0, 1.0, 1.0),
        (1.0, 1.0, 1.0, 1.0, 1.0),
        (1.0, 0.25, 2.0, 0.5, 1.5),
        (1.0, 1.0, 0.0, 0.0, 10.0),
        (1e12, 5e11, 1e6, 5e5, 8e5),
        (1e10, 1e10, 0.0, 0.0, 1e5),
        (1e10, 1e10, 1e5, 1e5, 0.0),
    ]
    for ks, kp, ds, dp, g in corners:
        bounds = {"stiffness": max(ks, kp), "damping": max(ds, dp), "coupling": g}
        dt = _central_diff_dt_limit(bounds, coupled=True)
        assert math.isfinite(dt) and dt > 0.0
        rho_interior = _coupled_leapfrog_rho(ks, kp, ds, dp, g, 0.999 * dt)
        assert rho_interior <= 1.0 + 1e-11, (
            f"Unstable leapfrog rho={rho_interior} for {(ks, kp, ds, dp, g)} at 0.999*dt"
        )
        rho_edge = _coupled_leapfrog_rho(ks, kp, ds, dp, g, dt)
        assert rho_edge <= 1.0 + 1e-6, (
            f"Unstable boundary leapfrog rho={rho_edge} for {(ks, kp, ds, dp, g)} at dt={dt}"
        )
    # Verify exact closed-form sharpness at (ks=kp=1, ds=dp=1, g=1): dt = 2 / (sqrt(2) + 1)
    assert math.isclose(
        _central_diff_dt_limit({"stiffness": 1.0, "damping": 1.0, "coupling": 1.0}, coupled=True),
        2.0 / (math.sqrt(2.0) + 1.0),
        rel_tol=1e-14,
    )


def test_lanczos_scale_invariant_small_eigenvalues():
    """Verify _lanczos_max_eig converges accurately on tiny eigenvalues (<< 1.0)."""
    from wavesimfem.matrix_free import _lanczos_max_eig

    rng = np.random.default_rng(12345)
    for scale in (1e-6, 1e-10):
        diag = np.linspace(0.05 * scale, scale, 48)
        v0 = rng.standard_normal(48)
        est = _lanczos_max_eig(lambda x, d=diag: d * x, v0, np, gershgorin_cap=2.0 * scale)
        assert scale * 0.999 <= est <= 1.02 * scale


def test_preflight_estimate_matrix_free_and_central_diff(tmp_path, capsys):
    from wavesimfem.materials import preflight_estimate

    base = _base_plate_cfg(tmp_path / "pf", degree=2, nx=40, ny=4)
    base["duration"] = 20.0e-6

    est_csr = preflight_estimate({**base, "engine": "csr", "device": "cpu"}, rank=1)
    est_mf_rk4_64 = preflight_estimate(
        {**base, "engine": "matrix_free", "precision": "double", "integrator": "rk4"}, rank=1
    )
    est_mf_rk4_32 = preflight_estimate(
        {**base, "engine": "matrix_free", "precision": "single", "integrator": "rk4"}, rank=1
    )
    est_mf_cd2_32 = preflight_estimate(
        {
            **base,
            "engine": "auto",
            "device": "cuda",
            "precision": "single",
            "integrator": "central_diff",
            "step_bound": "lanczos",
        },
        rank=0,
    )
    banner = capsys.readouterr().out

    # Metadata & engine resolution
    assert est_csr["engine_est"] == "csr"
    assert est_mf_rk4_64["engine_est"] == "matrix_free"
    assert est_mf_cd2_32["engine_est"] == "matrix_free"
    assert est_mf_cd2_32["integrator"] == "central_diff"
    assert est_mf_cd2_32["step_bound"] == "certified"
    assert est_mf_cd2_32["precision"] == "single"

    # Zero assembled matrices and realistic memory reduction
    assert est_csr["mat_mem_mb"] > 0.0
    assert est_mf_rk4_64["mat_mem_mb"] == 0.0
    assert est_mf_rk4_64["total_mem_est_mb"] < est_csr["total_mem_est_mb"]
    assert est_mf_rk4_32["vec_mem_mb"] == pytest.approx(0.5 * est_mf_rk4_64["vec_mem_mb"])
    assert est_mf_rk4_32["total_mem_est_mb"] < est_mf_rk4_64["total_mem_est_mb"]

    # central_diff Jury stability limit is smaller than RK4 (more steps for same CFL)
    assert est_mf_cd2_32["dt_element_limit"] < est_mf_rk4_64["dt_element_limit"]
    assert est_mf_cd2_32["nsteps_est"] > est_mf_rk4_64["nsteps_est"]

    # Banner displays engine/integrator/step_bound and Lanczos note cleanly
    assert "matrix_free (central_diff, certified, single" in banner
    assert "certified matrix-free spectral bound" in banner


def test_matrix_free_bounds_uncoupled_nullspace_dtype_and_mesh_source_guards(tmp_path):
    from wavesimfem.matrix_free import _lanczos_max_eig, matrix_free_lanczos_bounds
    from wavesimfem.matrix_free.kernels import get_cuda_source

    # 1. Invalid dtype_name rejected instead of silently generating double
    with pytest.raises(ValueError, match=r"float32.*float64"):
        get_cuda_source(2, "single")

    # 2. Lanczos nullspace breakdown falls back to gershgorin_cap instead of returning 0.0
    A = np.diag([100.0, 0.0, 0.0, 0.0])
    v0_null = np.array([0.0, 1.0, 0.0, 0.0])
    assert _lanczos_max_eig(lambda x: A @ x, v0_null, np, gershgorin_cap=120.0) == pytest.approx(
        120.0
    )

    # 3. Uncoupled field_layout=True (pure acoustic fluid, g_coupling == 0) uses tight max(sqrt(k), d)
    cfg_f = parse_and_resolve_config(
        custom_cfg=_pure_fluid_prescribed_cfg(tmp_path / "pf_rad", degree=2)
    )
    m_f = build_matrix_free_model(cfg_f)
    for bnd in (matrix_free_gershgorin_bounds(m_f), matrix_free_lanczos_bounds(m_f)):
        assert bnd["coupling"] == 0.0
        assert bnd["radius"] == pytest.approx(
            max(math.sqrt(bnd["stiffness"]), bnd["damping"]), rel=1e-13
        )

    # 4. build_matrix_free_model rejects non-layered mesh_source clearly
    unstruct_cfg = parse_and_resolve_config(
        custom_cfg={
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
    )
    with pytest.raises(ValueError, match="layered"):
        build_matrix_free_model(unstruct_cfg)


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize(
    "factory", [_base_plate_cfg, _trilayer_coupled_cfg, _pure_fluid_prescribed_cfg]
)
def test_one_iteration_lanczos_cannot_miss_fast_modes(tmp_path, degree, factory, monkeypatch):
    """Certified element/interface bounds are non-iterative and cannot miss fast modes."""
    import wavesimfem.matrix_free.model as mf_model
    from wavesimfem import assemble_sparse_operators

    cfg = factory(tmp_path, degree=degree)
    cfg["nx"] = 2
    model = build_matrix_free_model(cfg)

    def _forbid_matvec(*_args, **_kwargs):
        raise AssertionError("matrix_free_lanczos_bounds should not run iterative matvecs")

    monkeypatch.setattr(mf_model, "_apply_solid_phys_op", _forbid_matvec)
    monkeypatch.setattr(mf_model, "_apply_fluid_phys_op", _forbid_matvec)

    bounds = matrix_free_lanczos_bounds(model, max_iter=1, safety=1.0)
    bounds_default = matrix_free_lanczos_bounds(model)
    assert bounds == bounds_default
    ops = assemble_sparse_operators(model)
    for phase, K, D, mass in (
        ("solid", ops.K_s, ops.D_s, ops.M_s_lump),
        ("fluid", ops.K_p, ops.D_p, ops.M_p_lump),
    ):
        if not len(mass):
            continue
        inv = 1.0 / np.sqrt(mass)
        for key, op in (("stiffness", K), ("damping", D)):
            normalized = inv[:, None] * op.toarray() * inv[None, :]
            exact = np.linalg.eigvalsh(normalized)[-1]
            assert bounds[f"{key}_{phase}"] >= exact * (1 - 1e-12)
    if ops.C.nnz:
        C = ops.C.toarray() / np.sqrt(ops.M_s_lump[:, None] * ops.M_p_lump[None, :])
        assert bounds["coupling"] >= np.linalg.norm(C, ord=2) * (1 - 1e-12)
    assert 0 < bounds["gershgorin_dt_limit"] <= bounds["dt_limit"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("max_iter", 0),
        ("max_iter", True),
        ("max_iter", 2.5),
        ("tol", 0),
        ("tol", np.inf),
        ("safety", np.nan),
        ("safety", 0.99),
    ],
)
def test_matrix_free_lanczos_rejects_invalid_controls(tmp_path, key, value):
    model = build_matrix_free_model(_base_plate_cfg(tmp_path))
    with pytest.raises(ValueError, match=key):
        matrix_free_lanczos_bounds(model, **{key: value})


def test_coupled_spectral_radius_hypot_tightening_bounds_all_roots():
    from wavesimfem.numerics import coupled_spectral_radius

    rng = np.random.default_rng(7)
    for k_max, d_max, g in [(1.0, 2.0, 2.0), (1e14, 1e6, 2e6), (0.0, 3.0, 4.0), (10.0, 0.0, 5.0)]:
        rad = coupled_spectral_radius(k_max, d_max, g)
        old = 0.5 * (d_max + g + np.hypot(d_max + g, 2.0 * np.sqrt(k_max)))
        if d_max > 0.0 and g > 0.0:
            assert rad < old
        else:
            assert rad == pytest.approx(old)
        # Verify every root of λ^2 + (d + i s) λ + k = 0 lies inside |λ| <= rad, Re λ <= 0
        ds = rng.uniform(0.0, d_max, size=200)
        ss = rng.uniform(-g, g, size=200)
        ks = rng.uniform(0.0, k_max, size=200)
        for d, s, k in zip(ds, ss, ks, strict=True):
            roots = np.roots([1.0, complex(d, s), k])
            assert np.all(roots.real <= 1e-12 * max(1.0, rad))
            assert np.all(np.abs(roots) <= rad * (1.0 + 1e-12))


def test_cached_1d_basis_and_quadrature_arrays_are_readonly():
    """MF-F001: @lru_cache 1D basis & quadrature tables are immutable (writeable=False)."""
    from wavesimfem.matrix_free._model_2d_ops import _ref_1d_basis
    from wavesimfem.matrix_free.model import _quadrature_1d

    for deg, quad in ((1, "exact"), (2, "exact"), (3, "gll"), (5, "gll")):
        for arr in _ref_1d_basis(deg, quad):
            assert arr.flags.writeable is False
            with pytest.raises(ValueError, match="read-only"):
                arr.ravel()[0] = -999.0

    for arr in _quadrature_1d(2, 6):
        assert arr.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            arr.ravel()[0] = -999.0


def test_is_isotropic_vs_cubic_voigt21_and_silicon_fastpath():
    """MF-F003: is_isotropic_voigt21 rejects cubic Silicon (Zener A!=1) while cubic fastpath stays exact."""
    from wavesimfem.constitutive_3d import isotropic_voigt_3d, matrix_to_voigt21
    from wavesimfem.matrix_free._cpu_3d_ops import (
        OperatorCache3D,
        is_cubic_voigt21,
        is_isotropic_voigt21,
    )
    from wavesimfem.matrix_free._model_3d_ops import _apply_solid_phys_op_3d
    from wavesimfem.matrix_free.model_3d import build_matrix_free_model_3d

    v_iso = matrix_to_voigt21(isotropic_voigt_3d(70.0e9, 0.33))
    assert is_isotropic_voigt21(v_iso) is True
    assert is_cubic_voigt21(v_iso) is True

    # Silicon cubic crystal: c11=165.7, c12=63.9, c44=79.6 GPa -> Zener A = 1.564 != 1
    c11, c12, c44 = 165.7e9, 63.9e9, 79.6e9
    v_si = np.zeros(21, dtype=np.float64)
    v_si[0] = v_si[6] = v_si[11] = c11
    v_si[1] = v_si[2] = v_si[7] = c12
    v_si[15] = v_si[18] = v_si[20] = c44
    assert is_isotropic_voigt21(v_si) is False
    assert is_cubic_voigt21(v_si) is True

    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.008,
                "absorb_length": 0.0,
                "sensing_width": 0.008,
                "absorb_width": 0.0,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "silicon",
                    "thickness": 0.004,
                    "material_model": "anisotropic",
                    "rho": 2330.0,
                    "C": v_si.tolist(),
                },
            },
            "mesh": {"nx": 2, "nz": 2, "ny_per_region": [2], "degree": 2, "quadrature": "gll"},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "traction_max": 1e5,
                "f_center": 4e5,
                "source_x": 0.004,
                "source_z": 0.004,
            },
            "sensors": {"observable": "displacement", "points": [[0.004, 0.002, 0.004]]},
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    m = build_matrix_free_model_3d(cfg)
    cache = OperatorCache3D(m)
    assert cache.solid_groups[0].iso is not None
    rng = np.random.default_rng(42)
    u = rng.standard_normal((3, m.Ny_s, m.Nz, m.Nx))
    cache.s_u_phys[:, :, : m.Nz, : m.Nx] = u
    cache.apply_solid(cache.s_u_phys, cache.s_r_phys, include_k=True, include_d=False)
    r_ref = _apply_solid_phys_op_3d(m, u[0], u[1], u[2], include_k=True, include_d=False)
    r_got = cache.s_r_phys[:, :, : m.Nz, : m.Nx]
    rel = float(
        np.linalg.norm(r_got - np.stack(r_ref, axis=0)) / np.linalg.norm(np.stack(r_ref, axis=0))
    )
    assert rel < 1e-13


def test_3d_structured_acoustic_volume_uniform_unnormalized_and_piston_rejected():
    """MAT-F001: 3D layered acoustic_volume uniform is unnormalized volumetric density (sum=Vol); piston rejected."""
    from wavesimfem.matrix_free.model_3d import build_matrix_free_model_3d

    lx, ly, lz = 0.006, 0.004, 0.005
    vol_expected = lx * ly * lz
    base = {
        "geometry": {
            "dimension": 3,
            "sensing_length": lx,
            "absorb_length": 0.0,
            "sensing_width": lz,
            "absorb_width": 0.0,
        },
        "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "water",
                "thickness": ly,
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1500.0,
            },
        },
        "mesh": {"nx": 2, "nz": 2, "ny_per_region": [2], "degree": 2, "quadrature": "gll"},
        "excitation": {
            "source_kind": "acoustic_volume",
            "source_region": "water",
            "spatial_profile": "uniform",
            "source_amplitude": 1.0,
            "f_center": 3e5,
            "source_x": 0.5 * lx,
            "source_y": 0.5 * ly,
            "source_z": 0.5 * lz,
        },
        "sensors": {"observable": "pressure", "points": [[0.5 * lx, 0.5 * ly, 0.5 * lz]]},
        "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6},
        "postprocess": {"run_postprocess": False},
    }
    m = build_matrix_free_model_3d(parse_and_resolve_config(custom_cfg=base))
    assert m.load_p0 is not None
    # Recover raw_lp from energy-scaled load_p0 = raw_lp * inv_sqrt_mp
    sqrt_mp = (
        (1.0 / m.inv_sqrt_wy_p)[:, None, None]
        * (1.0 / m.inv_sqrt_wz)[None, :, None]
        * (1.0 / m.inv_sqrt_wx)[None, None, :]
    )
    raw_sum = float(np.sum(m.load_p0 * sqrt_mp))
    assert raw_sum == pytest.approx(vol_expected, rel=1e-12)

    # spatial_profile='piston' rejected for acoustic_volume
    cfg_piston = parse_and_resolve_config(custom_cfg=base)
    cfg_piston["spatial_profile"] = "piston"
    cfg_piston["piston_radius"] = 0.001
    with pytest.raises(ValueError, match="piston"):
        build_matrix_free_model_3d(cfg_piston)


def test_cpu_2d_and_3d_nonfinite_state_aborts_before_vtk_write(tmp_path):
    """FAULT-F002: 2D and 3D CPU executors raise NonFiniteStateError before VTK writer sees NaN."""
    from wavesimfem.errors import NonFiniteStateError
    from wavesimfem.matrix_free.cpu import MatrixFreeCPUExecutor
    from wavesimfem.matrix_free.cpu_3d import MatrixFreeCPUExecutor3D
    from wavesimfem.matrix_free.model_3d import build_matrix_free_model_3d

    class _SpyVTK:
        def __init__(self) -> None:
            self.steps: list[int] = []

        def write_step(self, step_idx: int, t_now: float, **kw) -> None:
            for arr in kw.values():
                if arr is not None:
                    assert np.isfinite(arr).all(), f"NaN reached VTK writer at step {step_idx}"
            self.steps.append(step_idx)

    m2 = build_matrix_free_model(_base_plate_cfg(tmp_path))
    spy2 = _SpyVTK()
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(NonFiniteStateError):
        MatrixFreeCPUExecutor(m2, "double").run(
            1.0e100, 4, 2, integrator="rk4", vtk_writer=spy2, save_every=1, report_every=10
        )
    assert 0 in spy2.steps and len(spy2.steps) < 5

    cfg3 = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.008,
                "absorb_length": 0.0,
                "sensing_width": 0.008,
                "absorb_width": 0.0,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "plate",
                    "thickness": 0.004,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"nx": 2, "nz": 2, "ny_per_region": [1], "degree": 1, "quadrature": "gll"},
            "excitation": {
                "source_kind": "traction",
                "source_boundary": "top",
                "traction_max": 1e5,
                "f_center": 4e5,
                "source_x": 0.004,
                "source_z": 0.004,
            },
            "sensors": {"observable": "displacement", "points": [[0.004, 0.002, 0.004]]},
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    m3 = build_matrix_free_model_3d(cfg3)
    spy3 = _SpyVTK()
    with np.errstate(over="ignore", invalid="ignore"), pytest.raises(NonFiniteStateError):
        MatrixFreeCPUExecutor3D(m3, "double").run(
            1.0e100, 4, 2, integrator="rk4", vtk_writer=spy3, save_every=1, report_every=10
        )
    assert 0 in spy3.steps and len(spy3.steps) < 5


def test_build_matrix_free_model_rejects_poroelastic_and_guards_absent_phase_damping(tmp_path):
    """Poroelastic configs must be rejected (never silently treated as elastic), and absent phases have False damping."""
    from wavesimfem.matrix_free import run_batched_sweep

    poro_cfg = {
        "solver": {"type": "explicit", "CFL": 0.5, "duration": 2e-6, "device": "cpu"},
        "geometry": {"sensing_length": 0.02, "absorb_length": 0.005},
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "bone",
                "thickness": 0.005,
                "material_model": "poroelastic",
                "phi": 0.8,
                "alpha": 1.05,
                "Rf": 1.0e6,
                "Lv": 100.0e-6,
                "eta": 1.0e-3,
                "rho_s": 1960.0,
                "rho_f": 1000.0,
                "Kf": 2.28e9,
                "Kb": 3.3e9,
                "Ns": 2.6e9,
            },
        },
        "mesh": {"nx": 6, "ny_per_region": [2], "degree": 2},
        "excitation": {"f_center": 2e5, "traction_max": 1e3},
        "sensors": {"n_sensors": 2},
        "postprocess": {"run_postprocess": False},
        "output": {"output_dir": str(tmp_path / "poro"), "quick_plot": False},
    }
    with pytest.raises(ValueError, match="poroelastic"):
        build_matrix_free_model(poro_cfg)
    with pytest.raises(ValueError, match="poroelastic"):
        run_batched_sweep([poro_cfg], device="cpu")

    # Pure solid with lateral sponge has fluid_has_damping=False; pure fluid has solid_has_damping=False
    m_solid = build_matrix_free_model(_base_plate_cfg(tmp_path / "pure_s", degree=2, nx=10, ny=2))
    assert m_solid.Ny_f == 0 and m_solid.solid_has_damping and not m_solid.fluid_has_damping

    m_fluid = build_matrix_free_model(
        _pure_fluid_prescribed_cfg(tmp_path / "pure_f", degree=2, observable="pressure")
    )
    assert m_fluid.Ny_s == 0 and m_fluid.fluid_has_damping and not m_fluid.solid_has_damping


def test_2d_acoustic_volume_uniform_profile_and_invalid_source_kind(tmp_path, monkeypatch):
    """2D acoustic_volume honors spatial_profile='uniform' (sum=Area), rejects bad profiles and source kinds."""
    from wavesimfem.matrix_free import model as mf_model

    base = _pure_fluid_prescribed_cfg(tmp_path / "vol2d", degree=2, observable="pressure")
    base.update(
        {
            "source_kind": "acoustic_volume",
            "source_boundary": "auto",
            "source_region": "water",
            "source_x": 0.005,
            "source_y": None,
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": "rigid",
                "left": "rigid",
                "right": "rigid",
            },
        }
    )
    cfg = parse_and_resolve_config(custom_cfg=base)
    cfg_unif = {**cfg, "spatial_profile": "uniform"}
    m_unif = build_matrix_free_model(cfg_unif)
    assert m_unif.load_p0 is not None
    sqrt_mp = (1.0 / m_unif.inv_sqrt_wy_p)[:, None] * (1.0 / m_unif.inv_sqrt_wx)[None, :]
    area_expected = (2.0 * cfg["absorb_length"] + cfg["sensing_length"]) * 0.0025
    assert float(np.sum(m_unif.load_p0 * sqrt_mp)) == pytest.approx(area_expected, rel=1e-12)

    for bad_prof in ("piston", "line_z"):
        with pytest.raises(ValueError, match="spatial_profile"):
            build_matrix_free_model({**cfg, "spatial_profile": bad_prof})

    # Unsupported source_kind (e.g. bypassed directly via SourceSpec) raises ValueError, never silent fallback
    orig_resolve = mf_model.resolve_structured_source

    def _fake_source(*a, **kw):
        spec = orig_resolve(*a, **kw)
        return type(spec)(**{**spec.__dict__, "kind": "pore_volume"})

    monkeypatch.setattr(mf_model, "resolve_structured_source", _fake_source)
    with pytest.raises(ValueError, match="Unsupported source_kind"):
        build_matrix_free_model(cfg)


def test_duplicate_solid_region_names_load_placement_all_faces(tmp_path):
    """Symmetric solid stacks sharing a layer name place horizontal, interface, and lateral loads accurately."""
    base = {
        "solver_type": "explicit",
        "device": "cpu",
        "sensing_length": 0.008,
        "absorb_length": 0.002,
        "f_center": 4e5,
        "source_kind": "traction",
        "source_fx": 0.3,
        "source_fy": -0.7,
        "n_sensors": 2,
        "sensor_pitch": 0.001,
        "duration": 1e-6,
        "nx": 4,
        "ny_per_region": [2, 2, 2],
        "CFL": 0.5,
        "degree": 1,
        "run_postprocess": False,
        "quick_plot": False,
        "output_dir": str(tmp_path),
        "structure_mode": "N_layers",
        "layers": [
            {
                "name": "steel",
                "thickness": 0.001,
                "material_model": "isotropic",
                "rho": 7800.0,
                "E": 200e9,
                "nu": 0.30,
            },
            {
                "name": "core",
                "thickness": 0.001,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.33,
            },
            {
                "name": "steel",
                "thickness": 0.001,
                "material_model": "isotropic",
                "rho": 7800.0,
                "E": 200e9,
                "nu": 0.30,
            },
        ],
    }

    for face, sy, expected_rows in (
        ("bottom", None, [0]),
        ("top", None, [6]),
        ("interface", 0.001, [2]),
        ("interface", 0.002, [4]),
    ):
        cfg = parse_and_resolve_config(
            custom_cfg={
                **base,
                "source_boundary": face,
                "source_y": sy,
                "source_x": 0.004,
                "sensor_offset": 0.001,
            }
        )
        m = build_matrix_free_model(cfg)
        assert m.load_u2 is not None
        assert np.flatnonzero(np.any(m.load_u2 != 0.0, axis=1)).tolist() == expected_rows

    dy_unit = -0.7 / math.hypot(0.3, -0.7)
    for face in ("left", "right"):
        cfg = parse_and_resolve_config(
            custom_cfg={
                **base,
                "source_boundary": face,
                "source_y": None,
                "source_x": None,
                "sensor_offset": None,
            }
        )
        m = build_matrix_free_model(cfg)
        assert m.load_u2 is not None
        col = 0 if face == "left" else m.Nx - 1
        raw_col = m.load_u2[:, col] * np.sqrt(m.wy_s * m.wx[col])
        assert np.flatnonzero(raw_col != 0.0).tolist() == [0, 1, 2, 3, 4, 5, 6]
        # Symmetric thickness/mesh -> symmetric vertical traction profile and exact total integral
        np.testing.assert_allclose(raw_col, raw_col[::-1], rtol=1e-13, atol=1e-15)
        assert float(np.sum(raw_col)) == pytest.approx(0.003 * dy_unit, rel=1e-13)
