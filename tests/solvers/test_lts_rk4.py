"""Stage 2 verification gate for 2-level certified-bound LTS-RK4 (CSR + Matrix-Free Slab)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.interpolate import CubicSpline

from wavesimfem.cli import build_parser
from wavesimfem.config import normalize_subcycling, parse_and_resolve_config
from wavesimfem.device import CPU_DEVICE, detect_available_devices
from wavesimfem.lts import (
    LTSPartition,
    build_lts_partition,
    build_slab_lts_partition,
)
from wavesimfem.matrix_free import build_matrix_free_model, run_batched_sweep, solve_matrix_free
from wavesimfem.solvers import build_problem, solve_explicit_csr
from wavesimfem.solvers_gpu import (
    integrate_coupled_explicit_rk4_lts,
    make_backend,
)
from wavesimfem.sparse_ops import (
    assemble_sparse_operators,
    coupled_bounds_from_sparse,
    coupled_lanczos_bounds_from_sparse,
)


def _require_cuda_device() -> None:
    if not any(d.is_gpu for d in detect_available_devices()):
        pytest.skip("CUDA GPU unavailable")


def _plate_on_water_cfg(
    *,
    nx: int = 36,
    ny_water: int = 20,
    ny_plate: int = 2,
    degree: int = 2,
    observable: str = "pressure",
    duration: float = 6.0e-6,
    cfl: float = 0.8,
    alpha: float = 1.0e5,
    beta: float = 0.0,
    engine: str = "matrix_free",
    step_bound: str = "certified",
    subcycling: str | int = "off",
    bottom_bc: str = "radiation",
) -> dict:
    return parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.03, "absorb_length": 0.005},
            "structure": {
                "mode": "plate_on_halfspace",
                "layers": [
                    {
                        "name": "plate",
                        "thickness": 1.0e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
                "substrate": {
                    "name": "water",
                    "thickness": 12.0e-3,
                    "absorb_depth": 4.0e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
            },
            "mesh": {"nx": nx, "ny_per_region": [ny_water, ny_plate], "degree": degree},
            "acoustic_boundaries": {
                "top": "rigid",
                "bottom": bottom_bc,
                "left": "rigid",
                "right": "rigid",
            },
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "source_x": 0.02,
            },
            "sensors": {
                "observable": observable,
                "region": "water",
                "sensor_y": -3.0e-3,
                "n_sensors": 3,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sample_rate": "50 MHz",
            },
            "solver": {
                "type": "explicit",
                "CFL": cfl,
                "duration": duration,
                "engine": engine,
                "device": "cpu",
                "step_bound": step_bound,
                "subcycling": subcycling,
            },
            "absorbing_boundaries": {"alpha": alpha, "beta": beta},
            "postprocess": {"run_postprocess": False},
        }
    )


def _dense_coupled_generator(ops, part: LTSPartition) -> np.ndarray:
    """Build exact permuted mass-normalized coupled first-order generator G (4*N x 4*N)."""
    ns, np_ = ops.n_solid_dofs, ops.n_fluid_dofs
    inv_s = 1.0 / np.sqrt(ops.M_s_lump)
    inv_p = 1.0 / np.sqrt(ops.M_p_lump)
    ps, pp = part.perm_s, part.perm_p

    def _pnorm(mat: sp.csr_matrix, pr, pc, left, right) -> np.ndarray:
        sub = mat[pr][:, pc].toarray()
        return sub * left[:, None] * right[None, :]

    Ks = _pnorm(ops.K_s, ps, ps, inv_s[ps], inv_s[ps])
    Ds = _pnorm(ops.D_s, ps, ps, inv_s[ps], inv_s[ps])
    Kp = _pnorm(ops.K_p, pp, pp, inv_p[pp], inv_p[pp])
    Dp = _pnorm(ops.D_p, pp, pp, inv_p[pp], inv_p[pp])
    C = _pnorm(ops.C, ps, pp, inv_s[ps], inv_p[pp])

    # State ordering z = [u, v, p, w]
    n_tot = 2 * ns + 2 * np_
    G = np.zeros((n_tot, n_tot), dtype=np.float64)
    # u' = v
    G[0:ns, ns : 2 * ns] = np.eye(ns)
    # v' = -Ks u - Ds v - C p
    G[ns : 2 * ns, 0:ns] = -Ks
    G[ns : 2 * ns, ns : 2 * ns] = -Ds
    G[ns : 2 * ns, 2 * ns : 2 * ns + np_] = -C
    # p' = w
    G[2 * ns : 2 * ns + np_, 2 * ns + np_ :] = np.eye(np_)
    # w' = -Kp p - Dp w + C^T v' = -C^T Ks u - C^T Ds v - (Kp + C^T C) p - Dp w
    G[2 * ns + np_ :, 0:ns] = -C.T @ Ks
    G[2 * ns + np_ :, ns : 2 * ns] = -C.T @ Ds
    G[2 * ns + np_ :, 2 * ns : 2 * ns + np_] = -(Kp + C.T @ C)
    G[2 * ns + np_ :, 2 * ns + np_ :] = -Dp
    return G


def _lts_one_step_map(
    G: np.ndarray, part: LTSPartition, dt_c: float, p: int, *, collar_only: bool
) -> np.ndarray:
    """Exact 1-step linear amplification matrix T_LTS(dt_c, p) for full GM or collar-only LTS."""
    ns = part.n_s_f + part.n_s_c
    np_ = part.n_p_f + part.n_p_c
    n_tot = 2 * ns + 2 * np_

    def _idx_set(s_range, p_range) -> np.ndarray:
        return np.concatenate(
            [
                np.arange(s_range[0], s_range[1]),
                ns + np.arange(s_range[0], s_range[1]),
                2 * ns + np.arange(p_range[0], p_range[1]),
                2 * ns + np_ + np.arange(p_range[0], p_range[1]),
            ]
        )

    F_idx = _idx_set((0, part.n_s_f), (0, part.n_p_f))
    CH_idx = _idx_set((part.n_s_fin, ns), (part.n_p_fin, np_))
    C_idx = _idx_set((part.n_s_f, ns), (part.n_p_f, np_))
    dC_idx = _idx_set((part.n_s_f, part.n_s_fdc), (part.n_p_f, part.n_p_fdc))
    sub_idx = np.concatenate([F_idx, dC_idx]) if collar_only else np.arange(n_tot)
    poly_idx = dC_idx if collar_only else C_idx

    # Coarse RK4 on H U C (applied to identity basis Z = I)
    Z0 = np.eye(n_tot, dtype=np.float64)
    P_ch = np.zeros((n_tot, n_tot), dtype=np.float64)
    P_ch[CH_idx, CH_idx] = 1.0
    G_ch = P_ch @ G

    k0 = G_ch @ Z0
    k1 = G_ch @ (Z0 + 0.5 * dt_c * k0)
    k2 = G_ch @ (Z0 + 0.5 * dt_c * k1)
    k3 = G_ch @ (Z0 + dt_c * k2)

    Z_out = Z0.copy()
    Z_out[C_idx] = Z0[C_idx] + (dt_c / 6.0) * (
        k0[C_idx] + 2.0 * k1[C_idx] + 2.0 * k2[C_idx] + k3[C_idx]
    )

    c1 = k0[poly_idx]
    c2 = -3.0 * k0[poly_idx] + 2.0 * (k1[poly_idx] + k2[poly_idx]) - k3[poly_idx]
    c3 = 2.0 * (k0[poly_idx] - k1[poly_idx] - k2[poly_idx] + k3[poly_idx])

    # Map local positions inside sub_idx
    pos_map = {int(g): i for i, g in enumerate(sub_idx)}
    f_loc = np.array([pos_map[int(g)] for g in F_idx], dtype=np.intp)
    p_loc = np.array([pos_map[int(g)] for g in poly_idx], dtype=np.intp)
    G_f = G[np.ix_(F_idx, sub_idx)]

    Zf = Z0[sub_idx].copy()
    dt_f = dt_c / p
    c_st = (0.0, 0.5, 0.5, 1.0)
    for sub_m in range(p):
        ks = []
        stage = Zf
        for s_i in range(4):
            sf = (sub_m + c_st[s_i]) / p
            deriv = np.zeros_like(Zf)
            deriv[f_loc] = G_f @ stage
            deriv[p_loc] = c1 + sf * (c2 + sf * c3)
            ks.append(deriv)
            if s_i < 3:
                h = (0.5 if s_i < 2 else 1.0) * dt_f
                stage = Zf + h * deriv
        Zf = Zf + (dt_f / 6.0) * (ks[0] + 2.0 * ks[1] + 2.0 * ks[2] + ks[3])

    Z_out[F_idx] = Zf[f_loc]
    return Z_out


def test_collar_only_matches_full_gm_and_amplification_spectral_radius() -> None:
    """Verify exact equivalence of collar-only vs full GM-LTS-RK4 and rho(T_LTS) <= 1 + 1e-7."""
    cfg = _plate_on_water_cfg(
        nx=8,
        ny_water=12,
        ny_plate=1,
        degree=1,
        alpha=2.0e5,
        beta=0.0,
        engine="csr",
        step_bound="gershgorin",
        bottom_bc="radiation",
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    bounds = coupled_lanczos_bounds_from_sparse(ops)
    G_cache: dict[int, tuple[LTSPartition, np.ndarray]] = {}

    for p_req in (2, 3, 4, 8):
        part = build_lts_partition(ops, bounds, p_req, step_bound="certified")
        assert part is not None
        assert part.n_coarse > 0 and part.n_fine > 0
        # Verify zero cross-phase C_{CF} / C_{FC} edges
        c_perm = ops.C[part.perm_s][:, part.perm_p].tocsr()
        assert c_perm[: part.n_s_f, part.n_p_f :].nnz == 0
        assert c_perm[part.n_s_f :, : part.n_p_f].nnz == 0

        G = _dense_coupled_generator(ops, part)
        G_cache[p_req] = (part, G)
        dt_c = 0.8 * part.dt_coarse_limit
        T_collar = _lts_one_step_map(G, part, dt_c, part.p, collar_only=True)
        T_full = _lts_one_step_map(G, part, dt_c, part.p, collar_only=False)

        diff = float(np.linalg.norm(T_collar - T_full) / np.linalg.norm(T_full))
        assert diff < 1e-13, f"Collar-only vs full GM relative mismatch for p={part.p}: {diff}"

        rho = float(np.max(np.abs(np.linalg.eigvals(T_collar))))
        assert rho <= 1.0 + 1e-7, f"Amplification spectral radius unstable for p={part.p}: {rho}"


def test_lts_rk4_fourth_order_temporal_convergence() -> None:
    """Confirm classical 4th-order temporal convergence (order > 3.8) for coupled LTS-RK4."""
    cfg = _plate_on_water_cfg(
        nx=10,
        ny_water=12,
        ny_plate=1,
        degree=1,
        duration=2.0e-6,
        alpha=1.0e5,
        beta=0.0,
        engine="csr",
        step_bound="gershgorin",
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    bounds = coupled_bounds_from_sparse(ops)
    part = build_lts_partition(ops, bounds, 4, step_bound="gershgorin")
    assert part is not None

    # Use a common time horizon T = 16 * dt_base, refining dt_c by 1x, 2x, 4x (and 16x for exact ref)
    dt_base = 0.9 * part.dt_coarse_limit
    t_end = 16.0 * dt_base
    backend = make_backend(CPU_DEVICE, "double")

    def _run_lts_at(n_coarse: int) -> np.ndarray:
        dt_c = t_end / n_coarse
        res = integrate_coupled_explicit_rk4_lts(
            ops,
            dt_c,
            n_coarse,
            part,
            backend,
            sample_every=n_coarse,
            record_energy=False,
        )
        return np.asarray(res.histories[0][-1], dtype=np.float64)

    ref = _run_lts_at(512)
    e1 = float(np.linalg.norm(_run_lts_at(64) - ref))
    e2 = float(np.linalg.norm(_run_lts_at(128) - ref))
    e3 = float(np.linalg.norm(_run_lts_at(256) - ref))
    order12 = math.log2(e1 / e2)
    order23 = math.log2(e2 / e3)
    assert e3 < e2 < e1
    assert order12 > 3.8 and order23 > 3.8, (
        f"Expected >3.8 temporal order, got {order12:.2f}, {order23:.2f}"
    )


@pytest.mark.parametrize("degree", [1, 2])
def test_matrix_free_slab_lts_plate_on_halfspace_parity(degree: int) -> None:
    """Matrix-free slab LTS-RK4 matches single-rate RK4 (< 1e-3) and CPU == CUDA (< 1e-12)."""
    cfg_ref = _plate_on_water_cfg(
        nx=48 if degree == 1 else 32,
        ny_water=32 if degree == 1 else 20,
        ny_plate=3 if degree == 1 else 2,
        degree=degree,
        cfl=0.5 if degree == 1 else 0.8,
        observable="pressure",
        duration=5.5e-6,
        engine="matrix_free",
        step_bound="certified",
        subcycling="off",
    )
    m_ref = build_matrix_free_model(cfg_ref)
    r_ref = solve_matrix_free(m_ref, device="cpu", quiet=True)

    cfg_lts = {**cfg_ref, "subcycling": "auto"}
    m_lts = build_matrix_free_model(cfg_lts)
    r_cpu = solve_matrix_free(m_lts, device="cpu", quiet=True)

    assert r_cpu.runtime["integrator"] == "LTS-RK4"
    assert int(r_cpu.runtime["subcycling_ratio"]) >= 2
    assert r_cpu.dt > r_ref.dt * 1.5

    p_ref = r_ref.histories["sensor_data_pressure"]
    p_cpu = r_cpu.histories["sensor_data_pressure"]
    cs_p = CubicSpline(r_ref.times, p_ref, axis=0)
    rel_p = float(np.linalg.norm(p_cpu - cs_p(r_cpu.times)) / np.linalg.norm(cs_p(r_cpu.times)))
    assert rel_p < 1e-3, f"Slab LTS Q{degree} pressure error {rel_p:.3e} >= 1e-3"

    cs_e = CubicSpline(r_ref.times, r_ref.fluid_energy, axis=0)
    rel_e = float(
        np.linalg.norm(r_cpu.fluid_energy - cs_e(r_cpu.times)) / np.linalg.norm(cs_e(r_cpu.times))
    )
    assert rel_e < 1e-3, f"Slab LTS Q{degree} energy error {rel_e:.3e} >= 1e-3"


@pytest.mark.gpu
@pytest.mark.parametrize("degree", [1, 2])
def test_matrix_free_slab_lts_plate_on_halfspace_cuda_parity(degree: int) -> None:
    """Matrix-free slab LTS-RK4 CPU == CUDA Graph (< 1e-12) on plate-on-halfspace."""
    _require_cuda_device()
    cfg_lts = _plate_on_water_cfg(
        nx=48 if degree == 1 else 32,
        ny_water=32 if degree == 1 else 20,
        ny_plate=3 if degree == 1 else 2,
        degree=degree,
        cfl=0.5 if degree == 1 else 0.8,
        observable="pressure",
        duration=5.5e-6,
        engine="matrix_free",
        step_bound="certified",
        subcycling="auto",
    )
    m_lts = build_matrix_free_model(cfg_lts)
    r_cpu = solve_matrix_free(m_lts, device="cpu", quiet=True)
    r_gpu = solve_matrix_free(m_lts, device="cuda", quiet=True)
    assert r_gpu.runtime["integrator"] == "LTS-RK4"
    assert r_gpu.runtime["cuda_graphs"] is True
    p_cpu = r_cpu.histories["sensor_data_pressure"]
    p_gpu = r_gpu.histories["sensor_data_pressure"]
    rel_cg = float(np.linalg.norm(p_gpu - p_cpu) / np.linalg.norm(p_cpu))
    rel_eg = float(
        np.linalg.norm(r_gpu.fluid_energy - r_cpu.fluid_energy) / np.linalg.norm(r_cpu.fluid_energy)
    )
    assert rel_cg < 1e-12, f"Slab LTS Q{degree} CPU vs CUDA pressure mismatch: {rel_cg}"
    assert rel_eg < 1e-12, f"Slab LTS Q{degree} CPU vs CUDA energy mismatch: {rel_eg}"


def test_matrix_free_slab_lts_plate_in_halfspaces_particle_velocity() -> None:
    """Two-cut slab LTS (merged fine fluid range) with dual-rate particle_velocity matches RK4."""
    cfg_ref = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.03, "absorb_length": 0.005},
            "structure": {
                "mode": "plate_in_halfspaces",
                "layers": [
                    {
                        "name": "plate",
                        "thickness": 1.0e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
                "substrate": {
                    "name": "bot_water",
                    "thickness": 12.0e-3,
                    "absorb_depth": 4.0e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
                "superstrate": {
                    "name": "top_water",
                    "thickness": 12.0e-3,
                    "absorb_depth": 4.0e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
            },
            "mesh": {"nx": 32, "ny_per_region": [20, 2, 20], "degree": 2},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "source_x": 0.02,
            },
            "sensors": {
                "observable": "particle_velocity",
                "region": "top_water",
                "sensor_y": 5.0e-3,
                "n_sensors": 3,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sample_rate": "50 MHz",
            },
            "solver": {
                "type": "explicit",
                "CFL": 0.8,
                "duration": 5.5e-6,
                "engine": "matrix_free",
                "device": "cpu",
                "step_bound": "certified",
                "subcycling": "off",
            },
            "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
            "postprocess": {"run_postprocess": False},
        }
    )
    m_ref = build_matrix_free_model(cfg_ref)
    r_ref = solve_matrix_free(m_ref, device="cpu", quiet=True)

    m_lts = build_matrix_free_model({**cfg_ref, "subcycling": "auto"})
    r_cpu = solve_matrix_free(m_lts, device="cpu", quiet=True)
    assert r_cpu.runtime["integrator"] == "LTS-RK4"

    vy_ref = r_ref.histories["sensor_data_vy"]
    vy_cpu = r_cpu.histories["sensor_data_vy"]
    cs = CubicSpline(r_ref.times, vy_ref, axis=0)
    rel = float(np.linalg.norm(vy_cpu - cs(r_cpu.times)) / np.linalg.norm(cs(r_cpu.times)))
    assert rel < 1e-3, f"plate_in_halfspaces particle_velocity error {rel:.3e} >= 1e-3"


@pytest.mark.gpu
def test_matrix_free_slab_lts_plate_in_halfspaces_particle_velocity_cuda() -> None:
    """Two-cut slab LTS particle_velocity CPU == CUDA Graph (< 1e-12)."""
    _require_cuda_device()
    cfg_lts = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.03, "absorb_length": 0.005},
            "structure": {
                "mode": "plate_in_halfspaces",
                "layers": [
                    {
                        "name": "plate",
                        "thickness": 1.0e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
                "substrate": {
                    "name": "bot_water",
                    "thickness": 12.0e-3,
                    "absorb_depth": 4.0e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
                "superstrate": {
                    "name": "top_water",
                    "thickness": 12.0e-3,
                    "absorb_depth": 4.0e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
            },
            "mesh": {"nx": 32, "ny_per_region": [20, 2, 20], "degree": 2},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "source_x": 0.02,
            },
            "sensors": {
                "observable": "particle_velocity",
                "region": "top_water",
                "sensor_y": 5.0e-3,
                "n_sensors": 3,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sample_rate": "50 MHz",
            },
            "solver": {
                "type": "explicit",
                "CFL": 0.8,
                "duration": 5.5e-6,
                "engine": "matrix_free",
                "device": "cpu",
                "step_bound": "certified",
                "subcycling": "auto",
            },
            "absorbing_boundaries": {"alpha": 1.0e5, "beta": 0.0},
            "postprocess": {"run_postprocess": False},
        }
    )
    m_lts = build_matrix_free_model(cfg_lts)
    r_cpu = solve_matrix_free(m_lts, device="cpu", quiet=True)
    r_gpu = solve_matrix_free(m_lts, device="cuda", quiet=True)
    assert r_gpu.runtime["cuda_graphs"] is True
    vy_cpu = r_cpu.histories["sensor_data_vy"]
    vy_gpu = r_gpu.histories["sensor_data_vy"]
    rel_cg = float(np.linalg.norm(vy_gpu - vy_cpu) / np.linalg.norm(vy_cpu))
    assert rel_cg < 1e-12


def test_csr_lts_graded_cracked_plate_and_coupled_parity() -> None:
    """CSR LTS-RK4 matches single-rate RK4 on graded unstructured cracked plate and coupled CSR."""
    pytest.importorskip("gmsh")

    # Graded unstructured Tri7 plate with small refined crack -> strong mesh grading
    cfg_crack = parse_and_resolve_config(
        custom_cfg={
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "plate",
                        "physical_tag": 1,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
                "parametric": {
                    "geometry": "plate_with_defect",
                    "length": 0.08,
                    "thickness": 0.016,
                    "h_mesh": 0.0025,
                    "h_defect": 0.00025,
                },
            },
            "cracks": [
                {"name": "crack", "endpoints": [[0.039, 0.008], [0.041, 0.008]]},
            ],
            "mesh": {
                "source": "parametric_defect",
                "element_type": "triangle",
                "degree": 2,
                "lumping": "cjt",
                "mesh_size": 0.0025,
                "defect_mesh_size": 0.00025,
            },
            "excitation": {
                "source_kind": "traction",
                "source_physical_group": "top",
                "source_center": [0.015, 0.016],
                "excitation_width": 0.004,
                "source_type": "ricker",
                "f_center": 200.0e3,
            },
            "sensors": {
                "observable": "displacement",
                "points": [[0.025, 0.016], [0.055, 0.016]],
                "sample_rate": "40 MHz",
            },
            "solver": {
                "type": "explicit",
                "CFL": 0.8,
                "duration": 6.0e-6,
                "engine": "csr",
                "device": "cpu",
                "step_bound": "gershgorin",
                "subcycling": "off",
            },
            "absorbing_boundaries": {"type": "none"},
            "postprocess": {"run_postprocess": False},
        }
    )
    m_ref = build_problem(cfg_crack)
    r_ref = solve_explicit_csr(m_ref, device="cpu", quiet=True)

    m_lts = build_problem({**cfg_crack, "subcycling": 4})
    r_cpu = solve_explicit_csr(m_lts, device="cpu", quiet=True)
    assert r_cpu.runtime["integrator"] == "LTS-RK4"
    assert int(r_cpu.runtime["subcycling_ratio"]) >= 4

    u_ref = r_ref.histories["sensor_data_y"]
    u_cpu = r_cpu.histories["sensor_data_y"]
    cs = CubicSpline(r_ref.times, u_ref, axis=0)
    rel = float(np.linalg.norm(u_cpu - cs(r_cpu.times)) / np.linalg.norm(cs(r_cpu.times)))
    assert rel < 1e-3, f"Graded cracked Tri7 CSR LTS waveform error {rel:.3e} >= 1e-3"

    # Coupled CSR LTS with particle_velocity + record_energy=True
    cfg_cpl = _plate_on_water_cfg(
        nx=32,
        ny_water=20,
        ny_plate=2,
        degree=2,
        observable="particle_velocity",
        duration=5.0e-6,
        engine="csr",
        step_bound="gershgorin",
        subcycling="off",
    )
    mc_ref = build_matrix_free_model(cfg_cpl)
    rc_ref = solve_explicit_csr(mc_ref, device="cpu", quiet=True)
    mc_lts = build_matrix_free_model({**cfg_cpl, "subcycling": "auto"})
    rc_cpu = solve_explicit_csr(mc_lts, device="cpu", quiet=True)
    assert rc_cpu.runtime["integrator"] == "LTS-RK4"
    vy_ref = rc_ref.histories["sensor_data_vy"]
    vy_cpu = rc_cpu.histories["sensor_data_vy"]
    cs_v = CubicSpline(rc_ref.times, vy_ref, axis=0)
    rel_v = float(np.linalg.norm(vy_cpu - cs_v(rc_cpu.times)) / np.linalg.norm(cs_v(rc_cpu.times)))
    assert rel_v < 1e-3, f"Coupled CSR LTS particle_velocity error {rel_v:.3e} >= 1e-3"


@pytest.mark.gpu
def test_csr_lts_graded_cracked_plate_and_coupled_cuda_parity() -> None:
    """CSR LTS-RK4 CPU == CUDA Graph (< 1e-12) on graded cracked Tri7 and coupled CSR."""
    _require_cuda_device()
    pytest.importorskip("gmsh")

    cfg_crack = parse_and_resolve_config(
        custom_cfg={
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "plate",
                        "physical_tag": 1,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    }
                ],
                "parametric": {
                    "geometry": "plate_with_defect",
                    "length": 0.08,
                    "thickness": 0.016,
                    "h_mesh": 0.0025,
                    "h_defect": 0.00025,
                },
            },
            "cracks": [
                {"name": "crack", "endpoints": [[0.039, 0.008], [0.041, 0.008]]},
            ],
            "mesh": {
                "source": "parametric_defect",
                "element_type": "triangle",
                "degree": 2,
                "lumping": "cjt",
                "mesh_size": 0.0025,
                "defect_mesh_size": 0.00025,
            },
            "excitation": {
                "source_kind": "traction",
                "source_physical_group": "top",
                "source_center": [0.015, 0.016],
                "excitation_width": 0.004,
                "source_type": "ricker",
                "f_center": 200.0e3,
            },
            "sensors": {
                "observable": "displacement",
                "points": [[0.025, 0.016], [0.055, 0.016]],
                "sample_rate": "40 MHz",
            },
            "solver": {
                "type": "explicit",
                "CFL": 0.8,
                "duration": 6.0e-6,
                "engine": "csr",
                "device": "cpu",
                "step_bound": "gershgorin",
                "subcycling": 4,
            },
            "absorbing_boundaries": {"type": "none"},
            "postprocess": {"run_postprocess": False},
        }
    )
    m_lts = build_problem(cfg_crack)
    r_cpu = solve_explicit_csr(m_lts, device="cpu", quiet=True)
    r_gpu = solve_explicit_csr(m_lts, device="cuda", quiet=True)
    assert r_gpu.runtime["integrator"] == "LTS-RK4"
    assert r_gpu.runtime["cuda_graphs"] is True
    u_cpu = r_cpu.histories["sensor_data_y"]
    rel_cg = float(np.linalg.norm(r_gpu.histories["sensor_data_y"] - u_cpu) / np.linalg.norm(u_cpu))
    assert rel_cg < 1e-12, f"Graded cracked Tri7 CSR LTS CPU vs CUDA mismatch: {rel_cg}"

    cfg_cpl = _plate_on_water_cfg(
        nx=32,
        ny_water=20,
        ny_plate=2,
        degree=2,
        observable="particle_velocity",
        duration=5.0e-6,
        engine="csr",
        step_bound="gershgorin",
        subcycling="auto",
    )
    mc_lts = build_matrix_free_model(cfg_cpl)
    rc_cpu = solve_explicit_csr(mc_lts, device="cpu", quiet=True)
    rc_gpu = solve_explicit_csr(mc_lts, device="cuda", quiet=True)
    assert rc_gpu.runtime["cuda_graphs"] is True
    vy_cpu = rc_cpu.histories["sensor_data_vy"]
    rel_vcg = float(
        np.linalg.norm(rc_gpu.histories["sensor_data_vy"] - vy_cpu) / np.linalg.norm(vy_cpu)
    )
    rel_ecg = float(
        np.linalg.norm(rc_gpu.fluid_energy - rc_cpu.fluid_energy)
        / np.linalg.norm(rc_cpu.fluid_energy)
    )
    assert rel_vcg < 1e-12
    assert rel_ecg < 1e-12


def test_subcycling_auto_fallback_and_validation_guards() -> None:
    """Verify uniform-plate auto fallback, YAML normalization, CLI flag, and invalid-combo guards."""
    # YAML 1.1 off -> False normalization
    assert normalize_subcycling("off") == "off"
    assert normalize_subcycling(False) == "off"
    assert normalize_subcycling(None) == "off"
    assert normalize_subcycling("auto") == "auto"
    assert normalize_subcycling(4) == 4
    assert normalize_subcycling("6") == 6
    with pytest.raises(ValueError):
        normalize_subcycling(True)
    with pytest.raises(ValueError):
        normalize_subcycling(1)
    with pytest.raises(ValueError):
        normalize_subcycling("invalid")

    # CLI --subcycling flag
    parser = build_parser()
    assert parser.parse_args(["--subcycling", "auto"]).subcycling == "auto"
    assert parser.parse_args(["--subcycling", "4"]).subcycling == 4
    assert parser.parse_args(["--subcycling", "off"]).subcycling == "off"

    # Uniform plate falls back cleanly to single-rate RK4 under subcycling='auto'
    cfg_uniform = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"sensing_length": 0.02, "absorb_length": 0.005},
            "structure": {
                "mode": "1_layer",
                "single_layer": {
                    "name": "plate",
                    "thickness": 1.0e-3,
                    "material_model": "isotropic",
                    "rho": 2700.0,
                    "E": 70.0e9,
                    "nu": 0.33,
                },
            },
            "mesh": {"nx": 20, "ny_per_region": [2], "degree": 2},
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "source_x": 0.015,
            },
            "sensors": {
                "observable": "displacement",
                "n_sensors": 2,
                "sensor_offset": 0.002,
                "sensor_pitch": 0.002,
                "sample_rate": "20 MHz",
            },
            "solver": {
                "type": "explicit",
                "CFL": 0.8,
                "duration": 1.0e-6,
                "engine": "matrix_free",
                "device": "cpu",
                "subcycling": "auto",
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "postprocess": {"run_postprocess": False},
        }
    )
    m_uni = build_matrix_free_model(cfg_uniform)
    assert build_slab_lts_partition(m_uni, {"radius": 1e7}, "auto") is None
    r_uni = solve_matrix_free(m_uni, device="cpu", quiet=True)
    assert r_uni.runtime["integrator"] == "RK4"

    # Reject invalid combinations: implicit, central_diff, run_batched_sweep
    with pytest.raises(ValueError, match="subcycling"):
        parse_and_resolve_config(
            custom_cfg={
                **{k: cfg_uniform[k] for k in ()},
                "geometry": {"sensing_length": 0.02, "absorb_length": 0.005},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "plate",
                        "thickness": 1.0e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "mesh": {"nx": 10, "ny_per_region": [2], "degree": 2},
                "excitation": {"f_center": 400.0e3},
                "sensors": {"n_sensors": 2},
                "solver": {"type": "implicit", "subcycling": "auto"},
            }
        )

    with pytest.raises(ValueError, match="subcycling"):
        parse_and_resolve_config(
            custom_cfg={
                "geometry": {"sensing_length": 0.02, "absorb_length": 0.005},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "plate",
                        "thickness": 1.0e-3,
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                },
                "mesh": {"nx": 10, "ny_per_region": [2], "degree": 2},
                "excitation": {"f_center": 400.0e3},
                "sensors": {"n_sensors": 2},
                "solver": {
                    "type": "explicit",
                    "CFL": 0.5,
                    "integrator": "central_diff",
                    "subcycling": 2,
                },
            }
        )

    with pytest.raises(ValueError, match="subcycling"):
        run_batched_sweep([cfg_uniform], device="cpu", quiet=True)


def test_lts_fp32_cpu_runs() -> None:
    """Verify FP32 precision Slab LTS runs cleanly on CPU."""
    cfg_f32 = _plate_on_water_cfg(
        nx=24,
        ny_water=16,
        ny_plate=2,
        degree=2,
        duration=4.5e-6,
        engine="matrix_free",
        step_bound="certified",
        subcycling="auto",
    )
    cfg_f32["precision"] = "single"
    m_f32 = build_matrix_free_model(cfg_f32)
    r_mf_c = solve_matrix_free(m_f32, device="cpu", quiet=True)
    assert r_mf_c.runtime["integrator"] == "LTS-RK4"


@pytest.mark.gpu
def test_lts_fp32_ring_flush_tail_steps_and_vtk_cuda_parity(tmp_path) -> None:
    """Verify FP32 precision, multi-flush small ring buffer, tail steps, and VTK on Slab & CSR LTS."""
    _require_cuda_device()
    from wavesimfem import storage
    from wavesimfem.device import select_device
    from wavesimfem.matrix_free.bounds import matrix_free_lanczos_bounds
    from wavesimfem.matrix_free.cpu import MatrixFreeCPUExecutor
    from wavesimfem.matrix_free.cuda import MatrixFreeCUDAExecutor
    from wavesimfem.vtk_export import StructuredVTKWriter

    cfg_f32 = _plate_on_water_cfg(
        nx=24,
        ny_water=16,
        ny_plate=2,
        degree=2,
        duration=4.5e-6,
        engine="matrix_free",
        step_bound="certified",
        subcycling="auto",
    )
    cfg_f32["precision"] = "single"
    m_f32 = build_matrix_free_model(cfg_f32)
    r_mf_c = solve_matrix_free(m_f32, device="cpu", quiet=True)
    r_mf_g = solve_matrix_free(m_f32, device="cuda", quiet=True)
    assert r_mf_g.runtime["cuda_graphs"] is True
    err_f32 = float(
        np.linalg.norm(
            r_mf_g.histories["sensor_data_pressure"] - r_mf_c.histories["sensor_data_pressure"]
        )
        / np.linalg.norm(r_mf_c.histories["sensor_data_pressure"])
    )
    assert err_f32 < 1e-5

    # Multi-flush ring buffer (128 B) + stride=3 + tail=2 + mid-stride VTK on both Slab & CSR
    cfg_t = _plate_on_water_cfg(
        nx=24,
        ny_water=16,
        ny_plate=2,
        degree=2,
        duration=4.5e-6,
        engine="matrix_free",
        step_bound="certified",
        subcycling="auto",
    )
    m_t = build_matrix_free_model(cfg_t)
    b_t = matrix_free_lanczos_bounds(m_t)
    sp_t = build_slab_lts_partition(m_t, b_t, "auto", step_bound="certified")
    assert sp_t is not None
    dev = select_device("cuda")
    orig_chunk = storage.HISTORY_CHUNK_BYTES
    try:
        storage.HISTORY_CHUNK_BYTES = 128
        ex_c = MatrixFreeCPUExecutor(m_t)
        ex_g = MatrixFreeCUDAExecutor(m_t, dev)
        with (
            StructuredVTKWriter(tmp_path / "mf_cpu", m_t) as wc,
            StructuredVTKWriter(tmp_path / "mf_gpu", m_t) as wg,
        ):
            dt_c = 0.7 * sp_t.dt_coarse_limit
            _, hc, ec, _ = ex_c.run_lts(dt_c, 23, 3, sp_t, vtk_writer=wc, save_every=5)
            _, hg, eg, _ = ex_g.run_lts(dt_c, 23, 3, sp_t, vtk_writer=wg, save_every=5)
        assert ex_g.used_cuda_graphs is True
        assert np.linalg.norm(hg[0] - hc[0]) / np.linalg.norm(hc[0]) < 1e-12
        assert np.linalg.norm(eg - ec) / np.linalg.norm(ec) < 1e-12

        ops_t = assemble_sparse_operators(m_t)
        bc_t = coupled_bounds_from_sparse(ops_t)
        cp_t = build_lts_partition(ops_t, bc_t, "auto")
        assert cp_t is not None
        with (
            StructuredVTKWriter(tmp_path / "csr_cpu", m_t) as wc,
            StructuredVTKWriter(tmp_path / "csr_gpu", m_t) as wg,
        ):
            dt_c2 = 0.7 * cp_t.dt_coarse_limit
            rc = integrate_coupled_explicit_rk4_lts(
                ops_t,
                dt_c2,
                23,
                cp_t,
                make_backend(CPU_DEVICE, "double"),
                sample_every=3,
                save_every=5,
                vtk_writer=wc,
                history_chunk_bytes=128,
            )
            rg = integrate_coupled_explicit_rk4_lts(
                ops_t,
                dt_c2,
                23,
                cp_t,
                make_backend(dev, "double"),
                sample_every=3,
                save_every=5,
                vtk_writer=wg,
                history_chunk_bytes=128,
            )
        assert rg.used_cuda_graphs is True
        assert (
            np.linalg.norm(rg.histories[0] - rc.histories[0]) / np.linalg.norm(rc.histories[0])
            < 1e-12
        )
        assert (
            np.linalg.norm(rg.fluid_energy - rc.fluid_energy) / np.linalg.norm(rc.fluid_energy)
            < 1e-12
        )
    finally:
        storage.HISTORY_CHUNK_BYTES = orig_chunk


def test_forced_subcycling_no_partition_warns_and_records_fallback(capsys) -> None:
    """Forced subcycling=<int> with no partition warns and records runtime['fallbacks'] (TIME-F001)."""
    base = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "duration": 2.0e-7,
            "device": "cpu",
            "subcycling": 4,
        },
        "geometry": {"sensing_length": 0.008, "absorb_length": 0.001},
        "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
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
    # Matrix-free forced subcycling=4 -> warns and records fallback
    cfg_mf = parse_and_resolve_config(
        custom_cfg={**base, "solver": {**base["solver"], "engine": "matrix_free"}}
    )
    capsys.readouterr()
    r_mf = solve_matrix_free(build_matrix_free_model(cfg_mf), device="cpu", quiet=False)
    out_mf = capsys.readouterr()
    assert r_mf.runtime["integrator"] == "RK4"
    assert "WARNING" in (out_mf.out + out_mf.err)
    assert any("subcycling=4" in fb for fb in r_mf.runtime["fallbacks"])

    # CSR forced subcycling=4 -> warns and records fallback
    cfg_csr = parse_and_resolve_config(
        custom_cfg={**base, "solver": {**base["solver"], "engine": "csr"}}
    )
    capsys.readouterr()
    r_csr = solve_explicit_csr(build_matrix_free_model(cfg_csr), device="cpu", quiet=False)
    out_csr = capsys.readouterr()
    assert r_csr.runtime["integrator"] == "RK4"
    assert "WARNING" in (out_csr.out + out_csr.err)
    assert any("subcycling=4" in fb for fb in r_csr.runtime["fallbacks"])

    # Passing control: subcycling="auto" on uniform plate falls back cleanly with empty fallbacks
    cfg_auto = parse_and_resolve_config(
        custom_cfg={
            **base,
            "solver": {**base["solver"], "engine": "matrix_free", "subcycling": "auto"},
        }
    )
    r_auto = solve_matrix_free(build_matrix_free_model(cfg_auto), device="cpu", quiet=True)
    assert r_auto.runtime["integrator"] == "RK4"
    assert r_auto.runtime["fallbacks"] == []


def test_expand_hops_high_valence_no_int8_overflow() -> None:
    """High-valence 3D Tet15 vertices (> 127 neighbors) must never overflow CSR hop expansion."""
    import scipy.sparse as sp

    from wavesimfem.lts import _adjacency_pattern, _expand_hops

    n = 260  # hub node 0 connects to 259 neighbors (> int8 max 127!)
    rows = np.concatenate([np.zeros(n - 1, dtype=np.int64), np.arange(1, n, dtype=np.int64)])
    cols = np.concatenate([np.arange(1, n, dtype=np.int64), np.zeros(n - 1, dtype=np.int64)])
    mat = sp.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(n, n))
    adj = _adjacency_pattern(mat, sp.csr_matrix((n, n), dtype=np.float64))
    mask = np.ones(n, dtype=bool)
    mask[0] = False
    expanded = _expand_hops(adj, mask, 1)
    assert bool(expanded[0]), "Hub node with 259 active neighbors was dropped by integer overflow"
    assert bool(np.all(expanded))


def test_lts_partition_rejects_invalid_subcycling() -> None:
    """Both CSR and slab LTS builders reject bool, <= 1, and unknown string subcycling."""
    cfg = _plate_on_water_cfg(
        nx=6, ny_water=10, ny_plate=1, degree=1, engine="csr", step_bound="gershgorin"
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    bounds = coupled_bounds_from_sparse(ops)
    for bad in (0, 1, -2, True, False, "bogus"):
        with pytest.raises(ValueError, match="subcycling"):
            build_lts_partition(ops, bounds, bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="subcycling"):
            build_slab_lts_partition(model, bounds, bad)  # type: ignore[arg-type]

    part = build_lts_partition(ops, bounds, 2, step_bound="gershgorin")
    assert part is not None
    ops_bad_mass = assemble_sparse_operators(model)
    ops_bad_mass.M_s_lump[0] = 0.0
    with pytest.raises(ValueError, match="M_s_lump"):
        build_lts_partition(ops_bad_mass, bounds, 2, step_bound="gershgorin")
    with pytest.raises(ValueError, match="M_s_lump"):
        integrate_coupled_explicit_rk4_lts(
            ops_bad_mass, 0.5 * part.dt_coarse_limit, 1, part, make_backend(CPU_DEVICE, "double")
        )
    ops_bad_fluid_mass = assemble_sparse_operators(model)
    ops_bad_fluid_mass.M_p_lump[0] = -1.0
    with pytest.raises(ValueError, match="M_p_lump"):
        build_lts_partition(ops_bad_fluid_mass, bounds, 2, step_bound="gershgorin")
