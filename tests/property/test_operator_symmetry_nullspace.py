"""Property tests for operator M-self-adjointness and free-BC rigid-body null spaces."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import matrix_to_voigt21, rotate_voigt_3d, rotation_matrix_y
from wavesimfem.matrix_free import build_matrix_free_model, build_matrix_free_model_3d
from wavesimfem.matrix_free.model import _apply_fluid_phys_op, _apply_solid_phys_op
from wavesimfem.matrix_free.model_3d import (
    _apply_fluid_phys_op_3d,
    _apply_solid_phys_op_3d,
    node_coordinates_3d,
)
from wavesimfem.sparse_ops import assemble_sparse_operators, node_coordinates


def _random_spd_voigt2d(rng: np.random.Generator, scale: float = 1e10) -> list[float]:
    a = rng.standard_normal((3, 3))
    m = (a.T @ a + 2.0 * np.eye(3)) * scale
    m = 0.5 * (m + m.T)
    return [
        float(m[0, 0]),
        float(m[0, 1]),
        float(m[0, 2]),
        float(m[1, 1]),
        float(m[1, 2]),
        float(m[2, 2]),
    ]


def _random_spd_voigt3d(rng: np.random.Generator, scale: float = 1e10) -> list[float]:
    a = rng.standard_normal((6, 6))
    m = (a.T @ a + 3.0 * np.eye(6)) * scale
    m = 0.5 * (m + m.T)
    return matrix_to_voigt21(m).tolist()


def _make_2d_model(
    *,
    layering: str,
    degree: int,
    quadrature: str,
    nx: int,
    ny: int,
    seed: int,
    with_damping: bool,
):
    rng = np.random.default_rng(seed)
    c_solid = _random_spd_voigt2d(rng, scale=2e10)
    solid_layer: dict = {
        "name": "Solid1",
        "thickness": float(rng.uniform(1.0e-3, 3.0e-3)),
        "material_model": "viscoelastic" if with_damping else "anisotropic",
        "rho": float(rng.uniform(1200.0, 7800.0)),
        "C": c_solid,
    }
    if with_damping:
        solid_layer["Cv"] = [v * 1e-8 for v in c_solid]
    fluid_layer: dict = {
        "name": "Fluid1",
        "thickness": float(rng.uniform(1.0e-3, 3.0e-3)),
        "material_model": "fluid",
        "fluid_formulation": "acoustic",
        "rho": float(rng.uniform(700.0, 1500.0)),
        "c": float(rng.uniform(1000.0, 2000.0)),
    }
    if layering == "solid":
        struct = {"mode": "1_layer", "single_layer": solid_layer}
        ny_list = [ny]
        src = {"source_kind": "traction", "f_center": 5e5, "source_x": 4e-3}
        abcs = {}
        abs_len = 2e-3 if with_damping else 1e-4  # 2D pure solid requires absorb_length > 0
        alpha, beta = (1e5, 1e-9) if with_damping else (0.0, 0.0)
    elif layering == "fluid":
        struct = {"mode": "1_layer", "single_layer": fluid_layer}
        ny_list = [ny]
        src = {
            "source_kind": "acoustic_normal_acceleration",
            "source_amplitude": 1.0,
            "source_boundary": "top",
            "f_center": 5e5,
            "source_x": 4e-3,
        }
        abcs = (
            {
                "top": "rigid",
                "bottom": "radiation",
                "left": "radiation",
                "right": "pressure_release",
            }
            if with_damping
            else {"top": "rigid", "bottom": "rigid", "left": "rigid", "right": "rigid"}
        )
        abs_len = 2e-3 if with_damping else 0.0
        alpha, beta = (1e5, 1e-9) if with_damping else (0.0, 0.0)
    else:
        struct = {"mode": "N_layers", "layers": [solid_layer, fluid_layer]}
        ny_list = [ny, ny]
        src = {
            "source_kind": "traction",
            "source_boundary": "bottom",
            "f_center": 5e5,
            "source_x": 4e-3,
        }
        abcs = (
            {
                "top": "radiation",
                "bottom": "rigid",
                "left": "pressure_release",
                "right": "radiation",
            }
            if with_damping
            else {"top": "rigid", "bottom": "rigid", "left": "rigid", "right": "rigid"}
        )
        abs_len = 2e-3 if with_damping else 0.0
        alpha, beta = (1e5, 1e-9) if with_damping else (0.0, 0.0)

    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6, "device": "cpu"},
            "geometry": {"dimension": 2, "sensing_length": 6e-3, "absorb_length": abs_len},
            "absorbing_boundaries": {"alpha": alpha, "beta": beta},
            "structure": struct,
            "acoustic_boundaries": abcs,
            "excitation": src,
            "mesh": {
                "nx": nx,
                "ny_per_region": ny_list,
                "degree": degree,
                "quadrature": quadrature if degree <= 2 else "gll",
            },
            "sensors": {"n_sensors": 2, "sensor_offset": 1e-3, "sensor_pitch": 1e-3},
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    return build_matrix_free_model(cfg)


@pytest.mark.ci
@settings(max_examples=20, derandomize=True, database=None, deadline=None)
@given(
    layering=st.sampled_from(["solid", "fluid", "coupled"]),
    degree=st.integers(1, 4),
    quadrature=st.sampled_from(["exact", "gll"]),
    with_damping=st.booleans(),
    seed=st.integers(0, 100_000),
)
def test_2d_operator_self_adjoint_wrt_mass(
    layering: str, degree: int, quadrature: str, with_damping: bool, seed: int
) -> None:
    """2D M_L^{-1} K and M_L^{-1} D are self-adjoint under the M_L inner product (MF and CSR)."""
    model = _make_2d_model(
        layering=layering,
        degree=degree,
        quadrature=quadrature,
        nx=3,
        ny=2,
        seed=seed,
        with_damping=with_damping,
    )
    rng = np.random.default_rng(seed + 7)

    # Check matrix-free solid operator self-adjointness: <u, M^{-1} A v>_M = <M^{-1} A u, v>_M
    if model.Ny_s > 0:
        ms = model.wy_s[:, None] * model.wx[None, :]
        u1, u2 = (
            rng.standard_normal((model.Ny_s, model.Nx)),
            rng.standard_normal((model.Ny_s, model.Nx)),
        )
        v1, v2 = (
            rng.standard_normal((model.Ny_s, model.Nx)),
            rng.standard_normal((model.Ny_s, model.Nx)),
        )
        for inc_k, inc_d in ((True, False), (False, True)):
            if inc_d and not model.solid_has_damping:
                continue
            au1, au2 = _apply_solid_phys_op(model, u1, u2, include_k=inc_k, include_d=inc_d)
            av1, av2 = _apply_solid_phys_op(model, v1, v2, include_k=inc_k, include_d=inc_d)
            # A_tilde = M^{-1} A; <u, A_tilde v>_M = sum(u * M * (M^{-1} A v)) = sum(u * A v)
            lhs = float(np.sum((u1 * ms) * (av1 / ms) + (u2 * ms) * (av2 / ms)))
            rhs = float(np.sum(((au1 / ms) * ms) * v1 + ((au2 / ms) * ms) * v2))
            scale = max(
                float(
                    np.linalg.norm(u1) * np.linalg.norm(av1)
                    + np.linalg.norm(u2) * np.linalg.norm(av2)
                ),
                1e-30,
            )
            assert abs(lhs - rhs) <= 1e-12 * scale
            # Positive semi-definiteness: <u, A u> >= 0
            quad_form = float(np.sum(u1 * au1 + u2 * au2))
            assert quad_form >= -1e-12 * scale

    if model.Ny_f > 0 and model.n_fluid_dofs > 0:
        mp = model.wy_p[:, None] * model.wx[None, :]
        mask = model.free_p_mask.astype(np.float64)
        p1 = rng.standard_normal((model.Ny_f, model.Nx)) * mask
        p2 = rng.standard_normal((model.Ny_f, model.Nx)) * mask
        for inc_k, inc_d in ((True, False), (False, True)):
            if inc_d and not model.fluid_has_damping:
                continue
            ap1 = _apply_fluid_phys_op(model, p1, include_k=inc_k, include_d=inc_d) * mask
            ap2 = _apply_fluid_phys_op(model, p2, include_k=inc_k, include_d=inc_d) * mask
            lhs = float(np.sum((p1 * mp) * (ap2 / mp)))
            rhs = float(np.sum(((ap1 / mp) * mp) * p2))
            scale = max(float(np.linalg.norm(p1) * np.linalg.norm(ap2)), 1e-30)
            assert abs(lhs - rhs) <= 1e-12 * scale
            assert float(np.sum(p1 * ap1)) >= -1e-12 * scale

    # Cross-check CSR operator symmetry and M_L-self-adjointness
    ops = assemble_sparse_operators(model)
    for mat, m_lump in (
        (ops.K_s, ops.M_s_lump),
        (ops.D_s, ops.M_s_lump),
        (ops.K_p, ops.M_p_lump),
        (ops.D_p, ops.M_p_lump),
    ):
        if mat.shape[0] == 0 or mat.nnz == 0:
            continue
        x = rng.standard_normal(mat.shape[0])
        y = rng.standard_normal(mat.shape[0])
        ax = mat @ x
        ay = mat @ y
        lhs = float(np.dot(x * m_lump, ay / m_lump))
        rhs = float(np.dot((ax / m_lump) * m_lump, y))
        scale = max(float(np.linalg.norm(x) * np.linalg.norm(ay)), 1e-30)
        assert abs(lhs - rhs) <= 1e-12 * scale
        assert float(np.dot(x, ax)) >= -1e-12 * scale


@settings(max_examples=15, derandomize=True, database=None, deadline=None)
@given(
    layering=st.sampled_from(["solid", "fluid", "coupled"]),
    degree=st.integers(1, 3),
    periodic_x=st.booleans(),
    with_damping=st.booleans(),
    seed=st.integers(0, 100_000),
)
def test_3d_operator_self_adjoint_wrt_mass(
    layering: str, degree: int, periodic_x: bool, with_damping: bool, seed: int
) -> None:
    """3D M_L^{-1} K and M_L^{-1} D are self-adjoint under the M_L inner product."""
    rng = np.random.default_rng(seed)
    c3 = _random_spd_voigt3d(rng, scale=2e10)
    solid_layer: dict = {
        "name": "Solid3D",
        "thickness": float(rng.uniform(1e-3, 2e-3)),
        "material_model": "viscoelastic" if with_damping else "anisotropic",
        "rho": float(rng.uniform(1500.0, 5000.0)),
        "C": c3,
    }
    if with_damping:
        solid_layer["Cv"] = [v * 1e-9 for v in c3]
    fluid_layer: dict = {
        "name": "Fluid3D",
        "thickness": float(rng.uniform(1e-3, 2e-3)),
        "material_model": "fluid",
        "fluid_formulation": "acoustic",
        "rho": float(rng.uniform(800.0, 1300.0)),
        "c": float(rng.uniform(1200.0, 1800.0)),
    }
    has_s = layering in ("solid", "coupled")
    has_f = layering in ("fluid", "coupled")
    sbcs = (
        {
            "left": "periodic" if periodic_x else "free",
            "right": "periodic" if periodic_x else "free",
            "bottom": "fixed" if (with_damping and has_s and not has_f) else "free",
            "top": "free",
            "back": "free",
            "front": "free",
        }
        if has_s
        else {}
    )
    abcs = (
        {
            "left": "periodic" if periodic_x else ("radiation" if with_damping else "rigid"),
            "right": "periodic"
            if periodic_x
            else ("pressure_release" if with_damping else "rigid"),
            "top": "radiation" if (with_damping and layering != "fluid") else "rigid",
            "bottom": "rigid",
            "back": "rigid",
            "front": "radiation" if with_damping else "rigid",
        }
        if has_f
        else {}
    )
    if layering == "solid":
        struct = {"mode": "1_layer", "single_layer": solid_layer}
        ny_list = [1]
        exc = {"source_kind": "traction", "spatial_profile": "uniform", "f_center": 5e5}
    elif layering == "fluid":
        struct = {"mode": "1_layer", "single_layer": fluid_layer}
        ny_list = [1]
        exc = {
            "source_kind": "acoustic_normal_acceleration",
            "source_amplitude": 1.0,
            "source_boundary": "top",
            "spatial_profile": "uniform",
            "f_center": 5e5,
        }
    else:
        struct = {"mode": "N_layers", "layers": [solid_layer, fluid_layer]}
        ny_list = [1, 1]
        exc = {
            "source_kind": "traction",
            "source_boundary": "bottom",
            "spatial_profile": "uniform",
            "f_center": 5e5,
        }

    abs_x = 0.0 if (periodic_x or not with_damping) else 1.5e-3
    abs_z = 0.0 if not with_damping else 1.5e-3
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.4, "duration": 1e-7, "device": "cpu"},
            "geometry": {
                "dimension": 3,
                "sensing_length": 4e-3,
                "absorb_length": abs_x,
                "sensing_width": 4e-3,
                "absorb_width": abs_z,
            },
            "absorbing_boundaries": {
                "alpha": 1e5 if with_damping else 0.0,
                "beta": 1e-9 if with_damping else 0.0,
            },
            "structure": struct,
            "solid_boundaries": sbcs,
            "acoustic_boundaries": abcs,
            "excitation": exc,
            "mesh": {
                "nx": 2,
                "ny_per_region": ny_list,
                "nz": 2,
                "degree": degree,
                "quadrature": "gll",
            },
            "sensors": {"n_sensors": 2, "sensor_offset": 0.5e-3, "sensor_pitch": 0.5e-3},
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    model = build_matrix_free_model_3d(cfg)

    if model.Ny_s > 0:
        ms = model.wy_s[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
        m_free = [
            (
                model.free_uy[c, :, None, None]
                * model.free_uz[c, None, :, None]
                * model.free_ux[c, None, None, :]
            ).astype(np.float64)
            for c in range(3)
        ]
        u = [rng.standard_normal((model.Ny_s, model.Nz, model.Nx)) * m_free[c] for c in range(3)]
        v = [rng.standard_normal((model.Ny_s, model.Nz, model.Nx)) * m_free[c] for c in range(3)]
        for inc_k, inc_d in ((True, False), (False, True)):
            if inc_d and not model.solid_has_damping:
                continue
            au = [
                a * m_free[c]
                for c, a in enumerate(
                    _apply_solid_phys_op_3d(
                        model, u[0], u[1], u[2], include_k=inc_k, include_d=inc_d
                    )
                )
            ]
            av = [
                a * m_free[c]
                for c, a in enumerate(
                    _apply_solid_phys_op_3d(
                        model, v[0], v[1], v[2], include_k=inc_k, include_d=inc_d
                    )
                )
            ]
            lhs = sum(float(np.sum((u[c] * ms) * (av[c] / ms))) for c in range(3))
            rhs = sum(float(np.sum(((au[c] / ms) * ms) * v[c])) for c in range(3))
            scale = max(
                sum(float(np.linalg.norm(u[c]) * np.linalg.norm(av[c])) for c in range(3)), 1e-30
            )
            assert abs(lhs - rhs) <= 1e-12 * scale
            assert sum(float(np.sum(u[c] * au[c])) for c in range(3)) >= -1e-12 * scale

    if model.Ny_f > 0 and model.n_fluid_dofs > 0:
        mp = model.wy_p[:, None, None] * model.wz[None, :, None] * model.wx[None, None, :]
        mask = model.free_p_mask.astype(np.float64)
        p1 = rng.standard_normal((model.Ny_f, model.Nz, model.Nx)) * mask
        p2 = rng.standard_normal((model.Ny_f, model.Nz, model.Nx)) * mask
        for inc_k, inc_d in ((True, False), (False, True)):
            if inc_d and not model.fluid_has_damping:
                continue
            ap1 = _apply_fluid_phys_op_3d(model, p1, include_k=inc_k, include_d=inc_d) * mask
            ap2 = _apply_fluid_phys_op_3d(model, p2, include_k=inc_k, include_d=inc_d) * mask
            lhs = float(np.sum((p1 * mp) * (ap2 / mp)))
            rhs = float(np.sum(((ap1 / mp) * mp) * p2))
            scale = max(float(np.linalg.norm(p1) * np.linalg.norm(ap2)), 1e-30)
            assert abs(lhs - rhs) <= 1e-12 * scale
            assert float(np.sum(p1 * ap1)) >= -1e-12 * scale


@pytest.mark.ci
@settings(max_examples=15, derandomize=True, database=None, deadline=None)
@given(
    degree=st.integers(1, 3),
    n_layers=st.integers(1, 2),
    seed=st.integers(0, 100_000),
)
def test_2d_free_bc_rigid_body_nullspace_dim_3(degree: int, n_layers: int, seed: int) -> None:
    """Free-boundary 2D elastic solid has exact 3D rigid-body null space (2 translations + 1 rotation)."""
    rng = np.random.default_rng(seed)
    layers = [
        {
            "name": f"L{k}",
            "thickness": float(rng.uniform(1.0e-3, 2.5e-3)),
            "material_model": "anisotropic",
            "rho": float(rng.uniform(1500.0, 6000.0)),
            "C": _random_spd_voigt2d(rng, scale=2e10),
        }
        for k in range(n_layers)
    ]
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-6, "device": "cpu"},
            "geometry": {"dimension": 2, "sensing_length": 6e-3, "absorb_length": 1e-4},
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "structure": {"mode": "N_layers", "layers": layers},
            "excitation": {"source_kind": "traction", "f_center": 5e5, "source_x": 3e-3},
            "mesh": {"nx": 2, "ny_per_region": [1] * n_layers, "degree": degree},
            "sensors": {"n_sensors": 2, "sensor_offset": 1e-3, "sensor_pitch": 1e-3},
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    model = build_matrix_free_model(cfg)
    ops = assemble_sparse_operators(model)
    xs, ys, _ = node_coordinates(model)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    xc, yc = float(np.mean(xs)), float(np.mean(ys))

    # 3 analytical 2D rigid-body modes
    modes = [
        (np.ones_like(xx), np.zeros_like(xx)),
        (np.zeros_like(xx), np.ones_like(xx)),
        (-(yy - yc), xx - xc),
    ]
    k_dense = ops.K_s.toarray()
    k_dense = 0.5 * (k_dense + k_dense.T)
    eigs = np.linalg.eigvalsh(k_dense)
    lam_max = float(eigs[-1])
    assert lam_max > 0.0

    # Exact null-space dimension == 3 (no missing rigid modes, no spurious hourglass modes)
    null_count = int(np.sum(eigs <= 1e-10 * lam_max))
    assert null_count == 3, (
        f"Expected 3 rigid-body modes in 2D, got {null_count} (min 6 eigs={eigs[:6]})"
    )

    for u1, u2 in modes:
        r1, r2 = _apply_solid_phys_op(model, u1, u2, include_k=True, include_d=False)
        u_norm = float(np.hypot(np.linalg.norm(u1), np.linalg.norm(u2)))
        r_norm = float(np.hypot(np.linalg.norm(r1), np.linalg.norm(r2)))
        assert r_norm <= 1e-11 * lam_max * u_norm


@settings(max_examples=12, derandomize=True, database=None, deadline=None)
@given(
    degree=st.integers(1, 2),
    n_layers=st.integers(1, 2),
    angle_deg=st.floats(-90.0, 90.0, allow_nan=False, allow_infinity=False),
    seed=st.integers(0, 100_000),
)
def test_3d_free_bc_rigid_body_nullspace_dim_6(
    degree: int, n_layers: int, angle_deg: float, seed: int
) -> None:
    """Free-boundary 3D elastic solid has exact 6D rigid-body null space (3 translations + 3 rotations)."""
    rng = np.random.default_rng(seed)
    layers = []
    for k in range(n_layers):
        a = rng.standard_normal((6, 6))
        c_base = 0.5 * ((a.T @ a + 3.0 * np.eye(6)) * 2e10 + ((a.T @ a + 3.0 * np.eye(6)) * 2e10).T)
        c_rot = rotate_voigt_3d(c_base, rotation_matrix_y(angle_deg))
        layers.append(
            {
                "name": f"S{k}",
                "thickness": float(rng.uniform(1.0e-3, 2.5e-3)),
                "material_model": "anisotropic",
                "rho": float(rng.uniform(1500.0, 6000.0)),
                "C": matrix_to_voigt21(c_rot).tolist(),
            }
        )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "CFL": 0.4, "duration": 1e-7, "device": "cpu"},
            "geometry": {
                "dimension": 3,
                "sensing_length": 4e-3,
                "absorb_length": 0.0,
                "sensing_width": 4e-3,
                "absorb_width": 0.0,
            },
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "structure": {"mode": "N_layers", "layers": layers},
            "solid_boundaries": {
                s: "free" for s in ("top", "bottom", "left", "right", "back", "front")
            },
            "excitation": {
                "source_kind": "traction",
                "spatial_profile": "uniform",
                "f_center": 5e5,
            },
            "mesh": {
                "nx": 1,
                "ny_per_region": [1] * n_layers,
                "nz": 1,
                "degree": degree,
                "quadrature": "gll",
            },
            "sensors": {"n_sensors": 2, "sensor_offset": 0.5e-3, "sensor_pitch": 0.5e-3},
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
    )
    model = build_matrix_free_model_3d(cfg)
    ops = assemble_sparse_operators(model)
    xs, ys, _, zs = node_coordinates_3d(model)
    yy, zz, xx = np.meshgrid(ys, zs, xs, indexing="ij")
    xc, yc, zc = float(np.mean(xs)), float(np.mean(ys)), float(np.mean(zs))
    dx, dy, dz = xx - xc, yy - yc, zz - zc
    zeros = np.zeros_like(xx)
    ones = np.ones_like(xx)

    # 6 analytical 3D rigid-body modes (3 translations + 3 infinitesimal rotations)
    modes = [
        (ones, zeros, zeros),
        (zeros, ones, zeros),
        (zeros, zeros, ones),
        (zeros, -dz, dy),
        (dz, zeros, -dx),
        (-dy, dx, zeros),
    ]

    k_dense = ops.K_s.toarray()
    k_dense = 0.5 * (k_dense + k_dense.T)
    eigs = np.linalg.eigvalsh(k_dense)
    lam_max = float(eigs[-1])
    assert lam_max > 0.0

    # Exact null-space dimension == 6
    null_count = int(np.sum(eigs <= 1e-10 * lam_max))
    assert null_count == 6, (
        f"Expected 6 rigid-body modes in 3D, got {null_count} (min 9 eigs={eigs[:9]})"
    )

    for u1, u2, u3 in modes:
        r1, r2, r3 = _apply_solid_phys_op_3d(model, u1, u2, u3, include_k=True, include_d=False)
        u_norm = float(np.sqrt(np.sum(u1**2 + u2**2 + u3**2)))
        r_norm = float(np.sqrt(np.sum(r1**2 + r2**2 + r3**2)))
        assert r_norm <= 1e-11 * lam_max * u_norm
