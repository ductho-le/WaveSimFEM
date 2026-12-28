"""Phase 0 verification tests: 3D constitutive tensors (V0.1), strict 3D schema (V0.5),
3D preflight estimates, irregular 3D geometry specs, Archive Schema v2, and CLI overrides.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from tests.harness_3d import (
    assert_convergence_order,
    assert_energy_monotone,
    assert_parity,
    assert_vtk_node_bijection,
)

from wavesimfem._publishing import (
    OBSERVABLE_HISTORY_KEYS_3D,
    archive_fields,
    observable_history_keys,
    package_solve_result,
)
from wavesimfem.cli import build_parser
from wavesimfem.cli import main as cli_main
from wavesimfem.config import dump_config, parse_and_resolve_config
from wavesimfem.constitutive_3d import (
    bond_matrix,
    bunge_zxz_rotation_matrix,
    christoffel_matrix_3d,
    christoffel_speed_bounds_3d,
    christoffel_speeds_3d,
    fibonacci_sphere_directions,
    has_x_mirror_symmetry,
    has_y_mirror_symmetry,
    has_z_mirror_symmetry,
    isotropic_voigt_3d,
    mandel_speed_bounds_3d,
    matrix_to_voigt21,
    parse_voigt_3d,
    project_3d_to_2d_plane_strain,
    rotate_voigt_3d,
    rotation_matrix_y,
    validate_tensor_3d,
    voigt21_to_matrix,
    voigt_to_tensor4,
)
from wavesimfem.geometry_spec import parse_irregular_spec
from wavesimfem.materials import (
    compute_mesh_layout,
    element_operator_bounds,
    preflight_estimate,
    restricted_field_dof_counts,
    structure_from_config,
)


def _triclinic_pd_tensor() -> np.ndarray:
    """Deterministic positive-definite fully populated 21-constant triclinic stiffness [Pa]."""
    rng = np.random.default_rng(2026)
    a = rng.normal(size=(6, 6))
    mat = (a.T @ a + 4.0 * np.eye(6)) * 1.0e10
    return 0.5 * (mat + mat.T)


def _orthotropic_cfrp_tensor() -> np.ndarray:
    """Typical unidirectional CFRP orthotropic 6x6 stiffness [Pa] aligned with x."""
    c = np.zeros((6, 6), dtype=np.float64)
    c[0, 0] = 143.8e9
    c[1, 1] = 13.3e9
    c[2, 2] = 13.3e9
    c[0, 1] = c[1, 0] = 6.2e9
    c[0, 2] = c[2, 0] = 6.2e9
    c[1, 2] = c[2, 1] = 6.5e9
    c[3, 3] = 3.4e9
    c[4, 4] = 5.7e9
    c[5, 5] = 5.7e9
    return c


def _base_3d_layered_cfg(**overrides) -> dict:
    cfg: dict = {
        "solver": {
            "type": "explicit",
            "CFL": 0.5,
            "device": "cpu",
            "integrator": "rk4",
            "duration": 1.0e-5,
        },
        "geometry": {
            "dimension": 3,
            "sensing_length": 0.02,
            "absorb_length": 0.005,
            "sensing_width": 0.01,
            "absorb_width": 0.005,
        },
        "structure": {
            "mode": "1_layer",
            "single_layer": {
                "name": "Aluminum",
                "thickness": 2.0e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70.0e9,
                "nu": 0.33,
            },
        },
        "excitation": {
            "source_kind": "traction",
            "source_type": "ricker",
            "f_center": 5.0e5,
            "excitation_width": 2.0e-3,
            "source_fx": 0.0,
            "source_fy": 1.0,
            "source_fz": 0.0,
        },
        "mesh": {
            "nx": 16,
            "ny_per_region": [2],
            "nz": 8,
            "degree": 2,
        },
        "sensors": {
            "n_sensors": 5,
            "sensor_offset": 0.002,
            "sensor_pitch": 0.002,
        },
        "postprocess": {"run_postprocess": False},
        "output": {"quick_plot": False, "write_vtk": False},
    }
    for section, updates in overrides.items():
        if section in ("structure", "sensors", "excitation") and isinstance(updates, dict):
            cfg[section] = copy.deepcopy(updates)
        elif isinstance(updates, dict) and isinstance(cfg.get(section), dict):
            cfg[section].update(updates)
        else:
            cfg[section] = updates
    return cfg


# ---------------------------------------------------------------------------
# Gate V0.1: 3D Constitutive Elasticity, Bond Rotation & 3x3 Christoffel
# ---------------------------------------------------------------------------
class TestGateV01Constitutive3D:
    def test_voigt21_and_6x6_roundtrip_and_2d_projection(self):
        c_iso = isotropic_voigt_3d(70.0e9, 0.33)
        v21 = matrix_to_voigt21(c_iso)
        assert v21.shape == (21,)
        np.testing.assert_allclose(voigt21_to_matrix(v21), c_iso, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(parse_voigt_3d(v21.tolist()), c_iso, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(parse_voigt_3d(c_iso.tolist()), c_iso, atol=0.0, rtol=0.0)

        # Exact 2D plane-strain projection (0, 1, 5)
        mu = 70.0e9 / (2.0 * 1.33)
        lam = 70.0e9 * 0.33 / (1.33 * 0.34)
        c2d_expected = np.array(
            [[lam + 2 * mu, lam, 0.0], [lam, lam + 2 * mu, 0.0], [0.0, 0.0, mu]]
        )
        np.testing.assert_allclose(
            project_3d_to_2d_plane_strain(c_iso), c2d_expected, rtol=0.0, atol=0.0
        )

    def test_bond_rotation_exact_4th_order_and_invariants(self):
        c_tri = _triclinic_pd_tensor()
        r = bunge_zxz_rotation_matrix(37.5, 61.2, -19.8)
        np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-15)
        assert np.isclose(np.linalg.det(r), 1.0, atol=1e-15)

        c_rot = rotate_voigt_3d(c_tri, r)
        # Exact 4th-order tensor contraction check
        c4 = voigt_to_tensor4(c_tri)
        c4_rot_ref = np.einsum("ip,jq,kr,ls,pqrs->ijkl", r, r, r, r, c4)
        c4_rot_bond = voigt_to_tensor4(c_rot)
        rel_err = np.max(np.abs(c4_rot_bond - c4_rot_ref)) / np.max(np.abs(c4_rot_ref))
        assert rel_err < 1e-14

        # Mandel eigenvalues and 3x3 Christoffel wave speeds are strictly rotation-invariant
        rho = 2700.0
        m_orig = mandel_speed_bounds_3d(c_tri, rho)
        m_rot = mandel_speed_bounds_3d(c_rot, rho)
        np.testing.assert_allclose(m_rot, m_orig, rtol=1e-14, atol=0.0)

        n = np.array([0.3, -0.7, 0.648074069840786])
        n /= np.linalg.norm(n)
        s_orig, p_orig = christoffel_speeds_3d(c_tri, rho, n)
        s_rot, p_rot = christoffel_speeds_3d(c_rot, rho, r @ n)
        np.testing.assert_allclose(s_rot, s_orig, rtol=1e-14, atol=0.0)
        # Polarizations rotate covariantly: p_rot == ± R @ p_orig
        for col in range(3):
            overlap = abs(float(np.dot(p_rot[:, col], r @ p_orig[:, col])))
            assert abs(overlap - 1.0) < 1e-13

        # Group homomorphism: M(R1 @ R2) == M(R1) @ M(R2)
        r2 = rotation_matrix_y(45.0)
        np.testing.assert_allclose(
            bond_matrix(r @ r2), bond_matrix(r) @ bond_matrix(r2), atol=1e-14
        )

    def test_christoffel_isotropic_exact_and_mirror_symmetry(self):
        rho = 2700.0
        e_mod, nu = 70.0e9, 0.33
        mu = e_mod / (2.0 * (1.0 + nu))
        lam = e_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        c_l = np.sqrt((lam + 2.0 * mu) / rho)
        c_t = np.sqrt(mu / rho)
        c_iso = isotropic_voigt_3d(e_mod, nu)

        for direction in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 2, -3]):
            speeds, pols = christoffel_speeds_3d(c_iso, rho, direction)
            np.testing.assert_allclose(speeds, [c_l, c_t, c_t], rtol=1e-14)
            np.testing.assert_allclose(pols.T @ pols, np.eye(3), atol=1e-14)

        c_min, c_max = christoffel_speed_bounds_3d(c_iso, rho)
        m_min, m_max = mandel_speed_bounds_3d(c_iso, rho)
        np.testing.assert_allclose([c_min, c_max], [c_t, c_l], rtol=1e-14)
        assert m_min <= c_min * (1.0 + 1e-13) and c_max <= m_max * (1.0 + 1e-13)

        # Orthotropic CFRP at 0 deg and 90 deg is mirror-symmetric; at 45 deg it breaks z/x symmetry!
        c_cfrp = _orthotropic_cfrp_tensor()
        assert has_z_mirror_symmetry(c_cfrp)
        assert has_x_mirror_symmetry(c_cfrp)
        assert has_y_mirror_symmetry(c_cfrp)
        c_90 = rotate_voigt_3d(c_cfrp, rotation_matrix_y(90.0))
        assert has_z_mirror_symmetry(c_90)
        assert has_x_mirror_symmetry(c_90)
        c_45 = rotate_voigt_3d(c_cfrp, rotation_matrix_y(45.0))
        assert not has_z_mirror_symmetry(c_45)
        assert not has_x_mirror_symmetry(c_45)
        assert has_y_mirror_symmetry(c_45)  # rotation about y preserves y-mirror symmetry

    def test_tensor_validation_rejects_bad_inputs(self):
        c_iso = isotropic_voigt_3d(70.0e9, 0.33)
        asym = c_iso.copy()
        asym[0, 1] += 1.0e8
        with pytest.raises(ValueError, match="symmetric"):
            validate_tensor_3d(asym, "C")
        indef = c_iso.copy()
        indef[5, 5] = -1.0e9
        with pytest.raises(ValueError, match="positive definite"):
            validate_tensor_3d(indef, "C", positive=True)
        with pytest.raises(ValueError, match="positive semidefinite"):
            validate_tensor_3d(indef, "Cv", positive=False)
        # Zero viscosity matrix is PSD and valid
        assert np.all(validate_tensor_3d(np.zeros((6, 6)), "Cv", positive=False) == 0.0)
        with pytest.raises(ValueError, match="boolean"):
            validate_tensor_3d([True] * 21, "C")
        with pytest.raises(ValueError, match="21"):
            validate_tensor_3d([1.0] * 6, "C")
        # 3x3 Christoffel matrix shape check
        batch = christoffel_matrix_3d(c_iso, np.array([[1, 0, 0], [0, 1, 0]]))
        assert batch.shape == (2, 3, 3)

    def test_bunge_zxz_convention_and_cfrp_orientation(self):
        """[P0-05] Active crystal-to-lab Bunge ZXZ: R = R_z(phi1) @ R_x(Phi) @ R_z(phi2)."""
        from scipy.spatial.transform import Rotation

        for angles in ((0.0, 45.0, 0.0), (35.0, 50.0, 15.0), (-20.0, 72.5, 110.0)):
            r = bunge_zxz_rotation_matrix(*angles)
            r_ref = Rotation.from_euler("ZXZ", list(angles), degrees=True).as_matrix()
            np.testing.assert_allclose(r, r_ref, atol=1e-15)

        # Pure Phi rotation about +x leaves +x-aligned CFRP fiber wave speed unchanged
        c_cfrp = _orthotropic_cfrp_tensor()
        rho = 1600.0
        c_rot = rotate_voigt_3d(c_cfrp, bunge_zxz_rotation_matrix(0.0, 45.0, 0.0))
        speeds, _ = christoffel_speeds_3d(c_rot, rho, [1.0, 0.0, 0.0])
        assert speeds[0] == pytest.approx(np.sqrt(143.8e9 / rho), rel=1e-14)

    def test_constitutive_validation_hardening_and_so3_invariance(self):
        """[P1-01..P1-04, P2-01] Scale-invariant symmetry, rank-5 PD rejection, rho & input guards."""
        import warnings

        # [P1-01] Sub-unity asymmetric tensor must be rejected
        small_asym = np.eye(6) * 1.0e-12
        small_asym[0, 1] = 1.0e-12
        with pytest.raises(ValueError, match="symmetric"):
            parse_voigt_3d(small_asym, "Cv")
        # All-zero remains valid
        assert np.all(parse_voigt_3d(np.zeros((6, 6)), "Cv") == 0.0)

        # [P1-02] Rank-5 singular 1e11 Pa tensor must be rejected for positive=True
        q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(6, 6)))
        lam = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]) * 2.0e10
        singular = q @ np.diag(lam) @ q.T
        singular = 0.5 * (singular + singular.T)
        with pytest.raises(ValueError, match="positive definite"):
            validate_tensor_3d(singular, "C", positive=True)
        # Small-scale PD tensor and 1e-8 regularized fluid remain accepted
        assert validate_tensor_3d(np.eye(6) * 1.0e-15, "C", positive=True).shape == (6, 6)

        # [P1-03] christoffel_speed_bounds_3d validates rho & samples upper hemisphere
        c_iso = isotropic_voigt_3d(70.0e9, 0.33)
        for bad_rho in (0.0, -1.0, np.nan, np.inf, True, None):
            with pytest.raises(ValueError, match="rho"):
                christoffel_speed_bounds_3d(c_iso, bad_rho)  # type: ignore[arg-type]
        dirs = fibonacci_sphere_directions(64)
        assert np.all(dirs[13:, 1] >= 0.0)

        # SO(3)-invariant c_L / c_T / c_physical_min across ply angles & Bunge orientations
        c_cfrp = _orthotropic_cfrp_tensor()
        s0 = structure_from_config(
            {
                "dimension": 3,
                "structure_mode": "1_layer",
                "single_layer": {
                    "name": "p0",
                    "thickness": 1e-3,
                    "material_model": "anisotropic",
                    "rho": 1600.0,
                    "C": c_cfrp.tolist(),
                    "ply_angle_deg": 0.0,
                },
            }
        )
        s23 = structure_from_config(
            {
                "dimension": 3,
                "structure_mode": "1_layer",
                "single_layer": {
                    "name": "p23",
                    "thickness": 1e-3,
                    "material_model": "anisotropic",
                    "rho": 1600.0,
                    "C": c_cfrp.tolist(),
                    "ply_angle_deg": 23.0,
                },
            }
        )
        sori = structure_from_config(
            {
                "dimension": 3,
                "structure_mode": "1_layer",
                "single_layer": {
                    "name": "pori",
                    "thickness": 1e-3,
                    "material_model": "anisotropic",
                    "rho": 1600.0,
                    "C": c_cfrp.tolist(),
                    "orientation_deg": [35.0, 50.0, 15.0],
                },
            }
        )
        for key in ("c_L", "c_T", "c_physical_min"):
            assert s23["all_regions"][0][key] == s0["all_regions"][0][key]
            assert sori["all_regions"][0][key] == s0["all_regions"][0][key]

        # [P1-04] Direct-call shape, finiteness, TypeError->ValueError, bool, symmetry guards
        with pytest.raises(ValueError):
            christoffel_speeds_3d(c_iso, 2700.0, 5.0)  # type: ignore[arg-type]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError):
                christoffel_speeds_3d(c_iso, 2700.0, [np.inf, 0.0, 0.0])
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        with pytest.raises(ValueError):
            parse_voigt_3d([[None] * 6] * 6, "C")
        with pytest.raises(ValueError, match="boolean"):
            parse_voigt_3d(np.array([True] * 21, dtype=object), "C")
        with pytest.raises(ValueError, match="boolean"):
            voigt21_to_matrix([True] + [1.0] * 20)
        with pytest.raises(ValueError, match="orientation_deg"):
            structure_from_config(
                {
                    "dimension": 3,
                    "structure_mode": "1_layer",
                    "single_layer": {
                        "name": "bad",
                        "thickness": 1e-3,
                        "material_model": "anisotropic",
                        "rho": 1600.0,
                        "C": c_cfrp.tolist(),
                        "orientation_deg": [10.0, None, 30.0],
                    },
                }
            )
        asym = c_iso.copy()
        asym[0, 1] += 2.0e10
        for fn in (
            lambda m: mandel_speed_bounds_3d(m, 2700.0),
            lambda m: christoffel_matrix_3d(m, [1.0, 0.0, 0.0]),
            lambda m: christoffel_speeds_3d(m, 2700.0, [1.0, 0.0, 0.0]),
            lambda m: rotate_voigt_3d(m, np.eye(3)),
            has_z_mirror_symmetry,
        ):
            with pytest.raises(ValueError, match="symmetric"):
                fn(asym)
        inf_mat = c_iso.copy()
        inf_mat[0, 0] = np.inf
        with pytest.raises(ValueError, match="finite"):
            has_z_mirror_symmetry(inf_mat)

        # [P2-01] 3D acoustic fluid populates z_mirror_symmetric & x_mirror_symmetric
        sf = structure_from_config(
            {
                "dimension": 3,
                "structure_mode": "1_layer",
                "single_layer": {
                    "name": "Water",
                    "thickness": 5e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
            }
        )
        assert sf["all_regions"][0]["z_mirror_symmetric"] is True
        assert sf["all_regions"][0]["x_mirror_symmetric"] is True

    def test_restricted_dof_counts_ignores_inactive_phase_periodic(self):
        """[P0-06] Inactive-phase periodic entries never wrap active-phase DOF counts."""
        cfg = parse_and_resolve_config(custom_cfg=_base_3d_layered_cfg())
        summary = structure_from_config(cfg)
        layout = compute_mesh_layout(cfg, summary)
        base_dofs = restricted_field_dof_counts(summary, layout, 2, cfg=cfg)
        cfg_stale = copy.deepcopy(cfg)
        cfg_stale["acoustic_boundaries"]["left"] = "periodic"
        cfg_stale["acoustic_boundaries"]["right"] = "periodic"
        stale_dofs = restricted_field_dof_counts(summary, layout, 2, cfg=cfg_stale)
        assert stale_dofs == base_dofs


# ---------------------------------------------------------------------------
# Gate V0.5: Strict 3D Schema, Even-n Periodic, 6-Face Conflicts, Implicit Cap
# ---------------------------------------------------------------------------
class TestGateV05SchemaAndValidation3D:
    def test_valid_3d_layered_config_and_preflight(self):
        cfg = parse_and_resolve_config(custom_cfg=_base_3d_layered_cfg())
        assert cfg["dimension"] == 3
        assert cfg["nz"] == 8
        assert cfg["source_z"] == pytest.approx(0.01)
        assert cfg["sensor_z"] == pytest.approx(0.01)
        assert set(cfg["acoustic_boundaries"]) == {
            "top",
            "bottom",
            "left",
            "right",
            "back",
            "front",
        }
        assert set(cfg["solid_boundaries"]) == {"top", "bottom", "left", "right", "back", "front"}

        est = preflight_estimate(cfg, rank=1)
        assert est["dimension"] == 3
        assert est["nz"] == 8
        assert est["total_elements"] == 16 * 2 * 8
        assert est["engine_est"] == "matrix_free"
        assert est["quadrature"] == "gll"
        assert est["sensor_components_est"] == 3
        # Exact 3D unconstrained Q2 solid DOF count: 3 * (2*16+1) * (2*2+1) * (2*8+1) = 3*33*5*17 = 8415
        assert est["ndofs_est"] == 3 * 33 * 5 * 17

    def test_3d_allows_zero_sponge_for_bounded_and_periodic_elastic(self):
        cfg_dict = _base_3d_layered_cfg(
            geometry={
                "dimension": 3,
                "sensing_length": 0.01,
                "absorb_length": 0.0,
                "sensing_width": 0.01,
                "absorb_width": 0.0,
            },
            solid_boundaries={"back": "periodic", "front": "periodic"},
            excitation={
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 5.0e5,
                "excitation_width": 1.0e-3,
                "spatial_profile": "line_z",
                "source_fx": 0.0,
                "source_fy": 1.0,
                "source_fz": 0.0,
            },
            mesh={"nx": 8, "ny_per_region": [2], "nz": 4, "degree": 3},
            sensors={"n_sensors": 3, "sensor_offset": 0.001, "sensor_pitch": 0.001},
        )
        cfg = parse_and_resolve_config(custom_cfg=cfg_dict)
        summary = structure_from_config(cfg)
        layout = compute_mesh_layout(cfg, summary)
        dofs = restricted_field_dof_counts(summary, layout, 3, cfg=cfg)
        # Periodic z: Nz = nz * p = 4 * 3 = 12 (not 13)
        assert dofs["displacement"] == 3 * (8 * 3 + 1) * (2 * 3 + 1) * (4 * 3)
        bk, bc = element_operator_bounds(cfg, summary, layout)
        assert bk > 0.0 and bc == 0.0

    @pytest.mark.parametrize(
        "axis_side,n_key,bad_n",
        [
            (("left", "right"), "nx", 7),
            (("left", "right"), "nx", 1),
            (("back", "front"), "nz", 5),
            (("back", "front"), "nz", 1),
        ],
    )
    def test_periodic_rejects_odd_element_count(self, axis_side, n_key, bad_n):
        s0, s1 = axis_side
        cfg_dict = _base_3d_layered_cfg(
            geometry={
                "dimension": 3,
                "sensing_length": 0.01,
                "absorb_length": 0.0,
                "sensing_width": 0.01,
                "absorb_width": 0.0,
            },
            solid_boundaries={s0: "periodic", s1: "periodic"},
            excitation={
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 5.0e5,
                "excitation_width": 1.0e-3,
                "spatial_profile": "uniform",
                "source_fx": 0.0,
                "source_fy": 1.0,
                "source_fz": 0.0,
            },
            mesh={"nx": 8, "ny_per_region": [2], "nz": 4, "degree": 2},
            sensors={"n_sensors": 3, "sensor_offset": 0.001, "sensor_pitch": 0.001},
        )
        cfg_dict["mesh"][n_key] = bad_n
        with pytest.raises(ValueError, match="even element count"):
            parse_and_resolve_config(custom_cfg=cfg_dict)

    def test_periodic_rejects_mismatched_sides_nonzero_sponge_and_vertical(self):
        # Mismatched back/front
        cfg_mismatch = _base_3d_layered_cfg(
            geometry={
                "dimension": 3,
                "sensing_length": 0.02,
                "absorb_length": 0.0,
                "sensing_width": 0.01,
                "absorb_width": 0.0,
            },
            solid_boundaries={"back": "periodic", "front": "free"},
        )
        with pytest.raises(ValueError, match="both 'back' and 'front'"):
            parse_and_resolve_config(custom_cfg=cfg_mismatch)

        # Nonzero sponge on periodic axis
        cfg_sponge = _base_3d_layered_cfg(
            solid_boundaries={"back": "periodic", "front": "periodic"},
            excitation={
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 5.0e5,
                "excitation_width": 1.0e-3,
                "spatial_profile": "line_z",
                "source_fx": 0.0,
                "source_fy": 1.0,
                "source_fz": 0.0,
            },
        )
        with pytest.raises(ValueError, match="absorb_width == 0"):
            parse_and_resolve_config(custom_cfg=cfg_sponge)

        # Vertical periodic rejected
        cfg_vert = _base_3d_layered_cfg(solid_boundaries={"top": "periodic", "bottom": "periodic"})
        with pytest.raises(ValueError, match="vertical face"):
            parse_and_resolve_config(custom_cfg=cfg_vert)

    def test_periodic_seam_decay_and_6face_conflicts(self):
        # Gaussian too wide for narrow periodic z-strip fails seam decay check
        cfg_seam = _base_3d_layered_cfg(
            geometry={
                "dimension": 3,
                "sensing_length": 0.02,
                "absorb_length": 0.0,
                "sensing_width": 0.004,
                "absorb_width": 0.0,
            },
            solid_boundaries={"back": "periodic", "front": "periodic"},
            excitation={
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 5.0e5,
                "excitation_width": 2.0e-3,
                "spatial_profile": "gaussian",
                "source_fx": 0.0,
                "source_fy": 1.0,
                "source_fz": 0.0,
            },
        )
        with pytest.raises(ValueError, match="decay to < 1e-12"):
            parse_and_resolve_config(custom_cfg=cfg_seam)

        # Traction conflicting with roller_y on top face
        cfg_roller = _base_3d_layered_cfg(solid_boundaries={"top": "roller_y"})
        with pytest.raises(ValueError, match="constrained DOF"):
            parse_and_resolve_config(custom_cfg=cfg_roller)

        # Tangential traction (fx=1, fy=0) on top face with roller_y IS valid
        cfg_roller_ok = _base_3d_layered_cfg(
            solid_boundaries={"top": "roller_y"},
            excitation={
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 5.0e5,
                "excitation_width": 2.0e-3,
                "source_fx": 1.0,
                "source_fy": 0.0,
                "source_fz": 0.0,
            },
        )
        assert (
            parse_and_resolve_config(custom_cfg=cfg_roller_ok)["solid_boundaries"]["top"]
            == "roller_y"
        )

        # 3D acoustic_pressure on top touching pressure_release on back (4th adjacent face!)
        cfg_fluid = _base_3d_layered_cfg(
            structure={
                "mode": "1_layer",
                "single_layer": {
                    "name": "Water",
                    "thickness": 5.0e-3,
                    "material_model": "fluid",
                    "rho": 1000.0,
                    "c": 1480.0,
                },
            },
            acoustic_boundaries={"top": "rigid", "back": "pressure_release"},
            excitation={
                "source_kind": "acoustic_pressure",
                "source_amplitude": 1.0e5,
                "source_boundary": "top",
                "source_type": "ricker",
                "f_center": 5.0e5,
                "excitation_width": 2.0e-3,
            },
        )
        with pytest.raises(ValueError, match="pressure-release"):
            parse_and_resolve_config(custom_cfg=cfg_fluid)

        # source_orientation="tangent" rejected in 3D
        cfg_tan = _base_3d_layered_cfg(
            excitation={
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 5.0e5,
                "excitation_width": 2.0e-3,
                "source_orientation": "tangent",
                "source_fx": 0.0,
                "source_fy": 1.0,
                "source_fz": 0.0,
            }
        )
        with pytest.raises(ValueError, match="ambiguous in 3D"):
            parse_and_resolve_config(custom_cfg=cfg_tan)

    def test_3d_implicit_degree_cap_and_v15_structured_caps(self):
        # 3D implicit Q3 rejected
        cfg_imp_q3 = _base_3d_layered_cfg(
            solver={"type": "implicit", "duration": 1.0e-5, "device": "cpu"},
            mesh={"nx": 8, "ny_per_region": [2], "nz": 4, "degree": 3},
        )
        with pytest.raises(ValueError, match="degree <= 2"):
            parse_and_resolve_config(custom_cfg=cfg_imp_q3)

        # 3D implicit Q2 accepted
        cfg_imp_q2 = _base_3d_layered_cfg(
            solver={
                "type": "implicit",
                "duration": 1.0e-5,
                "device": "cpu",
                "implicit_solver": "pcg",
                "implicit_precond": "block_jacobi",
                "implicit_tol": 1e-10,
            },
            mesh={"nx": 8, "ny_per_region": [2], "nz": 4, "degree": 2},
        )
        resolved = parse_and_resolve_config(custom_cfg=cfg_imp_q2)
        assert resolved["implicit_solver"] == "pcg"
        assert resolved["implicit_precond"] == "block_jacobi"

        # 3D structured central_diff & horizontal-slab subcycling are fully supported in v1.5.0
        r_cd2 = parse_and_resolve_config(
            custom_cfg=_base_3d_layered_cfg(
                solver={"type": "explicit", "CFL": 0.5, "integrator": "central_diff"}
            )
        )
        assert r_cd2["integrator"] == "central_diff"
        r_lts = parse_and_resolve_config(
            custom_cfg=_base_3d_layered_cfg(
                solver={"type": "explicit", "CFL": 0.5, "subcycling": 2}
            )
        )
        assert r_lts["subcycling"] == 2
        with pytest.raises(ValueError, match="subcycling"):
            parse_and_resolve_config(
                custom_cfg=_base_3d_layered_cfg(
                    solver={
                        "type": "explicit",
                        "CFL": 0.5,
                        "integrator": "central_diff",
                        "subcycling": 2,
                    }
                )
            )

    def test_3d_anisotropic_ply_rotation_and_2d_rejects_3d_keys(self):
        c_cfrp = _orthotropic_cfrp_tensor()
        cfg_rot = _base_3d_layered_cfg(
            structure={
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "Ply0",
                        "thickness": 0.5e-3,
                        "material_model": "anisotropic",
                        "rho": 1600.0,
                        "C": matrix_to_voigt21(c_cfrp).tolist(),
                        "ply_angle_deg": 0.0,
                    },
                    {
                        "name": "Ply45",
                        "thickness": 0.5e-3,
                        "material_model": "anisotropic",
                        "rho": 1600.0,
                        "C": c_cfrp.tolist(),
                        "ply_angle_deg": 45.0,
                    },
                ],
            },
            mesh={"nx": 8, "ny_per_region": [1, 1], "nz": 4, "degree": 2},
        )
        resolved = parse_and_resolve_config(custom_cfg=cfg_rot)
        summary = structure_from_config(resolved)
        assert summary["all_regions"][0]["z_mirror_symmetric"] is True
        assert summary["all_regions"][1]["z_mirror_symmetric"] is False

        # 2D rejects 3D-only keys cleanly
        cfg_2d_bad = copy.deepcopy(_base_3d_layered_cfg())
        cfg_2d_bad["geometry"]["dimension"] = 2
        with pytest.raises(ValueError, match="dimension=3"):
            parse_and_resolve_config(custom_cfg=cfg_2d_bad)

    def test_3d_unstructured_geometry_spec_and_sensor_layouts(self):
        cfg_u = {
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1e-5},
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "parametric_defect",
                "element_type": "tet",
                "degree": 2,
                "lumping": "cjt",
                "mesh_size": 2.0e-3,
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "sphere",
                        "material_model": "isotropic",
                        "rho": 2700.0,
                        "E": 70.0e9,
                        "nu": 0.33,
                    },
                    {
                        "name": "water",
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c": 1480.0,
                    },
                ],
                "parametric": {
                    "geometry": "sphere_in_fluid",
                    "radius_sphere": 0.01,
                    "radius_outer": 0.05,
                },
            },
            "absorbing_boundaries": {
                "type": "spherical",
                "radial": {"center": [0.0, 0.0, 0.0], "r_in": 0.03, "r_out": 0.05},
            },
            "excitation": {
                "source_kind": "acoustic_volume",
                "source_amplitude": 1.0,
                "source_region": "water",
                "source_center": [-0.02, 0.0, 0.0],
                "excitation_width": 2.0e-3,
                "f_center": 2.0e5,
            },
            "sensors": {
                "observable": "pressure",
                "layout": {
                    "type": "sphere",
                    "center": [0.0, 0.0, 0.0],
                    "radius": 0.02,
                    "n_fibonacci": 32,
                },
            },
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False},
        }
        resolved = parse_and_resolve_config(custom_cfg=cfg_u)
        summary = structure_from_config(resolved)
        spec = parse_irregular_spec(resolved, summary["all_regions"])
        assert spec.dim == 3
        assert spec.element_type == "tet"
        assert spec.lumping == "cjt"
        assert spec.sponge.kind == "spherical"
        assert spec.sensors.coords.shape == (32, 3)
        np.testing.assert_allclose(np.linalg.norm(spec.sensors.coords, axis=1), 0.02, rtol=1e-13)

        # Tet10 row-sum lumping rejected
        cfg_bad_lump = copy.deepcopy(cfg_u)
        cfg_bad_lump["mesh"]["lumping"] = "row_sum"
        with pytest.raises(ValueError, match="negative vertex weights"):
            parse_and_resolve_config(custom_cfg=cfg_bad_lump)

        # 3D grid sensor layout check
        cfg_grid = _base_3d_layered_cfg(
            sensors={
                "layout": {
                    "type": "grid",
                    "origin": [0.006, 2.0e-3, 0.006],
                    "axis1": [0.01, 0.0, 0.0],
                    "axis2": [0.0, 0.0, 0.008],
                    "n1": 4,
                    "n2": 3,
                }
            }
        )
        r_grid = parse_and_resolve_config(custom_cfg=cfg_grid)
        assert r_grid["n_sensors"] == 12

    def test_cli_flags_and_dry_run_3d(self, tmp_path):
        parser = build_parser()
        args = parser.parse_args(
            [
                "-c",
                "dummy.yaml",
                "--dimension",
                "3",
                "--vtk-mode",
                "slices",
                "--implicit-solver",
                "minres",
                "--implicit-precond",
                "schur",
            ]
        )
        assert args.dimension == 3
        assert args.vtk_mode == "slices"
        assert args.implicit_solver == "minres"
        assert args.implicit_precond == "schur"

        cfg_path = tmp_path / "plate_3d.yaml"
        dump_config(_base_3d_layered_cfg(), cfg_path)
        cli_main(["-c", str(cfg_path), "--dry-run"])

    def test_archive_schema_v2_3d_packaging_and_harness_helpers(self):
        assert (
            observable_history_keys("displacement", 3) == OBSERVABLE_HISTORY_KEYS_3D["displacement"]
        )
        assert observable_history_keys("particle_velocity", 3) == (
            "sensor_data_vx",
            "sensor_data_vy",
            "sensor_data_vz",
        )
        cfg = parse_and_resolve_config(custom_cfg=_base_3d_layered_cfg())
        summary = structure_from_config(cfg)
        layout = compute_mesh_layout(cfg, summary)
        dummy_model = SimpleNamespace(
            dim=3,
            cfg=cfg,
            summary=summary,
            layout=layout,
            field_layout=False,
            is_unstructured=False,
            sensor_x=np.linspace(0.006, 0.014, 5),
            sensor_y=2.0e-3,
            sensor_z=0.01,
            load_y=2.0e-3,
            ndofs_global=8415,
        )
        t = np.linspace(0.0, 1e-5, 4)
        res = package_solve_result(
            dummy_model,
            times=t,
            histories=[np.zeros((4, 5)), np.ones((4, 5)), 2.0 * np.ones((4, 5))],
            dt=1e-6,
            n_steps=10,
            setup_seconds=0.1,
            loop_seconds=0.2,
            runtime={"sample_stride": 1},
        )
        assert res.sensor_data_z is not None and res.sensor_data_z.shape == (4, 5)
        af = archive_fields(dummy_model)
        assert af["dimension"] == 3
        assert af["nz"] == 8
        assert af["sensor_coords"].shape == (5, 3)

        # Harness utility sanity checks
        slope = assert_convergence_order([0.5, 0.25, 0.125], [1e-1, 6.25e-3, 3.90625e-4], 4.0)
        assert slope == pytest.approx(4.0, abs=1e-12)
        assert_energy_monotone([1.0, 0.99, 0.98, 0.97])
        assert_parity(np.array([1.0, 2.0]), np.array([1.0 + 1e-13, 2.0 - 1e-13]))
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        assert_vtk_node_bijection(
            pts, pts, np.array([[0, 1, 2, 3]]), expected_cell_coords=pts[None]
        )


def test_2d_normalize_region_rejects_rank_deficient_high_scale_and_bool():
    """[MAT-F003] 2D anisotropic _normalize_region rejects rank-2 1e11 Pa singular tensors & bools."""
    from wavesimfem.materials import _normalize_region

    q, _ = np.linalg.qr(np.random.default_rng(4).normal(size=(3, 3)))
    m = q @ np.diag([0.0, 1.0e11, 2.0e11]) @ q.T
    m = 0.5 * (m + m.T)
    voigt = [m[0, 0], m[0, 1], m[0, 2], m[1, 1], m[1, 2], m[2, 2]]
    with pytest.raises(ValueError, match="positive definite"):
        _normalize_region(
            {
                "name": "sing",
                "thickness": 1e-3,
                "material_model": "anisotropic",
                "rho": 2700.0,
                "C": voigt,
            },
            "sing",
            "Plate",
            False,
            None,
            0.0,
            dim=2,
        )
    with pytest.raises(ValueError, match="six finite numbers"):
        _normalize_region(
            {
                "name": "bool_c",
                "thickness": 1e-3,
                "material_model": "anisotropic",
                "rho": 2700.0,
                "C": [True, False, False, True, False, True],
            },
            "bool_c",
            "Plate",
            False,
            None,
            0.0,
            dim=2,
        )


def test_constitutive_and_layout_direct_helper_guards():
    """[MAT-F005] Direct helper guards reject bools, overflows, invalid c_L, and ill-conditioned nu."""
    from wavesimfem.errors import ConfigError
    from wavesimfem.materials import _normalize_region, compute_rayleigh_speed

    with pytest.raises(ValueError, match="numeric"):
        isotropic_voigt_3d(True, False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="overflowed"):
        isotropic_voigt_3d(1.0e308, 0.49)

    with pytest.raises(ValueError, match="c_L"):
        compute_rayleigh_speed(3000.0, c_L=-500.0, nu=0.33)
    with pytest.raises(ValueError, match="c_L"):
        compute_rayleigh_speed(3000.0, c_L=3100.0, nu=0.33)

    cfg = parse_and_resolve_config(custom_cfg=_base_3d_layered_cfg())
    summary = structure_from_config(cfg)
    bad_cfg = dict(cfg, nz=True)
    with pytest.raises(ValueError, match=r"mesh\.nz"):
        compute_mesh_layout(bad_cfg, summary)

    with pytest.raises(ConfigError, match="ill-conditioned"):
        _normalize_region(
            {
                "name": "near_incomp",
                "thickness": 1e-3,
                "material_model": "isotropic",
                "rho": 2700.0,
                "E": 70e9,
                "nu": 0.5 - 1e-13,
            },
            "near_incomp",
            "Plate",
            False,
            None,
            0.0,
            dim=3,
        )
