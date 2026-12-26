"""Gate G2 analytical oracles: Faran 2D cylinder and 3D sphere scattering convergence.

Verifies zero-free-parameter unscaled transient elastic scattering waveforms across
3 curved quadratic mesh resolutions against exact Faran modal synthesis:
  - 2D elastic aluminium cylinder in water (curved Quad9): O(h^4) within +-0.3, final L2 < 0.2%
  - 3D elastic aluminium sphere in water (curved O-grid Hex27): O(h^4) within +-0.3, final L2 < 1.0%
"""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest
from tests.verification.oracles._helpers import assert_convergence_order_band

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import select_device
from wavesimfem.scattering import (
    faran_transient_monopole_pressure,
    faran_transient_sphere_monopole_pressure,
)
from wavesimfem.solvers import build_problem, solve_explicit_csr

_HAS_GMSH = importlib.util.find_spec("gmsh") is not None
_HAS_CUDA = select_device("auto", log_func=None).is_gpu

_RHO_S = 2700.0
_E_S = 70.0e9
_NU_S = 0.33
_MU_S = _E_S / (2.0 * (1.0 + _NU_S))
_LAM_S = _E_S * _NU_S / ((1.0 + _NU_S) * (1.0 - 2.0 * _NU_S))
_C_L = math.sqrt((_LAM_S + 2.0 * _MU_S) / _RHO_S)
_C_T = math.sqrt(_MU_S / _RHO_S)
_RHO_F = 1000.0
_C_F = 1500.0


@pytest.mark.slow
@pytest.mark.skipif(not _HAS_GMSH, reason="gmsh is required for 2D Faran cylinder oracle")
def test_oracle_faran_2d_cylinder_convergence_order() -> None:
    """2D curved Quad9 elastic aluminium cylinder scattering converges at O(h^4)."""
    a = 5.0e-3
    f0 = 200.0e3
    dev = select_device("auto", log_func=None)

    hs: list[float] = []
    errs: list[float] = []
    for h in (2.0e-3, 1.5e-3, 1.1e-3):
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "CFL": 0.75,
                    "step_bound": "certified",
                    "duration": 26.0e-6,
                    "device": dev.device,
                    "record_energy": False,
                },
                "structure": {
                    "mode": "custom_mesh",
                    "regions": [
                        {
                            "name": "cylinder",
                            "material_model": "isotropic",
                            "rho": _RHO_S,
                            "E": _E_S,
                            "nu": _NU_S,
                        },
                        {
                            "name": "fluid",
                            "material_model": "fluid",
                            "rho": _RHO_F,
                            "c": _C_F,
                        },
                    ],
                    "parametric": {
                        "geometry": "cylinder_in_fluid",
                        "radius_cylinder": a,
                        "radius_outer": 42.0e-3,
                        "radius_inner_sponge": 24.0e-3,
                        "h_cylinder": h,
                        "h_fluid": h,
                        "h_outer": 1.6 * h,
                    },
                },
                "mesh": {"source": "parametric_defect", "element_type": "quad", "degree": 2},
                "absorbing_boundaries": {
                    "type": "radial",
                    "radial": {"center": [0.0, 0.0], "r_in": 24.0e-3, "r_out": 42.0e-3},
                },
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_type": "ricker",
                    "f_center": f0,
                    "source_amplitude": 1.0,
                    "source_center": [-15.0e-3, 0.0],
                    "excitation_width": 3.5e-3,
                    "source_region": "fluid",
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "fluid",
                    "layout": {
                        "type": "circle",
                        "center": [0.0, 0.0],
                        "radius": 10.0e-3,
                        "n_sensors": 12,
                    },
                    "sample_rate": "10 MHz",
                },
                "postprocess": {"run_postprocess": False},
            }
        )
        model = build_problem(cfg)
        res = solve_explicit_csr(model, device=dev, quiet=True)
        p_inc, p_scat = faran_transient_monopole_pressure(
            res.times,
            model.sensor_coords,
            source_center=(-15.0e-3, 0.0),
            excitation_width=3.5e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=f0,
            radius=a,
            rho_s=_RHO_S,
            c_L=_C_L,
            c_T=_C_T,
            rho_f=_RHO_F,
            c_f=_C_F,
        )
        p_ref = p_inc + p_scat
        assert float(np.linalg.norm(p_scat) / np.linalg.norm(p_ref)) > 0.15
        rel_l2 = float(
            np.linalg.norm(res.histories["sensor_data_pressure"] - p_ref) / np.linalg.norm(p_ref)
        )
        hs.append(h)
        errs.append(rel_l2)

    assert_convergence_order_band(
        hs,
        errs,
        4.0,
        tol=0.3,
        tol_high=1.2,
        max_final_err=0.002,
        label="Faran 2D cylinder Quad9",
    )


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(not (_HAS_GMSH and _HAS_CUDA), reason="3D Faran oracle requires gmsh and CUDA")
def test_oracle_faran_3d_sphere_convergence_order() -> None:
    """3D curved O-grid Hex27 elastic aluminium sphere scattering converges at O(h^4)."""
    a = 5.0e-3
    f0 = 120.0e3
    r_rec = 10.0e-3
    r_src = 16.0e-3
    angles = np.linspace(0.0, math.pi, 7)
    sensor_pts = [[r_rec * math.cos(th), r_rec * math.sin(th), 0.0] for th in angles]
    dev = select_device("cuda:0", log_func=None)

    hs_eff: list[float] = []
    errs: list[float] = []
    for h in (2.8e-3, 2.2e-3, 1.75e-3):
        cfg = parse_and_resolve_config(
            custom_cfg={
                "geometry": {"dimension": 3},
                "mesh": {
                    "source": "parametric_defect",
                    "element_type": "hex",
                    "degree": 2,
                    "lumping": "gll",
                    "mesh_size": h,
                },
                "structure": {
                    "mode": "custom_mesh",
                    "parametric": {
                        "geometry": "sphere_in_fluid",
                        "radius_sphere": a,
                        "radius_outer": 42.0e-3,
                        "radius_inner_sponge": 24.0e-3,
                        "h_sphere": h,
                        "h_fluid": h,
                        "h_outer": 1.8 * h,
                    },
                    "regions": [
                        {
                            "name": "sphere",
                            "material_model": "isotropic",
                            "rho": _RHO_S,
                            "E": _E_S,
                            "nu": _NU_S,
                        },
                        {
                            "name": "fluid",
                            "material_model": "fluid",
                            "rho": _RHO_F,
                            "c_fluid": _C_F,
                        },
                    ],
                },
                "acoustic_boundaries": {"outer": "radiation"},
                "absorbing_boundaries": {
                    "type": "radial",
                    "radial": {"center": [0.0, 0.0, 0.0], "r_in": 24.0e-3, "r_out": 42.0e-3},
                },
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_type": "ricker",
                    "f_center": f0,
                    "source_amplitude": 1.0,
                    "source_center": [-r_src, 0.0, 0.0],
                    "excitation_width": 4.5e-3,
                    "source_region": "fluid",
                },
                "sensors": {
                    "observable": "pressure",
                    "region": "fluid",
                    "points": sensor_pts,
                },
                "solver": {
                    "type": "explicit",
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "CFL": 0.75,
                    "duration": 28.0e-6,
                    "device": dev.device,
                },
                "postprocess": {"run_postprocess": False},
            }
        )
        model = build_problem(cfg)
        res = solve_explicit_csr(model, device=dev, quiet=True)
        p_inc, p_scat = faran_transient_sphere_monopole_pressure(
            res.times,
            np.asarray(sensor_pts, dtype=np.float64),
            source_center=(-r_src, 0.0, 0.0),
            excitation_width=4.5e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=f0,
            sphere_center=(0.0, 0.0, 0.0),
            radius=a,
            rho_s=_RHO_S,
            c_L=_C_L,
            c_T=_C_T,
            rho_f=_RHO_F,
            c_f=_C_F,
        )
        p_ref = p_inc + p_scat
        assert float(np.linalg.norm(p_scat) / np.linalg.norm(p_ref)) > 0.10
        rel_l2 = float(
            np.linalg.norm(res.histories["sensor_data_pressure"] - p_ref) / np.linalg.norm(p_ref)
        )
        hs_eff.append(float(model.mesh.n_cells) ** (-1.0 / 3.0))
        errs.append(rel_l2)

    assert_convergence_order_band(
        hs_eff,
        errs,
        4.0,
        tol=0.3,
        max_final_err=0.010,
        label="Faran 3D sphere Hex27",
    )
