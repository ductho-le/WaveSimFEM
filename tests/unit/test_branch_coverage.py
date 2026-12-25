"""Behavioral unit tests closing uncovered branches across pure-Python core modules (Gate G6).

Covers genuine error paths, 2D/3D option variants, boundary/degenerate inputs, and
mathematical invariants in:
  - ``wavesimfem.geometry_spec``
  - ``wavesimfem.constitutive_3d``
  - ``wavesimfem.scattering``
  - ``wavesimfem.numerics``
  - ``wavesimfem.storage``
  - ``wavesimfem.sources`` / ``wavesimfem.units`` / ``wavesimfem.device``
  - ``wavesimfem.characterisation`` / ``wavesimfem.vtk_export``
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import scipy.sparse as sp

from wavesimfem.characterisation import PacketRecord, measure_packets, validate_options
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
    lame_voigt_3d,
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
from wavesimfem.device import (
    CPU_DEVICE,
    DeviceInfo,
    DeviceUnavailableError,
    normalize_device_request,
    select_device,
)
from wavesimfem.errors import BackendUnavailableError
from wavesimfem.geometry_spec import (
    generate_sensor_coordinates,
    parse_irregular_spec,
    validate_mesh_source,
)
from wavesimfem.materials import normalize_structure
from wavesimfem.numerics import (
    coupled_spectral_radius,
    csr_row_abs_sums,
    dispersion_spectrum,
    normalize_step_bound,
    operator_bound,
    rk4_half_disk_radius,
    rk4_step,
    rkl2_coefficients,
    rkl2_stage_count,
    sample_stride,
    strang_split_dt_limit,
    time_grid,
    validate_tensor,
    validate_uniform_axis,
)
from wavesimfem.reporting import format_banner_box, print_structure_table, set_verbosity
from wavesimfem.scattering import (
    faran_cylinder_modal_coefficients,
    faran_form_function,
    faran_sphere_form_function,
    faran_sphere_modal_coefficients,
    faran_transient_monopole_pressure,
    faran_transient_sphere_monopole_pressure,
    polar_directivity,
    rigid_cylinder_modal_coefficients,
    rigid_sphere_modal_coefficients,
    subtract_baseline,
)
from wavesimfem.sources import (
    acoustic_waveform,
    acoustic_waveform_vec,
    compile_source,
    describe_source,
    ricker,
    source_delay,
    source_duration,
    source_signal,
    tone_burst,
)
from wavesimfem.storage import (
    ArchiveRecord,
    HistoryStore,
    all_finite_history,
    atomic_output,
    read_archive,
)
from wavesimfem.structure_analysis import (
    axial_christoffel_speeds,
    reference_dispersion,
    structure_profile,
)
from wavesimfem.units import (
    fmt_frequency,
    fmt_length,
    fmt_time,
    observable_unit,
    parse_quantity,
    wavenumber_unit,
)
from wavesimfem.vtk_export import read_vtr_file, read_vtu_file
from wavesimfem.wave_spectra import (
    phase_velocity_spectrum,
    polarization_spectrum,
    polarization_spectrum_3d,
    slowness_spectrum_3d,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _solid_region(name: str = "plate", tag: int | None = None) -> dict[str, Any]:
    reg: dict[str, Any] = {
        "name": name,
        "material_model": "isotropic",
        "rho": 2700.0,
        "E": 70e9,
        "nu": 0.33,
        "is_acoustic": False,
        "is_fluid": False,
        "is_legacy_fluid": False,
    }
    if tag is not None:
        reg["physical_tag"] = tag
    return reg


def _fluid_region(name: str = "fluid", tag: int | None = None) -> dict[str, Any]:
    reg: dict[str, Any] = {
        "name": name,
        "material_model": "fluid",
        "rho": 1000.0,
        "c_fluid": 1500.0,
        "K": 2.25e9,
        "is_acoustic": True,
        "is_fluid": True,
        "is_legacy_fluid": False,
    }
    if tag is not None:
        reg["physical_tag"] = tag
    return reg


def _base_irregular_cfg(dim: int = 2, mesh_source: str = "parametric_defect") -> dict[str, Any]:
    if dim == 3:
        parametric: dict[str, Any] = {
            "geometry": "plate_with_defect_3d",
            "length": 0.02,
            "thickness": 0.004,
            "width": 0.02,
            "h_mesh": 0.004,
        }
        elem = "tet"
    else:
        parametric = {
            "geometry": "plate_with_defect",
            "length": 0.02,
            "thickness": 0.004,
            "h_mesh": 0.004,
        }
        elem = "quad"
    return {
        "dimension": dim,
        "mesh_source": mesh_source,
        "mesh_file": "mesh.msh" if mesh_source in ("msh", "cad") else None,
        "element_type": elem,
        "degree": 2,
        "lumping": "auto",
        "cad_units": "M",
        "unit_scale": 1.0,
        "save_mesh": False,
        "solid_boundaries": {},
        "acoustic_boundaries": {},
        "parametric": parametric if mesh_source == "parametric_defect" else None,
    }


# ---------------------------------------------------------------------------
# 1. geometry_spec.py branches
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_geometry_spec_sensor_layouts_2d_and_3d_and_errors() -> None:
    """Exercise all 2D/3D sensor layout kinds, unit strings, fallback lines, and validation errors."""
    assert validate_mesh_source("parametric-defect") == "parametric_defect"
    with pytest.raises(ValueError, match=r"mesh\.source"):
        validate_mesh_source("unknown_mesh_src")

    # 2D circle & arc with unit-suffixed lengths
    spec_arc = generate_sensor_coordinates(
        {
            "dimension": 2,
            "sensor_layout": {
                "type": "arc",
                "n_sensors": 5,
                "radius": "10 mm",
                "center": ["1 cm", "500 um"],
                "start_deg": 0.0,
                "end_deg": 90.0,
            },
        }
    )
    assert spec_arc.coords.shape == (5, 2)
    assert np.isclose(spec_arc.radius or 0.0, 0.01)

    # 3D circle with normal parallel to x-axis (hits ref=[0,1,0] branch in _orthonormal_basis_from_normal)
    spec_c3 = generate_sensor_coordinates(
        {
            "dimension": 3,
            "sensor_layout": {
                "type": "circle",
                "n_sensors": 8,
                "radius": "5 mm",
                "center": [0.0, 0.0, 0.0],
                "normal": [1.0, 0.0, 0.0],
            },
        }
    )
    assert spec_c3.coords.shape == (8, 3)
    assert np.allclose(spec_c3.coords[:, 0], 0.0, atol=1e-12)

    # 3D line, grid (n1=1 edge & n1>1), and sphere (fibonacci & lat-lon)
    spec_l3 = generate_sensor_coordinates(
        {
            "dimension": 3,
            "sensor_layout": {
                "type": "line",
                "n_sensors": 4,
                "start": [0, 0, 0],
                "end": ["20 mm", "0 m", "10 mm"],
            },
        }
    )
    assert spec_l3.coords.shape == (4, 3)

    spec_g3 = generate_sensor_coordinates(
        {
            "dimension": 3,
            "sensor_layout": {
                "type": "grid",
                "origin": [0, 0, 0],
                "axis1": [0.01, 0, 0],
                "axis2": [0, 0, 0.02],
                "n1": 1,
                "n2": 3,
            },
        }
    )
    assert spec_g3.coords.shape == (3, 3)
    assert spec_g3.grid_shape == (1, 3)

    spec_s_fib = generate_sensor_coordinates(
        {
            "dimension": 3,
            "sensor_layout": {"type": "sphere", "radius": "10 mm", "n_fibonacci": 12},
        }
    )
    assert spec_s_fib.coords.shape == (12, 3)

    spec_s_ll = generate_sensor_coordinates(
        {
            "dimension": 3,
            "sensor_layout": {"type": "sphere", "radius": 0.01, "n_theta": 3, "n_phi": 4},
        }
    )
    assert spec_s_ll.coords.shape == (12, 3)

    # Fallback 1D sensor lines (2D and 3D) + empty fallback
    spec_fb2 = generate_sensor_coordinates(
        {
            "dimension": 2,
            "n_sensors": 3,
            "source_x": 0.0,
            "sensor_offset": 0.01,
            "sensor_pitch": 0.005,
            "sensor_y": 0.002,
        }
    )
    assert spec_fb2.coords.shape == (3, 2)
    spec_fb3 = generate_sensor_coordinates(
        {
            "dimension": 3,
            "n_sensors": 3,
            "source_x": 0.0,
            "sensor_offset": 0.01,
            "sensor_pitch": 0.005,
            "sensor_y": 0.002,
            "sensor_z": 0.003,
        }
    )
    assert spec_fb3.coords.shape == (3, 3)
    spec_empty = generate_sensor_coordinates({"dimension": 2})
    assert spec_empty.coords.shape == (0, 2)

    # Error branches
    bad_cfgs: list[dict[str, Any]] = [
        {"dimension": 2, "sensor_observable": "bogus"},
        {"dimension": 2, "sensor_points": [[0, 0]], "sensor_layout": {"type": "line"}},
        {"dimension": 2, "sensor_points": []},
        {"dimension": 2, "sensor_layout": "not_a_map"},
        {"dimension": 2, "sensor_layout": {"type": "grid"}},
        {"dimension": 2, "sensor_layout": {"type": "sphere"}},
        {"dimension": 2, "sensor_layout": {"type": "unknown_kind"}},
        {
            "dimension": 3,
            "sensor_layout": {"type": "circle", "radius": 0.01, "normal": [0.0, 0.0, 0.0]},
        },
        {
            "dimension": 3,
            "sensor_layout": {
                "type": "grid",
                "origin": [0, 0, 0],
                "axis1": [1, 0, 0],
                "axis2": [0, 0, 1],
                "n1": 2000,
                "n2": 1000,
            },
        },
        {
            "dimension": 3,
            "sensor_layout": {"type": "sphere", "radius": 0.01, "n_theta": 2000, "n_phi": 1000},
        },
        {
            "dimension": 2,
            "n_sensors": 3,
            "sensor_y": 0.0,
            "sensor_pitch": 0.0,
        },
        {
            "dimension": 2,
            "sensor_layout": {"type": "arc", "radius": "not_a_len", "n_sensors": 3},
        },
        {
            "dimension": 2,
            "sensor_layout": {"type": "arc", "radius": -1.0, "n_sensors": 3},
        },
    ]
    for bad in bad_cfgs:
        with pytest.raises(ValueError):
            generate_sensor_coordinates(bad)


@pytest.mark.ci
def test_geometry_spec_sponges_cracks_cad_and_parametric_validation() -> None:
    """Exercise sponge kinds, 2D/3D cracks, CAD maps, lumping rules, and parametric defect checks."""
    regs_2d = [_solid_region("plate", tag=1)]
    regs_3d = [_solid_region("plate", tag=1)]

    # Sponges: box (2D/3D), radial/spherical, cylindrical, regions, and invalid variants
    for dim, sp_cfg in [
        (
            2,
            {
                "absorb_type": "box",
                "absorb_box": {
                    "x_min": 0.0,
                    "x_max": 0.02,
                    "y_min": 0.0,
                    "y_max": 0.01,
                    "left": 0.002,
                },
            },
        ),
        (
            3,
            {
                "absorb_type": "box",
                "absorb_box": {
                    "x_min": 0.0,
                    "x_max": 0.02,
                    "y_min": 0.0,
                    "y_max": 0.01,
                    "z_min": 0.0,
                    "z_max": 0.02,
                    "back": 0.002,
                    "front": 0.002,
                },
            },
        ),
        (
            3,
            {
                "absorb_type": "cylindrical",
                "absorb_radial": {
                    "center": [0, 0, 0],
                    "r_in": 0.01,
                    "r_out": 0.02,
                    "axis": [0, 1, 0],
                },
            },
        ),
        (
            2,
            {
                "absorb_type": "regions",
                "absorb_regions": {
                    "names": ["sponge_a"],
                    "distance_from": "inner",
                    "thickness": "3 mm",
                },
            },
        ),
    ]:
        cfg = _base_irregular_cfg(dim)
        cfg.update(sp_cfg)
        spec = parse_irregular_spec(cfg, regs_3d if dim == 3 else regs_2d)
        assert spec.sponge.kind in ("box", "cylindrical", "regions")

    # Valid 2D & 3D cracks (endpoints, polygon, penny center+radius, fluid_bc=pressure_release)
    cfg_c2 = _base_irregular_cfg(2)
    cfg_c2["cracks"] = [
        {
            "name": "slit",
            "endpoints": [[0.005, 0.002], [0.015, 0.002]],
            "fluid_bc": "pressure_release",
        }
    ]
    spec_c2 = parse_irregular_spec(cfg_c2, regs_2d)
    assert len(spec_c2.cracks) == 1 and len(spec_c2.fluid_boundaries) == 1

    cfg_c3 = _base_irregular_cfg(3)
    cfg_c3["cracks"] = [
        {"name": "penny", "center": [0.01, 0.002, 0.01], "radius": 0.002, "normal": [0, 1, 0]},
        {
            "name": "poly",
            "polygon": [[0.005, 0.002, 0.005], [0.01, 0.002, 0.005], [0.01, 0.002, 0.01]],
        },
    ]
    spec_c3 = parse_irregular_spec(cfg_c3, regs_3d)
    assert len(spec_c3.cracks) == 2

    # Valid CAD entity maps & 3D element aliases
    cfg_cad = _base_irregular_cfg(3, mesh_source="cad")
    cfg_cad["element_type"] = "hexahedron"
    cfg_cad["degree"] = 3
    cfg_cad["region_volumes"] = {"plate": [1]}
    cfg_cad["boundary_surfaces"] = {"top": [2, 3]}
    cfg_cad["solid_boundaries"] = {"bottom": "fixed"}
    cfg_cad["acoustic_boundaries"] = {"outer": "radiation", "ignored": None}
    spec_cad = parse_irregular_spec(cfg_cad, regs_3d)
    assert spec_cad.element_type == "hex" and spec_cad.degree == 3

    # Parametric defects (2D notch/hole/inclusion, 3D hole/spherical_cavity/notch/inclusion, cavities)
    for dim, param in [
        (
            2,
            {
                "geometry": "plate_with_defect",
                "length": 0.02,
                "thickness": 0.004,
                "defect": {
                    "type": "notch",
                    "x_center": 0.01,
                    "width": 0.001,
                    "depth": 0.001,
                    "side": "bottom",
                },
            },
        ),
        (
            2,
            {
                "geometry": "plate_with_defect",
                "length": 0.02,
                "thickness": 0.004,
                "defect": {
                    "type": "hole",
                    "x_center": 0.01,
                    "y_center": 0.002,
                    "rx": 0.001,
                    "ry": 0.0005,
                },
            },
        ),
        (
            3,
            {
                "geometry": "plate_with_defect_3d",
                "length": 0.02,
                "thickness": 0.004,
                "width": 0.02,
                "defect": {
                    "type": "cylindrical_hole",
                    "x_center": 0.01,
                    "z_center": 0.01,
                    "radius": 0.001,
                },
            },
        ),
        (
            3,
            {
                "geometry": "plate_with_defect_3d",
                "length": 0.02,
                "thickness": 0.004,
                "width": 0.02,
                "defect": {
                    "type": "spherical_cavity",
                    "x_center": 0.01,
                    "y_center": 0.002,
                    "z_center": 0.01,
                    "radius": 0.001,
                },
            },
        ),
        (
            3,
            {
                "geometry": "plate_with_defect_3d",
                "length": 0.02,
                "thickness": 0.004,
                "width": 0.02,
                "defect": {
                    "type": "notch",
                    "x_center": 0.01,
                    "width": 0.001,
                    "depth": 0.001,
                    "z_center": 0.01,
                    "z_width": 0.01,
                },
            },
        ),
        (
            2,
            {
                "geometry": "irregular_cavity",
                "width": 1.0,
                "height": 1.0,
                "interface_amplitude": 0.1,
            },
        ),
        (
            3,
            {
                "geometry": "irregular_cavity_3d",
                "width": 1.0,
                "height": 1.0,
                "depth": 1.0,
                "interface_amplitude": 0.05,
            },
        ),
    ]:
        cfg = _base_irregular_cfg(dim)
        cfg["parametric"] = param
        spec = parse_irregular_spec(cfg, regs_3d if dim == 3 else regs_2d)
        assert spec.parametric["geometry"] == param["geometry"]

    # Error branches in parse_irregular_spec
    error_mutations: list[tuple[int, dict[str, Any], list[dict[str, Any]] | None]] = [
        (2, {"mesh_source": "layered"}, None),
        (2, {"mesh_source": "msh", "mesh_file": None}, None),
        (2, {"element_type": "hex"}, None),
        (3, {"element_type": "quad"}, None),
        (2, {"degree": 3}, None),
        (2, {"lumping": "bogus"}, None),
        (2, {"element_type": "triangle", "degree": 2, "lumping": "row_sum"}, None),
        (3, {"element_type": "tet", "degree": 2, "lumping": "row_sum"}, None),
        (2, {"element_type": "triangle", "lumping": "gll"}, None),
        (2, {"element_type": "quad", "degree": 2, "lumping": "cjt"}, None),
        (2, {"cad_units": "KM"}, None),
        (2, {"unit_scale": -1.0}, None),
        (2, {"save_mesh": "yes"}, None),
        (2, {"region_surfaces": "bad"}, None),
        (2, {"region_surfaces": {"plate": []}}, None),
        (2, {"region_surfaces": {"plate": [0]}}, None),
        (2, {"region_surfaces": {"plate": [1]}}, None),  # non-cad rejected
        (3, {"mesh_source": "cad", "mesh_file": "a.step", "region_surfaces": {"plate": [1]}}, None),
        (2, {"mesh_source": "cad", "mesh_file": "a.step", "region_volumes": {"plate": [1]}}, None),
        (2, {}, [_solid_region("dup"), _solid_region("dup")]),
        (2, {}, [_solid_region("a", tag=1), _solid_region("b", tag=1)]),
        (2, {"solid_boundaries": "bad"}, None),
        (2, {"solid_boundaries": {"top": "bogus_bc"}}, None),
        (2, {"acoustic_boundaries": "bad"}, None),
        (2, {"acoustic_boundaries": {"outer": "bogus_bc"}}, None),
        (2, {"absorb_type": "bogus"}, None),
        (2, {"absorb_type": "radial", "absorb_radial": "bad"}, None),
        (2, {"absorb_type": "radial", "absorb_radial": {"r_in": 0.02, "r_out": 0.01}}, None),
        (2, {"absorb_type": "box", "absorb_box": "bad"}, None),
        (
            2,
            {
                "absorb_type": "box",
                "absorb_box": {"x_min": 0.02, "x_max": 0.01, "y_min": 0.0, "y_max": 0.01},
            },
            None,
        ),
        (
            3,
            {
                "absorb_type": "box",
                "absorb_box": {
                    "x_min": 0.0,
                    "x_max": 0.02,
                    "y_min": 0.0,
                    "y_max": 0.01,
                    "z_min": 0.02,
                    "z_max": 0.01,
                },
            },
            None,
        ),
        (2, {"absorb_type": "regions", "absorb_regions": "bad"}, None),
        (
            2,
            {
                "absorb_type": "regions",
                "absorb_regions": {"names": [""], "distance_from": "o", "thickness": 0.001},
            },
            None,
        ),
        (2, {"cracks": [{"name": "c"}]}, None),
        (2, {"cracks": [{"name": "c", "endpoints": [[0, 0]]}]}, None),
        (2, {"cracks": [{"name": "c", "endpoints": [[0, 0], [1, 0]], "open_tips": "bad"}]}, None),
        (2, {"cracks": [{"name": "c", "endpoints": [[0, 0], [1, 0]], "fluid_bc": "bad"}]}, None),
        (3, {"cracks": [{"name": "c", "endpoints": [[0, 0], [1, 0]]}]}, None),
        (3, {"cracks": [{"name": "c", "polygon": [[0, 0, 0], [1, 0, 0]]}]}, None),
        (3, {"cracks": [{"name": "c"}]}, None),
        (
            2,
            {
                "mesh_source": "msh",
                "mesh_file": "a.msh",
                "cracks": [{"name": "c", "endpoints": [[0, 0], [1, 0]]}],
            },
            None,
        ),
        (
            2,
            {
                "parametric": {"geometry": "irregular_cavity"},
                "cracks": [{"name": "c", "endpoints": [[0, 0], [1, 0]]}],
            },
            None,
        ),
        (
            3,
            {
                "parametric": {"geometry": "irregular_cavity_3d"},
                "cracks": [{"name": "c", "center": [0, 0, 0], "radius": 0.001}],
            },
            None,
        ),
        (
            2,
            {
                "parametric": {
                    "geometry": "cylinder_in_fluid",
                    "radius_cylinder": 0.02,
                    "radius_outer": 0.01,
                }
            },
            None,
        ),
        (
            2,
            {
                "parametric": {
                    "geometry": "plate_with_defect",
                    "length": 0.02,
                    "thickness": 0.004,
                    "defect": {"type": "bogus"},
                }
            },
            None,
        ),
        (
            2,
            {
                "parametric": {
                    "geometry": "plate_with_defect",
                    "length": 0.02,
                    "thickness": 0.004,
                    "defect": {
                        "type": "notch",
                        "x_center": 0.01,
                        "width": 0.001,
                        "depth": 0.001,
                        "side": "left",
                    },
                }
            },
            None,
        ),
        (
            2,
            {
                "parametric": {
                    "geometry": "plate_with_defect",
                    "length": 0.02,
                    "thickness": 0.004,
                    "defect": {"type": "hole", "x_center": 0.01},
                }
            },
            None,
        ),
        (
            3,
            {
                "parametric": {
                    "geometry": "plate_with_defect_3d",
                    "length": 0.02,
                    "thickness": 0.004,
                    "width": 0.02,
                    "defect": {"type": "bogus"},
                }
            },
            None,
        ),
        (
            3,
            {
                "parametric": {
                    "geometry": "plate_with_defect_3d",
                    "length": 0.02,
                    "thickness": 0.004,
                    "width": 0.02,
                    "defect": {
                        "type": "notch",
                        "x_center": 0.01,
                        "width": 0.001,
                        "depth": 0.001,
                        "side": "left",
                    },
                }
            },
            None,
        ),
        (
            2,
            {
                "parametric": {
                    "geometry": "irregular_cavity",
                    "height": 1.0,
                    "interface_amplitude": 0.6,
                }
            },
            None,
        ),
        (2, {"parametric": {"geometry": "unknown_geom"}}, None),
        (3, {"parametric": {"geometry": "unknown_geom_3d"}}, None),
    ]
    for dim, updates, custom_regs in error_mutations:
        cfg = _base_irregular_cfg(dim)
        cfg.update(updates)
        with pytest.raises(ValueError):
            parse_irregular_spec(
                cfg, custom_regs if custom_regs is not None else (regs_3d if dim == 3 else regs_2d)
            )


# ---------------------------------------------------------------------------
# 2. constitutive_3d.py branches
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_constitutive_3d_parsing_rotations_symmetries_and_christoffel() -> None:
    """Cover 3D Voigt parsers, Bond rotations, mirror symmetries, Mandel & Christoffel error/batch paths."""
    c_iso = isotropic_voigt_3d(70e9, 0.33)
    v21 = matrix_to_voigt21(c_iso)
    assert np.allclose(voigt21_to_matrix(v21), c_iso)
    assert np.allclose(parse_voigt_3d(c_iso.tolist()), c_iso)
    assert np.allclose(parse_voigt_3d(v21.tolist()), c_iso)
    assert np.allclose(validate_tensor_3d(np.zeros((6, 6)), positive=False), 0.0)
    assert project_3d_to_2d_plane_strain(c_iso).shape == (3, 3)

    # Mirror symmetries on zero, isotropic, and Bond-rotated orthotropic tensors
    assert has_x_mirror_symmetry(np.zeros((6, 6)))
    assert has_y_mirror_symmetry(c_iso)
    assert has_z_mirror_symmetry(c_iso)
    r_y = rotation_matrix_y(35.0)
    r_bunge = bunge_zxz_rotation_matrix(20.0, 40.0, 15.0)
    c_rot = rotate_voigt_3d(lame_voigt_3d(40e9, 25e9), r_y @ r_bunge)
    assert np.allclose(c_rot, c_rot.T)
    assert voigt_to_tensor4(c_iso).shape == (3, 3, 3, 3)

    # Mandel & Christoffel (single & batch directions)
    c_min_m, c_max_m = mandel_speed_bounds_3d(c_iso, 2700.0)
    c_min_c, c_max_c = christoffel_speed_bounds_3d(c_iso, 2700.0, n_directions=32)
    assert c_min_m <= c_min_c * (1.0 + 1e-14)
    assert c_min_c <= c_max_c * (1.0 + 1e-14)
    assert c_max_c <= c_max_m * (1.0 + 1e-14)
    sp1, pol1 = christoffel_speeds_3d(c_iso, 2700.0, [1.0, 2.0, 3.0])
    assert sp1.shape == (3,) and pol1.shape == (3, 3)
    spb, polb = christoffel_speeds_3d(c_iso, 2700.0, np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]))
    assert spb.shape == (2, 3) and polb.shape == (2, 3, 3)
    assert christoffel_matrix_3d(c_iso, [1.0, 0.0, 0.0]).shape == (3, 3)
    assert fibonacci_sphere_directions(8).shape == (21, 3)

    # Error paths
    asym = c_iso.copy()
    asym[0, 1] += 1e9
    neg_psd = -np.eye(6)
    indef = np.diag([10.0, 10.0, 10.0, 10.0, 10.0, -1.0])
    any_val: Any = None
    bad_calls: list[Callable[[], Any]] = [
        lambda: voigt21_to_matrix(np.ones(21, dtype=bool)),
        lambda: voigt21_to_matrix([True] + [1.0] * 20),
        lambda: voigt21_to_matrix(cast(Any, ["bad"] * 21)),
        lambda: voigt21_to_matrix(np.ones(20)),
        lambda: matrix_to_voigt21(np.eye(3)),
        lambda: parse_voigt_3d(any_val),
        lambda: parse_voigt_3d(np.ones((6, 6), dtype=bool)),
        lambda: parse_voigt_3d(np.array(["a"] * 6, dtype=object)),
        lambda: parse_voigt_3d(42),
        lambda: parse_voigt_3d([[True] + [0.0] * 5] + [[0.0] * 6] * 5),
        lambda: parse_voigt_3d([["bad"] + [0.0] * 5] + [[0.0] * 6] * 5),
        lambda: parse_voigt_3d([[0.0] * 5] * 6),
        lambda: parse_voigt_3d([True] + [0.0] * 20),
        lambda: parse_voigt_3d(["bad"] + [0.0] * 20),
        lambda: parse_voigt_3d([float("nan")] * 21),
        lambda: parse_voigt_3d(asym),
        lambda: parse_voigt_3d([1.0, 2.0, 3.0]),
        lambda: validate_tensor_3d(neg_psd, positive=True),
        lambda: validate_tensor_3d(neg_psd, positive=False),
        lambda: validate_tensor_3d(indef, positive=False),
        lambda: isotropic_voigt_3d(-1.0, 0.3),
        lambda: project_3d_to_2d_plane_strain(np.eye(3)),
        lambda: rotation_matrix_y(True),
        lambda: rotation_matrix_y(cast(Any, "bad")),
        lambda: rotation_matrix_y(float("inf")),
        lambda: bunge_zxz_rotation_matrix(True, 0.0, 0.0),
        lambda: bunge_zxz_rotation_matrix(cast(Any, "bad"), 0.0, 0.0),
        lambda: bunge_zxz_rotation_matrix(float("nan"), 0.0, 0.0),
        lambda: bond_matrix(np.eye(2)),
        lambda: bond_matrix(-np.eye(3)),
        lambda: rotate_voigt_3d(np.ones((6, 6), dtype=bool), np.eye(3)),
        lambda: rotate_voigt_3d(cast(Any, [[True] + [0.0] * 5] + [[0.0] * 6] * 5), np.eye(3)),
        lambda: rotate_voigt_3d(cast(Any, [["x"] * 6] * 6), np.eye(3)),
        lambda: rotate_voigt_3d(np.eye(3), np.eye(3)),
        lambda: rotate_voigt_3d(np.full((6, 6), np.nan), np.eye(3)),
        lambda: rotate_voigt_3d(asym, np.eye(3)),
        lambda: mandel_speed_bounds_3d(neg_psd, 2700.0),
        lambda: mandel_speed_bounds_3d(c_iso, -1.0),
        lambda: christoffel_matrix_3d(c_iso, cast(Any, ["a", "b", "c"])),
        lambda: christoffel_matrix_3d(c_iso, [1.0, 0.0]),
        lambda: christoffel_matrix_3d(c_iso, np.zeros((0, 3))),
        lambda: christoffel_matrix_3d(c_iso, [np.nan, 0.0, 0.0]),
        lambda: christoffel_matrix_3d(c_iso, [0.0, 0.0, 0.0]),
        lambda: christoffel_speeds_3d(c_iso, 2700.0, cast(Any, ["a", "b", "c"])),
        lambda: christoffel_speeds_3d(c_iso, 2700.0, [1.0, 0.0]),
        lambda: christoffel_speeds_3d(c_iso, 2700.0, [np.nan, 0.0, 0.0]),
        lambda: christoffel_speeds_3d(c_iso, 2700.0, [0.0, 0.0, 0.0]),
        lambda: christoffel_speeds_3d(neg_psd, 2700.0, [1.0, 0.0, 0.0]),
        lambda: fibonacci_sphere_directions(0),
        lambda: christoffel_speed_bounds_3d(neg_psd, 2700.0, n_directions=8),
    ]
    for fn in bad_calls:
        with pytest.raises(ValueError):
            fn()


# ---------------------------------------------------------------------------
# 3. scattering.py branches
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_scattering_modal_conjugate_symmetry_rigid_and_validation() -> None:
    """Exercise 2D/3D Faran & rigid modal/form/transient branches, small-ka CF, and validators."""
    mat: dict[str, Any] = dict(
        radius=0.005, rho_s=2700.0, c_L=6300.0, c_T=3100.0, rho_f=1000.0, c_f=1500.0
    )

    # 2D cylinder modal coefficients: positive real (unitarity |1 + 2 R_n| == 1), complex, zero
    k_pos = np.array([1e-8, 200.0, 600.0])
    r_cyl_rg = rigid_cylinder_modal_coefficients(k_pos, radius=0.005, n_max=6)
    assert np.allclose(np.abs(1.0 + 2.0 * r_cyl_rg[:, 1:]), 1.0, atol=1e-12)
    assert np.all(rigid_cylinder_modal_coefficients(np.array([0.0]), 0.005, 2) == 0.0)
    w_pos = k_pos * 1500.0
    r_cyl_el = faran_cylinder_modal_coefficients(w_pos, n_max=6, **mat)
    assert np.allclose(np.abs(1.0 + 2.0 * r_cyl_el[:, 1:]), 1.0, atol=1e-11)
    assert np.all(faran_cylinder_modal_coefficients(np.array([0.0]), n_max=2, **mat) == 0.0)
    # Small ka & complex omega for cylinder Bessel/Hankel asymptotic branches
    r_cyl_tiny = faran_cylinder_modal_coefficients(
        np.array([1e-6 + 1e-7j, 200.0 * 1500.0 + 50.0j]), n_max=10, **mat
    )
    assert np.isfinite(r_cyl_tiny).all()

    # 3D sphere modal coefficients: positive, negative real (conjugate symmetry), complex+neg, zero
    r_sph_rg_p = rigid_sphere_modal_coefficients(k_pos, radius=0.005, n_max=6)
    r_sph_rg_n = rigid_sphere_modal_coefficients(-k_pos, radius=0.005, n_max=6)
    assert np.allclose(r_sph_rg_n, np.conj(r_sph_rg_p), atol=1e-12)
    k_mix = np.array([-200.0 + 0.0j, 200.0 + 5.0j, 0.0 + 0.0j])
    r_sph_rg_mix = rigid_sphere_modal_coefficients(k_mix, radius=0.005, n_max=4)
    assert np.allclose(r_sph_rg_mix[:, 0], np.conj(r_sph_rg_p[:5, 1]), atol=1e-12)
    assert np.all(r_sph_rg_mix[:, 2] == 0.0)
    assert np.all(rigid_sphere_modal_coefficients(np.array([0.0]), radius=0.005, n_max=2) == 0.0)

    r_sph_el_p = faran_sphere_modal_coefficients(w_pos, n_max=6, **mat)
    r_sph_el_n = faran_sphere_modal_coefficients(-w_pos, n_max=6, **mat)
    assert np.allclose(r_sph_el_n, np.conj(r_sph_el_p), atol=1e-11)
    w_mix = np.array([-w_pos[1] + 0.0j, w_pos[1] + 100.0j, 1e-6 + 1e-7j, 0.0])
    r_sph_el_mix = faran_sphere_modal_coefficients(w_mix, n_max=10, **mat)
    assert np.isfinite(r_sph_el_mix).all()
    assert np.allclose(r_sph_el_mix[:7, 0], np.conj(r_sph_el_p[:, 1]), atol=1e-11)
    assert np.all(faran_sphere_modal_coefficients(np.array([0.0]), n_max=2, **mat) == 0.0)

    # Form functions: 2D elastic (auto & explicit n_max) + 3D elastic & rigid
    freqs = np.array([0.0, 2e5, 4e5])
    angs = np.array([0.0, math.pi / 2, math.pi])
    f_cyl_exp = faran_form_function(freqs, angs, n_max=8, **mat)
    f_cyl_auto = faran_form_function(freqs, angs, **mat)
    assert f_cyl_exp.shape == (3, 3) and f_cyl_auto.shape == (3, 3) and np.all(f_cyl_exp[0] == 0.0)
    f_sph_el = faran_sphere_form_function(freqs, angs, rigid=False, n_max=8, **mat)
    f_sph_rg = faran_sphere_form_function(freqs, angs, rigid=True, **mat)
    assert f_sph_el.shape == (3, 3) and f_sph_rg.shape == (3, 3)
    assert np.all(f_sph_el[0] == 0.0) and np.all(f_sph_rg[0] == 0.0)

    # Transient 2D & 3D rigid/elastic with t0 > 0 shift and damp_ratio = 1.0
    times = np.linspace(1e-6, 15e-6, 64)
    p_inc2, p_sc2 = faran_transient_monopole_pressure(
        times,
        np.array([[0.012, 0.0], [-0.012, 0.0]]),
        source_center=(-0.015, 0.0),
        excitation_width=2e-3,
        source_amplitude=1.0,
        source_type="ricker",
        f_center=2e5,
        rigid=True,
        n_max=8,
        damp_ratio=1.0,
        **mat,
    )
    assert p_inc2.shape == (64, 2) and np.isfinite(p_sc2).all()

    p_inc3, p_sc3 = faran_transient_sphere_monopole_pressure(
        times,
        np.array([[0.012, 0.0, 0.0], [-0.012, 0.0, 0.0]]),
        source_center=(-0.015, 0.0, 0.0),
        excitation_width=2e-3,
        source_amplitude=1.0,
        source_type="ricker",
        f_center=2e5,
        rigid=True,
        damp_ratio=1.0,
        **mat,
    )
    assert p_inc3.shape == (64, 2) and np.isfinite(p_sc3).all()

    # subtract_baseline & polar_directivity (valid + error paths)
    arch_a = {
        "times": times,
        "sensor_coords": np.array([[0.01, 0.0], [0.02, 0.0]]),
        "sensor_data_pressure": p_inc2 + p_sc2,
    }
    arch_b = {
        "times": times,
        "sensor_coords": np.array([[0.01, 0.0], [0.02, 0.0]]),
        "sensor_data_pressure": p_inc2,
    }
    sub = subtract_baseline(arch_a, arch_b)
    assert np.allclose(sub["scattered"], p_sc2)
    a1, m1 = polar_directivity(times, p_sc2[:, 0], np.array([0.0]), 2e5)
    assert a1.shape == (1,) and m1.shape == (1,)

    # Validation error branches across scattering.py
    bad_calls: list[Callable[[], Any]] = [
        lambda: rigid_cylinder_modal_coefficients(k_pos, radius=-1.0, n_max=4),
        lambda: rigid_cylinder_modal_coefficients(k_pos, radius=0.005, n_max=-1),
        lambda: rigid_cylinder_modal_coefficients(np.ones((2, 2)), 0.005, 4),
        lambda: faran_cylinder_modal_coefficients(np.ones((2, 2)), n_max=4, **mat),
        lambda: faran_form_function(np.array([-1.0]), angs, **mat),
        lambda: faran_form_function(freqs, np.array([np.nan]), **mat),
        lambda: rigid_sphere_modal_coefficients(np.ones((2, 2)), 0.005, 4),
        lambda: faran_sphere_modal_coefficients(np.ones((2, 2)), n_max=4, **mat),
        lambda: faran_sphere_form_function(np.array([-1.0]), angs, **mat),
        lambda: faran_sphere_form_function(freqs, np.array([np.nan]), **mat),
        lambda: faran_transient_monopole_pressure(
            np.array([0.0]),
            np.array([[0.01, 0.0]]),
            source_center=(-0.015, 0.0),
            excitation_width=2e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=2e5,
            **mat,
        ),
        lambda: faran_transient_monopole_pressure(
            times,
            np.array([[0.01, 0.0, 0.0]]),
            source_center=(-0.015, 0.0),
            excitation_width=2e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=2e5,
            **mat,
        ),
        lambda: faran_transient_monopole_pressure(
            times,
            np.array([[0.01, 0.0]]),
            source_center=(0.001, 0.0),  # inside cylinder
            excitation_width=2e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=2e5,
            **mat,
        ),
        lambda: faran_transient_monopole_pressure(
            times,
            np.array([[0.001, 0.0]]),
            source_center=(-0.015, 0.0),  # receiver inside
            excitation_width=2e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=2e5,
            **mat,
        ),
        lambda: faran_transient_monopole_pressure(
            times,
            np.array([[-0.015, 0.0]]),
            source_center=(-0.015, 0.0),  # receiver at source
            excitation_width=2e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=2e5,
            **mat,
        ),
        lambda: faran_transient_monopole_pressure(
            np.array([-1e-6, 0.0, 1e-6]),
            np.array([[0.01, 0.0]]),
            source_center=(-0.015, 0.0),
            excitation_width=2e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=2e5,
            **mat,
        ),
        lambda: faran_transient_monopole_pressure(
            times,
            np.array([[0.01, 0.0]]),
            source_center=(-0.015, 0.0),
            excitation_width=2e-3,
            source_amplitude=float("inf"),
            source_type="ricker",
            f_center=2e5,
            **mat,
        ),
        lambda: faran_transient_monopole_pressure(
            times,
            np.array([[0.01, 0.0]]),
            source_center=(-0.015, 0.0),
            excitation_width=2e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=2e5,
            t_pad_factor=0.5,
            **mat,
        ),
        lambda: faran_transient_monopole_pressure(
            times,
            np.array([[0.01, 0.0]]),
            source_center=(-0.015, 0.0),
            excitation_width=2e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=2e5,
            damp_ratio=0.5,
            **mat,
        ),
        lambda: faran_transient_sphere_monopole_pressure(
            times,
            np.array([[0.01, 0.0]]),
            source_center=(-0.015, 0.0, 0.0),
            excitation_width=2e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=2e5,
            **mat,
        ),
        lambda: faran_transient_sphere_monopole_pressure(
            times,
            np.array([[0.01, 0.0, 0.0]]),
            source_center=(0.001, 0.0, 0.0),
            excitation_width=2e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=2e5,
            **mat,
        ),
        lambda: faran_transient_sphere_monopole_pressure(
            times,
            np.array([[0.001, 0.0, 0.0]]),
            source_center=(-0.015, 0.0, 0.0),
            excitation_width=2e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=2e5,
            **mat,
        ),
        lambda: faran_transient_sphere_monopole_pressure(
            times,
            np.array([[-0.015, 0.0, 0.0]]),
            source_center=(-0.015, 0.0, 0.0),
            excitation_width=2e-3,
            source_amplitude=1.0,
            source_type="ricker",
            f_center=2e5,
            **mat,
        ),
        lambda: subtract_baseline(arch_a, arch_b, coord_tol=-1.0),
        lambda: subtract_baseline(arch_a, {**arch_b, "times": times + 1e-3}),
        lambda: subtract_baseline(
            arch_a, {**arch_b, "sensor_coords": np.array([[0.0, 0.0], [1.0, 0.0]])}
        ),
        lambda: subtract_baseline(arch_a, {**arch_b, "sensor_data_pressure": np.zeros((2, 2))}),
        lambda: subtract_baseline(
            arch_a, {**arch_b, "sensor_data_pressure": np.full_like(p_inc2, np.nan)}
        ),
        lambda: polar_directivity(np.array([0.0]), p_sc2[:1], np.array([0.0, 1.0]), 1e5),
        lambda: polar_directivity(
            np.array([0.0, 1.0, 3.0]), np.zeros((3, 1)), np.array([0.0]), 0.1
        ),
        lambda: polar_directivity(times, np.zeros((10, 2)), np.array([0.0, 1.0]), 1e5),
        lambda: polar_directivity(times, p_sc2, np.array([0.0]), 1e5),
        lambda: polar_directivity(times, np.full_like(p_sc2, np.nan), np.array([0.0, 1.0]), 1e5),
        lambda: polar_directivity(times, p_sc2, np.array([0.0, 1.0]), 1e12),
    ]
    for fn in bad_calls:
        with pytest.raises(ValueError):
            fn()


# ---------------------------------------------------------------------------
# 4. numerics.py, storage.py, sources.py, units.py, device.py
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_numerics_edge_and_error_branches() -> None:
    """Exercise remaining numerics helpers and error guards."""
    assert 2.6 < rk4_half_disk_radius(n_angles=37) < 2.65
    u1, v1 = rk4_step(1.0, 0.0, 0.0, 0.01, lambda u, _v, _t: -u)
    assert math.isclose(u1, math.cos(0.01), rel_tol=1e-9)
    assert math.isclose(v1, -math.sin(0.01), rel_tol=1e-9)

    assert sample_stride(1e-7, 100, 1e6, f_max=1e5, min_samples=10) >= 1
    assert validate_uniform_axis(np.array([0.5]), min_len=1) == 0.0
    assert csr_row_abs_sums(np.array([0]), np.array([])).size == 0
    assert np.allclose(csr_row_abs_sums(np.array([0, 0, 0]), np.array([])), [0.0, 0.0])
    assert operator_bound(None, np.array([1.0])) == 0.0
    assert operator_bound(sp.csc_matrix((3, 3)), np.ones(3)) == 0.0
    assert operator_bound(np.zeros((0, 0)), np.zeros(0)) == 0.0
    assert operator_bound(np.array([[2.0, -1.0], [-1.0, 2.0]]), np.ones(2)) == pytest.approx(3.0)
    assert normalize_step_bound(None) == "gershgorin"
    assert coupled_spectral_radius(4.0, 1.0, 0.0) == pytest.approx(2.0)
    assert coupled_spectral_radius(4.0, 1.0, 2.0) > 2.0
    assert math.isinf(strang_split_dt_limit(0.0, 0.0))
    assert rkl2_stage_count(1e-6, 0.0) == 0
    assert rkl2_stage_count(1e-6, 1e8) % 2 == 1
    assert len(rkl2_coefficients(3)[1]) == 2
    assert time_grid(1.0, 0.25) == (0.25, 4)
    assert time_grid(1.0, 0.3)[1] == 4
    assert np.allclose(validate_tensor([0.0] * 6, "Cv", positive=False), 0.0)

    # Complex input branch in dispersion_spectrum
    t = np.linspace(0.0, 1e-5, 8)
    x = np.linspace(0.0, 0.01, 6)
    z = np.exp(1j * (2 * np.pi * 2e5 * t[:, None] - 100.0 * x[None, :]))
    f_c, k_c, p_c = dispersion_spectrum(z, t, x)
    assert p_c.shape == (len(f_c), len(k_c))

    num_bad: list[Callable[[], Any]] = [
        lambda: sample_stride(-1.0, 10, 100.0),
        lambda: validate_uniform_axis(np.array([0.0, 2.0, 1.0])),
        lambda: operator_bound(sp.csr_matrix(np.eye(2)), np.array([1.0, 0.0])),
        lambda: operator_bound(np.ones(3), np.ones(3)),
        lambda: operator_bound(np.eye(2), np.array([1.0, -1.0])),
        lambda: normalize_step_bound("bogus"),
        lambda: rkl2_stage_count(True, 1.0),
        lambda: rkl2_stage_count(1e-6, -1.0),
        lambda: rkl2_stage_count(1e-6, 1.0, safety=2.0),
        lambda: rkl2_coefficients(1),
        lambda: time_grid(True, 0.1),
        lambda: validate_tensor([1.0, 2.0], "C"),
        lambda: validate_tensor([-1.0, 0.0, 0.0, -1.0, 0.0, -1.0], "Cv", positive=False),
        lambda: validate_tensor([10.0, 0.0, 0.0, 10.0, 0.0, -1.0], "Cv", positive=False),
        lambda: dispersion_spectrum(np.zeros((2, 2)), [0.0, 1.0], [0.0, 1.0]),
        lambda: dispersion_spectrum(np.full((4, 4), np.nan), np.arange(4.0), np.arange(4.0)),
        lambda: dispersion_spectrum(np.zeros((4, 4)), [0.0, 1.0, 3.0, 4.0], np.arange(4.0)),
    ]
    for fn in num_bad:
        with pytest.raises(ValueError):
            fn()


@pytest.mark.ci
def test_storage_history_store_and_read_archive_branches(tmp_path: Path) -> None:
    """Cover HistoryStore disk/close/empty paths, atomic_output, and ArchiveRecord/read_archive."""
    target = tmp_path / "atomic.txt"
    with atomic_output(target) as fh:
        fh.write("v1")
    with atomic_output(target) as fh:
        fh.write("v2")
    assert target.read_text(encoding="utf-8") == "v2"

    with pytest.raises(ValueError, match="history storage"):
        HistoryStore("invalid")

    sub_dir = tmp_path / "hist_dir"
    with HistoryStore("disk", directory=str(sub_dir)) as store:
        empty = store.zeros((0, 4))
        assert empty.shape == (0, 4)
        arr = store.zeros((32, 4))
        arr[0, 0] = 1.5
        assert all_finite_history(arr, chunk_bytes=64)
        arr[-1, -1] = np.nan
        assert not all_finite_history(arr, chunk_bytes=64)
    assert all_finite_history(np.empty((0, 0)))
    assert all_finite_history(np.asarray(1.0))
    with pytest.raises(RuntimeError, match="closed"):
        store.zeros((2, 2))

    # read_archive: valid 2D/3D + Mapping + ArchiveRecord passthrough + error branches
    t = np.linspace(0.0, 1e-5, 4)
    sx = np.linspace(0.0, 0.01, 3)
    base_map: dict[str, Any] = {
        "schema_version": np.array(2),
        "dimension": np.array(3),
        "sensor_observable": np.array(b"displacement"),
        "times": t,
        "sensor_x": sx,
        "sensor_y": np.array(0.002),
        "sensor_z": np.array([0.0, 0.001, 0.002]),
        "sensor_data_x": np.zeros((4, 3)),
        "sensor_data_y": np.ones((4, 3)),
        "sensor_data_z": np.zeros((4, 3)),
        "simulation_config_yaml": np.array("dimension: 3\n"),
    }
    rec = read_archive(base_map)
    assert isinstance(rec, ArchiveRecord)
    assert read_archive(rec) is rec
    assert rec.dimension == 3 and rec.sensor_coords.shape == (3, 3)
    assert len(rec) == len(base_map) and "times" in list(rec)
    assert rec.scalar("sensor_observable") == "displacement"
    assert rec.number("dimension", positive=True) == 3.0
    assert rec.number("missing_key") is None

    npz_dir = tmp_path / "run_out"
    npz_dir.mkdir()
    np.savez(npz_dir / "sensor_data.npz", **base_map)
    rec_from_dir = read_archive(npz_dir)
    assert rec_from_dir.source_path == (npz_dir / "sensor_data.npz").resolve()

    with pytest.raises(FileNotFoundError):
        read_archive(tmp_path / "does_not_exist.npz")
    with pytest.raises(TypeError):
        read_archive(12345)  # type: ignore[arg-type]

    corrupt = tmp_path / "corrupt.npz"
    corrupt.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="Corrupt"):
        read_archive(corrupt)

    bad_maps: list[dict[str, Any]] = [
        {**base_map, "schema_version": np.array(99)},
        {**base_map, "schema_version": np.array(True)},
        {**base_map, "schema_version": np.array([1, 2])},
        {**base_map, "sensor_observable": np.array("bogus_obs")},
        {k: v for k, v in base_map.items() if k != "times"},
        {**base_map, "times": np.zeros((2, 2))},
        {**base_map, "sensor_x": np.zeros((2, 2))},
        {**base_map, "sensor_data_y": np.zeros((2, 2))},
        {**base_map, "sensor_data_x": np.zeros((2, 2))},
        {**base_map, "sensor_data_z": np.zeros((2, 2))},
        {**base_map, "dimension": np.array(4)},
        {**base_map, "dimension": np.array([2, 3])},
        {**base_map, "sensor_coords": np.zeros((2, 2))},
        {**base_map, "sensor_y": np.zeros(5)},
        {**base_map, "sensor_z": np.zeros(5)},
        {**base_map, "simulation_config_yaml": np.array("- not_a_mapping\n")},
        {**base_map, "simulation_config_yaml": np.array(":::bad_yaml:\n  [")},
    ]
    for bm in bad_maps:
        with pytest.raises(ValueError):
            read_archive(bm)


@pytest.mark.ci
def test_sources_units_and_device_branches() -> None:
    """Exercise remaining branches in sources.py, units.py, and device.py."""
    # sources.py
    assert ricker(float("inf"), 1e6, 1.5e-6) == 0.0
    assert tone_burst(-1.0, 1e6, 5) == 0.0
    assert source_signal(0.0, "ricker", 1e6) == ricker(0.0, 1e6, 1.5e-6)
    assert source_duration("tone_burst", 1e6, 4) == pytest.approx(4e-6)
    assert source_delay("ricker", 1e6) == pytest.approx(1.5e-6)
    assert "Hann" in describe_source("tone_burst", 3)
    assert "Ricker" in describe_source("ricker")
    assert compile_source("ricker", 1e6, amplitude=0.0)(1e-6) == 0.0
    tb_fn = compile_source("tone_burst", 1e6, amplitude=2.0, n_cycles=3)
    assert tb_fn(-1.0) == 0.0 and tb_fn(10.0) == 0.0
    assert acoustic_waveform(-1e-6, {"f_center": 1e6, "source_type": "ricker"}) == (0.0, 0.0, 0.0)
    assert acoustic_waveform(
        10.0, {"f_center": 1e6, "source_type": "tone_burst", "n_cycles": 3}
    ) == (0.0, 0.0, 0.0)
    g_r, _, _ = acoustic_waveform(0.1e-6, {"f_center": 1e6, "source_type": "ricker"})
    assert math.isfinite(g_r)
    gv, _, _ = acoustic_waveform_vec(
        np.array([-1e-6, 0.1e-6, 2e-6]), {"f_center": 1e6, "source_type": "ricker"}
    )
    assert gv[0] == 0.0
    src_bad: list[Callable[[], Any]] = [
        lambda: ricker(0.0, True, 0.0),
        lambda: ricker(0.0, 1e6, True),
        lambda: ricker(0.0, 1e6, float("nan")),
        lambda: tone_burst(0.0, 1e6, True),
        lambda: compile_source("ricker", 1e6, amplitude=True),
        lambda: compile_source("ricker", 1e6, amplitude=float("inf")),
        lambda: describe_source("unknown_src"),
    ]
    for fn in src_bad:
        with pytest.raises(ValueError):
            fn()

    # units.py
    assert observable_unit(1e6, "pressure").label == "MPa"
    assert observable_unit(1e-3, "particle_velocity").label == "mm/s"
    assert observable_unit(0.0, "displacement").label == "m"
    assert observable_unit(1e-18, "displacement").label == "pm"
    assert wavenumber_unit(observable_unit(1e-3, "displacement")).label == "rad/mm"
    assert fmt_time(-0.0).startswith("0 ")
    assert "mm" in fmt_length(2e-3) and "kHz" in fmt_frequency(5e5)
    assert parse_quantity("5 mHz", "frequency") == pytest.approx(5e-3)
    assert parse_quantity("2 rad/µm", "wavenumber") == pytest.approx(2e6)
    unit_bad: list[Callable[[], Any]] = [
        lambda: observable_unit(1.0, "bogus"),
        lambda: parse_quantity("1 MHz", cast(Any, "bogus")),
        lambda: parse_quantity(True, "frequency"),
        lambda: parse_quantity("not a freq", "frequency"),
        lambda: parse_quantity("2 mhz", "frequency"),
        lambda: parse_quantity("2 bananas", "frequency"),
        lambda: parse_quantity({}, "frequency"),
        lambda: parse_quantity(float("inf"), "frequency"),
    ]
    for fn in unit_bad:
        with pytest.raises(ValueError):
            fn()

    # device.py
    gpu_info = DeviceInfo("cupy", "cuda:0", "MockGPU", 8 * 1024**3, (8, 6))
    assert gpu_info.is_gpu and gpu_info.memory_gb == pytest.approx(8.0)
    assert "SM 8.6" in gpu_info.summary()
    assert CPU_DEVICE.memory_gb is None and "CPU engine" in CPU_DEVICE.summary()
    assert normalize_device_request(None) == "auto"
    assert normalize_device_request("cuda") == "cuda:0"
    assert normalize_device_request("cuda:02") == "cuda:2"
    with pytest.raises(ValueError, match="Invalid device"):
        normalize_device_request("tpu:0")
    assert select_device("cpu") is CPU_DEVICE
    with pytest.raises(DeviceUnavailableError) as exc_info:
        select_device("cuda:99")
    assert isinstance(exc_info.value, BackendUnavailableError)


# ---------------------------------------------------------------------------
# 5. characterisation.py & vtk_export.py branches
# ---------------------------------------------------------------------------
@pytest.mark.ci
def test_characterisation_and_vtk_reader_branches(tmp_path: Path) -> None:
    """Cover characterisation filtering/exclusion/error branches and VTK XML reader validation."""
    opts_disabled = validate_options({"enabled": False})
    assert opts_disabled is not None and opts_disabled["enabled"] is False
    bad_char_opts: list[tuple[dict[str, Any], int]] = [
        ({"unknown_key": 1}, 2),
        ({"enabled": "yes"}, 2),
        ({"component": "z"}, 2),
        ({"spreading_model": "bogus"}, 2),
        ({"frequency_band": [1e5]}, 2),
        ({"frequency_band": [True, 1e6]}, 2),
        ({"frequency_band": [2e6, 1e6]}, 2),
        ({"min_relative_amplitude": 1.5}, 2),
    ]
    for bad_opts, dim in bad_char_opts:
        with pytest.raises(ValueError):
            validate_options(bad_opts, dim=dim)

    t = np.linspace(0.0, 20e-6, 128)
    pos = np.linspace(0.01, 0.03, 4)
    ux = np.zeros((128, 4))
    uy = np.zeros((128, 4))
    uz = np.zeros((128, 4))
    for j, x in enumerate(pos):
        t0 = 6e-6 + (x - pos[0]) / 2500.0
        pulse = np.exp(-0.5 * ((t - t0) / 1.2e-6) ** 2) * np.cos(2 * np.pi * 5e5 * (t - t0))
        ux[:, j] = pulse
        uy[:, j] = pulse
        uz[:, j] = pulse
    # Receiver 0: zero signal; Receiver 2: truncated at gate; Receiver 3: two separated peaks
    uy[:, 0] = 0.0
    uy[:, 2] = np.exp(-0.5 * ((t - 19.5e-6) / 1.2e-6) ** 2) * np.cos(2 * np.pi * 5e5 * t)
    uy[:, 3] += 0.9 * np.exp(-0.5 * ((t - 4.0e-6) / 1.0e-6) ** 2) * np.cos(2 * np.pi * 5e5 * t)

    rep_lp, rec_lp = measure_packets(
        t,
        pos,
        ux,
        uy,
        {
            "enabled": True,
            "component": "x",
            "frequency_band": [0.0, 1.5e6],
            "spreading_model": "2d_body",
        },
        source_position=0.0,
        as_record=True,
    )
    assert isinstance(rec_lp, PacketRecord) and len(rep_lp["receivers"]) == 4

    rep_bp, _ = measure_packets(
        t,
        pos,
        ux,
        uy,
        {"enabled": True, "component": "y", "frequency_band": [1e5, 1.5e6]},
        as_record=True,
    )
    reasons = {row["exclusion_reason"] for row in rep_bp["receivers"]}
    assert any("no_signal" in r for r in reasons)
    assert any("truncated_at_gate" in r for r in reasons)
    assert any("multiple_packets" in r for r in reasons)

    char_bad: list[Callable[[], Any]] = [
        lambda: measure_packets(t, pos, ux, uy, {"component": "z"}),
        lambda: measure_packets(t, pos, ux, uy, {"spreading_model": "3d_body"}),
        lambda: measure_packets(t, pos, ux, uy, {}, source_position=True),
        lambda: measure_packets(t, pos, ux, uy, {}, source_position=cast(Any, "bad")),
        lambda: measure_packets(t, pos, ux, uy, {}, source_position=float("nan")),
        lambda: measure_packets(t[:10], pos, ux[:10], uy[:10]),
        lambda: measure_packets(t, pos, np.full_like(ux, np.nan), uy),
        lambda: measure_packets(t, pos[::-1], ux, uy),
        lambda: measure_packets(t, pos, ux[:, :2], uy),
        lambda: measure_packets(t, pos, ux, uy, uz=uz[:, :2]),
        lambda: measure_packets(t, pos, ux, uy, {"frequency_band": [1e5, 1e9]}),
        lambda: measure_packets(t, pos, ux, uy, {"time_window": [0.0, 1.0]}),
        lambda: measure_packets(t, pos, ux, uy, {"time_window": [0.0, 1e-6]}),
    ]
    for fn in char_bad:
        with pytest.raises(ValueError):
            fn()

    # vtk_export XML reader validation branches
    for name, xml_text in [
        ("wrong_root.vtr", "<NotVTK/>"),
        ("no_appended.vtr", '<VTKFile type="RectilinearGrid"><RectilinearGrid/></VTKFile>'),
        (
            "no_underscore.vtr",
            '<VTKFile type="RectilinearGrid"><RectilinearGrid><Piece/></RectilinearGrid>'
            "<AppendedData>ABC</AppendedData></VTKFile>",
        ),
        (
            "no_piece.vtr",
            '<VTKFile type="RectilinearGrid"><RectilinearGrid/>'
            "<AppendedData>_ABC</AppendedData></VTKFile>",
        ),
    ]:
        p = tmp_path / name
        p.write_text(xml_text, encoding="utf-8")
        with pytest.raises(ValueError):
            read_vtr_file(p)
    p_vtu = tmp_path / "bad.vtu"
    p_vtu.write_text("<NotVTK/>", encoding="utf-8")
    with pytest.raises(ValueError):
        read_vtu_file(p_vtu)


@pytest.mark.ci
def test_reporting_structure_analysis_and_wave_spectra_branches() -> None:
    """Exercise reporting, structure_analysis, and wave_spectra edge & validation branches."""
    # reporting.py
    set_verbosity("INFO")
    banner = format_banner_box(["WaveSimFEM", "Line 2"], min_width=30)
    assert "WaveSimFEM" in banner
    summary = normalize_structure(
        mode="plate_on_halfspace",
        layers_input=[
            {
                "name": "WaterLeg",
                "thickness": 0.004,
                "material_model": "fluid",
                "fluid_formulation": "regularized_elastic",
                "rho": 1000.0,
                "c": 1500.0,
            }
        ],
        bottom_hs_input={
            "name": "Sub",
            "thickness": 0.006,
            "material_model": "viscoelastic",
            "rho": 2000.0,
            "C": [1.0e11, 3.0e10, 0.0, 1.0e11, 0.0, 3.0e10],
            "Cv": [1.0e4, 0.0, 0.0, 1.0e4, 0.0, 1.0e4],
            "absorb_depth": 0.003,
        },
    )
    print_structure_table(summary, rank=1)  # silent non-zero rank branch
    print_structure_table(summary, rank=0, f0=5e5)

    # structure_analysis.py
    assert axial_christoffel_speeds(1e11, 0.0, 3e10, -1.0) is None
    assert axial_christoffel_speeds(-1e11, 0.0, -3e10, 1600.0) is None
    assert axial_christoffel_speeds(1e11, 1e9, 3e10, 1600.0) is not None

    legacy_arch: dict[str, Any] = {
        "structure_mode": np.array("1_layer"),
        "H_plate": np.array(0.002),
        "c_L": np.array(6300.0),
        "c_T": np.array(3100.0),
        "is_fluid_top": np.array(True),
        "sensor_observable": np.array("displacement"),
    }
    prof_leg = structure_profile(legacy_arch)
    assert prof_leg["provenance"] == "legacy" and prof_leg["has_legacy_fluid"] is True
    assert isinstance(reference_dispersion(prof_leg, np.array([2e5, 5e5])), list)

    visco_hs_yaml = (
        "structure_mode: halfspace\n"
        "halfspace:\n"
        "  name: ViscoHS\n"
        "  thickness: 0.01\n"
        "  material_model: viscoelastic\n"
        "  rho: 1600.0\n"
        "  C: [1.0e11, 3.0e10, 0.0, 1.0e11, 0.0, 3.0e10]\n"
        "  Cv: [1.0e4, 0.0, 0.0, 1.0e4, 0.0, 1.0e4]\n"
    )
    prof_vhs = structure_profile({"simulation_config_yaml": np.array(visco_hs_yaml)})
    assert prof_vhs["family"] == "viscoelastic_halfspace"

    aniso_yaml = (
        "structure_mode: 1_layer\n"
        "single_layer:\n"
        "  name: CFRP\n"
        "  thickness: 0.002\n"
        "  material_model: anisotropic\n"
        "  rho: 1600.0\n"
        "  C: [1.2e11, 6.0e9, 0.0, 1.4e10, 0.0, 6.0e9]\n"
    )
    prof_aniso = structure_profile({"simulation_config_yaml": np.array(aniso_yaml)})
    assert prof_aniso["family"] == "anisotropic_plate"

    # wave_spectra.py valid + error branches across 2D & 3D
    t = np.linspace(0.0, 4e-5, 64)
    x = np.linspace(0.0, 0.02, 8)
    wave = np.sin(2.0 * np.pi * 5e5 * t[:, None] - 1000.0 * x[None, :])
    vels = np.linspace(1000.0, 6000.0, 15)
    spec_pv = phase_velocity_spectrum(t, x, wave, vels, frequency_band=(1e5, 1e6), direction=-1)
    assert spec_pv["coherence"].ndim == 2
    pol2 = polarization_spectrum(t, wave, 0.5 * wave, frequency_band=(1e5, 1e6))
    assert pol2["vertical_horizontal_ratio"].ndim == 1
    pol3 = polarization_spectrum_3d(t, wave, 0.5 * wave, 0.25 * wave, frequency_band=(1e5, 1e6))
    assert "sh_fraction" in pol3

    xs_g, zs_g = np.meshgrid(np.linspace(0.0, 0.01, 4), np.linspace(0.0, 0.01, 4), indexing="ij")
    coords3 = np.column_stack([xs_g.ravel(), np.zeros(16), zs_g.ravel()])
    field3 = np.sin(2.0 * np.pi * 5e5 * t[:, None] - 500.0 * coords3[None, :, 0])
    s_grid = np.linspace(-5e-4, 5e-4, 7)
    sl3 = slowness_spectrum_3d(t, coords3, field3, s_grid, s_grid, frequency_band=(2e5, 8e5))
    assert sl3["coherence"].ndim == 3

    ws_bad: list[Callable[[], Any]] = [
        lambda: phase_velocity_spectrum(t, x, wave, vels, frequency_band=(1e6, 1e5)),
        lambda: phase_velocity_spectrum(t, x, wave, vels, frequency_band=(-1.0, 1e5)),
        lambda: phase_velocity_spectrum(t, x, wave, np.array([1000.0])),
        lambda: phase_velocity_spectrum(t, x, wave, vels, direction=0),
        lambda: polarization_spectrum(t, wave, wave[:, :2]),
        lambda: slowness_spectrum_3d(t, coords3[:, :1], field3, s_grid, s_grid),
        lambda: slowness_spectrum_3d(t, coords3, field3, np.array([0.0, 1.0]), s_grid),
        lambda: slowness_spectrum_3d(t, coords3, field3, s_grid, s_grid, max_frequencies=0),
        lambda: polarization_spectrum_3d(t, wave, wave, wave[:, :2]),
    ]
    for fn in ws_bad:
        with pytest.raises(ValueError):
            fn()
