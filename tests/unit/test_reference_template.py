"""Keep the full reference template usable and aligned with the public schema."""

from pathlib import Path

from wavesimfem.config import (
    SECTION_KEYS,
    generate_template_config,
    load_config,
    parse_and_resolve_config,
)

TEMPLATE = Path(__file__).resolve().parents[2] / "configs" / "template.yaml"


def test_reference_template_covers_active_parameters():
    raw = load_config(str(TEMPLATE))
    # Mutually exclusive structure blocks and legacy plot aliases are documented
    # as commented alternatives rather than activated in the runnable plate case.
    alternatives = {
        "solver": {
            "implicit_solver",
            "implicit_precond",
            "implicit_tol",
            "mpi_grid",
            "cuda_aware_mpi",
        },
        "geometry": {"sensing_width", "absorb_width"},
        "structure": {
            "layers",
            "halfspace",
            "substrate",
            "superstrate",
            "bottom_halfspace",
            "top_halfspace",
            "regions",
            "cracks",
            "parametric",
        },
        "absorbing_boundaries": {"type", "box", "radial", "regions"},
        "excitation": {
            "source_physical_group",
            "source_orientation",
            "source_center",
            "spatial_profile",
            "source_fz",
            "source_z",
            "piston_radius",
        },
        "mesh": {
            "source",
            "file",
            "nz",
            "element_type",
            "lumping",
            "cad_units",
            "unit_scale",
            "mesh_size",
            "defect_mesh_size",
            "save_mesh",
            "region_surfaces",
            "boundary_curves",
            "region_volumes",
            "boundary_surfaces",
        },
        "sensors": {"points", "layout", "sensor_z"},
        "postprocess": {"f_min_disp_MHz", "f_max_disp_MHz", "k_min_disp", "k_max_disp"},
        "output": {"write_vtx", "vtk_mode", "vtk_slices"},
    }
    text = TEMPLATE.read_text(encoding="utf-8")
    for section, keys in SECTION_KEYS.items():
        omitted = alternatives.get(section, set())
        assert set(raw[section]) == set(keys) - omitted
        for key in omitted:
            assert key in text


def test_reference_template_resolves():
    cfg = parse_and_resolve_config(str(TEMPLATE))
    assert cfg["nx"] == 640
    assert cfg["ny_per_region"] == [6]
    assert cfg["CFL"] == 0.8
    assert cfg["usetex"] is False


def test_generated_template_defaults_to_builtin_text(tmp_path):
    path = tmp_path / "config.yaml"
    generate_template_config(str(path))
    assert load_config(str(path))["output"]["usetex"] is False


def test_template_references_only_tracked_docs():
    text = TEMPLATE.read_text(encoding="utf-8")
    assert "docs/config_reference.md" not in text
    assert "configs/README.md" in text
    assert (TEMPLATE.parent / "README.md").is_file()
