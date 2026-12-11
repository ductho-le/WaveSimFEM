"""Keep the introductory documentation examples runnable and links local."""

import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.solvers import run_simulation

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"


def test_readme_local_links_exist():
    text = README.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith(("http:", "https:", "mailto:", "#")):
            continue
        assert (ROOT / target.split("#", 1)[0]).is_file(), target


def test_readme_cracked_plate_example_runs(tmp_path):
    pytest.importorskip("gmsh")
    text = README.read_text(encoding="utf-8")
    examples = re.findall(r"```yaml\n(.*?)\n```", text, re.DOTALL)
    complete = [yaml.safe_load(example) for example in examples if "solver:" in example]
    assert len(complete) == 1
    cfg = complete[0]
    cfg["output"]["output_dir"] = str(tmp_path / "readme_plate")
    resolved = parse_and_resolve_config(custom_cfg=cfg)
    archive, _ = run_simulation(cfg=resolved)
    with np.load(archive, allow_pickle=False) as data:
        assert data["sensor_coords"].shape == (3, 2)
        assert np.isfinite(data["sensor_data_y"]).all()
        assert np.max(np.abs(data["sensor_data_y"])) > 0
    assert (tmp_path / "readme_plate" / "mesh.msh").is_file()
    assert list((tmp_path / "readme_plate").rglob("*.vtu"))
