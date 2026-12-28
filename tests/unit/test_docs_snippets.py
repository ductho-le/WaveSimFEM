"""Runnable documentation, notebook, convention, and numerical-guarantee citation tests."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import wavesimfem as ws

REPO = Path(__file__).resolve().parents[2]
CONVENTIONS_DOC = REPO / "docs" / "conventions.md"
GUARANTEES_DOC = REPO / "docs" / "numerical_guarantees.md"
README_DOC = REPO / "README.md"
QUICKSTART_NB = REPO / "notebooks" / "quickstart.ipynb"


def _extract_fenced_blocks(markdown_text: str, lang: str) -> list[str]:
    pattern = re.compile(rf"```{re.escape(lang)}\r?\n(.*?)\r?\n```", re.DOTALL)
    return pattern.findall(markdown_text)


def _extract_guarantee_node_ids(markdown_text: str) -> list[str]:
    return sorted(set(re.findall(r"`(tests/[^`\s]+::[^`\s]+)`", markdown_text)))


def _clean_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLBACKEND"] = "Agg"
    return env


def test_conventions_doc_covers_required_topics() -> None:
    if not CONVENTIONS_DOC.is_file():
        pytest.skip("Local-only docs/conventions.md not present in checkout")
    text = CONVENTIONS_DOC.read_text(encoding="utf-8")
    for required in (
        "IEEE-176",
        "VOIGT_3D_PAIRS",
        "gamma_yz",
        "R_z(phi1) @ R_x(Phi) @ R_z(phi2)",
        "ply_angle_deg",
        "exp(-i * omega * t)",
        "solid -> fluid",
        "particle_velocity",
        "FP64",
    ):
        assert required in text, f"docs/conventions.md missing required topic: {required!r}"


def _ast_has_test_node(file_path: Path, node_parts: list[str]) -> bool:
    """Verify via AST that ``def func`` or ``class Cls: def method`` exists in ``file_path``."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    if len(node_parts) == 1:
        target = node_parts[0]
        return any(
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == target
            for n in tree.body
        )
    if len(node_parts) == 2:
        cls_name, meth_name = node_parts
        for n in tree.body:
            if isinstance(n, ast.ClassDef) and n.name == cls_name:
                return any(
                    isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == meth_name
                    for m in n.body
                )
    return False


def test_numerical_guarantees_citations_exist() -> None:
    if not GUARANTEES_DOC.is_file():
        pytest.skip("Local-only docs/numerical_guarantees.md not present in checkout")
    text = GUARANTEES_DOC.read_text(encoding="utf-8")
    cited = _extract_guarantee_node_ids(text)
    assert len(cited) >= 25, f"Expected >= 25 cited guarantee tests, found {len(cited)}"

    # 1. Verify every cited file and symbol exists via AST (works on minimal installs too)
    cited_files = sorted({node.split("::", 1)[0] for node in cited})
    for node in cited:
        parts = node.split("::")
        rel_file = parts[0]
        fpath = REPO / rel_file
        assert fpath.is_file(), f"Cited test file does not exist: {rel_file}"
        assert _ast_has_test_node(fpath, parts[1:]), f"Cited test symbol not found in AST: {node}"

    # 2. Verify live pytest --collect-only matches every cited test in non-skipped files
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        "--collect-only",
        "-q",
        *cited_files,
    ]
    proc = subprocess.run(
        cmd, cwd=REPO, env=_clean_env(), capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"pytest --collect-only failed:\n{proc.stdout}\n{proc.stderr}"

    collected_base_ids = {
        line.strip().split("[", 1)[0]
        for line in proc.stdout.splitlines()
        if "::" in line and line.strip().startswith("tests/")
    }
    collected_files = {nid.split("::", 1)[0] for nid in collected_base_ids}
    for core_file in (
        "tests/verification/test_golden.py",
        "tests/solvers/test_time_integration.py",
    ):
        assert core_file in collected_files, f"Core test file not collected: {core_file}"

    missing = [
        node
        for node in cited
        if node.split("::", 1)[0] in collected_files and node not in collected_base_ids
    ]
    assert not missing, f"Dead test citation(s) in docs/numerical_guarantees.md: {missing}"


@pytest.mark.ci
def test_docs_python_snippets_syntax_and_api_symbols() -> None:
    docs_dir = REPO / "docs"
    doc_files = [README_DOC, *(sorted(docs_dir.glob("*.md")) if docs_dir.is_dir() else [])]
    ws_exports = set(getattr(ws, "__all__", ())) | set(dir(ws))
    total_python_blocks = 0

    for doc_path in doc_files:
        text = doc_path.read_text(encoding="utf-8")
        blocks = _extract_fenced_blocks(text, "python")
        for idx, code in enumerate(blocks):
            total_python_blocks += 1
            tree = ast.parse(code, filename=f"{doc_path.name}#py{idx}")
            compile(tree, f"{doc_path.name}#py{idx}", "exec")

            # Collect local aliases bound to `wavesimfem`
            ws_aliases: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "wavesimfem":
                            ws_aliases.add(alias.asname or "wavesimfem")
                elif isinstance(node, ast.ImportFrom) and node.module == "wavesimfem":
                    for alias in node.names:
                        assert alias.name in ws_exports, (
                            f"{doc_path.name}#py{idx} imports unknown symbol "
                            f"wavesimfem.{alias.name}"
                        )

            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in ws_aliases
                ):
                    assert node.attr in ws_exports, (
                        f"{doc_path.name}#py{idx} references unknown symbol wavesimfem.{node.attr}"
                    )

    assert total_python_blocks >= 3, "Expected >= 3 Python snippets in README.md / docs/*.md"


@pytest.mark.ci
def test_tracked_readme_and_changelog_cover_core_topics() -> None:
    """Tracked README.md, configs/README.md, and CHANGELOG.md are always present on clean checkouts."""
    readme = README_DOC.read_text(encoding="utf-8")
    for topic in (
        "wavesim",
        "Resource limits, crash recovery, and rollback",
        "history_storage: disk",
        "rollback",
    ):
        assert topic in readme, f"README.md missing expected topic: {topic!r}"
    configs_readme = REPO / "configs" / "README.md"
    assert configs_readme.is_file()
    assert "10_cylinder_faran_scattering.yaml" in configs_readme.read_text(encoding="utf-8")
    changelog = (REPO / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [" in changelog


@pytest.mark.ci
def test_gitattributes_normalizes_text_sources_to_lf() -> None:
    """REL-F003 regression: .gitattributes normalizes text files to LF and protects binary assets."""
    gitattrs = REPO / ".gitattributes"
    assert gitattrs.is_file()
    ga_text = gitattrs.read_text(encoding="utf-8")
    for required in (
        "* text=auto eol=lf",
        "*.sbatch text eol=lf",
        "*.sh text eol=lf",
        "*.msh text eol=lf",
        "*.npz binary",
        "*.png binary",
        "*.pdf binary",
    ):
        assert required in ga_text, f".gitattributes missing required rule: {required!r}"


@pytest.mark.ci
def test_github_templates_and_gitattributes() -> None:
    pr_tpl = REPO / ".github" / "PULL_REQUEST_TEMPLATE.md"
    assert pr_tpl.is_file()
    pr_text = pr_tpl.read_text(encoding="utf-8")
    for item in ("ruff", "pytest", "CHANGELOG.md", "README.md"):
        assert item in pr_text, f"PR template missing checklist item: {item}"

    gitattrs = REPO / ".gitattributes"
    assert gitattrs.is_file()
    ga_text = gitattrs.read_text(encoding="utf-8")
    assert "* text=auto eol=lf" in ga_text
    assert "*.sbatch text eol=lf" in ga_text
    assert "*.msh text eol=lf" in ga_text
    assert "*.npz binary" in ga_text


def test_readme_python_api_and_archive_snippets_execute(tmp_path: Path) -> None:
    """Execute the README Python API and NPZ reader snippets against a compact plate run."""
    import matplotlib

    matplotlib.use("Agg")

    blocks = _extract_fenced_blocks(README_DOC.read_text(encoding="utf-8"), "python")
    assert len(blocks) >= 3

    # Block 1 (0-indexed: 1): parse_and_resolve_config -> run_simulation -> plot_full_analysis
    # Run with compact speed overrides while exercising the exact README call sequence
    out_dir = tmp_path / "readme_api_run"
    raw_cfg = yaml.safe_load(
        (REPO / "configs" / "01_plate_aluminum_lamb.yaml").read_text(encoding="utf-8")
    )
    raw_cfg["solver"].update({"device": "cpu", "duration": 4.0e-6})
    raw_cfg["mesh"].update({"nx": 40, "ny_per_region": [2]})
    raw_cfg["sensors"].update({"n_sensors": 11, "sensor_offset": 0.005, "sensor_pitch": 0.002})
    raw_cfg["output"].update(
        {"output_dir": str(out_dir), "figure_formats": ["png"], "usetex": False}
    )
    raw_cfg["postprocess"]["run_postprocess"] = False
    cfg = ws.parse_and_resolve_config(custom_cfg=raw_cfg)
    archive_path, result_dir = ws.run_simulation(cfg=cfg)
    ws.plot_full_analysis(archive_path, output_dir=result_dir, formats=("png",), usetex=False)
    assert Path(archive_path).is_file()
    assert (Path(result_dir) / "full_analysis.png").is_file()

    # Block 0: execute the exact README NPZ reader snippet redirected to the generated archive
    reader_src = blocks[0].replace(
        "results_01_plate_aluminum_lamb/sensor_data.npz",
        str(archive_path).replace("\\", "/"),
    )
    ns: dict[str, object] = {}
    exec(compile(reader_src, "README.md#py0", "exec"), ns)
    assert "waveforms" in ns
    assert ns["waveforms"].shape[1] == 11  # type: ignore[attr-defined]


def test_readme_differentiable_solver_snippet_executes() -> None:
    """Execute the README DifferentiableWaveSolver snippet on a compact CFRP grid."""
    torch = pytest.importorskip("torch")

    raw_cfg = yaml.safe_load((REPO / "configs" / "02_plate_cfrp.yaml").read_text(encoding="utf-8"))
    raw_cfg["solver"].update({"device": "cpu", "precision": "double", "duration": 0.5e-6})
    raw_cfg["mesh"].update({"nx": 16, "ny_per_region": [1] * 8, "degree": 1})
    raw_cfg["sensors"].update({"n_sensors": 5, "sensor_offset": 0.005, "sensor_pitch": 0.002})
    raw_cfg["postprocess"]["run_postprocess"] = False
    raw_cfg["output"].update({"write_vtk": False, "quick_plot": False})
    cfg = ws.parse_and_resolve_config(custom_cfg=raw_cfg)
    model = ws.build_problem(cfg)
    solver = ws.DifferentiableWaveSolver(model, device="cpu", precision="double")
    scale = torch.ones(solver.n_solid_regions, dtype=torch.float64, requires_grad=True)
    pred = solver(stiffness_scale=scale)
    pred.pow(2).mean().backward()
    assert scale.grad is not None
    assert bool(torch.isfinite(scale.grad).all())


@pytest.mark.slow
def test_quickstart_notebook_executes_end_to_end(tmp_path: Path) -> None:
    """Execute every code cell of notebooks/quickstart.ipynb end-to-end under Agg."""
    assert QUICKSTART_NB.is_file()
    nb_out_root = tmp_path / "nb_outputs"
    nb_out_root.mkdir()

    runner = (
        "import json, pathlib, matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "plt.show = lambda *a, **k: None\n"
        f"nb = json.loads(pathlib.Path({str(QUICKSTART_NB)!r}).read_text(encoding='utf-8'))\n"
        "ns = {}\n"
        "for i, cell in enumerate(nb.get('cells', [])):\n"
        "    if cell.get('cell_type') == 'code':\n"
        "        src = ''.join(cell.get('source', [])) if isinstance(cell.get('source'), list) "
        "else str(cell.get('source', ''))\n"
        "        exec(compile(src, f'quickstart.ipynb#cell{i}', 'exec'), ns)\n"
        "assert pathlib.Path(ns['archive_path']).is_file()\n"
        "assert (pathlib.Path(ns['result_dir']) / 'full_analysis.png').is_file()\n"
    )
    env = _clean_env()
    env["TMP"] = str(nb_out_root)
    env["TEMP"] = str(nb_out_root)
    env["TMPDIR"] = str(nb_out_root)
    proc = subprocess.run(
        [sys.executable, "-c", runner],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Notebook execution failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert list(nb_out_root.rglob("sensor_data.npz")), "Notebook did not produce sensor_data.npz"
    assert list(nb_out_root.rglob("full_analysis.png")), (
        "Notebook did not produce full_analysis.png"
    )
