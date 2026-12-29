# Contributing to WaveSimFEM

Thank you for contributing to WaveSimFEM. This guide explains how to set up a local development environment, follow repository standards, run the test and verification suites, and prepare a release. Bug reports are most helpful when they include your operating system, library versions, and a minimal YAML reproducer. Pull requests are welcome for new physics models, performance improvements, tests, and example configurations in [`configs/`](../configs/).

## Development setup

WaveSimFEM installs directly with `pip` in any Python 3.11 or newer environment. Create a virtual environment, install the package in editable mode with the extras matching your hardware, and enable pre-commit hooks. Those hooks check formatting and repository hygiene automatically before every commit.

```bash
# Clone the repository
git clone https://github.com/ductho-le/WaveSimFEM.git
cd WaveSimFEM

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install WaveSimFEM in editable mode with Gmsh and dev tooling
python -m pip install -e ".[gmsh,dev]"

# Optional: add NVIDIA CUDA GPU and PyTorch adjoint support
python -m pip install -e ".[cuda,gmsh,torch,dev]"

# Install pre-commit hooks
pre-commit install
```

Conda setups can create a matching environment with `conda create -n wavesim python=3.11 pip -y` and `conda activate wavesim`. Installing the `gmsh` extra unlocks CAD and irregular-domain tests; on Ubuntu or Debian, install `libglu1-mesa` if Gmsh reports a missing OpenGL library. Without Gmsh, PyTorch, or an NVIDIA GPU, the corresponding tests skip automatically. Always inspect the skip summary before reporting full validation.

### Verify installation

Before making edits, verify that the command-line entry point works and that a dry run validates without errors. Run the fast CI test subset next. Confirm that both Ruff and Mypy report zero issues across the repository.

```bash
wavesim --version
wavesim -c configs/01_plate_aluminum_lamb.yaml --dry-run
python -m pytest -m ci -q
ruff check src tests tools
ruff format --check src tests tools
mypy src/wavesimfem
```

## Code quality

WaveSimFEM uses Ruff `0.16.9` for linting and formatting and Mypy `2.5.0` for static type checking. Local pre-commit hooks and remote CI enforce both tools identically. Once `pre-commit install` has run, every commit checks style, import order, lint rules, and static types. It also verifies file syntax, LF line endings, and stray cache files.

| Check | Purpose |
| :-- | :-- |
| `forbid-junk` | Blocks committing caches, build outputs, `.DS_Store`, or coverage files |
| Ruff linter and formatter | Enforces PEP 8 style, import order, lint rules, and 100-character line width |
| Mypy type checker | Enforces zero type errors across `src/wavesimfem/` |
| File and syntax hygiene | Validates YAML, TOML, JSON, and Python AST syntax, LF endings, and file size caps |

An optional manual `clean-junk` hook deletes regenerable cache folders without touching tracked files, `results_*` directories, or `manuscript/`. Run all hooks across the tree before pushing. Invoke the manual cleanup hook whenever caches accumulate.

```bash
pre-commit run --all-files
pre-commit run clean-junk --hook-stage manual
```

### Code style guidelines

Follow PEP 8 with a 100-character line limit targeting Python 3.11 and newer. Keep type annotations clean on every public and internal module because `py.typed` ships with the package. Keep top-level exports in `src/wavesimfem/__init__.py` lazy so lightweight utility and postprocessing modules load without importing GPU or heavy solver backends. Whenever Ruff or Mypy is upgraded, synchronize the pinned versions across `pyproject.toml`, `.pre-commit-config.yaml`, and `.github/workflows/tests.yml`, then confirm with `python tools/check_release.py --check-pins`.

## Running tests and verification

Run the local test suite before opening a pull request. Use `python -m pytest` for the full suite including slow analytical physics benchmarks, or `python -m pytest -m "not slow"` for fast feedback during editing. When editing acoustic, poroelastic, 3D solver, or CUDA kernel code, also run `tests/solvers/test_poroelastic.py` and the dedicated verification scripts below.

```bash
# Full local test suite
python -m pytest

# Fast local subset excluding slow physics benchmarks
python -m pytest -m "not slow"

# Biot poroelasticity solver and coverage suite
python -m pytest tests/solvers/test_poroelastic.py

# Analytical 2D acoustic verification
python tools/verify_acoustics.py --case all

# Multi-tier 3D verification and Tier 3 GPU gate
python tools/verify_3d_suite.py --tier all
python tools/benchmark_3d.py
```

Before cutting a release or changing packaging metadata, build both the wheel and source distribution. Validate their metadata with `twine`. Finally, install each archive into a fresh temporary environment and run `tools/smoke_installed.py` from outside the source checkout.

```bash
python -m build
python -m twine check --strict dist/*

SMOKE_DIR=$(mktemp -d)
python -m venv "$SMOKE_DIR/venv"
"$SMOKE_DIR/venv/bin/pip" install dist/*.whl
(cd "$SMOKE_DIR" && "$SMOKE_DIR/venv/bin/python" "$OLDPWD/tools/smoke_installed.py")
"$SMOKE_DIR/venv/bin/pip" install --force-reinstall --no-deps dist/*.tar.gz
(cd "$SMOKE_DIR" && "$SMOKE_DIR/venv/bin/python" "$OLDPWD/tools/smoke_installed.py")
rm -rf "$SMOKE_DIR"
```

### Continuous integration

Every push to `main`, pull request, and release tag triggers the workflow in [`tests.yml`](workflows/tests.yml). The lint job verifies Ruff formatting, lint rules, tool version pins, and Mypy on Linux. Core test jobs execute the curated `-m ci` suite across Linux, Windows, and macOS on Python 3.11 and 3.13, with Gmsh installed on Linux and minimal core installs on Windows and macOS. Separate jobs run a two-rank OpenMPI smoke test covering elastic, coupled, and Biot poroelastic domains on Linux, check `--dry-run` on all bundled examples, and validate wheel and sdist builds with `twine check --strict`. Those build jobs run `tools/smoke_installed.py` outside the checkout on Linux for every push or pull request and across all three operating systems during release workflows. A manual `full-cpu` workflow-dispatch job runs the full non-GPU test suite across Linux, Windows, and macOS.

## Pull request process

Fork the repository and create a focused branch with `git checkout -b feat/your-feature`. Keep each pull request scoped to one clear change. Add or update unit and physics tests under [`tests/`](../tests/), and record user-visible changes under `## [Unreleased]` in [`CHANGELOG.md`](../CHANGELOG.md). Run `pre-commit run --all-files` and `python -m pytest` locally before opening the pull request, and summarize the motivation, physical or numerical impact, and exact verification performed.

## Adding example configurations

Any new example configuration added under [`configs/`](../configs/) must follow the header, SI unit, and explicit mesh conventions documented in [`configs/README.md`](../configs/README.md). Layered configurations specify `mesh.nx`, `mesh.ny_per_region`, and in 3D `mesh.nz`, while custom-mesh configurations specify their mesh source, geometry, and element sizes. Verify resource sizing with `wavesim -c configs/<your_file>.yaml --dry-run`. Confirm that `tests/solvers/test_examples.py` passes, and leave `output.usetex: false` unless the example explicitly tests external TeX rendering.

## Releasing

Releases are automated by [`.github/workflows/release.yml`](workflows/release.yml). Pushing a semantic version tag `vX.Y.Z` validates release metadata and tool pins. It then runs the full CI workflow across Linux, Windows, and macOS on Python 3.11 and 3.13 with isolated wheel and source-archive smoke checks. Once every check passes, the workflow publishes to PyPI through OIDC Trusted Publishing and creates a GitHub Release from `CHANGELOG.md` with an attached CycloneDX software bill of materials.

Before pushing a release tag, move finished notes from `## [Unreleased]` into a dated `## [X.Y.Z]` heading in [`CHANGELOG.md`](../CHANGELOG.md). Sync the version in [`pyproject.toml`](../pyproject.toml), [`CITATION.cff`](../CITATION.cff), and the BibTeX entry in [`README.md`](../README.md), and update `date-released`. Run `tools/check_release.py --tag vX.Y.Z --check-pins --require-reports` to verify metadata, pins, and Gate G15 reports locally. Once it exits cleanly, commit, tag, and push to trigger the release workflow.

```bash
python tools/check_release.py --tag vX.Y.Z --check-pins --require-reports --notes-file /tmp/wavesimfem-notes.md

git add CHANGELOG.md pyproject.toml CITATION.cff README.md
git commit -m "Release vX.Y.Z"
git tag vX.Y.Z
git push origin main vX.Y.Z
```

WaveSimFEM follows [Semantic Versioning](https://semver.org/). Major releases mark incompatible schema or public API changes. Minor releases add backward-compatible physics models and features, and patch releases deliver backward-compatible bug fixes.

## Questions

If you have questions about setup, numerical conventions, or a planned contribution, open an [issue](https://github.com/ductho-le/WaveSimFEM/issues) or start a [GitHub Discussion](https://github.com/ductho-le/WaveSimFEM/discussions). Include your platform, Python version, and a minimal configuration snippet so maintainers can reproduce the issue quickly.
