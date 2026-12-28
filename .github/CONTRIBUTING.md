# Contributing to WaveSimFEM

Thank you for contributing to WaveSimFEM. This guide explains how to set up a local development environment, follow the repository's code standards, run the test and verification suites, and prepare a release. You can help by opening bug reports with your operating system, library versions, and a minimal YAML reproducer. You can also propose new physics models or speedups, submit pull requests with unit and physics tests, or improve guides and examples in [`configs/`](../configs/).

## Development Setup

WaveSimFEM installs directly with `pip` in any Python 3.11 or newer environment. Create a virtual environment, install the package in editable mode with the extras matching your hardware, and enable pre-commit hooks so formatting and hygiene checks run automatically on every commit.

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

Conda users may run `conda create -n wavesim python=3.11 pip -y` and `conda activate wavesim` instead of creating a virtual environment. Installing the `gmsh` extra unlocks CAD and irregular-domain tests; on Ubuntu or Debian, install `libglu1-mesa` if Gmsh reports a missing OpenGL library. Without Gmsh, PyTorch, or an NVIDIA GPU, the corresponding tests skip automatically, so always inspect the skip summary before reporting full validation.

### Verify Installation

Confirm that the command-line entry point works, a dry run validates cleanly, fast CI tests pass, and both Ruff and Mypy report zero warnings before starting edits.

```bash
wavesim --version
wavesim -c configs/01_plate_aluminum_lamb.yaml --dry-run
python -m pytest -m ci -q
ruff check src tests tools
ruff format --check src tests tools
mypy src/wavesimfem
```

## Code Quality

WaveSimFEM uses Ruff `0.16.9` for linting and formatting and Mypy `2.5.0` for static type checking, enforced locally by pre-commit hooks and remotely in continuous integration. Once `pre-commit install` has run, every commit checks Python style, import sorting, lint rules, type annotations, file syntax, LF line endings, and stray cache files.

| Check | Purpose |
| :-- | :-- |
| `forbid-junk` | Blocks committing caches, build outputs, `.DS_Store`, or coverage files |
| Ruff linter and formatter | Enforces PEP 8 style, import order, lint rules, and 100-character line width |
| Mypy type checker | Enforces zero type errors across `src/wavesimfem/` |
| File and syntax hygiene | Validates YAML, TOML, JSON, and Python AST syntax, LF endings, and file size caps |

An optional manual `clean-junk` hook removes regenerable cache folders without touching tracked files, `results_*` directories, or `manuscript/`. Run all hooks across the tree before pushing, or invoke the manual cleanup hook when needed.

```bash
pre-commit run --all-files
pre-commit run clean-junk --hook-stage manual
```

### Code Style Guidelines

Follow PEP 8 with a 100-character line limit targeting Python 3.11 and newer, and keep type annotations clean on all public and internal modules since `py.typed` is shipped with the package. Keep top-level exports in `src/wavesimfem/__init__.py` lazy so lightweight utility and postprocessing modules load quickly without importing GPU or heavy solver backends. Whenever Ruff or Mypy is upgraded, keep the pinned versions synchronized across `pyproject.toml`, `.pre-commit-config.yaml`, and `.github/workflows/tests.yml`, and confirm with `python tools/check_release.py --check-pins`.

## Running Tests and Verification

Run the local test suite before opening a pull request. Use `python -m pytest` for the full suite including slow analytical physics benchmarks, or `python -m pytest -m "not slow"` for fast feedback during editing. When changing acoustic, 3D solver, or CUDA kernel code, also run the dedicated verification and GPU benchmark scripts.

```bash
# Full local test suite
python -m pytest

# Fast local subset excluding slow physics benchmarks
python -m pytest -m "not slow"

# Analytical 2D acoustic verification
python tools/verify_acoustics.py --case all

# Multi-tier 3D verification and Tier 3 GPU gate
python tools/verify_3d_suite.py --tier all
python tools/benchmark_3d.py
```

Before cutting a release or changing packaging metadata, build the wheel and source distribution, validate metadata with `twine`, and run the installed smoke test from outside the source checkout.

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

### Continuous Integration

Every push to `main`, pull request, and release tag runs the fast workflow in [`tests.yml`](workflows/tests.yml). The lint job checks Ruff formatting, lint rules, tool version pins, and Mypy on Linux. Core test jobs then run the curated `-m ci` suite across Linux, Windows, and macOS on Python 3.11 and 3.13, with Gmsh installed on Linux and minimal core installs on Windows and macOS. Separate jobs run a two-rank OpenMPI smoke test on Linux, verify `--dry-run` on all bundled examples, build and check the wheel and source archive with `twine check --strict`, and execute `tools/smoke_installed.py` outside the repository checkout (testing both wheel and source distributions on Linux for every push/PR, and across Linux, Windows, and macOS during release `workflow_call`). A manual `full-cpu` job is also available through workflow dispatch to run the full non-GPU test suite across all three operating systems.

## Pull Request Process

Start by forking the repository and creating a focused feature branch with `git checkout -b feat/your-feature`. Keep each pull request scoped to one clear change, add or update unit and physics tests under [`tests/`](../tests/), and record user-visible changes under `## [Unreleased]` in [`CHANGELOG.md`](../CHANGELOG.md). Run `pre-commit run --all-files` and `python -m pytest` locally, then open a pull request explaining the motivation, numerical or physical impact, and exact verification performed.

## Adding Example Configurations

Any new example configuration added under [`configs/`](../configs/) should follow the header, SI unit, and explicit mesh conventions documented in [`configs/README.md`](../configs/README.md). Layered configurations specify `mesh.nx`, `mesh.ny_per_region`, and in 3D `mesh.nz`, while custom-mesh configurations specify their mesh source, geometry, and element sizes. Always verify resource sizing with `wavesim -c configs/<your_file>.yaml --dry-run`, ensure `tests/solvers/test_examples.py` passes, and leave `output.usetex: false` unless the example specifically tests external TeX rendering.

## Releasing

Releases are automated by [`.github/workflows/release.yml`](workflows/release.yml). Pushing a semantic version tag `vX.Y.Z` validates release metadata and tool pins, then runs the full CI workflow across Linux, Windows, and macOS on Python 3.11 and 3.13 with isolated wheel and source-archive smoke checks. Once all checks pass, the workflow publishes to PyPI through OIDC Trusted Publishing and creates a GitHub Release from `CHANGELOG.md` with an attached CycloneDX software bill of materials.

Before pushing a release tag, move finished entries from `## [Unreleased]` into a dated `## [X.Y.Z]` section in [`CHANGELOG.md`](../CHANGELOG.md). Update the version string in [`pyproject.toml`](../pyproject.toml) and [`CITATION.cff`](../CITATION.cff) along with `date-released`. Validate the release metadata, synchronized pins, and offline Gate G15 reports locally with `tools/check_release.py --tag vX.Y.Z --check-pins --require-reports`, then commit, tag, and push so GitHub Actions executes the full release pipeline.

```bash
python tools/check_release.py --tag vX.Y.Z --check-pins --require-reports --notes-file /tmp/wavesimfem-notes.md

git add CHANGELOG.md pyproject.toml CITATION.cff
git commit -m "Release vX.Y.Z"
git tag vX.Y.Z
git push origin main vX.Y.Z
```

WaveSimFEM follows [Semantic Versioning](https://semver.org/). Major releases mark incompatible schema or public API changes. Minor releases add backward-compatible physics models and features, while patch releases deliver backward-compatible bug fixes.

## Questions

If you have questions about setup, numerical conventions, or a planned contribution, open an [issue](https://github.com/ductho-le/WaveSimFEM/issues) or start a [GitHub Discussion](https://github.com/ductho-le/WaveSimFEM/discussions).
