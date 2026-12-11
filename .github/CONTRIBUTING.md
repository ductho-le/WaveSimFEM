# Contributing to WaveSimFEM

Thank you for your interest in contributing to WaveSimFEM! This guide covers
development setup, code quality standards, verification procedures, and the
release workflow.

## Ways to Contribute

- **Bug Reports**: Open an issue with OS, Python/NumPy/SciPy/CuPy versions,
  and a minimal YAML configuration to reproduce the problem.
- **Feature Requests**: Propose new physics models, boundary conditions,
  post-processing diagnostics, or backend optimizations.
- **Code & Verification**: Submit pull requests with unit/physics tests.
- **Documentation & Examples**: Improve guides, docstrings, or benchmark
  configurations in [`configs/`](../configs/).

## Development Setup

WaveSimFEM is a 100% standalone pure-`pip` package with no Conda, Docker, or
system FEM dependencies:

```bash
# Clone the repository
git clone https://github.com/ductho-le/WaveSimFEM.git
cd WaveSimFEM

# Create and activate a virtual environment (Python 3.11+)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install WaveSimFEM in editable mode with dev & test tooling
python -m pip install -e ".[gmsh,dev]"

# Optional: NVIDIA CUDA GPU support
python -m pip install -e ".[cuda,gmsh,dev]"

# Install pre-commit hooks (recommended for all contributors)
pre-commit install
```

Conda users may use `conda create -n wavesim python=3.11 pip -y` and
`conda activate wavesim` instead of the virtual-environment commands.
The optional Gmsh extra enables CAD/irregular-domain tests. On Ubuntu/Debian,
install `libglu1-mesa` if the Gmsh library requires it. Without Gmsh or an NVIDIA
GPU, relevant tests skip; inspect the skip summary before claiming full validation.

### Verify Installation

```bash
# Check package version and CLI entry point
wavesim --version

# Inspect a configuration without assembling the mesh
wavesim -c configs/01_plate_aluminum_lamb.yaml --dry-run

# Run fast local tests
python -m pytest -m "not slow"

# Run linting and formatting checks
ruff check src tests tools
ruff format --check src tests tools
```

## Code Quality

WaveSimFEM uses **Ruff** (`0.16.9`) for linting and formatting, enforced by
both pre-commit hooks and CI.

### Automatic Checks (on every commit)

Once `pre-commit install` is run, commits automatically check:

| Check | Purpose |
|-------|---------|
| **`forbid-junk`** | Blocks committing caches, build artifacts, `.DS_Store`, or coverage files |
| **Ruff linter & formatter** | Enforces style, import order, bugbear/simplify rules, and 100-char formatting |
| **File & syntax hygiene** | YAML/TOML/JSON/AST validation, LF line endings, private-key detection, file size cap |

An optional manual **`clean-junk`** hook removes regenerable caches from the working tree
without touching tracked files, `results_*`, or `manuscript/`:

```bash
# Run all commit hooks before pushing
pre-commit run --all-files

# Optionally clean local caches / build artifacts manually
pre-commit run clean-junk --hook-stage manual
```

### Code Style Guidelines

- Follow PEP 8 (enforced by Ruff, `line-length = 100`, target Python 3.11+).
- Add type annotations on public functions and classes (`py.typed` is shipped).
- Preserve lazy top-level imports in `src/wavesimfem/__init__.py` so lightweight
  modules (`config`, `units`, `sources`, `analysis`, `lamb`, `characterisation`)
  import quickly without pulling in GPU or heavy solver modules.
- Keep `ruff==0.16.9` aligned across `pyproject.toml`,
  `.pre-commit-config.yaml`, and `.github/workflows/tests.yml`.

## Running Tests & Verification

Run the full local suite before opening a pull request:

```bash
# Full local test suite (CPU + live CUDA if available)
python -m pytest

# Fast local subset (excludes slow end-to-end physics verification)
python -m pytest -m "not slow"

# Continuum acoustic verification suite
python tools/verify_acoustics.py --case all
```

Validate packaging and isolated wheel/sdist installation outside the source tree:

```bash
python -m build
python -m twine check --strict dist/*

# Smoke-test the built wheel and sdist from an isolated directory & venv
SMOKE_DIR=$(mktemp -d)
python -m venv "$SMOKE_DIR/venv"
"$SMOKE_DIR/venv/bin/pip" install dist/*.whl
(cd "$SMOKE_DIR" && "$SMOKE_DIR/venv/bin/python" "$OLDPWD/tools/smoke_installed.py")
"$SMOKE_DIR/venv/bin/pip" install --force-reinstall --no-deps dist/*.tar.gz
(cd "$SMOKE_DIR" && "$SMOKE_DIR/venv/bin/python" "$OLDPWD/tools/smoke_installed.py")
rm -rf "$SMOKE_DIR"
```

### Continuous Integration

- **Every push to `main`, Pull Request, weekly schedule, and release tag** runs
  the pure-`pip` workflow in [`tests.yml`](workflows/tests.yml): Ruff lint &
   format checks, full CPU pytest matrix on Python 3.11 & 3.12 with coverage and Gmsh,
  CLI `--dry-run` checks across bundled configs, wheel/sdist build, `twine
  check --strict`, and isolated `smoke_installed.py` verification from outside
  the checkout.

## Pull Request Process

1. Fork the repository and create a branch (`git checkout -b feat/your-feature`).
2. Keep changes focused and add/update tests in [`tests/`](../tests/).
3. Update [`CHANGELOG.md`](../CHANGELOG.md) under `## [Unreleased]` for
   user-visible changes.
4. Run `pre-commit run --all-files` and `python -m pytest`.
5. Open a pull request describing the motivation, numerical/physical impact, and
   verification performed.

## Adding Example Configurations

When contributing a new configuration under [`configs/`](../configs/):

- Follow the header, unit, and mesh conventions documented in
  [`configs/README.md`](../configs/README.md). Layered models use `mesh.nx` and
  `mesh.ny_per_region`; custom models specify their source, geometry, and sizing.
- Verify dry-run sizing with `wavesim -c configs/<your_file>.yaml --dry-run`.
- Ensure the configuration passes `tests/solvers/test_examples.py` and uses
  `output.usetex: false` unless testing external LaTeX output explicitly.

## Releasing (Maintainers)

Releases are automated via [`.github/workflows/release.yml`](workflows/release.yml).
Pushing a semantic version tag (`vX.Y.Z`) validates metadata, runs lint and the
full Python 3.11/3.12 test matrix, verifies wheel/sdist installations, publishes
to PyPI via OIDC Trusted Publishing, and creates a GitHub Release with notes
extracted from `CHANGELOG.md`.

### Release Checklist

1. **Update [`CHANGELOG.md`](../CHANGELOG.md)**: Move items from
   `## [Unreleased]` into a dated `## [X.Y.Z] — YYYY-MM-DD` section.
2. **Bump version** in [`pyproject.toml`](../pyproject.toml) (`version = "X.Y.Z"`)
   and [`CITATION.cff`](../CITATION.cff) (`version: X.Y.Z`, `date-released`).
3. **Validate the tag locally** before tagging:

   ```bash
   python tools/check_release.py --tag vX.Y.Z --notes-file /tmp/wavesimfem-notes.md
   ```

4. **Commit, tag, and push**:

   ```bash
   git add CHANGELOG.md pyproject.toml CITATION.cff
   git commit -m "Release vX.Y.Z"
   git tag vX.Y.Z
   git push origin main vX.Y.Z
   ```

5. **GitHub Actions** runs the full release gate before publishing to PyPI
   (requires PyPI Trusted Publishing configured for the `pypi` environment) and
   creating the GitHub Release.

### Versioning

WaveSimFEM follows [Semantic Versioning](https://semver.org/):
- **MAJOR** (`1.0.0` → `2.0.0`): Incompatible schema or public API changes.
- **MINOR** (`0.4.0` → `0.5.0`): Backward-compatible features and physics models.
- **PATCH** (`0.4.0` → `0.4.1`): Backward-compatible bug fixes.

## Questions?

Open an [issue](https://github.com/ductho-le/WaveSimFEM/issues) or start a
[GitHub Discussion](https://github.com/ductho-le/WaveSimFEM/discussions).
