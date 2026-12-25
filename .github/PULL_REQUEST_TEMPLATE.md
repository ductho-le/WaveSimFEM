## Summary

<!-- Describe what this PR changes and why. Link related issues if applicable (e.g., Fixes #12). -->

## Type of Change

- [ ] Bug fix (non-breaking change fixing an issue)
- [ ] Hardening / refactor (behavior-preserving change)
- [ ] Breaking change (fix or feature changing existing schema, CLI, or API)
- [ ] Documentation / example configuration update
- [ ] CI / packaging / maintenance

## Verification Checklist

### Code quality & tests
- [ ] `ruff check src tests tools` and `ruff format --check src tests tools` pass
- [ ] `mypy` passes with zero errors (when enabled for touched modules)
- [ ] `python -m pytest -p no:cacheprovider -m ci` passes locally
- [ ] Full / GPU / offline suite (`tools/full_suite.py`) run when solver, kernel, or release code is modified

### Regression & contract safety
- [ ] Golden archives (`tests/test_golden.py`) pass bit-identically on CPU FP64 (or any intentional update is justified and documented)
- [ ] Public API surface check (`python tools/gen_api_surface.py --check`) passes (and `docs/api_surface.txt` updated if exports intentionally changed)
- [ ] Backwards compatibility (`tests/test_compat.py`) against v1.4.0/v1.5.0 fixtures passes

### Changelog & documentation
- [ ] Updated `CHANGELOG.md` under `## [Unreleased]` (if user-visible)
- [ ] Updated docs (`README.md`, `docs/conventions.md`, `docs/numerical_guarantees.md`, `configs/template.yaml`) if conventions, guarantees, schema, or CLI changed
