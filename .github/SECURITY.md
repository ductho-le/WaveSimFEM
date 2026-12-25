# Security Policy

WaveSimFEM protects the safety and integrity of scientific simulation workflows. This policy states which versions receive security fixes, explains how to report vulnerabilities privately, and summarizes the security boundaries when running WaveSimFEM on workstations or computing clusters.

## Supported Versions

Security updates are delivered for the current minor release line. Older minor lines should upgrade to the latest release to receive fixes.

| Version | Supported |
| :-- | :-- |
| 1.5.x | :white_check_mark: |
| < 1.5 | :x: |

## Reporting a Vulnerability

If you discover a security issue in WaveSimFEM, report it privately rather than opening a public GitHub issue. Email the maintainer directly at [ductho.le@outlook.com](mailto:ductho.le@outlook.com), or open a private draft report through [GitHub Security Advisories](https://github.com/ductho-le/WaveSimFEM/security/advisories/new). We aim to acknowledge every report within 48 hours and coordinate a fix before public disclosure.

## Security Boundaries and Safe Usage

### Safe Archive Loading

All WaveSimFEM postprocessing, verification, and utility readers open NumPy `.npz` archives strictly with `allow_pickle=False`. Disabling pickle deserialization prevents arbitrary Python bytecode execution when inspecting saved wavefield files. Even with this guard in place, verify checksums and treat archives received from untrusted sources with standard care.

### Strict Configuration Parsing

YAML configurations are parsed exclusively through `_UniqueSafeLoader`, which subclasses `yaml.SafeLoader` to block arbitrary YAML object tags, duplicate keys, and unrecognized schema fields. TOML and JSON configurations are read with Python's standard library `tomllib` and `json` modules. Strict validation rejects unexpected inputs before mesh generation or solver execution starts.

### External LaTeX Rendering

Enabling `output.usetex: true` invokes local `latex`, `dvipng`, and Ghostscript binaries through Matplotlib to render figure text. External TeX rendering is disabled by default so standard runs rely only on Matplotlib's built-in fonts. Do not enable `usetex: true` when plotting archives or configurations supplied by untrusted parties.

### Output Paths, GPUs, and Cluster Execution

WaveSimFEM writes archives and reports atomically while respecting the process umask and existing file permissions. Assign a dedicated `output_dir` for each run rather than writing into shared world-writable directories. Optional GPU and multi-node execution run CuPy kernels and optional `mpi4py` collectives locally inside the user's allocated devices and cluster job, without opening external network services.
