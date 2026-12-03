# syntax=docker/dockerfile:1
#
# WaveSimFEM container images (CPU/MPI and NVIDIA CUDA 12)
#
# Build locally from the repository root:
#   docker build -t wavesimfem:cpu .
#   docker build --target cuda -t wavesimfem:cuda .
#
# Run:
#   docker run --rm -v "$PWD:/work" wavesimfem:cpu \
#       wavesim -c configs/01_plate_aluminum_lamb.yaml
#   docker run --rm --gpus all -v "$PWD:/work" wavesimfem:cuda \
#       wavesim -c configs/01_plate_aluminum_lamb.yaml --device cuda

# Keep in sync with fenics-dolfinx in environment.yml.
ARG DOLFINX_TAG=v0.10.0

FROM ghcr.io/fenics/dolfinx/dolfinx:${DOLFINX_TAG} AS base

LABEL org.opencontainers.image.title="WaveSimFEM" \
      org.opencontainers.image.description="GPU-accelerated finite element framework for acoustic and elastic wave propagation in layered media" \
      org.opencontainers.image.url="https://github.com/ductho-le/WaveSimFEM" \
      org.opencontainers.image.source="https://github.com/ductho-le/WaveSimFEM" \
      org.opencontainers.image.documentation="https://github.com/ductho-le/WaveSimFEM#readme" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.authors="Ductho Le"

# Headless plotting and single-thread BLAS/OpenMP defaults (safe for MPI ranks
# and multi-user HPC runs when pulled with Apptainer).
ENV MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    BLIS_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install WaveSimFEM into the pre-configured /dolfinx-env virtual environment
# while pinning the base image's NumPy version to preserve the DOLFINx ABI.
WORKDIR /tmp/wavesimfem-src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -c "import numpy; print(f'numpy=={numpy.__version__}')" > /tmp/constraints.txt \
    && pip install --no-cache-dir -c /tmp/constraints.txt . \
    && rm -rf /tmp/wavesimfem-src /tmp/constraints.txt

# Bundle the flagship example configurations so the image is immediately usable
# without cloning the repository.
COPY configs /opt/wavesimfem/configs

# Runtime entrypoint ensuring writable per-UID caches for non-root Docker runs.
COPY containers/entrypoint.sh /usr/local/bin/wavesim-entrypoint
RUN chmod 0755 /usr/local/bin/wavesim-entrypoint && mkdir -p /work

WORKDIR /work

ENTRYPOINT ["/usr/local/bin/wavesim-entrypoint"]
CMD ["wavesim", "--help"]

# ---------------------------------------------------------------------------
# CUDA 12 GPU target (self-contained CuPy + CUDA 12 runtime/NVRTC/cuSPARSE
# wheels; requires only an NVIDIA host driver with `--gpus all` or `--nv`).
# ---------------------------------------------------------------------------
FROM base AS cuda

LABEL org.opencontainers.image.description="WaveSimFEM with NVIDIA CUDA 12 GPU support (CuPy)"

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN python -c "import numpy; print(f'numpy=={numpy.__version__}')" > /tmp/constraints.txt \
    && pip install --no-cache-dir -c /tmp/constraints.txt "cupy-cuda12x[ctk]>=13" \
    && rm -f /tmp/constraints.txt

# ---------------------------------------------------------------------------
# Default CPU + MPI target (kept last so plain `docker build .` stays lean).
# ---------------------------------------------------------------------------
FROM base AS cpu
