#!/bin/sh
# Runtime entrypoint for WaveSimFEM containers.
# Ensures FFCx JIT compilation, Matplotlib, and CuPy have writable, per-UID
# cache directories when executed as an arbitrary non-root UID (for example
# `docker run --user $(id -u):$(id -g) --read-only --tmpfs /tmp ...`) without
# clobbering user-supplied cache variables or sharing /tmp cache paths across
# users on multi-tenant HPC nodes.
set -eu

if [ -z "${HOME:-}" ] || [ ! -d "${HOME}" ] || [ ! -w "${HOME}" ]; then
    _uid="$(id -u)"
    _cache_root="${TMPDIR:-/tmp}/wavesimfem-${_uid}"
    mkdir -p -m 0700 "${_cache_root}"
    chmod 0700 "${_cache_root}"
    mkdir -p "${_cache_root}/cache" "${_cache_root}/matplotlib" "${_cache_root}/cupy"
    export HOME="${_cache_root}"
    export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${_cache_root}/cache}"
    export MPLCONFIGDIR="${MPLCONFIGDIR:-${_cache_root}/matplotlib}"
    export CUPY_CACHE_DIR="${CUPY_CACHE_DIR:-${_cache_root}/cupy}"
fi

if [ "$#" -eq 0 ]; then
    set -- wavesim --help
fi

exec "$@"
