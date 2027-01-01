"""2D Cartesian (Px, Pz) domain decomposition and rank-local submodel construction."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from wavesimfem.config import normalize_mpi_grid, parse_and_resolve_config
from wavesimfem.errors import ConfigError, MPIError
from wavesimfem.materials import (
    compute_mesh_layout,
    resolve_quadrature,
    structure_from_config,
)
from wavesimfem.matrix_free._mpi.halo import _halo_exchange_add_host
from wavesimfem.matrix_free.model_3d import (
    StructuredWaveModel3D,
    _build_structured_model_3d_window,
    _cell_gll_coords_1d,
    _HorizontalWindow3D,
)
from wavesimfem.numerics import check_grid_index_bounds
from wavesimfem.spec import resolve_structured_boundaries


# ---------------------------------------------------------------------------
# 2D Cartesian (Px, Pz) Decomposition Descriptor
# ---------------------------------------------------------------------------
def _choose_mpi_grid(
    size: int, nx: int, nz: int, mpi_grid: str | tuple[int, int] | list[int]
) -> tuple[int, int]:
    """Choose ``(Px, Pz)`` with ``Px * Pz == size``, ``Px <= nx``, and ``Pz <= nz``."""
    norm_grid = normalize_mpi_grid(mpi_grid)
    if norm_grid != "auto":
        assert isinstance(norm_grid, list)
        px, pz = norm_grid[0], norm_grid[1]
        if px * pz != size:
            raise MPIError(
                f"mpi_grid=({px}, {pz}) product {px * pz} does not match communicator size {size}"
            )
        if px > nx or pz > nz:
            raise MPIError(f"mpi_grid=({px}, {pz}) exceeds mesh element counts (nx={nx}, nz={nz})")
        return px, pz

    best: tuple[int, int] | None = None
    best_cost = float("inf")
    for px in range(1, size + 1):
        if size % px != 0:
            continue
        pz = size // px
        if px > nx or pz > nz:
            continue
        # Minimize halo perimeter: (nx/px) * (pz>1) + (nz/pz) * (px>1)
        halo_cost = (nz / pz) * (2 if px > 1 else 0) + (nx / px) * (2 if pz > 1 else 0)
        aspect_pen = abs((nx / px) - (nz / pz)) * 1e-3
        cost = halo_cost + aspect_pen
        if cost < best_cost:
            best_cost = cost
            best = (px, pz)
    if best is None:
        raise MPIError(
            f"Cannot factor {size} MPI ranks onto 3D mesh (nx={nx}, nz={nz}); "
            "require at least 1 element per rank along both x and z."
        )
    return best


def _split_range(n_global: int, p_dim: int, coord: int) -> tuple[int, int]:
    """Balanced contiguous partition of ``0..n_global`` across ``p_dim`` slabs."""
    base = n_global // p_dim
    rem = n_global % p_dim
    start = coord * base + min(coord, rem)
    end = start + base + (1 if coord < rem else 0)
    return start, end


@dataclass(frozen=True)
class CartesianDecomp3D:
    """2D Cartesian ``(Px, Pz)`` domain decomposition metadata for one MPI rank."""

    rank: int
    size: int
    px: int
    pz: int
    rx: int
    rz: int
    nx_global: int
    nz_global: int
    ex0: int
    ex1: int
    ez0: int
    ez1: int
    degree: int
    periodic_x: bool
    periodic_z: bool
    nbr_xm: int  # -1 if global exterior non-periodic
    nbr_xp: int
    nbr_zm: int
    nbr_zp: int

    @property
    def nx_loc(self) -> int:
        return self.ex1 - self.ex0

    @property
    def nz_loc(self) -> int:
        return self.ez1 - self.ez0

    @property
    def local_periodic_x(self) -> bool:
        return bool(self.periodic_x and self.px == 1)

    @property
    def local_periodic_z(self) -> bool:
        return bool(self.periodic_z and self.pz == 1)

    @property
    def Nx_loc(self) -> int:
        return self.degree * self.nx_loc if self.local_periodic_x else self.degree * self.nx_loc + 1

    @property
    def Nz_loc(self) -> int:
        return self.degree * self.nz_loc if self.local_periodic_z else self.degree * self.nz_loc + 1

    @property
    def ix0(self) -> int:
        return self.degree * self.ex0

    @property
    def iz0(self) -> int:
        return self.degree * self.ez0

    @property
    def Nx_global(self) -> int:
        return self.degree * self.nx_global if self.periodic_x else self.degree * self.nx_global + 1

    @property
    def Nz_global(self) -> int:
        return self.degree * self.nz_global if self.periodic_z else self.degree * self.nz_global + 1

    @classmethod
    def build(
        cls,
        rank: int,
        size: int,
        nx_global: int,
        nz_global: int,
        degree: int,
        *,
        periodic_x: bool = False,
        periodic_z: bool = False,
        mpi_grid: str | tuple[int, int] | list[int] = "auto",
    ) -> CartesianDecomp3D:
        if size < 1:
            raise MPIError(f"MPI communicator size must be >= 1, got {size}")
        if rank < 0 or rank >= size:
            raise MPIError(f"MPI rank {rank} out of range for communicator size {size}")
        check_grid_index_bounds(
            nx=nx_global,
            ny=1,
            nz=nz_global,
            degree=degree,
            dim=2,
            n_dofs=max(degree * nx_global + 1, degree * nz_global + 1),
            context="CartesianDecomp3D.build",
        )
        px, pz = _choose_mpi_grid(size, nx_global, nz_global, mpi_grid)
        rz = rank // px
        rx = rank % px
        ex0, ex1 = _split_range(nx_global, px, rx)
        ez0, ez1 = _split_range(nz_global, pz, rz)

        def _r(cx: int, cz: int) -> int:
            return cz * px + cx

        nbr_xm = _r((rx - 1) % px, rz) if (px > 1 and (rx > 0 or periodic_x)) else -1
        nbr_xp = _r((rx + 1) % px, rz) if (px > 1 and (rx < px - 1 or periodic_x)) else -1
        nbr_zm = _r(rx, (rz - 1) % pz) if (pz > 1 and (rz > 0 or periodic_z)) else -1
        nbr_zp = _r(rx, (rz + 1) % pz) if (pz > 1 and (rz < pz - 1 or periodic_z)) else -1

        return cls(
            rank=rank,
            size=size,
            px=px,
            pz=pz,
            rx=rx,
            rz=rz,
            nx_global=nx_global,
            nz_global=nz_global,
            ex0=ex0,
            ex1=ex1,
            ez0=ez0,
            ez1=ez1,
            degree=degree,
            periodic_x=periodic_x,
            periodic_z=periodic_z,
            nbr_xm=nbr_xm,
            nbr_xp=nbr_xp,
            nbr_zm=nbr_zm,
            nbr_zp=nbr_zp,
        )


# ---------------------------------------------------------------------------
# Local O(N_global / P) Submodel Builder
# ---------------------------------------------------------------------------
@dataclass
class LocalSubmodelBundle3D:
    """Rank-local 3D model slice plus global sensor & multiplicity metadata."""

    model: StructuredWaveModel3D
    decomp: CartesianDecomp3D
    x_coords_loc: np.ndarray
    z_coords_loc: np.ndarray
    x_coords_global: np.ndarray
    z_coords_global: np.ndarray
    n_sensors_global: int
    local_sensor_ids: np.ndarray  # (n_local_sensors,) int64 into 0..n_sensors_global
    global_sensor_coords: np.ndarray
    mult_x: np.ndarray  # (Nx_loc,) 1.0 interior, 0.5 shared seam
    mult_z: np.ndarray  # (Nz_loc,) 1.0 interior, 0.5 shared seam
    ndofs_global: int
    n_solid_dofs_global: int = 0
    n_fluid_dofs_global: int = 0


def build_local_submodel_3d(
    cfg: Mapping[str, Any],
    decomp: CartesianDecomp3D,
    comm: Any,
    summary: Mapping[str, Any] | None = None,
) -> LocalSubmodelBundle3D:
    """Build rank-local ``StructuredWaveModel3D`` with exact global seam masses & forcing."""
    cfg_dict = (
        dict(cfg) if "_config_source" in cfg else parse_and_resolve_config(custom_cfg=dict(cfg))
    )
    if int(cfg_dict.get("dimension", 2)) != 3:
        raise ConfigError("build_local_submodel_3d requires geometry.dimension=3")
    if str(cfg_dict.get("mesh_source", "layered")).strip().lower() != "layered":
        raise ConfigError("Multi-GPU MPI 3D engine supports structured layered 3D meshes only")
    summary_dict = dict(summary) if summary is not None else structure_from_config(cfg_dict)
    if summary_dict.get("has_poroelastic", False):
        raise ConfigError(
            "build_local_submodel_3d does not support poroelastic models; "
            "use solve_matrix_free_mpi_3d instead."
        )
    degree = int(cfg_dict["degree"])
    quadrature = resolve_quadrature(degree, cfg_dict.get("quadrature", "auto"), dim=3)
    if quadrature != "gll":
        raise ConfigError("Multi-GPU MPI 3D engine requires collocated GLL quadrature")

    layout = compute_mesh_layout(cfg_dict, summary_dict)
    if layout.h_z is None:
        raise ConfigError("3D mesh layout requires finite transverse spacing h_z")
    ny_tot = int(layout.ny)
    ny_s_est = sum(
        degree * int(ny_r) + 1
        for reg, ny_r in zip(summary_dict["all_regions"], layout.ny_per_region, strict=True)
        if reg.get("fluid_formulation") != "acoustic"
    )
    ny_f_est = sum(
        degree * int(ny_r) + 1
        for reg, ny_r in zip(summary_dict["all_regions"], layout.ny_per_region, strict=True)
        if reg.get("fluid_formulation") == "acoustic"
    )
    n_dofs_loc_est = (3 * ny_s_est + ny_f_est) * decomp.Nz_loc * decomp.Nx_loc
    check_grid_index_bounds(
        nx=decomp.nx_loc,
        ny=ny_tot,
        nz=decomp.nz_loc,
        degree=degree,
        dim=3,
        n_dofs=n_dofs_loc_est,
        buffer_bytes=max(n_dofs_loc_est * 8, (decomp.Nx_global + decomp.Nz_global) * 8),
        context="build_local_submodel_3d",
    )
    boundary_spec = resolve_structured_boundaries(cfg_dict, summary_dict, layout)
    hx, hz = float(layout.h_x), float(layout.h_z)
    window = _HorizontalWindow3D(
        ex0=decomp.ex0,
        nx_loc=decomp.nx_loc,
        nx_glob=decomp.nx_global,
        ez0=decomp.ez0,
        nz_loc=decomp.nz_loc,
        nz_glob=decomp.nz_global,
        local_periodic_x=decomp.local_periodic_x,
        local_periodic_z=decomp.local_periodic_z,
        global_periodic_x=decomp.periodic_x,
        global_periodic_z=decomp.periodic_z,
        owns_left=(decomp.rx == 0),
        owns_right=(decomp.rx == decomp.px - 1),
        owns_back=(decomp.rz == 0),
        owns_front=(decomp.rz == decomp.pz - 1),
        has_xm_nbr=(decomp.nbr_xm >= 0),
        has_xp_nbr=(decomp.nbr_xp >= 0),
        has_zm_nbr=(decomp.nbr_zm >= 0),
        has_zp_nbr=(decomp.nbr_zp >= 0),
        is_global_domain=False,
    )

    model, local_sensor_ids, pts_all, x_loc, z_loc = _build_structured_model_3d_window(
        cfg_dict,
        summary_dict,
        layout,
        boundary_spec,
        window,
        degree=degree,
        quadrature=quadrature,
        halo_add=lambda arr: _halo_exchange_add_host(arr, decomp, comm),
    )

    x_glob = _cell_gll_coords_1d(degree, decomp.nx_global, hx, periodic=decomp.periodic_x)
    z_glob = _cell_gll_coords_1d(degree, decomp.nz_global, hz, periodic=decomp.periodic_z)

    # Multiplicity weights for exact global fluid energy & DOF Allreduce
    mult_x = np.ones(decomp.Nx_loc, dtype=np.float64)
    if decomp.nbr_xm >= 0:
        mult_x[0] = 0.5
    if decomp.nbr_xp >= 0:
        mult_x[-1] = 0.5
    mult_z = np.ones(decomp.Nz_loc, dtype=np.float64)
    if decomp.nbr_zm >= 0:
        mult_z[0] = 0.5
    if decomp.nbr_zp >= 0:
        mult_z[-1] = 0.5

    # Global active solid & fluid DOF counts via exact multiplicity-weighted Allreduce
    w_mult = mult_z[:, None] * mult_x[None, :]
    loc_solid_dofs = 0.0
    if model.Ny_s > 0:
        for c in range(3):
            fm = (
                model.free_uy[c][:, None, None]
                & model.free_uz[c][None, :, None]
                & model.free_ux[c][None, None, :]
            ).astype(np.float64)
            loc_solid_dofs += float(np.sum(fm * w_mult[None, :, :]))
    loc_fluid_dofs = (
        float(np.sum(model.free_p_mask.astype(np.float64) * w_mult[None, :, :]))
        if model.Ny_f > 0
        else 0.0
    )
    glob_counts = np.asarray(
        comm.allreduce_sum(np.array([loc_solid_dofs, loc_fluid_dofs], dtype=np.float64))
    )
    n_solid_dofs_global = round(float(glob_counts[0]))
    n_fluid_dofs_global = round(float(glob_counts[1]))
    ndofs_global = n_solid_dofs_global + n_fluid_dofs_global
    if ndofs_global == 0:
        raise ConfigError("The configured 3D wave system has no active unknowns")

    return LocalSubmodelBundle3D(
        model=model,
        decomp=decomp,
        x_coords_loc=x_loc,
        z_coords_loc=z_loc,
        x_coords_global=x_glob,
        z_coords_global=z_glob,
        n_sensors_global=len(pts_all),
        local_sensor_ids=local_sensor_ids,
        global_sensor_coords=pts_all,
        mult_x=mult_x,
        mult_z=mult_z,
        ndofs_global=ndofs_global,
        n_solid_dofs_global=n_solid_dofs_global,
        n_fluid_dofs_global=n_fluid_dofs_global,
    )
