"""Parallel VTK .pvtr + per-rank .vtr + .pvd wavefield writer for 3D MPI."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wavesimfem.errors import ConfigError, NonFiniteStateError
from wavesimfem.materials import _gll_1d
from wavesimfem.matrix_free._mpi.comm import _MPI4PyWrapper
from wavesimfem.reporting import warn
from wavesimfem.storage import atomic_output

if TYPE_CHECKING:
    from wavesimfem.matrix_free._mpi.decomp import LocalSubmodelBundle3D


class ParallelStructuredVTKWriter:
    """ParaView Parallel RectilinearGrid (``.pvtr`` + per-rank ``.vtr`` + ``.pvd``) exporter."""

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        bundle: LocalSubmodelBundle3D,
        comm: Any,
        *,
        dtype: str | np.dtype[Any] = "float32",
        compression_level: int = 1,
    ) -> None:
        from wavesimfem.vtk_export import _resolve_vtk_dtype

        self.output_dir = Path(output_dir)
        self.snap_dir = self.output_dir / "vtk_snapshots"
        self.bundle = bundle
        self.model = bundle.model
        self.decomp = bundle.decomp
        self.comm = comm
        self.field_dtype = _resolve_vtk_dtype(dtype)
        if (
            isinstance(compression_level, (bool, np.bool_))
            or not isinstance(compression_level, (int, np.integer))
            or not (-1 <= int(compression_level) <= 9)
        ):
            raise ValueError(
                f"VTK compression_level must be an integer in [-1, 9], got {compression_level!r}"
            )
        self.compression_level = int(compression_level)
        vtk_mode = str(self.model.cfg.get("vtk_mode", "auto")).strip().lower()
        if vtk_mode in ("slices", "surface") and self.decomp.rank == 0:
            warn(
                f"output.vtk_mode={vtk_mode!r} is not supported by ParallelStructuredVTKWriter "
                "under MPI; writing full 3D volume .pvtr/.vtr snapshots instead."
            )
        try:
            if self.decomp.rank == 0:
                self.snap_dir.mkdir(parents=True, exist_ok=True)
            comm.Barrier()
        except BaseException as exc:
            self._abort_if_real_mpi(exc)
            raise

        # Precompute y coordinates matching StructuredVTKWriter
        m = self.model
        deg = m.degree
        gll_x, _, _ = _gll_1d(deg)
        self.y_solid = np.zeros(m.Ny_s, dtype=np.float64)
        self.y_fluid = np.zeros(m.Ny_f, dtype=np.float64)
        for rs in m.regions:
            arr = self.y_fluid if rs.is_fluid else self.y_solid
            for e in range(rs.ny):
                b = rs.node_row_start + e * deg
                arr[b : b + deg + 1] = rs.y_bot + (e + gll_x) * rs.hy

        self._solid_entries: list[tuple[float, int, str]] = []
        self._fluid_entries: list[tuple[float, int, str]] = []

    def _abort_if_real_mpi(self, exc: BaseException) -> None:
        if (
            isinstance(self.comm, _MPI4PyWrapper)
            and self.comm.Get_size() > 1
            and not isinstance(exc, (ConfigError, NonFiniteStateError))
        ):
            d = self.decomp
            sys.stderr.write(
                f"[MPI rank {d.rank}/{d.size}] ParallelStructuredVTKWriter failure "
                f"({type(exc).__name__}: {exc}); aborting MPI communicator.\n"
            )
            sys.stderr.flush()
            self.comm.Abort(1)

    def __enter__(self) -> ParallelStructuredVTKWriter:
        return self

    def __exit__(self, exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        if exc_type is None:
            try:
                self.flush_pvd()
            except BaseException as exc:
                self._abort_if_real_mpi(exc)
                raise

    def _piece_extent(self, ny_slab: int) -> tuple[int, int, int, int, int, int]:
        d = self.decomp
        ix0 = d.ix0
        ix1 = ix0 + d.degree * d.nx_loc
        iz0 = d.iz0
        iz1 = iz0 + d.degree * d.nz_loc
        return (ix0, ix1, 0, ny_slab - 1, iz0, iz1)

    def _close_loc_periodic(self, arr: np.ndarray) -> np.ndarray:
        out = arr
        if self.decomp.local_periodic_z:
            out = np.concatenate([out, out[:, :1, ...]], axis=1)
        if self.decomp.local_periodic_x:
            out = np.concatenate([out, out[:, :, :1, ...]], axis=2)
        perm = (1, 0, 2, 3) if out.ndim == 4 else (1, 0, 2)
        return np.ascontiguousarray(out.transpose(perm))

    def _loc_coords_closed(self) -> tuple[np.ndarray, np.ndarray]:
        xc = self.bundle.x_coords_loc
        zc = self.bundle.z_coords_loc
        if self.decomp.local_periodic_x:
            xc = np.concatenate([xc, [float(self.model.layout.plate_length)]])
        if self.decomp.local_periodic_z:
            plate_width = self.model.layout.plate_width
            if plate_width is None:
                raise ConfigError("3D mesh layout requires plate_width for periodic z VTK export")
            zc = np.concatenate([zc, [float(plate_width)]])
        return xc, zc

    def _write_pvtr_master(
        self,
        path: Path,
        whole_extent: tuple[int, int, int, int, int, int],
        piece_specs: list[tuple[tuple[int, int, int, int, int, int], str]],
        point_fields: list[tuple[str, int]],
    ) -> None:
        from wavesimfem.vtk_export import _VTK_TYPE_MAP

        vtype = _VTK_TYPE_MAP[self.field_dtype.newbyteorder("<")]
        we = " ".join(str(v) for v in whole_extent)
        lines = [
            '<?xml version="1.0" encoding="utf-8"?>',
            '<VTKFile type="PRectilinearGrid" version="1.0" byte_order="LittleEndian">',
            f'  <PRectilinearGrid WholeExtent="{we}" GhostLevel="0">',
            "    <PCoordinates>",
            '      <PDataArray type="Float64" Name="x"/>',
            '      <PDataArray type="Float64" Name="y"/>',
            '      <PDataArray type="Float64" Name="z"/>',
            "    </PCoordinates>",
            "    <PPointData>",
            *(
                f'      <PDataArray type="{vtype}" Name="{name}" NumberOfComponents="{ncomp}"/>'
                for name, ncomp in point_fields
            ),
            "    </PPointData>",
            *(
                f'    <Piece Extent="{" ".join(str(v) for v in ext)}" Source="{src}"/>'
                for ext, src in piece_specs
            ),
            "  </PRectilinearGrid>",
            "</VTKFile>",
            "",
        ]
        with atomic_output(path, binary=False) as fh:
            fh.write("\n".join(lines))

    def write_step(
        self,
        step: int,
        time_val: float,
        *,
        u1: np.ndarray | None = None,
        u2: np.ndarray | None = None,
        u3: np.ndarray | None = None,
        v1: np.ndarray | None = None,
        v2: np.ndarray | None = None,
        v3: np.ndarray | None = None,
        p: np.ndarray | None = None,
    ) -> None:
        from wavesimfem.vtk_export import _write_vtr_file

        m = self.model
        d = self.decomp
        dt = self.field_dtype

        limit = float(np.finfo(dt).max)
        local_arrays = [a for a in (u1, u2, u3, v1, v2, v3, p) if a is not None and a.size > 0]
        local_ok = 1.0
        for a in local_arrays:
            lo = float(a.min())
            hi = float(a.max())
            if not (math.isfinite(lo) and math.isfinite(hi)) or abs(lo) > limit or abs(hi) > limit:
                local_ok = 0.0
                break
        if self.comm.allreduce_min(local_ok) < 1.0:
            raise NonFiniteStateError(
                f"Non-finite wavefield state at VTK snapshot step {step} (or overflows {dt})"
            )

        xc, zc = self._loc_coords_closed()
        nx_end = d.degree * d.nx_global
        nz_end = d.degree * d.nz_global

        try:
            if m.Ny_s > 0 and u1 is not None and u2 is not None and u3 is not None:
                for slab in m.solid_slabs:
                    r0, r1 = slab.node_row_start, slab.node_row_end + 1
                    ny_slab = r1 - r0
                    disp = np.stack([u1[r0:r1], u2[r0:r1], u3[r0:r1]], axis=-1).astype(dt)
                    arrs: list[tuple[str, np.ndarray, int]] = [
                        ("displacement", self._close_loc_periodic(disp), 3)
                    ]
                    pfields = [("displacement", 3)]
                    if v1 is not None and v2 is not None and v3 is not None:
                        vel = np.stack([v1[r0:r1], v2[r0:r1], v3[r0:r1]], axis=-1).astype(dt)
                        arrs.append(("velocity", self._close_loc_periodic(vel), 3))
                        pfields.append(("velocity", 3))
                    piece_name = f"solid_step{step:07d}_slab{slab.slab_id}_r{d.rank:04d}.vtr"
                    ext = self._piece_extent(ny_slab)
                    _write_vtr_file(
                        self.snap_dir / piece_name,
                        xc,
                        self.y_solid[r0:r1],
                        arrs,
                        z_coords=zc,
                        compression_level=self.compression_level,
                        extent=ext,
                    )
                    gathered = self.comm.gather((ext, piece_name), root=0)
                    if d.rank == 0 and gathered is not None:
                        pvtr_name = f"solid_step{step:07d}_slab{slab.slab_id}.pvtr"
                        self._write_pvtr_master(
                            self.snap_dir / pvtr_name,
                            (0, nx_end, 0, ny_slab - 1, 0, nz_end),
                            gathered,
                            pfields,
                        )
                        self._solid_entries.append(
                            (float(time_val), slab.slab_id, f"vtk_snapshots/{pvtr_name}")
                        )

            if m.Ny_f > 0 and p is not None:
                for slab in m.fluid_slabs:
                    r0, r1 = slab.node_row_start, slab.node_row_end + 1
                    ny_slab = r1 - r0
                    pres_vtr = self._close_loc_periodic(np.asarray(p[r0:r1], dtype=dt))
                    piece_name = f"fluid_step{step:07d}_slab{slab.slab_id}_r{d.rank:04d}.vtr"
                    ext = self._piece_extent(ny_slab)
                    _write_vtr_file(
                        self.snap_dir / piece_name,
                        xc,
                        self.y_fluid[r0:r1],
                        [("pressure", pres_vtr, 1)],
                        z_coords=zc,
                        compression_level=self.compression_level,
                        extent=ext,
                    )
                    gathered = self.comm.gather((ext, piece_name), root=0)
                    if d.rank == 0 and gathered is not None:
                        pvtr_name = f"fluid_step{step:07d}_slab{slab.slab_id}.pvtr"
                        self._write_pvtr_master(
                            self.snap_dir / pvtr_name,
                            (0, nx_end, 0, ny_slab - 1, 0, nz_end),
                            gathered,
                            [("pressure", 1)],
                        )
                        self._fluid_entries.append(
                            (float(time_val), slab.slab_id, f"vtk_snapshots/{pvtr_name}")
                        )

            self.comm.Barrier()
            if d.rank == 0:
                self.flush_pvd()
        except BaseException as exc:
            self._abort_if_real_mpi(exc)
            raise

    def flush_pvd(self) -> None:
        if self.decomp.rank != 0:
            return
        for fname, entries in (
            ("solid_wavefield.pvd", self._solid_entries),
            ("fluid_pressure.pvd", self._fluid_entries),
        ):
            if not entries:
                continue
            lines = [
                '<?xml version="1.0" encoding="utf-8"?>',
                '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
                "  <Collection>",
                *(
                    f'    <DataSet timestep="{t:.12g}" group="" part="{part}" file="{rel}"/>'
                    for t, part, rel in entries
                ),
                "  </Collection>",
                "</VTKFile>",
                "",
            ]
            with atomic_output(self.output_dir / fname, binary=False) as fh:
                fh.write("\n".join(lines))
