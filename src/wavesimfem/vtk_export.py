"""Pure-NumPy binary zlib-compressed ParaView VTK RectilinearGrid (.vtr / .pvd) exporter.

Writes strictly valid VTK XML RectilinearGrid (``.vtr``) files using standard
``vtkZLibDataCompressor`` + ``AppendedData encoding="base64"`` framing and
master ParaView collection (``.pvd``) indexes with zero external I/O or
VTK library dependencies.

Multi-slab layered stacks (e.g. a solid plate immersed between disjoint bottom
and top acoustic fluid half-spaces) write one ``.vtr`` piece per contiguous
slab per snapshot, referenced with ``part="k"`` in ``solid_wavefield.pvd`` and
``fluid_pressure.pvd`` so ParaView loads the entire layered domain seamlessly.
"""

from __future__ import annotations

import base64
import math
import os
import struct
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from wavesimfem.matrix_free.model import StructuredWaveModel
from wavesimfem.sparse_ops import node_coordinates

__all__ = [
    "StructuredVTKWriter",
    "UnstructuredVTKWriter",
    "read_vtr_file",
    "read_vtu_file",
]

_VTK_BLOCK_BYTES = 1 << 20  # 1 MiB compression blocks (well within UInt32 limits)
_VTK_TYPE_MAP = {
    np.dtype("<f4"): "Float32",
    np.dtype("<f8"): "Float64",
    np.dtype("<i4"): "Int32",
    np.dtype("<i8"): "Int64",
    np.dtype("|u1"): "UInt8",
}
_VTK_TO_NUMPY = {
    "Float32": np.dtype("<f4"),
    "Float64": np.dtype("<f8"),
    "Int32": np.dtype("<i4"),
    "Int64": np.dtype("<i8"),
    "UInt8": np.dtype("|u1"),
}
_CELL_TYPE_TO_VTK: dict[str, int] = {
    "tri3": 5,  # VTK_TRIANGLE
    "quad4": 9,  # VTK_QUAD
    "tri6": 22,  # VTK_QUADRATIC_TRIANGLE
    "quad9": 28,  # VTK_BIQUADRATIC_QUAD
}


def _encode_zlib_base64(array: np.ndarray, *, level: int = 1) -> str:
    """Encode a little-endian numeric array in VTK ``vtkZLibDataCompressor`` base64 framing."""
    raw = np.ascontiguousarray(array).tobytes()
    total = len(raw)
    if total == 0:
        header = struct.pack("<3I", 0, 0, 0)
        return base64.b64encode(header).decode("ascii")

    block_size = min(total, _VTK_BLOCK_BYTES)
    num_blocks = math.ceil(total / block_size)
    last_block_size = total - (num_blocks - 1) * block_size
    compressed_chunks: list[bytes] = []
    comp_sizes: list[int] = []
    for i in range(num_blocks):
        chunk = raw[i * block_size : (i + 1) * block_size]
        comp = zlib.compress(chunk, level=level)
        compressed_chunks.append(comp)
        comp_sizes.append(len(comp))

    header = struct.pack(
        f"<{3 + num_blocks}I",
        num_blocks,
        block_size,
        last_block_size,
        *comp_sizes,
    )
    b64_header = base64.b64encode(header).decode("ascii")
    b64_payload = base64.b64encode(b"".join(compressed_chunks)).decode("ascii")
    return b64_header + b64_payload


def _write_vtr_file(
    path: Path,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    point_arrays: list[tuple[str, np.ndarray, int]],
    *,
    compression_level: int = 1,
) -> None:
    """Write a single 2D VTK XML RectilinearGrid ``.vtr`` file."""
    nx_pts = len(x_coords)
    ny_pts = len(y_coords)
    extent = f"0 {nx_pts - 1} 0 {ny_pts - 1} 0 0"
    z_coords = np.array([0.0], dtype="<f8")

    blobs: list[str] = []
    offset = 0

    def _add_array(arr: np.ndarray) -> tuple[str, int]:
        nonlocal offset
        le_arr = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<"))
        vtk_type = _VTK_TYPE_MAP[le_arr.dtype]
        blob = _encode_zlib_base64(le_arr, level=compression_level)
        this_off = offset
        blobs.append(blob)
        offset += len(blob)
        return vtk_type, this_off

    coord_specs = []
    for cname, carr in (
        ("x", x_coords.astype("<f8")),
        ("y", y_coords.astype("<f8")),
        ("z", z_coords),
    ):
        vtype, off = _add_array(carr)
        coord_specs.append((cname, vtype, off))

    data_specs = []
    for name, arr, ncomp in point_arrays:
        vtype, off = _add_array(arr)
        data_specs.append((name, vtype, ncomp, off))

    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<VTKFile type="RectilinearGrid" version="1.0" byte_order="LittleEndian" '
        'header_type="UInt32" compressor="vtkZLibDataCompressor">',
        f'  <RectilinearGrid WholeExtent="{extent}">',
        f'    <Piece Extent="{extent}">',
        "      <Coordinates>",
    ]
    for cname, vtype, off in coord_specs:
        lines.append(
            f'        <DataArray type="{vtype}" Name="{cname}" format="appended" offset="{off}"/>'
        )
    lines.append("      </Coordinates>")
    lines.append("      <PointData>")
    for name, vtype, ncomp, off in data_specs:
        lines.append(
            f'        <DataArray type="{vtype}" Name="{name}" NumberOfComponents="{ncomp}" '
            f'format="appended" offset="{off}"/>'
        )
    lines.extend(
        [
            "      </PointData>",
            "      <CellData/>",
            "    </Piece>",
            "  </RectilinearGrid>",
            '  <AppendedData encoding="base64">',
            "_" + "".join(blobs),
            "  </AppendedData>",
            "</VTKFile>",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def _decode_zlib_base64(stream: str, offset: int, np_dtype: np.dtype) -> np.ndarray:
    """Decode one VTK ``vtkZLibDataCompressor`` base64 blob starting at ``offset``."""
    # First 3 UInt32s = 12 bytes -> 16 base64 chars; read header in two steps.
    head3 = base64.b64decode(stream[offset : offset + 16])
    num_blocks, block_size, last_block_size = struct.unpack("<3I", head3)
    if num_blocks == 0:
        return np.empty(0, dtype=np_dtype)
    header_bytes = (3 + num_blocks) * 4
    header_b64_len = ((header_bytes + 2) // 3) * 4
    header_raw = base64.b64decode(stream[offset : offset + header_b64_len])
    header_vals = struct.unpack(f"<{3 + num_blocks}I", header_raw)
    comp_sizes = header_vals[3:]
    total_comp = sum(comp_sizes)
    payload_b64_len = ((total_comp + 2) // 3) * 4
    payload_start = offset + header_b64_len
    comp_bytes = base64.b64decode(stream[payload_start : payload_start + payload_b64_len])

    out_chunks: list[bytes] = []
    pos = 0
    for sz in comp_sizes:
        out_chunks.append(zlib.decompress(comp_bytes[pos : pos + sz]))
        pos += sz
    raw = b"".join(out_chunks)
    expected = (num_blocks - 1) * block_size + last_block_size if num_blocks > 0 else 0
    if len(raw) != expected:
        raise ValueError(f"Decoded VTK payload length {len(raw)} != header expected {expected}")
    return np.frombuffer(raw, dtype=np_dtype).copy()


def read_vtr_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse and decompress a WaveSimFEM ``.vtr`` RectilinearGrid file."""
    tree = ET.parse(path)
    root = tree.getroot()
    if root.tag != "VTKFile" or root.attrib.get("type") != "RectilinearGrid":
        raise ValueError(f"Not a VTK RectilinearGrid XML file: {path}")
    appended = root.find("AppendedData")
    if appended is None or appended.text is None:
        raise ValueError("Missing AppendedData block in .vtr file")
    text = appended.text.strip()
    if not text.startswith("_"):
        raise ValueError("AppendedData block must begin with '_'")
    stream = text[1:]

    piece = root.find("./RectilinearGrid/Piece")
    if piece is None:
        raise ValueError("Missing RectilinearGrid/Piece element")
    extent = [int(v) for v in piece.attrib["Extent"].split()]

    coords: dict[str, np.ndarray] = {}
    for da in piece.findall("./Coordinates/DataArray"):
        dt = _VTK_TO_NUMPY[da.attrib["type"]]
        coords[da.attrib["Name"]] = _decode_zlib_base64(stream, int(da.attrib["offset"]), dt)

    point_data: dict[str, np.ndarray] = {}
    for da in piece.findall("./PointData/DataArray"):
        dt = _VTK_TO_NUMPY[da.attrib["type"]]
        ncomp = int(da.attrib.get("NumberOfComponents", "1"))
        arr = _decode_zlib_base64(stream, int(da.attrib["offset"]), dt)
        if ncomp > 1:
            arr = arr.reshape(-1, ncomp)
        point_data[da.attrib["Name"]] = arr

    return {
        "extent": extent,
        "x": coords["x"],
        "y": coords["y"],
        "z": coords["z"],
        "point_data": point_data,
    }


def _write_pvd_file(path: Path, entries: list[tuple[float, int, str]]) -> None:
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">',
        "  <Collection>",
    ]
    for timestep, part, rel_file in entries:
        lines.append(
            f'    <DataSet timestep="{timestep:.12g}" group="" part="{part}" file="{rel_file}"/>'
        )
    lines.extend(["  </Collection>", "</VTKFile>", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


class StructuredVTKWriter:
    """ParaView RectilinearGrid (``.vtr``) + collection (``.pvd``) writer for layered wavefields.

    Parameters
    ----------
    output_dir
        Directory where ``solid_wavefield.pvd``, ``fluid_pressure.pvd``, and
        per-snapshot ``vtk_snapshots/*.vtr`` files are written.
    model
        Structured layered model defining solid and fluid slabs and coordinates.
    dtype
        Field precision for stored point arrays: ``"float32"`` (default, compact
        ParaView animations) or ``"float64"``.
    compression_level
        zlib compression level ``0..9`` (default ``1`` for fast streaming).
    """

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        model: StructuredWaveModel,
        *,
        dtype: str | np.dtype[Any] | type[np.floating[Any]] = "float32",
        compression_level: int = 1,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.snap_dir = self.output_dir / "vtk_snapshots"
        self.model = model
        dt_norm = dtype.lower().strip() if isinstance(dtype, str) else np.dtype(dtype).name.lower()
        if dt_norm in ("float32", "single", "f4"):
            self.field_dtype = np.dtype("<f4")
        elif dt_norm in ("float64", "double", "f8"):
            self.field_dtype = np.dtype("<f8")
        else:
            raise ValueError(f"VTK field dtype must be 'float32' or 'float64', got {dtype!r}")
        self.compression_level = int(compression_level)
        self.x_coords, self.y_solid, self.y_fluid = node_coordinates(model)
        self._solid_entries: list[tuple[float, int, str]] = []
        self._fluid_entries: list[tuple[float, int, str]] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.snap_dir.mkdir(parents=True, exist_ok=True)

    def write_step(
        self,
        step: int,
        time_val: float,
        *,
        u1: np.ndarray | None = None,
        u2: np.ndarray | None = None,
        v1: np.ndarray | None = None,
        v2: np.ndarray | None = None,
        p: np.ndarray | None = None,
    ) -> None:
        """Write one time snapshot for every active solid and fluid slab."""
        m = self.model
        dt = self.field_dtype
        if m.Ny_s > 0 and u1 is not None and u2 is not None:
            for slab in m.solid_slabs:
                r0, r1 = slab.node_row_start, slab.node_row_end + 1
                ny_slab = r1 - r0
                disp = np.zeros((ny_slab, m.Nx, 3), dtype=dt)
                disp[:, :, 0] = u1[r0:r1]
                disp[:, :, 1] = u2[r0:r1]
                arrays: list[tuple[str, np.ndarray, int]] = [("displacement", disp, 3)]
                if v1 is not None and v2 is not None:
                    vel = np.zeros((ny_slab, m.Nx, 3), dtype=dt)
                    vel[:, :, 0] = v1[r0:r1]
                    vel[:, :, 1] = v2[r0:r1]
                    arrays.append(("velocity", vel, 3))
                fname = f"solid_step{step:07d}_slab{slab.slab_id}.vtr"
                _write_vtr_file(
                    self.snap_dir / fname,
                    self.x_coords,
                    self.y_solid[r0:r1],
                    arrays,
                    compression_level=self.compression_level,
                )
                self._solid_entries.append(
                    (float(time_val), slab.slab_id, f"vtk_snapshots/{fname}")
                )

        if m.Ny_f > 0 and p is not None:
            for slab in m.fluid_slabs:
                r0, r1 = slab.node_row_start, slab.node_row_end + 1
                pres = np.asarray(p[r0:r1], dtype=dt)
                fname = f"fluid_step{step:07d}_slab{slab.slab_id}.vtr"
                _write_vtr_file(
                    self.snap_dir / fname,
                    self.x_coords,
                    self.y_fluid[r0:r1],
                    [("pressure", pres, 1)],
                    compression_level=self.compression_level,
                )
                self._fluid_entries.append(
                    (float(time_val), slab.slab_id, f"vtk_snapshots/{fname}")
                )

        self.flush_pvd()

    def flush_pvd(self) -> None:
        """Update master ``.pvd`` collection files on disk."""
        if self._solid_entries:
            _write_pvd_file(self.output_dir / "solid_wavefield.pvd", self._solid_entries)
        if self._fluid_entries:
            _write_pvd_file(self.output_dir / "fluid_pressure.pvd", self._fluid_entries)

    def close(self) -> None:
        self.flush_pvd()

    def __enter__(self) -> StructuredVTKWriter:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# UnstructuredGrid (.vtu / .pvd) Exporter for Irregular 2D Meshes
# ---------------------------------------------------------------------------
def _write_vtu_file(
    path: Path,
    points_3d: np.ndarray,  # (N_pts, 3) float64
    connectivity: np.ndarray,  # (N_cells, n_loc) int64
    vtk_cell_code: int,
    point_arrays: list[tuple[str, np.ndarray, int]],
    cell_arrays: list[tuple[str, np.ndarray, int]] = (),
    *,
    compression_level: int = 1,
) -> None:
    """Write a single VTK XML UnstructuredGrid ``.vtu`` file with zlib compression."""
    n_pts = int(points_3d.shape[0])
    n_cells, n_loc = connectivity.shape
    conn_flat = np.ascontiguousarray(connectivity.ravel(), dtype="<i8")
    offsets = np.arange(n_loc, (n_cells + 1) * n_loc, n_loc, dtype="<i8")
    types = np.full(n_cells, int(vtk_cell_code), dtype="|u1")

    blobs: list[str] = []
    offset = 0

    def _add_array(arr: np.ndarray) -> tuple[str, int]:
        nonlocal offset
        le_arr = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<"))
        vtk_type = _VTK_TYPE_MAP[le_arr.dtype]
        blob = _encode_zlib_base64(le_arr, level=compression_level)
        this_off = offset
        blobs.append(blob)
        offset += len(blob)
        return vtk_type, this_off

    pts_type, pts_off = _add_array(points_3d.astype("<f8"))
    conn_type, conn_off = _add_array(conn_flat)
    off_type, off_off = _add_array(offsets)
    typ_type, typ_off = _add_array(types)

    pdata_specs = []
    for name, arr, ncomp in point_arrays:
        vtype, off = _add_array(arr)
        pdata_specs.append((name, vtype, ncomp, off))

    cdata_specs = []
    for name, arr, ncomp in cell_arrays:
        vtype, off = _add_array(arr)
        cdata_specs.append((name, vtype, ncomp, off))

    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" '
        'header_type="UInt32" compressor="vtkZLibDataCompressor">',
        "  <UnstructuredGrid>",
        f'    <Piece NumberOfPoints="{n_pts}" NumberOfCells="{n_cells}">',
        "      <Points>",
        f'        <DataArray type="{pts_type}" NumberOfComponents="3" format="appended" offset="{pts_off}"/>',
        "      </Points>",
        "      <Cells>",
        f'        <DataArray type="{conn_type}" Name="connectivity" format="appended" offset="{conn_off}"/>',
        f'        <DataArray type="{off_type}" Name="offsets" format="appended" offset="{off_off}"/>',
        f'        <DataArray type="{typ_type}" Name="types" format="appended" offset="{typ_off}"/>',
        "      </Cells>",
        "      <PointData>",
    ]
    for name, vtype, ncomp, off in pdata_specs:
        lines.append(
            f'        <DataArray type="{vtype}" Name="{name}" NumberOfComponents="{ncomp}" '
            f'format="appended" offset="{off}"/>'
        )
    lines.append("      </PointData>")
    lines.append("      <CellData>")
    for name, vtype, ncomp, off in cdata_specs:
        lines.append(
            f'        <DataArray type="{vtype}" Name="{name}" NumberOfComponents="{ncomp}" '
            f'format="appended" offset="{off}"/>'
        )
    lines.extend(
        [
            "      </CellData>",
            "    </Piece>",
            "  </UnstructuredGrid>",
            '  <AppendedData encoding="base64">',
            "_" + "".join(blobs),
            "  </AppendedData>",
            "</VTKFile>",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def read_vtu_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse and decompress a WaveSimFEM ``.vtu`` UnstructuredGrid file."""
    tree = ET.parse(path)
    root = tree.getroot()
    if root.tag != "VTKFile" or root.attrib.get("type") != "UnstructuredGrid":
        raise ValueError(f"Not a VTK UnstructuredGrid XML file: {path}")
    appended = root.find("AppendedData")
    if appended is None or appended.text is None:
        raise ValueError("Missing AppendedData block in .vtu file")
    text = appended.text.strip()
    if not text.startswith("_"):
        raise ValueError("AppendedData block must begin with '_'")
    stream = text[1:]

    piece = root.find("./UnstructuredGrid/Piece")
    if piece is None:
        raise ValueError("Missing UnstructuredGrid/Piece element")
    n_pts = int(piece.attrib["NumberOfPoints"])
    n_cells = int(piece.attrib["NumberOfCells"])

    pts_da = piece.find("./Points/DataArray")
    assert pts_da is not None
    points = _decode_zlib_base64(
        stream, int(pts_da.attrib["offset"]), _VTK_TO_NUMPY[pts_da.attrib["type"]]
    ).reshape(n_pts, 3)

    cells: dict[str, np.ndarray] = {}
    for da in piece.findall("./Cells/DataArray"):
        cells[da.attrib["Name"]] = _decode_zlib_base64(
            stream, int(da.attrib["offset"]), _VTK_TO_NUMPY[da.attrib["type"]]
        )

    point_data: dict[str, np.ndarray] = {}
    for da in piece.findall("./PointData/DataArray"):
        dt = _VTK_TO_NUMPY[da.attrib["type"]]
        ncomp = int(da.attrib.get("NumberOfComponents", "1"))
        arr = _decode_zlib_base64(stream, int(da.attrib["offset"]), dt)
        if ncomp > 1:
            arr = arr.reshape(-1, ncomp)
        point_data[da.attrib["Name"]] = arr

    cell_data: dict[str, np.ndarray] = {}
    for da in piece.findall("./CellData/DataArray"):
        dt = _VTK_TO_NUMPY[da.attrib["type"]]
        ncomp = int(da.attrib.get("NumberOfComponents", "1"))
        arr = _decode_zlib_base64(stream, int(da.attrib["offset"]), dt)
        if ncomp > 1:
            arr = arr.reshape(-1, ncomp)
        cell_data[da.attrib["Name"]] = arr

    return {
        "n_points": n_pts,
        "n_cells": n_cells,
        "points": points,
        "connectivity": cells["connectivity"],
        "offsets": cells["offsets"],
        "types": cells["types"],
        "point_data": point_data,
        "cell_data": cell_data,
    }


class UnstructuredVTKWriter:
    """ParaView UnstructuredGrid (``.vtu``) + collection (``.pvd``) writer for irregular 2D meshes."""

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        model: Any,
        *,
        dtype: str | np.dtype[Any] | type[np.floating[Any]] = "float32",
        compression_level: int = 1,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.snap_dir = self.output_dir / "vtk_snapshots"
        self.model = model
        dt_norm = dtype.lower().strip() if isinstance(dtype, str) else np.dtype(dtype).name.lower()
        if dt_norm in ("float32", "single", "f4"):
            self.field_dtype = np.dtype("<f4")
        elif dt_norm in ("float64", "double", "f8"):
            self.field_dtype = np.dtype("<f8")
        else:
            raise ValueError(f"VTK field dtype must be 'float32' or 'float64', got {dtype!r}")
        self.compression_level = int(compression_level)
        mesh = model.mesh
        self.vtk_cell_code = _CELL_TYPE_TO_VTK[mesh.cell_type]

        # Precompute compact solid & fluid sub-meshes (points_3d, local connectivity, cell tags)
        if len(model.solid_cells) > 0:
            s_xy = mesh.nodes[model.solid_node_ids]
            self._s_pts = np.column_stack([s_xy, np.zeros(len(s_xy), dtype=np.float64)])
            self._s_conn = model.global_to_solid[mesh.cells[model.solid_cells]]
            self._s_tags = mesh.cell_tags[model.solid_cells].astype("<i4")
        else:
            self._s_pts = self._s_conn = self._s_tags = None

        if len(model.fluid_cells) > 0:
            f_xy = mesh.nodes[model.fluid_node_ids]
            self._f_pts = np.column_stack([f_xy, np.zeros(len(f_xy), dtype=np.float64)])
            self._f_conn = model.global_to_fluid[mesh.cells[model.fluid_cells]]
            self._f_tags = mesh.cell_tags[model.fluid_cells].astype("<i4")
        else:
            self._f_pts = self._f_conn = self._f_tags = None

        self._solid_entries: list[tuple[float, int, str]] = []
        self._fluid_entries: list[tuple[float, int, str]] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.snap_dir.mkdir(parents=True, exist_ok=True)

    def write_step(
        self,
        step: int,
        time_val: float,
        *,
        u1: np.ndarray | None = None,
        u2: np.ndarray | None = None,
        v1: np.ndarray | None = None,
        v2: np.ndarray | None = None,
        p: np.ndarray | None = None,
    ) -> None:
        """Write one unstructured ``.vtu`` snapshot for active solid and/or fluid domains."""
        dt = self.field_dtype
        if self._s_pts is not None and u1 is not None and u2 is not None:
            assert self._s_conn is not None and self._s_tags is not None
            n_s = len(self._s_pts)
            disp = np.zeros((n_s, 3), dtype=dt)
            disp[:, 0] = np.asarray(u1, dtype=dt).ravel()
            disp[:, 1] = np.asarray(u2, dtype=dt).ravel()
            arrays: list[tuple[str, np.ndarray, int]] = [("displacement", disp, 3)]
            if v1 is not None and v2 is not None:
                vel = np.zeros((n_s, 3), dtype=dt)
                vel[:, 0] = np.asarray(v1, dtype=dt).ravel()
                vel[:, 1] = np.asarray(v2, dtype=dt).ravel()
                arrays.append(("velocity", vel, 3))
            fname = f"solid_step{step:07d}.vtu"
            _write_vtu_file(
                self.snap_dir / fname,
                self._s_pts,
                self._s_conn,
                self.vtk_cell_code,
                arrays,
                [("region_tag", self._s_tags, 1)],
                compression_level=self.compression_level,
            )
            self._solid_entries.append((float(time_val), 0, f"vtk_snapshots/{fname}"))

        if self._f_pts is not None and p is not None:
            assert self._f_conn is not None and self._f_tags is not None
            pres = np.asarray(p, dtype=dt).ravel()
            fname = f"fluid_step{step:07d}.vtu"
            _write_vtu_file(
                self.snap_dir / fname,
                self._f_pts,
                self._f_conn,
                self.vtk_cell_code,
                [("pressure", pres, 1)],
                [("region_tag", self._f_tags, 1)],
                compression_level=self.compression_level,
            )
            self._fluid_entries.append((float(time_val), 0, f"vtk_snapshots/{fname}"))

        self.flush_pvd()

    def flush_pvd(self) -> None:
        if self._solid_entries:
            _write_pvd_file(self.output_dir / "solid_wavefield.pvd", self._solid_entries)
        if self._fluid_entries:
            _write_pvd_file(self.output_dir / "fluid_pressure.pvd", self._fluid_entries)

    def close(self) -> None:
        self.flush_pvd()

    def __enter__(self) -> UnstructuredVTKWriter:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()
