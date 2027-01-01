"""Pure-NumPy binary zlib-compressed ParaView VTK (``.vtr`` / ``.vtu`` / ``.pvd``) exporter.

Writes strictly valid VTK XML RectilinearGrid (``.vtr``) and UnstructuredGrid
(``.vtu``, 2D/3D linear, quadratic, and curved high-order Lagrange cells) files
using standard ``vtkZLibDataCompressor`` + ``AppendedData encoding="base64"``
framing and master ParaView collection (``.pvd``) indexes with zero external I/O
or VTK library dependencies.

Multi-slab layered stacks (e.g. a solid plate immersed between disjoint bottom
and top acoustic fluid half-spaces) write one ``.vtr`` piece per contiguous
slab per snapshot, referenced with ``part="k"`` in ``solid_wavefield.pvd`` and
``fluid_pressure.pvd`` so ParaView loads the entire layered domain seamlessly.
"""

from __future__ import annotations

import base64
import contextlib
import math
import os
import struct
import xml.etree.ElementTree as ET
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from wavesimfem.errors import NonFiniteStateError
from wavesimfem.storage import atomic_output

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
_VTK_TO_NUMPY: dict[str, np.dtype[Any]] = {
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
    "tri7": 34,  # VTK_BIQUADRATIC_TRIANGLE
    # 3D cell types (v1.5.0)
    "tet4": 10,  # VTK_TETRA
    "tet10": 24,  # VTK_QUADRATIC_TETRA
    "tet15": 24,  # VTK_QUADRATIC_TETRA (primary curved 10-node trace)
    "hex8": 12,  # VTK_HEXAHEDRON
    "hex27": 29,  # VTK_TRIQUADRATIC_HEXAHEDRON
    "hex64": 72,  # VTK_LAGRANGE_HEXAHEDRON (cubic)
    "hex125": 72,  # VTK_LAGRANGE_HEXAHEDRON (quartic)
}

# Machine-verified Gmsh 4.15.2 -> VTK 9 local node permutations
_GMSH_TO_VTK_PERM: dict[str, tuple[int, ...]] = {
    "tet10": (0, 1, 2, 3, 4, 5, 6, 7, 9, 8),
    "tet15": (0, 1, 2, 3, 4, 5, 6, 7, 9, 8),
    "hex27": (
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        11,
        13,
        9,
        16,
        18,
        19,
        17,
        10,
        12,
        14,
        15,
        22,
        23,
        21,
        24,
        20,
        25,
        26,
    ),
}


def _encode_zlib_base64(array: np.ndarray, *, level: int = 1) -> str:
    """Encode a little-endian numeric array in VTK ``vtkZLibDataCompressor`` base64 framing."""
    arr = np.ascontiguousarray(array)
    if arr.size == 0:
        header = struct.pack("<3I", 0, 0, 0)
        return base64.b64encode(header).decode("ascii")
    raw = arr.ravel().view(np.uint8).data
    total = len(raw)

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


class _AppendedBuffer:
    """Accumulates zlib+base64 VTK AppendedData blobs and tracks byte offsets."""

    def __init__(self, compression_level: int = 1) -> None:
        self.compression_level = compression_level
        self.blobs: list[str] = []
        self.offset = 0

    def add(self, arr: np.ndarray) -> tuple[str, int]:
        le_arr = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<"))
        vtk_type = _VTK_TYPE_MAP[le_arr.dtype]
        blob = _encode_zlib_base64(le_arr, level=self.compression_level)
        this_off = self.offset
        self.blobs.append(blob)
        self.offset += len(blob)
        return vtk_type, this_off

    def joined(self) -> str:
        return "_" + "".join(self.blobs)


def _open_vtk_appended(path: str | os.PathLike[str], expected_type: str) -> tuple[ET.Element, str]:
    """Parse a VTK XML file, validate its grid type, and return ``(piece, base64_stream)``."""
    root = ET.parse(path).getroot()
    if root.tag != "VTKFile" or root.attrib.get("type") != expected_type:
        raise ValueError(f"Not a VTK {expected_type} XML file: {path}")
    appended = root.find("AppendedData")
    if appended is None or appended.text is None:
        raise ValueError(f"Missing AppendedData block in {expected_type} file")
    text = appended.text.strip()
    if not text.startswith("_"):
        raise ValueError("AppendedData block must begin with '_'")
    piece = root.find(f"./{expected_type}/Piece")
    if piece is None:
        raise ValueError(f"Missing {expected_type}/Piece element")
    return piece, text[1:]


def _decode_data_arrays(piece: ET.Element, xpath: str, stream: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for da in piece.findall(xpath):
        dt = _VTK_TO_NUMPY[da.attrib["type"]]
        ncomp = int(da.attrib.get("NumberOfComponents", "1"))
        arr = _decode_zlib_base64(stream, int(da.attrib["offset"]), dt)
        if ncomp > 1:
            arr = arr.reshape(-1, ncomp)
        out[da.attrib["Name"]] = arr
    return out


def _resolve_vtk_dtype(dtype: str | np.dtype[Any] | type[np.floating[Any]]) -> np.dtype[Any]:
    dt_norm = dtype.lower().strip() if isinstance(dtype, str) else np.dtype(dtype).name.lower()
    if dt_norm in ("float32", "single", "f4"):
        return np.dtype("<f4")
    if dt_norm in ("float64", "double", "f8"):
        return np.dtype("<f8")
    raise ValueError(f"VTK field dtype must be 'float32' or 'float64', got {dtype!r}")


def _write_vtr_file(
    path: Path,
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    point_arrays: list[tuple[str, np.ndarray, int]],
    *,
    z_coords: np.ndarray | None = None,
    compression_level: int = 1,
    extent: tuple[int, int, int, int, int, int] | None = None,
) -> None:
    """Write a 2D or 3D VTK XML RectilinearGrid ``.vtr`` file.

    VTK XML RectilinearGrid expects point arrays in C-order ``(Nz, Ny, Nx[, ncomp])``
    so ``x`` varies fastest, then ``y``, then ``z``.
    """
    nx_pts = len(x_coords)
    ny_pts = len(y_coords)
    z_arr = np.array([0.0], dtype="<f8") if z_coords is None else np.asarray(z_coords, dtype="<f8")
    nz_pts = len(z_arr)
    if extent is None:
        ext_str = f"0 {nx_pts - 1} 0 {ny_pts - 1} 0 {nz_pts - 1}"
    else:
        ix0, ix1, iy0, iy1, iz0, iz1 = (int(v) for v in extent)
        if (ix1 - ix0 + 1, iy1 - iy0 + 1, iz1 - iz0 + 1) != (nx_pts, ny_pts, nz_pts):
            raise ValueError(
                f"VTK piece extent {extent} does not match coordinate lengths "
                f"({nx_pts}, {ny_pts}, {nz_pts})"
            )
        ext_str = f"{ix0} {ix1} {iy0} {iy1} {iz0} {iz1}"
    buf = _AppendedBuffer(compression_level)

    coord_specs = [
        (cname, *buf.add(carr))
        for cname, carr in (
            ("x", np.asarray(x_coords, dtype="<f8")),
            ("y", np.asarray(y_coords, dtype="<f8")),
            ("z", z_arr),
        )
    ]
    data_specs = [(name, *buf.add(arr), ncomp) for name, arr, ncomp in point_arrays]

    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<VTKFile type="RectilinearGrid" version="1.0" byte_order="LittleEndian" '
        'header_type="UInt32" compressor="vtkZLibDataCompressor">',
        f'  <RectilinearGrid WholeExtent="{ext_str}">',
        f'    <Piece Extent="{ext_str}">',
        "      <Coordinates>",
        *(
            f'        <DataArray type="{vtype}" Name="{cname}" format="appended" offset="{off}"/>'
            for cname, vtype, off in coord_specs
        ),
        "      </Coordinates>",
        "      <PointData>",
        *(
            f'        <DataArray type="{vtype}" Name="{name}" NumberOfComponents="{ncomp}" '
            f'format="appended" offset="{off}"/>'
            for name, vtype, off, ncomp in data_specs
        ),
        "      </PointData>",
        "      <CellData/>",
        "    </Piece>",
        "  </RectilinearGrid>",
        '  <AppendedData encoding="base64">',
        buf.joined(),
        "  </AppendedData>",
        "</VTKFile>",
        "",
    ]
    with atomic_output(path) as stream:
        stream.write("\n".join(lines))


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
    piece, stream = _open_vtk_appended(path, "RectilinearGrid")
    extent = [int(v) for v in piece.attrib["Extent"].split()]
    coords = _decode_data_arrays(piece, "./Coordinates/DataArray", stream)
    point_data = _decode_data_arrays(piece, "./PointData/DataArray", stream)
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
    with atomic_output(path) as stream:
        stream.write("\n".join(lines))


def _assert_finite_vtk_fields(
    step: int,
    *,
    field_dtype: np.dtype[Any] | None = None,
    **fields: np.ndarray | None,
) -> None:
    """Validate finiteness and target-dtype range in O(1) extra memory before writing VTK."""
    limit = float(np.finfo(field_dtype).max) if field_dtype is not None else math.inf
    for name, arr in fields.items():
        if arr is None:
            continue
        np_arr = np.asarray(arr)
        if np_arr.size == 0:
            continue
        lo = float(np_arr.min())
        hi = float(np_arr.max())
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise NonFiniteStateError(
                f"Non-finite VTK field '{name}' at step {step}; aborting snapshot write"
            )
        if abs(lo) > limit or abs(hi) > limit:
            raise NonFiniteStateError(
                f"VTK field '{name}' at step {step} overflows target dtype "
                f"{field_dtype}; aborting snapshot write"
            )


class _VTKCollectionWriter:
    """Shared directory, dtype, and PVD lifecycle logic for VTK snapshot writers."""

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
        self._solid_entries: list[tuple[float, int, str]] = []
        self._fluid_entries: list[tuple[float, int, str]] = []
        self._created_files: list[Path] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.snap_dir.mkdir(parents=True, exist_ok=True)

    def _track_snapshot_target(self, target: Path) -> Path:
        created = getattr(self, "_created_files", None)
        if created is None:
            created = []
            self._created_files = created
        if not target.exists():
            created.append(target)
        return target

    def flush_pvd(self) -> None:
        """Update master ``.pvd`` collection files on disk."""
        if self._solid_entries:
            _write_pvd_file(self.output_dir / "solid_wavefield.pvd", self._solid_entries)
        if self._fluid_entries:
            _write_pvd_file(self.output_dir / "fluid_pressure.pvd", self._fluid_entries)

    def close(self) -> None:
        self.flush_pvd()

    def __enter__(self) -> Any:
        return self

    def __exit__(self, exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        if exc_type is None:
            self.close()
        else:
            created = getattr(self, "_created_files", None)
            if created:
                for path in created:
                    with contextlib.suppress(OSError):
                        path.unlink()
                created.clear()


class StructuredVTKWriter(_VTKCollectionWriter):
    """ParaView RectilinearGrid (``.vtr``) + collection (``.pvd``) writer for 2D/3D layered wavefields."""

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        model: Any,
        *,
        dtype: str | np.dtype[Any] | type[np.floating[Any]] = "float32",
        compression_level: int = 1,
        vtk_mode: str | None = None,
        vtk_slices: dict[str, list[float]] | None = None,
    ) -> None:
        super().__init__(output_dir, model, dtype=dtype, compression_level=compression_level)
        self.dim = int(getattr(model, "dim", 2))
        self.z_coords: np.ndarray | None
        if self.dim == 3:
            if getattr(model, "is_poroelastic", False):
                x_c = model.x_coords
                self.y_solid = model.y_solid
                self.y_fluid = model.y_fluid
                z_c = model.z_coords
            else:
                from wavesimfem.matrix_free.model_3d import node_coordinates_3d

                x_c, self.y_solid, self.y_fluid, z_c = node_coordinates_3d(model)
            self._periodic_x = bool(getattr(model, "periodic_x", False))
            self._periodic_z = bool(getattr(model, "periodic_z", False))
            # Append closing plane coordinate for periodic axes so ParaView renders a closed box
            self.x_coords = (
                np.append(x_c, float(model.layout.plate_length)) if self._periodic_x else x_c
            )
            self.z_coords = (
                np.append(z_c, float(model.layout.plate_width)) if self._periodic_z else z_c
            )
            raw_mode = (
                (vtk_mode if vtk_mode is not None else str(model.cfg.get("vtk_mode", "auto")))
                .strip()
                .lower()
            )
            self.vtk_mode = "slices" if raw_mode == "auto" else raw_mode
            if self.vtk_mode not in ("volume", "surface", "slices"):
                raise ValueError(
                    f"vtk_mode must be one of ('auto', 'volume', 'surface', 'slices'), "
                    f"got {raw_mode!r}"
                )
            self.vtk_slices = vtk_slices if vtk_slices is not None else model.cfg.get("vtk_slices")
            if self.vtk_slices is not None and (
                not isinstance(self.vtk_slices, Mapping)
                or not (set(self.vtk_slices) <= {"x", "y", "z"})
            ):
                raise ValueError(
                    f"vtk_slices must map a subset of {{'x', 'y', 'z'}} to coordinate lists, "
                    f"got {self.vtk_slices!r}"
                )
        else:
            if getattr(model, "is_poroelastic", False):
                self.x_coords = model.x_coords
                self.y_solid = model.y_solid
                self.y_fluid = model.y_fluid
            else:
                from wavesimfem.sparse_ops import node_coordinates

                self.x_coords, self.y_solid, self.y_fluid = node_coordinates(model)
            self.z_coords = None
            self._periodic_x = False
            self._periodic_z = False
            self.vtk_mode = "volume"
            self.vtk_slices = None

    def _slice_to_vtr(
        self,
        raw_fields: list[tuple[str, tuple[np.ndarray, ...]]],
        r0: int,
        r1: int,
        sz: slice,
        sy: slice,
        sx: slice,
    ) -> list[tuple[str, np.ndarray, int]]:
        """Extract one 3D sub-box/plane directly from ``(Ny, Nz, Nx)`` fields into VTR order."""
        assert self.z_coords is not None
        dt = self.field_dtype
        if sz.start is not None:
            iz_src = 0 if (self._periodic_z and sz.start == len(self.z_coords) - 1) else sz.start
            sz_in = slice(iz_src, iz_src + 1)
            close_z = False
        else:
            sz_in = slice(None)
            close_z = self._periodic_z
        if sx.start is not None:
            ix_src = 0 if (self._periodic_x and sx.start == len(self.x_coords) - 1) else sx.start
            sx_in = slice(ix_src, ix_src + 1)
            close_x = False
        else:
            sx_in = slice(None)
            close_x = self._periodic_x

        out: list[tuple[str, np.ndarray, int]] = []
        for name, comps in raw_fields:
            ncomp = len(comps)
            c0 = comps[0][r0:r1][sy, sz_in, sx_in]
            if ncomp == 1:
                arr = np.asarray(c0, dtype=dt)
            else:
                arr = np.empty((*c0.shape, ncomp), dtype=dt)
                arr[..., 0] = c0
                for k in range(1, ncomp):
                    arr[..., k] = comps[k][r0:r1][sy, sz_in, sx_in]
            if close_z:
                arr = np.concatenate([arr, arr[:, :1, ...]], axis=1)
            if close_x:
                arr = np.concatenate([arr, arr[:, :, :1, ...]], axis=2)
            perm = (1, 0, 2, 3) if ncomp > 1 else (1, 0, 2)
            out.append((name, np.ascontiguousarray(arr.transpose(perm)), ncomp))
        return out

    def _write_3d_slab_mode(
        self,
        *,
        prefix: str,
        step: int,
        time_val: float,
        slab_id: int,
        r0: int,
        r1: int,
        y_slab: np.ndarray,
        raw_fields: list[tuple[str, tuple[np.ndarray, ...]]],
        entries: list[tuple[float, int, str]],
        part_start: int,
    ) -> int:
        assert self.z_coords is not None
        xc, yc, zc = self.x_coords, y_slab, self.z_coords
        part = part_start

        if self.vtk_mode == "volume":
            full = slice(None)
            vtr_arrays = self._slice_to_vtr(raw_fields, r0, r1, full, full, full)
            fname = f"{prefix}_step{step:07d}_slab{slab_id}.vtr"
            _write_vtr_file(
                self._track_snapshot_target(self.snap_dir / fname),
                xc,
                yc,
                vtr_arrays,
                z_coords=zc,
                compression_level=self.compression_level,
            )
            entries.append((float(time_val), part, f"vtk_snapshots/{fname}"))
            return part + 1

        if self.vtk_mode == "surface":
            # Six exterior faces of the slab volume
            faces = [
                ("bot", slice(None), slice(0, 1), slice(None)),
                ("top", slice(None), slice(len(yc) - 1, len(yc)), slice(None)),
                ("left", slice(None), slice(None), slice(0, 1)),
                ("right", slice(None), slice(None), slice(len(xc) - 1, len(xc))),
                ("back", slice(0, 1), slice(None), slice(None)),
                ("front", slice(len(zc) - 1, len(zc)), slice(None), slice(None)),
            ]
            for flabel, sz, sy, sx in faces:
                sub_arrs = self._slice_to_vtr(raw_fields, r0, r1, sz, sy, sx)
                fname = f"{prefix}_step{step:07d}_slab{slab_id}_{flabel}.vtr"
                _write_vtr_file(
                    self._track_snapshot_target(self.snap_dir / fname),
                    xc[sx],
                    yc[sy],
                    sub_arrs,
                    z_coords=zc[sz],
                    compression_level=self.compression_level,
                )
                entries.append((float(time_val), part, f"vtk_snapshots/{fname}"))
                part += 1
            return part

        # vtk_mode == "slices": orthogonal planes (user vtk_slices or automatic mid-planes)
        slices_cfg = self.vtk_slices or {
            "x": [0.5 * float(xc[0] + xc[-1])],
            "y": [0.5 * float(yc[0] + yc[-1])],
            "z": [0.5 * float(zc[0] + zc[-1])],
        }
        p_off = 0
        for axis, positions in slices_cfg.items():
            for pos in positions:
                if axis == "x":
                    ix = int(np.argmin(np.abs(xc - float(pos))))
                    sx, sy, sz = slice(ix, ix + 1), slice(None), slice(None)
                elif axis == "y":
                    if not (float(yc[0]) - 1e-12 <= float(pos) <= float(yc[-1]) + 1e-12):
                        continue
                    iy = int(np.argmin(np.abs(yc - float(pos))))
                    sx, sy, sz = slice(None), slice(iy, iy + 1), slice(None)
                elif axis == "z":
                    iz = int(np.argmin(np.abs(zc - float(pos))))
                    sx, sy, sz = slice(None), slice(None), slice(iz, iz + 1)
                else:
                    raise ValueError(f"Unknown vtk_slices axis {axis!r}; expected 'x', 'y', or 'z'")
                sub_arrs = self._slice_to_vtr(raw_fields, r0, r1, sz, sy, sx)
                fname = f"{prefix}_step{step:07d}_slab{slab_id}_slice_{axis}{p_off}.vtr"
                _write_vtr_file(
                    self._track_snapshot_target(self.snap_dir / fname),
                    xc[sx],
                    yc[sy],
                    sub_arrs,
                    z_coords=zc[sz],
                    compression_level=self.compression_level,
                )
                entries.append((float(time_val), part, f"vtk_snapshots/{fname}"))
                part += 1
                p_off += 1
        return part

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
        """Write one time snapshot for every active solid and fluid slab."""
        _assert_finite_vtk_fields(
            step, field_dtype=self.field_dtype, u1=u1, u2=u2, u3=u3, v1=v1, v2=v2, v3=v3, p=p
        )
        m = self.model
        dt = self.field_dtype
        if self.dim == 3:
            if m.Ny_s > 0 and u1 is not None and u2 is not None and u3 is not None:
                raw_s: list[tuple[str, tuple[np.ndarray, ...]]] = [("displacement", (u1, u2, u3))]
                if v1 is not None and v2 is not None and v3 is not None:
                    raw_s.append(("velocity", (v1, v2, v3)))
                s_part = 0
                for slab in m.solid_slabs:
                    r0, r1 = slab.node_row_start, slab.node_row_end + 1
                    s_part = self._write_3d_slab_mode(
                        prefix="solid",
                        step=step,
                        time_val=time_val,
                        slab_id=slab.slab_id,
                        r0=r0,
                        r1=r1,
                        y_slab=self.y_solid[r0:r1],
                        raw_fields=raw_s,
                        entries=self._solid_entries,
                        part_start=s_part,
                    )
            if m.Ny_f > 0 and p is not None:
                f_part = 0
                for slab in m.fluid_slabs:
                    r0, r1 = slab.node_row_start, slab.node_row_end + 1
                    f_part = self._write_3d_slab_mode(
                        prefix="fluid",
                        step=step,
                        time_val=time_val,
                        slab_id=slab.slab_id,
                        r0=r0,
                        r1=r1,
                        y_slab=self.y_fluid[r0:r1],
                        raw_fields=[("pressure", (p,))],
                        entries=self._fluid_entries,
                        part_start=f_part,
                    )
            return

        if m.Ny_s > 0 and u1 is not None and u2 is not None:
            for slab in m.solid_slabs:
                r0, r1 = slab.node_row_start, slab.node_row_end + 1
                ny_slab = r1 - r0
                disp = np.zeros((ny_slab, m.Nx, 3), dtype=dt)
                disp[:, :, 0] = u1[r0:r1]
                disp[:, :, 1] = u2[r0:r1]
                arrays = [("displacement", disp, 3)]
                if v1 is not None and v2 is not None:
                    vel = np.zeros((ny_slab, m.Nx, 3), dtype=dt)
                    vel[:, :, 0] = v1[r0:r1]
                    vel[:, :, 1] = v2[r0:r1]
                    arrays.append(("velocity", vel, 3))
                fname = f"solid_step{step:07d}_slab{slab.slab_id}.vtr"
                _write_vtr_file(
                    self._track_snapshot_target(self.snap_dir / fname),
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
                    self._track_snapshot_target(self.snap_dir / fname),
                    self.x_coords,
                    self.y_fluid[r0:r1],
                    [("pressure", pres, 1)],
                    compression_level=self.compression_level,
                )
                self._fluid_entries.append(
                    (float(time_val), slab.slab_id, f"vtk_snapshots/{fname}")
                )


# ---------------------------------------------------------------------------
# UnstructuredGrid (.vtu / .pvd) Exporter for Irregular 2D & 3D Meshes
# ---------------------------------------------------------------------------
def _write_vtu_file(
    path: Path,
    points_3d: np.ndarray,  # (N_pts, 3) float64
    connectivity: np.ndarray,  # (N_cells, n_loc) int64
    vtk_cell_code: int,
    point_arrays: list[tuple[str, np.ndarray, int]],
    cell_arrays: Sequence[tuple[str, np.ndarray, int]] = (),
    *,
    compression_level: int = 1,
) -> None:
    """Write a single VTK XML UnstructuredGrid ``.vtu`` file with zlib compression."""
    n_pts = int(points_3d.shape[0])
    n_cells, n_loc = connectivity.shape
    conn_flat = np.ascontiguousarray(connectivity.ravel(), dtype="<i8")
    offsets = np.arange(n_loc, (n_cells + 1) * n_loc, n_loc, dtype="<i8")
    types = np.full(n_cells, int(vtk_cell_code), dtype="|u1")
    buf = _AppendedBuffer(compression_level)

    pts_type, pts_off = buf.add(points_3d.astype("<f8"))
    conn_type, conn_off = buf.add(conn_flat)
    off_type, off_off = buf.add(offsets)
    typ_type, typ_off = buf.add(types)
    pdata_specs = [(name, *buf.add(arr), ncomp) for name, arr, ncomp in point_arrays]
    cdata_specs = [(name, *buf.add(arr), ncomp) for name, arr, ncomp in cell_arrays]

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
        *(
            f'        <DataArray type="{vtype}" Name="{name}" NumberOfComponents="{ncomp}" '
            f'format="appended" offset="{off}"/>'
            for name, vtype, off, ncomp in pdata_specs
        ),
        "      </PointData>",
        "      <CellData>",
        *(
            f'        <DataArray type="{vtype}" Name="{name}" NumberOfComponents="{ncomp}" '
            f'format="appended" offset="{off}"/>'
            for name, vtype, off, ncomp in cdata_specs
        ),
        "      </CellData>",
        "    </Piece>",
        "  </UnstructuredGrid>",
        '  <AppendedData encoding="base64">',
        buf.joined(),
        "  </AppendedData>",
        "</VTKFile>",
        "",
    ]
    with atomic_output(path) as stream:
        stream.write("\n".join(lines))


def read_vtu_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Parse and decompress a WaveSimFEM ``.vtu`` UnstructuredGrid file."""
    piece, stream = _open_vtk_appended(path, "UnstructuredGrid")
    n_pts = int(piece.attrib["NumberOfPoints"])
    n_cells = int(piece.attrib["NumberOfCells"])

    pts_da = piece.find("./Points/DataArray")
    assert pts_da is not None
    points = _decode_zlib_base64(
        stream, int(pts_da.attrib["offset"]), _VTK_TO_NUMPY[pts_da.attrib["type"]]
    ).reshape(n_pts, 3)

    cells = _decode_data_arrays(piece, "./Cells/DataArray", stream)
    point_data = _decode_data_arrays(piece, "./PointData/DataArray", stream)
    cell_data = _decode_data_arrays(piece, "./CellData/DataArray", stream)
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


class UnstructuredVTKWriter(_VTKCollectionWriter):
    """ParaView UnstructuredGrid (``.vtu``) + collection (``.pvd``) writer for irregular 2D/3D meshes."""

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        model: Any,
        *,
        dtype: str | np.dtype[Any] | type[np.floating[Any]] = "float32",
        compression_level: int = 1,
    ) -> None:
        super().__init__(output_dir, model, dtype=dtype, compression_level=compression_level)
        mesh = model.mesh
        self.dim = int(getattr(mesh, "dim", 2))
        self.vtk_cell_code = _CELL_TYPE_TO_VTK[mesh.cell_type]
        perm: tuple[int, ...] | None = _GMSH_TO_VTK_PERM.get(mesh.cell_type)
        if perm is None and mesh.cell_type in ("hex64", "hex125"):
            from wavesimfem.matrix_free.unstructured_hex3d import hex_gmsh_to_vtk72_perm

            perm = hex_gmsh_to_vtk72_perm(3 if mesh.cell_type == "hex64" else 4)

        compact_points = perm is not None and len(perm) < mesh.cells.shape[1]

        def _prepare_phase(
            coords: np.ndarray, conn_raw: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
            pts = (
                np.ascontiguousarray(coords, dtype=np.float64)
                if self.dim == 3
                else np.column_stack([coords, np.zeros(len(coords), dtype=np.float64)])
            )
            conn = np.ascontiguousarray(conn_raw[:, list(perm)] if perm is not None else conn_raw)
            if not compact_points:
                return pts, conn, None
            # Compact away dropped interior/face nodes (e.g. tet15 -> 10-node VTK trace).
            used = np.unique(conn)
            remap = np.empty(len(pts), dtype=np.int64)
            remap[used] = np.arange(len(used), dtype=np.int64)
            return np.ascontiguousarray(pts[used]), np.ascontiguousarray(remap[conn]), used

        # Precompute compact solid & fluid sub-meshes (points_3d, local connectivity, cell tags)
        self._s_pts: np.ndarray | None
        self._s_conn: np.ndarray | None
        self._s_tags: np.ndarray | None
        self._s_keep: np.ndarray | None
        if len(model.solid_cells) > 0:
            self._s_pts, self._s_conn, self._s_keep = _prepare_phase(
                mesh.nodes[model.solid_node_ids],
                model.global_to_solid[mesh.cells[model.solid_cells]],
            )
            self._s_tags = mesh.cell_tags[model.solid_cells].astype("<i4")
        else:
            self._s_pts = self._s_conn = self._s_tags = self._s_keep = None

        self._f_pts: np.ndarray | None
        self._f_conn: np.ndarray | None
        self._f_tags: np.ndarray | None
        self._f_keep: np.ndarray | None
        if len(model.fluid_cells) > 0:
            f_conn_raw = getattr(model, "fluid_cell_conn", None)
            if f_conn_raw is None:
                f_conn_raw = model.global_to_fluid[mesh.cells[model.fluid_cells]]
            self._f_pts, self._f_conn, self._f_keep = _prepare_phase(
                mesh.nodes[model.fluid_node_ids],
                f_conn_raw,
            )
            self._f_tags = mesh.cell_tags[model.fluid_cells].astype("<i4")
        else:
            self._f_pts = self._f_conn = self._f_tags = self._f_keep = None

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
        """Write one unstructured ``.vtu`` snapshot for active solid and/or fluid domains."""
        _assert_finite_vtk_fields(
            step, field_dtype=self.field_dtype, u1=u1, u2=u2, u3=u3, v1=v1, v2=v2, v3=v3, p=p
        )
        dt = self.field_dtype

        def _take(arr: np.ndarray, keep: np.ndarray | None) -> np.ndarray:
            flat = np.asarray(arr, dtype=dt).ravel()
            return flat[keep] if keep is not None else flat

        if self._s_pts is not None and u1 is not None and u2 is not None:
            assert self._s_conn is not None and self._s_tags is not None
            n_s = len(self._s_pts)
            disp = np.zeros((n_s, 3), dtype=dt)
            disp[:, 0] = _take(u1, self._s_keep)
            disp[:, 1] = _take(u2, self._s_keep)
            if u3 is not None:
                disp[:, 2] = _take(u3, self._s_keep)
            arrays: list[tuple[str, np.ndarray, int]] = [("displacement", disp, 3)]
            if v1 is not None and v2 is not None:
                vel = np.zeros((n_s, 3), dtype=dt)
                vel[:, 0] = _take(v1, self._s_keep)
                vel[:, 1] = _take(v2, self._s_keep)
                if v3 is not None:
                    vel[:, 2] = _take(v3, self._s_keep)
                arrays.append(("velocity", vel, 3))
            fname = f"solid_step{step:07d}.vtu"
            _write_vtu_file(
                self._track_snapshot_target(self.snap_dir / fname),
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
            pres = _take(p, self._f_keep)
            fname = f"fluid_step{step:07d}.vtu"
            _write_vtu_file(
                self._track_snapshot_target(self.snap_dir / fname),
                self._f_pts,
                self._f_conn,
                self.vtk_cell_code,
                [("pressure", pres, 1)],
                [("region_tag", self._f_tags, 1)],
                compression_level=self.compression_level,
            )
            self._fluid_entries.append((float(time_val), 0, f"vtk_snapshots/{fname}"))
