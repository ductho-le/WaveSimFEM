"""Gmsh .msh loading, inspection, and 2D/3D CAD import meshing."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from wavesimfem._meshing.extract import (
    _dispatch_apply_cracks_plugin as _apply_cracks_plugin,
)
from wavesimfem._meshing.extract import (
    _dispatch_apply_cracks_plugin_3d as _apply_cracks_plugin_3d,
)
from wavesimfem._meshing.extract import (
    _extract_from_gmsh_model,
    _generate_and_optimize_3d_mesh,
    _prepare_imported_cracks,
    _prepare_imported_cracks_3d,
)
from wavesimfem._meshing.session import (
    UnstructuredMesh,
    _configure_gmsh_meshing,
    _configure_gmsh_meshing_3d,
    _generate_and_optimize_2d_mesh,
    _gmsh_session,
    _validate_mesh_parameters,
    _write_mesh,
)
from wavesimfem.errors import MeshError
from wavesimfem.geometry_spec import CrackSpec


def load_msh(
    path: str | os.PathLike[str],
    *,
    degree: int | None = None,
    unit_scale: float = 1.0,
    cracks: tuple[CrackSpec, ...] = (),
    save_msh_path: str | os.PathLike[str] | None = None,
    dim: int | None = None,
) -> UnstructuredMesh:
    """Load an existing 2D or 3D Gmsh ``.msh`` file into a standalone :class:`UnstructuredMesh`."""
    msh_path = Path(path)
    if not msh_path.is_file():
        raise FileNotFoundError(f"Gmsh mesh file not found: {msh_path}")
    if (
        isinstance(unit_scale, (bool, np.bool_))
        or not math.isfinite(unit_scale)
        or unit_scale <= 0.0
    ):
        raise MeshError("unit_scale must be finite and positive")
    if dim is not None and (
        isinstance(dim, (bool, np.bool_))
        or not isinstance(dim, (int, np.integer))
        or int(dim) not in (2, 3)
    ):
        raise MeshError(f"dim must be 2, 3, or None, got {dim!r}")
    dim_opt = int(dim) if dim is not None else None
    allowed_deg = (1, 2) if dim_opt == 2 else (1, 2, 3, 4)
    if degree is not None and (isinstance(degree, (bool, np.bool_)) or degree not in allowed_deg):
        raise MeshError(f"degree must be in {allowed_deg}")
    if save_msh_path is not None:
        target = Path(save_msh_path)
        if target.exists() and target.samefile(msh_path):
            raise MeshError(
                "Refusing to overwrite the input mesh. Choose a different output directory."
            )
    with _gmsh_session(model_name=f"msh_{msh_path.stem}") as gmsh:
        gmsh.merge(str(msh_path))
        detected_dim = dim_opt
        if detected_dim is None:
            has_3d = (
                any(d == 3 for d, _ in gmsh.model.getPhysicalGroups())
                or len(gmsh.model.mesh.getElementTypes(3)) > 0
            )
            detected_dim = 3 if has_3d else 2
        if degree is not None and detected_dim == 2 and degree not in (1, 2):
            raise MeshError("degree must be in (1, 2) for 2D meshes")
        if degree is not None:
            gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
            gmsh.model.mesh.setOrder(int(degree))
            gmsh.model.mesh.renumberNodes()
            gmsh.model.mesh.renumberElements()
        if detected_dim == 3:
            _apply_cracks_plugin_3d(gmsh, _prepare_imported_cracks_3d(gmsh, cracks))
        else:
            _apply_cracks_plugin(
                gmsh, _prepare_imported_cracks(gmsh, cracks, unit_scale=unit_scale)
            )
        mesh = _extract_from_gmsh_model(
            gmsh,
            unit_scale=unit_scale,
            source_description=f"msh:{msh_path}",
            dim=detected_dim,
        )
        _write_mesh(gmsh, save_msh_path)
        return mesh


def inspect_mesh(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect a 2D/3D ``.msh`` or CAD (``.step``/``.stp``/``.iges``/``.brep``) file without solving."""
    fpath = Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(f"File not found: {fpath}")
    suffix = fpath.suffix.lower()
    if suffix == ".msh":
        mesh = load_msh(fpath)
        q = mesh.quality
        return {
            "kind": "msh",
            "dim": q.dim,
            "path": str(fpath),
            "cell_type": q.cell_type,
            "degree": q.degree,
            "n_nodes": q.n_nodes,
            "n_cells": q.n_cells,
            "n_facets": q.n_facets,
            "h_min": q.h_min,
            "h_max": q.h_max,
            "min_jacobian": q.min_jacobian,
            "bbox": q.bbox,
            "physical_groups": q.physical_groups,
        }
    with _gmsh_session(model_name=f"cad_{fpath.stem}") as gmsh:
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        gmsh.model.occ.importShapes(str(fpath))
        gmsh.model.occ.synchronize()
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
        vols = gmsh.model.getEntities(3)
        surfs = gmsh.model.getEntities(2)
        curves = gmsh.model.getEntities(1)
        info: dict[str, Any] = {
            "kind": "cad",
            "dim": 3 if len(vols) > 0 else 2,
            "path": str(fpath),
            "n_volumes": len(vols),
            "n_surfaces": len(surfs),
            "n_curves": len(curves),
            "bbox_m": (xmin, xmax, ymin, ymax, zmin, zmax),
            "volume_tags": [t for _, t in vols],
            "surface_tags": [t for _, t in surfs],
            "curve_tags": [t for _, t in curves],
        }
        return info


def _add_occ_3d_crack_surface(occ: Any, crack: CrackSpec, unit_scale: float) -> tuple[int, int]:
    """Create one OpenCASCADE 2D crack surface (disk or polygon) scaled to CAD units."""
    inv_s = 1.0 / float(unit_scale)
    if crack.center is not None and crack.radius is not None:
        r = float(crack.radius) * inv_s
        disk = occ.addDisk(0.0, 0.0, 0.0, r, r)
        n = np.asarray(crack.normal or (0.0, 1.0, 0.0), dtype=np.float64)
        n_norm = float(np.linalg.norm(n))
        if not math.isfinite(n_norm) or n_norm <= 0.0:
            raise MeshError(f"3D Crack '{crack.name}' normal must be a finite non-zero vector")
        n = n / n_norm
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dot = float(np.clip(np.dot(z_axis, n), -1.0, 1.0))
        if abs(dot - 1.0) > 1e-12:
            if abs(dot + 1.0) < 1e-12:
                occ.rotate([(2, disk)], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, math.pi)
            else:
                axis = np.cross(z_axis, n)
                axis /= float(np.linalg.norm(axis))
                occ.rotate(
                    [(2, disk)],
                    0.0,
                    0.0,
                    0.0,
                    float(axis[0]),
                    float(axis[1]),
                    float(axis[2]),
                    math.acos(dot),
                )
        cx, cy, cz = (float(v) * inv_s for v in crack.center)
        occ.translate([(2, disk)], cx, cy, cz)
        return (2, int(disk))
    if crack.polygon is not None:
        pts = [
            occ.addPoint(float(x) * inv_s, float(y) * inv_s, float(z) * inv_s)
            for x, y, z in crack.polygon
        ]
        lines = [occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
        cl = occ.addCurveLoop(lines)
        return (2, int(occ.addPlaneSurface([cl])))
    raise MeshError(f"3D Crack '{crack.name}' requires center+radius or polygon")


def _build_cad_mesh_3d(
    fpath: Path,
    *,
    region_volumes: Mapping[str, list[int]] | None,
    boundary_surfaces: Mapping[str, list[int]] | None,
    region_tags: Mapping[str, int] | None,
    element_type: str,
    degree: int,
    mesh_size: float,
    cad_units: str,
    unit_scale: float,
    save_msh_path: str | os.PathLike[str] | None,
    cracks: tuple[CrackSpec, ...],
) -> UnstructuredMesh:
    """Import a 3D CAD file (``.step``/``.iges``/``.brep``) via OpenCASCADE and mesh it."""
    _validate_mesh_parameters(
        element_type, degree, dim=3, mesh_size=mesh_size, unit_scale=unit_scale
    )
    with _gmsh_session(model_name=f"cad3d_{fpath.stem}") as gmsh:
        if cad_units:
            gmsh.option.setString("Geometry.OCCTargetUnit", cad_units)
        imported = gmsh.model.occ.importShapes(str(fpath))
        gmsh.model.occ.synchronize()
        vols = [(d, t) for d, t in imported if d == 3]
        if not vols:
            raise MeshError(f"3D CAD file '{fpath}' contains no 3D volumes")
        original_vols = {t for _, t in vols}
        original_surfs = {t for _, t in gmsh.model.getEntities(2)}
        for label, mapping, available in (
            ("region_volumes", region_volumes, original_vols),
            ("boundary_surfaces", boundary_surfaces, original_surfs),
        ):
            for name, tags in (mapping or {}).items():
                if not tags or not set(tags) <= available:
                    raise MeshError(f"3D CAD {label} '{name}' references missing tags {tags}")

        # OCC's fragment history drops reconstructed shell surfaces when
        # embedding a 3D crack; keep reference copies for closest-point fallback.
        needed_surfs = sorted({int(t) for tags in (boundary_surfaces or {}).values() for t in tags})
        surf_references = {t: gmsh.model.occ.copy([(2, t)])[0][1] for t in needed_surfs}
        if surf_references:
            gmsh.model.occ.synchronize()

        crack_surfs: list[tuple[CrackSpec, tuple[int, int]]] = []
        for crack in cracks:
            if crack.physical_group is None:
                crack_surfs.append(
                    (crack, _add_occ_3d_crack_surface(gmsh.model.occ, crack, unit_scale))
                )

        tools = [(2, t) for t in sorted(original_surfs)] + [cs for _, cs in crack_surfs]
        _, history = gmsh.model.occ.fragment(vols, tools)
        vol_map = {t: [new for d, new in history[i] if d == 3] for i, (_, t) in enumerate(vols)}
        surf_map = {
            t: [new for d, new in history[len(vols) + i] if d == 2]
            for i, (_, t) in enumerate(tools)
        }
        gmsh.model.occ.synchronize()

        reference_tags = set(surf_references.values())
        missing_refs = [
            (orig, ref) for orig, ref in surf_references.items() if not surf_map.get(orig)
        ]
        if missing_refs:
            crack_new = {new for _, (_, stag) in crack_surfs for new in surf_map.get(stag, [])}
            candidates = [
                t
                for _, t in gmsh.model.getEntities(2)
                if t not in reference_tags and t not in crack_new
            ]
            cand_pts: dict[int, np.ndarray] = {}
            for cand in candidates:
                lo, hi = gmsh.model.getParametrizationBounds(2, cand)
                us = np.linspace(float(lo[0]), float(hi[0]), 7)[1:-1]
                vs = np.linspace(float(lo[1]), float(hi[1]), 7)[1:-1]
                pts = [
                    gmsh.model.getValue(2, cand, [float(u), float(v)])
                    for u in us
                    for v in vs
                    if gmsh.model.isInside(2, cand, [float(u), float(v)], parametric=True)
                ]
                if not pts:
                    pts = [gmsh.model.occ.getCenterOfMass(2, cand)]
                cand_pts[cand] = np.asarray(pts, dtype=np.float64).reshape(-1, 3)

            for original, reference in missing_refs:
                b = gmsh.model.getBoundingBox(2, reference)
                scale = max(b[3] - b[0], b[4] - b[1], b[5] - b[2], 1e-6)
                mapped = []
                for cand in candidates:
                    xyz = cand_pts[cand]
                    proj, pars = gmsh.model.getClosestPoint(2, reference, xyz.ravel())
                    proj_arr = np.asarray(proj, dtype=np.float64).reshape(-1, 3)
                    pars_arr = np.asarray(pars, dtype=np.float64).reshape(-1, 2)
                    if np.max(np.linalg.norm(xyz - proj_arr, axis=1)) < 1e-6 * scale and all(
                        gmsh.model.isInside(2, reference, [float(pu), float(pv)], parametric=True)
                        for pu, pv in pars_arr
                    ):
                        mapped.append(cand)
                surf_map[original] = mapped
        if reference_tags:
            gmsh.model.occ.remove([(2, t) for t in reference_tags], recursive=True)
            gmsh.model.occ.synchronize()

        all_vols = [t for _, t in gmsh.model.getEntities(3)]
        if region_volumes:
            mapped_regions = {}
            for name, tags in region_volumes.items():
                mapped = sorted({new for t in tags for new in vol_map[int(t)]})
                if not mapped:
                    raise MeshError(f"3D CAD region '{name}' vanished during fragmentation")
                mapped_regions[name] = mapped
            assigned: set[int] = set()
            for name, mapped in mapped_regions.items():
                if assigned.intersection(mapped):
                    raise MeshError(f"3D CAD region '{name}' overlaps another material region")
                assigned.update(mapped)
            if assigned != set(all_vols):
                raise MeshError("3D CAD region_volumes must cover every volume exactly once")
            for name in sorted(mapped_regions, key=lambda n: n not in (region_tags or {})):
                gmsh.model.addPhysicalGroup(
                    3, mapped_regions[name], tag=(region_tags or {}).get(name, -1), name=str(name)
                )
        else:
            if len(all_vols) == 1:
                gmsh.model.addPhysicalGroup(3, all_vols, name="solid")
            else:
                for i, t in enumerate(all_vols):
                    gmsh.model.addPhysicalGroup(3, [t], name=f"region_{i}")

        if boundary_surfaces:
            for name, tags in boundary_surfaces.items():
                mapped = sorted({new for t in tags for new in surf_map[int(t)]})
                if not mapped:
                    raise MeshError(f"3D CAD boundary '{name}' vanished during fragmentation")
                gmsh.model.addPhysicalGroup(2, mapped, name=str(name))

        for crack, (_, stag) in crack_surfs:
            gmsh.model.addPhysicalGroup(2, surf_map[stag], name=crack.name)
        crack_args = _prepare_imported_cracks_3d(gmsh, cracks)

        _configure_gmsh_meshing_3d(
            gmsh, element_type=element_type, degree=degree, h_global=mesh_size / unit_scale
        )
        _generate_and_optimize_3d_mesh(gmsh, degree=degree)
        _apply_cracks_plugin_3d(gmsh, crack_args)
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            unit_scale=unit_scale,
            source_description=f"cad3d:{fpath}",
            dim=3,
        )


def build_cad_mesh(
    cad_path: str | os.PathLike[str],
    *,
    region_surfaces: Mapping[str, list[int]] | None = None,
    boundary_curves: Mapping[str, list[int]] | None = None,
    region_volumes: Mapping[str, list[int]] | None = None,
    boundary_surfaces: Mapping[str, list[int]] | None = None,
    region_tags: Mapping[str, int] | None = None,
    element_type: str = "quad",
    degree: int = 2,
    mesh_size: float = 1e-3,
    cad_units: str = "M",
    unit_scale: float = 1.0,
    save_msh_path: str | os.PathLike[str] | None = None,
    cracks: tuple[CrackSpec, ...] = (),
    dim: int = 2,
) -> UnstructuredMesh:
    """Import a 2D or 3D CAD file (``.step``/``.iges``/``.brep``) via OpenCASCADE and mesh it."""
    fpath = Path(cad_path)
    if not fpath.is_file():
        raise FileNotFoundError(f"CAD file not found: {fpath}")
    if (
        isinstance(dim, (bool, np.bool_))
        or not isinstance(dim, (int, np.integer))
        or int(dim) not in (2, 3)
    ):
        raise MeshError(f"dim must be 2 or 3, got {dim!r}")
    if int(dim) == 3:
        return _build_cad_mesh_3d(
            fpath,
            region_volumes=region_volumes,
            boundary_surfaces=boundary_surfaces,
            region_tags=region_tags,
            element_type=element_type,
            degree=degree,
            mesh_size=mesh_size,
            cad_units=cad_units,
            unit_scale=unit_scale,
            save_msh_path=save_msh_path,
            cracks=cracks,
        )
    _validate_mesh_parameters(element_type, degree, mesh_size=mesh_size, unit_scale=unit_scale)
    with _gmsh_session(model_name=f"cad_{fpath.stem}") as gmsh:
        if cad_units:
            gmsh.option.setString("Geometry.OCCTargetUnit", cad_units)
        imported = gmsh.model.occ.importShapes(str(fpath))
        gmsh.model.occ.synchronize()
        surfs = [(d, t) for d, t in imported if d == 2]
        original_surfs = {t for _, t in surfs}
        original_curves = {t for _, t in gmsh.model.getEntities(1)}
        # OCC's fragment history can omit boundary curves reconstructed while
        # embedding an interior slit. Keep independent geometry references for
        # an exact closest-point fallback, never relying on reused entity tags.
        curve_references = {t: gmsh.model.occ.copy([(1, t)])[0][1] for t in sorted(original_curves)}
        gmsh.model.occ.synchronize()
        for label, mapping, available in (
            ("region_surfaces", region_surfaces, original_surfs),
            ("boundary_curves", boundary_curves, original_curves),
        ):
            for name, tags in (mapping or {}).items():
                if not tags or not set(tags) <= available:
                    raise MeshError(f"CAD {label} '{name}' references missing entity tags {tags}")

        crack_lines = []
        for crack in cracks:
            if crack.endpoints is not None and crack.physical_group is None:
                pts = [
                    gmsh.model.occ.addPoint(x / unit_scale, y / unit_scale, 0.0)
                    for x, y in crack.endpoints
                ]
                crack_lines.append((1, gmsh.model.occ.addLine(*pts)))
        # Include original curves as fragment tools, obtaining explicit history
        # for both surfaces and curves rather than assuming their tags survive.
        tools = [(1, t) for t in sorted(original_curves)] + crack_lines
        if surfs:
            _, history = gmsh.model.occ.fragment(surfs, tools)
            surface_map = {
                t: [new for d, new in history[i] if d == 2] for i, (_, t) in enumerate(surfs)
            }
            curve_map = {
                t: [new for d, new in history[len(surfs) + i] if d == 1]
                for i, (_, t) in enumerate(tools)
            }
        else:
            surface_map, curve_map = {}, {}
        gmsh.model.occ.synchronize()

        reference_tags = set(curve_references.values())
        candidates = [t for _, t in gmsh.model.getEntities(1) if t not in reference_tags]
        for original, reference in curve_references.items():
            if curve_map.get(original):
                continue
            mapped = []
            bounds = gmsh.model.getBoundingBox(1, reference)
            scale = max(bounds[3] - bounds[0], bounds[4] - bounds[1], 1e-6)
            ref_lo, ref_hi = gmsh.model.getParametrizationBounds(1, reference)
            param_tol = 1e-8 * max(float(ref_hi[0] - ref_lo[0]), 1e-12)
            for candidate in candidates:
                lo, hi = gmsh.model.getParametrizationBounds(1, candidate)
                sample = np.linspace(float(lo[0]), float(hi[0]), 7)
                xyz = np.asarray(gmsh.model.getValue(1, candidate, sample)).reshape(-1, 3)
                projected, parameters = gmsh.model.getClosestPoint(1, reference, xyz.ravel())
                projected = np.asarray(projected).reshape(-1, 3)
                parameters = np.asarray(parameters)
                if (
                    np.max(np.linalg.norm(xyz - projected, axis=1)) < 1e-8 * scale
                    and np.all(parameters >= ref_lo[0] - param_tol)
                    and np.all(parameters <= ref_hi[0] + param_tol)
                ):
                    mapped.append(candidate)
            curve_map[original] = mapped
        gmsh.model.occ.remove([(1, t) for t in reference_tags], recursive=True)
        gmsh.model.occ.synchronize()

        all_surfs = [t for _, t in gmsh.model.getEntities(2)]
        if not all_surfs:
            raise MeshError(f"CAD file '{fpath}' contains no 2D surfaces")
        if region_surfaces:
            mapped_regions = {}
            for name, tags in region_surfaces.items():
                mapped = sorted({new for t in tags for new in surface_map[int(t)]})
                if not mapped:
                    raise MeshError(f"CAD region '{name}' vanished during fragmentation")
                mapped_regions[name] = mapped
            assigned: set[int] = set()
            for name, mapped in mapped_regions.items():
                if assigned.intersection(mapped):
                    raise MeshError(f"CAD region '{name}' overlaps another material region")
                assigned.update(mapped)
            if assigned != set(all_surfs):
                raise MeshError("CAD region_surfaces must cover every surface exactly once")
            # Reserve explicit physical tags before allocating automatic tags.
            for name in sorted(mapped_regions, key=lambda n: n not in (region_tags or {})):
                gmsh.model.addPhysicalGroup(
                    2, mapped_regions[name], tag=(region_tags or {}).get(name, -1), name=str(name)
                )
        else:
            if len(all_surfs) == 1:
                gmsh.model.addPhysicalGroup(2, all_surfs, name="solid")
            else:
                for i, t in enumerate(all_surfs):
                    gmsh.model.addPhysicalGroup(2, [t], name=f"region_{i}")

        if boundary_curves:
            for name, tags in boundary_curves.items():
                mapped = sorted({new for t in tags for new in curve_map[int(t)]})
                if not mapped:
                    raise MeshError(f"CAD boundary '{name}' vanished during fragmentation")
                gmsh.model.addPhysicalGroup(1, mapped, name=str(name))

        endpoint_cracks = [
            c for c in cracks if c.endpoints is not None and c.physical_group is None
        ]
        for crack, (_, line) in zip(endpoint_cracks, crack_lines, strict=True):
            gmsh.model.addPhysicalGroup(1, curve_map[line], name=crack.name)
        crack_args = _prepare_imported_cracks(gmsh, cracks, unit_scale=unit_scale)

        _configure_gmsh_meshing(
            gmsh, element_type=element_type, degree=degree, h_global=mesh_size / unit_scale
        )
        _generate_and_optimize_2d_mesh(gmsh, degree=degree)
        _apply_cracks_plugin(gmsh, crack_args)
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            unit_scale=unit_scale,
            source_description=f"cad:{fpath}",
        )
