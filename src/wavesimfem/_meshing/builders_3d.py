"""Parametric 3D Gmsh mesh builders and top-level spec-driven mesh dispatcher."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from wavesimfem._meshing.builders_2d import (
    build_cylinder_in_fluid_mesh,
    build_irregular_cavity_mesh,
    build_plate_with_defect_mesh,
)
from wavesimfem._meshing.cad import (
    _add_occ_3d_crack_surface,
    build_cad_mesh,
    load_msh,
)
from wavesimfem._meshing.extract import (
    _dispatch_apply_cracks_plugin_3d as _apply_cracks_plugin_3d,
)
from wavesimfem._meshing.extract import (
    _extract_from_gmsh_model,
    _generate_and_optimize_3d_mesh,
    _prepare_imported_cracks_3d,
)
from wavesimfem._meshing.session import (
    UnstructuredMesh,
    _as_mesh_float,
    _configure_gmsh_meshing_3d,
    _gmsh_session,
    _validate_mesh_parameters,
    _write_mesh,
)
from wavesimfem.errors import MeshError
from wavesimfem.geometry_spec import CrackSpec, IrregularGeometrySpec


def _opt_float(mapping: Mapping[str, Any], key: str, default: float) -> float:
    val = mapping.get(key)
    return float(default if val is None else val)


def build_sphere_in_fluid_mesh(
    *,
    radius_sphere: float,
    radius_outer: float,
    radius_inner_sponge: float | None = None,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    h_sphere: float,
    h_fluid: float | None = None,
    h_outer: float | None = None,
    element_type: str = "tet",
    degree: int = 2,
    solid_name: str = "sphere",
    fluid_name: str = "fluid",
    outer_boundary_name: str = "outer",
    interface_name: str = "interface",
    save_msh_path: str | os.PathLike[str] | None = None,
) -> UnstructuredMesh:
    """Build a conforming curved 3D elastic sphere inside a spherical acoustic fluid.

    Supports both HXT curved tetrahedra (``tet4``/``tet10``, enriched to P3-exact
    ``tet15`` during assembly) and structured 7-block + spherical-shell O-grid
    hexahedra (``hex8``/``hex27``) with exact spherical interface projection at
    ``r = radius_sphere`` for the 3D Faran (1951) benchmark.
    """
    a = float(radius_sphere)
    r_out = float(radius_outer)
    cx, cy, cz = (float(v) for v in center)
    if not all(map(math.isfinite, (a, r_out, cx, cy, cz))):
        raise MeshError("Sphere center and radii must be finite")
    if a <= 0.0 or r_out <= a:
        raise MeshError(f"Require 0 < radius_sphere ({a}) < radius_outer ({r_out})")
    h_sph = float(h_sphere)
    h_fl = float(h_fluid if h_fluid is not None else h_sph)
    h_ext = float(h_outer if h_outer is not None else 1.5 * h_fl)
    _validate_mesh_parameters(
        element_type, degree, dim=3, h_sphere=h_sph, h_fluid=h_fl, h_outer=h_ext
    )
    r_sp = (
        float(radius_inner_sponge)
        if (radius_inner_sponge is not None and a < float(radius_inner_sponge) < r_out)
        else None
    )

    with _gmsh_session(model_name="sphere_in_fluid") as gmsh:
        if element_type == "hex":
            # Structured 7-block spherical O-grid inside r <= a + conforming 6-block
            # spherical fluid shells out to r = r_out (exact sphereCenterTag projection)
            geo = gmsh.model.geo
            p_c = geo.addPoint(cx, cy, cz)
            radii = [0.55 * a, a]
            if r_sp is not None:
                radii.append(r_sp)
            radii.append(r_out)
            n_layers = len(radii)
            signs = (
                (-1, -1, -1),
                (1, -1, -1),
                (1, 1, -1),
                (-1, 1, -1),
                (-1, -1, 1),
                (1, -1, 1),
                (1, 1, 1),
                (-1, 1, 1),
            )
            edges_idx = (
                (0, 1),
                (1, 2),
                (2, 3),
                (3, 0),
                (4, 5),
                (5, 6),
                (6, 7),
                (7, 4),
                (0, 4),
                (1, 5),
                (2, 6),
                (3, 7),
            )
            face_defs = (
                ((0, 1), (1, 1), (2, 1), (3, 1)),
                ((4, 1), (5, 1), (6, 1), (7, 1)),
                ((0, 1), (9, 1), (4, -1), (8, -1)),
                ((2, -1), (10, 1), (6, 1), (11, -1)),
                ((3, -1), (11, 1), (7, 1), (8, -1)),
                ((1, 1), (10, 1), (5, -1), (9, -1)),
            )

            inv_s3 = 1.0 / math.sqrt(3.0)
            pts = [
                [
                    geo.addPoint(
                        cx + sx * rad * inv_s3, cy + sy * rad * inv_s3, cz + sz * rad * inv_s3
                    )
                    for sx, sy, sz in signs
                ]
                for rad in radii
            ]
            lines = []
            for li in range(n_layers):
                row = []
                for u, v in edges_idx:
                    if li == 0:
                        row.append(geo.addLine(pts[li][u], pts[li][v]))
                    else:
                        row.append(geo.addCircleArc(pts[li][u], p_c, pts[li][v]))
                lines.append(row)
            rad_lines = [
                [geo.addLine(pts[li][k], pts[li + 1][k]) for k in range(8)]
                for li in range(n_layers - 1)
            ]

            surfs = []
            for li in range(n_layers):
                srow = []
                for fdef in face_defs:
                    cl = geo.addCurveLoop([s * lines[li][ei] for ei, s in fdef])
                    if li == 0:
                        srow.append(geo.addPlaneSurface([cl]))
                    else:
                        srow.append(geo.addSurfaceFilling([cl], sphereCenterTag=p_c))
                surfs.append(srow)

            rad_surfs = []
            for sh in range(n_layers - 1):
                rs = []
                for ei, (u, v) in enumerate(edges_idx):
                    cl = geo.addCurveLoop(
                        [lines[sh][ei], rad_lines[sh][v], -lines[sh + 1][ei], -rad_lines[sh][u]]
                    )
                    rs.append(geo.addSurfaceFilling([cl]))
                rad_surfs.append(rs)

            v_core = geo.addVolume([geo.addSurfaceLoop(surfs[0])])
            shell_vols = []
            for sh in range(n_layers - 1):
                sv = []
                for fi, fdef in enumerate(face_defs):
                    sl = geo.addSurfaceLoop(
                        [surfs[sh][fi], surfs[sh + 1][fi], *[rad_surfs[sh][ei] for ei, _ in fdef]]
                    )
                    sv.append(geo.addVolume([sl]))
                shell_vols.append(sv)

            # Transfinite subdivisions matched to target element sizes.
            # Each O-grid face spans great-circle angle arccos(1/3) ~= 1.231 rad, so size
            # n_arc against both the sphere surface and the active fluid annulus (r_arc)
            # to prevent coarse tangential elements around fluid sources and receivers.
            r_arc = 0.75 * (r_sp if r_sp is not None else r_out)
            n_arc = max(2, round((1.231 * a) / h_sph), round((1.231 * r_arc) / h_fl))
            n_rad_in = max(2, round((a - radii[0]) / h_sph))
            for li in range(n_layers):
                for c in lines[li]:
                    geo.mesh.setTransfiniteCurve(c, n_arc + 1)
            for c in rad_lines[0]:
                geo.mesh.setTransfiniteCurve(c, n_rad_in + 1)
            for sh in range(1, n_layers - 1):
                dr = radii[sh + 1] - radii[sh]
                h_loc = h_fl if (sh == 1 and r_sp is not None) else 0.5 * (h_fl + h_ext)
                n_r = max(2, round(dr / h_loc))
                prog = 1.0 if (sh == 1 and r_sp is not None) else max(1.0, min(1.3, h_ext / h_fl))
                for c in rad_lines[sh]:
                    geo.mesh.setTransfiniteCurve(c, n_r + 1, coef=prog)

            for li in range(n_layers):
                for s in surfs[li]:
                    geo.mesh.setTransfiniteSurface(s)
                    geo.mesh.setRecombine(2, s)
            for sh in range(n_layers - 1):
                for s in rad_surfs[sh]:
                    geo.mesh.setTransfiniteSurface(s)
                    geo.mesh.setRecombine(2, s)

            solid_vols = [v_core, *shell_vols[0]]
            fluid_vols = [v for sv in shell_vols[1:] for v in sv]
            for v in (*solid_vols, *fluid_vols):
                geo.mesh.setTransfiniteVolume(v)
                geo.mesh.setRecombine(3, v)

            geo.synchronize()
            gmsh.model.addPhysicalGroup(3, solid_vols, name=solid_name)
            gmsh.model.addPhysicalGroup(3, fluid_vols, name=fluid_name)
            gmsh.model.addPhysicalGroup(2, surfs[1], name=interface_name)
            gmsh.model.addPhysicalGroup(2, surfs[-1], name=outer_boundary_name)
            _configure_gmsh_meshing_3d(gmsh, element_type="hex", degree=degree, transfinite=True)
            _generate_and_optimize_3d_mesh(gmsh, degree=degree)
            gmsh.model.mesh.renumberNodes()
            gmsh.model.mesh.renumberElements()
            _write_mesh(gmsh, save_msh_path)
            return _extract_from_gmsh_model(
                gmsh,
                source_description=(
                    f"parametric:sphere_in_fluid(a={a:g},R={r_out:g},hex,p={degree})"
                ),
                dim=3,
            )

        # Curved HXT tetrahedral sphere-in-fluid via OpenCASCADE
        occ = gmsh.model.occ
        s_in = occ.addSphere(cx, cy, cz, a)
        s_out = occ.addSphere(cx, cy, cz, r_out)
        tools = [(3, s_in)]
        if r_sp is not None:
            tools.append((3, occ.addSphere(cx, cy, cz, r_sp)))
        out, out_map = occ.fragment([(3, s_out)], tools)
        occ.synchronize()

        solid_vols = sorted({t for d, t in out_map[1] if d == 3})
        solid_set = set(solid_vols)
        fluid_vols = sorted({t for d, t in out if d == 3 and t not in solid_set})

        # Identify interface surfaces (boundary of solid) and outer surfaces (largest bbox)
        iface_surfs = sorted(
            {
                abs(int(t))
                for d, t in gmsh.model.getBoundary([(3, v) for v in solid_vols], oriented=False)
                if d == 2
            }
        )
        outer_surfs = []
        tol = 1e-4 * r_out
        for _, stag in gmsh.model.getEntities(2):
            if stag in iface_surfs:
                continue
            b = gmsh.model.getBoundingBox(2, stag)
            rx = max(abs(b[0] - cx), abs(b[3] - cx))
            if abs(rx - r_out) < tol:
                outer_surfs.append(stag)

        gmsh.model.addPhysicalGroup(3, solid_vols, name=solid_name)
        gmsh.model.addPhysicalGroup(3, fluid_vols, name=fluid_name)
        gmsh.model.addPhysicalGroup(2, iface_surfs, name=interface_name)
        if outer_surfs:
            gmsh.model.addPhysicalGroup(2, outer_surfs, name=outer_boundary_name)

        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", iface_surfs)
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 40)

        r_sponge_start = r_sp if r_sp is not None else a + 0.6 * (r_out - a)
        f_thresh = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", h_fl)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", h_ext)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", max(0.0, r_sponge_start - a))
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMax", r_out - a)

        f_sph = gmsh.model.mesh.field.add("Constant")
        gmsh.model.mesh.field.setNumbers(f_sph, "VolumesList", solid_vols)
        gmsh.model.mesh.field.setNumber(f_sph, "VIn", h_sph)
        gmsh.model.mesh.field.setNumber(f_sph, "VOut", 1e9)

        f_min = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", [f_thresh, f_sph])
        gmsh.model.mesh.field.setAsBackgroundMesh(f_min)

        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        _configure_gmsh_meshing_3d(gmsh, element_type="tet", degree=degree)
        _generate_and_optimize_3d_mesh(gmsh, degree=degree)
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            source_description=f"parametric:sphere_in_fluid(a={a:g},R={r_out:g},tet,p={degree})",
            dim=3,
        )


def build_plate_with_defect_3d_mesh(
    *,
    length: float,
    thickness: float,
    width: float,
    h_mesh: float,
    h_defect: float | None = None,
    defect: Mapping[str, Any] | None = None,
    cracks: tuple[CrackSpec, ...] = (),
    element_type: str = "tet",
    degree: int = 2,
    solid_name: str = "plate",
    inclusion_name: str = "inclusion",
    save_msh_path: str | os.PathLike[str] | None = None,
) -> UnstructuredMesh:
    """Build a 3D solid plate with an optional 3D defect or zero-thickness planar/penny crack."""
    L, H, W = float(length), float(thickness), float(width)
    h_def = float(h_defect if h_defect is not None else 0.5 * h_mesh)
    _validate_mesh_parameters(
        element_type,
        degree,
        dim=3,
        length=L,
        thickness=H,
        width=W,
        h_mesh=h_mesh,
        h_defect=h_def,
    )

    with _gmsh_session(model_name="plate_with_defect_3d") as gmsh:
        occ = gmsh.model.occ
        plate_tag = occ.addBox(0.0, 0.0, 0.0, L, H, W)
        plate_vols = [(3, plate_tag)]
        inc_vols: list[int] = []
        focus_pt: tuple[float, float, float] | None = None
        focus_r = 0.0

        if defect:
            if "type" not in defect or defect["type"] is None:
                raise MeshError("3D plate defect requires 'type'")
            dkind = str(defect["type"]).strip().lower()
            if dkind in ("hole", "cylindrical_hole"):
                for req_key in ("x_center", "radius"):
                    if req_key not in defect:
                        raise MeshError(f"3D {dkind} defect requires '{req_key}'")
                x_c = _as_mesh_float(defect["x_center"], "defect.x_center")
                raw_zc = defect.get("z_center")
                z_c = 0.5 * W if raw_zc is None else _as_mesh_float(raw_zc, "defect.z_center")
                rad = _as_mesh_float(defect["radius"], "defect.radius", positive=True)
                cutter = occ.addCylinder(x_c, -0.1 * H, z_c, 0.0, 1.2 * H, 0.0, rad)
                out, _ = occ.cut(plate_vols, [(3, cutter)])
                plate_vols = [(d, t) for d, t in out if d == 3]
                focus_pt = (x_c, 0.5 * H, z_c)
                focus_r = max(rad * 2.5, H)
            elif dkind in ("spherical_cavity", "void"):
                for req_key in ("x_center", "radius"):
                    if req_key not in defect:
                        raise MeshError(f"3D {dkind} defect requires '{req_key}'")
                x_c = _as_mesh_float(defect["x_center"], "defect.x_center")
                raw_yc = defect.get("y_center")
                y_c = 0.5 * H if raw_yc is None else _as_mesh_float(raw_yc, "defect.y_center")
                raw_zc = defect.get("z_center")
                z_c = 0.5 * W if raw_zc is None else _as_mesh_float(raw_zc, "defect.z_center")
                rad = _as_mesh_float(defect["radius"], "defect.radius", positive=True)
                cutter = occ.addSphere(x_c, y_c, z_c, rad)
                out, _ = occ.cut(plate_vols, [(3, cutter)])
                plate_vols = [(d, t) for d, t in out if d == 3]
                focus_pt = (x_c, y_c, z_c)
                focus_r = rad * 2.5
            elif dkind == "notch":
                for req_key in ("x_center", "width", "depth"):
                    if req_key not in defect:
                        raise MeshError(f"3D notch defect requires '{req_key}'")
                x_c = _as_mesh_float(defect["x_center"], "defect.x_center")
                w_x = _as_mesh_float(defect["width"], "defect.width", positive=True)
                depth = _as_mesh_float(defect["depth"], "defect.depth", positive=True)
                raw_side = defect.get("side")
                side = str("top" if raw_side is None else raw_side).strip().lower()
                if side not in ("top", "bottom"):
                    raise MeshError("3D notch side must be 'top' or 'bottom'")
                raw_zc = defect.get("z_center")
                z_c = 0.5 * W if raw_zc is None else _as_mesh_float(raw_zc, "defect.z_center")
                raw_wz = defect.get("z_width")
                w_z = (
                    W if raw_wz is None else _as_mesh_float(raw_wz, "defect.z_width", positive=True)
                )
                y0 = H - depth if side == "top" else 0.0
                z0 = max(0.0, z_c - 0.5 * w_z)
                z1 = min(W, z_c + 0.5 * w_z)
                if z1 <= z0:
                    raise MeshError("3D notch does not intersect the plate along z")
                cutter = occ.addBox(x_c - 0.5 * w_x, y0, z0, w_x, depth, z1 - z0)
                out, _ = occ.cut(plate_vols, [(3, cutter)])
                plate_vols = [(d, t) for d, t in out if d == 3]
                focus_pt = (x_c, H - 0.5 * depth if side == "top" else 0.5 * depth, z_c)
                focus_r = max(w_x, depth) * 2.5
            elif dkind == "inclusion":
                for req_key in ("x_center", "radius"):
                    if req_key not in defect:
                        raise MeshError(f"3D inclusion defect requires '{req_key}'")
                x_c = _as_mesh_float(defect["x_center"], "defect.x_center")
                raw_yc = defect.get("y_center")
                y_c = 0.5 * H if raw_yc is None else _as_mesh_float(raw_yc, "defect.y_center")
                raw_zc = defect.get("z_center")
                z_c = 0.5 * W if raw_zc is None else _as_mesh_float(raw_zc, "defect.z_center")
                rad = _as_mesh_float(defect["radius"], "defect.radius", positive=True)
                inc = occ.addSphere(x_c, y_c, z_c, rad)
                out, out_map = occ.fragment(plate_vols, [(3, inc)])
                inc_set = {t for d, t in out_map[1] if d == 3}
                inc_vols = sorted(inc_set)
                plate_vols = [(d, t) for d, t in out if d == 3 and t not in inc_set]
                focus_pt = (x_c, y_c, z_c)
                focus_r = rad * 2.5
            else:
                raise MeshError(
                    f"Unsupported 3D plate defect type {dkind!r}; choose 'hole', "
                    "'spherical_cavity', 'notch', or 'inclusion'"
                )

        crack_surfs: list[tuple[CrackSpec, tuple[int, int]]] = []
        for cspec in cracks:
            csurf = _add_occ_3d_crack_surface(occ, cspec, unit_scale=1.0)
            crack_surfs.append((cspec, csurf))
            if cspec.center is not None and cspec.radius is not None:
                focus_pt = cspec.center
                focus_r = max(focus_r, float(cspec.radius) * 2.0)
            elif cspec.polygon is not None:
                poly = np.asarray(cspec.polygon, dtype=np.float64)
                ctr = np.mean(poly, axis=0)
                focus_pt = (float(ctr[0]), float(ctr[1]), float(ctr[2]))
                focus_r = max(focus_r, float(np.max(np.linalg.norm(poly - ctr, axis=1))) * 2.0)

        mapped_crack_surfs: list[list[int]] = []
        if crack_surfs:
            all_v = plate_vols + [(3, t) for t in inc_vols]
            _, out_map = occ.fragment(all_v, [cs for _, cs in crack_surfs])
            n_p = len(plate_vols)
            n_i = len(inc_vols)
            plate_vols = [(d, t) for sub in out_map[:n_p] for d, t in sub if d == 3]
            inc_vols = [t for sub in out_map[n_p : n_p + n_i] for d, t in sub if d == 3]
            mapped_crack_surfs = [[t for d, t in sub if d == 2] for sub in out_map[n_p + n_i :]]

        occ.synchronize()
        gmsh.model.addPhysicalGroup(3, [t for _, t in plate_vols], name=solid_name)
        if inc_vols:
            gmsh.model.addPhysicalGroup(3, inc_vols, name=inclusion_name)

        # Tag 6 exterior faces (top, bottom, left, right, back, front)
        tol = max(1e-5 * max(L, H, W), 1e-6)
        faces: dict[str, list[int]] = {
            k: [] for k in ("top", "bottom", "left", "right", "back", "front")
        }
        for _, stag in gmsh.model.getEntities(2):
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(2, stag)
            if abs(ymin - H) < tol and abs(ymax - H) < tol:
                faces["top"].append(stag)
            elif abs(ymin) < tol and abs(ymax) < tol:
                faces["bottom"].append(stag)
            elif abs(xmin) < tol and abs(xmax) < tol:
                faces["left"].append(stag)
            elif abs(xmin - L) < tol and abs(xmax - L) < tol:
                faces["right"].append(stag)
            elif abs(zmin) < tol and abs(zmax) < tol:
                faces["back"].append(stag)
            elif abs(zmin - W) < tol and abs(zmax - W) < tol:
                faces["front"].append(stag)
        for bname, slist in faces.items():
            if slist:
                gmsh.model.addPhysicalGroup(2, slist, name=bname)

        for (cspec, _), stags in zip(crack_surfs, mapped_crack_surfs, strict=True):
            gmsh.model.addPhysicalGroup(2, stags, name=cspec.physical_group or cspec.name)
        crack_plugin_args = _prepare_imported_cracks_3d(gmsh, cracks)

        use_transfinite = element_type == "hex" and not defect and not cracks
        if use_transfinite:
            nx = max(1, round(L / h_mesh))
            ny = max(1, round(H / h_mesh))
            nz = max(1, round(W / h_mesh))
            for _, ctag in gmsh.model.getEntities(1):
                b = gmsh.model.getBoundingBox(1, ctag)
                dx, dy, dz = b[3] - b[0], b[4] - b[1], b[5] - b[2]
                n_div = nx if dx >= max(dy, dz) else (ny if dy >= dz else nz)
                gmsh.model.mesh.setTransfiniteCurve(ctag, n_div + 1)
            for _, stag in gmsh.model.getEntities(2):
                gmsh.model.mesh.setTransfiniteSurface(stag)
                gmsh.model.mesh.setRecombine(2, stag)
            for _, vtag in plate_vols:
                gmsh.model.mesh.setTransfiniteVolume(vtag)
                gmsh.model.mesh.setRecombine(3, vtag)
            _configure_gmsh_meshing_3d(gmsh, element_type="hex", degree=degree, transfinite=True)
        elif focus_pt is not None:
            f_ball = gmsh.model.mesh.field.add("Ball")
            gmsh.model.mesh.field.setNumber(f_ball, "VIn", h_def)
            gmsh.model.mesh.field.setNumber(f_ball, "VOut", h_mesh)
            gmsh.model.mesh.field.setNumber(f_ball, "XCenter", focus_pt[0])
            gmsh.model.mesh.field.setNumber(f_ball, "YCenter", focus_pt[1])
            gmsh.model.mesh.field.setNumber(f_ball, "ZCenter", focus_pt[2])
            gmsh.model.mesh.field.setNumber(f_ball, "Radius", focus_r)
            gmsh.model.mesh.field.setNumber(f_ball, "Thickness", focus_r)
            gmsh.model.mesh.field.setAsBackgroundMesh(f_ball)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            _configure_gmsh_meshing_3d(gmsh, element_type=element_type, degree=degree)
        else:
            _configure_gmsh_meshing_3d(
                gmsh, element_type=element_type, degree=degree, h_global=h_mesh
            )

        _generate_and_optimize_3d_mesh(gmsh, degree=degree)
        _apply_cracks_plugin_3d(gmsh, crack_plugin_args)
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            source_description=(
                f"parametric:plate_with_defect_3d(L={L:g},H={H:g},W={W:g},{element_type},p={degree})"
            ),
            dim=3,
        )


def build_irregular_cavity_3d_mesh(
    *,
    width: float = 1.0,
    height: float = 1.0,
    depth: float = 1.0,
    interface_amplitude: float = 0.08,
    h_mesh: float = 0.25,
    element_type: str = "tet",
    degree: int = 2,
    solid_name: str = "solid",
    fluid_name: str = "fluid",
    single_region_name: str | None = None,
    save_msh_path: str | os.PathLike[str] | None = None,
) -> UnstructuredMesh:
    """Build a closed 3D cubic/box cavity (single-phase or solid-fluid split by a curved surface)."""
    W, H, D = float(width), float(height), float(depth)
    amp = float(interface_amplitude)
    y_mid = 0.5 * H
    _validate_mesh_parameters(
        element_type, degree, dim=3, width=W, height=H, depth=D, h_mesh=h_mesh
    )
    if not math.isfinite(amp) or abs(amp) >= y_mid:
        raise MeshError("interface_amplitude must be finite and smaller in magnitude than height/2")

    with _gmsh_session(model_name="irregular_cavity_3d") as gmsh:
        occ = gmsh.model.occ
        if single_region_name is not None:
            v_box = occ.addBox(0.0, 0.0, 0.0, W, H, D)
            occ.synchronize()
            gmsh.model.addPhysicalGroup(3, [v_box], name=single_region_name)
            vols_all = [v_box]
            iface_surfs: list[int] = []
        elif abs(amp) < 1e-14:
            v_bot = occ.addBox(0.0, 0.0, 0.0, W, y_mid, D)
            v_top = occ.addBox(0.0, y_mid, 0.0, W, H - y_mid, D)
            _, out_map = occ.fragment([(3, v_bot)], [(3, v_top)])
            occ.synchronize()
            s_vols = [t for d, t in out_map[0] if d == 3]
            f_vols = [t for d, t in out_map[1] if d == 3]
            vols_all = [*s_vols, *f_vols]
            gmsh.model.addPhysicalGroup(3, s_vols, name=solid_name)
            gmsh.model.addPhysicalGroup(3, f_vols, name=fluid_name)
            s_b = {
                abs(t)
                for d, t in gmsh.model.getBoundary([(3, v) for v in s_vols], oriented=False)
                if d == 2
            }
            f_b = {
                abs(t)
                for d, t in gmsh.model.getBoundary([(3, v) for v in f_vols], oriented=False)
                if d == 2
            }
            iface_surfs = sorted(s_b & f_b)
        else:
            # Split the box cleanly with a smooth curved BSpline surface y(x,z)
            v_box = occ.addBox(0.0, 0.0, 0.0, W, H, D)
            n_u, n_v = 7, 7
            xs = np.linspace(-0.05 * W, 1.05 * W, n_u)
            zs = np.linspace(-0.05 * D, 1.05 * D, n_v)
            pt_tags = []
            for zv in zs:
                for xv in xs:
                    yv = y_mid + amp * math.sin(2.0 * math.pi * xv / W) * math.cos(
                        2.0 * math.pi * zv / D
                    )
                    pt_tags.append(occ.addPoint(float(xv), float(yv), float(zv)))
            s_cut = occ.addBSplineSurface(pt_tags, n_u)
            _, out_map = occ.fragment([(3, v_box)], [(2, s_cut)])
            occ.synchronize()
            split_vols = sorted({t for d, t in out_map[0] if d == 3})
            if len(split_vols) != 2:
                raise MeshError(
                    f"Expected curved 3D interface to split cavity into 2 volumes, got {len(split_vols)}"
                )
            # Lower centroid y = solid, upper centroid y = fluid
            split_vols.sort(key=lambda v: gmsh.model.occ.getCenterOfMass(3, v)[1])
            s_vols, f_vols = [split_vols[0]], [split_vols[1]]
            # Remove overhanging fragments of the cutting sheet outside the box
            kept_surfs = {
                abs(t)
                for d, t in gmsh.model.getBoundary([(3, v) for v in split_vols], oriented=False)
                if d == 2
            }
            for _, stag in list(gmsh.model.getEntities(2)):
                if stag not in kept_surfs:
                    occ.remove([(2, stag)], recursive=True)
            occ.synchronize()
            vols_all = split_vols
            gmsh.model.addPhysicalGroup(3, s_vols, name=solid_name)
            gmsh.model.addPhysicalGroup(3, f_vols, name=fluid_name)
            s_b = {
                abs(t)
                for d, t in gmsh.model.getBoundary([(3, v) for v in s_vols], oriented=False)
                if d == 2
            }
            f_b = {
                abs(t)
                for d, t in gmsh.model.getBoundary([(3, v) for v in f_vols], oriented=False)
                if d == 2
            }
            iface_surfs = sorted(s_b & f_b)

        # Tag 6 exterior faces using exact OCC centers of mass (immune to
        # OpenCASCADE's +/-5e-6 BSpline-trimmed bounding-box padding).
        iface_set = set(iface_surfs)
        tol_x, tol_y, tol_z = 1e-6 * W, 1e-6 * H, 1e-6 * D
        faces: dict[str, list[int]] = {
            k: [] for k in ("top", "bottom", "left", "right", "back", "front")
        }
        for _, stag in gmsh.model.getEntities(2):
            if stag in iface_set:
                continue
            cx, cy, cz = occ.getCenterOfMass(2, stag)
            if abs(cy - H) < tol_y:
                faces["top"].append(stag)
            elif abs(cy) < tol_y:
                faces["bottom"].append(stag)
            elif abs(cx) < tol_x:
                faces["left"].append(stag)
            elif abs(cx - W) < tol_x:
                faces["right"].append(stag)
            elif abs(cz) < tol_z:
                faces["back"].append(stag)
            elif abs(cz - D) < tol_z:
                faces["front"].append(stag)
        for bname, slist in faces.items():
            if slist:
                gmsh.model.addPhysicalGroup(2, slist, name=bname)
        if iface_surfs:
            gmsh.model.addPhysicalGroup(2, iface_surfs, name="interface")

        use_transfinite = element_type == "hex" and (
            single_region_name is not None or abs(amp) < 1e-14
        )
        if use_transfinite:
            nx = max(1, round(W / h_mesh))
            ny_half = max(1, round((H if single_region_name is not None else y_mid) / h_mesh))
            nz = max(1, round(D / h_mesh))
            for _, ctag in gmsh.model.getEntities(1):
                b = gmsh.model.getBoundingBox(1, ctag)
                dx, dy, dz = b[3] - b[0], b[4] - b[1], b[5] - b[2]
                n_div = nx if dx >= max(dy, dz) else (ny_half if dy >= dz else nz)
                gmsh.model.mesh.setTransfiniteCurve(ctag, n_div + 1)
            for _, stag in gmsh.model.getEntities(2):
                gmsh.model.mesh.setTransfiniteSurface(stag)
                gmsh.model.mesh.setRecombine(2, stag)
            for vtag in vols_all:
                gmsh.model.mesh.setTransfiniteVolume(vtag)
                gmsh.model.mesh.setRecombine(3, vtag)
            _configure_gmsh_meshing_3d(gmsh, element_type="hex", degree=degree, transfinite=True)
        else:
            _configure_gmsh_meshing_3d(
                gmsh, element_type=element_type, degree=degree, h_global=h_mesh
            )

        _generate_and_optimize_3d_mesh(gmsh, degree=degree)
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            source_description=f"parametric:irregular_cavity_3d({element_type},p={degree})",
            dim=3,
        )


def _resolve_plate_and_inclusion_names(
    spec: Any,
    defect: Mapping[str, Any] | None,
) -> tuple[str, str]:
    """Resolve ``(solid_name, inclusion_name)`` by explicit key or region role, never blindly swapping."""
    region_names = [str(r.name) for r in spec.regions]
    if not region_names:
        return "plate", "inclusion"
    is_inclusion = (
        isinstance(defect, Mapping) and str(defect.get("type", "")).strip().lower() == "inclusion"
    )
    if not is_inclusion or len(region_names) == 1:
        return region_names[0], (region_names[1] if len(region_names) > 1 else "inclusion")

    assert isinstance(defect, Mapping)
    explicit_inc = defect.get("region") or defect.get("inclusion_name")
    if explicit_inc is not None:
        inc_str = str(explicit_inc)
        if inc_str not in region_names:
            raise MeshError(
                f"Inclusion defect references unknown region {inc_str!r}; "
                f"available regions: {region_names}"
            )
        solid_candidates = [n for n in region_names if n != inc_str]
        return solid_candidates[0], inc_str

    lower_map = {n.lower(): n for n in region_names}
    if "inclusion" in lower_map:
        inc_name = lower_map["inclusion"]
        solid_candidates = [n for n in region_names if n != inc_name]
        return solid_candidates[0], inc_name

    inc_tokens = ("inclusion", "defect", "insert", "core")
    plate_tokens = ("plate", "matrix", "host", "background", "solid")
    inc_matches = [n for n in region_names if any(tok in n.lower() for tok in inc_tokens)]
    if len(inc_matches) == 1:
        inc_name = inc_matches[0]
        solid_candidates = [n for n in region_names if n != inc_name]
        return solid_candidates[0], inc_name

    if "plate" in lower_map:
        solid_name = lower_map["plate"]
        inc_candidates = [n for n in region_names if n != solid_name]
        return solid_name, inc_candidates[0]

    plate_matches = [n for n in region_names if any(tok in n.lower() for tok in plate_tokens)]
    if len(plate_matches) == 1:
        solid_name = plate_matches[0]
        inc_candidates = [n for n in region_names if n != solid_name]
        return solid_name, inc_candidates[0]

    return region_names[0], region_names[1]


def build_mesh_from_spec(
    spec: IrregularGeometrySpec,
    *,
    output_dir: str | os.PathLike[str] | None = None,
) -> UnstructuredMesh:
    """Dispatch 2D or 3D mesh construction according to ``spec.mesh_source`` and ``spec.dim``."""
    save_path = (
        Path(output_dir) / "mesh.msh" if (spec.save_mesh and output_dir is not None) else None
    )
    if spec.mesh_source == "msh":
        assert spec.mesh_file is not None
        return load_msh(
            spec.mesh_file,
            degree=spec.degree,
            unit_scale=spec.unit_scale,
            cracks=spec.cracks,
            save_msh_path=save_path,
            dim=spec.dim,
        )

    if spec.mesh_source == "cad":
        assert spec.mesh_file is not None
        h = spec.mesh_size if spec.mesh_size is not None else 1e-3
        region_surfs = {name: list(tags) for name, tags in spec.region_surfaces.items()} or None
        region_vols = {name: list(tags) for name, tags in spec.region_volumes.items()} or None
        return build_cad_mesh(
            spec.mesh_file,
            region_surfaces=region_surfs,
            boundary_curves={name: list(tags) for name, tags in spec.boundary_curves.items()},
            region_volumes=region_vols,
            boundary_surfaces={name: list(tags) for name, tags in spec.boundary_surfaces.items()},
            region_tags={
                r.name: r.physical_tag for r in spec.regions if r.physical_tag is not None
            },
            cracks=spec.cracks,
            element_type=spec.element_type,
            degree=spec.degree,
            mesh_size=h,
            cad_units=spec.cad_units,
            unit_scale=spec.unit_scale,
            save_msh_path=save_path,
            dim=spec.dim,
        )

    # mesh_source == "parametric_defect"
    p = spec.parametric
    default_geom = "plate_with_defect_3d" if spec.dim == 3 else "plate_with_defect"
    raw_geom = p.get("geometry")
    geom = str(default_geom if raw_geom is None else raw_geom).strip().lower()
    if spec.dim == 3:
        if geom == "sphere_in_fluid":
            solid_names = [r.name for r in spec.regions if not r.material.get("is_acoustic")]
            fluid_names = [r.name for r in spec.regions if r.material.get("is_acoustic")]
            h_sph = _opt_float(p, "h_sphere", spec.defect_mesh_size or spec.mesh_size or 1e-3)
            h_fl_raw = p.get("h_fluid") if p.get("h_fluid") is not None else p.get("h_mesh")
            h_fl = float(h_fl_raw if h_fl_raw is not None else (spec.mesh_size or h_sph))
            h_out = float(p["h_outer"]) if p.get("h_outer") is not None else None
            r_in_sp = (
                spec.sponge.radial_r_in
                if spec.sponge.kind in ("radial", "spherical") and spec.sponge.radial_r_in > 0.0
                else p.get("radius_inner_sponge")
            )
            center3_raw = p.get("center")
            cx, cy, cz = (
                float(v) for v in ((0.0, 0.0, 0.0) if center3_raw is None else center3_raw)
            )
            return build_sphere_in_fluid_mesh(
                radius_sphere=float(p["radius_sphere"]),
                radius_outer=float(p["radius_outer"]),
                radius_inner_sponge=float(r_in_sp) if r_in_sp is not None else None,
                center=(cx, cy, cz),
                h_sphere=h_sph,
                h_fluid=h_fl,
                h_outer=h_out,
                element_type=spec.element_type,
                degree=spec.degree,
                solid_name=solid_names[0] if solid_names else "sphere",
                fluid_name=fluid_names[0] if fluid_names else "fluid",
                save_msh_path=save_path,
            )
        if geom == "plate_with_defect_3d":
            solid_name, inclusion_name = _resolve_plate_and_inclusion_names(spec, p.get("defect"))
            return build_plate_with_defect_3d_mesh(
                length=float(p["length"]),
                thickness=float(p["thickness"]),
                width=float(p["width"]),
                h_mesh=_opt_float(p, "h_mesh", spec.mesh_size or 1e-3),
                h_defect=(
                    float(p["h_defect"]) if p.get("h_defect") is not None else spec.defect_mesh_size
                ),
                defect=p.get("defect"),
                cracks=spec.cracks,
                element_type=spec.element_type,
                degree=spec.degree,
                solid_name=solid_name,
                inclusion_name=inclusion_name,
                save_msh_path=save_path,
            )
        if geom == "irregular_cavity_3d":
            solid_names = [r.name for r in spec.regions if not r.material.get("is_acoustic")]
            fluid_names = [r.name for r in spec.regions if r.material.get("is_acoustic")]
            single_name = spec.regions[0].name if len(spec.regions) == 1 else None
            return build_irregular_cavity_3d_mesh(
                width=_opt_float(p, "width", 1.0),
                height=_opt_float(p, "height", 1.0),
                depth=_opt_float(p, "depth", 1.0),
                interface_amplitude=_opt_float(
                    p, "interface_amplitude", 0.0 if single_name else 0.08
                ),
                h_mesh=_opt_float(p, "h_mesh", spec.mesh_size or 0.25),
                element_type=spec.element_type,
                degree=spec.degree,
                solid_name=solid_names[0] if solid_names else "solid",
                fluid_name=fluid_names[0] if fluid_names else "fluid",
                single_region_name=single_name,
                save_msh_path=save_path,
            )
        raise MeshError(
            f"Unknown 3D parametric geometry {geom!r}; choose from "
            "('sphere_in_fluid', 'plate_with_defect_3d', 'irregular_cavity_3d')"
        )

    if geom == "cylinder_in_fluid":
        solid_names = [r.name for r in spec.regions if not r.material.get("is_acoustic")]
        fluid_names = [r.name for r in spec.regions if r.material.get("is_acoustic")]
        h_cyl = _opt_float(p, "h_cylinder", spec.defect_mesh_size or spec.mesh_size or 1e-3)
        h_fl_raw = p.get("h_fluid") if p.get("h_fluid") is not None else p.get("h_mesh")
        h_fl = float(h_fl_raw if h_fl_raw is not None else (spec.mesh_size or h_cyl))
        h_out = float(p["h_outer"]) if p.get("h_outer") is not None else None
        r_in_sp = (
            spec.sponge.radial_r_in
            if spec.sponge.kind == "radial" and spec.sponge.radial_r_in > 0.0
            else p.get("radius_inner_sponge")
        )
        center2_raw = p.get("center")
        cx2, cy2 = (float(v) for v in ((0.0, 0.0) if center2_raw is None else center2_raw))
        return build_cylinder_in_fluid_mesh(
            radius_cylinder=float(p["radius_cylinder"]),
            radius_outer=float(p["radius_outer"]),
            radius_inner_sponge=float(r_in_sp) if r_in_sp is not None else None,
            center=(cx2, cy2),
            h_cylinder=h_cyl,
            h_fluid=h_fl,
            h_outer=h_out,
            element_type=spec.element_type,
            degree=spec.degree,
            solid_name=solid_names[0] if solid_names else "cylinder",
            fluid_name=fluid_names[0] if fluid_names else "fluid",
            save_msh_path=save_path,
        )
    if geom == "plate_with_defect":
        solid_name, inclusion_name = _resolve_plate_and_inclusion_names(spec, p.get("defect"))
        return build_plate_with_defect_mesh(
            length=float(p["length"]),
            thickness=float(p["thickness"]),
            h_mesh=_opt_float(p, "h_mesh", spec.mesh_size or 1e-3),
            h_defect=(
                float(p["h_defect"]) if p.get("h_defect") is not None else spec.defect_mesh_size
            ),
            defect=p.get("defect"),
            cracks=spec.cracks,
            element_type=spec.element_type,
            degree=spec.degree,
            solid_name=solid_name,
            inclusion_name=inclusion_name,
            save_msh_path=save_path,
        )
    if geom == "irregular_cavity":
        solid_names = [r.name for r in spec.regions if not r.material.get("is_acoustic")]
        fluid_names = [r.name for r in spec.regions if r.material.get("is_acoustic")]
        return build_irregular_cavity_mesh(
            width=_opt_float(p, "width", 1.0),
            height=_opt_float(p, "height", 1.0),
            interface_amplitude=_opt_float(p, "interface_amplitude", 0.08),
            h_mesh=_opt_float(p, "h_mesh", spec.mesh_size or 0.12),
            element_type=spec.element_type,
            degree=spec.degree,
            solid_name=solid_names[0] if solid_names else "solid",
            fluid_name=fluid_names[0] if fluid_names else "fluid",
            save_msh_path=save_path,
        )
    raise MeshError(
        f"Unknown parametric geometry {geom!r}; choose from "
        "('cylinder_in_fluid', 'plate_with_defect', 'irregular_cavity')"
    )
