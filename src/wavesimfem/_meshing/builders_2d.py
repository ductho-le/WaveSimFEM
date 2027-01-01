"""Parametric 2D Gmsh mesh builders (cylinder, plate with defect, irregular cavity)."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

import numpy as np

from wavesimfem._meshing.extract import (
    _dispatch_apply_cracks_plugin as _apply_cracks_plugin,
)
from wavesimfem._meshing.extract import (
    _extract_from_gmsh_model,
    _prepare_imported_cracks,
)
from wavesimfem._meshing.session import (
    UnstructuredMesh,
    _as_mesh_float,
    _configure_gmsh_meshing,
    _generate_and_optimize_2d_mesh,
    _gmsh_session,
    _validate_mesh_parameters,
    _write_mesh,
)
from wavesimfem.errors import MeshError
from wavesimfem.geometry_spec import CrackSpec


def build_cylinder_in_fluid_mesh(
    *,
    radius_cylinder: float,
    radius_outer: float,
    radius_inner_sponge: float | None = None,
    center: tuple[float, float] = (0.0, 0.0),
    h_cylinder: float,
    h_fluid: float | None = None,
    h_outer: float | None = None,
    element_type: str = "quad",
    degree: int = 2,
    solid_name: str = "cylinder",
    fluid_name: str = "fluid",
    outer_boundary_name: str = "outer",
    interface_name: str = "interface",
    save_msh_path: str | os.PathLike[str] | None = None,
) -> UnstructuredMesh:
    """Build a conforming curved 2D circular elastic cylinder inside a circular acoustic fluid.

    Generates exact curved isoparametric ``quad9`` (or ``quad4``/``tri3``/``tri6``)
    cells along the circular fluid-solid interface ``r = radius_cylinder`` for the
    exact analytical Faran (1951) scattering benchmark.
    """
    a = float(radius_cylinder)
    r_out = float(radius_outer)
    cx, cy = float(center[0]), float(center[1])
    if not all(map(math.isfinite, (a, r_out, cx, cy))):
        raise MeshError("Cylinder center and radii must be finite")
    if a <= 0.0 or r_out <= a:
        raise MeshError(f"Require 0 < radius_cylinder ({a}) < radius_outer ({r_out})")
    h_cyl = float(h_cylinder)
    h_fl = float(h_fluid if h_fluid is not None else h_cyl)
    h_ext = float(h_outer if h_outer is not None else 1.5 * h_fl)

    _validate_mesh_parameters(element_type, degree, h_cylinder=h_cyl, h_fluid=h_fl, h_outer=h_ext)
    with _gmsh_session(model_name="cylinder_in_fluid") as gmsh:
        geo = gmsh.model.geo
        p_c = geo.addPoint(cx, cy, 0.0)

        # 5-block O-grid inside the cylinder (r <= a) + conforming 4-block fluid
        # collar (a <= r <= r_col) eliminates circular-seam obtuse quad corners
        # so every curved quad9 element meets r = a orthogonally with well-conditioned
        # GLL Jacobians at all mesh resolutions.
        r_sq = 0.55 * a
        r_sp = (
            float(radius_inner_sponge)
            if (radius_inner_sponge is not None and a < float(radius_inner_sponge) < r_out)
            else None
        )
        collar_dr = min(h_fl, 0.25 * (r_out - a))
        if r_sp is not None:
            collar_dr = min(collar_dr, 0.4 * (r_sp - a))
        r_col = a + collar_dr

        angles = [math.pi / 4.0 + k * (math.pi / 2.0) for k in range(4)]
        p_sq = [
            geo.addPoint(cx + r_sq * math.cos(th), cy + r_sq * math.sin(th), 0.0) for th in angles
        ]
        p_a = [geo.addPoint(cx + a * math.cos(th), cy + a * math.sin(th), 0.0) for th in angles]
        p_co = [
            geo.addPoint(cx + r_col * math.cos(th), cy + r_col * math.sin(th), 0.0) for th in angles
        ]
        p_ou = [
            geo.addPoint(cx + r_out * math.cos(th), cy + r_out * math.sin(th), 0.0) for th in angles
        ]

        l_sq = [geo.addLine(p_sq[k], p_sq[(k + 1) % 4]) for k in range(4)]
        c_a = [geo.addCircleArc(p_a[k], p_c, p_a[(k + 1) % 4]) for k in range(4)]
        c_co = [geo.addCircleArc(p_co[k], p_c, p_co[(k + 1) % 4]) for k in range(4)]
        c_ou = [geo.addCircleArc(p_ou[k], p_c, p_ou[(k + 1) % 4]) for k in range(4)]
        l_rad_in = [geo.addLine(p_sq[k], p_a[k]) for k in range(4)]
        l_rad_col = [geo.addLine(p_a[k], p_co[k]) for k in range(4)]

        # 5 solid surfaces: central square + 4 curved circular sectors
        s_sq = geo.addPlaneSurface([geo.addCurveLoop(l_sq)])
        s_sec = [
            geo.addPlaneSurface(
                [geo.addCurveLoop([l_sq[k], l_rad_in[(k + 1) % 4], -c_a[k], -l_rad_in[k]])]
            )
            for k in range(4)
        ]
        cyl_surfs = [s_sq, *s_sec]

        # 4 conforming inner fluid collar surfaces immediately outside r = a
        s_col = [
            geo.addPlaneSurface(
                [geo.addCurveLoop([c_a[k], l_rad_col[(k + 1) % 4], -c_co[k], -l_rad_col[k]])]
            )
            for k in range(4)
        ]

        # Outer fluid region from r_col to r_out (optionally partitioned at r_sp)
        fluid_free_surfs: list[int] = []
        cl_col_loop = geo.addCurveLoop(c_co)
        cl_ou_loop = geo.addCurveLoop(c_ou)
        if r_sp is not None and r_col < r_sp < r_out:
            p_sp = [
                geo.addPoint(cx + r_sp * math.cos(th), cy + r_sp * math.sin(th), 0.0)
                for th in angles
            ]
            c_sp = [geo.addCircleArc(p_sp[k], p_c, p_sp[(k + 1) % 4]) for k in range(4)]
            cl_sp_loop = geo.addCurveLoop(c_sp)
            fluid_free_surfs.append(geo.addPlaneSurface([cl_sp_loop, cl_col_loop]))
            fluid_free_surfs.append(geo.addPlaneSurface([cl_ou_loop, cl_sp_loop]))
        else:
            fluid_free_surfs.append(geo.addPlaneSurface([cl_ou_loop, cl_col_loop]))

        fluid_surfs = [*s_col, *fluid_free_surfs]

        if element_type == "quad":
            # Even segment counts are required on curves shared with unstructured
            # surfaces when Mesh.SubdivisionAlgorithm = 1 splits each edge by 2.
            def _even_at_least(val: float, lo: int = 2) -> int:
                n = max(lo, round(val))
                return n + (n % 2)

            n_arc = _even_at_least((0.5 * math.pi * a) / h_cyl, lo=2)
            n_rad = _even_at_least((a - r_sq) / h_cyl, lo=2)
            n_col = _even_at_least(collar_dr / h_fl, lo=2)
            for ctag in (*l_sq, *c_a, *c_co):
                geo.mesh.setTransfiniteCurve(ctag, n_arc + 1)
            for ctag in l_rad_in:
                geo.mesh.setTransfiniteCurve(ctag, n_rad + 1)
            for ctag in l_rad_col:
                geo.mesh.setTransfiniteCurve(ctag, n_col + 1)
            for stag in (*cyl_surfs, *s_col):
                geo.mesh.setTransfiniteSurface(stag)
                geo.mesh.setRecombine(2, stag)

        geo.synchronize()
        gmsh.model.addPhysicalGroup(2, cyl_surfs, name=solid_name)
        gmsh.model.addPhysicalGroup(2, fluid_surfs, name=fluid_name)
        gmsh.model.addPhysicalGroup(1, c_a, name=interface_name)
        gmsh.model.addPhysicalGroup(1, c_ou, name=outer_boundary_name)

        # Smooth distance-based mesh sizing field: fine near cylinder, coarser in sponge
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "CurvesList", c_a)
        gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 120)

        r_sponge_start = r_sp if r_sp is not None else a + 0.6 * (r_out - a)
        f_thresh = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", h_fl)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", h_ext)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", max(0.0, r_sponge_start - a))
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMax", r_out - a)

        if element_type != "quad":
            f_cyl = gmsh.model.mesh.field.add("Constant")
            gmsh.model.mesh.field.setNumbers(f_cyl, "SurfacesList", cyl_surfs)
            gmsh.model.mesh.field.setNumber(f_cyl, "VIn", h_cyl)
            gmsh.model.mesh.field.setNumber(f_cyl, "VOut", 1e9)
            f_min = gmsh.model.mesh.field.add("Min")
            gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", [f_thresh, f_cyl])
            gmsh.model.mesh.field.setAsBackgroundMesh(f_min)
        else:
            gmsh.model.mesh.field.setAsBackgroundMesh(f_thresh)

        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        _configure_gmsh_meshing(gmsh, element_type=element_type, degree=degree)
        _generate_and_optimize_2d_mesh(gmsh, degree=degree)
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            source_description=(
                f"parametric:cylinder_in_fluid(a={a:g},R={r_out:g},{element_type},p={degree})"
            ),
        )


def build_plate_with_defect_mesh(
    *,
    length: float,
    thickness: float,
    h_mesh: float,
    h_defect: float | None = None,
    defect: Mapping[str, Any] | None = None,
    cracks: tuple[CrackSpec, ...] = (),
    element_type: str = "quad",
    degree: int = 2,
    solid_name: str = "plate",
    inclusion_name: str = "inclusion",
    save_msh_path: str | os.PathLike[str] | None = None,
) -> UnstructuredMesh:
    """Build a 2D solid plate with an optional notch, hole, inclusion, or zero-thickness crack."""
    L = float(length)
    H = float(thickness)
    h_def = float(h_defect if h_defect is not None else 0.5 * h_mesh)

    _validate_mesh_parameters(
        element_type, degree, length=L, thickness=H, h_mesh=h_mesh, h_defect=h_def
    )
    with _gmsh_session(model_name="plate_with_defect") as gmsh:
        occ = gmsh.model.occ
        plate_tag = occ.addRectangle(0.0, 0.0, 0.0, L, H)
        plate_surfs = [(2, plate_tag)]
        inc_surfs: list[int] = []
        defect_focus_pt: tuple[float, float] | None = None
        defect_focus_r: float = 0.0

        if defect:
            if "type" not in defect or defect["type"] is None:
                raise MeshError("Plate defect requires 'type'")
            dkind = str(defect["type"]).strip().lower()
            if dkind == "notch":
                for req_key in ("x_center", "width", "depth"):
                    if req_key not in defect:
                        raise MeshError(f"Notch defect requires '{req_key}'")
                x_c = _as_mesh_float(defect["x_center"], "defect.x_center")
                w = _as_mesh_float(defect["width"], "defect.width", positive=True)
                depth = _as_mesh_float(defect["depth"], "defect.depth", positive=True)
                raw_side = defect.get("side")
                side = str("top" if raw_side is None else raw_side).strip().lower()
                if side not in ("top", "bottom"):
                    raise MeshError("Notch side must be top or bottom")
                y0 = H - depth if side == "top" else 0.0
                cutter = occ.addRectangle(x_c - 0.5 * w, y0, 0.0, w, depth)
                out, _ = occ.cut(plate_surfs, [(2, cutter)])
                plate_surfs = [(d, t) for d, t in out if d == 2]
                defect_focus_pt = (x_c, H - 0.5 * depth if side == "top" else 0.5 * depth)
                defect_focus_r = max(w, depth) * 2.0
            elif dkind == "hole":
                if "x_center" not in defect:
                    raise MeshError("Hole defect requires 'x_center'")
                x_c = _as_mesh_float(defect["x_center"], "defect.x_center")
                raw_yc = defect.get("y_center")
                y_c = 0.5 * H if raw_yc is None else _as_mesh_float(raw_yc, "defect.y_center")
                raw_rx = (
                    defect.get("radius") if defect.get("radius") is not None else defect.get("rx")
                )
                if raw_rx is None:
                    raise MeshError("Hole defect requires 'radius' or 'rx'")
                rx = _as_mesh_float(raw_rx, "defect.radius", positive=True)
                raw_ry = defect.get("ry")
                ry = rx if raw_ry is None else _as_mesh_float(raw_ry, "defect.ry", positive=True)
                if ry > rx:
                    cutter = occ.addDisk(x_c, y_c, 0.0, ry, rx)
                    occ.rotate([(2, cutter)], x_c, y_c, 0.0, 0.0, 0.0, 1.0, 0.5 * math.pi)
                else:
                    cutter = occ.addDisk(x_c, y_c, 0.0, rx, ry)
                out, _ = occ.cut(plate_surfs, [(2, cutter)])
                plate_surfs = [(d, t) for d, t in out if d == 2]
                defect_focus_pt = (x_c, y_c)
                defect_focus_r = max(rx, ry) * 2.5
            elif dkind == "inclusion":
                if "x_center" not in defect:
                    raise MeshError("Inclusion defect requires 'x_center'")
                x_c = _as_mesh_float(defect["x_center"], "defect.x_center")
                raw_yc = defect.get("y_center")
                y_c = 0.5 * H if raw_yc is None else _as_mesh_float(raw_yc, "defect.y_center")
                raw_rx = (
                    defect.get("radius") if defect.get("radius") is not None else defect.get("rx")
                )
                if raw_rx is None:
                    raise MeshError("Inclusion defect requires 'radius' or 'rx'")
                rx = _as_mesh_float(raw_rx, "defect.radius", positive=True)
                raw_ry = defect.get("ry")
                ry = rx if raw_ry is None else _as_mesh_float(raw_ry, "defect.ry", positive=True)
                if ry > rx:
                    inc = occ.addDisk(x_c, y_c, 0.0, ry, rx)
                    occ.rotate([(2, inc)], x_c, y_c, 0.0, 0.0, 0.0, 1.0, 0.5 * math.pi)
                else:
                    inc = occ.addDisk(x_c, y_c, 0.0, rx, ry)
                out, out_map = occ.fragment(plate_surfs, [(2, inc)])
                inc_tags_set = {t for d, t in out_map[1] if d == 2}
                inc_surfs = sorted(inc_tags_set)
                plate_surfs = [(d, t) for d, t in out if d == 2 and t not in inc_tags_set]
                defect_focus_pt = (x_c, y_c)
                defect_focus_r = max(rx, ry) * 2.5
            else:
                raise MeshError(
                    f"Unsupported plate defect type {dkind!r}; choose 'notch', 'hole', or 'inclusion'"
                )

        # Embed any zero-thickness crack segments before meshing
        crack_entries: list[tuple[str, tuple[float, float], tuple[float, float], str]] = []
        crack_lines: list[tuple[int, int]] = []
        for cspec in cracks:
            if cspec.endpoints is None:
                raise MeshError(f"Parametric crack '{cspec.name}' requires endpoints")
            (x0, y0), (x1, y1) = cspec.endpoints
            p0 = occ.addPoint(x0, y0, 0.0)
            p1 = occ.addPoint(x1, y1, 0.0)
            ltag = occ.addLine(p0, p1)
            crack_lines.append((1, ltag))
            crack_entries.append(
                (cspec.physical_group or cspec.name, (x0, y0), (x1, y1), cspec.open_tips)
            )
            defect_focus_pt = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
            defect_focus_r = max(defect_focus_r, math.hypot(x1 - x0, y1 - y0) * 1.5)

        if crack_lines:
            all_s = plate_surfs + [(2, t) for t in inc_surfs]
            out, out_map = occ.fragment(all_s, crack_lines)
            n_plate = len(plate_surfs)
            n_inclusions = len(inc_surfs)
            plate_surfs = [(d, t) for sub in out_map[:n_plate] for d, t in sub if d == 2]
            inc_surfs = [
                t for sub in out_map[n_plate : n_plate + n_inclusions] for d, t in sub if d == 2
            ]
            mapped_crack_curves = [
                [t for d, t in sub if d == 1] for sub in out_map[n_plate + n_inclusions :]
            ]
        else:
            mapped_crack_curves = []

        occ.synchronize()

        gmsh.model.addPhysicalGroup(2, [t for _, t in plate_surfs], name=solid_name)
        if inc_surfs:
            gmsh.model.addPhysicalGroup(2, inc_surfs, name=inclusion_name)

        # Tag outer plate boundaries (top, bottom, left, right)
        # Note: OpenCASCADE pads getBoundingBox by Precision::Confusion() (~1e-7 m),
        # so tolerance must safely exceed 1e-7 while staying tiny relative to plate size.
        tol = max(1e-5 * max(L, H), 1e-6)
        top_c, bot_c, left_c, right_c = [], [], [], []
        for _, ctag in gmsh.model.getEntities(1):
            xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(1, ctag)
            if abs(ymin - H) < tol and abs(ymax - H) < tol:
                top_c.append(ctag)
            elif abs(ymin) < tol and abs(ymax) < tol:
                bot_c.append(ctag)
            elif abs(xmin) < tol and abs(xmax) < tol:
                left_c.append(ctag)
            elif abs(xmin - L) < tol and abs(xmax - L) < tol:
                right_c.append(ctag)
        for bname, clist in (
            ("top", top_c),
            ("bottom", bot_c),
            ("left", left_c),
            ("right", right_c),
        ):
            if clist:
                gmsh.model.addPhysicalGroup(1, clist, name=bname)

        # Prepare crack physical groups and select genuinely exterior tips via topology
        # (including mouths on hole rims and notch walls, not just the outer rectangle).
        for (cname, _, _, _), ctags in zip(crack_entries, mapped_crack_curves, strict=True):
            gmsh.model.addPhysicalGroup(1, ctags, name=cname)
        crack_plugin_args = _prepare_imported_cracks(gmsh, cracks)

        # Sizing field: refined near defect/crack, uniform h_mesh elsewhere
        if defect_focus_pt is not None:
            f_ball = gmsh.model.mesh.field.add("Ball")
            gmsh.model.mesh.field.setNumber(f_ball, "VIn", h_def)
            gmsh.model.mesh.field.setNumber(f_ball, "VOut", h_mesh)
            gmsh.model.mesh.field.setNumber(f_ball, "XCenter", defect_focus_pt[0])
            gmsh.model.mesh.field.setNumber(f_ball, "YCenter", defect_focus_pt[1])
            gmsh.model.mesh.field.setNumber(f_ball, "Radius", defect_focus_r)
            gmsh.model.mesh.field.setNumber(f_ball, "Thickness", defect_focus_r)
            gmsh.model.mesh.field.setAsBackgroundMesh(f_ball)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            _configure_gmsh_meshing(gmsh, element_type=element_type, degree=degree)
        else:
            _configure_gmsh_meshing(gmsh, element_type=element_type, degree=degree, h_global=h_mesh)

        _generate_and_optimize_2d_mesh(gmsh, degree=degree)
        _apply_cracks_plugin(gmsh, crack_plugin_args)
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            source_description=(
                f"parametric:plate_with_defect(L={L:g},H={H:g},{element_type},p={degree})"
            ),
        )


def build_irregular_cavity_mesh(
    *,
    width: float = 1.0,
    height: float = 1.0,
    interface_amplitude: float = 0.08,
    h_mesh: float = 0.12,
    element_type: str = "quad",
    degree: int = 2,
    solid_name: str = "solid",
    fluid_name: str = "fluid",
    save_msh_path: str | os.PathLike[str] | None = None,
) -> UnstructuredMesh:
    """Build a closed 2D solid-fluid cavity separated by a curved sinusoidal interface.

    Ideal for testing curved interface coupling, Proposition 1 bounds, and exact
    energy conservation without absorbing sponges.
    """
    W, H = float(width), float(height)
    amp = float(interface_amplitude)
    y_mid = 0.5 * H
    n_pts = 9

    _validate_mesh_parameters(element_type, degree, width=W, height=H, h_mesh=h_mesh)
    if not math.isfinite(amp) or abs(amp) >= y_mid:
        raise MeshError("interface_amplitude must be finite and smaller in magnitude than height/2")
    with _gmsh_session(model_name="irregular_cavity") as gmsh:
        occ = gmsh.model.occ
        p_bl = occ.addPoint(0.0, 0.0, 0.0)
        p_br = occ.addPoint(W, 0.0, 0.0)
        p_tr = occ.addPoint(W, H, 0.0)
        p_tl = occ.addPoint(0.0, H, 0.0)

        xs = np.linspace(0.0, W, n_pts)
        ys = y_mid + amp * np.sin(2.0 * np.pi * xs / W)
        iface_pts = [occ.addPoint(float(x), float(y), 0.0) for x, y in zip(xs, ys, strict=True)]
        c_iface = occ.addSpline(iface_pts)

        c_bot = occ.addLine(p_bl, p_br)
        c_r_bot = occ.addLine(p_br, iface_pts[-1])
        c_l_bot = occ.addLine(iface_pts[0], p_bl)
        loop_solid = occ.addCurveLoop([c_bot, c_r_bot, -c_iface, c_l_bot])
        s_solid = occ.addPlaneSurface([loop_solid])

        c_r_top = occ.addLine(iface_pts[-1], p_tr)
        c_top = occ.addLine(p_tr, p_tl)
        c_l_top = occ.addLine(p_tl, iface_pts[0])
        loop_fluid = occ.addCurveLoop([c_iface, c_r_top, c_top, c_l_top])
        s_fluid = occ.addPlaneSurface([loop_fluid])

        occ.synchronize()
        gmsh.model.addPhysicalGroup(2, [s_solid], name=solid_name)
        gmsh.model.addPhysicalGroup(2, [s_fluid], name=fluid_name)
        gmsh.model.addPhysicalGroup(1, [c_bot], name="bottom")
        gmsh.model.addPhysicalGroup(1, [c_top], name="top")
        gmsh.model.addPhysicalGroup(1, [c_l_bot, c_l_top], name="left")
        gmsh.model.addPhysicalGroup(1, [c_r_bot, c_r_top], name="right")
        gmsh.model.addPhysicalGroup(1, [c_iface], name="interface")

        _configure_gmsh_meshing(gmsh, element_type=element_type, degree=degree, h_global=h_mesh)
        _generate_and_optimize_2d_mesh(gmsh, degree=degree)
        gmsh.model.mesh.renumberNodes()
        gmsh.model.mesh.renumberElements()
        _write_mesh(gmsh, save_msh_path)
        return _extract_from_gmsh_model(
            gmsh,
            source_description=f"parametric:irregular_cavity({element_type},p={degree})",
        )
