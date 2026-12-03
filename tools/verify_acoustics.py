#!/usr/bin/env python3
"""Reproducible numerical verification of the production acoustic FEM assembly.

Run in the DOLFINx environment, on one MPI rank. References are independent
continuum solutions in acoustic_reference.py. The legacy comparison uses the
existing regularized-elastic production assembly on the same mesh.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from acoustic_reference import (
    elastic_parameters,
    fluid_impedance_coefficients,
    fluid_loaded_plate_speed,
    fluid_solid_coefficients,
    scholte_speed,
)


def _require(condition: bool, message: str) -> None:
    """Enforce a verification gate even under ``python -O``."""
    if not condition:
        raise RuntimeError(f"Acoustic verification failed: {message}")


def benchmark_config(layers, nx, rows, length=1.0, degree=2):
    """Undamped structured mesh with rigid acoustic boundaries."""
    from wavesimfem.config import parse_and_resolve_config

    return parse_and_resolve_config(
        custom_cfg={
            "solver": {"type": "explicit", "device": "cpu", "duration": 0.001, "CFL": 0.7},
            "geometry": {"sensing_length": length - 2e-12, "absorb_length": 1e-12},
            "structure": {"mode": "N_layers", "layers": layers},
            "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
            "excitation": {
                "source_kind": "acoustic_normal_acceleration",
                "source_amplitude": 0.0,
                "source_boundary": "top",
                "f_center": 300.0,
                "source_x": 0.1 * length,
                "excitation_width": 0.1 * length,
            },
            "mesh": {"nx": nx, "ny_per_region": rows, "degree": degree, "max_frequency": 500.0},
            "sensors": {
                "n_sensors": 3,
                "sensor_offset": 0.1 * length,
                "sensor_pitch": 0.1 * length,
                "sensor_y": sum(layer["thickness"] for layer in layers)
                - 0.1 * layers[-1]["thickness"],
                "observable": "pressure",
                "region": layers[-1]["name"],
            },
            "postprocess": {"run_postprocess": False},
            "output": {"quick_plot": False, "usetex": False},
        }
    )


def fluid(name="water", thickness=1.0, rho=1000.0, c=1500.0):
    return {"name": name, "thickness": thickness, "material_model": "fluid", "rho": rho, "c": c}


def solid(name="solid", thickness=1.0):
    return {"name": name, "thickness": thickness, **elastic_parameters(2000, 2500, 1200)}


def csr(matrix):
    if matrix is None:
        return None
    if sp.issparse(matrix):
        return sp.csr_matrix(matrix)
    if matrix.getComm().getSize() != 1:
        raise ValueError("Verification matrix extraction requires one MPI rank")
    indptr, indices, data = matrix.getValuesCSR()
    return sp.csr_matrix((data.copy(), indices.copy(), indptr.copy()), shape=matrix.getSize())


def build(cfg):
    from wavesimfem.acoustics import build_acoustic_problem

    return build_acoustic_problem(cfg)


def operators(problem):
    op = problem.operators
    return {name: csr(getattr(op, name)) for name in ("Ms", "Ks", "Mp", "Kp", "C")}


def coupled_matrices(problem):
    op = operators(problem)
    ms, ks, mp, kp, c = (op[n] for n in ("Ms", "Ks", "Mp", "Kp", "C"))
    if ms is None or not ms.shape[0]:
        return kp, mp
    return (
        sp.bmat([[ks, c], [None, kp]], format="csr"),
        sp.bmat([[ms, None], [-c.T, mp]], format="csr"),
    )


def equilibrated_system(matrix):
    """Return row/column equilibrated CSC matrix and its diagonal scalings."""
    matrix = sp.csr_matrix(matrix)
    row_max = abs(matrix).max(axis=1).toarray().ravel()
    if np.any(row_max == 0):
        raise ValueError("Unconstrained zero equation in the reduced system")
    row = 1.0 / row_max
    scaled = sp.diags(row) @ matrix
    column_max = abs(scaled).max(axis=0).toarray().ravel()
    if np.any(column_max == 0):
        raise ValueError("Unconstrained zero unknown in the reduced system")
    column = 1.0 / column_max
    return (scaled @ sp.diags(column)).tocsc(), row, column


def dirichlet_solve(matrix, indices, values, *, return_diagnostics=False):
    """Solve prescribed-boundary systems after equilibration and iterative refinement.

    A raw mixed displacement/pressure matrix spans many orders of magnitude in
    SI units. Scaling changes neither its mathematical solution nor the FEM
    discretization, but avoids making LU roundoff the apparent spatial error.
    """
    matrix = sp.csr_matrix(matrix)
    indices = np.asarray(indices, dtype=int)
    free = np.setdiff1d(np.arange(matrix.shape[0]), indices)
    solution = np.zeros(matrix.shape[0], dtype=np.result_type(matrix.dtype, values))
    solution[indices] = values
    reduced = matrix[free][:, free]
    rhs = -(matrix[free][:, indices] @ values)
    scaled, row, col = equilibrated_system(reduced)
    scaled = scaled.astype(solution.dtype)
    lu = sla.splu(scaled)
    b = row * rhs
    y = lu.solve(b)
    for _ in range(3):
        y += lu.solve(b - scaled @ y)
    solution[free] = col * y
    residual = np.linalg.norm(scaled @ y - b) / max(np.linalg.norm(b), np.finfo(float).tiny)
    if not np.isfinite(residual) or residual > 1e-8:
        raise RuntimeError(f"Equilibrated solve residual {residual:.3g} exceeds tolerance")
    diagnostics = {"equilibrated_relative_residual": float(residual), "free_dofs": len(free)}
    return (solution, diagnostics) if return_diagnostics else solution


def relative_error(value, reference):
    return float(np.linalg.norm(value - reference) / np.linalg.norm(reference))


def cavity_check():
    """Consistent-mass Q1/Q2 cavity eigenfrequencies, including the zero mode."""
    results = []
    for degree in (1, 2):
        errors = []
        for n in (4, 8, 16):
            problem = build(benchmark_config([fluid()], n, [n], degree=degree))
            try:
                op = operators(problem)
                eigenvalues = la.eigvalsh(
                    op["Kp"].toarray(), op["Mp"].toarray(), subset_by_index=[0, 3]
                )
                exact = 1500 / 2
                measured = np.sqrt(eigenvalues[1]) / (2 * np.pi)
                error = abs(measured / exact - 1)
                errors.append(error)
                constant_residual = float(np.linalg.norm(op["Kp"] @ np.ones(op["Kp"].shape[0])))
                results.append(
                    {
                        "degree": degree,
                        "elements_per_side": n,
                        "frequency_hz": measured,
                        "relative_error": error,
                        "constant_mode_residual": constant_residual,
                        "pressure_dofs": op["Mp"].shape[0],
                    }
                )
            finally:
                problem.destroy()
        order = float(np.log(errors[-2] / errors[-1]) / np.log(2))
        _require(order > (1.8 if degree == 1 else 3.8), f"cavity Q{degree} order={order}")
        _require(
            errors[-1] < (0.002 if degree == 1 else 2e-6), f"cavity Q{degree} err={errors[-1]}"
        )
        results[-1]["observed_order"] = order
    return {"status": "pass", "reference": "f_10=c/(2L), rigid square cavity", "runs": results}


def fluid_fluid_check():
    layers = [fluid("lower", rho=1000, c=1500), fluid("upper", rho=650, c=2100)]
    problem = build(benchmark_config(layers, 3, [24, 24]))
    try:
        op = operators(problem)
        xy = problem.p_coords
        y = xy[:, 1] - 1
        omega = 2 * np.pi * 500
        reflection, transmission, er, et = fluid_impedance_coefficients(1000, 1500, 650, 2100)
        exact = np.where(
            y <= 0,
            np.exp(1j * omega / 1500 * y) + reflection * np.exp(-1j * omega / 1500 * y),
            transmission * np.exp(1j * omega / 2100 * y),
        )
        fixed = np.flatnonzero(np.isclose(np.abs(y), 1))
        solution = dirichlet_solve(op["Kp"] - omega**2 * op["Mp"], fixed, exact[fixed])
        lower = y < -0.05
        waves = np.column_stack(
            [np.exp(1j * omega / 1500 * y[lower]), np.exp(-1j * omega / 1500 * y[lower])]
        )
        incident, reflected = np.linalg.lstsq(waves, solution[lower], rcond=None)[0]
        r_measured = reflected / incident
        upper = y > 0.05
        transmitted = np.vdot(
            np.exp(1j * omega / 2100 * y[upper]), solution[upper]
        ) / np.count_nonzero(upper)
        t_measured = transmitted / incident
        velocity_jump = (1 - r_measured) / (1000 * 1500) - t_measured / (650 * 2100)
        energy_sum = abs(r_measured) ** 2 + 1000 * 1500 / (650 * 2100) * abs(t_measured) ** 2
        error = relative_error(solution, exact)
    finally:
        problem.destroy()
    _require(error < 2e-5, f"fluid-fluid pressure error={error}")
    _require(
        abs(r_measured - reflection) < 1e-5, f"reflection error={abs(r_measured - reflection)}"
    )
    _require(
        abs(t_measured - transmission) < 1e-5,
        f"transmission error={abs(t_measured - transmission)}",
    )
    _require(abs(velocity_jump) * 1000 * 1500 < 1e-5, f"velocity jump={abs(velocity_jump)}")
    _require(abs(energy_sum - 1) < 1e-5, f"energy sum={energy_sum}")
    return {
        "status": "pass",
        "reference": "two-fluid acoustic impedance and density-weighted flux",
        "reflection_reference": reflection,
        "reflection_measured_real": float(r_measured.real),
        "reflection_error": float(abs(r_measured - reflection)),
        "pressure_relative_error": error,
        "transmission_error": float(abs(t_measured - transmission)),
        "normal_velocity_jump_relative_to_incident": float(abs(velocity_jump) * 1000 * 1500),
        "measured_energy_sum": float(energy_sum),
        "reference_energy_sum": er + et,
    }


def temporal_check():
    """Advance a production cavity eigenvector; hold spatial error fixed."""
    from wavesimfem.acoustic_time import CoupledNewmark, CoupledRK4

    problem = build(benchmark_config([fluid()], 6, [6], degree=1))
    try:
        op = operators(problem)
        result = {}
        for name, integrator in (("explicit", CoupledRK4), ("implicit", CoupledNewmark)):
            mass = (
                sp.diags(
                    problem.operators.lumped_mp.array_r
                    if problem.operators.lumped_mp is not None
                    else np.asarray(op["Mp"].sum(axis=1)).ravel()
                )
                if name == "explicit"
                else op["Mp"]
            )
            eigenvalues, modes = la.eigh(op["Kp"].toarray(), mass.toarray(), subset_by_index=[1, 1])
            omega = np.sqrt(eigenvalues[0])
            mode = modes[:, 0] / np.max(abs(modes[:, 0]))
            end = 0.83 * 2 * np.pi / omega
            runs = []
            for count in (40, 80, 160):
                dt = end / count
                kwargs = {"initial": {"p": mode}}
                if name == "implicit":
                    kwargs["dt"] = dt
                solver = integrator(problem.operators, **kwargs)
                try:
                    for step in range(count):
                        solver.step(step * dt, dt)
                    value = np.concatenate([solver.p.array_r, solver.pdot.array_r / omega])
                    exact = np.concatenate(
                        [mode * np.cos(omega * end), -mode * np.sin(omega * end)]
                    )
                    error = relative_error(value, exact)
                    integral_error = relative_error(
                        solver.pressure_integral.array_r, mode * np.sin(omega * end) / omega
                    )
                finally:
                    solver.destroy()
                runs.append(
                    {
                        "steps": count,
                        "relative_state_error": error,
                        "pressure_time_integral_error": integral_error,
                    }
                )
            order = np.log(
                runs[-2]["relative_state_error"] / runs[-1]["relative_state_error"]
            ) / np.log(2)
            _require(order > (3.9 if name == "explicit" else 1.9), f"temporal {name} order={order}")
            result[name] = {"observed_order": float(order), "runs": runs}
    finally:
        problem.destroy()
    return {
        "status": "pass",
        "reference": "exact semidiscrete cavity mode; mass matches each integrator",
        **result,
    }


def boundary_check():
    """Pressure-release resonance, explicit prescribed-pressure L2/H1 convergence, and radiation."""
    import ufl
    from dolfinx import fem

    from wavesimfem.acoustic_time import CoupledRK4
    from wavesimfem.acoustics import AcousticSampler, acoustic_waveform
    from wavesimfem.config import parse_and_resolve_config

    release_lumped = []
    frequency = 0.0
    frequency_error = 0.0
    for n in (4, 8, 16):
        cfg = benchmark_config([fluid()], n, [n])
        cfg.update(acoustic_boundaries={"top": "pressure_release"}, source_boundary="bottom")
        problem = build(cfg)
        try:
            op = operators(problem)
            eigenvalue = la.eigvalsh(
                op["Kp"].toarray(), op["Mp"].toarray(), subset_by_index=[0, 0]
            )[0]
            lumped = sp.diags(problem.operators.lumped_mp.array_r).toarray()
            lumped_eig = la.eigvalsh(op["Kp"].toarray(), lumped, subset_by_index=[0, 0])[0]
            freq_c = float(np.sqrt(eigenvalue) / (2 * np.pi))
            freq_l = float(np.sqrt(lumped_eig) / (2 * np.pi))
            err_c = float(abs(freq_c / 375.0 - 1.0))
            err_l = float(abs(freq_l / 375.0 - 1.0))
            _require(
                not np.any(np.isclose(problem.p_coords[:, 1], 1)),
                "Pressure-release DOFs were not eliminated",
            )
            if n == 8:
                frequency, frequency_error = freq_c, err_c
                _require(frequency_error < 2e-6, f"pressure-release freq err={frequency_error}")
            release_lumped.append(
                {
                    "elements_per_side": n,
                    "consistent_frequency_hz": freq_c,
                    "consistent_relative_error": err_c,
                    "lumped_frequency_hz": freq_l,
                    "lumped_relative_error": err_l,
                }
            )
        finally:
            problem.destroy()
    lumped_order = float(
        np.log2(
            release_lumped[-2]["lumped_relative_error"]
            / release_lumped[-1]["lumped_relative_error"]
        )
    )
    _require(lumped_order > 3.9, f"lumped Q2 pressure-release order={lumped_order}")

    # Explicit prescribed-pressure + pressure-release continuous L2 and H1 convergence
    length, height, rho, speed, amplitude = 1.0, 0.1, 1000.0, 1500.0, 1000.0
    t_end = 1.35 * length / speed
    driven_convergence = {}
    for degree in (1, 2):
        runs = []
        for nx in (8, 16, 32, 64):
            raw = {
                "solver": {"type": "explicit", "device": "cpu", "CFL": 0.25, "duration": t_end},
                "geometry": {"sensing_length": length, "absorb_length": 0.0},
                "absorbing_boundaries": {"alpha": 0.0, "beta": 0.0},
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "water",
                        "thickness": height,
                        "rho": rho,
                        "c": speed,
                        "material_model": "fluid",
                    },
                },
                "acoustic_boundaries": {"right": "pressure_release"},
                "excitation": {
                    "source_kind": "acoustic_pressure",
                    "source_boundary": "left",
                    "source_region": "water",
                    "source_amplitude": amplitude,
                    "source_type": "tone_burst",
                    "n_cycles": 3,
                    "f_center": 600.0,
                },
                "mesh": {
                    "nx": nx,
                    "ny_per_region": [1],
                    "degree": degree,
                    "max_frequency": 1200.0,
                },
                "sensors": {
                    "observable": "pressure",
                    "n_sensors": 3,
                    "sensor_offset": 0.2,
                    "sensor_pitch": 0.2,
                },
                "postprocess": {"run_postprocess": False},
            }
            dcfg = parse_and_resolve_config(custom_cfg=raw)
            problem = build(dcfg)
            stepper = CoupledRK4(problem.operators, forcing=problem.forcing)
            sampler = AcousticSampler(problem)
            try:
                steps = max(200, int(np.ceil(t_end / (0.15 * stepper.stable_dt()))))
                dt = t_end / steps
                for i in range(steps):
                    stepper.step(i * dt, dt)
                sampler.update(stepper, t_end, 0.0)
                ref_space = fem.functionspace(problem.domain, ("Q", degree + 3))
                xref = ref_space.tabulate_dof_coordinates()[:, 0]
                p_exact = np.zeros_like(xref, dtype=float)
                for m in range(int(np.ceil(speed * t_end / (2.0 * length)) + 1)):
                    tp = t_end - (2.0 * m * length + xref) / speed
                    tm = t_end - (2.0 * (m + 1) * length - xref) / speed
                    gp = np.array([acoustic_waveform(float(val), dcfg)[0] for val in tp])
                    gm = np.array([acoustic_waveform(float(val), dcfg)[0] for val in tm])
                    p_exact += amplitude * (gp - gm)
                p_ref = fem.Function(ref_space)
                p_ref.x.array[:] = p_exact
                diff = sampler.pressure - p_ref
                dx_hi = ufl.Measure(
                    "dx", domain=problem.domain, metadata={"quadrature_degree": 2 * (degree + 3)}
                )
                l2_err = float(
                    np.sqrt(
                        fem.assemble_scalar(fem.form(ufl.inner(diff, diff) * dx_hi))
                        / fem.assemble_scalar(fem.form(ufl.inner(p_ref, p_ref) * dx_hi))
                    )
                )
                h1_err = float(
                    np.sqrt(
                        fem.assemble_scalar(
                            fem.form(ufl.inner(ufl.grad(diff), ufl.grad(diff)) * dx_hi)
                        )
                        / fem.assemble_scalar(
                            fem.form(ufl.inner(ufl.grad(p_ref), ufl.grad(p_ref)) * dx_hi)
                        )
                    )
                )
                runs.append(
                    {
                        "nx": nx,
                        "h": length / nx,
                        "l2_relative_error": l2_err,
                        "h1_relative_error": h1_err,
                    }
                )
            finally:
                sampler.destroy()
                stepper.destroy()
                problem.destroy()
        l2_order = float(np.log2(runs[-2]["l2_relative_error"] / runs[-1]["l2_relative_error"]))
        h1_order = float(np.log2(runs[-2]["h1_relative_error"] / runs[-1]["h1_relative_error"]))
        _require(l2_order > (1.9 if degree == 1 else 2.85), f"Q{degree} L2 order={l2_order}")
        _require(h1_order > (0.95 if degree == 1 else 1.9), f"Q{degree} H1 order={h1_order}")
        driven_convergence[f"Q{degree}"] = {
            "runs": runs,
            "l2_observed_order": l2_order,
            "h1_observed_order": h1_order,
        }

    cfg = benchmark_config([fluid()], 3, [24])
    cfg.update(acoustic_boundaries={"top": "radiation"}, source_boundary="bottom")
    problem = build(cfg)
    try:
        op = operators(problem)
        omega = 2 * np.pi * 400
        y = problem.p_coords[:, 1]
        exact = np.exp(1j * omega / 1500 * y)
        fixed = np.flatnonzero(np.isclose(y, 0))
        operator = op["Kp"] - omega**2 * op["Mp"] - 1j * omega * csr(problem.operators.Dp)
        solution = dirichlet_solve(operator, fixed, exact[fixed])
        waves = np.column_stack([exact, exact.conjugate()])
        outgoing, incoming = np.linalg.lstsq(waves, solution, rcond=None)[0]
        reflection = abs(incoming / outgoing)
        pressure_error = relative_error(solution, exact)
    finally:
        problem.destroy()
    _require(reflection < 1e-5, f"radiation reflection={reflection}")
    _require(pressure_error < 1e-5, f"radiation pressure error={pressure_error}")
    return {
        "status": "pass",
        "pressure_release": {
            "reference_frequency_hz": 375.0,
            "frequency_hz": float(frequency),
            "relative_error": float(frequency_error),
            "refinement": release_lumped,
            "lumped_q2_observed_order": lumped_order,
        },
        "explicit_prescribed_pressure_convergence": {
            "reference": "exact 1D image-method wavefield for prescribed left pressure and right pressure-release",
            "t_end_s": t_end,
            **driven_convergence,
        },
        "normal_radiation": {
            "frequency_hz": 400.0,
            "pressure_relative_error": pressure_error,
            "reflected_pressure_amplitude": float(reflection),
        },
        "limitation": "First-order radiation is exact in the continuum only at normal incidence; this test uses no sponge.",
    }


def incident_fields(coords, components, omega, angle):
    """One-Pa downward wave from y>1 onto solid y<1."""
    ref = fluid_solid_coefficients(1000, 1500, 2000, 2500, 1200, angle)
    x, y = coords[:, 0], coords[:, 1] - 1
    kx = omega / 1500 * np.sin(angle)
    qp = np.lib.scimath.sqrt((omega / 2500) ** 2 - kx**2)
    qs = np.lib.scimath.sqrt((omega / 1200) ** 2 - kx**2)
    qf = omega / 1500 * np.cos(angle)
    phase = np.exp(1j * kx * x)
    if components is None:
        return phase * (np.exp(-1j * qf * y) + ref["reflection"] * np.exp(1j * qf * y))
    vp = ref["velocity_p"] * np.exp(-1j * qp * y)
    vs = ref["velocity_s"] * np.exp(-1j * qs * y)
    vx = kx * 2500 / omega * vp + qs * 1200 / omega * vs
    vy = -qp * 2500 / omega * vp + kx * 1200 / omega * vs
    return 1j / omega * phase * np.where(components == 0, vx, vy)


def boundary_indices(coords, y_bottom, y_top):
    return np.flatnonzero(
        np.isclose(coords[:, 0], 0)
        | np.isclose(coords[:, 0], 1)
        | np.isclose(coords[:, 1], y_bottom)
        | np.isclose(coords[:, 1], y_top)
    )


def legacy_scattering(cfg, omega, angle, shear_reg=1e-8, acoustic_solution=None):
    """Existing vector-displacement approximation on the identical mesh."""
    from dolfinx import fem
    from dolfinx.fem.petsc import assemble_matrix

    from wavesimfem.config import parse_and_resolve_config
    from wavesimfem.solvers import build_problem

    cfg = copy.deepcopy(cfg)
    for region in cfg["layers"]:
        if region.get("material_model") == "fluid":
            region.update(fluid_formulation="regularized_elastic", fluid_shear_reg=shear_reg)
    cfg.update(
        source_kind="traction",
        source_amplitude=None,
        sensor_observable="displacement",
        sensor_region=None,
        source_region=None,
        source_boundary="auto",
        source_y=None,
    )
    problem = build_problem(parse_and_resolve_config(custom_cfg=cfg))
    mats = []
    for form in (
        problem.stiffness(problem.trial_fn, problem.test_fn),
        problem.mass(problem.trial_fn, problem.test_fn),
    ):
        matrix = assemble_matrix(fem.form(form))
        try:
            matrix.assemble()
            mats.append(csr(matrix))
        finally:
            matrix.destroy()
    coords = np.repeat(problem.V.tabulate_dof_coordinates(), 2, axis=0)
    components = np.tile([0, 1], len(coords) // 2)
    solid_values = incident_fields(coords, components, omega, angle)
    p = incident_fields(coords, None, omega, angle)
    y = coords[:, 1] - 1
    qf = omega / 1500 * np.cos(angle)
    kx = omega / 1500 * np.sin(angle)
    ref = fluid_solid_coefficients(1000, 1500, 2000, 2500, 1200, angle)
    dp_y = np.exp(1j * kx * coords[:, 0]) * (
        -1j * qf * np.exp(-1j * qf * y) + 1j * qf * ref["reflection"] * np.exp(1j * qf * y)
    )
    grad_p = np.where(components == 0, 1j * kx * p, dp_y)
    fluid_values = grad_p / (1000 * omega**2)
    reference = np.where(y <= 0, solid_values, fluid_values)
    fixed = boundary_indices(coords, 0, 2)
    values = dirichlet_solve(mats[0] - omega**2 * mats[1], fixed, reference[fixed])
    inside_solid = (y < -0.02) & (y > -0.95) & (coords[:, 0] > 0.05) & (coords[:, 0] < 0.95)
    result = {
        "solid_displacement_relative_error": relative_error(
            values[inside_solid], reference[inside_solid]
        ),
        "fluid_shear_reg": shear_reg,
        "comparison_dofs": int(np.count_nonzero(inside_solid)),
        "comparison_norm": "relative Euclidean norm on matched solid interior DOFs",
        "artificial_shear_wavelength_m": float(1500 * np.sqrt(shear_reg) * 2 * np.pi / omega),
    }
    if acoustic_solution is not None:
        xy, comp, solution = acoustic_solution
        # Compare the same Cartesian displacement components at the same solid
        # interior nodes, excluding the forced boundaries and interface.
        lookup = {
            (round(x, 12), round(y_val, 12), int(c)): value
            for (x, y_val, _), c, value in zip(xy, comp, solution, strict=True)
        }
        acoustic = np.asarray(
            [
                lookup[(round(x, 12), round(y_val, 12), int(c))]
                for (x, y_val, _), c in zip(
                    coords[inside_solid], components[inside_solid], strict=True
                )
            ]
        )
        result["acoustic_solid_displacement_relative_error_same_nodes"] = relative_error(
            acoustic, reference[inside_solid]
        )
        result["legacy_acoustic_relative_difference_same_nodes"] = relative_error(
            values[inside_solid], acoustic
        )
    return result


def fitted_scattering(problem, solution, omega, angle):
    """Extract plane-wave amplitudes from computed interior nodal fields.

    Interface balances and fluxes below are evaluated from these fitted wave
    amplitudes. They are not pointwise finite-element derivative estimates.
    """
    ns = len(problem.u_coords)
    x, y = problem.p_coords[:, 0], problem.p_coords[:, 1] - 1
    kx = omega / 1500 * np.sin(angle)
    qf = omega / 1500 * np.cos(angle)
    inside = (x > 0.05) & (x < 0.95) & (y > 0.05) & (y < 0.95)
    fluid_waves = np.column_stack(
        [np.exp(1j * kx * x - 1j * qf * y), np.exp(1j * kx * x + 1j * qf * y)]
    )
    incident, reflected = np.linalg.lstsq(fluid_waves[inside], solution[ns:][inside], rcond=None)[0]
    x, y = problem.u_coords[:, 0], problem.u_coords[:, 1] - 1
    comp = problem.u_components
    sx_p, sx_s = 2500 / 1500 * np.sin(angle), 1200 / 1500 * np.sin(angle)
    cz_p, cz_s = np.lib.scimath.sqrt(1 - sx_p**2), np.lib.scimath.sqrt(1 - sx_s**2)
    p_wave = np.where(comp == 0, sx_p, -cz_p) * np.exp(1j * kx * x - 1j * omega / 2500 * cz_p * y)
    s_wave = np.where(comp == 0, cz_s, sx_s) * np.exp(1j * kx * x - 1j * omega / 1200 * cz_s * y)
    inside = (x > 0.05) & (x < 0.95) & (y < -0.05) & (y > -0.95)
    vp, vs = (
        np.linalg.lstsq(
            1j / omega * np.column_stack([p_wave, s_wave])[inside],
            solution[:ns][inside],
            rcond=None,
        )[0]
        / incident
    )
    reflected /= incident
    mu, lam = 2000 * 1200**2, 2000 * (2500**2 - 2 * 1200**2)
    admittance = np.cos(angle) / (1000 * 1500)
    normal_jump = -cz_p * vp + sx_s * vs + admittance * (1 - reflected)
    normal_traction = (
        -(lam * sx_p**2 + (lam + 2 * mu) * cz_p**2) / 2500 * vp + 2 * mu * cz_s * sx_s / 1200 * vs
    )
    shear = 2 * mu * sx_p * cz_p / 2500 * vp + mu * (cz_s**2 - sx_s**2) / 1200 * vs
    slip = np.sin(angle) / (1000 * 1500) * (1 + reflected) - sx_p * vp - cz_s * vs
    energy_sum = (
        abs(reflected) ** 2
        + (2000 * 2500 * cz_p.real * abs(vp) ** 2 + 2000 * 1200 * cz_s.real * abs(vs) ** 2)
        / admittance
    )
    reference = fluid_solid_coefficients(1000, 1500, 2000, 2500, 1200, angle)
    return {
        "reflection_error": float(abs(reflected - reference["reflection"])),
        "p_velocity_amplitude_error_relative_to_incident": float(
            abs(vp - reference["velocity_p"]) / admittance
        ),
        "s_velocity_amplitude_error_relative_to_incident": float(
            abs(vs - reference["velocity_s"]) / admittance
        ),
        "normal_velocity_jump_relative_to_incident": float(abs(normal_jump) / admittance),
        "normal_traction_residual_pa_per_pa_incident": float(abs(normal_traction + 1 + reflected)),
        "tangential_traction_pa_per_pa_incident": float(abs(shear)),
        "tangential_slip_m_per_s_per_pa_incident": float(abs(slip)),
        "energy_sum": float(energy_sum),
    }


def scattering_check(angle=0.0, legacy=True):
    cfg = benchmark_config([solid(), fluid()], 16, [24, 24])
    problem = build(cfg)
    try:
        stiffness, mass = coupled_matrices(problem)
        omega = 2 * np.pi * 400
        u_exact = incident_fields(problem.u_coords, problem.u_components, omega, angle)
        p_exact = incident_fields(problem.p_coords, None, omega, angle)
        exact = np.concatenate([u_exact, p_exact])
        iu = boundary_indices(problem.u_coords, 0, 2)
        ip = boundary_indices(problem.p_coords, 0, 2) + len(u_exact)
        fixed = np.concatenate([iu, ip])
        solution, diagnostics = dirichlet_solve(
            stiffness - omega**2 * mass, fixed, exact[fixed], return_diagnostics=True
        )
        eu = relative_error(solution[: len(u_exact)], u_exact)
        ep = relative_error(solution[len(u_exact) :], p_exact)
        _require(eu < 1e-4, f"solid displacement error={eu}")
        _require(ep < 1e-4, f"pressure error={ep}")
        ref = fluid_solid_coefficients(1000, 1500, 2000, 2500, 1200, angle)
        fitted = fitted_scattering(problem, solution, omega, angle)
        for quantity in (
            "reflection_error",
            "p_velocity_amplitude_error_relative_to_incident",
            "s_velocity_amplitude_error_relative_to_incident",
            "normal_velocity_jump_relative_to_incident",
            "normal_traction_residual_pa_per_pa_incident",
            "tangential_traction_pa_per_pa_incident",
        ):
            _require(fitted[quantity] < 1e-4, f"{quantity}={fitted[quantity]}")
        _require(abs(fitted["energy_sum"] - 1) < 1e-4, f"energy_sum={fitted['energy_sum']}")
        if angle:
            _require(
                fitted["tangential_slip_m_per_s_per_pa_incident"] > 1e-8,
                f"tangential_slip={fitted['tangential_slip_m_per_s_per_pa_incident']}",
            )
        result = {
            "status": "pass",
            "reference": "independent fluid/P/S plane-wave boundary matching",
            "linear_solve": diagnostics,
            "field_error_norm": "relative Euclidean norm over all field DOFs including prescribed boundary",
            "angle_degrees": float(np.rad2deg(angle)),
            "solid_displacement_relative_error": eu,
            "pressure_relative_error": ep,
            "reference_reflection_real": float(ref["reflection"].real),
            "reference_energy_sum": ref["reflected_energy"] + ref["p_energy"] + ref["s_energy"],
            "reference_tangential_slip_m_per_s": float(abs(ref["tangential_slip"])),
            "fitted_fem_wave_amplitudes": fitted,
        }
        if legacy:
            result["legacy_sweep"] = [
                legacy_scattering(
                    cfg,
                    omega,
                    angle,
                    shear_reg,
                    (problem.u_coords, problem.u_components, solution[: len(u_exact)]),
                )
                for shear_reg in (1e-4, 1e-6, 1e-8)
            ]
            result["legacy"] = result["legacy_sweep"][-1]
            if angle == 0:
                _require(
                    result["legacy"]["solid_displacement_relative_error"] < 1e-4,
                    f"legacy error={result['legacy']['solid_displacement_relative_error']}",
                )
                _require(
                    result["legacy"]["legacy_acoustic_relative_difference_same_nodes"] < 1e-4,
                    f"legacy diff={result['legacy']['legacy_acoustic_relative_difference_same_nodes']}",
                )
    finally:
        problem.destroy()
    return result


def modal_speed(problem, reference, length, fixed_bottom=False, *, return_diagnostics=False):
    """Standing guided modes, with equilibrated shift-invert and residual checks.

    The reference centers the spectral search; the computed eigenpair still
    has to satisfy the unmodified coupled FEM equations. Record the pressure
    projection onto the intended first lateral harmonic to detect a wrong mode.
    """
    stiffness, mass = coupled_matrices(problem)
    uxy = problem.u_coords
    fixed = (np.isclose(uxy[:, 0], 0) | np.isclose(uxy[:, 0], length)) & (problem.u_components == 0)
    if fixed_bottom:
        fixed |= np.isclose(uxy[:, 1], np.min(uxy[:, 1]))
    free = np.setdiff1d(np.arange(stiffness.shape[0]), np.flatnonzero(fixed))
    k = np.pi / length
    # ARPACK assumes positive-definite M for a generalized solve, which this
    # raw u/p mass is not. Apply the equilibrated shift-invert operator instead.
    ks, ms = stiffness[free][:, free], mass[free][:, free]
    target = (reference * k) ** 2
    shift = 0.98 * target
    nuf = int(np.count_nonzero(free < len(problem.u_coords)))
    ks_block = ks[:nuf, :nuf] - shift * ms[:nuf, :nuf]
    kp_block = ks[nuf:, nuf:] - shift * ms[nuf:, nuf:]
    su = (
        1.0 / np.sqrt(np.asarray(abs(ks_block).max(axis=1).toarray()).ravel())
        if nuf
        else np.empty(0)
    )
    sp_scale = (
        np.sqrt(shift) / np.sqrt(np.asarray(abs(kp_block).max(axis=1).toarray()).ravel())
        if len(free) > nuf
        else np.empty(0)
    )
    row = np.concatenate([su, sp_scale / shift])
    col = np.concatenate([su, sp_scale])
    equilibrated = (sp.diags(row) @ (ks - shift * ms) @ sp.diags(col)).tocsc()
    scaled_ms = (sp.diags(row) @ ms @ sp.diags(col)).tocsr()
    factor = sla.splu(equilibrated)
    transform = sla.LinearOperator(
        ks.shape, matvec=lambda v: factor.solve(scaled_ms @ v), dtype=float
    )

    def lateral_projection_error(candidate):
        pressure = candidate[len(problem.u_coords) :]
        coords = problem.p_coords
        projected = np.zeros_like(pressure)
        for y_val in np.unique(np.round(coords[:, 1], 11)):
            sel = np.isclose(coords[:, 1], y_val, atol=1e-10, rtol=0)
            harmonic = np.cos(k * coords[sel, 0])
            projected[sel] = (
                harmonic * np.vdot(harmonic, pressure[sel]) / np.vdot(harmonic, harmonic)
            )
        return float(
            np.linalg.norm(pressure - projected)
            / max(np.linalg.norm(pressure), np.finfo(float).tiny)
        )

    for candidates in (6, 14):
        eig, vectors = sla.eigs(
            transform,
            k=candidates,
            which="LM",
            tol=1e-14,
            v0=np.random.default_rng(20261011).standard_normal(ks.shape[0]),
        )
        eigenvalues = shift + 1 / eig
        lateral_errors = []
        for j in range(len(eig)):
            candidate = np.zeros(stiffness.shape[0], dtype=complex)
            candidate[free] = col * vectors[:, j]
            lateral_errors.append(lateral_projection_error(candidate))
        acceptable = [
            j
            for j, value in enumerate(eigenvalues)
            if value.real > 0 and abs(value.imag) < 1e-7 * value.real and lateral_errors[j] < 0.05
        ]
        if acceptable:
            ix = min(acceptable, key=lambda j: abs(eigenvalues[j] - target))
            break
    else:
        raise RuntimeError(f"No first-lateral-harmonic mode among {candidates} candidates")
    frequency_squared = eigenvalues[ix]
    if frequency_squared.real <= 0 or abs(frequency_squared.imag) > 1e-7 * abs(
        frequency_squared.real
    ):
        raise RuntimeError(f"Selected guided eigenvalue is nonphysical: {frequency_squared}")
    speed = np.sqrt(frequency_squared.real) / k
    mode = np.zeros(stiffness.shape[0], dtype=complex)
    mode[free] = col * vectors[:, ix]
    v = mode[free]
    residual = row * (ks @ v - frequency_squared * (ms @ v))
    denominator = np.linalg.norm(row * (ks @ v)) + abs(frequency_squared) * np.linalg.norm(
        row * (ms @ v)
    )
    backward_error = float(np.linalg.norm(residual) / denominator)
    if backward_error > 1e-8:
        raise RuntimeError(f"Guided eigenpair backward error {backward_error:.3g}")
    diagnostics = {
        "scaled_eigenpair_backward_error": backward_error,
        "lateral_harmonic_shape_error": lateral_errors[ix],
        "reference_centered_search": True,
        "candidate_count": candidates,
        "selection": "nearest positive-real eigenpair to reference after first-lateral-harmonic filtering",
    }
    return (float(speed), mode, diagnostics) if return_diagnostics else (float(speed), mode)


def scholte_check():
    reference = scholte_speed(1000, 1500, 2000, 2500, 1200)
    results = []
    for nx, ny in ((8, 32), (12, 48)):
        problem = build(benchmark_config([solid(thickness=4), fluid(thickness=4)], nx, [ny, ny]))
        try:
            measured, mode, diagnostics = modal_speed(
                problem, reference, 1, fixed_bottom=True, return_diagnostics=True
            )
            error = abs(measured / reference - 1)
            p = mode[len(problem.u_coords) :]
            y = problem.p_coords[:, 1] - 4
            expected = np.cos(np.pi * problem.p_coords[:, 0]) * np.exp(
                -np.pi * np.sqrt(1 - (reference / 1500) ** 2) * y
            )
            amplitude = np.vdot(expected, p) / np.vdot(expected, expected)
            shape_error = relative_error(p, amplitude * expected)
            results.append(
                {
                    "nx": nx,
                    "rows_per_region": ny,
                    "phase_speed_m_per_s": measured,
                    "relative_error": error,
                    "pressure_decay_shape_error": shape_error,
                    "eigenpair": diagnostics,
                }
            )
        finally:
            problem.destroy()
    _require(results[-1]["relative_error"] < 2e-4, f"Scholte error={results[-1]['relative_error']}")
    _require(
        results[-1]["relative_error"] < results[0]["relative_error"],
        f"Scholte did not converge: {results[0]['relative_error']} -> {results[-1]['relative_error']}",
    )
    _require(
        results[-1]["pressure_decay_shape_error"] < 0.003,
        f"Scholte decay shape error={results[-1]['pressure_decay_shape_error']}",
    )
    return {
        "status": "pass",
        "reference": "Scholte secular equation and exponential fluid decay",
        "reference_speed_m_per_s": reference,
        "runs": results,
    }


def plate_check():
    results = []
    for length in (1.0, 0.65):
        k = np.pi / length
        reference = fluid_loaded_plate_speed(k, 0.2, 1000, 1500, 2000, 2500, 1200)
        problem = build(
            benchmark_config(
                [fluid("bottom", 3), solid(thickness=0.2), fluid("top", 3)],
                12,
                [42, 6, 42],
                length=length,
            )
        )
        try:
            measured, _, diagnostics = modal_speed(
                problem, reference, length, return_diagnostics=True
            )
            error = abs(measured / reference - 1)
            _require(error < 0.001, f"fluid-loaded plate error={error}")
            results.append(
                {
                    "wavenumber_rad_per_m": k,
                    "frequency_hz": measured * k / (2 * np.pi),
                    "reference_speed_m_per_s": reference,
                    "phase_speed_m_per_s": measured,
                    "relative_error": error,
                    "eigenpair": diagnostics,
                }
            )
        finally:
            problem.destroy()
    return {
        "status": "pass",
        "reference": "exact elastic state propagator with evanescent fluid halfspaces",
        "branch": "nonleaky flexural A0",
        "runs": results,
    }


CASES = {
    "cavity": cavity_check,
    "temporal": temporal_check,
    "boundaries": boundary_check,
    "fluid-fluid": fluid_fluid_check,
    "normal": scattering_check,
    "oblique": lambda: scattering_check(np.deg2rad(20)),
    "scholte": scholte_check,
    "plate": plate_check,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *CASES], default="all")
    parser.add_argument("--output", type=Path, help="Write the measured results to JSON")
    args = parser.parse_args()
    result = {}
    for name, run in CASES.items():
        if args.case in ("all", name):
            result[name] = run()
            print(json.dumps({name: result[name]}, indent=2), flush=True)
    if args.output:
        from wavesimfem.storage import atomic_output

        with atomic_output(args.output) as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
