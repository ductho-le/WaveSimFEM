"""Shared FP64 central-FD gradient oracle, CUDA determinism checker, and tiny model builders."""

from __future__ import annotations

import importlib.util
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import pytest

from wavesimfem.autograd import DifferentiableWaveSolver
from wavesimfem.config import parse_and_resolve_config
from wavesimfem.constitutive_3d import (
    bunge_zxz_rotation_matrix,
    isotropic_voigt_3d,
    matrix_to_voigt21,
    rotate_voigt_3d,
)
from wavesimfem.device import select_device
from wavesimfem.geometry_spec import parse_irregular_spec
from wavesimfem.materials import structure_from_config
from wavesimfem.matrix_free.unstructured_hex3d import (
    HEX_TENSOR_TO_GMSH,
    QUAD_TENSOR_TO_GMSH,
)
from wavesimfem.meshing import (
    MeshQualityReport,
    UnstructuredMesh,
    build_irregular_cavity_3d_mesh,
    build_irregular_cavity_mesh,
)
from wavesimfem.solvers import build_problem
from wavesimfem.unstructured_ops import build_unstructured_model
from wavesimfem.unstructured_ops_3d import build_unstructured_model_3d

torch = pytest.importorskip("torch")

HAS_CUDA: bool = bool(torch.cuda.is_available() and select_device("auto", log_func=None).is_gpu)
HAS_GMSH: bool = importlib.util.find_spec("gmsh") is not None

DEVICE_PARAMS: list[Any] = (
    ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)] if HAS_CUDA else ["cpu"]
)

VOIGT6_NAMES: tuple[str, ...] = ("C11", "C12", "C16", "C22", "C26", "C66")
VOIGT6_ZERO_IN_ISO_INDICES: tuple[int, ...] = (2, 4)

VOIGT21_NAMES: tuple[str, ...] = (
    "C11",
    "C12",
    "C13",
    "C14",
    "C15",
    "C16",
    "C22",
    "C23",
    "C24",
    "C25",
    "C26",
    "C33",
    "C34",
    "C35",
    "C36",
    "C44",
    "C45",
    "C46",
    "C55",
    "C56",
    "C66",
)
VOIGT21_ZERO_IN_ISO_INDICES: tuple[int, ...] = (3, 4, 5, 8, 9, 10, 12, 13, 14, 16, 17, 19)


# ---------------------------------------------------------------------------
# Constitutive Helpers (Fully Populated Triclinic 3D & Monoclinic 2D Tensors)
# ---------------------------------------------------------------------------
def triclinic_matrix_3d(
    e_scale: float = 8.0e9,
    angles: tuple[float, float, float] = (27.0, 19.0, 13.0),
) -> np.ndarray:
    """Return a strictly SPD 6x6 3D Voigt tensor with ALL 21 entries non-zero."""
    c_base = isotropic_voigt_3d(e_scale, 0.31)
    c_ortho = c_base.copy()
    c_ortho[0, 0] *= 1.45
    c_ortho[1, 1] *= 0.88
    c_ortho[2, 2] *= 1.18
    c_ortho[3, 3] *= 0.82
    c_ortho[4, 4] *= 1.16
    c_ortho[5, 5] *= 0.91
    c_ortho[0, 1] *= 1.12
    c_ortho[1, 0] = c_ortho[0, 1]
    c_ortho[0, 2] *= 0.86
    c_ortho[2, 0] = c_ortho[0, 2]
    c_ortho[1, 2] *= 1.07
    c_ortho[2, 1] = c_ortho[1, 2]
    c_rot = rotate_voigt_3d(c_ortho, bunge_zxz_rotation_matrix(*angles))
    c_rot = 0.5 * (c_rot + c_rot.T)
    v21 = matrix_to_voigt21(c_rot)
    assert np.min(np.abs(v21)) > 1e-4 * e_scale, "Expected all 21 triclinic Voigt entries non-zero"
    assert float(np.linalg.eigvalsh(c_rot)[0]) > 0.0
    return c_rot


def monoclinic_voigt6_2d(
    e_scale: float = 18.0e9,
    angle_deg: float = 23.0,
) -> list[float]:
    """Return a strictly SPD 6-entry 2D Voigt list [C11,C12,C16,C22,C26,C66], all non-zero."""
    c3 = isotropic_voigt_3d(e_scale, 0.30)
    c3[0, 0] *= 1.60
    c3[1, 1] *= 0.85
    c3[5, 5] *= 0.78
    theta = np.deg2rad(angle_deg)
    ca, sa = float(np.cos(theta)), float(np.sin(theta))
    # Rotate in-plane (x-y) around z axis
    rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    c_rot = rotate_voigt_3d(c3, rot)
    sub = c_rot[np.ix_([0, 1, 5], [0, 1, 5])]
    sub = 0.5 * (sub + sub.T)
    v6 = [
        float(sub[0, 0]),
        float(sub[0, 1]),
        float(sub[0, 2]),
        float(sub[1, 1]),
        float(sub[1, 2]),
        float(sub[2, 2]),
    ]
    assert min(abs(x) for x in v6) > 1e-4 * e_scale
    assert float(np.linalg.eigvalsh(sub)[0]) > 0.0
    return v6


def make_waveform(
    n_steps: int,
    *,
    amplitude: float = 1.0e5,
    two_d: bool = False,
    seed: int = 314,
) -> np.ndarray:
    """Return a smooth, strictly non-zero early-energy waveform of shape (n_steps,) or (n_steps, 4)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.25, 2.35, n_steps, dtype=np.float64)
    base = amplitude * (0.7 + 0.5 * np.sin(t) + 0.25 * np.cos(1.7 * t))
    if not two_d:
        return base + 0.15 * amplitude * rng.standard_normal(n_steps)
    stage_mod = np.array([1.0, 0.92, 1.08, 0.96], dtype=np.float64)
    return base[:, None] * stage_mod[None, :] + 0.12 * amplitude * rng.standard_normal((n_steps, 4))


# ---------------------------------------------------------------------------
# FP64 Central-FD Gradient Oracle & CUDA Determinism Verifier
# ---------------------------------------------------------------------------
def assert_central_fd_gradients(
    solver: DifferentiableWaveSolver,
    params: dict[str, np.ndarray | Sequence[float]],
    *,
    fixed_kwargs: dict[str, np.ndarray | Sequence[float]] | None = None,
    eps_rel: float = 2.0e-6,
    rtol: float = 1e-7,
    check_per_entry: bool | Iterable[str] = False,
    param_scales: dict[str, float] | None = None,
    entry_names: dict[str, Sequence[str]] | None = None,
    seed: int = 12345,
    label: str = "",
) -> dict[str, float]:
    """Verify PyTorch reverse-mode gradients against FP64 central FD (<= rtol) and non-zero."""
    t_dev = torch.device(f"cuda:{solver.device_id}") if solver.is_cuda else torch.device("cpu")
    fixed_t = {
        k: torch.as_tensor(np.asarray(v, dtype=np.float64), dtype=torch.float64, device=t_dev)
        for k, v in (fixed_kwargs or {}).items()
    }
    base_np = {k: np.array(v, dtype=np.float64, copy=True) for k, v in params.items()}

    with torch.no_grad():
        y_ref = solver(
            **{
                k: torch.as_tensor(v, dtype=torch.float64, device=t_dev) for k, v in base_np.items()
            },
            **fixed_t,
        )
    assert torch.isfinite(y_ref).all(), f"[{label}] Non-finite forward output"
    y_scale = float(torch.max(torch.abs(y_ref)).item())
    assert y_scale > 0.0, f"[{label}] Forward output is identically zero"

    rng = np.random.default_rng(seed)
    probe = torch.as_tensor(
        rng.standard_normal(tuple(y_ref.shape)), dtype=torch.float64, device=t_dev
    )

    def _loss(p_tensors: dict[str, Any]) -> Any:
        y = solver(**p_tensors, **fixed_t)
        yn = y / y_scale
        return torch.sum(probe * yn) + 0.5 * torch.sum(yn * yn)

    t_vars = {
        k: torch.tensor(v, dtype=torch.float64, device=t_dev, requires_grad=True)
        for k, v in base_np.items()
    }
    loss_val = _loss(t_vars)
    assert torch.isfinite(loss_val).all(), f"[{label}] Non-finite loss"
    loss_val.backward()

    per_entry_set: set[str]
    if isinstance(check_per_entry, bool):
        per_entry_set = set(params.keys()) if check_per_entry else set()
    else:
        per_entry_set = set(check_per_entry)

    max_errs: dict[str, float] = {}
    with torch.no_grad():
        for name, arr in base_np.items():
            grad_t = t_vars[name].grad
            assert grad_t is not None, f"[{label}:{name}] Gradient is None"
            assert grad_t.device == t_dev, f"[{label}:{name}] Wrong gradient device {grad_t.device}"
            assert grad_t.dtype == torch.float64, f"[{label}:{name}] Wrong dtype {grad_t.dtype}"
            g_ad = grad_t.detach().cpu().numpy().copy()
            assert np.all(np.isfinite(g_ad)), f"[{label}:{name}] Non-finite AD gradient"

            char_scale = (
                float(param_scales[name])
                if (param_scales is not None and name in param_scales)
                else max(float(np.max(np.abs(arr))), 1.0)
            )

            def _diff_at(
                step_h: float,
                _arr: np.ndarray,
                _name: str,
                _idx: tuple[int, ...],
            ) -> float:
                p_plus = _arr.copy()
                p_minus = _arr.copy()
                p_plus[_idx] += step_h
                p_minus[_idx] -= step_h
                kw_p = {
                    k: torch.as_tensor(
                        p_plus if k == _name else v, dtype=torch.float64, device=t_dev
                    )
                    for k, v in base_np.items()
                }
                kw_m = {
                    k: torch.as_tensor(
                        p_minus if k == _name else v, dtype=torch.float64, device=t_dev
                    )
                    for k, v in base_np.items()
                }
                yn_p = solver(**kw_p, **fixed_t) / y_scale
                yn_m = solver(**kw_m, **fixed_t) / y_scale
                return float(torch.sum((probe + 0.5 * (yn_p + yn_m)) * (yn_p - yn_m)).item())

            g_fd = np.zeros_like(arr)
            for idx in np.ndindex(arr.shape):
                base_scale = max(abs(float(arr[idx])), char_scale)
                h = eps_rel * base_scale
                d_val = _diff_at(h, arr, name, idx) / (2.0 * h)
                # For weakly coupled entries (e.g. distant cross-layer reflections or small
                # off-diagonal Voigt terms), refine with 4-point O(h^4) central FD using the
                # optimal step (eps_mach / |g_dimless|)^(1/5), clamped to <= 5e-3 so p +/- 2h
                # stays strictly inside the SPD / Proposition 1 stability box.
                dimless_g = abs(d_val) * base_scale
                if 0.0 < dimless_g < 5.0e-2:
                    h4_rel = min(5.0e-3, max(2.0e-4, (2.2e-16 / max(dimless_g, 1e-30)) ** 0.2))
                    h4 = h4_rel * base_scale
                    d1 = _diff_at(h4, arr, name, idx)
                    d2 = _diff_at(2.0 * h4, arr, name, idx)
                    d_val = (8.0 * d1 - d2) / (12.0 * h4)
                g_fd[idx] = d_val

            ad_norm = float(np.linalg.norm(g_ad))
            fd_norm = float(np.linalg.norm(g_fd))
            assert ad_norm > 0.0 and fd_norm > 0.0, (
                f"[{label}:{name}] Trivially zero gradient (||AD||={ad_norm:.3e}, ||FD||={fd_norm:.3e})"
            )
            vec_rel = float(np.linalg.norm(g_ad - g_fd) / max(fd_norm, ad_norm, 1e-30))
            assert vec_rel <= rtol, (
                f"[{label}:{name}] Vector FD rel_err={vec_rel:.3e} > {rtol:.3e}\n"
                f"  AD={g_ad}\n  FD={g_fd}"
            )
            worst_err = vec_rel

            if name in per_entry_set:
                flat_ad = g_ad.ravel()
                flat_fd = g_fd.ravel()
                names_seq = entry_names.get(name) if entry_names else None
                n_nonzero = 0
                for k_i in range(flat_ad.size):
                    a_i = float(flat_ad[k_i])
                    f_i = float(flat_fd[k_i])
                    e_lbl = (
                        f"{names_seq[k_i]}[{k_i}]"
                        if (names_seq is not None and k_i < len(names_seq))
                        else f"[{k_i}]"
                    )
                    # Final RK4 stage(s) are strictly non-causal for u/p/p_int (exact 0 == 0)
                    if (
                        name == "source_waveform"
                        and a_i == 0.0
                        and abs(f_i) <= 1e-13 * max(fd_norm, 1.0)
                    ):
                        continue
                    n_nonzero += 1
                    assert abs(a_i) > 0.0 and abs(f_i) > 0.0, (
                        f"[{label}:{name}{e_lbl}] Trivially zero entry gradient "
                        f"(AD={a_i:.3e}, FD={f_i:.3e})"
                    )
                    entry_floor = (1e-4 * fd_norm) if name == "source_waveform" else 0.0
                    e_rel = abs(a_i - f_i) / max(abs(f_i), abs(a_i), entry_floor, 1e-30)
                    assert e_rel <= rtol, (
                        f"[{label}:{name}{e_lbl}] Per-entry FD rel_err={e_rel:.3e} > {rtol:.3e} "
                        f"(AD={a_i:.12e}, FD={f_i:.12e})"
                    )
                    worst_err = max(worst_err, e_rel)
                if name == "source_waveform":
                    assert n_nonzero >= max(1, flat_ad.size // 2), (
                        f"[{label}:{name}] Too few non-zero causal entries ({n_nonzero}/{flat_ad.size})"
                    )

            max_errs[name] = worst_err
    return max_errs


def assert_cuda_gradcheck_deterministic(
    solver: DifferentiableWaveSolver,
    param_specs: Sequence[tuple[str, np.ndarray | Sequence[float], float]],
    *,
    fixed_kwargs: dict[str, np.ndarray | Sequence[float]] | None = None,
    eps: float = 1e-6,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    label: str = "",
) -> None:
    """Run ``torch.autograd.gradcheck(..., nondet_tol=0.0)`` on CUDA with O(1) normalized inputs."""
    assert solver.is_cuda, f"[{label}] Expected CUDA solver"
    t_dev = torch.device(f"cuda:{solver.device_id}")
    fixed_t = {
        k: torch.as_tensor(np.asarray(v, dtype=np.float64), dtype=torch.float64, device=t_dev)
        for k, v in (fixed_kwargs or {}).items()
    }
    norm_inputs = []
    kw_names = []
    scales = []
    with torch.no_grad():
        init_kw: dict[str, Any] = {}
        for kw_name, val, sc in param_specs:
            arr = np.asarray(val, dtype=np.float64)
            t_norm = torch.tensor(arr / sc, dtype=torch.float64, device=t_dev, requires_grad=True)
            norm_inputs.append(t_norm)
            kw_names.append(kw_name)
            scales.append(float(sc))
            init_kw[kw_name] = t_norm.detach() * float(sc)
        y_ref = solver(**init_kw, **fixed_t)
    y_scale = float(torch.max(torch.abs(y_ref)).item())
    assert y_scale > 0.0, f"[{label}] Forward output is zero on CUDA"

    def _fn(*xs: Any) -> Any:
        kw = {nm: x * sc for nm, x, sc in zip(kw_names, xs, scales, strict=True)}
        return solver(**kw, **fixed_t) / y_scale

    # Verify non-zero gradients before gradcheck
    probe_xs = [x.detach().clone().requires_grad_(True) for x in norm_inputs]
    y_probe = _fn(*probe_xs)
    rng = np.random.default_rng(777)
    w = torch.as_tensor(
        rng.standard_normal(tuple(y_probe.shape)), dtype=torch.float64, device=t_dev
    )
    torch.sum(y_probe * w).backward()
    for nm, x in zip(kw_names, probe_xs, strict=True):
        assert x.grad is not None and float(torch.linalg.norm(x.grad).item()) > 0.0, (
            f"[{label}:{nm}] Zero CUDA gradient before gradcheck"
        )

    assert torch.autograd.gradcheck(
        _fn,
        tuple(norm_inputs),
        eps=eps,
        rtol=rtol,
        atol=atol,
        nondet_tol=0.0,
        fast_mode=False,
    ), f"[{label}] CUDA deterministic gradcheck failed"


# ---------------------------------------------------------------------------
# Tiny Multi-Region & Multi-Sensor Model Builders (CPU & Tiny-VRAM GPU Safe)
# ---------------------------------------------------------------------------
def build_2d_multiregion_model(
    *,
    observable: str = "pressure",
    degree: int = 1,
    anisotropic: bool = True,
    visco: bool = True,
    sponge: bool = True,
    nx: int = 5,
) -> Any:
    """Build a tiny 2D 4-layer coupled model: [water_bot, ply0, ply1, oil_top]."""
    c_mono_0 = monoclinic_voigt6_2d(18.0e9, 23.0)
    c_mono_1 = monoclinic_voigt6_2d(24.0e9, -17.0)
    cv_0 = [420.0, 120.0, 22.0, 340.0, -16.0, 110.0]
    cv_1 = [360.0, 105.0, -15.0, 300.0, 14.0, 95.0]

    if anisotropic:
        ply0: dict[str, Any] = {
            "name": "ply0",
            "thickness": 1.2e-3,
            "material_model": "viscoelastic" if visco else "anisotropic",
            "rho": 1600.0,
            "C": c_mono_0,
        }
        ply1: dict[str, Any] = {
            "name": "ply1",
            "thickness": 1.2e-3,
            "material_model": "viscoelastic" if visco else "anisotropic",
            "rho": 2300.0,
            "C": c_mono_1,
        }
    else:
        ply0 = {
            "name": "ply0",
            "thickness": 1.2e-3,
            "material_model": "viscoelastic" if visco else "isotropic",
            "rho": 1600.0,
            **(
                {"C": [26.0e9, 10.5e9, 0.0, 26.0e9, 0.0, 7.75e9]}
                if visco
                else {"E": 20.0e9, "nu": 0.30}
            ),
        }
        ply1 = {
            "name": "ply1",
            "thickness": 1.2e-3,
            "material_model": "viscoelastic" if visco else "isotropic",
            "rho": 2300.0,
            **(
                {"C": [34.0e9, 14.0e9, 0.0, 34.0e9, 0.0, 10.0e9]}
                if visco
                else {"E": 26.0e9, "nu": 0.31}
            ),
        }
    if visco:
        ply0["Cv"] = cv_0
        ply1["Cv"] = cv_1

    is_fluid_obs = observable in ("pressure", "particle_velocity")
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "sensing_length": 0.010,
                "absorb_length": 0.004 if sponge else 0.0,
            },
            "structure": {
                "mode": "N_layers",
                "layers": [
                    {
                        "name": "water_bot",
                        "thickness": 2.0e-3,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1480.0,
                    },
                    ply0,
                    ply1,
                    {
                        "name": "oil_top",
                        "thickness": 2.0e-3,
                        "material_model": "fluid",
                        "rho": 860.0,
                        "c_fluid": 1340.0,
                    },
                ],
            },
            "mesh": {"nx": nx, "ny_per_region": [1, 1, 1, 1], "degree": degree},
            "acoustic_boundaries": {
                "top": "radiation",
                "bottom": "radiation",
                "left": "radiation",
                "right": "rigid",
            },
            "absorbing_boundaries": (
                {"alpha": 1.2e5, "beta": 3.0e-10} if sponge else {"alpha": 0.0, "beta": 0.0}
            ),
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 450.0e3,
                "traction_max": 1.0e5,
                "source_boundary": "left",
                "source_fx": 0.45,
                "source_fy": 1.0,
            },
            "sensors": {
                "observable": observable,
                "region": "oil_top" if is_fluid_obs else "ply1",
                "sensor_y": 5.4e-3 if is_fluid_obs else 3.8e-3,
                "n_sensors": 2,
                "sensor_offset": 0.001,
                "sensor_pitch": 0.0025,
            },
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1.0e-6, "engine": "csr"},
            "postprocess": {"run_postprocess": False},
        }
    )
    return build_problem(cfg)


def build_3d_multiregion_model(
    *,
    observable: str = "displacement",
    degree: int = 1,
    anisotropic: bool = True,
    visco: bool = True,
    sponge: bool = True,
    nx: int = 2,
    nz: int = 2,
    two_regions_each: bool = True,
) -> Any:
    """Build a tiny 3D structured coupled model with multi-sensor spanning regions.

    When ``two_regions_each=True`` (default): 4 layers [water_bot, ply0, ply1, oil_top]
    with 2 sensors placed in BOTH solid layers (displacement/velocity) or BOTH fluid
    layers (pressure/particle_velocity).
    When ``two_regions_each=False``: 2 layers [ply0, water_top] for fast high-order sweeps.
    """
    c0 = (
        triclinic_matrix_3d(8.0e9, (27.0, 19.0, 13.0))
        if anisotropic
        else isotropic_voigt_3d(8.0e9, 0.31)
    )
    c1 = (
        triclinic_matrix_3d(11.0e9, (34.0, 22.0, 17.0))
        if anisotropic
        else isotropic_voigt_3d(11.0e9, 0.29)
    )
    cv0 = isotropic_voigt_3d(420.0, 0.30).tolist()
    cv1 = isotropic_voigt_3d(340.0, 0.28).tolist()

    def _solid_layer(
        name: str,
        th: float,
        rho: float,
        c_mat: np.ndarray,
        cv: list[Any],
        e_val: float,
        nu_val: float,
    ) -> dict[str, Any]:
        if anisotropic:
            d: dict[str, Any] = {
                "name": name,
                "thickness": th,
                "rho": rho,
                "material_model": "viscoelastic" if visco else "anisotropic",
                "C": c_mat.tolist(),
            }
        else:
            d = {
                "name": name,
                "thickness": th,
                "rho": rho,
                "material_model": "viscoelastic" if visco else "isotropic",
            }
            if visco:
                d["C"] = c_mat.tolist()
            else:
                d["E"] = e_val
                d["nu"] = nu_val
        if visco:
            d["Cv"] = cv
        return d

    is_fluid_obs = observable in ("pressure", "particle_velocity")
    if two_regions_each:
        layers = [
            {
                "name": "water_bot",
                "thickness": 2.0e-3,
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1480.0,
            },
            _solid_layer("ply0", 1.5e-3, 1500.0, c0, cv0, 8.0e9, 0.31),
            _solid_layer("ply1", 1.5e-3, 2100.0, c1, cv1, 11.0e9, 0.29),
            {
                "name": "oil_top",
                "thickness": 2.0e-3,
                "material_model": "fluid",
                "rho": 860.0,
                "c_fluid": 1340.0,
            },
        ]
        ny_per_region = [1, 1, 1, 1]
        # Asymmetric points spanning BOTH solid layers or BOTH fluid layers (near interfaces)
        if is_fluid_obs:
            sensor_points = [[0.0024, 0.0016, 0.0029], [0.0056, 0.0054, 0.0061]]
        else:
            sensor_points = [[0.0024, 0.0023, 0.0029], [0.0056, 0.0047, 0.0061]]
        src_boundary = "left"
        src_x = 0.0
    else:
        layers = [
            _solid_layer("ply0", 2.0e-3, 1500.0, c0, cv0, 8.0e9, 0.31),
            {
                "name": "water_top",
                "thickness": 2.0e-3,
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1480.0,
            },
        ]
        ny_per_region = [1, 1]
        if is_fluid_obs:
            sensor_points = [[0.0024, 0.0024, 0.0029], [0.0056, 0.0027, 0.0061]]
        else:
            sensor_points = [[0.0024, 0.0016, 0.0029], [0.0056, 0.0018, 0.0061]]
        src_boundary = "left"
        src_x = 0.0

    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {
                "dimension": 3,
                "sensing_length": 0.006,
                "absorb_length": 0.002 if sponge else 0.0,
                "sensing_width": 0.006,
                "absorb_width": 0.002 if sponge else 0.0,
            },
            "structure": {"mode": "N_layers", "layers": layers},
            "solid_boundaries": {"right": "fixed"},
            "acoustic_boundaries": (
                {
                    "top": "radiation",
                    "bottom": "radiation",
                    "right": "radiation",
                    "front": "radiation",
                }
                if two_regions_each
                else {
                    "top": "radiation",
                    "right": "radiation",
                    "front": "radiation",
                }
            ),
            "mesh": {
                "degree": degree,
                "quadrature": "gll",
                "nx": nx,
                "nz": nz,
                "ny_per_region": ny_per_region,
            },
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 450.0e3,
                "traction_max": 1.0e5,
                "source_x": src_x,
                "source_z": 0.0039,
                "excitation_width": 0.0035,
                "source_fx": 0.37,
                "source_fy": 1.0,
                "source_fz": -0.53,
                "source_boundary": src_boundary,
            },
            "sensors": {
                "observable": observable,
                "points": sensor_points,
            },
            "absorbing_boundaries": (
                {"alpha": 1.5e4, "beta": 3.0e-9} if sponge else {"alpha": 0.0, "beta": 0.0}
            ),
            "solver": {"type": "explicit", "integrator": "rk4", "CFL": 0.5, "duration": 1.0e-6},
            "postprocess": {"run_postprocess": False},
        }
    )
    return build_problem(cfg)


# ---------------------------------------------------------------------------
# Unstructured 2D (Tri7 / Quad9) & 3D (Tet4 / Tet15 / Hex8 / Hex27) Builders
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)
def _cached_2d_cavity_mesh(element_type: str) -> UnstructuredMesh:
    return build_irregular_cavity_mesh(
        width=0.010,
        height=0.008,
        interface_amplitude=0.0005,
        h_mesh=0.0035,
        element_type=element_type,
        degree=2,
    )


def build_2d_unstructured_model(
    *,
    element_type: str = "triangle",
    observable: str = "pressure",
    anisotropic: bool = True,
    visco: bool = True,
    sponge: bool = True,
) -> Any:
    """Build a curved 2D Tri7 or Quad9 coupled unstructured model."""
    mesh = _cached_2d_cavity_mesh(element_type)
    lumping = "cjt" if element_type == "triangle" else "gll"
    c_mono = monoclinic_voigt6_2d(18.0e9, 23.0)
    solid_reg: dict[str, Any] = {
        "name": "solid",
        "physical_tag": mesh.physical_tag("solid", dim=2),
        "rho": 1600.0,
        "material_model": (
            ("viscoelastic" if visco else "anisotropic")
            if anisotropic
            else ("viscoelastic" if visco else "isotropic")
        ),
    }
    if anisotropic:
        solid_reg["C"] = c_mono
    elif visco:
        solid_reg["C"] = [26.0e9, 10.5e9, 0.0, 26.0e9, 0.0, 7.75e9]
    else:
        solid_reg["E"] = 20.0e9
        solid_reg["nu"] = 0.30
    if visco:
        solid_reg["Cv"] = [420.0, 120.0, 18.0, 340.0, -14.0, 110.0]

    is_fluid_obs = observable in ("pressure", "particle_velocity")
    pts = (
        [[0.0028, 0.0048], [0.0064, 0.0050]]
        if is_fluid_obs
        else [[0.0028, 0.0032], [0.0064, 0.0030]]
    )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 2},
            "mesh": {
                "source": "msh",
                "file": "synthetic_2d.msh",
                "element_type": element_type,
                "degree": 2,
                "lumping": lumping,
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    solid_reg,
                    {
                        "name": "fluid",
                        "physical_tag": mesh.physical_tag("fluid", dim=2),
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1480.0,
                    },
                ],
            },
            "acoustic_boundaries": {"top": "radiation"},
            "absorbing_boundaries": (
                {
                    "type": "box",
                    "box": {
                        "x_min": 0.0025,
                        "x_max": 0.0075,
                        "y_min": 0.0,
                        "y_max": 0.008,
                        "left": 0.0025,
                        "right": 0.0025,
                    },
                    "alpha": 1.0e5,
                    "beta": 3.0e-10,
                }
                if sponge
                else {"type": "none", "alpha": 0.0, "beta": 0.0}
            ),
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e5,
                "source_boundary": "left",
                "source_fx": 0.45,
                "source_fy": 1.0,
            },
            "sensors": {"observable": observable, "points": pts},
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1.0e-6, "engine": "csr"},
            "postprocess": {"run_postprocess": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    return build_unstructured_model(cfg, summary, spec, mesh)


def build_warped_quad9_multiregion_mesh() -> UnstructuredMesh:
    """Build a pure-NumPy curved 2D Quad9 4-layer mesh [water_bot, ply0, ply1, oil_top]."""
    p = 2
    p1 = 3
    nx = 3
    ny_per = [1, 1, 1, 1]
    thicknesses = [2.0e-3, 1.5e-3, 1.5e-3, 2.0e-3]
    names = ["water_bot", "ply0", "ply1", "oil_top"]
    lx = 9.0e-3
    ny_tot = sum(ny_per)
    Nx = nx * p + 1
    Ny = ny_tot * p + 1
    x_1d = np.linspace(0.0, lx, Nx, dtype=np.float64)
    y_parts = []
    y_cur = 0.0
    for r_i, (ny_r, th_r) in enumerate(zip(ny_per, thicknesses, strict=True)):
        seg = np.linspace(y_cur, y_cur + th_r, ny_r * p + 1, dtype=np.float64)
        y_parts.append(seg if r_i == 0 else seg[1:])
        y_cur += th_r
    y_1d = np.concatenate(y_parts)
    ly = float(y_cur)
    yy, xx = np.meshgrid(y_1d, x_1d, indexing="ij")
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    # Smooth interior warp
    u = pts[:, 0] / lx
    v = pts[:, 1] / ly
    pts[:, 1] += 0.04 * ly * np.sin(np.pi * u) * np.sin(np.pi * v)

    grid = np.arange(Nx * Ny, dtype=np.int64).reshape(Ny, Nx)
    q_t2g = np.asarray(QUAD_TENSOR_TO_GMSH[p], dtype=np.int64)
    q_g2t = np.argsort(q_t2g)
    cells_l = []
    tags_l = []
    ey_off = 0
    for r_i, ny_r in enumerate(ny_per):
        for ey_l in range(ny_r):
            y0 = (ey_off + ey_l) * p
            for ex in range(nx):
                x0 = ex * p
                patch = grid[y0 : y0 + p1, x0 : x0 + p1].ravel()
                cells_l.append(patch[q_g2t])
                tags_l.append(r_i + 1)
        ey_off += ny_r

    # Quadratic line3 boundary facets: [end0, end1, mid]
    facets_l = []
    ftags_l = []
    ftag_map = {"bottom": 101, "top": 102, "left": 103, "right": 104}
    for ex in range(nx):
        x0 = ex * p
        facets_l.append([grid[0, x0], grid[0, x0 + 2], grid[0, x0 + 1]])
        ftags_l.append(ftag_map["bottom"])
        facets_l.append([grid[Ny - 1, x0], grid[Ny - 1, x0 + 2], grid[Ny - 1, x0 + 1]])
        ftags_l.append(ftag_map["top"])
    for ey in range(ny_tot):
        y0 = ey * p
        facets_l.append([grid[y0, 0], grid[y0 + 2, 0], grid[y0 + 1, 0]])
        ftags_l.append(ftag_map["left"])
        facets_l.append([grid[y0, Nx - 1], grid[y0 + 2, Nx - 1], grid[y0 + 1, Nx - 1]])
        ftags_l.append(ftag_map["right"])

    phys: dict[str, tuple[int, int]] = {}
    phys_by_dim: dict[tuple[int, str], int] = {}
    for r_i, rname in enumerate(names):
        phys[rname] = (2, r_i + 1)
        phys_by_dim[(2, rname)] = r_i + 1
    for fn, ft in ftag_map.items():
        phys[fn] = (1, ft)
        phys_by_dim[(1, fn)] = ft

    qual = MeshQualityReport(
        cell_type="quad9",
        degree=2,
        n_nodes=len(pts),
        n_cells=len(cells_l),
        n_facets=len(facets_l),
        h_min=1.5e-3,
        h_max=3.0e-3,
        min_jacobian=1.0,
        bbox=(
            float(pts[:, 0].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].min()),
            float(pts[:, 1].max()),
        ),
        physical_groups=phys,
        dim=2,
    )
    return UnstructuredMesh(
        nodes=pts,
        cell_type="quad9",
        degree=2,
        cells=np.asarray(cells_l, dtype=np.int64),
        cell_tags=np.asarray(tags_l, dtype=np.int32),
        facets=np.asarray(facets_l, dtype=np.int64),
        facet_tags=np.asarray(ftags_l, dtype=np.int32),
        physical_groups=phys,
        quality=qual,
        source_description="synthetic_warped_quad9_4layer",
        physical_groups_by_dim=phys_by_dim,
        dim=2,
        facet_type="line3",
    )


def build_2d_warped_quad9_multiregion_model(*, observable: str = "particle_velocity") -> Any:
    """Build a curved 2D Quad9 4-region coupled model with sensors spanning BOTH regions."""
    mesh = build_warped_quad9_multiregion_mesh()
    is_fluid_obs = observable in ("pressure", "particle_velocity")
    pts = (
        [[0.0032, 0.0010], [0.0061, 0.0060]]
        if is_fluid_obs
        else [[0.0032, 0.0027], [0.0061, 0.0043]]
    )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 2},
            "mesh": {
                "source": "msh",
                "file": "synthetic_quad9_mr.msh",
                "element_type": "quad",
                "degree": 2,
                "lumping": "gll",
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    {
                        "name": "water_bot",
                        "physical_tag": 1,
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1480.0,
                    },
                    {
                        "name": "ply0",
                        "physical_tag": 2,
                        "material_model": "viscoelastic",
                        "rho": 1600.0,
                        "C": monoclinic_voigt6_2d(18.0e9, 23.0),
                        "Cv": [420.0, 120.0, 18.0, 340.0, -14.0, 110.0],
                    },
                    {
                        "name": "ply1",
                        "physical_tag": 3,
                        "material_model": "viscoelastic",
                        "rho": 2300.0,
                        "C": monoclinic_voigt6_2d(24.0e9, -17.0),
                        "Cv": [340.0, 100.0, -12.0, 290.0, 11.0, 92.0],
                    },
                    {
                        "name": "oil_top",
                        "physical_tag": 4,
                        "material_model": "fluid",
                        "rho": 860.0,
                        "c_fluid": 1340.0,
                    },
                ],
            },
            "acoustic_boundaries": {"bottom": "radiation", "top": "radiation"},
            "absorbing_boundaries": {
                "type": "box",
                "box": {
                    "x_min": 0.0,
                    "x_max": 0.0065,
                    "y_min": 0.0,
                    "y_max": 0.007,
                    "right": 0.0025,
                },
                "alpha": 1.0e5,
                "beta": 3.0e-10,
            },
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e5,
                "source_boundary": "left",
                "source_fx": 0.45,
                "source_fy": 1.0,
            },
            "sensors": {"observable": observable, "points": pts},
            "solver": {"type": "explicit", "CFL": 0.5, "duration": 1.0e-6, "engine": "csr"},
            "postprocess": {"run_postprocess": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    return build_unstructured_model(cfg, summary, spec, mesh)


@lru_cache(maxsize=8)
def _cached_3d_tet_cavity_mesh(degree: int) -> UnstructuredMesh:
    return build_irregular_cavity_3d_mesh(
        width=0.008,
        height=0.008,
        depth=0.008,
        interface_amplitude=0.0004 if degree == 2 else 0.0,
        h_mesh=0.0062 if degree == 2 else 0.0050,
        element_type="tet",
        degree=degree,
    )


def build_3d_tet_model(
    *,
    degree: int = 1,
    observable: str = "pressure",
    anisotropic: bool = True,
    visco: bool = True,
    sponge: bool = True,
) -> Any:
    """Build a tiny 3D Tet4 (degree=1) or Tet15 (degree=2) coupled unstructured CSR model."""
    mesh = _cached_3d_tet_cavity_mesh(degree)
    lumping = "cjt" if degree == 2 else "row_sum"
    c_mat = (
        triclinic_matrix_3d(8.0e9, (27.0, 19.0, 13.0))
        if anisotropic
        else isotropic_voigt_3d(8.0e9, 0.31)
    )
    solid_reg: dict[str, Any] = {
        "name": "solid",
        "physical_tag": mesh.physical_tag("solid", dim=3),
        "rho": 1500.0,
        "material_model": (
            ("viscoelastic" if visco else "anisotropic")
            if anisotropic
            else ("viscoelastic" if visco else "isotropic")
        ),
    }
    if anisotropic or visco:
        solid_reg["C"] = c_mat.tolist()
    else:
        solid_reg["E"] = 8.0e9
        solid_reg["nu"] = 0.31
    if visco:
        solid_reg["Cv"] = isotropic_voigt_3d(400.0, 0.30).tolist()

    is_fluid_obs = observable in ("pressure", "particle_velocity")
    pts = (
        [[0.0028, 0.0048, 0.0031], [0.0054, 0.0051, 0.0052]]
        if is_fluid_obs
        else [[0.0028, 0.0031, 0.0031], [0.0054, 0.0029, 0.0052]]
    )
    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": "synthetic_tet3d.msh",
                "element_type": "tet",
                "degree": degree,
                "lumping": lumping,
            },
            "structure": {
                "mode": "custom_mesh",
                "regions": [
                    solid_reg,
                    {
                        "name": "fluid",
                        "physical_tag": mesh.physical_tag("fluid", dim=3),
                        "material_model": "fluid",
                        "rho": 1000.0,
                        "c_fluid": 1480.0,
                    },
                ],
            },
            "solid_boundaries": {"left": "fixed"},
            "acoustic_boundaries": {"top": "radiation", "right": "radiation"},
            "absorbing_boundaries": (
                {
                    "type": "box",
                    "box": {
                        "x_min": 0.0,
                        "x_max": 0.0055,
                        "y_min": 0.0,
                        "y_max": 0.008,
                        "z_min": 0.0,
                        "z_max": 0.0055,
                        "right": 0.0025,
                        "front": 0.0025,
                    },
                    "alpha": 1.5e4,
                    "beta": 3.0e-9,
                }
                if sponge
                else {"type": "none", "alpha": 0.0, "beta": 0.0}
            ),
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 400.0e3,
                "traction_max": 1.0e5,
                "source_boundary": "front",
                "source_x": 0.0034,
                "excitation_width": 0.0035,
                "source_fx": 0.37,
                "source_fy": 1.0,
                "source_fz": -0.53,
            },
            "sensors": {"observable": observable, "points": pts},
            "solver": {
                "type": "explicit",
                "integrator": "rk4",
                "CFL": 0.5,
                "duration": 1.0e-6,
                "engine": "csr",
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    return build_unstructured_model_3d(cfg, summary, spec, mesh)


@lru_cache(maxsize=8)
def _cached_warped_hex_mesh(degree: int, multiregion: bool) -> UnstructuredMesh:
    """Build a tiny smooth warped Hex8 (degree=1) or Hex27 (degree=2) UnstructuredMesh."""
    p = int(degree)
    p1 = p + 1
    nx, nz = 2, 2
    if multiregion:
        ny_per = [1, 1, 1, 1]
        thicknesses = [1.5e-3, 1.5e-3, 1.5e-3, 1.5e-3]
        names = ["water_bot", "ply0", "ply1", "oil_top"]
    else:
        ny_per = [1, 1]
        thicknesses = [2.0e-3, 2.0e-3]
        names = ["solid", "fluid"]
    lx, lz = 6.0e-3, 6.0e-3
    ny_tot = sum(ny_per)
    Nx = nx * p + 1
    Ny = ny_tot * p + 1
    Nz = nz * p + 1

    x_1d = np.linspace(0.0, lx, Nx, dtype=np.float64)
    z_1d = np.linspace(0.0, lz, Nz, dtype=np.float64)
    y_parts = []
    y_cur = 0.0
    for r_i, (ny_r, th_r) in enumerate(zip(ny_per, thicknesses, strict=True)):
        seg = np.linspace(y_cur, y_cur + th_r, ny_r * p + 1, dtype=np.float64)
        y_parts.append(seg if r_i == 0 else seg[1:])
        y_cur += th_r
    y_1d = np.concatenate(y_parts)
    ly = float(y_cur)

    zz, yy, xx = np.meshgrid(z_1d, y_1d, x_1d, indexing="ij")
    pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    # Smooth interior curvature keeping outer box faces planar
    u = pts[:, 0] / lx
    v = pts[:, 1] / ly
    w = pts[:, 2] / lz
    pts[:, 1] += 0.05 * ly * np.sin(np.pi * u) * np.sin(np.pi * w) * np.sin(np.pi * v)
    pts[:, 0] += 0.03 * lx * np.sin(np.pi * u) * np.sin(np.pi * v)

    grid_ids = np.arange(Nx * Ny * Nz, dtype=np.int64).reshape(Nz, Ny, Nx)
    t2g = np.asarray(HEX_TENSOR_TO_GMSH[p], dtype=np.int64)
    g2t = np.argsort(t2g)
    cells_l = []
    tags_l = []
    ey_off = 0
    for r_i, ny_r in enumerate(ny_per):
        for ey_l in range(ny_r):
            y0 = (ey_off + ey_l) * p
            for ez in range(nz):
                z0 = ez * p
                for ex in range(nx):
                    x0 = ex * p
                    patch = grid_ids[z0 : z0 + p1, y0 : y0 + p1, x0 : x0 + p1].ravel()
                    cells_l.append(patch[g2t])
                    tags_l.append(r_i + 1)
        ey_off += ny_r

    q_t2g = np.asarray(QUAD_TENSOR_TO_GMSH[p], dtype=np.int64)
    q_g2t = np.argsort(q_t2g)
    ftag_map = {"bottom": 101, "top": 102, "left": 103, "right": 104, "back": 105, "front": 106}
    facets_l = []
    ftags_l = []

    def _add_face(grid_2d: np.ndarray, n_a: int, n_b: int, tag: int) -> None:
        for ea in range(n_a):
            a0 = ea * p
            for eb in range(n_b):
                b0 = eb * p
                fp = grid_2d[a0 : a0 + p1, b0 : b0 + p1].ravel()
                facets_l.append(fp[q_g2t])
                ftags_l.append(tag)

    _add_face(grid_ids[:, 0, :], nz, nx, ftag_map["bottom"])
    _add_face(grid_ids[:, Ny - 1, :], nz, nx, ftag_map["top"])
    _add_face(grid_ids[:, :, 0], nz, ny_tot, ftag_map["left"])
    _add_face(grid_ids[:, :, Nx - 1], nz, ny_tot, ftag_map["right"])
    _add_face(grid_ids[0, :, :], ny_tot, nx, ftag_map["back"])
    _add_face(grid_ids[Nz - 1, :, :], ny_tot, nx, ftag_map["front"])

    phys: dict[str, tuple[int, int]] = {}
    phys_by_dim: dict[tuple[int, str], int] = {}
    for r_i, rname in enumerate(names):
        phys[rname] = (3, r_i + 1)
        phys_by_dim[(3, rname)] = r_i + 1
    for fn, ft in ftag_map.items():
        phys[fn] = (2, ft)
        phys_by_dim[(2, fn)] = ft

    ct = {1: "hex8", 2: "hex27"}[p]
    ft_name = {1: "quad4", 2: "quad9"}[p]
    qual = MeshQualityReport(
        cell_type=ct,
        degree=p,
        n_nodes=len(pts),
        n_cells=len(cells_l),
        n_facets=len(facets_l),
        h_min=1.5e-3,
        h_max=3.0e-3,
        min_jacobian=1.0,
        bbox=(
            float(pts[:, 0].min()),
            float(pts[:, 0].max()),
            float(pts[:, 1].min()),
            float(pts[:, 1].max()),
            float(pts[:, 2].min()),
            float(pts[:, 2].max()),
        ),
        physical_groups=phys,
        dim=3,
    )
    return UnstructuredMesh(
        nodes=pts,
        cell_type=ct,
        degree=p,
        cells=np.asarray(cells_l, dtype=np.int64),
        cell_tags=np.asarray(tags_l, dtype=np.int32),
        facets=np.asarray(facets_l, dtype=np.int64),
        facet_tags=np.asarray(ftags_l, dtype=np.int32),
        physical_groups=phys,
        quality=qual,
        source_description=f"synthetic_warped_{ct}_mr{int(multiregion)}",
        physical_groups_by_dim=phys_by_dim,
        dim=3,
        facet_type=ft_name,
    )


def build_3d_hex_csr_model(
    *,
    degree: int = 1,
    observable: str = "displacement",
    anisotropic: bool = True,
    visco: bool = True,
    sponge: bool = True,
    multiregion: bool = False,
) -> Any:
    """Build a warped 3D Hex8 or Hex27 coupled unstructured CSR model."""
    mesh = _cached_warped_hex_mesh(degree, multiregion)
    c0 = (
        triclinic_matrix_3d(8.0e9, (27.0, 19.0, 13.0))
        if anisotropic
        else isotropic_voigt_3d(8.0e9, 0.31)
    )
    c1 = (
        triclinic_matrix_3d(11.0e9, (34.0, 22.0, 17.0))
        if anisotropic
        else isotropic_voigt_3d(11.0e9, 0.29)
    )

    def _sreg(
        name: str, tag: int, rho: float, c_mat: np.ndarray, cv_e: float, e_val: float, nu_val: float
    ) -> dict[str, Any]:
        d: dict[str, Any] = {
            "name": name,
            "physical_tag": tag,
            "rho": rho,
            "material_model": (
                ("viscoelastic" if visco else "anisotropic")
                if anisotropic
                else ("viscoelastic" if visco else "isotropic")
            ),
        }
        if anisotropic or visco:
            d["C"] = c_mat.tolist()
        else:
            d["E"] = e_val
            d["nu"] = nu_val
        if visco:
            d["Cv"] = isotropic_voigt_3d(cv_e, 0.30).tolist()
        return d

    is_fluid_obs = observable in ("pressure", "particle_velocity")
    if multiregion:
        regions = [
            {
                "name": "water_bot",
                "physical_tag": 1,
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1480.0,
            },
            _sreg("ply0", 2, 1500.0, c0, 420.0, 8.0e9, 0.31),
            _sreg("ply1", 3, 2100.0, c1, 340.0, 11.0e9, 0.29),
            {
                "name": "oil_top",
                "physical_tag": 4,
                "material_model": "fluid",
                "rho": 860.0,
                "c_fluid": 1340.0,
            },
        ]
        ly = 6.0e-3
        pts = (
            [[0.0021, 0.0007, 0.0023], [0.0042, 0.0053, 0.0041]]
            if is_fluid_obs
            else [[0.0021, 0.0022, 0.0023], [0.0042, 0.0038, 0.0041]]
        )
        src_boundary = "left"
    else:
        regions = [
            _sreg("solid", 1, 1500.0, c0, 420.0, 8.0e9, 0.31),
            {
                "name": "fluid",
                "physical_tag": 2,
                "material_model": "fluid",
                "rho": 1000.0,
                "c_fluid": 1480.0,
            },
        ]
        ly = 4.0e-3
        pts = (
            [[0.0021, 0.0028, 0.0023], [0.0042, 0.0032, 0.0041]]
            if is_fluid_obs
            else [[0.0021, 0.0008, 0.0023], [0.0042, 0.0012, 0.0041]]
        )
        src_boundary = "bottom"

    cfg = parse_and_resolve_config(
        custom_cfg={
            "geometry": {"dimension": 3},
            "mesh": {
                "source": "msh",
                "file": "synthetic_hex3d.msh",
                "element_type": "hex",
                "degree": degree,
                "lumping": "gll",
            },
            "structure": {"mode": "custom_mesh", "regions": regions},
            "solid_boundaries": {"right": "fixed"},
            "acoustic_boundaries": (
                {
                    "top": "radiation",
                    "bottom": "radiation",
                    "right": "radiation",
                    "front": "radiation",
                }
                if multiregion
                else {
                    "top": "radiation",
                    "right": "radiation",
                    "front": "radiation",
                }
            ),
            "absorbing_boundaries": (
                {
                    "type": "box",
                    "box": {
                        "x_min": 0.0,
                        "x_max": 0.0040,
                        "y_min": 0.0,
                        "y_max": ly,
                        "z_min": 0.0,
                        "z_max": 0.0040,
                        "right": 0.0020,
                        "front": 0.0020,
                    },
                    "alpha": 1.5e4,
                    "beta": 3.0e-9,
                }
                if sponge
                else {"type": "none", "alpha": 0.0, "beta": 0.0}
            ),
            "excitation": {
                "source_kind": "traction",
                "source_type": "ricker",
                "f_center": 450.0e3,
                "traction_max": 1.0e5,
                "source_boundary": src_boundary,
                "source_x": 0.0024,
                "source_z": 0.0027,
                "excitation_width": 0.0030,
                "source_fx": 0.37,
                "source_fy": 1.0,
                "source_fz": -0.53,
            },
            "sensors": {"observable": observable, "points": pts},
            "solver": {
                "type": "explicit",
                "integrator": "rk4",
                "CFL": 0.5,
                "duration": 1.0e-6,
                "engine": "csr",
            },
            "postprocess": {"run_postprocess": False},
        }
    )
    summary = structure_from_config(cfg)
    spec = parse_irregular_spec(cfg, list(summary["all_regions"]))
    return build_unstructured_model_3d(cfg, summary, spec, mesh)
