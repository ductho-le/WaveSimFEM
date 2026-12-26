"""Gate G2 analytical oracle: 3D free-space acoustic monopole Green's function convergence.

Compares zero-free-parameter unscaled 3D matrix-free GLL pressure waveforms at a
nodal receiver against the exact Fourier-synthesized 3D Gaussian monopole Green's
function across 3 uniform resolutions:
  - Q1 GLL (n = 32, 40, 48): expected order 2.0 +- 0.3
  - Q2 GLL (n = 16, 24, 32): expected order 4.0 +- 0.3, final L2 error < 1.5%
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from tests.verification.oracles._helpers import assert_convergence_order_band

from wavesimfem.config import parse_and_resolve_config
from wavesimfem.device import select_device
from wavesimfem.matrix_free import build_matrix_free_model_3d, solve_matrix_free
from wavesimfem.sources import compile_source

_HAS_CUDA = select_device("auto", log_func=None).is_gpu


def _exact_monopole_3d(
    times: np.ndarray,
    *,
    rho: float,
    c: float,
    amplitude: float,
    r_obs: float,
    sigma: float,
    f0: float,
) -> np.ndarray:
    dt_ref = float(times[1] - times[0])
    n_fft = 1 << max(12, math.ceil(math.log2(len(times) * 8)))
    t_pad = np.arange(n_fft, dtype=np.float64) * dt_ref
    s_fn = compile_source("ricker", f0)
    s_pad = np.asarray([s_fn(float(ti)) for ti in t_pad], dtype=np.float64)
    omega = 2.0 * np.pi * np.fft.rfftfreq(n_fft, d=dt_ref)
    g_hat = (rho * amplitude / (4.0 * math.pi * r_obs)) * np.exp(
        -1j * omega * (r_obs / c) - 0.5 * (omega * sigma / c) ** 2
    )
    return np.fft.irfft(np.fft.rfft(s_pad) * g_hat, n=n_fft)[: len(times)]


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="3D monopole 3-resolution convergence runs on CUDA GPU")
@pytest.mark.parametrize(
    ("degree", "n_list", "expected_order", "max_final_err"),
    [
        (1, [32, 40, 48], 2.0, 0.25),
        (2, [16, 24, 32], 4.0, 0.015),
    ],
)
def test_oracle_3d_monopole_greens_function_convergence(
    degree: int, n_list: list[int], expected_order: float, max_final_err: float
) -> None:
    """Unscaled 3D monopole Green's function L2 error converges at O(h^(2p)) at nodal receivers."""
    rho = 1000.0
    c = 1500.0
    f0 = 2.0e5
    lam = c / f0
    sigma = 0.35 * lam
    L = 8.0 * lam
    # R_obs = 2*lam = L/4 -> x_rec = 0.75*L sits on an exact element vertex for all n divisible by 4
    r_obs = 2.0 * lam
    amplitude = 1.0e6
    duration = 24.0e-6
    dev = select_device("cuda:0", log_func=None)

    hs: list[float] = []
    errs: list[float] = []
    for n_el in n_list:
        cfg = parse_and_resolve_config(
            custom_cfg={
                "solver": {
                    "type": "explicit",
                    "CFL": 0.5,
                    "duration": duration,
                    "integrator": "rk4",
                    "step_bound": "certified",
                    "precision": "double",
                },
                "geometry": {
                    "dimension": 3,
                    "sensing_length": L,
                    "absorb_length": 0.0,
                    "sensing_width": L,
                    "absorb_width": 0.0,
                },
                "structure": {
                    "mode": "1_layer",
                    "single_layer": {
                        "name": "Fluid",
                        "thickness": L,
                        "material_model": "fluid",
                        "rho": rho,
                        "c": c,
                    },
                },
                "excitation": {
                    "source_kind": "acoustic_volume",
                    "source_amplitude": amplitude,
                    "source_region": "Fluid",
                    "source_type": "ricker",
                    "f_center": f0,
                    "excitation_width": 3.0 * sigma,
                    "source_x": 0.5 * L,
                    "source_y": 0.5 * L,
                    "source_z": 0.5 * L,
                    "spatial_profile": "gaussian",
                },
                "mesh": {
                    "nx": n_el,
                    "ny_per_region": [n_el],
                    "nz": n_el,
                    "degree": degree,
                    "quadrature": "gll",
                },
                "sensors": {
                    "observable": "pressure",
                    "points": [[0.5 * L + r_obs, 0.5 * L, 0.5 * L]],
                    "sample_rate": 1.0e7,
                },
                "postprocess": {"run_postprocess": False},
            }
        )
        model = build_matrix_free_model_3d(cfg)
        res = solve_matrix_free(model, device=dev, quiet=True)
        p_num = res.histories["sensor_data_pressure"][:, 0]
        p_exact = _exact_monopole_3d(
            res.times,
            rho=rho,
            c=c,
            amplitude=amplitude,
            r_obs=r_obs,
            sigma=sigma,
            f0=f0,
        )
        rel_l2 = float(np.linalg.norm(p_num - p_exact) / np.linalg.norm(p_exact))
        hs.append(L / n_el)
        errs.append(rel_l2)

    assert_convergence_order_band(
        hs,
        errs,
        expected_order,
        tol=0.3,
        max_final_err=max_final_err,
        label=f"3D monopole Green's function Q{degree}",
    )
