# SPDX-License-Identifier: MIT
"""Helmholtz 3D volume potential convergence study.

Evaluates the 3D outgoing Helmholtz volume potential over ``[-0.5, 0.5]^3``
using :class:`~volumential.VolumePotentialSource`, :func:`~volumential.V`, and
:meth:`~volumential.VolumePotentialSource.interpolate`, and reports the
manufactured-source PDE residual ``(-Delta - k^2) u - rho`` on an interior
:class:`~sumpy.point_calculus.CalculusPatch`.

Set ``VOLUMENTIAL_EXAMPLE_SMOKE=1`` for a lighter run.
"""

from __future__ import annotations

import logging
import os
import time

import numpy as np
from arraycontext import flatten

from pytential import bind, sym
from sumpy.kernel import HelmholtzKernel
from sumpy.point_calculus import CalculusPatch

from volumential import V, VolumePotentialSource, create_array_context


logger = logging.getLogger(__name__)


def _is_smoke_mode() -> bool:
    return os.environ.get("VOLUMENTIAL_EXAMPLE_SMOKE", "").lower() in {
        "1",
        "true",
        "yes",
    }


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Ignoring invalid integer %s=%s", name, raw)
        return default


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Ignoring invalid float %s=%s", name, raw)
        return default


def _source_profile(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    amp = np.exp(-14.0 * ((x + 0.1) ** 2 + (y - 0.08) ** 2 + (z + 0.06) ** 2))
    phase = 0.9 * x - 0.5 * y + 0.3 * z
    return (amp * (1.0 + 0.35j * np.cos(phase))).astype(np.complex128)


def _run_case(
    actx,
    *,
    table_filename: str,
    q_order: int,
    nlevels: int,
    fmm_order: int,
    wave_number: float,
) -> dict:
    vol_src = VolumePotentialSource.from_box(
        actx,
        q_order=q_order,
        nlevels=nlevels,
        bbox=((-0.5, 0.5), (-0.5, 0.5), (-0.5, 0.5)),
        fmm_order=fmm_order,
        table_cache_path=table_filename,
    )
    nodes = vol_src.density_discr.nodes()
    x_host = actx.to_numpy(flatten(nodes[0], actx))
    y_host = actx.to_numpy(flatten(nodes[1], actx))
    z_host = actx.to_numpy(flatten(nodes[2], actx))
    rho_host = _source_profile(x_host, y_host, z_host)

    shape = nodes[0][0].shape
    rho_dof = type(nodes[0])(actx, (actx.from_numpy(rho_host.reshape(shape)),))
    op = bind(
        vol_src,
        V(HelmholtzKernel(3), sym.var("rho"), k=sym.var("k")),
    )

    # Warm up near-field table assembly and OpenCL/FMM setup before timing.
    _ = op(actx, rho=rho_dof, k=wave_number)
    actx.queue.finish()

    t0 = time.perf_counter()
    u_dof = op(actx, rho=rho_dof, k=wave_number)
    actx.queue.finish()
    t_fmm = time.perf_counter() - t0

    t0 = time.perf_counter()
    patch = CalculusPatch(center=[0.0, 0.0, 0.0], h=0.28, order=5)
    u_patch = vol_src.interpolate(actx, u_dof, [patch.x, patch.y, patch.z]).get(
        actx.queue
    )
    rho_patch = _source_profile(patch.x, patch.y, patch.z)
    residual = (
        -patch.laplace(u_patch) - (wave_number * wave_number) * u_patch - rho_patch
    )
    rel_pde_residual = float(np.linalg.norm(residual) / np.linalg.norm(rho_patch))
    t_pde_check = time.perf_counter() - t0

    return {
        "q_order": int(q_order),
        "nlevels": int(nlevels),
        "n_points": int(vol_src.ndofs),
        "rel_pde_residual": rel_pde_residual,
        "fmm_seconds": float(t_fmm),
        "pde_check_seconds": float(t_pde_check),
    }


def run_convergence_study(smoke_mode: bool | None = None) -> list[dict]:
    """Run the 3D Helmholtz q-order convergence sweep and return metrics."""
    if smoke_mode is None:
        smoke_mode = _is_smoke_mode()

    q_orders = [2, 3] if smoke_mode else [1, 2, 3]
    nlevels = _int_env("VOLUMENTIAL_HELMHOLTZ3D_N_LEVELS", 3)
    fmm_order = _int_env("VOLUMENTIAL_HELMHOLTZ3D_M_ORDER", 10 if smoke_mode else 14)
    wave_number = _float_env("VOLUMENTIAL_HELMHOLTZ3D_K", 6.0)
    table_filename = (
        "nft_helmholtz3d_smoke.sqlite" if smoke_mode else "nft_helmholtz3d.sqlite"
    )

    logger.info(
        "Helmholtz3D study: smoke=%s, q_orders=%s, nlevels=%d, fmm_order=%d, k=%.3f",
        smoke_mode,
        q_orders,
        nlevels,
        fmm_order,
        wave_number,
    )
    logger.info("Using table cache: %s", table_filename)

    actx = create_array_context()
    logger.info(
        "OpenCL device: %s on %s",
        actx.queue.device.name,
        actx.queue.device.platform.name,
    )

    results = []
    for q_order in q_orders:
        case = _run_case(
            actx,
            table_filename=table_filename,
            q_order=q_order,
            nlevels=nlevels,
            fmm_order=fmm_order,
            wave_number=wave_number,
        )
        logger.info(
            "q=%d n=%d rel_pde_res=%.3e fmm=%.2fs pde_check=%.2fs",
            case["q_order"],
            case["n_points"],
            case["rel_pde_residual"],
            case["fmm_seconds"],
            case["pde_check_seconds"],
        )
        results.append(case)

    if smoke_mode and len(results) >= 2:
        coarse = results[0]
        fine = results[-1]
        if not coarse["rel_pde_residual"] < 4.5:
            raise RuntimeError(
                "Helmholtz smoke regression failed: q2 PDE residual exceeded band "
                f"(q{coarse['q_order']}={coarse['rel_pde_residual']:.3e})"
            )
        if not fine["rel_pde_residual"] < 8.0e-1:
            raise RuntimeError(
                "Helmholtz smoke regression failed: q3 PDE residual exceeded band "
                f"(q{fine['q_order']}={fine['rel_pde_residual']:.3e})"
            )
        if not fine["rel_pde_residual"] < 0.2 * coarse["rel_pde_residual"]:
            raise RuntimeError(
                "Helmholtz smoke regression failed: q-order improvement too weak "
                f"(q{coarse['q_order']}={coarse['rel_pde_residual']:.3e}, "
                f"q{fine['q_order']}={fine['rel_pde_residual']:.3e})"
            )

    return results


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    results = run_convergence_study(smoke_mode=None)
    print("q_order  n_points  rel_pde_residual  fmm_s  pde_check_s")
    for case in results:
        print(
            f"{case['q_order']:7d}  {case['n_points']:8d}  "
            f"{case['rel_pde_residual']:.6e}  "
            f"{case['fmm_seconds']:.2f}  {case['pde_check_seconds']:.2f}"
        )


if __name__ == "__main__":
    main()
