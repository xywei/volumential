# SPDX-License-Identifier: MIT
"""3D Laplace volume potential on ``[-0.5, 0.5]^3``: FMM vs table-free Box-DMK.

Evaluates the free-space 3D Laplace volume potential for the manufactured
Gaussian ``u(x) = exp(-alpha |x|^2)`` with ``f = -Laplacian(u)`` using both:

- ``backend="sumpy"`` (Duffy near-field table + Sumpy volume FMM), and
- ``backend="box_dmk"`` (table-free Box-DMK volume solver),

then verifies backend parity and off-node evaluation via
:meth:`~volumential.VolumePotentialSource.interpolate`.

Set ``VOLUMENTIAL_EXAMPLE_SMOKE=1`` for a quick run.
"""

from __future__ import annotations

import logging
import os
import time

import numpy as np

import pytential
from sumpy.kernel import LaplaceKernel

from volumential import VolumePotentialSource, create_array_context
from volumential.kernels.gaussian import (
    GaussianComponent,
    GaussianMixture,
    evaluate_gaussian_laplacian_power,
    evaluate_gaussian_mixture,
)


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


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    smoke_mode = _is_smoke_mode()

    q_order = _int_env("VOLUMENTIAL_LAPLACE3D_Q_ORDER", 4 if smoke_mode else 6)
    n_levels = _int_env("VOLUMENTIAL_LAPLACE3D_N_LEVELS", 3)
    m_order = _int_env("VOLUMENTIAL_LAPLACE3D_M_ORDER", 8 if smoke_mode else 12)
    dmk_eps = 1e-6 if smoke_mode else 1e-8

    alpha = 55.0
    domain = (-0.5, 0.5)
    table_filename = (
        "nft_laplace3d_unit_smoke.sqlite"
        if smoke_mode
        else "nft_laplace3d_unit.sqlite"
    )
    actx = create_array_context()
    src_fmm = VolumePotentialSource.from_box(
        actx,
        q_order=q_order,
        nlevels=n_levels,
        bbox=(domain, domain, domain),
        backend="sumpy",
        fmm_order=m_order,
        table_cache_path=table_filename,
    )
    src_box_dmk = src_fmm.copy(backend="box_dmk", dmk_eps=dmk_eps)

    mixture = GaussianMixture(
        name="laplace3d-gaussian",
        components=(
            GaussianComponent(amplitude=1.0, center=(0.0, 0.0, 0.0), alpha=alpha),
        ),
    )
    points = np.vstack(src_fmm.nodes_numpy())
    f_host = -evaluate_gaussian_laplacian_power(mixture, points, order=1)
    u_ref_host = evaluate_gaussian_mixture(mixture, points)

    f_dof = src_fmm.dof_from_numpy(f_host)
    u_ref_dof = src_fmm.dof_from_numpy(u_ref_host)
    kernel = LaplaceKernel(3)

    actx.queue.finish()
    t0 = time.perf_counter()
    u_fmm = src_fmm.evaluate(kernel, f_dof)
    actx.queue.finish()
    t_fmm = time.perf_counter() - t0

    actx.queue.finish()
    t0 = time.perf_counter()
    u_dmk = src_box_dmk.evaluate(kernel, f_dof)
    actx.queue.finish()
    t_dmk = time.perf_counter() - t0

    ref_norm = pytential.norm(src_fmm.density_discr, u_ref_dof, p=2)
    fmm_rel_l2 = float(
        actx.to_numpy(
            pytential.norm(src_fmm.density_discr, u_fmm - u_ref_dof, p=2) / ref_norm
        )
    )
    dmk_rel_l2 = float(
        actx.to_numpy(
            pytential.norm(src_fmm.density_discr, u_dmk - u_ref_dof, p=2) / ref_norm
        )
    )
    parity = float(
        actx.to_numpy(
            pytential.norm(src_fmm.density_discr, u_dmk - u_fmm, p=2) / ref_norm
        )
    )

    probe = np.array([[0.0, 0.08], [0.0, -0.05], [0.0, 0.04]], dtype=np.float64)
    probe_fmm = src_fmm.interpolate(actx, u_fmm, probe).get(actx.queue)
    probe_dmk = src_box_dmk.interpolate(actx, u_dmk, probe).get(actx.queue)
    probe_ref = evaluate_gaussian_mixture(mixture, probe.T)
    probe_err_fmm = float(np.max(np.abs(probe_fmm - probe_ref)))
    probe_err_dmk = float(np.max(np.abs(probe_dmk - probe_ref)))

    print(
        f"Laplace 3D ({'smoke' if smoke_mode else 'full'}): "
        f"q={q_order}, nlevels={n_levels}, ndofs={src_fmm.ndofs}"
    )
    print(f"  sumpy   rel L2 = {fmm_rel_l2:.3e}  ({t_fmm:.2f} s)")
    print(f"  box_dmk rel L2 = {dmk_rel_l2:.3e}  ({t_dmk:.2f} s, eps={dmk_eps:.0e})")
    print(f"  sumpy vs box_dmk rel diff = {parity:.3e}")
    print(
        f"  interpolated probe max abs err: "
        f"sumpy={probe_err_fmm:.3e}, "
        f"box_dmk={probe_err_dmk:.3e}"
    )
    err_tol = 2.5e-2 if smoke_mode else 1e-3
    # At probe[0]=(0, 0, 0) (shared corner of 8 leaf boxes), the degree-(q-1)
    # polynomial interpolation error of exp(-55 |x|^2) on h=0.25 boxes is ~1.0e-2
    # for both backends.
    probe_tol = 8e-2 if smoke_mode else 1.5e-2
    assert fmm_rel_l2 < err_tol, f"sumpy rel L2 error too large: {fmm_rel_l2:.3e}"
    assert dmk_rel_l2 < err_tol, f"box_dmk rel L2 error too large: {dmk_rel_l2:.3e}"
    assert parity < err_tol, f"sumpy vs box_dmk mismatch: {parity:.3e}"
    assert probe_err_fmm < probe_tol, (
        f"sumpy probe interpolation error too large: {probe_err_fmm:.3e}"
    )
    assert probe_err_dmk < probe_tol, (
        f"box_dmk probe interpolation error too large: {probe_err_dmk:.3e}"
    )


if __name__ == "__main__":
    main()
