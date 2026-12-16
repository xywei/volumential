# SPDX-License-Identifier: MIT
"""2D free-space Stokes velocity volume potential with PDE-conforming acceleration.

Solves the 2D free-space Stokes equations

    mu * Delta u - grad p = f,    div u = 0,

on ``[-1, 1]^2`` driven by the divergence-free body force ``f = mu * Delta u``
from the Gaussian streamfunction ``psi(x, y) = exp(-alpha * r^2)``
(``u = (d_y psi, -d_x psi)``, ``p = 0``).

Evaluates velocity and its divergence symbolically via
:class:`~volumential.VolumePotentialSource`, :func:`~volumential.V`,
:class:`~sumpy.kernel.StokesletKernel`, and ``pytential.sym.grad`` with
``pde_conforming=True``.

Set ``VOLUMENTIAL_EXAMPLE_SMOKE=1`` for a lighter run.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
from arraycontext import flatten

import pytential
from pytential import bind, sym
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.kernel import StokesletKernel

from volumential import (
    DuffyBuildConfig,
    V,
    VolumePotentialSource,
    create_array_context,
)


def _exact_stokes_vortex_2d(
    x: np.ndarray, y: np.ndarray, *, mu: float = 1.5, alpha: float = 26.0
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return ``((f_x, f_y), (u_x, u_y))`` for ``psi(x, y) = exp(-alpha * r^2)``."""
    r2 = x * x + y * y
    psi = np.exp(-alpha * r2)
    ux = -2.0 * alpha * y * psi
    uy = 2.0 * alpha * x * psi
    lap_fac = 8.0 * (alpha**2) * (2.0 - alpha * r2) * psi
    fx = mu * y * lap_fac
    fy = -mu * x * lap_fac
    return (fx, fy), (ux, uy)


def main() -> None:
    smoke = os.environ.get("VOLUMENTIAL_EXAMPLE_SMOKE", "").lower() in {
        "1",
        "true",
        "yes",
    }
    q_order = 5 if smoke else 6
    n_levels = 4
    fmm_order = 5 if smoke else 7
    mu = 1.5
    alpha = 26.0

    actx = create_array_context()
    build_cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=14,
        radial_quad_order=30,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        vol_src = VolumePotentialSource.from_box(
            actx,
            q_order=q_order,
            nlevels=n_levels,
            bbox=((-1.0, 1.0), (-1.0, 1.0)),
            fmm_order=fmm_order,
            pde_conforming=True,
            table_cache_path=Path(tmpdir) / "stokes_2d.sqlite",
            build_config=build_cfg,
        )

        nodes = vol_src.density_discr.nodes()
        x_host = actx.to_numpy(flatten(nodes[0], actx))
        y_host = actx.to_numpy(flatten(nodes[1], actx))
        (fx_host, fy_host), (ux_ex, uy_ex) = _exact_stokes_vortex_2d(
            x_host, y_host, mu=mu, alpha=alpha
        )

        shape = nodes[0][0].shape
        dof_cls = type(nodes[0])
        fx_dof = dof_cls(actx, (actx.from_numpy(fx_host.reshape(shape)),))
        fy_dof = dof_cls(actx, (actx.from_numpy(fy_host.reshape(shape)),))

        # u_i = sum_j G_{ij}[f_j] using Stokeslet symmetry G_{10} = G_{01}.
        g00 = StokesletKernel(2, 0, 0)
        g01 = StokesletKernel(2, 0, 1)
        g11 = StokesletKernel(2, 1, 1)
        fx_sym, fy_sym, mu_sym = sym.var("fx"), sym.var("fy"), sym.var("mu")

        ux_expr = V(g00, fx_sym, mu=mu_sym) + V(g01, fy_sym, mu=mu_sym)
        uy_expr = V(g01, fx_sym, mu=mu_sym) + V(g11, fy_sym, mu=mu_sym)
        dux_dx_expr = sym.grad(2, ux_expr)[0]
        duy_dy_expr = sym.grad(2, uy_expr)[1]

        ux_dof, uy_dof, dux_dx_dof, duy_dy_dof = bind(
            vol_src,
            obj_array_1d([ux_expr, uy_expr, dux_dx_expr, duy_dy_expr]),
        )(actx, fx=fx_dof, fy=fy_dof, mu=mu)

        ux_num = actx.to_numpy(flatten(ux_dof, actx))
        uy_num = actx.to_numpy(flatten(uy_dof, actx))
        u_exact_vec = np.concatenate([ux_ex, uy_ex])
        u_num_vec = np.concatenate([ux_num, uy_num])
        rel_vel_err = float(np.linalg.norm(u_num_vec - u_exact_vec)) / float(
            np.linalg.norm(u_exact_vec)
        )

        discr = vol_src.density_discr
        div_norm = float(
            actx.to_numpy(pytential.norm(discr, dux_dx_dof + duy_dy_dof, p=2))
        )
        grad_scale = float(
            actx.to_numpy(
                pytential.norm(discr, dux_dx_dof, p=2)
                + pytential.norm(discr, duy_dy_dof, p=2)
            )
        )
        rel_div = div_norm / max(grad_scale, 1e-30)

    print(
        f"2D Stokes volume potential (q={q_order}, nlevels={n_levels}, "
        f"ndofs={vol_src.ndofs}, mu={mu}, fmm_order={fmm_order}):"
    )
    print(f"  velocity rel L2 error  = {rel_vel_err:.3e}")
    print(f"  incompressibility div  = {rel_div:.3e}")

    assert rel_vel_err < (5e-3 if smoke else 1e-3)
    assert rel_div < 1e-10


if __name__ == "__main__":
    main()
