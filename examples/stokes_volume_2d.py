# SPDX-License-Identifier: MIT
"""2D free-space Stokes velocity volume potential with PDE-conforming acceleration.

Solves the 2D free-space Stokes equations

    mu * Delta u - grad p = f,    div u = 0,

on ``[-1, 1]^2`` driven by the smooth divergence-free body force
``f = mu * Delta u`` derived from the Gaussian streamfunction
``psi(x, y) = exp(-alpha * r^2)`` (``u = (d_y psi, -d_x psi)``, ``p = 0``).

Evaluates velocity and velocity gradients simultaneously via multi-target
axis derivatives of ``StokesletKernel(2, i, j)`` with ``pde_conforming=True``,
verifying both velocity accuracy against the analytic solution and discrete
incompressibility ``div u = d_x u_x + d_y u_y ~= 0``.

Set ``VOLUMENTIAL_EXAMPLE_SMOKE=1`` for a lighter run.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sk

import volumential.meshgen as mg
from volumential.nearfield_potential_table import DuffyBuildConfig
from volumential.table_manager import NearFieldInteractionTableManager
from volumential.volume_fmm import drive_volume_fmm
from volumential.wranglers import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
)


def _create_context() -> cl.Context:
    if os.environ.get("PYOPENCL_CTX"):
        return cl.create_some_context(
            interactive=False, answers=os.environ["PYOPENCL_CTX"].split(":")
        )
    return cl.create_some_context(interactive=False)


def _exact_stokes_vortex_2d(
    pts: np.ndarray, *, mu: float = 1.5, alpha: float = 32.0
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return ``((f_x, f_y), (u_x, u_y))`` for ``psi(x, y) = exp(-alpha * r^2)``."""
    x, y = pts[0], pts[1]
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
    q = 5 if smoke else 6
    level = 4
    fmm_order = 5 if smoke else 7
    mu = 1.5
    alpha = 26.0

    ctx = _create_context()
    queue = cl.CommandQueue(ctx)

    mesh = mg.MeshGen2D(q, level, a=-1.0, b=1.0, queue=queue)
    q_pts, q_w, tree, trav = mg.build_geometry_info(
        ctx, queue, 2, q, mesh, a=-1.0, b=1.0
    )
    leaf_level = int(tree.nlevels) - 1
    pts = np.stack([q_pts[0].get(queue), q_pts[1].get(queue)], axis=0)
    weights = q_w.get(queue)

    (fx_np, fy_np), (ux_ex, uy_ex) = _exact_stokes_vortex_2d(pts, mu=mu, alpha=alpha)
    forces = [
        (cla.to_device(queue, fx_np), cla.to_device(queue, fx_np * weights)),
        (cla.to_device(queue, fy_np), cla.to_device(queue, fy_np * weights)),
    ]

    build_cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=14,
        radial_quad_order=30,
    )
    kkw = {"mu": mu}
    l2o = lambda _k, _o, _t, _lev: fmm_order  # noqa: E731

    # Accumulate u_i = sum_j G_{ij} * f_j and div u = d_x u_x + d_y u_y.
    # Exploit symmetry G_{10} = G_{01} so only 3 wranglers are built.
    u_num = [np.zeros_like(ux_ex), np.zeros_like(uy_ex)]
    du_diag = [np.zeros_like(ux_ex), np.zeros_like(uy_ex)]

    with tempfile.TemporaryDirectory() as tmpdir:
        tm = NearFieldInteractionTableManager(
            os.path.join(tmpdir, "stokes_2d.sqlite"),
            root_extent=2.0,
            queue=queue,
        )

        def _make_wrangler(base, tknls):
            tbl_dict = {}
            for tk in tknls:
                tbl, _ = tm.get_table(
                    2,
                    repr(tk),
                    q_order=q,
                    sumpy_knl=tk,
                    source_box_level=leaf_level,
                    queue=queue,
                    build_config=build_cfg,
                    **kkw,
                )
                tbl_dict[repr(tk)] = tbl
            tree_indep = FPNDSumpyTreeIndependentDataForWrangler(
                ctx,
                multipole_expansion_factory=lambda order, use_rscale=True, b=base: (
                    sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                        b, order, use_rscale=use_rscale
                    )
                ),
                local_expansion_factory=lambda order, use_rscale=True, b=base: (
                    sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                        b, order, use_rscale=use_rscale
                    )
                ),
                target_kernels=tknls,
            )
            wrangler = FPNDSumpyExpansionWrangler(
                tree_indep,
                queue,
                trav,
                np.float64,
                l2o,
                tbl_dict,
                q,
                kernel_extra_kwargs=kkw,
                pde_conforming=True,
            )
            assert wrangler._pde_conforming_engine is not None
            return wrangler

        # Diagonal blocks G_{00} * f_x and G_{11} * f_y
        for ic in range(2):
            base = sk.StokesletKernel(2, ic, ic)
            wrangler = _make_wrangler(base, [base, sk.AxisTargetDerivative(ic, base)])
            f_dev, sw_dev = forces[ic]
            out = drive_volume_fmm(trav, wrangler, sw_dev, f_dev)
            u_num[ic] += out[0].get(queue)
            du_diag[ic] += out[1].get(queue)

        # Symmetric off-diagonal block G_{01} (= G_{10}) evaluated on both f_y and f_x
        g01 = sk.StokesletKernel(2, 0, 1)
        w01 = _make_wrangler(
            g01,
            [g01, sk.AxisTargetDerivative(0, g01), sk.AxisTargetDerivative(1, g01)],
        )
        out_fy = drive_volume_fmm(trav, w01, forces[1][1], forces[1][0])
        u_num[0] += out_fy[0].get(queue)
        du_diag[0] += out_fy[1].get(queue)
        out_fx = drive_volume_fmm(trav, w01, forces[0][1], forces[0][0])
        u_num[1] += out_fx[0].get(queue)
        du_diag[1] += out_fx[2].get(queue)

    u_exact_vec = np.concatenate([ux_ex, uy_ex])
    u_num_vec = np.concatenate([u_num[0], u_num[1]])
    rel_vel_err = float(np.linalg.norm(u_num_vec - u_exact_vec)) / float(
        np.linalg.norm(u_exact_vec)
    )
    div_u = du_diag[0] + du_diag[1]
    grad_scale = float(np.linalg.norm(du_diag[0]) + np.linalg.norm(du_diag[1]))
    rel_div = float(np.linalg.norm(div_u)) / max(grad_scale, 1e-30)

    print(
        f"2D Stokes volume potential (q={q}, level={level}, npts={pts.shape[1]}, "
        f"mu={mu}, fmm_order={fmm_order}):"
    )
    print(f"  velocity rel L2 error  = {rel_vel_err:.3e}")
    print(f"  incompressibility div  = {rel_div:.3e}")

    assert rel_vel_err < (5e-3 if smoke else 1e-3)
    assert rel_div < 1e-10


if __name__ == "__main__":
    main()
