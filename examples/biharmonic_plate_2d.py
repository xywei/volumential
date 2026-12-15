# SPDX-License-Identifier: MIT
"""2D Biharmonic volume potential comparing standard vs PDE-conforming acceleration.

Evaluates the free-space 2D biharmonic volume potential

    u(x) = int_{[-1, 1]^2} G_bih(x - y) f(y) dy,   Delta^2 u = f,

for a smooth compactly supported Gaussian exact solution u(x) = exp(-alpha r^2)
using Sumpy's ``LinearPDEConformingVolumeTaylor`` expansions, comparing the
standard near-field/far-field path (``pde_conforming=False``) against
PDE-conforming leaf acceleration (``pde_conforming=True``).

Set ``VOLUMENTIAL_EXAMPLE_SMOKE=1`` for a lighter run.
"""

from __future__ import annotations

import os
import tempfile
import time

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


def _exact_biharmonic_gaussian_2d(
    pts: np.ndarray, alpha: float = 32.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(f = Delta^2 u, u)`` for ``u(x) = exp(-alpha * |x|^2)`` in 2D."""
    r2 = np.sum(pts * pts, axis=0)
    u = np.exp(-alpha * r2)
    f = (16.0 * (alpha**2) * ((alpha * r2) ** 2 - 4.0 * alpha * r2 + 2.0)) * u
    return f, u


def main() -> None:
    smoke = os.environ.get("VOLUMENTIAL_EXAMPLE_SMOKE", "").lower() in {
        "1",
        "true",
        "yes",
    }
    q = 5 if smoke else 6
    level = 4
    fmm_order = 6 if smoke else 8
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

    f_np, u_exact = _exact_biharmonic_gaussian_2d(pts, alpha=alpha)
    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * weights)

    knl = sk.BiharmonicKernel(2)
    build_cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=14,
        radial_quad_order=30,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tm = NearFieldInteractionTableManager(
            os.path.join(tmpdir, "biharmonic_2d.sqlite"),
            root_extent=2.0,
            queue=queue,
        )
        tbl, _ = tm.get_table(
            2,
            repr(knl),
            q_order=q,
            sumpy_knl=knl,
            source_box_level=leaf_level,
            queue=queue,
            build_config=build_cfg,
        )

    tree_indep = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda order, use_rscale=True: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                knl, order, use_rscale=use_rscale
            )
        ),
        local_expansion_factory=lambda order, use_rscale=True: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                knl, order, use_rscale=use_rscale
            )
        ),
        target_kernels=[knl],
    )
    l2o = lambda _k, _o, _t, _lev: fmm_order  # noqa: E731

    wrangler_std = FPNDSumpyExpansionWrangler(
        tree_indep, queue, trav, np.float64, l2o, {repr(knl): tbl}, q, pde_conforming=False
    )
    wrangler_pde = FPNDSumpyExpansionWrangler(
        tree_indep, queue, trav, np.float64, l2o, {repr(knl): tbl}, q, pde_conforming=True
    )
    assert wrangler_pde._pde_conforming_engine is not None

    # Warm up and time both solvers
    u_std = drive_volume_fmm(trav, wrangler_std, sw_dev, f_dev)[0].get(queue)
    u_pde = drive_volume_fmm(trav, wrangler_pde, sw_dev, f_dev)[0].get(queue)

    t0 = time.perf_counter()
    u_std = drive_volume_fmm(trav, wrangler_std, sw_dev, f_dev)[0].get(queue)
    queue.finish()
    t_std = time.perf_counter() - t0

    t0 = time.perf_counter()
    u_pde = drive_volume_fmm(trav, wrangler_pde, sw_dev, f_dev)[0].get(queue)
    queue.finish()
    t_pde = time.perf_counter() - t0

    nrm_ex = float(np.linalg.norm(u_exact))
    err_std = float(np.linalg.norm(u_std - u_exact)) / nrm_ex
    err_pde = float(np.linalg.norm(u_pde - u_exact)) / nrm_ex
    diff_rel = float(np.linalg.norm(u_pde - u_std)) / float(np.linalg.norm(u_std))

    print(
        f"2D Biharmonic (q={q}, level={level}, npts={pts.shape[1]}, "
        f"fmm_order={fmm_order}):"
    )
    print(f"  standard       rel L2 error = {err_std:.3e}  (warm {t_std * 1e3:.1f} ms)")
    print(f"  pde_conforming rel L2 error = {err_pde:.3e}  (warm {t_pde * 1e3:.1f} ms)")
    print(f"  pde_conforming vs standard  = {diff_rel:.3e}")

    tol = 5e-3 if smoke else 5e-4
    assert err_std < tol
    assert err_pde < tol


if __name__ == "__main__":
    main()
