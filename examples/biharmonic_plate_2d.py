# SPDX-License-Identifier: MIT
"""2D Biharmonic volume potential comparing standard vs PDE-conforming acceleration.

Evaluates the free-space 2D biharmonic volume potential

    u(x) = int_{[-1, 1]^2} G_bih(x - y) f(y) dy,   Delta^2 u = f,

for the smooth Gaussian ``u(x) = exp(-alpha |x|^2)`` using
:class:`~volumential.VolumePotentialSource` and :func:`~volumential.V`,
comparing the standard FMM path (``pde_conforming=False``) against
PDE-conforming leaf acceleration (``pde_conforming=True``).

Set ``VOLUMENTIAL_EXAMPLE_SMOKE=1`` for a lighter run.
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import numpy as np
from arraycontext import flatten

import pytential
from pytential import bind, sym
from sumpy.kernel import BiharmonicKernel

from volumential import (
    DuffyBuildConfig,
    V,
    VolumePotentialSource,
    create_array_context,
)
from volumential.kernels.gaussian import (
    GaussianComponent,
    GaussianMixture,
    evaluate_gaussian_laplacian_power,
    evaluate_gaussian_mixture,
)


def main() -> None:
    smoke = os.environ.get("VOLUMENTIAL_EXAMPLE_SMOKE", "").lower() in {
        "1",
        "true",
        "yes",
    }
    q_order = 5 if smoke else 6
    n_levels = 4
    fmm_order = 6 if smoke else 8
    alpha = 26.0

    actx = create_array_context()
    build_cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=14,
        radial_quad_order=30,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        cache_path = Path(tmpdir) / "biharmonic_2d.sqlite"
        src_std = VolumePotentialSource.from_box(
            actx,
            q_order=q_order,
            nlevels=n_levels,
            bbox=((-1.0, 1.0), (-1.0, 1.0)),
            fmm_order=fmm_order,
            pde_conforming=False,
            table_cache_path=cache_path,
            build_config=build_cfg,
        )
        src_pde = src_std.copy(pde_conforming=True)

        mixture = GaussianMixture(
            name="biharmonic2d-gaussian",
            components=(
                GaussianComponent(amplitude=1.0, center=(0.0, 0.0), alpha=alpha),
            ),
        )
        nodes = src_std.density_discr.nodes()
        pts = np.vstack(
            [actx.to_numpy(flatten(nodes[ax], actx)) for ax in range(2)]
        )
        f_host = evaluate_gaussian_laplacian_power(mixture, pts, order=2)
        u_exact_host = evaluate_gaussian_mixture(mixture, pts)

        shape = nodes[0][0].shape
        dof_cls = type(nodes[0])
        f_dof = dof_cls(actx, (actx.from_numpy(f_host.reshape(shape)),))
        u_exact_dof = dof_cls(actx, (actx.from_numpy(u_exact_host.reshape(shape)),))

        expr = V(BiharmonicKernel(2), sym.var("f"))
        op_std = bind(src_std, expr)
        op_pde = bind(src_pde, expr)

        # Warm up (compiles kernels and builds the cached near-field table)
        _ = op_std(actx, f=f_dof)
        _ = op_pde(actx, f=f_dof)
        actx.queue.finish()

        t0 = time.perf_counter()
        u_std = op_std(actx, f=f_dof)
        actx.queue.finish()
        t_std = time.perf_counter() - t0

        t0 = time.perf_counter()
        u_pde = op_pde(actx, f=f_dof)
        actx.queue.finish()
        t_pde = time.perf_counter() - t0

        discr = src_std.density_discr
        ref_norm = pytential.norm(discr, u_exact_dof, p=2)
        err_std = float(
            actx.to_numpy(pytential.norm(discr, u_std - u_exact_dof, p=2) / ref_norm)
        )
        err_pde = float(
            actx.to_numpy(pytential.norm(discr, u_pde - u_exact_dof, p=2) / ref_norm)
        )
        diff_rel = float(
            actx.to_numpy(
                pytential.norm(discr, u_pde - u_std, p=2)
                / pytential.norm(discr, u_std, p=2)
            )
        )

    print(
        f"2D Biharmonic (q={q_order}, nlevels={n_levels}, ndofs={src_std.ndofs}, "
        f"fmm_order={fmm_order}):"
    )
    print(
        f"  standard       rel L2 error = {err_std:.3e}  "
        f"(warm {t_std * 1e3:.1f} ms)"
    )
    print(
        f"  pde_conforming rel L2 error = {err_pde:.3e}  "
        f"(warm {t_pde * 1e3:.1f} ms)"
    )
    print(f"  pde_conforming vs standard  = {diff_rel:.3e}")

    tol = 5e-3 if smoke else 5e-4
    assert err_std < tol
    assert err_pde < tol


if __name__ == "__main__":
    main()
