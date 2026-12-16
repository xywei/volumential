# SPDX-License-Identifier: MIT
"""Dual-Space Multilevel Kernel-Splitting (DMK) multi-kernel and volume example.

Demonstrates Volumential's portable transformed-Loopy DMK solvers across:

1. All five point-kernel DMK families on 2D and 3D boxtrees via
   :class:`~volumential.dmk.DMKBoxTreeSolver` (Laplace, Yukawa, Stokes,
   Helmholtz, and 3D dyadic Maxwell), verified against direct free-space
   summation and CPU/GPU Loopy transform parity.
2. High-level volume-integral DMK through
   :class:`~volumential.VolumePotentialSource` and :func:`~volumential.V` on
   both uniform and 2:1-balanced adaptive boxtrees, comparing:

   - ``backend="dmk"`` (fused precomputed List 1 near-field table + DMK), and
   - ``backend="box_dmk"`` (table-free Box-DMK volume solver).

   When optional Flatiron libraries are installed, :class:`VolumePotentialSource`
   also supports ``backend="flatiron_pdmk"`` (alias ``"pydmk"``) and
   ``backend="flatiron_bdmk"`` (alias ``"bdmk"``) with the exact same symbolic
   expression.

Run with ``VOLUMENTIAL_EXAMPLE_SMOKE=1`` (or ``--smoke``) for a fast check.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
from arraycontext import flatten

import pytential
from pytential import bind, sym
from sumpy.kernel import LaplaceKernel

from volumential import (
    DuffyBuildConfig,
    NearFieldInteractionTableManager,
    V,
    VolumePotentialSource,
    create_array_context,
)
from volumential.dmk import (
    DMKBoxTreeSolver,
    HelmholtzDMKKernel,
    LaplaceDMKKernel,
    MaxwellDMKKernel,
    StokesDMKKernel,
    YukawaDMKKernel,
    select_dmk_parameters,
)
from volumential.kernels.gaussian import (
    GaussianComponent,
    GaussianMixture,
    evaluate_gaussian_laplacian_power,
    evaluate_gaussian_mixture,
)
from volumential.mesh import BoxTree, adapt_boxtree


def _is_smoke_mode() -> bool:
    return os.environ.get("VOLUMENTIAL_EXAMPLE_SMOKE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _direct_free_space_sum(
    kernel, pts: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Evaluate exact direct free-space sum excluding self-interactions."""
    n_pts = pts.shape[0]
    out_dtype = np.complex128 if kernel.is_complex else np.float64
    w_2d = weights.reshape(1, n_pts) if weights.ndim == 1 else weights
    out = np.zeros((kernel.n_out, n_pts), dtype=out_dtype)

    for i in range(n_pts):
        dx = (pts[i][None, :] - pts).T
        mask = np.ones(n_pts, dtype=bool)
        mask[i] = False
        k_raw = kernel.eval_free_space(dx[:, mask])
        if kernel.n_in == 1 and kernel.n_out == 1:
            out[0, i] = np.dot(k_raw, w_2d[0, mask])
        else:
            out[:, i] = np.einsum("oij,ij->o", k_raw, w_2d[:, mask])
    return out.reshape(n_pts) if weights.ndim == 1 and kernel.n_out == 1 else out


def _run_multikernel_suite(
    actx, *, smoke: bool, selected: list[str] | None
) -> None:
    """Verify DMKBoxTreeSolver across Laplace, Yukawa, Stokes, Helmholtz, Maxwell."""
    eps_std = 1e-6 if smoke else 1e-8
    n2 = 3 if smoke else 4
    cases = [
        ("laplace-2d", LaplaceDMKKernel(2), n2, 3, eps_std),
        ("yukawa-2d", YukawaDMKKernel(2, lam=1.7), n2, 3, eps_std),
        ("stokes-2d", StokesDMKKernel(2), n2, 3, eps_std),
        ("helmholtz-2d", HelmholtzDMKKernel(2, k=2.3), n2, 3, eps_std),
        ("laplace-3d", LaplaceDMKKernel(3), 2, 2, eps_std),
        ("yukawa-3d", YukawaDMKKernel(3, lam=1.7), 2, 2, eps_std),
        ("stokes-3d", StokesDMKKernel(3), 2, 2, eps_std),
        ("helmholtz-3d", HelmholtzDMKKernel(3, k=2.3), 2, 2, eps_std),
        ("maxwell-3d", MaxwellDMKKernel(k=2.3), 2, 2, 1e-5 if smoke else 1e-7),
    ]
    if selected:
        valid_names = {c[0] for c in cases}
        unknown = [name for name in selected if name not in valid_names]
        if unknown:
            raise ValueError(
                f"unknown kernel name(s): {', '.join(unknown)}; "
                f"valid choices are: {', '.join(c[0] for c in cases)}"
            )
        allowed = set(selected)
        cases = [c for c in cases if c[0] in allowed]

    print("\n=== Part 1: DMKBoxTreeSolver across all 5 kernel families ===")
    print(
        f"{'Kernel':<14} {'Dim':>3} {'N_pts':>6} "
        f"{'RelErr vs Direct':>18} {'CPU/GPU Parity':>16}"
    )
    print("-" * 64)

    queue = actx.queue
    rng = np.random.default_rng(42)
    for name, kernel, n_levels, q_order, eps in cases:
        dim = kernel.dim
        vol_src = VolumePotentialSource.from_box(
            actx,
            q_order=q_order,
            nlevels=n_levels,
            bbox=tuple((-0.5, 0.5) for _ in range(dim)),
        )
        tree = vol_src.tree
        trav = vol_src.traversal
        max_lev = int(np.max(tree.box_levels.get(queue)))
        plan = select_dmk_parameters(
            dim, kernel, float(tree.root_extent), max_lev, eps=eps
        )
        solver = DMKBoxTreeSolver(
            queue, tree, kernel, plan, trav=trav, q_order=q_order
        )

        n_pts = int(tree.nsources)
        dtype = np.complex128 if kernel.is_complex else np.float64
        weights = (
            rng.standard_normal(n_pts).astype(dtype)
            if kernel.n_in == 1
            else rng.standard_normal((kernel.n_in, n_pts)).astype(dtype)
        )

        u_cpu = solver.evaluate(weights, in_tree_order=True, transform="cpu")
        u_gpu = solver.evaluate(weights, in_tree_order=True, transform="gpu")
        pts = np.vstack([c.get(queue) for c in tree.sources]).T
        u_ref = _direct_free_space_sum(kernel, pts, weights)

        rel_err = float(np.linalg.norm(u_cpu - u_ref) / np.linalg.norm(u_ref))
        parity = float(
            np.linalg.norm(u_cpu - u_gpu) / max(float(np.linalg.norm(u_cpu)), 1e-300)
        )
        print(f"{name:<14} {dim:>3d} {n_pts:>6d} {rel_err:>18.3e} {parity:>16.3e}")
        tol = 1e-5 if name == "maxwell-3d" and smoke else 1e-6
        assert rel_err < tol, f"{name}: rel_err={rel_err:.3e} >= {tol:.1e}"
        assert parity < 1e-12, f"{name}: CPU/GPU parity={parity:.3e} >= 1e-12"


def _run_volume_potential_demo(
    actx, *, smoke: bool, table_path: Path | None
) -> None:
    """Evaluate 2D uniform & adaptive Laplace volume potentials via dmk & box_dmk."""
    dim = 2
    q_order = 4 if smoke else 6
    n_levels = 4 if smoke else 5
    eps = 1e-7 if smoke else 1e-9
    alpha = 80.0
    mixture = GaussianMixture(
        name="dmk-laplace2d-gaussian",
        components=(
            GaussianComponent(amplitude=1.0, center=(0.0, 0.0), alpha=alpha),
        ),
    )
    build_cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=12 if smoke else 24,
        radial_quad_order=29 if smoke else 45,
    )
    expr = V(LaplaceKernel(dim), sym.var("f"))

    def _solve_tree(
        label: str,
        boxtree: BoxTree,
        table_manager: NearFieldInteractionTableManager,
    ) -> None:
        src_dmk = VolumePotentialSource.from_boxtree(
            actx,
            boxtree,
            q_order=q_order,
            backend="dmk",
            dmk_eps=eps,
            table_manager=table_manager,
            build_config=build_cfg,
        )
        src_box_dmk = src_dmk.copy(backend="box_dmk")

        nodes = src_dmk.density_discr.nodes()
        pts = np.vstack(
            [actx.to_numpy(flatten(nodes[ax], actx)) for ax in range(dim)]
        )
        f_host = -evaluate_gaussian_laplacian_power(mixture, pts, order=1)
        u_exact_host = evaluate_gaussian_mixture(mixture, pts)

        shape = nodes[0][0].shape
        dof_cls = type(nodes[0])
        f_dof = dof_cls(actx, (actx.from_numpy(f_host.reshape(shape)),))
        u_exact_dof = dof_cls(actx, (actx.from_numpy(u_exact_host.reshape(shape)),))

        u_dmk = bind(src_dmk, expr)(actx, f=f_dof)
        u_box_dmk = bind(src_box_dmk, expr)(actx, f=f_dof)

        discr = src_dmk.density_discr
        ref_norm = pytential.norm(discr, u_exact_dof, p=2)
        rel_dmk = float(
            actx.to_numpy(pytential.norm(discr, u_dmk - u_exact_dof, p=2) / ref_norm)
        )
        rel_box_dmk = float(
            actx.to_numpy(
                pytential.norm(discr, u_box_dmk - u_exact_dof, p=2) / ref_norm
            )
        )
        parity = float(
            actx.to_numpy(pytential.norm(discr, u_box_dmk - u_dmk, p=2) / ref_norm)
        )
        print(
            f"{label:<22} leaves={boxtree.n_active_boxes:>4d} "
            f"pts={src_dmk.ndofs:>5d} dmk={rel_dmk:.3e} "
            f"box_dmk={rel_box_dmk:.3e} parity={parity:.3e}"
        )
        tol = 1e-3 if smoke else 1e-6
        assert rel_dmk < tol
        assert rel_box_dmk < tol
        assert parity < (1e-4 if smoke else 1e-6)

    print("\n=== Part 2: Volume-integral DMK vs table-free Box-DMK (2D Laplace) ===")

    def _run_with_db(db_file: Path) -> None:
        try:
            manager = NearFieldInteractionTableManager(
                str(db_file), root_extent=1.0, queue=actx.queue
            )
        except RuntimeError as exc:
            if "root_extent" in str(exc):
                raise RuntimeError(
                    f"{exc}. This demo uses root_extent=1.0 on [-0.5, 0.5]^2; "
                    "pass a fresh --table-cache path rather than a legacy "
                    "extent-2.0 cache."
                ) from exc
            raise

        with manager:
            uni_tree = BoxTree()
            uni_tree.generate_uniform_boxtree(
                actx.queue,
                nlevels=n_levels,
                root_extent=1.0,
                root_vertex=np.array([-0.5, -0.5], dtype=np.float64),
            )
            _solve_tree("2D uniform Laplace", uni_tree, manager)

            base_adp = BoxTree()
            base_adp.generate_uniform_boxtree(
                actx.queue,
                nlevels=3,
                root_extent=1.0,
                root_vertex=np.array([-0.5, -0.5], dtype=np.float64),
            )

            def mark_near_origin(tree: BoxTree) -> np.ndarray:
                dists = np.linalg.norm(tree.leaf_centers, axis=0)
                cutoff = np.quantile(dists, 0.25)
                return dists <= cutoff

            adp_tree, _ = adapt_boxtree(
                base_adp, mark_near_origin, max_passes=2 if smoke else 3
            )
            _solve_tree("2D adaptive Laplace", adp_tree, manager)

    if table_path is not None:
        _run_with_db(table_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            _run_with_db(Path(td) / "nft_dmk_laplace2d.sqlite")


def main() -> None:
    """CLI entrypoint for the DMK multi-kernel and volume-potential example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use fast smoke settings (also enabled via VOLUMENTIAL_EXAMPLE_SMOKE).",
    )
    parser.add_argument(
        "--kernels",
        nargs="+",
        choices=[
            "laplace-2d",
            "yukawa-2d",
            "stokes-2d",
            "helmholtz-2d",
            "laplace-3d",
            "yukawa-3d",
            "stokes-3d",
            "helmholtz-3d",
            "maxwell-3d",
        ],
        default=None,
        help="Subset of kernel names for Part 1 (e.g., laplace-2d maxwell-3d).",
    )
    parser.add_argument(
        "--table-cache",
        type=Path,
        default=None,
        help=(
            "Optional SQLite path for caching the 2D Laplace near-field table "
            "(uses root_extent=1.0; use a fresh path rather than a legacy "
            "extent-2.0 cache)."
        ),
    )
    args = parser.parse_args()
    smoke = args.smoke or _is_smoke_mode()

    actx = create_array_context()
    dev = actx.queue.device
    print(f"OpenCL device: {dev.name} ({dev.platform.name}) | smoke={smoke}")

    _run_multikernel_suite(actx, smoke=smoke, selected=args.kernels)
    _run_volume_potential_demo(actx, smoke=smoke, table_path=args.table_cache)
    print("\nAll DMK checks passed.")


if __name__ == "__main__":
    main()
