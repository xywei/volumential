# SPDX-License-Identifier: MIT
"""Dual-Space Multilevel Kernel-Splitting (DMK) multi-kernel and volume example.

Demonstrates Volumential's portable transformed-Loopy DMK solver across:

1. All five DMK kernel families on 2D and 3D boxtrees
   (:class:`~volumential.dmk.LaplaceDMKKernel`,
   :class:`~volumential.dmk.YukawaDMKKernel`,
   :class:`~volumential.dmk.StokesDMKKernel`,
   :class:`~volumential.dmk.HelmholtzDMKKernel`, and 3D dyadic
   :class:`~volumential.dmk.MaxwellDMKKernel`), verified against direct
   free-space summation and CPU/GPU Loopy transform parity.
2. End-to-end 2D volume-integral DMK wired to Volumential's precomputed
   List 1 table via :func:`~volumential.dmk.make_volume_dmk_solver`, evaluated
   on both uniform and 2:1 graded adaptive boxtrees against an exact Gaussian
   manufactured solution.

Run with ``VOLUMENTIAL_EXAMPLE_SMOKE=1`` for a quick correctness check (~10 s
on CPU), or without it for higher accuracy and finer meshes.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np

import pyopencl as cl

from volumential.dmk import (
    DMKBoxTreeSolver,
    HelmholtzDMKKernel,
    LaplaceDMKKernel,
    MaxwellDMKKernel,
    StokesDMKKernel,
    YukawaDMKKernel,
    make_volume_dmk_solver,
    select_dmk_parameters,
)
from volumential.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.nearfield_potential_table import DuffyBuildConfig
from volumential.table_manager import NearFieldInteractionTableManager


def _is_smoke_mode() -> bool:
    """Return True when ``VOLUMENTIAL_EXAMPLE_SMOKE`` selects fast smoke mode."""
    return os.environ.get("VOLUMENTIAL_EXAMPLE_SMOKE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _direct_free_space_sum(kernel, pts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Evaluate exact direct free-space sum excluding self-interactions."""
    n_pts = pts.shape[0]
    out_dtype = np.complex128 if kernel.is_complex else np.float64
    w_2d = weights.reshape(1, n_pts) if weights.ndim == 1 else weights
    out = np.zeros((kernel.n_out, n_pts), dtype=out_dtype)

    for i in range(n_pts):
        dx = (pts[i][None, :] - pts).T  # (dim, n_pts)
        mask = np.ones(n_pts, dtype=bool)
        mask[i] = False
        k_raw = kernel.eval_free_space(dx[:, mask])
        if kernel.n_in == 1 and kernel.n_out == 1:
            out[0, i] = np.dot(k_raw, w_2d[0, mask])
        else:
            out[:, i] = np.einsum("oij,ij->o", k_raw, w_2d[:, mask])
    return out.reshape(n_pts) if weights.ndim == 1 and kernel.n_out == 1 else out


def _run_multikernel_suite(
    ctx: cl.Context,
    queue: cl.CommandQueue,
    *,
    smoke: bool,
    selected: list[str] | None,
) -> None:
    """Verify DMKBoxTreeSolver across Laplace, Yukawa, Stokes, Helmholtz, Maxwell."""
    cases = [
        ("laplace-2d", LaplaceDMKKernel(2), 3 if smoke else 4, 3, 1e-6 if smoke else 1e-8),
        ("yukawa-2d", YukawaDMKKernel(2, lam=1.7), 3 if smoke else 4, 3, 1e-6 if smoke else 1e-8),
        ("stokes-2d", StokesDMKKernel(2), 3 if smoke else 4, 3, 1e-6 if smoke else 1e-8),
        ("helmholtz-2d", HelmholtzDMKKernel(2, k=2.3), 3 if smoke else 4, 3, 1e-6 if smoke else 1e-8),
        ("laplace-3d", LaplaceDMKKernel(3), 2, 2, 1e-6 if smoke else 1e-8),
        ("yukawa-3d", YukawaDMKKernel(3, lam=1.7), 2, 2, 1e-6 if smoke else 1e-8),
        ("stokes-3d", StokesDMKKernel(3), 2, 2, 1e-6 if smoke else 1e-8),
        ("helmholtz-3d", HelmholtzDMKKernel(3, k=2.3), 2, 2, 1e-6 if smoke else 1e-8),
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
    print(f"{'Kernel':<14} {'Dim':>3} {'N_pts':>6} {'RelErr vs Direct':>18} {'CPU/GPU Parity':>16}")
    print("-" * 64)

    rng = np.random.default_rng(42)
    for name, kernel, n_levels, q_order, eps in cases:
        dim = kernel.dim
        mesh = (MeshGen2D if dim == 2 else MeshGen3D)(
            q_order, n_levels, a=-0.5, b=0.5, queue=queue
        )
        _, _, tree, trav = build_geometry_info(
            ctx, queue, dim, q_order, mesh, a=-0.5, b=0.5
        )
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
    ctx: cl.Context,
    queue: cl.CommandQueue,
    *,
    smoke: bool,
    table_path: Path | None,
) -> None:
    """Evaluate 2D uniform and 2:1 graded adaptive Laplace volume potentials."""
    dim = 2
    q_order = 4 if smoke else 6
    n_levels = 4 if smoke else 5
    eps = 1e-7 if smoke else 1e-10
    alpha = 80.0
    a, b = -0.5, 0.5

    def _solve_mesh(label: str, mesh: MeshGen2D, nftable) -> None:
        pts = mesh.get_q_points()
        w_np = mesh.get_q_weights()
        r2 = np.sum(pts * pts, axis=1)
        u_exact = np.exp(-alpha * r2)
        f_src = (4.0 * alpha - 4.0 * alpha * alpha * r2) * u_exact

        _, _, tree, trav = build_geometry_info(
            ctx, queue, dim, q_order, mesh, a=a, b=b
        )
        solver = make_volume_dmk_solver(
            queue,
            tree,
            trav,
            LaplaceDMKKernel(dim),
            nftable,
            eps=eps,
            quad_order=q_order,
        )
        u_dmk = solver.evaluate(f_src, q_weights=w_np, transform="cpu")
        u_dmk_gpu = solver.evaluate(f_src, q_weights=w_np, transform="gpu")

        max_err = float(np.max(np.abs(u_dmk - u_exact)))
        rel_l2 = float(np.linalg.norm(u_dmk - u_exact) / np.linalg.norm(u_exact))
        parity = float(np.max(np.abs(u_dmk - u_dmk_gpu)))
        n_leaves = int(np.count_nonzero(tree.box_target_counts_nonchild.get(queue)))
        print(
            f"{label:<22} leaves={n_leaves:>4d} pts={pts.shape[0]:>5d} "
            f"max_err={max_err:.3e} rel_l2={rel_l2:.3e} cpu/gpu={parity:.3e}"
        )
        assert rel_l2 < (1e-3 if smoke else 1e-7)
        assert parity < 1e-12

    print("\n=== Part 2: Volume-integral DMK (fused List 1 table, 2D Laplace) ===")
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=12 if smoke else 24,
        radial_quad_order=29 if smoke else 45,
    )

    def _run_with_db(db_file: Path) -> None:
        with NearFieldInteractionTableManager(
            str(db_file), root_extent=2.0, queue=queue
        ) as tm:
            nftable, _ = tm.get_table(
                dim, "Laplace", q_order, queue=queue, build_config=cfg
            )

        mesh_uni = MeshGen2D(q_order, n_levels, a=a, b=b, queue=queue)
        _solve_mesh("2D uniform Laplace", mesh_uni, nftable)

        mesh_adp = MeshGen2D(q_order, 3, a=a, b=b, queue=queue)
        for _ in range(2 if smoke else 3):
            centers = mesh_adp.get_cell_centers()
            dist = np.linalg.norm(centers, axis=1)
            mesh_adp.update_mesh(
                -dist, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0
            )
        _solve_mesh("2D adaptive Laplace", mesh_adp, nftable)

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
        help="Use fast smoke settings (also enabled by VOLUMENTIAL_EXAMPLE_SMOKE=1).",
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
        help="Optional subset of kernel names for Part 1 (e.g., laplace-2d maxwell-3d).",
    )
    parser.add_argument(
        "--table-cache",
        type=Path,
        default=None,
        help="Optional SQLite path for caching the 2D Laplace near-field table.",
    )
    args = parser.parse_args()
    smoke = args.smoke or _is_smoke_mode()

    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    dev = queue.device
    if not dev.double_fp_config:
        raise RuntimeError(f"DMK example requires an fp64 OpenCL device; got {dev.name}")
    print(f"OpenCL device: {dev.name} ({dev.platform.name}) | smoke={smoke}")

    _run_multikernel_suite(ctx, queue, smoke=smoke, selected=args.kernels)
    _run_volume_potential_demo(ctx, queue, smoke=smoke, table_path=args.table_cache)
    print("\nAll DMK checks passed.")


if __name__ == "__main__":
    main()
