# SPDX-License-Identifier: MIT
"""Adaptive 2:1-balanced refinement for a 2D Laplace source with local features.

Compares a uniform :class:`~volumential.mesh.BoxTree` against an adaptive tree
built with :func:`~volumential.mesh.adapt_boxtree` under the same leaf budget,
evaluating both volume potentials through
:class:`~volumential.VolumePotentialSource` and :func:`~volumential.V`.

The manufactured solution is the two-scale Gaussian sum

    u(x) = exp(-400 |x - c1|^2) + 0.5 exp(-6400 |x - c2|^2),

with ``f = -Laplacian(u)`` on ``[-0.5, 0.5]^2``.  Set
``VOLUMENTIAL_EXAMPLE_SMOKE=1`` for a compact configuration, and
``VOLUMENTIAL_GALLERY_OUTPUT_DIR`` to write ``laplace2d_adaptive.svg``.
"""

from __future__ import annotations

import logging
import os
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
from volumential.kernels.gaussian import (
    GaussianComponent,
    GaussianMixture,
    evaluate_gaussian_laplacian_power,
    evaluate_gaussian_mixture,
)
from volumential.mesh import BoxTree, adapt_boxtree


logger = logging.getLogger(__name__)

DIM = 2
LOWER, UPPER = -0.5, 0.5
GAUSSIANS = (
    (1.0, 400.0, (-0.15, -0.1)),
    (0.5, 6400.0, (0.22, 0.2)),
)
REFINE_FRACTION = 0.5

_GALLERY_RC = {
    "svg.hashsalt": "volumential-laplace2d-adaptive",
    "svg.fonttype": "path",
    "font.size": 12,
}
_GALLERY_SAVE_KWARGS = {
    "dpi": 150,
    "metadata": {"Date": None, "Creator": None},
}


def _is_smoke_mode() -> bool:
    return os.environ.get("VOLUMENTIAL_EXAMPLE_SMOKE", "").lower() in {
        "1",
        "true",
        "yes",
    }


def _manufactured_mixture() -> GaussianMixture:
    return GaussianMixture(
        name="laplace2d-adaptive-twoscale",
        components=tuple(
            GaussianComponent(amplitude=amp, center=center, alpha=alpha)
            for amp, alpha, center in GAUSSIANS
        ),
    )


def _resolution_marker(
    q_order: int,
    mixture: GaussianMixture,
):
    """Build a Legendre top-mode leaf refinement marker for ``adapt_boxtree``."""
    gauss_nodes, gauss_weights = np.polynomial.legendre.leggauss(q_order)
    ref_grid = np.stack(
        np.meshgrid(gauss_nodes, gauss_nodes, indexing="ij"), axis=-1
    )
    vander = np.polynomial.legendre.legvander(gauss_nodes, q_order - 1)
    transform = (vander * gauss_weights[:, None]).T
    transform *= (np.arange(q_order) + 0.5)[:, None]

    def marker(tree: BoxTree) -> np.ndarray:
        centers = tree.leaf_centers.T  # (n_leaves, 2)
        sides = tree.leaf_extents
        pts = centers[:, None, None, :] + 0.5 * sides[:, None, None, None] * ref_grid
        vals = -evaluate_gaussian_laplacian_power(
            mixture, pts.reshape(-1, DIM), order=1
        ).reshape(-1, q_order, q_order)
        coeffs = np.einsum("mk,lkj,nj->lmn", transform, vals, transform)
        top_degree = np.abs(coeffs[:, -1, :]).sum(axis=1) + np.abs(
            coeffs[:, :-1, -1]
        ).sum(axis=1)
        indicator = top_degree * sides**DIM
        return indicator >= REFINE_FRACTION * indicator.max()

    return marker


def _make_uniform_boxtree(queue, n_levels: int) -> BoxTree:
    tree = BoxTree()
    tree.generate_uniform_boxtree(
        queue,
        nlevels=n_levels,
        root_extent=UPPER - LOWER,
        root_vertex=np.array([LOWER, LOWER], dtype=np.float64),
    )
    return tree


def _solve_on_tree(
    actx,
    boxtree: BoxTree,
    *,
    q_order: int,
    m_order: int,
    mixture: GaussianMixture,
    table_manager: NearFieldInteractionTableManager,
    build_config: DuffyBuildConfig,
) -> dict:
    """Evaluate the Laplace volume potential and accuracy metrics on *boxtree*."""
    vol_src = VolumePotentialSource.from_boxtree(
        actx,
        boxtree,
        q_order=q_order,
        fmm_order=m_order,
        table_manager=table_manager,
        build_config=build_config,
    )
    nodes = vol_src.density_discr.nodes()
    x_host = actx.to_numpy(flatten(nodes[0], actx))
    y_host = actx.to_numpy(flatten(nodes[1], actx))
    pts = np.vstack([x_host, y_host])

    f_host = -evaluate_gaussian_laplacian_power(mixture, pts, order=1)
    u_ref_host = evaluate_gaussian_mixture(mixture, pts)

    shape = nodes[0][0].shape
    dof_cls = type(nodes[0])
    f_dof = dof_cls(actx, (actx.from_numpy(f_host.reshape(shape)),))
    u_ref_dof = dof_cls(actx, (actx.from_numpy(u_ref_host.reshape(shape)),))

    u_dof = bind(vol_src, V(LaplaceKernel(DIM), sym.var("f")))(actx, f=f_dof)
    u_host = actx.to_numpy(flatten(u_dof, actx))

    rel_l2 = float(
        actx.to_numpy(
            pytential.norm(vol_src.density_discr, u_dof - u_ref_dof, p=2)
            / pytential.norm(vol_src.density_discr, u_ref_dof, p=2)
        )
    )
    leaf_levels = boxtree.leaf_levels
    return {
        "nodes": pts,
        "source": f_host,
        "approx": u_host,
        "reference": u_ref_host,
        "leaf_centers": boxtree.leaf_centers.T,
        "leaf_sides": boxtree.leaf_extents,
        "n_leaves": int(boxtree.n_active_boxes),
        "leaf_levels": (int(leaf_levels.min()), int(leaf_levels.max())),
        "n_boxes": int(vol_src.tree.nboxes),
        "max_error": float(np.max(np.abs(u_host - u_ref_host))),
        "rel_l2_error": rel_l2,
    }


def _leaf_sides_str(run: dict) -> str:
    coarsest, finest = (2**level for level in run["leaf_levels"])
    return f"1/{coarsest}" if coarsest == finest else f"1/{coarsest} to 1/{finest}"


def _report(label: str, run: dict) -> None:
    print(
        f"{label}: {run['n_leaves']} leaves with sides {_leaf_sides_str(run)}, "
        f"{run['n_boxes']} boxes, {run['nodes'].shape[1]} nodes"
    )
    print(f"  max |u_h - u| over the nodes = {run['max_error']:.3e}")
    print(f"  relative L2 error            = {run['rel_l2_error']:.3e}")


def _write_gallery_figure(output_dir: str | Path, results: dict, settings: dict):
    """Write the uniform-vs-adaptive comparison SVG figure."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import PatchCollection
        from matplotlib.colors import LogNorm, SymLogNorm
        from matplotlib.patches import Rectangle
        from matplotlib.tri import Triangulation
    except ImportError as exc:
        raise RuntimeError(
            "VOLUMENTIAL_GALLERY_OUTPUT_DIR is set, but matplotlib cannot be "
            "imported; install matplotlib to write the gallery figure"
        ) from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    source_scale = max(np.abs(run["source"]).max() for run in results.values())
    source_norm = SymLogNorm(
        linthresh=1e-2 * source_scale, vmin=-source_scale, vmax=source_scale
    )
    max_u = max(np.abs(run["reference"]).max() for run in results.values())
    err_floor = np.finfo(np.float64).eps * max_u
    err_top = max(run["max_error"] for run in results.values())
    err_norm = LogNorm(vmin=err_floor, vmax=max(err_top, 10 * err_floor))

    with plt.rc_context(_GALLERY_RC):
        figure, axes = plt.subplots(
            2, 2, figsize=(10.0, 9.6), constrained_layout=True
        )
        for column, (label, run) in enumerate(results.items()):
            triangulation = Triangulation(run["nodes"][0], run["nodes"][1])
            tree_axis = axes[0, column]
            source_artist = tree_axis.tripcolor(
                triangulation,
                run["source"],
                shading="gouraud",
                cmap="RdBu_r",
                norm=source_norm,
                rasterized=True,
            )
            corners = run["leaf_centers"] - 0.5 * run["leaf_sides"][:, None]
            tree_axis.add_collection(
                PatchCollection(
                    [
                        Rectangle(corner, side, side)
                        for corner, side in zip(
                            corners, run["leaf_sides"], strict=True
                        )
                    ],
                    facecolor="none",
                    edgecolor="0.15",
                    linewidth=0.5,
                )
            )
            tree_axis.set_title(
                f"{label.capitalize()} tree: {run['n_leaves']} leaves, "
                f"sides {_leaf_sides_str(run)}\n"
                f"source $f$ at its {run['nodes'].shape[1]} nodes"
            )

            error_axis = axes[1, column]
            error_artist = error_axis.tripcolor(
                triangulation,
                np.maximum(np.abs(run["approx"] - run["reference"]), err_floor),
                shading="gouraud",
                cmap="magma",
                norm=err_norm,
                rasterized=True,
            )
            error_axis.set_title(
                f"{label.capitalize()} tree: $|u_h - u|$ at the nodes\n"
                f"max {run['max_error']:.1e}, "
                f"relative $L^2$ {run['rel_l2_error']:.1e}"
            )

            for axis in (tree_axis, error_axis):
                axis.set_xlim(LOWER, UPPER)
                axis.set_ylim(LOWER, UPPER)
                axis.set_aspect("equal", adjustable="box")
                axis.set_xlabel("x")
                axis.set_ylabel("y")

        figure.colorbar(
            source_artist,
            ax=axes[0, :],
            shrink=0.82,
            label="$f$ (symmetric log scale)",
        )
        figure.colorbar(
            error_artist,
            ax=axes[1, :],
            shrink=0.82,
            label=r"$|u_h - u|$ (log scale, floor $\epsilon \max|u|$)",
        )
        terms = " + ".join(
            ("" if amplitude == 1 else rf"{amplitude:g}\,")
            + rf"e^{{-{alpha:g}|x - c_{i}|^2}}"
            for i, (amplitude, alpha, _) in enumerate(GAUSSIANS, start=1)
        )
        centers = ", ".join(
            f"$c_{i}$ = ({cx:g}, {cy:g})"
            for i, (_, _, (cx, cy)) in enumerate(GAUSSIANS, start=1)
        )
        figure.suptitle(
            f"examples/laplace2d_adaptive.py, {settings['mode']} settings: "
            f"q = {settings['q_order']}, multipole order {settings['m_order']}\n"
            rf"$f = -\Delta u$, $u = {terms}$, {centers}"
        )
        path = output_dir / "laplace2d_adaptive.svg"
        figure.savefig(path, **_GALLERY_SAVE_KWARGS)
        plt.close(figure)

    return path


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    smoke_mode = _is_smoke_mode()

    if smoke_mode:
        q_order, n_levels, m_order = 3, 3, 8
    else:
        q_order, n_levels, m_order = 9, 5, 20

    table_filename = (
        "nft_laplace2d_unit_smoke.sqlite"
        if smoke_mode
        else "nft_laplace2d_unit.sqlite"
    )
    print("Using table cache:", table_filename)

    actx = create_array_context()
    mixture = _manufactured_mixture()
    build_config = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=8 if smoke_mode else 50,
        radial_quad_order=21 if smoke_mode else 100,
    )
    table_manager = NearFieldInteractionTableManager(
        table_filename, root_extent=UPPER - LOWER, queue=actx.queue
    )

    uniform_tree = _make_uniform_boxtree(actx.queue, n_levels)
    root_tree = _make_uniform_boxtree(actx.queue, 1)
    adaptive_tree, npasses = adapt_boxtree(
        root_tree,
        _resolution_marker(q_order, mixture),
        max_leaves=uniform_tree.n_active_boxes,
    )

    results = {}
    for label, tree in (("uniform", uniform_tree), ("adaptive", adaptive_tree)):
        results[label] = _solve_on_tree(
            actx,
            tree,
            q_order=q_order,
            m_order=m_order,
            mixture=mixture,
            table_manager=table_manager,
            build_config=build_config,
        )
        _report(f"{label} tree", results[label])
    print(f"adaptive refinement passes: {npasses}")

    for extra_levels in (1, 2):
        finer_tree = _make_uniform_boxtree(actx.queue, n_levels + extra_levels)
        finer_run = _solve_on_tree(
            actx,
            finer_tree,
            q_order=q_order,
            m_order=m_order,
            mixture=mixture,
            table_manager=table_manager,
            build_config=build_config,
        )
        _report("finer uniform tree", finer_run)

    gallery_output_dir = os.environ.get("VOLUMENTIAL_GALLERY_OUTPUT_DIR")
    if gallery_output_dir:
        path = _write_gallery_figure(
            gallery_output_dir,
            results,
            {
                "mode": "smoke" if smoke_mode else "full",
                "q_order": q_order,
                "m_order": m_order,
            },
        )
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
