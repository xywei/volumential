# SPDX-License-Identifier: MIT
"""2D Laplace volume potential on ``[-0.5, 0.5]^2``.

Evaluates the free-space Laplace volume potential for the manufactured source
``f = -Laplacian(u)`` with ``u(x) = exp(-alpha |x|^2)`` using
:class:`~volumential.VolumePotentialSource` and :func:`~volumential.V`.
Because ``exp(-40)`` is near machine precision at the box boundary for
``alpha = 160``, the truncated box integral matches the whole-space solution
``u`` to discretization and FMM accuracy.

Set ``VOLUMENTIAL_EXAMPLE_SMOKE=1`` for a quick run, and
``VOLUMENTIAL_GALLERY_OUTPUT_DIR`` to write the SVG gallery figures
(``laplace2d_overview.svg`` and ``laplace2d_tree.svg``).
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
from arraycontext import flatten

import pytential
from pytential import bind, sym
from sumpy.kernel import LaplaceKernel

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


logger = logging.getLogger(__name__)

_GALLERY_DPI = 150
_GALLERY_RC = {
    "svg.hashsalt": "volumential-laplace2d",
    "svg.fonttype": "path",
    "font.size": 12,
}
_GALLERY_SAVE_KWARGS = {
    "dpi": _GALLERY_DPI,
    "metadata": {"Date": None, "Creator": None},
}


def _is_smoke_mode() -> bool:
    return os.environ.get("VOLUMENTIAL_EXAMPLE_SMOKE", "").lower() in {
        "1",
        "true",
        "yes",
    }


def _write_gallery_figures(
    output_dir: Path,
    *,
    points: np.ndarray,
    source: np.ndarray,
    reference: np.ndarray,
    approx: np.ndarray,
    tree,
    settings: dict,
) -> list[Path]:
    """Write the overview and FMM-tree SVG figures for the documentation gallery."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm
        from matplotlib.tri import Triangulation
    except ImportError as exc:
        raise RuntimeError(
            "VOLUMENTIAL_GALLERY_OUTPUT_DIR is set, but matplotlib cannot be "
            "imported; install matplotlib to write the gallery figures"
        ) from exc

    from boxtree.visualization import TreePlotter

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x_coord, y_coord = points
    n_nodes = x_coord.size
    triangulation = Triangulation(x_coord, y_coord)
    abs_err = np.abs(approx - reference)
    err_floor = np.finfo(abs_err.dtype).eps * np.abs(reference).max()
    err_norm = LogNorm(vmin=err_floor, vmax=max(abs_err.max(), 10 * err_floor))
    source_scale = np.abs(source).max()
    potential_range = (
        min(approx.min(), reference.min()),
        max(approx.max(), reference.max()),
    )
    node_dot_area = float(np.clip(6000.0 / n_nodes, 0.1, 4.0))

    panels = (
        (
            source,
            r"Source $f = -\Delta u$",
            r"$f$",
            {"cmap": "RdBu_r", "vmin": -source_scale, "vmax": source_scale},
        ),
        (
            approx,
            r"Computed volume potential $u_h$",
            r"$u_h$",
            {
                "cmap": "viridis",
                "vmin": potential_range[0],
                "vmax": potential_range[1],
            },
        ),
        (
            reference,
            r"Reference $u = e^{-\alpha |x|^2}$ (whole space)",
            r"$u$",
            {
                "cmap": "viridis",
                "vmin": potential_range[0],
                "vmax": potential_range[1],
            },
        ),
        (
            np.maximum(abs_err, err_floor),
            r"Pointwise error $|u_h - u|$",
            r"$|u_h - u|$ (log scale, floor $\epsilon \max|u|$)",
            {"cmap": "magma", "norm": err_norm},
        ),
    )

    with plt.rc_context(_GALLERY_RC):
        figure, axes = plt.subplots(
            2, 2, figsize=(10.0, 9.0), constrained_layout=True
        )
        for axis, (values, title, label, color_kwargs) in zip(
            axes.flat, panels, strict=True
        ):
            artist = axis.tripcolor(
                triangulation,
                values,
                shading="gouraud",
                rasterized=True,
                **color_kwargs,
            )
            axis.set_title(title)
            axis.set_xlabel("x")
            axis.set_ylabel("y")
            axis.set_xlim(*settings["domain"])
            axis.set_ylim(*settings["domain"])
            axis.set_aspect("equal", adjustable="box")
            figure.colorbar(artist, ax=axis, shrink=0.82, label=label)

        figure.suptitle(
            "examples/laplace2d.py, {mode} settings: "
            "q = {q_order}, {n_levels} mesh levels, multipole order {m_order}, "
            "{n_nodes} nodes\n"
            r"$\alpha$ = {alpha}; max $|u_h - u|$ = {max_err:.1e}".format(
                n_nodes=n_nodes, max_err=abs_err.max(), **settings
            )
        )
        overview_path = output_dir / "laplace2d_overview.svg"
        figure.savefig(overview_path, **_GALLERY_SAVE_KWARGS)
        plt.close(figure)

        tree_figure, tree_axis = plt.subplots(
            1, 1, figsize=(7.0, 7.4), constrained_layout=True
        )
        plt.sca(tree_axis)
        tree_axis.scatter(
            x_coord,
            y_coord,
            s=node_dot_area,
            color="tab:blue",
            linewidths=0,
            rasterized=True,
            zorder=1,
        )
        plotter = TreePlotter(tree)
        box_levels = np.asarray(tree.box_levels)
        level_widths = np.linspace(2.2, 0.4, max(tree.nlevels, 2))
        level_greys = np.linspace(0.0, 0.55, max(tree.nlevels, 2))
        for ibox in sorted(
            range(tree.nboxes), key=lambda ibox: -int(box_levels[ibox])
        ):
            level = int(box_levels[ibox])
            plotter.draw_box(
                ibox,
                fill=False,
                edgecolor=str(level_greys[level]),
                linewidth=level_widths[level],
                zorder=2,
            )
        plotter.set_bounding_box()
        tree_axis.set_aspect("equal", adjustable="box")
        tree_axis.set_title(
            f"Tree used by the volume FMM: {tree.nboxes} boxes, "
            f"{tree.nlevels} levels\n"
            "heavier outlines: coarser levels\n"
            f"dots: the {n_nodes} quadrature nodes ({settings['mode']} settings)"
        )
        tree_axis.set_xlabel("x")
        tree_axis.set_ylabel("y")
        tree_path = output_dir / "laplace2d_tree.svg"
        tree_figure.savefig(tree_path, **_GALLERY_SAVE_KWARGS)
        plt.close(tree_figure)

    return [overview_path, tree_path]


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    smoke_mode = _is_smoke_mode()

    if smoke_mode:
        q_order, n_levels, m_order = 3, 2, 8
    else:
        q_order, n_levels, m_order = 9, 6, 20

    alpha = 160.0
    domain = (-0.5, 0.5)
    table_filename = (
        "nft_laplace2d_unit_smoke.sqlite"
        if smoke_mode
        else "nft_laplace2d_unit.sqlite"
    )
    build_config = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=8 if smoke_mode else 50,
        radial_quad_order=21 if smoke_mode else 100,
    )

    actx = create_array_context()
    vol_src = VolumePotentialSource.from_box(
        actx,
        q_order=q_order,
        nlevels=n_levels,
        bbox=(domain, domain),
        fmm_order=m_order,
        table_cache_path=table_filename,
        build_config=build_config,
    )

    mixture = GaussianMixture(
        name="laplace2d-gaussian",
        components=(
            GaussianComponent(amplitude=1.0, center=(0.0, 0.0), alpha=alpha),
        ),
    )
    nodes = vol_src.density_discr.nodes()
    x_host = actx.to_numpy(flatten(nodes[0], actx))
    y_host = actx.to_numpy(flatten(nodes[1], actx))
    points = np.vstack([x_host, y_host])

    f_host = -evaluate_gaussian_laplacian_power(mixture, points, order=1)
    u_ref_host = evaluate_gaussian_mixture(mixture, points)

    shape = nodes[0][0].shape
    dof_cls = type(nodes[0])
    f_dof = dof_cls(actx, (actx.from_numpy(f_host.reshape(shape)),))
    u_ref_dof = dof_cls(actx, (actx.from_numpy(u_ref_host.reshape(shape)),))

    op = bind(vol_src, V(LaplaceKernel(2), sym.var("f")))

    actx.queue.finish()
    t0 = time.perf_counter()
    u_dof = op(actx, f=f_dof)
    actx.queue.finish()
    elapsed = time.perf_counter() - t0

    u_host = actx.to_numpy(flatten(u_dof, actx))
    max_err = float(np.max(np.abs(u_host - u_ref_host)))
    rel_l2 = float(
        actx.to_numpy(
            pytential.norm(vol_src.density_discr, u_dof - u_ref_dof, p=2)
            / pytential.norm(vol_src.density_discr, u_ref_dof, p=2)
        )
    )

    print(
        f"Laplace 2D ({'smoke' if smoke_mode else 'full'}): "
        f"q={q_order}, nlevels={n_levels}, fmm_order={m_order}, "
        f"ndofs={vol_src.ndofs}"
    )
    print(f"Table cache: {table_filename}")
    pts_per_s = vol_src.ndofs / max(elapsed, 1e-12)
    print(f"Elapsed: {elapsed:.3f} s ({pts_per_s:.3e} pts/s)")
    print(f"Max abs error: {max_err:.3e}")
    print(f"Relative L2 error: {rel_l2:.3e}")

    gallery_output_dir = os.environ.get("VOLUMENTIAL_GALLERY_OUTPUT_DIR")
    if gallery_output_dir:
        written = _write_gallery_figures(
            Path(gallery_output_dir),
            points=points,
            source=f_host,
            reference=u_ref_host,
            approx=u_host,
            tree=actx.to_numpy(vol_src.tree),
            settings={
                "mode": "smoke" if smoke_mode else "full",
                "alpha": alpha,
                "q_order": q_order,
                "n_levels": n_levels,
                "m_order": m_order,
                "domain": domain,
            },
        )
        for output_path in written:
            print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
