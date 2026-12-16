# SPDX-License-Identifier: MIT
"""Manufactured 3D Poisson solve on ``[-0.5, 0.5]^3`` with slice & volume visuals.

Evaluates a two-Gaussian manufactured Poisson solution using
:class:`~volumential.VolumePotentialSource`, :func:`~volumential.V`, and
:meth:`~volumential.VolumePotentialSource.interpolate`, writing orthogonal
slices (``poisson3d_slices.png``), a 3D error point cloud, compressed
diagnostics (``poisson3d_diagnostics.npz``), and an optional Plotly isosurface
HTML file into ``VOLUMENTIAL_POISSON3D_OUTPUT_DIR``.

Set ``VOLUMENTIAL_EXAMPLE_SMOKE=1`` for a lighter run.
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


def _build_manufactured_mixture() -> GaussianMixture:
    # Each center is >= 0.41 from the nearest face of [-0.5, 0.5]^3, so
    # alpha = 240 keeps both Gaussians below exp(-40) on the box boundary.
    return GaussianMixture(
        name="poisson3d-two-gaussians",
        components=(
            GaussianComponent(
                amplitude=1.0, center=(-0.08, 0.06, -0.05), alpha=240.0
            ),
            GaussianComponent(
                amplitude=-0.65, center=(0.09, -0.07, 0.08), alpha=240.0
            ),
        ),
    )


def _plane_coordinates(plane_name: str, line: np.ndarray, level: float):
    uu, vv = np.meshgrid(line, line, indexing="xy")
    if plane_name == "xy":
        return ("x", "y"), uu, vv, uu, vv, np.full_like(uu, level)
    if plane_name == "xz":
        return ("x", "z"), uu, vv, uu, np.full_like(uu, level), vv
    if plane_name == "yz":
        return ("y", "z"), uu, vv, np.full_like(uu, level), uu, vv
    raise ValueError(f"Unknown plane name '{plane_name}'")


def _evaluate_plane(
    actx,
    vol_src: VolumePotentialSource,
    potential_dof,
    mixture: GaussianMixture,
    plane_name: str,
    line: np.ndarray,
    level: float,
) -> dict:
    labels, plot_u, plot_v, xx, yy, zz = _plane_coordinates(plane_name, line, level)
    targets = np.vstack([xx.ravel(), yy.ravel(), zz.ravel()])
    approx = (
        vol_src.interpolate(actx, potential_dof, targets)
        .get(actx.queue)
        .reshape(xx.shape)
    )
    exact = evaluate_gaussian_mixture(mixture, targets.T).reshape(xx.shape)
    return {
        "plane": plane_name,
        "labels": labels,
        "u": plot_u,
        "v": plot_v,
        "exact": exact,
        "approx": approx,
        "abs_err": np.abs(exact - approx),
    }


def _write_slice_figure(plane_data: dict, output_file: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.info("matplotlib is unavailable; skipping %s", output_file)
        return False

    fig, axes = plt.subplots(3, 3, figsize=(14, 13), constrained_layout=True)
    for irow, plane_name in enumerate(("xy", "xz", "yz")):
        pdata = plane_data[plane_name]
        uu, vv = pdata["u"], pdata["v"]
        exact, approx, abs_err = pdata["exact"], pdata["approx"], pdata["abs_err"]
        vmin = float(min(exact.min(), approx.min()))
        vmax = float(max(exact.max(), approx.max()))
        extent = (uu.min(), uu.max(), vv.min(), vv.max())

        im_exact = axes[irow, 0].imshow(
            exact,
            origin="lower",
            extent=extent,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        axes[irow, 1].imshow(
            approx,
            origin="lower",
            extent=extent,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )
        im_err = axes[irow, 2].imshow(
            np.log10(abs_err + 1.0e-18),
            origin="lower",
            extent=extent,
            cmap="magma",
            interpolation="nearest",
        )

        labels = pdata["labels"]
        axes[irow, 0].set_ylabel(labels[1])
        for icol in range(3):
            axes[irow, icol].set_xlabel(labels[0])

        axes[irow, 0].set_title(f"Exact ({plane_name} plane)")
        axes[irow, 1].set_title(f"FMM ({plane_name} plane)")
        axes[irow, 2].set_title(f"log10 abs error ({plane_name} plane)")
        fig.colorbar(im_exact, ax=[axes[irow, 0], axes[irow, 1]], shrink=0.8)
        fig.colorbar(im_err, ax=axes[irow, 2], shrink=0.8)

    fig.suptitle("Poisson 3D slices: exact vs FMM", fontsize=14)
    fig.savefig(output_file, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return True


def _write_point_cloud_figure(
    points: np.ndarray,
    values: np.ndarray,
    exact_values: np.ndarray,
    output_file: Path,
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.info("matplotlib is unavailable; skipping %s", output_file)
        return False

    stride = max(1, int(np.ceil(values.size / 40000)))
    err = np.abs(values[::stride] - exact_values[::stride])

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        points[0][::stride],
        points[1][::stride],
        points[2][::stride],
        c=np.log10(err + 1.0e-18),
        cmap="inferno",
        s=2,
        alpha=0.45,
        linewidths=0,
    )
    ax.set_title("Poisson 3D point-cloud log10 abs error")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    fig.colorbar(sc, ax=ax, shrink=0.7)
    fig.savefig(output_file, dpi=150, metadata={"Software": None})
    plt.close(fig)
    return True


def _write_plotly_isosurface(
    line: np.ndarray,
    approx: np.ndarray,
    exact: np.ndarray,
    output_file: Path,
) -> bool:
    try:
        import plotly.graph_objects as go
    except ImportError:
        logger.info("plotly is unavailable; skipping %s", output_file)
        return False

    xx, yy, zz = np.meshgrid(line, line, line, indexing="ij")
    abs_err = np.abs(approx - exact)

    fig = go.Figure()
    fig.add_trace(
        go.Isosurface(
            x=xx.ravel(),
            y=yy.ravel(),
            z=zz.ravel(),
            value=approx.ravel(),
            isomin=float(np.percentile(approx, 35)),
            isomax=float(np.percentile(approx, 98)),
            surface_count=8,
            caps={"x_show": False, "y_show": False, "z_show": False},
            opacity=0.62,
            colorscale="Viridis",
            name="Potential",
        )
    )
    fig.add_trace(
        go.Isosurface(
            x=xx.ravel(),
            y=yy.ravel(),
            z=zz.ravel(),
            value=abs_err.ravel(),
            isomin=float(np.percentile(abs_err, 92)),
            isomax=float(np.percentile(abs_err, 99.8)),
            surface_count=3,
            caps={"x_show": False, "y_show": False, "z_show": False},
            opacity=0.18,
            colorscale="Reds",
            showscale=False,
            name="Error hot spots",
        )
    )
    fig.update_layout(
        title="Poisson 3D potential with error hot spots",
        template="plotly_white",
        scene={
            "xaxis_title": "x",
            "yaxis_title": "y",
            "zaxis_title": "z",
            "aspectmode": "cube",
        },
    )
    fig.write_html(str(output_file), include_plotlyjs="cdn")
    return True


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    smoke_mode = _is_smoke_mode()

    if smoke_mode:
        defaults = (3, 2, 10, 10, 35, 72, 20)
    else:
        defaults = (7, 5, 16, 16, 80, 180, 48)
    (
        q_order,
        n_levels,
        m_order,
        regular_quad_order,
        radial_quad_order,
        vis_side_points,
        volume_side_points,
    ) = defaults

    q_order = _int_env("VOLUMENTIAL_POISSON3D_Q_ORDER", q_order)
    n_levels = _int_env("VOLUMENTIAL_POISSON3D_N_LEVELS", n_levels)
    m_order = _int_env("VOLUMENTIAL_POISSON3D_M_ORDER", m_order)
    vis_side_points = _int_env(
        "VOLUMENTIAL_POISSON3D_VIS_SIDE_POINTS", vis_side_points
    )
    volume_side_points = _int_env(
        "VOLUMENTIAL_POISSON3D_VOLUME_SIDE_POINTS", volume_side_points
    )

    table_filename = (
        "nft_poisson3d_unit_smoke.sqlite"
        if smoke_mode
        else "nft_poisson3d_unit.sqlite"
    )
    a, b = -0.5, 0.5
    vis_plane_level = 0.0
    output_dir = Path(
        os.environ.get("VOLUMENTIAL_POISSON3D_OUTPUT_DIR", "poisson3d_output")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Poisson 3D (smoke=%s): q=%d nlevels=%d m_order=%d table=%s",
        smoke_mode,
        q_order,
        n_levels,
        m_order,
        table_filename,
    )

    actx = create_array_context()
    vol_src = VolumePotentialSource.from_box(
        actx,
        q_order=q_order,
        nlevels=n_levels,
        bbox=((a, b), (a, b), (a, b)),
        fmm_order=m_order,
        table_cache_path=table_filename,
        build_config=DuffyBuildConfig(
            radial_rule="tanh-sinh-fast",
            regular_quad_order=regular_quad_order,
            radial_quad_order=radial_quad_order,
        ),
    )

    mixture = _build_manufactured_mixture()
    nodes = vol_src.density_discr.nodes()
    q_coord_host = np.vstack(
        [actx.to_numpy(flatten(nodes[ax], actx)) for ax in range(3)]
    )
    f_host = -evaluate_gaussian_laplacian_power(mixture, q_coord_host, order=1)
    exact_q = evaluate_gaussian_mixture(mixture, q_coord_host)

    shape = nodes[0][0].shape
    dof_cls = type(nodes[0])
    f_dof = dof_cls(actx, (actx.from_numpy(f_host.reshape(shape)),))
    exact_dof = dof_cls(actx, (actx.from_numpy(exact_q.reshape(shape)),))

    op = bind(vol_src, V(LaplaceKernel(3), sym.var("f")))
    actx.queue.finish()
    t0 = time.perf_counter()
    pot_dof = op(actx, f=f_dof)
    actx.queue.finish()
    elapsed = time.perf_counter() - t0

    approx_q = actx.to_numpy(flatten(pot_dof, actx))
    q_abs_err = np.abs(exact_q - approx_q)
    q_rel_l2 = float(
        actx.to_numpy(
            pytential.norm(vol_src.density_discr, pot_dof - exact_dof, p=2)
            / pytential.norm(vol_src.density_discr, exact_dof, p=2)
        )
    )
    pts_per_s = vol_src.ndofs / max(elapsed, 1e-12)
    print(f"Finished in {elapsed:.2f} s ({pts_per_s:.3e} pts/s)")
    print(f"Quadrature-node max abs error: {np.max(q_abs_err):.6e}")
    print(f"Quadrature-node relative L2 error: {q_rel_l2:.6e}")

    line = np.linspace(a, b, vis_side_points)
    plane_data = {
        plane: _evaluate_plane(
            actx, vol_src, pot_dof, mixture, plane, line, vis_plane_level
        )
        for plane in ("xy", "xz", "yz")
    }

    slice_png = output_dir / "poisson3d_slices.png"
    slice_written = _write_slice_figure(plane_data, slice_png)

    point_cloud_png = output_dir / "poisson3d_error_point_cloud.png"
    point_cloud_written = _write_point_cloud_figure(
        q_coord_host, approx_q, exact_q, point_cloud_png
    )

    diag_pts = np.vstack([line, line, line])
    approx_diag = vol_src.interpolate(actx, pot_dof, diag_pts).get(actx.queue)
    exact_diag = evaluate_gaussian_mixture(mixture, diag_pts.T)

    volume_line = np.linspace(a, b, volume_side_points)
    vol_x, vol_y, vol_z = np.meshgrid(
        volume_line, volume_line, volume_line, indexing="ij"
    )
    vol_pts = np.vstack([vol_x.ravel(), vol_y.ravel(), vol_z.ravel()])
    approx_volume = (
        vol_src.interpolate(actx, pot_dof, vol_pts)
        .get(actx.queue)
        .reshape(vol_x.shape)
    )
    exact_volume = evaluate_gaussian_mixture(mixture, vol_pts.T).reshape(
        vol_x.shape
    )

    diag_npz = output_dir / "poisson3d_diagnostics.npz"
    np.savez_compressed(
        diag_npz,
        diagonal_t=line,
        diagonal_exact=exact_diag,
        diagonal_approx=approx_diag,
        quadrature_exact=exact_q,
        quadrature_approx=approx_q,
        quadrature_abs_err=q_abs_err,
        volume_line=volume_line,
        volume_exact=exact_volume,
        volume_approx=approx_volume,
        volume_abs_err=np.abs(exact_volume - approx_volume),
    )

    isosurface_html = output_dir / "poisson3d_isosurface.html"
    isosurface_written = _write_plotly_isosurface(
        volume_line, approx_volume, exact_volume, isosurface_html
    )

    if slice_written:
        print(f"Wrote {slice_png}")
    if point_cloud_written:
        print(f"Wrote {point_cloud_png}")
    if isosurface_written:
        print(f"Wrote {isosurface_html}")
    print(f"Wrote {diag_npz}")


if __name__ == "__main__":
    main()
