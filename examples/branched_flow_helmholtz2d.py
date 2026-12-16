# SPDX-License-Identifier: MIT
"""Free-space 2D Helmholtz branched flow in a smooth random medium.

Solves the constant-background Lippmann--Schwinger volume integral equation

    sigma - m V_k[sigma] = m u_inc,
    u = u_inc + V_k[sigma],

where ``m = k**2 * (n**2 - 1)`` is a compactly supported refractive-index
contrast (random Gaussian bumps tapered by a C-infinity box window) and
``V_k`` is the outgoing free-space 2D Helmholtz volume potential evaluated via
:class:`~volumential.VolumePotentialSource` and :func:`~volumential.V`.  No
artificial outer boundary, BIE, or PML is needed.

Use ``--smoke`` for a fast local validation run.  The default configuration is
a large publication workload targeting the optional ``pyfmmlib`` backend
(``volumential[fmmlib]``).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from dataclasses import asdict, dataclass
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from arraycontext import flatten

from pytential import GeometryCollection, bind, sym
from pytential.linalg.gmres import gmres
from sumpy.kernel import HelmholtzKernel

from volumential import V, VolumePotentialSource, create_array_context


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunConfig:
    """Configuration for a 2D Helmholtz branched-flow Lippmann--Schwinger run."""

    q_order: int
    nlevels: int
    fmm_order: int
    fmm_order_mode: str
    fmm_order_padding: int
    fmm_backend: str
    wave_number: float
    root_half_extent: float
    core_x_min: float
    core_x_max: float
    core_y_min: float
    core_y_max: float
    transition_width: float
    correlation_length: float
    refractive_rms: float
    incident_angle_degrees: float
    random_seed: int
    gaussian_bumps: int
    gmres_tolerance: float
    gmres_restart: int
    gmres_maxiter: int
    smoke: bool


def _smooth_ramp(values: np.ndarray) -> np.ndarray:
    """Return a C-infinity ramp from 0 at ``<= 0`` to 1 at ``>= 1``."""
    values = np.asarray(values, dtype=np.float64)
    result = np.empty_like(values)
    result[values <= 0.0] = 0.0
    result[values >= 1.0] = 1.0

    interior = (values > 0.0) & (values < 1.0)
    t = values[interior]
    left = np.exp(-1.0 / t)
    right = np.exp(-1.0 / (1.0 - t))
    result[interior] = left / (left + right)
    return result


def _axis_window(
    values: np.ndarray, core_min: float, core_max: float, transition_width: float
) -> np.ndarray:
    if not core_min < core_max:
        raise ValueError("core_min must be less than core_max")
    if not transition_width > 0.0:
        raise ValueError("transition_width must be positive")

    left = _smooth_ramp((values - (core_min - transition_width)) / transition_width)
    right = _smooth_ramp(((core_max + transition_width) - values) / transition_width)
    return left * right


def _box_window(x: np.ndarray, y: np.ndarray, config: RunConfig) -> np.ndarray:
    return _axis_window(
        x, config.core_x_min, config.core_x_max, config.transition_width
    ) * _axis_window(
        y, config.core_y_min, config.core_y_max, config.transition_width
    )


def _random_refractive_perturbation(
    x: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    window: np.ndarray,
    config: RunConfig,
) -> np.ndarray:
    """Generate a smooth compactly supported Gaussian-bump refractive field."""
    rng = np.random.default_rng(config.random_seed)
    centers_x = rng.uniform(
        config.core_x_min, config.core_x_max, size=config.gaussian_bumps
    )
    centers_y = rng.uniform(
        config.core_y_min, config.core_y_max, size=config.gaussian_bumps
    )
    amplitudes = rng.normal(size=config.gaussian_bumps)

    raw = np.zeros_like(x, dtype=np.float64)
    variance_factor = 0.5 / config.correlation_length**2
    for cx, cy, amp in zip(centers_x, centers_y, amplitudes, strict=True):
        raw += amp * np.exp(-variance_factor * ((x - cx) ** 2 + (y - cy) ** 2))

    core = (
        (x >= config.core_x_min)
        & (x <= config.core_x_max)
        & (y >= config.core_y_min)
        & (y <= config.core_y_max)
    )
    if not np.any(core):
        raise RuntimeError("The discretization has no points in the medium core")

    core_w = weights[core]
    core_raw = raw[core]
    w_sum = np.sum(core_w)
    mean = np.sum(core_w * core_raw) / w_sum
    rms = np.sqrt(np.sum(core_w * (core_raw - mean) ** 2) / w_sum)
    if not rms > 0.0:
        raise RuntimeError("Random refractive field has zero RMS")

    return config.refractive_rms * window * (raw - mean) / rms


def _fmm_level_order(config: RunConfig, tree, level: int) -> int:
    if config.fmm_order_mode == "fixed":
        return config.fmm_order
    box_extent = tree.root_extent * 2.0 ** (-level)
    box_radius = box_extent / np.sqrt(2.0)
    phase_order = int(np.ceil(abs(config.wave_number) * box_radius))
    return max(config.fmm_order, phase_order + config.fmm_order_padding)


def _default_config(smoke: bool) -> RunConfig:
    if smoke:
        return RunConfig(
            q_order=3,
            nlevels=4,
            fmm_order=10,
            fmm_order_mode="fixed",
            fmm_order_padding=0,
            fmm_backend="sumpy",
            wave_number=4.0,
            root_half_extent=1.0,
            core_x_min=-0.55,
            core_x_max=0.20,
            core_y_min=-0.40,
            core_y_max=0.40,
            transition_width=0.12,
            correlation_length=0.28,
            refractive_rms=0.03,
            incident_angle_degrees=0.0,
            random_seed=17,
            gaussian_bumps=12,
            gmres_tolerance=1.0e-6,
            gmres_restart=12,
            gmres_maxiter=40,
            smoke=True,
        )

    return RunConfig(
        q_order=4,
        nlevels=9,
        fmm_order=40,
        fmm_order_mode="helmholtz",
        fmm_order_padding=20,
        fmm_backend="fmmlib",
        wave_number=12.0,
        root_half_extent=8.0,
        core_x_min=-6.40,
        core_x_max=3.00,
        core_y_min=-5.00,
        core_y_max=5.00,
        transition_width=0.50,
        correlation_length=0.55,
        refractive_rms=0.05,
        incident_angle_degrees=0.0,
        random_seed=17,
        gaussian_bumps=2048,
        gmres_tolerance=1.0e-8,
        gmres_restart=20,
        gmres_maxiter=120,
        smoke=False,
    )


def _validate_config(config: RunConfig) -> None:
    if config.q_order <= 0:
        raise ValueError("q_order must be positive")
    if config.nlevels <= 0:
        raise ValueError("nlevels must be positive")
    if not config.root_half_extent > 0.0:
        raise ValueError("root_half_extent must be positive")
    if not config.wave_number > 0.0:
        raise ValueError("wave_number must be positive")
    if not config.core_x_min < config.core_x_max:
        raise ValueError("core_x_min must be less than core_x_max")
    if not config.core_y_min < config.core_y_max:
        raise ValueError("core_y_min must be less than core_y_max")
    if not config.transition_width > 0.0:
        raise ValueError("transition_width must be positive")
    if not config.gmres_tolerance > 0.0:
        raise ValueError("gmres_tolerance must be positive")
    if config.gmres_restart <= 0:
        raise ValueError("gmres_restart must be positive")
    if config.gmres_maxiter <= 0:
        raise ValueError("gmres_maxiter must be positive")

    root_min, root_max = -config.root_half_extent, config.root_half_extent
    support_lo = min(
        config.core_x_min - config.transition_width,
        config.core_y_min - config.transition_width,
    )
    support_hi = max(
        config.core_x_max + config.transition_width,
        config.core_y_max + config.transition_width,
    )
    if support_lo <= root_min or support_hi >= root_max:
        raise ValueError("The transition layer must remain inside the root box")
    if config.correlation_length <= 0.0:
        raise ValueError("correlation_length must be positive")
    if config.refractive_rms <= 0.0:
        raise ValueError("refractive_rms must be positive")
    if config.gaussian_bumps <= 0:
        raise ValueError("gaussian_bumps must be positive")
    if config.fmm_backend not in {"sumpy", "fmmlib"}:
        raise ValueError("fmm_backend must be 'sumpy' or 'fmmlib'")
    if config.fmm_order_mode not in {"fixed", "helmholtz"}:
        raise ValueError("fmm_order_mode must be 'fixed' or 'helmholtz'")
    if config.fmm_order <= 0:
        raise ValueError("fmm_order must be positive")
    if config.fmm_order_padding < 0:
        raise ValueError("fmm_order_padding must be nonnegative")


def _write_outputs(
    output_dir: Path,
    arrays: dict[str, np.ndarray],
    metadata: dict,
    residual_norms: list[float],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "fields.npz", **arrays)

    with (output_dir / "metadata.json").open("w", encoding="utf-8") as outf:
        json.dump(metadata, outf, indent=2, sort_keys=True)
        outf.write("\n")

    with (output_dir / "gmres_residuals.csv").open(
        "w", encoding="utf-8", newline=""
    ) as outf:
        writer = csv.writer(outf)
        writer.writerow(["iteration", "relative_residual"])
        for iteration, residual in enumerate(residual_norms):
            writer.writerow([iteration, f"{residual:.17e}"])


def _write_plot(output_dir: Path, arrays: dict[str, np.ndarray]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.info("matplotlib is unavailable; skipping plot generation")
        return

    x = arrays["x"]
    y = arrays["y"]
    x_axis = np.unique(x)
    y_axis = np.unique(y)
    x_idx = np.searchsorted(x_axis, x)
    y_idx = np.searchsorted(y_axis, y)

    def as_grid(field: np.ndarray) -> np.ndarray:
        grid = np.empty((y_axis.size, x_axis.size), dtype=field.dtype)
        grid[y_idx, x_idx] = field
        return grid

    figure, axes = plt.subplots(
        3, 1, figsize=(6.2, 15.0), sharex=True, sharey=True
    )
    panels = (
        (
            arrays["refractive_index"] - 1.0,
            "refractive-index perturbation",
            "RdBu_r",
        ),
        (arrays["intensity"], "normalized intensity", "magma"),
        (arrays["total_field"].real, "Re(u)", "RdBu_r"),
    )
    for axis, (field, title, cmap) in zip(axes, panels, strict=True):
        if title == "normalized intensity":
            vmin, vmax = 0.0, float(np.quantile(field, 0.995))
        else:
            scale = float(np.quantile(np.abs(field), 0.995))
            vmin, vmax = -scale, scale
        image = axis.imshow(
            as_grid(field),
            origin="lower",
            extent=[x_axis[0], x_axis[-1], y_axis[0], y_axis[-1]],
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
            aspect="equal",
        )
        axis.set_title(title)
        axis.set_ylabel("y")
        figure.colorbar(image, ax=axis, fraction=0.025, pad=0.01)

    axes[-1].set_xlabel("x")
    figure.tight_layout()
    figure.savefig(
        output_dir / "branched_flow.png", dpi=150, metadata={"Software": None}
    )
    plt.close(figure)


def _weighted_l2_norm(actx, dof_array, weights_host: np.ndarray) -> float:
    """Compute the quadrature-weighted L2 norm using *weights_host*."""
    vals = actx.to_numpy(flatten(dof_array, actx))
    return float(np.sqrt(np.sum(weights_host * np.abs(vals) ** 2)))


def run(config: RunConfig, output_dir: Path, *, queue=None) -> dict:
    """Solve the 2D branched-flow Lippmann--Schwinger equation and write outputs."""
    _validate_config(config)
    if config.fmm_backend == "fmmlib" and find_spec("pyfmmlib") is None:
        raise RuntimeError(
            "The FMMLib backend requires pyfmmlib>=2026.1 "
            "(install volumential[fmmlib] or pass --fmm-backend sumpy)."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    actx = create_array_context(queue)
    root_min, root_max = -config.root_half_extent, config.root_half_extent
    vol_src = VolumePotentialSource.from_box(
        actx,
        q_order=config.q_order,
        nlevels=config.nlevels,
        bbox=((root_min, root_max), (root_min, root_max)),
        backend=config.fmm_backend,
        fmm_level_to_order=lambda _k, _ka, tree, level: _fmm_level_order(
            config, tree, level
        ),
        table_cache_path=output_dir / "near_field_table.sqlite",
    )
    places = GeometryCollection({"vol": vol_src}, auto_where=("vol", "vol"))

    nodes = vol_src.density_discr.nodes()
    x = actx.to_numpy(flatten(nodes[0], actx))
    y = actx.to_numpy(flatten(nodes[1], actx))
    weights_dof = vol_src.dof_from_boxtree(actx, vol_src.q_weights)
    weights_host = actx.to_numpy(flatten(weights_dof, actx))

    window = _box_window(x, y, config)
    delta_n = _random_refractive_perturbation(x, y, weights_host, window, config)
    refractive_index = 1.0 + delta_n
    if np.min(refractive_index) <= 0.0:
        raise RuntimeError("The generated refractive index is not positive")

    contrast_host = config.wave_number**2 * (refractive_index**2 - 1.0)
    angle = np.deg2rad(config.incident_angle_degrees)
    incident_host = np.exp(
        1j * config.wave_number * (np.cos(angle) * x + np.sin(angle) * y)
    ).astype(np.complex128)

    shape = nodes[0][0].shape
    dof_cls = type(nodes[0])
    m_dof = dof_cls(
        actx, (actx.from_numpy(contrast_host.astype(np.complex128).reshape(shape)),)
    )
    u_inc_dof = dof_cls(actx, (actx.from_numpy(incident_host.reshape(shape)),))
    rhs_dof = m_dof * u_inc_dof

    knl = HelmholtzKernel(2)
    sigma_sym, m_sym, k_sym = sym.var("sigma"), sym.var("m"), sym.var("k")
    pot_op = bind(places, V(knl, sigma_sym, k=k_sym))
    vie_op = bind(places, sigma_sym - m_sym * V(knl, sigma_sym, k=k_sym))
    scipy_op = vie_op.scipy_op(
        actx,
        "sigma",
        dtype=np.complex128,
        domains=["vol"],
        m=m_dof,
        k=config.wave_number,
    )

    rhs_norm = _weighted_l2_norm(actx, rhs_dof, weights_host)
    if not rhs_norm > 0.0:
        raise RuntimeError("The Lippmann--Schwinger right-hand side is zero")

    actx.queue.finish()
    t0 = time.perf_counter()
    result = gmres(
        scipy_op,
        rhs_dof,
        restart=config.gmres_restart,
        tol=config.gmres_tolerance,
        maxiter=config.gmres_maxiter,
        hard_failure=False,
        stall_iterations=0,
        require_monotonicity=False,
    )
    actx.queue.finish()
    solve_seconds = time.perf_counter() - t0

    sigma_dof = result.solution
    true_res_dof = (
        vie_op(actx, sigma=sigma_dof, m=m_dof, k=config.wave_number) - rhs_dof
    )
    relative_true_residual = (
        _weighted_l2_norm(actx, true_res_dof, weights_host) / rhs_norm
    )
    scattered_dof = pot_op(actx, sigma=sigma_dof, k=config.wave_number)
    total_dof = u_inc_dof + scattered_dof

    sigma_host = actx.to_numpy(flatten(sigma_dof, actx))
    scattered_host = actx.to_numpy(flatten(scattered_dof, actx))
    total_host = actx.to_numpy(flatten(total_dof, actx))
    intensity = np.abs(total_host) ** 2 / np.mean(np.abs(incident_host) ** 2)

    residual_norms = [float(val) for val in result.residual_norms]
    if residual_norms and residual_norms[0] > 0.0:
        r0 = residual_norms[0]
        residual_norms = [val / r0 for val in residual_norms]

    arrays = {
        "x": x,
        "y": y,
        "quadrature_weights": weights_host,
        "window": window,
        "refractive_index": refractive_index,
        "contrast": contrast_host,
        "incident_field": incident_host,
        "density": sigma_host,
        "scattered_field": scattered_host,
        "total_field": total_host,
        "intensity": intensity,
    }
    leaf_side = 2.0 * config.root_half_extent / 2 ** (config.nlevels - 1)
    metadata = {
        "config": asdict(config),
        "equation": "sigma - m V_k[sigma] = m u_inc",
        "discretization": {
            "points": int(x.size),
            "active_points": int(np.count_nonzero(window > 0.0)),
            "leaf_side_length": leaf_side,
            "local_kh": config.wave_number * leaf_side,
            "fmm_level_orders": [
                _fmm_level_order(config, vol_src.tree, level)
                for level in range(vol_src.tree.nlevels)
            ],
        },
        "gmres": {
            "success": bool(result.success),
            "state": result.state,
            "iteration_count": int(result.iteration_count),
            "relative_true_residual": float(relative_true_residual),
        },
        "timing": {
            "solve_seconds": float(solve_seconds),
        },
    }

    _write_outputs(output_dir, arrays, metadata, residual_norms)
    _write_plot(output_dir, arrays)

    if config.smoke:
        if not result.success:
            raise RuntimeError(f"Branched-flow smoke GMRES failed: {result.state}")
        if relative_true_residual > 5.0e-5:
            raise RuntimeError(
                "Branched-flow smoke true residual exceeded tolerance band: "
                f"{relative_true_residual:.3e}"
            )
        outer = (
            (x <= config.core_x_min - config.transition_width)
            | (x >= config.core_x_max + config.transition_width)
            | (y <= config.core_y_min - config.transition_width)
            | (y >= config.core_y_max + config.transition_width)
        )
        if np.max(np.abs(contrast_host[outer])) != 0.0:
            raise RuntimeError("Compact-support smoke check failed")

    return metadata


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("build/branched-flow-helmholtz2d"),
    )
    parser.add_argument("--q-order", type=int)
    parser.add_argument("--nlevels", type=int)
    parser.add_argument("--fmm-order", type=int)
    parser.add_argument("--fmm-backend", choices=("sumpy", "fmmlib"))
    parser.add_argument("--wave-number", type=float)
    parser.add_argument("--incident-angle-degrees", type=float)
    parser.add_argument("--refractive-rms", type=float)
    parser.add_argument("--correlation-length", type=float)
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--gmres-tolerance", type=float)
    parser.add_argument("--gmres-restart", type=int)
    parser.add_argument("--gmres-maxiter", type=int)
    return parser.parse_args()


def _config_from_arguments(arguments: argparse.Namespace) -> RunConfig:
    config = _default_config(arguments.smoke)
    values = asdict(config)
    for field in (
        "q_order",
        "nlevels",
        "fmm_order",
        "fmm_backend",
        "wave_number",
        "incident_angle_degrees",
        "refractive_rms",
        "correlation_length",
        "random_seed",
        "gmres_tolerance",
        "gmres_restart",
        "gmres_maxiter",
    ):
        override = getattr(arguments, field)
        if override is not None:
            values[field] = override
    return RunConfig(**values)


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    arguments = _parse_arguments()
    config = _config_from_arguments(arguments)
    metadata = run(config, arguments.output_dir)
    print(
        json.dumps(
            {
                "output_dir": str(arguments.output_dir),
                "points": metadata["discretization"]["points"],
                "local_kh": metadata["discretization"]["local_kh"],
                "gmres_iterations": metadata["gmres"]["iteration_count"],
                "relative_true_residual": metadata["gmres"][
                    "relative_true_residual"
                ],
                "solve_seconds": metadata["timing"]["solve_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
