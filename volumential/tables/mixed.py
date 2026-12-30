# SPDX-License-Identifier: MIT
"""Distributional mixed source/target derivatives of 2D and 3D kernels."""

from __future__ import annotations

import tempfile
from math import pi
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)
from volumential.tables.table import (
    EXTERNAL_TABLE_BUILD_METHOD,
    DuffyBuildConfig,
    NearFieldInteractionTable,
)


def _require_sumpy_kernel() -> Any:
    """Lazily import ``sumpy.kernel`` for symbolic mixed-derivative tables."""
    try:
        import sumpy.kernel as sknl
    except ImportError as exc:
        raise ImportError(
            "Install volumential[bie] (or volumential[inducer]) for symbolic "
            "mixed-derivative table support (optional dependency 'sumpy' is "
            "not installed)."
        ) from exc
    return sknl


def _full_table_data(table):
    return (
        table.reconstruct_full_table_from_symmetry()
        if table.table_data_is_symmetry_reduced
        else table.data
    )


def _is_screened_mixed_kernel(k):
    sknl = _require_sumpy_kernel()
    return (
        isinstance(k, sknl.AxisTargetDerivative)
        and k.dim in (2, 3)
        and isinstance(
            k.inner_kernel,
            (sknl.AxisSourceDerivative, sknl.DirectionalSourceDerivative),
        )
        and isinstance(
            k.inner_kernel.inner_kernel,
            (sknl.HelmholtzKernel, sknl.YukawaKernel),
        )
    )


def _screened_param_name(base):
    sknl = _require_sumpy_kernel()
    return (
        base.helmholtz_k_name
        if isinstance(base, sknl.HelmholtzKernel)
        else base.yukawa_lambda_name
    )


def _differentiation(nodes, weights):
    """Return spectral differentiation matrix ``D`` where ``D[a, b] = l_b'(nodes[a])``."""
    if len(nodes) == 1:
        return np.zeros((1, 1), dtype=np.float64)
    diffs = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(diffs, 1.0)
    mat = weights[None, :] / (weights[:, None] * diffs)
    np.fill_diagonal(mat, 0.0)
    np.fill_diagonal(mat, -mat.sum(axis=1))
    return mat


def _laplace_radial_factor(dim: int):
    """Return radial factor ``G'(r) / r`` for the *dim*-D Laplace kernel."""
    if dim == 2:
        return lambda r: -1.0 / (2.0 * pi * r * r)
    if dim == 3:
        return lambda r: -1.0 / (4.0 * pi * r * r * r)
    raise ValueError(f"mixed derivative tables require dim in (2, 3), got {dim!r}")


def _biharmonic_radial_factor(dim: int):
    """Return radial factor ``G'(r) / r`` for the *dim*-D Biharmonic kernel."""
    if dim == 2:
        return lambda r: (2.0 * np.log(r) + 1.0) / (8.0 * pi)
    if dim == 3:
        return lambda r: -1.0 / (8.0 * pi * r)
    raise ValueError(f"mixed derivative tables require dim in (2, 3), got {dim!r}")


def _screened_radial_factor(
    dim: int, helmholtz: bool, parameter: float, *, subtract_laplace: bool = False
):
    """Return radial factor ``G'(r) / r`` (or screened-minus-Laplace) in 2D/3D."""
    from scipy.special import hankel1, k1

    if dim == 2:
        base = (
            (lambda r: -0.25j * parameter * hankel1(1, parameter * r) / r)
            if helmholtz
            else (lambda r: -parameter * k1(parameter * r) / (2.0 * pi * r))
        )
        if not subtract_laplace:
            return base
        return lambda r: base(r) + 1.0 / (2.0 * pi * r * r)

    # 3D: G(r) = exp(alpha * r) / (4*pi*r) with alpha = i*k or -lam
    alpha: complex | float = 1j * parameter if helmholtz else -parameter
    if not subtract_laplace:
        return lambda r: -(1.0 - alpha * r) * np.exp(alpha * r) / (4.0 * pi * r**3)

    def _diff_3d(r):
        z = alpha * r
        # Cancellation-free evaluation of -((1 - z) * exp(z) - 1) / (4*pi*r^3)
        small = np.abs(z) < 1.0e-3
        num = np.empty_like(z)
        if np.any(small):
            zs = z[small]
            num[small] = zs * zs * (-0.5 - zs / 3.0 - zs * zs / 8.0 - zs**3 / 30.0)
        if np.any(~small):
            zb = z[~small]
            num[~small] = (1.0 - zb) * np.expm1(zb) - zb
        return -num / (4.0 * pi * r**3)

    return _diff_3d


def _apply_directional_diff_t(grad_ct, deriv, direction, q, dim):
    """Apply ``(v . nabla)^T`` along the tensor source axes of *grad_ct*.

    *grad_ct* has shape ``(n_targets, q**dim)``; returns an array of the same
    shape without materializing a dense ``(q**dim, q**dim)`` Kronecker matrix.
    """
    n_t = grad_ct.shape[0]
    grad_nd = grad_ct.reshape((n_t, *([q] * dim)))
    out = np.zeros_like(grad_nd)
    deriv_t = np.ascontiguousarray(deriv.T)
    for ax in range(dim):
        comp = float(direction[ax])
        if comp == 0.0:
            continue
        contracted = np.tensordot(deriv_t, grad_nd, axes=([1], [1 + ax]))
        out += comp * np.moveaxis(contracted, 0, 1 + ax)
    return out.reshape(n_t, q**dim)


def _boundary_face(
    nodes,
    bary,
    extent,
    targets,
    dim,
    axis,
    face,
    normal,
    comp,
    target_axis,
    order,
    radial_factor,
    dtype,
):
    """Integrate ``(n . v) * l_source * d_{x_target_axis} G`` on one box face."""
    pts, wts = np.polynomial.legendre.leggauss(order)
    coords = extent * (pts + 1.0) / 2.0
    wts = extent * wts / 2.0
    q = len(nodes)
    tangential = (
        evaluate_lagrange_basis_1d_all(nodes, coords, weights=bary)
        if q > 1
        else np.ones((1, order), dtype=np.float64)
    )
    bw = np.ascontiguousarray(tangential * wts[None, :], dtype=np.float64)
    fixed = (
        evaluate_lagrange_basis_1d_all(
            nodes, np.array([face], dtype=np.float64), weights=bary
        )[:, 0]
        if q > 1
        else np.ones(1, dtype=np.float64)
    )

    tang_axes = [ax for ax in range(dim) if ax != axis]
    n_face = order ** (dim - 1)
    face_pts = np.empty((n_face, dim), dtype=np.float64)
    face_pts[:, axis] = face
    tang_grids = np.meshgrid(*([coords] * (dim - 1)), indexing="ij")
    for t_ax, grid in zip(tang_axes, tang_grids, strict=True):
        face_pts[:, t_ax] = grid.ravel()

    fixed_shape = (1,) + (1,) * axis + (q,) + (1,) * (dim - 1 - axis)
    fixed_view = fixed.reshape(fixed_shape)
    chunk = max(1, min(256, 200_000 // max(1, n_face)))
    result = np.empty((len(targets), q**dim), dtype=dtype)
    scale = normal * comp
    for lo in range(0, len(targets), chunk):
        sl = slice(lo, lo + chunk)
        b_cnt = len(targets[sl])
        d = targets[sl, None, :] - face_pts[None, :, :]
        grad = (
            scale * d[:, :, target_axis] * radial_factor(np.linalg.norm(d, axis=2))
        )
        acc = grad.reshape((b_cnt, *([order] * (dim - 1))))
        for _ in range(dim - 1):
            acc = np.tensordot(acc, bw, axes=([1], [1]))
        result[sl] = (np.expand_dims(acc, axis=1 + axis) * fixed_view).reshape(
            b_cnt, q**dim
        )
    return result


def _boundary_converged(
    nodes,
    bary,
    extent,
    targets,
    dim,
    target_axis,
    direction,
    radial_factor,
    dtype,
    boundary_tolerance,
):
    """Integrate the boundary term on all active faces with per-target refinement."""
    q = len(nodes)
    total = np.zeros((len(targets), q**dim), dtype=dtype)
    base_order = max(12, 2 * q)
    for axis, comp in enumerate(direction):
        if comp == 0.0:
            continue
        for face, normal in ((0.0, -1.0), (extent, 1.0)):
            order = base_order
            face_val = _boundary_face(
                nodes,
                bary,
                extent,
                targets,
                dim,
                axis,
                face,
                normal,
                float(comp),
                target_axis,
                order,
                radial_factor,
                dtype,
            )
            active = np.arange(len(targets), dtype=np.int64)
            for _ in range(8):
                order *= 2
                refined = _boundary_face(
                    nodes,
                    bary,
                    extent,
                    targets[active],
                    dim,
                    axis,
                    face,
                    normal,
                    float(comp),
                    target_axis,
                    order,
                    radial_factor,
                    dtype,
                )
                prev = face_val[active]
                face_val[active] = refined
                row_err = np.max(np.abs(refined - prev), axis=1)
                row_scale = 1.0 + np.max(np.abs(refined), axis=1)
                active = active[row_err > boundary_tolerance * row_scale]
                if active.size == 0:
                    break
            else:
                raise ValueError("mixed derivative face integration failed to converge")
            total += face_val
    return total


def mixed_laplace_table(
    gradient_table,
    source_axis=None,
    *,
    source_direction=None,
    direction_name="direction",
    boundary_tolerance=2e-13,
):
    r"""Assemble a 2D or 3D mixed Laplace table from a first target-derivative table.

    Supply either a Cartesian source axis or a fixed *dim*-component source
    direction. Integration by parts includes the diagonal contact coefficient
    ``+delta_ij / dim`` together with the zero-extension boundary term.
    """
    sknl = _require_sumpy_kernel()
    first = gradient_table.integral_knl
    if (
        gradient_table.dim not in (2, 3)
        or not isinstance(first, sknl.AxisTargetDerivative)
        or not isinstance(first.inner_kernel, sknl.LaplaceKernel)
    ):
        raise ValueError(
            "a built 2D or 3D first target-derivative Laplace table is required"
        )
    return _mixed_table(
        gradient_table,
        source_axis,
        source_direction,
        direction_name,
        boundary_tolerance,
        _laplace_radial_factor(int(gradient_table.dim)),
    )


def mixed_biharmonic_table(
    gradient_table,
    source_axis=None,
    *,
    source_direction=None,
    direction_name="direction",
    boundary_tolerance=2e-13,
):
    """Assemble a 2D or 3D mixed Biharmonic table from a first target-derivative table."""
    sknl = _require_sumpy_kernel()
    first = gradient_table.integral_knl
    if (
        gradient_table.dim not in (2, 3)
        or not isinstance(first, sknl.AxisTargetDerivative)
        or not isinstance(first.inner_kernel, sknl.BiharmonicKernel)
    ):
        raise ValueError(
            "a built 2D or 3D first target-derivative Biharmonic table is required"
        )
    return _mixed_table(
        gradient_table,
        source_axis,
        source_direction,
        direction_name,
        boundary_tolerance,
        _biharmonic_radial_factor(int(gradient_table.dim)),
    )


def _build_first_derivative_table(
    queue, dim, base, target_axis, q, extent, tbl_dtype, params, build_config
):
    """Build a 2D/3D first target-derivative table via windowed RKE, identity, or Duffy."""
    sknl = _require_sumpy_kernel()
    first_knl = sknl.AxisTargetDerivative(int(target_axis), base)

    if build_config is None:
        if isinstance(base, sknl.LaplaceKernel):
            from volumential.tables.identity import (
                build_identity_table,
                max_identity_order,
            )

            kname = f"Laplace-D{'xyz'[target_axis]}"
            if q <= max_identity_order(dim, kname):
                tbl, _ = build_identity_table(
                    dim, kname, q, source_box_level=0, root_extent=float(extent)
                )
                return tbl
        elif isinstance(base, (sknl.HelmholtzKernel, sknl.YukawaKernel)):
            from volumential.tables.windowed_rke import (
                build_windowed_table,
                find_windowed_table,
            )

            pname = _screened_param_name(base)
            spec = find_windowed_table(first_knl, params[pname])
            if spec is not None and spec.limit_exceeded(q, extent) is None:
                with tempfile.TemporaryDirectory() as tmp:
                    tbl, _ = build_windowed_table(
                        Path(tmp) / "mixed_rke.sqlite",
                        spec,
                        q,
                        kernel=first_knl,
                        source_box_level=0,
                        root_extent=float(extent),
                    )
                return tbl

    cfg = build_config if build_config is not None else DuffyBuildConfig()
    tbl = NearFieldInteractionTable(
        q,
        dim=dim,
        dtype=tbl_dtype,
        source_box_extent=extent,
        sumpy_kernel=first_knl,
        derive_kernel_func=False,
        progress_bar=False,
    )
    tbl.build_table(queue=queue, build_config=cfg, **params)
    return tbl


def build_mixed_screened_table(
    queue,
    kernel,
    target_axis,
    q,
    extent,
    parameter,
    *,
    source_axis=None,
    source_direction=None,
    direction_name="direction",
    split=False,
    boundary_tolerance=2e-13,
    build_config=None,
    laplace_mixed=None,
):
    """Build a physical-size 2D or 3D mixed table for a positive real parameter.

    With ``split=True``, integrate the screened-minus-Laplace remainder by parts
    and add the regularized Laplace channel.
    """
    sknl = _require_sumpy_kernel()
    if kernel.dim not in (2, 3) or not isinstance(
        kernel, (sknl.HelmholtzKernel, sknl.YukawaKernel)
    ):
        raise ValueError("expected a 2D or 3D Helmholtz or Yukawa kernel")
    dim = int(kernel.dim)
    if (
        not np.isscalar(parameter)
        or not np.isrealobj(parameter)
        or not np.isfinite(parameter)
        or parameter <= 0
    ):
        raise ValueError("parameter must be finite, real and positive")
    if not isinstance(target_axis, Integral) or target_axis not in range(dim):
        raise ValueError(f"target_axis must be in 0..{dim - 1}")
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("extent must be finite and positive")
    if laplace_mixed is not None and not split:
        raise ValueError("supplying a Laplace mixed table requires split=True")

    helmholtz = isinstance(kernel, sknl.HelmholtzKernel)
    dtype = np.complex128 if helmholtz else np.float64
    name = _screened_param_name(kernel)

    first = _build_first_derivative_table(
        queue, dim, kernel, target_axis, q, extent, dtype, {name: parameter}, build_config
    )
    args = (source_axis, source_direction, direction_name, boundary_tolerance)

    if split:
        laplace = _build_first_derivative_table(
            queue,
            dim,
            sknl.LaplaceKernel(dim),
            target_axis,
            q,
            extent,
            np.float64,
            {},
            build_config,
        )
        if laplace_mixed is None:
            singular = mixed_laplace_table(
                laplace,
                source_axis,
                source_direction=source_direction,
                direction_name=direction_name,
                boundary_tolerance=boundary_tolerance,
            )
        else:
            src = (
                sknl.AxisSourceDerivative(source_axis, sknl.LaplaceKernel(dim))
                if source_axis is not None
                else sknl.DirectionalSourceDerivative(
                    sknl.LaplaceKernel(dim), direction_name
                )
            )
            if (
                not laplace_mixed.is_built
                or laplace_mixed.dim != dim
                or laplace_mixed.quad_order != q
                or laplace_mixed.integral_knl
                != sknl.AxisTargetDerivative(target_axis, src)
                or not np.allclose(
                    laplace_mixed.q_points / laplace_mixed.source_box_extent,
                    laplace.q_points / extent,
                )
            ):
                raise ValueError(
                    "expected a matching regularized Laplace mixed table on the same reference grid"
                )
            if source_direction is not None and (
                laplace_mixed.symmetry_source_direction is None
                or not np.allclose(
                    laplace_mixed.symmetry_source_direction, source_direction
                )
            ):
                raise ValueError(
                    "Laplace mixed table must use the same fixed source direction"
                )
            singular = laplace_mixed
        table = _mixed_table(
            first,
            *args,
            _screened_radial_factor(dim, helmholtz, parameter, subtract_laplace=True),
            subtract_gradient=laplace,
        )
        if singular.table_data_is_symmetry_reduced and np.array_equal(
            singular.reduced_entry_ids, table.reduced_entry_ids
        ):
            lap_vals = singular.data
        else:
            lap_vals = _full_table_data(singular)[table.reduced_entry_ids]
        table.set_reduced_table_data(table.reduced_entry_ids, table.data + lap_vals)
    else:
        table = _mixed_table(
            first, *args, _screened_radial_factor(dim, helmholtz, parameter)
        )
    setattr(table, name, parameter)
    return table


def validate_screened_mixed_tables(
    tables_by_name, parameters, tree, traversal, queue, source_kwargs
):
    """Check physical level coverage and the direction of regularized screened inputs."""
    sknl = _require_sumpy_kernel()
    from volumential.kernels.symmetry import _extract_symmetry_source_direction

    extents = None
    for tables in tables_by_name.values():
        first = getattr(tables[0], "integral_knl", None)
        if not _is_screened_mixed_kernel(first):
            continue
        name = _screened_param_name(first.get_base_kernel())
        parameter = parameters[name]
        if extents is None:
            sboxes = traversal.source_boxes.get(queue)
            levels = np.unique(tree.box_levels.get(queue)[sboxes]).astype(int)
            extents = tree.root_extent * 0.5**levels
        widths = [t.source_box_extent for t in tables]
        if any(
            not np.any(np.isclose(widths, ext, rtol=1e-12, atol=0))
            for ext in extents
        ):
            raise ValueError(
                "screened mixed tables must cover every physical source box width"
            )
        direction = _extract_symmetry_source_direction(first, source_kwargs, queue)
        for tbl in tables:
            if hasattr(tbl, name) and getattr(tbl, name) != parameter:
                raise ValueError(
                    f"screened mixed table parameter {name} differs from the FMM parameter"
                )
            if isinstance(first.inner_kernel, sknl.DirectionalSourceDerivative) and (
                direction is None
                or tbl.symmetry_source_direction is None
                or not np.allclose(tbl.symmetry_source_direction, direction)
            ):
                raise ValueError(
                    "screened mixed table must use the same fixed source direction as the FMM"
                )


def _mixed_table(
    gradient_table,
    source_axis,
    source_direction,
    direction_name,
    boundary_tolerance,
    radial_factor,
    subtract_gradient=None,
):
    sknl = _require_sumpy_kernel()
    first = gradient_table.integral_knl
    if not gradient_table.is_built or gradient_table.dim not in (2, 3):
        raise ValueError("a built 2D or 3D first target-derivative table is required")
    dim = int(gradient_table.dim)
    if (source_axis is None) == (source_direction is None):
        raise ValueError("supply exactly one source_axis or source_direction")
    if not np.isfinite(boundary_tolerance) or boundary_tolerance <= 0:
        raise ValueError("boundary_tolerance must be finite and positive")
    if source_axis is None:
        direction = np.asarray(source_direction, dtype=np.float64)
        if direction.shape != (dim,) or not np.all(np.isfinite(direction)):
            raise ValueError(
                f"source_direction must contain {dim} finite components"
            )
        source = sknl.DirectionalSourceDerivative(first.inner_kernel, direction_name)
    else:
        if not isinstance(source_axis, Integral) or source_axis not in range(dim):
            raise ValueError(f"source_axis must be in 0..{dim - 1} in {dim}D")
        direction = np.eye(dim, dtype=np.float64)[source_axis]
        source = sknl.AxisSourceDerivative(source_axis, first.inner_kernel)

    q = int(gradient_table.quad_order)
    extent = float(gradient_table.source_box_extent)
    table = NearFieldInteractionTable(
        q,
        dim=dim,
        dtype=gradient_table.dtype,
        source_box_extent=extent,
        sumpy_kernel=sknl.AxisTargetDerivative(first.axis, source),
        derive_kernel_func=False,
        precomputed_q_points=gradient_table.q_points,
        symmetry_source_direction=source_direction,
        progress_bar=False,
    )
    nodes = gradient_table.q_points.reshape(q, -1, dim)[:, 0, 0]
    expected = np.stack(
        np.meshgrid(*([nodes] * dim), indexing="ij"), axis=-1
    ).reshape(-1, dim)
    if not np.allclose(
        gradient_table.q_points,
        expected,
        rtol=0,
        atol=8 * np.finfo(nodes.dtype).eps * extent,
    ) or not np.all((nodes > 0) & (nodes < extent)):
        raise ValueError("expected an interior tensor grid in Cartesian order")

    bary = barycentric_lagrange_weights(nodes) if q > 1 else np.ones(1)
    deriv = _differentiation(nodes, bary)

    # Evaluate only on symmetry-unique (case, target) pairs required by orbit ids
    ids = np.asarray(table._get_invariant_entry_ids(), dtype=np.int64)
    n_q = int(table.n_q_points)
    n_pairs = int(table.n_pairs)
    cases = ids // n_pairs
    rem = ids % n_pairs
    smodes = rem // n_q
    tpts = rem % n_q
    ct_keys = cases * n_q + tpts
    uniq_ct, ct_inv = np.unique(ct_keys, return_inverse=True)
    u_cases = uniq_ct // n_q
    u_tpts = uniq_ct % n_q

    targets = np.asarray(
        [
            table.find_target_point(int(t), int(c))
            for c, t in zip(u_cases, u_tpts, strict=True)
        ],
        dtype=np.float64,
    )
    bnd = _boundary_converged(
        nodes,
        bary,
        extent,
        targets,
        dim,
        first.axis,
        direction,
        radial_factor,
        table.dtype,
        boundary_tolerance,
    )

    first_data = _full_table_data(gradient_table)
    if subtract_gradient is not None:
        first_data = first_data - _full_table_data(subtract_gradient)
    grad_ct = first_data.reshape(table.n_cases, n_q, n_q)[u_cases, :, u_tpts]
    interior = _apply_directional_diff_t(grad_ct, deriv, direction, q, dim)
    reduced_vals = (bnd - interior)[ct_inv, smodes]

    table.set_reduced_table_data(ids, reduced_vals)
    table.mode_normalizers[:] = gradient_table.mode_normalizers
    table.is_built = True
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    return table


def assemble_mixed_screened_tables_for_wrangler(
    wrangler, source_extra_kwargs, parameters
):
    """Assemble physical 2D/3D mixed screened tables from Laplace mixed base tables."""
    sknl = _require_sumpy_kernel()
    from volumential.kernels.symmetry import _extract_symmetry_source_direction

    outputs = wrangler.tree_indep.target_kernels
    is_mixed = all(
        _is_screened_mixed_kernel(k)
        and getattr(wrangler.near_field_table[repr(k)][0], "integral_knl", None)
        == k.replace_base_kernel(sknl.LaplaceKernel(k.dim))
        for k in outputs
    )
    if not is_mixed:
        for k in outputs:
            base = k.get_base_kernel() if hasattr(k, "get_base_kernel") else k
            if not isinstance(base, (sknl.HelmholtzKernel, sknl.YukawaKernel)):
                continue
            for tbl in wrangler.near_field_table.get(repr(k), ()):
                tknl = getattr(tbl, "integral_knl", None)
                tbase = (
                    tknl.get_base_kernel()
                    if tknl is not None and hasattr(tknl, "get_base_kernel")
                    else tknl
                )
                if isinstance(tbase, sknl.LaplaceKernel) or getattr(
                    tbl, "kernel_type", None
                ) in ("log", "inv_power"):
                    raise ValueError(
                        f"Laplace proxy near-field table cannot be used for {base!r}; "
                        "supply physical per-level screened tables (for example via "
                        "volumential.tables.windowed_rke.assemble_windowed_parameterized_table)."
                    )
        return None

    sboxes = wrangler.traversal.source_boxes.get(wrangler.queue)
    levels = wrangler.tree.box_levels.get(wrangler.queue)[sboxes]
    tables = {}
    for k in outputs:
        base = k.get_base_kernel()
        name = _screened_param_name(base)
        src = k.inner_kernel
        if isinstance(src, sknl.AxisSourceDerivative):
            kw: dict[str, Any] = {"source_axis": src.axis}
        else:
            direction = _extract_symmetry_source_direction(
                k, source_extra_kwargs, wrangler.queue
            )
            if direction is None:
                raise ValueError(
                    f"mixed split table requires the fixed source direction {src.dir_vec_name!r}"
                )
            kw = {"source_direction": direction, "direction_name": src.dir_vec_name}
        tables[repr(k)] = [
            build_mixed_screened_table(
                wrangler.queue,
                base,
                k.axis,
                wrangler.quad_order,
                float(wrangler.tree.root_extent) * 0.5**lev,
                parameters[name],
                split=True,
                laplace_mixed=wrangler.near_field_table[repr(k)][0],
                **kw,
            )
            for lev in range(int(levels.min()), int(levels.max()) + 1)
        ]
    return tables


__all__ = [
    "assemble_mixed_screened_tables_for_wrangler",
    "build_mixed_screened_table",
    "mixed_biharmonic_table",
    "mixed_laplace_table",
    "validate_screened_mixed_tables",
]
