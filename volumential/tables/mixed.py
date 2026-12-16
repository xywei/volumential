# SPDX-License-Identifier: MIT
"""Distributional mixed source/target derivatives of 2D Laplace and screened kernels."""

from __future__ import annotations

from math import pi
from numbers import Integral

import numpy as np
from sumpy.kernel import (
    AxisSourceDerivative,
    AxisTargetDerivative,
    DirectionalSourceDerivative,
    HelmholtzKernel,
    LaplaceKernel,
    YukawaKernel,
)

from volumential.kernels.symmetry import _extract_symmetry_source_direction
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d,
)
from volumential.tables.table import (
    EXTERNAL_TABLE_BUILD_METHOD,
    DuffyBuildConfig,
    NearFieldInteractionTable,
)


def _differentiation(nodes, weights):
    """Return spectral differentiation matrix ``D`` where ``D[a, b] = l_b'(nodes[a])``."""
    differences = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(differences, 1.0)
    matrix = weights[None, :] / (weights[:, None] * differences)
    np.fill_diagonal(matrix, 0.0)
    np.fill_diagonal(matrix, -matrix.sum(axis=1))
    return matrix


def _boundary(
    nodes,
    bary,
    extent,
    targets,
    target_axis,
    direction,
    order,
    radial_factor,
    dtype,
):
    """Integrate ``(n . v) * l_source`` times the first target derivative on the four edges."""
    points, weights = np.polynomial.legendre.leggauss(order)
    coords = extent * (points + 1) / 2
    weights = extent * weights / 2
    q = len(nodes)
    tangential = np.array(
        [evaluate_lagrange_basis_1d(nodes, i, coords, bary) for i in range(q)]
    )
    result = np.zeros((len(targets), q * q), dtype=dtype)
    for axis, component in enumerate(direction):
        if component == 0:
            continue
        for face, normal in ((0.0, -1.0), (extent, 1.0)):
            fixed = np.array(
                [evaluate_lagrange_basis_1d(nodes, i, face, bary) for i in range(q)]
            )
            basis = (
                fixed[:, None, None] * tangential[None, :, :]
                if axis == 0
                else tangential[:, None, :] * fixed[None, :, None]
            )
            edge = np.empty((order, 2))
            edge[:, axis], edge[:, 1 - axis] = face, coords
            for lo in range(0, len(targets), 256):
                sl = slice(lo, lo + 256)
                d = targets[sl, None, :] - edge
                grad = d[:, :, target_axis] * radial_factor(
                    np.linalg.norm(d, axis=2)
                )
                result[sl] += (
                    normal * component * grad * weights
                ) @ basis.reshape(q * q, order).T
    return result


def mixed_laplace_table(
    gradient_table,
    source_axis=None,
    *,
    source_direction=None,
    direction_name="direction",
    boundary_tolerance=2e-13,
):
    r"""Assemble a 2D mixed Laplace table using a built first target-derivative table.

    Supply either a Cartesian source axis or a fixed (possibly non-unit)
    two-component source direction. For ``G = -log(r) / (2 * pi)`` the diagonal
    contact coefficient is ``+delta_ij / 2``. Integration by parts includes this
    coefficient automatically, together with the zero-extension boundary term.
    """
    first = gradient_table.integral_knl
    if not isinstance(first, AxisTargetDerivative) or not isinstance(
        first.inner_kernel, LaplaceKernel
    ):
        raise ValueError(
            "a built 2D first target-derivative Laplace table is required"
        )
    return _mixed_table(
        gradient_table,
        source_axis,
        source_direction,
        direction_name,
        boundary_tolerance,
        lambda r: -1 / (2 * pi * r * r),
    )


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
    """Build a physical-size 2D mixed table for a positive real wavenumber or screening rate.

    With ``split=True``, integrate the screened-minus-Laplace remainder by parts
    and add the regularized Laplace channel. Only that channel carries contact.
    """
    from scipy.special import hankel1, k1

    if kernel.dim != 2 or not isinstance(kernel, (HelmholtzKernel, YukawaKernel)):
        raise ValueError("expected a 2D Helmholtz or Yukawa kernel")
    if (
        not np.isscalar(parameter)
        or not np.isrealobj(parameter)
        or not np.isfinite(parameter)
        or parameter <= 0
    ):
        raise ValueError("parameter must be finite, real and positive")
    if not isinstance(target_axis, Integral) or target_axis not in (0, 1):
        raise ValueError("target_axis must be 0 or 1")
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("extent must be finite and positive")
    helmholtz = isinstance(kernel, HelmholtzKernel)
    dtype = np.complex128 if helmholtz else np.float64
    name = kernel.helmholtz_k_name if helmholtz else kernel.yukawa_lambda_name
    if build_config is None:
        build_config = DuffyBuildConfig(
            regular_quad_order=max(24, 2 * q),
            radial_quad_order=max(49, 4 * q + 1),
        )

    def first_table(base, table_dtype, parameters):
        table = NearFieldInteractionTable(
            q,
            dim=2,
            dtype=table_dtype,
            source_box_extent=extent,
            sumpy_kernel=AxisTargetDerivative(target_axis, base),
            derive_kernel_func=False,
            progress_bar=False,
        )
        table.build_table(queue=queue, build_config=build_config, **parameters)
        return table

    first = first_table(kernel, dtype, {name: parameter})
    args = (source_axis, source_direction, direction_name, boundary_tolerance)
    if helmholtz:

        def screened_factor(r):
            return -0.25j * parameter * hankel1(1, parameter * r) / r

    else:

        def screened_factor(r):
            return -parameter * k1(parameter * r) / (2 * pi * r)

    if laplace_mixed is not None and not split:
        raise ValueError("supplying a Laplace mixed table requires split=True")
    if split:
        laplace = first_table(LaplaceKernel(2), np.float64, {})
        if laplace_mixed is None:
            singular = mixed_laplace_table(
                laplace,
                source_axis,
                source_direction=source_direction,
                direction_name=direction_name,
                boundary_tolerance=boundary_tolerance,
            )
        else:
            source = (
                AxisSourceDerivative(source_axis, LaplaceKernel(2))
                if source_axis is not None
                else DirectionalSourceDerivative(LaplaceKernel(2), direction_name)
            )
            if (
                not laplace_mixed.is_built
                or laplace_mixed.quad_order != q
                or laplace_mixed.integral_knl
                != AxisTargetDerivative(target_axis, source)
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
            lambda r: screened_factor(r) + 1 / (2 * pi * r * r),
            subtract_gradient=laplace,
        )
        laplace_data = (
            singular.reconstruct_full_table_from_symmetry()
            if singular.table_data_is_symmetry_reduced
            else singular.data
        )
        table.set_reduced_table_data(
            table.reduced_entry_ids,
            table.data + laplace_data[table.reduced_entry_ids],
        )
    else:
        table = _mixed_table(first, *args, screened_factor)
    setattr(table, name, parameter)
    return table


def validate_screened_mixed_tables(
    tables_by_name, parameters, tree, traversal, queue, source_kwargs
):
    """Check physical level coverage and the direction of regularized screened inputs."""
    extents = None
    for tables in tables_by_name.values():
        first = getattr(tables[0], "integral_knl", None)
        if (
            not isinstance(first, AxisTargetDerivative)
            or first.dim != 2
            or not isinstance(
                first.inner_kernel,
                (AxisSourceDerivative, DirectionalSourceDerivative),
            )
            or not isinstance(
                first.inner_kernel.inner_kernel,
                (HelmholtzKernel, YukawaKernel),
            )
        ):
            continue
        base = first.get_base_kernel()
        name = (
            base.helmholtz_k_name
            if isinstance(base, HelmholtzKernel)
            else base.yukawa_lambda_name
        )
        parameter = parameters[name]
        if extents is None:
            source_boxes = traversal.source_boxes.get(queue)
            levels = np.unique(tree.box_levels.get(queue)[source_boxes]).astype(
                int
            )
            extents = tree.root_extent * 0.5**levels
        widths = [t.source_box_extent for t in tables]
        if any(
            not np.any(np.isclose(widths, extent, rtol=1e-12, atol=0))
            for extent in extents
        ):
            raise ValueError(
                "screened mixed tables must cover every physical source box width"
            )
        direction = _extract_symmetry_source_direction(first, source_kwargs, queue)
        for table in tables:
            if hasattr(table, name) and getattr(table, name) != parameter:
                raise ValueError(
                    f"screened mixed table parameter {name} differs from the FMM parameter"
                )
            if isinstance(first.inner_kernel, DirectionalSourceDerivative) and (
                direction is None
                or table.symmetry_source_direction is None
                or not np.allclose(table.symmetry_source_direction, direction)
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
    """Assemble a reduced mixed-derivative table via integration by parts."""
    first = gradient_table.integral_knl
    if not gradient_table.is_built or gradient_table.dim != 2:
        raise ValueError("a built 2D first target-derivative table is required")
    if (source_axis is None) == (source_direction is None):
        raise ValueError("supply exactly one source_axis or source_direction")
    if not np.isfinite(boundary_tolerance) or boundary_tolerance <= 0:
        raise ValueError("boundary_tolerance must be finite and positive")
    if source_axis is None:
        direction = np.asarray(source_direction, dtype=np.float64)
        if direction.shape != (2,) or not np.all(np.isfinite(direction)):
            raise ValueError("source_direction must contain two finite components")
        source = DirectionalSourceDerivative(first.inner_kernel, direction_name)
    else:
        if not isinstance(source_axis, Integral) or source_axis not in (0, 1):
            raise ValueError("source_axis must be 0 or 1 in 2D")
        direction = np.eye(2)[source_axis]
        source = AxisSourceDerivative(source_axis, first.inner_kernel)

    q = gradient_table.quad_order
    extent = gradient_table.source_box_extent
    table = NearFieldInteractionTable(
        q,
        dim=2,
        dtype=gradient_table.dtype,
        source_box_extent=extent,
        sumpy_kernel=AxisTargetDerivative(first.axis, source),
        derive_kernel_func=False,
        precomputed_q_points=gradient_table.q_points,
        symmetry_source_direction=source_direction,
        progress_bar=False,
    )
    nodes = gradient_table.q_points.reshape(q, q, 2)[:, 0, 0]
    expected = np.stack(
        np.meshgrid(nodes, nodes, indexing="ij"), axis=-1
    ).reshape(-1, 2)
    if (
        not np.allclose(
            gradient_table.q_points,
            expected,
            rtol=0,
            atol=8 * np.finfo(nodes.dtype).eps * extent,
        )
        or not np.all((nodes > 0) & (nodes < extent))
    ):
        raise ValueError("expected an interior tensor grid in Cartesian order")
    bary = barycentric_lagrange_weights(nodes)
    derivative = _differentiation(nodes, bary)
    directional = direction[0] * np.kron(derivative, np.eye(q)) + direction[
        1
    ] * np.kron(np.eye(q), derivative)
    targets = np.array(
        [
            table.find_target_point(t, c)
            for c in range(table.n_cases)
            for t in range(table.n_q_points)
        ]
    )
    order = max(12, 2 * q)
    previous = _boundary(
        nodes,
        bary,
        extent,
        targets,
        first.axis,
        direction,
        order,
        radial_factor,
        table.dtype,
    )
    for _ in range(8):
        order *= 2
        boundary = _boundary(
            nodes,
            bary,
            extent,
            targets,
            first.axis,
            direction,
            order,
            radial_factor,
            table.dtype,
        )
        if np.max(abs(boundary - previous)) <= boundary_tolerance * (
            1 + np.max(abs(boundary))
        ):
            break
        previous = boundary
    else:
        raise ValueError("mixed derivative edge integration failed to converge")

    first_data = (
        gradient_table.reconstruct_full_table_from_symmetry()
        if gradient_table.table_data_is_symmetry_reduced
        else gradient_table.data
    )
    if subtract_gradient is not None:
        sub_data = (
            subtract_gradient.reconstruct_full_table_from_symmetry()
            if subtract_gradient.table_data_is_symmetry_reduced
            else subtract_gradient.data
        )
        first_data = first_data - sub_data
    gradient = first_data.reshape(table.n_cases, q * q, q * q)
    full = (
        boundary.reshape(gradient.shape).transpose(0, 2, 1)
        - directional.T @ gradient
    ).ravel()
    ids = table._get_invariant_entry_info()["entry_ids"]
    table.set_reduced_table_data(ids, full[ids])
    table.mode_normalizers[:] = gradient_table.mode_normalizers
    table.is_built = True
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    return table


def assemble_mixed_screened_tables_for_wrangler(
    wrangler, source_extra_kwargs, parameters
):
    """Assemble physical 2D mixed screened tables from Laplace mixed base tables."""
    outputs = wrangler.tree_indep.target_kernels
    is_mixed_screened = all(
        isinstance(k, AxisTargetDerivative)
        and k.dim == 2
        and isinstance(
            k.inner_kernel, (AxisSourceDerivative, DirectionalSourceDerivative)
        )
        and isinstance(
            k.inner_kernel.inner_kernel, (HelmholtzKernel, YukawaKernel)
        )
        and getattr(wrangler.near_field_table[repr(k)][0], "integral_knl", None)
        == k.replace_base_kernel(LaplaceKernel(2))
        for k in outputs
    )
    if not is_mixed_screened:
        for k in outputs:
            base = k.get_base_kernel() if hasattr(k, "get_base_kernel") else k
            if not isinstance(base, (HelmholtzKernel, YukawaKernel)):
                continue
            for tbl in wrangler.near_field_table.get(repr(k), ()):
                tbl_knl = getattr(tbl, "integral_knl", None)
                tbl_base = (
                    tbl_knl.get_base_kernel()
                    if tbl_knl is not None and hasattr(tbl_knl, "get_base_kernel")
                    else tbl_knl
                )
                if isinstance(tbl_base, LaplaceKernel) or getattr(
                    tbl, "kernel_type", None
                ) in ("log", "inv_power"):
                    raise ValueError(
                        f"Laplace proxy near-field table cannot be used for {base!r}; "
                        "supply physical per-level screened tables (for example via "
                        "volumential.tables.windowed_rke.assemble_windowed_parameterized_table)."
                    )
        return None

    source_boxes = wrangler.traversal.source_boxes.get(wrangler.queue)
    levels = wrangler.tree.box_levels.get(wrangler.queue)[source_boxes]
    tables = {}
    for k in outputs:
        base = k.get_base_kernel()
        name = (
            base.helmholtz_k_name
            if isinstance(base, HelmholtzKernel)
            else base.yukawa_lambda_name
        )
        source = k.inner_kernel
        if isinstance(source, AxisSourceDerivative):
            kwargs = {"source_axis": source.axis}
        else:
            direction = _extract_symmetry_source_direction(
                k, source_extra_kwargs, wrangler.queue
            )
            if direction is None:
                raise ValueError(
                    f"mixed split table requires the fixed source direction {source.dir_vec_name!r}"
                )
            kwargs = {
                "source_direction": direction,
                "direction_name": source.dir_vec_name,
            }
        tables[repr(k)] = [
            build_mixed_screened_table(
                wrangler.queue,
                base,
                k.axis,
                wrangler.quad_order,
                float(wrangler.tree.root_extent) * 0.5**level,
                parameters[name],
                split=True,
                laplace_mixed=wrangler.near_field_table[repr(k)][0],
                **kwargs,
            )
            for level in range(int(levels.min()), int(levels.max()) + 1)
        ]
    return tables


__all__ = [
    "assemble_mixed_screened_tables_for_wrangler",
    "build_mixed_screened_table",
    "mixed_laplace_table",
    "validate_screened_mixed_tables",
]
