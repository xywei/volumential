# SPDX-License-Identifier: MIT
"""Helpers shared by the Duffy-radial table tests."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from sumpy.point_calculus import CalculusPatch

import volumential.nearfield_potential_table as npt


def pick_far_positive_case_id(table) -> int:
    """Return the id of the farthest strictly-positive interaction case."""
    case_vecs = np.asarray(table.interaction_case_vecs, dtype=np.int64)
    positive_ids = [i for i, vec in enumerate(case_vecs) if np.all(vec > 0)] or list(range(len(case_vecs)))
    return max(positive_ids, key=lambda i: int(np.dot(case_vecs[i], case_vecs[i])))


def tensor_box_integral(dim, order, func, *, box_extent=1.0, complex_valued=False):
    """Integrate *func* over ``[0, box_extent]^dim`` via tensor-product Gauss-Legendre."""
    nodes_1d, weights_1d = leggauss(order)
    scale = float(box_extent)
    nodes_1d = 0.5 * scale * (nodes_1d + 1.0)
    weights_1d = 0.5 * scale * weights_1d

    grids = np.meshgrid(*([nodes_1d] * dim), indexing="ij")
    weights = np.ones_like(grids[0], dtype=np.float64)
    for wg in np.meshgrid(*([weights_1d] * dim), indexing="ij"):
        weights *= wg

    values = np.asarray(func(*grids))
    if complex_valued:
        return np.sum(weights * np.asarray(values, dtype=np.complex128))
    if np.iscomplexobj(values):
        imag_max = float(np.max(np.abs(np.imag(values)))) if values.size else 0.0
        real_scale = max(1.0, float(np.max(np.abs(np.real(values))))) if values.size else 1.0
        if imag_max > 256.0 * np.finfo(np.float64).eps * real_scale:
            raise AssertionError(f"unexpected imaginary residue {imag_max:.3e} in real integrand")
        values = np.real(values)
    return float(np.sum(weights * np.asarray(values, dtype=np.float64)))


def target_x_derivative_via_calculus_patch(potential_at, target, h=1.0e-3):
    """Compute d/d(target_x) of *potential_at* via a 1D 4th-order CalculusPatch."""
    cpatch = CalculusPatch(center=np.array([target[0]], dtype=np.float64), h=float(h), order=4)
    values = np.empty(cpatch.points.shape[1], dtype=np.float64)
    for i, x in enumerate(cpatch.x):
        shifted = np.array(target, copy=True)
        shifted[0] = x
        values[i] = potential_at(shifted)

    deriv_values = cpatch.dx(values)
    center_value = float(deriv_values[int(np.argmin(np.abs(cpatch.x - target[0])))])
    try:
        centered = float(cpatch.eval_at_center(deriv_values))
    except Exception:
        return center_value
    if np.isfinite(centered) and np.isclose(centered, center_value, rtol=1.0e-3, atol=1.0e-14):
        return centered
    return center_value


def target_x_derivative_via_fd4(potential_at, target, h):
    """Compute d/d(target_x) of *potential_at* via 4th-order central finite differences."""
    x0, step = float(np.real(target[0])), float(h)
    evals = {}
    for shift in (-2.0, -1.0, 1.0, 2.0):
        shifted = np.array(target, copy=True)
        shifted[0] = x0 + shift * step
        evals[shift] = potential_at(shifted)
    return (-evals[2.0] + 8.0 * evals[1.0] - 8.0 * evals[-1.0] + evals[-2.0]) / (12.0 * step)


def build_duffy_table(
    queue,
    *,
    dim,
    q_order,
    output_kernel,
    kernel_func=None,
    kernel_type="rigid",
    table_dtype=np.float64,
    source_box_extent=1.0,
    source_box_level=0,
    regular_quad_order=6,
    radial_quad_order=21,
    kernel_kwargs=None,
):
    """Construct and build a batched Duffy-radial near-field table."""
    table = npt.NearFieldInteractionTable(
        quad_order=q_order,
        dim=dim,
        build_method="DuffyRadial",
        kernel_func=kernel_func,
        kernel_type=kernel_type,
        sumpy_kernel=output_kernel,
        source_box_extent=source_box_extent,
        dtype=table_dtype,
        progress_bar=False,
    )
    table.source_box_level = int(source_box_level)
    table.table_root_extent = 1.0
    table.build_table_via_duffy_radial(
        queue=queue,
        radial_rule="tanh-sinh-fast",
        regular_quad_order=regular_quad_order,
        radial_quad_order=radial_quad_order,
        **(kernel_kwargs or {}),
    )
    return table
