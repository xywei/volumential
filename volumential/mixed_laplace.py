"""Distributional mixed source/target derivatives of the two-dimensional Laplace kernel."""

from math import pi
from numbers import Integral

import numpy as np
from sumpy.kernel import AxisSourceDerivative, AxisTargetDerivative, DirectionalSourceDerivative, LaplaceKernel

from volumential.lagrange import barycentric_lagrange_weights, evaluate_lagrange_basis_1d
from volumential.nearfield_potential_table import NearFieldInteractionTable


def _differentiation(nodes, weights):
    """D[a,b] is the derivative of cardinal polynomial b at node a."""
    differences = nodes[:, None]-nodes[None, :]
    np.fill_diagonal(differences, 1.)
    matrix = weights[None, :]/(weights[:, None]*differences)
    np.fill_diagonal(matrix, 0.)
    np.fill_diagonal(matrix, -matrix.sum(axis=1))
    return matrix


def _boundary(nodes, bary, extent, targets, target_axis, direction, order):
    """Integrate (n.v) l_source times the first target derivative on the four edges."""
    points, weights = np.polynomial.legendre.leggauss(order)
    coords = extent*(points+1)/2
    weights = extent*weights/2
    q = len(nodes)
    tangential = np.array([evaluate_lagrange_basis_1d(nodes, i, coords, bary) for i in range(q)])
    result = np.zeros((len(targets), q*q))
    for axis, component in enumerate(direction):
        if component == 0:
            continue
        for face, normal in ((0., -1.), (extent, 1.)):
            fixed = np.array([evaluate_lagrange_basis_1d(nodes, i, face, bary) for i in range(q)])
            basis = (fixed[:, None, None]*tangential[None, :, :] if axis == 0
                     else tangential[:, None, :]*fixed[None, :, None])
            edge = np.empty((order, 2))
            edge[:, axis], edge[:, 1-axis] = face, coords
            for lo in range(0, len(targets), 256):
                sl = slice(lo, lo+256)
                d = targets[sl, None, :] - edge
                grad = -d[:, :, target_axis]/(2*pi*np.sum(d*d, axis=2))
                result[sl] += (normal*component*grad*weights) @ basis.reshape(q*q, order).T
    return result


def mixed_laplace_table(gradient_table, source_axis=None, *, source_direction=None,
                        direction_name="direction", boundary_tolerance=2e-13):
    r"""Assemble a 2D mixed Laplace table using a built first target-derivative table.

    Supply either a Cartesian source axis or a fixed (possibly non-unit)
    two-component source direction. For G=−log(r)/(2π) the diagonal contact
    coefficient is +δ_ij/2. Integration by parts includes this coefficient
    automatically, together with the zero-extension boundary term.
    """
    from volumential.table_manager import EXTERNAL_TABLE_BUILD_METHOD

    first = gradient_table.integral_knl
    if (not gradient_table.is_built or gradient_table.dim != 2
            or not isinstance(first, AxisTargetDerivative)
            or not isinstance(first.inner_kernel, LaplaceKernel)):
        raise ValueError("a built 2D first target-derivative Laplace table is required")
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
    table = NearFieldInteractionTable(q, dim=2, dtype=gradient_table.dtype, source_box_extent=extent,
                                     sumpy_kernel=AxisTargetDerivative(first.axis, source),
                                     derive_kernel_func=False, precomputed_q_points=gradient_table.q_points,
                                     symmetry_source_direction=source_direction, progress_bar=False)
    nodes = gradient_table.q_points.reshape(q, q, 2)[:, 0, 0]
    expected = np.stack(np.meshgrid(nodes, nodes, indexing="ij"), axis=-1).reshape(-1, 2)
    if (not np.allclose(gradient_table.q_points, expected, rtol=0, atol=8*np.finfo(nodes.dtype).eps*extent)
            or not np.all((nodes > 0) & (nodes < extent))):
        raise ValueError("expected an interior tensor grid in Cartesian order")
    bary = barycentric_lagrange_weights(nodes)
    derivative = _differentiation(nodes, bary)
    directional = (direction[0]*np.kron(derivative, np.eye(q))
                   + direction[1]*np.kron(np.eye(q), derivative))
    targets = np.array([table.find_target_point(t, c) for c in range(table.n_cases)
                        for t in range(table.n_q_points)])
    order = max(12, 2*q)
    previous = _boundary(nodes, bary, extent, targets, first.axis, direction, order)
    for _ in range(8):
        order *= 2
        boundary = _boundary(nodes, bary, extent, targets, first.axis, direction, order)
        if np.max(abs(boundary-previous)) <= boundary_tolerance*(1+np.max(abs(boundary))):
            break
        previous = boundary
    else:
        raise ValueError("mixed Laplace edge integration failed to converge")

    first_data = (gradient_table.reconstruct_full_table_from_symmetry()
                  if gradient_table.table_data_is_symmetry_reduced else gradient_table.data)
    gradient = first_data.reshape(table.n_cases, q*q, q*q)
    full = (boundary.reshape(gradient.shape).transpose(0, 2, 1)
            - directional.T @ gradient).ravel()
    ids = table._get_invariant_entry_info()["entry_ids"]
    table.set_reduced_table_data(ids, full[ids])
    table.mode_normalizers[:] = gradient_table.mode_normalizers
    table.is_built = True
    table.build_method = EXTERNAL_TABLE_BUILD_METHOD
    return table
