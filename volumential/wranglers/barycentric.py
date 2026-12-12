# SPDX-License-Identifier: MIT
__doc__ = """Barycentric interpolation matrices and Gauss-Legendre nodes.

These build the one-dimensional operators that the Helmholtz-split
smooth-correction quadrature uses to resample box values onto a finer
tensor-product rule.
"""

import numpy as np

from volumential.lagrange import barycentric_lagrange_weights


def _gauss_legendre_nodes_and_weights(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights of *order*, mapped to ``[0, 1]``."""
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    return (0.5 * (nodes + 1.0), 0.5 * weights)


def _barycentric_interp_matrix(source_nodes, target_nodes) -> np.ndarray:
    """Matrix taking values at *source_nodes* to values at *target_nodes*.

    Uses the barycentric form of Lagrange interpolation; a target node that
    coincides with a source node gets that source value exactly.
    """
    source_nodes = np.asarray(source_nodes, dtype=np.float64)
    target_nodes = np.asarray(target_nodes, dtype=np.float64)

    if source_nodes.size == 1:
        return np.ones((target_nodes.size, 1), dtype=np.float64)

    weights = barycentric_lagrange_weights(source_nodes)
    interp_mat = np.empty((target_nodes.size, source_nodes.size), dtype=np.float64)

    for i, x_tgt in enumerate(target_nodes):
        diff = x_tgt - source_nodes
        hit = np.where(diff == 0.0)[0]
        if hit.size:
            interp_mat[i, :] = 0.0
            interp_mat[i, int(hit[0])] = 1.0
            continue

        terms = weights / diff
        interp_mat[i, :] = terms / np.sum(terms)

    return interp_mat

# vim: filetype=pyopencl:foldmethod=marker
