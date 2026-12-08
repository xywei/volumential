"""Host Lagrange evaluations go through the barycentric library helpers.

The List 4 upsampling rule and the basis L1 norms of the RKE table assembly
used to evaluate Lagrange basis polynomials with their own product formula.
They now call :func:`volumential.wranglers.barycentric._barycentric_interp_matrix`
and :func:`volumential.lagrange.evaluate_lagrange_basis_1d`.  These tests hold
both against the product formula they replaced, to 1e-13 relative, for
orders 1 to 8.
"""

__copyright__ = "Copyright (C) 2026 Xiaoyu Wei"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

from itertools import pairwise, product
from types import SimpleNamespace

import numpy as np
import pytest


RTOL = 1e-13
ORDERS = range(1, 9)


def _product_basis(nodes, points):
    """``values[i, j]`` = L_j(points[i]) by the product formula."""
    values = np.ones((len(points), len(nodes)))
    for j, node_j in enumerate(nodes):
        for k, node_k in enumerate(nodes):
            if k != j:
                values[:, j] *= (points - node_k) / (node_j - node_k)
    return values


def _product_basis_l1_norms(table):
    """The basis L1 norms of the RKE assembly, by the product formula.

    This is the former body of
    :func:`volumential.rke_table_assembly._basis_l1_norms`, unchanged.
    """
    q = int(table.quad_order)
    extent = float(table.source_box_extent)
    dim = int(table.dim)
    axis_nodes = np.array(
        [p[dim - 1] for p in table.q_points[:q]], dtype=np.float64
    )
    breakpoints = np.unique(
        np.concatenate(([0.0], np.sort(axis_nodes), [extent]))
    )
    gl_nodes, gl_weights = np.polynomial.legendre.leggauss(q)

    def lagrange_values(i, x):
        num = np.ones_like(x)
        den = 1.0
        for j in range(q):
            if j == i:
                continue
            num *= x - axis_nodes[j]
            den *= axis_nodes[i] - axis_nodes[j]
        return num / den

    one_d_l1 = np.zeros(q, dtype=np.float64)
    for left, right in pairwise(breakpoints):
        if right <= left:
            continue
        x = 0.5 * (right - left) * (gl_nodes + 1.0) + left
        w = 0.5 * (right - left) * gl_weights
        for i in range(q):
            one_d_l1[i] += abs(float(np.sum(w * lagrange_values(i, x))))
    norms = np.empty(q**dim, dtype=np.float64)
    for flat, multi in enumerate(product(range(q), repeat=dim)):
        acc = 1.0
        for axis_index in multi:
            acc *= one_d_l1[axis_index]
        norms[flat] = acc
    return norms


def _assert_close(actual, expected):
    scale = float(np.max(np.abs(expected)))
    assert float(np.max(np.abs(actual - expected))) <= RTOL * scale


@pytest.mark.parametrize("q_order", ORDERS)
def test_list4_basis_values_match_the_product_formula(q_order):
    from volumential.wranglers.list4_upsampling import (
        _lagrange_basis_values,
        list4_upsampled_q_order,
    )

    nodes = np.polynomial.legendre.leggauss(q_order)[0]
    fine_nodes = np.polynomial.legendre.leggauss(
        list4_upsampled_q_order(q_order, 1.5)
    )[0]
    # The finer rule, an even grid over the box, and the nodes themselves.
    points = np.concatenate([fine_nodes, np.linspace(-1.0, 1.0, 17), nodes])

    values = _lagrange_basis_values(nodes, points)
    assert values.shape == (len(points), q_order)
    _assert_close(values, _product_basis(nodes, points))
    np.testing.assert_array_equal(values[-q_order:], np.eye(q_order))


@pytest.mark.parametrize("q_order", ORDERS)
@pytest.mark.parametrize("extent", [1.0, 0.25])
def test_lagrange_basis_1d_matches_the_product_formula(q_order, extent):
    from volumential.lagrange import (
        barycentric_lagrange_weights,
        evaluate_lagrange_basis_1d,
    )

    nodes = 0.5 * extent * (np.polynomial.legendre.leggauss(q_order)[0] + 1.0)
    points = np.linspace(0.0, extent, 23)
    weights = barycentric_lagrange_weights(nodes)
    expected = _product_basis(nodes, points)
    for index in range(q_order):
        _assert_close(
            evaluate_lagrange_basis_1d(nodes, index, points, weights),
            expected[:, index],
        )


@pytest.mark.parametrize("q_order", ORDERS)
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("extent", [1.0, 0.25])
def test_rke_basis_l1_norms_match_the_product_formula(q_order, dim, extent):
    from volumential.rke_table_assembly import _basis_l1_norms

    nodes = 0.5 * extent * (np.polynomial.legendre.leggauss(q_order)[0] + 1.0)
    table = SimpleNamespace(
        quad_order=q_order,
        source_box_extent=extent,
        dim=dim,
        q_points=np.array(list(product(nodes, repeat=dim))),
    )

    norms = _basis_l1_norms(table)
    expected = _product_basis_l1_norms(table)
    assert norms.shape == (q_order**dim,)
    np.testing.assert_allclose(norms, expected, rtol=RTOL, atol=0)


# vim: filetype=pyopencl:foldmethod=marker
