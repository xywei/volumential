# SPDX-License-Identifier: MIT
"""Tests for the Lagrange interpolation weights used by the table builder."""

import numpy as np

from volumential.mesh import lagrange


def test_high_order_weights_remain_finite_after_float32_cast():
    q_order = 512
    nodes = 0.5 * (np.polynomial.legendre.leggauss(q_order)[0] + 1.0)

    weights = lagrange.barycentric_lagrange_weights(nodes)
    weights32 = weights.astype(np.float32)

    assert np.all(np.isfinite(weights))
    assert np.all(np.isfinite(weights32))
    np.testing.assert_allclose(
        np.max(np.abs(weights)), 1.0, rtol=0.0, atol=0.0
    )

    terms = weights32 / (np.float32(0.5) - nodes.astype(np.float32))
    basis_values = terms / np.sum(terms)

    assert np.all(np.isfinite(basis_values))
    np.testing.assert_allclose(
        np.sum(basis_values), 1.0, rtol=1.0e-6, atol=1.0e-6
    )


# vim: foldmethod=marker:filetype=python
