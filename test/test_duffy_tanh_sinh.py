# SPDX-License-Identifier: MIT
"""Accuracy, complex-preservation, and node-set tests for Duffy tanh-sinh quadrature."""

import math
import warnings

import numpy as np
import pytest

import volumential.singular_integral_2d as squad
from volumential.singular_integral_2d import (
    box_quad,
    box_quad_duffy_radial,
    box_quad_duffy_radial_nd,
)


def test_radial_duffy_exact_unit_square_integrals():
    # int_{[0,1]^2} 1/r dx dy = 2 * arcsinh(1)
    exact_inv_r = 2.0 * math.asinh(1.0)
    val, _ = box_quad_duffy_radial(
        lambda x, y: 1.0 / np.sqrt(x * x + y * y),
        0.0, 1.0, 0.0, 1.0, (0.0, 0.0),
        radial_rule="tanh-sinh-fast", deg_theta=20, radial_quad_order=61,
    )
    assert abs(val - exact_inv_r) < 1e-13

    # int_{[0,1]^2} log(r) dx dy = (pi/2 - 3 + log(2)) / 2
    exact_log_r = 0.5 * (0.5 * math.pi - 3.0 + math.log(2.0))
    val_log, _ = box_quad(
        lambda x, y: np.log(np.sqrt(x * x + y * y)),
        0.0, 1.0, 0.0, 1.0, (0.0, 0.0),
    )
    assert abs(val_log - exact_log_r) < 1e-13


def test_radial_duffy_2d_and_3d_match_adaptive_baseline():
    for func in (
        lambda x, y: np.log(np.sqrt(x * x + y * y)),
        lambda x, y: math.exp(x - 0.3 * y) / np.sqrt(x * x + y * y),
    ):
        ref, _ = box_quad_duffy_radial(
            func, 0.0, 1.0, 0.0, 1.0, (0.0, 0.0), radial_rule="adaptive", deg_theta=16
        )
        val, _ = box_quad_duffy_radial(
            func, 0.0, 1.0, 0.0, 1.0, (0.0, 0.0),
            radial_rule="tanh-sinh-fast", deg_theta=16, radial_quad_order=61,
        )
        assert abs(val - ref) / max(1.0, abs(ref)) < 1e-11

    bounds3 = [(0.0, 1.0)] * 3
    f3 = lambda x, y, z: 1.0 / np.sqrt(x * x + y * y + z * z)
    ref3, _ = box_quad_duffy_radial_nd(
        f3, bounds3, (0.0, 0.0, 0.0), radial_rule="adaptive", deg_regular=8
    )
    for rule, order in (("tanh-sinh-fast", 41), ("tanh-sinh", 20)):
        val3, _ = box_quad_duffy_radial_nd(
            f3, bounds3, (0.0, 0.0, 0.0),
            radial_rule=rule, deg_regular=8, radial_quad_order=order,
        )
        assert abs(val3 - ref3) / max(1.0, abs(ref3)) < 1e-8


@pytest.mark.parametrize("radial_rule", ["tanh-sinh-fast", "tanh-sinh", "adaptive"])
def test_radial_duffy_preserves_complex_integrand(radial_rule):
    real_f = lambda x, y: np.log(np.sqrt(x * x + y * y))
    comp_f = lambda x, y: (1.0 - 2.0j) * real_f(x, y)

    with warnings.catch_warnings():
        warnings.simplefilter("error", np.exceptions.ComplexWarning)
        re_val, _ = box_quad_duffy_radial(
            real_f, 0.0, 1.0, 0.0, 1.0, (0.0, 0.0),
            radial_rule=radial_rule, deg_theta=8, radial_quad_order=41, mp_dps=20,
        )
        co_val, _ = box_quad_duffy_radial(
            comp_f, 0.0, 1.0, 0.0, 1.0, (0.0, 0.0),
            radial_rule=radial_rule, deg_theta=8, radial_quad_order=41, mp_dps=20,
        )
    assert not np.iscomplexobj(re_val)
    assert np.iscomplexobj(co_val)
    assert abs(co_val - (1.0 - 2.0j) * re_val) <= 1e-10 * abs(re_val)


@pytest.mark.parametrize("order", [15, 20, 25])
def test_mpmath_tanh_sinh_rule_weights_sum_to_one_and_integrate_log(order):
    nodes, weights = squad._duffy_radial_nodes_weights("tanh-sinh", order, 50)
    assert np.all((nodes > 0.0) & (nodes < 1.0))
    assert np.all(weights > 0.0)
    assert abs(float(np.sum(weights)) - 1.0) < 1e-14
    assert abs(float(np.dot(weights, np.log(nodes))) + 1.0) < 1e-12


def test_mpmath_tanh_sinh_refuses_excessive_level():
    with pytest.raises(ValueError, match="tanh-sinh-fast"):
        squad._duffy_radial_nodes_weights("tanh-sinh", 141, 50)
    max_order = 5 * squad._MPMATH_TANH_SINH_MAX_LEVEL + 4
    with pytest.raises(ValueError, match="level 17"):
        squad._duffy_radial_nodes_weights("tanh-sinh", max_order + 1, 50)
    with pytest.raises(ValueError, match=r"about 2\*\*1024 nodes"):
        squad._duffy_radial_nodes_weights("tanh-sinh", 5105, 50)
