# SPDX-License-Identifier: MIT
"""Manufactured-solution tests for the batched Duffy-radial table builder."""

import numpy as np
import pytest
from pymbolic import var
from sumpy.kernel import AxisTargetDerivative, ExpressionKernel, LaplaceKernel, YukawaKernel

import volumential.nearfield_potential_table as npt
from volumential.table_manager import ConstantKernel

try:
    from _duffy_test_utils import (
        build_duffy_table,
        pick_far_positive_case_id,
        target_x_derivative_via_calculus_patch,
        tensor_box_integral,
    )
except ImportError:
    from test._duffy_test_utils import (
        build_duffy_table,
        pick_far_positive_case_id,
        target_x_derivative_via_calculus_patch,
        tensor_box_integral,
    )


class _Laplace1DKernel(ExpressionKernel):
    init_arg_names = ("dim",)
    is_complex_valued = False
    mapper_method = "map_expression_kernel"

    def __init__(self):
        d0 = var("d0")
        super().__init__(1, expression=-0.5 * (d0 * d0) ** 0.5, global_scaling_const=1)


class _HelmholtzPlaneWaveKernel(ExpressionKernel):
    init_arg_names = ("dim", "k")
    is_complex_valued = False
    mapper_method = "map_expression_kernel"

    def __init__(self, dim, k):
        self.k = float(k)
        super().__init__(dim, expression=var("cos")(self.k * var("d0")), global_scaling_const=1)

    def __getinitargs__(self):
        return (self.dim, self.k)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_duffy_batched_constant_kernel_matches_exact_volume(fp64_queue, dim):
    table = build_duffy_table(
        fp64_queue, dim=dim, q_order=1, output_kernel=ConstantKernel(dim),
        kernel_func=lambda *coords: np.ones(np.shape(coords[0])), kernel_type="const",
    )
    exact = table.source_box_extent**dim
    for case_id in range(table.n_cases):
        val = table.get_entry_data(table.get_entry_index(0, 0, case_id))
        assert abs(val - exact) / max(1.0, abs(exact)) < 1e-11


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_duffy_batched_helmholtz_plane_wave_matches_exact_values(fp64_queue, dim):
    k = 1.7
    knl = _HelmholtzPlaneWaveKernel(dim, k)
    table = build_duffy_table(
        fp64_queue, dim=dim, q_order=1, output_kernel=knl,
        kernel_func=lambda x, *r: np.cos(k * np.asarray(x)),
    )
    table_dx = build_duffy_table(
        fp64_queue, dim=dim, q_order=1, output_kernel=AxisTargetDerivative(0, knl),
        kernel_func=lambda x, *r: k * np.sin(k * np.asarray(x)),
    )
    case_id = pick_far_positive_case_id(table)
    entry_id = table.get_entry_index(0, 0, case_id)
    tx = float(table.find_target_point(0, case_id)[0])
    exact_pot = (np.sin(k * (1.0 - tx)) - np.sin(-k * tx)) / k
    exact_dpot = np.cos(k * tx) - np.cos(k * (1.0 - tx))
    assert abs(table.get_entry_data(entry_id) - exact_pot) / max(1.0, abs(exact_pot)) < 1e-8
    assert abs(table_dx.get_entry_data(entry_id) + exact_dpot) / max(1.0, abs(exact_dpot)) < 1e-8


@pytest.mark.parametrize(
    ("family", "dim", "tol"),
    [("laplace", 1, 1e-8), ("laplace", 2, 1e-8), ("laplace", 3, 1e-8), ("yukawa", 2, 1e-7), ("yukawa", 3, 1e-7)],
)
def test_duffy_batched_derivative_matches_finite_difference(fp64_queue, family, dim, tol):
    if family == "laplace":
        base_knl = _Laplace1DKernel() if dim == 1 else LaplaceKernel(dim)
        k_kwargs = {}
        base_func = (lambda x: -0.5 * np.abs(np.asarray(x))) if dim == 1 else npt.sumpy_kernel_to_lambda(base_knl)
        dx_func = (lambda x: 0.5 * np.sign(np.asarray(x))) if dim == 1 else npt.sumpy_kernel_to_lambda(AxisTargetDerivative(0, base_knl))
    else:
        base_knl = YukawaKernel(dim)
        k_kwargs = {base_knl.yukawa_lambda_name: 1.3}
        base_func = npt.sumpy_kernel_to_lambda(base_knl, parameter_values=k_kwargs)
        dx_func = npt.sumpy_kernel_to_lambda(AxisTargetDerivative(0, base_knl), parameter_values=k_kwargs)

    reg_q, rad_q, leg_q = {1: (6, 21, 250), 2: (8, 31, 80), 3: (6, 21, 30)}[dim]
    table_dx = build_duffy_table(
        fp64_queue, dim=dim, q_order=1, output_kernel=AxisTargetDerivative(0, base_knl),
        kernel_func=dx_func, regular_quad_order=reg_q, radial_quad_order=rad_q, kernel_kwargs=k_kwargs,
    )
    case_id = pick_far_positive_case_id(table_dx)
    entry_id = table_dx.get_entry_index(0, 0, case_id)
    target = np.asarray(table_dx.find_target_point(0, case_id), dtype=np.float64)

    def potential_at(tp):
        return tensor_box_integral(dim, leg_q, lambda *c: base_func(*[c[i] - tp[i] for i in range(dim)]))

    fd_deriv = target_x_derivative_via_calculus_patch(potential_at, target)
    assert abs(table_dx.get_entry_data(entry_id) + fd_deriv) / max(1.0, abs(fd_deriv)) < tol
