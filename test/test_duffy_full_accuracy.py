# SPDX-License-Identifier: MIT
"""High-cost accuracy sweeps for the batched Duffy-radial table builder (``--full-accuracy``)."""

import numpy as np
import pytest
from sumpy.kernel import (
    AxisSourceDerivative,
    AxisTargetDerivative,
    HelmholtzKernel,
    LaplaceKernel,
    YukawaKernel,
)

import volumential.nearfield_potential_table as npt

try:
    from _duffy_test_utils import (
        build_duffy_table,
        pick_far_positive_case_id,
        target_x_derivative_via_calculus_patch,
        target_x_derivative_via_fd4,
        tensor_box_integral,
    )
except ImportError:
    from test._duffy_test_utils import (
        build_duffy_table,
        pick_far_positive_case_id,
        target_x_derivative_via_calculus_patch,
        target_x_derivative_via_fd4,
        tensor_box_integral,
    )


def _exp_bump_on_box(extent, *coords):
    centers, alphas = (0.37, 0.61, 0.28), (8.0, 7.0, 5.0)
    r2 = sum(alphas[i] * (np.asarray(c, dtype=np.float64) / float(extent) - centers[i]) ** 2 for i, c in enumerate(coords))
    return np.exp(-r2)


def _contract_table(table, source_values, target_point_index, case_id):
    out = np.array(0, dtype=np.dtype(getattr(table, "dtype", np.float64)))
    for sm, val in enumerate(source_values):
        out = out + val * table.get_entry_data(case_id * table.n_pairs + sm * table.n_q_points + target_point_index)
    return out.item()


def _make_source_interp(table, source_values):
    modes = [table.get_mode(i) for i in range(table.n_q_points)]
    out_dtype = np.complex128 if np.issubdtype(np.dtype(table.dtype), np.complexfloating) else np.float64

    def interp(*coords):
        out = np.zeros_like(np.asarray(coords[0], dtype=out_dtype))
        for val, mode in zip(source_values, modes, strict=True):
            out = out + val * mode(*coords)
        return out

    return interp


def _case_config(kernel_family, dim):
    q_order, reg_q, rad_q, ref_q, fd_h = (4, 12, 61, 220, 2e-4) if dim == 2 else (3, 10, 41, 90, 5e-4)
    if kernel_family == "laplace":
        return dict(base_knl=LaplaceKernel(dim), kernel_kwargs={}, kernel_type="rigid", table_dtype=np.float64,
                    complex_valued=False, ref_deriv=target_x_derivative_via_calculus_patch, rel_tol=1e-8,
                    q_order=q_order, reg_q=reg_q, rad_q=rad_q, ref_q=ref_q, fd_h=fd_h)
    if kernel_family == "yukawa":
        knl = YukawaKernel(dim)
        return dict(base_knl=knl, kernel_kwargs={knl.yukawa_lambda_name: 1.3}, kernel_type="rigid", table_dtype=np.float64,
                    complex_valued=False, ref_deriv=target_x_derivative_via_calculus_patch, rel_tol=1e-8,
                    q_order=q_order, reg_q=reg_q, rad_q=rad_q, ref_q=ref_q, fd_h=fd_h)
    if kernel_family == "helmholtz":
        knl = HelmholtzKernel(dim)
        return dict(base_knl=knl, kernel_kwargs={knl.helmholtz_k_name: 1.3}, kernel_type="helmholtz-rigid", table_dtype=np.complex128,
                    complex_valued=True, ref_deriv=target_x_derivative_via_fd4, rel_tol=1e-6,
                    q_order=q_order, reg_q=reg_q, rad_q=rad_q, ref_q=ref_q, fd_h=fd_h)
    raise ValueError(f"unsupported kernel_family: {kernel_family}")


def _reference_potential_fn(table, dim, extent, cfg, base_func):
    src_vals = np.array([_exp_bump_on_box(extent, *[float(np.real(c)) for c in p]) for p in table.q_points], dtype=np.float64)
    src_interp = _make_source_interp(table, src_vals)

    def potential_at(tp):
        return tensor_box_integral(
            dim, cfg["ref_q"],
            lambda *c: src_interp(*c) * base_func(*[tp[i] - c[i] for i in range(dim)]),
            box_extent=extent, complex_valued=cfg["complex_valued"],
        )

    return src_vals, potential_at


_MATRIX = [
    pytest.param(fam, dim, lev, id=f"{fam}-{dim}d-L{lev}")
    for fam in ("laplace", "yukawa", "helmholtz")
    for dim in (2, 3)
    for lev in (0, 2)
]


@pytest.mark.full_accuracy
@pytest.mark.parametrize(("kernel_family", "dim", "source_box_level"), _MATRIX)
def test_duffy_batched_scalar_full_accuracy_matrix(fp64_queue, kernel_family, dim, source_box_level):
    cfg = _case_config(kernel_family, dim)
    extent = float(2.0 ** (-int(source_box_level)))
    base_func = npt.sumpy_kernel_to_lambda(cfg["base_knl"], parameter_values=cfg["kernel_kwargs"])
    tbl = build_duffy_table(
        fp64_queue, dim=dim, q_order=cfg["q_order"], output_kernel=cfg["base_knl"],
        kernel_func=base_func, kernel_type=cfg["kernel_type"], table_dtype=cfg["table_dtype"],
        source_box_extent=extent, source_box_level=source_box_level,
        regular_quad_order=cfg["reg_q"], radial_quad_order=cfg["rad_q"], kernel_kwargs=cfg["kernel_kwargs"],
    )
    case_id, tp_idx = pick_far_positive_case_id(tbl), tbl.n_q_points // 2
    target = np.asarray(tbl.find_target_point(tp_idx, case_id), dtype=cfg["table_dtype"])
    src_vals, potential_at = _reference_potential_fn(tbl, dim, extent, cfg, base_func)
    val = _contract_table(tbl, src_vals, tp_idx, case_id)
    ref = potential_at(target)
    assert abs(val - ref) / max(1.0, abs(ref)) < cfg["rel_tol"]


@pytest.mark.full_accuracy
@pytest.mark.parametrize(("kernel_family", "dim", "source_box_level"), _MATRIX)
def test_duffy_batched_derivative_full_accuracy_matrix(fp64_queue, kernel_family, dim, source_box_level):
    cfg = _case_config(kernel_family, dim)
    extent = float(2.0 ** (-int(source_box_level)))
    tgt_knl = AxisTargetDerivative(0, cfg["base_knl"])
    src_knl = AxisSourceDerivative(0, cfg["base_knl"])
    base_func = npt.sumpy_kernel_to_lambda(cfg["base_knl"], parameter_values=cfg["kernel_kwargs"])
    tgt_tbl = build_duffy_table(
        fp64_queue, dim=dim, q_order=cfg["q_order"], output_kernel=tgt_knl,
        kernel_func=npt.sumpy_kernel_to_lambda(tgt_knl, parameter_values=cfg["kernel_kwargs"]),
        kernel_type=cfg["kernel_type"], table_dtype=cfg["table_dtype"],
        source_box_extent=extent, source_box_level=source_box_level,
        regular_quad_order=cfg["reg_q"], radial_quad_order=cfg["rad_q"], kernel_kwargs=cfg["kernel_kwargs"],
    )
    src_tbl = build_duffy_table(
        fp64_queue, dim=dim, q_order=cfg["q_order"], output_kernel=src_knl,
        kernel_func=npt.sumpy_kernel_to_lambda(src_knl, parameter_values=cfg["kernel_kwargs"]),
        kernel_type=cfg["kernel_type"], table_dtype=cfg["table_dtype"],
        source_box_extent=extent, source_box_level=source_box_level,
        regular_quad_order=cfg["reg_q"], radial_quad_order=cfg["rad_q"], kernel_kwargs=cfg["kernel_kwargs"],
    )
    case_id, tp_idx = pick_far_positive_case_id(tgt_tbl), tgt_tbl.n_q_points // 2
    target = np.asarray(tgt_tbl.find_target_point(tp_idx, case_id), dtype=cfg["table_dtype"])
    src_vals, potential_at = _reference_potential_fn(tgt_tbl, dim, extent, cfg, base_func)
    t_val = _contract_table(tgt_tbl, src_vals, tp_idx, case_id)
    s_val = _contract_table(src_tbl, src_vals, tp_idx, case_id)
    fd_ref = cfg["ref_deriv"](potential_at, target, h=cfg["fd_h"] * extent)

    assert min(abs(t_val - fd_ref), abs(t_val + fd_ref)) / max(1.0, abs(fd_ref)) < cfg["rel_tol"]
    assert min(abs(s_val - fd_ref), abs(s_val + fd_ref)) / max(1.0, abs(fd_ref)) < cfg["rel_tol"]
    assert abs(t_val + s_val) / max(1.0, abs(t_val), abs(s_val)) < 1e-10
