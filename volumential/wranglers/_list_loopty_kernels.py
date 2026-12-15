# SPDX-License-Identifier: MIT
# ruff: noqa: F821
"""Typed Loopty kernels and checked OpenCL schedules for List 4 and List 1.

This module centralizes the typed :mod:`loopty` ``@kernel`` definitions and
their checked CPU/GPU OpenCL :class:`~loopty.Schedule` builders for:

- :mod:`volumential.wranglers.list4_geometry` (:func:`list4_geometry_apply`),
- :mod:`volumential.wranglers.list1_gemm` (:func:`make_list1_box_disp_mass_kernel`
  and :func:`make_list1_canon_csr_kernel`).

Symbolic size names inside ``Arr[Fin[n], ...]`` annotations are interpreted by
:mod:`loopty` at trace time; ``ruff: noqa: F821`` suppresses false positives
from static undefined-name lint rules.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from lanky.prelude import Fin, Nat
from loopty import Arr, Distinct, Schedule, kernel, reduce_sum


def ensure_contiguous_1d(queue: cl.CommandQueue, arr: cla.Array) -> cla.Array:
    """Return *arr* zero-copy if C-contiguous, else a contiguous 1D device copy."""
    if arr.flags.c_contiguous:
        return arr
    if arr.ndim != 1:
        raise ValueError(
            f"expected a 1D array for contiguous copy, got shape {arr.shape!r}"
        )
    n = int(arr.shape[0])
    out = cla.empty(queue, (n,), dtype=arr.dtype)
    if n == 0:
        return out
    itemsize = int(arr.dtype.itemsize)
    stride = int(arr.strides[0])
    if stride > 0:
        evt = cl.enqueue_copy(
            queue,
            out.data,
            arr.base_data,
            src_origin=(int(arr.offset), 0, 0),
            dst_origin=(0, 0, 0),
            region=(itemsize, n, 1),
            src_pitches=(stride, 0),
            dst_pitches=(itemsize, 0),
            wait_for=list(arr.events),
        )
        out.add_event(evt)
        return out
    # Rare non-positive stride (e.g. reversed or zero-stride view): materialize via host.
    base_bytes = np.empty(arr.base_data.size, dtype=np.uint8)
    cl.enqueue_copy(queue, base_bytes, arr.base_data, wait_for=list(arr.events))
    view = np.ndarray(
        shape=arr.shape,
        dtype=arr.dtype,
        buffer=base_bytes,
        offset=int(arr.offset),
        strides=arr.strides,
    )
    return cla.to_device(queue, np.ascontiguousarray(view))


_DTYPE_NAMES: dict[np.dtype, str] = {
    np.dtype(np.float32): "np.float32",
    np.dtype(np.float64): "np.float64",
    np.dtype(np.complex64): "np.complex64",
    np.dtype(np.complex128): "np.complex128",
}


def _dtype_token(dt: np.dtype) -> str:
    """Return the numpy type expression string for a supported scalar dtype."""
    key = np.dtype(dt)
    try:
        return _DTYPE_NAMES[key]
    except KeyError as exc:
        raise TypeError(
            f"unsupported Loopty kernel dtype {key!r}; "
            f"expected one of {tuple(d.name for d in _DTYPE_NAMES)}"
        ) from exc


def _bind_kernel_dtypes(fn: Any, kernel_name: str, **mapping: np.dtype) -> Any:
    """Specialize dtype placeholder tokens in *fn*'s annotations and wrap as ``@kernel``."""
    replacements = {token: _dtype_token(dt) for token, dt in mapping.items()}
    specialized: dict[str, Any] = {}
    for param, ann in fn.__annotations__.items():
        if isinstance(ann, str):
            text = ann
            for token, expr in replacements.items():
                text = text.replace(token, expr)
            specialized[param] = text
        else:
            specialized[param] = ann
    fn.__annotations__ = specialized
    fn.__name__ = kernel_name
    fn.__qualname__ = kernel_name
    return kernel(fn)


# {{{ List 4 geometry-group apply


@kernel
def list4_geometry_apply(
    out: Arr[Fin[n_out_boxes], Fin[ncoeff], np.float64],
    weights: Arr[Fin[n_weights], np.float64],
    gather: Arr[Fin[n_src_rows], Fin[ncoarse], Fin[n_weights]],
    dst_box: Arr[Fin[n_rows], Distinct[Fin[n_out_boxes]]],
    pairs: Arr[Fin[n_rows], Nat],
    matrix_ids: Arr[Fin[n_rows], Fin[pairs], Fin[n_mats]],
    source_rows: Arr[Fin[n_rows], Fin[pairs], Fin[n_src_rows]],
    matrices: Arr[Fin[n_mats], Fin[ncoeff], Fin[ncoarse], np.float64],
):
    """Accumulate List 4 P2L geometry-group contributions for one target level."""
    for row in dst_box.dom:
        for k in out.dom[0]:
            out[dst_box[row], k] = reduce_sum(
                matrices[matrix_ids[row, pair], k, c]
                * weights[gather[source_rows[row, pair], c]]
                for pair in matrix_ids.dom[row]
                for c in gather.dom[0]
            )


@lru_cache(maxsize=64)
def list4_geometry_schedule(
    transform_kind: str,
    wg_size: int = 1,
    *,
    split_k: bool = False,
) -> Schedule:
    """Build a checked OpenCL :class:`~loopty.Schedule` for :func:`list4_geometry_apply`."""
    k = list4_geometry_apply
    sched = Schedule(k, target="opencl").on_groups(k.row)
    if transform_kind == "gpu":
        if split_k:
            if wg_size < 1:
                raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
            sched = sched.split(k.k, int(wg_size)).on_items(k.k.inner)
        else:
            sched = sched.on_items(k.k)
    elif transform_kind != "cpu":
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
        )
    return sched


# }}}


# {{{ List 1 rank-1 2D Laplace displacement per-box mass


@lru_cache(maxsize=64)
def make_list1_box_disp_mass_kernel(
    coef_dtype: np.dtype,
    nmlz_dtype: np.dtype,
    work_dtype: np.dtype,
):
    """Build a typed Loopty kernel computing 2D Laplace rank-1 per-box masses."""
    c_dt = np.dtype(coef_dtype)
    n_dt = np.dtype(nmlz_dtype)
    w_dt = np.dtype(work_dtype)

    def list1_box_disp_mass(
        mode_coefs: Arr[Fin[n_pts], _COEF_DT],
        box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
        mode_nmlz0: Arr[Fin[n_q], _NMLZ_DT],
        disp_source_factor: Arr[Fin[n_active_boxes], np.float64],
        box_disp_mass: Arr[Fin[n_active_boxes], _WORK_DT],
    ):
        """Compute per-box 2D Laplace rank-1 displacement masses."""
        for b in box_disp_mass.dom:
            box_disp_mass[b] = disp_source_factor[b] * reduce_sum(
                mode_coefs[box_gather_idx[b, m]] * mode_nmlz0[m]
                for m in mode_nmlz0.dom
            )

    return _bind_kernel_dtypes(
        list1_box_disp_mass,
        f"list1_box_disp_mass_{c_dt.name}_{n_dt.name}_{w_dt.name}",
        _COEF_DT=c_dt,
        _NMLZ_DT=n_dt,
        _WORK_DT=w_dt,
    )


@lru_cache(maxsize=64)
def list1_box_disp_mass_schedule(
    coef_dtype: np.dtype,
    nmlz_dtype: np.dtype,
    work_dtype: np.dtype,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_list1_box_disp_mass_kernel`."""
    kern = make_list1_box_disp_mass_kernel(
        np.dtype(coef_dtype), np.dtype(nmlz_dtype), np.dtype(work_dtype)
    )
    return Schedule(kern, target="opencl").on_groups(kern.b)


# }}}


# {{{ List 1 canonical-orbit CSR evaluator


@lru_cache(maxsize=128)
def make_list1_canon_csr_kernel(
    coef_dtype: np.dtype,
    mat_dtype: np.dtype,
    res_dtype: np.dtype,
    *,
    has_disp: bool = False,
    has_ext: bool = False,
    accumulate: bool = False,
):
    """Build a typed Loopty canonical-orbit CSR List 1 kernel."""
    c_dt = np.dtype(coef_dtype)
    m_dt = np.dtype(mat_dtype)
    r_dt = np.dtype(res_dtype)
    w_dt = np.result_type(c_dt, m_dt)
    kname = (
        f"list1_canon_csr_{c_dt.name}_{m_dt.name}_{r_dt.name}"
        f"_d{int(has_disp)}_e{int(has_ext)}_a{int(accumulate)}"
    )

    if not has_disp and not has_ext:
        def list1_canon_csr(
            canon_mats_T: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], _MAT_DT],
            mode_coefs: Arr[Fin[n_pts], _COEF_DT],
            result: Arr[Fin[n_pts], _RES_DT],
            case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
            case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
            box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
            target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
            pairs: Arr[Fin[n_tboxes], Nat],
            pair_sbox: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_active_boxes]],
            pair_mat_id: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_mats]],
            pair_case: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_cases]],
            pair_scale: Arr[Fin[n_tboxes], Fin[pairs], np.float64],
        ):
            """Evaluate canonical-orbit List 1 CSR interactions."""
            for ti in target_gather_idx.dom:
                for t in target_gather_idx.dom[ti]:
                    if accumulate:
                        result[target_gather_idx[ti, t]] = (
                            result[target_gather_idx[ti, t]]
                            + reduce_sum(
                                pair_scale[ti, p]
                                * mode_coefs[
                                    box_gather_idx[
                                        pair_sbox[ti, p],
                                        case_inv_perm[pair_case[ti, p], s],
                                    ]
                                ]
                                * canon_mats_T[
                                    pair_mat_id[ti, p],
                                    case_fwd_perm[pair_case[ti, p], t],
                                    s,
                                ]
                                for p in pair_sbox.dom[ti]
                                for s in case_inv_perm.dom[0]
                            )
                        )
                    else:
                        result[target_gather_idx[ti, t]] = reduce_sum(
                            pair_scale[ti, p]
                            * mode_coefs[
                                box_gather_idx[
                                    pair_sbox[ti, p],
                                    case_inv_perm[pair_case[ti, p], s],
                                ]
                            ]
                            * canon_mats_T[
                                pair_mat_id[ti, p],
                                case_fwd_perm[pair_case[ti, p], t],
                                s,
                            ]
                            for p in pair_sbox.dom[ti]
                            for s in case_inv_perm.dom[0]
                        )

        return _bind_kernel_dtypes(
            list1_canon_csr, kname, _COEF_DT=c_dt, _MAT_DT=m_dt, _RES_DT=r_dt
        )

    if has_disp and not has_ext:
        def list1_canon_csr(
            canon_mats_T: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], _MAT_DT],
            mode_coefs: Arr[Fin[n_pts], _COEF_DT],
            result: Arr[Fin[n_pts], _RES_DT],
            case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
            case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
            box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
            target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
            pairs: Arr[Fin[n_tboxes], Nat],
            pair_sbox: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_active_boxes]],
            pair_mat_id: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_mats]],
            pair_case: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_cases]],
            pair_scale: Arr[Fin[n_tboxes], Fin[pairs], np.float64],
            box_disp_mass: Arr[Fin[n_active_boxes], _WORK_DT],
        ):
            """Evaluate canonical-orbit List 1 CSR interactions with rank-1 displacement."""
            for ti in target_gather_idx.dom:
                for t in target_gather_idx.dom[ti]:
                    if accumulate:
                        result[target_gather_idx[ti, t]] = (
                            result[target_gather_idx[ti, t]]
                            + reduce_sum(
                                pair_scale[ti, p]
                                * mode_coefs[
                                    box_gather_idx[
                                        pair_sbox[ti, p],
                                        case_inv_perm[pair_case[ti, p], s],
                                    ]
                                ]
                                * canon_mats_T[
                                    pair_mat_id[ti, p],
                                    case_fwd_perm[pair_case[ti, p], t],
                                    s,
                                ]
                                for p in pair_sbox.dom[ti]
                                for s in case_inv_perm.dom[0]
                            )
                            + reduce_sum(
                                box_disp_mass[pair_sbox[ti, p_d]]
                                for p_d in pair_sbox.dom[ti]
                            )
                        )
                    else:
                        result[target_gather_idx[ti, t]] = reduce_sum(
                            pair_scale[ti, p]
                            * mode_coefs[
                                box_gather_idx[
                                    pair_sbox[ti, p],
                                    case_inv_perm[pair_case[ti, p], s],
                                ]
                            ]
                            * canon_mats_T[
                                pair_mat_id[ti, p],
                                case_fwd_perm[pair_case[ti, p], t],
                                s,
                            ]
                            for p in pair_sbox.dom[ti]
                            for s in case_inv_perm.dom[0]
                        ) + reduce_sum(
                            box_disp_mass[pair_sbox[ti, p_d]]
                            for p_d in pair_sbox.dom[ti]
                        )

        return _bind_kernel_dtypes(
            list1_canon_csr,
            kname,
            _COEF_DT=c_dt,
            _MAT_DT=m_dt,
            _RES_DT=r_dt,
            _WORK_DT=w_dt,
        )

    if not has_disp and has_ext:
        def list1_canon_csr(
            canon_mats_T: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], _MAT_DT],
            mode_coefs: Arr[Fin[n_pts], _COEF_DT],
            result: Arr[Fin[n_pts], _RES_DT],
            case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
            case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
            box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
            target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
            pairs: Arr[Fin[n_tboxes], Nat],
            pair_sbox: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_active_boxes]],
            pair_mat_id: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_mats]],
            pair_case: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_cases]],
            pair_scale: Arr[Fin[n_tboxes], Fin[pairs], np.float64],
            ext_nmlz: Arr[Fin[n_tables], Fin[n_q], _MAT_DT],
            target_ext_table_lev: Arr[Fin[n_tboxes], Fin[n_tables]],
            target_ext_scale: Arr[Fin[n_tboxes], np.float64],
        ):
            """Evaluate canonical-orbit List 1 CSR interactions with exterior normalizer."""
            for ti in target_gather_idx.dom:
                for t in target_gather_idx.dom[ti]:
                    if accumulate:
                        result[target_gather_idx[ti, t]] = (
                            result[target_gather_idx[ti, t]]
                            + reduce_sum(
                                pair_scale[ti, p]
                                * mode_coefs[
                                    box_gather_idx[
                                        pair_sbox[ti, p],
                                        case_inv_perm[pair_case[ti, p], s],
                                    ]
                                ]
                                * canon_mats_T[
                                    pair_mat_id[ti, p],
                                    case_fwd_perm[pair_case[ti, p], t],
                                    s,
                                ]
                                for p in pair_sbox.dom[ti]
                                for s in case_inv_perm.dom[0]
                            )
                            + mode_coefs[target_gather_idx[ti, t]]
                            * ext_nmlz[target_ext_table_lev[ti], t]
                            * target_ext_scale[ti]
                        )
                    else:
                        result[target_gather_idx[ti, t]] = (
                            reduce_sum(
                                pair_scale[ti, p]
                                * mode_coefs[
                                    box_gather_idx[
                                        pair_sbox[ti, p],
                                        case_inv_perm[pair_case[ti, p], s],
                                    ]
                                ]
                                * canon_mats_T[
                                    pair_mat_id[ti, p],
                                    case_fwd_perm[pair_case[ti, p], t],
                                    s,
                                ]
                                for p in pair_sbox.dom[ti]
                                for s in case_inv_perm.dom[0]
                            )
                            + mode_coefs[target_gather_idx[ti, t]]
                            * ext_nmlz[target_ext_table_lev[ti], t]
                            * target_ext_scale[ti]
                        )

        return _bind_kernel_dtypes(
            list1_canon_csr, kname, _COEF_DT=c_dt, _MAT_DT=m_dt, _RES_DT=r_dt
        )

    def list1_canon_csr(
        canon_mats_T: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], _MAT_DT],
        mode_coefs: Arr[Fin[n_pts], _COEF_DT],
        result: Arr[Fin[n_pts], _RES_DT],
        case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
        case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
        box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
        target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
        pairs: Arr[Fin[n_tboxes], Nat],
        pair_sbox: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_active_boxes]],
        pair_mat_id: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_mats]],
        pair_case: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_cases]],
        pair_scale: Arr[Fin[n_tboxes], Fin[pairs], np.float64],
        box_disp_mass: Arr[Fin[n_active_boxes], _WORK_DT],
        ext_nmlz: Arr[Fin[n_tables], Fin[n_q], _MAT_DT],
        target_ext_table_lev: Arr[Fin[n_tboxes], Fin[n_tables]],
        target_ext_scale: Arr[Fin[n_tboxes], np.float64],
    ):
        """Evaluate canonical-orbit List 1 CSR interactions with displacement and exterior terms."""
        for ti in target_gather_idx.dom:
            for t in target_gather_idx.dom[ti]:
                if accumulate:
                    result[target_gather_idx[ti, t]] = (
                        result[target_gather_idx[ti, t]]
                        + reduce_sum(
                            pair_scale[ti, p]
                            * mode_coefs[
                                box_gather_idx[
                                    pair_sbox[ti, p],
                                    case_inv_perm[pair_case[ti, p], s],
                                ]
                            ]
                            * canon_mats_T[
                                pair_mat_id[ti, p],
                                case_fwd_perm[pair_case[ti, p], t],
                                s,
                            ]
                            for p in pair_sbox.dom[ti]
                            for s in case_inv_perm.dom[0]
                        )
                        + reduce_sum(
                            box_disp_mass[pair_sbox[ti, p_d]]
                            for p_d in pair_sbox.dom[ti]
                        )
                        + mode_coefs[target_gather_idx[ti, t]]
                        * ext_nmlz[target_ext_table_lev[ti], t]
                        * target_ext_scale[ti]
                    )
                else:
                    result[target_gather_idx[ti, t]] = (
                        reduce_sum(
                            pair_scale[ti, p]
                            * mode_coefs[
                                box_gather_idx[
                                    pair_sbox[ti, p],
                                    case_inv_perm[pair_case[ti, p], s],
                                ]
                            ]
                            * canon_mats_T[
                                pair_mat_id[ti, p],
                                case_fwd_perm[pair_case[ti, p], t],
                                s,
                            ]
                            for p in pair_sbox.dom[ti]
                            for s in case_inv_perm.dom[0]
                        )
                        + reduce_sum(
                            box_disp_mass[pair_sbox[ti, p_d]]
                            for p_d in pair_sbox.dom[ti]
                        )
                        + mode_coefs[target_gather_idx[ti, t]]
                        * ext_nmlz[target_ext_table_lev[ti], t]
                        * target_ext_scale[ti]
                    )

    return _bind_kernel_dtypes(
        list1_canon_csr,
        kname,
        _COEF_DT=c_dt,
        _MAT_DT=m_dt,
        _RES_DT=r_dt,
        _WORK_DT=w_dt,
    )


@lru_cache(maxsize=128)
def list1_canon_csr_schedule(
    coef_dtype: np.dtype,
    mat_dtype: np.dtype,
    res_dtype: np.dtype,
    *,
    has_disp: bool = False,
    has_ext: bool = False,
    accumulate: bool = False,
    transform_kind: str = "cpu",
) -> Schedule:
    """Build a checked CPU or GPU OpenCL schedule for :func:`make_list1_canon_csr_kernel`."""
    kern = make_list1_canon_csr_kernel(
        np.dtype(coef_dtype),
        np.dtype(mat_dtype),
        np.dtype(res_dtype),
        has_disp=has_disp,
        has_ext=has_ext,
        accumulate=accumulate,
    )
    sched = Schedule(kern, target="opencl").on_groups(kern.ti)
    if transform_kind == "gpu":
        sched = sched.on_items(kern.t)
    elif transform_kind != "cpu":
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
        )
    return sched


# }}}
