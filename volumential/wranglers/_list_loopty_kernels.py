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

from collections import OrderedDict
from functools import lru_cache
from typing import Any

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from lanky.prelude import Fin, Nat
from loopty import Arr, Distinct, Schedule, Scratch, kernel, reduce_sum


@kernel
def reverse_elements_bytes(
    src: Arr[Fin[n], Fin[itemsize], np.uint8],
    dst: Arr[Fin[n], Fin[itemsize], np.uint8],
):
    """Reverse element order of a contiguous ``(n, itemsize)`` byte buffer."""
    for i, b in dst.dom:
        dst[i, b] = src[dst.dom.size - 1 - i, b]


@lru_cache(maxsize=1)
def reverse_elements_bytes_schedule() -> Schedule:
    """Build a checked OpenCL schedule for :func:`reverse_elements_bytes`."""
    return Schedule(reverse_elements_bytes, target="opencl").on_groups(
        reverse_elements_bytes.i
    )


_REVERSE_COMPILED_CACHE: OrderedDict[cl.CommandQueue, Any] = OrderedDict()
_MAX_REVERSE_QUEUE_CACHE = 8


def _get_reverse_compiled(queue: cl.CommandQueue) -> Any:
    """Return a bounded-cache compiled :func:`reverse_elements_bytes` for *queue*."""
    compiled = _REVERSE_COMPILED_CACHE.get(queue)
    if compiled is not None:
        _REVERSE_COMPILED_CACHE.move_to_end(queue)
        return compiled
    compiled = reverse_elements_bytes_schedule().compiled(queue).checking_once()
    _REVERSE_COMPILED_CACHE[queue] = compiled
    while len(_REVERSE_COMPILED_CACHE) > _MAX_REVERSE_QUEUE_CACHE:
        _REVERSE_COMPILED_CACHE.popitem(last=False)
    return compiled


def _reverse_contiguous_1d(
    queue: cl.CommandQueue,
    src: cla.Array,
    dst: cla.Array,
    *,
    wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Reverse contiguous 1D device array *src* into *dst* on device."""
    n = int(src.shape[0])
    itemsize = int(src.dtype.itemsize)
    src_bytes = cla.Array(
        queue, (n, itemsize), np.uint8, data=src.base_data, offset=int(src.offset)
    )
    dst_bytes = cla.Array(
        queue, (n, itemsize), np.uint8, data=dst.base_data, offset=int(dst.offset)
    )
    compiled = _get_reverse_compiled(queue)
    compiled(src=src_bytes, dst=dst_bytes, wait_for=wait_for or None)
    evt = compiled.last_event
    if evt is None:
        evt = cl.enqueue_marker(queue, wait_for=wait_for or None)
    return evt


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
    if stride < 0:
        # Negative stride: gather in ascending device-address order via 2D rect copy,
        # then reverse element order on device (zero host transfers).
        abs_stride = -stride
        base_byte = int(arr.offset) + (n - 1) * stride
        if base_byte < 0:
            raise ValueError(
                f"invalid negative-stride view: start byte {base_byte} < 0"
            )
        tmp = cla.empty(queue, (n,), dtype=arr.dtype)
        evt_gather = cl.enqueue_copy(
            queue,
            tmp.data,
            arr.base_data,
            src_origin=(base_byte, 0, 0),
            dst_origin=(0, 0, 0),
            region=(itemsize, n, 1),
            src_pitches=(abs_stride, 0),
            dst_pitches=(itemsize, 0),
            wait_for=list(arr.events),
        )
        evt_rev = _reverse_contiguous_1d(queue, tmp, out, wait_for=[evt_gather])
        out.add_event(evt_rev)
        return out
    # Zero-stride (broadcast) view: read only the single element's bytes, not base_data.
    elem_bytes = np.empty(itemsize, dtype=np.uint8)
    cl.enqueue_copy(
        queue,
        elem_bytes,
        arr.base_data,
        src_offset=int(arr.offset),
        wait_for=list(arr.events),
    )
    elem = np.frombuffer(elem_bytes, dtype=arr.dtype, count=1)
    return cla.to_device(queue, np.broadcast_to(elem, (n,)).copy())


def copy_1d_to_strided(
    queue: cl.CommandQueue,
    src_contig: cla.Array,
    dst_strided: cla.Array,
    *,
    wait_for: list[cl.Event] | None = None,
) -> cl.Event:
    """Scatter contiguous 1D *src_contig* into strided 1D *dst_strided* on device."""
    if src_contig.ndim != 1 or dst_strided.ndim != 1:
        raise ValueError(
            "expected 1D arrays for strided copy-back, got "
            f"{src_contig.shape!r} -> {dst_strided.shape!r}"
        )
    if src_contig.shape != dst_strided.shape or src_contig.dtype != dst_strided.dtype:
        raise ValueError(
            "mismatched shape or dtype for strided copy-back: "
            f"({src_contig.shape}, {src_contig.dtype}) -> "
            f"({dst_strided.shape}, {dst_strided.dtype})"
        )
    n = int(dst_strided.shape[0])
    deps = list(wait_for or ())
    if n == 0:
        return cl.enqueue_marker(queue, wait_for=deps or None)
    itemsize = int(dst_strided.dtype.itemsize)
    stride = int(dst_strided.strides[0])
    if stride > 0:
        return cl.enqueue_copy(
            queue,
            dst_strided.base_data,
            src_contig.base_data,
            src_origin=(int(src_contig.offset), 0, 0),
            dst_origin=(int(dst_strided.offset), 0, 0),
            region=(itemsize, n, 1),
            src_pitches=(itemsize, 0),
            dst_pitches=(stride, 0),
            wait_for=deps or None,
        )
    if stride < 0:
        abs_stride = -stride
        base_byte = int(dst_strided.offset) + (n - 1) * stride
        if base_byte < 0:
            raise ValueError(
                f"invalid negative-stride destination view: start byte {base_byte} < 0"
            )
        tmp = cla.empty(queue, (n,), dtype=src_contig.dtype)
        evt_rev = _reverse_contiguous_1d(queue, src_contig, tmp, wait_for=deps)
        return cl.enqueue_copy(
            queue,
            dst_strided.base_data,
            tmp.data,
            src_origin=(0, 0, 0),
            dst_origin=(base_byte, 0, 0),
            region=(itemsize, n, 1),
            src_pitches=(itemsize, 0),
            dst_pitches=(abs_stride, 0),
            wait_for=[evt_rev],
        )
    raise ValueError("cannot scatter distinct results into a zero-stride output view")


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


@lru_cache(maxsize=128)
def make_list1_target_init_kernel(
    coef_dtype: np.dtype,
    mat_dtype: np.dtype,
    res_dtype: np.dtype,
    *,
    has_disp: bool = False,
    has_ext: bool = False,
    accumulate: bool = False,
) -> Any:
    """Build the typed target initialization / epilogue kernel for staged CPU List 1."""
    c_dt = np.dtype(coef_dtype)
    m_dt = np.dtype(mat_dtype)
    r_dt = np.dtype(res_dtype)
    w_dt = np.result_type(c_dt, m_dt)
    kname = (
        f"list1_target_init_{c_dt.name}_{m_dt.name}_{r_dt.name}"
        f"_d{int(has_disp)}_e{int(has_ext)}_a{int(accumulate)}"
    )

    if not has_disp and not has_ext:
        def list1_target_init(
            result: Arr[Fin[n_pts], _RES_DT],
            target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
        ):
            """Zero target slots prior to staged CPU List 1 accumulation."""
            for ti in target_gather_idx.dom:
                for t in target_gather_idx.dom[ti]:
                    if accumulate:
                        result[target_gather_idx[ti, t]] = result[
                            target_gather_idx[ti, t]
                        ]
                    else:
                        result[target_gather_idx[ti, t]] = 0.0

        return _bind_kernel_dtypes(list1_target_init, kname, _RES_DT=r_dt)

    if has_disp and not has_ext:
        def list1_target_init(
            result: Arr[Fin[n_pts], _RES_DT],
            target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
            pairs: Arr[Fin[n_tboxes], Nat],
            pair_sbox: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_active_boxes]],
            box_disp_mass: Arr[Fin[n_active_boxes], _WORK_DT],
        ):
            """Initialize target slots with rank-1 displacement sums."""
            for ti in target_gather_idx.dom:
                for t in target_gather_idx.dom[ti]:
                    if accumulate:
                        result[target_gather_idx[ti, t]] = result[
                            target_gather_idx[ti, t]
                        ] + reduce_sum(
                            box_disp_mass[pair_sbox[ti, p_d]]
                            for p_d in pair_sbox.dom[ti]
                        )
                    else:
                        result[target_gather_idx[ti, t]] = reduce_sum(
                            box_disp_mass[pair_sbox[ti, p_d]]
                            for p_d in pair_sbox.dom[ti]
                        )

        return _bind_kernel_dtypes(
            list1_target_init, kname, _RES_DT=r_dt, _WORK_DT=w_dt
        )

    if not has_disp and has_ext:
        def list1_target_init(
            mode_coefs: Arr[Fin[n_pts], _COEF_DT],
            result: Arr[Fin[n_pts], _RES_DT],
            target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
            ext_nmlz: Arr[Fin[n_tables], Fin[n_q], _MAT_DT],
            target_ext_table_lev: Arr[Fin[n_tboxes], Fin[n_tables]],
            target_ext_scale: Arr[Fin[n_tboxes], np.float64],
        ):
            """Initialize target slots with exterior normalizer contributions."""
            for ti in target_gather_idx.dom:
                for t in target_gather_idx.dom[ti]:
                    if accumulate:
                        result[target_gather_idx[ti, t]] = (
                            result[target_gather_idx[ti, t]]
                            + mode_coefs[target_gather_idx[ti, t]]
                            * ext_nmlz[target_ext_table_lev[ti], t]
                            * target_ext_scale[ti]
                        )
                    else:
                        result[target_gather_idx[ti, t]] = (
                            mode_coefs[target_gather_idx[ti, t]]
                            * ext_nmlz[target_ext_table_lev[ti], t]
                            * target_ext_scale[ti]
                        )

        return _bind_kernel_dtypes(
            list1_target_init, kname, _COEF_DT=c_dt, _MAT_DT=m_dt, _RES_DT=r_dt
        )

    def list1_target_init(
        mode_coefs: Arr[Fin[n_pts], _COEF_DT],
        result: Arr[Fin[n_pts], _RES_DT],
        target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
        pairs: Arr[Fin[n_tboxes], Nat],
        pair_sbox: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_active_boxes]],
        box_disp_mass: Arr[Fin[n_active_boxes], _WORK_DT],
        ext_nmlz: Arr[Fin[n_tables], Fin[n_q], _MAT_DT],
        target_ext_table_lev: Arr[Fin[n_tboxes], Fin[n_tables]],
        target_ext_scale: Arr[Fin[n_tboxes], np.float64],
    ):
        """Initialize target slots with both displacement and exterior terms."""
        for ti in target_gather_idx.dom:
            for t in target_gather_idx.dom[ti]:
                if accumulate:
                    result[target_gather_idx[ti, t]] = (
                        result[target_gather_idx[ti, t]]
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
                            box_disp_mass[pair_sbox[ti, p_d]]
                            for p_d in pair_sbox.dom[ti]
                        )
                        + mode_coefs[target_gather_idx[ti, t]]
                        * ext_nmlz[target_ext_table_lev[ti], t]
                        * target_ext_scale[ti]
                    )

    return _bind_kernel_dtypes(
        list1_target_init,
        kname,
        _COEF_DT=c_dt,
        _MAT_DT=m_dt,
        _RES_DT=r_dt,
        _WORK_DT=w_dt,
    )


@lru_cache(maxsize=128)
def list1_target_init_schedule(
    coef_dtype: np.dtype,
    mat_dtype: np.dtype,
    res_dtype: np.dtype,
    *,
    has_disp: bool = False,
    has_ext: bool = False,
    accumulate: bool = False,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_list1_target_init_kernel`."""
    kern = make_list1_target_init_kernel(
        np.dtype(coef_dtype),
        np.dtype(mat_dtype),
        np.dtype(res_dtype),
        has_disp=has_disp,
        has_ext=has_ext,
        accumulate=accumulate,
    )
    return Schedule(kern, target="opencl").on_groups(kern.ti)


@lru_cache(maxsize=64)
def make_list1_canon_csr_cpu_staged_kernel(
    coef_dtype: np.dtype,
    mat_dtype: np.dtype,
    res_dtype: np.dtype,
) -> Any:
    """Build the typed CPU List 1 CSR kernel with per-pair private ``x_s`` staging.

    Gathering ``x_s[ti, p, t]`` once per neighbor pair and contracting it into a
    private length-``n_q`` window eliminates ``n_q``-fold redundant indirect
    gathers of ``mode_coefs`` across target modes.
    """
    c_dt = np.dtype(coef_dtype)
    m_dt = np.dtype(mat_dtype)
    r_dt = np.dtype(res_dtype)
    w_dt = np.result_type(c_dt, m_dt)
    kname = f"list1_canon_csr_cpu_staged_{c_dt.name}_{m_dt.name}_{r_dt.name}"

    def list1_canon_csr_cpu_staged(
        max_pairs: Nat,
        canon_mats_T: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], _MAT_DT],
        mode_coefs: Arr[Fin[n_pts], _COEF_DT],
        result: Arr[Fin[n_pts], _RES_DT],
        case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
        case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
        box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
        target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
        pairs: Arr[Fin[n_tboxes], Fin[max_pairs]],
        pair_sbox: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_active_boxes]],
        pair_mat_id: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_mats]],
        pair_case: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_cases]],
        pair_scale: Arr[Fin[n_tboxes], Fin[pairs], np.float64],
        x_s: Scratch[Fin[n_tboxes], Fin[max_pairs], Fin[n_q], _WORK_DT],
    ):
        """Accumulate canonical-orbit List 1 CSR pairs reusing per-pair ``x_s``."""
        for ti in target_gather_idx.dom:
            for p in pair_sbox.dom[ti]:
                if p < max_pairs:
                    for t in case_inv_perm.dom[0]:
                        x_s[ti, p, t] = pair_scale[ti, p] * mode_coefs[
                            box_gather_idx[
                                pair_sbox[ti, p],
                                case_inv_perm[pair_case[ti, p], t],
                            ]
                        ]
                    for t1 in target_gather_idx.dom[ti]:
                        result[target_gather_idx[ti, t1]] += reduce_sum(
                            x_s[ti, p, s]
                            * canon_mats_T[
                                pair_mat_id[ti, p],
                                case_fwd_perm[pair_case[ti, p], t1],
                                s,
                            ]
                            for s in case_inv_perm.dom[0]
                        )

    return _bind_kernel_dtypes(
        list1_canon_csr_cpu_staged,
        kname,
        _COEF_DT=c_dt,
        _MAT_DT=m_dt,
        _RES_DT=r_dt,
        _WORK_DT=w_dt,
    )


@lru_cache(maxsize=128)
def list1_canon_csr_cpu_staged_schedule(
    n_q: int,
    coef_dtype: np.dtype,
    mat_dtype: np.dtype,
    res_dtype: np.dtype,
) -> Schedule:
    """Build a checked OpenCL schedule with private ``x_s`` window of size *n_q*."""
    nq = int(n_q)
    if nq < 1:
        raise ValueError(f"n_q must be >= 1, got {n_q!r}")
    kern = make_list1_canon_csr_cpu_staged_kernel(
        np.dtype(coef_dtype), np.dtype(mat_dtype), np.dtype(res_dtype)
    )
    return (
        Schedule(kern, target="opencl")
        .assume(kern.n_q == nq)
        .contract(kern.x_s, lambda ti, p, s: s, memory="private")
        .on_groups(kern.ti)
    )


# }}}
