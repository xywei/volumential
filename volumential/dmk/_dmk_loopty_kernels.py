# SPDX-License-Identifier: MIT
# ruff: noqa: F821
"""Typed Loopty kernels and checked OpenCL schedules for multilevel DMK.

This module centralizes all typed :mod:`loopty` ``@kernel`` definitions and
checked CPU/GPU OpenCL :class:`~loopty.Schedule` builders used by
:mod:`volumential.dmk.loopy_kernels`:

- 1D batched tensor contractions (:func:`make_contract_axis_kernel`),
- Diagonal CSR colleague plane-wave translation
  (:func:`make_pw_colleague_translate_kernel`),
- Tree hierarchy box and leaf-particle gather/scatter
  (:func:`make_gather_boxes_kernel`, :func:`make_scatter_boxes_kernel`,
  :func:`make_gather_leaf_particles_kernel`,
  :func:`make_scatter_leaf_particles_kernel`),
- Factored 1D directional plane-wave colleague translation
  (:func:`make_pw_axis_shift_kernel`,
  :func:`make_pw_axis_shift_symbol_kernel`),
- Uniform and adaptive CSR Box-DMK Sum-of-Gaussians sweeps and reductions
  (:func:`make_sog_axis_sweep_kernel`, :func:`make_sog_axis_reduce_kernel`,
  :func:`make_csr_sog_axis_kernel`, :func:`make_csr_sog_reduce_kernel`),
- Leaf-box Laplacian asymptotic tail steps and scaled addition
  (:func:`make_leaf_laplacian_step_kernel`, :func:`make_leaf_scaled_add_kernel`),
- Zero-host-copy device index/CSR preprocessing helpers
  (:func:`split_optional_index`, :func:`csr_counts_from_starts`,
  :func:`unpack_shift_ids_2d`, :func:`unpack_shift_ids_3d`,
  :func:`fill_iota_i32`).

Symbolic size names inside ``Arr[Fin[n], ...]`` annotations are interpreted by
:mod:`loopty` at trace time; ``ruff: noqa: F821`` suppresses false positives
from static undefined-name lint rules.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from lanky.prelude import Fin, Nat
from loopty import Arr, Distinct, Schedule, kernel, reduce_sum
from loopty.math import real, where


_DTYPE_NAMES: dict[np.dtype, str] = {
    np.dtype(np.float32): "np.float32",
    np.dtype(np.float64): "np.float64",
    np.dtype(np.complex64): "np.complex64",
    np.dtype(np.complex128): "np.complex128",
    np.dtype(np.int32): "np.int32",
    np.dtype(np.int64): "np.int64",
}


def _dtype_token(dt: np.dtype) -> str:
    """Return the numpy type expression string for a supported scalar dtype."""
    key = np.dtype(dt)
    try:
        return _DTYPE_NAMES[key]
    except KeyError as exc:
        raise TypeError(
            f"unsupported Loopty DMK kernel dtype {key!r}; "
            f"expected one of {tuple(d.name for d in _DTYPE_NAMES)}"
        ) from exc


def _is_complex_dtype(dtype: np.dtype) -> bool:
    """Return True if *dtype* is a complex floating-point dtype."""
    return bool(np.issubdtype(np.dtype(dtype), np.complexfloating))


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


def _check_transform(transform_kind: str, wg_size: int) -> int:
    """Validate *transform_kind* and *wg_size* for schedule builders."""
    if transform_kind not in ("cpu", "gpu"):
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
        )
    wg = int(wg_size)
    if wg < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    return wg


# {{{ Device index and CSR preprocessing helpers


@kernel
def split_optional_index(
    raw_idx: Arr[Fin[n_boxes], np.int32],
    safe_idx: Arr[Fin[n_boxes], np.int32],
    has_nbr: Arr[Fin[n_boxes], np.int32],
):
    """Split sentinel ``-1`` neighbor indices into clamped indices and a 0/1 mask."""
    for b in raw_idx.dom:
        safe_idx[b] = where(raw_idx[b] >= 0, raw_idx[b], np.int32(0))
        has_nbr[b] = where(raw_idx[b] >= 0, np.int32(1), np.int32(0))


@lru_cache(maxsize=64)
def split_optional_index_schedule(transform_kind: str, wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for :func:`split_optional_index`."""
    wg = _check_transform(transform_kind, wg_size)
    k = split_optional_index
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.b, wg)
            .on_groups(k.b.outer)
            .on_items(k.b.inner)
        )
    return Schedule(k, target="opencl").on_groups(k.b)


@kernel
def csr_counts_from_starts(
    starts: Arr[Fin[n_boxes + 1], np.int32],
    counts: Arr[Fin[n_boxes], np.int64],
):
    """Compute per-row CSR counts ``starts[b + 1] - starts[b]`` on device."""
    for b in counts.dom:
        counts[b] = starts[b + 1] - starts[b]


@lru_cache(maxsize=64)
def csr_counts_from_starts_schedule(transform_kind: str, wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for :func:`csr_counts_from_starts`."""
    wg = _check_transform(transform_kind, wg_size)
    k = csr_counts_from_starts
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.b, wg)
            .on_groups(k.b.outer)
            .on_items(k.b.inner)
        )
    return Schedule(k, target="opencl").on_groups(k.b)


@kernel
def unpack_shift_ids_2d(
    pair_shift_ids: Arr[Fin[n_pairs], Fin[2], np.int32],
    sid0: Arr[Fin[n_pairs], np.int32],
    sid1: Arr[Fin[n_pairs], np.int32],
):
    """Unpack 2D ``(n_pairs, 2)`` shift IDs into contiguous 1D axis arrays."""
    for p in sid0.dom:
        sid0[p] = pair_shift_ids[p, 0]
        sid1[p] = pair_shift_ids[p, 1]


@kernel
def unpack_shift_ids_3d(
    pair_shift_ids: Arr[Fin[n_pairs], Fin[3], np.int32],
    sid0: Arr[Fin[n_pairs], np.int32],
    sid1: Arr[Fin[n_pairs], np.int32],
    sid2: Arr[Fin[n_pairs], np.int32],
):
    """Unpack 3D ``(n_pairs, 3)`` shift IDs into contiguous 1D axis arrays."""
    for p in sid0.dom:
        sid0[p] = pair_shift_ids[p, 0]
        sid1[p] = pair_shift_ids[p, 1]
        sid2[p] = pair_shift_ids[p, 2]


@lru_cache(maxsize=64)
def unpack_shift_ids_schedule(
    dim: int, transform_kind: str, wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`unpack_shift_ids_2d` / ``3d``."""
    wg = _check_transform(transform_kind, wg_size)
    if dim == 2:
        k = unpack_shift_ids_2d
    elif dim == 3:
        k = unpack_shift_ids_3d
    else:
        raise ValueError(f"unpack_shift_ids supports dim=2 or 3, got {dim}")
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.p, wg)
            .on_groups(k.p.outer)
            .on_items(k.p.inner)
        )
    return Schedule(k, target="opencl").on_groups(k.p)


@kernel
def fill_iota_i32(out: Arr[Fin[n_pairs], np.int32]):
    """Fill ``out[p] = p`` on device for CSR pair index views."""
    for p in out.dom:
        out[p] = p


@lru_cache(maxsize=64)
def fill_iota_i32_schedule(transform_kind: str, wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for :func:`fill_iota_i32`."""
    wg = _check_transform(transform_kind, wg_size)
    k = fill_iota_i32
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.p, wg)
            .on_groups(k.p.outer)
            .on_items(k.p.inner)
        )
    return Schedule(k, target="opencl").on_groups(k.p)


# }}}


# {{{ 1. Shape-agnostic 1D batched tensor contraction


@lru_cache(maxsize=128)
def make_contract_axis_kernel(
    x_dtype: np.dtype,
    mat_dtype: np.dtype,
    out_dtype: np.dtype,
    *,
    accumulate: bool = False,
):
    """Build typed 1D batched contraction kernel ``out[b, o, r] (+)= sum_p mat[o, p] * x[b, p, r]``."""
    x_dt = np.dtype(x_dtype)
    m_dt = np.dtype(mat_dtype)
    o_dt = np.dtype(out_dtype)
    work_dt = np.result_type(x_dt, m_dt)
    take_real = _is_complex_dtype(work_dt) and not _is_complex_dtype(o_dt)
    kname = (
        f"dmk_contract_axis_{x_dt.name}_{m_dt.name}_{o_dt.name}"
        f"_r{int(take_real)}_a{int(accumulate)}"
    )

    def dmk_contract_axis(
        x: Arr[Fin[outer], Fin[n_in], Fin[inner], _X_DT],
        mat: Arr[Fin[n_out], Fin[n_in], _MAT_DT],
        out: Arr[Fin[outer], Fin[n_out], Fin[inner], _OUT_DT],
    ):
        """Contract axis ``n_in -> n_out`` across batch ``outer`` and trailing ``inner``."""
        for b in out.dom:
            for o in out.dom[b]:
                for r in out.dom[b, o]:
                    if take_real:
                        val = real(
                            reduce_sum(mat[o, p] * x[b, p, r] for p in mat.dom[o])
                        )
                    else:
                        val = reduce_sum(mat[o, p] * x[b, p, r] for p in mat.dom[o])
                    if accumulate:
                        out[b, o, r] = out[b, o, r] + val
                    else:
                        out[b, o, r] = val

    return _bind_kernel_dtypes(
        dmk_contract_axis, kname, _X_DT=x_dt, _MAT_DT=m_dt, _OUT_DT=o_dt
    )


@lru_cache(maxsize=128)
def contract_axis_schedule(
    x_dtype: np.dtype,
    mat_dtype: np.dtype,
    out_dtype: np.dtype,
    *,
    accumulate: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked CPU or GPU OpenCL schedule for :func:`make_contract_axis_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_contract_axis_kernel(
        np.dtype(x_dtype),
        np.dtype(mat_dtype),
        np.dtype(out_dtype),
        accumulate=bool(accumulate),
    )
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.b, axis=1)
            .on_groups(k.o, axis=0)
            .split(k.r, wg)
            .on_groups(k.r.outer, axis=2)
            .on_items(k.r.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.b)


# }}}


# {{{ 2. Diagonal CSR colleague plane-wave translation (2D & 3D, scalar & dyadic)


@lru_cache(maxsize=128)
def make_pw_colleague_translate_kernel(
    dim: int,
    src_dtype: np.dtype,
    sym_dtype: np.dtype,
    shift_dtype: np.dtype,
    out_dtype: np.dtype,
    *,
    accumulate: bool = False,
):
    """Build typed 2D or 3D CSR colleague plane-wave translation kernel."""
    if dim not in (2, 3):
        raise ValueError(f"pw_colleague_translate supports dim=2 or 3, got {dim}")
    s_dt = np.dtype(src_dtype)
    sym_dt = np.dtype(sym_dtype)
    sh_dt = np.dtype(shift_dtype)
    o_dt = np.dtype(out_dtype)
    kname = (
        f"dmk_pw_translate_{dim}d_{s_dt.name}_{sym_dt.name}_{sh_dt.name}_{o_dt.name}"
        f"_a{int(accumulate)}"
    )

    if dim == 2:
        def dmk_pw_translate_2d(
            src_pw: Arr[Fin[n_src], Fin[n_in], Fin[nk0], Fin[nk1], _SRC_DT],
            symbol: Arr[Fin[n_out], Fin[n_in], Fin[nk0], Fin[nk1], _SYM_DT],
            shift0: Arr[Fin[n_sc0], Fin[nk0], _SHIFT_DT],
            shift1: Arr[Fin[n_sc1], Fin[nk1], _SHIFT_DT],
            pairs: Arr[Fin[n_tgt], Nat],
            pair_sbox: Arr[Fin[n_tgt], Fin[pairs], Fin[n_src]],
            pair_sid0: Arr[Fin[n_tgt], Fin[pairs], Fin[n_sc0]],
            pair_sid1: Arr[Fin[n_tgt], Fin[pairs], Fin[n_sc1]],
            out_pw: Arr[Fin[n_tgt], Fin[n_out], Fin[nk0], Fin[nk1], _OUT_DT],
        ):
            """2D diagonal CSR colleague plane-wave translation."""
            for bt in out_pw.dom:
                for co in out_pw.dom[bt]:
                    for k0 in out_pw.dom[bt, co]:
                        for k1 in out_pw.dom[bt, co, k0]:
                            val = reduce_sum(
                                symbol[co, ci, k0, k1]
                                * shift0[pair_sid0[bt, p], k0]
                                * shift1[pair_sid1[bt, p], k1]
                                * src_pw[pair_sbox[bt, p], ci, k0, k1]
                                for ci in symbol.dom[co]
                                for p in pair_sbox.dom[bt]
                            )
                            if accumulate:
                                out_pw[bt, co, k0, k1] = out_pw[bt, co, k0, k1] + val
                            else:
                                out_pw[bt, co, k0, k1] = val

        return _bind_kernel_dtypes(
            dmk_pw_translate_2d,
            kname,
            _SRC_DT=s_dt,
            _SYM_DT=sym_dt,
            _SHIFT_DT=sh_dt,
            _OUT_DT=o_dt,
        )

    def dmk_pw_translate_3d(
        src_pw: Arr[Fin[n_src], Fin[n_in], Fin[nk0], Fin[nk1], Fin[nk2], _SRC_DT],
        symbol: Arr[Fin[n_out], Fin[n_in], Fin[nk0], Fin[nk1], Fin[nk2], _SYM_DT],
        shift0: Arr[Fin[n_sc0], Fin[nk0], _SHIFT_DT],
        shift1: Arr[Fin[n_sc1], Fin[nk1], _SHIFT_DT],
        shift2: Arr[Fin[n_sc2], Fin[nk2], _SHIFT_DT],
        pairs: Arr[Fin[n_tgt], Nat],
        pair_sbox: Arr[Fin[n_tgt], Fin[pairs], Fin[n_src]],
        pair_sid0: Arr[Fin[n_tgt], Fin[pairs], Fin[n_sc0]],
        pair_sid1: Arr[Fin[n_tgt], Fin[pairs], Fin[n_sc1]],
        pair_sid2: Arr[Fin[n_tgt], Fin[pairs], Fin[n_sc2]],
        out_pw: Arr[Fin[n_tgt], Fin[n_out], Fin[nk0], Fin[nk1], Fin[nk2], _OUT_DT],
    ):
        """3D diagonal CSR colleague plane-wave translation."""
        for bt in out_pw.dom:
            for co in out_pw.dom[bt]:
                for k0 in out_pw.dom[bt, co]:
                    for k1 in out_pw.dom[bt, co, k0]:
                        for k2 in out_pw.dom[bt, co, k0, k1]:
                            val = reduce_sum(
                                symbol[co, ci, k0, k1, k2]
                                * shift0[pair_sid0[bt, p], k0]
                                * shift1[pair_sid1[bt, p], k1]
                                * shift2[pair_sid2[bt, p], k2]
                                * src_pw[pair_sbox[bt, p], ci, k0, k1, k2]
                                for ci in symbol.dom[co]
                                for p in pair_sbox.dom[bt]
                            )
                            if accumulate:
                                out_pw[bt, co, k0, k1, k2] = (
                                    out_pw[bt, co, k0, k1, k2] + val
                                )
                            else:
                                out_pw[bt, co, k0, k1, k2] = val

    return _bind_kernel_dtypes(
        dmk_pw_translate_3d,
        kname,
        _SRC_DT=s_dt,
        _SYM_DT=sym_dt,
        _SHIFT_DT=sh_dt,
        _OUT_DT=o_dt,
    )


@lru_cache(maxsize=128)
def pw_colleague_translate_schedule(
    dim: int,
    src_dtype: np.dtype,
    sym_dtype: np.dtype,
    shift_dtype: np.dtype,
    out_dtype: np.dtype,
    *,
    accumulate: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked CPU or GPU OpenCL schedule for :func:`make_pw_colleague_translate_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_pw_colleague_translate_kernel(
        dim,
        np.dtype(src_dtype),
        np.dtype(sym_dtype),
        np.dtype(shift_dtype),
        np.dtype(out_dtype),
        accumulate=bool(accumulate),
    )
    if dim == 2:
        if transform_kind == "gpu":
            return (
                Schedule(k, target="opencl")
                .on_groups(k.bt, axis=1)
                .on_groups(k.k0, axis=0)
                .split(k.k1, wg)
                .on_groups(k.k1.outer, axis=2)
                .on_items(k.k1.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .on_groups(k.k0, axis=0)
        )
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=2)
            .on_groups(k.k0, axis=1)
            .on_groups(k.k1, axis=0)
            .split(k.k2, wg)
            .on_items(k.k2.inner, axis=0)
        )
    return (
        Schedule(k, target="opencl")
        .on_groups(k.bt, axis=2)
        .on_groups(k.k0, axis=1)
        .on_groups(k.k1, axis=0)
    )


# }}}


# {{{ 3. Tree hierarchy box & leaf-particle gather/scatter


@lru_cache(maxsize=64)
def make_gather_boxes_kernel(dtype: np.dtype):
    """Build typed box gather kernel ``out[i, s] = src[indices[i], s]``."""
    dt = np.dtype(dtype)

    def dmk_gather_boxes(
        src: Arr[Fin[n_src], Fin[stride], _DT],
        indices: Arr[Fin[n_sel], Fin[n_src]],
        out: Arr[Fin[n_sel], Fin[stride], _DT],
    ):
        """Gather selected box slices."""
        for i in out.dom:
            for s in out.dom[i]:
                out[i, s] = src[indices[i], s]

    return _bind_kernel_dtypes(dmk_gather_boxes, f"dmk_gather_boxes_{dt.name}", _DT=dt)


@lru_cache(maxsize=64)
def gather_boxes_schedule(
    dtype: np.dtype, transform_kind: str = "cpu", wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_gather_boxes_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_gather_boxes_kernel(np.dtype(dtype))
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.i, axis=1)
            .split(k.s, wg)
            .on_groups(k.s.outer, axis=0)
            .on_items(k.s.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.i)


@lru_cache(maxsize=64)
def make_scatter_boxes_kernel(dtype: np.dtype, *, accumulate: bool = True):
    """Build typed box scatter/accumulate kernel with ``Distinct`` target indices."""
    dt = np.dtype(dtype)

    def dmk_scatter_boxes(
        src: Arr[Fin[n_sel], Fin[stride], _DT],
        indices: Arr[Fin[n_sel], Distinct[Fin[n_dst]]],
        out: Arr[Fin[n_dst], Fin[stride], _DT],
    ):
        """Scatter or add selected box slices into pairwise-distinct destinations."""
        for i in src.dom:
            for s in src.dom[i]:
                if accumulate:
                    out[indices[i], s] = out[indices[i], s] + src[i, s]
                else:
                    out[indices[i], s] = src[i, s]

    return _bind_kernel_dtypes(
        dmk_scatter_boxes,
        f"dmk_scatter_boxes_{dt.name}_a{int(accumulate)}",
        _DT=dt,
    )


@lru_cache(maxsize=64)
def scatter_boxes_schedule(
    dtype: np.dtype,
    *,
    accumulate: bool = True,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_scatter_boxes_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_scatter_boxes_kernel(np.dtype(dtype), accumulate=bool(accumulate))
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.i, axis=1)
            .split(k.s, wg)
            .on_groups(k.s.outer, axis=0)
            .on_items(k.s.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.i)


@lru_cache(maxsize=128)
def make_gather_leaf_particles_kernel(
    val_dtype: np.dtype,
    w_dtype: np.dtype | None,
    out_dtype: np.dtype,
):
    """Build typed leaf particle gather kernel (with optional quadrature weights)."""
    v_dt = np.dtype(val_dtype)
    o_dt = np.dtype(out_dtype)

    if w_dtype is None:
        def dmk_gather_leaf_particles(
            values: Arr[Fin[n_ch], Fin[n_pts], _VAL_DT],
            gather_idx: Arr[Fin[n_leaves], Fin[n_q], Fin[n_pts]],
            out: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], _OUT_DT],
        ):
            """Gather unweighted leaf particle values."""
            for leaf in out.dom:
                for c in out.dom[leaf]:
                    for m in out.dom[leaf, c]:
                        out[leaf, c, m] = values[c, gather_idx[leaf, m]]

        return _bind_kernel_dtypes(
            dmk_gather_leaf_particles,
            f"dmk_gather_leaf_particles_{v_dt.name}_{o_dt.name}",
            _VAL_DT=v_dt,
            _OUT_DT=o_dt,
        )

    w_dt = np.dtype(w_dtype)

    def dmk_gather_leaf_particles_w(
        values: Arr[Fin[n_ch], Fin[n_pts], _VAL_DT],
        gather_idx: Arr[Fin[n_leaves], Fin[n_q], Fin[n_pts]],
        weights: Arr[Fin[n_pts], _W_DT],
        out: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], _OUT_DT],
    ):
        """Gather quadrature-weighted leaf particle values."""
        for leaf in out.dom:
            for c in out.dom[leaf]:
                for m in out.dom[leaf, c]:
                    out[leaf, c, m] = (
                        values[c, gather_idx[leaf, m]] * weights[gather_idx[leaf, m]]
                    )

    return _bind_kernel_dtypes(
        dmk_gather_leaf_particles_w,
        f"dmk_gather_leaf_particles_{v_dt.name}_{w_dt.name}_{o_dt.name}",
        _VAL_DT=v_dt,
        _W_DT=w_dt,
        _OUT_DT=o_dt,
    )


@lru_cache(maxsize=128)
def gather_leaf_particles_schedule(
    val_dtype: np.dtype,
    w_dtype: np.dtype | None,
    out_dtype: np.dtype,
    *,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_gather_leaf_particles_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_gather_leaf_particles_kernel(
        np.dtype(val_dtype),
        np.dtype(w_dtype) if w_dtype is not None else None,
        np.dtype(out_dtype),
    )
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.leaf, axis=1)
            .split(k.m, wg)
            .on_groups(k.m.outer, axis=0)
            .on_items(k.m.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.leaf)


@lru_cache(maxsize=128)
def make_scatter_leaf_particles_kernel(
    val_dtype: np.dtype,
    out_dtype: np.dtype,
    *,
    accumulate: bool = True,
):
    """Build typed leaf particle scatter/accumulate kernel with ``Distinct`` indices."""
    v_dt = np.dtype(val_dtype)
    o_dt = np.dtype(out_dtype)

    def dmk_scatter_leaf_particles(
        box_values: Arr[Fin[n_leaves], Fin[n_ch], Fin[n_q], _VAL_DT],
        gather_idx: Arr[Fin[n_leaves], Fin[n_q], Distinct[Fin[n_pts]]],
        out: Arr[Fin[n_ch], Fin[n_pts], _OUT_DT],
    ):
        """Scatter or add leaf tensor values into pairwise-distinct global particles."""
        for leaf in box_values.dom:
            for c in box_values.dom[leaf]:
                for m in box_values.dom[leaf, c]:
                    if accumulate:
                        out[c, gather_idx[leaf, m]] = (
                            out[c, gather_idx[leaf, m]] + box_values[leaf, c, m]
                        )
                    else:
                        out[c, gather_idx[leaf, m]] = box_values[leaf, c, m]

    return _bind_kernel_dtypes(
        dmk_scatter_leaf_particles,
        f"dmk_scatter_leaf_particles_{v_dt.name}_{o_dt.name}_a{int(accumulate)}",
        _VAL_DT=v_dt,
        _OUT_DT=o_dt,
    )


@lru_cache(maxsize=128)
def scatter_leaf_particles_schedule(
    val_dtype: np.dtype,
    out_dtype: np.dtype,
    *,
    accumulate: bool = True,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_scatter_leaf_particles_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_scatter_leaf_particles_kernel(
        np.dtype(val_dtype), np.dtype(out_dtype), accumulate=bool(accumulate)
    )
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.leaf, axis=1)
            .split(k.m, wg)
            .on_groups(k.m.outer, axis=0)
            .on_items(k.m.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.leaf)


# }}}


# {{{ 4. Factored 1D directional plane-wave colleague translation


@lru_cache(maxsize=128)
def make_pw_axis_shift_kernel(
    val_dtype: np.dtype,
    shift_dtype: np.dtype,
    out_dtype: np.dtype,
):
    """Build typed 1D 3-point directional plane-wave shift kernel along one axis."""
    v_dt = np.dtype(val_dtype)
    sh_dt = np.dtype(shift_dtype)
    o_dt = np.dtype(out_dtype)

    def dmk_pw_axis_shift(
        pw_in: Arr[Fin[n_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], _VAL_DT],
        pw_out: Arr[Fin[n_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], _OUT_DT],
        shift_minus: Arr[Fin[n_ax], _SHIFT_DT],
        shift_plus: Arr[Fin[n_ax], _SHIFT_DT],
        nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
        has_minus: Arr[Fin[n_boxes], np.int32],
        nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
        has_plus: Arr[Fin[n_boxes], np.int32],
    ):
        """Apply 3-point directional phase shift along axis ``n_ax``."""
        for b in pw_out.dom:
            for bo in pw_out.dom[b]:
                for k_ax in pw_out.dom[b, bo]:
                    for r in pw_out.dom[b, bo, k_ax]:
                        acc = pw_in[b, bo, k_ax, r]
                        if has_minus[b] != 0:
                            acc = acc + (
                                shift_minus[k_ax]
                                * pw_in[nbr_minus[b], bo, k_ax, r]
                            )
                        if has_plus[b] != 0:
                            acc = acc + (
                                shift_plus[k_ax] * pw_in[nbr_plus[b], bo, k_ax, r]
                            )
                        pw_out[b, bo, k_ax, r] = acc

    return _bind_kernel_dtypes(
        dmk_pw_axis_shift,
        f"dmk_pw_axis_shift_{v_dt.name}_{sh_dt.name}_{o_dt.name}",
        _VAL_DT=v_dt,
        _SHIFT_DT=sh_dt,
        _OUT_DT=o_dt,
    )


@lru_cache(maxsize=128)
def pw_axis_shift_schedule(
    val_dtype: np.dtype,
    shift_dtype: np.dtype,
    out_dtype: np.dtype,
    *,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_pw_axis_shift_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_pw_axis_shift_kernel(
        np.dtype(val_dtype), np.dtype(shift_dtype), np.dtype(out_dtype)
    )
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.b, axis=2)
            .on_groups(k.bo, axis=1)
            .on_groups(k.k_ax, axis=0)
            .split(k.r, wg)
            .on_items(k.r.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=128)
def make_pw_axis_shift_symbol_kernel(
    val_dtype: np.dtype,
    sym_dtype: np.dtype,
    shift_dtype: np.dtype,
    out_dtype: np.dtype,
    *,
    accumulate: bool = False,
):
    """Build fused final-axis 3-point shift + Fourier symbol multiply kernel."""
    v_dt = np.dtype(val_dtype)
    sym_dt = np.dtype(sym_dtype)
    sh_dt = np.dtype(shift_dtype)
    o_dt = np.dtype(out_dtype)

    def dmk_pw_axis_shift_sym(
        pw_in: Arr[Fin[n_boxes], Fin[n_in], Fin[n_outer], Fin[n_ax], _VAL_DT],
        symbol: Arr[Fin[n_out], Fin[n_in], Fin[n_outer], Fin[n_ax], _SYM_DT],
        pw_out: Arr[Fin[n_boxes], Fin[n_out], Fin[n_outer], Fin[n_ax], _OUT_DT],
        shift_minus: Arr[Fin[n_ax], _SHIFT_DT],
        shift_plus: Arr[Fin[n_ax], _SHIFT_DT],
        nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
        has_minus: Arr[Fin[n_boxes], np.int32],
        nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
        has_plus: Arr[Fin[n_boxes], np.int32],
    ):
        """Fuse final-axis 3-point shift with scalar or matrix Fourier symbol."""
        for b in pw_out.dom:
            for co in pw_out.dom[b]:
                for o in pw_out.dom[b, co]:
                    for k_ax in pw_out.dom[b, co, o]:
                        acc = reduce_sum(
                            symbol[co, ci, o, k_ax] * pw_in[b, ci, o, k_ax]
                            for ci in symbol.dom[co]
                        )
                        if has_minus[b] != 0:
                            acc = acc + shift_minus[k_ax] * reduce_sum(
                                symbol[co, ci, o, k_ax]
                                * pw_in[nbr_minus[b], ci, o, k_ax]
                                for ci in symbol.dom[co]
                            )
                        if has_plus[b] != 0:
                            acc = acc + shift_plus[k_ax] * reduce_sum(
                                symbol[co, ci, o, k_ax]
                                * pw_in[nbr_plus[b], ci, o, k_ax]
                                for ci in symbol.dom[co]
                            )
                        if accumulate:
                            pw_out[b, co, o, k_ax] = pw_out[b, co, o, k_ax] + acc
                        else:
                            pw_out[b, co, o, k_ax] = acc

    return _bind_kernel_dtypes(
        dmk_pw_axis_shift_sym,
        f"dmk_pw_axis_shift_sym_{v_dt.name}_{sym_dt.name}_{sh_dt.name}_{o_dt.name}"
        f"_a{int(accumulate)}",
        _VAL_DT=v_dt,
        _SYM_DT=sym_dt,
        _SHIFT_DT=sh_dt,
        _OUT_DT=o_dt,
    )


@lru_cache(maxsize=128)
def pw_axis_shift_symbol_schedule(
    val_dtype: np.dtype,
    sym_dtype: np.dtype,
    shift_dtype: np.dtype,
    out_dtype: np.dtype,
    *,
    accumulate: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_pw_axis_shift_symbol_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_pw_axis_shift_symbol_kernel(
        np.dtype(val_dtype),
        np.dtype(sym_dtype),
        np.dtype(shift_dtype),
        np.dtype(out_dtype),
        accumulate=bool(accumulate),
    )
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.b, axis=1)
            .on_groups(k.o, axis=0)
            .split(k.k_ax, wg)
            .on_groups(k.k_ax.outer, axis=2)
            .on_items(k.k_ax.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.b)


# }}}


# {{{ 5. Box-DMK directional & adaptive CSR Sum-of-Gaussians (SOG)


@lru_cache(maxsize=64)
def make_sog_axis_sweep_kernel(val_dtype: np.dtype, *, is_first: bool = False):
    """Build typed 1D 3-neighbor batched SOG sweep kernel along one spatial axis."""
    v_dt = np.dtype(val_dtype)
    tag = "first" if is_first else "mid"

    if is_first:
        def box_dmk_sog_sweep_first(
            x_in: Arr[Fin[n_boxes], Fin[n_outer], Fin[q], Fin[n_inner], _VAL_DT],
            a0: Arr[Fin[n_m], Fin[q], Fin[q], _VAL_DT],
            am: Arr[Fin[n_m], Fin[q], Fin[q], _VAL_DT],
            ap: Arr[Fin[n_m], Fin[q], Fin[q], _VAL_DT],
            nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
            has_minus: Arr[Fin[n_boxes], np.int32],
            nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
            has_plus: Arr[Fin[n_boxes], np.int32],
            x_out: Arr[
                Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q], Fin[n_inner], _VAL_DT
            ],
        ):
            """First-axis batched 3-neighbor SOG sweep broadcasting over ``m``."""
            for m in x_out.dom:
                for bt in x_out.dom[m]:
                    for o in x_out.dom[m, bt]:
                        for i in x_out.dom[m, bt, o]:
                            for r in x_out.dom[m, bt, o, i]:
                                acc = reduce_sum(
                                    a0[m, i, p] * x_in[bt, o, p, r]
                                    for p in a0.dom[m, i]
                                )
                                if has_minus[bt] != 0:
                                    acc = acc + reduce_sum(
                                        am[m, i, p] * x_in[nbr_minus[bt], o, p, r]
                                        for p in am.dom[m, i]
                                    )
                                if has_plus[bt] != 0:
                                    acc = acc + reduce_sum(
                                        ap[m, i, p] * x_in[nbr_plus[bt], o, p, r]
                                        for p in ap.dom[m, i]
                                    )
                                x_out[m, bt, o, i, r] = acc

        return _bind_kernel_dtypes(
            box_dmk_sog_sweep_first,
            f"box_dmk_sog_sweep_{tag}_{v_dt.name}",
            _VAL_DT=v_dt,
        )

    def box_dmk_sog_sweep_mid(
        x_in: Arr[
            Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q], Fin[n_inner], _VAL_DT
        ],
        a0: Arr[Fin[n_m], Fin[q], Fin[q], _VAL_DT],
        am: Arr[Fin[n_m], Fin[q], Fin[q], _VAL_DT],
        ap: Arr[Fin[n_m], Fin[q], Fin[q], _VAL_DT],
        nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
        has_minus: Arr[Fin[n_boxes], np.int32],
        nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
        has_plus: Arr[Fin[n_boxes], np.int32],
        x_out: Arr[
            Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q], Fin[n_inner], _VAL_DT
        ],
    ):
        """Intermediate-axis batched 3-neighbor SOG sweep."""
        for m in x_out.dom:
            for bt in x_out.dom[m]:
                for o in x_out.dom[m, bt]:
                    for i in x_out.dom[m, bt, o]:
                        for r in x_out.dom[m, bt, o, i]:
                            acc = reduce_sum(
                                a0[m, i, p] * x_in[m, bt, o, p, r]
                                for p in a0.dom[m, i]
                            )
                            if has_minus[bt] != 0:
                                acc = acc + reduce_sum(
                                    am[m, i, p] * x_in[m, nbr_minus[bt], o, p, r]
                                    for p in am.dom[m, i]
                                )
                            if has_plus[bt] != 0:
                                acc = acc + reduce_sum(
                                    ap[m, i, p] * x_in[m, nbr_plus[bt], o, p, r]
                                    for p in ap.dom[m, i]
                                )
                            x_out[m, bt, o, i, r] = acc

    return _bind_kernel_dtypes(
        box_dmk_sog_sweep_mid,
        f"box_dmk_sog_sweep_{tag}_{v_dt.name}",
        _VAL_DT=v_dt,
    )


@lru_cache(maxsize=64)
def sog_axis_sweep_schedule(
    val_dtype: np.dtype,
    *,
    is_first: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_sog_axis_sweep_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_sog_axis_sweep_kernel(np.dtype(val_dtype), is_first=bool(is_first))
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.m, axis=2)
            .on_groups(k.bt, axis=1)
            .on_groups(k.o, axis=0)
            .split(k.r, wg)
            .on_items(k.r.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.m, axis=1).on_groups(k.bt, axis=0)


@lru_cache(maxsize=64)
def make_sog_axis_reduce_kernel(val_dtype: np.dtype, *, accumulate: bool = False):
    """Build final-axis 3-neighbor SOG sweep fused with weighted reduction over ``m``."""
    v_dt = np.dtype(val_dtype)

    def box_dmk_sog_reduce(
        x_in: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q], _VAL_DT],
        a0: Arr[Fin[n_m], Fin[q], Fin[q], _VAL_DT],
        am: Arr[Fin[n_m], Fin[q], Fin[q], _VAL_DT],
        ap: Arr[Fin[n_m], Fin[q], Fin[q], _VAL_DT],
        c_weights: Arr[Fin[n_m], _VAL_DT],
        nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
        has_minus: Arr[Fin[n_boxes], np.int32],
        nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
        has_plus: Arr[Fin[n_boxes], np.int32],
        x_out: Arr[Fin[n_boxes], Fin[n_outer], Fin[q], _VAL_DT],
    ):
        """Apply final-axis SOG contraction and reduce over Gaussian modes."""
        for bt in x_out.dom:
            for o in x_out.dom[bt]:
                for i in x_out.dom[bt, o]:
                    total = reduce_sum(
                        c_weights[m] * a0[m, i, p] * x_in[m, bt, o, p]
                        for m in c_weights.dom
                        for p in a0.dom[m, i]
                    )
                    if has_minus[bt] != 0:
                        total = total + reduce_sum(
                            c_weights[m]
                            * am[m, i, p]
                            * x_in[m, nbr_minus[bt], o, p]
                            for m in c_weights.dom
                            for p in am.dom[m, i]
                        )
                    if has_plus[bt] != 0:
                        total = total + reduce_sum(
                            c_weights[m]
                            * ap[m, i, p]
                            * x_in[m, nbr_plus[bt], o, p]
                            for m in c_weights.dom
                            for p in ap.dom[m, i]
                        )
                    if accumulate:
                        x_out[bt, o, i] = x_out[bt, o, i] + total
                    else:
                        x_out[bt, o, i] = total

    return _bind_kernel_dtypes(
        box_dmk_sog_reduce,
        f"box_dmk_sog_reduce_{v_dt.name}_a{int(accumulate)}",
        _VAL_DT=v_dt,
    )


@lru_cache(maxsize=64)
def sog_axis_reduce_schedule(
    val_dtype: np.dtype,
    *,
    accumulate: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_sog_axis_reduce_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_sog_axis_reduce_kernel(np.dtype(val_dtype), accumulate=bool(accumulate))
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .on_groups(k.o, axis=0)
            .split(k.i, wg)
            .on_groups(k.i.outer, axis=2)
            .on_items(k.i.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.bt)


@lru_cache(maxsize=64)
def make_csr_sog_axis_kernel(val_dtype: np.dtype, *, is_first: bool = False):
    """Build 1D separable pair contraction kernel for adaptive CSR Box-DMK SOG."""
    v_dt = np.dtype(val_dtype)
    tag = "first" if is_first else "mid"

    if is_first:
        def box_dmk_csr_sog_axis_first(
            x_in: Arr[Fin[n_boxes], Fin[n_outer], Fin[q], Fin[n_inner], _VAL_DT],
            mats_1d: Arr[Fin[n_m], Fin[n_cases], Fin[q], Fin[q], _VAL_DT],
            pair_mat_id: Arr[Fin[n_pairs], Fin[n_cases]],
            pair_sbox: Arr[Fin[n_pairs], Fin[n_boxes]],
            x_out: Arr[
                Fin[n_m], Fin[n_pairs], Fin[n_outer], Fin[q], Fin[n_inner], _VAL_DT
            ],
        ):
            """First-axis adaptive CSR pair contraction gathering source boxes."""
            for m in x_out.dom:
                for p_idx in x_out.dom[m]:
                    for o in x_out.dom[m, p_idx]:
                        for i in x_out.dom[m, p_idx, o]:
                            for r in x_out.dom[m, p_idx, o, i]:
                                x_out[m, p_idx, o, i, r] = reduce_sum(
                                    mats_1d[m, pair_mat_id[p_idx], i, p]
                                    * x_in[pair_sbox[p_idx], o, p, r]
                                    for p in x_out.dom[m, p_idx, o]
                                )

        return _bind_kernel_dtypes(
            box_dmk_csr_sog_axis_first,
            f"box_dmk_csr_sog_axis_{tag}_{v_dt.name}",
            _VAL_DT=v_dt,
        )

    def box_dmk_csr_sog_axis_mid(
        x_in: Arr[
            Fin[n_m], Fin[n_pairs], Fin[n_outer], Fin[q], Fin[n_inner], _VAL_DT
        ],
        mats_1d: Arr[Fin[n_m], Fin[n_cases], Fin[q], Fin[q], _VAL_DT],
        pair_mat_id: Arr[Fin[n_pairs], Fin[n_cases]],
        x_out: Arr[
            Fin[n_m], Fin[n_pairs], Fin[n_outer], Fin[q], Fin[n_inner], _VAL_DT
        ],
    ):
        """Subsequent-axis adaptive CSR pair contraction."""
        for m in x_out.dom:
            for p_idx in x_out.dom[m]:
                for o in x_out.dom[m, p_idx]:
                    for i in x_out.dom[m, p_idx, o]:
                        for r in x_out.dom[m, p_idx, o, i]:
                            x_out[m, p_idx, o, i, r] = reduce_sum(
                                mats_1d[m, pair_mat_id[p_idx], i, p]
                                * x_in[m, p_idx, o, p, r]
                                for p in x_out.dom[m, p_idx, o]
                            )

    return _bind_kernel_dtypes(
        box_dmk_csr_sog_axis_mid,
        f"box_dmk_csr_sog_axis_{tag}_{v_dt.name}",
        _VAL_DT=v_dt,
    )


@lru_cache(maxsize=64)
def csr_sog_axis_schedule(
    val_dtype: np.dtype,
    *,
    is_first: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_csr_sog_axis_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_csr_sog_axis_kernel(np.dtype(val_dtype), is_first=bool(is_first))
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.m, axis=2)
            .on_groups(k.p_idx, axis=1)
            .on_groups(k.o, axis=0)
            .split(k.r, wg)
            .on_items(k.r.inner, axis=0)
        )
    return (
        Schedule(k, target="opencl")
        .on_groups(k.m, axis=1)
        .on_groups(k.p_idx, axis=0)
    )


@lru_cache(maxsize=64)
def make_csr_sog_reduce_kernel(val_dtype: np.dtype, *, accumulate: bool = False):
    """Build typed CSR reduction over List 1 pairs and SOG terms into target leaves."""
    v_dt = np.dtype(val_dtype)

    def box_dmk_csr_sog_reduce(
        n_m: Nat,
        pair_vals: Arr[Fin[n_m], Fin[n_pairs], Fin[n_q], _VAL_DT],
        lev_weights: Arr[Fin[n_m], Fin[n_levs], _VAL_DT],
        pairs: Arr[Fin[n_boxes], Nat],
        pair_ids: Arr[Fin[n_boxes], Fin[pairs], Fin[n_pairs]],
        pair_lev: Arr[Fin[n_boxes], Fin[pairs], Fin[n_levs]],
        x_out: Arr[Fin[n_boxes], Fin[n_q], _VAL_DT],
    ):
        """Reduce pair-wise SOG evaluations across CSR rows and Gaussian modes."""
        for bt in x_out.dom:
            for ni in x_out.dom[bt]:
                acc = reduce_sum(
                    lev_weights[m, pair_lev[bt, p]]
                    * pair_vals[m, pair_ids[bt, p], ni]
                    for p in pair_ids.dom[bt]
                    for m in lev_weights.dom
                )
                if accumulate:
                    x_out[bt, ni] = x_out[bt, ni] + acc
                else:
                    x_out[bt, ni] = acc

    return _bind_kernel_dtypes(
        box_dmk_csr_sog_reduce,
        f"box_dmk_csr_sog_reduce_{v_dt.name}_a{int(accumulate)}",
        _VAL_DT=v_dt,
    )


@lru_cache(maxsize=64)
def csr_sog_reduce_schedule(
    val_dtype: np.dtype,
    *,
    accumulate: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_csr_sog_reduce_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_csr_sog_reduce_kernel(np.dtype(val_dtype), accumulate=bool(accumulate))
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .split(k.ni, wg)
            .on_groups(k.ni.outer, axis=0)
            .on_items(k.ni.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.bt)


# }}}


# {{{ 6. Box-DMK leaf Laplacian tail steps and scaled addition


@lru_cache(maxsize=64)
def make_leaf_laplacian_step_kernel(
    dim: int, val_dtype: np.dtype, *, add_self: bool = False
):
    """Build fused leaf-box Laplacian + asymptotic tail accumulation kernel."""
    if dim not in (2, 3):
        raise ValueError(
            f"box_dmk_apply_laplacian_tail supports dim=2 or 3, got {dim}"
        )
    v_dt = np.dtype(val_dtype)
    tag = "self" if add_self else "step"

    if dim == 2:
        if add_self:
            def box_dmk_lap_2d_self(
                x_in: Arr[Fin[n_boxes], Fin[q], Fin[q], _VAL_DT],
                d2: Arr[Fin[q], Fin[q], _VAL_DT],
                inv_h2: Arr[Fin[n_boxes], _VAL_DT],
                gamma_lap: Arr[Fin[n_boxes], _VAL_DT],
                gamma_self: Arr[Fin[n_boxes], _VAL_DT],
                lap_out: Arr[Fin[n_boxes], Fin[q], Fin[q], _VAL_DT],
                u_out: Arr[Fin[n_boxes], Fin[q], Fin[q], _VAL_DT],
            ):
                """2D leaf Laplacian step with fused zeroth-order self term."""
                for bt in lap_out.dom:
                    for i0 in lap_out.dom[bt]:
                        for i1 in lap_out.dom[bt, i0]:
                            lap = inv_h2[bt] * (
                                reduce_sum(
                                    d2[i0, p0] * x_in[bt, p0, i1]
                                    for p0 in d2.dom[i0]
                                )
                                + reduce_sum(
                                    d2[i1, p1] * x_in[bt, i0, p1]
                                    for p1 in d2.dom[i1]
                                )
                            )
                            lap_out[bt, i0, i1] = lap
                            u_out[bt, i0, i1] = (
                                u_out[bt, i0, i1]
                                + gamma_self[bt] * x_in[bt, i0, i1]
                                + gamma_lap[bt] * lap
                            )

            return _bind_kernel_dtypes(
                box_dmk_lap_2d_self,
                f"box_dmk_laplacian_2d_{tag}_{v_dt.name}",
                _VAL_DT=v_dt,
            )

        def box_dmk_lap_2d_step(
            x_in: Arr[Fin[n_boxes], Fin[q], Fin[q], _VAL_DT],
            d2: Arr[Fin[q], Fin[q], _VAL_DT],
            inv_h2: Arr[Fin[n_boxes], _VAL_DT],
            gamma_lap: Arr[Fin[n_boxes], _VAL_DT],
            lap_out: Arr[Fin[n_boxes], Fin[q], Fin[q], _VAL_DT],
            u_out: Arr[Fin[n_boxes], Fin[q], Fin[q], _VAL_DT],
        ):
            """2D leaf Laplacian step accumulating ``gamma_lap * Delta x``."""
            for bt in lap_out.dom:
                for i0 in lap_out.dom[bt]:
                    for i1 in lap_out.dom[bt, i0]:
                        lap = inv_h2[bt] * (
                            reduce_sum(
                                d2[i0, p0] * x_in[bt, p0, i1] for p0 in d2.dom[i0]
                            )
                            + reduce_sum(
                                d2[i1, p1] * x_in[bt, i0, p1] for p1 in d2.dom[i1]
                            )
                        )
                        lap_out[bt, i0, i1] = lap
                        u_out[bt, i0, i1] = u_out[bt, i0, i1] + gamma_lap[bt] * lap

        return _bind_kernel_dtypes(
            box_dmk_lap_2d_step,
            f"box_dmk_laplacian_2d_{tag}_{v_dt.name}",
            _VAL_DT=v_dt,
        )

    if add_self:
        def box_dmk_lap_3d_self(
            x_in: Arr[Fin[n_boxes], Fin[q], Fin[q], Fin[q], _VAL_DT],
            d2: Arr[Fin[q], Fin[q], _VAL_DT],
            inv_h2: Arr[Fin[n_boxes], _VAL_DT],
            gamma_lap: Arr[Fin[n_boxes], _VAL_DT],
            gamma_self: Arr[Fin[n_boxes], _VAL_DT],
            lap_out: Arr[Fin[n_boxes], Fin[q], Fin[q], Fin[q], _VAL_DT],
            u_out: Arr[Fin[n_boxes], Fin[q], Fin[q], Fin[q], _VAL_DT],
        ):
            """3D leaf Laplacian step with fused zeroth-order self term."""
            for bt in lap_out.dom:
                for i0 in lap_out.dom[bt]:
                    for i1 in lap_out.dom[bt, i0]:
                        for i2 in lap_out.dom[bt, i0, i1]:
                            lap = inv_h2[bt] * (
                                reduce_sum(
                                    d2[i0, p0] * x_in[bt, p0, i1, i2]
                                    for p0 in d2.dom[i0]
                                )
                                + reduce_sum(
                                    d2[i1, p1] * x_in[bt, i0, p1, i2]
                                    for p1 in d2.dom[i1]
                                )
                                + reduce_sum(
                                    d2[i2, p2] * x_in[bt, i0, i1, p2]
                                    for p2 in d2.dom[i2]
                                )
                            )
                            lap_out[bt, i0, i1, i2] = lap
                            u_out[bt, i0, i1, i2] = (
                                u_out[bt, i0, i1, i2]
                                + gamma_self[bt] * x_in[bt, i0, i1, i2]
                                + gamma_lap[bt] * lap
                            )

        return _bind_kernel_dtypes(
            box_dmk_lap_3d_self,
            f"box_dmk_laplacian_3d_{tag}_{v_dt.name}",
            _VAL_DT=v_dt,
        )

    def box_dmk_lap_3d_step(
        x_in: Arr[Fin[n_boxes], Fin[q], Fin[q], Fin[q], _VAL_DT],
        d2: Arr[Fin[q], Fin[q], _VAL_DT],
        inv_h2: Arr[Fin[n_boxes], _VAL_DT],
        gamma_lap: Arr[Fin[n_boxes], _VAL_DT],
        lap_out: Arr[Fin[n_boxes], Fin[q], Fin[q], Fin[q], _VAL_DT],
        u_out: Arr[Fin[n_boxes], Fin[q], Fin[q], Fin[q], _VAL_DT],
    ):
        """3D leaf Laplacian step accumulating ``gamma_lap * Delta x``."""
        for bt in lap_out.dom:
            for i0 in lap_out.dom[bt]:
                for i1 in lap_out.dom[bt, i0]:
                    for i2 in lap_out.dom[bt, i0, i1]:
                        lap = inv_h2[bt] * (
                            reduce_sum(
                                d2[i0, p0] * x_in[bt, p0, i1, i2]
                                for p0 in d2.dom[i0]
                            )
                            + reduce_sum(
                                d2[i1, p1] * x_in[bt, i0, p1, i2]
                                for p1 in d2.dom[i1]
                            )
                            + reduce_sum(
                                d2[i2, p2] * x_in[bt, i0, i1, p2]
                                for p2 in d2.dom[i2]
                            )
                        )
                        lap_out[bt, i0, i1, i2] = lap
                        u_out[bt, i0, i1, i2] = (
                            u_out[bt, i0, i1, i2] + gamma_lap[bt] * lap
                        )

    return _bind_kernel_dtypes(
        box_dmk_lap_3d_step,
        f"box_dmk_laplacian_3d_{tag}_{v_dt.name}",
        _VAL_DT=v_dt,
    )


@lru_cache(maxsize=64)
def leaf_laplacian_step_schedule(
    dim: int,
    val_dtype: np.dtype,
    *,
    add_self: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_leaf_laplacian_step_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_leaf_laplacian_step_kernel(
        dim, np.dtype(val_dtype), add_self=bool(add_self)
    )
    if transform_kind == "gpu":
        if dim == 2:
            return (
                Schedule(k, target="opencl")
                .on_groups(k.bt, axis=1)
                .on_groups(k.i0, axis=0)
                .split(k.i1, wg)
                .on_groups(k.i1.outer, axis=2)
                .on_items(k.i1.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=2)
            .on_groups(k.i0, axis=1)
            .on_groups(k.i1, axis=0)
            .split(k.i2, wg)
            .on_items(k.i2.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.bt)


@lru_cache(maxsize=64)
def make_leaf_scaled_add_kernel(val_dtype: np.dtype):
    """Build leaf-wise scaled addition ``u_out[bt, ni] += gamma0[bt] * x_in[bt, ni]``."""
    v_dt = np.dtype(val_dtype)

    def box_dmk_scaled_add(
        x_in: Arr[Fin[n_boxes], Fin[n_q], _VAL_DT],
        gamma0: Arr[Fin[n_boxes], _VAL_DT],
        u_out: Arr[Fin[n_boxes], Fin[n_q], _VAL_DT],
    ):
        """Accumulate per-leaf scaled density into ``u_out``."""
        for bt in u_out.dom:
            for ni in u_out.dom[bt]:
                u_out[bt, ni] = u_out[bt, ni] + gamma0[bt] * x_in[bt, ni]

    return _bind_kernel_dtypes(
        box_dmk_scaled_add, f"box_dmk_scaled_add_{v_dt.name}", _VAL_DT=v_dt
    )


@lru_cache(maxsize=64)
def leaf_scaled_add_schedule(
    val_dtype: np.dtype, *, transform_kind: str = "cpu", wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for :func:`make_leaf_scaled_add_kernel`."""
    wg = _check_transform(transform_kind, wg_size)
    k = make_leaf_scaled_add_kernel(np.dtype(val_dtype))
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .split(k.ni, wg)
            .on_groups(k.ni.outer, axis=0)
            .on_items(k.ni.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.bt)


# }}}
