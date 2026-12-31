# SPDX-License-Identifier: MIT
"""Layer-0 Native-C tensor contraction, gather/scatter, FP16, copy, and zero ops."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Arr, DType, Fin, Schedule, dims, kernel, reduce_sum

import volumential._runtime.native_c_backend as _ncb
from volumential._runtime.tensor_ops import (
    _choose_multistage_contract_order,
    _is_complex_dtype,
    contract_axis_kernel,
    copy_2d_contiguous_kernel,
    gather_boxes_kernel,
    gather_leaf_particles_kernel,
    gather_leaf_particles_weighted_kernel,
    gather_unpack_fp16_boxes_kernel,
    per_box_quantize_fp16_kernel,
    per_box_unpack_fp16_kernel,
    scatter_add_leaf_particles_kernel,
    scatter_boxes_kernel,
    transpose_2d_kernel,
)


_b, _n0, _n1, _n2, _m0, _m1, _m2 = dims("b_tc n0_tc n1_tc n2_tc m0_tc m1_tc m2_tc")
_n_zero, _n_ch_g, _n_src_g, _n_out_g = dims("n_zero n_ch_g n_src_g n_out_g")
_T, _T_gather = DType("T_tc"), DType("T_gather")
_PARALLEL_ZERO_BYTES: int = 65536


def _prepare_out(
    out: np.ndarray | None, shape: tuple[int, ...], dtype: Any, *,
    accumulate: bool = False, check_dtype: bool = True,
) -> np.ndarray:
    dt = np.dtype(dtype)
    if out is None:
        if accumulate:
            raise ValueError("accumulate=True requires an explicit out array")
        return np.empty(shape, dtype=dt)
    if out.shape != shape:
        raise ValueError(f"out shape {out.shape} != expected {shape}")
    if not out.flags.c_contiguous or (check_dtype and out.dtype != dt):
        raise ValueError(
            f"out must be C-contiguous {dt}, got dtype={out.dtype}"
            if check_dtype else "out must be C-contiguous"
        )
    return out


@kernel
def _tc2_ax0(
    x: Arr[Fin[_b], Fin[_n0], Fin[_n1], _T],
    mat: Arr[Fin[_m0], Fin[_n0], _T],
    out: Arr[Fin[_b], Fin[_m0], Fin[_n1], _T],
):
    for bi in out.dom:
        for o in out.dom[0]:
            for j in out.dom[0, 0]:
                out[bi, o, j] = reduce_sum(mat[o, p] * x[bi, p, j] for p in x.dom[0])


@kernel
def _tc2_ax1(
    x: Arr[Fin[_b], Fin[_m0], Fin[_n1], _T],
    mat: Arr[Fin[_m1], Fin[_n1], _T],
    out: Arr[Fin[_b], Fin[_m0], Fin[_m1], _T],
):
    for bi in out.dom:
        for i in out.dom[0]:
            for o in out.dom[0, 0]:
                out[bi, i, o] = reduce_sum(
                    mat[o, p] * x[bi, i, p] for p in x.dom[0, 0]
                )


@kernel
def tensor_contract_2d_stage_kernel(
    x: Arr[Fin[_b], Fin[_n0], Fin[_n1], _T],
    mat0: Arr[Fin[_m0], Fin[_n0], _T], mat1: Arr[Fin[_m1], Fin[_n1], _T],
    out: Arr[Fin[_b], Fin[_m0], Fin[_m1], _T],
):
    """Two-stage compiled 2D separable tensor contraction with arena buffer."""
    t1: Arr[Fin[_b], Fin[_m0], Fin[_n1], _T]
    _tc2_ax0(x, mat0, t1)  # noqa: F821
    _tc2_ax1(t1, mat1, out)  # noqa: F821


@kernel
def _tc3_ax0(
    x: Arr[Fin[_b], Fin[_n0], Fin[_n1], Fin[_n2], _T],
    mat: Arr[Fin[_m0], Fin[_n0], _T],
    out: Arr[Fin[_b], Fin[_m0], Fin[_n1], Fin[_n2], _T],
):
    for bi in out.dom:
        for o in out.dom[0]:
            for j in out.dom[0, 0]:
                for k in out.dom[0, 0, 0]:
                    out[bi, o, j, k] = reduce_sum(
                        mat[o, p] * x[bi, p, j, k] for p in x.dom[0]
                    )


@kernel
def _tc3_ax1(
    x: Arr[Fin[_b], Fin[_m0], Fin[_n1], Fin[_n2], _T],
    mat: Arr[Fin[_m1], Fin[_n1], _T],
    out: Arr[Fin[_b], Fin[_m0], Fin[_m1], Fin[_n2], _T],
):
    for bi in out.dom:
        for i in out.dom[0]:
            for o in out.dom[0, 0]:
                for k in out.dom[0, 0, 0]:
                    out[bi, i, o, k] = reduce_sum(
                        mat[o, p] * x[bi, i, p, k] for p in x.dom[0, 0]
                    )


@kernel
def _tc3_ax2(
    x: Arr[Fin[_b], Fin[_m0], Fin[_m1], Fin[_n2], _T],
    mat: Arr[Fin[_m2], Fin[_n2], _T],
    out: Arr[Fin[_b], Fin[_m0], Fin[_m1], Fin[_m2], _T],
):
    for bi in out.dom:
        for i in out.dom[0]:
            for j in out.dom[0, 0]:
                for o in out.dom[0, 0, 0]:
                    out[bi, i, j, o] = reduce_sum(
                        mat[o, p] * x[bi, i, j, p] for p in x.dom[0, 0, 0]
                    )


@kernel
def tensor_contract_3d_stage_kernel(
    x: Arr[Fin[_b], Fin[_n0], Fin[_n1], Fin[_n2], _T],
    mat0: Arr[Fin[_m0], Fin[_n0], _T], mat1: Arr[Fin[_m1], Fin[_n1], _T],
    mat2: Arr[Fin[_m2], Fin[_n2], _T],
    out: Arr[Fin[_b], Fin[_m0], Fin[_m1], Fin[_m2], _T],
):
    """Three-stage compiled 3D separable tensor contraction with arena buffers."""
    t1: Arr[Fin[_b], Fin[_m0], Fin[_n1], Fin[_n2], _T]
    t2: Arr[Fin[_b], Fin[_m0], Fin[_m1], Fin[_n2], _T]
    _tc3_ax0(x, mat0, t1)  # noqa: F821
    _tc3_ax1(t1, mat1, t2)  # noqa: F821
    _tc3_ax2(t2, mat2, out)  # noqa: F821


@kernel
def zero_u64_kernel(out: Arr[Fin[_n_zero], np.uint64]):
    """Zero a 1D ``uint64`` buffer in parallel."""
    for i in out.dom:
        out[i] = 0


@kernel
def gather_channels_1d_kernel(
    src: Arr[Fin[_n_ch_g], Fin[_n_src_g], _T_gather],
    indices: Arr[Fin[_n_out_g], Fin[_n_src_g]],
    out: Arr[Fin[_n_ch_g], Fin[_n_out_g], _T_gather],
):
    """Gather channel-major 1D entries ``out[c, i] = src[c, indices[i]]``."""
    for c in out.dom:
        for i in out.dom[c]:
            out[c, i] = src[c, indices[i]]


def _stage_tc_kernel(
    ndim: int, dt_str: str, backend: _ncb.NativeCBackendKind = "loopy"
) -> _ncb.NativeCKernel:
    base_k = (
        tensor_contract_2d_stage_kernel
        if ndim == 2 else tensor_contract_3d_stage_kernel
    )

    def _build() -> _ncb.NativeCKernel:
        k = base_k.specialize(T_tc=np.dtype(dt_str))
        s = Schedule(k, target="c")
        if backend == "loopy":
            if ndim == 2:
                s = s.expand_reduction(k.t1).fuse(s.loop("bi"), s.loop("bi_0"))
                s = s.parallel(s.loop("bi")).simd(s.loop("j"))
            else:
                s = s.expand_reduction(k.t1).expand_reduction(k.t2).fuse(
                    s.loop("bi"), s.loop("bi_0"), s.loop("bi_1")
                ).parallel(s.loop("bi")).simd(s.loop("k")).simd(s.loop("k_0"))
        else:
            for ln in s.loop_names():
                if ln == "bi" or ln.startswith("bi_"):
                    s = s.parallel(s.loop(ln))
        return _ncb.compile_native_c_stage(s.with_host_isa(), backend=backend)

    return _ncb._cached_kernel((f"_tc{ndim}_stage", dt_str, backend), _build)


def _tensor_contract_2d_stage_native_c_kernel(
    dt_str: str, backend: _ncb.NativeCBackendKind = "loopy"
) -> _ncb.NativeCKernel:
    return _stage_tc_kernel(2, dt_str, backend)


def _tensor_contract_3d_stage_native_c_kernel(
    dt_str: str, backend: _ncb.NativeCBackendKind = "loopy"
) -> _ncb.NativeCKernel:
    return _stage_tc_kernel(3, dt_str, backend)


def _contract_axis_spec(
    xd: np.dtype[Any], md: np.dtype[Any], od: np.dtype[Any],
    tr: bool, acc: bool, simd: bool,
) -> tuple[Any, Callable[[Schedule], Schedule]]:
    k = contract_axis_kernel.specialize(
        T_x=xd, T_mat=md, T_out=od, take_real=bool(tr), accumulate=bool(acc),
    )
    us = (
        bool(simd) and not tr
        and not any(_is_complex_dtype(d) for d in (xd, md, od))
    )

    def _sc(s: Schedule) -> Schedule:
        s = (s if tr else s.expand_reduction(k.out)).parallel(k.out.b)
        return (s.simd(k.out.r) if us else s).with_host_isa()

    return k, _sc


def contract_axis_native_c_schedule(
    x_dtype: np.dtype[Any], mat_dtype: np.dtype[Any], out_dtype: np.dtype[Any], *,
    take_real: bool = False, accumulate: bool = False, simd_inner: bool = True,
) -> Schedule:
    """Build a checked Native-C schedule for :func:`contract_axis_kernel`."""
    k, sc = _contract_axis_spec(
        np.dtype(x_dtype), np.dtype(mat_dtype), np.dtype(out_dtype),
        take_real, accumulate, simd_inner,
    )
    return sc(Schedule(k, target="c"))


@lru_cache(maxsize=128)
def _contract_axis_native_c_kernel(
    xs: str, ms: str, os_: str, tr: bool, acc: bool, simd: bool
) -> _ncb.NativeCKernel:
    k, sc = _contract_axis_spec(
        np.dtype(xs), np.dtype(ms), np.dtype(os_), tr, acc, simd
    )
    return _ncb.compile_native_c_kernel(k, sc)


_ncb._EXTRA_CACHE_CLEARERS.append(_contract_axis_native_c_kernel.cache_clear)


def contract_axis_native_c(
    x: np.ndarray, mat: np.ndarray, *, out: np.ndarray | None = None,
    out_dtype: np.dtype[Any] | type | None = None,
    take_real: bool = False, accumulate: bool = False,
) -> np.ndarray:
    """Run 1D contraction ``out[b, o, r] (+)= sum_p mat[o, p] * x[b, p, r]``."""
    xa, ma = np.ascontiguousarray(x), np.ascontiguousarray(mat)
    if xa.ndim != 3:
        raise ValueError(f"x must be 3D (outer, n_in, inner), got {xa.shape}")
    if ma.ndim != 2:
        raise ValueError(f"mat must be 2D (n_out, n_in), got {ma.shape}")
    on, ni, inn = xa.shape
    no, mi = ma.shape
    if mi != ni:
        raise ValueError(f"contraction dimension mismatch: x n_in={ni}, mat {mi}")
    pr = np.result_type(xa.dtype, ma.dtype)
    edt = (
        np.dtype(out.dtype) if out is not None else (
            np.dtype(out_dtype) if out_dtype is not None
            else (np.real(np.empty(0, pr)).dtype if take_real else pr)
        )
    )
    oa = _prepare_out(
        out, (on, no, inn), edt, accumulate=accumulate, check_dtype=False
    )
    if oa.size > 0:
        tr = bool(take_real or (
            not _is_complex_dtype(edt)
            and (_is_complex_dtype(xa.dtype) or _is_complex_dtype(ma.dtype))
        ))
        _contract_axis_native_c_kernel(
            xa.dtype.str, ma.dtype.str, edt.str, tr, bool(accumulate), inn > 1
        )(n_in=ni, n_out=no, inner=inn, x=xa, mat=ma, out=oa)
    return oa


def tensor_contract_nd_native_c(
    x: np.ndarray, mats: Sequence[np.ndarray], *, out: np.ndarray | None = None,
    out_dtype: np.dtype[Any] | type | None = None, accumulate: bool = False,
    empty: Callable[[str, tuple[int, ...], Any], np.ndarray] | None = None,
) -> np.ndarray:
    """Apply separable nD tensor contraction along trailing axes in Native-C."""
    if (ndim := len(mats)) < 1:
        raise ValueError("mats must contain at least one factor matrix")
    xa = np.ascontiguousarray(x)
    if xa.ndim < ndim:
        raise ValueError(f"x.ndim ({xa.ndim}) < len(mats) ({ndim})")
    lsh, in_ax = xa.shape[:-ndim], xa.shape[-ndim:]
    ms = [np.ascontiguousarray(m) for m in mats]
    out_ax = tuple(int(m.shape[0]) for m in ms)
    for ax, (m, ni) in enumerate(zip(ms, in_ax, strict=True)):
        if m.ndim != 2 or int(m.shape[1]) != int(ni):
            raise ValueError(
                f"factor matrix {ax} shape {m.shape} incompatible with axis {ni}"
            )
    wdt = np.result_type(xa.dtype, *(m.dtype for m in ms))
    edt = (
        np.dtype(out.dtype) if out is not None
        else (np.dtype(out_dtype) if out_dtype is not None else wdt)
    )
    esh = (*lsh, *out_ax)
    if out is not None:
        _prepare_out(out, esh, edt, check_dtype=False)
    lsz = int(np.prod(lsh)) if lsh else 1
    if lsz == 0 or any(o == 0 for o in out_ax):
        return out if out is not None else np.empty(esh, dtype=edt)

    ord_s = _choose_multistage_contract_order(in_ax, out_ax)
    if (
        not accumulate and ndim in (2, 3) and ord_s == "fwd"
        and not _is_complex_dtype(edt) and xa.dtype == edt
        and all(m.dtype == edt for m in ms)
    ):
        oa = out if out is not None else (
            np.empty(esh, edt) if empty is None
            else empty(f"axis {ndim - 1}", esh, edt)
        )
        xin, y_out = xa.reshape(lsz, *in_ax), oa.reshape(lsz, *out_ax)
        pool, kern = _ncb._stage_scratch_pool(), _stage_tc_kernel(ndim, edt.str)
        tails = ((out_ax[0], in_ax[1]),) if ndim == 2 else (
            (out_ax[0], in_ax[1], in_ax[2]), (out_ax[0], out_ax[1], in_ax[2]),
        )
        bb = max(1, sum(int(np.prod(t)) for t in tails) * edt.itemsize)
        cbm = max(1, min(lsz, int(_ncb._STAGE_SCRATCH_MAX_BYTES) // bb))
        mkw = {f"mat{i}": ms[i] for i in range(ndim)}
        for s0 in range(0, lsz, cbm):
            s1 = min(lsz, s0 + cbm)
            cb, whole = s1 - s0, (s0 == 0 and s1 == lsz)
            tkw = {
                f"t{i + 1}": pool.get(f"tc{ndim}_t{i + 1}", (cb, *tl), edt)
                for i, tl in enumerate(tails)
            }
            kern(
                x=xin if whole else xin[s0:s1],
                out=y_out if whole else y_out[s0:s1], **mkw, **tkw,
            )
        return oa

    cur, cax = xa, list(in_ax)
    for si, ax in enumerate(
        tuple(reversed(range(ndim))) if ord_s == "rev" else tuple(range(ndim))
    ):
        last = si == ndim - 1
        on = lsz * int(np.prod(cax[:ax])) if ax > 0 else lsz
        inn = int(np.prod(cax[ax + 1 :])) if ax + 1 < ndim else 1
        m_ax, ni_a, no_a = ms[ax], cax[ax], out_ax[ax]
        c3 = cur.reshape(on, ni_a, inn)
        sdt = edt if last else np.result_type(cur.dtype, m_ax.dtype)
        wr = (
            last and not _is_complex_dtype(sdt)
            and (_is_complex_dtype(cur.dtype) or _is_complex_dtype(m_ax.dtype))
        )
        if last and out is not None:
            contract_axis_native_c(
                c3, m_ax, out=out.reshape(on, no_a, inn),
                take_real=wr, accumulate=accumulate,
            )
            return out
        buf = None if empty is None else empty(f"axis {ax}", (on, no_a, inn), sdt)
        cur = contract_axis_native_c(c3, m_ax, out=buf, out_dtype=sdt, take_real=wr)
        cax[ax] = no_a
        cur = cur.reshape(*lsh, *cax)
    return cur


def _compiled_op(
    key: tuple[Any, ...], base: Any, par: Callable[[Any], Any], *,
    simd: Callable[[Any], Any] | None = None, **spec: Any,
) -> _ncb.NativeCKernel:
    def _build() -> _ncb.NativeCKernel:
        k = base.specialize(**spec) if spec else base
        return _ncb.compile_native_c_kernel(
            k, lambda s: (
                s.parallel(par(k)).simd(simd(k)) if simd is not None
                else s.parallel(par(k))
            ).with_host_isa(),
        )

    return _ncb._cached_kernel(key, _build)


def _gather_leaf_particles_native_c_kernel(
    vs: str, weighted: bool, ws: str, os_: str
) -> _ncb.NativeCKernel:
    sp: dict[str, Any] = {"T_x": np.dtype(vs), "T_out": np.dtype(os_)}
    if weighted:
        sp["T_w"] = np.dtype(ws)
    base = (
        gather_leaf_particles_weighted_kernel
        if weighted else gather_leaf_particles_kernel
    )
    return _compiled_op(
        ("_gather_leaf_particles", vs, bool(weighted), ws, os_),
        base, lambda k: k.out.leaf, **sp,
    )


def _transpose_2d_native_c_kernel(dt_s: str) -> _ncb.NativeCKernel:
    return _compiled_op(
        ("_transpose_2d", dt_s), transpose_2d_kernel,
        lambda k: k.dst.j, T_mat=np.dtype(dt_s),
    )


def _zero_u64_native_c_kernel() -> _ncb.NativeCKernel:
    return _compiled_op(("_zero_u64",), zero_u64_kernel, lambda k: k.out.i)


def gather_boxes_native_c(
    src: np.ndarray, indices: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Gather indexed boxes ``out[i, ...] = src[indices[i], ...]`` in Native-C."""
    sa, ia = np.ascontiguousarray(src), np.ascontiguousarray(indices, np.int32)
    ns, tail, nsel = int(sa.shape[0]), sa.shape[1:], int(ia.shape[0])
    st = int(np.prod(tail)) if tail else 1
    oa = _prepare_out(out, (nsel, *tail), sa.dtype, check_dtype=False)
    if nsel > 0 and st > 0:
        dt = sa.dtype
        simd = None if _is_complex_dtype(dt) else (lambda k: k.out.s)
        _compiled_op(
            ("_gather_boxes", dt.str), gather_boxes_kernel,
            lambda k: k.out.i, simd=simd, T_any=dt,
        )(stride=st, src=sa.reshape(ns, st), indices=ia, out=oa.reshape(nsel, st))
    return oa


def scatter_boxes_native_c(
    src: np.ndarray, indices: np.ndarray, dst: np.ndarray, *,
    accumulate: bool = False,
) -> np.ndarray:
    """Scatter (or add) indexed boxes ``dst[indices[i], ...] (+)= src[i, ...]``."""
    sa, ia = np.ascontiguousarray(src, dst.dtype), np.ascontiguousarray(
        indices, np.int32
    )
    if not dst.flags.c_contiguous:
        raise ValueError("dst must be C-contiguous")
    nsel, nd = int(ia.shape[0]), int(dst.shape[0])
    st = int(np.prod(dst.shape[1:])) if dst.ndim > 1 else 1
    if nsel > 0 and st > 0:
        dt = dst.dtype
        simd = None if _is_complex_dtype(dt) else (lambda k: k.s)
        _compiled_op(
            ("_scatter_boxes", dt.str, bool(accumulate)), scatter_boxes_kernel,
            lambda k: k.i, simd=simd, T_any=dt, accumulate=bool(accumulate),
        )(stride=st, src=sa.reshape(nsel, st), indices=ia, out=dst.reshape(nd, st))
    return dst


def gather_leaf_particles_native_c(
    src: np.ndarray, gather_idx: np.ndarray, *,
    weights: np.ndarray | None = None, out: np.ndarray | None = None,
) -> np.ndarray:
    """Gather (and optionally weight) tree-ordered leaf particles."""
    sa, gi = np.ascontiguousarray(src), np.ascontiguousarray(gather_idx)
    wa = np.ascontiguousarray(weights) if weights is not None else None
    nc, nl, nq = int(sa.shape[0]), int(gi.shape[0]), int(gi.shape[1])
    ddt = np.result_type(sa.dtype, wa.dtype) if wa is not None else sa.dtype
    oa = _prepare_out(out, (nl, nc, nq), ddt, check_dtype=False)
    if oa.size > 0:
        kw: dict[str, Any] = {
            "n_ch": nc, "n_pts": int(sa.shape[1]), "n_q": nq,
            "values": sa, "gather_idx": gi, "out": oa,
        }
        if wa is not None:
            kw["weights"] = wa
        _gather_leaf_particles_native_c_kernel(
            sa.dtype.str, wa is not None, "" if wa is None else wa.dtype.str,
            oa.dtype.str,
        )(**kw)
    return oa


def scatter_add_leaf_particles_native_c(
    leaf_vals: np.ndarray, gather_idx: np.ndarray, out: np.ndarray, *,
    accumulate: bool = True,
) -> np.ndarray:
    """Scatter (or add) leaf values ``(n_leaves, n_ch, n_q)`` to tree-order *out*."""
    la, gi = np.ascontiguousarray(leaf_vals, out.dtype), np.ascontiguousarray(
        gather_idx
    )
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if la.size > 0:
        dt = out.dtype
        _compiled_op(
            ("_scatter_add_leaf_particles", dt.str, bool(accumulate)),
            scatter_add_leaf_particles_kernel, lambda k: k.leaf,
            T_x=dt, T_out=dt, accumulate=bool(accumulate),
        )(
            n_ch=int(la.shape[1]), n_pts=int(out.shape[1]), n_q=int(la.shape[2]),
            box_values=la, gather_idx=gi, out=out,
        )
    return out


def _row_max_abs(x: np.ndarray, out: np.ndarray) -> None:
    np.max(np.abs(x), axis=1, out=out)


def per_box_rescale_native_c(
    x: np.ndarray, *, temporary: bool = False,
    calls: _ncb.DirectCalls = _ncb.DIRECT_CALLS,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode 2D ``(nb, n_q)`` floats into per-box binary16 ``uint16`` + scales."""
    xf = np.ascontiguousarray(x, dtype=np.float32)
    if not _ncb._same_arguments(x, xf):
        calls.do_not_keep()
    if xf.ndim != 2:
        raise ValueError(f"x must be 2D (nb, n_q), got shape {xf.shape}")
    nb, nq = xf.shape
    alloc = (
        (lambda n, sh, dt: _ncb.temporary_for(n, xf, sh, dt))
        if temporary else (lambda _n, sh, dt: np.empty(sh, dtype=dt))
    )
    sc, bt = alloc("scales", (nb,), np.float32), alloc("bits", (nb, nq), np.uint16)
    calls.do(_row_max_abs, xf, sc) if nq > 0 else calls.zero(sc)
    if bt.size > 0:
        knl = _compiled_op(
            ("_per_box_quantize_fp16",),
            per_box_quantize_fp16_kernel, lambda k: k.out_bits.b,
        )
        calls.on(knl)(n_q=nq, x=xf, scales=sc, out_bits=bt)
    return bt, sc


def per_box_unscale_native_c(
    bits: np.ndarray, scales: np.ndarray, *,
    out: np.ndarray | None = None, accumulate: bool = False,
) -> np.ndarray:
    """Decode per-box binary16 ``uint16`` bits + scales into ``float32``."""
    ba, sa = np.ascontiguousarray(bits, np.uint16), np.ascontiguousarray(
        scales, np.float32
    )
    oa = _prepare_out(out, ba.shape, np.float32, accumulate=accumulate)
    if oa.size > 0:
        _compiled_op(
            ("_per_box_unpack_fp16", bool(accumulate)), per_box_unpack_fp16_kernel,
            lambda k: k.y.b, accumulate=bool(accumulate),
        )(n_q=int(ba.shape[1]), in_bits=ba, scales=sa, y=oa)
    return oa


def gather_unpack_fp16_boxes_native_c(
    in_bits: np.ndarray, scales: np.ndarray, indices: np.ndarray, *,
    out: np.ndarray | None = None, accumulate: bool = False,
) -> np.ndarray:
    """Fused indexed box gather + IEEE-754 binary16 unpack into ``float32``."""
    ba = np.ascontiguousarray(in_bits, np.uint16)
    sa = np.ascontiguousarray(scales, np.float32)
    ia = np.ascontiguousarray(indices, np.int32)
    ns, nc, nq = int(ia.shape[0]), int(ba.shape[1]), int(ba.shape[2])
    oa = _prepare_out(out, (ns, nc, nq), np.float32, accumulate=accumulate)
    if oa.size > 0:
        _compiled_op(
            ("_gather_unpack_fp16_boxes", bool(accumulate)),
            gather_unpack_fp16_boxes_kernel, lambda k: k.y.i,
            accumulate=bool(accumulate),
        )(n_ch=nc, n_q=nq, in_bits=ba, scales=sa, indices=ia, y=oa)
    return oa


def copy_2d_contiguous_native_c(
    src: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Copy a 2D array into a C-contiguous output buffer using Native-C."""
    sa = np.ascontiguousarray(src)
    oa = _prepare_out(out, sa.shape, sa.dtype)
    if oa.size > 0:
        _compiled_op(
            ("_copy_2d_contiguous", sa.dtype.str), copy_2d_contiguous_kernel,
            lambda k: k.out.i, T_any=sa.dtype,
        )(ncols=int(sa.shape[1]), src=sa, out=oa)
    return oa


def transpose_2d_native_c(
    src: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Transpose a 2D factor matrix ``dst[j, i] = src[i, j]`` using Native-C."""
    sa = np.ascontiguousarray(src)
    oa = _prepare_out(out, (sa.shape[1], sa.shape[0]), sa.dtype)
    if oa.size > 0:
        _transpose_2d_native_c_kernel(sa.dtype.str)(src=sa, dst=oa)
    return oa


def _whole_u64(arr: np.ndarray) -> bool:
    return arr.flags.c_contiguous and arr.nbytes % 8 == 0


def zero_array_native_c(arr: np.ndarray) -> np.ndarray:
    """Zero any C-contiguous host ndarray in parallel using OpenMP + SIMD."""
    if arr.size == 0:
        return arr
    if arr.nbytes < _PARALLEL_ZERO_BYTES or not arr.flags.c_contiguous:
        arr.fill(0)
        return arr
    bv = arr.view(np.uint8).ravel()
    nu = bv.size // 8
    if nu > 0:
        _zero_u64_native_c_kernel()(out=bv[: nu * 8].view(np.uint64))
    if bv.size > nu * 8:
        bv[nu * 8 :] = 0
    return arr


def gather_channels_1d_native_c(
    src: np.ndarray, indices: np.ndarray, *, out: np.ndarray | None = None
) -> np.ndarray:
    """Parallel gather ``out[c, i] = src[c, indices[i]]`` on host arrays."""
    sa, ia = np.ascontiguousarray(src), np.ascontiguousarray(indices, np.int32)
    oa = _prepare_out(out, (int(sa.shape[0]), int(ia.shape[0])), sa.dtype)
    if oa.size > 0:
        _compiled_op(
            ("_gather_channels_1d", sa.dtype.str), gather_channels_1d_kernel,
            lambda k: k.out.i, T_gather=sa.dtype,
        )(src=sa, indices=ia, out=oa)
    return oa
