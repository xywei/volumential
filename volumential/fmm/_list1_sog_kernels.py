# SPDX-License-Identifier: MIT
"""Idiomatic symbolic Loopty kernels for Sum-of-Gaussians (SOG) List 1 apply."""

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Arr, Const, DType, Fin, Schedule, dims, kernel, let, scratch

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


_n_box_sog, _nqo_sog, _nqr_sog, _rank_sog = dims(
    "n_box_sog nqo_sog nqr_sog rank_sog"
)
_T = DType("T_sog")
_NB, _QR, _RK = Fin[_n_box_sog], Fin[_nqr_sog], Fin[_rank_sog]
_QE, _QO = Fin[2 * _nqo_sog], Fin[2 * _nqo_sog + 1]
_E0, _E1 = Fin[_nqo_sog], Fin[_nqo_sog + 1]


def _emit_parity_axis0(
    src: Any, e_blk: Any, o_blk: Any, *, is_odd: bool, src_box: Any
) -> Any:
    """Emit unit-stride ``p``-innermost parity-folded axis-0 matmul."""
    qd, pd, ed, od = src.dom[0], src.dom[0, 0], e_blk.dom, o_blk.dom
    ve, vo = scratch((ed, pd), dtype=_T), scratch((od, pd), dtype=_T)
    ye, yo = scratch((pd,), dtype=_T), scratch((pd,), dtype=_T)
    ybuf = scratch((qd, pd), dtype=_T)
    qe = 2 * _nqo_sog + 1 if is_odd else 2 * _nqo_sog
    for j in od:
        for p in pd:
            a, bv = let(src[src_box, j, p]), let(src[src_box, qe - 1 - j, p])
            ve[j, p], vo[j, p] = a + bv, a - bv
    if is_odd:
        for p in pd:
            ve[_nqo_sog, p] = src[src_box, _nqo_sog, p]
    for i in od:
        for p in pd:
            ye[p], yo[p] = 0.0, 0.0
        for j in ed:
            ej = let(e_blk[i, j])
            for p in pd:
                ye[p] += ej * ve[j, p]
        for j in od:
            oj = let(o_blk[i, j])
            for p in pd:
                yo[p] += oj * vo[j, p]
        for p in pd:
            ybuf[i, p], ybuf[qe - 1 - i, p] = ye[p] + yo[p], ye[p] - yo[p]
    if is_odd:
        for p in pd:
            ye[p] = 0.0
        for j in ed:
            ejm = let(e_blk[_nqo_sog, j])
            for p in pd:
                ye[p] += ejm * ve[j, p]
        for p in pd:
            ybuf[_nqo_sog, p] = ye[p]
    return ybuf


def _emit_sog_sweep(
    src: Any, e_blk: Any, o_blk: Any, w_arr: Any, dst: Any, *,
    is_odd: bool, accumulate: bool,
    dense_nbrs: tuple[tuple[Any, Any, Any], ...] = (),
    lr_nbrs: tuple[tuple[Any, Any, Any, Any], ...] = (),
) -> None:
    """Emit self, dense-coupled, or low-rank-coupled SOG sweep with rotation."""
    for b in src.dom:
        qd, pd = src.dom[0], src.dom[0, 0]
        ybuf = _emit_parity_axis0(src, e_blk, o_blk, is_odd=is_odd, src_box=b)
        for ni, ns, gm in dense_nbrs:
            bn, sn = let(ni[b]), let(ns[b])
            for i in qd:
                for j in qd:
                    gv = let(sn * gm[i, j])
                    for p in pd:
                        ybuf[i, p] += gv * src[bn, j, p]
        if lr_nbrs:
            rd = lr_nbrs[0][3].dom
            tmp = scratch((rd, pd), dtype=_T)
            for ni, ns, um, vm in lr_nbrs:
                bn, sn = let(ni[b]), let(ns[b])
                for r in rd:
                    for p in pd:
                        tmp[r, p] = 0.0
                    for j in qd:
                        vrj = let(sn * vm[r, j])
                        for p in pd:
                            tmp[r, p] += vrj * src[bn, j, p]
                for i in qd:
                    for r in rd:
                        uir = let(um[i, r])
                        for p in pd:
                            ybuf[i, p] += uir * tmp[r, p]
        wm = let(w_arr[0])
        for p in pd:
            for i in qd:
                if accumulate:
                    dst[b, p, i] += wm * ybuf[i, p]
                else:
                    dst[b, p, i] = wm * ybuf[i, p]


def _build_specialized_sog_kernels() -> dict[tuple[str, bool], Any]:
    """Build even/odd parity, self, dense, and low-rank SOG Loopty kernels."""
    out: dict[tuple[str, bool], Any] = {}

    def _add(is_odd: bool, qd: Any, ed: Any) -> None:
        pt = "odd" if is_odd else "even"

        def _par(
            src: Arr[_NB, qd, _QR, _T], e_blk: Arr[ed, ed, _T],
            o_blk: Arr[_E0, _E0, _T], dst: Arr[_NB, qd, _QR, _T],
        ) -> None:
            for b in src.dom:
                yb = _emit_parity_axis0(src, e_blk, o_blk, is_odd=is_odd, src_box=b)
                for i in src.dom[0]:
                    for p in src.dom[0, 0]:
                        dst[b, i, p] = yb[i, p]

        def _sr(
            src: Arr[_NB, qd, _QR, _T], e_blk: Arr[ed, ed, _T],
            o_blk: Arr[_E0, _E0, _T], w_arr: Arr[Fin[1], _T],
            dst: Arr[_NB, _QR, qd, _T], accumulate: Const[bool] = False,
        ) -> None:
            _emit_sog_sweep(
                src, e_blk, o_blk, w_arr, dst, is_odd=is_odd, accumulate=accumulate
            )

        def _cd(
            src: Arr[_NB, qd, _QR, _T], prev_idx: Arr[_NB, _NB],
            prev_scale: Arr[_NB, _T], next_idx: Arr[_NB, _NB],
            next_scale: Arr[_NB, _T], e_blk: Arr[ed, ed, _T],
            o_blk: Arr[_E0, _E0, _T], g_pos: Arr[qd, qd, _T],
            g_neg: Arr[qd, qd, _T], w_arr: Arr[Fin[1], _T],
            dst: Arr[_NB, _QR, qd, _T], accumulate: Const[bool] = False,
        ) -> None:
            _emit_sog_sweep(
                src, e_blk, o_blk, w_arr, dst, is_odd=is_odd, accumulate=accumulate,
                dense_nbrs=(
                    (prev_idx, prev_scale, g_pos), (next_idx, next_scale, g_neg)
                ),
            )

        def _cl(
            src: Arr[_NB, qd, _QR, _T], prev_idx: Arr[_NB, _NB],
            prev_scale: Arr[_NB, _T], next_idx: Arr[_NB, _NB],
            next_scale: Arr[_NB, _T], e_blk: Arr[ed, ed, _T],
            o_blk: Arr[_E0, _E0, _T], u_pos: Arr[qd, _RK, _T],
            v_pos: Arr[_RK, qd, _T], u_neg: Arr[qd, _RK, _T],
            v_neg: Arr[_RK, qd, _T], w_arr: Arr[Fin[1], _T],
            dst: Arr[_NB, _QR, qd, _T], accumulate: Const[bool] = False,
        ) -> None:
            _emit_sog_sweep(
                src, e_blk, o_blk, w_arr, dst, is_odd=is_odd, accumulate=accumulate,
                lr_nbrs=(
                    (prev_idx, prev_scale, u_pos, v_pos),
                    (next_idx, next_scale, u_neg, v_neg),
                ),
            )

        _par.__name__ = f"sog_parity_axis_{pt}_kernel"
        out[("parity_axis", is_odd)] = kernel(_par)
        for pf, fn in (
            ("self_rot", _sr), ("coupled_dense", _cd), ("coupled_lowrank", _cl)
        ):
            fn.__name__ = f"sog_{pf}_{pt}_kernel"
            k = kernel(fn)
            out[(f"{pf}_write", is_odd)] = k.specialize(accumulate=False)
            out[(f"{pf}_accum", is_odd)] = k.specialize(accumulate=True)

    _add(False, _QE, _E0)
    _add(True, _QO, _E1)
    return out


_SOG_KERNELS: dict[tuple[str, bool], Any] = _build_specialized_sog_kernels()
sog_parity_axis_even_kernel = _SOG_KERNELS[("parity_axis", False)]
sog_parity_axis_odd_kernel = _SOG_KERNELS[("parity_axis", True)]
sog_self_rot_write_even_kernel = _SOG_KERNELS[("self_rot_write", False)]
sog_self_rot_write_odd_kernel = _SOG_KERNELS[("self_rot_write", True)]
sog_self_rot_accum_even_kernel = _SOG_KERNELS[("self_rot_accum", False)]
sog_self_rot_accum_odd_kernel = _SOG_KERNELS[("self_rot_accum", True)]
sog_coupled_dense_write_even_kernel = _SOG_KERNELS[("coupled_dense_write", False)]
sog_coupled_dense_write_odd_kernel = _SOG_KERNELS[("coupled_dense_write", True)]
sog_coupled_dense_accum_even_kernel = _SOG_KERNELS[("coupled_dense_accum", False)]
sog_coupled_dense_accum_odd_kernel = _SOG_KERNELS[("coupled_dense_accum", True)]
sog_coupled_lowrank_write_even_kernel = _SOG_KERNELS[
    ("coupled_lowrank_write", False)
]
sog_coupled_lowrank_write_odd_kernel = _SOG_KERNELS[("coupled_lowrank_write", True)]
sog_coupled_lowrank_accum_even_kernel = _SOG_KERNELS[
    ("coupled_lowrank_accum", False)
]
sog_coupled_lowrank_accum_odd_kernel = _SOG_KERNELS[("coupled_lowrank_accum", True)]


@lru_cache(maxsize=64)
def sog_schedule(
    kind: str, dtype_str: str, *, target: str = "c", is_odd: bool = False,
    parallel: bool = True, nqo_hint: int | None = None, nqr_hint: int | None = None,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for one SOG kernel."""
    kern = _SOG_KERNELS[(kind, bool(is_odd))].specialize(T_sog=np.dtype(dtype_str))
    sched = Schedule(kern, target=target)
    if np.dtype(dtype_str).kind == "c":
        sched = sched.split_complex()
    if target == "c":
        if nqo_hint is not None and nqr_hint is not None:
            sched = sched.assume(
                (kern.nqo_sog == int(nqo_hint)) & (kern.nqr_sog == int(nqr_hint))
            )
        s = sched.parallel(sched.loop("b")) if parallel else sched
        return s.with_host_isa()
    if target == "opencl":
        cond = (kern.nqo_sog <= 8) & (kern.nqr_sog <= 256)
        if kind in ("coupled_lowrank_write", "coupled_lowrank_accum"):
            cond = cond & (kern.rank_sog <= 16)
        return sched.assume(cond).on_groups(sched.loop("b"), axis=0)
    return sched


@lru_cache(maxsize=128)
def native_c_sog_kernel(
    kind: str, dtype_str: str, *, is_odd: bool = False, parallel: bool = True,
    nqo_hint: int | None = None, nqr_hint: int | None = None,
) -> NativeCKernel:
    """Compile and cache one Native-C SOG kernel."""
    kern = _SOG_KERNELS[(kind, bool(is_odd))].specialize(T_sog=np.dtype(dtype_str))

    def _sched(s: Schedule) -> Schedule:
        if np.dtype(dtype_str).kind == "c":
            s = s.split_complex()
        if nqo_hint is not None and nqr_hint is not None:
            s = s.assume(
                (kern.nqo_sog == int(nqo_hint)) & (kern.nqr_sog == int(nqr_hint))
            )
        return (s.parallel(s.loop("b")) if parallel else s).with_host_isa()

    return compile_native_c_kernel(kern, _sched).auto_checking_once()


@lru_cache(maxsize=64)
def grid_axis_neighbor_indices(
    grid_shape: tuple[int, ...], axis: int, *,
    periodic: bool = False, dtype_str: str = "<f8",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return read-only ``(prev_idx, prev_scale, next_idx, next_scale)``."""
    dt, n_b = np.dtype(dtype_str), int(np.prod(grid_shape))
    if n_b == 0:
        ei, ef = np.empty(0, np.int32), np.empty(0, dt)
        return ei, ef, ei, ef
    ndim = len(grid_shape)
    ax = int(axis)
    if ax < 0:
        ax += ndim
    if not (0 <= ax < ndim):
        raise ValueError(f"axis {axis} out of range for ndim={ndim}")
    st, n_ax = int(np.prod(grid_shape[ax + 1 :])), int(grid_shape[ax])
    ax_c = np.indices(grid_shape, dtype=np.int64)[ax].reshape(-1)
    base = np.arange(n_b, dtype=np.int64)
    hp, hn = ax_c > 0, ax_c + 1 < n_ax
    pi = np.where(hp, base - st, base + (n_ax - 1) * st if periodic else base)
    ni = np.where(hn, base + st, base - (n_ax - 1) * st if periodic else base)
    ps, ns = (
        (np.ones(n_b, dt), np.ones(n_b, dt)) if periodic
        else (hp.astype(dt), hn.astype(dt))
    )
    out = (
        np.ascontiguousarray(pi, np.int32), np.ascontiguousarray(ps, dt),
        np.ascontiguousarray(ni, np.int32), np.ascontiguousarray(ns, dt),
    )
    for arr in out:
        arr.setflags(write=False)
    return out


__all__ = [
    "grid_axis_neighbor_indices", "native_c_sog_kernel",
    "sog_coupled_dense_accum_even_kernel", "sog_coupled_dense_accum_odd_kernel",
    "sog_coupled_dense_write_even_kernel", "sog_coupled_dense_write_odd_kernel",
    "sog_coupled_lowrank_accum_even_kernel",
    "sog_coupled_lowrank_accum_odd_kernel",
    "sog_coupled_lowrank_write_even_kernel",
    "sog_coupled_lowrank_write_odd_kernel",
    "sog_parity_axis_even_kernel", "sog_parity_axis_odd_kernel", "sog_schedule",
    "sog_self_rot_accum_even_kernel", "sog_self_rot_accum_odd_kernel",
    "sog_self_rot_write_even_kernel", "sog_self_rot_write_odd_kernel",
]
