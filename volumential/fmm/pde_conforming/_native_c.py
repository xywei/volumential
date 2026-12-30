# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
"""Loopty Native-C AVX-512 CPU execution engine for ``pde_conforming`` List 1.

Compiles verified :mod:`loopty` ``@kernel`` definitions from
:mod:`volumential.fmm.pde_conforming.kernels` and this module into single-``cc``
:class:`~loopty.StageBundle` shared libraries directly on host NumPy arrays
(zero PoCL OpenCL launches, zero ``cl_mem`` bounce during warm apply, OpenMP +
AVX-512 SIMD + scoped FP32 FTZ).
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Nat,
    Real,
    Rows,
    Schedule,
    StageBundle,
    dims,
    kernel,
    let,
    reduce_max,
    reduce_sum,
    scratch,
)

from volumential._runtime import native_c_backend as _ncb
from volumential._runtime.device import to_host
from volumential.fmm.pde_conforming import kernels as _pk


def _is_complex(dt: np.dtype[Any]) -> bool:
    """Return ``True`` when *dt* is a complex floating dtype."""
    return bool(np.issubdtype(np.dtype(dt), np.complexfloating))


def _to_host(queue: Any, arr: Any, dtype: Any = None) -> np.ndarray:
    """Copy *arr* to a C-contiguous host ``ndarray``."""
    h = to_host(queue, arr)
    return (
        np.ascontiguousarray(h) if dtype is None else np.ascontiguousarray(h, dtype)
    )


def _to_host_opt(queue: Any, arr: Any, dtype: Any = None) -> np.ndarray | None:
    """Mirror optional array *arr* to a C-contiguous host ``ndarray``."""
    return None if arr is None else _to_host(queue, arr, dtype)


def _cached_host_mirror(obj: Any, builder: Callable[[], Any]) -> Any:
    """Return cached ``_native_c_host`` mirror on *obj*, creating it if absent."""
    cached = getattr(obj, "_native_c_host", None)
    if cached is not None:
        return cached
    host = builder()
    with contextlib.suppress(Exception):
        object.__setattr__(obj, "_native_c_host", host)
    return host


# {{{ StageBundle adapter compatible with SolverCalls & BoundCalls


def _is_arr_read_only(arr: np.ndarray) -> bool:
    """Return ``True`` when *arr* or its owning base is read-only."""
    if not bool(arr.flags["W"]):
        return True
    base = arr.base
    while isinstance(base, np.ndarray):
        if not bool(base.flags["W"]):
            return True
        base = base.base
    return False


def _is_read_only_arg(val: Any) -> bool:
    """Return ``True`` when host array or ``Rows`` buffer is read-only."""
    if isinstance(val, np.ndarray):
        return _is_arr_read_only(val)
    if isinstance(val, Rows):
        return _is_arr_read_only(val.values) and _is_arr_read_only(val.offsets)
    return False


class _StageKernelHandle(_ncb.NativeCKernel):
    """Adapter exposing a :class:`StageBundle` handle with ``NativeCKernel`` API."""

    __slots__ = ("_checked_inputs", "_once_cache", "_written")

    def __init__(self, inner: Any) -> None:
        """Wrap compiled :class:`StageBundle` handle *inner*."""
        self._inner: Any = inner
        self._int_narrow_checks = ()
        self._once_cache: dict[tuple[str, ...], Any] = {}
        written = frozenset(getattr(inner, "_written_names", ()))
        contract = getattr(inner, "_contract", None)
        self._written = written
        self._checked_inputs = frozenset(
            p for p in getattr(inner, "_user_param_names", ())
            if contract is not None and p not in written and contract.properties(p)
        )

    @property
    def startup(self) -> str:
        """Return cache load provenance string matching ``NativeCKernel``."""
        tier = getattr(self._inner, "cache_tier", "miss")
        return f"loaded:{tier}" if tier in ("memory", "disk") else "compiled"

    @property
    def checked_inputs(self) -> frozenset[str]:
        """Return read-only parameter names subject to runtime value checks."""
        return self._checked_inputs

    @property
    def written(self) -> frozenset[str]:
        """Return parameter names mutated in place by this kernel."""
        return self._written

    def bind(self, *args: Any, **kwargs: Any) -> Any:
        """Bind host buffers once and return a zero-overhead callable."""
        inner = self._inner
        if not args and self._checked_inputs:
            frozen = tuple(
                p for p in self._checked_inputs
                if p in kwargs and _is_read_only_arg(kwargs[p])
            )
            if frozen:
                cached = self._once_cache.get(frozen)
                if cached is None:
                    cached = inner.checking_once(*frozen)
                    self._once_cache[frozen] = cached
                inner = cached
        return inner.bind(*args, **kwargs)

    def checking_once(self, *names: str) -> _StageKernelHandle:
        """Return a handle view checking *names* once per live buffer."""
        return _StageKernelHandle(self._inner.checking_once(*names))

    def auto_checking_once(self) -> _StageKernelHandle:
        """Return a view memoizing value checks for read-only checked inputs."""
        return _StageKernelHandle(self._inner.auto_checking_once())

    def call_once(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the compiled stage handle directly without recording."""
        rec = getattr(_ncb._KEEPING, "record", None)
        if rec is not None and not rec.in_step:
            rec.do_not_keep()
        self._inner(*args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the stage handle, cooperating with active ``SolverCalls``."""
        keeping = getattr(_ncb._KEEPING, "calls", None)
        if keeping is None or args:
            self.call_once(*args, **kwargs)
        else:
            keeping._call(self, kwargs)

    def __getattr__(self, attr: str) -> Any:
        """Forward metadata attributes (``so_path``, ``compile_flags``, etc.)."""
        return getattr(self._inner, attr)

    def __repr__(self) -> str:
        """Return debug representation of the wrapped stage handle."""
        return repr(self._inner)


def _compile_stage_bundle(
    name: str, stages: Mapping[str, Schedule]
) -> dict[str, _StageKernelHandle]:
    """Compile *stages* in one ``cc`` invocation via :class:`loopty.StageBundle`."""
    caps = _ncb.probe_c_compiler()
    if caps is None:
        raise _ncb.NativeCUnavailableError(_ncb._NO_CC_MSG)
    with _ncb._with_volumential_cache_dir():
        compiled = StageBundle(
            stages, name=name, openmp=True, opt_level=3,
            native=True, explicit_cc=caps.compiler, cache=True,
        ).compile()
    return {k: _StageKernelHandle(compiled[k]) for k in compiled.names}


def _with_ftz_if_f32(sched: Schedule, dt: np.dtype[Any]) -> Schedule:
    """Enable scoped FTZ/DAZ on single-precision FP32 schedules."""
    return sched.with_ftz("on") if dt == np.dtype(np.float32) else sched


# }}}


# {{{ Pure-Loopty register-tiled AVX-512 orbit & parity GEMM kernels


_n_act_c, _n_src_c, _n_tgt_c, _n_pairs_c, _n_g_c, _n_tboxes_c = dims(
    "n_act_c n_src_c n_tgt_c n_pairs_c n_g_c n_tboxes_c"
)
_T_val_c = DType("T_val_c")


@kernel
def pde_orbit_pack_src_c(
    src_l2: Arr[Fin[_n_act_c], Fin[_n_src_c], _T_val_c],
    src_perm: Arr[Fin[_n_src_c], Fin[_n_src_c]],
    src_sgn: Arr[Fin[_n_src_c], _T_val_c],
    sbox_idx: Arr[Fin[_n_pairs_c], Fin[_n_act_c]],
    scale: Arr[Fin[_n_pairs_c], _T_val_c],
    x_packed: Arr[Fin[_n_pairs_c], Fin[_n_src_c], _T_val_c],
):
    """Gather, permute, and sign-scale source modes into contiguous panel."""
    for p in x_packed.dom:
        sc, sb = scale[p], sbox_idx[p]
        for m in x_packed.dom[p]:
            x_packed[p, m] = (sc * src_sgn[m]) * src_l2[sb, src_perm[m]]


@kernel
def pde_orbit_gemm_scatter_c(
    n_gh: Nat,
    x_packed: Arr[Fin[_n_g_c], Fin[tile_b], Fin[_n_src_c], _T_val_c],  # noqa: F821
    t_orb: Arr[Fin[_n_src_c], Fin[_n_tgt_c], _T_val_c],
    tgt_sgn: Arr[Fin[_n_tgt_c], _T_val_c],
    tbox_idx: Arr[Fin[_n_g_c], Fin[tile_b], Distinct[Fin[_n_tboxes_c]]],  # noqa: F821
    u_h: Arr[Fin[_n_tboxes_c], Fin[_n_tgt_c], _T_val_c],
    *,
    tile_b: Const[int] = 6,
    tile_h: Const[int] = 16,
):
    """Register-tiled AVX-512 orbit GEMM + sign-scaled target scatter."""
    for g in tbox_idx.dom:
        for gh in Fin[n_gh]:
            if gh * tile_h + tile_h <= _n_tgt_c:
                acc = scratch((tile_b, tile_h), dtype=_T_val_c)
                for bi0 in acc.dom:
                    for lh0 in acc.dom[bi0]:
                        acc[bi0, lh0] = 0.0
                for m in t_orb.dom:
                    for bi in acc.dom:
                        xv = x_packed[g, bi, m]
                        for lh in acc.dom[bi]:
                            acc[bi, lh] += xv * t_orb[m, gh * tile_h + lh]
                for bi_o in acc.dom:
                    tb_i = tbox_idx[g, bi_o]
                    for lh_o in acc.dom[bi_o]:
                        u_h[tb_i, gh * tile_h + lh_o] += (
                            tgt_sgn[gh * tile_h + lh_o] * acc[bi_o, lh_o]
                        )


@kernel
def pde_orbit_gemm_scatter_tail_c(
    n_h: Nat,
    h_offset: Nat,
    x_packed: Arr[Fin[_n_pairs_c], Fin[_n_src_c], _T_val_c],
    t_orb: Arr[Fin[_n_src_c], Fin[_n_tgt_c], _T_val_c],
    tgt_sgn: Arr[Fin[_n_tgt_c], _T_val_c],
    tbox_idx: Arr[Fin[_n_pairs_c], Distinct[Fin[_n_tboxes_c]]],
    u_h: Arr[Fin[_n_tboxes_c], Fin[_n_tgt_c], _T_val_c],
):
    """Remainder-column / remainder-row orbit GEMM + sign-scaled scatter."""
    for p in tbox_idx.dom:
        for h in Fin[n_h]:
            if h_offset >= 0 and h_offset + h < _n_tgt_c:
                u_h[tbox_idx[p], h_offset + h] += reduce_sum(
                    (x_packed[p, m] * t_orb[m, h_offset + h]) * tgt_sgn[h_offset + h]
                    for m in t_orb.dom
                )


#: L1 stack scratch buckets for fused parity-block GEMM input columns ``K_max``.
_PARITY_FUSED_K_BUCKETS: tuple[int, ...] = (64, 160, 320, 640)


def _select_parity_k_cap(k_max: int) -> int | None:
    """Return the smallest L1 scratch bucket covering *k_max*."""
    need = int(k_max)
    return next((c for c in _PARITY_FUSED_K_BUCKETS if need <= c), None)


(
    _n_x_pb, _n_in_pb, _n_b_pb, _n_g_pb, _n_blks_pb, _n_k_pb, _n_r_pb,
    _n_out_pb, _n_ob_pb, _n_z_pb, _n_bs_g_pb, _n_bs_b_pb,
) = dims(
    "n_x_pb n_in_pb n_b_pb n_g_pb n_blks_pb n_k_pb n_r_pb n_out_pb n_ob_pb "
    "n_z_pb n_bs_g_pb n_bs_b_pb"
)
_T_pb = DType("T_pb")


@kernel
def pde_parity_fused_gemm_c(
    n_gr: Nat,
    x: Arr[Fin[_n_x_pb], Fin[_n_in_pb], _T_pb],
    src_idx: Arr[Fin[_n_g_pb], Fin[tile_b], Fin[_n_x_pb]],  # noqa: F821
    dst_idx: Arr[Fin[_n_g_pb], Fin[tile_b], Distinct[Fin[_n_ob_pb]]],  # noqa: F821
    box_scale: Arr[Fin[_n_bs_g_pb], Fin[_n_bs_b_pb], _T_pb],
    out_scale: Arr[Fin[_n_out_pb], _T_pb],
    blk_col_idx: Arr[Fin[_n_blks_pb], Fin[_n_k_pb], Fin[_n_in_pb]],
    blk_mat_t: Arr[Fin[_n_blks_pb], Fin[_n_k_pb], Fin[_n_r_pb], _T_pb],
    blk_row_idx: Arr[Fin[_n_blks_pb], Fin[_n_r_pb], Fin[_n_out_pb]],
    blk_r_len: Arr[Fin[_n_blks_pb], Fin[_n_r_pb + 1]],
    out: Arr[Fin[_n_ob_pb], Fin[_n_out_pb], _T_pb],
    *,
    tile_b: Const[int] = 6,
    tile_r: Const[int] = 8,
    max_k: Const[int] = 64,
    scale_mode: Const[str] = "plain",
    accumulate: Const[bool] = False,
):
    """Unified L1-packed register-tiled parity-block GEMM + scatter."""
    for g in dst_idx.dom:
        if (
            _n_k_pb <= max_k and _n_bs_g_pb > 0 and _n_bs_b_pb > 0
            and _n_out_pb > 0
            and (
                scale_mode != "box_scale"
                or (_n_g_pb <= _n_bs_g_pb and tile_b <= _n_bs_b_pb)
            )
        ):
            x_blk = scratch((tile_b, max_k), dtype=_T_pb)
            z0 = let(0.0 * box_scale[0, 0] + 0.0 * out_scale[0])
            for blk in blk_mat_t.dom:
                for bi_l in dst_idx.dom[g]:
                    sb = src_idx[g, bi_l]
                    if scale_mode == "box_scale":
                        bs = let(box_scale[g, bi_l])
                        for k_l in blk_col_idx.dom[blk]:
                            x_blk[bi_l, k_l] = bs * x[sb, blk_col_idx[blk, k_l]]
                    else:
                        for k_l in blk_col_idx.dom[blk]:
                            x_blk[bi_l, k_l] = x[sb, blk_col_idx[blk, k_l]]
                r_lim = blk_r_len[blk]
                for gr in Fin[n_gr]:
                    if gr * tile_r + tile_r <= _n_r_pb:
                        acc = scratch((tile_b, tile_r), dtype=_T_pb)
                        for bi0 in acc.dom:
                            for lr0 in acc.dom[bi0]:
                                acc[bi0, lr0] = z0
                        for k in blk_mat_t.dom[blk]:
                            for bi in acc.dom:
                                xv = let(x_blk[bi, k])
                                for lr in acc.dom[bi]:
                                    acc[bi, lr] += xv * blk_mat_t[
                                        blk, k, gr * tile_r + lr
                                    ]
                        for bi_o in acc.dom:
                            db = dst_idx[g, bi_o]
                            for lr_o in acc.dom[bi_o]:
                                if gr * tile_r + lr_o < r_lim:
                                    rr = blk_row_idx[blk, gr * tile_r + lr_o]
                                    val = (
                                        out_scale[rr] * acc[bi_o, lr_o]
                                        if scale_mode == "out_scale"
                                        else acc[bi_o, lr_o]
                                    )
                                    if accumulate:
                                        out[db, rr] += val
                                    else:
                                        out[db, rr] = val


#: Specialized parity-block GEMM alias for per-box input scaling.
pde_parity_fused_gemm_box_scale_c = pde_parity_fused_gemm_c.specialize(
    scale_mode="box_scale", accumulate=False
)

#: Specialized parity-block GEMM alias for per-output-row scaling.
pde_parity_fused_gemm_out_scale_c = pde_parity_fused_gemm_c.specialize(
    scale_mode="out_scale"
)


@kernel
def pde_parity_zero_rows_c(
    dst_idx: Arr[Fin[_n_b_pb], Distinct[Fin[_n_ob_pb]]],
    zero_rows: Arr[Fin[_n_z_pb], Distinct[Fin[_n_out_pb]]],
    out: Arr[Fin[_n_ob_pb], Fin[_n_out_pb], _T_pb],
):
    """Zero structurally empty rows of a parity-blocked matrix on ``dst_idx``."""
    for b in dst_idx.dom:
        db = dst_idx[b]
        for z in zero_rows.dom:
            out[db, zero_rows[z]] = 0.0


_n_act_v, _n_pts_v, n_q = dims("n_act_v n_pts_v n_q")
_T_val_v = DType("T_val_v")


@kernel
def pde_verify_canonical_weights_by_box(
    n_q: Nat,
    src_w: Arr[Fin[_n_pts_v], _T_val_v],
    src_f: Arr[Fin[_n_pts_v], _T_val_v],
    box_gidx: Arr[Fin[_n_act_v], Fin[n_q], Fin[_n_pts_v]],
    inv_w_unit: Arr[Fin[n_q], Real],
    inv_box_vol: Arr[Fin[_n_act_v], Real],
    diff_max: Arr[Fin[_n_act_v], Real],
    diff_sum: Arr[Fin[_n_act_v], Real],
    ref_max: Arr[Fin[_n_act_v], Real],
):
    """Compare unweighted ``src_w`` with ``src_f`` box by box (sum catches NaN)."""
    for b in diff_max.dom:
        if n_q > 0:
            diff_max[b] = reduce_max(
                abs(
                    src_w[box_gidx[b, t]] * (inv_box_vol[b] * inv_w_unit[t])
                    - src_f[box_gidx[b, t]]
                )
                for t in Fin[n_q]
            )
            diff_sum[b] = reduce_sum(
                abs(
                    src_w[box_gidx[b, t]] * (inv_box_vol[b] * inv_w_unit[t])
                    - src_f[box_gidx[b, t]]
                )
                for t in Fin[n_q]
            )
            ref_max[b] = reduce_max(abs(src_f[box_gidx[b, t]]) for t in Fin[n_q])


@lru_cache(maxsize=16)
def _unit_box_scale(val_dt_str: str) -> np.ndarray:
    """Return read-only ``(1, 1)`` unit array when ``box_scale`` is inactive."""
    arr = np.ones((1, 1), dtype=np.dtype(val_dt_str))
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=32)
def _unit_out_scale(val_dt_str: str, n_out: int) -> np.ndarray:
    """Return read-only ``(n_out,)`` unit array when ``out_scale`` is inactive."""
    arr = np.ones((max(int(n_out), 1),), dtype=np.dtype(val_dt_str))
    arr.setflags(write=False)
    return arr


def _build_parity_sign_lut(par: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    """Precompute ``(8, n)`` reflection sign table ``(-1)**popcount(bc & par)``."""
    bc = np.arange(8, dtype=np.uint8)[:, None]
    bits = bc & (par[None, :] & np.uint8(7))
    odd = (bits ^ (bits >> np.uint8(1)) ^ (bits >> np.uint8(2))) & np.uint8(1)
    return np.ascontiguousarray(np.where(odd == 0, 1.0, -1.0), dtype=dtype)


# }}}


# {{{ Single-cc StageBundles


def _par_sched(k: Any, axis: Any) -> Schedule:
    """Build a host-ISA parallel Native-C schedule on *axis*."""
    return Schedule(k, target="c").parallel(axis).with_host_isa()


def _mixed_parity_oct_stages(
    v_dt: np.dtype[Any], o_dt: np.dtype[Any]
) -> dict[str, Schedule]:
    """Build ``parity_matvec`` & ``octant_butterfly`` schedules for ``v_dt/o_dt``."""
    out: dict[str, Schedule] = {}
    k_bs = _pk.pde_parity_matvec_box_scale.specialize(T_val=v_dt, T_out=o_dt)
    out["parity_matvec_box_scale_False"] = _par_sched(k_bs, k_bs.b)
    for acc in (False, True):
        for prefix, base_k in (
            ("parity_matvec_plain", _pk.pde_parity_matvec),
            ("parity_matvec_out_scale", _pk.pde_parity_matvec_out_scale),
            ("octant_butterfly", _pk.pde_octant_butterfly_scatter),
        ):
            k = base_k.specialize(T_val=v_dt, T_out=o_dt, accumulate=acc)
            out[f"{prefix}_{acc}"] = _par_sched(k, k.b)
    return out


@lru_cache(maxsize=8)
def _pde_core_bundle(val_dt_str: str) -> dict[str, _StageKernelHandle]:
    """Compile all core ``pde_conforming`` stages for one dtype in 1 ``cc`` call."""
    dt = np.dtype(val_dt_str)
    is_cplx = _is_complex(dt)
    tb = 8 if dt == np.dtype(np.float32) else 6
    k_pack = pde_orbit_pack_src_c.specialize(T_val_c=dt)
    k_gemm = pde_orbit_gemm_scatter_c.specialize(T_val_c=dt, tile_b=tb, tile_h=16)
    s_gemm = Schedule(k_gemm, target="c").parallel(k_gemm.g)
    if not is_cplx:
        s_gemm = s_gemm.unroll(k_gemm.bi).simd(k_gemm.lh)

    def _exp_s(base_k: Any, par_ax: str) -> Schedule:
        k = base_k.specialize(T_val=dt)
        ax = getattr(k, par_ax)
        s = Schedule(k, target="c").expand_reduction(k.u_H).parallel(ax)
        return _with_ftz_if_f32((s if is_cplx else s.simd(k.h)).with_host_isa(), dt)

    k_tail = pde_orbit_gemm_scatter_tail_c.specialize(T_val_c=dt)
    k_disp = _pk.pde_box_disp_mass.specialize(T_val=dt)
    k_add = _pk.pde_compressed_list1_add_disp.specialize(T_val=dt)
    k_ext = _pk.pde_extract_modes.specialize(T_val=dt)
    k_ext_bs = _pk.pde_extract_modes_box_scale.specialize(T_val=dt)
    stages: dict[str, Schedule] = {
        **_mixed_parity_oct_stages(dt, dt),
        "orbit_pack_src": _par_sched(k_pack, k_pack.x_packed.p),
        f"orbit_gemm_{tb}_16": _with_ftz_if_f32(s_gemm.with_host_isa(), dt),
        "orbit_gemm_tail": _with_ftz_if_f32(_par_sched(k_tail, k_tail.p), dt),
        "compressed_list1_csr": _exp_s(_pk.pde_compressed_list1_csr, "ti"),
        "stream_case_list1": _exp_s(_pk.pde_stream_case_list1, "b"),
        "box_disp_mass": _par_sched(k_disp, k_disp.b),
        "add_disp": _par_sched(k_add, k_add.ti),
        "extract_modes_False": _par_sched(k_ext, k_ext.out.b),
        "extract_modes_True": _par_sched(k_ext_bs, k_ext_bs.out.b),
    }
    if not is_cplx:
        k_zr = pde_parity_zero_rows_c.specialize(T_pb=dt)
        k_vw = pde_verify_canonical_weights_by_box.specialize(T_val_v=dt)
        stages["parity_zero_rows"] = _par_sched(k_zr, k_zr.b)
        stages["verify_weights"] = _par_sched(k_vw, k_vw.b)
    if dt == np.dtype(np.float32):
        kf = _pk.pde_unpack_fp16_col_scaled
        stages["unpack_fp16_col_scaled"] = (
            Schedule(kf, target="c").parallel(kf.m).simd(kf.h).with_host_isa()
        )
    return _compile_stage_bundle(f"pde_core_{dt.name}", stages)


@lru_cache(maxsize=16)
def _pde_parity_fused_bundle(
    val_dt_str: str, tile_b: int, tile_r: int, max_k: int
) -> dict[str, _StageKernelHandle]:
    """Compile all 5 parity-block fused GEMM modes in 1 ``cc`` invocation."""
    dt, tb, tr, mk = np.dtype(val_dt_str), int(tile_b), int(tile_r), int(max_k)
    kw = {"T_pb": dt, "tile_b": tb, "tile_r": tr, "max_k": mk}

    def _fused_s(k: Any) -> Schedule:
        s = Schedule(k, target="c").parallel(k.g).unroll(k.bi).simd(k.lr)
        return _with_ftz_if_f32(s.with_host_isa(), dt)

    k_bs = pde_parity_fused_gemm_box_scale_c.specialize(**kw)
    stages: dict[str, Schedule] = {"box_scale_False": _fused_s(k_bs)}
    for acc in (False, True):
        stages[f"plain_{acc}"] = _fused_s(
            pde_parity_fused_gemm_c.specialize(**kw, accumulate=acc)
        )
        stages[f"out_scale_{acc}"] = _fused_s(
            pde_parity_fused_gemm_out_scale_c.specialize(**kw, accumulate=acc)
        )
    bname = f"pde_parity_fused_{dt.name}_{tb}_{tr}_{mk}"
    return _compile_stage_bundle(bname, stages)


@lru_cache(maxsize=16)
def _pde_svd_bundle(val_dt_str: str, tile_b: int) -> dict[str, _StageKernelHandle]:
    """Compile case-streamed & orbit SVD List-1 stages in 1 ``cc`` call."""
    dt, tb = np.dtype(val_dt_str), int(tile_b)
    stages = {
        key: _with_ftz_if_f32(_par_sched(k, k.g), dt)
        for key, base_k in (
            ("list1_svd_project", _pk.pde_list1_svd_project),
            ("list1_svd_reconstruct", _pk.pde_list1_svd_reconstruct),
            ("orbit_svd_project", _pk.pde_orbit_list1_svd_project),
            ("orbit_svd_reconstruct", _pk.pde_orbit_list1_svd_reconstruct),
        )
        for k in (base_k.specialize(T_val=dt, tile_b=tb),)
    }
    return _compile_stage_bundle(f"pde_svd_{dt.name}_{tb}", stages)


def _orbit_svd_knls(
    val_dt_str: str, tile_b: int
) -> tuple[_StageKernelHandle, _StageKernelHandle]:
    """Return bundled orbit SVD project/reconstruct kernel handles."""
    b = _pde_svd_bundle(val_dt_str, tile_b)
    return b["orbit_svd_project"], b["orbit_svd_reconstruct"]


@lru_cache(maxsize=16)
def _pde_mixed_dtype_bundle(
    val_dt_str: str, out_dt_str: str
) -> dict[str, _StageKernelHandle]:
    """Compile mixed-dtype parity-matvec & octant-butterfly stages in 1 ``cc``."""
    v_dt, o_dt = np.dtype(val_dt_str), np.dtype(out_dt_str)
    return _compile_stage_bundle(
        f"pde_mixed_{v_dt.name}_{o_dt.name}", _mixed_parity_oct_stages(v_dt, o_dt)
    )


def _unpack_fp16_col_scaled_knl() -> _StageKernelHandle:
    """Return bundled FP16 per-column unpack kernel handle."""
    return _pde_core_bundle(np.dtype(np.float32).str)["unpack_fp16_col_scaled"]


# }}}


# {{{ Host-resident mirrors for static orbit tables & parity matrices


@dataclass(frozen=True)
class _ParityFusedPackHost:
    """Fused padded multi-block packing of a parity-blocked CSR matrix."""

    blk_col_idx: np.ndarray
    blk_mat_t: np.ndarray
    blk_row_idx: np.ndarray
    blk_r_len: np.ndarray
    n_gr: int
    tile_r: int
    k_cap: int


@dataclass(frozen=True)
class _ParityMatHost:
    """Host NumPy mirror of :class:`_ParitySparseMatrixDev`."""

    n_out: int
    n_in: int
    mat_vals: np.ndarray
    row_starts: np.ndarray
    col_idx: np.ndarray
    fused_pack: _ParityFusedPackHost | None = None
    zero_rows: np.ndarray | None = None


def _extract_parity_fused_pack(
    n_out: int, n_in: int, mat_vals: np.ndarray,
    row_starts: np.ndarray, col_idx: np.ndarray,
) -> tuple[_ParityFusedPackHost | None, np.ndarray | None]:
    """Decompose a real CSR parity matrix into one padded fused GEMM tensor."""
    val_dt, n_nnz = np.dtype(mat_vals.dtype), int(mat_vals.size)
    if (
        val_dt not in (np.dtype(np.float32), np.dtype(np.float64))
        or n_nnz < 512 or n_out <= 0 or n_in <= 0
    ):
        return None, None
    parent = list(range(n_out + n_in))

    def find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    zero_rows_list, active_rows, used_cols = [], [], set()
    for r in range(n_out):
        p0, p1 = int(row_starts[r]), int(row_starts[r + 1])
        if p0 == p1:
            zero_rows_list.append(r)
            continue
        active_rows.append(r)
        rr = find(r)
        for p in range(p0, p1):
            c = int(col_idx[p])
            used_cols.add(c)
            rc = find(n_out + c)
            if rc != rr:
                parent[rc] = rr
    if not active_rows:
        return None, None
    comp_rows: dict[int, list[int]] = {}
    comp_cols: dict[int, list[int]] = {}
    for r in active_rows:
        comp_rows.setdefault(find(r), []).append(r)
    for c in sorted(used_cols):
        comp_cols.setdefault(find(n_out + c), []).append(c)
    roots = [rt for rt in sorted(comp_rows) if comp_rows[rt] and comp_cols.get(rt)]
    if not roots:
        return None, None
    tile_r = 16 if val_dt == np.dtype(np.float32) else 8
    k_max = max(len(comp_cols[rt]) for rt in roots)
    r_max = max(len(comp_rows[rt]) for rt in roots)
    k_cap = _select_parity_k_cap(k_max)
    if k_cap is None:
        return None, None
    n_gr = (r_max + tile_r - 1) // tile_r
    r_pad = n_gr * tile_r
    if len(roots) * k_max * r_pad > int(3.0 * n_nnz):
        return None, None
    blk_col_idx = np.zeros((len(roots), k_max), dtype=np.int32)
    blk_mat_t = np.zeros((len(roots), k_max, r_pad), dtype=val_dt)
    blk_row_idx = np.zeros((len(roots), r_pad), dtype=np.int32)
    blk_r_len = np.zeros((len(roots),), dtype=np.int32)
    for bi_b, rt in enumerate(roots):
        rows_g, cols_g = comp_rows[rt], comp_cols[rt]
        blk_r_len[bi_b] = len(rows_g)
        blk_col_idx[bi_b, : len(cols_g)] = cols_g
        blk_row_idx[bi_b, : len(rows_g)] = rows_g
        col_pos = {c: idx for idx, c in enumerate(cols_g)}
        for lr, r in enumerate(rows_g):
            for p in range(int(row_starts[r]), int(row_starts[r + 1])):
                blk_mat_t[bi_b, col_pos[int(col_idx[p])], lr] = mat_vals[p]
    pack = _ParityFusedPackHost(
        np.ascontiguousarray(blk_col_idx, dtype=np.int32),
        np.ascontiguousarray(blk_mat_t, dtype=val_dt),
        np.ascontiguousarray(blk_row_idx, dtype=np.int32),
        np.ascontiguousarray(blk_r_len, dtype=np.int32),
        n_gr, tile_r, k_cap,
    )
    zr = np.asarray(zero_rows_list, dtype=np.int32) if zero_rows_list else None
    return pack, zr


def _mirror_parity_mat(queue: Any, pmat: Any) -> _ParityMatHost:
    """Mirror a device parity-blocked CSR matrix to host NumPy with fused blocks."""

    def _build() -> _ParityMatHost:
        n_out, n_in = int(pmat.n_out), int(pmat.n_in)
        mv = _to_host(queue, pmat.mat_vals_dev)
        rs = _to_host(queue, pmat.row_starts_dev, np.int32)
        ci = _to_host(queue, pmat.col_idx_dev, np.int32)
        fp, zr = _extract_parity_fused_pack(n_out, n_in, mv, rs, ci)
        return _ParityMatHost(n_out, n_in, mv, rs, ci, fp, zr)

    return _cached_host_mirror(pmat, _build)


@dataclass(frozen=True)
class _OrbitCSRGroupHost:
    """Host NumPy mirror of :class:`PDEList1OrbitCSRGroup`."""

    tgt_transform_id: int
    perm_idx: int
    n_pairs: int
    csr_starts: np.ndarray
    pair_sbox: np.ndarray
    pair_oid: np.ndarray
    pair_bcode: np.ndarray
    pair_scale: np.ndarray


@dataclass(frozen=True)
class _StepArraysHost:
    """Common pair-index arrays mirrored for orbit and streamed List-1 steps."""

    n_pairs: int
    tbox_idx: np.ndarray
    sbox_idx: np.ndarray
    scale: np.ndarray
    tiled_tbox_idx: np.ndarray | None
    tiled_sbox_idx: np.ndarray | None
    tiled_scale: np.ndarray | None


@dataclass(frozen=True)
class _OrbitStepHost(_StepArraysHost):
    """Host NumPy mirror of :class:`PDEList1OrbitStep`."""

    orbit_id: int = 0
    b_code: Any = 0
    perm_idx: int = 0


@dataclass(frozen=True)
class _StreamStepHost(_StepArraysHost):
    """Host NumPy mirror of :class:`PDEList1StreamStep`."""

    case_id: int = 0


def _mirror_dict_opt(
    queue: Any, src: dict[Any, Any] | None, dtype: Any = None
) -> dict[int, np.ndarray] | None:
    """Mirror optional ``{int: array}`` mapping to C-contiguous host arrays."""
    if src is None:
        return None
    return {int(k): _to_host(queue, v, dtype) for k, v in src.items()}


def _mirror_step_arrays(queue: Any, s: Any) -> tuple[Any, ...]:
    """Mirror common ``(n_pairs, tbox, sbox, scale, tiled_*)`` step fields."""
    return (
        int(s.n_pairs),
        _to_host(queue, s.tbox_idx_dev, np.int32),
        _to_host(queue, s.sbox_idx_dev, np.int32),
        _to_host(queue, s.scale_dev),
        _to_host_opt(queue, s.tiled_tbox_idx_dev, np.int32),
        _to_host_opt(queue, s.tiled_sbox_idx_dev, np.int32),
        _to_host_opt(queue, s.tiled_scale_dev),
    )


class _OrbitTablesHostMirror:
    """Cached host NumPy mirror of static canonical orbit tables."""

    def __init__(self, queue: Any, orbit_tables: Any) -> None:
        """Copy canonical orbit tables and reflection parity arrays to host."""
        self.src_par = _to_host(queue, orbit_tables.src_mode_parity_dev, np.uint8)
        self.tgt_par = _to_host(queue, orbit_tables.tgt_mode_parity_dev, np.uint8)
        sg = _to_host(queue, orbit_tables.src_perm_gather_dev, np.int32)
        self.src_perm_rows = tuple(
            np.ascontiguousarray(sg[i], dtype=np.int32) for i in range(sg.shape[0])
        )
        self.uses_svd = bool(orbit_tables.uses_svd)
        self.uses_fp16 = bool(orbit_tables.uses_fp16)
        self.T_orbits_packed = _to_host_opt(
            queue, getattr(orbit_tables, "T_orbits_packed_dev", None)
        )
        self.T_orbits = _mirror_dict_opt(queue, orbit_tables.T_orbits_dev)
        self.fp16_bits = _mirror_dict_opt(
            queue, orbit_tables.T_orbits_fp16_bits_dev, np.uint16
        )
        self.fp16_scales = _mirror_dict_opt(
            queue, orbit_tables.T_orbits_fp16_scales_dev, np.float32
        )
        self.svd_ranks: dict[int, int] = dict(orbit_tables.svd_orbit_ranks or {})
        raw_svd = orbit_tables.svd_orbits_dev
        self.svd_orbs: dict[int, tuple[np.ndarray, np.ndarray]] | None = (
            None
            if raw_svd is None
            else {
                int(oid): (_to_host(queue, uv[0]), _to_host(queue, uv[1]))
                for oid, uv in raw_svd.items()
            }
        )
        raw_tp = orbit_tables.tgt_perm_mats_dev
        items = raw_tp.items() if isinstance(raw_tp, dict) else enumerate(raw_tp)
        self.tgt_perm_mats: dict[int, _ParityMatHost | None] = {
            int(tf): (None if pm is None else _mirror_parity_mat(queue, pm))
            for tf, pm in items
        }
        self._sign_luts: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def get_sign_luts(self, dtype: np.dtype[Any]) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(src_sgn_lut, tgt_sgn_lut)`` of shape ``(8, n)``."""
        dt = np.dtype(dtype)
        luts = self._sign_luts.get(dt.str)
        if luts is None:
            luts = (
                _build_parity_sign_lut(self.src_par, dt),
                _build_parity_sign_lut(self.tgt_par, dt),
            )
            self._sign_luts[dt.str] = luts
        return luts


class _OrbitPlanHostMirror:
    """Cached host NumPy mirror of static :class:`PDEList1OrbitPlan`."""

    def __init__(self, queue: Any, orbit_plan: Any) -> None:
        """Copy static orbit plan CSR groups and GEMM steps to host NumPy."""
        self.n_tboxes = int(orbit_plan.n_tboxes)
        self.tile_b = int(orbit_plan.tile_b)
        self.pad_rows = int(orbit_plan.pad_rows)
        self.box_range = np.arange(self.n_tboxes, dtype=np.int32)
        self.scratch = _ncb.HostScratchPool()
        self.csr_groups = tuple(
            _OrbitCSRGroupHost(
                int(g.tgt_transform_id), int(g.perm_idx), int(g.n_pairs),
                _to_host(queue, g.csr_starts_dev, np.int32),
                _to_host(queue, g.pair_sbox_dev, np.int32),
                _to_host(queue, g.pair_oid_dev, np.int32),
                _to_host(queue, g.pair_bcode_dev, np.uint8),
                _to_host(queue, g.pair_scale_dev),
            )
            for g in orbit_plan.csr_groups
        )
        self.steps_by_tgt_tf = tuple(
            (
                int(tf_id),
                tuple(
                    _OrbitStepHost(
                        *_mirror_step_arrays(queue, s),
                        orbit_id=int(s.orbit_id), b_code=np.uint8(s.b_code),
                        perm_idx=int(s.perm_idx),
                    )
                    for s in steps
                ),
            )
            for tf_id, steps in orbit_plan.steps_by_tgt_tf
        )
        if not self.steps_by_tgt_tf and self.csr_groups:
            self.steps_by_tgt_tf = _build_gemm_steps_from_csr_groups(self.csr_groups)


def _build_gemm_steps_from_csr_groups(
    csr_groups: tuple[_OrbitCSRGroupHost, ...],
) -> tuple[tuple[int, tuple[_OrbitStepHost, ...]], ...]:
    """Group CSR orbit pairs into conflict-free ``(oid, b_code)`` GEMM steps."""
    by_tf: dict[int, list[_OrbitStepHost]] = {}
    for grp in csr_groups:
        if grp.n_pairs <= 0:
            continue
        counts = np.diff(grp.csr_starts)
        tboxes = np.repeat(np.arange(counts.size, dtype=np.int32), counts)
        sboxes = grp.pair_sbox[: grp.n_pairs]
        oids = grp.pair_oid[: grp.n_pairs]
        bcodes = (grp.pair_bcode[: grp.n_pairs] & np.uint8(7)).astype(np.uint8)
        scales = grp.pair_scale[: grp.n_pairs]
        keys = (oids.astype(np.int64) << 3) | bcodes.astype(np.int64)
        order = np.lexsort((tboxes, keys))
        keys_s, tb_s = keys[order], tboxes[order]
        sb_s, sc_s = sboxes[order], scales[order]
        starts = np.flatnonzero(np.r_[True, keys_s[1:] != keys_s[:-1]])
        ends = np.r_[starts[1:], int(keys_s.size)]
        steps_list = by_tf.setdefault(grp.tgt_transform_id, [])
        for r0, r1 in zip(starts, ends, strict=True):
            kv = int(keys_s[r0])
            oid_v, bc_v = kv >> 3, np.uint8(kv & 7)
            tb_r, sb_r, sc_r = tb_s[r0:r1], sb_s[r0:r1], sc_s[r0:r1]
            is_new = np.r_[True, tb_r[1:] != tb_r[:-1]]
            idx_a = np.arange(int(tb_r.size), dtype=np.int32)
            waves = idx_a - np.maximum.accumulate(np.where(is_new, idx_a, 0))
            n_w = int(waves.max()) + 1
            parts = (
                ((tb_r, sb_r, sc_r),)
                if n_w == 1
                else tuple(
                    (tb_r[waves == w], sb_r[waves == w], sc_r[waves == w])
                    for w in range(n_w)
                )
            )
            for tb_w, sb_w, sc_w in parts:
                steps_list.append(
                    _OrbitStepHost(
                        int(tb_w.size),
                        np.ascontiguousarray(tb_w, dtype=np.int32),
                        np.ascontiguousarray(sb_w, dtype=np.int32),
                        np.ascontiguousarray(sc_w), None, None, None,
                        orbit_id=oid_v, b_code=bc_v, perm_idx=grp.perm_idx,
                    )
                )
    return tuple((tf_id, tuple(st_list)) for tf_id, st_list in by_tf.items())


def _get_orbit_tables_host(queue: Any, orbit_tables: Any) -> _OrbitTablesHostMirror:
    """Return cached host mirror for *orbit_tables*."""
    return _cached_host_mirror(
        orbit_tables, lambda: _OrbitTablesHostMirror(queue, orbit_tables)
    )


def _get_orbit_plan_host(queue: Any, orbit_plan: Any) -> _OrbitPlanHostMirror:
    """Return cached host mirror for *orbit_plan*."""
    return _cached_host_mirror(
        orbit_plan, lambda: _OrbitPlanHostMirror(queue, orbit_plan)
    )


# }}}


# {{{ Public Native-C operators for pde_conforming


def run_extract_modes_native_c(
    x: np.ndarray, mode_idx: np.ndarray, out: np.ndarray, *,
    box_scale: np.ndarray | None = None,
) -> np.ndarray:
    """Execute ``pde_extract_modes[_box_scale]`` on host NumPy arrays in Native-C."""
    if out.size == 0:
        return out
    dt = np.dtype(out.dtype)
    x_arr = np.ascontiguousarray(x, dtype=dt)
    kw: dict[str, Any] = {
        "n_q": int(x_arr.shape[1]), "n_modes": int(out.shape[1]), "x": x_arr,
        "mode_idx": np.ascontiguousarray(mode_idx, dtype=np.int32), "out": out,
    }
    if box_scale is not None:
        kw["box_scale"] = np.ascontiguousarray(box_scale, dtype=dt)
    _pde_core_bundle(dt.str)[f"extract_modes_{box_scale is not None}"](**kw)
    return out


def run_verify_canonical_weights_native_c(
    src_w: np.ndarray, src_f: np.ndarray, box_gidx: np.ndarray,
    inv_w_unit: np.ndarray, inv_box_vol: np.ndarray,
) -> tuple[float, float]:
    """Compute ``(max_abs_diff, max_abs_ref)`` for canonical weights on host."""
    if box_gidx.size == 0:
        return 0.0, 0.0
    if (
        src_w.dtype == src_f.dtype and src_w.dtype.kind == "f"
        and src_w.flags.c_contiguous and src_f.flags.c_contiguous
    ):
        found = _ncb.temporary_for(
            "weights check", src_w, (3, int(box_gidx.shape[0])), np.float64
        )
        _pde_core_bundle(src_w.dtype.str)["verify_weights"](
            n_q=int(box_gidx.shape[1]), src_w=src_w, src_f=src_f,
            box_gidx=box_gidx, inv_w_unit=inv_w_unit, inv_box_vol=inv_box_vol,
            diff_max=found[0], diff_sum=found[1], ref_max=found[2],
        )
        diff_max, diff_sum, ref_max = (float(x) for x in found.max(axis=1))
        return (math.nan if math.isnan(diff_sum) else diff_max), ref_max
    w_leaf, f_leaf = np.asarray(src_w)[box_gidx], np.asarray(src_f)[box_gidx]
    unw = w_leaf * (inv_box_vol[:, None] * inv_w_unit[None, :])
    return float(np.max(np.abs(unw - f_leaf))), float(np.max(np.abs(f_leaf)))


def run_parity_matvec_native_c(
    x: np.ndarray, pmat: Any, out: np.ndarray, *,
    src_idx: np.ndarray, dst_idx: np.ndarray,
    box_scale: np.ndarray | None = None, out_scale: np.ndarray | None = None,
    accumulate: bool = False, queue: Any = None,
) -> np.ndarray:
    """Execute ``pde_parity_matvec*`` directly on host NumPy arrays in Native-C."""
    pm = (
        pmat if isinstance(pmat, _ParityMatHost) else _mirror_parity_mat(queue, pmat)
    )
    if src_idx.size == 0 or out.size == 0:
        return out
    x_arr = np.ascontiguousarray(x)
    s_idx = np.ascontiguousarray(src_idx, dtype=np.int32)
    d_idx = np.ascontiguousarray(dst_idx, dtype=np.int32)
    val_dt, out_dt = np.dtype(pm.mat_vals.dtype), np.dtype(out.dtype)
    n_boxes, tile_b = int(s_idx.size), 6
    mode = (
        "box_scale"
        if box_scale is not None
        else ("out_scale" if out_scale is not None else "plain")
    )
    eff_acc = False if mode == "box_scale" else bool(accumulate)

    fp = pm.fused_pack
    if (
        fp is not None and n_boxes >= tile_b and val_dt == out_dt
        and np.dtype(x_arr.dtype) == val_dt
        and val_dt in (np.dtype(np.float32), np.dtype(np.float64))
    ):
        n_g, n_main = n_boxes // tile_b, (n_boxes // tile_b) * tile_b
        if pm.zero_rows is not None and not eff_acc:
            _pde_core_bundle(val_dt.str)["parity_zero_rows"](
                dst_idx=d_idx[:n_main], zero_rows=pm.zero_rows, out=out
            )
        bs_arg = (
            np.ascontiguousarray(box_scale, dtype=val_dt)[:n_main].reshape(
                n_g, tile_b
            )
            if mode == "box_scale" and box_scale is not None
            else _unit_box_scale(val_dt.str)
        )
        os_arg = (
            np.ascontiguousarray(out_scale, dtype=val_dt)
            if mode == "out_scale" and out_scale is not None
            else _unit_out_scale(val_dt.str, int(out.shape[1]))
        )
        _pde_parity_fused_bundle(val_dt.str, tile_b, fp.tile_r, fp.k_cap)[
            f"{mode}_{eff_acc}"
        ](
            n_gr=fp.n_gr, x=x_arr,
            src_idx=s_idx[:n_main].reshape(n_g, tile_b),
            dst_idx=d_idx[:n_main].reshape(n_g, tile_b),
            box_scale=bs_arg, out_scale=os_arg, blk_col_idx=fp.blk_col_idx,
            blk_mat_t=fp.blk_mat_t, blk_row_idx=fp.blk_row_idx,
            blk_r_len=fp.blk_r_len, out=out,
        )
        if n_main == n_boxes:
            return out
        s_idx, d_idx = s_idx[n_main:], d_idx[n_main:]
        if box_scale is not None:
            box_scale = np.ascontiguousarray(box_scale, dtype=val_dt)[n_main:]

    kw: dict[str, Any] = {
        "n_in": int(x_arr.shape[1]), "n_out": int(out.shape[1]), "x": x_arr,
        "mat_vals": Rows(pm.mat_vals, offsets=pm.row_starts),
        "col_idx": Rows(pm.col_idx, offsets=pm.row_starts),
        "src_idx": s_idx, "dst_idx": d_idx, "out": out,
    }
    if mode == "box_scale":
        assert box_scale is not None
        kw["box_scale"] = np.ascontiguousarray(box_scale, dtype=val_dt)
    elif mode == "out_scale":
        assert out_scale is not None
        kw["out_scale"] = np.ascontiguousarray(out_scale, dtype=val_dt)
    bundle = (
        _pde_core_bundle(val_dt.str)
        if val_dt == out_dt
        else _pde_mixed_dtype_bundle(val_dt.str, out_dt.str)
    )
    bundle[f"parity_matvec_{mode}_{eff_acc}"](**kw)
    return out


def run_octant_butterfly_scatter_native_c(
    y_oct: np.ndarray, node_oct_idx: np.ndarray, node_par_signs: np.ndarray,
    tgt_gidx: np.ndarray, pot: np.ndarray, *, accumulate: bool = False,
) -> np.ndarray:
    """Execute ``pde_octant_butterfly_scatter`` on host NumPy arrays in Native-C."""
    if y_oct.size == 0 or pot.size == 0:
        return pot
    y_arr = np.ascontiguousarray(y_oct)
    n_par = int(node_par_signs.shape[1])
    n_oct = int(y_arr.shape[1] // n_par) if y_arr.ndim == 2 else int(y_arr.shape[2])
    y_3d = y_arr.reshape(int(y_arr.shape[0]), n_par, n_oct)
    v_str, o_str = np.dtype(y_3d.dtype).str, np.dtype(pot.dtype).str
    bundle = (
        _pde_core_bundle(v_str)
        if v_str == o_str
        else _pde_mixed_dtype_bundle(v_str, o_str)
    )
    bundle[f"octant_butterfly_{bool(accumulate)}"](
        n_q=int(node_oct_idx.size), n_par=n_par, n_oct=n_oct, y_oct=y_3d,
        node_oct_idx=np.ascontiguousarray(node_oct_idx, dtype=np.int32),
        node_par_signs=np.ascontiguousarray(node_par_signs, dtype=y_3d.dtype),
        tgt_gidx=_pk._compact_index_array(tgt_gidx), pot=pot,
    )
    return pot


def run_box_disp_mass_native_c(
    src_act: np.ndarray, disp_w_src: np.ndarray,
    box_scale: np.ndarray, out: np.ndarray,
) -> np.ndarray:
    """Execute ``pde_box_disp_mass`` on host NumPy arrays in Native-C."""
    if out.size == 0:
        return out
    _pde_core_bundle(np.dtype(out.dtype).str)["box_disp_mass"](
        n_src=int(src_act.shape[1]),
        src_act=np.ascontiguousarray(src_act, dtype=out.dtype),
        disp_w_src=np.ascontiguousarray(disp_w_src, dtype=out.dtype),
        box_scale=np.ascontiguousarray(box_scale, dtype=out.dtype),
        out=out,
    )
    return out


def _maybe_add_disp_mass_native_c(
    u_h: np.ndarray, n_tboxes: int, box_disp_mass: np.ndarray | None,
    csr_starts: np.ndarray | None, pair_sbox: np.ndarray | None, n_pairs: int,
) -> None:
    """Add constant displacement-mass contribution to mode-0 output column."""
    if box_disp_mass is None or n_pairs <= 0:
        return
    assert csr_starts is not None and pair_sbox is not None
    col0 = _ncb.packed(u_h[:n_tboxes, 0])
    _pde_core_bundle(np.dtype(u_h.dtype).str)["add_disp"](
        pair_sbox=Rows(
            np.ascontiguousarray(pair_sbox[:n_pairs], dtype=np.int32),
            offsets=_pk._compact_index_array(csr_starts),
        ),
        box_disp_mass=np.ascontiguousarray(box_disp_mass, dtype=u_h.dtype),
        u_H_col0=col0,
    )
    u_h[:n_tboxes, 0] = col0


def _reshape_svd_step_indices(
    step: Any, svd_tb: int, val_dt: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return ``(tbox_s, sbox_s, scale_s, is_tiled)`` shaped ``(n_g, svd_tb)``."""
    if svd_tb > 1 and step.tiled_tbox_idx is not None:
        assert step.tiled_sbox_idx is not None and step.tiled_scale is not None
        tb_s = step.tiled_tbox_idx.reshape(-1, svd_tb)
        sb_s = step.tiled_sbox_idx.reshape(-1, svd_tb)
        sc_s = step.tiled_scale.reshape(-1, svd_tb)
        tiled = True
    else:
        tb_s = step.tbox_idx.reshape(step.n_pairs, 1)
        sb_s = step.sbox_idx.reshape(step.n_pairs, 1)
        sc_s = step.scale.reshape(step.n_pairs, 1)
        tiled = False
    if np.dtype(sc_s.dtype) != val_dt:
        sc_s = np.ascontiguousarray(sc_s, dtype=val_dt)
    return tb_s, sb_s, sc_s, tiled


def _prepare_svd_workspace(
    steps: Any, ranks: Mapping[int, int], n_tboxes: int, tile_b: int,
    pad_rows: int, u_h_rows: int, val_dt: np.dtype[Any],
    scratch_pool: _ncb.HostScratchPool, *, kind: str,
) -> tuple[int, Any, Any, np.ndarray]:
    """Allocate SVD scratch and fetch bundled project/reconstruct kernels."""
    use_tiled = (
        tile_b > 1
        and u_h_rows >= n_tboxes + pad_rows
        and all(s.tiled_tbox_idx is not None for s in steps)
    )
    svd_tb = tile_b if use_tiled else 1
    if kind == "orbit":
        proj, recon = _orbit_svd_knls(val_dt.str, svd_tb)
    else:
        svd_b = _pde_svd_bundle(val_dt.str, svd_tb)
        proj, recon = svd_b["list1_svd_project"], svd_b["list1_svd_reconstruct"]
    max_r = max(
        int(ranks[getattr(s, "orbit_id", getattr(s, "case_id", 0))]) for s in steps
    )
    max_rows = max(
        int(s.tiled_tbox_idx.size)
        if (svd_tb > 1 and s.tiled_tbox_idx is not None)
        else int(s.n_pairs)
        for s in steps
    )
    tmp = scratch_pool.get("svd_tmp", (max_rows * max_r,), val_dt)
    return svd_tb, proj, recon, tmp


def _unpack_fp16_table(
    key: int, last_key: int | None, buf: np.ndarray | None,
    pool: _ncb.HostScratchPool, buf_name: str, shape: tuple[int, int],
    bits_map: Mapping[int, np.ndarray], scales_map: Mapping[int, np.ndarray],
) -> tuple[np.ndarray, int]:
    """Unpack FP16 matrix *key* into scratch *buf* if not already resident."""
    out_buf: np.ndarray = (
        pool.get(buf_name, shape, np.float32) if buf is None else buf
    )
    if last_key != key:
        _unpack_fp16_col_scaled_knl()(
            in_bits=bits_map[key], col_scales=scales_map[key], out=out_buf
        )
    return out_buf, key


def run_orbit_resident_list1_native_c(
    src_l2: np.ndarray, orbit_tables: Any, orbit_plan: Any, u_h: np.ndarray, *,
    queue: Any = None, box_disp_mass: np.ndarray | None = None,
    csr_starts: np.ndarray | None = None, pair_sbox: np.ndarray | None = None,
    n_pairs: int = 0,
) -> np.ndarray:
    """Execute orbit-resident List 1 on host NumPy arrays in Native-C AVX-512."""
    if u_h.size == 0:
        return u_h
    src_arr, val_dt = np.ascontiguousarray(src_l2), np.dtype(u_h.dtype)
    n_src_v, n_tgt_v = int(src_arr.shape[1]), int(u_h.shape[1])
    ot = _get_orbit_tables_host(queue, orbit_tables)
    op = _get_orbit_plan_host(queue, orbit_plan)
    pool = _ncb.keep_pool(op.scratch)
    _ncb.zero_array_native_c(u_h)
    if not op.steps_by_tgt_tf:
        return u_h

    core = _pde_core_bundle(val_dt.str)
    src_sgn_lut, tgt_sgn_lut = ot.get_sign_luts(val_dt)
    pack_knl, tail_knl = core["orbit_pack_src"], core["orbit_gemm_tail"]
    tb_g, th_g = (8 if val_dt == np.dtype(np.float32) else 6), 16
    n_gh, h_main, h_rem = n_tgt_v // th_g, (n_tgt_v // th_g) * th_g, n_tgt_v % th_g
    gemm_knl = core[f"orbit_gemm_{tb_g}_{th_g}"] if n_gh > 0 else None
    svd_steps = [
        s for _, grp in op.steps_by_tgt_tf for s in grp
        if s.orbit_id in ot.svd_ranks and int(ot.svd_ranks[s.orbit_id]) > 0
    ]
    svd_tb, svd_proj, svd_recon, svd_tmp = (
        _prepare_svd_workspace(
            svd_steps, ot.svd_ranks, op.n_tboxes, op.tile_b, op.pad_rows,
            int(u_h.shape[0]), val_dt, pool, kind="orbit",
        )
        if (svd_steps and ot.svd_orbs)
        else (1, None, None, None)
    )
    u_pi = (
        pool.get("u_pi", u_h.shape, val_dt)
        if any(tf_id != 0 for tf_id, _ in op.steps_by_tgt_tf)
        else None
    )
    fp16_buf: np.ndarray | None = None
    last_oid: int | None = None

    def _get_orbit(oid: int) -> np.ndarray:
        nonlocal fp16_buf, last_oid
        if ot.T_orbits is not None and oid in ot.T_orbits:
            return ot.T_orbits[oid]
        if ot.T_orbits_packed is not None:
            return ot.T_orbits_packed[oid]
        assert ot.fp16_bits is not None and ot.fp16_scales is not None
        fp16_buf, last_oid = _unpack_fp16_table(
            oid, last_oid, fp16_buf, pool, "fp16_orb",
            (n_src_v, n_tgt_v), ot.fp16_bits, ot.fp16_scales,
        )
        return fp16_buf

    for tf_id, steps in op.steps_by_tgt_tf:
        if tf_id == 0:
            u_acc = u_h
        else:
            assert u_pi is not None
            _ncb.zero_array_native_c(u_pi)
            u_acc = u_pi

        for step in steps:
            oid, s_perm = step.orbit_id, ot.src_perm_rows[step.perm_idx]
            if oid in ot.svd_ranks:
                rk = int(ot.svd_ranks[oid])
                if rk <= 0:
                    continue
                assert ot.svd_orbs is not None and svd_tmp is not None
                assert svd_proj is not None and svd_recon is not None
                u_o, v_o = ot.svd_orbs[oid]
                tb_s, sb_s, sc_s, is_t = _reshape_svd_step_indices(
                    step, svd_tb, val_dt
                )
                tmp_v = svd_tmp[: sb_s.shape[0] * svd_tb * rk].reshape(
                    sb_s.shape[0], svd_tb, rk
                )
                svd_proj(
                    n_src=n_src_v, n_rank=rk, b_code=step.b_code, src_l2=src_arr,
                    U_orb=u_o, src_perm=s_perm, src_par=ot.src_par,
                    sbox_idx=sb_s, scale=sc_s, tmp=tmp_v,
                )
                svd_recon(
                    n_rank=rk, n_tgt=n_tgt_v, b_code=step.b_code, tmp=tmp_v,
                    V_orb=v_o, tgt_par=ot.tgt_par, tbox_idx=tb_s,
                    u_H=u_acc if is_t else u_acc[: op.n_tboxes],
                )
                continue

            t_orb = _get_orbit(oid)
            bc_i, n_p = int(step.b_code) & 7, int(step.n_pairs)
            x_pk = pool.get("x_pack", (n_p, n_src_v), val_dt)
            pack_knl(
                src_l2=src_arr, src_perm=s_perm, src_sgn=src_sgn_lut[bc_i],
                sbox_idx=step.sbox_idx, scale=step.scale, x_packed=x_pk,
            )
            u_v, t_sgn = u_acc[: op.n_tboxes], tgt_sgn_lut[bc_i]
            n_fg = n_p // tb_g
            p_m = n_fg * tb_g
            if gemm_knl is not None and n_fg > 0:
                gemm_knl(
                    n_gh=n_gh, x_packed=x_pk[:p_m].reshape(n_fg, tb_g, n_src_v),
                    t_orb=t_orb, tgt_sgn=t_sgn,
                    tbox_idx=step.tbox_idx[:p_m].reshape(n_fg, tb_g), u_h=u_v,
                )
                if h_rem > 0:
                    tail_knl(
                        n_h=h_rem, h_offset=h_main, x_packed=x_pk[:p_m], t_orb=t_orb,
                        tgt_sgn=t_sgn, tbox_idx=step.tbox_idx[:p_m], u_h=u_v,
                    )
                if p_m < n_p:
                    tail_knl(
                        n_h=n_tgt_v, h_offset=0, x_packed=x_pk[p_m:], t_orb=t_orb,
                        tgt_sgn=t_sgn, tbox_idx=step.tbox_idx[p_m:], u_h=u_v,
                    )
            else:
                tail_knl(
                    n_h=n_tgt_v, h_offset=0, x_packed=x_pk, t_orb=t_orb,
                    tgt_sgn=t_sgn, tbox_idx=step.tbox_idx, u_h=u_v,
                )

        if tf_id != 0:
            assert u_pi is not None and ot.tgt_perm_mats[tf_id] is not None
            run_parity_matvec_native_c(
                u_pi[: op.n_tboxes], ot.tgt_perm_mats[tf_id], u_h[: op.n_tboxes],
                src_idx=op.box_range, dst_idx=op.box_range, accumulate=True,
            )

    _maybe_add_disp_mass_native_c(
        u_h, op.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


class _StreamPlanHostMirror:
    """Cached host NumPy mirror of :class:`PDEList1StreamPlan`."""

    def __init__(self, queue: Any, stream_plan: Any) -> None:
        """Copy static stream plan case steps to host NumPy arrays."""
        self.n_tboxes = int(stream_plan.n_tboxes)
        self.tile_b = int(stream_plan.tile_b)
        self.pad_rows = int(stream_plan.pad_rows)
        self.steps = tuple(
            _StreamStepHost(*_mirror_step_arrays(queue, s), case_id=int(s.case_id))
            for s in stream_plan.steps
        )
        self.scratch = _ncb.HostScratchPool()


def _mirror_stream_plan(queue: Any, stream_plan: Any) -> _StreamPlanHostMirror:
    """Return cached host mirror for *stream_plan*."""
    return _cached_host_mirror(
        stream_plan, lambda: _StreamPlanHostMirror(queue, stream_plan)
    )


def run_stream_plan_list1_native_c(
    src_l2: np.ndarray, stream_plan: Any, u_h: np.ndarray, *,
    t_cases_host: np.ndarray | dict[int, np.ndarray] | None = None,
    fp16_bits_host: dict[int, np.ndarray] | None = None,
    fp16_scales_host: dict[int, np.ndarray] | None = None,
    svd_ranks: dict[int, int] | None = None,
    svd_factors_host: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    queue: Any = None, box_disp_mass: np.ndarray | None = None,
    csr_starts: np.ndarray | None = None, pair_sbox: np.ndarray | None = None,
    n_pairs: int = 0,
) -> np.ndarray:
    """Execute case-grouped / FP16 / SVD streamed List 1 on host NumPy arrays."""
    if u_h.size == 0:
        return u_h
    _ncb.zero_array_native_c(u_h)
    sp = _mirror_stream_plan(queue, stream_plan)
    if not sp.steps:
        return u_h

    val_dt = np.dtype(u_h.dtype)
    pool = _ncb.keep_pool(sp.scratch)
    src_arr = np.ascontiguousarray(src_l2, dtype=val_dt)
    n_src_v, n_tgt_v = int(src_arr.shape[1]), int(u_h.shape[1])
    ranks = svd_ranks or {}
    dense_steps = tuple(s for s in sp.steps if s.case_id not in ranks)
    svd_steps = tuple(
        s for s in sp.steps if s.case_id in ranks and int(ranks[s.case_id]) > 0
    )

    if dense_steps:
        case_knl = _pde_core_bundle(val_dt.str)["stream_case_list1"]
        u_flat = u_h[: sp.n_tboxes]
        fp16_buf: np.ndarray | None = None
        last_cid: int | None = None
        for step in dense_steps:
            cid = step.case_id
            if fp16_bits_host is not None and fp16_scales_host is not None:
                fp16_buf, last_cid = _unpack_fp16_table(
                    cid, last_cid, fp16_buf, pool, "fp16_case",
                    (n_src_v, n_tgt_v), fp16_bits_host, fp16_scales_host,
                )
                t_case = fp16_buf
            else:
                assert t_cases_host is not None
                t_case = np.ascontiguousarray(t_cases_host[cid], dtype=val_dt)
            sc = (
                step.scale if np.dtype(step.scale.dtype) == val_dt
                else np.ascontiguousarray(step.scale, dtype=val_dt)
            )
            case_knl(
                n_src=n_src_v, n_tgt=n_tgt_v, src_l2=src_arr, T_case=t_case,
                tbox_idx=step.tbox_idx, sbox_idx=step.sbox_idx, scale=sc, u_H=u_flat,
            )

    if svd_steps:
        assert svd_factors_host is not None
        svd_tb, proj_knl, recon_knl, svd_tmp = _prepare_svd_workspace(
            svd_steps, ranks, sp.n_tboxes, sp.tile_b, sp.pad_rows,
            int(u_h.shape[0]), val_dt, pool, kind="list1",
        )
        u_use = u_h if svd_tb > 1 else u_h[: sp.n_tboxes]
        for step in svd_steps:
            cid, rk = step.case_id, int(ranks[step.case_id])
            u_c, v_c = svd_factors_host[cid]
            tb_s, sb_s, sc_s, _ = _reshape_svd_step_indices(step, svd_tb, val_dt)
            tmp_v = svd_tmp[: sb_s.shape[0] * svd_tb * rk].reshape(
                sb_s.shape[0], svd_tb, rk
            )
            proj_knl(
                n_src=n_src_v, n_rank=rk, src_l2=src_arr, U_case=u_c,
                sbox_idx=sb_s, scale=sc_s, tmp=tmp_v,
            )
            recon_knl(
                n_rank=rk, n_tgt=n_tgt_v, tmp=tmp_v, V_case=v_c,
                tbox_idx=tb_s, u_H=u_use,
            )

    _maybe_add_disp_mass_native_c(
        u_h, sp.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


def run_compressed_list1_csr_native_c(
    src_l2: np.ndarray, t_cases_t: np.ndarray, csr_starts: np.ndarray,
    pair_sbox: np.ndarray, pair_cid: np.ndarray, pair_scale: np.ndarray,
    u_h: np.ndarray, *, n_pairs: int, box_disp_mass: np.ndarray | None = None,
) -> np.ndarray:
    """Execute standard compressed CSR List 1 on host NumPy arrays in Native-C."""
    if u_h.size == 0:
        return u_h
    n_tb = int(u_h.shape[0])
    if n_pairs <= 0:
        u_h.fill(0)
        return u_h
    starts = _pk._compact_index_array(csr_starts)
    sbox_i32 = np.ascontiguousarray(pair_sbox[:n_pairs], dtype=np.int32)
    _pde_core_bundle(np.dtype(u_h.dtype).str)["compressed_list1_csr"](
        n_src=int(src_l2.shape[1]), n_tgt=int(u_h.shape[1]),
        src_l2=np.ascontiguousarray(src_l2, dtype=u_h.dtype),
        T_cases_T=np.ascontiguousarray(t_cases_t, dtype=u_h.dtype),
        pair_sbox=Rows(sbox_i32, offsets=starts),
        pair_case_idx=Rows(
            np.ascontiguousarray(pair_cid[:n_pairs], dtype=np.int32), offsets=starts
        ),
        pair_scale=Rows(
            np.ascontiguousarray(pair_scale[:n_pairs], dtype=u_h.dtype),
            offsets=starts,
        ),
        u_H=u_h,
    )
    _maybe_add_disp_mass_native_c(
        u_h, n_tb, box_disp_mass, starts, sbox_i32, n_pairs
    )
    return u_h


# }}}


__all__ = [
    "run_box_disp_mass_native_c",
    "run_compressed_list1_csr_native_c",
    "run_extract_modes_native_c",
    "run_octant_butterfly_scatter_native_c",
    "run_orbit_resident_list1_native_c",
    "run_parity_matvec_native_c",
    "run_stream_plan_list1_native_c",
    "run_verify_canonical_weights_native_c",
]
