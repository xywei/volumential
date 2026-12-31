# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
# pyright: reportUndefinedVariable=false
"""Loopty Native-C AVX-512 CPU execution engine for ``pde_conforming`` List 1."""

from __future__ import annotations

import contextlib
import math
from collections import namedtuple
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


def _to_host(queue: Any, arr: Any, dtype: Any = None) -> np.ndarray:
    """Copy *arr* to a C-contiguous host ``ndarray``."""
    h = to_host(queue, arr)
    return (
        np.ascontiguousarray(h) if dtype is None
        else np.ascontiguousarray(h, dtype)
    )


def _cached_host_mirror(obj: Any, builder: Callable[[], Any]) -> Any:
    """Return cached ``_native_c_host`` mirror on *obj*, creating it if absent."""
    if (cached := getattr(obj, "_native_c_host", None)) is not None:
        return cached
    host = builder()
    with contextlib.suppress(Exception):
        object.__setattr__(obj, "_native_c_host", host)
    return host


def _is_read_only_arg(val: Any) -> bool:
    """Return ``True`` when host array or ``Rows`` buffer is read-only."""

    def _ro(arr: np.ndarray) -> bool:
        """Walk NumPy view bases checking read-only write flag."""
        cur: Any = arr
        while isinstance(cur, np.ndarray):
            if not bool(cur.flags["W"]):
                return True
            cur = cur.base
        return False

    if isinstance(val, np.ndarray):
        return _ro(val)
    return isinstance(val, Rows) and _ro(val.values) and _ro(val.offsets)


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
                if (cached := self._once_cache.get(frozen)) is None:
                    cached = self._once_cache[frozen] = inner.checking_once(*frozen)
                inner = cached
        return inner.bind(*args, **kwargs)

    def checking_once(self, *names: str) -> _StageKernelHandle:
        """Return a handle view checking *names* once per live buffer."""
        return _StageKernelHandle(self._inner.checking_once(*names))

    def auto_checking_once(self) -> _StageKernelHandle:
        """Return a view memoizing value checks for read-only checked inputs."""
        return _StageKernelHandle(self._inner.auto_checking_once())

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
    if (caps := _ncb.probe_c_compiler()) is None:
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
    tbox_idx: Arr[
        Fin[_n_g_c], Fin[tile_b], Distinct[Fin[_n_tboxes_c]]  # noqa: F821
    ],
    u_h: Arr[Fin[_n_tboxes_c], Fin[_n_tgt_c], _T_val_c],
    *, tile_b: Const[int] = 6, tile_h: Const[int] = 16,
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
    n_h: Nat, h_offset: Nat,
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
    *, tile_b: Const[int] = 6, tile_r: Const[int] = 8, max_k: Const[int] = 64,
    scale_mode: Const[str] = "plain", accumulate: Const[bool] = False,
):
    """Unified L1-packed register-tiled parity-block GEMM + scatter."""
    for g in dst_idx.dom:
        if (
            _n_k_pb <= max_k and _n_bs_g_pb > 0 and _n_bs_b_pb > 0 and _n_out_pb > 0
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


pde_parity_fused_gemm_box_scale_c = pde_parity_fused_gemm_c.specialize(
    scale_mode="box_scale", accumulate=False
)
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
    src_w: Arr[Fin[_n_pts_v], _T_val_v], src_f: Arr[Fin[_n_pts_v], _T_val_v],
    box_gidx: Arr[Fin[_n_act_v], Fin[n_q], Fin[_n_pts_v]],
    inv_w_unit: Arr[Fin[n_q], Real], inv_box_vol: Arr[Fin[_n_act_v], Real],
    diff_max: Arr[Fin[_n_act_v], Real], diff_sum: Arr[Fin[_n_act_v], Real],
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


@lru_cache(maxsize=48)
def _unit_scale(val_dt_str: str, shape: tuple[int, ...]) -> np.ndarray:
    """Return read-only ones array of *shape* for inactive scale parameters."""
    arr = np.ones(shape, dtype=np.dtype(val_dt_str))
    arr.setflags(write=False)
    return arr


def _build_parity_sign_lut(par: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    """Precompute ``(8, n)`` reflection sign table ``(-1)**popcount(bc & par)``."""
    bits = np.arange(8, dtype=np.uint8)[:, None] & (par[None, :] & np.uint8(7))
    odd = (bits ^ (bits >> np.uint8(1)) ^ (bits >> np.uint8(2))) & np.uint8(1)
    return np.ascontiguousarray(np.where(odd == 0, 1.0, -1.0), dtype=dtype)


def _par_sched(k: Any, axis: Any) -> Schedule:
    """Build a host-ISA parallel Native-C schedule on *axis*."""
    return Schedule(k, target="c").parallel(axis).with_host_isa()


def _mixed_parity_oct_stages(
    v_dt: np.dtype[Any], o_dt: np.dtype[Any]
) -> dict[str, Schedule]:
    """Build ``parity_matvec`` & ``octant_butterfly`` schedules for ``v_dt/o_dt``."""
    k_bs = _pk.pde_parity_matvec_box_scale.specialize(T_val=v_dt, T_out=o_dt)
    out = {"parity_matvec_box_scale_False": _par_sched(k_bs, k_bs.b)}
    for acc in (False, True):
        for pfx, base_k in (
            ("parity_matvec_plain", _pk.pde_parity_matvec),
            ("parity_matvec_out_scale", _pk.pde_parity_matvec_out_scale),
            ("octant_butterfly", _pk.pde_octant_butterfly_scatter),
        ):
            k = base_k.specialize(T_val=v_dt, T_out=o_dt, accumulate=acc)
            out[f"{pfx}_{acc}"] = _par_sched(k, k.b)
    return out


@lru_cache(maxsize=8)
def _pde_core_bundle(val_dt_str: str) -> dict[str, _StageKernelHandle]:
    """Compile all core ``pde_conforming`` stages for one dtype in 1 ``cc`` call."""
    dt = np.dtype(val_dt_str)
    is_c = bool(np.issubdtype(dt, np.complexfloating))
    tb = 8 if dt == np.dtype(np.float32) else 6
    k_pack = pde_orbit_pack_src_c.specialize(T_val_c=dt)
    k_gemm = pde_orbit_gemm_scatter_c.specialize(T_val_c=dt, tile_b=tb, tile_h=16)
    s_gemm = Schedule(k_gemm, target="c").parallel(k_gemm.g)
    if not is_c:
        s_gemm = s_gemm.unroll(k_gemm.bi).simd(k_gemm.lh)

    def _exp_s(base_k: Any, par_ax: str) -> Schedule:
        """Build reduction-expanded parallel SIMD schedule for *base_k*."""
        k = base_k.specialize(T_val=dt)
        s = Schedule(k, target="c").expand_reduction(k.u_H)
        s = s.parallel(getattr(k, par_ax))
        return _with_ftz_if_f32((s if is_c else s.simd(k.h)).with_host_isa(), dt)

    k_tail = pde_orbit_gemm_scatter_tail_c.specialize(T_val_c=dt)
    stages: dict[str, Schedule] = {
        **_mixed_parity_oct_stages(dt, dt),
        "orbit_pack_src": _par_sched(k_pack, k_pack.x_packed.p),
        f"orbit_gemm_{tb}_16": _with_ftz_if_f32(s_gemm.with_host_isa(), dt),
        "orbit_gemm_tail": _with_ftz_if_f32(_par_sched(k_tail, k_tail.p), dt),
        "compressed_list1_csr": _exp_s(_pk.pde_compressed_list1_csr, "ti"),
        "stream_case_list1": _exp_s(_pk.pde_stream_case_list1, "b"),
    }
    for name, base_k, ax_path in (
        ("box_disp_mass", _pk.pde_box_disp_mass, ("b",)),
        ("add_disp", _pk.pde_compressed_list1_add_disp, ("ti",)),
        ("extract_modes_False", _pk.pde_extract_modes, ("out", "b")),
        ("extract_modes_True", _pk.pde_extract_modes_box_scale, ("out", "b")),
    ):
        k = base_k.specialize(T_val=dt)
        ax = (
            getattr(getattr(k, ax_path[0]), ax_path[1])
            if len(ax_path) == 2 else getattr(k, ax_path[0])
        )
        stages[name] = _par_sched(k, ax)
    if not is_c:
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

    def _fs(k: Any) -> Schedule:
        """Build parallel unrolled SIMD schedule for fused parity GEMM *k*."""
        s = Schedule(k, target="c").parallel(k.g).unroll(k.bi).simd(k.lr)
        return _with_ftz_if_f32(s.with_host_isa(), dt)

    stages = {
        "box_scale_False": _fs(pde_parity_fused_gemm_box_scale_c.specialize(**kw)),
        **{
            f"{m}_{acc}": _fs(base.specialize(**kw, accumulate=acc))
            for acc in (False, True)
            for m, base in (
                ("plain", pde_parity_fused_gemm_c),
                ("out_scale", pde_parity_fused_gemm_out_scale_c),
            )
        },
    }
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


_ParityFusedPackHost = namedtuple(
    "_ParityFusedPackHost",
    "blk_col_idx blk_mat_t blk_row_idx blk_r_len n_gr tile_r k_cap",
)
_OrbitCSRGroupHost = namedtuple(
    "_OrbitCSRGroupHost",
    "tgt_transform_id perm_idx n_pairs csr_starts pair_sbox pair_oid "
    "pair_bcode pair_scale",
)
_OrbitStepHost = namedtuple(
    "_OrbitStepHost",
    "n_pairs tbox_idx sbox_idx scale tiled_tbox_idx tiled_sbox_idx "
    "tiled_scale orbit_id b_code perm_idx",
)
_StreamStepHost = namedtuple(
    "_StreamStepHost",
    "n_pairs tbox_idx sbox_idx scale tiled_tbox_idx tiled_sbox_idx "
    "tiled_scale case_id",
)


@dataclass(frozen=True)
class _ParityMatHost:
    """Host NumPy mirror of :class:`_ParitySparseMatrixDev`."""

    n_out: int
    n_in: int
    mat_vals: np.ndarray
    row_starts: np.ndarray
    col_idx: np.ndarray
    fused_pack: Any = None
    zero_rows: np.ndarray | None = None


def _extract_parity_fused_pack(
    n_out: int, n_in: int, mat_vals: np.ndarray,
    row_starts: np.ndarray, col_idx: np.ndarray,
) -> tuple[Any, np.ndarray | None]:
    """Decompose a real CSR parity matrix into one padded fused GEMM tensor."""
    from scipy.sparse import bmat, csr_matrix
    from scipy.sparse.csgraph import connected_components

    val_dt, n_nnz = np.dtype(mat_vals.dtype), int(mat_vals.size)
    if (
        val_dt not in (np.dtype(np.float32), np.dtype(np.float64))
        or n_nnz < 512 or n_out <= 0 or n_in <= 0
    ):
        return None, None
    zero_rows = np.flatnonzero(np.diff(row_starts) == 0).astype(np.int32)
    if zero_rows.size == n_out:
        return None, None
    csr = csr_matrix((mat_vals, col_idx, row_starts), shape=(n_out, n_in))
    adj = bmat([[None, csr], [csr.T, None]], format="csr")
    n_comp, labels = connected_components(adj, directed=False)
    r_lab, c_lab = labels[:n_out], labels[n_out:]
    comps = [
        (rg, cg) for cid in range(n_comp)
        if (rg := np.flatnonzero(r_lab == cid)).size
        and (cg := np.flatnonzero(c_lab == cid)).size
    ]
    if not comps:
        return None, None
    tile_r = 16 if val_dt == np.dtype(np.float32) else 8
    k_max = max(int(cg.size) for _, cg in comps)
    r_max = max(int(rg.size) for rg, _ in comps)
    k_cap = next((c for c in _PARITY_FUSED_K_BUCKETS if k_max <= c), None)
    n_gr = (r_max + tile_r - 1) // tile_r
    r_pad = n_gr * tile_r
    if k_cap is None or len(comps) * k_max * r_pad > int(3.0 * n_nnz):
        return None, None
    nb = len(comps)
    blk_ci = np.zeros((nb, k_max), dtype=np.int32)
    blk_mt = np.zeros((nb, k_max, r_pad), dtype=val_dt)
    blk_ri = np.zeros((nb, r_pad), dtype=np.int32)
    blk_rl = np.zeros((nb,), dtype=np.int32)
    for bi, (rg, cg) in enumerate(comps):
        blk_rl[bi], blk_ci[bi, : cg.size], blk_ri[bi, : rg.size] = rg.size, cg, rg
        blk_mt[bi, : cg.size, : rg.size] = csr[rg][:, cg].toarray().T
    pack = _ParityFusedPackHost(blk_ci, blk_mt, blk_ri, blk_rl, n_gr, tile_r, k_cap)
    return pack, (zero_rows if zero_rows.size else None)


def _mirror_parity_mat(queue: Any, pmat: Any) -> _ParityMatHost:
    """Mirror a device parity-blocked CSR matrix to host NumPy with fused blocks."""

    def _build() -> _ParityMatHost:
        """Copy CSR arrays to host and build optional fused block packing."""
        n_out, n_in = int(pmat.n_out), int(pmat.n_in)
        mv = _to_host(queue, pmat.mat_vals_dev)
        rs = _to_host(queue, pmat.row_starts_dev, np.int32)
        ci = _to_host(queue, pmat.col_idx_dev, np.int32)
        fp, zr = _extract_parity_fused_pack(n_out, n_in, mv, rs, ci)
        return _ParityMatHost(n_out, n_in, mv, rs, ci, fp, zr)

    return _cached_host_mirror(pmat, _build)


def _mirror_dict_opt(
    queue: Any, src: dict[Any, Any] | None, dtype: Any = None
) -> dict[int, np.ndarray] | None:
    """Mirror optional ``{int: array}`` mapping to C-contiguous host arrays."""
    if src is None:
        return None
    return {int(k): _to_host(queue, v, dtype) for k, v in src.items()}


def _mirror_step_arrays(
    queue: Any, s: Any
) -> tuple[
    int, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray | None, np.ndarray | None, np.ndarray | None,
]:
    """Mirror common ``(n_pairs, tbox, sbox, scale, tiled_*)`` step fields."""
    return (
        int(s.n_pairs),
        _to_host(queue, s.tbox_idx_dev, np.int32),
        _to_host(queue, s.sbox_idx_dev, np.int32),
        _to_host(queue, s.scale_dev),
        None if s.tiled_tbox_idx_dev is None
        else _to_host(queue, s.tiled_tbox_idx_dev, np.int32),
        None if s.tiled_sbox_idx_dev is None
        else _to_host(queue, s.tiled_sbox_idx_dev, np.int32),
        None if s.tiled_scale_dev is None else _to_host(queue, s.tiled_scale_dev),
    )


class _OrbitTablesHostMirror:
    """Cached host NumPy mirror of static canonical orbit tables."""

    def __init__(self, queue: Any, orbit_tables: Any) -> None:
        """Copy canonical orbit tables and reflection parity arrays to host."""
        self.src_par = _to_host(queue, orbit_tables.src_mode_parity_dev, np.uint8)
        self.tgt_par = _to_host(queue, orbit_tables.tgt_mode_parity_dev, np.uint8)
        sg = _to_host(queue, orbit_tables.src_perm_gather_dev, np.int32)
        self.src_perm_rows = tuple(
            np.ascontiguousarray(sg[i], np.int32) for i in range(sg.shape[0])
        )
        self.uses_svd = bool(orbit_tables.uses_svd)
        self.uses_fp16 = bool(orbit_tables.uses_fp16)
        pk_dev = getattr(orbit_tables, "T_orbits_packed_dev", None)
        self.T_orbits_packed = None if pk_dev is None else _to_host(queue, pk_dev)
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
            None if raw_svd is None else {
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
        if (luts := self._sign_luts.get(dt.str)) is None:
            luts = self._sign_luts[dt.str] = (
                _build_parity_sign_lut(self.src_par, dt),
                _build_parity_sign_lut(self.tgt_par, dt),
            )
        return luts


class _PlanHostBase:
    """Shared host-mirror base storing plan dimensions and scratch pool."""

    def __init__(self, plan: Any) -> None:
        """Copy common box-count, tiling metadata, and scratch pool."""
        self.n_tboxes = int(plan.n_tboxes)
        self.tile_b = int(plan.tile_b)
        self.pad_rows = int(plan.pad_rows)
        self.scratch = _ncb.HostScratchPool()


class _OrbitPlanHostMirror(_PlanHostBase):
    """Cached host NumPy mirror of static :class:`PDEList1OrbitPlan`."""

    def __init__(self, queue: Any, orbit_plan: Any) -> None:
        """Copy static orbit plan CSR groups and GEMM steps to host NumPy."""
        super().__init__(orbit_plan)
        self.box_range = np.arange(self.n_tboxes, dtype=np.int32)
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
                        *_mirror_step_arrays(queue, s), int(s.orbit_id),
                        np.uint8(s.b_code), int(s.perm_idx),
                    )
                    for s in steps
                ),
            )
            for tf_id, steps in orbit_plan.steps_by_tgt_tf
        )
        if not self.steps_by_tgt_tf and self.csr_groups:
            self.steps_by_tgt_tf = _build_gemm_steps_from_csr_groups(self.csr_groups)


class _StreamPlanHostMirror(_PlanHostBase):
    """Cached host NumPy mirror of :class:`PDEList1StreamPlan`."""

    def __init__(self, queue: Any, stream_plan: Any) -> None:
        """Copy static stream plan case steps to host NumPy arrays."""
        super().__init__(stream_plan)
        self.steps = tuple(
            _StreamStepHost(*_mirror_step_arrays(queue, s), int(s.case_id))
            for s in stream_plan.steps
        )


def _build_gemm_steps_from_csr_groups(
    csr_groups: tuple[Any, ...],
) -> tuple[tuple[int, tuple[Any, ...]], ...]:
    """Group CSR orbit pairs into conflict-free ``(oid, b_code)`` GEMM steps."""
    by_tf: dict[int, list[Any]] = {}
    for grp in csr_groups:
        if (n_p := grp.n_pairs) <= 0:
            continue
        counts = np.diff(grp.csr_starts)
        tboxes = np.repeat(np.arange(counts.size, dtype=np.int32), counts)
        bcodes = (grp.pair_bcode[:n_p] & np.uint8(7)).astype(np.int64)
        keys = (grp.pair_oid[:n_p].astype(np.int64) << 3) | bcodes
        order = np.lexsort((tboxes, keys))
        ks, tbs = keys[order], tboxes[order]
        sbs, scs = grp.pair_sbox[:n_p][order], grp.pair_scale[:n_p][order]
        starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        st_list = by_tf.setdefault(grp.tgt_transform_id, [])
        for r0, r1 in zip(starts, np.r_[starts[1:], ks.size], strict=True):
            oid_v, bc_v = int(ks[r0]) >> 3, np.uint8(int(ks[r0]) & 7)
            tb_r, sb_r, sc_r = tbs[r0:r1], sbs[r0:r1], scs[r0:r1]
            idx_a = np.arange(tb_r.size, dtype=np.int32)
            waves = idx_a - np.maximum.accumulate(
                np.where(np.r_[True, tb_r[1:] != tb_r[:-1]], idx_a, 0)
            )
            for w in range(int(waves.max()) + 1):
                m = slice(None) if w == 0 and int(waves.max()) == 0 else (waves == w)
                tb_w = np.ascontiguousarray(tb_r[m], np.int32)
                st_list.append(
                    _OrbitStepHost(
                        tb_w.size, tb_w, np.ascontiguousarray(sb_r[m], np.int32),
                        np.ascontiguousarray(sc_r[m]), None, None, None,
                        oid_v, bc_v, grp.perm_idx,
                    )
                )
    return tuple((tf_id, tuple(sl)) for tf_id, sl in by_tf.items())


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


def _mirror_stream_plan(queue: Any, stream_plan: Any) -> _StreamPlanHostMirror:
    """Return cached host mirror for *stream_plan*."""
    return _cached_host_mirror(
        stream_plan, lambda: _StreamPlanHostMirror(queue, stream_plan)
    )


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
        d_max, d_sum, r_max = (float(x) for x in found.max(axis=1))
        return (math.nan if math.isnan(d_sum) else d_max), r_max
    unw = np.asarray(src_w)[box_gidx] * (inv_box_vol[:, None] * inv_w_unit[None, :])
    f_leaf = np.asarray(src_f)[box_gidx]
    return float(np.max(np.abs(unw - f_leaf))), float(np.max(np.abs(f_leaf)))


def run_parity_matvec_native_c(
    x: np.ndarray, pmat: Any, out: np.ndarray, *,
    src_idx: np.ndarray, dst_idx: np.ndarray,
    box_scale: np.ndarray | None = None, out_scale: np.ndarray | None = None,
    accumulate: bool = False, queue: Any = None,
) -> np.ndarray:
    """Execute ``pde_parity_matvec*`` directly on host NumPy arrays in Native-C."""
    pm = (
        pmat if isinstance(pmat, _ParityMatHost)
        else _mirror_parity_mat(queue, pmat)
    )
    if src_idx.size == 0 or out.size == 0:
        return out
    x_arr = np.ascontiguousarray(x)
    s_idx = np.ascontiguousarray(src_idx, dtype=np.int32)
    d_idx = np.ascontiguousarray(dst_idx, dtype=np.int32)
    v_dt, o_dt = np.dtype(pm.mat_vals.dtype), np.dtype(out.dtype)
    n_boxes, tb = int(s_idx.size), 6
    mode = (
        "box_scale" if box_scale is not None
        else ("out_scale" if out_scale is not None else "plain")
    )
    eff_acc = False if mode == "box_scale" else bool(accumulate)

    fp = pm.fused_pack
    if (
        fp is not None and n_boxes >= tb and v_dt == o_dt
        and np.dtype(x_arr.dtype) == v_dt
        and v_dt in (np.dtype(np.float32), np.dtype(np.float64))
    ):
        n_g, n_main = n_boxes // tb, (n_boxes // tb) * tb
        if pm.zero_rows is not None and not eff_acc:
            _pde_core_bundle(v_dt.str)["parity_zero_rows"](
                dst_idx=d_idx[:n_main], zero_rows=pm.zero_rows, out=out
            )
        bs_arg = (
            np.ascontiguousarray(box_scale, v_dt)[:n_main].reshape(n_g, tb)
            if mode == "box_scale" and box_scale is not None
            else _unit_scale(v_dt.str, (1, 1))
        )
        os_arg = (
            np.ascontiguousarray(out_scale, v_dt)
            if mode == "out_scale" and out_scale is not None
            else _unit_scale(v_dt.str, (max(int(out.shape[1]), 1),))
        )
        fb = _pde_parity_fused_bundle(v_dt.str, tb, fp.tile_r, fp.k_cap)
        fb[f"{mode}_{eff_acc}"](
            n_gr=fp.n_gr, x=x_arr, src_idx=s_idx[:n_main].reshape(n_g, tb),
            dst_idx=d_idx[:n_main].reshape(n_g, tb), box_scale=bs_arg,
            out_scale=os_arg, blk_col_idx=fp.blk_col_idx, blk_mat_t=fp.blk_mat_t,
            blk_row_idx=fp.blk_row_idx, blk_r_len=fp.blk_r_len, out=out,
        )
        if n_main == n_boxes:
            return out
        s_idx, d_idx = s_idx[n_main:], d_idx[n_main:]
        if box_scale is not None:
            box_scale = np.ascontiguousarray(box_scale, dtype=v_dt)[n_main:]

    kw: dict[str, Any] = {
        "n_in": int(x_arr.shape[1]), "n_out": int(out.shape[1]), "x": x_arr,
        "mat_vals": Rows(pm.mat_vals, offsets=pm.row_starts),
        "col_idx": Rows(pm.col_idx, offsets=pm.row_starts),
        "src_idx": s_idx, "dst_idx": d_idx, "out": out,
    }
    if mode != "plain":
        sc_in = box_scale if mode == "box_scale" else out_scale
        assert sc_in is not None
        kw[mode] = np.ascontiguousarray(sc_in, dtype=v_dt)
    bundle = (
        _pde_core_bundle(v_dt.str) if v_dt == o_dt
        else _pde_mixed_dtype_bundle(v_dt.str, o_dt.str)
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
    y_arr, n_par = np.ascontiguousarray(y_oct), int(node_par_signs.shape[1])
    n_oct = int(y_arr.shape[1] // n_par) if y_arr.ndim == 2 else int(y_arr.shape[2])
    y_3d = y_arr.reshape(int(y_arr.shape[0]), n_par, n_oct)
    v_s, o_s = np.dtype(y_3d.dtype).str, np.dtype(pot.dtype).str
    bundle = (
        _pde_core_bundle(v_s) if v_s == o_s else _pde_mixed_dtype_bundle(v_s, o_s)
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
        box_scale=np.ascontiguousarray(box_scale, dtype=out.dtype), out=out,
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


def _prepare_svd_workspace(
    steps: Any, ranks: Mapping[int, int], plan: _PlanHostBase,
    u_h_rows: int, val_dt: np.dtype[Any], pool: _ncb.HostScratchPool, *, kind: str,
) -> tuple[int, Any, Any, np.ndarray]:
    """Allocate SVD scratch and fetch bundled project/reconstruct kernels."""
    use_tiled = (
        plan.tile_b > 1 and u_h_rows >= plan.n_tboxes + plan.pad_rows
        and all(s.tiled_tbox_idx is not None for s in steps)
    )
    svd_tb = plan.tile_b if use_tiled else 1
    svd_b = _pde_svd_bundle(val_dt.str, svd_tb)
    pfx = "orbit_svd" if kind == "orbit" else "list1_svd"
    id_a = "orbit_id" if kind == "orbit" else "case_id"
    max_r = max(int(ranks[getattr(s, id_a)]) for s in steps)
    max_rows = max(
        int(s.tiled_tbox_idx.size) if (svd_tb > 1 and s.tiled_tbox_idx is not None)
        else int(s.n_pairs)
        for s in steps
    )
    return (
        svd_tb, svd_b[f"{pfx}_project"], svd_b[f"{pfx}_reconstruct"],
        pool.get("svd_tmp", (max_rows * max_r,), val_dt),
    )


def _exec_svd_step(
    step: Any, svd_tb: int, rk: int, val_dt: np.dtype[Any],
    proj_knl: Any, recon_knl: Any, svd_tmp: np.ndarray,
    src_arr: np.ndarray, u_fac: np.ndarray, v_fac: np.ndarray,
    u_acc: np.ndarray, n_tboxes: int, *,
    orbit_ctx: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> None:
    """Run tiled or untiled SVD project+reconstruct for one orbit or stream step."""
    if svd_tb > 1 and step.tiled_tbox_idx is not None:
        tb_s = step.tiled_tbox_idx.reshape(-1, svd_tb)
        sb_s = step.tiled_sbox_idx.reshape(-1, svd_tb)
        sc_s, u_use = step.tiled_scale.reshape(-1, svd_tb), u_acc
    else:
        tb_s, sb_s = step.tbox_idx.reshape(-1, 1), step.sbox_idx.reshape(-1, 1)
        sc_s, u_use = step.scale.reshape(-1, 1), u_acc[:n_tboxes]
    if np.dtype(sc_s.dtype) != val_dt:
        sc_s = np.ascontiguousarray(sc_s, dtype=val_dt)
    tmp_v = svd_tmp[: sb_s.shape[0] * svd_tb * rk].reshape(sb_s.shape[0], svd_tb, rk)
    p_kw: dict[str, Any] = {
        "n_src": int(src_arr.shape[1]), "n_rank": rk, "src_l2": src_arr,
        "sbox_idx": sb_s, "scale": sc_s, "tmp": tmp_v,
    }
    r_kw: dict[str, Any] = {
        "n_rank": rk, "n_tgt": int(u_acc.shape[1]), "tmp": tmp_v,
        "tbox_idx": tb_s, "u_H": u_use,
    }
    if orbit_ctx is not None:
        s_perm, src_par, tgt_par = orbit_ctx
        p_kw.update(
            b_code=step.b_code, U_orb=u_fac, src_perm=s_perm, src_par=src_par
        )
        r_kw.update(b_code=step.b_code, V_orb=v_fac, tgt_par=tgt_par)
    else:
        p_kw["U_case"], r_kw["V_case"] = u_fac, v_fac
    proj_knl(**p_kw)
    recon_knl(**r_kw)


def _make_fp16_unpacker(
    pool: _ncb.HostScratchPool, name: str, shape: tuple[int, int],
    bits_map: Mapping[int, np.ndarray] | None,
    scales_map: Mapping[int, np.ndarray] | None,
) -> Callable[[int], np.ndarray] | None:
    """Return stateful FP16 matrix unpacker caching the last unpacked key."""
    if bits_map is None or scales_map is None:
        return None
    state: list[Any] = [None, None]

    def _get(key: int) -> np.ndarray:
        """Unpack FP16 matrix *key* into scratch buffer if not already resident."""
        if state[0] is None:
            state[0] = pool.get(name, shape, np.float32)
        if state[1] != key:
            _unpack_fp16_col_scaled_knl()(
                in_bits=bits_map[key], col_scales=scales_map[key], out=state[0]
            )
            state[1] = key
        return state[0]

    return _get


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
    n_src, n_tgt = int(src_arr.shape[1]), int(u_h.shape[1])
    tables = _get_orbit_tables_host(queue, orbit_tables)
    plan = _get_orbit_plan_host(queue, orbit_plan)
    pool = _ncb.keep_pool(plan.scratch)
    _ncb.zero_array_native_c(u_h)
    if not plan.steps_by_tgt_tf:
        return u_h
    core = _pde_core_bundle(val_dt.str)
    src_sgn_lut, tgt_sgn_lut = tables.get_sign_luts(val_dt)
    pack_knl, tail_knl = core["orbit_pack_src"], core["orbit_gemm_tail"]
    tb_g, th_g = (8 if val_dt == np.dtype(np.float32) else 6), 16
    n_gh, h_main, h_rem = n_tgt // th_g, (n_tgt // th_g) * th_g, n_tgt % th_g
    gemm_knl = core[f"orbit_gemm_{tb_g}_{th_g}"] if n_gh > 0 else None
    svd_steps = [
        s for _, grp in plan.steps_by_tgt_tf for s in grp
        if s.orbit_id in tables.svd_ranks and int(tables.svd_ranks[s.orbit_id]) > 0
    ]
    svd_tb, svd_proj, svd_recon, svd_tmp = (
        _prepare_svd_workspace(
            svd_steps, tables.svd_ranks, plan, int(u_h.shape[0]), val_dt, pool,
            kind="orbit",
        )
        if (svd_steps and tables.svd_orbs) else (1, None, None, None)
    )
    u_pi = (
        pool.get("u_pi", u_h.shape, val_dt)
        if any(tf_id != 0 for tf_id, _ in plan.steps_by_tgt_tf) else None
    )
    fp16_get = _make_fp16_unpacker(
        pool, "fp16_orb", (n_src, n_tgt), tables.fp16_bits, tables.fp16_scales
    )

    for tf_id, steps in plan.steps_by_tgt_tf:
        if tf_id == 0:
            u_acc = u_h
        else:
            assert u_pi is not None
            _ncb.zero_array_native_c(u_pi)
            u_acc = u_pi
        for step in steps:
            oid, s_perm = step.orbit_id, tables.src_perm_rows[step.perm_idx]
            if oid in tables.svd_ranks:
                if (rk := int(tables.svd_ranks[oid])) > 0:
                    assert tables.svd_orbs is not None and svd_tmp is not None
                    _exec_svd_step(
                        step, svd_tb, rk, val_dt, svd_proj, svd_recon, svd_tmp,
                        src_arr, *tables.svd_orbs[oid], u_acc, plan.n_tboxes,
                        orbit_ctx=(s_perm, tables.src_par, tables.tgt_par),
                    )
                continue
            if tables.T_orbits is not None and oid in tables.T_orbits:
                t_orb = tables.T_orbits[oid]
            elif tables.T_orbits_packed is not None:
                t_orb = tables.T_orbits_packed[oid]
            else:
                assert fp16_get is not None
                t_orb = fp16_get(oid)
            bc_i, n_p = int(step.b_code) & 7, int(step.n_pairs)
            x_pk = pool.get("x_pack", (n_p, n_src), val_dt)
            pack_knl(
                src_l2=src_arr, src_perm=s_perm, src_sgn=src_sgn_lut[bc_i],
                sbox_idx=step.sbox_idx, scale=step.scale, x_packed=x_pk,
            )
            u_v, t_sgn = u_acc[: plan.n_tboxes], tgt_sgn_lut[bc_i]
            n_fg, p_m = n_p // tb_g, (n_p // tb_g) * tb_g
            if gemm_knl is not None and n_fg > 0:
                gemm_knl(
                    n_gh=n_gh, x_packed=x_pk[:p_m].reshape(n_fg, tb_g, n_src),
                    t_orb=t_orb, tgt_sgn=t_sgn,
                    tbox_idx=step.tbox_idx[:p_m].reshape(n_fg, tb_g), u_h=u_v,
                )
                tails = [
                    t for t in (
                        (h_rem, h_main, slice(None, p_m)) if h_rem > 0 else None,
                        (n_tgt, 0, slice(p_m, None)) if p_m < n_p else None,
                    ) if t is not None
                ]
            else:
                tails = [(n_tgt, 0, slice(None))]
            for nh, hoff, sl in tails:
                tail_knl(
                    n_h=nh, h_offset=hoff, x_packed=x_pk[sl], t_orb=t_orb,
                    tgt_sgn=t_sgn, tbox_idx=step.tbox_idx[sl], u_h=u_v,
                )
        if tf_id != 0:
            assert u_pi is not None and tables.tgt_perm_mats[tf_id] is not None
            run_parity_matvec_native_c(
                u_pi[: plan.n_tboxes], tables.tgt_perm_mats[tf_id],
                u_h[: plan.n_tboxes], src_idx=plan.box_range,
                dst_idx=plan.box_range, accumulate=True,
            )
    _maybe_add_disp_mass_native_c(
        u_h, plan.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
    )
    return u_h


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
    splan = _mirror_stream_plan(queue, stream_plan)
    if not splan.steps:
        return u_h
    val_dt, pool = np.dtype(u_h.dtype), _ncb.keep_pool(splan.scratch)
    src_arr = np.ascontiguousarray(src_l2, dtype=val_dt)
    n_src, n_tgt, ranks = int(src_arr.shape[1]), int(u_h.shape[1]), svd_ranks or {}
    dense_steps = [s for s in splan.steps if s.case_id not in ranks]
    svd_steps = [
        s for s in splan.steps if s.case_id in ranks and int(ranks[s.case_id]) > 0
    ]
    if dense_steps:
        case_knl = _pde_core_bundle(val_dt.str)["stream_case_list1"]
        u_flat = u_h[: splan.n_tboxes]
        fp16_get = _make_fp16_unpacker(
            pool, "fp16_case", (n_src, n_tgt), fp16_bits_host, fp16_scales_host
        )
        for step in dense_steps:
            if fp16_get is not None:
                t_case = fp16_get(step.case_id)
            else:
                assert t_cases_host is not None
                t_case = np.ascontiguousarray(t_cases_host[step.case_id], val_dt)
            sc = (
                step.scale if np.dtype(step.scale.dtype) == val_dt
                else np.ascontiguousarray(step.scale, dtype=val_dt)
            )
            case_knl(
                n_src=n_src, n_tgt=n_tgt, src_l2=src_arr, T_case=t_case,
                tbox_idx=step.tbox_idx, sbox_idx=step.sbox_idx, scale=sc, u_H=u_flat,
            )
    if svd_steps:
        assert svd_factors_host is not None
        svd_tb, proj_knl, recon_knl, svd_tmp = _prepare_svd_workspace(
            svd_steps, ranks, splan, int(u_h.shape[0]), val_dt, pool, kind="list1"
        )
        for step in svd_steps:
            _exec_svd_step(
                step, svd_tb, int(ranks[step.case_id]), val_dt, proj_knl, recon_knl,
                svd_tmp, src_arr, *svd_factors_host[step.case_id], u_h,
                splan.n_tboxes,
            )
    _maybe_add_disp_mass_native_c(
        u_h, splan.n_tboxes, box_disp_mass, csr_starts, pair_sbox, n_pairs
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
        u_h, int(u_h.shape[0]), box_disp_mass, starts, sbox_i32, n_pairs
    )
    return u_h


__all__ = [
    "run_box_disp_mass_native_c", "run_compressed_list1_csr_native_c",
    "run_extract_modes_native_c", "run_octant_butterfly_scatter_native_c",
    "run_orbit_resident_list1_native_c", "run_parity_matvec_native_c",
    "run_stream_plan_list1_native_c", "run_verify_canonical_weights_native_c",
]
