# SPDX-License-Identifier: MIT
"""Unified checked CPU/GPU OpenCL and StageBundle C schedules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle

from volumential._runtime.schedule import nat_size_handle, parallel_1d, parallel_2d
from volumential.fmm.pde_conforming.kernels import _ops as _o, _outer_ops as _oo
from volumential.fmm.pde_conforming.kernels._plans import _noop_marker


class _LaunchCompatSchedule(Schedule):
    """Genuine :class:`~loopty.Schedule` subclass adapting legacy launch kwargs."""

    _compat_inner: Schedule
    _compat_adapt: Callable[[dict[str, Any]], dict[str, Any] | None] | None
    _compat_spec_fn: Callable[..., Schedule] | None
    _compat_noop_key: str

    @classmethod
    def wrap(
        cls, inner: Schedule,
        adapt_fn: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        *, specialize_fn: Callable[..., Schedule] | None = None,
        noop_target_key: str = "u_H",
    ) -> _LaunchCompatSchedule:
        """Wrap *inner* with optional launch-kwarg and specialization adapters."""
        obj = object.__new__(cls)
        obj.__dict__.update(inner.__dict__)
        obj._compat_inner, obj._compat_adapt = inner, adapt_fn
        obj._compat_spec_fn, obj._compat_noop_key = specialize_fn, noop_target_key
        return obj

    def specialize(self, mapping: Any = None, /, **kwargs: Any) -> Schedule:
        """Return a specialized schedule preserving compatibility adapters."""
        if self._compat_spec_fn is not None:
            return self._compat_spec_fn(**{**(mapping or {}), **kwargs})
        inner = (
            self._compat_inner.specialize(mapping, **kwargs)
            if mapping is not None else self._compat_inner.specialize(**kwargs)
        )
        return _LaunchCompatSchedule.wrap(
            inner, self._compat_adapt, noop_target_key=self._compat_noop_key
        )

    def launch(
        self, queue: Any, *args: Any, wait_for: Sequence[Any] | None = None,
        checking_once: Sequence[str] = (), auto_events: bool = True, **kwargs: Any,
    ) -> Any:
        """Adapt legacy kwargs (if any) and launch the underlying schedule."""
        if self._compat_adapt is not None:
            if (adapted := self._compat_adapt(dict(kwargs))) is None:
                tgt = kwargs.get(self._compat_noop_key, next(iter(kwargs.values())))
                return _noop_marker(queue, tgt, wait_for)
            kwargs = adapted
        return self._compat_inner.launch(
            queue, *args, wait_for=wait_for, checking_once=checking_once,
            auto_events=auto_events, **kwargs,
        )


def _spec_k(kern: Any, val_dtype: Any = None, **kw: Any) -> Any:
    if val_dtype is not None:
        kw["T_val"] = np.dtype(val_dtype)
    return kern.specialize(**kw) if kw else kern


def _named(fn: Any, kern: Any, name: str | None = None, pfx: str = "") -> Any:
    fn.__name__ = fn.__qualname__ = name or f"{kern.__name__}_schedule"
    fn.__doc__ = f"Build {pfx}OpenCL schedule for ``{kern.__name__}``."
    fn.__module__ = __name__
    return fn


def _make_par(
    kern: Any, oa: str, ia: str | None = None, *,
    allow_auto: bool = True, cpu_expand: bool = False,
) -> Any:
    o_l = getattr(kern, oa)
    if ia is None:
        return _named(lru_cache(32)(lambda tk="auto", wg=1: parallel_1d(
            kern, o_l, tk, wg
        )), kern)
    i_l = getattr(kern, ia)
    if cpu_expand:
        @lru_cache(64)
        def _ce(tk: str = "cpu", wg: int = 1, owg: int = 1) -> Schedule:
            return (
                Schedule(kern, target="opencl").expand_reduction(kern.u_H)
                .on_groups(o_l) if tk == "cpu"
                else parallel_2d(kern, o_l, i_l, tk, wg, owg)
            )
        return _named(_ce, kern)
    if allow_auto:
        return _named(lru_cache(64)(lambda tk="auto", wg=1, owg=1: parallel_2d(
            kern, o_l, i_l, tk, wg, owg
        )), kern)
    return _named(lru_cache(32)(lambda tk, wg=1, owg=1: parallel_2d(
        kern, o_l, i_l, tk, wg, owg, allow_auto=False
    )), kern)


def _make_pblk_gemm(kern: Any) -> Any:
    @lru_cache(32)
    def _fn(tile_b: int = 8, wg_size: int = 64) -> Schedule:
        if (tb := int(tile_b)) < 1 or (wg := int(wg_size)) < 1:
            raise ValueError(f"tile_b/wg_size must be >= 1, got {(tb, wg)!r}")
        k = kern.specialize(tile_b=tb)
        return (
            Schedule(k, target="opencl").set_memory(k.y, "private").split(k.r, wg)
            .on_groups(k.g, axis=0).on_groups(k.s, axis=1)
            .on_groups(k.r.outer, axis=2).on_items(k.r.inner, axis=0)
            .unroll(k.bi0).unroll(k.bi).unroll(k.bi_o)
        )
    return _named(_fn, kern, pfx="GPU ")


def _build_tiled_box(
    kern: Any, col: str, tile_b: int, wg_size: int, vdt: Any, tk: str = "gpu"
) -> Schedule:
    if (tb := int(tile_b)) < 1 or (tk != "cpu" and int(wg_size) < 1):
        raise ValueError(f"tile_b/wg_size must be >= 1, got {(tile_b, wg_size)!r}")
    k = _spec_k(kern, vdt, tile_b=tb)
    s = Schedule(k, target="opencl").set_memory(k.y, "private")
    if tk == "cpu":
        s = s.on_groups(k.g)
    else:
        c = getattr(k, col)
        s = s.split(c, int(wg_size)).on_groups(k.g, axis=0).on_groups(
            c.outer, axis=1
        ).on_items(c.inner, axis=0)
    return s.unroll(k.bi0).unroll(k.bi).unroll(k.bi_out)


def _make_tiled_box(kern: Any, col: str, *, gpu_only: bool = False) -> Any:
    if gpu_only:
        @lru_cache(64)
        def _g(tb: int = 8, wg: int = 64, *, val_dtype: Any = None) -> Schedule:
            return _build_tiled_box(kern, col, tb, wg, val_dtype)
        return _named(_g, kern, pfx="tiled ")

    @lru_cache(64)
    def _cg(
        tk: str = "gpu", tb: int = 8, wg: int = 64, *, val_dtype: Any = None
    ) -> Schedule:
        return _build_tiled_box(kern, col, tb, wg, val_dtype, tk)
    return _named(_cg, kern, pfx="tiled ")


def _make_tail_tiled(
    kern: Any, col: str, name: str, nk: str, ok: str, nat: str,
    slices: tuple[tuple[str, int], ...], *, noop_key: str = "u_H",
) -> Any:
    def _adapt(kw: dict[str, Any]) -> dict[str, Any] | None:
        if nk in kw or ok in kw:
            if (nv := int(kw.pop(nk, kw[nat]))) <= 0:
                return None
            off = int(kw.pop(ok, 0))
            kw[nat], sl = nv, slice(off, off + nv)
            for an, nd in slices:
                kw[an] = kw[an][(slice(None),) * (nd - 1) + (sl,)]
        return kw

    @lru_cache(64)
    def _fn(tb: int = 8, wg: int = 64, *, val_dtype: Any = None) -> Schedule:
        return _LaunchCompatSchedule.wrap(
            _build_tiled_box(kern, col, tb, wg, val_dtype),
            _adapt, noop_target_key=noop_key,
        )
    return _named(_fn, kern, name, "GPU tail ")


def _make_outer_gpu(
    kern: Any, col_grp: str, *, has_sb: bool = False, batch_k: bool = False
) -> Any:
    @lru_cache(64)
    def _fn(
        tb: int = 4 if batch_k else 8, th: int = 2, wg: int = 32, *,
        val_dtype: Any = None,
    ) -> Schedule:
        if min(int(tb), int(th), int(wg)) < 1:
            raise ValueError(f"tile/wg params must be >= 1: {(tb, th, wg)!r}")
        k = _spec_k(
            kern, val_dtype, **{"tile_k" if batch_k else "tile_b": int(tb)},
            tile_h=int(th), wg_h=int(wg),
        )
        s = Schedule(k, target="opencl").set_memory(k.acc, "private")
        axes = (
            (k.b, k.kg, k.gh) if batch_k
            else ((k.g, k.sb, getattr(k, col_grp)) if has_sb
                  else (k.g, getattr(k, col_grp)))
        )
        for i, ax in enumerate(axes):
            s = s.on_groups(ax, axis=i)
        s = s.on_items(k.lh, axis=0)
        for u in (k.bi0, k.hi0, k.bi, k.hi, k.bi_o, k.hi_o):
            s = s.unroll(u)
        return s
    return _named(_fn, kern, pfx="2D outer GPU ")


def _make_2d_gemm(kern: Any, g0: str, g1: str, has_rem: bool) -> Any:
    @lru_cache(64)
    def _fn(
        rm: int = 4, wm: int = 16, rn: int = 4, wn: int = 16, bk: int = 16, *,
        val_dtype: Any = None,
    ) -> Schedule:
        vals = (int(rm), int(wm), int(rn), int(wn), int(bk))
        if min(vals) < 1 or vals[4] > min(vals[1], vals[3]):
            raise ValueError(f"invalid GEMM tile params: {vals!r}")
        k = _spec_k(
            kern, val_dtype,
            **dict(zip(("reg_m", "wg_m", "reg_n", "wg_n", "bk"), vals, strict=True)),
        )
        en, em = ((k.ln_r,), (k.lm_r,)) if has_rem else ((), ())
        eu = (k.r_r, k.c_r) if has_rem else ()
        s = (
            Schedule(k, target="opencl")
            .contract(k.a_loc, memory="local", pad=(0, 1))
            .contract(k.b_loc, memory="local", pad=(0, 1))
            .on_groups(getattr(k, g0), axis=0).on_groups(getattr(k, g1), axis=1)
            .on_items(k.ln0, k.ln_a, k.ln_b, k.ln_c, *en, k.ln_w, axis=0)
            .on_items(k.lm0, k.lm_a, k.lm_b, k.lm_c, *em, k.lm_w, axis=1)
        )
        for u in (k.r0, k.c0, k.r_a, k.c_b, k.r_c, k.c_c, *eu, k.r_w, k.c_w):
            s = s.unroll(u)
        return s
    return _named(_fn, kern, pfx="2D GEMM ")


@lru_cache(64)
def _build_scaled_2d(
    kern: Any, sc_name: str, sc_ax: int, oa: str, ia: str,
    tk: str, wg: int, owg: int, acc: bool, vdt: str | None, odt: str | None,
) -> Schedule:
    sp: dict[str, Any] = {**({"accumulate": False} if sc_ax == 1 else {})}
    if vdt is not None:
        sp["T_val"] = np.dtype(vdt)
    if odt is not None:
        sp["T_out"] = np.dtype(odt)
    base = Schedule(kern.specialize(**sp) if sp else kern, target="opencl")
    if sc_ax == 1:
        s = (
            base.scale_output((sc_name, (1, np.dtype(vdt))), accumulate=bool(acc))
            if vdt is not None
            else base.scale_output(sc_name, axis=1, accumulate=bool(acc))
        )
    else:
        s = base.scale_output(sc_name, axis=0)
    if tk in ("auto", "cpu"):
        return s.parallel_for((s.loop(oa), s.loop(ia)), device=tk)
    if tk != "gpu" or int(wg) < 1 or int(owg) < 1:
        raise ValueError(f"invalid transform_kind/wg: {(tk, wg, owg)!r}")
    return s.parallel_for((s.loop(oa), s.loop(ia)), local_size=(int(owg), int(wg)))


def _make_scaled_2d(
    kern: Any, sc_name: str, sc_ax: int, oa: str, ia: str, name: str
) -> Any:
    @lru_cache(64)
    def _fn(tk: str = "auto", wg: int = 1, owg: int = 1) -> Schedule:
        return _LaunchCompatSchedule.wrap(
            _build_scaled_2d(
                kern, sc_name, sc_ax, oa, ia, tk, wg, owg, False, None, None
            ),
            specialize_fn=lambda **kw: _build_scaled_2d(
                kern, sc_name, sc_ax, oa, ia, tk, wg, owg,
                bool(kw.get("accumulate", False)),
                np.dtype(kw["T_val"]).str if "T_val" in kw else None,
                np.dtype(kw["T_out"]).str if "T_out" in kw else None,
            ),
        )
    return _named(_fn, kern, name)


def _adapt_flat_kwargs(kw: dict[str, Any], *, orbit: bool) -> dict[str, Any] | None:
    for nm in ("tbox_idx", "sbox_idx", "scale"):
        if (arr := kw.get(nm)) is not None and arr.ndim == 2:
            kw[nm] = arr.reshape(-1)
    keys = ("n_h", "h_offset") if orbit else ("n_h", "t_h_offset", "u_h_offset")
    if not any(k in kw for k in keys):
        return kw
    if (nv := int(kw.pop("n_h", kw["n_tgt"]))) <= 0:
        return None
    if orbit:
        off = int(kw.pop("h_offset", 0))
        sl_t = sl_u = slice(off, off + nv)
        kw["T_orb"], kw["tgt_par"], kw["u_H"] = (
            kw["T_orb"][:, sl_t], kw["tgt_par"][sl_t], kw["u_H"][:, sl_u]
        )
    else:
        to, uo = int(kw.pop("t_h_offset", 0)), int(kw.pop("u_h_offset", 0))
        kw["T_case"], kw["u_H"] = (
            kw["T_case"][:, to : to + nv], kw["u_H"][:, uo : uo + nv]
        )
    kw["n_tgt"] = nv
    return kw


def _peeled_flat_sched(
    kern: Any, tk: str, tb: int, wg: int, vdt: Any, *, orbit: bool
) -> Schedule:
    if int(tb) < 1 or (tk != "cpu" and int(wg) < 1):
        raise ValueError(f"tile_b/wg_size must be >= 1, got {(tb, wg)!r}")
    k = _spec_k(kern, vdt)
    s = Schedule(k, target="opencl")
    inner = (
        s.expand_reduction(k.u_H).split(k.b, int(tb), tail="peel")
        .on_groups(k.b.outer) if tk == "cpu" else (
            s.split(k.b, int(tb), tail="peel").split(k.h, int(wg))
            .on_groups(k.b.outer, axis=0).on_groups(k.h.outer, axis=1)
            .on_items(k.h.inner, axis=0)
        )
    )
    return _LaunchCompatSchedule.wrap(
        inner, lambda kw: _adapt_flat_kwargs(kw, orbit=orbit)
    )


@lru_cache(128)
def _build_simple_batch(
    kern: Any, tk: str, wg: int, sp: tuple[tuple[str, Any], ...],
    an: str, ax: int, sh: tuple[str, ...], on: str, inn: str | None, *,
    scale_out: str | None = None, cpu_on_batch: bool = True,
) -> Schedule:
    k = (
        kern.specialize(**{
            k_: np.dtype(v_) if isinstance(v_, str) and k_.startswith("T_") else v_
            for k_, v_ in sp
        }) if sp else kern
    )
    s = Schedule(k, target="opencl")
    if scale_out is not None:
        s = s.scale_output(scale_out, axis=0)
    s = s.batch(_o.n_rhs, axis_name=an, axis=ax, shared_arrays=sh)
    ol, bl = s.loop(on), s.loop(an)
    if inn is None:
        return (
            s.split(ol, max(1, int(wg))).on_groups(ol.outer, axis=0)
            .on_groups(bl, axis=1).on_items(ol.inner, axis=0)
            if tk == "gpu" else s.on_groups(ol)
        )
    il = s.loop(inn)
    if tk == "gpu":
        return (
            s.split(il, max(1, int(wg))).on_groups(ol, axis=0)
            .on_groups(bl, axis=1).on_groups(il.outer, axis=2)
            .on_items(il.inner, axis=0)
        )
    return (
        s.on_groups(ol, axis=0).on_groups(bl, axis=1)
        if cpu_on_batch else s.on_groups(ol, axis=0)
    )


def _make_simple_batch(
    kern: Any, an: str, ax: int, sh: tuple[str, ...], on: str, inn: str | None,
    name: str, *, scale_out: str | None = None, cpu_on_batch: bool = True,
) -> Any:
    @lru_cache(64)
    def _fn(tk: str = "cpu", wg: int = 32) -> Schedule:
        def _bld(kw: dict[str, Any]) -> Schedule:
            sp = tuple(
                (k, np.dtype(v).str if isinstance(v, np.dtype) or (
                    isinstance(v, type) and issubclass(v, np.generic)
                ) else v) for k, v in sorted(kw.items())
            )
            return _build_simple_batch(
                kern, tk, wg, sp, an, ax, sh, on, inn,
                scale_out=scale_out, cpu_on_batch=cpu_on_batch,
            )
        return _LaunchCompatSchedule.wrap(
            _bld({}), specialize_fn=lambda **kw: _bld(kw)
        )
    return _named(_fn, kern, name, "batched ")


def _build_orbit_batch(
    kern: Any, sh: tuple[str, ...], on: str, tk: str, tile_k: int, wg: int,
    vdt: Any, *, svd_col: str | None = None,
) -> Schedule:
    if (tk_i := int(tile_k)) < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    k = _spec_k(kern, vdt, **({"tile_b": 1} if svd_col else {}))
    an = "rhs" if svd_col else "k"
    sb = Schedule(k, target="opencl").batch(
        _o.n_rhs, axis_name=an, axis=0, shared_arrays=sh
    )
    rl, cl = sb.loop(an), sb.loop(svd_col or "h")
    s = (
        sb.set_memory(sb.source.y, "private") if svd_col
        else (sb.expand_reduction(sb.source.u_H) if tk != "gpu" else sb)
    ).split(rl, tk_i, tail="peel")
    if tk == "gpu":
        return (
            s.split(cl, max(1, int(wg))).on_groups(sb.loop(on), axis=0)
            .on_groups(rl.outer, axis=1).on_groups(cl.outer, axis=2)
            .on_items(cl.inner, axis=0)
        )
    return s.on_groups(sb.loop(on), axis=0).on_groups(rl.outer, axis=1)


def _make_orbit_batch(
    kern: Any, sh: tuple[str, ...], on: str, name: str,
    *, svd_col: str | None = None,
) -> Any:
    @lru_cache(64)
    def _fn(
        tk: str = "gpu", tile_k: int = 4, wg: int = 64, *, val_dtype: Any = None
    ) -> Schedule:
        return _build_orbit_batch(
            kern, sh, on, tk, tile_k, wg, val_dtype, svd_col=svd_col
        )
    return _named(_fn, kern, name, "batched ")


# Static schedule bindings
pde_box_disp_mass_schedule = _make_par(_o.pde_box_disp_mass, "b")
pde_compressed_list1_add_disp_schedule = _make_par(
    _o.pde_compressed_list1_add_disp, "ti"
)
pde_extract_modes_schedule = _make_par(_o.pde_extract_modes, "b", "m")
pde_zero_2d_schedule = _make_par(_o.pde_zero_2d, "b", "h")
pde_direct_add_l2p_schedule = _make_par(_o.pde_direct_add_l2p, "b", "h")
pde_gather_scale_slice_schedule = _make_par(_o.pde_gather_scale_slice, "b", "k")
pde_unpack_fp16_col_scaled_schedule = _make_par(
    _o.pde_unpack_fp16_col_scaled, "m", "h", allow_auto=False
)
pde_octant_butterfly_scatter_schedule = _make_par(
    _o.pde_octant_butterfly_scatter, "b", "t"
)
pde_parity_matvec_schedule = _make_par(_o.pde_parity_matvec, "b", "r")
pde_parity_matvec_box_scale_schedule = _make_par(
    _o.pde_parity_matvec_box_scale, "b", "r"
)
pde_parity_block_gemm_gpu_schedule = _make_pblk_gemm(_o.pde_parity_block_gemm_gpu)
pde_parity_block_gemm_box_scale_gpu_schedule = _make_pblk_gemm(
    _o.pde_parity_block_gemm_box_scale_gpu
)
pde_compressed_list1_csr_schedule = _make_par(
    _o.pde_compressed_list1_csr, "ti", "h", cpu_expand=True
)
pde_stream_case_list1_schedule = _make_par(
    _o.pde_stream_case_list1, "b", "h", cpu_expand=True
)
pde_orbit_list1_csr_schedule = _make_par(
    _o.pde_orbit_list1_csr, "ti", "h", cpu_expand=True
)
pde_orbit_list1_flat_schedule = _make_par(
    _o.pde_orbit_list1_flat, "b", "h", cpu_expand=True
)
pde_compressed_list1_gpu_tiled_schedule = _make_tiled_box(
    _o.pde_compressed_list1_gpu_tiled, "h", gpu_only=True
)
pde_list1_svd_project_schedule = _make_tiled_box(_o.pde_list1_svd_project, "k")
pde_list1_svd_reconstruct_schedule = _make_tiled_box(
    _o.pde_list1_svd_reconstruct, "h"
)
pde_orbit_list1_svd_project_schedule = _make_tiled_box(
    _o.pde_orbit_list1_svd_project, "k"
)
pde_orbit_list1_svd_reconstruct_schedule = _make_tiled_box(
    _o.pde_orbit_list1_svd_reconstruct, "h"
)
pde_compressed_list1_gpu_outer_schedule = _make_outer_gpu(
    _oo.pde_compressed_list1_gpu_outer, "gh", has_sb=True
)
pde_stream_case_list1_outer_gpu_schedule = _make_outer_gpu(
    _oo.pde_stream_case_list1_outer_gpu, "gh"
)
pde_list1_svd_project_outer_gpu_schedule = _make_outer_gpu(
    _oo.pde_list1_svd_project_outer_gpu, "gk"
)
pde_list1_svd_reconstruct_outer_gpu_schedule = _make_outer_gpu(
    _oo.pde_list1_svd_reconstruct_outer_gpu, "gh"
)
pde_orbit_list1_outer_gpu_schedule = _make_outer_gpu(
    _oo.pde_orbit_list1_outer_gpu, "gh"
)
pde_orbit_list1_batch_outer_gpu_schedule = _make_outer_gpu(
    _oo.pde_orbit_list1_batch_outer_gpu, "gh", batch_k=True
)
pde_compressed_list1_gpu_tiled_tail_schedule = _make_tail_tiled(
    _o.pde_compressed_list1_gpu_tiled, "h",
    "pde_compressed_list1_gpu_tiled_tail_schedule",
    "n_h", "h_offset", "n_tgt", (("T_cases_T", 3), ("u_H", 2)),
)
pde_list1_svd_project_tail_gpu_schedule = _make_tail_tiled(
    _o.pde_list1_svd_project, "k", "pde_list1_svd_project_tail_gpu_schedule",
    "n_k", "k_offset", "n_rank", (("U_case", 2), ("tmp", 3)), noop_key="tmp",
)
pde_list1_svd_reconstruct_tail_gpu_schedule = _make_tail_tiled(
    _o.pde_list1_svd_reconstruct, "h",
    "pde_list1_svd_reconstruct_tail_gpu_schedule",
    "n_h", "h_offset", "n_tgt", (("V_case", 2), ("u_H", 2)),
)
pde_stream_case_list1_gemm_schedule = _make_2d_gemm(
    _o.pde_stream_case_list1_gemm, "gh", "g", True
)
pde_dense_gemm_gpu_schedule = _make_2d_gemm(
    _o.pde_dense_gemm_gpu, "gn", "gm", False
)
pde_extract_modes_box_scale_schedule = _make_scaled_2d(
    _o.pde_extract_modes, "box_scale", 0, "b", "m",
    "pde_extract_modes_box_scale_schedule",
)
pde_parity_matvec_out_scale_schedule = _make_scaled_2d(
    _o.pde_parity_matvec, "out_scale", 1, "b", "r",
    "pde_parity_matvec_out_scale_schedule",
)
pde_extract_modes_batch_box_scale_schedule = _make_simple_batch(
    _o.pde_extract_modes, "k", 0, ("mode_idx", "box_scale"), "b", "m",
    "pde_extract_modes_batch_box_scale_schedule",
    scale_out="box_scale", cpu_on_batch=False,
)
pde_box_disp_mass_batch_schedule = _make_simple_batch(
    _o.pde_box_disp_mass, "k", 0, ("disp_w_src", "box_scale"), "b", None,
    "pde_box_disp_mass_batch_schedule",
)
pde_compressed_list1_add_disp_batch_schedule = _make_simple_batch(
    _o.pde_compressed_list1_add_disp, "k", -1, ("pair_sbox",), "ti", None,
    "pde_compressed_list1_add_disp_batch_schedule",
)
pde_direct_add_l2p_batch_schedule = _make_simple_batch(
    _o.pde_direct_add_l2p, "k", 0, ("tgt_pos", "loc_idx", "h_scale"), "b", "h",
    "pde_direct_add_l2p_batch_schedule",
)
pde_gather_scale_slice_batch_schedule = _make_simple_batch(
    _o.pde_gather_scale_slice, "rhs", 0, ("loc_idx", "slice_scale"), "b", "k",
    "pde_gather_scale_slice_batch_schedule",
)
pde_orbit_list1_batch_tiled_schedule = _make_orbit_batch(
    _o.pde_orbit_list1_flat, _o._ORBIT_FLAT_SHARED, "b",
    "pde_orbit_list1_batch_tiled_schedule",
)
pde_orbit_list1_batch_svd_project_schedule = _make_orbit_batch(
    _o.pde_orbit_list1_svd_project,
    ("U_orb", "src_perm", "src_par", "sbox_idx", "scale"), "g",
    "pde_orbit_list1_batch_svd_project_schedule", svd_col="k",
)
pde_orbit_list1_batch_svd_reconstruct_schedule = _make_orbit_batch(
    _o.pde_orbit_list1_svd_reconstruct, ("V_orb", "tgt_par", "tbox_idx"), "g",
    "pde_orbit_list1_batch_svd_reconstruct_schedule", svd_col="h",
)


@lru_cache(32)
def pde_verify_canonical_weights_schedule(
    transform_kind: str = "cpu", wg_size: int = 64, *,
    n_slots: int | None = None, is_complex: bool = False,
) -> Schedule:
    """Build a checked fixed-grid schedule for ``pde_verify_canonical_weights``."""
    slots = (
        (64 if transform_kind == "cpu" else 256)
        if n_slots is None else int(n_slots)
    )
    if not (1 <= slots <= 1024):
        raise ValueError(f"n_slots must be in [1, 1024], got {slots!r}")
    if transform_kind == "cpu":
        k = _o.pde_verify_canonical_weights.specialize(
            n_slots=slots, n_lanes=1, is_complex=bool(is_complex)
        )
        return Schedule(k, target="opencl").on_groups(k.slot)
    if (wg := int(wg_size)) < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    k = _o.pde_verify_canonical_weights.specialize(
        n_slots=slots, n_lanes=wg, is_complex=bool(is_complex)
    )
    return (
        Schedule(k, target="opencl").split(k.lane, wg).on_groups(k.slot, axis=0)
        .on_groups(k.lane.outer, axis=1).on_items(k.lane.inner, axis=0)
    )


@lru_cache(8)
def pde_compressed_list1_cpu_tiled_schedule(tile_b: int = 4) -> Schedule:
    """Build a checked CPU register-tiled schedule for shared-stencil List 1."""
    if (tb := int(tile_b)) < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    k = _o.pde_compressed_list1_cpu_tiled.specialize(tile_b=tb)
    return Schedule(k, target="opencl").on_groups(k.g).unroll(k.bi)


@lru_cache(64)
def pde_compressed_list1_local_gpu_schedule(
    n_src_cap: int, n_tgt_cap: int, wg_size: int = 64
) -> Schedule:
    """Build a checked cooperative ``__local`` OpenCL GPU schedule for List 1."""
    sc, tc, wg = int(n_src_cap), int(n_tgt_cap), int(wg_size)
    if min(sc, tc, wg) < 1 or sc <= wg or tc <= wg:
        raise ValueError(f"invalid local List 1 caps/wg: {(sc, tc, wg)!r}")
    k = _o.pde_compressed_list1_local_gpu
    return (
        Schedule(k, target="opencl").expand_reduction(k.y_loc, over=k.h)
        .assume(nat_size_handle(k, "n_src") <= sc)
        .assume(nat_size_handle(k, "n_tgt") <= tc)
        .set_memory(k.y_loc, "local")
        .contract(k.x_loc, lambda bi, p, s: s, memory="local").on_groups(k.bi)
        .split(k.h0, wg).split(k.ms, wg).split(k.h, wg).split(k.h_out, wg)
        .on_items(k.h0.inner, k.ms.inner, k.h.inner, k.h_out.inner, axis=0)
    )


@lru_cache(64)
def pde_stream_case_list1_tiled_schedule(
    tile_b: int = 8, wg_size: int = 64, *, val_dtype: Any = None
) -> Schedule:
    """Build a checked zero-barrier GPU tiled schedule for single-case List 1."""
    return _peeled_flat_sched(
        _o.pde_stream_case_list1, "gpu", tile_b, wg_size, val_dtype, orbit=False
    )


@lru_cache(64)
def pde_orbit_list1_tiled_schedule(
    transform_kind: str = "gpu", tile_b: int = 8, wg_size: int = 64, *,
    val_dtype: Any = None,
) -> Schedule:
    """Build checked CPU/GPU peeled tiled schedule over ``pde_orbit_list1_flat``."""
    return _peeled_flat_sched(
        _o.pde_orbit_list1_flat, transform_kind, tile_b, wg_size,
        val_dtype, orbit=True,
    )


@lru_cache(64)
def pde_octant_butterfly_scatter_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for batched butterfly scatter."""
    k = _oo.pde_octant_butterfly_scatter_batch
    s = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        return (
            s.split(k.t, max(1, int(wg_size))).on_groups(k.b, axis=0)
            .on_groups(k.k, axis=1).on_groups(k.t.outer, axis=2)
            .on_items(k.t.inner, axis=0)
        )
    return s.on_groups(k.b, axis=0).on_groups(k.k, axis=1)


@lru_cache(64)
def pde_orbit_list1_batch_csr_cpu_schedule(
    tile_k: int = 4, *, val_dtype: Any = None
) -> Schedule:
    """Build a checked CPU batched CSR schedule over ``pde_orbit_list1_csr``."""
    return _build_orbit_batch(
        _o.pde_orbit_list1_csr, _o._ORBIT_CSR_SHARED, "ti",
        "cpu", tile_k, 1, val_dtype,
    )


@lru_cache(64)
def pde_orbit_list1_batch_csr_gpu_schedule(
    tile_k: int = 4, wg_size: int = 64, *, val_dtype: Any = None
) -> Schedule:
    """Build a checked GPU batched CSR schedule over ``pde_orbit_list1_csr``."""
    return _build_orbit_batch(
        _o.pde_orbit_list1_csr, _o._ORBIT_CSR_SHARED, "ti",
        "gpu", tile_k, wg_size, val_dtype,
    )


@lru_cache(64)
def pde_stream_case_list1_batch_tiled_schedule(
    transform_kind: str = "gpu", tile_k: int = 4, wg_size: int = 64, *,
    val_dtype: Any = None,
) -> Schedule:
    """Build a checked CPU/GPU schedule for batched dense case List 1."""
    if (tk := int(tile_k)) < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    k = _spec_k(_oo.pde_stream_case_list1_batch_tiled, val_dtype, tile_k=tk)
    s = Schedule(k, target="opencl").set_memory(k.acc, "private").unroll(
        k.k0
    ).unroll(k.ki).unroll(k.ko)
    if transform_kind == "gpu":
        return (
            s.split(k.h, max(1, int(wg_size))).on_groups(k.b, axis=0)
            .on_groups(k.kg, axis=1).on_groups(k.h.outer, axis=2)
            .on_items(k.h.inner, axis=0)
        )
    return s.on_groups(k.b, axis=0).on_groups(k.kg, axis=1)


def pde_conforming_stage_bundle(
    val_dtype: np.dtype[Any] | type = np.float64, *, parallel: bool = True
) -> StageBundle:
    """Build a single-``cc`` :class:`~loopty.StageBundle` of core PDE CPU stages."""
    dt = np.dtype(val_dtype)
    def _p(s: Schedule, lp: Any) -> Schedule:
        return (s.parallel(lp) if parallel else s).with_host_isa()

    ke = _o.pde_extract_modes.specialize(T_val=dt)
    seb = Schedule(ke, target="c").scale_output("box_scale", axis=0)
    ksc = _o.pde_stream_case_list1.specialize(T_val=dt)
    ssc = Schedule(ksc, target="c").expand_reduction(ksc.u_H)
    if parallel:
        ssc = ssc.parallel(ksc.b)
    if not np.issubdtype(dt, np.complexfloating):
        ssc = ssc.simd(ksc.h)
    specs = (
        ("extract_modes", ke, "b"),
        ("box_disp_mass", _o.pde_box_disp_mass.specialize(T_val=dt), "b"),
        ("octant_butterfly_write", _o.pde_octant_butterfly_scatter.specialize(
            T_val=dt, T_out=dt, accumulate=False), "b"),
        ("octant_butterfly_accum", _o.pde_octant_butterfly_scatter.specialize(
            T_val=dt, T_out=dt, accumulate=True), "b"),
        ("list1_svd_project", _o.pde_list1_svd_project.specialize(
            T_val=dt, tile_b=4), "g"),
        ("list1_svd_reconstruct", _o.pde_list1_svd_reconstruct.specialize(
            T_val=dt, tile_b=4), "g"),
    )
    return StageBundle(
        {
            **{n: _p(Schedule(k, target="c"), getattr(k, ax)) for n, k, ax in specs},
            "extract_modes_box_scale": _p(seb, seb.loop("b")),
            "stream_case_list1": ssc.with_host_isa(),
        },
        name=f"pde_conforming_stages_{dt.name}", openmp=parallel,
    )
