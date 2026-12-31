# SPDX-License-Identifier: MIT
"""Unified checked CPU/GPU OpenCL and StageBundle C schedules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle

from volumential._runtime.schedule import nat_size_handle, parallel_1d, parallel_2d
from volumential.fmm.pde_conforming.kernels._ops import (
    _ORBIT_CSR_SHARED,
    _ORBIT_FLAT_SHARED,
    n_rhs,
    pde_box_disp_mass,
    pde_compressed_list1_add_disp,
    pde_compressed_list1_cpu_tiled,
    pde_compressed_list1_csr,
    pde_compressed_list1_gpu_tiled,
    pde_compressed_list1_local_gpu,
    pde_dense_gemm_gpu,
    pde_direct_add_l2p,
    pde_extract_modes,
    pde_gather_scale_slice,
    pde_list1_svd_project,
    pde_list1_svd_reconstruct,
    pde_octant_butterfly_scatter,
    pde_orbit_list1_csr,
    pde_orbit_list1_flat,
    pde_orbit_list1_svd_project,
    pde_orbit_list1_svd_reconstruct,
    pde_parity_block_gemm_box_scale_gpu,
    pde_parity_block_gemm_gpu,
    pde_parity_matvec,
    pde_parity_matvec_box_scale,
    pde_stream_case_list1,
    pde_stream_case_list1_gemm,
    pde_unpack_fp16_col_scaled,
    pde_verify_canonical_weights,
    pde_zero_2d,
)
from volumential.fmm.pde_conforming.kernels._outer_ops import (
    pde_compressed_list1_gpu_outer,
    pde_list1_svd_project_outer_gpu,
    pde_list1_svd_reconstruct_outer_gpu,
    pde_octant_butterfly_scatter_batch,
    pde_orbit_list1_batch_outer_gpu,
    pde_orbit_list1_outer_gpu,
    pde_stream_case_list1_batch_tiled,
    pde_stream_case_list1_outer_gpu,
)
from volumential.fmm.pde_conforming.kernels._plans import _noop_marker


class _LaunchCompatSchedule(Schedule):
    """Genuine :class:`~loopty.Schedule` subclass adapting legacy launch kwargs."""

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
            merged = dict(mapping) if mapping is not None else {}
            merged.update(kwargs)
            return self._compat_spec_fn(**merged)
        inner_spec = (
            self._compat_inner.specialize(mapping, **kwargs)
            if mapping is not None else self._compat_inner.specialize(**kwargs)
        )
        return _LaunchCompatSchedule.wrap(
            inner_spec, self._compat_adapt, noop_target_key=self._compat_noop_key
        )

    def launch(
        self, queue: Any, *args: Any, wait_for: Sequence[Any] | None = None,
        checking_once: Sequence[str] = (), auto_events: bool = True, **kwargs: Any,
    ) -> Any:
        """Adapt legacy kwargs (if any) and launch the underlying schedule."""
        if self._compat_adapt is not None:
            adapted = self._compat_adapt(dict(kwargs))
            if adapted is None:
                tgt = kwargs.get(self._compat_noop_key, next(iter(kwargs.values())))
                return _noop_marker(queue, tgt, wait_for)
            kwargs = adapted
        return self._compat_inner.launch(
            queue, *args, wait_for=wait_for, checking_once=checking_once,
            auto_events=auto_events, **kwargs,
        )


def _tag_2d(
    sched: Schedule, outer_loop: Any, inner_loop: Any,
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1,
) -> Schedule:
    """Apply portable 2D CPU/GPU ``parallel_for`` tagging to *sched*."""
    if transform_kind in ("auto", "cpu"):
        return sched.parallel_for((outer_loop, inner_loop), device=transform_kind)
    if transform_kind != "gpu":
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; "
            "expected 'auto', 'cpu', or 'gpu'"
        )
    in_wg, out_wg = int(wg_size), int(outer_wg_size)
    if in_wg < 1 or out_wg < 1:
        raise ValueError(
            "wg_size and outer_wg_size must be >= 1, "
            f"got {wg_size!r}, {outer_wg_size!r}"
        )
    return sched.parallel_for((outer_loop, inner_loop), local_size=(out_wg, in_wg))


def _spec_key(kw: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Normalize specialization kwargs into a hashable cache key."""
    return tuple(
        (
            k,
            np.dtype(v).str
            if isinstance(v, (np.dtype, type))
            and (isinstance(v, np.dtype) or issubclass(v, np.generic))
            else v,
        )
        for k, v in sorted(kw.items())
    )


def _apply_spec(kern: Any, spec_items: tuple[tuple[str, Any], ...]) -> Any:
    """Specialize *kern* from a normalized *spec_items* tuple."""
    if not spec_items:
        return kern
    return kern.specialize(**{
        k: np.dtype(v) if isinstance(v, str) and k.startswith("T_") else v
        for k, v in spec_items
    })


def _wrap_batch_spec(
    builder: Callable[[tuple[tuple[str, Any], ...]], Schedule],
) -> Schedule:
    """Wrap a batched schedule builder so ``.specialize(...)`` lifts cleanly."""
    return _LaunchCompatSchedule.wrap(
        builder(()), specialize_fn=lambda **kw: builder(_spec_key(kw))
    )


def _named(fn: Any, name: str, doc: str) -> Any:
    """Attach *name*, *doc*, and module provenance to a schedule factory."""
    fn.__name__ = fn.__qualname__ = name
    fn.__doc__, fn.__module__ = doc, __name__
    return fn


def _make_par1d(kern: Any, loop_attr: str, name: str) -> Any:
    """Create a cached 1D OpenCL schedule builder for *kern*."""

    @lru_cache(maxsize=32)
    def _fn(transform_kind: str = "auto", wg_size: int = 1) -> Schedule:
        return parallel_1d(kern, getattr(kern, loop_attr), transform_kind, wg_size)

    return _named(_fn, name, f"Build OpenCL schedule for ``{kern.__name__}``.")


def _make_par2d(
    kern: Any, outer_attr: str, inner_attr: str, name: str, *,
    allow_auto: bool = True,
) -> Any:
    """Create a cached 2D OpenCL schedule builder for *kern*."""
    o_l, i_l = getattr(kern, outer_attr), getattr(kern, inner_attr)
    if allow_auto:

        @lru_cache(maxsize=64)
        def _fn(
            transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
        ) -> Schedule:
            return parallel_2d(
                kern, o_l, i_l, transform_kind, wg_size, outer_wg_size
            )
    else:

        @lru_cache(maxsize=32)
        def _fn(
            transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
        ) -> Schedule:
            return parallel_2d(
                kern, o_l, i_l, transform_kind, wg_size, outer_wg_size,
                allow_auto=False,
            )

    return _named(_fn, name, f"Build OpenCL schedule for ``{kern.__name__}``.")


def _make_cpu_expand_2d(
    kern: Any, outer_attr: str, inner_attr: str, name: str
) -> Any:
    """Create a cached CPU-expand / GPU-2D schedule builder for *kern*."""

    @lru_cache(maxsize=64)
    def _fn(
        transform_kind: str = "cpu", wg_size: int = 1, outer_wg_size: int = 1
    ) -> Schedule:
        outer, inner = getattr(kern, outer_attr), getattr(kern, inner_attr)
        if transform_kind == "cpu":
            return (
                Schedule(kern, target="opencl")
                .expand_reduction(kern.u_H)
                .on_groups(outer)
            )
        return parallel_2d(
            kern, outer, inner, transform_kind, wg_size, outer_wg_size
        )

    return _named(_fn, name, f"Build OpenCL schedule for ``{kern.__name__}``.")


def _make_parity_block_gemm(kern: Any, name: str) -> Any:
    """Create a cached GPU parity-block GEMM schedule builder for *kern*."""

    @lru_cache(maxsize=32)
    def _fn(tile_b: int = 8, wg_size: int = 64) -> Schedule:
        tb, wg = int(tile_b), int(wg_size)
        if tb < 1 or wg < 1:
            raise ValueError(
                f"tile_b and wg_size must be >= 1, got ({tile_b!r}, {wg_size!r})"
            )
        k = kern.specialize(tile_b=tb)
        return (
            Schedule(k, target="opencl").set_memory(k.y, "private").split(k.r, wg)
            .on_groups(k.g, axis=0).on_groups(k.s, axis=1)
            .on_groups(k.r.outer, axis=2).on_items(k.r.inner, axis=0)
            .unroll(k.bi0).unroll(k.bi).unroll(k.bi_o)
        )

    return _named(
        _fn, name, f"Build a checked GPU schedule for ``{kern.__name__}``."
    )


def _build_tiled_box_sched(
    kern: Any, col_attr: str, tile_b: int, wg_size: int,
    val_dtype: np.dtype[Any] | type | None, *, transform_kind: str = "gpu",
) -> Schedule:
    """Build CPU/GPU register-tiled schedule for ``tile_b`` kernels."""
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    spec: dict[str, Any] = {"tile_b": tb}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = kern.specialize(**spec)
    sched = Schedule(k, target="opencl").set_memory(k.y, "private")
    if transform_kind == "cpu":
        sched = sched.on_groups(k.g)
    else:
        wg = int(wg_size)
        if wg < 1:
            raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
        col = getattr(k, col_attr)
        sched = (
            sched.split(col, wg).on_groups(k.g, axis=0)
            .on_groups(col.outer, axis=1).on_items(col.inner, axis=0)
        )
    return sched.unroll(k.bi0).unroll(k.bi).unroll(k.bi_out)


def _make_tiled_box(
    kern: Any, col_attr: str, name: str, *, gpu_only: bool = False
) -> Any:
    """Create a cached register-tiled CPU/GPU schedule builder."""
    if gpu_only:

        @lru_cache(maxsize=64)
        def _fn(
            tile_b: int = 8, wg_size: int = 64, *,
            val_dtype: np.dtype[Any] | type | None = None,
        ) -> Schedule:
            return _build_tiled_box_sched(kern, col_attr, tile_b, wg_size, val_dtype)
    else:

        @lru_cache(maxsize=64)
        def _fn(
            transform_kind: str = "gpu", tile_b: int = 8, wg_size: int = 64, *,
            val_dtype: np.dtype[Any] | type | None = None,
        ) -> Schedule:
            return _build_tiled_box_sched(
                kern, col_attr, tile_b, wg_size, val_dtype,
                transform_kind=transform_kind,
            )

    return _named(_fn, name, f"Build tiled schedule for ``{kern.__name__}``.")


def _make_tail_tiled(
    kern: Any, col_attr: str, name: str, n_key: str, off_key: str, nat_key: str,
    arr_slices: tuple[tuple[str, int], ...], *, noop_key: str = "u_H",
) -> Any:
    """Create a cached GPU tail schedule with offset-slice launch adapter."""

    def _adapt(kw: dict[str, Any]) -> dict[str, Any] | None:
        if n_key in kw or off_key in kw:
            n_v, off = int(kw.pop(n_key, kw[nat_key])), int(kw.pop(off_key, 0))
            if n_v <= 0:
                return None
            kw[nat_key] = n_v
            sl = slice(off, off + n_v)
            for aname, ndim in arr_slices:
                kw[aname] = kw[aname][(slice(None),) * (ndim - 1) + (sl,)]
        return kw

    @lru_cache(maxsize=64)
    def _fn(
        tile_b: int = 8, wg_size: int = 64, *,
        val_dtype: np.dtype[Any] | type | None = None,
    ) -> Schedule:
        return _LaunchCompatSchedule.wrap(
            _build_tiled_box_sched(kern, col_attr, tile_b, wg_size, val_dtype),
            _adapt, noop_target_key=noop_key,
        )

    return _named(_fn, name, f"Build GPU tail schedule for ``{kern.__name__}``.")


def _make_outer_gpu(
    kern: Any, col_grp: str, name: str, *, has_sb: bool = False
) -> Any:
    """Create a cached 2D outer-product GPU schedule builder."""

    @lru_cache(maxsize=64)
    def _fn(
        tile_b: int = 8, tile_h: int = 2, wg_h: int = 32, *,
        val_dtype: np.dtype[Any] | type | None = None,
    ) -> Schedule:
        tb, th, wg = int(tile_b), int(tile_h), int(wg_h)
        if min(tb, th, wg) < 1:
            raise ValueError(
                f"tile_b, tile_h, wg_h must be >= 1, got {(tile_b, tile_h, wg_h)!r}"
            )
        spec: dict[str, Any] = {"tile_b": tb, "tile_h": th, "wg_h": wg}
        if val_dtype is not None:
            spec["T_val"] = np.dtype(val_dtype)
        k = kern.specialize(**spec)
        s = (
            Schedule(k, target="opencl")
            .set_memory(k.acc, "private")
            .on_groups(k.g, axis=0)
        )
        s = (
            s.on_groups(k.sb, axis=1).on_groups(getattr(k, col_grp), axis=2)
            if has_sb else s.on_groups(getattr(k, col_grp), axis=1)
        )
        return (
            s.on_items(k.lh, axis=0)
            .unroll(k.bi0).unroll(k.hi0).unroll(k.bi).unroll(k.hi)
            .unroll(k.bi_o).unroll(k.hi_o)
        )

    return _named(
        _fn, name, f"Build 2D outer-product GPU schedule for ``{kern.__name__}``."
    )


def _make_2d_gemm(kern: Any, grp0: str, grp1: str, has_rem: bool, name: str) -> Any:
    """Create a cached 2D ``__local`` K-tiled GPU GEMM schedule builder."""

    @lru_cache(maxsize=64)
    def _fn(
        reg_m: int = 4, wg_m: int = 16, reg_n: int = 4, wg_n: int = 16,
        bk: int = 16, *, val_dtype: np.dtype[Any] | type | None = None,
    ) -> Schedule:
        rm, wm, rn, wn, bk_v = int(reg_m), int(wg_m), int(reg_n), int(wg_n), int(bk)
        if min(rm, wm, rn, wn, bk_v) < 1 or bk_v > min(wm, wn):
            raise ValueError(f"invalid GEMM tile params: {(rm, wm, rn, wn, bk_v)!r}")
        spec: dict[str, Any] = {
            "reg_m": rm, "wg_m": wm, "reg_n": rn, "wg_n": wn, "bk": bk_v
        }
        if val_dtype is not None:
            spec["T_val"] = np.dtype(val_dtype)
        k = kern.specialize(**spec)
        ln = (k.ln0, k.ln_a, k.ln_b, k.ln_c, *((k.ln_r,) if has_rem else ()), k.ln_w)
        lm = (k.lm0, k.lm_a, k.lm_b, k.lm_c, *((k.lm_r,) if has_rem else ()), k.lm_w)
        unrolls = (
            k.r0, k.c0, k.r_a, k.c_b, k.r_c, k.c_c,
            *((k.r_r, k.c_r) if has_rem else ()), k.r_w, k.c_w,
        )
        s = (
            Schedule(k, target="opencl")
            .contract(k.a_loc, memory="local", pad=(0, 1))
            .contract(k.b_loc, memory="local", pad=(0, 1))
            .on_groups(getattr(k, grp0), axis=0)
            .on_groups(getattr(k, grp1), axis=1)
            .on_items(*ln, axis=0).on_items(*lm, axis=1)
        )
        for u in unrolls:
            s = s.unroll(u)
        return s

    return _named(
        _fn, name, f"Build 2D K-tiled GPU schedule for ``{kern.__name__}``."
    )


# {{{ 1. Auxiliary, parity-matvec, and single-RHS List 1 schedules

pde_extract_modes_schedule = _make_par2d(
    pde_extract_modes, "b", "m", "pde_extract_modes_schedule"
)
pde_zero_2d_schedule = _make_par2d(pde_zero_2d, "b", "h", "pde_zero_2d_schedule")
pde_box_disp_mass_schedule = _make_par1d(
    pde_box_disp_mass, "b", "pde_box_disp_mass_schedule"
)
pde_compressed_list1_add_disp_schedule = _make_par1d(
    pde_compressed_list1_add_disp, "ti", "pde_compressed_list1_add_disp_schedule"
)
pde_direct_add_l2p_schedule = _make_par2d(
    pde_direct_add_l2p, "b", "h", "pde_direct_add_l2p_schedule"
)
pde_gather_scale_slice_schedule = _make_par2d(
    pde_gather_scale_slice, "b", "k", "pde_gather_scale_slice_schedule"
)
pde_unpack_fp16_col_scaled_schedule = _make_par2d(
    pde_unpack_fp16_col_scaled, "m", "h", "pde_unpack_fp16_col_scaled_schedule",
    allow_auto=False,
)
pde_octant_butterfly_scatter_schedule = _make_par2d(
    pde_octant_butterfly_scatter, "b", "t", "pde_octant_butterfly_scatter_schedule"
)
pde_parity_matvec_schedule = _make_par2d(
    pde_parity_matvec, "b", "r", "pde_parity_matvec_schedule"
)
pde_parity_matvec_box_scale_schedule = _make_par2d(
    pde_parity_matvec_box_scale, "b", "r", "pde_parity_matvec_box_scale_schedule"
)
pde_parity_block_gemm_gpu_schedule = _make_parity_block_gemm(
    pde_parity_block_gemm_gpu, "pde_parity_block_gemm_gpu_schedule"
)
pde_parity_block_gemm_box_scale_gpu_schedule = _make_parity_block_gemm(
    pde_parity_block_gemm_box_scale_gpu,
    "pde_parity_block_gemm_box_scale_gpu_schedule",
)
pde_compressed_list1_csr_schedule = _make_cpu_expand_2d(
    pde_compressed_list1_csr, "ti", "h", "pde_compressed_list1_csr_schedule"
)
pde_stream_case_list1_schedule = _make_cpu_expand_2d(
    pde_stream_case_list1, "b", "h", "pde_stream_case_list1_schedule"
)
pde_orbit_list1_csr_schedule = _make_cpu_expand_2d(
    pde_orbit_list1_csr, "ti", "h", "pde_orbit_list1_csr_schedule"
)
pde_orbit_list1_flat_schedule = _make_cpu_expand_2d(
    pde_orbit_list1_flat, "b", "h", "pde_orbit_list1_flat_schedule"
)
pde_compressed_list1_gpu_tiled_schedule = _make_tiled_box(
    pde_compressed_list1_gpu_tiled, "h",
    "pde_compressed_list1_gpu_tiled_schedule", gpu_only=True,
)
pde_compressed_list1_gpu_outer_schedule = _make_outer_gpu(
    pde_compressed_list1_gpu_outer, "gh",
    "pde_compressed_list1_gpu_outer_schedule", has_sb=True,
)
pde_compressed_list1_gpu_tiled_tail_schedule = _make_tail_tiled(
    pde_compressed_list1_gpu_tiled, "h",
    "pde_compressed_list1_gpu_tiled_tail_schedule",
    "n_h", "h_offset", "n_tgt", (("T_cases_T", 3), ("u_H", 2)),
)
pde_stream_case_list1_outer_gpu_schedule = _make_outer_gpu(
    pde_stream_case_list1_outer_gpu, "gh", "pde_stream_case_list1_outer_gpu_schedule"
)
pde_stream_case_list1_gemm_schedule = _make_2d_gemm(
    pde_stream_case_list1_gemm, "gh", "g", True,
    "pde_stream_case_list1_gemm_schedule",
)
pde_dense_gemm_gpu_schedule = _make_2d_gemm(
    pde_dense_gemm_gpu, "gn", "gm", False, "pde_dense_gemm_gpu_schedule"
)
pde_list1_svd_project_schedule = _make_tiled_box(
    pde_list1_svd_project, "k", "pde_list1_svd_project_schedule"
)
pde_list1_svd_reconstruct_schedule = _make_tiled_box(
    pde_list1_svd_reconstruct, "h", "pde_list1_svd_reconstruct_schedule"
)
pde_list1_svd_project_outer_gpu_schedule = _make_outer_gpu(
    pde_list1_svd_project_outer_gpu, "gk", "pde_list1_svd_project_outer_gpu_schedule"
)
pde_list1_svd_project_tail_gpu_schedule = _make_tail_tiled(
    pde_list1_svd_project, "k", "pde_list1_svd_project_tail_gpu_schedule",
    "n_k", "k_offset", "n_rank", (("U_case", 2), ("tmp", 3)), noop_key="tmp",
)
pde_list1_svd_reconstruct_outer_gpu_schedule = _make_outer_gpu(
    pde_list1_svd_reconstruct_outer_gpu, "gh",
    "pde_list1_svd_reconstruct_outer_gpu_schedule",
)
pde_list1_svd_reconstruct_tail_gpu_schedule = _make_tail_tiled(
    pde_list1_svd_reconstruct, "h", "pde_list1_svd_reconstruct_tail_gpu_schedule",
    "n_h", "h_offset", "n_tgt", (("V_case", 2), ("u_H", 2)),
)
pde_orbit_list1_outer_gpu_schedule = _make_outer_gpu(
    pde_orbit_list1_outer_gpu, "gh", "pde_orbit_list1_outer_gpu_schedule"
)
pde_orbit_list1_svd_project_schedule = _make_tiled_box(
    pde_orbit_list1_svd_project, "k", "pde_orbit_list1_svd_project_schedule"
)
pde_orbit_list1_svd_reconstruct_schedule = _make_tiled_box(
    pde_orbit_list1_svd_reconstruct, "h", "pde_orbit_list1_svd_reconstruct_schedule"
)


@lru_cache(maxsize=64)
def _build_extract_modes_box_scale_sched(
    transform_kind: str, wg_size: int, outer_wg_size: int, val_dt_str: str | None
) -> Schedule:
    """Build specialized ``box_scale`` schedule for ``pde_extract_modes``."""
    k = (
        pde_extract_modes.specialize(T_val=np.dtype(val_dt_str))
        if val_dt_str is not None else pde_extract_modes
    )
    s = Schedule(k, target="opencl").scale_output("box_scale", axis=0)
    return _tag_2d(
        s, s.loop("b"), s.loop("m"), transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def pde_extract_modes_box_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_extract_modes`` + ``box_scale``."""
    return _LaunchCompatSchedule.wrap(
        _build_extract_modes_box_scale_sched(
            transform_kind, wg_size, outer_wg_size, None
        ),
        specialize_fn=lambda **kw: _build_extract_modes_box_scale_sched(
            transform_kind, wg_size, outer_wg_size,
            np.dtype(kw["T_val"]).str if "T_val" in kw else None,
        ),
    )


@lru_cache(maxsize=32)
def pde_verify_canonical_weights_schedule(
    transform_kind: str = "cpu", wg_size: int = 64, *,
    n_slots: int | None = None, is_complex: bool = False,
) -> Schedule:
    """Build a checked fixed-grid schedule for ``pde_verify_canonical_weights``."""
    slots = (
        (64 if transform_kind == "cpu" else 256) if n_slots is None else int(n_slots)
    )
    if slots < 1 or slots > 1024:
        raise ValueError(f"n_slots must be in [1, 1024], got {slots!r}")
    if transform_kind == "cpu":
        k = pde_verify_canonical_weights.specialize(
            n_slots=slots, n_lanes=1, is_complex=bool(is_complex)
        )
        return Schedule(k, target="opencl").on_groups(k.slot)
    wg = int(wg_size)
    if wg < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    k = pde_verify_canonical_weights.specialize(
        n_slots=slots, n_lanes=wg, is_complex=bool(is_complex)
    )
    return (
        Schedule(k, target="opencl").split(k.lane, wg).on_groups(k.slot, axis=0)
        .on_groups(k.lane.outer, axis=1).on_items(k.lane.inner, axis=0)
    )


@lru_cache(maxsize=64)
def _build_parity_out_scale_sched(
    transform_kind: str, wg_size: int, outer_wg_size: int, accumulate: bool,
    val_dt_str: str | None, out_dt_str: str | None,
) -> Schedule:
    """Build exact ``out_scale`` epilogue schedule for ``pde_parity_matvec``."""
    spec: dict[str, Any] = {"accumulate": False}
    if val_dt_str is not None:
        spec["T_val"] = np.dtype(val_dt_str)
    if out_dt_str is not None:
        spec["T_out"] = np.dtype(out_dt_str)
    base = Schedule(pde_parity_matvec.specialize(**spec), target="opencl")
    s = (
        base.scale_output(
            ("out_scale", (1, np.dtype(val_dt_str))), accumulate=bool(accumulate)
        )
        if val_dt_str is not None
        else base.scale_output("out_scale", axis=1, accumulate=bool(accumulate))
    )
    return _tag_2d(
        s, s.loop("b"), s.loop("r"), transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def pde_parity_matvec_out_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec`` + ``out_scale``."""
    return _LaunchCompatSchedule.wrap(
        _build_parity_out_scale_sched(
            transform_kind, wg_size, outer_wg_size, False, None, None
        ),
        specialize_fn=lambda **kw: _build_parity_out_scale_sched(
            transform_kind, wg_size, outer_wg_size,
            bool(kw.get("accumulate", False)),
            np.dtype(kw["T_val"]).str if "T_val" in kw else None,
            np.dtype(kw["T_out"]).str if "T_out" in kw else None,
        ),
    )


@lru_cache(maxsize=8)
def pde_compressed_list1_cpu_tiled_schedule(tile_b: int = 4) -> Schedule:
    """Build a checked CPU register-tiled schedule for shared-stencil List 1."""
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    k = pde_compressed_list1_cpu_tiled.specialize(tile_b=tb)
    return Schedule(k, target="opencl").on_groups(k.g).unroll(k.bi)


@lru_cache(maxsize=64)
def pde_compressed_list1_local_gpu_schedule(
    n_src_cap: int, n_tgt_cap: int, wg_size: int = 64
) -> Schedule:
    """Build a checked cooperative ``__local`` OpenCL GPU schedule for List 1."""
    sc, tc, wg = int(n_src_cap), int(n_tgt_cap), int(wg_size)
    if min(sc, tc, wg) < 1:
        raise ValueError(
            f"n_src_cap, n_tgt_cap, wg_size must be >= 1, got {(sc, tc, wg)!r}"
        )
    if sc <= wg or tc <= wg:
        raise ValueError(
            f"n_src_cap and n_tgt_cap must exceed wg_size; got ({sc}, {tc}, wg={wg})"
        )
    k = pde_compressed_list1_local_gpu
    return (
        Schedule(k, target="opencl").expand_reduction(k.y_loc, over=k.h)
        .assume(nat_size_handle(k, "n_src") <= sc)
        .assume(nat_size_handle(k, "n_tgt") <= tc)
        .set_memory(k.y_loc, "local")
        .contract(k.x_loc, lambda bi, p, s: s, memory="local")
        .on_groups(k.bi)
        .split(k.h0, wg).split(k.ms, wg).split(k.h, wg).split(k.h_out, wg)
        .on_items(k.h0.inner, k.ms.inner, k.h.inner, k.h_out.inner, axis=0)
    )


def _adapt_flat_kwargs(
    kw: dict[str, Any], *, orbit: bool, bn: int | None = None
) -> dict[str, Any] | None:
    """Flatten 2D ``(n_g, tile_b)`` indices and slice case/orbit buffers."""
    for name in ("tbox_idx", "sbox_idx", "scale"):
        arr = kw.get(name)
        if arr is not None and arr.ndim == 2:
            kw[name] = arr.reshape(-1)
    if bn is not None and "n_gh" in kw:
        n_gh_v = int(kw.pop("n_gh"))
        if n_gh_v <= 0:
            return None
        sl_t = sl_u = slice(0, n_gh_v * bn)
        kw["n_tgt"] = n_gh_v * bn
    elif (
        ("n_h" in kw or "h_offset" in kw) if orbit
        else ("n_h" in kw or "t_h_offset" in kw or "u_h_offset" in kw)
    ):
        n_h_v = int(kw.pop("n_h", kw["n_tgt"]))
        if orbit:
            off = int(kw.pop("h_offset", 0))
            sl_t = sl_u = slice(off, off + n_h_v)
        else:
            t_off = int(kw.pop("t_h_offset", 0))
            u_off = int(kw.pop("u_h_offset", 0))
            sl_t, sl_u = slice(t_off, t_off + n_h_v), slice(u_off, u_off + n_h_v)
        if n_h_v <= 0:
            return None
        kw["n_tgt"] = n_h_v
    else:
        return kw
    if orbit:
        kw["T_orb"], kw["tgt_par"], kw["u_H"] = (
            kw["T_orb"][:, sl_t], kw["tgt_par"][sl_t], kw["u_H"][:, sl_u]
        )
    else:
        kw["T_case"], kw["u_H"] = kw["T_case"][:, sl_t], kw["u_H"][:, sl_u]
    return kw


@lru_cache(maxsize=64)
def pde_stream_case_list1_tiled_schedule(
    tile_b: int = 8, wg_size: int = 64, *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked zero-barrier GPU tiled schedule for single-case List 1."""
    tb, wg = int(tile_b), int(wg_size)
    if tb < 1 or wg < 1:
        raise ValueError(
            f"tile_b and wg_size must be >= 1, got ({tile_b!r}, {wg_size!r})"
        )
    k = (
        pde_stream_case_list1.specialize(T_val=np.dtype(val_dtype))
        if val_dtype is not None else pde_stream_case_list1
    )
    inner = (
        Schedule(k, target="opencl").split(k.b, tb, tail="peel").split(k.h, wg)
        .on_groups(k.b.outer, axis=0).on_groups(k.h.outer, axis=1)
        .on_items(k.h.inner, axis=0)
    )
    return _LaunchCompatSchedule.wrap(
        inner, lambda kw: _adapt_flat_kwargs(kw, orbit=False)
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_tiled_schedule(
    transform_kind: str = "gpu", tile_b: int = 8, wg_size: int = 64, *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build checked CPU/GPU peeled tiled schedule over ``pde_orbit_list1_flat``."""
    tb = int(tile_b)
    if tb < 1:
        raise ValueError(f"tile_b must be >= 1, got {tile_b!r}")
    k = (
        pde_orbit_list1_flat.specialize(T_val=np.dtype(val_dtype))
        if val_dtype is not None else pde_orbit_list1_flat
    )
    if transform_kind == "cpu":
        inner = (
            Schedule(k, target="opencl").expand_reduction(k.u_H)
            .split(k.b, tb, tail="peel").on_groups(k.b.outer)
        )
    else:
        wg = int(wg_size)
        if wg < 1:
            raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
        inner = (
            Schedule(k, target="opencl").split(k.b, tb, tail="peel").split(k.h, wg)
            .on_groups(k.b.outer, axis=0).on_groups(k.h.outer, axis=1)
            .on_items(k.h.inner, axis=0)
        )
    return _LaunchCompatSchedule.wrap(
        inner, lambda kw: _adapt_flat_kwargs(kw, orbit=True)
    )


# {{{ 2. Batched multi-RHS OpenCL schedules


@lru_cache(maxsize=128)
def _build_simple_batch_sched(
    kern: Any, transform_kind: str, wg_size: int,
    spec_items: tuple[tuple[str, Any], ...], axis_name: str, axis: int,
    shared_arrays: tuple[str, ...], outer_name: str, inner_name: str | None, *,
    scale_out: str | None = None, cpu_on_batch: bool = True,
) -> Schedule:
    """Build a checked batched OpenCL schedule from a natural single-RHS kernel."""
    s = Schedule(_apply_spec(kern, spec_items), target="opencl")
    if scale_out is not None:
        s = s.scale_output(scale_out, axis=0)
    s = s.batch(n_rhs, axis_name=axis_name, axis=axis, shared_arrays=shared_arrays)
    out_l, b_l = s.loop(outer_name), s.loop(axis_name)
    if inner_name is None:
        if transform_kind == "gpu":
            return (
                s.split(out_l, max(1, int(wg_size)))
                .on_groups(out_l.outer, axis=0).on_groups(b_l, axis=1)
                .on_items(out_l.inner, axis=0)
            )
        return s.on_groups(out_l)
    in_l = s.loop(inner_name)
    if transform_kind == "gpu":
        return (
            s.split(in_l, max(1, int(wg_size)))
            .on_groups(out_l, axis=0).on_groups(b_l, axis=1)
            .on_groups(in_l.outer, axis=2).on_items(in_l.inner, axis=0)
        )
    return (
        s.on_groups(out_l, axis=0).on_groups(b_l, axis=1)
        if cpu_on_batch else s.on_groups(out_l, axis=0)
    )


def _make_simple_batch(
    kern: Any, axis_name: str, axis: int, shared: tuple[str, ...],
    outer_name: str, inner_name: str | None, name: str, *,
    scale_out: str | None = None, cpu_on_batch: bool = True,
) -> Any:
    """Create a cached batched OpenCL schedule builder wrapping *kern*."""

    @lru_cache(maxsize=64)
    def _fn(transform_kind: str = "cpu", wg_size: int = 32) -> Schedule:
        return _wrap_batch_spec(
            lambda sp: _build_simple_batch_sched(
                kern, transform_kind, wg_size, sp, axis_name, axis, shared,
                outer_name, inner_name, scale_out=scale_out,
                cpu_on_batch=cpu_on_batch,
            )
        )

    return _named(
        _fn, name, f"Build batched OpenCL schedule for ``{kern.__name__}``."
    )


pde_extract_modes_batch_box_scale_schedule = _make_simple_batch(
    pde_extract_modes, "k", 0, ("mode_idx", "box_scale"), "b", "m",
    "pde_extract_modes_batch_box_scale_schedule",
    scale_out="box_scale", cpu_on_batch=False,
)
pde_box_disp_mass_batch_schedule = _make_simple_batch(
    pde_box_disp_mass, "k", 0, ("disp_w_src", "box_scale"), "b", None,
    "pde_box_disp_mass_batch_schedule",
)
pde_compressed_list1_add_disp_batch_schedule = _make_simple_batch(
    pde_compressed_list1_add_disp, "k", -1, ("pair_sbox",), "ti", None,
    "pde_compressed_list1_add_disp_batch_schedule",
)
pde_direct_add_l2p_batch_schedule = _make_simple_batch(
    pde_direct_add_l2p, "k", 0, ("tgt_pos", "loc_idx", "h_scale"), "b", "h",
    "pde_direct_add_l2p_batch_schedule",
)
pde_gather_scale_slice_batch_schedule = _make_simple_batch(
    pde_gather_scale_slice, "rhs", 0, ("loc_idx", "slice_scale"), "b", "k",
    "pde_gather_scale_slice_batch_schedule",
)


@lru_cache(maxsize=64)
def pde_octant_butterfly_scatter_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for batched butterfly scatter."""
    k = pde_octant_butterfly_scatter_batch
    s = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        return (
            s.split(k.t, max(1, int(wg_size)))
            .on_groups(k.b, axis=0).on_groups(k.k, axis=1)
            .on_groups(k.t.outer, axis=2).on_items(k.t.inner, axis=0)
        )
    return s.on_groups(k.b, axis=0).on_groups(k.k, axis=1)


def _build_orbit_batch_sched(
    kern: Any, shared: tuple[str, ...], outer_name: str, transform_kind: str,
    tile_k: int, wg_size: int, val_dtype: np.dtype[Any] | type | None,
) -> Schedule:
    """Build CPU/GPU peeled batched schedule over an orbit CSR/flat kernel."""
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    k = kern.specialize(T_val=np.dtype(val_dtype)) if val_dtype is not None else kern
    sb = Schedule(k, target="opencl").batch(
        n_rhs, axis_name="k", axis=0, shared_arrays=shared
    )
    k_l, h_l = sb.loop("k"), sb.loop("h")
    if transform_kind == "gpu":
        return (
            sb.split(k_l, tk, tail="peel").split(h_l, max(1, int(wg_size)))
            .on_groups(sb.loop(outer_name), axis=0).on_groups(k_l.outer, axis=1)
            .on_groups(h_l.outer, axis=2).on_items(h_l.inner, axis=0)
        )
    return (
        sb.expand_reduction(sb.source.u_H).split(k_l, tk, tail="peel")
        .on_groups(sb.loop(outer_name), axis=0).on_groups(k_l.outer, axis=1)
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_csr_cpu_schedule(
    tile_k: int = 4, *, val_dtype: np.dtype[Any] | type | None = None
) -> Schedule:
    """Build a checked CPU batched CSR schedule over ``pde_orbit_list1_csr``."""
    return _build_orbit_batch_sched(
        pde_orbit_list1_csr, _ORBIT_CSR_SHARED, "ti", "cpu", tile_k, 1, val_dtype
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_csr_gpu_schedule(
    tile_k: int = 4, wg_size: int = 64, *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked GPU batched CSR schedule over ``pde_orbit_list1_csr``."""
    return _build_orbit_batch_sched(
        pde_orbit_list1_csr, _ORBIT_CSR_SHARED, "ti",
        "gpu", tile_k, wg_size, val_dtype,
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_tiled_schedule(
    transform_kind: str = "gpu", tile_k: int = 4, wg_size: int = 64, *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU batched schedule over ``pde_orbit_list1_flat``."""
    return _build_orbit_batch_sched(
        pde_orbit_list1_flat, _ORBIT_FLAT_SHARED, "b",
        transform_kind, tile_k, wg_size, val_dtype,
    )


@lru_cache(maxsize=64)
def pde_orbit_list1_batch_outer_gpu_schedule(
    tile_k: int = 4, tile_h: int = 2, wg_h: int = 32, *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked 2D outer-product batched GPU schedule for orbit List 1."""
    tk, th, wg = int(tile_k), int(tile_h), int(wg_h)
    if min(tk, th, wg) < 1:
        raise ValueError(
            f"tile_k, tile_h, wg_h must be >= 1, got {(tile_k, tile_h, wg_h)!r}"
        )
    spec: dict[str, Any] = {"tile_k": tk, "tile_h": th, "wg_h": wg}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_orbit_list1_batch_outer_gpu.specialize(**spec)
    return (
        Schedule(k, target="opencl").set_memory(k.acc, "private")
        .on_groups(k.b, axis=0).on_groups(k.kg, axis=1).on_groups(k.gh, axis=2)
        .on_items(k.lh, axis=0).unroll(k.ki0).unroll(k.hi0)
        .unroll(k.ki).unroll(k.hi).unroll(k.ki_o).unroll(k.hi_o)
    )


def _make_orbit_svd_batch(
    kern: Any, shared: tuple[str, ...], col_name: str, name: str
) -> Any:
    """Create a cached CPU/GPU batched schedule builder for an orbit SVD kernel."""

    @lru_cache(maxsize=64)
    def _fn(
        transform_kind: str = "gpu", tile_k: int = 4, wg_size: int = 64, *,
        val_dtype: np.dtype[Any] | type | None = None,
    ) -> Schedule:
        tk = int(tile_k)
        if tk < 1:
            raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
        spec: dict[str, Any] = {"tile_b": 1}
        if val_dtype is not None:
            spec["T_val"] = np.dtype(val_dtype)
        sb = Schedule(kern.specialize(**spec), target="opencl").batch(
            n_rhs, axis_name="rhs", axis=0, shared_arrays=shared
        )
        r_l, c_l = sb.loop("rhs"), sb.loop(col_name)
        s = sb.set_memory(sb.source.y, "private").split(r_l, tk, tail="peel")
        if transform_kind == "gpu":
            return (
                s.split(c_l, max(1, int(wg_size)))
                .on_groups(sb.loop("g"), axis=0).on_groups(r_l.outer, axis=1)
                .on_groups(c_l.outer, axis=2).on_items(c_l.inner, axis=0)
            )
        return s.on_groups(sb.loop("g"), axis=0).on_groups(r_l.outer, axis=1)

    return _named(
        _fn, name,
        f"Build a checked batched SVD schedule over ``{kern.__name__}``.",
    )


pde_orbit_list1_batch_svd_project_schedule = _make_orbit_svd_batch(
    pde_orbit_list1_svd_project,
    ("U_orb", "src_perm", "src_par", "sbox_idx", "scale"),
    "k", "pde_orbit_list1_batch_svd_project_schedule",
)
pde_orbit_list1_batch_svd_reconstruct_schedule = _make_orbit_svd_batch(
    pde_orbit_list1_svd_reconstruct,
    ("V_orb", "tgt_par", "tbox_idx"),
    "h", "pde_orbit_list1_batch_svd_reconstruct_schedule",
)


@lru_cache(maxsize=64)
def pde_stream_case_list1_batch_tiled_schedule(
    transform_kind: str = "gpu", tile_k: int = 4, wg_size: int = 64, *,
    val_dtype: np.dtype[Any] | type | None = None,
) -> Schedule:
    """Build a checked CPU/GPU schedule for batched dense case List 1."""
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    spec: dict[str, Any] = {"tile_k": tk}
    if val_dtype is not None:
        spec["T_val"] = np.dtype(val_dtype)
    k = pde_stream_case_list1_batch_tiled.specialize(**spec)
    s = (
        Schedule(k, target="opencl").set_memory(k.acc, "private")
        .unroll(k.k0).unroll(k.ki).unroll(k.ko)
    )
    if transform_kind == "gpu":
        return (
            s.split(k.h, max(1, int(wg_size)))
            .on_groups(k.b, axis=0).on_groups(k.kg, axis=1)
            .on_groups(k.h.outer, axis=2).on_items(k.h.inner, axis=0)
        )
    return s.on_groups(k.b, axis=0).on_groups(k.kg, axis=1)


# {{{ 3. Single-cc Native-C StageBundle for core PDE-conforming CPU stages


def pde_conforming_stage_bundle(
    val_dtype: np.dtype[Any] | type = np.float64, *, parallel: bool = True
) -> StageBundle:
    """Build a single-``cc`` :class:`~loopty.StageBundle` of core PDE CPU stages."""
    dt = np.dtype(val_dtype)

    def _par(sched: Schedule, loop: Any) -> Schedule:
        return (sched.parallel(loop) if parallel else sched).with_host_isa()

    k_ext = pde_extract_modes.specialize(T_val=dt)
    s_ext_bs = Schedule(k_ext, target="c").scale_output("box_scale", axis=0)
    k_dm = pde_box_disp_mass.specialize(T_val=dt)
    k_bf_w = pde_octant_butterfly_scatter.specialize(
        T_val=dt, T_out=dt, accumulate=False
    )
    k_bf_a = pde_octant_butterfly_scatter.specialize(
        T_val=dt, T_out=dt, accumulate=True
    )
    k_sc = pde_stream_case_list1.specialize(T_val=dt)
    s_sc = Schedule(k_sc, target="c").expand_reduction(k_sc.u_H)
    if parallel:
        s_sc = s_sc.parallel(k_sc.b)
    if not np.issubdtype(dt, np.complexfloating):
        s_sc = s_sc.simd(k_sc.h)
    k_sp = pde_list1_svd_project.specialize(T_val=dt, tile_b=4)
    k_sr = pde_list1_svd_reconstruct.specialize(T_val=dt, tile_b=4)
    return StageBundle(
        {
            "extract_modes": _par(Schedule(k_ext, target="c"), k_ext.b),
            "extract_modes_box_scale": _par(s_ext_bs, s_ext_bs.loop("b")),
            "box_disp_mass": _par(Schedule(k_dm, target="c"), k_dm.b),
            "octant_butterfly_write": _par(Schedule(k_bf_w, target="c"), k_bf_w.b),
            "octant_butterfly_accum": _par(Schedule(k_bf_a, target="c"), k_bf_a.b),
            "stream_case_list1": s_sc.with_host_isa(),
            "list1_svd_project": _par(Schedule(k_sp, target="c"), k_sp.g),
            "list1_svd_reconstruct": _par(Schedule(k_sr, target="c"), k_sr.g),
        },
        name=f"pde_conforming_cpu_{dt.name}",
    )
