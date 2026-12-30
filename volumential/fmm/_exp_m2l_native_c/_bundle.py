# SPDX-License-Identifier: MIT
"""Single-``cc`` :class:`~loopty.StageBundle` compiler & cache for 3D :mod:`exp_m2l`.

Compiles each ``ExpM2L`` solver family (core M2L/P2M/L2P/List34, bucketed
L1-tiled M2L, Walsh--Hadamard hierarchy, cyclic RSR, fused 4-diagonal RSR) into
one cached shared library per family with **1 ``cc`` invocation**, enabling
scoped x86 MXCSR FTZ+DAZ via :meth:`~loopty.Schedule.with_ftz` on narrow
floating-point formats.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle, waive
from loopty.backends.c_cache import clear_c_cache_memory

from volumential._runtime.native_c_backend import (
    _KEEPING,
    NativeCKernel,
    _with_volumential_cache_dir,
    find_c_compiler,
)
from volumential.fmm._exp_m2l_native_c._kernels_m2l import (
    _DEFAULT_TILED_CH_HALF,
    _DEFAULT_WIGNER_SH,
    _MAX_CYCLIC_SH,
    _MAX_RSR_SH,
    _MAX_TILED_SH_HALF,
    _exp_rows_transfer_cpu_kernel,
    exp_e2e_csr_cpu_kernel,
    exp_e2e_fp16_csr_cpu_kernel,
    exp_e2e_merge_cpu_kernel,
    exp_e2l_azimuthal_tiled_cpu_kernel,
    exp_e2l_radial_cpu_kernel,
    exp_e2l_radial_tiled_cpu_kernel,
    exp_m2e_azimuthal_cpu_kernel,
    exp_m2e_azimuthal_tiled_cpu_kernel,
    exp_m2e_radial_cpu_kernel,
    exp_m2e_radial_tiled_cpu_kernel,
    exp_wigner_rotate_tiled_cpu_kernel,
)
from volumential.fmm._exp_m2l_native_c._kernels_rsr import (
    exp_rsr_cyclic_l2l_cpu_kernel,
    exp_rsr_cyclic_m2m_cpu_kernel,
    exp_rsr_l2l_fused_cpu_kernel,
    exp_rsr_m2m_fused_cpu_kernel,
)


# ---------------------------------------------------------------------------
# Bundled Native-C Handle Adapters (DirectCalls / SolverCalls / Tier-4 parity)
# ---------------------------------------------------------------------------


class _BundledCKernel(NativeCKernel):
    """Expose a :class:`~loopty.StageBundle` handle as a ``NativeCKernel``."""

    __slots__ = ("_bundle", "_checked", "_handle", "_written")

    def __init__(self, handle: Any, bundle: Any) -> None:
        self._inner = handle
        self._int_narrow_checks = ()
        self._handle = handle
        self._bundle = bundle
        written = frozenset(getattr(handle, "_written_names", ()))
        term_params = getattr(handle, "_term_params", {}) or {}
        checked: set[str] = set()
        for pname, ptyp in term_params.items():
            if pname in written:
                continue
            dt = getattr(ptyp, "dtype", None)
            if dt is not None and (
                getattr(dt, "kind", None) == "i"
                or str(dt).startswith(("int", "Fin", "Distinct"))
            ):
                checked.add(pname)
        self._checked = frozenset(checked)
        self._written = written

    @property
    def name(self) -> str:
        """Stage export name inside its compiled :class:`~loopty.StageBundle`."""
        return str(self._handle.name)

    @property
    def so_path(self) -> Any:
        """Path to the cached shared library backing this stage."""
        return self._handle.so_path

    @property
    def cache_hit(self) -> bool:
        """Whether this stage was loaded from an existing cache entry."""
        return bool(self._handle.cache_hit)

    @property
    def cache_tier(self) -> str:
        """Cache tier that satisfied compilation (``'memory'`` or ``'disk'``)."""
        return str(self._handle.cache_tier)

    @property
    def startup(self) -> str:
        """Startup status string matching ``NativeCKernel.startup``."""
        prefix = "loaded" if self._handle.cache_hit else "compiled"
        return f"{prefix}:{self._handle.cache_tier}"

    @property
    def cc_invocations(self) -> int:
        """Number of ``cc`` calls paid when compiling this stage's bundle."""
        return int(getattr(self._bundle, "cc_invocations", 0))

    @property
    def checked_inputs(self) -> frozenset[str]:
        """Names of read-only index inputs validated at call entry."""
        return self._checked

    @property
    def written(self) -> frozenset[str]:
        """Names of output arrays written by this stage."""
        return self._written

    def bind(self, *args: Any, **kwargs: Any) -> Any:
        """Bind fixed host arrays once for zero-overhead repeated calls."""
        return self._handle.bind(*args, **kwargs)

    def checking_once(self, *names: str) -> _BundledCKernel:
        """Return a view checking *names* once per live buffer."""
        fn = getattr(self._handle, "checking_once", None)
        return _BundledCKernel(fn(*names), self._bundle) if callable(fn) else self

    def auto_checking_once(self) -> _BundledCKernel:
        """Return a view memoizing value checks for read-only checked inputs."""
        fn = getattr(self._handle, "auto_checking_once", None)
        return _BundledCKernel(fn(), self._bundle) if callable(fn) else self

    def call_once(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the compiled stage once via Loopty's ``CallPlan``."""
        record = getattr(_KEEPING, "record", None)
        if record is not None and not record.in_step:
            record.do_not_keep()
        self._handle(*args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the stage in place on host NumPy buffers."""
        keeping = getattr(_KEEPING, "calls", None)
        if keeping is None or args:
            self.call_once(*args, **kwargs)
        else:
            keeping._call(self, kwargs)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._handle, attr)

    def __repr__(self) -> str:
        return (
            f"_BundledCKernel(name={self.name!r}, startup={self.startup!r}, "
            f"cc={self.cc_invocations})"
        )


class _AdaptedBundledKernel(NativeCKernel):
    """Zero-copy argument-mapping adapter onto a unified :class:`_BundledCKernel`."""

    __slots__ = ("_checked", "_map_kwargs", "_param_order", "_written")

    def __init__(
        self,
        inner: _BundledCKernel,
        map_kwargs: Callable[[dict[str, Any]], dict[str, Any]],
        *,
        param_order: tuple[str, ...] = (),
        checked: frozenset[str] | None = None,
        written: frozenset[str] | None = None,
    ) -> None:
        self._inner: Any = inner
        self._int_narrow_checks = ()
        self._map_kwargs = map_kwargs
        self._param_order = param_order
        self._checked = inner.checked_inputs if checked is None else checked
        self._written = inner.written if written is None else written

    def _normalize_kwargs(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> dict[str, Any]:
        merged = dict(kwargs)
        if args:
            if len(args) > len(self._param_order):
                raise TypeError(
                    f"{self.name}() takes at most {len(self._param_order)} "
                    f"positional arguments ({len(args)} given)"
                )
            for pname, val in zip(self._param_order, args, strict=False):
                if pname in merged:
                    raise TypeError(
                        f"{self.name}() got multiple values for argument {pname!r}"
                    )
                merged[pname] = val
        return self._map_kwargs(merged)

    @property
    def name(self) -> str:
        """Stage export name of the underlying bundled kernel."""
        return self._inner.name

    @property
    def so_path(self) -> Any:
        """Shared-library path of the underlying bundled kernel."""
        return self._inner.so_path

    @property
    def startup(self) -> str:
        """Startup status string of the underlying bundled kernel."""
        return self._inner.startup

    @property
    def checked_inputs(self) -> frozenset[str]:
        """Names of read-only index inputs validated at call entry."""
        return self._checked

    @property
    def written(self) -> frozenset[str]:
        """Names of output arrays written by this stage."""
        return self._written

    def bind(self, *args: Any, **kwargs: Any) -> Any:
        """Bind adapted host buffers onto the underlying bundled stage."""
        return self._inner.bind(**self._normalize_kwargs(args, kwargs))

    def checking_once(self, *names: str) -> _AdaptedBundledKernel:
        """Return a view checking *names* once per live buffer."""
        return _AdaptedBundledKernel(
            self._inner.checking_once(*names),
            self._map_kwargs,
            param_order=self._param_order,
            checked=self._checked,
            written=self._written,
        )

    def auto_checking_once(self) -> _AdaptedBundledKernel:
        """Return a view memoizing value checks for read-only checked inputs."""
        return _AdaptedBundledKernel(
            self._inner.auto_checking_once(),
            self._map_kwargs,
            param_order=self._param_order,
            checked=self._checked,
            written=self._written,
        )

    def call_once(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the adapted stage once without solver-call recording."""
        self._inner.call_once(**self._normalize_kwargs(args, kwargs))

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the adapted stage in place on host NumPy buffers."""
        keeping = getattr(_KEEPING, "calls", None)
        if keeping is None or args:
            self.call_once(*args, **kwargs)
        else:
            keeping._call(self, kwargs)

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._inner, attr)


# ---------------------------------------------------------------------------
# Schedule Builders (All using Schedule.with_ftz("auto"))
# ---------------------------------------------------------------------------


def _with_c_opts(sched: Schedule) -> Schedule:
    """Apply host ISA flags and automatic scoped FTZ+DAZ on narrow floats."""
    return sched.with_host_isa().with_ftz("auto")


def _spec_exp_p2m(dt: np.dtype[Any]) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_p2m_volume_kernel

    k = exp_p2m_volume_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: _with_c_opts(s.parallel(k.b))


def _spec_exp_octant_wh_fwd(dt: np.dtype[Any]) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_octant_wh_forward_kernel

    k = exp_octant_wh_forward_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        k,
        lambda s: _with_c_opts(
            s.expand_reduction(k.wh_buf).parallel(k.p).simd(k.mu)
        ),
    )


def _spec_exp_m2m_wh(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_m2m_apply_wh_kernel

    k = exp_m2m_apply_wh_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: _with_c_opts(s.parallel(k.p))


def _spec_exp_l2l_wh(dt: np.dtype[Any]) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_l2l_apply_wh_kernel

    k = exp_l2l_apply_wh_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        k,
        lambda s: _with_c_opts(
            s.expand_reduction(k.wh_loc).parallel(k.p).simd(k.mu)
        ),
    )


def _spec_exp_octant_wh_bwd(dt: np.dtype[Any]) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_octant_wh_backward_kernel

    k = exp_octant_wh_backward_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        k,
        lambda s: _with_c_opts(
            s.expand_reduction(k.loc_child).parallel(k.i).simd(k.mu)
        ),
    )


def _spec_exp_rsr_m2m_fused(
    dt: np.dtype[Any], max_sh: int = _MAX_RSR_SH
) -> tuple[Any, Any]:
    k = exp_rsr_m2m_fused_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, max_sh=int(max_sh)
    )
    return (
        k,
        lambda s: _with_c_opts(s.parallel(k.p).simd(k.d1).simd(k.d2).simd(k.d3)),
    )


def _spec_exp_rsr_l2l_fused(
    dt: np.dtype[Any], max_sh: int = _MAX_RSR_SH
) -> tuple[Any, Any]:
    k = exp_rsr_l2l_fused_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, max_sh=int(max_sh)
    )
    return (
        k,
        lambda s: _with_c_opts(
            s.parallel(k.p)
            .simd(k.k0)
            .simd(k.d1)
            .simd(k.d_ev)
            .simd(k.d_od)
            .simd(k.d3)
        ),
    )


def _spec_exp_rsr_cyclic_m2m(
    dt: np.dtype[Any], tile_p: int = 8, max_sh: int = _MAX_CYCLIC_SH
) -> tuple[Any, Any]:
    k = exp_rsr_cyclic_m2m_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_p=int(tile_p),
        max_sh=int(max_sh),
    )
    return k, lambda s: _with_c_opts(s.parallel(k.g))


def _spec_exp_rsr_cyclic_l2l(
    dt: np.dtype[Any], tile_p: int = 8, max_sh: int = _MAX_CYCLIC_SH
) -> tuple[Any, Any]:
    k = exp_rsr_cyclic_l2l_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_p=int(tile_p),
        max_sh=int(max_sh),
    )
    return k, lambda s: _with_c_opts(s.parallel(k.g))


def _spec_exp_wigner(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    k = exp_wigner_rotate_tiled_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_b=1,
        max_sh=_DEFAULT_WIGNER_SH,
        accumulate=bool(accumulate),
        use_l1_tile=False,
    )
    return k, lambda s: _with_c_opts(s.parallel(k.g).simd(k.r_d))


def _spec_exp_wigner_tiled(
    dt: np.dtype[Any],
    accumulate: bool,
    tile_b: int = 8,
    max_sh: int = _DEFAULT_WIGNER_SH,
) -> tuple[Any, Any]:
    k = exp_wigner_rotate_tiled_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_b=int(tile_b),
        max_sh=int(max_sh),
        accumulate=bool(accumulate),
        use_l1_tile=True,
    )
    return k, lambda s: _with_c_opts(s.parallel(k.g).simd(k.bi))


def _spec_exp_copy_rows(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = _exp_rows_transfer_cpu_kernel.specialize(
        T_val_e=dt, T_out_e=dt, accumulate=False
    )
    return k, lambda s: _with_c_opts(s.parallel(k.b).simd(k.s))


def _spec_exp_accum_rows(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = _exp_rows_transfer_cpu_kernel.specialize(
        T_val_e=dt, T_out_e=dt, accumulate=True
    )
    return k, lambda s: _with_c_opts(s.parallel(k.b).simd(k.s))


def _spec_flush_fp32_subnormals() -> tuple[Any, Any]:
    """Return an explicit FTZ-enabled float32 transfer spec (retires old kernel)."""
    k = _exp_rows_transfer_cpu_kernel.specialize(
        T_val_e=np.dtype(np.float32),
        T_out_e=np.dtype(np.float32),
        accumulate=False,
    )
    return k, lambda s: s.parallel(k.b).simd(k.s).with_host_isa().with_ftz("on")


def _spec_exp_m2e_radial(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_m2e_radial_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return k, lambda s: _with_c_opts(s.parallel(k.b).simd(k.c1).simd(k.c2))


def _spec_exp_m2e_radial_tiled(
    dt: np.dtype[Any],
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> tuple[Any, Any]:
    k = exp_m2e_radial_tiled_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_b=int(tile_b),
        max_sh_half=int(max_sh_half),
    )
    return k, lambda s: _with_c_opts(s.parallel(k.g).simd(k.bi).simd(k.bi2))


def _build_exp_m2e_radial_tiled_sched(
    dt: np.dtype[Any],
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> Schedule:
    return _sched_from_spec(_spec_exp_m2e_radial_tiled(dt, tile_b, max_sh_half))


def _spec_exp_m2e_azimuthal(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_m2e_azimuthal_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return k, lambda s: _with_c_opts(s.parallel(k.b))


def _spec_exp_m2e_azimuthal_ring(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_m2e_azimuthal_tiled_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_b=1,
        max_ch=_DEFAULT_TILED_CH_HALF,
        use_l1_pack=False,
    )
    return k, lambda s: _with_c_opts(s.parallel(k.g))


def _spec_exp_m2e_azimuthal_tiled(
    dt: np.dtype[Any],
    tile_b: int = 8,
    max_ch: int = _DEFAULT_TILED_CH_HALF,
    *,
    use_l1_pack: bool = True,
) -> tuple[Any, Any]:
    k = exp_m2e_azimuthal_tiled_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_b=int(tile_b),
        max_ch=int(max_ch),
        use_l1_pack=bool(use_l1_pack),
    )
    if use_l1_pack:
        return k, lambda s: _with_c_opts(s.parallel(k.g).simd(k.bi).simd(k.bi2))
    return k, lambda s: _with_c_opts(s.parallel(k.g).simd(k.bi_fb).simd(k.bi2_fb))


def _spec_exp_e2e_csr(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_e2e_csr_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return k, lambda s: _with_c_opts(s.parallel(k.t).simd(k.mu))


def _spec_exp_e2e_fp16_csr() -> tuple[Any, Any]:
    k = exp_e2e_fp16_csr_cpu_kernel
    return k, lambda s: _with_c_opts(s.parallel(k.t).simd(k.mu))


def _spec_exp_e2e_merge(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_e2e_merge_cpu_kernel.specialize(T_val_e=dt, T_mat_e=dt, T_out_e=dt)
    return k, lambda s: _with_c_opts(s.parallel(k.sl).simd(k.mu))


def _spec_exp_e2e_split_z(dt: np.dtype[Any]) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_e2e_split_z_kernel

    k = exp_e2e_split_z_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: _with_c_opts(s.parallel(k.t).simd(k.mu))


def _spec_exp_e2e_split_y(dt: np.dtype[Any]) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_e2e_split_y_kernel

    k = exp_e2e_split_y_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: _with_c_opts(s.parallel(k.t).simd(k.mu))


def _spec_exp_e2l_azimuthal(dt: np.dtype[Any]) -> tuple[Any, Any]:
    k = exp_e2l_azimuthal_tiled_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, tile_b=1
    )
    return k, lambda s: _with_c_opts(s.parallel(k.g))


def _spec_exp_e2l_azimuthal_ring(dt: np.dtype[Any]) -> tuple[Any, Any]:
    return _spec_exp_e2l_azimuthal(dt)


def _spec_exp_e2l_azimuthal_tiled(
    dt: np.dtype[Any], tile_b: int = 8
) -> tuple[Any, Any]:
    k = exp_e2l_azimuthal_tiled_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, tile_b=int(tile_b)
    )
    return k, lambda s: _with_c_opts(s.parallel(k.g).simd(k.bi).simd(k.bi2))


def _spec_exp_e2l_radial(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    k = exp_e2l_radial_cpu_kernel.specialize(
        T_val_e=dt, T_mat_e=dt, T_out_e=dt, accumulate=bool(accumulate)
    )
    return k, lambda s: _with_c_opts(s.parallel(k.b).simd(k.sh))


def _spec_exp_e2l_radial_tiled(
    dt: np.dtype[Any],
    accumulate: bool,
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> tuple[Any, Any]:
    k = exp_e2l_radial_tiled_cpu_kernel.specialize(
        T_val_e=dt,
        T_mat_e=dt,
        T_out_e=dt,
        tile_b=int(tile_b),
        max_sh_half=int(max_sh_half),
        accumulate=bool(accumulate),
    )
    return k, lambda s: _with_c_opts(s.parallel(k.g).simd(k.bi).simd(k.bi2))


def _build_exp_e2l_radial_tiled_sched(
    dt: np.dtype[Any],
    accumulate: bool,
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> Schedule:
    return _sched_from_spec(
        _spec_exp_e2l_radial_tiled(dt, accumulate, tile_b, max_sh_half)
    )


def _spec_exp_l2p(
    val_dt: np.dtype[Any], out_dt: np.dtype[Any], accumulate: bool
) -> tuple[Any, Any]:
    from volumential.fmm.exp_m2l import exp_l2p_volume_kernel

    k = exp_l2p_volume_kernel.specialize(
        T_val=val_dt, T_mat=val_dt, T_out=out_dt, accumulate=bool(accumulate)
    )
    return k, lambda s: _with_c_opts(s.parallel(k.b))


def _spec_exp_list34(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    from volumential.fmm.taylor_m2l.kernels import taylor_list34_csr_cpu_kernel

    acc = bool(accumulate)
    k = taylor_list34_csr_cpu_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=acc
    )
    return k, lambda s: _with_c_opts(s.parallel(k.t).simd(k.r if acc else k.r[1]))


def _sched_from_spec(spec: tuple[Any, Any]) -> Schedule:
    """Build a :class:`~loopty.Schedule` from a ``(kernel, sched_fn)`` spec."""
    k, fn = spec
    return fn(Schedule(k, target="c"))


def all_exp_native_c_schedules(dtype: Any = np.float64) -> tuple[Schedule, ...]:
    """Return every Native-C ``Schedule`` used by :mod:`exp_m2l` for ISL gates."""
    dt = np.dtype(dtype)
    return tuple(
        _sched_from_spec(sp)
        for sp in (
            _spec_exp_p2m(dt),
            _spec_exp_octant_wh_fwd(dt),
            _spec_exp_m2m_wh(dt, False),
            _spec_exp_m2m_wh(dt, True),
            _spec_exp_l2l_wh(dt),
            _spec_exp_octant_wh_bwd(dt),
            _spec_exp_rsr_m2m_fused(dt),
            _spec_exp_rsr_l2l_fused(dt),
            _spec_exp_rsr_cyclic_m2m(dt, 8, 400),
            _spec_exp_rsr_cyclic_m2m(dt, 1, 400),
            _spec_exp_rsr_cyclic_l2l(dt, 8, 400),
            _spec_exp_rsr_cyclic_l2l(dt, 1, 400),
            _spec_exp_wigner(dt, False),
            _spec_exp_wigner(dt, True),
            _spec_exp_wigner_tiled(dt, False, 8),
            _spec_exp_wigner_tiled(dt, True, 8),
            _spec_exp_copy_rows(dt),
            _spec_exp_accum_rows(dt),
            _spec_flush_fp32_subnormals(),
            _spec_exp_m2e_radial(dt),
            _spec_exp_m2e_radial_tiled(dt, 8),
            _spec_exp_m2e_azimuthal(dt),
            _spec_exp_m2e_azimuthal_ring(dt),
            _spec_exp_m2e_azimuthal_tiled(dt, 8),
            _spec_exp_e2e_csr(dt),
            _spec_exp_e2e_fp16_csr(),
            _spec_exp_e2e_merge(dt),
            _spec_exp_e2e_split_z(dt),
            _spec_exp_e2e_split_y(dt),
            _spec_exp_e2l_azimuthal(dt),
            _spec_exp_e2l_azimuthal_tiled(dt, 8),
            _spec_exp_e2l_radial(dt, False),
            _spec_exp_e2l_radial(dt, True),
            _spec_exp_e2l_radial_tiled(dt, False, 8),
            _spec_exp_e2l_radial_tiled(dt, True, 8),
            _spec_exp_l2p(dt, dt, False),
            _spec_exp_l2p(dt, dt, True),
            _spec_exp_list34(dt, False),
            _spec_exp_list34(dt, True),
        )
    )


# ---------------------------------------------------------------------------
# Single-cc StageBundle Cache (1 cc invocation per solver family)
# ---------------------------------------------------------------------------

_BUNDLE_LOCK = threading.Lock()
_BUNDLE_CACHE: dict[tuple[Any, ...], dict[str, _BundledCKernel]] = {}


# Guarded Fin[n] <= max_sh* scratch accesses whose bounds hold by
# entry-validated Fin[n] plus the enclosing ``if n <= cap:`` guard.
_GUARDED_SCRATCH_WAIVER_SUFFIXES: dict[str, tuple[str, ...]] = {
    "exp_wigner_rotate_tiled_cpu_kernel": ("S4:read:inp_t[w_col[k, r], bi]",),
    "exp_m2e_radial_tiled_cpu_kernel": (
        "S8:read:mp_ev_t[ev_id[c, re], bi]",
        "S9:read:mp_od_t[od_id[c, ro], bi2]",
    ),
    "exp_e2l_radial_tiled_cpu_kernel": (
        "S8:acc:loc_ev_t[ev_id[c, re], bi]",
        "S9:acc:loc_od_t[od_id[c, ro], bi2]",
    ),
    "exp_rsr_m2m_fused_cpu_kernel": ("S19:read:par_rot[rz_partner[r4], k4]",),
    "exp_rsr_l2l_fused_cpu_kernel": (
        "S22:read:ch_rot[rz_partner[mu], 0, oct_to_k[par_child_oct[p, ic]]]",
        "S22:read:ch_rot[rz_partner[mu], 1, oct_to_k[par_child_oct[p, ic]]]",
    ),
}


def _compile_stage_bundle(
    cache_key: tuple[Any, ...],
    bundle_name: str,
    build_specs: Callable[[], Mapping[str, tuple[Any, Any]]],
) -> dict[str, _BundledCKernel]:
    """Compile *build_specs* into one cached ``.so`` via ``StageBundle``."""
    hit = _BUNDLE_CACHE.get(cache_key)
    if hit is not None:
        return hit
    with _BUNDLE_LOCK:
        hit = _BUNDLE_CACHE.get(cache_key)
        if hit is not None:
            return hit
    specs = build_specs()
    stages = {nm: _sched_from_spec(sp) for nm, sp in specs.items()}
    guarded_waivers: list[str] = []
    for k, _fn in specs.values():
        kstr = str(k)
        kname = kstr.split()[1] if kstr.startswith("<kernel ") else kstr
        base = kname.split("__", 1)[0]
        for suff in _GUARDED_SCRATCH_WAIVER_SUFFIXES.get(base, ()):
            guarded_waivers.append(f"in-bounds:{kname}:{suff}")
    cc = find_c_compiler()
    with contextlib.ExitStack() as stack:
        stack.enter_context(_with_volumential_cache_dir())
        for fid in guarded_waivers:
            stack.enter_context(
                waive(
                    fid,
                    reason="Fin[n] index validated at entry and guarded by n <= cap",
                )
            )
        compiled = StageBundle(
            stages,
            name=bundle_name,
            explicit_cc=cc,
        ).compile()
    wrapped: dict[str, _BundledCKernel] = {}
    for nm in stages:
        h = compiled[nm]
        auto_fn = getattr(h, "auto_checking_once", None)
        if callable(auto_fn):
            h = auto_fn()
        wrapped[nm] = _BundledCKernel(h, compiled)
    with _BUNDLE_LOCK:
        _BUNDLE_CACHE[cache_key] = wrapped
    return wrapped


def _dt_tag(dt: np.dtype[Any]) -> str:
    return "f32" if dt == np.dtype(np.float32) else "f64"


def _exp_core_bundle(dt_str: str) -> dict[str, _BundledCKernel]:
    """Compile hot core ExpM2L stages (P2M/L2P/E2E/rows) in **1 ``cc`` call**."""
    dt = np.dtype(dt_str)
    tag = _dt_tag(dt)

    def _build() -> dict[str, tuple[Any, Any]]:
        specs: dict[str, tuple[Any, Any]] = {
            "p2m": _spec_exp_p2m(dt),
            "l2p_ow": _spec_exp_l2p(dt, dt, False),
            "l2p_acc": _spec_exp_l2p(dt, dt, True),
            "copy_rows": _spec_exp_copy_rows(dt),
            "accum_rows": _spec_exp_accum_rows(dt),
            "e2e_csr": _spec_exp_e2e_csr(dt),
            "e2e_merge": _spec_exp_e2e_merge(dt),
            "e2e_split_z": _spec_exp_e2e_split_z(dt),
            "e2e_split_y": _spec_exp_e2e_split_y(dt),
        }
        if dt == np.dtype(np.float32):
            specs["e2e_fp16"] = _spec_exp_e2e_fp16_csr()
        return specs

    return _compile_stage_bundle(("core", dt.str), f"exp_m2l_core_{tag}", _build)


def _exp_m2l_untiled_bundle(dt_str: str) -> dict[str, _BundledCKernel]:
    """Compile untiled M2L fallback stages in **1 ``cc`` call**."""
    dt = np.dtype(dt_str)
    return _compile_stage_bundle(
        ("m2l_untiled", dt.str),
        f"exp_m2l_untiled_{_dt_tag(dt)}",
        lambda: {
            "wigner_ow": _spec_exp_wigner(dt, False),
            "wigner_acc": _spec_exp_wigner(dt, True),
            "m2e_rad": _spec_exp_m2e_radial(dt),
            "e2l_rad_ow": _spec_exp_e2l_radial(dt, False),
            "e2l_rad_acc": _spec_exp_e2l_radial(dt, True),
            "m2e_az_ring": _spec_exp_m2e_azimuthal_ring(dt),
            "e2l_az_ring": _spec_exp_e2l_azimuthal_ring(dt),
        },
    )


def _exp_list34_bundle(dt_str: str) -> dict[str, _BundledCKernel]:
    """Compile adaptive List-3 / List-4 stages in **1 ``cc`` call**."""
    dt = np.dtype(dt_str)
    return _compile_stage_bundle(
        ("list34", dt.str),
        f"exp_m2l_l34_{_dt_tag(dt)}",
        lambda: {
            "list34_ow": _spec_exp_list34(dt, False),
            "list34_acc": _spec_exp_list34(dt, True),
        },
    )


def _exp_m2e_az_dense_bundle(dt_str: str) -> dict[str, _BundledCKernel]:
    """Compile legacy dense azimuthal M2E in 1 ``cc`` call."""
    dt = np.dtype(dt_str)
    return _compile_stage_bundle(
        ("m2e_az_dense", dt.str),
        f"exp_m2e_az_{_dt_tag(dt)}",
        lambda: {"m2e_az": _spec_exp_m2e_azimuthal(dt)},
    )


def _exp_m2l_tiled_bundle(
    dt_str: str,
    tile_b: int,
    sh_cap: int,
    ch_cap: int | None,
    wig_cap: int | None,
) -> dict[str, _BundledCKernel]:
    """Compile active L1-tiled M2L bucket stages in **1 ``cc`` call**."""
    dt = np.dtype(dt_str)
    eff_ch = _DEFAULT_TILED_CH_HALF if ch_cap is None else int(ch_cap)
    use_l1_ch = ch_cap is not None

    def _build() -> dict[str, tuple[Any, Any]]:
        specs: dict[str, tuple[Any, Any]] = {
            "m2e_rad_t": _spec_exp_m2e_radial_tiled(dt, tile_b, sh_cap),
            "m2e_az_t": _spec_exp_m2e_azimuthal_tiled(
                dt, tile_b, eff_ch, use_l1_pack=use_l1_ch
            ),
            "e2l_az_t": _spec_exp_e2l_azimuthal_tiled(dt, tile_b),
            "e2l_rad_ow_t": _spec_exp_e2l_radial_tiled(dt, False, tile_b, sh_cap),
            "e2l_rad_acc_t": _spec_exp_e2l_radial_tiled(dt, True, tile_b, sh_cap),
        }
        if wig_cap is not None:
            specs["wigner_ow_t"] = _spec_exp_wigner_tiled(dt, False, tile_b, wig_cap)
            specs["wigner_acc_t"] = _spec_exp_wigner_tiled(dt, True, tile_b, wig_cap)
        return specs

    bname = (
        f"exp_m2l_tiled_{_dt_tag(dt)}_b{tile_b}_s{sh_cap}_"
        f"c{eff_ch}{'l' if use_l1_ch else 'd'}_w{wig_cap or 0}"
    )
    return _compile_stage_bundle(
        ("m2l_tiled", dt.str, int(tile_b), int(sh_cap), ch_cap, wig_cap),
        bname,
        _build,
    )


def _exp_wh_bundle(dt_str: str) -> dict[str, _BundledCKernel]:
    """Compile all Walsh--Hadamard M2M/L2L stages in **1 ``cc`` call**."""
    dt = np.dtype(dt_str)
    return _compile_stage_bundle(
        ("wh", dt.str),
        f"exp_wh_{_dt_tag(dt)}",
        lambda: {
            "wh_fwd": _spec_exp_octant_wh_fwd(dt),
            "m2m_ow": _spec_exp_m2m_wh(dt, False),
            "m2m_acc": _spec_exp_m2m_wh(dt, True),
            "l2l": _spec_exp_l2l_wh(dt),
            "wh_bwd": _spec_exp_octant_wh_bwd(dt),
        },
    )


def _exp_rsr_cyclic_bundle(
    dt_str: str, tile_p: int, max_sh: int
) -> dict[str, _BundledCKernel]:
    """Compile cyclic RSR M2M+L2L for ``tile_p`` in **1 ``cc`` call**."""
    dt = np.dtype(dt_str)
    tp = int(tile_p)
    ms = int(max_sh)
    return _compile_stage_bundle(
        ("rsr_cyclic", dt.str, tp, ms),
        f"exp_rsr_cyclic_{_dt_tag(dt)}_p{tp}_s{ms}",
        lambda: {
            f"m2m_{tp}": _spec_exp_rsr_cyclic_m2m(dt, tp, ms),
            f"l2l_{tp}": _spec_exp_rsr_cyclic_l2l(dt, tp, ms),
        },
    )


def _exp_rsr_fused_bundle(dt_str: str, max_sh: int) -> dict[str, _BundledCKernel]:
    """Compile 4-diagonal Yukawa RSR M2M+L2L in **1 ``cc`` call**."""
    dt = np.dtype(dt_str)
    ms = int(max_sh)
    return _compile_stage_bundle(
        ("rsr_fused", dt.str, ms),
        f"exp_rsr_fused_{_dt_tag(dt)}_s{ms}",
        lambda: {
            "m2m": _spec_exp_rsr_m2m_fused(dt, ms),
            "l2l": _spec_exp_rsr_l2l_fused(dt, ms),
        },
    )


def _exp_l2p_mixed_bundle(
    val_dt_str: str, out_dt_str: str
) -> dict[str, _BundledCKernel]:
    """Compile mixed-precision L2P (ow/acc) in **1 ``cc`` call**."""
    vdt, odt = np.dtype(val_dt_str), np.dtype(out_dt_str)
    return _compile_stage_bundle(
        ("l2p_mixed", vdt.str, odt.str),
        f"exp_l2p_{_dt_tag(vdt)}_{_dt_tag(odt)}",
        lambda: {
            "l2p_ow": _spec_exp_l2p(vdt, odt, False),
            "l2p_acc": _spec_exp_l2p(vdt, odt, True),
        },
    )


def _exp_wigner_tiled_bundle(
    dt_str: str, tile_b: int, max_sh: int
) -> dict[str, _BundledCKernel]:
    """Compile standalone tiled Wigner (ow/acc) in 1 ``cc`` call for direct tests."""
    dt = np.dtype(dt_str)
    tb, ms = int(tile_b), int(max_sh)
    return _compile_stage_bundle(
        ("wigner_t", dt.str, tb, ms),
        f"exp_wigner_{_dt_tag(dt)}_b{tb}_s{ms}",
        lambda: {
            "ow": _spec_exp_wigner_tiled(dt, False, tb, ms),
            "acc": _spec_exp_wigner_tiled(dt, True, tb, ms),
        },
    )


def _clear_family(prefix: str) -> None:
    """Drop cached bundle entries matching *prefix* and Loopty's in-mem C cache."""
    with _BUNDLE_LOCK:
        for k in [k for k in _BUNDLE_CACHE if k[0] == prefix]:
            del _BUNDLE_CACHE[k]
    clear_c_cache_memory()


def _attach_cache_clear(fn: Any, prefix: str) -> Any:
    """Attach a ``cache_clear()`` hook for backward compatibility with tests."""
    fn.cache_clear = lambda: _clear_family(prefix)
    return fn


def _map_wigner_2d(kw: dict[str, Any]) -> dict[str, Any]:
    inp = kw["inp"]
    out = kw["out"]
    return {
        "inp": inp[:, None, :] if inp.ndim == 2 else inp,
        "w_val": kw["w_val"],
        "w_col": kw["w_col"],
        "out": out[:, None, :] if out.ndim == 2 else out,
    }


def _map_m2e_az_ring(kw: dict[str, Any]) -> dict[str, Any]:
    c_ring = kw["c_ring"]
    w_re = kw["w_re"]
    w_im = kw["w_im"]
    az_re = kw.get("az_re_t")
    if az_re is None:
        az_re = np.ascontiguousarray(kw["az_re"].T)
    az_im = kw.get("az_im_t")
    if az_im is None:
        az_im = np.ascontiguousarray(kw["az_im"].T)
    return {
        "c_ring_t": c_ring[:, :, :, None] if c_ring.ndim == 3 else c_ring,
        "ring_mode_idx": kw["ring_mode_idx"],
        "ch_re_idx": kw["ch_re_idx"],
        "ch_im_idx": kw["ch_im_idx"],
        "az_re_t": az_re,
        "az_im_t": az_im,
        "w_re": w_re[:, None, :] if w_re.ndim == 2 else w_re,
        "w_im": w_im[:, None, :] if w_im.ndim == 2 else w_im,
    }


def _map_e2l_az_dense(kw: dict[str, Any]) -> dict[str, Any]:
    v_re = kw["v_re"]
    v_im = kw["v_im"]
    d_ring = kw["d_ring"]
    n_ch = int(d_ring.shape[2])
    ch_all = np.arange(n_ch, dtype=np.int32)
    return {
        "v_re": v_re[:, None, :] if v_re.ndim == 2 else v_re,
        "v_im": v_im[:, None, :] if v_im.ndim == 2 else v_im,
        "ring_mode_idx": kw["ring_mode_idx"],
        "ch_re_idx": ch_all,
        "ch_im_idx": ch_all,
        "az_adj_re_t": np.ascontiguousarray(kw["az_adj_re"]),
        "az_adj_im_t": np.ascontiguousarray(kw["az_adj_im"]),
        "d_ring_t": d_ring[:, :, :, None] if d_ring.ndim == 3 else d_ring,
    }


def _map_e2l_az_ring(kw: dict[str, Any]) -> dict[str, Any]:
    v_re = kw["v_re"]
    v_im = kw["v_im"]
    d_ring = kw["d_ring"]
    az_re = kw.get("az_adj_re_t")
    if az_re is None:
        az_re = np.ascontiguousarray(kw["az_adj_re"].T)
    az_im = kw.get("az_adj_im_t")
    if az_im is None:
        az_im = np.ascontiguousarray(kw["az_adj_im"].T)
    return {
        "v_re": v_re[:, None, :] if v_re.ndim == 2 else v_re,
        "v_im": v_im[:, None, :] if v_im.ndim == 2 else v_im,
        "ring_mode_idx": kw["ring_mode_idx"],
        "ch_re_idx": kw["ch_re_idx"],
        "ch_im_idx": kw["ch_im_idx"],
        "az_adj_re_t": az_re,
        "az_adj_im_t": az_im,
        "d_ring_t": d_ring[:, :, :, None] if d_ring.ndim == 3 else d_ring,
    }


# ---------------------------------------------------------------------------
# Backward-Compatible Stage Accessors (Backing all callers & unit tests)
# ---------------------------------------------------------------------------


def _exp_p2m_knl(dt_str: str) -> _BundledCKernel:
    return _exp_core_bundle(dt_str)["p2m"]


def _exp_wh_fwd_knl(dt_str: str) -> _BundledCKernel:
    return _exp_wh_bundle(dt_str)["wh_fwd"]


def _exp_m2m_knl(dt_str: str, accumulate: bool) -> _BundledCKernel:
    return _exp_wh_bundle(dt_str)["m2m_acc" if accumulate else "m2m_ow"]


def _exp_l2l_knl(dt_str: str) -> _BundledCKernel:
    return _exp_wh_bundle(dt_str)["l2l"]


def _exp_wh_bwd_knl(dt_str: str) -> _BundledCKernel:
    return _exp_wh_bundle(dt_str)["wh_bwd"]


def _exp_rsr_m2m_fused_knl(
    dt_str: str, max_sh: int = _MAX_RSR_SH
) -> _BundledCKernel:
    return _exp_rsr_fused_bundle(dt_str, int(max_sh))["m2m"]


def _exp_rsr_l2l_fused_knl(
    dt_str: str, max_sh: int = _MAX_RSR_SH
) -> _BundledCKernel:
    return _exp_rsr_fused_bundle(dt_str, int(max_sh))["l2l"]


def _exp_rsr_cyclic_m2m_knl(
    dt_str: str, tile_p: int = 8, max_sh: int = _MAX_CYCLIC_SH
) -> _BundledCKernel:
    tp = int(tile_p)
    ms = int(max_sh)
    return _exp_rsr_cyclic_bundle(dt_str, tp, ms)[f"m2m_{tp}"]


def _exp_rsr_cyclic_l2l_knl(
    dt_str: str, tile_p: int = 8, max_sh: int = _MAX_CYCLIC_SH
) -> _BundledCKernel:
    tp = int(tile_p)
    ms = int(max_sh)
    return _exp_rsr_cyclic_bundle(dt_str, tp, ms)[f"l2l_{tp}"]


def _exp_wigner_knl(dt_str: str, accumulate: bool) -> _AdaptedBundledKernel:
    key = "wigner_acc" if accumulate else "wigner_ow"
    inner = _exp_m2l_untiled_bundle(dt_str)[key]
    return _AdaptedBundledKernel(
        inner,
        _map_wigner_2d,
        param_order=("inp", "w_val", "w_col", "out"),
        checked=frozenset({"w_col"}),
        written=frozenset({"out"}),
    )


def _exp_wigner_tiled_knl(
    dt_str: str,
    accumulate: bool,
    tile_b: int = 8,
    max_sh: int = _DEFAULT_WIGNER_SH,
) -> _BundledCKernel:
    return _exp_wigner_tiled_bundle(dt_str, int(tile_b), int(max_sh))[
        "acc" if accumulate else "ow"
    ]


def _exp_copy_rows_knl(dt_str: str) -> _BundledCKernel:
    return _exp_core_bundle(dt_str)["copy_rows"]


def _exp_accum_rows_knl(dt_str: str) -> _BundledCKernel:
    return _exp_core_bundle(dt_str)["accum_rows"]


def _exp_m2e_rad_knl(dt_str: str) -> _BundledCKernel:
    return _exp_m2l_untiled_bundle(dt_str)["m2e_rad"]


def _exp_m2e_rad_tiled_knl(
    dt_str: str, tile_b: int = 8, max_sh_half: int = _MAX_TILED_SH_HALF
) -> _BundledCKernel:
    return _exp_m2l_tiled_bundle(
        dt_str, int(tile_b), int(max_sh_half), _DEFAULT_TILED_CH_HALF, None
    )["m2e_rad_t"]


def _exp_m2e_az_knl(dt_str: str) -> _BundledCKernel:
    return _exp_m2e_az_dense_bundle(dt_str)["m2e_az"]


def _exp_m2e_az_ring_knl(dt_str: str) -> _AdaptedBundledKernel:
    inner = _exp_m2l_untiled_bundle(dt_str)["m2e_az_ring"]
    return _AdaptedBundledKernel(
        inner,
        _map_m2e_az_ring,
        param_order=(
            "c_ring",
            "ring_mode_idx",
            "ch_re_idx",
            "ch_im_idx",
            "az_re",
            "az_im",
            "w_re",
            "w_im",
        ),
        checked=frozenset({"ring_mode_idx", "ch_re_idx", "ch_im_idx"}),
        written=frozenset({"w_re", "w_im"}),
    )


def _exp_m2e_az_tiled_knl(
    dt_str: str, tile_b: int = 8, max_ch: int = _DEFAULT_TILED_CH_HALF
) -> _BundledCKernel:
    return _exp_m2l_tiled_bundle(
        dt_str, int(tile_b), _MAX_TILED_SH_HALF, int(max_ch), None
    )["m2e_az_t"]


def _exp_e2e_csr_knl(dt_str: str) -> _BundledCKernel:
    return _exp_core_bundle(dt_str)["e2e_csr"]


def _exp_e2e_fp16_knl() -> _BundledCKernel:
    return _exp_core_bundle(np.dtype(np.float32).str)["e2e_fp16"]


def _exp_e2e_merge_knl(dt_str: str) -> _BundledCKernel:
    return _exp_core_bundle(dt_str)["e2e_merge"]


def _exp_e2e_split_z_knl(dt_str: str) -> _BundledCKernel:
    return _exp_core_bundle(dt_str)["e2e_split_z"]


def _exp_e2e_split_y_knl(dt_str: str) -> _BundledCKernel:
    return _exp_core_bundle(dt_str)["e2e_split_y"]


def _exp_e2l_az_knl(dt_str: str) -> _AdaptedBundledKernel:
    inner = _exp_m2l_untiled_bundle(dt_str)["e2l_az_ring"]
    return _AdaptedBundledKernel(
        inner,
        _map_e2l_az_dense,
        param_order=(
            "v_re",
            "v_im",
            "ring_mode_idx",
            "az_adj_re",
            "az_adj_im",
            "d_ring",
        ),
        checked=frozenset({"ring_mode_idx"}),
        written=frozenset({"d_ring"}),
    )


def _exp_e2l_az_ring_knl(dt_str: str) -> _AdaptedBundledKernel:
    inner = _exp_m2l_untiled_bundle(dt_str)["e2l_az_ring"]
    return _AdaptedBundledKernel(
        inner,
        _map_e2l_az_ring,
        param_order=(
            "v_re",
            "v_im",
            "ring_mode_idx",
            "ch_re_idx",
            "ch_im_idx",
            "az_adj_re",
            "az_adj_im",
            "d_ring",
        ),
        checked=frozenset({"ring_mode_idx", "ch_re_idx", "ch_im_idx"}),
        written=frozenset({"d_ring"}),
    )


def _exp_e2l_az_tiled_knl(dt_str: str, tile_b: int = 8) -> _BundledCKernel:
    return _exp_m2l_tiled_bundle(
        dt_str, int(tile_b), _MAX_TILED_SH_HALF, _DEFAULT_TILED_CH_HALF, None
    )["e2l_az_t"]


def _exp_e2l_rad_knl(dt_str: str, accumulate: bool) -> _BundledCKernel:
    return _exp_m2l_untiled_bundle(dt_str)[
        "e2l_rad_acc" if accumulate else "e2l_rad_ow"
    ]


def _exp_e2l_rad_tiled_knl(
    dt_str: str,
    accumulate: bool,
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> _BundledCKernel:
    return _exp_m2l_tiled_bundle(
        dt_str, int(tile_b), int(max_sh_half), _DEFAULT_TILED_CH_HALF, None
    )["e2l_rad_acc_t" if accumulate else "e2l_rad_ow_t"]


def _exp_l2p_knl(
    val_dt_str: str, out_dt_str: str, accumulate: bool
) -> _BundledCKernel:
    vdt, odt = np.dtype(val_dt_str), np.dtype(out_dt_str)
    key = "l2p_acc" if accumulate else "l2p_ow"
    if vdt == odt:
        return _exp_core_bundle(vdt.str)[key]
    return _exp_l2p_mixed_bundle(vdt.str, odt.str)[key]


def _exp_list34_knl(dt_str: str, accumulate: bool) -> _BundledCKernel:
    return _exp_list34_bundle(dt_str)["list34_acc" if accumulate else "list34_ow"]


for _fn, _fam in (
    (_exp_p2m_knl, "core"),
    (_exp_wh_fwd_knl, "wh"),
    (_exp_m2m_knl, "wh"),
    (_exp_l2l_knl, "wh"),
    (_exp_wh_bwd_knl, "wh"),
    (_exp_rsr_m2m_fused_knl, "rsr_fused"),
    (_exp_rsr_l2l_fused_knl, "rsr_fused"),
    (_exp_rsr_cyclic_m2m_knl, "rsr_cyclic"),
    (_exp_rsr_cyclic_l2l_knl, "rsr_cyclic"),
    (_exp_wigner_knl, "m2l_untiled"),
    (_exp_wigner_tiled_knl, "wigner_t"),
    (_exp_copy_rows_knl, "core"),
    (_exp_accum_rows_knl, "core"),
    (_exp_m2e_rad_knl, "m2l_untiled"),
    (_exp_m2e_rad_tiled_knl, "m2l_tiled"),
    (_exp_m2e_az_knl, "m2e_az_dense"),
    (_exp_m2e_az_ring_knl, "m2l_untiled"),
    (_exp_m2e_az_tiled_knl, "m2l_tiled"),
    (_exp_e2e_csr_knl, "core"),
    (_exp_e2e_fp16_knl, "core"),
    (_exp_e2e_merge_knl, "core"),
    (_exp_e2e_split_z_knl, "core"),
    (_exp_e2e_split_y_knl, "core"),
    (_exp_e2l_az_knl, "m2l_untiled"),
    (_exp_e2l_az_ring_knl, "m2l_untiled"),
    (_exp_e2l_az_tiled_knl, "m2l_tiled"),
    (_exp_e2l_rad_knl, "m2l_untiled"),
    (_exp_e2l_rad_tiled_knl, "m2l_tiled"),
    (_exp_l2p_knl, "core"),
    (_exp_list34_knl, "list34"),
):
    _attach_cache_clear(_fn, _fam)


def clear_exp_native_c_cache() -> None:
    """Clear all cached compiled Native-C StageBundles for :mod:`exp_m2l`."""
    with _BUNDLE_LOCK:
        _BUNDLE_CACHE.clear()
    clear_c_cache_memory()
