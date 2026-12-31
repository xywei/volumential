# SPDX-License-Identifier: MIT
"""Single-``cc`` :class:`~loopty.StageBundle` compiler & cache for 3D ``exp_m2l``."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle, waive
from loopty.backends.c_cache import clear_c_cache_memory

from volumential._runtime.native_c_backend import (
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
    exp_e2l_radial_cpu_kernel,
    exp_m2e_azimuthal_cpu_kernel,
    exp_m2e_radial_cpu_kernel,
    exp_wigner_rotate_tiled_cpu_kernel,
)
from volumential.fmm._exp_m2l_native_c._kernels_rsr import (
    exp_rsr_cyclic_l2l_cpu_kernel,
    exp_rsr_cyclic_m2m_cpu_kernel,
    exp_rsr_l2l_fused_cpu_kernel,
    exp_rsr_m2m_fused_cpu_kernel,
)
from volumential.fmm.taylor_m2l._native_c import _bundles as _tb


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
        self._checked = frozenset(
            pname
            for pname, ptyp in term_params.items()
            if pname not in written
            and (dt := getattr(ptyp, "dtype", None)) is not None
            and (
                getattr(dt, "kind", None) == "i"
                or str(dt).startswith(("int", "Fin", "Distinct"))
            )
        )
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
        tag = "loaded" if self._handle.cache_hit else "compiled"
        return f"{tag}:{self._handle.cache_tier}"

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

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._handle, attr)

    def __repr__(self) -> str:
        return (
            f"_BundledCKernel(name={self.name!r}, "
            f"startup={self.startup!r}, cc={self.cc_invocations})"
        )


class _AdaptedBundledKernel(NativeCKernel):
    """Zero-copy argument-mapping adapter onto a :class:`_BundledCKernel`."""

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

    def _invoke_once(self, *args: Any, **kwargs: Any) -> None:
        """Invoke the underlying bundled handle once with mapped arguments."""
        self._inner._invoke_once(**self._normalize_kwargs(args, kwargs))

    def __getattr__(self, attr: str) -> Any:
        return getattr(self._inner, attr)


def _with_c_opts(sched: Schedule) -> Schedule:
    """Apply host ISA flags and automatic scoped FTZ+DAZ on narrow floats."""
    return sched.with_host_isa().with_ftz("auto")


def _wrap_ftz(spec: tuple[Any, Any]) -> tuple[Any, Any]:
    """Attach ``with_ftz('auto')`` to a ``taylor_m2l`` ``(kernel, fn)`` spec."""
    k, fn = spec
    return k, lambda s: fn(s).with_ftz("auto")


def _fwd_ftz(
    tb_fn: Callable[..., tuple[Any, Any]],
) -> Callable[..., tuple[Any, Any]]:
    """Wrap a ``taylor_m2l._bundles`` spec builder with ``with_ftz('auto')``."""

    def _fn(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        return _wrap_ftz(tb_fn(*args, **kwargs))

    _fn.__doc__ = f"FTZ-wrapped ExpM2L spec delegating to ``{tb_fn.__name__}``."
    return _fn


def _espec(
    base_k: Any, par: str, *simd: str, dt: np.dtype[Any], **kw: Any
) -> tuple[Any, Any]:
    """Specialize an ``exp_m2l`` CPU kernel for *dt*/*kw* with parallel + SIMD."""
    dp = getattr(base_k, "unbound_type_params", ())
    dnames = {getattr(p, "name", str(p)) for p in dp}
    for nm in ("T_val_e", "T_mat_e", "T_out_e"):
        if nm in dnames and nm not in kw:
            kw[nm] = dt
    k = base_k.specialize(**kw)

    def _fn(s: Schedule) -> Schedule:
        s = s.parallel(getattr(k, par))
        for sa in simd:
            s = s.simd(getattr(k, sa))
        return _with_c_opts(s)

    return k, _fn


_spec_exp_octant_wh_fwd = _fwd_ftz(_tb._spec_octant_wh_fwd)
_spec_exp_m2m_wh = _fwd_ftz(_tb._spec_m2m_wh)
_spec_exp_l2l_wh = _fwd_ftz(_tb._spec_l2l_wh)
_spec_exp_octant_wh_bwd = _fwd_ftz(_tb._spec_octant_wh_bwd)
_spec_exp_e2e_csr = _fwd_ftz(_tb._spec_e2e_precomp)
_spec_exp_e2e_fp16_csr = _fwd_ftz(_tb._spec_e2e_precomp_fp16)
_spec_exp_e2e_merge = _fwd_ftz(_tb._spec_e2e_merge)
_spec_exp_e2e_split_z = _fwd_ftz(_tb._spec_e2e_split_z)
_spec_exp_e2e_split_y = _fwd_ftz(_tb._spec_e2e_split_y)
_spec_exp_list34 = _fwd_ftz(_tb._spec_list34)


def _spec_exp_p2m(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for ExpM2L volume P2M."""
    from volumential.fmm.exp_m2l.kernels import exp_p2m_volume_kernel

    k = exp_p2m_volume_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return k, lambda s: _with_c_opts(s.parallel(k.b))


def _spec_exp_l2p(
    val_dt: np.dtype[Any], out_dt: np.dtype[Any], accumulate: bool
) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for ExpM2L volume L2P."""
    from volumential.fmm.exp_m2l.kernels import exp_l2p_volume_kernel

    k = exp_l2p_volume_kernel.specialize(
        T_val=val_dt, T_mat=val_dt, T_out=out_dt, accumulate=bool(accumulate)
    )
    return k, lambda s: _with_c_opts(s.parallel(k.b))


def _spec_exp_rsr_m2m_fused(
    dt: np.dtype[Any], max_sh: int = _MAX_RSR_SH
) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for fused 4-diagonal RSR M2M."""
    return _espec(
        exp_rsr_m2m_fused_cpu_kernel,
        "p",
        "d1",
        "d2",
        "d3",
        dt=dt,
        max_sh=int(max_sh),
    )


def _spec_exp_rsr_l2l_fused(
    dt: np.dtype[Any], max_sh: int = _MAX_RSR_SH
) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for fused 4-diagonal RSR L2L."""
    return _espec(
        exp_rsr_l2l_fused_cpu_kernel,
        "p",
        "k0",
        "d1",
        "d_ev",
        "d_od",
        "d3",
        dt=dt,
        max_sh=int(max_sh),
    )


def _spec_exp_rsr_cyclic_m2m(
    dt: np.dtype[Any], tile_p: int = 8, max_sh: int = _MAX_CYCLIC_SH
) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for cyclic RSR M2M."""
    return _espec(
        exp_rsr_cyclic_m2m_cpu_kernel,
        "g",
        dt=dt,
        tile_p=int(tile_p),
        max_sh=int(max_sh),
    )


def _spec_exp_rsr_cyclic_l2l(
    dt: np.dtype[Any], tile_p: int = 8, max_sh: int = _MAX_CYCLIC_SH
) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for cyclic RSR L2L."""
    return _espec(
        exp_rsr_cyclic_l2l_cpu_kernel,
        "g",
        dt=dt,
        tile_p=int(tile_p),
        max_sh=int(max_sh),
    )


def _spec_exp_wigner(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for untiled Wigner rotation."""
    return _espec(
        exp_wigner_rotate_tiled_cpu_kernel,
        "g",
        "r_d",
        dt=dt,
        tile_b=1,
        accumulate=bool(accumulate),
        use_l1_tile=False,
    )


def _spec_exp_wigner_tiled(
    dt: np.dtype[Any],
    accumulate: bool,
    tile_b: int = 8,
    max_sh: int = _DEFAULT_WIGNER_SH,
) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for dynamic-scratch tiled Wigner."""
    _ = max_sh
    return _espec(
        exp_wigner_rotate_tiled_cpu_kernel,
        "g",
        "bi",
        dt=dt,
        tile_b=int(tile_b),
        accumulate=bool(accumulate),
        use_l1_tile=True,
    )


def _spec_exp_copy_rows(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for row copy."""
    return _espec(_exp_rows_transfer_cpu_kernel, "b", "s", dt=dt, accumulate=False)


def _spec_exp_accum_rows(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for row accumulate."""
    return _espec(_exp_rows_transfer_cpu_kernel, "b", "s", dt=dt, accumulate=True)


def _spec_flush_fp32_subnormals() -> tuple[Any, Any]:
    """Return an explicit FTZ-enabled float32 transfer spec."""
    f32 = np.dtype(np.float32)
    k = _exp_rows_transfer_cpu_kernel.specialize(
        T_val_e=f32, T_out_e=f32, accumulate=False
    )
    return k, lambda s: s.parallel(k.b).simd(k.s).with_host_isa().with_ftz("on")


def _spec_exp_m2e_radial(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for untiled radial M2E."""
    return _espec(exp_m2e_radial_cpu_kernel, "b", "c1", "c2", dt=dt)


def _spec_exp_m2e_radial_tiled(
    dt: np.dtype[Any], tile_b: int = 8, max_sh_half: int = _MAX_TILED_SH_HALF
) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for dynamic-scratch tiled radial M2E."""
    _ = max_sh_half
    return _wrap_ftz(_tb._spec_bessel_m2e_radial_tiled(dt, tile_b))


def _build_exp_m2e_radial_tiled_sched(
    dt: np.dtype[Any], tile_b: int = 8, max_sh_half: int = _MAX_TILED_SH_HALF
) -> Schedule:
    """Build tiled radial M2E schedule."""
    return _sched_from_spec(_spec_exp_m2e_radial_tiled(dt, tile_b, max_sh_half))


def _spec_exp_m2e_azimuthal(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for legacy dense azimuthal M2E."""
    return _espec(exp_m2e_azimuthal_cpu_kernel, "b", dt=dt)


def _spec_exp_m2e_azimuthal_ring(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for untiled ring azimuthal M2E."""
    return _wrap_ftz(_tb._spec_bessel_m2e_azimuthal_tiled(dt, 1, use_l1_pack=False))


def _spec_exp_m2e_azimuthal_tiled(
    dt: np.dtype[Any],
    tile_b: int = 8,
    max_ch: int = _DEFAULT_TILED_CH_HALF,
    *,
    use_l1_pack: bool = True,
) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for dynamic-scratch tiled azimuthal M2E."""
    _ = max_ch
    return _wrap_ftz(
        _tb._spec_bessel_m2e_azimuthal_tiled(dt, tile_b, use_l1_pack=use_l1_pack)
    )


def _spec_exp_e2l_azimuthal(dt: np.dtype[Any]) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for untiled azimuthal E2L."""
    return _wrap_ftz(_tb._spec_bessel_e2l_azimuthal_tiled(dt, 1))


_spec_exp_e2l_azimuthal_ring = _spec_exp_e2l_azimuthal


def _spec_exp_e2l_azimuthal_tiled(
    dt: np.dtype[Any], tile_b: int = 8
) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for tiled azimuthal E2L."""
    return _wrap_ftz(_tb._spec_bessel_e2l_azimuthal_tiled(dt, tile_b))


def _spec_exp_e2l_radial(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for untiled radial E2L."""
    return _espec(
        exp_e2l_radial_cpu_kernel, "b", "sh", dt=dt, accumulate=bool(accumulate)
    )


def _spec_exp_e2l_radial_tiled(
    dt: np.dtype[Any],
    accumulate: bool,
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> tuple[Any, Any]:
    """Return ``(kernel, sched_fn)`` for dynamic-scratch tiled radial E2L."""
    _ = max_sh_half
    return _wrap_ftz(
        _tb._spec_bessel_e2l_radial_tiled(dt, accumulate, tile_b, neg_odd=False)
    )


def _build_exp_e2l_radial_tiled_sched(
    dt: np.dtype[Any],
    accumulate: bool,
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> Schedule:
    """Build tiled radial E2L schedule."""
    return _sched_from_spec(
        _spec_exp_e2l_radial_tiled(dt, accumulate, tile_b, max_sh_half)
    )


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


_BUNDLE_LOCK = threading.Lock()
_BUNDLE_CACHE: dict[tuple[Any, ...], dict[str, _BundledCKernel]] = {}
_GUARDED_SCRATCH_WAIVER_SUFFIXES: dict[str, tuple[str, ...]] = {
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
        if (hit := _BUNDLE_CACHE.get(cache_key)) is not None:
            return hit
    specs = build_specs()
    stages = {nm: _sched_from_spec(sp) for nm, sp in specs.items()}
    waivers: list[str] = []
    for k, _ in specs.values():
        ks = str(k)
        kn = ks.split()[1] if ks.startswith("<kernel ") else ks
        for suff in _GUARDED_SCRATCH_WAIVER_SUFFIXES.get(kn.split("__", 1)[0], ()):
            waivers.append(f"in-bounds:{kn}:{suff}")
    cc = find_c_compiler()
    with contextlib.ExitStack() as stack:
        stack.enter_context(_with_volumential_cache_dir())
        for fid in waivers:
            stack.enter_context(
                waive(
                    fid,
                    reason="Fin[n] index validated at entry and guarded by n <= cap",
                )
            )
        compiled = StageBundle(stages, name=bundle_name, explicit_cc=cc).compile()
    wrapped: dict[str, _BundledCKernel] = {}
    for nm in stages:
        h = compiled[nm]
        if callable(auto_fn := getattr(h, "auto_checking_once", None)):
            h = auto_fn()
        wrapped[nm] = _BundledCKernel(h, compiled)
    with _BUNDLE_LOCK:
        _BUNDLE_CACHE[cache_key] = wrapped
    return wrapped


def _dt_tag(dt: np.dtype[Any]) -> str:
    """Short dtype tag for StageBundle names."""
    return "f32" if dt == np.dtype(np.float32) else "f64"


def _exp_core_bundle(dt_str: str) -> dict[str, _BundledCKernel]:
    """Compile hot core ExpM2L stages (P2M/L2P/E2E/rows) in 1 ``cc`` call."""
    dt = np.dtype(dt_str)

    def _build() -> dict[str, tuple[Any, Any]]:
        sp: dict[str, tuple[Any, Any]] = {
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
            sp["e2e_fp16"] = _spec_exp_e2e_fp16_csr()
        return sp

    return _compile_stage_bundle(
        ("core", dt.str), f"exp_m2l_core_{_dt_tag(dt)}", _build
    )


def _exp_m2l_untiled_bundle(dt_str: str) -> dict[str, _BundledCKernel]:
    """Compile untiled M2L fallback stages in 1 ``cc`` call."""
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
    """Compile adaptive List-3 / List-4 stages in 1 ``cc`` call."""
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
    tile_b: int = 8,
    sh_cap: int = _MAX_TILED_SH_HALF,
    ch_cap: int | None = _DEFAULT_TILED_CH_HALF,
    wig_cap: int | None = _DEFAULT_WIGNER_SH,
) -> dict[str, _BundledCKernel]:
    """Compile dynamic-scratch tiled M2L stages in 1 ``cc`` call per dtype."""
    _ = (sh_cap, ch_cap, wig_cap)
    dt, tb = np.dtype(dt_str), int(tile_b)
    return _compile_stage_bundle(
        ("m2l_tiled", dt.str, tb),
        f"exp_m2l_tiled_{_dt_tag(dt)}_b{tb}",
        lambda: {
            "m2e_rad_t": _spec_exp_m2e_radial_tiled(dt, tb),
            "m2e_az_t": _spec_exp_m2e_azimuthal_tiled(dt, tb, use_l1_pack=True),
            "e2l_az_t": _spec_exp_e2l_azimuthal_tiled(dt, tb),
            "e2l_rad_ow_t": _spec_exp_e2l_radial_tiled(dt, False, tb),
            "e2l_rad_acc_t": _spec_exp_e2l_radial_tiled(dt, True, tb),
            "wigner_ow_t": _spec_exp_wigner_tiled(dt, False, tb),
            "wigner_acc_t": _spec_exp_wigner_tiled(dt, True, tb),
        },
    )


def _exp_wh_bundle(dt_str: str) -> dict[str, _BundledCKernel]:
    """Compile all Walsh--Hadamard M2M/L2L stages in 1 ``cc`` call."""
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
    """Compile cyclic RSR M2M+L2L for ``tile_p`` in 1 ``cc`` call."""
    dt, tp, ms = np.dtype(dt_str), int(tile_p), int(max_sh)
    return _compile_stage_bundle(
        ("rsr_cyclic", dt.str, tp, ms),
        f"exp_rsr_cyclic_{_dt_tag(dt)}_p{tp}_s{ms}",
        lambda: {
            f"m2m_{tp}": _spec_exp_rsr_cyclic_m2m(dt, tp, ms),
            f"l2l_{tp}": _spec_exp_rsr_cyclic_l2l(dt, tp, ms),
        },
    )


def _exp_rsr_fused_bundle(dt_str: str, max_sh: int) -> dict[str, _BundledCKernel]:
    """Compile 4-diagonal Yukawa RSR M2M+L2L in 1 ``cc`` call."""
    dt, ms = np.dtype(dt_str), int(max_sh)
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
    """Compile mixed-precision L2P (ow/acc) in 1 ``cc`` call."""
    vdt, odt = np.dtype(val_dt_str), np.dtype(out_dt_str)
    return _compile_stage_bundle(
        ("l2p_mixed", vdt.str, odt.str),
        f"exp_l2p_{_dt_tag(vdt)}_{_dt_tag(odt)}",
        lambda: {
            "l2p_ow": _spec_exp_l2p(vdt, odt, False),
            "l2p_acc": _spec_exp_l2p(vdt, odt, True),
        },
    )


def _clear_family(prefix: str) -> None:
    """Drop cached bundle entries matching *prefix* and Loopty's C cache."""
    with _BUNDLE_LOCK:
        for k in [k for k in _BUNDLE_CACHE if k[0] == prefix]:
            del _BUNDLE_CACHE[k]
    clear_c_cache_memory()


def _attach_cache_clear(fn: Any, prefix: str) -> Any:
    """Attach a ``cache_clear()`` hook for backward compatibility with tests."""
    fn.cache_clear = lambda: _clear_family(prefix)
    return fn


def _map_wigner_2d(kw: dict[str, Any]) -> dict[str, Any]:
    """Lift 2D ``(n_b, n_sh)`` Wigner inputs to 3D ``(n_b, 1, n_sh)``."""
    inp, out = kw["inp"], kw["out"]
    return {
        "inp": inp[:, None, :] if inp.ndim == 2 else inp,
        "w_val": kw["w_val"],
        "w_col": kw["w_col"],
        "out": out[:, None, :] if out.ndim == 2 else out,
    }


def _map_rename(
    pairs: tuple[tuple[str, str], ...],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a dict-key renaming adapter."""

    def _fn(kw: dict[str, Any]) -> dict[str, Any]:
        out = dict(kw)
        for old, new in pairs:
            if old in out:
                out[new] = out.pop(old)
        return out

    return _fn


def _map_m2e_az_ring(kw: dict[str, Any]) -> dict[str, Any]:
    """Adapt untiled ring azimuthal M2E kwargs to ``tile_b=1`` tiled kernel."""
    c_ring, w_re, w_im = kw["c_ring"], kw["w_re"], kw["w_im"]
    az_re, az_im = kw.get("az_re_t"), kw.get("az_im_t")
    return {
        "c_ring_t": c_ring[:, :, :, None] if c_ring.ndim == 3 else c_ring,
        "ring_mode_idx": kw["ring_mode_idx"],
        "ch_re_idx": kw["ch_re_idx"],
        "ch_im_idx": kw["ch_im_idx"],
        "az_re_t": np.ascontiguousarray(kw["az_re"].T) if az_re is None else az_re,
        "az_im_t": np.ascontiguousarray(kw["az_im"].T) if az_im is None else az_im,
        "w_re": w_re[:, None, :] if w_re.ndim == 2 else w_re,
        "w_im": w_im[:, None, :] if w_im.ndim == 2 else w_im,
    }


def _map_e2l_az(kw: dict[str, Any], *, dense: bool) -> dict[str, Any]:
    """Adapt dense or untiled ring azimuthal E2L kwargs to ``tile_b=1`` kernel."""
    v_re, v_im, d_ring = kw["v_re"], kw["v_im"], kw["d_ring"]
    if dense:
        ch_all = np.arange(int(d_ring.shape[2]), dtype=np.int32)
        ch_re, ch_im = ch_all, ch_all
        az_re = np.ascontiguousarray(kw["az_adj_re"])
        az_im = np.ascontiguousarray(kw["az_adj_im"])
    else:
        ch_re, ch_im = kw["ch_re_idx"], kw["ch_im_idx"]
        az_re = kw.get("az_adj_re_t")
        az_im = kw.get("az_adj_im_t")
        az_re = np.ascontiguousarray(kw["az_adj_re"].T) if az_re is None else az_re
        az_im = np.ascontiguousarray(kw["az_adj_im"].T) if az_im is None else az_im
    return {
        "v_re": v_re[:, None, :] if v_re.ndim == 2 else v_re,
        "v_im": v_im[:, None, :] if v_im.ndim == 2 else v_im,
        "ring_mode_idx": kw["ring_mode_idx"],
        "ch_re_idx": ch_re,
        "ch_im_idx": ch_im,
        "az_adj_re_t": az_re,
        "az_adj_im_t": az_im,
        "d_ring_t": d_ring[:, :, :, None] if d_ring.ndim == 3 else d_ring,
    }


def _bget(
    bundle_fn: Callable[[str], dict[str, _BundledCKernel]], key: str, fam: str
) -> Callable[[str], _BundledCKernel]:
    """Build a 1-arg ``dt_str -> _BundledCKernel`` accessor with ``cache_clear``."""

    def _fn(dt_str: str) -> _BundledCKernel:
        return bundle_fn(dt_str)[key]

    return _attach_cache_clear(_fn, fam)


def _bflag(
    bundle_fn: Callable[[str], dict[str, _BundledCKernel]],
    k_ow: str,
    k_acc: str,
    fam: str,
) -> Callable[[str, bool], _BundledCKernel]:
    """Build a 2-arg ``(dt_str, accumulate)`` accessor with ``cache_clear``."""

    def _fn(dt_str: str, accumulate: bool) -> _BundledCKernel:
        return bundle_fn(dt_str)[k_acc if accumulate else k_ow]

    return _attach_cache_clear(_fn, fam)


_exp_p2m_knl = _bget(_exp_core_bundle, "p2m", "core")
_exp_copy_rows_knl = _bget(_exp_core_bundle, "copy_rows", "core")
_exp_accum_rows_knl = _bget(_exp_core_bundle, "accum_rows", "core")
_exp_e2e_csr_knl = _bget(_exp_core_bundle, "e2e_csr", "core")
_exp_e2e_merge_knl = _bget(_exp_core_bundle, "e2e_merge", "core")
_exp_e2e_split_z_knl = _bget(_exp_core_bundle, "e2e_split_z", "core")
_exp_e2e_split_y_knl = _bget(_exp_core_bundle, "e2e_split_y", "core")
_exp_wh_fwd_knl = _bget(_exp_wh_bundle, "wh_fwd", "wh")
_exp_m2m_knl = _bflag(_exp_wh_bundle, "m2m_ow", "m2m_acc", "wh")
_exp_l2l_knl = _bget(_exp_wh_bundle, "l2l", "wh")
_exp_wh_bwd_knl = _bget(_exp_wh_bundle, "wh_bwd", "wh")
_exp_m2e_rad_knl = _bget(_exp_m2l_untiled_bundle, "m2e_rad", "m2l_untiled")
_exp_e2l_rad_knl = _bflag(
    _exp_m2l_untiled_bundle, "e2l_rad_ow", "e2l_rad_acc", "m2l_untiled"
)
_exp_m2e_az_knl = _bget(_exp_m2e_az_dense_bundle, "m2e_az", "m2e_az_dense")
_exp_list34_knl = _bflag(_exp_list34_bundle, "list34_ow", "list34_acc", "list34")

_MAP_M2E_RAD = _map_rename(
    (("ev_sh_flat", "ev_mode_flat"), ("od_sh_flat", "od_mode_flat"))
)
_MAP_E2L_RAD = _map_rename(
    (
        ("ev_sh_flat", "ev_mode_flat"),
        ("od_sh_flat", "od_mode_flat"),
        ("rad_e2l_ev", "rad_e2t_ev"),
        ("rad_e2l_od", "rad_e2t_od"),
        ("inv_box_ext", "scale"),
    )
)


def _exp_e2e_fp16_knl() -> _BundledCKernel:
    """Return bundled FP16 E2E kernel handle."""
    return _exp_core_bundle(np.dtype(np.float32).str)["e2e_fp16"]


def _exp_rsr_m2m_fused_knl(
    dt_str: str, max_sh: int = _MAX_RSR_SH
) -> _BundledCKernel:
    """Return bundled 4-diagonal RSR M2M kernel handle."""
    return _exp_rsr_fused_bundle(dt_str, int(max_sh))["m2m"]


def _exp_rsr_l2l_fused_knl(
    dt_str: str, max_sh: int = _MAX_RSR_SH
) -> _BundledCKernel:
    """Return bundled 4-diagonal RSR L2L kernel handle."""
    return _exp_rsr_fused_bundle(dt_str, int(max_sh))["l2l"]


def _exp_rsr_cyclic_m2m_knl(
    dt_str: str, tile_p: int = 8, max_sh: int = _MAX_CYCLIC_SH
) -> _BundledCKernel:
    """Return bundled cyclic RSR M2M kernel handle."""
    return _exp_rsr_cyclic_bundle(dt_str, int(tile_p), int(max_sh))[
        f"m2m_{int(tile_p)}"
    ]


def _exp_rsr_cyclic_l2l_knl(
    dt_str: str, tile_p: int = 8, max_sh: int = _MAX_CYCLIC_SH
) -> _BundledCKernel:
    """Return bundled cyclic RSR L2L kernel handle."""
    return _exp_rsr_cyclic_bundle(dt_str, int(tile_p), int(max_sh))[
        f"l2l_{int(tile_p)}"
    ]


def _exp_wigner_knl(dt_str: str, accumulate: bool) -> _AdaptedBundledKernel:
    """Return adapted untiled 2D Wigner kernel handle."""
    key = "wigner_acc" if accumulate else "wigner_ow"
    return _AdaptedBundledKernel(
        _exp_m2l_untiled_bundle(dt_str)[key],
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
    """Return bundled dynamic-scratch tiled Wigner kernel handle."""
    _ = max_sh
    key = "wigner_acc_t" if accumulate else "wigner_ow_t"
    return _exp_m2l_tiled_bundle(dt_str, int(tile_b))[key]


def _exp_m2e_rad_tiled_knl(
    dt_str: str, tile_b: int = 8, max_sh_half: int = _MAX_TILED_SH_HALF
) -> _AdaptedBundledKernel:
    """Return adapted tiled radial M2E handle supporting legacy ``ev_sh_flat``."""
    _ = max_sh_half
    return _AdaptedBundledKernel(
        _exp_m2l_tiled_bundle(dt_str, int(tile_b))["m2e_rad_t"],
        _MAP_M2E_RAD,
        param_order=(
            "mpole",
            "ev_id",
            "od_id",
            "ev_sh_flat",
            "od_sh_flat",
            "rad_ev_val",
            "rad_od_val",
            "c_pos_t",
            "c_neg_t",
        ),
    )


def _exp_m2e_az_ring_knl(dt_str: str) -> _AdaptedBundledKernel:
    """Return adapted untiled ring azimuthal M2E handle."""
    return _AdaptedBundledKernel(
        _exp_m2l_untiled_bundle(dt_str)["m2e_az_ring"],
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
    """Return bundled tiled azimuthal M2E kernel handle."""
    _ = max_ch
    return _exp_m2l_tiled_bundle(dt_str, int(tile_b))["m2e_az_t"]


def _exp_e2l_az_knl(dt_str: str) -> _AdaptedBundledKernel:
    """Return adapted dense azimuthal E2L handle."""
    return _AdaptedBundledKernel(
        _exp_m2l_untiled_bundle(dt_str)["e2l_az_ring"],
        lambda kw: _map_e2l_az(kw, dense=True),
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
    """Return adapted untiled ring azimuthal E2L handle."""
    return _AdaptedBundledKernel(
        _exp_m2l_untiled_bundle(dt_str)["e2l_az_ring"],
        lambda kw: _map_e2l_az(kw, dense=False),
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
    """Return bundled tiled azimuthal E2L kernel handle."""
    return _exp_m2l_tiled_bundle(dt_str, int(tile_b))["e2l_az_t"]


def _exp_e2l_rad_tiled_knl(
    dt_str: str,
    accumulate: bool,
    tile_b: int = 8,
    max_sh_half: int = _MAX_TILED_SH_HALF,
) -> _AdaptedBundledKernel:
    """Return adapted tiled radial E2L handle supporting legacy kwargs."""
    _ = max_sh_half
    key = "e2l_rad_acc_t" if accumulate else "e2l_rad_ow_t"
    return _AdaptedBundledKernel(
        _exp_m2l_tiled_bundle(dt_str, int(tile_b))[key],
        _MAP_E2L_RAD,
        param_order=(
            "d_pos_t",
            "d_neg_t",
            "ev_id",
            "od_id",
            "rad_e2l_ev",
            "rad_e2l_od",
            "ev_sh_flat",
            "od_sh_flat",
            "inv_box_ext",
            "loc_out",
        ),
    )


def _exp_l2p_knl(
    val_dt_str: str, out_dt_str: str, accumulate: bool
) -> _BundledCKernel:
    """Return bundled L2P kernel handle (same or mixed precision)."""
    vdt, odt = np.dtype(val_dt_str), np.dtype(out_dt_str)
    key = "l2p_acc" if accumulate else "l2p_ow"
    if vdt == odt:
        return _exp_core_bundle(vdt.str)[key]
    return _exp_l2p_mixed_bundle(vdt.str, odt.str)[key]


for _fn, _fam in (
    (_exp_e2e_fp16_knl, "core"),
    (_exp_rsr_m2m_fused_knl, "rsr_fused"),
    (_exp_rsr_l2l_fused_knl, "rsr_fused"),
    (_exp_rsr_cyclic_m2m_knl, "rsr_cyclic"),
    (_exp_rsr_cyclic_l2l_knl, "rsr_cyclic"),
    (_exp_wigner_knl, "m2l_untiled"),
    (_exp_wigner_tiled_knl, "m2l_tiled"),
    (_exp_m2e_rad_tiled_knl, "m2l_tiled"),
    (_exp_m2e_az_ring_knl, "m2l_untiled"),
    (_exp_m2e_az_tiled_knl, "m2l_tiled"),
    (_exp_e2l_az_knl, "m2l_untiled"),
    (_exp_e2l_az_ring_knl, "m2l_untiled"),
    (_exp_e2l_az_tiled_knl, "m2l_tiled"),
    (_exp_e2l_rad_tiled_knl, "m2l_tiled"),
    (_exp_l2p_knl, "core"),
):
    _attach_cache_clear(_fn, _fam)


def clear_exp_native_c_cache() -> None:
    """Clear all cached compiled Native-C StageBundles for :mod:`exp_m2l`."""
    with _BUNDLE_LOCK:
        _BUNDLE_CACHE.clear()
    clear_c_cache_memory()
