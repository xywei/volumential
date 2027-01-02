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
from volumential.fmm._exp_m2l_native_c import (
    _kernels_m2l as _km,
    _kernels_rsr as _kr,
)
from volumential.fmm.exp_m2l import kernels as _ek
from volumential.fmm.pde_conforming._native_c import _StageKernelHandle
from volumential.fmm.taylor_m2l._native_c import _bundles as _tb


class _BundledCKernel(_StageKernelHandle):
    """Expose a :class:`~loopty.StageBundle` handle as a ``NativeCKernel``."""

    __slots__ = ("_bundle", "_handle")

    def __init__(self, handle: Any, bundle: Any) -> None:
        super().__init__(handle)
        self._handle, self._bundle = handle, bundle
        if not self._checked_inputs:
            tp = getattr(handle, "_term_params", {}) or {}
            self._checked_inputs = frozenset(
                p for p, pt in tp.items()
                if p not in self._written
                and (dt := getattr(pt, "dtype", None)) is not None
                and (
                    getattr(dt, "kind", None) == "i"
                    or str(dt).startswith(("int", "Fin", "Distinct"))
                )
            )

    @property
    def cc_invocations(self) -> int:
        return int(getattr(self._bundle, "cc_invocations", 0))

    def _wrap_method(self, meth: str, *args: Any) -> _BundledCKernel:
        fn = getattr(self._handle, meth, None)
        return _BundledCKernel(fn(*args), self._bundle) if callable(fn) else self

    def checking_once(self, *names: str) -> _BundledCKernel:
        return self._wrap_method("checking_once", *names)

    def auto_checking_once(self) -> _BundledCKernel:
        return self._wrap_method("auto_checking_once")

    def __repr__(self) -> str:
        return (
            f"_BundledCKernel(name={self.name!r}, "
            f"startup={self.startup!r}, cc={self.cc_invocations})"
        )


class _AdaptedBundledKernel(NativeCKernel):
    """Zero-copy argument-mapping adapter onto a :class:`_BundledCKernel`."""

    __slots__ = ("_checked", "_map_kwargs", "_param_order", "_written")

    def __init__(
        self, inner: _BundledCKernel,
        map_kwargs: Callable[[dict[str, Any]], dict[str, Any]], *,
        param_order: tuple[str, ...] = (),
        checked: frozenset[str] | None = None,
        written: frozenset[str] | None = None,
    ) -> None:
        self._inner: Any = inner
        self._int_narrow_checks = ()
        self._map_kwargs, self._param_order = map_kwargs, param_order
        self._checked = inner.checked_inputs if checked is None else checked
        self._written = inner.written if written is None else written

    def _norm(self, args: tuple[Any, ...], kw: dict[str, Any]) -> dict[str, Any]:
        if len(args) > len(self._param_order):
            raise TypeError(
                f"{self.name}() takes at most {len(self._param_order)} "
                f"positional arguments ({len(args)} given)"
            )
        merged = dict(kw)
        for p, v in zip(self._param_order, args, strict=False):
            if p in merged:
                raise TypeError(f"{self.name}() got multiple values for {p!r}")
            merged[p] = v
        return self._map_kwargs(merged)

    @property
    def checked_inputs(self) -> frozenset[str]:
        return self._checked

    @property
    def written(self) -> frozenset[str]:
        return self._written

    def bind(self, *args: Any, **kwargs: Any) -> Any:
        return self._inner.bind(**self._norm(args, kwargs))

    def _rw(self, inner: _BundledCKernel) -> _AdaptedBundledKernel:
        return _AdaptedBundledKernel(
            inner, self._map_kwargs, param_order=self._param_order,
            checked=self._checked, written=self._written,
        )

    def checking_once(self, *names: str) -> _AdaptedBundledKernel:
        return self._rw(self._inner.checking_once(*names))

    def auto_checking_once(self) -> _AdaptedBundledKernel:
        return self._rw(self._inner.auto_checking_once())

    def _invoke_once(self, *args: Any, **kwargs: Any) -> None:
        self._inner._invoke_once(**self._norm(args, kwargs))


def _with_c_opts(sched: Schedule) -> Schedule:
    return sched.with_host_isa().with_ftz("auto")


def _wrap_ftz(spec: tuple[Any, Any]) -> tuple[Any, Any]:
    return spec[0], lambda s: spec[1](s).with_ftz("auto")


def _tb_ftz(tb_sfx: str) -> Callable[..., tuple[Any, Any]]:
    fn = getattr(_tb, f"_spec_{tb_sfx}")
    return lambda *a, **k: _wrap_ftz(fn(*a, **k))


def _espec(
    base_k: Any, par: str, *simd: Any, dt: Any, out_dt: Any = None, **kw: Any
) -> tuple[Any, Any]:
    d, od = np.dtype(dt), np.dtype(dt if out_dt is None else out_dt)
    utp = getattr(base_k, "unbound_type_params", ())
    dns = {getattr(p, "name", str(p)) for p in utp}
    for nm, val in (
        ("T_val_e", d), ("T_mat_e", d), ("T_out_e", od),
        ("T_val", d), ("T_mat", d), ("T_out", od),
    ):
        if nm in dns and nm not in kw:
            kw[nm] = val
    k = base_k.specialize(**kw)

    def _fn(s: Schedule) -> Schedule:
        s = s.parallel(getattr(k, par))
        for sa in simd:
            s = s.simd(
                getattr(k, sa[0])[sa[1]] if isinstance(sa, tuple)
                else getattr(k, sa)
            )
        return _with_c_opts(s)

    return k, _fn


def _sched_from_spec(spec: tuple[Any, Any]) -> Schedule:
    return spec[1](Schedule(spec[0], target="c"))


def _spec_flush_fp32_subnormals() -> tuple[Any, Any]:
    f32 = np.dtype(np.float32)
    k = _km._exp_rows_transfer_cpu_kernel.specialize(
        T_val_e=f32, T_out_e=f32, accumulate=False
    )
    return k, lambda s: s.parallel(k.b).simd(k.s).with_host_isa().with_ftz("on")


def _es(k: Any, p: str, *sm: Any, fl: bool = False, **kw: Any) -> Any:
    if fl:
        return lambda dt, a: _espec(k, p, *sm, dt=dt, accumulate=bool(a), **kw)
    return lambda dt: _espec(k, p, *sm, dt=dt, **kw)


def _rsr_sp(k: Any, p: str, *sm: Any, cyc: bool = False) -> Any:
    if cyc:
        return lambda dt, tp=8, ms=_km._MAX_CYCLIC_SH: _espec(
            k, p, *sm, dt=dt, tile_p=int(tp), max_sh=int(ms)
        )
    return lambda dt, ms=_km._MAX_RSR_SH: _espec(k, p, *sm, dt=dt, max_sh=int(ms))


_TB_ROWS = (
    ("core", "e2e_csr", "e2e_csr", "dt", "e2e_precomp"),
    ("core", "e2e_merge", "e2e_merge", "dt", "e2e_merge"),
    ("core", "e2e_split_z", "e2e_split_z", "dt", "e2e_split_z"),
    ("core", "e2e_split_y", "e2e_split_y", "dt", "e2e_split_y"),
    ("core", "e2e_fp16", "e2e_fp16_csr", "fp16", "e2e_precomp_fp16"),
    ("wh", "wh_fwd", "octant_wh_fwd", "dt", "octant_wh_fwd"),
    ("wh", "m2m", "m2m_wh", "flag", "m2m_wh"),
    ("wh", "l2l", "l2l_wh", "dt", "l2l_wh"),
    ("wh", "wh_bwd", "octant_wh_bwd", "dt", "octant_wh_bwd"),
    ("list34", "list34", "list34", "flag", "list34"),
)
_STAGES: tuple[tuple[Any, ...], ...] = (
    *((f, st, sf, f"_exp_{st}_knl", kd, _tb_ftz(tn))
      for f, st, sf, kd, tn in _TB_ROWS),
    ("core", "p2m", "p2m", "_exp_p2m_knl", "dt",
     _es(_ek.exp_p2m_volume_kernel, "b")),
    ("core", "copy_rows", "copy_rows", "_exp_copy_rows_knl", "dt",
     _es(_km._exp_rows_transfer_cpu_kernel, "b", "s", accumulate=False)),
    ("core", "accum_rows", "accum_rows", "_exp_accum_rows_knl", "dt",
     _es(_km._exp_rows_transfer_cpu_kernel, "b", "s", accumulate=True)),
    ("core", "l2p", "l2p", "_exp_l2p_knl", "l2p", lambda v, o, a: _espec(
        _ek.exp_l2p_volume_kernel, "b", dt=v, out_dt=o, accumulate=bool(a)
    )),
    ("m2e_az_dense", "m2e_az", "m2e_azimuthal", "_exp_m2e_az_knl", "dt",
     _es(_km.exp_m2e_azimuthal_cpu_kernel, "b")),
    ("rsr_fused", "m2m", "rsr_m2m_fused", "_exp_rsr_m2m_fused_knl", "rsr_f",
     _rsr_sp(_kr.exp_rsr_m2m_fused_cpu_kernel, "p", ("d", 0), ("d", 1), ("d", 2))),
    ("rsr_fused", "l2l", "rsr_l2l_fused", "_exp_rsr_l2l_fused_knl", "rsr_f",
     _rsr_sp(_kr.exp_rsr_l2l_fused_cpu_kernel, "p", "k0", ("d", 0), "d_ev",
             "d_od", ("d", 1))),
    ("rsr_cyclic", "m2m", "rsr_cyclic_m2m", "_exp_rsr_cyclic_m2m_knl", "rsr_c",
     _rsr_sp(_kr.exp_rsr_cyclic_m2m_cpu_kernel, "g", cyc=True)),
    ("rsr_cyclic", "l2l", "rsr_cyclic_l2l", "_exp_rsr_cyclic_l2l_knl", "rsr_c",
     _rsr_sp(_kr.exp_rsr_cyclic_l2l_cpu_kernel, "g", cyc=True)),
    ("m2l_untiled", "wigner", "wigner", "_exp_wigner_knl", "flag",
     _es(_ek.exp_wigner_rotate_kernel, "b", "r", fl=True)),
    ("m2l_untiled", "m2e_rad", "m2e_radial", "_exp_m2e_rad_knl", "dt",
     _es(_ek.exp_m2e_radial_kernel, "b", "c")),
    ("m2l_untiled", "e2l_rad", "e2l_radial", "_exp_e2l_rad_knl", "flag",
     _es(_ek.exp_e2l_radial_kernel, "b", "sh", fl=True)),
    ("m2l_untiled", "m2e_az_ring", "m2e_azimuthal_ring", "_exp_m2e_az_ring_knl",
     "dt", lambda dt: _wrap_ftz(
         _tb._spec_bessel_m2e_azimuthal_tiled(dt, 1, use_l1_pack=False)
     )),
    ("m2l_untiled", "e2l_az_ring", "e2l_azimuthal_ring", "_exp_e2l_az_ring_knl",
     "dt", lambda dt: _wrap_ftz(_tb._spec_bessel_e2l_azimuthal_tiled(dt, 1))),
    ("m2l_tiled", "m2e_rad_t", "m2e_radial_tiled", "_exp_m2e_rad_tiled_knl",
     "tiled", lambda dt, tb=8, _m=0: _wrap_ftz(
         _tb._spec_bessel_m2e_radial_tiled(dt, tb)
     )),
    ("m2l_tiled", "m2e_az_t", "m2e_azimuthal_tiled", "_exp_m2e_az_tiled_knl",
     "tiled", lambda dt, tb=8, _m=0, *, use_l1_pack=True: _wrap_ftz(
         _tb._spec_bessel_m2e_azimuthal_tiled(dt, tb, use_l1_pack=use_l1_pack)
     )),
    ("m2l_tiled", "e2l_az_t", "e2l_azimuthal_tiled", "_exp_e2l_az_tiled_knl",
     "tiled", lambda dt, tb=8: _wrap_ftz(
         _tb._spec_bessel_e2l_azimuthal_tiled(dt, tb)
     )),
    ("m2l_tiled", "e2l_rad", "e2l_radial_tiled", "_exp_e2l_rad_tiled_knl",
     "tiled_fl", lambda dt, a, tb=8, _m=0: _wrap_ftz(
         _tb._spec_bessel_e2l_radial_tiled(dt, a, tb, neg_odd=False)
     )),
    ("m2l_tiled", "wigner", "wigner_tiled", "_exp_wigner_tiled_knl", "tiled_fl",
     lambda dt, a, tb=8, _m=0: _espec(
         _km.exp_wigner_rotate_tiled_cpu_kernel, "g", "bi",
         dt=dt, tile_b=int(tb), accumulate=bool(a),
     )),
)
_SPEC_FNS: dict[str, Callable[..., tuple[Any, Any]]] = {
    "_spec_flush_fp32_subnormals": _spec_flush_fp32_subnormals,
    "_spec_exp_e2l_azimuthal": lambda dt: _wrap_ftz(
        _tb._spec_bessel_e2l_azimuthal_tiled(dt, 1)
    ),
    **{f"_spec_exp_{r[2]}": r[5] for r in _STAGES},
}
_BY_KNL = {r[3]: r for r in _STAGES}
_BUNDLE_LOCK = threading.Lock()
_BUNDLE_CACHE: dict[tuple[Any, ...], dict[str, _BundledCKernel]] = {}
_WAIVERS = {
    "exp_rsr_m2m_fused_cpu_kernel": ("S19:read:par_rot[rz_partner[r4], k4]",),
    "exp_rsr_l2l_fused_cpu_kernel": (
        "S22:read:ch_rot[rz_partner[mu], 0, oct_to_k[par_child_oct[p, ic]]]",
        "S22:read:ch_rot[rz_partner[mu], 1, oct_to_k[par_child_oct[p, ic]]]",
    ),
}
_BNAMES = {
    "core": "exp_m2l_core", "m2l_untiled": "exp_m2l_untiled", "wh": "exp_wh",
    "list34": "exp_m2l_l34", "m2e_az_dense": "exp_m2e_az",
}


def _compile_stage_bundle(
    cache_key: tuple[Any, ...], bundle_name: str,
    build_specs: Callable[[], Mapping[str, tuple[Any, Any]]],
) -> dict[str, _BundledCKernel]:
    if (hit := _BUNDLE_CACHE.get(cache_key)) is not None:
        return hit
    with _BUNDLE_LOCK:
        if (hit := _BUNDLE_CACHE.get(cache_key)) is not None:
            return hit
    specs = build_specs()
    stages = {nm: _sched_from_spec(sp) for nm, sp in specs.items()}
    waivers = [
        f"in-bounds:{kn}:{suff}"
        for k, _ in specs.values() for ks in (str(k),)
        for kn in (ks.split()[1] if ks.startswith("<kernel ") else ks,)
        for suff in _WAIVERS.get(kn.split("__", 1)[0], ())
    ]
    with contextlib.ExitStack() as stack:
        stack.enter_context(_with_volumential_cache_dir())
        for fid in waivers:
            stack.enter_context(waive(
                fid, reason="Fin[n] index validated at entry and guarded by n <= cap"
            ))
        compiled = StageBundle(
            stages, name=bundle_name, explicit_cc=find_c_compiler()
        ).compile()
    wrapped = {
        nm: _BundledCKernel(
            h.auto_checking_once()
            if callable(getattr(h, "auto_checking_once", None)) else h,
            compiled,
        ) for nm in stages for h in (compiled[nm],)
    }
    with _BUNDLE_LOCK:
        _BUNDLE_CACHE[cache_key] = wrapped
    return wrapped


def _dt_tag(dt: np.dtype[Any]) -> str:
    return "f32" if dt == np.dtype(np.float32) else "f64"


def _bundle_def(
    fam: str, dt: np.dtype[Any], *extra: Any
) -> tuple[tuple[Any, ...], str, dict[str, Any]]:
    t = _dt_tag(dt)
    if fam == "l2p_mixed":
        od, fn = np.dtype(extra[0]), _SPEC_FNS["_spec_exp_l2p"]
        return ("l2p_mixed", dt.str, od.str), f"exp_l2p_{t}_{_dt_tag(od)}", {
            "l2p_ow": fn(dt, od, False), "l2p_acc": fn(dt, od, True)
        }
    sp: dict[str, Any] = {}
    for rf, stg, _, _, kind, fn in _STAGES:
        if rf != fam:
            continue
        if kind == "dt":
            sp[stg] = fn(dt)
        elif kind == "flag":
            sp[f"{stg}_ow"], sp[f"{stg}_acc"] = fn(dt, False), fn(dt, True)
        elif kind == "l2p":
            sp["l2p_ow"], sp["l2p_acc"] = fn(dt, dt, False), fn(dt, dt, True)
        elif kind == "fp16" and t == "f32":
            sp[stg] = fn()
        elif kind == "rsr_f":
            sp[stg] = fn(dt, int(extra[0]))
        elif kind == "rsr_c":
            sp[f"{stg}_{int(extra[0])}"] = fn(dt, int(extra[0]), int(extra[1]))
        elif kind == "tiled":
            sp[stg] = fn(dt, int(extra[0]) if extra else 8)
        elif kind == "tiled_fl":
            tb = int(extra[0]) if extra else 8
            sp[f"{stg}_ow_t"] = fn(dt, False, tb)
            sp[f"{stg}_acc_t"] = fn(dt, True, tb)
    if fam == "m2l_tiled":
        tb = int(extra[0]) if extra else 8
        return (fam, dt.str, tb), f"exp_m2l_tiled_{t}_b{tb}", sp
    if fam == "rsr_cyclic":
        tp, ms = int(extra[0]), int(extra[1])
        return (fam, dt.str, tp, ms), f"exp_rsr_cyclic_{t}_p{tp}_s{ms}", sp
    if fam == "rsr_fused":
        ms = int(extra[0])
        return (fam, dt.str, ms), f"exp_rsr_fused_{t}_s{ms}", sp
    return (fam, dt.str), f"{_BNAMES[fam]}_{t}", sp


def all_exp_native_c_schedules(dtype: Any = np.float64) -> tuple[Schedule, ...]:
    """Return every Native-C ``Schedule`` used by :mod:`exp_m2l` for ISL gates."""
    dt = np.dtype(dtype)
    fams: tuple[tuple[str, tuple[Any, ...]], ...] = (
        ("core", ()), ("wh", ()), ("rsr_fused", (_km._MAX_RSR_SH,)),
        ("rsr_cyclic", (8, 400)), ("rsr_cyclic", (1, 400)), ("m2l_untiled", ()),
        ("m2l_tiled", (8,)), ("list34", ()), ("m2e_az_dense", ()),
    )
    specs = [sp for f, ex in fams for sp in _bundle_def(f, dt, *ex)[2].values()]
    if dt != np.dtype(np.float32):
        specs.append(_SPEC_FNS["_spec_exp_e2e_fp16_csr"]())
    specs.append(_spec_flush_fp32_subnormals())
    return tuple(_sched_from_spec(sp) for sp in specs)


def _get_bundle(fam: str, dt_str: str, *extra: Any) -> dict[str, _BundledCKernel]:
    key, nm, sp = _bundle_def(fam, np.dtype(dt_str), *extra)
    return _compile_stage_bundle(key, nm, lambda: sp)


def _attach_cc(fn: Any, prefix: str) -> Any:
    def _clear() -> None:
        with _BUNDLE_LOCK:
            for k in [k for k in _BUNDLE_CACHE if k[0] == prefix]:
                del _BUNDLE_CACHE[k]
        clear_c_cache_memory()

    fn.cache_clear = _clear
    return fn


def _map_az(kw: dict[str, Any], mode: str) -> dict[str, Any]:
    def _2(a: np.ndarray) -> np.ndarray:
        return a[:, None, :] if a.ndim == 2 else a

    def _3(a: np.ndarray) -> np.ndarray:
        return a[:, :, :, None] if a.ndim == 3 else a

    if mode == "m2e":
        ar, ai = kw.get("az_re_t"), kw.get("az_im_t")
        return {
            "c_ring_t": _3(kw["c_ring"]), "ring_mode_idx": kw["ring_mode_idx"],
            "ch_re_idx": kw["ch_re_idx"], "ch_im_idx": kw["ch_im_idx"],
            "az_re_t": np.ascontiguousarray(kw["az_re"].T) if ar is None else ar,
            "az_im_t": np.ascontiguousarray(kw["az_im"].T) if ai is None else ai,
            "w_re": _2(kw["w_re"]), "w_im": _2(kw["w_im"]),
        }
    dr, dense = kw["d_ring"], mode == "e2l_dense"
    cr = np.arange(int(dr.shape[2]), dtype=np.int32) if dense else kw["ch_re_idx"]
    ci = cr if dense else kw["ch_im_idx"]
    ar = None if dense else kw.get("az_adj_re_t")
    ai = None if dense else kw.get("az_adj_im_t")
    if ar is None:
        ar = np.ascontiguousarray(kw["az_adj_re"] if dense else kw["az_adj_re"].T)
    if ai is None:
        ai = np.ascontiguousarray(kw["az_adj_im"] if dense else kw["az_adj_im"].T)
    return {
        "v_re": _2(kw["v_re"]), "v_im": _2(kw["v_im"]), "d_ring_t": _3(dr),
        "ring_mode_idx": kw["ring_mode_idx"], "ch_re_idx": cr, "ch_im_idx": ci,
        "az_adj_re_t": ar, "az_adj_im_t": ai,
    }


_RN_M2E = {"ev_sh_flat": "ev_mode_flat", "od_sh_flat": "od_mode_flat"}
_RN_E2L = {
    **_RN_M2E, "rad_e2l_ev": "rad_e2t_ev", "rad_e2l_od": "rad_e2t_od",
    "inv_box_ext": "scale",
}
_CK_AZ = ("ring_mode_idx", "ch_re_idx", "ch_im_idx")
_ADAPTERS: dict[str, tuple[Any, ...]] = {
    "_exp_m2e_rad_tiled_knl": (
        lambda kw: {_RN_M2E.get(k, k): v for k, v in kw.items()},
        ("mpole", "ev_id", "od_id", "ev_sh_flat", "od_sh_flat",
         "rad_ev_val", "rad_od_val", "c_pos_t", "c_neg_t"), (), (),
    ),
    "_exp_e2l_rad_tiled_knl": (
        lambda kw: {_RN_E2L.get(k, k): v for k, v in kw.items()},
        ("d_pos_t", "d_neg_t", "ev_id", "od_id", "rad_e2l_ev", "rad_e2l_od",
         "ev_sh_flat", "od_sh_flat", "inv_box_ext", "loc_out"), (), (),
    ),
    "_exp_m2e_az_ring_knl": (
        lambda kw: _map_az(kw, "m2e"),
        ("c_ring", *_CK_AZ, "az_re", "az_im", "w_re", "w_im"),
        _CK_AZ, ("w_re", "w_im"),
    ),
    "_exp_e2l_az_ring_knl": (
        lambda kw: _map_az(kw, "e2l"),
        ("v_re", "v_im", *_CK_AZ, "az_adj_re", "az_adj_im", "d_ring"),
        _CK_AZ, ("d_ring",),
    ),
    "_exp_e2l_az_knl": (
        lambda kw: _map_az(kw, "e2l_dense"),
        ("v_re", "v_im", "ring_mode_idx", "az_adj_re", "az_adj_im", "d_ring"),
        ("ring_mode_idx",), ("d_ring",),
    ),
}


def _wrap_ad(name: str, inner: _BundledCKernel) -> Any:
    if (ad := _ADAPTERS.get(name)) is None:
        return inner
    fn, po, ck, wr = ad
    return _AdaptedBundledKernel(
        inner, fn, param_order=po,
        checked=frozenset(ck) if ck else None,
        written=frozenset(wr) if wr else None,
    )


def _make_accessor(name: str, row: tuple[Any, ...]) -> Callable[..., Any]:
    fam, stg, _, _, kind, _ = row
    if kind == "dt":
        return lambda dt: _wrap_ad(name, _get_bundle(fam, dt)[stg])
    if kind == "flag":
        return lambda dt, a: _wrap_ad(
            name, _get_bundle(fam, dt)[f"{stg}_{'acc' if a else 'ow'}"]
        )
    if kind == "l2p":
        return lambda v, o, a: (
            _get_bundle("core", np.dtype(v).str) if np.dtype(v) == np.dtype(o)
            else _get_bundle("l2p_mixed", np.dtype(v).str, np.dtype(o).str)
        )["l2p_acc" if a else "l2p_ow"]
    if kind == "fp16":
        return lambda: _get_bundle("core", "<f4")["e2e_fp16"]
    if kind == "rsr_f":
        return lambda dt, ms=_km._MAX_RSR_SH: _get_bundle("rsr_fused", dt, ms)[stg]
    if kind == "rsr_c":
        return lambda dt, tp=8, ms=_km._MAX_CYCLIC_SH: _get_bundle(
            "rsr_cyclic", dt, tp, ms
        )[f"{stg}_{int(tp)}"]
    if kind == "tiled":
        return lambda dt, tb=8, _m=0: _wrap_ad(
            name, _get_bundle("m2l_tiled", dt, tb)[stg]
        )
    return lambda dt, a, tb=8, _m=0: _wrap_ad(
        name, _get_bundle("m2l_tiled", dt, tb)[f"{stg}_{'acc' if a else 'ow'}_t"]
    )


def __getattr__(name: str) -> Any:
    if name in _SPEC_FNS:
        return _SPEC_FNS[name]
    if name in (
        "_build_exp_m2e_radial_tiled_sched", "_build_exp_e2l_radial_tiled_sched"
    ):
        sn = (
            "_spec_exp_m2e_radial_tiled" if "m2e" in name
            else "_spec_exp_e2l_radial_tiled"
        )
        return lambda *a, **k: _sched_from_spec(_SPEC_FNS[sn](*a, **k))
    if name == "_exp_e2l_az_knl":
        fn = _attach_cc(
            lambda dt: _wrap_ad(name, _get_bundle("m2l_untiled", dt)["e2l_az_ring"]),
            "m2l_untiled",
        )
    elif (row := _BY_KNL.get(name)) is not None:
        fn = _attach_cc(_make_accessor(name, row), row[0])
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = fn
    return fn


def clear_exp_native_c_cache() -> None:
    """Clear all cached compiled Native-C StageBundles for :mod:`exp_m2l`."""
    with _BUNDLE_LOCK:
        _BUNDLE_CACHE.clear()
    clear_c_cache_memory()
