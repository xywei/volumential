# SPDX-License-Identifier: MIT
"""Multi-target schedule builders, Native-C cache, and AOT kernel registry."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import LIRSchedule, Schedule, StageBundle, StageSpec

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential.fmm._classical_kernels import _far_2d, _far_3d, _p2p_2d, _p2p_3d
from volumential.fmm._classical_kernels._lir_2d import (
    _LIR_2D_KERNELS,
    _LIR_2D_SUBKERNELS,
)
from volumential.fmm._classical_kernels._lir_3d import _LIR_3D_KERNELS
from volumential.fmm._classical_kernels._lir_special import _SPECIAL_LIR_SUBKERNELS


_P2P_LAP = ("has_chg", "has_dip", "pg")
_P2P_3DR = ("is_yukawa", "has_chg", "has_dip", "pg")
_P2P_3DH = ("has_chg", "has_dip", "pg", "is_real_k")
_P2P_STK = ("has_f", "has_s", "pg", "want_p")
_P2P_MAX = ("mode", "is_static", "is_real_k")
_P2P_BHS = ("has_chg", "has_dip", "pg", "include_dip_lin")

_KERNEL_SPECS: dict[str, tuple[Any, str, tuple[str, ...]]] = {
    "direct_2d_laplace": (_p2p_2d.direct_2d_laplace_pg3_kernel, "ta", _P2P_LAP),
    "direct_3d_real": (_p2p_3d.direct_3d_real_pg3_kernel, "ta", _P2P_3DR),
    "direct_3d_helm": (_p2p_3d.direct_3d_helm_pg3_kernel, "ta", _P2P_3DH),
    "direct_stokes3d": (_p2p_3d.direct_stokes3d_kernel, "ta", _P2P_STK),
    "direct_maxwell3d": (_p2p_3d.direct_maxwell3d_kernel, "ta", _P2P_MAX),
    "direct_stokes2d": (_p2p_2d.direct_stokes2d_kernel, "ta", _P2P_STK),
    "direct_bh2d_scalar": (_p2p_2d.direct_bh2d_scalar_kernel, "ta", _P2P_BHS),
    "direct_bh2d_goursat": (_p2p_2d.direct_bh2d_goursat_kernel, "ta", ("pg",)),
    "list1_2d_laplace": (_p2p_2d.list1_p2p_2d_laplace_kernel, "ta", _P2P_LAP),
    "list1_3d_real": (_p2p_3d.list1_p2p_3d_real_kernel, "ta", _P2P_3DR),
    "list1_3d_helm": (_p2p_3d.list1_p2p_3d_helm_kernel, "ta", _P2P_3DH),
    "list1_stokes3d": (_p2p_3d.list1_p2p_stokes3d_kernel, "ta", _P2P_STK),
    "list1_maxwell3d": (_p2p_3d.list1_p2p_maxwell3d_kernel, "ta", _P2P_MAX),
    "list1_stokes2d": (_p2p_2d.list1_p2p_stokes2d_kernel, "ta", _P2P_STK),
    "list1_bh2d_scalar": (_p2p_2d.list1_p2p_bh2d_scalar_kernel, "ta", _P2P_BHS),
    "list1_bh2d_goursat": (_p2p_2d.list1_p2p_bh2d_goursat_kernel, "ta", ("pg",)),
    "fmm2d_lap_p2m": (_far_2d.fmm2d_lap_p2m_kernel, "li", ("has_chg", "has_dip")),
    "fmm2d_cauchy_p2m": (_far_2d.fmm2d_cauchy_p2m_kernel, "li", ()),
    "fmm2d_lap_m2m": (_far_2d.fmm2d_lap_m2m_kernel, "b", ("is_cauchy",)),
    "fmm2d_lap_m2l_ragged": (
        _far_2d.fmm2d_lap_m2l_ragged_kernel, "b", ("is_cauchy",)
    ),
    "fmm2d_lap_l2l": (_far_2d.fmm2d_lap_l2l_kernel, "b", ()),
    "fmm2d_lap_l2p_indexed": (_far_2d.fmm2d_lap_l2p_indexed_kernel, "i", ()),
    "fmm2d_bessel_matvec": (_far_2d.fmm2d_bessel_matvec_kernel, "b", ()),
    "fmm2d_bessel_m2l_ragged": (_far_2d.fmm2d_bessel_m2l_ragged_kernel, "ti", ()),
    "fmm3d_lap_l2p_dot": (_far_3d.fmm3d_lap_l2p_dot_kernel, "i", ()),
    "fmm3d_real_wrot_nd": (_far_3d.fmm3d_real_wrot_nd_kernel, "bt", ()),
    "fmm3d_real_m2e_nd": (_far_3d.fmm3d_real_m2e_nd_kernel, "bt", ()),
    "fmm3d_real_e2e_nd": (_far_3d.fmm3d_real_e2e_nd_kernel, "ti", ()),
    "fmm3d_real_e2l_nd": (_far_3d.fmm3d_real_e2l_nd_kernel, "bt", ()),
    "fmm3d_helm_m2m": (_far_3d.fmm3d_helm_m2m_octant_kernel, "b", ()),
    "fmm3d_helm_l2l": (_far_3d.fmm3d_helm_l2l_octant_kernel, "b", ()),
    "fmm3d_helm_m2e": (_far_3d.fmm3d_helm_m2e_kernel, "si", ()),
    "fmm3d_helm_e2e": (_far_3d.fmm3d_helm_e2e_kernel, "ti", ()),
    "fmm3d_helm_e2l": (_far_3d.fmm3d_helm_e2l_kernel, "ti", ()),
}
_CLASSICAL_KERNELS: dict[str, Any] = {k: v[0] for k, v in _KERNEL_SPECS.items()}
_PAR_LOOP_BY_KIND: dict[str, str] = {k: v[1] for k, v in _KERNEL_SPECS.items()}
_DEFAULTS: dict[str, Any] = {
    "is_yukawa": False, "has_chg": True, "has_dip": False, "has_f": True,
    "has_s": True, "want_p": True, "pg": 3, "mode": 0, "is_static": False,
    "is_real_k": True, "include_dip_lin": True, "is_cauchy": False,
}


def _specialize_classical_kernel(kind: str, dtype_str: str, **overrides: Any) -> Any:
    """Specialize one polyhedral classical FMM ``@kernel`` for dtype and flags."""
    if kind not in _KERNEL_SPECS:
        raise ValueError(f"Unknown classical kernel kind: {kind!r}")
    base, _, keys = _KERNEL_SPECS[kind]
    vals = {**_DEFAULTS, **overrides}
    if "stokes" in kind and int(vals["pg"]) not in (1, 2):
        vals["pg"] = 2
    kw = {k: (int(vals[k]) if k in ("pg", "mode") else bool(vals[k])) for k in keys}
    return base.specialize(T_cl=np.dtype(dtype_str), **kw)


def _apply_classical_assumptions(
    sched: Schedule, kern: Any, kind: str, *, target: str = "c"
) -> Schedule:
    """Attach exact affine assumptions needed for bounds and OpenCL scratch caps."""
    if target != "opencl":
        return sched
    if kind == "fmm3d_real_m2e_nd":
        return sched.assume(kern.n_ch_re_cl <= 24).assume(kern.n_ch_im_cl <= 24)
    if kind == "fmm3d_real_e2l_nd":
        return sched.assume(kern.n_lam_cl <= 32).assume(kern.n_ch_re_cl <= 24)
    if kind in ("fmm2d_lap_p2m", "fmm2d_cauchy_p2m", "fmm2d_lap_m2l_ragged"):
        return sched.assume(kern.n_ord1_cl <= 76)
    return sched


@lru_cache(maxsize=256)
def classical_schedule(
    kind: str, dtype_str: str = "<f8", *, target: str = "c",
    parallel: bool = True, **overrides: Any,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` (c/opencl/wasm)."""
    kern = _specialize_classical_kernel(kind, dtype_str, **overrides)
    s = _apply_classical_assumptions(
        Schedule(kern, target=target), kern, kind, target=target
    )
    par = _PAR_LOOP_BY_KIND[kind]
    if target == "c":
        return (s.parallel(s.loop(par)) if parallel else s).with_host_isa()
    return s.on_groups(s.loop(par), axis=0) if target == "opencl" else s


@lru_cache(maxsize=256)
def native_c_classical_kernel(
    kind: str, dtype_str: str = "<f8", *, parallel: bool = True, **overrides: Any
) -> NativeCKernel:
    """Compile and disk-cache one Native-C classical Loopty kernel."""
    kern = _specialize_classical_kernel(kind, dtype_str, **overrides)
    par = _PAR_LOOP_BY_KIND[kind]
    return compile_native_c_kernel(
        kern,
        lambda s: (
            s.parallel(s.loop(par)) if parallel else s
        ).with_host_isa(),
    ).auto_checking_once()


_ALL_PG3 = {"has_chg": True, "has_dip": True, "pg": 3}
_STK_ALL = {"has_f": True, "has_s": True, "pg": 2, "want_p": True}
_MAX_BASE = {"is_static": False, "is_real_k": False}
_AOT_POLY_SPECS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("classical_direct_2d_lap_pg3", "direct_2d_laplace", _ALL_PG3),
    (
        "classical_direct_3d_lap_all_pg3", "direct_3d_real",
        {**_ALL_PG3, "is_yukawa": False},
    ),
    (
        "classical_direct_3d_yuk_all_pg3", "direct_3d_real",
        {**_ALL_PG3, "is_yukawa": True},
    ),
    (
        "classical_direct_3d_helm_all_pg3", "direct_3d_helm",
        {**_ALL_PG3, "is_real_k": False},
    ),
    ("classical_direct_stokes3d", "direct_stokes3d", _STK_ALL),
    ("classical_direct_maxwell3d_m0", "direct_maxwell3d", {"mode": 0, **_MAX_BASE}),
    ("classical_direct_maxwell3d_m1", "direct_maxwell3d", {"mode": 1, **_MAX_BASE}),
    ("classical_direct_stokes2d", "direct_stokes2d", _STK_ALL),
    (
        "classical_direct_bh2d_scalar", "direct_bh2d_scalar",
        {**_ALL_PG3, "include_dip_lin": True},
    ),
    ("classical_direct_bh2d_goursat", "direct_bh2d_goursat", {"pg": 3}),
    ("classical_fmm3d_helm_m2m", "fmm3d_helm_m2m", {}),
    ("classical_fmm3d_helm_l2l", "fmm3d_helm_l2l", {}),
    ("classical_fmm2d_lap_m2m", "fmm2d_lap_m2m", {"is_cauchy": False}),
    ("classical_fmm2d_cauchy_m2m", "fmm2d_lap_m2m", {"is_cauchy": True}),
    ("classical_fmm2d_lap_l2l", "fmm2d_lap_l2l", {}),
)
_LIR_DISJOINT_WAIVE = (
    "distinct target indices/boxes own disjoint particle and coefficient ranges"
)


_LIR_FULL_OPTS: dict[str, dict[str, bool]] = {
    "p2p_2d_bessel": {
        "tgt_boxes": True, "tgt_start": True, "tgt_end": True,
        "src_start": True, "src_end": True, "pair_offs": True, "pair_src": True,
        "qr": True, "qi": True, "dr": True, "di": True, "out_i": True,
    },
    "bessel2d_src": {"qr": True, "qi": True, "dr": True, "di": True},
    "bessel2d_eval": {"out_i": True},
    "fmm3d_src": {"qr": True, "qi": True, "dr": True, "di": True, "out_i": True},
    "fmm3d_eval": {"c_i": True, "out_i": True},
}


def _make_classical_lir_bundles() -> dict[str, StageBundle]:
    def _par(pv: str) -> Any:
        return lambda k: Schedule(k).parallelize_disjoint(
            pv, waive_reason=_LIR_DISJOINT_WAIVE
        )

    return {
        nm: StageBundle.from_specs(
            {"op": StageSpec(fn, schedules={"c": _par(pv)})},
            name=f"volumential_cl_lir_{nm}_v023",
            max_cache_entries=32,
        )
        for nm, fn, pv in _LIR_2D_KERNELS + _LIR_3D_KERNELS
    }


_CLASSICAL_LIR_BUNDLES: dict[str, StageBundle] = _make_classical_lir_bundles()


@lru_cache(maxsize=128)
def _classical_lir_stage_cached(
    name: str, items: tuple[tuple[str, Any], ...],
) -> Any:
    bundle = _CLASSICAL_LIR_BUNDLES[name]
    opt_flags = dict(items)
    for omp, nat in ((True, True), (False, True), (False, False)):
        try:
            return bundle.for_params(
                target="c",
                compile_options={
                    "openmp": omp, "opt_level": 3, "native": nat,
                    "extra_flags": ("-ffast-math",), "cache": True,
                },
                **opt_flags,
            )["op"]
        except Exception:
            continue
    raise RuntimeError(f"Failed to compile classical LIR StageBundle {name!r}")


def classical_lir_stage(name: str, **opt_flags: Any) -> Any:
    """Return a compiled ``Optional[Arr]``-specialized classical LIR stage."""
    return _classical_lir_stage_cached(name, tuple(sorted(opt_flags.items())))


def build_classical_aot_kernels(
    target: str = "c", *,
    dtypes: tuple[tuple[str, str], ...] = (("f32", "<f4"), ("f64", "<f8")),
) -> dict[str, Any]:
    """Return checked polyhedral + LIR Loopty kernels for the classical bundle."""
    eff = "c" if target in ("c", "native") else target
    specs: dict[str, Any] = {
        f"{p}_{dt}": classical_schedule(k, ds, target=eff, **kw)
        for dt, ds in dtypes for p, k, kw in _AOT_POLY_SPECS
    }
    if any(dt_tag == "f64" for dt_tag, _ in dtypes):
        for sub_name, sub_fn in _SPECIAL_LIR_SUBKERNELS + _LIR_2D_SUBKERNELS:
            specs[sub_name] = sub_fn.to_lir().kernel
        for kind_name, fn, par_var in _LIR_2D_KERNELS + _LIR_3D_KERNELS:
            opt_kw = _LIR_FULL_OPTS.get(kind_name)
            sp_fn = fn.specialize(**opt_kw) if opt_kw else fn
            lk = sp_fn.to_lir().kernel
            specs[f"classical_{kind_name}_f64"] = (
                LIRSchedule(lk).parallelize_disjoint(
                    par_var, waive_reason=_LIR_DISJOINT_WAIVE
                )
                if eff == "c" else lk
            )
    return specs
