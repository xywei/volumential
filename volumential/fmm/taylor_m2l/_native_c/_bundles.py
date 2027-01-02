# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
# pyright: reportUndefinedVariable=false
"""Checked Native-C schedules and single-``cc`` ``StageBundle`` compilers."""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule
from loopty.backends.c_cache import clear_c_cache_memory

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential.fmm.pde_conforming._native_c import (
    _compile_stage_bundle,
    _StageKernelHandle,
    _with_ftz_if_f32,
)
from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l._native_c import _kernels as _ck


def _spec(
    base_k: Any, sched_fn: Callable[[Any, Schedule], Schedule],
    dt: np.dtype[Any] | None = None, **kw: Any,
) -> tuple[Any, Callable[[Schedule], Schedule]]:
    if dt is not None:
        dnames = {
            getattr(p, "name", str(p))
            for p in getattr(base_k, "unbound_type_params", ())
        }
        for nm in ("T_val", "T_mat", "T_out", "T_val_c", "T_mat_c", "T_out_c"):
            if nm in dnames and nm not in kw:
                kw[nm] = dt
    k = base_k.specialize(**kw) if kw else base_k
    return k, lambda s, _k=k: sched_fn(_k, s).with_host_isa()


def _par_simd(
    par_attr: str, *simd_attrs: str, expand: str | None = None
) -> Callable[[Any, Schedule], Schedule]:
    def _fn(k: Any, s: Schedule) -> Schedule:
        if expand is not None:
            s = s.expand_reduction(getattr(k, expand))
        s = s.parallel(getattr(k, par_attr))
        for sa in simd_attrs:
            s = s.simd(getattr(k, sa))
        return s

    return _fn


def _s_dt(base_k: Any, par: str, *simd: str, expand: str | None = None) -> Any:
    tf = _par_simd(par, *simd, expand=expand)
    return lambda dt: _spec(base_k, tf, dt)


def _s_acc(base_k: Any, par: str, *simd: str) -> Any:
    tf = _par_simd(par, *simd)
    return lambda dt, acc: _spec(base_k, tf, dt, accumulate=bool(acc))


def _s_tile(
    base_k: Any, par: str, *simd: str, kw_name: str = "tile_b",
    extra: dict[str, Any] | None = None,
) -> Any:
    tf, ex = _par_simd(par, *simd), dict(extra or {})
    return lambda dt, tile=8: _spec(base_k, tf, dt, **{kw_name: int(tile)}, **ex)


def _spec_e2e_precomp_fp16() -> tuple[Any, Any]:
    return _spec(_ck.taylor_e2e_precomp_fp16_csr_cpu_kernel, _par_simd("t", "mu"))


def _spec_e2e_sep_fp16() -> tuple[Any, Any]:
    return _spec(_ck.taylor_e2e_sep_fp16_csr_cpu_kernel, _par_simd("t", "mu"))


def _spec_t2e_radial(dt: np.dtype[Any], bih: bool) -> tuple[Any, Any]:
    bk = (
        _tk.taylor_t2e_biharmonic_radial_horner_kernel
        if bih else _tk.taylor_t2e_radial_horner_kernel
    )
    return _spec(
        bk,
        lambda k, s: s.assume(k.n_ch_p <= 64).contract(
            k.acc, lambda b, j, r, c, g: (g, c), registers=False, memory="private"
        ).parallel(k.b),
        dt,
    )


def _spec_t2e_azimuthal_tiled(dt: np.dtype[Any], tile_b: int = 8) -> tuple[Any, Any]:
    return _spec(
        _ck.taylor_t2e_azimuthal_tiled_cpu_kernel,
        lambda k, s: (
            s.assume(k.n_ch_ev_c <= 64).assume(k.n_ch_od_c <= 64)
            .contract(
                k.c_ev_t, lambda g, j, ce, bi: (ce, bi),
                registers=False, memory="private",
            )
            .contract(
                k.c_od_t, lambda g, j, co, bi: (co, bi),
                registers=False, memory="private",
            )
            .parallel(k.g).simd(k.bi).simd(k.bi2)
        ),
        dt, tile_b=int(tile_b),
    )


def _spec_e2t_radial(dt: np.dtype[Any], bih: bool) -> tuple[Any, Any]:
    bk = (
        _tk.taylor_e2t_biharmonic_radial_horner_kernel
        if bih else _tk.taylor_e2t_radial_horner_kernel
    )
    return _spec(
        bk,
        lambda k, s: s.assume(k.n_m <= 32).contract(
            k.lp, lambda b, j, r, mi: mi, registers=False, memory="private"
        ).parallel(k.b),
        dt,
    )


def _spec_list34(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    acc = bool(accumulate)
    return _spec(
        _tk.taylor_list34_csr_cpu_kernel,
        lambda k, s: s.parallel(k.t).simd(k.r if acc else k.r[1]),
        dt, accumulate=acc,
    )


def _spec_bessel_m2e_azimuthal_tiled(
    dt: np.dtype[Any], tile_b: int = 8, *, use_l1_pack: bool = False
) -> tuple[Any, Any]:
    return _spec(
        _ck.taylor_bessel_m2e_azimuthal_tiled_cpu_kernel,
        _par_simd("g", "bi", "bi2"), dt,
        tile_b=int(tile_b), use_l1_pack=bool(use_l1_pack),
    )


def _spec_bessel_e2l_radial_tiled(
    dt: np.dtype[Any], accumulate: bool, tile_b: int = 8, *, neg_odd: bool = True
) -> tuple[Any, Any]:
    return _spec(
        _ck.taylor_bessel_e2l_radial_tiled_cpu_kernel,
        _par_simd("g", "bi", "bi2"), dt, tile_b=int(tile_b),
        accumulate=bool(accumulate), neg_odd=bool(neg_odd),
    )


_H, _M, _B, _R, _S = (
    "taylor_hierarchy", "taylor_monomial_m2l", "taylor_bessel_m2l",
    "taylor_rsr", "taylor_svd_m2l",
)
_BUNDLE_GROUPS = (_H, _M, _B, _R, _S)

# Declarative table: (group, name, kind, spec_fn[, tiles])
# kind in {"dt", "flag", "tiled", "tiled_flag"}
_SPECS: tuple[tuple[Any, ...], ...] = (
    (_H, "p2m", "dt", _s_dt(_tk.taylor_p2m_volume_kernel, "b")),
    (_H, "p2m_contig", "dt", _s_dt(_ck.taylor_p2m_contig_cpu_kernel, "b")),
    (_H, "l2p", "flag", _s_acc(_tk.taylor_l2p_volume_kernel, "b")),
    (_H, "l2p_contig", "flag", _s_acc(_ck.taylor_l2p_contig_cpu_kernel, "b")),
    (_H, "gather_weights", "dt", _s_dt(_tk.taylor_gather_box_weights_kernel, "b")),
    (_H, "scatter_pot", "dt", _s_dt(_tk.taylor_scatter_box_pot_kernel, "b")),
    (
        _H, "scatter_pot_ow", "dt",
        _s_dt(_ck.taylor_scatter_box_pot_ow_cpu_kernel, "b"),
    ),
    (
        _H, "octant_wh_fwd", "dt",
        _s_dt(_tk.taylor_octant_wh_forward_kernel, "p", "mu", expand="wh_buf"),
    ),
    (_H, "m2m_wh", "flag", _s_acc(_tk.taylor_m2m_apply_wh_kernel, "p")),
    (
        _H, "l2l_wh", "dt",
        _s_dt(_tk.taylor_l2l_apply_wh_kernel, "p", "mu", expand="wh_loc"),
    ),
    (
        _H, "octant_wh_bwd", "dt",
        _s_dt(_tk.taylor_octant_wh_backward_kernel, "i", "mu", expand="loc_child"),
    ),
    (_H, "list34", "flag", _spec_list34),
    (
        _M, "sparse_apply", "flag",
        _s_acc(_ck.taylor_sparse_apply_cpu_kernel, "b", "r"),
    ),
    (_M, "t2e_radial", "flag", _spec_t2e_radial),
    (
        _M, "t2e_radial_fast", "dt",
        _s_dt(_ck.taylor_t2e_radial_cpu_kernel, "b", "c1"),
    ),
    (_M, "t2e_azimuthal", "dt", _s_dt(_ck.taylor_t2e_azimuthal_cpu_kernel, "b")),
    (_M, "t2e_azimuthal_tiled", "tiled", _spec_t2e_azimuthal_tiled, (1, 8)),
    (_M, "e2e_sep", "dt", _s_dt(_ck.taylor_e2e_sep_csr_cpu_kernel, "t", "mu")),
    (
        _M, "e2e_precomp", "dt",
        _s_dt(_ck.taylor_e2e_precomp_csr_cpu_kernel, "t", "mu"),
    ),
    (
        _M, "e2e_bih_sep", "dt",
        _s_dt(_ck.taylor_e2e_biharmonic_sep_csr_cpu_kernel, "t", "mu"),
    ),
    (
        _M, "e2e_bih_precomp", "dt",
        _s_dt(_ck.taylor_e2e_biharmonic_precomp_csr_cpu_kernel, "t", "mu"),
    ),
    (
        _M, "bih_monopole", "dt",
        _s_dt(_tk.taylor_biharmonic_monopole_csr_kernel, "t"),
    ),
    (_M, "e2e_merge", "dt", _s_dt(_ck.taylor_e2e_merge_cpu_kernel, "sl", "mu")),
    (_M, "e2e_split_z", "dt", _s_dt(_tk.taylor_e2e_split_z_kernel, "t", "mu")),
    (_M, "e2e_split_y", "dt", _s_dt(_tk.taylor_e2e_split_y_kernel, "t", "mu")),
    (
        _M, "e2t_azimuthal", "dt",
        _s_dt(_ck.taylor_e2t_azimuthal_cpu_kernel, "b", "m"),
    ),
    (
        _M, "e2t_azimuthal_tiled", "tiled",
        _s_tile(
            _ck.taylor_e2t_azimuthal_tiled_cpu_kernel, "g", "bi", "bi2",
            extra={"max_m": 32},
        ),
        (1, 8),
    ),
    (_M, "e2t_radial", "flag", _spec_e2t_radial),
    (
        _M, "e2t_radial_fast", "dt",
        _s_dt(_ck.taylor_e2t_radial_cpu_kernel, "b", "mi"),
    ),
    (
        _B, "t2e_bessel_radial", "dt",
        _s_dt(_tk.taylor_t2e_bessel_radial_kernel, "b", "c"),
    ),
    (
        _B, "e2t_bessel_radial", "flag",
        _s_acc(_tk.taylor_e2t_bessel_radial_kernel, "b", "mu"),
    ),
    (
        _B, "bessel_wigner_axpy", "flag",
        _s_acc(_ck.taylor_bessel_wigner_axpy_cpu_kernel, "b", "r"),
    ),
    (
        _B, "bessel_m2e_rad_tiled", "tiled",
        _s_tile(_ck.taylor_bessel_m2e_radial_tiled_cpu_kernel, "g", "bi", "bi2"),
        (1, 8),
    ),
    (
        _B, "bessel_m2e_az_tiled", "tiled", _spec_bessel_m2e_azimuthal_tiled, (1, 8)
    ),
    (
        _B, "bessel_e2l_az_tiled", "tiled",
        _s_tile(
            _ck.taylor_bessel_e2l_azimuthal_tiled_cpu_kernel, "g", "bi", "bi2"
        ),
        (1, 8),
    ),
    (
        _B, "bessel_e2l_rad_tiled", "tiled_flag", _spec_bessel_e2l_radial_tiled,
        (1, 8),
    ),
    (
        _R, "rsr_cyclic_m2m", "tiled",
        _s_tile(_ck.taylor_rsr_cyclic_m2m_cpu_kernel, "g", kw_name="tile_p"),
        (1, 8),
    ),
    (
        _R, "rsr_cyclic_l2l", "tiled",
        _s_tile(_ck.taylor_rsr_cyclic_l2l_cpu_kernel, "g", kw_name="tile_p"),
        (1, 8),
    ),
    (_S, "dense_matvec", "flag", _s_acc(_tk.taylor_dense_matvec_kernel, "b")),
    (
        _S, "dense_matvec_complex", "flag",
        _s_acc(_ck.taylor_dense_matvec_complex_cpu_kernel, "b", "r"),
    ),
    (_S, "svd_m2l", "dt", _s_dt(_ck.taylor_svd_m2l_csr_cpu_kernel, "t", "ro")),
    (
        _S, "svd_m2l_complex", "dt",
        _s_dt(_ck.taylor_svd_m2l_complex_csr_cpu_kernel, "t", "ro"),
    ),
)
_SPEC_BY_NAME: dict[str, tuple[Any, ...]] = {row[1]: row for row in _SPECS}

# Explicit aliases imported by `_exp_m2l_native_c` and tests.
_spec_octant_wh_fwd = _SPEC_BY_NAME["octant_wh_fwd"][3]
_spec_m2m_wh = _SPEC_BY_NAME["m2m_wh"][3]
_spec_l2l_wh = _SPEC_BY_NAME["l2l_wh"][3]
_spec_octant_wh_bwd = _SPEC_BY_NAME["octant_wh_bwd"][3]
_spec_e2e_precomp = _SPEC_BY_NAME["e2e_precomp"][3]
_spec_e2e_merge = _SPEC_BY_NAME["e2e_merge"][3]
_spec_e2e_split_z = _SPEC_BY_NAME["e2e_split_z"][3]
_spec_e2e_split_y = _SPEC_BY_NAME["e2e_split_y"][3]
_spec_bessel_m2e_radial_tiled = _SPEC_BY_NAME["bessel_m2e_rad_tiled"][3]
_spec_bessel_e2l_azimuthal_tiled = _SPEC_BY_NAME["bessel_e2l_az_tiled"][3]
_spec_e2t_azimuthal_tiled = _SPEC_BY_NAME["e2t_azimuthal_tiled"][3]
_spec_rsr_cyclic_m2m = _SPEC_BY_NAME["rsr_cyclic_m2m"][3]
_spec_rsr_cyclic_l2l = _SPEC_BY_NAME["rsr_cyclic_l2l"][3]
_spec_bessel_wigner_axpy = _SPEC_BY_NAME["bessel_wigner_axpy"][3]
_spec_t2e_bessel_radial = _SPEC_BY_NAME["t2e_bessel_radial"][3]
_spec_e2t_bessel_radial = _SPEC_BY_NAME["e2t_bessel_radial"][3]
_spec_p2m = _SPEC_BY_NAME["p2m"][3]
_spec_p2m_contig = _SPEC_BY_NAME["p2m_contig"][3]
_spec_l2p = _SPEC_BY_NAME["l2p"][3]
_spec_l2p_contig = _SPEC_BY_NAME["l2p_contig"][3]
_spec_scatter_pot_ow = _SPEC_BY_NAME["scatter_pot_ow"][3]


def _sched_from_spec(spec: tuple[Any, Any]) -> Schedule:
    return spec[1](Schedule(spec[0], target="c"))


def _bundle_specs(group: str, dt: np.dtype[Any]) -> dict[str, tuple[Any, Any]]:
    out: dict[str, tuple[Any, Any]] = {}
    for row in _SPECS:
        if row[0] != group:
            continue
        _, nm, kind, fn = row[:4]
        if kind == "dt":
            out[nm] = fn(dt)
        elif kind == "flag":
            out[f"{nm}_False"], out[f"{nm}_True"] = fn(dt, False), fn(dt, True)
        elif kind == "tiled":
            for t in row[4]:
                out[f"{nm}_{t}"] = fn(dt, t)
        else:
            for t in row[4]:
                out[f"{nm}_{t}_False"] = fn(dt, False, t)
                out[f"{nm}_{t}_True"] = fn(dt, True, t)
    if group == _M and dt == np.dtype(np.float32):
        out["e2e_precomp_fp16"] = _spec_e2e_precomp_fp16()
        out["e2e_sep_fp16"] = _spec_e2e_sep_fp16()
    return out


def all_taylor_native_c_schedules(dtype: Any = np.float64) -> tuple[Schedule, ...]:
    """Return every Native-C ``Schedule`` used by :mod:`taylor_m2l`."""
    from volumential.fmm.taylor_m2l._helmholtz_exp import (
        all_helmholtz_prop_native_c_schedules,
    )

    dt = np.dtype(dtype)
    specs = [sp for g in _BUNDLE_GROUPS for sp in _bundle_specs(g, dt).values()]
    if dt != np.dtype(np.float32):
        specs.extend((_spec_e2e_sep_fp16(), _spec_e2e_precomp_fp16()))
    prop = tuple(s for _, s in all_helmholtz_prop_native_c_schedules(dt))
    return (*(_sched_from_spec(sp) for sp in specs), *prop)


@lru_cache(maxsize=40)
def _compiled_group(group: str, dt_str: str) -> dict[str, _StageKernelHandle]:
    dt = np.dtype(dt_str)
    specs = _bundle_specs(group, dt)
    scheds = {
        k: (
            _sched_from_spec(v)
            if group == _H and not k.startswith("list34_")
            else _with_ftz_if_f32(_sched_from_spec(v), dt)
        )
        for k, v in specs.items()
    }
    return _compile_stage_bundle(f"{group}_{dt.name}", scheds)


@lru_cache(maxsize=16)
def _tiled_custom(
    nm: str, dt_str: str, tile_sz: int, accumulate: bool = False
) -> NativeCKernel:
    row = _SPEC_BY_NAME[nm]
    dt, fn = np.dtype(dt_str), row[3]
    spec = (
        fn(dt, bool(accumulate), tile_sz) if row[2] == "tiled_flag"
        else fn(dt, tile_sz)
    )
    return compile_native_c_kernel(spec[0], spec[1])


def _make_accessor(row: tuple[Any, ...]) -> Any:
    grp, nm, kind = row[:3]
    if kind == "dt":
        return lambda dt_str: _compiled_group(grp, dt_str)[nm]
    if kind == "flag":
        return lambda dt_str, fl: _compiled_group(grp, dt_str)[f"{nm}_{bool(fl)}"]
    tiles = row[4]
    if kind == "tiled":
        return lambda dt_str, tile=8: (
            _compiled_group(grp, dt_str)[f"{nm}_{int(tile)}"]
            if int(tile) in tiles else _tiled_custom(nm, dt_str, int(tile))
        )
    return lambda dt_str, acc, tile=8: (
        _compiled_group(grp, dt_str)[f"{nm}_{int(tile)}_{bool(acc)}"]
        if int(tile) in tiles
        else _tiled_custom(nm, dt_str, int(tile), bool(acc))
    )


def _clear_compiled() -> None:
    _compiled_group.cache_clear()
    clear_c_cache_memory()


for _row in _SPECS:
    globals()[f"_{_row[1]}_knl"] = _make_accessor(_row)
    globals().setdefault(f"_spec_{_row[1]}", _row[3])
globals()["_sparse_apply_knl"].cache_clear = _clear_compiled


def _e2e_precomp_fp16_knl() -> Any:
    return _compiled_group(_M, np.dtype(np.float32).str)["e2e_precomp_fp16"]


def _e2e_sep_fp16_knl() -> Any:
    return _compiled_group(_M, np.dtype(np.float32).str)["e2e_sep_fp16"]


def clear_taylor_native_c_cache() -> None:
    """Clear all cached compiled Native-C schedules and operator caches."""
    from volumential.fmm.taylor_m2l._helmholtz_exp import (
        clear_helmholtz_prop_caches,
    )

    _compiled_group.cache_clear()
    _tiled_custom.cache_clear()
    clear_c_cache_memory()
    clear_helmholtz_prop_caches()
    for mn in (
        "volumential.fmm.taylor_m2l.recurrence_basis",
        "volumential.fmm.taylor_m2l.rsr_m2m",
        "volumential.fmm.taylor_m2l.legendre_basis",
        "volumential.fmm.taylor_m2l.operators",
        "volumential.fmm.pde_recurrence.compiled_kernels",
    ):
        if (mod := sys.modules.get(mn)) is not None:
            for obj in list(vars(mod).values()):
                if type(obj).__name__ == "_lru_cache_wrapper":
                    obj.cache_clear()
