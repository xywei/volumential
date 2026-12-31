# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false, reportUndefinedVariable=false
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
    base_k: Any,
    sched_fn: Callable[[Any, Schedule], Schedule],
    dt: np.dtype[Any] | None = None,
    **kw: Any,
) -> tuple[Any, Callable[[Schedule], Schedule]]:
    """Specialize *base_k* for *dt*/*kw* and bind its CPU schedule builder."""
    if dt is not None:
        dp = getattr(base_k, "unbound_type_params", ())
        dnames = {getattr(p, "name", str(p)) for p in dp}
        for nm in ("T_val", "T_mat", "T_out", "T_val_c", "T_mat_c", "T_out_c"):
            if nm in dnames and nm not in kw:
                kw[nm] = dt
    k = base_k.specialize(**kw) if kw else base_k
    return k, lambda s, _k=k: sched_fn(_k, s).with_host_isa()


def _par_simd(
    par_attr: str, *simd_attrs: str
) -> Callable[[Any, Schedule], Schedule]:
    """Return a schedule transform applying ``parallel`` and optional ``simd``."""

    def _fn(k: Any, s: Schedule) -> Schedule:
        s = s.parallel(getattr(k, par_attr))
        for sa in simd_attrs:
            s = s.simd(getattr(k, sa))
        return s

    return _fn


def _s_dt(
    base_k: Any, par: str, *simd: str, expand: str | None = None
) -> Callable[[np.dtype[Any]], tuple[Any, Any]]:
    """Build a 1-arg ``(dt) -> spec`` factory."""
    tf = (
        (
            lambda k, s: (
                s.expand_reduction(getattr(k, expand))
                .parallel(getattr(k, par))
                .simd(getattr(k, simd[0]))
            )
        )
        if expand is not None
        else _par_simd(par, *simd)
    )

    def _fn(dt: np.dtype[Any]) -> tuple[Any, Any]:
        return _spec(base_k, tf, dt)

    _fn.__doc__ = f"Return ``(kernel, schedule_fn)`` for ``{base_k}``."
    return _fn


def _s_acc(
    base_k: Any, par: str, *simd: str
) -> Callable[[np.dtype[Any], bool], tuple[Any, Any]]:
    """Build a 2-arg ``(dt, accumulate) -> spec`` factory."""
    tf = _par_simd(par, *simd)

    def _fn(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
        return _spec(base_k, tf, dt, accumulate=bool(accumulate))

    _fn.__doc__ = f"Return ``(kernel, schedule_fn)`` for ``{base_k}``."
    return _fn


def _s_tile(
    base_k: Any,
    par: str,
    *simd: str,
    kw_name: str = "tile_b",
    extra: dict[str, Any] | None = None,
) -> Callable[..., tuple[Any, Any]]:
    """Build a ``(dt, tile=8) -> spec`` factory."""
    tf = _par_simd(par, *simd)
    ex = dict(extra or {})

    def _fn(dt: np.dtype[Any], tile: int = 8) -> tuple[Any, Any]:
        return _spec(base_k, tf, dt, **{kw_name: int(tile)}, **ex)

    _fn.__doc__ = f"Return tiled ``(kernel, schedule_fn)`` for ``{base_k}``."
    return _fn


_spec_p2m = _s_dt(_tk.taylor_p2m_volume_kernel, "b")
_spec_octant_wh_fwd = _s_dt(
    _tk.taylor_octant_wh_forward_kernel, "p", "mu", expand="wh_buf"
)
_spec_m2m_wh = _s_acc(_tk.taylor_m2m_apply_wh_kernel, "p")
_spec_l2l_wh = _s_dt(_tk.taylor_l2l_apply_wh_kernel, "p", "mu", expand="wh_loc")
_spec_octant_wh_bwd = _s_dt(
    _tk.taylor_octant_wh_backward_kernel, "i", "mu", expand="loc_child"
)
_spec_l2p = _s_acc(_tk.taylor_l2p_volume_kernel, "b")
_spec_l2p_contig = _s_acc(_ck.taylor_l2p_contig_cpu_kernel, "b")
_spec_p2m_contig = _s_dt(_ck.taylor_p2m_contig_cpu_kernel, "b")
_spec_scatter_pot_ow = _s_dt(_ck.taylor_scatter_box_pot_ow_cpu_kernel, "b")
_spec_sparse_apply = _s_acc(_ck.taylor_sparse_apply_cpu_kernel, "b", "r")
_spec_t2e_bessel_radial = _s_dt(_tk.taylor_t2e_bessel_radial_kernel, "b", "c")
_spec_e2t_bessel_radial = _s_acc(_tk.taylor_e2t_bessel_radial_kernel, "b", "mu")
_spec_t2e_radial_fast = _s_dt(_ck.taylor_t2e_radial_cpu_kernel, "b", "c1")
_spec_t2e_azimuthal = _s_dt(_ck.taylor_t2e_azimuthal_cpu_kernel, "b")
_spec_t2e_azimuthal_ring = _s_dt(_ck.taylor_t2e_azimuthal_ring_cpu_kernel, "b")
_spec_e2e_sep = _s_dt(_ck.taylor_e2e_sep_csr_cpu_kernel, "t", "mu")
_spec_e2e_precomp = _s_dt(_ck.taylor_e2e_precomp_csr_cpu_kernel, "t", "mu")
_spec_e2e_bih_precomp = _s_dt(
    _ck.taylor_e2e_biharmonic_precomp_csr_cpu_kernel, "t", "mu"
)
_spec_e2e_bih_sep = _s_dt(_ck.taylor_e2e_biharmonic_sep_csr_cpu_kernel, "t", "mu")
_spec_bih_monopole = _s_dt(_tk.taylor_biharmonic_monopole_csr_kernel, "t")
_spec_e2e_merge = _s_dt(_ck.taylor_e2e_merge_cpu_kernel, "sl", "mu")
_spec_e2e_split_z = _s_dt(_tk.taylor_e2e_split_z_kernel, "t", "mu")
_spec_e2e_split_y = _s_dt(_tk.taylor_e2e_split_y_kernel, "t", "mu")
_spec_e2t_azimuthal = _s_dt(_ck.taylor_e2t_azimuthal_cpu_kernel, "b", "m")
_spec_e2t_azimuthal_ring = _s_dt(_ck.taylor_e2t_azimuthal_ring_cpu_kernel, "b")
_spec_e2t_radial_fast = _s_dt(_ck.taylor_e2t_radial_cpu_kernel, "b", "mi")
_spec_dense_matvec = _s_acc(_tk.taylor_dense_matvec_kernel, "b")
_spec_dense_matvec_complex = _s_acc(
    _ck.taylor_dense_matvec_complex_cpu_kernel, "b", "r"
)
_spec_svd_m2l = _s_dt(_ck.taylor_svd_m2l_csr_cpu_kernel, "t", "ro")
_spec_svd_m2l_complex = _s_dt(_ck.taylor_svd_m2l_complex_csr_cpu_kernel, "t", "ro")
_spec_gather_weights = _s_dt(_tk.taylor_gather_box_weights_kernel, "b")
_spec_scatter_pot = _s_dt(_tk.taylor_scatter_box_pot_kernel, "b")
_spec_bessel_wigner_axpy = _s_acc(_ck.taylor_bessel_wigner_axpy_cpu_kernel, "b", "r")
_spec_e2t_azimuthal_tiled = _s_tile(
    _ck.taylor_e2t_azimuthal_tiled_cpu_kernel,
    "g",
    "bi",
    "bi2",
    extra={"max_m": 32},
)
_spec_bessel_m2e_radial_tiled = _s_tile(
    _ck.taylor_bessel_m2e_radial_tiled_cpu_kernel, "g", "bi", "bi2"
)
_spec_bessel_e2l_azimuthal_tiled = _s_tile(
    _ck.taylor_bessel_e2l_azimuthal_tiled_cpu_kernel, "g", "bi", "bi2"
)
_spec_rsr_cyclic_m2m = _s_tile(
    _ck.taylor_rsr_cyclic_m2m_cpu_kernel, "g", kw_name="tile_p"
)
_spec_rsr_cyclic_l2l = _s_tile(
    _ck.taylor_rsr_cyclic_l2l_cpu_kernel, "g", kw_name="tile_p"
)


def _spec_e2e_precomp_fp16() -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for FP16-storage precomputed E2E."""
    return _spec(_ck.taylor_e2e_precomp_fp16_csr_cpu_kernel, _par_simd("t", "mu"))


def _spec_e2e_sep_fp16() -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for FP16-storage separable E2E."""
    return _spec(_ck.taylor_e2e_sep_fp16_csr_cpu_kernel, _par_simd("t", "mu"))


def _spec_t2e_radial(dt: np.dtype[Any], biharmonic: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for Horner radial T2E."""
    base_k = (
        _tk.taylor_t2e_biharmonic_radial_horner_kernel
        if biharmonic
        else _tk.taylor_t2e_radial_horner_kernel
    )
    return _spec(
        base_k,
        lambda k, s: (
            s.assume(k.n_ch_p <= 64)
            .contract(
                k.acc,
                lambda b, j, r, c, g: (g, c),
                registers=False,
                memory="private",
            )
            .parallel(k.b)
        ),
        dt,
    )


def _spec_t2e_azimuthal_tiled(dt: np.dtype[Any], tile_b: int = 8) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for box-tiled azimuthal T2E."""
    return _spec(
        _ck.taylor_t2e_azimuthal_tiled_cpu_kernel,
        lambda k, s: (
            s.assume(k.n_ch_ev_c <= 64)
            .assume(k.n_ch_od_c <= 64)
            .contract(
                k.c_ev_t,
                lambda g, j, ce, bi: (ce, bi),
                registers=False,
                memory="private",
            )
            .contract(
                k.c_od_t,
                lambda g, j, co, bi: (co, bi),
                registers=False,
                memory="private",
            )
            .parallel(k.g)
            .simd(k.bi)
            .simd(k.bi2)
        ),
        dt,
        tile_b=int(tile_b),
    )


def _spec_e2t_radial(dt: np.dtype[Any], biharmonic: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for Horner radial E2T."""
    base_k = (
        _tk.taylor_e2t_biharmonic_radial_horner_kernel
        if biharmonic
        else _tk.taylor_e2t_radial_horner_kernel
    )
    return _spec(
        base_k,
        lambda k, s: (
            s.assume(k.n_m <= 32)
            .contract(
                k.lp, lambda b, j, r, mi: mi, registers=False, memory="private"
            )
            .parallel(k.b)
        ),
        dt,
    )


def _spec_list34(dt: np.dtype[Any], accumulate: bool) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for adaptive List-3/List-4 CSR."""
    acc = bool(accumulate)
    return _spec(
        _tk.taylor_list34_csr_cpu_kernel,
        lambda k, s: s.parallel(k.t).simd(k.r if acc else k.r[1]),
        dt,
        accumulate=acc,
    )


def _spec_bessel_m2e_azimuthal_tiled(
    dt: np.dtype[Any], tile_b: int = 8, *, use_l1_pack: bool = False
) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for tiled Bessel azimuthal M2E."""
    return _spec(
        _ck.taylor_bessel_m2e_azimuthal_tiled_cpu_kernel,
        _par_simd("g", "bi", "bi2"),
        dt,
        tile_b=int(tile_b),
        use_l1_pack=bool(use_l1_pack),
    )


def _spec_bessel_e2l_radial_tiled(
    dt: np.dtype[Any],
    accumulate: bool,
    tile_b: int = 8,
    *,
    neg_odd: bool = True,
) -> tuple[Any, Any]:
    """Return ``(kernel, schedule_fn)`` for tiled Bessel radial E2L."""
    return _spec(
        _ck.taylor_bessel_e2l_radial_tiled_cpu_kernel,
        _par_simd("g", "bi", "bi2"),
        dt,
        tile_b=int(tile_b),
        accumulate=bool(accumulate),
        neg_odd=bool(neg_odd),
    )


def _sched_from_spec(spec: tuple[Any, Any]) -> Schedule:
    """Build a Native-C :class:`loopty.Schedule` from a ``(kernel, fn)`` spec."""
    k, fn = spec
    return fn(Schedule(k, target="c"))


def _sched_ftz(spec: tuple[Any, Any], dt: np.dtype[Any]) -> Schedule:
    """Build a Native-C schedule with scoped FP32 FTZ enabled."""
    return _with_ftz_if_f32(_sched_from_spec(spec), dt)


def _compile_from_spec(spec: tuple[Any, Any]) -> NativeCKernel:
    """Compile a single spec via :func:`compile_native_c_kernel`."""
    k, fn = spec
    return compile_native_c_kernel(k, fn)


def all_taylor_native_c_schedules(dtype: Any = np.float64) -> tuple[Schedule, ...]:
    """Return every Native-C ``Schedule`` used by :mod:`taylor_m2l`."""
    from volumential.fmm.taylor_m2l._helmholtz_exp import (
        all_helmholtz_prop_native_c_schedules,
    )

    dt = np.dtype(dtype)
    prop_scheds = tuple(s for _, s in all_helmholtz_prop_native_c_schedules(dt))
    specs = (
        _spec_p2m(dt),
        _spec_octant_wh_fwd(dt),
        _spec_m2m_wh(dt, False),
        _spec_m2m_wh(dt, True),
        _spec_l2l_wh(dt),
        _spec_octant_wh_bwd(dt),
        _spec_l2p(dt, False),
        _spec_l2p(dt, True),
        _spec_l2p_contig(dt, False),
        _spec_l2p_contig(dt, True),
        _spec_p2m_contig(dt),
        _spec_scatter_pot_ow(dt),
        _spec_sparse_apply(dt, False),
        _spec_sparse_apply(dt, True),
        _spec_t2e_radial(dt, False),
        _spec_t2e_radial(dt, True),
        _spec_t2e_radial_fast(dt),
        _spec_t2e_bessel_radial(dt),
        _spec_t2e_azimuthal(dt),
        _spec_t2e_azimuthal_ring(dt),
        _spec_t2e_azimuthal_tiled(dt, 8),
        _spec_e2e_sep(dt),
        _spec_e2e_sep_fp16(),
        _spec_e2e_bih_sep(dt),
        _spec_e2e_precomp(dt),
        _spec_e2e_precomp_fp16(),
        _spec_e2e_bih_precomp(dt),
        _spec_bih_monopole(dt),
        _spec_e2e_merge(dt),
        _spec_e2e_split_z(dt),
        _spec_e2e_split_y(dt),
        _spec_e2t_azimuthal(dt),
        _spec_e2t_azimuthal_ring(dt),
        _spec_e2t_azimuthal_tiled(dt, 8),
        _spec_e2t_radial(dt, False),
        _spec_e2t_radial(dt, True),
        _spec_e2t_radial_fast(dt),
        _spec_e2t_bessel_radial(dt, False),
        _spec_e2t_bessel_radial(dt, True),
        _spec_dense_matvec(dt, False),
        _spec_dense_matvec(dt, True),
        _spec_dense_matvec_complex(dt, False),
        _spec_dense_matvec_complex(dt, True),
        _spec_svd_m2l(dt),
        _spec_svd_m2l_complex(dt),
        _spec_list34(dt, False),
        _spec_list34(dt, True),
        _spec_gather_weights(dt),
        _spec_scatter_pot(dt),
        _spec_bessel_wigner_axpy(dt, False),
        _spec_bessel_wigner_axpy(dt, True),
        _spec_bessel_m2e_radial_tiled(dt, 8),
        _spec_bessel_m2e_azimuthal_tiled(dt, 8),
        _spec_bessel_e2l_azimuthal_tiled(dt, 8),
        _spec_bessel_e2l_radial_tiled(dt, False, 8),
        _spec_bessel_e2l_radial_tiled(dt, True, 8),
        _spec_rsr_cyclic_m2m(dt, 8),
        _spec_rsr_cyclic_m2m(dt, 1),
        _spec_rsr_cyclic_l2l(dt, 8),
        _spec_rsr_cyclic_l2l(dt, 1),
    )
    return (*(_sched_from_spec(sp) for sp in specs), *prop_scheds)


def _build_bundle(
    name: str,
    dt_str: str,
    spec_map: dict[str, tuple[Any, Any]],
    *,
    ftz: bool = True,
) -> dict[str, _StageKernelHandle]:
    """Compile *spec_map* into one single-``cc`` ``StageBundle``."""
    dt = np.dtype(dt_str)
    fn = (lambda sp: _sched_ftz(sp, dt)) if ftz else _sched_from_spec
    return _compile_stage_bundle(
        f"{name}_{dt.name}", {k: fn(sp) for k, sp in spec_map.items()}
    )


@lru_cache(maxsize=8)
def _hierarchy_bundle(dt_str: str) -> dict[str, _StageKernelHandle]:
    """Compile P2M/M2M/L2L/L2P/List34 hierarchy stages in 1 ``cc`` call."""
    dt = np.dtype(dt_str)
    stages = {
        "p2m": _sched_from_spec(_spec_p2m(dt)),
        "p2m_contig": _sched_from_spec(_spec_p2m_contig(dt)),
        "l2p_False": _sched_from_spec(_spec_l2p(dt, False)),
        "l2p_True": _sched_from_spec(_spec_l2p(dt, True)),
        "l2p_contig_False": _sched_from_spec(_spec_l2p_contig(dt, False)),
        "l2p_contig_True": _sched_from_spec(_spec_l2p_contig(dt, True)),
        "gather_weights": _sched_from_spec(_spec_gather_weights(dt)),
        "scatter_pot": _sched_from_spec(_spec_scatter_pot(dt)),
        "scatter_pot_ow": _sched_from_spec(_spec_scatter_pot_ow(dt)),
        "octant_wh_fwd": _sched_from_spec(_spec_octant_wh_fwd(dt)),
        "m2m_wh_False": _sched_from_spec(_spec_m2m_wh(dt, False)),
        "m2m_wh_True": _sched_from_spec(_spec_m2m_wh(dt, True)),
        "l2l_wh": _sched_from_spec(_spec_l2l_wh(dt)),
        "octant_wh_bwd": _sched_from_spec(_spec_octant_wh_bwd(dt)),
        "list34_False": _sched_ftz(_spec_list34(dt, False), dt),
        "list34_True": _sched_ftz(_spec_list34(dt, True), dt),
    }
    return _compile_stage_bundle(f"taylor_hierarchy_{dt.name}", stages)


@lru_cache(maxsize=8)
def _monomial_m2l_bundle(dt_str: str) -> dict[str, _StageKernelHandle]:
    """Compile all monomial-exp M2L stages for one dtype in 1 ``cc`` call."""
    dt = np.dtype(dt_str)
    specs: dict[str, tuple[Any, Any]] = {
        "sparse_apply_False": _spec_sparse_apply(dt, False),
        "sparse_apply_True": _spec_sparse_apply(dt, True),
        "t2e_radial_False": _spec_t2e_radial(dt, False),
        "t2e_radial_True": _spec_t2e_radial(dt, True),
        "t2e_radial_fast": _spec_t2e_radial_fast(dt),
        "t2e_azimuthal": _spec_t2e_azimuthal(dt),
        "t2e_azimuthal_ring": _spec_t2e_azimuthal_ring(dt),
        "t2e_azimuthal_tiled_8": _spec_t2e_azimuthal_tiled(dt, 8),
        "e2e_sep": _spec_e2e_sep(dt),
        "e2e_precomp": _spec_e2e_precomp(dt),
        "e2e_bih_sep": _spec_e2e_bih_sep(dt),
        "e2e_bih_precomp": _spec_e2e_bih_precomp(dt),
        "bih_monopole": _spec_bih_monopole(dt),
        "e2e_merge": _spec_e2e_merge(dt),
        "e2e_split_z": _spec_e2e_split_z(dt),
        "e2e_split_y": _spec_e2e_split_y(dt),
        "e2t_azimuthal": _spec_e2t_azimuthal(dt),
        "e2t_azimuthal_ring": _spec_e2t_azimuthal_ring(dt),
        "e2t_azimuthal_tiled_8": _spec_e2t_azimuthal_tiled(dt, 8),
        "e2t_radial_False": _spec_e2t_radial(dt, False),
        "e2t_radial_True": _spec_e2t_radial(dt, True),
        "e2t_radial_fast": _spec_e2t_radial_fast(dt),
    }
    if dt == np.dtype(np.float32):
        specs["e2e_precomp_fp16"] = _spec_e2e_precomp_fp16()
        specs["e2e_sep_fp16"] = _spec_e2e_sep_fp16()
    return _build_bundle("taylor_monomial_m2l", dt_str, specs)


@lru_cache(maxsize=8)
def _bessel_m2l_bundle(dt_str: str) -> dict[str, _StageKernelHandle]:
    """Compile all SO(3) Bessel M2L stages for one dtype in 1 ``cc`` call."""
    dt = np.dtype(dt_str)
    return _build_bundle(
        "taylor_bessel_m2l",
        dt_str,
        {
            "t2e_bessel_radial": _spec_t2e_bessel_radial(dt),
            "e2t_bessel_radial_False": _spec_e2t_bessel_radial(dt, False),
            "e2t_bessel_radial_True": _spec_e2t_bessel_radial(dt, True),
            "bessel_wigner_False": _spec_bessel_wigner_axpy(dt, False),
            "bessel_wigner_True": _spec_bessel_wigner_axpy(dt, True),
            "bessel_m2e_rad_t8": _spec_bessel_m2e_radial_tiled(dt, 8),
            "bessel_m2e_az_t8": _spec_bessel_m2e_azimuthal_tiled(dt, 8),
            "bessel_e2l_az_t8": _spec_bessel_e2l_azimuthal_tiled(dt, 8),
            "bessel_e2l_rad_t8_False": _spec_bessel_e2l_radial_tiled(dt, False, 8),
            "bessel_e2l_rad_t8_True": _spec_bessel_e2l_radial_tiled(dt, True, 8),
        },
    )


@lru_cache(maxsize=8)
def _rsr_bundle(dt_str: str) -> dict[str, _StageKernelHandle]:
    """Compile fused cyclic RSR M2M & L2L (bulk 8 & tail 1) in 1 ``cc`` call."""
    dt = np.dtype(dt_str)
    return _build_bundle(
        "taylor_rsr",
        dt_str,
        {
            "rsr_m2m_8": _spec_rsr_cyclic_m2m(dt, 8),
            "rsr_m2m_1": _spec_rsr_cyclic_m2m(dt, 1),
            "rsr_l2l_8": _spec_rsr_cyclic_l2l(dt, 8),
            "rsr_l2l_1": _spec_rsr_cyclic_l2l(dt, 1),
        },
    )


@lru_cache(maxsize=8)
def _svd_m2l_bundle(dt_str: str) -> dict[str, _StageKernelHandle]:
    """Compile real & complex SVD M2L stages for one dtype in 1 ``cc`` call."""
    dt = np.dtype(dt_str)
    return _build_bundle(
        "taylor_svd_m2l",
        dt_str,
        {
            "dense_matvec_False": _spec_dense_matvec(dt, False),
            "dense_matvec_True": _spec_dense_matvec(dt, True),
            "dense_matvec_c_False": _spec_dense_matvec_complex(dt, False),
            "dense_matvec_c_True": _spec_dense_matvec_complex(dt, True),
            "svd_m2l": _spec_svd_m2l(dt),
            "svd_m2l_complex": _spec_svd_m2l_complex(dt),
        },
    )


_ALL_BUNDLES = (
    _hierarchy_bundle,
    _monomial_m2l_bundle,
    _bessel_m2l_bundle,
    _rsr_bundle,
    _svd_m2l_bundle,
)


def _attach_cache_clear(fn: Any, bundle_fn: Callable[..., Any]) -> Any:
    """Attach ``cache_clear()`` clearing *bundle_fn* and Loopty's memory cache."""

    def _clear() -> None:
        bundle_fn.cache_clear()
        clear_c_cache_memory()

    fn.cache_clear = _clear
    return fn


def _knl_get(bundle_fn: Callable[[str], Any], key: str) -> Callable[[str], Any]:
    """Return a 1-arg ``dt_str -> StageKernelHandle`` accessor."""

    def _get(dt_str: str) -> _StageKernelHandle:
        return bundle_fn(dt_str)[key]

    return _get


def _knl_flag(
    bundle_fn: Callable[[str], Any], prefix: str
) -> Callable[[str, bool], Any]:
    """Return a 2-arg ``(dt_str, flag) -> StageKernelHandle`` accessor."""

    def _get(dt_str: str, flag: bool) -> _StageKernelHandle:
        return bundle_fn(dt_str)[f"{prefix}_{bool(flag)}"]

    return _get


def _knl_tiled(
    bundle_fn: Callable[[str], Any],
    bkey: str,
    kind: str,
    bundled_tiles: tuple[int, ...] = (8,),
) -> Callable[..., Any]:
    """Return a tiled ``(dt_str, tile=8)`` accessor backed by *bundle_fn*."""

    def _get(dt_str: str, tile: int = 8) -> Any:
        t = int(tile)
        if t in bundled_tiles:
            k = f"{bkey}_{t}" if len(bundled_tiles) > 1 else bkey
            return bundle_fn(dt_str)[k]
        return _tiled_custom(kind, dt_str, t)

    return _get


@lru_cache(maxsize=16)
def _tiled_custom(
    kind: str, dt_str: str, tile_sz: int, accumulate: bool = False
) -> NativeCKernel:
    """Compile a non-default tile-size kernel on demand."""
    dt = np.dtype(dt_str)
    spec_map: dict[str, Callable[[], tuple[Any, Any]]] = {
        "t2e_az": lambda: _spec_t2e_azimuthal_tiled(dt, tile_sz),
        "e2t_az": lambda: _spec_e2t_azimuthal_tiled(dt, tile_sz),
        "m2e_rad": lambda: _spec_bessel_m2e_radial_tiled(dt, tile_sz),
        "m2e_az": lambda: _spec_bessel_m2e_azimuthal_tiled(dt, tile_sz),
        "e2l_az": lambda: _spec_bessel_e2l_azimuthal_tiled(dt, tile_sz),
        "e2l_rad": lambda: _spec_bessel_e2l_radial_tiled(dt, accumulate, tile_sz),
        "rsr_m2m": lambda: _spec_rsr_cyclic_m2m(dt, tile_sz),
        "rsr_l2l": lambda: _spec_rsr_cyclic_l2l(dt, tile_sz),
    }
    return _compile_from_spec(spec_map[kind]())


_p2m_knl = _knl_get(_hierarchy_bundle, "p2m")
_octant_wh_fwd_knl = _knl_get(_hierarchy_bundle, "octant_wh_fwd")
_m2m_wh_knl = _knl_flag(_hierarchy_bundle, "m2m_wh")
_l2l_wh_knl = _knl_get(_hierarchy_bundle, "l2l_wh")
_octant_wh_bwd_knl = _knl_get(_hierarchy_bundle, "octant_wh_bwd")
_l2p_knl = _knl_flag(_hierarchy_bundle, "l2p")
_l2p_contig_knl = _knl_flag(_hierarchy_bundle, "l2p_contig")
_p2m_contig_knl = _knl_get(_hierarchy_bundle, "p2m_contig")
_scatter_pot_ow_knl = _knl_get(_hierarchy_bundle, "scatter_pot_ow")
_list34_knl = _knl_flag(_hierarchy_bundle, "list34")
_gather_weights_knl = _knl_get(_hierarchy_bundle, "gather_weights")
_scatter_pot_knl = _knl_get(_hierarchy_bundle, "scatter_pot")

_sparse_apply_knl = _attach_cache_clear(
    _knl_flag(_monomial_m2l_bundle, "sparse_apply"), _monomial_m2l_bundle
)
_t2e_radial_knl = _knl_flag(_monomial_m2l_bundle, "t2e_radial")
_t2e_radial_fast_knl = _knl_get(_monomial_m2l_bundle, "t2e_radial_fast")
_t2e_azimuthal_knl = _knl_get(_monomial_m2l_bundle, "t2e_azimuthal")
_t2e_azimuthal_ring_knl = _knl_get(_monomial_m2l_bundle, "t2e_azimuthal_ring")
_e2e_sep_knl = _knl_get(_monomial_m2l_bundle, "e2e_sep")
_e2e_precomp_knl = _knl_get(_monomial_m2l_bundle, "e2e_precomp")
_e2e_bih_precomp_knl = _knl_get(_monomial_m2l_bundle, "e2e_bih_precomp")
_e2e_bih_sep_knl = _knl_get(_monomial_m2l_bundle, "e2e_bih_sep")
_bih_monopole_knl = _knl_get(_monomial_m2l_bundle, "bih_monopole")
_e2e_merge_knl = _knl_get(_monomial_m2l_bundle, "e2e_merge")
_e2e_split_z_knl = _knl_get(_monomial_m2l_bundle, "e2e_split_z")
_e2e_split_y_knl = _knl_get(_monomial_m2l_bundle, "e2e_split_y")
_e2t_azimuthal_knl = _knl_get(_monomial_m2l_bundle, "e2t_azimuthal")
_e2t_azimuthal_ring_knl = _knl_get(_monomial_m2l_bundle, "e2t_azimuthal_ring")
_e2t_radial_knl = _knl_flag(_monomial_m2l_bundle, "e2t_radial")
_e2t_radial_fast_knl = _knl_get(_monomial_m2l_bundle, "e2t_radial_fast")

_t2e_bessel_radial_knl = _knl_get(_bessel_m2l_bundle, "t2e_bessel_radial")
_e2t_bessel_radial_knl = _knl_flag(_bessel_m2l_bundle, "e2t_bessel_radial")
_bessel_wigner_axpy_knl = _knl_flag(_bessel_m2l_bundle, "bessel_wigner")

_dense_matvec_knl = _knl_flag(_svd_m2l_bundle, "dense_matvec")
_dense_matvec_complex_knl = _knl_flag(_svd_m2l_bundle, "dense_matvec_c")
_svd_m2l_knl = _knl_get(_svd_m2l_bundle, "svd_m2l")
_svd_m2l_complex_knl = _knl_get(_svd_m2l_bundle, "svd_m2l_complex")

_t2e_azimuthal_tiled_knl = _knl_tiled(
    _monomial_m2l_bundle, "t2e_azimuthal_tiled_8", "t2e_az"
)
_e2t_azimuthal_tiled_knl = _knl_tiled(
    _monomial_m2l_bundle, "e2t_azimuthal_tiled_8", "e2t_az"
)
_bessel_m2e_rad_tiled_knl = _knl_tiled(
    _bessel_m2l_bundle, "bessel_m2e_rad_t8", "m2e_rad"
)
_bessel_m2e_az_tiled_knl = _knl_tiled(
    _bessel_m2l_bundle, "bessel_m2e_az_t8", "m2e_az"
)
_bessel_e2l_az_tiled_knl = _knl_tiled(
    _bessel_m2l_bundle, "bessel_e2l_az_t8", "e2l_az"
)
_rsr_cyclic_m2m_knl = _knl_tiled(_rsr_bundle, "rsr_m2m", "rsr_m2m", (1, 8))
_rsr_cyclic_l2l_knl = _knl_tiled(_rsr_bundle, "rsr_l2l", "rsr_l2l", (1, 8))


def _bessel_e2l_rad_tiled_knl(dt_str: str, accumulate: bool, tile_b: int = 8) -> Any:
    """Return bundled (``tile_b=8``) or custom tiled Bessel radial E2L."""
    return (
        _bessel_m2l_bundle(dt_str)[f"bessel_e2l_rad_t8_{bool(accumulate)}"]
        if int(tile_b) == 8
        else _tiled_custom("e2l_rad", dt_str, int(tile_b), bool(accumulate))
    )


def _e2e_precomp_fp16_knl() -> _StageKernelHandle:
    """Return bundled FP16-storage precomputed E2E kernel handle."""
    return _monomial_m2l_bundle(np.dtype(np.float32).str)["e2e_precomp_fp16"]


def _e2e_sep_fp16_knl() -> _StageKernelHandle:
    """Return bundled FP16-storage separable E2E kernel handle."""
    return _monomial_m2l_bundle(np.dtype(np.float32).str)["e2e_sep_fp16"]


def clear_taylor_native_c_cache() -> None:
    """Clear all cached compiled Native-C schedules and operator caches."""
    from volumential.fmm.taylor_m2l._helmholtz_exp import (
        clear_helmholtz_prop_caches,
    )

    for obj in list(globals().values()):
        if type(obj).__name__ == "_lru_cache_wrapper":
            obj.cache_clear()
    clear_c_cache_memory()
    clear_helmholtz_prop_caches()
    for mod_name in (
        "volumential.fmm.taylor_m2l.recurrence_basis",
        "volumential.fmm.taylor_m2l.rsr_m2m",
        "volumential.fmm.taylor_m2l.legendre_basis",
        "volumential.fmm.taylor_m2l.operators",
        "volumential.fmm.pde_recurrence.compiled_kernels",
    ):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        for obj in list(vars(mod).values()):
            if type(obj).__name__ == "_lru_cache_wrapper":
                obj.cache_clear()
