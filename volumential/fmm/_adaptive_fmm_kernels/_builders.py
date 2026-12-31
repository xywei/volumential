# SPDX-License-Identifier: MIT
"""Kernel registry, multi-target schedule builders, and dense AOT specs."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule

import volumential._runtime.native_c_backend as _ncb
from volumential.fmm._adaptive_fmm_kernels import (
    _common as _c,
    _fmm2d as _k2,
    _fmm3d_near_l2p as _k3n,
    _fmm3d_upward_m2l as _k3u,
    _p2p_list1 as _kp,
)


_KERNEL_SPECS: dict[str, tuple[Any, str, int | None]] = {
    "direct_p2p_3d": (_kp.direct_p2p_3d_kernel, "i", None),
    "direct_p2p_2d_laplace": (_kp.direct_p2p_2d_laplace_kernel, "i", None),
    "list1_p2p_3d_laplace_chg_pg2": (_kp.list1_p2p_3d_chg_kernel, "ta", 0),
    "list1_p2p_3d_laplace_full": (_kp.list1_p2p_3d_full_kernel, "ta", 0),
    "list1_p2p_3d_yukawa_ss_chg_pg2": (_kp.list1_p2p_3d_chg_kernel, "ta", 1),
    "list1_p2p_3d_yukawa_ss_full": (_kp.list1_p2p_3d_full_kernel, "ta", 1),
    "list1_p2p_3d_yukawa_exact_full": (_kp.list1_p2p_3d_full_kernel, "ta", 2),
    "list1_p2p_2d_laplace_chg_pg2": (
        _kp.list1_p2p_2d_laplace_chg_pg2_kernel, "li", None
    ),
    "list1_p2p_2d_laplace_full": (_kp.list1_p2p_2d_laplace_full_kernel, "li", None),
    "fmm3d_p2m_laplace_chg": (_k3u.fmm3d_p2m_chg_kernel, "li", None),
    "fmm3d_apply_diff_add": (_k3u.fmm3d_apply_diff_add_kernel, "li", None),
    "fmm3d_p2m_yukawa_chg": (_k3u.fmm3d_p2m_chg_kernel, "li", None),
    "fmm3d_p2m_yukawa_full": (_k3u.fmm3d_p2m_yukawa_full_kernel, "li", None),
    "fmm3d_m2m_level": (_k3u.fmm3d_m2m_level_kernel, "bi", None),
    "fmm3d_l2l_level": (_k3u.fmm3d_l2l_level_kernel, "bi", None),
    "fmm3d_wigner_rot": (_k3u.fmm3d_wigner_rot_kernel, "bi", None),
    "fmm3d_m2e_rad": (_k3u.fmm3d_m2e_rad_kernel, "si", None),
    "fmm3d_m2e_az": (_k3u.fmm3d_m2e_az_kernel, "si", None),
    "fmm3d_e2e_cone": (_k3u.fmm3d_e2e_cone_kernel, "ti", None),
    "fmm3d_e2l_az": (_k3u.fmm3d_e2l_az_kernel, "ti", None),
    "fmm3d_e2l_rad": (_k3u.fmm3d_e2l_rad_kernel, "ti", None),
    "fmm3d_list3_m2p": (_k3n.fmm3d_list3_m2p_kernel, "pid", None),
    "fmm3d_list4_p2l": (_k3n.fmm3d_list4_p2l_kernel, "pid", None),
    "fmm3d_diff_t_pack": (_k3n.fmm3d_diff_t_pack_kernel, "li", None),
    "fmm3d_l2p_laplace_pg1": (_k3n.fmm3d_l2p_laplace_pg1_kernel, "li", None),
    "fmm3d_l2p_laplace_pg2": (_k3n.fmm3d_l2p_laplace_pg2_kernel, "li", None),
    "fmm3d_l2p_yukawa_pg2": (_k3n.fmm3d_l2p_yukawa_pg2_kernel, "li", None),
    "lap2d_p2m": (_k2.lap2d_p2m_kernel, "li", None),
    "lap2d_list3_m2p": (_k2.lap2d_list3_m2p_kernel, "ta", None),
    "lap2d_list4_p2l": (_k2.lap2d_list4_p2l_kernel, "bi", None),
    "lap2d_l2p": (_k2.lap2d_l2p_kernel, "li", None),
    "bessel2d_m2m_l2l_level": (_k2.bessel2d_m2m_l2l_level_kernel, "bi", None),
    "bessel2d_m2l_level": (_k2.bessel2d_m2l_level_kernel, "bi", None),
}
_ADAPTIVE_FMM_KERNELS: dict[str, Any] = {k: v[0] for k, v in _KERNEL_SPECS.items()}
_PAR_LOOP_BY_KIND: dict[str, str] = {k: v[1] for k, v in _KERNEL_SPECS.items()}

_YUK_ORD = {"fmm3d_p2m_yukawa_chg", "fmm3d_p2m_yukawa_full", "fmm3d_l2p_yukawa_pg2"}
_LAP2D_ORD = {"lap2d_p2m", "lap2d_list3_m2p", "lap2d_list4_p2l", "lap2d_l2p"}
_ORD_KINDS = _YUK_ORD | _LAP2D_ORD | {
    "fmm3d_p2m_laplace_chg", "fmm3d_l2p_laplace_pg1",
    "fmm3d_l2p_laplace_pg2", "fmm3d_list3_m2p", "fmm3d_list4_p2l",
}


def _specialize_adaptive_fmm_kernel(
    kind: str, dtype_str: str = "<f8", *,
    is_yukawa: bool = False, n_sq: int = 6, quad_id: int = 0,
) -> Any:
    """Specialize one adaptive FMM ``@kernel`` for dtype and static flags."""
    if kind not in _KERNEL_SPECS:
        raise ValueError(f"Unknown adaptive FMM kernel kind: {kind!r}")
    base, _par, l1_mode = _KERNEL_SPECS[kind]
    dt = np.dtype(dtype_str)
    if l1_mode is not None:
        return base.specialize(
            T_af=dt, kernel_mode=l1_mode,
            is_f64=(dt == np.dtype(np.float64)), n_sq=int(n_sq),
        )
    if kind in ("fmm3d_p2m_laplace_chg", "fmm3d_p2m_yukawa_chg"):
        return base.specialize(T_af=dt, is_yukawa=(kind == "fmm3d_p2m_yukawa_chg"))
    if kind in ("direct_p2p_3d", "fmm3d_list3_m2p", "fmm3d_list4_p2l"):
        return base.specialize(T_af=dt, is_yukawa=bool(is_yukawa))
    if kind == "bessel2d_m2m_l2l_level":
        return base.specialize(T_af=dt, quad_id=int(quad_id))
    return base.specialize(T_af=dt)


def _apply_adaptive_fmm_assumptions(
    sched: Schedule, kern: Any, kind: str, *, target: str = "c",
) -> Schedule:
    """Attach exact affine assumptions needed for ISL discharge and OpenCL."""
    if kind in _ORD_KINDS:
        cond = (kern.n_ord1_af == kern.n_ord_af + 1) & (kern.n_ord_af >= 1)
        if kind == "fmm3d_p2m_laplace_chg":
            cond = cond & (kern.n_mil_af >= 1)
        elif kind in _YUK_ORD:
            cond = cond & (kern.n_mil_af >= kern.n_ord1_af)
        if target == "opencl":
            cond = cond & (kern.n_ord_af <= (68 if kind in _LAP2D_ORD else 34))
            if kind in _YUK_ORD:
                cond = cond & (kern.n_mil_af <= 160)
            if hasattr(kern, "n_sh_af"):
                cond = cond & (kern.n_sh_af <= 1225)
        return sched.assume(cond)
    if target == "opencl":
        if kind in ("fmm3d_m2m_level", "fmm3d_l2l_level"):
            return sched.assume(kern.n_sh_af <= 1225)
        if kind == "bessel2d_m2l_level":
            return sched.assume(kern.n_m2d_af <= 135)
    return sched


@lru_cache(maxsize=256)
def adaptive_fmm_schedule(
    kind: str, dtype_str: str = "<f8", *, target: str = "c",
    is_yukawa: bool = False, n_sq: int = 6, quad_id: int = 0, parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule`."""
    k = _specialize_adaptive_fmm_kernel(
        kind, dtype_str, is_yukawa=is_yukawa, n_sq=n_sq, quad_id=quad_id
    )
    s = _apply_adaptive_fmm_assumptions(
        Schedule(k, target=target), k, kind, target=target
    )
    return _c._finish_schedule(s, _PAR_LOOP_BY_KIND[kind], target, parallel)


@lru_cache(maxsize=256)
def native_c_adaptive_fmm_kernel(
    kind: str, dtype_str: str = "<f8", *,
    is_yukawa: bool = False, n_sq: int = 6, quad_id: int = 0, parallel: bool = True,
) -> _ncb.NativeCKernel:
    """Compile and cache one Native-C adaptive FMM Loopty kernel."""
    k = _specialize_adaptive_fmm_kernel(
        kind, dtype_str, is_yukawa=is_yukawa, n_sq=n_sq, quad_id=quad_id
    )
    return _ncb.compile_native_c_kernel(
        k,
        lambda s: _c._finish_schedule(
            _apply_adaptive_fmm_assumptions(s, k, kind, target="c"),
            _PAR_LOOP_BY_KIND[kind], "c", parallel,
        ),
    ).auto_checking_once()


def build_adaptive_fmm_aot_kernels(target: str = "c") -> dict[str, Schedule]:
    """Return dense checked Loopty AOT schedules for ``volumential._native``."""
    eff = "c" if target in ("c", "native") else target
    m2m = "bessel2d_m2m_l2l_level"
    specs = (
        ("adaptive_direct_3d_lap", "direct_p2p_3d", {"is_yukawa": False}),
        ("adaptive_direct_3d_yuk", "direct_p2p_3d", {"is_yukawa": True}),
        ("adaptive_direct_2d_lap", "direct_p2p_2d_laplace", {}),
        *((f"adaptive_bessel2d_trans_q{q}", m2m, {"quad_id": q}) for q in range(4)),
    )
    return {
        nm: adaptive_fmm_schedule(k, "<f8", target=eff, **kw) for nm, k, kw in specs
    }


def build_adaptive_fmm_external_modules(target: str = "c") -> tuple[Any, ...]:
    """Return empty tuple: all adaptive FMM stages are pure Loopty kernels."""
    _ = target
    return ()
