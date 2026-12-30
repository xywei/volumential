# SPDX-License-Identifier: MIT
"""Kernel registry, multi-target schedule builders, and dense AOT specs."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential.fmm._adaptive_fmm_kernels._fmm2d import (
    bessel2d_m2l_level_kernel,
    bessel2d_m2m_l2l_level_kernel,
    lap2d_l2p_kernel,
    lap2d_list3_m2p_kernel,
    lap2d_list4_p2l_kernel,
    lap2d_p2m_kernel,
)
from volumential.fmm._adaptive_fmm_kernels._fmm3d_near_l2p import (
    fmm3d_diff_t_pack_kernel,
    fmm3d_l2p_laplace_pg1_kernel,
    fmm3d_l2p_laplace_pg2_kernel,
    fmm3d_l2p_yukawa_pg2_kernel,
    fmm3d_list3_m2p_kernel,
    fmm3d_list4_p2l_kernel,
)
from volumential.fmm._adaptive_fmm_kernels._fmm3d_upward_m2l import (
    fmm3d_apply_diff_add_kernel,
    fmm3d_e2e_cone_kernel,
    fmm3d_e2l_az_kernel,
    fmm3d_e2l_rad_kernel,
    fmm3d_l2l_level_kernel,
    fmm3d_m2e_az_kernel,
    fmm3d_m2e_rad_kernel,
    fmm3d_m2m_level_kernel,
    fmm3d_p2m_laplace_chg_kernel,
    fmm3d_p2m_yukawa_chg_kernel,
    fmm3d_p2m_yukawa_full_kernel,
    fmm3d_wigner_rot_kernel,
)
from volumential.fmm._adaptive_fmm_kernels._p2p_list1 import (
    direct_p2p_2d_laplace_kernel,
    direct_p2p_3d_kernel,
    list1_p2p_2d_laplace_chg_pg2_kernel,
    list1_p2p_2d_laplace_full_kernel,
    list1_p2p_3d_laplace_chg_pg2_kernel,
    list1_p2p_3d_laplace_full_kernel,
    list1_p2p_3d_yukawa_exact_full_kernel,
    list1_p2p_3d_yukawa_ss_chg_pg2_kernel,
    list1_p2p_3d_yukawa_ss_full_kernel,
)


# ---------------------------------------------------------------------------
# 6. Kernel Registry, Multi-Target Schedule Builders & Native-C Cache
# ---------------------------------------------------------------------------

_ADAPTIVE_FMM_KERNELS: dict[str, Any] = {
    "direct_p2p_3d": direct_p2p_3d_kernel,
    "direct_p2p_2d_laplace": direct_p2p_2d_laplace_kernel,
    "list1_p2p_3d_laplace_chg_pg2": list1_p2p_3d_laplace_chg_pg2_kernel,
    "list1_p2p_3d_laplace_full": list1_p2p_3d_laplace_full_kernel,
    "list1_p2p_3d_yukawa_ss_chg_pg2": list1_p2p_3d_yukawa_ss_chg_pg2_kernel,
    "list1_p2p_3d_yukawa_ss_full": list1_p2p_3d_yukawa_ss_full_kernel,
    "list1_p2p_3d_yukawa_exact_full": list1_p2p_3d_yukawa_exact_full_kernel,
    "list1_p2p_2d_laplace_chg_pg2": list1_p2p_2d_laplace_chg_pg2_kernel,
    "list1_p2p_2d_laplace_full": list1_p2p_2d_laplace_full_kernel,
    "fmm3d_p2m_laplace_chg": fmm3d_p2m_laplace_chg_kernel,
    "fmm3d_apply_diff_add": fmm3d_apply_diff_add_kernel,
    "fmm3d_p2m_yukawa_chg": fmm3d_p2m_yukawa_chg_kernel,
    "fmm3d_p2m_yukawa_full": fmm3d_p2m_yukawa_full_kernel,
    "fmm3d_m2m_level": fmm3d_m2m_level_kernel,
    "fmm3d_l2l_level": fmm3d_l2l_level_kernel,
    "fmm3d_wigner_rot": fmm3d_wigner_rot_kernel,
    "fmm3d_m2e_rad": fmm3d_m2e_rad_kernel,
    "fmm3d_m2e_az": fmm3d_m2e_az_kernel,
    "fmm3d_e2e_cone": fmm3d_e2e_cone_kernel,
    "fmm3d_e2l_az": fmm3d_e2l_az_kernel,
    "fmm3d_e2l_rad": fmm3d_e2l_rad_kernel,
    "fmm3d_list3_m2p": fmm3d_list3_m2p_kernel,
    "fmm3d_list4_p2l": fmm3d_list4_p2l_kernel,
    "fmm3d_diff_t_pack": fmm3d_diff_t_pack_kernel,
    "fmm3d_l2p_laplace_pg1": fmm3d_l2p_laplace_pg1_kernel,
    "fmm3d_l2p_laplace_pg2": fmm3d_l2p_laplace_pg2_kernel,
    "fmm3d_l2p_yukawa_pg2": fmm3d_l2p_yukawa_pg2_kernel,
    "lap2d_p2m": lap2d_p2m_kernel,
    "lap2d_list3_m2p": lap2d_list3_m2p_kernel,
    "lap2d_list4_p2l": lap2d_list4_p2l_kernel,
    "lap2d_l2p": lap2d_l2p_kernel,
    "bessel2d_m2m_l2l_level": bessel2d_m2m_l2l_level_kernel,
    "bessel2d_m2l_level": bessel2d_m2l_level_kernel,
}

_PAR_LOOP_BY_KIND: dict[str, str] = {
    "direct_p2p_3d": "i",
    "direct_p2p_2d_laplace": "i",
    "list1_p2p_3d_laplace_chg_pg2": "ta",
    "list1_p2p_3d_laplace_full": "ta",
    "list1_p2p_3d_yukawa_ss_chg_pg2": "ta",
    "list1_p2p_3d_yukawa_ss_full": "ta",
    "list1_p2p_3d_yukawa_exact_full": "ta",
    "list1_p2p_2d_laplace_chg_pg2": "li",
    "list1_p2p_2d_laplace_full": "li",
    "fmm3d_p2m_laplace_chg": "li",
    "fmm3d_apply_diff_add": "li",
    "fmm3d_p2m_yukawa_chg": "li",
    "fmm3d_p2m_yukawa_full": "li",
    "fmm3d_m2m_level": "bi",
    "fmm3d_l2l_level": "bi",
    "fmm3d_wigner_rot": "bi",
    "fmm3d_m2e_rad": "si",
    "fmm3d_m2e_az": "si",
    "fmm3d_e2e_cone": "ti",
    "fmm3d_e2l_az": "ti",
    "fmm3d_e2l_rad": "ti",
    "fmm3d_list3_m2p": "pid",
    "fmm3d_list4_p2l": "pid",
    "fmm3d_diff_t_pack": "li",
    "fmm3d_l2p_laplace_pg1": "li",
    "fmm3d_l2p_laplace_pg2": "li",
    "fmm3d_l2p_yukawa_pg2": "li",
    "lap2d_p2m": "li",
    "lap2d_list3_m2p": "ta",
    "lap2d_list4_p2l": "bi",
    "lap2d_l2p": "li",
    "bessel2d_m2m_l2l_level": "bi",
    "bessel2d_m2l_level": "bi",
}


def _specialize_adaptive_fmm_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    is_yukawa: bool = False,
    n_sq: int = 6,
    quad_id: int = 0,
) -> Any:
    """Specialize one adaptive FMM ``@kernel`` for dtype and static flags."""
    if kind not in _ADAPTIVE_FMM_KERNELS:
        raise ValueError(f"Unknown adaptive FMM kernel kind: {kind!r}")
    base = _ADAPTIVE_FMM_KERNELS[kind]
    dt = np.dtype(dtype_str)
    is_f64 = dt == np.dtype(np.float64)

    if kind == "direct_p2p_3d":
        return base.specialize(T_af=dt, is_yukawa=bool(is_yukawa))
    if kind in ("list1_p2p_3d_laplace_chg_pg2", "list1_p2p_3d_laplace_full"):
        return base.specialize(T_af=dt, is_f64=is_f64)
    if kind in ("list1_p2p_3d_yukawa_ss_chg_pg2", "list1_p2p_3d_yukawa_ss_full"):
        return base.specialize(T_af=dt, n_sq=int(n_sq))
    if kind in ("fmm3d_list3_m2p", "fmm3d_list4_p2l"):
        return base.specialize(T_af=dt, is_yukawa=bool(is_yukawa))
    if kind == "bessel2d_m2m_l2l_level":
        return base.specialize(T_af=dt, quad_id=int(quad_id))
    return base.specialize(T_af=dt)


def _apply_adaptive_fmm_assumptions(
    sched: Schedule,
    kern: Any,
    kind: str,
    *,
    target: str = "c",
) -> Schedule:
    """Attach exact affine assumptions needed for ISL discharge and OpenCL."""
    if kind in (
        "fmm3d_p2m_laplace_chg",
        "fmm3d_l2p_laplace_pg1",
        "fmm3d_l2p_laplace_pg2",
        "fmm3d_list3_m2p",
        "fmm3d_list4_p2l",
    ):
        cond = (kern.n_ord1_af == kern.n_ord_af + 1) & (kern.n_ord_af >= 1)
        if target == "opencl":
            cond = cond & (kern.n_ord_af <= 34)
            if hasattr(kern, "n_sh_af"):
                cond = cond & (kern.n_sh_af <= 1225)
        return sched.assume(cond)
    if kind in (
        "fmm3d_p2m_yukawa_chg",
        "fmm3d_p2m_yukawa_full",
        "fmm3d_l2p_yukawa_pg2",
    ):
        cond = (
            (kern.n_ord1_af == kern.n_ord_af + 1)
            & (kern.n_ord_af >= 1)
            & (kern.n_mil_af >= kern.n_ord1_af)
        )
        if target == "opencl":
            cond = cond & (kern.n_ord_af <= 34) & (kern.n_mil_af <= 160)
            if hasattr(kern, "n_sh_af"):
                cond = cond & (kern.n_sh_af <= 1225)
        return sched.assume(cond)
    if kind in ("fmm3d_m2m_level", "fmm3d_l2l_level"):
        if target == "opencl":
            return sched.assume(kern.n_sh_af <= 1225)
        return sched
    if kind in ("lap2d_p2m", "lap2d_list3_m2p", "lap2d_list4_p2l", "lap2d_l2p"):
        cond = (kern.n_ord1_af == kern.n_ord_af + 1) & (kern.n_ord_af >= 1)
        if target == "opencl":
            cond = cond & (kern.n_ord_af <= 68)
        return sched.assume(cond)
    if kind == "bessel2d_m2l_level":
        if target == "opencl":
            return sched.assume(kern.n_m2d_af <= 135)
        return sched
    return sched


@lru_cache(maxsize=256)
def adaptive_fmm_schedule(
    kind: str,
    dtype_str: str = "<f8",
    *,
    target: str = "c",
    is_yukawa: bool = False,
    n_sq: int = 6,
    quad_id: int = 0,
    parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule`."""
    kern = _specialize_adaptive_fmm_kernel(
        kind,
        dtype_str,
        is_yukawa=is_yukawa,
        n_sq=n_sq,
        quad_id=quad_id,
    )
    sched = Schedule(kern, target=target)
    sched = _apply_adaptive_fmm_assumptions(sched, kern, kind, target=target)
    par_name = _PAR_LOOP_BY_KIND[kind]
    if target == "c":
        if parallel:
            sched = sched.parallel(sched.loop(par_name))
        return sched.with_host_isa()
    if target == "opencl":
        return sched.on_groups(sched.loop(par_name), axis=0)
    return sched


@lru_cache(maxsize=256)
def native_c_adaptive_fmm_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    is_yukawa: bool = False,
    n_sq: int = 6,
    quad_id: int = 0,
    parallel: bool = True,
) -> NativeCKernel:
    """Compile and cache one Native-C adaptive FMM Loopty kernel."""
    kern = _specialize_adaptive_fmm_kernel(
        kind,
        dtype_str,
        is_yukawa=is_yukawa,
        n_sq=n_sq,
        quad_id=quad_id,
    )
    par_name = _PAR_LOOP_BY_KIND[kind]

    def _sched(s: Schedule) -> Schedule:
        s = _apply_adaptive_fmm_assumptions(s, kern, kind, target="c")
        if parallel:
            s = s.parallel(s.loop(par_name))
        return s.with_host_isa()

    return compile_native_c_kernel(kern, _sched).auto_checking_once()


# ---------------------------------------------------------------------------
# 7. Dense AOT Bundle & Non-Polyhedral / Special-Function External C Modules
# ---------------------------------------------------------------------------


def build_adaptive_fmm_aot_kernels(target: str = "c") -> dict[str, Schedule]:
    """Return dense checked Loopty AOT schedules for ``volumential._native``.

    All returned schedules are dense (zero ``Ragged``/``Fin`` element dtypes and
    zero ``assume`` predicates) so ``loopty.backends.aot.build_library`` compiles
    them cleanly for both ``target="c"`` (native ``.so``) and ``target="wasm"``.
    """
    eff_target = "c" if target in ("c", "native") else target
    specs: dict[str, Schedule] = {}

    def _make_dense_sched(kern: Any, par_loop: str) -> Schedule:
        s = Schedule(kern, target=eff_target)
        if eff_target == "c":
            s = s.parallel(s.loop(par_loop)).with_host_isa()
        elif eff_target == "opencl":
            s = s.on_groups(s.loop(par_loop), axis=0)
        return s

    specs["adaptive_direct_3d_lap"] = _make_dense_sched(
        _specialize_adaptive_fmm_kernel("direct_p2p_3d", "<f8", is_yukawa=False),
        "i",
    )
    specs["adaptive_direct_3d_yuk"] = _make_dense_sched(
        _specialize_adaptive_fmm_kernel("direct_p2p_3d", "<f8", is_yukawa=True),
        "i",
    )
    specs["adaptive_direct_2d_lap"] = _make_dense_sched(
        _specialize_adaptive_fmm_kernel("direct_p2p_2d_laplace", "<f8"),
        "i",
    )
    for qid in range(4):
        specs[f"adaptive_bessel2d_trans_q{qid}"] = _make_dense_sched(
            _specialize_adaptive_fmm_kernel(
                "bessel2d_m2m_l2l_level", "<f8", quad_id=qid
            ),
            "bi",
        )
    return specs
