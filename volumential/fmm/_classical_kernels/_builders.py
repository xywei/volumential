# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Multi-target schedule builders, Native-C cache, and AOT kernel registry."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import Schedule

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential.fmm._classical_kernels._biharmonic_2d import (
    direct_bh2d_goursat_kernel,
    direct_bh2d_scalar_kernel,
    list1_p2p_bh2d_goursat_kernel,
    list1_p2p_bh2d_scalar_kernel,
)
from volumential.fmm._classical_kernels._helmholtz_3d import (
    direct_3d_helm_pg3_kernel,
    fmm3d_helm_e2e_shift_kernel,
    fmm3d_helm_e2l_rad_kernel,
    fmm3d_helm_l2l_octant_kernel,
    fmm3d_helm_l2p_accum_kernel,
    fmm3d_helm_m2m_octant_kernel,
    fmm3d_helm_p2m_accum_kernel,
    fmm3d_helm_wigner_rot_kernel,
    list1_p2p_3d_helm_kernel,
)
from volumential.fmm._classical_kernels._laplace_bessel_2d import (
    direct_2d_laplace_pg3_kernel,
    fmm2d_bessel_matvec_kernel,
    fmm2d_cauchy_p2m_kernel,
    fmm2d_lap_l2l_kernel,
    fmm2d_lap_l2p_indexed_kernel,
    fmm2d_lap_l2p_kernel,
    fmm2d_lap_m2l_kernel,
    fmm2d_lap_m2l_ragged_kernel,
    fmm2d_lap_m2m_kernel,
    fmm2d_lap_p2m_kernel,
    list1_p2p_2d_laplace_kernel,
)
from volumential.fmm._classical_kernels._laplace_yukawa_3d import (
    direct_3d_real_pg3_kernel,
    fmm3d_lap_l2p_dot_kernel,
    fmm3d_real_e2e_nd_kernel,
    fmm3d_real_e2l_nd_kernel,
    fmm3d_real_m2e_nd_kernel,
    fmm3d_real_m2p_contract_kernel,
    fmm3d_real_p2l_accum_kernel,
    fmm3d_real_wrot_nd_kernel,
    list1_p2p_3d_real_kernel,
)
from volumential.fmm._classical_kernels._stokes_maxwell import (
    direct_maxwell3d_kernel,
    direct_stokes2d_kernel,
    direct_stokes3d_kernel,
    list1_p2p_maxwell3d_kernel,
    list1_p2p_stokes2d_kernel,
    list1_p2p_stokes3d_kernel,
)


_PAR_LOOP_BY_KIND: dict[str, str] = {
    "direct_2d_laplace": "ta",
    "direct_3d_real": "ta",
    "direct_3d_helm": "ta",
    "direct_stokes3d": "ta",
    "direct_maxwell3d": "ta",
    "direct_stokes2d": "ta",
    "direct_bh2d_scalar": "ta",
    "direct_bh2d_goursat": "ta",
    "list1_2d_laplace": "ta",
    "list1_3d_real": "ta",
    "list1_3d_helm": "ta",
    "list1_stokes3d": "ta",
    "list1_maxwell3d": "ta",
    "list1_stokes2d": "li",
    "list1_bh2d_scalar": "li",
    "list1_bh2d_goursat": "ta",
    "fmm3d_lap_l2p_dot": "i",
    "fmm3d_real_m2p_contract": "p_idx",
    "fmm3d_real_p2l_accum": "p_idx",
    "fmm3d_real_wrot_nd": "bt",
    "fmm3d_real_m2e_nd": "bt",
    "fmm3d_real_e2e_nd": "ti",
    "fmm3d_real_e2l_nd": "bt",
    "fmm3d_helm_m2m": "b",
    "fmm3d_helm_l2l": "b",
    "fmm3d_helm_wigner_rot": "b",
    "fmm3d_helm_e2e_shift": "m",
    "fmm3d_helm_e2l_rad": "b",
    "fmm3d_helm_p2m_accum": "mu",
    "fmm3d_helm_l2p_accum": "i",
    "fmm2d_lap_p2m": "li",
    "fmm2d_cauchy_p2m": "li",
    "fmm2d_lap_m2m": "b",
    "fmm2d_lap_m2l": "b",
    "fmm2d_lap_m2l_ragged": "b",
    "fmm2d_lap_l2l": "b",
    "fmm2d_lap_l2p": "i",
    "fmm2d_lap_l2p_indexed": "i",
    "fmm2d_bessel_matvec": "b",
}

_CLASSICAL_KERNELS: dict[str, Any] = {
    "direct_2d_laplace": direct_2d_laplace_pg3_kernel,
    "direct_3d_real": direct_3d_real_pg3_kernel,
    "direct_3d_helm": direct_3d_helm_pg3_kernel,
    "direct_stokes3d": direct_stokes3d_kernel,
    "direct_maxwell3d": direct_maxwell3d_kernel,
    "direct_stokes2d": direct_stokes2d_kernel,
    "direct_bh2d_scalar": direct_bh2d_scalar_kernel,
    "direct_bh2d_goursat": direct_bh2d_goursat_kernel,
    "list1_2d_laplace": list1_p2p_2d_laplace_kernel,
    "list1_3d_real": list1_p2p_3d_real_kernel,
    "list1_3d_helm": list1_p2p_3d_helm_kernel,
    "list1_stokes3d": list1_p2p_stokes3d_kernel,
    "list1_maxwell3d": list1_p2p_maxwell3d_kernel,
    "list1_stokes2d": list1_p2p_stokes2d_kernel,
    "list1_bh2d_scalar": list1_p2p_bh2d_scalar_kernel,
    "list1_bh2d_goursat": list1_p2p_bh2d_goursat_kernel,
    "fmm3d_lap_l2p_dot": fmm3d_lap_l2p_dot_kernel,
    "fmm3d_real_m2p_contract": fmm3d_real_m2p_contract_kernel,
    "fmm3d_real_p2l_accum": fmm3d_real_p2l_accum_kernel,
    "fmm3d_real_wrot_nd": fmm3d_real_wrot_nd_kernel,
    "fmm3d_real_m2e_nd": fmm3d_real_m2e_nd_kernel,
    "fmm3d_real_e2e_nd": fmm3d_real_e2e_nd_kernel,
    "fmm3d_real_e2l_nd": fmm3d_real_e2l_nd_kernel,
    "fmm3d_helm_m2m": fmm3d_helm_m2m_octant_kernel,
    "fmm3d_helm_l2l": fmm3d_helm_l2l_octant_kernel,
    "fmm3d_helm_wigner_rot": fmm3d_helm_wigner_rot_kernel,
    "fmm3d_helm_e2e_shift": fmm3d_helm_e2e_shift_kernel,
    "fmm3d_helm_e2l_rad": fmm3d_helm_e2l_rad_kernel,
    "fmm3d_helm_p2m_accum": fmm3d_helm_p2m_accum_kernel,
    "fmm3d_helm_l2p_accum": fmm3d_helm_l2p_accum_kernel,
    "fmm2d_lap_p2m": fmm2d_lap_p2m_kernel,
    "fmm2d_cauchy_p2m": fmm2d_cauchy_p2m_kernel,
    "fmm2d_lap_m2m": fmm2d_lap_m2m_kernel,
    "fmm2d_lap_m2l": fmm2d_lap_m2l_kernel,
    "fmm2d_lap_m2l_ragged": fmm2d_lap_m2l_ragged_kernel,
    "fmm2d_lap_l2l": fmm2d_lap_l2l_kernel,
    "fmm2d_lap_l2p": fmm2d_lap_l2p_kernel,
    "fmm2d_lap_l2p_indexed": fmm2d_lap_l2p_indexed_kernel,
    "fmm2d_bessel_matvec": fmm2d_bessel_matvec_kernel,
}


def _specialize_classical_kernel(
    kind: str,
    dtype_str: str,
    *,
    is_yukawa: bool = False,
    has_chg: bool = True,
    has_dip: bool = False,
    has_f: bool = True,
    has_s: bool = True,
    want_p: bool = True,
    pg: int = 3,
    mode: int = 0,
    is_static: bool = False,
    is_real_k: bool = True,
    include_dip_lin: bool = True,
    is_cauchy: bool = False,
) -> Any:
    """Specialize one classical FMM ``@kernel`` for dtype and static flags."""
    if kind not in _CLASSICAL_KERNELS:
        raise ValueError(f"Unknown classical kernel kind: {kind!r}")
    base = _CLASSICAL_KERNELS[kind]
    dt = np.dtype(dtype_str)
    if kind in ("direct_2d_laplace", "list1_2d_laplace"):
        return base.specialize(
            T_cl=dt, has_chg=bool(has_chg), has_dip=bool(has_dip), pg=int(pg)
        )
    if kind in ("direct_3d_real", "list1_3d_real"):
        return base.specialize(
            T_cl=dt,
            is_yukawa=bool(is_yukawa),
            has_chg=bool(has_chg),
            has_dip=bool(has_dip),
            pg=int(pg),
        )
    if kind in ("direct_3d_helm", "list1_3d_helm"):
        return base.specialize(
            T_cl=dt,
            has_chg=bool(has_chg),
            has_dip=bool(has_dip),
            pg=int(pg),
            is_real_k=bool(is_real_k),
        )
    if kind in ("direct_stokes3d", "list1_stokes3d", "direct_stokes2d"):
        return base.specialize(
            T_cl=dt,
            has_f=bool(has_f),
            has_s=bool(has_s),
            pg=int(pg) if int(pg) in (1, 2) else 2,
            want_p=bool(want_p),
        )
    if kind in ("direct_maxwell3d", "list1_maxwell3d"):
        return base.specialize(
            T_cl=dt,
            mode=int(mode),
            is_static=bool(is_static),
            is_real_k=bool(is_real_k),
        )
    if kind == "direct_bh2d_scalar":
        return base.specialize(
            T_cl=dt,
            has_chg=bool(has_chg),
            has_dip=bool(has_dip),
            pg=int(pg),
            include_dip_lin=bool(include_dip_lin),
        )
    if kind in ("list1_stokes2d", "list1_bh2d_scalar"):
        return base.specialize(T_cl=dt)
    if kind in ("direct_bh2d_goursat", "list1_bh2d_goursat"):
        return base.specialize(T_cl=dt, pg=int(pg))
    if kind == "fmm2d_lap_p2m":
        return base.specialize(T_cl=dt, has_chg=bool(has_chg), has_dip=bool(has_dip))
    if kind in ("fmm2d_lap_m2m", "fmm2d_lap_m2l", "fmm2d_lap_m2l_ragged"):
        return base.specialize(T_cl=dt, is_cauchy=bool(is_cauchy))
    return base.specialize(T_cl=dt)


def _apply_classical_assumptions(
    sched: Schedule,
    kern: Any,
    kind: str,
    *,
    target: str = "c",
) -> Schedule:
    """Attach exact affine assumptions needed for OpenCL private-scratch caps."""
    if target != "opencl":
        return sched
    if kind == "fmm3d_real_m2e_nd":
        return sched.assume(kern.n_ch_re_cl <= 24).assume(kern.n_ch_im_cl <= 24)
    if kind == "fmm3d_real_e2l_nd":
        return sched.assume(kern.n_lam_cl <= 32).assume(kern.n_ch_re_cl <= 24)
    if kind in (
        "fmm2d_lap_p2m",
        "fmm2d_cauchy_p2m",
        "fmm2d_lap_m2l",
        "fmm2d_lap_m2l_ragged",
    ):
        return sched.assume(kern.n_ord1_cl <= 76)
    return sched


@lru_cache(maxsize=256)
def classical_schedule(
    kind: str,
    dtype_str: str = "<f8",
    *,
    target: str = "c",
    is_yukawa: bool = False,
    has_chg: bool = True,
    has_dip: bool = False,
    has_f: bool = True,
    has_s: bool = True,
    want_p: bool = True,
    pg: int = 3,
    mode: int = 0,
    is_static: bool = False,
    is_real_k: bool = True,
    include_dip_lin: bool = True,
    is_cauchy: bool = False,
    parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` (c/opencl/wasm)."""
    kern = _specialize_classical_kernel(
        kind,
        dtype_str,
        is_yukawa=is_yukawa,
        has_chg=has_chg,
        has_dip=has_dip,
        has_f=has_f,
        has_s=has_s,
        want_p=want_p,
        pg=pg,
        mode=mode,
        is_static=is_static,
        is_real_k=is_real_k,
        include_dip_lin=include_dip_lin,
        is_cauchy=is_cauchy,
    )
    sched = Schedule(kern, target=target)
    sched = _apply_classical_assumptions(sched, kern, kind, target=target)
    par_name = _PAR_LOOP_BY_KIND[kind]
    if target == "c":
        if parallel:
            sched = sched.parallel(sched.loop(par_name))
        return sched.with_host_isa()
    if target == "opencl":
        return sched.on_groups(sched.loop(par_name), axis=0)
    return sched


@lru_cache(maxsize=256)
def native_c_classical_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    is_yukawa: bool = False,
    has_chg: bool = True,
    has_dip: bool = False,
    has_f: bool = True,
    has_s: bool = True,
    want_p: bool = True,
    pg: int = 3,
    mode: int = 0,
    is_static: bool = False,
    is_real_k: bool = True,
    include_dip_lin: bool = True,
    is_cauchy: bool = False,
    parallel: bool = True,
) -> NativeCKernel:
    """Compile and disk-cache one Native-C classical Loopty kernel."""
    kern = _specialize_classical_kernel(
        kind,
        dtype_str,
        is_yukawa=is_yukawa,
        has_chg=has_chg,
        has_dip=has_dip,
        has_f=has_f,
        has_s=has_s,
        want_p=want_p,
        pg=pg,
        mode=mode,
        is_static=is_static,
        is_real_k=is_real_k,
        include_dip_lin=include_dip_lin,
        is_cauchy=is_cauchy,
    )
    par_name = _PAR_LOOP_BY_KIND[kind]

    def _sched(s: Schedule) -> Schedule:
        s = _apply_classical_assumptions(s, kern, kind, target="c")
        if parallel:
            s = s.parallel(s.loop(par_name))
        return s.with_host_isa()

    return compile_native_c_kernel(kern, _sched).auto_checking_once()


def build_classical_aot_kernels(
    target: str = "c",
    *,
    dtypes: tuple[tuple[str, str], ...] = (("f32", "<f4"), ("f64", "<f8")),
) -> dict[str, Schedule]:
    """Return dense LIR-AOT checked Loopty schedules for ``classical`` bundle."""
    eff_target = "c" if target in ("c", "native") else target
    specs: dict[str, Schedule] = {}
    for dt_tag, dt_str in dtypes:
        specs[f"classical_direct_2d_lap_pg3_{dt_tag}"] = classical_schedule(
            "direct_2d_laplace", dt_str, target=eff_target, has_chg=True, has_dip=True, pg=3
        )
        specs[f"classical_direct_3d_lap_all_pg3_{dt_tag}"] = classical_schedule(
            "direct_3d_real",
            dt_str,
            target=eff_target,
            is_yukawa=False,
            has_chg=True,
            has_dip=True,
            pg=3,
        )
        specs[f"classical_direct_3d_yuk_all_pg3_{dt_tag}"] = classical_schedule(
            "direct_3d_real",
            dt_str,
            target=eff_target,
            is_yukawa=True,
            has_chg=True,
            has_dip=True,
            pg=3,
        )
        specs[f"classical_direct_3d_helm_all_pg3_{dt_tag}"] = classical_schedule(
            "direct_3d_helm",
            dt_str,
            target=eff_target,
            has_chg=True,
            has_dip=True,
            pg=3,
            is_real_k=False,
        )
        specs[f"classical_direct_stokes3d_{dt_tag}"] = classical_schedule(
            "direct_stokes3d",
            dt_str,
            target=eff_target,
            has_f=True,
            has_s=True,
            pg=2,
            want_p=True,
        )
        specs[f"classical_direct_maxwell3d_m0_{dt_tag}"] = classical_schedule(
            "direct_maxwell3d",
            dt_str,
            target=eff_target,
            mode=0,
            is_static=False,
            is_real_k=False,
        )
        specs[f"classical_direct_maxwell3d_m1_{dt_tag}"] = classical_schedule(
            "direct_maxwell3d",
            dt_str,
            target=eff_target,
            mode=1,
            is_static=False,
            is_real_k=False,
        )
        specs[f"classical_direct_stokes2d_{dt_tag}"] = classical_schedule(
            "direct_stokes2d",
            dt_str,
            target=eff_target,
            has_f=True,
            has_s=True,
            pg=2,
            want_p=True,
        )
        specs[f"classical_direct_bh2d_scalar_{dt_tag}"] = classical_schedule(
            "direct_bh2d_scalar",
            dt_str,
            target=eff_target,
            has_chg=True,
            has_dip=True,
            pg=3,
            include_dip_lin=True,
        )
        specs[f"classical_direct_bh2d_goursat_{dt_tag}"] = classical_schedule(
            "direct_bh2d_goursat", dt_str, target=eff_target, pg=3
        )
        specs[f"classical_fmm3d_helm_m2m_{dt_tag}"] = classical_schedule(
            "fmm3d_helm_m2m", dt_str, target=eff_target
        )
        specs[f"classical_fmm3d_helm_l2l_{dt_tag}"] = classical_schedule(
            "fmm3d_helm_l2l", dt_str, target=eff_target
        )
        specs[f"classical_fmm2d_lap_m2m_{dt_tag}"] = classical_schedule(
            "fmm2d_lap_m2m", dt_str, target=eff_target, is_cauchy=False
        )
        specs[f"classical_fmm2d_cauchy_m2m_{dt_tag}"] = classical_schedule(
            "fmm2d_lap_m2m", dt_str, target=eff_target, is_cauchy=True
        )
        specs[f"classical_fmm2d_lap_l2l_{dt_tag}"] = classical_schedule(
            "fmm2d_lap_l2l", dt_str, target=eff_target
        )
    return specs
