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
    _fmm3d_upward_m2l as _k3u,
)
from volumential.fmm._classical_kernels import (
    _builders as _cl_b,
    _far_2d as _cl_f2,
    _far_3d as _cl_f3,
    _p2p_2d as _cl_p2,
    _p2p_3d as _cl_p3,
)


_L2P_3D = (_cl_f3.fmm3d_lap_l2p_dot_kernel, "fmm3d_lap_l2p_dot", {})
_M2L_2D = (_cl_f2.fmm2d_lap_m2l_ragged_kernel, "fmm2d_lap_m2l_ragged", {})
_CL_ALIAS: dict[str, tuple[Any, str, dict[str, Any]]] = {
    "direct_p2p_3d": (
        _cl_p3.direct_3d_real_pg3_kernel, "direct_3d_real",
        {"has_chg": True, "has_dip": True, "pg": 3},
    ),
    "direct_p2p_2d_laplace": (
        _cl_p2.direct_2d_laplace_pg3_kernel, "direct_2d_laplace",
        {"has_chg": True, "has_dip": True, "pg": 3},
    ),
    "list1_p2p_3d_laplace_chg_pg2": (
        _cl_p3.list1_p2p_3d_real_kernel, "list1_3d_real",
        {"is_yukawa": False, "has_chg": True, "has_dip": False, "pg": 2},
    ),
    "list1_p2p_3d_laplace_full": (
        _cl_p3.list1_p2p_3d_real_kernel, "list1_3d_real",
        {"is_yukawa": False, "has_chg": True, "has_dip": True, "pg": 2},
    ),
    "list1_p2p_3d_yukawa_ss_chg_pg2": (
        _cl_p3.list1_p2p_3d_real_kernel, "list1_3d_real",
        {"is_yukawa": True, "has_chg": True, "has_dip": False, "pg": 2},
    ),
    "list1_p2p_3d_yukawa_ss_full": (
        _cl_p3.list1_p2p_3d_real_kernel, "list1_3d_real",
        {"is_yukawa": True, "has_chg": True, "has_dip": True, "pg": 2},
    ),
    "list1_p2p_3d_yukawa_exact_full": (
        _cl_p3.list1_p2p_3d_real_kernel, "list1_3d_real",
        {"is_yukawa": True, "has_chg": True, "has_dip": True, "pg": 2},
    ),
    "list1_p2p_2d_laplace_chg_pg2": (
        _cl_p2.list1_p2p_2d_laplace_kernel, "list1_2d_laplace",
        {"has_chg": True, "has_dip": False, "pg": 2},
    ),
    "list1_p2p_2d_laplace_full": (
        _cl_p2.list1_p2p_2d_laplace_kernel, "list1_2d_laplace",
        {"has_chg": True, "has_dip": True, "pg": 2},
    ),
    "fmm3d_p2m_laplace_chg": _L2P_3D,
    "fmm3d_apply_diff_add": _L2P_3D,
    "fmm3d_p2m_yukawa_chg": _L2P_3D,
    "fmm3d_p2m_yukawa_full": _L2P_3D,
    "fmm3d_wigner_rot": (_cl_f3.fmm3d_real_wrot_nd_kernel, "fmm3d_real_wrot_nd", {}),
    "fmm3d_m2e_rad": (_cl_f3.fmm3d_real_m2e_nd_kernel, "fmm3d_real_m2e_nd", {}),
    "fmm3d_m2e_az": (_cl_f3.fmm3d_real_m2e_nd_kernel, "fmm3d_real_m2e_nd", {}),
    "fmm3d_e2e_cone": (_cl_f3.fmm3d_real_e2e_nd_kernel, "fmm3d_real_e2e_nd", {}),
    "fmm3d_e2l_az": (_cl_f3.fmm3d_real_e2l_nd_kernel, "fmm3d_real_e2l_nd", {}),
    "fmm3d_e2l_rad": (_cl_f3.fmm3d_real_e2l_nd_kernel, "fmm3d_real_e2l_nd", {}),
    "fmm3d_list3_m2p": _L2P_3D,
    "fmm3d_list4_p2l": _L2P_3D,
    "fmm3d_diff_t_pack": _L2P_3D,
    "fmm3d_l2p_laplace_pg1": _L2P_3D,
    "fmm3d_l2p_laplace_pg2": _L2P_3D,
    "fmm3d_l2p_yukawa_pg2": _L2P_3D,
    "lap2d_p2m": (_cl_f2.fmm2d_lap_p2m_kernel, "fmm2d_lap_p2m", {}),
    "lap2d_list3_m2p": _M2L_2D,
    "lap2d_list4_p2l": _M2L_2D,
    "lap2d_l2p": (_cl_f2.fmm2d_lap_l2p_indexed_kernel, "fmm2d_lap_l2p_indexed", {}),
    "bessel2d_m2m_l2l_level": (
        _cl_f2.fmm2d_bessel_matvec_kernel, "fmm2d_bessel_matvec", {},
    ),
    "bessel2d_m2l_level": (
        _cl_f2.fmm2d_bessel_m2l_ragged_kernel, "fmm2d_bessel_m2l_ragged", {},
    ),
}
_LOCAL_SPECS: dict[str, tuple[Any, str]] = {
    "fmm3d_m2m_level": (_k3u.fmm3d_m2m_level_kernel, "bi"),
    "fmm3d_l2l_level": (_k3u.fmm3d_l2l_level_kernel, "bi"),
}
_ADAPTIVE_FMM_KERNELS: dict[str, Any] = {
    **{k: v[0] for k, v in _CL_ALIAS.items()},
    **{k: v[0] for k, v in _LOCAL_SPECS.items()},
}
_PAR_LOOP_BY_KIND: dict[str, str] = {
    **{k: _cl_b._PAR_LOOP_BY_KIND[v[1]] for k, v in _CL_ALIAS.items()},
    **{k: v[1] for k, v in _LOCAL_SPECS.items()},
}


def _alias_args(kind: str, is_yukawa: bool) -> tuple[str, dict[str, Any]]:
    """Return canonical classical ``(kind, kwargs)`` for an aliased adaptive key."""
    _, cl_kind, base_kw = _CL_ALIAS[kind]
    kw = dict(base_kw)
    if kind == "direct_p2p_3d":
        kw["is_yukawa"] = bool(is_yukawa)
    return cl_kind, kw


def _specialize_adaptive_fmm_kernel(
    kind: str, dtype_str: str = "<f8", *,
    is_yukawa: bool = False, n_sq: int = 6, quad_id: int = 0,
) -> Any:
    """Specialize one adaptive FMM ``@kernel`` for dtype and static flags."""
    del n_sq, quad_id
    if kind in _CL_ALIAS:
        cl_kind, kw = _alias_args(kind, is_yukawa)
        return _cl_b._specialize_classical_kernel(cl_kind, dtype_str, **kw)
    if kind not in _LOCAL_SPECS:
        raise ValueError(f"Unknown adaptive FMM kernel kind: {kind!r}")
    return _LOCAL_SPECS[kind][0].specialize(T_af=np.dtype(dtype_str))


def _apply_adaptive_fmm_assumptions(
    sched: Schedule, kern: Any, kind: str, *, target: str = "c",
) -> Schedule:
    """Attach exact affine assumptions needed for ISL discharge and OpenCL."""
    if kind in _CL_ALIAS:
        return _cl_b._apply_classical_assumptions(
            sched, kern, _CL_ALIAS[kind][1], target=target
        )
    if target == "opencl" and kind in _LOCAL_SPECS:
        return sched.assume(kern.n_sh_af <= 1225)
    return sched


@lru_cache(maxsize=256)
def adaptive_fmm_schedule(
    kind: str, dtype_str: str = "<f8", *, target: str = "c",
    is_yukawa: bool = False, n_sq: int = 6, quad_id: int = 0, parallel: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule`."""
    if kind in _CL_ALIAS:
        cl_kind, kw = _alias_args(kind, is_yukawa)
        return _cl_b.classical_schedule(
            cl_kind, dtype_str, target=target, parallel=parallel, **kw
        )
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
    if kind in _CL_ALIAS:
        cl_kind, kw = _alias_args(kind, is_yukawa)
        return _cl_b.native_c_classical_kernel(
            cl_kind, dtype_str, parallel=parallel, **kw
        )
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
    specs = (
        ("adaptive_direct_3d_lap", "direct_p2p_3d", {"is_yukawa": False}),
        ("adaptive_direct_3d_yuk", "direct_p2p_3d", {"is_yukawa": True}),
        ("adaptive_direct_2d_lap", "direct_p2p_2d_laplace", {}),
        *(
            (f"adaptive_bessel2d_trans_q{q}", "bessel2d_m2m_l2l_level", {})
            for q in range(4)
        ),
    )
    return {
        nm: adaptive_fmm_schedule(k, "<f8", target=eff, **kw) for nm, k, kw in specs
    }


def build_adaptive_fmm_external_modules(target: str = "c") -> tuple[Any, ...]:
    """Return empty tuple: all adaptive FMM stages are pure Loopty kernels."""
    del target
    return ()
