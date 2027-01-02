# SPDX-License-Identifier: MIT
"""Device M2L plans, CGR99 merge-and-shift builders, and ExpM2L configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

from volumential._runtime.native_c_backend import CPUBackend
from volumential._runtime.precision import PrecisionPolicy
from volumential._runtime.traversal import NativeTreeGeometry, TraversalPlan
from volumential.fmm.exp_m2l import harmonics as _h, quadrature as _q
from volumential.fmm.exp_m2l.kernels import _require_pyopencl
from volumential.fmm.exp_m2l.operators import build_m2e_e2l_operators
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.taylor_m2l.engine._config import _validate_common_m2l_config
from volumential.fmm.taylor_m2l.engine._schedules import (
    _HostTimingFuture,  # noqa: F401
)
from volumential.fmm.taylor_m2l.plans import _m2l_plan as _mp
from volumential.fmm.taylor_m2l.plans._types import (
    List34LevelPlan as _List34LevelPlan,  # noqa: F401
)


_PlanObj = _DirectConeCSR = _MergeShiftZPlan = _MergeShiftYPlan = SimpleNamespace
_LevelM2LDeviceOps = _LevelM2LPlan = _LevelHierarchyPlan = SimpleNamespace
_MS_BASE = (
    "src_children", "src_valid", "merge_re", "merge_im", "slab_starts",
    "slab_sbox", "slab_cid", "slab_phi_re", "slab_phi_im",
)
_MS_Z, _MS_Y = (*_MS_BASE, *_mp._Z_KEYS), (*_MS_BASE, *_mp._Y_KEYS)


def _upload_level_m2l_ops(
    queue: Any, order: int, box_extent: float, kappa: float, tol: float,
    work_dtype: np.dtype[Any],
    cache: dict[tuple[int, float, float, str], _LevelM2LDeviceOps],
) -> _LevelM2LDeviceOps:
    _, cla = _require_pyopencl()
    gamma, dt = float(kappa) * float(box_extent), np.dtype(work_dtype)
    key = (
        int(order), 0.0 if gamma == 0.0 else float(f"{gamma:.12g}"),
        float(tol), dt.str,
    )
    if (hit := cache.get(key)) is not None:
        pub = {k: v for k, v in hit.__dict__.items() if not k.startswith("_")}
        return _LevelM2LDeviceOps(
            **{**pub, "box_extent": float(box_extent), "kappa_b": gamma}
        )
    rule = _q.build_exp_m2l_quadrature(tol, kappa_b=gamma)
    oh = build_m2e_e2l_operators(order, rule)
    wp = [
        _h._pack_wigner_block_diag(order, w)
        for w in _h.build_wigner_axis_rotations(order)
    ]

    def _up(a: np.ndarray, cdt: Any = dt) -> Any:
        return cla.to_device(queue, np.ascontiguousarray(a, dtype=cdt))

    def _t3(seq: Any, cdt: Any = dt) -> tuple[Any, ...]:
        return tuple(_up(x, cdt) for x in seq)

    i32 = ("ch_re_idx", "ch_im_idx", "ch_is_imag", "sh_to_ch")
    wn = ("w_z2y_dev", "w_z2x_dev", "w_y2z_dev", "w_x2z_dev")
    built = _LevelM2LDeviceOps(
        order=oh.order, n_sh=oh.n_sh, n_ch=oh.n_ch, n_lam=oh.n_lam,
        box_extent=float(box_extent), kappa_b=gamma, rule=rule,
        **dict(zip(wn, (_up(p[0]) for p in wp), strict=True)),
        **{f"{k}_dev": _up(getattr(oh, k), np.int32) for k in i32},
        w_col_dev=_up(wp[0][1], np.int32),
        rad_even_val_dev=_up(np.transpose(oh.rad_even_val, (1, 2, 0))),
        rad_even_col_dev=_up(oh.rad_even_col.T, np.int32),
        rad_odd_val_dev=_up(np.transpose(oh.rad_odd_val, (1, 2, 0))),
        rad_odd_col_dev=_up(oh.rad_odd_col.T, np.int32),
        rad_e2l_val_dev=_up(oh.rad_e2l_val.T), sh_z_par_dev=_up(oh.sh_z_par),
        ring_of_mode_dev=_t3(rule.ring_of_mode_by_axis, np.int32),
        ring_starts_dev=_t3(rule.ring_starts_by_axis, np.int32),
        ring_mode_idx_dev=_t3(
            (np.arange(m, dtype=np.int32) for m in rule.mode_counts_by_axis),
            np.int32,
        ),
        az_m2e_re_dev=_t3(a.T for a in oh.az_m2e_re_by_axis),
        az_m2e_im_dev=_t3(a.T for a in oh.az_m2e_im_by_axis),
        az_e2l_dev=_t3(oh.az_e2l_by_axis), shift_re_dev=_t3(rule.shift_re_by_cone),
        shift_im_dev=_t3(rule.shift_im_by_cone),
    )
    cache[key] = built
    return built


def _upload_merge(
    queue: Any, h: dict[str, Any] | None, keys: tuple[str, ...]
) -> Any:
    if h is None:
        return None
    _, cla = _require_pyopencl()
    return _PlanObj(
        n_src_slabs=h["n_src_slabs"], n_tgt_slabs=h["n_tgt_slabs"],
        **{f"{k}_dev": cla.to_device(queue, h[k]) for k in keys},
    )


def _build_merge_shift_z_plan(
    queue: Any, sign_z: int, src_c: np.ndarray, tgt_c: np.ndarray,
    rule: _q.ExpM2LQuadratureRule, work_dtype: np.dtype[Any],
) -> _MergeShiftZPlan | None:
    return _upload_merge(
        queue, _mp._build_merge_shift_z_host(sign_z, src_c, tgt_c, rule, work_dtype),
        _MS_Z,
    )


def _build_merge_shift_y_plan(
    queue: Any, sign_y: int, src_c: np.ndarray, tgt_c: np.ndarray,
    rule: _q.ExpM2LQuadratureRule, work_dtype: np.dtype[Any],
) -> _MergeShiftYPlan | None:
    return _upload_merge(
        queue, _mp._build_merge_shift_y_host(sign_y, src_c, tgt_c, rule, work_dtype),
        _MS_Y,
    )


def _build_level_m2l_plan(
    queue: Any, level: int, geom: NativeTreeGeometry, plan: TraversalPlan,
    level_start_box_nrs: np.ndarray, totp_lev_boxes: np.ndarray,
    ops: _LevelM2LDeviceOps, work_dtype: np.dtype[Any], *, use_merge_shift: bool,
) -> _LevelM2LPlan:
    _, cla = _require_pyopencl()
    b0, b1 = int(level_start_box_nrs[level]), int(level_start_box_nrs[level + 1])
    n_lev = b1 - b0
    if plan.resolved_mode == "implicit_morton":
        t_lev, s_lev = plan._query_list2_morton_for_boxes(totp_lev_boxes, queue=None)
    else:
        at, asrc = plan.query_list2_pairs(queue=None)
        m = geom.box_levels[at] == level
        t_lev, s_lev = at[m], asrc[m]
    _, cone_lut, cid_lut = _q.canonical_list2_cone_tables()
    coords = geom.box_coords
    if t_lev.size > 0:
        d = coords[t_lev] - coords[s_lev]
        pk = ((d[:, 0] + 3) * 7 + (d[:, 1] + 3)) * 7 + (d[:, 2] + 3)
        p_c, p_cid = cone_lut[pk], cid_lut[pk]
        t_loc = (t_lev - b0).astype(np.int32, copy=False)
        s_loc = (s_lev - b0).astype(np.int32, copy=False)
    else:
        p_c = p_cid = t_loc = s_loc = np.empty(0, np.int32)
    cones = []
    for cid in range(6):
        cm, st = p_c == cid, np.zeros(n_lev + 1, np.int32)
        if np.any(cm):
            ct, oi = t_loc[cm], np.argsort(t_loc[cm], kind="stable")
            cs_s = np.ascontiguousarray(s_loc[cm][oi], np.int32)
            cc_s = np.ascontiguousarray(p_cid[cm][oi], np.int32)
            np.cumsum(np.bincount(ct[oi], minlength=n_lev), out=st[1:])
        else:
            cs_s = cc_s = np.empty(0, np.int32)
        cones.append(_DirectConeCSR(
            starts_dev=cla.to_device(queue, st), sbox_dev=cla.to_device(queue, cs_s),
            cid_dev=cla.to_device(queue, cc_s), n_pairs=int(cs_s.size),
        ))
    ms_a = (coords[b0:b1], coords[b0:b1], ops.rule, work_dtype)
    mz_p, mz_n, my_p, my_n = (
        (_build_merge_shift_z_plan(queue, 1, *ms_a),
         _build_merge_shift_z_plan(queue, -1, *ms_a),
         _build_merge_shift_y_plan(queue, 1, *ms_a),
         _build_merge_shift_y_plan(queue, -1, *ms_a))
        if use_merge_shift and t_lev.size > 0 and n_lev >= 16
        else (None, None, None, None)
    )
    return _LevelM2LPlan(
        level=level, n_src_lev=n_lev, n_tgt_lev=n_lev, src_lev_start=b0,
        tgt_lev_start=b0, ops=ops, direct_cones=tuple(cones), merge_z_pos=mz_p,
        merge_z_neg=mz_n, merge_y_pos=my_p, merge_y_neg=my_n,
        n_total_pairs=int(t_lev.size),
    )


@dataclass(frozen=True)
class ExpM2LConfig:
    """Configuration for :class:`ExpM2LFarFieldEngine`."""

    tol: float = 1e-9
    order: int | None = None
    precision: str = "auto"
    precision_policy: PrecisionPolicy | None = None
    transform: str = "auto"
    use_merge_shift: bool = True
    pde_conforming: bool | str | PDEConformingConfig | dict | None = "auto"
    traversal_mode: str = "auto"
    list4_upsampling: float | None = None
    kernel_type: str = "laplace"
    kappa: float = 0.0
    backend: CPUBackend = "opencl"
    use_native_c: bool = False
    m2m_mode: str = "auto"
    unequal_lists: str = "auto"

    @property
    def effective_backend(self) -> CPUBackend:
        """Resolved CPU execution backend (``'opencl'`` or ``'loopty-c'``)."""
        return (
            "loopty-c" if (self.backend == "loopty-c" or self.use_native_c)
            else "opencl"
        )

    def __post_init__(self) -> None:
        """Validate configuration fields."""
        _validate_common_m2l_config(self, "ExpM2LConfig")
        if self.kernel_type not in ("laplace", "yukawa"):
            raise ValueError(
                f"unknown kernel_type={self.kernel_type!r}; "
                "expected 'laplace' or 'yukawa'"
            )
        kap = float(self.kappa)
        if not math.isfinite(kap) or kap < 0.0:
            raise ValueError(f"kappa must be finite and >= 0, got {self.kappa!r}")
        if self.kernel_type == "yukawa" and kap == 0.0:
            raise ValueError("kernel_type='yukawa' requires kappa > 0")
