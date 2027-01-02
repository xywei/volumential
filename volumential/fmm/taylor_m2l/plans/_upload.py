# SPDX-License-Identifier: MIT
"""Device uploads for monomial-exponential, Bessel, and SVD M2L operators."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.fmm.taylor_m2l import (
    legendre_basis as _lb,
    operators as _op,
    rsr_m2m as _rsr,
)
from volumential.fmm.taylor_m2l.basis import ParsedTaylorKernel
from volumential.fmm.taylor_m2l.plans import _types as _pt
from volumential.fmm.taylor_m2l.plans._types import (
    BesselLevelDeviceOps,
    MonomialLevelDeviceOps,
    SVDConePairDeviceOps,
    SVDLevelDeviceOps,
)


if TYPE_CHECKING:
    import pyopencl as cl
else:
    try:
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cla = None

_AXIS_KEYS = (
    "ring_of_mode_dev", "ring_mode_rev_idx_dev", "ring_valid_dev",
    "e2t_reinsch_coeff_dev", "e2t_reinsch_sgn_dev",
    "e2t_cos_out_scale_dev", "e2t_sin_out_scale_dev",
    "cos_phi_dev", "sin_phi_dev", "c2_mode_dev", "s2_mode_dev",
    "sgn2_mode_dev", "coef2_mode_dev", "f_dd_pow_dev", "dec_pow_dev",
    "u_re_pow_dev", "u_im_pow_dev", "v_re_pow_dev", "v_im_pow_dev",
)
_SWAP_NAMES = ("swap_z2y", "swap_z2x", "swap_y2z_t", "swap_x2z_t")
_LUT_KEYS = (
    "cid_du_abs_dev", "cid_du_sgn_dev", "cid_dv_abs_dev",
    "cid_dv_sgn_dev", "cid_dd3_dev",
)

def _up(queue: Any, arr: Any, dtype: Any = None) -> Any:
    if arr is None:
        return None
    a = np.ascontiguousarray(arr, dtype) if dtype else np.ascontiguousarray(arr)
    return cla.to_device(queue, a)

def _binary_pows(vals: np.ndarray, p: int, d: int) -> np.ndarray:
    return np.array([
        vals ** (1 << k) if (d == 3 and ((1 << k) <= p or k <= 1)) or k <= 1
        else np.ones(vals.size) for k in range(5)
    ])

def _axis_trig_and_shift(rule: Any, ax: int) -> tuple[np.ndarray, ...]:
    c1 = np.asarray(rule.cos_phi_by_axis[ax], float)
    s1 = np.asarray(rule.sin_phi_by_axis[ax], float)
    c2, s2 = c1 * c1 - s1 * s1, 2.0 * s1 * c1
    pos, pi = c2 >= 0.0, np.arange(4, dtype=float)[:, None]
    ku, kv = rule.k_u_by_axis[ax], rule.k_v_by_axis[ax]
    return (
        c1, s1, c2, s2, np.where(pos, 1.0, -1.0),
        np.where(pos, -4.0 * s1 * s1, 4.0 * c1 * c1),
        np.cos(pi * ku[None]), np.sin(pi * ku[None]),
        np.cos(pi * kv[None]), np.sin(pi * kv[None]),
    )

def _ring_rev_tables(
    starts: np.ndarray, nl: int, n_rmax: int, dt: Any
) -> tuple[np.ndarray, np.ndarray]:
    rd, vd = np.zeros((nl, n_rmax), np.int32), np.zeros((nl, n_rmax), dt)
    for kr in range(nl):
        s0, s1 = int(starts[kr]), int(starts[kr + 1])
        pad = n_rmax - (s1 - s0)
        rd[kr, :pad], vd[kr, pad:] = s0, dt.type(1.0)
        rd[kr, pad:] = np.arange(s1 - 1, s0 - 1, -1, dtype=np.int32)
    return rd, vd

def _upload_swap_ops(q: Any, ops: Any, dt: Any) -> dict[str, Any]:
    return {
        f"{s}_{sf}_dev": _up(q, getattr(ops, f"{s}_{sf}"), t)
        for s in _SWAP_NAMES for sf, t in (("val", dt), ("col", np.int32))
    }

def _upload_exp_rule_common(
    q: Any, rule: Any, nm: int, d: int, dt: Any, m_max: int
) -> dict[str, Any]:
    ma, nl = np.arange(nm, dtype=np.int32), rule.n_lam
    mf, axl = ma.astype(float), {k: [] for k in _AXIS_KEYS}
    ev = list(range((m_max // 2) * 2, 0, -2)) or [0] if d == 3 else [2]
    od = list(range(((m_max - 1) // 2) * 2 + 1, 0, -2)) or [1] if d == 3 else [1]
    for ax in range(d):
        st, ha = rule.ring_starts_by_axis[ax], rule.ring_counts_by_axis[ax]
        rc, rs = np.zeros((nl, nm)), np.ones((nl, nm))
        cs, ss = np.zeros((nl, nm)), np.zeros((nl, nm))
        if d < 3:
            rd, vd = np.arange(nl, dtype=np.int32)[:, None], np.ones((nl, 1), dt)
            cs[:, 0] = cs[:, 1] = rule.rad_weights
        else:
            rd, vd = _ring_rev_tables(st, nl, int(np.max(ha)), dt)
            hk = ha.astype(float)[:, None]
            bt = mf[None] * (math.pi / hk)
            ca, sa, pos = np.cos(0.5 * bt), np.sin(0.5 * bt), np.cos(bt) >= 0.0
            rs = np.where(pos, 1.0, -1.0)
            rc = np.where(pos, -4.0 * sa * sa, 4.0 * ca * ca)
            ws = rule.rad_weights[:, None] / hk
            cs, ss = ws * ca, ws * sa
        lm, d1 = rule.lam_mode_by_axis[ax], rule.d1_step_by_axis[ax]
        tg = _axis_trig_and_shift(rule, ax)
        vals = (
            (rule.ring_of_mode_by_axis[ax], None), (rd, None), (vd, None),
            *((a.ravel(), dt) for a in (rc, rs, cs, ss)),
            *((a, dt) for a in tg[:6]),
            (np.vstack([1.0 + 2.0 * lm, 1.0 + 3.0 * lm]), dt),
            (np.vstack([d1 * d1, d1 * d1 * d1]), dt),
            *((a, dt) for a in tg[6:]),
        )
        for k, (arr, tdt) in zip(_AXIS_KEYS, vals, strict=True):
            axl[k].append(_up(q, arr, tdt))
    co, _, _ = _op.canonical_list2_cone_tables(d)
    luts = tuple(tuple(x) for x in zip(*(
        _pt._encode_sep_offset_luts(q, co[c], dt) for c in range(2 * d)
    ), strict=True))
    z0 = _up(q, np.asarray([0], np.int32))
    return {
        **{k: tuple(v) for k, v in axl.items()},
        "even_m_rev_dev": _up(q, np.asarray(ev, np.int32)),
        "odd_m_rev_dev": _up(q, np.asarray(od, np.int32)),
        "zero_m_dev": z0, "zero_mode_dev": z0,
        "jm_ring_dev": _up(q, np.repeat(np.arange(nl, dtype=np.int32), nm)),
        "jm_is_odd_dev": _up(q, np.tile((ma & 1).astype(np.int32), nl)),
        **dict(zip(_LUT_KEYS, luts, strict=True)),
    }

def upload_monomial_level_ops(
    queue: cl.CommandQueue, order: int, kind: str, box_extent: float,
    kappa: float, tol: float, work_dtype: np.dtype[Any],
    cache: dict[tuple[Any, ...], MonomialLevelDeviceOps], *,
    dim: int = 3, lifting_spec: Any = None,
) -> MonomialLevelDeviceOps:
    """Build (or fetch from *cache*) device-resident ``monomial_exp`` tables."""
    d, dt = int(dim), np.dtype(work_dtype)
    key = (
        d, int(order), kind, float(f"{float(box_extent):.12g}"),
        float(kappa), float(tol), dt.str, lifting_spec,
    )
    if (hit := cache.get(key)) is not None:
        return hit
    ops = _op.build_monomial_exp_operators(
        order, kind=kind, tol=tol, box_extent=box_extent, kappa=kappa, dim=d
    )
    rule, p, nm, nrad = ops.rule, ops.basis.order, ops.n_m, ops.n_rad_slots
    if p > 31:
        raise ValueError(f"monomial_exp radial powers require order <= 31, got {p}")
    ma = np.arange(nm, dtype=np.int32)
    chm = np.concatenate([ma, ma])
    cnd = (ma[None] + 2 * np.arange(nrad, dtype=np.int32)[:, None]) <= p
    cnd = (ma[None] < 2) & cnd if d < 3 else cnd
    ldev = hprop = None
    if lifting_spec is not None:
        from volumential.fmm.taylor_m2l import _lifting as _lf

        ldev = _lf.upload_monomial_lifting_ops(
            queue, lifting_spec, rule, box_extent, dt
        )
    if ops.helmholtz_prop_rule is not None:
        from volumential.fmm.taylor_m2l import _helmholtz_exp as _he

        hprop = _he.upload_helmholtz_prop_ops(
            queue, ops.helmholtz_prop_rule, p, nm, ops.basis.rho, dt
        )
    flds = (
        ("c2f_val", ops.c2f_val, dt), ("c2f_col", ops.c2f_col, np.int32),
        ("f2c_val", ops.f2c_val, dt), ("f2c_col", ops.f2c_col, np.int32),
        ("lam_pows", _binary_pows(np.asarray(ops.lam_rho, float), p, d), dt),
        ("s_rho", ops.s_rho, dt),
        ("ch_bits_lsb", [(chm >> k) & 1 for k in range(5)], np.int32),
        ("m_bits_lsb", [(ma >> k) & 1 for k in range(5)], np.int32),
        ("r_valid_m", np.where(cnd, 1.0, 0.0), dt),
    )
    cache[key] = MonomialLevelDeviceOps(
        ops=ops, work_dtype=dt, lifting_ops=ldev, helmholtz_prop=hprop,
        **{f"{k}_dev": _up(queue, a, t) for k, a, t in flds},
        **_upload_swap_ops(queue, ops, dt),
        **_upload_exp_rule_common(queue, rule, nm, d, dt, p),
    )
    return cache[key]

def upload_bessel_level_ops(
    queue: cl.CommandQueue, order: int, kind: str, box_extent: float,
    kappa: float, tol: float, work_dtype: np.dtype[Any],
    cache: dict[tuple[Any, ...], BesselLevelDeviceOps], *,
    dim: int = 3, use_so3: bool = False, use_recurrence: bool = False,
) -> BesselLevelDeviceOps:
    """Build (or fetch from *cache*) device-resident Bessel M2L tables."""
    d, dt = int(dim), np.dtype(work_dtype)
    key = (
        "bessel", bool(use_so3), bool(use_recurrence), d, int(order),
        kind, float(f"{float(box_extent):.12g}"), float(kappa), float(tol), dt.str,
    )
    if (hit := cache.get(key)) is not None:
        return hit
    kw = {"kind": kind, "tol": tol, "box_extent": box_extent}
    if use_so3:
        ops = _rsr.build_so3_bessel_exp_operators(order, kappa=kappa, **kw)
    elif use_recurrence and d == 2:
        from volumential.fmm.taylor_m2l import recurrence_basis as _rb

        ops = _rb.build_recurrence_bessel_exp_operators(
            order, param=kappa, dim=d, **kw
        )
    else:
        ops = _lb.build_legendre_bessel_exp_operators(
            order, kappa=kappa, dim=d, **kw
        )
    nm = ops.n_m
    dt_ns = ("w_ev0", "w_od0", "w_ev1", "w_od1", "e2t_w0", "e2t_w1", "e2t_pz_sgn")
    i_flds = (("idx_ev", ops.idx_ev), ("idx_od", ops.idx_od),
              ("e2t_cs", ops.e2t_ch // nm), ("e2t_m", ops.e2t_ch % nm))
    ax_sp = (("pre_val", dt), ("pre_col", np.int32),
             ("post_val", dt), ("post_col", np.int32))
    cache[key] = BesselLevelDeviceOps(
        ops=ops, work_dtype=dt,
        **{f"{n}_dev": _up(queue, getattr(ops, n), dt) for n in dt_ns},
        **{f"{k}_dev": _up(queue, a, np.int32) for k, a in i_flds},
        **{f"{p}_dev_by_axis": tuple(_up(queue, a, t)
           for a in getattr(ops, f"{p}_by_axis")) for p, t in ax_sp},
        **_upload_exp_rule_common(queue, ops.rule, nm, d, dt, nm - 1),
    )
    return cache[key]

def _kernel_axis_refl_signs(
    parsed: ParsedTaylorKernel, axis_pair: int
) -> tuple[float, float, float]:
    d, cs = parsed.dim, parsed.tensor_comps
    if parsed.kind == "stresslet" and len(cs) == 3:
        g = [-1.0 if sum(c == a for c in cs) % 2 else 1.0 for a in range(d)]
    elif len(cs) == 2:
        g = [-1.0 if ((cs[0] == a) != (cs[1] == a)) else 1.0 for a in range(d)]
    elif parsed.kind == "symbolic" and not parsed.is_isotropic and d in (2, 3):
        g = list(_op.symbolic_kernel_axis_refl_signs(parsed))
    else:
        return (1.0, 1.0, 1.0)
    if d == 2:
        return (g[0], 1.0, g[1]) if axis_pair == 0 else (g[1], 1.0, g[0])
    i0, i1, i2 = ((0, 1, 2), (2, 0, 1), (1, 2, 0))[axis_pair]
    return (g[i0], g[i1], g[i2])

def upload_svd_level_ops(
    queue: cl.CommandQueue, order: int, parsed: ParsedTaylorKernel,
    box_extent: float, tol: float, work_dtype: np.dtype[Any],
    cache: dict[tuple[Any, ...], SVDLevelDeviceOps], *,
    basis_kind: str = "monomial",
    pde_terms_phys: tuple[tuple[tuple[int, ...], complex], ...] | None = None,
    use_so3: bool = False,
) -> SVDLevelDeviceOps:
    """Build (or fetch from *cache*) device-resident :math:`2d`-cone SVD ops."""
    d, dt = parsed.dim, np.dtype(work_dtype)
    uh = parsed.is_homogeneous and pde_terms_phys is None
    eext = 1.0 if uh else float(f"{float(box_extent):.12g}")
    esc = parsed.extent_scale(box_extent) if uh else 1.0
    key = (
        basis_kind, bool(use_so3), d, int(order), parsed, eext,
        float(tol), dt.str, float(f"{esc:.12g}"), pde_terms_phys,
    )
    if (hit := cache.get(key)) is not None:
        return hit
    pd = dict(pde_terms_phys) if pde_terms_phys is not None else None
    if use_so3:
        ops = _rsr.build_so3_svd_operators(order, parsed, tol=tol, box_extent=eext)
    elif basis_kind == "recurrence":
        from volumential.fmm.taylor_m2l import recurrence_basis as _rb

        ops = _rb.build_recurrence_svd_operators(
            order, parsed, tol=tol, box_extent=eext, pde_terms_phys=pd
        )
    elif basis_kind == "legendre":
        ops = _lb.build_legendre_svd_operators(
            order, parsed, tol=tol, box_extent=eext, pde_terms_phys=pd
        )
    else:
        ops = _op.build_svd_operators(order, parsed, tol=tol, box_extent=eext)
    ic, fs = ops.is_complex, bool(ops.full_signed_cones)
    s1d = (d == 1 and not parsed.is_isotropic) or fs
    pdevs, seen = [], []
    for ax in range(d):
        cp = ops.cone_pair_ops[ax]
        prev = next((dv for og, dv in seen if og is cp), None)
        if prev is not None and parsed.is_isotropic and pde_terms_phys is None:
            pdevs.append(prev)
            continue
        ku, kv, kd = (1.0, 1.0, 1.0) if fs else _kernel_axis_refl_signs(parsed, ax)
        vp, up = cp.v_mat.conj(), cp.u_mat.T
        vn = vp if s1d else (vp * cp.v_sgn_z.astype(dt)[None])
        un = up if s1d else (up * (cp.u_sgn_z * kd).astype(dt)[:, None])
        ri = {
            f"{n}_{s}": _up(queue, fn(m), dt) if (s == "re" or ic) else None
            for n, m in zip(
                ("v_h_pos", "v_h_neg", "u_t_pos", "u_t_neg", "c_quad_t"),
                (vp, vn, up, un, np.transpose(cp.c_quad, (0, 2, 1))), strict=True,
            ) for s, fn in (("re", np.real), ("im", np.imag))
        }
        dv = SVDConePairDeviceOps(
            rank=cp.rank, **ri, u_sx_dev=_up(queue, cp.u_sgn_x * ku, dt),
            u_sy_dev=_up(queue, cp.u_sgn_y * kv, dt),
            v_sx_dev=_up(queue, cp.v_sgn_x, dt), v_sy_dev=_up(queue, cp.v_sgn_y, dt),
        )
        seen.append((cp, dv))
        pdevs.append(dv)
    co, _, _ = _op.canonical_list2_cone_tables(d)
    ql, flx, fly = [], [], []
    for cid, o in enumerate(co):
        zs = np.zeros(int(o.shape[0]), np.int32)
        if fs:
            q0 = int(co[2 * (cid // 2)].shape[0]) if (cid & 1) else 0
            qid, fx, fy = np.arange(q0, q0 + o.shape[0], dtype=np.int32), zs, zs
        elif d == 3:
            qid = (o[:, 2] - 2) * 16 + np.abs(o[:, 0]) * 4 + np.abs(o[:, 1])
            fx, fy = (o[:, 0] < 0), (o[:, 1] < 0)
        elif d == 2:
            qid, fx, fy = ((o[:, 1] - 2) * 4 + np.abs(o[:, 0])), (o[:, 0] < 0), zs
        else:
            qid, fx, fy = o[:, 0] - 2 + (2 if (s1d and cid == 1) else 0), zs, zs
        for dst, a in ((ql, qid), (flx, fx), (fly, fy)):
            dst.append(_up(queue, a, np.int32))
    cache[key] = SVDLevelDeviceOps(
        ops=ops, work_dtype=dt, extent_scale=float(esc),
        cone_pair_dev=tuple(pdevs), cid_qid_dev=tuple(ql), cid_fx_dev=tuple(flx),
        cid_fy_dev=tuple(fly), lifting_ops=None, **_upload_swap_ops(queue, ops, dt),
    )
    return cache[key]
