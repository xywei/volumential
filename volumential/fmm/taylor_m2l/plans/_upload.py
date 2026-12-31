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
    SVDLevelDeviceOps,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla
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


def _up(queue: Any, arr: Any, dtype: Any = None) -> Any:
    """Upload a contiguous copy of *arr* (or ``None`` if *arr* is ``None``)."""
    if arr is None:
        return None
    return cla.to_device(
        queue,
        np.ascontiguousarray(arr) if dtype is None
        else np.ascontiguousarray(arr, dtype=dtype),
    )


def _binary_pows(vals: np.ndarray, p: int, d: int) -> np.ndarray:
    """Build ``(5, n_lam)`` binary-exponent power table for Horner evaluation."""
    return np.array([
        vals ** (1 << k) if (d == 3 and ((1 << k) <= p or k <= 1)) or k <= 1
        else np.ones(vals.size, dtype=np.float64)
        for k in range(5)
    ])


def _axis_trig_and_shift(rule: Any, ax: int) -> tuple[np.ndarray, ...]:
    """Compute per-axis azimuthal trig and separable ``u/v`` shift power tables."""
    c1 = np.asarray(rule.cos_phi_by_axis[ax], dtype=np.float64)
    s1 = np.asarray(rule.sin_phi_by_axis[ax], dtype=np.float64)
    c2, s2 = c1 * c1 - s1 * s1, 2.0 * s1 * c1
    pos2 = c2 >= 0.0
    p_idx = np.arange(4, dtype=np.float64)[:, None]
    ku, kv = rule.k_u_by_axis[ax], rule.k_v_by_axis[ax]
    return (
        c1, s1, c2, s2, np.where(pos2, 1.0, -1.0),
        np.where(pos2, -4.0 * s1 * s1, 4.0 * c1 * c1),
        np.cos(p_idx * ku[None, :]), np.sin(p_idx * ku[None, :]),
        np.cos(p_idx * kv[None, :]), np.sin(p_idx * kv[None, :]),
    )


def _ring_rev_tables(
    starts: np.ndarray, n_lam: int, n_rmax: int, dt: np.dtype[Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Build padded reverse ring-mode index and validity mask tables."""
    rev_d = np.zeros((n_lam, n_rmax), dtype=np.int32)
    val_d = np.zeros((n_lam, n_rmax), dtype=dt)
    for kr in range(n_lam):
        s0, s1i = int(starts[kr]), int(starts[kr + 1])
        pad = n_rmax - (s1i - s0)
        rev_d[kr, :pad], val_d[kr, pad:] = s0, dt.type(1.0)
        rev_d[kr, pad:] = np.arange(s1i - 1, s0 - 1, -1, dtype=np.int32)
    return rev_d, val_d


def _upload_swap_ops(queue: Any, ops: Any, dt: np.dtype[Any]) -> dict[str, Any]:
    """Upload packed sparse Cartesian axis-swap tables for *ops*."""
    return {
        f"{s}_{suf}_dev": _up(queue, getattr(ops, f"{s}_{suf}"), t)
        for s in _SWAP_NAMES for suf, t in (("val", dt), ("col", np.int32))
    }


def _upload_exp_rule_common(
    queue: Any, rule: Any, n_m: int, d: int, dt: np.dtype[Any], m_max: int
) -> dict[str, Any]:
    """Upload shared azimuthal/separable tables for monomial & Bessel exp ops."""
    m_arr = np.arange(n_m, dtype=np.int32)
    m_f, ax_l = m_arr.astype(np.float64), {k: [] for k in _AXIS_KEYS}
    ev = list(range((m_max // 2) * 2, 0, -2)) or [0] if d == 3 else [2]
    od = list(range(((m_max - 1) // 2) * 2 + 1, 0, -2)) or [1] if d == 3 else [1]

    for ax in range(d):
        starts, h_arr = rule.ring_starts_by_axis[ax], rule.ring_counts_by_axis[ax]
        rc, rs = np.zeros((rule.n_lam, n_m)), np.ones((rule.n_lam, n_m))
        cs, ss = np.zeros((rule.n_lam, n_m)), np.zeros((rule.n_lam, n_m))
        if d < 3:
            rev_d = np.arange(rule.n_lam, dtype=np.int32)[:, None]
            val_d = np.ones((rule.n_lam, 1), dtype=dt)
            cs[:, 0] = cs[:, 1] = rule.rad_weights
        else:
            rev_d, val_d = _ring_rev_tables(
                starts, rule.n_lam, int(np.max(h_arr)), dt
            )
            h_k = h_arr.astype(np.float64)[:, None]
            bt = m_f[None, :] * (math.pi / h_k)
            ca, sa, pos = np.cos(0.5 * bt), np.sin(0.5 * bt), np.cos(bt) >= 0.0
            rs = np.where(pos, 1.0, -1.0)
            rc = np.where(pos, -4.0 * sa * sa, 4.0 * ca * ca)
            w_sc = rule.rad_weights[:, None] / h_k
            cs, ss = w_sc * ca, w_sc * sa

        lm, d1 = rule.lam_mode_by_axis[ax], rule.d1_step_by_axis[ax]
        trig = _axis_trig_and_shift(rule, ax)
        vals = (
            (rule.ring_of_mode_by_axis[ax], None), (rev_d, None), (val_d, None),
            *((a.ravel(), dt) for a in (rc, rs, cs, ss)),
            *((a, dt) for a in trig[:6]),
            (np.vstack([1.0 + 2.0 * lm, 1.0 + 3.0 * lm]), dt),
            (np.vstack([d1 * d1, d1 * d1 * d1]), dt),
            *((a, dt) for a in trig[6:]),
        )
        for k, (arr, tdt) in zip(_AXIS_KEYS, vals, strict=True):
            ax_l[k].append(_up(queue, arr, tdt))

    cone_offs, _, _ = _op.canonical_list2_cone_tables(d)
    luts = zip(*(
        _pt._encode_sep_offset_luts(queue, cone_offs[c], dt) for c in range(2 * d)
    ), strict=True)
    du_a, du_s, dv_a, dv_s, dd3 = (tuple(x) for x in luts)
    z0 = _up(queue, np.asarray([0], np.int32))
    r_idx, od_m = np.arange(rule.n_lam, dtype=np.int32), (m_arr & 1).astype(np.int32)
    return {
        **{k: tuple(v) for k, v in ax_l.items()},
        "even_m_rev_dev": _up(queue, np.asarray(ev, np.int32)),
        "odd_m_rev_dev": _up(queue, np.asarray(od, np.int32)),
        "zero_m_dev": z0, "zero_mode_dev": z0,
        "jm_ring_dev": _up(queue, np.repeat(r_idx, n_m)),
        "jm_is_odd_dev": _up(queue, np.tile(od_m, rule.n_lam)),
        "cid_du_abs_dev": du_a, "cid_du_sgn_dev": du_s,
        "cid_dv_abs_dev": dv_a, "cid_dv_sgn_dev": dv_s, "cid_dd3_dev": dd3,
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
    rule, p, n_m, n_rad = ops.rule, ops.basis.order, ops.n_m, ops.n_rad_slots
    if p > 31:
        raise ValueError(f"monomial_exp radial powers require order <= 31, got {p}")
    m_arr = np.arange(n_m, dtype=np.int32)
    ch_m = np.concatenate([m_arr, m_arr])
    cond = (m_arr[None, :] + 2 * np.arange(n_rad, dtype=np.int32)[:, None]) <= p
    if d < 3:
        cond = (m_arr[None, :] < 2) & cond

    lift_dev: Any = None
    if lifting_spec is not None:
        from volumential.fmm.taylor_m2l import _lifting as _lf

        lift_dev = _lf.upload_monomial_lifting_ops(
            queue, lifting_spec, rule, box_extent, dt
        )
    hprop: Any | None = None
    if ops.helmholtz_prop_rule is not None:
        from volumential.fmm.taylor_m2l import _helmholtz_exp as _he

        hprop = _he.upload_helmholtz_prop_ops(
            queue, ops.helmholtz_prop_rule, p, n_m, ops.basis.rho, dt
        )
    built = _pt.MonomialLevelDeviceOps(
        ops=ops, work_dtype=dt,
        c2f_val_dev=_up(queue, ops.c2f_val, dt),
        c2f_col_dev=_up(queue, ops.c2f_col, np.int32),
        f2c_val_dev=_up(queue, ops.f2c_val, dt),
        f2c_col_dev=_up(queue, ops.f2c_col, np.int32),
        lam_pows_dev=_up(
            queue, _binary_pows(np.asarray(ops.lam_rho, np.float64), p, d), dt
        ),
        s_rho_dev=_up(queue, ops.s_rho, dt),
        ch_bits_lsb_dev=_up(queue, [(ch_m >> k) & 1 for k in range(5)], np.int32),
        m_bits_lsb_dev=_up(queue, [(m_arr >> k) & 1 for k in range(5)], np.int32),
        r_valid_m_dev=_up(queue, np.where(cond, 1.0, 0.0).astype(dt)),
        lifting_ops=lift_dev, helmholtz_prop=hprop,
        **_upload_swap_ops(queue, ops, dt),
        **_upload_exp_rule_common(queue, rule, n_m, d, dt, p),
    )
    cache[key] = built
    return built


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
    if use_so3:
        ops = _rsr.build_so3_bessel_exp_operators(
            order, kind=kind, tol=tol, box_extent=box_extent, kappa=kappa
        )
    elif use_recurrence and d == 2:
        from volumential.fmm.taylor_m2l import recurrence_basis as _rb

        ops = _rb.build_recurrence_bessel_exp_operators(
            order, kind=kind, tol=tol, box_extent=box_extent, param=kappa, dim=d
        )
    else:
        ops = _lb.build_legendre_bessel_exp_operators(
            order, kind=kind, tol=tol, box_extent=box_extent, kappa=kappa, dim=d
        )
    n_m = ops.n_m
    built = _pt.BesselLevelDeviceOps(
        ops=ops, work_dtype=dt,
        w_ev0_dev=_up(queue, ops.w_ev0, dt), w_od0_dev=_up(queue, ops.w_od0, dt),
        w_ev1_dev=_up(queue, ops.w_ev1, dt), w_od1_dev=_up(queue, ops.w_od1, dt),
        idx_ev_dev=_up(queue, ops.idx_ev, np.int32),
        idx_od_dev=_up(queue, ops.idx_od, np.int32),
        e2t_w0_dev=_up(queue, ops.e2t_w0, dt), e2t_w1_dev=_up(queue, ops.e2t_w1, dt),
        e2t_cs_dev=_up(queue, ops.e2t_ch // n_m, np.int32),
        e2t_m_dev=_up(queue, ops.e2t_ch % n_m, np.int32),
        e2t_pz_sgn_dev=_up(queue, ops.e2t_pz_sgn, dt),
        **{
            f"{p}_dev_by_axis": tuple(
                _up(queue, a, t) for a in getattr(ops, f"{p}_by_axis")
            )
            for p, t in (
                ("pre_val", dt), ("pre_col", np.int32),
                ("post_val", dt), ("post_col", np.int32),
            )
        },
        **_upload_exp_rule_common(queue, ops.rule, n_m, d, dt, n_m - 1),
    )
    cache[key] = built
    return built


def _kernel_axis_refl_signs(
    parsed: ParsedTaylorKernel, axis_pair: int
) -> tuple[float, float, float]:
    """Return kernel reflection parity ``(sgn_u, sgn_v, sgn_d)`` in cone frame."""
    d, comps = parsed.dim, parsed.tensor_comps
    if parsed.kind == "stresslet" and len(comps) == 3:
        g = [-1.0 if sum(c == a for c in comps) % 2 else 1.0 for a in range(d)]
    elif len(comps) == 2:
        ic, jc = comps
        g = [-1.0 if ((ic == a) != (jc == a)) else 1.0 for a in range(d)]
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
    use_homog = parsed.is_homogeneous and pde_terms_phys is None
    eff_ext = 1.0 if use_homog else float(f"{float(box_extent):.12g}")
    ext_scale = parsed.extent_scale(box_extent) if use_homog else 1.0
    key = (
        basis_kind, bool(use_so3), d, int(order), parsed, eff_ext,
        float(tol), dt.str, float(f"{ext_scale:.12g}"), pde_terms_phys,
    )
    if (hit := cache.get(key)) is not None:
        return hit

    pde_d = dict(pde_terms_phys) if pde_terms_phys is not None else None
    if use_so3:
        ops = _rsr.build_so3_svd_operators(
            order, parsed, tol=tol, box_extent=eff_ext
        )
    elif basis_kind == "recurrence":
        from volumential.fmm.taylor_m2l import recurrence_basis as _rb

        ops = _rb.build_recurrence_svd_operators(
            order, parsed, tol=tol, box_extent=eff_ext, pde_terms_phys=pde_d
        )
    elif basis_kind == "legendre":
        ops = _lb.build_legendre_svd_operators(
            order, parsed, tol=tol, box_extent=eff_ext, pde_terms_phys=pde_d
        )
    else:
        ops = _op.build_svd_operators(order, parsed, tol=tol, box_extent=eff_ext)

    is_cplx, full_s = ops.is_complex, bool(ops.full_signed_cones)
    signed_1d = (d == 1 and not parsed.is_isotropic) or full_s

    def _ri(arr: np.ndarray) -> tuple[Any, Any]:
        return _up(queue, np.real(arr), dt), (
            _up(queue, np.imag(arr), dt) if is_cplx else None
        )

    pair_devs: list[_pt.SVDConePairDeviceOps] = []
    # Strictly transient per-call deduplication while ``ops.cone_pair_ops``
    # retains strong references to every ``cp`` across the axis loop.
    cached_by_id: dict[int, _pt.SVDConePairDeviceOps] = {}
    for ax in range(d):
        cp = ops.cone_pair_ops[ax]
        if id(cp) in cached_by_id and parsed.is_isotropic and pde_terms_phys is None:
            pair_devs.append(cached_by_id[id(cp)])
            continue
        ks_u, ks_v, ks_d = (
            (1.0, 1.0, 1.0) if full_s else _kernel_axis_refl_signs(parsed, ax)
        )
        v_pos, u_pos = cp.v_mat.conj(), cp.u_mat.T
        v_neg = v_pos if signed_1d else (v_pos * cp.v_sgn_z.astype(dt)[None, :])
        u_neg = u_pos if signed_1d else (
            u_pos * (cp.u_sgn_z * ks_d).astype(dt)[:, None]
        )
        mats = (v_pos, v_neg, u_pos, u_neg, np.transpose(cp.c_quad, (0, 2, 1)))
        ri = {
            f"{n}_{s}": a for n, m in zip(
                ("v_h_pos", "v_h_neg", "u_t_pos", "u_t_neg", "c_quad_t"),
                mats, strict=True,
            ) for s, a in zip(("re", "im"), _ri(m), strict=True)
        }
        dev_cp = _pt.SVDConePairDeviceOps(
            rank=cp.rank, **ri,
            u_sx_dev=_up(queue, cp.u_sgn_x * ks_u, dt),
            u_sy_dev=_up(queue, cp.u_sgn_y * ks_v, dt),
            v_sx_dev=_up(queue, cp.v_sgn_x, dt),
            v_sy_dev=_up(queue, cp.v_sgn_y, dt),
        )
        cached_by_id[id(cp)] = dev_cp
        pair_devs.append(dev_cp)

    cone_offs, _, _ = _op.canonical_list2_cone_tables(d)
    qid_l, fx_l, fy_l = [], [], []
    for cid in range(2 * d):
        offs = cone_offs[cid]
        n_c, zs = int(offs.shape[0]), np.zeros(int(offs.shape[0]), dtype=np.int32)
        if full_s:
            q0 = int(cone_offs[2 * (cid // 2)].shape[0]) if (cid & 1) else 0
            qid, fx, fy = np.arange(q0, q0 + n_c, dtype=np.int32), zs, zs
        elif d == 3:
            du, dv, dd = offs[:, 0], offs[:, 1], offs[:, 2]
            qid = ((dd - 2) * 16 + np.abs(du) * 4 + np.abs(dv)).astype(np.int32)
            fx, fy = (du < 0).astype(np.int32), (dv < 0).astype(np.int32)
        elif d == 2:
            du, dd = offs[:, 0], offs[:, 1]
            qid = ((dd - 2) * 4 + np.abs(du)).astype(np.int32)
            fx, fy = (du < 0).astype(np.int32), zs
        else:
            q0 = 2 if (signed_1d and cid == 1) else 0
            qid, fx, fy = (offs[:, 0] - 2 + q0).astype(np.int32), zs, zs
        for dst, a in ((qid_l, qid), (fx_l, fx), (fy_l, fy)):
            dst.append(_up(queue, a))

    built = _pt.SVDLevelDeviceOps(
        ops=ops, work_dtype=dt, extent_scale=float(ext_scale),
        cone_pair_dev=tuple(pair_devs), cid_qid_dev=tuple(qid_l),
        cid_fx_dev=tuple(fx_l), cid_fy_dev=tuple(fy_l),
        lifting_ops=None, **_upload_swap_ops(queue, ops, dt),
    )
    cache[key] = built
    return built
