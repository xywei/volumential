# SPDX-License-Identifier: MIT
"""Device uploads for monomial-exponential, Bessel, and SVD M2L operators."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.fmm.taylor_m2l.basis import ParsedTaylorKernel
from volumential.fmm.taylor_m2l.legendre_basis import (
    build_legendre_bessel_exp_operators,
    build_legendre_svd_operators,
)
from volumential.fmm.taylor_m2l.operators import (
    build_monomial_exp_operators,
    build_svd_operators,
    canonical_list2_cone_tables,
)
from volumential.fmm.taylor_m2l.plans._types import (
    BesselLevelDeviceOps,
    MonomialLevelDeviceOps,
    SVDConePairDeviceOps,
    SVDLevelDeviceOps,
    _encode_sep_offset_luts,
)
from volumential.fmm.taylor_m2l.rsr_m2m import (
    build_so3_bessel_exp_operators,
    build_so3_svd_operators,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array
    import pyopencl.array as cla
else:
    try:
        import pyopencl as cl
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cl = None
        cla = None


def upload_monomial_level_ops(
    queue: cl.CommandQueue,
    order: int,
    kind: str,
    box_extent: float,
    kappa: float,
    tol: float,
    work_dtype: np.dtype[Any],
    cache: dict[tuple[Any, ...], MonomialLevelDeviceOps],
    *,
    dim: int = 3,
    lifting_spec: Any = None,
) -> MonomialLevelDeviceOps:
    """Build (or fetch from *cache*) device-resident ``monomial_exp`` tables."""
    d = int(dim)
    dt = np.dtype(work_dtype)
    b_key = float(f"{float(box_extent):.12g}")
    key = (
        d,
        int(order),
        kind,
        b_key,
        float(kappa),
        float(tol),
        dt.str,
        lifting_spec,
    )
    hit = cache.get(key)
    if hit is not None:
        return hit

    ops = build_monomial_exp_operators(
        order, kind=kind, tol=tol, box_extent=box_extent, kappa=kappa, dim=d
    )
    rule = ops.rule
    p = ops.basis.order
    n_m = ops.n_m
    n_rad = ops.n_rad_slots
    if p > 31:
        raise ValueError(
            f"monomial_exp radial binary powers support order <= 31, got {p}"
        )

    lam_f64 = np.asarray(ops.lam_rho, dtype=np.float64)
    lam_pows = np.ones((5, rule.n_lam), dtype=np.float64)
    for kb in range(5):
        pwr = 1 << kb
        if (d == 3 and (pwr <= p or kb <= 1)) or (d < 3 and kb <= 1):
            lam_pows[kb, :] = lam_f64**pwr
    m_arr = np.arange(n_m, dtype=np.int32)
    ch_m_arr = np.concatenate([m_arr, m_arr])
    n_ch_p = 2 * n_m
    ch_bits_lsb = np.empty((5, n_ch_p), dtype=np.int32)
    m_bits_lsb = np.empty((5, n_m), dtype=np.int32)
    for kb in range(5):
        ch_bits_lsb[kb, :] = (ch_m_arr >> kb) & 1
        m_bits_lsb[kb, :] = (m_arr >> kb) & 1
    r_arr = np.arange(n_rad, dtype=np.int32)[:, None]
    if d == 3:
        r_valid_m = np.where((m_arr[None, :] + 2 * r_arr) <= p, 1.0, 0.0).astype(dt)
        even_m_rev = np.asarray(list(range((p // 2) * 2, 0, -2)), dtype=np.int32)
        odd_m_rev = np.asarray(
            list(range(((p - 1) // 2) * 2 + 1, 0, -2)), dtype=np.int32
        )
    else:
        r_valid_m = np.where(
            (m_arr[None, :] < 2) & ((m_arr[None, :] + 2 * r_arr) <= p), 1.0, 0.0
        ).astype(dt)
        even_m_rev = np.asarray([2], dtype=np.int32)
        odd_m_rev = np.asarray([1], dtype=np.int32)
    zero_m = np.asarray([0], dtype=np.int32)
    zero_mode = np.asarray([0], dtype=np.int32)

    ring_of_devs: list[pyopencl.array.Array] = []
    ring_rev_idx_devs: list[pyopencl.array.Array] = []
    ring_valid_devs: list[pyopencl.array.Array] = []
    e2t_rc_devs: list[pyopencl.array.Array] = []
    e2t_rs_devs: list[pyopencl.array.Array] = []
    e2t_cs_devs: list[pyopencl.array.Array] = []
    e2t_ss_devs: list[pyopencl.array.Array] = []
    cos_phi_devs: list[pyopencl.array.Array] = []
    sin_phi_devs: list[pyopencl.array.Array] = []
    c2_mode_devs: list[pyopencl.array.Array] = []
    s2_mode_devs: list[pyopencl.array.Array] = []
    sgn2_mode_devs: list[pyopencl.array.Array] = []
    coef2_mode_devs: list[pyopencl.array.Array] = []
    f_dd_devs: list[pyopencl.array.Array] = []
    dec_devs: list[pyopencl.array.Array] = []
    u_re_devs: list[pyopencl.array.Array] = []
    u_im_devs: list[pyopencl.array.Array] = []
    v_re_devs: list[pyopencl.array.Array] = []
    v_im_devs: list[pyopencl.array.Array] = []

    m_f = m_arr.astype(np.float64)
    jm_ring_np = np.repeat(np.arange(rule.n_lam, dtype=np.int32), n_m)
    jm_is_odd_np = np.tile((m_arr & 1).astype(np.int32), rule.n_lam)

    for ax in range(d):
        ring_of_devs.append(
            cla.to_device(queue, np.ascontiguousarray(rule.ring_of_mode_by_axis[ax]))
        )
        starts = rule.ring_starts_by_axis[ax]
        h_arr = rule.ring_counts_by_axis[ax]
        c1_ax = np.asarray(rule.cos_phi_by_axis[ax], dtype=np.float64)
        s1_ax = np.asarray(rule.sin_phi_by_axis[ax], dtype=np.float64)
        c2_ax = c1_ax * c1_ax - s1_ax * s1_ax
        s2_ax = 2.0 * s1_ax * c1_ax
        pos2_ax = c2_ax >= 0.0
        sgn2_ax = np.where(pos2_ax, 1.0, -1.0)
        coef2_ax = np.where(pos2_ax, -4.0 * s1_ax * s1_ax, 4.0 * c1_ax * c1_ax)
        cos_phi_devs.append(
            cla.to_device(queue, np.ascontiguousarray(c1_ax, dtype=dt))
        )
        sin_phi_devs.append(
            cla.to_device(queue, np.ascontiguousarray(s1_ax, dtype=dt))
        )
        c2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(c2_ax, dtype=dt))
        )
        s2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(s2_ax, dtype=dt))
        )
        sgn2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(sgn2_ax, dtype=dt))
        )
        coef2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(coef2_ax, dtype=dt))
        )

        r_coeff = np.empty((rule.n_lam, n_m), dtype=np.float64)
        r_sgn = np.empty((rule.n_lam, n_m), dtype=np.float64)
        c_sc = np.empty((rule.n_lam, n_m), dtype=np.float64)
        s_sc = np.empty((rule.n_lam, n_m), dtype=np.float64)
        if d < 3:
            rev_dense = np.arange(rule.n_lam, dtype=np.int32)[:, None]
            val_dense = np.ones((rule.n_lam, 1), dtype=dt)
            r_coeff.fill(0.0)
            r_sgn.fill(1.0)
            c_sc[:, 0] = rule.rad_weights
            c_sc[:, 1] = rule.rad_weights
            c_sc[:, 2] = 0.0
            s_sc.fill(0.0)
        else:
            n_rmax_ax = int(np.max(h_arr))
            rev_dense = np.zeros((rule.n_lam, n_rmax_ax), dtype=np.int32)
            val_dense = np.zeros((rule.n_lam, n_rmax_ax), dtype=dt)
            for k_ring in range(rule.n_lam):
                s0 = int(starts[k_ring])
                s1 = int(starts[k_ring + 1])
                hk = s1 - s0
                pad = n_rmax_ax - hk
                rev_dense[k_ring, :pad] = s0
                rev_dense[k_ring, pad:] = np.arange(
                    s1 - 1, s0 - 1, -1, dtype=np.int32
                )
                val_dense[k_ring, pad:] = dt.type(1.0)
                h_k = float(h_arr[k_ring])
                dphi = math.pi / h_k
                phi0 = 0.5 * dphi
                alpha = m_f * phi0
                beta = m_f * dphi
                cb = np.cos(beta)
                ca = np.cos(alpha)
                sa = np.sin(alpha)
                pos = cb >= 0.0
                r_sgn[k_ring] = np.where(pos, 1.0, -1.0)
                r_coeff[k_ring] = np.where(pos, -4.0 * sa * sa, 4.0 * ca * ca)
                w_sc = float(rule.rad_weights[k_ring]) / h_k
                c_sc[k_ring] = w_sc * ca
                s_sc[k_ring] = w_sc * sa

        ring_rev_idx_devs.append(
            cla.to_device(queue, np.ascontiguousarray(rev_dense))
        )
        ring_valid_devs.append(cla.to_device(queue, np.ascontiguousarray(val_dense)))
        e2t_rc_devs.append(
            cla.to_device(queue, np.ascontiguousarray(r_coeff.ravel(), dtype=dt))
        )
        e2t_rs_devs.append(
            cla.to_device(queue, np.ascontiguousarray(r_sgn.ravel(), dtype=dt))
        )
        e2t_cs_devs.append(
            cla.to_device(queue, np.ascontiguousarray(c_sc.ravel(), dtype=dt))
        )
        e2t_ss_devs.append(
            cla.to_device(queue, np.ascontiguousarray(s_sc.ravel(), dtype=dt))
        )
        lm = rule.lam_mode_by_axis[ax]
        f_dd = np.vstack([1.0 + 2.0 * lm, 1.0 + 3.0 * lm]).astype(dt)
        f_dd_devs.append(cla.to_device(queue, np.ascontiguousarray(f_dd)))
        d1 = rule.d1_step_by_axis[ax]
        dec_p = np.vstack([d1 * d1, d1 * d1 * d1]).astype(dt)
        dec_devs.append(cla.to_device(queue, np.ascontiguousarray(dec_p)))
        ku = rule.k_u_by_axis[ax]
        kv = rule.k_v_by_axis[ax]
        p_idx = np.arange(4, dtype=np.float64)[:, None]
        u_re_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.cos(p_idx * ku[None, :]), dtype=dt)
            )
        )
        u_im_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.sin(p_idx * ku[None, :]), dtype=dt)
            )
        )
        v_re_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.cos(p_idx * kv[None, :]), dtype=dt)
            )
        )
        v_im_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.sin(p_idx * kv[None, :]), dtype=dt)
            )
        )

    cone_offs, _, _ = canonical_list2_cone_tables(d)
    du_abs_l, du_sgn_l, dv_abs_l, dv_sgn_l, dd3_l = [], [], [], [], []
    for c_id in range(2 * d):
        ua, us, va, vs, d3 = _encode_sep_offset_luts(queue, cone_offs[c_id], dt)
        du_abs_l.append(ua)
        du_sgn_l.append(us)
        dv_abs_l.append(va)
        dv_sgn_l.append(vs)
        dd3_l.append(d3)

    lifting_ops_dev: Any = None
    if lifting_spec is not None:
        from volumential.fmm.taylor_m2l._lifting import upload_monomial_lifting_ops

        lifting_ops_dev = upload_monomial_lifting_ops(
            queue, lifting_spec, rule, box_extent, dt
        )

    hprop: Any | None = None
    if ops.helmholtz_prop_rule is not None:
        from volumential.fmm.taylor_m2l._helmholtz_exp import (
            upload_helmholtz_prop_ops,
        )

        hprop = upload_helmholtz_prop_ops(
            queue, ops.helmholtz_prop_rule, p, n_m, ops.basis.rho, dt
        )

    built = MonomialLevelDeviceOps(
        ops=ops,
        work_dtype=dt,
        c2f_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.c2f_val, dtype=dt)
        ),
        c2f_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.c2f_col, dtype=np.int32)
        ),
        f2c_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.f2c_val, dtype=dt)
        ),
        f2c_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.f2c_col, dtype=np.int32)
        ),
        lam_pows_dev=cla.to_device(queue, np.ascontiguousarray(lam_pows, dtype=dt)),
        s_rho_dev=cla.to_device(queue, np.ascontiguousarray(ops.s_rho, dtype=dt)),
        ch_bits_lsb_dev=cla.to_device(queue, np.ascontiguousarray(ch_bits_lsb)),
        m_bits_lsb_dev=cla.to_device(queue, np.ascontiguousarray(m_bits_lsb)),
        r_valid_m_dev=cla.to_device(queue, np.ascontiguousarray(r_valid_m)),
        even_m_rev_dev=cla.to_device(queue, np.ascontiguousarray(even_m_rev)),
        odd_m_rev_dev=cla.to_device(queue, np.ascontiguousarray(odd_m_rev)),
        zero_m_dev=cla.to_device(queue, zero_m),
        zero_mode_dev=cla.to_device(queue, zero_mode),
        ring_of_mode_dev=tuple(ring_of_devs),
        ring_mode_rev_idx_dev=tuple(ring_rev_idx_devs),
        ring_valid_dev=tuple(ring_valid_devs),
        jm_ring_dev=cla.to_device(queue, np.ascontiguousarray(jm_ring_np)),
        jm_is_odd_dev=cla.to_device(queue, np.ascontiguousarray(jm_is_odd_np)),
        e2t_reinsch_coeff_dev=tuple(e2t_rc_devs),
        e2t_reinsch_sgn_dev=tuple(e2t_rs_devs),
        e2t_cos_out_scale_dev=tuple(e2t_cs_devs),
        e2t_sin_out_scale_dev=tuple(e2t_ss_devs),
        cos_phi_dev=tuple(cos_phi_devs),
        sin_phi_dev=tuple(sin_phi_devs),
        c2_mode_dev=tuple(c2_mode_devs),
        s2_mode_dev=tuple(s2_mode_devs),
        sgn2_mode_dev=tuple(sgn2_mode_devs),
        coef2_mode_dev=tuple(coef2_mode_devs),
        f_dd_pow_dev=tuple(f_dd_devs),
        dec_pow_dev=tuple(dec_devs),
        u_re_pow_dev=tuple(u_re_devs),
        u_im_pow_dev=tuple(u_im_devs),
        v_re_pow_dev=tuple(v_re_devs),
        v_im_pow_dev=tuple(v_im_devs),
        cid_du_abs_dev=tuple(du_abs_l),
        cid_du_sgn_dev=tuple(du_sgn_l),
        cid_dv_abs_dev=tuple(dv_abs_l),
        cid_dv_sgn_dev=tuple(dv_sgn_l),
        cid_dd3_dev=tuple(dd3_l),
        swap_z2y_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2y_val, dtype=dt)
        ),
        swap_z2y_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2y_col, dtype=np.int32)
        ),
        swap_z2x_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2x_val, dtype=dt)
        ),
        swap_z2x_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2x_col, dtype=np.int32)
        ),
        swap_y2z_t_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_y2z_t_val, dtype=dt)
        ),
        swap_y2z_t_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_y2z_t_col, dtype=np.int32)
        ),
        swap_x2z_t_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_x2z_t_val, dtype=dt)
        ),
        swap_x2z_t_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_x2z_t_col, dtype=np.int32)
        ),
        lifting_ops=lifting_ops_dev,
        helmholtz_prop=hprop,
    )
    cache[key] = built
    return built


def upload_bessel_level_ops(
    queue: cl.CommandQueue,
    order: int,
    kind: str,
    box_extent: float,
    kappa: float,
    tol: float,
    work_dtype: np.dtype[Any],
    cache: dict[tuple[Any, ...], BesselLevelDeviceOps],
    *,
    dim: int = 3,
    use_so3: bool = False,
    use_recurrence: bool = False,
) -> BesselLevelDeviceOps:
    """Build (or fetch from *cache*) device-resident Bessel M2L tables."""
    d = int(dim)
    dt = np.dtype(work_dtype)
    b_key = float(f"{float(box_extent):.12g}")
    key = (
        "bessel",
        bool(use_so3),
        bool(use_recurrence),
        d,
        int(order),
        kind,
        b_key,
        float(kappa),
        float(tol),
        dt.str,
    )
    hit = cache.get(key)
    if hit is not None:
        return hit

    if use_so3:
        ops = build_so3_bessel_exp_operators(
            order, kind=kind, tol=tol, box_extent=box_extent, kappa=kappa
        )
    elif use_recurrence and d == 2:
        from volumential.fmm.taylor_m2l.recurrence_basis import (
            build_recurrence_bessel_exp_operators,
        )

        ops = build_recurrence_bessel_exp_operators(
            order, kind=kind, tol=tol, box_extent=box_extent, param=kappa, dim=d
        )
    else:
        ops = build_legendre_bessel_exp_operators(
            order, kind=kind, tol=tol, box_extent=box_extent, kappa=kappa, dim=d
        )
    rule = ops.rule
    n_m = ops.n_m
    m_max = n_m - 1
    m_arr = np.arange(n_m, dtype=np.int32)
    if d == 3:
        even_m_rev = np.asarray(list(range((m_max // 2) * 2, 0, -2)), dtype=np.int32)
        odd_m_rev = np.asarray(
            list(range(((m_max - 1) // 2) * 2 + 1, 0, -2)), dtype=np.int32
        )
        if even_m_rev.size == 0:
            even_m_rev = np.asarray([0], dtype=np.int32)
        if odd_m_rev.size == 0:
            odd_m_rev = np.asarray([1], dtype=np.int32)
    else:
        even_m_rev = np.asarray([2], dtype=np.int32)
        odd_m_rev = np.asarray([1], dtype=np.int32)
    zero_m = np.asarray([0], dtype=np.int32)
    zero_mode = np.asarray([0], dtype=np.int32)

    ring_of_devs: list[pyopencl.array.Array] = []
    ring_rev_idx_devs: list[pyopencl.array.Array] = []
    ring_valid_devs: list[pyopencl.array.Array] = []
    e2t_rc_devs: list[pyopencl.array.Array] = []
    e2t_rs_devs: list[pyopencl.array.Array] = []
    e2t_cs_devs: list[pyopencl.array.Array] = []
    e2t_ss_devs: list[pyopencl.array.Array] = []
    cos_phi_devs: list[pyopencl.array.Array] = []
    sin_phi_devs: list[pyopencl.array.Array] = []
    c2_mode_devs: list[pyopencl.array.Array] = []
    s2_mode_devs: list[pyopencl.array.Array] = []
    sgn2_mode_devs: list[pyopencl.array.Array] = []
    coef2_mode_devs: list[pyopencl.array.Array] = []
    f_dd_devs: list[pyopencl.array.Array] = []
    dec_devs: list[pyopencl.array.Array] = []
    u_re_devs: list[pyopencl.array.Array] = []
    u_im_devs: list[pyopencl.array.Array] = []
    v_re_devs: list[pyopencl.array.Array] = []
    v_im_devs: list[pyopencl.array.Array] = []

    m_f = m_arr.astype(np.float64)
    jm_ring_np = np.repeat(np.arange(rule.n_lam, dtype=np.int32), n_m)
    jm_is_odd_np = np.tile((m_arr & 1).astype(np.int32), rule.n_lam)

    for ax in range(d):
        ring_of_devs.append(
            cla.to_device(queue, np.ascontiguousarray(rule.ring_of_mode_by_axis[ax]))
        )
        starts = rule.ring_starts_by_axis[ax]
        h_arr = rule.ring_counts_by_axis[ax]
        c1_ax = np.asarray(rule.cos_phi_by_axis[ax], dtype=np.float64)
        s1_ax = np.asarray(rule.sin_phi_by_axis[ax], dtype=np.float64)
        c2_ax = c1_ax * c1_ax - s1_ax * s1_ax
        s2_ax = 2.0 * s1_ax * c1_ax
        pos2_ax = c2_ax >= 0.0
        sgn2_ax = np.where(pos2_ax, 1.0, -1.0)
        coef2_ax = np.where(pos2_ax, -4.0 * s1_ax * s1_ax, 4.0 * c1_ax * c1_ax)
        cos_phi_devs.append(
            cla.to_device(queue, np.ascontiguousarray(c1_ax, dtype=dt))
        )
        sin_phi_devs.append(
            cla.to_device(queue, np.ascontiguousarray(s1_ax, dtype=dt))
        )
        c2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(c2_ax, dtype=dt))
        )
        s2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(s2_ax, dtype=dt))
        )
        sgn2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(sgn2_ax, dtype=dt))
        )
        coef2_mode_devs.append(
            cla.to_device(queue, np.ascontiguousarray(coef2_ax, dtype=dt))
        )

        r_coeff = np.empty((rule.n_lam, n_m), dtype=np.float64)
        r_sgn = np.empty((rule.n_lam, n_m), dtype=np.float64)
        c_sc = np.empty((rule.n_lam, n_m), dtype=np.float64)
        s_sc = np.empty((rule.n_lam, n_m), dtype=np.float64)
        if d < 3:
            rev_dense = np.arange(rule.n_lam, dtype=np.int32)[:, None]
            val_dense = np.ones((rule.n_lam, 1), dtype=dt)
            r_coeff.fill(0.0)
            r_sgn.fill(1.0)
            c_sc[:, 0] = rule.rad_weights
            c_sc[:, 1] = rule.rad_weights
            c_sc[:, 2] = 0.0
            s_sc.fill(0.0)
        else:
            n_rmax_ax = int(np.max(h_arr))
            rev_dense = np.zeros((rule.n_lam, n_rmax_ax), dtype=np.int32)
            val_dense = np.zeros((rule.n_lam, n_rmax_ax), dtype=dt)
            for k_ring in range(rule.n_lam):
                s0 = int(starts[k_ring])
                s1 = int(starts[k_ring + 1])
                hk = s1 - s0
                pad = n_rmax_ax - hk
                rev_dense[k_ring, :pad] = s0
                rev_dense[k_ring, pad:] = np.arange(
                    s1 - 1, s0 - 1, -1, dtype=np.int32
                )
                val_dense[k_ring, pad:] = dt.type(1.0)
                h_k = float(h_arr[k_ring])
                dphi = math.pi / h_k
                phi0 = 0.5 * dphi
                alpha = m_f * phi0
                beta = m_f * dphi
                cb = np.cos(beta)
                ca = np.cos(alpha)
                sa = np.sin(alpha)
                pos = cb >= 0.0
                r_sgn[k_ring] = np.where(pos, 1.0, -1.0)
                r_coeff[k_ring] = np.where(pos, -4.0 * sa * sa, 4.0 * ca * ca)
                w_sc = float(rule.rad_weights[k_ring]) / h_k
                c_sc[k_ring] = w_sc * ca
                s_sc[k_ring] = w_sc * sa

        ring_rev_idx_devs.append(
            cla.to_device(queue, np.ascontiguousarray(rev_dense))
        )
        ring_valid_devs.append(cla.to_device(queue, np.ascontiguousarray(val_dense)))
        e2t_rc_devs.append(
            cla.to_device(queue, np.ascontiguousarray(r_coeff.ravel(), dtype=dt))
        )
        e2t_rs_devs.append(
            cla.to_device(queue, np.ascontiguousarray(r_sgn.ravel(), dtype=dt))
        )
        e2t_cs_devs.append(
            cla.to_device(queue, np.ascontiguousarray(c_sc.ravel(), dtype=dt))
        )
        e2t_ss_devs.append(
            cla.to_device(queue, np.ascontiguousarray(s_sc.ravel(), dtype=dt))
        )
        lm = rule.lam_mode_by_axis[ax]
        f_dd = np.vstack([1.0 + 2.0 * lm, 1.0 + 3.0 * lm]).astype(dt)
        f_dd_devs.append(cla.to_device(queue, np.ascontiguousarray(f_dd)))
        d1 = rule.d1_step_by_axis[ax]
        dec_p = np.vstack([d1 * d1, d1 * d1 * d1]).astype(dt)
        dec_devs.append(cla.to_device(queue, np.ascontiguousarray(dec_p)))
        ku = rule.k_u_by_axis[ax]
        kv = rule.k_v_by_axis[ax]
        p_idx = np.arange(4, dtype=np.float64)[:, None]
        u_re_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.cos(p_idx * ku[None, :]), dtype=dt)
            )
        )
        u_im_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.sin(p_idx * ku[None, :]), dtype=dt)
            )
        )
        v_re_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.cos(p_idx * kv[None, :]), dtype=dt)
            )
        )
        v_im_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.sin(p_idx * kv[None, :]), dtype=dt)
            )
        )

    cone_offs, _, _ = canonical_list2_cone_tables(d)
    du_abs_l, du_sgn_l, dv_abs_l, dv_sgn_l, dd3_l = [], [], [], [], []
    for c_id in range(2 * d):
        ua, us, va, vs, d3 = _encode_sep_offset_luts(queue, cone_offs[c_id], dt)
        du_abs_l.append(ua)
        du_sgn_l.append(us)
        dv_abs_l.append(va)
        dv_sgn_l.append(vs)
        dd3_l.append(d3)

    e2t_cs_np = np.ascontiguousarray(ops.e2t_ch // n_m, dtype=np.int32)
    e2t_m_np = np.ascontiguousarray(ops.e2t_ch % n_m, dtype=np.int32)

    pre_v_devs = tuple(
        cla.to_device(queue, np.ascontiguousarray(a, dtype=dt))
        if a is not None
        else None
        for a in ops.pre_val_by_axis
    )
    pre_c_devs = tuple(
        cla.to_device(queue, np.ascontiguousarray(a, dtype=np.int32))
        if a is not None
        else None
        for a in ops.pre_col_by_axis
    )
    post_v_devs = tuple(
        cla.to_device(queue, np.ascontiguousarray(a, dtype=dt))
        if a is not None
        else None
        for a in ops.post_val_by_axis
    )
    post_c_devs = tuple(
        cla.to_device(queue, np.ascontiguousarray(a, dtype=np.int32))
        if a is not None
        else None
        for a in ops.post_col_by_axis
    )

    built = BesselLevelDeviceOps(
        ops=ops,
        work_dtype=dt,
        w_ev0_dev=cla.to_device(queue, np.ascontiguousarray(ops.w_ev0, dtype=dt)),
        w_od0_dev=cla.to_device(queue, np.ascontiguousarray(ops.w_od0, dtype=dt)),
        w_ev1_dev=(
            cla.to_device(queue, np.ascontiguousarray(ops.w_ev1, dtype=dt))
            if ops.w_ev1 is not None
            else None
        ),
        w_od1_dev=(
            cla.to_device(queue, np.ascontiguousarray(ops.w_od1, dtype=dt))
            if ops.w_od1 is not None
            else None
        ),
        idx_ev_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.idx_ev, dtype=np.int32)
        ),
        idx_od_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.idx_od, dtype=np.int32)
        ),
        e2t_w0_dev=cla.to_device(queue, np.ascontiguousarray(ops.e2t_w0, dtype=dt)),
        e2t_w1_dev=(
            cla.to_device(queue, np.ascontiguousarray(ops.e2t_w1, dtype=dt))
            if ops.e2t_w1 is not None
            else None
        ),
        e2t_cs_dev=cla.to_device(queue, e2t_cs_np),
        e2t_m_dev=cla.to_device(queue, e2t_m_np),
        e2t_pz_sgn_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.e2t_pz_sgn, dtype=dt)
        ),
        even_m_rev_dev=cla.to_device(queue, np.ascontiguousarray(even_m_rev)),
        odd_m_rev_dev=cla.to_device(queue, np.ascontiguousarray(odd_m_rev)),
        zero_m_dev=cla.to_device(queue, zero_m),
        zero_mode_dev=cla.to_device(queue, zero_mode),
        ring_of_mode_dev=tuple(ring_of_devs),
        ring_mode_rev_idx_dev=tuple(ring_rev_idx_devs),
        ring_valid_dev=tuple(ring_valid_devs),
        jm_ring_dev=cla.to_device(queue, np.ascontiguousarray(jm_ring_np)),
        jm_is_odd_dev=cla.to_device(queue, np.ascontiguousarray(jm_is_odd_np)),
        e2t_reinsch_coeff_dev=tuple(e2t_rc_devs),
        e2t_reinsch_sgn_dev=tuple(e2t_rs_devs),
        e2t_cos_out_scale_dev=tuple(e2t_cs_devs),
        e2t_sin_out_scale_dev=tuple(e2t_ss_devs),
        cos_phi_dev=tuple(cos_phi_devs),
        sin_phi_dev=tuple(sin_phi_devs),
        c2_mode_dev=tuple(c2_mode_devs),
        s2_mode_dev=tuple(s2_mode_devs),
        sgn2_mode_dev=tuple(sgn2_mode_devs),
        coef2_mode_dev=tuple(coef2_mode_devs),
        f_dd_pow_dev=tuple(f_dd_devs),
        dec_pow_dev=tuple(dec_devs),
        u_re_pow_dev=tuple(u_re_devs),
        u_im_pow_dev=tuple(u_im_devs),
        v_re_pow_dev=tuple(v_re_devs),
        v_im_pow_dev=tuple(v_im_devs),
        cid_du_abs_dev=tuple(du_abs_l),
        cid_du_sgn_dev=tuple(du_sgn_l),
        cid_dv_abs_dev=tuple(dv_abs_l),
        cid_dv_sgn_dev=tuple(dv_sgn_l),
        cid_dd3_dev=tuple(dd3_l),
        pre_val_dev_by_axis=pre_v_devs,
        pre_col_dev_by_axis=pre_c_devs,
        post_val_dev_by_axis=post_v_devs,
        post_col_dev_by_axis=post_c_devs,
    )
    cache[key] = built
    return built


def _kernel_axis_refl_signs(
    parsed: ParsedTaylorKernel, axis_pair: int
) -> tuple[float, float, float]:
    """Return kernel reflection parity ``(sgn_u, sgn_v, sgn_d)`` in local cone
    frame."""
    if parsed.kind == "stresslet" and len(parsed.tensor_comps) == 3:
        g_sgns = [
            (-1.0 if sum(1 for c in parsed.tensor_comps if c == a) % 2 else 1.0)
            for a in range(parsed.dim)
        ]
    elif parsed.tensor_comps and len(parsed.tensor_comps) == 2:
        ic, jc = parsed.tensor_comps
        g_sgns = [
            (-1.0 if ((ic == a) != (jc == a)) else 1.0) for a in range(parsed.dim)
        ]
    elif (
        parsed.kind == "symbolic"
        and not parsed.is_isotropic
        and parsed.dim in (2, 3)
    ):
        from volumential.fmm.taylor_m2l.operators import (
            symbolic_kernel_axis_refl_signs,
        )

        g_sgns = list(symbolic_kernel_axis_refl_signs(parsed))
    else:
        return (1.0, 1.0, 1.0)
    if parsed.dim == 2:
        if axis_pair == 0:
            return (g_sgns[0], 1.0, g_sgns[1])
        return (g_sgns[1], 1.0, g_sgns[0])
    if axis_pair == 0:
        return (g_sgns[0], g_sgns[1], g_sgns[2])
    if axis_pair == 1:
        return (g_sgns[2], g_sgns[0], g_sgns[1])
    return (g_sgns[1], g_sgns[2], g_sgns[0])


def upload_svd_level_ops(
    queue: cl.CommandQueue,
    order: int,
    parsed: ParsedTaylorKernel,
    box_extent: float,
    tol: float,
    work_dtype: np.dtype[Any],
    cache: dict[tuple[Any, ...], SVDLevelDeviceOps],
    *,
    basis_kind: str = "monomial",
    pde_terms_phys: tuple[tuple[tuple[int, ...], complex], ...] | None = None,
    use_so3: bool = False,
) -> SVDLevelDeviceOps:
    """Build (or fetch from *cache*) device-resident :math:`2d`-cone SVD ops."""
    d = parsed.dim
    dt = np.dtype(work_dtype)
    use_homog = parsed.is_homogeneous and pde_terms_phys is None
    eff_ext = 1.0 if use_homog else float(f"{float(box_extent):.12g}")
    ext_scale = parsed.extent_scale(box_extent) if use_homog else 1.0
    key = (
        basis_kind,
        bool(use_so3),
        d,
        int(order),
        parsed,
        eff_ext,
        float(tol),
        dt.str,
        float(f"{ext_scale:.12g}"),
        pde_terms_phys,
    )
    hit = cache.get(key)
    if hit is not None:
        return hit

    if use_so3:
        ops = build_so3_svd_operators(order, parsed, tol=tol, box_extent=eff_ext)
    elif basis_kind == "recurrence":
        from volumential.fmm.taylor_m2l.recurrence_basis import (
            build_recurrence_svd_operators,
        )

        ops = build_recurrence_svd_operators(
            order,
            parsed,
            tol=tol,
            box_extent=eff_ext,
            pde_terms_phys=(
                dict(pde_terms_phys) if pde_terms_phys is not None else None
            ),
        )
    elif basis_kind == "legendre":
        ops = build_legendre_svd_operators(
            order,
            parsed,
            tol=tol,
            box_extent=eff_ext,
            pde_terms_phys=(
                dict(pde_terms_phys) if pde_terms_phys is not None else None
            ),
        )
    else:
        ops = build_svd_operators(order, parsed, tol=tol, box_extent=eff_ext)
    is_cplx = ops.is_complex
    full_signed = bool(ops.full_signed_cones)

    pair_devs: list[SVDConePairDeviceOps] = []
    # Strictly transient per-call deduplication while ``ops.cone_pair_ops``
    # retains strong references to every ``cp`` across the axis loop.
    cached_by_id: dict[int, SVDConePairDeviceOps] = {}
    signed_1d = (d == 1 and not parsed.is_isotropic) or full_signed
    for ax in range(d):
        cp = ops.cone_pair_ops[ax]
        if id(cp) in cached_by_id and parsed.is_isotropic and pde_terms_phys is None:
            pair_devs.append(cached_by_id[id(cp)])
            continue
        if full_signed:
            ks_u, ks_v, ks_d = 1.0, 1.0, 1.0
        else:
            ks_u, ks_v, ks_d = _kernel_axis_refl_signs(parsed, ax)
        u_sx = (cp.u_sgn_x * ks_u).astype(dt)
        u_sy = (cp.u_sgn_y * ks_v).astype(dt)
        u_sz = (cp.u_sgn_z * ks_d).astype(dt)
        v_sx = cp.v_sgn_x.astype(dt)
        v_sy = cp.v_sgn_y.astype(dt)
        v_sz = cp.v_sgn_z.astype(dt)

        v_pos = cp.v_mat.conj()
        v_neg = v_pos if signed_1d else (v_pos * v_sz[None, :])
        u_pos = cp.u_mat.T
        u_neg = u_pos if signed_1d else (u_pos * u_sz[:, None])
        c_t = np.transpose(cp.c_quad, (0, 2, 1))

        if is_cplx:
            dev_cp = SVDConePairDeviceOps(
                rank=cp.rank,
                v_h_pos_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(v_pos), dtype=dt)
                ),
                v_h_pos_im=cla.to_device(
                    queue, np.ascontiguousarray(np.imag(v_pos), dtype=dt)
                ),
                v_h_neg_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(v_neg), dtype=dt)
                ),
                v_h_neg_im=cla.to_device(
                    queue, np.ascontiguousarray(np.imag(v_neg), dtype=dt)
                ),
                u_t_pos_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(u_pos), dtype=dt)
                ),
                u_t_pos_im=cla.to_device(
                    queue, np.ascontiguousarray(np.imag(u_pos), dtype=dt)
                ),
                u_t_neg_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(u_neg), dtype=dt)
                ),
                u_t_neg_im=cla.to_device(
                    queue, np.ascontiguousarray(np.imag(u_neg), dtype=dt)
                ),
                c_quad_t_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(c_t), dtype=dt)
                ),
                c_quad_t_im=cla.to_device(
                    queue, np.ascontiguousarray(np.imag(c_t), dtype=dt)
                ),
                u_sx_dev=cla.to_device(queue, np.ascontiguousarray(u_sx)),
                u_sy_dev=cla.to_device(queue, np.ascontiguousarray(u_sy)),
                v_sx_dev=cla.to_device(queue, np.ascontiguousarray(v_sx)),
                v_sy_dev=cla.to_device(queue, np.ascontiguousarray(v_sy)),
            )
        else:
            dev_cp = SVDConePairDeviceOps(
                rank=cp.rank,
                v_h_pos_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(v_pos), dtype=dt)
                ),
                v_h_pos_im=None,
                v_h_neg_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(v_neg), dtype=dt)
                ),
                v_h_neg_im=None,
                u_t_pos_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(u_pos), dtype=dt)
                ),
                u_t_pos_im=None,
                u_t_neg_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(u_neg), dtype=dt)
                ),
                u_t_neg_im=None,
                c_quad_t_re=cla.to_device(
                    queue, np.ascontiguousarray(np.real(c_t), dtype=dt)
                ),
                c_quad_t_im=None,
                u_sx_dev=cla.to_device(queue, np.ascontiguousarray(u_sx)),
                u_sy_dev=cla.to_device(queue, np.ascontiguousarray(u_sy)),
                v_sx_dev=cla.to_device(queue, np.ascontiguousarray(v_sx)),
                v_sy_dev=cla.to_device(queue, np.ascontiguousarray(v_sy)),
            )
        cached_by_id[id(cp)] = dev_cp
        pair_devs.append(dev_cp)

    cone_offs, _, _ = canonical_list2_cone_tables(d)
    qid_l, fx_l, fy_l = [], [], []
    for c_id in range(2 * d):
        offs = cone_offs[c_id]
        n_offs_c = int(offs.shape[0])
        if full_signed:
            ax = c_id // 2
            n_pos = int(cone_offs[2 * ax].shape[0])
            q_off = n_pos if (c_id & 1) == 1 else 0
            qid = np.arange(q_off, q_off + n_offs_c, dtype=np.int32)
            fx = np.zeros(n_offs_c, dtype=np.int32)
            fy = np.zeros(n_offs_c, dtype=np.int32)
        elif d == 3:
            du, dv, dd = offs[:, 0], offs[:, 1], offs[:, 2]
            qid = ((dd - 2) * 16 + np.abs(du) * 4 + np.abs(dv)).astype(np.int32)
            fx = (du < 0).astype(np.int32)
            fy = (dv < 0).astype(np.int32)
        elif d == 2:
            du, dd = offs[:, 0], offs[:, 1]
            qid = ((dd - 2) * 4 + np.abs(du)).astype(np.int32)
            fx = (du < 0).astype(np.int32)
            fy = np.zeros(n_offs_c, dtype=np.int32)
        else:
            dd = offs[:, 0]
            q_off = 2 if (signed_1d and c_id == 1) else 0
            qid = (dd - 2 + q_off).astype(np.int32)
            fx = np.zeros(n_offs_c, dtype=np.int32)
            fy = np.zeros(n_offs_c, dtype=np.int32)
        qid_l.append(cla.to_device(queue, np.ascontiguousarray(qid)))
        fx_l.append(cla.to_device(queue, np.ascontiguousarray(fx)))
        fy_l.append(cla.to_device(queue, np.ascontiguousarray(fy)))

    built = SVDLevelDeviceOps(
        ops=ops,
        work_dtype=dt,
        extent_scale=float(ext_scale),
        cone_pair_dev=tuple(pair_devs),
        cid_qid_dev=tuple(qid_l),
        cid_fx_dev=tuple(fx_l),
        cid_fy_dev=tuple(fy_l),
        swap_z2y_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2y_val, dtype=dt)
        ),
        swap_z2y_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2y_col, dtype=np.int32)
        ),
        swap_z2x_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2x_val, dtype=dt)
        ),
        swap_z2x_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_z2x_col, dtype=np.int32)
        ),
        swap_y2z_t_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_y2z_t_val, dtype=dt)
        ),
        swap_y2z_t_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_y2z_t_col, dtype=np.int32)
        ),
        swap_x2z_t_val_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_x2z_t_val, dtype=dt)
        ),
        swap_x2z_t_col_dev=cla.to_device(
            queue, np.ascontiguousarray(ops.swap_x2z_t_col, dtype=np.int32)
        ),
    )
    cache[key] = built
    return built
