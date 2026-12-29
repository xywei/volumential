# SPDX-License-Identifier: MIT
"""Device table containers and upload helper for propagating Helmholtz M2L."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.fmm.taylor_m2l._helmholtz_exp._quadrature import (
    HelmholtzPropQuadratureRule,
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


@dataclass
class HelmholtzPropDeviceOps:
    """Device-resident compact 1D propagating-band tables for one tree level."""

    rule: HelmholtzPropQuadratureRule
    work_dtype: np.dtype[Any]
    xi_pows_dev: pyopencl.array.Array
    kz_rho_dev: pyopencl.array.Array
    jm_ring_dev: pyopencl.array.Array
    jm_is_odd_dev: pyopencl.array.Array
    ring_of_mode_dev: tuple[pyopencl.array.Array, ...]
    ring_mode_rev_idx_dev: tuple[pyopencl.array.Array, ...]
    ring_valid_dev: tuple[pyopencl.array.Array, ...]
    e2t_reinsch_coeff_dev: tuple[pyopencl.array.Array, ...]
    e2t_reinsch_sgn_dev: tuple[pyopencl.array.Array, ...]
    e2t_half_c_dev: tuple[pyopencl.array.Array, ...]
    e2t_sin_c_dev: tuple[pyopencl.array.Array, ...]
    e2t_w_scale_dev: tuple[pyopencl.array.Array, ...]
    cos_phi_dev: tuple[pyopencl.array.Array, ...]
    sin_phi_dev: tuple[pyopencl.array.Array, ...]
    c2_mode_dev: tuple[pyopencl.array.Array, ...]
    s2_mode_dev: tuple[pyopencl.array.Array, ...]
    sgn2_mode_dev: tuple[pyopencl.array.Array, ...]
    coef2_mode_dev: tuple[pyopencl.array.Array, ...]
    dec_re_pow_dev: tuple[pyopencl.array.Array, ...]
    dec_im_pow_dev: tuple[pyopencl.array.Array, ...]
    u_re_pow_dev: tuple[pyopencl.array.Array, ...]
    u_im_pow_dev: tuple[pyopencl.array.Array, ...]
    v_re_pow_dev: tuple[pyopencl.array.Array, ...]
    v_im_pow_dev: tuple[pyopencl.array.Array, ...]


def upload_helmholtz_prop_ops(
    queue: cl.CommandQueue,
    rule: HelmholtzPropQuadratureRule,
    order: int,
    n_m: int,
    rho: float,
    work_dtype: np.dtype[Any],
) -> HelmholtzPropDeviceOps:
    """Upload compact 1D propagating-band tables to *queue*."""
    dt = np.dtype(work_dtype)
    d = rule.dim
    p = int(order)
    n_lam = rule.n_lam

    xi_rho = np.asarray(rho * rule.xi, dtype=np.float64)
    kz_rho = np.asarray(rho * rule.kz, dtype=np.float64)
    xi_pows = np.ones((5, n_lam), dtype=np.float64)
    for kb_idx in range(5):
        pwr = 1 << kb_idx
        if (d == 3 and (pwr <= p or kb_idx <= 1)) or (d == 2 and kb_idx <= 1):
            xi_pows[kb_idx, :] = xi_rho**pwr

    m_arr = np.arange(n_m, dtype=np.int32)
    m_f = m_arr.astype(np.float64)
    jm_ring_np = np.repeat(np.arange(n_lam, dtype=np.int32), n_m)
    jm_is_odd_np = np.tile((m_arr & 1).astype(np.int32), n_lam)

    ring_of_devs: list[pyopencl.array.Array] = []
    ring_rev_devs: list[pyopencl.array.Array] = []
    ring_val_devs: list[pyopencl.array.Array] = []
    rc_devs: list[pyopencl.array.Array] = []
    rs_devs: list[pyopencl.array.Array] = []
    hc_devs: list[pyopencl.array.Array] = []
    sc_devs: list[pyopencl.array.Array] = []
    ws_devs: list[pyopencl.array.Array] = []
    c1_devs: list[pyopencl.array.Array] = []
    s1_devs: list[pyopencl.array.Array] = []
    c2_devs: list[pyopencl.array.Array] = []
    s2_devs: list[pyopencl.array.Array] = []
    sgn2_devs: list[pyopencl.array.Array] = []
    coef2_devs: list[pyopencl.array.Array] = []
    dec_re_devs: list[pyopencl.array.Array] = []
    dec_im_devs: list[pyopencl.array.Array] = []
    u_re_devs: list[pyopencl.array.Array] = []
    u_im_devs: list[pyopencl.array.Array] = []
    v_re_devs: list[pyopencl.array.Array] = []
    v_im_devs: list[pyopencl.array.Array] = []

    p_idx = np.arange(4, dtype=np.float64)[:, None]
    dd_vals = np.array([[2.0], [3.0]], dtype=np.float64)

    for ax in range(d):
        ring_of_devs.append(
            cla.to_device(queue, np.ascontiguousarray(rule.ring_of_mode_by_axis[ax]))
        )
        starts = rule.ring_starts_by_axis[ax]
        m_cnts = rule.ring_counts_by_axis[ax]
        c1_ax = np.asarray(rule.cos_phi_by_axis[ax], dtype=np.float64)
        s1_ax = np.asarray(rule.sin_phi_by_axis[ax], dtype=np.float64)
        c2_ax = c1_ax * c1_ax - s1_ax * s1_ax
        s2_ax = 2.0 * s1_ax * c1_ax
        pos2_ax = c2_ax >= 0.0
        sgn2_ax = np.where(pos2_ax, 1.0, -1.0)
        coef2_ax = np.where(pos2_ax, -4.0 * s1_ax * s1_ax, 4.0 * c1_ax * c1_ax)
        c1_devs.append(cla.to_device(queue, np.ascontiguousarray(c1_ax, dtype=dt)))
        s1_devs.append(cla.to_device(queue, np.ascontiguousarray(s1_ax, dtype=dt)))
        c2_devs.append(cla.to_device(queue, np.ascontiguousarray(c2_ax, dtype=dt)))
        s2_devs.append(cla.to_device(queue, np.ascontiguousarray(s2_ax, dtype=dt)))
        sgn2_devs.append(
            cla.to_device(queue, np.ascontiguousarray(sgn2_ax, dtype=dt))
        )
        coef2_devs.append(
            cla.to_device(queue, np.ascontiguousarray(coef2_ax, dtype=dt))
        )

        n_rmax = int(np.max(m_cnts))
        rev_dense = np.zeros((n_lam, n_rmax), dtype=np.int32)
        val_dense = np.zeros((n_lam, n_rmax), dtype=dt)
        r_coeff = np.empty((n_lam, n_m), dtype=np.float64)
        r_sgn = np.empty((n_lam, n_m), dtype=np.float64)
        half_c = np.empty((n_lam, n_m), dtype=np.float64)
        sin_c = np.empty((n_lam, n_m), dtype=np.float64)
        w_sc_arr = np.empty((n_lam, n_m), dtype=np.float64)

        for k_ring in range(n_lam):
            s0 = int(starts[k_ring])
            s1 = int(starts[k_ring + 1])
            mk = s1 - s0
            pad = n_rmax - mk
            rev_dense[k_ring, :pad] = s0
            rev_dense[k_ring, pad:] = np.arange(s1 - 1, s0 - 1, -1, dtype=np.int32)
            val_dense[k_ring, pad:] = dt.type(1.0)

            dphi = 2.0 * math.pi / float(mk)
            beta = m_f * dphi
            cb = np.cos(beta)
            sb = np.sin(beta)
            hb = 0.5 * beta
            sh = np.sin(hb)
            ch = np.cos(hb)
            pos = cb >= 0.0
            sgn_v = np.where(pos, 1.0, -1.0)
            coeff_v = np.where(pos, -4.0 * sh * sh, 4.0 * ch * ch)
            r_sgn[k_ring] = sgn_v
            r_coeff[k_ring] = coeff_v
            # Unified zero-cancellation Reinsch endpoint coeffs for phi_l = l*dphi
            half_c[k_ring] = -0.5 * sgn_v * coeff_v
            sin_c[k_ring] = (
                np.zeros(n_m, dtype=np.float64) if d == 2 else (sgn_v * sb)
            )
            w_base = float(rule.rad_weights[k_ring]) / float(mk)
            if d == 2:
                w_sc_arr[k_ring, 0] = w_base
                w_sc_arr[k_ring, 1] = w_base
                if n_m > 2:
                    w_sc_arr[k_ring, 2:] = 0.0
            else:
                w_sc_arr[k_ring] = w_base

        ring_rev_devs.append(cla.to_device(queue, np.ascontiguousarray(rev_dense)))
        ring_val_devs.append(cla.to_device(queue, np.ascontiguousarray(val_dense)))
        rc_devs.append(
            cla.to_device(queue, np.ascontiguousarray(r_coeff.ravel(), dtype=dt))
        )
        rs_devs.append(
            cla.to_device(queue, np.ascontiguousarray(r_sgn.ravel(), dtype=dt))
        )
        hc_devs.append(
            cla.to_device(queue, np.ascontiguousarray(half_c.ravel(), dtype=dt))
        )
        sc_devs.append(
            cla.to_device(queue, np.ascontiguousarray(sin_c.ravel(), dtype=dt))
        )
        ws_devs.append(
            cla.to_device(queue, np.ascontiguousarray(w_sc_arr.ravel(), dtype=dt))
        )

        # Absorb global propagating factor i into axial shift:
        # i * exp(i * kz * dd) = -sin(kz * dd) + i * cos(kz * dd).
        kz_m = rule.kz_mode_by_axis[ax]
        ang_d = dd_vals * kz_m[None, :]
        dec_re_devs.append(
            cla.to_device(queue, np.ascontiguousarray(-np.sin(ang_d), dtype=dt))
        )
        dec_im_devs.append(
            cla.to_device(queue, np.ascontiguousarray(np.cos(ang_d), dtype=dt))
        )

        ku = rule.k_u_by_axis[ax]
        kv = rule.k_v_by_axis[ax]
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

    return HelmholtzPropDeviceOps(
        rule=rule,
        work_dtype=dt,
        xi_pows_dev=cla.to_device(queue, np.ascontiguousarray(xi_pows, dtype=dt)),
        kz_rho_dev=cla.to_device(queue, np.ascontiguousarray(kz_rho, dtype=dt)),
        jm_ring_dev=cla.to_device(queue, np.ascontiguousarray(jm_ring_np)),
        jm_is_odd_dev=cla.to_device(queue, np.ascontiguousarray(jm_is_odd_np)),
        ring_of_mode_dev=tuple(ring_of_devs),
        ring_mode_rev_idx_dev=tuple(ring_rev_devs),
        ring_valid_dev=tuple(ring_val_devs),
        e2t_reinsch_coeff_dev=tuple(rc_devs),
        e2t_reinsch_sgn_dev=tuple(rs_devs),
        e2t_half_c_dev=tuple(hc_devs),
        e2t_sin_c_dev=tuple(sc_devs),
        e2t_w_scale_dev=tuple(ws_devs),
        cos_phi_dev=tuple(c1_devs),
        sin_phi_dev=tuple(s1_devs),
        c2_mode_dev=tuple(c2_devs),
        s2_mode_dev=tuple(s2_devs),
        sgn2_mode_dev=tuple(sgn2_devs),
        coef2_mode_dev=tuple(coef2_devs),
        dec_re_pow_dev=tuple(dec_re_devs),
        dec_im_pow_dev=tuple(dec_im_devs),
        u_re_pow_dev=tuple(u_re_devs),
        u_im_pow_dev=tuple(u_im_devs),
        v_re_pow_dev=tuple(v_re_devs),
        v_im_pow_dev=tuple(v_im_devs),
    )
