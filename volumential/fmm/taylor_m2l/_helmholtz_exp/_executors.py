# SPDX-License-Identifier: MIT
"""Weyl quadrature, device ops, schedules, and executors for Helmholtz M2L."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import pairwise
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows, Schedule
from numpy.polynomial.legendre import leggauss

from volumential._runtime import native_c_backend as _ncb
from volumential._runtime.device import collect_events, to_host
from volumential._runtime.schedule import parallel_2d
from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l._helmholtz_exp import _kernels as _hk
from volumential.fmm.taylor_m2l.plans import _upload as _pu


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla
else:
    try:
        import pyopencl as cl
        import pyopencl.array as cla
    except ImportError:  # pragma: no cover - optional GPU/OpenCL extra
        cl = None
        cla = None

HELMHOLTZ_MONOMIAL_EXP_MAX_KB: float = 6.0
_P_E2E_KEYS = (
    "dec_re_pow", "dec_im_pow", "u_re_pow", "u_im_pow", "v_re_pow", "v_im_pow",
)
_CID_KEYS = ("cid_du_abs", "cid_du_sgn", "cid_dv_abs", "cid_dv_sgn")
_T2E_AX_KEYS = (
    "ring_of_mode", "cos_phi", "sin_phi", "c2_mode",
    "s2_mode", "sgn2_mode", "coef2_mode",
)
_E2T_AX_KEYS = ("reinsch_coeff", "reinsch_sgn", "half_c", "sin_c", "w_scale")
_AXIS_KEYS = (
    "ring_of_mode_dev", "ring_mode_rev_idx_dev", "ring_valid_dev",
    *(f"e2t_{k}_dev" for k in _E2T_AX_KEYS),
    *(f"{k}_dev" for k in _T2E_AX_KEYS[1:]),
    *(f"{k}_dev" for k in _P_E2E_KEYS),
)


def helmholtz_supports_monomial_exp(dim: int, max_kb: float) -> bool:
    """Return ``True`` when 2D/3D Helmholtz is within the ``monomial_exp`` band."""
    return int(dim) in (2, 3) and 0.0 < float(max_kb) <= 6.0 + 1e-12


def build_helmholtz_evanescent_radial_nodes(
    tol: float, kb: float, dim: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build evanescent radial nodes ``(xi, s_decay, rad_weights)`` for 2D/3D."""
    kb_f, d = float(kb), int(dim)
    if kb_f <= 0.0:
        raise ValueError(f"Helmholtz wavenumber kb must be positive, got {kb!r}")
    n_dig = max(2, math.ceil(-math.log10(max(float(tol), 1e-13))))
    if d == 2:
        u_max = math.asinh(max(4.0, -math.log(max(float(tol), 1e-13)) + 4.0) / kb_f)
        edges, u = [0.0], 0.0
        while u < u_max - 1e-12:
            u = min(u_max, u + 2.0, math.asinh(math.sinh(u) + 3.2 / kb_f))
            edges.append(u)
        t_gl, w_gl = leggauss(max(5, min(15, n_dig + 3)))
        ps = list(pairwise(edges))
        u_a = np.concatenate([0.5 * ((b - a) * t_gl + a + b) for a, b in ps])
        w_a = np.concatenate([0.5 * (b - a) * w_gl for a, b in ps])
        return kb_f * np.cosh(u_a), kb_f * np.sinh(u_a), w_a
    if d == 3:
        from volumential.fmm.taylor_m2l.operators import _PRECOMPUTED_LAPLACE_GGQ

        lam_t, w_t, *_ = _PRECOMPUTED_LAPLACE_GGQ[
            min(10, max(2, n_dig + (n_dig >= 8)))
        ]
        sd = np.asarray(lam_t, dtype=np.float64)
        return np.sqrt(sd * sd + kb_f * kb_f), sd, np.asarray(w_t, dtype=np.float64)
    raise ValueError(f"Helmholtz evanescent quadrature supports dim 2/3, got {dim}")


@dataclass(frozen=True)
class HelmholtzPropQuadratureRule:
    """Propagating-band Weyl quadrature rule for 2D or 3D Helmholtz."""

    tol: float
    kb: float
    dim: int
    xi: np.ndarray
    kz: np.ndarray
    rad_weights: np.ndarray
    ring_counts_by_axis: tuple[np.ndarray, ...]
    ring_of_mode_by_axis: tuple[np.ndarray, ...]
    ring_starts_by_axis: tuple[np.ndarray, ...]
    phi_mode_by_axis: tuple[np.ndarray, ...]
    cos_phi_by_axis: tuple[np.ndarray, ...]
    sin_phi_by_axis: tuple[np.ndarray, ...]
    kz_mode_by_axis: tuple[np.ndarray, ...]
    k_u_by_axis: tuple[np.ndarray, ...]
    k_v_by_axis: tuple[np.ndarray, ...]
    mode_counts_by_axis: tuple[int, ...]

    @property
    def n_lam(self) -> int:
        """Number of propagating radial rings."""
        return int(self.xi.size)

    @property
    def table_bytes_f64(self) -> int:
        """Exact FP64 byte size of all stored 1D propagating quadrature tables."""
        gs = (
            self.phi_mode_by_axis, self.cos_phi_by_axis, self.sin_phi_by_axis,
            self.kz_mode_by_axis, self.k_u_by_axis, self.k_v_by_axis,
        )
        return int(
            self.xi.nbytes + self.kz.nbytes + self.rad_weights.nbytes
            + sum(a.nbytes for g in gs for a in g)
        )


@lru_cache(maxsize=64)
def _build_helmholtz_prop_quadrature_cached(
    tol_key: float, kb_key: float, dim: int
) -> HelmholtzPropQuadratureRule:
    d, tol, kb = int(dim), float(tol_key), float(kb_key)
    if d not in (2, 3) or kb <= 0.0:
        raise ValueError(f"invalid Helmholtz prop params dim={dim!r}, kb={kb!r}")
    n_dig = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    if d == 2:
        n_p = max(6, math.ceil(2.5 * kb + 1.5 * n_dig + 2))
        t_gl, w_gl = leggauss(n_p)
        th = 0.25 * math.pi * (t_gl + 1.0)
        w_rad, kz, xi = 0.25 * math.pi * w_gl, kb * np.cos(th), kb * np.sin(th)
        twos = np.full(n_p, 2, dtype=np.int32)
        m_axes: tuple[np.ndarray, ...] = (twos, twos.copy())
    else:
        c_kb, c_d, c_0 = (2.8, 1.3, 3) if n_dig >= 8 else (2.6, 1.2, 2)
        t_gl, w_gl = leggauss(max(6, math.ceil(c_kb * kb + c_d * n_dig + c_0)))
        mu = 0.5 * (t_gl + 1.0)
        w_rad, kz = 0.5 * w_gl * kb, kb * mu
        xi = kb * np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
        mgn = 1.6 + 0.45 * n_dig
        m_axes = tuple(
            2 * np.maximum(2, np.ceil(0.69 * xi * math.sqrt(r2) + mgn))
            .astype(np.int32)
            for r2 in (32.0, 20.0, 8.0)
        )
    n_lam, cols = int(xi.size), []
    for m_arr in m_axes:
        st = np.zeros(n_lam + 1, dtype=np.int32)
        np.cumsum(m_arr, out=st[1:])
        ne, ro = int(st[-1]), np.repeat(np.arange(n_lam, dtype=np.int32), m_arr)
        ph = np.concatenate([
            np.arange(int(mk), dtype=np.float64) * (2.0 * math.pi / float(mk))
            for mk in m_arr
        ])
        cp, sp = np.cos(ph), np.zeros(ne) if d == 2 else np.sin(ph)
        arrs = (ro, st, ph, cp, sp, kz[ro], xi[ro] * cp, xi[ro] * sp)
        for a in arrs:
            a.setflags(write=False)
        cols.append((*arrs, ne))
    for a in (xi, kz, w_rad, *m_axes):
        a.setflags(write=False)
    ro, st, ph, cp, sp, kzm, ku, kv, mc = zip(*cols, strict=True)
    return HelmholtzPropQuadratureRule(
        tol, kb, d, xi, kz, w_rad, m_axes, tuple(ro), tuple(st), tuple(ph),
        tuple(cp), tuple(sp), tuple(kzm), tuple(ku), tuple(kv), tuple(mc),
    )


def build_helmholtz_prop_quadrature(
    tol: float, kb: float, dim: int = 3
) -> HelmholtzPropQuadratureRule:
    """Return cached :class:`HelmholtzPropQuadratureRule` for ``(tol, kb, dim)``."""
    return _build_helmholtz_prop_quadrature_cached(
        float(f"{float(tol):.6g}"), float(kb), int(dim)
    )


class HelmholtzPropDeviceOps(SimpleNamespace):
    """Device-resident compact 1D propagating-band tables for one tree level."""


def upload_helmholtz_prop_ops(
    queue: cl.CommandQueue, rule: HelmholtzPropQuadratureRule,
    order: int, n_m: int, rho: float, work_dtype: np.dtype[Any],
) -> HelmholtzPropDeviceOps:
    """Upload compact 1D propagating-band tables to *queue*."""
    dt, d, p, n_lam = np.dtype(work_dtype), rule.dim, int(order), rule.n_lam
    m_arr = np.arange(n_m, dtype=np.int32)
    m_f, ax_l = m_arr.astype(np.float64), {k: [] for k in _AXIS_KEYS}
    dd_v = np.array([[2.0], [3.0]])
    for ax in range(d):
        starts, m_cnts = rule.ring_starts_by_axis[ax], rule.ring_counts_by_axis[ax]
        rev_d, val_d = _pu._ring_rev_tables(starts, n_lam, int(np.max(m_cnts)), dt)
        mk = m_cnts.astype(np.float64)[:, None]
        bt = m_f[None, :] * (2.0 * math.pi / mk)
        pos = np.cos(bt) >= 0.0
        rs = np.where(pos, 1.0, -1.0)
        rc = np.where(pos, -4.0 * np.sin(0.5 * bt) ** 2, 4.0 * np.cos(0.5 * bt) ** 2)
        hc, sc = -0.5 * rs * rc, np.zeros_like(bt) if d == 2 else (rs * np.sin(bt))
        ws = np.zeros((n_lam, n_m))
        ws[:, : min(2, n_m) if d == 2 else n_m] = rule.rad_weights[:, None] / mk
        ad = dd_v * rule.kz_mode_by_axis[ax][None, :]
        trig = _pu._axis_trig_and_shift(rule, ax)
        vals = (
            (rule.ring_of_mode_by_axis[ax], None), (rev_d, None), (val_d, None),
            *((a.ravel(), dt) for a in (rc, rs, hc, sc, ws)),
            *((a, dt) for a in trig[:6]),
            (-np.sin(ad), dt), (np.cos(ad), dt), *((a, dt) for a in trig[6:]),
        )
        for k, (arr, tdt) in zip(_AXIS_KEYS, vals, strict=True):
            ax_l[k].append(_pu._up(queue, arr, tdt))
    return HelmholtzPropDeviceOps(
        rule=rule, work_dtype=dt,
        xi_pows_dev=_pu._up(queue, _pu._binary_pows(rho * rule.xi, p, d), dt),
        kz_rho_dev=_pu._up(queue, rho * rule.kz, dt),
        jm_ring_dev=_pu._up(queue, np.repeat(np.arange(n_lam, dtype=np.int32), n_m)),
        jm_is_odd_dev=_pu._up(queue, np.tile((m_arr & 1).astype(np.int32), n_lam)),
        **{k: tuple(v) for k, v in ax_l.items()},
    )


def _cl_contract_sched(
    k: Any, inner: str, buf: str, a_dim: str, a_max: int,
    cpu_fn: Any, gpu_fn: Any, perm: tuple[str, ...],
) -> Any:
    @lru_cache(maxsize=64)
    def _fn(tk: str = "auto", wg: int = 1, owg: int = 1) -> Schedule:
        s = Schedule(k, target="opencl")
        if tk == "cpu":
            return (
                s.assume(getattr(k, a_dim) <= a_max)
                .contract(getattr(k, buf), cpu_fn, registers=False, memory="private")
                .parallel_for((k.loops.b,), device="cpu")
            )
        base = s.interchange(*(getattr(k.loops, p) for p in perm)).contract(
            getattr(k, buf), gpu_fn, registers=False
        )
        return _tk._parallel_2d_from_base(
            base, k.loops.b, getattr(k.loops, inner), tk, wg, owg
        )

    _fn.__doc__ = f"Return checked OpenCL schedule for ``{k.term.name}``."
    return _fn


helmholtz_prop_t2e_radial_schedule = _cl_contract_sched(
    _hk.helmholtz_prop_t2e_radial_kernel, "c", "acc", "n_ch_p", 64,
    lambda b, j, r, c, g: (g, c), lambda b, j, r, c, g: g, ("c", "j", "r"),
)
helmholtz_prop_e2t_azimuthal_rec_schedule = _cl_contract_sched(
    _hk.helmholtz_prop_e2t_azimuthal_rec_kernel, "k", "st", "n_jm", 1536,
    lambda b, r, ki, q: (q, ki), lambda b, r, ki, q: q, ("k", "r"),
)
helmholtz_prop_e2t_radial_schedule = _cl_contract_sched(
    _hk.helmholtz_prop_e2t_radial_kernel, "mi", "lp", "n_m", 32,
    lambda b, j, r, mi: mi, lambda b, j, r, mi: 0, ("mi", "j", "r"),
)


@lru_cache(maxsize=64)
def helmholtz_prop_t2e_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return OpenCL schedule for ``helmholtz_prop_t2e_azimuthal_rec_kernel``."""
    k = _hk.helmholtz_prop_t2e_azimuthal_rec_kernel
    base = (
        Schedule(k, target="opencl")
        .contract(k.se, lambda b, mu, e, q: q, registers=False)
        .contract(k.so, lambda b, mu, o, q: q, registers=False)
    )
    return _tk._parallel_2d_from_base(
        base, k.loops.b, k.loops.mu, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def helmholtz_prop_e2e_sep_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``helmholtz_prop_e2e_sep_csr_kernel``."""
    k = _hk.helmholtz_prop_e2e_sep_csr_kernel
    return parallel_2d(
        k, k.loops.t, k.loops.mu, transform_kind, wg_size, outer_wg_size
    )


_C_SPECS: tuple[tuple[str, Any, str, str | None, Any, Any], ...] = (
    ("helmholtz_prop_t2e_radial", _hk.helmholtz_prop_t2e_radial_kernel, "b", None,
     ("n_ch_p", 64), ("acc", lambda b, j, r, c, g: (g, c))),
    ("helmholtz_prop_t2e_azimuthal", _hk.helmholtz_prop_t2e_azimuthal_cpu_kernel,
     "b", None, None, None),
    ("helmholtz_prop_e2e_sep_csr", _hk.helmholtz_prop_e2e_sep_csr_kernel,
     "t", "mu", None, None),
    ("helmholtz_prop_e2t_azimuthal", _hk.helmholtz_prop_e2t_azimuthal_cpu_kernel,
     "b", "m", None, None),
    ("helmholtz_prop_e2t_radial", _hk.helmholtz_prop_e2t_radial_kernel, "b", None,
     ("n_m", 32), ("lp", lambda b, j, r, mi: mi)),
)


def _build_c_sched(idx: int, dt: np.dtype[Any]) -> Schedule:
    _, kern, par, simd, assume, contract = _C_SPECS[idx]
    k = kern.specialize(T_val=dt, T_mat=dt, T_out=dt)
    s = Schedule(k, target="c")
    if assume:
        s = s.assume(getattr(k, assume[0]) <= assume[1])
    if contract:
        s = s.contract(
            getattr(k, contract[0]), contract[1], registers=False, memory="private"
        )
    s = s.parallel(getattr(k, par))
    return (s.simd(getattr(k, simd)) if simd else s).with_host_isa()


@lru_cache(maxsize=40)
def _prop_c_knl(idx: int, dt_str: str) -> _ncb.NativeCKernel:
    return _ncb.compile_native_c_schedule(_build_c_sched(idx, np.dtype(dt_str)))


def all_helmholtz_prop_native_c_schedules(
    dtype: Any = np.float64,
) -> list[tuple[str, Schedule]]:
    """Return all Native-C propagating Helmholtz schedules for ISL verification."""
    dt = np.dtype(dtype)
    return [(_C_SPECS[i][0], _build_c_sched(i, dt)) for i in range(len(_C_SPECS))]


def clear_helmholtz_prop_caches() -> None:
    """Release cached propagating Helmholtz quadrature rules and C kernels."""
    for fn in (
        _build_helmholtz_prop_quadrature_cached, helmholtz_prop_t2e_radial_schedule,
        helmholtz_prop_t2e_azimuthal_rec_schedule,
        helmholtz_prop_e2e_sep_csr_schedule,
        helmholtz_prop_e2t_azimuthal_rec_schedule,
        helmholtz_prop_e2t_radial_schedule, _prop_c_knl,
    ):
        fn.cache_clear()


def _run_prop_m2l_core(
    plan_lv: Any, m_ops: Any, p_ops: Any, suf: str,
    mp_re: Any, mp_im: Any, loc_re: Any, loc_im: Any, *,
    dim: int, n_modes: int, one: Any, g_scale: Any,
    alloc: Any, call: Any, sparse: Any, zero: Any, t2e_az: Any, e2t_az: Any,
) -> None:
    def _g(obj: Any, name: str) -> Any:
        return getattr(obj, name + suf)

    ops, prule = m_ops.ops, p_ops.rule
    n_b, n_m, n_rad = int(plan_lv.n_src_lev), int(ops.n_m), int(ops.n_rad_slots)
    n_lam_p, n_ch_p, n_f = prule.n_lam, 2 * n_m, 4 * n_rad * n_m
    (rot_r, rot_i), (lrot_r, lrot_i) = (
        alloc("rot", (n_b, n_modes)), alloc("lrot", (n_b, n_modes))
    )
    (f_r, f_i), (fl_r, fl_i) = alloc("f", (n_b, n_f)), alloc("floc", (n_b, n_f))
    f_r4, f_i4 = (a.reshape((n_b, 2, n_rad, n_ch_p)) for a in (f_r, f_i))
    fl_r5, fl_i5 = (a.reshape((n_b, 2, n_rad, 2, n_m)) for a in (fl_r, fl_i))
    (cp_r, cp_i), (cn_r, cn_i) = (
        alloc("cp", (n_b, n_lam_p, n_ch_p)), alloc("cn", (n_b, n_lam_p, n_ch_p))
    )
    xp, kz = _g(p_ops, "xi_pows"), _g(p_ops, "kz_rho")

    for ax in range(dim):
        c_pos, c_neg = 2 * ax, 2 * ax + 1
        hp, hn = (plan_lv.direct_cones[c].n_pairs > 0 for c in (c_pos, c_neg))
        if not hp and not hn:
            continue
        mf_r, mf_i = (mp_re, mp_im) if ax == 0 else (rot_r, rot_i)
        if ax != 0:
            sw = "swap_z2y" if ax == 1 else "swap_z2x"
            sparse(False, n_modes, mp_re, mp_im, _g(m_ops, f"{sw}_val"),
                   _g(m_ops, f"{sw}_col"), one, rot_r, rot_i)
        sparse(False, n_f, mf_r, mf_i, _g(m_ops, "c2f_val"),
               _g(m_ops, "c2f_col"), one, f_r, f_i)
        call("t2e_rad", n_ch_p, {
            "f_re": f_r4, "f_im": f_i4, "xi_pows": xp, "kz_rho": kz,
            "ch_bits_lsb": _g(m_ops, "ch_bits_lsb"), "c_pos_re": cp_r,
            "c_pos_im": cp_i, "c_neg_re": cn_r, "c_neg_im": cn_i,
        })
        ne = prule.mode_counts_by_axis[ax]
        (w_r, w_i), (v_r, v_i) = alloc("w", (n_b, ne)), alloc("v", (n_b, ne))
        (dp_r, dp_i), (dn_r, dn_i) = (
            alloc("dp", (n_b, 2, n_lam_p, n_m)), alloc("dn", (n_b, 2, n_lam_p, n_m))
        )
        p_e2e = {k: _g(p_ops, k)[ax] for k in _P_E2E_KEYS}
        for cid, cr, ci, dr, di, act in (
            (c_pos, cp_r, cp_i, dp_r, dp_i, hp),
            (c_neg, cn_r, cn_i, dn_r, dn_i, hn),
        ):
            if not act:
                zero(dr, di)
                continue
            t2e_az(ax, ne, cr, ci, w_r, w_i)
            csr = plan_lv.direct_cones[cid]
            assert csr.pair_sbox_rows is not None and csr.pair_cid_rows is not None
            call("e2e", ne, {
                "w_re": w_r, "w_im": w_i, **p_e2e,
                **{k: _g(m_ops, k)[cid] for k in _CID_KEYS},
                "cid_dd_idx": _g(m_ops, "cid_dd3")[cid], "v_re": v_r, "v_im": v_i,
                "pair_sbox": csr.pair_sbox_rows, "pair_cid": csr.pair_cid_rows,
            })
            e2t_az(ax, v_r, v_i, dr, di)
        del w_r, w_i, v_r, v_i
        call("e2t_rad", n_m, {
            "d_pos_re": dp_r, "d_pos_im": dp_i, "d_neg_re": dn_r, "d_neg_im": dn_i,
            "xi_pows": xp, "kz_rho": kz, "m_bits_lsb": _g(m_ops, "m_bits_lsb"),
            "r_valid_m": _g(m_ops, "r_valid_m"),
            "f_loc_re": fl_r5, "f_loc_im": fl_i5,
        })
        del dp_r, dp_i, dn_r, dn_i
        sparse(
            ax == 0, n_modes, fl_r, fl_i, _g(m_ops, "f2c_val"),
            _g(m_ops, "f2c_col"), g_scale,
            loc_re if ax == 0 else lrot_r, loc_im if ax == 0 else lrot_i,
        )
        if ax != 0:
            sw = "swap_y2z_t" if ax == 1 else "swap_x2z_t"
            sparse(True, n_modes, lrot_r, lrot_i, _g(m_ops, f"{sw}_val"),
                   _g(m_ops, f"{sw}_col"), one, loc_re, loc_im)


def run_helmholtz_prop_m2l_opencl(
    queue: cl.CommandQueue, plan_lv: Any,
    mp_re: cla.Array, mp_im: cla.Array, loc_re: cla.Array, loc_im: cla.Array, *,
    dim: int, n_modes: int, work_dtype: np.dtype[Any], transform: str,
    allocator: Any, wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Accumulate propagating-band Helmholtz ``monomial_exp`` M2L on OpenCL."""
    mdev = plan_lv.monomial_ops
    assert mdev is not None and mdev.helmholtz_prop is not None
    pdev, ops, dt = mdev.helmholtz_prop, mdev.ops, np.dtype(work_dtype)
    n_b, n_m, n_lam_p = int(plan_lv.n_src_lev), int(ops.n_m), pdev.rule.n_lam
    n_jm_p, spec_3 = n_lam_p * n_m, (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    ev = [cl.enqueue_marker(queue, wait_for=list(wait_for) or None)]
    scheds = {
        "t2e_rad": helmholtz_prop_t2e_radial_schedule,
        "e2e": helmholtz_prop_e2e_sep_csr_schedule,
        "e2t_rad": helmholtz_prop_e2t_radial_schedule,
    }
    sp_sc = (
        partial(_tk.taylor_sparse_apply_schedule, accumulate=False),
        partial(_tk.taylor_sparse_apply_schedule, accumulate=True),
    )

    def _run(sc: Any, nc: int, args: dict[str, Any]) -> None:
        ev[0] = _tk.launch_2d(
            sc, queue, transform, nc, n_b, spec_3, args, wait_for=[ev[0]]
        )

    def _sp(acc: bool, nc: int, ir: Any, ii: Any, wv: Any, wc: Any, sc: Any,
            or_: Any, oi: Any) -> None:
        for inp, out in ((ir, or_), (ii, oi)):
            _run(sp_sc[int(acc)], nc,
                 {"inp": inp, "w_val": wv, "w_col": wc, "scale": sc, "out": out})

    def _zero(dr: Any, di: Any) -> None:
        for a in (dr, di):
            a.fill(0, queue=queue)
        ev[0] = cl.enqueue_marker(queue, wait_for=collect_events([ev[0]], dr, di))

    _run_prop_m2l_core(
        plan_lv, mdev, pdev, "_dev", mp_re, mp_im, loc_re, loc_im,
        dim=dim, n_modes=n_modes, one=dt.type(1.0),
        g_scale=dt.type(ops.global_scale),
        alloc=lambda _t, sh: tuple(
            cla.empty(queue, sh, dtype=dt, allocator=allocator) for _ in range(2)
        ),
        call=lambda k, nc, args: _run(scheds[k], nc, args), sparse=_sp, zero=_zero,
        t2e_az=lambda ax, ne, cr, ci, wr, wi: _run(
            helmholtz_prop_t2e_azimuthal_rec_schedule, ne, {
                "c_re": cr.reshape((n_b, n_lam_p, 2, n_m)),
                "c_im": ci.reshape((n_b, n_lam_p, 2, n_m)),
                **{k: getattr(pdev, f"{k}_dev")[ax] for k in _T2E_AX_KEYS},
                "even_m_rev": mdev.even_m_rev_dev, "odd_m_rev": mdev.odd_m_rev_dev,
                "zero_m": mdev.zero_m_dev, "w_re": wr, "w_im": wi,
            },
        ),
        e2t_az=lambda ax, vr, vi, dr, di: _run(
            helmholtz_prop_e2t_azimuthal_rec_schedule, n_jm_p, {
                "v_re": vr, "v_im": vi, "jm_ring": pdev.jm_ring_dev,
                "jm_is_odd": pdev.jm_is_odd_dev,
                "ring_mode_rev_idx": pdev.ring_mode_rev_idx_dev[ax],
                "ring_valid": pdev.ring_valid_dev[ax],
                **{k: getattr(pdev, f"e2t_{k}_dev")[ax] for k in _E2T_AX_KEYS},
                "d_re": dr.reshape((n_b, 2, n_jm_p)),
                "d_im": di.reshape((n_b, 2, n_jm_p)),
            },
        ),
    )
    for a in (loc_re, loc_im):
        a.add_event(ev[0])
    return ev[0]


def _mirror_helmholtz_prop_ops(
    queue: Any, pdev: HelmholtzPropDeviceOps, n_m: int
) -> Any:
    if (cached := getattr(pdev, "_native_c_host", None)) is not None:
        return cached
    rule, dt = pdev.rule, np.dtype(pdev.work_dtype)
    m_arr = np.arange(n_m, dtype=np.int64)
    ev_m, od_m, cols = (m_arr & 1) == 0, (m_arr & 1) != 0, []
    for ax in range(rule.dim):
        ne = int(rule.mode_counts_by_axis[ax])
        rm = Rows(
            np.arange(ne, dtype=np.int32),
            offsets=np.ascontiguousarray(rule.ring_starts_by_axis[ax], np.int32),
        )
        rom = np.asarray(rule.ring_of_mode_by_axis[ax], dtype=np.int64)
        w_sc = (
            rule.rad_weights[rom] / rule.ring_counts_by_axis[ax][rom].astype(float)
        )[:, None]
        if rule.dim == 2:
            c1 = rule.cos_phi_by_axis[ax]
            az_re, az_im = np.zeros((ne, 2 * n_m)), np.zeros((ne, 2 * n_m))
            c_re, c_im, s_re, s_im = (np.zeros((ne, n_m)) for _ in range(4))
            az_re[:, 0], az_im[:, 1] = 1.0, c1
            c_re[:, 0], c_im[:, 1] = w_sc[:, 0], w_sc[:, 0] * c1
        else:
            ang = rule.phi_mode_by_axis[ax][:, None] * m_arr[None, :]
            cm, sm = np.cos(ang), np.sin(ang)
            az_re = np.hstack([np.where(ev_m, cm, 0.0), np.where(ev_m, sm, 0.0)])
            az_im = np.hstack([np.where(od_m, cm, 0.0), np.where(od_m, sm, 0.0)])
            wc, ws = w_sc * cm, w_sc * sm
            c_re, c_im = np.where(ev_m, wc, 0.0), np.where(od_m, wc, 0.0)
            s_re, s_im = np.where(ev_m, ws, 0.0), np.where(od_m, ws, 0.0)
        cols.append((rm, *(
            np.ascontiguousarray(a, dt)
            for a in (az_re, az_im, c_re, c_im, s_re, s_im)
        )))

    def _ha(dev: Any) -> np.ndarray:
        return np.ascontiguousarray(to_host(queue, dev))

    rm_t, t2r, t2i, cr_t, ci_t, sr_t, si_t = zip(*cols, strict=True)
    host = SimpleNamespace(
        rule=rule, work_dtype=dt, xi_pows=_ha(pdev.xi_pows_dev),
        kz_rho=_ha(pdev.kz_rho_dev), ring_mode_rows=tuple(rm_t),
        ring_of_mode=tuple(_ha(a) for a in pdev.ring_of_mode_dev),
        az_t2e_re_t=tuple(t2r), az_t2e_im_t=tuple(t2i), az_e2t_cos_re=tuple(cr_t),
        az_e2t_cos_im=tuple(ci_t), az_e2t_sin_re=tuple(sr_t),
        az_e2t_sin_im=tuple(si_t),
        **{k: tuple(_ha(a) for a in getattr(pdev, f"{k}_dev")) for k in _P_E2E_KEYS},
    )
    with contextlib.suppress(Exception):
        object.__setattr__(pdev, "_native_c_host", host)
    return host


def run_helmholtz_prop_m2l_native_c(
    queue: Any, plan_lv_dev: Any,
    mp_re: np.ndarray, mp_im: np.ndarray, loc_re: np.ndarray, loc_im: np.ndarray, *,
    dim: int, n_modes: int, scratch_pool: _ncb.HostScratchPool,
) -> None:
    """Accumulate propagating-band Helmholtz ``monomial_exp`` M2L in Native-C."""
    from volumential.fmm.taylor_m2l import _native_c as _nc

    plan_lv = _nc._mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    mh = plan_lv.monomial_ops
    assert mh is not None and plan_lv_dev.monomial_ops.helmholtz_prop is not None
    ph = _mirror_helmholtz_prop_ops(
        queue, plan_lv_dev.monomial_ops.helmholtz_prop, int(mh.ops.n_m)
    )
    dt, ds = np.dtype(mh.work_dtype), np.dtype(mh.work_dtype).str
    sp_k = (_nc._sparse_apply_knl(ds, False), _nc._sparse_apply_knl(ds, True))
    knls = {
        "t2e_rad": _prop_c_knl(0, ds), "e2e": _prop_c_knl(2, ds),
        "e2t_rad": _prop_c_knl(4, ds),
    }

    def _sp(acc: bool, _nc_: int, ir: Any, ii: Any, wv: Any, wc: Any, sc: Any,
            or_: Any, oi: Any) -> None:
        for inp, out in ((ir, or_), (ii, oi)):
            sp_k[int(acc)](inp=inp, w_val=wv, w_col=wc, scale=sc, out=out)

    _run_prop_m2l_core(
        plan_lv, mh, ph, "", mp_re, mp_im, loc_re, loc_im, dim=dim, n_modes=n_modes,
        one=1.0, g_scale=float(mh.ops.global_scale),
        alloc=lambda t, sh: (
            scratch_pool.get(f"hp_{t}_re", sh, dt),
            scratch_pool.get(f"hp_{t}_im", sh, dt),
        ),
        call=lambda k, _nc_, args: knls[k](**args), sparse=_sp,
        zero=lambda dr, di: (
            _ncb.zero_array_native_c(dr), _ncb.zero_array_native_c(di)
        ),
        t2e_az=lambda ax, _ne, cr, ci, wr, wi: _prop_c_knl(1, ds)(
            c_re=cr, c_im=ci, ring_of_mode=ph.ring_of_mode[ax],
            az_re_t=ph.az_t2e_re_t[ax], az_im_t=ph.az_t2e_im_t[ax],
            w_re=wr, w_im=wi,
        ),
        e2t_az=lambda ax, vr, vi, dr, di: _prop_c_knl(3, ds)(
            v_re=vr, v_im=vi, ring_mode_idx=ph.ring_mode_rows[ax],
            az_cos_re=ph.az_e2t_cos_re[ax], az_cos_im=ph.az_e2t_cos_im[ax],
            az_sin_re=ph.az_e2t_sin_re[ax], az_sin_im=ph.az_e2t_sin_im[ax],
            d_re=dr, d_im=di,
        ),
    )
