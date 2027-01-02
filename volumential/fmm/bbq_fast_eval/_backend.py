# SPDX-License-Identifier: MIT
"""Loopty native-C, AOT backend helpers, and polar/sinh quadrature tables."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._bbq_aot_helpers import (
    BBQAOTHelpers,
    bbq_aot_helpers_available,
    bbq_aot_helpers_info,
    load_bbq_aot_helpers,
)
from volumential.fmm._bbq_kernels import native_c_bbq_kernel as _bbq_kernel
from volumential.fmm._bie_common.dispatch import (
    as_c128 as _c128p,
    as_f64 as _f64p,
    as_i32 as _i32p,
    as_i64 as _i64p,
    make_rows as _make_bbq_rows,
    rc_pair as _rc_pair,
)
from volumential.fmm._bie_common.quadrature import (
    barycentric_weights_1d as _barycentric_weights_1d,  # noqa: F401
    cached_leggauss,
    gl_sphere_quadrature as _gl_sphere_quadrature,
    lagrange_1d_val_deriv as _lagrange_1d_val_deriv_safe,
    psi_rule,
)
from volumential.fmm.compressed_bbq import (
    IntrinsicPatchSurface,
    _build_upsampling_table,
    eval_bbq_regular_basis,
)


def _can_use_compiled(
    surface: IntrinsicPatchSurface, order: int, use_compiled: bool
) -> bool:
    """Return ``True`` iff compiled Loopty/AOT kernels are enabled and valid."""
    return bool(use_compiled and surface.quad_order <= 20 and 0 <= int(order) <= 32)


def _get_bbq_fast_lib() -> BBQAOTHelpers | None:
    """Load (or compile once with SHA-256 verification) the BBQ AOT helpers."""
    return load_bbq_aot_helpers()


def bbq_fast_backend_available() -> bool:
    """Return ``True`` when the Loopty Native-C and BBQ AOT helpers are ready."""
    return bool(native_c_available() and bbq_aot_helpers_available())


def bbq_fast_backend_info() -> dict[str, Any]:
    """Return sanitized metadata describing the active Loopty/AOT backend."""
    return bbq_aot_helpers_info()


def _set_bbq_omp_threads(nt: int) -> None:
    """Configure OpenMP thread count for compiled Loopty/AOT execution."""
    if nt > 0:
        from loopty.runtime import set_num_threads

        set_num_threads(int(nt))


def _prep_parallel(nt: int, count: int, threshold: int) -> bool:
    """Decide whether to enable Loopty OpenMP and configure thread count."""
    par = int(nt) != 1 and count >= threshold
    if par and int(nt) > 1:
        _set_bbq_omp_threads(int(nt))
    return par


def _loopty_l2p_add(
    reg_mats: np.ndarray, loc_r: np.ndarray, loc_i: np.ndarray | None,
    out_r: np.ndarray, out_i: np.ndarray | None, nt: int, *, use_compiled: bool,
) -> None:
    """Accumulate real or complex ball local expansions into ``(out_r, out_i)``."""
    nb, mb, nm = reg_mats.shape
    if nb <= 0 or mb <= 0 or nm <= 0:
        return
    is_c = loc_i is not None and out_i is not None
    if not use_compiled:
        out_r += np.einsum("bam,bm->ba", reg_mats, loc_r).ravel()
        if is_c and loc_i is not None and out_i is not None:
            out_i += np.einsum("bam,bm->ba", reg_mats, loc_i).ravel()
        return
    par, rm = _prep_parallel(nt, nb, 2), _f64p(reg_mats).reshape(nb, mb, nm)
    if is_c and loc_i is not None and out_i is not None:
        _bbq_kernel("bbq_l2p_add_complex", "<f8", parallel=par)(
            reg_mats=rm, loc_re=_f64p(loc_r).reshape(nb, nm),
            loc_im=_f64p(loc_i).reshape(nb, nm),
            out_re=out_r.reshape(nb, mb), out_im=out_i.reshape(nb, mb),
        )
    else:
        _bbq_kernel("bbq_l2p_add_real", "<f8", parallel=par)(
            reg_mats=rm, loc_coeffs=_f64p(loc_r).reshape(nb, nm),
            out=out_r.reshape(nb, mb),
        )


def _loopty_octree_m2l_apply_mats(
    n_tgt: int, n_modes: int, tgt_ptr: np.ndarray, pair_src: np.ndarray,
    pair_grp: np.ndarray, t_re: np.ndarray, t_im: np.ndarray | None,
    mult_r: np.ndarray, mult_i: np.ndarray | None,
    loc_r: np.ndarray, loc_i: np.ndarray | None, nt: int,
) -> None:
    """Apply precomputed real or complex octree M2L matrices via Loopty."""
    if n_tgt <= 0 or pair_src.size == 0 or n_modes <= 0:
        return
    is_c = t_im is not None and mult_i is not None and loc_i is not None
    _bbq_kernel(
        "octree_m2l_apply_mats", "<c16" if is_c else "<f8",
        parallel=_prep_parallel(nt, n_tgt, 2),
    )(
        pair_src=_make_bbq_rows(tgt_ptr, pair_src),
        pair_grp=_make_bbq_rows(tgt_ptr, pair_grp),
        **_rc_pair(
            "t_mats", _f64p(t_re).reshape(-1, n_modes, n_modes),
            _f64p(t_im).reshape(-1, n_modes, n_modes)
            if (is_c and t_im is not None) else None, is_c,
        ),
        **_rc_pair(
            "mult_in", _f64p(mult_r).reshape(-1, n_modes),
            _f64p(mult_i).reshape(-1, n_modes)
            if (is_c and mult_i is not None) else None, is_c,
        ),
        **_rc_pair(
            "loc_out", loc_r.reshape(n_tgt, n_modes),
            loc_i.reshape(n_tgt, n_modes)
            if (is_c and loc_i is not None) else None, is_c,
        ),
    )


def _apply_smooth_rows_rc(
    n_p: int, n_b: int, m_src: int, ly: tuple[int, float, Any, Any],
    csr3: tuple[np.ndarray, ...],
    tgt3: tuple[np.ndarray, ...], src6: tuple[np.ndarray, ...],
    sw: np.ndarray, out_r: np.ndarray, out_i: np.ndarray | None,
    ke_out: np.ndarray, nt: int,
) -> None:
    """Apply real or complex Helmholtz smooth quadrature rows via Loopty."""
    ptr, tloc, span = csr3
    if n_p <= 0 or tloc.size == 0 or m_src <= 0:
        return
    kc, param, bdl, gsl = ly
    par, bc, gc = _prep_parallel(nt, n_p, 4), complex(bdl), complex(gsl)
    geom: dict[str, Any] = {
        "task_tgt_local": _make_bbq_rows(ptr, tloc),
        "task_src_panel": _make_bbq_rows(ptr, span),
        **{k: _f64p(a).reshape(n_p, n_b)
           for k, a in zip(("tx", "ty", "tz"), tgt3, strict=True)},
        **{k: _f64p(a).reshape(n_p, m_src)
           for k, a in zip(("sx", "sy", "sz", "snx", "sny", "snz"),
                           src6, strict=True)},
    }
    if out_i is not None:
        sw_c = _c128p(sw)
        _bbq_kernel("bbq_smooth_rows_apply_helmholtz", "<f8", parallel=par)(
            **geom, sw_re=_f64p(sw_c.real).reshape(n_p, m_src),
            sw_im=_f64p(sw_c.imag).reshape(n_p, m_src), param=float(param),
            beta_re=bc.real, beta_im=bc.imag, gamma_re=gc.real, gamma_im=gc.imag,
            out_re=out_r.reshape(n_p, n_b), out_im=out_i.reshape(n_p, n_b),
        )
    else:
        _bbq_kernel(
            "bbq_smooth_rows_apply_real", "<f8",
            parallel=par, is_yukawa=(int(kc) == 1),
        )(
            **geom, sw=_f64p(sw).reshape(n_p, m_src), param=float(param),
            beta_dl=bc.real, gamma_sl=gc.real, out=out_r.reshape(n_p, n_b),
        )
    ke_out[0] += int(tloc.size) * int(m_src)


@dataclass(frozen=True)
class _SelfPolarSinhTable:
    """Geometry-independent reference-square 1D polar-sinh tables for order ``q``."""

    quad_order: int
    n_rad: int
    n_ang: int
    psi_panel_width: float
    n_tris: int
    tri_tgt_node: np.ndarray
    tri_is_u_perp: np.ndarray
    tri_n_rad: np.ndarray
    tri_n_psi: np.ndarray
    tri_lp_off: np.ndarray
    tri_lpar_off: np.ndarray
    tri_w_off: np.ndarray
    all_l_perp: np.ndarray
    all_d_perp: np.ndarray
    all_l_par: np.ndarray
    all_d_par: np.ndarray
    all_w_tri: np.ndarray
    total_quad_pts_per_panel: int


@lru_cache(maxsize=32)
def _build_self_polar_sinh_table(
    quad_order: int, n_rad: int, n_ang: int, psi_panel_width: float
) -> _SelfPolarSinhTable:
    """Build cached geometry-independent 1D polar-sinh tables on ``[-1, 1]^2``."""
    q, gl_x = int(quad_order), cached_leggauss(int(quad_order))[0]
    ur, vr = (a.ravel() for a in np.meshgrid(gl_x, gl_x, indexing="ij"))
    gr, gwr = cached_leggauss(n_rad)
    tr, wtr = 0.5 * (gr + 1.0), 0.5 * gwr
    cols: tuple[list[int], ...] = tuple([] for _ in range(7))
    tgts, is_us, nrs, nps, lpo, laro, wo = cols
    ppts, apts, wts = [], [], []
    lpp = larp = wp = tot = 0
    for a in range(q * q):
        u0, v0 = float(ur[a]), float(vr[a])
        for hp, sp, par0, is_u in (
            (1.0 - u0, 1.0, v0, True), (1.0 + u0, -1.0, v0, True),
            (1.0 - v0, 1.0, u0, False), (1.0 + v0, -1.0, u0, False),
        ):
            if hp <= 1e-12:
                continue
            psi, w_psi = psi_rule(par0, hp, n_ang, psi_panel_width)
            np_ = len(psi)
            wf = _f64p((
                (tr * wtr)[:, None] * (hp * hp * np.cosh(psi) * w_psi)[None]
            ).ravel())
            for lst, val in zip(
                cols, (a, int(is_u), n_rad, np_, lpp, larp, wp), strict=True
            ):
                lst.append(val)
            ppts.append((u0 if is_u else v0) + tr * (sp * hp))
            apts.append((par0 + tr[:, None] * (hp * np.sinh(psi)[None])).ravel())
            wts.append(wf)
            lpp += n_rad * q
            larp += n_rad * np_ * q
            wp += wf.size
            tot += n_rad * np_
    alp, adp = _lagrange_1d_val_deriv_safe(gl_x, np.concatenate(ppts))
    alar, adar = _lagrange_1d_val_deriv_safe(gl_x, np.concatenate(apts))
    return _SelfPolarSinhTable(
        q, n_rad, n_ang, psi_panel_width, len(tgts), _i32p(tgts), _i32p(is_us),
        _i32p(nrs), _i32p(nps), _i64p(lpo), _i64p(laro), _i64p(wo),
        _f64p(alp.ravel()), _f64p(adp.ravel()), _f64p(alar.ravel()),
        _f64p(adar.ravel()), _f64p(np.concatenate(wts)), int(tot),
    )


@lru_cache(maxsize=32)
def _cached_check_sphere_basis(
    order_fmm: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(chk_dirs, chk_wts, y_chk_T)`` for spherical check grids."""
    dirs, wts = _gl_sphere_quadrature(int(order_fmm) + 1)
    yc = eval_bbq_regular_basis(
        dirs, 1.0, int(order_fmm), family="laplace", param=0.0
    )[0]
    return dirs, wts, _f64p(yc.T)


def _build_panel_upsampling_geometry(
    surface: IntrinsicPatchSurface, q_up: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(l_1d, up_nodes, up_normals, up_weights)`` for order ``q_up``."""
    return _build_upsampling_table(surface, q_up)[:4]


def _select_quadrature_params(
    surface: IntrinsicPatchSurface, tol: float
) -> tuple[int, int, float, int, float, float, float]:
    """Return ``(n_rad, n_ang, psi_pw, n_sinh, sinh_pw, d_sinh_cut, d_mid_cut)``."""
    q, an = surface.quad_order, surface.metric_anisotropy
    if tol <= 5e-10:
        nr, na, ns, spw, ds, dm = (
            max(11, q + 1), 12, max(11, q), 1.95, 0.70, 1.65 if q <= 8 else 1.40
        )
    elif tol <= 5e-8:
        nr, na, ns, spw, ds, dm = (
            max(10, q + 1), 12, max(10, q), 2.05, 0.65, 1.55 if q <= 8 else 1.30
        )
    else:
        nr, na, ns, spw, ds, dm = max(9, q), 9, max(9, q - 1), 2.4, 0.45, 1.15
    ppw = min(2.3, max(1.0, 3.0 / max(an, 1.0)))
    if an > 2.0:
        na, spw = max(na, 14), min(spw, 1.75 if an > 2.6 else 1.95)
    return nr, na, ppw, ns, spw, ds, dm


def _select_ball_order(tol: float) -> int:
    """Select spherical-harmonic/Bessel local-ball order for ``tol``."""
    return 14 if tol <= 2e-9 else (12 if tol <= 5e-8 else 10)
