# SPDX-License-Identifier: MIT
"""Singular/near-singular surface BIE quadrature and solvers for cut-cell BVPs."""

from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.spatial import KDTree as cKDTree

from volumential.fmm._cutcell_core.basis import _cached_leggauss, _lagrange_matrix_1d
from volumential.fmm._cutcell_core.greens import (
    classical_fmm_kwargs,
    eval_global_point_or_dipole,
    eval_sl_dl_kernels,
    eval_sl_grad_and_dl_grad,
    normalize_kernel_spec,
)
from volumential.fmm._cutcell_core.sinh_duffy import (
    _canonical_self_panel_duffy_rule,
    _sinh_1d_split,
)
from volumential.fmm.classical_kernels_native import AdaptiveClassicalFMM
from volumential.fmm.cutcell_local_fit._geom_kernels import (
    build_self_panel_duffy_compiled,
    classify_near_bie_pairs_compiled,
    eval_dl_close_pairs_compiled,
    eval_near_bie_sinh_rows_compiled,
    eval_near_bie_upsample_rows_compiled,
)
from volumential.fmm.cutcell_local_fit.surface import (
    ParametricSurface3D,
    SurfacePanelMesh,
)


_SELF_PANEL_DUFFY_CACHE: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
_NEAR_PANEL_BIE_CACHE: OrderedDict[tuple[Any, ...], csr_matrix] = OrderedDict()
_MAX_BIE_CACHE_ENTRIES = 8


def _eval_op_kernel(
    diff: np.ndarray, n_src: np.ndarray, n_tgt: np.ndarray | None,
    *, op: str, kernel: str, k_or_kappa: float,
) -> np.ndarray:
    if op == "dl":
        dl = eval_sl_dl_kernels(diff, n_src, kernel, k_or_kappa)[1]
        assert dl is not None
        return dl
    if op == "sl":
        return eval_sl_dl_kernels(diff, None, kernel, k_or_kappa)[0]
    if op == "adl":
        assert n_tgt is not None
        return np.sum(
            eval_sl_grad_and_dl_grad(diff, None, kernel, k_or_kappa)[0] * n_tgt, -1
        )
    raise ValueError(f"unsupported BIE operator {op!r}")


def _cache_put(cache: OrderedDict[Any, Any], key: Any, val: Any) -> Any:
    cache[key] = val
    while len(cache) > _MAX_BIE_CACHE_ENTRIES:
        cache.popitem(last=False)
    return val


def _lap_dl_sum(
    diff: np.ndarray, nrms: np.ndarray, wts: np.ndarray,
    *, zero_diag: bool = False, axis: int = -1,
) -> np.ndarray:
    dl = eval_sl_dl_kernels(diff, nrms, "laplace")[1]
    assert dl is not None
    if zero_diag:
        np.fill_diagonal(dl, 0.0)
    return np.sum(dl * wts, axis=axis)


def _panel_centers_and_radii(
    mesh: SurfacePanelMesh,
) -> tuple[np.ndarray, np.ndarray]:
    ctrs = mesh.nodes.mean(axis=1)
    rads = np.sqrt(np.sum((mesh.nodes - ctrs[:, None, :]) ** 2, 2).max(axis=1))
    return ctrs, rads


def _project_from_node(
    mesh: SurfacePanelMesh, e: int, j_min: int, g_p: np.ndarray, x_t: np.ndarray
) -> tuple[float, float]:
    b = mesh.boxes[e]
    u0, u1, v0, v1 = (float(b[i]) for i in range(4))
    iu, iv = divmod(j_min, mesh.order)
    u_s = 0.5 * (u0 + u1) + 0.5 * (u1 - u0) * float(g_p[iu])
    v_s = 0.5 * (v0 + v1) + 0.5 * (v1 - v0) * float(g_p[iv])
    ch_a = np.array([int(mesh.charts[e])], dtype=np.int64)
    for _ in range(5):
        jl = mesh.surface.eval_jet(ch_a, np.array([u_s]), np.array([v_s]))[0]
        rl, xu, xv = jl[0] - x_t, jl[1], jl[2]
        huu, huv, hvv = float(xu @ xu), float(xu @ xv), float(xv @ xv)
        if (det := huu * hvv - huv * huv) <= 1e-24:
            break
        gu, gv = float(rl @ xu), float(rl @ xv)
        un = float(np.clip(u_s - (hvv * gu - huv * gv) / det, u0, u1))
        vn = float(np.clip(v_s - (huu * gv - huv * gu) / det, v0, v1))
        if abs(un - u_s) + abs(vn - v_s) < 1e-13:
            return un, vn
        u_s, v_s = un, vn
    return u_s, v_s


def _build_self_panel_duffy_matrices(
    mesh: SurfacePanelMesh, *, duffy_order: int = 10, op: str = "dl",
    kernel: str = "laplace", k_or_kappa: float = 0.0,
) -> np.ndarray:
    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    is_lap_dl = op == "dl" and kern == "laplace"
    bk = (mesh.panel_fingerprint(), int(mesh.order), int(duffy_order))
    key: tuple[Any, ...] = bk if is_lap_dl else (*bk, op, kern, param)
    if (cached := _SELF_PANEL_DUFFY_CACHE.get(key)) is not None:
        _SELF_PANEL_DUFFY_CACHE.move_to_end(key)
        return cached
    n_pan, p = mesh.n_panels, mesh.order
    p2 = p * p
    xi_a, eta_a, ref_w, lu, lv = _canonical_self_panel_duffy_rule(
        p, int(duffy_order)
    )
    n_q = xi_a.shape[1]
    if is_lap_dl and (
        cc := build_self_panel_duffy_compiled(mesh, xi_a, eta_a, ref_w, lu, lv)
    ) is not None:
        return _cache_put(_SELF_PANEL_DUFFY_CACHE, key, cc)
    corr, diag = np.zeros((n_pan, p2, p2), dtype=dtype), np.arange(p2)
    kw_op = {"op": op, "kernel": kern, "k_or_kappa": param}
    for e in range(n_pan):
        u0, u1, v0, v1 = (float(v) for v in mesh.boxes[e])
        hu, hv = 0.5 * (u1 - u0), 0.5 * (v1 - v0)
        um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        xe, ne, we = mesh.nodes[e], mesh.normals[e], mesh.weights[e]
        diff = xe[:, None, :] - xe[None, :, :]
        k_nv = _eval_op_kernel(diff, ne[None, :, :], ne[:, None, :], **kw_op)
        np.fill_diagonal(k_nv, 0.0)
        m_nv = k_nv * we[None, :]
        jet = mesh.surface.eval_jet(
            np.full(p2 * n_q, int(mesh.charts[e]), np.int64),
            (um + hu * xi_a).ravel(), (vm + hv * eta_a).ravel(),
        )
        nq, aq = mesh.surface.eval_normals_and_area(jet)
        df_q = xe[:, None, :] - jet[:, 0, :].reshape(p2, n_q, 3)
        nq3, aw_q = nq.reshape(p2, n_q, 3), aq.reshape(p2, n_q) * (hu * hv) * ref_w
        kw = _eval_op_kernel(df_q, nq3, ne[:, None, :], **kw_op) * aw_q
        m_df = ((lu * kw[:, :, None]).transpose(0, 2, 1) @ lv).reshape(p2, p2)
        if op == "dl":
            if kern == "laplace":
                m_nv[diag, diag] = -m_nv.sum(axis=1)
                m_df[diag, diag] -= kw.sum(axis=1)
            else:
                m_df[diag, diag] -= (
                    _lap_dl_sum(df_q, nq3, aw_q, axis=1)
                    - _lap_dl_sum(
                        diff, ne[None, :, :], we[None, :], zero_diag=True, axis=1
                    )
                )
        corr[e] = m_df - m_nv
    return _cache_put(_SELF_PANEL_DUFFY_CACHE, key, corr)


def _classify_near_pairs_numpy(
    mesh: SurfacePanelMesh, pts: np.ndarray, cand_t: list[np.ndarray],
    cand_p: list[np.ndarray], far_ratio: float, sinh_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ut, up_, st, sp_, sj = [], [], [], [], []
    for cp, pv in zip(cand_t, cand_p, strict=True):
        e = int(pv[0])
        l_e = float(mesh.side_lengths[e])
        r2 = np.sum((pts[cp][:, None, :] - mesh.nodes[e][None, :, :]) ** 2, 2)
        jm = np.argmin(r2, axis=1)
        dm = np.sqrt(r2[np.arange(len(cp)), jm])
        if (mu := (dm >= sinh_ratio * l_e) & (dm < far_ratio * l_e)).any():
            ut.append(cp[mu])
            up_.append(np.full(int(mu.sum()), e, np.int64))
        if (ms := dm < sinh_ratio * l_e).any():
            st.append(cp[ms])
            sp_.append(np.full(int(ms.sum()), e, np.int64))
            sj.append(jm[ms])
    e0 = np.zeros(0, np.int64)
    a, b, c, d, f = (np.concatenate(v) if v else e0 for v in (ut, up_, st, sp_, sj))
    return a, b, c, d, f


def _build_near_panel_bie_correction(
    mesh: SurfacePanelMesh, *, far_ratio: float = 0.65, sinh_ratio: float = 0.14,
    upsample_order: int = 26, sinh_order: int = 10, op: str = "dl",
    kernel: str = "laplace", k_or_kappa: float = 0.0,
) -> csr_matrix:
    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    is_lap_dl = op == "dl" and kern == "laplace"
    bk = (
        mesh.panel_fingerprint(), int(mesh.order), float(far_ratio),
        float(sinh_ratio), int(upsample_order), int(sinh_order),
    )
    key = bk if is_lap_dl else (*bk, op, kern, param)
    if (cached := _NEAR_PANEL_BIE_CACHE.get(key)) is not None:
        _NEAR_PANEL_BIE_CACHE.move_to_end(key)
        return cached
    n_tot, p = mesh.n_nodes, mesh.order
    p2 = p * p
    pts, nrms_all = mesh.nodes.reshape(n_tot, 3), mesh.normals.reshape(n_tot, 3)
    ctrs, rads = _panel_centers_and_radii(mesh)
    pt_tree = cKDTree(pts)
    g_p, _ = _cached_leggauss(p)
    g_up, w_up = _cached_leggauss(upsample_order)
    gu_u, gv_u = np.meshgrid(g_up, g_up, indexing="ij")
    gu_f, gv_f, w2_f = gu_u.ravel(), gv_u.ravel(), np.outer(w_up, w_up).ravel()
    lu_1d = _lagrange_matrix_1d(g_p, g_up)
    interp_up = (lu_1d[:, None, :, None] * lu_1d[None, :, None, :]).reshape(-1, p2)
    g_s, w_s = _cached_leggauss(sinh_order)
    t_01, wt_01 = 0.5 * (g_s + 1.0), 0.5 * w_s
    kw_op = {"op": op, "kernel": kern, "k_or_kappa": param}

    cand_t, cand_p = [], []
    for e in range(mesh.n_panels):
        rad_e = float(rads[e]) + far_ratio * float(mesh.side_lengths[e])
        raw = pt_tree.query_ball_point(ctrs[e], rad_e)
        if raw and len(cp := (ra := np.asarray(raw, np.int64))[ra // p2 != e]):
            cand_t.append(cp)
            cand_p.append(np.full(len(cp), e, np.int64))
    if not cand_t:
        return _cache_put(
            _NEAR_PANEL_BIE_CACHE, key, csr_matrix((n_tot, n_tot), dtype=dtype)
        )
    all_t, all_p = np.concatenate(cand_t), np.concatenate(cand_p)
    if (cls_r := classify_near_bie_pairs_compiled(
        mesh, all_t, all_p, pts, far_ratio=far_ratio, sinh_ratio=sinh_ratio
    )) is not None:
        pc, pj = cls_r
        up_t, up_p = all_t[pc == 1], all_p[pc == 1]
        sh_t, sh_p, sh_j = all_t[pc == 2], all_p[pc == 2], pj[pc == 2]
    else:
        up_t, up_p, sh_t, sh_p, sh_j = _classify_near_pairs_numpy(
            mesh, pts, cand_t, cand_p, far_ratio, sinh_ratio
        )

    rows_i, cols_j, vals_v = [], [], []
    col_offs = np.arange(p2, dtype=np.int64)[None, :]

    def _add(tgts: np.ndarray, pans: np.ndarray, delta: np.ndarray, diag: Any):
        c_p = pans[:, None] * p2 + col_offs
        if diag is not None:
            rows_i.append(np.repeat(tgts, p2 + 1))
            cols_j.append(np.concatenate([c_p, tgts[:, None]], 1).ravel())
            vals_v.append(np.concatenate([delta, diag[:, None]], 1).ravel())
        else:
            rows_i.append(np.repeat(tgts, p2))
            cols_j.append(c_p.ravel())
            vals_v.append(delta.ravel())

    if len(up_t):
        n_u2 = len(gu_f)
        ju, hu, hv = mesh.surface._eval_box_grid_jet(
            mesh.charts, mesh.boxes, gu_f, gv_f
        )
        nu_a, au_a = mesh.surface.eval_normals_and_area(ju)
        up_pts = ju[:, 0, :].reshape(mesh.n_panels, n_u2, 3)
        up_nrms = nu_a.reshape(mesh.n_panels, n_u2, 3)
        up_wts = (
            au_a.reshape(mesh.n_panels, n_u2) * (hu * hv)[:, None] * w2_f[None, :]
        )
        if is_lap_dl and (c_up := eval_near_bie_upsample_rows_compiled(
            mesh, up_t, up_p, pts, up_pts, up_nrms, up_wts, lu_1d, lu_1d
        )) is not None:
            _add(up_t, up_p, c_up[0], c_up[1])
        else:
            for e_i in (int(er) for er in np.unique(up_p)):
                iu = up_t[up_p == e_i]
                xt, nt = pts[iu], nrms_all[iu][:, None, :]
                df_u = xt[:, None, :] - up_pts[e_i][None, :, :]
                df_n = xt[:, None, :] - mesh.nodes[e_i][None, :, :]
                nu_e, wu_e = up_nrms[e_i][None, :, :], up_wts[e_i][None, :]
                nn_e = mesh.normals[e_i][None, :, :]
                wn_e = mesh.weights[e_i][None, :]
                ku = _eval_op_kernel(df_u, nu_e, nt, **kw_op)
                kn = _eval_op_kernel(df_n, nn_e, nt, **kw_op)
                delta = (ku * wu_e) @ interp_up - kn * wn_e
                diag_u = None
                if op == "dl":
                    diag_u = (
                        -delta.sum(axis=1) if kern == "laplace"
                        else -(
                            _lap_dl_sum(df_u, nu_e, wu_e, axis=1)
                            - _lap_dl_sum(df_n, nn_e, wn_e, axis=1)
                        ).astype(dtype)
                    )
                _add(iu, np.full(len(iu), e_i, np.int64), delta, diag_u)

    if len(sh_t):
        c_sh = (
            eval_near_bie_sinh_rows_compiled(
                mesh, sh_t, sh_p, sh_j, pts, g_p, t_01, wt_01, sinh_div=3.0
            ) if is_lap_dl else None
        )
        if c_sh is not None:
            d_a, dg_a, ov = c_sh[0], c_sh[1], np.flatnonzero(c_sh[2] != 0)
        else:
            d_a = np.zeros((len(sh_t), p2), dtype=dtype)
            dg_a = np.zeros(len(sh_t), dtype=dtype) if op == "dl" else None
            ov = np.arange(len(sh_t), dtype=np.int64)
        for k_ov in ov:
            e, ti, jm = int(sh_p[k_ov]), int(sh_t[k_ov]), int(sh_j[k_ov])
            xt, nt = pts[ti], nrms_all[ti]
            u_s, v_s = _project_from_node(mesh, e, jm, g_p, xt)
            df_n = xt[None, :] - mesh.nodes[e]
            k_nv = _eval_op_kernel(df_n, mesh.normals[e], nt[None, :], **kw_op)
            k_nv = k_nv * mesh.weights[e]
            quad = _separable_sinh_panel_quad(
                mesh.surface, int(mesh.charts[e]), mesh.boxes[e], u_s, v_s, xt,
                panel_order=p, sinh_order=sinh_order, sinh_div=3.0,
            )
            lap_ex = 0.0
            if quad is None:
                row_ex = np.zeros(p2, dtype=dtype)
            else:
                pq, nq, awq, luq, lvq = quad
                df_q = xt[None, :] - pq
                kwa = _eval_op_kernel(df_q, nq, nt[None, :], **kw_op) * awq
                row_ex = ((luq * kwa[:, None]).T @ lvq).ravel()
                if op == "dl" and kern != "laplace":
                    lap_ex = float(_lap_dl_sum(df_q, nq, awq, axis=0))
            d_a[k_ov] = row_ex - k_nv
            if dg_a is not None:
                dg_a[k_ov] = (
                    -np.sum(d_a[k_ov]) if kern == "laplace"
                    else -(lap_ex - float(
                        _lap_dl_sum(df_n, mesh.normals[e], mesh.weights[e], axis=0)
                    ))
                )
        _add(sh_t, sh_p, d_a, dg_a)

    near_csr = (
        csr_matrix(
            (
                np.concatenate(vals_v),
                (np.concatenate(rows_i), np.concatenate(cols_j)),
            ),
            shape=(n_tot, n_tot),
        ) if rows_i else csr_matrix((n_tot, n_tot), dtype=dtype)
    )
    return _cache_put(_NEAR_PANEL_BIE_CACHE, key, near_csr)


def _prep_op_blocks(
    mesh: SurfacePanelMesh, op_name: str, duffy_order: int, kern: str, param: float,
    diff: np.ndarray | None, nrms: np.ndarray, wts: np.ndarray,
) -> tuple[np.ndarray, csr_matrix, np.ndarray | None]:
    d_mat = None
    if diff is not None:
        nt = nrms[:, None, :] if op_name == "adl" else None
        km = _eval_op_kernel(
            diff, nrms[None, :, :], nt, op=op_name, kernel=kern, k_or_kappa=param
        )
        np.fill_diagonal(km, 0.0)
        d_mat = km * wts[None, :]
    return (
        _build_self_panel_duffy_matrices(
            mesh, duffy_order=duffy_order, op=op_name, kernel=kern, k_or_kappa=param
        ),
        _build_near_panel_bie_correction(
            mesh, op=op_name, kernel=kern, k_or_kappa=param
        ),
        d_mat,
    )


def _make_fmm(pts: np.ndarray, kern: str, param: float, fmm_tol: float) -> Any:
    return AdaptiveClassicalFMM(
        pts.T, tol=fmm_tol, normalization="green",
        **classical_fmm_kwargs(kern, param),
    )


def _bie_setup(
    mesh: SurfacePanelMesh, g_rhs: np.ndarray, kernel: str, k_or_kappa: float,
    fmm_tol: float,
) -> tuple[Any, ...]:
    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    n_tot, p2 = mesh.n_nodes, mesh.order * mesh.order
    pts, nrms = mesh.nodes.reshape(n_tot, 3), mesh.normals.reshape(n_tot, 3)
    wts, g_vec = mesh.weights.reshape(n_tot), np.asarray(g_rhs, dtype).reshape(n_tot)
    use_dir = n_tot <= 2400
    diff = pts[:, None, :] - pts[None, :, :] if use_dir else None
    fmm = None if use_dir else _make_fmm(pts, kern, param, fmm_tol)
    return kern, param, dtype, n_tot, p2, pts, nrms, wts, g_vec, use_dir, diff, fmm


def _run_gmres(
    n_tot: int, dtype: Any, mv: Callable[[np.ndarray], np.ndarray], g: np.ndarray,
    *, x0: np.ndarray | None = None, tol: float, restart: int, maxiter: int,
) -> tuple[np.ndarray, int]:
    return gmres(
        LinearOperator((n_tot, n_tot), matvec=mv, dtype=dtype), g,
        x0=x0, rtol=tol, atol=0.0, restart=restart, maxiter=maxiter,
    )


def _solve_surface_double_layer_bie(
    mesh: SurfacePanelMesh, g_rhs: np.ndarray, *, gmres_tol: float = 1.0e-11,
    fmm_tol: float = 1.0e-11, duffy_order: int = 10, maxiter: int = 80,
    kernel: str = "laplace", k_or_kappa: float = 0.0,
    return_residual: bool = False, check_identity_tol: float | None = None,
) -> Any:
    if check_identity_tol is not None:
        check_double_layer_identity(mesh, warn_tol=check_identity_tol)
    (
        kern, param, dtype, n_tot, p2, pts, nrms, wts, g_vec, use_dir, diff, fmm
    ) = _bie_setup(mesh, g_rhs, kernel, k_or_kappa, fmm_tol)
    self_c, near_c, k_mat_d = _prep_op_blocks(
        mesh, "dl", duffy_order, kern, param, diff, nrms, wts
    )
    if use_dir:
        assert k_mat_d is not None and diff is not None
        k_one = (
            k_mat_d.sum(axis=1) if kern == "laplace"
            else _lap_dl_sum(diff, nrms[None, :, :], wts[None, :], zero_diag=True)
        )
    else:
        fl = fmm if kern == "laplace" else _make_fmm(pts, "laplace", 0.0, fmm_tol)
        k_one = fl.evaluate(dipoles=(nrms * wts[:, None]).T, pg=1).pot
    iters = [0]

    def _mv(mu: np.ndarray) -> np.ndarray:
        iters[0] += 1
        raw = (
            k_mat_d @ mu if use_dir  # type: ignore[operator]
            else fmm.evaluate(dipoles=(nrms * (wts * mu)[:, None]).T, pg=1).pot  # type: ignore[union-attr]
        )
        sc = np.einsum("eij,ej->ei", self_c, mu.reshape(mesh.n_panels, p2)).ravel()
        return -mu + raw - mu * k_one + sc + near_c @ mu

    sol, info = _run_gmres(
        n_tot, dtype, _mv, g_vec, x0=-g_vec,
        tol=gmres_tol, restart=40, maxiter=maxiter,
    )
    if return_residual:
        b_res = float(
            np.linalg.norm(_mv(sol) - g_vec)
            / max(float(np.linalg.norm(g_vec)), 1e-30)
        )
        if info != 0:
            warnings.warn(
                f"GMRES did not reach rtol={gmres_tol:.1e} "
                f"(info={info}, rel_res={b_res:.2e}).", UserWarning, stacklevel=2,
            )
        return sol, iters[0], b_res
    return sol, iters[0]


def _solve_surface_slp_bie(
    mesh: SurfacePanelMesh, g_rhs: np.ndarray, *, bc_type: str = "neumann",
    bc_alpha: np.ndarray | None = None, bc_beta: np.ndarray | None = None,
    gmres_tol: float = 1.0e-11, fmm_tol: float = 1.0e-11, duffy_order: int = 10,
    maxiter: int = 120, kernel: str = "laplace", k_or_kappa: float = 0.0,
) -> tuple[np.ndarray, int]:
    (
        kern, param, dtype, n_tot, p2, _, nrms, wts, g_vec, use_dir, diff, fmm
    ) = _bie_setup(mesh, g_rhs, kernel, k_or_kappa, fmm_tol)
    alpha = (
        np.zeros(n_tot, dtype) if bc_alpha is None
        else np.asarray(bc_alpha, dtype).reshape(n_tot)
    )
    beta = (
        np.ones(n_tot, dtype) if bc_beta is None
        else np.asarray(bc_beta, dtype).reshape(n_tot)
    )
    need_sl, need_adl = bool(np.any(alpha != 0.0)), bool(np.any(beta != 0.0))
    add_r1 = bc_type == "neumann" and kern == "laplace" and (not need_sl)
    area = max(float(np.sum(wts)), 1e-30)
    if add_r1:
        compat = abs(float(np.real(np.dot(wts, g_vec)))) / (
            area * max(float(np.max(np.abs(g_vec))), 1e-30)
        )
        if compat > 1e-4:
            warnings.warn(
                f"Laplace Neumann compatibility defect |int g dS|/(area*||g||) "
                f"= {compat:.2e} exceeds 1.0e-4.", UserWarning, stacklevel=2,
            )
    ops = {
        nm: _prep_op_blocks(mesh, nm, duffy_order, kern, param, diff, nrms, wts)
        for nm, act in (("sl", need_sl), ("adl", need_adl)) if act
    }
    iters = [0]

    def _mv(sig: np.ndarray) -> np.ndarray:
        iters[0] += 1
        out, sp = np.zeros(n_tot, dtype), sig.reshape(mesh.n_panels, p2)
        fr = (
            None if use_dir
            else fmm.evaluate(charges=wts * sig, pg=2 if need_adl else 1)  # type: ignore[union-attr]
        )
        if need_sl:
            sc, nc, dm = ops["sl"]
            b_sl = (dm @ sig) if use_dir else fr.pot  # type: ignore[union-attr,operator]
            s_c = np.einsum("eij,ej->ei", sc, sp).ravel()
            out += alpha * (b_sl + s_c + nc @ sig)
        if need_adl:
            sc, nc, dm = ops["adl"]
            b_ad = (dm @ sig) if use_dir else np.sum(fr.grad.T * nrms, 1)  # type: ignore[union-attr,operator]
            out += beta * (
                0.5 * sig + b_ad + np.einsum("eij,ej->ei", sc, sp).ravel() + nc @ sig
            )
        return out + ((1.0 / area) * np.dot(wts, sig) if add_r1 else 0.0)

    sol, _ = _run_gmres(
        n_tot, dtype, _mv, g_vec, tol=gmres_tol, restart=50, maxiter=maxiter
    )
    return sol, iters[0]


def _separable_sinh_panel_quad(
    surface: ParametricSurface3D, chart: int, box: np.ndarray, u_star: float,
    v_star: float, target_pt: np.ndarray, *, panel_order: int,
    sinh_order: int = 16, sinh_div: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    u0, u1, v0, v1 = (float(box[i]) for i in range(4))
    js = surface.eval_jet(
        np.array([chart], np.int64), np.array([u_star]), np.array([v_star])
    )[0]
    hd = float(np.linalg.norm(target_pt - js[0]))
    hu = max(hd / max(float(np.linalg.norm(js[1])), 1e-12), 1e-12)
    hv = max(hd / max(float(np.linalg.norm(js[2])), 1e-12), 1e-12)
    uv, uw = _sinh_1d_split(u0, u1, u_star, hu, n_per=sinh_order, sinh_div=sinh_div)
    vv, vw = _sinh_1d_split(v0, v1, v_star, hv, n_per=sinh_order, sinh_div=sinh_div)
    if len(uv) == 0 or len(vv) == 0:
        return None
    uu, vv_g = np.meshgrid(uv, vv, indexing="ij")
    u_a, v_a = uu.ravel(), vv_g.ravel()
    jet = surface.eval_jet(np.full(len(u_a), chart, np.int64), u_a, v_a)
    nrms, area = surface.eval_normals_and_area(jet)
    g_p, _ = _cached_leggauss(panel_order)
    lu = _lagrange_matrix_1d(g_p, 2.0 * (u_a - u0) / (u1 - u0) - 1.0)
    lv = _lagrange_matrix_1d(g_p, 2.0 * (v_a - v0) / (v1 - v0) - 1.0)
    return jet[:, 0, :], nrms, area * np.outer(uw, vw).ravel(), lu, lv


def _find_close_target_panel_pairs(
    mesh: SurfacePanelMesh, tgt: np.ndarray, close_ratio: float
) -> tuple[np.ndarray, np.ndarray]:
    ctrs, rads = _panel_centers_and_radii(mesh)
    near = cKDTree(ctrs).query_ball_point(
        tgt, float(np.max(rads + close_ratio * mesh.side_lengths))
    )
    cnts = np.fromiter((len(nb) for nb in near), np.int64, count=len(tgt))
    if (n_p := int(cnts.sum())) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    pt = np.repeat(np.arange(len(tgt), dtype=np.int64), cnts)
    pp = np.fromiter((e for nb in near for e in nb), np.int64, count=n_p)
    keep = np.linalg.norm(tgt[pt] - ctrs[pp], axis=1) <= (
        rads[pp] + close_ratio * mesh.side_lengths[pp]
    )
    return pt[keep], pp[keep]


def check_double_layer_identity(
    mesh: SurfacePanelMesh, *, n_probes: int = 32, depth_factor: float = 0.05,
    close_ratio: float = 1.05, duffy_order: int = 16, fmm_tol: float = 1.0e-11,
    warn_tol: float | None = None,
) -> float:
    """Return max unsubtracted ``|D_raw[1] + 1|`` at interior near-panel probes."""
    if mesh.n_panels == 0:
        return 0.0
    n_p = min(max(int(n_probes), 1), mesh.n_panels)
    sel = np.unique(np.linspace(0, mesh.n_panels - 1, n_p).astype(np.int64))
    u_m = 0.5 * (mesh.boxes[sel, 0] + mesh.boxes[sel, 1])
    v_m = 0.5 * (mesh.boxes[sel, 2] + mesh.boxes[sel, 3])
    jet = mesh.surface.eval_jet(mesh.charts[sel], u_m, v_m)
    n_c = mesh.surface.eval_normals_and_area(jet)[0]
    dep_v = (float(depth_factor) * mesh.side_lengths[sel])[:, None]
    probes = jet[:, 0, :] - dep_v * n_c
    d_raw = _eval_layer_interior(
        mesh, np.ones(mesh.n_nodes), probes, layer="dl", fmm_tol=fmm_tol,
        close_ratio=close_ratio, duffy_order=duffy_order,
        _subtract_identity=False, _seed_panels=(sel, u_m, v_m),
    )
    defect = float(np.max(np.abs(d_raw + 1.0)))
    if warn_tol is not None and defect > float(warn_tol):
        warnings.warn(
            f"Unsubtracted double-layer identity defect max|D[1]+1| = "
            f"{defect:.2e} exceeds {float(warn_tol):.2e}.",
            UserWarning, stacklevel=2,
        )
    return defect


def _locate_foot_panels(
    mesh: SurfacePanelMesh, tgt: np.ndarray, d_pan: np.ndarray, g_p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_tgt, p = len(tgt), mesh.order
    fr = mesh.surface.find_foot_points(
        tgt, sample_spacing=0.15 * float(np.min(mesh.side_lengths))
    )
    c_ch, c_u, c_v = mesh.surface.canonicalize_chart_params(
        fr.chart, fr.params[:, 0], fr.params[:, 1]
    )
    ctrs = mesh.nodes.mean(axis=1)
    ch_pans = {
        int(c): np.flatnonzero(mesh.charts == c) for c in np.unique(mesh.charts)
    }
    fp, fu, fv = np.empty(n_tgt, np.int64), np.empty(n_tgt), np.empty(n_tgt)
    for i in range(n_tgt):
        ce = ch_pans[int(c_ch[i])]
        bc = mesh.boxes[ce]
        hit = (
            (c_u[i] >= bc[:, 0] - 1e-12) & (c_u[i] <= bc[:, 1] + 1e-12)
            & (c_v[i] >= bc[:, 2] - 1e-12) & (c_v[i] <= bc[:, 3] + 1e-12)
        )
        eh = (
            int(ce[int(np.flatnonzero(hit)[0])]) if hit.any()
            else int(ce[int(np.argmin(np.sum((ctrs[ce] - fr.foot[i]) ** 2, 1)))])
        )
        fp[i] = eh
        fu[i], fv[i] = mesh.surface.clip_params_to_box(
            float(c_u[i]), float(c_v[i]), mesh.boxes[eh]
        )
    fpb = mesh.boxes[fp]
    su = np.clip(2.0 * (fu - fpb[:, 0]) / (fpb[:, 1] - fpb[:, 0]) - 1.0, -1.0, 1.0)
    sv = np.clip(2.0 * (fv - fpb[:, 2]) / (fpb[:, 3] - fpb[:, 2]) - 1.0, -1.0, 1.0)
    mu_f = np.einsum(
        "ia,iab,ib->i", _lagrange_matrix_1d(g_p, su),
        d_pan[fp].reshape(n_tgt, p, p), _lagrange_matrix_1d(g_p, sv),
    )
    return fp, fu, fv, mu_f


def _close_contrib(
    diff: np.ndarray, nrm: np.ndarray, w: np.ndarray, d_v: np.ndarray, mu0: Any,
    *, is_dl: bool, kern: str, param: float, need_g: bool,
) -> tuple[Any, np.ndarray | None]:
    if is_dl:
        k_v, kl = eval_sl_dl_kernels(diff, nrm, kern, param)[1:3]
        assert k_v is not None and kl is not None
        val = np.sum(w * (k_v * d_v - kl * mu0))
        if not need_g:
            return val, None
        gk = eval_sl_grad_and_dl_grad(diff, nrm, kern, param)[1]
        gkl = gk if kern == "laplace" else eval_sl_grad_and_dl_grad(
            diff, nrm, "laplace"
        )[1]
        assert gk is not None and gkl is not None
        return val, np.sum(w[:, None] * (gk * d_v[:, None] - gkl * mu0), axis=0)
    sl = eval_sl_dl_kernels(diff, None, kern, param)[0]
    val = np.sum(sl * w * d_v)
    if not need_g:
        return val, None
    g = eval_sl_grad_and_dl_grad(diff, None, kern, param)[0]
    return val, np.sum(g * (w * d_v)[:, None], axis=0)


def _eval_layer_interior(
    mesh: SurfacePanelMesh, density: np.ndarray, targets: np.ndarray, *,
    layer: str, fmm_tol: float = 1.0e-11, close_ratio: float = 1.05,
    duffy_order: int = 16, kernel: str = "laplace", k_or_kappa: float = 0.0,
    return_gradient: bool = False, _subtract_identity: bool = True,
    _seed_panels: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> Any:
    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    n_tgt = len(tgt)
    if n_tgt == 0:
        z = np.zeros(0, dtype=dtype)
        return (z, np.zeros((0, 3), dtype=dtype)) if return_gradient else z
    n_tot, p = mesh.n_nodes, mesh.order
    p2, is_dl = p * p, (layer == "dl")
    pts, nrms = mesh.nodes.reshape(n_tot, 3), mesh.normals.reshape(n_tot, 3)
    wts = mesh.weights.reshape(n_tot)
    d_vec = np.asarray(density, dtype).reshape(n_tot)
    d_pan, pg_m = d_vec.reshape(mesh.n_panels, p2), (2 if return_gradient else 1)
    g_p, _ = _cached_leggauss(p)
    fp = np.full(n_tgt, -1, dtype=np.int64)
    fu, fv, mu_f = np.zeros(n_tgt), np.zeros(n_tgt), np.zeros(n_tgt, dtype=dtype)

    if is_dl:
        d_mu, gd_mu = eval_global_point_or_dipole(
            pts, tgt, dipoles=(nrms * (wts * d_vec)[:, None]).T,
            kernel=kern, k_or_kappa=param, pg=pg_m, fmm_tol=fmm_tol,
        )
        if _subtract_identity:
            fp, fu, fv, mu_f = _locate_foot_panels(mesh, tgt, d_pan, g_p)
            d_1, gd_1 = eval_global_point_or_dipole(
                pts, tgt, dipoles=(nrms * wts[:, None]).T,
                kernel="laplace", pg=pg_m, fmm_tol=fmm_tol,
            )
            val = np.asarray(-mu_f + (d_mu - mu_f * d_1), dtype=dtype)
            grad_out = (
                np.asarray(gd_mu - mu_f[:, None] * gd_1, dtype=dtype)
                if (return_gradient and gd_mu is not None and gd_1 is not None)
                else None
            )
        else:
            if _seed_panels is not None:
                fp, fu, fv = _seed_panels
            val, grad_out = np.asarray(d_mu, dtype=dtype).copy(), None
    else:
        pot, g_raw = eval_global_point_or_dipole(
            pts, tgt, charges=wts * d_vec,
            kernel=kern, k_or_kappa=param, pg=pg_m, fmm_tol=fmm_tol,
        )
        val = np.asarray(pot, dtype=dtype).copy()
        grad_out = (
            np.asarray(g_raw, dtype=dtype).copy()
            if (return_gradient and g_raw is not None) else None
        )

    if close_ratio <= 0.0:
        return (val, grad_out) if return_gradient else val
    pair_t, pair_p = _find_close_target_panel_pairs(mesh, tgt, close_ratio)
    if len(pair_t) == 0:
        return (val, grad_out) if return_gradient else val
    g_s, w_s = _cached_leggauss(duffy_order)
    c_dl = (
        eval_dl_close_pairs_compiled(
            mesh, d_pan, tgt, mu_f, fp, fu, fv, pair_t, pair_p, g_p,
            0.5 * (g_s + 1.0), 0.5 * w_s, close_ratio=close_ratio, sinh_div=2.5,
        ) if (is_dl and kern == "laplace" and not return_gradient) else None
    )
    if c_dl is not None:
        np.add.at(val, pair_t, c_dl[0])
        ov = np.flatnonzero(c_dl[1] != 0)
    else:
        ov = np.arange(len(pair_t), dtype=np.int64)
    need_g = return_gradient and grad_out is not None
    for k_ov in ov:
        i, e = int(pair_t[k_ov]), int(pair_p[k_ov])
        xi, mu0 = tgt[i], mu_f[i]
        diff_e = xi[None, :] - mesh.nodes[e]
        r2_e = np.sum(diff_e * diff_e, axis=1)
        if math.sqrt(float(np.min(r2_e))) > close_ratio * float(
            mesh.side_lengths[e]
        ):
            continue
        u_s, v_s = (
            (float(fu[i]), float(fv[i])) if (is_dl and e == int(fp[i]))
            else _project_from_node(mesh, e, int(np.argmin(r2_e)), g_p, xi)
        )
        quad = _separable_sinh_panel_quad(
            mesh.surface, int(mesh.charts[e]), mesh.boxes[e], u_s, v_s, xi,
            panel_order=p, sinh_order=duffy_order,
        )
        if quad is None:
            continue
        pq, nq, awq, luq, lvq = quad
        dq = np.einsum("qa,ab,qb->q", luq, d_pan[e].reshape(p, p), lvq)
        vq, gq = _close_contrib(
            xi[None, :] - pq, nq, awq, dq, mu0,
            is_dl=is_dl, kern=kern, param=param, need_g=need_g,
        )
        ve, ge = _close_contrib(
            diff_e, mesh.normals[e], mesh.weights[e], d_pan[e], mu0,
            is_dl=is_dl, kern=kern, param=param, need_g=need_g,
        )
        val[i] += vq - ve
        if need_g and grad_out is not None and gq is not None and ge is not None:
            grad_out[i] += gq - ge
    return (val, grad_out) if return_gradient else val


def _eval_double_layer_interior(
    mesh: SurfacePanelMesh, mu: np.ndarray, targets: np.ndarray, **kw: Any
) -> Any:
    return _eval_layer_interior(mesh, mu, targets, layer="dl", **kw)


def _eval_single_layer_interior(
    mesh: SurfacePanelMesh, sigma: np.ndarray, targets: np.ndarray, **kw: Any
) -> Any:
    return _eval_layer_interior(mesh, sigma, targets, layer="sl", **kw)
