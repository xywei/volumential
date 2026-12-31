# SPDX-License-Identifier: MIT
"""Singular/near-singular surface BIE quadrature and solvers for 3D cut-cell BVPs."""

from __future__ import annotations

import math
import warnings
from collections import OrderedDict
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
    diff: np.ndarray, normals_src: np.ndarray, normals_tgt: np.ndarray | None,
    *, op: str, kernel: str, k_or_kappa: float,
) -> np.ndarray:
    if op == "dl":
        _, dl, _, _ = eval_sl_dl_kernels(diff, normals_src, kernel, k_or_kappa)
        assert dl is not None
        return dl
    if op == "sl":
        return eval_sl_dl_kernels(diff, None, kernel, k_or_kappa)[0]
    if op == "adl":
        assert normals_tgt is not None
        return np.sum(
            eval_sl_grad_and_dl_grad(
                diff, None, kernel, k_or_kappa
            )[0] * normals_tgt,
            axis=-1
        )
    raise ValueError(f"unsupported BIE operator {op!r}")


def _cache_put(cache: OrderedDict[Any, Any], key: Any, val: Any) -> Any:
    cache[key] = val
    while len(cache) > _MAX_BIE_CACHE_ENTRIES:
        cache.popitem(last=False)
    return val


def _project_point_onto_panel(
    surface: ParametricSurface3D, ch: int, box: np.ndarray, u_init: float,
    v_init: float, x_t: np.ndarray
) -> tuple[float, float]:
    u_s, v_s = float(u_init), float(v_init)
    u0, u1, v0, v1 = (float(box[i]) for i in range(4))
    ch_arr = np.array([ch], dtype=np.int64)
    for _ in range(5):
        jl = surface.eval_jet(ch_arr, np.array([u_s]), np.array([v_s]))[0]
        rl, xu, xv = jl[0] - x_t, jl[1], jl[2]
        huu, huv, hvv = (
            float(np.dot(xu, xu)), float(np.dot(xu, xv)), float(np.dot(xv, xv))
        )
        if (det := huu * hvv - huv * huv) <= 1.0e-24:
            break
        gu, gv = float(np.dot(rl, xu)), float(np.dot(rl, xv))
        u_n = float(np.clip(u_s - (hvv * gu - huv * gv) / det, u0, u1))
        v_n = float(np.clip(v_s - (huu * gv - huv * gu) / det, v0, v1))
        if abs(u_n - u_s) + abs(v_n - v_s) < 1.0e-13:
            return u_n, v_n
        u_s, v_s = u_n, v_n
    return u_s, v_s


def _build_self_panel_duffy_matrices(
    mesh: SurfacePanelMesh, *, duffy_order: int = 10, op: str = "dl",
    kernel: str = "laplace", k_or_kappa: float = 0.0
) -> np.ndarray:
    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    is_lap_dl = op == "dl" and kern == "laplace"
    key: tuple[Any, ...] = (
        (mesh.panel_fingerprint(), int(mesh.order), int(duffy_order))
        if is_lap_dl
        else (
            mesh.panel_fingerprint(), int(mesh.order), int(duffy_order), op, kern,
            param
        )
    )
    if (cached := _SELF_PANEL_DUFFY_CACHE.get(key)) is not None:
        _SELF_PANEL_DUFFY_CACHE.move_to_end(key)
        return cached

    n_pan, p = mesh.n_panels, mesh.order
    p2 = p * p
    xi_all, eta_all, ref_w, lu, lv = _canonical_self_panel_duffy_rule(
        p, int(duffy_order)
    )
    n_q = xi_all.shape[1]
    if is_lap_dl and (corr_c := build_self_panel_duffy_compiled(
        mesh, xi_all, eta_all, ref_w, lu, lv
    )) is not None:
        return _cache_put(_SELF_PANEL_DUFFY_CACHE, key, corr_c)

    corr = np.zeros((n_pan, p2, p2), dtype=dtype)
    diag = np.arange(p2)
    for e in range(n_pan):
        u0, u1, v0, v1 = (float(v) for v in mesh.boxes[e])
        hu, hv, um, vm = (
            0.5 * (u1 - u0), 0.5 * (v1 - v0), 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        )
        x_e, n_e, w_e = mesh.nodes[e], mesh.normals[e], mesh.weights[e]
        diff = x_e[:, None, :] - x_e[None, :, :]
        k_nv = _eval_op_kernel(
            diff, n_e[None, :, :], n_e[:, None, :], op=op, kernel=kern,
            k_or_kappa=param
        )
        np.fill_diagonal(k_nv, 0.0)
        m_nv = k_nv * w_e[None, :]

        jet = mesh.surface.eval_jet(
            np.full(p2 * n_q, int(mesh.charts[e]), dtype=np.int64),
            (um + hu * xi_all).ravel(), (vm + hv * eta_all).ravel()
        )
        nrm_q, area_q = mesh.surface.eval_normals_and_area(jet)
        df_q, nrm_q3 = x_e[
            :, None, :
        ] - jet[:, 0, :].reshape(p2, n_q, 3), nrm_q.reshape(p2, n_q, 3)
        kw = _eval_op_kernel(
            df_q, nrm_q3, n_e[:, None, :], op=op, kernel=kern, k_or_kappa=param
        ) * area_q.reshape(p2, n_q) * (hu * hv) * ref_w
        m_df = ((lu * kw[:, :, None]).transpose(0, 2, 1) @ lv).reshape(p2, p2)

        if op == "dl":
            if kern == "laplace":
                m_nv[diag, diag] = -m_nv.sum(axis=1)
                m_df[diag, diag] -= kw.sum(axis=1)
            else:
                dl_ln = eval_sl_dl_kernels(diff, n_e[None, :, :], "laplace")[1]
                dl_lq = eval_sl_dl_kernels(df_q, nrm_q3, "laplace")[1]
                assert dl_ln is not None and dl_lq is not None
                np.fill_diagonal(dl_ln, 0.0)
                m_df[diag, diag] -= (
                    dl_lq * area_q.reshape(p2, n_q) * (hu * hv) * ref_w
                ).sum(axis=1) - (dl_ln * w_e[None, :]).sum(axis=1)
        corr[e] = m_df - m_nv
    return _cache_put(_SELF_PANEL_DUFFY_CACHE, key, corr)


def _build_near_panel_bie_correction(
    mesh: SurfacePanelMesh, *, far_ratio: float = 0.65, sinh_ratio: float = 0.14,
    upsample_order: int = 26, sinh_order: int = 10, op: str = "dl",
    kernel: str = "laplace", k_or_kappa: float = 0.0,
) -> csr_matrix:
    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    is_lap_dl = op == "dl" and kern == "laplace"
    base_k = (
        mesh.panel_fingerprint(), int(mesh.order), float(far_ratio),
        float(sinh_ratio), int(upsample_order), int(sinh_order)
    )
    key = base_k if is_lap_dl else (*base_k, op, kern, param)
    if (cached := _NEAR_PANEL_BIE_CACHE.get(key)) is not None:
        _NEAR_PANEL_BIE_CACHE.move_to_end(key)
        return cached

    n_tot, p = mesh.n_nodes, mesh.order
    p2 = p * p
    pts, nrms_all = mesh.nodes.reshape(n_tot, 3), mesh.normals.reshape(n_tot, 3)
    pan_ctrs = mesh.nodes.mean(axis=1)
    pan_rads = np.sqrt(np.sum(
        (mesh.nodes - pan_ctrs[:, None, :]) ** 2, axis=2
    ).max(axis=1))
    pt_tree = cKDTree(pts)
    g_p, _ = _cached_leggauss(p)
    g_up, w_up = _cached_leggauss(upsample_order)
    gu_u, gv_u = np.meshgrid(g_up, g_up, indexing="ij")
    gu_f, gv_f, w2_f = gu_u.ravel(), gv_u.ravel(), np.outer(w_up, w_up).ravel()
    lu_1d = _lagrange_matrix_1d(g_p, g_up)
    interp_up = (lu_1d[:, None, :, None] * lu_1d[None, :, None, :]).reshape(
        len(gu_f), p2
    )
    g_s, w_s = _cached_leggauss(sinh_order)
    t_01, wt_01 = 0.5 * (g_s + 1.0), 0.5 * w_s

    cand_t, cand_p = [], []
    for e in range(mesh.n_panels):
        if not (raw := pt_tree.query_ball_point(
            pan_ctrs[e], float(pan_rads[e]) + far_ratio * float(mesh.side_lengths[e])
        )):
            continue
        c_pts = np.asarray(raw, dtype=np.int64)
        c_pts = c_pts[c_pts // p2 != e]
        if len(c_pts):
            cand_t.append(c_pts)
            cand_p.append(np.full(len(c_pts), e, dtype=np.int64))
    if not cand_t:
        return _cache_put(
            _NEAR_PANEL_BIE_CACHE, key, csr_matrix((n_tot, n_tot), dtype=dtype)
        )

    all_t, all_p = np.concatenate(cand_t), np.concatenate(cand_p)
    if (cls_res := classify_near_bie_pairs_compiled(
        mesh, all_t, all_p, pts, far_ratio=far_ratio, sinh_ratio=sinh_ratio
    )) is not None:
        p_cls, p_jm = cls_res
        up_tgt, up_pan = all_t[p_cls == 1], all_p[p_cls == 1]
        sh_tgt, sh_pan, sh_jmin = (
            all_t[p_cls == 2], all_p[p_cls == 2], p_jm[p_cls == 2]
        )
    else:
        ut, up_, st, sp_, sj = [], [], [], [], []
        for cp, pv in zip(cand_t, cand_p, strict=True):
            e, l_e = int(pv[0]), float(mesh.side_lengths[int(pv[0])])
            r2 = np.sum(
                (pts[cp][:, None, :] - mesh.nodes[e][None, :, :]) ** 2, axis=2
            )
            jm = np.argmin(r2, axis=1)
            dm = np.sqrt(r2[np.arange(len(cp)), jm])
            if (mu := (dm >= sinh_ratio * l_e) & (dm < far_ratio * l_e)).any():
                ut.append(cp[mu])
                up_.append(np.full(int(mu.sum()), e, dtype=np.int64))
            if (ms := dm < sinh_ratio * l_e).any():
                st.append(cp[ms])
                sp_.append(np.full(int(ms.sum()), e, dtype=np.int64))
                sj.append(jm[ms])
        e0 = np.zeros(0, dtype=np.int64)
        up_tgt, up_pan, sh_tgt, sh_pan, sh_jmin = (
            np.concatenate(v) if v else e0 for v in (ut, up_, st, sp_, sj)
        )

    rows_i, cols_j, vals_v = [], [], []
    col_offs = np.arange(p2, dtype=np.int64)[None, :]

    def _add(
        tgts: np.ndarray, pans: np.ndarray, delta: np.ndarray,
        diag: np.ndarray | None
    ) -> None:
        if diag is not None:
            rows_i.append(np.repeat(tgts, p2 + 1))
            cols_j.append(np.concatenate(
                [pans[:, None] * p2 + col_offs, tgts[:, None]], axis=1
            ).ravel())
            vals_v.append(np.concatenate([delta, diag[:, None]], axis=1).ravel())
        else:
            rows_i.append(np.repeat(tgts, p2))
            cols_j.append((pans[:, None] * p2 + col_offs).ravel())
            vals_v.append(delta.ravel())

    if len(up_tgt):
        n_u2 = len(gu_f)
        hu, hv = 0.5 * (
            mesh.boxes[:, 1] - mesh.boxes[:, 0]
        ), 0.5 * (mesh.boxes[:, 3] - mesh.boxes[:, 2])
        um, vm = 0.5 * (
            mesh.boxes[:, 0] + mesh.boxes[:, 1]
        ), 0.5 * (mesh.boxes[:, 2] + mesh.boxes[:, 3])
        jet_u = mesh.surface.eval_jet(
            np.repeat(mesh.charts, n_u2),
            (um[:, None] + hu[:, None] * gu_f[None, :]).ravel(),
            (vm[:, None] + hv[:, None] * gv_f[None, :]).ravel()
        )
        nu_a, au_a = mesh.surface.eval_normals_and_area(jet_u)
        up_pts, up_nrms = jet_u[:, 0, :].reshape(
            mesh.n_panels, n_u2, 3
        ), nu_a.reshape(mesh.n_panels, n_u2, 3)
        up_wts = au_a.reshape(
            mesh.n_panels, n_u2
        ) * (hu * hv)[:, None] * w2_f[None, :]
        if is_lap_dl and (c_up := eval_near_bie_upsample_rows_compiled(
            mesh, up_tgt, up_pan, pts, up_pts, up_nrms, up_wts, lu_1d, lu_1d
        )) is not None:
            _add(up_tgt, up_pan, c_up[0], c_up[1])
        else:
            for e_raw in np.unique(up_pan):
                e_i = int(e_raw)
                iu = up_tgt[up_pan == e_i]
                xt, nt = pts[iu], nrms_all[iu][:, None, :]
                df_u, df_n = xt[:, None, :] - up_pts[e_i][
                    None, :, :
                ], xt[:, None, :] - mesh.nodes[e_i][None, :, :]
                row_ex = (_eval_op_kernel(
                    df_u, up_nrms[e_i][None, :, :], nt, op=op, kernel=kern,
                    k_or_kappa=param
                ) * up_wts[e_i][None, :]) @ interp_up
                k_nv = _eval_op_kernel(
                    df_n, mesh.normals[e_i][None, :, :], nt, op=op, kernel=kern,
                    k_or_kappa=param
                ) * mesh.weights[e_i][None, :]
                delta = row_ex - k_nv
                diag_u = None
                if op == "dl":
                    if kern == "laplace":
                        diag_u = -delta.sum(axis=1)
                    else:
                        dlu = eval_sl_dl_kernels(
                            df_u, up_nrms[e_i][None, :, :], "laplace"
                        )[1]
                        dln = eval_sl_dl_kernels(
                            df_n, mesh.normals[e_i][None, :, :], "laplace"
                        )[1]
                        assert dlu is not None and dln is not None
                        diag_u = -(
                            np.sum(dlu * up_wts[e_i][None, :], axis=1)
                            - np.sum(dln * mesh.weights[e_i][None, :], axis=1)
                        ).astype(dtype)
                _add(iu, np.full(len(iu), e_i, dtype=np.int64), delta, diag_u)

    if len(sh_tgt):
        c_sh = eval_near_bie_sinh_rows_compiled(
            mesh, sh_tgt, sh_pan, sh_jmin, pts, g_p, t_01, wt_01, sinh_div=3.0
        ) if is_lap_dl else None
        if c_sh is not None:
            delta_a, diag_a, ov_idx = c_sh[0], c_sh[1], np.flatnonzero(c_sh[2] != 0)
        else:
            delta_a = np.zeros((len(sh_tgt), p2), dtype=dtype)
            diag_a = np.zeros(len(sh_tgt), dtype=dtype) if op == "dl" else None
            ov_idx = np.arange(len(sh_tgt), dtype=np.int64)
        for k_ov in ov_idx:
            e, ti, jm = int(sh_pan[k_ov]), int(sh_tgt[k_ov]), int(sh_jmin[k_ov])
            b_e, ch_e, x_t, n_t = (
                mesh.boxes[e], int(mesh.charts[e]), pts[ti], nrms_all[ti]
            )
            u_s, v_s = _project_point_onto_panel(
                mesh.surface, ch_e, b_e,
                0.5 * (b_e[0] + b_e[1]) + 0.5 * (b_e[1] - b_e[0])
                * float(g_p[jm // p]),
                0.5 * (b_e[2] + b_e[3]) + 0.5 * (b_e[3] - b_e[2])
                * float(g_p[jm % p]),
                x_t,
            )
            df_n = x_t[None, :] - mesh.nodes[e]
            k_nv = _eval_op_kernel(
                df_n, mesh.normals[e], n_t[None, :], op=op, kernel=kern,
                k_or_kappa=param
            ) * mesh.weights[e]
            quad = _separable_sinh_panel_quad(
                mesh.surface, ch_e, b_e, u_s, v_s, x_t, panel_order=p,
                sinh_order=sinh_order, sinh_div=3.0
            )
            lap_ex = 0.0
            if quad is None:
                row_ex = np.zeros(p2, dtype=dtype)
            else:
                pts_q, nrm_q, aw_q, lu_q, lv_q = quad
                df_q = x_t[None, :] - pts_q
                kw_a = _eval_op_kernel(
                    df_q, nrm_q, n_t[None, :], op=op, kernel=kern, k_or_kappa=param
                ) * aw_q
                row_ex = ((lu_q * kw_a[:, None]).T @ lv_q).ravel()
                if op == "dl" and kern != "laplace":
                    dl_lq = eval_sl_dl_kernels(df_q, nrm_q, "laplace")[1]
                    assert dl_lq is not None
                    lap_ex = float(np.sum(dl_lq * aw_q))
            delta_a[k_ov] = row_ex - k_nv
            if diag_a is not None:
                if kern == "laplace":
                    diag_a[k_ov] = -np.sum(delta_a[k_ov])
                else:
                    dl_ln = eval_sl_dl_kernels(df_n, mesh.normals[e], "laplace")[1]
                    assert dl_ln is not None
                    diag_a[k_ov] = -(lap_ex - float(np.sum(dl_ln * mesh.weights[e])))
        _add(sh_tgt, sh_pan, delta_a, diag_a)

    near_csr = (
        csr_matrix(
            (
                np.concatenate(vals_v),
                (np.concatenate(rows_i), np.concatenate(cols_j))
            ),
            shape=(n_tot, n_tot)
        )
        if rows_i else csr_matrix((n_tot, n_tot), dtype=dtype)
    )
    return _cache_put(_NEAR_PANEL_BIE_CACHE, key, near_csr)


def _solve_surface_double_layer_bie(
    mesh: SurfacePanelMesh, g_rhs: np.ndarray, *, gmres_tol: float = 1.0e-11,
    fmm_tol: float = 1.0e-11,
    duffy_order: int = 10, maxiter: int = 80, kernel: str = "laplace",
    k_or_kappa: float = 0.0, return_residual: bool = False,
) -> Any:
    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    n_tot, p2 = mesh.n_nodes, mesh.order * mesh.order
    pts, nrms, wts = (
        mesh.nodes.reshape(n_tot, 3), mesh.normals.reshape(n_tot, 3),
        mesh.weights.reshape(n_tot)
    )
    g_vec = np.asarray(g_rhs, dtype=dtype).reshape(n_tot)
    self_corr = _build_self_panel_duffy_matrices(
        mesh, duffy_order=duffy_order, op="dl", kernel=kern, k_or_kappa=param
    )
    near_corr = _build_near_panel_bie_correction(
        mesh, op="dl", kernel=kern, k_or_kappa=param
    )
    use_direct = n_tot <= 2400
    fmm: AdaptiveClassicalFMM | None = None
    k_mat_d: np.ndarray | None = None
    if use_direct:
        diff = pts[:, None, :] - pts[None, :, :]
        km = _eval_op_kernel(
            diff, nrms[None, :, :], None, op="dl", kernel=kern, k_or_kappa=param
        )
        np.fill_diagonal(km, 0.0)
        k_mat_d = km * wts[None, :]
        if kern == "laplace":
            k_one = k_mat_d.sum(axis=1)
        else:
            dl_l = eval_sl_dl_kernels(diff, nrms[None, :, :], "laplace")[1]
            assert dl_l is not None
            np.fill_diagonal(dl_l, 0.0)
            k_one = (dl_l * wts[None, :]).sum(axis=1)
    else:
        fmm = AdaptiveClassicalFMM(
            pts.T, tol=fmm_tol, normalization="green",
            **classical_fmm_kwargs(kern, param)
        )
        dip1 = (nrms * wts[:, None]).T
        k_one = (
            fmm.evaluate(dipoles=dip1, pg=1).pot
            if kern == "laplace"
            else AdaptiveClassicalFMM(
                pts.T, kernel="laplace", tol=fmm_tol, normalization="green"
            ).evaluate(dipoles=dip1, pg=1).pot
        )

    iters = [0]

    def _matvec(mu: np.ndarray) -> np.ndarray:
        iters[0] += 1
        raw = (k_mat_d @ mu) if use_direct else fmm.evaluate(
            dipoles=(nrms * (wts * mu)[:, None]).T, pg=1
        ).pot  # type: ignore[union-attr,operator]
        return -mu + raw - mu * k_one + np.einsum(
            "eij,ej->ei", self_corr, mu.reshape(mesh.n_panels, p2)
        ).reshape(n_tot) + near_corr @ mu

    sol, info = gmres(
        LinearOperator((n_tot, n_tot), matvec=_matvec, dtype=dtype), g_vec,
        x0=-g_vec, rtol=gmres_tol, atol=0.0, restart=40, maxiter=maxiter
    )
    if return_residual:
        res_vec = _matvec(sol) - g_vec
        b_res = float(
            np.linalg.norm(res_vec) / max(float(np.linalg.norm(g_vec)), 1.0e-30)
        )
        if info != 0:
            warnings.warn(
                f"GMRES did not reach rtol={gmres_tol:.1e} (info={info}, "
                f"rel_res={b_res:.2e}).",
                UserWarning, stacklevel=2,
            )
        return sol, iters[0], b_res
    return sol, iters[0]


def _solve_surface_slp_bie(
    mesh: SurfacePanelMesh, g_rhs: np.ndarray, *, bc_type: str = "neumann",
    bc_alpha: np.ndarray | None = None, bc_beta: np.ndarray | None = None,
    gmres_tol: float = 1.0e-11, fmm_tol: float = 1.0e-11, duffy_order: int = 10,
    maxiter: int = 120,
    kernel: str = "laplace", k_or_kappa: float = 0.0,
) -> tuple[np.ndarray, int]:
    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    n_tot, p2 = mesh.n_nodes, mesh.order * mesh.order
    pts, nrms, wts = (
        mesh.nodes.reshape(n_tot, 3), mesh.normals.reshape(n_tot, 3),
        mesh.weights.reshape(n_tot)
    )
    g_vec = np.asarray(g_rhs, dtype=dtype).reshape(n_tot)
    alpha = np.zeros(n_tot, dtype=dtype) if bc_alpha is None else np.asarray(
        bc_alpha, dtype=dtype
    ).reshape(n_tot)
    beta = np.ones(n_tot, dtype=dtype) if bc_beta is None else np.asarray(
        bc_beta, dtype=dtype
    ).reshape(n_tot)
    need_sl, need_adl = bool(np.any(alpha != 0.0)), bool(np.any(beta != 0.0))
    add_rank1 = bc_type == "neumann" and kern == "laplace" and (not need_sl)
    area_tot = max(float(np.sum(wts)), 1.0e-30)
    inv_area = 1.0 / area_tot
    if add_rank1:
        g_scale = max(float(np.max(np.abs(g_vec))), 1.0e-30)
        compat = abs(float(np.real(np.dot(wts, g_vec)))) / (area_tot * g_scale)
        if compat > 1.0e-4:
            warnings.warn(
                f"Laplace Neumann compatibility defect |int g dS|/(area*||g||) = "
                f"{compat:.2e} exceeds 1.0e-4.",
                UserWarning, stacklevel=2,
            )

    ops: dict[str, tuple[np.ndarray, csr_matrix, np.ndarray | None]] = {}
    use_direct = n_tot <= 2400
    diff = pts[:, None, :] - pts[None, :, :] if use_direct else None
    for op_name, active in (("sl", need_sl), ("adl", need_adl)):
        if not active:
            continue
        sc = _build_self_panel_duffy_matrices(
            mesh, duffy_order=duffy_order, op=op_name, kernel=kern, k_or_kappa=param
        )
        nc = _build_near_panel_bie_correction(
            mesh, op=op_name, kernel=kern, k_or_kappa=param
        )
        dm = None
        if use_direct:
            assert diff is not None
            km = _eval_op_kernel(
                diff, nrms[None, :, :],
                nrms[:, None, :] if op_name == "adl" else None, op=op_name,
                kernel=kern, k_or_kappa=param
            )
            np.fill_diagonal(km, 0.0)
            dm = km * wts[None, :]
        ops[op_name] = (sc, nc, dm)
    fmm = None if use_direct else AdaptiveClassicalFMM(
        pts.T, tol=fmm_tol, normalization="green",
        **classical_fmm_kwargs(kern, param)
    )
    iters = [0]

    def _matvec(sigma: np.ndarray) -> np.ndarray:
        iters[0] += 1
        out = np.zeros(n_tot, dtype=dtype)
        sp = sigma.reshape(mesh.n_panels, p2)
        fmm_res = None if use_direct else fmm.evaluate(
            charges=wts * sigma, pg=2 if need_adl else 1
        )  # type: ignore[union-attr]
        if need_sl:
            sc, nc, dm = ops["sl"]
            base = (dm @ sigma) if use_direct else fmm_res.pot  # type: ignore[union-attr,operator]
            out += alpha * (base + np.einsum(
                "eij,ej->ei", sc, sp
            ).reshape(n_tot) + nc @ sigma)
        if need_adl:
            sc, nc, dm = ops["adl"]
            base = (dm @ sigma) if use_direct else np.sum(
                fmm_res.grad.T * nrms, axis=1
            )  # type: ignore[union-attr,operator]
            out += beta * (0.5 * sigma + base + np.einsum(
                "eij,ej->ei", sc, sp
            ).reshape(n_tot) + nc @ sigma)
        if add_rank1:
            out += inv_area * np.dot(wts, sigma)
        return out

    sol, _ = gmres(
        LinearOperator((n_tot, n_tot), matvec=_matvec, dtype=dtype), g_vec,
        rtol=gmres_tol, atol=0.0, restart=50, maxiter=maxiter
    )
    return sol, iters[0]


def _separable_sinh_panel_quad(
    surface: ParametricSurface3D, chart: int, box: np.ndarray, u_star: float,
    v_star: float, target_pt: np.ndarray,
    *, panel_order: int, sinh_order: int = 16, sinh_div: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    u0, u1, v0, v1 = (float(box[i]) for i in range(4))
    jet_s = surface.eval_jet(
        np.array([chart], dtype=np.int64), np.array([u_star]), np.array([v_star])
    )[0]
    h_d = float(np.linalg.norm(target_pt - jet_s[0]))
    hu = max(h_d / max(float(np.linalg.norm(jet_s[1])), 1.0e-12), 1.0e-12)
    hv = max(h_d / max(float(np.linalg.norm(jet_s[2])), 1.0e-12), 1.0e-12)
    uv, uw = _sinh_1d_split(u0, u1, u_star, hu, n_per=sinh_order, sinh_div=sinh_div)
    vv, vw = _sinh_1d_split(v0, v1, v_star, hv, n_per=sinh_order, sinh_div=sinh_div)
    if len(uv) == 0 or len(vv) == 0:
        return None
    uu, vv_g = np.meshgrid(uv, vv, indexing="ij")
    u_a, v_a = uu.ravel(), vv_g.ravel()
    jet = surface.eval_jet(np.full(len(u_a), chart, dtype=np.int64), u_a, v_a)
    nrms, area = surface.eval_normals_and_area(jet)
    g_p, _ = _cached_leggauss(panel_order)
    lu = _lagrange_matrix_1d(g_p, 2.0 * (u_a - u0) / (u1 - u0) - 1.0)
    lv = _lagrange_matrix_1d(g_p, 2.0 * (v_a - v0) / (v1 - v0) - 1.0)
    return jet[:, 0, :], nrms, area * np.outer(uw, vw).ravel(), lu, lv


def _find_close_target_panel_pairs(
    mesh: SurfacePanelMesh, tgt: np.ndarray, close_ratio: float
) -> tuple[np.ndarray, np.ndarray]:
    ctrs = mesh.nodes.mean(axis=1)
    rads = np.sqrt(np.sum((mesh.nodes - ctrs[:, None, :]) ** 2, axis=2).max(axis=1))
    near = cKDTree(ctrs).query_ball_point(
        tgt, float(np.max(rads + close_ratio * mesh.side_lengths))
    )
    counts = np.fromiter((len(nb) for nb in near), dtype=np.int64, count=len(tgt))
    if (n_p := int(counts.sum())) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    pt = np.repeat(np.arange(len(tgt), dtype=np.int64), counts)
    pp = np.fromiter((e for nb in near for e in nb), dtype=np.int64, count=n_p)
    keep = np.linalg.norm(
        tgt[pt] - ctrs[pp], axis=1
    ) <= rads[pp] + close_ratio * mesh.side_lengths[pp]
    return pt[keep], pp[keep]


def _eval_layer_interior(
    mesh: SurfacePanelMesh, density: np.ndarray, targets: np.ndarray, *, layer: str,
    fmm_tol: float = 1.0e-11, close_ratio: float = 1.05, duffy_order: int = 16,
    kernel: str = "laplace", k_or_kappa: float = 0.0, return_gradient: bool = False,
) -> Any:
    kern, param, dtype = normalize_kernel_spec(kernel, k_or_kappa)
    tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    n_tgt = len(tgt)
    if n_tgt == 0:
        z = np.zeros(0, dtype=dtype)
        return (z, np.zeros((0, 3), dtype=dtype)) if return_gradient else z

    n_tot, p = mesh.n_nodes, mesh.order
    p2, is_dl = p * p, (layer == "dl")
    pts, nrms, wts = (
        mesh.nodes.reshape(n_tot, 3), mesh.normals.reshape(n_tot, 3),
        mesh.weights.reshape(n_tot)
    )
    d_vec = np.asarray(density, dtype=dtype).reshape(n_tot)
    d_pan = d_vec.reshape(mesh.n_panels, p2)
    pg_m = 2 if return_gradient else 1
    g_p, _ = _cached_leggauss(p)

    foot_panel = np.full(n_tgt, -1, dtype=np.int64)
    foot_u = np.zeros(n_tgt)
    foot_v = np.zeros(n_tgt)
    mu_foot = np.zeros(n_tgt, dtype=dtype)

    if is_dl:
        foot_res = mesh.surface.find_foot_points(
            tgt, sample_spacing=0.15 * float(np.min(mesh.side_lengths))
        )
        c_ch, c_u, c_v = mesh.surface.canonicalize_chart_params(
            foot_res.chart, foot_res.params[:, 0], foot_res.params[:, 1]
        )
        ctrs = mesh.nodes.mean(axis=1)
        ch_pans = {
            int(c): np.flatnonzero(mesh.charts == c) for c in np.unique(mesh.charts)
        }
        for i in range(n_tgt):
            cand_e = ch_pans[int(c_ch[i])]
            bc = mesh.boxes[cand_e]
            hit = (c_u[i] >= bc[:, 0] - 1e-12) & (
                c_u[i] <= bc[:, 1] + 1e-12
            ) & (c_v[i] >= bc[:, 2] - 1e-12) & (c_v[i] <= bc[:, 3] + 1e-12)
            eh = int(cand_e[int(np.flatnonzero(hit)[0])]) if hit.any() else int(
                cand_e[int(np.argmin(np.sum(
                    (ctrs[cand_e] - foot_res.foot[i]) ** 2, axis=1
                )))]
            )
            foot_panel[i] = eh
            foot_u[i], foot_v[i] = mesh.surface.clip_params_to_box(
                float(c_u[i]), float(c_v[i]), mesh.boxes[eh]
            )
        fpb = mesh.boxes[foot_panel]
        lu_a = _lagrange_matrix_1d(
            g_p,
            np.clip(
                2.0 * (foot_u - fpb[:, 0]) / (fpb[:, 1] - fpb[:, 0]) - 1.0, -1.0, 1.0
            )
        )
        lv_a = _lagrange_matrix_1d(
            g_p,
            np.clip(
                2.0 * (foot_v - fpb[:, 2]) / (fpb[:, 3] - fpb[:, 2]) - 1.0, -1.0, 1.0
            )
        )
        mu_foot = np.einsum(
            "ia,iab,ib->i", lu_a, d_pan[foot_panel].reshape(n_tgt, p, p), lv_a
        )

        d_mu, gd_mu = eval_global_point_or_dipole(
            pts, tgt, dipoles=(nrms * (wts * d_vec)[:, None]).T, kernel=kern,
            k_or_kappa=param, pg=pg_m, fmm_tol=fmm_tol
        )
        d_one, gd_one = eval_global_point_or_dipole(
            pts, tgt, dipoles=(nrms * wts[:, None]).T, kernel="laplace", pg=pg_m,
            fmm_tol=fmm_tol
        )
        val = np.asarray(-mu_foot + (d_mu - mu_foot * d_one), dtype=dtype)
        grad_out = np.asarray(
            gd_mu - mu_foot[:, None] * gd_one, dtype=dtype
        ) if (return_gradient and gd_mu is not None and gd_one is not None) else None
    else:
        pot, g_raw = eval_global_point_or_dipole(
            pts, tgt, charges=wts * d_vec, kernel=kern, k_or_kappa=param, pg=pg_m,
            fmm_tol=fmm_tol
        )
        val = np.asarray(pot, dtype=dtype).copy()
        grad_out = np.asarray(
            g_raw, dtype=dtype
        ).copy() if (return_gradient and g_raw is not None) else None

    pair_tgt, pair_pan = _find_close_target_panel_pairs(mesh, tgt, close_ratio)
    if len(pair_tgt) == 0:
        return (val, grad_out) if return_gradient else val

    g_s, w_s = _cached_leggauss(duffy_order)
    compiled_dl = (
        eval_dl_close_pairs_compiled(
            mesh, d_pan, tgt, mu_foot, foot_panel, foot_u, foot_v,
            pair_tgt, pair_pan, g_p, 0.5 * (g_s + 1.0), 0.5 * w_s,
            close_ratio=close_ratio, sinh_div=2.5,
        )
        if (is_dl and kern == "laplace" and not return_gradient) else None
    )
    if compiled_dl is not None:
        np.add.at(val, pair_tgt, compiled_dl[0])
        ov_pairs = np.flatnonzero(compiled_dl[1] != 0)
    else:
        ov_pairs = np.arange(len(pair_tgt), dtype=np.int64)

    for k_ov in ov_pairs:
        i, e = int(pair_tgt[k_ov]), int(pair_pan[k_ov])
        x_i, mu0, l_e = tgt[i], mu_foot[i], float(mesh.side_lengths[e])
        x_e, n_e, w_e = mesh.nodes[e], mesh.normals[e], mesh.weights[e]
        diff_e = x_i[None, :] - x_e
        r2_e = np.sum(diff_e * diff_e, axis=1)
        if math.sqrt(float(np.min(r2_e))) > close_ratio * l_e:
            continue
        b_e, ch_e = mesh.boxes[e], int(mesh.charts[e])
        if is_dl and e == int(foot_panel[i]):
            u_s, v_s = float(foot_u[i]), float(foot_v[i])
        else:
            iu, iv = divmod(int(np.argmin(r2_e)), p)
            u_s, v_s = _project_point_onto_panel(
                mesh.surface, ch_e, b_e,
                0.5 * (b_e[0] + b_e[1]) + 0.5 * (b_e[1] - b_e[0]) * float(g_p[iu]),
                0.5 * (b_e[2] + b_e[3]) + 0.5 * (b_e[3] - b_e[2]) * float(g_p[iv]),
                x_i,
            )
        if (quad := _separable_sinh_panel_quad(
            mesh.surface, ch_e, b_e, u_s, v_s, x_i, panel_order=p,
            sinh_order=duffy_order
        )) is None:
            continue
        pts_q, nrm_q, aw_q, lu_q, lv_q = quad
        dq = np.einsum("qa,ab,qb->q", lu_q, d_pan[e].reshape(p, p), lv_q)
        df_q = x_i[None, :] - pts_q

        if is_dl:
            ke, kq = eval_sl_dl_kernels(
                diff_e, n_e, kern, param
            )[1], eval_sl_dl_kernels(df_q, nrm_q, kern, param)[1]
            assert ke is not None and kq is not None
            if kern == "laplace":
                val[i] += np.sum(kq * aw_q * (dq - mu0)) - np.sum(
                    ke * w_e * (d_pan[e] - mu0)
                )
            else:
                kle, klq = eval_sl_dl_kernels(
                    diff_e, n_e, "laplace"
                )[1], eval_sl_dl_kernels(df_q, nrm_q, "laplace")[1]
                assert kle is not None and klq is not None
                val[i] += np.sum(aw_q * (kq * dq - klq * mu0)) - np.sum(
                    w_e * (ke * d_pan[e] - kle * mu0)
                )
            if return_gradient and grad_out is not None:
                gke, gkq = eval_sl_grad_and_dl_grad(
                    diff_e, n_e, kern, param
                )[1], eval_sl_grad_and_dl_grad(df_q, nrm_q, kern, param)[1]
                assert gke is not None and gkq is not None
                if kern == "laplace":
                    grad_out[i] += np.sum(
                        gkq * (aw_q * (dq - mu0))[:, None], axis=0
                    ) - np.sum(gke * (w_e * (d_pan[e] - mu0))[:, None], axis=0)
                else:
                    gkle, gklq = eval_sl_grad_and_dl_grad(
                        diff_e, n_e, "laplace"
                    )[1], eval_sl_grad_and_dl_grad(df_q, nrm_q, "laplace")[1]
                    assert gkle is not None and gklq is not None
                    grad_out[i] += (
                        np.sum(
                            aw_q[:, None] * (gkq * dq[:, None] - gklq * mu0), axis=0
                        )
                        - np.sum(
                            w_e[:, None] * (gke * d_pan[e][:, None] - gkle * mu0),
                            axis=0
                        )
                    )
        else:
            sle, slq = eval_sl_dl_kernels(
                diff_e, None, kern, param
            )[0], eval_sl_dl_kernels(df_q, None, kern, param)[0]
            val[i] += np.sum(slq * aw_q * dq) - np.sum(sle * w_e * d_pan[e])
            if return_gradient and grad_out is not None:
                ge, gq = eval_sl_grad_and_dl_grad(
                    diff_e, None, kern, param
                )[0], eval_sl_grad_and_dl_grad(df_q, None, kern, param)[0]
                grad_out[i] += np.sum(gq * (aw_q * dq)[:, None], axis=0) - np.sum(
                    ge * (w_e * d_pan[e])[:, None], axis=0
                )

    return (val, grad_out) if return_gradient else val


def _eval_double_layer_interior(
    mesh: SurfacePanelMesh, mu: np.ndarray, targets: np.ndarray, *,
    fmm_tol: float = 1.0e-11,
    close_ratio: float = 1.05, duffy_order: int = 16, kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    return_gradient: bool = False,
) -> Any:
    return _eval_layer_interior(
        mesh, mu, targets, layer="dl", fmm_tol=fmm_tol, close_ratio=close_ratio,
        duffy_order=duffy_order, kernel=kernel, k_or_kappa=k_or_kappa,
        return_gradient=return_gradient,
    )


def _eval_single_layer_interior(
    mesh: SurfacePanelMesh, sigma: np.ndarray, targets: np.ndarray, *,
    fmm_tol: float = 1.0e-11,
    close_ratio: float = 1.05, duffy_order: int = 16, kernel: str = "laplace",
    k_or_kappa: float = 0.0,
    return_gradient: bool = False,
) -> Any:
    return _eval_layer_interior(
        mesh, sigma, targets, layer="sl", fmm_tol=fmm_tol, close_ratio=close_ratio,
        duffy_order=duffy_order, kernel=kernel, k_or_kappa=k_or_kappa,
        return_gradient=return_gradient,
    )
