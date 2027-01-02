# SPDX-License-Identifier: MIT
"""Panel-based singular/near-singular surface BIE quadrature and solvers."""

from __future__ import annotations

import hashlib
import math
import warnings
from collections import OrderedDict
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.linalg.blas import get_blas_funcs
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.spatial import KDTree as cKDTree

from volumential.fmm._cutcell_core import basis as _cb, greens as _cg
from volumential.fmm._cutcell_core.geom_kernels import (
    build_self_panel_duffy_compiled,
    classify_near_bie_pairs_compiled,
    eval_dl_close_pairs_compiled,
    eval_near_bie_sinh_rows_compiled,
    eval_near_bie_upsample_rows_compiled,
)
from volumential.fmm._cutcell_core.geometry import (
    ParametricSurface3D,
    SurfacePanelMesh,
)
from volumential.fmm._cutcell_core.quadrature import (
    _canonical_self_panel_duffy_rule,
    _sinh_1d_split,
)
from volumential.fmm.classical_kernels_native import AdaptiveClassicalFMM


_SELF_PANEL_DUFFY_CACHE: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
_NEAR_PANEL_BIE_CACHE: OrderedDict[tuple[Any, ...], csr_matrix] = OrderedDict()
_DL_BIE_OP_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
_DL_EVAL_GEOM_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()
_MAX_BIE_CACHE_ENTRIES, _MAX_BIE_LU_BYTES, _MAX_BIE_LU_N = 8, 256_000_000, 4096


def clear_bie_operator_caches() -> None:
    """Clear all cached surface-panel BIE operators and evaluation plans."""
    for c in (
        _SELF_PANEL_DUFFY_CACHE, _NEAR_PANEL_BIE_CACHE,
        _DL_BIE_OP_CACHE, _DL_EVAL_GEOM_CACHE,
    ):
        c.clear()


def _cache_put(
    cache: OrderedDict[Any, Any], key: Any, val: Any,
    *, max_entries: int = _MAX_BIE_CACHE_ENTRIES,
) -> Any:
    cache[key] = val
    cache.move_to_end(key)
    while len(cache) > max_entries:
        cache.popitem(last=False)
    return val


def _mesh_flat(
    mesh: SurfacePanelMesh,
) -> tuple[int, int, int, np.ndarray, np.ndarray, np.ndarray]:
    n_tot, p = mesh.n_nodes, mesh.order
    return (
        n_tot, p, p * p, mesh.nodes.reshape(n_tot, 3),
        mesh.normals.reshape(n_tot, 3), mesh.weights.reshape(n_tot),
    )


def _targets_fingerprint(tgt: np.ndarray) -> str:
    a = _cb._f64(tgt)
    return hashlib.sha256(str(a.shape).encode() + b":" + a.tobytes()).hexdigest()


def _lu_apply_residual(
    lu_piv: tuple[np.ndarray, np.ndarray], sol: np.ndarray, rhs: np.ndarray
) -> np.ndarray:
    lu, piv = lu_piv
    if len(sol) == 0:
        return np.empty(0, dtype=lu.dtype)
    trmv = get_blas_funcs(("trmv",), dtype=lu.dtype)[0]
    z = trmv(
        lu, trmv(lu, np.asarray(sol, lu.dtype), lower=0, trans=0, diag=0),
        lower=1, trans=0, diag=1,
    )
    for i in range(len(piv) - 1, -1, -1):
        if (p := int(piv[i])) != i:
            z[i], z[p] = z[p], z[i]
    return z - np.asarray(rhs, dtype=lu.dtype)


def _lu_solve_res(lu_piv: Any, rhs: np.ndarray) -> tuple[np.ndarray, float]:
    s = lu_solve(lu_piv, rhs)
    return s, float(np.max(np.abs(_lu_apply_residual(lu_piv, s, rhs))))


def _eval_op_kernel(
    diff: np.ndarray, n_src: np.ndarray, n_tgt: np.ndarray | None,
    *, op: str, kernel: str, k_or_kappa: float,
) -> np.ndarray:
    if op == "dl":
        dl = _cg.eval_sl_dl_kernels(diff, n_src, kernel, k_or_kappa)[1]
        assert dl is not None
        return dl
    if op == "sl":
        return _cg.eval_sl_dl_kernels(diff, None, kernel, k_or_kappa)[0]
    if op == "adl":
        assert n_tgt is not None
        return np.sum(
            _cg.eval_sl_grad_and_dl_grad(diff, None, kernel, k_or_kappa)[0] * n_tgt,
            -1,
        )
    raise ValueError(f"unsupported BIE operator {op!r}")


def _lap_dl_sum(
    diff: np.ndarray, nrms: np.ndarray, wts: np.ndarray,
    *, zero_diag: bool = False, axis: int = -1,
) -> np.ndarray:
    dl = _cg.eval_sl_dl_kernels(diff, nrms, "laplace")[1]
    assert dl is not None
    if zero_diag:
        np.fill_diagonal(dl, 0.0)
    return np.sum(dl * wts, axis=axis)


def _panel_centers_and_radii(
    mesh: SurfacePanelMesh,
) -> tuple[np.ndarray, np.ndarray]:
    ctrs = mesh.nodes.mean(axis=1)
    return ctrs, np.sqrt(np.sum((mesh.nodes - ctrs[:, None]) ** 2, 2).max(1))


def _apply_self_near(
    self_c: np.ndarray, near_c: csr_matrix, vec: np.ndarray, n_pan: int, p2: int
) -> np.ndarray:
    sc = np.einsum("eij,ej->ei", self_c, vec.reshape(n_pan, p2)).ravel()
    return sc + near_c @ vec


def _project_from_node(
    mesh: SurfacePanelMesh, e: int, j_min: int, g_p: np.ndarray, x_t: np.ndarray
) -> tuple[float, float]:
    u0, u1, v0, v1 = (float(v) for v in mesh.boxes[e])
    iu, iv = divmod(j_min, mesh.order)
    us = 0.5 * (u0 + u1) + 0.5 * (u1 - u0) * float(g_p[iu])
    vs = 0.5 * (v0 + v1) + 0.5 * (v1 - v0) * float(g_p[iv])
    ch_a = np.array([int(mesh.charts[e])], np.int64)
    for _ in range(5):
        jl = mesh.surface.eval_jet(ch_a, np.array([us]), np.array([vs]))[0]
        rl, xu, xv = jl[0] - x_t, jl[1], jl[2]
        huu, huv, hvv = float(xu @ xu), float(xu @ xv), float(xv @ xv)
        if (det := huu * hvv - huv * huv) <= 1e-24:
            break
        gu, gv = float(rl @ xu), float(rl @ xv)
        un = float(np.clip(us - (hvv * gu - huv * gv) / det, u0, u1))
        vn = float(np.clip(vs - (huu * gv - huv * gu) / det, v0, v1))
        if abs(un - us) + abs(vn - vs) < 1e-13:
            return un, vn
        us, vs = un, vn
    return us, vs


def _build_self_panel_duffy_matrices(
    mesh: SurfacePanelMesh, *, duffy_order: int = 10, op: str = "dl",
    kernel: str = "laplace", k_or_kappa: float = 0.0,
) -> np.ndarray:
    kern, param, dtype = _cg.normalize_kernel_spec(kernel, k_or_kappa)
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
    if is_lap_dl and (
        cc := build_self_panel_duffy_compiled(mesh, xi_a, eta_a, ref_w, lu, lv)
    ) is not None:
        return _cache_put(_SELF_PANEL_DUFFY_CACHE, key, cc)
    n_q, corr, diag = xi_a.shape[1], np.zeros((n_pan, p2, p2), dtype), np.arange(p2)
    kw_op = {"op": op, "kernel": kern, "k_or_kappa": param}
    for e in range(n_pan):
        u0, u1, v0, v1 = (float(v) for v in mesh.boxes[e])
        hu, hv = 0.5 * (u1 - u0), 0.5 * (v1 - v0)
        um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        xe, ne, we = mesh.nodes[e], mesh.normals[e], mesh.weights[e]
        diff = xe[:, None] - xe[None]
        k_nv = _eval_op_kernel(diff, ne[None], ne[:, None], **kw_op)
        np.fill_diagonal(k_nv, 0.0)
        m_nv = k_nv * we[None]
        jet = mesh.surface.eval_jet(
            np.full(p2 * n_q, int(mesh.charts[e]), np.int64),
            (um + hu * xi_a).ravel(), (vm + hv * eta_a).ravel(),
        )
        nq, aq = mesh.surface.eval_normals_and_area(jet)
        df_q = xe[:, None] - jet[:, 0].reshape(p2, n_q, 3)
        nq3, aw_q = nq.reshape(p2, n_q, 3), aq.reshape(p2, n_q) * (hu * hv) * ref_w
        kw = _eval_op_kernel(df_q, nq3, ne[:, None], **kw_op) * aw_q
        m_df = ((lu * kw[:, :, None]).transpose(0, 2, 1) @ lv).reshape(p2, p2)
        if op == "dl":
            if kern == "laplace":
                m_nv[diag, diag] = -m_nv.sum(axis=1)
                m_df[diag, diag] -= kw.sum(axis=1)
            else:
                m_df[diag, diag] -= (
                    _lap_dl_sum(df_q, nq3, aw_q, axis=1)
                    - _lap_dl_sum(diff, ne[None], we[None], zero_diag=True, axis=1)
                )
        corr[e] = m_df - m_nv
    return _cache_put(_SELF_PANEL_DUFFY_CACHE, key, corr)


def _build_near_panel_bie_correction(
    mesh: SurfacePanelMesh, *, far_ratio: float = 0.65, sinh_ratio: float = 0.14,
    upsample_order: int = 26, sinh_order: int = 10, op: str = "dl",
    kernel: str = "laplace", k_or_kappa: float = 0.0,
) -> csr_matrix:
    kern, param, dtype = _cg.normalize_kernel_spec(kernel, k_or_kappa)
    is_lap_dl = op == "dl" and kern == "laplace"
    bk = (
        mesh.panel_fingerprint(), int(mesh.order), float(far_ratio),
        float(sinh_ratio), int(upsample_order), int(sinh_order),
    )
    key = bk if is_lap_dl else (*bk, op, kern, param)
    if (cached := _NEAR_PANEL_BIE_CACHE.get(key)) is not None:
        _NEAR_PANEL_BIE_CACHE.move_to_end(key)
        return cached
    n_tot, p, p2, pts, nrms_all, _ = _mesh_flat(mesh)
    ctrs, rads = _panel_centers_and_radii(mesh)
    pt_tree = cKDTree(pts)
    g_p, _ = _cb._cached_leggauss(p)
    g_up, w_up = _cb._cached_leggauss(upsample_order)
    gu_u, gv_u = np.meshgrid(g_up, g_up, indexing="ij")
    gu_f, gv_f, w2_f = gu_u.ravel(), gv_u.ravel(), np.outer(w_up, w_up).ravel()
    lu_1d = _cb._lagrange_matrix_1d(g_p, g_up)
    interp_up = (lu_1d[:, None, :, None] * lu_1d[None, :, None, :]).reshape(-1, p2)
    g_s, w_s = _cb._cached_leggauss(sinh_order)
    t_01, wt_01 = 0.5 * (g_s + 1.0), 0.5 * w_s
    kw_op = {"op": op, "kernel": kern, "k_or_kappa": param}

    cand_t, cand_p = [], []
    for e in range(mesh.n_panels):
        raw = pt_tree.query_ball_point(
            ctrs[e], float(rads[e]) + far_ratio * float(mesh.side_lengths[e])
        )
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
        ut, up_, st, sp_, sj = [], [], [], [], []
        for cp, pv in zip(cand_t, cand_p, strict=True):
            e, l_e = int(pv[0]), float(mesh.side_lengths[int(pv[0])])
            r2 = np.sum((pts[cp][:, None] - mesh.nodes[e][None]) ** 2, 2)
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
        up_t, up_p, sh_t, sh_p, sh_j = (
            np.concatenate(v) if v else e0 for v in (ut, up_, st, sp_, sj)
        )
    rows_i, cols_j, vals_v = [], [], []
    col_offs = np.arange(p2, dtype=np.int64)[None]

    def _add(tgts: np.ndarray, pans: np.ndarray, delta: np.ndarray, diag: Any):
        c_p, has_d = pans[:, None] * p2 + col_offs, diag is not None
        rows_i.append(np.repeat(tgts, p2 + int(has_d)))
        cols_j.append(
            np.concatenate([c_p, tgts[:, None]], 1).ravel() if has_d else c_p.ravel()
        )
        vals_v.append(
            np.concatenate([delta, diag[:, None]], 1).ravel()
            if has_d else delta.ravel()
        )

    if len(up_t):
        n_u2 = len(gu_f)
        ju, hu, hv = mesh.surface._eval_box_grid_jet(
            mesh.charts, mesh.boxes, gu_f, gv_f
        )
        nu_a, au_a = mesh.surface.eval_normals_and_area(ju)
        up_pts = ju[:, 0].reshape(mesh.n_panels, n_u2, 3)
        up_nrms = nu_a.reshape(mesh.n_panels, n_u2, 3)
        up_wts = au_a.reshape(mesh.n_panels, n_u2) * (hu * hv)[:, None] * w2_f[None]
        if is_lap_dl and (c_up := eval_near_bie_upsample_rows_compiled(
            mesh, up_t, up_p, pts, up_pts, up_nrms, up_wts, lu_1d, lu_1d
        )) is not None:
            _add(up_t, up_p, c_up[0], c_up[1])
        else:
            for e_i in (int(er) for er in np.unique(up_p)):
                iu = up_t[up_p == e_i]
                xt, nt = pts[iu], nrms_all[iu][:, None]
                df_u = xt[:, None] - up_pts[e_i][None]
                df_n = xt[:, None] - mesh.nodes[e_i][None]
                nu_e, wu_e = up_nrms[e_i][None], up_wts[e_i][None]
                nn_e, wn_e = mesh.normals[e_i][None], mesh.weights[e_i][None]
                delta = (
                    _eval_op_kernel(df_u, nu_e, nt, **kw_op) * wu_e
                ) @ interp_up - _eval_op_kernel(df_n, nn_e, nt, **kw_op) * wn_e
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
            d_a = np.zeros((len(sh_t), p2), dtype)
            dg_a = np.zeros(len(sh_t), dtype) if op == "dl" else None
            ov = np.arange(len(sh_t), dtype=np.int64)
        for k_ov in ov:
            e, ti, jm = int(sh_p[k_ov]), int(sh_t[k_ov]), int(sh_j[k_ov])
            xt, nt = pts[ti], nrms_all[ti]
            u_s, v_s = _project_from_node(mesh, e, jm, g_p, xt)
            df_n = xt[None] - mesh.nodes[e]
            k_nv = _eval_op_kernel(
                df_n, mesh.normals[e], nt[None], **kw_op
            ) * mesh.weights[e]
            quad = _separable_sinh_panel_quad(
                mesh.surface, int(mesh.charts[e]), mesh.boxes[e], u_s, v_s, xt,
                panel_order=p, sinh_order=sinh_order, sinh_div=3.0,
            )
            lap_ex = 0.0
            if quad is None:
                row_ex = np.zeros(p2, dtype)
            else:
                pq, nq, awq, luq, lvq = quad
                df_q = xt[None] - pq
                kwa = _eval_op_kernel(df_q, nq, nt[None], **kw_op) * awq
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


def _make_fmm(pts: np.ndarray, kern: str, param: float, fmm_tol: float) -> Any:
    return AdaptiveClassicalFMM(
        pts.T, tol=fmm_tol, normalization="green",
        **_cg.classical_fmm_kwargs(kern, param),
    )


def _get_or_build_dl_bie_op(
    mesh: SurfacePanelMesh, kern: str, param: float, dtype: Any,
    duffy_order: int, fmm_tol: float,
) -> tuple[Any, ...]:
    key = (mesh.panel_fingerprint(), kern, param, int(duffy_order), float(fmm_tol))
    if (cached := _DL_BIE_OP_CACHE.get(key)) is not None:
        _DL_BIE_OP_CACHE.move_to_end(key)
        return cached
    n_tot, _, p2, pts, nrms, wts = _mesh_flat(mesh)
    self_c = _build_self_panel_duffy_matrices(
        mesh, duffy_order=duffy_order, op="dl", kernel=kern, k_or_kappa=param
    )
    near_c = _build_near_panel_bie_correction(
        mesh, op="dl", kernel=kern, k_or_kappa=param
    )
    if (
        n_tot <= _MAX_BIE_LU_N
        and n_tot * n_tot * np.dtype(dtype).itemsize <= 160_000_000
    ):
        a_mat, k_one = np.empty((n_tot, n_tot), dtype), np.empty(n_tot)
        for i0 in range(0, n_tot, 512):
            i1 = min(i0 + 512, n_tot)
            df = pts[i0:i1, None] - pts[None]
            km = _eval_op_kernel(
                df, nrms[None], None, op="dl", kernel=kern, k_or_kappa=param
            )
            ri = np.arange(i1 - i0)
            km[ri, i0 + ri] = 0.0
            a_mat[i0:i1] = km * wts[None]
            if kern == "laplace":
                k_one[i0:i1] = np.sum(a_mat[i0:i1], axis=1)
            else:
                k_l = _cg.eval_sl_dl_kernels(df, nrms[None], "laplace")[1]
                assert k_l is not None
                k_l[ri, i0 + ri] = 0.0
                k_one[i0:i1] = np.sum(k_l * wts[None], axis=1)
        idx = np.arange(n_tot)
        a_mat[idx, idx] -= 1.0 + k_one
        for e in range(mesh.n_panels):
            s = slice(e * p2, (e + 1) * p2)
            a_mat[s, s] += self_c[e]
        if near_c.nnz:
            nc = near_c.tocoo()
            np.add.at(a_mat, (nc.row, nc.col), nc.data)
        lu_piv = lu_factor(a_mat, overwrite_a=True, check_finite=False)
        entry: tuple[Any, ...] = ("lu", lu_piv, int(lu_piv[0].nbytes))
    else:
        fmm = _make_fmm(pts, kern, param, fmm_tol)
        fl = fmm if kern == "laplace" else _make_fmm(pts, "laplace", 0.0, fmm_tol)
        k_one = fl.evaluate(dipoles=(nrms * wts[:, None]).T, pg=1).pot
        entry = ("fmm", fmm, k_one, self_c, near_c, 0)
    tot_b = sum(int(v[-1]) for v in _DL_BIE_OP_CACHE.values())
    while _DL_BIE_OP_CACHE and (
        len(_DL_BIE_OP_CACHE) >= _MAX_BIE_CACHE_ENTRIES
        or tot_b + int(entry[-1]) > _MAX_BIE_LU_BYTES
    ):
        tot_b -= int(_DL_BIE_OP_CACHE.popitem(last=False)[1][-1])
    _DL_BIE_OP_CACHE[key] = entry
    return entry


def _solve_surface_double_layer_bie(
    mesh: SurfacePanelMesh, g_rhs: np.ndarray, *, gmres_tol: float = 1.0e-11,
    fmm_tol: float = 1.0e-11, duffy_order: int = 10, maxiter: int = 80,
    kernel: str = "laplace", k_or_kappa: float = 0.0,
    return_residual: bool = False, check_identity_tol: float | None = None,
) -> Any:
    if check_identity_tol is not None:
        check_double_layer_identity(mesh, warn_tol=check_identity_tol)
    kern, param, dtype = _cg.normalize_kernel_spec(kernel, k_or_kappa)
    n_tot, _, p2, _, nrms, wts = _mesh_flat(mesh)
    g_vec = np.asarray(g_rhs, dtype).reshape(n_tot)
    op_e = _get_or_build_dl_bie_op(mesh, kern, param, dtype, duffy_order, fmm_tol)
    if op_e[0] == "lu":
        sol = lu_solve(op_e[1], g_vec, check_finite=False)
        if not return_residual:
            return sol, 1
        res = _lu_apply_residual(op_e[1], sol, g_vec)
        return sol, 1, float(
            np.linalg.norm(res) / max(float(np.linalg.norm(g_vec)), 1e-30)
        )
    _, fmm, k_one, self_c, near_c, _ = op_e
    iters = [0]

    def _mv(mu: np.ndarray) -> np.ndarray:
        iters[0] += 1
        raw = fmm.evaluate(dipoles=(nrms * (wts * mu)[:, None]).T, pg=1).pot
        return -mu + raw - mu * k_one + _apply_self_near(
            self_c, near_c, mu, mesh.n_panels, p2
        )

    sol, info = gmres(
        LinearOperator((n_tot, n_tot), matvec=_mv, dtype=dtype),  # type: ignore[call-arg]
        g_vec, x0=-g_vec, rtol=gmres_tol, atol=0.0, restart=40, maxiter=maxiter,
    )
    if not return_residual:
        return sol, iters[0]
    b_res = float(
        np.linalg.norm(_mv(sol) - g_vec) / max(float(np.linalg.norm(g_vec)), 1e-30)
    )
    if info != 0:
        warnings.warn(
            f"GMRES did not reach rtol={gmres_tol:.1e} "
            f"(info={info}, rel_res={b_res:.2e}).", UserWarning, stacklevel=2,
        )
    return sol, iters[0], b_res


def _solve_surface_slp_bie(
    mesh: SurfacePanelMesh, g_rhs: np.ndarray, *, bc_type: str = "neumann",
    bc_alpha: np.ndarray | None = None, bc_beta: np.ndarray | None = None,
    gmres_tol: float = 1.0e-11, fmm_tol: float = 1.0e-11, duffy_order: int = 10,
    maxiter: int = 120, kernel: str = "laplace", k_or_kappa: float = 0.0,
) -> tuple[np.ndarray, int]:
    kern, param, dtype = _cg.normalize_kernel_spec(kernel, k_or_kappa)
    n_tot, _, p2, pts, nrms, wts = _mesh_flat(mesh)
    g_vec = np.asarray(g_rhs, dtype).reshape(n_tot)
    use_dir = n_tot <= 2400
    diff = pts[:, None] - pts[None] if use_dir else None
    fmm = None if use_dir else _make_fmm(pts, kern, param, fmm_tol)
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
    ops: dict[str, tuple[np.ndarray, csr_matrix, np.ndarray | None]] = {}
    for nm, act in (("sl", need_sl), ("adl", need_adl)):
        if not act:
            continue
        dm = None
        if diff is not None:
            km = _eval_op_kernel(
                diff, nrms[None], nrms[:, None] if nm == "adl" else None,
                op=nm, kernel=kern, k_or_kappa=param,
            )
            np.fill_diagonal(km, 0.0)
            dm = km * wts[None]
        ops[nm] = (
            _build_self_panel_duffy_matrices(
                mesh, duffy_order=duffy_order, op=nm, kernel=kern, k_or_kappa=param
            ),
            _build_near_panel_bie_correction(
                mesh, op=nm, kernel=kern, k_or_kappa=param
            ),
            dm,
        )
    iters = [0]

    def _mv(sig: np.ndarray) -> np.ndarray:
        iters[0] += 1
        out = np.zeros(n_tot, dtype)
        fr = (
            None if use_dir
            else fmm.evaluate(charges=wts * sig, pg=2 if need_adl else 1)  # type: ignore[union-attr]
        )
        if need_sl:
            sc, nc, dm = ops["sl"]
            b_sl = (dm @ sig) if use_dir else fr.pot  # type: ignore[union-attr,operator]
            out += alpha * (b_sl + _apply_self_near(sc, nc, sig, mesh.n_panels, p2))
        if need_adl:
            sc, nc, dm = ops["adl"]
            b_ad = (dm @ sig) if use_dir else np.sum(fr.grad.T * nrms, 1)  # type: ignore[union-attr,operator]
            out += beta * (
                0.5 * sig + b_ad + _apply_self_near(sc, nc, sig, mesh.n_panels, p2)
            )
        return out + ((1.0 / area) * np.dot(wts, sig) if add_r1 else 0.0)

    sol, _ = gmres(
        LinearOperator((n_tot, n_tot), matvec=_mv, dtype=dtype),  # type: ignore[call-arg]
        g_vec, rtol=gmres_tol, atol=0.0, restart=50, maxiter=maxiter,
    )
    return sol, iters[0]


def _separable_sinh_panel_quad(
    surface: ParametricSurface3D, chart: int, box: np.ndarray, u_star: float,
    v_star: float, target_pt: np.ndarray, *, panel_order: int,
    sinh_order: int = 16, sinh_div: float = 2.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    u0, u1, v0, v1 = (float(v) for v in box)
    js = surface.eval_jet(
        np.array([chart], np.int64), np.array([u_star]), np.array([v_star])
    )[0]
    hd = float(np.linalg.norm(target_pt - js[0]))
    uv, uw = _sinh_1d_split(
        u0, u1, u_star, max(hd / max(float(np.linalg.norm(js[1])), 1e-12), 1e-12),
        n_per=sinh_order, sinh_div=sinh_div,
    )
    vv, vw = _sinh_1d_split(
        v0, v1, v_star, max(hd / max(float(np.linalg.norm(js[2])), 1e-12), 1e-12),
        n_per=sinh_order, sinh_div=sinh_div,
    )
    if len(uv) == 0 or len(vv) == 0:
        return None
    uu, vv_g = np.meshgrid(uv, vv, indexing="ij")
    u_a, v_a = uu.ravel(), vv_g.ravel()
    jet = surface.eval_jet(np.full(len(u_a), chart, np.int64), u_a, v_a)
    nrms, area = surface.eval_normals_and_area(jet)
    g_p, _ = _cb._cached_leggauss(panel_order)
    lu = _cb._lagrange_matrix_1d(g_p, 2.0 * (u_a - u0) / (u1 - u0) - 1.0)
    lv = _cb._lagrange_matrix_1d(g_p, 2.0 * (v_a - v0) / (v1 - v0) - 1.0)
    return jet[:, 0], nrms, area * np.outer(uw, vw).ravel(), lu, lv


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
    sel = np.unique(
        np.linspace(0, mesh.n_panels - 1, min(max(int(n_probes), 1), mesh.n_panels))
        .astype(np.int64)
    )
    u_m = 0.5 * (mesh.boxes[sel, 0] + mesh.boxes[sel, 1])
    v_m = 0.5 * (mesh.boxes[sel, 2] + mesh.boxes[sel, 3])
    jet = mesh.surface.eval_jet(mesh.charts[sel], u_m, v_m)
    n_c = mesh.surface.eval_normals_and_area(jet)[0]
    probes = (
        jet[:, 0] - (float(depth_factor) * mesh.side_lengths[sel])[:, None] * n_c
    )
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


def _locate_foot_panel_weights(
    mesh: SurfacePanelMesh, tgt: np.ndarray, g_p: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_tgt = len(tgt)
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
        eh = int(ce[
            int(np.flatnonzero(hit)[0]) if hit.any()
            else int(np.argmin(np.sum((ctrs[ce] - fr.foot[i]) ** 2, 1)))
        ])
        fp[i] = eh
        fu[i], fv[i] = mesh.surface.clip_params_to_box(
            float(c_u[i]), float(c_v[i]), mesh.boxes[eh]
        )
    fpb = mesh.boxes[fp]
    su = np.clip(2.0 * (fu - fpb[:, 0]) / (fpb[:, 1] - fpb[:, 0]) - 1.0, -1.0, 1.0)
    sv = np.clip(2.0 * (fv - fpb[:, 2]) / (fpb[:, 3] - fpb[:, 2]) - 1.0, -1.0, 1.0)
    return (
        fp, fu, fv,
        _cb._lagrange_matrix_1d(g_p, su), _cb._lagrange_matrix_1d(g_p, sv),
    )


def _locate_foot_panels(
    mesh: SurfacePanelMesh, tgt: np.ndarray, d_pan: np.ndarray, g_p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fp, fu, fv, lu_f, lv_f = _locate_foot_panel_weights(mesh, tgt, g_p)
    mu_f = np.einsum(
        "ia,iab,ib->i", lu_f, d_pan[fp].reshape(len(tgt), mesh.order, mesh.order),
        lv_f,
    )
    return fp, fu, fv, mu_f


def _close_contrib(
    diff: np.ndarray, nrm: np.ndarray, w: np.ndarray, d_v: np.ndarray, mu0: Any,
    *, is_dl: bool, kern: str, param: float, need_g: bool,
) -> tuple[Any, np.ndarray | None]:
    if is_dl:
        k_v, kl = _cg.eval_sl_dl_kernels(diff, nrm, kern, param)[1:3]
        assert k_v is not None and kl is not None
        val = np.sum(w * (k_v * d_v - kl * mu0))
        if not need_g:
            return val, None
        gk = _cg.eval_sl_grad_and_dl_grad(diff, nrm, kern, param)[1]
        gkl = gk if kern == "laplace" else _cg.eval_sl_grad_and_dl_grad(
            diff, nrm, "laplace"
        )[1]
        assert gk is not None and gkl is not None
        return val, np.sum(w[:, None] * (gk * d_v[:, None] - gkl * mu0), axis=0)
    val = np.sum(_cg.eval_sl_dl_kernels(diff, None, kern, param)[0] * w * d_v)
    if not need_g:
        return val, None
    g = _cg.eval_sl_grad_and_dl_grad(diff, None, kern, param)[0]
    return val, np.sum(g * (w * d_v)[:, None], axis=0)


def _eval_layer_interior(
    mesh: SurfacePanelMesh, density: np.ndarray, targets: np.ndarray, *,
    layer: str, fmm_tol: float = 1.0e-11, close_ratio: float = 1.05,
    duffy_order: int = 16, kernel: str = "laplace", k_or_kappa: float = 0.0,
    return_gradient: bool = False, _subtract_identity: bool = True,
    _seed_panels: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> Any:
    kern, param, dtype = _cg.normalize_kernel_spec(kernel, k_or_kappa)
    tgt = np.atleast_2d(np.asarray(targets, float))
    if (n_tgt := len(tgt)) == 0:
        z = np.zeros(0, dtype)
        return (z, np.zeros((0, 3), dtype)) if return_gradient else z
    n_tot, p, p2, pts, nrms, wts = _mesh_flat(mesh)
    is_dl, d_vec = layer == "dl", np.asarray(density, dtype).reshape(n_tot)
    d_pan, pg_m = d_vec.reshape(mesh.n_panels, p2), (2 if return_gradient else 1)
    g_p, _ = _cb._cached_leggauss(p)
    fp = np.full(n_tgt, -1, np.int64)
    fu, fv, mu_f = np.zeros(n_tgt), np.zeros(n_tgt), np.zeros(n_tgt, dtype)
    gkey = (
        mesh.panel_fingerprint(), _targets_fingerprint(tgt), float(close_ratio),
        float(fmm_tol), bool(is_dl and _subtract_identity), bool(return_gradient),
    )
    if _seed_panels is None and (gc := _DL_EVAL_GEOM_CACHE.get(gkey)) is not None:
        _DL_EVAL_GEOM_CACHE.move_to_end(gkey)
        fp, fu, fv, lu_f, lv_f, d_1, gd_1, pair_t, pair_p = gc
    else:
        lu_f = lv_f = d_1 = gd_1 = None
        if is_dl and _subtract_identity:
            fp, fu, fv, lu_f, lv_f = _locate_foot_panel_weights(mesh, tgt, g_p)
            d_1, gd_1 = _cg.eval_global_point_or_dipole(
                pts, tgt, dipoles=(nrms * wts[:, None]).T,
                kernel="laplace", pg=pg_m, fmm_tol=fmm_tol, cache_fmm=True,
            )
        pair_t, pair_p = (
            _find_close_target_panel_pairs(mesh, tgt, close_ratio)
            if close_ratio > 0.0 else (np.zeros(0, np.int64), np.zeros(0, np.int64))
        )
        if _seed_panels is None:
            _cache_put(
                _DL_EVAL_GEOM_CACHE, gkey,
                (fp, fu, fv, lu_f, lv_f, d_1, gd_1, pair_t, pair_p),
            )
    if is_dl:
        d_mu, gd_mu = _cg.eval_global_point_or_dipole(
            pts, tgt, dipoles=(nrms * (wts * d_vec)[:, None]).T,
            kernel=kern, k_or_kappa=param, pg=pg_m, fmm_tol=fmm_tol, cache_fmm=True,
        )
        if _subtract_identity:
            assert lu_f is not None and lv_f is not None and d_1 is not None
            mu_f = np.einsum(
                "ia,iab,ib->i", lu_f, d_pan[fp].reshape(n_tgt, p, p), lv_f
            )
            val = np.asarray(-mu_f + (d_mu - mu_f * d_1), dtype)
            grad_out = (
                np.asarray(gd_mu - mu_f[:, None] * gd_1, dtype)
                if (return_gradient and gd_mu is not None and gd_1 is not None)
                else None
            )
        else:
            if _seed_panels is not None:
                fp, fu, fv = _seed_panels
            val, grad_out = np.asarray(d_mu, dtype).copy(), None
    else:
        pot, g_raw = _cg.eval_global_point_or_dipole(
            pts, tgt, charges=wts * d_vec, kernel=kern, k_or_kappa=param,
            pg=pg_m, fmm_tol=fmm_tol, cache_fmm=True,
        )
        val = np.asarray(pot, dtype).copy()
        grad_out = (
            np.asarray(g_raw, dtype).copy()
            if (return_gradient and g_raw is not None) else None
        )
    if close_ratio <= 0.0 or len(pair_t) == 0:
        return (val, grad_out) if return_gradient else val
    g_s, w_s = _cb._cached_leggauss(duffy_order)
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
        diff_e = xi[None] - mesh.nodes[e]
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
            xi[None] - pq, nq, awq, dq, mu0,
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
