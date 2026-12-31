# SPDX-License-Identifier: MIT
"""Level operator application for OctreeBIEMultigrid (2D/3D, real/complex)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from volumential.fmm._omg_bie_kernels import (
    native_c_omg_bie_kernel as _get_mg_loopty_kernel,
    set_omg_omp_threads as _set_mg_omp_threads,
)
from volumential.fmm.octree_bie_multigrid.kernels import (
    eval_multigrid_vec_dl_tensor,
    eval_multigrid_vec_sl_kernel,
)
from volumential.fmm.octree_bie_multigrid.types import OrthonormalBoxLevel


def _run_bsr_matvec_k_c(
    bsr_tuple: tuple[Any, Any, np.ndarray],
    x_ch: np.ndarray,
    y_ch: np.ndarray,
    *,
    parallel: bool,
    add_to_y: bool,
) -> None:
    """Invoke compiled Loopty ``bsr_matvec_k`` on real or complex channels."""
    _get_mg_loopty_kernel(
        "bsr_matvec_k", x_ch.dtype.str, parallel=parallel, add_to_y=add_to_y
    )(
        bsr_col=bsr_tuple[0], bsr_blk=bsr_tuple[1], bsr_data=bsr_tuple[2],
        x_ch=x_ch, y_ch=y_ch,
    )


def _apply_box_l1_l12_c(
    self: Any, lev: int, u_box_c: np.ndarray, y_box_c: np.ndarray
) -> None:
    """Invoke compiled Loopty ``box_l1`` or ``box_l12`` (real or complex)."""
    l1_col_r, l1_blk_r, l1_dt, l2_col_r, l2_blk_r, l2_dt = self._level_bsr_c[lev]
    n_th = int(self.config.n_threads)
    _set_mg_omp_threads(n_th)
    par_b = n_th != 1 and int(u_box_c.shape[0]) >= 32
    dt_str = u_box_c.dtype.str
    if l2_col_r is not None and l2_blk_r is not None and l2_dt is not None:
        _get_mg_loopty_kernel("box_l12", dt_str, parallel=par_b)(
            l1_col=l1_col_r, l1_blk=l1_blk_r, l1_data=l1_dt,
            l2_col=l2_col_r, l2_blk=l2_blk_r, l2_data=l2_dt,
            u_box=u_box_c, y_box=y_box_c,
        )
    else:
        _get_mg_loopty_kernel("box_l1", dt_str, parallel=par_b)(
            l1_col=l1_col_r, l1_blk=l1_blk_r, l1_data=l1_dt,
            u_box=u_box_c, y_box=y_box_c,
        )


def apply_skel_far_curl_c(
    self: Any, lev: int, u_box_c: np.ndarray, y_box_c: np.ndarray
) -> None:
    """Accumulate multi-level hypersingular curl far-field via Loopty kernels."""
    n_levs, l_base, dim, n_th = len(self.levels), self.levels[
        lev], self.spec.dim, int(self.config.n_threads)
    _set_mg_omp_threads(n_th)
    cm_c = self._level_skel_c[lev][0]
    assert cm_c is not None
    k_m2s = _get_mg_loopty_kernel("modal_to_skel", "<f8",
        parallel=(n_th != 1 and l_base.n_boxes >= 64))
    q_cur = np.empty((dim, l_base.n_boxes, l_base.s_pad), dtype=np.float64)
    for a in range(dim):
        k_m2s(m_arr=cm_c[a], u_box=u_box_c, q_skel=q_cur[a])
    up_q = [q_cur]
    for k in range(lev, n_levs - 1):
        lp, sr_c = self.levels[k + 1], self._level_skel_c[k + 1][1]
        assert sr_c is not None
        q_nxt = np.empty((dim, lp.n_boxes, lp.s_pad), dtype=np.float64)
        _run_bsr_matvec_k_c(sr_c, q_cur, q_nxt,
            parallel=(n_th != 1 and lp.n_boxes >= 32), add_to_y=False)
        q_cur = q_nxt
        up_q.append(q_cur)

    top, sl_top = self.levels[n_levs - 1], self._level_skel_c[n_levs - 1][3]
    loc_f = np.zeros((dim, top.n_boxes, top.s_pad), dtype=np.float64)
    if sl_top is not None:
        _run_bsr_matvec_k_c(sl_top, up_q[-1], loc_f,
            parallel=(n_th != 1 and top.n_boxes >= 32), add_to_y=False)
    for k in range(n_levs - 2, lev, -1):
        lk, sp_c = self.levels[k], self._level_skel_c[k + 1][2]
        assert sp_c is not None
        loc_nxt = np.empty((dim, lk.n_boxes, lk.s_pad), dtype=np.float64)
        par_k = n_th != 1 and lk.n_boxes >= 32
        _run_bsr_matvec_k_c(sp_c, loc_f, loc_nxt, parallel=par_k, add_to_y=False)
        if self._level_skel_c[k][3] is not None:
            _run_bsr_matvec_k_c(self._level_skel_c[k][3], up_q[k - lev], loc_nxt,
                parallel=par_k, add_to_y=True)
        loc_f = loc_nxt

    sp0 = self._level_skel_c[lev + 1][2]
    assert sp0 is not None
    loc_base = np.empty((dim, l_base.n_boxes, l_base.s_pad), dtype=np.float64)
    _run_bsr_matvec_k_c(sp0, loc_f, loc_base,
        parallel=(n_th != 1 and l_base.n_boxes >= 32), add_to_y=False)
    k_s2m = _get_mg_loopty_kernel("skel_to_modal_add", "<f8",
        parallel=(n_th != 1 and l_base.n_boxes >= 64))
    for a in range(dim):
        k_s2m(m_arr=cm_c[a], loc_skel=loc_base[a], scale=1.0, y_box=y_box_c)


def apply_rank1_far_add(self: Any, lev: int, u_lev: np.ndarray,
    y_box: np.ndarray) -> np.ndarray:
    """Add coarser-level rank-1 stabilization far-field term to ``y_box``."""
    l_base = self.levels[lev]
    if l_base.rank1_v is None or abs(self._rank1_stab_alpha) == 0.0:
        return y_box
    n_levs, dt_u = len(self.levels), u_lev.dtype
    s_cur = np.einsum("bkr,br->bk", l_base.rank1_v, u_lev)
    up_s = [s_cur]
    for k in range(lev, n_levs - 1):
        p_of = self.tree.levels[k].parent_of
        assert p_of is not None
        s_nxt = np.zeros((self.levels[k + 1].n_boxes, s_cur.shape[1]), dtype=dt_u)
        np.add.at(s_nxt, p_of, s_cur)
        s_cur = s_nxt
        up_s.append(s_cur)
    top = self.levels[n_levs - 1]
    loc_r1 = np.asarray(
        self._rank1_stab_alpha * (top.list2_adj_csr @ up_s[-1])
        if top.list2_adj_csr is not None
        else np.zeros_like(up_s[-1]),
        dtype=dt_u,
    )
    for k in range(n_levs - 2, lev, -1):
        p_of, lk = self.tree.levels[k].parent_of, self.levels[k]
        assert p_of is not None
        loc_r1 = (
            loc_r1[p_of]
            + np.asarray(self._rank1_stab_alpha * (lk.list2_adj_csr @ up_s[k - lev]),
            dtype=dt_u)
            if lk.list2_adj_csr is not None
            else loc_r1[p_of]
        )
    p_of0 = self.tree.levels[lev].parent_of
    assert p_of0 is not None
    y_box += np.einsum("bkr,bk->br", l_base.rank1_v, loc_r1[p_of0])
    return y_box


def apply_vec_list2_matrix_free(
    self: Any, lv: OrthonormalBoxLevel, u_lev: np.ndarray
) -> np.ndarray:
    """Apply 2D/3D vector List-2 interaction matrix-free via box skeletons."""
    if np.iscomplexobj(u_lev):
        return apply_vec_list2_matrix_free(
            self, lv, np.real(u_lev)
        ) + 1j * apply_vec_list2_matrix_free(self, lv, np.imag(u_lev))
    n_b, r_pad, s_pad, d = lv.n_boxes, lv.r_pad, lv.s_pad, self.spec.dim
    out = np.zeros((n_b, r_pad), dtype=np.float64)
    n_pairs = int(lv.list2_tgt.size)
    if n_pairs == 0:
        return out
    g_val, b_val = float(self.gamma.real), float(self.beta.real)
    use_sl, use_dl = abs(g_val) > 0.0, abs(b_val) > 0.0
    use_vec_m = lv.vec_mono_m is not None and lv.vec_mono_src_m is not None
    u_f = np.asarray(u_lev, dtype=np.float64)

    q_sl: np.ndarray | None = None
    if use_sl:
        if use_vec_m:
            assert lv.vec_mono_src_m is not None
            q_sl = np.einsum("bcrs,br->bcs", lv.vec_mono_src_m, u_f, optimize=True)
        else:
            assert lv.monopole_src_m is not None
            r_sc = int(lv.monopole_src_m.shape[1])
            q_sl = np.einsum(
                "brs,brc->bcs", lv.monopole_src_m,
                u_f[:, : d * r_sc].reshape(n_b, r_sc, d), optimize=True
            )
    q_dl: np.ndarray | None = None
    if use_dl:
        r_sc = int(lv.dipole_m.shape[2])
        q_dl = np.einsum(
            "bars,brc->bcas", lv.dipole_m, u_f[:, : d * r_sc].reshape(n_b, r_sc, d),
            optimize=True
        )

    loc_skel = np.zeros((n_b, d, s_pad), dtype=np.float64)
    l2_rows = self._vec_mf_l2_rows.get(lv.level)
    if l2_rows is not None and self.config.use_compiled_c:
        n_th = int(self.config.n_threads)
        _set_mg_omp_threads(n_th)
        par_v, sc_c = n_th != 1 and n_b >= 16, np.ascontiguousarray(lv.skel_coords,
            dtype=np.float64)
        if self.spec.family == "stokes":
            c_sl = g_val / ((4.0 if d == 2 else 8.0) * math.pi
                * float(self.spec.viscosity))
            kap, c_om2 = 1.0, 0.0
            c_d3 = b_val * ((1.0 / math.pi) if d == 2 else (3.0 / (4.0 * math.pi)))
        else:
            mu_e, nu_e = float(self.spec.shear_modulus), float(
                self.spec.poisson_ratio)
            om, om2 = 1.0 - nu_e, 1.0 - 2.0 * nu_e
            c_sl = g_val / ((8.0 if d == 2 else 16.0) * math.pi * mu_e * om)
            kap = 3.0 - 4.0 * nu_e
            c_d3 = b_val * ((1.0 / (2.0 * math.pi * om)) if d == 2
                else (3.0 / (8.0 * math.pi * om)))
            c_om2 = b_val * (om2 / ((4.0 if d == 2 else 8.0) * math.pi * om))
        if use_sl and q_sl is not None:
            _get_mg_loopty_kernel("vec_list2_sl", "<f8", parallel=par_v, dim=d)(
                l2_src=l2_rows, skel_coords=sc_c,
                q_sl=np.ascontiguousarray(q_sl, dtype=np.float64),
                c_sl=float(c_sl), kap=float(kap), loc_skel=loc_skel,
            )
        if use_dl and q_dl is not None:
            _get_mg_loopty_kernel("vec_list2_dl", "<f8", parallel=par_v, dim=d)(
                l2_src=l2_rows, skel_coords=sc_c,
                q_dl=np.ascontiguousarray(q_dl, dtype=np.float64),
                c_d3=float(c_d3), c_om2=float(c_om2), loc_skel=loc_skel,
            )
    else:
        for c0 in range(0, n_pairs, 256):
            c1 = min(n_pairs, c0 + 256)
            ti, si = lv.list2_tgt[c0:c1], lv.list2_src[c0:c1]
            xt, ys = lv.skel_coords[ti], lv.skel_coords[si]
            loc_c = np.zeros((c1 - c0, d, s_pad), dtype=np.float64)
            if use_sl and q_sl is not None:
                loc_c += g_val * np.einsum(
                    "ptqij,pjq->pit",
                    eval_multigrid_vec_sl_kernel(xt, ys, self.spec), q_sl[si],
                    optimize=True
                )
            if use_dl and q_dl is not None:
                loc_c += b_val * np.einsum(
                    "ptqija,pjaq->pit",
                    eval_multigrid_vec_dl_tensor(xt, ys, self.spec), q_dl[si],
                    optimize=True
                )
            np.add.at(loc_skel, ti, loc_c)

    if use_vec_m and use_sl and not use_dl:
        assert lv.vec_mono_m is not None
        out = np.einsum("bcrs,bcs->br", lv.vec_mono_m, loc_skel, optimize=True)
    else:
        r_sc = int(lv.monopole_m.shape[1])
        out[:, : d * r_sc] = np.einsum(
            "brs,bcs->brc", lv.monopole_m, loc_skel, optimize=True
        ).reshape(n_b, d * r_sc)

    if lv.rank1_v is not None and lv.list2_adj_csr is not None and abs(
        self._rank1_stab_alpha) > 0.0:
        q_r1 = np.einsum("bkr,br->bk", lv.rank1_v, u_f, optimize=True)
        out += self._rank1_stab_alpha * np.einsum(
            "bkr,bk->br", lv.rank1_v, lv.list2_adj_csr @ q_r1, optimize=True
        )
    return out


def apply_level_operator(self: Any, lev: int, u_lev: np.ndarray) -> np.ndarray:
    """Apply the exact hierarchical :math:`O(N_\\ell)` operator :math:`A_\\ell`."""
    n_levs, l_base = len(self.levels), self.levels[lev]
    dt_u = np.dtype(np.complex128 if (self.is_complex or np.iscomplexobj(u_lev))
        else np.float64)
    can_c = (
        self._c_lib is not None
        and lev < len(self._level_bsr_c)
        and l_base.list1_bsr.nnz > 0
        and (dt_u == self.dtype)
    )

    if self._use_skel_far:
        if l_base.exact_dense_op is not None:
            out_e = np.zeros_like(u_lev)
            act = np.concatenate([u_lev[b,
                : int(l_base.ranks[b])] for b in range(l_base.n_boxes)])
            y_act = l_base.exact_dense_op @ act
            for b in range(l_base.n_boxes):
                rb = int(l_base.ranks[b])
                if rb > 0:
                    s0 = int(l_base.dof_starts[b])
                    out_e[b, :rb] = y_act[s0 : s0 + rb]
            return out_e
        if can_c:
            out = np.empty((l_base.n_boxes, l_base.r_pad), dtype=dt_u)
            _apply_box_l1_l12_c(self, lev, np.ascontiguousarray(u_lev, dtype=dt_u),
                out)
            if l_base.matrix_free_vec_l2:
                out = out + self._apply_vec_list2_matrix_free(l_base, u_lev)
        else:
            out = (l_base.list1_bsr @ u_lev.ravel()).reshape(l_base.n_boxes,
                l_base.r_pad)
            out = out + (
                self._apply_vec_list2_matrix_free(l_base, u_lev)
                if l_base.matrix_free_vec_l2
                else (l_base.list2_bsr @ u_lev.ravel()).reshape(l_base.n_boxes,
                l_base.r_pad)
            )
        if lev == n_levs - 1 or not self._has_far_list2[lev]:
            return out
        dim = self.spec.dim

        def _up_skel(q0: np.ndarray) -> list[np.ndarray]:
            up_q, qc = [q0], q0
            for k in range(lev, n_levs - 1):
                sr = self.levels[k + 1].skel_restrict_bsr
                assert sr is not None
                qc = np.asarray(sr @ qc, dtype=dt_u)
                up_q.append(qc)
            return up_q

        def _down_skel(get_m2l: Callable[[int], np.ndarray]) -> np.ndarray:
            loc_f = get_m2l(n_levs - 1)
            for k in range(n_levs - 2, lev, -1):
                sp = self.levels[k + 1].skel_prolong_bsr
                assert sp is not None
                loc_f = np.asarray(sp @ loc_f, dtype=dt_u) + get_m2l(k)
            sp0 = self.levels[lev + 1].skel_prolong_bsr
            assert sp0 is not None
            return np.asarray(sp0 @ loc_f, dtype=dt_u).reshape(l_base.n_boxes,
                l_base.s_pad)

        def _run_skel_ch(
            q0: np.ndarray,
            m2l_fn: Callable[[OrthonormalBoxLevel, np.ndarray], np.ndarray]
        ) -> np.ndarray:
            up_q = _up_skel(q0)
            return _down_skel(lambda k: m2l_fn(self.levels[k], up_q[k - lev]))

        if l_base.curl_m is not None:
            if can_c and not self.is_complex and lev < len(self._level_skel_c):
                self._apply_skel_far_curl_c(lev,
                    np.ascontiguousarray(u_lev, dtype=np.float64), out)
            else:
                for a in range(dim):
                    q_a = np.einsum("brs,br->bs", l_base.curl_m[:, a, :, :],
                        u_lev).ravel()
                    loc_a = _run_skel_ch(
                        q_a,
                        lambda lv_k, qv: (
                            np.asarray(lv_k.list2_skel_sl_bsr @ qv, dtype=dt_u)
                            if lv_k.list2_skel_sl_bsr is not None
                            else np.zeros_like(qv)
                        ),
                    )
                    out = out + np.einsum("brs,bs->br", l_base.curl_m[:, a, :, :],
                        loc_a)

        nc = self.n_components
        if (
            nc > 1
            and abs(self.gamma) > 0.0
            and l_base.vec_mono_m is not None
            and l_base.vec_mono_src_m is not None
        ):
            up_q_v = [
                _up_skel(np.einsum("brs,br->bs", l_base.vec_mono_src_m[:, cj, :, :],
                u_lev).ravel())
                for cj in range(nc)
            ]
            for ci in range(nc):
                def _vec_m2l(k: int, _ci: int = ci) -> np.ndarray:
                    lk = self.levels[k]
                    acc = np.zeros_like(up_q_v[0][k - lev])
                    if lk.list2_skel_vec_sl_bsr is not None:
                        for cj in range(nc):
                            acc = acc + np.asarray(
                                lk.list2_skel_vec_sl_bsr[_ci][cj] @ up_q_v[cj][k
                                - lev], dtype=dt_u
                            )
                    return acc
                out = out + float(self.gamma.real) * np.einsum(
                    "brs,bs->br", l_base.vec_mono_m[:, ci, :, :],
                    _down_skel(_vec_m2l)
                )
        elif abs(self.gamma) > 0.0 and l_base.monopole_src_m is not None:
            g_val: Any = self.gamma if np.issubdtype(dt_u,
                np.complexfloating) else float(self.gamma.real)
            loc_m = _run_skel_ch(
                np.einsum("brs,br->bs", l_base.monopole_src_m, u_lev).ravel(),
                lambda lv_k, qv: (
                    np.asarray(lv_k.list2_skel_sl_bsr @ qv, dtype=dt_u)
                    if lv_k.list2_skel_sl_bsr is not None
                    else np.zeros_like(qv)
                ),
            )
            out = out + g_val * np.einsum("brs,bs->br", l_base.monopole_m, loc_m)

        if abs(self.beta) > 0.0:
            b_val: Any = self.beta if np.issubdtype(dt_u,
                np.complexfloating) else float(self.beta.real)
            loc_dl = np.zeros((l_base.n_boxes, l_base.s_pad), dtype=dt_u)
            for a in range(dim):
                loc_dl = loc_dl + _run_skel_ch(
                    np.einsum("brs,br->bs", l_base.dipole_m[:, a, :, :],
                    u_lev).ravel(),
                    lambda lv_k, qv, _a=a: (
                        np.asarray(lv_k.list2_skel_dl_bsr[_a] @ qv, dtype=dt_u)
                        if lv_k.list2_skel_dl_bsr is not None
                        else np.zeros_like(qv)
                    ),
                )
            out = out + b_val * np.einsum("brs,bs->br", l_base.monopole_m, loc_dl)

        if l_base.rank1_v is not None and abs(self._rank1_stab_alpha) > 0.0:
            out = self._apply_rank1_far_add(lev, u_lev, out)
        return out

    # Standard L2-orthonormal M2M -> M2L -> L2L + List-1 (compiled C99 on
    # real+complex)
    up, cur = [u_lev], u_lev
    for k in range(lev, n_levs - 1):
        cur = self._restrict_coarse(k, cur)
        up.append(cur)

    def _l2_at(k_lv: int, x_lv: np.ndarray) -> np.ndarray:
        lk = self.levels[k_lv]
        return (
            self._apply_vec_list2_matrix_free(lk, x_lv)
            if lk.matrix_free_vec_l2
            else (lk.list2_bsr @ x_lv.ravel()).reshape(lk.n_boxes, lk.r_pad)
        )

    if lev == n_levs - 1 and can_c:
        out_top = np.empty((l_base.n_boxes, l_base.r_pad), dtype=dt_u)
        _apply_box_l1_l12_c(self, lev, np.ascontiguousarray(u_lev, dtype=dt_u),
            out_top)
        return out_top

    loc = _l2_at(n_levs - 1, up[-1])
    for k in range(n_levs - 2, lev, -1):
        loc = self._prolongate_coarse(k, loc) + _l2_at(k, up[k - lev])
    if lev < n_levs - 1:
        loc = self._prolongate_coarse(lev, loc)

    if can_c and not l_base.matrix_free_vec_l2:
        l12_out = np.empty((l_base.n_boxes, l_base.r_pad), dtype=dt_u)
        _apply_box_l1_l12_c(self, lev, np.ascontiguousarray(u_lev, dtype=dt_u),
            l12_out)
        return l12_out + loc
    near = (l_base.list1_bsr @ u_lev.ravel()).reshape(l_base.n_boxes, l_base.r_pad)
    if lev == n_levs - 1:
        return near + loc
    return near + _l2_at(lev, u_lev) + loc


def apply_hat_level_operator(self: Any, lev: int, u_vert: np.ndarray) -> np.ndarray:
    """Apply the exact :math:`O(N_\\ell)` conforming trilinear-hat operator."""
    hl, lv, u_arr = self.hat_levels[lev], self.levels[lev], np.asarray(u_vert)
    dt_u = np.dtype(np.complex128 if (self.is_complex or np.iscomplexobj(u_arr))
        else np.float64)
    can_c_far = bool(
        (not self._has_far_list2[lev])
        or (
            self._use_skel_far
            and lv.curl_m is not None
            and not self.is_complex
            and abs(self.gamma) == 0.0
            and abs(self.beta) == 0.0
            and lev < len(self._level_skel_c)
        )
    )
    if (
        self._c_lib is not None
        and dt_u == self.dtype
        and lv.exact_dense_op is None
        and lev < len(self._level_bsr_c)
        and lev < len(self._hat_loopty)
        and can_c_far
        and lv.list1_bsr.nnz > 0
    ):
        safe_vid, valid_mask, v2b_rows = self._hat_loopty[lev]
        u_c = np.ascontiguousarray(u_arr, dtype=dt_u)
        u_box_c = np.empty((hl.n_boxes, lv.r_pad), dtype=dt_u)
        y_box_c = np.empty((hl.n_boxes, lv.r_pad), dtype=dt_u)
        y_vert_c = np.empty(hl.n_verts, dtype=dt_u)
        n_th, dt_str = int(self.config.n_threads), dt_u.str
        _set_mg_omp_threads(n_th)
        _get_mg_loopty_kernel("hat_gather", dt_str,
            parallel=(n_th != 1 and hl.n_boxes >= 64))(
            safe_vid=safe_vid, valid_mask=valid_mask, u_vert=u_c, u_box=u_box_c
        )
        _apply_box_l1_l12_c(self, lev, u_box_c, y_box_c)
        if self._has_far_list2[lev] and lev < len(self.levels) - 1:
            self._apply_skel_far_curl_c(lev, u_box_c, y_box_c)
            if lv.rank1_v is not None and abs(self._rank1_stab_alpha) > 0.0:
                y_box_c = self._apply_rank1_far_add(lev, u_box_c, y_box_c)
        _get_mg_loopty_kernel("hat_scatter_add_csr", dt_str,
            parallel=(n_th != 1 and hl.n_verts >= 256))(
            v2b_idx=v2b_rows, y_box_flat=y_box_c.ravel(), y_vert=y_vert_c
        )
        return y_vert_c
    u_box = np.asarray(hl.e_mat @ u_arr).reshape(hl.n_boxes, lv.r_pad)
    y_box = self.apply_level_operator(lev, u_box)
    return np.asarray(hl.e_mat_t @ y_box.ravel(), dtype=y_box.dtype)
