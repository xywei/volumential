# SPDX-License-Identifier: MIT
"""Level operator application routines for OctreeBIEMultigrid."""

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


def apply_skel_far_curl_c(
    self: Any, lev: int, u_box_c: np.ndarray, y_box_c: np.ndarray
) -> None:
    """Accumulate multi-level hypersingular curl far-field via Loopty kernels.

    Batches all ``dim`` curl channels together in
    :func:`~volumential.fmm._omg_bie_kernels.mg_apply_bsr_matvec_k_kernel`
    so every List-2 skeleton block is read from DRAM once instead of ``dim``
    times.
    """
    n_levs = len(self.levels)
    l_base = self.levels[lev]
    dim = self.spec.dim
    n_th = int(self.config.n_threads)
    _set_mg_omp_threads(n_th)
    cm_c = self._level_skel_c[lev][0]
    assert cm_c is not None
    k_m2s = _get_mg_loopty_kernel(
        "modal_to_skel",
        "<f8",
        parallel=(n_th != 1 and l_base.n_boxes >= 64),
    )
    q_cur = np.empty((dim, l_base.n_boxes, l_base.s_pad), dtype=np.float64)
    for a in range(dim):
        k_m2s(m_arr=cm_c[a], u_box=u_box_c, q_skel=q_cur[a])
    up_q: list[np.ndarray] = [q_cur]
    for k in range(lev, n_levs - 1):
        lp = self.levels[k + 1]
        sr_c = self._level_skel_c[k + 1][1]
        assert sr_c is not None
        q_nxt = np.empty((dim, lp.n_boxes, lp.s_pad), dtype=np.float64)
        k_bsr0 = _get_mg_loopty_kernel(
            "bsr_matvec_k",
            "<f8",
            parallel=(n_th != 1 and lp.n_boxes >= 32),
            add_to_y=False,
        )
        k_bsr0(
            bsr_col=sr_c[0],
            bsr_blk=sr_c[1],
            bsr_data=sr_c[2],
            x_ch=q_cur,
            y_ch=q_nxt,
        )
        q_cur = q_nxt
        up_q.append(q_cur)

    top = self.levels[n_levs - 1]
    sl_top = self._level_skel_c[n_levs - 1][3]
    loc_f = np.zeros((dim, top.n_boxes, top.s_pad), dtype=np.float64)
    if sl_top is not None:
        k_top = _get_mg_loopty_kernel(
            "bsr_matvec_k",
            "<f8",
            parallel=(n_th != 1 and top.n_boxes >= 32),
            add_to_y=False,
        )
        k_top(
            bsr_col=sl_top[0],
            bsr_blk=sl_top[1],
            bsr_data=sl_top[2],
            x_ch=up_q[-1],
            y_ch=loc_f,
        )

    for k in range(n_levs - 2, lev, -1):
        lk = self.levels[k]
        sp_c = self._level_skel_c[k + 1][2]
        assert sp_c is not None
        loc_nxt = np.empty((dim, lk.n_boxes, lk.s_pad), dtype=np.float64)
        par_k = n_th != 1 and lk.n_boxes >= 32
        k_p = _get_mg_loopty_kernel(
            "bsr_matvec_k", "<f8", parallel=par_k, add_to_y=False
        )
        k_p(
            bsr_col=sp_c[0],
            bsr_blk=sp_c[1],
            bsr_data=sp_c[2],
            x_ch=loc_f,
            y_ch=loc_nxt,
        )
        sl_k = self._level_skel_c[k][3]
        if sl_k is not None:
            k_a = _get_mg_loopty_kernel(
                "bsr_matvec_k", "<f8", parallel=par_k, add_to_y=True
            )
            k_a(
                bsr_col=sl_k[0],
                bsr_blk=sl_k[1],
                bsr_data=sl_k[2],
                x_ch=up_q[k - lev],
                y_ch=loc_nxt,
            )
        loc_f = loc_nxt

    sp0 = self._level_skel_c[lev + 1][2]
    assert sp0 is not None
    loc_base = np.empty((dim, l_base.n_boxes, l_base.s_pad), dtype=np.float64)
    k_sp0 = _get_mg_loopty_kernel(
        "bsr_matvec_k",
        "<f8",
        parallel=(n_th != 1 and l_base.n_boxes >= 32),
        add_to_y=False,
    )
    k_sp0(
        bsr_col=sp0[0],
        bsr_blk=sp0[1],
        bsr_data=sp0[2],
        x_ch=loc_f,
        y_ch=loc_base,
    )
    k_s2m = _get_mg_loopty_kernel(
        "skel_to_modal_add",
        "<f8",
        parallel=(n_th != 1 and l_base.n_boxes >= 64),
    )
    for a in range(dim):
        k_s2m(
            m_arr=cm_c[a],
            loc_skel=loc_base[a],
            scale=1.0,
            y_box=y_box_c,
        )


def apply_rank1_far_add(
    self: Any, lev: int, u_lev: np.ndarray, y_box: np.ndarray
) -> np.ndarray:
    """Add coarser-level rank-1 stabilization far-field term to ``y_box``."""
    l_base = self.levels[lev]
    if l_base.rank1_v is None or abs(self._rank1_stab_alpha) == 0.0:
        return y_box
    n_levs = len(self.levels)
    dt_u = u_lev.dtype
    s_cur = np.einsum("bkr,br->bk", l_base.rank1_v, u_lev)
    up_s: list[np.ndarray] = [s_cur]
    for k in range(lev, n_levs - 1):
        p_of = self.tree.levels[k].parent_of
        assert p_of is not None
        s_nxt = np.zeros(
            (self.levels[k + 1].n_boxes, s_cur.shape[1]), dtype=dt_u
        )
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
        p_of = self.tree.levels[k].parent_of
        assert p_of is not None
        lk = self.levels[k]
        if lk.list2_adj_csr is not None:
            add_k = np.asarray(
                self._rank1_stab_alpha
                * (lk.list2_adj_csr @ up_s[k - lev]),
                dtype=dt_u,
            )
            loc_r1 = loc_r1[p_of] + add_k
        else:
            loc_r1 = loc_r1[p_of]
    p_of0 = self.tree.levels[lev].parent_of
    assert p_of0 is not None
    loc_r1_lev = loc_r1[p_of0]
    y_box += np.einsum("bkr,bk->br", l_base.rank1_v, loc_r1_lev)
    return y_box


def apply_vec_list2_matrix_free(
    self: Any, lv: OrthonormalBoxLevel, u_lev: np.ndarray
) -> np.ndarray:
    """Apply 3D vector List-2 interaction matrix-free via box skeletons.

    Avoids materializing dense ``(n_list2_pairs, r_pad, r_pad)`` blocks on
    multi-sheet 3D vector levels while remaining algebraically identical to
    the skeleton List-2 operator to machine precision.
    """
    n_b = lv.n_boxes
    r_pad = lv.r_pad
    s_pad = lv.s_pad
    out = np.zeros((n_b, r_pad), dtype=np.float64)
    n_pairs = int(lv.list2_tgt.size)
    if n_pairs == 0:
        return out

    g_val = float(self.gamma.real)
    b_val = float(self.beta.real)
    use_sl = abs(g_val) > 0.0
    use_dl = abs(b_val) > 0.0
    use_vec_m = (
        lv.vec_mono_m is not None and lv.vec_mono_src_m is not None
    )
    u_f = np.asarray(u_lev, dtype=np.float64)

    # 1. Modal -> skeleton source moments per box
    q_sl: np.ndarray | None = None
    if use_sl:
        if use_vec_m:
            assert lv.vec_mono_src_m is not None
            q_sl = np.einsum(
                "bcrs,br->bcs", lv.vec_mono_src_m, u_f, optimize=True
            )
        else:
            assert lv.monopole_src_m is not None
            r_sc = int(lv.monopole_src_m.shape[1])
            u_3 = u_f[:, : 3 * r_sc].reshape(n_b, r_sc, 3)
            q_sl = np.einsum(
                "brs,brc->bcs", lv.monopole_src_m, u_3, optimize=True
            )
    q_dl: np.ndarray | None = None
    if use_dl:
        r_sc = int(lv.dipole_m.shape[2])
        u_3 = u_f[:, : 3 * r_sc].reshape(n_b, r_sc, 3)
        # q_dl[b, cj, a, s] = sum_r dip[b, a, r, s] * u_3[b, r, cj]
        q_dl = np.einsum(
            "bars,brc->bcas", lv.dipole_m, u_3, optimize=True
        )

    # 2. List-2 skeleton kernel contractions -> loc_skel (n_b, 3, s_pad)
    loc_skel = np.zeros((n_b, 3, s_pad), dtype=np.float64)
    l2_rows = self._vec_mf_l2_rows.get(lv.level)
    if l2_rows is not None and self.config.use_compiled_c:
        n_th = int(self.config.n_threads)
        _set_mg_omp_threads(n_th)
        par_v = n_th != 1 and n_b >= 16
        sc_c = np.ascontiguousarray(lv.skel_coords, dtype=np.float64)
        if self.spec.family == "stokes":
            c_sl = g_val / (8.0 * math.pi * float(self.spec.viscosity))
            kap = 1.0
            c_d3 = b_val * (3.0 / (4.0 * math.pi))
            c_om2 = 0.0
        else:
            mu_e = float(self.spec.shear_modulus)
            nu_e = float(self.spec.poisson_ratio)
            om = 1.0 - nu_e
            om2 = 1.0 - 2.0 * nu_e
            c_sl = g_val / (16.0 * math.pi * mu_e * om)
            kap = 3.0 - 4.0 * nu_e
            c_d3 = b_val * (3.0 / (8.0 * math.pi * om))
            c_om2 = b_val * (om2 / (8.0 * math.pi * om))
        if use_sl and q_sl is not None:
            k_vsl = _get_mg_loopty_kernel(
                "vec_list2_sl", "<f8", parallel=par_v
            )
            k_vsl(
                l2_src=l2_rows,
                skel_coords=sc_c,
                q_sl=np.ascontiguousarray(q_sl, dtype=np.float64),
                c_sl=float(c_sl),
                kap=float(kap),
                loc_skel=loc_skel,
            )
        if use_dl and q_dl is not None:
            k_vdl = _get_mg_loopty_kernel(
                "vec_list2_dl", "<f8", parallel=par_v
            )
            k_vdl(
                l2_src=l2_rows,
                skel_coords=sc_c,
                q_dl=np.ascontiguousarray(q_dl, dtype=np.float64),
                c_d3=float(c_d3),
                c_om2=float(c_om2),
                loc_skel=loc_skel,
            )
    else:
        tgt_idx = lv.list2_tgt
        src_idx = lv.list2_src
        sc_coords = lv.skel_coords
        chunk_sz = 256
        for c0 in range(0, n_pairs, chunk_sz):
            c1 = min(n_pairs, c0 + chunk_sz)
            ti = tgt_idx[c0:c1]
            si = src_idx[c0:c1]
            xt = sc_coords[ti]
            ys = sc_coords[si]
            loc_c = np.zeros((c1 - c0, 3, s_pad), dtype=np.float64)
            if use_sl and q_sl is not None:
                k_sl = eval_multigrid_vec_sl_kernel(xt, ys, self.spec)
                loc_c += g_val * np.einsum(
                    "ptqij,pj q->pit".replace(" ", ""),
                    k_sl,
                    q_sl[si],
                    optimize=True,
                )
            if use_dl and q_dl is not None:
                d_ten = eval_multigrid_vec_dl_tensor(xt, ys, self.spec)
                loc_c += b_val * np.einsum(
                    "ptqija,pjaq->pit",
                    d_ten,
                    q_dl[si],
                    optimize=True,
                )
            np.add.at(loc_skel, ti, loc_c)

    # 3. Skeleton -> modal target projection per box
    if use_vec_m and use_sl and not use_dl:
        assert lv.vec_mono_m is not None
        out = np.einsum(
            "bcrs,bcs->br", lv.vec_mono_m, loc_skel, optimize=True
        )
    else:
        r_sc = int(lv.monopole_m.shape[1])
        y_3 = np.einsum(
            "brs,bcs->brc", lv.monopole_m, loc_skel, optimize=True
        )
        out[:, : 3 * r_sc] = y_3.reshape(n_b, 3 * r_sc)

    # 4. Optional rank-1 normal completion over List-2 pairs
    if (
        lv.rank1_v is not None
        and lv.list2_adj_csr is not None
        and abs(self._rank1_stab_alpha) > 0.0
    ):
        # q_r1[b, k] = sum_r rank1_v[b, k, r] * u_f[b, r]
        q_r1 = np.einsum("bkr,br->bk", lv.rank1_v, u_f, optimize=True)
        loc_r1 = lv.list2_adj_csr @ q_r1
        out += self._rank1_stab_alpha * np.einsum(
            "bkr,bk->br", lv.rank1_v, loc_r1, optimize=True
        )
    return out


def apply_level_operator(self: Any, lev: int, u_lev: np.ndarray) -> np.ndarray:
    """Apply the exact hierarchical :math:`O(N_\\ell)` operator :math:`A_\\ell`.

    Parameters
    ----------
    lev:
        Coarse level index in ``0 .. n_coarse_levels - 1``.
    u_lev:
        Modal array of shape ``(n_boxes_lev, r_pad_lev)``.

    Returns
    -------
    np.ndarray
        Result of shape ``(n_boxes_lev, r_pad_lev)``.
    """
    n_levs = len(self.levels)
    l_base = self.levels[lev]
    if self._use_skel_far:
        if l_base.exact_dense_op is not None:
            out_e = np.zeros_like(u_lev)
            act = np.concatenate(
                [
                    u_lev[b, : int(l_base.ranks[b])]
                    for b in range(l_base.n_boxes)
                ]
            )
            y_act = l_base.exact_dense_op @ act
            for b in range(l_base.n_boxes):
                rb = int(l_base.ranks[b])
                if rb > 0:
                    s0 = int(l_base.dof_starts[b])
                    out_e[b, :rb] = y_act[s0 : s0 + rb]
            return out_e
        # Local List-1 + same-level List-2
        lib_c = (
            self._c_lib
            if (
                self._c_lib is not None
                and not np.iscomplexobj(u_lev)
                and lev < len(self._level_bsr_c)
            )
            else None
        )
        if lib_c is not None and l_base.list1_bsr.nnz > 0:
            (
                l1_col_r,
                l1_blk_r,
                l1_dt,
                l2_col_r,
                l2_blk_r,
                l2_dt,
            ) = self._level_bsr_c[lev]
            u_c = np.ascontiguousarray(u_lev, dtype=np.float64)
            out = np.empty((l_base.n_boxes, l_base.r_pad), dtype=np.float64)
            n_th = int(self.config.n_threads)
            _set_mg_omp_threads(n_th)
            par_b = n_th != 1 and l_base.n_boxes >= 32
            if (
                l2_col_r is not None
                and l2_blk_r is not None
                and l2_dt is not None
            ):
                k_l12 = _get_mg_loopty_kernel(
                    "box_l12", "<f8", parallel=par_b
                )
                k_l12(
                    l1_col=l1_col_r,
                    l1_blk=l1_blk_r,
                    l1_data=l1_dt,
                    l2_col=l2_col_r,
                    l2_blk=l2_blk_r,
                    l2_data=l2_dt,
                    u_box=u_c,
                    y_box=out,
                )
            else:
                k_l1 = _get_mg_loopty_kernel(
                    "box_l1", "<f8", parallel=par_b
                )
                k_l1(
                    l1_col=l1_col_r,
                    l1_blk=l1_blk_r,
                    l1_data=l1_dt,
                    u_box=u_c,
                    y_box=out,
                )
            if l_base.matrix_free_vec_l2:
                out = out + self._apply_vec_list2_matrix_free(l_base, u_lev)
        else:
            out = (l_base.list1_bsr @ u_lev.ravel()).reshape(
                l_base.n_boxes, l_base.r_pad
            )
            if l_base.matrix_free_vec_l2:
                out = out + self._apply_vec_list2_matrix_free(l_base, u_lev)
            else:
                out = out + (l_base.list2_bsr @ u_lev.ravel()).reshape(
                    l_base.n_boxes, l_base.r_pad
                )
        if lev == n_levs - 1 or not self._has_far_list2[lev]:
            return out
        # Exact skeleton-space M2M -> M2L -> L2L for all coarser levels k > lev
        dt_u = u_lev.dtype
        dim = self.spec.dim

        def _run_skel_far_channel(
            q_lev_flat: np.ndarray,
            get_m2l: Callable[[OrthonormalBoxLevel, np.ndarray], np.ndarray],
        ) -> np.ndarray:
            up_q: list[np.ndarray] = [q_lev_flat]
            q_c = q_lev_flat
            for k in range(lev, n_levs - 1):
                sr = self.levels[k + 1].skel_restrict_bsr
                assert sr is not None
                q_c = np.asarray(sr @ q_c, dtype=dt_u)
                up_q.append(q_c)
            top = self.levels[n_levs - 1]
            loc_f = get_m2l(top, up_q[-1])
            for k in range(n_levs - 2, lev, -1):
                lk = self.levels[k]
                sp = self.levels[k + 1].skel_prolong_bsr
                assert sp is not None
                loc_f = np.asarray(sp @ loc_f, dtype=dt_u) + get_m2l(
                    lk, up_q[k - lev]
                )
            sp0 = self.levels[lev + 1].skel_prolong_bsr
            assert sp0 is not None
            return np.asarray(sp0 @ loc_f, dtype=dt_u).reshape(
                l_base.n_boxes, l_base.s_pad
            )

        if l_base.curl_m is not None:
            if lib_c is not None and lev < len(self._level_skel_c):
                u_c_f = np.ascontiguousarray(u_lev, dtype=np.float64)
                self._apply_skel_far_curl_c(lev, u_c_f, out)
            else:
                for a in range(dim):
                    q_a = np.einsum(
                        "brs,br->bs", l_base.curl_m[:, a, :, :], u_lev
                    ).ravel()
                    loc_a = _run_skel_far_channel(
                        q_a,
                        lambda lv_k, qv: (
                            np.asarray(lv_k.list2_skel_sl_bsr @ qv, dtype=dt_u)
                            if lv_k.list2_skel_sl_bsr is not None
                            else np.zeros_like(qv)
                        ),
                    )
                    out = out + np.einsum(
                        "brs,bs->br", l_base.curl_m[:, a, :, :], loc_a
                    )

        if (
            self.n_components == 3
            and abs(self.gamma) > 0.0
            and l_base.vec_mono_m is not None
            and l_base.vec_mono_src_m is not None
        ):
            g_val_v = float(self.gamma.real)
            # Upward M2M for 3 skeleton channels
            up_q_v: list[list[np.ndarray]] = [[], [], []]
            for cj in range(3):
                q_c = np.einsum(
                    "brs,br->bs", l_base.vec_mono_src_m[:, cj, :, :], u_lev
                ).ravel()
                up_q_v[cj].append(q_c)
                for k in range(lev, n_levs - 1):
                    sr = self.levels[k + 1].skel_restrict_bsr
                    assert sr is not None
                    q_c = np.asarray(sr @ q_c, dtype=dt_u)
                    up_q_v[cj].append(q_c)
            # M2L + L2L for 3 target channels
            top = self.levels[n_levs - 1]
            for ci in range(3):
                loc_f = np.zeros_like(up_q_v[0][-1])
                if top.list2_skel_vec_sl_bsr is not None:
                    for cj in range(3):
                        loc_f = loc_f + np.asarray(
                            top.list2_skel_vec_sl_bsr[ci][cj]
                            @ up_q_v[cj][-1],
                            dtype=dt_u,
                        )
                for k in range(n_levs - 2, lev, -1):
                    lk = self.levels[k]
                    sp = self.levels[k + 1].skel_prolong_bsr
                    assert sp is not None
                    loc_f = np.asarray(sp @ loc_f, dtype=dt_u)
                    if lk.list2_skel_vec_sl_bsr is not None:
                        for cj in range(3):
                            loc_f = loc_f + np.asarray(
                                lk.list2_skel_vec_sl_bsr[ci][cj]
                                @ up_q_v[cj][k - lev],
                                dtype=dt_u,
                            )
                sp0 = self.levels[lev + 1].skel_prolong_bsr
                assert sp0 is not None
                loc_i = np.asarray(sp0 @ loc_f, dtype=dt_u).reshape(
                    l_base.n_boxes, l_base.s_pad
                )
                out = out + g_val_v * np.einsum(
                    "brs,bs->br", l_base.vec_mono_m[:, ci, :, :], loc_i
                )
        elif abs(self.gamma) > 0.0 and l_base.monopole_src_m is not None:
            g_val: Any = (
                self.gamma
                if np.issubdtype(dt_u, np.complexfloating)
                else float(self.gamma.real)
            )
            q_m = np.einsum(
                "brs,br->bs", l_base.monopole_src_m, u_lev
            ).ravel()
            loc_m = _run_skel_far_channel(
                q_m,
                lambda lv_k, qv: (
                    np.asarray(lv_k.list2_skel_sl_bsr @ qv, dtype=dt_u)
                    if lv_k.list2_skel_sl_bsr is not None
                    else np.zeros_like(qv)
                ),
            )
            out = out + g_val * np.einsum(
                "brs,bs->br", l_base.monopole_m, loc_m
            )

        if abs(self.beta) > 0.0:
            b_val: Any = (
                self.beta
                if np.issubdtype(dt_u, np.complexfloating)
                else float(self.beta.real)
            )
            loc_dl = np.zeros(
                (l_base.n_boxes, l_base.s_pad), dtype=dt_u
            )
            for a in range(dim):
                q_d = np.einsum(
                    "brs,br->bs", l_base.dipole_m[:, a, :, :], u_lev
                ).ravel()
                loc_dl = loc_dl + _run_skel_far_channel(
                    q_d,
                    lambda lv_k, qv, _a=a: (
                        np.asarray(
                            lv_k.list2_skel_dl_bsr[_a] @ qv, dtype=dt_u
                        )
                        if lv_k.list2_skel_dl_bsr is not None
                        else np.zeros_like(qv)
                    ),
                )
            out = out + b_val * np.einsum(
                "brs,bs->br", l_base.monopole_m, loc_dl
            )

        if (
            l_base.rank1_v is not None
            and abs(self._rank1_stab_alpha) > 0.0
        ):
            out = self._apply_rank1_far_add(lev, u_lev, out)
        return out

    # 1. Upward M2M pass from lev to n_levs - 1 (L2-orthonormal: R P = I)
    up: list[np.ndarray] = [u_lev]
    cur = u_lev
    for k in range(lev, n_levs - 1):
        cur = self._restrict_coarse(k, cur)
        up.append(cur)

    # 2. Interaction pass (List-2 M2L) + downward L2L pass
    top_lev = self.levels[n_levs - 1]
    if top_lev.matrix_free_vec_l2:
        loc = self._apply_vec_list2_matrix_free(top_lev, up[-1])
    else:
        loc = (top_lev.list2_bsr @ up[-1].ravel()).reshape(
            top_lev.n_boxes, top_lev.r_pad
        )
    for k in range(n_levs - 2, lev - 1, -1):
        lk = self.levels[k]
        l2_k = (
            self._apply_vec_list2_matrix_free(lk, up[k - lev])
            if lk.matrix_free_vec_l2
            else (lk.list2_bsr @ up[k - lev].ravel()).reshape(
                lk.n_boxes, lk.r_pad
            )
        )
        loc = self._prolongate_coarse(k, loc) + l2_k

    # 3. Add local List-1 near-field at level lev
    near = (l_base.list1_bsr @ u_lev.ravel()).reshape(
        l_base.n_boxes, l_base.r_pad
    )
    return near + loc


def apply_hat_level_operator(self: Any, lev: int, u_vert: np.ndarray) -> np.ndarray:
    """Apply the exact :math:`O(N_\\ell)` conforming trilinear-hat operator.

    Evaluates ``E_l^T A_l^{box} E_l u`` satisfying exact Galerkin nesting
    ``A_{l+1}^{hat} = P_l^T A_l^{hat} P_l`` for both unsplit and
    sheet-split trilinear-hat hierarchies.
    """
    hl = self.hat_levels[lev]
    lv = self.levels[lev]
    u_arr = np.asarray(u_vert)
    lib_c = (
        self._c_lib
        if (
            self._c_lib is not None
            and not np.iscomplexobj(u_arr)
            and lv.exact_dense_op is None
            and lev < len(self._level_bsr_c)
        )
        else None
    )
    can_c_far = bool(
        (not self._has_far_list2[lev])
        or (
            self._use_skel_far
            and lv.curl_m is not None
            and abs(self.gamma) == 0.0
            and abs(self.beta) == 0.0
            and lev < len(self._level_skel_c)
        )
    )
    if (
        lib_c is not None
        and can_c_far
        and lv.list1_bsr.nnz > 0
        and lev < len(self._hat_loopty)
    ):
        # Loopty path: hat_gather -> box_l1/l12 -> far -> hat_scatter_add_csr
        (
            l1_col_r,
            l1_blk_r,
            l1_dt,
            l2_col_r,
            l2_blk_r,
            l2_dt,
        ) = self._level_bsr_c[lev]
        safe_vid, valid_mask, v2b_rows = self._hat_loopty[lev]
        u_c = np.ascontiguousarray(u_arr, dtype=np.float64)
        u_box_c = np.empty((hl.n_boxes, lv.r_pad), dtype=np.float64)
        y_box_c = np.empty((hl.n_boxes, lv.r_pad), dtype=np.float64)
        y_vert_c = np.empty(hl.n_verts, dtype=np.float64)
        n_th = int(self.config.n_threads)
        _set_mg_omp_threads(n_th)
        par_b = n_th != 1 and hl.n_boxes >= 32
        k_gath = _get_mg_loopty_kernel(
            "hat_gather", "<f8", parallel=(n_th != 1 and hl.n_boxes >= 64)
        )
        k_gath(
            safe_vid=safe_vid,
            valid_mask=valid_mask,
            u_vert=u_c,
            u_box=u_box_c,
        )
        if l2_col_r is not None and l2_blk_r is not None and l2_dt is not None:
            k_l12 = _get_mg_loopty_kernel(
                "box_l12", "<f8", parallel=par_b
            )
            k_l12(
                l1_col=l1_col_r,
                l1_blk=l1_blk_r,
                l1_data=l1_dt,
                l2_col=l2_col_r,
                l2_blk=l2_blk_r,
                l2_data=l2_dt,
                u_box=u_box_c,
                y_box=y_box_c,
            )
        else:
            k_l1 = _get_mg_loopty_kernel("box_l1", "<f8", parallel=par_b)
            k_l1(
                l1_col=l1_col_r,
                l1_blk=l1_blk_r,
                l1_data=l1_dt,
                u_box=u_box_c,
                y_box=y_box_c,
            )
        has_far = self._has_far_list2[lev] and lev < len(self.levels) - 1
        if has_far:
            self._apply_skel_far_curl_c(lev, u_box_c, y_box_c)
            if lv.rank1_v is not None and abs(self._rank1_stab_alpha) > 0.0:
                y_box_c = self._apply_rank1_far_add(lev, u_box_c, y_box_c)
        k_scat = _get_mg_loopty_kernel(
            "hat_scatter_add_csr",
            "<f8",
            parallel=(n_th != 1 and hl.n_verts >= 256),
        )
        k_scat(
            v2b_idx=v2b_rows,
            y_box_flat=y_box_c.ravel(),
            y_vert=y_vert_c,
        )
        return y_vert_c
    u_box = np.asarray(hl.e_mat @ u_arr).reshape(hl.n_boxes, lv.r_pad)
    y_box = self.apply_level_operator(lev, u_box)
    return np.asarray(hl.e_mat_t @ y_box.ravel(), dtype=y_box.dtype)
