# SPDX-License-Identifier: MIT
"""Loopty Native-C execution helpers for :class:`FastSOGList1Engine`."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.fast_volume_pareto.topology import (
    SparseSweepTopology,
    _get_split_topo,
)
from volumential.fmm.fast_volume_pareto.types import _as_ro_f64


def _get_loopty_sog_groups_impl(self: Any) -> dict[str, Any]:
    """Pack SOG terms once into contiguous self, dense, and per-rank groups."""
    if self._loopty_sog_groups is not None:
        return self._loopty_sog_groups
    grp = self._group
    q = self.quad_order
    self_ids: list[int] = []
    dense_ids: list[int] = []
    lr_by_rank: dict[int, list[int]] = {}
    for m in range(grp.n_terms):
        mode = int(grp.off_mode[m])
        if mode == 0:
            self_ids.append(m)
        elif mode == 2:
            dense_ids.append(m)
        else:
            r = int(grp.off_rank[m])
            lr_by_rank.setdefault(r, []).append(m)

    packed: dict[str, Any] = {
        "self": None,
        "dense": None,
        "lowrank": [],
    }
    if self_ids:
        idx = np.asarray(self_ids, dtype=np.int64)
        packed["self"] = (
            _as_ro_f64(grp.e_blocks[idx]),
            _as_ro_f64(grp.o_blocks[idx]),
            _as_ro_f64(grp.weights[idx]),
        )
    if dense_ids:
        idx = np.asarray(dense_ids, dtype=np.int64)
        gp = np.empty((len(dense_ids), q, q), dtype=np.float64)
        gm = np.empty((len(dense_ids), q, q), dtype=np.float64)
        for ii, m in enumerate(dense_ids):
            d_pos = int(grp.off_d_pos[m])
            mat = grp.d_flat[d_pos : d_pos + q * q].reshape(q, q)
            gp[ii] = mat
            gm[ii] = mat[::-1, ::-1]
        packed["dense"] = (
            _as_ro_f64(grp.e_blocks[idx]),
            _as_ro_f64(grp.o_blocks[idx]),
            _as_ro_f64(gp),
            _as_ro_f64(gm),
            _as_ro_f64(grp.weights[idx]),
        )
    for rank in sorted(lr_by_rank):
        mids = lr_by_rank[rank]
        idx = np.asarray(mids, dtype=np.int64)
        up = np.empty((len(mids), q, rank), dtype=np.float64)
        vp = np.empty((len(mids), rank, q), dtype=np.float64)
        un = np.empty((len(mids), q, rank), dtype=np.float64)
        vn = np.empty((len(mids), rank, q), dtype=np.float64)
        for ii, m in enumerate(mids):
            u_pos = int(grp.off_u_pos[m])
            v_pos = int(grp.off_v_pos[m])
            u_m = grp.u_flat[u_pos : u_pos + q * rank].reshape(q, rank)
            v_m = grp.v_flat[v_pos : v_pos + rank * q].reshape(rank, q)
            up[ii] = u_m
            vp[ii] = v_m
            un[ii] = u_m[::-1, :]
            vn[ii] = v_m[:, ::-1]
        packed["lowrank"].append(
            (
                rank,
                _as_ro_f64(grp.e_blocks[idx]),
                _as_ro_f64(grp.o_blocks[idx]),
                _as_ro_f64(up),
                _as_ro_f64(vp),
                _as_ro_f64(un),
                _as_ro_f64(vn),
                _as_ro_f64(grp.weights[idx]),
            )
        )
    # Also pack a single zero-padded low-rank batch across all ranks so
    # mode-parallel runs launch 1 OpenMP region instead of 1 per rank.
    all_lr_ids = [m for r in sorted(lr_by_rank) for m in lr_by_rank[r]]
    if all_lr_ids:
        max_r = max(lr_by_rank)
        idx_a = np.asarray(all_lr_ids, dtype=np.int64)
        up_a = np.zeros((len(all_lr_ids), q, max_r), dtype=np.float64)
        vp_a = np.zeros((len(all_lr_ids), max_r, q), dtype=np.float64)
        un_a = np.zeros((len(all_lr_ids), q, max_r), dtype=np.float64)
        vn_a = np.zeros((len(all_lr_ids), max_r, q), dtype=np.float64)
        for ii, m in enumerate(all_lr_ids):
            r = int(grp.off_rank[m])
            u_pos = int(grp.off_u_pos[m])
            v_pos = int(grp.off_v_pos[m])
            u_m = grp.u_flat[u_pos : u_pos + q * r].reshape(q, r)
            v_m = grp.v_flat[v_pos : v_pos + r * q].reshape(r, q)
            up_a[ii, :, :r] = u_m
            vp_a[ii, :r, :] = v_m
            un_a[ii, :, :r] = u_m[::-1, :]
            vn_a[ii, :r, :] = v_m[:, ::-1]
        packed["lowrank_all"] = (
            max_r,
            _as_ro_f64(grp.e_blocks[idx_a]),
            _as_ro_f64(grp.o_blocks[idx_a]),
            _as_ro_f64(up_a),
            _as_ro_f64(vp_a),
            _as_ro_f64(un_a),
            _as_ro_f64(vn_a),
            _as_ro_f64(grp.weights[idx_a]),
        )
    else:
        packed["lowrank_all"] = None
    self._loopty_sog_groups = packed
    return packed


def _apply_laplacian_loopty_impl(self: Any, f_boxes: np.ndarray) -> np.ndarray:
    """Apply exact 3D box Laplacian via Loopty parity-folded ``D2``."""
    from volumential.fmm._pareto_kernels import native_c_pareto_kernel

    q = self.quad_order
    q2 = q * q
    n0 = int(f_boxes.shape[0])
    suf = "odd" if (q & 1) else "even"
    k_rot = native_c_pareto_kernel(
        f"sog_parity_rot_{suf}", "<f8", accumulate=False, parallel=(n0 >= 4)
    )
    f4 = f_boxes.reshape(n0, q, q, q)
    tmp = np.empty((n0, q2, q), dtype=np.float64)
    k_rot(f4.reshape(n0, q, q2), self._d2_e, self._d2_o, tmp)
    out = np.ascontiguousarray(
        tmp.reshape(n0, q, q, q).transpose(0, 3, 1, 2)
    )

    f_perm = np.ascontiguousarray(f4.transpose(0, 2, 3, 1)).reshape(n0, q, q2)
    k_rot(f_perm, self._d2_e, self._d2_o, tmp)
    del f_perm
    out += tmp.reshape(n0, q, q, q).transpose(0, 2, 3, 1)

    f_perm = np.ascontiguousarray(f4.transpose(0, 3, 1, 2)).reshape(n0, q, q2)
    k_rot(f_perm, self._d2_e, self._d2_o, tmp)
    del f_perm
    out += tmp.reshape(n0, q, q, q)
    del tmp
    return out.reshape(n0, self.n_q)


def _apply_sparse_loopty_impl(
    self: Any,
    topology: SparseSweepTopology,
    f_s0: np.ndarray,
    out_s0: np.ndarray,
    *,
    out_scale: float = 1.0,
) -> None:
    """Execute 3-stage separable SOG List-1 sweep via Loopty Native-C kernels."""
    from volumential.fmm._pareto_kernels import native_c_pareto_kernel

    q = self.quad_order
    q2 = q * q
    q3 = self.n_q
    n0, n1, n2 = topology.n_s0, topology.n_s1, topology.n_s2
    suf = "odd" if (q & 1) else "even"
    f_flat = f_s0.reshape(n0, q, q2)

    # 1. Exact asymptotic tail moments (c0 * I + c1 * Lap + c2 * Lap^2)
    c0, c1, c2 = self.expansion.tail_moments
    if c0 != 0.0:
        out_s0 += (out_scale * c0) * f_s0
    if c1 != 0.0 or c2 != 0.0:
        lap1 = self._apply_laplacian_loopty(f_s0)
        if c2 != 0.0:
            lap2 = self._apply_laplacian_loopty(lap1)
            if c1 != 0.0:
                lap1 *= out_scale * c1
                out_s0 += lap1
            del lap1
            lap2 *= out_scale * c2
            out_s0 += lap2
            del lap2
        else:
            if c1 != 0.0:
                lap1 *= out_scale * c1
                out_s0 += lap1
            del lap1

    groups = self._get_loopty_sog_groups()
    (xp, xps, xs, xss, xn, xns), (yp, yps, ys, yss, yn, yns), (
        zp,
        zps,
        zs,
        zss,
        zn,
        zns,
    ) = _get_split_topo(topology)

    # Dual mode-parallel (low box count, avoids OpenMP barriers) vs
    # box-parallel (large octrees, keeps peak scratch memory tiny < 64 MB).
    use_mode_par = (
        (n0 <= 128)
        and (max(n1, n2) <= 256)
        and (max(n1, n2) * q3 * 192 <= 64_000_000)
    )
    k_accum = native_c_pareto_kernel(
        "sog_accum_modes", "<f8", parallel=(n0 >= 16)
    )

    # 2. Self-only Gaussian modes
    self_grp = groups["self"]
    if self_grp is not None:
        e_s, o_s, w_s = self_grp
        n_ms = int(w_s.size)
        if use_mode_par and n_ms >= 2:
            k_sx = native_c_pareto_kernel(
                f"sog_self_batch_x_{suf}", "<f8", parallel=True
            )
            k_syz = native_c_pareto_kernel(
                f"sog_self_batch_yz_{suf}", "<f8", parallel=True
            )
            bytes_per_ms = 2 * n0 * q3 * 8
            ms_blk = max(1, min(n_ms, 4_000_000 // max(bytes_per_ms, 1)))
            ones_s = np.ones(ms_blk, dtype=np.float64)
            b1_flat = np.empty(ms_blk * n0 * q3, dtype=np.float64)
            b2_flat = np.empty(ms_blk * n0 * q3, dtype=np.float64)
            for m0 in range(0, n_ms, ms_blk):
                m1 = min(n_ms, m0 + ms_blk)
                nm = m1 - m0
                b1 = b1_flat[: nm * n0 * q3].reshape(nm, n0, q2, q)
                b2 = b2_flat[: nm * n0 * q3].reshape(nm, n0, q2, q)
                es_c = e_s[m0:m1]
                os_c = o_s[m0:m1]
                k_sx(f_flat, es_c, os_c, b1)
                k_syz(
                    b1.reshape(nm, n0, q, q2),
                    es_c,
                    os_c,
                    ones_s[:nm],
                    b2,
                )
                k_syz(
                    b2.reshape(nm, n0, q, q2),
                    es_c,
                    os_c,
                    w_s[m0:m1],
                    b1,
                )
                k_accum(b1.reshape(nm, n0, q3), float(out_scale), out_s0)
            del b1, b2, b1_flat, b2_flat
        else:
            k_rot_w = native_c_pareto_kernel(
                f"sog_parity_rot_{suf}",
                "<f8",
                accumulate=False,
                parallel=(n0 >= 4),
            )
            k_rot_a = native_c_pareto_kernel(
                f"sog_parity_rot_{suf}",
                "<f8",
                accumulate=True,
                parallel=(n0 >= 4),
            )
            b1 = np.empty((n0, q2, q), dtype=np.float64)
            b2 = np.empty((n0, q2, q), dtype=np.float64)
            out_view = out_s0.reshape(n0, q2, q)
            for ii in range(n_ms):
                sc = float(w_s[ii]) * float(out_scale)
                k_rot_w(f_flat, e_s[ii], o_s[ii], b1)
                k_rot_w(b1.reshape(n0, q, q2), e_s[ii], o_s[ii], b2)
                k_rot_a(
                    b2.reshape(n0, q, q2),
                    np.ascontiguousarray(sc * e_s[ii]),
                    np.ascontiguousarray(sc * o_s[ii]),
                    out_view,
                )
            del b1, b2

    t1_shared: np.ndarray | None = None
    t2_shared: np.ndarray | None = None

    # 3. Coupled dense modes (2-buffer ping-pong, single launch when <= 48 MB)
    dense_grp = groups["dense"]
    if dense_grp is not None:
        e_d, o_d, gp_d, gm_d, w_d = dense_grp
        n_md = int(w_d.size)
        if use_mode_par and n_md >= 2:
            k_dx = native_c_pareto_kernel(
                f"sog_batch_dense_x_{suf}", "<f8", parallel=True
            )
            k_dyz = native_c_pareto_kernel(
                f"sog_batch_dense_yz_{suf}", "<f8", parallel=True
            )
            n_s12 = max(n0, n1)
            bytes_per_m = (n_s12 + n2) * q3 * 8
            m_blk = max(1, min(n_md, 4_000_000 // max(bytes_per_m, 1)))
            ws_key = (m_blk, n_s12, n2)
            ws = self._sog_ws_cache.get(ws_key)
            if ws is None:
                ws = (
                    np.empty(m_blk * n_s12 * q3, dtype=np.float64),
                    np.empty(m_blk * n2 * q3, dtype=np.float64),
                )
                if (
                    m_blk * bytes_per_m <= 4_000_000
                    and len(self._sog_ws_cache) < 1
                ):
                    self._sog_ws_cache[ws_key] = ws
            t1_flat, t2_flat = ws
            ones_blk = np.ones(m_blk, dtype=np.float64)
            for m0 in range(0, n_md, m_blk):
                m1 = min(n_md, m0 + m_blk)
                nm = m1 - m0
                t1 = t1_flat[: nm * n1 * q3].reshape(nm, n1, q2, q)
                t2 = t2_flat[: nm * n2 * q3].reshape(nm, n2, q2, q)
                t3 = t1_flat[: nm * n0 * q3].reshape(nm, n0, q2, q)
                e_s_c = e_d[m0:m1]
                o_s_c = o_d[m0:m1]
                gp_c = gp_d[m0:m1]
                gm_c = gm_d[m0:m1]
                w_c = w_d[m0:m1]
                k_dx(
                    f_flat,
                    xp,
                    xps,
                    xs,
                    xss,
                    xn,
                    xns,
                    e_s_c,
                    o_s_c,
                    gp_c,
                    gm_c,
                    t1,
                )
                k_dyz(
                    t1.reshape(nm, n1, q, q2),
                    yp,
                    yps,
                    ys,
                    yss,
                    yn,
                    yns,
                    e_s_c,
                    o_s_c,
                    gp_c,
                    gm_c,
                    ones_blk[:nm],
                    t2,
                )
                k_dyz(
                    t2.reshape(nm, n2, q, q2),
                    zp,
                    zps,
                    zs,
                    zss,
                    zn,
                    zns,
                    e_s_c,
                    o_s_c,
                    gp_c,
                    gm_c,
                    w_c,
                    t3,
                )
                k_accum(t3.reshape(nm, n0, q3), float(out_scale), out_s0)
        else:
            k_dw = native_c_pareto_kernel(
                f"sog_stage_dense_{suf}",
                "<f8",
                accumulate=False,
                parallel=(n0 >= 4),
            )
            k_da = native_c_pareto_kernel(
                f"sog_stage_dense_{suf}",
                "<f8",
                accumulate=True,
                parallel=(n0 >= 4),
            )
            t1_shared = np.empty((n1, q2, q), dtype=np.float64)
            t2_shared = np.empty((n2, q2, q), dtype=np.float64)
            t1 = t1_shared
            t2 = t2_shared
            out_view = out_s0.reshape(n0, q2, q)
            for ii in range(n_md):
                sc = float(w_d[ii]) * float(out_scale)
                k_dw(
                    f_flat,
                    xp,
                    xps,
                    xs,
                    xss,
                    xn,
                    xns,
                    e_d[ii],
                    o_d[ii],
                    gp_d[ii],
                    gm_d[ii],
                    1.0,
                    t1,
                )
                k_dw(
                    t1.reshape(n1, q, q2),
                    yp,
                    yps,
                    ys,
                    yss,
                    yn,
                    yns,
                    e_d[ii],
                    o_d[ii],
                    gp_d[ii],
                    gm_d[ii],
                    1.0,
                    t2,
                )
                k_da(
                    t2.reshape(n2, q, q2),
                    zp,
                    zps,
                    zs,
                    zss,
                    zn,
                    zns,
                    e_d[ii],
                    o_d[ii],
                    gp_d[ii],
                    gm_d[ii],
                    sc,
                    out_view,
                )

    # 4. Coupled low-rank modes (single padded batch when mode-parallel!)
    lr_all = groups["lowrank_all"]
    if lr_all is not None and use_mode_par and int(lr_all[7].size) >= 2:
        _mr, e_l, o_l, up_l, vp_l, un_l, vn_l, w_l = lr_all
        n_ml = int(w_l.size)
        k_lx = native_c_pareto_kernel(
            f"sog_batch_lowrank_x_{suf}", "<f8", parallel=True
        )
        k_lyz = native_c_pareto_kernel(
            f"sog_batch_lowrank_yz_{suf}", "<f8", parallel=True
        )
        n_s12 = max(n0, n1)
        bytes_per_m = (n_s12 + n2) * q3 * 8
        m_blk = max(1, min(n_ml, 4_000_000 // max(bytes_per_m, 1)))
        ws_key = (m_blk, n_s12, n2)
        ws = self._sog_ws_cache.get(ws_key)
        if ws is None:
            ws = (
                np.empty(m_blk * n_s12 * q3, dtype=np.float64),
                np.empty(m_blk * n2 * q3, dtype=np.float64),
            )
            if (
                m_blk * bytes_per_m <= 4_000_000
                and len(self._sog_ws_cache) < 1
            ):
                self._sog_ws_cache[ws_key] = ws
        t1_flat, t2_flat = ws
        ones_l = np.ones(m_blk, dtype=np.float64)
        for m0 in range(0, n_ml, m_blk):
            m1 = min(n_ml, m0 + m_blk)
            nm = m1 - m0
            t1 = t1_flat[: nm * n1 * q3].reshape(nm, n1, q2, q)
            t2 = t2_flat[: nm * n2 * q3].reshape(nm, n2, q2, q)
            t3 = t1_flat[: nm * n0 * q3].reshape(nm, n0, q2, q)
            k_lx(
                f_flat,
                xp,
                xps,
                xs,
                xss,
                xn,
                xns,
                e_l[m0:m1],
                o_l[m0:m1],
                up_l[m0:m1],
                vp_l[m0:m1],
                un_l[m0:m1],
                vn_l[m0:m1],
                t1,
            )
            k_lyz(
                t1.reshape(nm, n1, q, q2),
                yp,
                yps,
                ys,
                yss,
                yn,
                yns,
                e_l[m0:m1],
                o_l[m0:m1],
                up_l[m0:m1],
                vp_l[m0:m1],
                un_l[m0:m1],
                vn_l[m0:m1],
                ones_l[:nm],
                t2,
            )
            k_lyz(
                t2.reshape(nm, n2, q, q2),
                zp,
                zps,
                zs,
                zss,
                zn,
                zns,
                e_l[m0:m1],
                o_l[m0:m1],
                up_l[m0:m1],
                vp_l[m0:m1],
                un_l[m0:m1],
                vn_l[m0:m1],
                w_l[m0:m1],
                t3,
            )
            k_accum(t3.reshape(nm, n0, q3), float(out_scale), out_s0)
    else:
        if groups["lowrank"]:
            if t1_shared is None:
                t1_shared = np.empty((n1, q2, q), dtype=np.float64)
            if t2_shared is None:
                t2_shared = np.empty((n2, q2, q), dtype=np.float64)
            t1 = t1_shared
            t2 = t2_shared
            out_view = out_s0.reshape(n0, q2, q)
        for _rank, e_l, o_l, up_l, vp_l, un_l, vn_l, w_l in groups["lowrank"]:
            n_ml = int(w_l.size)
            k_lw = native_c_pareto_kernel(
                f"sog_stage_lowrank_{suf}",
                "<f8",
                accumulate=False,
                parallel=(n0 >= 4),
            )
            k_la = native_c_pareto_kernel(
                f"sog_stage_lowrank_{suf}",
                "<f8",
                accumulate=True,
                parallel=(n0 >= 4),
            )
            for ii in range(n_ml):
                sc = float(w_l[ii]) * float(out_scale)
                k_lw(
                    f_flat,
                    xp,
                    xps,
                    xs,
                    xss,
                    xn,
                    xns,
                    e_l[ii],
                    o_l[ii],
                    up_l[ii],
                    vp_l[ii],
                    un_l[ii],
                    vn_l[ii],
                    1.0,
                    t1,
                )
                k_lw(
                    t1.reshape(n1, q, q2),
                    yp,
                    yps,
                    ys,
                    yss,
                    yn,
                    yns,
                    e_l[ii],
                    o_l[ii],
                    up_l[ii],
                    vp_l[ii],
                    un_l[ii],
                    vn_l[ii],
                    1.0,
                    t2,
                )
                k_la(
                    t2.reshape(n2, q, q2),
                    zp,
                    zps,
                    zs,
                    zss,
                    zn,
                    zns,
                    e_l[ii],
                    o_l[ii],
                    up_l[ii],
                    vp_l[ii],
                    un_l[ii],
                    vn_l[ii],
                    sc,
                    out_view,
                )
