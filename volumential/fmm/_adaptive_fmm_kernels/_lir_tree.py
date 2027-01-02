# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Verified Loopty LIR adaptive tree + Lists 1--4 kernels & StageBundle."""

from __future__ import annotations

import threading
from typing import Any

import loopty as lt
import numpy as np
from loopty import Arr, Fin, Int, Real, dims, kernel, local_scratch

from volumential.fmm._classical_kernels._lir_special import (
    H_QUAD_TABLE,
    K_CHEB_TABLE,
)


POW2_TABLE: np.ndarray = np.array([1 << k for k in range(32)], dtype=np.int64)
POW2_TABLE.setflags(write=False)

_BUNDLE_EXTRA_CFLAGS: tuple[str, ...] = (
    "-fno-wrapv", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math",
)
_LIR_LOCK = threading.Lock()
_LIR_STATE: dict[str, Any] = {"initialized": False, "bundle": None}

_nb, _nlv, _nch, _ns, _nt, _np, _no, _nc, _n1, _n2, _n3, _n4, _nany = dims(
    "nb_tr nlv_tr nch_tr ns_tr nt_tr np_tr no_tr nc_tr "
    "n1_tr n2_tr n3_tr n4_tr nany_tr"
)

_I32 = np.int32
_Pow2, _I8 = Arr[Fin[32], np.int64], Arr[Fin[8], _I32]
_Rb, _Rs, _Rt, _Rp = (Arr[Fin[d], Real] for d in (_nb, _ns, _nt, _np))
_Ib, _Is, _It, _Ip = (Arr[Fin[d], _I32] for d in (_nb, _ns, _nt, _np))
_Io, _Ic, _Ilv = Arr[Fin[_no], _I32], Arr[Fin[_nc], _I32], Arr[Fin[_nlv], _I32]
_Ich, _IlvCh = Arr[Fin[_nb], Fin[_nch], _I32], Arr[Fin[_nlv], Fin[_nch], _I32]


@kernel(non_polyhedral=True)
def _boxes_adjacent_sub(
    dim: Int, la: Int, ixa: Int, iya: Int, iza: Int,
    lb: Int, ixb: Int, iyb: Int, izb: Int, pow2: _Pow2,
) -> Int:
    """Return 1 iff adaptive tree boxes *a* and *b* share a boundary point."""
    sc = int(pow2[abs(lb - la)])
    fx, cx = (ixb if la < lb else ixa), (ixa if la < lb else ixb)
    fy, cy = (iyb if la < lb else iya), (iya if la < lb else iyb)
    fz, cz = (izb if la < lb else iza), (iza if la < lb else izb)
    ok = (
        fx >= cx * sc - 1 and fx <= (cx + 1) * sc
        and fy >= cy * sc - 1 and fy <= (cy + 1) * sc
        and (dim != 3 or (fz >= cz * sc - 1 and fz <= (cz + 1) * sc))
    )
    return 1 if ok else 0


@kernel(non_polyhedral=True)
def _partition_range_sub(
    dim: Int, n_ch: Int, li: Int, p0: Int, p1: Int, cbx: Real, cby: Real, cbz: Real,
    px: _Rp, py: _Rp, pz: _Rp, perm: _Ip, tmp: _Ip, cnt: _I8, off: _I8,
    ch_p0: _IlvCh, ch_np: _IlvCh,
) -> None:
    """Bin point indices in ``[p0, p1)`` into quadrants/octants of one box."""
    for q in range(8):
        cnt[q] = 0
    for i in range(p0, p1):
        pid = int(perm[i])
        q = (1 if px[pid] >= cbx else 0) + (2 if py[pid] >= cby else 0)
        cnt[q + (4 if (dim == 3 and pz[pid] >= cbz) else 0)] += 1
    acc = p0
    for q in range(n_ch):
        off[q] = acc
        ch_p0[li, q] = acc
        ch_np[li, q] = cnt[q]
        acc = acc + int(cnt[q])
    for i in range(p0, p1):
        pid = int(perm[i])
        q = (1 if px[pid] >= cbx else 0) + (2 if py[pid] >= cby else 0)
        q = q + (4 if (dim == 3 and pz[pid] >= cbz) else 0)
        dst = int(off[q])
        tmp[dst] = pid
        off[q] = dst + 1
    for i in range(p0, p1):
        perm[i] = tmp[i]


@kernel(non_polyhedral=True)
def _record_box_sub(
    fill_mode: Int, box_id: Int, off: Int, cnt: Int,
    out_boxes: Arr[Fin[_nany], np.int32],
) -> Int:
    """Append *box_id* when ``fill_mode != 0`` and return updated count."""
    if fill_mode != 0:
        out_boxes[off + cnt] = box_id
    return cnt + 1


@kernel(non_polyhedral=True)
def _push_children_sub(
    n_ch: Int, box: Int, children: _Ich, src_start: _Ib, src_end: _Ib,
    stack: Arr[Fin[512], np.int32], sp_in: Int,
) -> Int:
    """Push non-empty children of *box* onto traversal *stack* and return new sp."""
    sp = sp_in
    for ch in range(n_ch):
        g = int(children[box, ch])
        if g >= 0 and int(src_end[g]) > int(src_start[g]):
            stack[sp] = g
            sp = sp + 1
    return sp


@kernel(non_polyhedral=True)
def tree_level_partition_knl(
    dim: Int, n_ch: Int, b0: Int, same_src_tgt: Int, max_leaf_size: Int,
    cx: _Rb, cy: _Rb, cz: _Rb, src_start: _Ib, src_end: _Ib, tgt_start: _Ib,
    tgt_end: _Ib, is_leaf: _Ib, sx: _Rs, sy: _Rs, sz: _Rs, tx: _Rt, ty: _Rt,
    tz: _Rt, src_perm: _Is, tmp_src: _Is, tgt_perm: _It, tmp_tgt: _It,
    ch_s0: _IlvCh, ch_ns: _IlvCh, ch_t0: _IlvCh, ch_nt: _IlvCh, n_act: _Ilv,
) -> None:
    """Partition sources and targets of level boxes into quadrants/octants."""
    for li in Fin[_nlv]:
        b = b0 + li
        s0, s1, t0, t1 = (
            int(src_start[b]), int(src_end[b]), int(tgt_start[b]), int(tgt_end[b]),
        )
        if (s1 - s0) <= max_leaf_size and (t1 - t0) <= max_leaf_size:
            is_leaf[b] = 1
            n_act[li] = 0
            continue
        is_leaf[b] = 0
        cbx, cby, cbz = cx[b], cy[b], cz[b]
        scnt = local_scratch((8,), _I32, init=None)
        tcnt = local_scratch((8,), _I32, init=None)
        soff = local_scratch((8,), _I32, init=None)
        toff = local_scratch((8,), _I32, init=None)
        _partition_range_sub(
            dim, n_ch, li, s0, s1, cbx, cby, cbz,
            sx, sy, sz, src_perm, tmp_src, scnt, soff, ch_s0, ch_ns,
        )
        if same_src_tgt != 0:
            for q in range(n_ch):
                ch_t0[li, q] = ch_s0[li, q]
                ch_nt[li, q] = ch_ns[li, q]
                tcnt[q] = scnt[q]
        else:
            _partition_range_sub(
                dim, n_ch, li, t0, t1, cbx, cby, cbz,
                tx, ty, tz, tgt_perm, tmp_tgt, tcnt, toff, ch_t0, ch_nt,
            )
        act = 0
        for q in range(n_ch):
            act = act + (1 if int(scnt[q]) + int(tcnt[q]) > 0 else 0)
        n_act[li] = act


@kernel(non_polyhedral=True)
def tree_populate_children_knl(
    dim: Int, n_ch: Int, lv: Int, b0: Int, b1: Int, half_c: Real,
    child_base: _Ilv, n_act: _Ilv, ch_s0: _IlvCh, ch_ns: _IlvCh, ch_t0: _IlvCh,
    ch_nt: _IlvCh, parent: _Ib, level: _Ib, children: _Ich, is_leaf: _Ib,
    ix: _Ib, iy: _Ib, iz: _Ib, cx: _Rb, cy: _Rb, cz: _Rb,
    src_start: _Ib, src_end: _Ib, tgt_start: _Ib, tgt_end: _Ib,
) -> None:
    """Populate newly allocated child box metadata for level *lv + 1*."""
    for li in Fin[_nlv]:
        if int(n_act[li]) == 0:
            continue
        b, cur_id = b0 + li, b1 + int(child_base[li])
        bix, biy, biz, bcx, bcy, bcz = (
            int(ix[b]), int(iy[b]), int(iz[b]), cx[b], cy[b], cz[b],
        )
        for q in range(n_ch):
            ns_q, nt_q = int(ch_ns[li, q]), int(ch_nt[li, q])
            if ns_q == 0 and nt_q == 0:
                continue
            c, cur_id = cur_id, cur_id + 1
            children[b, q] = c
            parent[c] = b
            level[c] = lv + 1
            is_leaf[c] = 0
            for k in range(n_ch):
                children[c, k] = -1
            qx, qy, qz = q % 2, (q // 2) % 2, ((q // 4) % 2) if dim == 3 else 0
            ix[c] = bix * 2 + qx
            iy[c] = biy * 2 + qy
            iz[c] = (biz * 2 + qz) if dim == 3 else 0
            cx[c] = bcx + (half_c if qx != 0 else -half_c)
            cy[c] = bcy + (half_c if qy != 0 else -half_c)
            cz[c] = (bcz + (half_c if qz != 0 else -half_c)) if dim == 3 else 0.0
            s0_q, t0_q = int(ch_s0[li, q]), int(ch_t0[li, q])
            src_start[c] = s0_q
            src_end[c] = s0_q + ns_q
            tgt_start[c] = t0_q
            tgt_end[c] = t0_q + nt_q


@kernel(non_polyhedral=True)
def tree_gather_soa_knl(
    dim: Int, perm: _Is, x_in: _Rs, y_in: _Rs, z_in: _Rs,
    inv_perm: _Is, x_out: _Rs, y_out: _Rs, z_out: _Rs,
) -> None:
    """Gather SoA coordinates and invert the point permutation in parallel."""
    for i in Fin[_ns]:
        orig = int(perm[i])
        inv_perm[orig] = i
        x_out[i] = x_in[orig]
        y_out[i] = y_in[orig]
        if dim == 3:
            z_out[i] = z_in[orig]


@kernel(non_polyhedral=True)
def tree_colleagues_pass_knl(
    dim: Int, n_ch: Int, b0: Int, n_lv: Int, fill_mode: Int,
    parent: _Ib, children: _Ich, ix: _Ib, iy: _Ib, iz: _Ib,
    col_offs: _Io, col_cnt: _Ib, col_ids: _Ic,
) -> None:
    """Count (``fill_mode=0``) or fill (``fill_mode=1``) same-level colleagues."""
    for li in range(n_lv):
        b = b0 + li
        p, cnt, ob = int(parent[b]), 0, int(col_offs[b])
        bix, biy, biz = int(ix[b]), int(iy[b]), int(iz[b])
        for ci in range(int(col_offs[p]), int(col_offs[p + 1])):
            q = int(col_ids[ci])
            for ch in range(n_ch):
                c = int(children[q, ch])
                if c >= 0 and (
                    abs(int(ix[c]) - bix) <= 1 and abs(int(iy[c]) - biy) <= 1
                    and (dim != 3 or abs(int(iz[c]) - biz) <= 1)
                ):
                    cnt = _record_box_sub(fill_mode, c, ob, cnt, col_ids)
        if fill_mode == 0:
            col_cnt[b] = cnt


@kernel(non_polyhedral=True)
def tree_lists1234_pass_knl(
    dim: Int, n_ch: Int, fill_mode: Int, pow2: _Pow2, parent: _Ib, level: _Ib,
    children: _Ich, is_leaf: _Ib, ix: _Ib, iy: _Ib, iz: _Ib, src_start: _Ib,
    src_end: _Ib, tgt_start: _Ib, tgt_end: _Ib, col_offs: _Io, col_ids: _Ic,
    c1: _Ib, c2: _Ib, c3: _Ib, c4: _Ib, l1_offs: _Io, l2_offs: _Io, l3_offs: _Io,
    l4_offs: _Io, l1_boxes: Arr[Fin[_n1], np.int32],
    l2_boxes: Arr[Fin[_n2], np.int32], l3_boxes: Arr[Fin[_n3], np.int32],
    l4_boxes: Arr[Fin[_n4], np.int32],
) -> None:
    """Count (``fill_mode=0``) or fill (``fill_mode=1``) FMM Lists 1--4."""
    for b in Fin[_nb]:
        n1, n2, n3, n4 = 0, 0, 0, 0
        if int(tgt_end[b]) > int(tgt_start[b]):
            lv, bix, biy, biz = int(level[b]), int(ix[b]), int(iy[b]), int(iz[b])
            o1, o2, o3, o4 = (
                int(l1_offs[b]), int(l2_offs[b]), int(l3_offs[b]), int(l4_offs[b]),
            )
            if lv >= 2:
                par = int(parent[b])
                for ci in range(int(col_offs[par]), int(col_offs[par + 1])):
                    q = int(col_ids[ci])
                    for ch in range(n_ch):
                        c = int(children[q, ch])
                        if c >= 0 and int(src_end[c]) > int(src_start[c]) and (
                            abs(int(ix[c]) - bix) > 1 or abs(int(iy[c]) - biy) > 1
                            or (dim == 3 and abs(int(iz[c]) - biz) > 1)
                        ):
                            n2 = _record_box_sub(fill_mode, c, o2, n2, l2_boxes)
            if lv >= 1:
                anc = int(parent[b])
                plv, pix, piy, piz = (
                    int(level[anc]), int(ix[anc]), int(iy[anc]), int(iz[anc]),
                )
                while anc >= 0:
                    for ci in range(int(col_offs[anc]), int(col_offs[anc + 1])):
                        u = int(col_ids[ci])
                        if (
                            int(is_leaf[u]) == 0
                            or int(src_end[u]) <= int(src_start[u])
                        ):
                            continue
                        ulv, uix, uiy, uiz = (
                            int(level[u]), int(ix[u]), int(iy[u]), int(iz[u]),
                        )
                        if _boxes_adjacent_sub(
                            dim, plv, pix, piy, piz, ulv, uix, uiy, uiz, pow2
                        ) == 0:
                            continue
                        if _boxes_adjacent_sub(
                            dim, lv, bix, biy, biz, ulv, uix, uiy, uiz, pow2
                        ) == 0:
                            n4 = _record_box_sub(fill_mode, u, o4, n4, l4_boxes)
                        elif int(is_leaf[b]) != 0:
                            n1 = _record_box_sub(fill_mode, u, o1, n1, l1_boxes)
                    anc = int(parent[anc])
            if int(is_leaf[b]) != 0:
                stack = local_scratch((512,), np.int32, init=None)
                for ci in range(int(col_offs[b]), int(col_offs[b + 1])):
                    c = int(col_ids[ci])
                    if int(src_end[c]) <= int(src_start[c]):
                        continue
                    if int(is_leaf[c]) != 0:
                        n1 = _record_box_sub(fill_mode, c, o1, n1, l1_boxes)
                    else:
                        sp = _push_children_sub(
                            n_ch, c, children, src_start, src_end, stack, 0
                        )
                        while sp > 0:
                            sp = sp - 1
                            d = int(stack[sp])
                            if _boxes_adjacent_sub(
                                dim, lv, bix, biy, biz, int(level[d]),
                                int(ix[d]), int(iy[d]), int(iz[d]), pow2,
                            ) == 0:
                                n3 = _record_box_sub(fill_mode, d, o3, n3, l3_boxes)
                            elif int(is_leaf[d]) != 0:
                                n1 = _record_box_sub(fill_mode, d, o1, n1, l1_boxes)
                            else:
                                sp = _push_children_sub(
                                    n_ch, d, children, src_start, src_end, stack, sp
                                )
        if fill_mode == 0:
            c1[b] = n1
            c2[b] = n2
            c3[b] = n3
            c4[b] = n4


def _build_adaptive_lir_bundle() -> Any:
    """Compile all 11 verified non-polyhedral adaptive FMM LIR stages in 1 cc."""
    from volumential.fmm._classical_kernels import _lir_2d as _cl2

    w_pt = "each target index i writes disjoint output element i"
    w_lf = "leaf_boxes[li] targets/boxes are disjoint across leaves li"
    w_bx = "boxes b write disjoint CSR slices and target ranges"
    w_lv = "same-level boxes b0 + li partition disjoint point and child slices"
    stages = {
        nm: lt.Schedule(knl).parallelize_disjoint(lv, waive_reason=why)
        for nm, knl, lv, why in (
            ("bessel2d_direct_p2p", _cl2.lir_p2p_2d_yuk, "bi", w_pt),
            ("bessel2d_list1_p2p", _cl2.lir_p2p_2d_helm, "bi", w_lf),
            ("bessel2d_p2m", _cl2.lir_bessel2d_p2m, "li", w_lf),
            ("bessel2d_list3_m2p", _cl2.lir_bessel2d_eval, "bi", w_lf),
            ("bessel2d_list4_p2l", _cl2.lir_bessel2d_list4_p2l, "bi", w_bx),
            ("bessel2d_l2p", _cl2.lir_bessel2d_radial, "idx", w_lf),
            ("tree_level_partition", tree_level_partition_knl, "li", w_lv),
            ("tree_populate_children", tree_populate_children_knl, "li", w_lv),
            ("tree_gather_soa", tree_gather_soa_knl, "i", w_pt),
            ("tree_colleagues_pass", tree_colleagues_pass_knl, "li", w_lv),
            ("tree_lists1234_pass", tree_lists1234_pass_knl, "b", w_bx),
        )
    }
    for omp, native in ((True, True), (False, True), (False, False)):
        try:
            return lt.StageBundle(
                stages, name="volumential_adaptive_lir_v1", openmp=omp, opt_level=3,
                native=native, extra_flags=_BUNDLE_EXTRA_CFLAGS, cache=True,
            ).compile()
        except Exception:
            continue
    return None


def get_adaptive_lir_bundle() -> Any:
    """Return the cached compiled Loopty StageBundle for tree & Bessel2D."""
    if not _LIR_STATE["initialized"]:
        with _LIR_LOCK:
            if not _LIR_STATE["initialized"]:
                _LIR_STATE["bundle"] = _build_adaptive_lir_bundle()
                _LIR_STATE["initialized"] = True
    return _LIR_STATE["bundle"]


__all__ = ["H_QUAD_TABLE", "K_CHEB_TABLE", "POW2_TABLE", "get_adaptive_lir_bundle"]
