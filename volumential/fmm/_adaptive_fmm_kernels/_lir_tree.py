# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false
"""Verified Loopty LIR adaptive tree + Lists 1--4 kernels & StageBundle."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import loopty as lt
import numpy as np
from loopty import (
    Arr,
    Fin,
    Int,
    Real,
    StageBundle,
    StageSpec,
    dims,
    kernel,
    local_scratch,
)

from volumential.fmm._classical_kernels._lir_special import (
    H_QUAD_TABLE,
    K_CHEB_TABLE,
)


POW2_TABLE: np.ndarray = np.array([1 << k for k in range(32)], dtype=np.int64)
POW2_TABLE.setflags(write=False)

_BUNDLE_EXTRA_CFLAGS: tuple[str, ...] = (
    "-fno-wrapv", "-ffp-contract=fast", "-fno-math-errno", "-fno-trapping-math",
)

_nb, _nlv, _nch, _ns, _nt, _np, _no, _nc, _n1, _n2, _n3, _n4 = dims(
    "nb_tr nlv_tr nch_tr ns_tr nt_tr np_tr no_tr nc_tr "
    "n1_tr n2_tr n3_tr n4_tr"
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
    px: _Rp, py: _Rp, perm: _Ip, tmp: _Ip, cnt: _I8, off: _I8,
    ch_p0: _IlvCh, ch_np: _IlvCh, pz: _Rp | None = None,
) -> None:
    """Bin point indices in ``[p0, p1)`` into quadrants/octants of one box."""
    for q in range(8):
        cnt[q] = 0
    for i in range(p0, p1):
        pid = int(perm[i])
        q = (1 if px[pid] >= cbx else 0) + (2 if py[pid] >= cby else 0)
        if pz is not None and dim == 3 and pz[pid] >= cbz:
            q = q + 4
        cnt[q] += 1
    acc = p0
    for q in range(n_ch):
        off[q] = acc
        ch_p0[li, q] = acc
        ch_np[li, q] = cnt[q]
        acc = acc + int(cnt[q])
    for i in range(p0, p1):
        pid = int(perm[i])
        q = (1 if px[pid] >= cbx else 0) + (2 if py[pid] >= cby else 0)
        if pz is not None and dim == 3 and pz[pid] >= cbz:
            q = q + 4
        dst = int(off[q])
        tmp[dst] = pid
        off[q] = dst + 1
    for i in range(p0, p1):
        perm[i] = tmp[i]


_partition_range_2d_sub = _partition_range_sub.specialize(pz=None)
_partition_range_3d_sub = _partition_range_sub.specialize(pz=True)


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
    dim: Int, n_ch: Int, b0: Int, max_leaf_size: Int,
    cx: _Rb, cy: _Rb, cz: _Rb, src_start: _Ib, src_end: _Ib, tgt_start: _Ib,
    tgt_end: _Ib, is_leaf: _Ib, sx: _Rs, sy: _Rs, src_perm: _Is, tmp_src: _Is,
    ch_s0: _IlvCh, ch_ns: _IlvCh, ch_t0: _IlvCh, ch_nt: _IlvCh, n_act: _Ilv,
    sz: _Rs | None = None, tx: _Rt | None = None, ty: _Rt | None = None,
    tz: _Rt | None = None, tgt_perm: _It | None = None, tmp_tgt: _It | None = None,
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
        if sz is not None:
            _partition_range_3d_sub(
                dim, n_ch, li, s0, s1, cbx, cby, cbz,
                sx, sy, src_perm, tmp_src, scnt, soff, ch_s0, ch_ns, sz,
            )
        else:
            _partition_range_2d_sub(
                dim, n_ch, li, s0, s1, cbx, cby, cbz,
                sx, sy, src_perm, tmp_src, scnt, soff, ch_s0, ch_ns,
            )
        if (
            tx is not None and ty is not None
            and tgt_perm is not None and tmp_tgt is not None
        ):
            if tz is not None:
                _partition_range_3d_sub(
                    dim, n_ch, li, t0, t1, cbx, cby, cbz,
                    tx, ty, tgt_perm, tmp_tgt, tcnt, toff, ch_t0, ch_nt, tz,
                )
            else:
                _partition_range_2d_sub(
                    dim, n_ch, li, t0, t1, cbx, cby, cbz,
                    tx, ty, tgt_perm, tmp_tgt, tcnt, toff, ch_t0, ch_nt,
                )
        else:
            for q in range(n_ch):
                ch_t0[li, q] = ch_s0[li, q]
                ch_nt[li, q] = ch_ns[li, q]
                tcnt[q] = scnt[q]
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
    perm: _Is, x_in: _Rs, y_in: _Rs, inv_perm: _Is, x_out: _Rs, y_out: _Rs,
    z_in: _Rs | None = None, z_out: _Rs | None = None,
) -> None:
    """Gather SoA coordinates and invert the point permutation in parallel."""
    for i in Fin[_ns]:
        orig = int(perm[i])
        inv_perm[orig] = i
        x_out[i] = x_in[orig]
        y_out[i] = y_in[orig]
        if z_in is not None and z_out is not None:
            z_out[i] = z_in[orig]


@kernel(non_polyhedral=True)
def tree_colleagues_pass_knl(
    dim: Int, n_ch: Int, b0: Int, n_lv: Int,
    parent: _Ib, children: _Ich, ix: _Ib, iy: _Ib, iz: _Ib,
    col_offs: _Io, col_ids: _Ic, col_cnt: _Ib | None = None,
) -> None:
    """Count (``col_cnt`` present) or fill (``col_cnt=None``) colleagues."""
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
                    if col_cnt is None:
                        col_ids[ob + cnt] = c
                    cnt = cnt + 1
        if col_cnt is not None:
            col_cnt[b] = cnt


@kernel(non_polyhedral=True)
def tree_lists1234_pass_knl(
    dim: Int, n_ch: Int, pow2: _Pow2, parent: _Ib, level: _Ib,
    children: _Ich, is_leaf: _Ib, ix: _Ib, iy: _Ib, iz: _Ib, src_start: _Ib,
    src_end: _Ib, tgt_start: _Ib, tgt_end: _Ib, col_offs: _Io, col_ids: _Ic,
    l1_offs: _Io, l2_offs: _Io, l3_offs: _Io, l4_offs: _Io,
    c1: _Ib | None = None, c2: _Ib | None = None, c3: _Ib | None = None,
    c4: _Ib | None = None, l1_boxes: Arr[Fin[_n1], np.int32] | None = None,
    l2_boxes: Arr[Fin[_n2], np.int32] | None = None,
    l3_boxes: Arr[Fin[_n3], np.int32] | None = None,
    l4_boxes: Arr[Fin[_n4], np.int32] | None = None,
) -> None:
    """Count (``c1..c4`` present) or fill (``l1..l4_boxes`` present) Lists 1--4."""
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
                            if l2_boxes is not None:
                                l2_boxes[o2 + n2] = c
                            n2 = n2 + 1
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
                            if l4_boxes is not None:
                                l4_boxes[o4 + n4] = u
                            n4 = n4 + 1
                        elif int(is_leaf[b]) != 0:
                            if l1_boxes is not None:
                                l1_boxes[o1 + n1] = u
                            n1 = n1 + 1
                    anc = int(parent[anc])
            if int(is_leaf[b]) != 0:
                stack = local_scratch((512,), np.int32, init=None)
                for ci in range(int(col_offs[b]), int(col_offs[b + 1])):
                    c = int(col_ids[ci])
                    if int(src_end[c]) <= int(src_start[c]):
                        continue
                    if int(is_leaf[c]) != 0:
                        if l1_boxes is not None:
                            l1_boxes[o1 + n1] = c
                        n1 = n1 + 1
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
                                if l3_boxes is not None:
                                    l3_boxes[o3 + n3] = d
                                n3 = n3 + 1
                            elif int(is_leaf[d]) != 0:
                                if l1_boxes is not None:
                                    l1_boxes[o1 + n1] = d
                                n1 = n1 + 1
                            else:
                                sp = _push_children_sub(
                                    n_ch, d, children, src_start, src_end, stack, sp
                                )
        if (
            c1 is not None and c2 is not None
            and c3 is not None and c4 is not None
        ):
            c1[b] = n1
            c2[b] = n2
            c3[b] = n3
            c4[b] = n4


def _make_adaptive_lir_bundle() -> StageBundle:
    """Build single-``cc`` ``StageBundle`` for adaptive tree & Bessel2D LIR."""
    from volumential.fmm._classical_kernels import _lir_2d as _cl2

    w_pt = "each target index i writes disjoint output element i"
    w_lf = "leaf_boxes[li] targets/boxes are disjoint across leaves li"
    w_bx = "boxes b write disjoint CSR slices and target ranges"
    w_lv = "same-level boxes b0 + li partition disjoint point and child slices"

    def _par(lv: str, why: str) -> Any:
        return lambda k: lt.Schedule(k).parallelize_disjoint(lv, waive_reason=why)

    k_part_s2 = tree_level_partition_knl.specialize(
        sz=None, tx=None, ty=None, tz=None, tgt_perm=None, tmp_tgt=None,
    )
    k_part_s3 = tree_level_partition_knl.specialize(
        sz=True, tx=None, ty=None, tz=None, tgt_perm=None, tmp_tgt=None,
    )
    k_part_d2 = tree_level_partition_knl.specialize(
        sz=None, tx=True, ty=True, tz=None, tgt_perm=True, tmp_tgt=True,
    )
    k_part_d3 = tree_level_partition_knl.specialize(
        sz=True, tx=True, ty=True, tz=True, tgt_perm=True, tmp_tgt=True,
    )
    k_g2 = tree_gather_soa_knl.specialize(z_in=None, z_out=None)
    k_g3 = tree_gather_soa_knl.specialize(z_in=True, z_out=True)
    k_col_cnt = tree_colleagues_pass_knl.specialize(col_cnt=True)
    k_col_fill = tree_colleagues_pass_knl.specialize(col_cnt=None)
    k_lst_cnt = tree_lists1234_pass_knl.specialize(
        c1=True, c2=True, c3=True, c4=True,
        l1_boxes=None, l2_boxes=None, l3_boxes=None, l4_boxes=None,
    )
    k_lst_fill = tree_lists1234_pass_knl.specialize(
        c1=None, c2=None, c3=None, c4=None,
        l1_boxes=True, l2_boxes=True, l3_boxes=True, l4_boxes=True,
    )
    k_b2_dir = _cl2.lir_p2p_2d_bessel.specialize(
        tgt_boxes=None, tgt_start=None, tgt_end=None,
        src_start=None, src_end=None, pair_offs=None, pair_src=None,
        qr=True, qi=True, dr=True, di=True, out_i=True,
    )
    k_b2_l1 = _cl2.lir_p2p_2d_bessel.specialize(
        tgt_boxes=True, tgt_start=True, tgt_end=True,
        src_start=True, src_end=True, pair_offs=True, pair_src=True,
        qr=True, qi=True, dr=True, di=True, out_i=True,
    )
    k_b2_src = _cl2.lir_bessel2d_src.specialize(
        qr=True, qi=True, dr=True, di=True,
    )
    k_b2_eval = _cl2.lir_bessel2d_eval.specialize(out_i=True)
    specs = {
        nm: StageSpec(knl, schedules={"c": _par(lv, why)})
        for nm, knl, lv, why in (
            ("bessel2d_direct_p2p", k_b2_dir, "bi", w_pt),
            ("bessel2d_list1_p2p", k_b2_l1, "bi", w_lf),
            ("bessel2d_p2m", k_b2_src, "bi", w_lf),
            ("bessel2d_list3_m2p", k_b2_eval, "bi", w_lf),
            ("bessel2d_list4_p2l", k_b2_src, "bi", w_bx),
            ("bessel2d_l2p", k_b2_eval, "bi", w_lf),
            ("tree_level_partition", k_part_d3, "li", w_lv),
            ("tree_level_partition_same_2d", k_part_s2, "li", w_lv),
            ("tree_level_partition_same_3d", k_part_s3, "li", w_lv),
            ("tree_level_partition_diff_2d", k_part_d2, "li", w_lv),
            ("tree_populate_children", tree_populate_children_knl, "li", w_lv),
            ("tree_gather_soa", k_g3, "i", w_pt),
            ("tree_gather_soa_2d", k_g2, "i", w_pt),
            ("tree_colleagues_pass", k_col_cnt, "li", w_lv),
            ("tree_colleagues_fill", k_col_fill, "li", w_lv),
            ("tree_lists1234_pass", k_lst_fill, "b", w_bx),
            ("tree_lists1234_count", k_lst_cnt, "b", w_bx),
        )
    }
    return StageBundle.from_specs(
        specs, name="volumential_adaptive_lir_v2", max_cache_entries=4,
    )


_ADAPTIVE_LIR_BUNDLE: StageBundle = _make_adaptive_lir_bundle()


@lru_cache(maxsize=1)
def get_adaptive_lir_bundle() -> Any:
    """Return the cached compiled Loopty StageBundle for tree & Bessel2D."""
    for omp, native in ((True, True), (False, True), (False, False)):
        try:
            return _ADAPTIVE_LIR_BUNDLE.for_target(
                "c", openmp=omp, opt_level=3, native=native,
                extra_flags=_BUNDLE_EXTRA_CFLAGS, cache=True,
            )
        except Exception:
            continue
    return None


__all__ = ["H_QUAD_TABLE", "K_CHEB_TABLE", "POW2_TABLE", "get_adaptive_lir_bundle"]
