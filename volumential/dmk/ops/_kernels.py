# SPDX-License-Identifier: MIT
"""Loopty ``@kernel`` definitions for DMK plane-wave, SOG, and Laplacian ops."""

from __future__ import annotations

from typing import Any

import loopty as lt
import loopty.math as lm
import numpy as np

from volumential.dmk.ops import _common as _c


_A, _F, _I32, _F32 = lt.Arr, lt.Fin, np.int32, np.float32
_B, _M, _Q, _O, _I = (
    _F[_c.n_boxes], _F[_c.n_m], _F[_c.q_ord], _F[_c.n_outer], _F[_c.n_inner]
)
_R, _P, _T, _V = _F[_c.n_rhs], _F[_c.n_pairs], _F[_c.n_tgt], _c.T_val
_NB, _BM, _BV = _A[_B, _B], _A[_B, _I32], _A[_B, _V]
_MQ, _D2, _CW = _A[_M, _Q, _Q, _V], _A[_Q, _Q, _V], _A[_M, _V]
_Q2, _Q3 = _A[_B, _Q, _Q, _V], _A[_B, _Q, _Q, _Q, _V]
_BQ2, _BQ3 = _A[_B, _R, _Q, _Q, _V], _A[_B, _R, _Q, _Q, _Q, _V]
_SW4, _SW5, _CSW = (
    _A[_B, _O, _Q, _I, _V], _A[_M, _B, _O, _Q, _I, _V], _A[_M, _P, _O, _Q, _I, _V]
)
_CMAT, _PB = _A[_M, _F[_c.n_cases], _Q, _Q, _V], _A[_T, _c.pairs, _F[_c.n_src]]
_P0, _P1, _P2 = (
    _A[_T, _c.pairs, _F[_c.n_sc0]], _A[_T, _c.pairs, _F[_c.n_sc1]],
    _A[_T, _c.pairs, _F[_c.n_sc2]],
)
_S0, _S1, _S2 = (
    _A[_F[_c.n_sc0], _F[_c.nk0], _c.T_shift],
    _A[_F[_c.n_sc1], _F[_c.nk1], _c.T_shift],
    _A[_F[_c.n_sc2], _F[_c.nk2], _c.T_shift],
)
_SHV, _R4, _R3 = (
    _A[_F[_c.n_ax], _c.T_shift], _A[_M, _B, _O, _Q, _V], _A[_B, _O, _Q, _V]
)

def _store(arr: Any, idx: tuple[Any, ...], val: Any, acc: Any) -> None:
    if acc:
        arr[idx] += val
    else:
        arr[idx] = val
def _pw_3pt(v0: Any, sm: Any, vm: Any, hm: Any, sp: Any, vp: Any, hp: Any) -> Any:
    return (v0 + lm.where(hm != 0, sm * vm, _F32(0.0))
            + lm.where(hp != 0, sp * vp, _F32(0.0)))
def _sog_3nbr(
    a0: Any, am: Any, ap: Any, x0: Any, xm: Any, xp: Any, hm: Any, hp: Any
) -> Any:
    return (a0 * x0 + lm.where(hm != 0, am * xm, _F32(0.0))
            + lm.where(hp != 0, ap * xp, _F32(0.0)))
def _xi(x: Any, m: Any, b: Any, o: Any, p: Any, r: Any, is_f: bool) -> Any:
    return x[b, o, p, r] if is_f else x[m, b, o, p, r]
def _fin(fn: Any, name: str, doc: str, ann: dict[str, Any]) -> Any:
    fn.__name__, fn.__doc__, fn.__annotations__ = name, doc, ann
    return lt.kernel(fn)
def _mk_pw_col(dim: int, batch: bool) -> Any:
    kd = (_F[_c.nk0], _F[_c.nk1]) + ((_F[_c.nk2],) if dim == 3 else ())
    rd = (_R,) if batch else ()
    st = _A[(_F[_c.n_src], *rd, _F[_c.n_in], *kd, _c.T_src)]
    sy = _A[(_F[_c.n_out], _F[_c.n_in], *kd, _c.T_sym)]
    ot = _A[(_T, *rd, _F[_c.n_out], *kd, _c.T_out)]
    def _go(src: Any, sym: Any, sh: tuple[Any, ...], pb: Any, ps: tuple[Any, ...],
            out: Any, acc: Any) -> None:
        def _v(bt: Any, rt: tuple[Any, ...], co: Any, kt: tuple[Any, ...]) -> Any:
            return lt.reduce_sum(
                sym[(co, ci, *kt)] * lt.reduce_sum(
                    (sh[0][ps[0][bt, p], kt[0]] * sh[1][ps[1][bt, p], kt[1]]
                     * (sh[2][ps[2][bt, p], kt[2]] if dim == 3 else 1))
                    * src[(pb[bt, p], *rt, ci, *kt)] for p in pb.dom[bt]
                ) for ci in sym.dom[co])
        if dim == 2 and not batch:
            for bt, co, k0, k1 in out.dom:
                _store(out, (bt, co, k0, k1), _v(bt, (), co, (k0, k1)), acc)
        elif dim == 3 and not batch:
            for bt, co, k0, k1, k2 in out.dom:
                _store(out, (bt, co, k0, k1, k2), _v(bt, (), co, (k0, k1, k2)), acc)
        elif dim == 2:
            for bt, r, co, k0, k1 in out.dom:
                _store(out, (bt, r, co, k0, k1), _v(bt, (r,), co, (k0, k1)), acc)
        else:
            for bt, r, co, k0, k1, k2 in out.dom:
                _store(out, (bt, r, co, k0, k1, k2),
                       _v(bt, (r,), co, (k0, k1, k2)), acc)
    nm = f"pw_colleague_translate_{dim}d{'_batch' if batch else ''}_kernel"
    base = {"src_pw": st, "symbol": sy, "shift0": _S0, "shift1": _S1}
    if dim == 2:
        def _f2(src_pw, symbol, shift0, shift1, pair_sbox, pair_sid0, pair_sid1,
                out_pw, *, accumulate=False):
            _go(src_pw, symbol, (shift0, shift1), pair_sbox,
                (pair_sid0, pair_sid1), out_pw, accumulate)
        return _fin(_f2, nm, f"{dim}D CSR colleague PW.", {
            **base, "pair_sbox": _PB, "pair_sid0": _P0, "pair_sid1": _P1,
            "out_pw": ot, "accumulate": lt.Const[bool]})
    def _f3(src_pw, symbol, shift0, shift1, shift2, pair_sbox, pair_sid0,
            pair_sid1, pair_sid2, out_pw, *, accumulate=False):
        _go(src_pw, symbol, (shift0, shift1, shift2), pair_sbox,
            (pair_sid0, pair_sid1, pair_sid2), out_pw, accumulate)
    return _fin(_f3, nm, f"{dim}D CSR colleague PW.", {
        **base, "shift2": _S2, "pair_sbox": _PB, "pair_sid0": _P0, "pair_sid1": _P1,
        "pair_sid2": _P2, "out_pw": ot, "accumulate": lt.Const[bool]})
def _mk_pw_shift(sliced: bool) -> Any:
    bi, bd = (_F[_c.n_in_boxes], _F[_c.n_out_boxes]) if sliced else (_B, _B)
    nb, bm = _A[bd, bi], _A[bd, _I32]
    pi_t = _A[bi, _F[_c.n_ch_outer], _F[_c.n_ax], _I, _c.T_src]
    po_t = _A[bd, _F[_c.n_ch_outer], _F[_c.n_ax], _I, _c.T_out]
    def _body(pi: Any, po: Any, sm: Any, sp: Any, ns: Any, nm: Any, hm: Any,
              np_: Any, hp: Any) -> None:
        for b, bo, k_ax, r in po.dom:
            po[b, bo, k_ax, r] = _pw_3pt(
                pi[ns[b] if sliced else b, bo, k_ax, r], sm[k_ax],
                pi[nm[b], bo, k_ax, r], hm[b], sp[k_ax],
                pi[np_[b], bo, k_ax, r], hp[b])
    if sliced:
        def _fs(pw_in, pw_out, shift_minus, shift_plus, nbr_self, nbr_minus,
                has_minus, nbr_plus, has_plus):
            _body(pw_in, pw_out, shift_minus, shift_plus, nbr_self, nbr_minus,
                  has_minus, nbr_plus, has_plus)
        return _fin(_fs, "pw_axis_shift_slice_kernel", "Sliced PW shift.", {
            "pw_in": pi_t, "pw_out": po_t, "shift_minus": _SHV, "shift_plus": _SHV,
            "nbr_self": nb, "nbr_minus": nb, "has_minus": bm,
            "nbr_plus": nb, "has_plus": bm})
    def _fn(pw_in, pw_out, shift_minus, shift_plus, nbr_minus, has_minus,
            nbr_plus, has_plus):
        _body(pw_in, pw_out, shift_minus, shift_plus, None, nbr_minus,
              has_minus, nbr_plus, has_plus)
    return _fin(_fn, "pw_axis_shift_kernel", "3-point PW shift.", {
        "pw_in": pi_t, "pw_out": po_t, "shift_minus": _SHV, "shift_plus": _SHV,
        "nbr_minus": nb, "has_minus": bm, "nbr_plus": nb, "has_plus": bm})
def _mk_pw_shift_sym(batch: bool) -> Any:
    rd = (_R,) if batch else ()
    def _fn(pw_in, symbol, pw_out, shift_minus, shift_plus, nbr_minus,
            has_minus, nbr_plus, has_plus, *, accumulate=False):
        def _s(b: Any, rt: tuple[Any, ...], co: Any, o: Any, k: Any) -> None:
            v = lt.reduce_sum(
                symbol[co, ci, o, k] * _pw_3pt(
                    pw_in[(b, *rt, ci, o, k)], shift_minus[k],
                    pw_in[(nbr_minus[b], *rt, ci, o, k)], has_minus[b],
                    shift_plus[k], pw_in[(nbr_plus[b], *rt, ci, o, k)], has_plus[b],
                ) for ci in symbol.dom[co])
            _store(pw_out, (b, *rt, co, o, k), v, accumulate)
        if batch:
            for b, r, co, o, k_ax in pw_out.dom:
                _s(b, (r,), co, o, k_ax)
        else:
            for b, co, o, k_ax in pw_out.dom:
                _s(b, (), co, o, k_ax)
    nm = f"pw_axis_shift_symbol{'_batch' if batch else ''}_kernel"
    return _fin(_fn, nm, "Fuse PW shift + symbol.", {
        "pw_in": _A[(_B, *rd, _F[_c.n_in], _O, _F[_c.n_ax], _c.T_src)],
        "symbol": _A[_F[_c.n_out], _F[_c.n_in], _O, _F[_c.n_ax], _c.T_sym],
        "pw_out": _A[(_B, *rd, _F[_c.n_out], _O, _F[_c.n_ax], _c.T_out)],
        "shift_minus": _SHV, "shift_plus": _SHV, "nbr_minus": _NB,
        "has_minus": _BM, "nbr_plus": _NB, "has_plus": _BM,
        "accumulate": lt.Const[bool]})
def _mk_sog_sweep(is_dir: bool, is_first: bool) -> Any:
    xt = _SW4 if is_first else _SW5
    mid, st = ("sog" if is_dir else "sog_self"), ("first" if is_first else "mid")
    nm = f"box_dmk_{mid}_sweep_{st}_kernel"
    if is_dir:
        def _fd(x_in, a0, am, ap, nbr_minus, has_minus, nbr_plus, has_plus, x_out):
            for m, bt, o, i, r in x_out.dom:
                x_out[m, bt, o, i, r] = lt.reduce_sum(
                    _sog_3nbr(
                        a0[m, i, p], am[m, i, p], ap[m, i, p],
                        _xi(x_in, m, bt, o, p, r, is_first),
                        _xi(x_in, m, nbr_minus[bt], o, p, r, is_first),
                        _xi(x_in, m, nbr_plus[bt], o, p, r, is_first),
                        has_minus[bt], has_plus[bt],
                    ) for p in a0.dom[m, i])
        return _fin(_fd, nm, f"SOG {mid} {st}.", {
            "x_in": xt, "a0": _MQ, "am": _MQ, "ap": _MQ, "nbr_minus": _NB,
            "has_minus": _BM, "nbr_plus": _NB, "has_plus": _BM, "x_out": _SW5})
    def _fs(x_in, a0, x_out):
        for m, bt, o, i, r in x_out.dom:
            x_out[m, bt, o, i, r] = lt.reduce_sum(
                a0[m, i, p] * _xi(x_in, m, bt, o, p, r, is_first)
                for p in a0.dom[m, i])
    return _fin(_fs, nm, f"SOG {mid} {st}.", {"x_in": xt, "a0": _MQ, "x_out": _SW5})
def _mk_sog_red(is_dir: bool) -> Any:
    if is_dir:
        def _fd(x_in, a0, am, ap, c_weights, nbr_minus, has_minus, nbr_plus,
                has_plus, x_out, *, accumulate=False):
            for bt, o, i in x_out.dom:
                tot = lt.reduce_sum(
                    c_weights[m] * _sog_3nbr(
                        a0[m, p, i], am[m, p, i], ap[m, p, i], x_in[m, bt, o, p],
                        x_in[m, nbr_minus[bt], o, p], x_in[m, nbr_plus[bt], o, p],
                        has_minus[bt], has_plus[bt],
                    ) for m in c_weights.dom for p in a0.dom[m])
                _store(x_out, (bt, o, i), tot, accumulate)
        return _fin(_fd, "box_dmk_sog_reduce_kernel", "SOG reduce.", {
            "x_in": _R4, "a0": _MQ, "am": _MQ, "ap": _MQ, "c_weights": _CW,
            "nbr_minus": _NB, "has_minus": _BM, "nbr_plus": _NB, "has_plus": _BM,
            "x_out": _R3, "accumulate": lt.Const[bool]})
    def _fs(x_in, a0, c_weights, x_out, *, accumulate=False):
        for bt, o, i in x_out.dom:
            tot = lt.reduce_sum(
                c_weights[m] * a0[m, p, i] * x_in[m, bt, o, p]
                for m in c_weights.dom for p in a0.dom[m])
            _store(x_out, (bt, o, i), tot, accumulate)
    return _fin(_fs, "box_dmk_sog_self_reduce_kernel", "SOG self reduce.", {
        "x_in": _R4, "a0": _MQ, "c_weights": _CW, "x_out": _R3,
        "accumulate": lt.Const[bool]})
def _mk_csr_sweep(is_first: bool) -> Any:
    pm = _A[_P, _F[_c.n_cases]]
    if is_first:
        def _ff(x_in, mats_1d, pair_mat_id, pair_sbox, x_out):
            for m, p_idx, o, i, r in x_out.dom:
                x_out[m, p_idx, o, i, r] = lt.reduce_sum(
                    mats_1d[m, pair_mat_id[p_idx], i, p]
                    * x_in[pair_sbox[p_idx], o, p, r]
                    for p in x_out.dom[m, p_idx, o])
        return _fin(_ff, "box_dmk_csr_sog_axis_first_kernel", "CSR SOG first.", {
            "x_in": _SW4, "mats_1d": _CMAT, "pair_mat_id": pm,
            "pair_sbox": _A[_P, _B], "x_out": _CSW})
    def _fm(x_in, mats_1d, pair_mat_id, x_out):
        for m, p_idx, o, i, r in x_out.dom:
            x_out[m, p_idx, o, i, r] = lt.reduce_sum(
                mats_1d[m, pair_mat_id[p_idx], i, p] * x_in[m, p_idx, o, p, r]
                for p in x_out.dom[m, p_idx, o])
    return _fin(_fm, "box_dmk_csr_sog_axis_mid_kernel", "CSR SOG mid.", {
        "x_in": _CSW, "mats_1d": _CMAT, "pair_mat_id": pm, "x_out": _CSW})
def _mk_lap(dim: int, batch: bool, add_self: bool) -> Any:
    at = {(2, False): _Q2, (3, False): _Q3, (2, True): _BQ2, (3, True): _BQ3}[
        (dim, batch)]
    def _run(xi: Any, d2: Any, ih2: Any, gl: Any, gs: Any, lo: Any, uo: Any) -> None:
        def _go(pre: tuple[Any, ...], ks: tuple[Any, ...]) -> None:
            v = (lt.reduce_sum(d2[ks[0], p0] * xi[(*pre, p0, *ks[1:])]
                               for p0 in d2.dom[ks[0]])
                 + lt.reduce_sum(d2[ks[1], p1] * xi[(*pre, ks[0], p1, *ks[2:])]
                                 for p1 in d2.dom[ks[1]]))
            if dim == 3:
                v = v + lt.reduce_sum(d2[ks[2], p2] * xi[(*pre, ks[0], ks[1], p2)]
                                      for p2 in d2.dom[ks[2]])
            idx, bt, lap = (*pre, *ks), pre[0], ih2[pre[0]] * v
            lo[idx] = lap
            uo[idx] += (gs[bt] * xi[idx] + gl[bt] * lap
                        if gs is not None else gl[bt] * lap)
        if dim == 2 and not batch:
            for bt, i0, i1 in lo.dom:
                _go((bt,), (i0, i1))
        elif dim == 3 and not batch:
            for bt, i0, i1, i2 in lo.dom:
                _go((bt,), (i0, i1, i2))
        elif dim == 2:
            for bt, r, i0, i1 in lo.dom:
                _go((bt, r), (i0, i1))
        else:
            for bt, r, i0, i1, i2 in lo.dom:
                _go((bt, r), (i0, i1, i2))
    nm = f"box_dmk_laplacian_{dim}d{'_batch' if batch else ''}_" \
         f"{'self' if add_self else 'step'}_kernel"
    base = {"x_in": at, "d2": _D2, "inv_h2": _BV, "gamma_lap": _BV}
    if add_self:
        def _fs(x_in, d2, inv_h2, gamma_lap, gamma_self, lap_out, u_out):
            _run(x_in, d2, inv_h2, gamma_lap, gamma_self, lap_out, u_out)
        return _fin(_fs, nm, f"{dim}D leaf Laplacian.", {
            **base, "gamma_self": _BV, "lap_out": at, "u_out": at})
    def _ft(x_in, d2, inv_h2, gamma_lap, lap_out, u_out):
        _run(x_in, d2, inv_h2, gamma_lap, None, lap_out, u_out)
    return _fin(_ft, nm, f"{dim}D leaf Laplacian.", {
        **base, "lap_out": at, "u_out": at})
def _mk_scaled_add(batch: bool) -> Any:
    if batch:
        at = _A[_B, _R, _F[_c.n_q], _V]
        def _fb(x_in, gamma0, u_out):
            for bt, r, ni in u_out.dom:
                u_out[bt, r, ni] += gamma0[bt] * x_in[bt, r, ni]
        return _fin(_fb, "box_dmk_scaled_add_batch_kernel", "Scaled add batch.",
                    {"x_in": at, "gamma0": _BV, "u_out": at})
    at = _A[_B, _F[_c.n_q], _V]
    def _fs(n_q, x_in, gamma0, u_out):
        for bt, ni in u_out.dom:
            u_out[bt, ni] += gamma0[bt] * x_in[bt, ni]
    return _fin(_fs, "box_dmk_scaled_add_kernel", "Scaled add.",
                {"n_q": lt.Nat, "x_in": at, "gamma0": _BV, "u_out": at})

pw_colleague_translate_2d_kernel = _mk_pw_col(2, False)
pw_colleague_translate_3d_kernel = _mk_pw_col(3, False)
pw_colleague_translate_2d_batch_kernel = _mk_pw_col(2, True)
pw_colleague_translate_3d_batch_kernel = _mk_pw_col(3, True)
pw_axis_shift_kernel = _mk_pw_shift(False)
pw_axis_shift_slice_kernel = _mk_pw_shift(True)
pw_axis_shift_symbol_kernel = _mk_pw_shift_sym(False)
pw_axis_shift_symbol_batch_kernel = _mk_pw_shift_sym(True)
box_dmk_sog_sweep_first_kernel = _mk_sog_sweep(True, True)
box_dmk_sog_sweep_mid_kernel = _mk_sog_sweep(True, False)
box_dmk_sog_self_sweep_first_kernel = _mk_sog_sweep(False, True)
box_dmk_sog_self_sweep_mid_kernel = _mk_sog_sweep(False, False)
box_dmk_sog_reduce_kernel = _mk_sog_red(True)
box_dmk_sog_self_reduce_kernel = _mk_sog_red(False)
box_dmk_csr_sog_axis_first_kernel = _mk_csr_sweep(True)
box_dmk_csr_sog_axis_mid_kernel = _mk_csr_sweep(False)
box_dmk_laplacian_2d_self_kernel = _mk_lap(2, False, True)
box_dmk_laplacian_2d_step_kernel = _mk_lap(2, False, False)
box_dmk_laplacian_3d_self_kernel = _mk_lap(3, False, True)
box_dmk_laplacian_3d_step_kernel = _mk_lap(3, False, False)
box_dmk_laplacian_2d_batch_self_kernel = _mk_lap(2, True, True)
box_dmk_laplacian_2d_batch_step_kernel = _mk_lap(2, True, False)
box_dmk_laplacian_3d_batch_self_kernel = _mk_lap(3, True, True)
box_dmk_laplacian_3d_batch_step_kernel = _mk_lap(3, True, False)
box_dmk_scaled_add_kernel = _mk_scaled_add(False)
box_dmk_scaled_add_batch_kernel = _mk_scaled_add(True)

@lt.kernel
def split_optional_index_kernel(
    raw_idx: _A[_B, _c.T_idx], safe_idx: _BM, has_nbr: _BM
):
    """Split sentinel ``-1`` neighbor indices into clamped indices and 0/1 mask."""
    for b in raw_idx.dom:
        safe_idx[b] = lm.where(raw_idx[b] >= 0, raw_idx[b], _I32(0))
        has_nbr[b] = lm.where(raw_idx[b] >= 0, _I32(1), _I32(0))
@lt.kernel
def scale_sog_mats_kernel(a0: _MQ, c_weights: _CW, out: _MQ):
    """Scale per-mode 1D SOG matrices: ``out[m, i, j] = c_weights[m] * a0[...]``."""
    for m, i, j in out.dom:
        out[m, i, j] = c_weights[m] * a0[m, i, j]
@lt.kernel
def dmk_verify_uniform_leaf_axis_kernel(
    n_q: lt.Nat, src_ax_2d: _A[_B, _F[_c.n_q], _c.T_src], leaf_block: _NB,
    perm0: _A[_F[_c.n_q], _F[_c.n_q]], leaf_center_ax: _A[_B, np.float64],
    leaf_inv_half_ext: _A[_B, np.float64], ref_nodes_ax: _A[_F[_c.n_q], np.float64],
    bad_counts: _BM, tol2: np.float64,
):
    """Count per-leaf coordinate mismatches along one axis against *perm0*."""
    for b in bad_counts.dom:
        blk, c_ax, inv_h = leaf_block[b], leaf_center_ax[b], leaf_inv_half_ext[b]
        bad_counts[b] = lt.reduce_sum(
            lm.where(
                ((src_ax_2d[blk, perm0[k]] - c_ax) * inv_h - ref_nodes_ax[k])
                * ((src_ax_2d[blk, perm0[k]] - c_ax) * inv_h - ref_nodes_ax[k])
                > tol2, _I32(1), _I32(0),
            ) for k in perm0.dom)
@lt.kernel
def dmk_fill_uniform_leaf_gather_kernel(
    n_q: lt.Nat, leaf_starts: _A[_B, _c.T_idx], perm0: _A[_F[_c.n_q], _c.T_idx],
    gather_idx: _A[_B, _F[_c.n_q], _c.T_idx],
):
    """Fill ``gather_idx[b, k] = leaf_starts[b] + perm0[k]`` directly on device."""
    for b in gather_idx.dom:
        beg = leaf_starts[b]
        for k in gather_idx.dom[b]:
            gather_idx[b, k] = beg + perm0[k]
@lt.kernel
def dmk_fill_contiguous_leaf_weights_kernel(
    n_q: lt.Nat, dfs_leaf_scales: _BV, w_raw_order: _A[_F[_c.n_q], _V],
    out_weights_2d: _A[_B, _F[_c.n_q], _V],
):
    """Fill contiguous DFS-ordered tree quadrature weights on device."""
    for b in out_weights_2d.dom:
        sc = dfs_leaf_scales[b]
        for k in out_weights_2d.dom[b]:
            out_weights_2d[b, k] = sc * w_raw_order[k]
@lt.kernel
def dmk_permute_channels_kernel(
    src: _A[_F[_c.n_ch], _F[_c.n_pts], _V], perm: _A[_F[_c.n_pts], _F[_c.n_pts]],
    out: _A[_F[_c.n_ch], _F[_c.n_pts], _V],
):
    """Permute ``(n_ch, n_pts)`` along axis 1: ``out[c, i] = src[c, perm[i]]``."""
    for c, i in out.dom:
        out[c, i] = src[c, perm[i]]
@lt.kernel
def box_dmk_csr_sog_reduce_kernel(
    n_m: lt.Nat, pair_vals: _A[_M, _P, _F[_c.n_q], _V],
    lev_weights: _A[_M, _F[_c.n_levs], _V], pair_ids: _A[_B, _c.pairs, _P],
    pair_lev: _A[_B, _c.pairs, _F[_c.n_levs]], x_out: _A[_B, _F[_c.n_q], _V], *,
    accumulate: lt.Const[bool] = False,
):
    """Count-free CSR reduction over List 1 pairs and Gaussian modes."""
    for bt, ni in x_out.dom:
        val = lt.reduce_sum(
            lev_weights[m, pair_lev[bt, p]] * pair_vals[m, pair_ids[bt, p], ni]
            for p in pair_ids.dom[bt] for m in lev_weights.dom)
        _store(x_out, (bt, ni), val, accumulate)
@lt.kernel
def box_dmk_sog_self_2d_fused_kernel(
    x_in: _Q2, a0: _MQ, c_weights: _CW, x_out: _Q2, *,
    q_ord: lt.Const[int] = 8, accumulate: lt.Const[bool] = False,
):
    """Fused single-kernel 2D self-only Box-DMK SOG using L1 scratch."""
    for bt in x_out.dom:
        if not accumulate:
            for z0, z1 in x_out.dom[bt]:
                x_out[bt, z0, z1] = 0.0
        for m in c_weights.dom:
            t0 = lt.scratch((q_ord, q_ord), like=x_in)
            for j0, i1 in t0.dom:
                t0[j0, i1] = lt.reduce_sum(
                    x_in[bt, j0, j1] * a0[m, i1, j1] for j1 in a0.dom[m, i1])
            for i0 in x_out.dom[bt]:
                for j0_r in a0.dom[m, i0]:
                    for i1_r in x_out.dom[bt, i0]:
                        x_out[bt, i0, i1_r] += (
                            c_weights[m] * a0[m, i0, j0_r] * t0[j0_r, i1_r])
@lt.kernel
def box_dmk_sog_self_3d_fused_kernel(
    x_in: _Q3, a0: _MQ, c_weights: _CW, x_out: _Q3, *,
    q_ord: lt.Const[int] = 8, accumulate: lt.Const[bool] = False,
    transposed_a0: lt.Const[bool] = False,
):
    """Fused single-kernel 3D self-only Box-DMK SOG across all modes."""
    if transposed_a0:
        for bt in x_out.dom:
            acc = lt.scratch((q_ord, q_ord, q_ord), like=x_out)
            for i1_z, i2_z, i0_z in acc.dom:
                acc[i1_z, i2_z, i0_z] = 0.0
            for m in c_weights.dom:
                for j0 in a0.dom[m]:
                    t0 = lt.scratch((q_ord, q_ord + 1), like=x_in)
                    v_buf = lt.scratch((q_ord, q_ord + 1), like=x_in)
                    for j1_a in a0.dom[m]:
                        for i2_a in a0.dom[m, j0]:
                            t0[j1_a, i2_a] = lt.reduce_sum(
                                x_in[bt, j0, j1_a, j2] * a0[m, j2, i2_a]
                                for j2 in a0.dom[m])
                    for i1_v in a0.dom[m]:
                        for i2_v in a0.dom[m, j0]:
                            v_buf[i1_v, i2_v] = lt.reduce_sum(
                                t0[j1_b, i2_v] * a0[m, j1_b, i1_v]
                                for j1_b in a0.dom[m])
                    for i1_c, i2_c, i0_c in acc.dom:
                        acc[i1_c, i2_c, i0_c] += (
                            c_weights[m] * a0[m, j0, i0_c] * v_buf[i1_c, i2_c])
            for i1_w, i2_w, i0_w in acc.dom:
                _store(x_out, (bt, i0_w, i1_w, i2_w),
                       acc[i1_w, i2_w, i0_w], accumulate)
    else:
        for bt in x_out.dom:
            if not accumulate:
                for z0, z1, z2 in x_out.dom[bt]:
                    x_out[bt, z0, z1, z2] = 0.0
            for m in c_weights.dom:
                t0 = lt.scratch((q_ord, q_ord, q_ord), like=x_in)
                t1 = lt.scratch((q_ord, q_ord, q_ord), like=x_in)
                for j0, j1, k2 in t0.dom:
                    t0[j0, j1, k2] = lt.reduce_sum(
                        x_in[bt, j0, j1, j2] * a0[m, k2, j2] for j2 in a0.dom[m, k2])
                for j0_z, i1_z, i2_z in t1.dom:
                    t1[j0_z, i1_z, i2_z] = 0.0
                for j0_m, i1_m in t1.dom:
                    for j1_r in a0.dom[m, i1_m]:
                        for i2_m in t1.dom[j0_m, i1_m]:
                            t1[j0_m, i1_m, i2_m] += (
                                a0[m, i1_m, j1_r] * t0[j0_m, j1_r, i2_m])
                for i0 in x_out.dom[bt]:
                    for j0_r in a0.dom[m, i0]:
                        for i1, i2 in x_out.dom[bt, i0]:
                            x_out[bt, i0, i1, i2] += (
                                c_weights[m] * a0[m, i0, j0_r] * t1[j0_r, i1, i2])
