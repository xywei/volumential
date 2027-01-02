# SPDX-License-Identifier: MIT
"""Loopty ``@kernel`` definitions for fast symmetric PW, FP16, and octant DMK ops."""

from __future__ import annotations

from typing import Any

import loopty as lt
import loopty.math as lm
import numpy as np


T_val = lt.DType("T_val", default=lt.Real, kind="inexact")
T_cplx = lt.DType("T_cplx", default=lt.Real, kind="inexact")
T_idx = lt.DType("T_idx", default=lt.Int, kind="integer")
nb, n_outer, n_inner, n_in, n_out = lt.dims("nb n_outer n_inner n_in n_out")
n_p, n_pe, n_po, n_nh, n_full = lt.dims("n_p n_pe n_po n_nh n_full")
n_sel, n_dst, n_src, n_ch, n_q, n_pts = lt.dims("n_sel n_dst n_src n_ch n_q n_pts")
n_m, q_ord = lt.dims("n_m q_ord")
_CPU_SYM_PW_SCRATCH_CAP = 128 * 1024
_A, _F, _D, _F32, _U16 = lt.Arr, lt.Fin, lt.Distinct, np.float32, np.uint16
_B, _C, _P, _Q, _O, _I = (
    _F[nb], _F[n_ch], _F[n_p], _F[q_ord], _F[n_outer], _F[n_inner]
)
_NH, _FL, _S = _F[n_nh], _F[n_full], _F[n_src]
_OctP = _A[_B, _C, _F[2], _P, _F[2], _P, _F[2], _P, T_val]
_OctP32 = _A[_B, _C, _F[2], _P, _F[2], _P, _F[2], _P, _F32]
_OctQ = _A[_B, _C, _F[2], _Q, _F[2], _Q, _F[2], _Q, T_val]
_OctQ32 = _A[_B, _C, _F[2], _Q, _F[2], _Q, _F[2], _Q, _F32]
_P3, _P4 = _A[_B, _P, _FL, _NH, T_val], _A[_B, _O, _P, _I, T_val]
_F4, _FC4 = _A[_B, _O, _FL, _I, T_val], _A[_B, _O, _FL, _I, T_cplx]
_C3 = _A[_B, _FL, _FL, _NH, T_cplx]
_Gidx, _Lbits = _A[_B, _F[8], _Q, _Q, _Q, _F[n_pts]], _A[_S, _C, _Q, _Q, _Q, _U16]
_CM, _SM = _A[_NH, _F[n_pe], T_val], _A[_NH, _F[n_po], T_val]
_CI, _SI = _A[_F[n_pe], _NH, T_val], _A[_F[n_po], _NH, T_val]
_SYM_KW = dict.fromkeys(("n_p", "n_pe", "n_po", "n_nh", "n_full"), lt.Const[int])

def _scr2(sh: tuple[Any, ...], like: Any) -> tuple[Any, Any]:
    return lt.scratch(sh, like=like), lt.scratch(sh, like=like)
def _pm(a: Any, b: Any, e: bool) -> Any:
    return a + b if e else a - b
def _oct_idx(idx: Any) -> tuple[Any, Any, Any, Any]:
    return idx // 8, idx % 2, (idx // 2) % 2, (idx // 4) % 2
def _fin(fn: Any, name: str, doc: str, ann: dict[str, Any]) -> Any:
    fn.__name__, fn.__doc__, fn.__annotations__ = name, doc, ann
    return lt.kernel(fn)
def _decode_fp16_bits(bits: Any, scale: Any) -> Any:
    s, e = lm.rshift(bits, _U16(15)), lm.bit_and(lm.rshift(bits, _U16(10)), _U16(31))
    m = lm.bit_and(bits, _U16(1023))
    mag = lm.where(
        e > _U16(0),
        (_F32(1.0) + m * _F32(1.0 / 1024.0)) * lm.exp2(e - _F32(15.0)),
        m * _F32(1.0 / 16777216.0),
    )
    return mag * lm.where(s != _U16(0), _F32(0.0) - scale, scale)
def _encode_fp16_bits_from_scratch(e_tmp: Any) -> Any:
    v, ec = e_tmp[0], e_tmp[2]
    av, sf = lm.abs(v), lm.where(v < _F32(0.0), _F32(32768.0), _F32(0.0))
    is_n = av >= _F32(6.103515625e-5)
    ms = lm.where(is_n, av, _F32(1.0)) * lm.exp2(_F32(0.0) - ec) - _F32(1.0)
    mf = lm.floor(ms * _F32(1024.0) + _F32(0.5))
    return lm.rint(sf + lm.where(
        is_n, (ec + _F32(15.0)) * _F32(1024.0) + mf,
        lm.floor(av * _F32(16777216.0) + _F32(0.5)),
    ))
def _enc_fp16(val: Any, inv_s: Any) -> Any:
    et = lt.scratch((3,), _F32)
    et[0] = val * inv_s
    av = lm.abs(et[0])
    et[1] = lm.floor(lm.log2(lm.where(av >= _F32(6.103515625e-5), av, _F32(1.0))))
    et[2] = lm.where(
        et[1] < _F32(-14.0), _F32(-14.0),
        lm.where(et[1] > _F32(0.0), _F32(0.0), et[1]),
    )
    return _encode_fp16_bits_from_scratch(et)
def _fp16_v(val: Any, bits: Any, sc: Any, acc: Any) -> Any:
    return val + _decode_fp16_bits(bits, sc) if acc else val
def _fp16_inv(mx: Any) -> Any:
    return lm.where(mx > _F32(0.0), _F32(1.0) / mx, _F32(0.0))
def _store(arr: Any, idx: tuple[Any, ...], val: Any, acc: Any) -> None:
    if acc:
        arr[idx] += val
    else:
        arr[idx] = val
def _sym_store(
    out: Any, p: tuple[Any, ...], m: tuple[Any, ...],
    vp: Any, vm: Any, pe: Any, n_po_v: Any, acc: Any,
) -> None:
    _store(out, p, vp, acc)
    if pe < n_po_v:
        _store(out, m, vm, acc)
def _sym_bfly(
    cr: Any, ci: Any, sr: Any, si: Any, or_: Any, oi: Any,
    ip: tuple[Any, ...], im: tuple[Any, ...], cond: Any, cplx: bool,
) -> None:
    if cplx:
        or_[ip] = (cr - si) + 1j * (ci + sr)
        if cond:
            or_[im] = (cr + si) + 1j * (ci - sr)
    else:
        or_[ip], oi[ip] = cr - si, ci + sr
        if cond:
            or_[im], oi[im] = cr + si, ci - sr
def _sym_4sum(mc: Any, ms: Any, row: Any, fre: Any, fim: Any) -> Any:
    return (
        lt.let(lt.reduce_sum(mc[row, k] * fre(k, True) for k in mc.dom[row])),
        lt.let(lt.reduce_sum(mc[row, k] * fim(k, True) for k in mc.dom[row])),
        lt.let(lt.reduce_sum(ms[row, k] * fre(k, False) for k in ms.dom[row])),
        lt.let(lt.reduce_sum(ms[row, k] * fim(k, False) for k in ms.dom[row])),
    )
def _cpu_emit(
    mc: Any, ms: Any, er: Any, ei: Any, or_: Any, oi: Any, k2_d: Any, nh: Any,
    like: Any, out_r: Any, out_i: Any, mk_p: Any, mk_m: Any, cond: Any, cplx: bool,
) -> None:
    for row in mc.dom:
        cr, ci = _scr2((nh,), like)
        sr, si = _scr2((nh,), like)
        for k0 in k2_d:
            cr[k0], ci[k0], sr[k0], si[k0] = 0.0, 0.0, 0.0, 0.0
        for pe in mc.dom[row]:
            cv = mc[row, pe]
            for k1 in k2_d:
                cr[k1], ci[k1] = cr[k1] + cv * er[pe, k1], ci[k1] + cv * ei[pe, k1]
        for po in ms.dom[row]:
            sv = ms[row, po]
            for k2 in k2_d:
                sr[k2], si[k2] = sr[k2] + sv * or_[po, k2], si[k2] + sv * oi[po, k2]
        for k in k2_d:
            _sym_bfly(cr[k], ci[k], sr[k], si[k], out_r, out_i,
                      mk_p(row, k), mk_m(row, k), cond(row), cplx)
def _fold_p2pw(
    d_pe: Any, d_po: Any, k_d: Any, npe: Any, npo: Any, nh: Any, like: Any, g_ri: Any
) -> Any:
    er, ei = _scr2((npe, nh), like)
    or_, oi = _scr2((npo, nh), like)
    for pe1 in d_pe:
        for k in k_d:
            rp, ip, rm, im = g_ri(pe1, k)
            er[pe1, k], ei[pe1, k] = rp + rm, ip + im
    for po1 in d_po:
        for k in k_d:
            rp, ip, rm, im = g_ri(po1, k)
            or_[po1, k], oi[po1, k] = rp - rm, ip - im
    return er, ei, or_, oi
def _fold_pw2p(m_dom: Any, k_dom: Any, nh: Any, like: Any, get_ri: Any) -> Any:
    er, ei = _scr2((nh, nh), like)
    or_, oi = _scr2((nh, nh), like)
    for m1 in m_dom:
        for k in k_dom:
            rp, ip, rm, im = get_ri(m1, k)
            er[m1, k], ei[m1, k], or_[m1, k], oi[m1, k] = (
                rp + rm, ip + im, rp - rm, ip - im
            )
    return er, ei, or_, oi
def _mk_sym_gpu(fwd: bool, cplx: bool) -> Any:
    def _run(ir: Any, ii: Any, mc: Any, ms: Any, or_: Any, oi: Any,
             np_v: Any, npo: Any, nh: Any) -> None:
        def _re(ix: tuple[Any, ...]) -> Any:
            return lm.real(ir[ix]) if (not fwd and cplx) else ir[ix]
        def _im(ix: tuple[Any, ...]) -> Any:
            return lm.imag(ir[ix]) if (not fwd and cplx) else ii[ix]
        if fwd:
            for b, o in ir.dom:
                for m in mc.dom:
                    for r in ir.dom[b, o, 0]:
                        cr, ci, sr, si = _sym_4sum(
                            mc, ms, m,
                            lambda p, e, b=b, o=o, r=r: _pm(
                                ir[b, o, p, r], ir[b, o, np_v - 1 - p, r], e),
                            lambda p, e, b=b, o=o, r=r: _pm(
                                ii[b, o, p, r], ii[b, o, np_v - 1 - p, r], e),
                        )
                        _sym_bfly(cr, ci, sr, si, or_, oi, (b, o, nh - 1 + m, r),
                                  (b, o, nh - 1 - m, r), m > 0, cplx)
        else:
            for b, o in ir.dom:
                for pe in mc.dom:
                    for r in ir.dom[b, o, 0]:
                        cr, ci, sr, si = _sym_4sum(
                            mc, ms, pe,
                            lambda m, e, b=b, o=o, r=r: _pm(
                                _re((b, o, nh - 1 + m, r)),
                                _re((b, o, nh - 1 - m, r)), e),
                            lambda m, e, b=b, o=o, r=r: _pm(
                                _im((b, o, nh - 1 + m, r)),
                                _im((b, o, nh - 1 - m, r)), e),
                        )
                        _sym_bfly(cr, ci, sr, si, or_, oi, (b, o, pe, r),
                                  (b, o, np_v - 1 - pe, r), pe < npo, False)
    if fwd and cplx:
        def _fc(in_re, in_im, c_mat, s_mat, out_cplx, *, n_p=12, n_pe=6, n_po=6,
                n_nh=10, n_full=19):
            _run(in_re, in_im, c_mat, s_mat, out_cplx, None, n_p, n_po, n_nh)
        return _fin(_fc, "p2pw_sym_planar_to_cplx_gpu_kernel", "Sym 1D GPU.", {
            "in_re": _P4, "in_im": _P4, "c_mat": _CM, "s_mat": _SM,
            "out_cplx": _FC4, **_SYM_KW})
    if fwd:
        def _fp(in_re, in_im, c_mat, s_mat, out_re, out_im, *, n_p=12, n_pe=6,
                n_po=6, n_nh=10, n_full=19):
            _run(in_re, in_im, c_mat, s_mat, out_re, out_im, n_p, n_po, n_nh)
        return _fin(_fp, "p2pw_sym_planar_full_gpu_kernel", "Sym 1D GPU.", {
            "in_re": _P4, "in_im": _P4, "c_mat": _CM, "s_mat": _SM,
            "out_re": _F4, "out_im": _F4, **_SYM_KW})
    if cplx:
        def _rc(in_cplx, c_inv_t, s_inv_t, out_re, out_im, *, n_p=12, n_pe=6,
                n_po=6, n_nh=10, n_full=19):
            _run(in_cplx, None, c_inv_t, s_inv_t, out_re, out_im, n_p, n_po, n_nh)
        return _fin(_rc, "pw2p_sym_cplx_to_planar_gpu_kernel", "Sym 1D GPU.", {
            "in_cplx": _FC4, "c_inv_t": _CI, "s_inv_t": _CI,
            "out_re": _P4, "out_im": _P4, **_SYM_KW})
    def _rp(in_re, in_im, c_inv_t, s_inv_t, out_re, out_im, *, n_p=12, n_pe=6,
            n_po=6, n_nh=10, n_full=19):
        _run(in_re, in_im, c_inv_t, s_inv_t, out_re, out_im, n_p, n_po, n_nh)
    return _fin(_rp, "pw2p_sym_planar_full_gpu_kernel", "Sym 1D GPU.", {
        "in_re": _F4, "in_im": _F4, "c_inv_t": _CI, "s_inv_t": _CI,
        "out_re": _P4, "out_im": _P4, **_SYM_KW})
def _mk_ax0_cpu(fwd: bool) -> Any:
    if fwd:
        def _fp(in_re, in_im, c_mat, s_mat, out_cplx, *,
                n_p=12, n_pe=6, n_po=6, n_nh=10, n_full=19):
            for b in in_re.dom:
                for k1 in in_re.dom[b, 0]:
                    k2_d = in_re.dom[b, 0, k1]
                    er, ei, or_, oi = _fold_p2pw(
                        c_mat.dom[0], s_mat.dom[0], k2_d, n_pe, n_po, n_nh, in_re,
                        lambda p, k, b=b, k1=k1: (
                            in_re[b, p, k1, k], in_im[b, p, k1, k],
                            in_re[b, n_p - 1 - p, k1, k],
                            in_im[b, n_p - 1 - p, k1, k]),
                    )
                    _cpu_emit(
                        c_mat, s_mat, er, ei, or_, oi, k2_d, n_nh, in_re, out_cplx,
                        None, lambda m, k, b=b, k1=k1: (b, n_nh - 1 + m, k1, k),
                        lambda m, k, b=b, k1=k1: (b, n_nh - 1 - m, k1, k),
                        lambda m: m > 0, True,
                    )
        return _fin(_fp, "p2pw_sym_ax0_prefold_cpu_kernel", "Sym ax0 P2PW CPU.", {
            "in_re": _P3, "in_im": _P3, "c_mat": _CM, "s_mat": _SM,
            "out_cplx": _C3, **_SYM_KW})
    def _fr(in_cplx, c_inv_t, s_inv_t, out_re, out_im, *,
            n_p=12, n_pe=6, n_po=6, n_nh=10, n_full=19):
        for b in in_cplx.dom:
            for k1 in in_cplx.dom[b, 0]:
                k2_d = in_cplx.dom[b, 0, k1]
                er, ei, or_, oi = _fold_pw2p(
                    c_inv_t.dom[0], k2_d, n_nh, out_re,
                    lambda m1, k, b=b, k1=k1: (
                        lm.real(in_cplx[b, n_nh - 1 + m1, k1, k]),
                        lm.imag(in_cplx[b, n_nh - 1 + m1, k1, k]),
                        lm.real(in_cplx[b, n_nh - 1 - m1, k1, k]),
                        lm.imag(in_cplx[b, n_nh - 1 - m1, k1, k])),
                )
                _cpu_emit(
                    c_inv_t, s_inv_t, er, ei, or_, oi, k2_d, n_nh, out_re, out_re,
                    out_im, lambda pe, k, b=b, k1=k1: (b, pe, k1, k),
                    lambda pe, k, b=b, k1=k1: (b, n_p - 1 - pe, k1, k),
                    lambda pe: pe < n_po, False,
                )
    return _fin(_fr, "pw2p_sym_ax0_prefold_cpu_kernel", "Sym ax0 PW2P CPU.", {
        "in_cplx": _C3, "c_inv_t": _CI, "s_inv_t": _CI,
        "out_re": _P3, "out_im": _P3, **_SYM_KW})
def _mk_oct_gather(kind: str) -> Any:
    def _go(oo: Any, fs: Any, fe: Any) -> None:
        for b, c, s0, i0, s1, i1, s2 in oo.dom:
            st = fs(b, c, s0 + 2 * s1 + 4 * s2)
            for i2 in oo.dom[b, c, s0, i0, s1, i1, s2]:
                oo[b, c, s0, i0, s1, i1, s2, i2] = fe(st, c, i0, i1, i2)
    sc, sl = _A[_S, _C, _F32], _A[_B, _F[8], _S]
    pr, pb = _A[_S, _C, _P, _P, _P, T_val], _A[_S, _C, _P, _P, _P, _U16]
    vl = _A[_C, _F[n_pts], T_val]
    if kind == "proxy":
        def _f1(src_proxy, oct_slots, out_oct):
            _go(out_oct, lambda b, c, s: oct_slots[b, s],
                lambda sb, c, i0, i1, i2: src_proxy[sb, c, i0, i1, i2])
        return _fin(_f1, "dmk_gather_octants_3d_kernel", "Gather octants.",
                    {"src_proxy": pr, "oct_slots": sl, "out_oct": _OctP})
    if kind == "proxy_fp16":
        def _f2(src_bits, src_scales, oct_slots, out_oct):
            _go(out_oct,
                lambda b, c, s: (oct_slots[b, s], src_scales[oct_slots[b, s], c]),
                lambda t, c, i0, i1, i2: _decode_fp16_bits(
                    src_bits[t[0], c, i0, i1, i2], t[1]))
        return _fin(_f2, "dmk_gather_octants_3d_fp16_kernel", "Gather oct FP16.",
                    {"src_bits": pb, "src_scales": sc, "oct_slots": sl,
                     "out_oct": _OctP32})
    if kind == "leaf":
        def _f3(values, weights, oct_gidx, out_oct):
            _go(out_oct, lambda b, c, s: (b, s), lambda t, c, i0, i1, i2: (
                values[c, oct_gidx[t[0], t[1], i0, i1, i2]]
                * weights[oct_gidx[t[0], t[1], i0, i1, i2]]))
        return _fin(_f3, "dmk_gather_octant_leaves_3d_kernel", "Gather leaves.",
                    {"values": vl, "weights": _A[_F[n_pts], T_val],
                     "oct_gidx": _Gidx, "out_oct": _OctQ})
    if kind == "leaf_unw":
        def _f4(values, oct_gidx, out_oct):
            _go(out_oct, lambda b, c, s: (b, s),
                lambda t, c, i0, i1, i2: values[c, oct_gidx[t[0], t[1], i0, i1, i2]])
        return _fin(_f4, "dmk_gather_octant_leaves_3d_unweighted_kernel",
                    "Gather leaves unweighted.",
                    {"values": vl, "oct_gidx": _Gidx, "out_oct": _OctQ})
    if kind == "leaf_fp16":
        def _f5(leaf_bits, leaf_scales, oct_lpos, weights, oct_gidx, out_oct):
            _go(out_oct, lambda b, c, s: (
                b, s, oct_lpos[b, s], leaf_scales[oct_lpos[b, s], c]),
                lambda t, c, i0, i1, i2: (
                    _decode_fp16_bits(leaf_bits[t[2], c, i0, i1, i2], t[3])
                    * weights[oct_gidx[t[0], t[1], i0, i1, i2]]))
        return _fin(_f5, "dmk_gather_octant_leaves_3d_fp16_kernel",
                    "Gather leaves FP16.", {
                        "leaf_bits": _Lbits, "leaf_scales": sc, "oct_lpos": sl,
                        "weights": _A[_F[n_pts], _F32], "oct_gidx": _Gidx,
                        "out_oct": _OctQ32})
    def _f6(leaf_bits, leaf_scales, oct_lpos, out_oct):
        _go(out_oct,
            lambda b, c, s: (oct_lpos[b, s], leaf_scales[oct_lpos[b, s], c]),
            lambda t, c, i0, i1, i2: _decode_fp16_bits(
                leaf_bits[t[0], c, i0, i1, i2], t[1]))
    return _fin(_f6, "dmk_gather_octant_leaves_3d_fp16_unweighted_kernel",
                "Gather leaves FP16 unweighted.", {"leaf_bits": _Lbits,
                "leaf_scales": sc, "oct_lpos": sl, "out_oct": _OctQ32})

p2pw_sym_planar_full_gpu_kernel = _mk_sym_gpu(True, False)
p2pw_sym_planar_to_cplx_gpu_kernel = _mk_sym_gpu(True, True)
pw2p_sym_cplx_to_planar_gpu_kernel = _mk_sym_gpu(False, True)
pw2p_sym_planar_full_gpu_kernel = _mk_sym_gpu(False, False)
p2pw_sym_ax0_prefold_cpu_kernel = _mk_ax0_cpu(True)
pw2p_sym_ax0_prefold_cpu_kernel = _mk_ax0_cpu(False)
dmk_gather_octants_3d_kernel = _mk_oct_gather("proxy")
dmk_gather_octants_3d_fp16_kernel = _mk_oct_gather("proxy_fp16")
dmk_gather_octant_leaves_3d_kernel = _mk_oct_gather("leaf")
dmk_gather_octant_leaves_3d_unweighted_kernel = _mk_oct_gather("leaf_unw")
dmk_gather_octant_leaves_3d_fp16_kernel = _mk_oct_gather("leaf_fp16")
dmk_gather_octant_leaves_3d_fp16_unweighted_kernel = _mk_oct_gather("leaf_fp16_unw")

@lt.kernel
def p2pw_sym_ax21_fused_cpu_kernel(
    x: _A[_B, _P, _P, _P, T_val], c_mat_t: _CI, s_mat_t: _SI, c_mat: _CM, s_mat: _SM,
    out_re: _P3, out_im: _P3, *, n_p: lt.Const[int] = 12, n_pe: lt.Const[int] = 6,
    n_po: lt.Const[int] = 6, n_nh: lt.Const[int] = 10, n_full: lt.Const[int] = 19,
):
    """Fused L1-prefolded axis-2 + axis-1 symmetric 3D Proxy2PW (CPU)."""
    for b, i0 in x.dom:
        tr, ti = _scr2((n_p, n_nh), x)
        for i1 in x.dom[b, i0]:
            for k2_z in c_mat_t.dom[0]:
                tr[i1, k2_z], ti[i1, k2_z] = 0.0, 0.0
            for pe in c_mat_t.dom:
                xe = x[b, i0, i1, pe] + x[b, i0, i1, n_p - 1 - pe]
                for k2 in c_mat_t.dom[pe]:
                    tr[i1, k2] += xe * c_mat_t[pe, k2]
            for po in s_mat_t.dom:
                xo = x[b, i0, i1, po] - x[b, i0, i1, n_p - 1 - po]
                for k2_i in s_mat_t.dom[po]:
                    ti[i1, k2_i] += xo * s_mat_t[po, k2_i]
        er, ei, or_, oi = _fold_p2pw(
            c_mat_t.dom, s_mat_t.dom, c_mat_t.dom[0], n_pe, n_po, n_nh, x,
            lambda p, k, tr=tr, ti=ti: (
                tr[p, k], ti[p, k], tr[n_p - 1 - p, k], ti[n_p - 1 - p, k]),
        )
        _cpu_emit(
            c_mat, s_mat, er, ei, or_, oi, c_mat_t.dom[0], n_nh, x, out_re, out_im,
            lambda m, k, b=b, i0=i0: (b, i0, n_nh - 1 + m, k),
            lambda m, k, b=b, i0=i0: (b, i0, n_nh - 1 - m, k),
            lambda m: m > 0, False,
        )
@lt.kernel
def pw2p_sym_ax12_fused_cpu_kernel(
    in_re: _P3, in_im: _P3, c_inv_t: _CI, s_inv_t: _CI, c_half: _CM, s_half: _CM,
    out_real: _A[_B, _P, _P, _P, T_val], *, n_p: lt.Const[int] = 12,
    n_pe: lt.Const[int] = 6, n_po: lt.Const[int] = 6, n_nh: lt.Const[int] = 10,
    n_full: lt.Const[int] = 19, accumulate: lt.Const[bool] = False,
):
    """Fused L1-prefolded axis-1 + axis-2 planar -> real 3D PW2Proxy (CPU)."""
    for b, i0 in in_re.dom:
        er, ei, or_, oi = _fold_pw2p(
            c_inv_t.dom[0], c_half.dom, n_nh, in_re,
            lambda m1, k, b=b, i0=i0: (
                in_re[b, i0, n_nh - 1 + m1, k], in_im[b, i0, n_nh - 1 + m1, k],
                in_re[b, i0, n_nh - 1 - m1, k], in_im[b, i0, n_nh - 1 - m1, k]),
        )
        tr, ti = _scr2((n_p, n_nh), in_re)
        _cpu_emit(
            c_inv_t, s_inv_t, er, ei, or_, oi, c_half.dom, n_nh, in_re, tr, ti,
            lambda pe, k: (pe, k), lambda pe, k: (n_p - 1 - pe, k),
            lambda pe: pe < n_po, False,
        )
        for i1 in out_real.dom[b, i0]:
            ce, so = _scr2((n_pe,), in_re)
            for pz in c_half.dom[0]:
                ce[pz], so[pz] = 0.0, 0.0
            for m2 in c_half.dom:
                vr, vi = tr[i1, m2], ti[i1, m2]
                for p2 in c_half.dom[m2]:
                    ce[p2] += vr * c_half[m2, p2]
                    so[p2] += vi * s_half[m2, p2]
            for pw in c_half.dom[0]:
                _sym_store(out_real, (b, i0, i1, pw), (b, i0, i1, n_p - 1 - pw),
                           ce[pw] + so[pw], ce[pw] - so[pw], pw, n_po, accumulate)
@lt.kernel
def p2pw_sym_real_half_kernel(
    x: _A[_B, _O, _P, T_val], c_mat_t: _CI, s_mat_t: _SI,
    out_re: _A[_B, _O, _NH, T_val], out_im: _A[_B, _O, _NH, T_val], *,
    n_p: lt.Const[int] = 12, n_pe: lt.Const[int] = 6, n_po: lt.Const[int] = 6,
):
    """Coalesced real -> planar halfspace 1D transform (GPU & fallback CPU)."""
    for b, o, m in out_re.dom:
        out_re[b, o, m] = lt.reduce_sum(
            c_mat_t[pe, m] * (x[b, o, pe] + x[b, o, n_p - 1 - pe])
            for pe in c_mat_t.dom)
        out_im[b, o, m] = lt.reduce_sum(
            s_mat_t[po, m] * (x[b, o, po] - x[b, o, n_p - 1 - po])
            for po in s_mat_t.dom)
@lt.kernel
def pw2p_sym_half_real_kernel(
    in_re: _A[_B, _O, _NH, T_val], in_im: _A[_B, _O, _NH, T_val],
    c_half: _CM, s_half: _CM, out_real: _A[_B, _O, _P, T_val], *,
    n_p: lt.Const[int] = 12, n_pe: lt.Const[int] = 6, n_po: lt.Const[int] = 6,
    accumulate: lt.Const[bool] = False,
):
    """Coalesced final-axis halfspace planar -> real PW2Proxy (GPU & fallback)."""
    for b, o in in_re.dom:
        for pe in c_half.dom[0]:
            ce = lt.let(lt.reduce_sum(
                c_half[m, pe] * in_re[b, o, m] for m in c_half.dom))
            so = lt.let(lt.reduce_sum(
                s_half[m, pe] * in_im[b, o, m] for m in s_half.dom))
            _sym_store(out_real, (b, o, pe), (b, o, n_p - 1 - pe),
                       ce + so, ce - so, pe, n_po, accumulate)
@lt.kernel
def scatter_pack_fp16_boxes_kernel(
    src: _A[_F[n_sel], _C, _F[n_q], _F32], indices: _A[_F[n_sel], _D[_F[n_dst]]],
    out_bits: _A[_F[n_dst], _C, _F[n_q], _U16], out_scales: _A[_F[n_dst], _C, _F32],
    *, accumulate: lt.Const[bool] = False,
):
    """Fused indexed box FP16 (optionally accumulating) rescale + scatter."""
    for i in src.dom:
        db = indices[i]
        for c in src.dom[i]:
            if src.dom[i, c].size > 0:
                st = lt.scratch((1,), _F32)
                st[0] = lt.reduce_max(
                    lm.abs(_fp16_v(src[i, c, j], out_bits[db, c, j],
                                   out_scales[db, c], accumulate))
                    for j in src.dom[i, c])
                inv = _fp16_inv(st[0])
                for j_q in src.dom[i, c]:
                    out_bits[db, c, j_q] = _enc_fp16(_fp16_v(
                        src[i, c, j_q], out_bits[db, c, j_q],
                        out_scales[db, c], accumulate), inv)
                out_scales[db, c] = st[0]
@lt.kernel
def transpose_3d_batch_kernel(
    src: _A[_F[n_m], _Q, _Q, T_val], dst: _A[_F[n_m], _Q, _Q, T_val]
):
    """Transpose a batch of 2D matrices ``dst[m, j, i] = src[m, i, j]`` on device."""
    for m, j, i in dst.dom:
        dst[m, j, i] = src[m, i, j]
@lt.kernel
def dmk_real_contract_mid_cpu_kernel(
    x: _A[_B, _O, _F[n_in], _I, T_val], mat: _A[_F[n_out], _F[n_in], T_val],
    out: _A[_B, _O, _F[n_out], _I, T_val],
):
    """Vectorized CPU real batched contraction ``(nb, o, n_in, r)``."""
    for b, o, m, r in out.dom:
        out[b, o, m, r] = lt.reduce_sum(
            mat[m, k] * x[b, o, k, r] for k in mat.dom[m])
@lt.kernel
def dmk_real_contract_last_cpu_kernel(
    x: _A[_B, _O, _F[n_in], T_val], mat_t: _A[_F[n_in], _F[n_out], T_val],
    out: _A[_B, _O, _F[n_out], T_val],
):
    """Vectorized CPU real last-axis contraction ``(nb, o, n_in)``."""
    for b, o, m in out.dom:
        out[b, o, m] = lt.reduce_sum(x[b, o, k] * mat_t[k, m] for k in mat_t.dom)
@lt.kernel
def dmk_scatter_octants_3d_kernel(
    in_oct: _OctP, oct_slots: _A[_F[8 * nb], _D[_F[n_dst]]],
    out_proxy: _A[_F[n_dst], _C, _P, _P, _P, T_val], n_ch: lt.Nat, n_p: lt.Nat, *,
    accumulate: lt.Const[bool] = True,
):
    """Scatter (or add) all 8 octant children from ``(nb, ch, 2, p, 2, p, 2, p)``."""
    for idx in oct_slots.dom:
        b, s0, s1, s2 = _oct_idx(idx)
        db = oct_slots[idx]
        for c, i0, i1, i2 in out_proxy.dom[db]:
            _store(out_proxy, (db, c, i0, i1, i2),
                   in_oct[b, c, s0, i0, s1, i1, s2, i2], accumulate)
@lt.kernel
def dmk_scatter_octants_3d_fp16_kernel(
    in_oct: _OctP32, oct_slots: _A[_F[8 * nb], _D[_F[n_dst]]],
    out_bits: _A[_F[n_dst], _C, _P, _P, _P, _U16],
    out_scales: _A[_F[n_dst], _C, _F32], n_ch: lt.Nat, n_p: lt.Nat, *,
    accumulate: lt.Const[bool] = True,
):
    """Fused 8-octant FP16 (optionally accumulating) rescale + scatter."""
    for idx in oct_slots.dom:
        b, s0, s1, s2 = _oct_idx(idx)
        db = oct_slots[idx]
        for c in out_bits.dom[db]:
            if n_p > 0:
                st = lt.scratch((1,), _F32)
                st[0] = lt.reduce_max(
                    lm.abs(_fp16_v(in_oct[b, c, s0, i0, s1, i1, s2, i2],
                                   out_bits[db, c, i0, i1, i2], out_scales[db, c],
                                   accumulate))
                    for i0 in out_bits.dom[db, c]
                    for i1 in out_bits.dom[db, c, i0]
                    for i2 in out_bits.dom[db, c, i0, i1])
                inv = _fp16_inv(st[0])
                for i0_w, i1_w, i2_w in out_bits.dom[db, c]:
                    out_bits[db, c, i0_w, i1_w, i2_w] = _enc_fp16(_fp16_v(
                        in_oct[b, c, s0, i0_w, s1, i1_w, s2, i2_w],
                        out_bits[db, c, i0_w, i1_w, i2_w],
                        out_scales[db, c], accumulate), inv)
                out_scales[db, c] = st[0]
@lt.kernel
def dmk_scatter_octant_leaves_3d_kernel(
    in_oct: _OctQ, oct_gidx: _A[_F[8 * nb], _Q, _Q, _Q, _D[_F[n_pts]]],
    out_pts: _A[_C, _F[n_pts], T_val], n_ch: lt.Nat,
):
    """Scatter 8 octant leaf potentials from ``(nb, ch, 2,q,2,q,2,q)`` to tree."""
    for idx in oct_gidx.dom:
        b, s0, s1, s2 = _oct_idx(idx)
        for c in out_pts.dom:
            for i0, i1, i2 in oct_gidx.dom[idx]:
                out_pts[c, oct_gidx[idx, i0, i1, i2]] = in_oct[
                    b, c, s0, i0, s1, i1, s2, i2]
