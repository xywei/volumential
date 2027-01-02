# SPDX-License-Identifier: MIT
"""High-throughput Loopty kernels, schedules & OpenCL wrappers for fast DMK ops."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Schedule

from volumential._runtime import device as _dev
from volumential._runtime.schedule import parallel_1d, parallel_2d
from volumential._runtime.tensor_ops import _launch_with_wg_fallback, contract_axis
from volumential.dmk.fast_ops import _kernels as _k
from volumential.dmk.fast_ops._kernels import (
    _CPU_SYM_PW_SCRATCH_CAP as _CPU_SYM_PW_SCRATCH_CAP,
    _decode_fp16_bits as _decode_fp16_bits,
    _encode_fp16_bits_from_scratch as _encode_fp16_bits_from_scratch,
)


if TYPE_CHECKING:
    from pyopencl import CommandQueue as _ClQ, Event as _ClE
    from pyopencl.array import Array as _ClA

_CAP = _CPU_SYM_PW_SCRATCH_CAP
_ev, _rk, _ec = (
    _dev.collect_events, _dev.resolve_transform_kind, _dev.ensure_contiguous_device
)
for _kn, _ko in vars(_k).items():
    if _kn.endswith("_kernel") or _kn in (
        "T_val", "T_cplx", "T_idx", "nb", "n_outer", "n_inner", "n_in", "n_out",
        "n_p", "n_pe", "n_po", "n_nh", "n_full", "n_sel", "n_dst", "n_src",
        "n_ch", "n_q", "n_pts", "n_m", "q_ord",
    ):
        globals()[_kn] = _ko
del _kn, _ko

def _require_pyopencl() -> tuple[Any, Any]:
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod
def _att(out: _ClA, evt: _ClE) -> tuple[_ClA, _ClE]:
    _dev.attach_event(out, evt)
    return out, evt
def _tag(fn: Any, name: str) -> Any:
    fn.__name__, fn.__doc__ = name, f"Build checked OpenCL schedule ``{name}``."
    return fn
def _gpu_3d_sym_sched(
    k: Any, outer: Any, g1: Any, g0: Any, inner: Any, wg: int, ow: int
) -> Schedule:
    s = Schedule(k, target="opencl")
    if ow > 1:
        s = s.split(outer, ow).on_groups(outer.outer, axis=2)
        s = s.on_items(outer.inner, axis=0 if wg == 1 else 1)
    else:
        s = s.on_groups(outer, axis=2)
    s = s.on_groups(g1, axis=1).on_groups(g0, axis=0)
    return s if (wg == 1 and ow > 1) else s.split(inner, wg).on_items(
        inner.inner, axis=0
    )
def _sym_spec(
    base: Any, n_p: int, n_nh: int | None = None, nf: int | None = None, **ex: Any
) -> Any:
    return base.specialize(
        n_p=n_p, n_pe=(n_p + 1) // 2, n_po=n_p // 2, **ex,
        **({"n_nh": n_nh} if n_nh is not None else {}),
        **({"n_full": nf} if nf is not None else {}),
    )
def _oct_s(k: Any, ol: Any, ex: Any, kind: str, wg: int, ow: int) -> Schedule:
    if kind == "gpu":
        return parallel_2d(k, ol, k.i2, "gpu", wg, ow, extra_group_loop=ex,
                           allow_auto=False)
    return Schedule(k, target="opencl").on_groups(ol)
def _mk_cpu_sym(base: Any, name: str, with_acc: bool = False) -> Any:
    if with_acc:
        @lru_cache(maxsize=64)
        def _fa(n_p: int, n_nh: int, n_f: int, *, accumulate: bool = False) -> Any:
            k = _sym_spec(base, n_p, n_nh, n_f, accumulate=bool(accumulate))
            return Schedule(k, target="opencl").on_groups(k.b)
        return _tag(_fa, name)
    @lru_cache(maxsize=64)
    def _fn(n_p: int, n_nh: int, n_f: int) -> Schedule:
        k = _sym_spec(base, n_p, n_nh, n_f)
        return Schedule(k, target="opencl").on_groups(k.b)
    return _tag(_fn, name)
def _mk_sym_gpu_s(k_t: Any, k_f: Any, g0_n: str, kw_n: str, name: str) -> Any:
    def _b(n_p: int, nh: int, nf: int, kd: str, wg: int, ow: int, fl: bool) -> Any:
        k = _sym_spec(k_t if fl else k_f, n_p, nh, nf)
        return (_gpu_3d_sym_sched(k, k.b, k.o, getattr(k, g0_n), k.r, wg, ow)
                if kd == "gpu" else Schedule(k, target="opencl").on_groups(k.b))
    if kw_n == "to_cplx":
        @lru_cache(maxsize=64)
        def _ft(n_p: int, n_nh: int, n_f: int, transform_kind: str,
                wg_size: int = 1, outer_wg_size: int = 1,
                *, to_cplx: bool = False) -> Schedule:
            return _b(n_p, n_nh, n_f, transform_kind, wg_size, outer_wg_size,
                      to_cplx)
        return _tag(_ft, name)
    @lru_cache(maxsize=64)
    def _ff(n_p: int, n_nh: int, n_f: int, transform_kind: str,
            wg_size: int = 1, outer_wg_size: int = 1,
            *, from_cplx: bool = False) -> Schedule:
        return _b(n_p, n_nh, n_f, transform_kind, wg_size, outer_wg_size,
                  from_cplx)
    return _tag(_ff, name)

for _sn, _kn, _acc in (
    ("p2pw_sym_ax21_fused_cpu_schedule", "p2pw_sym_ax21_fused_cpu_kernel", False),
    ("p2pw_sym_ax0_prefold_cpu_schedule", "p2pw_sym_ax0_prefold_cpu_kernel", False),
    ("pw2p_sym_ax0_prefold_cpu_schedule", "pw2p_sym_ax0_prefold_cpu_kernel", False),
    ("pw2p_sym_ax12_fused_cpu_schedule", "pw2p_sym_ax12_fused_cpu_kernel", True),
):
    globals()[_sn] = _mk_cpu_sym(getattr(_k, _kn), _sn, _acc)
p2pw_sym_planar_full_gpu_schedule = _mk_sym_gpu_s(
    _k.p2pw_sym_planar_to_cplx_gpu_kernel, _k.p2pw_sym_planar_full_gpu_kernel,
    "m", "to_cplx", "p2pw_sym_planar_full_gpu_schedule")
pw2p_sym_full_gpu_schedule = _mk_sym_gpu_s(
    _k.pw2p_sym_cplx_to_planar_gpu_kernel, _k.pw2p_sym_planar_full_gpu_kernel,
    "pe", "from_cplx", "pw2p_sym_full_gpu_schedule")
del _sn, _kn, _acc
@lru_cache(maxsize=64)
def p2pw_sym_real_half_schedule(
    n_p: int, transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``p2pw_sym_real_half_kernel``."""
    k = _sym_spec(_k.p2pw_sym_real_half_kernel, n_p)
    if transform_kind == "gpu":
        return parallel_2d(k, k.o, k.m, "gpu", wg_size, outer_wg_size,
                           extra_group_loop=k.b, allow_auto=False)
    return (Schedule(k, target="opencl").expand_reduction(k.out_re, over=k.m)
            .expand_reduction(k.out_im, over=k.m).on_groups(k.b))
@lru_cache(maxsize=64)
def pw2p_sym_half_real_schedule(
    n_p: int, transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1,
    *, accumulate: bool = False,
) -> Schedule:
    """Build checked OpenCL schedule for ``pw2p_sym_half_real_kernel``."""
    k = _sym_spec(_k.pw2p_sym_half_real_kernel, n_p, accumulate=bool(accumulate))
    if transform_kind == "gpu":
        return parallel_2d(k, k.o, k.pe, "gpu", wg_size, outer_wg_size,
                           extra_group_loop=k.b, allow_auto=False)
    return Schedule(k, target="opencl").on_groups(k.b)
@lru_cache(maxsize=32)
def scatter_pack_fp16_boxes_schedule(
    transform_kind: str, wg_size: int = 1, *, accumulate: bool = False
) -> Schedule:
    """Build checked OpenCL schedule for ``scatter_pack_fp16_boxes_kernel``."""
    k = _k.scatter_pack_fp16_boxes_kernel.specialize(accumulate=bool(accumulate))
    return parallel_1d(k, k.i, transform_kind, wg_size, allow_auto=False)
@lru_cache(maxsize=32)
def transpose_3d_batch_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``transpose_3d_batch_kernel``."""
    k = _k.transpose_3d_batch_kernel
    return parallel_2d(k, k.j, k.i, transform_kind, wg_size, outer_wg_size,
                       extra_group_loop=k.m, allow_auto=False)
@lru_cache(maxsize=16)
def dmk_real_contract_mid_cpu_schedule() -> Schedule:
    """Build checked vectorized CPU schedule for ``dmk_real_contract_mid_cpu``."""
    k = _k.dmk_real_contract_mid_cpu_kernel
    return (Schedule(k, target="opencl").expand_reduction(k.out, over=k.r)
            .on_groups(k.b, axis=2).on_groups(k.o, axis=1).on_groups(k.m, axis=0))
@lru_cache(maxsize=16)
def dmk_real_contract_last_cpu_schedule() -> Schedule:
    """Build checked vectorized CPU schedule for ``dmk_real_contract_last_cpu``."""
    k = _k.dmk_real_contract_last_cpu_kernel
    return (Schedule(k, target="opencl").expand_reduction(k.out, over=k.m)
            .split(k.o, 8).on_groups(k.b, axis=1).on_groups(k.o.outer, axis=0))
@lru_cache(maxsize=32)
def dmk_gather_octants_3d_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1,
    *, fp16: bool = False,
) -> Schedule:
    """Build checked OpenCL schedule for ``dmk_gather_octants_3d[_fp16]_kernel``."""
    k = (_k.dmk_gather_octants_3d_fp16_kernel if fp16
         else _k.dmk_gather_octants_3d_kernel)
    return _oct_s(k, k.b, k.s0, transform_kind, wg_size, outer_wg_size)
@lru_cache(maxsize=32)
def dmk_scatter_octants_3d_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1,
    *, accumulate: bool = True, fp16: bool = False,
) -> Schedule:
    """Build checked OpenCL schedule for ``dmk_scatter_octants_3d[_fp16]_kernel``."""
    acc = bool(accumulate)
    if fp16:
        k = _k.dmk_scatter_octants_3d_fp16_kernel.specialize(accumulate=acc)
        return parallel_1d(k, k.idx, transform_kind, wg_size, allow_auto=False)
    k = _k.dmk_scatter_octants_3d_kernel.specialize(accumulate=acc)
    return _oct_s(k, k.idx, k.i0, transform_kind, wg_size, outer_wg_size)
@lru_cache(maxsize=32)
def dmk_gather_octant_leaves_3d_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1,
    *, weighted: bool = True, fp16: bool = False,
) -> Schedule:
    """Build checked OpenCL schedule for ``dmk_gather_octant_leaves_3d*`` kernels."""
    k = {
        (True, True): _k.dmk_gather_octant_leaves_3d_fp16_kernel,
        (True, False): _k.dmk_gather_octant_leaves_3d_fp16_unweighted_kernel,
        (False, True): _k.dmk_gather_octant_leaves_3d_kernel,
        (False, False): _k.dmk_gather_octant_leaves_3d_unweighted_kernel,
    }[(bool(fp16), bool(weighted))]
    return _oct_s(k, k.b, k.s0, transform_kind, wg_size, outer_wg_size)
@lru_cache(maxsize=32)
def dmk_scatter_octant_leaves_3d_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build checked OpenCL schedule for ``dmk_scatter_octant_leaves_3d_kernel``."""
    k = _k.dmk_scatter_octant_leaves_3d_kernel
    return _oct_s(k, k.idx, k.i0, transform_kind, wg_size, outer_wg_size)

def _sym_phase(k_pos: np.ndarray, b_ell: float, nodes: np.ndarray) -> Any:
    n_p = int(nodes.size)
    ph = np.outer(k_pos, 0.5 * float(b_ell) * nodes[: (n_p + 1) // 2])
    return n_p, n_p // 2, ph
def build_symmetric_pw_real_mats(
    k_pos: np.ndarray, b_ell: float, proxy_nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact real even/odd 1D cosine/sine factor matrices for symmetric PW."""
    n_p, n_po, ph = _sym_phase(k_pos, b_ell, proxy_nodes)
    cf = np.cos(ph).astype(np.float64, copy=True)
    if n_p % 2 == 1:
        cf[:, n_po] *= 0.5
    sf = (-np.sin(ph[:, :n_po])).astype(np.float64, copy=True)
    cit = np.ascontiguousarray(np.cos(ph).T, dtype=np.float64)
    cit[:, 0] *= 0.5
    sit = np.ascontiguousarray(np.sin(ph).T, dtype=np.float64)
    sit[:, 0] = 0.0
    if n_p % 2 == 1:
        sit[n_po, :] = 0.0
    return (np.ascontiguousarray(cf), np.ascontiguousarray(sf),
            np.ascontiguousarray(cf.T), np.ascontiguousarray(sf.T), cit, sit)
def build_symmetric_pw_half_inv_mats(
    k_pos: np.ndarray, b_ell: float, proxy_nodes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build un-halved real ``(n_nh, n_pe)`` cos/(-sin) halfspace PW2Proxy mats."""
    n_p, n_po, ph = _sym_phase(k_pos, b_ell, proxy_nodes)
    s_h = np.ascontiguousarray(-np.sin(ph), dtype=np.float64)
    if n_p % 2 == 1:
        s_h[:, n_po] = 0.0
    return np.ascontiguousarray(np.cos(ph), dtype=np.float64), s_h
def _sym_p2pw_driver(
    bt: int, n_p: int, n_f: int, n_nh: int, rdt: np.dtype, use_cpu: bool,
    src: Any, cf: Any, sf: Any, cft: Any, sft: Any, out: Any, ap: Any, run: Any,
) -> Any:
    if use_cpu and (4 * n_p * n_nh + 4 * n_nh) * rdt.itemsize <= _CAP:
        t2r, t2i = ap("sym_t2", (bt, n_p, n_f, n_nh), rdt)
        st = run("p2pw_ax21", False, 0, 0, None, x=src.reshape(bt, n_p, n_p, n_p),
                 c_mat_t=cft, s_mat_t=sft, c_mat=cf, s_mat=sf,
                 out_re=t2r, out_im=t2i)
        return run("p2pw_ax0", False, 0, 0, st, in_re=t2r, in_im=t2i, c_mat=cf,
                   s_mat=sf, out_cplx=out.reshape(bt, n_f, n_f, n_nh))
    t1r, t1i = ap("sym_t1", (bt, n_p * n_p, n_nh), rdt)
    t2r, t2i = ap("sym_t2", (bt, n_p, n_f, n_nh), rdt)
    st = run("p2pw_real_half", False, n_nh, n_p * n_p, None,
             x=src.reshape(bt, n_p * n_p, n_p), c_mat_t=cft, s_mat_t=sft,
             out_re=t1r, out_im=t1i)
    st = run("p2pw_planar", False, n_nh, bt, st,
             in_re=t1r.reshape(bt, n_p, n_p, n_nh),
             in_im=t1i.reshape(bt, n_p, n_p, n_nh), c_mat=cf, s_mat=sf,
             out_re=t2r, out_im=t2i)
    return run("p2pw_planar", True, n_f * n_nh, bt, st,
               in_re=t2r.reshape(bt, 1, n_p, n_f * n_nh),
               in_im=t2i.reshape(bt, 1, n_p, n_f * n_nh), c_mat=cf, s_mat=sf,
               out_cplx=out.reshape(bt, 1, n_f, n_f * n_nh))
def _sym_pw2p_driver(
    bt: int, n_p: int, n_f: int, n_nh: int, rdt: np.dtype, use_cpu: bool, acc: bool,
    loc: Any, cit: Any, sit: Any, ch: Any, sh: Any, out: Any, ap: Any, run: Any,
) -> Any:
    if use_cpu and (4 * n_nh * n_nh + 2 * n_p * n_nh) * rdt.itemsize <= _CAP:
        t1r, t1i = ap("sym_t2", (bt, n_p, n_f, n_nh), rdt)
        st = run("pw2p_ax0", False, 0, 0, None,
                 in_cplx=loc.reshape(bt, n_f, n_f, n_nh),
                 c_inv_t=cit, s_inv_t=sit, out_re=t1r, out_im=t1i)
        return run("pw2p_ax12", acc, 0, 0, st, in_re=t1r, in_im=t1i, c_inv_t=cit,
                   s_inv_t=sit, c_half=ch, s_half=sh,
                   out_real=out.reshape(bt, n_p, n_p, n_p))
    t1r, t1i = ap("sym_t2", (bt, 1, n_p, n_f * n_nh), rdt)
    t2r, t2i = ap("sym_t1", (bt, n_p, n_p, n_nh), rdt)
    st = run("pw2p_full", True, n_f * n_nh, bt, None,
             in_cplx=loc.reshape(bt, 1, n_f, n_f * n_nh),
             c_inv_t=cit, s_inv_t=sit, out_re=t1r, out_im=t1i)
    st = run("pw2p_full", False, n_nh, bt, st,
             in_re=t1r.reshape(bt, n_p, n_f, n_nh),
             in_im=t1i.reshape(bt, n_p, n_f, n_nh),
             c_inv_t=cit, s_inv_t=sit, out_re=t2r, out_im=t2i)
    return run("pw2p_half_real", acc, (n_p + 1) // 2, n_p * n_p, st,
               in_re=t2r.reshape(bt, n_p * n_p, n_nh),
               in_im=t2i.reshape(bt, n_p * n_p, n_nh), c_half=ch, s_half=sh,
               out_real=out.reshape(bt, n_p * n_p, n_p))
def _launch_2d_fast(
    sfn: Any, q: _ClQ, kd: str, wg: int, inn: int, outn: int, *,
    wait_for: Sequence[_ClE] | None, **kw: Any,
) -> _ClE:
    w2 = _dev.choose_gpu_2d_wg(q, wg, inn, outn) if kd == "gpu" else (1, 1)
    return _launch_with_wg_fallback(sfn, q, kd, w2, (1, 1), wait_for=wait_for, **kw)
def _l2(
    sfn: Any, q: _ClQ, tf: str, inn: int, outn: int, wf: Sequence[_ClE] | None,
    **kw: Any,
) -> _ClE:
    kd, wg = _rk(q, tf)
    return _launch_2d_fast(sfn, q, kd, wg, inn, outn, wait_for=wf, **kw)
_CPU_SYM_TBL = {
    "p2pw_ax21": "p2pw_sym_ax21_fused_cpu_schedule",
    "p2pw_ax0": "p2pw_sym_ax0_prefold_cpu_schedule",
    "pw2p_ax0": "pw2p_sym_ax0_prefold_cpu_schedule",
    "pw2p_ax12": "pw2p_sym_ax12_fused_cpu_schedule",
}
def _cl_sym_3d(
    q: _ClQ, out: _ClA, bt: int, n_p: int, n_nh: int, n_f: int, tf: str, al: Any,
    evts: list[_ClE], go: Any,
) -> tuple[_ClA, _ClE]:
    cl_m, cla_m = _require_pyopencl()
    if bt == 0:
        return _att(out, cl_m.enqueue_marker(q, wait_for=evts or None))
    kd, wg = _rk(q, tf)
    def _ap(_t: str, sh: tuple[int, ...], dt: np.dtype) -> tuple[_ClA, _ClA]:
        return (cla_m.empty(q, sh, dtype=dt, allocator=al),
                cla_m.empty(q, sh, dtype=dt, allocator=al))
    def _run(tag: str, fl: bool, inn: int, on: int, prev: Any, **kw: Any) -> _ClE:
        wf = evts if prev is None else [prev]
        if tag in _CPU_SYM_TBL:
            ex = {"accumulate": fl} if tag == "pw2p_ax12" else {}
            return globals()[_CPU_SYM_TBL[tag]](n_p, n_nh, n_f, **ex).launch(
                q, wait_for=wf or None, auto_events=True, **kw)
        sfn = {
            "p2pw_real_half": lambda k_, i, o: p2pw_sym_real_half_schedule(
                n_p, k_, i, o),
            "p2pw_planar": lambda k_, i, o: p2pw_sym_planar_full_gpu_schedule(
                n_p, n_nh, n_f, k_, i, o, to_cplx=fl),
            "pw2p_full": lambda k_, i, o: pw2p_sym_full_gpu_schedule(
                n_p, n_nh, n_f, k_, i, o, from_cplx=fl),
            "pw2p_half_real": lambda k_, i, o: pw2p_sym_half_real_schedule(
                n_p, k_, i, o, accumulate=fl),
        }[tag]
        return _launch_2d_fast(sfn, q, kd, wg, inn, on, wait_for=wf, **kw)
    return _att(out, go(kd == "cpu", _ap, _run))

def dmk_sym_proxy2pw_3d(
    queue: _ClQ, src_proxy_dev: _ClA, c_fwd_dev: _ClA, s_fwd_dev: _ClA,
    c_fwd_t_dev: _ClA, s_fwd_t_dev: _ClA, *, pw_shape: tuple[int, int, int],
    out_pw_dev: _ClA | None = None, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None, allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    """Evaluate 3D real -> complex symmetric Proxy2PW via even/odd real splitting."""
    _, cla_m = _require_pyopencl()
    n_b, n_c, n_p = (int(src_proxy_dev.shape[i]) for i in range(3))
    n_f, _, n_nh = pw_shape
    bt, rdt = n_b * n_c, np.dtype(src_proxy_dev.dtype)
    cdt = np.dtype(np.complex64 if rdt == np.dtype(np.float32) else np.complex128)
    out = out_pw_dev if out_pw_dev is not None else cla_m.empty(
        queue, (n_b, n_c, n_f, n_f, n_nh), dtype=cdt, allocator=allocator
    )
    return _cl_sym_3d(
        queue, out, bt, n_p, n_nh, n_f, transform, allocator,
        _ev(wait_for, src_proxy_dev, c_fwd_dev, s_fwd_dev, c_fwd_t_dev,
            s_fwd_t_dev, out),
        lambda cpu, ap, run: _sym_p2pw_driver(
            bt, n_p, n_f, n_nh, rdt, cpu, src_proxy_dev, c_fwd_dev, s_fwd_dev,
            c_fwd_t_dev, s_fwd_t_dev, out, ap, run))
def dmk_sym_pw2proxy_3d(
    queue: _ClQ, loc_pw_dev: _ClA, c_inv_t_dev: _ClA, s_inv_t_dev: _ClA,
    c_half_dev: _ClA, s_half_dev: _ClA, *, n_proxy: int,
    out_dev: _ClA | None = None, accumulate: bool = False, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None, allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    """Evaluate 3D complex -> real symmetric PW2Proxy via even/odd real splitting."""
    _, cla_m = _require_pyopencl()
    n_b, n_c, n_f, _, n_nh = (int(loc_pw_dev.shape[i]) for i in range(5))
    n_p, bt, rdt = int(n_proxy), n_b * n_c, np.dtype(c_inv_t_dev.dtype)
    if out_dev is None and accumulate:
        raise ValueError("accumulate=True requires out_dev")
    out = out_dev if out_dev is not None else cla_m.empty(
        queue, (n_b, n_c, n_p, n_p, n_p), dtype=rdt, allocator=allocator)
    return _cl_sym_3d(
        queue, out, bt, n_p, n_nh, n_f, transform, allocator,
        _ev(wait_for, loc_pw_dev, c_inv_t_dev, s_inv_t_dev, c_half_dev,
            s_half_dev, out),
        lambda cpu, ap, run: _sym_pw2p_driver(
            bt, n_p, n_f, n_nh, rdt, cpu, bool(accumulate), loc_pw_dev, c_inv_t_dev,
            s_inv_t_dev, c_half_dev, s_half_dev, out, ap, run))
def scatter_pack_fp16_boxes(
    queue: _ClQ, src_dev: _ClA, indices_dev: _ClA, out_bits_dev: _ClA,
    out_scales_dev: _ClA, *, accumulate: bool = False, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None,
) -> _ClE:
    """Fused indexed box FP16 (optionally accumulating) rescale and scatter."""
    cl_m, _ = _require_pyopencl()
    sa, ia = _ec(queue, src_dev), _ec(queue, indices_dev, wait_for=wait_for)
    n_s, n_c = int(sa.shape[0]), int(sa.shape[1])
    n_d, n_qv = int(out_bits_dev.shape[0]), int(sa.size // max(1, n_s * n_c))
    ev = _ev(wait_for, sa, ia, out_bits_dev, out_scales_dev)
    if n_s == 0 or n_c == 0 or n_qv == 0:
        evt = cl_m.enqueue_marker(queue, wait_for=ev or None)
    else:
        kd, wg = _rk(queue, transform)
        evt = _launch_with_wg_fallback(
            lambda k_, w_: scatter_pack_fp16_boxes_schedule(
                k_, w_, accumulate=bool(accumulate)),
            queue, kd, (wg,), (1,), wait_for=ev, checking_once=("indices",),
            src=sa.reshape(n_s, n_c, n_qv), indices=ia,
            out_bits=out_bits_dev.reshape(n_d, n_c, n_qv),
            out_scales=out_scales_dev.reshape(n_d, n_c),
        )
    _dev.attach_event(out_bits_dev, evt)
    _dev.attach_event(out_scales_dev, evt)
    return evt
def transpose_3d_batch(
    queue: _ClQ, src_dev: _ClA, *, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None, allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    """Transpose a batch of ``(M, q, q)`` matrices on device without host sync."""
    cl_m, cla_m = _require_pyopencl()
    sa = _ec(queue, src_dev, wait_for=wait_for)
    n_m_v, q0, q1 = (int(sa.shape[i]) for i in range(3))
    out = cla_m.empty(queue, (n_m_v, q1, q0), dtype=sa.dtype, allocator=allocator)
    ev = _ev(wait_for, sa, out)
    if n_m_v == 0 or q0 == 0 or q1 == 0:
        return _att(out, cl_m.enqueue_marker(queue, wait_for=ev or None))
    return _att(out, _l2(
        transpose_3d_batch_schedule, queue, transform, q0, q1, ev, src=sa, dst=out
    ))
def dmk_real_contract_axis(
    queue: _ClQ, x_dev: _ClA, mat_dev: _ClA, mat_t_dev: _ClA | None, n_batch: int,
    outer_per_batch: int, n_in_val: int, n_out_val: int, inner_val: int, *,
    out_dev: _ClA | None = None, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None, allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    """Batched real 1D contraction (vectorized CPU or GPU ``contract_axis``)."""
    _, cla_m = _require_pyopencl()
    if _rk(queue, transform)[0] == "gpu":
        return contract_axis(
            queue, x_dev, mat_dev, n_batch * outer_per_batch, n_in_val, n_out_val,
            inner_val, out_dev=out_dev, transform="gpu", wait_for=wait_for,
            allocator=allocator)
    last, ob = (inner_val == 1 and mat_t_dev is not None), outer_per_batch
    sh = (n_batch, ob, n_out_val) if inner_val == 1 else (
        n_batch, ob, n_out_val, inner_val)
    out = out_dev if out_dev is not None else cla_m.empty(
        queue, sh, dtype=x_dev.dtype, allocator=allocator)
    ev = _ev(wait_for, x_dev, mat_dev, mat_t_dev, out)
    sc = (dmk_real_contract_last_cpu_schedule() if last
          else dmk_real_contract_mid_cpu_schedule())
    kw: dict[str, Any] = (
        {"x": x_dev.reshape(n_batch, ob, n_in_val), "mat_t": mat_t_dev,
         "out": out.reshape(n_batch, ob, n_out_val)} if last else {
             "x": x_dev.reshape(n_batch, ob, n_in_val, inner_val), "mat": mat_dev,
             "out": out.reshape(n_batch, ob, n_out_val, inner_val)})
    return _att(out, sc.launch(queue, wait_for=ev or None, auto_events=True, **kw))
def dmk_gather_octants_3d(
    queue: _ClQ, src_proxy_dev: _ClA, oct_slots_dev: _ClA, *,
    src_scales_dev: _ClA | None = None, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None, allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    """Gather 8 octant children for a parent batch into ``(nb, ch, 2,p,2,p,2,p)``."""
    _, cla_m = _require_pyopencl()
    n_b, n_c, n_p = (int(oct_slots_dev.shape[0]), int(src_proxy_dev.shape[1]),
                     int(src_proxy_dev.shape[2]))
    f16 = src_scales_dev is not None
    dt = np.dtype(np.float32) if f16 else np.dtype(src_proxy_dev.dtype)
    out = cla_m.empty(queue, (n_b, n_c, 2, n_p, 2, n_p, 2, n_p), dtype=dt,
                      allocator=allocator)
    ev = _ev(wait_for, src_proxy_dev, src_scales_dev, oct_slots_dev, out)
    return _att(out, _l2(
        lambda k_, iw, ow: dmk_gather_octants_3d_schedule(k_, iw, ow, fp16=f16),
        queue, transform, n_p, n_b, ev, oct_slots=oct_slots_dev, out_oct=out,
        checking_once=("oct_slots",),
        **({"src_bits": src_proxy_dev, "src_scales": src_scales_dev} if f16
           else {"src_proxy": src_proxy_dev}),
    ))
def dmk_scatter_octants_3d(
    queue: _ClQ, in_oct_dev: _ClA, oct_slots_dev: _ClA, out_proxy_dev: _ClA, *,
    out_scales_dev: _ClA | None = None, accumulate: bool = True,
    transform: str = "auto", wait_for: Sequence[_ClE] | None = None,
) -> _ClE:
    """Scatter (or add) all 8 octant children from ``(nb, ch, 2, p, 2, p, 2, p)``."""
    n_s, n_c, n_p = (int(oct_slots_dev.size), int(out_proxy_dev.shape[1]),
                     int(out_proxy_dev.shape[2]))
    f16, acc = out_scales_dev is not None, bool(accumulate)
    ev = _ev(wait_for, in_oct_dev, oct_slots_dev, out_proxy_dev, out_scales_dev)
    bkw: dict[str, Any] = {
        "checking_once": ("oct_slots",), "in_oct": in_oct_dev,
        "oct_slots": oct_slots_dev.reshape(n_s), "n_ch": n_c, "n_p": n_p}
    if f16:
        assert out_scales_dev is not None
        kd, wg = _rk(queue, transform)
        evt = _launch_with_wg_fallback(
            lambda k_, w_: dmk_scatter_octants_3d_schedule(
                k_, w_, accumulate=acc, fp16=True),
            queue, kd, (wg,), (1,), wait_for=ev,
            out_bits=out_proxy_dev, out_scales=out_scales_dev, **bkw)
        _dev.attach_event(out_scales_dev, evt)
    else:
        evt = _l2(
            lambda k_, iw, ow: dmk_scatter_octants_3d_schedule(
                k_, iw, ow, accumulate=acc, fp16=False),
            queue, transform, n_p, n_s, ev, out_proxy=out_proxy_dev, **bkw)
    _dev.attach_event(out_proxy_dev, evt)
    return evt
def dmk_gather_octant_leaves_3d(
    queue: _ClQ, charges_tree_dev: _ClA, weights_tree_dev: _ClA | None,
    oct_gidx_dev: _ClA, *, q_order: int, leaf_f16: tuple[_ClA, _ClA] | None = None,
    oct_lpos_dev: _ClA | None = None, transform: str = "auto",
    wait_for: Sequence[_ClE] | None = None, allocator: Any | None = None,
) -> tuple[_ClA, _ClE]:
    """Gather 8 octant leaves for a parent chunk into ``(nb, ch, 2,q,2,q,2,q)``."""
    _, cla_m = _require_pyopencl()
    n_b, n_c, q = (int(oct_gidx_dev.shape[0]), int(charges_tree_dev.shape[0]),
                   int(q_order))
    f16, wtd = (leaf_f16 is not None and oct_lpos_dev is not None), (
        weights_tree_dev is not None)
    dt = np.dtype(np.float32) if f16 else np.dtype(charges_tree_dev.dtype)
    out = cla_m.empty(queue, (n_b, n_c, 2, q, 2, q, 2, q), dtype=dt,
                      allocator=allocator)
    kw: dict[str, Any] = {"out_oct": out}
    deps: list[Any] = [out]
    chk: list[str] = []
    if f16:
        assert leaf_f16 is not None and oct_lpos_dev is not None
        kw.update(leaf_bits=leaf_f16[0].reshape(int(leaf_f16[0].shape[0]), n_c,
                  q, q, q), leaf_scales=leaf_f16[1], oct_lpos=oct_lpos_dev)
        deps += [leaf_f16[0], leaf_f16[1], oct_lpos_dev]
        chk.append("oct_lpos")
    else:
        kw["values"], deps = charges_tree_dev, [*deps, charges_tree_dev]
    if (not f16) or wtd:
        kw["oct_gidx"] = oct_gidx_dev.reshape(n_b, 8, q, q, q)
        deps.append(oct_gidx_dev)
        chk.append("oct_gidx")
    if wtd:
        kw["weights"], deps = weights_tree_dev, [*deps, weights_tree_dev]
    return _att(out, _l2(
        lambda k_, iw, ow: dmk_gather_octant_leaves_3d_schedule(
            k_, iw, ow, weighted=wtd, fp16=f16),
        queue, transform, q, n_b, _ev(wait_for, *deps),
        checking_once=tuple(chk), **kw))
def dmk_scatter_octant_leaves_3d(
    queue: _ClQ, in_oct_dev: _ClA, oct_gidx_dev: _ClA, out_pot_tree_dev: _ClA, *,
    q_order: int, transform: str = "auto", wait_for: Sequence[_ClE] | None = None,
) -> _ClE:
    """Scatter 8 octant leaf potentials from ``(nb, ch, 2,q,2,q,2,q)`` to tree."""
    n_b, n_c, q = (int(oct_gidx_dev.shape[0]), int(out_pot_tree_dev.shape[0]),
                   int(q_order))
    evt = _l2(
        dmk_scatter_octant_leaves_3d_schedule, queue, transform, q, 8 * n_b,
        _ev(wait_for, in_oct_dev, oct_gidx_dev, out_pot_tree_dev),
        checking_once=("oct_gidx",), in_oct=in_oct_dev,
        oct_gidx=oct_gidx_dev.reshape(8 * n_b, q, q, q),
        out_pts=out_pot_tree_dev, n_ch=n_c,
    )
    _dev.attach_event(out_pot_tree_dev, evt)
    return evt

__all__ = [
    "build_symmetric_pw_half_inv_mats", "build_symmetric_pw_real_mats",
    "dmk_gather_octant_leaves_3d", "dmk_gather_octant_leaves_3d_fp16_kernel",
    "dmk_gather_octant_leaves_3d_fp16_unweighted_kernel",
    "dmk_gather_octant_leaves_3d_kernel", "dmk_gather_octant_leaves_3d_schedule",
    "dmk_gather_octant_leaves_3d_unweighted_kernel", "dmk_gather_octants_3d",
    "dmk_gather_octants_3d_fp16_kernel", "dmk_gather_octants_3d_kernel",
    "dmk_gather_octants_3d_schedule", "dmk_real_contract_axis",
    "dmk_real_contract_last_cpu_kernel", "dmk_real_contract_last_cpu_schedule",
    "dmk_real_contract_mid_cpu_kernel", "dmk_real_contract_mid_cpu_schedule",
    "dmk_scatter_octant_leaves_3d", "dmk_scatter_octant_leaves_3d_kernel",
    "dmk_scatter_octant_leaves_3d_schedule", "dmk_scatter_octants_3d",
    "dmk_scatter_octants_3d_fp16_kernel", "dmk_scatter_octants_3d_kernel",
    "dmk_scatter_octants_3d_schedule", "dmk_sym_proxy2pw_3d", "dmk_sym_pw2proxy_3d",
    "p2pw_sym_ax0_prefold_cpu_kernel", "p2pw_sym_ax0_prefold_cpu_schedule",
    "p2pw_sym_ax21_fused_cpu_kernel", "p2pw_sym_ax21_fused_cpu_schedule",
    "p2pw_sym_planar_full_gpu_kernel", "p2pw_sym_planar_full_gpu_schedule",
    "p2pw_sym_planar_to_cplx_gpu_kernel", "p2pw_sym_real_half_kernel",
    "p2pw_sym_real_half_schedule", "pw2p_sym_ax0_prefold_cpu_kernel",
    "pw2p_sym_ax0_prefold_cpu_schedule", "pw2p_sym_ax12_fused_cpu_kernel",
    "pw2p_sym_ax12_fused_cpu_schedule", "pw2p_sym_cplx_to_planar_gpu_kernel",
    "pw2p_sym_full_gpu_schedule", "pw2p_sym_half_real_kernel",
    "pw2p_sym_half_real_schedule", "pw2p_sym_planar_full_gpu_kernel",
    "scatter_pack_fp16_boxes", "scatter_pack_fp16_boxes_kernel",
    "scatter_pack_fp16_boxes_schedule", "transpose_3d_batch",
    "transpose_3d_batch_kernel", "transpose_3d_batch_schedule",
]
for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
