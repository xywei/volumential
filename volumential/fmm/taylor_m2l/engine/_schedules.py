# SPDX-License-Identifier: MIT
"""Cached Loopty schedule wrappers and shared helpers for TaylorM2L engine."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Iterator, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import (
    SumpyTimingFuture,
    collect_events,
    to_host as _runtime_to_host,
)
from volumential.fmm.taylor_m2l import kernels as _tk
from volumential.fmm.taylor_m2l.kernels._launch import (
    _is_cl_array,  # noqa: F401
    _require_pyopencl,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


logger = logging.getLogger(__name__)
_T2E_AX_K = (
    "ring_of_mode", "cos_phi", "sin_phi", "c2_mode",
    "s2_mode", "sgn2_mode", "coef2_mode",
)
_E2T_AX_K = ("reinsch_coeff", "reinsch_sgn", "cos_out_scale", "sin_out_scale")
_POW_K = ("dec_pow", "u_re_pow", "u_im_pow", "v_re_pow", "v_im_pow")
_CID_K = ("cid_du_abs", "cid_du_sgn", "cid_dv_abs", "cid_dv_sgn")


def _engine_to_host(queue: Any, ary: Any) -> Any:
    pkg = sys.modules.get("volumential.fmm.taylor_m2l.engine")
    fn = getattr(pkg, "to_host", _runtime_to_host) if pkg else _runtime_to_host
    return fn(queue, ary)


def _spec3(dt: np.dtype[Any]) -> tuple[tuple[str, np.dtype[Any]], ...]:
    return (("T_val", dt), ("T_mat", dt), ("T_out", dt))


def _resolve_host_idx(
    queue: Any, arr: Any, ref: Any, cached: np.ndarray, dtype: Any
) -> np.ndarray:
    return (
        cached if arr is ref
        else np.asarray(_engine_to_host(queue, arr), dtype=dtype)
    )


def _iter_nonempty_levels(
    lstarts: np.ndarray, nlevels: int
) -> Iterator[tuple[int, int, int]]:
    for lev in range(nlevels):
        s0, s1 = int(lstarts[lev]), int(lstarts[lev + 1])
        if s0 < s1:
            yield lev, s0, s1


def _opencl_timing(queue: Any, t0: Any, evt: Any) -> SumpyTimingFuture:
    cl, _ = _require_pyopencl()
    end = cl.enqueue_marker(queue, wait_for=[evt] if evt is not None else None)
    return SumpyTimingFuture(queue, [], markers=(t0, end))


def _complex_pairs(a: Any, b: Any, is_complex: bool) -> tuple[tuple[Any, Any], ...]:
    return ((a.re, b.re), (a.im, b.im)) if is_complex else ((a, b),)


def _combine_complex_pot(
    queue: Any, pot_re: Any, pot_im: Any, dtype: np.dtype[Any], *, on_device: bool
) -> Any:
    re_h = np.asarray(
        _engine_to_host(queue, pot_re) if on_device else pot_re, dtype=np.float64
    )
    im_h = np.asarray(
        _engine_to_host(queue, pot_im) if on_device else pot_im, dtype=np.float64
    )
    comb = np.ascontiguousarray(re_h + 1j * im_h, dtype=dtype)
    return _require_pyopencl()[1].to_device(queue, comb) if on_device else comb


def _bind_acc(fn: Callable[..., Any], accumulate: bool) -> Callable[..., Any]:
    @lru_cache(maxsize=64)
    def _wrapped(tk: str = "auto", wg: int = 1, owg: int = 1) -> Any:
        return fn(tk, wg, owg, accumulate=accumulate)

    return _wrapped


_m2m_acc_sched = _bind_acc(_tk.taylor_m2m_apply_wh_schedule, True)
_sparse_ow_sched = _bind_acc(_tk.taylor_sparse_apply_schedule, False)
_sparse_acc_sched = _bind_acc(_tk.taylor_sparse_apply_schedule, True)
_dense_ow_sched = _bind_acc(_tk.taylor_dense_matvec_schedule, False)
_dense_acc_sched = _bind_acc(_tk.taylor_dense_matvec_schedule, True)
_dense_cplx_ow_sched = _bind_acc(_tk.taylor_dense_matvec_complex_schedule, False)
_dense_cplx_acc_sched = _bind_acc(_tk.taylor_dense_matvec_complex_schedule, True)
_l2p_ow_sched = _bind_acc(_tk.taylor_l2p_volume_schedule, False)
_list34_ow_sched = _bind_acc(_tk.taylor_list34_csr_schedule, False)
_list34_acc_sched = _bind_acc(_tk.taylor_list34_csr_schedule, True)
_e2t_bessel_ow_sched = _bind_acc(_tk.taylor_e2t_bessel_radial_schedule, False)
_e2t_bessel_acc_sched = _bind_acc(_tk.taylor_e2t_bessel_radial_schedule, True)


class _HostTimingFuture:
    """Zero-OpenCL wall-time future compatible with :class:`TimingRecorder`."""

    def __init__(self, elapsed_s: float) -> None:
        self._elapsed_s = float(elapsed_s)

    def __call__(self) -> float:
        return self._elapsed_s


class _SplitComplexLevel:
    """Split-complex SoA ``(re, im)`` expansion buffer for one tree level."""

    def __init__(self, re: pyopencl.array.Array, im: pyopencl.array.Array) -> None:
        self.re, self.im = re, im

    def __iadd__(self, other: _SplitComplexLevel) -> _SplitComplexLevel:
        self.re += other.re
        self.im += other.im
        return self

    def __add__(self, other: _SplitComplexLevel) -> _SplitComplexLevel:
        return _SplitComplexLevel(self.re + other.re, self.im + other.im)


def _real_levels(levels: Any, is_complex: bool) -> list[list[Any]]:
    return (
        [[lv.re for lv in levels], [lv.im for lv in levels]]
        if is_complex else [list(levels)]
    )


def _any_pairs(infos: Any) -> bool:
    return any(int(getattr(inf, "count", 0)) > 0 for inf in infos if inf is not None)


class _LevelExpansionList(list):
    """Per-level expansion list supporting ``+`` and ``+=`` for native drivers."""

    def __iadd__(self, other: Any) -> _LevelExpansionList:
        for i in range(len(self)):
            self[i] += other[i]
        return self

    def __add__(self, other: Any) -> _LevelExpansionList:
        return _LevelExpansionList(self[i] + other[i] for i in range(len(self)))


class _TaylorTreeIndepProxy:
    """Minimal tree-independent metadata container for PDE-conforming engines."""

    def __init__(self, target_kernels: Sequence[Any]) -> None:
        self.target_kernels = tuple(target_kernels)


def _quantize_fp16_box_rows(
    queue: cl.CommandQueue, arr_dev: pyopencl.array.Array, allocator: Any
) -> tuple[pyopencl.array.Array, pyopencl.array.Array]:
    _, cla = _require_pyopencl()
    h = np.asarray(_engine_to_host(queue, arr_dev), dtype=np.float32)
    rm, f32 = np.max(np.abs(h), axis=1), np.float32
    sc = np.ascontiguousarray(
        np.where(rm > 0.0, np.maximum(rm / f32(32768.0), f32(1e-30)), f32(1.0)),
        dtype=np.float32,
    )
    bits = np.ascontiguousarray(
        np.where(rm[:, None] > 0.0, h / sc[:, None], f32(0.0)).astype(np.float16)
    ).view(np.uint16)
    return (
        cla.to_device(queue, bits, allocator=allocator),
        cla.to_device(queue, sc, allocator=allocator),
    )


def _run_sep_e2e_csr(
    queue: cl.CommandQueue, w_re: pyopencl.array.Array, w_im: pyopencl.array.Array,
    dec_pow: pyopencl.array.Array, u_re_pow: pyopencl.array.Array,
    u_im_pow: pyopencl.array.Array, v_re_pow: pyopencl.array.Array,
    v_im_pow: pyopencl.array.Array, cid_du_abs: pyopencl.array.Array,
    cid_du_sgn: pyopencl.array.Array, cid_dv_abs: pyopencl.array.Array,
    cid_dv_sgn: pyopencl.array.Array, cid_dd_idx: pyopencl.array.Array,
    pair_sbox_rows: Rows, pair_cid_rows: Rows, v_re: pyopencl.array.Array,
    v_im: pyopencl.array.Array, *, use_fp16_storage: bool, transform: str,
    allocator: Any, wait_for: Sequence[cl.Event],
) -> cl.Event:
    nt, ne = int(v_re.shape[0]), int(v_re.shape[1])
    cmn = {
        "dec_pow": dec_pow, "u_re_pow": u_re_pow, "u_im_pow": u_im_pow,
        "v_re_pow": v_re_pow, "v_im_pow": v_im_pow, "cid_du_abs": cid_du_abs,
        "cid_du_sgn": cid_du_sgn, "cid_dv_abs": cid_dv_abs,
        "cid_dv_sgn": cid_dv_sgn, "cid_dd_idx": cid_dd_idx,
        "pair_sbox": pair_sbox_rows, "pair_cid": pair_cid_rows,
        "v_re": v_re, "v_im": v_im,
    }
    if use_fp16_storage:
        for ev in wait_for:
            ev.wait()
        wrb, wrs = _quantize_fp16_box_rows(queue, w_re, allocator)
        wib, wis = _quantize_fp16_box_rows(queue, w_im, allocator)
        evt = _tk.launch_2d(
            _tk.taylor_e2e_sep_fp16_csr_schedule, queue, transform, ne, nt, (),
            {"w_re_bits": wrb, "w_im_bits": wib, "w_re_scales": wrs,
             "w_im_scales": wis, **cmn},
            wait_for=None,
        )
        evt.wait()
        del wrb, wrs, wib, wis
        return evt
    return _tk.launch_2d(
        _tk.taylor_e2e_sep_csr_schedule, queue, transform, ne, nt,
        _spec3(np.dtype(v_re.dtype)), {"w_re": w_re, "w_im": w_im, **cmn},
        wait_for=wait_for,
    )


def _run_opencl_sep_2d_cone_m2l(
    self: Any, plan_lv: Any, dev_ops: Any, mp_lev: Any, loc_lev: Any,
    wait_for: Sequence[Any], *,
    pre_swap: Callable[[int], tuple[Any, Any]],
    post_swap: Callable[[int], tuple[Any, Any]],
    rad_t2e: Callable[..., Any], rad_e2t: Callable[..., Any],
    lifting_ops: Any = None,
) -> Any:
    """Shared OpenCL :math:`2d`-cone driver for monomial and Bessel M2L."""
    cl, cla = _require_pyopencl()
    ops, q, alloc = dev_ops.ops, self.queue, self._mem_pool
    tf, dt = self.config.transform, self.work_dtype
    nb, n_modes = plan_lv.n_src_lev, int(mp_lev.shape[1])
    nm, nlam, is_bih = ops.n_m, ops.rule.n_lam, ops.n_gamma == 4
    sp3, one, njm = _spec3(dt), dt.type(1.0), nlam * nm
    evt = cl.enqueue_marker(q, wait_for=list(wait_for) or None)
    mk = lambda sh: cla.empty(q, sh, dtype=dt, allocator=alloc)  # noqa: E731
    rot, lrot = mk((nb, n_modes)), mk((nb, n_modes))
    cp0, cn0 = mk((nb, nlam, 2 * nm)), mk((nb, nlam, 2 * nm))
    sh4 = (nb, nlam, 2, nm)
    cp1, cn1 = (mk((nb, nlam, 2 * nm)), mk((nb, nlam, 2 * nm))) if is_bih else (
        None, None
    )

    for ax in range(self.dim):
        hp, hn = (plan_lv.direct_cones[2 * ax + k].n_pairs > 0 for k in (0, 1))
        if not hp and not hn:
            continue
        pv, pc = pre_swap(ax)
        if pv is None or pc is None:
            mfr = mp_lev
        else:
            evt = _tk.launch_2d(
                _sparse_ow_sched, q, tf, n_modes, nb, sp3,
                {"inp": mp_lev, "w_val": pv, "w_col": pc, "scale": one, "out": rot},
                wait_for=[evt],
            )
            mfr = rot
        evt = rad_t2e(mfr, cp0, cn0, cp1, cn1, evt)
        nex = ops.rule.mode_counts_by_axis[ax]
        w0r, w0i, v0r, v0i = (mk((nb, nex)) for _ in range(4))
        dp0, dn0 = mk((nb, 2, nlam, nm)), mk((nb, 2, nlam, nm))
        w1r, w1i, v1r, v1i, dp1, dn1 = (
            (*(mk((nb, nex)) for _ in range(4)),
             mk((nb, 2, nlam, nm)), mk((nb, 2, nlam, nm)))
            if is_bih else (None,) * 6
        )
        t2e_tbl = {
            **{k: getattr(dev_ops, f"{k}_dev")[ax] for k in _T2E_AX_K},
            "even_m_rev": dev_ops.even_m_rev_dev,
            "odd_m_rev": dev_ops.odd_m_rev_dev, "zero_m": dev_ops.zero_m_dev,
        }
        e2t_tbl = {
            "ring_mode_rev_idx": dev_ops.ring_mode_rev_idx_dev[ax],
            "ring_valid": dev_ops.ring_valid_dev[ax],
            "jm_ring": dev_ops.jm_ring_dev, "jm_is_odd": dev_ops.jm_is_odd_dev,
            **{k: getattr(dev_ops, f"e2t_{k}_dev")[ax] for k in _E2T_AX_K},
        }
        pows = tuple(getattr(dev_ops, f"{k}_dev")[ax] for k in _POW_K)
        c_rows = (
            (2 * ax, cp0.reshape(sh4), cp1.reshape(sh4) if cp1 is not None else None,
             dp0, dp1, hp),
            (2 * ax + 1, cn0.reshape(sh4),
             cn1.reshape(sh4) if cn1 is not None else None, dn0, dn1, hn),
        )
        for cid, cr0, cr1, dr0, dr1, act in c_rows:
            if not act:
                fills = [dr0, *([dr1] if is_bih and dr1 is not None else ())]
                for fb in fills:
                    fb.fill(0, queue=q)
                evt = cl.enqueue_marker(q, wait_for=collect_events([evt], *fills))
                continue
            for cr, wr, wi in (
                (cr0, w0r, w0i), *([(cr1, w1r, w1i)] if is_bih else [])
            ):
                evt = _tk.launch_2d(
                    _tk.taylor_t2e_azimuthal_rec_schedule, q, tf, nex, nb, sp3,
                    {"c_ring": cr, "w_re": wr, "w_im": wi, **t2e_tbl},
                    wait_for=[evt],
                )
            if is_bih:
                csr = plan_lv.direct_cones[cid]
                evt = _tk.launch_2d(
                    _tk.taylor_e2e_biharmonic_sep_csr_schedule, q, tf, nex, nb, sp3,
                    {
                        "w0_re": w0r, "w0_im": w0i, "w1_re": w1r, "w1_im": w1i,
                        "f_dd_pow": dev_ops.f_dd_pow_dev[ax],
                        **dict(zip(_POW_K, pows, strict=True)),
                        **{k: getattr(dev_ops, f"{k}_dev")[cid] for k in _CID_K},
                        "cid_dd_idx": dev_ops.cid_dd3_dev[cid],
                        "pair_sbox": csr.pair_sbox_rows,
                        "pair_cid": csr.pair_cid_rows,
                        "v0_re": v0r, "v0_im": v0i, "v1_re": v1r, "v1_im": v1i,
                    },
                    wait_for=[evt],
                )
            else:
                mz = plan_lv.merge_z[cid] if cid < 2 else None
                my = plan_lv.merge_y[cid - 2] if 2 <= cid < 4 else None
                if (ms := mz if mz is not None else my) is not None:
                    ur, ui = mk((ms.n_src_slabs, nex)), mk((ms.n_src_slabs, nex))
                    qr, qi = mk((ms.n_tgt_slabs, nex)), mk((ms.n_tgt_slabs, nex))
                    evt = _tk.launch_2d(
                        _tk.taylor_e2e_merge_schedule, q, tf, nex, ms.n_src_slabs,
                        sp3,
                        {"w_re": w0r, "w_im": w0i,
                         "slab_children": ms.src_children_dev,
                         "slab_valid": ms.src_valid_dev,
                         "sh_re": ms.merge_re_dev, "sh_im": ms.merge_im_dev,
                         "u_re": ur, "u_im": ui},
                        wait_for=[evt],
                    )
                    evt = _run_sep_e2e_csr(
                        q, ur, ui, *pows, ms.slab_du_abs_dev, ms.slab_du_sgn_dev,
                        ms.slab_dv_abs_dev, ms.slab_dv_sgn_dev, ms.slab_dd3_dev,
                        ms.slab_sbox_rows, ms.slab_cid_rows, qr, qi,
                        use_fp16_storage=self._use_fp16_e2e, transform=tf,
                        allocator=alloc, wait_for=[evt],
                    )
                    sp_sc, sp_a = (
                        (_tk.taylor_e2e_split_z_schedule, {
                            "tgt_slab0": mz.tgt_slab0_dev,
                            "tgt_slab1": mz.tgt_slab1_dev,
                            "tgt_has1": mz.tgt_has1_dev,
                            "tgt_use_decay0": mz.tgt_use_decay0_dev,
                            "tgt_xy_id": mz.tgt_xy_id_dev,
                            "decay_one": mz.decay_one_dev,
                            "xy_re": mz.split_xy_re_dev, "xy_im": mz.split_xy_im_dev,
                        }) if mz is not None else
                        (_tk.taylor_e2e_split_y_schedule, {
                            "tgt_slab": my.tgt_slab_dev, "tgt_x_id": my.tgt_x_id_dev,
                            "x_re": my.split_x_re_dev, "x_im": my.split_x_im_dev,
                        })
                    )
                    evt = _tk.launch_2d(
                        sp_sc, q, tf, nex, nb, sp3,
                        {"q_re": qr, "q_im": qi, "v_re": v0r, "v_im": v0i, **sp_a},
                        wait_for=[evt],
                    )
                    del ur, ui, qr, qi
                else:
                    csr = plan_lv.direct_cones[cid]
                    evt = _run_sep_e2e_csr(
                        q, w0r, w0i, *pows,
                        *(getattr(dev_ops, f"{k}_dev")[cid]
                          for k in (*_CID_K, "cid_dd3")),
                        csr.pair_sbox_rows, csr.pair_cid_rows, v0r, v0i,
                        use_fp16_storage=self._use_fp16_e2e, transform=tf,
                        allocator=alloc, wait_for=[evt],
                    )
            if lifting_ops is not None:
                from volumential.fmm.taylor_m2l._lifting import (
                    apply_cone_lifting_opencl,
                )

                evt = apply_cone_lifting_opencl(
                    q, lifting_ops, cid, tf, dt, v0r, v0i, w0r, w0i,
                    v1_re=v1r, v1_im=v1i, out1_re=w1r, out1_im=w1i, wait_for=[evt],
                )
                e0r, e0i, e1r, e1i = w0r, w0i, w1r, w1i
            else:
                e0r, e0i, e1r, e1i = v0r, v0i, v1r, v1i
            for vr, vi, dr in (
                (e0r, e0i, dr0), *([(e1r, e1i, dr1)] if is_bih else [])
            ):
                assert dr is not None
                evt = _tk.launch_2d(
                    _tk.taylor_e2t_azimuthal_rec_schedule, q, tf, njm, nb, sp3,
                    {"v_re": vr, "v_im": vi, "d_out": dr.reshape((nb, 2, njm)),
                     **e2t_tbl},
                    wait_for=[evt],
                )
        del w0r, w0i, v0r, v0i, w1r, w1i, v1r, v1i
        qv, qc = post_swap(ax)
        direct = qv is None or qc is None
        evt = rad_e2t(dp0, dn0, dp1, dn1, direct, loc_lev if direct else lrot, evt)
        del dp0, dn0, dp1, dn1
        if not direct:
            evt = _tk.launch_2d(
                _sparse_acc_sched, q, tf, n_modes, nb, sp3,
                {"inp": lrot, "w_val": qv, "w_col": qc, "scale": one,
                 "out": loc_lev},
                wait_for=[evt],
            )

    if lifting_ops is not None:
        from volumential.fmm.taylor_m2l._lifting import apply_cone_monopole_opencl

        evt = apply_cone_monopole_opencl(
            q, lifting_ops, plan_lv, dev_ops, mp_lev, loc_lev,
            transform=tf, dt=dt, wait_for=[evt],
        )
    elif abs(ops.monopole_const) > 0.0 and plan_lv.all_cousins_sbox_rows is not None:
        csc = dt.type(
            ops.global_scale * ops.monopole_const * (ops.monopole_b_norm**2)
        )
        evt = _tk.launch_1d(
            _tk.taylor_biharmonic_monopole_csr_schedule, q, tf, sp3,
            {"mpole": mp_lev, "pair_sbox": plan_lv.all_cousins_sbox_rows,
             "zero_mode": dev_ops.zero_mode_dev, "const_scale": csc,
             "loc": loc_lev},
            wait_for=[evt],
        )
    del rot, lrot, cp0, cn0, cp1, cn1
    loc_lev.add_event(evt)
    return evt
