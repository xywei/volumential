# SPDX-License-Identifier: MIT
"""Unified backend-agnostic Stages 1-7 execution for DMKBoxTreeSolver."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from volumential._runtime.device import attach_event
from volumential.dmk._native_c._kernels import _alloc_buf
from volumential.dmk._native_c._ops import (
    pw_colleague_translate_native_c,
    pw_directional_colleague_translate_native_c,
)
from volumential.dmk.ops import (
    pw_colleague_translate,
    pw_colleague_translate_batch,
    pw_directional_colleague_translate,
    pw_directional_colleague_translate_batch,
)
from volumential.dmk.solver._device_cache import _require_pyopencl, _upload_host
from volumential.dmk.solver._plans import _LevelPWPlan, _PWSlabPlan
from volumential.dmk.solver._solver_pw_plans import _DMKSolverPWPlansBase


class _DMKSolverStagesBase(_DMKSolverPWPlansBase):
    """Backend-agnostic Stages 1-7 execution for OpenCL and ``loopty-c``."""

    def _maybe_free_pool(self, alloc: Any, evt: Any, *, min_blocks: int = 1) -> None:
        """Free held OpenCL memory pool blocks when above *min_blocks*."""
        if alloc is not None and getattr(alloc, "held_blocks", 0) >= min_blocks:
            if evt is not None:
                evt.wait()
            alloc.free_held()

    def _run_stage1_p2proxy(
        self, charges_d: Any, weights_d: Any | None, leaf_chunk: int, *,
        tf: str, alloc: Any, n_rhs: int = 1,
    ) -> tuple[Any, tuple[Any, Any] | None, bool]:
        """Stage 1: Stored leaf P2Proxy + fused streamed Leaf2Parent."""
        nci, qsh = n_rhs * self.n_in, (self.q_order,) * self.dim
        evt = self._fill_shards_zero(self._proxy_q_shards, self._proxy_q_scales, [])
        leaf_f16: tuple[Any, Any] | None = None
        if self._use_fp16_storage and self.n_leaves > 0:
            raw_l, evt = self._gather_leaf_particles(
                charges_d, self.leaf_gather_idx_dev, weights=None,
                tf=tf, alloc=alloc, evt=evt,
            )
            b2, s1, evt = self._per_box_rescale(
                raw_l.reshape(self.n_leaves * nci, self.n_q),
                tf=tf, alloc=alloc, evt=evt,
            )
            leaf_f16 = (
                b2.reshape(self.n_leaves, nci, self.n_q),
                s1.reshape(self.n_leaves, nci),
            )

        st_g = self._stored_leaf_gather_idx_dev
        st_p = self._stored_leaf_proxy_slots_dev
        if st_g is not None and st_p is not None:
            for c0 in range(0, self._n_stored_leaves, leaf_chunk):
                c1 = min(self._n_stored_leaves, c0 + leaf_chunk)
                lp = (
                    None if self._stored_leaf_pos_dev is None
                    else self._stored_leaf_pos_dev[c0:c1]
                )
                lq, evt = self._load_leaf_chunk(
                    charges_d, weights_d, st_g[c0:c1], lp, leaf_f16,
                    tf=tf, alloc=alloc, evt=evt,
                )
                pq, evt = self._tensor_contract_nd(
                    lq.reshape(c1 - c0, nci, *qsh), self.p2proxy_mats_dev,
                    tf=tf, alloc=alloc, evt=evt,
                )
                evt = self._scatter_proxy(
                    pq, st_p[c0:c1], self._proxy_q_shards, accumulate=False,
                    transform=tf, wait_for=[evt], allocator=alloc,
                )

        did_chk = False
        sh_pa = self._streamed_shared_parent_slots_dev
        if sh_pa is not None:
            n_sl = int(sh_pa.size)
            oct_ok = (
                self.dim == 3 and not self.is_complex
                and len(self._proxy_q_shards) == 1
                and self._streamed_oct_gidx_dev is not None
            )
            if oct_ok:
                assert self._streamed_oct_gidx_dev is not None
                q_o, n_p = self.q_order, self.n_proxy
                b_pa = (
                    max(
                        8 * self.n_q, 4 * q_o * q_o * n_p,
                        2 * q_o * n_p * n_p, n_p**3,
                    )
                    * 2 * nci * self.proxy_dtype.itemsize
                )
                o_chk = max(1, self.max_workspace_bytes // max(1, b_pa))
                did_chk = n_sl > o_chk
                d_sl = (
                    None if self._use_fp16_storage
                    else self._streamed_shared_parent_slice
                )
                for c0 in range(0, n_sl, o_chk):
                    c1 = min(n_sl, c0 + o_chk)
                    slp = (
                        None if self._streamed_oct_lpos_dev is None
                        else self._streamed_oct_lpos_dev[c0:c1]
                    )
                    in_o, evt = self._gather_octant_leaves_3d(
                        charges_d, weights_d, self._streamed_oct_gidx_dev[c0:c1],
                        leaf_f16=leaf_f16, sub_lpos=slp, n_ch=nci,
                        tf=tf, alloc=alloc, evt=evt,
                    )
                    od = (
                        self._proxy_q_shards[0][d_sl[0] + c0 : d_sl[0] + c1]
                        if d_sl is not None else None
                    )
                    coa, evt = self._octant_coarsen_3d(
                        in_o, self._m_l2p_stack_dev, q_o, n_p,
                        mat_t=self._m_l2p_stack_t, out_dev=od,
                        tf=tf, alloc=alloc, evt=evt,
                    )
                    if d_sl is None:
                        evt = self._scatter_proxy(
                            coa, sh_pa[c0:c1], self._proxy_q_shards,
                            accumulate=False, transform=tf, wait_for=[evt],
                            allocator=alloc,
                        )
            else:
                did_chk = n_sl > leaf_chunk
                act = [
                    (s, g, lp)
                    for s, (g, lp) in enumerate(
                        zip(
                            self._streamed_slot_gather_idx_dev,
                            self._streamed_slot_leaf_pos_dev,
                            strict=True,
                        )
                    )
                    if g is not None
                ]
                for c0 in range(0, n_sl, leaf_chunk):
                    c1, acc = min(n_sl, c0 + leaf_chunk), None
                    for sl, gx, lp in act:
                        lq, evt = self._load_leaf_chunk(
                            charges_d, weights_d, gx[c0:c1],
                            None if lp is None else lp[c0:c1],
                            leaf_f16, tf=tf, alloc=alloc, evt=evt,
                        )
                        acc, evt = self._tensor_contract_nd(
                            lq.reshape(c1 - c0, nci, *qsh),
                            self.leaf2parent_mats_dev[sl], out_dev=acc,
                            accumulate=(acc is not None), tf=tf,
                            alloc=alloc, evt=evt,
                        )
                    assert acc is not None
                    evt = self._scatter_proxy(
                        acc, sh_pa[c0:c1], self._proxy_q_shards,
                        accumulate=False, transform=tf, wait_for=[evt],
                        allocator=alloc,
                    )
        else:
            for sl, (gx, pa_s, lp) in enumerate(
                zip(
                    self._streamed_slot_gather_idx_dev,
                    self._streamed_slot_parent_slots_dev,
                    self._streamed_slot_leaf_pos_dev,
                    strict=True,
                )
            ):
                if gx is None or pa_s is None:
                    continue
                n_sl = int(pa_s.size)
                did_chk = did_chk or (n_sl > leaf_chunk)
                for c0 in range(0, n_sl, leaf_chunk):
                    c1 = min(n_sl, c0 + leaf_chunk)
                    lq, evt = self._load_leaf_chunk(
                        charges_d, weights_d, gx[c0:c1],
                        None if lp is None else lp[c0:c1],
                        leaf_f16, tf=tf, alloc=alloc, evt=evt,
                    )
                    cq, evt = self._tensor_contract_nd(
                        lq.reshape(c1 - c0, nci, *qsh),
                        self.leaf2parent_mats_dev[sl],
                        tf=tf, alloc=alloc, evt=evt,
                    )
                    evt = self._scatter_proxy(
                        cq, pa_s[c0:c1], self._proxy_q_shards, accumulate=True,
                        transform=tf, wait_for=[evt], allocator=alloc,
                    )
        if did_chk:
            self._maybe_free_pool(alloc, evt, min_blocks=24)
        return evt, leaf_f16, did_chk

    def _run_stage2_upward(
        self, *, tf: str, alloc: Any, evt: Any, n_rhs: int = 1
    ) -> Any:
        """Stage 2: Upward pass Proxy2Parent on stored proxy boxes."""
        nci = n_rhs * self.n_in
        for om in reversed(self.octant_levels):
            oct_ok = (
                self.dim == 3 and not self.is_complex
                and len(self._proxy_q_shards) == 1
                and om.shared_parents_dev is not None
                and om.oct_children_dev is not None
            )
            if oct_ok:
                sh_pa = om.shared_parents_dev
                n_pa = int(sh_pa.size)
                b_o = 12 * nci * (self.n_proxy**3) * self.proxy_dtype.itemsize
                o_chk = max(1, self.max_workspace_bytes // max(1, b_o))
                d_sl = None if self._use_fp16_storage else om.shared_parents_slice
                src_sc = (
                    self._proxy_q_scales[0]
                    if self._proxy_q_scales is not None else None
                )
                for c0 in range(0, n_pa, o_chk):
                    c1 = min(n_pa, c0 + o_chk)
                    in_o, evt = self._gather_octants_3d(
                        self._proxy_q_shards[0], om.oct_children_dev[c0:c1],
                        src_scales=src_sc, n_ch=nci, tf=tf, alloc=alloc, evt=evt,
                    )
                    od = (
                        self._proxy_q_shards[0][d_sl[0] + c0 : d_sl[0] + c1]
                        if d_sl is not None else None
                    )
                    coa, evt = self._octant_coarsen_3d(
                        in_o, self._m_coa_stack_dev, self.n_proxy, self.n_proxy,
                        mat_t=self._m_coa_stack_t, out_dev=od,
                        tf=tf, alloc=alloc, evt=evt,
                    )
                    if d_sl is None:
                        evt = self._scatter_proxy(
                            coa, sh_pa[c0:c1], self._proxy_q_shards,
                            accumulate=False, transform=tf, wait_for=[evt],
                            allocator=alloc,
                        )
            elif om.shared_parents_dev is not None:
                acc: Any | None = None
                for sl, ch_d in enumerate(om.slot_children_dev):
                    if ch_d is not None:
                        cq, evt = self._gather_proxy(
                            self._proxy_q_shards, ch_d, transform=tf,
                            wait_for=[evt], allocator=alloc,
                        )
                        acc, evt = self._tensor_contract_nd(
                            cq, self.proxy2parent_mats_dev[sl], out_dev=acc,
                            accumulate=(acc is not None), tf=tf,
                            alloc=alloc, evt=evt,
                        )
                if acc is not None:
                    evt = self._scatter_proxy(
                        acc, om.shared_parents_dev, self._proxy_q_shards,
                        accumulate=True, transform=tf, wait_for=[evt],
                        allocator=alloc,
                    )
            else:
                for sl, (ch_d, pa_d) in enumerate(
                    zip(om.slot_children_dev, om.slot_parents_dev, strict=True)
                ):
                    if ch_d is not None and pa_d is not None:
                        cq, evt = self._gather_proxy(
                            self._proxy_q_shards, ch_d, transform=tf,
                            wait_for=[evt], allocator=alloc,
                        )
                        coa, evt = self._tensor_contract_nd(
                            cq, self.proxy2parent_mats_dev[sl],
                            tf=tf, alloc=alloc, evt=evt,
                        )
                        evt = self._scatter_proxy(
                            coa, pa_d, self._proxy_q_shards, accumulate=True,
                            transform=tf, wait_for=[evt], allocator=alloc,
                        )
        return evt

    def _level_symbol_for_axis(self, lp: _LevelPWPlan, grad_axis: int | None) -> Any:
        """Return *lp*'s symbol (or ``1j * k_axis * symbol`` for gradient)."""
        if grad_axis is None:
            return lp.symbol_dev
        assert lp.k_axes_host is not None and lp.symbol_host is not None
        k_ax = lp.k_axes_host[grad_axis]
        sh = [1] * (2 + self.dim)
        sh[2 + grad_axis] = int(k_ax.size)
        sym = np.ascontiguousarray(
            lp.symbol_host * (1j * k_ax.reshape(sh)), dtype=self.complex_dtype
        )
        return _upload_host(self._exec_queue, sym)

    def _run_stage3_and_4_pw(
        self, *, tf: str, alloc: Any, evt: Any, n_rhs: int = 1,
        grad_axis: int | None = None,
    ) -> tuple[Any, bool]:
        """Stage 3 (Root) and Stage 4 (Difference) PW passes."""
        nci, nco, q = n_rhs * self.n_in, n_rhs * self.n_out, self._exec_queue
        evt = self._fill_shards_zero(
            self._proxy_u_shards, self._proxy_u_scales, [evt]
        )

        def _csr_tr(
            spw: Any, sym: Any, sh1: tuple[Any, ...], st: Any, sb: Any,
            sids: tuple[Any, ...], ev: Any,
        ) -> tuple[Any, Any]:
            if self._is_native_c:
                res = pw_colleague_translate_native_c(spw, sym, sh1, st, sb, sids)
                return res, None
            if n_rhs == 1:
                return pw_colleague_translate(
                    q, spw, sym, sh1, st, sb, sids,
                    transform=tf, wait_for=[ev], allocator=alloc,
                )
            pw_sh = tuple(int(s) for s in spw.shape[2:])
            loc, ev_o = pw_colleague_translate_batch(
                q, spw.reshape(int(spw.shape[0]), n_rhs, self.n_in, *pw_sh),
                sym, sh1, st, sb, sids, transform=tf, wait_for=[ev], allocator=alloc,
            )
            return loc.reshape(int(loc.shape[0]), nco, *pw_sh), ev_o

        def _dir_tr(
            spw: Any, sym: Any, shm: tuple[Any, ...], shp: tuple[Any, ...],
            nbm: tuple[Any, ...], nbp: tuple[Any, ...], hm: tuple[Any, ...],
            hp: tuple[Any, ...], ev: Any, *,
            inner_slice: tuple[int, int] | None = None,
            nbr_self_0: Any | None = None,
        ) -> tuple[Any, Any]:
            if self._is_native_c:
                return pw_directional_colleague_translate_native_c(
                    spw, sym, shm, shp, nbm, nbp, has_minus=hm, has_plus=hp,
                    inner_slice=inner_slice, nbr_self_0=nbr_self_0,
                    pool=self._host_scratch,
                ), None
            if n_rhs == 1:
                return pw_directional_colleague_translate(
                    q, spw, sym, shm, shp, nbm, nbp, has_minus_dev=hm,
                    has_plus_dev=hp, inner_slice=inner_slice,
                    nbr_self_0_dev=nbr_self_0, transform=tf,
                    wait_for=[ev], allocator=alloc,
                )
            pw_sh = tuple(int(s) for s in spw.shape[2:])
            loc, ev_o = pw_directional_colleague_translate_batch(
                q, spw.reshape(int(spw.shape[0]), n_rhs, self.n_in, *pw_sh),
                sym, shm, shp, nbm, nbp, has_minus_dev=hm, has_plus_dev=hp,
                inner_slice=inner_slice, nbr_self_0_dev=nbr_self_0,
                transform=tf, wait_for=[ev], allocator=alloc,
            )
            return loc.reshape(int(loc.shape[0]), nco, *pw_sh), ev_o

        rp = self.root_pw_plan
        rp_sym = self._level_symbol_for_axis(rp, grad_axis)
        sl0 = None if self._use_fp16_storage else (0, 1)
        evt = self._run_pw_pass(
            self._root_slot_dev, self._root_slot_dev, rp,
            lambda spw, ev: _csr_tr(
                spw, rp_sym, rp.shifts_1d_dev, rp.csr_starts_dev,
                rp.pair_sbox_dev, rp.pair_sids_1d_dev, ev,
            ),
            src_slice=sl0, tgt_slice=sl0, accumulate_tgt=False,
            tf=tf, alloc=alloc, evt=evt,
        )

        heavy = False
        direct_raw = len(self._proxy_q_shards) == 1 and not self._use_fp16_storage
        for lp in self.diff_pw_plans:
            if lp.n_active == 0 or lp.n_pairs == 0:
                continue
            acc_l = lp.level == 0
            lp_sym = self._level_symbol_for_axis(lp, grad_axis)
            eff_slabs = lp.slabs if n_rhs == 1 else self._get_batch_slabs(lp, n_rhs)
            if (
                eff_slabs is not None
                and lp.shifts_minus_dev is not None
                and lp.shifts_plus_dev is not None
            ):
                heavy = True
                self._maybe_free_pool(alloc, evt)
                pw_sh = tuple(int(s) for s in lp.symbol_dev.shape[2:])
                box_b = nci * int(math.prod(pw_sh)) * self.complex_dtype.itemsize
                carry: Any | None = None
                prev: _PWSlabPlan | None = None
                for si, slb in enumerate(eff_slabs):
                    nh = int(slb.halo_proxy_slots_dev.size)
                    ov_p = (
                        max(0, prev.halo_stop - slb.halo_start)
                        if (prev is not None and slb.plane_size > 0
                            and slb.halo_start >= 0 and prev.halo_stop >= 0)
                        else 0
                    )
                    n_ov = ov_p * slb.plane_size
                    if carry is not None and 0 < n_ov < nh:
                        if self._is_native_c:
                            spw = _alloc_buf(
                                self._host_scratch, "slab_src_pw",
                                (nh, nci, *pw_sh), self.complex_dtype,
                            )
                            spw[:n_ov] = carry
                            carry = None
                            sn, _ = self._gather_proxy(
                                self._proxy_q_shards,
                                slb.halo_proxy_slots_dev[n_ov:],
                                transform=tf, wait_for=[], allocator=alloc,
                            )
                            self._eval_proxy2pw(
                                sn, lp, out_pw_dev=spw[n_ov:],
                                tf=tf, alloc=alloc, evt=None,
                            )
                        else:
                            cl, cla = _require_pyopencl()
                            spw = cla.empty(
                                q, (nh, nci, *pw_sh), self.complex_dtype,
                                allocator=alloc,
                            )
                            cp_e = cl.enqueue_copy(
                                q, spw.data, carry.data,
                                byte_count=n_ov * box_b, wait_for=[evt],
                            )
                            carry = None
                            sn, ev_n = self._gather_proxy(
                                self._proxy_q_shards,
                                slb.halo_proxy_slots_dev[n_ov:],
                                transform=tf, wait_for=[evt], allocator=alloc,
                            )
                            _, ev_p2 = self._eval_proxy2pw(
                                sn, lp, out_pw_dev=spw[n_ov:],
                                tf=tf, alloc=alloc, evt=ev_n,
                            )
                            evt = cl.enqueue_marker(q, wait_for=[cp_e, ev_p2])
                    else:
                        carry = None
                        sp, evt = self._gather_proxy(
                            self._proxy_q_shards, slb.halo_proxy_slots_dev,
                            transform=tf, wait_for=[evt], allocator=alloc,
                        )
                        spw, evt = self._eval_proxy2pw(
                            sp, lp, tf=tf, alloc=alloc, evt=evt
                        )
                    if (
                        si + 1 < len(eff_slabs)
                        and slb.plane_size > 0 and slb.halo_stop >= 0
                    ):
                        nxt_h = eff_slabs[si + 1].halo_start
                        n_nx = (
                            max(0, slb.halo_stop - nxt_h) * slb.plane_size
                            if nxt_h >= 0 else 0
                        )
                        if (
                            0 < n_nx < nh
                            and n_nx * box_b <= self.max_workspace_bytes // 2
                        ):
                            if self._is_native_c:
                                carry = _alloc_buf(
                                    self._host_scratch, "slab_carry_pw",
                                    (n_nx, nci, *pw_sh), self.complex_dtype,
                                )
                                np.copyto(carry, spw[nh - n_nx :])
                            else:
                                cl, cla = _require_pyopencl()
                                carry = cla.empty(
                                    q, (n_nx, nci, *pw_sh),
                                    self.complex_dtype, allocator=alloc,
                                )
                                evt = cl.enqueue_copy(
                                    q, carry.data, spw.data,
                                    src_offset=(nh - n_nx) * box_b,
                                    byte_count=n_nx * box_b, wait_for=[evt],
                                )
                    lpw, evt = _dir_tr(
                        spw, lp_sym, lp.shifts_minus_dev, lp.shifts_plus_dev,
                        slb.nbr_minus_dev, slb.nbr_plus_dev,
                        slb.has_minus_dev, slb.has_plus_dev, evt,
                        inner_slice=(slb.inner_offset, slb.inner_count),
                        nbr_self_0=slb.nbr_self_0_dev,
                    )
                    del spw
                    if direct_raw and slb.tgt_slice is not None:
                        s0, s1 = slb.tgt_slice
                        _, evt = self._eval_pw2proxy(
                            lpw, lp, out_dev=self._proxy_u_shards[0][s0:s1],
                            accumulate=acc_l, tf=tf, alloc=alloc, evt=evt,
                        )
                    else:
                        lp_out, evt = self._eval_pw2proxy(
                            lpw, lp, tf=tf, alloc=alloc, evt=evt
                        )
                        evt = self._scatter_proxy(
                            lp_out, slb.tgt_proxy_slots_dev, self._proxy_u_shards,
                            accumulate=acc_l, transform=tf,
                            wait_for=[evt], allocator=alloc,
                        )
                    prev = slb
                self._maybe_free_pool(alloc, evt)
            elif lp.csr_chunks is not None:
                heavy = True
                self._maybe_free_pool(alloc, evt)
                prev_sh: tuple[int, int] | None = None
                for ch in lp.csr_chunks:
                    csh = (
                        int(ch.src_proxy_slots_dev.size),
                        int(ch.tgt_proxy_slots_dev.size),
                    )
                    if prev_sh is not None and csh != prev_sh:
                        self._maybe_free_pool(alloc, evt)
                    prev_sh = csh
                    evt = self._run_pw_pass(
                        ch.src_proxy_slots_dev, ch.tgt_proxy_slots_dev, lp,
                        lambda spw, ev, _lp=lp, _ch=ch, _s=lp_sym: _csr_tr(
                            spw, _s, _lp.shifts_1d_dev, _ch.csr_starts_dev,
                            _ch.pair_sbox_dev, _ch.pair_sids_1d_dev, ev,
                        ),
                        accumulate_tgt=acc_l, tf=tf, alloc=alloc, evt=evt,
                    )
                self._maybe_free_pool(alloc, evt)
            else:
                use_dir = all(
                    x is not None
                    for x in (
                        lp.nbr_minus_dev, lp.has_minus_dev, lp.nbr_plus_dev,
                        lp.has_plus_dev, lp.shifts_minus_dev, lp.shifts_plus_dev,
                    )
                )
                tr_fn = (
                    (
                        lambda spw, ev, _lp=lp, _s=lp_sym: _dir_tr(
                            spw, _s, _lp.shifts_minus_dev, _lp.shifts_plus_dev,  # type: ignore[arg-type]
                            _lp.nbr_minus_dev, _lp.nbr_plus_dev,  # type: ignore[arg-type]
                            _lp.has_minus_dev, _lp.has_plus_dev, ev,  # type: ignore[arg-type]
                        )
                    )
                    if use_dir
                    else (
                        lambda spw, ev, _lp=lp, _s=lp_sym: _csr_tr(
                            spw, _s, _lp.shifts_1d_dev, _lp.csr_starts_dev,
                            _lp.pair_sbox_dev, _lp.pair_sids_1d_dev, ev,
                        )
                    )
                )
                evt = self._run_pw_pass(
                    lp.active_boxes_dev, lp.active_boxes_dev, lp, tr_fn,
                    src_slice=lp.active_slice, tgt_slice=lp.active_slice,
                    accumulate_tgt=acc_l, tf=tf, alloc=alloc, evt=evt,
                )
        return evt, heavy

    def _run_stage5_downward(
        self, *, tf: str, alloc: Any, evt: Any, n_rhs: int = 1
    ) -> Any:
        """Stage 5: Downward pass Parent2Child on stored proxy boxes."""
        nco = n_rhs * self.n_out
        for om in self.octant_levels:
            oct_ok = (
                self.dim == 3 and not self.is_complex
                and len(self._proxy_u_shards) == 1
                and om.shared_parents_dev is not None
                and om.oct_children_dev is not None
            )
            if oct_ok:
                sh_pa = om.shared_parents_dev
                n_pa = int(sh_pa.size)
                b_o = 12 * nco * (self.n_proxy**3) * self.proxy_dtype.itemsize
                o_chk = max(1, self.max_workspace_bytes // max(1, b_o))
                d_sl = None if self._use_fp16_storage else om.shared_parents_slice
                o_sc = (
                    self._proxy_u_scales[0]
                    if self._proxy_u_scales is not None else None
                )
                for c0 in range(0, n_pa, o_chk):
                    c1 = min(n_pa, c0 + o_chk)
                    if d_sl is not None:
                        pu = self._proxy_u_shards[0][d_sl[0] + c0 : d_sl[0] + c1]
                    else:
                        pu, evt = self._gather_proxy(
                            self._proxy_u_shards, sh_pa[c0:c1], transform=tf,
                            wait_for=[evt], allocator=alloc,
                        )
                    oo, evt = self._octant_refine_3d(
                        pu, self._m_ref_stack_dev, self.n_proxy, self.n_proxy,
                        mat_t=self._m_ref_stack_t, tf=tf, alloc=alloc, evt=evt,
                    )
                    evt = self._scatter_octants_3d(
                        oo, om.oct_children_dev[c0:c1], self._proxy_u_shards[0],
                        out_scales=o_sc, n_ch=nco, tf=tf, evt=evt,
                    )
            elif om.shared_parents_dev is not None:
                pu, evt = self._gather_proxy(
                    self._proxy_u_shards, om.shared_parents_dev, transform=tf,
                    wait_for=[evt], allocator=alloc,
                )
                for sl, ch_d in enumerate(om.slot_children_dev):
                    if ch_d is not None:
                        cu, evt = self._tensor_contract_nd(
                            pu, self.parent2child_mats_dev[sl],
                            tf=tf, alloc=alloc, evt=evt,
                        )
                        evt = self._scatter_proxy(
                            cu, ch_d, self._proxy_u_shards, accumulate=True,
                            transform=tf, wait_for=[evt], allocator=alloc,
                        )
            else:
                for sl, (ch_d, pa_d) in enumerate(
                    zip(om.slot_children_dev, om.slot_parents_dev, strict=True)
                ):
                    if ch_d is not None and pa_d is not None:
                        pu, evt = self._gather_proxy(
                            self._proxy_u_shards, pa_d, transform=tf,
                            wait_for=[evt], allocator=alloc,
                        )
                        cu, evt = self._tensor_contract_nd(
                            pu, self.parent2child_mats_dev[sl],
                            tf=tf, alloc=alloc, evt=evt,
                        )
                        evt = self._scatter_proxy(
                            cu, ch_d, self._proxy_u_shards, accumulate=True,
                            transform=tf, wait_for=[evt], allocator=alloc,
                        )
        return evt

    def _run_stage6_proxy2p(
        self, leaf_chunk: int, *, tf: str, alloc: Any, evt: Any, n_rhs: int = 1
    ) -> tuple[Any, Any]:
        """Stage 6: Stored leaf Proxy2P + fused streamed Parent2Leaf."""
        nco = n_rhs * self.n_out
        if self._is_native_c:
            out_pot: Any = np.zeros((nco, self.n_pts), dtype=self.proxy_dtype)
        else:
            cl, cla = _require_pyopencl()
            out_pot = cla.zeros(
                self._exec_queue, (nco, self.n_pts), self.proxy_dtype
            )
            evt = cl.enqueue_marker(
                self._exec_queue, wait_for=[evt, *getattr(out_pot, "events", ())]
            )

        def _eval_sc(
            pu: Any, mats: tuple[Any, ...], gx: Any, nc: int, ev: Any
        ) -> Any:
            lu, ev = self._tensor_contract_nd(pu, mats, tf=tf, alloc=alloc, evt=ev)
            return self._scatter_add_leaf_particles(
                lu.reshape(nc, nco, self.n_q), gx, out_pot,
                accumulate=False, tf=tf, evt=ev,
            )

        st_g = self._stored_leaf_gather_idx_dev
        st_p = self._stored_leaf_proxy_slots_dev
        if st_g is not None and st_p is not None:
            for c0 in range(0, self._n_stored_leaves, leaf_chunk):
                c1 = min(self._n_stored_leaves, c0 + leaf_chunk)
                lpu, evt = self._gather_proxy(
                    self._proxy_u_shards, st_p[c0:c1], transform=tf,
                    wait_for=[evt], allocator=alloc,
                )
                evt = _eval_sc(lpu, self.proxy2p_mats_dev, st_g[c0:c1], c1 - c0, evt)

        sh_pa = self._streamed_shared_parent_slots_dev
        if sh_pa is not None:
            n_sl = int(sh_pa.size)
            oct_ok = (
                self.dim == 3 and not self.is_complex
                and len(self._proxy_u_shards) == 1
                and self._streamed_oct_gidx_dev is not None
            )
            if oct_ok:
                assert self._streamed_oct_gidx_dev is not None
                q_o, n_p = self.q_order, self.n_proxy
                b_pa = (
                    max(
                        8 * self.n_q, 4 * q_o * q_o * n_p,
                        2 * q_o * n_p * n_p, n_p**3,
                    )
                    * 2 * nco * self.proxy_dtype.itemsize
                )
                o_chk = max(1, self.max_workspace_bytes // max(1, b_pa))
                d_sl = (
                    None if self._use_fp16_storage
                    else self._streamed_shared_parent_slice
                )
                for c0 in range(0, n_sl, o_chk):
                    c1 = min(n_sl, c0 + o_chk)
                    if d_sl is not None:
                        pu = self._proxy_u_shards[0][d_sl[0] + c0 : d_sl[0] + c1]
                    else:
                        pu, evt = self._gather_proxy(
                            self._proxy_u_shards, sh_pa[c0:c1], transform=tf,
                            wait_for=[evt], allocator=alloc,
                        )
                    oo, evt = self._octant_refine_3d(
                        pu, self._m_p2l_stack_dev, n_p, q_o,
                        mat_t=self._m_p2l_stack_t, tf=tf, alloc=alloc, evt=evt,
                    )
                    evt = self._scatter_octant_leaves_3d(
                        oo, self._streamed_oct_gidx_dev[c0:c1], out_pot,
                        n_ch=nco, tf=tf, evt=evt,
                    )
            else:
                act = [
                    (s, g)
                    for s, g in enumerate(self._streamed_slot_gather_idx_dev)
                    if g is not None
                ]
                for c0 in range(0, n_sl, leaf_chunk):
                    c1 = min(n_sl, c0 + leaf_chunk)
                    pu, evt = self._gather_proxy(
                        self._proxy_u_shards, sh_pa[c0:c1], transform=tf,
                        wait_for=[evt], allocator=alloc,
                    )
                    for sl, gx in act:
                        evt = _eval_sc(
                            pu, self.parent2leaf_mats_dev[sl], gx[c0:c1],
                            c1 - c0, evt,
                        )
        else:
            for sl, (gx, pa_s) in enumerate(
                zip(
                    self._streamed_slot_gather_idx_dev,
                    self._streamed_slot_parent_slots_dev,
                    strict=True,
                )
            ):
                if gx is None or pa_s is None:
                    continue
                for c0 in range(0, int(pa_s.size), leaf_chunk):
                    c1 = min(int(pa_s.size), c0 + leaf_chunk)
                    pu, evt = self._gather_proxy(
                        self._proxy_u_shards, pa_s[c0:c1], transform=tf,
                        wait_for=[evt], allocator=alloc,
                    )
                    evt = _eval_sc(
                        pu, self.parent2leaf_mats_dev[sl], gx[c0:c1], c1 - c0, evt
                    )
        return out_pot, evt

    def _run_stage7_external_local(
        self, out_pot_d: Any, charges_d: Any, charges_loc_d: Any | None,
        weights_d: Any | None, weights_loc_d: Any | None,
        leaf_f16: tuple[Any, Any] | None, *, heavy_workspace: bool, tf: str,
        alloc: Any, evt: Any, n_rhs: int = 1, out_grad_tree: list[Any] | None = None,
    ) -> Any:
        """Stage 7 external ``local_evaluator`` callback (OpenCL + ``loopty-c``)."""
        loc_eval = self.local_evaluator
        assert loc_eval is not None
        q, nci = self._exec_queue, n_rhs * self.n_in
        loc_c = charges_loc_d if charges_loc_d is not None else charges_d
        loc_w = (
            weights_loc_d
            if (self.precision_mode == "mixed" and weights_loc_d is not None)
            else weights_d
        )
        use_bare = (
            bool(getattr(loc_eval, "_accepts_bare_density", False))
            and self._default_gl_weights_tree_dev is not None
            and weights_d is self._default_gl_weights_tree_dev
        )
        use_f16 = leaf_f16 is not None and bool(
            getattr(loc_eval, "_accepts_fp16_leaves", False)
        )
        cl, cla = _require_pyopencl() if not self._is_native_c else (None, None)
        if not self._is_native_c:
            if heavy_workspace or getattr(alloc, "held_blocks", 0) >= 24:
                self._maybe_free_pool(alloc, evt, min_blocks=1)
            elif not use_bare and not use_f16:
                attach_event(out_pot_d, evt)

        weighted_d: Any = None
        if not use_bare and not use_f16:
            if loc_w is None:
                weighted_d = loc_c
            elif self._is_native_c:
                weighted_d = np.ascontiguousarray(loc_c * loc_w[None, :])
            else:
                assert cla is not None
                weighted_d = cla.empty(
                    q, (nci, self.n_pts), dtype=loc_c.dtype, allocator=alloc
                )
                w1, cq = loc_w.with_queue(q), loc_c.with_queue(q)
                for ch in range(nci):
                    weighted_d[ch] = cq[ch]
                    weighted_d[ch] *= w1

        _missing = object()
        prev_tf = getattr(self, "_active_transform", _missing)
        self._active_transform = tf
        try:
            wkw: dict[str, Any] = {} if self._is_native_c else {"wait_for": [evt]}
            if self._is_native_c and not bool(
                getattr(loc_eval, "_supports_native_c", False)
            ):
                _, cla_m = _require_pyopencl()
                if self.queue is None:
                    raise ValueError(
                        "Custom OpenCL local_evaluator requires a queue."
                    )
                o_d = cla_m.to_device(self.queue, np.ascontiguousarray(out_pot_d))
                c_src = weighted_d if weighted_d is not None else loc_c
                c_d = cla_m.to_device(self.queue, np.ascontiguousarray(c_src))
                loc_eval(self, c_d, o_d, self.queue)
                np.copyto(out_pot_d, o_d.get(queue=self.queue))
                if out_grad_tree is not None:
                    g_fn = getattr(loc_eval, "eval_local_grad", None)
                    if g_fn is None:
                        raise NotImplementedError(
                            f"{type(loc_eval).__name__} lacks eval_local_grad"
                        )
                    g_d = cla_m.to_device(
                        self.queue, np.ascontiguousarray(out_grad_tree)
                    )
                    g_fn(
                        self, c_d, g_d, self.queue,
                        is_bare_density=use_bare,
                    )
                    np.copyto(out_grad_tree, g_d.get(queue=self.queue))
                return None

            c_arg = loc_c if (use_bare or use_f16) else weighted_d

            def _call_one(c_in: Any, o_in: Any, *, batch: bool) -> Any:
                fn: Any = loc_eval.evaluate_batch if batch else loc_eval
                if use_f16:
                    return fn(
                        self, c_in, o_in, q, is_bare_density=use_bare,
                        f_leaf_fp16=leaf_f16, weights_tree_dev=weights_d, **wkw,
                    )
                if use_bare:
                    return fn(self, c_in, o_in, q, is_bare_density=True, **wkw)
                return fn(self, c_in, o_in, q, **(wkw if batch else {}))

            if n_rhs > 1 and bool(getattr(loc_eval, "_supports_batch", False)):
                res_ev = _call_one(c_arg, out_pot_d, batch=True)
            elif n_rhs > 1:
                res_ev = None
                for r in range(n_rhs):
                    res_ev = _call_one(
                        c_arg[r * self.n_in : (r + 1) * self.n_in],
                        out_pot_d[r * self.n_out : (r + 1) * self.n_out],
                        batch=False,
                    )
            else:
                res_ev = _call_one(c_arg, out_pot_d, batch=False)

            if not self._is_native_c and cl is not None:
                if isinstance(res_ev, cl.Event):
                    evt = res_ev
                elif getattr(loc_eval, "_last_event", None) is not None:
                    evt = loc_eval._last_event

            if out_grad_tree is not None:
                g_fn = getattr(loc_eval, "eval_local_grad", None)
                if g_fn is None:
                    raise NotImplementedError(
                        f"{type(loc_eval).__name__} lacks eval_local_grad"
                    )
                g_ev = g_fn(
                    self, c_arg, out_grad_tree, q, is_bare_density=use_bare,
                    f_leaf_fp16=leaf_f16 if use_f16 else None,
                    weights_tree_dev=weights_d if use_f16 else None,
                    **({} if self._is_native_c else {"wait_for": [evt]}),
                )
                if (
                    not self._is_native_c and cl is not None
                    and isinstance(g_ev, cl.Event)
                ):
                    evt = g_ev
        finally:
            if not self._is_native_c and (
                heavy_workspace or getattr(alloc, "held_blocks", 0) >= 24
            ):
                self._maybe_free_pool(alloc, evt, min_blocks=1)
            if prev_tf is _missing:
                if hasattr(self, "_active_transform"):
                    delattr(self, "_active_transform")
            else:
                self._active_transform = prev_tf
        return evt
