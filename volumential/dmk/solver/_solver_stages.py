# SPDX-License-Identifier: MIT
"""Stages 1-7 execution methods for DMKBoxTreeSolver."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from volumential._runtime.device import attach_event
from volumential._runtime.precision import per_box_rescale_device
from volumential._runtime.tensor_ops import (
    gather_leaf_particles,
    scatter_add_leaf_particles,
    tensor_contract_nd,
)
from volumential.dmk.fast_ops import (
    dmk_gather_octant_leaves_3d,
    dmk_gather_octants_3d,
    dmk_scatter_octant_leaves_3d,
    dmk_scatter_octants_3d,
)
from volumential.dmk.ops import (
    pw_colleague_translate,
    pw_colleague_translate_batch,
    pw_directional_colleague_translate,
    pw_directional_colleague_translate_batch,
)
from volumential.dmk.solver._device_cache import (
    _require_pyopencl,
)
from volumential.dmk.solver._plans import _PWSlabPlan
from volumential.dmk.solver._solver_pw_plans import _DMKSolverPWPlansBase


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


class _DMKSolverStagesBase(_DMKSolverPWPlansBase):
    """Stages 1-7 tree-pass execution methods for DMKBoxTreeSolver."""

    def _run_stage1_p2proxy(
        self,
        charges_tree_dev: pyopencl.array.Array,
        weights_tree_dev: pyopencl.array.Array | None,
        leaf_chunk: int,
        *,
        tf: str,
        alloc: Any,
        n_rhs: int = 1,
    ) -> tuple[
        cl.Event, tuple[pyopencl.array.Array, pyopencl.array.Array] | None, bool
    ]:
        """Stage 1: Stored leaf P2Proxy + fused streamed Leaf2Parent."""
        queue = self.queue
        n_ch_in = n_rhs * self.n_in
        q_shape = (self.q_order,) * self.dim
        evt = self._fill_shards_zero(self._proxy_q_shards, self._proxy_q_scales, [])

        leaf_f16: tuple[pyopencl.array.Array, pyopencl.array.Array] | None = None
        if self._use_fp16_storage and self.n_leaves > 0:
            raw_leaf_flat, evt = gather_leaf_particles(
                queue,
                charges_tree_dev,
                self.leaf_gather_idx_dev,
                weights_dev=None,
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
            bits_2d, sc_1d, evt = per_box_rescale_device(
                queue,
                raw_leaf_flat.reshape(self.n_leaves * n_ch_in, self.n_q),
                transform=tf,
                wait_for=[evt],
                allocator=alloc,
            )
            del raw_leaf_flat
            leaf_f16 = (
                bits_2d.reshape(self.n_leaves, n_ch_in, self.n_q),
                sc_1d.reshape(self.n_leaves, n_ch_in),
            )

        if (
            self._stored_leaf_gather_idx_dev is not None
            and self._stored_leaf_proxy_slots_dev is not None
        ):
            for c0 in range(0, self._n_stored_leaves, leaf_chunk):
                c1 = min(self._n_stored_leaves, c0 + leaf_chunk)
                leaf_q, evt = self._load_leaf_chunk(
                    charges_tree_dev,
                    weights_tree_dev,
                    self._stored_leaf_gather_idx_dev[c0:c1],
                    None
                    if self._stored_leaf_pos_dev is None
                    else self._stored_leaf_pos_dev[c0:c1],
                    leaf_f16,
                    tf=tf,
                    alloc=alloc,
                    evt=evt,
                )
                leaf_proxy_q, evt = tensor_contract_nd(
                    queue,
                    leaf_q.reshape(c1 - c0, n_ch_in, *q_shape),
                    self.p2proxy_mats_dev,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del leaf_q
                evt = self._scatter_proxy(
                    leaf_proxy_q,
                    self._stored_leaf_proxy_slots_dev[c0:c1],
                    self._proxy_q_shards,
                    accumulate=False,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                del leaf_proxy_q

        did_chunk_work = False
        if self._streamed_shared_parent_slots_dev is not None:
            shared_pa = self._streamed_shared_parent_slots_dev
            n_sl = int(shared_pa.size)
            use_oct_factored = (
                self.dim == 3
                and not self.is_complex
                and len(self._proxy_q_shards) == 1
                and self._streamed_oct_gidx_dev is not None
            )
            if use_oct_factored:
                assert self._streamed_oct_gidx_dev is not None
                bytes_per_pa = (
                    max(
                        8 * self.n_q,
                        4 * self.q_order * self.q_order * self.n_proxy,
                        2 * self.q_order * self.n_proxy * self.n_proxy,
                        self.n_proxy**3,
                    )
                    * 2
                    * n_ch_in
                    * self.proxy_dtype.itemsize
                )
                oct_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_pa))
                did_chunk_work = n_sl > oct_chunk
                direct_slice = (
                    self._streamed_shared_parent_slice
                    if not self._use_fp16_storage
                    else None
                )
                for c0 in range(0, n_sl, oct_chunk):
                    c1 = min(n_sl, c0 + oct_chunk)
                    sub_gidx = self._streamed_oct_gidx_dev[c0:c1]
                    sub_lpos = (
                        None
                        if self._streamed_oct_lpos_dev is None
                        else self._streamed_oct_lpos_dev[c0:c1]
                    )
                    in_oct, evt = dmk_gather_octant_leaves_3d(
                        queue,
                        charges_tree_dev,
                        weights_tree_dev,
                        sub_gidx,
                        q_order=self.q_order,
                        leaf_f16=leaf_f16,
                        oct_lpos_dev=sub_lpos,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    if direct_slice is not None:
                        s0 = direct_slice[0] + c0
                        s1 = direct_slice[0] + c1
                        _, evt = self._octant_coarsen_3d(
                            in_oct,
                            self._m_l2p_stack_dev,
                            self.q_order,
                            self.n_proxy,
                            out_dev=self._proxy_q_shards[0][s0:s1],
                            tf=tf,
                            alloc=alloc,
                            evt=evt,
                        )
                        del in_oct
                    else:
                        coarsened_pa, evt = self._octant_coarsen_3d(
                            in_oct,
                            self._m_l2p_stack_dev,
                            self.q_order,
                            self.n_proxy,
                            tf=tf,
                            alloc=alloc,
                            evt=evt,
                        )
                        del in_oct
                        evt = self._scatter_proxy(
                            coarsened_pa,
                            shared_pa[c0:c1],
                            self._proxy_q_shards,
                            accumulate=False,
                            transform=tf,
                            wait_for=[evt],
                            allocator=alloc,
                        )
                        del coarsened_pa
            else:
                did_chunk_work = n_sl > leaf_chunk
                active_slots = [
                    (slot, gidx, lpos)
                    for slot, (gidx, lpos) in enumerate(
                        zip(
                            self._streamed_slot_gather_idx_dev,
                            self._streamed_slot_leaf_pos_dev,
                            strict=True,
                        )
                    )
                    if gidx is not None
                ]
                for c0 in range(0, n_sl, leaf_chunk):
                    c1 = min(n_sl, c0 + leaf_chunk)
                    coarsened_accum: pyopencl.array.Array | None = None
                    for slot, gidx, lpos in active_slots:
                        leaf_q, evt = self._load_leaf_chunk(
                            charges_tree_dev,
                            weights_tree_dev,
                            gidx[c0:c1],
                            None if lpos is None else lpos[c0:c1],
                            leaf_f16,
                            tf=tf,
                            alloc=alloc,
                            evt=evt,
                        )
                        coarsened_accum, evt = tensor_contract_nd(
                            queue,
                            leaf_q.reshape(c1 - c0, n_ch_in, *q_shape),
                            self.leaf2parent_mats_dev[slot],
                            out_dev=coarsened_accum,
                            accumulate=(coarsened_accum is not None),
                            transform=tf,
                            wait_for=[evt],
                            allocator=alloc,
                        )
                        del leaf_q
                    assert coarsened_accum is not None
                    evt = self._scatter_proxy(
                        coarsened_accum,
                        shared_pa[c0:c1],
                        self._proxy_q_shards,
                        accumulate=False,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del coarsened_accum
        else:
            for slot, (gidx, pa_slots, lpos) in enumerate(
                zip(
                    self._streamed_slot_gather_idx_dev,
                    self._streamed_slot_parent_slots_dev,
                    self._streamed_slot_leaf_pos_dev,
                    strict=True,
                )
            ):
                if gidx is None or pa_slots is None:
                    continue
                n_sl = int(pa_slots.size)
                did_chunk_work = did_chunk_work or (n_sl > leaf_chunk)
                for c0 in range(0, n_sl, leaf_chunk):
                    c1 = min(n_sl, c0 + leaf_chunk)
                    leaf_q, evt = self._load_leaf_chunk(
                        charges_tree_dev,
                        weights_tree_dev,
                        gidx[c0:c1],
                        None if lpos is None else lpos[c0:c1],
                        leaf_f16,
                        tf=tf,
                        alloc=alloc,
                        evt=evt,
                    )
                    coarsened_q, evt = tensor_contract_nd(
                        queue,
                        leaf_q.reshape(c1 - c0, n_ch_in, *q_shape),
                        self.leaf2parent_mats_dev[slot],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del leaf_q
                    evt = self._scatter_proxy(
                        coarsened_q,
                        pa_slots[c0:c1],
                        self._proxy_q_shards,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del coarsened_q

        if did_chunk_work and alloc.held_blocks >= 24:
            evt.wait()
            alloc.free_held()
        return evt, leaf_f16, did_chunk_work

    def _run_stage2_upward(
        self, *, tf: str, alloc: Any, evt: cl.Event, n_rhs: int = 1
    ) -> cl.Event:
        """Stage 2: Upward pass Proxy2Parent on stored proxy boxes."""
        n_ch_in = n_rhs * self.n_in
        for oct_map in reversed(self.octant_levels):
            if (
                self.dim == 3
                and not self.is_complex
                and len(self._proxy_q_shards) == 1
                and oct_map.shared_parents_dev is not None
                and oct_map.oct_children_dev is not None
            ):
                shared_pa = oct_map.shared_parents_dev
                n_pa = int(shared_pa.size)
                bytes_per_pa = (
                    12 * n_ch_in * (self.n_proxy**3) * self.proxy_dtype.itemsize
                )
                oct_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_pa))
                direct_slice = (
                    oct_map.shared_parents_slice
                    if not self._use_fp16_storage
                    else None
                )
                src_scales = (
                    self._proxy_q_scales[0]
                    if self._proxy_q_scales is not None
                    else None
                )
                for c0 in range(0, n_pa, oct_chunk):
                    c1 = min(n_pa, c0 + oct_chunk)
                    in_oct, evt = dmk_gather_octants_3d(
                        self.queue,
                        self._proxy_q_shards[0],
                        oct_map.oct_children_dev[c0:c1],
                        src_scales_dev=src_scales,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    if direct_slice is not None:
                        s0 = direct_slice[0] + c0
                        s1 = direct_slice[0] + c1
                        _, evt = self._octant_coarsen_3d(
                            in_oct,
                            self._m_coa_stack_dev,
                            self.n_proxy,
                            self.n_proxy,
                            out_dev=self._proxy_q_shards[0][s0:s1],
                            tf=tf,
                            alloc=alloc,
                            evt=evt,
                        )
                        del in_oct
                    else:
                        coarsened_pa, evt = self._octant_coarsen_3d(
                            in_oct,
                            self._m_coa_stack_dev,
                            self.n_proxy,
                            self.n_proxy,
                            tf=tf,
                            alloc=alloc,
                            evt=evt,
                        )
                        del in_oct
                        evt = self._scatter_proxy(
                            coarsened_pa,
                            shared_pa[c0:c1],
                            self._proxy_q_shards,
                            accumulate=False,
                            transform=tf,
                            wait_for=[evt],
                            allocator=alloc,
                        )
                        del coarsened_pa
            elif oct_map.shared_parents_dev is not None:
                accum: pyopencl.array.Array | None = None
                for slot, ch_dev in enumerate(oct_map.slot_children_dev):
                    if ch_dev is None:
                        continue
                    child_q, evt = self._gather_proxy(
                        self._proxy_q_shards,
                        ch_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    accum, evt = tensor_contract_nd(
                        self.queue,
                        child_q,
                        self.proxy2parent_mats_dev[slot],
                        out_dev=accum,
                        accumulate=(accum is not None),
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del child_q
                if accum is not None:
                    evt = self._scatter_proxy(
                        accum,
                        oct_map.shared_parents_dev,
                        self._proxy_q_shards,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del accum
            else:
                for slot, (ch_dev, pa_dev) in enumerate(
                    zip(
                        oct_map.slot_children_dev,
                        oct_map.slot_parents_dev,
                        strict=True,
                    )
                ):
                    if ch_dev is None or pa_dev is None:
                        continue
                    child_q, evt = self._gather_proxy(
                        self._proxy_q_shards,
                        ch_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    coarsened_q, evt = tensor_contract_nd(
                        self.queue,
                        child_q,
                        self.proxy2parent_mats_dev[slot],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    evt = self._scatter_proxy(
                        coarsened_q,
                        pa_dev,
                        self._proxy_q_shards,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
        return evt

    def _run_stage3_and_4_pw(
        self, *, tf: str, alloc: Any, evt: cl.Event, n_rhs: int = 1
    ) -> tuple[cl.Event, bool]:
        """Stage 3 (Root G_root) and Stage 4 (Multilevel difference D_ell) PW passes.
        """
        cl, cla = _require_pyopencl()
        queue = self.queue
        n_ch_in = n_rhs * self.n_in
        n_ch_out = n_rhs * self.n_out
        evt = self._fill_shards_zero(
            self._proxy_u_shards, self._proxy_u_scales, [evt]
        )

        def _csr_tr(
            spw: pyopencl.array.Array,
            symbol_dev: pyopencl.array.Array,
            shifts_1d_dev: tuple[pyopencl.array.Array, ...],
            csr_starts_dev: pyopencl.array.Array,
            pair_sbox_dev: pyopencl.array.Array,
            pair_sids_1d_dev: tuple[pyopencl.array.Array, ...],
            ev: cl.Event,
        ) -> tuple[pyopencl.array.Array, cl.Event]:
            if n_rhs == 1:
                return pw_colleague_translate(
                    queue,
                    spw,
                    symbol_dev,
                    shifts_1d_dev,
                    csr_starts_dev,
                    pair_sbox_dev,
                    pair_sids_1d_dev,
                    transform=tf,
                    wait_for=[ev],
                    allocator=alloc,
                )
            pw_sh = tuple(int(s) for s in spw.shape[2:])
            n_src_b = int(spw.shape[0])
            loc, ev_o = pw_colleague_translate_batch(
                queue,
                spw.reshape(n_src_b, n_rhs, self.n_in, *pw_sh),
                symbol_dev,
                shifts_1d_dev,
                csr_starts_dev,
                pair_sbox_dev,
                pair_sids_1d_dev,
                transform=tf,
                wait_for=[ev],
                allocator=alloc,
            )
            n_tgt_b = int(loc.shape[0])
            return loc.reshape(n_tgt_b, n_ch_out, *pw_sh), ev_o

        def _dir_tr(
            spw: pyopencl.array.Array,
            symbol_dev: pyopencl.array.Array,
            shifts_minus_dev: tuple[pyopencl.array.Array, ...],
            shifts_plus_dev: tuple[pyopencl.array.Array, ...],
            nbr_minus_dev: tuple[pyopencl.array.Array, ...],
            nbr_plus_dev: tuple[pyopencl.array.Array, ...],
            has_minus_dev: tuple[pyopencl.array.Array, ...],
            has_plus_dev: tuple[pyopencl.array.Array, ...],
            ev: cl.Event,
            *,
            inner_slice: tuple[int, int] | None = None,
            nbr_self_0_dev: pyopencl.array.Array | None = None,
        ) -> tuple[pyopencl.array.Array, cl.Event]:
            if n_rhs == 1:
                return pw_directional_colleague_translate(
                    queue,
                    spw,
                    symbol_dev,
                    shifts_minus_dev,
                    shifts_plus_dev,
                    nbr_minus_dev,
                    nbr_plus_dev,
                    has_minus_dev=has_minus_dev,
                    has_plus_dev=has_plus_dev,
                    inner_slice=inner_slice,
                    nbr_self_0_dev=nbr_self_0_dev,
                    transform=tf,
                    wait_for=[ev],
                    allocator=alloc,
                )
            pw_sh = tuple(int(s) for s in spw.shape[2:])
            n_src_b = int(spw.shape[0])
            loc, ev_o = pw_directional_colleague_translate_batch(
                queue,
                spw.reshape(n_src_b, n_rhs, self.n_in, *pw_sh),
                symbol_dev,
                shifts_minus_dev,
                shifts_plus_dev,
                nbr_minus_dev,
                nbr_plus_dev,
                has_minus_dev=has_minus_dev,
                has_plus_dev=has_plus_dev,
                inner_slice=inner_slice,
                nbr_self_0_dev=nbr_self_0_dev,
                transform=tf,
                wait_for=[ev],
                allocator=alloc,
            )
            n_tgt_b = int(loc.shape[0])
            return loc.reshape(n_tgt_b, n_ch_out, *pw_sh), ev_o

        rp = self.root_pw_plan
        if self._use_fp16_storage:
            evt = self._run_pw_pass(
                self._root_slot_dev,
                self._root_slot_dev,
                rp,
                lambda src_pw, ev: _csr_tr(
                    src_pw,
                    rp.symbol_dev,
                    rp.shifts_1d_dev,
                    rp.csr_starts_dev,
                    rp.pair_sbox_dev,
                    rp.pair_sids_1d_dev,
                    ev,
                ),
                accumulate_tgt=False,
                tf=tf,
                alloc=alloc,
                evt=evt,
            )
        else:
            root_pw_src, evt = self._eval_proxy2pw(
                self._proxy_q_shards[0][0:1], rp, tf=tf, alloc=alloc, evt=evt
            )
            root_pw_loc, evt = _csr_tr(
                root_pw_src,
                rp.symbol_dev,
                rp.shifts_1d_dev,
                rp.csr_starts_dev,
                rp.pair_sbox_dev,
                rp.pair_sids_1d_dev,
                evt,
            )
            _, evt = self._eval_pw2proxy(
                root_pw_loc,
                rp,
                out_dev=self._proxy_u_shards[0][0:1],
                accumulate=False,
                tf=tf,
                alloc=alloc,
                evt=evt,
            )

        heavy_workspace = False
        direct_raw = len(self._proxy_q_shards) == 1 and not self._use_fp16_storage
        for lp in self.diff_pw_plans:
            if lp.n_active == 0 or lp.n_pairs == 0:
                continue
            acc_lvl = lp.level == 0
            eff_slabs = lp.slabs if n_rhs == 1 else self._get_batch_slabs(lp, n_rhs)
            if (
                eff_slabs is not None
                and lp.shifts_minus_dev is not None
                and lp.shifts_plus_dev is not None
            ):
                heavy_workspace = True
                if alloc.held_blocks > 0:
                    evt.wait()
                    alloc.free_held()
                pw_shape = tuple(int(s) for s in lp.symbol_dev.shape[2:])
                box_pw_bytes = (
                    n_ch_in * int(math.prod(pw_shape)) * self.complex_dtype.itemsize
                )
                carry_pw: pyopencl.array.Array | None = None
                prev_slab: _PWSlabPlan | None = None
                for s_idx, slab in enumerate(eff_slabs):
                    n_halo = int(slab.halo_proxy_slots_dev.size)
                    overlap_planes = (
                        max(0, prev_slab.halo_stop - slab.halo_start)
                        if (prev_slab is not None and slab.plane_size > 0)
                        else 0
                    )
                    n_ov = overlap_planes * slab.plane_size
                    if carry_pw is not None and 0 < n_ov < n_halo:
                        src_pw = cla.empty(
                            queue,
                            (n_halo, n_ch_in, *pw_shape),
                            dtype=self.complex_dtype,
                            allocator=alloc,
                        )
                        cp_evt = cl.enqueue_copy(
                            queue,
                            src_pw.data,
                            carry_pw.data,
                            byte_count=n_ov * box_pw_bytes,
                            wait_for=[evt],
                        )
                        del carry_pw
                        carry_pw = None
                        new_slots = slab.halo_proxy_slots_dev[n_ov:]
                        src_new, evt_new = self._gather_proxy(
                            self._proxy_q_shards,
                            new_slots,
                            transform=tf,
                            wait_for=[evt],
                            allocator=alloc,
                        )
                        _, evt_p2 = self._eval_proxy2pw(
                            src_new,
                            lp,
                            out_pw_dev=src_pw[n_ov:],
                            tf=tf,
                            alloc=alloc,
                            evt=evt_new,
                        )
                        del src_new
                        evt = cl.enqueue_marker(queue, wait_for=[cp_evt, evt_p2])
                    else:
                        if carry_pw is not None:
                            del carry_pw
                            carry_pw = None
                        src_proxy, evt = self._gather_proxy(
                            self._proxy_q_shards,
                            slab.halo_proxy_slots_dev,
                            transform=tf,
                            wait_for=[evt],
                            allocator=alloc,
                        )
                        src_pw, evt = self._eval_proxy2pw(
                            src_proxy, lp, tf=tf, alloc=alloc, evt=evt
                        )
                        del src_proxy

                    # Save overlapping tail planes for the next slab before
                    # translating & freeing src_pw
                    if s_idx + 1 < len(eff_slabs) and slab.plane_size > 0:
                        nxt_slab = eff_slabs[s_idx + 1]
                        nxt_ov_planes = max(0, slab.halo_stop - nxt_slab.halo_start)
                        nxt_ov = nxt_ov_planes * slab.plane_size
                        if (
                            0 < nxt_ov < n_halo
                            and nxt_ov * box_pw_bytes
                            <= self.max_workspace_bytes // 2
                        ):
                            carry_pw = cla.empty(
                                queue,
                                (nxt_ov, n_ch_in, *pw_shape),
                                dtype=self.complex_dtype,
                                allocator=alloc,
                            )
                            cp_save = cl.enqueue_copy(
                                queue,
                                carry_pw.data,
                                src_pw.data,
                                src_offset=(n_halo - nxt_ov) * box_pw_bytes,
                                byte_count=nxt_ov * box_pw_bytes,
                                wait_for=[evt],
                            )
                            evt = cp_save

                    loc_pw, evt = _dir_tr(
                        src_pw,
                        lp.symbol_dev,
                        lp.shifts_minus_dev,
                        lp.shifts_plus_dev,
                        slab.nbr_minus_dev,
                        slab.nbr_plus_dev,
                        slab.has_minus_dev,
                        slab.has_plus_dev,
                        evt,
                        inner_slice=(slab.inner_offset, slab.inner_count),
                        nbr_self_0_dev=slab.nbr_self_0_dev,
                    )
                    del src_pw
                    if direct_raw and slab.tgt_slice is not None:
                        _, evt = self._eval_pw2proxy(
                            loc_pw,
                            lp,
                            out_dev=self._proxy_u_shards[0][
                                slab.tgt_slice[0] : slab.tgt_slice[1]
                            ],
                            accumulate=acc_lvl,
                            tf=tf,
                            alloc=alloc,
                            evt=evt,
                        )
                        del loc_pw
                    else:
                        loc_proxy, evt = self._eval_pw2proxy(
                            loc_pw, lp, tf=tf, alloc=alloc, evt=evt
                        )
                        del loc_pw
                        evt = self._scatter_proxy(
                            loc_proxy,
                            slab.tgt_proxy_slots_dev,
                            self._proxy_u_shards,
                            accumulate=acc_lvl,
                            transform=tf,
                            wait_for=[evt],
                            allocator=alloc,
                        )
                        del loc_proxy
                    prev_slab = slab
                if carry_pw is not None:
                    del carry_pw
                if alloc.held_blocks > 0:
                    evt.wait()
                    alloc.free_held()
            elif lp.csr_chunks is not None:
                heavy_workspace = True
                if alloc.held_blocks > 0:
                    evt.wait()
                    alloc.free_held()
                prev_shape: tuple[int, int] | None = None
                for ch in lp.csr_chunks:
                    cur_shape = (
                        int(ch.src_proxy_slots_dev.size),
                        int(ch.tgt_proxy_slots_dev.size),
                    )
                    if (
                        prev_shape is not None
                        and cur_shape != prev_shape
                        and alloc.held_blocks > 0
                    ):
                        evt.wait()
                        alloc.free_held()
                    prev_shape = cur_shape
                    evt = self._run_pw_pass(
                        ch.src_proxy_slots_dev,
                        ch.tgt_proxy_slots_dev,
                        lp,
                        lambda spw, ev, _lp=lp, _ch=ch: _csr_tr(
                            spw,
                            _lp.symbol_dev,
                            _lp.shifts_1d_dev,
                            _ch.csr_starts_dev,
                            _ch.pair_sbox_dev,
                            _ch.pair_sids_1d_dev,
                            ev,
                        ),
                        accumulate_tgt=acc_lvl,
                        tf=tf,
                        alloc=alloc,
                        evt=evt,
                    )
                if alloc.held_blocks > 0:
                    evt.wait()
                    alloc.free_held()
            else:
                use_dir = (
                    lp.nbr_minus_dev is not None
                    and lp.has_minus_dev is not None
                    and lp.nbr_plus_dev is not None
                    and lp.has_plus_dev is not None
                    and lp.shifts_minus_dev is not None
                    and lp.shifts_plus_dev is not None
                )
                if use_dir:
                    assert (
                        lp.shifts_minus_dev is not None
                        and lp.shifts_plus_dev is not None
                        and lp.nbr_minus_dev is not None
                        and lp.nbr_plus_dev is not None
                        and lp.has_minus_dev is not None
                        and lp.has_plus_dev is not None
                    )
                    tr_fn = lambda spw, ev, _lp=lp: _dir_tr(  # noqa: E731
                        spw,
                        _lp.symbol_dev,
                        _lp.shifts_minus_dev,
                        _lp.shifts_plus_dev,
                        _lp.nbr_minus_dev,
                        _lp.nbr_plus_dev,
                        _lp.has_minus_dev,
                        _lp.has_plus_dev,
                        ev,
                    )
                else:
                    tr_fn = lambda spw, ev, _lp=lp: _csr_tr(  # noqa: E731
                        spw,
                        _lp.symbol_dev,
                        _lp.shifts_1d_dev,
                        _lp.csr_starts_dev,
                        _lp.pair_sbox_dev,
                        _lp.pair_sids_1d_dev,
                        ev,
                    )
                evt = self._run_pw_pass(
                    lp.active_boxes_dev,
                    lp.active_boxes_dev,
                    lp,
                    tr_fn,
                    src_slice=lp.active_slice,
                    tgt_slice=lp.active_slice,
                    accumulate_tgt=acc_lvl,
                    tf=tf,
                    alloc=alloc,
                    evt=evt,
                )
        return evt, heavy_workspace

    def _run_stage5_downward(
        self, *, tf: str, alloc: Any, evt: cl.Event, n_rhs: int = 1
    ) -> cl.Event:
        """Stage 5: Downward pass Parent2Child on stored proxy boxes."""
        n_ch_out = n_rhs * self.n_out
        for oct_map in self.octant_levels:
            if (
                self.dim == 3
                and not self.is_complex
                and len(self._proxy_u_shards) == 1
                and oct_map.shared_parents_dev is not None
                and oct_map.oct_children_dev is not None
            ):
                shared_pa = oct_map.shared_parents_dev
                n_pa = int(shared_pa.size)
                bytes_per_pa = (
                    12 * n_ch_out * (self.n_proxy**3) * self.proxy_dtype.itemsize
                )
                oct_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_pa))
                direct_slice = (
                    oct_map.shared_parents_slice
                    if not self._use_fp16_storage
                    else None
                )
                out_scales = (
                    self._proxy_u_scales[0]
                    if self._proxy_u_scales is not None
                    else None
                )
                for c0 in range(0, n_pa, oct_chunk):
                    c1 = min(n_pa, c0 + oct_chunk)
                    if direct_slice is not None:
                        parent_u = self._proxy_u_shards[0][
                            direct_slice[0] + c0 : direct_slice[0] + c1
                        ]
                        owned_pa = False
                    else:
                        parent_u, evt = self._gather_proxy(
                            self._proxy_u_shards,
                            shared_pa[c0:c1],
                            transform=tf,
                            wait_for=[evt],
                            allocator=alloc,
                        )
                        owned_pa = True
                    out_oct, evt = self._octant_refine_3d(
                        parent_u,
                        self._m_ref_stack_dev,
                        self.n_proxy,
                        self.n_proxy,
                        tf=tf,
                        alloc=alloc,
                        evt=evt,
                    )
                    if owned_pa:
                        del parent_u
                    evt = dmk_scatter_octants_3d(
                        self.queue,
                        out_oct,
                        oct_map.oct_children_dev[c0:c1],
                        self._proxy_u_shards[0],
                        out_scales_dev=out_scales,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                    )
                    del out_oct
            elif oct_map.shared_parents_dev is not None:
                parent_u, evt = self._gather_proxy(
                    self._proxy_u_shards,
                    oct_map.shared_parents_dev,
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                for slot, ch_dev in enumerate(oct_map.slot_children_dev):
                    if ch_dev is None:
                        continue
                    child_u, evt = tensor_contract_nd(
                        self.queue,
                        parent_u,
                        self.parent2child_mats_dev[slot],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    evt = self._scatter_proxy(
                        child_u,
                        ch_dev,
                        self._proxy_u_shards,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    del child_u
                del parent_u
            else:
                for slot, (ch_dev, pa_dev) in enumerate(
                    zip(
                        oct_map.slot_children_dev,
                        oct_map.slot_parents_dev,
                        strict=True,
                    )
                ):
                    if ch_dev is None or pa_dev is None:
                        continue
                    parent_u, evt = self._gather_proxy(
                        self._proxy_u_shards,
                        pa_dev,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    child_u, evt = tensor_contract_nd(
                        self.queue,
                        parent_u,
                        self.parent2child_mats_dev[slot],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    evt = self._scatter_proxy(
                        child_u,
                        ch_dev,
                        self._proxy_u_shards,
                        accumulate=True,
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
        return evt

    def _run_stage6_proxy2p(
        self, leaf_chunk: int, *, tf: str, alloc: Any, evt: cl.Event, n_rhs: int = 1
    ) -> tuple[pyopencl.array.Array, cl.Event]:
        """Stage 6: Stored leaf Proxy2P + fused streamed Parent2Leaf."""
        cl, cla = _require_pyopencl()
        queue = self.queue
        n_ch_out = n_rhs * self.n_out
        out_pot_tree_dev = cla.zeros(
            queue, (n_ch_out, self.n_pts), dtype=self.proxy_dtype
        )
        evt = cl.enqueue_marker(
            queue, wait_for=[evt, *getattr(out_pot_tree_dev, "events", ())]
        )

        def _eval_and_scatter(
            parent_u: pyopencl.array.Array,
            mats: tuple[pyopencl.array.Array, ...],
            gidx_slice: pyopencl.array.Array,
            nc: int,
            ev: cl.Event,
        ) -> cl.Event:
            leaf_u, ev = tensor_contract_nd(
                queue, parent_u, mats, transform=tf, wait_for=[ev], allocator=alloc
            )
            _, ev = scatter_add_leaf_particles(
                queue,
                leaf_u.reshape(nc, n_ch_out, self.n_q),
                gidx_slice,
                out_pot_tree_dev,
                accumulate=False,
                transform=tf,
                wait_for=[ev],
            )
            del leaf_u
            return ev

        if (
            self._stored_leaf_gather_idx_dev is not None
            and self._stored_leaf_proxy_slots_dev is not None
        ):
            for c0 in range(0, self._n_stored_leaves, leaf_chunk):
                c1 = min(self._n_stored_leaves, c0 + leaf_chunk)
                leaf_proxy_u, evt = self._gather_proxy(
                    self._proxy_u_shards,
                    self._stored_leaf_proxy_slots_dev[c0:c1],
                    transform=tf,
                    wait_for=[evt],
                    allocator=alloc,
                )
                evt = _eval_and_scatter(
                    leaf_proxy_u,
                    self.proxy2p_mats_dev,
                    self._stored_leaf_gather_idx_dev[c0:c1],
                    c1 - c0,
                    evt,
                )
                del leaf_proxy_u

        if self._streamed_shared_parent_slots_dev is not None:
            shared_pa = self._streamed_shared_parent_slots_dev
            n_sl = int(shared_pa.size)
            use_oct_factored = (
                self.dim == 3
                and not self.is_complex
                and len(self._proxy_u_shards) == 1
                and self._streamed_oct_gidx_dev is not None
            )
            if use_oct_factored:
                assert self._streamed_oct_gidx_dev is not None
                bytes_per_pa = (
                    max(
                        8 * self.n_q,
                        4 * self.q_order * self.q_order * self.n_proxy,
                        2 * self.q_order * self.n_proxy * self.n_proxy,
                        self.n_proxy**3,
                    )
                    * 2
                    * n_ch_out
                    * self.proxy_dtype.itemsize
                )
                oct_chunk = max(1, self.max_workspace_bytes // max(1, bytes_per_pa))
                direct_slice = (
                    self._streamed_shared_parent_slice
                    if not self._use_fp16_storage
                    else None
                )
                for c0 in range(0, n_sl, oct_chunk):
                    c1 = min(n_sl, c0 + oct_chunk)
                    if direct_slice is not None:
                        parent_u = self._proxy_u_shards[0][
                            direct_slice[0] + c0 : direct_slice[0] + c1
                        ]
                        owned_pa = False
                    else:
                        parent_u, evt = self._gather_proxy(
                            self._proxy_u_shards,
                            shared_pa[c0:c1],
                            transform=tf,
                            wait_for=[evt],
                            allocator=alloc,
                        )
                        owned_pa = True
                    out_oct, evt = self._octant_refine_3d(
                        parent_u,
                        self._m_p2l_stack_dev,
                        self.n_proxy,
                        self.q_order,
                        tf=tf,
                        alloc=alloc,
                        evt=evt,
                    )
                    if owned_pa:
                        del parent_u
                    evt = dmk_scatter_octant_leaves_3d(
                        queue,
                        out_oct,
                        self._streamed_oct_gidx_dev[c0:c1],
                        out_pot_tree_dev,
                        q_order=self.q_order,
                        transform=tf,
                        wait_for=[evt],
                    )
                    del out_oct
            else:
                active_slots = [
                    (s, g)
                    for s, g in enumerate(self._streamed_slot_gather_idx_dev)
                    if g is not None
                ]
                for c0 in range(0, n_sl, leaf_chunk):
                    c1 = min(n_sl, c0 + leaf_chunk)
                    parent_u, evt = self._gather_proxy(
                        self._proxy_u_shards,
                        shared_pa[c0:c1],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    for slot, gidx in active_slots:
                        evt = _eval_and_scatter(
                            parent_u,
                            self.parent2leaf_mats_dev[slot],
                            gidx[c0:c1],
                            c1 - c0,
                            evt,
                        )
                    del parent_u
        else:
            for slot, (gidx, pa_slots) in enumerate(
                zip(
                    self._streamed_slot_gather_idx_dev,
                    self._streamed_slot_parent_slots_dev,
                    strict=True,
                )
            ):
                if gidx is None or pa_slots is None:
                    continue
                n_sl = int(pa_slots.size)
                for c0 in range(0, n_sl, leaf_chunk):
                    c1 = min(n_sl, c0 + leaf_chunk)
                    parent_u, evt = self._gather_proxy(
                        self._proxy_u_shards,
                        pa_slots[c0:c1],
                        transform=tf,
                        wait_for=[evt],
                        allocator=alloc,
                    )
                    evt = _eval_and_scatter(
                        parent_u,
                        self.parent2leaf_mats_dev[slot],
                        gidx[c0:c1],
                        c1 - c0,
                        evt,
                    )
                    del parent_u
        return out_pot_tree_dev, evt

    def _run_stage7_external_local(
        self,
        out_pot_tree_dev: pyopencl.array.Array,
        charges_tree_dev: pyopencl.array.Array,
        charges_local_tree_dev: pyopencl.array.Array | None,
        weights_tree_dev: pyopencl.array.Array | None,
        weights_local_tree_dev: pyopencl.array.Array | None,
        leaf_f16: tuple[pyopencl.array.Array, pyopencl.array.Array] | None,
        *,
        heavy_workspace: bool,
        tf: str,
        alloc: Any,
        evt: cl.Event,
        n_rhs: int = 1,
    ) -> cl.Event:
        """Stage 7 (external ``local_evaluator`` callback)."""
        cl, cla = _require_pyopencl()
        assert self.local_evaluator is not None
        queue = self.queue
        n_ch_in = n_rhs * self.n_in
        local_charges_dev = (
            charges_local_tree_dev
            if charges_local_tree_dev is not None
            else charges_tree_dev
        )
        local_weights_dev = (
            weights_local_tree_dev
            if (
                self.precision_mode == "mixed" and weights_local_tree_dev is not None
            )
            else weights_tree_dev
        )
        use_bare = (
            bool(getattr(self.local_evaluator, "_accepts_bare_density", False))
            and self._default_gl_weights_tree_dev is not None
            and weights_tree_dev is self._default_gl_weights_tree_dev
        )
        use_fp16 = leaf_f16 is not None and bool(
            getattr(self.local_evaluator, "_accepts_fp16_leaves", False)
        )
        if heavy_workspace or alloc.held_blocks >= 24:
            evt.wait()
            alloc.free_held()
        elif not use_bare and not use_fp16:
            attach_event(out_pot_tree_dev, evt)

        weighted_dev: pyopencl.array.Array | None = None
        if not use_bare and not use_fp16:
            if local_weights_dev is None:
                weighted_dev = local_charges_dev
            else:
                weighted_dev = cla.empty(
                    queue,
                    (n_ch_in, self.n_pts),
                    dtype=local_charges_dev.dtype,
                    allocator=alloc,
                )
                w_1d, c_q = (
                    local_weights_dev.with_queue(queue),
                    local_charges_dev.with_queue(queue),
                )
                for ch in range(n_ch_in):
                    weighted_dev[ch] = c_q[ch]
                    weighted_dev[ch] *= w_1d

        _missing = object()
        prev_tf = getattr(self, "_active_transform", _missing)
        self._active_transform = tf
        try:
            if n_rhs > 1 and bool(
                getattr(self.local_evaluator, "_supports_batch", False)
            ):
                if use_fp16:
                    res_ev = self.local_evaluator.evaluate_batch(
                        self,
                        local_charges_dev,
                        out_pot_tree_dev,
                        queue,
                        is_bare_density=use_bare,
                        f_leaf_fp16=leaf_f16,
                        weights_tree_dev=weights_tree_dev,
                        wait_for=[evt],
                    )
                elif use_bare:
                    res_ev = self.local_evaluator.evaluate_batch(
                        self,
                        local_charges_dev,
                        out_pot_tree_dev,
                        queue,
                        is_bare_density=True,
                        wait_for=[evt],
                    )
                else:
                    assert weighted_dev is not None
                    res_ev = self.local_evaluator.evaluate_batch(
                        self, weighted_dev, out_pot_tree_dev, queue, wait_for=[evt]
                    )
                if isinstance(res_ev, cl.Event):
                    evt = res_ev
                else:
                    local_evt = getattr(self.local_evaluator, "_last_event", None)
                    if local_evt is not None:
                        evt = local_evt
            elif n_rhs > 1:
                for r in range(n_rhs):
                    c_r = (
                        local_charges_dev[r * self.n_in : (r + 1) * self.n_in]
                        if (use_bare or use_fp16)
                        else weighted_dev[r * self.n_in : (r + 1) * self.n_in]  # type: ignore[index]
                    )
                    o_r = out_pot_tree_dev[r * self.n_out : (r + 1) * self.n_out]
                    if use_bare:
                        res_ev = self.local_evaluator(
                            self,
                            c_r,
                            o_r,
                            queue,
                            is_bare_density=True,
                            wait_for=[evt],
                        )
                    else:
                        res_ev = self.local_evaluator(self, c_r, o_r, queue)
                    if isinstance(res_ev, cl.Event):
                        evt = res_ev
                    else:
                        local_evt = getattr(
                            self.local_evaluator, "_last_event", None
                        )
                        if local_evt is not None:
                            evt = local_evt
            elif use_fp16:
                self.local_evaluator(
                    self,
                    local_charges_dev,
                    out_pot_tree_dev,
                    queue,
                    is_bare_density=use_bare,
                    f_leaf_fp16=leaf_f16,
                    weights_tree_dev=weights_tree_dev,
                    wait_for=[evt],
                )
                res_ev = None
            elif use_bare:
                self.local_evaluator(
                    self,
                    local_charges_dev,
                    out_pot_tree_dev,
                    queue,
                    is_bare_density=True,
                    wait_for=[evt],
                )
                res_ev = None
            else:
                assert weighted_dev is not None
                res_ev = self.local_evaluator(
                    self, weighted_dev, out_pot_tree_dev, queue
                )
            if n_rhs == 1:
                if isinstance(res_ev, cl.Event):
                    evt = res_ev
                else:
                    local_evt = getattr(self.local_evaluator, "_last_event", None)
                    if local_evt is not None:
                        evt = local_evt
        finally:
            del weighted_dev
            if heavy_workspace or alloc.held_blocks >= 24:
                evt.wait()
                alloc.free_held()
            if prev_tf is _missing:
                if hasattr(self, "_active_transform"):
                    delattr(self, "_active_transform")
            else:
                self._active_transform = prev_tf
        return evt
