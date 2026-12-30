# SPDX-License-Identifier: MIT
"""Host-resident mirrored DMK solver and Box-DMK local evaluator states."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential._runtime.device import to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    gather_leaf_particles_native_c,
    per_box_unscale_native_c,
    scatter_add_leaf_particles_native_c,
)
from volumential.dmk._native_c._kernels import (
    _to_host_opt,
    _to_host_opt_tuple,
    _to_host_tuple,
)
from volumential.dmk._native_c._ops import (
    box_dmk_apply_laplacian_tail_native_c,
    box_dmk_csr_sog_native_c,
    box_dmk_directional_sog_native_c,
    box_dmk_sog_self_native_c,
)


@dataclass(frozen=True)
class _PWSlabHost:
    """Host NumPy mirror of :class:`volumential.dmk.solver._PWSlabPlan`."""

    halo_proxy_slots: np.ndarray
    tgt_proxy_slots: np.ndarray
    inner_offset: int
    inner_count: int
    nbr_self_0: np.ndarray
    nbr_minus: tuple[np.ndarray, ...]
    has_minus: tuple[np.ndarray, ...]
    nbr_plus: tuple[np.ndarray, ...]
    has_plus: tuple[np.ndarray, ...]
    halo_start: int
    halo_stop: int
    plane_size: int
    tgt_slice: tuple[int, int] | None


@dataclass(frozen=True)
class _PWCSRChunkHost:
    """Host NumPy mirror of :class:`volumential.dmk.solver._PWCSRChunkPlan`."""

    src_proxy_slots: np.ndarray
    tgt_proxy_slots: np.ndarray
    csr_starts: np.ndarray
    pair_sbox: np.ndarray
    pair_sids_1d: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class _LevelPWHost:
    """Host NumPy mirror of :class:`volumential.dmk.solver._LevelPWPlan`."""

    level: int
    n_active: int
    n_pairs: int
    active_boxes: np.ndarray
    active_slice: tuple[int, int] | None
    csr_starts: np.ndarray
    pair_sbox: np.ndarray
    pair_sids_1d: tuple[np.ndarray, ...]
    shifts_1d: tuple[np.ndarray, ...]
    symbol: np.ndarray
    proxy2pw_mats: tuple[np.ndarray, ...]
    pw2proxy_mats: tuple[np.ndarray, ...]
    nbr_minus: tuple[np.ndarray, ...] | None
    has_minus: tuple[np.ndarray, ...] | None
    nbr_plus: tuple[np.ndarray, ...] | None
    has_plus: tuple[np.ndarray, ...] | None
    shifts_minus: tuple[np.ndarray, ...] | None
    shifts_plus: tuple[np.ndarray, ...] | None
    slabs: tuple[_PWSlabHost, ...] | None
    csr_chunks: tuple[_PWCSRChunkHost, ...] | None
    sym_real_mats: tuple[np.ndarray, ...] | None


@dataclass(frozen=True)
class _OctantLevelHost:
    """Host NumPy mirror of :class:`volumential.dmk.solver._OctantLevelMap`."""

    level: int
    slot_children: tuple[np.ndarray | None, ...]
    slot_parents: tuple[np.ndarray | None, ...]
    shared_parents: np.ndarray | None
    shared_parents_slice: tuple[int, int] | None
    oct_children: np.ndarray | None


def _mirror_pw_plan(queue: Any, lp: Any) -> _LevelPWHost:
    slabs_h: tuple[_PWSlabHost, ...] | None = None
    if lp.slabs is not None:
        slabs_h = tuple(
            _PWSlabHost(
                halo_proxy_slots=np.ascontiguousarray(
                    to_host(queue, s.halo_proxy_slots_dev)
                ),
                tgt_proxy_slots=np.ascontiguousarray(
                    to_host(queue, s.tgt_proxy_slots_dev)
                ),
                inner_offset=int(s.inner_offset),
                inner_count=int(s.inner_count),
                nbr_self_0=np.ascontiguousarray(to_host(queue, s.nbr_self_0_dev)),
                nbr_minus=_to_host_tuple(queue, s.nbr_minus_dev) or (),
                has_minus=_to_host_tuple(queue, s.has_minus_dev) or (),
                nbr_plus=_to_host_tuple(queue, s.nbr_plus_dev) or (),
                has_plus=_to_host_tuple(queue, s.has_plus_dev) or (),
                halo_start=int(s.halo_start),
                halo_stop=int(s.halo_stop),
                plane_size=int(s.plane_size),
                tgt_slice=s.tgt_slice,
            )
            for s in lp.slabs
        )
    chunks_h: tuple[_PWCSRChunkHost, ...] | None = None
    if lp.csr_chunks is not None:
        chunks_h = tuple(
            _PWCSRChunkHost(
                src_proxy_slots=np.ascontiguousarray(
                    to_host(queue, ch.src_proxy_slots_dev)
                ),
                tgt_proxy_slots=np.ascontiguousarray(
                    to_host(queue, ch.tgt_proxy_slots_dev)
                ),
                csr_starts=np.ascontiguousarray(to_host(queue, ch.csr_starts_dev)),
                pair_sbox=np.ascontiguousarray(to_host(queue, ch.pair_sbox_dev)),
                pair_sids_1d=_to_host_tuple(queue, ch.pair_sids_1d_dev) or (),
            )
            for ch in lp.csr_chunks
        )
    return _LevelPWHost(
        level=int(lp.level),
        n_active=int(lp.n_active),
        n_pairs=int(lp.n_pairs),
        active_boxes=np.ascontiguousarray(to_host(queue, lp.active_boxes_dev)),
        active_slice=lp.active_slice,
        csr_starts=np.ascontiguousarray(to_host(queue, lp.csr_starts_dev)),
        pair_sbox=np.ascontiguousarray(to_host(queue, lp.pair_sbox_dev)),
        pair_sids_1d=_to_host_tuple(queue, lp.pair_sids_1d_dev) or (),
        shifts_1d=_to_host_tuple(queue, lp.shifts_1d_dev) or (),
        symbol=np.ascontiguousarray(to_host(queue, lp.symbol_dev)),
        proxy2pw_mats=_to_host_tuple(queue, lp.proxy2pw_mats_dev) or (),
        pw2proxy_mats=_to_host_tuple(queue, lp.pw2proxy_mats_dev) or (),
        nbr_minus=_to_host_tuple(queue, lp.nbr_minus_dev),
        has_minus=_to_host_tuple(queue, lp.has_minus_dev),
        nbr_plus=_to_host_tuple(queue, lp.nbr_plus_dev),
        has_plus=_to_host_tuple(queue, lp.has_plus_dev),
        shifts_minus=_to_host_tuple(queue, lp.shifts_minus_dev),
        shifts_plus=_to_host_tuple(queue, lp.shifts_plus_dev),
        slabs=slabs_h,
        csr_chunks=chunks_h,
        sym_real_mats=_to_host_tuple(queue, lp.sym_real_mats_dev),
    )


class _DMKNativeCState:
    """Host NumPy mirror of static DMK solver tables and reusable proxy buffers."""

    def __init__(self, solver: Any) -> None:
        q = solver.queue
        self.root_slot = np.zeros(1, dtype=np.int32)
        self.leaf_gather_idx = np.ascontiguousarray(
            solver.leaf_gather_idx_host, dtype=np.int32
        )
        self.default_gl_weights = _to_host_opt(
            q, solver._default_gl_weights_tree_dev
        )

        self.p2proxy_mats = _to_host_tuple(q, solver.p2proxy_mats_dev) or ()
        self.proxy2p_mats = _to_host_tuple(q, solver.proxy2p_mats_dev) or ()
        self.proxy2parent_mats = tuple(
            _to_host_tuple(q, m) or () for m in solver.proxy2parent_mats_dev
        )
        self.parent2child_mats = tuple(
            _to_host_tuple(q, m) or () for m in solver.parent2child_mats_dev
        )
        self.leaf2parent_mats = tuple(
            _to_host_tuple(q, m) or () for m in solver.leaf2parent_mats_dev
        )
        self.parent2leaf_mats = tuple(
            _to_host_tuple(q, m) or () for m in solver.parent2leaf_mats_dev
        )

        self.m_coa_stack = _to_host_opt(q, getattr(solver, "_m_coa_stack_dev", None))
        self.m_coa_stack_t = (
            np.ascontiguousarray(self.m_coa_stack.T)
            if self.m_coa_stack is not None
            else None
        )
        self.m_ref_stack = _to_host_opt(q, getattr(solver, "_m_ref_stack_dev", None))
        self.m_ref_stack_t = (
            np.ascontiguousarray(self.m_ref_stack.T)
            if self.m_ref_stack is not None
            else None
        )
        self.m_l2p_stack = _to_host_opt(q, getattr(solver, "_m_l2p_stack_dev", None))
        self.m_l2p_stack_t = (
            np.ascontiguousarray(self.m_l2p_stack.T)
            if self.m_l2p_stack is not None
            else None
        )
        self.m_p2l_stack = _to_host_opt(q, getattr(solver, "_m_p2l_stack_dev", None))
        self.m_p2l_stack_t = (
            np.ascontiguousarray(self.m_p2l_stack.T)
            if self.m_p2l_stack is not None
            else None
        )

        self.stored_leaf_gather_idx = _to_host_opt(
            q, solver._stored_leaf_gather_idx_dev
        )
        self.stored_leaf_proxy_slots = _to_host_opt(
            q, solver._stored_leaf_proxy_slots_dev
        )
        self.stored_leaf_pos = _to_host_opt(q, solver._stored_leaf_pos_dev)
        self.streamed_shared_parent_slots = _to_host_opt(
            q, solver._streamed_shared_parent_slots_dev
        )
        self.streamed_shared_parent_slice = solver._streamed_shared_parent_slice
        self.streamed_oct_gidx = _to_host_opt(
            q, getattr(solver, "_streamed_oct_gidx_dev", None)
        )
        self.streamed_oct_lpos = _to_host_opt(
            q, getattr(solver, "_streamed_oct_lpos_dev", None)
        )
        self.streamed_slot_gather_idx = _to_host_opt_tuple(
            q, solver._streamed_slot_gather_idx_dev
        )
        self.streamed_slot_parent_slots = _to_host_opt_tuple(
            q, solver._streamed_slot_parent_slots_dev
        )
        self.streamed_slot_leaf_pos = _to_host_opt_tuple(
            q, solver._streamed_slot_leaf_pos_dev
        )

        self.octant_levels = tuple(
            _OctantLevelHost(
                level=int(om.level),
                slot_children=_to_host_opt_tuple(q, om.slot_children_dev),
                slot_parents=_to_host_opt_tuple(q, om.slot_parents_dev),
                shared_parents=_to_host_opt(q, om.shared_parents_dev),
                shared_parents_slice=om.shared_parents_slice,
                oct_children=_to_host_opt(q, om.oct_children_dev),
            )
            for om in solver.octant_levels
        )

        self.root_pw_plan = _mirror_pw_plan(q, solver.root_pw_plan)
        self.diff_pw_plans = tuple(
            _mirror_pw_plan(q, lp) for lp in solver.diff_pw_plans
        )

        # Reusable host proxy buffers (single contiguous buffer; no 2GB shard split)
        p_shape = (solver.n_proxy,) * solver.dim
        n_pb = solver.n_proxy_boxes
        if solver._use_fp16_storage:
            self.proxy_q = np.zeros((n_pb, solver.n_in, *p_shape), dtype=np.uint16)
            self.proxy_u = np.zeros((n_pb, solver.n_out, *p_shape), dtype=np.uint16)
            self.proxy_q_scales: np.ndarray | None = np.zeros(
                (n_pb, solver.n_in), dtype=np.float32
            )
            self.proxy_u_scales: np.ndarray | None = np.zeros(
                (n_pb, solver.n_out), dtype=np.float32
            )
        else:
            self.proxy_q = np.zeros(
                (n_pb, solver.n_in, *p_shape), dtype=solver.proxy_dtype
            )
            self.proxy_u = np.zeros(
                (n_pb, solver.n_out, *p_shape), dtype=solver.proxy_dtype
            )
            self.proxy_q_scales = None
            self.proxy_u_scales = None

        # Pre-download permutation tables when in_tree_order=False may be used
        self.user_source_ids = np.ascontiguousarray(
            solver.user_source_ids_host, dtype=np.int32
        )
        self.sorted_target_ids = np.ascontiguousarray(
            solver.sorted_target_ids_host, dtype=np.int32
        )
        self.scratch = HostScratchPool()


class _BoxDMKLocalNativeCState:
    """Host-resident NumPy mirror of static :class:`BoxDMKLocalEvaluator` data."""

    def __init__(self, local_eval: Any, queue: Any) -> None:
        self.use_directional = bool(local_eval.use_directional)
        if self.use_directional:
            self.n_self_modes = int(local_eval._n_self_modes)
            self.n_nbr_modes = int(local_eval._n_nbr_modes)
            self.self_a0 = _to_host_opt(queue, local_eval._self_a0_dev)
            self.self_a0_t = (
                np.ascontiguousarray(np.swapaxes(self.self_a0, 1, 2))
                if self.self_a0 is not None
                else None
            )
            self.self_c_weights = _to_host_opt(queue, local_eval._self_c_weights_dev)
            self.a0 = np.ascontiguousarray(to_host(queue, local_eval._a0_dev))
            self.am = np.ascontiguousarray(to_host(queue, local_eval._am_dev))
            self.ap = np.ascontiguousarray(to_host(queue, local_eval._ap_dev))
            self.a0_t = np.ascontiguousarray(np.swapaxes(self.a0, 1, 2))
            self.am_t = np.ascontiguousarray(np.swapaxes(self.am, 1, 2))
            self.ap_t = np.ascontiguousarray(np.swapaxes(self.ap, 1, 2))
            self.c_weights = np.ascontiguousarray(
                to_host(queue, local_eval._c_weights_dev)
            )
            self.nbr_minus = _to_host_tuple(queue, local_eval._nbr_minus_dev) or ()
            self.has_minus = _to_host_tuple(queue, local_eval._has_minus_dev) or ()
            self.nbr_plus = _to_host_tuple(queue, local_eval._nbr_plus_dev) or ()
            self.has_plus = _to_host_tuple(queue, local_eval._has_plus_dev) or ()
        else:
            self.mats_1d = np.ascontiguousarray(
                to_host(queue, local_eval._mats_1d_dev)
            )
            self.lev_weights = np.ascontiguousarray(
                to_host(queue, local_eval._lev_weights_dev)
            )
            self.csr_starts = np.ascontiguousarray(
                to_host(queue, local_eval._csr_starts_dev)
            )
            self.pair_sbox = np.ascontiguousarray(
                to_host(queue, local_eval._pair_sbox_dev)
            )
            self.pair_lev = np.ascontiguousarray(
                to_host(queue, local_eval._pair_lev_dev)
            )
            self.pair_mat_ids = np.ascontiguousarray(
                to_host(queue, local_eval._pair_mat_ids_dev)
            )
            self.pair_ids = np.ascontiguousarray(
                to_host(queue, local_eval._pair_ids_dev)
            )

        self.d2 = np.ascontiguousarray(to_host(queue, local_eval._d2_dev))
        self.inv_h2 = np.ascontiguousarray(to_host(queue, local_eval._inv_h2_dev))
        self.tail_gammas = _to_host_tuple(queue, local_eval._tail_gammas_dev) or ()
        self._inv_gl_weights_tree_host: np.ndarray | None = None
        self._inv_gl_weights_owner_ref: weakref.ref[Any] | None = None
        self.scratch = HostScratchPool()

    def get_inv_gl_weights_tree(self, local_eval: Any, solver: Any) -> np.ndarray:
        """Return cached host inverse canonical GL weights in tree order."""
        if (
            self._inv_gl_weights_tree_host is not None
            and self._inv_gl_weights_owner_ref is not None
            and self._inv_gl_weights_owner_ref() is solver
        ):
            return self._inv_gl_weights_tree_host
        inv_dev = local_eval._get_inv_gl_weights_tree_dev(solver, solver.queue)
        self._inv_gl_weights_tree_host = np.ascontiguousarray(
            to_host(solver.queue, inv_dev), dtype=local_eval.real_dtype
        )
        try:
            self._inv_gl_weights_owner_ref = weakref.ref(solver)
        except TypeError:
            self._inv_gl_weights_owner_ref = None
        return self._inv_gl_weights_tree_host


def _get_dmk_native_c_state(solver: Any) -> _DMKNativeCState:
    st = getattr(solver, "_native_c_state", None)
    if st is None:
        st = _DMKNativeCState(solver)
        solver._native_c_state = st
    return st


def _get_box_dmk_local_native_c_state(
    local_eval: Any, queue: Any
) -> _BoxDMKLocalNativeCState:
    st = getattr(local_eval, "_native_c_state", None)
    if st is None:
        st = _BoxDMKLocalNativeCState(local_eval, queue)
        local_eval._native_c_state = st
    return st


def eval_box_dmk_local_native_c(
    local_eval: Any,
    solver: Any,
    charges_tree: np.ndarray,
    out_pot_tree: np.ndarray,
    *,
    is_bare_density: bool = False,
    f_leaf_fp16: tuple[np.ndarray, np.ndarray] | None = None,
    weights_tree: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate Box-DMK Stage 7 local residual on host arrays in Native-C."""
    st = _get_box_dmk_local_native_c_state(local_eval, solver.queue)
    dmk_st = _get_dmk_native_c_state(solver)
    max_batch = int(getattr(solver, "max_workspace_bytes", 256 << 20))
    q_shape = (local_eval.q_order,) * local_eval.dim

    if f_leaf_fp16 is not None:
        bits_h, scales_h = f_leaf_fp16
        f_leaf_2d = per_box_unscale_native_c(
            bits_h.reshape(local_eval.n_leaves, local_eval.n_q),
            scales_h.reshape(local_eval.n_leaves),
        )
        f_leaf_flat = f_leaf_2d.reshape(local_eval.n_leaves, 1, local_eval.n_q)
        if not is_bare_density and weights_tree is not None:
            inv_w = st.get_inv_gl_weights_tree(local_eval, solver)
            w_ratio = gather_leaf_particles_native_c(
                weights_tree.reshape(1, solver.n_pts),
                dmk_st.leaf_gather_idx,
                weights=inv_w,
            )
            f_leaf_flat *= w_ratio
    else:
        inv_w = (
            None
            if is_bare_density
            else st.get_inv_gl_weights_tree(local_eval, solver)
        )
        src_ch = (
            charges_tree
            if np.dtype(charges_tree.dtype) == local_eval.real_dtype
            else np.ascontiguousarray(charges_tree, dtype=local_eval.real_dtype)
        )
        f_leaf_flat = gather_leaf_particles_native_c(
            src_ch,
            dmk_st.leaf_gather_idx,
            weights=inv_w,
            out=st.scratch.get(
                "f_leaf_flat",
                (local_eval.n_leaves, 1, local_eval.n_q),
                local_eval.real_dtype,
            ),
        )

    f_leaf_nd = f_leaf_flat.reshape(local_eval.n_leaves, *q_shape)

    if st.use_directional:
        u_leaf_nd: np.ndarray | None = None
        if st.n_self_modes > 0:
            assert st.self_a0 is not None and st.self_c_weights is not None
            u_leaf_nd = box_dmk_sog_self_native_c(
                f_leaf_nd,
                st.self_a0,
                st.self_c_weights,
                a0_t=st.self_a0_t,
                max_batch_bytes=max_batch,
                pool=st.scratch,
            )
        if st.n_nbr_modes > 0 or u_leaf_nd is None:
            u_leaf_nd = box_dmk_directional_sog_native_c(
                f_leaf_nd,
                st.a0,
                st.am,
                st.ap,
                st.c_weights,
                st.nbr_minus,
                st.nbr_plus,
                has_minus=st.has_minus,
                has_plus=st.has_plus,
                a0_t=st.a0_t,
                am_t=st.am_t,
                ap_t=st.ap_t,
                out_leaf=u_leaf_nd,
                accumulate=(u_leaf_nd is not None),
                max_batch_bytes=max_batch,
                pool=st.scratch,
            )
    else:
        u_leaf_nd = box_dmk_csr_sog_native_c(
            f_leaf_nd,
            st.mats_1d,
            st.lev_weights,
            st.csr_starts,
            st.pair_sbox,
            st.pair_lev,
            st.pair_mat_ids,
            pair_ids=st.pair_ids,
            max_batch_bytes=max_batch,
            pool=st.scratch,
        )

    assert u_leaf_nd is not None
    box_dmk_apply_laplacian_tail_native_c(
        f_leaf_nd, st.d2, st.inv_h2, st.tail_gammas, u_leaf_nd, pool=st.scratch
    )
    scatter_add_leaf_particles_native_c(
        u_leaf_nd.reshape(local_eval.n_leaves, 1, local_eval.n_q),
        dmk_st.leaf_gather_idx,
        out_pot_tree,
        accumulate=True,
    )
    return out_pot_tree
