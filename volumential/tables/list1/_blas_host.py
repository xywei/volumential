# SPDX-License-Identifier: MIT
"""Host batched-BLAS executor for plain canonical-orbit List 1 near-field tables.

Evaluates plain :class:`~volumential.tables.table.NearFieldInteractionTable`
interactions on CPU hosts without launching OpenCL-on-CPU kernels:

1. Gathers active source boxes into contiguous ``(n_active, n_q)`` storage.
2. Groups pairs by canonical orbit matrix ``mat_id`` (4 matrices for uniform 3D,
   at most ``10 * n_levels`` for 3D graded trees) in L3-sized target-aligned
   chunks.
3. Packs permuted/scaled source rows via a compiled OpenMP Loopty kernel,
   applies one batched BLAS GEMM (``np.matmul``) per chunk, and accumulates
   permuted target outputs race-free by unique target box.
4. Handles optional 2D Laplace rank-1 displacement and ``potential_kind == 2``
   exterior normalizers, then scatters to particle order.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from loopty import Arr, Const, Distinct, DType, Fin, Nat, Ragged, Rows, dims, kernel

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
    native_c_available,
)
from volumential.tables.list1._orbits import GroupedOrbitMatrices


#: Maximum pairs per orbit GEMM chunk so scratch arrays stay L3-resident.
_CHUNK_PAIRS: int = 4096

_npts_b, _nab_b, _ntb_b, _np_b, _nc_b, _nut_b = dims(
    "npts_b nab_b ntb_b np_b nc_b nut_b"
)
_Tw_b = DType("Tw_b")


# {{{ Compiled OpenMP Loopty kernels for gather / pack / unpack / scatter


@kernel
def _blas_gather_boxes(
    n_q: Nat,
    mode_coefs: Arr[Fin[_npts_b], _Tw_b],  # pyright: ignore[reportInvalidTypeForm]
    box_gather_idx: Arr[Fin[_nab_b], Fin[n_q], Fin[_npts_b]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
    f_box: Arr[Fin[_nab_b], Fin[n_q], _Tw_b],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
):
    """Gather particle values into contiguous per-box arrays."""
    for b in f_box.dom:
        for q in f_box.dom[b]:
            f_box[b, q] = mode_coefs[box_gather_idx[b, q]]


@kernel
def _blas_pack_pairs(
    n_q: Nat,
    f_box: Arr[Fin[_nab_b], Fin[n_q], _Tw_b],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
    case_inv_perm: Arr[Fin[_nc_b], Fin[n_q], Fin[n_q]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
    pair_sbox: Arr[Fin[_np_b], Fin[_nab_b]],  # pyright: ignore[reportInvalidTypeForm]
    pair_case: Arr[Fin[_np_b], Fin[_nc_b]],  # pyright: ignore[reportInvalidTypeForm]
    pair_scale: Arr[Fin[_np_b], _Tw_b],  # pyright: ignore[reportInvalidTypeForm]
    x_buf: Arr[Fin[_np_b], Fin[n_q], _Tw_b],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
):
    """Gather, permute, and scale source rows for one canonical-orbit GEMM."""
    for p in x_buf.dom:
        for q in x_buf.dom[p]:
            x_buf[p, q] = (
                pair_scale[p]
                * f_box[pair_sbox[p], case_inv_perm[pair_case[p], q]]
            )


@kernel
def _blas_unpack_accum(
    n_q: Nat,
    y_buf: Arr[Fin[_np_b], Fin[n_q], _Tw_b],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
    case_fwd_perm: Arr[Fin[_nc_b], Fin[n_q], Fin[n_q]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
    t_ids: Arr[Fin[_nut_b], Distinct[Fin[_ntb_b]]],  # pyright: ignore[reportInvalidTypeForm]
    pair_row: Arr[Fin[_nut_b], Ragged("tpairs"), Fin[_np_b]],  # pyright: ignore[reportInvalidTypeForm]
    pair_case: Arr[Fin[_nut_b], Ragged("tpairs"), Fin[_nc_b]],  # pyright: ignore[reportInvalidTypeForm]
    u_box: Arr[Fin[_ntb_b], Fin[n_q], _Tw_b],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
):
    """Permute GEMM output rows and accumulate race-free per unique target box."""
    for u in t_ids.dom:
        for p in pair_row.dom[u]:
            for q in u_box.dom[0]:
                u_box[t_ids[u], q] += y_buf[
                    pair_row[u, p], case_fwd_perm[pair_case[u, p], q]
                ]


@kernel
def _blas_scatter_targets(
    n_q: Nat,
    u_box: Arr[Fin[_ntb_b], Fin[n_q], _Tw_b],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
    target_gather_idx: Arr[Fin[_ntb_b], Fin[n_q], Distinct[Fin[_npts_b]]],  # noqa: F821  # pyright: ignore[reportInvalidTypeForm]
    out_pot: Arr[Fin[_npts_b], _Tw_b],  # pyright: ignore[reportInvalidTypeForm]
    *,
    accumulate: Const[bool] = False,  # pyright: ignore[reportInvalidTypeForm]
):
    """Scatter contiguous per-box target potentials back to particle order."""
    for ti in u_box.dom:
        for q in u_box.dom[ti]:
            if accumulate:
                out_pot[target_gather_idx[ti, q]] += u_box[ti, q]
            else:
                out_pot[target_gather_idx[ti, q]] = u_box[ti, q]


_KERN_CACHE: dict[tuple[str, str, bool], NativeCKernel] = {}


def _get_host_kernel(
    name: str, real_dt_str: str, *, accumulate: bool = False
) -> NativeCKernel:
    """Compile and cache one Native-C host helper kernel."""
    key = (name, real_dt_str, bool(accumulate))
    knl = _KERN_CACHE.get(key)
    if knl is not None:
        return knl
    dt = np.dtype(real_dt_str)
    if name == "gather":
        spec = _blas_gather_boxes.specialize(Tw_b=dt)
        knl = compile_native_c_kernel(
            spec, lambda s: s.parallel(spec.b).with_host_isa()
        )
    elif name == "pack":
        spec = _blas_pack_pairs.specialize(Tw_b=dt)
        knl = compile_native_c_kernel(
            spec, lambda s: s.parallel(spec.p).with_host_isa()
        )
    elif name == "unpack":
        spec = _blas_unpack_accum.specialize(Tw_b=dt)
        knl = compile_native_c_kernel(
            spec, lambda s: s.parallel(spec.u).with_host_isa()
        )
    elif name == "scatter":
        spec = _blas_scatter_targets.specialize(Tw_b=dt, accumulate=bool(accumulate))
        knl = compile_native_c_kernel(
            spec, lambda s: s.parallel(spec.ti).with_host_isa()
        )
    else:
        raise ValueError(f"unknown List 1 host BLAS kernel: {name!r}")
    _KERN_CACHE[key] = knl
    return knl


# }}}


# {{{ Host plan data structures


@dataclass(frozen=True)
class _OrbitBlasChunk:
    """One target-aligned pair chunk belonging to a single canonical orbit matrix."""

    mat_id: int
    n_pairs: int
    pair_sbox: np.ndarray  # (n_pairs,) int32
    pair_case: np.ndarray  # (n_pairs,) int32
    pair_scale: np.ndarray  # (n_pairs,) float64
    t_ids: np.ndarray  # (n_ut,) int32, strictly distinct target box indices
    t_starts: np.ndarray  # (n_ut + 1,) int32
    pair_row: np.ndarray  # (n_pairs,) int32 = arange(n_pairs)
    all_identity_perm: bool  # True when every pair uses identity inv/fwd perm
    all_unit_scale: bool  # True when every pair has scale == 1.0
    is_direct_target_order: bool  # True when n_pairs == n_ut and t_starts == arange


@dataclass(frozen=True)
class List1HostBlasPlan:
    """Cached host-resident batched-BLAS plan for plain List 1 evaluation."""

    n_active_boxes: int
    n_tboxes: int
    n_pairs: int
    n_q: int
    box_gather_idx: np.ndarray  # (n_active_boxes, n_q) int32/int64
    target_gather_idx: np.ndarray  # (n_tboxes, n_q) int32/int64
    chunks: tuple[_OrbitBlasChunk, ...]
    max_chunk_pairs: int
    disp_source_factor: np.ndarray | None  # (n_active_boxes,) float64
    disp_t_starts: np.ndarray | None  # (n_tboxes + 1,) int32
    disp_pair_sbox: np.ndarray | None  # (n_pairs,) int32
    target_ext_table_lev: np.ndarray | None  # (n_tboxes,) int32
    target_ext_scale: np.ndarray | None  # (n_tboxes,) float64
    _runners: dict[Any, Any] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )


def _build_orbit_chunks(
    mat_id: int,
    tgt_pos: np.ndarray,
    sbox: np.ndarray,
    case: np.ndarray,
    scale: np.ndarray,
    identity_cases: np.ndarray,
    chunk_pairs: int = _CHUNK_PAIRS,
) -> list[_OrbitBlasChunk]:
    """Split sorted pairs of one *mat_id* into target-aligned L3 chunks."""
    n_tot = int(tgt_pos.size)
    if n_tot == 0:
        return []
    uniq_t, first_idx, counts = np.unique(
        tgt_pos, return_index=True, return_counts=True
    )
    n_ut_all = int(uniq_t.size)
    chunks: list[_OrbitBlasChunk] = []
    u0 = 0
    while u0 < n_ut_all:
        p0 = int(first_idx[u0])
        u1 = u0 + 1
        while u1 < n_ut_all and (
            int(first_idx[u1]) + int(counts[u1]) - p0 <= chunk_pairs
        ):
            u1 += 1
        p1 = int(first_idx[u1 - 1]) + int(counts[u1 - 1])
        np_c = p1 - p0
        c_sbox = np.ascontiguousarray(sbox[p0:p1], dtype=np.int32)
        c_case = np.ascontiguousarray(case[p0:p1], dtype=np.int32)
        c_scale = np.ascontiguousarray(scale[p0:p1], dtype=np.float64)
        c_tids = np.ascontiguousarray(uniq_t[u0:u1], dtype=np.int32)
        c_starts = np.empty((u1 - u0) + 1, dtype=np.int64)
        c_starts[0] = 0
        np.cumsum(counts[u0:u1], out=c_starts[1:])
        all_id = bool(np.all(identity_cases[c_case]))
        all_one = bool(np.all(c_scale == 1.0))
        direct_t = bool(np_c == c_tids.size)
        chunks.append(
            _OrbitBlasChunk(
                mat_id=int(mat_id),
                n_pairs=np_c,
                pair_sbox=c_sbox,
                pair_case=c_case,
                pair_scale=c_scale,
                t_ids=c_tids,
                t_starts=c_starts,
                pair_row=np.arange(np_c, dtype=np.int32),
                all_identity_perm=all_id,
                all_unit_scale=all_one,
                is_direct_target_order=direct_t,
            )
        )
        u0 = u1
    return chunks


def build_list1_host_blas_plan(
    *,
    orbit_data: GroupedOrbitMatrices,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    box_target_starts: np.ndarray,
    box_target_counts: np.ndarray,
    particle_local_ids: np.ndarray,
    target_boxes: np.ndarray,
    neighbor_source_boxes_starts: np.ndarray,
    neighbor_source_boxes_lists: np.ndarray,
    root_extent: float,
    table_root_extent: float,
    table_starting_level: int,
    case_encoding_bias: float,
    scaling_power: int,
    has_log_disp: bool,
    per_level_tables: bool,
    potential_kind: int,
) -> List1HostBlasPlan | None:
    """Build a host-resident batched-BLAS plan for plain List 1 evaluation.

    Returns ``None`` if any active box is only partially populated.
    """
    n_q = int(orbit_data.n_q_points)
    dim = int(orbit_data.dim)
    target_boxes_i32 = np.asarray(target_boxes, dtype=np.int32)
    if target_boxes_i32.size == 0:
        empty_idx = np.zeros((0, n_q), dtype=np.int32)
        return List1HostBlasPlan(
            n_active_boxes=0,
            n_tboxes=0,
            n_pairs=0,
            n_q=n_q,
            box_gather_idx=empty_idx,
            target_gather_idx=empty_idx,
            chunks=(),
            max_chunk_pairs=0,
            disp_source_factor=None,
            disp_t_starts=None,
            disp_pair_sbox=None,
            target_ext_table_lev=None,
            target_ext_scale=None,
        )

    starts_i64 = np.asarray(neighbor_source_boxes_starts, dtype=np.int64)
    lists_i32 = np.asarray(neighbor_source_boxes_lists, dtype=np.int32)
    counts_i32 = np.asarray(box_target_counts, dtype=np.int32)
    starts_pt_i64 = np.asarray(box_target_starts, dtype=np.int64)
    lids_i32 = np.asarray(particle_local_ids, dtype=np.int32)

    tbox_counts = counts_i32[target_boxes_i32]
    if np.any((tbox_counts != 0) & (tbox_counts != n_q)):
        return None
    nonempty_tmask = tbox_counts == n_q
    nonempty_tboxes = target_boxes_i32[nonempty_tmask]
    n_tboxes = int(nonempty_tboxes.size)
    if n_tboxes == 0:
        empty_idx = np.zeros((0, n_q), dtype=np.int32)
        return List1HostBlasPlan(
            n_active_boxes=0,
            n_tboxes=0,
            n_pairs=0,
            n_q=n_q,
            box_gather_idx=empty_idx,
            target_gather_idx=empty_idx,
            chunks=(),
            max_chunk_pairs=0,
            disp_source_factor=None,
            disp_t_starts=None,
            disp_pair_sbox=None,
            target_ext_table_lev=None,
            target_ext_scale=None,
        )

    row_lens = np.diff(starts_i64)
    if np.all(nonempty_tmask):
        pair_tgt_pos = np.repeat(np.arange(n_tboxes, dtype=np.int32), row_lens)
        pair_sbox = lists_i32
    else:
        kept_rows = np.flatnonzero(nonempty_tmask)
        t_parts, s_parts = [], []
        for tgt_pos, idx in enumerate(kept_rows):
            a, b = int(starts_i64[idx]), int(starts_i64[idx + 1])
            if b > a:
                t_parts.append(np.full(b - a, tgt_pos, dtype=np.int32))
                s_parts.append(lists_i32[a:b])
        pair_tgt_pos = (
            np.concatenate(t_parts) if t_parts else np.empty(0, dtype=np.int32)
        )
        pair_sbox = (
            np.concatenate(s_parts) if s_parts else np.empty(0, dtype=np.int32)
        )

    if pair_sbox.size:
        s_cnts = counts_i32[pair_sbox]
        if np.any((s_cnts != 0) & (s_cnts != n_q)):
            return None
        s_nonempty = s_cnts == n_q
        if not np.all(s_nonempty):
            pair_tgt_pos = pair_tgt_pos[s_nonempty]
            pair_sbox = pair_sbox[s_nonempty]

    active_boxes = (
        np.unique(np.concatenate([nonempty_tboxes, pair_sbox]))
        if pair_sbox.size
        else np.unique(nonempty_tboxes)
    )
    n_active = int(active_boxes.size)
    box_to_active = np.full(len(box_levels), -1, dtype=np.int32)
    box_to_active[active_boxes] = np.arange(n_active, dtype=np.int32)

    raw_idx = (
        starts_pt_i64[active_boxes, None] + np.arange(n_q, dtype=np.int64)[None, :]
    )
    box_lids = lids_i32[raw_idx]
    if np.array_equal(box_lids[0], np.arange(n_q, dtype=np.int32)) and np.all(
        box_lids == box_lids[0:1]
    ):
        gather_idx = np.ascontiguousarray(raw_idx, dtype=np.int64)
    else:
        gather_idx = np.empty((n_active, n_q), dtype=np.int64)
        gather_idx[np.arange(n_active, dtype=np.int64)[:, None], box_lids] = raw_idx

    gidx_dt = (
        np.int64
        if (gather_idx.size and int(gather_idx.max()) >= 2**31)
        else np.int32
    )
    box_gather_idx = np.ascontiguousarray(gather_idx, dtype=gidx_dt)
    target_gather_idx = np.ascontiguousarray(
        gather_idx[box_to_active[nonempty_tboxes]], dtype=gidx_dt
    )

    target_ext_table_lev = target_ext_scale = None
    if potential_kind == 2:
        t_levs = box_levels[nonempty_tboxes].astype(np.int32)
        target_ext_table_lev = np.ascontiguousarray(
            np.clip(
                t_levs - table_starting_level, 0, orbit_data.n_tables - 1
            ).astype(np.int32)
            if per_level_tables
            else np.zeros(n_tboxes, dtype=np.int32)
        )
        target_ext_scale = np.ascontiguousarray(
            np.ones(n_tboxes, dtype=np.float64)
            if scaling_power == 0
            else (
                float(root_extent)
                * (0.5 ** t_levs.astype(np.float64))
                / float(table_root_extent)
            )
            ** scaling_power
        )

    n_pairs = int(pair_sbox.size)
    if n_pairs == 0:
        return List1HostBlasPlan(
            n_active_boxes=n_active,
            n_tboxes=n_tboxes,
            n_pairs=0,
            n_q=n_q,
            box_gather_idx=box_gather_idx,
            target_gather_idx=target_gather_idx,
            chunks=(),
            max_chunk_pairs=0,
            disp_source_factor=None,
            disp_t_starts=None,
            disp_pair_sbox=None,
            target_ext_table_lev=target_ext_table_lev,
            target_ext_scale=target_ext_scale,
        )

    pair_tbox = nonempty_tboxes[pair_tgt_pos]
    s_levs = box_levels[pair_sbox].astype(np.int32)
    s_ext = float(root_extent) * (0.5 ** s_levs.astype(np.float64))
    vec_id_f = np.zeros(n_pairs, dtype=np.float64)
    base_f = float(orbit_data.encoding_base)
    shift_f = float(orbit_data.encoding_shift)
    bias_f = float(case_encoding_bias)
    for d in range(dim):
        comp = (
            (box_centers[d, pair_tbox] - box_centers[d, pair_sbox]) / s_ext * 4.0
            + shift_f
            + bias_f
        )
        vec_id_f = vec_id_f * base_f + comp
    vec_id = (vec_id_f + 0.5).astype(np.int64)
    pair_case = orbit_data.case_indices[vec_id].astype(np.int32)
    pair_orbit = orbit_data.case_to_orbit[pair_case].astype(np.int32)

    if per_level_tables:
        pair_tlev = np.clip(
            s_levs - table_starting_level, 0, orbit_data.n_tables - 1
        ).astype(np.int32)
    else:
        pair_tlev = np.zeros(n_pairs, dtype=np.int32)

    n_orbits = int(orbit_data.n_orbits)
    pair_mat_id = (pair_tlev * n_orbits + pair_orbit).astype(np.int32)
    pair_s_act = box_to_active[pair_sbox].astype(np.int32)

    case_sgn = orbit_data.case_sign[pair_case].astype(np.float64)
    if scaling_power == 0:
        pair_scales = case_sgn
    else:
        ratio = s_ext / float(table_root_extent)
        pair_scales = (ratio**scaling_power) * case_sgn

    # Identify cases whose forward and inverse permutations are both identity.
    id_perm = np.arange(n_q, dtype=np.int32)
    identity_cases = np.all(
        orbit_data.case_inv_perm == id_perm[None, :], axis=1
    ) & np.all(orbit_data.case_fwd_perm == id_perm[None, :], axis=1)

    # Sort pairs by (mat_id, tgt_pos, case_id) to group each canonical GEMM
    # and keep every target box contiguous within its mat_id chunk.
    order = np.lexsort((pair_case, pair_tgt_pos, pair_mat_id))
    s_mat = pair_mat_id[order]
    s_tgt_pos = pair_tgt_pos[order]
    s_sbox = pair_s_act[order]
    s_case = pair_case[order]
    s_scale = pair_scales[order]

    uniq_m, m_starts, m_counts = np.unique(
        s_mat, return_index=True, return_counts=True
    )
    chunks: list[_OrbitBlasChunk] = []
    for m_id, a, cnt in zip(
        uniq_m.tolist(), m_starts.tolist(), m_counts.tolist(), strict=True
    ):
        b = a + cnt
        chunks.extend(
            _build_orbit_chunks(
                m_id,
                s_tgt_pos[a:b],
                s_sbox[a:b],
                s_case[a:b],
                s_scale[a:b],
                identity_cases,
            )
        )

    disp_source_factor = disp_t_starts = disp_pair_sbox = None
    if has_log_disp:
        act_levs = box_levels[active_boxes].astype(np.float64)
        act_ratio = (float(root_extent) * (0.5**act_levs)) / float(
            table_root_extent
        )
        disp_factor = (-0.5 / math.pi) * (act_ratio**2) * np.log(act_ratio)
        if np.any(disp_factor != 0.0):
            disp_source_factor = np.ascontiguousarray(disp_factor, dtype=np.float64)
            t_order = np.argsort(pair_tgt_pos, kind="stable")
            disp_pair_sbox = np.ascontiguousarray(
                pair_s_act[t_order], dtype=np.int32
            )
            cnts_t = np.bincount(pair_tgt_pos, minlength=n_tboxes).astype(np.int32)
            disp_t_starts = np.empty(n_tboxes + 1, dtype=np.int32)
            disp_t_starts[0] = 0
            np.cumsum(cnts_t, out=disp_t_starts[1:])

    max_chunk = max((c.n_pairs for c in chunks), default=0)
    return List1HostBlasPlan(
        n_active_boxes=n_active,
        n_tboxes=n_tboxes,
        n_pairs=n_pairs,
        n_q=n_q,
        box_gather_idx=box_gather_idx,
        target_gather_idx=target_gather_idx,
        chunks=tuple(chunks),
        max_chunk_pairs=max_chunk,
        disp_source_factor=disp_source_factor,
        disp_t_starts=disp_t_starts,
        disp_pair_sbox=disp_pair_sbox,
        target_ext_table_lev=target_ext_table_lev,
        target_ext_scale=target_ext_scale,
    )


# }}}


# {{{ Execution


class _RealHostBlasRunner:
    """Bound compiled pack/unpack calls + scratch buffers for one real dtype."""

    def __init__(
        self,
        plan: List1HostBlasPlan,
        inv_perm: np.ndarray,
        fwd_perm: np.ndarray,
        dt: np.dtype[Any],
    ) -> None:
        self.plan = plan
        self.dt = dt
        self.inv_perm = inv_perm
        self.fwd_perm = fwd_perm
        n_q = plan.n_q
        self.f_box = np.empty((plan.n_active_boxes, n_q), dtype=dt)
        self.u_box = np.zeros((plan.n_tboxes, n_q), dtype=dt)
        self.x_scratch = np.empty((plan.max_chunk_pairs, n_q), dtype=dt)
        self.y_scratch = np.empty((plan.max_chunk_pairs, n_q), dtype=dt)
        pack_k = _get_host_kernel("pack", dt.str)
        unpack_k = _get_host_kernel("unpack", dt.str)
        self._chunk_ops: list[tuple[_OrbitBlasChunk, Any, Any]] = []
        for ch in plan.chunks:
            n_p = ch.n_pairs
            x_view = self.x_scratch[:n_p]
            y_view = self.y_scratch[:n_p]
            if ch.all_identity_perm and ch.all_unit_scale:
                bound_pack = None
            else:
                scales = (
                    ch.pair_scale
                    if dt == np.float64
                    else np.ascontiguousarray(ch.pair_scale, dtype=dt)
                )
                bound_pack = pack_k.bind(
                    n_q=n_q,
                    f_box=self.f_box,
                    case_inv_perm=inv_perm,
                    pair_sbox=ch.pair_sbox,
                    pair_case=ch.pair_case,
                    pair_scale=scales,
                    x_buf=x_view,
                )
            if ch.all_identity_perm and ch.is_direct_target_order:
                bound_unpack = None
            else:
                bound_unpack = unpack_k.bind(
                    n_q=n_q,
                    y_buf=y_view,
                    case_fwd_perm=fwd_perm,
                    t_ids=ch.t_ids,
                    pair_row=Rows(ch.pair_row, offsets=ch.t_starts),
                    pair_case=Rows(ch.pair_case, offsets=ch.t_starts),
                    u_box=self.u_box,
                )
            self._chunk_ops.append((ch, bound_pack, bound_unpack))

    def run(self, mats_flat: np.ndarray) -> None:
        """Execute all bound pack -> BLAS GEMM -> bound unpack chunks."""
        self.u_box.fill(0)
        for ch, bound_pack, bound_unpack in self._chunk_ops:
            mat = mats_flat[ch.mat_id]
            n_p = ch.n_pairs
            y_view = self.y_scratch[:n_p]
            if bound_pack is None:
                np.matmul(self.f_box[ch.pair_sbox], mat, out=y_view)
            else:
                bound_pack()
                np.matmul(self.x_scratch[:n_p], mat, out=y_view)
            if bound_unpack is None:
                self.u_box[ch.t_ids] += y_view
            else:
                bound_unpack()


def _bound_gather_call(
    plan: List1HostBlasPlan, n_pts: int, dt: np.dtype[Any]
) -> tuple[Any, np.ndarray]:
    """Return cached ``(bound_gather, f_box)`` for ``(n_pts, dt)``."""
    key = ("gather", dt.str, int(n_pts))
    with plan._lock:
        cached = plan._runners.get(key)
        if cached is not None:
            return cached
        f_box = np.empty((plan.n_active_boxes, plan.n_q), dtype=dt)
        dummy_src = np.empty(int(n_pts), dtype=dt)
        bound = _get_host_kernel("gather", dt.str).bind(
            n_q=plan.n_q,
            mode_coefs=dummy_src,
            box_gather_idx=plan.box_gather_idx,
            f_box=f_box,
        )
        cached = (bound, f_box)
        plan._runners[key] = cached
        return cached


def _bound_scatter_call(
    plan: List1HostBlasPlan,
    n_pts: int,
    dt: np.dtype[Any],
    *,
    accumulate: bool,
) -> Any:
    """Return cached bound scatter call for ``(n_pts, dt, accumulate)``."""
    key = ("scatter", dt.str, int(n_pts), bool(accumulate))
    with plan._lock:
        cached = plan._runners.get(key)
        if cached is not None:
            return cached
        dummy_u = np.empty((plan.n_tboxes, plan.n_q), dtype=dt)
        dummy_out = np.empty(int(n_pts), dtype=dt)
        bound = _get_host_kernel(
            "scatter", dt.str, accumulate=bool(accumulate)
        ).bind(
            n_q=plan.n_q,
            u_box=dummy_u,
            target_gather_idx=plan.target_gather_idx,
            out_pot=dummy_out,
        )
        plan._runners[key] = bound
        return bound


def _run_real_blas_pass(
    *,
    plan: List1HostBlasPlan,
    mats_flat: np.ndarray,
    inv_perm: np.ndarray,
    fwd_perm: np.ndarray,
    f_box: np.ndarray,
    u_box: np.ndarray,
    use_c: bool,
) -> None:
    """Run all canonical-orbit GEMM chunks for real-valued ``f_box -> u_box``."""
    dt = f_box.dtype
    if use_c:
        key = ("real", dt.str)
        with plan._lock:
            runner = plan._runners.get(key)
            if (
                runner is None
                or not np.array_equal(runner.inv_perm, inv_perm)
                or not np.array_equal(runner.fwd_perm, fwd_perm)
            ):
                runner = _RealHostBlasRunner(plan, inv_perm, fwd_perm, dt)
                plan._runners[key] = runner
            np.copyto(runner.f_box, f_box)
            runner.run(mats_flat)
            np.copyto(u_box, runner.u_box)
        return
    n_q = plan.n_q
    x_scratch = np.empty((plan.max_chunk_pairs, n_q), dtype=dt)
    y_scratch = np.empty((plan.max_chunk_pairs, n_q), dtype=dt)

    for ch in plan.chunks:
        mat = mats_flat[ch.mat_id]
        n_p = ch.n_pairs
        y_view = y_scratch[:n_p]
        if ch.all_identity_perm and ch.all_unit_scale:
            np.matmul(f_box[ch.pair_sbox], mat, out=y_view)
        else:
            x_view = x_scratch[:n_p]
            scales = (
                ch.pair_scale
                if dt == np.float64
                else ch.pair_scale.astype(dt, copy=False)
            )
            x_view[...] = (
                f_box[ch.pair_sbox[:, None], inv_perm[ch.pair_case]]
                * scales[:, None]
            )
            np.matmul(x_view, mat, out=y_view)

        if ch.all_identity_perm and ch.is_direct_target_order:
            u_box[ch.t_ids] += y_view
        else:
            y_perm = y_view[
                np.arange(n_p)[:, None], fwd_perm[ch.pair_case]
            ]
            if ch.is_direct_target_order:
                u_box[ch.t_ids] += y_perm
            else:
                for u_i, tid in enumerate(ch.t_ids.tolist()):
                    a, b = int(ch.t_starts[u_i]), int(ch.t_starts[u_i + 1])
                    u_box[tid] += y_perm[a:b].sum(axis=0)


def _run_complex_blas_pass(
    *,
    plan: List1HostBlasPlan,
    mats_flat: np.ndarray,
    inv_perm: np.ndarray,
    fwd_perm: np.ndarray,
    f_box: np.ndarray,
    u_box: np.ndarray,
    use_c: bool,
) -> None:
    """Run all canonical-orbit GEMM chunks for complex ``f_box -> u_box``."""
    dt = f_box.dtype
    real_dt = np.dtype(np.float32 if dt == np.complex64 else np.float64)
    n_q = plan.n_q
    f_re = np.ascontiguousarray(f_box.real, dtype=real_dt)
    f_im = np.ascontiguousarray(f_box.imag, dtype=real_dt)
    if use_c:
        key = ("real", real_dt.str)
        with plan._lock:
            runner = plan._runners.get(key)
            if (
                runner is None
                or not np.array_equal(runner.inv_perm, inv_perm)
                or not np.array_equal(runner.fwd_perm, fwd_perm)
            ):
                runner = _RealHostBlasRunner(plan, inv_perm, fwd_perm, real_dt)
                plan._runners[key] = runner
            # Split complex GEMM into real-valued bound pack/unpack passes:
            # (f_r + i f_i)(M_r + i M_i) = (f_r M_r - f_i M_i) + i(f_r M_i + f_i M_r)
            mr = np.ascontiguousarray(mats_flat.real, dtype=real_dt)
            mi = np.ascontiguousarray(mats_flat.imag, dtype=real_dt)
            np.copyto(runner.f_box, f_re)
            runner.run(mr)
            u_re = runner.u_box.copy()
            runner.run(mi)
            u_im = runner.u_box.copy()
            np.copyto(runner.f_box, f_im)
            runner.run(mi)
            u_re -= runner.u_box
            runner.run(mr)
            u_im += runner.u_box
        u_box.real = u_re
        u_box.imag = u_im
        return
    x_re = np.empty((plan.max_chunk_pairs, n_q), dtype=real_dt)
    x_im = np.empty((plan.max_chunk_pairs, n_q), dtype=real_dt)
    y_scratch = np.empty((plan.max_chunk_pairs, n_q), dtype=dt)
    u_re = np.zeros((plan.n_tboxes, n_q), dtype=real_dt)
    u_im = np.zeros((plan.n_tboxes, n_q), dtype=real_dt)
    pack_k = None
    unpack_k = None

    for ch in plan.chunks:
        mat = mats_flat[ch.mat_id]
        n_p = ch.n_pairs
        y_view = y_scratch[:n_p]
        if ch.all_identity_perm and ch.all_unit_scale:
            np.matmul(f_box[ch.pair_sbox], mat, out=y_view)
        else:
            xr, xi = x_re[:n_p], x_im[:n_p]
            scales = (
                ch.pair_scale
                if real_dt == np.float64
                else ch.pair_scale.astype(real_dt, copy=False)
            )
            if pack_k is not None:
                pack_k(
                    n_q=n_q,
                    f_box=f_re,
                    case_inv_perm=inv_perm,
                    pair_sbox=ch.pair_sbox,
                    pair_case=ch.pair_case,
                    pair_scale=scales,
                    x_buf=xr,
                )
                pack_k(
                    n_q=n_q,
                    f_box=f_im,
                    case_inv_perm=inv_perm,
                    pair_sbox=ch.pair_sbox,
                    pair_case=ch.pair_case,
                    pair_scale=scales,
                    x_buf=xi,
                )
                x_c = xr + 1j * xi
            else:
                x_c = (
                    f_box[ch.pair_sbox[:, None], inv_perm[ch.pair_case]]
                    * scales[:, None]
                )
            np.matmul(x_c, mat, out=y_view)

        if ch.all_identity_perm and ch.is_direct_target_order:
            u_re[ch.t_ids] += y_view.real
            u_im[ch.t_ids] += y_view.imag
        elif unpack_k is not None:
            yr = np.ascontiguousarray(y_view.real, dtype=real_dt)
            yi = np.ascontiguousarray(y_view.imag, dtype=real_dt)
            rows_arg = Rows(ch.pair_row, offsets=ch.t_starts)
            case_arg = Rows(ch.pair_case, offsets=ch.t_starts)
            unpack_k(
                n_q=n_q,
                y_buf=yr,
                case_fwd_perm=fwd_perm,
                t_ids=ch.t_ids,
                pair_row=rows_arg,
                pair_case=case_arg,
                u_box=u_re,
            )
            unpack_k(
                n_q=n_q,
                y_buf=yi,
                case_fwd_perm=fwd_perm,
                t_ids=ch.t_ids,
                pair_row=rows_arg,
                pair_case=case_arg,
                u_box=u_im,
            )
        else:
            y_perm = y_view[
                np.arange(n_p)[:, None], fwd_perm[ch.pair_case]
            ]
            if ch.is_direct_target_order:
                u_re[ch.t_ids] += y_perm.real
                u_im[ch.t_ids] += y_perm.imag
            else:
                for u_i, tid in enumerate(ch.t_ids.tolist()):
                    a, b = int(ch.t_starts[u_i]), int(ch.t_starts[u_i + 1])
                    s_val = y_perm[a:b].sum(axis=0)
                    u_re[tid] += s_val.real
                    u_im[tid] += s_val.imag

    u_box.real = u_re
    u_box.imag = u_im


def execute_list1_host_blas(
    *,
    orbit_data: GroupedOrbitMatrices,
    plan: List1HostBlasPlan,
    mode_coefs: np.ndarray,
    out_pot: np.ndarray,
    accumulate: bool = False,
) -> np.ndarray:
    """Evaluate plain List 1 on host arrays using batched BLAS GEMMs.

    Updates *out_pot* in place and returns it.
    """
    if plan.n_tboxes == 0:
        return out_pot

    n_q = plan.n_q
    coef_arr = np.asarray(mode_coefs)
    coef_dt = np.dtype(coef_arr.dtype)
    mat_dt = np.dtype(orbit_data.canonical_matrices.dtype)
    work_dt = np.result_type(
        np.float64 if not np.issubdtype(coef_dt, np.inexact) else coef_dt,
        mat_dt,
    )
    use_c = native_c_available() and work_dt in (
        np.dtype(np.float32),
        np.dtype(np.float64),
        np.dtype(np.complex64),
        np.dtype(np.complex128),
    )

    coef_w = np.ascontiguousarray(coef_arr, dtype=work_dt)
    if (
        use_c
        and work_dt.kind == "f"
        and plan.box_gather_idx.dtype == np.int32
    ):
        bound_gather, f_box = _bound_gather_call(plan, int(coef_w.size), work_dt)
        bound_gather(mode_coefs=coef_w)
    else:
        f_box = np.ascontiguousarray(coef_w[plan.box_gather_idx])

    u_box = np.zeros((plan.n_tboxes, n_q), dtype=work_dt)
    if plan.n_pairs > 0:
        mats_flat = orbit_data.canonical_matrices.reshape(-1, n_q, n_q)
        if mats_flat.dtype != work_dt or not mats_flat.flags.c_contiguous:
            mats_flat = np.ascontiguousarray(mats_flat, dtype=work_dt)
        inv_perm = np.ascontiguousarray(orbit_data.case_inv_perm, dtype=np.int32)
        fwd_perm = np.ascontiguousarray(orbit_data.case_fwd_perm, dtype=np.int32)
        if work_dt.kind == "c":
            _run_complex_blas_pass(
                plan=plan,
                mats_flat=mats_flat,
                inv_perm=inv_perm,
                fwd_perm=fwd_perm,
                f_box=f_box,
                u_box=u_box,
                use_c=use_c,
            )
        else:
            _run_real_blas_pass(
                plan=plan,
                mats_flat=mats_flat,
                inv_perm=inv_perm,
                fwd_perm=fwd_perm,
                f_box=f_box,
                u_box=u_box,
                use_c=use_c,
            )

    # Optional 2D Laplace rank-1 logarithmic displacement term
    if (
        plan.disp_source_factor is not None
        and plan.disp_t_starts is not None
        and plan.disp_pair_sbox is not None
    ):
        nmlz0 = np.asarray(orbit_data.mode_nmlz[0], dtype=work_dt)
        box_mass = (f_box @ nmlz0) * plan.disp_source_factor.astype(
            work_dt, copy=False
        )
        starts = plan.disp_t_starts
        pair_vals = box_mass[plan.disp_pair_sbox]
        nonempty = np.flatnonzero(starts[1:] > starts[:-1])
        if nonempty.size:
            t_sums = np.add.reduceat(pair_vals, starts[nonempty])
            u_box[nonempty] += t_sums[:, None]

    # Optional exterior normalizer contribution (potential_kind == 2)
    if (
        plan.target_ext_table_lev is not None
        and plan.target_ext_scale is not None
    ):
        ext_nmlz = np.asarray(orbit_data.exterior_mode_nmlz, dtype=work_dt)
        u_box += (
            coef_w[plan.target_gather_idx]
            * ext_nmlz[plan.target_ext_table_lev]
            * plan.target_ext_scale[:, None].astype(work_dt, copy=False)
        )

    res_dt = np.dtype(out_pot.dtype)
    if res_dt != work_dt:
        if res_dt.kind == "f" and work_dt.kind == "c":
            u_out = np.ascontiguousarray(u_box.real, dtype=res_dt)
        else:
            u_out = np.ascontiguousarray(u_box, dtype=res_dt)
    else:
        u_out = u_box

    if (
        use_c
        and res_dt.kind == "f"
        and out_pot.flags.c_contiguous
        and plan.target_gather_idx.dtype == np.int32
    ):
        bound_scatter = _bound_scatter_call(
            plan, int(out_pot.size), res_dt, accumulate=bool(accumulate)
        )
        bound_scatter(u_box=u_out, out_pot=out_pot)
    elif accumulate:
        out_pot[plan.target_gather_idx] += u_out
    else:
        out_pot[plan.target_gather_idx] = u_out
    return out_pot


# }}}


__all__ = [
    "List1HostBlasPlan",
    "build_list1_host_blas_plan",
    "execute_list1_host_blas",
]
