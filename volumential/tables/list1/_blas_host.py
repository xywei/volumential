# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
"""Host batched-BLAS executor for plain canonical-orbit List 1 tables."""

from __future__ import annotations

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
from volumential.tables.list1._orbits import (
    GroupedOrbitMatrices,
    _build_canon_pair_arrays,
    _compute_log_disp_factor,
    _csr_starts_from_targets,
    _prepare_list1_host_geometry,
)


_CHUNK_PAIRS: int = 4096
n_q, _npts_b, _nab_b, _ntb_b, _np_b, _nc_b, _nut_b = dims(
    "n_q npts_b nab_b ntb_b np_b nc_b nut_b"
)
_Tw_b = DType("Tw_b")


@kernel
def _blas_gather_boxes(
    n_q: Nat,
    mode_coefs: Arr[Fin[_npts_b], _Tw_b],
    box_gather_idx: Arr[Fin[_nab_b], Fin[n_q], Fin[_npts_b]],
    f_box: Arr[Fin[_nab_b], Fin[n_q], _Tw_b],
):
    """Gather particle values into contiguous per-box arrays."""
    for b in f_box.dom:
        for q in f_box.dom[b]:
            f_box[b, q] = mode_coefs[box_gather_idx[b, q]]


@kernel
def _blas_pack_pairs(
    n_q: Nat,
    f_box: Arr[Fin[_nab_b], Fin[n_q], _Tw_b],
    case_inv_perm: Arr[Fin[_nc_b], Fin[n_q], Fin[n_q]],
    pair_sbox: Arr[Fin[_np_b], Fin[_nab_b]],
    pair_case: Arr[Fin[_np_b], Fin[_nc_b]],
    pair_scale: Arr[Fin[_np_b], _Tw_b],
    x_buf: Arr[Fin[_np_b], Fin[n_q], _Tw_b],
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
    y_buf: Arr[Fin[_np_b], Fin[n_q], _Tw_b],
    case_fwd_perm: Arr[Fin[_nc_b], Fin[n_q], Fin[n_q]],
    t_ids: Arr[Fin[_nut_b], Distinct[Fin[_ntb_b]]],
    pair_row: Arr[Fin[_nut_b], Ragged("tpairs"), Fin[_np_b]],
    pair_case: Arr[Fin[_nut_b], Ragged("tpairs"), Fin[_nc_b]],
    u_box: Arr[Fin[_ntb_b], Fin[n_q], _Tw_b],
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
    u_box: Arr[Fin[_ntb_b], Fin[n_q], _Tw_b],
    target_gather_idx: Arr[Fin[_ntb_b], Fin[n_q], Distinct[Fin[_npts_b]]],
    out_pot: Arr[Fin[_npts_b], _Tw_b],
    *,
    accumulate: Const[bool] = False,
):
    """Scatter contiguous per-box target potentials back to particle order."""
    for ti in u_box.dom:
        for q in u_box.dom[ti]:
            if accumulate:
                out_pot[target_gather_idx[ti, q]] += u_box[ti, q]
            else:
                out_pot[target_gather_idx[ti, q]] = u_box[ti, q]


_KERN_CACHE: dict[tuple[str, str, bool], NativeCKernel] = {}
_HOST_KERNEL_TABLE: dict[str, tuple[Any, str]] = {
    "gather": (_blas_gather_boxes, "b"),
    "pack": (_blas_pack_pairs, "p"),
    "unpack": (_blas_unpack_accum, "u"),
    "scatter": (_blas_scatter_targets, "ti"),
}


def _get_host_kernel(
    name: str, real_dt_str: str, *, accumulate: bool = False
) -> NativeCKernel:
    """Compile and cache one Native-C host helper kernel."""
    key = (name, real_dt_str, bool(accumulate))
    if key in _KERN_CACHE:
        return _KERN_CACHE[key]
    entry = _HOST_KERNEL_TABLE.get(name)
    if entry is None:
        raise ValueError(f"unknown List 1 host BLAS kernel: {name!r}")
    base_k, loop_attr = entry
    kw: dict[str, Any] = {"Tw_b": np.dtype(real_dt_str)}
    if name == "scatter":
        kw["accumulate"] = bool(accumulate)
    spec = base_k.specialize(**kw)
    knl = compile_native_c_kernel(
        spec, lambda s: s.parallel(getattr(spec, loop_attr)).with_host_isa()
    )
    _KERN_CACHE[key] = knl
    return knl


@dataclass(frozen=True)
class _OrbitBlasChunk:
    """One target-aligned pair chunk belonging to a single canonical orbit matrix."""

    mat_id: int
    n_pairs: int
    pair_sbox: np.ndarray
    pair_case: np.ndarray
    pair_scale: np.ndarray
    t_ids: np.ndarray
    t_starts: np.ndarray
    pair_row: np.ndarray
    all_identity_perm: bool
    all_unit_scale: bool
    is_direct_target_order: bool


@dataclass(frozen=True)
class List1HostBlasPlan:
    """Cached host-resident batched-BLAS plan for plain List 1 evaluation."""

    n_active_boxes: int
    n_tboxes: int
    n_pairs: int
    n_q: int
    box_gather_idx: np.ndarray
    target_gather_idx: np.ndarray
    chunks: tuple[_OrbitBlasChunk, ...]
    max_chunk_pairs: int
    disp_source_factor: np.ndarray | None
    disp_t_starts: np.ndarray | None
    disp_pair_sbox: np.ndarray | None
    target_ext_table_lev: np.ndarray | None
    target_ext_scale: np.ndarray | None
    _runners: dict[Any, Any] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )


def _build_orbit_chunks(
    mat_id: int, tgt_pos: np.ndarray, sbox: np.ndarray, case: np.ndarray,
    scale: np.ndarray, identity_cases: np.ndarray, chunk_pairs: int = _CHUNK_PAIRS,
) -> list[_OrbitBlasChunk]:
    """Split sorted pairs of one *mat_id* into target-aligned L3 chunks."""
    if tgt_pos.size == 0:
        return []
    uniq_t, first_idx, counts = np.unique(
        tgt_pos, return_index=True, return_counts=True
    )
    n_ut_all, chunks, u0 = int(uniq_t.size), [], 0
    while u0 < n_ut_all:
        p0, u1 = int(first_idx[u0]), u0 + 1
        while (
            u1 < n_ut_all
            and int(first_idx[u1]) + int(counts[u1]) - p0 <= chunk_pairs
        ):
            u1 += 1
        p1 = int(first_idx[u1 - 1]) + int(counts[u1 - 1])
        np_c = p1 - p0
        c_case = np.ascontiguousarray(case[p0:p1], dtype=np.int32)
        c_scale = np.ascontiguousarray(scale[p0:p1], dtype=np.float64)
        c_tids = np.ascontiguousarray(uniq_t[u0:u1], dtype=np.int32)
        c_starts = np.empty((u1 - u0) + 1, dtype=np.int64)
        c_starts[0] = 0
        np.cumsum(counts[u0:u1], out=c_starts[1:])
        chunks.append(_OrbitBlasChunk(
            int(mat_id), np_c, np.ascontiguousarray(sbox[p0:p1], dtype=np.int32),
            c_case, c_scale, c_tids, c_starts, np.arange(np_c, dtype=np.int32),
            bool(np.all(identity_cases[c_case])), bool(np.all(c_scale == 1.0)),
            bool(np_c == c_tids.size),
        ))
        u0 = u1
    return chunks


def _empty_host_blas_plan(
    n_q: int, n_active: int = 0, n_tboxes: int = 0,
    box_gidx: np.ndarray | None = None, tgt_gidx: np.ndarray | None = None,
    ext_tlev: np.ndarray | None = None, ext_scale: np.ndarray | None = None,
) -> List1HostBlasPlan:
    """Build an empty or zero-pair :class:`List1HostBlasPlan`."""
    empty_idx = np.zeros((0, n_q), dtype=np.int32)
    return List1HostBlasPlan(
        n_active, n_tboxes, 0, n_q,
        empty_idx if box_gidx is None else box_gidx,
        empty_idx if tgt_gidx is None else tgt_gidx,
        (), 0, None, None, None, ext_tlev, ext_scale,
    )


def build_list1_host_blas_plan(
    *, orbit_data: GroupedOrbitMatrices, box_centers: np.ndarray,
    box_levels: np.ndarray, box_target_starts: np.ndarray,
    box_target_counts: np.ndarray, particle_local_ids: np.ndarray,
    target_boxes: np.ndarray, neighbor_source_boxes_starts: np.ndarray,
    neighbor_source_boxes_lists: np.ndarray, root_extent: float,
    table_root_extent: float, table_starting_level: int, case_encoding_bias: float,
    scaling_power: int, has_log_disp: bool, per_level_tables: bool,
    potential_kind: int,
) -> List1HostBlasPlan | None:
    """Build a host-resident batched-BLAS plan for plain List 1 evaluation."""
    n_q = int(orbit_data.n_q_points)
    geom = _prepare_list1_host_geometry(
        n_q=n_q, box_levels=box_levels, box_target_starts=box_target_starts,
        box_target_counts=box_target_counts, particle_local_ids=particle_local_ids,
        target_boxes=target_boxes,
        neighbor_source_boxes_starts=neighbor_source_boxes_starts,
        neighbor_source_boxes_lists=neighbor_source_boxes_lists,
        root_extent=root_extent, table_root_extent=table_root_extent,
        table_starting_level=table_starting_level, scaling_power=scaling_power,
        per_level_tables=per_level_tables, n_tables=orbit_data.n_tables,
        potential_kind=potential_kind,
    )
    if geom is None:
        return None
    if geom["empty"]:
        return _empty_host_blas_plan(n_q)
    n_pairs, n_active, n_tboxes = geom["n_pairs"], geom["n_active"], geom["n_tboxes"]
    if n_pairs == 0:
        return _empty_host_blas_plan(
            n_q, n_active, n_tboxes, geom["box_gather_idx"],
            geom["target_gather_idx"], geom["target_ext_table_lev"],
            geom["target_ext_scale"],
        )

    pair_tgt_pos, pair_s_act, pair_mat_id, pair_case, pair_scales = (
        _build_canon_pair_arrays(
            geom, orbit_data, box_centers, box_levels, root_extent,
            table_root_extent, table_starting_level, case_encoding_bias,
            scaling_power, per_level_tables,
        )
    )
    id_perm = np.arange(n_q, dtype=np.int32)
    id_cases = np.all(orbit_data.case_inv_perm == id_perm[None, :], axis=1) & np.all(
        orbit_data.case_fwd_perm == id_perm[None, :], axis=1
    )
    order = np.lexsort((pair_case, pair_tgt_pos, pair_mat_id))
    s_mat, s_tgt = pair_mat_id[order], pair_tgt_pos[order]
    s_sbox, s_case, s_scale = pair_s_act[order], pair_case[order], pair_scales[order]
    uniq_m, m_starts, m_counts = np.unique(
        s_mat, return_index=True, return_counts=True
    )
    chunks: list[_OrbitBlasChunk] = []
    for m_id, a, cnt in zip(
        uniq_m.tolist(), m_starts.tolist(), m_counts.tolist(), strict=True
    ):
        b = a + cnt
        chunks.extend(_build_orbit_chunks(
            m_id, s_tgt[a:b], s_sbox[a:b], s_case[a:b], s_scale[a:b], id_cases
        ))

    disp_sf = disp_t_starts = disp_pair_sbox = None
    if has_log_disp:
        disp_sf = _compute_log_disp_factor(
            box_levels, geom["active_boxes"], root_extent, table_root_extent
        )
        if disp_sf is not None:
            t_ord = np.argsort(pair_tgt_pos, kind="stable")
            disp_pair_sbox = np.ascontiguousarray(pair_s_act[t_ord], dtype=np.int32)
            disp_t_starts, _ = _csr_starts_from_targets(pair_tgt_pos, n_tboxes)

    return List1HostBlasPlan(
        n_active, n_tboxes, n_pairs, n_q, geom["box_gather_idx"],
        geom["target_gather_idx"], tuple(chunks),
        max((c.n_pairs for c in chunks), default=0), disp_sf, disp_t_starts,
        disp_pair_sbox, geom["target_ext_table_lev"], geom["target_ext_scale"],
    )


class _RealHostBlasRunner:
    """Bound compiled pack/unpack calls + scratch buffers for one real dtype."""

    def __init__(
        self, plan: List1HostBlasPlan, inv_perm: np.ndarray,
        fwd_perm: np.ndarray, dt: np.dtype[Any],
    ) -> None:
        self.plan, self.dt = plan, dt
        self.inv_perm, self.fwd_perm = inv_perm, fwd_perm
        n_q = plan.n_q
        self.f_box = np.empty((plan.n_active_boxes, n_q), dtype=dt)
        self.u_box = np.zeros((plan.n_tboxes, n_q), dtype=dt)
        self.x_scratch = np.empty((plan.max_chunk_pairs, n_q), dtype=dt)
        self.y_scratch = np.empty((plan.max_chunk_pairs, n_q), dtype=dt)
        pack_k, unpack_k = (
            _get_host_kernel("pack", dt.str), _get_host_kernel("unpack", dt.str)
        )
        self._chunk_ops: list[tuple[_OrbitBlasChunk, Any, Any]] = []
        for ch in plan.chunks:
            n_p = ch.n_pairs
            sc = (
                ch.pair_scale if dt == np.float64
                else np.ascontiguousarray(ch.pair_scale, dtype=dt)
            )
            bp = None if (ch.all_identity_perm and ch.all_unit_scale) else (
                pack_k.bind(
                    n_q=n_q, f_box=self.f_box, case_inv_perm=inv_perm,
                    pair_sbox=ch.pair_sbox, pair_case=ch.pair_case,
                    pair_scale=sc, x_buf=self.x_scratch[:n_p],
                )
            )
            bu = None if (ch.all_identity_perm and ch.is_direct_target_order) else (
                unpack_k.bind(
                    n_q=n_q, y_buf=self.y_scratch[:n_p], case_fwd_perm=fwd_perm,
                    t_ids=ch.t_ids,
                    pair_row=Rows(ch.pair_row, offsets=ch.t_starts),
                    pair_case=Rows(ch.pair_case, offsets=ch.t_starts),
                    u_box=self.u_box,
                )
            )
            self._chunk_ops.append((ch, bp, bu))

    def run(self, mats_flat: np.ndarray) -> None:
        """Execute all bound pack -> BLAS GEMM -> bound unpack chunks."""
        self.u_box.fill(0)
        for ch, bp, bu in self._chunk_ops:
            mat, n_p = mats_flat[ch.mat_id], ch.n_pairs
            y_view = self.y_scratch[:n_p]
            if bp is None:
                np.matmul(self.f_box[ch.pair_sbox], mat, out=y_view)
            else:
                bp()
                np.matmul(self.x_scratch[:n_p], mat, out=y_view)
            if bu is None:
                self.u_box[ch.t_ids] += y_view
            else:
                bu()


def _cached_plan_runner(plan: List1HostBlasPlan, key: Any, factory: Any) -> Any:
    """Thread-safely fetch or populate ``plan._runners[key]``."""
    with plan._lock:
        if key not in plan._runners:
            plan._runners[key] = factory()
        return plan._runners[key]


def _bound_gather_call(
    plan: List1HostBlasPlan, n_pts: int, dt: np.dtype[Any]
) -> tuple[Any, np.ndarray]:
    """Return cached ``(bound_gather, f_box)`` for ``(n_pts, dt)``."""
    def _build() -> tuple[Any, np.ndarray]:
        f_box = np.empty((plan.n_active_boxes, plan.n_q), dtype=dt)
        return (
            _get_host_kernel("gather", dt.str).bind(
                n_q=plan.n_q, mode_coefs=np.empty(int(n_pts), dtype=dt),
                box_gather_idx=plan.box_gather_idx, f_box=f_box,
            ),
            f_box,
        )

    return _cached_plan_runner(plan, ("gather", dt.str, int(n_pts)), _build)


def _bound_scatter_call(
    plan: List1HostBlasPlan, n_pts: int, dt: np.dtype[Any], *, accumulate: bool
) -> Any:
    """Return cached bound scatter call for ``(n_pts, dt, accumulate)``."""
    return _cached_plan_runner(
        plan, ("scatter", dt.str, int(n_pts), bool(accumulate)),
        lambda: _get_host_kernel(
            "scatter", dt.str, accumulate=bool(accumulate)
        ).bind(
            n_q=plan.n_q, u_box=np.empty((plan.n_tboxes, plan.n_q), dtype=dt),
            target_gather_idx=plan.target_gather_idx,
            out_pot=np.empty(int(n_pts), dtype=dt),
        ),
    )


def _get_real_runner(
    plan: List1HostBlasPlan, inv_perm: np.ndarray, fwd_perm: np.ndarray,
    real_dt: np.dtype[Any],
) -> _RealHostBlasRunner:
    """Return cached :class:`_RealHostBlasRunner` (requires ``plan._lock``)."""
    key = ("real", real_dt.str)
    r = plan._runners.get(key)
    if (
        r is None
        or not np.array_equal(r.inv_perm, inv_perm)
        or not np.array_equal(r.fwd_perm, fwd_perm)
    ):
        r = _RealHostBlasRunner(plan, inv_perm, fwd_perm, real_dt)
        plan._runners[key] = r
    return r


def _run_numpy_blas_pass(
    plan: List1HostBlasPlan, mats_flat: np.ndarray, inv_perm: np.ndarray,
    fwd_perm: np.ndarray, f_box: np.ndarray, u_box: np.ndarray,
) -> None:
    """Pure-NumPy batched-BLAS fallback for real or complex arrays."""
    dt = f_box.dtype
    s_dt = np.dtype(np.float32 if dt in (np.float32, np.complex64) else np.float64)
    x_scr = np.empty((plan.max_chunk_pairs, plan.n_q), dtype=dt)
    y_scr = np.empty((plan.max_chunk_pairs, plan.n_q), dtype=dt)
    for ch in plan.chunks:
        mat, n_p = mats_flat[ch.mat_id], ch.n_pairs
        yv = y_scr[:n_p]
        if ch.all_identity_perm and ch.all_unit_scale:
            np.matmul(f_box[ch.pair_sbox], mat, out=yv)
        else:
            sc = (
                ch.pair_scale if s_dt == np.float64
                else ch.pair_scale.astype(s_dt, copy=False)
            )
            xv = x_scr[:n_p]
            xv[...] = (
                f_box[ch.pair_sbox[:, None], inv_perm[ch.pair_case]] * sc[:, None]
            )
            np.matmul(xv, mat, out=yv)
        if ch.all_identity_perm and ch.is_direct_target_order:
            u_box[ch.t_ids] += yv
        else:
            yp = yv[np.arange(n_p)[:, None], fwd_perm[ch.pair_case]]
            if ch.is_direct_target_order:
                u_box[ch.t_ids] += yp
            else:
                for u_i, tid in enumerate(ch.t_ids.tolist()):
                    u_box[tid] += yp[
                        int(ch.t_starts[u_i]) : int(ch.t_starts[u_i + 1])
                    ].sum(axis=0)


def _host_gather_boxes(
    mode_coefs: np.ndarray, box_gather_idx: np.ndarray, n_q: int,
    work_dt: np.dtype[Any], *, use_c: bool,
    plan: List1HostBlasPlan | None = None,
) -> np.ndarray:
    """Gather particle values into ``(n_sbox, n_q)`` using Native-C or NumPy."""
    if (
        use_c and work_dt.kind == "f" and box_gather_idx.dtype == np.int32
        and mode_coefs.dtype == work_dt and mode_coefs.flags.c_contiguous
    ):
        if plan is not None:
            bound_gather, f_box = _bound_gather_call(
                plan, int(mode_coefs.size), work_dt
            )
            bound_gather(mode_coefs=mode_coefs)
            return f_box
        f_box = np.empty((box_gather_idx.shape[0], n_q), dtype=work_dt)
        _get_host_kernel("gather", work_dt.str)(
            n_q=n_q, mode_coefs=mode_coefs,
            box_gather_idx=box_gather_idx, f_box=f_box,
        )
        return f_box
    return np.ascontiguousarray(mode_coefs[box_gather_idx])


def _host_scatter_targets(
    u_box: np.ndarray, target_gather_idx: np.ndarray, out_pot: np.ndarray,
    n_q: int, *, accumulate: bool, use_c: bool,
    plan: List1HostBlasPlan | None = None,
) -> np.ndarray:
    """Cast *u_box* to ``out_pot.dtype`` and scatter using Native-C or NumPy."""
    res_dt = np.dtype(out_pot.dtype)
    u_out = u_box if res_dt == u_box.dtype else np.ascontiguousarray(
        u_box.real if (res_dt.kind == "f" and u_box.dtype.kind == "c") else u_box,
        dtype=res_dt,
    )
    if (
        use_c and res_dt.kind == "f" and out_pot.flags.c_contiguous
        and target_gather_idx.dtype == np.int32
    ):
        if plan is not None:
            _bound_scatter_call(
                plan, int(out_pot.size), res_dt, accumulate=bool(accumulate)
            )(u_box=u_out, out_pot=out_pot)
        else:
            _get_host_kernel("scatter", res_dt.str, accumulate=bool(accumulate))(
                n_q=n_q, u_box=u_out,
                target_gather_idx=target_gather_idx, out_pot=out_pot,
            )
    elif accumulate:
        out_pot[target_gather_idx] += u_out
    else:
        out_pot[target_gather_idx] = u_out
    return out_pot


def execute_list1_host_blas(
    *, orbit_data: GroupedOrbitMatrices, plan: List1HostBlasPlan,
    mode_coefs: np.ndarray, out_pot: np.ndarray, accumulate: bool = False,
) -> np.ndarray:
    """Evaluate plain List 1 on host arrays using batched BLAS GEMMs."""
    if plan.n_tboxes == 0:
        return out_pot
    n_q = plan.n_q
    coef_arr = np.asarray(mode_coefs)
    coef_dt = np.dtype(coef_arr.dtype)
    work_dt = np.result_type(
        np.float64 if not np.issubdtype(coef_dt, np.inexact) else coef_dt,
        np.dtype(orbit_data.canonical_matrices.dtype),
    )
    use_c = native_c_available() and work_dt in (
        np.dtype(np.float32), np.dtype(np.float64),
        np.dtype(np.complex64), np.dtype(np.complex128),
    )
    coef_w = np.ascontiguousarray(coef_arr, dtype=work_dt)
    f_box = _host_gather_boxes(
        coef_w, plan.box_gather_idx, n_q, work_dt, use_c=use_c, plan=plan
    )

    u_box = np.zeros((plan.n_tboxes, n_q), dtype=work_dt)
    if plan.n_pairs > 0:
        mats_flat = orbit_data.canonical_matrices.reshape(-1, n_q, n_q)
        if mats_flat.dtype != work_dt or not mats_flat.flags.c_contiguous:
            mats_flat = np.ascontiguousarray(mats_flat, dtype=work_dt)
        inv_p = np.ascontiguousarray(orbit_data.case_inv_perm, dtype=np.int32)
        fwd_p = np.ascontiguousarray(orbit_data.case_fwd_perm, dtype=np.int32)
        if not use_c:
            _run_numpy_blas_pass(plan, mats_flat, inv_p, fwd_p, f_box, u_box)
        elif work_dt.kind == "f":
            with plan._lock:
                runner = _get_real_runner(plan, inv_p, fwd_p, work_dt)
                np.copyto(runner.f_box, f_box)
                runner.run(mats_flat)
                np.copyto(u_box, runner.u_box)
        else:
            rdt = np.dtype(np.float32 if work_dt == np.complex64 else np.float64)
            mr = np.ascontiguousarray(mats_flat.real, dtype=rdt)
            mi = np.ascontiguousarray(mats_flat.imag, dtype=rdt)
            with plan._lock:
                runner = _get_real_runner(plan, inv_p, fwd_p, rdt)
                np.copyto(runner.f_box, np.ascontiguousarray(f_box.real, dtype=rdt))
                runner.run(mr)
                u_re = runner.u_box.copy()
                runner.run(mi)
                u_im = runner.u_box.copy()
                np.copyto(runner.f_box, np.ascontiguousarray(f_box.imag, dtype=rdt))
                runner.run(mi)
                u_re -= runner.u_box
                runner.run(mr)
                u_im += runner.u_box
            u_box.real, u_box.imag = u_re, u_im

    if plan.disp_source_factor is not None and plan.disp_t_starts is not None:
        assert plan.disp_pair_sbox is not None
        box_mass = (
            f_box @ np.asarray(orbit_data.mode_nmlz[0], dtype=work_dt)
        ) * plan.disp_source_factor.astype(work_dt, copy=False)
        starts = plan.disp_t_starts
        ne = np.flatnonzero(starts[1:] > starts[:-1])
        if ne.size:
            u_box[ne] += np.add.reduceat(
                box_mass[plan.disp_pair_sbox], starts[ne]
            )[:, None]

    if plan.target_ext_table_lev is not None and plan.target_ext_scale is not None:
        ext_nmlz = np.asarray(orbit_data.exterior_mode_nmlz, dtype=work_dt)
        u_box += (
            coef_w[plan.target_gather_idx]
            * ext_nmlz[plan.target_ext_table_lev]
            * plan.target_ext_scale[:, None].astype(work_dt, copy=False)
        )

    return _host_scatter_targets(
        u_box, plan.target_gather_idx, out_pot, n_q,
        accumulate=accumulate, use_c=use_c, plan=plan,
    )


__all__ = [
    "List1HostBlasPlan", "build_list1_host_blas_plan", "execute_list1_host_blas",
]
