# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
"""Loopty kernels for orbit folding, unfolding, and B_d box-mode transforms."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any, NamedTuple

import loopty as lp
import numpy as np
from loopty.math import where

from volumential._runtime import schedule as _sched
from volumential.tables import orbits as _orbits
from volumential.tables.orbits import OrbitStructure


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array

Arr, Const, Fin, I64 = lp.Arr, lp.Const, lp.Fin, np.int64
T_val = lp.DType("T_val", default=lp.Real, kind="inexact")
n_c, n_p, n_cases, n_dim, n_g, n_w, n_ent, n_red, n_boxes, q_ord = lp.dims(
    "n_c n_p n_cases n_dim n_g n_w n_ent n_red n_boxes q_ord"
)
ORBIT_DEVICE_BLOCK_ENTRIES = 1 << 20
_AC = Arr[Fin[n_c], Fin[n_cases]]
_AD = Arr[Fin[n_cases], Fin[n_dim], I64]
_AP = Arr[Fin[n_c], Fin[n_p], I64]
_A3 = Arr[Fin[n_c], Fin[n_p], Fin[n_dim], I64]
_AG = Arr[Fin[n_g], Fin[n_dim], I64]
_B2 = Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val]
_B3 = Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val]


def _require_pyopencl_array() -> Any:
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cla_mod


def _code(s: Any, t: Any, st: Any, o: Any, q: Any) -> Any:
    sd, td = (s // st) % q, (t // st) % q
    sf, tf = q - 1 - sd, q - 1 - td
    fl = (o < 0) | ((o == 0) & ((sf < sd) | ((sf == sd) & (tf < td))))
    return where(fl, sf * q + tf, sd * q + td)


def _comb_diff(alp: Any, prev: Any, cur: Any, gsz: Any, sl: Any) -> Any:
    def _c(n: Any, k: Any) -> Any:
        return where(k == 1, n, where(k == 2, (n * (n - 1)) // 2, (n * (n - 1) * (n - 2)) // 6))  # noqa: E501

    k = gsz - sl
    return _c(alp - prev + k - 1, k) - _c(alp - cur + k - 1, k)


def _b2_reflect_read(arr: Any, sm: Any, q_dim: Any, i0: Any, i1: Any) -> Any:
    r0, r1 = q_dim - 1 - i0, q_dim - 1 - i1
    return where(sm < 2, where(sm == 0, arr[i0, i1], arr[r0, i1]), where(sm == 2, arr[i0, r1], arr[r0, r1]))  # noqa: E501


def _b2_perm_read(arr: Any, sw: Any, i0: Any, i1: Any) -> Any:
    return where(sw == 0, arr[i0, i1], arr[i1, i0])


def _b3_reflect_read(
    arr: Any, sm: Any, q_dim: Any, i0: Any, i1: Any, i2: Any
) -> Any:
    r0, r1, r2 = q_dim - 1 - i0, q_dim - 1 - i1, q_dim - 1 - i2
    a = where(sm == 0, arr[i0, i1, i2], arr[r0, i1, i2])
    b = where(sm == 2, arr[i0, r1, i2], arr[r0, r1, i2])
    c = where(sm == 4, arr[i0, i1, r2], arr[r0, i1, r2])
    d = where(sm == 6, arr[i0, r1, r2], arr[r0, r1, r2])
    return where(sm < 4, where(sm < 2, a, b), where(sm < 6, c, d))


def _b3_perm_read(
    arr: Any, pidx: Any, i0: Any, i1: Any, i2: Any, *, inverse: bool = False
) -> Any:
    v3 = arr[i1, i2, i0] if inverse else arr[i2, i0, i1]
    v4 = arr[i2, i0, i1] if inverse else arr[i1, i2, i0]
    lo = where(pidx == 0, arr[i0, i1, i2], where(pidx == 1, arr[i0, i2, i1], arr[i1, i0, i2]))  # noqa: E501
    hi = where(pidx == 3, v3, where(pidx == 4, v4, arr[i2, i1, i0]))
    return where(pidx < 3, lo, hi)


@lp.kernel
def orbit_axis_codes_kernel(
    case_ids: _AC, source_stride: _AD, orientation: _AD, group: _AD,
    axis_tau: _AD, axis_stride: Arr[Fin[n_dim], I64],
    codes: _A3, slots: _A3, negs: _A3, q: I64, n_q: I64, pair_start: I64,
):
    """Per-axis oriented codes, within-group slots, and reflection flags."""
    for c in codes.dom:
        for p in codes.dom[c]:
            for i in codes.dom[c, p]:
                case, pair = case_ids[c], pair_start + p
                s, t = pair // n_q, pair % n_q
                ci = _code(s, t, source_stride[case, i], orientation[case, i], q)
                codes[c, p, i] = ci
                slots[c, p, i] = lp.reduce_sum(
                    where(
                        (group[case, j] == group[case, i])
                        & (
                            (_code(s, t, source_stride[case, j], orientation[case, j], q) < ci)  # noqa: E501
                            | ((_code(s, t, source_stride[case, j], orientation[case, j], q) == ci) & (j < i))  # noqa: E501
                        ), 1, 0,
                    ) for j in Fin[n_dim]
                )
                sa, ta = (s // axis_stride[i]) % q, (t // axis_stride[i]) % q
                lo = (sa < q - 1 - sa) | ((sa == q - 1 - sa) & (ta < q - 1 - ta))
                negs[c, p, i] = where((axis_tau[case, i] < 0) | ((axis_tau[case, i] == 0) & ~lo), 1, 0)  # noqa: E501


@lp.kernel
def orbit_fold_product_kernel(
    case_ids: _AC, case_min: Arr[Fin[n_cases], I64], group: _AD,
    slot_stride: Arr[Fin[n_cases], Fin[n_dim], Fin[n_dim], I64],
    group_size: _AD, alphabet: _AD, radix: _AD,
    rank_offset: Arr[Fin[n_cases], I64], codes: _A3, slots: _A3, negs: _A3,
    rep_ids: _AP, signs: _AP, ranks: _AP,
    q: I64, n_q: I64, n_pairs: I64, pair_start: I64,
):
    """Representatives, signs, and compact ranks for a product-group block."""
    for c in rep_ids.dom:
        for p in rep_ids.dom[c]:
            case = case_ids[c]
            s_new = lp.reduce_sum(
                lp.reduce_sum(
                    where(slots[c, p, i] == r, (codes[c, p, i] // q) * slot_stride[case, i, r], 0)  # noqa: E501
                    for r in Fin[n_dim]
                ) for i in Fin[n_dim]
            )
            t_new = lp.reduce_sum(
                lp.reduce_sum(
                    where(slots[c, p, k] == m, (codes[c, p, k] % q) * slot_stride[case, k, m], 0)  # noqa: E501
                    for m in Fin[n_dim]
                ) for k in Fin[n_dim]
            )
            rep = case_min[case] * n_pairs + s_new * n_q + t_new
            rep_ids[c, p] = rep
            n_neg = lp.reduce_sum(negs[c, p, a] for a in Fin[n_dim])
            signs[c, p] = where(rep == case * n_pairs + pair_start + p, 1, 1 - 2 * (n_neg % 2))  # noqa: E501
            ranks[c, p] = rank_offset[case] + lp.reduce_sum(
                radix[case, b] * _comb_diff(
                    alphabet[case, b],
                    lp.reduce_sum(
                        where(
                            (group[case, d] == group[case, b]) & (slots[c, p, d] == slots[c, p, b] - 1),  # noqa: E501
                            codes[c, p, d], 0,
                        ) for d in Fin[n_dim]
                    ),
                    codes[c, p, b], group_size[case, b], slots[c, p, b],
                ) for b in Fin[n_dim]
            )


@lp.kernel
def orbit_fold_coset_kernel(
    case_ids: _AC, case_min: Arr[Fin[n_cases], I64],
    coset: Arr[Fin[n_c], Fin[n_w], Fin[n_g]],
    transform_stride: _AG, transform_flip: _AG,
    transform_odd: Arr[Fin[n_g], I64], axis_stride: Arr[Fin[n_dim], I64],
    rep_ids: _AP, signs: _AP, q: I64, n_q: I64, n_pairs: I64, pair_start: I64,
):
    """Representatives and signs for a block of entries over coset lists."""
    for c in rep_ids.dom:
        for p in rep_ids.dom[c]:
            pair = pair_start + p
            s, t = pair // n_q, pair % n_q
            if n_w > 0:
                best = lp.reduce_min(
                    (
                        (
                            lp.reduce_sum(
                                where(
                                    transform_flip[coset[c, j], i] != 0,
                                    q - 1 - (s // transform_stride[coset[c, j], i]) % q,  # noqa: E501
                                    (s // transform_stride[coset[c, j], i]) % q,
                                ) * axis_stride[i] for i in Fin[n_dim]
                            ) * n_q
                            + lp.reduce_sum(
                                where(
                                    transform_flip[coset[c, j], k] != 0,
                                    q - 1 - (t // transform_stride[coset[c, j], k]) % q,  # noqa: E501
                                    (t // transform_stride[coset[c, j], k]) % q,
                                ) * axis_stride[k] for k in Fin[n_dim]
                            )
                        ) * n_w + j
                    ) * 2 + transform_odd[coset[c, j]] for j in Fin[n_w]
                )
                rep_ids[c, p] = case_min[case_ids[c]] * n_pairs + best // (2 * n_w)
                signs[c, p] = 1 - 2 * (best % 2)
            else:
                rep_ids[c, p], signs[c, p] = case_ids[c] * n_pairs + pair, 1


@lp.kernel
def orbit_rank_to_position_kernel(
    ranks: Arr[Fin[n_ent], Fin[n_red]], pos_of_rank: Arr[Fin[n_red], Fin[n_red]],
    positions: Arr[Fin[n_ent], I64],
):
    """Position among the stored ids of each entry's representative."""
    for e in positions.dom:
        positions[e] = pos_of_rank[ranks[e]]


@lp.kernel
def orbit_unfold_kernel(
    values: Arr[Fin[n_red], T_val], positions: Arr[Fin[n_ent], Fin[n_red]],
    signs: Arr[Fin[n_ent], I64], out: Arr[Fin[n_ent], T_val],
):
    """Full-table values ``out[e] = signs[e] * values[positions[e]]``."""
    for e in out.dom:
        out[e] = signs[e] * values[positions[e]]


@lp.kernel
def b2_transform_box_modes_kernel(
    x: _B2, b_codes: Arr[Fin[n_boxes], np.uint8],
    scales: Arr[Fin[n_boxes], np.float64], out: _B2,
    *, inverse: Const[bool] = False,
):
    """Apply 3-bit :math:`B_2` ``b_code`` and covariant scale to 2D box tensors."""
    for b in out.dom:
        tmp = lp.scratch((q_ord, q_ord), dtype=T_val)
        sw, sm, sc = b_codes[b] % 2, b_codes[b] // 2, scales[b]
        if inverse:
            for r0, r1 in out.dom[b]:
                tmp[r0, r1] = _b2_perm_read(x[b], sw, r0, r1)
            for i0, i1 in out.dom[b]:
                out[b, i0, i1] = sc * _b2_reflect_read(tmp, sm, q_ord, i0, i1)
        else:
            for r0, r1 in out.dom[b]:
                tmp[r0, r1] = sc * _b2_reflect_read(x[b], sm, q_ord, r0, r1)
            for c0, c1 in out.dom[b]:
                out[b, c0, c1] = _b2_perm_read(tmp, sw, c0, c1)


@lp.kernel
def b3_transform_box_modes_kernel(
    x: _B3, b_codes: Arr[Fin[n_boxes], np.uint8],
    scales: Arr[Fin[n_boxes], np.float64], out: _B3,
    *, inverse: Const[bool] = False,
):
    """Apply 6-bit :math:`B_3` ``b_code`` and covariant scale to 3D box tensors."""
    for b in out.dom:
        tmp = lp.scratch((q_ord, q_ord, q_ord), dtype=T_val)
        pidx, sm, sc = b_codes[b] % 8, b_codes[b] // 8, scales[b]
        if inverse:
            for r0, r1, r2 in out.dom[b]:
                tmp[r0, r1, r2] = _b3_perm_read(x[b], pidx, r0, r1, r2, inverse=True)
            for i0, i1, i2 in out.dom[b]:
                out[b, i0, i1, i2] = sc * _b3_reflect_read(tmp, sm, q_ord, i0, i1, i2)  # noqa: E501
        else:
            for r0, r1, r2 in out.dom[b]:
                tmp[r0, r1, r2] = sc * _b3_reflect_read(x[b], sm, q_ord, r0, r1, r2)
            for c0, c1, c2 in out.dom[b]:
                out[b, c0, c1, c2] = _b3_perm_read(tmp, pidx, c0, c1, c2)


def _make_sched(kern: Any, is_2d: bool):
    wg0 = 64 if is_2d else 128

    @lru_cache(maxsize=8)
    def _s(transform_kind: str = "cpu", wg_size: int = wg0) -> lp.Schedule:
        return (
            _sched.parallel_2d(kern, kern.c, kern.p, transform_kind, wg_size, allow_auto=False)  # noqa: E501
            if is_2d
            else _sched.parallel_1d(kern, kern.e, transform_kind, wg_size, allow_auto=False)  # noqa: E501
        )

    _s.__doc__ = f"Checked OpenCL schedule of ``{kern.term.name}``."
    return _s


def _make_bd_sched(kern: Any):
    @lru_cache(maxsize=64)
    def _s(
        q_order: int, transform_kind: str = "cpu", wg_size: int = 32, *,
        inverse: bool = False, val_dtype: np.dtype | type = np.float64,
    ) -> lp.Schedule:
        if (q_val := int(q_order)) < 1:
            raise ValueError(f"q_order must be >= 1, got {q_order!r}")
        k = kern.specialize(T_val=np.dtype(val_dtype), inverse=bool(inverse))
        sc = lp.Schedule(k, target="opencl").assume(k.q_ord == q_val).set_memory(k.tmp, "private")  # noqa: E501
        return sc.split(k.b, max(1, int(wg_size))).on_groups(k.b.outer).on_items(k.b.inner) if transform_kind == "gpu" else sc.on_groups(k.b)  # noqa: E501

    _s.__doc__ = f"Checked OpenCL schedule of ``{kern.term.name}``."
    return _s


orbit_axis_codes_schedule = _make_sched(orbit_axis_codes_kernel, True)
orbit_fold_product_schedule = _make_sched(orbit_fold_product_kernel, True)
orbit_fold_coset_schedule = _make_sched(orbit_fold_coset_kernel, True)
orbit_rank_to_position_schedule = _make_sched(orbit_rank_to_position_kernel, False)
orbit_unfold_schedule = _make_sched(orbit_unfold_kernel, False)
b2_transform_box_modes_schedule = _make_bd_sched(b2_transform_box_modes_kernel)
b3_transform_box_modes_schedule = _make_bd_sched(b3_transform_box_modes_kernel)


class OrbitKernelTables(NamedTuple):
    """Per-case and per-transform host tables for fold kernels."""

    case_min: np.ndarray
    source_stride: np.ndarray
    orientation: np.ndarray
    group: np.ndarray
    axis_tau: np.ndarray
    slot_stride: np.ndarray
    group_size: np.ndarray
    alphabet: np.ndarray
    radix: np.ndarray
    rank_offset: np.ndarray
    axis_stride: np.ndarray
    transform_stride: np.ndarray
    transform_flip: np.ndarray
    transform_odd: np.ndarray
    visit_width: int


def orbit_kernel_tables(structure: OrbitStructure) -> OrbitKernelTables:
    """Build host lookup tables :func:`fold_on_queue` uploads for *structure*."""
    dim, q, nc = int(structure.dim), int(structure.q_order), int(structure.n_cases)
    ax_st = np.array([q ** (dim - 1 - i) for i in range(dim)], I64)
    slot_st, gsz, alp = np.zeros((nc, dim, dim), I64), np.ones((nc, dim), I64), np.ones((nc, dim), I64)  # noqa: E501
    rad, roff = np.zeros((nc, dim), I64), np.zeros(nc, I64)
    if structure.engine == "product":
        offs = _orbits._compact_case_offsets(structure)[0]
        for cid in range(nc):
            canon, w = int(structure.case_min[cid]), 1
            for axes, alpha in reversed(_orbits._case_code_groups(structure, canon)):
                for i in axes:
                    slot_st[cid, i, : len(axes)] = ax_st[axes]
                    gsz[cid, i], alp[cid, i], rad[cid, i] = len(axes), alpha, w
                w *= _orbits._comb(alpha + len(axes) - 1, len(axes))
            roff[cid] = offs[canon]
    p, sg = structure.transform_perms.astype(np.intp), np.asarray(structure.transform_signs)  # noqa: E501
    return OrbitKernelTables(
        np.asarray(structure.case_min, I64),
        np.ascontiguousarray(ax_st[structure.case_source_axis.astype(np.intp)], I64),
        np.asarray(structure.case_orientation, I64),
        np.asarray(structure.case_group, I64),
        np.asarray(structure.case_axis_tau, I64), slot_st, gsz, alp, rad, roff,
        ax_st, np.ascontiguousarray(ax_st[p], I64),
        np.ascontiguousarray(np.take_along_axis(sg, p, 1) < 0, I64),
        np.asarray(structure.transform_characters < 0, I64),
        int(np.max(np.diff(structure.coset_offsets))),
    )


def _to_dev(queue: cl.CommandQueue, ary: Any, dtype: Any = I64) -> Any:
    cla = _require_pyopencl_array()
    if isinstance(ary, cla.Array):
        return ary
    return cla.to_device(
        queue, np.ascontiguousarray(ary) if dtype is None else np.ascontiguousarray(ary, dtype)  # noqa: E501
    )


def fold_on_queue(
    queue: cl.CommandQueue, structure: OrbitStructure, case_ids: np.ndarray,
    pair_start: int = 0, n_window: int | None = None, *,
    tables: OrbitKernelTables | None = None, transform_kind: str = "cpu",
) -> tuple[pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array | None]:
    """Fold entries of *case_ids* over *n_window* pairs from *pair_start*."""
    cla = _require_pyopencl_array()
    n_pairs, start = int(structure.n_pairs), int(pair_start)
    window = n_pairs - start if n_window is None else int(n_window)
    if start < 0 or window < 0 or start + window > n_pairs:
        raise ValueError("the pair window must lie within one case")
    tables = orbit_kernel_tables(structure) if tables is None else tables
    cases = np.ascontiguousarray(case_ids, I64).ravel()
    shape, prod = (int(cases.size), window), structure.engine == "product"
    rep_d, sgn_d = cla.empty(queue, shape, I64), cla.empty(queue, shape, I64)
    rnk_d = cla.empty(queue, shape, I64) if prod else None
    if cases.size == 0 or window == 0:
        return rep_d, sgn_d, rnk_d
    cmn = {
        "case_ids": _to_dev(queue, cases), "q": I64(structure.q_order),
        "n_q": I64(structure.n_q_points), "pair_start": I64(start),
    }
    if prod:
        d3 = (*shape, int(structure.dim))
        wk = {k: cla.empty(queue, d3, I64) for k in ("codes", "slots", "negs")}
        ck = ("source_stride", "orientation", "group", "axis_tau", "axis_stride")
        pk = ("case_min", "group", "slot_stride", "group_size", "alphabet", "radix", "rank_offset")  # noqa: E501
        dev = {k: _to_dev(queue, getattr(tables, k)) for k in {*ck, *pk}}
        orbit_axis_codes_schedule(transform_kind).launch(
            queue, auto_events=True, **cmn, **wk, **{k: dev[k] for k in ck}
        )
        orbit_fold_product_schedule(transform_kind).launch(
            queue, auto_events=True, **cmn, **wk, rep_ids=rep_d, signs=sgn_d,
            ranks=rnk_d, n_pairs=I64(n_pairs), **{k: dev[k] for k in pk},
        )
        return rep_d, sgn_d, rnk_d
    offs, visits = structure.coset_offsets, np.empty((cases.size, int(tables.visit_width)), I64)  # noqa: E501
    for row, cid in enumerate(cases.tolist()):
        v = structure.coset_transforms[int(offs[cid]) : int(offs[cid + 1])]
        visits[row, : v.size], visits[row, v.size :] = v, v[-1]
    fk = ("case_min", "transform_stride", "transform_flip", "transform_odd", "axis_stride")  # noqa: E501
    orbit_fold_coset_schedule(transform_kind).launch(
        queue, auto_events=True, **cmn, coset=_to_dev(queue, visits), rep_ids=rep_d,
        signs=sgn_d, n_pairs=I64(n_pairs), **{k: _to_dev(queue, getattr(tables, k)) for k in fk},  # noqa: E501
    )
    return rep_d, sgn_d, None


def unfold_on_queue(
    queue: cl.CommandQueue, structure: OrbitStructure,
    stored_ids: np.ndarray, values: np.ndarray, *,
    block_entries: int = ORBIT_DEVICE_BLOCK_ENTRIES, transform_kind: str = "cpu",
) -> np.ndarray:
    """Expand orbit-reduced values to the full table on *queue*."""
    vals = np.ascontiguousarray(values)
    if np.issubdtype(vals.dtype, np.complexfloating):
        raise TypeError("the device unfold takes real values; use the host copy")
    cla, stored = _require_pyopencl_array(), np.ascontiguousarray(stored_ids, I64)
    if np.any(stored[1:] <= stored[:-1]):
        raise ValueError("stored orbit IDs must be strictly ascending")
    if not np.array_equal(_orbits.canonicalize_entries(structure, stored)[0], stored):  # noqa: E501
        raise RuntimeError("stored orbit IDs are not all representatives")
    n_p, n_c_val, blk = int(structure.n_pairs), int(structure.n_cases), max(1, int(block_entries))  # noqa: E501
    out, per_c, win = np.empty(n_c_val * n_p, vals.dtype), max(1, blk // n_p), min(n_p, blk)  # noqa: E501
    tables, vals_d, por_d = orbit_kernel_tables(structure), cla.to_device(queue, vals), None  # noqa: E501
    if structure.engine == "product":
        por = np.full(int(_orbits._compact_case_offsets(structure)[1].sum()), -1, I64)  # noqa: E501
        por[_orbits.orbit_compact_ranks(structure, stored)] = np.arange(stored.size, dtype=I64)  # noqa: E501
        if np.any(por < 0):
            raise RuntimeError("orbit canonical IDs are not present in representatives")  # noqa: E501
        por_d = _to_dev(queue, por)
    for c0 in range(0, n_c_val, per_c):
        cases = np.arange(c0, min(n_c_val, c0 + per_c), dtype=I64)
        for p0 in range(0, n_p, win):
            w = min(win, n_p - p0)
            rep_d, sgn_d, rnk_d = fold_on_queue(
                queue, structure, cases, p0, w, tables=tables, transform_kind=transform_kind  # noqa: E501
            )
            n = int(cases.size) * w
            if rnk_d is not None and por_d is not None:
                pos_d = cla.empty(queue, (n,), I64)
                orbit_rank_to_position_schedule(transform_kind).launch(
                    queue, auto_events=True, checking_once=("pos_of_rank",),
                    ranks=rnk_d.reshape(n), pos_of_rank=por_d, positions=pos_d,
                )
            else:
                pos_d = _to_dev(queue, _orbits._lookup_stored_positions(stored, rep_d.get().reshape(n)))  # noqa: E501
            out_d = cla.empty(queue, (n,), dtype=vals.dtype)
            orbit_unfold_schedule(transform_kind).launch(
                queue, auto_events=True, values=vals_d, positions=pos_d,
                signs=sgn_d.reshape(n), out=out_d,
            )
            got = out_d.get().reshape(int(cases.size), w)
            for k, cid in enumerate(cases.tolist()):
                out[cid * n_p + p0 : cid * n_p + p0 + w] = got[k]
    return out


def apply_bd_box_modes_on_queue(
    queue: cl.CommandQueue, x_boxes: np.ndarray | pyopencl.array.Array,
    b_codes: np.ndarray | pyopencl.array.Array, dim: int, *,
    scales: np.ndarray | pyopencl.array.Array | None = None,
    inverse: bool = False, transform_kind: str = "cpu", wg_size: int = 32,
) -> pyopencl.array.Array:
    """Apply 1-byte :math:`B_d` ``b_codes`` to a batch of box tensors on *queue*."""
    if (d := int(dim)) not in (2, 3):
        raise ValueError(f"requires dim 2 or 3, got {dim!r}")
    cla, x_dev = _require_pyopencl_array(), _to_dev(queue, x_boxes, dtype=None)
    orig, n_b = x_dev.shape, int(x_dev.shape[0])
    if len(orig) == 2:
        if (q_val := round(int(orig[1]) ** (1.0 / d))) ** d != int(orig[1]):
            raise ValueError(f"cannot reshape axis of size {orig[1]} to q**{d}")
        x_nd = x_dev.reshape((n_b, *([q_val] * d)))
    elif len(orig) == d + 1 and all(int(s) == int(orig[1]) for s in orig[1:]):
        q_val, x_nd = int(orig[1]), x_dev
    else:
        raise ValueError(f"unexpected x_boxes shape {orig} for dim={d}")
    out_nd = cla.empty(queue, x_nd.shape, dtype=x_nd.dtype)
    if n_b == 0:
        return out_nd.reshape(orig)
    sfn = b2_transform_box_modes_schedule if d == 2 else b3_transform_box_modes_schedule  # noqa: E501
    sc = np.ones(n_b, np.float64) if scales is None else scales
    _sched.specialize_schedule(
        sfn(q_val, transform_kind, wg_size, inverse=bool(inverse), val_dtype=x_nd.dtype)  # noqa: E501
    ).launch(
        queue, auto_events=True, x=x_nd, b_codes=_to_dev(queue, b_codes, np.uint8),
        scales=_to_dev(queue, sc, np.float64), out=out_nd,
    )
    return out_nd.reshape(orig)
