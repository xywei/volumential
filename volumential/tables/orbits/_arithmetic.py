# SPDX-License-Identifier: MIT
"""Arithmetic ORBIT addressing and reduced-table orbit reconstruction builders."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import permutations, product
from typing import Any

import numpy as np

from volumential.tables.orbits._gallery import (
    _decode_mode_axes,
    _decode_mode_axes_cached,
    _encode_case_vecs,
    _encode_mode_axes,
    _grouped_case_entry_ids,
    _lex_multiset_rank,
)
from volumential.tables.orbits._signed_orbits import _fold_case_rows


def _case_arithmetic_axis_descriptors(
    case_vec,
    *,
    axis_groups=None,
    direction_signs=None,
):
    cvec = [int(v) for v in case_vec]
    dim = len(cvec)
    group_specs = (
        (tuple(range(dim)),)
        if axis_groups is None
        else tuple(tuple(int(ax) for ax in g) for g in axis_groups)
    )
    dir_signs = (
        (0,) * dim
        if direction_signs is None
        else tuple(int(x) for x in direction_signs)
    )
    axis_perm = [0] * dim
    axis_signs = [0] * dim
    axis_group_ids = [0] * dim
    next_grp = 0

    active_specs, inactive_specs = [], []
    for g in group_specs:
        out_axes = tuple(sorted(g))
        n_act = sum(1 for ax in out_axes if dir_signs[ax] != 0)
        if n_act:
            if n_act != len(out_axes):
                raise ValueError(
                    "directional arithmetic groups cannot mix active axes"
                )
            active_specs.append(out_axes)
        else:
            inactive_specs.append(out_axes)

    if active_specs:
        sorted_active = tuple(sorted(ax for g in active_specs for ax in g))
        perm_opts = [tuple(permutations(g)) for g in active_specs]

        def _candidate(line_sign, permuted):
            pmap, smap = {}, {}
            for out_ax, p_ax in zip(active_specs, permuted, strict=True):
                for oa, ia in zip(out_ax, p_ax, strict=True):
                    pmap[oa] = ia
                    smap[oa] = line_sign * dir_signs[oa] * dir_signs[ia]
            key = (
                tuple(cvec[pmap[a]] * smap[a] for a in sorted_active),
                tuple(pmap[a] for a in sorted_active),
            )
            return key, pmap, smap

        _, best_perm, best_sign = min(
            (_candidate(ls, pg) for ls in (-1, 1) for pg in product(*perm_opts)),
            key=lambda c: c[0],
        )
        for oa in sorted_active:
            axis_perm[oa] = best_perm[oa]
            axis_signs[oa] = best_sign[oa]
            axis_group_ids[oa] = next_grp
            next_grp += 1

    for out_axes in inactive_specs:
        last_abs = None
        cur_grp = next_grp - 1
        for oa, ia in zip(
            out_axes,
            sorted(out_axes, key=lambda ax: (-abs(cvec[ax]), ax)),
            strict=True,
        ):
            val = cvec[ia]
            aval = -val if val < 0 else val
            if last_abs != aval:
                cur_grp += 1
                last_abs = aval
            axis_perm[oa] = ia
            axis_signs[oa] = -1 if val > 0 else (1 if val < 0 else 0)
            axis_group_ids[oa] = cur_grp
        next_grp = cur_grp + 1

    return (
        np.array(axis_perm, dtype=np.uint8),
        np.array(axis_signs, dtype=np.int8),
        np.array(axis_group_ids, dtype=np.uint8),
    )


def _canonical_case_from_axis_descriptors(case_vec, axis_perm, axis_sign):
    return [
        0 if int(s) == 0 else int(case_vec[int(ia)]) * int(s)
        for ia, s in zip(axis_perm, axis_sign, strict=True)
    ]


def _kernel_axis_preserving_arithmetic_symmetry(table, reconstruction_maps):
    dim = int(table.dim)
    fixed_axes: set[int] = set()
    axis_sign_power = np.zeros(dim, dtype=np.uint8)
    direction_signs = np.zeros(dim, dtype=np.int8)
    direction_sign_axis = -1
    direction_abs_group = np.full(dim, -1, dtype=np.int16)
    direction_sign_power = np.uint8(0)
    direction_vector = None
    has_dir = False

    kernel = table.integral_knl
    while kernel is not None:
        cls_name = kernel.__class__.__name__
        if cls_name in {"AxisTargetDerivative", "AxisSourceDerivative"}:
            axis = int(kernel.axis)
            if not (0 <= axis < dim):
                return None
            fixed_axes.add(axis)
            axis_sign_power[axis] ^= np.uint8(1)
        elif cls_name == "DirectionalSourceDerivative":
            src_dir = getattr(kernel, "_volumential_source_direction", None)
            if src_dir is None:
                return None
            src_dir = np.asarray(src_dir, dtype=np.float64).ravel()
            if src_dir.shape != (dim,):
                return None
            direction_sign_power ^= np.uint8(1)
            if has_dir and direction_vector is not None:
                if not np.allclose(src_dir, direction_vector):
                    return None
            else:
                active = tuple(
                    int(ax)
                    for ax in np.flatnonzero(
                        np.abs(src_dir) > 100 * np.finfo(np.float64).eps
                    )
                )
                if not active:
                    return None
                direction_signs[list(active)] = np.sign(
                    src_dir[list(active)]
                ).astype(np.int8)
                abs_groups: list[float] = []
                for ax in active:
                    aval = abs(float(src_dir[ax]))
                    for gid, gabs in enumerate(abs_groups):
                        if np.isclose(aval, gabs):
                            direction_abs_group[ax] = gid
                            break
                    else:
                        direction_abs_group[ax] = len(abs_groups)
                        abs_groups.append(aval)
                direction_sign_axis = active[0]
                direction_vector = src_dir.copy()
                has_dir = True
        elif not hasattr(kernel, "inner_kernel"):
            break
        kernel = getattr(kernel, "inner_kernel", None)

    unique_gids = [
        int(g) for g in sorted(np.unique(direction_abs_group)) if g >= 0
    ] + [-1]
    axis_groups_list = []
    for gid in unique_gids:
        g_axes = [ax for ax in range(dim) if int(direction_abs_group[ax]) == gid]
        axis_groups_list.extend((ax,) for ax in g_axes if ax in fixed_axes)
        free = tuple(ax for ax in g_axes if ax not in fixed_axes)
        if free:
            axis_groups_list.append(free)

    expected = set()
    for st in product((-1, 1), repeat=dim):
        for pt in permutations(range(dim)):
            if any(pt[ax] != ax for ax in fixed_axes):
                continue
            line_sign = 1
            if has_dir:
                line_sign = None
                valid = True
                for oa, ia in enumerate(pt):
                    od, id_ = int(direction_signs[oa]), int(direction_signs[ia])
                    if od == 0 or id_ == 0:
                        if od != id_:
                            valid = False
                            break
                        continue
                    if int(direction_abs_group[oa]) != int(direction_abs_group[ia]):
                        valid = False
                        break
                    cand = st[ia] * od * id_
                    if line_sign is None:
                        line_sign = cand
                    elif cand != line_sign:
                        valid = False
                        break
                if not valid or line_sign is None:
                    continue
            t_sign = line_sign if direction_sign_power else 1
            for ax in range(dim):
                if axis_sign_power[ax]:
                    t_sign *= st[ax]
            expected.add((st, pt, int(t_sign)))

    signatures = reconstruction_maps.get("transform_signatures")
    if signatures is None:
        return None
    actual = {
        (tuple(int(v) for v in st), tuple(int(v) for v in pt), int(ts))
        for (st, pt), ts in zip(
            signatures,
            np.asarray(reconstruction_maps["transform_signs"], dtype=np.int8),
            strict=True,
        )
    }
    if actual != expected or len(actual) != len(signatures):
        return None

    return {
        "axis_groups": tuple(axis_groups_list),
        "axis_sign_power": axis_sign_power,
        "axis_direction_signs": direction_signs,
        "direction_sign_axis": int(
            direction_sign_axis if direction_sign_power else -1
        ),
    }


def _canonicalize_arithmetic_entry_axes(
    case_id,
    source_mode_id,
    target_point_id,
    *,
    case_axis_perm,
    case_axis_sign,
    case_axis_group,
    axis_sign_power=None,
    axis_direction_signs=None,
    direction_sign_axis=-1,
    q_order,
    dim,
):
    dim = int(dim)
    q = int(q_order)
    sign_pow = (
        np.zeros(dim, dtype=np.uint8) if axis_sign_power is None else axis_sign_power
    )
    dir_sgn = (
        np.zeros(dim, dtype=np.int8)
        if axis_direction_signs is None
        else axis_direction_signs
    )
    s_raw = _decode_mode_axes(source_mode_id, q, dim)
    t_raw = _decode_mode_axes(target_point_id, q, dim)

    s_out, t_out, groups, a_signs = [], [], [], []
    entry_sign = 1
    for out_ax in range(dim):
        in_ax = int(case_axis_perm[case_id, out_ax])
        a_sgn = int(case_axis_sign[case_id, out_ax])
        sa, ta = s_raw[in_ax], t_raw[in_ax]
        applied = 1
        if a_sgn < 0:
            sa, ta, applied = q - 1 - sa, q - 1 - ta, -1
        elif a_sgn == 0:
            sf, tf = q - 1 - sa, q - 1 - ta
            if (sf, tf) < (sa, ta):
                sa, ta, applied = sf, tf, -1
        if int(sign_pow[in_ax]):
            entry_sign *= applied
        if int(direction_sign_axis) == out_ax:
            entry_sign *= applied * int(dir_sgn[in_ax]) * int(dir_sgn[out_ax])
        s_out.append(sa)
        t_out.append(ta)
        groups.append(int(case_axis_group[case_id, out_ax]))
        a_signs.append(a_sgn)
    return s_out, t_out, groups, a_signs, entry_sign


def _evaluate_arithmetic_orbit_entry(
    case_id,
    source_mode_id,
    target_point_id,
    *,
    case_orbit_ranks,
    case_axis_perm,
    case_axis_sign,
    case_axis_group,
    axis_sign_power=None,
    axis_direction_signs=None,
    direction_sign_axis=-1,
    q_order,
    dim,
):
    s_axes, t_axes, groups, _, entry_sign = _canonicalize_arithmetic_entry_axes(
        case_id,
        source_mode_id,
        target_point_id,
        case_axis_perm=case_axis_perm,
        case_axis_sign=case_axis_sign,
        case_axis_group=case_axis_group,
        axis_sign_power=axis_sign_power,
        axis_direction_signs=axis_direction_signs,
        direction_sign_axis=direction_sign_axis,
        q_order=q_order,
        dim=dim,
    )
    if int(dim) not in (2, 3):
        raise NotImplementedError("scalar arithmetic ORBIT supports dim 2 or 3")
    network = ((0, 1),) if int(dim) == 2 else ((0, 1), (1, 2), (0, 1), (0, 2))
    for i, j in network:
        if groups[i] == groups[j] and (s_axes[j], t_axes[j]) < (
            s_axes[i],
            t_axes[i],
        ):
            s_axes[i], s_axes[j] = s_axes[j], s_axes[i]
            t_axes[i], t_axes[j] = t_axes[j], t_axes[i]
    n_q = int(q_order) ** int(dim)
    entry_id = (
        int(case_orbit_ranks[case_id]) * n_q * n_q
        + _encode_mode_axes(s_axes, q_order) * n_q
        + _encode_mode_axes(t_axes, q_order)
    )
    return int(entry_id), int(entry_sign)


def _rank_multiset(values: Sequence[int], alphabet_size: int) -> int:
    """Rank a sorted multiset of symbols in colex order over the alphabet."""
    arr = np.asarray(values, dtype=np.int64)[None, :]
    return int(_lex_multiset_rank(arr, int(alphabet_size))[0]) if arr.size else 0


def _compact_arithmetic_case_value_count(case_axis_sign, case_axis_group, q_order):
    signs = np.asarray(case_axis_sign, dtype=np.int8)
    groups = np.asarray(case_axis_group, dtype=np.int64)
    q2 = int(q_order) ** 2
    folded = (q2 + 1) // 2
    count = 1
    for gid in range(int(np.max(groups)) + 1):
        axes = np.flatnonzero(groups == gid)
        if axes.size:
            alpha = folded if np.any(signs[axes] == 0) else q2
            count *= math.comb(alpha + int(axes.size) - 1, int(axes.size))
    return int(count)


def _evaluate_compact_arithmetic_orbit_entry(
    case_id,
    source_mode_id,
    target_point_id,
    *,
    case_orbit_ranks,
    case_value_offsets,
    case_axis_perm,
    case_axis_sign,
    case_axis_group,
    axis_sign_power=None,
    axis_direction_signs=None,
    direction_sign_axis=-1,
    q_order,
    dim,
):
    dim_i = int(dim)
    s_raw = np.asarray(
        _decode_mode_axes(source_mode_id, q_order, dim_i), dtype=np.int32
    ).reshape(1, 1, dim_i)
    t_raw = np.asarray(
        _decode_mode_axes(target_point_id, q_order, dim_i), dtype=np.int32
    ).reshape(1, 1, dim_i)
    ids, signs = evaluate_case_compact_arithmetic_entries(
        int(case_id),
        s_raw=s_raw,
        t_raw=t_raw,
        case_orbit_ranks=np.asarray(case_orbit_ranks),
        case_value_offsets=np.asarray(case_value_offsets),
        case_axis_perm=np.asarray(case_axis_perm),
        case_axis_sign=np.asarray(case_axis_sign),
        case_axis_group=np.asarray(case_axis_group),
        axis_sign_power=np.zeros(dim_i, dtype=np.uint8)
        if axis_sign_power is None
        else np.asarray(axis_sign_power),
        axis_direction_signs=np.zeros(dim_i, dtype=np.int8)
        if axis_direction_signs is None
        else np.asarray(axis_direction_signs),
        direction_sign_axis=int(direction_sign_axis),
        q_order=int(q_order),
        dim=dim_i,
    )
    return int(ids[0, 0]), int(signs[0, 0])


def _entry_has_odd_reconstruction_stabilizer(
    case_id, source_mode_id, target_point_id, reconstruction_maps
):
    return bool(
        _odd_stabilizer_mask(
            case_id,
            np.array([int(source_mode_id)], dtype=np.int64),
            np.array([int(target_point_id)], dtype=np.int64),
            reconstruction_maps,
        )[0]
    )


def build_arithmetic_case_metadata(
    table, arithmetic_symmetry: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Build the per-case arithmetic ORBIT descriptors for *table*.

    :arg table: A ``NearFieldInteractionTable`` from
        :mod:`volumential.tables.table`.
    :arg arithmetic_symmetry: Optional kernel symmetry description, as returned
        by the kernel analysis in the expansion wrangler. ``None`` requests the
        symmetry-free (scalar) descriptors.
    :returns: A dict of descriptor arrays and counts, or ``None`` when the
        case orbit count or the compact entry count overflows the index dtypes
        the generated kernel uses.
    """
    dim = int(table.dim)
    if arithmetic_symmetry is None:
        axis_groups = None
        axis_sign_power = np.zeros(dim, dtype=np.uint8)
        axis_direction_signs = np.zeros(dim, dtype=np.int8)
        direction_sign_axis = -1
    else:
        axis_groups = arithmetic_symmetry["axis_groups"]
        axis_sign_power = np.asarray(
            arithmetic_symmetry["axis_sign_power"], dtype=np.uint8
        )
        axis_direction_signs = np.asarray(
            arithmetic_symmetry["axis_direction_signs"], dtype=np.int8
        )
        direction_sign_axis = int(arithmetic_symmetry["direction_sign_axis"])

    case_vecs = np.asarray(table.interaction_case_vecs, dtype=np.int32)
    n_cases = int(table.n_cases)
    case_axis_perm = np.empty((n_cases, dim), dtype=np.uint8)
    case_axis_sign = np.empty((n_cases, dim), dtype=np.int8)
    case_axis_group = np.empty((n_cases, dim), dtype=np.uint8)
    canonical_vecs = np.empty((n_cases, dim), dtype=np.int64)

    for cid, cvec in enumerate(case_vecs):
        perm, sgn, grp = _case_arithmetic_axis_descriptors(
            cvec, axis_groups=axis_groups, direction_signs=axis_direction_signs
        )
        case_axis_perm[cid] = perm
        case_axis_sign[cid] = sgn
        case_axis_group[cid] = grp
        canonical_vecs[cid] = np.where(sgn == 0, 0, cvec[perm] * sgn)

    canonical_case_ids = table.case_indices[
        _encode_case_vecs(table, canonical_vecs)
    ].astype(np.int32)
    unique_canon, case_orbit_ranks_i = np.unique(
        canonical_case_ids, return_inverse=True
    )
    if len(unique_canon) > np.iinfo(np.uint16).max:
        return None
    case_orbit_ranks = case_orbit_ranks_i.astype(np.uint16)

    case_counts = np.array(
        [
            _compact_arithmetic_case_value_count(
                case_axis_sign[cid], case_axis_group[cid], table.quad_order
            )
            for cid in unique_canon.tolist()
        ],
        dtype=np.int64,
    )
    offsets_i64 = np.zeros(len(unique_canon) + 1, dtype=np.int64)
    offsets_i64[1:] = np.cumsum(case_counts, dtype=np.int64)
    if offsets_i64[-1] > np.iinfo(np.int32).max:
        return None

    return {
        "canonical_case_ids": unique_canon.astype(np.int32),
        "case_orbit_ranks": case_orbit_ranks,
        "case_axis_perm": case_axis_perm,
        "case_axis_sign": case_axis_sign,
        "case_axis_group": case_axis_group,
        "case_value_offsets": offsets_i64.astype(np.int32),
        "case_value_offsets_i64": offsets_i64,
        "axis_sign_power": axis_sign_power,
        "axis_direction_signs": axis_direction_signs,
        "direction_sign_axis": int(direction_sign_axis),
        "n_compact_entries": int(offsets_i64[-1]),
    }


def enumerate_scalar_arithmetic_representatives(table, metadata) -> np.ndarray:
    """List the full-table entry id of each compact arithmetic representative.

    The result is indexed by compact entry id, so ``entry_ids[i]`` is the
    ``case_id * n_pairs + source_mode_id * n_q_points + target_point_id``
    address that compact slot ``i`` stands for: canonical cases in the
    metadata's order, within a case the product over the axis groups (the
    last group fastest) of each group's sorted per-axis codes ``s q + t`` in
    lexicographic order.  Built case by case with array operations, so memory
    is the output and one case's temporaries.
    """
    q = int(table.quad_order)
    q2 = q * q
    folded = (q2 + 1) // 2
    dim = int(table.dim)
    weights = np.array([q ** (dim - 1 - i) for i in range(dim)], dtype=np.int64)
    canon_ids = np.asarray(metadata["canonical_case_ids"], dtype=np.int32)
    case_sign = np.asarray(metadata["case_axis_sign"], dtype=np.int8)
    case_grp = np.asarray(metadata["case_axis_group"], dtype=np.uint8)
    offsets = np.asarray(metadata["case_value_offsets_i64"], dtype=np.int64)

    entry_ids = np.empty(int(metadata["n_compact_entries"]), dtype=np.int64)
    for rank, cid_raw in enumerate(canon_ids.tolist()):
        cid = int(cid_raw)
        c_grp, c_sgn = case_grp[cid], case_sign[cid]
        groups = []
        for gid in range(int(np.max(c_grp)) + 1):
            axes = np.flatnonzero(c_grp == gid).astype(int).tolist()
            alpha = folded if np.any(c_sgn[axes] == 0) else q2
            groups.append((axes, alpha))
        start = int(offsets[rank])
        vals = _grouped_case_entry_ids(
            cid, q, int(table.n_q_points), int(table.n_pairs), weights, groups
        )
        entry_ids[start : start + vals.size] = vals
    return entry_ids


def evaluate_case_compact_arithmetic_entries(
    case_id: int,
    *,
    s_raw: np.ndarray,
    t_raw: np.ndarray,
    case_orbit_ranks: np.ndarray,
    case_value_offsets: np.ndarray,
    case_axis_perm: np.ndarray,
    case_axis_sign: np.ndarray,
    case_axis_group: np.ndarray,
    axis_sign_power: np.ndarray,
    axis_direction_signs: np.ndarray,
    direction_sign_axis: int,
    q_order: int,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized compact arithmetic ORBIT mapping for the pairs of *case_id*.

    *s_raw* holds the source-mode digits as ``(n_s, 1, dim)`` and *t_raw* the
    target-point digits as ``(1, n_t, dim)``: every mode and point gives the
    whole ``(n_q, n_q)`` block, and a slice of the source modes gives a
    window of its rows.  Returns ``(entry_ids, entry_signs)`` of shape
    ``(n_s, n_t)`` with dtypes ``int64`` and ``int8``, matching
    ``_evaluate_compact_arithmetic_orbit_entry`` element-for-element.
    """
    shape = (int(s_raw.shape[0]), int(t_raw.shape[1]))
    perm, sgn, grp = (
        case_axis_perm[case_id],
        case_axis_sign[case_id],
        case_axis_group[case_id],
    )
    pair_count = q_order * q_order
    folded = (pair_count + 1) // 2

    pair_codes: list[np.ndarray] = []
    entry_sign = np.ones(shape, dtype=np.int8)
    for out_ax in range(dim):
        in_ax = int(perm[out_ax])
        ax_sgn = int(sgn[out_ax])
        sa = np.broadcast_to(s_raw[:, :, in_ax], shape)
        ta = np.broadcast_to(t_raw[:, :, in_ax], shape)
        if ax_sgn < 0:
            sa, ta = (q_order - 1) - sa, (q_order - 1) - ta
            applied: np.int8 | np.ndarray = np.int8(-1)
        elif ax_sgn == 0:
            sf, tf = (q_order - 1) - sa, (q_order - 1) - ta
            flip = (sf < sa) | ((sf == sa) & (tf < ta))
            sa, ta = np.where(flip, sf, sa), np.where(flip, tf, ta)
            applied = np.where(flip, np.int8(-1), np.int8(1))
        else:
            applied = np.int8(1)
        if int(axis_sign_power[in_ax]):
            entry_sign = (entry_sign * applied).astype(np.int8, copy=False)
        if direction_sign_axis == out_ax:
            factor = int(axis_direction_signs[in_ax]) * int(
                axis_direction_signs[out_ax]
            )
            entry_sign = (entry_sign * applied * np.int8(factor)).astype(
                np.int8, copy=False
            )
        pair_codes.append((sa * q_order + ta).astype(np.int64))

    compact_rank = np.zeros(shape, dtype=np.int64)
    for g_id in range(int(np.max(grp)) + 1):
        g_axes = [ax for ax in range(dim) if int(grp[ax]) == g_id]
        if not g_axes:
            continue
        alpha = folded if any(int(sgn[ax]) == 0 for ax in g_axes) else pair_count
        k = len(g_axes)
        if k == 1:
            g_cnt, g_rank = alpha, pair_codes[g_axes[0]]
        elif k == 2:
            p0, p1 = pair_codes[g_axes[0]], pair_codes[g_axes[1]]
            lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
            g_cnt = (alpha * (alpha + 1)) // 2
            g_rank = g_cnt - ((alpha - lo) * (alpha - lo + 1)) // 2 + (hi - lo)
        elif k == 3:
            p0, p1, p2 = (
                pair_codes[g_axes[0]],
                pair_codes[g_axes[1]],
                pair_codes[g_axes[2]],
            )
            lo = np.minimum(np.minimum(p0, p1), p2)
            hi = np.maximum(np.maximum(p0, p1), p2)
            mid = p0 + p1 + p2 - lo - hi
            g_cnt = (alpha * (alpha + 1) * (alpha + 2)) // 6
            g_rank = (
                g_cnt
                - ((alpha - lo) * (alpha - lo + 1) * (alpha - lo + 2)) // 6
                + ((alpha - lo) * (alpha - lo + 1)) // 2
                - ((alpha - mid) * (alpha - mid + 1)) // 2
                + (hi - mid)
            )
        else:
            raise NotImplementedError("arithmetic ORBIT supports dim 2 or 3")
        compact_rank = compact_rank * g_cnt + g_rank

    return int(
        case_value_offsets[int(case_orbit_ranks[case_id])]
    ) + compact_rank, entry_sign


# }}}


# {{{ Arithmetic ORBIT table reconstruction


_ARITHMETIC_RECONSTRUCTION_KINDS = {
    "scalar-arithmetic-orbit",
    "signed-arithmetic-orbit",
}

#: Table entries a List 1 payload visits at once while it lays out, packs and
#: unpacks a symmetry-reduced table: a window of whole source-mode rows of
#: one case (at least one row).
ORBIT_BLOCK_WINDOW_ENTRIES = 1 << 20


def _window_rows(n_q: int, window: int) -> int:
    """Source-mode rows per window of at most *window* entries (at least one)."""
    return max(1, int(window) // max(1, int(n_q)))


def _distinct_count(
    ids: np.ndarray, *, chunk: int = ORBIT_BLOCK_WINDOW_ENTRIES
) -> int:
    """``len(np.unique(ids))``, holding at most one sorted copy of *ids*."""
    ids = np.asarray(ids).ravel()
    n = int(ids.size)
    if n <= 1:
        return n
    step = max(1, int(chunk))
    bounds = [(start, min(n, start + step)) for start in range(1, n, step)]
    if all(np.all(ids[a:b] > ids[a - 1 : b - 1]) for a, b in bounds):
        return n
    ordered = np.sort(ids)
    return 1 + sum(
        int(np.count_nonzero(ordered[a:b] != ordered[a - 1 : b - 1]))
        for a, b in bounds
    )


def _representative_reader(table, table_entry_ids, table_entry_scales):
    """``read(case_id, s0, s1) -> (rep, sign)`` over source rows ``s0:s1``
    of a case.
    """
    n_pairs, n_q = int(table.n_pairs), int(table.n_q_points)
    if table_entry_ids is not None:
        rep_ids = np.asarray(
            table._get_orbit_canonical_info()["entry_ids"], dtype=np.int64
        )
        positions = np.asarray(table_entry_ids, dtype=np.int32)
        scales = np.real(np.asarray(table_entry_scales)).astype(np.int8)
        return lambda cid, s0, s1: (
            rep_ids[positions[cid * n_pairs + s0 * n_q : cid * n_pairs + s1 * n_q]],
            scales[cid * n_pairs + s0 * n_q : cid * n_pairs + s1 * n_q],
        )

    structure = (
        table._get_orbit_structure()
        if hasattr(table, "_get_orbit_structure")
        else None
    )
    if structure is not None:
        return lambda cid, s0, s1: _fold_case_rows(structure, cid, s0, s1)

    info = table._get_orbit_canonical_info()
    c_ids = np.asarray(info["canonical_entry_ids"], dtype=np.int64)
    c_sgn = np.real(np.asarray(info["canonical_scales"])).astype(np.int8)
    return lambda cid, s0, s1: (
        c_ids[cid * n_pairs + s0 * n_q : cid * n_pairs + s1 * n_q],
        c_sgn[cid * n_pairs + s0 * n_q : cid * n_pairs + s1 * n_q],
    )


def _odd_stabilizer_mask(case_id, source_ids, target_ids, reconstruction_maps):
    """Whether an odd-character transform fixes each entry ``(case_id, s, t)``."""
    tcm = np.asarray(reconstruction_maps["transform_case_map"])
    tqm = np.asarray(reconstruction_maps["transform_qpoint_map"])
    ts = np.asarray(reconstruction_maps["transform_signs"])
    candidates = np.flatnonzero((ts < 0) & (tcm[:, int(case_id)] == int(case_id)))
    if candidates.size == 0:
        return np.zeros(len(source_ids), dtype=bool)
    qmaps = tqm[candidates]
    return np.any(
        (qmaps[:, source_ids] == source_ids[None, :])
        & (qmaps[:, target_ids] == target_ids[None, :]),
        axis=0,
    )


def _pack_arithmetic_reconstruction_dict(
    *,
    kind: str,
    meta: dict[str, Any],
    layout_entry_ids: np.ndarray,
    layout_entry_scales: np.ndarray,
    n_pairs: int,
    representative_entry_count: int,
    sign_convention_conflict_count: int,
) -> dict[str, Any]:
    """Assemble the standardized arithmetic ORBIT reconstruction payload dict."""
    case_orbit_ranks = np.asarray(meta["case_orbit_ranks"], dtype=np.uint16)
    case_axis_perm = np.asarray(meta["case_axis_perm"], dtype=np.uint8)
    case_axis_sign = np.asarray(meta["case_axis_sign"], dtype=np.int8)
    case_axis_group = np.asarray(meta["case_axis_group"], dtype=np.uint8)
    axis_sign_power = np.asarray(meta["axis_sign_power"], dtype=np.uint8)
    case_value_offsets = np.asarray(meta["case_value_offsets"], dtype=np.int32)
    axis_direction_signs = np.asarray(meta["axis_direction_signs"], dtype=np.int8)
    direction_sign_axis = int(meta["direction_sign_axis"])

    meta_arrays = (
        case_orbit_ranks,
        case_axis_perm,
        case_axis_sign,
        case_axis_group,
        axis_sign_power,
        case_value_offsets,
    )
    if direction_sign_axis >= 0:
        meta_arrays += (axis_direction_signs,)

    n_case_orbits = int(case_value_offsets.size - 1)
    unused = int(np.count_nonzero(layout_entry_ids < 0))
    used_ids = (
        layout_entry_ids[layout_entry_ids >= 0] if unused else layout_entry_ids
    )
    distinct = _distinct_count(used_ids)

    return {
        "kind": kind,
        "case_orbit_ranks": case_orbit_ranks,
        "case_axis_perm": case_axis_perm,
        "case_axis_sign": case_axis_sign,
        "case_axis_group": case_axis_group,
        "case_value_offsets": case_value_offsets,
        "axis_sign_power": axis_sign_power,
        "axis_direction_signs": axis_direction_signs,
        "direction_sign_axis": direction_sign_axis,
        "layout_entry_ids": layout_entry_ids,
        "layout_entry_scales": layout_entry_scales,
        "n_case_orbits": n_case_orbits,
        "metadata_bytes": int(sum(arr.nbytes for arr in meta_arrays)),
        "dense_arithmetic_layout_entry_count": int(n_case_orbits * n_pairs),
        "compact_value_entry_count": len(layout_entry_ids),
        "representative_entry_count": int(representative_entry_count),
        "distinct_layout_entry_count": distinct,
        "duplicate_layout_entry_count": int(len(used_ids) - distinct),
        "unused_layout_entry_count": unused,
        "sign_convention_conflict_count": int(sign_convention_conflict_count),
    }


def _build_arithmetic_orbit_reconstruction(
    table,
    table_entry_ids=None,
    table_entry_scales=None,
    *,
    window: int = ORBIT_BLOCK_WINDOW_ENTRIES,
):
    """The compact arithmetic layout of a symmetry-reduced *table*, or ``None``."""
    if (
        not hasattr(table, "_get_orbit_reconstruction_maps")
        or not bool(getattr(table, "table_data_is_symmetry_reduced", False))
        or table.dim not in (2, 3)
        or table.n_q_points > np.iinfo(np.uint16).max
    ):
        return None
    rmaps = table._get_orbit_reconstruction_maps()
    sym = _kernel_axis_preserving_arithmetic_symmetry(table, rmaps)
    if sym is None:
        return None
    meta = build_arithmetic_case_metadata(table, sym)
    if meta is None:
        return None

    n_compact = meta["n_compact_entries"]
    layout_ids = np.full(n_compact, -1, dtype=np.int64)
    layout_scales = np.ones(n_compact, dtype=np.int8)
    conflicts = 0
    read = _representative_reader(table, table_entry_ids, table_entry_scales)
    rep_count = (
        len(table._get_invariant_entry_ids())
        if table_entry_ids is None and hasattr(table, "_get_invariant_entry_ids")
        else len(table._get_orbit_canonical_info()["entry_ids"])
    )

    q, dim, n_q = int(table.quad_order), int(table.dim), int(table.n_q_points)
    axes_raw = _decode_mode_axes_cached(n_q, q, dim)
    t_raw = axes_raw[None, :, :]
    step = _window_rows(n_q, window)

    for cid in range(int(table.n_cases)):
        for s0 in range(0, n_q, step):
            s1 = min(n_q, s0 + step)
            rows_2d, signs_2d = evaluate_case_compact_arithmetic_entries(
                cid,
                s_raw=axes_raw[s0:s1, None, :],
                t_raw=t_raw,
                case_orbit_ranks=meta["case_orbit_ranks"],
                case_value_offsets=meta["case_value_offsets"],
                case_axis_perm=meta["case_axis_perm"],
                case_axis_sign=meta["case_axis_sign"],
                case_axis_group=meta["case_axis_group"],
                axis_sign_power=meta["axis_sign_power"],
                axis_direction_signs=meta["axis_direction_signs"],
                direction_sign_axis=int(meta["direction_sign_axis"]),
                q_order=q,
                dim=dim,
            )
            rows = rows_2d.ravel()
            rep_ids, rep_signs = read(cid, s0, s1)
            lscales = (rep_signs * signs_2d.ravel()).astype(np.int8, copy=False)

            if np.any(layout_ids[rows] < 0):
                uniq_r, first_idx = np.unique(rows, return_index=True)
                new_m = layout_ids[uniq_r] < 0
                layout_ids[uniq_r[new_m]] = rep_ids[first_idx[new_m]]
                layout_scales[uniq_r[new_m]] = lscales[first_idx[new_m]]

            if np.any(layout_ids[rows] != rep_ids):
                raise RuntimeError("arithmetic ORBIT row layout is inconsistent")

            mismatch = np.flatnonzero(layout_scales[rows] != lscales)
            if mismatch.size > 0:
                pair_ids = mismatch + s0 * n_q
                if not np.all(
                    _odd_stabilizer_mask(cid, pair_ids // n_q, pair_ids % n_q, rmaps)
                ):
                    raise RuntimeError(
                        "arithmetic ORBIT row sign layout is inconsistent"
                    )
                conflicts += int(mismatch.size)

    kind = (
        "signed-arithmetic-orbit"
        if np.any(meta["axis_sign_power"]) or int(meta["direction_sign_axis"]) >= 0
        else "scalar-arithmetic-orbit"
    )
    return _pack_arithmetic_reconstruction_dict(
        kind=kind,
        meta=meta,
        layout_entry_ids=layout_ids,
        layout_entry_scales=layout_scales,
        n_pairs=int(table.n_pairs),
        representative_entry_count=rep_count,
        sign_convention_conflict_count=conflicts,
    )


_build_scalar_arithmetic_orbit_reconstruction = (
    _build_arithmetic_orbit_reconstruction
)


def _build_fast_scalar_arithmetic_orbit_reconstruction(table):
    """The compact layout of a scalar-symmetric reduced *table*, or ``None``."""
    if not bool(getattr(table, "table_data_is_symmetry_reduced", False)):
        return None
    if hasattr(table, "_get_scalar_arithmetic_entry_ids"):
        scalar = table._get_scalar_arithmetic_entry_ids()
        if scalar is None:
            return None
        entry_ids, meta = scalar
    elif hasattr(table, "_get_scalar_arithmetic_invariant_entry_info"):
        info = table._get_scalar_arithmetic_invariant_entry_info()
        if info is None or info.get("arithmetic_metadata") is None:
            return None
        entry_ids, meta = info["entry_ids"], info["arithmetic_metadata"]
    else:
        return None

    layout_ids = np.asarray(entry_ids, dtype=np.int64)
    return _pack_arithmetic_reconstruction_dict(
        kind="scalar-arithmetic-orbit",
        meta=meta,
        layout_entry_ids=layout_ids,
        layout_entry_scales=np.ones(len(layout_ids), dtype=np.int8),
        n_pairs=int(table.n_pairs),
        representative_entry_count=len(layout_ids),
        sign_convention_conflict_count=0,
    )


# }}}
