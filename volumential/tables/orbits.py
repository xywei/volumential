# SPDX-License-Identifier: MIT
"""List 1 interaction gallery enumeration and arithmetic ORBIT addressing.

Combines the geometric List 1 interaction gallery, closed-form arithmetic ORBIT
index/sign helpers, and the reduced-table arithmetic orbit reconstruction
builders consumed by near-field table marshalling and List 1 evaluators.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from typing import Any, NamedTuple

import numpy as np


# {{{ List 1 geometric gallery


class TreeBox:
    """A minimalistic tree box used only to enumerate the gallery.

    Courtesy of: Andreas Klockner
    """

    def __init__(
        self, center: np.ndarray, radius: int, child_nlevels: int
    ) -> None:
        self.center = center
        self.radius = radius
        self.children: list[TreeBox] = []
        if child_nlevels:
            child_radius = radius // 2
            assert child_radius
            dim = len(center)
            for i in range(1 << dim):
                child_center = center.copy()
                for d in range(dim):
                    child_center[d] += (2 * int(bool(i & (1 << d))) - 1) * child_radius
                self.children.append(TreeBox(child_center, child_radius, child_nlevels - 1))

    def draw(self) -> None:
        """Draw the box outline with :mod:`matplotlib` (2D boxes only)."""
        lx, ly = self.center - self.radius * 0.95
        hx, hy = self.center + self.radius * 0.95
        import matplotlib.pyplot as plt

        plt.plot([lx, lx, hx, hx, lx], [ly, hy, hy, ly, ly])


def build_tree(dimensions: int) -> TreeBox:
    """Build the four-level reference tree the gallery is enumerated on.

    Four levels deep means box centers land on a ``2**4 x 2**4`` integer grid.

    Courtesy of: Andreas Klockner
    """
    nlevels = 4
    root_radius = 1 << (nlevels - 1)
    return TreeBox(
        center=np.full(dimensions, root_radius, dtype=np.int64),
        radius=root_radius,
        child_nlevels=nlevels - 1,
    )


def generate_boxes_on_level(box: TreeBox, ilevel: int) -> Iterator[TreeBox]:
    """Yield the descendants of *box* that sit *ilevel* levels below it.

    Courtesy of: Andreas Klockner
    """
    if ilevel:
        for child in box.children:
            yield from generate_boxes_on_level(child, ilevel - 1)
    else:
        yield box


def generate_boxes(box: TreeBox) -> Iterator[TreeBox]:
    """Yield *box* and all of its descendants.

    Courtesy of: Andreas Klockner
    """
    yield box
    for child in box.children:
        yield from generate_boxes(child)


def linf_dist(box1: TreeBox, box2: TreeBox) -> float:
    """Return the :math:`\\ell^\\infty` gap between two boxes (0 if adjacent).

    Courtesy of: Andreas Klockner
    """
    return np.max(np.abs(box1.center - box2.center) - (box1.radius + box2.radius))


def generate_interactions(dimensions: int) -> list[tuple[TreeBox, TreeBox]]:
    """Return every (target box, source box) pair that touches, in *dimensions*.

    Target boxes are taken from level 2 of the reference tree and kept away
    from the domain boundary, so that their neighborhoods are complete. Source
    boxes are drawn from all levels, which is what makes the gallery cover
    mixed-level interactions.

    Courtesy of: Andreas Klockner
    """
    root = build_tree(dimensions)
    min_cutoff = root.radius >> 2
    max_cutoff = 2 * root.radius - min_cutoff
    target_boxes = [
        b
        for b in generate_boxes_on_level(root, 2)
        if int(np.min(b.center)) > min_cutoff and int(np.max(b.center)) < max_cutoff
    ]
    source_boxes = list(generate_boxes(root))
    if not target_boxes or not source_boxes:
        return []
    t_c = np.stack([b.center for b in target_boxes])
    s_c = np.stack([b.center for b in source_boxes])
    t_r = np.array([b.radius for b in target_boxes], dtype=np.int64)
    s_r = np.array([b.radius for b in source_boxes], dtype=np.int64)
    gap = np.max(
        np.abs(t_c[:, None, :] - s_c[None, :, :]) - (t_r[:, None, None] + s_r[None, :, None]),
        axis=2,
    )
    ti, si = np.nonzero(gap == 0)
    return [(target_boxes[i], source_boxes[j]) for i, j in zip(ti.tolist(), si.tolist(), strict=True)]


def postprocess_interactions(
    near_neighbor_interactions: Sequence[tuple[TreeBox, TreeBox]],
) -> list[tuple[int, ...]]:
    """Reduce touching box pairs to the sorted set of distinct case vectors."""
    unique_vecs = {tuple((t.center - s.center).tolist()) for t, s in near_neighbor_interactions}
    tb0, _ = near_neighbor_interactions[0]
    unique_vecs.add((0,) * len(tb0.center))
    return sorted(unique_vecs)


class List1Gallery(NamedTuple):
    """The list 1 gallery for one dimension."""

    #: Sorted list of distinct case vectors, each a tuple of integers in units
    #: of a quarter of the target box width.
    vec_list: list[tuple[int, ...]]
    #: Maps a case vector to its index into :attr:`case_indices`.
    case_encode: Callable[[Sequence[int]], int]
    #: Lookup table from encoded case vector to case id, ``-1`` where no case
    #: vector maps to that slot.
    case_indices: np.ndarray


def _make_case_encoder(base: int, shift: int) -> Callable[[Sequence[int]], int]:
    """Build a base-*base* case-vector encoder carrying ``_base``/``_shift``."""

    def case_encode(case_vec: Sequence[int]) -> int:
        table_id = 0
        for comp in case_vec:
            table_id = table_id * base + (int(comp) + shift)
        return int(table_id)

    case_encode._base = int(base)  # type: ignore[attr-defined]
    case_encode._shift = int(shift)  # type: ignore[attr-defined]
    return case_encode


def _encode_case_vecs(table: Any, vecs: np.ndarray) -> np.ndarray:
    """Vectorized encoding of ``(N, dim)`` case vectors via *table*'s encoder."""
    enc = table.case_encode
    base = getattr(enc, "_base", None)
    shift = getattr(enc, "_shift", None)
    if base is not None and shift is not None:
        dim = vecs.shape[1]
        weights = np.array([base ** (dim - 1 - i) for i in range(dim)], dtype=np.int64)
        return (vecs.astype(np.int64, copy=False) + shift) @ weights
    return np.array([enc(v.tolist()) for v in vecs], dtype=np.int64)


@lru_cache(maxsize=8)
def _cached_list1_gallery(
    dim: int,
) -> tuple[tuple[tuple[int, ...], ...], Callable[[Sequence[int]], int], np.ndarray]:
    vec_tuple = tuple(postprocess_interactions(generate_interactions(dim)))
    comps = [c for v in vec_tuple for c in v]
    cmin, cmax = min(comps), max(comps)
    base = cmax - cmin + 1
    shift = -cmin
    case_encode = _make_case_encoder(base, shift)
    case_indices = -np.ones(base**dim, dtype=int)
    for case_id, vec in enumerate(vec_tuple):
        case_indices[case_encode(vec)] = case_id
    case_indices.setflags(write=False)
    return vec_tuple, case_encode, case_indices


def generate_list1_gallery(dim: int) -> List1Gallery:
    """Generate a *list1* that serves as the gallery for all possible *list1*
    interactions with given dimension and order.

    The returned value is a :class:`List1Gallery`, which unpacks as the
    ``(vec_list, case_encode, case_indices)`` triple it has always been.
    """
    vec_tuple, case_encode, case_indices = _cached_list1_gallery(int(dim))
    return List1Gallery(list(vec_tuple), case_encode, case_indices.copy())


# }}}


# {{{ Arithmetic ORBIT addressing


def _encode_mode_axes(axes: Sequence[int], q_order: int) -> int:
    """Pack per-axis mode indices into a single base-*q_order* mode id."""
    result = 0
    for val in axes:
        result = result * int(q_order) + int(val)
    return int(result)


def _decode_mode_axes(mode_id: int, q_order: int, dim: int) -> list[int]:
    """Unpack a base-*q_order* mode id into its *dim* per-axis indices."""
    axes = [0] * int(dim)
    rem = int(mode_id)
    for ax in range(int(dim) - 1, -1, -1):
        axes[ax] = rem % int(q_order)
        rem //= int(q_order)
    return axes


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
                raise ValueError("directional arithmetic groups cannot mix active axes")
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
            out_axes, sorted(out_axes, key=lambda ax: (-abs(cvec[ax]), ax)), strict=True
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
            if has_dir:
                if not np.allclose(src_dir, direction_vector):
                    return None
            else:
                active = tuple(
                    int(ax)
                    for ax in np.flatnonzero(np.abs(src_dir) > 100 * np.finfo(np.float64).eps)
                )
                if not active:
                    return None
                direction_signs[list(active)] = np.sign(src_dir[list(active)]).astype(np.int8)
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

    unique_gids = [int(g) for g in sorted(np.unique(direction_abs_group)) if g >= 0] + [-1]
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
        "direction_sign_axis": int(direction_sign_axis if direction_sign_power else -1),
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
    sign_pow = np.zeros(dim, dtype=np.uint8) if axis_sign_power is None else axis_sign_power
    dir_sgn = np.zeros(dim, dtype=np.int8) if axis_direction_signs is None else axis_direction_signs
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
        case_id, source_mode_id, target_point_id,
        case_axis_perm=case_axis_perm, case_axis_sign=case_axis_sign,
        case_axis_group=case_axis_group, axis_sign_power=axis_sign_power,
        axis_direction_signs=axis_direction_signs,
        direction_sign_axis=direction_sign_axis, q_order=q_order, dim=dim,
    )
    if int(dim) not in (2, 3):
        raise NotImplementedError("scalar arithmetic ORBIT supports dim 2 or 3")
    network = ((0, 1),) if int(dim) == 2 else ((0, 1), (1, 2), (0, 1), (0, 2))
    for i, j in network:
        if groups[i] == groups[j] and (s_axes[j], t_axes[j]) < (s_axes[i], t_axes[i]):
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
    s_raw = np.asarray(_decode_mode_axes(source_mode_id, q_order, dim_i), dtype=np.int32).reshape(1, 1, dim_i)
    t_raw = np.asarray(_decode_mode_axes(target_point_id, q_order, dim_i), dtype=np.int32).reshape(1, 1, dim_i)
    ids, signs = evaluate_case_compact_arithmetic_entries(
        int(case_id),
        s_raw=s_raw,
        t_raw=t_raw,
        case_orbit_ranks=np.asarray(case_orbit_ranks),
        case_value_offsets=np.asarray(case_value_offsets),
        case_axis_perm=np.asarray(case_axis_perm),
        case_axis_sign=np.asarray(case_axis_sign),
        case_axis_group=np.asarray(case_axis_group),
        axis_sign_power=np.zeros(dim_i, dtype=np.uint8) if axis_sign_power is None else np.asarray(axis_sign_power),
        axis_direction_signs=np.zeros(dim_i, dtype=np.int8) if axis_direction_signs is None else np.asarray(axis_direction_signs),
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
        axis_sign_power = np.asarray(arithmetic_symmetry["axis_sign_power"], dtype=np.uint8)
        axis_direction_signs = np.asarray(arithmetic_symmetry["axis_direction_signs"], dtype=np.int8)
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

    canonical_case_ids = table.case_indices[_encode_case_vecs(table, canonical_vecs)].astype(np.int32)
    unique_canon, case_orbit_ranks_i = np.unique(canonical_case_ids, return_inverse=True)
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


def _grouped_case_entry_ids(
    case_id: int,
    q_order: int,
    n_q: int,
    n_pairs: int,
    weights: np.ndarray,
    groups: Sequence[tuple[list[int], int]],
) -> np.ndarray:
    """Compute flat full-table entry ids for one canonical case via 1D group sums."""
    contribs = []
    for axes, alpha in groups:
        tup = _multisets(alpha, len(axes))
        w = weights[axes]
        contribs.append(((tup // q_order) @ w) * np.int64(n_q) + ((tup % q_order) @ w))
    base = np.int64(case_id) * np.int64(n_pairs)
    c0 = contribs[0] + base
    if len(contribs) == 1:
        return c0
    if len(contribs) == 2:
        return np.add.outer(c0, contribs[1]).ravel()
    if len(contribs) == 3:
        c01 = np.add.outer(c0, contribs[1])
        return (c01[:, :, None] + contribs[2][None, None, :]).ravel()
    out = c0
    for c in contribs[1:]:
        out = out[..., None] + c
    return out.ravel()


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


@lru_cache(maxsize=32)
def _decode_mode_axes_cached(n_q: int, q_order: int, dim: int) -> np.ndarray:
    axes = np.empty((n_q, dim), dtype=np.int32)
    rem = np.arange(n_q, dtype=np.int64)
    for ax in range(dim - 1, -1, -1):
        axes[:, ax] = rem % q_order
        rem //= q_order
    axes.setflags(write=False)
    return axes


def decode_mode_axes_all(n_q: int, q_order: int, dim: int) -> np.ndarray:
    """Decode every mode id ``0..n_q-1`` into a ``(n_q, dim)`` int32 axis grid."""
    return _decode_mode_axes_cached(int(n_q), int(q_order), int(dim)).copy()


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
    perm, sgn, grp = case_axis_perm[case_id], case_axis_sign[case_id], case_axis_group[case_id]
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
            factor = int(axis_direction_signs[in_ax]) * int(axis_direction_signs[out_ax])
            entry_sign = (entry_sign * applied * np.int8(factor)).astype(np.int8, copy=False)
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
            p0, p1, p2 = pair_codes[g_axes[0]], pair_codes[g_axes[1]], pair_codes[g_axes[2]]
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

    return int(case_value_offsets[int(case_orbit_ranks[case_id])]) + compact_rank, entry_sign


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


def _distinct_count(ids: np.ndarray, *, chunk: int = ORBIT_BLOCK_WINDOW_ENTRIES) -> int:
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
        int(np.count_nonzero(ordered[a:b] != ordered[a - 1 : b - 1])) for a, b in bounds
    )


def _representative_reader(table, table_entry_ids, table_entry_scales):
    """``read(case_id, s0, s1) -> (rep, sign)`` over source rows ``s0:s1`` of a case."""
    n_pairs, n_q = int(table.n_pairs), int(table.n_q_points)
    if table_entry_ids is not None:
        rep_ids = np.asarray(table._get_orbit_canonical_info()["entry_ids"], dtype=np.int64)
        positions = np.asarray(table_entry_ids, dtype=np.int32)
        scales = np.real(np.asarray(table_entry_scales)).astype(np.int8)
        return lambda cid, s0, s1: (
            rep_ids[positions[cid * n_pairs + s0 * n_q : cid * n_pairs + s1 * n_q]],
            scales[cid * n_pairs + s0 * n_q : cid * n_pairs + s1 * n_q],
        )

    structure = table._get_orbit_structure() if hasattr(table, "_get_orbit_structure") else None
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
        case_orbit_ranks, case_axis_perm, case_axis_sign,
        case_axis_group, axis_sign_power, case_value_offsets,
    )
    if direction_sign_axis >= 0:
        meta_arrays += (axis_direction_signs,)

    n_case_orbits = int(case_value_offsets.size - 1)
    unused = int(np.count_nonzero(layout_entry_ids < 0))
    used_ids = layout_entry_ids[layout_entry_ids >= 0] if unused else layout_entry_ids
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
                if not np.all(_odd_stabilizer_mask(cid, pair_ids // n_q, pair_ids % n_q, rmaps)):
                    raise RuntimeError("arithmetic ORBIT row sign layout is inconsistent")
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


_build_scalar_arithmetic_orbit_reconstruction = _build_arithmetic_orbit_reconstruction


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


# {{{ Signed arithmetic orbits


#: Entries processed at once by the chunked fold and unfold.
ORBIT_CHUNK_ENTRIES = 1 << 20


@dataclass(frozen=True)
class OrbitStructure:
    """The symmetry group of a table's entries, reduced to per-case data.

    A group element ``g = (sigma, pi)`` reflects input axis ``j`` when
    ``sigma[j] = -1`` and moves input axis ``pi[i]`` to output axis ``i``:
    a mode digit becomes ``(g a)[i] = phi(sigma[pi[i]], a[pi[i]])`` with
    ``phi(-1, x) = q - 1 - x``, and a case vector ``(g c)[i] = sigma[pi[i]]
    c[pi[i]]``.  The same element acts on the source mode and the target
    point of an entry, and the table value changes by the kernel's
    character ``chi(g)`` (``+1`` or ``-1``).  The stored representative of
    an entry is the image with the smallest case id and, among the elements
    that reach that case, the smallest pair id; its sign is the character
    of the first such element in the enumeration order of the generic
    canonicalization, ``NearFieldInteractionTable._get_orbit_canonical_info``
    (the identity first on an entry that is its own representative).

    Two engines evaluate that map without any array over the whole table.
    The ``"product"`` engine serves groups that are a product of all
    reflections with the permutations fixing a set of axes, with a
    character that is a product of reflections: there the representative
    is a closed form (fold the reflection-symmetric axes to their smaller
    orientation, sort the per-axis codes within groups of equal case
    value) and so is its sign.  The ``"coset"`` engine serves every other
    closed group by visiting, per case, the few elements that reach the
    canonical case.  Build one with :func:`build_orbit_structure`.
    """

    #: Spatial dimension, 2 or 3.
    dim: int
    #: Gauss-Legendre nodes per axis.
    q_order: int
    #: Number of List 1 cases.
    n_cases: int
    #: ``"product"`` or ``"coset"``.
    engine: str
    #: Canonical case id of every case, shape ``(n_cases,)``.
    case_min: np.ndarray
    #: Reflections of every group element by input axis, shape ``(n_g + 1, dim)``;
    #: the last row is the identity.
    transform_signs: np.ndarray
    #: Permutation of every group element, shape ``(n_g + 1, dim)``.
    transform_perms: np.ndarray
    #: Character of every group element, shape ``(n_g + 1,)``.
    transform_characters: np.ndarray
    #: Offsets of each case's visiting list in :attr:`coset_transforms`.
    coset_offsets: np.ndarray
    #: Per case, the elements that map the case to its canonical case, in the
    #: order the generic canonicalization visits them (the identity first on a
    #: canonical case).
    coset_transforms: np.ndarray
    #: The input axis that feeds each output axis, per case (product engine).
    case_source_axis: np.ndarray
    #: ``+1`` keep, ``-1`` reflect, ``0`` fold each output axis (product engine).
    case_orientation: np.ndarray
    #: The group label of each output axis, axes sorted together (product engine).
    case_group: np.ndarray
    #: Per case and axis (product engine), the sign factor of an odd axis whose
    #: case component is nonzero, ``0`` for an odd axis whose sign depends on
    #: the digits, ``+1`` for an even axis.
    case_axis_tau: np.ndarray

    @property
    def n_q_points(self) -> int:
        """Modes (and target points) per box, ``q_order**dim``."""
        return int(self.q_order) ** int(self.dim)

    @property
    def n_pairs(self) -> int:
        """(source mode, target point) pairs per case."""
        return self.n_q_points**2


def _signed_perm_composition_indices(
    signs: np.ndarray, perms: np.ndarray
) -> np.ndarray:
    """Return ``(n_g, n_g)`` table of composition indices ``k`` for ``g o h``, or ``-1``."""
    n_g, dim = signs.shape
    p_weights = np.array([dim ** (dim - 1 - i) for i in range(dim)], dtype=np.int64)
    s_weights = np.array([1 << (dim - 1 - i) for i in range(dim)], dtype=np.int64)
    p_stride = dim**dim

    def _encode(s: np.ndarray, p: np.ndarray) -> np.ndarray:
        return (((s < 0).astype(np.int64) @ s_weights) * p_stride) + (p.astype(np.int64) @ p_weights)

    code_to_idx = np.full((1 << dim) * p_stride, -1, dtype=np.int32)
    code_to_idx[_encode(signs, perms)] = np.arange(n_g, dtype=np.int32)

    inv_perms = np.argsort(perms, axis=1)
    comp_p = np.take_along_axis(
        np.broadcast_to(perms[None, :, :], (n_g, n_g, dim)),
        perms[:, None, :],
        axis=2,
    )
    comp_s = (
        np.take_along_axis(
            np.broadcast_to(signs[:, None, :], (n_g, n_g, dim)),
            inv_perms[None, :, :],
            axis=2,
        )
        * signs[None, :, :]
    )
    return code_to_idx[_encode(comp_s, comp_p)]


def _transform_maps_are_closed(
    mode_maps: np.ndarray,
    case_maps: np.ndarray,
    *,
    signatures: Sequence[tuple[tuple[int, ...], tuple[int, ...]]] | None = None,
) -> bool:
    """Whether the transforms are closed under composition as maps."""
    if signatures is not None:
        n_g = len(signatures)
        if n_g == 0:
            return True
        dim = len(signatures[0][0])
        signs = np.array([s[0] for s in signatures], dtype=np.int8).reshape(n_g, dim)
        perms = np.array([s[1] for s in signatures], dtype=np.int8).reshape(n_g, dim)
        if np.all(_signed_perm_composition_indices(signs, perms) >= 0):
            return True

    m_arr = np.ascontiguousarray(mode_maps, dtype=np.int32)
    c_arr = np.ascontiguousarray(case_maps, dtype=np.int32)
    sigs = {(m_arr[i].tobytes(), c_arr[i].tobytes()) for i in range(len(m_arr))}
    for i in range(len(m_arr)):
        mi, ci = m_arr[i], c_arr[i]
        for j in range(len(m_arr)):
            if (mi[m_arr[j]].tobytes(), ci[c_arr[j]].tobytes()) not in sigs:
                return False
    return True


def _product_group_axes(
    signs: np.ndarray, perms: np.ndarray, characters: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """The fixed axes and odd axes of a product-type group, else ``None``."""
    n_g, dim = signs.shape
    fixed = np.all(perms == np.arange(dim)[None, :], axis=0)
    free = [ax for ax in range(dim) if not fixed[ax]]
    expected_size = (1 << dim) * math.factorial(len(free))
    if n_g != expected_size:
        return None
    char_of = {
        (tuple(int(v) for v in signs[g]), tuple(int(v) for v in perms[g])): int(characters[g])
        for g in range(n_g)
    }
    if len(char_of) != n_g:
        return None
    id_perm = tuple(range(dim))
    odd = np.array(
        [char_of.get((tuple(-1 if b == ax else 1 for b in range(dim)), id_perm), 0) < 0 for ax in range(dim)],
        dtype=bool,
    )
    if np.any(odd & ~fixed):
        return None
    for ax in range(dim):
        if (tuple(-1 if b == ax else 1 for b in range(dim)), id_perm) not in char_of:
            return None
    expected_chars = np.prod(np.where(odd[None, :], signs, 1), axis=1)
    if not np.array_equal(expected_chars, characters):
        return None
    return fixed, odd


def build_orbit_structure(table: Any) -> OrbitStructure | None:
    """Reduce *table*'s entry symmetry group to per-case data.

    The group is the one the generic canonicalization uses, from
    ``table._get_orbit_reconstruction_maps()``: its size is at most
    ``2**dim dim!`` and the data kept here is per case, so building it
    costs nothing near the table's size.

    :returns: an :class:`OrbitStructure`, or ``None`` when the table is not
        2D or 3D, when its transforms are not closed under composition (a
        nearly symmetric direction can admit such a set), or when their
        characters are not a homomorphism (a direction whose components are
        near the absolute tolerance of the table's symmetry test can give
        such characters); the generic canonicalization serves those tables,
        as it did before.
    :raises RuntimeError: if a transform's mode or case map is not the one
        its signature induces, which would make any closed form wrong.
    """
    dim = int(table.dim)
    if dim not in (2, 3):
        return None
    q = int(table.quad_order)
    n_cases = int(table.n_cases)
    rmaps = table._get_orbit_reconstruction_maps()
    mode_maps = np.asarray(rmaps["transform_qpoint_map"], dtype=np.int32)
    case_maps = np.asarray(rmaps["transform_case_map"], dtype=np.int64)
    characters = np.asarray(rmaps["transform_signs"], dtype=np.int8)
    signatures = rmaps["transform_signatures"]
    n_g = len(signatures)
    signs = np.array([sig[0] for sig in signatures], dtype=np.int8).reshape(n_g, dim)
    perms = np.array([sig[1] for sig in signatures], dtype=np.int8).reshape(n_g, dim)

    axes = _decode_mode_axes_cached(table.n_q_points, q, dim)
    axes_flip = (q - 1) - axes
    weights = np.array([q ** (dim - 1 - i) for i in range(dim)], dtype=np.int64)
    case_vecs = np.asarray(table.interaction_case_vecs, dtype=np.int64)
    enc = table.case_encode
    enc_base = getattr(enc, "_base", None)
    enc_shift = getattr(enc, "_shift", None)
    enc_weights = (
        np.array([enc_base ** (dim - 1 - i) for i in range(dim)], dtype=np.int64)
        if enc_base is not None and enc_shift is not None
        else None
    )
    ci = table.case_indices
    for g in range(n_g):
        p = perms[g]
        s_p = signs[g][p]
        src = axes[:, p].copy()
        neg = s_p < 0
        if np.any(neg):
            src[:, neg] = axes_flip[:, p[neg]]
        if not np.array_equal(src @ weights, mode_maps[g]):
            raise RuntimeError("orbit transform mode map disagrees with its signature")
        images = case_vecs[:, p] * s_p[None, :]
        encoded = (
            (images + enc_shift) @ enc_weights
            if enc_weights is not None
            else _encode_case_vecs(table, images)
        )
        if not np.array_equal(ci[encoded], case_maps[g]):
            raise RuntimeError("orbit transform case map disagrees with its signature")

    comp_idx = _signed_perm_composition_indices(signs, perms)
    signatures_closed = bool(np.all(comp_idx >= 0))
    if not signatures_closed and not _transform_maps_are_closed(mode_maps, case_maps):
        return None
    valid = comp_idx >= 0
    if np.any(characters[comp_idx[valid]] != (characters[:, None] * characters[None, :])[valid]):
        return None

    identity_row = n_g
    all_signs = np.vstack([signs, np.ones((1, dim), dtype=np.int8)])
    all_perms = np.vstack([perms, np.arange(dim, dtype=np.int8)[None, :]])
    all_chars = np.concatenate([characters, np.ones(1, dtype=np.int8)])

    case_min = np.minimum(np.arange(n_cases, dtype=np.int64), np.min(case_maps, axis=0))
    coset_lists: list[np.ndarray] = []
    for cid in range(n_cases):
        c_min = int(case_min[cid])
        matching = np.flatnonzero(case_maps[:, cid] == c_min).astype(np.int32)
        if c_min == cid:
            matching = np.concatenate([np.array([identity_row], dtype=np.int32), matching])
        coset_lists.append(matching)
    coset_offsets = np.zeros(n_cases + 1, dtype=np.int64)
    coset_offsets[1:] = np.cumsum([len(m) for m in coset_lists])
    coset_transforms = np.concatenate(coset_lists).astype(np.int32)

    source_axis = np.empty((n_cases, dim), dtype=np.int8)
    orientation = np.empty((n_cases, dim), dtype=np.int8)
    group = np.empty((n_cases, dim), dtype=np.int8)
    axis_tau = np.ones((n_cases, dim), dtype=np.int8)

    product_axes = _product_group_axes(signs, perms, characters) if signatures_closed else None
    engine = "coset" if product_axes is None else "product"
    if product_axes is not None:
        fixed, odd = product_axes
        fixed_idx = np.flatnonzero(fixed)
        for cid in range(n_cases):
            g0 = int(coset_lists[cid][0])
            c, c_canon = case_vecs[cid], case_vecs[int(case_min[cid])]
            labels: dict[int, int] = {}
            for i in range(dim):
                j = int(all_perms[g0, i])
                source_axis[cid, i] = j
                orientation[cid, i] = 0 if c[j] == 0 else int(all_signs[g0, j])
                if fixed[i]:
                    group[cid, i] = i
                else:
                    group[cid, i] = labels.setdefault(int(c_canon[i]), i)
            for ax in range(dim):
                if odd[ax]:
                    axis_tau[cid, ax] = 0 if c[ax] == 0 else -int(np.sign(c[ax]))
            if not np.all(c_canon <= 0) or np.any(source_axis[cid][fixed] != fixed_idx):
                raise RuntimeError("product orbit structure disagrees with its group")
    else:
        source_axis[:] = np.arange(dim, dtype=np.int8)[None, :]
        orientation[:] = 1
        group[:] = np.arange(dim, dtype=np.int8)[None, :]

    return OrbitStructure(
        dim=dim, q_order=q, n_cases=n_cases, engine=engine, case_min=case_min,
        transform_signs=all_signs, transform_perms=all_perms,
        transform_characters=all_chars, coset_offsets=coset_offsets,
        coset_transforms=coset_transforms, case_source_axis=source_axis,
        case_orientation=orientation, case_group=group, case_axis_tau=axis_tau,
    )


def _digit_weights(structure: OrbitStructure) -> np.ndarray:
    """``q**(dim - 1 - i)``, the weight of axis ``i`` in a mode id."""
    q = int(structure.q_order)
    return np.array([q ** (structure.dim - 1 - i) for i in range(structure.dim)], dtype=np.int64)


def _split_entries(
    structure: OrbitStructure, entry_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Case ids and per-axis source and target digits of *entry_ids*."""
    q = np.int64(structure.q_order)
    n_q, n_pairs = np.int64(structure.n_q_points), np.int64(structure.n_pairs)
    case = entry_ids // n_pairs
    pair = entry_ids - case * n_pairs
    src = pair // n_q
    tgt = pair - src * n_q
    weights = _digit_weights(structure)
    return (
        case,
        (src[:, None] // weights[None, :]) % q,
        (tgt[:, None] // weights[None, :]) % q,
        weights,
    )


def _fold_product(
    structure: OrbitStructure, entry_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The product engine's fold of one chunk of entry ids."""
    q = np.int64(structure.q_order)
    dim = structure.dim
    case, s_dig, t_dig, weights = _split_entries(structure, entry_ids)
    src_axis = structure.case_source_axis[case].astype(np.intp)
    orient = structure.case_orientation[case]
    s = np.take_along_axis(s_dig, src_axis, axis=1)
    t = np.take_along_axis(t_dig, src_axis, axis=1)
    s_fl, t_fl = q - 1 - s, q - 1 - t
    flip = (orient < 0) | ((orient == 0) & ((s_fl < s) | ((s_fl == s) & (t_fl < t))))
    code = np.where(flip, s_fl, s) * q + np.where(flip, t_fl, t)
    grp = structure.case_group[case]
    for i, j in (((0, 1),) if dim == 2 else ((0, 1), (1, 2), (0, 1), (0, 2))):
        swap = (grp[:, i] == grp[:, j]) & (code[:, j] < code[:, i])
        code[:, i], code[:, j] = (
            np.where(swap, code[:, j], code[:, i]),
            np.where(swap, code[:, i], code[:, j]),
        )
    rep = (
        structure.case_min[case] * np.int64(structure.n_pairs)
        + ((code // q) @ weights) * np.int64(structure.n_q_points)
        + (code % q) @ weights
    )
    sign = np.ones(entry_ids.shape[0], dtype=np.int8)
    tau = structure.case_axis_tau[case]
    for ax in range(dim):
        if np.all(tau[:, ax] == 1):
            continue
        sa, ta = s_dig[:, ax], t_dig[:, ax]
        less = (sa < q - 1 - sa) | ((sa == q - 1 - sa) & (ta < q - 1 - ta))
        factor = np.where(tau[:, ax] == 0, np.where(less, 1, -1), tau[:, ax])
        sign = (sign * factor).astype(np.int8)
    sign[rep == entry_ids] = 1
    return rep, sign


def _fold_coset_case(
    structure: OrbitStructure, cid: int, entry_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The coset engine's fold of entries that all lie in case *cid*."""
    _, s_dig, t_dig, weights = _split_entries(structure, entry_ids)
    q = np.int64(structure.q_order)
    n_q, n_pairs = np.int64(structure.n_q_points), np.int64(structure.n_pairs)
    visit = structure.coset_transforms[
        structure.coset_offsets[cid] : structure.coset_offsets[cid + 1]
    ]
    best = np.full(entry_ids.shape[0], n_pairs, dtype=np.int64)
    best_sign = np.ones(entry_ids.shape[0], dtype=np.int8)
    for g in visit.tolist():
        perm = structure.transform_perms[g].astype(np.intp)
        flip = structure.transform_signs[g][perm] < 0
        s = np.where(flip[None, :], q - 1 - s_dig[:, perm], s_dig[:, perm])
        t = np.where(flip[None, :], q - 1 - t_dig[:, perm], t_dig[:, perm])
        mapped = (s @ weights) * n_q + (t @ weights)
        better = mapped < best
        best = np.where(better, mapped, best)
        best_sign = np.where(better, structure.transform_characters[g], best_sign).astype(np.int8)
    return np.int64(structure.case_min[cid]) * n_pairs + best, best_sign


def canonicalize_entries(
    structure: OrbitStructure,
    entry_ids: np.ndarray,
    *,
    chunk: int = ORBIT_CHUNK_ENTRIES,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold full-table entry ids to their representatives and signs.

    The value of entry ``e`` is ``sign[e]`` times the value of entry
    ``rep[e]``.  The result equals the generic canonicalization's
    ``canonical_entry_ids`` and ``canonical_scales`` at *entry_ids*, and is
    computed *chunk* entries at a time, so memory is of the order of the
    output and one chunk.

    :returns: ``(rep, sign)``, ``int64`` and ``int8`` arrays of the shape of
        *entry_ids*.
    """
    ids = np.asarray(entry_ids, dtype=np.int64)
    shape = ids.shape
    ids = ids.ravel()
    rep = np.empty(ids.size, dtype=np.int64)
    sign = np.empty(ids.size, dtype=np.int8)
    step = max(1, int(chunk))
    n_pairs = np.int64(structure.n_pairs)
    for start in range(0, ids.size, step):
        part = ids[start : start + step]
        if structure.engine == "product":
            r, sg = _fold_product(structure, part)
        else:
            r = np.empty(part.size, dtype=np.int64)
            sg = np.empty(part.size, dtype=np.int8)
            case = part // n_pairs
            for cid in np.unique(case).tolist():
                sel = np.flatnonzero(case == cid)
                r[sel], sg[sel] = _fold_coset_case(structure, int(cid), part[sel])
        rep[start : start + step] = r
        sign[start : start + step] = sg
    return rep.reshape(shape), sign.reshape(shape)


def _fold_case_rows(
    structure: OrbitStructure, case_id: int, s0: int, s1: int
) -> tuple[np.ndarray, np.ndarray]:
    """The fold of every entry ``(case_id, s, t)`` with ``s0 <= s < s1``."""
    n_q, n_pairs = int(structure.n_q_points), np.int64(structure.n_pairs)
    cid = int(case_id)
    if structure.engine != "product":
        ids = np.arange(cid * n_pairs + s0 * n_q, cid * n_pairs + s1 * n_q, dtype=np.int64)
        return canonicalize_entries(structure, ids, chunk=ids.size)

    q, dim = int(structure.q_order), int(structure.dim)
    weights = _digit_weights(structure)
    digits = _decode_mode_axes_cached(n_q, q, dim)
    s_dig = digits[s0:s1]

    d = np.arange(q, dtype=np.int64)
    s_tab, t_tab = d[:, None], d[None, :]
    s_fl, t_fl = q - 1 - s_tab, q - 1 - t_tab
    flip_smaller = (s_fl < s_tab) | ((s_fl == s_tab) & (t_fl < t_tab))
    less = (s_tab < s_fl) | ((s_tab == s_fl) & (t_tab < t_fl))
    plain_code, flip_code = (s_tab * q + t_tab).astype(np.int32), (s_fl * q + t_fl).astype(np.int32)

    codes = []
    for i in range(dim):
        j = int(structure.case_source_axis[cid, i])
        orient = int(structure.case_orientation[cid, i])
        code_tab = flip_code if orient < 0 else (np.where(flip_smaller, flip_code, plain_code) if orient == 0 else plain_code)
        codes.append(code_tab[s_dig[:, j]][:, digits[:, j]])

    grp = structure.case_group[cid]
    for i, j in (((0, 1),) if dim == 2 else ((0, 1), (1, 2), (0, 1), (0, 2))):
        if grp[i] == grp[j]:
            codes[i], codes[j] = np.minimum(codes[i], codes[j]), np.maximum(codes[i], codes[j])

    all_codes = np.arange(q * q, dtype=np.int64)
    rep = np.full((s1 - s0, n_q), np.int64(structure.case_min[cid]) * n_pairs, dtype=np.int64)
    for i in range(dim):
        w = weights[i]
        rep += ((all_codes // q) * w * n_q + (all_codes % q) * w)[codes[i]]

    sign = np.ones((s1 - s0, n_q), dtype=np.int8)
    for ax in range(dim):
        tau = int(structure.case_axis_tau[cid, ax])
        if tau == 1:
            continue
        factor = np.where(less, np.int8(1), np.int8(-1)) if tau == 0 else np.full((q, q), tau, dtype=np.int8)
        sign = (sign * factor[s_dig[:, ax]][:, digits[:, ax]]).astype(np.int8)
    own = (
        np.int64(cid) * n_pairs
        + np.arange(s0, s1, dtype=np.int64)[:, None] * n_q
        + np.arange(n_q, dtype=np.int64)[None, :]
    )
    sign[rep == own] = 1
    return rep.ravel(), sign.ravel()


@lru_cache(maxsize=64)
def _multisets(alphabet: int, size: int) -> np.ndarray:
    """All sorted ``size``-tuples over ``range(alphabet)``, in lexicographic order."""
    if size == 0:
        out = np.zeros((1, 0), dtype=np.int64)
    elif size == 1:
        out = np.arange(alphabet, dtype=np.int64)[:, None]
    elif size == 2:
        i, j = np.triu_indices(alphabet)
        out = np.stack((i, j), axis=1).astype(np.int64)
    elif size == 3:
        i2, j2 = np.triu_indices(alphabet)
        counts = alphabet - j2
        total = int(counts.sum())
        if total == 0:
            out = np.zeros((0, 3), dtype=np.int64)
        else:
            starts = np.cumsum(counts) - counts
            ii = np.repeat(i2, counts)
            jj = np.repeat(j2, counts)
            kk = jj + (np.arange(total, dtype=np.int64) - np.repeat(starts, counts))
            out = np.stack((ii, jj, kk), axis=1)
    else:
        raise NotImplementedError("orbit multisets support at most three axes")
    out.setflags(write=False)
    return out


def _case_code_groups(
    structure: OrbitStructure, cid: int
) -> list[tuple[list[int], int]]:
    """The groups of output axes of canonical case *cid*, with their alphabets."""
    q2 = int(structure.q_order) ** 2
    groups: dict[int, list[int]] = {}
    for i in range(structure.dim):
        groups.setdefault(int(structure.case_group[cid, i]), []).append(i)
    return [
        (
            groups[lbl],
            (q2 + 1) // 2 if any(int(structure.case_orientation[cid, i]) == 0 for i in groups[lbl]) else q2,
        )
        for lbl in sorted(groups)
    ]


def _product_case_representatives(structure: OrbitStructure, cid: int) -> np.ndarray:
    """The sorted representative ids of canonical case *cid* (product engine)."""
    ids = _grouped_case_entry_ids(
        cid,
        int(structure.q_order),
        int(structure.n_q_points),
        int(structure.n_pairs),
        _digit_weights(structure),
        _case_code_groups(structure, cid),
    )
    ids.sort()
    return ids


def _coset_case_representatives(
    structure: OrbitStructure, cid: int, chunk: int
) -> np.ndarray:
    """The sorted representative ids of canonical case *cid* (coset engine)."""
    n_pairs = int(structure.n_pairs)
    base = np.int64(cid) * np.int64(n_pairs)
    kept = []
    for start in range(0, n_pairs, chunk):
        ids = base + np.arange(start, min(n_pairs, start + chunk), dtype=np.int64)
        rep, _ = _fold_coset_case(structure, cid, ids)
        kept.append(ids[rep == ids])
    return np.concatenate(kept) if kept else np.empty(0, dtype=np.int64)


def enumerate_orbit_representatives(
    structure: OrbitStructure, *, chunk: int = ORBIT_CHUNK_ENTRIES
) -> np.ndarray:
    """The full-table ids of the orbit representatives, ascending.

    The same ids, in the same order, as the generic canonicalization's
    ``entry_ids`` for a closed group.  The product engine lists them in
    closed form, case by case (multisets of per-axis codes); the coset
    engine keeps, per canonical case and *chunk* pairs at a time, the
    entries that are their own representatives.  No array over the whole
    table is formed: memory is the output (8 bytes per representative) and
    one case's or one chunk's temporaries.
    """
    step = max(1, int(chunk))
    parts = [
        _product_case_representatives(structure, cid)
        if structure.engine == "product"
        else _coset_case_representatives(structure, cid, step)
        for cid in range(int(structure.n_cases))
        if int(structure.case_min[cid]) == cid
    ]
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def orbit_compact_ranks(structure: OrbitStructure, rep_ids: np.ndarray) -> np.ndarray:
    """The rank of each representative in the compact order of its orbits.

    Representatives of the product engine are ranked case by case: canonical
    cases in ascending id, and within a case the mixed radix of the
    lexicographic ranks of each group's sorted codes (the last group
    fastest).  The ranks are ``0 .. n - 1`` over the representatives of
    :func:`enumerate_orbit_representatives`, in a different order than the
    ids, and the device fold computes them without a search.

    :raises ValueError: for the coset engine, which has no closed-form rank.
    """
    if structure.engine != "product":
        raise ValueError("compact orbit ranks exist only for the product engine")
    ids = np.asarray(rep_ids, dtype=np.int64)
    case, s_dig, t_dig, _ = _split_entries(structure, ids)
    code = s_dig * np.int64(structure.q_order) + t_dig
    offsets, _ = _compact_case_offsets(structure)
    ranks = offsets[case].copy()
    for cid in np.unique(case).tolist():
        sel = np.flatnonzero(case == cid)
        rank = np.zeros(sel.size, dtype=np.int64)
        for axes, alpha in _case_code_groups(structure, int(cid)):
            vals = np.sort(code[sel][:, axes], axis=1)
            rank = rank * _comb(alpha + len(axes) - 1, len(axes)) + _lex_multiset_rank(vals, alpha)
        ranks[sel] += rank
    return ranks


def _comb(n: int, k: int) -> int:
    """``math.comb`` that is zero below the diagonal."""
    return math.comb(n, k) if 0 <= k <= n else 0


def _comb_array(n: np.ndarray, k: int) -> np.ndarray:
    """``C(n, k)`` elementwise for ``k`` in 1..4 and ``n >= 0``."""
    out = np.ones_like(n)
    for i in range(k):
        out = out * (n - i)
    return out // math.factorial(k)


def _lex_multiset_rank(values: np.ndarray, alphabet: int) -> np.ndarray:
    """Lexicographic rank of each sorted row of *values* among sorted tuples."""
    k = values.shape[1]
    rank = np.zeros(values.shape[0], dtype=np.int64)
    prev = np.zeros(values.shape[0], dtype=np.int64)
    for m in range(k):
        r = k - 1 - m
        cur = values[:, m]
        rank += _comb_array(alphabet - prev + r, r + 1) - _comb_array(alphabet - cur + r, r + 1)
        prev = cur
    return rank


def _compact_case_offsets(structure: OrbitStructure) -> tuple[np.ndarray, np.ndarray]:
    """Per case, the compact rank of its first representative, and the counts."""
    counts = np.zeros(structure.n_cases, dtype=np.int64)
    for cid in range(structure.n_cases):
        if int(structure.case_min[cid]) == cid:
            counts[cid] = math.prod(
                _comb(alpha + len(axes) - 1, len(axes))
                for axes, alpha in _case_code_groups(structure, cid)
            )
    offsets = np.zeros(structure.n_cases, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)[:-1]
    return offsets, counts


def _lookup_stored_positions(stored: np.ndarray, rep: np.ndarray) -> np.ndarray:
    """Resolve sorted representative positions or raise if any is missing."""
    pos = np.searchsorted(stored, rep)
    if np.any(pos >= stored.size) or not np.array_equal(
        stored[np.minimum(pos, max(stored.size - 1, 0))], rep
    ):
        raise RuntimeError("orbit canonical IDs are not present in representatives")
    return pos


def unfold_reduced_entries(
    structure: OrbitStructure,
    stored_ids: np.ndarray,
    values: np.ndarray,
    entry_ids: np.ndarray | None = None,
    *,
    out: np.ndarray | None = None,
    chunk: int = ORBIT_CHUNK_ENTRIES,
) -> np.ndarray:
    """Expand orbit-reduced values to full-table entries.

    ``out[i] = sign(e) * values[position of rep(e)]`` for ``e = entry_ids[i]``
    (all entries, case-major, when *entry_ids* is ``None``), with the sign
    cast to the values' dtype first, as the generic reconstruction does.
    Computed *chunk* entries at a time.

    :arg stored_ids: the ascending full-table ids *values* are stored at.
    :raises RuntimeError: if a representative is not among *stored_ids*.
    """
    stored = np.asarray(stored_ids, dtype=np.int64)
    vals = np.asarray(values)
    n_out = (
        int(structure.n_cases) * int(structure.n_pairs)
        if entry_ids is None
        else int(np.asarray(entry_ids).size)
    )
    if out is None:
        out = np.empty(n_out, dtype=vals.dtype)
    ids_all = None if entry_ids is None else np.asarray(entry_ids, dtype=np.int64).ravel()
    step = max(1, int(chunk))
    for start in range(0, n_out, step):
        stop = min(n_out, start + step)
        ids = np.arange(start, stop, dtype=np.int64) if ids_all is None else ids_all[start:stop]
        rep, sign = canonicalize_entries(structure, ids, chunk=step)
        pos = _lookup_stored_positions(stored, rep)
        out[start:stop] = sign.astype(vals.dtype) * vals[pos]
    return out


# }}}


# {{{ Reading reduced values by full-table entry


@dataclass(frozen=True)
class ReducedEntryMap:
    """Where a symmetry-reduced table keeps the value of any full-table entry.

    The value of entry ``e`` is ``sign(e)`` times the stored value at
    position ``pos(e)`` among :attr:`stored_ids`, with ``rep(e)`` and
    ``sign(e)`` the closed-form fold of :attr:`structure`
    (:func:`canonicalize_entries`) and ``pos(e)`` the place of ``rep(e)``
    in the ascending stored ids.  It replaces the per-entry arrays a
    List 1 payload would otherwise form over every entry (a position and a
    scale for each of ``n_cases * n_pairs`` entries): entries are mapped
    only as they are read, a window at a time.  Build one with
    :func:`reduced_entry_map`.
    """

    #: The table's orbit structure.
    structure: OrbitStructure
    #: Full-table ids of the stored representatives, ascending.
    stored_ids: np.ndarray

    @property
    def n_full_entries(self) -> int:
        """Entries of the full table, ``n_cases * n_pairs``."""
        return int(self.structure.n_cases) * int(self.structure.n_pairs)

    def positions_and_signs(
        self, entry_ids: np.ndarray, *, chunk: int = ORBIT_CHUNK_ENTRIES
    ) -> tuple[np.ndarray, np.ndarray]:
        """Stored positions and signs of *entry_ids*.

        :returns: ``(pos, sign)``, ``int64`` and ``int8`` arrays of the shape
            of *entry_ids*, so that the value of ``entry_ids[i]`` is
            ``sign[i] * values[pos[i]]``.
        :raises RuntimeError: if a representative is not stored.
        """
        rep, sign = canonicalize_entries(self.structure, entry_ids, chunk=chunk)
        return _lookup_stored_positions(self.stored_ids, rep), sign


def reduced_entry_map(table: Any) -> ReducedEntryMap | None:
    """The :class:`ReducedEntryMap` of a symmetry-reduced *table*, or ``None``.

    ``None`` when the table does not store orbit representatives or its
    symmetry has no orbit structure (a transform set that is not closed, a
    table that is not 2D or 3D); the generic canonicalization serves those.
    The stored ids are the representatives of the structure, the ids the
    table stores (:func:`enumerate_orbit_representatives`), ascending.
    """
    if not bool(getattr(table, "table_data_is_symmetry_reduced", False)) or not hasattr(
        table, "_get_orbit_structure"
    ):
        return None
    structure = table._get_orbit_structure()
    if structure is None:
        return None
    stored = np.asarray(table._get_invariant_entry_ids(), dtype=np.int64)
    if stored.size > 1 and not np.all(stored[:-1] < stored[1:]):
        stored = np.sort(stored)
    return ReducedEntryMap(structure=structure, stored_ids=stored)


# }}}


# {{{ Implicit B_d (B_2 / B_3) group arithmetic & covariant derivative orbits


#: Order of the 2D hyperoctahedral group :math:`B_2` (signed permutations).
B2_ORDER = 8

#: Order of the 3D hyperoctahedral group :math:`B_3` (octahedral symmetry group).
B3_ORDER = 48

#: 1-byte ``uint8`` code of the identity element in :math:`B_2` and :math:`B_3`.
BD_IDENTITY_CODE = np.uint8(0)

#: Canonical non-positive List 1 offset vectors in 2D (7 orbits for 33 cases).
CANONICAL_ORBIT_VECS_2D: tuple[tuple[int, int], ...] = (
    (-6, -6),
    (-6, -2),
    (-4, -4),
    (-4, 0),
    (-3, -3),
    (-3, -1),
    (0, 0),
)

#: Canonical non-positive List 1 offset vectors in 3D (10 orbits for 139 cases).
CANONICAL_ORBIT_VECS_3D: tuple[tuple[int, int, int], ...] = (
    (-6, -6, -6),
    (-6, -6, -2),
    (-6, -2, -2),
    (-4, -4, -4),
    (-4, -4, 0),
    (-4, 0, 0),
    (-3, -3, -3),
    (-3, -3, -1),
    (-3, -1, -1),
    (0, 0, 0),
)

_BD_PERMS: dict[int, tuple[tuple[int, ...], ...]] = {
    2: ((0, 1), (1, 0)),
    3: (
        (0, 1, 2),
        (0, 2, 1),
        (1, 0, 2),
        (1, 2, 0),
        (2, 0, 1),
        (2, 1, 0),
    ),
}

_BD_PERM_TO_IDX: dict[int, dict[tuple[int, ...], int]] = {
    dim: {perm: idx for idx, perm in enumerate(perms)}
    for dim, perms in _BD_PERMS.items()
}

_BD_INVALID_CODE = np.uint8(255)


def _validate_bd_dim(dim: int) -> int:
    """Validate *dim* is 2 or 3 for hyperoctahedral group :math:`B_d` ops."""
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"implicit B_d group arithmetic requires dim 2 or 3, got {dim!r}")
    return d


def encode_b_code(perm: Sequence[int], signs: Sequence[int]) -> np.integer:
    r"""Encode a hyperoctahedral element :math:`g = (\pi, s) \in B_d` into 1 byte.

    The group element acts on a vector :math:`v` by
    :math:`(g \cdot v)_k = s_{\pi(k)} v_{\pi(k)}` and on a tensor-product node
    index :math:`(i_0, \dots, i_{d-1})` by
    :math:`g(i_0, \dots, i_{d-1}) = (\tilde{i}_{\pi(0)}, \dots, \tilde{i}_{\pi(d-1)})`,
    where :math:`\tilde{i}_a = i_a` if :math:`s_a = +1` and
    :math:`q - 1 - i_a` if :math:`s_a = -1`.

    Bit layout in the returned ``uint8`` ``b_code``:

    - In 2D (3 bits, values ``0..7``): bit ``0`` holds the permutation index
      ``0..1`` and bits ``[2:1]`` hold the 2 reflection sign bits (bit ``1 + a``
      is ``1`` iff :math:`s_a = -1`).
    - In 3D (6 bits, 48 valid values inside ``0..61``): bits ``[2:0]`` hold the
      permutation index ``0..5`` (lexicographic order of :math:`S_3`) and bits
      ``[5:3]`` hold the 3 reflection sign bits (bit ``3 + a`` is ``1`` iff
      :math:`s_a = -1`).

    The identity element always encodes to ``np.uint8(0)``.
    """
    perm_t = tuple(int(p) for p in perm)
    signs_t = tuple(int(s) for s in signs)
    dim = _validate_bd_dim(len(perm_t))
    if len(signs_t) != dim:
        raise ValueError(
            f"signs length {len(signs_t)} does not match perm length {dim}"
        )
    perm_idx = _BD_PERM_TO_IDX[dim].get(perm_t)
    if perm_idx is None:
        raise ValueError(f"invalid axis permutation {perm_t!r} for dim={dim}")
    sign_mask = 0
    for ax, s in enumerate(signs_t):
        if s == -1:
            sign_mask |= 1 << ax
        elif s != 1:
            raise ValueError(f"reflection signs must be +/-1, got {signs_t!r}")
    perm_bits = 1 if dim == 2 else 3
    return np.uint8((sign_mask << perm_bits) | perm_idx)


def decode_b_code(
    b_code: int | np.integer, dim: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    r"""Decode a 1-byte ``b_code`` into ``(perm, signs)`` for :math:`B_d`.

    Inverse of :func:`encode_b_code`.
    """
    d = _validate_bd_dim(dim)
    code = int(b_code)
    if d == 2:
        if not (0 <= code < 8):
            raise ValueError(f"invalid B_2 b_code={code!r}; expected 0..7")
        perm_idx = code & 1
        sign_mask = code >> 1
    else:
        if not (0 <= code < 64):
            raise ValueError(f"invalid B_3 b_code={code!r}; expected 6-bit code 0..61")
        perm_idx = code & 7
        if perm_idx >= 6:
            raise ValueError(
                f"invalid B_3 b_code={code!r}; permutation bits {perm_idx} >= 6"
            )
        sign_mask = code >> 3
    signs = tuple(-1 if (sign_mask & (1 << ax)) else 1 for ax in range(d))
    return _BD_PERMS[d][perm_idx], signs


@lru_cache(maxsize=4)
def _all_b_codes_cached(dim: int) -> np.ndarray:
    d = _validate_bd_dim(dim)
    perm_bits = 1 if d == 2 else 3
    n_perms = 2 if d == 2 else 6
    codes = np.array(
        [
            (sm << perm_bits) | pidx
            for sm in range(1 << d)
            for pidx in range(n_perms)
        ],
        dtype=np.uint8,
    )
    codes.setflags(write=False)
    return codes


def all_b_codes(dim: int) -> np.ndarray:
    """Return all valid 1-byte ``b_code`` values of :math:`B_d` (8 in 2D, 48 in 3D)."""
    return _all_b_codes_cached(dim).copy()


@lru_cache(maxsize=4)
def _bd_tables(dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact composition, inversion, perm, and sign lookup tables for :math:`B_d`."""
    d = _validate_bd_dim(dim)
    size = 8 if d == 2 else 64
    valid = _all_b_codes_cached(d).tolist()
    perms = np.zeros((size, d), dtype=np.int8)
    signs = np.ones((size, d), dtype=np.int8)
    inv_tab = np.full(size, _BD_INVALID_CODE, dtype=np.uint8)
    comp_tab = np.full((size, size), _BD_INVALID_CODE, dtype=np.uint8)

    decoded = {c: decode_b_code(c, d) for c in valid}
    for c, (p, s) in decoded.items():
        perms[c] = p
        signs[c] = s
        inv_p = [0] * d
        for k, ax in enumerate(p):
            inv_p[ax] = k
        inv_s = tuple(s[p[k]] for k in range(d))
        inv_tab[c] = encode_b_code(inv_p, inv_s)

    for g in valid:
        pg, sg = decoded[g]
        for h in valid:
            ph, sh = decoded[h]
            inv_ph = [0] * d
            for k, ax in enumerate(ph):
                inv_ph[ax] = k
            comp_p = tuple(ph[pg[k]] for k in range(d))
            comp_s = tuple(sg[inv_ph[j]] * sh[j] for j in range(d))
            comp_tab[g, h] = encode_b_code(comp_p, comp_s)

    for arr in (comp_tab, inv_tab, perms, signs):
        arr.setflags(write=False)
    return comp_tab, inv_tab, perms, signs


def _validate_b_code_array(codes: np.ndarray, dim: int) -> np.ndarray:
    """Validate an integer array of ``b_code`` values for :math:`B_d`."""
    d = _validate_bd_dim(dim)
    arr = np.asarray(codes)
    if arr.size == 0:
        return arr.astype(np.uint8, copy=False)
    max_code = 8 if d == 2 else 64
    if np.any((arr < 0) | (arr >= max_code)):
        raise ValueError(f"b_code out of range for B_{d}")
    u8 = arr.astype(np.uint8, copy=False)
    if d == 3 and np.any((u8 & np.uint8(7)) >= np.uint8(6)):
        raise ValueError("invalid B_3 b_code with permutation bits >= 6")
    return u8


def b_code_compose(
    g_code: int | np.integer | np.ndarray,
    h_code: int | np.integer | np.ndarray,
    dim: int,
) -> np.integer | np.ndarray:
    r"""Return the ``b_code`` of the composition :math:`g \circ h \in B_d`.

    Satisfies :math:`(g \circ h)(x) = g(h(x))` on both coordinate vectors and
    tensor-product node indices. Accepts scalars or broadcastable NumPy arrays.
    """
    comp_tab, _, _, _ = _bd_tables(dim)
    is_scalar = np.ndim(g_code) == 0 and np.ndim(h_code) == 0
    g_u8 = _validate_b_code_array(np.asarray(g_code), dim)
    h_u8 = _validate_b_code_array(np.asarray(h_code), dim)
    res = comp_tab[g_u8, h_u8]
    return np.uint8(res.item()) if is_scalar else np.ascontiguousarray(res, dtype=np.uint8)


def b_code_invert(
    b_code: int | np.integer | np.ndarray, dim: int
) -> np.integer | np.ndarray:
    r"""Return the ``b_code`` of the group inverse :math:`g^{-1} \in B_d`.

    Accepts a scalar or a NumPy array of ``b_code`` values.
    """
    _, inv_tab, _, _ = _bd_tables(dim)
    is_scalar = np.ndim(b_code) == 0
    u8 = _validate_b_code_array(np.asarray(b_code), dim)
    res = inv_tab[u8]
    return np.uint8(res.item()) if is_scalar else np.ascontiguousarray(res, dtype=np.uint8)


def b_code_apply_vector(
    b_code: int | np.integer | np.ndarray,
    vec: Sequence[int | float] | np.ndarray,
    dim: int | None = None,
) -> np.ndarray:
    r"""Apply :math:`g \in B_d` to a coordinate or offset vector ``vec``.

    Computes :math:`(g \cdot v)_k = s_{\pi(k)} v_{\pi(k)}`. Supports a single
    vector of shape ``(dim,)`` or a batch of shape ``(N, dim)`` with either a
    scalar ``b_code`` or an array of ``N`` codes.
    """
    arr = np.asarray(vec)
    d = _validate_bd_dim(arr.shape[-1] if dim is None else dim)
    if arr.shape[-1] != d:
        raise ValueError(f"vec trailing axis {arr.shape[-1]} != dim={d}")
    _, _, perms_tab, signs_tab = _bd_tables(d)
    if np.ndim(b_code) == 0:
        code = int(_validate_b_code_array(np.asarray(b_code), d).item())
        p = perms_tab[code].astype(np.intp)
        sp = signs_tab[code][p]
        return arr[..., p] * sp
    codes = _validate_b_code_array(np.asarray(b_code), d)
    if arr.ndim == 1:
        arr = np.broadcast_to(arr, (*codes.shape, d))
    p = perms_tab[codes].astype(np.intp)
    sp = np.take_along_axis(signs_tab[codes], p, axis=-1)
    return np.take_along_axis(arr, p, axis=-1) * sp


def b_code_apply_node_index(
    b_code: int | np.integer | np.ndarray,
    node_idx: int | np.integer | np.ndarray,
    q_order: int,
    dim: int,
    *,
    inverse: bool = False,
) -> int | np.ndarray:
    r"""Map flat tensor-product node index ``0..q**dim - 1`` under :math:`g \in B_d`.

    Uses row-major base-*q_order* node numbering:
    :math:`g(i_0, \dots, i_{d-1}) = (\tilde{i}_{\pi(0)}, \dots, \tilde{i}_{\pi(d-1)})`
    where :math:`\tilde{i}_a = i_a` if :math:`s_a = +1` else
    :math:`q - 1 - i_a`. Set ``inverse=True`` to apply :math:`g^{-1}`.
    """
    d = _validate_bd_dim(dim)
    q = int(q_order)
    if q < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    eff_code = b_code_invert(b_code, d) if inverse else b_code
    is_scalar = np.ndim(eff_code) == 0 and np.ndim(node_idx) == 0
    idx = np.asarray(node_idx, dtype=np.int64)
    n_q = q**d
    if idx.size and (np.any(idx < 0) or np.any(idx >= n_q)):
        raise ValueError(f"node_idx must lie in [0, {n_q})")
    _, _, perms_tab, signs_tab = _bd_tables(d)
    weights = np.array([q ** (d - 1 - a) for a in range(d)], dtype=np.int64)

    if np.ndim(eff_code) == 0:
        code = int(_validate_b_code_array(np.asarray(eff_code), d).item())
        p = perms_tab[code]
        s = signs_tab[code]
        digits = (idx[..., None] // weights) % q
        flipped = np.where(s < 0, (q - 1) - digits, digits)
        out = np.sum(flipped[..., p.astype(np.intp)] * weights, axis=-1)
    else:
        codes = _validate_b_code_array(np.asarray(eff_code), d)
        b_codes, b_idx = np.broadcast_arrays(codes, idx)
        p = perms_tab[b_codes].astype(np.intp)
        s = signs_tab[b_codes]
        digits = (b_idx[..., None] // weights) % q
        flipped = np.where(s < 0, (q - 1) - digits, digits)
        out = np.sum(np.take_along_axis(flipped, p, axis=-1) * weights, axis=-1)
    return int(out.item()) if is_scalar else out


def b_code_node_permutation(
    b_code: int | np.integer | np.ndarray,
    q_order: int,
    dim: int,
    *,
    inverse: bool = False,
) -> np.ndarray:
    """Return the full ``int32`` node-index permutation induced by *b_code*."""
    d = _validate_bd_dim(dim)
    q = int(q_order)
    if q < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    n_q = q**d
    base_idx = np.arange(n_q, dtype=np.int64)
    if np.ndim(b_code) == 0:
        res = b_code_apply_node_index(b_code, base_idx, q, d, inverse=inverse)
        return np.ascontiguousarray(res, dtype=np.int32)
    codes = np.asarray(b_code)
    res = b_code_apply_node_index(
        codes[..., None], base_idx, q, d, inverse=inverse
    )
    return np.ascontiguousarray(res, dtype=np.int32)


def canonical_orbit_index_from_vec(canonical_vec: Sequence[int]) -> int:
    """Map a canonical List 1 offset vector to its dense orbit index ``0..6`` (2D) or ``0..9`` (3D).

    Pure closed-form integer arithmetic with zero gallery traversal.
    """
    vec = tuple(int(v) for v in canonical_vec)
    d = _validate_bd_dim(len(vec))
    if d == 2:
        a0, a1 = -vec[0], -vec[1]
        if a0 == 0 and a1 == 0:
            return 6
        if a0 == 6 and a1 in (6, 2):
            return (6 - a1) // 4
        if a0 == 4 and a1 in (4, 0):
            return 2 + (4 - a1) // 4
        if a0 == 3 and a1 in (3, 1):
            return 4 + (3 - a1) // 2
        raise ValueError(f"not a standard 2D List 1 canonical orbit vector: {vec!r}")
    a0, a1, a2 = -vec[0], -vec[1], -vec[2]
    if a0 == 0 and a1 == 0 and a2 == 0:
        return 9
    if a0 == 6 and a1 in (6, 2) and a2 in (6, 2) and a1 >= a2:
        return ((6 - a1) + (6 - a2)) // 4
    if a0 == 4 and a1 in (4, 0) and a2 in (4, 0) and a1 >= a2:
        return 3 + ((4 - a1) + (4 - a2)) // 4
    if a0 == 3 and a1 in (3, 1) and a2 in (3, 1) and a1 >= a2:
        return 6 + ((3 - a1) + (3 - a2)) // 2
    raise ValueError(f"not a standard 3D List 1 canonical orbit vector: {vec!r}")


def _canonical_orbit_indices_from_vecs(canon_vecs: np.ndarray) -> np.ndarray:
    """Vectorized closed-form mapping from ``(N, dim)`` canonical vectors to orbit indices."""
    vecs = np.asarray(canon_vecs, dtype=np.int64)
    n, d = vecs.shape
    out = np.full(n, -1, dtype=np.int32)
    a = -vecs
    if d == 2:
        a0, a1 = a[:, 0], a[:, 1]
        out[(a0 == 0) & (a1 == 0)] = 6
        m6 = (a0 == 6) & ((a1 == 6) | (a1 == 2))
        out[m6] = ((6 - a1[m6]) // 4).astype(np.int32)
        m4 = (a0 == 4) & ((a1 == 4) | (a1 == 0))
        out[m4] = (2 + (4 - a1[m4]) // 4).astype(np.int32)
        m3 = (a0 == 3) & ((a1 == 3) | (a1 == 1))
        out[m3] = (4 + (3 - a1[m3]) // 2).astype(np.int32)
        return out
    a0, a1, a2 = a[:, 0], a[:, 1], a[:, 2]
    out[(a0 == 0) & (a1 == 0) & (a2 == 0)] = 9
    m6 = (a0 == 6) & ((a1 == 6) | (a1 == 2)) & ((a2 == 6) | (a2 == 2)) & (a1 >= a2)
    out[m6] = (((6 - a1[m6]) + (6 - a2[m6])) // 4).astype(np.int32)
    m4 = (a0 == 4) & ((a1 == 4) | (a1 == 0)) & ((a2 == 4) | (a2 == 0)) & (a1 >= a2)
    out[m4] = (3 + ((4 - a1[m4]) + (4 - a2[m4])) // 4).astype(np.int32)
    m3 = (a0 == 3) & ((a1 == 3) | (a1 == 1)) & ((a2 == 3) | (a2 == 1)) & (a1 >= a2)
    out[m3] = (6 + ((3 - a1[m3]) + (3 - a2[m3])) // 2).astype(np.int32)
    return out


def offset_vec_to_canonical_orbit(
    delta: Sequence[int],
) -> tuple[tuple[int, ...], np.integer]:
    r"""Map an integer quarter-box offset :math:`\Delta` to ``(canonical_orbit_key, b_code)``.

    Directly sorts unsigned offsets :math:`|\Delta_a|` descending via a
    constant-depth stable sorting network (~10 integer operations) without
    traversing a :class:`TreeBox` gallery. The returned ``b_code`` satisfies
    ``tuple(b_code_apply_vector(b_code, delta)) == canonical_orbit_key``.
    """
    d = _validate_bd_dim(len(delta))
    if d == 2:
        d0, d1 = int(delta[0]), int(delta[1])
        sm = (1 if d0 > 0 else 0) | ((1 if d1 > 0 else 0) << 1)
        a0 = -d0 if d0 < 0 else d0
        a1 = -d1 if d1 < 0 else d1
        if a0 < a1:
            return (-a1, -a0), np.uint8((sm << 1) | 1)
        return (-a0, -a1), np.uint8(sm << 1)

    d0, d1, d2 = int(delta[0]), int(delta[1]), int(delta[2])
    sm = (1 if d0 > 0 else 0) | ((1 if d1 > 0 else 0) << 1) | ((1 if d2 > 0 else 0) << 2)
    a0 = -d0 if d0 < 0 else d0
    a1 = -d1 if d1 < 0 else d1
    a2 = -d2 if d2 < 0 else d2
    p0, p1, p2 = 0, 1, 2
    if a0 < a1:
        a0, a1 = a1, a0
        p0, p1 = p1, p0
    if a1 < a2:
        a1, a2 = a2, a1
        p1, p2 = p2, p1
    if a0 < a1:
        a0, a1 = a1, a0
        p0, p1 = p1, p0
    pidx = (p0 << 1) | (1 if p1 > p2 else 0)
    return (-a0, -a1, -a2), np.uint8((sm << 3) | pidx)


def _offset_vecs_to_canonical_orbits_batch(
    deltas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized integer sorting-network canonicalization for ``(N, dim)`` offsets."""
    arr = np.asarray(deltas, dtype=np.int64)
    if arr.ndim != 2:
        raise ValueError(f"deltas must be 2D (N, dim), got shape {arr.shape}")
    n, d = arr.shape
    _validate_bd_dim(d)
    if d == 2:
        d0, d1 = arr[:, 0], arr[:, 1]
        sm = (d0 > 0).astype(np.uint8) | ((d1 > 0).astype(np.uint8) << np.uint8(1))
        a0, a1 = np.abs(d0), np.abs(d1)
        swap = a0 < a1
        c0 = np.where(swap, -a1, -a0).astype(np.int32)
        c1 = np.where(swap, -a0, -a1).astype(np.int32)
        canon_vecs = np.stack((c0, c1), axis=1)
        b_codes = ((sm << np.uint8(1)) | swap.astype(np.uint8)).astype(np.uint8)
        return canon_vecs, _canonical_orbit_indices_from_vecs(canon_vecs), b_codes

    d0, d1, d2 = arr[:, 0], arr[:, 1], arr[:, 2]
    sm = (
        (d0 > 0).astype(np.uint8)
        | ((d1 > 0).astype(np.uint8) << np.uint8(1))
        | ((d2 > 0).astype(np.uint8) << np.uint8(2))
    )
    a0, a1, a2 = np.abs(d0), np.abs(d1), np.abs(d2)
    p0 = np.zeros(n, dtype=np.uint8)
    p1 = np.ones(n, dtype=np.uint8)
    p2 = np.full(n, 2, dtype=np.uint8)

    sw01 = a0 < a1
    a0, a1 = np.where(sw01, a1, a0), np.where(sw01, a0, a1)
    p0, p1 = np.where(sw01, p1, p0), np.where(sw01, p0, p1)

    sw12 = a1 < a2
    a1, a2 = np.where(sw12, a2, a1), np.where(sw12, a1, a2)
    p1, p2 = np.where(sw12, p2, p1), np.where(sw12, p1, p2)

    sw01b = a0 < a1
    a0, a1 = np.where(sw01b, a1, a0), np.where(sw01b, a0, a1)
    p0, p1 = np.where(sw01b, p1, p0), np.where(sw01b, p0, p1)

    pidx = (p0 << np.uint8(1)) | (p1 > p2).astype(np.uint8)
    canon_vecs = np.stack((-a0, -a1, -a2), axis=1).astype(np.int32)
    b_codes = ((sm << np.uint8(3)) | pidx).astype(np.uint8)
    return canon_vecs, _canonical_orbit_indices_from_vecs(canon_vecs), b_codes


def box_pair_to_canonical_orbit(
    center_src: Sequence[float] | np.ndarray,
    radius_src: float,
    center_tgt: Sequence[float] | np.ndarray,
    radius_tgt: float,
) -> tuple[tuple[int, ...], np.integer]:
    r"""Directly map a source/target box pair to ``(canonical_orbit_key, b_code)``.

    Normalizes the center displacement into quarter-source-extent integer units
    :math:`\Delta_a = \operatorname{round}(2 (c_{\mathrm{tgt}, a} - c_{\mathrm{src}, a}) / r_{\mathrm{src}})`
    and delegates to :func:`offset_vec_to_canonical_orbit` in ~10 integer
    operations, with zero :class:`TreeBox` gallery traversal.

    :arg center_src: Source box center of length 2 or 3.
    :arg radius_src: Positive half-width (radius) of the source box.
    :arg center_tgt: Target box center of the same dimension.
    :arg radius_tgt: Positive half-width (radius) of the target box.
    :returns: ``(canonical_orbit_key, b_code)`` where ``canonical_orbit_key``
        is the canonical non-positive integer offset tuple and ``b_code`` is a
        ``uint8`` encoding of :math:`g \in B_d`.
    """
    r_src = float(radius_src)
    r_tgt = float(radius_tgt)
    if not (math.isfinite(r_src) and r_src > 0.0 and math.isfinite(r_tgt) and r_tgt > 0.0):
        raise ValueError("radius_src and radius_tgt must be finite and positive")
    c_src = np.asarray(center_src, dtype=np.float64).ravel()
    c_tgt = np.asarray(center_tgt, dtype=np.float64).ravel()
    d = _validate_bd_dim(c_src.size)
    if c_tgt.size != d:
        raise ValueError(f"center_tgt length {c_tgt.size} != center_src length {d}")
    inv_quarter = 2.0 / r_src
    delta = [round((float(c_tgt[ax]) - float(c_src[ax])) * inv_quarter) for ax in range(d)]
    return offset_vec_to_canonical_orbit(delta)


def box_pairs_to_canonical_orbits_batch(
    centers_src: np.ndarray,
    radii_src: float | np.ndarray,
    centers_tgt: np.ndarray,
    radii_tgt: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized batch version of :func:`box_pair_to_canonical_orbit`.

    :arg centers_src: Array of shape ``(N, dim)`` with source box centers.
    :arg radii_src: Scalar or ``(N,)`` array of positive source box half-widths.
    :arg centers_tgt: Array of shape ``(N, dim)`` with target box centers.
    :arg radii_tgt: Scalar or ``(N,)`` array of positive target box half-widths.
    :returns: ``(canonical_vecs, orbit_indices, b_codes)`` with shapes
        ``(N, dim)`` (``int32``), ``(N,)`` (``int32``, ``-1`` outside standard
        2:1 List 1 gallery), and ``(N,)`` (``uint8``).
    """
    c_src = np.asarray(centers_src, dtype=np.float64)
    c_tgt = np.asarray(centers_tgt, dtype=np.float64)
    if c_src.ndim != 2 or c_tgt.shape != c_src.shape:
        raise ValueError(
            f"centers_src and centers_tgt must have matching 2D shape (N, dim); "
            f"got {c_src.shape} and {c_tgt.shape}"
        )
    _validate_bd_dim(c_src.shape[1])
    r_src = np.broadcast_to(np.asarray(radii_src, dtype=np.float64), (c_src.shape[0],))
    r_tgt = np.broadcast_to(np.asarray(radii_tgt, dtype=np.float64), (c_src.shape[0],))
    if np.any(~np.isfinite(r_src) | (r_src <= 0.0)) or np.any(
        ~np.isfinite(r_tgt) | (r_tgt <= 0.0)
    ):
        raise ValueError("radii_src and radii_tgt must be finite and positive")
    deltas = np.rint((c_tgt - c_src) * (2.0 / r_src[:, None])).astype(np.int64)
    return _offset_vecs_to_canonical_orbits_batch(deltas)


def grid_coords_to_morton_code(
    coords: Sequence[int] | np.ndarray, dim: int | None = None
) -> int | np.ndarray:
    """Interleave non-negative integer grid coordinates into a Z-order Morton code."""
    arr = np.asarray(coords, dtype=np.int64)
    is_scalar = arr.ndim == 1
    d = _validate_bd_dim(arr.shape[-1] if dim is None else dim)
    if arr.shape[-1] != d:
        raise ValueError(f"coords trailing axis {arr.shape[-1]} != dim={d}")
    if arr.size and np.any(arr < 0):
        raise ValueError("Morton grid coordinates must be non-negative")
    max_val = int(np.max(arr)) if arr.size else 0
    n_bits = max(1, max_val.bit_length())
    out = np.zeros(arr.shape[:-1], dtype=np.int64)
    for bit in range(n_bits):
        for ax in range(d):
            out |= ((arr[..., ax] >> bit) & 1) << (d * bit + ax)
    return int(out.item()) if is_scalar else out


def morton_code_to_grid_coords(
    morton_code: int | np.integer | np.ndarray, dim: int, bits: int = 21
) -> np.ndarray:
    """De-interleave a Z-order Morton code (or array of codes) into integer grid coordinates."""
    d = _validate_bd_dim(dim)
    n_bits = int(bits)
    if n_bits < 1:
        raise ValueError(f"bits must be >= 1, got {bits!r}")
    is_scalar = np.ndim(morton_code) == 0
    code = np.asarray(morton_code, dtype=np.int64)
    if code.size and np.any(code < 0):
        raise ValueError("Morton codes must be non-negative")
    out = np.zeros((*code.shape, d), dtype=np.int64)
    for bit in range(n_bits):
        for ax in range(d):
            out[..., ax] |= ((code >> (d * bit + ax)) & 1) << bit
    return out if not is_scalar else out.reshape(d)


def morton_box_pair_to_canonical_orbit(
    coords_src: Sequence[int] | int | np.integer,
    level_src: int,
    coords_tgt: Sequence[int] | int | np.integer,
    level_tgt: int,
    *,
    dim: int | None = None,
    is_morton_code: bool = False,
) -> tuple[tuple[int, ...], np.integer]:
    r"""Pure-integer canonical orbit addressing from dyadic grid or Morton coordinates.

    For boxes at tree levels :math:`\ell_{\mathrm{src}}, \ell_{\mathrm{tgt}}`
    with integer grid coordinates :math:`n_{\mathrm{src}}, n_{\mathrm{tgt}} \in
    \{0, \dots, 2^\ell - 1\}^d` and :math:`\Delta\ell = \ell_{\mathrm{tgt}} -
    \ell_{\mathrm{src}} \le 1`, computes the exact integer offset

    .. math::

        \Delta_a = \bigl((2 n_{\mathrm{tgt}, a} + 1) \ll (1 - \Delta\ell)\bigr)
                   - \bigl((2 n_{\mathrm{src}, a} + 1) \ll 1\bigr)

    using bit-shifts and integer arithmetic alone (zero floating-point ops).
    """
    if is_morton_code:
        if dim is None:
            raise ValueError("dim must be provided when is_morton_code=True")
        d = _validate_bd_dim(dim)
        n_src = morton_code_to_grid_coords(int(coords_src), d)  # type: ignore[arg-type]
        n_tgt = morton_code_to_grid_coords(int(coords_tgt), d)  # type: ignore[arg-type]
    else:
        n_src = np.asarray(coords_src, dtype=np.int64).ravel()
        n_tgt = np.asarray(coords_tgt, dtype=np.int64).ravel()
        d = _validate_bd_dim(n_src.size if dim is None else dim)
        if n_src.size != d or n_tgt.size != d:
            raise ValueError(f"expected coordinate tuples of length {d}")
    dl = int(level_tgt) - int(level_src)
    if dl > 1:
        raise ValueError(
            f"level_tgt - level_src = {dl} > 1 does not produce an integer quarter-box offset"
        )
    shift = 1 - dl
    delta = [
        ((2 * int(n_tgt[ax]) + 1) << shift) - ((2 * int(n_src[ax]) + 1) << 1)
        for ax in range(d)
    ]
    return offset_vec_to_canonical_orbit(delta)


def morton_box_pairs_to_canonical_orbits_batch(
    coords_src: np.ndarray,
    levels_src: np.ndarray | int,
    coords_tgt: np.ndarray,
    levels_tgt: np.ndarray | int,
    *,
    dim: int | None = None,
    is_morton_code: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized pure-integer version of :func:`morton_box_pair_to_canonical_orbit`."""
    if is_morton_code:
        if dim is None:
            raise ValueError("dim must be provided when is_morton_code=True")
        d = _validate_bd_dim(dim)
        n_src = morton_code_to_grid_coords(np.asarray(coords_src, dtype=np.int64), d)
        n_tgt = morton_code_to_grid_coords(np.asarray(coords_tgt, dtype=np.int64), d)
    else:
        n_src = np.asarray(coords_src, dtype=np.int64)
        n_tgt = np.asarray(coords_tgt, dtype=np.int64)
        if n_src.ndim != 2 or n_tgt.shape != n_src.shape:
            raise ValueError("coords_src and coords_tgt must have matching shape (N, dim)")
        d = _validate_bd_dim(n_src.shape[1] if dim is None else dim)
    n = n_src.shape[0]
    l_src = np.broadcast_to(np.asarray(levels_src, dtype=np.int64), (n,))
    l_tgt = np.broadcast_to(np.asarray(levels_tgt, dtype=np.int64), (n,))
    dl = l_tgt - l_src
    if np.any(dl > 1):
        raise ValueError("level_tgt - level_src > 1 does not produce integer quarter-box offsets")
    shift = (1 - dl)[:, None]
    deltas = ((2 * n_tgt + 1) << shift) - ((2 * n_src + 1) << 1)
    return _offset_vecs_to_canonical_orbits_batch(deltas)


def b_code_covariant_component_action(
    b_code: int | np.integer,
    component: Sequence[int],
    dim: int,
    *,
    symmetric: bool = False,
) -> tuple[tuple[int, ...], int]:
    r"""Apply the covariant :math:`B_d` action to a spatial derivative or tensor multi-index.

    For :math:`g = (\pi, s) \in B_d` acting on vectors by
    :math:`(g \cdot v)_k = s_{\pi(k)} v_{\pi(k)}`, input axis :math:`a` maps to
    output axis :math:`p(a) = \pi^{-1}(a)` with reflection sign :math:`s_a`:

    - First derivatives (:math:`\nabla G`):
      :math:`g \cdot \partial_a = s_a \, \partial_{p(a)}`.
    - Second derivatives / rank-2 tensors (Hessian, Stokeslet, Navier--Cauchy,
      Maxwell): :math:`g \cdot \partial_{ab} = s_a s_b \, \partial_{p(a) p(b)}`.
    - General rank-:math:`r` covariant multi-index
      :math:`\alpha = (a_0, \dots, a_{r-1})`:
      :math:`g \cdot \partial_\alpha = (\prod_m s_{a_m}) \, \partial_{(p(a_0), \dots, p(a_{r-1}))}`.

    When ``symmetric=True``, the mapped component tuple is sorted ascending so
    symmetric tensor components share a canonical representative.

    :returns: ``(mapped_component, sign)`` with ``sign`` in ``{-1, +1}``.
    """
    d = _validate_bd_dim(dim)
    perm, signs = decode_b_code(b_code, d)
    inv_perm = [0] * d
    for k, ax in enumerate(perm):
        inv_perm[ax] = k
    comp = tuple(int(a) for a in component)
    for ax in comp:
        if not (0 <= ax < d):
            raise ValueError(f"component axis {ax!r} out of range for dim={d}")
    mapped = tuple(inv_perm[ax] for ax in comp)
    if symmetric:
        mapped = tuple(sorted(mapped))
    sign = 1
    for ax in comp:
        sign *= signs[ax]
    return mapped, int(sign)


def _canonical_covariant_component_and_perm(
    component: Sequence[int], dim: int, *, symmetric: bool = True
) -> tuple[tuple[int, ...], np.uint8]:
    """Return ``(canonical_component, b_code)`` minimizing the mapped tuple over :math:`S_d`."""
    d = _validate_bd_dim(dim)
    comp = tuple(int(a) for a in component)
    for ax in comp:
        if not (0 <= ax < d):
            raise ValueError(f"component axis {ax!r} out of range for dim={d}")
    ones = (1,) * d
    best_mapped: tuple[int, ...] | None = None
    best_code = BD_IDENTITY_CODE
    for perm in _BD_PERMS[d]:
        code = encode_b_code(perm, ones)
        mapped, _ = b_code_covariant_component_action(
            code, comp, d, symmetric=symmetric
        )
        if best_mapped is None or mapped < best_mapped:
            best_mapped = mapped
            best_code = code
    assert best_mapped is not None
    return best_mapped, best_code


@dataclass(frozen=True)
class CovariantDerivativeOrbitSpec:
    r"""Specification of a :math:`B_d`-covariant derivative or tensor table family.

    Reduces an entire multi-component spatial derivative or Cartesian tensor
    operator family to its minimal set of :math:`S_d`-inequivalent canonical
    component tables:

    - Order 0 (scalar): ``1`` canonical component ``()``.
    - Order 1 (gradient :math:`\nabla G`): ``1`` canonical component ``(0,)``
      instead of :math:`d` (**2x** in 2D, **3x** in 3D).
    - Order 2 symmetric (Hessian :math:`\nabla^2 G`, Stokeslet, Navier--Cauchy
      elasticity, Maxwell dyadic): ``2`` canonical components ``(0, 0)`` and
      ``(0, 1)`` instead of :math:`d(d+1)/2` (**3x** in 3D) or :math:`d^2`
      (**4.5x** in 3D).
    """

    #: Spatial dimension (2 or 3).
    dim: int
    #: Derivative order / tensor rank (0, 1, 2, ...).
    order: int
    #: Whether the tensor/derivative is symmetric under index permutations.
    symmetric: bool = True

    def __post_init__(self) -> None:
        _validate_bd_dim(self.dim)
        if int(self.order) < 0:
            raise ValueError(f"order must be non-negative, got {self.order!r}")

    @property
    def components(self) -> tuple[tuple[int, ...], ...]:
        """All distinct components of the family (sorted ascending if symmetric)."""
        if self.order == 0:
            return ((),)
        raw = product(range(self.dim), repeat=self.order)
        if not self.symmetric:
            return tuple(raw)
        seen: dict[tuple[int, ...], None] = {}
        for comp in raw:
            seen[tuple(sorted(comp))] = None
        return tuple(seen)

    @property
    def full_components(self) -> tuple[tuple[int, ...], ...]:
        """All :math:`d^{\\mathrm{order}}` ordered Cartesian components."""
        return ((),) if self.order == 0 else tuple(product(range(self.dim), repeat=self.order))

    @property
    def canonical_components(self) -> tuple[tuple[int, ...], ...]:
        """Minimal set of :math:`S_d`-inequivalent canonical component tuples."""
        seen: dict[tuple[int, ...], None] = {}
        for comp in self.components:
            canon, _ = _canonical_covariant_component_and_perm(
                comp, self.dim, symmetric=self.symmetric
            )
            seen[canon] = None
        return tuple(sorted(seen))

    def compression_factor(self, *, full_matrix: bool = False) -> float:
        """Ratio of total components to stored canonical components."""
        total = len(self.full_components if full_matrix else self.components)
        return float(total) / float(len(self.canonical_components))

    def component_to_canonical(
        self, component: Sequence[int]
    ) -> tuple[tuple[int, ...], np.integer]:
        """Map *component* to ``(canonical_component, pure_perm_b_code)``."""
        comp = tuple(int(a) for a in component)
        if len(comp) != self.order:
            raise ValueError(
                f"expected component of length {self.order}, got {comp!r}"
            )
        return _canonical_covariant_component_and_perm(
            comp, self.dim, symmetric=self.symmetric
        )

    def pair_to_canonical_orbit(
        self,
        delta: Sequence[int],
        component: Sequence[int],
        *,
        preserve_canonical_component_order: bool = True,
    ) -> tuple[tuple[int, ...], tuple[int, ...], np.integer, int]:
        r"""Map ``(delta, component)`` to ``(canonical_component, canonical_case_vec, b_code, cov_sign)``.

        Finds a single :math:`g = (\pi, s) \in B_d` (encoded as 1-byte
        ``b_code``) that simultaneously:

        1. Maps ``component`` covariantly to ``canonical_component`` with
           sign ``cov_sign`` in ``{-1, +1}``;
        2. Reflects every positive component of ``delta`` so every entry of
           ``canonical_case_vec = g(delta)`` is non-positive; and
        3. Sorts the remaining free axes (not fixed by ``canonical_component``)
           by descending magnitude so ``canonical_case_vec`` is a canonical
           case of the ``canonical_component`` table.

        When ``preserve_canonical_component_order=True`` (the default), the
        distinct axes appearing in ``canonical_component`` are kept in fixed
        slots so the resulting case vector is compatible with tables whose
        per-table symmetry group fixes each component axis individually (such
        as :class:`~volumential.tables.table.NearFieldInteractionTable`).
        """
        d = self.dim
        cvec = [int(v) for v in delta]
        if len(cvec) != d:
            raise ValueError(f"delta length {len(cvec)} != dim={d}")
        comp = tuple(int(a) for a in component)
        if len(comp) != self.order:
            raise ValueError(
                f"component length {len(comp)} != order={self.order}"
            )
        canon_comp, _ = self.component_to_canonical(comp)

        # Determine which input axes feed the distinct canonical component slots
        # while keeping every remaining free axis sorted by (-abs(delta), axis).
        signs = tuple(-1 if v > 0 else 1 for v in cvec)
        best_key: tuple[tuple[int, ...], tuple[int, ...]] | None = None
        best_perm: tuple[int, ...] | None = None
        best_sign = 1
        best_canon_vec: tuple[int, ...] | None = None

        for perm in _BD_PERMS[d]:
            code = encode_b_code(perm, signs)
            mapped_exact, cov_sgn = b_code_covariant_component_action(
                code, comp, d, symmetric=False
            )
            if preserve_canonical_component_order:
                if mapped_exact != canon_comp and not (
                    self.symmetric and tuple(sorted(mapped_exact)) == canon_comp
                ):
                    continue
            else:
                mapped_sym = tuple(sorted(mapped_exact)) if self.symmetric else mapped_exact
                if mapped_sym != canon_comp:
                    continue

            mapped_vec = tuple(signs[perm[k]] * cvec[perm[k]] for k in range(d))
            # Prefer exact ordered match when component is already ordered
            # (fixes component axes strictly like NearFieldInteractionTable).
            order_pen = 0 if (not preserve_canonical_component_order or mapped_exact == canon_comp) else 1
            key = ((order_pen, *mapped_vec), perm)
            if best_key is None or key < best_key:
                best_key = key
                best_perm = perm
                best_sign = cov_sgn
                best_canon_vec = mapped_vec

        assert best_perm is not None and best_canon_vec is not None
        b_code = encode_b_code(best_perm, signs)
        return canon_comp, best_canon_vec, b_code, int(best_sign)

    def case_map_for_component(
        self,
        component: Sequence[int],
        gallery_vecs: Sequence[Sequence[int]],
        case_encode: Callable[[Sequence[int]], int],
        case_indices: np.ndarray,
    ) -> tuple[tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]:
        """Precompute per-case ``(canon_comp, canon_case_ids, b_codes, cov_signs)``."""
        n_cases = len(gallery_vecs)
        canon_cids = np.empty(n_cases, dtype=np.int32)
        b_codes = np.empty(n_cases, dtype=np.uint8)
        cov_signs = np.empty(n_cases, dtype=np.int8)
        canon_comp: tuple[int, ...] | None = None
        for cid, vec in enumerate(gallery_vecs):
            cc, canon_vec, bc, sgn = self.pair_to_canonical_orbit(vec, component)
            canon_comp = cc
            canon_cids[cid] = int(case_indices[case_encode(canon_vec)])
            b_codes[cid] = bc
            cov_signs[cid] = np.int8(sgn)
        assert canon_comp is not None
        return canon_comp, canon_cids, b_codes, cov_signs


def _extract_single_case_matrix(table: Any, case_id: int, out_dtype: np.dtype) -> np.ndarray:
    """Extract the ``(n_q, n_q)`` matrix for a single *case_id* without full-table unfold."""
    n_q = int(table.n_q_points)
    n_pairs = int(table.n_pairs)
    cid = int(case_id)
    base = np.int64(cid) * np.int64(n_pairs)
    ids = base + np.arange(n_pairs, dtype=np.int64)
    if not bool(getattr(table, "table_data_is_symmetry_reduced", False)):
        return np.asarray(table.data[ids], dtype=out_dtype).reshape(n_q, n_q)

    structure = table._get_orbit_structure() if hasattr(table, "_get_orbit_structure") else None
    if structure is not None:
        rids, rvals = table.get_reduced_table_data()
        vals = unfold_reduced_entries(structure, rids, rvals, ids)
        return np.asarray(vals, dtype=out_dtype).reshape(n_q, n_q)

    info = table._get_orbit_canonical_info()
    c_ids = np.asarray(info["canonical_entry_ids"][ids], dtype=np.int64)
    c_scales = np.asarray(info["canonical_scales"][ids], dtype=out_dtype)
    vals = c_scales * np.asarray(table.get_entry_data_for_full_indices(c_ids), dtype=out_dtype)
    return vals.reshape(n_q, n_q)


def reconstruct_derivative_case(
    canonical_tables: Any,
    component: Sequence[int],
    case_id: int,
    *,
    spec: CovariantDerivativeOrbitSpec | None = None,
    symmetric: bool = True,
    out_dtype: np.dtype | type | None = None,
) -> np.ndarray:
    r"""Reconstruct the ``(n_q, n_q)`` matrix of *component* at *case_id* from canonical tables.

    Uses the closed-form covariant :math:`B_d` identity

    .. math::

        T^{(\alpha)}[c, m, t]
        = \sigma(\alpha, g)\, T^{(\alpha_{\mathrm{canon}})}[g(c), g(m), g(t)]

    where ``g`` is encoded in a single 6-bit ``b_code``.

    :arg canonical_tables: Either a single canonical
        :class:`~volumential.tables.table.NearFieldInteractionTable` (when
        there is one canonical component, e.g., gradient :math:`\partial_x G`)
        or a mapping ``{canonical_component_tuple: table}`` (e.g.,
        ``{(0, 0): tbl_xx, (0, 1): tbl_xy}`` for a 3D Hessian/Stokeslet).
    :arg component: Requested derivative or tensor multi-index tuple
        (e.g. ``(1,)`` for :math:`\partial_y`, ``(1, 2)`` for :math:`\partial_{yz}`).
    :arg case_id: Gallery case index ``0..n_cases - 1``.
    :arg spec: Optional :class:`CovariantDerivativeOrbitSpec`; inferred from
        *component*, *symmetric*, and table dimension when omitted.
    :arg symmetric: Whether the tensor/derivative is symmetric (used when
        *spec* is ``None``).
    :arg out_dtype: Optional NumPy output dtype (defaults to the canonical
        table's dtype).
    :returns: Contiguous ``(n_q, n_q)`` matrix for ``(component, case_id)``.
    """
    comp = tuple(int(a) for a in component)
    if isinstance(canonical_tables, dict):
        sample_tbl = next(iter(canonical_tables.values()))
    else:
        sample_tbl = canonical_tables

    dim = int(sample_tbl.dim)
    q = int(sample_tbl.quad_order)
    eff_spec = (
        CovariantDerivativeOrbitSpec(dim=dim, order=len(comp), symmetric=symmetric)
        if spec is None
        else spec
    )
    cvec = sample_tbl.interaction_case_vecs[int(case_id)]
    canon_comp, canon_cvec, b_code, cov_sign = eff_spec.pair_to_canonical_orbit(
        cvec, comp
    )
    tbl = (
        canonical_tables[canon_comp]
        if isinstance(canonical_tables, dict)
        else canonical_tables
    )
    dtype = np.dtype(tbl.dtype if out_dtype is None else out_dtype)
    canon_cid = int(tbl.case_indices[tbl.case_encode(canon_cvec)])
    m_canon = _extract_single_case_matrix(tbl, canon_cid, dtype)
    fwd_perm = b_code_node_permutation(b_code, q, dim)
    out = m_canon[np.ix_(fwd_perm, fwd_perm)]
    if cov_sign < 0:
        out = -out
    return np.ascontiguousarray(out, dtype=dtype)


# }}}
