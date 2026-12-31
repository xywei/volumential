# SPDX-License-Identifier: MIT
"""List 1 gallery, B_d group arithmetic, signed orbits, and ORBIT addressing."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from typing import Any, NamedTuple

import numpy as np


I8, I32, I64, U8 = np.int8, np.int32, np.int64, np.uint8
B2_ORDER, B3_ORDER = 8, 48
BD_IDENTITY_CODE, _BD_INVALID_CODE = U8(0), U8(255)
#: Maximum entries per orbit block window during table pack/unpack.
ORBIT_BLOCK_WINDOW_ENTRIES: int = 1 << 20
#: Entries processed at once by chunked orbit fold and unfold.
ORBIT_CHUNK_ENTRIES: int = 1 << 20
_ARITHMETIC_RECONSTRUCTION_KINDS = {"scalar-arithmetic-orbit", "signed-arithmetic-orbit"}  # noqa: E501
CANONICAL_ORBIT_VECS_2D: tuple[tuple[int, int], ...] = (
    (-6, -6), (-6, -2), (-4, -4), (-4, 0), (-3, -3), (-3, -1), (0, 0),
)
CANONICAL_ORBIT_VECS_3D: tuple[tuple[int, int, int], ...] = (
    (-6, -6, -6), (-6, -6, -2), (-6, -2, -2), (-4, -4, -4), (-4, -4, 0),
    (-4, 0, 0), (-3, -3, -3), (-3, -3, -1), (-3, -1, -1), (0, 0, 0),
)
_CANONICAL_ORBIT_MAP = {
    2: {v: i for i, v in enumerate(CANONICAL_ORBIT_VECS_2D)},
    3: {v: i for i, v in enumerate(CANONICAL_ORBIT_VECS_3D)},
}
_BD_PERMS: dict[int, tuple[tuple[int, ...], ...]] = {
    2: ((0, 1), (1, 0)),
    3: ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)),
}
_BD_PERM_TO_IDX = {d: {p: i for i, p in enumerate(ps)} for d, ps in _BD_PERMS.items()}  # noqa: E501
_SORT_NET = {2: ((0, 1),), 3: ((0, 1), (1, 2), (0, 1), (0, 2))}


def _axis_weights(base: int, dim: int) -> np.ndarray:
    return np.array([base ** (dim - 1 - i) for i in range(dim)], I64)


def _comb(n: int, k: int) -> int:
    return math.comb(n, k) if 0 <= k <= n else 0


def _comb_array(n: np.ndarray, k: int) -> np.ndarray:
    out = np.ones_like(n)
    for i in range(k):
        out = out * (n - i)
    return out // math.factorial(k)


def _lex_multiset_rank(values: np.ndarray, alphabet: int) -> np.ndarray:
    k, n = values.shape[1], values.shape[0]
    rank, prev = np.zeros(n, I64), np.zeros(n, I64)
    for m in range(k):
        r, cur = k - 1 - m, values[:, m]
        rank += _comb_array(alphabet - prev + r, r + 1) - _comb_array(alphabet - cur + r, r + 1)  # noqa: E501
        prev = cur
    return rank


def _axis_code_groups(grp: np.ndarray, orient: np.ndarray, q_order: int):
    q2, folded, groups = int(q_order) ** 2, (int(q_order) ** 2 + 1) // 2, {}
    for i in range(len(grp)):
        groups.setdefault(int(grp[i]), []).append(i)
    return [
        (groups[lb], folded if any(int(orient[i]) == 0 for i in groups[lb]) else q2)
        for lb in sorted(groups)
    ]


@lru_cache(maxsize=64)
def _multisets(alphabet: int, size: int) -> np.ndarray:
    if size == 0:
        out = np.zeros((1, 0), I64)
    elif size == 1:
        out = np.arange(alphabet, dtype=I64)[:, None]
    elif size == 2:
        out = np.stack(np.triu_indices(alphabet), axis=1).astype(I64)
    elif size == 3:
        i2, j2 = np.triu_indices(alphabet)
        cnts = alphabet - j2
        tot = int(cnts.sum())
        st = np.cumsum(cnts) - cnts
        ii, jj = np.repeat(i2, cnts), np.repeat(j2, cnts)
        out = np.zeros((0, 3), I64) if tot == 0 else np.stack((ii, jj, jj + np.arange(tot, dtype=I64) - np.repeat(st, cnts)), 1)  # noqa: E501
    else:
        raise NotImplementedError("orbit multisets support at most three axes")
    out.setflags(write=False)
    return out


def _grouped_case_entry_ids(
    case_id: int, q_order: int, n_q: int, n_pairs: int,
    weights: np.ndarray, groups: Sequence[tuple[list[int], int]],
) -> np.ndarray:
    cs = [
        ((t := _multisets(a, len(ax))) // q_order @ weights[ax]) * I64(n_q) + ((t % q_order) @ weights[ax])  # noqa: E501
        for ax, a in groups
    ]
    out = cs[0] + I64(case_id) * I64(n_pairs)
    for c in cs[1:]:
        out = out[..., None] + c
    return out.ravel()


class TreeBox:
    """Minimalistic tree box used to enumerate the List 1 gallery."""

    def __init__(self, center: np.ndarray, radius: int, child_nlevels: int) -> None:
        self.center, self.radius, self.children = center, radius, []
        if child_nlevels:
            cr, dim = radius // 2, len(center)
            assert cr
            for i in range(1 << dim):
                cc = center.copy()
                for d in range(dim):
                    cc[d] += (2 * int(bool(i & (1 << d))) - 1) * cr
                self.children.append(TreeBox(cc, cr, child_nlevels - 1))

    def draw(self) -> None:
        """Draw the box outline with :mod:`matplotlib` (2D boxes only)."""
        import matplotlib.pyplot as plt

        lx, ly = self.center - self.radius * 0.95
        hx, hy = self.center + self.radius * 0.95
        plt.plot([lx, lx, hx, hx, lx], [ly, hy, hy, ly, ly])


def build_tree(dimensions: int) -> TreeBox:
    """Build the four-level reference tree the gallery is enumerated on."""
    return TreeBox(np.full(dimensions, 8, I64), 8, 3)


def generate_boxes_on_level(box: TreeBox, ilevel: int) -> Iterator[TreeBox]:
    """Yield the descendants of *box* that sit *ilevel* levels below it."""
    if ilevel:
        for child in box.children:
            yield from generate_boxes_on_level(child, ilevel - 1)
    else:
        yield box


def generate_boxes(box: TreeBox) -> Iterator[TreeBox]:
    """Yield *box* and all of its descendants."""
    yield box
    for child in box.children:
        yield from generate_boxes(child)


def linf_dist(box1: TreeBox, box2: TreeBox) -> float:
    """Return the :math:`\\ell^\\infty` gap between two boxes (0 if adjacent)."""
    return np.max(np.abs(box1.center - box2.center) - (box1.radius + box2.radius))


def generate_interactions(dimensions: int) -> list[tuple[TreeBox, TreeBox]]:
    """Return every touching (target box, source box) pair in *dimensions*."""
    root = build_tree(dimensions)
    lo, hi = root.radius >> 2, 2 * root.radius - (root.radius >> 2)
    tgts = [b for b in generate_boxes_on_level(root, 2) if lo < int(b.center.min()) and int(b.center.max()) < hi]  # noqa: E501
    srcs = list(generate_boxes(root))
    if not tgts or not srcs:
        return []
    tc, sc = np.stack([b.center for b in tgts]), np.stack([b.center for b in srcs])
    rad = np.array([b.radius for b in tgts], I64)[:, None, None] + np.array([b.radius for b in srcs], I64)[None, :, None]  # noqa: E501
    ti, si = np.nonzero(np.max(np.abs(tc[:, None] - sc[None]) - rad, 2) == 0)
    return [(tgts[i], srcs[j]) for i, j in zip(ti.tolist(), si.tolist(), strict=True)]  # noqa: E501


def postprocess_interactions(near_neighbor_interactions) -> list[tuple[int, ...]]:
    """Reduce touching box pairs to the sorted set of distinct case vectors."""
    uniq = {tuple((t.center - s.center).tolist()) for t, s in near_neighbor_interactions}  # noqa: E501
    uniq.add((0,) * len(near_neighbor_interactions[0][0].center))
    return sorted(uniq)


class List1Gallery(NamedTuple):
    """The List 1 gallery for one dimension."""

    vec_list: list[tuple[int, ...]]
    case_encode: Callable[[Sequence[int]], int]
    case_indices: np.ndarray


def _make_case_encoder(base: int, shift: int) -> Callable[[Sequence[int]], int]:
    def case_encode(case_vec: Sequence[int]) -> int:
        tid = 0
        for comp in case_vec:
            tid = tid * base + (int(comp) + shift)
        return int(tid)

    case_encode._base, case_encode._shift = int(base), int(shift)  # type: ignore[attr-defined]
    return case_encode


def _encode_case_vecs(table: Any, vecs: np.ndarray) -> np.ndarray:
    enc = table.case_encode
    base, shift = getattr(enc, "_base", None), getattr(enc, "_shift", None)
    if base is not None and shift is not None:
        return (vecs.astype(I64, copy=False) + shift) @ _axis_weights(base, vecs.shape[1])  # noqa: E501
    return np.array([enc(v.tolist()) for v in vecs], I64)


@lru_cache(maxsize=8)
def _cached_list1_gallery(dim: int):
    vecs = tuple(postprocess_interactions(generate_interactions(dim)))
    comps = [c for v in vecs for c in v]
    base, shift = max(comps) - min(comps) + 1, -min(comps)
    enc, cidx = _make_case_encoder(base, shift), -np.ones(base**dim, int)
    for cid, vec in enumerate(vecs):
        cidx[enc(vec)] = cid
    cidx.setflags(write=False)
    return vecs, enc, cidx


def generate_list1_gallery(dim: int) -> List1Gallery:
    """Generate the :class:`List1Gallery` of all List 1 interactions in *dim*."""
    vecs, enc, cidx = _cached_list1_gallery(int(dim))
    return List1Gallery(list(vecs), enc, cidx.copy())


def _encode_mode_axes(axes: Sequence[int], q_order: int) -> int:
    res, q = 0, int(q_order)
    for val in axes:
        res = res * q + int(val)
    return int(res)


def _decode_mode_axes(mode_id: int, q_order: int, dim: int) -> list[int]:
    d, q, rem = int(dim), int(q_order), int(mode_id)
    axes = [0] * d
    for ax in range(d - 1, -1, -1):
        axes[ax], rem = rem % q, rem // q
    return axes


@lru_cache(maxsize=32)
def _decode_mode_axes_cached(n_q: int, q_order: int, dim: int) -> np.ndarray:
    axes, rem = np.empty((n_q, dim), I32), np.arange(n_q, dtype=I64)
    for ax in range(dim - 1, -1, -1):
        axes[:, ax], rem = rem % q_order, rem // q_order
    axes.setflags(write=False)
    return axes


def decode_mode_axes_all(n_q: int, q_order: int, dim: int) -> np.ndarray:
    """Decode every mode id ``0..n_q-1`` into a ``(n_q, dim)`` int32 axis grid."""
    return _decode_mode_axes_cached(int(n_q), int(q_order), int(dim)).copy()


@dataclass(frozen=True)
class OrbitStructure:
    """Table entry symmetry group reduced to per-case data (product or coset)."""

    dim: int
    q_order: int
    n_cases: int
    engine: str
    case_min: np.ndarray
    transform_signs: np.ndarray
    transform_perms: np.ndarray
    transform_characters: np.ndarray
    coset_offsets: np.ndarray
    coset_transforms: np.ndarray
    case_source_axis: np.ndarray
    case_orientation: np.ndarray
    case_group: np.ndarray
    case_axis_tau: np.ndarray

    @property
    def n_q_points(self) -> int:
        """Modes (and target points) per box, ``q_order**dim``."""
        return int(self.q_order) ** int(self.dim)

    @property
    def n_pairs(self) -> int:
        """(source mode, target point) pairs per case."""
        return self.n_q_points**2


def _signed_perm_composition_indices(signs: np.ndarray, perms: np.ndarray) -> np.ndarray:  # noqa: E501
    n_g, dim = signs.shape
    pw, sw, ps = _axis_weights(dim, dim), _axis_weights(2, dim), dim**dim
    tab = np.full((1 << dim) * ps, -1, I32)
    tab[(((signs < 0).astype(I64) @ sw) * ps) + (perms.astype(I64) @ pw)] = np.arange(n_g, dtype=I32)  # noqa: E501
    inv_p = np.argsort(perms, axis=1)
    cp = np.take_along_axis(np.broadcast_to(perms[None], (n_g, n_g, dim)), perms[:, None], 2)  # noqa: E501
    cs = np.take_along_axis(np.broadcast_to(signs[:, None], (n_g, n_g, dim)), inv_p[None], 2) * signs[None]  # noqa: E501
    return tab[(((cs < 0).astype(I64) @ sw) * ps) + (cp.astype(I64) @ pw)]


def _transform_maps_are_closed(mode_maps, case_maps, *, signatures=None) -> bool:
    if signatures is not None:
        if not signatures:
            return True
        n_g, dim = len(signatures), len(signatures[0][0])
        sg = np.array([s[0] for s in signatures], I8).reshape(n_g, dim)
        pm = np.array([s[1] for s in signatures], I8).reshape(n_g, dim)
        if np.all(_signed_perm_composition_indices(sg, pm) >= 0):
            return True
    ma, ca = np.ascontiguousarray(mode_maps, I32), np.ascontiguousarray(case_maps, I32)  # noqa: E501
    sigs = {(ma[i].tobytes(), ca[i].tobytes()) for i in range(len(ma))}
    return all((ma[i][ma[j]].tobytes(), ca[i][ca[j]].tobytes()) in sigs for i in range(len(ma)) for j in range(len(ma)))  # noqa: E501


def _product_group_axes(signs: np.ndarray, perms: np.ndarray, chars: np.ndarray):
    n_g, dim = signs.shape
    fixed = np.all(perms == np.arange(dim)[None], axis=0)
    if n_g != (1 << dim) * math.factorial(int(np.count_nonzero(~fixed))):
        return None
    char_of = {(tuple(int(v) for v in signs[g]), tuple(int(v) for v in perms[g])): int(chars[g]) for g in range(n_g)}  # noqa: E501
    refls = [(tuple(-1 if b == a else 1 for b in range(dim)), tuple(range(dim))) for a in range(dim)]  # noqa: E501
    if len(char_of) != n_g or any(r not in char_of for r in refls):
        return None
    odd = np.array([char_of[r] < 0 for r in refls], bool)
    if np.any(odd & ~fixed) or not np.array_equal(np.prod(np.where(odd[None], signs, 1), 1), chars):  # noqa: E501
        return None
    return fixed, odd


def build_orbit_structure(table: Any) -> OrbitStructure | None:
    """Reduce *table*'s entry symmetry group to per-case data, or ``None``."""
    if (dim := int(table.dim)) not in (2, 3):
        return None
    q, nc, rm = int(table.quad_order), int(table.n_cases), table._get_orbit_reconstruction_maps()  # noqa: E501
    mmaps, cmaps = np.asarray(rm["transform_qpoint_map"], I32), np.asarray(rm["transform_case_map"], I64)  # noqa: E501
    chars, sigs = np.asarray(rm["transform_signs"], I8), rm["transform_signatures"]
    n_g = len(sigs)
    signs = np.array([s[0] for s in sigs], I8).reshape(n_g, dim)
    perms = np.array([s[1] for s in sigs], I8).reshape(n_g, dim)
    axes = _decode_mode_axes_cached(table.n_q_points, q, dim)
    aflip, w = (q - 1) - axes, _axis_weights(q, dim)
    cvecs, ci = np.asarray(table.interaction_case_vecs, I64), table.case_indices
    for g in range(n_g):
        p, sp = perms[g], signs[g][perms[g]]
        if not np.array_equal(np.where(sp[None] < 0, aflip[:, p], axes[:, p]) @ w, mmaps[g]):  # noqa: E501
            raise RuntimeError("orbit transform mode map disagrees with its signature")  # noqa: E501
        if not np.array_equal(ci[_encode_case_vecs(table, cvecs[:, p] * sp[None])], cmaps[g]):  # noqa: E501
            raise RuntimeError("orbit transform case map disagrees with its signature")  # noqa: E501
    cidx = _signed_perm_composition_indices(signs, perms)
    closed = bool(np.all(cidx >= 0))
    if not closed and not _transform_maps_are_closed(mmaps, cmaps):
        return None
    if np.any(chars[cidx[(v := cidx >= 0)]] != (chars[:, None] * chars[None])[v]):
        return None
    a_signs = np.vstack([signs, np.ones((1, dim), I8)])
    a_perms = np.vstack([perms, np.arange(dim, dtype=I8)[None]])
    a_chars = np.concatenate([chars, np.ones(1, I8)])
    cmin = np.minimum(np.arange(nc, dtype=I64), np.min(cmaps, axis=0))
    cosets = [
        np.concatenate([np.array([n_g], I32), m]) if int(cmin[c]) == c else m
        for c in range(nc)
        for m in (np.flatnonzero(cmaps[:, c] == int(cmin[c])).astype(I32),)
    ]
    coffs = np.zeros(nc + 1, I64)
    coffs[1:] = np.cumsum([len(m) for m in cosets])
    src_ax = np.broadcast_to(np.arange(dim, dtype=I8)[None], (nc, dim)).copy()
    orient, grp, atau = np.ones((nc, dim), I8), src_ax.copy(), np.ones((nc, dim), I8)
    paxes = _product_group_axes(signs, perms, chars) if closed else None
    if paxes is not None:
        fixed, odd = paxes
        fidx = np.flatnonzero(fixed)
        for cid in range(nc):
            g0, c, cc, lbls = int(cosets[cid][0]), cvecs[cid], cvecs[int(cmin[cid])], {}  # noqa: E501
            for i in range(dim):
                j = int(a_perms[g0, i])
                src_ax[cid, i], orient[cid, i] = j, (0 if c[j] == 0 else int(a_signs[g0, j]))  # noqa: E501
                grp[cid, i] = i if fixed[i] else lbls.setdefault(int(cc[i]), i)
            for ax in range(dim):
                if odd[ax]:
                    atau[cid, ax] = 0 if c[ax] == 0 else -int(np.sign(c[ax]))
            if not np.all(cc <= 0) or np.any(src_ax[cid][fixed] != fidx):
                raise RuntimeError("product orbit structure disagrees with its group")  # noqa: E501
    return OrbitStructure(
        dim, q, nc, "coset" if paxes is None else "product", cmin, a_signs, a_perms,
        a_chars, coffs, np.concatenate(cosets).astype(I32), src_ax, orient, grp, atau,  # noqa: E501
    )


def _digit_weights(structure: OrbitStructure) -> np.ndarray:
    return _axis_weights(int(structure.q_order), int(structure.dim))


def _split_entries(structure: OrbitStructure, entry_ids: np.ndarray):
    q, w = I64(structure.q_order), _digit_weights(structure)
    case, pair = np.divmod(entry_ids, I64(structure.n_pairs))
    src, tgt = np.divmod(pair, I64(structure.n_q_points))
    return case, (src[:, None] // w[None]) % q, (tgt[:, None] // w[None]) % q, w


def _fold_product(structure: OrbitStructure, entry_ids: np.ndarray):
    q, dim = I64(structure.q_order), structure.dim
    case, s_dig, t_dig, w = _split_entries(structure, entry_ids)
    sa_i, orient = structure.case_source_axis[case].astype(np.intp), structure.case_orientation[case]  # noqa: E501
    s, t = np.take_along_axis(s_dig, sa_i, 1), np.take_along_axis(t_dig, sa_i, 1)
    sf, tf = q - 1 - s, q - 1 - t
    fl = (orient < 0) | ((orient == 0) & ((sf < s) | ((sf == s) & (tf < t))))
    code, grp = np.where(fl, sf, s) * q + np.where(fl, tf, t), structure.case_group[case]  # noqa: E501
    for i, j in _SORT_NET[dim]:
        sw = (grp[:, i] == grp[:, j]) & (code[:, j] < code[:, i])
        code[:, i], code[:, j] = np.where(sw, code[:, j], code[:, i]), np.where(sw, code[:, i], code[:, j])  # noqa: E501
    rep = structure.case_min[case] * I64(structure.n_pairs) + ((code // q) @ w) * I64(structure.n_q_points) + (code % q) @ w  # noqa: E501
    sign, tau = np.ones(entry_ids.shape[0], I8), structure.case_axis_tau[case]
    for ax in range(dim):
        if not np.all(tau[:, ax] == 1):
            sa, ta = s_dig[:, ax], t_dig[:, ax]
            lt = (sa < q - 1 - sa) | ((sa == q - 1 - sa) & (ta < q - 1 - ta))
            sign = (sign * np.where(tau[:, ax] == 0, np.where(lt, 1, -1), tau[:, ax])).astype(I8)  # noqa: E501
    sign[rep == entry_ids] = 1
    return rep, sign


def _fold_coset_case(structure: OrbitStructure, cid: int, entry_ids: np.ndarray):
    _, s_dig, t_dig, w = _split_entries(structure, entry_ids)
    q, n_q, n_p = I64(structure.q_order), I64(structure.n_q_points), I64(structure.n_pairs)  # noqa: E501
    o0, o1 = structure.coset_offsets[cid], structure.coset_offsets[cid + 1]
    best, bsgn = np.full(entry_ids.shape[0], n_p, I64), np.ones(entry_ids.shape[0], I8)  # noqa: E501
    for g in structure.coset_transforms[o0:o1].tolist():
        p = structure.transform_perms[g].astype(np.intp)
        fl = structure.transform_signs[g][p] < 0
        s = np.where(fl[None], q - 1 - s_dig[:, p], s_dig[:, p])
        t = np.where(fl[None], q - 1 - t_dig[:, p], t_dig[:, p])
        b = (m := (s @ w) * n_q + (t @ w)) < best
        best, bsgn = np.where(b, m, best), np.where(b, structure.transform_characters[g], bsgn).astype(I8)  # noqa: E501
    return I64(structure.case_min[cid]) * n_p + best, bsgn


def canonicalize_entries(
    structure: OrbitStructure, entry_ids: np.ndarray, *,
    chunk: int = ORBIT_CHUNK_ENTRIES,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold full-table entry ids to their ``(rep, sign)`` representatives."""
    ids = np.asarray(entry_ids, I64)
    shape, flat = ids.shape, ids.ravel()
    rep, sign, step, n_p = np.empty(flat.size, I64), np.empty(flat.size, I8), max(1, int(chunk)), I64(structure.n_pairs)  # noqa: E501
    for st in range(0, flat.size, step):
        part = flat[st : st + step]
        if structure.engine == "product":
            r, sg = _fold_product(structure, part)
        else:
            r, sg, case = np.empty(part.size, I64), np.empty(part.size, I8), part // n_p  # noqa: E501
            for cid in np.unique(case).tolist():
                sel = np.flatnonzero(case == cid)
                r[sel], sg[sel] = _fold_coset_case(structure, int(cid), part[sel])
        rep[st : st + step], sign[st : st + step] = r, sg
    return rep.reshape(shape), sign.reshape(shape)


def _fold_case_rows(structure: OrbitStructure, case_id: int, s0: int, s1: int):
    n_q, base = int(structure.n_q_points), I64(case_id) * I64(structure.n_pairs)
    ids = np.arange(base + s0 * n_q, base + s1 * n_q, dtype=I64)
    return canonicalize_entries(structure, ids, chunk=max(1, ids.size))


def _case_code_groups(structure: OrbitStructure, cid: int):
    return _axis_code_groups(structure.case_group[cid], structure.case_orientation[cid], structure.q_order)  # noqa: E501


def _product_case_representatives(structure: OrbitStructure, cid: int) -> np.ndarray:
    ids = _grouped_case_entry_ids(
        cid, int(structure.q_order), int(structure.n_q_points),
        int(structure.n_pairs), _digit_weights(structure),
        _case_code_groups(structure, cid),
    )
    ids.sort()
    return ids


def _coset_case_representatives(structure: OrbitStructure, cid: int, chunk: int):
    n_p, base, kept = int(structure.n_pairs), I64(cid) * I64(structure.n_pairs), []
    for st in range(0, n_p, chunk):
        ids = base + np.arange(st, min(n_p, st + chunk), dtype=I64)
        kept.append(ids[_fold_coset_case(structure, cid, ids)[0] == ids])
    return np.concatenate(kept) if kept else np.empty(0, I64)


def enumerate_orbit_representatives(
    structure: OrbitStructure, *, chunk: int = ORBIT_CHUNK_ENTRIES
) -> np.ndarray:
    """Return full-table ids of the orbit representatives in ascending order."""
    step = max(1, int(chunk))
    parts = [
        _product_case_representatives(structure, c) if structure.engine == "product"
        else _coset_case_representatives(structure, c, step)
        for c in range(int(structure.n_cases)) if int(structure.case_min[c]) == c
    ]
    return np.concatenate(parts) if parts else np.empty(0, I64)


def _compact_case_offsets(structure: OrbitStructure):
    counts = np.array([
        math.prod(_comb(a + len(ax) - 1, len(ax)) for ax, a in _case_code_groups(structure, c))  # noqa: E501
        if int(structure.case_min[c]) == c else 0
        for c in range(structure.n_cases)
    ], I64)
    offs = np.zeros(structure.n_cases, I64)
    offs[1:] = np.cumsum(counts)[:-1]
    return offs, counts


def orbit_compact_ranks(structure: OrbitStructure, rep_ids: np.ndarray) -> np.ndarray:  # noqa: E501
    """Return the compact-order rank of each product-engine representative."""
    if structure.engine != "product":
        raise ValueError("compact orbit ranks exist only for the product engine")
    case, s_dig, t_dig, _ = _split_entries(structure, np.asarray(rep_ids, I64))
    code, ranks = s_dig * I64(structure.q_order) + t_dig, _compact_case_offsets(structure)[0][case].copy()  # noqa: E501
    for cid in np.unique(case).tolist():
        sel = np.flatnonzero(case == cid)
        rk = np.zeros(sel.size, I64)
        for ax, a in _case_code_groups(structure, int(cid)):
            rk = rk * _comb(a + len(ax) - 1, len(ax)) + _lex_multiset_rank(np.sort(code[sel][:, ax], 1), a)  # noqa: E501
        ranks[sel] += rk
    return ranks


def _lookup_stored_positions(stored: np.ndarray, rep: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(stored, rep)
    if np.any(pos >= stored.size) or not np.array_equal(stored[np.minimum(pos, max(stored.size - 1, 0))], rep):  # noqa: E501
        raise RuntimeError("orbit canonical IDs are not present in representatives")
    return pos


def unfold_reduced_entries(
    structure: OrbitStructure, stored_ids: np.ndarray, values: np.ndarray,
    entry_ids: np.ndarray | None = None, *,
    out: np.ndarray | None = None, chunk: int = ORBIT_CHUNK_ENTRIES,
) -> np.ndarray:
    """Expand orbit-reduced *values* to full-table entries."""
    stored, vals = np.asarray(stored_ids, I64), np.asarray(values)
    n_out = int(structure.n_cases) * int(structure.n_pairs) if entry_ids is None else int(np.asarray(entry_ids).size)  # noqa: E501
    out_arr = np.empty(n_out, vals.dtype) if out is None else out
    ids_all, step = None if entry_ids is None else np.asarray(entry_ids, I64).ravel(), max(1, int(chunk))  # noqa: E501
    for st in range(0, n_out, step):
        ed = min(n_out, st + step)
        rep, sgn = canonicalize_entries(structure, np.arange(st, ed, dtype=I64) if ids_all is None else ids_all[st:ed], chunk=step)  # noqa: E501
        out_arr[st:ed] = sgn.astype(vals.dtype) * vals[_lookup_stored_positions(stored, rep)]  # noqa: E501
    return out_arr


@dataclass(frozen=True)
class ReducedEntryMap:
    """Lazy mapping from full-table entry ids to reduced positions and signs."""

    structure: OrbitStructure
    stored_ids: np.ndarray

    @property
    def n_full_entries(self) -> int:
        """Entries of the full table, ``n_cases * n_pairs``."""
        return int(self.structure.n_cases) * int(self.structure.n_pairs)

    def positions_and_signs(self, entry_ids: np.ndarray, *, chunk: int = ORBIT_CHUNK_ENTRIES):  # noqa: E501
        """Return ``(pos, sign)`` arrays for *entry_ids*."""
        rep, sign = canonicalize_entries(self.structure, entry_ids, chunk=chunk)
        return _lookup_stored_positions(self.stored_ids, rep), sign


def reduced_entry_map(table: Any) -> ReducedEntryMap | None:
    """Return the :class:`ReducedEntryMap` of a reduced *table*, or ``None``."""
    if not bool(getattr(table, "table_data_is_symmetry_reduced", False)) or not hasattr(table, "_get_orbit_structure"):  # noqa: E501
        return None
    if (st := table._get_orbit_structure()) is None:
        return None
    stored = np.asarray(table._get_invariant_entry_ids(), I64)
    return ReducedEntryMap(st, np.sort(stored) if stored.size > 1 and not np.all(stored[:-1] < stored[1:]) else stored)  # noqa: E501


def _validate_bd_dim(dim: int) -> int:
    if (d := int(dim)) not in (2, 3):
        raise ValueError(f"B_d group arithmetic requires dim 2 or 3, got {dim!r}")
    return d


def encode_b_code(perm: Sequence[int], signs: Sequence[int]) -> np.integer:
    r"""Encode a hyperoctahedral element :math:`g = (\pi, s) \in B_d` into 1 byte."""
    pt, st = tuple(int(p) for p in perm), tuple(int(s) for s in signs)
    d = _validate_bd_dim(len(pt))
    if len(st) != d or (pidx := _BD_PERM_TO_IDX[d].get(pt)) is None or any(s not in (-1, 1) for s in st):  # noqa: E501
        raise ValueError(f"invalid (perm, signs) ({pt!r}, {st!r}) for dim={d}")
    return U8((sum(1 << a for a, s in enumerate(st) if s == -1) << (1 if d == 2 else 3)) | pidx)  # noqa: E501


def decode_b_code(b_code: int | np.integer, dim: int) -> tuple[tuple[int, ...], tuple[int, ...]]:  # noqa: E501
    r"""Decode a 1-byte ``b_code`` into ``(perm, signs)`` for :math:`B_d`."""
    d, code = _validate_bd_dim(dim), int(b_code)
    pb, lim = (1, 8) if d == 2 else (3, 64)
    if not (0 <= code < lim):
        raise ValueError(f"invalid B_{d} b_code={code!r}; expected {3 if d == 2 else 6}-bit code")  # noqa: E501
    if (pidx := code & ((1 << pb) - 1)) >= len(_BD_PERMS[d]):
        raise ValueError(f"invalid B_{d} b_code={code!r}; permutation bits {pidx} >= 6")  # noqa: E501
    sm = code >> pb
    return _BD_PERMS[d][pidx], tuple(-1 if (sm & (1 << a)) else 1 for a in range(d))


@lru_cache(maxsize=4)
def _all_b_codes_cached(dim: int) -> np.ndarray:
    d, (pb, np_) = _validate_bd_dim(dim), (1, 2) if int(dim) == 2 else (3, 6)
    c = np.array([(sm << pb) | p for sm in range(1 << d) for p in range(np_)], U8)
    c.setflags(write=False)
    return c


def all_b_codes(dim: int) -> np.ndarray:
    """Return all valid 1-byte ``b_code`` values of :math:`B_d` (8 / 48)."""
    return _all_b_codes_cached(dim).copy()


@lru_cache(maxsize=4)
def _bd_tables(dim: int):
    d, sz = _validate_bd_dim(dim), 8 if int(dim) == 2 else 64
    valid = _all_b_codes_cached(d).tolist()
    perms, signs = np.zeros((sz, d), I8), np.ones((sz, d), I8)
    inv_t, comp_t = np.full(sz, _BD_INVALID_CODE, U8), np.full((sz, sz), _BD_INVALID_CODE, U8)  # noqa: E501
    dec = {c: decode_b_code(c, d) for c in valid}
    inv_p = {c: [p.index(a) for a in range(d)] for c, (p, _) in dec.items()}
    for c, (p, s) in dec.items():
        perms[c], signs[c] = p, s
        inv_t[c] = encode_b_code(inv_p[c], tuple(s[p[k]] for k in range(d)))
    for g, (pg, sg) in dec.items():
        for h, (ph, sh) in dec.items():
            comp_t[g, h] = encode_b_code(
                tuple(ph[pg[k]] for k in range(d)),
                tuple(sg[inv_p[h][j]] * sh[j] for j in range(d)),
            )
    for arr in (comp_t, inv_t, perms, signs):
        arr.setflags(write=False)
    return comp_t, inv_t, perms, signs


def _validate_b_code_array(codes: np.ndarray, dim: int) -> np.ndarray:
    d, arr = _validate_bd_dim(dim), np.asarray(codes)
    if arr.size == 0:
        return arr.astype(U8, copy=False)
    if np.any((arr < 0) | (arr >= (8 if d == 2 else 64))):
        raise ValueError(f"b_code out of range for B_{d}")
    u8 = arr.astype(U8, copy=False)
    if d == 3 and np.any((u8 & U8(7)) >= U8(6)):
        raise ValueError("invalid B_3 b_code with permutation bits >= 6")
    return u8


def b_code_compose(
    g_code: int | np.integer | np.ndarray, h_code: int | np.integer | np.ndarray, dim: int,  # noqa: E501
) -> np.integer | np.ndarray:
    r"""Return the ``b_code`` of the composition :math:`g \circ h \in B_d`."""
    res = _bd_tables(dim)[0][
        _validate_b_code_array(np.asarray(g_code), dim),
        _validate_b_code_array(np.asarray(h_code), dim),
    ]
    return U8(res.item()) if (np.ndim(g_code) == 0 and np.ndim(h_code) == 0) else np.ascontiguousarray(res, U8)  # noqa: E501


def b_code_invert(b_code: int | np.integer | np.ndarray, dim: int) -> np.integer | np.ndarray:  # noqa: E501
    r"""Return the ``b_code`` of the group inverse :math:`g^{-1} \in B_d`."""
    res = _bd_tables(dim)[1][_validate_b_code_array(np.asarray(b_code), dim)]
    return U8(res.item()) if np.ndim(b_code) == 0 else np.ascontiguousarray(res, U8)


def b_code_apply_vector(
    b_code: int | np.integer | np.ndarray,
    vec: Sequence[int | float] | np.ndarray, dim: int | None = None,
) -> np.ndarray:
    r"""Apply :math:`g \in B_d` to a coordinate or offset vector ``vec``."""
    arr = np.asarray(vec)
    d = _validate_bd_dim(arr.shape[-1] if dim is None else dim)
    if arr.shape[-1] != d:
        raise ValueError(f"vec trailing axis {arr.shape[-1]} != dim={d}")
    _, _, ptab, stab = _bd_tables(d)
    codes = _validate_b_code_array(np.asarray(b_code), d)
    if codes.ndim == 0:
        p = ptab[c := int(codes.item())].astype(np.intp)
        return arr[..., p] * stab[c][p]
    if arr.ndim == 1:
        arr = np.broadcast_to(arr, (*codes.shape, d))
    p = ptab[codes].astype(np.intp)
    return np.take_along_axis(arr, p, -1) * np.take_along_axis(stab[codes], p, -1)


def b_code_apply_node_index(
    b_code: int | np.integer | np.ndarray, node_idx: int | np.integer | np.ndarray,
    q_order: int, dim: int, *, inverse: bool = False,
) -> int | np.ndarray:
    r"""Map flat tensor-product node index ``0..q**dim - 1`` under ``b_code``."""
    d, q = _validate_bd_dim(dim), int(q_order)
    if q < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    eff = b_code_invert(b_code, d) if inverse else b_code
    scalar, idx = np.ndim(eff) == 0 and np.ndim(node_idx) == 0, np.asarray(node_idx, I64)  # noqa: E501
    if idx.size and (np.any(idx < 0) or np.any(idx >= q**d)):
        raise ValueError(f"node_idx must lie in [0, {q**d})")
    _, _, ptab, stab = _bd_tables(d)
    w, (bc, bi) = _axis_weights(q, d), np.broadcast_arrays(_validate_b_code_array(np.asarray(eff), d), idx)  # noqa: E501
    dig = (bi[..., None] // w) % q
    fl = np.where(stab[bc] < 0, (q - 1) - dig, dig)
    out = np.sum(np.take_along_axis(fl, ptab[bc].astype(np.intp), -1) * w, -1)
    return int(out.item()) if scalar else out


def b_code_node_permutation(
    b_code: int | np.integer | np.ndarray, q_order: int, dim: int, *, inverse: bool = False  # noqa: E501
) -> np.ndarray:
    """Return the full ``int32`` node-index permutation induced by *b_code*."""
    d, q = _validate_bd_dim(dim), int(q_order)
    if q < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    arg = b_code if np.ndim(b_code) == 0 else np.asarray(b_code)[..., None]
    return np.ascontiguousarray(b_code_apply_node_index(arg, np.arange(q**d, dtype=I64), q, d, inverse=inverse), I32)  # noqa: E501


def canonical_orbit_index_from_vec(canonical_vec: Sequence[int]) -> int:
    """Map a canonical List 1 offset vector to its dense orbit index ``0..6/9``."""
    vec = tuple(int(v) for v in canonical_vec)
    if (idx := _CANONICAL_ORBIT_MAP[_validate_bd_dim(len(vec))].get(vec)) is None:
        raise ValueError(f"not a standard canonical orbit vector: {vec!r}")
    return idx


def _canonical_orbit_indices_from_vecs(canon_vecs: np.ndarray) -> np.ndarray:
    a = -np.asarray(canon_vecs, I64)
    n, d = a.shape
    out = np.full(n, -1, I32)
    out[np.all(a == 0, axis=1)] = 3 * d
    for hi, lo, step, off in ((6, 2, 4, 0), (4, 0, 4, d), (3, 1, 2, 2 * d)):
        m = (a[:, 0] == hi) & np.all((a[:, 1:] == hi) | (a[:, 1:] == lo), axis=1)
        if d == 3:
            m &= a[:, 1] >= a[:, 2]
        out[m] = (off + np.sum(hi - a[m, 1:], axis=1) // step).astype(I32)
    return out


def _offset_vecs_to_canonical_orbits_batch(deltas: np.ndarray):
    arr = np.asarray(deltas, I64)
    if arr.ndim != 2:
        raise ValueError(f"deltas must be 2D (N, dim), got shape {arr.shape}")
    n, d = arr.shape
    _validate_bd_dim(d)
    sm = np.zeros(n, U8)
    for k in range(d):
        sm |= (arr[:, k] > 0).astype(U8) << U8(k)
    ab = [np.abs(arr[:, k]) for k in range(d)]
    if d == 2:
        sw = ab[0] < ab[1]
        cv = np.stack((np.where(sw, -ab[1], -ab[0]), np.where(sw, -ab[0], -ab[1])), 1).astype(I32)  # noqa: E501
        return cv, _canonical_orbit_indices_from_vecs(cv), ((sm << U8(1)) | sw.astype(U8)).astype(U8)  # noqa: E501
    ps = [np.full(n, k, U8) for k in range(3)]
    for i, j in ((0, 1), (1, 2), (0, 1)):
        sw = ab[i] < ab[j]
        ab[i], ab[j] = np.where(sw, ab[j], ab[i]), np.where(sw, ab[i], ab[j])
        ps[i], ps[j] = np.where(sw, ps[j], ps[i]), np.where(sw, ps[i], ps[j])
    cv = np.stack((-ab[0], -ab[1], -ab[2]), 1).astype(I32)
    bc = ((sm << U8(3)) | (ps[0] << U8(1)) | (ps[1] > ps[2]).astype(U8)).astype(U8)
    return cv, _canonical_orbit_indices_from_vecs(cv), bc


def offset_vec_to_canonical_orbit(delta: Sequence[int]) -> tuple[tuple[int, ...], np.integer]:  # noqa: E501
    """Map an integer quarter-box offset to ``(canonical_key, b_code)``."""
    arr = np.asarray(delta, I64).ravel()
    cv, _, bc = _offset_vecs_to_canonical_orbits_batch(arr[None])
    return tuple(int(v) for v in cv[0]), U8(bc[0])


def box_pairs_to_canonical_orbits_batch(
    centers_src: np.ndarray, radii_src: float | np.ndarray,
    centers_tgt: np.ndarray, radii_tgt: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized batch mapping from source/target box pairs to canonical orbits."""
    cs, ct = np.asarray(centers_src, np.float64), np.asarray(centers_tgt, np.float64)
    if cs.ndim != 2 or ct.shape != cs.shape:
        raise ValueError(f"centers must match (N, dim); got {cs.shape}, {ct.shape}")
    _validate_bd_dim(cs.shape[1])
    rs = np.broadcast_to(np.asarray(radii_src, np.float64), (cs.shape[0],))
    rt = np.broadcast_to(np.asarray(radii_tgt, np.float64), (cs.shape[0],))
    if np.any(~np.isfinite(rs) | (rs <= 0.0)) or np.any(~np.isfinite(rt) | (rt <= 0.0)):  # noqa: E501
        raise ValueError("radii_src and radii_tgt must be finite and positive")
    return _offset_vecs_to_canonical_orbits_batch(np.rint((ct - cs) * (2.0 / rs[:, None])).astype(I64))  # noqa: E501


def box_pair_to_canonical_orbit(
    center_src: Sequence[float] | np.ndarray, radius_src: float,
    center_tgt: Sequence[float] | np.ndarray, radius_tgt: float,
) -> tuple[tuple[int, ...], np.integer]:
    """Map a source/target box pair to ``(canonical_orbit_key, b_code)``."""
    cs, ct = np.asarray(center_src, np.float64).ravel(), np.asarray(center_tgt, np.float64).ravel()  # noqa: E501
    cv, _, bc = box_pairs_to_canonical_orbits_batch(cs[None], float(radius_src), ct[None], float(radius_tgt))  # noqa: E501
    return tuple(int(v) for v in cv[0]), U8(bc[0])


def grid_coords_to_morton_code(
    coords: Sequence[int] | np.ndarray, dim: int | None = None
) -> int | np.ndarray:
    """Interleave non-negative integer grid coordinates into a Morton code."""
    arr = np.asarray(coords, I64)
    d = _validate_bd_dim(arr.shape[-1] if dim is None else dim)
    if arr.shape[-1] != d or (arr.size and np.any(arr < 0)):
        raise ValueError(f"invalid non-negative coords for dim={d}")
    nb, out = max(1, (int(np.max(arr)) if arr.size else 0).bit_length()), np.zeros(arr.shape[:-1], I64)  # noqa: E501
    for bit in range(nb):
        for ax in range(d):
            out |= ((arr[..., ax] >> bit) & 1) << (d * bit + ax)
    return int(out.item()) if arr.ndim == 1 else out


def morton_code_to_grid_coords(
    morton_code: int | np.integer | np.ndarray, dim: int, bits: int = 21
) -> np.ndarray:
    """De-interleave a Z-order Morton code (or array) into grid coordinates."""
    d, nb, code = _validate_bd_dim(dim), int(bits), np.asarray(morton_code, I64)
    if nb < 1 or (code.size and np.any(code < 0)):
        raise ValueError("Morton codes must be non-negative and bits >= 1")
    out = np.zeros((*code.shape, d), I64)
    for bit in range(nb):
        for ax in range(d):
            out[..., ax] |= ((code >> (d * bit + ax)) & 1) << bit
    return out.reshape(d) if np.ndim(morton_code) == 0 else out


def morton_box_pairs_to_canonical_orbits_batch(
    coords_src: np.ndarray, levels_src: np.ndarray | int,
    coords_tgt: np.ndarray, levels_tgt: np.ndarray | int,
    *, dim: int | None = None, is_morton_code: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized pure-integer canonical orbit addressing from dyadic coords."""
    if is_morton_code:
        if dim is None:
            raise ValueError("dim must be provided when is_morton_code=True")
        d = _validate_bd_dim(dim)
        ns, nt = morton_code_to_grid_coords(np.asarray(coords_src, I64), d), morton_code_to_grid_coords(np.asarray(coords_tgt, I64), d)  # noqa: E501
    else:
        ns, nt = np.asarray(coords_src, I64), np.asarray(coords_tgt, I64)
        if ns.ndim != 2 or nt.shape != ns.shape:
            raise ValueError("coords_src and coords_tgt must match shape (N, dim)")
        _validate_bd_dim(ns.shape[1] if dim is None else dim)
    n = ns.shape[0]
    dl = np.broadcast_to(np.asarray(levels_tgt, I64), (n,)) - np.broadcast_to(np.asarray(levels_src, I64), (n,))  # noqa: E501
    if np.any(dl > 1):
        raise ValueError("level_tgt - level_src > 1 is not an integer offset")
    return _offset_vecs_to_canonical_orbits_batch(((2 * nt + 1) << (1 - dl)[:, None]) - ((2 * ns + 1) << 1))  # noqa: E501


def morton_box_pair_to_canonical_orbit(
    coords_src: Sequence[int] | int | np.integer, level_src: int,
    coords_tgt: Sequence[int] | int | np.integer, level_tgt: int,
    *, dim: int | None = None, is_morton_code: bool = False,
) -> tuple[tuple[int, ...], np.integer]:
    """Pure-integer canonical orbit addressing from dyadic or Morton coords."""
    cs = np.array([int(coords_src)], I64) if is_morton_code else np.asarray(coords_src, I64).ravel()[None]  # type: ignore[arg-type]  # noqa: E501
    ct = np.array([int(coords_tgt)], I64) if is_morton_code else np.asarray(coords_tgt, I64).ravel()[None]  # type: ignore[arg-type]  # noqa: E501
    cv, _, bc = morton_box_pairs_to_canonical_orbits_batch(cs, int(level_src), ct, int(level_tgt), dim=dim, is_morton_code=is_morton_code)  # noqa: E501
    return tuple(int(v) for v in cv[0]), U8(bc[0])


def b_code_covariant_component_action(
    b_code: int | np.integer, component: Sequence[int], dim: int, *, symmetric: bool = False  # noqa: E501
) -> tuple[tuple[int, ...], int]:
    """Apply the covariant :math:`B_d` action to a derivative multi-index."""
    d = _validate_bd_dim(dim)
    perm, signs = decode_b_code(b_code, d)
    inv_p, comp = [perm.index(a) for a in range(d)], tuple(int(a) for a in component)
    if any(not (0 <= ax < d) for ax in comp):
        raise ValueError(f"component axis out of range for dim={d}: {comp!r}")
    mapped = tuple(inv_p[ax] for ax in comp)
    return (tuple(sorted(mapped)) if symmetric else mapped), int(math.prod(signs[a] for a in comp))  # noqa: E501


def _canonical_covariant_component_and_perm(component: Sequence[int], dim: int, *, symmetric: bool = True):  # noqa: E501
    d, comp, ones = _validate_bd_dim(dim), tuple(int(a) for a in component), (1,) * int(dim)  # noqa: E501
    return min(
        (b_code_covariant_component_action((c := U8(encode_b_code(p, ones))), comp, d, symmetric=symmetric)[0], c)  # noqa: E501
        for p in _BD_PERMS[d]
    )


@dataclass(frozen=True)
class CovariantDerivativeOrbitSpec:
    r"""Specification of a :math:`B_d`-covariant derivative/tensor table family."""

    dim: int
    order: int
    symmetric: bool = True

    def __post_init__(self) -> None:
        _validate_bd_dim(self.dim)
        if int(self.order) < 0:
            raise ValueError(f"order must be non-negative, got {self.order!r}")

    @property
    def full_components(self) -> tuple[tuple[int, ...], ...]:
        """All :math:`d^{\\mathrm{order}}` ordered Cartesian components."""
        return ((),) if self.order == 0 else tuple(product(range(self.dim), repeat=self.order))  # noqa: E501

    @property
    def components(self) -> tuple[tuple[int, ...], ...]:
        """All distinct components (sorted ascending when symmetric)."""
        return self.full_components if (not self.symmetric or self.order == 0) else tuple(dict.fromkeys(tuple(sorted(c)) for c in self.full_components))  # noqa: E501

    @property
    def canonical_components(self) -> tuple[tuple[int, ...], ...]:
        """Minimal set of :math:`S_d`-inequivalent canonical component tuples."""
        return tuple(sorted({_canonical_covariant_component_and_perm(c, self.dim, symmetric=self.symmetric)[0] for c in self.components}))  # noqa: E501

    def compression_factor(self, *, full_matrix: bool = False) -> float:
        """Ratio of total components to stored canonical components."""
        return float(len(self.full_components if full_matrix else self.components)) / float(len(self.canonical_components))  # noqa: E501

    def component_to_canonical(self, component: Sequence[int]) -> tuple[tuple[int, ...], np.integer]:  # noqa: E501
        """Map *component* to ``(canonical_component, pure_perm_b_code)``."""
        comp = tuple(int(a) for a in component)
        if len(comp) != self.order:
            raise ValueError(f"expected length {self.order}, got {comp!r}")
        return _canonical_covariant_component_and_perm(comp, self.dim, symmetric=self.symmetric)  # noqa: E501

    def pair_to_canonical_orbit(
        self, delta: Sequence[int], component: Sequence[int], *,
        preserve_canonical_component_order: bool = True,
    ) -> tuple[tuple[int, ...], tuple[int, ...], np.integer, int]:
        """Map ``(delta, component)`` to ``(canon_comp, canon_vec, code, sign)``."""
        d, cvec, comp = self.dim, [int(v) for v in delta], tuple(int(a) for a in component)  # noqa: E501
        if len(cvec) != d or len(comp) != self.order:
            raise ValueError(f"invalid lengths for dim={d}, order={self.order}")
        cc, _ = self.component_to_canonical(comp)
        signs = tuple(-1 if v > 0 else 1 for v in cvec)
        best: tuple[Any, tuple[int, ...], np.integer, int] | None = None
        for perm in _BD_PERMS[d]:
            code = encode_b_code(perm, signs)
            mapped, sgn = b_code_covariant_component_action(code, comp, d)
            if mapped != cc and not (self.symmetric and tuple(sorted(mapped)) == cc):
                continue
            mvec = tuple(signs[perm[k]] * cvec[perm[k]] for k in range(d))
            key = ((0 if (not preserve_canonical_component_order or mapped == cc) else 1, *mvec), perm)  # noqa: E501
            if best is None or key < best[0]:
                best = (key, mvec, code, int(sgn))
        assert best is not None
        return cc, best[1], best[2], best[3]

    def case_map_for_component(
        self, component: Sequence[int], gallery_vecs: Sequence[Sequence[int]],
        case_encode: Callable[[Sequence[int]], int], case_indices: np.ndarray,
    ) -> tuple[tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]:
        """Precompute ``(canon_comp, canon_case_ids, b_codes, cov_signs)``."""
        n = len(gallery_vecs)
        cids, bcs, sgns, cc = np.empty(n, I32), np.empty(n, U8), np.empty(n, I8), ()
        for cid, vec in enumerate(gallery_vecs):
            cc, cvec, bc, sgn = self.pair_to_canonical_orbit(vec, component)
            cids[cid], bcs[cid], sgns[cid] = int(case_indices[case_encode(cvec)]), bc, I8(sgn)  # noqa: E501
        return cc, cids, bcs, sgns


def _extract_single_case_matrix(table: Any, case_id: int, out_dtype: np.dtype):
    n_q, n_p = int(table.n_q_points), int(table.n_pairs)
    ids = I64(case_id) * I64(n_p) + np.arange(n_p, dtype=I64)
    if not bool(getattr(table, "table_data_is_symmetry_reduced", False)):
        return np.asarray(table.data[ids], out_dtype).reshape(n_q, n_q)
    if hasattr(table, "_get_orbit_structure") and (st := table._get_orbit_structure()) is not None:  # noqa: E501
        rids, rvals = table.get_reduced_table_data()
        return np.asarray(unfold_reduced_entries(st, rids, rvals, ids), out_dtype).reshape(n_q, n_q)  # noqa: E501
    info = table._get_orbit_canonical_info()
    return (np.asarray(info["canonical_scales"][ids], out_dtype) * np.asarray(table.get_entry_data_for_full_indices(np.asarray(info["canonical_entry_ids"][ids], I64)), out_dtype)).reshape(n_q, n_q)  # noqa: E501


def reconstruct_derivative_case(
    canonical_tables: Any, component: Sequence[int], case_id: int, *,
    spec: CovariantDerivativeOrbitSpec | None = None, symmetric: bool = True,
    out_dtype: np.dtype | type | None = None,
) -> np.ndarray:
    """Reconstruct the ``(n_q, n_q)`` matrix of *component* at *case_id*."""
    comp, is_d = tuple(int(a) for a in component), isinstance(canonical_tables, dict)
    sample = next(iter(canonical_tables.values())) if is_d else canonical_tables
    dim, q = int(sample.dim), int(sample.quad_order)
    eff = CovariantDerivativeOrbitSpec(dim, len(comp), symmetric) if spec is None else spec  # noqa: E501
    cc, cvec, bc, sgn = eff.pair_to_canonical_orbit(sample.interaction_case_vecs[int(case_id)], comp)  # noqa: E501
    tbl = canonical_tables[cc] if is_d else canonical_tables
    dt = np.dtype(tbl.dtype if out_dtype is None else out_dtype)
    m_c = _extract_single_case_matrix(tbl, int(tbl.case_indices[tbl.case_encode(cvec)]), dt)  # noqa: E501
    fwd = b_code_node_permutation(bc, q, dim)
    out = m_c[np.ix_(fwd, fwd)]
    return np.ascontiguousarray(-out if sgn < 0 else out, dt)


def _case_arithmetic_axis_descriptors(case_vec, *, axis_groups=None, direction_signs=None):  # noqa: E501
    cvec = [int(v) for v in case_vec]
    dim = len(cvec)
    groups = (tuple(range(dim)),) if axis_groups is None else tuple(tuple(int(a) for a in g) for g in axis_groups)  # noqa: E501
    dsigns = (0,) * dim if direction_signs is None else tuple(int(x) for x in direction_signs)  # noqa: E501
    aperm, asgn, agrp, next_g, active, inactive = [0] * dim, [0] * dim, [0] * dim, 0, [], []  # noqa: E501
    for g in groups:
        oa = tuple(sorted(g))
        na = sum(1 for a in oa if dsigns[a] != 0)
        if na and na != len(oa):
            raise ValueError("directional arithmetic groups cannot mix active axes")
        (active if na else inactive).append(oa)
    if active:
        s_act, popts = tuple(sorted(a for g in active for a in g)), [tuple(permutations(g)) for g in active]  # noqa: E501

        def _cand(ls: int, permuted):
            pm = {oa: ia for og, pg in zip(active, permuted, strict=True) for oa, ia in zip(og, pg, strict=True)}  # noqa: E501
            sm = {oa: ls * dsigns[oa] * dsigns[ia] for oa, ia in pm.items()}
            return (tuple(cvec[pm[a]] * sm[a] for a in s_act), tuple(pm[a] for a in s_act)), pm, sm  # noqa: E501

        _, bp, bs = min((_cand(ls, pg) for ls in (-1, 1) for pg in product(*popts)), key=lambda c: c[0])  # noqa: E501
        for oa in s_act:
            aperm[oa], asgn[oa], agrp[oa], next_g = bp[oa], bs[oa], next_g, next_g + 1  # noqa: E501
    for out_ax in inactive:
        last_abs, cg = None, next_g - 1
        for oa, ia in zip(out_ax, sorted(out_ax, key=lambda a: (-abs(cvec[a]), a)), strict=True):  # noqa: E501
            if last_abs != abs(val := cvec[ia]):
                cg, last_abs = cg + 1, abs(val)
            aperm[oa], asgn[oa], agrp[oa] = ia, (-1 if val > 0 else (1 if val < 0 else 0)), cg  # noqa: E501
        next_g = cg + 1
    return np.array(aperm, U8), np.array(asgn, I8), np.array(agrp, U8)


def _canonical_case_from_axis_descriptors(case_vec, axis_perm, axis_sign) -> list[int]:  # noqa: E501
    return [0 if int(s) == 0 else int(case_vec[int(ia)]) * int(s) for ia, s in zip(axis_perm, axis_sign, strict=True)]  # noqa: E501


def _kernel_axis_preserving_arithmetic_symmetry(table: Any, reconstruction_maps: dict[str, Any]):  # noqa: E501
    dim, fixed, spow, dsigns = int(table.dim), set(), np.zeros(int(table.dim), U8), np.zeros(int(table.dim), I8)  # noqa: E501
    d_ax, d_pow, d_vec, d_grp, knl = -1, U8(0), None, np.full(dim, -1, np.int16), table.integral_knl  # noqa: E501
    while knl is not None:
        cn = knl.__class__.__name__
        if cn in {"AxisTargetDerivative", "AxisSourceDerivative"}:
            if not (0 <= (ax := int(knl.axis)) < dim):
                return None
            fixed.add(ax)
            spow[ax] ^= U8(1)
        elif cn == "DirectionalSourceDerivative":
            raw = getattr(knl, "_volumential_source_direction", None)
            if raw is None or (sd := np.asarray(raw, np.float64).ravel()).shape != (dim,):  # noqa: E501
                return None
            d_pow ^= U8(1)
            if d_vec is not None:
                if not np.allclose(sd, d_vec):
                    return None
            else:
                if not (act := tuple(int(a) for a in np.flatnonzero(np.abs(sd) > 100 * np.finfo(np.float64).eps))):  # noqa: E501
                    return None
                dsigns[list(act)] = np.sign(sd[list(act)]).astype(I8)
                abs_g: list[float] = []
                for ax in act:
                    av = abs(float(sd[ax]))
                    gid = next((i for i, ga in enumerate(abs_g) if np.isclose(av, ga)), len(abs_g))  # noqa: E501
                    if gid == len(abs_g):
                        abs_g.append(av)
                    d_grp[ax] = gid
                d_ax, d_vec = act[0], sd.copy()
        elif not hasattr(knl, "inner_kernel"):
            break
        knl = getattr(knl, "inner_kernel", None)
    agroups: list[tuple[int, ...]] = []
    for gid in [int(g) for g in sorted(np.unique(d_grp)) if g >= 0] + [-1]:
        gax = [a for a in range(dim) if int(d_grp[a]) == gid]
        agroups.extend((a,) for a in gax if a in fixed)
        if free := tuple(a for a in gax if a not in fixed):
            agroups.append(free)

    def _dir_ls(st, pt):
        ls = None
        for oa, ia in enumerate(pt):
            od, id_ = int(dsigns[oa]), int(dsigns[ia])
            if od == 0 or id_ == 0:
                if od != id_:
                    return None
                continue
            cand = st[ia] * od * id_
            if int(d_grp[oa]) != int(d_grp[ia]) or (ls is not None and cand != ls):
                return None
            ls = cand
        return ls

    expected = {
        (st, pt, int((ls if d_pow else 1) * math.prod(st[a] for a in range(dim) if spow[a])))  # noqa: E501
        for st in product((-1, 1), repeat=dim)
        for pt in permutations(range(dim))
        if not any(pt[a] != a for a in fixed)
        and (ls := (1 if d_vec is None else _dir_ls(st, pt))) is not None
    }
    if (sigs := reconstruction_maps.get("transform_signatures")) is None:
        return None
    ts_a = np.asarray(reconstruction_maps["transform_signs"], I8)
    actual = {(tuple(int(v) for v in st), tuple(int(v) for v in pt), int(ts)) for (st, pt), ts in zip(sigs, ts_a, strict=True)}  # noqa: E501
    if actual != expected or len(actual) != len(sigs):
        return None
    return {
        "axis_groups": tuple(agroups), "axis_sign_power": spow,
        "axis_direction_signs": dsigns, "direction_sign_axis": int(d_ax if d_pow else -1),  # noqa: E501
    }


def _canonicalize_arithmetic_entry_axes(
    case_id: int, source_mode_id: int, target_point_id: int, *,
    case_axis_perm, case_axis_sign, case_axis_group,
    axis_sign_power=None, axis_direction_signs=None,
    direction_sign_axis: int = -1, q_order: int, dim: int,
):
    d, q = int(dim), int(q_order)
    sp = np.zeros(d, U8) if axis_sign_power is None else axis_sign_power
    ds = np.zeros(d, I8) if axis_direction_signs is None else axis_direction_signs
    s_r, t_r = _decode_mode_axes(source_mode_id, q, d), _decode_mode_axes(target_point_id, q, d)  # noqa: E501
    so, to, grps, asgs, sgn = [], [], [], [], 1
    for oa in range(d):
        ia, asg = int(case_axis_perm[case_id, oa]), int(case_axis_sign[case_id, oa])
        sa, ta, app = s_r[ia], t_r[ia], 1
        if asg < 0 or (asg == 0 and (q - 1 - sa, q - 1 - ta) < (sa, ta)):
            sa, ta, app = q - 1 - sa, q - 1 - ta, -1
        if int(sp[ia]):
            sgn *= app
        if int(direction_sign_axis) == oa:
            sgn *= app * int(ds[ia]) * int(ds[oa])
        so.append(sa)
        to.append(ta)
        grps.append(int(case_axis_group[case_id, oa]))
        asgs.append(asg)
    return so, to, grps, asgs, sgn


def _evaluate_arithmetic_orbit_entry(
    case_id: int, source_mode_id: int, target_point_id: int, *,
    case_orbit_ranks: np.ndarray, **kw: Any,
) -> tuple[int, int]:
    s_ax, t_ax, grp, _, sgn = _canonicalize_arithmetic_entry_axes(case_id, source_mode_id, target_point_id, **kw)  # noqa: E501
    dim, q_order = int(kw["dim"]), int(kw["q_order"])
    if dim not in _SORT_NET:
        raise NotImplementedError("scalar arithmetic ORBIT supports dim 2 or 3")
    for i, j in _SORT_NET[dim]:
        if grp[i] == grp[j] and (s_ax[j], t_ax[j]) < (s_ax[i], t_ax[i]):
            s_ax[i], s_ax[j], t_ax[i], t_ax[j] = s_ax[j], s_ax[i], t_ax[j], t_ax[i]
    n_q = q_order**dim
    return int(int(case_orbit_ranks[case_id]) * n_q * n_q + _encode_mode_axes(s_ax, q_order) * n_q + _encode_mode_axes(t_ax, q_order)), int(sgn)  # noqa: E501


def _rank_multiset(values: Sequence[int], alphabet_size: int) -> int:
    arr = np.asarray(values, I64)[None]
    return int(_lex_multiset_rank(arr, int(alphabet_size))[0]) if arr.size else 0


def _compact_arithmetic_case_value_count(case_axis_sign, case_axis_group, q_order) -> int:  # noqa: E501
    grps = _axis_code_groups(np.asarray(case_axis_group, I64), np.asarray(case_axis_sign, I8), int(q_order))  # noqa: E501
    return int(math.prod(_comb(a + len(ax) - 1, len(ax)) for ax, a in grps))


def _evaluate_compact_arithmetic_orbit_entry(
    case_id: int, source_mode_id: int, target_point_id: int, **kw: Any
) -> tuple[int, int]:
    d, q = int(kw["dim"]), int(kw["q_order"])
    sp, ds = kw.get("axis_sign_power"), kw.get("axis_direction_signs")
    keys = ("case_orbit_ranks", "case_value_offsets", "case_axis_perm", "case_axis_sign", "case_axis_group")  # noqa: E501
    ids, sgns = evaluate_case_compact_arithmetic_entries(
        int(case_id),
        s_raw=np.asarray(_decode_mode_axes(source_mode_id, q, d), I32).reshape(1, 1, d),  # noqa: E501
        t_raw=np.asarray(_decode_mode_axes(target_point_id, q, d), I32).reshape(1, 1, d),  # noqa: E501
        **{k: np.asarray(kw[k]) for k in keys},
        axis_sign_power=np.zeros(d, U8) if sp is None else np.asarray(sp),
        axis_direction_signs=np.zeros(d, I8) if ds is None else np.asarray(ds),
        direction_sign_axis=int(kw.get("direction_sign_axis", -1)), q_order=q, dim=d,
    )
    return int(ids[0, 0]), int(sgns[0, 0])


def _entry_has_odd_reconstruction_stabilizer(case_id, source_mode_id, target_point_id, reconstruction_maps) -> bool:  # noqa: E501
    return bool(_odd_stabilizer_mask(case_id, np.array([int(source_mode_id)], I64), np.array([int(target_point_id)], I64), reconstruction_maps)[0])  # noqa: E501


def build_arithmetic_case_metadata(
    table: Any, arithmetic_symmetry: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Build per-case arithmetic ORBIT descriptors for *table*, or ``None``."""
    dim, nc = int(table.dim), int(table.n_cases)
    if arithmetic_symmetry is None:
        agroups, dax, spow, dsgn = None, -1, np.zeros(dim, U8), np.zeros(dim, I8)
    else:
        agroups, dax = arithmetic_symmetry["axis_groups"], int(arithmetic_symmetry["direction_sign_axis"])  # noqa: E501
        spow, dsgn = np.asarray(arithmetic_symmetry["axis_sign_power"], U8), np.asarray(arithmetic_symmetry["axis_direction_signs"], I8)  # noqa: E501
    cvecs = np.asarray(table.interaction_case_vecs, I32)
    cp, cs, cg, cv = np.empty((nc, dim), U8), np.empty((nc, dim), I8), np.empty((nc, dim), U8), np.empty((nc, dim), I64)  # noqa: E501
    for cid, vec in enumerate(cvecs):
        p, s, g = _case_arithmetic_axis_descriptors(vec, axis_groups=agroups, direction_signs=dsgn)  # noqa: E501
        cp[cid], cs[cid], cg[cid], cv[cid] = p, s, g, np.where(s == 0, 0, vec[p] * s)
    uniq, ranks_i = np.unique(table.case_indices[_encode_case_vecs(table, cv)].astype(I32), return_inverse=True)  # noqa: E501
    if len(uniq) > np.iinfo(np.uint16).max:
        return None
    cnts = np.array([_compact_arithmetic_case_value_count(cs[c], cg[c], table.quad_order) for c in uniq.tolist()], I64)  # noqa: E501
    offs = np.zeros(len(uniq) + 1, I64)
    offs[1:] = np.cumsum(cnts, dtype=I64)
    if offs[-1] > np.iinfo(I32).max:
        return None
    return {
        "canonical_case_ids": uniq.astype(I32), "case_orbit_ranks": ranks_i.astype(np.uint16),  # noqa: E501
        "case_axis_perm": cp, "case_axis_sign": cs, "case_axis_group": cg,
        "case_value_offsets": offs.astype(I32), "case_value_offsets_i64": offs,
        "axis_sign_power": spow, "axis_direction_signs": dsgn,
        "direction_sign_axis": dax, "n_compact_entries": int(offs[-1]),
    }


def enumerate_scalar_arithmetic_representatives(table: Any, metadata: dict[str, Any]) -> np.ndarray:  # noqa: E501
    """List the full-table entry id of each compact arithmetic representative."""
    q, dim = int(table.quad_order), int(table.dim)
    w, cids = _axis_weights(q, dim), np.asarray(metadata["canonical_case_ids"], I32)
    csgn, cgrp = np.asarray(metadata["case_axis_sign"], I8), np.asarray(metadata["case_axis_group"], U8)  # noqa: E501
    offs, eids = np.asarray(metadata["case_value_offsets_i64"], I64), np.empty(int(metadata["n_compact_entries"]), I64)  # noqa: E501
    for rk, cid_raw in enumerate(cids.tolist()):
        cid = int(cid_raw)
        vals = _grouped_case_entry_ids(cid, q, int(table.n_q_points), int(table.n_pairs), w, _axis_code_groups(cgrp[cid], csgn[cid], q))  # noqa: E501
        eids[int(offs[rk]) : int(offs[rk]) + vals.size] = vals
    return eids


def evaluate_case_compact_arithmetic_entries(
    case_id: int, *, s_raw: np.ndarray, t_raw: np.ndarray,
    case_orbit_ranks: np.ndarray, case_value_offsets: np.ndarray,
    case_axis_perm: np.ndarray, case_axis_sign: np.ndarray,
    case_axis_group: np.ndarray, axis_sign_power: np.ndarray,
    axis_direction_signs: np.ndarray, direction_sign_axis: int,
    q_order: int, dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized compact arithmetic ORBIT mapping for pairs of *case_id*."""
    shape = (int(s_raw.shape[0]), int(t_raw.shape[1]))
    perm, sgn, grp = case_axis_perm[case_id], case_axis_sign[case_id], case_axis_group[case_id]  # noqa: E501
    pcodes, esign = [], np.ones(shape, I8)
    for oa in range(dim):
        ia, asg = int(perm[oa]), int(sgn[oa])
        sa, ta = np.broadcast_to(s_raw[:, :, ia], shape), np.broadcast_to(t_raw[:, :, ia], shape)  # noqa: E501
        if asg < 0:
            sa, ta, app = (q_order - 1) - sa, (q_order - 1) - ta, I8(-1)
        elif asg == 0:
            sf, tf = (q_order - 1) - sa, (q_order - 1) - ta
            fl = (sf < sa) | ((sf == sa) & (tf < ta))
            sa, ta, app = np.where(fl, sf, sa), np.where(fl, tf, ta), np.where(fl, I8(-1), I8(1))  # noqa: E501
        else:
            app = I8(1)
        if int(axis_sign_power[ia]):
            esign = (esign * app).astype(I8, copy=False)
        if direction_sign_axis == oa:
            esign = (esign * app * I8(int(axis_direction_signs[ia]) * int(axis_direction_signs[oa]))).astype(I8, copy=False)  # noqa: E501
        pcodes.append((sa * q_order + ta).astype(I64))
    rank = np.zeros(shape, I64)
    for g_ax, alpha in _axis_code_groups(grp, sgn, q_order):
        if (k := len(g_ax)) > 3:
            raise NotImplementedError("arithmetic ORBIT supports dim 2 or 3")
        vals = np.sort(np.stack([pcodes[a] for a in g_ax], -1), -1).reshape(-1, k)
        rank = rank * _comb(alpha + k - 1, k) + _lex_multiset_rank(vals, alpha).reshape(shape)  # noqa: E501
    return int(case_value_offsets[int(case_orbit_ranks[case_id])]) + rank, esign


def _window_rows(n_q: int, window: int) -> int:
    return max(1, int(window) // max(1, int(n_q)))


def _distinct_count(ids: np.ndarray, *, chunk: int = ORBIT_BLOCK_WINDOW_ENTRIES) -> int:  # noqa: E501
    flat = np.asarray(ids).ravel()
    if (n := int(flat.size)) <= 1:
        return n
    step = max(1, int(chunk))
    bnds = [(s, min(n, s + step)) for s in range(1, n, step)]
    if all(np.all(flat[a:b] > flat[a - 1 : b - 1]) for a, b in bnds):
        return n
    ord_ = np.sort(flat)
    return 1 + sum(int(np.count_nonzero(ord_[a:b] != ord_[a - 1 : b - 1])) for a, b in bnds)  # noqa: E501


def _representative_reader(table: Any, table_entry_ids: Any, table_entry_scales: Any):  # noqa: E501
    n_p, n_q = int(table.n_pairs), int(table.n_q_points)
    if table_entry_ids is not None:
        rids = np.asarray(table._get_orbit_canonical_info()["entry_ids"], I64)
        pos, sc = np.asarray(table_entry_ids, I32), np.real(np.asarray(table_entry_scales)).astype(I8)  # noqa: E501
        return lambda c, s0, s1: (rids[pos[c * n_p + s0 * n_q : c * n_p + s1 * n_q]], sc[c * n_p + s0 * n_q : c * n_p + s1 * n_q])  # noqa: E501
    if hasattr(table, "_get_orbit_structure") and (st := table._get_orbit_structure()) is not None:  # noqa: E501
        return lambda c, s0, s1: _fold_case_rows(st, c, s0, s1)
    info = table._get_orbit_canonical_info()
    cids, csgn = np.asarray(info["canonical_entry_ids"], I64), np.real(np.asarray(info["canonical_scales"])).astype(I8)  # noqa: E501
    return lambda c, s0, s1: (cids[c * n_p + s0 * n_q : c * n_p + s1 * n_q], csgn[c * n_p + s0 * n_q : c * n_p + s1 * n_q])  # noqa: E501


def _odd_stabilizer_mask(case_id: int, source_ids, target_ids, reconstruction_maps):
    tcm, tqm = np.asarray(reconstruction_maps["transform_case_map"]), np.asarray(reconstruction_maps["transform_qpoint_map"])  # noqa: E501
    cands = np.flatnonzero((np.asarray(reconstruction_maps["transform_signs"]) < 0) & (tcm[:, int(case_id)] == int(case_id)))  # noqa: E501
    if cands.size == 0:
        return np.zeros(len(source_ids), bool)
    qm = tqm[cands]
    return np.any((qm[:, source_ids] == source_ids[None]) & (qm[:, target_ids] == target_ids[None]), 0)  # noqa: E501


def _pack_arithmetic_reconstruction_dict(
    *, kind: str, meta: dict[str, Any], layout_entry_ids: np.ndarray,
    layout_entry_scales: np.ndarray, n_pairs: int,
    representative_entry_count: int, sign_convention_conflict_count: int,
) -> dict[str, Any]:
    dtypes = (
        ("case_orbit_ranks", np.uint16), ("case_axis_perm", U8),
        ("case_axis_sign", I8), ("case_axis_group", U8), ("axis_sign_power", U8),
        ("case_value_offsets", I32), ("axis_direction_signs", I8),
    )
    arrs, dax = {k: np.asarray(meta[k], dt) for k, dt in dtypes}, int(meta["direction_sign_axis"])  # noqa: E501
    nb = sum(v.nbytes for k, v in arrs.items() if k != "axis_direction_signs" or dax >= 0)  # noqa: E501
    norb, unused = int(arrs["case_value_offsets"].size - 1), int(np.count_nonzero(layout_entry_ids < 0))  # noqa: E501
    used = layout_entry_ids[layout_entry_ids >= 0] if unused else layout_entry_ids
    dist = _distinct_count(used)
    return {
        "kind": kind, **arrs, "direction_sign_axis": dax,
        "layout_entry_ids": layout_entry_ids, "layout_entry_scales": layout_entry_scales,  # noqa: E501
        "n_case_orbits": norb, "metadata_bytes": int(nb),
        "dense_arithmetic_layout_entry_count": int(norb * n_pairs),
        "compact_value_entry_count": len(layout_entry_ids),
        "representative_entry_count": int(representative_entry_count),
        "distinct_layout_entry_count": dist,
        "duplicate_layout_entry_count": int(len(used) - dist),
        "unused_layout_entry_count": unused,
        "sign_convention_conflict_count": int(sign_convention_conflict_count),
    }


def _build_arithmetic_orbit_reconstruction(
    table: Any, table_entry_ids: Any = None, table_entry_scales: Any = None, *,
    window: int = ORBIT_BLOCK_WINDOW_ENTRIES,
) -> dict[str, Any] | None:
    if (
        not hasattr(table, "_get_orbit_reconstruction_maps")
        or not bool(getattr(table, "table_data_is_symmetry_reduced", False))
        or table.dim not in (2, 3) or table.n_q_points > np.iinfo(np.uint16).max
    ):
        return None
    rm = table._get_orbit_reconstruction_maps()
    sym = _kernel_axis_preserving_arithmetic_symmetry(table, rm)
    if sym is None or (meta := build_arithmetic_case_metadata(table, sym)) is None:
        return None
    nc = meta["n_compact_entries"]
    lids, lsc_a, conflicts = np.full(nc, -1, I64), np.ones(nc, I8), 0
    read = _representative_reader(table, table_entry_ids, table_entry_scales)
    rcnt = len(table._get_invariant_entry_ids()) if (table_entry_ids is None and hasattr(table, "_get_invariant_entry_ids")) else len(table._get_orbit_canonical_info()["entry_ids"])  # noqa: E501
    q, dim, n_q = int(table.quad_order), int(table.dim), int(table.n_q_points)
    axes_raw = _decode_mode_axes_cached(n_q, q, dim)
    t_raw, step = axes_raw[None], _window_rows(n_q, window)
    mk = ("case_orbit_ranks", "case_value_offsets", "case_axis_perm", "case_axis_sign", "case_axis_group", "axis_sign_power", "axis_direction_signs")  # noqa: E501
    ek: dict[str, Any] = {k: meta[k] for k in mk} | {
        "direction_sign_axis": int(meta["direction_sign_axis"])
    }
    for cid in range(int(table.n_cases)):
        for s0 in range(0, n_q, step):
            s1 = min(n_q, s0 + step)
            r2d, s2d = evaluate_case_compact_arithmetic_entries(cid, s_raw=axes_raw[s0:s1, None], t_raw=t_raw, q_order=q, dim=dim, **ek)  # noqa: E501
            rows, (rids, rsgn) = r2d.ravel(), read(cid, s0, s1)
            lsc = (rsgn * s2d.ravel()).astype(I8, copy=False)
            if np.any(lids[rows] < 0):
                ur, fi = np.unique(rows, return_index=True)
                nm = lids[ur] < 0
                lids[ur[nm]], lsc_a[ur[nm]] = rids[fi[nm]], lsc[fi[nm]]
            if np.any(lids[rows] != rids):
                raise RuntimeError("arithmetic ORBIT row layout is inconsistent")
            if (mm := np.flatnonzero(lsc_a[rows] != lsc)).size > 0:
                pids = mm + s0 * n_q
                if not np.all(_odd_stabilizer_mask(cid, pids // n_q, pids % n_q, rm)):  # noqa: E501
                    raise RuntimeError("arithmetic ORBIT row sign layout is inconsistent")  # noqa: E501
                conflicts += int(mm.size)
    has_s = bool(np.any(meta["axis_sign_power"])) or int(meta["direction_sign_axis"]) >= 0  # noqa: E501
    return _pack_arithmetic_reconstruction_dict(
        kind="signed-arithmetic-orbit" if has_s else "scalar-arithmetic-orbit",
        meta=meta, layout_entry_ids=lids, layout_entry_scales=lsc_a,
        n_pairs=int(table.n_pairs), representative_entry_count=rcnt,
        sign_convention_conflict_count=conflicts,
    )


_build_scalar_arithmetic_orbit_reconstruction = _build_arithmetic_orbit_reconstruction  # noqa: E501


def _build_fast_scalar_arithmetic_orbit_reconstruction(table: Any) -> dict[str, Any] | None:  # noqa: E501
    if not bool(getattr(table, "table_data_is_symmetry_reduced", False)):
        return None
    if hasattr(table, "_get_scalar_arithmetic_entry_ids"):
        if (scalar := table._get_scalar_arithmetic_entry_ids()) is None:
            return None
        eids, meta = scalar
    elif hasattr(table, "_get_scalar_arithmetic_invariant_entry_info"):
        info = table._get_scalar_arithmetic_invariant_entry_info()
        if info is None or info.get("arithmetic_metadata") is None:
            return None
        eids, meta = info["entry_ids"], info["arithmetic_metadata"]
    else:
        return None
    lids = np.asarray(eids, I64)
    return _pack_arithmetic_reconstruction_dict(
        kind="scalar-arithmetic-orbit", meta=meta, layout_entry_ids=lids,
        layout_entry_scales=np.ones(len(lids), I8), n_pairs=int(table.n_pairs),
        representative_entry_count=len(lids), sign_convention_conflict_count=0,
    )


__all__ = [
    "B2_ORDER", "B3_ORDER", "BD_IDENTITY_CODE", "CANONICAL_ORBIT_VECS_2D",
    "CANONICAL_ORBIT_VECS_3D", "ORBIT_BLOCK_WINDOW_ENTRIES", "ORBIT_CHUNK_ENTRIES",
    "CovariantDerivativeOrbitSpec", "List1Gallery", "OrbitStructure",
    "ReducedEntryMap", "TreeBox", "all_b_codes", "b_code_apply_node_index",
    "b_code_apply_vector", "b_code_compose", "b_code_covariant_component_action",
    "b_code_invert", "b_code_node_permutation", "box_pair_to_canonical_orbit",
    "box_pairs_to_canonical_orbits_batch", "build_arithmetic_case_metadata",
    "build_orbit_structure", "build_tree", "canonical_orbit_index_from_vec",
    "canonicalize_entries", "decode_b_code", "decode_mode_axes_all",
    "encode_b_code", "enumerate_orbit_representatives",
    "enumerate_scalar_arithmetic_representatives",
    "evaluate_case_compact_arithmetic_entries", "generate_boxes",
    "generate_boxes_on_level", "generate_interactions", "generate_list1_gallery",
    "grid_coords_to_morton_code", "linf_dist", "morton_box_pair_to_canonical_orbit",
    "morton_box_pairs_to_canonical_orbits_batch", "morton_code_to_grid_coords",
    "offset_vec_to_canonical_orbit", "orbit_compact_ranks",
    "postprocess_interactions", "reconstruct_derivative_case",
    "reduced_entry_map", "unfold_reduced_entries",
]
