# SPDX-License-Identifier: MIT
"""List 1 geometric gallery enumeration and combinatorial indexing primitives."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np


# {{{ List 1 geometric gallery


class TreeBox:
    """A minimalistic tree box used only to enumerate the gallery.

    Courtesy of: Andreas Klockner
    """

    def __init__(self, center: np.ndarray, radius: int, child_nlevels: int) -> None:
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
                    child_center[d] += (
                        2 * int(bool(i & (1 << d))) - 1
                    ) * child_radius
                self.children.append(
                    TreeBox(child_center, child_radius, child_nlevels - 1)
                )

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
        np.abs(t_c[:, None, :] - s_c[None, :, :])
        - (t_r[:, None, None] + s_r[None, :, None]),
        axis=2,
    )
    ti, si = np.nonzero(gap == 0)
    return [
        (target_boxes[i], source_boxes[j])
        for i, j in zip(ti.tolist(), si.tolist(), strict=True)
    ]


def postprocess_interactions(
    near_neighbor_interactions: Sequence[tuple[TreeBox, TreeBox]],
) -> list[tuple[int, ...]]:
    """Reduce touching box pairs to the sorted set of distinct case vectors."""
    unique_vecs = {
        tuple((t.center - s.center).tolist()) for t, s in near_neighbor_interactions
    }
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
        weights = np.array(
            [base ** (dim - 1 - i) for i in range(dim)], dtype=np.int64
        )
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
        rank += _comb_array(alphabet - prev + r, r + 1) - _comb_array(
            alphabet - cur + r, r + 1
        )
        prev = cur
    return rank


@lru_cache(maxsize=64)
def _multisets(alphabet: int, size: int) -> np.ndarray:
    """All sorted ``size``-tuples over ``range(alphabet)``,
    in lexicographic order.
    """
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
        contribs.append(
            ((tup // q_order) @ w) * np.int64(n_q) + ((tup % q_order) @ w)
        )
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
