# SPDX-License-Identifier: MIT
"""Loopty kernels that fold table entries onto orbit representatives and unfold them.

A symmetry-reduced near-field table stores one value per orbit of the box
symmetries that keep its kernel; entry ``e`` reads ``sign(e)`` times the value
of its representative ``rep(e)``.  :mod:`volumential.tables.orbits` computes
that map on the host from per-case data (an
:class:`~volumential.tables.orbits.OrbitStructure`); the kernels here compute
it on an OpenCL device for a block of cases and a window of their (source
mode, target point) pairs at a time, so memory is bounded by the block, not
by the table:

- ``orbit_axis_codes_kernel``: per entry and output axis, the oriented
  code ``s q + t`` (the source axis's digits, reflected or folded to the
  smaller orientation), its slot among the axes of its group, and whether the
  axis contributes a reflection to the sign;
- ``orbit_fold_product_kernel``: the closed form of a product group
  (place the codes by slot), its sign, and the representative's compact rank
  (lexicographic multiset ranks of the groups in mixed radix);
- ``orbit_fold_coset_kernel``: any other closed group, by the smallest
  image over the elements that reach the canonical case, first in visiting
  order;
- ``orbit_rank_to_position_kernel``: compact rank to the position of the
  representative among the stored ids;
- ``orbit_unfold_kernel``: the gather ``out[e] = sign(e) values[pos(e)]``.

Every array index is a loop variable or an entry of an index array whose type
bounds it, so the bounds and single-writer obligations of each kernel are
decided by the repository's Loopty gate.  The group facts the closed forms
rely on (closure, a character that is a homomorphism, the product structure)
are checked on the host when the structure is built
(:func:`~volumential.tables.orbits.build_orbit_structure`).  The launchers
:func:`fold_on_queue` and :func:`unfold_on_queue` reproduce the host copies
bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Real,
    Schedule,
    dims,
    kernel,
    reduce_min,
    reduce_sum,
    scratch,
)
from loopty.math import where

from volumential._runtime.schedule import (
    parallel_1d,
    parallel_2d,
    specialize_schedule,
)
from volumential.tables.orbits import (
    OrbitStructure,
    _case_code_groups,
    _comb,
    _compact_case_offsets,
    canonicalize_entries,
    orbit_compact_ranks,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _require_pyopencl_array() -> Any:
    """Lazily import ``pyopencl.array`` for OpenCL orbit kernel execution."""
    try:
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cla_mod


T_val = DType("T_val", default=Real, kind="inexact")

n_c, n_p, n_cases, n_dim, n_g, n_w, n_ent, n_red, n_boxes, q_ord = dims(
    "n_c n_p n_cases n_dim n_g n_w n_ent n_red n_boxes q_ord"
)

#: Entries a launcher folds per launch by default.
ORBIT_DEVICE_BLOCK_ENTRIES = 1 << 20


# {{{ expression helpers (traced into the kernels)


def _digit(value: Any, stride: Any, q: Any) -> Any:
    """The base-``q`` digit of *value* at weight *stride*."""
    return (value // stride) % q


def _flipped(sd: Any, td: Any, orient: Any, q: Any) -> Any:
    """Whether an axis with digits *sd*, *td* takes the reflected orientation."""
    sf = q - 1 - sd
    tf = q - 1 - td
    return (orient < 0) | (
        (orient == 0) & ((sf < sd) | ((sf == sd) & (tf < td)))
    )


def _code(s: Any, t: Any, stride: Any, orient: Any, q: Any) -> Any:
    """The oriented code ``s q + t`` an output axis reads at weight *stride*."""
    sd = _digit(s, stride, q)
    td = _digit(t, stride, q)
    return where(
        _flipped(sd, td, orient, q),
        (q - 1 - sd) * q + (q - 1 - td),
        sd * q + td,
    )


def _image_digit(value: Any, stride: Any, flip: Any, q: Any) -> Any:
    """The digit of *value* at weight *stride*, reflected where *flip* is set."""
    digit = _digit(value, stride, q)
    return where(flip != 0, q - 1 - digit, digit)


def _comb_small(n: Any, k: Any) -> Any:
    """``C(n, k)`` for ``k`` in 1..3, as an integer expression."""
    return where(
        k == 1,
        n,
        where(k == 2, (n * (n - 1)) // 2, (n * (n - 1) * (n - 2)) // 6),
    )


def _b2_reflect_read(
    arr: Any, sm: Any, q_dim: Any, i0: Any, i1: Any
) -> Any:
    """Branchless 2D axis-reflection read of *arr* for 2-bit sign mask *sm*."""
    r0 = q_dim - 1 - i0
    r1 = q_dim - 1 - i1
    return where(
        sm < 2,
        where(sm == 0, arr[i0, i1], arr[r0, i1]),
        where(sm == 2, arr[i0, r1], arr[r0, r1]),
    )


def _b2_perm_read(arr: Any, sw: Any, i0: Any, i1: Any) -> Any:
    """Branchless 2D axis-swap read of *arr* for 1-bit permutation *sw*."""
    return where(sw == 0, arr[i0, i1], arr[i1, i0])


def _b3_reflect_read(
    arr: Any, sm: Any, q_dim: Any, i0: Any, i1: Any, i2: Any
) -> Any:
    """Branchless 3D axis-reflection read of *arr* for 3-bit sign mask *sm*."""
    r0 = q_dim - 1 - i0
    r1 = q_dim - 1 - i1
    r2 = q_dim - 1 - i2
    return where(
        sm < 4,
        where(
            sm < 2,
            where(sm == 0, arr[i0, i1, i2], arr[r0, i1, i2]),
            where(sm == 2, arr[i0, r1, i2], arr[r0, r1, i2]),
        ),
        where(
            sm < 6,
            where(sm == 4, arr[i0, i1, r2], arr[r0, i1, r2]),
            where(sm == 6, arr[i0, r1, r2], arr[r0, r1, r2]),
        ),
    )


def _b3_perm_read(
    arr: Any,
    pidx: Any,
    i0: Any,
    i1: Any,
    i2: Any,
    *,
    inverse: bool = False,
) -> Any:
    """Branchless 3D axis-permutation read of *arr* for 3-bit *pidx* in 0..5.

    With ``inverse=False`` computes ``out[c0, c1, c2] = in[inv_p(c)]`` so
    ``out[p(r)] = in[r]``; with ``inverse=True`` computes
    ``out[r0, r1, r2] = in[p(r)]``.
    """
    v3 = arr[i1, i2, i0] if inverse else arr[i2, i0, i1]
    v4 = arr[i2, i0, i1] if inverse else arr[i1, i2, i0]
    return where(
        pidx < 3,
        where(
            pidx == 0,
            arr[i0, i1, i2],
            where(pidx == 1, arr[i0, i2, i1], arr[i1, i0, i2]),
        ),
        where(pidx == 3, v3, where(pidx == 4, v4, arr[i2, i1, i0])),
    )


# }}}


# {{{ kernels


@kernel
def orbit_axis_codes_kernel(
    case_ids: Arr[Fin[n_c], Fin[n_cases]],
    source_stride: Arr[Fin[n_cases], Fin[n_dim], np.int64],
    orientation: Arr[Fin[n_cases], Fin[n_dim], np.int64],
    group: Arr[Fin[n_cases], Fin[n_dim], np.int64],
    axis_tau: Arr[Fin[n_cases], Fin[n_dim], np.int64],
    axis_stride: Arr[Fin[n_dim], np.int64],
    codes: Arr[Fin[n_c], Fin[n_p], Fin[n_dim], np.int64],
    slots: Arr[Fin[n_c], Fin[n_p], Fin[n_dim], np.int64],
    negs: Arr[Fin[n_c], Fin[n_p], Fin[n_dim], np.int64],
    q: np.int64,
    n_q: np.int64,
    pair_start: np.int64,
):
    """Per-axis codes, slots and reflections of a block of entries.

    Entry ``(case_ids[c], pair_start + p)``, output axis ``i``: ``codes`` is
    the oriented code of the axis, ``slots`` the number of axes of its group
    that sort before it (smaller code, or equal code and smaller axis), and
    ``negs`` is ``1`` where input axis ``i`` contributes a reflection to the
    sign (``axis_tau`` negative, or zero with the entry's digits on the
    larger side or the middle).
    """
    for c in codes.dom:
        for p in codes.dom[c]:
            for i in codes.dom[c, p]:
                case = case_ids[c]
                pair = pair_start + p
                s = pair // n_q
                t = pair % n_q
                code_i = _code(s, t, source_stride[case, i], orientation[case, i], q)
                codes[c, p, i] = code_i
                slots[c, p, i] = reduce_sum(
                    where(
                        (group[case, j] == group[case, i])
                        & (
                            (
                                _code(
                                    s, t, source_stride[case, j],
                                    orientation[case, j], q,
                                )
                                < code_i
                            )
                            | (
                                (
                                    _code(
                                        s, t, source_stride[case, j],
                                        orientation[case, j], q,
                                    )
                                    == code_i
                                )
                                & (j < i)
                            )
                        ),
                        1,
                        0,
                    )
                    for j in Fin[n_dim]
                )
                sa = _digit(s, axis_stride[i], q)
                ta = _digit(t, axis_stride[i], q)
                below = (sa < q - 1 - sa) | ((sa == q - 1 - sa) & (ta < q - 1 - ta))
                negs[c, p, i] = where(
                    (axis_tau[case, i] < 0) | ((axis_tau[case, i] == 0) & ~below),
                    1,
                    0,
                )


@kernel
def orbit_fold_product_kernel(
    case_ids: Arr[Fin[n_c], Fin[n_cases]],
    case_min: Arr[Fin[n_cases], np.int64],
    group: Arr[Fin[n_cases], Fin[n_dim], np.int64],
    slot_stride: Arr[Fin[n_cases], Fin[n_dim], Fin[n_dim], np.int64],
    group_size: Arr[Fin[n_cases], Fin[n_dim], np.int64],
    alphabet: Arr[Fin[n_cases], Fin[n_dim], np.int64],
    radix: Arr[Fin[n_cases], Fin[n_dim], np.int64],
    rank_offset: Arr[Fin[n_cases], np.int64],
    codes: Arr[Fin[n_c], Fin[n_p], Fin[n_dim], np.int64],
    slots: Arr[Fin[n_c], Fin[n_p], Fin[n_dim], np.int64],
    negs: Arr[Fin[n_c], Fin[n_p], Fin[n_dim], np.int64],
    rep_ids: Arr[Fin[n_c], Fin[n_p], np.int64],
    signs: Arr[Fin[n_c], Fin[n_p], np.int64],
    ranks: Arr[Fin[n_c], Fin[n_p], np.int64],
    q: np.int64,
    n_q: np.int64,
    n_pairs: np.int64,
    pair_start: np.int64,
):
    """Representatives, signs and compact ranks of a block of entries.

    The code of output axis ``i`` goes to the ``slots[i]``-th axis of its
    group (``slot_stride`` holds that axis's weight); the sign is the parity
    of the reflections, ``+1`` on an entry that is its own representative;
    the rank adds, per axis, the radix of its group times the telescoped
    lexicographic count of the sorted tuples below the group's codes.
    """
    for c in rep_ids.dom:
        for p in rep_ids.dom[c]:
            case = case_ids[c]
            s_new = reduce_sum(
                reduce_sum(
                    where(
                        slots[c, p, i] == r,
                        (codes[c, p, i] // q) * slot_stride[case, i, r],
                        0,
                    )
                    for r in Fin[n_dim]
                )
                for i in Fin[n_dim]
            )
            t_new = reduce_sum(
                reduce_sum(
                    where(
                        slots[c, p, k] == m,
                        (codes[c, p, k] % q) * slot_stride[case, k, m],
                        0,
                    )
                    for m in Fin[n_dim]
                )
                for k in Fin[n_dim]
            )
            rep = case_min[case] * n_pairs + s_new * n_q + t_new
            rep_ids[c, p] = rep
            n_neg = reduce_sum(negs[c, p, a] for a in Fin[n_dim])
            signs[c, p] = where(
                rep == case * n_pairs + pair_start + p, 1, 1 - 2 * (n_neg % 2)
            )
            ranks[c, p] = rank_offset[case] + reduce_sum(
                radix[case, b]
                * (
                    _comb_small(
                        alphabet[case, b]
                        - reduce_sum(
                            where(
                                (group[case, d] == group[case, b])
                                & (slots[c, p, d] == slots[c, p, b] - 1),
                                codes[c, p, d],
                                0,
                            )
                            for d in Fin[n_dim]
                        )
                        + group_size[case, b] - 1 - slots[c, p, b],
                        group_size[case, b] - slots[c, p, b],
                    )
                    - _comb_small(
                        alphabet[case, b] - codes[c, p, b]
                        + group_size[case, b] - 1 - slots[c, p, b],
                        group_size[case, b] - slots[c, p, b],
                    )
                )
                for b in Fin[n_dim]
            )


@kernel
def orbit_fold_coset_kernel(
    case_ids: Arr[Fin[n_c], Fin[n_cases]],
    case_min: Arr[Fin[n_cases], np.int64],
    coset: Arr[Fin[n_c], Fin[n_w], Fin[n_g]],
    transform_stride: Arr[Fin[n_g], Fin[n_dim], np.int64],
    transform_flip: Arr[Fin[n_g], Fin[n_dim], np.int64],
    transform_odd: Arr[Fin[n_g], np.int64],
    axis_stride: Arr[Fin[n_dim], np.int64],
    rep_ids: Arr[Fin[n_c], Fin[n_p], np.int64],
    signs: Arr[Fin[n_c], Fin[n_p], np.int64],
    q: np.int64,
    n_q: np.int64,
    n_pairs: np.int64,
    pair_start: np.int64,
):
    """Representatives and signs of a block of entries, over visiting lists.

    Row ``c`` of ``coset`` is the visiting list of case ``case_ids[c]``,
    padded to ``n_w`` by repeating its last element.  The key of its ``j``-th
    element ``g`` is ``(image pair, j, chi(g) < 0)`` packed into one integer;
    the smallest key names the first element in visiting order that reaches
    the smallest image, as the generic canonicalization does (a repeated
    element comes later with the same image, so it never wins).
    """
    for c in rep_ids.dom:
        for p in rep_ids.dom[c]:
            pair = pair_start + p
            s = pair // n_q
            t = pair % n_q
            if n_w > 0:
                best = reduce_min(
                    (
                        (
                            reduce_sum(
                                _image_digit(
                                    s,
                                    transform_stride[coset[c, j], i],
                                    transform_flip[coset[c, j], i],
                                    q,
                                )
                                * axis_stride[i]
                                for i in Fin[n_dim]
                            )
                            * n_q
                            + reduce_sum(
                                _image_digit(
                                    t,
                                    transform_stride[coset[c, j], k],
                                    transform_flip[coset[c, j], k],
                                    q,
                                )
                                * axis_stride[k]
                                for k in Fin[n_dim]
                            )
                        )
                        * n_w
                        + j
                    )
                    * 2
                    + transform_odd[coset[c, j]]
                    for j in Fin[n_w]
                )
                rep_ids[c, p] = (
                    case_min[case_ids[c]] * n_pairs + best // (2 * n_w)
                )
                signs[c, p] = 1 - 2 * (best % 2)
            else:
                # every visiting list has an element: never taken
                rep_ids[c, p] = case_ids[c] * n_pairs + pair
                signs[c, p] = 1


@kernel
def orbit_rank_to_position_kernel(
    ranks: Arr[Fin[n_ent], Fin[n_red]],
    pos_of_rank: Arr[Fin[n_red], Fin[n_red]],
    positions: Arr[Fin[n_ent], np.int64],
):
    """Position among the stored ids of each entry's representative."""
    for e in positions.dom:
        positions[e] = pos_of_rank[ranks[e]]


@kernel
def orbit_unfold_kernel(
    values: Arr[Fin[n_red], T_val],
    positions: Arr[Fin[n_ent], Fin[n_red]],
    signs: Arr[Fin[n_ent], np.int64],
    out: Arr[Fin[n_ent], T_val],
):
    """Full-table values ``out[e] = signs[e] values[positions[e]]``."""
    for e in out.dom:
        out[e] = signs[e] * values[positions[e]]


# }}}


# {{{ schedules


@lru_cache(maxsize=8)
def orbit_axis_codes_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Checked OpenCL schedule of ``orbit_axis_codes_kernel``."""
    k = orbit_axis_codes_kernel
    return parallel_2d(k, k.c, k.p, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=8)
def orbit_fold_product_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Checked OpenCL schedule of ``orbit_fold_product_kernel``."""
    k = orbit_fold_product_kernel
    return parallel_2d(k, k.c, k.p, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=8)
def orbit_fold_coset_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Checked OpenCL schedule of ``orbit_fold_coset_kernel``."""
    k = orbit_fold_coset_kernel
    return parallel_2d(k, k.c, k.p, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=8)
def orbit_rank_to_position_schedule(
    transform_kind: str = "cpu", wg_size: int = 128
) -> Schedule:
    """Checked OpenCL schedule of ``orbit_rank_to_position_kernel``."""
    k = orbit_rank_to_position_kernel
    return parallel_1d(k, k.e, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=8)
def orbit_unfold_schedule(
    transform_kind: str = "cpu", wg_size: int = 128
) -> Schedule:
    """Checked OpenCL schedule of ``orbit_unfold_kernel``."""
    k = orbit_unfold_kernel
    return parallel_1d(k, k.e, transform_kind, wg_size, allow_auto=False)


# }}}


# {{{ launchers


@dataclass(frozen=True)
class OrbitKernelTables:
    """The per-case and per-transform tables the fold kernels read.

    Built once per :class:`~volumential.tables.orbits.OrbitStructure` by
    :func:`orbit_kernel_tables`; ``int64`` host arrays of at most
    ``n_cases dim^2`` entries, plus ``(n_g + 1) dim`` for the transforms.
    """

    #: Canonical case id of every case.
    case_min: np.ndarray
    #: ``q**(dim - 1 - j)`` for the input axis ``j`` feeding each output axis.
    source_stride: np.ndarray
    #: ``+1`` keep, ``-1`` reflect, ``0`` fold, per case and output axis.
    orientation: np.ndarray
    #: Group label of each output axis, per case.
    group: np.ndarray
    #: Sign factor of each input axis (``0`` where the digits decide).
    axis_tau: np.ndarray
    #: Weight ``q**(dim - 1 - k)`` of the ``r``-th axis ``k`` of the group of
    #: output axis ``i``, at ``[case, i, r]``.
    slot_stride: np.ndarray
    #: Size of the group of each output axis.
    group_size: np.ndarray
    #: Code alphabet of the group of each output axis.
    alphabet: np.ndarray
    #: Mixed-radix weight of the group of each output axis.
    radix: np.ndarray
    #: Compact rank of the first representative of each case's orbits.
    rank_offset: np.ndarray
    #: ``q**(dim - 1 - i)``.
    axis_stride: np.ndarray
    #: ``q**(dim - 1 - pi[i])`` of every transform, the identity last.
    transform_stride: np.ndarray
    #: ``1`` where a transform reflects the input axis output axis ``i`` reads.
    transform_flip: np.ndarray
    #: ``1`` where a transform's character is negative.
    transform_odd: np.ndarray
    #: Length of the longest visiting list.
    visit_width: int


def orbit_kernel_tables(structure: OrbitStructure) -> OrbitKernelTables:
    """The tables :func:`fold_on_queue` uploads for *structure*."""
    dim = int(structure.dim)
    q = int(structure.q_order)
    n_cases = int(structure.n_cases)
    axis_stride = np.array([q ** (dim - 1 - i) for i in range(dim)], dtype=np.int64)
    source_stride = axis_stride[structure.case_source_axis.astype(np.intp)]
    slot_stride = np.zeros((n_cases, dim, dim), dtype=np.int64)
    group_size = np.ones((n_cases, dim), dtype=np.int64)
    alphabet = np.ones((n_cases, dim), dtype=np.int64)
    radix = np.zeros((n_cases, dim), dtype=np.int64)
    rank_offset = np.zeros(n_cases, dtype=np.int64)
    if structure.engine == "product":
        offsets, _ = _compact_case_offsets(structure)
        for cid in range(n_cases):
            canonical = int(structure.case_min[cid])
            weight = 1
            for axes, alpha in reversed(_case_code_groups(structure, canonical)):
                for i in axes:
                    for r, k in enumerate(axes):
                        slot_stride[cid, i, r] = axis_stride[k]
                    group_size[cid, i] = len(axes)
                    alphabet[cid, i] = alpha
                    radix[cid, i] = weight
                weight *= _comb(alpha + len(axes) - 1, len(axes))
            rank_offset[cid] = offsets[canonical]
    perms = structure.transform_perms.astype(np.intp)
    signs = np.asarray(structure.transform_signs)
    return OrbitKernelTables(
        case_min=np.asarray(structure.case_min, dtype=np.int64),
        source_stride=np.ascontiguousarray(source_stride, dtype=np.int64),
        orientation=np.asarray(structure.case_orientation, dtype=np.int64),
        group=np.asarray(structure.case_group, dtype=np.int64),
        axis_tau=np.asarray(structure.case_axis_tau, dtype=np.int64),
        slot_stride=slot_stride,
        group_size=group_size,
        alphabet=alphabet,
        radix=radix,
        rank_offset=rank_offset,
        axis_stride=axis_stride,
        transform_stride=np.ascontiguousarray(axis_stride[perms], dtype=np.int64),
        transform_flip=np.ascontiguousarray(
            np.take_along_axis(signs, perms, axis=1) < 0, dtype=np.int64
        ),
        transform_odd=np.asarray(structure.transform_characters < 0, dtype=np.int64),
        visit_width=int(np.max(np.diff(structure.coset_offsets))),
    )


def _dev(queue: cl.CommandQueue, ary: np.ndarray) -> pyopencl.array.Array:
    """A contiguous ``int64`` device copy of *ary*."""
    cla = _require_pyopencl_array()
    return cla.to_device(queue, np.ascontiguousarray(ary, dtype=np.int64))


def fold_on_queue(
    queue: cl.CommandQueue,
    structure: OrbitStructure,
    case_ids: np.ndarray,
    pair_start: int = 0,
    n_window: int | None = None,
    *,
    tables: OrbitKernelTables | None = None,
    transform_kind: str = "cpu",
) -> tuple[pyopencl.array.Array, pyopencl.array.Array, pyopencl.array.Array | None]:
    """Fold the entries of cases *case_ids*, *n_window* pairs from *pair_start*.

    :returns: device arrays ``(rep_ids, signs, ranks)``, ``int64`` of shape
        ``(len(case_ids), n_window)``; row ``c``, column ``p`` is the entry
        ``case_ids[c] * n_pairs + pair_start + p``.  ``ranks`` is ``None``
        for the coset engine.  They equal
        :func:`~volumential.tables.orbits.canonicalize_entries` and
        :func:`~volumential.tables.orbits.orbit_compact_ranks` bit for bit.
    :raises ValueError: if the window leaves the case.
    """
    cla = _require_pyopencl_array()
    n_pairs = int(structure.n_pairs)
    start = int(pair_start)
    window = n_pairs - start if n_window is None else int(n_window)
    if start < 0 or window < 0 or start + window > n_pairs:
        raise ValueError("the pair window must lie within one case")
    tables = orbit_kernel_tables(structure) if tables is None else tables
    cases = np.ascontiguousarray(case_ids, dtype=np.int64).ravel()
    shape = (int(cases.size), window)
    rep_dev = cla.empty(queue, shape, dtype=np.int64)
    sign_dev = cla.empty(queue, shape, dtype=np.int64)
    product = structure.engine == "product"
    rank_dev = cla.empty(queue, shape, dtype=np.int64) if product else None
    if cases.size == 0 or window == 0:
        return rep_dev, sign_dev, rank_dev
    q = np.int64(structure.q_order)
    n_q = np.int64(structure.n_q_points)
    cases_dev = _dev(queue, cases)
    case_min_dev = _dev(queue, tables.case_min)
    axis_stride_dev = _dev(queue, tables.axis_stride)
    common = {
        "case_ids": cases_dev, "q": q, "n_q": n_q, "pair_start": np.int64(start),
    }
    if product:
        dim = int(structure.dim)
        codes = cla.empty(queue, (*shape, dim), dtype=np.int64)
        slots = cla.empty(queue, (*shape, dim), dtype=np.int64)
        negs = cla.empty(queue, (*shape, dim), dtype=np.int64)
        group_dev = _dev(queue, tables.group)
        orbit_axis_codes_schedule(transform_kind).launch(
            queue, auto_events=True, **common,
            source_stride=_dev(queue, tables.source_stride),
            orientation=_dev(queue, tables.orientation),
            group=group_dev, axis_tau=_dev(queue, tables.axis_tau),
            axis_stride=axis_stride_dev, codes=codes, slots=slots, negs=negs,
        )
        orbit_fold_product_schedule(transform_kind).launch(
            queue, auto_events=True, **common,
            case_min=case_min_dev, group=group_dev,
            slot_stride=_dev(queue, tables.slot_stride),
            group_size=_dev(queue, tables.group_size),
            alphabet=_dev(queue, tables.alphabet),
            radix=_dev(queue, tables.radix),
            rank_offset=_dev(queue, tables.rank_offset),
            codes=codes, slots=slots, negs=negs,
            rep_ids=rep_dev, signs=sign_dev, ranks=rank_dev,
            n_pairs=np.int64(n_pairs),
        )
        return rep_dev, sign_dev, rank_dev

    offsets = structure.coset_offsets
    visits = np.empty((cases.size, int(tables.visit_width)), dtype=np.int64)
    for row, cid in enumerate(cases.tolist()):
        visit = structure.coset_transforms[int(offsets[cid]):int(offsets[cid + 1])]
        visits[row, :visit.size] = visit
        visits[row, visit.size:] = visit[-1]
    orbit_fold_coset_schedule(transform_kind).launch(
        queue, auto_events=True, **common,
        case_min=case_min_dev, coset=_dev(queue, visits),
        transform_stride=_dev(queue, tables.transform_stride),
        transform_flip=_dev(queue, tables.transform_flip),
        transform_odd=_dev(queue, tables.transform_odd),
        axis_stride=axis_stride_dev, rep_ids=rep_dev, signs=sign_dev,
        n_pairs=np.int64(n_pairs),
    )
    return rep_dev, sign_dev, None


def _check_stored_representatives(
    structure: OrbitStructure, stored: np.ndarray
) -> None:
    """Check that every stored id is its own representative, ascending.

    :raises ValueError: if *stored* is not strictly ascending.
    :raises RuntimeError: if an id of *stored* is not a representative.
    """
    if np.any(stored[1:] <= stored[:-1]):
        raise ValueError("stored orbit IDs must be strictly ascending")
    rep, _ = canonicalize_entries(structure, stored)
    if not np.array_equal(rep, stored):
        raise RuntimeError("stored orbit IDs are not all representatives")


def _positions_by_compact_rank(
    structure: OrbitStructure, stored: np.ndarray
) -> np.ndarray:
    """Position in *stored* of every representative, indexed by compact rank.

    *stored* holds representatives only (see
    ``_check_stored_representatives``).

    :raises RuntimeError: if a representative is not among *stored*.
    """
    _, counts = _compact_case_offsets(structure)
    pos_of_rank = np.full(int(counts.sum()), -1, dtype=np.int64)
    pos_of_rank[orbit_compact_ranks(structure, stored)] = np.arange(
        stored.size, dtype=np.int64
    )
    if np.any(pos_of_rank < 0):
        raise RuntimeError("orbit canonical IDs are not present in representatives")
    return pos_of_rank


def unfold_on_queue(
    queue: cl.CommandQueue,
    structure: OrbitStructure,
    stored_ids: np.ndarray,
    values: np.ndarray,
    *,
    block_entries: int = ORBIT_DEVICE_BLOCK_ENTRIES,
    transform_kind: str = "cpu",
) -> np.ndarray:
    """The full table from orbit-reduced values, folded and gathered on *queue*.

    Equal bit for bit to
    :func:`~volumential.tables.orbits.unfold_reduced_entries` over every
    entry, case-major.  About *block_entries* entries are folded per launch
    (whole cases, or windows of one case's pairs), so the device holds the
    reduced values, the rank-to-position map and one block.  The product
    engine finds positions by the compact rank on the device; the coset
    engine has no closed-form rank, and its positions are found on the host
    by a sorted search, one block at a time.

    :raises TypeError: for complex values.  numpy multiplies a complex value
        by the sign as a complex number, which can give a zero part the
        other sign than a real multiplication does, so the host copy stays
        the reference for complex tables.
    :arg stored_ids: the representatives, ascending, as
        :func:`~volumential.tables.orbits.enumerate_orbit_representatives`
        lists them.  Unlike the host copy, which ignores stored ids that no
        entry reads, the device gather is typed by the number of
        representatives, so it takes them and nothing else.
    :raises ValueError: if *stored_ids* is not strictly ascending.
    :raises RuntimeError: if an id of *stored_ids* is not a representative,
        or a representative is not among them.
    """
    vals = np.ascontiguousarray(values)
    if np.issubdtype(vals.dtype, np.complexfloating):
        raise TypeError("the device unfold takes real values; use the host copy")
    cla = _require_pyopencl_array()
    stored = np.ascontiguousarray(stored_ids, dtype=np.int64)
    _check_stored_representatives(structure, stored)
    n_pairs = int(structure.n_pairs)
    n_cases = int(structure.n_cases)
    out = np.empty(n_cases * n_pairs, dtype=vals.dtype)
    block = max(1, int(block_entries))
    per_case = max(1, block // n_pairs)
    window = min(n_pairs, block)
    tables = orbit_kernel_tables(structure)
    values_dev = cla.to_device(queue, vals)
    pos_of_rank_dev = None
    if structure.engine == "product":
        pos_of_rank_dev = _dev(queue, _positions_by_compact_rank(structure, stored))
    for c0 in range(0, n_cases, per_case):
        cases = np.arange(c0, min(n_cases, c0 + per_case), dtype=np.int64)
        for p0 in range(0, n_pairs, window):
            width = min(window, n_pairs - p0)
            rep_dev, sign_dev, rank_dev = fold_on_queue(
                queue, structure, cases, p0, width,
                tables=tables, transform_kind=transform_kind,
            )
            n = int(cases.size) * width
            if rank_dev is not None and pos_of_rank_dev is not None:
                pos_dev = cla.empty(queue, (n,), dtype=np.int64)
                orbit_rank_to_position_schedule(transform_kind).launch(
                    queue,
                    auto_events=True,
                    checking_once=("pos_of_rank",),
                    ranks=rank_dev.reshape(n),
                    pos_of_rank=pos_of_rank_dev,
                    positions=pos_dev,
                )
            else:
                rep = rep_dev.get().reshape(n)
                pos = np.searchsorted(stored, rep)
                if np.any(pos >= stored.size) or not np.array_equal(
                    stored[pos], rep
                ):
                    raise RuntimeError(
                        "orbit canonical IDs are not present in representatives"
                    )
                pos_dev = _dev(queue, pos)
            out_dev = cla.empty(queue, (n,), dtype=vals.dtype)
            orbit_unfold_schedule(transform_kind).launch(
                queue,
                auto_events=True,
                values=values_dev,
                positions=pos_dev,
                signs=sign_dev.reshape(n),
                out=out_dev,
            )
            got = out_dev.get().reshape(int(cases.size), width)
            for k, cid in enumerate(cases.tolist()):
                base = cid * n_pairs + p0
                out[base:base + width] = got[k]
    return out


# }}}


# {{{ Implicit B_d (B_2 / B_3) box-mode transform kernels


@kernel
def b2_transform_box_modes_kernel(
    x: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],
    b_codes: Arr[Fin[n_boxes], np.uint8],
    scales: Arr[Fin[n_boxes], np.float64],
    out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],
    *,
    inverse: Const[bool] = False,
):
    """Apply 3-bit :math:`B_2` ``b_code`` and covariant scale to 2D box tensors.

    Zero ``case_fwd_perm`` lookup tables: decodes reflection bits and axis swap
    on the fly. When ``inverse=False`` computes
    ``out[b, g(i)] = scales[b] * x[b, i]``; when ``inverse=True`` computes
    ``out[b, i] = scales[b] * x[b, g(i)]``.
    """
    for b in out.dom:
        tmp = scratch((q_ord, q_ord), dtype=T_val)
        code = b_codes[b]
        sw = code % 2
        sm = code // 2
        sc = scales[b]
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


@kernel
def b3_transform_box_modes_kernel(
    x: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
    b_codes: Arr[Fin[n_boxes], np.uint8],
    scales: Arr[Fin[n_boxes], np.float64],
    out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
    *,
    inverse: Const[bool] = False,
):
    """Apply 6-bit :math:`B_3` ``b_code`` and covariant scale to 3D box tensors.

    Zero ``case_fwd_perm`` lookup tables: decodes 3 reflection sign bits and
    3 permutation index bits on the fly. When ``inverse=False`` computes
    ``out[b, g(i)] = scales[b] * x[b, i]``; when ``inverse=True`` computes
    ``out[b, i] = scales[b] * x[b, g(i)]``.
    """
    for b in out.dom:
        tmp = scratch((q_ord, q_ord, q_ord), dtype=T_val)
        code = b_codes[b]
        pidx = code % 8
        sm = code // 8
        sc = scales[b]
        if inverse:
            for r0, r1, r2 in out.dom[b]:
                tmp[r0, r1, r2] = _b3_perm_read(
                    x[b], pidx, r0, r1, r2, inverse=True
                )
            for i0, i1, i2 in out.dom[b]:
                out[b, i0, i1, i2] = sc * _b3_reflect_read(
                    tmp, sm, q_ord, i0, i1, i2
                )
        else:
            for r0, r1, r2 in out.dom[b]:
                tmp[r0, r1, r2] = sc * _b3_reflect_read(
                    x[b], sm, q_ord, r0, r1, r2
                )
            for c0, c1, c2 in out.dom[b]:
                out[b, c0, c1, c2] = _b3_perm_read(
                    tmp, pidx, c0, c1, c2, inverse=False
                )


@lru_cache(maxsize=64)
def b2_transform_box_modes_schedule(
    q_order: int,
    transform_kind: str = "cpu",
    wg_size: int = 32,
    *,
    inverse: bool = False,
    val_dtype: np.dtype | type = np.float64,
) -> Schedule:
    """Checked OpenCL schedule of ``b2_transform_box_modes_kernel``."""
    q_val = int(q_order)
    if q_val < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    dt = np.dtype(val_dtype)
    k = b2_transform_box_modes_kernel.specialize(
        T_val=dt, inverse=bool(inverse)
    )
    sched = (
        Schedule(k, target="opencl")
        .assume(k.q_ord == q_val)
        .set_memory(k.tmp, "private")
    )
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return sched.split(k.b, wg).on_groups(k.b.outer).on_items(k.b.inner)
    return sched.on_groups(k.b)


@lru_cache(maxsize=64)
def b3_transform_box_modes_schedule(
    q_order: int,
    transform_kind: str = "cpu",
    wg_size: int = 32,
    *,
    inverse: bool = False,
    val_dtype: np.dtype | type = np.float64,
) -> Schedule:
    """Checked OpenCL schedule of ``b3_transform_box_modes_kernel``."""
    q_val = int(q_order)
    if q_val < 1:
        raise ValueError(f"q_order must be >= 1, got {q_order!r}")
    dt = np.dtype(val_dtype)
    k = b3_transform_box_modes_kernel.specialize(
        T_val=dt, inverse=bool(inverse)
    )
    sched = (
        Schedule(k, target="opencl")
        .assume(k.q_ord == q_val)
        .set_memory(k.tmp, "private")
    )
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return sched.split(k.b, wg).on_groups(k.b.outer).on_items(k.b.inner)
    return sched.on_groups(k.b)


def apply_bd_box_modes_on_queue(
    queue: cl.CommandQueue,
    x_boxes: np.ndarray | pyopencl.array.Array,
    b_codes: np.ndarray | pyopencl.array.Array,
    dim: int,
    *,
    scales: np.ndarray | pyopencl.array.Array | None = None,
    inverse: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 32,
) -> pyopencl.array.Array:
    """Apply 1-byte :math:`B_d` ``b_codes`` to a batch of box tensors on *queue*.

    :arg x_boxes: Array of shape ``(n_boxes, q, q)`` (2D) or
        ``(n_boxes, q, q, q)`` (3D), or flattened ``(n_boxes, q**dim)``.
    :arg b_codes: ``uint8`` array of shape ``(n_boxes,)``.
    :arg dim: Spatial dimension, 2 or 3.
    :arg scales: Optional ``float64`` per-box scaling / covariant sign array.
    :arg inverse: If ``True``, apply :math:`g^{-1}` instead of :math:`g`.
    :returns: Device array of the same shape and dtype as *x_boxes*.
    """
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(
            f"apply_bd_box_modes_on_queue requires dim 2 or 3, got {dim!r}"
        )
    cla = _require_pyopencl_array()
    x_dev = (
        x_boxes
        if isinstance(x_boxes, cla.Array)
        else cla.to_device(queue, np.ascontiguousarray(x_boxes))
    )
    orig_shape = x_dev.shape
    n_b = int(orig_shape[0])
    if len(orig_shape) == 2:
        n_q_val = int(orig_shape[1])
        q_val = round(n_q_val ** (1.0 / d))
        if q_val**d != n_q_val:
            raise ValueError(f"cannot reshape axis of size {n_q_val} to q**{d}")
        x_nd = x_dev.reshape((n_b, *([q_val] * d)))
    elif len(orig_shape) == d + 1:
        q_val = int(orig_shape[1])
        if any(int(s) != q_val for s in orig_shape[1:]):
            raise ValueError(f"box axes must be cubic, got shape {orig_shape}")
        x_nd = x_dev
    else:
        raise ValueError(f"unexpected x_boxes shape {orig_shape} for dim={d}")

    codes_dev = (
        b_codes
        if isinstance(b_codes, cla.Array)
        else cla.to_device(queue, np.ascontiguousarray(b_codes, dtype=np.uint8))
    )
    if scales is None:
        scales_dev = cla.to_device(queue, np.ones(n_b, dtype=np.float64))
    elif isinstance(scales, cla.Array):
        scales_dev = scales
    else:
        scales_dev = cla.to_device(
            queue, np.ascontiguousarray(scales, dtype=np.float64)
        )

    out_nd = cla.empty(queue, x_nd.shape, dtype=x_nd.dtype)
    if n_b == 0:
        return out_nd.reshape(orig_shape)
    sched_fn = (
        b2_transform_box_modes_schedule
        if d == 2
        else b3_transform_box_modes_schedule
    )
    sched = specialize_schedule(
        sched_fn(
            q_val,
            transform_kind,
            wg_size,
            inverse=bool(inverse),
            val_dtype=x_nd.dtype,
        )
    )
    sched.launch(
        queue,
        auto_events=True,
        x=x_nd,
        b_codes=codes_dev,
        scales=scales_dev,
        out=out_nd,
    )
    return out_nd.reshape(orig_shape)


# }}}

# vim: foldmethod=marker
