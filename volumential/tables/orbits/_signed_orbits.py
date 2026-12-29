# SPDX-License-Identifier: MIT
"""Signed arithmetic orbit structure, canonical folding, and unfolding."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.tables.orbits._gallery import (
    _comb,
    _decode_mode_axes_cached,
    _encode_case_vecs,
    _grouped_case_entry_ids,
    _lex_multiset_rank,
)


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
    """Return ``(n_g, n_g)`` table of composition indices ``k`` for ``g o h``,
    or ``-1``.
    """
    n_g, dim = signs.shape
    p_weights = np.array([dim ** (dim - 1 - i) for i in range(dim)], dtype=np.int64)
    s_weights = np.array([1 << (dim - 1 - i) for i in range(dim)], dtype=np.int64)
    p_stride = dim**dim

    def _encode(s: np.ndarray, p: np.ndarray) -> np.ndarray:
        return (((s < 0).astype(np.int64) @ s_weights) * p_stride) + (
            p.astype(np.int64) @ p_weights
        )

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
        (tuple(int(v) for v in signs[g]), tuple(int(v) for v in perms[g])): int(
            characters[g]
        )
        for g in range(n_g)
    }
    if len(char_of) != n_g:
        return None
    id_perm = tuple(range(dim))
    odd = np.array(
        [
            char_of.get(
                (tuple(-1 if b == ax else 1 for b in range(dim)), id_perm), 0
            )
            < 0
            for ax in range(dim)
        ],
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
            raise RuntimeError(
                "orbit transform mode map disagrees with its signature"
            )
        images = case_vecs[:, p] * s_p[None, :]
        encoded = (
            (images + enc_shift) @ enc_weights
            if enc_weights is not None
            else _encode_case_vecs(table, images)
        )
        if not np.array_equal(ci[encoded], case_maps[g]):
            raise RuntimeError(
                "orbit transform case map disagrees with its signature"
            )

    comp_idx = _signed_perm_composition_indices(signs, perms)
    signatures_closed = bool(np.all(comp_idx >= 0))
    if not signatures_closed and not _transform_maps_are_closed(
        mode_maps, case_maps
    ):
        return None
    valid = comp_idx >= 0
    if np.any(
        characters[comp_idx[valid]]
        != (characters[:, None] * characters[None, :])[valid]
    ):
        return None

    identity_row = n_g
    all_signs = np.vstack([signs, np.ones((1, dim), dtype=np.int8)])
    all_perms = np.vstack([perms, np.arange(dim, dtype=np.int8)[None, :]])
    all_chars = np.concatenate([characters, np.ones(1, dtype=np.int8)])

    case_min = np.minimum(
        np.arange(n_cases, dtype=np.int64), np.min(case_maps, axis=0)
    )
    coset_lists: list[np.ndarray] = []
    for cid in range(n_cases):
        c_min = int(case_min[cid])
        matching = np.flatnonzero(case_maps[:, cid] == c_min).astype(np.int32)
        if c_min == cid:
            matching = np.concatenate(
                [np.array([identity_row], dtype=np.int32), matching]
            )
        coset_lists.append(matching)
    coset_offsets = np.zeros(n_cases + 1, dtype=np.int64)
    coset_offsets[1:] = np.cumsum([len(m) for m in coset_lists])
    coset_transforms = np.concatenate(coset_lists).astype(np.int32)

    source_axis = np.empty((n_cases, dim), dtype=np.int8)
    orientation = np.empty((n_cases, dim), dtype=np.int8)
    group = np.empty((n_cases, dim), dtype=np.int8)
    axis_tau = np.ones((n_cases, dim), dtype=np.int8)

    product_axes = (
        _product_group_axes(signs, perms, characters) if signatures_closed else None
    )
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
            if not np.all(c_canon <= 0) or np.any(
                source_axis[cid][fixed] != fixed_idx
            ):
                raise RuntimeError(
                    "product orbit structure disagrees with its group"
                )
    else:
        source_axis[:] = np.arange(dim, dtype=np.int8)[None, :]
        orientation[:] = 1
        group[:] = np.arange(dim, dtype=np.int8)[None, :]

    return OrbitStructure(
        dim=dim,
        q_order=q,
        n_cases=n_cases,
        engine=engine,
        case_min=case_min,
        transform_signs=all_signs,
        transform_perms=all_perms,
        transform_characters=all_chars,
        coset_offsets=coset_offsets,
        coset_transforms=coset_transforms,
        case_source_axis=source_axis,
        case_orientation=orientation,
        case_group=group,
        case_axis_tau=axis_tau,
    )


def _digit_weights(structure: OrbitStructure) -> np.ndarray:
    """``q**(dim - 1 - i)``, the weight of axis ``i`` in a mode id."""
    q = int(structure.q_order)
    return np.array(
        [q ** (structure.dim - 1 - i) for i in range(structure.dim)], dtype=np.int64
    )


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
    for i, j in ((0, 1),) if dim == 2 else ((0, 1), (1, 2), (0, 1), (0, 2)):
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
        best_sign = np.where(
            better, structure.transform_characters[g], best_sign
        ).astype(np.int8)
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
        ids = np.arange(
            cid * n_pairs + s0 * n_q, cid * n_pairs + s1 * n_q, dtype=np.int64
        )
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
    plain_code, flip_code = (
        (s_tab * q + t_tab).astype(np.int32),
        (s_fl * q + t_fl).astype(np.int32),
    )

    codes = []
    for i in range(dim):
        j = int(structure.case_source_axis[cid, i])
        orient = int(structure.case_orientation[cid, i])
        code_tab = (
            flip_code
            if orient < 0
            else (
                np.where(flip_smaller, flip_code, plain_code)
                if orient == 0
                else plain_code
            )
        )
        codes.append(code_tab[s_dig[:, j]][:, digits[:, j]])

    grp = structure.case_group[cid]
    for i, j in ((0, 1),) if dim == 2 else ((0, 1), (1, 2), (0, 1), (0, 2)):
        if grp[i] == grp[j]:
            codes[i], codes[j] = (
                np.minimum(codes[i], codes[j]),
                np.maximum(codes[i], codes[j]),
            )

    all_codes = np.arange(q * q, dtype=np.int64)
    rep = np.full(
        (s1 - s0, n_q), np.int64(structure.case_min[cid]) * n_pairs, dtype=np.int64
    )
    for i in range(dim):
        w = weights[i]
        rep += ((all_codes // q) * w * n_q + (all_codes % q) * w)[codes[i]]

    sign = np.ones((s1 - s0, n_q), dtype=np.int8)
    for ax in range(dim):
        tau = int(structure.case_axis_tau[cid, ax])
        if tau == 1:
            continue
        factor = (
            np.where(less, np.int8(1), np.int8(-1))
            if tau == 0
            else np.full((q, q), tau, dtype=np.int8)
        )
        sign = (sign * factor[s_dig[:, ax]][:, digits[:, ax]]).astype(np.int8)
    own = (
        np.int64(cid) * n_pairs
        + np.arange(s0, s1, dtype=np.int64)[:, None] * n_q
        + np.arange(n_q, dtype=np.int64)[None, :]
    )
    sign[rep == own] = 1
    return rep.ravel(), sign.ravel()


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
            (q2 + 1) // 2
            if any(int(structure.case_orientation[cid, i]) == 0 for i in groups[lbl])
            else q2,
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


def orbit_compact_ranks(
    structure: OrbitStructure, rep_ids: np.ndarray
) -> np.ndarray:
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
            rank = rank * _comb(
                alpha + len(axes) - 1, len(axes)
            ) + _lex_multiset_rank(vals, alpha)
        ranks[sel] += rank
    return ranks


def _compact_case_offsets(
    structure: OrbitStructure,
) -> tuple[np.ndarray, np.ndarray]:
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
    out_arr = np.empty(n_out, dtype=vals.dtype) if out is None else out
    ids_all = (
        None if entry_ids is None else np.asarray(entry_ids, dtype=np.int64).ravel()
    )
    step = max(1, int(chunk))
    for start in range(0, n_out, step):
        stop = min(n_out, start + step)
        ids = (
            np.arange(start, stop, dtype=np.int64)
            if ids_all is None
            else ids_all[start:stop]
        )
        rep, sign = canonicalize_entries(structure, ids, chunk=step)
        pos = _lookup_stored_positions(stored, rep)
        out_arr[start:stop] = sign.astype(vals.dtype) * vals[pos]
    return out_arr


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
    if not bool(
        getattr(table, "table_data_is_symmetry_reduced", False)
    ) or not hasattr(table, "_get_orbit_structure"):
        return None
    structure = table._get_orbit_structure()
    if structure is None:
        return None
    stored = np.asarray(table._get_invariant_entry_ids(), dtype=np.int64)
    if stored.size > 1 and not np.all(stored[:-1] < stored[1:]):
        stored = np.sort(stored)
    return ReducedEntryMap(structure=structure, stored_ids=stored)
