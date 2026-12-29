# SPDX-License-Identifier: MIT
"""Implicit B_d (B_2 / B_3) group arithmetic and covariant derivative orbits."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Any

import numpy as np

from volumential.tables.orbits._signed_orbits import unfold_reduced_entries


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
        raise ValueError(
            f"implicit B_d group arithmetic requires dim 2 or 3, got {dim!r}"
        )
    return d


def encode_b_code(perm: Sequence[int], signs: Sequence[int]) -> np.integer:
    r"""Encode a hyperoctahedral element :math:`g = (\pi, s) \in B_d` into 1 byte.

    The group element acts on a vector :math:`v` by
    :math:`(g \cdot v)_k = s_{\pi(k)} v_{\pi(k)}` and on a tensor-product node
    index :math:`(i_0, \dots, i_{d-1})` by
    :math:`g(i_0, \dots, i_{d-1}) =
    (\tilde{i}_{\pi(0)}, \dots, \tilde{i}_{\pi(d-1)})`,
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
            raise ValueError(
                f"invalid B_3 b_code={code!r}; expected 6-bit code 0..61"
            )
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
    """Return all valid 1-byte ``b_code`` values of :math:`B_d`
    (8 in 2D, 48 in 3D).
    """
    return _all_b_codes_cached(dim).copy()


@lru_cache(maxsize=4)
def _bd_tables(dim: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact composition, inversion, perm, and sign lookup tables
    for :math:`B_d`.
    """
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
    return (
        np.uint8(res.item())
        if is_scalar
        else np.ascontiguousarray(res, dtype=np.uint8)
    )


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
    return (
        np.uint8(res.item())
        if is_scalar
        else np.ascontiguousarray(res, dtype=np.uint8)
    )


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
    :math:`g(i_0, \dots, i_{d-1}) =
    (\tilde{i}_{\pi(0)}, \dots, \tilde{i}_{\pi(d-1)})`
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
    res = b_code_apply_node_index(codes[..., None], base_idx, q, d, inverse=inverse)
    return np.ascontiguousarray(res, dtype=np.int32)


def canonical_orbit_index_from_vec(canonical_vec: Sequence[int]) -> int:
    """Map a canonical List 1 offset vector to its dense orbit index
    ``0..6`` (2D) or ``0..9`` (3D).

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
    """Vectorized closed-form mapping from ``(N, dim)`` canonical vectors
    to orbit indices.
    """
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
    r"""Map an integer quarter-box offset :math:`\Delta` to
    ``(canonical_orbit_key, b_code)``.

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
    sm = (
        (1 if d0 > 0 else 0)
        | ((1 if d1 > 0 else 0) << 1)
        | ((1 if d2 > 0 else 0) << 2)
    )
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
    """Vectorized integer sorting-network canonicalization for
    ``(N, dim)`` offsets.
    """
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
    :math:`\Delta_a = \operatorname{round}(
    2 (c_{\mathrm{tgt}, a} - c_{\mathrm{src}, a}) / r_{\mathrm{src}})`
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
    if not (
        math.isfinite(r_src) and r_src > 0.0 and math.isfinite(r_tgt) and r_tgt > 0.0
    ):
        raise ValueError("radius_src and radius_tgt must be finite and positive")
    c_src = np.asarray(center_src, dtype=np.float64).ravel()
    c_tgt = np.asarray(center_tgt, dtype=np.float64).ravel()
    d = _validate_bd_dim(c_src.size)
    if c_tgt.size != d:
        raise ValueError(f"center_tgt length {c_tgt.size} != center_src length {d}")
    inv_quarter = 2.0 / r_src
    delta = [
        round((float(c_tgt[ax]) - float(c_src[ax])) * inv_quarter) for ax in range(d)
    ]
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
    r_src = np.broadcast_to(
        np.asarray(radii_src, dtype=np.float64), (c_src.shape[0],)
    )
    r_tgt = np.broadcast_to(
        np.asarray(radii_tgt, dtype=np.float64), (c_src.shape[0],)
    )
    if np.any(~np.isfinite(r_src) | (r_src <= 0.0)) or np.any(
        ~np.isfinite(r_tgt) | (r_tgt <= 0.0)
    ):
        raise ValueError("radii_src and radii_tgt must be finite and positive")
    deltas = np.rint((c_tgt - c_src) * (2.0 / r_src[:, None])).astype(np.int64)
    return _offset_vecs_to_canonical_orbits_batch(deltas)


def grid_coords_to_morton_code(
    coords: Sequence[int] | np.ndarray, dim: int | None = None
) -> int | np.ndarray:
    """Interleave non-negative integer grid coordinates into a
    Z-order Morton code.
    """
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
    """De-interleave a Z-order Morton code (or array of codes) into
    integer grid coordinates.
    """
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
    r"""Pure-integer canonical orbit addressing from dyadic grid or
    Morton coordinates.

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
            f"level_tgt - level_src = {dl} > 1 does not produce an integer "
            "quarter-box offset"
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
    """Vectorized pure-integer version of
    :func:`morton_box_pair_to_canonical_orbit`.
    """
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
            raise ValueError(
                "coords_src and coords_tgt must have matching shape (N, dim)"
            )
        d = _validate_bd_dim(n_src.shape[1] if dim is None else dim)
    n = n_src.shape[0]
    l_src = np.broadcast_to(np.asarray(levels_src, dtype=np.int64), (n,))
    l_tgt = np.broadcast_to(np.asarray(levels_tgt, dtype=np.int64), (n,))
    dl = l_tgt - l_src
    if np.any(dl > 1):
        raise ValueError(
            "level_tgt - level_src > 1 does not produce integer quarter-box offsets"
        )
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
    r"""Apply the covariant :math:`B_d` action to a spatial derivative or
    tensor multi-index.

    For :math:`g = (\pi, s) \in B_d` acting on vectors by
    :math:`(g \cdot v)_k = s_{\pi(k)} v_{\pi(k)}`, input axis :math:`a` maps to
    output axis :math:`p(a) = \pi^{-1}(a)` with reflection sign :math:`s_a`:

    - First derivatives (:math:`\nabla G`):
      :math:`g \cdot \partial_a = s_a \, \partial_{p(a)}`.
    - Second derivatives / rank-2 tensors (Hessian, Stokeslet, Navier--Cauchy,
      Maxwell): :math:`g \cdot \partial_{ab} = s_a s_b \, \partial_{p(a) p(b)}`.
    - General rank-:math:`r` covariant multi-index
      :math:`\alpha = (a_0, \dots, a_{r-1})`:
      :math:`g \cdot \partial_\alpha = (\prod_m s_{a_m}) \,
      \partial_{(p(a_0), \dots, p(a_{r-1}))}`.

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
    """Return ``(canonical_component, b_code)`` minimizing the mapped tuple
    over :math:`S_d`.
    """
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
    return best_mapped, np.uint8(best_code)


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
        return (
            ((),)
            if self.order == 0
            else tuple(product(range(self.dim), repeat=self.order))
        )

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
        r"""Map ``(delta, component)`` to
        ``(canonical_component, canonical_case_vec, b_code, cov_sign)``.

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
            raise ValueError(f"component length {len(comp)} != order={self.order}")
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
                mapped_sym = (
                    tuple(sorted(mapped_exact)) if self.symmetric else mapped_exact
                )
                if mapped_sym != canon_comp:
                    continue

            mapped_vec = tuple(signs[perm[k]] * cvec[perm[k]] for k in range(d))
            # Prefer exact ordered match when component is already ordered
            # (fixes component axes strictly like NearFieldInteractionTable).
            order_pen = (
                0
                if (
                    not preserve_canonical_component_order
                    or mapped_exact == canon_comp
                )
                else 1
            )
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
        """Precompute per-case
        ``(canon_comp, canon_case_ids, b_codes, cov_signs)``.
        """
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


def _extract_single_case_matrix(
    table: Any, case_id: int, out_dtype: np.dtype
) -> np.ndarray:
    """Extract the ``(n_q, n_q)`` matrix for a single *case_id* without
    full-table unfold.
    """
    n_q = int(table.n_q_points)
    n_pairs = int(table.n_pairs)
    cid = int(case_id)
    base = np.int64(cid) * np.int64(n_pairs)
    ids = base + np.arange(n_pairs, dtype=np.int64)
    if not bool(getattr(table, "table_data_is_symmetry_reduced", False)):
        return np.asarray(table.data[ids], dtype=out_dtype).reshape(n_q, n_q)

    structure = (
        table._get_orbit_structure()
        if hasattr(table, "_get_orbit_structure")
        else None
    )
    if structure is not None:
        rids, rvals = table.get_reduced_table_data()
        vals = unfold_reduced_entries(structure, rids, rvals, ids)
        return np.asarray(vals, dtype=out_dtype).reshape(n_q, n_q)

    info = table._get_orbit_canonical_info()
    c_ids = np.asarray(info["canonical_entry_ids"][ids], dtype=np.int64)
    c_scales = np.asarray(info["canonical_scales"][ids], dtype=out_dtype)
    vals = c_scales * np.asarray(
        table.get_entry_data_for_full_indices(c_ids), dtype=out_dtype
    )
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
    r"""Reconstruct the ``(n_q, n_q)`` matrix of *component* at *case_id*
    from canonical tables.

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
