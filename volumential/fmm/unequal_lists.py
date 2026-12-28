# SPDX-License-Identifier: MIT
r"""List 3 and List 4 with one matrix per symmetry class.

List 3 evaluates the multipole expansion of a small box at the nodes of a larger
leaf. List 4 forms the local expansion of a small box from the density on a larger
leaf. In a 2:1 balanced 3D tree a leaf sees the small boxes of either list at 152
positions, and the *stored* route keeps one matrix for each of them.

Most of these matrices are copies of each other. Let :math:`R` be a signed
permutation of the axes. It permutes the tensor Gauss nodes of a leaf. If it also
maps the expansion functions to each other up to sign, then the matrix of the
position :math:`R c` is the matrix of :math:`c` with rows and columns permuted and
signed. So the *symmetric* route stores one matrix per class of positions, 12
instead of 152 for spherical harmonics, and multiplies all pairs of one class
together. The numbers do not change, except for rounding.

The classes are those of Langston, Greengard and Zorin, *A free-space adaptive
FMM-based PDE solver in three dimensions*, Communications in
Applied Mathematics and Computational Science 6
(2011), 79--122. They use all 48 symmetries of the cube and have 6 classes; here
only the symmetries that act on the expansion by a signed permutation count. One
matrix product for all pairs of a class is due to Malhotra and Biros, *Algorithm
967: A distributed-memory fast multipole method for volume potentials*, ACM Trans.
Math. Softw. 43 (2016), 17.

This module finds the symmetries and builds a :class:`UnequalListPlan`, which
holds plain arrays and names no backend. :class:`UnequalLists` runs it for a
solver, in compiled C or in OpenCL. It also runs the *planewave* route of
:mod:`volumential.fmm.unequal_waves`, where a solver offers it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import permutations, product
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.host import aligned_zeros
from volumential.fmm.list4 import (
    list4_upsampled_q_order,
    list4_upsampling_matrix,
)


if TYPE_CHECKING:
    from volumential.fmm._unequal_lists_exec import NativeCRunner, OpenCLRunner


UnequalListsRoute = Literal["auto", "planewave", "symmetric", "stored"]

#: Values of the option ``unequal_lists``.
UNEQUAL_LISTS_ROUTES: tuple[str, ...] = (
    "auto",
    "planewave",
    "symmetric",
    "stored",
)

#: Largest difference at which two expansion functions count as equal, relative to
#: the largest function.
_SYMMETRY_TOL: float = 1.0e-13


#: ``"auto"`` takes plane waves from this many nodes per axis of a leaf, if they need
#: at most this part of the multiply-adds of dense matrices. A multiply-add of the
#: plane waves takes three to five times as long as one of a matrix product.
_WAVE_MIN_NODES: int = 8
_WAVE_MAX_WORK: float = 0.18


def check_unequal_lists_route(value: Any) -> str:
    """Return *value* if it names a route for List 3 and List 4, else raise."""
    if value not in UNEQUAL_LISTS_ROUTES:
        raise ValueError(
            f"unknown unequal_lists={value!r}; expected one of "
            f"{', '.join(map(repr, UNEQUAL_LISTS_ROUTES))}"
        )
    return str(value)


def resolve_unequal_lists_route(
    requested: str, *, backend: str, waves: bool = False, quad_order: int = 0
) -> tuple[str, str]:
    """Return the route for List 3 and List 4, and the reason in plain words.

    *waves* says whether the solver can use plane waves. ``"auto"`` takes a route
    only where it was measured faster. In compiled C these are plane waves for
    leaves with eight or more nodes per axis, and the symmetric route otherwise. An
    OpenCL device keeps the stored matrices until the others are timed on a GPU.
    """
    route = check_unequal_lists_route(requested)
    if route == "planewave" and not waves:
        raise ValueError(
            "unequal_lists='planewave' needs the 3D Laplace kernel and the "
            "exponential M2L solver"
        )
    if route != "auto":
        return route, "requested"
    if backend != "loopty-c":
        return "stored", "auto: the other routes are not timed on GPUs yet"
    if not waves:
        why = "plane waves need the 3D Laplace kernel and the exponential M2L solver"
    elif quad_order < _WAVE_MIN_NODES:
        why = f"plane waves pay from {_WAVE_MIN_NODES} nodes per axis"
    else:
        return "planewave", "auto: measured faster in compiled C at this order"
    return "symmetric", f"auto: measured faster in compiled C; {why}"


@dataclass(frozen=True)
class UnequalListsReport:
    """Route and memory of List 3 and List 4 in one solver.

    Sizes are zero before the first solve, since plans are built on first use.
    """

    #: ``"planewave"``, ``"symmetric"`` or ``"stored"``.
    route: str
    #: Why this route was taken.
    reason: str
    #: Box pairs of List 3 and List 4.
    n_pairs: tuple[int, int]
    #: Matrices kept for List 3 and List 4, over all levels.
    n_matrices: tuple[int, int]
    #: Bytes of the matrices, all copies on host and device.
    matrix_bytes: int
    #: Bytes of index arrays.
    index_bytes: int
    #: Bytes of work arrays that live between two solves.
    work_bytes: int

    @property
    def total_bytes(self) -> int:
        """Bytes of matrices, indices and work arrays together."""
        return self.matrix_bytes + self.index_bytes + self.work_bytes


# {{{ symmetries


def signed_axis_permutations(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(axes, signs)`` of the symmetries of the *dim*-cube.

    Element ``g`` maps ``v`` to ``signs[g] * v[axes[g]]``. The identity comes
    first.
    """
    pairs = [
        (ax, sg)
        for ax in permutations(range(dim))
        for sg in product((1, -1), repeat=dim)
    ]
    return (
        np.array([ax for ax, _ in pairs], dtype=np.int64),
        np.array([sg for _, sg in pairs], dtype=np.int64),
    )


def _node_permutation(q: int, axes: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Return ``nu`` with ``R t_i = t_nu(i)`` for the tensor Gauss nodes ``t``."""
    dim = axes.size
    ticks = 2 * np.arange(q) - (q - 1)
    pts = np.stack([g.ravel() for g in np.meshgrid(*([ticks] * dim), indexing="ij")])
    idx = (signs[:, None] * pts[axes] + (q - 1)) // 2
    return np.ravel_multi_index(tuple(idx), (q,) * dim).astype(np.int64)


def _signed_match(
    moved: np.ndarray, fixed: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return ``(pi, s)`` with ``moved[:, n] = s[n] fixed[:, pi[n]]``, or None."""
    n_modes = fixed.shape[1]
    norm_f = np.linalg.norm(fixed, axis=0)
    norm_m = np.linalg.norm(moved, axis=0)
    if not (np.all(norm_f > 0) and np.all(norm_m > 0)):
        return None
    corr = np.real((moved / norm_m).conj().T @ (fixed / norm_f))
    perm = np.argmax(np.abs(corr), axis=1)
    if np.unique(perm).size != n_modes:
        return None
    sign = np.where(corr[np.arange(n_modes), perm] < 0, -1.0, 1.0)
    miss = np.linalg.norm(moved - sign * fixed[:, perm], axis=0)
    return (perm, sign) if np.max(miss) <= tol * np.max(norm_f) else None


@dataclass(frozen=True)
class BoxSymmetries:
    """Symmetries of the cube that act on an expansion by signed permutations.

    For element ``g`` with the map ``R``: ``R t_i = t_node[g, i]`` for the nodes,
    and ``S_n(R x) = sign[g, n] S_mode[g, n](x)`` for the expansion functions.
    """

    axes: np.ndarray
    signs: np.ndarray
    node: np.ndarray
    mode: np.ndarray
    sign: np.ndarray

    def __len__(self) -> int:
        """Return the number of symmetries."""
        return len(self.axes)


def find_box_symmetries(
    modes: Callable[[np.ndarray], np.ndarray],
    dim: int,
    q: int,
    *,
    tol: float = _SYMMETRY_TOL,
) -> BoxSymmetries:
    """Find the symmetries of the expansion functions by evaluating them.

    *modes* maps points ``(n, dim)`` to values ``(n, n_modes)``. No property of
    the kernel or of the basis is assumed: a symmetry that does not hold to
    rounding is not used, which costs memory but not accuracy. The identity always
    is.
    """
    axes, signs = signed_axis_permutations(dim)
    n_g = len(axes)
    # The nodes of a leaf are at a distance of one or more. Points close to that,
    # because an inexact symmetry is worst there, and at nearly equal distance, so
    # that no point outweighs the others in functions that decay fast.
    rng = np.random.default_rng(20)
    pts = rng.standard_normal((16, dim))
    pts *= rng.uniform(1.2, 1.3, (16, 1)) / np.linalg.norm(pts, axis=1)[:, None]
    moved = np.concatenate([signs[g] * pts[:, axes[g]] for g in range(n_g)])
    vals = np.asarray(modes(moved)).reshape(n_g, len(pts), -1)
    n_modes = vals.shape[2]
    keep, mode, sign = [0], [np.arange(n_modes)], [np.ones(n_modes)]
    for g in range(1, n_g):
        found = _signed_match(vals[g], vals[0], tol)
        if found is not None:
            keep.append(g)
            mode.append(found[0])
            sign.append(found[1])
    return BoxSymmetries(
        axes=axes[keep],
        signs=signs[keep],
        node=np.stack([_node_permutation(q, axes[g], signs[g]) for g in keep]),
        mode=np.stack(mode),
        sign=np.stack(sign),
    )


def _position_classes(
    keys: np.ndarray, sym: BoxSymmetries
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sort positions into classes.

    *keys* has distinct rows ``(refinement, position...)``. Return the rows that
    represent a class, and for each row its class and the symmetry that maps the
    representative to it.
    """
    slot = {tuple(k): i for i, k in enumerate(keys.tolist())}
    cls = np.full(len(keys), -1, dtype=np.int64)
    elem = np.zeros(len(keys), dtype=np.int64)
    reps = []
    for i, key in enumerate(keys):
        if cls[i] >= 0:
            continue
        images = sym.signs * key[1:][sym.axes]
        for g, image in enumerate(images.tolist()):
            j = slot.get((int(key[0]), *image))
            if j is not None and cls[j] < 0:
                cls[j], elem[j] = len(reps), g
        reps.append(i)
    return np.array(reps, dtype=np.int64), cls, elem


# }}}


# {{{ plan


@dataclass(frozen=True)
class LevelModes:
    """What a solver says about the expansions of one level.

    ``modes(points)`` with points in units of the box returns ``(n, n_modes)``
    values: for List 3 the potential of each multipole coefficient at the point,
    for List 4 each local coefficient of a unit source at the point.
    """

    #: Levels with the same key share their matrices.
    key: Any
    #: Factor of the level that is not in *modes*.
    scale: float
    n_modes: int
    modes: Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class PairClass:
    """Pairs that multiply the same matrix, sorted by target."""

    #: Transposed matrix in panels of rows, ``(n_panels, n_in, width)``.
    mat: np.ndarray
    src: np.ndarray
    tgt: np.ndarray
    sym: np.ndarray


@dataclass(frozen=True)
class UnequalPart:
    """Pairs of the levels that share their matrices.

    Source ``s`` and target ``t`` of a pair number the rows of two dense arrays.
    One of them holds expansions, the other one node values. Complex data take
    two rows per box: first all real parts, then all imaginary parts.
    """

    n_src: int
    n_tgt: int
    n_in: int
    n_out: int
    #: Permutation of the inputs for each symmetry. This and the next three arrays
    #: are the arguments of the kernels that pack sources and add to targets.
    in_idx: np.ndarray
    in_sgn: np.ndarray
    out_idx: np.ndarray
    out_sgn: np.ndarray
    classes: tuple[PairClass, ...]
    #: Tree-order index of each node of each leaf.
    node_idx: np.ndarray
    #: ``(level, rows of the level array)`` for consecutive expansions.
    mode_rows: tuple[tuple[int, np.ndarray], ...]
    #: Factor of each expansion.
    mode_scale: np.ndarray

    @property
    def matrix_bytes(self) -> int:
        """Bytes of the matrices."""
        return sum(c.mat.nbytes for c in self.classes)

    @property
    def index_bytes(self) -> int:
        """Bytes of the index arrays."""
        arrays = [self.in_idx, self.in_sgn, self.out_idx, self.out_sgn]
        arrays += [self.node_idx, self.mode_scale, *(r for _, r in self.mode_rows)]
        arrays += [a for c in self.classes for a in (c.src, c.tgt, c.sym)]
        return sum(a.nbytes for a in arrays)


@dataclass(frozen=True)
class UnequalListPlan:
    """All pairs of List 3 or of List 4, for every backend."""

    #: 3 or 4.
    kind: int
    dtype: np.dtype[Any]
    is_complex: bool
    n_pairs: int
    parts: tuple[UnequalPart, ...]

    @property
    def n_matrices(self) -> int:
        """Number of stored matrices; a complex one counts once."""
        n = sum(len(p.classes) for p in self.parts)
        return n // 2 if self.is_complex else n

    @property
    def matrix_bytes(self) -> int:
        """Bytes of the matrices."""
        return sum(p.matrix_bytes for p in self.parts)

    @property
    def index_bytes(self) -> int:
        """Bytes of the index arrays."""
        return sum(p.index_bytes for p in self.parts)


def _panels(mat: np.ndarray, width: int, dtype: np.dtype[Any]) -> np.ndarray:
    """Return ``mat`` as ``(panel, column, row in the panel)``, padded with zeros."""
    n_out, n_in = mat.shape
    n_pan = -(-n_out // width)
    out = aligned_zeros((n_pan, n_in, width), dtype)
    for p in range(n_pan):
        block = mat[p * width : (p + 1) * width]
        out[p, :, : len(block)] = block.T
    return out


def _inverse(perm: np.ndarray) -> np.ndarray:
    """Return the inverse of each row of *perm*."""
    return np.argsort(perm, axis=1)


def box_positions(
    fine: np.ndarray, coarse: np.ndarray, coords: np.ndarray, levels: np.ndarray
) -> np.ndarray:
    """Return ``(refinement, position...)`` of coarse boxes seen from fine ones.

    The refinement is the level difference. The position is the difference of the
    centers in half widths of the smaller box.
    """
    dlev = levels[fine].astype(np.int64) - levels[coarse].astype(np.int64)
    up = np.left_shift(1, np.maximum(dlev, 0))[:, None]
    down = np.left_shift(1, np.maximum(-dlev, 0))[:, None]
    pos = (2 * coords[coarse].astype(np.int64) + 1) * up - (
        2 * coords[fine].astype(np.int64) + 1
    ) * down
    return np.concatenate([dlev[:, None], pos], axis=1)


def level_rows(
    boxes: np.ndarray, levels: np.ndarray, level_starts: np.ndarray
) -> tuple[tuple[int, np.ndarray], ...]:
    """Return ``(level, rows of the level array)`` for sorted *boxes*."""
    lev = levels[boxes]
    return tuple(
        (int(n), (boxes[lev == n] - level_starts[n]).astype(np.int32))
        for n in np.unique(lev)
    )


def build_unequal_list_plan(
    kind: Literal[3, 4],
    *,
    small: np.ndarray,
    large: np.ndarray,
    coords: np.ndarray,
    levels: np.ndarray,
    level_starts: np.ndarray,
    quad_order: int,
    level_modes: Callable[[int], LevelModes],
    node_index: Callable[[np.ndarray], np.ndarray],
    dtype: Any,
    width: int,
    is_complex: bool = False,
    upsampling: float = 1.0,
) -> UnequalListPlan:
    """Build the plan of List 3 or List 4.

    :arg small: for each pair the box with the expansion.
    :arg large: for each pair the leaf with the nodes. In List 3 the small box
        is the source, in List 4 it is the target.
    :arg coords: integer coordinates of the boxes on their own levels.
    :arg level_starts: first box of each level.
    :arg level_modes: the expansions of a level.
    :arg node_index: maps leaves to the tree-order indices of their nodes.
    :arg dtype: a real dtype for matrices and data.
    :arg width: rows of a matrix per panel.
    :arg upsampling: factor of the source upsampling of List 4; 1 for none.
    """
    small = np.asarray(small, dtype=np.int64)
    large = np.asarray(large, dtype=np.int64)
    coords = np.asarray(coords)
    levels = np.asarray(levels)
    dt = np.dtype(dtype)
    dim, q = coords.shape[1], int(quad_order)
    rule: np.ndarray | None = None
    if kind == 4:
        fine_q = list4_upsampled_q_order(q, upsampling)
        nodes, rule = list4_upsampling_matrix(q, fine_q, dim)
        unit = 0.5 * np.asarray(nodes, dtype=np.float64).T
    else:
        x = 0.5 * leggauss(q)[0]
        grid = np.meshgrid(*([x] * dim), indexing="ij")
        unit = np.stack([g.ravel() for g in grid], axis=-1)

    groups: dict[Any, list[int]] = {}
    specs: dict[int, LevelModes] = {}
    for lev in np.unique(levels[small]).tolist():
        specs[lev] = level_modes(lev)
        groups.setdefault(specs[lev].key, []).append(lev)

    parts = []
    for levs in groups.values():
        sel = np.isin(levels[small], levs)
        parts.append(
            _build_part(
                kind,
                small[sel],
                large[sel],
                coords,
                levels,
                np.asarray(level_starts),
                {lev: specs[lev] for lev in levs},
                (unit, rule),
                q,
                node_index,
                dt,
                int(width),
                is_complex,
            )
        )
    return UnequalListPlan(kind, dt, bool(is_complex), int(small.size), tuple(parts))


def _build_part(
    kind: int,
    small: np.ndarray,
    large: np.ndarray,
    coords: np.ndarray,
    levels: np.ndarray,
    level_starts: np.ndarray,
    specs: dict[int, LevelModes],
    nodes: tuple[np.ndarray, np.ndarray | None],
    q: int,
    node_index: Callable[[np.ndarray], np.ndarray],
    dtype: np.dtype[Any],
    width: int,
    is_complex: bool,
) -> UnequalPart:
    """Build the part of a plan whose levels share the matrices."""
    unit, rule = nodes
    spec = next(iter(specs.values()))
    sym = find_box_symmetries(spec.modes, coords.shape[1], q)
    box_s, slot_s = np.unique(small, return_inverse=True)
    box_l, slot_l = np.unique(large, return_inverse=True)

    keys, inv = np.unique(
        box_positions(small, large, coords, levels), axis=0, return_inverse=True
    )
    reps, cls_of, elem_of = _position_classes(keys, sym)
    pair_cls, pair_sym = cls_of[inv.ravel()], elem_of[inv.ravel()]

    # Permutations in the form the kernels read: a source row is read through
    # in_idx, a product row is read through out_idx.
    ones = np.ones(sym.node.shape)
    inv_mode = _inverse(sym.mode)
    if kind == 3:
        in_idx, in_sgn = inv_mode, np.take_along_axis(sym.sign, inv_mode, axis=1)
        out_idx, out_sgn = _inverse(sym.node), ones
        src, tgt, n_src, n_tgt = slot_s, slot_l, box_s.size, box_l.size
    else:
        in_idx, in_sgn = sym.node, ones
        out_idx, out_sgn = sym.mode, sym.sign
        src, tgt, n_src, n_tgt = slot_l, slot_s, box_l.size, box_s.size
    if is_complex:
        # Real rows from Re M x_re - Im M x_im and Re M x_im + Im M x_re. The
        # minus sign is a second set of symmetries.
        in_idx = np.concatenate([in_idx, in_idx])
        in_sgn = np.concatenate([in_sgn, -in_sgn])
        out_idx = np.concatenate([out_idx, out_idx])
        out_sgn = np.concatenate([out_sgn, out_sgn])

    order = np.lexsort((src, tgt, pair_cls))
    cuts = np.searchsorted(pair_cls[order], np.arange(len(reps) + 1))
    classes: list[PairClass] = []
    for c, rep in enumerate(reps.tolist()):
        rows = order[cuts[c] : cuts[c + 1]]
        dlev = int(keys[rep, 0])
        # Center and width of the large leaf in units of the small box.
        half = 0.5 * 0.5 ** max(-dlev, 0)
        val = spec.modes(half * keys[rep, 1:] + 2.0**dlev * unit)
        mat = val if rule is None else val.T @ rule
        s, t, g = src[rows], tgt[rows], pair_sym[rows]
        if is_complex:
            n_g = len(sym)
            classes += [
                _pair_class(
                    np.real(mat),
                    np.concatenate([s, s + n_src]),
                    np.concatenate([t, t + n_tgt]),
                    np.concatenate([g, g]),
                    width,
                    dtype,
                ),
                _pair_class(
                    np.imag(mat),
                    np.concatenate([s + n_src, s]),
                    np.concatenate([t, t + n_tgt]),
                    np.concatenate([g + n_g, g]),
                    width,
                    dtype,
                ),
            ]
        else:
            classes.append(_pair_class(np.real(mat), s, t, g, width, dtype))

    twice = 2 if is_complex else 1
    return UnequalPart(
        n_src=twice * int(n_src),
        n_tgt=twice * int(n_tgt),
        n_in=in_idx.shape[1],
        n_out=out_idx.shape[1],
        in_idx=np.ascontiguousarray(in_idx, dtype=np.int32),
        in_sgn=np.ascontiguousarray(in_sgn, dtype=dtype),
        out_idx=np.ascontiguousarray(out_idx, dtype=np.int32),
        out_sgn=np.ascontiguousarray(out_sgn, dtype=dtype),
        classes=tuple(classes),
        node_idx=np.ascontiguousarray(node_index(box_l), dtype=np.int32),
        mode_rows=level_rows(box_s, levels, level_starts),
        mode_scale=np.array(
            [specs[int(lev)].scale for lev in levels[box_s]], dtype=dtype
        ),
    )


def _pair_class(
    mat: np.ndarray,
    src: np.ndarray,
    tgt: np.ndarray,
    sym: np.ndarray,
    width: int,
    dtype: np.dtype[Any],
) -> PairClass:
    return PairClass(
        mat=_panels(mat, width, dtype),
        src=np.ascontiguousarray(src, dtype=np.int32),
        tgt=np.ascontiguousarray(tgt, dtype=np.int32),
        sym=np.ascontiguousarray(sym, dtype=np.int32),
    )


# }}}


# {{{ solver side


class UnequalLists:
    """List 3 and List 4 of one solver by the symmetric or the plane-wave route.

    The solver (*engine*) provides ``_unequal_level_modes(kind, level)``, which
    returns :class:`LevelModes`, ``_unequal_node_index(kind, boxes)`` with the
    tree-order indices of the nodes of leaves, and
    ``_stored_unequal_lists_bytes()`` with the memory of the stored route. A solver
    that can use plane waves gives their tolerance as *wave_tol*. Plans are built on
    first use and kept.
    """

    def __init__(
        self,
        engine: Any,
        requested: str,
        *,
        backend: str,
        wave_tol: float | None = None,
    ) -> None:
        self._engine = engine
        self._native_c = backend == "loopty-c"
        self._wave_tol = wave_tol
        #: ``"planewave"``, ``"symmetric"`` or ``"stored"``, and why. ``"auto"`` can
        #: change its choice when it sees the pairs.
        self.route, self.reason = resolve_unequal_lists_route(
            requested,
            backend=backend,
            waves=wave_tol is not None,
            quad_order=int(engine.quad_order),
        )
        self._is_auto = requested == "auto"
        self._runners: dict[tuple[Any, ...], NativeCRunner | OpenCLRunner] = {}

    @property
    def active(self) -> bool:
        """Whether this class does the lists, and not the stored route."""
        return self.route != "stored"

    def _runner(
        self, key: tuple[Any, ...], pairs: Callable[[], tuple[Any, Any]]
    ) -> NativeCRunner | OpenCLRunner:
        """Return the plan for *key*; ``pairs()`` returns small and large boxes."""
        found = self._runners.get(key)
        if found is None:
            boxes = pairs()
            if self.route == "planewave":
                found = self._wave_runner(key[0], *boxes)
            if found is None:
                found = self._symmetric_runner(key[0], *boxes)
            if self._native_c:
                self._engine._solver_calls.adopt(found._work.values())
            self._runners[key] = found
        return found

    def _wave_runner(self, kind: Any, small: Any, large: Any) -> Any:
        """Return the plan of the plane-wave route.

        ``"auto"`` looks at the pairs of the first list. If the tree is not 2:1
        balanced, or the waves need too many operations, both lists take the
        symmetric route, and the result is None.
        """
        from volumential.fmm import _unequal_waves_exec as ex
        from volumential.fmm.unequal_waves import (
            UnbalancedTreeError,
            build_wave_plan,
            build_wave_tables,
        )

        eng, dt = self._engine, np.dtype(self._engine.work_dtype)
        undecided = self._is_auto and not self._runners
        tables = build_wave_tables(
            eng.order,
            eng.quad_order,
            float(self._wave_tol),
            ex.wave_panel_width(dt),
            dt.str,
        )
        try:
            plan = build_wave_plan(
                kind,
                small=small,
                large=large,
                coords=eng.geometry.box_coords,
                levels=eng.geometry.box_levels,
                level_starts=eng._level_start_box_nrs,
                level_scale=lambda lev: eng._unequal_level_modes(kind, lev).scale,
                node_index=lambda boxes: eng._unequal_node_index(kind, boxes),
                tables=tables,
                dtype=dt,
                tile=ex.TILE_TASKS,
                max_tasks=ex.max_tasks(tables, kind, dt, native_c=self._native_c),
            )
        except UnbalancedTreeError:
            if not undecided:
                raise
            self.route = "symmetric"
            self.reason = "auto: plane waves need a 2:1 balanced tree"
            return None
        dense = plan.n_pairs * plan.n_in * plan.n_out
        if undecided and plan.work > _WAVE_MAX_WORK * dense:
            self.route = "symmetric"
            self.reason = "auto: plane waves need too many operations on this tree"
            return None
        if self._native_c:
            return ex.WaveCRunner(plan)
        return ex.WaveOpenCLRunner(plan, eng.queue)

    def _symmetric_runner(self, kind: Any, small: Any, large: Any) -> Any:
        """Return the plan of the symmetric route."""
        from volumential.fmm import _unequal_lists_exec as ex

        eng, dt = self._engine, np.dtype(self._engine.work_dtype)
        plan = build_unequal_list_plan(
            kind,
            small=small,
            large=large,
            coords=eng.geometry.box_coords,
            levels=eng.geometry.box_levels,
            level_starts=eng._level_start_box_nrs,
            quad_order=eng.quad_order,
            level_modes=lambda lev: eng._unequal_level_modes(kind, lev),
            node_index=lambda boxes: eng._unequal_node_index(kind, boxes),
            dtype=dt,
            width=(
                ex.native_c_panel_width(dt)
                if self._native_c
                else ex.opencl_panel_width()
            ),
            is_complex=bool(getattr(eng, "is_complex", False)),
            upsampling=eng.list4_upsampling,
        )
        if self._native_c:
            return ex.NativeCRunner(plan)
        return ex.OpenCLRunner(plan, eng.queue)

    def _apply(
        self, runner: Any, expansions: Any, values: Any, n_rhs: int, wait_for: Any
    ) -> Any:
        if self._native_c:
            runner.apply(expansions, values, n_rhs=n_rhs)
            return None
        return runner.run(self._engine.queue, expansions, values, wait_for=wait_for)

    def list3(
        self,
        target_boxes: Sequence[Any],
        infos: Sequence[Any],
        multipoles: Sequence[Any],
        potentials: Sequence[Any],
        *,
        n_rhs: int = 1,
        wait_for: Any = None,
    ) -> Any:
        """Add List 3 to *potentials*, given per source level.

        *multipoles* and *potentials* have one entry for real data and two, the
        real and the imaginary part, for complex data. Return the last OpenCL
        event, or None in C.
        """
        from volumential._runtime.device import to_host

        queue = self._engine.queue
        counts = tuple(
            0 if inf is None else int(getattr(inf, "count", 0)) for inf in infos
        )

        def pairs() -> tuple[np.ndarray, np.ndarray]:
            small, large = [], []
            for boxes, inf, count in zip(target_boxes, infos, counts, strict=False):
                if count:
                    starts = np.asarray(to_host(queue, inf.starts), dtype=np.int64)
                    small.append(np.asarray(to_host(queue, inf.lists)))
                    large.append(
                        np.repeat(np.asarray(to_host(queue, boxes)), np.diff(starts))
                    )
            return np.concatenate(small), np.concatenate(large)

        runner = self._runner((3, *counts), pairs)
        return self._apply(runner, multipoles, potentials, n_rhs, wait_for)

    def list4(
        self,
        target_boxes: Any,
        starts: Any,
        lists: Any,
        strengths: Sequence[Any],
        locals_: Sequence[Any],
        *,
        n_rhs: int = 1,
        wait_for: Any = None,
    ) -> Any:
        """Add List 4 to *locals_*; the arguments are like those of :meth:`list3`."""
        from volumential._runtime.device import to_host

        queue = self._engine.queue

        def pairs() -> tuple[np.ndarray, np.ndarray]:
            offs = np.asarray(to_host(queue, starts), dtype=np.int64)
            boxes = np.asarray(to_host(queue, target_boxes))
            return np.repeat(boxes, np.diff(offs)), np.asarray(to_host(queue, lists))

        runner = self._runner((4, int(lists.size), int(starts.size)), pairs)
        return self._apply(runner, locals_, strengths, n_rhs, wait_for)

    def report(self) -> UnequalListsReport:
        """Return the route and the memory it holds now."""
        if not self.active:
            stored = self._engine._stored_unequal_lists_bytes()
            return UnequalListsReport(self.route, self.reason, **stored)
        runners = list(self._runners.values())

        plans = [r.plan for r in runners]

        def per_list(name: str) -> tuple[int, int]:
            return (
                sum(getattr(p, name) for p in plans if p.kind == 3),
                sum(getattr(p, name) for p in plans if p.kind == 4),
            )

        return UnequalListsReport(
            route=self.route,
            reason=self.reason,
            n_pairs=per_list("n_pairs"),
            n_matrices=per_list("n_matrices"),
            matrix_bytes=sum(r.matrix_bytes for r in runners),
            index_bytes=sum(r.index_bytes for r in runners),
            work_bytes=sum(r.work_bytes for r in runners),
        )


# }}}


__all__ = [
    "UNEQUAL_LISTS_ROUTES",
    "BoxSymmetries",
    "LevelModes",
    "PairClass",
    "UnequalListPlan",
    "UnequalLists",
    "UnequalListsReport",
    "UnequalListsRoute",
    "UnequalPart",
    "build_unequal_list_plan",
    "check_unequal_lists_route",
    "find_box_symmetries",
    "resolve_unequal_lists_route",
    "signed_axis_permutations",
]
