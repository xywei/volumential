# SPDX-License-Identifier: MIT
"""List 3 and List 4 with symmetry-class matrices and optional plane waves."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import permutations, product
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential._runtime.host import aligned_zeros
from volumential.fmm.list4 import list4_upsampled_q_order, list4_upsampling_matrix


if TYPE_CHECKING:
    from volumential.fmm._unequal_lists_exec import NativeCRunner, OpenCLRunner

UnequalListsRoute = Literal["auto", "planewave", "symmetric", "stored"]
UNEQUAL_LISTS_ROUTES: tuple[str, ...] = ("auto", "planewave", "symmetric", "stored")
_SYMMETRY_TOL, _WAVE_MIN_NODES, _WAVE_MAX_WORK = 1.0e-13, 8, 0.18


def check_unequal_lists_route(value: Any) -> str:
    """Return *value* if it names a route for List 3 and List 4, else raise."""
    if value not in UNEQUAL_LISTS_ROUTES:
        opts = ", ".join(map(repr, UNEQUAL_LISTS_ROUTES))
        raise ValueError(f"unknown unequal_lists={value!r}; expected one of {opts}")
    return str(value)


def resolve_unequal_lists_route(
    requested: str, *, backend: str, waves: bool = False, quad_order: int = 0
) -> tuple[str, str]:
    """Return the route for List 3 and List 4, and the reason in plain words."""
    route = check_unequal_lists_route(requested)
    if route == "planewave" and not waves:
        raise ValueError(
            "unequal_lists='planewave' needs the 3D Laplace kernel "
            "and exponential M2L"
        )
    if route != "auto":
        return route, "requested"
    if backend != "loopty-c":
        return "stored", "auto: the other routes are not timed on GPUs yet"
    if not waves:
        why = "plane waves need the 3D Laplace kernel and exponential M2L"
    elif quad_order < _WAVE_MIN_NODES:
        why = f"plane waves pay from {_WAVE_MIN_NODES} nodes per axis"
    else:
        return "planewave", "auto: measured faster in compiled C at this order"
    return "symmetric", f"auto: measured faster in compiled C; {why}"


@dataclass(frozen=True)
class UnequalListsReport:
    """Route and memory of List 3 and List 4 in one solver."""

    route: str
    reason: str
    n_pairs: tuple[int, int]
    n_matrices: tuple[int, int]
    matrix_bytes: int
    index_bytes: int
    work_bytes: int

    @property
    def total_bytes(self) -> int:
        """Bytes of matrices, indices and work arrays together."""
        return self.matrix_bytes + self.index_bytes + self.work_bytes


def signed_axis_permutations(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(axes, signs)`` of the symmetries of the *dim*-cube."""
    pairs = [
        (ax, sg) for ax in permutations(range(dim))
        for sg in product((1, -1), repeat=dim)
    ]
    return (
        np.array([ax for ax, _ in pairs], np.int64),
        np.array([sg for _, sg in pairs], np.int64),
    )


def _node_permutation(q: int, axes: np.ndarray, signs: np.ndarray) -> np.ndarray:
    dim, ticks = axes.size, 2 * np.arange(q) - (q - 1)
    pts = np.stack([g.ravel() for g in np.meshgrid(*([ticks] * dim), indexing="ij")])
    idx = (signs[:, None] * pts[axes] + (q - 1)) // 2
    return np.ravel_multi_index(tuple(idx), (q,) * dim).astype(np.int64)


def _signed_match(
    moved: np.ndarray, fixed: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray] | None:
    nm = fixed.shape[1]
    nf, n_m = np.linalg.norm(fixed, axis=0), np.linalg.norm(moved, axis=0)
    if not (np.all(nf > 0) and np.all(n_m > 0)):
        return None
    corr = np.real((moved / n_m).conj().T @ (fixed / nf))
    perm = np.argmax(np.abs(corr), axis=1)
    if np.unique(perm).size != nm:
        return None
    sign = np.where(corr[np.arange(nm), perm] < 0, -1.0, 1.0)
    miss = np.linalg.norm(moved - sign * fixed[:, perm], axis=0)
    return (perm, sign) if np.max(miss) <= tol * np.max(nf) else None


@dataclass(frozen=True)
class BoxSymmetries:
    """Symmetries of the cube that act on an expansion by signed permutations."""

    axes: np.ndarray
    signs: np.ndarray
    node: np.ndarray
    mode: np.ndarray
    sign: np.ndarray

    def __len__(self) -> int:
        """Return the number of symmetries."""
        return len(self.axes)


def find_box_symmetries(
    modes: Callable[[np.ndarray], np.ndarray], dim: int, q: int,
    *, tol: float = _SYMMETRY_TOL,
) -> BoxSymmetries:
    """Find the symmetries of the expansion functions by evaluating them."""
    axes, signs = signed_axis_permutations(dim)
    rng = np.random.default_rng(20)
    pts = rng.standard_normal((16, dim))
    pts *= rng.uniform(1.2, 1.3, (16, 1)) / np.linalg.norm(pts, axis=1)[:, None]
    moved = np.concatenate([signs[g] * pts[:, axes[g]] for g in range(len(axes))])
    vals = np.asarray(modes(moved)).reshape(len(axes), len(pts), -1)
    nm = vals.shape[2]
    keep, mode, sign = [0], [np.arange(nm)], [np.ones(nm)]
    for g in range(1, len(axes)):
        found = _signed_match(vals[g], vals[0], tol)
        if found is not None:
            keep.append(g)
            mode.append(found[0])
            sign.append(found[1])
    return BoxSymmetries(
        axes[keep], signs[keep],
        np.stack([_node_permutation(q, axes[g], signs[g]) for g in keep]),
        np.stack(mode), np.stack(sign),
    )


def _position_classes(
    keys: np.ndarray, sym: BoxSymmetries
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    slot = {tuple(k): i for i, k in enumerate(keys.tolist())}
    cls = np.full(len(keys), -1, np.int64)
    elem, reps = np.zeros(len(keys), np.int64), []
    for i, key in enumerate(keys):
        if cls[i] >= 0:
            continue
        for g, img in enumerate((sym.signs * key[1:][sym.axes]).tolist()):
            j = slot.get((int(key[0]), *img))
            if j is not None and cls[j] < 0:
                cls[j], elem[j] = len(reps), g
        reps.append(i)
    return np.array(reps, np.int64), cls, elem


@dataclass(frozen=True)
class LevelModes:
    """Expansion descriptor for one level."""

    key: Any
    scale: float
    n_modes: int
    modes: Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class PairClass:
    """Pairs that multiply the same matrix, sorted by target."""

    mat: np.ndarray
    src: np.ndarray
    tgt: np.ndarray
    sym: np.ndarray


@dataclass(frozen=True)
class UnequalPart:
    """Pairs of the levels that share their matrices."""

    n_src: int
    n_tgt: int
    n_in: int
    n_out: int
    in_idx: np.ndarray
    in_sgn: np.ndarray
    out_idx: np.ndarray
    out_sgn: np.ndarray
    classes: tuple[PairClass, ...]
    node_idx: np.ndarray
    mode_rows: tuple[tuple[int, np.ndarray], ...]
    mode_scale: np.ndarray

    @property
    def matrix_bytes(self) -> int:
        """Bytes of the matrices."""
        return sum(c.mat.nbytes for c in self.classes)

    @property
    def index_bytes(self) -> int:
        """Bytes of the index arrays."""
        return sum(a.nbytes for a in (
            self.in_idx, self.in_sgn, self.out_idx, self.out_sgn, self.node_idx,
            self.mode_scale, *(r for _, r in self.mode_rows),
            *(a for c in self.classes for a in (c.src, c.tgt, c.sym)),
        ))


@dataclass(frozen=True)
class UnequalListPlan:
    """All pairs of List 3 or of List 4, for every backend."""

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
    n_out, n_in = mat.shape
    n_pan = -(-n_out // width)
    out = aligned_zeros((n_pan, n_in, width), dtype)
    for p in range(n_pan):
        blk = mat[p * width : (p + 1) * width]
        out[p, :, : len(blk)] = blk.T
    return out


def box_positions(
    fine: np.ndarray, coarse: np.ndarray, coords: np.ndarray, levels: np.ndarray
) -> np.ndarray:
    """Return ``(refinement, position...)`` of coarse boxes seen from fine ones."""
    dlev = levels[fine].astype(np.int64) - levels[coarse].astype(np.int64)
    up = np.left_shift(1, np.maximum(dlev, 0))[:, None]
    dn = np.left_shift(1, np.maximum(-dlev, 0))[:, None]
    pos = (
        (2 * coords[coarse].astype(np.int64) + 1) * up
        - (2 * coords[fine].astype(np.int64) + 1) * dn
    )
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


def _box_copy_arrays(
    box_s: np.ndarray, box_l: np.ndarray, levels: np.ndarray,
    level_starts: np.ndarray, node_index: Callable[[np.ndarray], np.ndarray],
    scale_fn: Callable[[int], float], dtype: np.dtype[Any],
) -> tuple[np.ndarray, tuple[tuple[int, np.ndarray], ...], np.ndarray]:
    return (
        np.ascontiguousarray(node_index(box_l), np.int32),
        level_rows(box_s, levels, level_starts),
        np.array([scale_fn(int(lev)) for lev in levels[box_s]], dtype=dtype),
    )


def build_unequal_list_plan(
    kind: Literal[3, 4], *, small: np.ndarray, large: np.ndarray,
    coords: np.ndarray, levels: np.ndarray, level_starts: np.ndarray,
    quad_order: int, level_modes: Callable[[int], LevelModes],
    node_index: Callable[[np.ndarray], np.ndarray], dtype: Any, width: int,
    is_complex: bool = False, upsampling: float = 1.0,
) -> UnequalListPlan:
    """Build the symmetric plan of List 3 or List 4."""
    small, large = np.asarray(small, np.int64), np.asarray(large, np.int64)
    coords, levels = np.asarray(coords), np.asarray(levels)
    dt, dim, q = np.dtype(dtype), coords.shape[1], int(quad_order)
    rule: np.ndarray | None = None
    if kind == 4:
        nodes, rule = list4_upsampling_matrix(
            q, list4_upsampled_q_order(q, upsampling), dim
        )
        unit = 0.5 * np.asarray(nodes, np.float64).T
    else:
        grid = np.meshgrid(*([0.5 * leggauss(q)[0]] * dim), indexing="ij")
        unit = np.stack([g.ravel() for g in grid], axis=-1)
    groups: dict[Any, list[int]] = {}
    specs: dict[int, LevelModes] = {}
    for lev in np.unique(levels[small]).tolist():
        specs[lev] = level_modes(lev)
        groups.setdefault(specs[lev].key, []).append(lev)
    parts = tuple(
        _build_part(
            kind, small[sel], large[sel], coords, levels, np.asarray(level_starts),
            {lev: specs[lev] for lev in levs}, (unit, rule), q, node_index,
            dt, int(width), is_complex,
        )
        for levs in groups.values()
        for sel in (np.isin(levels[small], levs),)
    )
    return UnequalListPlan(kind, dt, bool(is_complex), int(small.size), parts)


def _pair_class(
    mat: np.ndarray, src: np.ndarray, tgt: np.ndarray, sym: np.ndarray,
    width: int, dtype: np.dtype[Any],
) -> PairClass:
    return PairClass(
        _panels(mat, width, dtype), np.ascontiguousarray(src, np.int32),
        np.ascontiguousarray(tgt, np.int32), np.ascontiguousarray(sym, np.int32),
    )


def _build_part(
    kind: int, small: np.ndarray, large: np.ndarray, coords: np.ndarray,
    levels: np.ndarray, level_starts: np.ndarray, specs: dict[int, LevelModes],
    nodes: tuple[np.ndarray, np.ndarray | None], q: int,
    node_index: Callable[[np.ndarray], np.ndarray], dtype: np.dtype[Any],
    width: int, is_complex: bool,
) -> UnequalPart:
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
    ones = np.ones(sym.node.shape)
    if kind == 3:
        inv_m = np.argsort(sym.mode, axis=1)
        in_idx, in_sgn = inv_m, np.take_along_axis(sym.sign, inv_m, axis=1)
        out_idx, out_sgn = np.argsort(sym.node, axis=1), ones
        src, tgt, n_src, n_tgt = slot_s, slot_l, box_s.size, box_l.size
    else:
        in_idx, in_sgn, out_idx, out_sgn = sym.node, ones, sym.mode, sym.sign
        src, tgt, n_src, n_tgt = slot_l, slot_s, box_l.size, box_s.size
    if is_complex:
        in_idx = np.concatenate([in_idx, in_idx])
        in_sgn = np.concatenate([in_sgn, -in_sgn])
        out_idx = np.concatenate([out_idx, out_idx])
        out_sgn = np.concatenate([out_sgn, out_sgn])

    order = np.lexsort((src, tgt, pair_cls))
    cuts = np.searchsorted(pair_cls[order], np.arange(len(reps) + 1))
    classes: list[PairClass] = []
    for c, rep in enumerate(reps.tolist()):
        rows, dlev = order[cuts[c] : cuts[c + 1]], int(keys[rep, 0])
        val = spec.modes(
            0.5 * 0.5 ** max(-dlev, 0) * keys[rep, 1:] + 2.0**dlev * unit
        )
        mat = val if rule is None else val.T @ rule
        s, t, g = src[rows], tgt[rows], pair_sym[rows]
        if is_complex:
            t2, n_g = np.concatenate([t, t + n_tgt]), len(sym)
            classes += [
                _pair_class(np.real(mat), np.concatenate([s, s + n_src]), t2,
                            np.concatenate([g, g]), width, dtype),
                _pair_class(np.imag(mat), np.concatenate([s + n_src, s]), t2,
                            np.concatenate([g + n_g, g]), width, dtype),
            ]
        else:
            classes.append(_pair_class(np.real(mat), s, t, g, width, dtype))
    node_idx, mode_rows, mode_scale = _box_copy_arrays(
        box_s, box_l, levels, level_starts, node_index,
        lambda lev: specs[lev].scale, dtype,
    )
    twice = 2 if is_complex else 1
    return UnequalPart(
        twice * int(n_src), twice * int(n_tgt), in_idx.shape[1], out_idx.shape[1],
        np.ascontiguousarray(in_idx, np.int32),
        np.ascontiguousarray(in_sgn, dtype),
        np.ascontiguousarray(out_idx, np.int32),
        np.ascontiguousarray(out_sgn, dtype),
        tuple(classes), node_idx, mode_rows, mode_scale,
    )


class UnequalLists:
    """List 3 and List 4 of one solver by the symmetric or the plane-wave route."""

    def __init__(
        self, engine: Any, requested: str, *, backend: str,
        wave_tol: float | None = None,
    ) -> None:
        self._engine, self._native_c = engine, backend == "loopty-c"
        self._wave_tol, self._is_auto = wave_tol, requested == "auto"
        self.route, self.reason = resolve_unequal_lists_route(
            requested, backend=backend, waves=wave_tol is not None,
            quad_order=int(engine.quad_order),
        )
        self._runners: dict[tuple[Any, ...], NativeCRunner | OpenCLRunner] = {}

    @property
    def active(self) -> bool:
        """Whether this class does the lists, and not the stored route."""
        return self.route != "stored"

    def _plan_base(self, kind: Any, small: Any, large: Any) -> dict[str, Any]:
        eng = self._engine
        return {
            "small": small, "large": large, "coords": eng.geometry.box_coords,
            "levels": eng.geometry.box_levels,
            "level_starts": eng._level_start_box_nrs,
            "node_index": lambda boxes: eng._unequal_node_index(kind, boxes),
            "dtype": np.dtype(eng.work_dtype),
        }

    def _runner(
        self, key: tuple[Any, ...], pairs: Callable[[], tuple[Any, Any]]
    ) -> NativeCRunner | OpenCLRunner:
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
        from volumential.fmm import _unequal_waves_exec as ex
        from volumential.fmm.unequal_waves import (
            UnbalancedTreeError,
            build_wave_plan,
            build_wave_tables,
        )

        assert self._wave_tol is not None
        eng, dt = self._engine, np.dtype(self._engine.work_dtype)
        undecided = self._is_auto and not self._runners
        tables = build_wave_tables(
            eng.order, eng.quad_order, float(self._wave_tol),
            ex.wave_panel_width(dt), dt.str,
        )
        try:
            plan = build_wave_plan(
                kind, **self._plan_base(kind, small, large),
                level_scale=lambda lev: eng._unequal_level_modes(kind, lev).scale,
                tables=tables, tile=ex.TILE_TASKS,
                max_tasks=ex.max_tasks(tables, kind, dt, native_c=self._native_c),
            )
        except UnbalancedTreeError:
            if not undecided:
                raise
            self.route = "symmetric"
            self.reason = "auto: plane waves need a 2:1 balanced tree"
            return None
        if undecided and (
            plan.work > _WAVE_MAX_WORK * plan.n_pairs * plan.n_in * plan.n_out
        ):
            self.route = "symmetric"
            self.reason = "auto: plane waves need too many operations on this tree"
            return None
        return (
            ex.WaveCRunner(plan)
            if self._native_c else ex.WaveOpenCLRunner(plan, eng.queue)
        )

    def _symmetric_runner(self, kind: Any, small: Any, large: Any) -> Any:
        from volumential.fmm import _unequal_lists_exec as ex

        eng, dt = self._engine, np.dtype(self._engine.work_dtype)
        w = (
            ex.native_c_panel_width(dt)
            if self._native_c else ex.opencl_panel_width()
        )
        plan = build_unequal_list_plan(
            kind, **self._plan_base(kind, small, large), quad_order=eng.quad_order,
            level_modes=lambda lev: eng._unequal_level_modes(kind, lev), width=w,
            is_complex=bool(getattr(eng, "is_complex", False)),
            upsampling=eng.list4_upsampling,
        )
        return (
            ex.NativeCRunner(plan)
            if self._native_c else ex.OpenCLRunner(plan, eng.queue)
        )

    def _apply(
        self, runner: Any, expansions: Any, values: Any, n_rhs: int, wait_for: Any
    ) -> Any:
        if self._native_c:
            runner.apply(expansions, values, n_rhs=n_rhs)
            return None
        return runner.run(self._engine.queue, expansions, values, wait_for=wait_for)

    def list3(
        self, target_boxes: Sequence[Any], infos: Sequence[Any],
        multipoles: Sequence[Any], potentials: Sequence[Any],
        *, n_rhs: int = 1, wait_for: Any = None,
    ) -> Any:
        """Add List 3 to *potentials*, given per source level."""
        from volumential._runtime.device import to_host

        q = self._engine.queue
        counts = tuple(
            0 if inf is None else int(getattr(inf, "count", 0)) for inf in infos
        )

        def pairs() -> tuple[np.ndarray, np.ndarray]:
            sm, lg = [], []
            for boxes, inf, cnt in zip(target_boxes, infos, counts, strict=False):
                if cnt:
                    st = np.asarray(to_host(q, inf.starts), np.int64)
                    sm.append(np.asarray(to_host(q, inf.lists)))
                    lg.append(np.repeat(np.asarray(to_host(q, boxes)), np.diff(st)))
            return np.concatenate(sm), np.concatenate(lg)

        return self._apply(
            self._runner((3, *counts), pairs),
            multipoles, potentials, n_rhs, wait_for,
        )

    def list4(
        self, target_boxes: Any, starts: Any, lists: Any,
        strengths: Sequence[Any], locals_: Sequence[Any],
        *, n_rhs: int = 1, wait_for: Any = None,
    ) -> Any:
        """Add List 4 to *locals_*; the arguments are like those of :meth:`list3`."""
        from volumential._runtime.device import to_host

        q = self._engine.queue

        def pairs() -> tuple[np.ndarray, np.ndarray]:
            offs = np.asarray(to_host(q, starts), np.int64)
            return (
                np.repeat(np.asarray(to_host(q, target_boxes)), np.diff(offs)),
                np.asarray(to_host(q, lists)),
            )

        runner = self._runner((4, int(lists.size), int(starts.size)), pairs)
        return self._apply(runner, locals_, strengths, n_rhs, wait_for)

    def report(self) -> UnequalListsReport:
        """Return the route and the memory it holds now."""
        if not self.active:
            return UnequalListsReport(
                self.route, self.reason, **self._engine._stored_unequal_lists_bytes()
            )
        runners = list(self._runners.values())
        plans = [r.plan for r in runners]

        def per(name: str) -> tuple[int, int]:
            return (
                sum(getattr(p, name) for p in plans if p.kind == 3),
                sum(getattr(p, name) for p in plans if p.kind == 4),
            )

        return UnequalListsReport(
            self.route, self.reason, per("n_pairs"), per("n_matrices"),
            sum(r.matrix_bytes for r in runners),
            sum(r.index_bytes for r in runners), sum(r.work_bytes for r in runners),
        )


__all__ = [
    "UNEQUAL_LISTS_ROUTES", "BoxSymmetries", "LevelModes", "PairClass",
    "UnequalListPlan", "UnequalLists", "UnequalListsReport", "UnequalListsRoute",
    "UnequalPart", "build_unequal_list_plan", "check_unequal_lists_route",
    "find_box_symmetries", "resolve_unequal_lists_route",
    "signed_axis_permutations",
]
