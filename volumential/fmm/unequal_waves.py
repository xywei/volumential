# SPDX-License-Identifier: MIT
"""List 3 and List 4 through plane waves, for 3D Laplace."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import pairwise
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.special import spherical_in, spherical_jn

from volumential._runtime.host import aligned_zeros


_COLUMN_STEP, _ZERO, _MAX_FAN = 4, 1.0e-13, 36
_FRAMES: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (2, 0, 1), (1, 2, 0))
_SPLIT = (((0, 2), (0, 2), (1, 3), (1, 3)), ((1, 1), (1, -1), (1, -1), (1, 1)))
_JOIN = (((0, 1), (2, 3), (0, 1), (2, 3)), ((1, 1), (1, 1), (1, -1), (-1, 1)))
_QUADRANTS = ((1, 1, 1, 1), (1, -1, 1, -1), (1, -1, -1, 1), (1, 1, -1, -1))


def _up(n: int, step: int) -> int:
    return -(-n // step) * step


@dataclass(frozen=True)
class PanelGroup:
    """Panels of a factor with the same number of columns."""

    first: int
    pan: np.ndarray
    pos: np.ndarray
    val: np.ndarray


@dataclass(frozen=True)
class WaveFactor:
    """A sparse matrix in panels of rows that share their columns."""

    n_in: int
    n_out: int
    groups: tuple[PanelGroup, ...]

    def panels_after(self, n_panel: int) -> int:
        """Return the panels of the output for *n_panel* panels of input."""
        _ = n_panel
        return self.n_out

    def work(self, n_panel: int) -> int:
        """Return the multiply-adds for one task."""
        _ = n_panel
        return sum(g.val.size for g in self.groups)

    @property
    def nbytes(self) -> int:
        """Bytes of the entries and the column indices."""
        return sum(g.pan.nbytes + g.pos.nbytes + g.val.nbytes for g in self.groups)

    def dense(self) -> np.ndarray:
        """Return the matrix, including the rows and columns of padding."""
        w = self.groups[0].val.shape[2]
        out = np.zeros((self.n_out * w, self.n_in * w))
        for g in self.groups:
            for p, (pan, pos, val) in enumerate(
                zip(g.pan, g.pos, g.val, strict=True)
            ):
                rows = (g.first + p) * w + np.arange(w)
                np.add.at(out, (rows[None], (pan * w + pos)[:, None]), val)
        return out


@dataclass(frozen=True)
class WaveCombine:
    """Sums of blocks of equal size: ``y[b] = sum_j sgn[b, j] x[blk[b, j]]``."""

    blk: np.ndarray
    sgn: np.ndarray
    width: int

    def panels_after(self, n_panel: int) -> int:
        """Return the panels of the output for *n_panel* panels of input."""
        return n_panel // int(self.blk.max() + 1) * len(self.blk)

    def work(self, n_panel: int) -> int:
        """Return the multiply-adds for one task."""
        return self.panels_after(n_panel) * self.width * self.blk.shape[1]

    @property
    def nbytes(self) -> int:
        """Bytes of the two arrays."""
        return self.blk.nbytes + self.sgn.nbytes


def _combine(blk: Any, sgn: Any, width: int, dtype: np.dtype[Any]) -> WaveCombine:
    return WaveCombine(
        np.ascontiguousarray(blk, np.int32), np.ascontiguousarray(sgn, dtype), width
    )


def _factor(
    blocks: Sequence[tuple[np.ndarray, np.ndarray]], n_in: int, width: int,
    dtype: np.dtype[Any], *, ordered: bool = False,
) -> tuple[WaveFactor, list[np.ndarray]]:
    most = max(len(cols) for cols, _ in blocks)
    panels: list[tuple[int, int, int]] = []
    for b, (cols, mat) in enumerate(blocks):
        n_col = most if ordered else _up(len(cols), min(_COLUMN_STEP, most))
        panels += [(n_col, b, r) for r in range(0, len(mat), width)]
    if not ordered:
        panels.sort(key=lambda item: item[0])
    where = [np.empty(len(mat), np.int64) for _, mat in blocks]
    groups = []
    for n_col in sorted({n for n, _, _ in panels}):
        mine = [(p, b, r) for p, (n, b, r) in enumerate(panels) if n == n_col]
        col = np.empty((len(mine), n_col), np.int64)
        val = aligned_zeros((len(mine), n_col, width), dtype)
        for i, (p, b, r) in enumerate(mine):
            cols, mat = blocks[b]
            part = np.asarray(mat[r : r + width])
            col[i], col[i, : len(cols)] = cols[0], cols
            val[i, : len(cols), : len(part)] = part.T
            where[b][r : r + width] = p * width + np.arange(len(part))
        groups.append(PanelGroup(
            mine[0][0], np.ascontiguousarray(col // width, np.int32),
            np.ascontiguousarray(col % width, np.int32), val,
        ))
    return WaveFactor(_up(n_in, width) // width, len(panels), tuple(groups)), where


def _connected_blocks(mat: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    used = np.abs(mat) > _ZERO * np.max(np.abs(mat))
    left, out = np.arange(len(mat)), []
    while left.size:
        rows = left[:1]
        while True:
            cols = np.flatnonzero(used[rows].any(axis=0))
            more = left[used[np.ix_(left, cols)].any(axis=1)]
            if more.size == rows.size:
                break
            rows = more
        out.append((rows, cols))
        left = np.setdiff1d(left, rows)
    return out


def _scatter(
    row_groups: Sequence[np.ndarray], where: Sequence[np.ndarray], n: int
) -> np.ndarray:
    at = np.empty(n, np.int64)
    for rows, pos in zip(row_groups, where, strict=True):
        at[rows] = pos
    return at


def exponential_moments(q: int, k: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return ``(cos, sin, exp)`` moments of the Lagrange basis on *q* nodes."""
    k, n = np.asarray(k, np.float64), np.arange(q)
    leg = (2 * n + 1) * legvander(leggauss(q)[0], q - 1)
    signs = np.array([1.0, 1.0, -1.0, -1.0])[n % 4]
    jn = np.stack([spherical_jn(i, k) for i in n], axis=1) * signs
    grow = np.stack([spherical_in(i, k) for i in n], axis=1) * np.exp(-k)[:, None]
    even = n % 2 == 0
    return (jn * even) @ leg.T, (jn * ~even) @ leg.T, grow @ leg.T


@dataclass(frozen=True)
class WaveSide:
    """One end of a pair: how boxes of one kind and axis send or receive."""

    index: np.ndarray
    sign: np.ndarray
    steps: tuple[WaveFactor | WaveCombine, ...]
    width: int

    def work(self, n_panel: int) -> int:
        """Return the multiply-adds of the steps for one task."""
        total = 0
        for step in self.steps:
            total += step.work(n_panel)
            n_panel = step.panels_after(n_panel)
        return total

    def panels(self, n_panel: int) -> list[int]:
        """Return the panels of a task before the steps and after each of them."""
        out = [n_panel]
        for step in self.steps:
            out.append(step.panels_after(out[-1]))
        return out

    @cached_property
    def index_panels(self) -> np.ndarray:
        """Return :attr:`index` with axes (side, panel, lane)."""
        return self.index.reshape(2, -1, self.width)

    @cached_property
    def sign_panels(self) -> np.ndarray:
        """Return :attr:`sign` with axes (side, panel, lane)."""
        return self.sign.reshape(2, -1, self.width)

    @cached_property
    def panel_of(self) -> np.ndarray:
        """Return the panels of :attr:`index`."""
        return np.ascontiguousarray(self.index // self.width, np.int32)

    @cached_property
    def lane_of(self) -> np.ndarray:
        """Return the lanes of :attr:`index`."""
        return np.ascontiguousarray(self.index % self.width, np.int32)


@dataclass(frozen=True)
class WaveTables:
    """All matrices of the plane-wave route for one order, rule and dtype."""

    order: int
    quad_order: int
    width: int
    n_wave: int
    phase: np.ndarray
    small_send: tuple[WaveSide, ...]
    large_receive: tuple[WaveSide, ...]
    large_send: tuple[WaveSide, ...]
    small_receive: tuple[WaveSide, ...]

    @cached_property
    def rows(self) -> np.ndarray:
        """Return the numbers of the panels of :attr:`phase`."""
        return np.arange(self.n_wave, dtype=np.int32)

    def sides(self, kind: int, axis: int) -> tuple[WaveSide, WaveSide]:
        """Return the sending and the receiving side of List 3 or List 4."""
        return (
            (self.small_send[axis], self.large_receive[axis])
            if kind == 3 else (self.large_send[axis], self.small_receive[axis])
        )

    def panels(self, kind: int, axis: int) -> tuple[list[int], list[int]]:
        """Return the panels of a source task and of a target task at each step."""
        send, recv = self.sides(kind, axis)
        return send.panels(send.index_panels.shape[1]), recv.panels(4 * self.n_wave)

    def nbytes(self, kind: int) -> int:
        """Bytes that List 3 or List 4 uses. Shared steps count once."""
        steps: dict[int, int] = {}
        total = self.phase.nbytes
        for axis in range(3):
            for side in self.sides(kind, axis):
                total += side.index.nbytes + side.sign.nbytes
                steps |= {id(step): step.nbytes for step in side.steps}
        return total + sum(steps.values())


@dataclass(frozen=True)
class _Rings:
    lam: np.ndarray
    angle: tuple[np.ndarray, ...]
    weight: tuple[np.ndarray, ...]
    start: np.ndarray
    size: int

    @classmethod
    def of(cls, rule: Any, width: int) -> _Rings:
        angle, weight, start, size = [], [], [], 0
        for n, w in zip(
            np.asarray(rule.n_phi_half_by_axis[0]).tolist(),
            np.asarray(rule.weights), strict=True,
        ):
            half = (n + 1) // 2
            wt = np.full(half, w / n)
            if n % 2:
                wt[-1] *= 0.5
            angle.append(np.pi * (np.arange(half) + 0.5) / n)
            weight.append(wt)
            start.append(size)
            size += _up(half, width)
        return cls(
            np.asarray(rule.s_nodes), tuple(angle), tuple(weight),
            np.array(start), size,
        )


def _wave_sides_small(
    order: int, rule: Any, rings: _Rings, width: int, dtype: np.dtype[Any]
) -> tuple[list[WaveSide], list[WaveSide]]:
    from volumential.fmm.exp_m2l import (
        build_m2e_e2l_operators,
        build_wigner_axis_rotations,
    )

    n_sh, n_lam, size = (order + 1) ** 2, rings.lam.size, rings.size
    deg = np.sqrt(np.arange(n_sh)).astype(np.int64)
    offs = np.arange(n_sh) - deg**2
    m, is_sin = (offs + 1) // 2, (offs > 0) & (offs % 2 == 0)
    receive = build_m2e_e2l_operators(order, rule).rad_e2l_val
    send = receive * ((-1.0) ** deg)[:, None]
    groups = [
        [(k, s) for k in range(int(s) or odd, order + 1) if k % 2 == odd]
        for odd in (0, 1) for s in (False, True)
    ]
    trig = [[(np.sin if s else np.cos) for _, s in g] for g in groups]
    rows = [[np.flatnonzero((m == k) & (is_sin == s)) for k, s in g] for g in groups]
    mirror = [
        (-1.0) ** (deg - m), np.where(is_sin, -1.0, 1.0),
        (-1.0) ** m * np.where(is_sin, -1.0, 1.0),
    ]
    rotations = (None, *build_wigner_axis_rotations(order)[:2])

    def mk_idx(pos: np.ndarray, sign: np.ndarray, n: int) -> tuple[Any, Any]:
        idx, sgn = np.zeros((2, n), np.int32), np.zeros((2, n), dtype)
        idx[:, : pos.size], sgn[:, : pos.size] = pos, np.stack([np.ones(n_sh), sign])
        return idx, sgn

    def rot_step(mat: np.ndarray, cur_at: np.ndarray, n_in: int):
        blks = _connected_blocks(mat)
        fac, wh = _factor(
            [(cur_at[c], mat[np.ix_(r, c)]) for r, c in blks], n_in, width, dtype
        )
        return fac, _scatter([r for r, _ in blks], wh, n_sh)

    senders, receivers = [], []
    for axis, rot in enumerate(rotations):
        steps: list[Any] = []
        at, n_in = np.arange(n_sh), n_sh
        if rot is not None:
            fac, at = rot_step(rot, at, n_in)
            steps.append(fac)
            n_in = fac.n_out * width
        fac, wh = _factor(
            [(at[r], send[r].T) for g in rows for r in g], n_in, width, dtype
        )
        steps.append(fac)
        found = iter(wh)
        ring_at = [np.stack([next(found) for _ in g]) for g in groups]
        blks_az = [
            (
                ag[:, k],
                np.stack(
                    [f(mm * a) for f, (mm, _) in zip(t, g, strict=True)], 1
                ),
            )
            for ag, g, t in zip(ring_at, groups, trig, strict=True)
            for k, a in enumerate(rings.angle)
        ]
        fac, _ = _factor(blks_az, fac.n_out * width, width, dtype, ordered=True)
        steps += [fac, _combine(*_JOIN, width, dtype)]
        s_idx, s_sgn = mk_idx(np.arange(n_sh), mirror[axis], _up(n_sh, width))
        senders.append(WaveSide(s_idx, s_sgn, tuple(steps), width))

        back = [
            (p * size + rings.start[k] + np.arange(a.size),
             (1.0 if p < 2 else -1.0)
             * np.stack([wt * f(mm * a) for f, (mm, _) in zip(t, g, strict=True)]))
            for p, (g, t) in enumerate(zip(groups, trig, strict=True))
            for k, (a, wt) in enumerate(zip(rings.angle, rings.weight, strict=True))
        ]
        fac, wh = _factor(back, 4 * size, width, dtype)
        steps = [_combine(*_SPLIT, width, dtype), fac]
        by_ring = [
            np.stack(wh[p * n_lam : (p + 1) * n_lam], axis=1) for p in range(4)
        ]
        fac, wh = _factor(
            [
                (by_ring[p][i], receive[r])
                for p, g in enumerate(rows) for i, r in enumerate(g)
            ],
            fac.n_out * width, width, dtype,
        )
        steps.append(fac)
        at = _scatter([r for g in rows for r in g], wh, n_sh)
        if rot is not None:
            fac, at = rot_step(rot.T, at, fac.n_out * width)
            steps.append(fac)
        r_idx, r_sgn = mk_idx(at, mirror[axis], n_sh)
        receivers.append(WaveSide(r_idx, r_sgn, tuple(steps), width))
    return senders, receivers


def _wave_sides_large(
    q: int, rings: _Rings, width: int, dtype: np.dtype[Any]
) -> tuple[list[WaveSide], list[WaveSide]]:
    x = leggauss(q)[0]
    half, n_lam, size = (q + 1) // 2, rings.lam.size, rings.size
    first, n_ab = q - half, half * half

    def prods(cu: Any, su: Any, cv: Any, sv: Any) -> list[np.ndarray]:
        def out(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.einsum("ja,jb->jab", a, b).reshape(len(a), n_ab)

        return [out(cu, cv), -out(su, sv), -out(su, cv), -out(cu, sv)]

    n_block = _up(n_ab * q, width)
    grow = exponential_moments(q, rings.lam)[2]
    axial, wh = _factor(
        [
            (p * n_block + ab * q + np.arange(q), grow)
            for p in range(4) for ab in range(n_ab)
        ],
        4 * n_block, width, dtype,
    )
    axial_at = np.stack(wh).reshape(4, n_ab, n_lam)
    waves = [
        prods(*(a[:, first:] for a in (
            *exponential_moments(q, lam * np.cos(ang))[:2],
            *exponential_moments(q, lam * np.sin(ang))[:2],
        )))
        for lam, ang in zip(rings.lam, rings.angle, strict=True)
    ]
    trans, _ = _factor(
        [(axial_at[p, :, k], waves[k][p]) for p in range(4) for k in range(n_lam)],
        axial.n_out * width, width, dtype, ordered=True,
    )
    all4 = np.tile(np.arange(4), (4, 1))
    send_steps = (
        _combine(all4, np.array(_QUADRANTS).T, width, dtype),
        axial, trans, _combine(*_JOIN, width, dtype),
    )
    back = [
        (p * size + rings.start[k] + np.arange(ang.size),
         prods(np.cos(ku), np.sin(ku), np.cos(kv), np.sin(kv))[p].T * wt)
        for p in range(4)
        for k, (lam, ang, wt) in enumerate(
            zip(rings.lam, rings.angle, rings.weight, strict=True)
        )
        for ku, kv in ((
            np.outer(lam * np.cos(ang), x[first:]),
            np.outer(lam * np.sin(ang), x[first:]),
        ),)
    ]
    angular, wh = _factor(back, 4 * size, width, dtype)
    ang_at = np.stack(wh).reshape(4, n_lam, n_ab)
    decay = np.exp(-np.outer(x + 1.0, rings.lam))
    radial, _ = _factor(
        [(ang_at[p, :, ab], decay) for p in range(4) for ab in range(n_ab)],
        angular.n_out * width, width, dtype, ordered=True,
    )
    recv_steps = (
        _combine(*_SPLIT, width, dtype), angular, radial,
        _combine(all4, _QUADRANTS, width, dtype),
    )
    senders, receivers, node, stride = [], [], np.arange(q), _up(q, width)
    pick = node[first:]
    on_ax = np.where(2 * pick == q - 1, 0.5, 1.0)
    q_wt = np.repeat(np.outer(on_ax, on_ax).ravel(), q)
    ones = np.ones((2, q**3), dtype)
    for frame in _FRAMES:
        send = np.zeros((2, 4 * n_block), np.int32)
        weight = np.zeros((2, 4 * n_block), dtype)
        recv = np.zeros((2, q**3), np.int32)
        for s in range(2):
            along = node if s == 0 else node[::-1]
            for quad, (su, sv) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
                u, v = (pick if t > 0 else q - 1 - pick for t in (su, sv))
                uvd = np.meshgrid(u, v, along, indexing="ij")
                flat = np.ravel_multi_index(
                    tuple(uvd[frame.index(a)].ravel() for a in range(3)), (q, q, q)
                )
                send[s, quad * n_block :][: flat.size] = flat
                weight[s, quad * n_block :][: flat.size] = q_wt
                pos = quad * n_ab * stride + np.arange(n_ab)[:, None] * stride + node
                recv[s, flat] = pos.ravel()
        senders.append(WaveSide(send, weight, send_steps, width))
        receivers.append(WaveSide(recv, ones.copy(), recv_steps, width))
    return senders, receivers


@lru_cache(maxsize=8)
def build_wave_tables(
    order: int, quad_order: int, tol: float, width: int, dtype_str: str
) -> WaveTables:
    """Build matrices for expansions of *order* and leaves of ``quad_order**3``."""
    from volumential.fmm.exp_m2l import build_exp_m2l_quadrature

    dt = np.dtype(dtype_str)
    rule = build_exp_m2l_quadrature(tol)
    rings = _Rings.of(rule, width)
    small = _wave_sides_small(order, rule, rings, width, dt)
    large = _wave_sides_large(quad_order, rings, width, dt)
    n_wave, offs = rings.size // width, np.arange(6) - 2.5
    phase = aligned_zeros((n_wave, 36, 2, width), dt)
    for lam, ang, start in zip(rings.lam, rings.angle, rings.start, strict=True):
        ku, kv = lam * np.cos(ang), lam * np.sin(ang)
        turn = np.exp(-1.5 * lam) * np.exp(
            1j * (offs[:, None, None] * ku + offs[:, None] * kv)
        ).reshape(36, -1)
        for j in range(ang.size):
            pan, lane = divmod(start + j, width)
            phase[pan, :, 0, lane], phase[pan, :, 1, lane] = (
                turn[:, j].real, turn[:, j].imag
            )
    return WaveTables(
        order, quad_order, width, n_wave, phase,
        tuple(small[0]), tuple(large[1]), tuple(large[0]), tuple(small[1]),
    )


@dataclass(frozen=True)
class WaveBatch:
    """Pairs of one axis whose waves are in memory at the same time."""

    axis: int
    src_box: np.ndarray
    src_side: np.ndarray
    n_tgt: int
    receivers: tuple[tuple[np.ndarray, np.ndarray], ...]
    src: np.ndarray
    tgt: np.ndarray
    shift: tuple[np.ndarray, np.ndarray]

    @property
    def nbytes(self) -> int:
        """Bytes of the index arrays."""
        return sum(a.nbytes for a in (
            self.src_box, self.src_side, self.src, self.tgt, *self.shift,
            *(a for pair in self.receivers for a in pair),
        ))


class UnbalancedTreeError(ValueError):
    """The tree has pairs outside the range of the plane waves."""

    def __init__(self) -> None:
        super().__init__(
            "the plane-wave route of List 3 and List 4 needs a 2:1 balanced tree"
        )


def wave_directions(offset: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return axis, side and transverse shifts of pairs."""
    axis = np.full(len(offset), 3, np.int64)
    for a in (2, 1, 0):
        axis[np.abs(offset[:, _FRAMES[a][2]]) == 5] = a
    if np.any(axis == 3) or np.any(np.abs(offset) > 5) or np.any(offset % 2 == 0):
        raise UnbalancedTreeError
    u, v, d = np.take_along_axis(offset, np.array(_FRAMES)[axis], axis=1).T
    shift = [6 * ((s * u + 5) // 2) + (v + 5) // 2 for s in (1, -1)]
    return axis, (d < 0).astype(np.int64), np.stack(shift, axis=1)


def _cuts(
    src: np.ndarray, tgt: np.ndarray, most_src: int, most_tgt: int
) -> list[int]:
    n = src.size
    order = np.lexsort((np.arange(n), src))
    same = np.flatnonzero(src[order[1:]] == src[order[:-1]])
    last = np.full(n, -1, np.int64)
    last[order[same + 1]] = order[same]
    new_tgt, cuts, a = np.r_[True, tgt[1:] != tgt[:-1]], [0], 0
    while a < n:
        sz = 16 * max(most_src, most_tgt)
        while True:
            b = min(n, a + sz)
            over = np.flatnonzero(
                (np.cumsum(last[a:b] < a) > most_src)
                | (np.cumsum(new_tgt[a:b]) > most_tgt)
            )
            if over.size or b == n:
                break
            sz *= 2
        if over.size:
            b = a + int(np.flatnonzero(new_tgt[a : a + int(over[0]) + 1])[-1])
        cuts.append(b)
        a = b
    return cuts


def build_wave_batches(
    kind: Literal[3, 4], slot_s: np.ndarray, slot_l: np.ndarray,
    position: np.ndarray, *, tile: int, max_tasks: tuple[int, int],
) -> tuple[WaveBatch, ...]:
    """Sort the pairs of a list into batches within task budgets."""
    if np.any(position[:, 0] != 1):
        raise UnbalancedTreeError
    most_src, most_tgt = (
        max(int(n) // tile * tile, _up(least, tile))
        for n, least in zip(max_tasks, (_MAX_FAN, 1), strict=True)
    )
    axis, side, shift = wave_directions(
        position[:, 1:] if kind == 3 else -position[:, 1:]
    )
    src, tgt = (slot_s, slot_l) if kind == 3 else (slot_l, slot_s)
    src, tgt = 2 * src.astype(np.int64) + side, 2 * tgt.astype(np.int64) + side
    out = []
    for ax in range(3):
        rows = np.flatnonzero(axis == ax)
        if not rows.size:
            continue
        rows = rows[np.lexsort((src[rows], tgt[rows]))]
        for a, b in pairwise(_cuts(src[rows], tgt[rows], most_src, most_tgt)):
            run = rows[a:b]
            st, sno = np.unique(src[run], return_inverse=True)
            tt, tno = np.unique(tgt[run], return_inverse=True)
            pad = np.repeat(st[-1:], _up(st.size, tile) - st.size)
            st = np.concatenate([st, pad])
            recvs = tuple(
                ((tk := np.flatnonzero(tt % 2 == s)).astype(np.int32),
                 (tt[tk] // 2).astype(np.int32))
                for s in range(2)
            )
            out.append(WaveBatch(
                ax, (st // 2).astype(np.int32), (st % 2).astype(np.int32),
                _up(tt.size, tile), recvs, sno.ravel().astype(np.int32),
                tno.ravel().astype(np.int32),
                (shift[run, 0].astype(np.int32), shift[run, 1].astype(np.int32)),
            ))
    return tuple(out)


@dataclass(frozen=True)
class WavePlan:
    """All pairs of List 3 or of List 4 for the plane-wave route."""

    kind: int
    dtype: np.dtype[Any]
    n_pairs: int
    n_src: int
    n_tgt: int
    n_in: int
    n_out: int
    node_idx: np.ndarray
    mode_rows: tuple[tuple[int, np.ndarray], ...]
    mode_scale: np.ndarray
    tables: WaveTables
    batches: tuple[WaveBatch, ...]
    n_matrices = 0

    @property
    def parts(self) -> tuple[WavePlan, ...]:
        """Return the plan as its only part."""
        return (self,)

    @property
    def matrix_bytes(self) -> int:
        """Bytes of the sparse factors and the phases."""
        return self.tables.nbytes(self.kind)

    @property
    def work(self) -> int:
        """Multiply-adds of one apply, without the copies."""
        tabs, waves, total = self.tables, 4 * self.tables.n_wave, 0
        for b in self.batches:
            send, recv = tabs.sides(self.kind, b.axis)
            total += (
                send.work(send.index_panels.shape[1]) * b.src_box.size
                + recv.work(waves) * b.n_tgt
                + 2 * waves * tabs.width * b.src.size
            )
        return total

    @property
    def index_bytes(self) -> int:
        """Bytes of the index arrays of boxes and pairs."""
        arrs = [self.node_idx, self.mode_scale, *(r for _, r in self.mode_rows)]
        return sum(a.nbytes for a in arrs) + sum(b.nbytes for b in self.batches)


def build_wave_plan(
    kind: Literal[3, 4], *, small: np.ndarray, large: np.ndarray,
    coords: np.ndarray, levels: np.ndarray, level_starts: np.ndarray,
    level_scale: Callable[[int], float],
    node_index: Callable[[np.ndarray], np.ndarray],
    tables: WaveTables, dtype: Any, tile: int, max_tasks: tuple[int, int],
) -> WavePlan:
    """Build the plane-wave plan of List 3 or List 4."""
    from volumential.fmm.unequal_lists import _box_copy_arrays, box_positions

    small, large = np.asarray(small, np.int64), np.asarray(large, np.int64)
    levels = np.asarray(levels)
    box_s, slot_s = np.unique(small, return_inverse=True)
    box_l, slot_l = np.unique(large, return_inverse=True)
    batches = build_wave_batches(
        kind, slot_s.ravel(), slot_l.ravel(),
        box_positions(small, large, np.asarray(coords), levels),
        tile=tile, max_tasks=max_tasks,
    )
    ends = [
        (box_s.size, (tables.order + 1) ** 2),
        (box_l.size, tables.quad_order**3),
    ]
    (n_src, n_in), (n_tgt, n_out) = ends if kind == 3 else ends[::-1]
    dt = np.dtype(dtype)
    node_idx, mode_rows, mode_scale = _box_copy_arrays(
        box_s, box_l, levels, np.asarray(level_starts), node_index, level_scale, dt
    )
    return WavePlan(
        kind, dt, int(small.size), int(n_src), int(n_tgt), n_in, n_out,
        node_idx, mode_rows, mode_scale, tables, batches,
    )


__all__ = [
    "PanelGroup", "UnbalancedTreeError", "WaveBatch", "WaveCombine",
    "WaveFactor", "WavePlan", "WaveSide", "WaveTables", "build_wave_batches",
    "build_wave_plan", "build_wave_tables", "exponential_moments",
    "wave_directions",
]
