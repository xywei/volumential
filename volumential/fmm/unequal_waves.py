# SPDX-License-Identifier: MIT
r"""List 3 and List 4 through plane waves, for 3D Laplace.

In a 2:1 balanced tree the small box of a List 3 or List 4 pair has half the width of
the large leaf. Let the small box have width 1. Then on one axis the two boxes are
between 1 and 4 apart, and on the other axes two of their points differ by at most 4.
This is the range of the plane-wave rule of the same-level translations,

.. math::

    \frac{1}{r} \approx \operatorname{Re} \sum_k \sum_j \frac{w_k}{H_k}
        e^{-\lambda_k d} \, e^{i \lambda_k (u \cos\alpha_{kj} + v \sin\alpha_{kj})},

where :math:`d` is the distance along that axis and :math:`u, v` are the transverse
ones. So the large leaf can send or receive plane waves as one box, and a pair costs
one diagonal product instead of a dense matrix. In the engine the transverse rings
of the y and x directions are shorter than those of z, because same-level pairs need
less there. A large leaf needs the z rings on all axes.

The steps of a task (one box, one direction) are

* small box: multipole to waves, or waves to local expansion, by a rotation of the
  axis, a sum over degrees and a sum over orders,
* large leaf: node values to waves, or waves to node values, by one sum over the
  nodes of the axis and one over the transverse nodes. The density is the polynomial
  through its node values, and its waves are exact.

Both use that a sum over a ring or over mirrored nodes splits into even and odd
parts.

The rule and its use for translations are due to Greengard and Rokhlin, *A new
version of the fast multipole method for the Laplace equation in three dimensions*,
Acta Numerica 6 (1997), 229--269. The waves of a polynomial density by products of
one-dimensional integrals follow Greengard, Jiang, Rachh and Wang, *A new version of
the adaptive fast Gauss transform for discrete and continuous sources*, SIAM Rev. 66
(2024), 287--315.

This module builds the matrices (:class:`WaveTables`) and a :class:`WavePlan`, which
holds plain arrays and names no backend.
"""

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


#: Panels of a factor are sorted into groups by their number of columns, rounded up
#: to a multiple of this.
_COLUMN_STEP: int = 4

#: Entries below this, relative to the largest of a factor, are zero by symmetry.
_ZERO: float = 1.0e-13

#: Coordinates ``(u, v, d)`` of a direction along z, y and x.
_FRAMES: tuple[tuple[int, int, int], ...] = ((0, 1, 2), (2, 0, 1), (1, 2, 0))

#: Most source tasks of one target task: a leaf sees 36 small boxes along z on each
#: side, and fewer along y and x.
_MAX_FAN: int = 36


# {{{ sparse factors


@dataclass(frozen=True)
class PanelGroup:
    """Panels of a factor with the same number of columns.

    Row ``i`` of the factor is lane ``l = i % width`` of panel
    ``p = i // width - first``. Its entries are ``val[p, :, l]``, and the inputs they
    multiply are ``pan[p] * width + pos[p]``.
    """

    first: int
    pan: np.ndarray
    pos: np.ndarray
    val: np.ndarray


@dataclass(frozen=True)
class WaveFactor:
    """A sparse matrix in panels of rows that share their columns."""

    #: Panels of the input and of the output.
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
        width = self.groups[0].val.shape[2]
        out = np.zeros((self.n_out * width, self.n_in * width))
        for grp in self.groups:
            for p, (pan, pos, val) in enumerate(
                zip(grp.pan, grp.pos, grp.val, strict=True)
            ):
                rows = (grp.first + p) * width + np.arange(width)
                np.add.at(out, (rows[None], (pan * width + pos)[:, None]), val)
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


def _up(n: int, step: int) -> int:
    return -(-n // step) * step


def _factor(
    blocks: Sequence[tuple[np.ndarray, np.ndarray]],
    n_in: int,
    width: int,
    dtype: np.dtype[Any],
    *,
    ordered: bool = False,
) -> tuple[WaveFactor, list[np.ndarray]]:
    """Pack ``(columns, matrix)`` blocks; also return where their rows went.

    Every block starts a new panel. Panels with few columns come first, unless
    *ordered* asks for the order of the blocks, at the price of padding.
    """
    most = max(len(cols) for cols, _ in blocks)
    panels = []
    for b, (cols, mat) in enumerate(blocks):
        n_col = most if ordered else _up(len(cols), min(_COLUMN_STEP, most))
        panels += [(n_col, b, r) for r in range(0, len(mat), width)]
    if not ordered:
        panels.sort(key=lambda item: item[0])
    where = [np.empty(len(mat), dtype=np.int64) for _, mat in blocks]
    groups = []
    for n_col in sorted({n for n, _, _ in panels}):
        mine = [(p, b, r) for p, (n, b, r) in enumerate(panels) if n == n_col]
        col = np.empty((len(mine), n_col), dtype=np.int64)
        val = aligned_zeros((len(mine), n_col, width), dtype)
        for i, (p, b, r) in enumerate(mine):
            cols, mat = blocks[b]
            part = mat[r : r + width]
            col[i] = cols[0]
            col[i, : len(cols)] = cols
            val[i, : len(cols), : len(part)] = part.T
            where[b][r : r + width] = p * width + np.arange(len(part))
        groups.append(
            PanelGroup(
                first=mine[0][0],
                pan=np.ascontiguousarray(col // width, dtype=np.int32),
                pos=np.ascontiguousarray(col % width, dtype=np.int32),
                val=val,
            )
        )
    return WaveFactor(_up(n_in, width) // width, len(panels), tuple(groups)), where


def _connected_blocks(mat: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a matrix into ``(rows, columns)`` sets with nothing between them."""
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


# }}}


# {{{ matrices


def exponential_moments(q: int, k: np.ndarray) -> tuple[np.ndarray, ...]:
    r"""Return moments of the Lagrange basis on *q* Gauss nodes.

    For node ``a`` with weight :math:`w_a` and basis function :math:`l_a`, the arrays
    ``(len(k), q)`` are :math:`1/w_a` times the integrals over [-1, 1] of
    :math:`l_a(y)` times :math:`\cos(k y)`, :math:`\sin(k y)` and
    :math:`e^{k (y - 1)}`. They are sums over Legendre polynomials,
    :math:`\sum_{n<q} (2n+1) P_n(x_a) f_n(k)` with spherical Bessel functions
    :math:`f_n`.
    """
    k = np.asarray(k, dtype=np.float64)
    n = np.arange(q)
    leg = (2 * n + 1) * legvander(leggauss(q)[0], q - 1)
    jn = np.stack([spherical_jn(i, k) for i in n], axis=1)
    jn = jn * np.array([1.0, 1.0, -1.0, -1.0])[n % 4]
    grow = np.stack([spherical_in(i, k) for i in n], axis=1) * np.exp(-k)[:, None]
    even = n % 2 == 0
    return (jn * even) @ leg.T, (jn * ~even) @ leg.T, grow @ leg.T


@dataclass(frozen=True)
class WaveSide:
    """One end of a pair: how boxes of one kind and axis send or receive.

    ``index[s, i]`` and ``sign[s, i]`` say which number of a box is number ``i`` of
    its task; ``s`` is 0 if the target is above the source on the axis, else 1. A
    sender copies the box through them and then takes the steps. A receiver takes
    the steps, and number ``m`` of its box gets ``sign[s, m]`` times number
    ``index[s, m]`` of the task.
    """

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
        return np.ascontiguousarray(self.index // self.width, dtype=np.int32)

    @cached_property
    def lane_of(self) -> np.ndarray:
        """Return the lanes of :attr:`index`."""
        return np.ascontiguousarray(self.index % self.width, dtype=np.int32)


@dataclass(frozen=True)
class WaveTables:
    """All matrices of the plane-wave route for one order, rule and dtype."""

    order: int
    quad_order: int
    width: int
    #: Panels of waves per task, for one part and one half ring.
    n_wave: int
    #: ``(panel, 36 transverse shifts, 2, lane)``.
    phase: np.ndarray
    #: Small boxes send and large leaves receive in List 3, one entry for each axis
    #: in the order z, y, x.
    small_send: tuple[WaveSide, ...]
    large_receive: tuple[WaveSide, ...]
    #: Large leaves send and small boxes receive in List 4.
    large_send: tuple[WaveSide, ...]
    small_receive: tuple[WaveSide, ...]

    @cached_property
    def rows(self) -> np.ndarray:
        """Return the numbers of the panels of :attr:`phase`."""
        return np.arange(self.n_wave, dtype=np.int32)

    def sides(self, kind: int, axis: int) -> tuple[WaveSide, WaveSide]:
        """Return the sending and the receiving side of List 3 or List 4."""
        if kind == 3:
            return self.small_send[axis], self.large_receive[axis]
        return self.large_send[axis], self.small_receive[axis]

    def panels(self, kind: int, axis: int) -> tuple[list[int], list[int]]:
        """Return the panels of a source task and of a target task at each step.

        The last entry of a source task and the first of a target task are waves.
        """
        send, receive = self.sides(kind, axis)
        return (
            send.panels(send.index_panels.shape[1]),
            receive.panels(4 * self.n_wave),
        )

    def nbytes(self, kind: int) -> int:
        """Bytes that List 3 or List 4 uses. Shared steps count once."""
        steps: dict[int, int] = {}
        total = self.phase.nbytes
        for axis in range(3):
            for side in self.sides(kind, axis):
                total += side.index.nbytes + side.sign.nbytes
                steps |= {id(step): step.nbytes for step in side.steps}
        return total + sum(steps.values())


#: Even and odd parts of two mirrored half rings, and back. The blocks are the real
#: and the imaginary part of the first half, then of the second half.
_SPLIT = (((0, 2), (0, 2), (1, 3), (1, 3)), ((1, 1), (1, -1), (1, -1), (1, 1)))
_JOIN = (((0, 1), (2, 3), (0, 1), (2, 3)), ((1, 1), (1, 1), (1, -1), (-1, 1)))

#: The four parts even-even, odd-odd, odd-even and even-odd (columns) at the
#: transverse nodes with signs ++, +-, -+ and -- (rows).
_QUADRANTS = ((1, 1, 1, 1), (1, -1, 1, -1), (1, -1, -1, 1), (1, 1, -1, -1))


def _combine(blk: Any, sgn: Any, width: int, dtype: np.dtype[Any]) -> WaveCombine:
    return WaveCombine(
        np.ascontiguousarray(blk, dtype=np.int32),
        np.ascontiguousarray(sgn, dtype=dtype),
        width,
    )


@dataclass(frozen=True)
class _Rings:
    """Half rings of the rule: only angles up to 90 degrees are kept.

    The angle ``pi - a`` is the mirror image of ``a``. If the rule has an angle of
    90 degrees it stands for itself twice, with half the weight.
    """

    lam: np.ndarray
    angle: tuple[np.ndarray, ...]
    weight: tuple[np.ndarray, ...]
    #: First number of each ring, a multiple of the panel width.
    start: np.ndarray
    size: int

    @classmethod
    def of(cls, rule: Any, width: int) -> _Rings:
        counts = np.asarray(rule.n_phi_half_by_axis[0])
        angle, weight, start, size = [], [], [], 0
        for n, w in zip(counts.tolist(), np.asarray(rule.weights), strict=True):
            half = (n + 1) // 2
            wt = np.full(half, w / n)
            if n % 2:
                wt[-1] *= 0.5
            angle.append(np.pi * (np.arange(half) + 0.5) / n)
            weight.append(wt)
            start.append(size)
            size += _up(half, width)
        return cls(
            np.asarray(rule.s_nodes),
            tuple(angle),
            tuple(weight),
            np.array(start),
            size,
        )


def _wave_sides_small(
    order: int, rule: Any, rings: _Rings, width: int, dtype: np.dtype[Any]
) -> tuple[list[WaveSide], list[WaveSide]]:
    """Return, for each axis, how a small box sends and receives waves."""
    from volumential.fmm.exp_m2l import (
        build_m2e_e2l_operators,
        build_wigner_axis_rotations,
    )

    n_sh, n_lam, size = (order + 1) ** 2, rings.lam.size, rings.size
    deg = np.sqrt(np.arange(n_sh)).astype(np.int64)
    offs = np.arange(n_sh) - deg**2
    m, is_sin = (offs + 1) // 2, (offs > 0) & (offs % 2 == 0)
    # The local expansion of a wave has these radial factors, and its multipole
    # expansion the same up to (-1)^n.
    receive = build_m2e_e2l_operators(order, rule).rad_e2l_val
    send = receive * ((-1.0) ** deg)[:, None]
    groups = [
        [(k, s) for k in range(int(s) or odd, order + 1) if k % 2 == odd]
        for odd in (0, 1)
        for s in (False, True)
    ]
    trig = [[(np.sin if s else np.cos) for _, s in g] for g in groups]
    # Sign of each harmonic if the axis of the direction is reversed.
    mirror = [
        (-1.0) ** (deg - m),
        np.where(is_sin, -1.0, 1.0),
        (-1.0) ** m * np.where(is_sin, -1.0, 1.0),
    ]
    rotations = (None, *build_wigner_axis_rotations(order)[:2])

    def index(pos: np.ndarray, sign: np.ndarray, n: int) -> tuple[Any, Any]:
        idx, sgn = np.zeros((2, n), np.int32), np.zeros((2, n), dtype)
        idx[:, : pos.size] = pos
        sgn[:, : pos.size] = np.stack([np.ones(n_sh), sign])
        return idx, sgn

    senders, receivers = [], []
    for axis, rot in enumerate(rotations):
        # Send: rotate, sum over degrees, sum over orders, join the half rings.
        steps: list[Any] = []
        at, n_in = np.arange(n_sh), n_sh
        if rot is not None:
            blocks = _connected_blocks(rot)
            fac, where = _factor(
                [(c, rot[np.ix_(r, c)]) for r, c in blocks], n_in, width, dtype
            )
            at = np.empty(n_sh, dtype=np.int64)
            for (r, _), pos in zip(blocks, where, strict=True):
                at[r] = pos
            steps.append(fac)
            n_in = fac.n_out * width
        rows = [
            [np.flatnonzero((m == k) & (is_sin == s)) for k, s in g] for g in groups
        ]
        fac, where = _factor(
            [(at[r], send[r].T) for g in rows for r in g], n_in, width, dtype
        )
        steps.append(fac)
        found = iter(where)
        ring_at = [np.stack([next(found) for _ in g]) for g in groups]
        blocks_az = [
            (
                at_g[:, k],
                np.stack(
                    [f(mm * ang) for f, (mm, _) in zip(t, g, strict=True)], axis=1
                ),
            )
            for at_g, g, t in zip(ring_at, groups, trig, strict=True)
            for k, ang in enumerate(rings.angle)
        ]
        fac, _ = _factor(blocks_az, fac.n_out * width, width, dtype, ordered=True)
        steps += [fac, _combine(*_JOIN, width, dtype)]
        idx, sgn = index(np.arange(n_sh), mirror[axis], _up(n_sh, width))
        senders.append(WaveSide(idx, sgn, tuple(steps), width))

        # Receive: the same in reverse, with the weights of the rule.
        back = []
        for part, (g, t) in enumerate(zip(groups, trig, strict=True)):
            for k, (ang, wt) in enumerate(
                zip(rings.angle, rings.weight, strict=True)
            ):
                cols = part * size + rings.start[k] + np.arange(ang.size)
                sign = 1.0 if part < 2 else -1.0
                back.append(
                    (
                        cols,
                        sign
                        * np.stack(
                            [
                                wt * f(mm * ang)
                                for f, (mm, _) in zip(t, g, strict=True)
                            ]
                        ),
                    )
                )
        fac, where = _factor(back, 4 * size, width, dtype)
        steps = [_combine(*_SPLIT, width, dtype), fac]
        by_ring = [
            np.stack(where[p * n_lam : (p + 1) * n_lam], axis=1) for p in range(4)
        ]
        flat = [
            (by_ring[p][i], receive[r])
            for p, g in enumerate(rows)
            for i, r in enumerate(g)
        ]
        fac, where = _factor(flat, fac.n_out * width, width, dtype)
        steps.append(fac)
        at = np.empty(n_sh, dtype=np.int64)
        for r, pos in zip([r for g in rows for r in g], where, strict=True):
            at[r] = pos
        if rot is not None:
            blocks = _connected_blocks(rot.T)
            fac, where = _factor(
                [(at[c], rot.T[np.ix_(r, c)]) for r, c in blocks],
                fac.n_out * width,
                width,
                dtype,
            )
            steps.append(fac)
            at = np.empty(n_sh, dtype=np.int64)
            for (r, _), pos in zip(blocks, where, strict=True):
                at[r] = pos
        idx, sgn = index(at, mirror[axis], n_sh)
        receivers.append(WaveSide(idx, sgn, tuple(steps), width))
    return senders, receivers


def _wave_sides_large(
    q: int, rings: _Rings, width: int, dtype: np.dtype[Any]
) -> tuple[list[WaveSide], list[WaveSide]]:
    """Return, for each axis, how a large leaf sends and receives waves."""
    x = leggauss(q)[0]
    half = (q + 1) // 2  # nodes of one sign; 0 counts for both
    first = q - half
    n_ab, size, n_lam = half * half, rings.size, rings.lam.size
    parts = range(4)

    def products(cu: Any, su: Any, cv: Any, sv: Any) -> list[np.ndarray]:
        """Transverse factors of the four parts, ``(angle, node pair)``."""

        def outer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.einsum("ja,jb->jab", a, b).reshape(len(a), n_ab)

        return [outer(cu, cv), -outer(su, sv), -outer(su, cv), -outer(cu, sv)]

    # Send: even and odd parts, sum over the axis, sum over the transverse nodes.
    n_block = _up(n_ab * q, width)
    grow = exponential_moments(q, rings.lam)[2]
    axial, where = _factor(
        [
            (p * n_block + ab * q + np.arange(q), grow)
            for p in parts
            for ab in range(n_ab)
        ],
        4 * n_block,
        width,
        dtype,
    )
    axial_at = np.stack(where).reshape(4, n_ab, n_lam)
    waves = []
    for lam, ang in zip(rings.lam, rings.angle, strict=True):
        cu, su, _ = exponential_moments(q, lam * np.cos(ang))
        cv, sv, _ = exponential_moments(q, lam * np.sin(ang))
        waves.append(products(*(a[:, first:] for a in (cu, su, cv, sv))))
    transverse, _ = _factor(
        [(axial_at[p, :, k], waves[k][p]) for p in parts for k in range(n_lam)],
        axial.n_out * width,
        width,
        dtype,
        ordered=True,
    )
    all4 = np.tile(np.arange(4), (4, 1))
    send_steps = (
        _combine(all4, np.array(_QUADRANTS).T, width, dtype),
        axial,
        transverse,
        _combine(*_JOIN, width, dtype),
    )

    # Receive: split the rings, sum over angles, sum over radial nodes, join.
    back = []
    for p in parts:
        for k, (lam, ang, wt) in enumerate(
            zip(rings.lam, rings.angle, rings.weight, strict=True)
        ):
            ku, kv = (np.outer(lam * f(ang), x[first:]) for f in (np.cos, np.sin))
            mat = products(np.cos(ku), np.sin(ku), np.cos(kv), np.sin(kv))[p]
            cols = p * size + rings.start[k] + np.arange(ang.size)
            back.append((cols, mat.T * wt))
    angular, where = _factor(back, 4 * size, width, dtype)
    angular_at = np.stack(where).reshape(4, n_lam, n_ab)
    decay = np.exp(-np.outer(x + 1.0, rings.lam))
    radial, _ = _factor(
        [(angular_at[p, :, ab], decay) for p in parts for ab in range(n_ab)],
        angular.n_out * width,
        width,
        dtype,
        ordered=True,
    )
    receive_steps = (
        _combine(*_SPLIT, width, dtype),
        angular,
        radial,
        _combine(all4, _QUADRANTS, width, dtype),
    )

    senders, receivers = [], []
    node = np.arange(q)
    for frame in _FRAMES:
        send = np.zeros((2, 4 * n_block), dtype=np.int32)
        weight = np.zeros((2, 4 * n_block), dtype=dtype)
        receive = np.zeros((2, q**3), dtype=np.int32)
        for s in range(2):
            along = node if s == 0 else node[::-1]
            for quad, (su, sv) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
                pick = node[first:]
                u, v = (pick if t > 0 else q - 1 - pick for t in (su, sv))
                uvd = np.meshgrid(u, v, along, indexing="ij")
                xyz = [uvd[frame.index(a)].ravel() for a in range(3)]
                flat = np.ravel_multi_index(tuple(xyz), (q, q, q))
                send[s, quad * n_block :][: flat.size] = flat
                # A node at 0 is in two quadrants, or in four.
                on_axis = np.where(2 * pick == q - 1, 0.5, 1.0)
                weight[s, quad * n_block :][: flat.size] = np.repeat(
                    np.outer(on_axis, on_axis).ravel(), q
                )
                stride = _up(q, width)
                pos = quad * n_ab * stride + np.arange(n_ab)[:, None] * stride + node
                receive[s, flat] = pos.ravel()
        senders.append(WaveSide(send, weight, send_steps, width))
        ones = np.ones((2, q**3), dtype=dtype)
        receivers.append(WaveSide(receive, ones, receive_steps, width))
    return senders, receivers


@lru_cache(maxsize=8)
def build_wave_tables(
    order: int, quad_order: int, tol: float, width: int, dtype_str: str
) -> WaveTables:
    """Build the matrices for expansions of *order* and leaves of ``quad_order**3``.

    *tol* picks the plane-wave rule, and *width* is the length of a panel.
    """
    from volumential.fmm.exp_m2l import build_exp_m2l_quadrature

    dt = np.dtype(dtype_str)
    rule = build_exp_m2l_quadrature(tol)
    rings = _Rings.of(rule, width)
    small = _wave_sides_small(order, rule, rings, width, dt)
    large = _wave_sides_large(quad_order, rings, width, dt)

    n_wave = rings.size // width
    phase = aligned_zeros((n_wave, 36, 2, width), dt)
    offs = np.arange(6) - 2.5
    for lam, ang, start in zip(rings.lam, rings.angle, rings.start, strict=True):
        ku, kv = lam * np.cos(ang), lam * np.sin(ang)
        # The factors of the large leaf hold one more exp(-lam) of exp(-5/2 lam).
        turn = np.exp(1j * (offs[:, None, None] * ku + offs[:, None] * kv))
        turn = np.exp(-1.5 * lam) * turn.reshape(36, -1)
        for j in range(ang.size):
            pan, lane = divmod(start + j, width)
            phase[pan, :, 0, lane] = turn[:, j].real
            phase[pan, :, 1, lane] = turn[:, j].imag
    return WaveTables(
        order=order,
        quad_order=quad_order,
        width=width,
        n_wave=n_wave,
        phase=phase,
        small_send=tuple(small[0]),
        small_receive=tuple(small[1]),
        large_send=tuple(large[0]),
        large_receive=tuple(large[1]),
    )


# }}}


# {{{ plan


@dataclass(frozen=True)
class WaveBatch:
    """Pairs of one axis whose waves are in memory at the same time."""

    axis: int
    #: Box and side of each source task, filled up to whole tiles.
    src_box: np.ndarray
    src_side: np.ndarray
    #: Target tasks, tiles filled up, and for each side its tasks and their boxes.
    n_tgt: int
    receivers: tuple[tuple[np.ndarray, np.ndarray], ...]
    #: For each pair its source task, its target task, and its transverse shift for
    #: the first and the second half ring.
    src: np.ndarray
    tgt: np.ndarray
    shift: tuple[np.ndarray, np.ndarray]

    @property
    def nbytes(self) -> int:
        """Bytes of the index arrays."""
        arrays = [self.src_box, self.src_side, self.src, self.tgt, *self.shift]
        arrays += [a for pair in self.receivers for a in pair]
        return sum(a.nbytes for a in arrays)


class UnbalancedTreeError(ValueError):
    """The tree has pairs outside the range of the plane waves."""

    def __init__(self) -> None:
        super().__init__(
            "the plane-wave route of List 3 and List 4 needs a 2:1 balanced tree"
        )


def wave_directions(offset: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return axis, side and transverse shifts of pairs.

    *offset* is the center of the target minus the center of the source, in half
    widths of the small box. The axis is the first of z, y and x with an offset of
    five. The shifts, one column per half ring, number the 36 transverse offsets.
    """
    n = len(offset)
    axis = np.full(n, 3, dtype=np.int64)
    for a in (2, 1, 0):
        axis[np.abs(offset[:, _FRAMES[a][2]]) == 5] = a
    if np.any(axis == 3) or np.any(np.abs(offset) > 5) or np.any(offset % 2 == 0):
        raise UnbalancedTreeError
    u, v, d = np.take_along_axis(offset, np.array(_FRAMES)[axis], axis=1).T
    side = (d < 0).astype(np.int64)
    shift = [6 * ((s * u + 5) // 2) + (v + 5) // 2 for s in (1, -1)]
    return axis, side, np.stack(shift, axis=1)


def _cuts(
    src: np.ndarray, tgt: np.ndarray, most_src: int, most_tgt: int
) -> list[int]:
    """Cut pairs, sorted by target task, into runs with a limited number of tasks.

    No run has more than *most_src* source tasks or *most_tgt* target tasks, and no
    target task is in two runs. *most_src* must be 36 or more, which one target task
    may need.
    """
    n = src.size
    order = np.lexsort((np.arange(n), src))
    same = np.flatnonzero(src[order[1:]] == src[order[:-1]])
    last = np.full(n, -1, dtype=np.int64)
    last[order[same + 1]] = order[same]
    new_tgt = np.r_[True, tgt[1:] != tgt[:-1]]
    cuts, a = [0], 0
    while a < n:
        size = 16 * max(most_src, most_tgt)
        while True:
            b = min(n, a + size)
            n_src = np.cumsum(last[a:b] < a)
            n_tgt = np.cumsum(new_tgt[a:b])
            over = np.flatnonzero((n_src > most_src) | (n_tgt > most_tgt))
            if over.size or b == n:
                break
            size *= 2
        if over.size:
            b = a + int(over[0])
            b = a + int(np.flatnonzero(new_tgt[a : b + 1])[-1])
        cuts.append(b)
        a = b
    return cuts


def build_wave_batches(
    kind: Literal[3, 4],
    slot_s: np.ndarray,
    slot_l: np.ndarray,
    position: np.ndarray,
    *,
    tile: int,
    max_tasks: tuple[int, int],
) -> tuple[WaveBatch, ...]:
    """Sort the pairs of a list into batches.

    :arg slot_s: number of the small box of each pair.
    :arg slot_l: number of the large leaf of each pair.
    :arg position: ``(refinement, center of the large leaf minus center of the small
        box in half widths of the small box)`` for each pair.
    :arg tile: the number of tasks is filled up to a multiple of this.
    :arg max_tasks: most source tasks and most target tasks in a batch, filled up to
        whole tiles. They bound the memory of the work arrays, however large the tree
        is. A batch always has room for the 36 sources that one target may have, and
        for one tile of targets.
    """
    if np.any(position[:, 0] != 1):
        raise UnbalancedTreeError
    most_src, most_tgt = (
        max(int(n) // tile * tile, _up(least, tile))
        for n, least in zip(max_tasks, (_MAX_FAN, 1), strict=True)
    )
    offset = position[:, 1:] if kind == 3 else -position[:, 1:]
    axis, side, shift = wave_directions(offset)
    src, tgt = (slot_s, slot_l) if kind == 3 else (slot_l, slot_s)
    src, tgt = 2 * src.astype(np.int64) + side, 2 * tgt.astype(np.int64) + side

    out = []
    for ax in range(3):
        rows = np.flatnonzero(axis == ax)
        rows = rows[np.lexsort((src[rows], tgt[rows]))]
        if not rows.size:
            continue
        cuts = _cuts(src[rows], tgt[rows], most_src, most_tgt)
        for a, b in pairwise(cuts):
            run = rows[a:b]
            src_task, src_no = np.unique(src[run], return_inverse=True)
            tgt_task, tgt_no = np.unique(tgt[run], return_inverse=True)
            fill = _up(src_task.size, tile) - src_task.size
            src_task = np.concatenate([src_task, np.repeat(src_task[-1:], fill)])
            receivers = []
            for s in range(2):
                task = np.flatnonzero(tgt_task % 2 == s)
                receivers.append(
                    (task.astype(np.int32), (tgt_task[task] // 2).astype(np.int32))
                )
            out.append(
                WaveBatch(
                    axis=ax,
                    src_box=(src_task // 2).astype(np.int32),
                    src_side=(src_task % 2).astype(np.int32),
                    n_tgt=_up(tgt_task.size, tile),
                    receivers=tuple(receivers),
                    src=src_no.ravel().astype(np.int32),
                    tgt=tgt_no.ravel().astype(np.int32),
                    shift=(
                        shift[run, 0].astype(np.int32),
                        shift[run, 1].astype(np.int32),
                    ),
                )
            )
    return tuple(out)


@dataclass(frozen=True)
class WavePlan:
    """All pairs of List 3 or of List 4 for the plane-wave route.

    It has one part, since all levels of a Laplace solver share the matrices. The
    fields up to :attr:`mode_scale` are those of
    :class:`~volumential.fmm.unequal_lists.UnequalPart`.
    """

    #: 3 or 4.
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

    #: No dense matrix is stored.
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
        tabs, total = self.tables, 0
        waves = 4 * tabs.n_wave
        for batch in self.batches:
            send, receive = tabs.sides(self.kind, batch.axis)
            total += send.work(send.index_panels.shape[1]) * batch.src_box.size
            total += receive.work(waves) * batch.n_tgt
            total += 2 * waves * tabs.width * batch.src.size
        return total

    @property
    def index_bytes(self) -> int:
        """Bytes of the index arrays of boxes and pairs."""
        arrays = [self.node_idx, self.mode_scale, *(r for _, r in self.mode_rows)]
        return sum(a.nbytes for a in arrays) + sum(b.nbytes for b in self.batches)


def build_wave_plan(
    kind: Literal[3, 4],
    *,
    small: np.ndarray,
    large: np.ndarray,
    coords: np.ndarray,
    levels: np.ndarray,
    level_starts: np.ndarray,
    level_scale: Callable[[int], float],
    node_index: Callable[[np.ndarray], np.ndarray],
    tables: WaveTables,
    dtype: Any,
    tile: int,
    max_tasks: tuple[int, int],
) -> WavePlan:
    """Build the plane-wave plan of List 3 or List 4.

    :arg level_scale: factor of the expansions of a level, ``1/(4 pi b)`` for boxes
        of width ``b``.

    The other arguments are those of
    :func:`~volumential.fmm.unequal_lists.build_unequal_list_plan` and of
    :func:`build_wave_batches`.
    """
    from volumential.fmm.unequal_lists import box_positions, level_rows

    small, large = np.asarray(small, np.int64), np.asarray(large, np.int64)
    levels = np.asarray(levels)
    box_s, slot_s = np.unique(small, return_inverse=True)
    box_l, slot_l = np.unique(large, return_inverse=True)
    batches = build_wave_batches(
        kind,
        slot_s.ravel(),
        slot_l.ravel(),
        box_positions(small, large, np.asarray(coords), levels),
        tile=tile,
        max_tasks=max_tasks,
    )
    n_modes, n_node = (tables.order + 1) ** 2, tables.quad_order**3
    ends = [(box_s.size, n_modes), (box_l.size, n_node)]
    (n_src, n_in), (n_tgt, n_out) = ends if kind == 3 else ends[::-1]
    dt = np.dtype(dtype)
    return WavePlan(
        kind=kind,
        dtype=dt,
        n_pairs=int(small.size),
        n_src=int(n_src),
        n_tgt=int(n_tgt),
        n_in=n_in,
        n_out=n_out,
        node_idx=np.ascontiguousarray(node_index(box_l), dtype=np.int32),
        mode_rows=level_rows(box_s, levels, np.asarray(level_starts)),
        mode_scale=np.array(
            [level_scale(int(lev)) for lev in levels[box_s]], dtype=dt
        ),
        tables=tables,
        batches=batches,
    )


# }}}


__all__ = [
    "PanelGroup",
    "UnbalancedTreeError",
    "WaveBatch",
    "WaveCombine",
    "WaveFactor",
    "WavePlan",
    "WaveSide",
    "WaveTables",
    "build_wave_batches",
    "build_wave_plan",
    "build_wave_tables",
    "exponential_moments",
    "wave_directions",
]
