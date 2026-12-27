# SPDX-License-Identifier: MIT
"""Folded List 1 apply of a factored table on a uniform grid.

Used by :meth:`~volumential.fmm.list1_factored_table.List1FactoredTable.apply_grid`
and by the uniform solver. The method is described in
:mod:`volumential.fmm.list1_fold`. On a uniform grid the 26 neighbours form
seven groups of 2, 4 or 8 mirror images, one group for each nonzero
``(|dx|, |dy|, |dz|)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from volumential.fmm.list1_fold import FoldPattern, List1FoldPlan, parity_sign


if TYPE_CHECKING:
    from volumential.fmm.list1_factored_table import List1FactoredTable


def _neighbor_core(
    table: List1FactoredTable, delta: tuple[int, int, int]
) -> np.ndarray:
    """Return the core of *delta*, ``(n_src_active, target rows)``.

    The target rows are PDE modes, or nodes in ``"exact_orbit"`` mode.
    """
    oid, _, _, perm_idx, refl = table._offset_meta[delta]
    core = table.orbit_factors[oid].materialize_core()
    inv_g = np.argsort(table.src_perm_gather[perm_idx])
    core = core[:, inv_g] * table._src_refl_signs[refl][None, inv_g]
    if table.config.factoring_mode == "exact_orbit":
        return core[table._offset_node_perm[delta]].T
    core = table._tgt_refl_signs[refl][:, None] * core
    a_p = table._a_perm_mats[perm_idx]
    return (core if a_p is None else a_p @ core).T


def _grid_pairs(
    shape: tuple[int, int, int], delta: tuple[int, int, int], periodic: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``(targets, sources)`` with ``target - source = delta``."""
    axes_t: list[np.ndarray] = []
    axes_s: list[np.ndarray] = []
    for n, d in zip(shape, delta, strict=True):
        t = np.arange(n, dtype=np.int64)
        s = t - d
        if periodic:
            s = s % n
        else:
            keep = (s >= 0) & (s < n)
            t, s = t[keep], s[keep]
        axes_t.append(t)
        axes_s.append(s)
    _, ny, nz = shape

    def flat(ax: list[np.ndarray]) -> np.ndarray:
        x, y, z = ax
        return (
            (x[:, None, None] * ny + y[None, :, None]) * nz + z[None, None, :]
        ).ravel()

    return flat(axes_t), flat(axes_s)


class _OctantRows:
    """Even and odd parts of nodal rows on the positive octant of the grid."""

    def __init__(self, table: List1FactoredTable) -> None:
        q = table.quad_order
        q_h = (q + 1) // 2
        axis = np.arange(q - q_h, q)
        self.n_oct = q_h**3
        nodes = []
        for r in range(8):
            ix, iy, iz = ((q - 1 - axis) if r >> a & 1 else axis for a in range(3))
            nodes.append(
                (
                    (ix[:, None, None] * q + iy[None, :, None]) * q
                    + iz[None, None, :]
                ).ravel()
            )
        self.nodes = nodes
        # The nodes on a middle plane have no odd part.
        middle = np.zeros(self.n_oct, dtype=np.int64)
        if q % 2:
            grid = np.meshgrid(axis, axis, axis, indexing="ij")
            for a in range(3):
                middle |= (grid[a].ravel() == (q - 1) // 2).astype(np.int64) << a
        classes = np.repeat(np.arange(8), self.n_oct)
        self.keep = np.flatnonzero((classes & np.tile(middle, 8)) == 0)
        self.parity = classes[self.keep]

    def fold(self, mat: np.ndarray) -> np.ndarray:
        """Return ``(n, kept rows)`` coefficients of the ``(n, q^3)`` nodal *mat*."""
        parts = [mat[:, idx] for idx in self.nodes]
        coef = [
            sum(0.125 * float(parity_sign(r, k)) * parts[r] for r in range(8))
            for k in range(8)
        ]
        return np.concatenate(coef, axis=1)[:, self.keep]


class GridFold:
    """Folded List 1 of one table for one grid shape and one boundary rule."""

    def __init__(
        self, table: List1FactoredTable, shape: tuple[int, int, int], periodic: bool
    ) -> None:
        self.shape = (int(shape[0]), int(shape[1]), int(shape[2]))
        self.periodic = bool(periodic)
        self.n_boxes = self.shape[0] * self.shape[1] * self.shape[2]
        self.exact = table.config.factoring_mode == "exact_orbit"
        self._rows = _OctantRows(table) if self.exact else None
        tgt_par = self._rows.parity if self._rows is not None else table.tgt_par
        own = np.arange(self.n_boxes, dtype=np.int64)

        patterns: list[FoldPattern] = []
        for mask in range(1, 8):
            base = (mask & 1, mask >> 1 & 1, mask >> 2 & 1)
            tgts, srcs, codes = [], [], []
            for code in range(8):
                if code & ~mask:
                    continue
                dx, dy, dz = (-b if code >> a & 1 else b for a, b in enumerate(base))
                t, s = _grid_pairs(self.shape, (dx, dy, dz), self.periodic)
                tgts.append(t)
                srcs.append(s)
                codes.append(np.full(t.size, code, dtype=np.int64))
            tbox = np.concatenate(tgts)
            if tbox.size == 0:
                continue
            core = _neighbor_core(table, base)
            patterns.append(
                FoldPattern(
                    matrix=core if self._rows is None else self._rows.fold(core),
                    tbox=tbox,
                    sbox=np.concatenate(srcs),
                    code=np.concatenate(codes),
                    scale=np.ones(tbox.size),
                )
            )

        def self_pattern(matrix: np.ndarray) -> FoldPattern:
            return FoldPattern(
                matrix,
                own,
                own,
                np.zeros(self.n_boxes, dtype=np.int64),
                np.ones(self.n_boxes),
            )

        self._self_plan: List1FoldPlan | None = None
        if self._rows is None:
            assert table._self_residual_core is not None
            patterns.append(
                self_pattern(table._self_residual_core.materialize_dense().T)
            )
        else:
            # The self matrix acts on all Chebyshev modes, not on the active ones.
            assert table._self_weyl is not None
            cheb_par = np.empty(table.n_q, dtype=np.int64)
            for p, idx in enumerate(table._cheb_par_indices):
                cheb_par[idx] = p
            q = table.quad_order
            t_self = table._self_weyl.reconstruct_dense()
            v_1d = table.v_cheb_1d
            t_cheb = np.einsum(
                "tijk,ia,jb,kc->tabc",
                t_self.reshape(table.n_q, q, q, q),
                v_1d,
                v_1d,
                v_1d,
                optimize=True,
            ).reshape(table.n_q, table.n_q)
            self._self_plan = List1FoldPlan(
                [self_pattern(self._rows.fold(t_cheb.T))],
                cheb_par,
                tgt_par,
                n_sbox=self.n_boxes,
                n_tbox=self.n_boxes,
                dtype=table.dtype,
            )
            self._node_oct_idx = np.ascontiguousarray(table._oct_node_idx, np.int32)
            self._node_par_signs = np.ascontiguousarray(table._oct_par_signs)
            self._node_gidx = np.arange(
                self.n_boxes * table.n_q, dtype=np.int64
            ).reshape(self.n_boxes, table.n_q)
        self.plan = List1FoldPlan(
            patterns,
            table.src_par,
            tgt_par,
            n_sbox=self.n_boxes,
            n_tbox=self.n_boxes,
            dtype=table.dtype,
        )

    @property
    def nbytes(self) -> int:
        """Bytes of the packed matrices, index arrays and work arrays."""
        plans = [p for p in (self.plan, self._self_plan) if p is not None]
        nodes = self._node_gidx.nbytes if self.exact else 0
        return sum(p.nbytes for p in plans) + nodes

    def apply(self, src_act: np.ndarray, cheb_raw: np.ndarray) -> np.ndarray:
        """Return PDE target modes, or the nodal potential in ``"exact_orbit"`` mode.

        :arg src_act: active source modes, ``(..., n_src_active)``.
        :arg cheb_raw: all Chebyshev modes, ``(..., q^3)``.
        """
        if np.iscomplexobj(src_act) and self.plan.dtype.kind != "c":
            return self.apply(src_act.real, cheb_raw.real) + 1j * self.apply(
                src_act.imag, cheb_raw.imag
            )
        u = self.plan.apply(src_act.reshape(self.n_boxes, -1))
        if self._rows is None:
            return u.reshape(*self.shape, -1)
        from volumential.fmm.pde_conforming._native_c import (
            run_octant_butterfly_scatter_native_c,
        )

        assert self._self_plan is not None
        u += self._self_plan.apply(cheb_raw.reshape(self.n_boxes, -1))
        y_oct = np.zeros((self.n_boxes, 8 * self._rows.n_oct), dtype=u.dtype)
        y_oct[:, self._rows.keep] = u
        out = np.empty(self.n_boxes * self._node_oct_idx.size, dtype=u.dtype)
        run_octant_butterfly_scatter_native_c(
            y_oct, self._node_oct_idx, self._node_par_signs, self._node_gidx, out
        )
        return out.reshape(*self.shape, -1)


#: Folded plans one table keeps, the most recent last.
_MAX_GRID_FOLDS: int = 2


def get_grid_fold(
    table: List1FactoredTable, shape: tuple[int, int, int], periodic: bool
) -> GridFold:
    """Return the folded plan of *table* for this grid, built once and kept."""
    cache: dict[Any, GridFold] = table._grid_folds
    key = (*(int(n) for n in shape), bool(periodic))
    fold = cache.pop(key, None)
    if fold is None:
        fold = GridFold(table, shape, periodic)
        while len(cache) >= _MAX_GRID_FOLDS:
            cache.pop(next(iter(cache)))
    cache[key] = fold
    return fold
