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

from volumential.fmm._array_memory import retained_bytes
from volumential.fmm._list1_fold_exec import NativeCRunner
from volumential.fmm._list1_fold_kernels import native_c_fold_kernel
from volumential.fmm.list1_factored_table._symmetry import _apply_separable_3d
from volumential.fmm.list1_fold import FoldPattern, List1FoldPlan, parity_sign


if TYPE_CHECKING:
    from volumential.fmm.list1_factored_table import List1FactoredTable


#: Precomputed 8x8 normalized Walsh-Hadamard matrix for octant folding.
_H8_OCT: np.ndarray = np.ascontiguousarray(
    0.125 * parity_sign(np.arange(8)[:, None], np.arange(8)[None, :]),
    dtype=np.float64,
)


def _neighbor_core(
    table: List1FactoredTable, delta: tuple[int, int, int]
) -> np.ndarray:
    """Return the core of *delta*, ``(n_src_active, target rows)``.

    The target rows are PDE modes, or nodes in ``"exact_orbit"`` /
    ``"dense_orbit"`` mode.
    """
    oid, _, _, perm_idx, refl = table._offset_meta[delta]
    core = table.orbit_factors[oid].materialize_core()
    inv_g = np.argsort(table.src_perm_gather[perm_idx])
    core = core[:, inv_g] * table._src_refl_signs[refl][None, inv_g]
    if table.config.factoring_mode in ("exact_orbit", "dense_orbit"):
        return core[table._offset_node_perm[delta]].T
    return table._transform_tgt_modes_for_b3(core.T, perm_idx, refl)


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

    def __init__(self, quad_order: int | Any) -> None:
        q = int(getattr(quad_order, "quad_order", quad_order))
        self.quad_order = q
        self.n_q = q**3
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
        self._slot_to_keep = np.full(8 * self.n_oct, -1, dtype=np.int32)
        self._slot_to_keep[self.keep] = np.arange(self.keep.size, dtype=np.int32)

    def fold(self, mat: np.ndarray) -> np.ndarray:
        """Return ``(n, kept rows)`` coefficients of the ``(n, q^3)`` nodal *mat*."""
        n_rows = mat.shape[0]
        parts = np.stack([mat[:, idx] for idx in self.nodes], axis=0)
        # (8, 8) @ (8, n_rows * n_oct) -> (8, n_rows, n_oct) -> (n_rows, 8 * n_oct)
        folded = (
            (_H8_OCT @ parts.reshape(8, -1))
            .reshape(8, n_rows, self.n_oct)
            .transpose(1, 0, 2)
            .reshape(n_rows, 8 * self.n_oct)
        )
        return np.ascontiguousarray(folded[:, self.keep])

    def build_walsh_butterfly_tables(
        self,
        plan: List1FoldPlan,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Build ``(oct_pan, oct_lane_re, oct_keep, oct_dst, oct_lane_im)`` maps.

        Each octant point ``o in 0..n_oct-1`` reads its 8 parity sectors once
        from ``plan``'s panel-major ``u[pan, box, lane]``, runs an in-register
        8-point Walsh-Hadamard transform, and writes all 8 reflections to
        distinct slots in ``out[:, :8 * n_oct]`` (for odd ``q``, duplicate
        middle-plane reflections write to unique dummy slots ``>= q^3``).
        """
        real_dt = plan.real_dtype
        width = plan.width
        pos = plan.tgt_position
        parts = plan.parts
        n_oct = self.n_oct
        oct_pan = np.zeros((n_oct, 8), dtype=np.int32)
        oct_lane_re = np.zeros((n_oct, 8), dtype=np.int32)
        oct_lane_im = (
            np.zeros((n_oct, 8), dtype=np.int32) if parts == 2 else None
        )
        oct_keep = np.zeros((n_oct, 8), dtype=real_dt)
        for p in range(8):
            slots = p * n_oct + np.arange(n_oct, dtype=np.int64)
            kept = self._slot_to_keep[slots]
            valid = kept >= 0
            if not np.any(valid):
                continue
            m_re = parts * kept[valid]
            p_re = pos[m_re]
            oct_pan[valid, p] = p_re // width
            oct_lane_re[valid, p] = p_re % width
            if oct_lane_im is not None:
                p_im = pos[m_re + 1]
                oct_lane_im[valid, p] = p_im % width
            oct_keep[valid, p] = real_dt.type(1.0)

        # Build strictly distinct destination indices of shape (n_oct, 8) in
        # [0, 8 * n_oct). Duplicate middle-plane reflections (odd q) go to
        # unique dummy slots >= n_q so ISL proves zero write conflicts.
        raw_dst = np.stack(self.nodes, axis=1).astype(np.int32)  # (n_oct, 8)
        oct_dst = raw_dst.copy()
        if 8 * n_oct > self.n_q:
            seen: set[int] = set()
            next_dummy = self.n_q
            for o in range(n_oct):
                for r in range(8):
                    node = int(oct_dst[o, r])
                    if node in seen:
                        oct_dst[o, r] = next_dummy
                        next_dummy += 1
                    else:
                        seen.add(node)
        return (
            np.ascontiguousarray(oct_pan),
            np.ascontiguousarray(oct_lane_re),
            np.ascontiguousarray(oct_keep),
            np.ascontiguousarray(oct_dst),
            None if oct_lane_im is None else np.ascontiguousarray(oct_lane_im),
        )


def _run_walsh_butterfly(
    plan: List1FoldPlan,
    u_main: np.ndarray,
    u_self: np.ndarray | None,
    oct_pan: np.ndarray,
    oct_lane_re: np.ndarray,
    oct_lane_im: np.ndarray | None,
    oct_keep: np.ndarray,
    oct_dst: np.ndarray,
    n_q: int,
    n_tbox: int,
) -> np.ndarray:
    """Execute 8-point Walsh octant butterfly directly from panel-major ``u``."""
    has_self = u_self is not None
    kind = "octant_butterfly_walsh_add" if has_self else "octant_butterfly_walsh"
    par_bf = n_tbox * n_q >= 131_072
    knl = native_c_fold_kernel(
        kind, plan.real_dtype.str, 6, (("width", plan.width),), parallel=par_bf
    )
    n_qpad = int(oct_dst.size)
    extra = {"u_self": u_self} if has_self else {}
    if plan.parts == 1:
        out_pad = np.empty((n_tbox, n_qpad), dtype=plan.real_dtype)
        knl(
            u=u_main,
            oct_pan=oct_pan,
            oct_lane=oct_lane_re,
            oct_keep=oct_keep,
            oct_dst=oct_dst,
            out=out_pad,
            **extra,
        )
        return (
            out_pad
            if n_qpad == n_q
            else np.ascontiguousarray(out_pad[:, :n_q])
        )
    assert oct_lane_im is not None
    out_re = np.empty((n_tbox, n_qpad), dtype=plan.real_dtype)
    out_im = np.empty((n_tbox, n_qpad), dtype=plan.real_dtype)
    knl(
        u=u_main,
        oct_pan=oct_pan,
        oct_lane=oct_lane_re,
        oct_keep=oct_keep,
        oct_dst=oct_dst,
        out=out_re,
        **extra,
    )
    knl(
        u=u_main,
        oct_pan=oct_pan,
        oct_lane=oct_lane_im,
        oct_keep=oct_keep,
        oct_dst=oct_dst,
        out=out_im,
        **extra,
    )
    out_2d = np.empty((n_tbox, n_q), dtype=plan.dtype)
    out_2d.real = out_re[:, :n_q]
    out_2d.imag = out_im[:, :n_q]
    return out_2d


class GridFold:
    """Folded List 1 of one table for one grid shape and one boundary rule."""

    def __init__(
        self, table: List1FactoredTable, shape: tuple[int, int, int], periodic: bool
    ) -> None:
        self.shape = (int(shape[0]), int(shape[1]), int(shape[2]))
        self.periodic = bool(periodic)
        self.n_boxes = self.shape[0] * self.shape[1] * self.shape[2]
        self.exact = table.config.factoring_mode in ("exact_orbit", "dense_orbit")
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
            assert table._self_weyl is not None
            t_self = table._self_weyl.reconstruct_dense()
            # Fast O(q^4) separable Chebyshev modal transform on rows of T_self
            t_cheb = _apply_separable_3d(t_self, table.v_cheb_1d.T)
            self_folded = self._rows.fold(t_cheb.T)
            cheb_par = np.empty(table.n_q, dtype=np.int64)
            for p, idx in enumerate(table._cheb_par_indices):
                cheb_par[idx] = p
            if table.n_muted_removed == 0:
                # Active source modes == all Chebyshev modes: fuse self box
                # directly into the main plan so only ONE plan runs, while
                # keeping an empty _self_plan for report/memory compatibility.
                patterns.append(self_pattern(self_folded))
                self._self_plan = List1FoldPlan(
                    [],
                    cheb_par,
                    tgt_par,
                    n_sbox=self.n_boxes,
                    n_tbox=self.n_boxes,
                    dtype=table.dtype,
                )
            else:
                self._self_plan = List1FoldPlan(
                    [self_pattern(self_folded)],
                    cheb_par,
                    tgt_par,
                    n_sbox=self.n_boxes,
                    n_tbox=self.n_boxes,
                    dtype=table.dtype,
                )
        self.plan = List1FoldPlan(
            patterns,
            table.src_par,
            tgt_par,
            n_sbox=self.n_boxes,
            n_tbox=self.n_boxes,
            dtype=table.dtype,
        )
        self._oct_pan: np.ndarray | None = None
        self._oct_lane_re: np.ndarray | None = None
        self._oct_lane_im: np.ndarray | None = None
        self._oct_keep: np.ndarray | None = None
        self._oct_dst: np.ndarray | None = None
        self._n_q = table.n_q
        if self._rows is not None:
            (
                self._oct_pan,
                self._oct_lane_re,
                self._oct_keep,
                self._oct_dst,
                self._oct_lane_im,
            ) = self._rows.build_walsh_butterfly_tables(self.plan)
        self._bound_butterfly: Any = None
        self._bound_out: np.ndarray | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Drop bound compiled butterfly state before pickling."""
        return {**self.__dict__, "_bound_butterfly": None, "_bound_out": None}

    @property
    def nbytes(self) -> int:
        """Bytes of the matrices, index arrays and work arrays held now."""
        return retained_bytes(self)

    def _get_runner(self, plan: List1FoldPlan) -> NativeCRunner:
        """Return or initialize the cached host C runner on *plan*."""
        with plan._lock:
            runner = plan._runners.get("c")
            if runner is None:
                runner = NativeCRunner(plan)
                plan._runners["c"] = runner
            return runner

    def apply(self, src_act: np.ndarray, cheb_raw: np.ndarray) -> np.ndarray:
        """Return PDE target modes, or the nodal potential in exact/dense mode.

        :arg src_act: active source modes, ``(..., n_src_active)``.
        :arg cheb_raw: all Chebyshev modes, ``(..., q^3)``.
        """
        if np.iscomplexobj(src_act) and self.plan.dtype.kind != "c":
            return self.apply(src_act.real, cheb_raw.real) + 1j * self.apply(
                src_act.imag, cheb_raw.imag
            )
        if self._rows is None:
            u = self.plan.apply(src_act.reshape(self.n_boxes, -1))
            return u.reshape(*self.shape, -1)

        assert (
            self._oct_pan is not None
            and self._oct_lane_re is not None
            and self._oct_keep is not None
            and self._oct_dst is not None
        )
        main_runner = self._get_runner(self.plan)
        x_main = np.ascontiguousarray(
            src_act.reshape(self.n_boxes, -1), dtype=self.plan.dtype
        )
        with self.plan._lock:
            u_main = main_runner.run_to_panel_u(x_main.view(self.plan.real_dtype))
            if self._self_plan is not None and self._self_plan.steps:
                self_runner = self._get_runner(self._self_plan)
                x_self = np.ascontiguousarray(
                    cheb_raw.reshape(self.n_boxes, -1),
                    dtype=self._self_plan.dtype,
                )
                with self._self_plan._lock:
                    u_self = self_runner.run_to_panel_u(
                        x_self.view(self._self_plan.real_dtype)
                    )
                    out_2d = _run_walsh_butterfly(
                        self.plan,
                        u_main,
                        u_self,
                        self._oct_pan,
                        self._oct_lane_re,
                        self._oct_lane_im,
                        self._oct_keep,
                        self._oct_dst,
                        self._n_q,
                        self.n_boxes,
                    )
                return out_2d.reshape(*self.shape, self._n_q)

            if self.plan.parts == 1:
                n_qpad = int(self._oct_dst.size)
                if self._bound_butterfly is None:
                    self._bound_out = np.empty(
                        (self.n_boxes, n_qpad), dtype=self.plan.dtype
                    )
                    knl = native_c_fold_kernel(
                        "octant_butterfly_walsh",
                        self.plan.real_dtype.str,
                        6,
                        (("width", self.plan.width),),
                        parallel=(self.n_boxes * self._n_q >= 131_072),
                    )
                    self._bound_butterfly = knl.bind(
                        u=u_main,
                        oct_pan=self._oct_pan,
                        oct_lane=self._oct_lane_re,
                        oct_keep=self._oct_keep,
                        oct_dst=self._oct_dst,
                        out=self._bound_out,
                    )
                if n_qpad == self._n_q:
                    fresh = np.empty(
                        (self.n_boxes, self._n_q), dtype=self.plan.dtype
                    )
                    self._bound_butterfly(out=fresh)
                    return fresh.reshape(*self.shape, self._n_q)
                self._bound_butterfly()
                assert self._bound_out is not None
                return np.array(
                    self._bound_out[:, : self._n_q], copy=True, order="C"
                ).reshape(*self.shape, self._n_q)

            out_2d = _run_walsh_butterfly(
                self.plan,
                u_main,
                None,
                self._oct_pan,
                self._oct_lane_re,
                self._oct_lane_im,
                self._oct_keep,
                self._oct_dst,
                self._n_q,
                self.n_boxes,
            )
            return out_2d.reshape(*self.shape, self._n_q)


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
