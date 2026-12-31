# SPDX-License-Identifier: MIT
"""Folded List 1 apply of a factored table on a uniform 3D grid."""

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


_H8_OCT: np.ndarray = np.ascontiguousarray(
    0.125 * parity_sign(np.arange(8)[:, None], np.arange(8)[None, :]), np.float64
)
_MAX_GRID_FOLDS = 2


def _get_c_runner(plan: List1FoldPlan) -> NativeCRunner:
    """Return or initialize the cached host C runner on *plan*."""
    if "c" not in plan._runners:
        plan._runners["c"] = NativeCRunner(plan)
    return plan._runners["c"]


def _neighbor_core(
    table: List1FactoredTable, delta: tuple[int, int, int]
) -> np.ndarray:
    """Return the ``(n_src_active, target_rows)`` core for offset *delta*."""
    oid, _, _, pidx, refl = table._offset_meta[delta]
    core = table.orbit_factors[oid].materialize_core()
    inv_g = np.argsort(table.src_perm_gather[pidx])
    core = core[:, inv_g] * table._src_refl_signs[refl][None, inv_g]
    if table.config.factoring_mode in ("exact_orbit", "dense_orbit"):
        return core[table._offset_node_perm[delta]].T
    return table._transform_tgt_modes_for_b3(core.T, pidx, refl)


def _grid_pairs(
    shape: tuple[int, int, int], delta: tuple[int, int, int], periodic: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return flat ``(targets, sources)`` with ``target - source = delta``."""
    at, as_ = [], []
    for n, d in zip(shape, delta, strict=True):
        t = np.arange(n, dtype=np.int64)
        s = (t - d) % n if periodic else t - d
        if not periodic:
            k = (s >= 0) & (s < n)
            t, s = t[k], s[k]
        at.append(t)
        as_.append(s)
    _, ny, nz = shape
    return (
        ((at[0][:, None, None] * ny + at[1][None, :, None]) * nz + at[2]).ravel(),
        ((as_[0][:, None, None] * ny + as_[1][None, :, None]) * nz + as_[2]).ravel(),
    )


class _OctantRows:
    """Even and odd parts of nodal rows on the positive octant of a 3D grid."""

    def __init__(self, quad_order: int | Any) -> None:
        q = int(getattr(quad_order, "quad_order", quad_order))
        self.quad_order, self.n_q = q, q**3
        qh = (q + 1) // 2
        ax, self.n_oct = np.arange(q - qh, q), qh**3
        self.nodes = [
            ((ix[:, None, None] * q + iy[None, :, None]) * q + iz).ravel()
            for r in range(8)
            for ix, iy, iz in (
                tuple((q - 1 - ax) if r >> a & 1 else ax for a in range(3)),
            )
        ]
        mid = np.zeros(self.n_oct, dtype=np.int64)
        if q % 2:
            for a, g in enumerate(np.meshgrid(ax, ax, ax, indexing="ij")):
                mid |= (g.ravel() == (q - 1) // 2).astype(np.int64) << a
        cls = np.repeat(np.arange(8), self.n_oct)
        self.keep = np.flatnonzero((cls & np.tile(mid, 8)) == 0)
        self.parity = cls[self.keep]
        self._slot_to_keep = np.full(8 * self.n_oct, -1, dtype=np.int32)
        self._slot_to_keep[self.keep] = np.arange(self.keep.size, dtype=np.int32)

    def fold(self, mat: np.ndarray) -> np.ndarray:
        """Return ``(n, kept_rows)`` octant-parity coefficients of ``(n, q^3)``."""
        parts = np.stack([mat[:, idx] for idx in self.nodes], axis=0)
        folded = (
            (_H8_OCT @ parts.reshape(8, -1))
            .reshape(8, mat.shape[0], self.n_oct).transpose(1, 0, 2)
            .reshape(mat.shape[0], 8 * self.n_oct)
        )
        return np.ascontiguousarray(folded[:, self.keep])

    def build_walsh_butterfly_tables(
        self, plan: List1FoldPlan
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Build ``(oct_pan, oct_lane_re, oct_keep, oct_dst, oct_lane_im)``."""
        rdt, w, pos, parts, no = (
            plan.real_dtype, plan.width, plan.tgt_position, plan.parts, self.n_oct
        )
        pan, l_re, keep = (
            np.zeros((no, 8), np.int32), np.zeros((no, 8), np.int32),
            np.zeros((no, 8), rdt),
        )
        l_im = np.zeros((no, 8), np.int32) if parts == 2 else None
        for p in range(8):
            k = self._slot_to_keep[p * no + np.arange(no, dtype=np.int64)]
            if np.any(v := k >= 0):
                m = parts * k[v]
                pan[v, p], l_re[v, p] = pos[m] // w, pos[m] % w
                keep[v, p] = rdt.type(1)
                if l_im is not None:
                    l_im[v, p] = pos[m + 1] % w
        dst = np.ascontiguousarray(np.stack(self.nodes, axis=1), np.int32)
        if 8 * no > self.n_q:
            seen, nxt = set(), self.n_q
            for o in range(no):
                for r in range(8):
                    if (nd := int(dst[o, r])) in seen:
                        dst[o, r], nxt = nxt, nxt + 1
                    else:
                        seen.add(nd)
        return pan, l_re, keep, dst, l_im


class _WalshButterflyHelper:
    """Shared bound octant-butterfly runner for grid and graded folds."""

    def __init__(self, rows: _OctantRows, plan: List1FoldPlan, n_tbox: int) -> None:
        self.plan, self.n_q, self.n_tbox = plan, rows.n_q, int(n_tbox)
        (
            self.oct_pan, self.oct_lane_re, self.oct_keep, self.oct_dst,
            self.oct_lane_im,
        ) = rows.build_walsh_butterfly_tables(plan)
        self._bound: Any = None
        self._bound_out: np.ndarray | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Drop bound compiled butterfly call before pickling."""
        return {**self.__dict__, "_bound": None, "_bound_out": None}

    def run(
        self, u_main: np.ndarray, u_self: np.ndarray | None = None
    ) -> np.ndarray:
        """Transform panel-major ``u_main`` (+ ``u_self``) to ``(n_tbox, q^3)``."""
        nqp, par = int(self.oct_dst.size), self.n_tbox * self.n_q >= 131_072
        kind = (
            "octant_butterfly_walsh_add"
            if u_self is not None
            else "octant_butterfly_walsh"
        )
        knl = native_c_fold_kernel(
            kind, self.plan.real_dtype.str, 6, (("width", self.plan.width),),
            parallel=par,
        )
        kw: dict[str, Any] = {
            "u": u_main, "oct_pan": self.oct_pan, "oct_keep": self.oct_keep,
            "oct_dst": self.oct_dst,
            **({"u_self": u_self} if u_self is not None else {}),
        }
        if u_self is None and self.plan.parts == 1:
            if self._bound is None:
                self._bound_out = np.empty((self.n_tbox, nqp), self.plan.dtype)
                self._bound = knl.bind(
                    oct_lane=self.oct_lane_re, out=self._bound_out, **kw
                )
            if nqp == self.n_q:
                fresh = np.empty((self.n_tbox, self.n_q), self.plan.dtype)
                self._bound(out=fresh)
                return fresh
            self._bound()
            assert self._bound_out is not None
            return np.array(self._bound_out[:, : self.n_q], copy=True, order="C")
        lanes = (
            (self.oct_lane_re,)
            if self.plan.parts == 1 else (self.oct_lane_re, self.oct_lane_im)
        )
        outs = []
        for lane in lanes:
            buf = np.empty((self.n_tbox, nqp), self.plan.real_dtype)
            knl(oct_lane=lane, out=buf, **kw)
            outs.append(buf)
        if self.plan.parts == 1:
            if nqp == self.n_q:
                return outs[0]
            return np.ascontiguousarray(outs[0][:, : self.n_q])
        out = np.empty((self.n_tbox, self.n_q), self.plan.dtype)
        out.real, out.imag = outs[0][:, : self.n_q], outs[1][:, : self.n_q]
        return out


class GridFold:
    """Folded List 1 plan of one factored table for one uniform grid shape."""

    def __init__(
        self, table: List1FactoredTable, shape: tuple[int, int, int], periodic: bool
    ) -> None:
        self.shape = (int(shape[0]), int(shape[1]), int(shape[2]))
        self.periodic, self._n_q = bool(periodic), table.n_q
        self.n_boxes = self.shape[0] * self.shape[1] * self.shape[2]
        self.exact = table.config.factoring_mode in ("exact_orbit", "dense_orbit")
        self._rows = _OctantRows(table) if self.exact else None
        tpar = self._rows.parity if self._rows is not None else table.tgt_par
        own, pats = np.arange(self.n_boxes, dtype=np.int64), []
        for mask in range(1, 8):
            base = (mask & 1, mask >> 1 & 1, mask >> 2 & 1)
            tgts, srcs, codes = [], [], []
            for code in range(8):
                if code & ~mask:
                    continue
                delta = (
                    -base[0] if code & 1 else base[0],
                    -base[1] if code & 2 else base[1],
                    -base[2] if code & 4 else base[2],
                )
                t, s = _grid_pairs(self.shape, delta, self.periodic)
                tgts.append(t)
                srcs.append(s)
                codes.append(np.full(t.size, code, np.int64))
            if (tbox := np.concatenate(tgts)).size:
                core = _neighbor_core(table, base)
                pats.append(FoldPattern(
                    core if self._rows is None else self._rows.fold(core), tbox,
                    np.concatenate(srcs), np.concatenate(codes), np.ones(tbox.size),
                ))

        def sp(m: np.ndarray) -> FoldPattern:
            return FoldPattern(
                m, own, own, np.zeros(self.n_boxes, np.int64), np.ones(self.n_boxes)
            )

        self._self_plan: List1FoldPlan | None = None
        if self._rows is None:
            assert table._self_residual_core is not None
            pats.append(sp(table._self_residual_core.materialize_dense().T))
        else:
            assert table._self_weyl is not None
            sf = self._rows.fold(
                _apply_separable_3d(
                    table._self_weyl.reconstruct_dense(), table.v_cheb_1d.T
                ).T
            )
            cpar = np.empty(table.n_q, np.int64)
            for p, idx in enumerate(table._cheb_par_indices):
                cpar[idx] = p
            if table.n_muted_removed == 0:
                pats.append(sp(sf))
            self._self_plan = List1FoldPlan(
                [] if table.n_muted_removed == 0 else [sp(sf)], cpar, tpar,
                n_sbox=self.n_boxes, n_tbox=self.n_boxes, dtype=table.dtype,
            )
        self.plan = List1FoldPlan(
            pats, table.src_par, tpar, n_sbox=self.n_boxes,
            n_tbox=self.n_boxes, dtype=table.dtype,
        )
        self._bf = (
            _WalshButterflyHelper(self._rows, self.plan, self.n_boxes)
            if self._rows is not None else None
        )
        self._oct_dst = self._bf.oct_dst if self._bf is not None else None

    @property
    def nbytes(self) -> int:
        """Bytes of matrices, index arrays, and work arrays held now."""
        return retained_bytes(self)

    def apply(self, src_act: np.ndarray, cheb_raw: np.ndarray) -> np.ndarray:
        """Apply folded List 1 to encoded grid modes ``(nx, ny, nz, M)``."""
        if np.iscomplexobj(src_act) and self.plan.dtype.kind != "c":
            return self.apply(src_act.real, cheb_raw.real) + 1j * self.apply(
                src_act.imag, cheb_raw.imag
            )
        if self._bf is None:
            out = self.plan.apply(src_act.reshape(self.n_boxes, -1))
            return out.reshape(*self.shape, -1)
        xm = np.ascontiguousarray(src_act.reshape(self.n_boxes, -1), self.plan.dtype)
        with self.plan._lock:
            um = _get_c_runner(self.plan).run_to_panel_u(
                xm.view(self.plan.real_dtype)
            )
            if self._self_plan is not None and self._self_plan.steps:
                xs = np.ascontiguousarray(
                    cheb_raw.reshape(self.n_boxes, -1), self._self_plan.dtype
                )
                with self._self_plan._lock:
                    us = _get_c_runner(self._self_plan).run_to_panel_u(
                        xs.view(self._self_plan.real_dtype)
                    )
                    out = self._bf.run(um, us)
            else:
                out = self._bf.run(um)
        return out.reshape(*self.shape, self._n_q)


def get_grid_fold(
    table: List1FactoredTable, shape: tuple[int, int, int], periodic: bool
) -> GridFold:
    """Return the cached folded plan of *table* for this grid shape and rule."""
    cache = table._grid_folds
    key = (int(shape[0]), int(shape[1]), int(shape[2]), bool(periodic))
    if (fold := cache.pop(key, None)) is None:
        fold = GridFold(table, shape, periodic)
        while len(cache) >= _MAX_GRID_FOLDS:
            cache.pop(next(iter(cache)))
    cache[key] = fold
    return fold
