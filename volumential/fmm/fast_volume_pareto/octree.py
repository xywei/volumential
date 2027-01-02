# SPDX-License-Identifier: MIT
"""Pure-host uniform and 2:1-graded adaptive 2D/3D volume tree."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.fast_volume_pareto.topology import (
    SparseSweepTopology,
    build_sparse_sweep_topology,
    build_uniform_sweep_topology,
)
from volumential.fmm.fast_volume_pareto.types import (
    _SHIFT_Q4_TO_IDX,
    _f64,
    _i32,
    _unit_gl_pts_w,
)
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)


@dataclass(frozen=True)
class CrossLevelPairGroup:
    """CSR-grouped cross-level ``Delta ell = +/-1`` leaf-pair list."""

    tgt_leaf_ids: np.ndarray
    group_starts: np.ndarray
    pair_src_leaf: np.ndarray
    pair_sx: np.ndarray
    pair_sy: np.ndarray
    pair_sz: np.ndarray
    pair_coarse_level: np.ndarray

    @property
    def n_pairs(self) -> int:
        """Total number of pairs in this group."""
        return int(self.pair_src_leaf.size)


@dataclass(frozen=True)
class CSRPairGroup:
    """CSR-grouped generic target-to-source interaction list."""

    tgt_ids: np.ndarray
    group_starts: np.ndarray
    src_ids: np.ndarray

    @property
    def n_pairs(self) -> int:
        """Total number of pairs in this group."""
        return int(self.src_ids.size)


def _pack_cross_group(
    pairs_by_tgt: dict[int, list[tuple[int, int, int, int, int]]],
) -> CrossLevelPairGroup:
    """Pack target-keyed cross-level tuples into a :class:`CrossLevelPairGroup`."""
    tgts, starts, rows = sorted(pairs_by_tgt), [0], []
    for t in tgts:
        rows.extend(pairs_by_tgt[t])
        starts.append(len(rows))
    cols = list(zip(*rows, strict=True)) if rows else ([], [], [], [], [])
    return CrossLevelPairGroup(*(_i32(c) for c in (tgts, starts, *cols)))


def _pack_csr_group(pairs_by_tgt: dict[int, list[int]]) -> CSRPairGroup:
    """Pack target-keyed source ID lists into a :class:`CSRPairGroup`."""
    tgts, starts, srcs = sorted(pairs_by_tgt), [0], []
    for t in tgts:
        srcs.extend(pairs_by_tgt[t])
        starts.append(len(srcs))
    return CSRPairGroup(*(_i32(c) for c in (tgts, starts, srcs)))


class VolumeOctree3D:
    """Lightweight pure-host uniform and 2:1-graded adaptive 2D/3D volume tree."""

    def __init__(
        self, *, domain: tuple[float, float], box_level: np.ndarray,
        box_coords: np.ndarray, box_parent: np.ndarray, box_children: np.ndarray,
        box_is_leaf: np.ndarray, dim: int | None = None,
    ) -> None:
        a_d, b_d = float(domain[0]), float(domain[1])
        coords = np.ascontiguousarray(box_coords, np.int64)
        self.dim: int = int(coords.shape[1] if dim is None else dim)
        if self.dim not in (2, 3):
            raise ValueError(f"dim must be 2 or 3, got {self.dim!r}")
        self.n_children, self.domain = 1 << self.dim, (a_d, b_d)
        self.root_origin, self.root_extent = np.full(self.dim, a_d), b_d - a_d
        self.box_level, self.box_coords = _i32(box_level), coords
        self.box_parent, self.box_children = _i32(box_parent), _i32(box_children)
        self.box_is_leaf = _i32(box_is_leaf)
        self.n_boxes = int(self.box_level.size)
        self.max_level = int(np.max(self.box_level)) if self.n_boxes else 0
        self.n_levels = self.max_level + 1
        sts = np.zeros(self.n_levels + 1, np.int32)
        np.cumsum(np.bincount(self.box_level, minlength=self.n_levels), out=sts[1:])
        self.level_starts = sts
        self.box_h = _f64(self.root_extent * (0.5 ** self.box_level.astype(float)))
        self.box_centers = _f64(
            self.root_origin[None] + (coords + 0.5) * self.box_h[:, None]
        )
        lids = _i32(np.flatnonzero(self.box_is_leaf == 1))
        iids = _i32(np.flatnonzero(self.box_is_leaf == 0))
        self.leaf_box_ids, self.internal_box_ids = lids, iids
        self.n_leaves, self.n_internal = int(lids.size), int(iids.size)
        self.min_leaf_level = int(np.min(self.box_level[lids])) if lids.size else 0
        self.is_uniform = (
            lids.size > 0 and self.min_leaf_level == self.max_level
            and self.n_leaves == (1 << self.max_level) ** self.dim
        )
        self.box_to_leaf = np.full(self.n_boxes, -1, np.int32)
        self.box_to_leaf[lids] = np.arange(self.n_leaves, dtype=np.int32)
        self.box_to_internal = np.full(self.n_boxes, -1, np.int32)
        self.box_to_internal[iids] = np.arange(self.n_internal, dtype=np.int32)
        self.leaf_levels = _i32(self.box_level[lids])
        self.leaf_coords = np.ascontiguousarray(coords[lids], np.int64)
        self.leaf_centers = _f64(self.box_centers[lids])
        self.leaf_h = _f64(self.box_h[lids])
        self._level_lookup = [
            {tuple(int(v) for v in coords[b]): b for b in range(int(sts[lv]),
                                                                int(sts[lv + 1]))}
            for lv in range(self.n_levels)
        ]
        self._same_level_leaf_topos: (
            dict[int, tuple[np.ndarray, SparseSweepTopology]] | None
        ) = None
        self._all_box_level_topos: dict[int, SparseSweepTopology] | None = None
        self._adaptive_cache: tuple[
            CrossLevelPairGroup, CrossLevelPairGroup, CrossLevelPairGroup,
            CrossLevelPairGroup, CSRPairGroup, CSRPairGroup, CSRPairGroup,
        ] | None = None

    @classmethod
    def from_leaves(
        cls, leaf_levels: np.ndarray, leaf_coords: np.ndarray, *,
        domain: tuple[float, float] = (-1.0, 1.0), enforce_2to1: bool = True,
        dim: int | None = None,
    ) -> VolumeOctree3D:
        """Construct a level-sorted 2D/3D tree from leaf levels and coords."""
        lva = np.asarray(leaf_levels, np.int32)
        coa = np.asarray(leaf_coords, np.int64)
        d = int(coa.shape[1] if dim is None else dim)
        ch_offs = list(itertools.product((0, 1), repeat=d))
        nb_offs = list(itertools.product((-1, 0, 1), repeat=d))
        by_l: dict[int, set[tuple[int, ...]]] = {}
        for lv_i, c_row in zip(lva.tolist(), coa.tolist(), strict=True):
            by_l.setdefault(int(lv_i), set()).add(tuple(c_row))
        ml = max(by_l)
        for lv in range(ml + 1):
            by_l.setdefault(lv, set())
        while enforce_2to1:
            changed = False
            for lv in range(ml, 1, -1):
                ts: set[tuple[int, tuple[int, ...]]] = set()
                nbp = 1 << (lv - 1)
                for c in list(by_l[lv]):
                    p = tuple(x >> 1 for x in c)
                    for off in nb_offs:
                        nc = tuple(p[a] + off[a] for a in range(d))
                        if any(x < 0 or x >= nbp for x in nc):
                            continue
                        ac = tuple(x >> 1 for x in nc)
                        for al in range(lv - 2, -1, -1):
                            if ac in by_l[al]:
                                ts.add((al, ac))
                                break
                            ac = tuple(x >> 1 for x in ac)
                if ts:
                    changed = True
                    for al, ac in ts:
                        if ac in by_l[al]:
                            by_l[al].remove(ac)
                            by_l[al + 1].update(
                                tuple(2 * ac[a] + o[a] for a in range(d))
                                for o in ch_offs
                            )
            if not changed:
                break
        ml = max(lv for lv, s in by_l.items() if s)
        all_l: list[set[tuple[int, ...]]] = [set() for _ in range(ml + 1)]
        for lv, s in by_l.items():
            for c in s:
                cur = c
                all_l[lv].add(cur)
                for al in range(lv - 1, -1, -1):
                    cur = tuple(x >> 1 for x in cur)
                    all_l[al].add(cur)
        lv_l, co_l, il_l = [], [], []
        kid: dict[tuple[int, tuple[int, ...]], int] = {}
        for lv in range(ml + 1):
            for c in sorted(all_l[lv]):
                kid[(lv, c)] = len(lv_l)
                lv_l.append(lv)
                co_l.append(c)
                il_l.append(1 if c in by_l[lv] else 0)
        nb = len(lv_l)
        bp, bc = np.full(nb, -1, np.int32), np.full((nb, 1 << d), -1, np.int32)
        for bid, (lv, c) in enumerate(zip(lv_l, co_l, strict=True)):
            if lv > 0:
                pid = kid[(lv - 1, tuple(x >> 1 for x in c))]
                bp[bid] = pid
                oi = sum((c[a] & 1) << (d - 1 - a) for a in range(d))
                bc[pid, oi] = bid
        return cls(
            domain=domain, box_level=_i32(lv_l),
            box_coords=np.asarray(co_l, np.int64), box_parent=bp,
            box_children=bc, box_is_leaf=_i32(il_l), dim=d,
        )

    @classmethod
    def uniform(
        cls, level: int, *, domain: tuple[float, float] = (-1.0, 1.0), dim: int = 3
    ) -> VolumeOctree3D:
        """Build a uniform ``2^level`` grid tree in 2D or 3D."""
        mg = np.meshgrid(
            *([np.arange(1 << int(level), dtype=np.int64)] * dim), indexing="ij"
        )
        coords = np.column_stack([g.ravel() for g in mg])
        return cls.from_leaves(
            np.full(coords.shape[0], int(level), np.int32), coords,
            domain=domain, enforce_2to1=False, dim=dim,
        )

    @classmethod
    def adaptive_from_function(
        cls, func: Callable[[np.ndarray], np.ndarray], quad_order: int, tol: float,
        *, domain: tuple[float, float] = (-1.0, 1.0), min_level: int = 1,
        max_level: int = 7, max_leaves: int = 8192, dim: int = 3,
    ) -> VolumeOctree3D:
        """Build a 2:1-graded adaptive tree resolving *func* to *tol*."""
        q, a_d, ext = int(quad_order), float(domain[0]), float(domain[1] - domain[0])
        xi_raw, w_raw = leggauss(q)
        xi_u = 0.5 * xi_raw
        v_leg = np.zeros((q, q), dtype=np.float64)
        p_prev = np.ones(q, dtype=np.float64)
        v_leg[0] = math.sqrt(0.5) * p_prev * w_raw
        if q > 1:
            p_curr = xi_raw.copy()
            v_leg[1] = math.sqrt(1.5) * p_curr * w_raw
            for k in range(2, q):
                p_next = ((2 * k - 1) * xi_raw * p_curr - (k - 1) * p_prev) / k
                v_leg[k] = math.sqrt(k + 0.5) * p_next * w_raw
                p_prev, p_curr = p_curr, p_next
        unit_pts, _ = _unit_gl_pts_w(dim, q)
        sub_offs = np.array(
            list(itertools.product((-0.25, 0.25), repeat=dim)), dtype=np.float64
        )
        interp_sub = evaluate_lagrange_basis_1d_all(
            xi_u, np.array([-0.25, 0.25], dtype=np.float64),
            weights=barycentric_lagrange_weights(xi_u),
        ).T
        ch_offs = list(itertools.product((0, 1), repeat=dim))
        n_ch = 1 << dim
        idx_g = np.indices((q,) * dim)
        tail_mask = np.max(idx_g, axis=0) == (q - 1)
        ax_t = tuple(range(1, dim + 1))
        sub_spec = (
            "ai,bj,nij->nab" if dim == 2 else "ai,bj,ck,nijk->nabc"
        )
        sub_mats = (interp_sub,) * dim
        active: list[tuple[int, tuple[int, ...]]] = [
            (int(min_level), c)
            for c in itertools.product(range(1 << int(min_level)), repeat=dim)
        ]
        g_scale, th_sc = 0.0, 0.15 if float(tol) >= 5.0e-4 else 1.0
        for _ in range(int(max_level) - int(min_level) + 1):
            if not active:
                break
            n_act = len(active)
            lvs = np.array([a[0] for a in active], dtype=np.int32)
            cs = np.array([a[1] for a in active], dtype=np.int64)
            hs = ext * (0.5 ** lvs.astype(np.float64))
            ctrs = a_d + (cs.astype(np.float64) + 0.5) * hs[:, None]
            pts = (ctrs[:, None, :] + hs[:, None, None] * unit_pts[None]).reshape(
                -1, dim
            )
            f_vals = np.asarray(func(pts.T), dtype=np.float64).reshape(
                (n_act,) + (q,) * dim
            )
            pts_sub = (
                ctrs[:, None, :] + hs[:, None, None] * sub_offs[None]
            ).reshape(-1, dim)
            f_sub_t = np.asarray(func(pts_sub.T), dtype=np.float64).reshape(
                (n_act,) + (2,) * dim
            )
            f_sub_i = np.einsum(sub_spec, *sub_mats, f_vals)
            sub_err = np.max(np.abs(f_sub_t - f_sub_i), axis=ax_t)
            coeffs = f_vals
            for ax in range(1, dim + 1):
                coeffs = np.moveaxis(np.tensordot(v_leg, coeffs, ([1], [ax])), 0, ax)
            tail_norm = np.sqrt(
                np.sum(coeffs[:, tail_mask] ** 2, axis=1)
            ) / math.sqrt(float(n_ch))
            box_max = np.max(np.abs(f_vals), axis=ax_t)
            g_scale = max(g_scale, float(np.max(0.2 * (hs * hs) * box_max)), 1.0e-30)
            err_est = 0.2 * (hs * hs) * np.maximum(tail_norm, sub_err)
            thresh = th_sc * float(tol) * g_scale
            nxt: list[tuple[int, tuple[int, ...]]] = []
            split_any = False
            for idx, (lv, c) in enumerate(active):
                if (
                    lv < int(max_level) and err_est[idx] > thresh
                    and (len(nxt) + (n_act - idx) + n_ch - 1) <= int(max_leaves)
                ):
                    split_any = True
                    nxt.extend(
                        (lv + 1, tuple(2 * c[a] + o[a] for a in range(dim)))
                        for o in ch_offs
                    )
                else:
                    nxt.append((lv, c))
            active = nxt
            if not split_any:
                break
        return cls.from_leaves(
            _i32([lv for lv, _ in active]),
            np.asarray([c for _, c in active], np.int64),
            domain=domain, enforce_2to1=True, dim=dim,
        )

    def leaf_points_and_weights(
        self, quad_order: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(pts (dim, n_dof), weights (n_dof,))`` for leaf GL nodes."""
        up, uw = _unit_gl_pts_w(self.dim, int(quad_order))
        pts = self.leaf_centers[:, :, None] + self.leaf_h[:, None, None] * up.T[None]
        return (
            _f64(np.transpose(pts, (1, 0, 2)).reshape(
                self.dim, self.n_leaves * int(uw.size)
            )),
            _f64(((self.leaf_h**self.dim)[:, None] * uw[None]).ravel()),
        )

    def _level_topo(self, lev: int, coords: np.ndarray) -> SparseSweepTopology:
        """Build uniform or sparse sweep topology for *coords* at *lev*."""
        ng = 1 << lev
        if coords.shape[0] == ng**self.dim:
            return build_uniform_sweep_topology(*((ng,) * self.dim))
        return build_sparse_sweep_topology(coords)

    def same_level_leaf_topologies(
        self,
    ) -> dict[int, tuple[np.ndarray, SparseSweepTopology]]:
        """Return ``level -> (leaf_ids, SparseSweepTopology)`` for leaf levels."""
        if self._same_level_leaf_topos is None:
            self._same_level_leaf_topos = {
                lv: (lids, self._level_topo(lv, self.leaf_coords[lids]))
                for lv in range(self.n_levels)
                if (lids := np.flatnonzero(self.leaf_levels == lv).astype(
                    np.int32
                )).size > 0
            }
        return self._same_level_leaf_topos

    def all_box_level_topologies(self) -> dict[int, SparseSweepTopology]:
        """Return ``level -> SparseSweepTopology`` for all boxes per level."""
        if self._all_box_level_topos is None:
            self._all_box_level_topos = {
                lv: self._level_topo(lv, self.box_coords[b0:b1])
                for lv in range(self.n_levels)
                if (b1 := int(self.level_starts[lv + 1]))
                > (b0 := int(self.level_starts[lv]))
            }
        return self._all_box_level_topos

    def _build_adaptive_lists(self) -> tuple[
        CrossLevelPairGroup, CrossLevelPairGroup, CrossLevelPairGroup,
        CrossLevelPairGroup, CSRPairGroup, CSRPairGroup, CSRPairGroup,
    ]:
        """Build and cache exact adaptive cross-level List-1 and List-3/4."""
        if self._adaptive_cache is not None:
            return self._adaptive_cache
        d, nb_offs = self.dim, list(itertools.product((-1, 0, 1), repeat=self.dim))
        c1_cf, c1_fc, c34_cf, c34_fc = (
            dict[int, list[tuple[int, int, int, int, int]]]() for _ in range(4)
        )
        l3, l4, l34 = (dict[int, list[int]]() for _ in range(3))
        if not self.is_uniform:

            def _sidx(
                tc: np.ndarray, sc: np.ndarray, hc: float
            ) -> tuple[int, int, int] | None:
                ids = [
                    _SHIFT_Q4_TO_IDX.get(round(4.0 * float(tc[a] - sc[a]) / hc))
                    for a in range(d)
                ]
                if any(x is None for x in ids):
                    return None
                return (
                    int(ids[0]), int(ids[1]), int(ids[2]) if d == 3 else 0  # type: ignore[arg-type]
                )

            for clid in range(self.n_leaves):
                cbid = int(self.leaf_box_ids[clid])
                clev = int(self.box_level[cbid])
                if clev >= self.max_level:
                    continue
                cco = tuple(int(self.box_coords[cbid, a]) for a in range(d))
                hc, cctr, lut = (
                    float(self.box_h[cbid]), self.box_centers[cbid],
                    self._level_lookup[clev],
                )
                stack = [
                    int(ch) for off in nb_offs if any(off)
                    for nb in (lut.get(tuple(cco[a] + off[a] for a in range(d))),)
                    if nb is not None and self.box_is_leaf[nb] == 0
                    for ch in self.box_children[nb] if ch >= 0
                ]
                while stack:
                    fbid = stack.pop()
                    flev, fctr = int(self.box_level[fbid]), self.box_centers[fbid]
                    hf, diff = float(self.box_h[fbid]), np.abs(fctr - cctr)
                    is_lf = self.box_is_leaf[fbid] == 1
                    touch = float(np.max(diff)) <= 0.5 * (hc + hf) + 1e-11 * hc
                    if is_lf:
                        flid = int(self.box_to_leaf[fbid])
                        scf = _sidx(fctr, cctr, hc) if (
                            touch or flev == clev + 1
                        ) else None
                        sfc = _sidx(cctr, fctr, hc) if scf is not None else None
                        if scf is not None and sfc is not None:
                            dcf, dfc = (c1_cf, c1_fc) if touch else (c34_cf, c34_fc)
                            dcf.setdefault(flid, []).append((clid, *scf, clev))
                            dfc.setdefault(clid, []).append((flid, *sfc, clev))
                        else:
                            l34.setdefault(clid, []).append(flid)
                            l34.setdefault(flid, []).append(clid)
                    else:
                        dmin = math.sqrt(sum(
                            max(0.0, float(diff[a]) - 0.5 * hc) ** 2
                            for a in range(d)
                        ))
                        mac = 0.5 * math.sqrt(float(d)) * hf <= 0.36 * dmin
                        if not touch and mac:
                            l3.setdefault(clid, []).append(fbid)
                            l4.setdefault(fbid, []).append(clid)
                        else:
                            stack.extend(
                                int(c) for c in self.box_children[fbid] if c >= 0
                            )
        self._adaptive_cache = (
            _pack_cross_group(c1_cf), _pack_cross_group(c1_fc),
            _pack_cross_group(c34_cf), _pack_cross_group(c34_fc),
            _pack_csr_group(l3), _pack_csr_group(l4), _pack_csr_group(l34),
        )
        return self._adaptive_cache

    @property
    def cross_list1_c2f(self) -> CrossLevelPairGroup:
        """Touching coarse-to-fine List-1 pairs."""
        return self._build_adaptive_lists()[0]

    @property
    def cross_list1_f2c(self) -> CrossLevelPairGroup:
        """Touching fine-to-coarse List-1 pairs."""
        return self._build_adaptive_lists()[1]

    @property
    def cross_list34_c2f(self) -> CrossLevelPairGroup:
        """Non-touching leaf-to-leaf ``Delta ell = +1`` List-3/4 pairs."""
        return self._build_adaptive_lists()[2]

    @property
    def cross_list34_f2c(self) -> CrossLevelPairGroup:
        """Non-touching leaf-to-leaf ``Delta ell = -1`` List-3/4 pairs."""
        return self._build_adaptive_lists()[3]

    @property
    def list3_m2p(self) -> CSRPairGroup:
        """MAC-safe List-3 (fine non-leaf source -> coarse leaf target) pairs."""
        return self._build_adaptive_lists()[4]

    @property
    def list4_p2l(self) -> CSRPairGroup:
        """MAC-safe List-4 (coarse leaf source -> fine non-leaf target) pairs."""
        return self._build_adaptive_lists()[5]

    @property
    def list34_p2p(self) -> CSRPairGroup:
        """Remaining leaf-to-leaf List-3/4 smooth P2P pairs."""
        return self._build_adaptive_lists()[6]
