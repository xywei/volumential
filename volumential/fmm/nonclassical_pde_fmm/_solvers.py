# SPDX-License-Identifier: MIT
"""Uniform 3D octree, direct eval, KIFMM/orthonormal FMM, and validation."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

import numpy as np

from volumential.fmm.nonclassical_pde_fmm import _basis_svd as _bs, _specs as _sp
from volumential.fmm.nonclassical_pde_fmm._specs import NonClassicalPDESpec


_KIFMM_ORDERS: dict[str, _bs._Off] = {
    "advection_diffusion_3d": (7, 10, 13),
    "anisotropic_diffusion_3d": (7, 10, 13),
}
_FACE_CENTERS: np.ndarray = np.array(
    [
        (0.5, 0.0, 0.0), (-0.5, 0.0, 0.0), (0.0, 0.5, 0.0),
        (0.0, -0.5, 0.0), (0.0, 0.0, 0.5), (0.0, 0.0, -0.5),
    ],
    dtype=np.float64,
)
_GRID_TO_ORTH: list[int] = [7, 3, 5, 1, 6, 2, 4, 0]
_SVDFactor = tuple[np.ndarray, np.ndarray, np.ndarray]
_ek = _sp._eval_kernel_block_matrix


@dataclass(frozen=True)
class LevelInteractionList:
    """Grouped List-2 far-field box pairs at one octree level."""

    level: int
    box_extent: float
    offsets: np.ndarray
    pair_tgts: tuple[np.ndarray, ...]
    pair_srcs: tuple[np.ndarray, ...]

    @property
    def n_offsets(self) -> int:
        """Number of unique integer displacement offsets at this level."""
        return int(self.offsets.shape[0])

    @property
    def n_pairs(self) -> int:
        """Total number of List-2 ``(target_box, source_box)`` pairs."""
        return int(sum(int(arr.size) for arr in self.pair_tgts))


@dataclass(frozen=True)
class UniformOctree3D:
    """Shared deterministic 3D uniform octree used identically by all solvers."""

    nlevels: int
    root_center: np.ndarray
    root_extent: float
    points_orig: np.ndarray
    points_sorted: np.ndarray
    perm: np.ndarray
    inv_perm: np.ndarray
    leaf_starts: np.ndarray
    leaf_ends: np.ndarray
    level_extents: tuple[float, ...]
    level_centers: tuple[np.ndarray, ...]
    level_list2: tuple[LevelInteractionList, ...]
    leaf_list1_neighbors: tuple[np.ndarray, ...]

    @property
    def n_points(self) -> int:
        """Total number of 3D points stored in the octree."""
        return int(self.points_orig.shape[0])

    @property
    def n_leaves(self) -> int:
        """Number of leaf boxes (``8**nlevels``)."""
        return 1 << (3 * self.nlevels)

    @property
    def leaf_extent(self) -> float:
        """Side length of every leaf box."""
        return self.level_extents[-1]


@dataclass(frozen=True)
class DirectEvalResult:
    """Result and timing metadata for exact ``O(N^2)`` direct summation."""

    potential: np.ndarray
    target_indices: np.ndarray
    elapsed_s: float
    estimated_full_n_s: float


@dataclass(frozen=True)
class NonClassicalFMMResult:
    """End-to-end potential and cost/accuracy breakdown for a 3D FMM solve."""

    method: str
    pde_name: str
    potential: np.ndarray
    setup_s: float
    near_s: float
    far_s: float
    total_s: float
    n_basis: int
    m2l_flops: int
    order: int
    n_points: int
    nlevels: int
    extra: dict[str, Any] | None = None


def _near_mask(
    offs: np.ndarray, pde: _sp.NonClassicalPDESpec, thr: float
) -> np.ndarray:
    """Return boolean mask of integer offsets *offs* in the PDE near-field."""
    if pde.metric_inv is None:
        return np.max(np.abs(offs), axis=1) <= 1
    of = offs.astype(np.float64)
    da = np.sqrt(np.sum((of @ pde.metric_inv) * of, axis=1))
    return (np.max(np.abs(of), axis=1) < 2.0) | (da < thr)


def _grid3(lo: int, hi: int) -> np.ndarray:
    """Return ``((hi-lo)^3, 3)`` integer 3D grid coordinates in ``[lo, hi)``."""
    return np.mgrid[lo:hi, lo:hi, lo:hi].reshape(3, -1).T.astype(np.int32)


def _flat_id(ijk: np.ndarray, ns: int) -> np.ndarray:
    """Convert ``(..., 3)`` grid indices into flat box IDs with stride *ns*."""
    return (ijk[..., 0] * ns + ijk[..., 1]) * ns + ijk[..., 2]


def build_uniform_octree_3d(
    points: np.ndarray, pde: NonClassicalPDESpec, *, nlevels: int,
    root_center: Sequence[float] | None = None, root_extent: float | None = None,
) -> UniformOctree3D:
    """Build a uniform 3D octree of depth *nlevels* with PDE List-1/List-2."""
    pts, nlev = np.ascontiguousarray(points, dtype=np.float64), int(nlevels)
    if pts.ndim != 2 or pts.shape[1] != 3 or nlev < 2:
        raise ValueError(f"Bad points {pts.shape} or nlevels {nlev}")
    rc = (0.5 * (pts.min(0) + pts.max(0)) if root_center is None
          else np.asarray(root_center, dtype=np.float64))
    if rc.shape != (3,):
        raise ValueError(f"root_center must have shape (3,), got {rc.shape}")
    re = (max(float(np.max(np.abs(pts - rc[None]))) * 2.0 * (1.0 + 1e-6), 1e-12)
          if root_extent is None else float(root_extent))
    ns_l, orig = 1 << nlev, rc - 0.5 * re
    ijk = np.clip(
        np.floor((pts - orig[None]) / (re / ns_l)).astype(np.int64), 0, ns_l - 1
    )
    lids = _flat_id(ijk, ns_l)
    perm = np.argsort(lids, kind="stable").astype(np.int64)
    inv_p = np.empty_like(perm)
    inv_p[perm] = np.arange(pts.shape[0], dtype=np.int64)
    cnts = np.bincount(lids, minlength=1 << (3 * nlev))
    l_ends = np.cumsum(cnts, dtype=np.int64)
    exts = tuple(re / float(1 << lev) for lev in range(nlev + 1))
    ctrs = tuple(
        np.ascontiguousarray(orig[None] + (_grid3(0, 1 << lev) + 0.5) * exts[lev])
        for lev in range(nlev + 1)
    )
    thr = (pde.mac_ratio * pde.box_circumradius_metric() - 1e-12
           if pde.metric_inv is not None else 0.0)
    if pde.metric_inv is None:
        near_offs = _grid3(-1, 2)
    else:
        emin = float(np.min(np.linalg.eigvalsh(pde.metric_inv)))
        k = max(2, math.ceil((thr + 1e-12) / math.sqrt(emin)) + 1)
        g = _grid3(-k, k + 1)
        near_offs = np.ascontiguousarray(g[_near_mask(g, pde, thr)], dtype=np.int32)
    near_s = {(int(d[0]), int(d[1]), int(d[2])) for d in near_offs}
    cands = sorted({
        (2 * px + rx, 2 * py + ry, 2 * pz + rz)
        for px, py, pz in near_s
        for rx in (-1, 0, 1) for ry in (-1, 0, 1) for rz in (-1, 0, 1)
        if (2 * px + rx, 2 * py + ry, 2 * pz + rz) not in near_s
    })
    emp = np.zeros((0, 3), dtype=np.int32)
    l2_all = [LevelInteractionList(lev, exts[lev], emp, (), ()) for lev in range(2)]
    for lev in range(2, nlev + 1):
        ns, tg = 1 << lev, _grid3(0, 1 << lev)
        tids, ok_o, pt_l, ps_l = _flat_id(tg, ns), [], [], []
        for off in cands:
            sg = tg - np.asarray(off, dtype=np.int32)[None]
            v = np.flatnonzero(np.all((sg >= 0) & (sg < ns), axis=1))
            if v.size and np.any(
                pn := _near_mask((tg[v] >> 1) - (sg[v] >> 1), pde, thr)
            ):
                sel = v[pn]
                ok_o.append(off)
                pt_l.append(tids[sel].astype(np.int32))
                ps_l.append(_flat_id(sg[sel], ns).astype(np.int32))
        oa = np.asarray(ok_o, dtype=np.int32) if ok_o else emp
        l2_all.append(
            LevelInteractionList(lev, exts[lev], oa, tuple(pt_l), tuple(ps_l))
        )
    sa = _grid3(0, ns_l)[:, None, :] - near_offs[None]
    in_b, sids = np.all((sa >= 0) & (sa < ns_l), axis=-1), _flat_id(sa, ns_l)
    l1 = tuple(sids[b, in_b[b]].astype(np.int32) for b in range(sa.shape[0]))
    return UniformOctree3D(
        nlev, rc, re, pts, np.ascontiguousarray(pts[perm]), perm, inv_p,
        l_ends - cnts, l_ends, exts, ctrs, tuple(l2_all), l1,
    )


def _apply_kernel_block(
    pde: _sp.NonClassicalPDESpec, t_pts: np.ndarray, s_pts: np.ndarray,
    s_chg: np.ndarray, self_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate kernel matvec between *t_pts* and *s_pts* with self-masking."""
    dc, disp = pde.n_components, t_pts[:, None, :] - s_pts[None, :, :]
    has_s = self_mask is not None and bool(np.any(self_mask))
    if has_s:
        assert self_mask is not None
        disp[self_mask, :] = 1.0
    gm = pde.kernel_eval(disp)
    if has_s:
        assert self_mask is not None
        gm[self_mask] = 0.0
    if dc == 1:
        return gm @ s_chg
    nt, ns = t_pts.shape[0], s_pts.shape[0]
    return (
        gm.transpose(0, 2, 1, 3).reshape(nt * dc, ns * dc) @ s_chg.reshape(ns * dc)
    ).reshape(nt, dc)


def _evaluate_list1_near_field(
    tree: UniformOctree3D, pde: _sp.NonClassicalPDESpec,
    charges_sorted: np.ndarray, *, exclude_self: bool = True,
) -> np.ndarray:
    """Evaluate exact leaf List-1 near-field interactions on *tree*."""
    dc = pde.n_components
    pot = np.zeros((tree.n_points, dc) if dc > 1 else tree.n_points)
    pts_s, st, en = tree.points_sorted, tree.leaf_starts, tree.leaf_ends
    for tb in range(tree.n_leaves):
        ts, te = int(st[tb]), int(en[tb])
        if ts == te:
            continue
        chunks = [
            np.arange(int(st[int(sb)]), int(en[int(sb)]), dtype=np.int64)
            for sb in tree.leaf_list1_neighbors[tb]
            if int(st[int(sb)]) < int(en[int(sb)])
        ]
        if chunks:
            s_idx = np.concatenate(chunks)
            mask = (
                np.arange(ts, te, dtype=np.int64)[:, None] == s_idx[None]
                if exclude_self else None
            )
            pot[ts:te] = _apply_kernel_block(
                pde, pts_s[ts:te], pts_s[s_idx], charges_sorted[s_idx], mask
            )
    return pot


def direct_evaluate_3d(
    points: np.ndarray, charges: np.ndarray, pde: NonClassicalPDESpec, *,
    target_indices: np.ndarray | None = None,
    exclude_self: bool = True, chunk_size: int = 256,
) -> DirectEvalResult:
    """Evaluate exact ``O(N^2)`` free-space potential for *pde*."""
    pts = np.ascontiguousarray(points, dtype=np.float64)
    chg = np.ascontiguousarray(charges, dtype=np.float64)
    n_s, dc = pts.shape[0], pde.n_components
    t_idx = (
        np.arange(n_s, dtype=np.int64) if target_indices is None
        else np.ascontiguousarray(target_indices, dtype=np.int64).ravel()
    )
    nt, s_ar = int(t_idx.size), np.arange(n_s, dtype=np.int64)[None]
    out, t0 = np.zeros((nt, dc) if dc > 1 else nt), time.perf_counter()
    for i0 in range(0, nt, int(chunk_size)):
        ts = t_idx[i0 : min(nt, i0 + int(chunk_size))]
        out[i0 : i0 + ts.size] = _apply_kernel_block(
            pde, pts[ts], pts, chg, (ts[:, None] == s_ar) if exclude_self else None
        )
    dt = time.perf_counter() - t0
    return DirectEvalResult(out, t_idx, dt, dt * (float(n_s) / max(float(nt), 1.0)))


def _level_offsets(l2: LevelInteractionList) -> list[_bs._Off]:
    """Return integer offset tuples for one List-2 interaction level."""
    return [(int(r[0]), int(r[1]), int(r[2])) for r in l2.offsets]


def _apply_dense_m2l(
    l2: LevelInteractionList, m_lev: np.ndarray,
    m2l_dict: dict[_bs._Off, np.ndarray], h_scale: float, out: np.ndarray,
) -> int:
    """Apply offset-batched dense GEMM M2L translations and return FLOPs."""
    nb, flops = m_lev.shape[1], 0
    for io, off in enumerate(_level_offsets(l2)):
        tg, sr = l2.pair_tgts[io], l2.pair_srcs[io]
        np.add.at(out, tg, (m_lev[sr] @ m2l_dict[off].T) * h_scale)
        flops += 2 * int(tg.size) * nb * nb
    return flops


def _apply_cone_m2l(
    l2: LevelInteractionList, m_lev: np.ndarray,
    cones: dict[int, _bs._ConeSVDM2L], h_scale: float, out: np.ndarray,
) -> int:
    """Apply 6-cone SVD M2L translations for one level and return FLOPs."""
    n_box, nm, offs = m_lev.shape[0], m_lev.shape[1], _level_offsets(l2)
    cidx: dict[int, list[int]] = {}
    for io, ot in enumerate(offs):
        cidx.setdefault(_bs._classify_cone_3d(ot), []).append(io)
    flops = 0
    for cid, ilist in cidx.items():
        cp = cones[cid]
        mc, lc_m = m_lev @ cp.v_mat, np.zeros((n_box, cp.rank_left))
        flops += 2 * n_box * nm * (cp.rank_right + cp.rank_left)
        for io in ilist:
            tg, sr = l2.pair_tgts[io], l2.pair_srcs[io]
            np.add.at(lc_m, tg, (mc[sr] @ cp.core_by_offset[offs[io]].T) * h_scale)
            flops += 2 * int(tg.size) * cp.rank_left * cp.rank_right
        out += lc_m @ cp.u_mat.T
    return flops


def _m2m_octants(
    m_child: np.ndarray, mats: Sequence[np.ndarray] | np.ndarray, ns_p: int
) -> np.ndarray:
    """Accumulate 8-child M2M contributions into parent level array."""
    ns_c, nb, n_par = 2 * ns_p, m_child.shape[1], ns_p**3
    mc, out = m_child.reshape(ns_c, ns_c, ns_c, nb), np.zeros((n_par, nb))
    for oid in range(8):
        ox, oy, oz = (oid >> 2) & 1, (oid >> 1) & 1, oid & 1
        out += mc[ox::2, oy::2, oz::2, :].reshape(n_par, nb) @ mats[oid].T
    return out


def _l2l_octants(
    loc_p: np.ndarray, loc_c: np.ndarray, mats: Sequence[np.ndarray] | np.ndarray,
    ns_p: int, post: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    """Scatter 8-child L2L contributions from parent to child level array."""
    ns_c, nb = 2 * ns_p, loc_p.shape[1]
    lcv = loc_c.reshape(ns_c, ns_c, ns_c, nb)
    for oid in range(8):
        ox, oy, oz = (oid >> 2) & 1, (oid >> 1) & 1, oid & 1
        val = loc_p @ mats[oid].T
        lcv[ox::2, oy::2, oz::2, :] += (
            post(val) if post is not None else val
        ).reshape(ns_p, ns_p, ns_p, nb)


class _OctreeFMMBase:
    """Shared near-field init, level-op lookup, and result wrapping for 3D FMM."""

    tree: UniformOctree3D
    pde: _sp.NonClassicalPDESpec
    setup_s: float
    n_basis: int
    _unit_ops: Any
    _level_ops: dict[int, Any]

    def _ops_at(self, lev: int) -> Any:
        """Return precomputed operators for tree level *lev*."""
        return self._unit_ops if self.pde.is_homogeneous else self._level_ops[lev]

    def _all_offsets(self) -> list[_bs._Off]:
        """Return sorted unique List-2 integer offsets across ``self.tree``."""
        return sorted(
            {o for l2 in self.tree.level_list2 for o in _level_offsets(l2)}
        )

    def _prep_eval(
        self, charges: np.ndarray, exclude_self: bool, include_near: bool
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Permute charges and evaluate or zero-initialize near-field potential."""
        chg_s = np.ascontiguousarray(charges, dtype=np.float64)[self.tree.perm]
        t0 = time.perf_counter()
        if include_near:
            pot = _evaluate_list1_near_field(
                self.tree, self.pde, chg_s, exclude_self=exclude_self
            )
        else:
            dc, np_t = self.pde.n_components, self.tree.n_points
            pot = np.zeros((np_t, dc) if dc > 1 else np_t)
        return chg_s, pot, time.perf_counter() - t0

    def _wrap_result(
        self, method: str, pot_s: np.ndarray, near_s: float, far_s: float,
        flops: int, order: int, extra: dict[str, Any],
    ) -> NonClassicalFMMResult:
        """Unpermute potential and package :class:`NonClassicalFMMResult`."""
        return NonClassicalFMMResult(
            method, self.pde.name, np.ascontiguousarray(pot_s[self.tree.inv_perm]),
            self.setup_s, near_s, far_s, self.setup_s + near_s + far_s,
            self.n_basis, flops, order, self.tree.n_points, self.tree.nlevels, extra,
        )


def kifmm_cube_surface_points(p_ki: int, half_side: float) -> np.ndarray:
    """Return Ying--Biros--Zorin cube proxy-surface nodes of *half_side*."""
    p = int(p_ki)
    if p < 2:
        raise ValueError(f"p_ki must be >= 2, got {p_ki!r}")
    t, grid = np.linspace(-1.0, 1.0, p), _grid3(0, p)
    on_s = np.any((grid == 0) | (grid == p - 1), axis=1)
    return np.ascontiguousarray(t[grid[on_s]] * float(half_side), dtype=np.float64)


def _factor_tikhonov_svd(mat: np.ndarray, reg: float) -> _SVDFactor:
    """Return factored SVD Tikhonov pseudoinverse ``(U, s_filt, Vh)``."""
    um, sm, vhm = np.linalg.svd(mat, full_matrices=False)
    lam = float(reg) * max(float(sm[0]) if sm.size else 1.0, 1e-300)
    return (
        np.ascontiguousarray(um),
        np.ascontiguousarray(sm / (sm * sm + lam * lam)),
        np.ascontiguousarray(vhm),
    )


def _apply_svd_rows(fac: _SVDFactor, rhs: np.ndarray) -> np.ndarray:
    """Apply factored ``K^+`` to each row of *rhs* stably."""
    return ((rhs @ fac[0]) * fac[1][None, :]) @ fac[2]


def select_kifmm_order(pde: NonClassicalPDESpec, tol: float) -> int:
    """Return calibrated KIFMM surface order for *tol*."""
    return _sp._select_order(
        pde, tol, _KIFMM_ORDERS, (6, 10, 13), (8, 10, 13), (6, 9, 12)
    )


class _KIFMMLevelOps(NamedTuple):
    """Precomputed factored KIFMM operators for one box extent."""

    uc: _SVDFactor
    dc: _SVDFactor
    m2m_chk: tuple[np.ndarray, ...] | None
    l2l_chk: tuple[np.ndarray, ...] | None
    m2l: dict[_bs._Off, np.ndarray]


class ProxySurfaceKIFMM3D(_OctreeFMMBase):
    """Proxy-surface Kernel-Independent FMM (Ying--Biros--Zorin) on a 3D octree."""

    def __init__(
        self, tree: UniformOctree3D, pde: NonClassicalPDESpec, *,
        p_ki: int | None = None, tol: float = 1e-9, reg: float = 1e-14,
        two_shell_for_order4: bool = True,
    ) -> None:
        """Precompute KIFMM proxy-surface operators for *tree* and *pde*."""
        t0 = time.perf_counter()
        self.tree, self.pde, self.tol, self.reg = tree, pde, float(tol), float(reg)
        self.p_ki = select_kifmm_order(pde, self.tol) if p_ki is None else int(p_ki)
        self.two_shell_for_order4 = bool(two_shell_for_order4)
        ye = kifmm_cube_surface_points(self.p_ki, 0.525)
        yc = kifmm_cube_surface_points(self.p_ki, 1.475)
        if pde.pde_order == 4 and self.two_shell_for_order4:
            p2 = max(3, self.p_ki - 2)
            ye = np.ascontiguousarray(
                np.vstack([ye, kifmm_cube_surface_points(p2, 0.625)])
            )
            yc = np.ascontiguousarray(
                np.vstack([yc, kifmm_cube_surface_points(p2, 1.35)])
            )
        self.y_eq_unit, self.y_chk_unit = ye, yc
        self.n_surf_pts = int(ye.shape[0])
        self.n_basis = self.n_surf_pts * pde.n_components
        self._unit_ops: _KIFMMLevelOps | None = None
        self._level_ops: dict[int, _KIFMMLevelOps] = {}
        if pde.is_homogeneous:
            self._unit_ops = self._build_ops(1.0, self._all_offsets(), True)
        else:
            for lev in range(1, tree.nlevels + 1):
                self._level_ops[lev] = self._build_ops(
                    tree.level_extents[lev], _level_offsets(tree.level_list2[lev]),
                    lev < tree.nlevels,
                )
        self.setup_s = time.perf_counter() - t0

    def _build_ops(
        self, h_l: float, offsets: Sequence[_bs._Off], need_ch: bool
    ) -> _KIFMMLevelOps:
        """Build factored KIFMM operators for box extent *h_l* and *offsets*."""
        pde, yel, ycl = self.pde, h_l * self.y_eq_unit, h_l * self.y_chk_unit
        uc = _factor_tikhonov_svd(_ek(pde, ycl, yel), self.reg)
        dc = _factor_tikhonov_svd(_ek(pde, yel, ycl), self.reg)
        m2m_c = l2l_c = None
        if need_ch:
            shs = [sh[None] + 0.5 * yel for sh in 0.5 * h_l * _sp._UNIT_CORNERS]
            m2m_c = tuple(_ek(pde, ycl, s) for s in shs)
            l2l_c = tuple(_ek(pde, s, ycl) for s in shs)
        m2l_d: dict[_bs._Off, np.ndarray] = {}
        for off in offsets:
            neg = (-off[0], -off[1], -off[2])
            m2l_d[off] = (
                np.ascontiguousarray(m2l_d[neg].T)
                if pde.is_self_adjoint and neg in m2l_d
                else _ek(pde, h_l * np.asarray(off, float)[None] + yel, yel)
            )
        return _KIFMMLevelOps(uc, dc, m2m_c, l2l_c, m2l_d)

    def evaluate(
        self, charges: np.ndarray, *,
        exclude_self: bool = True, include_near_field: bool = True,
    ) -> NonClassicalFMMResult:
        """Evaluate the 3D potential via Proxy-Surface KIFMM."""
        tree, pde, dc = self.tree, self.pde, self.pde.n_components
        chg_s, pot_s, near_s = self._prep_eval(
            charges, exclude_self, include_near_field
        )
        nb, nlev, t_f0 = self.n_basis, tree.nlevels, time.perf_counter()
        nl, hl = tree.n_leaves, tree.leaf_extent
        lc, st, en = tree.level_centers[nlev], tree.leaf_starts, tree.leaf_ends
        pts_s, ycl = tree.points_sorted, hl * self.y_chk_unit
        chk_rhs = np.zeros((nl, nb), dtype=np.float64)
        for b in range(nl):
            s0, s1 = int(st[b]), int(en[b])
            if s0 < s1:
                chk_rhs[b] = (
                    _ek(pde, ycl, pts_s[s0:s1] - lc[b][None])
                    @ chg_s[s0:s1].reshape(-1)
                )
        inv_sc = hl ** (-pde.homogeneity_power) if pde.is_homogeneous else 1.0
        mults = {nlev: _apply_svd_rows(self._ops_at(nlev).uc, chk_rhs * inv_sc)}
        for lev in range(nlev - 1, 1, -1):
            op = self._ops_at(lev)
            assert op.m2m_chk is not None
            mults[lev] = _apply_svd_rows(
                op.uc, _m2m_octants(mults[lev + 1], op.m2m_chk, 1 << lev)
            )
        locs, flops = {}, 0
        for lev in range(2, nlev + 1):
            n_box, op = 1 << (3 * lev), self._ops_at(lev)
            chk_l = np.zeros((n_box, nb), dtype=np.float64)
            flops += (
                _apply_dense_m2l(tree.level_list2[lev], mults[lev], op.m2l, 1, chk_l)
                + 4 * n_box * nb * nb
            )
            locs[lev] = _apply_svd_rows(op.dc, chk_l)
        l2l_sc = 2.0**pde.homogeneity_power if pde.is_homogeneous else 1.0
        for lev in range(2, nlev):
            op_p, dc_c = self._ops_at(lev), self._ops_at(lev + 1).dc
            assert op_p.l2l_chk is not None
            _l2l_octants(
                locs[lev], locs[lev + 1], op_p.l2l_chk, 1 << lev,
                lambda v, f=dc_c: _apply_svd_rows(f, v * l2l_sc),
            )
        for b in range(nl):
            s0, s1 = int(st[b]), int(en[b])
            if s0 < s1:
                val = _ek(pde, pts_s[s0:s1] - lc[b][None], ycl) @ locs[nlev][b]
                pot_s[s0:s1] += val if dc == 1 else val.reshape(s1 - s0, dc)
        extra = {
            "baseline_kind": "internal_ybz_kifmm", "p_ki": self.p_ki,
            "n_surf_pts": self.n_surf_pts, "reg": self.reg,
            "two_shell": bool(pde.pde_order == 4 and self.two_shell_for_order4),
        }
        return self._wrap_result(
            "kifmm", pot_s, near_s, time.perf_counter() - t_f0, flops, self.p_ki,
            extra,
        )


class _OrthoLevelOps(NamedTuple):
    """Precomputed orthonormal PDE-conforming FMM operators for one level."""

    basis: _bs.OrthonormalPDEBasis
    m2m_src: np.ndarray | None
    l2l_tgt: np.ndarray | None
    m2l_dense: dict[_bs._Off, np.ndarray] | None
    m2l_cones: dict[int, _bs._ConeSVDM2L] | None


def _build_ortho_m2m_l2l(
    pde: _sp.NonClassicalPDESpec,
    bl: _bs.OrthonormalPDEBasis, bc: _bs.OrthonormalPDEBasis,
) -> tuple[np.ndarray, np.ndarray]:
    """Build grid-ordered ``(m2m_src, l2l_tgt)`` between parent *bl* and *bc*."""
    if isinstance(bl.target_basis, _bs.VectorLegendrePDEBasis):
        m2m = np.ascontiguousarray(
            _bs.build_navier_all_orthant_m2m(bl.target_basis)[_GRID_TO_ORTH]
        )
        return m2m, np.ascontiguousarray(np.transpose(m2m, (0, 2, 1)))
    from volumential.fmm.taylor_m2l.legendre_basis import (
        LegendreBasisSpec,
        build_legendre_all_orthant_m2m as _m2m,
    )

    bs1, bs2 = bl.source_basis, bc.source_basis
    bt1, bt2 = bl.target_basis, bc.target_basis
    assert isinstance(bs1, LegendreBasisSpec) and isinstance(bs2, LegendreBasisSpec)
    assert isinstance(bt1, LegendreBasisSpec) and isinstance(bt2, LegendreBasisSpec)
    m2m = np.ascontiguousarray(_m2m(bs1, bs2)[_GRID_TO_ORTH])
    ls = m2m if pde.is_self_adjoint else np.ascontiguousarray(
        _m2m(bt1, bt2)[_GRID_TO_ORTH]
    )
    return m2m, np.ascontiguousarray(np.transpose(ls, (0, 2, 1)))


class OrthonormalPDEFMM3D(_OctreeFMMBase):
    """Unified PDE-conforming orthonormal-basis 3D FMM for non-classical PDEs."""

    def __init__(
        self, tree: UniformOctree3D, pde: NonClassicalPDESpec, *,
        order: int | None = None, tol: float = 1e-9,
        m2l_compression: Literal["svd", "dense"] = "svd",
        use_b3_orbits: bool = True, use_proxy_shell: bool = True,
    ) -> None:
        """Precompute orthonormal PDE basis and M2M/M2L/L2L operators."""
        if m2l_compression not in ("svd", "dense"):
            raise ValueError(f"Bad m2l_compression {m2l_compression!r}")
        t0 = time.perf_counter()
        self.tree, self.pde, self.tol = tree, pde, float(tol)
        self.order = (_bs.select_orthonormal_order(pde, self.tol)
                      if order is None else int(order))
        self.m2l_compression = m2l_compression
        self.use_b3_orbits = bool(use_b3_orbits)
        self.use_proxy_shell = bool(use_proxy_shell)
        self.n_canonical_m2l_builds = 0
        self.used_b3_orbits = self.used_proxy_shell = False
        self._unit_ops: _OrthoLevelOps | None = None
        self._level_ops: dict[int, _OrthoLevelOps] = {}
        if pde.is_homogeneous:
            bas = _bs.build_orthonormal_pde_basis(pde, self.order, box_extent=1.0)
            m2m, l2l = _build_ortho_m2m_l2l(pde, bas, bas)
            md, mc = self._build_m2l_ops(bas, self._all_offsets(), 1.0)
            self._unit_ops = _OrthoLevelOps(bas, m2m, l2l, md, mc)
            self.n_basis = bas.n_modes
        else:
            nlev = tree.nlevels
            bases = {
                lev: _bs.build_orthonormal_pde_basis(
                    pde, self.order, box_extent=tree.level_extents[lev]
                )
                for lev in range(2, nlev + 1)
            }
            for lev, bl in bases.items():
                m2m, l2l = (_build_ortho_m2m_l2l(pde, bl, bases[lev + 1])
                            if lev < nlev else (None, None))
                md, mc = self._build_m2l_ops(
                    bl, _level_offsets(tree.level_list2[lev]),
                    tree.level_extents[lev],
                )
                self._level_ops[lev] = _OrthoLevelOps(bl, m2m, l2l, md, mc)
            self.n_basis = bases[nlev].n_modes
        self.setup_s = time.perf_counter() - t0

    def _build_m2l_ops(
        self, basis: _bs.OrthonormalPDEBasis,
        offsets: Sequence[_bs._Off], box_extent: float,
    ) -> tuple[dict[_bs._Off, np.ndarray] | None, dict[int, _bs._ConeSVDM2L] | None]:
        """Build dense or 6-cone SVD M2L operators via the fastest exact path."""
        pde = self.pde
        can_b3 = (
            self.use_b3_orbits and pde.is_isotropic and pde.is_self_adjoint
            and (basis.source_basis is basis.target_basis)
            and (_bs._extract_mode_parities(basis.target_basis) is not None)
        )
        if self.m2l_compression == "dense":
            td, nb = _bs._build_m2l_dict_for_basis(
                pde, basis, offsets, box_extent, use_b3_orbits=can_b3
            )
            self.n_canonical_m2l_builds += nb
            self.used_b3_orbits = self.used_b3_orbits or can_b3
            return td, None
        if can_b3:
            cs, nb = _bs._build_cone_svd_b3_orbits(
                pde, basis, offsets, box_extent, self.tol
            )
            self.used_b3_orbits = True
        elif self.use_proxy_shell and pde.n_components == 1 and len(offsets) >= 24:
            cs, nb = _bs._build_cone_svd_proxy_shell(
                pde, basis, offsets, box_extent, self.tol
            )
            self.used_proxy_shell = True
        else:
            td, nb = _bs._build_m2l_dict_for_basis(
                pde, basis, offsets, box_extent, use_b3_orbits=False
            )
            raw: dict[int, dict[_bs._Off, np.ndarray]] = {}
            for off, mat in td.items():
                raw.setdefault(_bs._classify_cone_3d(off), {})[off] = mat
            cs = {c: _bs._compress_cone_m2l_svd(s, self.tol) for c, s in raw.items()}
        self.n_canonical_m2l_builds += nb
        return None, cs

    def average_svd_rank(self) -> float | None:
        """Return mean 6-cone SVD rank when ``m2l_compression='svd'``."""
        if self.m2l_compression != "svd":
            return None
        ops_l = ([self._unit_ops] if self.pde.is_homogeneous and self._unit_ops
                 else list(self._level_ops.values()))
        ranks = [0.5 * (cp.rank_left + cp.rank_right)
                 for op in ops_l if op.m2l_cones for cp in op.m2l_cones.values()]
        return float(np.mean(ranks)) if ranks else None

    def evaluate(
        self, charges: np.ndarray, *,
        exclude_self: bool = True, include_near_field: bool = True,
    ) -> NonClassicalFMMResult:
        """Evaluate the 3D potential via Unified Orthonormal-Basis PDE FMM."""
        tree, pde, dc = self.tree, self.pde, self.pde.n_components
        chg_s, pot_s, near_s = self._prep_eval(
            charges, exclude_self, include_near_field
        )
        nm, nlev, t_f0 = self.n_basis, tree.nlevels, time.perf_counter()
        nl, st, en = tree.n_leaves, tree.leaf_starts, tree.leaf_ends
        bl = self._ops_at(nlev).basis
        bpt = np.repeat(np.arange(nl, dtype=np.int64), en - st)
        u_l = (tree.points_sorted - tree.level_centers[nlev][bpt]) / tree.leaf_extent
        b_src = bl.eval_source(u_l)
        w = (
            b_src * chg_s[:, None] if dc == 1
            else np.einsum("ncm,nc->nm", b_src, chg_s)
        )
        ml, ne = np.zeros((nl, nm), dtype=np.float64), np.flatnonzero(en > st)
        if ne.size:
            ml[ne] = np.add.reduceat(w, st[ne], axis=0)
        mults: dict[int, np.ndarray] = {nlev: ml}
        for lev in range(nlev - 1, 1, -1):
            m2m = self._ops_at(lev).m2m_src
            assert m2m is not None
            mults[lev] = _m2m_octants(mults[lev + 1], m2m, 1 << lev)
        locs, flops = {}, 0
        for lev in range(2, nlev + 1):
            l2, op = tree.level_list2[lev], self._ops_at(lev)
            loc_l, m_l = np.zeros((1 << (3 * lev), nm)), mults[lev]
            hsc = (tree.level_extents[lev] ** pde.homogeneity_power
                   if pde.is_homogeneous else 1.0)
            if self.m2l_compression == "dense":
                assert op.m2l_dense is not None
                flops += _apply_dense_m2l(l2, m_l, op.m2l_dense, hsc, loc_l)
            else:
                assert op.m2l_cones is not None
                flops += _apply_cone_m2l(l2, m_l, op.m2l_cones, hsc, loc_l)
            locs[lev] = loc_l
        for lev in range(2, nlev):
            l2l = self._ops_at(lev).l2l_tgt
            assert l2l is not None
            _l2l_octants(locs[lev], locs[lev + 1], l2l, 1 << lev)
        b_tgt = b_src if bl.target_basis is bl.source_basis else bl.eval_target(u_l)
        lp = locs[nlev][bpt]
        pot_s += (np.sum(b_tgt * lp, 1) if dc == 1
                  else np.einsum("ncm,nm->nc", b_tgt, lp))
        extra = {
            "order": self.order, "m2l_compression": self.m2l_compression,
            "avg_svd_rank": self.average_svd_rank(),
            "used_b3_orbits": self.used_b3_orbits,
            "used_proxy_shell": self.used_proxy_shell,
            "n_canonical_m2l_builds": self.n_canonical_m2l_builds,
        }
        return self._wrap_result(
            f"orthonormal_pde_{self.m2l_compression}", pot_s, near_s,
            time.perf_counter() - t_f0, flops, self.order, extra,
        )


def compute_potential_errors(
    approx: np.ndarray, exact: np.ndarray
) -> dict[str, float]:
    """Compute relative ``L2`` and max-relative potential errors."""
    a, e = np.asarray(approx, dtype=np.float64), np.asarray(exact, dtype=np.float64)
    diff = a - e
    dn = np.linalg.norm(diff, axis=1) if e.ndim == 2 else np.abs(diff)
    en = np.linalg.norm(e, axis=1) if e.ndim == 2 else np.abs(e)
    rl2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(e)), 1e-300))
    return {
        "rel_l2_err": rl2,
        "max_rel_err": float(np.max(dn) / max(float(np.max(en)), 1e-300)),
    }


def verify_geometric_convergence(
    pde: NonClassicalPDESpec, orders: Sequence[int] = (4, 6, 8, 10, 12), *,
    offset: Sequence[float] | None = None, box_extent: float = 0.25,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify empirical error against the independent Cauchy analytic bound."""
    off = (pde.tightest_admissible_offset() if offset is None
           else np.asarray(offset, dtype=np.float64))
    rng = np.random.default_rng(int(seed))
    bnd = np.vstack([_sp._UNIT_CORNERS, _FACE_CENTERS])
    u_s = np.vstack([bnd, rng.uniform(-0.48, 0.48, (24, 3))])
    v_t = np.vstack([bnd, rng.uniform(-0.48, 0.48, (24, 3))])
    be = float(box_extent)
    ge = _ek(pde, be * (off[None] + v_t), be * u_s)
    okey = (round(float(off[0])), round(float(off[1])), round(float(off[2])))
    d_sing, d_low = pde.analytic_singularity_distance(off)
    rho_a = d_sing / max(pde.box_circumradius_metric(), 1e-300)
    recs: list[dict[str, Any]] = []
    for p in map(int, orders):
        bas = _bs.build_orthonormal_pde_basis(pde, p, box_extent=be)
        t_d, _ = _bs._build_m2l_dict_for_basis(
            pde, bas, [okey], be, use_b3_orbits=False
        )
        ga = (
            (bas.eval_target(v_t).reshape(-1, bas.n_modes) @ t_d[okey])
            @ bas.eval_source(u_s).reshape(-1, bas.n_source_modes).T
        )
        rel = float(np.linalg.norm(ga - ge) / max(float(np.linalg.norm(ge)), 1e-300))
        ab = float(
            _sp.a_priori_error_bound(pde, p, offset=off, box_extent=be)[
                "analytic_bound"
            ]
        )
        recs.append({
            "order": p, "n_modes": bas.n_modes, "rel_err": rel,
            "max_abs_err": float(np.max(np.abs(ga - ge))),
            "analytic_bound": ab, "bound": ab, "bound_satisfied": bool(rel <= ab),
        })
    ps = np.array([r["order"] for r in recs], dtype=np.float64)
    le = np.log(np.maximum([r["rel_err"] for r in recs], 1e-16))
    slope = float(np.polyfit(ps, le, 1)[0]) if len(recs) >= 2 else 0.0
    return {
        "pde_name": pde.name, "offset": [float(v) for v in off], "box_extent": be,
        "d_sing": d_sing, "d_sing_metric_lower": d_low, "rho_analytic": rho_a,
        "analytic_decay_factor": 1.0 / rho_a, "measured_decay_rate": math.exp(slope),
        "all_bounds_satisfied": all(bool(r["bound_satisfied"]) for r in recs),
        "records": recs,
    }


def make_smooth_test_distribution(
    n_points: int, pde: NonClassicalPDESpec, *, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic 3D points in ``[-0.5, 0.5]^3`` and charges."""
    pts = np.random.default_rng(int(seed)).uniform(-0.495, 0.495, (int(n_points), 3))
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    q0 = 1.0 + 0.5 * np.sin(4.0 * x - 3.0 * y + 2.0 * z)
    if pde.n_components == 1:
        return np.ascontiguousarray(pts), np.ascontiguousarray(q0)
    q = np.column_stack([
        q0, 0.7 + 0.4 * np.cos(3.0 * x + 2.0 * y - 4.0 * z),
        -0.5 + 0.6 * np.sin(2.0 * x + 5.0 * y + 3.0 * z),
    ])
    return np.ascontiguousarray(pts), np.ascontiguousarray(q)


def run_nonclassical_pde_comparison(
    pde: NonClassicalPDESpec, *, n_points: int = 4096, nlevels: int = 3,
    tol: float = 1e-9, order_ortho: int | None = None, p_ki: int | None = None,
    n_ref_targets: int = 256, seed: int = 42,
    include_kifmm: bool = True, include_dense_ortho: bool = False,
) -> dict[str, Any]:
    """Run an end-to-end apples-to-apples benchmark for one PDE and tolerance."""
    pts, chg = make_smooth_test_distribution(n_points, pde, seed=seed)
    tree = build_uniform_octree_3d(
        pts, pde, nlevels=nlevels, root_center=(0.0, 0.0, 0.0), root_extent=1.0
    )
    nr = int(n_ref_targets)
    ref_idx = (
        np.arange(n_points, dtype=np.int64) if nr >= n_points
        else np.arange(0, n_points, max(1, n_points // nr), dtype=np.int64)[:nr]
    )
    direct = direct_evaluate_3d(pts, chg, pde, target_indices=ref_idx)

    def _sum(r: NonClassicalFMMResult) -> dict[str, Any]:
        """Summarize timing, FLOPs, basis size, and accuracy of *r*."""
        return {
            "n_basis": r.n_basis, "setup_s": r.setup_s, "near_s": r.near_s,
            "far_s": r.far_s, "total_s": r.total_s, "m2l_flops": r.m2l_flops,
            **compute_potential_errors(r.potential[ref_idx], direct.potential),
        }

    o_svd = OrthonormalPDEFMM3D(tree, pde, order=order_ortho, tol=tol)
    r_svd = o_svd.evaluate(chg)
    out: dict[str, Any] = {
        "pde_name": pde.name, "n_points": int(n_points), "nlevels": int(nlevels),
        "tol": float(tol), "n_ref_targets": int(ref_idx.size),
        "direct": {
            "measured_subset_s": direct.elapsed_s,
            "estimated_full_n_s": direct.estimated_full_n_s,
        },
        "orthonormal_pde_svd": {
            "order": r_svd.order, "avg_svd_rank": o_svd.average_svd_rank(),
            "used_b3_orbits": o_svd.used_b3_orbits,
            "used_proxy_shell": o_svd.used_proxy_shell,
            "n_canonical_m2l_builds": o_svd.n_canonical_m2l_builds, **_sum(r_svd),
        },
    }
    if include_dense_ortho:
        r_d = OrthonormalPDEFMM3D(
            tree, pde, order=o_svd.order, tol=tol, m2l_compression="dense"
        ).evaluate(chg)
        out["orthonormal_pde_dense"] = {"order": r_d.order, **_sum(r_d)}
    if include_kifmm:
        ki = ProxySurfaceKIFMM3D(tree, pde, p_ki=p_ki, tol=tol)
        r_ki = ki.evaluate(chg)
        out["kifmm"] = {
            "baseline_kind": "internal_ybz_kifmm", "p_ki": ki.p_ki, **_sum(r_ki),
        }
        out["basis_comparison"] = _sp.basis_dimension_comparison(
            pde, r_svd.order, ki.p_ki
        )
        out["speedups_vs_kifmm"] = {
            "far_speedup": float(r_ki.far_s / max(r_svd.far_s, 1e-12)),
            "total_speedup": float(r_ki.total_s / max(r_svd.total_s, 1e-12)),
            "m2l_flop_reduction": float(
                r_ki.m2l_flops / max(float(r_svd.m2l_flops), 1.0)
            ),
            "basis_reduction": float(r_ki.n_basis / max(float(r_svd.n_basis), 1.0)),
        }
    return out
