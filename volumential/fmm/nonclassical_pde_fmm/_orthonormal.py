# SPDX-License-Identifier: MIT
"""Orthonormal PDE-conforming 3D FMM engine (OrthonormalPDEFMM3D)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from volumential.fmm.nonclassical_pde_fmm._b3_svd import (
    _build_cone_svd_b3_orbits,
    _build_cone_svd_proxy_shell,
    _build_m2l_dict_for_basis,
    _classify_cone_3d,
    _compress_cone_m2l_svd,
    _ConeSVDM2L,
    select_orthonormal_order,
)
from volumential.fmm.nonclassical_pde_fmm._basis import (
    OrthonormalPDEBasis,
    VectorLegendrePDEBasis,
    _extract_mode_parities,
    build_navier_all_orthant_m2m,
    build_orthonormal_pde_basis,
)
from volumential.fmm.nonclassical_pde_fmm._octree import (
    NonClassicalFMMResult,
    UniformOctree3D,
    _evaluate_list1_near_field,
)
from volumential.fmm.nonclassical_pde_fmm._specs import NonClassicalPDESpec


@dataclass
class _OrthoLevelOps:
    """Precomputed orthonormal PDE-conforming FMM operators for one level."""

    basis: OrthonormalPDEBasis
    m2m_src: np.ndarray | None  # (8, n_modes_parent, n_modes_child)
    l2l_tgt: np.ndarray | None  # (8, n_modes_child, n_modes_parent)
    m2l_dense: dict[tuple[int, int, int], np.ndarray] | None
    m2l_cones: dict[int, _ConeSVDM2L] | None

class OrthonormalPDEFMM3D:
    """Unified PDE-conforming orthonormal-basis 3D FMM for non-classical PDEs.

    Uses zero classical spherical harmonics: builds the strictly orthonormal
    Legendre PDE nullspace (:math:`\\kappa_2(Q) = 1.000`) directly from the
    constant-coefficient PDE operator (scalar via
    :func:`~volumential.fmm.taylor_m2l.legendre_basis.build_legendre_pde_basis`
    or coupled 3D vector via :func:`build_navier_orthonormal_basis`), exact
    8-orthant M2M/L2L translations, exact octahedral :math:`B_3` 16-orbit
    symmetry for isotropic PDEs, and proxy-shell skeleton batched-BLAS M2L
    construction for non-isotropic PDEs on the exact same
    :class:`UniformOctree3D` as :class:`ProxySurfaceKIFMM3D`.
    """

    def __init__(
        self,
        tree: UniformOctree3D,
        pde: NonClassicalPDESpec,
        *,
        order: int | None = None,
        tol: float = 1e-9,
        m2l_compression: Literal["svd", "dense"] = "svd",
        use_b3_orbits: bool = True,
        use_proxy_shell: bool = True,
    ) -> None:
        """Precompute orthonormal PDE basis and M2M/M2L/L2L operators."""
        if m2l_compression not in ("svd", "dense"):
            raise ValueError(
                f"m2l_compression must be 'svd' or 'dense', got {m2l_compression!r}"
            )
        t0 = time.perf_counter()
        self.tree = tree
        self.pde = pde
        self.tol = float(tol)
        self.order = (
            select_orthonormal_order(pde, self.tol) if order is None else int(order)
        )
        self.m2l_compression = m2l_compression
        self.use_b3_orbits = bool(use_b3_orbits)
        self.use_proxy_shell = bool(use_proxy_shell)
        self.n_canonical_m2l_builds = 0
        self.used_b3_orbits = False
        self.used_proxy_shell = False

        self._unit_basis: OrthonormalPDEBasis | None = None
        self._unit_m2m_src: np.ndarray | None = None
        self._unit_l2l_tgt: np.ndarray | None = None
        self._unit_m2l_dense: dict[tuple[int, int, int], np.ndarray] | None = None
        self._unit_m2l_cones: dict[int, _ConeSVDM2L] | None = None
        self._level_ops: dict[int, _OrthoLevelOps] = {}

        if pde.is_homogeneous:
            self._build_homogeneous_ops()
            assert self._unit_basis is not None
            self.n_basis = self._unit_basis.n_modes
        else:
            self._build_inhomogeneous_ops()
            self.n_basis = self._level_ops[tree.nlevels].basis.n_modes

        self.setup_s = time.perf_counter() - t0

    def _build_m2l_ops_for_offsets(
        self,
        basis: OrthonormalPDEBasis,
        offsets: Sequence[tuple[int, int, int]],
        box_extent: float,
    ) -> tuple[
        dict[tuple[int, int, int], np.ndarray] | None,
        dict[int, _ConeSVDM2L] | None,
    ]:
        """Build dense or 6-cone SVD M2L operators using the fastest exact path."""
        pde = self.pde
        same_basis = basis.source_basis is basis.target_basis
        can_b3 = (
            self.use_b3_orbits
            and pde.is_isotropic
            and pde.is_self_adjoint
            and same_basis
            and (_extract_mode_parities(basis.target_basis) is not None)
        )
        if self.m2l_compression == "dense":
            t_dict, n_built = _build_m2l_dict_for_basis(
                pde,
                basis,
                offsets,
                box_extent=box_extent,
                use_b3_orbits=can_b3,
            )
            self.n_canonical_m2l_builds += n_built
            if can_b3:
                self.used_b3_orbits = True
            return t_dict, None

        if can_b3:
            cones, n_built = _build_cone_svd_b3_orbits(
                pde, basis, offsets, box_extent=box_extent, tol=self.tol
            )
            self.n_canonical_m2l_builds += n_built
            self.used_b3_orbits = True
            return None, cones

        if (
            self.use_proxy_shell
            and pde.n_components == 1
            and len(offsets) >= 24
        ):
            cones, n_built = _build_cone_svd_proxy_shell(
                pde, basis, offsets, box_extent=box_extent, tol=self.tol
            )
            self.n_canonical_m2l_builds += n_built
            self.used_proxy_shell = True
            return None, cones

        t_dict, n_built = _build_m2l_dict_for_basis(
            pde,
            basis,
            offsets,
            box_extent=box_extent,
            use_b3_orbits=False,
        )
        self.n_canonical_m2l_builds += n_built
        cones_raw: dict[int, dict[tuple[int, int, int], np.ndarray]] = {}
        for off, mat in t_dict.items():
            cones_raw.setdefault(_classify_cone_3d(off), {})[off] = mat
        cones = {
            cid: _compress_cone_m2l_svd(sub_d, self.tol)
            for cid, sub_d in cones_raw.items()
        }
        return None, cones

    def _octant_grid_to_legendre_oct(self, oct_id: int) -> int:
        """Map grid child index ``(ox<<2)|(oy<<1)|oz`` to Legendre octant bit."""
        # Grid child: ox=0 -> -1/4, ox=1 -> +1/4.
        # Legendre all-orthant M2M: bit ax == 0 -> +1/4, bit ax == 1 -> -1/4.
        ox = (oct_id >> 2) & 1
        oy = (oct_id >> 1) & 1
        oz = oct_id & 1
        bit0 = 0 if ox == 1 else 1
        bit1 = 0 if oy == 1 else 1
        bit2 = 0 if oz == 1 else 1
        return bit0 | (bit1 << 1) | (bit2 << 2)

    def _reorder_m2m_to_grid_octants(self, t_leg: np.ndarray) -> np.ndarray:
        """Reorder Legendre all-orthant M2M ``(8, np, nc)`` to grid octant order."""
        out = np.empty_like(t_leg)
        for grid_oct in range(8):
            out[grid_oct] = t_leg[self._octant_grid_to_legendre_oct(grid_oct)]
        return np.ascontiguousarray(out, dtype=np.float64)

    def _build_homogeneous_ops(self) -> None:
        """Build unit-box orthonormal basis, M2M/L2L, and M2L operators once."""
        pde = self.pde
        bas = build_orthonormal_pde_basis(pde, self.order, box_extent=1.0)
        self._unit_basis = bas

        if isinstance(bas.target_basis, VectorLegendrePDEBasis):
            t_leg = build_navier_all_orthant_m2m(bas.target_basis)
        else:
            from volumential.fmm.taylor_m2l.legendre_basis import (
                build_legendre_all_orthant_m2m,
            )

            t_leg = build_legendre_all_orthant_m2m(
                bas.target_basis, bas.target_basis
            )
        m2m_grid = self._reorder_m2m_to_grid_octants(t_leg)
        self._unit_m2m_src = m2m_grid
        self._unit_l2l_tgt = np.ascontiguousarray(
            np.transpose(m2m_grid, (0, 2, 1)), dtype=np.float64
        )

        all_offs: set[tuple[int, int, int]] = set()
        for l2 in self.tree.level_list2:
            for row in l2.offsets:
                all_offs.add((int(row[0]), int(row[1]), int(row[2])))
        m2l_dense, m2l_cones = self._build_m2l_ops_for_offsets(
            bas, sorted(all_offs), box_extent=1.0
        )
        self._unit_m2l_dense = m2l_dense
        self._unit_m2l_cones = m2l_cones

    def _build_inhomogeneous_ops(self) -> None:
        """Build level-dependent orthonormal basis, M2M/L2L, and M2L operators."""
        pde = self.pde
        nlev = self.tree.nlevels
        bases: dict[int, OrthonormalPDEBasis] = {}
        for lev in range(2, nlev + 1):
            bases[lev] = build_orthonormal_pde_basis(
                pde, self.order, box_extent=self.tree.level_extents[lev]
            )
        for lev in range(2, nlev + 1):
            bas_l = bases[lev]
            m2m_src: np.ndarray | None = None
            l2l_tgt: np.ndarray | None = None
            if lev < nlev:
                from volumential.fmm.taylor_m2l.legendre_basis import (
                    LegendreBasisSpec,
                    build_legendre_all_orthant_m2m,
                )

                bas_c = bases[lev + 1]
                assert isinstance(bas_l.source_basis, LegendreBasisSpec)
                assert isinstance(bas_c.source_basis, LegendreBasisSpec)
                assert isinstance(bas_l.target_basis, LegendreBasisSpec)
                assert isinstance(bas_c.target_basis, LegendreBasisSpec)
                t_src_leg = build_legendre_all_orthant_m2m(
                    bas_l.source_basis, bas_c.source_basis
                )
                m2m_src = self._reorder_m2m_to_grid_octants(t_src_leg)
                if pde.is_self_adjoint:
                    l2l_tgt = np.ascontiguousarray(
                        np.transpose(m2m_src, (0, 2, 1)), dtype=np.float64
                    )
                else:
                    t_tgt_leg = build_legendre_all_orthant_m2m(
                        bas_l.target_basis, bas_c.target_basis
                    )
                    l2l_tgt = np.ascontiguousarray(
                        np.transpose(
                            self._reorder_m2m_to_grid_octants(t_tgt_leg), (0, 2, 1)
                        ),
                        dtype=np.float64,
                    )

            l2 = self.tree.level_list2[lev]
            offs_l = [
                (int(row[0]), int(row[1]), int(row[2])) for row in l2.offsets
            ]
            m2l_dense, m2l_cones = self._build_m2l_ops_for_offsets(
                bas_l, offs_l, box_extent=self.tree.level_extents[lev]
            )
            self._level_ops[lev] = _OrthoLevelOps(
                basis=bas_l,
                m2m_src=m2m_src,
                l2l_tgt=l2l_tgt,
                m2l_dense=m2l_dense,
                m2l_cones=m2l_cones,
            )

    def _basis_at_level(self, lev: int) -> OrthonormalPDEBasis:
        """Return the orthonormal PDE basis for tree level *lev*."""
        if self.pde.is_homogeneous:
            assert self._unit_basis is not None
            return self._unit_basis
        return self._level_ops[lev].basis

    def average_svd_rank(self) -> float | None:
        """Return mean 6-cone SVD rank when ``m2l_compression='svd'``."""
        if self.m2l_compression != "svd":
            return None
        ranks: list[float] = []
        if self.pde.is_homogeneous:
            assert self._unit_m2l_cones is not None
            for cp in self._unit_m2l_cones.values():
                ranks.append(0.5 * (cp.rank_left + cp.rank_right))
        else:
            for op in self._level_ops.values():
                if op.m2l_cones:
                    for cp in op.m2l_cones.values():
                        ranks.append(0.5 * (cp.rank_left + cp.rank_right))
        return float(np.mean(ranks)) if ranks else None

    def evaluate(
        self,
        charges: np.ndarray,
        *,
        exclude_self: bool = True,
        include_near_field: bool = True,
    ) -> NonClassicalFMMResult:
        """Evaluate the 3D potential via Unified Orthonormal-Basis PDE FMM."""
        tree = self.tree
        pde = self.pde
        dc = pde.n_components
        chg = np.ascontiguousarray(charges, dtype=np.float64)
        chg_sorted = chg[tree.perm]
        n_m = self.n_basis
        nlev = tree.nlevels

        # 1. Near-field List-1 (exact same evaluator as KIFMM!)
        t_near0 = time.perf_counter()
        if include_near_field:
            pot_sorted = _evaluate_list1_near_field(
                tree, pde, chg_sorted, exclude_self=exclude_self
            )
        else:
            pot_sorted = (
                np.zeros((tree.n_points, dc), dtype=np.float64)
                if dc > 1
                else np.zeros(tree.n_points, dtype=np.float64)
            )
        near_s = time.perf_counter() - t_near0

        # 2. Far-field Orthonormal PDE FMM: P2M -> M2M -> M2L -> L2L -> L2P
        t_far0 = time.perf_counter()
        mults: dict[int, np.ndarray] = {}

        # P2M at leaf level: M_b = sum_{j in b} B_src((x_j - c_b) / h_leaf) * q_j
        n_leaves = tree.n_leaves
        h_leaf = tree.leaf_extent
        inv_h_leaf = 1.0 / h_leaf
        leaf_centers = tree.level_centers[nlev]
        bas_leaf = self._basis_at_level(nlev)
        starts = tree.leaf_starts
        ends = tree.leaf_ends
        pts_s = tree.points_sorted

        # Vectorized global P2M across all leaf points in one basis evaluation!
        leaf_box_of_pt = np.repeat(
            np.arange(n_leaves, dtype=np.int64), ends - starts
        )
        u_leaf_all = (pts_s - leaf_centers[leaf_box_of_pt]) * inv_h_leaf
        b_src_all = bas_leaf.eval_source(u_leaf_all)
        if dc == 1:
            weighted = b_src_all * chg_sorted[:, None]
        else:
            # b_src_all: (N, 3, n_m), chg_sorted: (N, 3) -> (N, n_m)
            weighted = np.einsum("ncm,nc->nm", b_src_all, chg_sorted)
        # Sum per leaf box via add.reduceat on contiguous sorted buckets
        m_leaf = np.zeros((n_leaves, n_m), dtype=np.float64)
        non_empty = np.flatnonzero(ends > starts)
        if non_empty.size > 0:
            m_leaf[non_empty] = np.add.reduceat(
                weighted, starts[non_empty], axis=0
            )
        mults[nlev] = m_leaf

        # Upward M2M pass (lev = nlev-1 down to 2)
        for lev in range(nlev - 1, 1, -1):
            ns_p = 1 << lev
            ns_c = 1 << (lev + 1)
            n_par = ns_p**3
            m_par = np.zeros((n_par, n_m), dtype=np.float64)
            m_child = mults[lev + 1].reshape(ns_c, ns_c, ns_c, n_m)
            m2m_mats = (
                self._unit_m2m_src
                if pde.is_homogeneous
                else self._level_ops[lev].m2m_src
            )
            assert m2m_mats is not None
            for oct_id in range(8):
                ox = (oct_id >> 2) & 1
                oy = (oct_id >> 1) & 1
                oz = oct_id & 1
                sub_m = m_child[ox::2, oy::2, oz::2, :].reshape(n_par, n_m)
                m_par += sub_m @ m2m_mats[oct_id].T
            mults[lev] = m_par

        # M2L pass across levels 2..nlev
        locals_lvl: dict[int, np.ndarray] = {}
        m2l_flops = 0
        for lev in range(2, nlev + 1):
            n_box = 1 << (3 * lev)
            l2 = tree.level_list2[lev]
            loc_l = np.zeros((n_box, n_m), dtype=np.float64)
            m_lev = mults[lev]
            h_scale = (
                (tree.level_extents[lev] ** pde.homogeneity_power)
                if pde.is_homogeneous
                else 1.0
            )

            if self.m2l_compression == "dense":
                m2l_dict = (
                    self._unit_m2l_dense
                    if pde.is_homogeneous
                    else self._level_ops[lev].m2l_dense
                )
                assert m2l_dict is not None
                for idx_o in range(l2.n_offsets):
                    off_t = (
                        int(l2.offsets[idx_o, 0]),
                        int(l2.offsets[idx_o, 1]),
                        int(l2.offsets[idx_o, 2]),
                    )
                    tgts = l2.pair_tgts[idx_o]
                    srcs = l2.pair_srcs[idx_o]
                    t_mat = m2l_dict[off_t]
                    contrib = (m_lev[srcs] @ t_mat.T) * h_scale
                    np.add.at(loc_l, tgts, contrib)
                    m2l_flops += 2 * int(tgts.size) * n_m * n_m
            else:
                cones_dict = (
                    self._unit_m2l_cones
                    if pde.is_homogeneous
                    else self._level_ops[lev].m2l_cones
                )
                assert cones_dict is not None
                # Group level offsets by cone
                cone_off_indices: dict[int, list[int]] = {}
                for idx_o in range(l2.n_offsets):
                    off_t = (
                        int(l2.offsets[idx_o, 0]),
                        int(l2.offsets[idx_o, 1]),
                        int(l2.offsets[idx_o, 2]),
                    )
                    cone_off_indices.setdefault(_classify_cone_3d(off_t), []).append(
                        idx_o
                    )
                for cid, idx_list in cone_off_indices.items():
                    cp = cones_dict[cid]
                    # Project source multipoles ONCE into cone's low-rank space
                    m_comp = m_lev @ cp.v_mat  # (n_box, r_r)
                    l_comp = np.zeros((n_box, cp.rank_left), dtype=np.float64)
                    m2l_flops += 2 * n_box * n_m * cp.rank_right
                    for idx_o in idx_list:
                        off_t = (
                            int(l2.offsets[idx_o, 0]),
                            int(l2.offsets[idx_o, 1]),
                            int(l2.offsets[idx_o, 2]),
                        )
                        tgts = l2.pair_tgts[idx_o]
                        srcs = l2.pair_srcs[idx_o]
                        c_mat = cp.core_by_offset[off_t]
                        contrib = (m_comp[srcs] @ c_mat.T) * h_scale
                        np.add.at(l_comp, tgts, contrib)
                        m2l_flops += (
                            2 * int(tgts.size) * cp.rank_left * cp.rank_right
                        )
                    loc_l += l_comp @ cp.u_mat.T
                    m2l_flops += 2 * n_box * n_m * cp.rank_left

            locals_lvl[lev] = loc_l

        # Downward L2L pass (lev = 2 up to nlev-1)
        for lev in range(2, nlev):
            ns_p = 1 << lev
            ns_c = 1 << (lev + 1)
            loc_p = locals_lvl[lev]
            loc_c_view = locals_lvl[lev + 1].reshape(ns_c, ns_c, ns_c, n_m)
            l2l_mats = (
                self._unit_l2l_tgt
                if pde.is_homogeneous
                else self._level_ops[lev].l2l_tgt
            )
            assert l2l_mats is not None
            for oct_id in range(8):
                ox = (oct_id >> 2) & 1
                oy = (oct_id >> 1) & 1
                oz = oct_id & 1
                loc_c_view[ox::2, oy::2, oz::2, :] += (
                    loc_p @ l2l_mats[oct_id].T
                ).reshape(ns_p, ns_p, ns_p, n_m)

        # Vectorized global L2P at leaf level
        loc_leaf = locals_lvl[nlev]
        if bas_leaf.target_basis is bas_leaf.source_basis:
            b_tgt_all = b_src_all
        else:
            b_tgt_all = bas_leaf.eval_target(u_leaf_all)
        loc_of_pt = loc_leaf[leaf_box_of_pt]  # (N, n_m)
        if dc == 1:
            pot_sorted += np.sum(b_tgt_all * loc_of_pt, axis=1)
        else:
            pot_sorted += np.einsum("ncm,nm->nc", b_tgt_all, loc_of_pt)

        far_s = time.perf_counter() - t_far0
        pot_orig = np.ascontiguousarray(pot_sorted[tree.inv_perm], dtype=np.float64)
        return NonClassicalFMMResult(
            method=f"orthonormal_pde_{self.m2l_compression}",
            pde_name=pde.name,
            potential=pot_orig,
            setup_s=self.setup_s,
            near_s=near_s,
            far_s=far_s,
            total_s=self.setup_s + near_s + far_s,
            n_basis=self.n_basis,
            m2l_flops=m2l_flops,
            order=self.order,
            n_points=tree.n_points,
            nlevels=tree.nlevels,
            extra={
                "order": self.order,
                "m2l_compression": self.m2l_compression,
                "avg_svd_rank": self.average_svd_rank(),
                "used_b3_orbits": self.used_b3_orbits,
                "used_proxy_shell": self.used_proxy_shell,
                "n_canonical_m2l_builds": self.n_canonical_m2l_builds,
            },
        )
