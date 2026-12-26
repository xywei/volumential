# SPDX-License-Identifier: MIT
"""End-to-end 2D/3D Parabolic Directional Cone FMM engine.

Combines:

* :mod:`~volumential.fmm.directional_fmm.envelope_basis` (orthonormal
  shifted-PDE Legendre envelopes with exact :math:`O(p)` / :math:`O(p^2)`
  mode counts),
* :mod:`~volumential.fmm.directional_fmm.cone_tree` (level-dependent parabolic
  cone hierarchy and exact partition-of-unity interaction lists),
* :mod:`~volumential.fmm.directional_fmm.operators` (canonical directional M2L,
  smooth re-modulation M2M/L2L, and ``Iso2Dir``/``Dir2Iso`` crossover), and
* ``volumential.fmm.directional_fmm._native_c`` (verified Loopty Native-C
  AVX-512 OpenMP execution with zero OpenCL dispatch).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential.fmm.directional_fmm._native_c import (
    apply_gather_matvec_native_c,
    apply_gather_matvec_split_native_c,
    apply_m2l_csr_native_c,
    apply_m2l_csr_split_native_c,
    apply_m2l_svd_csr_native_c,
    apply_m2l_svd_csr_split_native_c,
    native_c_available,
)
from volumential.fmm.directional_fmm.cone_tree import (
    ParabolicConeTree,
    build_parabolic_cone_tree,
)
from volumential.fmm.directional_fmm.envelope_basis import (
    eval_isotropic_pde_basis,
    eval_shifted_pde_basis,
)
from volumential.fmm.directional_fmm.operators import (
    DirectionalLevelOperators,
    IsotropicLevelOperators,
    KernelType,
    ParabolicFMMOperators,
    build_parabolic_fmm_operators,
    eval_direct_kernel,
)


DirectionalBackend = Literal["loopty-c", "numpy"]


@dataclass(frozen=True)
class ParabolicDirectionalFMMConfig:
    """Configuration for :class:`ParabolicDirectionalFMMEngine`.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar kernel_type: ``"helmholtz"`` or ``"yukawa"``.
    :ivar wavenumber: Positive wavenumber :math:`k` (Helmholtz) or screening
        parameter :math:`\\kappa` (Yukawa).
    :ivar n_levels: Finest leaf tree level :math:`L_{\\max} \\ge 0`.
    :ivar domain_size: Root bounding-box side length :math:`D`.
    :ivar domain_min: Optional lower domain corner of length ``dim`` (defaults
        to ``(-D/2, ..., -D/2)``).
    :ivar order: Polynomial order :math:`p` for high-frequency directional
        shifted-PDE envelopes (mode count ``2*p + 1`` in 2D, ``(p + 1)**2``
        in 3D).
    :ivar order_iso: Optional polynomial order for low-frequency isotropic
        levels (defaults to ``order + 2``).
    :ivar kh_switch: Threshold :math:`k H_{\\mathrm{switch}}` separating
        isotropic low-frequency levels from directional high-frequency levels.
    :ivar c_par: Parabolic separation constant :math:`c_{\\mathrm{par}}` in
        :math:`r \\ge \\max(2 H_\\ell, c_{\\mathrm{par}} k H_\\ell^2)`.
    :ivar cone_refinement_shift: Non-negative extra cone refinement level
        added to :math:`\\ell_{\\mathrm{hf}}`.
    :ivar m2l_svd_tol: Optional relative SVD tolerance for canonical M2L
        compression (``None`` disables SVD compression).
    :ivar backend: Execution backend: ``"loopty-c"`` (AVX-512 OpenMP Native-C)
        or ``"numpy"`` (reference host NumPy).
    :ivar total_degree: If ``True``, use total-degree :math:`\\le p` directional
        shifted-PDE bases (``(p + 1) * (p + 2) // 2`` modes in 3D, ``p + 1`` in
        2D) instead of tensor-degree bases.
    """

    dim: int
    kernel_type: KernelType = "helmholtz"
    wavenumber: float = 1.0
    n_levels: int = 3
    domain_size: float = 1.0
    domain_min: tuple[float, ...] | None = None
    order: int = 6
    order_iso: int | None = None
    kh_switch: float = math.pi
    c_par: float = 1.0 / math.pi
    cone_refinement_shift: int = 0
    m2l_svd_tol: float | None = None
    backend: DirectionalBackend = "loopty-c"
    total_degree: bool = False


@dataclass(frozen=True)
class _PackedTransferPlan:
    """Precomputed gather-matvec index and operator tables for one level pair."""

    m2m_in_slots: np.ndarray
    m2m_in_ops: np.ndarray
    m2m_op_t: np.ndarray
    m2m_op_re_t: np.ndarray | None
    m2m_op_im_t: np.ndarray | None
    l2l_in_slots: np.ndarray
    l2l_in_ops: np.ndarray
    l2l_op_t: np.ndarray
    l2l_op_re_t: np.ndarray | None
    l2l_op_im_t: np.ndarray | None


@dataclass(frozen=True)
class _PackedM2LPlan:
    """Precomputed transposed M2L operator buffers for one level."""

    op_t: np.ndarray
    op_re_t: np.ndarray | None
    op_im_t: np.ndarray | None
    vh: np.ndarray | None
    vh_re: np.ndarray | None
    vh_im: np.ndarray | None
    u_t: np.ndarray | None
    u_re_t: np.ndarray | None
    u_im_t: np.ndarray | None


def _apply_m2l_csr_numpy(
    src: np.ndarray,
    op_t: np.ndarray,
    tgt_ptr: np.ndarray,
    src_slot: np.ndarray,
    op_id: np.ndarray,
    out: np.ndarray,
) -> None:
    """Reference NumPy CSR M2L implementation."""
    out.fill(0)
    n_tgt = out.shape[0]
    for t in range(n_tgt):
        p0 = int(tgt_ptr[t])
        p1 = int(tgt_ptr[t + 1])
        if p0 == p1:
            continue
        s_idx = src_slot[p0:p1]
        o_idx = op_id[p0:p1]
        # sum_j src[s_j, :] @ op_t[o_j, :, :]
        out[t] = np.einsum("jn,jnm->m", src[s_idx], op_t[o_idx])


def _apply_m2l_svd_csr_numpy(
    src: np.ndarray,
    vh: np.ndarray,
    u_t: np.ndarray,
    tgt_ptr: np.ndarray,
    src_slot: np.ndarray,
    op_id: np.ndarray,
    out: np.ndarray,
) -> None:
    """Reference NumPy SVD-compressed CSR M2L implementation."""
    out.fill(0)
    n_tgt = out.shape[0]
    for t in range(n_tgt):
        p0 = int(tgt_ptr[t])
        p1 = int(tgt_ptr[t + 1])
        if p0 == p1:
            continue
        s_idx = src_slot[p0:p1]
        o_idx = op_id[p0:p1]
        tmp = np.einsum("jn,jkn->jk", src[s_idx], vh[o_idx])
        out[t] = np.einsum("jk,jkm->m", tmp, u_t[o_idx])


def _apply_gather_matvec_numpy(
    src: np.ndarray,
    op_t: np.ndarray,
    in_slots: np.ndarray,
    in_ops: np.ndarray,
    out: np.ndarray,
    *,
    accumulate: bool = False,
) -> None:
    """Reference NumPy fixed-fanin gather-matvec implementation."""
    if not accumulate:
        out.fill(0)
    if out.shape[0] == 0 or in_slots.shape[1] == 0:
        return
    # Process fanin j cleanly via batched einsum
    for j in range(in_slots.shape[1]):
        s_idx = in_slots[:, j]
        o_idx = in_ops[:, j]
        out += np.einsum("tn,tnm->tm", src[s_idx], op_t[o_idx])


class ParabolicDirectionalFMMEngine:
    """High-frequency Parabolic Directional Cone FMM evaluator (2D & 3D).

    Precomputes the
    :class:`~volumential.fmm.directional_fmm.cone_tree.ParabolicConeTree`,
    orthonormal shifted-PDE Legendre bases, canonical M2L/M2M/L2L/crossover
    operators, and packed gather/CSR execution plans once during initialization,
    then evaluates arbitrary point-source distributions in :math:`O(N \\log N)`
    work.

    :arg config: :class:`ParabolicDirectionalFMMConfig` instance.
    """

    def __init__(self, config: ParabolicDirectionalFMMConfig) -> None:
        self.config = config
        if config.backend not in ("loopty-c", "numpy"):
            raise ValueError(
                f"backend must be 'loopty-c' or 'numpy', got {config.backend!r}"
            )
        if config.backend == "loopty-c" and not native_c_available():
            raise RuntimeError(
                "backend='loopty-c' requested but no working C99 compiler was found"
            )
        self.backend: DirectionalBackend = config.backend

        t0 = time.perf_counter()
        self.tree: ParabolicConeTree = build_parabolic_cone_tree(
            config.dim,
            config.n_levels,
            domain_size=config.domain_size,
            domain_min=config.domain_min,
            wavenumber=config.wavenumber,
            kh_switch=config.kh_switch,
            c_par=config.c_par,
            cone_refinement_shift=config.cone_refinement_shift,
        )
        t1 = time.perf_counter()
        self.operators: ParabolicFMMOperators = build_parabolic_fmm_operators(
            self.tree,
            kernel_type=config.kernel_type,
            order=config.order,
            order_iso=config.order_iso,
            m2l_svd_tol=config.m2l_svd_tol,
            total_degree=config.total_degree,
        )
        t2 = time.perf_counter()
        self._m2l_plans: tuple[_PackedM2LPlan | None, ...] = self._build_m2l_plans()
        self._transfer_plans: tuple[_PackedTransferPlan | None, ...] = (
            self._build_transfer_plans()
        )
        t3 = time.perf_counter()
        self.setup_timings: dict[str, float] = {
            "tree_s": t1 - t0,
            "operators_s": t2 - t1,
            "pack_plans_s": t3 - t2,
            "total_setup_s": t3 - t0,
        }

    def _build_m2l_plans(self) -> tuple[_PackedM2LPlan | None, ...]:
        """Precompute transposed canonical M2L buffers for unit-stride AVX-512."""
        plans: list[_PackedM2LPlan | None] = []
        is_c = np.issubdtype(self.operators.dtype, np.complexfloating)
        for lop in self.operators.level_ops:
            if lop is None:
                plans.append(None)
                continue
            op_t = np.ascontiguousarray(lop.m2l_mats.transpose(0, 2, 1))
            op_re_t = (
                np.ascontiguousarray(np.real(op_t), dtype=np.float64)
                if is_c
                else None
            )
            op_im_t = (
                np.ascontiguousarray(np.imag(op_t), dtype=np.float64)
                if is_c
                else None
            )
            if lop.m2l_svd is not None:
                vh = np.ascontiguousarray(lop.m2l_svd.vh)
                u_t = np.ascontiguousarray(lop.m2l_svd.u_scaled.transpose(0, 2, 1))
                vh_re = (
                    np.ascontiguousarray(np.real(vh), dtype=np.float64)
                    if is_c
                    else None
                )
                vh_im = (
                    np.ascontiguousarray(np.imag(vh), dtype=np.float64)
                    if is_c
                    else None
                )
                u_re_t = (
                    np.ascontiguousarray(np.real(u_t), dtype=np.float64)
                    if is_c
                    else None
                )
                u_im_t = (
                    np.ascontiguousarray(np.imag(u_t), dtype=np.float64)
                    if is_c
                    else None
                )
            else:
                vh = vh_re = vh_im = u_t = u_re_t = u_im_t = None
            plans.append(
                _PackedM2LPlan(
                    op_t=op_t,
                    op_re_t=op_re_t,
                    op_im_t=op_im_t,
                    vh=vh,
                    vh_re=vh_re,
                    vh_im=vh_im,
                    u_t=u_t,
                    u_re_t=u_re_t,
                    u_im_t=u_im_t,
                )
            )
        return tuple(plans)

    def _build_transfer_plans(self) -> tuple[_PackedTransferPlan | None, ...]:
        """Precompute unified gather-matvec index tables for active level pairs."""
        tree = self.tree
        ops = self.operators
        n_ch = 1 << tree.dim
        plans: list[_PackedTransferPlan | None] = []

        for lp, tr in enumerate(ops.transfers):
            if tr is None:
                plans.append(None)
                continue
            lc = lp + 1
            n_p = tree.n_boxes_at_level(lp)
            n_c = tree.n_boxes_at_level(lc)
            children = tree.children_of_boxes(lp)  # (n_p, n_ch)
            parents = tree.parent_boxes(lc)  # (n_c,)
            octants = tree.child_octants(lc)  # (n_c,)

            if tr.kind == "iso_to_iso":
                m2m_slots = children.astype(np.int32)
                m2m_ops = np.broadcast_to(
                    np.arange(n_ch, dtype=np.int32)[None, :], (n_p, n_ch)
                ).copy()
                m2m_op_t = np.ascontiguousarray(
                    tr.m2m_mats.astype(ops.dtype, copy=False).transpose(0, 2, 1)
                )

                l2l_slots = parents[:, None].astype(np.int32)
                l2l_ops = octants[:, None].astype(np.int32)
                l2l_op_t = np.ascontiguousarray(
                    tr.l2l_mats.astype(ops.dtype, copy=False).transpose(0, 2, 1)
                )

            elif tr.kind == "iso_to_dir":
                op_p = ops.level_ops[lp]
                op_c_iso = ops.level_ops[lc]
                assert isinstance(op_p, DirectionalLevelOperators)
                assert op_c_iso is not None
                c_p = op_p.cone_spec.n_cones
                r_p = op_p.basis.n_modes
                r_c = op_c_iso.basis.n_modes

                # M2M (Iso2Dir): parent slot ps = p*c_p + cp gathers n_ch children
                p_idx = np.repeat(np.arange(n_p, dtype=np.int32), c_p)
                cp_idx = np.tile(np.arange(c_p, dtype=np.int32), n_p)
                m2m_slots = children[p_idx].astype(np.int32)  # (n_p * c_p, n_ch)
                m2m_ops = (
                    np.arange(n_ch, dtype=np.int32)[None, :] * c_p + cp_idx[:, None]
                ).astype(np.int32)
                m2m_op_t = np.ascontiguousarray(
                    tr.m2m_mats.reshape(n_ch * c_p, r_p, r_c).transpose(0, 2, 1)
                )

                # L2L (Dir2Iso): isotropic child c gathers all c_p parent cones
                cp_row = np.arange(c_p, dtype=np.int32)[None, :]
                l2l_slots = (parents[:, None] * c_p + cp_row).astype(np.int32)
                l2l_ops = (octants[:, None] * c_p + cp_row).astype(np.int32)
                l2l_op_t = np.ascontiguousarray(
                    tr.l2l_mats.reshape(n_ch * c_p, r_c, r_p).transpose(0, 2, 1)
                )

            else:
                # dir_to_dir
                op_p = ops.level_ops[lp]
                op_c = ops.level_ops[lc]
                assert isinstance(op_p, DirectionalLevelOperators)
                assert isinstance(op_c, DirectionalLevelOperators)
                assert tr.parent_cone_to_child_cone is not None
                assert tr.pair_to_canon_op is not None
                c_p = op_p.cone_spec.n_cones
                c_c = op_c.cone_spec.n_cones
                coarsen = tr.parent_cone_to_child_cone
                pair_op = tr.pair_to_canon_op  # (n_ch, c_p)

                # M2M: parent slot ps = p*c_p + cp gathers children in coarsen[cp]
                p_idx = np.repeat(np.arange(n_p, dtype=np.int32), c_p)
                cp_idx = np.tile(np.arange(c_p, dtype=np.int32), n_p)
                cc_of_ps = coarsen[cp_idx]
                m2m_slots = (children[p_idx] * c_c + cc_of_ps[:, None]).astype(
                    np.int32
                )
                # pair_op[oc, cp] -> shape (n_p * c_p, n_ch)
                m2m_ops = np.ascontiguousarray(pair_op[:, cp_idx].T, dtype=np.int32)
                m2m_op_t = np.ascontiguousarray(tr.m2m_mats.transpose(0, 2, 1))

                # L2L: child slot cs = c*c_c + cc gathers fan = c_p // c_c cones
                fan = c_p // c_c
                pcones_of_cc = np.empty((c_c, fan), dtype=np.int32)
                for cc in range(c_c):
                    matches = np.flatnonzero(coarsen == cc)
                    if len(matches) != fan:
                        raise RuntimeError(
                            f"Cone coarsening mismatch at level {lp}: "
                            f"expected {fan} parent cones for child cone {cc}, "
                            f"got {len(matches)}"
                        )
                    pcones_of_cc[cc] = matches

                c_idx = np.repeat(np.arange(n_c, dtype=np.int32), c_c)
                cc_idx = np.tile(np.arange(c_c, dtype=np.int32), n_c)
                p_of_cs = parents[c_idx]
                oc_of_cs = octants[c_idx]
                cp_mat = pcones_of_cc[cc_idx]  # (n_c * c_c, fan)
                l2l_slots = (p_of_cs[:, None] * c_p + cp_mat).astype(np.int32)
                l2l_ops = pair_op[oc_of_cs[:, None], cp_mat].astype(np.int32)
                l2l_op_t = np.ascontiguousarray(tr.l2l_mats.transpose(0, 2, 1))

            is_c = np.issubdtype(ops.dtype, np.complexfloating)
            plans.append(
                _PackedTransferPlan(
                    m2m_in_slots=np.ascontiguousarray(m2m_slots),
                    m2m_in_ops=np.ascontiguousarray(m2m_ops),
                    m2m_op_t=m2m_op_t,
                    m2m_op_re_t=(
                        np.ascontiguousarray(np.real(m2m_op_t), dtype=np.float64)
                        if is_c
                        else None
                    ),
                    m2m_op_im_t=(
                        np.ascontiguousarray(np.imag(m2m_op_t), dtype=np.float64)
                        if is_c
                        else None
                    ),
                    l2l_in_slots=np.ascontiguousarray(l2l_slots),
                    l2l_in_ops=np.ascontiguousarray(l2l_ops),
                    l2l_op_t=l2l_op_t,
                    l2l_op_re_t=(
                        np.ascontiguousarray(np.real(l2l_op_t), dtype=np.float64)
                        if is_c
                        else None
                    ),
                    l2l_op_im_t=(
                        np.ascontiguousarray(np.imag(l2l_op_t), dtype=np.float64)
                        if is_c
                        else None
                    ),
                )
            )
        return tuple(plans)

    def _p2m_leaf(
        self,
        sources: np.ndarray,
        charges: np.ndarray,
        src_leaf: np.ndarray,
    ) -> np.ndarray:
        """Form leaf multipole expansions at ``L_max``."""
        ell = self.tree.n_levels
        n_leaves = self.tree.n_boxes_at_level(ell)
        centers = self.tree.box_centers(ell)
        rel = sources - centers[src_leaf]  # (n_src, dim)
        lop = self.operators.level_ops[ell]
        dtype = self.operators.dtype

        if isinstance(lop, IsotropicLevelOperators):
            r_m = lop.basis.n_modes
            phi = eval_isotropic_pde_basis(lop.basis, rel / lop.box_size)
            weighted = phi * charges[:, None]
            mult = np.zeros((n_leaves, r_m), dtype=dtype)
            np.add.at(mult, src_leaf, weighted)
            return mult

        assert isinstance(lop, DirectionalLevelOperators)
        r_m = lop.basis.n_modes
        spec = lop.cone_spec
        n_cones = spec.n_cones
        a_param = self.operators.a_param
        mult = np.zeros((n_leaves * n_cones, r_m), dtype=dtype)
        for c in range(n_cones):
            u_hat = spec.axes[c]
            r_mat = spec.frames[c]
            xi = (rel @ r_mat) / lop.h_eff
            phi_s = eval_shifted_pde_basis(lop.basis, xi, role="src")
            phase = np.exp(-a_param * (rel @ u_hat))
            weighted = phi_s * (charges * phase)[:, None]
            slots = src_leaf * n_cones + c
            np.add.at(mult, slots, weighted)
        return mult

    def _l2p_leaf(
        self,
        targets: np.ndarray,
        tgt_leaf: np.ndarray,
        leaf_locals: np.ndarray,
    ) -> np.ndarray:
        """Evaluate leaf local expansions at target coordinates."""
        ell = self.tree.n_levels
        centers = self.tree.box_centers(ell)
        rel = targets - centers[tgt_leaf]
        lop = self.operators.level_ops[ell]
        dtype = self.operators.dtype
        out = np.zeros(targets.shape[0], dtype=dtype)

        if isinstance(lop, IsotropicLevelOperators):
            phi = eval_isotropic_pde_basis(lop.basis, rel / lop.box_size)
            out[:] = np.einsum("pm,pm->p", phi, leaf_locals[tgt_leaf])
            return out

        assert isinstance(lop, DirectionalLevelOperators)
        spec = lop.cone_spec
        n_cones = spec.n_cones
        a_param = self.operators.a_param
        for c in range(n_cones):
            u_hat = spec.axes[c]
            r_mat = spec.frames[c]
            xi = (rel @ r_mat) / lop.h_eff
            phi_t = eval_shifted_pde_basis(lop.basis, xi, role="loc")
            phase = np.exp(a_param * (rel @ u_hat))
            slots = tgt_leaf * n_cones + c
            out += phase * np.einsum("pm,pm->p", phi_t, leaf_locals[slots])
        return out

    def _eval_list1(
        self,
        sources: np.ndarray,
        charges: np.ndarray,
        src_leaf: np.ndarray,
        targets: np.ndarray,
        tgt_leaf: np.ndarray,
    ) -> np.ndarray:
        """Evaluate direct leaf-level List-1 near-field interactions."""
        n_leaves = self.tree.n_boxes_at_level(self.tree.n_levels)
        dtype = self.operators.dtype
        dim = self.tree.dim
        ktype = self.operators.kernel_type
        k_val = self.operators.wavenumber

        # Bucket sources and targets by leaf box
        s_ord = np.argsort(src_leaf, kind="mergesort")
        s_sorted = sources[s_ord]
        q_sorted = charges[s_ord]
        s_cnt = np.bincount(src_leaf, minlength=n_leaves)
        s_ptr = np.zeros(n_leaves + 1, dtype=np.int32)
        np.cumsum(s_cnt, out=s_ptr[1:])

        t_ord = np.argsort(tgt_leaf, kind="mergesort")
        t_sorted = targets[t_ord]
        t_cnt = np.bincount(tgt_leaf, minlength=n_leaves)
        t_ptr = np.zeros(n_leaves + 1, dtype=np.int32)
        np.cumsum(t_cnt, out=t_ptr[1:])

        u_sorted = np.zeros(targets.shape[0], dtype=dtype)
        l1_ptr = self.tree.list1_tgt_ptr
        l1_src = self.tree.list1_src_box

        for tb in range(n_leaves):
            tp0, tp1 = int(t_ptr[tb]), int(t_ptr[tb + 1])
            if tp0 == tp1:
                continue
            p0, p1 = int(l1_ptr[tb]), int(l1_ptr[tb + 1])
            if p0 == p1:
                continue
            nbrs = l1_src[p0:p1]
            # Gather non-empty neighbor sources
            s_slices = []
            q_slices = []
            for sb in nbrs:
                sp0, sp1 = int(s_ptr[int(sb)]), int(s_ptr[int(sb) + 1])
                if sp0 < sp1:
                    s_slices.append(s_sorted[sp0:sp1])
                    q_slices.append(q_sorted[sp0:sp1])
            if not s_slices:
                continue
            s_cat = np.concatenate(s_slices, axis=0)
            q_cat = np.concatenate(q_slices, axis=0)
            t_pts = t_sorted[tp0:tp1]
            n_t = t_pts.shape[0]
            n_s = s_cat.shape[0]
            # Block target and source slices so clustered leaves never OOM.
            blk_t = 256
            blk_s = 2048
            for t0 in range(0, n_t, blk_t):
                t1 = min(t0 + blk_t, n_t)
                t_blk = t_pts[t0:t1]
                acc = np.zeros(t1 - t0, dtype=dtype)
                for s0 in range(0, n_s, blk_s):
                    s1 = min(s0 + blk_s, n_s)
                    diff = t_blk[:, None, :] - s_cat[None, s0:s1, :]
                    dist = np.linalg.norm(diff, axis=-1)
                    g_mat = eval_direct_kernel(
                        dim, ktype, k_val, dist, zero_self=True
                    )
                    acc += g_mat @ q_cat[s0:s1]
                u_sorted[tp0 + t0 : tp0 + t1] = acc

        out = np.empty_like(u_sorted)
        out[t_ord] = u_sorted
        return out

    def evaluate(
        self,
        sources: np.ndarray,
        charges: np.ndarray,
        targets: np.ndarray | None = None,
        *,
        include_list1: bool = True,
        return_timings: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, float]]:
        """Evaluate the Helmholtz or Yukawa potential at *targets*.

        :arg sources: Source coordinates of shape ``(n_src, dim)`` inside the domain.
        :arg charges: Source strengths of shape ``(n_src,)``.
        :arg targets: Optional target coordinates ``(n_tgt, dim)``
            (defaults to *sources*).
        :arg include_list1: If ``True``, include direct List-1 interactions.
        :arg return_timings: If ``True``, return ``(potentials, stage_timings)``.
        :returns: Potential array ``(n_tgt,)`` (or ``(potentials, timings)``).
        """
        src = np.asarray(sources, dtype=np.float64)
        tgt = src if targets is None else np.asarray(targets, dtype=np.float64)
        dtype = self.operators.dtype
        is_c = np.issubdtype(dtype, np.complexfloating)
        if src.ndim != 2 or src.shape[1] != self.tree.dim:
            raise ValueError(
                f"sources must have shape (n_src, {self.tree.dim}), got {src.shape}"
            )
        if tgt.ndim != 2 or tgt.shape[1] != self.tree.dim:
            raise ValueError(
                f"targets must have shape (n_tgt, {self.tree.dim}), got {tgt.shape}"
            )

        # Preserve complex charges when operators are real (e.g., Yukawa):
        # evaluate real and imaginary charge components linearly.
        if not is_c and np.iscomplexobj(charges):
            q_arr = np.asarray(charges, dtype=np.complex128)
            q_re = np.ascontiguousarray(np.real(q_arr), dtype=np.float64)
            q_im = np.ascontiguousarray(np.imag(q_arr), dtype=np.float64)
            if return_timings:
                res_re = self.evaluate(
                    src,
                    q_re,
                    targets=targets,
                    include_list1=include_list1,
                    return_timings=True,
                )
                res_im = self.evaluate(
                    src,
                    q_im,
                    targets=targets,
                    include_list1=include_list1,
                    return_timings=True,
                )
                assert isinstance(res_re, tuple) and isinstance(res_im, tuple)
                pot_re, tim_re = res_re
                pot_im, tim_im = res_im
                merged = {k: tim_re[k] + tim_im[k] for k in tim_re}
                return pot_re + 1j * pot_im, merged
            pot_re = self.evaluate(
                src, q_re, targets=targets, include_list1=include_list1
            )
            pot_im = self.evaluate(
                src, q_im, targets=targets, include_list1=include_list1
            )
            assert isinstance(pot_re, np.ndarray) and isinstance(pot_im, np.ndarray)
            return pot_re + 1j * pot_im

        q = np.asarray(charges, dtype=dtype)
        use_c = self.backend == "loopty-c"
        n_levels = self.tree.n_levels
        min_active = self.operators.min_active_level

        t_start = time.perf_counter()
        src_leaf = self.tree.assign_points_to_leaves(src)
        tgt_leaf = (
            src_leaf if targets is None else self.tree.assign_points_to_leaves(tgt)
        )

        # Bypass directional/isotropic expansions when every M2L list is empty
        # (direct-only trees), avoiding unnecessary phase scaling on zero locals.
        has_m2l = any(lst.n_pairs > 0 for lst in self.tree.level_lists)
        if not has_m2l:
            t0 = time.perf_counter()
            pot = (
                self._eval_list1(src, q, src_leaf, tgt, tgt_leaf)
                if include_list1
                else np.zeros(tgt.shape[0], dtype=dtype)
            )
            t_list1 = time.perf_counter() - t0
            t_total = time.perf_counter() - t_start
            if return_timings:
                timings = {
                    "p2m_s": 0.0,
                    "m2m_s": 0.0,
                    "m2l_s": 0.0,
                    "l2l_s": 0.0,
                    "l2p_s": 0.0,
                    "list1_s": t_list1,
                    "far_field_s": 0.0,
                    "total_s": t_total,
                }
                return pot, timings
            return pot

        # 1. P2M at leaf level
        t0 = time.perf_counter()
        leaf_mult = self._p2m_leaf(src, q, src_leaf)
        t_p2m = time.perf_counter() - t0

        if use_c and is_c:
            # Zero-copy pre-split Re/Im Native-C execution across M2M -> M2L -> L2L!
            mult_re: list[np.ndarray] = [
                np.empty(0, dtype=np.float64) for _ in range(n_levels + 1)
            ]
            mult_im: list[np.ndarray] = [
                np.empty(0, dtype=np.float64) for _ in range(n_levels + 1)
            ]
            mult_re[n_levels] = np.ascontiguousarray(
                np.real(leaf_mult), dtype=np.float64
            )
            mult_im[n_levels] = np.ascontiguousarray(
                np.imag(leaf_mult), dtype=np.float64
            )

            t0 = time.perf_counter()
            for lp in range(n_levels - 1, min_active - 1, -1):
                plan = self._transfer_plans[lp]
                lop_p = self.operators.level_ops[lp]
                assert plan is not None and lop_p is not None
                assert plan.m2m_op_re_t is not None and plan.m2m_op_im_t is not None
                lst_p = self.tree.level_lists[lp]
                shape_p = (lst_p.n_boxes * lst_p.n_cones, lop_p.basis.n_modes)
                out_re = np.empty(shape_p, dtype=np.float64)
                out_im = np.empty(shape_p, dtype=np.float64)
                apply_gather_matvec_split_native_c(
                    mult_re[lp + 1],
                    mult_im[lp + 1],
                    plan.m2m_op_re_t,
                    plan.m2m_op_im_t,
                    plan.m2m_in_slots,
                    plan.m2m_in_ops,
                    out_re,
                    out_im,
                    accumulate=False,
                )
                mult_re[lp] = out_re
                mult_im[lp] = out_im
            t_m2m = time.perf_counter() - t0

            t0 = time.perf_counter()
            loc_re: list[np.ndarray] = [
                np.empty(0, dtype=np.float64) for _ in range(n_levels + 1)
            ]
            loc_im: list[np.ndarray] = [
                np.empty(0, dtype=np.float64) for _ in range(n_levels + 1)
            ]
            for ell in range(min_active, n_levels + 1):
                lst = self.tree.level_lists[ell]
                lop = self.operators.level_ops[ell]
                m2l_plan = self._m2l_plans[ell]
                assert lop is not None and m2l_plan is not None
                shape_l = (lst.n_boxes * lst.n_cones, lop.basis.n_modes)
                lr = np.zeros(shape_l, dtype=np.float64)
                li = np.zeros(shape_l, dtype=np.float64)
                if lst.n_pairs > 0:
                    if (
                        m2l_plan.vh_re is not None
                        and m2l_plan.vh_im is not None
                        and m2l_plan.u_re_t is not None
                        and m2l_plan.u_im_t is not None
                    ):
                        apply_m2l_svd_csr_split_native_c(
                            mult_re[ell],
                            mult_im[ell],
                            m2l_plan.vh_re,
                            m2l_plan.vh_im,
                            m2l_plan.u_re_t,
                            m2l_plan.u_im_t,
                            lst.tgt_ptr,
                            lst.src_slot,
                            lst.op_id,
                            lr,
                            li,
                        )
                    else:
                        assert (
                            m2l_plan.op_re_t is not None
                            and m2l_plan.op_im_t is not None
                        )
                        apply_m2l_csr_split_native_c(
                            mult_re[ell],
                            mult_im[ell],
                            m2l_plan.op_re_t,
                            m2l_plan.op_im_t,
                            lst.tgt_ptr,
                            lst.src_slot,
                            lst.op_id,
                            lr,
                            li,
                        )
                loc_re[ell] = lr
                loc_im[ell] = li
            t_m2l = time.perf_counter() - t0

            t0 = time.perf_counter()
            for lp in range(min_active, n_levels):
                plan = self._transfer_plans[lp]
                assert plan is not None
                assert plan.l2l_op_re_t is not None and plan.l2l_op_im_t is not None
                apply_gather_matvec_split_native_c(
                    loc_re[lp],
                    loc_im[lp],
                    plan.l2l_op_re_t,
                    plan.l2l_op_im_t,
                    plan.l2l_in_slots,
                    plan.l2l_in_ops,
                    loc_re[lp + 1],
                    loc_im[lp + 1],
                    accumulate=True,
                )
            t_l2l = time.perf_counter() - t0

            leaf_locals = loc_re[n_levels] + 1j * loc_im[n_levels]
        else:
            multipoles: list[np.ndarray] = [
                np.empty(0, dtype=dtype) for _ in range(n_levels + 1)
            ]
            multipoles[n_levels] = leaf_mult

            # 2. Upward M2M pass (including Iso2Dir crossover at L_switch)
            t0 = time.perf_counter()
            for lp in range(n_levels - 1, min_active - 1, -1):
                plan = self._transfer_plans[lp]
                lop_p = self.operators.level_ops[lp]
                assert plan is not None and lop_p is not None
                lst_p = self.tree.level_lists[lp]
                out_m = np.zeros(
                    (lst_p.n_boxes * lst_p.n_cones, lop_p.basis.n_modes),
                    dtype=dtype,
                )
                if use_c:
                    apply_gather_matvec_native_c(
                        multipoles[lp + 1],
                        plan.m2m_op_t,
                        plan.m2m_in_slots,
                        plan.m2m_in_ops,
                        out_m,
                        accumulate=False,
                    )
                else:
                    _apply_gather_matvec_numpy(
                        multipoles[lp + 1],
                        plan.m2m_op_t,
                        plan.m2m_in_slots,
                        plan.m2m_in_ops,
                        out_m,
                        accumulate=False,
                    )
                multipoles[lp] = out_m
            t_m2m = time.perf_counter() - t0

            # 3. M2L pass across active levels (directional + isotropic)
            t0 = time.perf_counter()
            locals_by_level: list[np.ndarray] = [
                np.empty(0, dtype=dtype) for _ in range(n_levels + 1)
            ]
            for ell in range(min_active, n_levels + 1):
                lst = self.tree.level_lists[ell]
                lop = self.operators.level_ops[ell]
                m2l_plan = self._m2l_plans[ell]
                assert lop is not None and m2l_plan is not None
                loc_arr = np.zeros(
                    (lst.n_boxes * lst.n_cones, lop.basis.n_modes), dtype=dtype
                )
                if lst.n_pairs > 0:
                    if m2l_plan.vh is not None and m2l_plan.u_t is not None:
                        if use_c:
                            apply_m2l_svd_csr_native_c(
                                multipoles[ell],
                                m2l_plan.vh,
                                m2l_plan.u_t,
                                lst.tgt_ptr,
                                lst.src_slot,
                                lst.op_id,
                                loc_arr,
                            )
                        else:
                            _apply_m2l_svd_csr_numpy(
                                multipoles[ell],
                                m2l_plan.vh,
                                m2l_plan.u_t,
                                lst.tgt_ptr,
                                lst.src_slot,
                                lst.op_id,
                                loc_arr,
                            )
                    elif use_c:
                        apply_m2l_csr_native_c(
                            multipoles[ell],
                            m2l_plan.op_t,
                            lst.tgt_ptr,
                            lst.src_slot,
                            lst.op_id,
                            loc_arr,
                        )
                    else:
                        _apply_m2l_csr_numpy(
                            multipoles[ell],
                            m2l_plan.op_t,
                            lst.tgt_ptr,
                            lst.src_slot,
                            lst.op_id,
                            loc_arr,
                        )
                locals_by_level[ell] = loc_arr
            t_m2l = time.perf_counter() - t0

            # 4. Downward L2L pass (including Dir2Iso crossover at L_switch)
            t0 = time.perf_counter()
            for lp in range(min_active, n_levels):
                plan = self._transfer_plans[lp]
                assert plan is not None
                if use_c:
                    apply_gather_matvec_native_c(
                        locals_by_level[lp],
                        plan.l2l_op_t,
                        plan.l2l_in_slots,
                        plan.l2l_in_ops,
                        locals_by_level[lp + 1],
                        accumulate=True,
                    )
                else:
                    _apply_gather_matvec_numpy(
                        locals_by_level[lp],
                        plan.l2l_op_t,
                        plan.l2l_in_slots,
                        plan.l2l_in_ops,
                        locals_by_level[lp + 1],
                        accumulate=True,
                    )
            t_l2l = time.perf_counter() - t0
            leaf_locals = locals_by_level[n_levels]

        # 5. L2P at leaf level
        t0 = time.perf_counter()
        pot = self._l2p_leaf(tgt, tgt_leaf, leaf_locals)
        t_l2p = time.perf_counter() - t0

        # 6. List-1 near field
        t0 = time.perf_counter()
        if include_list1:
            pot = pot + self._eval_list1(src, q, src_leaf, tgt, tgt_leaf)
        t_list1 = time.perf_counter() - t0

        t_total = time.perf_counter() - t_start
        if return_timings:
            timings = {
                "p2m_s": t_p2m,
                "m2m_s": t_m2m,
                "m2l_s": t_m2l,
                "l2l_s": t_l2l,
                "l2p_s": t_l2p,
                "list1_s": t_list1,
                "far_field_s": t_p2m + t_m2m + t_m2l + t_l2l + t_l2p,
                "total_s": t_total,
            }
            return pot, timings
        return pot

    def diagnostics(self) -> dict[str, Any]:
        """Return a structured summary of tree regimes, cones, and compression."""
        dim = self.tree.dim
        levels: list[dict[str, Any]] = []
        total_m2l_pairs = 0
        for ell in range(self.tree.n_levels + 1):
            lst = self.tree.level_lists[ell]
            lop = self.operators.level_ops[ell]
            h_ell = self.tree.level_box_sizes[ell]
            if lop is not None:
                n_modes = lop.basis.n_modes
                uncomp_cheb = (lop.basis.order + 1) ** dim
                comp_ratio = float(uncomp_cheb / n_modes)
                svd_rk = lop.m2l_svd.mean_rank if lop.m2l_svd is not None else None
            else:
                p_ref = (
                    self.operators.order_dir
                    if lst.is_high_freq
                    else self.operators.order_iso
                )
                if lst.is_high_freq and self.config.total_degree:
                    n_modes = (
                        (p_ref + 1)
                        if dim == 2
                        else ((p_ref + 1) * (p_ref + 2) // 2)
                    )
                else:
                    n_modes = (2 * p_ref + 1) if dim == 2 else (p_ref + 1) ** 2
                uncomp_cheb = (p_ref + 1) ** dim
                comp_ratio = float(uncomp_cheb / n_modes)
                svd_rk = None
            total_m2l_pairs += lst.n_pairs
            levels.append(
                {
                    "level": ell,
                    "active": lop is not None,
                    "box_size": h_ell,
                    "kH": self.tree.wavenumber * h_ell,
                    "regime": "directional" if lst.is_high_freq else "isotropic",
                    "n_boxes": lst.n_boxes,
                    "n_cones": lst.n_cones,
                    "n_modes": n_modes,
                    "uncompressed_cheb_modes": uncomp_cheb,
                    "mode_compression_ratio": comp_ratio,
                    "n_m2l_pairs": lst.n_pairs,
                    "n_canon_ops": lst.n_canon_ops,
                    "svd_mean_rank": svd_rk,
                }
            )
        return {
            "dim": dim,
            "kernel_type": self.config.kernel_type,
            "wavenumber": self.config.wavenumber,
            "domain_size": self.config.domain_size,
            "domain_wavelengths": (
                self.config.wavenumber * self.config.domain_size / (2.0 * math.pi)
            ),
            "n_levels": self.tree.n_levels,
            "switch_level": self.tree.switch_level,
            "backend": self.backend,
            "total_m2l_pairs": total_m2l_pairs,
            "total_list1_pairs": len(self.tree.list1_src_box),
            "levels": levels,
            "setup_timings": dict(self.setup_timings),
        }
