# SPDX-License-Identifier: MIT
"""Block-diagonal 3D vertex/edge preconditioner and matrix-free BIE operator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator

from . import (
    _loopty_bundle as _lb,
    _vertex_compress as _vc,
    _vertex_quad as _vq,
    _vertex_two_stage as _vt,
    primitives as _pr,
)
from .vertex_domains import RecursiveVertexDomain3D


def _apply_block_diag(
    blocks: tuple[np.ndarray, ...] | list[np.ndarray],
    offsets: tuple[int, ...] | list[int],
    vec: np.ndarray,
    base_dtype: Any,
) -> np.ndarray:
    """Apply block-diagonal matrix to 1D ``(n,)`` or 2D ``(n, k)`` array."""
    v = np.asarray(vec, dtype=np.result_type(base_dtype, np.asarray(vec).dtype))
    out = np.empty_like(v)
    for blk, off in zip(blocks, offsets, strict=True):
        sl = slice(off, off + blk.shape[0])
        out[sl] = blk @ v[sl]
    return out

@dataclass(frozen=True)
class VertexBlockPreconditioner:
    """Block-diagonal local vertex/edge preconditioner ``M^{-1}`` for 3D BIEs."""

    domain_name: str
    pde: str
    param: float
    dtype: Any
    n_total: int
    offsets: tuple[int, ...]
    r_locs: tuple[np.ndarray, ...]
    outer_quads_per_cluster: tuple[tuple[Any, ...], ...]
    n_unique_clusters: int
    comps: tuple[Any, ...]

    def apply(self, vec: np.ndarray) -> np.ndarray:
        """Apply block-diagonal local inverse ``M^{-1} vec`` across clusters."""
        return _apply_block_diag(self.r_locs, self.offsets, vec, self.dtype)

    def as_linear_operator(self) -> LinearOperator:
        """Return ``M^{-1}`` wrapped as a SciPy ``LinearOperator``."""
        lo_cls: Any = LinearOperator
        return lo_cls(
            (self.n_total, self.n_total),
            matvec=self.apply, matmat=self.apply, dtype=self.dtype,
        )

def build_vertex_block_preconditioner(
    domain: RecursiveVertexDomain3D,
    pde: str = "laplace",
    param: float = 0.0,
    *,
    p_shell: int = 4,
    p_core: int | None = None,
    n_sub: int = 12,
    use_doubling: bool = True,
    reuse_congruent_clusters: bool = True,
    l_rhs_exact: int = 0,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.25, 25.0),
    power_tol: float = 1e-6,
    power_outer_shells: int = 2,
    hardened: bool = False,
) -> VertexBlockPreconditioner:
    """Build a block-diagonal 3D local vertex/edge RCIP preconditioner."""
    dt, pc_eff = _pr._pde_dtype(pde), (p_shell if p_core is None else p_core)
    comps, _, n_uniq = _vc._compress_clusters_cached(
        domain.clusters, p_shell, pc_eff, reuse_congruent_clusters,
        lambda _, cl, cpc: _vc._compress_cluster_3d(
            cl, p_shell=p_shell, n_sub=n_sub, edge_cuts=domain.edge_cuts,
            pde=pde, param=param, use_doubling=use_doubling, p_core=cpc,
            l_rhs_exact=l_rhs_exact, basis=basis, power_band=power_band,
            power_tol=power_tol, power_outer_shells=power_outer_shells,
            hardened=hardened,
        ),
    )
    sizes = [c.n_per for c in comps]
    offs = tuple(np.cumsum([0, *sizes[:-1]]).tolist()) if sizes else ()
    return VertexBlockPreconditioner(
        domain.name, pde, float(param), dt, sum(sizes), offs,
        tuple(c.r_loc for c in comps),
        tuple(tuple(c.outer_quads) for c in comps), n_uniq, tuple(comps),
    )

def _build_vertex_k_off_operator(
    domain: RecursiveVertexDomain3D,
    outer_quads_per_cluster: tuple[tuple[Any, ...], ...] | list[Any],
    pde: str, param: float, dtype: Any, *, hardened: bool = False,
) -> tuple[LinearOperator, np.ndarray, tuple[int, ...]]:
    """Build a matrix-free ``LinearOperator`` for off-cluster ``K_off``."""
    pts_l, nrm_l, wt_l, cid_l, pid_l, q_recs, offs, cur = (
        [], [], [], [], [], [], [], 0,
    )
    for cid, (cl, oqs) in enumerate(
        zip(domain.clusters, outer_quads_per_cluster, strict=True),
    ):
        offs.append(cur)
        for fref, ua, ub, va, vb, qo in oqs:
            fo = _vt._resolve_face(cl, fref)
            pos, nrm, wts = _vq._eval_face_quad_nodes(fo, ua, ub, va, vb, qo)
            nq = len(pos)
            pts_l.append(pos)
            nrm_l.append(nrm)
            wt_l.append(wts)
            cid_l.append(np.full(nq, cid, np.int32))
            pid_l.append(np.full(nq, fo.plane_id, np.int32))
            q_recs.append((cid, fo, ua, ub, va, vb, qo, slice(cur, cur + nq)))
            cur += nq
    all_pts, all_nrms = np.vstack(pts_l), np.vstack(nrm_l)
    all_wts = np.concatenate(wt_l)
    all_cids, all_pids = np.concatenate(cid_l), np.concatenate(pid_l)
    near_blocks: list[tuple[np.ndarray, slice, np.ndarray]] = []
    same_sub_blocks: list[tuple[np.ndarray, slice, np.ndarray]] = []
    row_cache: dict[tuple[int, int], np.ndarray] = {}
    for cid, fo, ua, ub, va, vb, qo, csl in q_recs:
        key = (cid, fo.plane_id)
        if key not in row_cache:
            mask = (
                (all_cids != cid) & (all_pids != fo.plane_id)
                if fo.plane_id >= 0 else (all_cids != cid)
            )
            row_cache[key] = np.nonzero(mask)[0]
        if len(ir := row_cache[key]) > 0:
            _, _, dest, diam = _vq._quad_dist_and_diam(
                all_pts[ir], fo, ua, ub, va, vb, pc=all_pts[csl],
            )
            if len(nl := np.nonzero(dest <= 1.5 * diam)[0]) > 0:
                nr = ir[nl]
                blk_ex = -2.0 * _vq._eval_face_quad_block(
                    all_pts[nr], fo, ua, ub, va, vb, qo, pde, param,
                    same_quad=False, hardened=hardened, high_accuracy_close=False,
                )
                blk_far = _vq._eval_dlp_3d_weighted(
                    all_pts[nr], all_pts[csl], all_nrms[csl], all_wts[csl],
                    pde, param, scale=-2.0,
                )
                near_blocks.append((nr, csl, blk_ex - blk_far))
        same_nc = np.nonzero(
            (all_cids == cid) & ((fo.plane_id < 0) | (all_pids != fo.plane_id)),
        )[0]
        if len(same_nc) > 0:
            blk_sc = _vq._eval_dlp_3d_weighted(
                all_pts[same_nc], all_pts[csl], all_nrms[csl], all_wts[csl],
                pde, param, scale=-2.0,
            )
            same_sub_blocks.append((same_nc, csl, blk_sc))

    no = len(all_pts)

    def _apply_k_off(w: np.ndarray) -> np.ndarray:
        y = _lb.apply_dlp_3d_matvec_loopty(
            all_pts, all_pts, all_nrms, all_wts, w, pde, param, scale=-2.0,
        )
        if y is None:
            y = np.zeros_like(w, dtype=np.result_type(dtype, w.dtype))
            for st in range(0, no, 128):
                en = min(st + 128, no)
                y[st:en] = (
                    -2.0 * _pr.dlp_kernel_3d_split(
                        all_pts[st:en, None], all_pts[None], all_nrms[None],
                        1.0, pde, param, "full",
                    ) * all_wts[None]
                ) @ w
        for rows_sc, csl, blk_sc in same_sub_blocks:
            y[rows_sc] -= blk_sc @ w[csl]
        for near_rows, csl, blk_corr in near_blocks:
            y[near_rows] += blk_corr @ w[csl]
        return y

    lo_cls: Any = LinearOperator
    op = lo_cls((no, no), matvec=_apply_k_off, matmat=_apply_k_off, dtype=dtype)
    return op, all_pts, tuple(offs)

def build_vertex_bie_linear_operator(
    domain: RecursiveVertexDomain3D,
    pde: str = "laplace",
    param: float = 0.0,
    *,
    preconditioner: VertexBlockPreconditioner | None = None,
    p_shell: int = 4,
    p_core: int | None = None,
    n_sub: int = 12,
    use_doubling: bool = True,
    reuse_congruent_clusters: bool = True,
    hardened: bool = False,
    right_preconditioned: bool = True,
    include_local_diag: bool = False,
) -> tuple[LinearOperator, VertexBlockPreconditioner, np.ndarray]:
    """Build a matrix-free 3D vertex/edge BIE ``LinearOperator``."""
    precond = (
        build_vertex_block_preconditioner(
            domain, pde=pde, param=param, p_shell=p_shell, p_core=p_core,
            n_sub=n_sub, use_doubling=use_doubling,
            reuse_congruent_clusters=reuse_congruent_clusters, hardened=hardened,
        )
        if preconditioner is None else preconditioner
    )
    if (
        precond.domain_name != domain.name
        or precond.pde != pde
        or precond.param != float(param)
        or len(precond.r_locs) != len(domain.clusters)
    ):
        raise ValueError("Supplied preconditioner does not match domain/PDE/param")
    dt, no = precond.dtype, precond.n_total
    k_off_op, all_pts, _ = _build_vertex_k_off_operator(
        domain, precond.outer_quads_per_cluster, pde, param, dt, hardened=hardened,
    )
    local_ms: tuple[np.ndarray, ...] = ()
    if not right_preconditioned and include_local_diag:
        m_cache: dict[str, np.ndarray] = {}
        local_ms = tuple(
            m_cache.setdefault(cl.congruence_key, np.linalg.inv(rl))
            for cl, rl in zip(domain.clusters, precond.r_locs, strict=True)
        )

    def _matvec(vec: np.ndarray) -> np.ndarray:
        v = np.asarray(vec, dtype=np.result_type(dt, np.asarray(vec).dtype))
        if right_preconditioned:
            return v + k_off_op @ precond.apply(v)
        if include_local_diag:
            return _apply_block_diag(local_ms, precond.offsets, v, dt) + k_off_op @ v
        return v + k_off_op @ v

    lo_cls: Any = LinearOperator
    return (
        lo_cls((no, no), matvec=_matvec, matmat=_matvec, dtype=dt),
        precond, all_pts,
    )
