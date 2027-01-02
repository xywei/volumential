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


@dataclass(frozen=True)
class VertexBlockPreconditioner:
    """Block-diagonal local vertex/edge preconditioner ``M^{-1}`` for 3D BIEs.

    Stores the compressed local cluster inverses ``R_c = (I + K_{cc})^{-1}``
    (sharing array storage across congruent clusters) so right-preconditioning
    ``(I + K_off M^{-1})`` resolves every 3D vertex and edge singularity in
    one local block apply without assembling dense global matrices.
    """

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
        arr = np.asarray(vec)
        dt = np.result_type(self.dtype, arr.dtype)
        v = np.asarray(arr, dtype=dt).ravel()
        out = np.empty_like(v)
        for cid, rl in enumerate(self.r_locs):
            off = self.offsets[cid]
            sl = slice(off, off + rl.shape[0])
            out[sl] = rl @ v[sl]
        return out.reshape(arr.shape) if arr.ndim == 2 else out

    def as_linear_operator(self) -> LinearOperator:
        """Return ``M^{-1}`` wrapped as a SciPy ``LinearOperator``."""
        lo_cls: Any = LinearOperator
        return lo_cls(
            (self.n_total, self.n_total),
            matvec=self.apply,
            dtype=self.dtype,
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
    """Build a block-diagonal 3D local vertex/edge RCIP preconditioner.

    Compresses each unique vertex/edge/smooth cluster in ``domain`` (reusing
    congruent clusters) into its exact local inverse ``R_c = (I + K_{cc})^{-1}``
    and wraps all blocks into a :class:`VertexBlockPreconditioner`.
    """
    dt = _pr._pde_dtype(pde)
    pc_eff = p_shell if p_core is None else p_core
    cache: dict[str, Any] = {}
    comps: list[Any] = []
    for cl in domain.clusters:
        cpc = (
            pc_eff
            if cl.kind == "vertex"
            else (max(p_shell + 3, 9) if cl.kind == "smooth" else p_shell)
        )
        if reuse_congruent_clusters and cl.congruence_key in cache:
            comps.append(cache[cl.congruence_key])
        else:
            comp = _vc._compress_cluster_3d(
                cl,
                p_shell=p_shell,
                n_sub=n_sub,
                edge_cuts=domain.edge_cuts,
                pde=pde,
                param=param,
                use_doubling=use_doubling,
                p_core=cpc,
                l_rhs_exact=l_rhs_exact,
                basis=basis,
                power_band=power_band,
                power_tol=power_tol,
                power_outer_shells=power_outer_shells,
                hardened=hardened,
            )
            comps.append(comp)
            if reuse_congruent_clusters:
                cache[cl.congruence_key] = comp
    offsets: list[int] = []
    cur = 0
    for c in comps:
        offsets.append(cur)
        cur += c.n_per
    return VertexBlockPreconditioner(
        domain_name=domain.name,
        pde=pde,
        param=float(param),
        dtype=dt,
        n_total=cur,
        offsets=tuple(offsets),
        r_locs=tuple(c.r_loc for c in comps),
        outer_quads_per_cluster=tuple(tuple(c.outer_quads) for c in comps),
        n_unique_clusters=len(cache) if reuse_congruent_clusters else len(comps),
        comps=tuple(comps),
    )


def _prepare_matrix_free_quad_data(
    domain: RecursiveVertexDomain3D,
    outer_quads_per_cluster: tuple[tuple[Any, ...], ...],
    pde: str,
    param: float,
    *,
    hardened: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[np.ndarray, slice, np.ndarray]],
    list[tuple[int, int, slice, np.ndarray]],
]:
    """Precompute O(N) quad geometry and O(N) sparse near-field blocks.

    Returns ``(all_pts, all_nrms, all_wts, cluster_ids, near_blocks,
    cluster_quad_meta)`` with zero ``O(N^2)`` global dense matrix storage.
    """
    pts_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    wt_list: list[np.ndarray] = []
    cid_list: list[np.ndarray] = []
    pid_list: list[np.ndarray] = []
    q_records: list[tuple[int, Any, float, float, float, float, Any, slice]] = []
    cur = 0
    for cid, (cl, oqs) in enumerate(
        zip(domain.clusters, outer_quads_per_cluster, strict=True),
    ):
        for fref, ua, ub, va, vb, qo in oqs:
            fo = _vt._resolve_face(cl, fref)
            pos, nrm, wts = _vq._eval_face_quad_nodes(fo, ua, ub, va, vb, qo)
            nq = len(pos)
            pts_list.append(pos)
            nrm_list.append(nrm)
            wt_list.append(wts)
            cid_list.append(np.full(nq, cid, dtype=np.int32))
            pid_list.append(np.full(nq, fo.plane_id, dtype=np.int32))
            q_records.append((cid, fo, ua, ub, va, vb, qo, slice(cur, cur + nq)))
            cur += nq

    all_pts = np.vstack(pts_list)
    all_nrms = np.vstack(nrm_list)
    all_wts = np.concatenate(wt_list)
    all_cids = np.concatenate(cid_list)
    all_pids = np.concatenate(pid_list)

    # Precompute ONLY near/mid sparse correction blocks (O(N) nonzeros total!)
    fth = 1.5
    near_blocks: list[tuple[np.ndarray, slice, np.ndarray]] = []
    same_cluster_masks: list[tuple[int, int, slice, np.ndarray]] = []
    cur_cid = -1
    row_cache: dict[int, np.ndarray] = {}

    for cid, fo, ua, ub, va, vb, qo, csl in q_records:
        # Always record same-cluster non-coplanar rows (even for 1-cluster domains)
        same_non_copl = np.nonzero(
            (all_cids == cid)
            & ((fo.plane_id < 0) | (all_pids != fo.plane_id))
        )[0]
        if len(same_non_copl) > 0:
            same_cluster_masks.append((cid, fo.plane_id, csl, same_non_copl))

        if cid != cur_cid:
            cur_cid = cid
            row_cache.clear()
        if fo.plane_id not in row_cache:
            if fo.plane_id >= 0:
                mask = (all_cids != cid) & (all_pids != fo.plane_id)
            else:
                mask = all_cids != cid
            row_cache[fo.plane_id] = np.nonzero(mask)[0]
        ir = row_cache[fo.plane_id]
        if len(ir) == 0:
            continue

        # Identify targets needing near/mid correction beyond far point rule
        pt_ir = all_pts[ir]
        if fo.flat_geom is not None:
            _, e1, e2, _ = fo.flat_geom
            _, _, dest = _vq._closest_point_flat_quad(
                pt_ir, fo.flat_geom, ua, ub, va, vb,
            )
            d1, d2 = (ub - ua) * e1, (vb - va) * e2
            diam = max(
                float(np.linalg.norm(d1 + d2)),
                float(np.linalg.norm(d1 - d2)),
                1e-14,
            )
        else:
            pc = all_pts[csl]
            pmin, pmax = np.min(pc, axis=0), np.max(pc, axis=0)
            hd = float(np.linalg.norm(0.5 * (pmax - pmin)))
            diam = max(2.0 * hd, 1e-14)
            dest = np.maximum(
                np.linalg.norm(pt_ir - 0.5 * (pmin + pmax)[None, :], axis=-1)
                - hd,
                0.0,
            )

        near_local = np.nonzero(dest <= fth * diam)[0]
        if len(near_local) > 0:
            near_rows = ir[near_local]
            blk_exact = -2.0 * _vq._eval_face_quad_block(
                all_pts[near_rows],
                fo,
                ua,
                ub,
                va,
                vb,
                qo,
                pde,
                param,
                same_quad=False,
                hardened=hardened,
                high_accuracy_close=False,
            )
            # Subtract the far point-quadrature contribution that the global
            # Loopty matvec will add on these rows so the net apply is exact!
            blk_far = _lb.eval_dlp_3d_block_loopty(
                all_pts[near_rows],
                all_pts[csl],
                all_nrms[csl],
                all_wts[csl],
                pde,
                param,
                scale=-2.0,
            )
            if blk_far is None:
                blk_far = (
                    -2.0
                    * _pr.dlp_kernel_3d_split(
                        all_pts[near_rows, None, :],
                        all_pts[None, csl, :],
                        all_nrms[None, csl, :],
                        1.0,
                        pde,
                        param,
                        "full",
                    )
                    * all_wts[None, csl]
                )
            near_blocks.append((near_rows, csl, blk_exact - blk_far))

    return (
        all_pts,
        all_nrms,
        all_wts,
        all_cids,
        near_blocks,
        same_cluster_masks,
    )


def _build_vertex_k_off_operator(
    domain: RecursiveVertexDomain3D,
    outer_quads_per_cluster: tuple[tuple[Any, ...], ...] | list[Any],
    pde: str,
    param: float,
    dtype: Any,
    *,
    hardened: bool = False,
) -> tuple[LinearOperator, np.ndarray, tuple[int, ...]]:
    """Build a matrix-free ``LinearOperator`` for off-cluster ``K_off``."""
    oqs_t = tuple(tuple(q) for q in outer_quads_per_cluster)
    (
        all_pts,
        all_nrms,
        all_wts,
        _all_cids,
        near_blocks,
        same_cluster_masks,
    ) = _prepare_matrix_free_quad_data(
        domain, oqs_t, pde, param, hardened=hardened,
    )
    no = len(all_pts)
    offs: list[int] = []
    cur = 0
    for oqs in oqs_t:
        offs.append(cur)
        cur += sum(_vq._quad_n_dof(q[5]) for q in oqs)

    same_sub_blocks: list[tuple[np.ndarray, slice, np.ndarray]] = []
    for _cid, _pid, csl, rows_sc in same_cluster_masks:
        blk_sc = _lb.eval_dlp_3d_block_loopty(
            all_pts[rows_sc],
            all_pts[csl],
            all_nrms[csl],
            all_wts[csl],
            pde,
            param,
            scale=-2.0,
        )
        if blk_sc is None:
            blk_sc = (
                -2.0
                * _pr.dlp_kernel_3d_split(
                    all_pts[rows_sc, None, :],
                    all_pts[None, csl, :],
                    all_nrms[None, csl, :],
                    1.0,
                    pde,
                    param,
                    "full",
                )
                * all_wts[None, csl]
            )
        same_sub_blocks.append((rows_sc, csl, blk_sc))

    def _apply_k_off(w: np.ndarray) -> np.ndarray:
        """Apply exact matrix-free off-cluster operator ``K_off @ w``."""
        w_arr = np.asarray(w)
        w_1d = w_arr.ravel()
        y = _lb.apply_dlp_3d_matvec_loopty(
            all_pts, all_pts, all_nrms, all_wts, w_1d, pde, param, scale=-2.0,
        )
        if y is None:
            y = np.zeros(no, dtype=np.result_type(dtype, w_1d.dtype))
            chunk = 128
            for st in range(0, no, chunk):
                en = min(st + chunk, no)
                k_ch = (
                    -2.0
                    * _pr.dlp_kernel_3d_split(
                        all_pts[st:en, None, :],
                        all_pts[None, :, :],
                        all_nrms[None, :, :],
                        1.0,
                        pde,
                        param,
                        "full",
                    )
                    * all_wts[None, :]
                )
                y[st:en] = k_ch @ w_1d
        for rows_sc, csl, blk_sc in same_sub_blocks:
            y[rows_sc] -= blk_sc @ w_1d[csl]
        for near_rows, csl, blk_corr in near_blocks:
            y[near_rows] += blk_corr @ w_1d[csl]
        return y.reshape(w_arr.shape) if w_arr.ndim == 2 else y

    lo_cls: Any = LinearOperator
    k_off_op = lo_cls((no, no), matvec=_apply_k_off, dtype=dtype)
    return k_off_op, all_pts, tuple(offs)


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
    """Build a matrix-free 3D vertex/edge BIE ``LinearOperator``.

    Zero global ``N_out x N_out`` dense ``k_circ`` matrix is ever assembled:
    the far cluster-to-cluster operator streams directly through the compiled
    Loopty 3D DLP matvec kernel, while only ``O(N_out)`` sparse near-field
    quadrature corrections are stored.

    Parameters
    ----------
    domain:
        3D recursive vertex/edge domain.
    pde, param:
        PDE name (``"laplace"``, ``"yukawa"``, ``"helmholtz"``) and parameter.
    preconditioner:
        Optional precomputed :class:`VertexBlockPreconditioner`.  If omitted,
        one is built automatically via :func:`build_vertex_block_preconditioner`.
    right_preconditioned:
        When ``True`` (default), returns the right-preconditioned operator
        ``v -> v + K_off (M^{-1} v)`` (converging in ~10--15 iterations).
        When ``False`` and ``include_local_diag=True``, returns the
        unpreconditioned operator ``v -> (M + K_off) v`` where
        ``M = diag(R_c^{-1})`` for direct iteration-count comparison.

    Returns
    -------
    tuple
        ``(linop, preconditioner, all_pts)``.
    """
    if not right_preconditioned and not include_local_diag:
        raise ValueError(
            "right_preconditioned=False requires include_local_diag=True so "
            "the unpreconditioned operator includes local blocks diag(R_c^-1)."
        )
    if preconditioner is not None and (
        preconditioner.domain_name != domain.name
        or preconditioner.pde != pde
        or preconditioner.param != float(param)
    ):
        raise ValueError(
            "Supplied VertexBlockPreconditioner does not match domain, pde, "
            "or param."
        )
    precond = (
        build_vertex_block_preconditioner(
            domain,
            pde=pde,
            param=param,
            p_shell=p_shell,
            p_core=p_core,
            n_sub=n_sub,
            use_doubling=use_doubling,
            reuse_congruent_clusters=reuse_congruent_clusters,
            hardened=hardened,
        )
        if preconditioner is None
        else preconditioner
    )
    dt = precond.dtype
    no = precond.n_total
    k_off_op, all_pts, _offs = _build_vertex_k_off_operator(
        domain,
        precond.outer_quads_per_cluster,
        pde,
        param,
        dt,
        hardened=hardened,
    )

    # Optional local diagonal operators M_c = R_c^{-1} for unpreconditioned mode
    local_ms: tuple[np.ndarray, ...] = ()
    if not right_preconditioned and include_local_diag:
        m_cache: dict[str, np.ndarray] = {}
        ms_list: list[np.ndarray] = []
        for cl, rl in zip(domain.clusters, precond.r_locs, strict=True):
            key = cl.congruence_key
            if key not in m_cache:
                m_cache[key] = np.linalg.inv(rl)
            ms_list.append(m_cache[key])
        local_ms = tuple(ms_list)

    def _matvec(vec: np.ndarray) -> np.ndarray:
        arr = np.asarray(vec)
        v = np.asarray(arr, dtype=np.result_type(dt, arr.dtype)).ravel()
        if right_preconditioned:
            w = precond.apply(v)
            res = v + k_off_op @ w
        else:
            out = np.empty_like(v)
            for cid, m_c in enumerate(local_ms):
                off = precond.offsets[cid]
                sl = slice(off, off + m_c.shape[0])
                out[sl] = m_c @ v[sl]
            res = out + k_off_op @ v
        return res.reshape(arr.shape) if arr.ndim == 2 else res

    lo_cls: Any = LinearOperator
    linop = lo_cls((no, no), matvec=_matvec, dtype=dt)
    return linop, precond, all_pts
