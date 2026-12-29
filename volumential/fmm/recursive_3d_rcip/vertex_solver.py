# SPDX-License-Identifier: MIT
"""3D vertex-domain recursive RCIP solver, scaling benchmark, and sparsity audit."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.linalg import lu_solve
from scipy.sparse.linalg import LinearOperator, gmres

from volumential.fmm.recursive_3d_rcip._vertex_compress import (
    _Cluster3DCompression,
    _compress_cluster_3d,
)
from volumential.fmm.recursive_3d_rcip._vertex_quad import (
    _cluster_at_origin,
    _cluster_shell_quads,
    _eval_face_quad_block,
    _eval_face_quad_nodes,
)
from volumential.fmm.recursive_3d_rcip.primitives import free_space_green_3d
from volumential.fmm.recursive_3d_rcip.redheffer import (
    RedhefferScattering,
    redheffer_apply,
    redheffer_star,
)
from volumential.fmm.recursive_3d_rcip.vertex_domains import (
    RecursiveRCIP3DVertexResult,
    RecursiveVertexDomain3D,
    VertexCluster3D,
    make_recursive_cube_domain,
)


def solve_3d_vertex_recursive_rcip(
    domain: RecursiveVertexDomain3D,
    pde: str = "laplace",
    param: float = 0.0,
    p_shell: int = 6,
    p_core: int | None = None,
    n_sub: int = 16,
    use_doubling: bool = True,
    reuse_congruent_clusters: bool = True,
    near_vertex_target: np.ndarray | None = None,
    rtol: float = 1e-13,
    *,
    l_rhs_exact: int = 4,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.25, 25.0),
    power_tol: float = 1e-6,
    power_outer_shells: int = 2,
) -> RecursiveRCIP3DVertexResult:
    """Solve a 3D vertex/edge Dirichlet BIE via true level-by-level recursive RCIP.

    Compresses every local vertex/edge cluster shell-by-shell over ``n_sub``
    dyadic levels in :math:`O(n_{\\mathrm{sub}})` (or
    :math:`O(\\log n_{\\mathrm{sub}})` via Redheffer star-product doubling on
    flat Laplace and deep Yukawa/Helmholtz sub-levels), or with opt-in
    ``basis="power_band"`` using a transverse power-band core on 3D edge
    clusters and a radial power-band core wrapped in ``power_outer_shells``
    L-shells on 3D vertex clusters.

    Parameters:
        domain: :class:`RecursiveVertexDomain3D` (cube, skewed tetrahedron,
            Fichera, or ball octant).
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        p_shell: Gauss-Legendre order per recursive L-shell sub-quad.
        p_core: Optional Gauss-Legendre order on the inner core quads ``C_k``
            (defaults to ``p_shell`` so the two-level prolongation/restriction
            identity ``PW @ P = I`` holds to machine precision).
        n_sub: Number of dyadic recursive refinement levels (``>= 2``).
        use_doubling: Enable exact Redheffer binary squaring on deep
            scale-invariant levels.
        reuse_congruent_clusters: Reuse local recursive compression across
            isometric vertex/edge clusters.
        near_vertex_target: Optional override for the close-to-vertex target.
        rtol: GMRES relative tolerance.
        l_rhs_exact: Number of top dyadic vertex levels using exact multilevel
            boundary-data Schur RHS compression before smooth coarse
            prolongation (default ``4``).
        basis: Local terminal cluster basis: ``"dyadic_rcip"`` (default,
            recommended for 3D vertices) or ``"power_band"`` (opt-in
            transverse/radial fixed-band-of-powers terminal block).
        power_band: Radial power range ``(beta_min, beta_max)`` for 3D vertex
            power-band cores (default ``(0.25, 25.0)``, covering convex cube,
            skewed tetrahedra, and re-entrant Fichera exponents).
        power_tol: Truncation tolerance for ``basis="power_band"`` (default
            ``1e-6``).
        power_outer_shells: Number of outer dyadic shells wrapped around the
            terminal power-band block (default ``2``).

    Returns:
        :class:`RecursiveRCIP3DVertexResult` with accuracy, compression, and
        timing data.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    pc_eff = p_shell if p_core is None else p_core
    t0 = time.perf_counter()

    cache: dict[str, _Cluster3DCompression] = {}
    comps: list[_Cluster3DCompression] = []
    for cl in domain.clusters:
        if cl.kind == "vertex":
            cl_pc = pc_eff
        elif cl.kind == "smooth":
            cl_pc = max(p_shell + 3, 9)
        else:
            cl_pc = p_shell
        if reuse_congruent_clusters and cl.congruence_key in cache:
            comps.append(cache[cl.congruence_key])
        else:
            comp = _compress_cluster_3d(
                cl,
                p_shell=p_shell,
                n_sub=n_sub,
                edge_cuts=domain.edge_cuts,
                pde=pde,
                param=param,
                use_doubling=use_doubling,
                p_core=cl_pc,
                l_rhs_exact=l_rhs_exact,
                basis=basis,
                power_band=power_band,
                power_tol=power_tol,
                power_outer_shells=power_outer_shells,
            )
            comps.append(comp)
            if reuse_congruent_clusters:
                cache[cl.congruence_key] = comp
    local_setup_time = time.perf_counter() - t0

    # Enumerate outer buffered-shell nodes across all clusters
    n_clusters = len(domain.clusters)
    offsets: list[int] = []
    cluster_pts: list[np.ndarray] = []
    quad_offsets: list[int] = []
    quad_sizes: list[int] = []
    quad_planes: list[int] = []
    quad_cluster_id: list[int] = []
    cur_off = 0
    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        offsets.append(cur_off)
        pts_list: list[np.ndarray] = []
        for fi, ua, ub, va, vb, qo in comp.outer_quads:
            pts_list.append(
                _eval_face_quad_nodes(cl.faces[fi], ua, ub, va, vb, qo)[0]
            )
            quad_offsets.append(cur_off)
            quad_sizes.append(qo * qo)
            quad_planes.append(cl.faces[fi].plane_id)
            quad_cluster_id.append(cid)
            cur_off += qo * qo
        cluster_pts.append(np.vstack(pts_list))
    n_outer_shell = cur_off
    n_coarse = sum(cp.p_coarse * cp.p_coarse for cp in domain.coarse_patches)
    n_fine = sum(c.n_fine_cluster for c in comps)

    # Assemble off-cluster complementary coupling K_circ
    all_pts = np.vstack(cluster_pts)
    n_quads_tot = len(quad_planes)
    k_circ = np.zeros((n_outer_shell, n_outer_shell), dtype=dtype)

    for cj, (cl_s, comp_s) in enumerate(zip(domain.clusters, comps, strict=True)):
        col_cur = offsets[cj]
        for fs, ua, ub, va, vb, qo_s in comp_s.outer_quads:
            face_s = cl_s.faces[fs]
            n_col = qo_s * qo_s
            col_sl = slice(col_cur, col_cur + n_col)
            col_cur += n_col
            active_q = [
                qi
                for qi in range(n_quads_tot)
                if quad_cluster_id[qi] != cj
                and not (face_s.plane_id >= 0 and quad_planes[qi] == face_s.plane_id)
            ]
            if not active_q:
                continue
            idx_rows = np.concatenate(
                [
                    np.arange(quad_offsets[qi], quad_offsets[qi] + quad_sizes[qi])
                    for qi in active_q
                ]
            )
            blk = _eval_face_quad_block(
                all_pts[idx_rows],
                face_s,
                ua,
                ub,
                va,
                vb,
                qo_s,
                pde,
                param,
                same_quad=False,
            )
            k_circ[idx_rows, col_sl] = -2.0 * blk

    setup_time = time.perf_counter() - t0

    def _matvec(v: np.ndarray) -> np.ndarray:
        v_r = np.empty_like(v)
        for cid, comp in enumerate(comps):
            sl = slice(offsets[cid], offsets[cid] + comp.n_per)
            v_r[sl] = comp.r_loc @ v[sl]
        return v + k_circ @ v_r

    linop_cls: Any = LinearOperator
    linop = linop_cls(
        (n_outer_shell, n_outer_shell), matvec=_matvec, dtype=dtype
    )
    rhs = -2.0 * free_space_green_3d(
        all_pts, domain.exterior_source, pde=pde, param=param
    ).astype(dtype, copy=False)

    def _eval_g_cluster(
        cl_ref: VertexCluster3D,
        qs_ref: Sequence[tuple[int, float, float, float, float, int]],
    ) -> np.ndarray:
        pts_q = np.vstack(
            [
                _eval_face_quad_nodes(
                    cl_ref.faces[fi], ua, ub, va, vb, qo
                )[0]
                for fi, ua, ub, va, vb, qo in qs_ref
            ]
        )
        return (
            -2.0
            * free_space_green_3d(
                pts_q, domain.exterior_source, pde=pde, param=param
            )
        ).astype(dtype, copy=False)

    sig0_outer: list[np.ndarray] = []
    unforced_stacks: list[list[tuple[np.ndarray, np.ndarray]] | None] = []
    g_bases: list[np.ndarray | None] = []
    any_exact_rhs = False
    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        sl_c = slice(offsets[cid], offsets[cid] + comp.n_per)
        if not comp.rhs_schur_levels:
            sig0_outer.append(comp.r_loc @ rhs[sl_c])
            unforced_stacks.append(None)
            g_bases.append(None)
            continue
        assert comp.r_rhs_base is not None and comp.pw_step is not None
        any_exact_rhs = True
        n_f_c = len(cl.faces)
        r_b = float(comp.r_rhs_rad)
        q_cb_b = _cluster_shell_quads(
            cl.kind,
            n_f_c,
            0.0,
            0.5 * r_b,
            "core",
            domain.edge_cuts,
            comp.p_shell,
            comp.p_core,
        ) + _cluster_shell_quads(
            cl.kind,
            n_f_c,
            0.5 * r_b,
            r_b,
            "shell",
            domain.edge_cuts,
            comp.p_shell,
            comp.p_core,
        )
        g_b = _eval_g_cluster(cl, q_cb_b)
        sig_in_0 = comp.r_rhs_base @ g_b
        l_use_c = len(comp.rhs_schur_levels)
        unforced_c: list[tuple[np.ndarray, np.ndarray]] = [
            (np.empty(0), np.empty(0))
        ] * l_use_c
        for k_r in range(l_use_c - 1, -1, -1):
            _r_k, r_in_a_k, b_k, _a_k, s_lu_k, r_in_s, r_out_s = (
                comp.rhs_schur_levels[k_r]
            )
            q_ok = _cluster_shell_quads(
                cl.kind,
                n_f_c,
                r_in_s,
                r_out_s,
                "shell",
                domain.edge_cuts,
                comp.p_shell,
                comp.p_core,
            )
            g_ok = _eval_g_cluster(cl, q_ok)
            sig_ok = lu_solve(s_lu_k, g_ok - b_k @ sig_in_0)
            sig_c_parent = comp.pw_step @ (sig_in_0 - r_in_a_k @ sig_ok)
            unforced_c[k_r] = (sig_c_parent, sig_ok)
            sig_in_0 = np.concatenate([sig_c_parent, sig_ok])
        sig0_outer.append(sig_in_0)
        unforced_stacks.append(unforced_c)
        g_bases.append(g_b)

    t1 = time.perf_counter()
    iters = [0]

    def _cb(_: float) -> None:
        iters[0] += 1

    if any_exact_rhs:
        sig0_all = np.concatenate(sig0_outer)
        rhs_corr = -(k_circ @ sig0_all)
        if float(np.linalg.norm(rhs_corr)) == 0.0:
            tilde_corr = np.zeros(n_outer_shell, dtype=dtype)
            info = 0
        else:
            tilde_corr, info = gmres(
                linop,
                rhs_corr,
                rtol=rtol,
                atol=0.0,
                restart=min(60, n_outer_shell),
                callback=_cb,
                callback_type="pr_norm",
            )
        if info != 0:
            raise RuntimeError(
                f"3D recursive vertex RCIP GMRES failed on {domain.name} "
                f"(info={info})"
            )
        tilde = rhs + tilde_corr
        sig_outer = [
            sig0_outer[cid]
            + comp.r_loc @ tilde_corr[offsets[cid] : offsets[cid] + comp.n_per]
            for cid, comp in enumerate(comps)
        ]
    else:
        tilde, info = gmres(
            linop,
            rhs,
            rtol=rtol,
            atol=0.0,
            restart=min(60, n_outer_shell),
            callback=_cb,
            callback_type="pr_norm",
        )
        if info != 0:
            raise RuntimeError(
                f"3D recursive vertex RCIP GMRES failed on {domain.name} "
                f"(info={info})"
            )
        tilde_corr = tilde - rhs
        sig_outer = [
            comp.r_loc @ tilde[offsets[cid] : offsets[cid] + comp.n_per]
            for cid, comp in enumerate(comps)
        ]
    solve_time = time.perf_counter() - t1

    x_near = (
        domain.near_vertex_target
        if near_vertex_target is None
        else np.asarray(near_vertex_target, dtype=float)
    )
    targets = np.vstack([domain.interior_target, x_near])
    v_idx = domain.near_vertex_cluster_idx
    near_dist = float(np.linalg.norm(x_near - domain.clusters[v_idx].anchor))

    u_num = np.zeros(2, dtype=dtype)
    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        if cid != v_idx:
            sig_c = sig_outer[cid]
            off_s = 0
            for fs, ua, ub, va, vb, qo in comp.outer_quads:
                n_q = qo * qo
                blk = _eval_face_quad_block(
                    targets,
                    cl.faces[fs],
                    ua,
                    ub,
                    va,
                    vb,
                    qo,
                    pde,
                    param,
                    nq_hi=28,
                )
                u_num += blk @ sig_c[off_s : off_s + n_q]
                off_s += n_q

    # Exact consistent downward reconstruction on target vertex cluster v_idx
    cl_v = domain.clusters[v_idx]
    comp_v = comps[v_idx]
    targets_v = targets
    if comp_v.pb_vertex_expand is not None:
        cl_o = _cluster_at_origin(cl_v)
        if cl_o is not cl_v:
            targets_v = targets - cl_v.anchor
            cl_v = cl_o
    n_f_v = len(cl_v.faces)
    sl_v = slice(offsets[v_idx], offsets[v_idx] + comp_v.n_per)

    def _accumulate_shell(
        qs: Sequence[tuple[int, float, float, float, float, int]],
        sig_s: np.ndarray,
    ) -> None:
        off_s = 0
        for fs, ua, ub, va, vb, qo in qs:
            n_q = qo * qo
            blk = _eval_face_quad_block(
                targets_v,
                cl_v.faces[fs],
                ua,
                ub,
                va,
                vb,
                qo,
                pde,
                param,
                nq_hi=32,
            )
            u_num[:] += blk @ sig_s[off_s : off_s + n_q]
            off_s += n_q

    unforced_v = unforced_stacks[v_idx]
    g_base_v = g_bases[v_idx]
    l_rhs_v = len(comp_v.rhs_schur_levels) if unforced_v is not None else 0
    n_rec_v = len(comp_v.recon_steps)

    if l_rhs_v > 0:
        assert unforced_v is not None and g_base_v is not None
        t_extra = tilde_corr[sl_v].copy()
        for k_r in range(l_rhs_v):
            r_k, _r_in_a_k, _b_k, a_k, _s_lu_k, r_in_s, r_out_s = (
                comp_v.rhs_schur_levels[k_r]
            )
            _sig_c_0, sig_o_0 = unforced_v[k_r]
            sig_o = sig_o_0 + (r_k @ t_extra)[comp_v.n_c :]
            _accumulate_shell(
                _cluster_shell_quads(
                    cl_v.kind,
                    n_f_v,
                    r_in_s,
                    r_out_s,
                    "shell",
                    domain.edge_cuts,
                    comp_v.p_shell,
                    comp_v.p_core,
                ),
                sig_o,
            )
            t_extra = comp_v.p_step @ t_extra[: comp_v.n_c] - a_k @ sig_o
        t_cur = g_base_v + t_extra
    else:
        t_cur = tilde[sl_v].copy()

    if l_rhs_v < n_rec_v:
        for x2, a_k, r_in, r_out in reversed(
            comp_v.recon_steps[: n_rec_v - l_rhs_v]
        ):
            sig_o = x2 @ t_cur
            _accumulate_shell(
                _cluster_shell_quads(
                    cl_v.kind,
                    n_f_v,
                    r_in,
                    r_out,
                    "shell",
                    domain.edge_cuts,
                    comp_v.p_shell,
                    comp_v.p_core,
                ),
                sig_o,
            )
            t_cur = comp_v.p_step @ t_cur[: comp_v.n_c] - a_k @ sig_o

    deep_done_v = max(0, l_rhs_v - n_rec_v)
    deep_rem_v = max(0, comp_v.n_deep - deep_done_v)
    if comp_v.n_deep > 0:
        assert comp_v.a_lap is not None

        def _get_r_v(m_lvl: int) -> np.ndarray:
            if m_lvl == 0:
                return comp_v.r_base
            q_acc: RedhefferScattering | None = None
            kk = m_lvl
            bb = 0
            while kk > 0:
                if kk & 1:
                    q_acc = (
                        comp_v.q_pows[bb]
                        if q_acc is None
                        else redheffer_star(q_acc, comp_v.q_pows[bb])
                    )
                kk >>= 1
                bb += 1
            assert q_acc is not None
            return redheffer_apply(q_acc, comp_v.r_base)

        rad = 0.25 * (2.0 ** (-max(n_rec_v, l_rhs_v)))
        for step_i in range(deep_rem_v):
            m_rem = deep_rem_v - step_i
            r_use = _get_r_v(m_rem)
            sig_o = (r_use @ t_cur)[comp_v.n_c :]
            _accumulate_shell(
                _cluster_shell_quads(
                    cl_v.kind,
                    n_f_v,
                    2.0 * rad,
                    4.0 * rad,
                    "shell",
                    domain.edge_cuts,
                    comp_v.p_shell,
                    comp_v.p_core,
                ),
                sig_o,
            )
            t_cur = comp_v.p_step @ t_cur[: comp_v.n_c] - comp_v.a_lap @ sig_o
            rad *= 0.5
        sig_base = comp_v.r_base @ t_cur
        _accumulate_shell(
            _cluster_shell_quads(
                cl_v.kind,
                n_f_v,
                2.0 * rad,
                4.0 * rad,
                "shell",
                domain.edge_cuts,
                comp_v.p_shell,
                comp_v.p_core,
            ),
            sig_base[comp_v.n_c :],
        )
        _accumulate_shell(
            _cluster_shell_quads(
                cl_v.kind,
                n_f_v,
                0.0,
                2.0 * rad,
                "core",
                domain.edge_cuts,
                comp_v.p_shell,
                comp_v.p_core,
            ),
            sig_base[: comp_v.n_c],
        )
    elif comp_v.pb_vertex_expand is not None:
        (
            lu_star_v,
            p_full_v,
            n_in_v,
            n_in_f_v,
            fine_q_1f_v,
            e_q_v,
            q_o_v,
        ) = comp_v.pb_vertex_expand
        sol_pb_v = lu_solve(lu_star_v, p_full_v @ t_cur)
        _accumulate_shell(q_o_v, sol_pb_v[n_in_v:])
        for fs in range(n_f_v):
            y_face = sol_pb_v[fs * n_in_f_v : (fs + 1) * n_in_f_v]
            for (ua, ub, va, vb, qo), e_q in zip(
                fine_q_1f_v, e_q_v, strict=True
            ):
                sig_q = e_q @ y_face
                blk = _eval_face_quad_block(
                    targets_v,
                    cl_v.faces[fs],
                    ua,
                    ub,
                    va,
                    vb,
                    qo,
                    pde,
                    param,
                    nq_hi=32,
                )
                u_num[:] += blk @ sig_q
    else:
        h0 = 2.0 ** (-n_sub)
        sig_base = np.linalg.solve(comp_v.m_base, t_cur)
        _accumulate_shell(
            _cluster_shell_quads(
                cl_v.kind,
                n_f_v,
                h0,
                2.0 * h0,
                "shell",
                domain.edge_cuts,
                comp_v.p_shell,
                comp_v.p_core,
            ),
            sig_base[comp_v.n_c :],
        )
        _accumulate_shell(
            _cluster_shell_quads(
                cl_v.kind,
                n_f_v,
                0.0,
                h0,
                "core",
                domain.edge_cuts,
                comp_v.p_shell,
                comp_v.p_core,
            ),
            sig_base[: comp_v.n_c],
        )

    u_ex = free_space_green_3d(
        targets, domain.exterior_source, pde=pde, param=param
    )
    comp_ratio = float(n_fine) / float(n_coarse)
    return RecursiveRCIP3DVertexResult(
        geometry=domain.name,
        pde=pde,
        param=float(param),
        p_shell=p_shell,
        n_sub=n_sub,
        n_coarse=n_coarse,
        n_outer_shell=n_outer_shell,
        n_fine=n_fine,
        compression_ratio=comp_ratio,
        flops_reduction=comp_ratio * comp_ratio,
        n_unique_clusters_compressed=(
            len(cache) if reuse_congruent_clusters else n_clusters
        ),
        n_doubled_levels=max(c.n_doubled for c in comps),
        gmres_iters=iters[0],
        local_setup_time_s=local_setup_time,
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=float(abs(u_num[0] - u_ex[0]) / abs(u_ex[0])),
        err_near_vertex=float(abs(u_num[1] - u_ex[1]) / abs(u_ex[1])),
        near_vertex_distance=near_dist,
    )


def measure_3d_vertex_setup_scaling(
    n_sub_values: Sequence[int] = (4, 8, 16, 24),
    p_shell: int = 5,
    pde: str = "laplace",
    param: float = 0.0,
    use_doubling: bool = False,
) -> list[dict[str, float]]:
    """Measure local recursive 3D cube-vertex setup time vs refinement depth.

    Demonstrates strictly linear :math:`O(n_{\\mathrm{sub}})` scaling for
    level-by-level Schur recursion (and :math:`O(\\log n_{\\mathrm{sub}})` when
    ``use_doubling=True``), in contrast to :math:`O(n_{\\mathrm{sub}}^3)`
    single-shot global inversion.

    Parameters:
        n_sub_values: Sequence of dyadic refinement depths to benchmark.
        p_shell: Gauss-Legendre order per shell sub-quad.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: PDE parameter.
        use_doubling: Whether to enable Redheffer binary doubling.

    Returns:
        List of dictionaries with ``n_sub``, ``n_fine_cluster``, ``time_s``,
        and ``n_doubled``.
    """
    dom = make_recursive_cube_domain()
    cluster = dom.clusters[0]
    rows: list[dict[str, float]] = []
    for ns in n_sub_values:
        t0 = time.perf_counter()
        comp = _compress_cluster_3d(
            cluster,
            p_shell=p_shell,
            n_sub=int(ns),
            edge_cuts=(0.0, 0.2, 1.0),
            pde=pde,
            param=param,
            use_doubling=use_doubling,
        )
        dt = time.perf_counter() - t0
        rows.append(
            {
                "n_sub": float(ns),
                "n_fine_cluster": float(comp.n_fine_cluster),
                "time_s": dt,
                "n_doubled": float(comp.n_doubled),
            }
        )
    return rows


def compute_localized_window_sparsity(
    domain: RecursiveVertexDomain3D,
    p_shell: int = 6,
    p_core: int | None = None,
) -> dict[str, float]:
    """Measure exact localized-RCIP and Gaussian-window sparsity on a 3D domain.

    Computes both:

    - ``rcip_block_nnz_fraction``: exact fill fraction of the localized
      block-diagonal RCIP correction operator ``R - I`` over the coarse system.
    - ``window_support_nnz_fraction``: exact fraction of coarse DOF pairs
      within physical window support ``||x_i - x_j|| <= 2 * window_rho``.

    Parameters:
        domain: :class:`RecursiveVertexDomain3D` specification.
        p_shell: Gauss-Legendre order per cluster outer shell sub-quad.
        p_core: Optional inner core order (defaults to ``p_shell``).

    Returns:
        Dictionary of DOF counts, cluster counts, and NNZ fill fractions.
    """
    pc = p_shell if p_core is None else p_core
    pts_all: list[np.ndarray] = []
    block_nnz = 0
    n_cluster_dofs = 0
    n_smooth_dofs = 0
    for cl in domain.clusters:
        n_f = len(cl.faces)
        if cl.kind == "smooth":
            p_sm = max(p_shell + 3, 9)
            outer_qs = [(0, 0.0, 1.0, 0.0, 1.0, p_sm)]
        elif cl.kind == "edge" and len(domain.edge_cuts) > 2:
            r_seam = 0.5 * domain.edge_cuts[1]
            seam_cuts = [0.5 * c for c in domain.edge_cuts] + [1.0]
            q_o = [
                (fi, seam_cuts[ic], seam_cuts[ic + 1], 0.0, 1.0, p_shell)
                for fi in range(n_f)
                for ic in range(1, len(seam_cuts) - 1)
            ]
            q_c = [(fi, 0.0, r_seam, 0.0, 1.0, p_shell) for fi in range(n_f)]
            outer_qs = q_c + q_o
        else:
            q_c = _cluster_shell_quads(
                cl.kind, n_f, 0.0, 0.5, "core", domain.edge_cuts, p_shell, pc
            )
            q_s = _cluster_shell_quads(
                cl.kind, n_f, 0.5, 1.0, "shell", domain.edge_cuts, p_shell, pc
            )
            outer_qs = q_c + q_s
        n_per = 0
        for fi, ua, ub, va, vb, qo in outer_qs:
            pos, _, _ = _eval_face_quad_nodes(cl.faces[fi], ua, ub, va, vb, qo)
            pts_all.append(pos)
            n_per += len(pos)
        if cl.kind == "smooth":
            n_smooth_dofs += n_per
        else:
            block_nnz += n_per * n_per
            n_cluster_dofs += n_per

    all_pts = np.vstack(pts_all)
    n_tot = len(all_pts)
    rad_sq = (2.0 * domain.window_rho) ** 2
    win_nnz = 0
    chunk = 512
    for i0 in range(0, n_tot, chunk):
        diff = all_pts[i0 : i0 + chunk, None, :] - all_pts[None, :, :]
        win_nnz += int(np.sum(np.sum(diff * diff, axis=-1) <= rad_sq))

    return {
        "n_coarse_dof": float(n_tot),
        "n_cluster_dofs": float(n_cluster_dofs),
        "n_smooth_dofs": float(n_smooth_dofs),
        "n_clusters": float(len(domain.clusters)),
        "n_smooth_patches": float(len(domain.coarse_patches)),
        "rcip_block_nnz_fraction": float(block_nnz / max(n_tot * n_tot, 1)),
        "window_support_nnz_fraction": float(win_nnz / max(n_tot * n_tot, 1)),
    }
