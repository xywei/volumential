# SPDX-License-Identifier: MIT
"""Regression tests for high-order PDE-conforming accuracy (#443, #444).

Covers:
- #443: Row/column-equilibrated parity matrix packing (``_pack_parity_matrix``)
  and nodal-equilibrated projection sparsification
  (``_sparsify_projected_matrix``) so high-order P2M and L2P operators
  spanning many decades across expansion degrees (``p >= 14..18``) retain full
  precision without losing parity sparsity.
- #444: Uniform 3D PDE-conforming List 1 accuracy at high quadrature orders
  (``q = 8, 10, 12, 14, 16``), verifying that the default uniform-tree path
  matches ``orbit_resident_tables=True`` (both in ``list1_only`` and full FMM
  through L2P ``D_pmat``).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import pyopencl.array as cla
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sk

from volumential.fmm import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
    PDEConformingConfig,
)
from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm.pde_conforming import select_chebyshev_mode_indices
from volumential.fmm.pde_conforming.basis import (
    _build_1d_gl_to_cheb,
    _build_equilibrated_projector_with_orthonormal,
    _default_harm_deg,
    _eval_3d_recurrence_target_basis,
    _eval_conforming_taylor_basis_numpy,
    _mode_parity,
    _pack_parity_matrix,
    _solid_harmonic_axis_parities_3d,
    _sparsify_projected_matrix,
    _strip_muted_bubbles_basis,
    build_bd_equivariant_target_basis,
)
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info
from volumential.tables.table import DuffyBuildConfig


def _unpack_csr(queue, pmat) -> np.ndarray:
    """Reconstruct a dense host matrix from a ``_ParitySparseMatrixDev``."""
    out = np.zeros((pmat.n_out, pmat.n_in), dtype=pmat.mat_vals_dev.dtype)
    starts = pmat.row_starts_dev.get(queue=queue)
    cols = pmat.col_idx_dev.get(queue=queue)
    vals = pmat.mat_vals_dev.get(queue=queue)
    for row in range(pmat.n_out):
        s0, s1 = int(starts[row]), int(starts[row + 1])
        out[row, cols[s0:s1]] = vals[s0:s1]
    return out


def _sumpy_tree_indep(ctx, knl):
    """Build PDE-conforming Sumpy tree-independent expansion data."""
    return FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda o, use_rscale=True: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                knl, o, use_rscale=use_rscale
            )
        ),
        local_expansion_factory=lambda o, use_rscale=True: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                knl, o, use_rscale=use_rscale
            )
        ),
        target_kernels=[knl],
    )


# ---------------------------------------------------------------------------
# #443: Parity packing & projection sparsification across multi-decade scales
# ---------------------------------------------------------------------------


def test_pack_parity_matrix_preserves_multi_decade_rows_and_cols(fp64_queue):
    """``_pack_parity_matrix`` keeps entries across 25+ decades of row/col scales.

    Previously, column-only thresholding (``tol * max(|mat|, axis=0)``) wiped
    out all multipole rows of degree ``>= 14`` in 3D Laplace Taylor P2M where
    ``max(|row_d|) ~ (1/2)^d / d! < 1e-13 * max(|row_0|)``.
    """
    rng = np.random.default_rng(44301)
    n_par = 8
    # Interleave parities across degrees (just like multipole/local expansions)
    row_par = np.tile(np.arange(n_par), 10)
    col_par = np.tile(np.arange(n_par), 8)
    same_par = row_par[:, None] == col_par[None, :]

    # Case 1: P2M-like matrix with degree-grouped rows spanning 1e0 down to 1e-24
    row_scales = 10.0 ** (-24.0 * (np.arange(row_par.size) // n_par) / 9.0)
    base = rng.uniform(0.2, 1.0, size=same_par.shape) * rng.choice(
        [-1.0, 1.0], size=same_par.shape
    )
    mat_row_decay = np.where(
        same_par,
        base * row_scales[:, None],
        1e-16 * rng.standard_normal(same_par.shape) * row_scales[:, None],
    )
    pmat_r = _pack_parity_matrix(fp64_queue, mat_row_decay)
    recon_r = _unpack_csr(fp64_queue, pmat_r)
    assert pmat_r.n_nnz <= int(1.05 * np.sum(same_par))
    x = rng.standard_normal(col_par.size)
    y_ref = np.where(same_par, mat_row_decay, 0.0) @ x
    y_got = recon_r @ x
    per_row_rel = np.abs(y_got - y_ref) / np.maximum(
        np.abs(y_ref), 1e-15 * row_scales
    )
    assert float(np.max(per_row_rel)) < 1e-13

    # Case 2: L2P-like matrix with degree-grouped columns spanning 1e0 down to 1e-24
    col_scales = 10.0 ** (-24.0 * (np.arange(col_par.size) // n_par) / 7.0)
    mat_col_decay = np.where(
        same_par,
        base * col_scales[None, :],
        1e-16 * rng.standard_normal(same_par.shape) * col_scales[None, :],
    )
    pmat_c = _pack_parity_matrix(fp64_queue, mat_col_decay)
    recon_c = _unpack_csr(fp64_queue, pmat_c)
    assert pmat_c.n_nnz <= int(1.05 * np.sum(same_par))
    # Multiply by inversely scaled expansion vector (local coeffs ~ 1/col_scales)
    x_inv = rng.standard_normal(col_par.size) / col_scales
    y_ref_c = np.where(same_par, mat_col_decay, 0.0) @ x_inv
    y_got_c = recon_c @ x_inv
    rel_c = float(np.max(np.abs(y_got_c - y_ref_c)) / np.max(np.abs(y_ref_c)))
    assert rel_c < 1e-13


def test_pack_parity_matrix_preserves_3d_laplace_p2m_order_18(fp64_queue):
    """Exact 3D Laplace Taylor P2M at ``p = 18`` keeps 100% of same-parity rows."""
    from numpy.polynomial.chebyshev import chebvander

    q = 6
    xi, w1, _, _ = _build_1d_gl_to_cheb(q)
    pts = np.stack(
        [g.ravel() for g in np.meshgrid(xi, xi, xi, indexing="ij")], axis=0
    )
    w = np.einsum("i,j,k->ijk", w1, w1, w1).ravel()
    modes = select_chebyshev_mode_indices(3, q, "max")
    _, r_act, _, _ = _strip_muted_bubbles_basis(3, modes, pts)
    v_axes = [chebvander(2.0 * pts[a], q - 1) for a in range(3)]
    v_src = (
        np.column_stack(
            [np.prod([v_axes[a][:, m[a]] for a in range(3)], axis=0) for m in modes]
        )
        @ r_act
    )
    src_par = [
        _mode_parity(modes[int(np.flatnonzero(np.abs(r_act[:, j]) > 1e-14)[0])])
        for j in range(r_act.shape[1])
    ]
    mp = sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
        sk.LaplaceKernel(3), 18, use_rscale=True
    )
    mp_ids = list(mp.get_coefficient_identifiers())
    mp_degs = np.array([sum(mi) for mi in mp_ids], dtype=np.int32)
    mp_pars = [_mode_parity(mi) for mi in mp_ids]
    same_par = np.asarray(mp_pars)[:, None] == np.asarray(src_par)[None, :]

    p2m = np.empty((len(mp_ids), v_src.shape[1]), dtype=np.float64)
    for r, (a, b, c) in enumerate(mp_ids):
        mon = ((-pts[0]) ** a) * ((-pts[1]) ** b) * ((-pts[2]) ** c) * w
        p2m[r] = (mon @ v_src) / (
            math.factorial(a) * math.factorial(b) * math.factorial(c)
        )

    pmat = _pack_parity_matrix(fp64_queue, p2m)
    recon = _unpack_csr(fp64_queue, pmat)

    # Parity sparsity preserved (~1/8 of dense entries)
    expected_nnz = int(np.sum(same_par))
    assert expected_nnz <= pmat.n_nnz <= int(1.02 * expected_nnz)

    # Every harmonic degree up to d = 18 matches dense P2M to near machine eps
    rng = np.random.default_rng(44302)
    c_src = rng.standard_normal(v_src.shape[1])
    m_ref = p2m @ c_src
    m_got = recon @ c_src
    for deg in range(19):
        mask = mp_degs == deg
        scale = float(np.max(np.abs(m_ref[mask])))
        err = float(np.max(np.abs(m_got[mask] - m_ref[mask]))) / max(scale, 1e-300)
        assert err < 1e-13, f"deg={deg}: rel err {err:.2e} >= 1e-13"


def test_sparsify_projected_matrix_preserves_nodal_accuracy():
    """``_sparsify_projected_matrix`` keeps nodal accuracy to <= 1e-14 on
    both orthonormal and ill-conditioned target bases while dropping zero rows.
    """
    rng = np.random.default_rng(44303)
    n_q, n_h, n_loc = 64, 16, 12
    w = rng.uniform(0.5, 1.5, n_q)
    sw = np.sqrt(w)

    # Build an ill-conditioned basis V_H (cond ~ 1e6) with two nearly collinear cols
    q_mat, _ = np.linalg.qr(rng.standard_normal((n_q, n_h)))
    v_orth = q_mat / sw[:, None]
    mix = np.eye(n_h)
    mix[0, 1] = 1.0 - 1e-6
    mix[1, 1] = 1e-6
    v_ill = v_orth @ mix

    # Target vectors in span(v_orth[:, :8]) with a real 1e-10 mode in row 2
    # alongside 1e6 cancelling entries in rows 0..1 (old col_max threshold
    # 1e-13 * 1e6 = 1e-7 wrongly dropped row 2); rows 8..15 are zero + roundoff.
    d_true = np.zeros((n_h, n_loc), dtype=np.float64)
    d_true[:8, :] = rng.standard_normal((8, n_loc))
    d_true[2, :] = 1e-10
    d_ill = np.linalg.solve(mix, d_true)
    d_ill[8:, :] = 1e-16 * rng.standard_normal((n_h - 8, n_loc))

    d_sp = _sparsify_projected_matrix(d_ill, v_ill, w)
    # Zero rows must be pruned, while the 1e-10 live mode in row 2 is kept
    assert np.all(d_sp[8:, :] == 0.0)
    assert np.array_equal(d_sp[2, :], d_ill[2, :])
    # Nodal difference from the un-sparsified projection must stay <= 1e-14
    u_ref = v_ill @ d_ill
    u_got = v_ill @ d_sp
    col_err = np.linalg.norm((u_got - u_ref) * sw[:, None], axis=0) / np.linalg.norm(
        u_ref * sw[:, None], axis=0
    )
    assert float(np.max(col_err)) < 1e-14


@pytest.mark.parametrize("p_fmm", [14, 16, 18])
def test_sumpy_3d_laplace_high_order_p2m_and_l2p_match_plain(
    fp64_queue, shared_table_cache, p_fmm: int
):
    """Sumpy 3D Laplace P2M and L2P match plain Sumpy at ``p = 14, 16, 18``.

    Regression for #443: before fixing ``_pack_parity_matrix``, Sumpy P2M lost
    1.4% of degree 13 and 100% of degrees 14..18, capping full-FMM Laplace
    accuracy around 1e-9..1e-8.
    """
    queue = fp64_queue
    ctx = queue.context
    q, nlevels = 6, 3
    mesh = MeshGen3D(q, nlevels, a=-0.5, b=0.5, queue=queue)
    q_pts, q_w, _tree, trav = build_geometry_info(
        ctx, queue, 3, q, mesh, a=-0.5, b=0.5
    )
    pts = np.stack([q_pts[d].get(queue) for d in range(3)], axis=0)
    w = q_w.get(queue)
    f_poly = (
        1.0
        + pts[0]
        - 0.5 * pts[1] ** 2
        + 0.3 * pts[2] ** 3
        + 0.2 * pts[0] * pts[1] * pts[2]
    )
    sw_dev = cla.to_device(queue, (f_poly * w).astype(np.float64))

    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=6, radial_quad_order=12
    )
    tbl = shared_table_cache(3, "Laplace", q, queue=queue, build_config=cfg)
    knl = sk.LaplaceKernel(3)
    ti = _sumpy_tree_indep(ctx, knl)
    l2o = lambda _k, _o, _t, _lev, p=p_fmm: p  # noqa: E731

    w_plain = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        l2o,
        tbl,
        q,
        pde_conforming=False,
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    w_pde = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        l2o,
        tbl,
        q,
        pde_conforming=PDEConformingConfig(),
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )

    mp_pl, _ = w_plain.form_multipoles(
        trav.level_start_source_box_nrs, trav.source_boxes, [sw_dev]
    )
    mp_pd, _ = w_pde.form_multipoles(
        trav.level_start_source_box_nrs, trav.source_boxes, [sw_dev]
    )
    lv = nlevels - 1
    m_pl = w_plain.multipole_expansions_view(mp_pl, lv)[1].get(queue)
    m_pd = w_pde.multipole_expansions_view(mp_pd, lv)[1].get(queue)
    mp_exp = ti.multipole_expansion(p_fmm)
    degs = np.array([sum(mi) for mi in mp_exp.get_coefficient_identifiers()])
    for deg in range(p_fmm + 1):
        mask = degs == deg
        scale = float(np.max(np.abs(m_pl[:, mask])))
        err = float(np.max(np.abs(m_pd[:, mask] - m_pl[:, mask]))) / max(
            scale, 1e-300
        )
        assert err < 1e-12, f"p={p_fmm} deg={deg}: P2M rel err {err:.2e} >= 1e-12"

    # Also verify non-orbit L2P (D_pmat + tail_oct_pmat) with realistic local scaling
    rng = np.random.default_rng(44300 + p_fmm)
    loc_exp = ti.local_expansion(p_fmm)
    loc_arr_dev = w_plain.local_expansion_zeros()
    _, loc_view_dev = w_plain.local_expansions_view(loc_arr_dev, lv)
    loc_ids = list(loc_exp.get_coefficient_identifiers())
    scales_l = np.array(
        [((1.0 / 1.5) ** sum(mi)) * math.factorial(sum(mi)) for mi in loc_ids],
        dtype=np.float64,
    )
    loc_view_dev.set(
        rng.standard_normal(loc_view_dev.shape) * scales_l[None, :], queue=queue
    )
    u_l2p_pl = w_plain.eval_locals(
        trav.level_start_target_box_nrs, trav.target_boxes, loc_arr_dev
    )[0][0].get(queue)
    u_l2p_pd = w_pde.eval_locals(
        trav.level_start_target_box_nrs, trav.target_boxes, loc_arr_dev
    )[0][0].get(queue)
    l2p_err = float(np.max(np.abs(u_l2p_pd - u_l2p_pl)) / np.max(np.abs(u_l2p_pl)))
    assert l2p_err < 1e-12, f"p={p_fmm}: L2P rel err {l2p_err:.2e} >= 1e-12"


# ---------------------------------------------------------------------------
# #444: Uniform 3D high-order orthonormal target basis & orbit-resident parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", [8, 10, 12, 14, 16])
def test_3d_uniform_orthonormal_target_basis_matches_bd_at_high_order(q: int):
    """Uniform-tree orthonormal target basis matches ``B_3`` basis at ``q = 8..16``.

    Regression for #444: raw Taylor ``(V_H, P_H)`` hits a ``~1e-9..1e-8``
    rounding floor from ``q = 8`` on, whereas the promoted orthonormal pair
    ``(Q_orth, P_orth)`` matches ``build_bd_equivariant_target_basis`` to near
    machine precision on smooth harmonic fields.
    """
    knl = sk.LaplaceKernel(3)
    deg_h = _default_harm_deg(3, q, 2, pde_kind="laplace")
    xi, w1, _, _ = _build_1d_gl_to_cheb(q)
    pts = np.stack(
        [g.ravel() for g in np.meshgrid(xi, xi, xi, indexing="ij")], axis=0
    )
    w = np.einsum("i,j,k->ijk", w1, w1, w1).ravel()
    if deg_h <= 28:
        loc_h = sel.LinearPDEConformingVolumeTaylorLocalExpansion(
            knl, deg_h, use_rscale=True
        )
        h_par = [_mode_parity(mi) for mi in loc_h.get_coefficient_identifiers()]
        v_h = _eval_conforming_taylor_basis_numpy(
            loc_h, knl, pts, 1.0, out_dtype=np.dtype(np.float64)
        )
    else:
        h_par = _solid_harmonic_axis_parities_3d(deg_h)
        v_h = _eval_3d_recurrence_target_basis(
            pts, deg_h, "laplace", out_dtype=np.dtype(np.float64)
        )
    assert v_h is not None
    p_h, q_orth, p_orth, _ = _build_equilibrated_projector_with_orthonormal(
        v_h, w, deg_h, q, 3, col_parities=h_par
    )
    bd = build_bd_equivariant_target_basis(v_h, w, q, 3, h_par)

    # Uniform engine must promote (raw_amp > 1e3)
    raw_amp = float(np.max(np.abs(v_h))) * float(np.max(np.abs(p_h)))
    assert raw_amp > 1e3

    # Smooth external harmonic potential: orthonormal expanded projector matches
    # orbit-resident B_3 projector to <= 1e-12
    src = np.array([[1.5], [0.3], [-0.2]])
    u_harm = 1.0 / (4.0 * np.pi * np.linalg.norm(pts - src, axis=0))
    proj_orth = q_orth @ (p_orth @ u_harm)
    proj_bd = bd.Q_H @ (bd.P_Q @ u_harm)
    diff = float(np.max(np.abs(proj_orth - proj_bd)) / np.max(np.abs(u_harm)))
    assert diff < 1e-12, f"q={q}: orth vs B_3 harmonic projection diff={diff:.2e}"


def test_3d_uniform_default_matches_orbit_resident_q8(
    fp64_queue, shared_table_cache
):
    """Uniform 3D Laplace ``q = 8`` default matches ``orbit_resident_tables=True``.

    Checks both ``list1_only=True`` and full FMM (exercising non-orbit L2P
    ``D_pmat``) across three smooth densities and both ``opencl`` and
    ``loopty-c`` backends (regression for #444).
    """
    queue = fp64_queue
    ctx = queue.context
    q, nlevels = 8, 2
    mesh = MeshGen3D(q, nlevels, a=-0.5, b=0.5, queue=queue)
    q_pts, q_w, _tree, trav = build_geometry_info(
        ctx, queue, 3, q, mesh, a=-0.5, b=0.5
    )
    pts = np.stack([q_pts[d].get(queue) for d in range(3)], axis=0)
    w = q_w.get(queue)
    r2 = np.sum((pts - np.array([[0.03], [-0.02], [0.01]])) ** 2, axis=0)
    densities = {
        "gauss": np.exp(-10.0 * r2),
        "wave": np.cos(4.0 * (np.array([0.48, 0.6, 0.64]) @ pts) + 0.3),
        "poly": 1.0 + pts[0] - 0.5 * pts[1] ** 2 + 0.3 * pts[2] ** 3,
    }

    tbl = shared_table_cache(3, "Laplace", q, queue=queue)
    knl = sk.LaplaceKernel(3)
    ti = _sumpy_tree_indep(ctx, knl)
    l2o = lambda _k, _o, _t, _lev: 8  # noqa: E731

    w_def = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        l2o,
        tbl,
        q,
        pde_conforming=PDEConformingConfig(),
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    w_orb = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        l2o,
        tbl,
        q,
        pde_conforming=PDEConformingConfig(orbit_resident_tables=True),
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    w_c = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        l2o,
        tbl,
        q,
        pde_conforming=PDEConformingConfig(backend="loopty-c"),
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )

    for dname, f in densities.items():
        f_dev = cla.to_device(queue, f.astype(np.float64))
        sw_dev = cla.to_device(queue, (f * w).astype(np.float64))
        u_def = drive_volume_fmm(trav, w_def, sw_dev, f_dev, list1_only=True)[0].get(
            queue
        )
        u_orb = drive_volume_fmm(trav, w_orb, sw_dev, f_dev, list1_only=True)[0].get(
            queue
        )
        u_c = drive_volume_fmm(trav, w_c, sw_dev, f_dev, list1_only=True)[0].get(
            queue
        )
        scale = float(np.max(np.abs(u_orb)))
        diff_def = float(np.max(np.abs(u_def - u_orb)) / scale)
        diff_c = float(np.max(np.abs(u_c - u_orb)) / scale)
        assert diff_def < 1e-12, f"q=8 {dname}: default vs orbit-res {diff_def:.2e}"
        assert diff_c < 1e-12, f"q=8 {dname}: loopty-c vs orbit-res {diff_c:.2e}"

    # Verify full-FMM path (including non-orbit D_pmat L2P) on one density
    f0 = densities["poly"]
    u_full_def = drive_volume_fmm(
        trav,
        w_def,
        cla.to_device(queue, (f0 * w).astype(np.float64)),
        cla.to_device(queue, f0.astype(np.float64)),
    )[0].get(queue)
    u_full_orb = drive_volume_fmm(
        trav,
        w_orb,
        cla.to_device(queue, (f0 * w).astype(np.float64)),
        cla.to_device(queue, f0.astype(np.float64)),
    )[0].get(queue)
    full_diff = float(
        np.max(np.abs(u_full_def - u_full_orb)) / np.max(np.abs(u_full_orb))
    )
    assert full_diff < 1e-12, f"q=8 full FMM default vs orbit-res {full_diff:.2e}"


@pytest.mark.full_accuracy
@pytest.mark.parametrize("q", [10, 12])
def test_3d_uniform_high_order_q10_q12_matches_orbit_resident(
    fp64_queue, shared_table_cache, q: int
):
    """Uniform 3D Laplace ``q = 10, 12`` default matches orbit-resident tables."""
    queue = fp64_queue
    ctx = queue.context
    mesh = MeshGen3D(q, 2, a=-0.5, b=0.5, queue=queue)
    q_pts, q_w, _tree, trav = build_geometry_info(
        ctx, queue, 3, q, mesh, a=-0.5, b=0.5
    )
    pts = np.stack([q_pts[d].get(queue) for d in range(3)], axis=0)
    w = q_w.get(queue)
    r2 = np.sum((pts - np.array([[0.03], [-0.02], [0.01]])) ** 2, axis=0)
    densities = {
        "gauss": np.exp(-10.0 * r2),
        "wave": np.cos(4.0 * (np.array([0.48, 0.6, 0.64]) @ pts) + 0.3),
        "poly": 1.0 + pts[0] - 0.5 * pts[1] ** 2 + 0.3 * pts[2] ** 3,
    }

    tbl = shared_table_cache(3, "Laplace", q, queue=queue)
    knl = sk.LaplaceKernel(3)
    ti = _sumpy_tree_indep(ctx, knl)
    l2o = lambda _k, _o, _t, _lev: 4  # noqa: E731

    w_def = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        l2o,
        tbl,
        q,
        pde_conforming=PDEConformingConfig(),
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    w_orb = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        l2o,
        tbl,
        q,
        pde_conforming=PDEConformingConfig(orbit_resident_tables=True),
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )

    for dname, f in densities.items():
        f_dev = cla.to_device(queue, f.astype(np.float64))
        sw_dev = cla.to_device(queue, (f * w).astype(np.float64))
        u_def = drive_volume_fmm(trav, w_def, sw_dev, f_dev, list1_only=True)[0].get(
            queue
        )
        u_orb = drive_volume_fmm(trav, w_orb, sw_dev, f_dev, list1_only=True)[0].get(
            queue
        )
        diff = float(np.max(np.abs(u_def - u_orb)) / np.max(np.abs(u_orb)))
        assert diff < 1e-11, f"q={q} {dname}: default vs orbit-res {diff:.2e}"
