# SPDX-License-Identifier: MIT
"""Regression tests for plain batched-BLAS List 1, folded scaling, and faults."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

import sumpy.kernel as sk

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._base import ProjectedNearFieldTableWarning
from volumential.fmm.list1_factored_table import (
    CANONICAL_CROSS_SIZE_QUARTER_VECS_3D,
    List1FactoredConfig,
    List1FactoredTable,
    build_canonical_dense_list1_tables,
    build_list1_factored_table,
    factor_near_field_table,
)
from volumential.fmm.list1_fold import (
    FoldPattern,
    GradedDenseFold,
    List1FoldPlan,
    symmetrize_list1_block_3d,
)
from volumential.tables.identity import build_identity_table


def _need_c() -> None:
    if not native_c_available():
        pytest.skip("Native C compiler not available")


# ---------------------------------------------------------------------------
# 1. Fault 5.1 & Target 4: dense_orbit, svd_tol=None, strip_muted warning
# ---------------------------------------------------------------------------


def test_dense_orbit_no_svd_no_muted_machine_precision() -> None:
    """Verify dense_orbit skips SVD and muted-mode projection to ~1e-15."""
    _need_c()
    q = 6
    t_self, canon = build_canonical_dense_list1_tables(
        q, kernel="laplace", param=0.0, box_extent=1.0
    )
    cfg = List1FactoredConfig(
        quad_order=q,
        kernel="laplace",
        factoring_mode="dense_orbit",
        list1_fold=True,
    )
    assert cfg.strip_muted is False
    assert cfg.svd_tol is None

    ft = List1FactoredTable.from_canonical_tables(cfg, t_self, canon)
    assert ft.n_muted_removed == 0
    assert ft.n_src_active == q**3
    for orb in ft.orbit_factors:
        assert not orb.is_svd
        assert orb.rank == q**3

    rng = np.random.default_rng(123)
    f_grid = rng.standard_normal((2, 2, 2, q**3))
    u_fold = ft.apply_grid(f_grid, list1_fold=True)
    u_nofold = ft.apply_grid(f_grid, list1_fold=False)
    rel = np.linalg.norm(u_fold - u_nofold) / np.linalg.norm(u_nofold)
    assert rel < 1e-13

    # Reconstruct canonical blocks exactly (including white-noise inputs)
    for d, t_ref in canon.items():
        t_rec = ft.reconstruct_neighbor_matrix(d)
        assert np.linalg.norm(t_rec - t_ref) / np.linalg.norm(t_ref) < 1e-14


def test_exact_orbit_respects_svd_tol_none() -> None:
    """Verify exact_orbit with svd_tol=None stores dense cores without SVD."""
    q = 4
    cfg = List1FactoredConfig(
        quad_order=q,
        kernel="laplace",
        factoring_mode="exact_orbit",
        svd_tol=None,
    )
    ft = build_list1_factored_table(cfg)
    for orb in ft.orbit_factors:
        assert not orb.is_svd
        assert orb.core is not None


def test_strip_muted_warns_when_discarding_energy() -> None:
    """Verify strip_muted=True emits UserWarning when muted residual is large."""
    q = 6
    # Build a Yukawa table (kappa=4.0) but pass it with kernel="laplace"
    # so the Laplace muted bubbles do NOT vanish outside the source box.
    t_self, canon = build_canonical_dense_list1_tables(
        q, kernel="yukawa", param=4.0, box_extent=1.0
    )
    cfg_bad = List1FactoredConfig(
        quad_order=q,
        kernel="laplace",
        param=0.0,
        factoring_mode="exact_orbit",
        strip_muted=True,
    )
    with pytest.warns(UserWarning, match="strip_muted=True discarded"):
        List1FactoredTable.from_canonical_tables(cfg_bad, t_self, canon)

    # Matching kernel/param should NOT warn
    cfg_ok = List1FactoredConfig(
        quad_order=q,
        kernel="yukawa",
        param=4.0,
        factoring_mode="exact_orbit",
        strip_muted=True,
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        List1FactoredTable.from_canonical_tables(cfg_ok, t_self, canon)
    muted_warns = [w for w in rec if "strip_muted" in str(w.message)]
    assert not muted_warns


# ---------------------------------------------------------------------------
# 2. Fault 5.2: All 112 cross-size neighbor cases converted + no silent drop
# ---------------------------------------------------------------------------


def test_factor_near_field_table_converts_all_112_cross_size_cases() -> None:
    """Verify factor_near_field_table converts all 139 3D 2:1 cases accurately."""
    q = 4
    nft, _ = build_identity_table(
        3, "Laplace", q, source_box_level=0, root_extent=1.0
    )
    assert len(nft.interaction_case_vecs) == 139

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ft = factor_near_field_table(
            nft,
            kernel="laplace",
            factoring_mode="dense_orbit",
            include_cross_size=True,
        )
    drop_warns = [w for w in rec if "did not convert" in str(w.message)]
    assert not drop_warns

    rep = ft.memory_report()
    assert rep.n_cross_size_cases == 112
    assert set(ft.cross_size_factors.keys()) == set(
        CANONICAL_CROSS_SIZE_QUARTER_VECS_3D
    )

    # Verify serialization round-trip preserves cross-size factors
    payload = ft.to_projected_payload()
    ft_rt = List1FactoredTable.from_projected_payload(ft.config, payload)
    assert ft_rt.memory_report().n_cross_size_cases == 112

    # Verify exact reconstruction across sample cross-size quarter-vectors
    from volumential.tables.orbits import reduced_entry_map

    entry_map = reduced_entry_map(nft)
    raw = np.asarray(nft.data)
    n_q = q**3
    for qtr in [
        (-3, -1, -1),
        (1, -3, 1),
        (-3, 3, -1),
        (3, 3, 3),
        (-6, -2, -2),
        (2, 6, -2),
        (6, -6, 2),
        (6, 6, 6),
    ]:
        cid = int(nft.case_indices[nft.case_encode(qtr)])
        full_ids = np.arange(cid * n_q * n_q, (cid + 1) * n_q * n_q, dtype=np.int64)
        if entry_map is not None:
            pos, sgn = entry_map.positions_and_signs(full_ids)
            t_ref = (raw[pos] * sgn).reshape(n_q, n_q).T
        else:
            t_ref = raw[full_ids].reshape(n_q, n_q).T
        t_rec = ft_rt.reconstruct_neighbor_matrix(qtr)
        rel = np.linalg.norm(t_rec - t_ref) / np.linalg.norm(t_ref)
        assert rel < 1e-13, f"Cross-size case {qtr}: rel={rel:.2e}"

        # Also check apply_neighbor_modes parity
        rng = np.random.default_rng(7)
        f_src = rng.standard_normal((5, n_q))
        src_act, _ = ft_rt.encode_source_boxes(f_src)
        u_mod = ft_rt.apply_neighbor_modes(qtr, src_act)
        u_ref = f_src @ t_ref.T
        assert np.linalg.norm(u_mod - u_ref) / np.linalg.norm(u_ref) < 1e-13

    # Opting out of cross-size on a 139-case table must warn rather than drop
    with pytest.warns(UserWarning, match="did not convert 112 case"):
        ft_no_cs = factor_near_field_table(
            nft,
            kernel="laplace",
            factoring_mode="dense_orbit",
            include_cross_size=False,
        )
    assert ft_no_cs.memory_report().n_cross_size_cases == 0


# ---------------------------------------------------------------------------
# 3. Fault 5.3: pde_conforming="auto" warns when projecting user table
# ---------------------------------------------------------------------------


def test_pde_conforming_auto_warns_on_user_near_field_table() -> None:
    """Verify pde_conforming='auto' emits ProjectedNearFieldTableWarning."""
    from types import SimpleNamespace

    import pyopencl as cl
    from boxtree.array_context import PyOpenCLArrayContext as BoxtreeActx
    from boxtree.traversal import FMMTraversalBuilder

    from volumential.fmm.exp_m2l import ExpM2LConfig, ExpM2LFarFieldEngine
    from volumential.mesh.tree import (
        BoxTree,
        QuadratureOnBoxTree,
        build_particle_tree_from_box_tree,
    )

    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    q = 3
    nft, _ = build_identity_table(
        3, "Laplace", q, source_box_level=2, root_extent=1.0
    )

    bt = BoxTree()
    bt.generate_uniform_boxtree(
        queue, root_vertex=np.array([0.0, 0.0, 0.0]), root_extent=1.0, nlevels=2
    )
    gl_x, gl_w = np.polynomial.legendre.leggauss(q)
    qbt = QuadratureOnBoxTree(bt, SimpleNamespace(nodes=gl_x, weights=gl_w))
    actx = BoxtreeActx(queue)
    tree = build_particle_tree_from_box_tree(actx, bt, qbt.get_q_points_host())
    trav, _ = FMMTraversalBuilder(actx)(actx, tree)

    knl = sk.LaplaceKernel(3)
    with pytest.warns(
        ProjectedNearFieldTableWarning, match="pde_conforming='auto'"
    ):
        ExpM2LFarFieldEngine(
            queue,
            trav,
            quad_order=q,
            near_field_table=nft,
            config=ExpM2LConfig(pde_conforming="auto"),
            kernel=knl,
        )

    # Explicit pde_conforming=False or True must NOT emit this warning
    for opt in (False, True):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            ExpM2LFarFieldEngine(
                queue,
                trav,
                quad_order=q,
                near_field_table=nft,
                config=ExpM2LConfig(pde_conforming=opt),
                kernel=knl,
            )
        proj_warns = [
            w for w in rec if issubclass(w.category, ProjectedNearFieldTableWarning)
        ]
        assert not proj_warns, f"Unexpected warning for pde_conforming={opt!r}"


# ---------------------------------------------------------------------------
# 4. Fault 5.4: Real 3D Yukawa plain near-field apply
# ---------------------------------------------------------------------------


def test_real_3d_yukawa_plain_near_field_eval_dtype_and_apply() -> None:
    """Verify sumpy 3D YukawaKernel works with real float64 near-field tables."""
    from volumential.tables.list1._execute import _list1_eval_dtype

    yknl = sk.YukawaKernel(3)
    assert yknl.is_complex_valued  # sumpy marks 3D Yukawa complex-valued
    dt_real = _list1_eval_dtype(
        np.dtype(np.float64),
        yknl,
        kernel_extra_kwargs={"lam": 2.0},
    )
    assert dt_real == np.dtype(np.float64)

    # Complex parameter still promotes to complex128
    dt_cplx = _list1_eval_dtype(
        np.dtype(np.float64),
        yknl,
        kernel_extra_kwargs={"lam": 2.0 + 1.0j},
    )
    assert dt_cplx == np.dtype(np.complex128)


# ---------------------------------------------------------------------------
# 5. Fault 5.5: Off-symmetry rounding warning & B3 stabilizer symmetrization
# ---------------------------------------------------------------------------


def test_symmetry_noise_warning_and_stabilizer_symmetrization() -> None:
    """Verify List1FoldPlan warns on rounding asymmetry and symmetrize fixes it."""
    q = 4
    _t_self, canon = build_canonical_dense_list1_tables(
        q, kernel="laplace", param=0.0, box_extent=1.0
    )
    t_face = canon[(-1, 0, 0)]

    # Inject small ~1e-11 asymmetric rounding noise
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(t_face.shape)
    noise *= 1.0e-11 * np.linalg.norm(t_face) / np.linalg.norm(noise)
    t_noisy = t_face + noise
    t_sym = symmetrize_list1_block_3d(t_noisy, q, (-4, 0, 0))
    assert np.linalg.norm(t_sym - t_face) / np.linalg.norm(t_face) < 1e-10

    # Folded plan on noisy table emits UserWarning about degraded savings
    from volumential.fmm._list1_graded_fold import _gl_cheb_shell

    shell = _gl_cheb_shell(q)
    m_noisy = shell.modal_fold(t_noisy)
    m_sym = shell.modal_fold(t_sym)

    tbox = np.array([0, 1, 0, 1], dtype=np.int64)
    sbox = np.array([1, 0, 0, 1], dtype=np.int64)
    code = np.array([0, 0, 1, 1], dtype=np.int64)
    scale = np.ones(4, dtype=np.float64)
    pat_noisy = FoldPattern(
        matrix=m_noisy, tbox=tbox, sbox=sbox, code=code, scale=scale
    )
    with pytest.warns(UserWarning, match="off-symmetry entries"):
        plan_noisy = List1FoldPlan(
            [pat_noisy],
            src_parity=shell.cheb_par,
            tgt_parity=shell.rows.parity,
            n_sbox=2,
            n_tbox=2,
            dtype=np.float64,
        )

    pat_sym = FoldPattern(
        matrix=m_sym, tbox=tbox, sbox=sbox, code=code, scale=scale
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        plan_sym = List1FoldPlan(
            [pat_sym],
            src_parity=shell.cheb_par,
            tgt_parity=shell.rows.parity,
            n_sbox=2,
            n_tbox=2,
            dtype=np.float64,
        )
    assert not [w for w in rec if "off-symmetry entries" in str(w.message)]
    assert plan_sym.report.savings_ratio > plan_noisy.report.savings_ratio


# ---------------------------------------------------------------------------
# 6. Target 6: Sub-millisecond linear-combination parameter reuse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_list1_fold_plan_linear_combination_parameter_reuse(
    dtype: Any,
) -> None:
    """Verify combine_packed_tables matches direct rebuild to ~1e-15."""
    _need_c()
    rng = np.random.default_rng(99)
    n_src = 24
    n_tgt = 24
    src_par = np.arange(n_src, dtype=np.int64) % 8
    tgt_par = np.arange(n_tgt, dtype=np.int64) % 8

    def _sym_mat(seed: int) -> np.ndarray:
        r = np.random.default_rng(seed)
        m = r.standard_normal((n_src, n_tgt)).astype(dtype)
        if np.issubdtype(dtype, np.complexfloating):
            m = m + 1j * r.standard_normal((n_src, n_tgt))
        # Enforce mirror symmetry along axis 2 (parity bit 4)
        for ks in range(8):
            for kt in range(8):
                if ((ks ^ kt) & 4) != 0:
                    m[np.ix_(src_par == ks, tgt_par == kt)] = 0
        return m

    m0 = _sym_mat(1)
    m1 = _sym_mat(2)
    m2 = _sym_mat(3)
    rem = _sym_mat(4)
    coeffs: list[Any] = [1.25, -0.75, 0.5]
    if np.issubdtype(dtype, np.complexfloating):
        coeffs = [1.25 + 0.2j, -0.75 - 0.1j, 0.5 + 0.3j]

    n_box = 12
    idx = np.arange(n_box, dtype=np.int64)
    tbox = np.concatenate([idx, idx])
    sbox = np.concatenate([np.roll(idx, 1), np.roll(idx, -1)])
    code = np.concatenate(
        [np.zeros(n_box, dtype=np.int64), np.ones(n_box, dtype=np.int64)]
    )
    scale = np.ones(2 * n_box, dtype=np.float64)
    pat0 = FoldPattern(matrix=m0, tbox=tbox, sbox=sbox, code=code, scale=scale)
    plan = List1FoldPlan(
        [pat0],
        src_parity=src_par,
        tgt_parity=tgt_par,
        n_sbox=n_box,
        n_tbox=n_box,
        dtype=dtype,
    )
    p0 = plan.packed_tables()
    p1 = plan.pack_matrices([m1])
    p2 = plan.pack_matrices([m2])

    plan.combine_packed_tables(coeffs, [p0, p1, p2], remainder_matrices=[rem])

    m_comb = coeffs[0] * m0 + coeffs[1] * m1 + coeffs[2] * m2 + rem
    pat_ref = FoldPattern(
        matrix=m_comb, tbox=tbox, sbox=sbox, code=code, scale=scale
    )
    plan_ref = List1FoldPlan(
        [pat_ref],
        src_parity=src_par,
        tgt_parity=tgt_par,
        n_sbox=n_box,
        n_tbox=n_box,
        dtype=dtype,
    )

    src = rng.standard_normal((n_box, 1, n_src)).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        src = src + 1j * rng.standard_normal((n_box, 1, n_src))
    out_reuse = np.empty((n_box, 1, n_tgt), dtype=dtype)
    out_ref = np.empty((n_box, 1, n_tgt), dtype=dtype)
    plan.apply(src, out_reuse)
    plan_ref.apply(src, out_ref)
    rel = np.linalg.norm(out_reuse - out_ref) / np.linalg.norm(out_ref)
    assert rel < 1e-13


# ---------------------------------------------------------------------------
# 7. Targets 1 & 5: Plain batched-BLAS & GradedDenseFold exact parity on 2:1 tree
# ---------------------------------------------------------------------------


def test_plain_host_blas_and_graded_dense_fold_exact_parity() -> None:
    """Verify host batched-BLAS and GradedDenseFold match loopy on 2:1 tree."""
    _need_c()
    from types import SimpleNamespace

    import pyopencl as cl
    import pyopencl.array as cla
    from boxtree.array_context import PyOpenCLArrayContext as BoxtreeActx
    from boxtree.traversal import FMMTraversalBuilder

    from volumential.fmm.exp_m2l import ExpM2LConfig, ExpM2LFarFieldEngine
    from volumential.mesh.tree import (
        BoxTree,
        QuadratureOnBoxTree,
        build_particle_tree_from_box_tree,
    )

    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    q = 4
    knl = sk.LaplaceKernel(3)

    bt = BoxTree()
    bt.generate_uniform_boxtree(
        queue, root_vertex=np.array([0.0, 0.0, 0.0]), root_extent=1.0, nlevels=2
    )
    centers = bt.box_centers.get(queue)
    is_leaf = np.all(bt._tree.box_child_ids == 0, axis=0)
    flags = is_leaf & (centers[0] < 0.5) & (centers[1] < 0.5) & (centers[2] < 0.5)
    bt.refine_and_coarsen(flags, np.zeros(len(flags), dtype=bool))

    gl_x, gl_w = np.polynomial.legendre.leggauss(q)
    qbt = QuadratureOnBoxTree(bt, SimpleNamespace(nodes=gl_x, weights=gl_w))
    actx = BoxtreeActx(queue)
    tree = build_particle_tree_from_box_tree(actx, bt, qbt.get_q_points_host())
    trav, _ = FMMTraversalBuilder(actx)(actx, tree)
    levels = tree.box_levels.get(queue)[trav.source_boxes.get(queue)]
    assert int(np.max(levels)) > int(np.min(levels))

    tbl, _ = build_identity_table(
        3, "Laplace", q, source_box_level=0, root_extent=1.0
    )
    n_pts = int(tree.nsources)
    rng = np.random.default_rng(77)
    src_host = rng.standard_normal(n_pts)
    src_dev = cla.to_device(queue, src_host)

    # 1. Reference loopy backend
    eng_loopy = ExpM2LFarFieldEngine(
        queue,
        trav,
        quad_order=q,
        near_field_table=tbl,
        config=ExpM2LConfig(pde_conforming=False),
        kernel=knl,
        list1_extra_kwargs={"list1_backend": "loopy"},
    )
    def _to_host(arr_or_pair: Any) -> np.ndarray:
        arr = arr_or_pair[0] if isinstance(arr_or_pair, tuple) else arr_or_pair
        if isinstance(arr, np.ndarray) and arr.dtype == object:
            arr = arr.flat[0]
        return np.asarray(arr.get(queue=queue) if hasattr(arr, "get") else arr)

    u_loopy = _to_host(
        eng_loopy.eval_direct(
            trav.target_boxes,
            trav.neighbor_source_boxes_starts,
            trav.neighbor_source_boxes_lists,
            src_dev,
        )
    )

    # 2. Default CPU host batched-BLAS backend (list1_backend="auto")
    eng_blas = ExpM2LFarFieldEngine(
        queue,
        trav,
        quad_order=q,
        near_field_table=tbl,
        config=ExpM2LConfig(pde_conforming=False),
        kernel=knl,
        list1_extra_kwargs={"list1_backend": "auto"},
    )
    u_blas = _to_host(
        eng_blas.eval_direct(
            trav.target_boxes,
            trav.neighbor_source_boxes_starts,
            trav.neighbor_source_boxes_lists,
            src_dev,
        )
    )

    # 3. GradedDenseFold path (list1_fold=True)
    eng_fold = ExpM2LFarFieldEngine(
        queue,
        trav,
        quad_order=q,
        near_field_table=tbl,
        config=ExpM2LConfig(pde_conforming=False),
        kernel=knl,
        list1_extra_kwargs={"list1_backend": "auto", "list1_fold": True},
    )
    u_fold = _to_host(
        eng_fold.eval_direct(
            trav.target_boxes,
            trav.neighbor_source_boxes_starts,
            trav.neighbor_source_boxes_lists,
            src_dev,
        )
    )

    rel_blas = np.linalg.norm(u_blas - u_loopy) / np.linalg.norm(u_loopy)
    rel_fold = np.linalg.norm(u_fold - u_loopy) / np.linalg.norm(u_loopy)
    assert rel_blas < 1e-13, f"Host BLAS vs loopy: rel={rel_blas:.2e}"
    assert rel_fold < 1e-13, f"GradedDenseFold vs loopy: rel={rel_fold:.2e}"

    # Verify standalone GradedDenseFold.from_case_matrices API on uniform cases
    t_self, canon = build_canonical_dense_list1_tables(
        q, kernel="laplace", param=0.0, box_extent=1.0
    )
    t_pos = symmetrize_list1_block_3d(
        canon[(-1, 0, 0)][
            np.ix_(
                np.arange(q**3).reshape(q, q, q)[::-1].ravel(),
                np.arange(q**3).reshape(q, q, q)[::-1].ravel(),
            )
        ],
        q,
        (4, 0, 0),
    )
    mats = {(0, 0, 0): t_self, (4, 0, 0): t_pos}
    groups = [
        (
            (0, 0, 0),
            np.array([0, 1], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            np.array([0, 0], dtype=np.int64),
        ),
        (
            (4, 0, 0),
            np.array([0, 1], dtype=np.int64),
            np.array([1, 0], dtype=np.int64),
            np.array([1, 0], dtype=np.int64),
        ),
    ]
    gf = GradedDenseFold.from_case_matrices(
        q, groups, mats, n_sbox=2, n_tbox=2
    )
    f_b = rng.standard_normal((2, q**3))
    u_gf = gf.apply_boxes(f_b)
    u_ref0 = f_b[0] @ t_self.T + f_b[1] @ canon[(-1, 0, 0)].T
    u_ref1 = f_b[1] @ t_self.T + f_b[0] @ t_pos.T
    u_ref_b = np.stack([u_ref0, u_ref1], axis=0)
    assert np.linalg.norm(u_gf - u_ref_b) / np.linalg.norm(u_ref_b) < 1e-13


# ---------------------------------------------------------------------------
# 8. ISL soundness discharge for all new Loopty kernels
# ---------------------------------------------------------------------------


def test_new_loopty_kernels_have_zero_refuted_facts() -> None:
    """Verify every new Loopty kernel schedule discharges with 0 REFUTED facts."""
    from lanky.ledger import Status
    from loopty import Schedule

    from volumential.fmm._list1_fold_kernels import list1_fold_schedule
    from volumential.fmm._list1_sep3d_fast import list1_separable_3d_const_schedule
    from volumential.tables.list1._blas_host import (
        _blas_gather_boxes,
        _blas_pack_pairs,
        _blas_scatter_targets,
        _blas_unpack_accum,
    )

    # 1. Host BLAS Loopty kernels
    for knl, par_loop in [
        (_blas_gather_boxes.specialize(Tw_b=np.float64), "b"),
        (_blas_pack_pairs.specialize(Tw_b=np.float64), "p"),
        (_blas_unpack_accum.specialize(Tw_b=np.float64), "u"),
        (
            _blas_scatter_targets.specialize(Tw_b=np.float64, accumulate=False),
            "ti",
        ),
        (
            _blas_scatter_targets.specialize(Tw_b=np.float64, accumulate=True),
            "ti",
        ),
    ]:
        sched = Schedule(knl, target="c")
        sched = sched.parallel(sched.loop(par_loop))
        ok, reason = sched.buildable
        assert ok, (knl.name, reason)
        refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
        assert not refuted, f"{knl.name}: REFUTED facts: {refuted}"

    # 2. Fast SIMD-across-boxes 3D separable kernel
    for q in (3, 4, 6):
        sched = list1_separable_3d_const_schedule(q, "<f8", parallel=True, bw=8)
        ok, reason = sched.buildable
        assert ok, (q, reason)
        refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
        assert not refuted, f"sep3d q={q}: REFUTED facts: {refuted}"

    # 3. New block-major / panel-parallel / Walsh butterfly fold kernels
    for kind, extra in [
        ("arrange_blk", ()),
        ("sources_blk", (("n_in", 4),)),
        ("products_direct", (("width", 8),)),
        ("products_indexed_direct", (("width", 8),)),
        ("products_indexed_scatter", (("width", 8),)),
        ("targets_p", (("n_out", 4), ("width", 8))),
        ("finish_p", (("width", 8),)),
        ("octant_butterfly_walsh", (("width", 8),)),
        ("octant_butterfly_walsh_add", (("width", 8),)),
    ]:
        sched = list1_fold_schedule(
            kind, "<f8", target="c", rows=6, sizes=extra
        )
        ok, reason = sched.buildable
        assert ok, (kind, reason)
        refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
        assert not refuted, f"fold {kind}: REFUTED facts: {refuted}"
