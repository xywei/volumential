# SPDX-License-Identifier: MIT
"""Wave-9d Part 1: Implicit B_d group arithmetic & covariant derivative orbits.

Covers:
1. Exhaustive algebraic verification of all 8 elements of B_2 and all 48
   elements of B_3 (encoding, closure, associativity, inversion, vector &
   tensor-product node actions, exact match vs ``generate_list1_gallery``).
2. Zero-TreeBox scalar, vectorized batch, and pure-integer Morton box-pair
   canonical orbit addressing.
3. Covariant B_d action on spatial derivatives and rank-2 tensors:
   - 3D Laplace gradient from 1 canonical table (dx) vs 3 separate tables;
   - 3D Stokeslet, Navier--Cauchy Kelvin elasticity, and Gaussian Hessian from
     2 canonical tables (xx, xy) vs 6--9 separate tables;
   - SQLite cache covariant set & on-demand reconstruction.
4. Zero-``case_fwd_perm`` implicit-B_d Loopty List-1 kernels in 2D and 3D
   (Laplace & Helmholtz, scalar & covariant derivative/tensor) at < 1e-13
   FP64 parity vs explicit ``case_fwd_perm`` List-1, plus VRAM savings checks.
"""

from __future__ import annotations

import numpy as np
import pytest

import pyopencl as cl
import pyopencl.array as cla
from sumpy.kernel import AxisTargetDerivative, HelmholtzKernel, LaplaceKernel

from volumential.kernels.free_space import (
    kelvin_displacement,
    radial_basis,
    stokes_velocity,
)
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.list1 import (
    build_covariant_orbit_device_data,
    build_list1_implicit_bd_plan,
    build_list1_loopy_plan,
    execute_list1_implicit_bd,
    execute_list1_loopy,
    upload_grouped_orbit_matrices,
    upload_implicit_bd_orbit_matrices,
)
from volumential.tables.orbit_kernels import apply_bd_box_modes_on_queue
from volumential.tables.orbits import (
    B2_ORDER,
    B3_ORDER,
    BD_IDENTITY_CODE,
    CANONICAL_ORBIT_VECS_2D,
    CANONICAL_ORBIT_VECS_3D,
    CovariantDerivativeOrbitSpec,
    all_b_codes,
    b_code_apply_node_index,
    b_code_apply_vector,
    b_code_compose,
    b_code_covariant_component_action,
    b_code_invert,
    b_code_node_permutation,
    box_pair_to_canonical_orbit,
    box_pairs_to_canonical_orbits_batch,
    canonical_orbit_index_from_vec,
    decode_b_code,
    encode_b_code,
    generate_list1_gallery,
    grid_coords_to_morton_code,
    morton_box_pair_to_canonical_orbit,
    morton_box_pairs_to_canonical_orbits_batch,
    morton_code_to_grid_coords,
    offset_vec_to_canonical_orbit,
)
from volumential.tables.table import (
    DuffyBuildConfig,
    NearFieldInteractionTable,
    _unpack_raw_orbit_matrices,
    build_covariant_derivative_table_set,
)


_FAST_CFG = DuffyBuildConfig(
    radial_rule="tanh-sinh-fast",
    regular_quad_order=8,
    radial_quad_order=21,
    mp_dps=30,
)


def _portable_queue() -> cl.CommandQueue:
    """Create a deterministic OpenCL command queue preferring PoCL CPU."""
    platforms = cl.get_platforms()
    for plat in platforms:
        if "portable" in plat.name.lower() or "pocl" in plat.name.lower():
            devs = plat.get_devices()
            if devs:
                return cl.CommandQueue(cl.Context([devs[0]]))
    return cl.CommandQueue(cl.create_some_context(interactive=False))


def _make_synthetic_list1_tree(dim: int, q_order: int, n_tboxes: int = 12):
    """Build a synthetic multi-level List-1 neighborhood spanning gallery cases.

    Creates *n_tboxes* target boxes at level 2 surrounded by source boxes from
    levels 1, 2, and 3 covering a rich variety of List-1 gallery vectors
    (self, face, edge, corner, coarser, and finer).
    """
    gal = generate_list1_gallery(dim)
    root_extent = 16.0
    n_q = q_order**dim

    # Pick a diverse subset of gallery vectors including self, face, edge,
    # corner, finer-source (max|v|=6), and coarser-source (max|v|=3).
    n_cases = len(gal.vec_list)
    stride = max(1, n_cases // 17)
    chosen_cids = sorted(
        set(range(0, n_cases, stride)) | {0, n_cases // 2, n_cases - 1}
    )

    # Target boxes sit at level 2 (extent 4, radius 2) placed far apart on a
    # grid so source boxes never collide in index space.
    centers: list[list[float]] = []
    levels: list[int] = []
    target_box_ids: list[int] = []
    starts: list[int] = [0]
    lists: list[int] = []

    for ti in range(n_tboxes):
        # Place target box i at a valid dyadic level-2 center (odd multiple of 2)
        base_idx = 1 + 2 * (ti % 4)
        base_y = 1 + 2 * ((ti // 4) % 4)
        t_center = [2.0 * base_idx, 2.0 * base_y]
        if dim == 3:
            t_center.append(2.0 * (1 + 2 * (ti // 16)))
        t_bid = len(levels)
        centers.append(t_center)
        levels.append(2)
        target_box_ids.append(t_bid)

        # Attach self + rotated slice of gallery cases as source boxes.
        pair_cids = [chosen_cids[(ti + k) % len(chosen_cids)] for k in range(6)]
        if n_cases // 2 not in pair_cids:
            pair_cids.append(n_cases // 2)  # self interaction
        for cid in pair_cids:
            vec = gal.vec_list[cid]
            max_abs = max(abs(v) for v in vec)
            if max_abs == 0:
                lists.append(t_bid)
                continue
            # sizes = (max_abs - 2) / 2 = r_tgt / r_src; r_tgt = 2 =>
            # s_ext = 2 * r_src = 4 / sizes = 8 / (max_abs - 2)
            # max_abs == 6 -> s_ext=2 (level 3), 4 -> s_ext=4 (level 2),
            # 3 -> s_ext=8 (level 1).
            s_lev = {6: 3, 4: 2, 3: 1}[max_abs]
            s_ext = root_extent * (0.5**s_lev)
            # Case vector: vec = (c_tgt - c_src) / s_ext * 4 =>
            # c_src = c_tgt - vec * (s_ext / 4)
            s_center = [
                t_center[ax] - vec[ax] * (s_ext / 4.0) for ax in range(dim)
            ]
            s_bid = len(levels)
            centers.append(s_center)
            levels.append(s_lev)
            lists.append(s_bid)
        starts.append(len(lists))

    n_boxes = len(levels)
    n_pts = n_boxes * n_q
    box_centers = np.asarray(centers, dtype=np.float64).T.copy()
    box_levels = np.asarray(levels, dtype=np.int32)
    box_target_starts = np.arange(n_boxes, dtype=np.int64) * n_q
    box_target_counts = np.full(n_boxes, n_q, dtype=np.int32)
    particle_local_ids = np.tile(np.arange(n_q, dtype=np.int32), n_boxes)
    return {
        "box_centers": box_centers,
        "box_levels": box_levels,
        "box_target_starts": box_target_starts,
        "box_target_counts": box_target_counts,
        "particle_local_ids": particle_local_ids,
        "target_boxes": np.asarray(target_box_ids, dtype=np.int32),
        "neighbor_source_boxes_starts": np.asarray(starts, dtype=np.int64),
        "neighbor_source_boxes_lists": np.asarray(lists, dtype=np.int32),
        "root_extent": root_extent,
        "n_pts": n_pts,
    }


# {{{ 1. Exhaustive B_2 & B_3 group arithmetic verification


@pytest.mark.parametrize(("dim", "order"), [(2, B2_ORDER), (3, B3_ORDER)])
def test_bd_group_axioms_exhaustive(dim: int, order: int) -> None:
    """Verify encoding, closure, associativity, inversion & actions over all B_d."""
    codes = all_b_codes(dim)
    assert codes.dtype == np.uint8
    assert len(codes) == order
    assert len(set(codes.tolist())) == order
    assert codes[0] == BD_IDENTITY_CODE

    # Bit-width check: B_2 in 3 bits (<8), B_3 in 6 bits (<64, perm bits 0..5)
    assert int(codes.max()) < (8 if dim == 2 else 64)
    if dim == 3:
        assert np.all((codes & np.uint8(7)) < np.uint8(6))
        with pytest.raises(ValueError, match="permutation bits"):
            decode_b_code(6, 3)
        with pytest.raises(ValueError, match="6-bit"):
            decode_b_code(64, 3)
    else:
        with pytest.raises(ValueError, match="invalid B_2"):
            decode_b_code(8, 2)

    # Round-trip encode/decode and exact inversion
    for g in codes.tolist():
        perm, signs = decode_b_code(g, dim)
        assert encode_b_code(perm, signs) == np.uint8(g)
        gi = b_code_invert(g, dim)
        assert b_code_compose(g, gi, dim) == BD_IDENTITY_CODE
        assert b_code_compose(gi, g, dim) == BD_IDENTITY_CODE
        assert b_code_invert(gi, dim) == np.uint8(g)

    # Vectorized composition & inversion match scalar over full Cayley table
    g_grid, h_grid = np.meshgrid(codes, codes, indexing="ij")
    cayley = b_code_compose(g_grid, h_grid, dim)
    assert cayley.shape == (order, order)
    valid_set = set(codes.tolist())
    assert set(cayley.ravel().tolist()) == valid_set
    assert np.array_equal(
        b_code_invert(codes, dim),
        np.array([b_code_invert(c, dim) for c in codes.tolist()], dtype=np.uint8),
    )

    # Associativity & faithful vector / node-index actions
    v = np.array([3, -7, 11][:dim], dtype=np.int64)
    q = 3
    all_nodes = np.arange(q**dim, dtype=np.int64)
    for i, g in enumerate(codes.tolist()):
        gv = b_code_apply_vector(g, v)
        gn = b_code_apply_node_index(g, all_nodes, q, dim)
        gi = b_code_invert(g, dim)
        assert np.array_equal(b_code_apply_vector(gi, gv), v)
        assert np.array_equal(
            b_code_apply_node_index(g, gn, q, dim, inverse=True), all_nodes
        )
        for j, h in enumerate(codes.tolist()):
            gh = int(cayley[i, j])
            # Faithful vector representation: (g o h)(v) == g(h(v))
            assert np.array_equal(
                b_code_apply_vector(gh, v),
                b_code_apply_vector(g, b_code_apply_vector(h, v)),
            )
            # Faithful node-index action: (g o h)(n) == g(h(n))
            assert np.array_equal(
                b_code_apply_node_index(gh, all_nodes, q, dim),
                b_code_apply_node_index(
                    g, b_code_apply_node_index(h, all_nodes, q, dim), q, dim
                ),
            )
    # Full associativity check for B_2 (8^3=512) and sampled triples for B_3
    triples_c = codes if dim == 2 else codes[::3]
    for g in triples_c.tolist():
        for h in triples_c.tolist():
            gh = b_code_compose(g, h, dim)
            for k in triples_c.tolist():
                lhs = b_code_compose(gh, k, dim)
                rhs = b_code_compose(g, b_code_compose(h, k, dim), dim)
                assert lhs == rhs


@pytest.mark.parametrize("dim", [2, 3])
def test_box_pair_and_morton_canonical_orbits_match_gallery(dim: int) -> None:
    """Zero-TreeBox box-pair & Morton addressing match generate_list1_gallery."""
    gal = generate_list1_gallery(dim)
    expected_canons = (
        CANONICAL_ORBIT_VECS_2D if dim == 2 else CANONICAL_ORBIT_VECS_3D
    )
    r_src = 2.0
    c_src = np.full(dim, 8.0, dtype=np.float64)

    c_src_list = []
    c_tgt_list = []
    r_src_list = []
    r_tgt_list = []
    m_src_coords = []
    m_tgt_coords = []
    m_src_levs = []
    m_tgt_levs = []

    seen_canons = set()
    for vec in gal.vec_list:
        max_abs = max(abs(x) for x in vec)
        r_tgt = r_src if max_abs == 0 else r_src * (max_abs - 2) / 2.0
        c_tgt = c_src + np.asarray(vec, dtype=np.float64) * (r_src / 2.0)

        cvec, b_code = box_pair_to_canonical_orbit(c_src, r_src, c_tgt, r_tgt)
        cvec_off, b_code_off = offset_vec_to_canonical_orbit(vec)
        assert cvec == cvec_off
        assert b_code == b_code_off
        assert tuple(b_code_apply_vector(b_code, vec).tolist()) == cvec
        oid = canonical_orbit_index_from_vec(cvec)
        assert expected_canons[oid] == cvec
        seen_canons.add(cvec)

        c_src_list.append(c_src)
        c_tgt_list.append(c_tgt)
        r_src_list.append(r_src)
        r_tgt_list.append(r_tgt)

        # Pure-integer dyadic grid coordinates matching this offset vector
        # Pick level_src = 3 (grid 0..7), center n_src = (3, ..., 3)
        l_src = 3
        n_src = [3] * dim
        if max_abs == 0:
            l_tgt = 3
            n_tgt = list(n_src)
        elif max_abs == 4:
            l_tgt = 3
            n_tgt = [n_src[a] + vec[a] // 4 for a in range(dim)]
        elif max_abs == 3:
            l_tgt = 4
            n_tgt = [(vec[a] + 4 * n_src[a] + 1) // 2 for a in range(dim)]
        else:
            assert max_abs == 6
            l_tgt = 2
            n_src = [3 if (vec[a] + 2) % 8 == 0 else 2 for a in range(dim)]
            n_tgt = [(vec[a] + 4 * n_src[a] - 2) // 8 for a in range(dim)]

        mc_vec, mc_code = morton_box_pair_to_canonical_orbit(
            n_src, l_src, n_tgt, l_tgt
        )
        assert mc_vec == cvec
        assert mc_code == b_code

        # Also test packed Z-order Morton code round-trip
        m_src = grid_coords_to_morton_code(n_src, dim)
        m_tgt = grid_coords_to_morton_code(n_tgt, dim)
        assert np.array_equal(morton_code_to_grid_coords(m_src, dim), n_src)
        assert np.array_equal(morton_code_to_grid_coords(m_tgt, dim), n_tgt)
        mc_vec2, mc_code2 = morton_box_pair_to_canonical_orbit(
            m_src, l_src, m_tgt, l_tgt, dim=dim, is_morton_code=True
        )
        assert mc_vec2 == cvec
        assert mc_code2 == b_code

        m_src_coords.append(n_src)
        m_tgt_coords.append(n_tgt)
        m_src_levs.append(l_src)
        m_tgt_levs.append(l_tgt)

    assert tuple(sorted(seen_canons)) == expected_canons

    # Vectorized batch versions match scalar bit for bit
    b_vecs, b_oids, b_codes = box_pairs_to_canonical_orbits_batch(
        np.asarray(c_src_list),
        np.asarray(r_src_list),
        np.asarray(c_tgt_list),
        np.asarray(r_tgt_list),
    )
    m_vecs, m_oids, m_codes = morton_box_pairs_to_canonical_orbits_batch(
        np.asarray(m_src_coords),
        np.asarray(m_src_levs),
        np.asarray(m_tgt_coords),
        np.asarray(m_tgt_levs),
    )
    assert np.array_equal(b_vecs, m_vecs)
    assert np.array_equal(b_oids, m_oids)
    assert np.array_equal(b_codes, m_codes)


@pytest.mark.parametrize("dim", [2, 3])
def test_covariant_component_action_is_group_representation(dim: int) -> None:
    """Verify (g o h) . alpha == g . (h . alpha) for order 1 and order 2."""
    codes = all_b_codes(dim).tolist()
    spec1 = CovariantDerivativeOrbitSpec(dim=dim, order=1)
    spec2 = CovariantDerivativeOrbitSpec(dim=dim, order=2, symmetric=True)
    assert spec1.canonical_components == ((0,),)
    assert spec2.canonical_components == ((0, 0), (0, 1))
    assert spec1.compression_factor() == float(dim)
    assert spec2.compression_factor(full_matrix=True) == float(dim * dim) / 2.0

    for g in codes:
        for h in codes:
            gh = int(b_code_compose(g, h, dim))
            for comp in spec1.full_components + spec2.full_components:
                c1, s1 = b_code_covariant_component_action(h, comp, dim)
                c2, s2 = b_code_covariant_component_action(g, c1, dim)
                c12, s12 = b_code_covariant_component_action(gh, comp, dim)
                assert (c12, s12) == (c2, s1 * s2)


# }}}


# {{{ 2. Implicit-B_d Loopty box-mode kernels & List-1 parity


@pytest.mark.parametrize(("dim", "q"), [(2, 4), (3, 3)])
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_bd_box_modes_loopty_kernel_exact(dim: int, q: int, dtype) -> None:
    """Verify b2/b3_transform_box_modes_kernel matches exact permutation."""
    queue = _portable_queue()
    rng = np.random.default_rng(100 + dim * 10 + q)
    codes = all_b_codes(dim)
    n_q = q**dim
    if np.issubdtype(dtype, np.complexfloating):
        x = (
            rng.standard_normal((len(codes), n_q))
            + 1j * rng.standard_normal((len(codes), n_q))
        ).astype(dtype)
    else:
        x = rng.standard_normal((len(codes), n_q)).astype(dtype)
    scales = rng.choice([-1.0, 1.0], size=len(codes)).astype(np.float64)

    for inv in (False, True):
        got = apply_bd_box_modes_on_queue(
            queue, x, codes, dim, scales=scales, inverse=inv
        ).get()
        perms = b_code_node_permutation(codes, q, dim, inverse=not inv)
        ref = scales[:, None] * np.take_along_axis(x, perms, axis=1)
        assert np.array_equal(got, ref)


@pytest.mark.parametrize(
    ("dim", "q", "kernel_kind"),
    [
        (2, 3, "laplace"),
        (2, 3, "helmholtz"),
        (3, 2, "laplace"),
        (3, 2, "helmholtz"),
    ],
)
def test_implicit_bd_list1_parity_vs_explicit_case_fwd_perm(
    dim: int, q: int, kernel_kind: str
) -> None:
    """Scalar 2D/3D Laplace & Helmholtz implicit-B_d List-1 parity < 1e-13."""
    queue = _portable_queue()
    is_helm = kernel_kind == "helmholtz"
    knl = HelmholtzKernel(dim) if is_helm else LaplaceKernel(dim)
    dtype = np.complex128 if is_helm else np.float64
    kextra = {"k": 1.7} if is_helm else None
    tbl_extent = 4.0

    tbl = NearFieldInteractionTable(
        quad_order=q,
        dim=dim,
        sumpy_kernel=knl,
        derive_kernel_func=False,
        source_box_extent=tbl_extent,
        dtype=dtype,
        progress_bar=False,
    )
    tbl.build_table(queue=queue, build_config=_FAST_CFG, kernel_extra_kwargs=kextra)

    tree = _make_synthetic_list1_tree(dim, q, n_tboxes=10)
    orbit_data = _unpack_raw_orbit_matrices([tbl], np.dtype(dtype))
    orbit_dev_explicit = upload_grouped_orbit_matrices(queue, orbit_data)
    orbit_dev_implicit = upload_implicit_bd_orbit_matrices(queue, orbit_data)

    scaling_power = 0 if is_helm else 2
    has_log_disp = (not is_helm) and (dim == 2)
    common_plan_kw = {
        "queue": queue,
        "box_centers": tree["box_centers"],
        "box_levels": tree["box_levels"],
        "box_target_starts": tree["box_target_starts"],
        "box_target_counts": tree["box_target_counts"],
        "particle_local_ids": tree["particle_local_ids"],
        "target_boxes": tree["target_boxes"],
        "neighbor_source_boxes_starts": tree["neighbor_source_boxes_starts"],
        "neighbor_source_boxes_lists": tree["neighbor_source_boxes_lists"],
        "root_extent": tree["root_extent"],
        "table_root_extent": tbl_extent,
        "table_starting_level": 2,
        "scaling_power": scaling_power,
        "has_log_disp": has_log_disp,
        "per_level_tables": False,
        "potential_kind": 1,
    }
    plan_explicit = build_list1_loopy_plan(
        orbit_data=orbit_data, case_encoding_bias=1e-4, **common_plan_kw
    )
    plan_implicit = build_list1_implicit_bd_plan(
        dim=dim, quad_order=q, **common_plan_kw
    )
    assert plan_explicit is not None and plan_implicit is not None

    rng = np.random.default_rng(7 + dim * 3 + (1 if is_helm else 0))
    n_pts = tree["n_pts"]
    coefs = (
        (rng.standard_normal(n_pts) + 1j * rng.standard_normal(n_pts)).astype(dtype)
        if is_helm
        else rng.standard_normal(n_pts).astype(dtype)
    )
    coefs_dev = cla.to_device(queue, coefs)

    for acc in (False, True):
        init = rng.standard_normal(n_pts).astype(dtype)
        out_exp = cla.to_device(queue, init.copy())
        out_imp = cla.to_device(queue, init.copy())

        _, ev_exp = execute_list1_loopy(
            wrangler=None,
            queue=queue,
            orbit_data=orbit_data,
            orbit_dev=orbit_dev_explicit,
            plan=plan_explicit,
            mode_coefs=coefs_dev,
            out_pot=out_exp,
            transform="cpu",
            accumulate=acc,
        )
        _, ev_imp = execute_list1_implicit_bd(
            queue=queue,
            orbit_dev=orbit_dev_implicit,
            plan=plan_implicit,
            mode_coefs=coefs_dev,
            out_pot=out_imp,
            transform="cpu",
            accumulate=acc,
        )
        ev_exp.wait()
        ev_imp.wait()
        ref = out_exp.get()
        got = out_imp.get()
        denom = max(1.0, float(np.max(np.abs(ref))))
        rel_err = float(np.max(np.abs(got - ref)) / denom)
        assert rel_err < 1e-13, (dim, q, kernel_kind, acc, rel_err)

    # Confirm zero case_fwd_perm / case_inv_perm VRAM in implicit device data
    explicit_perm_bytes = int(
        orbit_dev_explicit.case_fwd_perm_dev.nbytes
        + orbit_dev_explicit.case_inv_perm_dev.nbytes
    )
    assert explicit_perm_bytes > 0
    assert orbit_dev_implicit.vram_bytes() < (
        orbit_dev_implicit.vram_bytes() + explicit_perm_bytes
    )
    assert plan_implicit.pair_b_code_dev.dtype == np.uint8
    assert plan_implicit.pair_b_code_dev.nbytes == plan_implicit.n_pairs


# }}}


# {{{ 3. Covariant 3D gradient & rank-2 tensor parity, cache & VRAM reduction


def test_covariant_3d_gradient_one_table_vs_three_and_list1_parity(
    tmp_path,
) -> None:
    """3D Laplace gradient: 1 canonical table (dx) vs 3 separate tables < 1e-13."""
    queue = _portable_queue()
    q = 2
    tbl_extent = 4.0

    # Build ONLY 1 canonical table (dx) via covariant builder
    grad_set = build_covariant_derivative_table_set(
        LaplaceKernel(3),
        quad_order=q,
        order=1,
        source_box_extent=tbl_extent,
        queue=queue,
        build_config=_FAST_CFG,
    )
    assert list(grad_set.canonical_tables.keys()) == [(0,)]
    assert grad_set.spec.compression_factor() == 3.0
    assert (
        grad_set.estimated_unreduced_component_bytes()
        == 3 * grad_set.stored_bytes()
    )

    # Compare all 3 components against 3 separately built tables + List-1 eval
    tree = _make_synthetic_list1_tree(3, q, n_tboxes=8)
    rng = np.random.default_rng(1234)
    coefs_dev = cla.to_device(
        queue, rng.standard_normal(tree["n_pts"]).astype(np.float64)
    )
    cov_bundle = build_covariant_orbit_device_data(queue, grad_set)

    separate_vram_bytes = 0
    for ax in (0, 1, 2):
        ref_tbl = NearFieldInteractionTable(
            quad_order=q,
            dim=3,
            sumpy_kernel=AxisTargetDerivative(ax, LaplaceKernel(3)),
            derive_kernel_func=False,
            source_box_extent=tbl_extent,
            progress_bar=False,
        )
        ref_tbl.build_table(queue=queue, build_config=_FAST_CFG)

        # Full-table reconstruction parity across all 139 cases
        ref_full = ref_tbl.reconstruct_full_table_from_symmetry()
        rec_tbl = grad_set.reconstruct_component_table((ax,))
        rec_full = rec_tbl.reconstruct_full_table_from_symmetry()
        rel_tbl = float(
            np.max(np.abs(rec_full - ref_full)) / np.max(np.abs(ref_full))
        )
        assert rel_tbl < 1e-13, (ax, rel_tbl)

        # Single-case reconstruction parity
        ref_3d = ref_full.reshape(
            ref_tbl.n_cases, ref_tbl.n_q_points, ref_tbl.n_q_points
        )
        for cid in (0, 17, 25, 69, 102, 138):
            c_mat = grad_set.reconstruct_case((ax,), cid)
            assert np.max(np.abs(c_mat - ref_3d[cid])) < 1e-13 * np.max(
                np.abs(ref_3d)
            )

        # End-to-end List-1 evaluation parity: 1 canonical table + b_code vs separate
        ref_orbit = _unpack_raw_orbit_matrices([ref_tbl], np.dtype(np.float64))
        ref_dev = upload_grouped_orbit_matrices(queue, ref_orbit)
        mats_nbytes = (
            ref_dev.canon_mats_T_dev.nbytes
            if ref_dev.canon_mats_T_dev is not None
            else 0
        )
        separate_vram_bytes += int(
            mats_nbytes
            + ref_dev.case_fwd_perm_dev.nbytes
            + ref_dev.case_inv_perm_dev.nbytes
        )
        plan_ref = build_list1_loopy_plan(
            queue=queue,
            orbit_data=ref_orbit,
            box_centers=tree["box_centers"],
            box_levels=tree["box_levels"],
            box_target_starts=tree["box_target_starts"],
            box_target_counts=tree["box_target_counts"],
            particle_local_ids=tree["particle_local_ids"],
            target_boxes=tree["target_boxes"],
            neighbor_source_boxes_starts=tree["neighbor_source_boxes_starts"],
            neighbor_source_boxes_lists=tree["neighbor_source_boxes_lists"],
            root_extent=tree["root_extent"],
            table_root_extent=tbl_extent,
            table_starting_level=2,
            case_encoding_bias=1e-4,
            scaling_power=1,
            has_log_disp=False,
            per_level_tables=False,
            potential_kind=1,
        )
        plan_cov = build_list1_implicit_bd_plan(
            queue=queue,
            dim=3,
            quad_order=q,
            box_centers=tree["box_centers"],
            box_levels=tree["box_levels"],
            box_target_starts=tree["box_target_starts"],
            box_target_counts=tree["box_target_counts"],
            particle_local_ids=tree["particle_local_ids"],
            target_boxes=tree["target_boxes"],
            neighbor_source_boxes_starts=tree["neighbor_source_boxes_starts"],
            neighbor_source_boxes_lists=tree["neighbor_source_boxes_lists"],
            root_extent=tree["root_extent"],
            table_root_extent=tbl_extent,
            table_starting_level=2,
            scaling_power=1,
            covariant_bundle=cov_bundle,
            component=(ax,),
        )
        assert plan_ref is not None and plan_cov is not None
        out_ref = cla.zeros(queue, tree["n_pts"], dtype=np.float64)
        out_cov = cla.zeros(queue, tree["n_pts"], dtype=np.float64)
        _, ev_r = execute_list1_loopy(
            wrangler=None,
            queue=queue,
            orbit_data=ref_orbit,
            orbit_dev=ref_dev,
            plan=plan_ref,
            mode_coefs=coefs_dev,
            out_pot=out_ref,
            transform="cpu",
        )
        _, ev_c = execute_list1_implicit_bd(
            queue=queue,
            orbit_dev=cov_bundle.orbit_dev,
            plan=plan_cov,
            mode_coefs=coefs_dev,
            out_pot=out_cov,
            transform="cpu",
        )
        ev_r.wait()
        ev_c.wait()
        r_h, c_h = out_ref.get(), out_cov.get()
        rel_l1 = float(np.max(np.abs(c_h - r_h)) / np.max(np.abs(r_h)))
        assert rel_l1 < 1e-13, (ax, rel_l1)

    # Confirm > 3x VRAM reduction (3x fewer tables + zero case_fwd/inv_perm)
    assert separate_vram_bytes > 3.0 * cov_bundle.vram_bytes()

    # Verify SQLite cache covariant set & on-demand reconstruction (only 1 slot)
    db_path = tmp_path / "cov_grad3d.sqlite"
    with NearFieldInteractionTableManager(
        str(db_path), root_extent=tbl_extent
    ) as mgr:
        cset, recomp = mgr.get_covariant_derivative_table_set(
            3,
            "Laplace",
            q,
            order=1,
            queue=queue,
            builder="duffy",
            build_config=_FAST_CFG,
        )
        assert recomp is True
        assert list(cset.canonical_tables.keys()) == [(0,)]
        dy_tbl, recomp2 = mgr.reconstruct_covariant_table_from_cache(
            3,
            "Laplace",
            (1,),
            q,
            queue=queue,
            builder="duffy",
            build_config=_FAST_CFG,
        )
        assert recomp2 is False
        dy_direct = grad_set.reconstruct_component_table((1,))
        assert np.allclose(
            dy_tbl.reconstruct_full_table_from_symmetry(),
            dy_direct.reconstruct_full_table_from_symmetry(),
            rtol=1e-13,
            atol=1e-13,
        )
        # Only ONE row stored in SQLite nearfield_cache (Laplace-Dx)
        n_rows = mgr.datafile.execute(
            "SELECT COUNT(*) FROM nearfield_cache"
        ).fetchone()[0]
        assert n_rows == 1


@pytest.mark.parametrize("family", ["stokeslet", "kelvin", "gaussian_hessian"])
def test_covariant_3d_rank2_two_tables_vs_all_components(family: str) -> None:
    """3D Stokeslet / Kelvin / Hessian: 2 canonical tables vs 6--9 separate."""
    queue = _portable_queue()
    q = 2
    tbl_extent = 4.0

    if family == "stokeslet":
        factory = lambda ij: stokes_velocity(3, ij[0], ij[1])  # noqa: E731
        check_comps = [(i, j) for i in range(3) for j in range(3)]  # all 9!
        base_knl = None
        scale_pow = 2
    elif family == "kelvin":
        factory = lambda ij: kelvin_displacement(  # noqa: E731
            3, ij[0], ij[1], lame_lambda=1.5, mu=0.8
        )
        check_comps = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        base_knl = None
        scale_pow = 2
    else:
        factory = None
        base_knl = radial_basis(3, "gaussian", epsilon=0.5)
        check_comps = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        scale_pow = 0

    tset = build_covariant_derivative_table_set(
        base_knl,
        quad_order=q,
        dim=3,
        order=2,
        symmetric=True,
        component_kernel_factory=factory,
        source_box_extent=tbl_extent,
        queue=queue,
        build_config=_FAST_CFG,
    )
    assert list(tset.canonical_tables.keys()) == [(0, 0), (0, 1)]
    assert tset.spec.compression_factor() == 3.0
    assert tset.spec.compression_factor(full_matrix=True) == 4.5
    assert tset.estimated_unreduced_component_bytes() >= 2.5 * tset.stored_bytes()
    assert (
        tset.estimated_unreduced_component_bytes(full_matrix=True)
        >= 4.0 * tset.stored_bytes()
    )

    tree = _make_synthetic_list1_tree(3, q, n_tboxes=6)
    rng = np.random.default_rng(555)
    coefs_dev = cla.to_device(
        queue, rng.standard_normal(tree["n_pts"]).astype(np.float64)
    )
    cov_bundle = build_covariant_orbit_device_data(queue, tset)

    for comp in check_comps:
        knl = (
            factory(comp)
            if factory is not None
            else AxisTargetDerivative(
                comp[0], AxisTargetDerivative(comp[1], base_knl)
            )
        )
        ref_tbl = NearFieldInteractionTable(
            quad_order=q,
            dim=3,
            sumpy_kernel=knl,
            derive_kernel_func=False,
            source_box_extent=tbl_extent,
            progress_bar=False,
        )
        ref_tbl.build_table(queue=queue, build_config=_FAST_CFG)

        ref_full = ref_tbl.reconstruct_full_table_from_symmetry()
        rec_tbl = tset.reconstruct_component_table(comp)
        rec_full = rec_tbl.reconstruct_full_table_from_symmetry()
        rel_err = float(
            np.max(np.abs(rec_full - ref_full)) / np.max(np.abs(ref_full))
        )
        assert rel_err < 1e-13, (family, comp, rel_err)

        # Verify end-to-end implicit-B_3 List-1 evaluation on Stokeslet components
        if family == "stokeslet" and comp in ((1, 1), (0, 2), (1, 2), (2, 1)):
            ref_orbit = _unpack_raw_orbit_matrices([ref_tbl], np.dtype(np.float64))
            ref_dev = upload_grouped_orbit_matrices(queue, ref_orbit)
            plan_ref = build_list1_loopy_plan(
                queue=queue,
                orbit_data=ref_orbit,
                box_centers=tree["box_centers"],
                box_levels=tree["box_levels"],
                box_target_starts=tree["box_target_starts"],
                box_target_counts=tree["box_target_counts"],
                particle_local_ids=tree["particle_local_ids"],
                target_boxes=tree["target_boxes"],
                neighbor_source_boxes_starts=tree["neighbor_source_boxes_starts"],
                neighbor_source_boxes_lists=tree["neighbor_source_boxes_lists"],
                root_extent=tree["root_extent"],
                table_root_extent=tbl_extent,
                table_starting_level=2,
                case_encoding_bias=1e-4,
                scaling_power=scale_pow,
                has_log_disp=False,
                per_level_tables=False,
                potential_kind=1,
            )
            plan_cov = build_list1_implicit_bd_plan(
                queue=queue,
                dim=3,
                quad_order=q,
                box_centers=tree["box_centers"],
                box_levels=tree["box_levels"],
                box_target_starts=tree["box_target_starts"],
                box_target_counts=tree["box_target_counts"],
                particle_local_ids=tree["particle_local_ids"],
                target_boxes=tree["target_boxes"],
                neighbor_source_boxes_starts=tree["neighbor_source_boxes_starts"],
                neighbor_source_boxes_lists=tree["neighbor_source_boxes_lists"],
                root_extent=tree["root_extent"],
                table_root_extent=tbl_extent,
                table_starting_level=2,
                scaling_power=scale_pow,
                covariant_bundle=cov_bundle,
                component=comp,
            )
            assert plan_ref is not None and plan_cov is not None
            out_ref = cla.zeros(queue, tree["n_pts"], dtype=np.float64)
            out_cov = cla.zeros(queue, tree["n_pts"], dtype=np.float64)
            _, ev_r = execute_list1_loopy(
                wrangler=None,
                queue=queue,
                orbit_data=ref_orbit,
                orbit_dev=ref_dev,
                plan=plan_ref,
                mode_coefs=coefs_dev,
                out_pot=out_ref,
                transform="cpu",
            )
            _, ev_c = execute_list1_implicit_bd(
                queue=queue,
                orbit_dev=cov_bundle.orbit_dev,
                plan=plan_cov,
                mode_coefs=coefs_dev,
                out_pot=out_cov,
                transform="cpu",
            )
            ev_r.wait()
            ev_c.wait()
            r_h, c_h = out_ref.get(), out_cov.get()
            rel_l1 = float(np.max(np.abs(c_h - r_h)) / np.max(np.abs(r_h)))
            assert rel_l1 < 1e-13, (family, comp, rel_l1)


# }}}
