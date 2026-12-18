# SPDX-License-Identifier: MIT
"""Wave-6 high-order 3D PDE-conforming tests: double-buffered streamed List-1,
orbit-by-orbit table compression, and memory-lean ``sumpy_pde`` execution.
"""

from __future__ import annotations

import numpy as np
import pytest

import pyopencl as cl
import pyopencl.array as cla
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sknl

from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm.pde_conforming.config import PDEConformingConfig
from volumential.fmm.pde_conforming.kernels import (
    build_pde_list1_stream_plan,
    run_streamed_list1,
    run_verify_canonical_weights,
)
from volumential.fmm.sumpy import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


def _rand_arr(rng: np.random.Generator, shape: tuple[int, ...], dtype) -> np.ndarray:
    """Return a contiguous random float64 or complex128 array."""
    arr = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        arr = arr + 1j * rng.standard_normal(shape)
    return np.ascontiguousarray(arr, dtype=dtype)


# {{{ 1. Config & streamed List-1 kernel unit tests


def test_list1_stream_threshold_config_validation() -> None:
    """Validate ``list1_stream_threshold_bytes`` on :class:`PDEConformingConfig`."""
    assert PDEConformingConfig().list1_stream_threshold_bytes == 128 * 1024 * 1024
    cfg0 = PDEConformingConfig(list1_stream_threshold_bytes=0)
    assert cfg0.list1_stream_threshold_bytes == 0
    cfg1 = PDEConformingConfig(list1_stream_threshold_bytes=1)
    assert cfg1.list1_stream_threshold_bytes == 1
    with pytest.raises(TypeError, match="list1_stream_threshold_bytes"):
        PDEConformingConfig(list1_stream_threshold_bytes=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="list1_stream_threshold_bytes"):
        PDEConformingConfig(list1_stream_threshold_bytes=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="list1_stream_threshold_bytes"):
        PDEConformingConfig(list1_stream_threshold_bytes=-1)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("with_duplicate_tbox_cases", [False, True])
def test_streamed_list1_kernel_matches_reference(
    dtype, with_duplicate_tbox_cases: bool
) -> None:
    """Streamed List-1 matches NumPy < 1e-13 across CPU, GPU tiled, and GPU flat.

    Covers empty rows, non-multiple of ``tile_b``, 2D Laplace displacement sum,
    and symmetry-folded cases where multiple neighbors of the same target box
    share one compressed ``case_id`` (partitioned into conflict-free rounds).
    """
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(202612 if dtype == np.float64 else 202613)

    n_active = 41
    n_tboxes = 37  # Prime so never divisible by tile_b=8
    n_src = 45
    n_tgt = 73
    n_cases = 5 if with_duplicate_tbox_cases else 13

    counts = rng.choice([0, 1, 3, 7, 11], size=n_tboxes).astype(np.int32)
    counts[0] = 0
    counts[1] = 11
    starts = np.zeros(n_tboxes + 1, dtype=np.int32)
    np.cumsum(counts, out=starts[1:])
    n_pairs = int(starts[-1])

    pair_sbox = rng.integers(0, n_active, size=n_pairs, dtype=np.int32)
    if with_duplicate_tbox_cases:
        # Force many duplicate (tbox, case_id) collisions within each case_id.
        pair_cid = rng.integers(0, n_cases, size=n_pairs, dtype=np.int32)
        pair_cid[starts[1] : starts[1] + 5] = 0
    else:
        # Distinct case_id per target box (standard non-folded geometry).
        cids_list: list[int] = []
        for ti in range(n_tboxes):
            cids_list.extend(
                rng.choice(n_cases, size=int(counts[ti]), replace=False).tolist()
            )
        pair_cid = np.asarray(cids_list, dtype=np.int32)

    pair_scale = _rand_arr(rng, (n_pairs,), dtype)
    src_l2 = _rand_arr(rng, (n_active, n_src), dtype)
    t_cases_t = _rand_arr(rng, (n_cases, n_src, n_tgt), dtype)
    box_disp = _rand_arr(rng, (n_active,), dtype)

    ref = np.zeros((n_tboxes, n_tgt), dtype=dtype)
    for ti in range(n_tboxes):
        for p in range(starts[ti], starts[ti + 1]):
            ref[ti] += pair_scale[p] * (
                src_l2[pair_sbox[p]] @ t_cases_t[pair_cid[p]]
            )
            ref[ti, 0] += box_disp[pair_sbox[p]]

    src_dev = cla.to_device(queue, src_l2)
    starts_dev = cla.to_device(queue, starts)
    sbox_dev = cla.to_device(queue, pair_sbox)
    disp_dev = cla.to_device(queue, box_disp)

    plan_cpu = build_pde_list1_stream_plan(
        queue, starts, pair_sbox, pair_cid, pair_scale, tile_b=1
    )
    plan_gpu = build_pde_list1_stream_plan(
        queue, starts, pair_sbox, pair_cid, pair_scale, tile_b=8
    )
    if with_duplicate_tbox_cases:
        assert len(plan_cpu.steps) > n_cases
        assert len(plan_gpu.steps) > n_cases

    # Verify CPU, GPU tiled (padded u_H), and GPU flat (unpadded u_H) paths.
    for tf, splan, use_pad in (
        ("cpu", plan_cpu, False),
        ("gpu", plan_gpu, True),
        ("gpu", plan_gpu, False),
    ):
        nrows = n_tboxes + (splan.pad_rows if use_pad else 0)
        u_full = cla.to_device(queue, _rand_arr(rng, (nrows, n_tgt), dtype))
        evt = run_streamed_list1(
            queue,
            src_dev,
            t_cases_t,
            splan,
            u_full,
            box_disp_mass_dev=disp_dev,
            csr_starts_dev=starts_dev,
            pair_sbox_dev=sbox_dev,
            n_pairs=n_pairs,
            transform=tf,
        )
        evt.wait()
        got = u_full[:n_tboxes].get(queue=queue)
        rel_err = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1.0)
        assert rel_err < 1e-13, f"tf={tf} use_pad={use_pad} rel_err={rel_err:.3e}"


def test_streamed_list1_zero_pairs_and_strided_view() -> None:
    """Zero pairs zero out ``u_H``, and strided views preserve untouched columns."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)

    n_tboxes, n_src, n_tgt = 4, 5, 3
    src_dev = cla.to_device(queue, np.ones((2, n_src), dtype=np.float64))
    t_cases_t = np.ones((1, n_src, n_tgt), dtype=np.float64)

    empty_plan = build_pde_list1_stream_plan(
        queue,
        np.zeros(n_tboxes + 1, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
        tile_b=4,
    )
    u_zero = cla.to_device(queue, np.full((n_tboxes, n_tgt), 9.0, dtype=np.float64))
    run_streamed_list1(
        queue, src_dev, t_cases_t, empty_plan, u_zero, transform="gpu"
    ).wait()
    np.testing.assert_array_equal(u_zero.get(queue=queue), 0.0)

    # Strided 1-column view: column 1 must stay untouched.
    starts_1 = np.array([0, 0, 1], dtype=np.int32)
    splan_1 = build_pde_list1_stream_plan(
        queue,
        starts_1,
        np.array([0], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([2.0], dtype=np.float64),
        tile_b=1,
    )
    backing = cla.to_device(
        queue, np.array([[7.0, 99.0], [8.0, 88.0]], dtype=np.float64)
    )
    t_1col = np.ones((1, n_src, 1), dtype=np.float64)
    run_streamed_list1(
        queue, src_dev, t_1col, splan_1, backing[:, :1], transform="gpu"
    ).wait()
    got = backing.get(queue=queue)
    np.testing.assert_allclose(got[:, 0], [0.0, 10.0])
    np.testing.assert_allclose(got[:, 1], [99.0, 88.0])


# }}}


# {{{ 2. Canonical weight verification kernel unit test


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("tf", ["cpu", "gpu"])
def test_verify_canonical_weights_zero_temp_kernel(dtype, tf: str) -> None:
    """Zero-temp ``run_verify_canonical_weights`` accepts exact and rejects bad."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    rng = np.random.default_rng(77)

    n_act, n_q = 12, 27
    n_pts = n_act * n_q + 5  # Include 5 inactive padding points
    gidx = rng.permutation(n_pts)[: n_act * n_q].astype(np.int32).reshape(n_act, n_q)
    w_unit = rng.uniform(0.05, 0.5, size=n_q)
    vols = rng.uniform(0.1, 2.0, size=n_act)

    src_f = _rand_arr(rng, (n_pts,), dtype)
    src_w = np.zeros(n_pts, dtype=dtype)
    for b in range(n_act):
        src_w[gidx[b]] = src_f[gidx[b]] * (vols[b] * w_unit)

    gidx_dev = cla.to_device(queue, gidx)
    inv_w_dev = cla.to_device(queue, np.ascontiguousarray(1.0 / w_unit))
    inv_v_dev = cla.to_device(queue, np.ascontiguousarray(1.0 / vols))
    src_f_dev = cla.to_device(queue, src_f)
    src_w_dev = cla.to_device(queue, src_w)

    diff_ok, ref_ok = run_verify_canonical_weights(
        queue, src_w_dev, src_f_dev, gidx_dev, inv_w_dev, inv_v_dev, transform=tf
    )
    assert ref_ok > 0.0
    assert diff_ok <= 1e-13 * max(ref_ok, 1.0)

    # Perturb a single active entry and confirm rejection
    src_w_bad = src_w.copy()
    src_w_bad[gidx[3, 5]] += 1e-4
    diff_bad, _ = run_verify_canonical_weights(
        queue,
        cla.to_device(queue, src_w_bad),
        src_f_dev,
        gidx_dev,
        inv_w_dev,
        inv_v_dev,
        transform=tf,
    )
    assert diff_bad > 1e-5


# }}}


# {{{ 3. End-to-end FMM parity (streamed vs resident, orbit-by-orbit, memory-lean)


@pytest.mark.parametrize(
    ("dim", "q_order", "level", "adaptive", "knl_name", "knl", "kextra", "out_knls"),
    [
        (2, 4, 2, False, "Laplace2D", sknl.LaplaceKernel(2), {}, None),
        (
            2,
            4,
            2,
            False,
            "Helmholtz2D",
            sknl.HelmholtzKernel(2, helmholtz_k_name="k"),
            {"k": 1.6},
            None,
        ),
        (3, 3, 2, False, "Laplace3D", sknl.LaplaceKernel(3), {}, None),
        (3, 3, 2, True, "Laplace3DAdapt", sknl.LaplaceKernel(3), {}, None),
        (
            3,
            3,
            2,
            False,
            "Helmholtz3D",
            sknl.HelmholtzKernel(3, helmholtz_k_name="k"),
            {"k": 1.4},
            None,
        ),
        (
            3,
            3,
            2,
            False,
            "Laplace3DGrad",
            sknl.LaplaceKernel(3),
            {},
            [
                sknl.LaplaceKernel(3),
                sknl.AxisTargetDerivative(0, sknl.LaplaceKernel(3)),
            ],
        ),
    ],
)
def test_end_to_end_streamed_vs_resident_and_lean_invariants(
    tmp_path,
    dim: int,
    q_order: int,
    level: int,
    adaptive: bool,
    knl_name: str,
    knl,
    kextra: dict,
    out_knls,
) -> None:
    """Forced streaming (threshold=1 B) matches resident < 1e-13 across cases.

    Also verifies:
    - Orbit-by-orbit compression never materializes ``grouped_orbit_matrices``.
    - Streamed engine keeps ``table_device_bytes == 0``.
    - Lean engine eliminates ``_inv_w_tree_dev`` / ``_active_src_mask_dev``,
      shares ``_tgt_gidx_c_dev is _box_gidx_c_dev``, skips homogeneous
      ``_tgt_gidx_by_lev_dev``, and frees held pool blocks after FMM.
    """
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    a, b = -1.0, 1.0
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q_order, level, a=a, b=b, queue=queue)
    if adaptive:
        ctrs = mesh.get_cell_centers()
        r = np.linalg.norm(ctrs, axis=1)
        mesh.update_mesh(
            -r, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0
        )
    _, q_w, tree, trav = build_geometry_info(
        ctx, queue, dim, q_order, mesh, a=a, b=b
    )

    dtype = np.complex128 if knl.is_complex_valued else np.float64
    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_w6_{knl_name}.sqlite"),
        root_extent=2.0,
        dtype=dtype,
        queue=queue,
    )
    build_cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=10 if dim == 2 else 6,
        radial_quad_order=21 if dim == 2 else 11,
    )
    eval_knls = out_knls if out_knls is not None else [knl]
    leaf_level = int(tree.nlevels) - 1
    tables_arg = {}
    for ek in eval_knls:
        tbl, _ = tm.get_table(
            dim,
            repr(ek),
            q_order=q_order,
            sumpy_knl=ek,
            source_box_level=leaf_level,
            queue=queue,
            build_config=build_cfg,
            **kextra,
        )
        tables_arg[repr(ek)] = tbl

    ti = FPNDSumpyTreeIndependentDataForWrangler(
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
        target_kernels=eval_knls,
    )

    rng = np.random.default_rng(2026)
    n_pts = int(tree.nsources)
    density = _rand_arr(rng, (n_pts,), dtype)
    q_w_host = q_w.get(queue=queue)
    src_weights = cla.to_device(
        queue, np.ascontiguousarray(density * q_w_host, dtype=dtype)
    )
    mode_coefs = cla.to_device(queue, np.ascontiguousarray(density, dtype=dtype))

    # Resident reference (CPU)
    w_res = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        dtype,
        lambda *_: 6 if dim == 3 else 8,
        tables_arg,
        q_order,
        kernel_extra_kwargs=kextra,
        pde_conforming=PDEConformingConfig(
            enabled=True,
            transform="cpu",
            list1_stream_threshold_bytes=128 * 1024 * 1024,
        ),
    )
    eng_res = w_res._pde_conforming_engine
    assert eng_res is not None and eng_res.ensure_ready()
    assert eng_res.uses_streamed_list1 is False
    assert eng_res.table_device_bytes == eng_res.table_bytes > 0

    # Orbit-by-orbit compression must NOT materialize full grouped_orbit_matrices!
    for payload in w_res._nearfield_device_payload_cache.values():
        assert "grouped_orbit_matrices" not in payload
        assert "orbit_metadata" in payload

    # Lean O(N) device buffer invariants
    assert not hasattr(eng_res, "_inv_w_tree_dev")
    assert not hasattr(eng_res, "_active_src_mask_dev")
    assert eng_res._tgt_gidx_c_dev is eng_res._box_gidx_c_dev
    if eng_res.is_homogeneous:
        assert eng_res._tgt_gidx_by_lev_dev == {}

    pot_res = [
        p.get(queue=queue)
        for p in drive_volume_fmm(trav, w_res, src_weights, mode_coefs)
    ]
    assert eng_res._mem_pool.held_blocks == 0

    # Forced streaming (list1_stream_threshold_bytes=1) on both CPU & GPU transforms
    for tf in ("cpu", "gpu"):
        w_str = FPNDSumpyExpansionWrangler(
            ti,
            queue,
            trav,
            dtype,
            lambda *_: 6 if dim == 3 else 8,
            tables_arg,
            q_order,
            kernel_extra_kwargs=kextra,
            pde_conforming=PDEConformingConfig(
                enabled=True,
                transform=tf,
                list1_stream_threshold_bytes=1,
            ),
        )
        eng_str = w_str._pde_conforming_engine
        assert eng_str is not None and eng_str.ensure_ready()
        assert eng_str.uses_streamed_list1 is True
        assert eng_str.table_device_bytes == 0
        assert eng_str.table_bytes == eng_res.table_bytes
        for st in eng_str._target_states:
            assert st.T_cases_T_dev is None
            assert st.T_cases_T_host is not None
            assert st.stream_plan is not None

        pot_str = [
            p.get(queue=queue)
            for p in drive_volume_fmm(trav, w_str, src_weights, mode_coefs)
        ]
        assert eng_str._mem_pool.held_blocks == 0
        for k_idx, (p_r, p_s) in enumerate(zip(pot_res, pot_str, strict=True)):
            rel_err = np.linalg.norm(p_s - p_r) / max(np.linalg.norm(p_r), 1.0)
            assert rel_err < 1e-13, (
                f"{knl_name} tf={tf} kernel={k_idx} streamed vs resident "
                f"rel_err={rel_err:.3e}"
            )


def test_non_canonical_src_weights_fallback_and_direct_empty_stages(
    tmp_path,
) -> None:
    """Verify non-canonical ``src_weights`` fallback & direct empty stages."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    q_order, level = 4, 2
    mesh = MeshGen2D(q_order, level, a=-1.0, b=1.0, queue=queue)
    _, q_w, tree, trav = build_geometry_info(
        ctx, queue, 2, q_order, mesh, a=-1.0, b=1.0
    )

    knl = sknl.LaplaceKernel(2)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_w6_noncanon.sqlite"),
        root_extent=2.0,
        dtype=np.float64,
        queue=queue,
    )
    tbl, _ = tm.get_table(
        2,
        repr(knl),
        q_order=q_order,
        sumpy_knl=knl,
        source_box_level=int(tree.nlevels) - 1,
        queue=queue,
        build_config=DuffyBuildConfig(
            radial_rule="tanh-sinh-fast",
            regular_quad_order=10,
            radial_quad_order=21,
        ),
    )
    ti = FPNDSumpyTreeIndependentDataForWrangler(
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
    w_pde = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        lambda *_: 8,
        {repr(knl): tbl},
        q_order,
        pde_conforming=PDEConformingConfig(
            enabled=True, verify_reuse_encoded_src=True
        ),
    )
    w_noreuse = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        lambda *_: 8,
        {repr(knl): tbl},
        q_order,
        pde_conforming=PDEConformingConfig(
            enabled=True, reuse_encoded_src=False
        ),
    )

    # Direct calls to empty eval_multipoles / form_locals outside drive_volume_fmm
    # must still return valid zero arrays (100% public API compatibility).
    mp_empty, _ = w_pde.eval_multipoles(
        trav.target_boxes_sep_smaller_by_source_level,
        trav.from_sep_smaller_by_level,
        w_pde.multipole_expansion_zeros(),
    )
    assert mp_empty is not None
    loc_empty, _ = w_pde.form_locals(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        trav.from_sep_bigger_starts,
        trav.from_sep_bigger_lists,
        [cla.zeros(queue, (int(tree.nsources),), dtype=np.float64)],
    )
    assert loc_empty is not None

    # Deliberately scale src_weights differently from src_func * q_w:
    # verify_reuse_encoded_src=True must detect the mismatch and match reuse=False!
    rng = np.random.default_rng(123)
    n_pts = int(tree.nsources)
    f_h = rng.standard_normal(n_pts)
    w_h = 2.0 * f_h * q_w.get(queue=queue)
    src_w = cla.to_device(queue, w_h)
    src_f = cla.to_device(queue, f_h)

    pot_pde = drive_volume_fmm(trav, w_pde, src_w, src_f)[0].get(queue=queue)
    pot_ref = drive_volume_fmm(trav, w_noreuse, src_w, src_f)[0].get(queue=queue)
    rel_err = np.linalg.norm(pot_pde - pot_ref) / max(
        np.linalg.norm(pot_ref), 1.0
    )
    assert rel_err < 1e-13, f"non-canonical fallback rel_err={rel_err:.3e}"


# }}}
