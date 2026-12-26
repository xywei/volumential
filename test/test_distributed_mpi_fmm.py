# SPDX-License-Identifier: MIT
"""In-process multi-rank tests for the distributed 3D MPI FMM prototype.

Verifies:
1. Exact contiguous Morton-order partition coverage and zero box duplication
   across uniform and 2:1-balanced adaptive 3D octrees for ``P = 1, 2, 3, 4,
   5, 8``.
2. Deterministic symmetric send/recv collar consistency (exact counts, sorted
   global box/leaf indices, and MPI tags) for List-2 multipole collars,
   List-1 leaf collars (including cross-level touching leaves), and cross-rank
   M2M/L2L schedules.
3. Disjointness and 100% completeness of the interior/boundary M2L overlap
   split (zero double-counting, zero missed List-2 interactions).
4. Machine-precision (``< 1e-13`` relative L2) distributed-vs-serial parity
   for 3D Laplace, Yukawa, and complex Helmholtz FMM far-field potentials
   across ``P = 2, 3, 4, 8``, plus direct :math:`O(N^2)` far-field accuracy.
5. Compatibility with Volumential's existing translation engines
   (``exp_m2l``, ``taylor_m2l``, ``taylor_svd``, orthonormal ``legendre``,
   and ``so3`` generalized spherical harmonics).
6. Genuine compute/communication latency hiding (``overlap=True`` vs
   ``overlap=False``) and ``loopty.pipeline.mpi`` integration when available.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from volumential._runtime.traversal import NativeTreeGeometry
from volumential.fmm.distributed_mpi import (
    DistributedEngineKind,
    DistributedFarFieldMPI,
    DistributedFMMPlan,
    DistributedOctreeGeometry,
    InProcessMPIComm,
    MortonBrickPartition,
    decode_morton_3d,
    encode_morton_3d,
    has_loopty_mpi,
    verify_symmetric_collars,
)


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 norm ``||actual - ref||_2 / max(||ref||_2, 1e-30)``."""
    a = np.asarray(actual)
    r = np.asarray(ref)
    return float(np.linalg.norm(a - r) / max(float(np.linalg.norm(r)), 1e-30))


def _make_smooth_sources(
    geom: DistributedOctreeGeometry, quad_order: int, *, is_complex: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth quadrature-weighted leaf sources on *geom*."""
    pts, wts = geom.leaf_quadrature_points_and_weights(quad_order)
    r2 = (
        (pts[..., 0] - 0.12) ** 2
        + (pts[..., 1] + 0.08) ** 2
        + (pts[..., 2] - 0.05) ** 2
    )
    f_val = np.exp(-6.0 * r2) * (
        1.0 + 0.2 * pts[..., 0] - 0.15 * pts[..., 1] + 0.1 * pts[..., 2]
    )
    if is_complex:
        f_val = f_val * (1.0 + 0.3j * pts[..., 2] - 0.2j * pts[..., 0])
        src = np.ascontiguousarray(f_val * wts, dtype=np.complex128)
    else:
        src = np.ascontiguousarray(f_val * wts, dtype=np.float64)
    return pts, src


def _direct_uniform_far_field(
    geom: DistributedOctreeGeometry,
    pts: np.ndarray,
    src_weights: np.ndarray,
    sample_leaves: np.ndarray,
    *,
    kernel_type: str,
    param: float = 0.0,
) -> np.ndarray:
    """Evaluate exact :math:`O(N^2)` far-field (no List 1) on *sample_leaves*."""
    coords = geom.level_coords[geom.max_level]
    n_q = int(src_weights.shape[1])
    out = np.zeros((sample_leaves.size, n_q), dtype=src_weights.dtype)
    for ii, tb in enumerate(sample_leaves.tolist()):
        tc = coords[tb]
        far_mask = np.max(np.abs(coords - tc[None, :]), axis=1) >= 2
        far_pts = pts[far_mask].reshape(-1, 3)
        far_w = src_weights[far_mask].reshape(-1)
        t_pts = pts[tb]
        disp = t_pts[:, None, :] - far_pts[None, :, :]
        r = np.linalg.norm(disp, axis=-1)
        if kernel_type == "laplace":
            g_mat = 1.0 / (4.0 * math.pi * r)
        elif kernel_type == "yukawa":
            g_mat = np.exp(-param * r) / (4.0 * math.pi * r)
        elif kernel_type == "helmholtz":
            g_mat = np.exp(1j * param * r) / (4.0 * math.pi * r)
        else:
            raise ValueError(f"unknown kernel_type={kernel_type!r}")
        out[ii] = g_mat @ far_w
    return out


def _run_distributed(
    geom: DistributedOctreeGeometry,
    src_all: np.ndarray,
    *,
    comm_size: int,
    quad_order: int = 2,
    order: int = 5,
    tol: float = 1e-6,
    kernel_type: str = "laplace",
    kappa: float = 0.0,
    helmholtz_k: float = 0.0,
    engine_kind: DistributedEngineKind = "multipole_cpu",
    overlap: bool = True,
    simulated_latency_s: float = 0.0,
    brick_size: int = 1,
) -> tuple[np.ndarray, list]:
    """Run :class:`DistributedFarFieldMPI` across *comm_size* in-process ranks."""
    part = MortonBrickPartition.from_geometry(
        geom, comm_size, brick_size=brick_size
    )
    plans = DistributedFMMPlan.build_all_ranks(part)
    # Prebuild level operators once in main thread to avoid concurrent cache
    # initialization while keeping per-rank execution fully independent.
    warmup = DistributedFarFieldMPI(
        plans[0],
        quad_order=quad_order,
        order=order,
        tol=tol,
        kernel_type=kernel_type,  # type: ignore[arg-type]
        kappa=kappa,
        helmholtz_k=helmholtz_k,
        engine_kind=engine_kind,
    )
    warmup.prebuild_operators()

    def _rank_fn(comm: InProcessMPIComm):
        r = comm.rank
        lo, hi = part.owned_leaf_range(r)
        eng = DistributedFarFieldMPI(
            plans[r],
            quad_order=quad_order,
            order=order,
            tol=tol,
            kernel_type=kernel_type,  # type: ignore[arg-type]
            kappa=kappa,
            helmholtz_k=helmholtz_k,
            engine_kind=engine_kind,
        )
        return eng.evaluate(comm, src_all[lo:hi], overlap=overlap)

    results = InProcessMPIComm.run_world(
        comm_size, _rank_fn, simulated_latency_s=simulated_latency_s
    )
    assembled = np.concatenate([res.local_potentials for res in results], axis=0)
    return assembled, results


# ---------------------------------------------------------------------------
# 1. Morton Encoding, Partition Coverage & Zero Duplication
# ---------------------------------------------------------------------------


def test_morton_3d_roundtrip_deep_int64() -> None:
    """Verify 64-bit 3D Morton encode/decode roundtrip up to deep levels."""
    rng = np.random.default_rng(7)
    for level in (1, 4, 10, 18):
        coords = rng.integers(0, 1 << level, size=(128, 3), dtype=np.int64)
        keys = encode_morton_3d(coords)
        decoded = decode_morton_3d(keys, level)
        assert np.array_equal(decoded, coords)


@pytest.mark.parametrize("comm_size", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("adaptive", [False, True])
def test_partition_exact_coverage_and_zero_duplication(
    comm_size: int, adaptive: bool
) -> None:
    """Every box at every level and every leaf is owned by strictly one rank."""
    geom = (
        DistributedOctreeGeometry.adaptive_graded(2, 3, root_extent=2.0)
        if adaptive
        else DistributedOctreeGeometry.uniform(4, root_extent=2.0)
    )
    part = MortonBrickPartition.from_geometry(geom, comm_size)
    part.verify()

    # Leaf exact bijection
    seen_leaves: list[int] = []
    for r in range(comm_size):
        lo, hi = part.owned_leaf_range(r)
        idx = part.owned_leaf_indices(r)
        assert np.array_equal(idx, np.arange(lo, hi, dtype=np.int32))
        seen_leaves.extend(idx.tolist())
        for lf in idx.tolist():
            assert part.leaf_owner_of(lf) == r
    assert seen_leaves == list(range(geom.n_leaves))
    assert len(set(seen_leaves)) == geom.n_leaves

    # Per-level box exact bijection & zero duplication
    for lev in range(geom.nlevels):
        seen_boxes: list[int] = []
        for r in range(comm_size):
            lo, hi = part.owned_range(lev, r)
            seen_boxes.extend(range(lo, hi))
            for b in range(lo, hi):
                assert part.owner_of(lev, b) == r
        n_l = geom.n_boxes_at_level(lev)
        assert seen_boxes == list(range(n_l))
        assert len(set(seen_boxes)) == n_l


def test_partition_brick_alignment_and_native_geometry_bridge() -> None:
    """Verify Morton brick alignment and NativeTreeGeometry conversion."""
    geom = DistributedOctreeGeometry.uniform(4, root_extent=2.0)  # 512 leaves
    part = MortonBrickPartition.from_geometry(geom, 4, brick_size=8)
    for r in range(4):
        lo, hi = part.owned_leaf_range(r)
        assert (hi - lo) % 8 == 0
        assert lo % 8 == 0

    # Real NativeTreeGeometry matching uniform L=2 (64 leaves) with shifted origin
    root_origin = np.array([-1.0, -0.5, 0.25], dtype=np.float64)
    root_extent = 2.0
    expected_center = tuple((root_origin + 0.5 * root_extent).tolist())
    u2 = DistributedOctreeGeometry.uniform(
        3, root_extent=root_extent, root_center=expected_center
    )
    box_centers_list = [u2.box_centers_at_level(lev) for lev in range(3)]
    box_levels_list = [
        np.full(u2.n_boxes_at_level(lev), lev, dtype=np.int32)
        for lev in range(3)
    ]
    level_starts = np.array([0, 1, 9, 73], dtype=np.int32)
    native_geom = NativeTreeGeometry(
        dim=3,
        box_centers=np.concatenate(box_centers_list, axis=0).T,
        box_levels=np.concatenate(box_levels_list, axis=0),
        level_start_box_nrs=level_starts,
        root_origin=root_origin,
        root_extent=root_extent,
    )
    bridged = DistributedOctreeGeometry.from_native_geometry(native_geom)
    assert bridged.is_uniform
    assert bridged.nlevels == 3
    assert bridged.n_leaves == 64
    assert np.allclose(bridged.root_center, expected_center)
    assert np.allclose(bridged.leaf_centers(), u2.leaf_centers())


# ---------------------------------------------------------------------------
# 2. Symmetric Send/Recv Collar Consistency & List-1 Exchange
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("comm_size", [2, 3, 4, 8])
@pytest.mark.parametrize("adaptive", [False, True])
def test_symmetric_collar_schedules_and_list1_exchange(
    comm_size: int, adaptive: bool
) -> None:
    """Verify deterministic 1-to-1 send/recv collar symmetry & List-1 halo."""
    geom = (
        DistributedOctreeGeometry.adaptive_graded(2, 3, root_extent=2.0)
        if adaptive
        else DistributedOctreeGeometry.uniform(4, root_extent=2.0)
    )
    part = MortonBrickPartition.from_geometry(geom, comm_size)
    plans = DistributedFMMPlan.build_all_ranks(part, include_list1=True)
    verify_symmetric_collars(plans)

    # Confirm List-2 and List-1 collar helper methods match plans identically
    for r in range(comm_size):
        for lev in range(2, geom.nlevels):
            c_part = part.list2_collar(lev, r)
            c_plan = plans[r].level_plans[lev].collar_global_indices
            assert np.array_equal(c_part, c_plan)
            # No owned box may appear in its own remote collar
            lo, hi = part.owned_range(lev, r)
            assert not np.any((c_plan >= lo) & (c_plan < hi))

        l1_part = part.list1_collar(r)
        assert plans[r].list1_plan is not None
        l1_plan = plans[r].list1_plan.collar_global_leaves
        assert np.array_equal(l1_part, l1_plan)
        lf_lo, lf_hi = part.owned_leaf_range(r)
        assert not np.any((l1_plan >= lf_lo) & (l1_plan < lf_hi))

    # Execute actual non-blocking List-1 leaf collar exchange across ranks
    rng = np.random.default_rng(123)
    all_leaf_vals = rng.standard_normal((geom.n_leaves, 8))

    def _run_l1(comm: InProcessMPIComm) -> None:
        r = comm.rank
        lo, hi = part.owned_leaf_range(r)
        eng = DistributedFarFieldMPI(plans[r], quad_order=2, order=3)
        collar_vals, _, _ = eng.exchange_list1_collar(
            comm, all_leaf_vals[lo:hi]
        )
        assert plans[r].list1_plan is not None
        expected = all_leaf_vals[plans[r].list1_plan.collar_global_leaves]
        assert np.array_equal(collar_vals, expected)

    InProcessMPIComm.run_world(comm_size, _run_l1)


# ---------------------------------------------------------------------------
# 3. Interior / Boundary Overlap Split Completeness (Zero Double-Counting)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("comm_size", [2, 4, 8])
@pytest.mark.parametrize("adaptive", [False, True])
def test_interior_boundary_split_exact_coverage_no_double_counting(
    comm_size: int, adaptive: bool
) -> None:
    """Interior U boundary List-2 pairs match serial 100% with empty overlap."""
    geom = (
        DistributedOctreeGeometry.adaptive_graded(2, 3, root_extent=2.0)
        if adaptive
        else DistributedOctreeGeometry.uniform(4, root_extent=2.0)
    )
    p1 = MortonBrickPartition.from_geometry(geom, 1)
    plan1 = DistributedFMMPlan.build_for_rank(p1, 0)

    part = MortonBrickPartition.from_geometry(geom, comm_size)
    plans = DistributedFMMPlan.build_all_ranks(part)

    for lev in range(2, geom.nlevels):
        # Extract exact global (tgt, src, cone, cid) set from serial P=1 plan
        serial_lp = plan1.level_plans[lev]
        assert serial_lp.n_boundary_pairs == 0
        serial_set: set[tuple[int, int, int, int]] = set()
        for cone_id, csr in enumerate(serial_lp.interior_cone_csrs):
            t_ids = np.repeat(
                np.arange(serial_lp.n_owned, dtype=np.int32),
                np.diff(csr.starts),
            )
            for t_g, s_g, cid in zip(
                t_ids.tolist(), csr.sbox.tolist(), csr.cid.tolist(), strict=True
            ):
                serial_set.add((t_g, s_g, cone_id, cid))
        assert len(serial_set) == serial_lp.n_interior_pairs

        # Reconstruct union of interior and boundary pairs across all P ranks
        dist_interior_set: set[tuple[int, int, int, int]] = set()
        dist_boundary_set: set[tuple[int, int, int, int]] = set()
        total_pair_count = 0
        for r in range(comm_size):
            lp = plans[r].level_plans[lev]
            lo = lp.owned_start
            collar = lp.collar_global_indices
            total_pair_count += lp.n_interior_pairs + lp.n_boundary_pairs

            # Interior targets + boundary targets partition owned boxes
            all_t = np.sort(
                np.concatenate(
                    [lp.interior_target_boxes, lp.boundary_target_boxes]
                )
            )
            assert np.array_equal(all_t, np.arange(lp.n_owned, dtype=np.int32))

            for cone_id, csr in enumerate(lp.interior_cone_csrs):
                t_ids = np.repeat(
                    np.arange(lp.n_owned, dtype=np.int32), np.diff(csr.starts)
                )
                for t_l, s_l, cid in zip(
                    t_ids.tolist(),
                    csr.sbox.tolist(),
                    csr.cid.tolist(),
                    strict=True,
                ):
                    assert 0 <= s_l < lp.n_owned
                    dist_interior_set.add((lo + t_l, lo + s_l, cone_id, cid))

            for cone_id, csr in enumerate(lp.boundary_cone_csrs):
                t_ids = np.repeat(
                    np.arange(lp.n_owned, dtype=np.int32), np.diff(csr.starts)
                )
                for t_l, s_slot, cid in zip(
                    t_ids.tolist(),
                    csr.sbox.tolist(),
                    csr.cid.tolist(),
                    strict=True,
                ):
                    s_g = int(collar[s_slot])
                    assert not (lo <= s_g < lp.owned_end)
                    dist_boundary_set.add((lo + t_l, s_g, cone_id, cid))

        # Disjointness (zero double-counting) and 100% completeness
        assert dist_interior_set.isdisjoint(dist_boundary_set)
        assert (dist_interior_set | dist_boundary_set) == serial_set
        assert total_pair_count == len(serial_set)


# ---------------------------------------------------------------------------
# 4. Machine-Precision Parity: 3D Laplace, Yukawa, and Helmholtz (P=2,3,4,8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("comm_size", [2, 3, 4, 8])
def test_distributed_3d_laplace_parity_and_accuracy(comm_size: int) -> None:
    """3D Laplace distributed FMM matches serial (<1e-13) and direct O(N^2)."""
    geom = DistributedOctreeGeometry.uniform(4, root_extent=2.0)  # L=3, 512 leaves
    q, order = 2, 6
    pts, src = _make_smooth_sources(geom, q, is_complex=False)

    ref, _ = _run_distributed(
        geom, src, comm_size=1, quad_order=q, order=order, kernel_type="laplace"
    )
    got, results = _run_distributed(
        geom,
        src,
        comm_size=comm_size,
        quad_order=q,
        order=order,
        kernel_type="laplace",
        overlap=True,
    )
    assert _rel_l2(got, ref) < 1e-13

    if comm_size == 4:
        # Also verify direct physical accuracy on sample leaves
        sample = np.arange(0, geom.n_leaves, 64)
        direct_ref = _direct_uniform_far_field(
            geom, pts, src, sample, kernel_type="laplace"
        )
        assert _rel_l2(got[sample], direct_ref) < 1e-5
        assert sum(r.stats.bytes_sent for r in results) > 0


@pytest.mark.parametrize("comm_size", [2, 4, 8])
def test_distributed_3d_helmholtz_parity_and_accuracy(comm_size: int) -> None:
    """3D Helmholtz distributed FMM matches serial (<1e-13) and direct O(N^2)."""
    geom = DistributedOctreeGeometry.uniform(4, root_extent=2.0)  # L=3, 512 leaves
    q, order, k_val = 2, 6, 2.5
    pts, src = _make_smooth_sources(geom, q, is_complex=True)

    ref, _ = _run_distributed(
        geom,
        src,
        comm_size=1,
        quad_order=q,
        order=order,
        kernel_type="helmholtz",
        helmholtz_k=k_val,
    )
    got, results = _run_distributed(
        geom,
        src,
        comm_size=comm_size,
        quad_order=q,
        order=order,
        kernel_type="helmholtz",
        helmholtz_k=k_val,
        overlap=True,
    )
    assert np.iscomplexobj(got)
    assert _rel_l2(got, ref) < 1e-13

    if comm_size == 4:
        sample = np.arange(0, geom.n_leaves, 64)
        direct_ref = _direct_uniform_far_field(
            geom, pts, src, sample, kernel_type="helmholtz", param=k_val
        )
        assert _rel_l2(got[sample], direct_ref) < 1e-5
        assert sum(r.stats.bytes_sent for r in results) > 0


@pytest.mark.parametrize("comm_size", [2, 4])
@pytest.mark.parametrize(
    ("kernel_type", "kwargs", "is_complex"),
    [
        ("laplace", {}, False),
        ("yukawa", {"kappa": 1.5}, False),
        ("helmholtz", {"helmholtz_k": 2.0}, True),
    ],
)
def test_distributed_adaptive_octree_parity(
    comm_size: int, kernel_type: str, kwargs: dict[str, float], is_complex: bool
) -> None:
    """Verify <1e-13 distributed parity on 2:1-balanced adaptive 3D octrees."""
    geom = DistributedOctreeGeometry.adaptive_graded(2, 3, root_extent=2.0)
    assert not geom.is_uniform
    q, order = 2, 5
    _, src = _make_smooth_sources(geom, q, is_complex=is_complex)

    ref, _ = _run_distributed(
        geom,
        src,
        comm_size=1,
        quad_order=q,
        order=order,
        kernel_type=kernel_type,
        **kwargs,
    )
    got, _ = _run_distributed(
        geom,
        src,
        comm_size=comm_size,
        quad_order=q,
        order=order,
        kernel_type=kernel_type,
        overlap=True,
        **kwargs,
    )
    assert _rel_l2(got, ref) < 1e-13


# ---------------------------------------------------------------------------
# 5. Compatibility With Existing Volumential Translation Engines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("engine_kind", "kernel_type", "kwargs", "is_complex"),
    [
        ("exp_m2l", "laplace", {}, False),
        ("taylor_m2l", "laplace", {}, False),
        ("taylor_svd", "helmholtz", {"helmholtz_k": 2.0}, True),
        ("legendre", "laplace", {}, False),
        ("so3", "helmholtz", {"helmholtz_k": 2.0}, True),
    ],
)
def test_volumential_translation_engines_distributed_parity(
    engine_kind: DistributedEngineKind,
    kernel_type: str,
    kwargs: dict[str, float],
    is_complex: bool,
) -> None:
    """Verify <1e-13 parity and direct O(N^2) accuracy across all engines."""
    geom = DistributedOctreeGeometry.uniform(3, root_extent=2.0)  # L=2, 64 leaves
    q, order = 2, 4
    pts, src = _make_smooth_sources(geom, q, is_complex=is_complex)

    ref, _ = _run_distributed(
        geom,
        src,
        comm_size=1,
        quad_order=q,
        order=order,
        kernel_type=kernel_type,
        engine_kind=engine_kind,
        **kwargs,
    )
    got, _ = _run_distributed(
        geom,
        src,
        comm_size=4,
        quad_order=q,
        order=order,
        kernel_type=kernel_type,
        engine_kind=engine_kind,
        overlap=True,
        **kwargs,
    )
    assert _rel_l2(got, ref) < 1e-13

    # Verify true physical far-field accuracy against direct O(N^2) sum
    sample = np.arange(0, geom.n_leaves, 8)
    param = kwargs.get("helmholtz_k", kwargs.get("kappa", 0.0))
    direct_ref = _direct_uniform_far_field(
        geom, pts, src, sample, kernel_type=kernel_type, param=param
    )
    assert _rel_l2(got[sample], direct_ref) < 2e-3


# ---------------------------------------------------------------------------
# 6. Overlap Latency Hiding & Loopty MPI Integration
# ---------------------------------------------------------------------------


def test_overlap_hides_wire_latency_and_matches_non_overlap() -> None:
    """Verify overlap=True hides simulated network latency and preserves parity."""
    geom = DistributedOctreeGeometry.uniform(4, root_extent=2.0)
    q, order = 2, 5
    _, src = _make_smooth_sources(geom, q, is_complex=False)

    pot_ov, res_ov = _run_distributed(
        geom,
        src,
        comm_size=4,
        quad_order=q,
        order=order,
        overlap=True,
        simulated_latency_s=0.02,
    )
    pot_no, res_no = _run_distributed(
        geom,
        src,
        comm_size=4,
        quad_order=q,
        order=order,
        overlap=False,
        simulated_latency_s=0.02,
    )
    assert _rel_l2(pot_ov, pot_no) < 1e-13

    mean_ov_ratio = float(np.mean([r.stats.overlap_ratio for r in res_ov]))
    mean_no_ratio = float(np.mean([r.stats.overlap_ratio for r in res_no]))
    assert mean_ov_ratio > 0.15
    assert mean_no_ratio == 0.0

    # Mean wait time with overlap should be strictly lower than blocking wait
    mean_wait_ov = float(np.mean([r.stats.t_m2l_wait for r in res_ov]))
    mean_wait_no = float(np.mean([r.stats.t_m2l_wait for r in res_no]))
    assert mean_wait_ov < mean_wait_no


def test_loopty_mpi_integration_when_available() -> None:
    """Verify Loopty MPI adapter & ISL CSR halo verification when installed."""
    geom = DistributedOctreeGeometry.uniform(3, root_extent=2.0)
    part = MortonBrickPartition.from_geometry(geom, 4)
    plans = DistributedFMMPlan.build_all_ranks(
        part, verify_with_loopty_isl=True
    )
    comms = InProcessMPIComm.create_world(4)
    if has_loopty_mpi():
        assert all(c.uses_loopty_mpi for c in comms)
        csr_plan = plans[0].level_plans[2].loopty_csr_plan
        assert csr_plan is not None
        assert csr_plan.fact.provenance["interior_overlap_safe"] is True
        assert csr_plan.fact.provenance["boundary_ghost_complete"] is True
    else:
        assert all(not c.uses_loopty_mpi for c in comms)
        assert plans[0].level_plans[2].loopty_csr_plan is None
