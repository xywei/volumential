# SPDX-License-Identifier: MIT
"""Verification tests for target-grouped Duffy and separable List 4 upsampling."""

import numpy as np
import pytest

import pyopencl as cl
from sumpy.kernel import AxisTargetDerivative, LaplaceKernel

from volumential.nearfield_potential_table import (
    DuffyBuildConfig,
    NearFieldInteractionTable,
)
from volumential.wranglers.list4_upsampling import (
    List4UpsampledSources,
    _list4_upsampling_1d,
    list4_upsampling_matrix,
)


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


@pytest.mark.parametrize(("dim", "q_order", "fine_q"), [(1, 4, 6), (2, 4, 6), (3, 4, 6)])
def test_separable_list4_upsampling_matches_dense_kronecker(dim, q_order, fine_q):
    """1D sum-factorized List 4 upsampling matches the full dense Kronecker matrix to machine precision."""
    _, dense = list4_upsampling_matrix(q_order, fine_q, dim)
    _, mat_1d = _list4_upsampling_1d(q_order, fine_q)
    nbox = 7
    rng = np.random.default_rng(100 + dim)
    coarse = rng.standard_normal((nbox, q_order**dim))
    upsampled = List4UpsampledSources(
        source_boxes=np.arange(nbox),
        gather=np.arange(nbox * q_order**dim).reshape(nbox, q_order**dim),
        matrix=dense,
        sources=np.zeros((dim, nbox * fine_q**dim)),
        box_source_starts=np.zeros(nbox, dtype=np.int32),
        box_source_counts_nonchild=np.zeros(nbox, dtype=np.int32),
        matrix_1d=mat_1d,
    )
    got = upsampled.upsample_gathered(coarse)
    expected = (coarse @ dense.T).reshape(-1)
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-14)


@pytest.mark.parametrize(("dim", "q_order"), [(2, 3), (3, 3)])
def test_target_grouped_duffy_and_vectorized_orbit_canonicalization(dim, q_order):
    """Target-grouped active-orthant Duffy matches scalar Duffy and vectorized orbits satisfy group invariants."""
    ctx = create_fp64_context_or_skip()
    queue = cl.CommandQueue(ctx)
    knl = LaplaceKernel(dim)
    tbl = NearFieldInteractionTable(
        q_order, dim=dim, sumpy_kernel=knl, derive_kernel_func=False, progress_bar=False
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=16 if dim == 2 else 10,
        radial_quad_order=41,
    )
    tbl.build_table(queue=queue, build_config=cfg)
    assert tbl.build_routing == "batched"

    # Verify vectorized orbit canonicalization covers all entries cleanly
    info = tbl._get_orbit_canonical_info()
    assert len(info["canonical_entry_ids"]) == tbl.n_cases * tbl.n_pairs
    assert np.all(np.isin(info["canonical_entry_ids"], info["entry_ids"]))

    # Spot-check batched entries against scalar reference
    eids, vals = tbl.get_reduced_table_data()
    for pos in (0, len(eids) // 2, len(eids) - 1):
        eid = int(eids[pos])
        _, ref = tbl.compute_table_entry_duffy_radial(
            eid,
            radial_rule=cfg.radial_rule,
            deg_theta=cfg.regular_quad_order,
            radial_quad_order=cfg.radial_quad_order,
        )
        np.testing.assert_allclose(vals[pos], ref, rtol=1e-6 if dim == 2 else 1e-11, atol=1e-12)

    # Also test signed-orbit derivative kernel in 2D
    if dim == 2:
        dx_tbl = NearFieldInteractionTable(
            q_order,
            dim=2,
            sumpy_kernel=AxisTargetDerivative(0, LaplaceKernel(2)),
            derive_kernel_func=False,
            progress_bar=False,
        )
        dx_tbl.build_table(queue=queue, build_config=cfg)
        assert dx_tbl.build_routing == "batched"
        assert np.all(np.isfinite(dx_tbl.get_reduced_table_data()[1]))
