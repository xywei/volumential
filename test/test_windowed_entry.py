"""Check separable channel normalization, boundary cuts, and cardinal modes."""

from itertools import product

import numpy as np
import pytest

from volumential import rke_table_assembly as rta
from volumential.windowed_entry import separable_windowed_channel_entries


@pytest.mark.parametrize("dim,q", [(2, 3), (2, 4), (3, 3)])
def test_separable_channels_agree_with_duffy(dim, q):
    extent = 2.0
    table = rta._windowed_channel_skeleton(dim, q, 0, extent, 16.0, 0)
    orders = (160, 251) if q == 4 else (40, 121)
    ctx = rta._channel_duffy_context(table, *orders)
    # At the even production order choose the node nearest a corner.
    case = table.interaction_case_vecs.index((0,) * dim)
    target = 0 if q == 4 else (q**dim) // 2
    modes = [0, (q**dim) // 2, q**dim - 1]
    ctx = ctx._replace(
        entry_ids=np.arange(len(modes)),
        groups={
            (case, target): list(enumerate(modes)),
        },
    )
    values, _ = separable_windowed_channel_entries(
        table.find_target_point(target, case),
        dim=dim,
        q_order=q,
        p_star=6,
        source_box_extent=extent,
        window_theta=16,
    )
    evaluator = (
        rta._duffy_channel_entry_values_2d
        if dim == 2
        else rta._duffy_channel_entry_values_3d
    )
    for m in range(6):
        profile = rta._normalized_windowed_channel_profile(
            dim, m, (extent / 16) ** 2
        )
        ref = evaluator(ctx, profile)
        axes = np.asarray(ctx.mode_axes[modes])
        np.testing.assert_allclose(
            values[m][tuple(axes.T)], ref, atol=1.0e-12, rtol=0
        )


@pytest.mark.parametrize(
    "target",
    [(0.5, 0.5), (0.001, 0.37), (-0.012, 0.45), (0.0, 0.0), (-0.01, 0.3, 0.3)],
)
def test_cuts_and_nonself_targets(target):
    kw = {
        "dim": len(target),
        "q_order": 4,
        "p_star": 6,
        "source_box_extent": 1.0,
        "window_theta": 16,
    }
    full, count = separable_windowed_channel_entries(target, **kw)
    fine, fine_count = separable_windowed_channel_entries(
        target, quadrature_order=32, **kw
    )
    assert fine_count == 2 * count
    np.testing.assert_allclose(full, fine, atol=1.0e-13, rtol=0)
    partials = [
        separable_windowed_channel_entries(target, source_bounds=bounds, **kw)[0]
        for bounds in product(((0.0, 0.3), (0.3, 1.0)), repeat=len(target))
    ]
    np.testing.assert_allclose(sum(partials), fine, atol=1.0e-13, rtol=0)
