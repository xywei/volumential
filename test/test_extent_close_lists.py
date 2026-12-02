from types import SimpleNamespace

import numpy as np
import pytest

from volumential.expansion_wrangler_interface import ExpansionWranglerInterface
from volumential.volume_fmm import drive_volume_fmm


class _CloseOnlyWrangler(ExpansionWranglerInterface):
    """One point per box; all contributions belong to the two close lists."""

    dtype = np.float64
    source_x = np.array([0.0, 0.1, 0.7])
    target_x = np.array([2.0, 3.0])

    def eval_direct_p2p(self, target_boxes, starts, lists, src_weights):
        result = np.zeros(2)
        for row, target in enumerate(target_boxes):
            sources = lists[starts[row]:starts[row + 1]]
            result[target] = np.sum(
                src_weights[0][sources] / abs(self.target_x[target] - self.source_x[sources]))
        return result, None

    def empty_stage(self, *args):
        return np.zeros(2), None

    form_multipoles = coarsen_multipoles = eval_direct = empty_stage
    multipole_to_local = eval_multipoles = form_locals = empty_stage
    refine_locals = eval_locals = empty_stage

    def finalize_potentials(self, result):
        return result


def test_driver_adds_both_close_lists_by_target_box_with_quadrature_weights():
    traversal = SimpleNamespace(
        tree=SimpleNamespace(nsources=3, ntargets=2, sources_are_targets=False),
        target_boxes=np.array([1, 0]), target_or_target_parent_boxes=np.array([2, 1, 0]),
        from_sep_close_smaller_starts=[0, 1, 3], from_sep_close_smaller_lists=[2, 0, 1],
        from_sep_close_bigger_starts=[0, 2, 3], from_sep_close_bigger_lists=[0, 1, 2],
    )
    for attr in ("level_start_source_box_nrs", "source_boxes",
                 "level_start_source_parent_box_nrs", "source_parent_boxes",
                 "neighbor_source_boxes_starts", "neighbor_source_boxes_lists",
                 "level_start_target_or_target_parent_box_nrs", "from_sep_siblings_starts",
                 "from_sep_siblings_lists", "target_boxes_sep_smaller_by_source_level",
                 "from_sep_smaller_by_level", "from_sep_bigger_starts",
                 "from_sep_bigger_lists", "level_start_target_box_nrs"):
        setattr(traversal, attr, [])
    wrangler = _CloseOnlyWrangler()
    weights = np.array([1.5, -3.1, 0.9])
    args = (traversal, wrangler, weights, np.ones(3))
    options = dict(reorder_sources=False, reorder_potentials=False)
    with pytest.raises(ValueError, match="extent_aware=True"):
        drive_volume_fmm(*args, **options)
    result = drive_volume_fmm(*args, **options, extent_aware=True)
    reference = (1 / abs(wrangler.target_x[:, None] - wrangler.source_x)) @ weights
    np.testing.assert_allclose(result, reference)
