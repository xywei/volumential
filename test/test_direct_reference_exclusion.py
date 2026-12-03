"""Compare exclusion in the full direct-reference driver with dense user-order sums."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pyopencl.array as cla
import pytest
from boxtree import TreeBuilder
from boxtree.array_context import PyOpenCLArrayContext
from boxtree.traversal import FMMTraversalBuilder
from pytools.obj_array import new_1d
from sumpy.expansion import DefaultExpansionFactory
from sumpy.kernel import LaplaceKernel

from volumential.expansion_wrangler_fpnd import FPNDSumpyExpansionWrangler, FPNDSumpyTreeIndependentDataForWrangler
from volumential.volume_fmm import drive_volume_fmm


@pytest.mark.parametrize("case", ["shared", "permuted", "disjoint", "unequal", "device", "included", "logical"])
def test_global_direct_exclusion(case):
    from _opencl_test_utils import create_table_build_queue_or_skip

    queue = create_table_build_queue_or_skip()
    actx = PyOpenCLArrayContext(queue)
    rng = np.random.default_rng(728182)
    sources = rng.uniform(-.9, .9, size=(2, 19))
    permutation = rng.permutation(sources.shape[1])
    mapping = None
    if case == "shared":
        targets = sources
        omitted = np.arange(sources.shape[1])
    elif case == "permuted":
        targets = sources[:, permutation]
        omitted = mapping = permutation
    elif case in {"unequal", "device"}:
        # Include all sources for the two novel targets.
        targets = np.column_stack((sources[:, permutation[:7]], [[.03, -.41], [.09, -.78]]))
        omitted = mapping = np.r_[permutation[:7], -1, -1]
    else:
        targets = sources + np.array([[.023], [-.047]])
        omitted = np.full(targets.shape[1], -1, dtype=np.int32)
        if case == "logical":
            # Self identity is supplied by the caller, independently of proximity.
            omitted = mapping = permutation
    strengths = np.linspace(.4, 2.7, sources.shape[1]) * (-1.)**np.arange(sources.shape[1])
    def device_points(x):
        return new_1d([cla.to_device(queue, row.copy()) for row in x])
    tree, _ = TreeBuilder(actx)(actx, particles=device_points(sources),
                                targets=None if case == "shared" else device_points(targets),
                                max_particles_in_box=4, kind="adaptive-level-restricted")
    traversal, _ = FMMTraversalBuilder(actx)(actx, tree)
    kernel = LaplaceKernel(2)
    factory = DefaultExpansionFactory()
    backend = FPNDSumpyTreeIndependentDataForWrangler(
        queue.context, partial(factory.get_multipole_expansion_class(kernel), kernel),
        partial(factory.get_local_expansion_class(kernel), kernel), [kernel], exclude_self=case != "included")
    if case == "device":
        # Device maps are already in tree order and may contain the -1 sentinel.
        source_order = np.argsort(tree.user_source_ids.get(queue))
        target_order = tree.sorted_target_ids.get(queue)
        ids = np.full(tree.ntargets, -1, dtype=np.int32)
        sel = omitted >= 0
        ids[target_order[sel]] = source_order[omitted[sel]]
        mapping = cla.to_device(queue, ids)
    kwargs = {} if mapping is None else {"target_to_source": mapping}
    wrangler = FPNDSumpyExpansionWrangler(
        backend, queue, traversal, np.float64, lambda *args: 3,
        near_field_table=[SimpleNamespace(source_box_extent=tree.root_extent, quad_order=1, is_built=True)],
        quad_order=1, self_extra_kwargs=kwargs)
    weights = cla.to_device(queue, strengths)
    (actual,) = drive_volume_fmm(traversal, wrangler, weights, weights, direct_evaluation=True)
    r = np.linalg.norm(targets[:, :, None]-sources[:, None, :], axis=0)
    mask = omitted >= 0
    r[np.where(mask)[0], omitted[mask]] = 1.
    expected = -np.log(r) @ strengths/(2*np.pi)
    np.testing.assert_allclose(actual.get(queue), expected, rtol=5e-13, atol=5e-13)


@pytest.mark.parametrize("bad", [[0, 1], [0., 1., -1.], [0, -2, 1], [0, 1, 4]])
def test_reject_invalid_self_map(bad):
    from volumential.wranglers.device_arrays import tree_order_self_map

    tree = SimpleNamespace(ntargets=3, nsources=4)
    with pytest.raises(ValueError, match="target_to_source"):
        tree_order_self_map(tree, np.asarray(bad), None)
