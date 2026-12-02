"""Measure 2D fractional-Laplacian FMM errors as a graded mesh is refined."""

import argparse
from functools import partial
import json

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from sumpy.expansion.local import VolumeTaylorLocalExpansion
from sumpy.expansion.multipole import VolumeTaylorMultipoleExpansion

from volumential import meshgen
from volumential.expansion_wrangler_fpnd import (
    FPNDExpansionWrangler, FPNDTreeIndependentDataForWrangler,
)
from volumential.fractional import fractional_cell_constant_table
from volumential.volume_fmm import drive_volume_fmm


def _references(coords, areas, density, tree, traversal, queue):
    """Return near-exact/far-midpoint and exact cell references for every target."""
    permutation = tree.user_source_ids.get(queue)
    starts = tree.box_source_starts.get(queue)
    counts = tree.box_source_counts_nonchild.get(queue)
    csr_starts = traversal.neighbor_source_boxes_starts.get(queue)
    src_boxes = traversal.neighbor_source_boxes_lists.get(queue)
    width = np.sqrt(areas)
    # Exact target-cell exterior for the unit square at s=1/2, scaled by h^-1.
    point = density * (4*np.sqrt(2)/np.pi) / width
    cell = point.copy()
    active_ids = np.flatnonzero(density)
    # There is exactly one quadrature point in each source/target leaf.
    for row, target_box in enumerate(traversal.target_boxes.get(queue)):
        assert counts[target_box] == 1
        target = permutation[starts[target_box]]
        ids = active_ids[active_ids != target]
        d = coords[target] - coords[ids]
        half_width = width[ids]/2
        r2 = np.sum(d*d, axis=1)
        midpoint = -areas[ids]*r2**(-1.5)/(2*np.pi)
        # Divergence theorem over a source square. A signed face at normal
        # distance t contributes the tangential jump of z/[t sqrt(t²+z²)].
        flux = np.zeros(len(ids))
        for axis in (0, 1):
            a, b = -half_width-d[:, 1-axis], half_width-d[:, 1-axis]
            for t in (half_width+d[:, axis], half_width-d[:, axis]):
                nonzero = t != 0
                flux[nonzero] += ((b[nonzero]/np.hypot(t[nonzero], b[nonzero])
                                   - a[nonzero]/np.hypot(t[nonzero], a[nonzero]))/t[nonzero])
        exact = flux/(2*np.pi)
        neighbor_boxes = src_boxes[csr_starts[row]:csr_starts[row+1]]
        near = np.isin(ids, permutation[starts[neighbor_boxes]])
        point[target] += np.where(near, exact, midpoint) @ density[ids]
        cell[target] += exact @ density[ids]
    return point, cell


def run_level(queue, level, factors=(0., 0.6), fmm_order=2):
    mesh = meshgen.MeshGen2D(1, level, -0.5, 0.5, queue=queue)
    for _ in range(2):
        centers = mesh.get_cell_centers()
        mesh.update_mesh(-np.linalg.norm(centers+.4, axis=1), .22, 0.)
    samples = []
    for factor in factors:
        points, weights, tree, trav = meshgen.build_geometry_info(
            queue.context, queue, 2, 1, mesh, bbox=np.array([[-.5, .5]]*2),
            target_extent_factor=factor)
        tables = [fractional_cell_constant_table(2, .5, tree.root_extent*2.**-k)
                  for k in range(tree.nlevels)]
        kernel = tables[0].integral_knl
        operators = FPNDTreeIndependentDataForWrangler(
            queue.context, partial(VolumeTaylorMultipoleExpansion, kernel),
            partial(VolumeTaylorLocalExpansion, kernel), [kernel], exclude_self=True)
        wrangler = FPNDExpansionWrangler(
            tree_indep=operators, queue=queue, traversal=trav, near_field_table=tables,
            dtype=np.float64, fmm_level_to_order=lambda *args: fmm_order, quad_order=1,
            potential_kind=2, self_extra_kwargs={"target_to_source": np.arange(tree.ntargets, dtype=np.int32)})
        coords = np.array([v.get(queue) for v in points]).T
        rho = np.where(coords[:, 0]<-.2, np.exp(-8*np.sum((coords+.32)**2, axis=1)), 0.)
        dev = cla.to_device(queue, rho)
        (out,) = drive_volume_fmm(trav, wrangler, weights*dev, dev, extent_aware=bool(factor))
        direct, cell = _references(coords, weights.get(queue), rho, tree, trav, queue)
        actual = out.get()
        samples.append(dict(
            level=level, cells=int(tree.ntargets), target_extent_factor=factor,
            list3_close=int(len(trav.from_sep_close_smaller_lists)) if factor else 0,
            list4_close=int(len(trav.from_sep_close_bigger_lists)) if factor else 0,
            relative_l2_direct=float(np.linalg.norm(actual-direct)/np.linalg.norm(direct)),
            relative_l2_cell=float(np.linalg.norm(actual-cell)/np.linalg.norm(cell))))
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs="+", type=int, default=[2, 3, 4])
    args = parser.parse_args()
    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    for level in args.levels:
        print(json.dumps(run_level(queue, level)), flush=True)
