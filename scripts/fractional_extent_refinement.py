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


def _cell_kernel_integrals(d, half_width):
    # Divergence theorem over a source square. A signed face at normal
    # distance t contributes the tangential jump of z/[t sqrt(t²+z²)].
    flux = np.zeros(len(d))
    for axis in (0, 1):
        a, b = -half_width-d[:, 1-axis], half_width-d[:, 1-axis]
        for t in (half_width+d[:, axis], half_width-d[:, axis]):
            nonzero = t != 0
            flux[nonzero] += ((b[nonzero]/np.hypot(t[nonzero], b[nonzero])
                                   - a[nonzero]/np.hypot(t[nonzero], a[nonzero]))/t[nonzero])
    return flux/(2*np.pi)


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
        exact = _cell_kernel_integrals(d, half_width)
        neighbor_boxes = src_boxes[csr_starts[row]:csr_starts[row+1]]
        near = np.isin(ids, permutation[starts[neighbor_boxes]])
        point[target] += np.where(near, exact, midpoint) @ density[ids]
        cell[target] += exact @ density[ids]
    return point, cell


def _close_particle_pairs(tree, traversal, queue):
    """Return user-order target/source IDs for the two frozen close CSR lists."""
    permutation = tree.user_source_ids.get(queue)
    starts = tree.box_source_starts.get(queue)
    counts = tree.box_source_counts_nonchild.get(queue)
    targets = traversal.target_boxes.get(queue)
    pairs = []
    for size in ("smaller", "bigger"):
        offsets = getattr(traversal, f"from_sep_close_{size}_starts").get(queue)
        sources = getattr(traversal, f"from_sep_close_{size}_lists").get(queue)
        rows = np.repeat(targets, np.diff(offsets))
        if np.any(counts[rows] != 1) or np.any(counts[sources] != 1):
            raise ValueError("close quadrature study requires one center per leaf")
        pairs.append(np.stack((permutation[starts[rows]], permutation[starts[sources]])))
    return np.concatenate(pairs, axis=1)


def _close_correction(coords, areas, density, pairs, order):
    """Replace only the midpoint term of each listed source square."""
    target, source = pairs
    delta = coords[target]-coords[source]
    nodes, weights = np.polynomial.legendre.leggauss(order)
    halfwidth = np.sqrt(areas[source])/2
    inverse_cube = np.zeros(len(source))
    for x, wx in zip(nodes, weights, strict=True):
        for y, wy in zip(nodes, weights, strict=True):
            squared = (delta[:, 0]-halfwidth*x)**2 + (delta[:, 1]-halfwidth*y)**2
            inverse_cube += (wx*wy/4)*squared**(-1.5)
    midpoint = np.sum(delta**2, axis=1)**(-1.5)
    changes = -(inverse_cube-midpoint)*areas[source]*density[source]/(2*np.pi)
    return np.bincount(target, changes, minlength=len(coords))


def run_level(queue, level, factors=(0., 0.6), fmm_order=2, close_orders=(1,)):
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
        pairs = _close_particle_pairs(tree, trav, queue) if factor else None
        exact_close_change = 0.
        if pairs is not None:
            targets, sources = pairs
            areas = weights.get(queue)
            delta = coords[targets]-coords[sources]
            exact_pairs = _cell_kernel_integrals(delta, np.sqrt(areas[sources])/2)
            midpoint_pairs = -areas[sources]*np.sum(delta**2, axis=1)**(-1.5)/(2*np.pi)
            exact_close_change = np.bincount(
                targets, (exact_pairs-midpoint_pairs)*rho[sources], minlength=len(coords))
        physical_norm = np.linalg.norm(cell)
        for order in close_orders if factor else (1,):
            correction = (0. if order == 1 or pairs is None else
                          _close_correction(coords, weights.get(queue), rho, pairs, order))
            updated = actual + correction
            discrete = direct + correction
            samples.append(dict(
                level=level, cells=int(tree.ntargets), target_extent_factor=factor,
                close_quadrature_order=order,
                list3_close=int(len(trav.from_sep_close_smaller_lists)) if factor else 0,
                list4_close=int(len(trav.from_sep_close_bigger_lists)) if factor else 0,
                relative_l2_direct=float(np.linalg.norm(updated-discrete)/np.linalg.norm(discrete)),
                relative_l2_expansion_vs_cell=float(np.linalg.norm(updated-discrete)/physical_norm),
                relative_l2_close_quadrature=float(np.linalg.norm(correction-exact_close_change)/physical_norm),
                relative_l2_far_quadrature=float(np.linalg.norm(direct+exact_close_change-cell)/physical_norm),
                absolute_l2_expansion=float(np.linalg.norm(updated-discrete)),
                relative_l2_cell=float(np.linalg.norm(updated-cell)/np.linalg.norm(cell))))
    return samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", nargs="+", type=int, default=[2, 3, 4])
    parser.add_argument("--close-orders", nargs="+", type=int, default=[1, 2, 4, 8])
    args = parser.parse_args()
    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    for level in args.levels:
        print(json.dumps(run_level(queue, level, close_orders=args.close_orders)), flush=True)
