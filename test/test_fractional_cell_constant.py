from functools import partial
from itertools import product
from math import pi

import numpy as np
import pyopencl.array as cla
import pytest
from sumpy.expansion.local import VolumeTaylorLocalExpansion
from sumpy.expansion.multipole import VolumeTaylorMultipoleExpansion

from volumential.fmm import (
    FPNDExpansionWrangler,
    FPNDTreeIndependentDataForWrangler,
)
from volumential.fmm.driver import drive_volume_fmm
from volumential.mesh import meshgen
from volumential.tables.table import fractional_cell_constant_table


def _cell_kernel_integrals(d, half_width):
    # Divergence theorem over a source square. A signed face at normal
    # distance t contributes the tangential jump of z/[t sqrt(t^2+z^2)].
    flux = np.zeros(len(d))
    for axis in (0, 1):
        a = -half_width - d[:, 1 - axis]
        b = half_width - d[:, 1 - axis]
        for t in (half_width + d[:, axis], half_width - d[:, axis]):
            nonzero = t != 0
            flux[nonzero] += (
                b[nonzero] / np.hypot(t[nonzero], b[nonzero])
                - a[nonzero] / np.hypot(t[nonzero], a[nonzero])
            ) / t[nonzero]
    return flux / (2 * np.pi)


def _references(coords, areas, density, tree, traversal, queue):
    """Return near-exact/far-midpoint and exact cell references for every target."""
    permutation = tree.user_source_ids.get(queue)
    starts = tree.box_source_starts.get(queue)
    counts = tree.box_source_counts_nonchild.get(queue)
    csr_starts = traversal.neighbor_source_boxes_starts.get(queue)
    src_boxes = traversal.neighbor_source_boxes_lists.get(queue)
    width = np.sqrt(areas)
    # Exact target-cell exterior for the unit square at s=1/2, scaled by h^-1.
    point = density * (4 * np.sqrt(2) / np.pi) / width
    cell = point.copy()
    active_ids = np.flatnonzero(density)
    # There is exactly one quadrature point in each source/target leaf.
    for row, target_box in enumerate(traversal.target_boxes.get(queue)):
        assert counts[target_box] == 1
        target = permutation[starts[target_box]]
        ids = active_ids[active_ids != target]
        d = coords[target] - coords[ids]
        half_width = width[ids] / 2
        r2 = np.sum(d * d, axis=1)
        midpoint = -areas[ids] * r2 ** (-1.5) / (2 * np.pi)
        exact = _cell_kernel_integrals(d, half_width)
        neighbor_boxes = src_boxes[csr_starts[row] : csr_starts[row + 1]]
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
        pairs.append(
            np.stack((permutation[starts[rows]], permutation[starts[sources]]))
        )
    return np.concatenate(pairs, axis=1)


def _close_correction(coords, areas, density, pairs, order):
    """Replace only the midpoint term of each listed source square."""
    target, source = pairs
    delta = coords[target] - coords[source]
    nodes, weights = np.polynomial.legendre.leggauss(order)
    halfwidth = np.sqrt(areas[source]) / 2
    inverse_cube = np.zeros(len(source))
    for x, wx in zip(nodes, weights, strict=True):
        for y, wy in zip(nodes, weights, strict=True):
            squared = (
                (delta[:, 0] - halfwidth * x) ** 2
                + (delta[:, 1] - halfwidth * y) ** 2
            )
            inverse_cube += (wx * wy / 4) * squared ** (-1.5)
    midpoint = np.sum(delta**2, axis=1) ** (-1.5)
    changes = -(inverse_cube - midpoint) * areas[source] * density[source] / (2 * np.pi)
    return np.bincount(target, changes, minlength=len(coords))


def _run_fractional_level(
    queue, level, factors=(0.0, 0.6), fmm_order=2, close_orders=(1,)
):
    mesh = meshgen.MeshGen2D(1, level, -0.5, 0.5, queue=queue)
    for _ in range(2):
        centers = mesh.get_cell_centers()
        mesh.update_mesh(-np.linalg.norm(centers + 0.4, axis=1), 0.22, 0.0)
    samples = []
    for factor in factors:
        points, weights, tree, trav = meshgen.build_geometry_info(
            queue.context,
            queue,
            2,
            1,
            mesh,
            bbox=np.array([[-0.5, 0.5]] * 2),
            target_extent_factor=factor,
        )
        tables = [
            fractional_cell_constant_table(2, 0.5, tree.root_extent * 2.0**-k)
            for k in range(tree.nlevels)
        ]
        kernel = tables[0].integral_knl
        operators = FPNDTreeIndependentDataForWrangler(
            queue.context,
            partial(VolumeTaylorMultipoleExpansion, kernel),
            partial(VolumeTaylorLocalExpansion, kernel),
            [kernel],
            exclude_self=True,
        )
        wrangler = FPNDExpansionWrangler(
            tree_indep=operators,
            queue=queue,
            traversal=trav,
            near_field_table=tables,
            dtype=np.float64,
            fmm_level_to_order=lambda *args: fmm_order,
            quad_order=1,
            potential_kind=2,
            self_extra_kwargs={
                "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
            },
        )
        coords = np.array([v.get(queue) for v in points]).T
        rho = np.where(
            coords[:, 0] < -0.2,
            np.exp(-8 * np.sum((coords + 0.32) ** 2, axis=1)),
            0.0,
        )
        dev = cla.to_device(queue, rho)
        (out,) = drive_volume_fmm(
            trav, wrangler, weights * dev, dev, extent_aware=bool(factor)
        )
        direct, cell = _references(coords, weights.get(queue), rho, tree, trav, queue)
        actual = out.get()
        pairs = _close_particle_pairs(tree, trav, queue) if factor else None
        exact_close_change = 0.0
        if pairs is not None:
            targets, sources = pairs
            areas = weights.get(queue)
            delta = coords[targets] - coords[sources]
            exact_pairs = _cell_kernel_integrals(delta, np.sqrt(areas[sources]) / 2)
            midpoint_pairs = (
                -areas[sources] * np.sum(delta**2, axis=1) ** (-1.5) / (2 * np.pi)
            )
            exact_close_change = np.bincount(
                targets,
                (exact_pairs - midpoint_pairs) * rho[sources],
                minlength=len(coords),
            )
        physical_norm = np.linalg.norm(cell)
        for order in close_orders if factor else (1,):
            correction = (
                0.0
                if order == 1 or pairs is None
                else _close_correction(coords, weights.get(queue), rho, pairs, order)
            )
            updated = actual + correction
            discrete = direct + correction
            samples.append(
                {
                    "level": level,
                    "cells": int(tree.ntargets),
                    "target_extent_factor": factor,
                    "close_quadrature_order": order,
                    "list3_close": (
                        len(trav.from_sep_close_smaller_lists) if factor else 0
                    ),
                    "list4_close": (
                        len(trav.from_sep_close_bigger_lists) if factor else 0
                    ),
                    "relative_l2_direct": float(
                        np.linalg.norm(updated - discrete) / np.linalg.norm(discrete)
                    ),
                    "relative_l2_expansion_vs_cell": float(
                        np.linalg.norm(updated - discrete) / physical_norm
                    ),
                    "relative_l2_close_quadrature": float(
                        np.linalg.norm(correction - exact_close_change) / physical_norm
                    ),
                    "relative_l2_far_quadrature": float(
                        np.linalg.norm(direct + exact_close_change - cell)
                        / physical_norm
                    ),
                    "absolute_l2_expansion": float(
                        np.linalg.norm(updated - discrete)
                    ),
                    "relative_l2_cell": float(
                        np.linalg.norm(updated - cell) / np.linalg.norm(cell)
                    ),
                }
            )
    return samples


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cell_constant_self_and_far_entries(dim):
    """Check cell cancellation and scaling against independent 1D face flux."""
    h = 0.7
    table = fractional_cell_constant_table(dim, 0.5, h)
    self_case = table.case_indices[table.case_encode([0]*dim)]
    assert table.get_entry_data(self_case) == 0
    assert table.kernel_exterior_normalizers[0] > 0
    # The kernel is negative in disjoint cells and homogeneous of degree -1
    # after integration; check every tabulated displacement.
    unit = fractional_cell_constant_table(dim, 0.5, 1., integration_order=32)
    np.testing.assert_allclose(table.data*h, unit.data, rtol=1e-10, atol=1e-13)
    assert np.all(np.delete(table.data, self_case) < 0)
    if dim == 1:
        vector = [4]
        case = table.case_indices[table.case_encode(vector)]
        target = table.find_target_point(0, case)[0]
        exact = (1/target - 1/(target-h))/pi
        assert table.get_entry_data(case) == pytest.approx(exact, rel=1e-12)
    elif dim == 2:
        for vector in product((-4, 4), repeat=2):
            case = table.case_indices[table.case_encode(vector)]
            target = table.find_target_point(0, case)
            signed_flux = 0.
            for axis in (0, 1):
                a, b = -target[1-axis], h-target[1-axis]
                for t in (target[axis], h-target[axis]):
                    signed_flux += (b/np.hypot(t, b)-a/np.hypot(t, a))/t
            assert table.get_entry_data(case) == pytest.approx(signed_flux/(2*pi), rel=1e-12)


def test_fractional_fmm_graded_refinement(record_property):
    """Keep point-expansion error separate from midpoint cell quadrature error."""
    import json
    from _opencl_test_utils import create_table_build_queue_or_skip

    queue = create_table_build_queue_or_skip()
    series = [_run_fractional_level(queue, level) for level in (2, 3)]
    record_property("fractional_extent_series", json.dumps(series))
    for baseline, extent in series:
        assert baseline["cells"] == extent["cells"] > 0
        assert extent["list3_close"] > 0 and extent["list4_close"] > 0
        assert extent["relative_l2_direct"] < baseline["relative_l2_direct"]
        assert extent["relative_l2_cell"] < 0.05
    assert series[1][1]["cells"] > series[0][1]["cells"]


def test_device_payload_tracks_changed_fractional_exterior():
    from collections import OrderedDict
    from _opencl_test_utils import create_table_build_queue_or_skip
    from volumential.fmm import NearFieldPayloadCacheMixin

    queue = create_table_build_queue_or_skip()
    table = fractional_cell_constant_table(2, .5, 1.)
    cache = NearFieldPayloadCacheMixin()
    cache.potential_kind = 2
    cache._nearfield_device_payload_cache = OrderedDict()
    cache._nearfield_device_payload_cache_max = 3
    args = ("unchanged table entries", queue, table, [table], np.dtype(np.float64))
    original = cache._get_cached_nearfield_payload(*args)
    old_values = original["get_grouped_orbit_matrices"]().exterior_mode_nmlz
    assert cache._get_cached_nearfield_payload(*args) is original
    table.kernel_exterior_normalizers *= 2
    updated = cache._get_cached_nearfield_payload(*args)
    np.testing.assert_allclose(
        updated["get_grouped_orbit_matrices"]().exterior_mode_nmlz, 2 * old_values
    )
    table.kernel_exterior_normalizers[:] = np.nan
    with pytest.raises(ValueError, match="positive exterior normalizer"):
        cache._get_cached_nearfield_payload(*args)


@pytest.mark.parametrize("point_sum", [True, False])
def test_fractional_evaluation_rejects_missing_diagonal_or_target_density(point_sum):
    from types import SimpleNamespace
    from volumential.fmm.driver import ExpansionWranglerInterface
    from volumential.fmm.driver import drive_volume_fmm

    class Wrangler(ExpansionWranglerInterface):
        dtype = np.float64
        potential_kind = 2

    tree = SimpleNamespace(nsources=1, ntargets=2, sources_are_targets=False)
    message = "omits the fractional self" if point_sum else "target density on source nodes"
    with pytest.raises(ValueError, match=message):
        drive_volume_fmm(SimpleNamespace(tree=tree), Wrangler(), np.ones(1), np.ones(1),
                         direct_evaluation=point_sum, auto_interpolate_targets=False)


def test_close_quadrature_refinement_study(record_property):
    """Compare fixed-traversal rules on all targets, keeping absolute FMM error fixed."""
    import json
    from _opencl_test_utils import create_table_build_queue_or_skip

    queue = create_table_build_queue_or_skip()
    series = [
        _run_fractional_level(queue, level, close_orders=(1, 2, 4, 8))
        for level in (2, 3, 4)
    ]
    record_property("fractional_close_quadrature", json.dumps(series))
    for baseline, *fixed in series:
        np.testing.assert_allclose([r["absolute_l2_expansion"] for r in fixed],
                                   fixed[0]["absolute_l2_expansion"], rtol=1e-10, atol=1e-13)
        assert all(np.isfinite(r["relative_l2_cell"]) for r in [baseline, *fixed])
        assert all(r["list3_close"] and r["list4_close"] for r in fixed)


def test_close_quadrature_changes_only_listed_source_target_pairs():
    from scipy.integrate import dblquad

    centers = np.array([[0.2, -0.1], [1.1, 0.65], [-0.65, 0.8]])
    areas = np.array([0.25, 0.4**2, 0.3**2])
    density = np.array([1.7, -0.8, 0.4])
    pairs = np.array([[0, 0, 1], [2, 1, 0]])
    expected = np.zeros(3)
    for target, source in pairs.T:
        dx, dy = centers[target] - centers[source]
        h = np.sqrt(areas[source])/2
        def integrand(y, x):
            return ((dx-x)**2 + (dy-y)**2)**(-1.5)
        exact = dblquad(integrand, -h, h, -h, h)[0]
        midpoint = areas[source]*(dx*dx+dy*dy)**(-1.5)
        expected[target] -= density[source]*(exact-midpoint)/(2*np.pi)
    actual = _close_correction(centers, areas, density, pairs, 8)
    np.testing.assert_allclose(actual, expected, atol=2e-14)
