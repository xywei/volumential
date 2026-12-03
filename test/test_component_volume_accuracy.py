"""Native volume solves for Cartesian kernel components with independent references."""

from functools import partial

import numpy as np
import pyopencl.array as cla
import pytest
from sumpy.expansion import DefaultExpansionFactory

from _opencl_test_utils import create_table_build_queue_or_skip
from test_component_validation_matrix import CASES, cube_rule, kernel_and_reference
from volumential import meshgen as mg
from volumential.expansion_wrangler_fpnd import (
    FPNDExpansionWrangler,
    FPNDTreeIndependentDataForWrangler,
)
from volumential.table_manager import NearFieldInteractionTableManager
from volumential.volume_fmm import drive_volume_fmm


def _volume_error(queue, manager, dim, kernel, closed, level, *, fractional):
    """Drive the volume solver and integrate the active octant independently."""
    degree = 1
    mesh_class = mg.MeshGen2D if dim == 2 else mg.MeshGen3D
    ctx = queue.context
    mesh = mesh_class(degree, level + 1, -0.5, 0.5, queue=queue)
    points, weights, tree, trav = mg.build_geometry_info(
        ctx, queue, dim, degree, mesh, bbox=np.tile([-0.5, 0.5], (dim, 1))
    )
    coords = np.array([axis.get(queue) for axis in points])

    # An affine physical density prevents the harmonic mean-value
    # cancellation of a constant cube at its midpoint. The numerical
    # density is piecewise constant and is refined on the same fixed cube.
    def density_at(points):
        return 1 + 4 * (points[0] + 0.375) + 2 * (points[1] + 0.375)

    field = np.where(np.all(coords < -0.25, axis=0), density_at(coords), 0.0)
    probes = np.all(coords > 0, axis=0)
    assert np.count_nonzero(field) == (2 ** (level - 2)) ** dim
    if fractional:
        from volumential.fractional import fractional_cell_constant_table

        table = fractional_cell_constant_table(dim, 0.5, tree.root_extent / 2**level)
        kernel = table.integral_knl
    else:
        table, _ = manager.get_table(
            dim,
            repr(kernel),
            degree,
            sumpy_knl=kernel,
            source_box_level=level,
            queue=queue,
        )
    base_kernel = kernel.get_base_kernel()
    factory = DefaultExpansionFactory()
    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(factory.get_multipole_expansion_class(base_kernel), base_kernel),
        partial(factory.get_local_expansion_class(base_kernel), base_kernel),
        [kernel],
        exclude_self=True,
    )
    dtype = np.complex128 if kernel.is_complex_valued else np.float64
    wrangler = FPNDExpansionWrangler(
        tree_indep,
        queue,
        traversal=trav,
        near_field_table=table,
        dtype=dtype,
        fmm_level_to_order=lambda *args: 3,
        quad_order=degree,
        potential_kind=2 if fractional else 1,
        self_extra_kwargs={
            "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
        },
    )
    density = cla.to_device(queue, field.astype(dtype))
    (result,) = drive_volume_fmm(trav, wrangler, density * weights, density)
    ref_nodes, ref_weights = cube_rule(*np.polynomial.legendre.leggauss(10), dim)
    sources = -0.375 + 0.125 * ref_nodes
    result = result.get(queue)
    if level == 2:
        # On this mesh all active density is in one box. Its diagonal
        # neighbor exercises a nonzero List 1 table entry in the full solve.
        adjacent = np.flatnonzero(np.all(np.isclose(coords, -0.125), axis=0)).item()
        d = coords[:, adjacent, None] - sources
        near_reference = (0.125**dim) * np.dot(
            ref_weights, closed(d, np.linalg.norm(d, axis=0))
        )
        np.testing.assert_allclose(
            result[adjacent], near_reference, rtol=1e-5, atol=1e-12
        )
    reference_weights = ref_weights * density_at(sources)
    exact = []
    for target in coords[:, probes].T:
        d = target[:, None] - sources
        exact.append(
            (0.125**dim)
            * np.dot(reference_weights, closed(d, np.linalg.norm(d, axis=0)))
        )
    exact = np.asarray(exact)
    return np.linalg.norm(result[probes] - exact) / np.linalg.norm(exact)


@pytest.mark.full_accuracy
@pytest.mark.parametrize(
    ("family", "dim"),
    [(f, d) for f, d in CASES if f not in ("laplace", "helmholtz", "yukawa")]
    + [("fractional", 2), ("fractional", 3), ("cahn-hilliard", 2)],
    ids=lambda value: str(value),
)
def test_volume_refinement(tmp_path, family, dim, record_property):
    queue = create_table_build_queue_or_skip()
    if family == "fractional":
        # The target density vanishes at every comparison point. For s=1/2
        # this leaves the ordinary off-diagonal physical cell integral.
        from math import gamma, pi

        kernel = None
        constant = -gamma((dim + 1) / 2) / pi ** ((dim + 1) / 2)

        def closed(displacement, radius):
            return constant / radius ** (dim + 1)
    elif family == "cahn-hilliard":
        from scipy.special import k0
        from volumential.table_manager import CahnHilliardKernel

        kernel = CahnHilliardKernel(2, 5.0, 4.0)

        def closed(displacement, radius):
            return (k0(radius) - k0(2 * radius)) / (6 * np.pi)
    else:
        kernel, closed, _ = kernel_and_reference(family, dim)
    dtype = (
        np.complex128
        if kernel is not None and kernel.is_complex_valued
        else np.float64
    )
    with NearFieldInteractionTableManager(
        str(tmp_path / "tables.sqlite"), root_extent=1, dtype=dtype, queue=queue
    ) as manager:
        errors = [
            _volume_error(
                queue,
                manager,
                dim,
                kernel,
                closed,
                level,
                fractional=family == "fractional",
            )
            for level in ((2, 3, 4) if dim == 2 or family == "fractional" else (2, 3))
        ]
    for level, error in enumerate(errors, start=2):
        record_property(f"relative_l2_level_{level}", float(error))
    assert np.isfinite(errors).all()
    assert all(
        fine < coarse for coarse, fine in zip(errors, errors[1:], strict=False)
    ), errors
    assert errors[-1] < 0.02, errors
