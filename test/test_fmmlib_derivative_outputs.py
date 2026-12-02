from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize(("dim", "equation", "mode"), [
    (2, "laplace", "target"), (2, "laplace", "source"),
    (2, "laplace", "mixed-and-source"), (2, "helmholtz", "mixed-and-source"),
    (3, "laplace", "mixed-and-source"), (3, "helmholtz", "mixed-and-source"),
])
def test_fmmlib_far_derivatives_match_separated_dipole_and_charge_cloud(dim, equation, mode, monkeypatch):
    """Exercise all FMM stages on targets whose neighbors carry zero charge."""
    pytest.importorskip("pyfmmlib")
    import pyopencl.array as cla
    from _opencl_test_utils import create_table_build_queue_or_skip
    from sumpy.kernel import AxisTargetDerivative, DirectionalSourceDerivative, HelmholtzKernel, LaplaceKernel

    import volumential.meshgen as mg
    from volumential.expansion_wrangler_fpnd import (
        FPNDFMMLibExpansionWrangler, FPNDFMMLibTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    queue = create_table_build_queue_or_skip()
    ctx = queue.context
    mesh = {2: mg.MeshGen2D, 3: mg.MeshGen3D}[dim](1, 3, -0.5, 0.5, queue=queue)
    qpoints, _, tree, traversal = mg.build_geometry_info(
        ctx, queue, dim, 1, mesh, bbox=np.array([[-0.5, 0.5]]*dim))
    coords = np.array([x.get(queue) for x in qpoints])
    split_targets = equation == "helmholtz"
    target_coords = coords.copy()
    if split_targets:
        # Shift every target within its leaf, preserving the box ranges and
        # permutation while evaluating far fields on distinct coordinates.
        from pytools.obj_array import new_1d as obj_array_1d
        shift = 0.015625
        target_coords[-1] += shift
        moved = obj_array_1d([((axis.with_queue(queue) + shift).with_queue(None)
                               if i == dim-1 else axis)
                              for i, axis in enumerate(tree.targets)])
        tree = replace(tree, targets=moved, sources_are_targets=False)
        traversal = replace(traversal, tree=tree)
    k = 1.3 if equation == "helmholtz" else 0.
    base = HelmholtzKernel(dim) if k else LaplaceKernel(dim)
    v = np.array([0.3, -0.8, 0.2][:dim])
    dipole = DirectionalSourceDerivative(base, "direction")
    if mode == "source":
        kernels = [dipole]
    elif mode == "target":
        kernels = [AxisTargetDerivative(1, base)]
    else:
        kernels = [AxisTargetDerivative(1, dipole), dipole, AxisTargetDerivative(0, dipole)]
    tree_indep = FPNDFMMLibTreeIndependentDataForWrangler(ctx, None, None, kernels)
    dirs = [cla.to_device(queue, np.full(coords.shape[1], value)) for value in v]
    layout = SimpleNamespace(source_box_extent=1., quad_order=1, is_built=True)
    wrangler = FPNDFMMLibExpansionWrangler(
        tree_indep, queue, tree, {repr(k): [layout] for k in kernels}, np.complex128,
        lambda *args: 16, 1, source_extra_kwargs={} if mode=="target" else {"direction": dirs},
        kernel_extra_kwargs={base.helmholtz_k_name: k} if k else {},
        traversal=traversal, list4_upsampling=1)
    # No list-1 entry contributes on these targets. Avoid tabulating an
    # unnecessary singular self term, particularly for the mixed derivative.
    monkeypatch.setattr(wrangler, "eval_direct", lambda *args: (wrangler.output_zeros(), None))
    src = coords[0] < -0.25
    tgt = coords[0] > 0.25
    weights = np.where(src, 1 + coords[0] - 0.5*coords[1], 0.)
    actual = drive_volume_fmm(traversal, wrangler, weights, weights)
    d = target_coords[:, tgt, None] - coords[:, None, src]
    r2 = np.sum(d*d, axis=0)
    proj = np.einsum("i,its->ts", v, d)
    r = np.sqrt(r2)
    if dim == 2 and not k:
        first = -1/(2*np.pi*r)
        second = 1/(2*np.pi*r2)
    elif dim == 2:
        from scipy.special import hankel1
        first = -.25j*k*hankel1(1, k*r)
        second = -.125j*k*k*(hankel1(0, k*r)-hankel1(2, k*r))
    else:
        green = np.exp(1j*k*r)/(4*np.pi*r)
        first = green*(1j*k-1/r)
        second = green*((1j*k-1/r)**2 + 1/r2)
    if mode == "target":
        operators = [first*d[1]/r]
    elif mode == "source":
        operators = [-first*proj/r]
    else:
        grad = [-first*v[i]/r-(second-first/r)*d[i]*proj/r2 for i in range(dim)]
        operators = [grad[1], -first*proj/r, grad[0]]
    actual_components = [actual] if len(kernels) == 1 else actual
    for computed, operator in zip(actual_components, operators, strict=True):
        reference = operator@weights[src]
        np.testing.assert_allclose(computed[tgt], reference, rtol=1e-6, atol=1e-8)
