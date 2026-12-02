from types import SimpleNamespace

import numpy as np
import pytest


@pytest.mark.parametrize("mode", ["target", "source", "mixed-and-source"])
def test_fmmlib_far_derivatives_match_separated_dipole_and_charge_cloud(mode, monkeypatch):
    """Exercise all FMM stages on targets whose neighbors carry zero charge."""
    pytest.importorskip("pyfmmlib")
    import pyopencl.array as cla
    from _opencl_test_utils import create_table_build_queue_or_skip
    from sumpy.kernel import AxisTargetDerivative, DirectionalSourceDerivative, LaplaceKernel

    import volumential.meshgen as mg
    from volumential.expansion_wrangler_fpnd import (
        FPNDFMMLibExpansionWrangler, FPNDFMMLibTreeIndependentDataForWrangler,
    )
    from volumential.volume_fmm import drive_volume_fmm

    queue = create_table_build_queue_or_skip()
    ctx = queue.context
    mesh = mg.MeshGen2D(1, 3, -0.5, 0.5, queue=queue)
    qpoints, _, tree, traversal = mg.build_geometry_info(
        ctx, queue, 2, 1, mesh, bbox=np.array([[-0.5, 0.5]]*2))
    coords = np.array([x.get(queue) for x in qpoints])
    laplace = LaplaceKernel(2)
    v = np.array([0.3, -0.8])
    dipole = DirectionalSourceDerivative(laplace, "direction")
    if mode == "source":
        kernels = [dipole]
    elif mode == "target":
        kernels = [AxisTargetDerivative(1, laplace)]
    else:
        kernels = [AxisTargetDerivative(1, dipole), dipole, AxisTargetDerivative(0, dipole)]
    tree_indep = FPNDFMMLibTreeIndependentDataForWrangler(ctx, None, None, kernels)
    dirs = [cla.to_device(queue, np.full(coords.shape[1], value)) for value in v]
    layout = SimpleNamespace(source_box_extent=1., quad_order=1, is_built=True)
    wrangler = FPNDFMMLibExpansionWrangler(
        tree_indep, queue, tree, {repr(k): [layout] for k in kernels}, np.complex128,
        lambda *args: 16, 1, source_extra_kwargs={} if mode=="target" else {"direction": dirs},
        traversal=traversal, list4_upsampling=1)
    # No list-1 entry contributes on these targets. Avoid tabulating an
    # unnecessary singular self term, particularly for the mixed derivative.
    monkeypatch.setattr(wrangler, "eval_direct", lambda *args: (wrangler.output_zeros(), None))
    src = coords[0] < -0.25
    tgt = coords[0] > 0.25
    weights = np.where(src, 1 + coords[0] - 0.5*coords[1], 0.)
    actual = drive_volume_fmm(traversal, wrangler, weights, weights)
    d = coords[:, tgt, None] - coords[:, None, src]
    r2 = np.sum(d*d, axis=0)
    proj = np.einsum("i,its->ts", v, d)
    if mode == "target":
        operators = [-d[1]/r2]
    elif mode == "source":
        operators = [proj/r2]
    else:
        grad = [v[i]/r2-2*d[i]*proj/r2**2 for i in range(2)]
        operators = [grad[1], proj/r2, grad[0]]
    actual_components = [actual] if len(kernels) == 1 else actual
    for computed, operator in zip(actual_components, operators, strict=True):
        reference = (operator@weights[src])/(2*np.pi)
        np.testing.assert_allclose(computed[tgt], reference, rtol=1e-6, atol=1e-8)
