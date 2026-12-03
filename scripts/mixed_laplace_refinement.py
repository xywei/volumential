"""Test the full 2D mixed Laplace volume field against a compact manufactured potential."""

import argparse
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from numpy.polynomial import Polynomial
from sumpy.kernel import AxisTargetDerivative, LaplaceKernel

from volumential import meshgen
from volumential.expansion_wrangler_fpnd import (
    FPNDFMMLibExpansionWrangler, FPNDFMMLibTreeIndependentDataForWrangler,
    FPNDSumpyExpansionWrangler, FPNDSumpyTreeIndependentDataForWrangler,
)
from volumential.mixed_laplace import mixed_laplace_table
from volumential.nearfield_potential_table import DuffyBuildConfig
from volumential.table_manager import NearFieldInteractionTableManager
from volumential.volume_fmm import drive_volume_fmm


def run(queue, levels=(2, 3, 4), q=3, backend="fmmlib"):
    direction = np.array([0.6, -0.8])
    p = Polynomial([1., 0., -4.])**4
    dp, ddp = p.deriv(), p.deriv(2)
    tables = []
    with TemporaryDirectory() as tmp, NearFieldInteractionTableManager(
            str(Path(tmp)/"table.sqlite"), 1.) as manager:
        for axis in (0, 1):
            first = AxisTargetDerivative(axis, LaplaceKernel(2))
            gradient, _ = manager.get_table(
                2, repr(first), q, sumpy_knl=first, queue=queue,
                build_config=DuffyBuildConfig(regular_quad_order=32, radial_quad_order=61))
            tables.append(mixed_laplace_table(gradient, source_direction=direction))
    out_kernels = [tbl.integral_knl for tbl in tables]
    if backend == "fmmlib":
        operators = FPNDFMMLibTreeIndependentDataForWrangler(queue.context, None, None, out_kernels)
    elif backend == "sumpy":
        from sumpy.expansion import DefaultExpansionFactory
        base = LaplaceKernel(2)
        factory = DefaultExpansionFactory()
        operators = FPNDSumpyTreeIndependentDataForWrangler(
            queue.context, partial(factory.get_multipole_expansion_class(base), base),
            partial(factory.get_local_expansion_class(base), base), out_kernels,
            exclude_self=True, source_kernels=[out_kernels[0].inner_kernel])
    else:
        raise ValueError("backend must be fmmlib or sumpy")
    results = []
    for level in levels:
        mesh = meshgen.MeshGen2D(q, level, -.5, .5, queue=queue)
        points, weights, tree, traversal = meshgen.build_geometry_info(
            queue.context, queue, 2, q, mesh, bbox=np.array([[-.5,.5]]*2))
        x, y = [v.get(queue) for v in points]
        rho = -(ddp(x)*p(y)+p(x)*ddp(y))
        from pytools.obj_array import new_1d
        kwargs = dict(near_field_table={repr(tbl.integral_knl): [tbl] for tbl in tables},
                      dtype=np.float64, fmm_level_to_order=lambda *args: 14, quad_order=q,
                      traversal=traversal, list4_upsampling=1,
                      source_extra_kwargs={"direction": new_1d([cla.to_device(queue, np.full_like(x, v))
                                                               for v in direction])},
                      list1_extra_kwargs={"kernel_scaling_code": "1.0", "kernel_displacement_code": "0.0"})
        if backend == "fmmlib":
            wrangler = FPNDFMMLibExpansionWrangler(operators, queue, tree, **kwargs)
            result = drive_volume_fmm(traversal, wrangler, rho*weights.get(queue), rho)
            actual = np.asarray(list(result))
        else:
            wrangler = FPNDSumpyExpansionWrangler(
                operators, queue, self_extra_kwargs={"target_to_source": np.arange(len(x), dtype=np.int32)},
                **kwargs)
            values = cla.to_device(queue, rho)
            result = drive_volume_fmm(traversal, wrangler, values*weights, values)
            actual = np.asarray([out.get(queue) for out in result])
        # G * (-Laplace u) = u for this compactly supported C^3 function.
        reference = -np.stack((direction[0]*ddp(x)*p(y)+direction[1]*dp(x)*dp(y),
                               direction[0]*dp(x)*dp(y)+direction[1]*p(x)*ddp(y)))
        results.append(dict(level=level, targets=len(x), volume_nodes_per_axis=q,
                            relative_l2=float(np.linalg.norm(actual-reference)/np.linalg.norm(reference)),
                            max_absolute=float(np.max(abs(actual-reference)))))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--backend", choices=["fmmlib", "sumpy"], default="fmmlib")
    args = parser.parse_args()
    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    print(json.dumps(run(queue, args.levels, backend=args.backend), indent=2))
