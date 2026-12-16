"""Shared refinement driver for 2D mixed Laplace and screened volume tests."""

from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.polynomial import Polynomial

import pyopencl.array as cla
from pytools.obj_array import new_1d
from sumpy.expansion import DefaultExpansionFactory
from sumpy.kernel import (
    AxisTargetDerivative,
    DirectionalSourceDerivative,
    HelmholtzKernel,
    LaplaceKernel,
    YukawaKernel,
)

from volumential.extensions.mixed_laplace import (
    build_mixed_screened_table,
    mixed_laplace_table,
)
from volumential.fmm import (
    FPNDFMMLibExpansionWrangler,
    FPNDFMMLibTreeIndependentDataForWrangler,
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
)
from volumential.fmm.driver import drive_volume_fmm
from volumential.mesh import meshgen
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


def run_mixed_refinement(
    queue,
    levels=(2, 3, 4),
    q=3,
    backend="fmmlib",
    equation="laplace",
    parameter=1.3,
    split=False,
):
    """Evaluate 2D mixed volume potential against a compact manufactured solution."""
    direction = np.array([0.6, -0.8])
    p = Polynomial([1.0, 0.0, -4.0]) ** 4
    dp, ddp = p.deriv(), p.deriv(2)
    base = {
        "laplace": LaplaceKernel,
        "helmholtz": HelmholtzKernel,
        "yukawa": YukawaKernel,
    }[equation](2)
    if equation == "yukawa" and backend == "fmmlib":
        raise ValueError("Yukawa requires the Sumpy backend")
    kernel_kwargs = {}
    if equation == "helmholtz":
        kernel_kwargs[base.helmholtz_k_name] = parameter
    if equation == "yukawa":
        kernel_kwargs[base.yukawa_lambda_name] = parameter
    tables = []
    online_split = split and backend == "sumpy" and equation != "laplace"
    if equation == "laplace" or online_split:
        with (
            TemporaryDirectory() as tmp,
            NearFieldInteractionTableManager(
                str(Path(tmp) / "table.sqlite"), 1.0
            ) as manager,
        ):
            for axis in (0, 1):
                first = AxisTargetDerivative(axis, LaplaceKernel(2))
                gradient, _ = manager.get_table(
                    2,
                    repr(first),
                    q,
                    sumpy_knl=first,
                    queue=queue,
                    build_config=DuffyBuildConfig(
                        regular_quad_order=32, radial_quad_order=61
                    ),
                )
                tables.append(
                    mixed_laplace_table(gradient, source_direction=direction)
                )
    out_kernels = [
        AxisTargetDerivative(axis, DirectionalSourceDerivative(base, "direction"))
        for axis in (0, 1)
    ]
    if backend == "fmmlib":
        operators = FPNDFMMLibTreeIndependentDataForWrangler(
            queue.context, None, None, out_kernels
        )
    elif backend == "sumpy":
        factory = DefaultExpansionFactory()
        operators = FPNDSumpyTreeIndependentDataForWrangler(
            queue.context,
            partial(factory.get_multipole_expansion_class(base), base),
            partial(factory.get_local_expansion_class(base), base),
            out_kernels,
            exclude_self=True,
            source_kernels=[out_kernels[0].inner_kernel],
        )
    else:
        raise ValueError("backend must be fmmlib or sumpy")
    results = []
    for level in levels:
        mesh = meshgen.MeshGen2D(q, level, -0.5, 0.5, queue=queue)
        points, weights, tree, traversal = meshgen.build_geometry_info(
            queue.context, queue, 2, q, mesh, bbox=np.array([[-0.5, 0.5]] * 2)
        )
        x, y = [v.get(queue) for v in points]
        rho = -(ddp(x) * p(y) + p(x) * ddp(y))
        if equation != "laplace":
            leaf_levels = np.unique(
                tree.box_levels.get(queue)[traversal.target_boxes.get(queue)]
            )
            if len(leaf_levels) != 1:
                raise ValueError("the refinement experiment requires a uniform mesh")
            extent = float(tree.root_extent) * 0.5 ** int(leaf_levels[0])
            if not online_split:
                tables = [
                    build_mixed_screened_table(
                        queue,
                        base,
                        axis,
                        q,
                        extent,
                        parameter,
                        source_direction=direction,
                        split=split,
                    )
                    for axis in (0, 1)
                ]
            sign = -1 if equation == "helmholtz" else 1
            rho += sign * parameter**2 * p(x) * p(y)
        value_dtype = np.float64 if equation == "laplace" else np.complex128
        kwargs = {
            "near_field_table": {
                repr(kernel): [tbl]
                for kernel, tbl in zip(out_kernels, tables, strict=True)
            },
            "dtype": value_dtype,
            "kernel_extra_kwargs": kernel_kwargs,
            "fmm_level_to_order": lambda *args: 14,
            "quad_order": q,
            "traversal": traversal,
            "list4_upsampling": 1,
            "source_extra_kwargs": {
                "direction": new_1d(
                    [cla.to_device(queue, np.full_like(x, v)) for v in direction]
                )
            },
            "list1_extra_kwargs": {
                "kernel_scaling_code": "1.0",
                "kernel_displacement_code": "0.0",
            },
        }
        if backend == "fmmlib":
            wrangler = FPNDFMMLibExpansionWrangler(operators, queue, tree, **kwargs)
            result = drive_volume_fmm(
                traversal, wrangler, rho * weights.get(queue), rho
            )
            actual = np.asarray(list(result))
        else:
            wrangler = FPNDSumpyExpansionWrangler(
                operators,
                queue,
                self_extra_kwargs={
                    "target_to_source": np.arange(len(x), dtype=np.int32)
                },
                **kwargs,
            )
            assert wrangler.screened_mixed_split == online_split
            values = cla.to_device(queue, rho.astype(value_dtype))
            result = drive_volume_fmm(traversal, wrangler, values * weights, values)
            actual = np.asarray([out.get(queue) for out in result])
        # G * (-Laplace u) = u for this compactly supported C^3 function.
        reference = -np.stack(
            (
                direction[0] * ddp(x) * p(y) + direction[1] * dp(x) * dp(y),
                direction[0] * dp(x) * dp(y) + direction[1] * p(x) * ddp(y),
            )
        )
        results.append(
            {
                "level": level,
                "targets": len(x),
                "volume_nodes_per_axis": q,
                "relative_l2": float(
                    np.linalg.norm(actual - reference) / np.linalg.norm(reference)
                ),
                "max_absolute": float(np.max(np.abs(actual - reference))),
            }
        )
    return results
