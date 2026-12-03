"""Measure one native 2D Laplace volume FMM in a fresh Linux OpenCL process."""

import argparse
import json
import platform
from importlib.util import find_spec
import os
import resource
import runpy
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pyopencl as cl
from sumpy.expansion import DefaultExpansionFactory
from sumpy.kernel import LaplaceKernel

from volumential.expansion_wrangler_fpnd import FPNDTreeIndependentDataForWrangler
from volumential.nearfield_potential_table import DuffyBuildConfig
from volumential.table_manager import NearFieldInteractionTableManager


def run(geometry, level, cache, device_class, q=4, order=12, extent=0.):
    if platform.system() != "Linux":
        raise ValueError("peak RSS units in this benchmark require Linux")
    from sumpy.tools import _get_fft_backend

    example = runpy.run_path(str(Path(__file__).resolve().parents[1]
                                 / "examples" / "laplace2d_adaptive.py"))
    device, = cl.create_some_context(interactive=False).devices
    required_type = {"cpu": cl.device_type.CPU, "gpu": cl.device_type.GPU}[device_class]
    if not device.type & required_type or not device.double_fp_config:
        raise ValueError(f"PYOPENCL_CTX must select a double-precision {device_class}")
    ctx = cl.Context([device])
    queue = cl.CommandQueue(ctx)
    alpha = 120.

    def solution(_, x):
        return np.exp(-alpha*np.sum(x*x, axis=0))

    def density(queue, x):
        return (4*alpha-4*alpha**2*np.sum(x*x, axis=0))*solution(queue, x)

    with NearFieldInteractionTableManager(str(cache), root_extent=2, queue=queue) as manager:
        table, _ = manager.get_table(
            2, "Laplace", q, queue=queue, build_config=DuffyBuildConfig(
                radial_rule="tanh-sinh-fast", regular_quad_order=4*q, radial_quad_order=10*q))
    kernel = LaplaceKernel(2)
    factory = DefaultExpansionFactory()
    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx, partial(factory.get_multipole_expansion_class(kernel), kernel),
        partial(factory.get_local_expansion_class(kernel), kernel), [kernel], exclude_self=True)
    setup_start = perf_counter()
    if geometry == "uniform":
        mesh = example["mg"].MeshGen2D(q, level, -.5, .5, queue=queue)
    else:
        mesh, _ = example["build_adaptive_mesh"](queue, q, 4**(level-1), density)
    setup_s = perf_counter()-setup_start
    times = []
    for _ in range(4):
        result = example["solve"](
            ctx, queue, mesh, q_order=q, m_order=order, nftable=table,
            tree_indep=tree_indep, source_eval=density, solution_eval=solution,
            measure_fmm=True, target_extent_factor=extent)
        times.append(result["fmm_seconds"])
    peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    warm = median(times[1:])
    n = result["nodes"].shape[1]
    if not np.isfinite(result["rel_l2_error"]) or result["rel_l2_error"] > 0.01:
        raise ValueError(f"failed weighted relative L2 tolerance: {result['rel_l2_error']}")
    return dict(geometry=geometry, level=level, q_order=q, fmm_order=order,
                target_extent_factor=extent, close_box_entries=result["close_box_entries"],
                nodes=n, leaves=result["n_leaves"], leaf_levels=result["leaf_levels"],
                mesh_setup_s=setup_s, first_fmm_s=times[0], warm_fmm_s=warm,
                targets_per_second=n/warm,
                peak_rss_mib=peak_mib,
                relative_l2=result["rel_l2_error"], tolerance=.01,
                device_class=device_class, device=device.name,
                driver=device.driver_version, platform=device.platform.version,
                fft_backend=_get_fft_backend(queue).name, pyvkfft=find_spec("pyvkfft") is not None,
                omp_threads=os.environ.get("OMP_NUM_THREADS"),
                pocl_threads=os.environ.get("POCL_MAX_PTHREAD_COUNT"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", choices=["uniform", "graded"], required=True)
    parser.add_argument("--level", type=int, choices=range(3, 9), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device-class", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--q-order", type=int, choices=range(3, 9), default=4,
                        help="source quadrature nodes per axis and near-field table order")
    parser.add_argument("--fmm-order", type=int, choices=range(4, 25), default=12,
                        help="multipole/local expansion order")
    parser.add_argument("--target-extent-factor", type=float, default=0.,
                        help="radius in leaf widths for direct separated-close interactions")
    args = parser.parse_args()
    if not np.isfinite(args.target_extent_factor) or args.target_extent_factor < 0:
        parser.error("target extent factor must be finite and nonnegative")
    print(json.dumps(run(args.geometry, args.level, args.cache, args.device_class,
                         args.q_order, args.fmm_order, args.target_extent_factor)))
