"""Time a fresh reflected List 4 plan and repeated applications on the #204 trees.

From a Volumential checkout with test dependencies, select a CPU OpenCL
device, place the checkout and test/ on PYTHONPATH, and run::

    python scripts/benchmark_list4_reflections.py --table-cache /tmp/list4.sqlite 4/2

Omit 4/2 to measure all ten CPU configurations. A stored near-field table
or OpenCL compiler cache may be reused. A fresh wrangler owns its matrix
bank. The phase diagnostic is a separate first call after the timing samples.
"""

import argparse
import json
import time
from functools import partial
import numpy as np
import pyopencl as cl
import pyopencl.array as ca
from pytools.obj_array import new_1d
from test_list4_upsampling import _split_twice_geometry
from test_volume_fmm import _get_laplace_3d_table
import volumential.meshgen as mg
from sumpy.kernel import LaplaceKernel
from sumpy.expansion import DefaultExpansionFactory
from volumential.expansion_wrangler_fpnd import (
    FPNDExpansionWrangler,
    FPNDTreeIndependentDataForWrangler,
)


def run(n, q, table_cache):
    d = 3
    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    assert ctx.devices[0].type & cl.device_type.CPU
    assert (
        "pocl" in ctx.devices[0].platform.name.lower()
        or "portable computing language" in ctx.devices[0].platform.name.lower()
    )
    assert "cl_khr_fp64" in ctx.devices[0].extensions.split()
    if n == 4:
        pts, w, t, v = _split_twice_geometry(ctx, queue, d, q)
    else:
        mesh = mg.MeshGen3D(
            q, n.bit_length(), -0.5, 0.5, queue=queue
        )
        center = np.array([0.1, 0.07, 0.04][:d])
        radii = [0.12, 0.12] if n == 8 else [0.1, 0.05]
        for r in radii:
            sides = 0.5 * mesh.get_cell_measures() ** (1 / d)
            gaps = np.maximum(abs(mesh.get_cell_centers() - center) - sides[:, None], 0)
            flags = np.zeros(mesh.boxtree.nboxes, bool)
            flags[mesh.boxtree.active_boxes.get()[np.linalg.norm(gaps, axis=1) < r]] = (
                True
            )
            mesh.boxtree.refine_and_coarsen(
                refine_flags=flags, coarsen_flags=np.zeros_like(flags)
            )
        pts, w, t, v = mg.build_geometry_info(
            ctx, queue, d, q, mesh, bbox=np.array([[-0.5, 0.5]] * d)
        )
    k = LaplaceKernel(d)
    f = DefaultExpansionFactory()
    ti = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(f.get_multipole_expansion_class(k), k),
        partial(f.get_local_expansion_class(k), k),
        [k],
        exclude_self=True,
    )
    tbl = _get_laplace_3d_table(queue, table_cache, q)

    def wr(scale, cached=False):
        return FPNDExpansionWrangler(
            tree_indep=ti,
            queue=queue,
            traversal=v,
            near_field_table=tbl,
            dtype=np.float64,
            fmm_level_to_order=lambda *args: 15,
            quad_order=q,
            list4_upsampling=scale,
            list4_precompute=cached,
        )

    p, u = wr(1), wr(1.5, True)
    x = np.array([c.get() for c in pts])
    rho = np.zeros(w.size)
    for amp, alpha, c in [
        (1, 160, [-0.05, -0.03, -0.02]),
        (0.5, 1600, [0.1, 0.07, 0.04]),
    ]:
        r2 = np.sum((x - np.array(c[:d])[:, None]) ** 2, axis=0)
        rho += amp * np.exp(-alpha * r2) * (2 * d * alpha - 4 * alpha**2 * r2)
    field = p.reorder_sources(ca.to_device(queue, rho))
    weights = new_1d([p.reorder_sources(ca.to_device(queue, rho * w.get()))])
    a = (
        v.level_start_target_or_target_parent_box_nrs,
        v.target_or_target_parent_boxes,
        v.from_sep_bigger_starts,
        v.from_sep_bigger_lists,
        weights,
    )
    b = (
        v.target_boxes,
        v.neighbor_source_boxes_starts,
        v.neighbor_source_boxes_lists,
        field,
    )
    expected = {4: (127, 1072), 8: (1415, 8562), 16: (4796, 7196)}
    assert (t.nsources // q**3, len(v.from_sep_bigger_lists)) == expected[n]
    direct = wr(1.5).form_locals(*a)[0].get(queue)
    # Warm compiled programs on a different wrangler. Both timed alternatives
    # then start with a fresh per-tree cache in the same warm process.
    wr(1.5, True).form_locals(*a)
    wr(1).form_locals(*a)
    queue.finish()
    results = []
    for i in range(8):
        trials = [(p.eval_direct, b), (p.form_locals, a), (u.form_locals, a)]
        order = (0, 1, 2) if i % 2 == 0 else (2, 1, 0)
        durations = [None] * 3
        for j in order:
            fn, args = trials[j]
            queue.finish()
            start = time.perf_counter()
            output = fn(*args)[0]
            queue.finish()
            durations[j] = (time.perf_counter() - start) * 1000
            if i == 0 and j == 2:
                current = output.get(queue)
                error = np.max(abs(current - direct)) / max(np.max(abs(direct)), 1e-300)
                assert np.isfinite(error) and error < 1e-11, error
                print("REL", d, n, q, error, flush=True)
        results.append(durations)
    print(
        "RESULT",
        json.dumps([d, n, q, t.nsources, len(v.from_sep_bigger_lists), results]),
        flush=True,
    )

    near, point, warm = np.median(np.asarray(results)[1:], axis=0)
    cold = results[0][2]
    print("SUMMARY", json.dumps(dict(grid=n, q=q, near_ms=near, point_ms=point,
                                     reflected_cold_ms=cold, reflected_warm_ms=warm,
                                     added_cold_fraction=(cold-point)/near,
                                     coefficient_error=float(error))), flush=True)

    # Independent diagnostic trial on a fresh wrangler and empty geometry bank.
    # Charge nested calls exclusively, including queue fences in the diagnostics.
    from collections import defaultdict
    from contextlib import ExitStack
    from unittest.mock import patch
    import volumential.wranglers.list4_geometry as gg
    fresh = wr(1.5, True)
    def breakdown():
        frames = []
        cost = defaultdict(float)
        count = defaultdict(int)
        def timed(fn, name, fenced):
            def wrapper(*args, **kwargs):
                if fenced:
                    queue.finish()
                t0 = time.perf_counter()
                frames.append(0.)
                ret = fn(*args, **kwargs)
                if fenced:
                    queue.finish()
                dt = time.perf_counter() - t0
                child = frames.pop()
                if frames:
                    frames[-1] += dt
                cost[name] += 1000*(dt-child)
                count[name] += 1
                return ret
            return wrapper
        with ExitStack() as stack:
            for obj, attr, name, fence in [
                (fresh, "_get_list4_upsampled_sources", "layout-and-gather", True),
                (gg,"build_geometry_groups","group-and-pack",True),
                (gg,"_unit_columns","unit-p2l",True),
                (gg,"_compose_columns","compose",False),
                (gg,"apply_geometry_groups","apply",True),
                (gg.cla,"to_device","device-uploads",False)]:
                stack.enter_context(patch.object(obj, attr, timed(getattr(obj,attr),name,fence)))
            timed(fresh.form_locals, "other", True)(*a)
        print("PHASES", json.dumps(dict(ms=dict(cost), calls=dict(count))), flush=True)
    breakdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table-cache", required=True, help="Path to the reusable physical near-field table database")
    parser.add_argument("cases", nargs="*", metavar="GRID/Q", default=["4/2", "4/3", "4/4", "8/2", "8/3", "8/4",
                                                                      "8/6", "16/3", "16/4", "16/6"])
    args = parser.parse_args()
    for case in args.cases:
        n, q = map(int, case.split("/"))
        print("START", case, flush=True)
        run(n, q, args.table_cache)
