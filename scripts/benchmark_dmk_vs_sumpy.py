# SPDX-License-Identifier: MIT
"""Benchmark volume-integral DMK vs FPNDSumpyExpansionWrangler on CPU or GPU."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

import pyopencl as cl
import pyopencl.array as cla
from sumpy.expansion import DefaultExpansionFactory
from sumpy.kernel import LaplaceKernel

from volumential.dmk import (
    LaplaceDMKKernel,
    make_box_dmk_solver,
    make_volume_dmk_solver,
)
from volumential.expansion_wrangler_fpnd import (
    FPNDSumpyExpansionWrangler,
    FPNDTreeIndependentDataForWrangler,
)
from volumential.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.nearfield_potential_table import DuffyBuildConfig
from volumential.table_manager import NearFieldInteractionTableManager
from volumential.volume_fmm import drive_volume_fmm


def run_benchmark(
    *,
    dim: int,
    q_order: int,
    n_levels: int,
    eps: float,
    m_order: int,
    device_class: str,
    transform: str,
    repeats: int,
    cache_path: Path | None,
    include_box_dmk: bool = False,
    box_dmk_only: bool = False,
) -> dict:
    """Run one matched DMK / Box-DMK / Sumpy Laplace volume-potential benchmark."""
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats!r}")
    ctx = cl.create_some_context(interactive=False)
    (device,) = ctx.devices
    required = {"cpu": cl.device_type.CPU, "gpu": cl.device_type.GPU}[device_class]
    if not (device.type & required) or not device.double_fp_config:
        raise ValueError(
            f"PYOPENCL_CTX must select a double-precision {device_class}; got {device.name}"
        )
    queue = cl.CommandQueue(ctx)

    a, b = -0.5, 0.5
    alpha = 120.0 if dim == 2 else 60.0
    mesh = (MeshGen2D if dim == 2 else MeshGen3D)(q_order, n_levels, a=a, b=b, queue=queue)
    pts = mesh.get_q_points()
    w_np = mesh.get_q_weights()
    r2 = np.sum(pts * pts, axis=1)
    u_exact = np.exp(-alpha * r2)
    f_src = (2.0 * dim * alpha - 4.0 * alpha * alpha * r2) * u_exact
    n_pts = int(pts.shape[0])

    _, _, tree, trav = build_geometry_info(ctx, queue, dim, q_order, mesh, a=a, b=b)
    n_leaves = int(np.count_nonzero(tree.box_target_counts_nonchild.get(queue)))

    src_dev = cla.to_device(queue, np.ascontiguousarray(f_src, dtype=np.float64))
    w_dev = cla.to_device(queue, np.ascontiguousarray(w_np, dtype=np.float64))
    src_tree_dev = src_dev[tree.user_source_ids]
    w_tree_dev = w_dev[tree.user_source_ids]
    sorted_tids = tree.sorted_target_ids.get(queue)
    queue.finish()

    u_norm = float(np.linalg.norm(u_exact))
    result: dict = {
        "dim": dim,
        "q_order": q_order,
        "n_levels": n_levels,
        "n_leaves": n_leaves,
        "n_points": n_pts,
        "eps": eps,
        "m_order": m_order,
        "transform": transform,
        "device_class": device_class,
        "device": device.name,
        "driver": device.driver_version,
        "platform": device.platform.version,
        "pocl_threads": os.environ.get("POCL_MAX_PTHREAD_COUNT"),
    }

    u_box = None
    if include_box_dmk or box_dmk_only:
        t0 = perf_counter()
        box_solver = make_box_dmk_solver(
            queue,
            tree,
            LaplaceDMKKernel(dim),
            trav=trav,
            eps=eps,
            q_order=q_order,
            transform=transform,
        )
        queue.finish()
        box_setup_s = perf_counter() - t0

        box_times = []
        u_box_dev = None
        for _ in range(repeats + 1):
            queue.finish()
            ts = perf_counter()
            u_box_dev = box_solver.evaluate(
                src_tree_dev,
                q_weights=w_tree_dev,
                in_tree_order=True,
                return_device=True,
                transform=transform,
            )
            queue.finish()
            box_times.append(perf_counter() - ts)
        assert u_box_dev is not None
        u_box = u_box_dev.get(queue=queue)[sorted_tids]
        box_warm_s = median(box_times[1:])
        result.update(
            {
                "box_dmk_setup_s": box_setup_s,
                "box_dmk_first_s": box_times[0],
                "box_dmk_warm_s": box_warm_s,
                "box_dmk_pts_per_s": n_pts / box_warm_s,
                "box_dmk_rel_l2_vs_exact": float(np.linalg.norm(u_box - u_exact) / u_norm),
                "box_dmk_n_sog": int(box_solver.local_evaluator.sog.deltas_unit.size),
            }
        )

    if box_dmk_only:
        return result

    def _build_table(db_file: Path):
        cfg = DuffyBuildConfig(
            radial_rule="tanh-sinh-fast",
            regular_quad_order=min(4 * q_order, 24),
            radial_quad_order=min(10 * q_order, 45),
        )
        with NearFieldInteractionTableManager(
            str(db_file), root_extent=2.0 if dim == 2 else 1.0, queue=queue
        ) as tm:
            tbl, _ = tm.get_table(
                dim, "Laplace", q_order, queue=queue, build_config=cfg
            )
            return tbl

    t_tbl0 = perf_counter()
    if cache_path is not None:
        nftable = _build_table(cache_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            nftable = _build_table(Path(td) / f"nft_lap{dim}d.sqlite")
    table_build_s = perf_counter() - t_tbl0

    # --- DMK + List 1 volume solver ---
    t0 = perf_counter()
    dmk_solver = make_volume_dmk_solver(
        queue,
        tree,
        trav,
        LaplaceDMKKernel(dim),
        nftable,
        eps=eps,
        quad_order=q_order,
        transform=transform,
    )
    queue.finish()
    dmk_setup_s = perf_counter() - t0

    dmk_times = []
    u_dmk_dev = None
    for _ in range(repeats + 1):
        queue.finish()
        ts = perf_counter()
        u_dmk_dev = dmk_solver.evaluate(
            src_tree_dev,
            q_weights=w_tree_dev,
            in_tree_order=True,
            return_device=True,
            transform=transform,
        )
        queue.finish()
        dmk_times.append(perf_counter() - ts)
    assert u_dmk_dev is not None
    u_dmk = u_dmk_dev.get(queue=queue)[sorted_tids]

    # --- Reference FPNDSumpyExpansionWrangler ---
    t0 = perf_counter()
    sk = LaplaceKernel(dim)
    factory = DefaultExpansionFactory()
    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(factory.get_multipole_expansion_class(sk), sk),
        partial(factory.get_local_expansion_class(sk), sk),
        [sk],
        exclude_self=True,
    )
    wrangler = FPNDSumpyExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=trav,
        near_field_table=nftable,
        dtype=np.float64,
        fmm_level_to_order=lambda kernel, kernel_args, t, lev: m_order,
        quad_order=q_order,
        self_extra_kwargs={"target_to_source": np.arange(tree.ntargets, dtype=np.int32)},
        list1_extra_kwargs={"list1_transform": transform},
    )
    queue.finish()
    sumpy_setup_s = perf_counter() - t0

    sumpy_times = []
    u_sumpy_tree_dev = None
    weighted_tree_dev = src_tree_dev * w_tree_dev
    for _ in range(repeats + 1):
        queue.finish()
        ts = perf_counter()
        (u_sumpy_tree_dev,) = drive_volume_fmm(
            trav,
            wrangler,
            weighted_tree_dev,
            src_tree_dev,
            reorder_sources=False,
            reorder_potentials=False,
        )
        queue.finish()
        sumpy_times.append(perf_counter() - ts)
    assert u_sumpy_tree_dev is not None
    u_sumpy = u_sumpy_tree_dev.get(queue=queue)[sorted_tids]

    dmk_warm_s = median(dmk_times[1:])
    sumpy_warm_s = median(sumpy_times[1:])
    result.update(
        {
            "table_build_s": table_build_s,
            "dmk_setup_s": dmk_setup_s,
            "dmk_first_s": dmk_times[0],
            "dmk_warm_s": dmk_warm_s,
            "dmk_pts_per_s": n_pts / dmk_warm_s,
            "sumpy_setup_s": sumpy_setup_s,
            "sumpy_first_s": sumpy_times[0],
            "sumpy_warm_s": sumpy_warm_s,
            "sumpy_pts_per_s": n_pts / sumpy_warm_s,
            "warm_speedup_dmk_over_sumpy": sumpy_warm_s / dmk_warm_s,
            "first_speedup_dmk_over_sumpy": sumpy_times[0] / dmk_times[0],
            "max_diff_dmk_vs_sumpy": float(np.max(np.abs(u_dmk - u_sumpy))),
            "dmk_rel_l2_vs_exact": float(np.linalg.norm(u_dmk - u_exact) / u_norm),
            "sumpy_rel_l2_vs_exact": float(np.linalg.norm(u_sumpy - u_exact) / u_norm),
        }
    )
    if u_box is not None:
        result["max_diff_box_dmk_vs_dmk_list1"] = float(np.max(np.abs(u_box - u_dmk)))
        result["warm_speedup_box_dmk_over_dmk_list1"] = (
            dmk_warm_s / result["box_dmk_warm_s"]
        )
        result["warm_speedup_box_dmk_over_sumpy"] = (
            sumpy_warm_s / result["box_dmk_warm_s"]
        )
    return result


def main() -> None:
    """CLI entrypoint for volume-integral DMK vs Sumpy benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dim", type=int, choices=[2, 3], required=True)
    parser.add_argument("--q-order", type=int, default=4)
    parser.add_argument("--n-levels", type=int, default=5)
    parser.add_argument("--eps", type=float, default=1e-7)
    parser.add_argument("--m-order", type=int, default=12)
    parser.add_argument("--device-class", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--transform", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--include-box-dmk", action="store_true")
    parser.add_argument("--box-dmk-only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error(f"--repeats must be >= 1, got {args.repeats}")
    result = run_benchmark(
        dim=args.dim,
        q_order=args.q_order,
        n_levels=args.n_levels,
        eps=args.eps,
        m_order=args.m_order,
        device_class=args.device_class,
        transform=args.transform,
        repeats=args.repeats,
        cache_path=args.cache,
        include_box_dmk=args.include_box_dmk,
        box_dmk_only=args.box_dmk_only,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
