"""Wave-16 benchmarks for all 4 stages of device-resident FMM tree traversal.

Measures:
1. Stage 1 — 100% Device Tree Build (Morton encode + 8-bit parallel radix sort
   + Karras 2012 parallel radix tree -> octree) on 3D uniform and clustered
   Plummer point clouds (``N = 100k, 1M``) vs host NumPy Morton and optional
   ``boxtree``.
2. Stage 2 — Direct ``colleague[27]`` top-down neighbor table vs
   ``implicit_morton`` hash table vs ``explicit_csr`` across 3D uniform trees
   at ``L = 4, 5, 6`` (``4,681`` to ``299,593`` boxes; wall time & bytes/box).
3. Stage 3 — 32-lane cooperative fused dual-tree walk on wildly unbalanced
   non-2:1 clustered clouds (``max_level_jump >= 4``, ``N = 65k, 262k``) vs
   host ``dual_tree`` traversal (wall time, peak memory, ``< 1e-12`` parity).
4. Optional real NVIDIA OpenCL GPU execution of Stages 1, 2, and 3 on an
   11 GiB Kepler GPU (``sm_35``), plus neutral-metadata JSON merging.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from volumential._runtime.device_traversal import (
    DeviceCooperativeDualTree,
    build_colleague_table,
    build_device_traversal_plan,
    build_device_tree,
    detect_device_primitives,
)
from volumential._runtime.traversal import (
    build_traversal_plan,
    build_uniform_tree_geometry,
)


def _median_ms(fn: Any, *, warmup: int = 1, repeats: int = 3) -> tuple[float, Any]:
    """Run ``fn`` with warmup and return ``(median_ms, last_result)``."""
    out = None
    for _ in range(warmup):
        out = fn()
    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times_ms.append((time.perf_counter() - t0) * 1e3)
    return float(statistics.median(times_ms)), out


def _make_uniform_3d(n_pts: int, seed: int = 101) -> np.ndarray:
    """Generate uniform 3D points in ``(0.01, 0.99)^3``."""
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(
        rng.uniform(0.01, 0.99, size=(n_pts, 3)), dtype=np.float64
    )


def _make_plummer_3d(
    n_pts: int, seed: int = 202, scale_a: float = 0.012
) -> np.ndarray:
    """Generate a 3D Plummer-sphere clustered cloud mapped into ``(0, 1)^3``."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(1e-6, 0.98, size=n_pts)
    rad = scale_a / np.sqrt(np.maximum(u ** (-2.0 / 3.0) - 1.0, 1e-12))
    # Clip extreme outer tail cleanly into [0.02, 0.98]^3.
    rad = np.minimum(rad, 0.45)
    cos_t = rng.uniform(-1.0, 1.0, size=n_pts)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
    phi = rng.uniform(0.0, 2.0 * math.pi, size=n_pts)
    pts = np.empty((n_pts, 3), dtype=np.float64)
    # Offset slightly off 0.5 so dense core spans dyadic boundaries cleanly.
    pts[:, 0] = 0.5003 + rad * sin_t * np.cos(phi)
    pts[:, 1] = 0.5003 + rad * sin_t * np.sin(phi)
    pts[:, 2] = 0.5003 + rad * cos_t
    return np.ascontiguousarray(np.clip(pts, 1e-4, 1.0 - 1e-4), dtype=np.float64)


def _make_non2to1_clustered_3d(n_pts: int, seed: int = 303) -> np.ndarray:
    """Generate a wildly unbalanced non-2:1 cloud with ``max_level_jump >= 4``."""
    rng = np.random.default_rng(seed)
    n_core1 = (5 * n_pts) // 10
    n_core2 = (3 * n_pts) // 10
    n_bg = n_pts - n_core1 - n_core2
    c1 = 0.5004 + 0.00025 * rng.normal(size=(n_core1, 3))
    c2 = np.array([0.2504, 0.7504, 0.5004]) + 0.0005 * rng.normal(size=(n_core2, 3))
    bg = rng.uniform(0.05, 0.95, size=(n_bg, 3))
    pts = np.vstack([c1, c2, bg])
    return np.ascontiguousarray(np.clip(pts, 1e-4, 1.0 - 1e-4), dtype=np.float64)


def _sample_direct_laplace_3d(
    pts: np.ndarray,
    charges: np.ndarray,
    sample_idx: np.ndarray,
) -> np.ndarray:
    """Compute exact 3D Laplace potential on ``sample_idx`` (excluding self)."""
    n_s = sample_idx.shape[0]
    ref = np.zeros(n_s, dtype=np.float64)
    # Chunked to bound memory cleanly even at N = 262,144.
    chunk = 64
    for i0 in range(0, n_s, chunk):
        i1 = min(i0 + chunk, n_s)
        idx = sample_idx[i0:i1]
        tp = pts[idx]
        diff = tp[:, None, :] - pts[None, :, :]
        r2 = np.sum(diff * diff, axis=2)
        for loc_i, glob_i in enumerate(idx):
            r2[loc_i, int(glob_i)] = 1.0
        inv_r = 1.0 / np.sqrt(r2)
        for loc_i, glob_i in enumerate(idx):
            inv_r[loc_i, int(glob_i)] = 0.0
        ref[i0:i1] = inv_r @ charges
    return ref


def _try_bench_boxtree_build(
    pts: np.ndarray,
    max_ppl: int,
    queue: Any | None,
    *,
    repeats: int = 3,
) -> dict[str, Any] | None:
    """Optionally benchmark ``boxtree.TreeBuilder`` if installed and usable."""
    if queue is None:
        return None
    try:
        from boxtree import TreeBuilder
    except Exception:
        return None

    # Prefer the pinned boxtree PyOpenCLArrayContext API; fall back cleanly to
    # legacy queue-based boxtree builds when running on older releases.
    try:
        from boxtree.array_context import PyOpenCLArrayContext
        from pytools.obj_array import new_1d

        actx = PyOpenCLArrayContext(queue)
        pts_dev = new_1d(
            [actx.from_numpy(np.ascontiguousarray(pts[:, a])) for a in range(3)]
        )
        tb = TreeBuilder(actx)

        def _run() -> Any:
            tree, _evt = tb(
                actx,
                pts_dev,
                max_particles_in_box=max_ppl,
                kind="adaptive",
            )
            queue.finish()
            return tree

    except Exception:
        try:
            import pyopencl.array as cla

            tb_legacy: Any = TreeBuilder(queue.context)
            pts_t: Any = [
                cla.to_device(queue, np.ascontiguousarray(pts[:, a]))
                for a in range(3)
            ]

            def _run() -> Any:
                tree, _evt = tb_legacy(
                    queue,
                    pts_t,
                    max_particles_in_box=max_ppl,
                    kind="adaptive",
                )
                queue.finish()
                return tree

        except Exception:
            return None

    try:
        ms, tree = _median_ms(_run, warmup=1, repeats=repeats)
    except Exception:
        return None
    return {
        "wall_ms": ms,
        "mpts_per_s": (pts.shape[0] / 1e6) / (ms / 1e3),
        "n_boxes": int(tree.nboxes),
        "n_levels": int(tree.nlevels),
    }


def _opencl_queue_for_mode(mode: str) -> tuple[Any | None, dict[str, Any]]:
    """Create an explicit OpenCL queue for ``cpu`` (PoCL) or ``gpu`` (NVIDIA)."""
    try:
        import pyopencl as cl

        platforms = cl.get_platforms()
    except Exception:
        return None, {"opencl_available": False}

    want_gpu = mode == "gpu"
    candidates: list[tuple[int, Any, bool]] = []
    for plat in platforms:
        pname = plat.name.lower()
        for dev in plat.get_devices():
            is_gpu = bool(dev.type & cl.device_type.GPU)
            is_cpu = bool(dev.type & cl.device_type.CPU)
            if want_gpu and is_gpu:
                # Prefer native vendor GPU OpenCL (e.g. NVIDIA CUDA) over PoCL shim.
                prio = 0 if "nvidia" in pname else (2 if "pocl" in pname else 1)
                candidates.append((prio, dev, True))
            elif (not want_gpu) and is_cpu:
                prio = 0 if "pocl" in pname or "portable" in pname else 1
                candidates.append((prio, dev, False))
    if not candidates:
        return None, {"opencl_available": False}
    candidates.sort(key=lambda item: item[0])
    _, dev, is_gpu = candidates[0]
    ctx = cl.Context([dev])
    q = cl.CommandQueue(ctx)
    return q, {
        "opencl_available": True,
        "device_type": "gpu" if is_gpu else "cpu",
        "max_work_group_size": int(dev.max_work_group_size),
        "local_mem_bytes": int(dev.local_mem_size),
        "global_mem_mib": round(dev.global_mem_size / (1024**2), 1),
        "fp64_supported": "cl_khr_fp64" in dev.extensions,
    }


def bench_stage1_tree_build(
    *,
    device_backend: str,
    queue: Any | None,
    n_list: list[int],
    max_ppl: int = 32,
    repeats: int = 3,
    include_boxtree: bool = True,
) -> list[dict[str, Any]]:
    """Benchmark Stage 1 device tree build vs NumPy host & optional boxtree."""
    rows: list[dict[str, Any]] = []
    for dist_name, gen_fn in (
        ("uniform_3d", _make_uniform_3d),
        ("plummer_3d", _make_plummer_3d),
    ):
        for n_pts in n_list:
            pts = gen_fn(n_pts)

            dev_ms, dev_tree = _median_ms(
                lambda p=pts: build_device_tree(
                    p,
                    dim=3,
                    max_particles_per_leaf=max_ppl,
                    backend=device_backend,  # type: ignore[arg-type]
                    queue=queue if device_backend == "opencl" else None,
                    transform="gpu" if device_backend == "opencl" else "cpu",
                ),
                warmup=1,
                repeats=repeats,
            )

            # Host NumPy reference (on 1M use repeats=1 so runtime stays brisk).
            np_reps = 1 if n_pts >= 500_000 else repeats
            np_ms, np_tree = _median_ms(
                lambda p=pts: build_device_tree(
                    p,
                    dim=3,
                    max_particles_per_leaf=max_ppl,
                    backend="numpy",
                ),
                warmup=0,
                repeats=np_reps,
            )
            bit_exact = bool(
                np.array_equal(dev_tree.particle_perm, np_tree.particle_perm)
                and np.array_equal(dev_tree.levels, np_tree.levels)
                and np.array_equal(dev_tree.box_starts, np_tree.box_starts)
                and np.array_equal(dev_tree.box_ends, np_tree.box_ends)
                and np.array_equal(dev_tree.parents, np_tree.parents)
                and np.array_equal(dev_tree.children, np_tree.children)
            )
            if not bit_exact:
                raise RuntimeError(
                    f"Stage 1 parity mismatch for {dist_name} N={n_pts}"
                )

            bt_info = (
                _try_bench_boxtree_build(pts, max_ppl, queue, repeats=repeats)
                if include_boxtree
                else None
            )

            entry: dict[str, Any] = {
                "distribution": dist_name,
                "n_particles": n_pts,
                "max_particles_per_leaf": max_ppl,
                "device_backend": device_backend,
                "n_boxes": dev_tree.n_boxes,
                "n_leaves": dev_tree.n_leaves,
                "n_levels": dev_tree.n_levels,
                "device_wall_ms": round(dev_ms, 3),
                "device_mpts_per_s": round((n_pts / 1e6) / (dev_ms / 1e3), 3),
                "numpy_host_wall_ms": round(np_ms, 3),
                "numpy_host_mpts_per_s": round((n_pts / 1e6) / (np_ms / 1e3), 3),
                "speedup_vs_numpy_host": round(np_ms / dev_ms, 3),
                "bit_exact_vs_numpy": bit_exact,
            }
            if bt_info is not None:
                entry["boxtree_wall_ms"] = round(bt_info["wall_ms"], 3)
                entry["boxtree_mpts_per_s"] = round(bt_info["mpts_per_s"], 3)
                entry["boxtree_n_boxes"] = bt_info["n_boxes"]
                entry["speedup_vs_boxtree"] = round(bt_info["wall_ms"] / dev_ms, 3)

            rows.append(entry)
            print(
                f"  [S1] {dist_name} N={n_pts}: dev={dev_ms:.1f}ms "
                f"np={np_ms:.1f}ms speedup={entry['speedup_vs_numpy_host']:.2f}x",
                flush=True,
            )
            del dev_tree, np_tree, pts
            gc.collect()
    return rows


def bench_stage2_colleague_queries(
    *,
    device_backend: str,
    queue: Any | None,
    levels: list[int],
    repeats: int = 3,
    include_host_baselines: bool = True,
) -> list[dict[str, Any]]:
    """Benchmark Stage 2 ``colleague[27]`` vs Morton hash & explicit CSR."""
    rows: list[dict[str, Any]] = []
    for lev in levels:
        # ``build_uniform_tree_geometry(3, lev + 1)`` yields max level ``lev``
        # with ``8**lev`` leaves (L=4 -> 4,096; L=5 -> 32,768; L=6 -> 262,144).
        geom = build_uniform_tree_geometry(3, lev + 1)
        n_boxes = geom.n_boxes
        n_leaves = geom.n_leaves
        leaf_ids = geom.leaf_box_ids
        assert leaf_ids is not None

        col_build_ms, ctab = _median_ms(
            lambda g=geom: build_colleague_table(
                g,
                backend=device_backend,  # type: ignore[arg-type]
                queue=queue if device_backend == "opencl" else None,
                transform="gpu" if device_backend == "opencl" else "cpu",
            ),
            warmup=1,
            repeats=repeats,
        )

        def _query_col_dense(
            ct: Any = ctab, lids: np.ndarray = leaf_ids
        ) -> tuple[int, int]:
            l1_tbl = ct.colleagues[lids]
            l2_tbl = ct.query_list2_table()
            return int(np.count_nonzero(l1_tbl >= 0)), int(
                np.count_nonzero(l2_tbl >= 0)
            )

        col_query_ms, (col_l1_cnt, col_l2_cnt) = _median_ms(
            _query_col_dense, warmup=1, repeats=repeats
        )

        def _query_col_pairs(ct: Any = ctab) -> tuple[int, int]:
            t1, _ = ct.query_list1_pairs()
            t2, _ = ct.query_list2_pairs()
            return int(t1.size), int(t2.size)

        col_pairs_ms, (col_p1, col_p2) = _median_ms(
            _query_col_pairs, warmup=1, repeats=1 if lev >= 6 else repeats
        )
        if (col_p1, col_p2) != (col_l1_cnt, col_l2_cnt):
            raise RuntimeError(
                f"Stage 2 internal count mismatch at L={lev}: "
                f"dense={(col_l1_cnt, col_l2_cnt)} vs pairs={(col_p1, col_p2)}"
            )

        entry: dict[str, Any] = {
            "level": lev,
            "n_boxes": n_boxes,
            "n_leaves": n_leaves,
            "device_backend": device_backend,
            "colleague_build_ms": round(col_build_ms, 3),
            "colleague_l1_l2_dense_query_ms": round(col_query_ms, 3),
            "colleague_l1_l2_pairs_query_ms": round(col_pairs_ms, 3),
            "colleague_bytes_per_box": round(ctab.bytes_per_box, 2),
            "colleague_total_mib": round(ctab.nbytes / (1024**2), 3),
            "l1_pair_count": col_l1_cnt,
            "l2_pair_count": col_l2_cnt,
        }

        if include_host_baselines:
            # Implicit Morton hash table baseline.
            m_build_ms, m_plan = _median_ms(
                lambda g=geom: build_traversal_plan(g, mode="implicit_morton"),
                warmup=1,
                repeats=repeats,
            )

            def _query_morton(mp: Any = m_plan) -> tuple[int, int]:
                t1, _ = mp.query_list1_pairs()
                t2, _ = mp.query_list2_pairs()
                return int(t1.size), int(t2.size)

            m_query_ms, (m_l1_cnt, m_l2_cnt) = _median_ms(
                _query_morton, warmup=1, repeats=1 if lev >= 6 else repeats
            )
            if (col_l1_cnt, col_l2_cnt) != (m_l1_cnt, m_l2_cnt):
                raise RuntimeError(
                    f"Stage 2 parity mismatch at L={lev}: "
                    f"col={(col_l1_cnt, col_l2_cnt)} vs "
                    f"morton={(m_l1_cnt, m_l2_cnt)}"
                )
            m_bytes = int(m_plan.morton_table.nbytes)
            entry.update(
                {
                    "implicit_morton_build_ms": round(m_build_ms, 3),
                    "implicit_morton_l1_l2_query_ms": round(m_query_ms, 3),
                    "implicit_morton_bytes_per_box": round(m_bytes / n_boxes, 2),
                    "implicit_morton_total_mib": round(m_bytes / (1024**2), 3),
                    "speedup_dense_vs_implicit_morton": round(
                        m_query_ms / col_query_ms, 3
                    ),
                    "speedup_pairs_vs_implicit_morton": round(
                        m_query_ms / col_pairs_ms, 3
                    ),
                    "parity_exact_counts": True,
                }
            )

            # Explicit CSR baseline (build materializes List-1..4 CSR arrays).
            csr_reps = 1 if lev >= 6 else repeats
            csr_build_ms, csr_plan = _median_ms(
                lambda g=geom: build_traversal_plan(g, mode="explicit_csr"),
                warmup=0,
                repeats=csr_reps,
            )
            assert csr_plan.explicit_csr is not None
            csr_mem = int(csr_plan.explicit_csr.nbytes)

            def _query_csr(cp: Any = csr_plan) -> tuple[int, int]:
                t1, _ = cp.query_list1_pairs()
                t2, _ = cp.query_list2_pairs()
                return int(t1.size), int(t2.size)

            csr_query_ms, _ = _median_ms(_query_csr, warmup=0, repeats=csr_reps)
            entry.update(
                {
                    "explicit_csr_build_ms": round(csr_build_ms, 3),
                    "explicit_csr_l1_l2_query_ms": round(csr_query_ms, 3),
                    "explicit_csr_bytes_per_box": round(csr_mem / n_boxes, 2),
                    "explicit_csr_total_mib": round(csr_mem / (1024**2), 3),
                    "memory_reduction_vs_explicit_csr": round(
                        csr_mem / max(ctab.nbytes, 1), 2
                    ),
                    "speedup_build_vs_explicit_csr": round(
                        csr_build_ms / col_build_ms, 3
                    ),
                }
            )
            del m_plan, csr_plan

        rows.append(entry)
        print(
            f"  [S2] L={lev} boxes={n_boxes}: build={col_build_ms:.2f}ms "
            f"dense_q={col_query_ms:.2f}ms ({ctab.bytes_per_box:.0f} B/box)",
            flush=True,
        )
        del ctab, geom
        gc.collect()
    return rows


def bench_stage3_cooperative_walk(
    *,
    device_backend: str,
    queue: Any | None,
    n_list: list[int],
    max_ppl: int = 64,
    order: int = 20,
    theta: float = 0.32,
    repeats: int = 3,
    include_host_dual_tree: bool = True,
) -> list[dict[str, Any]]:
    """Benchmark Stage 3 cooperative dual-tree walk on non-2:1 clustered clouds."""
    rows: list[dict[str, Any]] = []
    rng_q = np.random.default_rng(777)
    for n_pts in n_list:
        pts = _make_non2to1_clustered_3d(n_pts)
        charges = rng_q.normal(size=n_pts).astype(np.float64)

        tree = build_device_tree(
            pts,
            dim=3,
            max_particles_per_leaf=max_ppl,
            backend=device_backend,  # type: ignore[arg-type]
            queue=queue if device_backend == "opencl" else None,
            transform="gpu" if device_backend == "opencl" else "cpu",
        )
        geom = tree.to_native_tree_geometry()
        auto_plan = build_device_traversal_plan(
            tree,
            traversal_mode="auto",
            order=order,
            theta=theta,
            backend=device_backend,  # type: ignore[arg-type]
            queue=queue if device_backend == "opencl" else None,
            transform="gpu" if device_backend == "opencl" else "cpu",
        )
        is_bal = auto_plan.memory_report.is_2to1_balanced
        max_jump = auto_plan.memory_report.max_level_jump
        if is_bal or max_jump < 4:
            raise RuntimeError(
                f"Expected non-2:1 cloud with max_level_jump >= 4, "
                f"got balanced={is_bal}, jump={max_jump}"
            )
        if auto_plan.resolved_mode != "cooperative_dual_tree":
            raise RuntimeError(
                f"Stage 4 auto-dispatch expected cooperative_dual_tree, "
                f"got {auto_plan.resolved_mode}"
            )

        ev = auto_plan.cooperative_evaluator
        assert isinstance(ev, DeviceCooperativeDualTree)

        coop_ms, res = _median_ms(
            lambda e=ev, q=charges: e.evaluate(q), warmup=1, repeats=repeats
        )

        # Verify < 1e-12 accuracy against exact direct summation on 256 targets.
        sample_idx = np.linspace(0, n_pts - 1, min(256, n_pts), dtype=np.int64)
        ref_sub = _sample_direct_laplace_3d(pts, charges, sample_idx)
        rel_l2 = float(
            np.linalg.norm(res.potentials[sample_idx] - ref_sub)
            / np.linalg.norm(ref_sub)
        )
        if rel_l2 >= 1e-12:
            raise RuntimeError(
                f"Stage 3 accuracy gate violated at N={n_pts}: rel_l2={rel_l2:.3e}"
            )

        # Working buffer footprint for Stage 3 (zero global List-1/2/3/4 CSR):
        # multipoles + leaf stack working set.
        n_coeff = (order + 1) * (order + 2) // 2
        mp_bytes = tree.n_boxes * n_coeff * 16  # 2 float64 arrays
        batch_cap = 256 if device_backend == "loopty-c" else tree.n_leaves
        stack_total_bytes = min(tree.n_leaves, batch_cap) * 192 * 4 * 2
        coop_peak_mib = (mp_bytes + stack_total_bytes) / (1024**2)

        entry: dict[str, Any] = {
            "n_particles": n_pts,
            "max_particles_per_leaf": max_ppl,
            "order": order,
            "theta": theta,
            "device_backend": device_backend,
            "stage4_auto_resolved_mode": auto_plan.resolved_mode,
            "n_boxes": tree.n_boxes,
            "n_leaves": tree.n_leaves,
            "n_levels": tree.n_levels,
            "max_level_jump": max_jump,
            "coop_eval_wall_ms": round(coop_ms, 3),
            "coop_stage_timings_ms": {
                k: round(v * 1e3, 3) for k, v in res.stage_timings.items()
            },
            "coop_n_waves": res.n_waves,
            "coop_n_far_evals": res.total_far_interactions,
            "coop_n_p2p_evals": res.total_p2p_interactions,
            "coop_peak_stack_depth": res.peak_stack_depth,
            "coop_stack_bytes_per_group": res.stack_bytes_per_group,
            "coop_working_mem_mib": round(coop_peak_mib, 3),
            "exact_direct_sample_rel_l2": rel_l2,
        }

        if include_host_dual_tree:
            dt_plan = build_traversal_plan(geom, mode="dual_tree")

            def _run_dt_lists(dp: Any = dt_plan) -> tuple[int, int, int, int]:
                l1 = dp.query_list1_pairs()
                l2 = dp.query_list2_pairs()
                l3 = dp.query_list3_pairs()
                l4 = dp.query_list4_pairs()
                return (
                    int(l1[0].size),
                    int(l2[0].size),
                    int(l3[0].size),
                    int(l4[0].size),
                )

            dt_ms, (c1, c2, c3, c4) = _median_ms(_run_dt_lists, warmup=0, repeats=1)
            dt_csr_bytes = (c1 + c2 + c3 + c4) * 8 + (tree.n_boxes + 1) * 4 * 4
            entry.update(
                {
                    "host_dual_tree_list_build_ms": round(dt_ms, 3),
                    "host_dual_tree_total_pairs": c1 + c2 + c3 + c4,
                    "host_dual_tree_list_counts": {
                        "list1": c1,
                        "list2": c2,
                        "list3": c3,
                        "list4": c4,
                    },
                    "host_dual_tree_csr_mem_mib": round(
                        dt_csr_bytes / (1024**2), 3
                    ),
                }
            )
            del dt_plan

        rows.append(entry)
        print(
            f"  [S3] N={n_pts} jump={max_jump}: coop={coop_ms:.1f}ms "
            f"waves={res.n_waves} stk={res.peak_stack_depth} rel_l2={rel_l2:.2e}",
            flush=True,
        )
        del auto_plan, ev, res, geom, tree, pts, charges
        gc.collect()
    return rows


def main() -> None:
    """CLI entry point for Wave-16 CPU, Kepler GPU, and JSON merge benchmarks."""
    parser = argparse.ArgumentParser(
        description="Wave-16 4-stage device-resident FMM traversal benchmarks."
    )
    parser.add_argument(
        "--mode",
        choices=("cpu", "gpu", "merge"),
        default="cpu",
        help="Execution target: 32-thread AVX-512 CPU, Kepler GPU, or JSON merge.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.environ.get("OMP_NUM_THREADS", "32")),
        help="OpenMP thread count metadata for CPU runs.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of timed repeats per benchmark case.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use smaller quick smoke sizes.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/wave16_device_traversal_bench.json"),
        help="Output JSON path.",
    )
    parser.add_argument(
        "--merge-inputs",
        nargs="*",
        type=Path,
        default=[],
        help="JSON files to merge when --mode merge.",
    )
    parser.add_argument(
        "--hardware-label",
        type=str,
        default=None,
        help="Optional neutral hardware label override for JSON provenance.",
    )
    parser.add_argument(
        "--run-key",
        type=str,
        default=None,
        help="Optional run key override for JSON merging.",
    )
    args = parser.parse_args()

    if args.mode == "merge":
        merged: dict[str, Any] = {
            "benchmark": "wave16_device_traversal_4stages",
            "primitives": detect_device_primitives(),
            "runs": {},
        }
        for path in args.merge_inputs:
            data = json.loads(path.read_text(encoding="utf-8"))
            key = data.get("run_key", path.stem)
            merged["runs"][key] = data
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
        print(f"Merged {len(args.merge_inputs)} benchmark files -> {args.output}")
        return

    if args.mode == "cpu":
        hw_label = (
            args.hardware_label or f"64-core AVX-512 CPU ({args.threads} threads)"
        )
        dev_backend = "loopty-c"
        queue, ocl_info = _opencl_queue_for_mode("cpu")
        s1_n = [10_000] if args.quick else [100_000, 1_000_000]
        s2_l = [3, 4] if args.quick else [4, 5, 6]
        s3_n = [4_096] if args.quick else [65_536, 262_144]
        run_key = args.run_key or f"avx512_cpu_{args.threads}t"
        inc_host = True
        inc_bt = queue is not None
    else:
        hw_label = args.hardware_label or "11 GiB Kepler GPU (sm_35)"
        dev_backend = "opencl"
        queue, ocl_info = _opencl_queue_for_mode("gpu")
        if queue is None:
            raise RuntimeError("No OpenCL GPU device available for --mode gpu")
        s1_n = [10_000] if args.quick else [100_000, 1_000_000]
        s2_l = [3, 4] if args.quick else [4, 5, 6]
        s3_n = [4_096] if args.quick else [16_384, 65_536]
        run_key = args.run_key or "kepler_gpu_sm35"
        inc_host = False
        inc_bt = True

    print(f"=== Wave-16 Device Traversal Benchmark ({hw_label}) ===")
    s1 = bench_stage1_tree_build(
        device_backend=dev_backend,
        queue=queue,
        n_list=s1_n,
        repeats=args.repeats,
        include_boxtree=inc_bt,
    )
    print(f"Stage 1 done ({len(s1)} cases)")
    s2 = bench_stage2_colleague_queries(
        device_backend=dev_backend,
        queue=queue,
        levels=s2_l,
        repeats=args.repeats,
        include_host_baselines=inc_host,
    )
    print(f"Stage 2 done ({len(s2)} cases)")
    s3 = bench_stage3_cooperative_walk(
        device_backend=dev_backend,
        queue=queue,
        n_list=s3_n,
        repeats=args.repeats,
        include_host_dual_tree=inc_host,
    )
    print(f"Stage 3 done ({len(s3)} cases)")

    payload: dict[str, Any] = {
        "benchmark": "wave16_device_traversal_4stages",
        "run_key": run_key,
        "hardware_label": hw_label,
        "device_backend": dev_backend,
        "omp_num_threads": args.threads if args.mode == "cpu" else None,
        "opencl_device": ocl_info,
        "primitives": detect_device_primitives(),
        "stage1_device_tree_build": s1,
        "stage2_colleague_neighbor_query": s2,
        "stage3_cooperative_dual_tree_walk": s3,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote benchmark results -> {args.output}")


if __name__ == "__main__":
    main()
