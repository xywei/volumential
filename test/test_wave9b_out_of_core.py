# SPDX-License-Identifier: MIT
"""Tests for Wave-9b out-of-core Morton subtree streaming."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pyopencl as cl

from volumential._runtime.out_of_core import (
    List1ChunkContext,
    OutOfCoreSubtreeDriver,
    SubtreeChunkSpec,
    SubtreeStreamConfig,
    SyntheticTreeGeometry,
    TrackedDeviceAllocator,
    VRAMBudgetExceeded,
    _build_chunk_list1_contexts,
    clear_stream_cache,
    plan_subtree_stream,
    stream_list1_out_of_core,
)
from volumential._runtime.traversal import (
    NativeTreeGeometry,
    build_adaptive_tree_geometry,
    build_traversal_plan,
    build_uniform_tree_geometry,
)


_REPO_ROOT = Path(__file__).resolve().parent.parent
_OOC_DIR = _REPO_ROOT / "volumential" / "_runtime" / "out_of_core"


# {{{ Reference List-1 physics operator & OpenCL device kernel helpers


def _pair_weights(
    geom: NativeTreeGeometry,
    t_boxes: np.ndarray,
    s_boxes: np.ndarray,
    dtype: np.dtype[Any],
) -> np.ndarray:
    """Compute smooth deterministic List-1 box-to-box coupling weights."""
    ct = geom.box_centers[:, t_boxes].T
    cs = geom.box_centers[:, s_boxes].T
    diff = ct - cs
    r2 = np.sum(diff * diff, axis=1)
    h_t = geom.root_extent / (2.0 ** geom.box_levels[t_boxes].astype(np.float64))
    h_s = geom.root_extent / (2.0 ** geom.box_levels[s_boxes].astype(np.float64))
    # Volume-like smooth regularized Green's kernel weight per leaf pair.
    vol_s = h_s**geom.dim
    denom = np.sqrt(r2 + 0.25 * (h_t * h_t + h_s * h_s))
    w = vol_s / denom
    # Add mild directional asymmetry so source/target swaps are caught immediately.
    w = w * (1.0 + 0.15 * diff[:, 0] - 0.07 * diff[:, 1])
    return w.astype(dtype, copy=False)


def _reference_list1_eval(
    geom: NativeTreeGeometry,
    src_values: np.ndarray,
) -> np.ndarray:
    """Compute exact full in-memory List-1 reference on host."""
    plan = build_traversal_plan(geom, mode="auto")
    t_boxes, s_boxes = plan.query_list1_pairs()
    out = np.zeros_like(src_values)
    if t_boxes.size == 0:
        return out

    if src_values.shape[0] == geom.n_boxes:
        t_rows = t_boxes
        s_rows = s_boxes
    else:
        assert geom.leaf_box_ids is not None
        box_to_leaf = np.full(geom.n_boxes, -1, dtype=np.intp)
        box_to_leaf[geom.leaf_box_ids] = np.arange(geom.n_leaves, dtype=np.intp)
        t_rows = box_to_leaf[t_boxes]
        s_rows = box_to_leaf[s_boxes]

    weights = _pair_weights(geom, t_boxes, s_boxes, src_values.dtype)
    extra_axes = (slice(None),) + (None,) * (src_values.ndim - 1)
    contrib = weights[extra_axes] * src_values[s_rows]
    np.add.at(out, t_rows, contrib)
    return out


def _pairwise_list1_fn(
    geom: NativeTreeGeometry,
    t_boxes: np.ndarray,
    s_boxes: np.ndarray,
    pair_src: np.ndarray,
) -> np.ndarray:
    """Pairwise host List-1 kernel matching ``_reference_list1_eval``."""
    weights = _pair_weights(geom, t_boxes, s_boxes, pair_src.dtype)
    extra_axes = (slice(None),) + (None,) * (pair_src.ndim - 1)
    return weights[extra_axes] * pair_src


def _build_opencl_list1_kernel(ctx: cl.Context, dtype: np.dtype[Any]) -> Any:
    """Compile a native OpenCL List-1 gather-accumulate kernel for *dtype*."""
    is_f64 = np.dtype(dtype) == np.dtype(np.float64)
    pragma = "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n" if is_f64 else ""
    scalar = "double" if is_f64 else "float"
    src = f"""
    {pragma}
    __kernel void list1_csr_eval(
        const int n_owned,
        const int n_dofs,
        __global const int *row_starts,
        __global const int *pair_local_src,
        __global const {scalar} *pair_weights,
        __global const {scalar} *src_buf,
        __global const {scalar} *halo_buf,
        __global {scalar} *out_buf
    ) {{
        int tid = get_global_id(0);
        int dof = get_global_id(1);
        if (tid >= n_owned || dof >= n_dofs) return;
        int p0 = row_starts[tid];
        int p1 = row_starts[tid + 1];
        {scalar} acc = ({scalar})0.0;
        for (int p = p0; p < p1; ++p) {{
            int ls = pair_local_src[p];
            {scalar} w = pair_weights[p];
            {scalar} sv;
            if (ls < n_owned) {{
                sv = src_buf[ls * n_dofs + dof];
            }} else {{
                sv = halo_buf[(ls - n_owned) * n_dofs + dof];
            }}
            acc += w * sv;
        }}
        out_buf[tid * n_dofs + dof] = acc;
    }}
    """
    prg = cl.Program(ctx, src).build()
    return prg.list1_csr_eval


def _make_opencl_list1_evaluator(
    ctx: cl.Context,
    dtype: np.dtype[Any],
) -> tuple[Any, dict[str, int]]:
    """Create a 6-arg OpenCL chunk evaluator with event-chaining telemetry."""
    knl = _build_opencl_list1_kernel(ctx, dtype)
    telemetry = {"n_launches": 0, "n_wait_events": 0}
    dummy_halo = cl.Buffer(ctx, cl.mem_flags.READ_ONLY, size=max(8, dtype.itemsize))
    csr_cache: dict[int, tuple[Any, Any, Any]] = {}

    def _eval(
        list1_ctx: List1ChunkContext,
        src_dev: Any,
        halo_src_dev: Any,
        out_dev: Any,
        queue: Any,
        wait_for: Any,
    ) -> Any:
        cid = list1_ctx.chunk_spec.chunk_index
        n_owned = list1_ctx.n_owned
        n_dofs = int(src_dev.size // max(1, n_owned))
        if cid not in csr_cache:
            lt = list1_ctx.pair_local_targets
            ls = list1_ctx.pair_local_sources
            weights = _pair_weights(
                list1_ctx.geometry,
                list1_ctx.pair_target_boxes,
                list1_ctx.pair_source_boxes,
                dtype,
            )
            order = np.argsort(lt, kind="stable")
            lt_s = lt[order]
            ls_s = np.ascontiguousarray(ls[order], dtype=np.int32)
            w_s = np.ascontiguousarray(weights[order], dtype=dtype)
            counts = np.bincount(lt_s, minlength=n_owned).astype(np.int32)
            starts = np.zeros(n_owned + 1, dtype=np.int32)
            np.cumsum(counts, out=starts[1:])
            starts_buf = cl.Buffer(
                ctx,
                cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                hostbuf=starts,
            )
            ls_buf = (
                cl.Buffer(
                    ctx,
                    cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                    hostbuf=ls_s,
                )
                if ls_s.nbytes > 0
                else dummy_halo
            )
            w_buf = (
                cl.Buffer(
                    ctx,
                    cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR,
                    hostbuf=w_s,
                )
                if w_s.nbytes > 0
                else dummy_halo
            )
            csr_cache[cid] = (starts_buf, ls_buf, w_buf)

        starts_buf, ls_buf, w_buf = csr_cache[cid]
        halo_ptr = (
            halo_src_dev.data
            if (halo_src_dev.size > 0 and halo_src_dev.data is not None)
            else dummy_halo
        )
        wait_list = list(wait_for) if wait_for else []
        telemetry["n_launches"] += 1
        telemetry["n_wait_events"] += len(wait_list)
        return knl(
            queue,
            (n_owned, n_dofs),
            None,
            np.int32(n_owned),
            np.int32(n_dofs),
            starts_buf,
            ls_buf,
            w_buf,
            src_dev.data,
            halo_ptr,
            out_dev.data,
            wait_for=wait_list or None,
        )

    return _eval, telemetry


def _find_opencl_device(platform_substring: str) -> tuple[cl.Context, bool] | None:
    """Find an OpenCL device whose platform matches *platform_substring*."""
    try:
        platforms = cl.get_platforms()
    except cl.LogicError:
        return None
    needle = platform_substring.lower()
    for plat in platforms:
        if needle in plat.name.lower():
            devs = plat.get_devices()
            if devs:
                dev = devs[0]
                fp64 = (
                    "cl_khr_fp64" in getattr(dev, "extensions", "").split()
                    or bool(getattr(dev, "double_fp_config", 0))
                )
                return cl.Context([dev]), fp64
    return None


# }}}


# {{{ Architecture layering & Sphinx docstring quality gates


def test_out_of_core_module_is_strictly_decoupled() -> None:
    """``out_of_core`` package has zero forbidden or upward Layer-0 imports."""
    py_files = sorted(_OOC_DIR.glob("*.py"))
    assert py_files, f"No Python modules found under {_OOC_DIR}"
    forbidden_roots = {
        "boxtree",
        "sumpy",
        "pytential",
        "dmk",
        "pde_conforming",
        "loopy",
    }
    violations: list[str] = []
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        rel = path.name
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in forbidden_roots:
                        violations.append(
                            f"{rel}:{node.lineno}: import {alias.name}"
                        )
                    if alias.name.startswith("volumential.") and not (
                        alias.name.startswith("volumential._runtime.")
                    ):
                        violations.append(
                            f"{rel}:{node.lineno}: upward {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                if root in forbidden_roots:
                    violations.append(
                        f"{rel}:{node.lineno}: from {node.module} import ..."
                    )
                if node.module.startswith("volumential.") and not (
                    node.module.startswith("volumential._runtime.")
                ):
                    violations.append(
                        f"{rel}:{node.lineno}: upward {node.module}"
                    )
    assert not violations, "Layer-0 decoupling violations:\n" + "\n".join(violations)


def test_out_of_core_docstrings_have_no_broken_private_xrefs() -> None:
    """Docstrings use plain backticks rather than broken private Sphinx roles."""
    py_files = sorted(_OOC_DIR.glob("*.py"))
    assert py_files, f"No Python modules found under {_OOC_DIR}"
    pattern = re.compile(r":(?:func|class|mod|meth|attr):`[^`]*_runtime[^`]*`")
    matches: list[str] = []
    for path in py_files:
        src = path.read_text(encoding="utf-8")
        for hit in pattern.findall(src):
            matches.append(f"{path.name}: {hit}")
    assert not matches, f"Broken private Sphinx cross-refs found: {matches}"


# }}}


# {{{ Mathematical parity across 2D/3D uniform, balanced, and unbalanced trees


@pytest.mark.parametrize(
    ("tree_kind", "dtype", "tol", "n_ring_slots"),
    [
        ("2d_uniform", np.float64, 1e-13, 3),
        ("2d_uniform", np.float32, 1e-6, 3),
        ("2d_adaptive_balanced", np.float64, 1e-13, 3),
        ("2d_adaptive_unbalanced", np.float64, 1e-13, 2),
        ("3d_uniform", np.float64, 1e-13, 3),
        ("3d_uniform", np.float32, 1e-6, 3),
        ("3d_adaptive_balanced", np.float64, 1e-13, 3),
        ("3d_adaptive_unbalanced", np.float64, 1e-13, 3),
        ("3d_adaptive_unbalanced", np.float32, 1e-6, 2),
    ],
)
def test_list1_out_of_core_exact_parity(
    tree_kind: str,
    dtype: type[np.floating[Any]],
    tol: float,
    n_ring_slots: int,
) -> None:
    """Out-of-core Morton streaming matches full in-memory List-1 evaluation."""
    if tree_kind == "2d_uniform":
        geom = build_uniform_tree_geometry(2, n_levels=5)
    elif tree_kind == "2d_adaptive_balanced":
        geom = build_adaptive_tree_geometry(2, max_level=5, balanced=True)
    elif tree_kind == "2d_adaptive_unbalanced":
        geom = build_adaptive_tree_geometry(2, max_level=5, balanced=False)
    elif tree_kind == "3d_uniform":
        geom = build_uniform_tree_geometry(3, n_levels=4)
    elif tree_kind == "3d_adaptive_balanced":
        geom = build_adaptive_tree_geometry(3, max_level=4, balanced=True)
    else:
        geom = build_adaptive_tree_geometry(3, max_level=4, balanced=False)

    if "unbalanced" in tree_kind:
        tplan = build_traversal_plan(geom, mode="auto")
        assert not tplan.memory_report.is_2to1_balanced
        assert tplan.resolved_mode == "dual_tree"

    rng = np.random.default_rng(202609 + len(tree_kind) + n_ring_slots)
    dofs_per_box = 16
    dt = np.dtype(dtype)
    src = rng.standard_normal((geom.n_leaves, dofs_per_box)).astype(dt)
    ref = _reference_list1_eval(geom, src)

    full_bytes = 2 * geom.n_leaves * dofs_per_box * dt.itemsize
    # Force multi-chunk streaming (at least 4 chunks).
    cap_bytes = max(
        int(0.45 * full_bytes),
        n_ring_slots * 40 * dofs_per_box * dt.itemsize,
    )
    if cap_bytes >= full_bytes:
        cap_bytes = int(0.85 * full_bytes)
    config = SubtreeStreamConfig(
        max_vram_bytes=cap_bytes,
        n_ring_slots=n_ring_slots,
        precision_bytes=dt.itemsize,
    )

    out, plan, stats = stream_list1_out_of_core(
        geom,
        src,
        _pairwise_list1_fn,
        config=config,
    )

    assert plan.n_chunks >= 2
    assert plan.memory_report.peak_vram_bytes <= config.max_vram_bytes
    assert stats.peak_allocated_device_bytes <= config.max_vram_bytes
    assert stats.n_chunks == plan.n_chunks

    # Verify exact zero-missing, zero-duplicate pair coverage across chunks.
    assert plan.traversal_plan is not None
    ref_t, ref_s = plan.traversal_plan.query_list1_pairs()
    ref_pairs = set(zip(ref_t.tolist(), ref_s.tolist(), strict=True))
    chunk_ctxs = _build_chunk_list1_contexts(plan)
    streamed_pairs_list = [
        (int(t), int(s))
        for ctx in chunk_ctxs
        for t, s in zip(
            ctx.pair_target_boxes.tolist(),
            ctx.pair_source_boxes.tolist(),
            strict=True,
        )
    ]
    assert len(streamed_pairs_list) == len(set(streamed_pairs_list))
    assert set(streamed_pairs_list) == ref_pairs

    rel_err = float(np.linalg.norm(out - ref) / max(1e-30, np.linalg.norm(ref)))
    assert rel_err < tol, f"{tree_kind} ({dt}) rel_err={rel_err:.3e} >= {tol:.1e}"


def test_box_indexed_array_and_all_halo_scope_parity() -> None:
    """Box-indexed ``(n_boxes, dofs)`` arrays and ``halo_scope='all'`` work."""
    geom = build_uniform_tree_geometry(2, n_levels=6)
    rng = np.random.default_rng(42)
    dofs_per_box = 8
    src = rng.standard_normal((geom.n_boxes, dofs_per_box)).astype(np.float64)
    ref = _reference_list1_eval(geom, src)

    full_bytes = 2 * geom.n_leaves * dofs_per_box * 8
    config = SubtreeStreamConfig(
        max_vram_bytes=int(0.45 * full_bytes),
        n_ring_slots=3,
        precision_bytes=8,
    )
    plan_all = plan_subtree_stream(
        geom,
        config=config,
        dofs_per_box=dofs_per_box,
        halo_scope="all",
    )
    assert plan_all.n_chunks >= 3
    assert plan_all.memory_report.peak_vram_bytes <= config.max_vram_bytes
    assert len(plan_all.halo_specs) == plan_all.n_chunks
    assert all(
        ch.halo_spec is not None
        and np.array_equal(ch.halo_boxes, ch.halo_spec.all_halo_boxes)
        for ch in plan_all.chunks
    )

    out, _plan_l1, stats = stream_list1_out_of_core(
        geom,
        src,
        _pairwise_list1_fn,
        config=config,
    )
    assert stats.peak_allocated_device_bytes <= config.max_vram_bytes
    rel_err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    assert rel_err < 1e-13


# }}}


# {{{ Strict VRAM cap (<= 0.25 * full_problem_bytes) & budget enforcement


@pytest.mark.parametrize("dim", [2, 3])
def test_strict_vram_cap_quarter_budget_forces_many_chunks(dim: int) -> None:
    """Cap ``max_vram_bytes <= 0.25 * full_problem_bytes`` and verify parity."""
    geom = (
        build_uniform_tree_geometry(2, n_levels=6)
        if dim == 2
        else build_uniform_tree_geometry(3, n_levels=4)
    )
    dofs_per_box = 32
    bytes_per_box = dofs_per_box * 8
    full_problem_bytes = 2 * geom.n_leaves * bytes_per_box
    max_vram_bytes = int(0.25 * full_problem_bytes)
    operator_bytes = 4096

    config = SubtreeStreamConfig(
        max_vram_bytes=max_vram_bytes,
        n_ring_slots=3,
        precision_bytes=8,
    )
    rng = np.random.default_rng(100 + dim)
    src = rng.standard_normal((geom.n_leaves, dofs_per_box)).astype(np.float64)
    ref = _reference_list1_eval(geom, src)

    out, plan, stats = stream_list1_out_of_core(
        geom,
        src,
        _pairwise_list1_fn,
        config=config,
        operator_bytes=operator_bytes,
    )
    report = plan.memory_report
    assert report.full_problem_bytes == full_problem_bytes
    assert report.n_chunks >= 4
    assert report.peak_vram_bytes <= config.max_vram_bytes
    assert stats.peak_allocated_device_bytes <= config.max_vram_bytes
    assert report.vram_reduction_ratio >= 4.0
    assert report.estimated_overlap_efficiency >= 0.75

    # Verify exact disjoint Morton partition of all leaf boxes.
    all_owned = np.concatenate([ch.owned_boxes for ch in plan.chunks])
    assert all_owned.shape[0] == geom.n_leaves
    assert np.unique(all_owned).shape[0] == geom.n_leaves

    rel_err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    assert rel_err < 1e-13


def test_vram_budget_exceeded_raised_before_allocation() -> None:
    """Impossible VRAM caps raise ``VRAMBudgetExceeded`` cleanly."""
    geom = build_uniform_tree_geometry(2, n_levels=4)
    tiny_cfg = SubtreeStreamConfig(max_vram_bytes=16, n_ring_slots=3)
    with pytest.raises(VRAMBudgetExceeded):
        plan_subtree_stream(geom, config=tiny_cfg, dofs_per_box=64)

    alloc = TrackedDeviceAllocator(max_vram_bytes=128, operator_bytes=64)
    alloc.allocate_host_slot(64)
    assert alloc.peak_bytes == 128
    with pytest.raises(VRAMBudgetExceeded):
        alloc.allocate_host_slot(1)
    assert alloc.peak_bytes == 128


# }}}


# {{{ Host-RAM overflow backing via np.memmap


def test_memmap_host_backed_streaming_parity(tmp_path: Path) -> None:
    """Stream directly from ``np.memmap`` source into ``np.memmap`` output."""
    geom = build_adaptive_tree_geometry(
        3,
        max_level=5,
        balanced=True,
        refine_radius=0.30,
    )
    assert geom.n_leaves >= 150
    dofs_per_box = 16
    rng = np.random.default_rng(777)
    src_host = rng.standard_normal((geom.n_leaves, dofs_per_box)).astype(np.float64)
    ref = _reference_list1_eval(geom, src_host)

    src_path = tmp_path / "src_density.dat"
    src_mm = np.memmap(
        src_path, dtype=np.float64, mode="w+", shape=src_host.shape
    )
    np.copyto(src_mm, src_host)
    src_mm.flush()

    full_bytes = 2 * geom.n_leaves * dofs_per_box * 8
    config = SubtreeStreamConfig(
        max_vram_bytes=int(0.55 * full_bytes),
        n_ring_slots=3,
        use_memmap=True,
        memmap_dir=tmp_path,
        precision_bytes=8,
    )

    out_mm, plan, stats = stream_list1_out_of_core(
        geom,
        src_mm,
        _pairwise_list1_fn,
        config=config,
    )
    assert isinstance(out_mm, np.memmap)
    assert stats.memmap_used is True
    assert plan.n_chunks >= 2
    assert stats.peak_allocated_device_bytes <= config.max_vram_bytes
    assert Path(out_mm.filename).parent == tmp_path

    rel_err = float(np.linalg.norm(out_mm - ref) / np.linalg.norm(ref))
    assert rel_err < 1e-13

    # Also verify pre-allocated memmap output target.
    out_path2 = tmp_path / "out_explicit.dat"
    out_mm2 = np.memmap(
        out_path2, dtype=np.float64, mode="w+", shape=src_host.shape
    )
    out_res2, _plan2, stats2 = stream_list1_out_of_core(
        geom,
        src_mm,
        _pairwise_list1_fn,
        config=config,
        out_values=out_mm2,
    )
    assert out_res2 is out_mm2
    assert stats2.memmap_used is True
    rel_err2 = float(np.linalg.norm(out_mm2 - ref) / np.linalg.norm(ref))
    assert rel_err2 < 1e-13


# }}}


# {{{ Live OpenCL 3-queue execution on PoCL CPU & Intel GPU


@pytest.mark.parametrize("platform_hint", ["Portable", "Intel"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_live_opencl_three_queue_ring_streaming(
    platform_hint: str,
    dtype: type[np.floating[Any]],
    tmp_path: Path,
) -> None:
    """Run real 3-queue async OpenCL kernel streaming on PoCL CPU & Intel GPU."""
    found = _find_opencl_device(platform_hint)
    if found is None:
        pytest.skip(f"OpenCL platform matching {platform_hint!r} unavailable")
    ctx, supports_fp64 = found
    dt = np.dtype(dtype)
    if dt == np.dtype(np.float64) and not supports_fp64:
        pytest.skip(f"{platform_hint} device lacks cl_khr_fp64")

    props = cl.command_queue_properties.PROFILING_ENABLE
    q_compute = cl.CommandQueue(ctx, properties=props)

    geom = build_uniform_tree_geometry(3, n_levels=4)
    dofs_per_box = 16
    rng = np.random.default_rng(31415 + dt.itemsize)
    src = rng.standard_normal((geom.n_leaves, dofs_per_box)).astype(dt)
    ref = _reference_list1_eval(geom, src)

    full_bytes = 2 * geom.n_leaves * dofs_per_box * dt.itemsize
    config = SubtreeStreamConfig(
        max_vram_bytes=int(0.25 * full_bytes),
        n_ring_slots=3,
        precision_bytes=dt.itemsize,
    )
    eval_cl, telemetry = _make_opencl_list1_evaluator(ctx, dt)

    out, plan, stats = stream_list1_out_of_core(
        geom,
        src,
        eval_cl,
        config=config,
        queue=q_compute,
        profile=True,
    )

    assert plan.n_chunks >= 4
    assert stats.backend == "opencl"
    assert stats.n_ring_slots_used == 3
    assert stats.peak_allocated_device_bytes <= config.max_vram_bytes
    assert stats.total_h2d_bytes > 0
    assert stats.total_d2h_bytes == geom.n_leaves * dofs_per_box * dt.itemsize
    assert telemetry["n_launches"] == plan.n_chunks
    assert telemetry["n_wait_events"] >= plan.n_chunks

    tol = 1e-13 if dt == np.dtype(np.float64) else 1e-5
    rel_err = float(np.linalg.norm(out - ref) / np.linalg.norm(ref))
    assert rel_err < tol, (
        f"OpenCL ({platform_hint}, {dt}) rel_err={rel_err:.3e} >= {tol:.1e}"
    )

    # Verify memmap + adaptive unbalanced 3D tree on live OpenCL as well.
    if dt == np.dtype(np.float64):
        geom_adapt = build_adaptive_tree_geometry(
            3,
            max_level=5,
            balanced=False,
            refine_centers=np.array(
                [
                    [0.08, 0.08, 0.08],
                    [0.25, 0.25, 0.25],
                    [0.75, 0.25, 0.25],
                    [0.25, 0.75, 0.75],
                ]
            ),
            refine_radius=0.30,
        )
        tplan_a = build_traversal_plan(geom_adapt, mode="auto")
        assert not tplan_a.memory_report.is_2to1_balanced
        src_a = rng.standard_normal((geom_adapt.n_leaves, dofs_per_box)).astype(dt)
        ref_a = _reference_list1_eval(geom_adapt, src_a)
        src_mm = np.memmap(
            tmp_path / f"adapt_src_{platform_hint}.dat",
            dtype=dt,
            mode="w+",
            shape=src_a.shape,
        )
        np.copyto(src_mm, src_a)
        src_mm.flush()

        full_a = 2 * geom_adapt.n_leaves * dofs_per_box * dt.itemsize
        cfg_a = SubtreeStreamConfig(
            max_vram_bytes=int(0.75 * full_a),
            n_ring_slots=3,
            use_memmap=True,
            memmap_dir=tmp_path,
            precision_bytes=dt.itemsize,
        )
        eval_a, _ = _make_opencl_list1_evaluator(ctx, dt)
        out_a, plan_a, stats_a = stream_list1_out_of_core(
            geom_adapt,
            src_mm,
            eval_a,
            config=cfg_a,
            queue=q_compute,
            profile=True,
        )
        assert isinstance(out_a, np.memmap)
        assert stats_a.memmap_used is True
        assert stats_a.backend == "opencl"
        assert stats_a.peak_allocated_device_bytes <= cfg_a.max_vram_bytes
        assert plan_a.n_chunks >= 2
        rel_err_a = float(np.linalg.norm(out_a - ref_a) / np.linalg.norm(ref_a))
        assert rel_err_a < 1e-13


def test_opencl_driver_creates_three_distinct_queues() -> None:
    """``OutOfCoreSubtreeDriver`` allocates distinct H2D, compute, D2H queues."""
    found = (
        _find_opencl_device("NVIDIA")
        or _find_opencl_device("Portable")
        or _find_opencl_device("Intel")
    )
    if found is None:
        pytest.skip("No OpenCL device available")
    ctx, _ = found
    q_comp = cl.CommandQueue(ctx)
    geom = build_uniform_tree_geometry(2, n_levels=4)
    full_bytes = 2 * geom.n_leaves * 8 * 8
    cfg = SubtreeStreamConfig(max_vram_bytes=int(0.5 * full_bytes))
    plan = plan_subtree_stream(geom, config=cfg, dofs_per_box=8)
    driver = OutOfCoreSubtreeDriver(plan, queue=q_comp)
    assert driver.backend == "opencl"
    assert driver.compute_queue is q_comp
    assert driver.h2d_queue is not driver.compute_queue
    assert driver.d2h_queue is not driver.compute_queue
    assert driver.h2d_queue is not driver.d2h_queue


# }}}


# {{{ Custom eval_chunk driver test & loopty.out_of_core bridge fallback test


def test_driver_custom_eval_chunk_and_fallback_flag() -> None:
    """``OutOfCoreSubtreeDriver`` runs arbitrary chunk operators cleanly."""
    geom = build_uniform_tree_geometry(2, n_levels=5)
    dofs_per_box = 8
    rng = np.random.default_rng(123)
    src = rng.standard_normal((geom.n_leaves, dofs_per_box)).astype(np.float64)
    full_bytes = 2 * geom.n_leaves * dofs_per_box * 8
    cfg = SubtreeStreamConfig(
        max_vram_bytes=int(0.25 * full_bytes),
        n_ring_slots=3,
        precision_bytes=8,
    )
    plan = plan_subtree_stream(geom, config=cfg, dofs_per_box=dofs_per_box)
    seen_chunks: list[int] = []

    def _custom_op(
        chunk_spec: SubtreeChunkSpec,
        src_dev: np.ndarray,
        halo_src_dev: np.ndarray,
        out_dev: np.ndarray,
        queue: Any,
        wait_for: Any,
    ) -> None:
        seen_chunks.append(chunk_spec.chunk_index)
        halo_mean = (
            np.mean(halo_src_dev, axis=0, keepdims=True)
            if halo_src_dev.shape[0] > 0
            else 0.0
        )
        np.copyto(out_dev, 2.0 * src_dev + 0.5 * halo_mean)

    driver = OutOfCoreSubtreeDriver(plan, prefer_loopty_ooc=False)
    out, stats = driver.execute(src, _custom_op)
    assert seen_chunks == list(range(plan.n_chunks))
    assert stats.used_loopty_ooc is False
    assert stats.peak_allocated_device_bytes <= cfg.max_vram_bytes

    # Reconstruct exact reference per chunk.
    assert geom.leaf_box_ids is not None
    box_to_leaf = np.full(geom.n_boxes, -1, dtype=np.intp)
    box_to_leaf[geom.leaf_box_ids] = np.arange(geom.n_leaves, dtype=np.intp)
    ref = np.zeros_like(src)
    for ch in plan.chunks:
        o_rows = box_to_leaf[ch.owned_boxes]
        h_rows = box_to_leaf[ch.halo_boxes]
        h_mean = np.mean(src[h_rows], axis=0, keepdims=True) if h_rows.size else 0.0
        ref[o_rows] = 2.0 * src[o_rows] + 0.5 * h_mean
    assert np.allclose(out, ref, rtol=1e-14, atol=1e-14)


# }}}


# {{{ 2B-DOF (2^22 boxes x 8^3 DOFs) scale-projection check


def test_scale_projection_2b_dofs_141gib_and_32gib() -> None:
    """Synthetic 2B-DOF 3D tree plans cleanly inside 141 GiB and 32 GiB."""
    n_leaves = 1 << 22  # 4,194,304 leaf boxes
    dofs_per_box = 8**3  # 512 DOFs/box -> 2,147,483,648 DOFs (~2.15B DOFs)
    gib = 1024**3
    geom_2b = SyntheticTreeGeometry(dim=3, n_leaves=n_leaves)

    # 1. H200-class 141 GiB cap (with 1 GiB resident operators/tables).
    cfg_141 = SubtreeStreamConfig(
        max_vram_bytes=141 * gib,
        n_ring_slots=3,
        precision_bytes=8,
    )
    plan_141 = plan_subtree_stream(
        geom_2b,
        config=cfg_141,
        dofs_per_box=dofs_per_box,
        operator_bytes=1 * gib,
    )
    rep_141 = plan_141.memory_report
    assert rep_141.full_problem_bytes == 32 * gib
    assert rep_141.peak_vram_bytes <= cfg_141.max_vram_bytes
    assert rep_141.halo_overhead_ratio <= 0.10

    # 2. Workstation 32 GiB cap (strict 3-slot streaming under 32 GiB).
    cfg_32 = SubtreeStreamConfig(
        max_vram_bytes=32 * gib,
        n_ring_slots=3,
        precision_bytes=8,
    )
    plan_32 = plan_subtree_stream(
        geom_2b,
        config=cfg_32,
        dofs_per_box=dofs_per_box,
        operator_bytes=512 * 1024**2,
    )
    rep_32 = plan_32.memory_report
    assert rep_32.n_chunks >= 4
    assert rep_32.peak_vram_bytes <= cfg_32.max_vram_bytes
    assert rep_32.halo_overhead_ratio < 0.10
    assert rep_32.estimated_overlap_efficiency >= 0.75
    assert sum(ch.n_owned for ch in plan_32.chunks) == n_leaves

    # 3. Tight 16 GiB cap (8+ chunks, >2x VRAM reduction, <12% List-1 halo).
    cfg_16 = SubtreeStreamConfig(
        max_vram_bytes=16 * gib,
        n_ring_slots=3,
        precision_bytes=8,
    )
    plan_16 = plan_subtree_stream(
        geom_2b,
        config=cfg_16,
        dofs_per_box=dofs_per_box,
        operator_bytes=512 * 1024**2,
    )
    rep_16 = plan_16.memory_report
    assert rep_16.n_chunks >= 8
    assert rep_16.peak_vram_bytes <= cfg_16.max_vram_bytes
    assert rep_16.vram_reduction_ratio >= 2.0
    assert rep_16.halo_overhead_ratio < 0.12
    assert rep_16.estimated_overlap_efficiency >= 0.85

    # 4. Full Lists 1-4 halo scope inside 32 GiB.
    plan_32_all = plan_subtree_stream(
        geom_2b,
        config=cfg_32,
        dofs_per_box=dofs_per_box,
        operator_bytes=512 * 1024**2,
        halo_scope="all",
    )
    rep_32_all = plan_32_all.memory_report
    assert rep_32_all.n_chunks >= 4
    assert rep_32_all.peak_vram_bytes <= cfg_32.max_vram_bytes
    assert rep_32_all.halo_overhead_ratio < 0.35


# }}}


# {{{ Wave-9f streaming roofline optimizations: cache, L2 sizing, pinned, zero-fill


def test_stream_list1_cached_plan_driver_reuse_and_mutated_density_parity() -> None:
    """Cached plan/driver reuse gives exact parity on identical & mutated inputs."""
    import gc
    import weakref

    clear_stream_cache()
    geom = build_uniform_tree_geometry(3, n_levels=4)
    dofs_per_box = 16
    rng = np.random.default_rng(20261222)
    src1 = np.ascontiguousarray(
        rng.standard_normal((geom.n_leaves, dofs_per_box)), dtype=np.float64
    )
    src2 = np.ascontiguousarray(
        rng.standard_normal((geom.n_leaves, dofs_per_box)) * 3.1 - 0.9,
        dtype=np.float64,
    )
    ref1 = _reference_list1_eval(geom, src1)
    ref2 = _reference_list1_eval(geom, src2)

    full_bytes = 2 * geom.n_leaves * dofs_per_box * 8
    cfg = SubtreeStreamConfig(
        max_vram_bytes=int(0.35 * full_bytes),
        n_ring_slots=3,
        precision_bytes=8,
    )

    # 1. Repeated calls on same geom/config automatically reuse plan & driver.
    out1, plan1, stats1 = stream_list1_out_of_core(
        geom, src1, _pairwise_list1_fn, config=cfg
    )
    out2, plan2, stats2 = stream_list1_out_of_core(
        geom, src2, _pairwise_list1_fn, config=cfg
    )
    assert plan2 is plan1
    assert stats1.zero_outputs_used is False
    assert stats2.zero_outputs_used is False
    assert float(np.linalg.norm(out1 - ref1) / np.linalg.norm(ref1)) < 1e-14
    assert float(np.linalg.norm(out2 - ref2) / np.linalg.norm(ref2)) < 1e-14

    # 2. In-place mutation of the exact same input array produces zero stale data.
    src_mut = src1.copy()
    out_m1, plan_m1, _ = stream_list1_out_of_core(
        geom, src_mut, _pairwise_list1_fn, config=cfg
    )
    assert plan_m1 is plan1
    assert np.allclose(out_m1, ref1, rtol=1e-14, atol=1e-14)
    src_mut[:] = src2
    out_m2, plan_m2, _ = stream_list1_out_of_core(
        geom, src_mut, _pairwise_list1_fn, config=cfg
    )
    assert plan_m2 is plan1
    assert float(np.linalg.norm(out_m2 - ref2) / np.linalg.norm(ref2)) < 1e-14

    # 3. Explicit plan= and driver= reuse & mismatch validation.
    with OutOfCoreSubtreeDriver(plan1) as explicit_drv:
        out_exp, plan_exp, _ = stream_list1_out_of_core(
            geom, src2, _pairwise_list1_fn, config=cfg, driver=explicit_drv
        )
        assert plan_exp is plan1
        assert np.allclose(out_exp, ref2, rtol=1e-14, atol=1e-14)
        other_plan = plan_subtree_stream(
            geom, config=cfg, dofs_per_box=dofs_per_box, target_chunks=8
        )
        with pytest.raises(ValueError, match=r"does not match driver\.plan"):
            stream_list1_out_of_core(
                geom,
                src2,
                _pairwise_list1_fn,
                config=cfg,
                plan=other_plan,
                driver=explicit_drv,
            )

    # 4. Weakref eviction prevents ABA collisions after geometry GC.
    geom_tmp = build_uniform_tree_geometry(2, n_levels=4)
    g_ref = weakref.ref(geom_tmp)
    src_tmp = rng.standard_normal((geom_tmp.n_leaves, 8)).astype(np.float64)
    cfg_tmp = SubtreeStreamConfig(
        max_vram_bytes=int(0.45 * 2 * geom_tmp.n_leaves * 8 * 8),
        n_ring_slots=3,
        precision_bytes=8,
    )
    out_tmp, plan_tmp, _ = stream_list1_out_of_core(
        geom_tmp, src_tmp, _pairwise_list1_fn, config=cfg_tmp
    )
    assert np.allclose(
        out_tmp, _reference_list1_eval(geom_tmp, src_tmp), rtol=1e-14, atol=1e-14
    )
    del geom_tmp, plan_tmp, out_tmp
    gc.collect()
    assert g_ref() is None
    clear_stream_cache()


def test_l2_friendly_chunk_sizing_discrete_gpu_vs_cpu_and_cap_enforcement() -> None:
    """Discrete GPUs pick L2-friendly 16-32 chunks; CPUs avoid over-fragmenting."""

    class _MockDevice:
        def __init__(
            self,
            *,
            dev_type: int,
            unified: bool,
            l2_bytes: int = 1536 * 1024,
        ) -> None:
            self.type = dev_type
            self.host_unified_memory = unified
            self.global_mem_cache_size = l2_bytes
            self.global_mem_size = 11 * 1024**3

    class _MockQueue:
        def __init__(self, device: _MockDevice) -> None:
            self.device = device

    gpu_q = _MockQueue(
        _MockDevice(dev_type=int(cl.device_type.GPU), unified=False)
    )
    cpu_q = _MockQueue(
        _MockDevice(dev_type=int(cl.device_type.CPU), unified=True)
    )

    # 1. Synthetic 256 MiB 3D L6 q=8 problem at 128 MiB cap:
    # discrete GPU picks 32 chunks (~32 MiB peak <= 128 MiB cap), while CPU
    # keeps 8 large chunks to minimize host-copy / halo overhead.
    geom_256 = SyntheticTreeGeometry(dim=3, n_leaves=32768)
    cfg_128 = SubtreeStreamConfig(
        max_vram_bytes=128 * 1024 * 1024, n_ring_slots=3, precision_bytes=8
    )
    plan_gpu = plan_subtree_stream(
        geom_256, config=cfg_128, dofs_per_box=512, queue=gpu_q
    )
    plan_cpu = plan_subtree_stream(
        geom_256, config=cfg_128, dofs_per_box=512, queue=cpu_q
    )
    assert 16 <= plan_gpu.n_chunks <= 32
    assert plan_gpu.n_chunks > plan_cpu.n_chunks
    assert plan_cpu.n_chunks == 8
    assert plan_gpu.memory_report.peak_vram_bytes <= cfg_128.max_vram_bytes
    assert plan_cpu.memory_report.peak_vram_bytes <= cfg_128.max_vram_bytes

    # 2. Explicit target_chunks override is respected while enforcing VRAM cap.
    plan_override = plan_subtree_stream(
        geom_256,
        config=cfg_128,
        dofs_per_box=512,
        queue=gpu_q,
        target_chunks=8,
    )
    assert plan_override.n_chunks == 8
    assert plan_override.memory_report.peak_vram_bytes <= cfg_128.max_vram_bytes

    # 3. Concrete 3D L5 tree (16 MiB working set, 8 MiB cap): GPU targets >= 16
    # chunks while CPU stays at <= 8 chunks, both strictly under cap.
    geom_l5 = build_uniform_tree_geometry(3, n_levels=5)  # 4096 leaves
    dofs_l5 = 256  # 16 MiB full problem
    cfg_l5 = SubtreeStreamConfig(
        max_vram_bytes=8 * 1024 * 1024, n_ring_slots=3, precision_bytes=8
    )
    p_l5_gpu = plan_subtree_stream(
        geom_l5, config=cfg_l5, dofs_per_box=dofs_l5, queue=gpu_q
    )
    p_l5_cpu = plan_subtree_stream(
        geom_l5, config=cfg_l5, dofs_per_box=dofs_l5, queue=cpu_q
    )
    assert 16 <= p_l5_gpu.n_chunks <= 32
    assert p_l5_gpu.n_chunks > p_l5_cpu.n_chunks
    assert p_l5_gpu.memory_report.peak_vram_bytes <= cfg_l5.max_vram_bytes
    assert p_l5_cpu.memory_report.peak_vram_bytes <= cfg_l5.max_vram_bytes

    # 4. Tiny tree (< 8 MiB working set): discrete GPU does NOT over-fragment.
    geom_tiny = build_uniform_tree_geometry(3, n_levels=4)  # 512 leaves (~128 KiB)
    cfg_tiny = SubtreeStreamConfig(
        max_vram_bytes=int(0.5 * 2 * 512 * 16 * 8), n_ring_slots=3, precision_bytes=8
    )
    p_tiny_gpu = plan_subtree_stream(
        geom_tiny, config=cfg_tiny, dofs_per_box=16, queue=gpu_q
    )
    p_tiny_cpu = plan_subtree_stream(
        geom_tiny, config=cfg_tiny, dofs_per_box=16, queue=cpu_q
    )
    assert p_tiny_gpu.n_chunks == p_tiny_cpu.n_chunks
    assert p_tiny_gpu.memory_report.peak_vram_bytes <= cfg_tiny.max_vram_bytes


def test_pinned_staging_lifecycle_and_zero_outputs_safety() -> None:
    """Pinned staging cleans up cleanly; overwrite & accumulate paths stay exact."""
    found = (
        _find_opencl_device("NVIDIA")
        or _find_opencl_device("Portable")
        or _find_opencl_device("Intel")
    )
    if found is None:
        pytest.skip("No OpenCL device available")
    ctx, supports_fp64 = found
    dt = np.dtype(np.float64 if supports_fp64 else np.float32)
    tol = 1e-13 if dt == np.dtype(np.float64) else 1e-5

    q_comp = cl.CommandQueue(
        ctx, properties=cl.command_queue_properties.PROFILING_ENABLE
    )
    geom = build_uniform_tree_geometry(3, n_levels=4)
    dofs_per_box = 16
    rng = np.random.default_rng(7771)
    src1 = rng.standard_normal((geom.n_leaves, dofs_per_box)).astype(dt)
    src2 = (rng.standard_normal((geom.n_leaves, dofs_per_box)) * 1.7 + 0.3).astype(
        dt
    )
    ref1 = _reference_list1_eval(geom, src1)
    ref2 = _reference_list1_eval(geom, src2)

    full_bytes = 2 * geom.n_leaves * dofs_per_box * dt.itemsize
    cfg = SubtreeStreamConfig(
        max_vram_bytes=int(0.25 * full_bytes),
        n_ring_slots=3,
        precision_bytes=dt.itemsize,
    )
    plan = plan_subtree_stream(geom, config=cfg, dofs_per_box=dofs_per_box)
    ctxs = _build_chunk_list1_contexts(plan)
    eval_cl, _ = _make_opencl_list1_evaluator(ctx, dt)

    def _overwrite_chunk(
        ch: SubtreeChunkSpec,
        s_dev: Any,
        h_dev: Any,
        o_dev: Any,
        q: Any,
        wf: Any,
    ) -> Any:
        return eval_cl(ctxs[ch.chunk_index], s_dev, h_dev, o_dev, q, wf)

    _overwrite_chunk.overwrites_output = True  # type: ignore[attr-defined]

    # 1. Test pinned_staging=True/False with overwrite kernel (zero_outputs=False)
    # even when out_values is pre-filled with NaN/garbage and across repeated runs.
    for pinned_flag in (True, False):
        with OutOfCoreSubtreeDriver(
            plan,
            queue=q_comp,
            profile=True,
            pinned_staging=pinned_flag,
        ) as drv:
            assert drv.pinned_staging is pinned_flag
            out_pre = np.full_like(src1, np.nan)
            out1, st1 = drv.execute(src1, _overwrite_chunk, out_values=out_pre)
            assert out1 is out_pre
            assert st1.zero_outputs_used is False
            assert st1.peak_allocated_device_bytes <= cfg.max_vram_bytes
            assert float(np.linalg.norm(out1 - ref1) / np.linalg.norm(ref1)) < tol

            # Second run with mutated input reuses the exact ring & pinned slots.
            out2, st2 = drv.execute(src2, _overwrite_chunk)
            assert st2.zero_outputs_used is False
            assert float(np.linalg.norm(out2 - ref2) / np.linalg.norm(ref2)) < tol

        # Verify clean unmap & idempotent close (zero leaked pinned refs).
        assert drv.is_closed is True
        assert len(drv._pinned_cleanup_refs) == 0
        drv.close()

    # 2. Test accumulative OpenCL kernel (out_buf[i] += src_buf[i]) with default
    # zero_outputs=None (must safely zero-fill!) across repeated runs & ring reuse.
    ctype = "double" if dt == np.dtype(np.float64) else "float"
    pragma = (
        "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
        if ctype == "double"
        else ""
    )
    acc_prg = cl.Program(
        ctx,
        f"""
        {pragma}
        __kernel void add_src(
            __global const {ctype} *s, __global {ctype} *o, int n
        ) {{
            int i = get_global_id(0);
            if (i < n) o[i] += s[i];
        }}
        """,
    ).build()
    acc_knl = cl.Kernel(acc_prg, "add_src")

    def _accum_chunk(
        _ch: SubtreeChunkSpec,
        s_dev: Any,
        _h_dev: Any,
        o_dev: Any,
        q: Any,
        wf: Any,
    ) -> Any:
        n = int(o_dev.size)
        return acc_knl(
            q,
            (n,),
            None,
            s_dev.data,
            o_dev.data,
            np.int32(n),
            wait_for=list(wf) if wf else None,
        )

    with OutOfCoreSubtreeDriver(plan, queue=q_comp, pinned_staging=False) as drv_acc:
        # Pre-filled non-zero output must be zeroed before accumulative kernel runs!
        out_dirty = np.full_like(src1, 123.45)
        res_a1, st_a1 = drv_acc.execute(src1, _accum_chunk, out_values=out_dirty)
        assert st_a1.zero_outputs_used is True
        assert np.allclose(res_a1, src1, rtol=tol, atol=tol)

        # Second call reuses the exact ring slots; must NOT add src1 + src2!
        res_a2, st_a2 = drv_acc.execute(src2, _accum_chunk)
        assert st_a2.zero_outputs_used is True
        assert np.allclose(res_a2, src2, rtol=tol, atol=tol)


# }}}
