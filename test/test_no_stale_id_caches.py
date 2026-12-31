# SPDX-License-Identifier: MIT
"""GC-churn and AST regression tests proving zero stale ``id()``-keyed caches."""

from __future__ import annotations

import ast
import gc
import weakref
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from volumential._runtime._weak_cache import (
    WeakContextSubkeyLRUCache,
    WeakIdentityMap,
    _IdentityRef,
    queue_identity_token,
    weak_object_token,
)


@dataclass(frozen=True)
class _UnhashablePayload:
    """Frozen dataclass containing a NumPy array (weakrefable, unhashable)."""

    tag: int
    data: np.ndarray


def _first_opencl_device():
    """Return the first available OpenCL device or skip if unavailable."""
    pyopencl = pytest.importorskip("pyopencl")
    try:
        platforms = pyopencl.get_platforms()
    except pyopencl.LogicError:
        pytest.skip("no OpenCL platform available")
    for plat in platforms:
        devs = plat.get_devices()
        if devs:
            return pyopencl, devs[0]
    pytest.skip("no OpenCL device available")


def test_weak_identity_map_gc_churn_and_late_callback_safety() -> None:
    """WeakIdentityMap never returns stale entries, leaks, or clobbers live keys."""
    evicted: list[int] = []
    cache: WeakIdentityMap[_UnhashablePayload, int] = WeakIdentityMap(
        on_evict=evicted.append
    )
    seen_ids: set[int] = set()
    reused_id = False

    for i in range(250):
        obj = _UnhashablePayload(tag=i, data=np.full(4, float(i)))
        if id(obj) in seen_ids:
            reused_id = True
        seen_ids.add(id(obj))
        assert cache.get(obj) is None
        cache[obj] = i
        assert cache[obj] == i
        assert obj in cache
        del obj
        gc.collect()

    assert len(cache) == 0
    assert len(evicted) == 250
    assert reused_id or len(seen_ids) <= 250

    # Simulate a delayed GC callback from an earlier dead _IdentityRef whose
    # hash collides with a live entry currently in the map.
    live_obj = _UnhashablePayload(tag=999, data=np.zeros(2))
    cache[live_obj] = 999
    stale_dummy = _UnhashablePayload(tag=-1, data=np.zeros(1))
    stale_ref: _IdentityRef[_UnhashablePayload] = _IdentityRef(stale_dummy)
    stale_ref._hash = object.__hash__(live_obj)
    del stale_dummy
    gc.collect()
    assert stale_ref() is None
    cache._evict_dead(stale_ref)
    assert cache.get(live_obj) == 999
    assert len(cache) == 1


def test_weak_identity_map_lru_bound_and_cache_clear() -> None:
    """WeakIdentityMap enforces maxsize LRU eviction and supports cache_clear."""
    evicted: list[str] = []
    cache: WeakIdentityMap[_UnhashablePayload, str] = WeakIdentityMap(
        maxsize=2, on_evict=evicted.append
    )
    a = _UnhashablePayload(tag=1, data=np.zeros(1))
    b = _UnhashablePayload(tag=2, data=np.zeros(1))
    c = _UnhashablePayload(tag=3, data=np.zeros(1))

    cache[a] = "a"
    cache[b] = "b"
    assert cache.get(a) == "a"  # Touch 'a' so 'b' becomes LRU
    cache[c] = "c"

    assert evicted == ["b"]
    assert cache.get(a) == "a"
    assert cache.get(b) is None
    assert cache.get(c) == "c"

    cache.cache_clear()
    assert len(cache) == 0


def test_monotonic_tokens_never_collide_across_gc_churn() -> None:
    """weak_object_token and queue_identity_token never repeat after GC."""

    class _MockQueue:
        """Weak-referenceable mock queue without C int_ptr."""

    assert queue_identity_token(None) == 0

    arr_tokens: set[int] = set()
    q_tokens: set[int] = set()
    for i in range(200):
        arr = np.arange(8, dtype=np.int32) + i
        tok = weak_object_token(arr)
        assert tok > 0
        assert tok not in arr_tokens
        arr_tokens.add(tok)
        del arr

        mq = _MockQueue()
        qtok = queue_identity_token(mq)
        assert qtok < 0
        assert qtok not in q_tokens
        q_tokens.add(qtok)
        del mq

        if i % 25 == 0:
            gc.collect()

    assert len(arr_tokens) == 200
    assert len(q_tokens) == 200


def test_unified_bbq_patch_registry_gc_churn() -> None:
    """Deleting lens surfaces evicts _PATCH_ANALYTIC_REGISTRY cleanly."""
    from volumential.fmm.recursive_3d_rcip import SphericalLens3D
    from volumential.fmm.unified_bbq._patches import (
        _PATCH_ANALYTIC_REGISTRY,
        make_cube_patch_surface,
        make_lens_patch_surface,
    )

    _PATCH_ANALYTIC_REGISTRY.clear()
    for i in range(20):
        lens = SphericalLens3D(radius=0.5 + 0.01 * i)
        lens_surf = make_lens_patch_surface(lens, subdivisions=1, quad_order=3)
        assert _PATCH_ANALYTIC_REGISTRY.get(lens_surf) is lens
        del lens_surf, lens
        gc.collect()
        assert len(_PATCH_ANALYTIC_REGISTRY) == 0

        # A freshly built cube surface (potentially at a recycled address) must
        # never inherit an evicted lens surface's analytic geometry.
        cube_surf = make_cube_patch_surface(
            half_width=0.5, panels_per_face_side=1, quad_order=3
        )
        assert _PATCH_ANALYTIC_REGISTRY.get(cube_surf) is None
        del cube_surf
        gc.collect()

    assert len(_PATCH_ANALYTIC_REGISTRY) == 0


def test_fast_volume_pareto_split_topo_cache_gc_churn() -> None:
    """Deleting SparseSweepTopology objects evicts _SPLIT_TOPO_CACHE cleanly."""
    from volumential.fmm.fast_volume_pareto.topology import (
        _SPLIT_TOPO_CACHE,
        _get_split_topo,
        build_uniform_sweep_topology,
    )

    _SPLIT_TOPO_CACHE.clear()
    for n in (2, 3, 2, 4, 2, 3, 2, 4):
        topo = build_uniform_sweep_topology(n, n, n)
        tables = _get_split_topo(topo)
        assert _get_split_topo(topo) is tables
        assert tables[0][0].shape == (n**3,)
        assert len(_SPLIT_TOPO_CACHE) == 1
        del tables, topo
        gc.collect()
        assert len(_SPLIT_TOPO_CACHE) == 0


def test_dmk_opencl_context_caches_evict_without_leaking_contexts() -> None:
    """DMK OpenCL caches share across queues on one context and evict on GC."""
    cl, dev = _first_opencl_device()

    from volumential.dmk.ops._common import (
        _SOG_TRANSPOSE_PERM_CACHE,
        _get_sog_transpose_perm_dev,
    )
    from volumential.dmk.solver._device_cache import (
        _CTX_DEV_CACHE,
        _cached_shift_one_dev,
        _const_i32_dev,
        _ctx_dev_bucket,
        _upload_2d_with_t_cache,
    )

    _SOG_TRANSPOSE_PERM_CACHE.clear()
    _CTX_DEV_CACHE.clear()

    for step in range(4):
        ctx = cl.Context([dev])
        q1 = cl.CommandQueue(ctx)
        q2 = cl.CommandQueue(ctx)
        ctx_ref = weakref.ref(ctx)
        q1_ctx_ref = weakref.ref(q1.context)

        p1 = _get_sog_transpose_perm_dev(q1, 4)
        p2 = _get_sog_transpose_perm_dev(q2, 4)
        assert np.array_equal(p1.get(), p2.get())
        assert len(_SOG_TRANSPOSE_PERM_CACHE) == 1

        c1 = _const_i32_dev(q1, (0, 1, 2, step))
        c2 = _const_i32_dev(q2, (0, 1, 2, step))
        assert np.array_equal(c1.get(), c2.get())

        s1 = _cached_shift_one_dev(q1, 5, np.dtype(np.complex128))
        assert np.allclose(s1.get(), 1.0 + 0.0j)

        bucket = _ctx_dev_bucket(q1)
        assert _ctx_dev_bucket(q2) is bucket
        bucket["mat2d"] = _upload_2d_with_t_cache(
            q1, np.eye(3, dtype=np.float64) * (step + 1)
        )
        assert np.allclose(
            bucket["mat2d"].with_queue(q2).get(), np.eye(3) * (step + 1)
        )
        assert len(_CTX_DEV_CACHE) == 1

        del p1, p2, c1, c2, s1, bucket, q1, q2, ctx
        gc.collect()

        assert ctx_ref() is None
        assert q1_ctx_ref() is None
        assert len(_SOG_TRANSPOSE_PERM_CACHE) == 0
        assert len(_CTX_DEV_CACHE) == 0


def test_opencl_compiled_cache_evicts_on_context_gc() -> None:
    """WeakContextSubkeyLRUCache shares across queues and evicts dead contexts."""
    cl, dev = _first_opencl_device()

    cache: WeakContextSubkeyLRUCache[object, str, str] = WeakContextSubkeyLRUCache(
        maxsize=2
    )
    for idx in range(4):
        ctx = cl.Context([dev])
        q1 = cl.CommandQueue(ctx)
        q2 = cl.CommandQueue(ctx)
        ctx_ref = weakref.ref(ctx)

        cache.put(q1.context, "k0", f"val0_{idx}")
        cache.put(q1.context, "k1", f"val1_{idx}")
        assert cache.get(q2.context, "k0") == f"val0_{idx}"
        cache.put(q2.context, "k2", f"val2_{idx}")
        # k1 was LRU and evicted; k0 and k2 remain.
        assert cache.get(q1.context, "k1") is None
        assert cache.get(q1.context, "k2") == f"val2_{idx}"
        assert len(cache) == 2

        del q1, q2, ctx
        gc.collect()
        assert ctx_ref() is None
        assert len(cache) == 0


def test_weak_cache_put_ignores_late_eviction_after_overwrite() -> None:
    """_weak_cache_put's GC callback cannot evict a newer entry at the same key."""
    from volumential._runtime.device import (
        _weak_cache_get,
        _weak_cache_put,
        _WeakCacheDict,
    )

    cache = _WeakCacheDict()
    a1 = np.arange(4, dtype=np.int32)
    a2 = np.arange(4, dtype=np.int32)
    shared_key = ("manual", 42)

    assert _weak_cache_put(cache, shared_key, "first", (a1,)) is True
    assert _weak_cache_put(cache, shared_key, "second", (a2,)) is True
    del a1
    gc.collect()

    assert _weak_cache_get(cache, shared_key) == (True, "second")
    del a2
    gc.collect()
    assert _weak_cache_get(cache, shared_key) == (False, None)


def test_ooc_list1_stream_cache_evicts_on_geom_and_tplan_gc() -> None:
    """Out-of-core List-1 stream caches evict immediately when geom/tplan die."""
    from volumential._runtime.out_of_core._config import SubtreeStreamConfig
    from volumential._runtime.out_of_core._list1_stream import (
        _GLOBAL_PLAN_LRU,
        _GLOBAL_STREAM_LRU,
        clear_stream_cache,
        stream_list1_out_of_core,
    )
    from volumential._runtime.traversal import (
        build_traversal_plan,
        build_uniform_tree_geometry,
    )

    clear_stream_cache()
    cfg = SubtreeStreamConfig(max_vram_bytes=1024 * 1024, n_ring_slots=2)

    def _pairwise_sum(t_boxes: np.ndarray, s_boxes: np.ndarray, src: np.ndarray):
        return src

    # 1. Churn geometries completely -> _GLOBAL_STREAM_LRU must return to 0.
    for step in range(4):
        geom = build_uniform_tree_geometry(2, 2, extent=float(step + 1))
        n_leaves = int(geom.n_leaves)
        src = np.full((n_leaves, 2), float(step + 1), dtype=np.float64)
        out, _, _ = stream_list1_out_of_core(
            geom,
            src,
            _pairwise_sum,
            config=cfg,
            queue=None,
            use_cache=True,
        )
        assert np.allclose(out, float(step + 1) * n_leaves)
        assert len(_GLOBAL_STREAM_LRU) == 1
        del out, src, geom
        gc.collect()
        assert len(_GLOBAL_STREAM_LRU) == 0

    # 2. Keep geom alive while creating distinct TraversalPlan instances ->
    #    monotonic tokens prevent any collision, per-geom LRU bounds entries to
    #    _MAX_PER_GEOM_STREAM_CACHE, and deleting geom frees all plans + LRU.
    from volumential._runtime.out_of_core._list1_stream import (
        _MAX_PER_GEOM_STREAM_CACHE,
    )
    from volumential._runtime.out_of_core._planner import plan_subtree_stream

    geom = build_uniform_tree_geometry(2, 2)
    n_leaves = int(geom.n_leaves)
    src = np.ones((n_leaves, 1), dtype=np.float64)
    tplan_refs: list[weakref.ReferenceType[object]] = []
    for _ in range(_MAX_PER_GEOM_STREAM_CACHE + 2):
        tplan = build_traversal_plan(geom, mode="explicit_csr")
        tplan_refs.append(weakref.ref(tplan))
        out, _, _ = stream_list1_out_of_core(
            geom,
            src,
            _pairwise_sum,
            config=cfg,
            traversal_plan=tplan,
            queue=None,
            use_cache=True,
        )
        assert np.allclose(out, float(n_leaves))
        assert len(_GLOBAL_STREAM_LRU) <= _MAX_PER_GEOM_STREAM_CACHE
        del out, tplan
        gc.collect()

    assert len(_GLOBAL_STREAM_LRU) == _MAX_PER_GEOM_STREAM_CACHE
    # Evicted older TraversalPlans must already be collected (not leaked).
    assert tplan_refs[0]() is None
    assert tplan_refs[1]() is None

    # 3. Direct plan= path -> _GLOBAL_PLAN_LRU evicts immediately on plan GC.
    plan = plan_subtree_stream(geom, config=cfg, dofs_per_box=1, halo_scope="list1")
    out, _, _ = stream_list1_out_of_core(
        geom,
        src,
        _pairwise_sum,
        config=cfg,
        plan=plan,
        queue=None,
        use_cache=True,
    )
    assert np.allclose(out, float(n_leaves))
    assert len(_GLOBAL_PLAN_LRU) == 1
    del out, plan
    gc.collect()
    assert len(_GLOBAL_PLAN_LRU) == 0

    del geom
    gc.collect()
    assert len(_GLOBAL_STREAM_LRU) == 0
    assert len(_GLOBAL_PLAN_LRU) == 0
    assert all(ref() is None for ref in tplan_refs)


def test_cleaned_modules_contain_no_bare_id_calls() -> None:
    """AST ratchet ensuring cleaned cache modules never reintroduce bare id()."""
    repo_root = Path(__file__).resolve().parent.parent
    cleaned_modules = (
        "volumential/_runtime/_weak_cache.py",
        "volumential/_runtime/device.py",
        "volumential/_runtime/out_of_core/_list1_stream.py",
        "volumential/dmk/ops/_common.py",
        "volumential/dmk/solver/_device_cache.py",
        "volumential/fmm/fast_volume_pareto/topology.py",
        "volumential/fmm/native_driver/_near_lists.py",
        "volumential/fmm/sumpy/_tree_indep.py",
        "volumential/fmm/unified_bbq/_patches.py",
        "volumential/fmm/unified_bbq/_solver.py",
        "volumential/fmm/unified_boxcode/kernels/_compile_and_launch.py",
    )
    offenders: list[str] = []
    for rel_path in cleaned_modules:
        src = (repo_root / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "id"
            ):
                offenders.append(f"{rel_path}:{node.lineno}")
    assert offenders == [], f"Unexpected bare id() calls found: {offenders}"
