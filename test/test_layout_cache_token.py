# SPDX-License-Identifier: MIT
"""The one array-layout cache token, shared by List 1 and the layout checks.

:func:`volumential.mesh.meshgen._array_layout_cache_token` keys the
List 1 single-table level check (with the queue) and the box-layout validation
and List 4 caches (without it).  It used to be written twice, once per use.
"""

import subprocess
import sys

import numpy as np

import pyopencl as cl
import pyopencl.array as cla


def test_kernel_symmetry_and_box_layout_share_one_token_function():
    from volumential.kernels import symmetry as kernel_symmetry
    from volumential.mesh import meshgen as box_layout

    assert (
        kernel_symmetry._array_layout_cache_token
        is box_layout._array_layout_cache_token
    )


def test_token_names_the_buffer_and_the_queue_only_when_given(ctx_factory):
    import gc

    from volumential._runtime._weak_cache import (
        queue_identity_token,
        weak_object_token,
    )
    from volumential.mesh.meshgen import _array_layout_cache_token

    queue = cl.CommandQueue(ctx_factory())
    ary = cla.to_device(queue, np.arange(10, dtype=np.int32))
    layout = (
        int(ary.base_data.int_ptr),
        int(ary.offset),
        int(ary.size),
        ary.dtype.str,
    )

    assert _array_layout_cache_token(ary) == ("cl", *layout)
    assert _array_layout_cache_token(ary, queue) == (
        "cl",
        queue_identity_token(queue),
        *layout,
    )

    # Re-wrapping the same memory gives the same token; a view at an offset
    # does not.
    rewrapped = cla.Array(queue, ary.shape, ary.dtype, data=ary.base_data)
    assert _array_layout_cache_token(rewrapped) == _array_layout_cache_token(ary)
    assert _array_layout_cache_token(ary[2:]) != _array_layout_cache_token(ary)

    host = np.arange(10, dtype=np.int32)
    host_tok = _array_layout_cache_token(host)
    assert host_tok == ("py", weak_object_token(host))
    assert _array_layout_cache_token(host, queue) == host_tok

    # Dropping a host array and allocating a fresh one never reuses the token.
    del host
    gc.collect()
    host2 = np.arange(10, dtype=np.int32)
    assert _array_layout_cache_token(host2) != host_tok


def test_runtime_and_wranglers_import_cleanly_in_a_fresh_process():
    """``volumential._runtime`` and ``volumential.fmm`` import cleanly in any order."""
    for module in ("volumential._runtime", "volumential.fmm"):
        subprocess.run(
            [sys.executable, "-c", f"import {module}; import volumential.fmm"],
            check=True,
        )


def test_weak_cache_evicts_on_array_gc_preventing_aba_collision(ctx_factory):
    """Weak-tracked caches evict entries when device arrays die (no cl_mem ABA)."""
    import gc

    from volumential._runtime.device import (
        _array_layout_cache_token,
        _weak_cache_get,
        _weak_cache_put,
        _weak_set_add,
        _WeakCacheDict,
        _WeakCacheSet,
    )

    queue = cl.CommandQueue(ctx_factory())
    shared_buf = cl.Buffer(queue.context, cl.mem_flags.READ_WRITE, size=16)

    cache = _WeakCacheDict()
    val_set = _WeakCacheSet()

    ary1 = cla.Array(queue, (4,), np.int32, data=shared_buf)
    key1 = _array_layout_cache_token(ary1, queue)
    assert _weak_cache_put(cache, key1, "chunk0_plan", (ary1,)) is True
    assert _weak_set_add(val_set, key1, (ary1,)) is True
    assert _weak_cache_get(cache, key1) == (True, "chunk0_plan")
    assert key1 in val_set

    # Drop ary1; the underlying cl_mem handle is recycled into ary2 with the
    # exact same layout token (simulating allocator/tcache cl_mem pointer reuse).
    del ary1
    gc.collect()
    assert key1 not in cache
    assert key1 not in val_set

    ary2 = cla.Array(queue, (4,), np.int32, data=shared_buf)
    key2 = _array_layout_cache_token(ary2, queue)
    assert key2 == key1
    assert _weak_cache_get(cache, key2) == (False, None)
    assert key2 not in val_set


# vim: filetype=pyopencl:foldmethod=marker
