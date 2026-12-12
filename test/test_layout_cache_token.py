# SPDX-License-Identifier: MIT
"""The one array-layout cache token, shared by List 1 and the layout checks.

:func:`volumential.wranglers.box_layout._array_layout_cache_token` keys the
List 1 single-table level check (with the queue) and the box-layout validation
and List 4 caches (without it).  It used to be written twice, once per use.
"""

import subprocess
import sys

import numpy as np

import pyopencl as cl
import pyopencl.array as cla


def test_list1_and_box_layout_share_one_token_function():
    import volumential.expansion_wrangler_fpnd as legacy
    from volumential import list1
    from volumential.wranglers import box_layout

    assert list1._array_layout_cache_token is box_layout._array_layout_cache_token
    assert legacy._array_layout_cache_token is box_layout._array_layout_cache_token


def test_token_names_the_buffer_and_the_queue_only_when_given(ctx_factory):
    from volumential.wranglers.box_layout import _array_layout_cache_token

    queue = cl.CommandQueue(ctx_factory())
    ary = cla.to_device(queue, np.arange(10, dtype=np.int32))
    layout = (
        int(ary.base_data.int_ptr),
        int(ary.offset),
        int(ary.size),
        ary.dtype.str,
    )

    assert _array_layout_cache_token(ary) == ("cl", *layout)
    assert _array_layout_cache_token(ary, queue) == ("cl", id(queue), *layout)

    # Re-wrapping the same memory gives the same token; a view at an offset
    # does not.
    rewrapped = cla.Array(queue, ary.shape, ary.dtype, data=ary.base_data)
    assert _array_layout_cache_token(rewrapped) == _array_layout_cache_token(ary)
    assert _array_layout_cache_token(ary[2:]) != _array_layout_cache_token(ary)

    host = np.arange(10, dtype=np.int32)
    assert _array_layout_cache_token(host) == ("py", id(host))
    assert _array_layout_cache_token(host, queue) == ("py", id(host))


def test_list1_imports_cleanly_in_a_fresh_process():
    """``volumential.list1`` now imports from ``volumential.wranglers``."""
    for module in ("volumential.list1", "volumential.wranglers"):
        subprocess.run(
            [sys.executable, "-c", f"import {module}; import volumential.list1"],
            check=True,
        )


# vim: filetype=pyopencl:foldmethod=marker
