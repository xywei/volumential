# SPDX-License-Identifier: MIT
"""Shared helpers and constants for the sumpy-based ``fpnd`` wrangler."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import numpy as np

import pyopencl as cl
import pyopencl.array
from sumpy.fmm import SumpyExpansionWrangler

from volumential._runtime.device import to_host


logger = logging.getLogger("volumential.fmm.sumpy")
_SUMPY_BASE_RUN_OPENCL_FFT = SumpyExpansionWrangler.run_opencl_fft


def _clone_source_side_tree_as_targets(tree: Any, queue: cl.CommandQueue):
    """Clone *tree* into a coincident ``sources_are_targets=True`` tree."""
    required = (
        "user_source_ids",
        "sources",
        "box_source_starts",
        "box_source_counts_nonchild",
        "box_source_counts_cumul",
    )
    if any(getattr(tree, name, None) is None for name in required):
        return None
    usrc = to_host(queue, tree.user_source_ids)
    if usrc is None:
        return None
    inv = np.empty_like(usrc)
    inv[usrc] = np.arange(len(usrc), dtype=usrc.dtype)
    try:
        return replace(
            tree,
            sources_are_targets=True,
            targets=tree.sources,
            target_radii=tree.source_radii,
            sorted_target_ids=cl.array.to_device(
                queue, np.ascontiguousarray(inv)
            ),
            box_target_starts=tree.box_source_starts,
            box_target_counts_nonchild=tree.box_source_counts_nonchild,
            box_target_counts_cumul=tree.box_source_counts_cumul,
            box_target_bounding_box_min=(
                tree.box_source_bounding_box_min
                if getattr(tree, "box_source_bounding_box_min", None)
                is not None
                else getattr(tree, "box_target_bounding_box_min", None)
            ),
            box_target_bounding_box_max=(
                tree.box_source_bounding_box_max
                if getattr(tree, "box_source_bounding_box_max", None)
                is not None
                else getattr(tree, "box_target_bounding_box_max", None)
            ),
        )
    except TypeError:
        return None
