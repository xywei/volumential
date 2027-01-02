# SPDX-License-Identifier: MIT
"""Wrangler protocols, base interfaces, type aliases, and TimingRecorder."""

from __future__ import annotations

import contextlib
import importlib
import logging
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pytools.obj_array import new_1d as obj_array_1d


class _FallbackTimingRecorder:
    """Minimal fallback timing recorder when boxtree omits one."""

    def __init__(self) -> None: self._futures: list[tuple[str, Any]] = []
    def add(self, stage: str, future: Any) -> None:
        """Record *future* as the timing result of *stage*."""
        self._futures.append((stage, future))
    def summarize(self) -> dict[str, Any]:
        """Resolve recorded timing futures into a stage->seconds map."""
        return {
            s: f() if callable(f) else f for s, f in self._futures if f is not None
        }


TimingRecorder: Any = _FallbackTimingRecorder
if not TYPE_CHECKING:
    for _m in ("boxtree.timing", "boxtree.fmm"):
        with contextlib.suppress(ImportError):
            if (_r := getattr(importlib.import_module(_m), "TimingRecorder", None)):
                TimingRecorder = _r
                break

logger = logging.getLogger("volumential.fmm.driver")
type FMMArray = Any
type BoxIndexArray = Any
type StageResult = Any


@runtime_checkable
class ExtentAwareWranglerProtocol(Protocol):
    """Optional capability protocol for extent-aware close-list wranglers."""

    def eval_direct_p2p(self, *a: Any, **kw: Any) -> StageResult: """Close P2P."""


@runtime_checkable
class WranglerProtocol(Protocol):
    """Structural contract for volume FMM expansion wranglers."""

    dtype: Any
    def multipole_expansion_zeros(self) -> FMMArray: """Zero multipoles."""
    def local_expansion_zeros(self) -> FMMArray: """Zero locals."""
    def output_zeros(self) -> FMMArray: """Zero potentials."""
    def reorder_sources(self, s: FMMArray) -> FMMArray: """User->tree."""
    def reorder_potentials(self, p: FMMArray) -> FMMArray: """Tree->user."""
    def form_multipoles(self, *a: Any, **k: Any) -> StageResult: """P2M."""
    def coarsen_multipoles(self, *a: Any, **k: Any) -> StageResult: """M2M."""
    def eval_direct(self, *a: Any, **k: Any) -> StageResult: """List 1."""
    def multipole_to_local(self, *a: Any, **k: Any) -> StageResult: """M2L."""
    def eval_multipoles(self, *a: Any, **k: Any) -> StageResult: """M2P."""
    def form_locals(self, *a: Any, **k: Any) -> StageResult: """P2L."""
    def refine_locals(self, *a: Any, **k: Any) -> StageResult: """L2L."""
    def eval_locals(self, *a: Any, **k: Any) -> StageResult: """L2P."""
    def finalize_potentials(self, p: FMMArray) -> FMMArray: """Finalize."""


class ExpansionWranglerInterface:
    """Base interface and default driver hooks for volume FMM wranglers."""

    def multipole_expansion_zeros(self) -> FMMArray: """Zero multipoles."""
    def local_expansion_zeros(self) -> FMMArray: """Zero locals."""
    def output_zeros(self) -> FMMArray: """Zero potentials."""
    def reorder_sources(self, source_array: FMMArray) -> FMMArray: """User->tree."""
    def reorder_targets(self, target_array: FMMArray) -> FMMArray: """User->tree."""
    def reorder_potentials(self, potentials: FMMArray) -> FMMArray: """Tree->user."""
    def form_multipoles(
        self, level_start_source_box_nrs, source_boxes, src_weights
    ): """P2M."""
    def coarsen_multipoles(
        self, level_start_source_parent_box_nrs, source_parent_boxes, mpoles
    ): """M2M."""
    def eval_direct(
        self, target_boxes, neighbor_sources_starts, neighbor_sources_lists, *args
    ): """List 1."""
    def multipole_to_local(
        self, level_start_target_or_target_parent_box_nrs,
        target_or_target_parent_boxes, starts, lists, mpole_exps,
    ): """M2L."""
    def eval_multipoles(
        self, level_start_target_box_nrs, target_boxes, starts=None, lists=None,
        mpole_exps=None,
    ): """M2P."""
    def form_locals(
        self, level_start_target_or_target_parent_box_nrs,
        target_or_target_parent_boxes, starts, lists, src_weights,
    ): """P2L."""
    def refine_locals(
        self, level_start_target_or_target_parent_box_nrs,
        target_or_target_parent_boxes, local_exps,
    ): """L2L."""
    def eval_locals(
        self, level_start_target_box_nrs, target_boxes, local_exps
    ): """L2P."""
    def finalize_potentials(self, potentials: FMMArray) -> FMMArray: """Finalize."""
    def validate_source_fields(self, n_fields: int, *, list1_only: bool) -> None:
        """Validate source field count."""
    def prepare_driver_inputs(self, traversal, src_weights, src_func, queue):
        """Validate or transfer traversal and source arrays."""
        return traversal, src_weights, src_func, queue
    def can_auto_interpolate_targets(self) -> bool:
        """Return whether targets can interpolate from a source-only solve."""
        return False
    def build_source_only_context(self, traversal: Any, queue: Any):
        """Build a coincident source-node traversal and wrangler."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support source-only interpolation"
        )
    def wrap_direct_p2p_output(self, p2p_out: Any) -> FMMArray:
        """Normalize raw ``sumpy.P2P`` output to this backend's container."""
        return p2p_out[0] if len(p2p_out) == 1 else obj_array_1d(list(p2p_out))
    def fmm_pass_context(
        self, *, direct_evaluation: bool, list1_only: bool, n_fields: int,
        check_finite: bool, canonical_src_weights: bool = False,
    ) -> AbstractContextManager[None]:
        """Scope transient per-pass wrangler state."""
        return nullcontext()


class TreeIndependentDataForWranglerInterface:
    """Base interface for reusable tree-independent wrangler state."""

    def get_wrangler(self, *args: Any, **kwargs: Any) -> ExpansionWranglerInterface:
        """Create a queue-bound wrangler object."""
        raise NotImplementedError
