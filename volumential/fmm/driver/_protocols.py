# SPDX-License-Identifier: MIT
"""Wrangler protocols, base interfaces, type aliases, and TimingRecorder."""

from __future__ import annotations

import logging
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Protocol, runtime_checkable

from pytools.obj_array import new_1d as obj_array_1d


try:
    from boxtree.timing import TimingRecorder
except ImportError:
    try:
        from boxtree.fmm import TimingRecorder
    except ImportError:

        class TimingRecorder:
            """Minimal fallback timing recorder when boxtree omits one."""

            def __init__(self) -> None:
                self._futures: list[tuple[str, Any]] = []

            def add(self, stage: str, future: Any) -> None:
                """Record *future* as the timing result of *stage*."""
                self._futures.append((stage, future))

            def summarize(self) -> dict[str, Any]:
                """Resolve recorded timing futures into a stage->seconds map."""
                out: dict[str, Any] = {}
                for stage, fut in self._futures:
                    if fut is not None:
                        out[stage] = fut() if callable(fut) else fut
                return out


logger = logging.getLogger("volumential.fmm.driver")


#: Whatever array flavour a stage hands to the next one: a
#: :class:`pyopencl.array.Array`, a :class:`numpy.ndarray`, or an object array
#: holding one of those per output kernel.
type FMMArray = Any

#: A per-box or per-box-pair index array, in tree order.
type BoxIndexArray = Any

#: What one FMM stage hands back: the stage's array paired with a timing future
#: for the driver's profiling hooks, or ``None`` when the backend does not time
#: the stage.
type StageResult = Any


@runtime_checkable
class ExtentAwareWranglerProtocol(Protocol):
    """Optional capability protocol for extent-aware close-list wranglers."""

    def eval_direct_p2p(
        self,
        target_boxes: BoxIndexArray,
        neighbor_sources_starts: BoxIndexArray,
        neighbor_sources_lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """Evaluate direct point-to-point close interactions for *target_boxes*."""


@runtime_checkable
class WranglerProtocol(Protocol):
    """Structural contract for volume FMM expansion wranglers."""

    dtype: Any

    def multipole_expansion_zeros(self) -> FMMArray:
        """Construct zeroed multipole-expansion storage for all boxes."""

    def local_expansion_zeros(self) -> FMMArray:
        """Construct zeroed local-expansion storage for all boxes."""

    def output_zeros(self) -> FMMArray:
        """Construct zeroed potential storage for all target points."""

    def reorder_sources(self, source_array: FMMArray) -> FMMArray:
        """Return *source_array* reordered from user order to tree source order."""

    def reorder_potentials(self, potentials: FMMArray) -> FMMArray:
        """Return *potentials* reordered from tree target order to user order."""

    def form_multipoles(
        self,
        level_start_source_box_nrs: BoxIndexArray,
        source_boxes: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """Form multipole expansions in *source_boxes* from *src_weights*."""

    def coarsen_multipoles(
        self,
        level_start_source_parent_box_nrs: BoxIndexArray,
        source_parent_boxes: BoxIndexArray,
        mpoles: FMMArray,
    ) -> StageResult:
        """Translate child multipole expansions upward into parent boxes."""

    def eval_direct(
        self,
        target_boxes: BoxIndexArray,
        neighbor_sources_starts: BoxIndexArray,
        neighbor_sources_lists: BoxIndexArray,
        *args: Any,
    ) -> StageResult:
        """Evaluate near-field (List 1) interactions for *target_boxes*."""

    def multipole_to_local(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        mpole_exps: FMMArray,
    ) -> StageResult:
        """Translate List 2 multipole expansions into local expansions."""

    def eval_multipoles(self, *args: Any, **kwargs: Any) -> StageResult:
        """Evaluate List 3 multipole expansions directly at targets."""

    def form_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """Form List 4 local expansions from nearby bigger source boxes."""

    def refine_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """Translate parent local expansions downward to child boxes."""

    def eval_locals(
        self,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """Evaluate local expansions at targets in *target_boxes*."""

    def finalize_potentials(self, potentials: FMMArray) -> FMMArray:
        """Apply any global scaling factors to reordered *potentials*."""


class ExpansionWranglerInterface:
    """Base interface and default driver hooks for volume FMM wranglers.

    Mirrors :mod:`boxtree.fmm` so every concrete wrangler in
    :mod:`volumential.fmm` can be driven by :func:`drive_volume_fmm` without
    backend-specific type checks.
    """

    def multipole_expansion_zeros(self) -> FMMArray:
        """Construct arrays to store multipole expansions for all boxes."""
        return None

    def local_expansion_zeros(self) -> FMMArray:
        """Construct arrays to store local expansions for all boxes."""
        return None

    def output_zeros(self) -> FMMArray:
        """Construct arrays to store potential values for all target points."""
        return None

    def reorder_sources(self, source_array: FMMArray) -> FMMArray:
        """Return a copy of *source_array* in tree source order."""
        return None

    def reorder_targets(self, target_array: FMMArray) -> FMMArray:
        """Return a copy of *target_array* in tree target order."""
        return None

    def reorder_potentials(self, potentials: FMMArray) -> FMMArray:
        """Return a copy of *potentials* in user target order."""
        return None

    def form_multipoles(
        self,
        level_start_source_box_nrs: BoxIndexArray,
        source_boxes: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """Form multipole expansions in *source_boxes* due to *src_weights*."""
        return None

    def coarsen_multipoles(
        self,
        level_start_source_parent_box_nrs: BoxIndexArray,
        source_parent_boxes: BoxIndexArray,
        mpoles: FMMArray,
    ) -> StageResult:
        """Translate children's multipole expansions upward into parents."""
        return None

    def eval_direct(
        self,
        target_boxes: BoxIndexArray,
        neighbor_sources_starts: BoxIndexArray,
        neighbor_sources_lists: BoxIndexArray,
        *args: Any,
    ) -> StageResult:
        """Evaluate List 1 near-field interactions for *target_boxes*."""
        return None

    def multipole_to_local(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        mpole_exps: FMMArray,
    ) -> StageResult:
        """Translate List 2 multipole expansions into local expansions."""
        return None

    def eval_multipoles(
        self,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        starts: BoxIndexArray = None,
        lists: BoxIndexArray = None,
        mpole_exps: FMMArray = None,
    ) -> StageResult:
        """Evaluate List 3 multipole expansions at targets."""
        return None

    def form_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """Form List 4 local expansions from nearby bigger source boxes."""
        return None

    def refine_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """Translate parent local expansions downward to children."""
        return None

    def eval_locals(
        self,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """Evaluate local expansions at targets in *target_boxes*."""
        return None

    def finalize_potentials(self, potentials: FMMArray) -> FMMArray:
        """Postprocess reordered potentials with any global scaling factor."""
        return None

    # --- Optional driver hooks overridden by concrete backends ---

    def validate_source_fields(self, n_fields: int, *, list1_only: bool) -> None:
        """Validate whether *n_fields* source fields are supported."""

    def prepare_driver_inputs(
        self,
        traversal: Any,
        src_weights: FMMArray,
        src_func: FMMArray,
        queue: Any,
    ) -> tuple[Any, FMMArray, FMMArray, Any]:
        """Validate or transfer traversal and source arrays for this backend."""
        return traversal, src_weights, src_func, queue

    def can_auto_interpolate_targets(self) -> bool:
        """Return ``True`` if targets can interpolate from a source-only solve."""
        return False

    def build_source_only_context(
        self, traversal: Any, queue: Any
    ) -> tuple[Any, ExpansionWranglerInterface]:
        """Build a coincident source-node traversal and wrangler."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support automatic source-only "
            "target interpolation"
        )

    def wrap_direct_p2p_output(self, p2p_out: Any) -> FMMArray:
        """Normalize raw ``sumpy.P2P`` output to this backend's container."""
        if len(p2p_out) == 1:
            return p2p_out[0]
        return obj_array_1d(list(p2p_out))

    def fmm_pass_context(
        self,
        *,
        direct_evaluation: bool,
        list1_only: bool,
        n_fields: int,
        check_finite: bool,
        canonical_src_weights: bool = False,
    ) -> AbstractContextManager[None]:
        """Return a context manager scoping transient per-pass wrangler state."""
        return nullcontext()


class TreeIndependentDataForWranglerInterface:
    """Base interface for reusable tree-independent wrangler state.

    Holds generated code, expansion factories, and kernel lists that outlive
    any single :class:`pyopencl.CommandQueue`.
    """

    def get_wrangler(
        self, *args: Any, **kwargs: Any
    ) -> ExpansionWranglerInterface:
        """Create a queue-bound wrangler object."""
        raise NotImplementedError
