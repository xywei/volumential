# SPDX-License-Identifier: MIT
"""Volume FMM driver and wrangler protocol.

Defines the stage-by-stage contract (:class:`WranglerProtocol` and
:class:`ExpansionWranglerInterface`) implemented by concrete wranglers in
:mod:`volumential.fmm`, together with :func:`drive_volume_fmm` which executes
the two-pass FMM with table-driven List 1 near-field evaluation.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from functools import partial
import logging
import os
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias, runtime_checkable

import numpy as np
import pyopencl as cl
import pyopencl.array  # noqa: F401
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import to_host
from volumential._runtime.tensor_ops import contains_nonfinite

try:
    from boxtree.timing import TimingRecorder
except ImportError:
    try:
        from boxtree.fmm import TimingRecorder
    except ImportError:

        class TimingRecorder:
            """Minimal fallback timing recorder when boxtree does not expose one."""

            def __init__(self) -> None:
                self._futures: list[tuple[str, Any]] = []

            def add(self, stage: str, future: Any) -> None:
                """Record *future* as the timing result of *stage*."""
                self._futures.append((stage, future))

            def summarize(self) -> dict[str, Any]:
                """Resolve recorded timing futures into a ``stage -> seconds`` map."""
                out: dict[str, Any] = {}
                for stage, fut in self._futures:
                    if fut is not None:
                        out[stage] = fut() if callable(fut) else fut
                return out


from volumential.mesh.interpolation import interpolate_volume_potential

if TYPE_CHECKING:
    from volumential.fmm.fmmlib import FPNDFMMLibExpansionWrangler
    from volumential.fmm.near_field_selection import (
        DensityKind,
        NearFieldChoice,
        NearFieldOption,
    )
    from volumential.fmm.sumpy import FPNDSumpyExpansionWrangler

logger = logging.getLogger(__name__)
_COINCIDENT_TREE_WARNING_EMITTED = False


#: Whatever array flavour a stage hands to the next one: a
#: :class:`pyopencl.array.Array`, a :class:`numpy.ndarray`, or an object array
#: holding one of those per output kernel.
FMMArray: TypeAlias = Any

#: A per-box or per-box-pair index array, in tree order.
BoxIndexArray: TypeAlias = Any

#: What one FMM stage hands back: the stage's array paired with a timing future
#: for the driver's profiling hooks, or ``None`` when the backend does not time
#: the stage.
StageResult: TypeAlias = Any


@runtime_checkable
class ExtentAwareWranglerProtocol(Protocol):
    """Optional capability protocol for wranglers handling extent-aware close lists."""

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
        """Validate whether *n_fields* source fields are supported by this backend."""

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
        """Return ``True`` if non-coincident targets can be interpolated from a source-only solve."""
        return False

    def build_source_only_context(
        self, traversal: Any, queue: Any
    ) -> tuple[Any, ExpansionWranglerInterface]:
        """Build a coincident source-node traversal and wrangler for target interpolation."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support automatic source-only target interpolation"
        )

    def wrap_direct_p2p_output(self, p2p_out: Any) -> FMMArray:
        """Normalize raw ``sumpy.P2P`` output to match this backend's potential container."""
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

    def get_wrangler(self, *args: Any, **kwargs: Any) -> ExpansionWranglerInterface:
        """Create a queue-bound wrangler object."""
        raise NotImplementedError


def _env_flag_enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _cast_source_field_dtype(field: Any, dtype: Any) -> Any:
    target_dtype = np.dtype(dtype)
    if isinstance(field, np.ndarray):
        try:
            return field.astype(target_dtype, copy=False)
        except (TypeError, ValueError):
            return field
    field_dtype = getattr(field, "dtype", None)
    if field_dtype is not None:
        try:
            if np.dtype(field_dtype) == target_dtype:
                return field
        except (TypeError, ValueError):
            pass
    return (
        field.astype(target_dtype)
        if hasattr(field, "astype")
        else np.asarray(field, dtype=target_dtype)
    )


def _normalize_matrix_source_fields(
    values: Any, expected_length: int | None, field_name: str
) -> list[Any]:
    if expected_length is None:
        raise ValueError(
            f"{field_name} has ndim=2 but source length is unknown. "
            "Pass multiple source fields as an object array/list in (nfields,) form."
        )
    nrows, ncols = int(values.shape[0]), int(values.shape[1])
    if nrows == expected_length and ncols == expected_length:
        raise ValueError(
            f"{field_name} has ambiguous square shape {values.shape}; "
            "use an object array/list or an explicit (nfields, npoints) array."
        )
    if nrows == expected_length:
        if ncols == 1:
            return [values[:, 0]]
        raise ValueError(
            f"{field_name} has point-major shape {values.shape}. "
            "Use object-array/list input or transpose to (nfields, npoints)."
        )
    if ncols == expected_length:
        return [values[i] for i in range(nrows)]
    raise ValueError(
        f"{field_name} has shape {values.shape}, but one axis must match "
        f"the source count ({expected_length})."
    )


def _normalize_source_fields(
    values: Any,
    dtype: Any,
    *,
    expected_length: int | None = None,
    field_name: str = "source",
) -> np.ndarray:
    if isinstance(values, np.ndarray) and values.dtype == object:
        if values.ndim <= 1:
            fields = list(values.flat)
        elif values.ndim == 2:
            fields = _normalize_matrix_source_fields(
                values, expected_length, field_name
            )
        else:
            raise ValueError(f"{field_name} must be 1D or 2D, got ndim={values.ndim}")
    elif isinstance(values, (list, tuple)):
        arr = np.asarray(values)
        if arr.ndim == 1 and arr.dtype != object:
            fields = [arr]
        elif arr.ndim == 2 and arr.dtype != object and expected_length is not None:
            fields = _normalize_matrix_source_fields(arr, expected_length, field_name)
        else:
            fields = list(values)
    elif hasattr(values, "ndim") and values.ndim == 2:
        fields = _normalize_matrix_source_fields(values, expected_length, field_name)
    elif hasattr(values, "ndim") and values.ndim > 2:
        raise ValueError(f"{field_name} must be 1D or 2D, got ndim={values.ndim}")
    else:
        fields = [values]
    return obj_array_1d([_cast_source_field_dtype(f, dtype) for f in fields])


def _is_obj_array(values: Any) -> bool:
    return isinstance(values, np.ndarray) and values.dtype == object


def _as_obj_array(potentials: Any) -> np.ndarray:
    return potentials if _is_obj_array(potentials) else obj_array_1d([potentials])


def _consume_stage_zero(wrangler: Any) -> bool:
    if getattr(wrangler, "_last_stage_zero", False):
        wrangler._last_stage_zero = False
        return True
    return False


def _add_obj_arrays(
    lhs: Any,
    rhs: Any,
    *,
    inplace: bool = False,
    empty: Callable[..., np.ndarray] | None = None,
) -> Any:
    """Add two potentials, in the arrays of *lhs* if *inplace* and they are fit.

    A new host array for a sum comes from ``empty(name, shape, dtype)`` if given.
    """
    lhs_oa, rhs_oa = _as_obj_array(lhs), _as_obj_array(rhs)
    if len(lhs_oa) != len(rhs_oa):
        raise ValueError("incompatible potential vector lengths")
    added = []
    for left, right in zip(lhs_oa, rhs_oa, strict=True):
        if (
            inplace
            and isinstance(left, cl.array.Array)
            and isinstance(right, cl.array.Array)
            and left.dtype == np.result_type(left.dtype, right.dtype)
            and left.shape == right.shape
        ):
            acc = left
            acc += right
            added.append(acc)
        elif (
            inplace
            and isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.dtype == np.result_type(left.dtype, right.dtype)
            and left.shape == right.shape
        ):
            added.append(np.add(left, right, out=left))
        elif (
            empty is not None
            and isinstance(left, np.ndarray)
            and isinstance(right, np.ndarray)
            and left.shape == right.shape
        ):
            dtype = np.result_type(left.dtype, right.dtype)
            total = empty(f"potential {len(added)}", left.shape, dtype)
            added.append(np.add(left, right, out=total))
        else:
            added.append(left + right)
    if len(added) == 1 and not (_is_obj_array(lhs) or _is_obj_array(rhs)):
        return added[0]
    return obj_array_1d(added)


class _CombinedTimingFuture:
    """Sum multiple per-field timing futures into a single scalar wall-time future."""

    def __init__(self, futures: list[Any]) -> None:
        self.futures = list(futures)

    def __call__(self) -> float:
        total = 0.0
        for fut in self.futures:
            val = fut() if fut is not None else None
            total += float(val) if isinstance(val, (int, float)) else np.nan
        return total


def _contains_nonfinite(values: Any, queue: cl.CommandQueue | None = None) -> bool:
    for entry in _as_obj_array(values):
        if isinstance(entry, cl.array.Array):
            if entry.size and entry.dtype.kind in "fc":
                q = queue if queue is not None else entry.queue
                if q is not None:
                    if contains_nonfinite(q, entry):
                        return True
                elif not np.all(np.isfinite(entry.get())):
                    return True
        else:
            arr = entry.get() if hasattr(entry, "get") else entry
            if not np.all(np.isfinite(arr)):
                return True
    return False


def _build_inverse_user_permutation(
    user_ids: Any, nitems: int, *, offset: int = 0
) -> np.ndarray | None:
    user_ids = np.asarray(user_ids)
    if user_ids.ndim != 1 or len(user_ids) != nitems:
        return None
    local = user_ids - int(offset)
    if np.any(local < 0) or np.any(local >= nitems):
        return None
    inv = np.full(nitems, -1, dtype=np.int64)
    inv[local] = np.arange(nitems, dtype=np.int64)
    return None if np.any(inv < 0) else inv


def _axes_allclose(
    sources: Any,
    targets: Any,
    dim: int,
    queue: Any,
    src_perm: np.ndarray | None = None,
    tgt_perm: np.ndarray | None = None,
) -> bool:
    for ax in range(int(dim)):
        sc = to_host(queue, sources[ax])
        tc = to_host(queue, targets[ax])
        if src_perm is not None:
            sc = sc[src_perm]
        if tgt_perm is not None:
            tc = tc[tgt_perm]
        if sc.shape != tc.shape:
            return False
        cdtype = np.result_type(sc.dtype, tc.dtype)
        atol = (
            max(1e-12, 64 * float(np.finfo(cdtype).eps))
            if np.issubdtype(cdtype, np.floating)
            else 0.0
        )
        if not np.allclose(sc, tc, rtol=0.0, atol=atol):
            return False
    return True


def _looks_like_coincident_source_target_setup(tree: Any, queue: Any) -> bool:
    if tree is None or getattr(tree, "sources_are_targets", False):
        return False
    ns = getattr(tree, "nsources", None)
    nt = getattr(tree, "ntargets", None)
    sources = getattr(tree, "sources", None)
    targets = getattr(tree, "targets", None)
    dim = getattr(tree, "dimensions", None)
    if any(v is None for v in (ns, nt, sources, targets, dim)) or int(ns) != int(nt):
        return False

    raw_usrc = getattr(tree, "user_source_ids", None)
    raw_utgt = getattr(tree, "user_target_ids", None)
    usrc = None if raw_usrc is None else to_host(queue, raw_usrc)
    utgt = None if raw_utgt is None else to_host(queue, raw_utgt)
    if usrc is None or utgt is None:
        return _axes_allclose(sources, targets, dim, queue)
    usrc, utgt = np.asarray(usrc), np.asarray(utgt)
    if usrc.shape != utgt.shape:
        return False
    if np.array_equal(usrc, utgt):
        return _axes_allclose(sources, targets, dim, queue)

    src_inv = _build_inverse_user_permutation(usrc, int(ns), offset=0)
    tgt_inv = _build_inverse_user_permutation(utgt, int(nt), offset=int(np.min(utgt)))
    if src_inv is None or tgt_inv is None:
        return False
    return _axes_allclose(sources, targets, dim, queue, src_inv, tgt_inv)


def _maybe_guard_coincident_source_target_tree(
    tree: Any, queue: Any, cache: dict[int, bool] | None = None
) -> bool:
    global _COINCIDENT_TREE_WARNING_EMITTED
    looks = cache.get(id(tree)) if cache is not None else None
    if looks is None:
        looks = _looks_like_coincident_source_target_setup(tree, queue)
        if cache is not None:
            cache[id(tree)] = looks
    if not looks:
        return False

    message = (
        "tree.sources_are_targets is False, but source/target geometry appears "
        "coincident (matching counts with equivalent user-id mappings, including "
        "offset user_target_ids, or coordinate-only fallback when user_target_ids "
        "are unavailable). Build the tree with targets=None when evaluating on source nodes."
    )
    if _env_flag_enabled("VOLUMENTIAL_STRICT_SOURCE_TARGET_TREE"):
        raise ValueError(message)
    if not _COINCIDENT_TREE_WARNING_EMITTED:
        logger.warning(message)
        _COINCIDENT_TREE_WARNING_EMITTED = True
    return True


def _get_extent_close_lists(
    traversal: Any, extent_aware: bool
) -> list[tuple[str, Any, Any]]:
    lists: list[tuple[str, Any, Any]] = []
    for size in ("smaller", "bigger"):
        starts = getattr(traversal, f"from_sep_close_{size}_starts", None)
        if starts is None:
            continue
        if not extent_aware:
            raise ValueError(
                "traversal has extent-based close interactions; "
                "pass extent_aware=True to evaluate them directly"
            )
        lists.append((size, starts, getattr(traversal, f"from_sep_close_{size}_lists")))
    return lists


def _apply_extent_close_lists(
    traversal: Any,
    close_lists: list[tuple[str, Any, Any]],
    wrangler: Any,
    src_weights: Any,
    potentials: Any,
    recorder: TimingRecorder | None,
) -> Any:
    for size, starts, lists in close_lists:
        correction, fut = wrangler.eval_direct_p2p(
            traversal.target_boxes, starts, lists, src_weights
        )
        potentials = _add_obj_arrays(potentials, correction)
        if recorder is not None:
            recorder.add(f"close_p2p_{size}", fut)
    return potentials


def drive_volume_fmm(
    traversal: Any,
    expansion_wrangler: ExpansionWranglerInterface | WranglerProtocol,
    src_weights: Any,
    src_func: Any,
    direct_evaluation: bool = False,
    timing_data: dict[str, Any] | None = None,
    reorder_sources: bool = True,
    reorder_potentials: bool = True,
    *,
    extent_aware: bool = False,
    traversal_mode: Literal[
        "boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"
    ] = "boxtree",
    out_of_core: bool = False,
    ooc_config: Any = None,
    max_vram_bytes: int | None = None,
    memory_stats: dict[str, Any] | None = None,
    **kwargs: Any,
) -> FMMArray:
    """Evaluate a volume potential via the two-pass FMM plus table-driven List 1.

    :arg traversal: A :mod:`boxtree` FMM traversal, a
        :class:`~volumential.fmm.native_driver.NativeTraversalAdapter`, a
        :class:`~volumential.fmm.native_driver.NativeFMMPlan`, or a particle
        tree when ``traversal_mode != "boxtree"``.
    :arg expansion_wrangler: A :class:`WranglerProtocol` /
        :class:`ExpansionWranglerInterface` implementation.
    :arg src_weights: Source density multiplied by quadrature weights (far field).
    :arg src_func: Bare source density (near-field table contraction).
    :arg direct_evaluation: Bypass FMM and run a global direct P2P sum.
    :arg timing_data: Optional dict updated with per-stage wall-time summaries.
    :arg reorder_sources: Reorder inputs from user order to tree order.
    :arg reorder_potentials: Reorder outputs from tree order back to user order.
    :arg extent_aware: Evaluate separated extent-based close lists via P2P.
    :arg traversal_mode: Traversal strategy: ``"boxtree"`` (default,
        backwards-compatible), ``"auto"``, ``"implicit_morton"``,
        ``"dual_tree"``, or ``"explicit_csr"``. Any native mode dispatches to
        :func:`~volumential.fmm.native_driver.drive_native_fmm`.
    :arg out_of_core: Stream List 1 through Morton subtree halos via
        :func:`~volumential.fmm.native_driver.drive_native_fmm`.
    :arg ooc_config: Optional ``SubtreeStreamConfig`` for out-of-core streaming.
    :arg max_vram_bytes: Optional VRAM budget in bytes for native mode.
    :arg memory_stats: Optional dict populated with native VRAM accounting.
    """
    from volumential.fmm.native_driver import (
        NativeFMMPlan,
        NativeTraversalAdapter,
        drive_native_fmm,
        validate_traversal_mode,
    )

    validate_traversal_mode(traversal_mode, allow_boxtree=True)
    is_native_input = isinstance(traversal, (NativeFMMPlan, NativeTraversalAdapter))
    if not direct_evaluation and (
        traversal_mode != "boxtree" or is_native_input or out_of_core or ooc_config is not None
    ):
        if extent_aware:
            raise NotImplementedError(
                "extent_aware=True is currently only supported with "
                "traversal_mode='boxtree'"
            )
        eff_mode = (
            traversal.requested_mode
            if (traversal_mode == "boxtree" and is_native_input)
            else ("auto" if traversal_mode == "boxtree" else traversal_mode)
        )
        native_kw = dict(kwargs)
        native_kw.pop("auto_interpolate_targets", None)
        if "allow_list1_p2p_fallback" in native_kw:
            raise TypeError(
                "drive_volume_fmm no longer accepts allow_list1_p2p_fallback; "
                "non-finite list1 table results now raise an error"
            )
        return drive_native_fmm(
            traversal,
            expansion_wrangler,
            src_weights,
            src_func,
            traversal_mode=eff_mode,
            out_of_core=out_of_core,
            ooc_config=ooc_config,
            max_vram_bytes=max_vram_bytes,
            timing_data=timing_data,
            memory_stats=memory_stats,
            reorder_sources=reorder_sources,
            reorder_potentials=reorder_potentials,
            list1_only=bool(native_kw.pop("list1_only", False)),
            exclude_list1=bool(native_kw.pop("exclude_list1", False)),
            check_finite=bool(native_kw.pop("check_finite", False)),
            canonical_src_weights=bool(native_kw.pop("canonical_src_weights", False)),
            **native_kw,
        )

    wrangler: Any = expansion_wrangler
    assert isinstance(wrangler, (ExpansionWranglerInterface, WranglerProtocol))
    recorder = TimingRecorder() if timing_data is not None else None
    logger.info("start fmm")

    expected_src = None
    if hasattr(traversal, "tree"):
        expected_src = getattr(traversal.tree, "nsources", None)
        if expected_src is None:
            expected_src = getattr(traversal.tree, "ntargets", None)

    src_weights = _normalize_source_fields(
        src_weights,
        wrangler.dtype,
        expected_length=expected_src,
        field_name="src_weights",
    )
    src_func = _normalize_source_fields(
        src_func,
        wrangler.dtype,
        expected_length=expected_src,
        field_name="src_func",
    )
    ns = len(src_weights)
    if ns != len(src_func):
        raise ValueError("src_weights and src_func must have the same field count")

    inverse_potential = getattr(wrangler, "potential_kind", 1) == 2
    if inverse_potential and direct_evaluation:
        raise ValueError(
            "global point summation omits the fractional self and exterior terms; "
            "use the table-based fractional evaluation"
        )
    list1_only = bool(kwargs.get("list1_only", False))
    auto_interpolate_targets = bool(kwargs.pop("auto_interpolate_targets", True))
    if "allow_list1_p2p_fallback" in kwargs:
        raise TypeError(
            "drive_volume_fmm no longer accepts allow_list1_p2p_fallback; "
            "non-finite list1 table results now raise an error"
        )

    validate_fn = getattr(wrangler, "validate_source_fields", None)
    if validate_fn is not None:
        validate_fn(ns, list1_only=list1_only)

    queue = (
        src_func[0].queue
        if isinstance(src_func[0], cl.array.Array)
        else src_weights[0].queue
        if isinstance(src_weights[0], cl.array.Array)
        else getattr(wrangler, "queue", None)
    )
    prepare_fn = getattr(wrangler, "prepare_driver_inputs", None)
    if prepare_fn is not None:
        traversal, src_weights, src_func, queue = prepare_fn(
            traversal, src_weights, src_func, queue
        )

    close_lists = [] if list1_only else _get_extent_close_lists(traversal, extent_aware)
    if close_lists and not isinstance(wrangler, ExtentAwareWranglerProtocol):
        raise TypeError(
            f"{type(wrangler).__name__} does not implement eval_direct_p2p "
            "required for extent-aware close-list evaluation"
        )
    tree = getattr(traversal, "tree", None)
    guard_cache = getattr(wrangler, "_coincident_tree_guard_cache", None)
    if guard_cache is None:
        guard_cache = {}
        wrangler._coincident_tree_guard_cache = guard_cache
    if tree is not None and not getattr(tree, "sources_are_targets", False):
        _maybe_guard_coincident_source_target_tree(tree, queue, cache=guard_cache)

    can_interp_fn = getattr(wrangler, "can_auto_interpolate_targets", None)
    if (
        auto_interpolate_targets
        and can_interp_fn is not None
        and can_interp_fn()
        and not direct_evaluation
        and tree is not None
        and not getattr(tree, "sources_are_targets", False)
    ):
        if close_lists:
            raise ValueError(
                "source-only rebuilding would discard the extent-aware traversal; "
                "supply a table-compatible target layout and auto_interpolate_targets=False"
            )
        src_trav, src_wrangler = wrangler.build_source_only_context(traversal, queue)
        src_res = drive_volume_fmm(
            src_trav,
            src_wrangler,
            src_weights,
            src_func,
            direct_evaluation=False,
            timing_data=timing_data,
            reorder_sources=reorder_sources,
            reorder_potentials=False,
            auto_interpolate_targets=False,
            **kwargs,
        )
        interp = [
            interpolate_volume_potential(
                tree.targets,
                src_trav,
                src_wrangler,
                pot_i,
                potential_in_tree_order=True,
                use_mode_to_source_ids=True,
            )
            for pot_i in _as_obj_array(src_res)
        ]
        result = obj_array_1d(interp)
        if reorder_potentials:
            result = wrangler.reorder_potentials(result)
        return wrangler.finalize_potentials(result)

    if inverse_potential and tree is not None and not tree.sources_are_targets:
        raise ValueError(
            "fractional list 1 requires the target density on source nodes; "
            "use a source-node tree or Sumpy's automatic target interpolation"
        )

    if reorder_sources:
        for i in range(ns):
            src_weights[i] = wrangler.reorder_sources(src_weights[i])
            src_func[i] = wrangler.reorder_sources(src_func[i])

    check_finite = bool(kwargs.get("check_finite", False)) or _env_flag_enabled(
        "VOLUMENTIAL_CHECK_FINITE"
    )
    canonical_src_weights = bool(kwargs.get("canonical_src_weights", False))
    pass_ctx_fn = getattr(wrangler, "fmm_pass_context", None)
    pass_ctx = (
        pass_ctx_fn(
            direct_evaluation=direct_evaluation,
            list1_only=list1_only,
            n_fields=ns,
            check_finite=check_finite,
            canonical_src_weights=canonical_src_weights,
        )
        if pass_ctx_fn is not None
        else nullcontext()
    )

    has_timing_flag = hasattr(wrangler, "_driver_collect_timings")
    prev_collect_timings = (
        getattr(wrangler, "_driver_collect_timings", True)
        if has_timing_flag
        else True
    )
    if has_timing_flag:
        wrangler._driver_collect_timings = timing_data is not None

    try:
        with pass_ctx:
            if not direct_evaluation and not list1_only:
                mpole_exps, fut = wrangler.form_multipoles(
                    traversal.level_start_source_box_nrs,
                    traversal.source_boxes,
                    src_weights,
                )
                if recorder is not None:
                    recorder.add("form_multipoles", fut)
                mpole_exps, fut = wrangler.coarsen_multipoles(
                    traversal.level_start_source_parent_box_nrs,
                    traversal.source_parent_boxes,
                    mpole_exps,
                )
                if recorder is not None:
                    recorder.add("coarsen_multipoles", fut)

            if direct_evaluation:
                if ns > 1:
                    raise NotImplementedError(
                        "direct_evaluation=True with multiple source fields is not supported"
                    )
                tree_indep = getattr(wrangler, "tree_indep", None)
                if tree_indep is None or not hasattr(tree_indep, "target_kernels"):
                    raise NotImplementedError(
                        "direct_evaluation=True requires a wrangler with "
                        f"tree_indep.target_kernels (got {type(wrangler).__name__})"
                    )

                from sumpy import P2P
                from volumential._runtime.device import _resolve_queue, direct_self_map

                setup_actx = getattr(tree_indep, "_setup_actx", None)
                if setup_actx is not None:
                    p2p_actx = setup_actx
                    p2p_queue = getattr(setup_actx, "queue", None)
                    if p2p_queue is None:
                        p2p_queue = _resolve_queue(queue, traversal, tree_indep)
                else:
                    p2p_queue = _resolve_queue(queue, traversal, tree_indep)
                    if not isinstance(p2p_queue, cl.CommandQueue):
                        raise TypeError(
                            "direct_evaluation=True requires a pyopencl.CommandQueue "
                            f"or tree_indep._setup_actx (got {type(p2p_queue).__name__})"
                        )
                    from sumpy.array_context import PyOpenCLArrayContext

                    p2p_actx = PyOpenCLArrayContext(p2p_queue)

                self_extra = getattr(wrangler, "self_extra_kwargs", None) or {}
                t2s = (
                    direct_self_map(
                        traversal.tree,
                        self_extra,
                        p2p_queue,
                    )
                    if getattr(tree_indep, "exclude_self", False)
                    else None
                )
                if (
                    t2s is not None
                    and isinstance(p2p_queue, cl.CommandQueue)
                    and not isinstance(t2s, cl.array.Array)
                ):
                    t2s = cl.array.to_device(p2p_queue, np.ascontiguousarray(t2s))

                p2p = P2P(
                    tree_indep.target_kernels,
                    t2s is not None,
                    value_dtypes=[wrangler.dtype] * len(tree_indep.target_kernels),
                )
                p2p_kwargs: dict[str, Any] = {}
                for attr in ("source_extra_kwargs", "kernel_extra_kwargs"):
                    extra = getattr(wrangler, attr, None)
                    if extra is not None:
                        p2p_kwargs.update(extra)
                if t2s is not None:
                    p2p_kwargs["target_to_source"] = t2s

                p2p_targets = traversal.tree.targets
                p2p_sources = traversal.tree.sources
                p2p_weights = src_weights[0]
                if isinstance(p2p_queue, cl.CommandQueue):
                    if not isinstance(p2p_targets[0], cl.array.Array):
                        p2p_targets = obj_array_1d(
                            [
                                cl.array.to_device(p2p_queue, np.ascontiguousarray(ax))
                                for ax in p2p_targets
                            ]
                        )
                    if not isinstance(p2p_sources[0], cl.array.Array):
                        p2p_sources = obj_array_1d(
                            [
                                cl.array.to_device(p2p_queue, np.ascontiguousarray(ax))
                                for ax in p2p_sources
                            ]
                        )
                    if not isinstance(p2p_weights, cl.array.Array):
                        p2p_weights = cl.array.to_device(
                            p2p_queue, np.ascontiguousarray(p2p_weights)
                        )

                p2p_out = p2p(
                    p2p_actx,
                    p2p_targets,
                    p2p_sources,
                    (p2p_weights,),
                    **p2p_kwargs,
                )
                wrap_fn = getattr(wrangler, "wrap_direct_p2p_output", None)
                if wrap_fn is not None:
                    potentials = wrap_fn(p2p_out)
                else:
                    potentials = (
                        p2p_out[0] if len(p2p_out) == 1 else obj_array_1d(list(p2p_out))
                    )
                result = (
                    wrangler.reorder_potentials(potentials)
                    if reorder_potentials
                    else potentials
                )
                return wrangler.finalize_potentials(result)

            # List 1 near-field direct evaluation
            if kwargs.get("exclude_list1") and not list1_only:
                potentials = wrangler.output_zeros()
            else:
                futs = []
                potentials = None
                for idx_s, field in enumerate(src_func):
                    fpots, fut = wrangler.eval_direct(
                        traversal.target_boxes,
                        traversal.neighbor_source_boxes_starts,
                        traversal.neighbor_source_boxes_lists,
                        field,
                    )
                    if check_finite and _contains_nonfinite(fpots):
                        raise RuntimeError(
                            f"table-based list1 evaluation produced non-finite values for field {idx_s}; "
                            "check near-field table data integrity"
                        )
                    if recorder is not None:
                        futs.append(fut)
                    potentials = (
                        fpots if potentials is None else _add_obj_arrays(potentials, fpots)
                    )
                assert potentials is not None
                if recorder is not None:
                    recorder.add("eval_direct", _CombinedTimingFuture(futs))
            # src_func is never read after eval_direct; drop reordered copy promptly.
            src_func = None

            if list1_only:
                result = (
                    wrangler.reorder_potentials(potentials)
                    if reorder_potentials
                    else potentials
                )
                result = wrangler.finalize_potentials(result)
                if timing_data is not None and recorder is not None:
                    timing_data.update(recorder.summarize())
                logger.warning("only list 1 results are returned")
                return result

            # If List 4 and extent close lists are both empty on an FPND wrangler,
            # drop reordered src_weights before M2L to reduce peak device VRAM.
            bigger_lists = getattr(traversal, "from_sep_bigger_lists", None)
            if (
                getattr(wrangler, "_driver_skip_empty_stage_alloc", False)
                and bigger_lists is not None
                and len(bigger_lists) == 0
                and not close_lists
            ):
                src_weights = None

            # Far-field downward pass (Lists 2, 3, 4, L2L, L2P)
            local_exps, fut = wrangler.multipole_to_local(
                traversal.level_start_target_or_target_parent_box_nrs,
                traversal.target_or_target_parent_boxes,
                traversal.from_sep_siblings_starts,
                traversal.from_sep_siblings_lists,
                mpole_exps,
            )
            if recorder is not None:
                recorder.add("multipole_to_local", fut)

            mpole_res, fut = wrangler.eval_multipoles(
                traversal.target_boxes_sep_smaller_by_source_level,
                traversal.from_sep_smaller_by_level,
                mpole_exps,
            )
            del mpole_exps
            if recorder is not None:
                recorder.add("eval_multipoles", fut)
            if not _consume_stage_zero(wrangler):
                potentials = _add_obj_arrays(potentials, mpole_res, inplace=True)
            del mpole_res

            local_res, fut = wrangler.form_locals(
                traversal.level_start_target_or_target_parent_box_nrs,
                traversal.target_or_target_parent_boxes,
                traversal.from_sep_bigger_starts,
                traversal.from_sep_bigger_lists,
                src_weights,
            )
            if recorder is not None:
                recorder.add("form_locals", fut)
            if not _consume_stage_zero(wrangler):
                if (
                    isinstance(local_exps, cl.array.Array)
                    and isinstance(local_res, cl.array.Array)
                    and local_exps.dtype == np.result_type(local_exps.dtype, local_res.dtype)
                    and local_exps.shape == local_res.shape
                ):
                    local_exps += local_res
                else:
                    local_exps = local_exps + local_res
            del local_res

            potentials = _apply_extent_close_lists(
                traversal, close_lists, wrangler, src_weights, potentials, recorder
            )
            src_weights = None

            local_exps, fut = wrangler.refine_locals(
                traversal.level_start_target_or_target_parent_box_nrs,
                traversal.target_or_target_parent_boxes,
                local_exps,
            )
            if recorder is not None:
                recorder.add("refine_locals", fut)

            acc_inplace = (
                hasattr(wrangler, "_pde_accumulate_pot")
                and getattr(wrangler, "_pde_driver_pass_active", False)
            )
            if acc_inplace:
                wrangler._pde_accumulate_pot = potentials
            try:
                local_res, fut = wrangler.eval_locals(
                    traversal.level_start_target_box_nrs,
                    traversal.target_boxes,
                    local_exps,
                )
            finally:
                if acc_inplace:
                    wrangler._pde_accumulate_pot = None
            del local_exps
            if recorder is not None:
                recorder.add("eval_locals", fut)
            if local_res is not potentials:
                potentials = _add_obj_arrays(potentials, local_res, inplace=True)
            del local_res
    finally:
        if has_timing_flag:
            wrangler._driver_collect_timings = prev_collect_timings

    result = (
        wrangler.reorder_potentials(potentials) if reorder_potentials else potentials
    )
    if reorder_potentials:
        del potentials
    result = wrangler.finalize_potentials(result)
    if timing_data is not None and recorder is not None:
        timing_data.update(recorder.summarize())
    logger.info("fmm complete")
    return result


def _resolve_wrangler_near_field(
    near_field: Any,
    density: Any,
    pde_conforming: Any,
    *,
    kernel: Any,
    quad_order: int,
    precision: str | None,
    precision_tol: float | None,
    precision_policy: Any,
    queue: Any,
) -> tuple[Any, NearFieldChoice]:
    """Translate the option ``near_field`` to the argument ``pde_conforming``.

    With ``near_field="auto"`` and a resolved density the argument is returned
    as it is. The choice then describes what it leads to, and this does not raise.
    """
    from dataclasses import replace

    from volumential._runtime.precision import resolve_precision
    from volumential.fmm.near_field_selection import (
        refuse_near_field_method,
        select_near_field_method,
        validate_density_kind,
        validate_near_field,
    )
    from volumential.fmm.pde_conforming._orbit_fold import wants_orbit_fold
    from volumential.fmm.pde_conforming.config import (
        PDEConformingConfig,
        normalize_pde_conforming_config,
    )

    requested = validate_near_field(near_field)
    density = validate_density_kind(density)
    is_default = isinstance(pde_conforming, str) and pde_conforming == "auto"
    config = normalize_pde_conforming_config(pde_conforming)
    is_gpu = bool(
        getattr(getattr(queue, "device", None), "type", 0) & cl.device_type.GPU
    )
    use_c = config is not None and config.effective_backend == "loopty-c"
    # A precision option turns the default into a request for compressed tables.
    has_precision = any(
        opt is not None for opt in (precision, precision_tol, precision_policy)
    )
    if config is not None:
        # The rules of the caller, which merges these options.
        if precision is None:
            precision = config.precision
            if isinstance(pde_conforming, PDEConformingConfig):
                if precision_tol is not None and precision == "fp64":
                    precision = "auto"
            elif has_precision and not (
                isinstance(pde_conforming, Mapping) and "precision" in pde_conforming
            ):
                precision = "auto"
        if precision_tol is None:
            precision_tol = config.precision_tol
        if precision_policy is None:
            precision_policy = config.precision_policy
    is_fp16 = (
        resolve_precision(
            "fp64" if precision is None else precision,
            eps=(1e-5 if quad_order <= 4 else 1e-9)
            if precision_tol is None
            else float(precision_tol),
            policy=precision_policy,
        ).resolved
        == "fp16"
    )

    def choose(method: Any, density_kind: Any) -> NearFieldChoice:
        return select_near_field_method(
            kernel,
            dim=int(kernel.dim),
            quad_order=quad_order,
            target="gpu" if is_gpu and not use_c else "cpu",
            execution="c" if use_c else "opencl",
            dtype="fp16" if is_fp16 else "fp64",
            density=density_kind,
            solver="wrangler",
            near_field=method,
        )

    if requested == "auto" and density == "resolved":
        choice = choose("auto", density)
        if is_default and not has_precision:
            return pde_conforming, choice
        # The caller decided with the other arguments.
        given = "plain"
        if config is not None:
            folds = config.list1_fold is True or wants_orbit_fold(
                config,
                dim=int(kernel.dim),
                quad_order=quad_order,
                dtype=None,
                precision_mode="fp16" if is_fp16 else "fp64",
                pure_modes=True,
            )
            given = "folded_pde" if folds else "pde"
        if given not in choice.supported_methods:
            return pde_conforming, choice
        source = "a precision option" if is_default else "the argument pde_conforming"
        return pde_conforming, replace(
            choice,
            method=given,
            rationale=f"{given!r}: {source} asks for it.",
            alternatives=(),
        )

    choice = choose(requested, density)
    if choice.method == "plain":
        if not is_default and config is not None:
            raise ValueError(
                f"near_field={requested!r} with density={density!r} uses the plain "
                "tables, but pde_conforming asks for the compressed ones"
            )
        return False, choice
    if config is None:
        raise ValueError(
            f"near_field={requested!r} contradicts pde_conforming={pde_conforming!r}"
        )
    folded = choice.method == "folded_pde"
    if config.list1_fold != "auto" and config.list1_fold is not folded:
        raise ValueError(
            f"near_field={requested!r} contradicts "
            f"list1_fold={config.list1_fold} in pde_conforming"
        )
    if folded and config.orbit_resident_tables is False:
        raise refuse_near_field_method(
            "folded_pde",
            "it needs orbit-resident tables, and orbit_resident_tables=False was given",
            [name for name in choice.supported_methods if name != "folded_pde"],
        )
    if isinstance(pde_conforming, PDEConformingConfig):
        config = replace(pde_conforming, list1_fold=folded, allow_fallback=False)
        return config, choice
    # A mapping leaves the precision open, so that the caller merges the precision
    # options as it does without a named method.
    options = dict(pde_conforming) if isinstance(pde_conforming, Mapping) else {}
    return {**options, "list1_fold": folded, "allow_fallback": False}, choice


def make_volume_fmm_wrangler(
    queue: cl.CommandQueue,
    traversal: Any,
    target_kernels: Any,
    near_field_table: Any,
    quad_order: int,
    *,
    fmm_order: int | Literal["auto"] | None = None,
    fmm_level_to_order: Callable[..., int] | None = None,
    backend: Literal["sumpy", "fmmlib"] = "sumpy",
    dtype: Any = None,
    expansion_factory: Any = None,
    kernel_extra_kwargs: Mapping[str, Any] | None = None,
    source_extra_kwargs: Mapping[str, Any] | None = None,
    pde_conforming: Any = "auto",
    near_field: NearFieldOption = "auto",
    density: DensityKind = "resolved",
    precision: str | None = None,
    precision_tol: float | None = None,
    precision_policy: Any = None,
    list4_upsampling: float | Literal["auto"] | None = None,
    exclude_self: bool = True,
    traversal_mode: Literal[
        "boxtree", "auto", "implicit_morton", "dual_tree", "explicit_csr"
    ] = "boxtree",
    max_vram_bytes: int | None = None,
    n_rhs_hint: int = 1,
    **wrangler_kwargs: Any,
) -> FPNDSumpyExpansionWrangler | FPNDFMMLibExpansionWrangler:
    """Assemble a volume FMM expansion wrangler for the ``sumpy`` or ``fmmlib`` backend.

    Encapsulates expansion-factory lookup, level-to-order policy,
    tree-independent data setup, self-exclusion mapping, and wrangler
    construction into a single factory call.

    Parameters
    ----------
    queue:
        OpenCL command queue used by the wrangler.
    traversal:
        :mod:`boxtree` FMM traversal info (with ``traversal.tree``), a
        :class:`~volumential.fmm.native_driver.NativeTraversalAdapter`, a
        :class:`~volumential.fmm.native_driver.NativeFMMPlan`, or a particle
        tree when ``traversal_mode != "boxtree"``.
    target_kernels:
        Single ``sumpy.kernel.Kernel`` or sequence of target kernels sharing
        a common base kernel.
    near_field_table:
        Precomputed :class:`~volumential.tables.table.NearFieldInteractionTable`,
        list of per-level tables, or kernel-keyed dictionary thereof.
    quad_order:
        1D Gauss-Legendre quadrature order per box axis (``>= 1``).
    fmm_order:
        Optional constant multipole/local expansion order, or ``"auto"`` to
        calibrate via :func:`~volumential.fmm.pde_conforming.config.select_fmm_order`
        (mutually exclusive with *fmm_level_to_order*). When omitted and
        ``precision="auto"`` or *precision_tol* is supplied, automatically
        calibrates the far-field order from the target tolerance.
    fmm_level_to_order:
        Optional callable ``(kernel, kernel_args, tree, level) -> int``.
    backend:
        ``"sumpy"`` (default) or ``"fmmlib"``.
    dtype:
        Optional output/expansion dtype; inferred from *target_kernels* and
        *kernel_extra_kwargs* when omitted.
    expansion_factory:
        Optional :mod:`sumpy` expansion factory (defaults to
        ``sumpy.expansion.DefaultExpansionFactory()``).
    kernel_extra_kwargs:
        Optional mapping of kernel parameters (e.g. ``{"k": k}`` or
        ``{"mu": mu}``).
    source_extra_kwargs:
        Optional mapping of source-side kernel parameters.
    pde_conforming:
        PDE-conforming leaf acceleration setting (default ``"auto"``).
    near_field:
        Near-field method: ``"auto"`` (default), ``"folded_pde"``, ``"pde"`` or
        ``"plain"``, see :mod:`volumential.fmm.near_field_selection`. ``"auto"``
        leaves the decision to *pde_conforming* and to the checks of the engine.
        A named method is used as asked or raises
        :class:`~volumential.fmm.near_field_selection.NearFieldUnsupportedError`,
        some checks only in the first pass. It can be combined with a
        *pde_conforming* configuration, for example one that sets the backend.
        ``wrangler.near_field_report()`` says what is in use.
    density:
        ``"resolved"`` (default), or ``"any"`` for densities that the boxes do
        not resolve. ``"any"`` rules the PDE-conforming methods out.
    precision:
        Optional precision mode (``"auto"``, ``"fp64"``, ``"fp32"``, ``"fp16"``,
        ``"fp16_mixed"``, or ``"mixed"``). Propagated into *pde_conforming* and
        used to infer *dtype* when ``dtype is None``.
    precision_tol:
        Optional target accuracy tolerance for ``precision="auto"``. When
        specified without *precision*, selects ``precision="auto"``.
    precision_policy:
        Optional :class:`~volumential._runtime.precision.PrecisionPolicy`
        governing auto tolerance thresholds and dynamic-range fallback.
    list4_upsampling:
        Optional List 4 upsampling factor (``>= 1``, where ``1`` disables
        upsampling), or ``"auto"`` to select via
        :func:`~volumential.fmm.pde_conforming.config.select_list4_upsampling`
        from the active accuracy tolerance.
    exclude_self:
        Whether to exclude coincident self interactions in direct P2P
        (default ``True``).
    traversal_mode:
        Traversal strategy: ``"boxtree"`` (default, backwards-compatible),
        ``"auto"``, ``"implicit_morton"``, ``"dual_tree"``, or
        ``"explicit_csr"``. When set to a native mode (or when *traversal* is
        a :class:`~volumential.fmm.native_driver.NativeTraversalAdapter` /
        :class:`~volumential.fmm.native_driver.NativeFMMPlan`), builds a
        zero-``boxtree.traversal`` adapter and native translation classes.
    max_vram_bytes:
        Optional interaction-list VRAM budget in bytes for native mode.
    n_rhs_hint:
        Expected multi-RHS reuse count for ``traversal_mode="auto"``.
    **wrangler_kwargs:
        Additional keyword arguments forwarded to the tree-independent data
        container (``source_kernels``, ``use_rscale``, ``strength_usage``) or
        to the concrete wrangler constructor.

    Returns
    -------
    FPNDSumpyExpansionWrangler | FPNDFMMLibExpansionWrangler
        Configured expansion wrangler ready for :func:`drive_volume_fmm` or
        :func:`~volumential.fmm.native_driver.drive_native_fmm`.
    """
    from pytools import single_valued
    from sumpy.expansion import DefaultExpansionFactory
    from sumpy.kernel import Kernel

    from volumential.fmm.native_driver import (
        NativeFMMPlan,
        NativeTraversalAdapter,
        build_native_traversal,
        validate_traversal_mode,
    )

    validate_traversal_mode(traversal_mode, allow_boxtree=True)
    if isinstance(traversal, NativeFMMPlan):
        traversal = traversal.traversal
    if traversal_mode != "boxtree":
        if not isinstance(traversal, NativeTraversalAdapter) or (
            traversal.requested_mode != traversal_mode
        ):
            base_tree = getattr(traversal, "tree", traversal)
            traversal = build_native_traversal(
                base_tree,
                traversal_mode=traversal_mode,
                queue=queue,
                n_rhs_hint=n_rhs_hint,
                max_vram_bytes=max_vram_bytes,
            )
    if isinstance(traversal, NativeTraversalAdapter):
        if backend == "sumpy" and traversal.queue is None:
            traversal = traversal.to_device(queue)
        elif backend == "fmmlib" and traversal.queue is not None:
            traversal = traversal.get(queue)

    if backend not in ("sumpy", "fmmlib"):
        raise ValueError(
            f"Unknown FMM wrangler backend {backend!r}; "
            "expected 'sumpy' or 'fmmlib'"
        )
    if fmm_order is not None and fmm_level_to_order is not None:
        raise TypeError(
            "may not specify both fmm_order and fmm_level_to_order"
        )
    if quad_order < 1:
        raise ValueError(f"quad_order must be >= 1, got {quad_order}")

    if isinstance(target_kernels, Kernel):
        tknls = [target_kernels]
    else:
        tknls = list(target_kernels)
    if not tknls:
        raise ValueError("target_kernels must not be empty")

    try:
        fmm_kernel = single_valued(knl.get_base_kernel() for knl in tknls)
    except ValueError as exc:
        raise ValueError(
            "target_kernels must share a single base kernel"
        ) from exc

    kernel_kwargs = (
        dict(kernel_extra_kwargs) if kernel_extra_kwargs is not None else {}
    )
    source_kwargs = (
        dict(source_extra_kwargs) if source_extra_kwargs is not None else {}
    )

    pde_conforming, near_field_choice = _resolve_wrangler_near_field(
        near_field,
        density,
        pde_conforming,
        kernel=fmm_kernel,
        quad_order=int(quad_order),
        precision=precision,
        precision_tol=precision_tol,
        precision_policy=precision_policy,
        queue=queue,
    )

    # Merge explicit precision / precision_tol / precision_policy arguments into
    # pde_conforming configuration when enabled.
    from dataclasses import replace as _dc_replace

    from volumential._runtime.precision import (
        device_supports_fp16,
        resolve_precision,
    )
    from volumential.fmm.pde_conforming.config import (
        select_fmm_order,
        select_list4_upsampling,
    )

    if precision is not None or precision_tol is not None or precision_policy is not None:
        eff_req_prec = precision if precision is not None else "auto"
        # Validate eagerly before touching pde_conforming config
        resolve_precision(
            eff_req_prec,
            eps=float(precision_tol) if precision_tol is not None else None,
            has_fp16=device_supports_fp16(getattr(queue, "device", None)),
            policy=precision_policy,
        )
        if pde_conforming is True or pde_conforming == "auto":
            from volumential.fmm.pde_conforming.config import PDEConformingConfig

            pde_conforming = PDEConformingConfig(
                precision=eff_req_prec,
                precision_tol=precision_tol,
                precision_policy=precision_policy,
            )
        elif isinstance(pde_conforming, Mapping):
            merged = dict(pde_conforming)
            if precision is not None or "precision" not in merged:
                merged["precision"] = eff_req_prec
            if precision_tol is not None:
                merged["precision_tol"] = precision_tol
            if precision_policy is not None:
                merged["precision_policy"] = precision_policy
            pde_conforming = merged
        elif pde_conforming is not None and pde_conforming is not False:
            from volumential.fmm.pde_conforming.config import PDEConformingConfig

            if isinstance(pde_conforming, PDEConformingConfig):
                upd: dict[str, Any] = {}
                if precision is not None or (
                    precision_tol is not None and pde_conforming.precision == "fp64"
                ):
                    upd["precision"] = eff_req_prec
                if precision_tol is not None:
                    upd["precision_tol"] = precision_tol
                if precision_policy is not None:
                    upd["precision_policy"] = precision_policy
                if upd:
                    pde_conforming = _dc_replace(pde_conforming, **upd)

    is_complex_knl = any(
        getattr(knl, "is_complex_valued", False) for knl in tknls
    ) or any(
        isinstance(val, (complex, np.complexfloating))
        for val in kernel_kwargs.values()
    )

    eff_pde_prec = (
        pde_conforming.get("precision")
        if isinstance(pde_conforming, Mapping)
        else getattr(pde_conforming, "precision", None)
    )
    eff_pde_tol = (
        pde_conforming.get("precision_tol")
        if isinstance(pde_conforming, Mapping)
        else getattr(pde_conforming, "precision_tol", None)
    )
    eff_pde_pol = (
        pde_conforming.get("precision_policy")
        if isinstance(pde_conforming, Mapping)
        else getattr(pde_conforming, "precision_policy", None)
    )
    eff_pde_fmm_order = (
        pde_conforming.get("fmm_order")
        if isinstance(pde_conforming, Mapping)
        else getattr(pde_conforming, "fmm_order", None)
    )
    eff_pde_list4 = (
        pde_conforming.get("list4_upsampling")
        if isinstance(pde_conforming, Mapping)
        else getattr(pde_conforming, "list4_upsampling", None)
    )
    active_prec = eff_pde_prec if eff_pde_prec is not None else precision
    active_tol = eff_pde_tol if eff_pde_tol is not None else precision_tol
    active_pol = eff_pde_pol if eff_pde_pol is not None else precision_policy

    wrangler_prec_report = None
    if active_prec is not None:
        eff_eps = (
            float(active_tol)
            if active_tol is not None
            else (1e-5 if int(quad_order) <= 4 else 1e-9)
        )
        wrangler_prec_report = resolve_precision(
            active_prec,
            eps=eff_eps,
            has_fp16=device_supports_fp16(getattr(queue, "device", None)),
            is_complex=is_complex_knl,
            policy=active_pol,
        )

    # Resolve far-field expansion order (explicit int, callable, or tolerance-adaptive).
    tree_ref = getattr(traversal, "tree", None)
    dim_ref = int(
        getattr(fmm_kernel, "dim", getattr(tree_ref, "dimensions", 3))
    )
    root_ext_ref = getattr(tree_ref, "root_extent", None)
    req_fmm_order = fmm_order if fmm_order is not None else eff_pde_fmm_order
    auto_fmm_order_active = False
    resolved_const_order: int | None = None

    if fmm_level_to_order is not None:
        level_to_order = fmm_level_to_order
    else:
        if req_fmm_order == "auto" or (
            req_fmm_order is None
            and (
                precision == "auto"
                or precision_tol is not None
                or eff_pde_prec == "auto"
                or eff_pde_tol is not None
            )
        ):
            auto_fmm_order_active = True
            if active_tol is not None:
                order_tol = float(active_tol)
            elif wrangler_prec_report is not None:
                tier_tol_map = {
                    "fp16": 1e-2,
                    "fp32": 1e-5,
                    "mixed": 1e-5,
                    "fp64": 1e-5 if int(quad_order) <= 4 else 1e-9,
                }
                order_tol = tier_tol_map.get(
                    wrangler_prec_report.resolved,
                    1e-5 if int(quad_order) <= 4 else 1e-9,
                )
            else:
                order_tol = 1e-5 if int(quad_order) <= 4 else 1e-9
            box_ext_l2 = (
                0.25 * float(root_ext_ref) if root_ext_ref is not None else None
            )
            const_order = select_fmm_order(
                order_tol,
                dim_ref,
                tknls,
                kernel_extra_kwargs=kernel_kwargs,
                box_extent=box_ext_l2,
            )
        elif req_fmm_order is not None:
            if isinstance(req_fmm_order, str):
                raise ValueError(
                    f"unknown fmm_order={req_fmm_order!r}; expected 'auto', a positive int, or None"
                )
            if isinstance(req_fmm_order, bool) or not isinstance(
                req_fmm_order, (int, np.integer)
            ):
                raise TypeError(
                    f"fmm_order must be an int, 'auto', or None, got {type(req_fmm_order).__name__}"
                )
            const_order = int(req_fmm_order)
            if const_order < 1:
                raise ValueError(f"fmm_order must be >= 1, got {const_order}")
        else:
            const_order = min(16, max(10, 2 * int(quad_order) + 4))

        resolved_const_order = const_order

        def level_to_order(
            kernel: Any,
            kernel_args: Any,
            tree: Any,
            level: int,
            _order: int = const_order,
        ) -> int:
            return _order

    if dtype is None:
        use_fp32_wrangler = (
            backend == "sumpy"
            and wrangler_prec_report is not None
            and wrangler_prec_report.resolved in ("fp32", "fp16")
        )
        if use_fp32_wrangler:
            resolved_dtype = np.dtype(
                np.complex64 if is_complex_knl else np.float32
            )
        else:
            resolved_dtype = np.dtype(
                np.complex128 if is_complex_knl else np.float64
            )
    else:
        resolved_dtype = np.dtype(dtype)

    expn_factory = (
        DefaultExpansionFactory()
        if expansion_factory is None
        else expansion_factory
    )
    mpole_cls = expn_factory.get_multipole_expansion_class(fmm_kernel)
    local_cls = expn_factory.get_local_expansion_class(fmm_kernel)
    mpole_factory = partial(mpole_cls, fmm_kernel)
    local_factory = partial(local_cls, fmm_kernel)

    extra = dict(wrangler_kwargs)
    req_list4 = (
        list4_upsampling if list4_upsampling is not None else eff_pde_list4
    )
    if req_list4 == "auto" or (
        req_list4 is None
        and auto_fmm_order_active
        and active_tol is not None
    ):
        l4_tol = (
            float(active_tol)
            if active_tol is not None
            else (
                1e-2
                if (
                    wrangler_prec_report is not None
                    and wrangler_prec_report.resolved == "fp16"
                )
                else (
                    1e-5
                    if (
                        wrangler_prec_report is not None
                        and wrangler_prec_report.resolved in ("fp32", "mixed")
                    )
                    else 1e-9
                )
            )
        )
        extra["list4_upsampling"] = select_list4_upsampling(l4_tol, dim=dim_ref)
    elif req_list4 is not None:
        if isinstance(req_list4, str):
            raise ValueError(
                f"unknown list4_upsampling={req_list4!r}; expected 'auto', a float >= 1, or None"
            )
        extra["list4_upsampling"] = req_list4

    if backend == "sumpy":
        from volumential.fmm.sumpy import (
            FPNDSumpyExpansionWrangler,
            FPNDSumpyTreeIndependentDataForWrangler,
        )

        source_kernels = extra.pop("source_kernels", None)
        use_rscale = extra.pop("use_rscale", None)
        strength_usage = extra.pop("strength_usage", None)
        tree_indep = FPNDSumpyTreeIndependentDataForWrangler(
            queue.context,
            mpole_factory,
            local_factory,
            tknls,
            exclude_self=exclude_self,
            use_rscale=use_rscale,
            strength_usage=strength_usage,
            source_kernels=source_kernels,
            queue=queue,
        )
        self_extra = extra.pop("self_extra_kwargs", None)
        tree = getattr(traversal, "tree", None)
        if (
            self_extra is None
            and exclude_self
            and tree is not None
            and getattr(tree, "sources_are_targets", False)
        ):
            self_extra = {
                "target_to_source": np.arange(tree.ntargets, dtype=np.int32)
            }
        if (
            isinstance(traversal, NativeTraversalAdapter)
            and "translation_classes_data" not in extra
        ):
            extra["translation_classes_data"] = (
                traversal.build_translation_classes_data(queue=queue)
            )
        wrangler_sumpy = FPNDSumpyExpansionWrangler(
            tree_indep=tree_indep,
            queue=queue,
            traversal=traversal,
            dtype=resolved_dtype,
            fmm_level_to_order=level_to_order,
            near_field_table=near_field_table,
            quad_order=int(quad_order),
            source_extra_kwargs=source_kwargs,
            kernel_extra_kwargs=kernel_kwargs,
            self_extra_kwargs=self_extra,
            pde_conforming=pde_conforming,
            **extra,
        )
        if wrangler_prec_report is not None:
            wrangler_sumpy.precision_report = wrangler_prec_report
        if resolved_const_order is not None:
            wrangler_sumpy.selected_fmm_order = resolved_const_order
        wrangler_sumpy.near_field_choice = near_field_choice
        return wrangler_sumpy

    from volumential.fmm.fmmlib import (
        FPNDFMMLibExpansionWrangler,
        FPNDFMMLibTreeIndependentDataForWrangler,
    )

    tree_indep_fmmlib = FPNDFMMLibTreeIndependentDataForWrangler(
        queue.context,
        mpole_factory,
        local_factory,
        tknls,
        exclude_self=exclude_self,
    )
    wrangler_fmmlib = FPNDFMMLibExpansionWrangler(
        tree_indep=tree_indep_fmmlib,
        queue=queue,
        tree=traversal.tree,
        traversal=traversal,
        near_field_table=near_field_table,
        dtype=resolved_dtype,
        fmm_level_to_order=level_to_order,
        quad_order=int(quad_order),
        source_extra_kwargs=source_kwargs,
        kernel_extra_kwargs=kernel_kwargs,
        pde_conforming=pde_conforming,
        **extra,
    )
    if wrangler_prec_report is not None:
        wrangler_fmmlib.precision_report = wrangler_prec_report
    if resolved_const_order is not None:
        wrangler_fmmlib.selected_fmm_order = resolved_const_order
    wrangler_fmmlib.near_field_choice = near_field_choice
    return wrangler_fmmlib


__all__ = [
    "BoxIndexArray",
    "ExpansionWranglerInterface",
    "FMMArray",
    "StageResult",
    "TreeIndependentDataForWranglerInterface",
    "WranglerProtocol",
    "drive_volume_fmm",
    "make_volume_fmm_wrangler",
]
