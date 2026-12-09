__copyright__ = "Copyright (C) 2017 - 2018 Xiaoyu Wei"

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

__doc__ = r"""Drive the volume FMM and interpolate its output.

:func:`drive_volume_fmm` evaluates the volume potential over the internal box
mesh; :func:`interpolate_volume_potential` carries those values to an
arbitrary set of target points.  The interpolation is :math:`O(N \log N)`,
but it is almost always indistinguishable from :math:`O(N)` in practice, since
the geometry lookup takes a very small fraction of the total runtime.
"""

import logging
import os
import inspect
from dataclasses import replace
from functools import lru_cache

import numpy as np

import pyopencl as cl
import pyopencl.array  # noqa: F401
from pyopencl.tools import context_dependent_memoize
from pytools.obj_array import new_1d as obj_array_1d

try:
    from boxtree.timing import TimingRecorder
except ImportError:
    try:
        from boxtree.fmm import TimingRecorder
    except ImportError:

        class TimingRecorder:
            """Stand-in for boxtree's recorder, when boxtree has none.

            Reached only if neither ``boxtree.timing`` nor ``boxtree.fmm``
            exports a ``TimingRecorder``.  It collects the per-stage timing
            futures the volume FMM hands it and resolves them on demand,
            which is all this module asks of the real one.
            """

            def __init__(self):
                self._futures = []

            def add(self, stage, future):
                """Record *future* as the timing result of stage *stage*."""
                self._futures.append((stage, future))

            def summarize(self):
                """Resolve the recorded futures into a ``stage -> result`` map.

                A stage whose future is ``None`` is left out, and one that is
                already a value rather than a callable is taken as it stands.
                """
                summary = {}
                for stage, future in self._futures:
                    if future is None:
                        continue
                    try:
                        summary[stage] = future()
                    except TypeError:
                        summary[stage] = future
                return summary


from volumential.expansion_wrangler_fpnd import (
    FPNDFMMLibExpansionWrangler,
    FPNDSumpyExpansionWrangler,
)
from volumential.expansion_wrangler_interface import ExpansionWranglerInterface
from volumential.lagrange import barycentric_lagrange_weights
from volumential.phase_profile import phase as _fmm_phase


logger = logging.getLogger(__name__)
_COINCIDENT_TREE_WARNING_EMITTED = False


def _env_flag_enabled(name):
    return os.environ.get(name, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _ensure_interpolation_target_coverage(multiplicity, queue):
    if hasattr(multiplicity, "with_queue"):
        multiplicity_dev = multiplicity.with_queue(queue)
        if int(multiplicity_dev.size) == 0:
            return
        multiplicity_host = multiplicity_dev.get(queue)
    elif hasattr(multiplicity, "get"):
        multiplicity_host = multiplicity.get(queue)
    else:
        multiplicity_host = np.asarray(multiplicity)

    if multiplicity_host.size == 0:
        return

    missing_mask = multiplicity_host <= 0
    if np.any(missing_mask):
        n_missing = int(np.count_nonzero(missing_mask))
        raise ValueError(
            "interpolation did not cover all targets "
            f"({n_missing} targets missed by interpolation lookup)"
        )


def _compute_interpolation_lookup_tol(tree, tol=1e-12):
    coord_dtype = np.dtype(tree.coord_dtype)
    root_extent = float(abs(getattr(tree, "root_extent", 1.0)))
    if not np.isfinite(root_extent) or root_extent == 0.0:
        root_extent = 1.0

    tol = max(float(tol), 64.0 * np.finfo(coord_dtype).eps * root_extent)

    nlevels = int(getattr(tree, "nlevels", 1))
    leaf_diam_cap = 0.25 * root_extent / (1 << max(nlevels - 1, 0))
    if leaf_diam_cap > 0:
        tol = min(tol, leaf_diam_cap)

    return tol


def _cast_source_field_dtype(field, dtype):
    if isinstance(field, np.ndarray):
        if field.dtype == object:
            try:
                return field.astype(dtype, copy=False)
            except (TypeError, ValueError):
                return field
        return field.astype(dtype, copy=False)

    if hasattr(field, "astype"):
        return field.astype(dtype)

    return np.asarray(field, dtype=dtype)


def _normalize_matrix_source_fields(values, expected_length, field_name):
    if expected_length is None:
        raise ValueError(
            f"{field_name} has ndim=2 but source length is unknown. "
            "Pass multiple source fields as an object array/list in "
            "(nfields,) form."
        )

    nrows, ncols = (int(values.shape[0]), int(values.shape[1]))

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
    values, dtype, *, expected_length=None, field_name="source"
):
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
        array_values = np.asarray(values)

        if array_values.ndim == 1 and array_values.dtype != object:
            fields = [array_values]
        elif (
            array_values.ndim == 2
            and array_values.dtype != object
            and expected_length is not None
        ):
            fields = _normalize_matrix_source_fields(
                array_values, expected_length, field_name
            )
        else:
            fields = list(values)
    elif hasattr(values, "ndim") and values.ndim == 2:
        fields = _normalize_matrix_source_fields(values, expected_length, field_name)
    elif hasattr(values, "ndim") and values.ndim > 2:
        raise ValueError(f"{field_name} must be 1D or 2D, got ndim={values.ndim}")
    else:
        fields = [values]

    return obj_array_1d([_cast_source_field_dtype(field, dtype) for field in fields])


def _as_obj_array(potentials):
    if isinstance(potentials, np.ndarray) and potentials.dtype == object:
        return potentials

    return obj_array_1d([potentials])


def _is_obj_array(values):
    return isinstance(values, np.ndarray) and values.dtype == object


def _add_obj_arrays(lhs, rhs):
    lhs_is_obj = _is_obj_array(lhs)
    rhs_is_obj = _is_obj_array(rhs)

    lhs_oa = _as_obj_array(lhs)
    rhs_oa = _as_obj_array(rhs)

    if len(lhs_oa) != len(rhs_oa):
        raise ValueError("incompatible potential vector lengths")

    added = [lhs_i + rhs_i for lhs_i, rhs_i in zip(lhs_oa, rhs_oa, strict=True)]
    if len(added) == 1 and not (lhs_is_obj or rhs_is_obj):
        return added[0]

    return obj_array_1d(added)


def _coerce_obj_array_like(values, like, queue):
    like_is_obj = _is_obj_array(like)

    values_oa = _as_obj_array(values)
    like_oa = _as_obj_array(like)

    if len(values_oa) != len(like_oa):
        raise ValueError("incompatible potential vector lengths")

    coerced = []
    for value_i, like_i in zip(values_oa, like_oa, strict=True):
        if isinstance(like_i, cl.array.Array) and not isinstance(
            value_i, cl.array.Array
        ):
            if (
                isinstance(value_i, np.ndarray)
                and value_i.dtype == object
                and value_i.size
                and hasattr(value_i.flat[0], "get")
            ):
                host_value = np.asarray(
                    [entry.get(queue) for entry in value_i],
                    dtype=like_i.dtype,
                )
                coerced.append(cl.array.to_device(queue, host_value))
                continue

            coerced.append(
                cl.array.to_device(queue, np.asarray(value_i, dtype=like_i.dtype))
            )
        elif isinstance(value_i, cl.array.Array) and isinstance(like_i, np.ndarray):
            coerced.append(value_i.get(queue))
        else:
            coerced.append(value_i)

    if len(coerced) == 1 and not like_is_obj:
        return coerced[0]

    return obj_array_1d(coerced)


class _CombinedTimingFuture:
    def __init__(self, futures):
        self.futures = list(futures)

    def __call__(self):
        total = 0.0
        for future in self.futures:
            value = future() if future is not None else None
            total += float(value) if isinstance(value, (int, float)) else np.nan
        return total


def _debug_nan_status(label, ary):
    if not os.environ.get("VOLUMENTIAL_DEBUG_NAN"):
        return

    if isinstance(ary, np.ndarray):
        arr = ary
    else:
        arr = ary.get()

    logger.warning(
        "%s nan=%s inf=%s maxabs=%s",
        label,
        np.isnan(arr).any(),
        np.isinf(arr).any(),
        np.nanmax(np.abs(arr)) if arr.size else 0,
    )


def _debug_sample_values(label, ary, count=8):
    if not os.environ.get("VOLUMENTIAL_DEBUG_NAN"):
        return

    if isinstance(ary, np.ndarray):
        arr = ary
    else:
        arr = ary.get()

    logger.warning("%s sample=%s", label, arr[:count])


@context_dependent_memoize
def _nonfinite_reduction(context, dtype):
    from pyopencl.reduction import ReductionKernel
    from pyopencl.tools import VectorArg

    predicate = "!isfinite(values[i])"
    if dtype.kind == "c":
        predicate = "(!isfinite(values[i].real) || !isfinite(values[i].imag))"
    return ReductionKernel(
        context, np.int32, neutral="0", reduce_expr="a | b",
        map_expr=predicate, arguments=[VectorArg(dtype, "values", with_offset=True)],
    )


def _contains_nonfinite(values):
    for entry in _as_obj_array(values):
        if isinstance(entry, cl.array.Array):
            if entry.size and entry.dtype.kind in "fc":
                reduce = _nonfinite_reduction(entry.context, entry.dtype)
                if reduce(entry).get().item():
                    return True
        else:
            arr = entry.get() if hasattr(entry, "get") else entry
            if not np.all(np.isfinite(arr)):
                return True
    return False


def _to_host_array(ary, queue):
    if ary is None:
        return None
    if hasattr(ary, "with_queue"):
        return ary.with_queue(queue).get()
    if hasattr(ary, "get"):
        try:
            return ary.get(queue)
        except TypeError:
            return ary.get()
    return np.asarray(ary)


def _build_inverse_user_permutation(user_ids, nitems, *, offset=0):
    user_ids = np.asarray(user_ids)
    if user_ids.ndim != 1 or len(user_ids) != nitems:
        return None

    local_ids = user_ids - int(offset)
    if np.any(local_ids < 0) or np.any(local_ids >= nitems):
        return None

    inv = np.full(nitems, -1, dtype=np.int64)
    inv[local_ids] = np.arange(nitems, dtype=np.int64)
    if np.any(inv < 0):
        return None

    return inv


def _coords_match_same_tree_order(tree, queue, nsources, ntargets):
    if int(nsources) != int(ntargets):
        return False

    sources = getattr(tree, "sources", None)
    targets = getattr(tree, "targets", None)
    dimensions = getattr(tree, "dimensions", None)
    if sources is None or targets is None or dimensions is None:
        return False

    for iaxis in range(int(dimensions)):
        source_coords = np.asarray(_to_host_array(sources[iaxis], queue))
        target_coords = np.asarray(_to_host_array(targets[iaxis], queue))
        if source_coords.shape != target_coords.shape:
            return False

        coord_dtype = np.result_type(source_coords.dtype, target_coords.dtype)
        if np.issubdtype(coord_dtype, np.floating):
            atol = max(1e-12, 64 * float(np.finfo(coord_dtype).eps))
        else:
            atol = 0.0

        if not np.allclose(source_coords, target_coords, rtol=0.0, atol=atol):
            return False

    return True


def _looks_like_coincident_source_target_setup(tree, queue):
    if tree is None or getattr(tree, "sources_are_targets", False):
        return False

    nsources = getattr(tree, "nsources", None)
    ntargets = getattr(tree, "ntargets", None)
    if nsources is None or ntargets is None:
        return False

    if int(nsources) != int(ntargets):
        return False

    user_source_ids = _to_host_array(getattr(tree, "user_source_ids", None), queue)
    user_target_ids = _to_host_array(getattr(tree, "user_target_ids", None), queue)
    if user_source_ids is None or user_target_ids is None:
        return _coords_match_same_tree_order(tree, queue, nsources, ntargets)

    user_source_ids = np.asarray(user_source_ids)
    user_target_ids = np.asarray(user_target_ids)

    if user_source_ids.shape != user_target_ids.shape:
        return False

    if np.array_equal(user_source_ids, user_target_ids):
        return _coords_match_same_tree_order(tree, queue, nsources, ntargets)

    sources = getattr(tree, "sources", None)
    targets = getattr(tree, "targets", None)
    dimensions = getattr(tree, "dimensions", None)
    if sources is None or targets is None or dimensions is None:
        return False

    source_inv = _build_inverse_user_permutation(
        user_source_ids, int(nsources), offset=0
    )
    if source_inv is None:
        return False

    target_offset = int(np.min(user_target_ids))
    target_inv = _build_inverse_user_permutation(
        user_target_ids,
        int(ntargets),
        offset=target_offset,
    )
    if target_inv is None:
        return False

    for iaxis in range(int(dimensions)):
        source_coords = _to_host_array(sources[iaxis], queue)
        target_coords = _to_host_array(targets[iaxis], queue)

        source_sorted = np.asarray(source_coords)[source_inv]
        target_sorted = np.asarray(target_coords)[target_inv]
        if source_sorted.shape != target_sorted.shape:
            return False

        coord_dtype = np.result_type(source_sorted.dtype, target_sorted.dtype)
        if np.issubdtype(coord_dtype, np.floating):
            atol = max(1e-12, 64 * float(np.finfo(coord_dtype).eps))
        else:
            atol = 0.0

        if not np.allclose(source_sorted, target_sorted, rtol=0.0, atol=atol):
            return False

    return True


def _maybe_guard_coincident_source_target_tree(tree, queue, cache=None):
    global _COINCIDENT_TREE_WARNING_EMITTED

    cache_key = None
    if cache is not None:
        cache_key = id(tree)
        looks_like_coincident = cache.get(cache_key)
    else:
        looks_like_coincident = None

    if looks_like_coincident is None:
        looks_like_coincident = _looks_like_coincident_source_target_setup(tree, queue)
        if cache is not None:
            cache[cache_key] = looks_like_coincident

    if not looks_like_coincident:
        return False

    message = (
        "tree.sources_are_targets is False, but source/target geometry appears "
        "coincident (matching counts with equivalent user-id mappings, including "
        "offset user_target_ids, or coordinate-only fallback when user_target_ids "
        "are unavailable). This usually means the same physical points were passed "
        "as separate source/target arrays, which can add avoidable interpolation "
        "error. "
        "Build the tree with targets=None when evaluating on source nodes."
    )

    if _env_flag_enabled("VOLUMENTIAL_STRICT_SOURCE_TARGET_TREE"):
        raise ValueError(message)

    if not _COINCIDENT_TREE_WARNING_EMITTED:
        logger.warning(message)
        _COINCIDENT_TREE_WARNING_EMITTED = True

    return True


def _clone_source_side_tree_as_targets(tree, queue):
    required_attrs = (
        "user_source_ids",
        "sources",
        "box_source_starts",
        "box_source_counts_nonchild",
        "box_source_counts_cumul",
    )
    if any(getattr(tree, name, None) is None for name in required_attrs):
        return None

    user_source_ids_host = _to_host_array(tree.user_source_ids, queue)
    if user_source_ids_host is None:
        return None

    inv_user_to_tree = np.empty_like(user_source_ids_host)
    inv_user_to_tree[user_source_ids_host] = np.arange(
        len(user_source_ids_host), dtype=user_source_ids_host.dtype
    )
    sorted_target_ids = cl.array.to_device(
        queue,
        np.ascontiguousarray(inv_user_to_tree),
    )

    source_bbox_min = getattr(tree, "box_source_bounding_box_min", None)
    source_bbox_max = getattr(tree, "box_source_bounding_box_max", None)
    target_bbox_min = (
        source_bbox_min
        if source_bbox_min is not None
        else getattr(tree, "box_target_bounding_box_min", None)
    )
    target_bbox_max = (
        source_bbox_max
        if source_bbox_max is not None
        else getattr(tree, "box_target_bounding_box_max", None)
    )

    try:
        return replace(
            tree,
            sources_are_targets=True,
            targets=tree.sources,
            target_radii=tree.source_radii,
            sorted_target_ids=sorted_target_ids,
            box_target_starts=tree.box_source_starts,
            box_target_counts_nonchild=tree.box_source_counts_nonchild,
            box_target_counts_cumul=tree.box_source_counts_cumul,
            box_target_bounding_box_min=target_bbox_min,
            box_target_bounding_box_max=target_bbox_max,
        )
    except TypeError:
        return None


def _build_source_only_wrangler(traversal, wrangler, queue):
    from boxtree.array_context import (
        PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
    )
    from boxtree.traversal import FMMTraversalBuilder

    tree = traversal.tree

    source_only = getattr(wrangler, "_source_only_fmm_context", None)
    if source_only is not None:
        cached_queue, cached_tree_id, source_traversal, source_wrangler = source_only
        if cached_queue is queue and cached_tree_id == id(tree):
            return source_traversal, source_wrangler

    boxtree_actx = BoxtreePyOpenCLArrayContext(queue)

    source_tree = _clone_source_side_tree_as_targets(tree, queue)
    if source_tree is None:
        raise ValueError(
            "source-only solve requires cloning source-side tree metadata to "
            "a sources_are_targets tree; source-only TreeBuilder reconstruction "
            "is disabled because it produces incorrect near-field results"
        )

    trav_builder = FMMTraversalBuilder(boxtree_actx)
    source_traversal, _ = trav_builder(boxtree_actx, source_tree)

    if hasattr(wrangler, "level_orders"):
        level_orders = tuple(int(order) for order in wrangler.level_orders)

        def fmm_level_to_order(kernel, kernel_args, tree, lev):
            return level_orders[min(lev, len(level_orders) - 1)]

    else:

        def fmm_level_to_order(kernel, kernel_args, tree, lev):
            return 12

    self_extra_kwargs = getattr(wrangler, "self_extra_kwargs", None)
    if self_extra_kwargs is not None:
        self_extra_kwargs = dict(self_extra_kwargs)
        if "target_to_source" in self_extra_kwargs:
            n_targets = getattr(source_tree, "ntargets", None)
            if n_targets is None:
                targets = getattr(source_tree, "targets", None)
                if targets is not None:
                    n_targets = len(targets[0])

            if n_targets is None:
                target_to_source = self_extra_kwargs["target_to_source"]
                if hasattr(target_to_source, "size"):
                    n_targets = int(target_to_source.size)
                elif hasattr(target_to_source, "__len__"):
                    n_targets = len(target_to_source)
                elif hasattr(target_to_source, "get"):
                    n_targets = len(target_to_source.get(queue))

            if n_targets is None:
                raise ValueError(
                    "source-only tree is missing target count needed to rebuild "
                    "target_to_source mapping"
                )

            self_extra_kwargs["target_to_source"] = np.arange(
                int(n_targets), dtype=np.int32
            )

    source_wrangler_kwargs = dict(
        tree_indep=wrangler.tree_indep,
        queue=queue,
        traversal=source_traversal,
        near_field_table=wrangler.near_field_table,
        dtype=wrangler.dtype,
        fmm_level_to_order=fmm_level_to_order,
        quad_order=wrangler.quad_order,
        potential_kind=getattr(wrangler, "potential_kind", 1),
        source_extra_kwargs=getattr(wrangler, "source_extra_kwargs", None),
        kernel_extra_kwargs=getattr(wrangler, "kernel_extra_kwargs", None),
        self_extra_kwargs=self_extra_kwargs,
        list1_extra_kwargs=getattr(wrangler, "list1_extra_kwargs", None),
    )

    try:
        ctor_signature = inspect.signature(type(wrangler).__init__)
    except (TypeError, ValueError):
        ctor_signature = None

    accepts_varkw = False
    ctor_param_names = set()
    if ctor_signature is not None:
        for param_name, param in ctor_signature.parameters.items():
            if param_name == "self":
                continue
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                accepts_varkw = True
            else:
                ctor_param_names.add(param_name)

    for attr_name in (
        "translation_classes_data",
        "preprocessed_mpole_dtype",
        "helmholtz_split",
        "helmholtz_split_order",
        "helmholtz_split_smooth_quad_order",
        "helmholtz_split_term_tables",
        "helmholtz_split_order1_legacy_subtraction",
        "list4_upsampling",
        "list4_precompute",
    ):
        attr_value = getattr(wrangler, attr_name, None)
        if attr_value is None:
            continue
        if accepts_varkw or attr_name in ctor_param_names:
            source_wrangler_kwargs[attr_name] = attr_value

    source_wrangler = type(wrangler)(**source_wrangler_kwargs)

    wrangler._source_only_fmm_context = (
        queue,
        id(tree),
        source_traversal,
        source_wrangler,
    )
    return source_traversal, source_wrangler


# {{{ volume FMM driver


def _get_extent_close_lists(traversal, extent_aware):
    """Boxtree indexes both close-list CSR arrays by traversal.target_boxes."""
    lists = []
    for size in ("smaller", "bigger"):
        starts = getattr(traversal, f"from_sep_close_{size}_starts", None)
        if starts is None:
            continue
        if not extent_aware:
            raise ValueError(
                "traversal has extent-based close interactions; "
                "pass extent_aware=True to evaluate them directly")
        lists.append((size, starts, getattr(traversal, f"from_sep_close_{size}_lists")))
    return lists


def _apply_extent_close_lists(traversal, close_lists, wrangler, src_weights,
                              potentials, recorder):
    for size, starts, lists in close_lists:
        with _fmm_phase(f"close_p2p_{size}"):
            correction, future = wrangler.eval_direct_p2p(
                traversal.target_boxes, starts, lists, src_weights)
        potentials = _add_obj_arrays(potentials, correction)
        recorder.add(f"close_p2p_{size}", future)
    return potentials


def drive_volume_fmm(
    traversal,
    expansion_wrangler,
    src_weights,
    src_func,
    direct_evaluation=False,
    timing_data=None,
    reorder_sources=True,
    reorder_potentials=True,
    *,
    extent_aware=False,
    **kwargs,
):
    """
    Top-level driver routine for volume potential calculation
    via fast multiple method.

    This function, and the interface it utilizes, is adapted from boxtree/fmm.py

    The fast multipole method is a two-pass algorithm:

    1. During the fist (upward) pass, the multipole expansions for all boxes
    at all levels are formed from bottom up.

    2. In the second (downward) pass, the local expansions for all boxes
    at all levels at formed from top down.

    :arg traversal: A boxtree traversal info object.
    :arg expansion_wrangler: An object implementing the expansion
                    wrangler interface.
    :arg src_weights: Source 'density/weights/charges' time quad weights..
        Passed unmodified to *expansion_wrangler*.
    :arg src_func: Source 'density/weights/charges' function.
        Passed unmodified to *expansion_wrangler*.
    :arg reorder_sources: Whether sources are in user order (if True, sources
        are reordered into tree order before conducting FMM).
    :arg reorder_potentials: Whether potentials should be in user order (if True,
        potentials are reordered into user order before return).

    :arg extent_aware: Apply the separated close lists of an extent-aware
        boxtree traversal with quadrature-weighted direct particle sums.

    Returns the potentials computed by *expansion_wrangler*.

    Each stage below runs inside a :func:`volumential.phase_profile.phase`
    block, so a caller that activates a
    :class:`volumential.phase_profile.PhaseProfile` gets per-phase wall
    seconds for the solve.  The blocks are inert (one truthiness check)
    when no profile is active, and a profiled solve synchronizes the
    command queue at every phase boundary, so profiled totals must not be
    quoted as unprofiled solve times.
    """
    wrangler = expansion_wrangler
    assert issubclass(type(wrangler), ExpansionWranglerInterface)

    recorder = TimingRecorder()
    logger.info("start fmm")

    dtype = wrangler.dtype
    expected_source_count = None
    if hasattr(traversal, "tree"):
        expected_source_count = getattr(traversal.tree, "nsources", None)
        if expected_source_count is None:
            expected_source_count = getattr(traversal.tree, "ntargets", None)

    src_weights = _normalize_source_fields(
        src_weights,
        dtype,
        expected_length=expected_source_count,
        field_name="src_weights",
    )
    src_func = _normalize_source_fields(
        src_func,
        dtype,
        expected_length=expected_source_count,
        field_name="src_func",
    )

    ns = len(src_weights)
    if ns != len(src_func):
        raise ValueError("src_weights and src_func must have the same field count")

    inverse_potential = getattr(wrangler, "potential_kind", 1) == 2
    if inverse_potential and direct_evaluation:
        raise ValueError(
            "global point summation omits the fractional self and exterior terms; "
            "use the table-based fractional evaluation")
    list1_only = bool(kwargs.get("list1_only", False))
    auto_interpolate_targets = bool(kwargs.pop("auto_interpolate_targets", True))

    if "allow_list1_p2p_fallback" in kwargs:
        raise TypeError(
            "drive_volume_fmm no longer accepts allow_list1_p2p_fallback; "
            "non-finite list1 table results now raise an error"
        )

    if ns > 1 and isinstance(expansion_wrangler, FPNDFMMLibExpansionWrangler):
        raise NotImplementedError(
            "multiple source fields are not supported with FMMLib wranglers"
        )

    if (
        ns > 1
        and isinstance(expansion_wrangler, FPNDSumpyExpansionWrangler)
        and not list1_only
    ):
        raise NotImplementedError(
            "multiple source fields are currently supported only with "
            "list1_only=True for Sumpy wranglers"
        )

    queue = None
    if isinstance(src_func[0], cl.array.Array):
        queue = src_func[0].queue
    elif isinstance(src_weights[0], cl.array.Array):
        queue = src_weights[0].queue
    elif hasattr(wrangler, "queue"):
        queue = wrangler.queue

    if isinstance(expansion_wrangler, FPNDSumpyExpansionWrangler):
        assert all(isinstance(sw, cl.array.Array) for sw in src_weights)
        assert all(isinstance(sf, cl.array.Array) for sf in src_func)

    elif isinstance(expansion_wrangler, FPNDFMMLibExpansionWrangler):
        if queue is None:
            raise TypeError("unable to infer command queue for FMMLib wrangler")

        if hasattr(traversal, "get"):
            traversal = traversal.get(queue)
        else:
            from boxtree.array_context import (
                PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
            )

            traversal = BoxtreePyOpenCLArrayContext(queue).to_numpy(traversal)

        if isinstance(src_weights[0], cl.array.Array):
            src_weights = obj_array_1d([sw.get(queue) for sw in src_weights])
        if isinstance(src_func[0], cl.array.Array):
            src_func = obj_array_1d([sf.get(queue) for sf in src_func])

    close_lists = [] if list1_only else _get_extent_close_lists(traversal, extent_aware)
    tree = getattr(traversal, "tree", None)
    coincident_tree_guard_cache = getattr(
        wrangler, "_coincident_tree_guard_cache", None
    )
    if coincident_tree_guard_cache is None:
        coincident_tree_guard_cache = {}
        wrangler._coincident_tree_guard_cache = coincident_tree_guard_cache

    if tree is not None and not getattr(tree, "sources_are_targets", False):
        _maybe_guard_coincident_source_target_tree(
            tree,
            queue,
            cache=coincident_tree_guard_cache,
        )

    if (
        auto_interpolate_targets
        and isinstance(expansion_wrangler, FPNDSumpyExpansionWrangler)
        and not direct_evaluation
        and tree is not None
        and not getattr(tree, "sources_are_targets", False)
    ):
        logger.info(
            "non-coincident source/target tree detected; "
            "solving on source modes and interpolating to requested targets"
        )

        if close_lists:
            raise ValueError(
                "source-only rebuilding would discard the extent-aware traversal; "
                "supply a table-compatible target layout and auto_interpolate_targets=False"
            )
        source_traversal, source_wrangler = _build_source_only_wrangler(
            traversal, wrangler, queue
        )

        source_result = drive_volume_fmm(
            source_traversal,
            source_wrangler,
            src_weights,
            src_func,
            direct_evaluation=direct_evaluation,
            timing_data=timing_data,
            reorder_sources=reorder_sources,
            reorder_potentials=False,
            auto_interpolate_targets=False,
            **kwargs,
        )

        source_result_oa = _as_obj_array(source_result)
        interpolated = []
        for source_result_i in source_result_oa:
            interpolated_i = interpolate_volume_potential(
                tree.targets,
                source_traversal,
                source_wrangler,
                source_result_i,
                potential_in_tree_order=True,
                use_mode_to_source_ids=True,
            )
            interpolated.append(interpolated_i)

        if len(interpolated) == 1:
            result = obj_array_1d([interpolated[0]])
        else:
            result = obj_array_1d(interpolated)

        if reorder_potentials:
            logger.debug("reorder interpolated potentials")
            result = wrangler.reorder_potentials(result)

        logger.debug("finalize interpolated potentials")
        return wrangler.finalize_potentials(result)

    if inverse_potential and tree is not None and not tree.sources_are_targets:
        raise ValueError(
            "fractional list 1 requires the target density on source nodes; "
            "use a source-node tree or Sumpy's automatic target interpolation")

    if reorder_sources:
        logger.debug("reorder source weights")
        for idx_s in range(ns):
            src_weights[idx_s] = wrangler.reorder_sources(src_weights[idx_s])
            src_func[idx_s] = wrangler.reorder_sources(src_func[idx_s])

    # {{{ Construct local multipoles

    if not direct_evaluation and not list1_only:
        logger.debug("construct local multipoles")
        with _fmm_phase("far_form_multipoles"):
            mpole_exps, timing_future = wrangler.form_multipoles(
                traversal.level_start_source_box_nrs,
                traversal.source_boxes,
                src_weights,
            )
        recorder.add("form_multipoles", timing_future)

        # }}}

        # {{{ Propagate multipoles upward

        logger.debug("propagate multipoles upward")
        with _fmm_phase("far_coarsen_multipoles"):
            mpole_exps, timing_future = wrangler.coarsen_multipoles(
                traversal.level_start_source_parent_box_nrs,
                traversal.source_parent_boxes,
                mpole_exps,
            )
        recorder.add("coarsen_multipoles", timing_future)

    # mpole_exps is called Phi in [1]

    # }}}

    # {{{ (Optional) direct evaluation of everything and return
    if direct_evaluation:
        if ns > 1:
            raise NotImplementedError(
                "direct_evaluation=True with multiple source fields is not supported"
            )

        from sumpy import P2P

        from volumential.wranglers.device_arrays import direct_self_map

        target_to_source = None
        if wrangler.tree_indep.exclude_self:
            target_to_source = direct_self_map(
                traversal.tree, wrangler.self_extra_kwargs, wrangler.tree_indep._setup_actx.queue)
        p2p = P2P(
            wrangler.tree_indep.target_kernels,
            target_to_source is not None,
            value_dtypes=(
                [wrangler.dtype] * len(wrangler.tree_indep.target_kernels)
            ),
        )

        p2p_extra_kwargs = {}
        source_extra_kwargs = getattr(wrangler, "source_extra_kwargs", None)
        if source_extra_kwargs is not None:
            p2p_extra_kwargs.update(source_extra_kwargs)

        kernel_extra_kwargs = getattr(wrangler, "kernel_extra_kwargs", None)
        if kernel_extra_kwargs is not None:
            p2p_extra_kwargs.update(kernel_extra_kwargs)

        (sw,) = src_weights
        p2p_kwargs = dict(p2p_extra_kwargs)
        if target_to_source is not None:
            p2p_kwargs["target_to_source"] = target_to_source

        p2p_outputs = p2p(
            wrangler.tree_indep._setup_actx,
            traversal.tree.targets,
            traversal.tree.sources,
            (sw,),
            **p2p_kwargs,
        )

        if len(p2p_outputs) == 1:
            (ref_pot,) = p2p_outputs
            if isinstance(wrangler, FPNDSumpyExpansionWrangler):
                potentials = obj_array_1d([ref_pot])
            else:
                potentials = ref_pot
        else:
            potentials = obj_array_1d(list(p2p_outputs))
        _debug_nan_status("global_p2p", potentials)

        # The global particle sum already includes every close-list pair.

        result = potentials
        if reorder_potentials:
            logger.debug("reorder potentials")
            result = wrangler.reorder_potentials(result)

        logger.debug("finalize potentials")
        result = wrangler.finalize_potentials(result)

        logger.info("direct p2p complete")

        return result

    # }}} End Stage

    # {{{ Direct evaluation from neighbor source boxes ("list 1")

    logger.debug("direct evaluation from neighbor source boxes ('list 1')")
    # look up in the prebuilt table
    # this step also constructs the output array
    if kwargs.get("exclude_list1") and not list1_only:
        potentials = wrangler.output_zeros()
    else:
        direct_timing_futures = []
        potentials = None
        for idx_s, field in enumerate(src_func):
            with _fmm_phase("nearfield_table_apply"):
                field_potentials, timing_future = wrangler.eval_direct(
                    traversal.target_boxes,
                    traversal.neighbor_source_boxes_starts,
                    traversal.neighbor_source_boxes_lists,
                    field,
                )

            if _contains_nonfinite(field_potentials):
                raise RuntimeError(
                    "table-based list1 evaluation produced non-finite values for "
                    f"field {idx_s}; check near-field table data integrity"
                )

            direct_timing_futures.append(timing_future)

            if (
                hasattr(wrangler, "helmholtz_split")
                and getattr(wrangler, "helmholtz_split")
                and hasattr(wrangler, "eval_direct_helmholtz_split_correction")
            ):
                with _fmm_phase("split_correction"):
                    correction, correction_timing_future = (
                        wrangler.eval_direct_helmholtz_split_correction(
                            traversal.target_boxes,
                            traversal.neighbor_source_boxes_starts,
                            traversal.neighbor_source_boxes_lists,
                            src_weights[idx_s],
                            src_func=field,
                        )
                    )
                if correction_timing_future is not None:
                    direct_timing_futures.append(correction_timing_future)
                correction = _coerce_obj_array_like(correction, field_potentials, queue)
                if _contains_nonfinite(correction):
                    raise RuntimeError(
                        "Helmholtz split list1 correction produced non-finite values "
                        f"for field {idx_s}"
                    )
                field_potentials = _add_obj_arrays(field_potentials, correction)
                if _contains_nonfinite(field_potentials):
                    raise RuntimeError(
                        "combined list1 potential produced non-finite values after "
                        f"Helmholtz split correction for field {idx_s}"
                    )

            if potentials is None:
                potentials = field_potentials
            else:
                potentials = _add_obj_arrays(potentials, field_potentials)

        assert potentials is not None
        timing_future = _CombinedTimingFuture(direct_timing_futures)
        recorder.add("eval_direct", timing_future)
        _debug_nan_status("fmm_l1_potentials", _as_obj_array(potentials)[0])

    # Return list 1 only, for debugging
    # 'list1_only' takes precedence over 'exclude_list1'
    if list1_only:
        result = potentials
        if reorder_potentials:
            logger.debug("reorder potentials")
            result = wrangler.reorder_potentials(potentials)

        logger.debug("finalize potentials")
        result = wrangler.finalize_potentials(result)

        if timing_data is not None:
            timing_data.update(recorder.summarize())

        logger.info("fmm complete with list 1 only")
        logger.info("fmm complete")
        logger.warning("only list 1 results are returned")

        return result

    # these potentials are called alpha in [1]

    # }}}

    # {{{ Translate separated siblings' ("list 2") mpoles to local

    logger.debug("translate separated siblings' ('list 2') mpoles to local")
    with _fmm_phase("far_multipole_to_local"):
        local_exps, timing_future = wrangler.multipole_to_local(
            traversal.level_start_target_or_target_parent_box_nrs,
            traversal.target_or_target_parent_boxes,
            traversal.from_sep_siblings_starts,
            traversal.from_sep_siblings_lists,
            mpole_exps,
        )
    _debug_nan_status("local_exps_after_m2l", local_exps[0])
    recorder.add("multipole_to_local", timing_future)

    # local_exps represents both Gamma and Delta in [1]

    # }}}

    # {{{ Evaluate sep. smaller mpoles ("list 3") at particles

    logger.debug("evaluate sep. smaller mpoles at particles ('list 3 far')")

    # (the point of aiming this stage at particles is specifically to keep its
    # contribution *out* of the downward-propagating local expansions)

    with _fmm_phase("far_eval_multipoles"):
        mpole_result, timing_future = wrangler.eval_multipoles(
            traversal.target_boxes_sep_smaller_by_source_level,
            traversal.from_sep_smaller_by_level,
            mpole_exps,
        )
    _debug_nan_status("mpole_result", mpole_result[0])
    recorder.add("eval_multipoles", timing_future)

    potentials = _add_obj_arrays(potentials, mpole_result)
    _debug_nan_status("potentials_after_mpole_eval", _as_obj_array(potentials)[0])

    # these potentials are called beta in [1]

    # }}}

    # {{{ Form locals for separated bigger source boxes ("list 4")

    logger.debug("form locals for separated bigger source boxes ('list 4 far')")

    with _fmm_phase("far_form_locals"):
        local_result, timing_future = wrangler.form_locals(
            traversal.level_start_target_or_target_parent_box_nrs,
            traversal.target_or_target_parent_boxes,
            traversal.from_sep_bigger_starts,
            traversal.from_sep_bigger_lists,
            src_weights,
        )
    _debug_nan_status("local_result", local_result[0])

    recorder.add("form_locals", timing_future)

    local_exps = local_exps + local_result

    potentials = _apply_extent_close_lists(
        traversal, close_lists, wrangler, src_weights, potentials, recorder)

    # }}}

    # {{{ Propagate local_exps downward

    logger.debug("propagate local_exps downward")
    # import numpy.linalg as la

    with _fmm_phase("far_refine_locals"):
        local_exps, timing_future = wrangler.refine_locals(
            traversal.level_start_target_or_target_parent_box_nrs,
            traversal.target_or_target_parent_boxes,
            local_exps,
        )
    _debug_nan_status("local_exps_after_refine", local_exps[0])

    recorder.add("refine_locals", timing_future)

    # }}}

    # {{{ Evaluate locals

    logger.debug("evaluate locals")

    with _fmm_phase("far_eval_locals"):
        local_result, timing_future = wrangler.eval_locals(
            traversal.level_start_target_box_nrs,
            traversal.target_boxes,
            local_exps,
        )
    _debug_nan_status("local_eval", local_result[0])

    recorder.add("eval_locals", timing_future)

    potentials = _add_obj_arrays(potentials, local_result)
    _debug_nan_status("potentials_after_local_eval", _as_obj_array(potentials)[0])

    # }}}

    # {{{ Reorder potentials
    result = potentials
    if reorder_potentials:
        logger.debug("reorder potentials")
        result = wrangler.reorder_potentials(potentials)

    logger.debug("finalize potentials")
    result = wrangler.finalize_potentials(result)

    logger.info("fmm complete")
    # }}} End Reorder potentials

    if timing_data is not None:
        timing_data.update(recorder.summarize())

    return result


# }}} End volume FMM driver


# {{{ free form interpolation of potentials


def compute_barycentric_lagrange_params(q_order):
    """1D interpolation nodes and barycentric weights for a box of *q_order*.

    The nodes are the *q_order* Gauss-Legendre points mapped from
    :math:`[-1, 1]` to the box-local :math:`[0, 1]`, which is where the volume
    FMM places quadrature nodes inside a leaf; the weights are the barycentric
    Lagrange weights of those nodes.  A single node needs no weight, so
    ``q_order == 1`` returns a trivial one.
    """
    # 1d quad points and weights
    q_points_1d, q_weights_1d = np.polynomial.legendre.leggauss(q_order)
    q_points_1d = (q_points_1d + 1) * 0.5
    q_weights_1d *= 0.5

    q_points_1d = np.asarray(q_points_1d, dtype=np.float64)
    if q_order == 1:
        return q_points_1d, np.ones(1, dtype=np.float64)

    return q_points_1d, barycentric_lagrange_weights(q_points_1d)


def _infer_tree_local_interp_points_1d(tree, traversal, q_order, queue):
    """Infer per-box 1D interpolation nodes from tree geometry.

    This is used for source-only trees built from source samples only, where the
    tree root bounding box may differ from the original source-grid root box.
    In that case, the local coordinates of source samples in a leaf box are not
    the canonical Legendre-Gauss points.
    """
    if not hasattr(traversal, "target_boxes"):
        return None

    target_boxes = traversal.target_boxes
    if hasattr(target_boxes, "with_queue"):
        target_boxes_host = target_boxes.with_queue(queue).get()
    else:
        target_boxes_host = target_boxes.get(queue)

    if len(target_boxes_host) == 0:
        return None

    box_id = int(target_boxes_host[0])

    box_target_starts = tree.box_target_starts
    box_target_counts_cumul = tree.box_target_counts_cumul
    box_levels = tree.box_levels
    box_centers = tree.box_centers

    if hasattr(box_target_starts, "with_queue"):
        box_target_starts_host = box_target_starts.with_queue(queue).get()
    else:
        box_target_starts_host = box_target_starts.get(queue)

    if hasattr(box_target_counts_cumul, "with_queue"):
        box_target_counts_host = box_target_counts_cumul.with_queue(queue).get()
    else:
        box_target_counts_host = box_target_counts_cumul.get(queue)

    if hasattr(box_levels, "with_queue"):
        box_levels_host = box_levels.with_queue(queue).get()
    else:
        box_levels_host = box_levels.get(queue)

    if hasattr(box_centers, "with_queue"):
        box_centers_host = box_centers.with_queue(queue).get()
    else:
        box_centers_host = box_centers.get(queue)

    start = int(box_target_starts_host[box_id])
    count = int(box_target_counts_host[box_id])
    if count <= 0:
        return None

    expected_modes = q_order**tree.dimensions
    if count < expected_modes:
        return None

    level = int(box_levels_host[box_id])
    extent = float(tree.root_extent) * (1.0 / (2**level))
    center_x = float(box_centers_host[0, box_id])

    xcoords = tree.targets[0]
    if hasattr(xcoords, "with_queue"):
        xcoords_host = xcoords.with_queue(queue).get()
    else:
        xcoords_host = xcoords.get(queue)

    xcoords_box = xcoords_host[start : start + count]
    xcoords_tpl = (xcoords_box - center_x) / extent + 0.5

    # Robustly identify the q_order unique interpolation nodes.
    rounded = np.round(xcoords_tpl, decimals=14)
    interp_points = np.sort(np.unique(rounded))
    if len(interp_points) != q_order:
        return None

    return interp_points


def _build_box_mode_to_source_ids(
    tree, traversal, q_order, interp_points_1d, queue, match_tol=None
):
    """Map per-box lexicographic mode ids to source indices in tree order."""
    if not hasattr(traversal, "target_boxes"):
        return None

    target_boxes = traversal.target_boxes
    if hasattr(target_boxes, "with_queue"):
        target_boxes_host = target_boxes.with_queue(queue).get()
    else:
        target_boxes_host = target_boxes.get(queue)

    if len(target_boxes_host) == 0:
        return None

    box_target_starts = tree.box_target_starts
    box_target_counts_cumul = tree.box_target_counts_cumul
    box_levels = tree.box_levels
    box_centers = tree.box_centers

    if hasattr(box_target_starts, "with_queue"):
        box_target_starts_host = box_target_starts.with_queue(queue).get()
    else:
        box_target_starts_host = box_target_starts.get(queue)

    if hasattr(box_target_counts_cumul, "with_queue"):
        box_target_counts_host = box_target_counts_cumul.with_queue(queue).get()
    else:
        box_target_counts_host = box_target_counts_cumul.get(queue)

    if hasattr(box_levels, "with_queue"):
        box_levels_host = box_levels.with_queue(queue).get()
    else:
        box_levels_host = box_levels.get(queue)

    if hasattr(box_centers, "with_queue"):
        box_centers_host = box_centers.with_queue(queue).get()
    else:
        box_centers_host = box_centers.get(queue)

    src_coords_host = []
    for iaxis in range(tree.dimensions):
        coords = tree.sources[iaxis]
        if hasattr(coords, "with_queue"):
            src_coords_host.append(coords.with_queue(queue).get())
        else:
            src_coords_host.append(coords.get(queue))

    expected_modes = q_order**tree.dimensions
    mode_to_source = np.arange(len(src_coords_host[0]), dtype=np.int32)

    if match_tol is None:
        common_dtype = np.result_type(
            interp_points_1d.dtype, *[c.dtype for c in src_coords_host]
        )
        if np.issubdtype(common_dtype, np.floating):
            tol = max(1e-12, 32 * float(np.finfo(common_dtype).eps))
        else:
            tol = 1e-12
    else:
        tol = float(match_tol)

    for box_id in map(int, target_boxes_host):
        start = int(box_target_starts_host[box_id])
        count = int(box_target_counts_host[box_id])
        if count != expected_modes:
            continue

        level = int(box_levels_host[box_id])
        extent = float(tree.root_extent) * (1.0 / (2**level))
        centers = [
            float(box_centers_host[iaxis, box_id]) for iaxis in range(tree.dimensions)
        ]

        axis_mode_ids = []
        valid = True
        max_dist = None
        for iaxis in range(tree.dimensions):
            tplt = (
                src_coords_host[iaxis][start : start + count] - centers[iaxis]
            ) / extent + 0.5
            dist = np.abs(tplt[:, np.newaxis] - interp_points_1d[np.newaxis, :])
            ids = np.argmin(dist, axis=1)
            max_dist = float(np.max(np.min(dist, axis=1)))
            if max_dist > tol:
                valid = False
                break
            axis_mode_ids.append(ids)

        if not valid:
            raise ValueError(
                "could not build mode-to-source ids for box "
                f"{box_id}: unmatched_interp_node "
                f"(max_dist={max_dist:.3e}, tol={tol:.3e})"
            )

        mode_ids = axis_mode_ids[0].astype(np.int32)
        for iaxis in range(1, tree.dimensions):
            mode_ids = mode_ids * q_order + axis_mode_ids[iaxis]

        if len(np.unique(mode_ids)) != expected_modes:
            raise ValueError(
                "could not build mode-to-source ids for box "
                f"{box_id}: duplicate_mode_ids"
            )

        mode_to_source[start + mode_ids] = np.arange(
            start, start + count, dtype=np.int32
        )

    return cl.array.to_device(queue, mode_to_source)


def interpolate_volume_potential(
    target_points,
    traversal,
    wrangler,
    potential,
    potential_in_tree_order=False,
    target_radii=None,
    **kwargs,
):
    """
    Interpolate the volume potential, only works for tensor-product quadrature
    formulae. target_points and potential should be an cl array.

    :arg wrangler: Used only for general info (nothing sumpy kernel specific).
        May also be None if the needed information is passed by kwargs.
    :arg potential_in_tree_order: Whether the potential is in tree order (as
        opposed to in user order).
    :arg leaves_near_ball_starts/leaves_near_ball_lists: Optional target-major
        lookup lists. If omitted, lookup lists are built from target points.
    """
    if wrangler is not None:
        dim = next(iter(wrangler.near_field_table.values()))[0].dim
        tree = wrangler.tree
        queue = getattr(potential, "queue", None)
        if queue is None:
            queue = wrangler.queue
        q_order = wrangler.quad_order
        dtype = wrangler.dtype
    else:
        dim = kwargs["dim"]
        tree = kwargs["tree"]
        queue = kwargs["queue"]
        q_order = kwargs["q_order"]
        dtype = kwargs["dtype"]

    coord_dtype = tree.coord_dtype
    n_points = len(target_points[0])

    from volumential.expansion_wrangler_fpnd import FPNDFMMLibExpansionWrangler

    if isinstance(wrangler, FPNDFMMLibExpansionWrangler):
        tree = tree.to_device(queue)
        traversal = traversal.to_device(queue)

    assert dim == len(target_points)
    evt = None

    deprecated_kwargs = [
        name
        for name in (
            "lbl_lookup",
            "balls_near_box_starts",
            "balls_near_box_lists",
            "use_numpy_interpolation",
        )
        if name in kwargs
    ]
    if deprecated_kwargs:
        raise TypeError(
            "interpolate_volume_potential no longer accepts legacy "
            f"interpolation arguments: {', '.join(sorted(deprecated_kwargs))}. "
            "Use target-major leaves_near_ball_starts/lists or let the "
            "function build lookup data automatically."
        )

    leaves_near_ball_starts = kwargs.get("leaves_near_ball_starts")
    leaves_near_ball_lists = kwargs.get("leaves_near_ball_lists")

    if (leaves_near_ball_starts is None) != (leaves_near_ball_lists is None):
        raise ValueError(
            "leaves_near_ball_starts and leaves_near_ball_lists must be "
            "provided together"
        )

    if leaves_near_ball_starts is None:
        from boxtree.area_query import AreaQueryBuilder
        from boxtree.array_context import (
            PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
        )

        boxtree_actx = BoxtreePyOpenCLArrayContext(queue)
        area_query_builder = AreaQueryBuilder(boxtree_actx)

        if target_radii is None:
            lookup_tol = _compute_interpolation_lookup_tol(tree)
            target_radii = cl.array.to_device(
                queue,
                np.full(n_points, lookup_tol, dtype=np.dtype(coord_dtype)),
            )

        area_query, evt = area_query_builder(
            boxtree_actx,
            tree,
            target_points,
            target_radii,
        )
        leaves_near_ball_starts = area_query.leaves_near_ball_starts
        leaves_near_ball_lists = area_query.leaves_near_ball_lists

    assert leaves_near_ball_starts is not None
    assert leaves_near_ball_lists is not None

    pout = cl.array.zeros(queue, n_points, dtype=dtype)
    multiplicity = cl.array.zeros(queue, n_points, dtype=dtype)

    if evt is not None:
        pout.add_event(evt)

    # map all boxes to a template [0,1]^2 so that the interpolation
    # weights and modes can be precomputed
    interp_points_1d = _infer_tree_local_interp_points_1d(
        tree, traversal, q_order, queue
    )
    if interp_points_1d is None:
        (blpoints, blweights) = compute_barycentric_lagrange_params(q_order)
    elif len(interp_points_1d) == 1:
        blpoints = np.asarray(interp_points_1d, dtype=np.float64)
        blweights = np.ones(1, dtype=np.float64)
    else:
        blpoints = np.asarray(interp_points_1d, dtype=np.float64)
        blweights = barycentric_lagrange_weights(blpoints)
    blpoints = cl.array.to_device(queue, blpoints)
    blweights = cl.array.to_device(queue, blweights)
    use_mode_to_source_ids = bool(kwargs.pop("use_mode_to_source_ids", False))
    if use_mode_to_source_ids:
        mode_to_source_match_tol = kwargs.pop("mode_to_source_match_tol", None)
        mode_to_source_ids = _build_box_mode_to_source_ids(
            tree,
            traversal,
            q_order,
            np.asarray(blpoints.get(queue)),
            queue,
            match_tol=mode_to_source_match_tol,
        )
    else:
        mode_to_source_ids = None

    if mode_to_source_ids is None:
        mode_to_source_ids = cl.array.arange(
            queue, len(tree.sources[0]), dtype=np.int32
        )

    # loopy does not directly support object arrays
    if dim == 1:
        target_coords_knl_kwargs = {"target_coords_x": target_points[0]}
    elif dim == 2:
        target_coords_knl_kwargs = {
            "target_coords_x": target_points[0],
            "target_coords_y": target_points[1],
        }
    elif dim == 3:
        target_coords_knl_kwargs = {
            "target_coords_x": target_points[0],
            "target_coords_y": target_points[1],
            "target_coords_z": target_points[2],
        }
    else:
        raise NotImplementedError

    if potential_in_tree_order:
        user_mode_ids = cl.array.arange(
            queue, len(tree.user_source_ids), dtype=tree.user_source_ids.dtype
        )
    else:
        # fetching from user_source_ids converts potential to tree order
        user_mode_ids = tree.user_source_ids

    lpknl_exec = _get_volume_interpolation_executor(
        queue.context,
        int(dim),
        int(q_order),
        np.dtype(potential.dtype),
        np.dtype(target_points[0].dtype),
        np.dtype(pout.dtype),
    )

    kernel_kwargs = {
        "box_centers": tree.box_centers,
        "box_levels": tree.box_levels,
        "barycentric_lagrange_weights": blweights,
        "barycentric_lagrange_points": blpoints,
        "box_target_starts": tree.box_target_starts,
        "box_target_counts_cumul": tree.box_target_counts_cumul,
        "potential": potential,
        "user_mode_ids": user_mode_ids,
        "mode_to_source_ids": mode_to_source_ids,
        "leaves_near_ball_starts": leaves_near_ball_starts,
        "leaves_near_ball_lists": leaves_near_ball_lists,
        "n_box_modes_expected": int(q_order**dim),
        "n_points": n_points,
        "root_extent": tree.root_extent,
        **target_coords_knl_kwargs,
    }

    evt, res_dict = lpknl_exec(
        queue,
        p_out=pout,
        multiplicity=multiplicity,
        **kernel_kwargs,
    )

    assert pout is res_dict["p_out"]
    assert multiplicity is res_dict["multiplicity"]
    pout.add_event(evt)
    multiplicity.add_event(evt)

    _ensure_interpolation_target_coverage(multiplicity, queue)

    return pout / multiplicity


# {{{ box-to-point interpolation kernel

@lru_cache(maxsize=64)
def _get_volume_interpolation_kernel(
    dim, q_order, potential_dtype, coord_dtype, output_dtype
):
    """Return the transformed box-to-point interpolation kernel.

    Built once per key and shared by every call of
    :func:`interpolate_volume_potential`. The argument dtypes are part of the
    key, so each dtype combination has its own entry and, through
    :func:`_get_volume_interpolation_executor`, its own executor. The kernel
    itself leaves the argument dtypes to loopy's type inference, as it always
    has, so they do not change the generated code.
    """
    del potential_dtype, coord_dtype, output_dtype

    if dim == 1:
        code_target_coords_assignment = """target_coords_x[target_point_id]"""
    if dim == 2:
        code_target_coords_assignment = """(
        target_coords_x[target_point_id]
            if iaxis == 0
            else target_coords_y[target_point_id])"""
    elif dim == 3:
        code_target_coords_assignment = """(
        target_coords_x[target_point_id]
            if iaxis == 0
            else (
                target_coords_y[target_point_id]
                    if iaxis == 1
                    else target_coords_z[target_point_id]))"""
    else:
        raise NotImplementedError

    if dim == 1:
        code_mode_index_assignment = """mid"""
    elif dim == 2:
        code_mode_index_assignment = """(
        mid / Q_ORDER
            if iaxis == 0
            else mid % Q_ORDER)""".replace("Q_ORDER", "q_order")
    elif dim == 3:
        code_mode_index_assignment = """(
        mid / (Q_ORDER * Q_ORDER)
            if iaxis == 0
            else (
                mid % (Q_ORDER * Q_ORDER) / Q_ORDER
                    if iaxis == 1
                    else mid % (Q_ORDER * Q_ORDER) % Q_ORDER))""".replace(
            "Q_ORDER", "q_order"
        )
    else:
        raise NotImplementedError

    import loopy

    lpknl = loopy.make_kernel(
        [
            "{ [ target_point_id, iaxis ] : 0 <= target_point_id < n_points "
            "and 0 <= iaxis < dim }",
            "{ [ near_box_nr, mid, mjd, mkd ] : "
            "nearby_leaves_begin <= near_box_nr < nearby_leaves_end "
            "and 0 <= mid < n_box_modes_expected and 0 <= mjd < q_order "
            "and 0 <= mkd < q_order }",
        ],
        """
            for target_point_id
                <> nearby_leaves_begin = leaves_near_ball_starts[target_point_id]
                <> nearby_leaves_end   = leaves_near_ball_starts[target_point_id + 1]

                    <> p_target = 0 {id=p_target_init}
                    <> multiplicity_target = 0 {id=mult_target_init}

                    for near_box_nr
                        <> target_box_id  = leaves_near_ball_lists[near_box_nr]
                        <> box_level      = box_levels[target_box_id]
                        <> box_mode_beg   = box_target_starts[target_box_id]
                        <> n_box_modes    = box_target_counts_cumul[target_box_id]

                        if n_box_modes == n_box_modes_expected
                            <> box_extent = root_extent * (1.0 / (2**box_level))

                            for iaxis
                                <> box_center[iaxis] = box_centers[iaxis, target_box_id] {dup=iaxis}
                                <> real_coord[iaxis] = TARGET_COORDS_ASSIGNMENT {dup=iaxis}
                            end

                            # Map target point to template box
                            for iaxis
                                <> tplt_coord[iaxis] = (real_coord[iaxis] - box_center[iaxis]
                                    ) / box_extent + 0.5 {dup=iaxis}
                            end

                            # Precompute denominators
                            for iaxis
                                <> denom[iaxis] = 0.0 {id=reinit_denom,dup=iaxis}
                            end

                            for iaxis, mjd
                                 <> diff[iaxis, mjd] = ( \
                                                  1 \
                                                      if tplt_coord[iaxis] == barycentric_lagrange_points[mjd] \
                                                      else tplt_coord[iaxis] - barycentric_lagrange_points[mjd]) \
                                                  {id=diff, dep=reinit_denom, dup=iaxis:mjd}
                                 denom[iaxis] = denom[iaxis] + \
                                         barycentric_lagrange_weights[mjd] / diff[iaxis, mjd] \
                                         {id=denom, dep=diff, dup=iaxis:mjd}
                            end

                            for mid
                                # Find the coeff of each mode
                                <> mode_id      = box_mode_beg + mid
                                <> source_id    = mode_to_source_ids[mode_id]
                                <> mode_id_user = user_mode_ids[source_id]
                                <> mode_coeff   = potential[mode_id_user]

                                # Mode id in each direction
                                for iaxis
                                    idx[iaxis] = MODE_INDEX_ASSIGNMENT {id=mode_indices,dup=iaxis}
                                end

                                # Interpolate mode value in each direction
                                for iaxis
                                    <> numerator[iaxis] = (barycentric_lagrange_weights[idx[iaxis]]
                                                        / diff[iaxis, idx[iaxis]]) {id=numerator,dep=diff:mode_indices,dup=iaxis}
                                    <> mode_val[iaxis] = numerator[iaxis] / denom[iaxis] {id=mode_val,dep=numerator:denom,dup=iaxis}
                                end

                                # Fix when target point coincide with a quad point
                                for mkd, iaxis
                                    mode_val[iaxis] = (
                                            (1 if mkd == idx[iaxis] else 0)
                                                if tplt_coord[iaxis] == barycentric_lagrange_points[mkd]
                                                else mode_val[iaxis]) {id=fix_mode_val, dep=mode_val:mode_indices, dup=iaxis}
                                end

                                <> prod_mode_val = product(iaxis,
                                    mode_val[iaxis]) {id=pmod,dep=fix_mode_val,dup=iaxis}

                            end

                            p_target = p_target + sum(mid,
                                mode_coeff * prod_mode_val
                                ) {id=p_target_acc,dep=pmod}
                            multiplicity_target = multiplicity_target + 1 {id=mult_target_acc,dep=p_target_acc}
                        end
                    end

                    p_out[target_point_id] = p_target {id=p_out,dep=p_target_init:p_target_acc}
                    multiplicity[target_point_id] = multiplicity_target {id=mult_out,dep=mult_target_init:mult_target_acc}
                end

            """.replace(  # noqa: E501
            "TARGET_COORDS_ASSIGNMENT", code_target_coords_assignment
        )
        .replace("MODE_INDEX_ASSIGNMENT", code_mode_index_assignment)
        .replace("Q_ORDER", "q_order"),
        [
            loopy.TemporaryVariable("idx", np.int32, "dim,"),
            loopy.GlobalArg("box_centers", None, "dim, aligned_nboxes"),
            loopy.GlobalArg("leaves_near_ball_starts", None, None),
            loopy.GlobalArg("leaves_near_ball_lists", None, None),
            loopy.GlobalArg("multiplicity", None, None),
            loopy.GlobalArg("p_out", None, None),
            loopy.ValueArg("aligned_nboxes", np.int32),
            loopy.ValueArg("dim", np.int32),
            loopy.ValueArg("q_order", np.int32),
            loopy.ValueArg("n_box_modes_expected", np.int32),
            loopy.ValueArg("n_points", np.int32),
            "...",
        ],
        lang_version=(2018, 2),
    )

    lpknl = loopy.set_options(lpknl, return_dict=True)
    lpknl = loopy.fix_parameters(lpknl, dim=int(dim), q_order=int(q_order))
    lpknl = loopy.tag_inames(lpknl, {"target_point_id": "g.0"})
    lpknl = loopy.remove_unused_inames(lpknl)
    return lpknl


@context_dependent_memoize
def _get_volume_interpolation_executor(
    context, dim, q_order, potential_dtype, coord_dtype, output_dtype
):
    """Return the executor of the interpolation kernel for *context*.

    One executor per context and key, so its compiled program is reused.
    """
    return _get_volume_interpolation_kernel(
        dim, q_order, potential_dtype, coord_dtype, output_dtype
    ).executor(context)

# }}} End box-to-point interpolation kernel


# }}} End free form interpolation of potentials

# vim: filetype=pyopencl:fdm=marker
