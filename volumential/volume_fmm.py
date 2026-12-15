# SPDX-License-Identifier: MIT
"""Drive the volume FMM and interpolate its output onto arbitrary target points."""

import inspect
import logging
import os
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
            """Minimal fallback timing recorder when boxtree does not expose one."""

            def __init__(self):
                self._futures = []

            def add(self, stage, future):
                """Record *future* as the timing result of *stage*."""
                self._futures.append((stage, future))

            def summarize(self):
                """Resolve recorded timing futures into a ``stage -> seconds`` map."""
                out = {}
                for stage, fut in self._futures:
                    if fut is not None:
                        out[stage] = fut() if callable(fut) else fut
                return out


from volumential.expansion_wrangler_fpnd import (
    FPNDFMMLibExpansionWrangler,
    FPNDSumpyExpansionWrangler,
)
from volumential.expansion_wrangler_interface import ExpansionWranglerInterface
from volumential.lagrange import barycentric_lagrange_weights

logger = logging.getLogger(__name__)
_COINCIDENT_TREE_WARNING_EMITTED = False


def _env_flag_enabled(name):
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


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


def _ensure_interpolation_target_coverage(multiplicity, queue):
    if hasattr(multiplicity, "with_queue"):
        dev = multiplicity.with_queue(queue)
        if int(dev.size) == 0:
            return
        host = dev.get(queue)
    else:
        host = _to_host_array(multiplicity, queue)
    if host is None or host.size == 0:
        return
    missing = host <= 0
    if np.any(missing):
        raise ValueError(
            "interpolation did not cover all targets "
            f"({int(np.count_nonzero(missing))} targets missed by interpolation lookup)"
        )


def _compute_interpolation_lookup_tol(tree, tol=1e-12):
    coord_dtype = np.dtype(tree.coord_dtype)
    root_extent = float(abs(getattr(tree, "root_extent", 1.0)))
    if not np.isfinite(root_extent) or root_extent == 0.0:
        root_extent = 1.0
    tol = max(float(tol), 64.0 * np.finfo(coord_dtype).eps * root_extent)
    leaf_diam_cap = 0.25 * root_extent / (1 << max(int(getattr(tree, "nlevels", 1)) - 1, 0))
    return min(tol, leaf_diam_cap) if leaf_diam_cap > 0 else tol


def _cast_source_field_dtype(field, dtype):
    if isinstance(field, np.ndarray):
        try:
            return field.astype(dtype, copy=False)
        except (TypeError, ValueError):
            return field
    return field.astype(dtype) if hasattr(field, "astype") else np.asarray(field, dtype=dtype)


def _normalize_matrix_source_fields(values, expected_length, field_name):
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


def _normalize_source_fields(values, dtype, *, expected_length=None, field_name="source"):
    if isinstance(values, np.ndarray) and values.dtype == object:
        if values.ndim <= 1:
            fields = list(values.flat)
        elif values.ndim == 2:
            fields = _normalize_matrix_source_fields(values, expected_length, field_name)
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


def _is_obj_array(values):
    return isinstance(values, np.ndarray) and values.dtype == object


def _as_obj_array(potentials):
    return potentials if _is_obj_array(potentials) else obj_array_1d([potentials])


def _add_obj_arrays(lhs, rhs):
    lhs_oa, rhs_oa = _as_obj_array(lhs), _as_obj_array(rhs)
    if len(lhs_oa) != len(rhs_oa):
        raise ValueError("incompatible potential vector lengths")
    added = [a + b for a, b in zip(lhs_oa, rhs_oa, strict=True)]
    if len(added) == 1 and not (_is_obj_array(lhs) or _is_obj_array(rhs)):
        return added[0]
    return obj_array_1d(added)


class _CombinedTimingFuture:
    def __init__(self, futures):
        self.futures = list(futures)

    def __call__(self):
        total = 0.0
        for fut in self.futures:
            val = fut() if fut is not None else None
            total += float(val) if isinstance(val, (int, float)) else np.nan
        return total


@context_dependent_memoize
def _nonfinite_reduction(context, dtype):
    from pyopencl.reduction import ReductionKernel
    from pyopencl.tools import VectorArg

    pred = (
        "(!isfinite(values[i].real) || !isfinite(values[i].imag))"
        if dtype.kind == "c"
        else "!isfinite(values[i])"
    )
    return ReductionKernel(
        context, np.int32, neutral="0", reduce_expr="a | b",
        map_expr=pred, arguments=[VectorArg(dtype, "values", with_offset=True)],
    )


def _contains_nonfinite(values):
    for entry in _as_obj_array(values):
        if isinstance(entry, cl.array.Array):
            if entry.size and entry.dtype.kind in "fc":
                if _nonfinite_reduction(entry.context, entry.dtype)(entry).get().item():
                    return True
        else:
            arr = entry.get() if hasattr(entry, "get") else entry
            if not np.all(np.isfinite(arr)):
                return True
    return False


def _build_inverse_user_permutation(user_ids, nitems, *, offset=0):
    user_ids = np.asarray(user_ids)
    if user_ids.ndim != 1 or len(user_ids) != nitems:
        return None
    local = user_ids - int(offset)
    if np.any(local < 0) or np.any(local >= nitems):
        return None
    inv = np.full(nitems, -1, dtype=np.int64)
    inv[local] = np.arange(nitems, dtype=np.int64)
    return None if np.any(inv < 0) else inv


def _axes_allclose(sources, targets, dim, queue, src_perm=None, tgt_perm=None):
    for ax in range(int(dim)):
        sc = np.asarray(_to_host_array(sources[ax], queue))
        tc = np.asarray(_to_host_array(targets[ax], queue))
        if src_perm is not None:
            sc = sc[src_perm]
        if tgt_perm is not None:
            tc = tc[tgt_perm]
        if sc.shape != tc.shape:
            return False
        cdtype = np.result_type(sc.dtype, tc.dtype)
        atol = max(1e-12, 64 * float(np.finfo(cdtype).eps)) if np.issubdtype(cdtype, np.floating) else 0.0
        if not np.allclose(sc, tc, rtol=0.0, atol=atol):
            return False
    return True


def _looks_like_coincident_source_target_setup(tree, queue):
    if tree is None or getattr(tree, "sources_are_targets", False):
        return False
    ns = getattr(tree, "nsources", None)
    nt = getattr(tree, "ntargets", None)
    sources = getattr(tree, "sources", None)
    targets = getattr(tree, "targets", None)
    dim = getattr(tree, "dimensions", None)
    if any(v is None for v in (ns, nt, sources, targets, dim)) or int(ns) != int(nt):
        return False

    usrc = _to_host_array(getattr(tree, "user_source_ids", None), queue)
    utgt = _to_host_array(getattr(tree, "user_target_ids", None), queue)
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


def _maybe_guard_coincident_source_target_tree(tree, queue, cache=None):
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


def _clone_source_side_tree_as_targets(tree, queue):
    required = (
        "user_source_ids", "sources", "box_source_starts",
        "box_source_counts_nonchild", "box_source_counts_cumul",
    )
    if any(getattr(tree, name, None) is None for name in required):
        return None
    usrc = _to_host_array(tree.user_source_ids, queue)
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
            sorted_target_ids=cl.array.to_device(queue, np.ascontiguousarray(inv)),
            box_target_starts=tree.box_source_starts,
            box_target_counts_nonchild=tree.box_source_counts_nonchild,
            box_target_counts_cumul=tree.box_source_counts_cumul,
            box_target_bounding_box_min=(
                tree.box_source_bounding_box_min
                if getattr(tree, "box_source_bounding_box_min", None) is not None
                else getattr(tree, "box_target_bounding_box_min", None)
            ),
            box_target_bounding_box_max=(
                tree.box_source_bounding_box_max
                if getattr(tree, "box_source_bounding_box_max", None) is not None
                else getattr(tree, "box_target_bounding_box_max", None)
            ),
        )
    except TypeError:
        return None


def _build_source_only_wrangler(traversal, wrangler, queue):
    from boxtree.array_context import PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext
    from boxtree.traversal import FMMTraversalBuilder

    tree = traversal.tree
    cached = getattr(wrangler, "_source_only_fmm_context", None)
    if cached is not None and cached[0] is queue and cached[1] == id(tree):
        return cached[2], cached[3]

    source_tree = _clone_source_side_tree_as_targets(tree, queue)
    if source_tree is None:
        raise ValueError(
            "source-only solve requires cloning source-side tree metadata to "
            "a sources_are_targets tree"
        )

    actx = BoxtreePyOpenCLArrayContext(queue)
    source_traversal, _ = FMMTraversalBuilder(actx)(actx, source_tree)

    if hasattr(wrangler, "level_orders"):
        orders = tuple(int(o) for o in wrangler.level_orders)
        fmm_level_to_order = lambda _k, _ka, _t, lev: orders[min(lev, len(orders) - 1)]
    else:
        fmm_level_to_order = lambda _k, _ka, _t, _lev: 12

    self_extra = getattr(wrangler, "self_extra_kwargs", None)
    if self_extra is not None:
        self_extra = dict(self_extra)
        if "target_to_source" in self_extra:
            n_tgt = getattr(source_tree, "ntargets", None)
            if n_tgt is None and getattr(source_tree, "targets", None) is not None:
                n_tgt = len(source_tree.targets[0])
            if n_tgt is None:
                t2s = self_extra["target_to_source"]
                n_tgt = (
                    int(t2s.size) if hasattr(t2s, "size")
                    else len(t2s) if hasattr(t2s, "__len__")
                    else len(t2s.get(queue)) if hasattr(t2s, "get")
                    else None
                )
            if n_tgt is None:
                raise ValueError(
                    "source-only tree is missing target count needed to rebuild target_to_source"
                )
            self_extra["target_to_source"] = np.arange(int(n_tgt), dtype=np.int32)

    ctor_kwargs = dict(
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
        self_extra_kwargs=self_extra,
        list1_extra_kwargs=getattr(wrangler, "list1_extra_kwargs", None),
    )

    try:
        params = inspect.signature(type(wrangler).__init__).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    for attr in (
        "translation_classes_data",
        "preprocessed_mpole_dtype",
        "list4_upsampling",
        "list4_precompute",
    ):
        val = getattr(wrangler, attr, None)
        if val is not None and (accepts_varkw or attr in params):
            ctor_kwargs[attr] = val
    if accepts_varkw or "pde_conforming" in params:
        if hasattr(wrangler, "_pde_conforming_arg"):
            ctor_kwargs["pde_conforming"] = wrangler._pde_conforming_arg
        elif hasattr(wrangler, "pde_conforming"):
            pde_val = wrangler.pde_conforming
            ctor_kwargs["pde_conforming"] = False if pde_val is None else pde_val

    source_wrangler = type(wrangler)(**ctor_kwargs)
    wrangler._source_only_fmm_context = (queue, id(tree), source_traversal, source_wrangler)
    return source_traversal, source_wrangler


def _get_extent_close_lists(traversal, extent_aware):
    lists = []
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


def _apply_extent_close_lists(traversal, close_lists, wrangler, src_weights, potentials, recorder):
    for size, starts, lists in close_lists:
        correction, fut = wrangler.eval_direct_p2p(
            traversal.target_boxes, starts, lists, src_weights
        )
        potentials = _add_obj_arrays(potentials, correction)
        recorder.add(f"close_p2p_{size}", fut)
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
    """Evaluate a volume potential via the two-pass FMM plus table-driven List 1.

    :arg traversal: A :mod:`boxtree` FMM traversal.
    :arg expansion_wrangler: An :class:`~volumential.expansion_wrangler_interface.ExpansionWranglerInterface` implementation.
    :arg src_weights: Source density multiplied by quadrature weights (far field).
    :arg src_func: Bare source density (near-field table contraction).
    :arg direct_evaluation: Bypass FMM and run a global direct P2P sum.
    :arg timing_data: Optional dict updated with per-stage wall-time summaries.
    :arg reorder_sources: Reorder inputs from user order to tree order.
    :arg reorder_potentials: Reorder outputs from tree order back to user order.
    :arg extent_aware: Evaluate separated extent-based close lists via P2P.
    """
    wrangler = expansion_wrangler
    assert issubclass(type(wrangler), ExpansionWranglerInterface)
    recorder = TimingRecorder()
    logger.info("start fmm")

    expected_src = None
    if hasattr(traversal, "tree"):
        expected_src = getattr(traversal.tree, "nsources", None)
        if expected_src is None:
            expected_src = getattr(traversal.tree, "ntargets", None)

    src_weights = _normalize_source_fields(
        src_weights, wrangler.dtype, expected_length=expected_src, field_name="src_weights"
    )
    src_func = _normalize_source_fields(
        src_func, wrangler.dtype, expected_length=expected_src, field_name="src_func"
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
    if ns > 1 and isinstance(wrangler, FPNDFMMLibExpansionWrangler):
        raise NotImplementedError("multiple source fields are not supported with FMMLib wranglers")
    if ns > 1 and isinstance(wrangler, FPNDSumpyExpansionWrangler) and not list1_only:
        raise NotImplementedError(
            "multiple source fields are currently supported only with list1_only=True for Sumpy wranglers"
        )

    queue = (
        src_func[0].queue if isinstance(src_func[0], cl.array.Array)
        else src_weights[0].queue if isinstance(src_weights[0], cl.array.Array)
        else getattr(wrangler, "queue", None)
    )
    if isinstance(wrangler, FPNDSumpyExpansionWrangler):
        assert all(isinstance(sw, cl.array.Array) for sw in src_weights)
        assert all(isinstance(sf, cl.array.Array) for sf in src_func)
    elif isinstance(wrangler, FPNDFMMLibExpansionWrangler):
        if queue is None:
            raise TypeError("unable to infer command queue for FMMLib wrangler")
        if hasattr(traversal, "get"):
            traversal = traversal.get(queue)
        else:
            from boxtree.array_context import PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext

            traversal = BoxtreePyOpenCLArrayContext(queue).to_numpy(traversal)
        if isinstance(src_weights[0], cl.array.Array):
            src_weights = obj_array_1d([sw.get(queue) for sw in src_weights])
        if isinstance(src_func[0], cl.array.Array):
            src_func = obj_array_1d([sf.get(queue) for sf in src_func])

    close_lists = [] if list1_only else _get_extent_close_lists(traversal, extent_aware)
    tree = getattr(traversal, "tree", None)
    guard_cache = getattr(wrangler, "_coincident_tree_guard_cache", None)
    if guard_cache is None:
        guard_cache = {}
        wrangler._coincident_tree_guard_cache = guard_cache
    if tree is not None and not getattr(tree, "sources_are_targets", False):
        _maybe_guard_coincident_source_target_tree(tree, queue, cache=guard_cache)

    if (
        auto_interpolate_targets
        and isinstance(wrangler, FPNDSumpyExpansionWrangler)
        and not direct_evaluation
        and tree is not None
        and not getattr(tree, "sources_are_targets", False)
    ):
        if close_lists:
            raise ValueError(
                "source-only rebuilding would discard the extent-aware traversal; "
                "supply a table-compatible target layout and auto_interpolate_targets=False"
            )
        src_trav, src_wrangler = _build_source_only_wrangler(traversal, wrangler, queue)
        src_res = drive_volume_fmm(
            src_trav, src_wrangler, src_weights, src_func,
            direct_evaluation=False, timing_data=timing_data,
            reorder_sources=reorder_sources, reorder_potentials=False,
            auto_interpolate_targets=False, **kwargs,
        )
        interp = [
            interpolate_volume_potential(
                tree.targets, src_trav, src_wrangler, pot_i,
                potential_in_tree_order=True, use_mode_to_source_ids=True,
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
    pde_engine = getattr(wrangler, "_pde_conforming_engine", None)
    pde_active_fn = getattr(wrangler, "_pde_conforming_active", None)
    if pde_active_fn is not None and not pde_active_fn():
        pde_engine = None
    driver_pass_active = (
        pde_engine is not None
        and not direct_evaluation
        and not list1_only
        and ns == 1
    )
    defer_list1_decode = driver_pass_active and not check_finite
    if pde_engine is not None:
        pde_engine.clear_transient_state()
        wrangler._pde_driver_pass_active = driver_pass_active
        wrangler._pde_defer_list1_decode = defer_list1_decode

    try:
        if not direct_evaluation and not list1_only:
            mpole_exps, fut = wrangler.form_multipoles(
                traversal.level_start_source_box_nrs, traversal.source_boxes, src_weights
            )
            recorder.add("form_multipoles", fut)
            mpole_exps, fut = wrangler.coarsen_multipoles(
                traversal.level_start_source_parent_box_nrs, traversal.source_parent_boxes, mpole_exps
            )
            recorder.add("coarsen_multipoles", fut)

        if direct_evaluation:
            if ns > 1:
                raise NotImplementedError("direct_evaluation=True with multiple source fields is not supported")
            from sumpy import P2P
            from volumential.wranglers.device_arrays import direct_self_map

            t2s = (
                direct_self_map(traversal.tree, wrangler.self_extra_kwargs, wrangler.tree_indep._setup_actx.queue)
                if wrangler.tree_indep.exclude_self
                else None
            )
            p2p = P2P(
                wrangler.tree_indep.target_kernels,
                t2s is not None,
                value_dtypes=[wrangler.dtype] * len(wrangler.tree_indep.target_kernels),
            )
            p2p_kwargs = {}
            for attr in ("source_extra_kwargs", "kernel_extra_kwargs"):
                extra = getattr(wrangler, attr, None)
                if extra is not None:
                    p2p_kwargs.update(extra)
            if t2s is not None:
                p2p_kwargs["target_to_source"] = t2s

            p2p_out = p2p(
                wrangler.tree_indep._setup_actx, traversal.tree.targets, traversal.tree.sources,
                (src_weights[0],), **p2p_kwargs,
            )
            if len(p2p_out) == 1:
                potentials = (
                    obj_array_1d([p2p_out[0]])
                    if isinstance(wrangler, FPNDSumpyExpansionWrangler)
                    else p2p_out[0]
                )
            else:
                potentials = obj_array_1d(list(p2p_out))
            result = wrangler.reorder_potentials(potentials) if reorder_potentials else potentials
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
                futs.append(fut)
                potentials = fpots if potentials is None else _add_obj_arrays(potentials, fpots)
            assert potentials is not None
            recorder.add("eval_direct", _CombinedTimingFuture(futs))

        if list1_only:
            result = wrangler.reorder_potentials(potentials) if reorder_potentials else potentials
            result = wrangler.finalize_potentials(result)
            if timing_data is not None:
                timing_data.update(recorder.summarize())
            logger.warning("only list 1 results are returned")
            return result

        # Far-field downward pass (Lists 2, 3, 4, L2L, L2P)
        local_exps, fut = wrangler.multipole_to_local(
            traversal.level_start_target_or_target_parent_box_nrs,
            traversal.target_or_target_parent_boxes,
            traversal.from_sep_siblings_starts,
            traversal.from_sep_siblings_lists,
            mpole_exps,
        )
        recorder.add("multipole_to_local", fut)

        mpole_res, fut = wrangler.eval_multipoles(
            traversal.target_boxes_sep_smaller_by_source_level,
            traversal.from_sep_smaller_by_level,
            mpole_exps,
        )
        recorder.add("eval_multipoles", fut)
        potentials = _add_obj_arrays(potentials, mpole_res)

        local_res, fut = wrangler.form_locals(
            traversal.level_start_target_or_target_parent_box_nrs,
            traversal.target_or_target_parent_boxes,
            traversal.from_sep_bigger_starts,
            traversal.from_sep_bigger_lists,
            src_weights,
        )
        recorder.add("form_locals", fut)
        local_exps = local_exps + local_res

        potentials = _apply_extent_close_lists(
            traversal, close_lists, wrangler, src_weights, potentials, recorder
        )

        local_exps, fut = wrangler.refine_locals(
            traversal.level_start_target_or_target_parent_box_nrs,
            traversal.target_or_target_parent_boxes,
            local_exps,
        )
        recorder.add("refine_locals", fut)

        local_res, fut = wrangler.eval_locals(
            traversal.level_start_target_box_nrs, traversal.target_boxes, local_exps
        )
        recorder.add("eval_locals", fut)
        potentials = _add_obj_arrays(potentials, local_res)
    finally:
        if pde_engine is not None:
            wrangler._pde_driver_pass_active = False
            wrangler._pde_defer_list1_decode = False
            pde_engine.clear_transient_state()

    result = wrangler.reorder_potentials(potentials) if reorder_potentials else potentials
    result = wrangler.finalize_potentials(result)
    if timing_data is not None:
        timing_data.update(recorder.summarize())
    logger.info("fmm complete")
    return result


# {{{ free-form box-to-point interpolation


def compute_barycentric_lagrange_params(q_order):
    """1D Gauss-Legendre nodes on ``[0, 1]`` and their barycentric Lagrange weights."""
    pts = np.asarray((np.polynomial.legendre.leggauss(q_order)[0] + 1.0) * 0.5, dtype=np.float64)
    if q_order == 1:
        return pts, np.ones(1, dtype=np.float64)
    return pts, barycentric_lagrange_weights(pts)


def _infer_tree_local_interp_points_1d(tree, traversal, q_order, queue):
    """Infer 1D reference nodes inside a leaf box from tree geometry."""
    if not hasattr(traversal, "target_boxes"):
        return None
    target_boxes = _to_host_array(traversal.target_boxes, queue)
    if target_boxes is None or len(target_boxes) == 0:
        return None

    box_id = int(target_boxes[0])
    start = int(_to_host_array(tree.box_target_starts, queue)[box_id])
    count = int(_to_host_array(tree.box_target_counts_cumul, queue)[box_id])
    if count < q_order**tree.dimensions:
        return None

    level = int(_to_host_array(tree.box_levels, queue)[box_id])
    extent = float(tree.root_extent) * (0.5**level)
    center_x = float(_to_host_array(tree.box_centers, queue)[0, box_id])
    x_box = _to_host_array(tree.targets[0], queue)[start : start + count]
    pts = np.sort(np.unique(np.round((x_box - center_x) / extent + 0.5, decimals=14)))
    return pts if len(pts) == q_order else None


def _build_box_mode_to_source_ids(tree, traversal, q_order, interp_points_1d, queue, match_tol=None):
    """Map per-box lexicographic mode ids to source indices in tree order."""
    if not hasattr(traversal, "target_boxes"):
        return None
    target_boxes = _to_host_array(traversal.target_boxes, queue)
    if target_boxes is None or len(target_boxes) == 0:
        return None

    starts = _to_host_array(tree.box_target_starts, queue)
    counts = _to_host_array(tree.box_target_counts_cumul, queue)
    levels = _to_host_array(tree.box_levels, queue)
    centers = _to_host_array(tree.box_centers, queue)
    src_coords = [_to_host_array(tree.sources[ax], queue) for ax in range(tree.dimensions)]

    expected_modes = q_order**tree.dimensions
    mode_to_source = np.arange(len(src_coords[0]), dtype=np.int32)
    if match_tol is None:
        common = np.result_type(interp_points_1d.dtype, *[c.dtype for c in src_coords])
        tol = max(1e-12, 32 * float(np.finfo(common).eps)) if np.issubdtype(common, np.floating) else 1e-12
    else:
        tol = float(match_tol)

    for box_id in map(int, target_boxes):
        start, count = int(starts[box_id]), int(counts[box_id])
        if count != expected_modes:
            continue
        extent = float(tree.root_extent) * (0.5 ** int(levels[box_id]))
        axis_ids = []
        for ax in range(tree.dimensions):
            tplt = (src_coords[ax][start : start + count] - float(centers[ax, box_id])) / extent + 0.5
            dist = np.abs(tplt[:, None] - interp_points_1d[None, :])
            ids = np.argmin(dist, axis=1)
            max_dist = float(np.max(np.min(dist, axis=1)))
            if max_dist > tol:
                raise ValueError(
                    f"could not build mode-to-source ids for box {box_id}: "
                    f"unmatched_interp_node (max_dist={max_dist:.3e}, tol={tol:.3e})"
                )
            axis_ids.append(ids)

        mode_ids = axis_ids[0].astype(np.int32)
        for ax in range(1, tree.dimensions):
            mode_ids = mode_ids * q_order + axis_ids[ax]
        if len(np.unique(mode_ids)) != expected_modes:
            raise ValueError(f"could not build mode-to-source ids for box {box_id}: duplicate_mode_ids")
        mode_to_source[start + mode_ids] = np.arange(start, start + count, dtype=np.int32)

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
    """Interpolate a box-mesh volume potential onto arbitrary *target_points*."""
    if wrangler is not None:
        dim = next(iter(wrangler.near_field_table.values()))[0].dim
        tree = wrangler.tree
        queue = getattr(potential, "queue", None) or wrangler.queue
        q_order = wrangler.quad_order
        dtype = wrangler.dtype
    else:
        dim, tree, queue = kwargs["dim"], kwargs["tree"], kwargs["queue"]
        q_order, dtype = kwargs["q_order"], kwargs["dtype"]

    n_points = len(target_points[0])
    if isinstance(wrangler, FPNDFMMLibExpansionWrangler):
        tree = tree.to_device(queue)
        traversal = traversal.to_device(queue)
    assert dim == len(target_points)

    deprecated = [
        k for k in ("lbl_lookup", "balls_near_box_starts", "balls_near_box_lists", "use_numpy_interpolation")
        if k in kwargs
    ]
    if deprecated:
        raise TypeError(
            "interpolate_volume_potential no longer accepts legacy interpolation arguments: "
            f"{', '.join(sorted(deprecated))}"
        )

    starts = kwargs.get("leaves_near_ball_starts")
    lists = kwargs.get("leaves_near_ball_lists")
    if (starts is None) != (lists is None):
        raise ValueError("leaves_near_ball_starts and leaves_near_ball_lists must be provided together")

    evt = None
    if starts is None:
        from boxtree.area_query import AreaQueryBuilder
        from boxtree.array_context import PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext

        actx = BoxtreePyOpenCLArrayContext(queue)
        if target_radii is None:
            tol = _compute_interpolation_lookup_tol(tree)
            target_radii = cl.array.to_device(
                queue, np.full(n_points, tol, dtype=np.dtype(tree.coord_dtype))
            )
        area_query, evt = AreaQueryBuilder(actx)(actx, tree, target_points, target_radii)
        starts, lists = area_query.leaves_near_ball_starts, area_query.leaves_near_ball_lists

    pout = cl.array.zeros(queue, n_points, dtype=dtype)
    multiplicity = cl.array.zeros(queue, n_points, dtype=dtype)
    if evt is not None:
        pout.add_event(evt)

    interp_1d = _infer_tree_local_interp_points_1d(tree, traversal, q_order, queue)
    if interp_1d is None:
        blpoints_host, blweights_host = compute_barycentric_lagrange_params(q_order)
    else:
        blpoints_host = np.asarray(interp_1d, dtype=np.float64)
        blweights_host = (
            np.ones(1, dtype=np.float64)
            if len(blpoints_host) == 1
            else barycentric_lagrange_weights(blpoints_host)
        )
    blpoints = cl.array.to_device(queue, blpoints_host)
    blweights = cl.array.to_device(queue, blweights_host)

    mode_to_source_ids = None
    if kwargs.pop("use_mode_to_source_ids", False):
        mode_to_source_ids = _build_box_mode_to_source_ids(
            tree, traversal, q_order, blpoints_host, queue,
            match_tol=kwargs.pop("mode_to_source_match_tol", None),
        )
    if mode_to_source_ids is None:
        mode_to_source_ids = cl.array.arange(queue, len(tree.sources[0]), dtype=np.int32)

    axis_names = ("target_coords_x", "target_coords_y", "target_coords_z")
    if dim not in (1, 2, 3):
        raise NotImplementedError
    target_coords_kwargs = {axis_names[i]: target_points[i] for i in range(dim)}

    user_mode_ids = (
        cl.array.arange(queue, len(tree.user_source_ids), dtype=tree.user_source_ids.dtype)
        if potential_in_tree_order
        else tree.user_source_ids
    )

    lpknl_exec = _get_volume_interpolation_executor(
        queue.context, int(dim), int(q_order),
        np.dtype(potential.dtype), np.dtype(target_points[0].dtype), np.dtype(pout.dtype),
    )
    evt, _ = lpknl_exec(
        queue,
        p_out=pout,
        multiplicity=multiplicity,
        box_centers=tree.box_centers,
        box_levels=tree.box_levels,
        barycentric_lagrange_weights=blweights,
        barycentric_lagrange_points=blpoints,
        box_target_starts=tree.box_target_starts,
        box_target_counts_cumul=tree.box_target_counts_cumul,
        potential=potential,
        user_mode_ids=user_mode_ids,
        mode_to_source_ids=mode_to_source_ids,
        leaves_near_ball_starts=starts,
        leaves_near_ball_lists=lists,
        n_box_modes_expected=int(q_order**dim),
        n_points=n_points,
        root_extent=tree.root_extent,
        **target_coords_kwargs,
    )
    pout.add_event(evt)
    multiplicity.add_event(evt)
    _ensure_interpolation_target_coverage(multiplicity, queue)
    return pout / multiplicity


@lru_cache(maxsize=64)
def _get_volume_interpolation_kernel(dim, q_order, potential_dtype, coord_dtype, output_dtype):
    """Build the box-to-point barycentric interpolation Loopy kernel (cached)."""
    del potential_dtype, coord_dtype, output_dtype

    if dim == 1:
        coord_expr = "target_coords_x[target_point_id]"
        prod_expr = "basis_1d[0, mid]"
    elif dim == 2:
        coord_expr = (
            "(target_coords_x[target_point_id] if iaxis == 0 "
            "else target_coords_y[target_point_id])"
        )
        prod_expr = "basis_1d[0, mid // q_order] * basis_1d[1, mid % q_order]"
    elif dim == 3:
        coord_expr = (
            "(target_coords_x[target_point_id] if iaxis == 0 else "
            "(target_coords_y[target_point_id] if iaxis == 1 "
            "else target_coords_z[target_point_id]))"
        )
        prod_expr = (
            "basis_1d[0, mid // (q_order * q_order)] "
            "* basis_1d[1, (mid // q_order) % q_order] "
            "* basis_1d[2, mid % q_order]"
        )
    else:
        raise NotImplementedError

    import loopy

    # Hoist the 1D Lagrange basis table basis_1d[iaxis, mjd] OUT of `for mid`
    # so it is evaluated O(d * q) times per box instead of O(d * q^(d+1)) times.
    lpknl = loopy.make_kernel(
        [
            "{ [ target_point_id, iaxis ] : 0 <= target_point_id < n_points and 0 <= iaxis < dim }",
            "{ [ near_box_nr, mid, mjd, mkd ] : nearby_leaves_begin <= near_box_nr < nearby_leaves_end "
            "and 0 <= mid < n_box_modes_expected and 0 <= mjd < q_order and 0 <= mkd < q_order }",
        ],
        f"""
        for target_point_id
            <> nearby_leaves_begin = leaves_near_ball_starts[target_point_id]
            <> nearby_leaves_end   = leaves_near_ball_starts[target_point_id + 1]
            <> p_target = 0 {{id=p_target_init}}
            <> multiplicity_target = 0 {{id=mult_target_init}}

            for near_box_nr
                <> target_box_id = leaves_near_ball_lists[near_box_nr]
                <> box_level     = box_levels[target_box_id]
                <> box_mode_beg  = box_target_starts[target_box_id]
                <> n_box_modes   = box_target_counts_cumul[target_box_id]

                if n_box_modes == n_box_modes_expected
                    <> box_extent = root_extent * (1.0 / (2**box_level))
                    for iaxis
                        <> tplt_coord[iaxis] = (
                            {coord_expr} - box_centers[iaxis, target_box_id]
                        ) / box_extent + 0.5 {{id=tplt}}
                        <> denom[iaxis] = 0.0 {{id=reinit_denom}}
                        <> exact_idx[iaxis] = -1 {{id=reinit_exact}}
                    end

                    for iaxis, mjd
                        <> is_exact = (tplt_coord[iaxis] == barycentric_lagrange_points[mjd]) {{id=is_ex, dep=tplt}}
                        exact_idx[iaxis] = mjd if is_exact else exact_idx[iaxis] {{id=set_ex, dep=is_ex:reinit_exact}}
                        <> diff = 1.0 if is_exact else (tplt_coord[iaxis] - barycentric_lagrange_points[mjd]) {{id=diff, dep=is_ex}}
                        basis_1d[iaxis, mjd] = barycentric_lagrange_weights[mjd] / diff {{id=store_term, dep=diff}}
                        denom[iaxis] = denom[iaxis] + basis_1d[iaxis, mjd] {{id=denom, dep=store_term:reinit_denom}}
                    end

                    for iaxis, mkd
                        basis_1d[iaxis, mkd] = (
                            (1.0 if mkd == exact_idx[iaxis] else 0.0)
                            if exact_idx[iaxis] >= 0
                            else (basis_1d[iaxis, mkd] / denom[iaxis])
                        ) {{id=norm_basis, dep=store_term:denom:set_ex}}
                    end

                    for mid
                        <> source_id = mode_to_source_ids[box_mode_beg + mid]
                        <> mode_coeff = potential[user_mode_ids[source_id]]
                        <> prod_mode_val = {prod_expr} {{id=pmod, dep=norm_basis}}
                    end

                    p_target = p_target + sum(mid, mode_coeff * prod_mode_val) {{id=p_target_acc, dep=pmod}}
                    multiplicity_target = multiplicity_target + 1 {{id=mult_target_acc, dep=p_target_acc}}
                end
            end

            p_out[target_point_id] = p_target {{id=p_out, dep=p_target_init:p_target_acc}}
            multiplicity[target_point_id] = multiplicity_target {{id=mult_out, dep=mult_target_init:mult_target_acc}}
        end
        """,
        [
            loopy.TemporaryVariable("basis_1d", np.float64, "dim, q_order"),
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
def _get_volume_interpolation_executor(context, dim, q_order, potential_dtype, coord_dtype, output_dtype):
    """Return the cached executor of the volume interpolation kernel for *context*."""
    return _get_volume_interpolation_kernel(
        dim, q_order, potential_dtype, coord_dtype, output_dtype
    ).executor(context)
