# SPDX-License-Identifier: MIT
"""Drive the two-pass volume FMM with table-driven List 1."""

import inspect
import logging
import os
from dataclasses import replace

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


from volumential.wranglers import (
    FPNDFMMLibExpansionWrangler,
    FPNDSumpyExpansionWrangler,
)
from volumential.expansion_wrangler_interface import ExpansionWranglerInterface
from volumential.mesh.interpolation import interpolate_volume_potential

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
            from volumential._runtime.device import direct_self_map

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


