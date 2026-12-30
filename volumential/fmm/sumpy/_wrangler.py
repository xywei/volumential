# SPDX-License-Identifier: MIT
"""``FPNDSumpyExpansionWrangler`` and default ``FPNDExpansionWrangler`` alias."""

from __future__ import annotations

import inspect
import sys
import weakref
from typing import Any

import numpy as np

import pyopencl as cl
import pyopencl.array
from pytools import memoize_method
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.fmm import SumpyExpansionWrangler
from sumpy.tools import to_complex_dtype

from volumential._runtime.device import (
    SumpyTimingFuture,
    _resolve_queue,
    inverse_id_map,
    to_host,
    tree_order_self_map,
)
from volumential.fmm._base import _FPNDWranglerBase
from volumential.fmm.driver import BoxIndexArray, FMMArray, StageResult
from volumential.fmm.list4 import _lists_cache_key, build_list4_upsampled_sources
from volumential.fmm.sumpy import (
    _downward,
    _upward_list1,
)
from volumential.fmm.sumpy._helpers import (
    _SUMPY_BASE_RUN_OPENCL_FFT,
    _clone_source_side_tree_as_targets,
    logger,
)


def _current_clone_source_side_tree_as_targets():
    pkg = sys.modules.get("volumential.fmm.sumpy")
    if pkg is not None:
        fn = getattr(pkg, "_clone_source_side_tree_as_targets", None)
        if fn is not None:
            return fn
    return _clone_source_side_tree_as_targets


class FPNDSumpyExpansionWrangler(
    _FPNDWranglerBase,
    SumpyExpansionWrangler,
):
    """Volume FMM expansion wrangler using :mod:`sumpy` for the far field and
    precomputed interaction tables for List 1 near-field interactions.
    """

    def __init__(
        self,
        tree_indep,
        queue,
        traversal,
        dtype,
        fmm_level_to_order,
        near_field_table,
        quad_order,
        potential_kind=1,
        source_extra_kwargs=None,
        kernel_extra_kwargs=None,
        self_extra_kwargs=None,
        list1_extra_kwargs=None,
        translation_classes_data=None,
        preprocessed_mpole_dtype=None,
        list4_upsampling=None,
        list4_precompute="auto",
        close_quadrature_order=None,
        p2m_quadrature_order=None,
        pde_conforming="auto",
        m2l_max_work_bytes=None,
    ):
        queue = _resolve_queue(queue, traversal, tree_indep)
        if hasattr(tree_indep, "_for_queue"):
            tree_indep = tree_indep._for_queue(queue)

        source_extra_kwargs = (
            {} if source_extra_kwargs is None else source_extra_kwargs
        )
        kernel_extra_kwargs = (
            {} if kernel_extra_kwargs is None else kernel_extra_kwargs
        )
        self_extra_kwargs = {} if self_extra_kwargs is None else self_extra_kwargs

        super().__init__(
            tree_indep,
            traversal,
            dtype,
            fmm_level_to_order,
            source_extra_kwargs=source_extra_kwargs,
            kernel_extra_kwargs=kernel_extra_kwargs,
            self_extra_kwargs=self_extra_kwargs,
            translation_classes_data=translation_classes_data,
            preprocessed_mpole_dtype=preprocessed_mpole_dtype,
        )

        # A sumpy whose FFT M2L can transform real data real-to-complex turns
        # that on by itself and then ignores preprocessed_mpole_dtype.  This
        # class's M2L keeps full complex transforms: its buffers hold as many
        # complex entries after the forward FFT as before it.
        if getattr(self, "m2l_use_real_fft", False):
            self.m2l_use_real_fft = False
            self.preprocessed_mpole_dtype = (
                to_complex_dtype(self.dtype)
                if preprocessed_mpole_dtype is None
                else np.dtype(preprocessed_mpole_dtype)
            )

        self.queue = queue
        if "target_to_source" in self.self_extra_kwargs:
            self.self_extra_kwargs = dict(self.self_extra_kwargs)
            self.self_extra_kwargs["target_to_source"] = tree_order_self_map(
                self.tree, self.self_extra_kwargs["target_to_source"], queue
            )

        self.quad_order = quad_order
        self.potential_kind = potential_kind
        self.close_quadrature_order = self._normalize_optional_quad_order(
            close_quadrature_order, quad_order, "close_quadrature_order"
        )
        self.p2m_quadrature_order = self._normalize_optional_quad_order(
            p2m_quadrature_order, quad_order, "p2m_quadrature_order"
        )
        self._list4_upsampled_device = None
        self._list4_geometry_cache = None
        self._source_upsampled_device_cache: dict[Any, Any] = {}
        self._no_exclude_target_to_source_dev: Any = None
        self._kernel_repr_cache: dict[Any, str] = {}
        self._host_level_starts_cache: dict[str, tuple[Any, np.ndarray]] = {}
        self._m2l_level_plan_cache: Any = None
        self._m2m_level_plan_cache: Any = None
        self._l2l_level_plan_cache: Any = None
        self._driver_collect_timings: bool = True
        self._last_stage_zero = False
        self._pde_accumulate_pot: Any = None
        self.list4_precompute = list4_precompute
        if m2l_max_work_bytes is not None and int(m2l_max_work_bytes) < 1:
            raise ValueError(
                f"m2l_max_work_bytes must be >= 1, got {m2l_max_work_bytes!r}"
            )
        self.m2l_max_work_bytes = (
            None if m2l_max_work_bytes is None else int(m2l_max_work_bytes)
        )

        self._init_list4_upsampling(list4_upsampling, self.tree.dimensions)
        from sumpy.kernel import LaplaceKernel

        kernels = self.tree_indep.expansion_source_kernels
        can_precompute = (
            self.tree.dimensions == 3
            and self.dtype == np.float64
            and self.list4_upsampled_q_order > self.quad_order
            and kernels is not None
            and len(kernels) == 1
            and type(kernels[0]) is LaplaceKernel
            and not self.source_extra_kwargs
        )
        if list4_precompute in (None, "auto"):
            self.list4_precompute = can_precompute
        elif isinstance(list4_precompute, bool):
            if list4_precompute and not can_precompute:
                raise ValueError(
                    "list4_precompute needs an upsampled scalar binary64 3D "
                    "Laplace source"
                )
            self.list4_precompute = list4_precompute
        else:
            raise ValueError(
                "list4_precompute must be a bool, None, or 'auto', "
                f"not {list4_precompute!r}"
            )

        self._init_nearfield_and_list4(
            near_field_table=near_field_table,
            tree=self.tree,
            traversal=traversal,
            queue=queue,
            source_extra_kwargs=source_extra_kwargs,
            kernel_extra_kwargs=kernel_extra_kwargs,
            list1_extra_kwargs=list1_extra_kwargs,
            list4_upsampling=list4_upsampling,
            assemble_mixed_screened=True,
        )

        from volumential.fmm.pde_conforming.engine import (
            PDEConformingBoxcodeEngine,
        )

        self._init_pde_conforming(
            pde_conforming, PDEConformingBoxcodeEngine, backend_label="Sumpy"
        )

    # --- Driver protocol hooks ---

    def validate_source_fields(
        self, n_fields: int, *, list1_only: bool
    ) -> None:
        """Validate source field count for Sumpy wranglers."""
        if n_fields > 1 and not list1_only:
            raise NotImplementedError(
                "multiple source fields are currently supported only with "
                "list1_only=True for Sumpy wranglers"
            )

    def prepare_driver_inputs(
        self,
        traversal: Any,
        src_weights: FMMArray,
        src_func: FMMArray,
        queue: Any,
    ) -> tuple[Any, FMMArray, FMMArray, Any]:
        """Verify source arrays are PyOpenCL device arrays."""
        assert all(isinstance(sw, cl.array.Array) for sw in src_weights)
        assert all(isinstance(sf, cl.array.Array) for sf in src_func)
        return traversal, src_weights, src_func, queue

    def can_auto_interpolate_targets(self) -> bool:
        """Return ``True``: Sumpy supports source-only target interpolation."""
        return True

    def build_source_only_context(
        self, traversal: Any, queue: Any
    ) -> tuple[Any, FPNDSumpyExpansionWrangler]:
        """Clone source-side geometry into a coincident traversal and wrangler."""
        from boxtree.array_context import (
            PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext,
        )
        from boxtree.traversal import FMMTraversalBuilder

        tree = traversal.tree
        cached = getattr(self, "_source_only_fmm_context", None)
        if (
            cached is not None
            and cached[0] is queue
            and cached[1] is not None
            and cached[1]() is tree
        ):
            return cached[2], cached[3]

        clone_fn = _current_clone_source_side_tree_as_targets()
        source_tree = clone_fn(tree, queue)
        if source_tree is None:
            raise ValueError(
                "source-only solve requires cloning source-side tree metadata to "
                "a sources_are_targets tree"
            )

        actx = BoxtreePyOpenCLArrayContext(queue)
        source_traversal, _ = FMMTraversalBuilder(actx)(actx, source_tree)

        if hasattr(self, "level_orders"):
            orders = tuple(int(o) for o in self.level_orders)

            def fmm_level_to_order(_k, _ka, _t, lev):
                return orders[min(lev, len(orders) - 1)]

        else:

            def fmm_level_to_order(_k, _ka, _t, _lev):
                return 12

        self_extra = getattr(self, "self_extra_kwargs", None)
        if self_extra is not None:
            self_extra = dict(self_extra)
            if "target_to_source" in self_extra:
                n_tgt = getattr(source_tree, "ntargets", None)
                if (
                    n_tgt is None
                    and getattr(source_tree, "targets", None) is not None
                ):
                    n_tgt = len(source_tree.targets[0])
                if n_tgt is None:
                    t2s = self_extra["target_to_source"]
                    n_tgt = (
                        int(t2s.size)
                        if hasattr(t2s, "size")
                        else len(t2s)
                        if hasattr(t2s, "__len__")
                        else len(t2s.get(queue))
                        if hasattr(t2s, "get")
                        else None
                    )
                if n_tgt is None:
                    raise ValueError(
                        "source-only tree is missing target count needed to "
                        "rebuild target_to_source"
                    )
                self_extra["target_to_source"] = np.arange(
                    int(n_tgt), dtype=np.int32
                )

        ctor_kwargs: dict[str, Any] = {
            "tree_indep": self.tree_indep,
            "queue": queue,
            "traversal": source_traversal,
            "near_field_table": self.near_field_table,
            "dtype": self.dtype,
            "fmm_level_to_order": fmm_level_to_order,
            "quad_order": self.quad_order,
            "potential_kind": getattr(self, "potential_kind", 1),
            "source_extra_kwargs": getattr(self, "source_extra_kwargs", None),
            "kernel_extra_kwargs": getattr(self, "kernel_extra_kwargs", None),
            "self_extra_kwargs": self_extra,
            "list1_extra_kwargs": getattr(self, "list1_extra_kwargs", None),
        }

        try:
            params = inspect.signature(type(self).__init__).parameters
        except (TypeError, ValueError):
            params = {}
        accepts_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        for attr in (
            "translation_classes_data",
            "preprocessed_mpole_dtype",
            "list4_upsampling",
            "list4_precompute",
            "close_quadrature_order",
            "p2m_quadrature_order",
            "m2l_max_work_bytes",
        ):
            val = getattr(self, attr, None)
            if val is not None and (accepts_varkw or attr in params):
                ctor_kwargs[attr] = val
        if accepts_varkw or "pde_conforming" in params:
            if hasattr(self, "_pde_conforming_arg"):
                ctor_kwargs["pde_conforming"] = self._pde_conforming_arg
            elif hasattr(self, "pde_conforming"):
                pde_val = self.pde_conforming
                ctor_kwargs["pde_conforming"] = (
                    False if pde_val is None else pde_val
                )

        source_wrangler = type(self)(**ctor_kwargs)
        try:
            tree_ref: weakref.ref[Any] | None = weakref.ref(tree)
        except TypeError:
            tree_ref = None
        self._source_only_fmm_context = (
            queue,
            tree_ref,
            source_traversal,
            source_wrangler,
        )
        return source_traversal, source_wrangler

    def wrap_direct_p2p_output(self, p2p_out: Any) -> FMMArray:
        """Wrap direct P2P outputs as a 1D object array matching Sumpy stages."""
        return obj_array_1d(list(p2p_out))

    # --- Data vector utilities ---

    @property
    def _actx(self):
        return self.tree_indep._setup_actx

    @property
    @memoize_method
    def tree_level_start_box_nrs(self) -> np.ndarray:
        """Return host ``level_start_box_nrs`` promoted to ``int64``.

        Prevents 32-bit signed integer overflow in Sumpy's
        ``build_csr_level_starts`` and M2L work-buffer allocation when
        ``tree.box_id_dtype`` is ``int32`` and per-level expansion buffers
        exceed 2 GiB.
        """
        assert self.tree.level_start_box_nrs is not None
        return np.asarray(
            self._actx.to_numpy(self.tree.level_start_box_nrs), dtype=np.int64
        )

    def m2l_preproc_mpole_expansion_zeros(self, actx, template_ary):
        """Allocate per-level preprocessed M2L buffers with Python ``int`` shapes."""
        level_starts = self.m2l_preproc_mpole_expansions_level_starts()
        result = []
        for level in range(self.tree.nlevels):
            expn_start, expn_stop = level_starts[level : level + 2]
            box_start, box_stop = self.tree_level_start_box_nrs[level : level + 2]
            n_entries = int(expn_stop) - int(expn_start)
            n_boxes = int(box_stop) - int(box_start)
            exprs_level = actx.np.zeros(
                n_entries,
                dtype=self.preprocessed_mpole_dtype,
            ).reshape(n_boxes, -1)
            result.append(exprs_level)
        return result

    m2l_work_array_zeros = m2l_preproc_mpole_expansion_zeros

    def _host_level_starts(self, key: str, ary: Any) -> np.ndarray:
        """Return cached host ``int64`` level-start offsets for *ary*.

        Avoids blocking device-to-host ``actx.to_numpy`` round-trips on every
        warm FMM solve when passed the same frozen traversal array.
        """
        if isinstance(ary, np.ndarray):
            return np.asarray(ary, dtype=np.int64)
        cached = self._host_level_starts_cache.get(key)
        if cached is not None and cached[0] is ary:
            return cached[1]
        host = np.asarray(self._actx.to_numpy(ary), dtype=np.int64)
        self._host_level_starts_cache[key] = (ary, host)
        return host

    def run_opencl_fft(
        self,
        actx,
        input_vec,
        inverse: bool = False,
        wait_for=None,
        n: int | None = None,
    ):
        """Run OpenCL FFT using cached compiled executors and Python ``int`` shapes.

        The transforms are complex-to-complex.  *n*, the output length newer
        :mod:`sumpy` passes for its complex-to-real inverse, must therefore be
        the length of *input_vec*'s last axis.

        Loopy's generated FFT invoker computes ``itemsize * Nbatch0 * n_fft``
        using the element type of ``input_vec.shape``; when ``shape`` holds
        ``np.int32`` scalars from ``box_id_dtype``, buffers >= 2 GiB overflow
        32-bit signed arithmetic and fail in ``DeferredAllocator``.

        When the :mod:`loopy` FFT backend is active, dispatches through a
        cached :meth:`loopy.TranslationUnit.executor` keyed by
        ``(context, n_fft, n_batch_dims, dtype, inverse)`` rather than calling
        ``TranslationUnit.__call__`` uncached on every FMM pass.
        """
        if n is not None and n != input_vec.shape[-1]:
            raise ValueError(
                f"complex FFT of length {input_vec.shape[-1]} cannot return "
                f"length {n}"
            )
        if any(type(dim) is not int for dim in input_vec.shape):
            input_vec = input_vec.reshape(
                tuple(int(dim) for dim in input_vec.shape)
            )
        if SumpyExpansionWrangler.run_opencl_fft is not _SUMPY_BASE_RUN_OPENCL_FFT:
            return SumpyExpansionWrangler.run_opencl_fft(
                self, actx, input_vec, inverse=bool(inverse), wait_for=wait_for
            )
        from sumpy.tools import get_native_event

        resolve_fn = getattr(self.tree_indep, "_resolve_fft_backend", None)
        if resolve_fn is None:
            return SumpyExpansionWrangler.run_opencl_fft(
                self, actx, input_vec, inverse=bool(inverse), wait_for=wait_for
            )
        backend = resolve_fn(actx.queue)
        if getattr(backend, "name", "").lower() == "loopy":
            executor = self.tree_indep.loopy_fft_executor(
                actx,
                n_fft=int(input_vec.shape[-1]),
                n_batch_dims=len(input_vec.shape) - 1,
                dtype=np.dtype(input_vec.dtype),
                inverse=bool(inverse),
            )
            exec_kwargs: dict[str, Any] = {"y": input_vec}
            if wait_for:
                exec_kwargs["wait_for"] = wait_for
            allocator = getattr(actx, "allocator", None)
            if allocator is not None:
                exec_kwargs["allocator"] = allocator
            evt, output_dict = executor(actx.queue, **exec_kwargs)
            result = output_dict["x"]
            native_evt = get_native_event(evt)
            input_vec.add_event(native_evt)
            result.add_event(native_evt)
            return result

        from sumpy.tools import run_opencl_fft as _sumpy_run_opencl_fft

        app = self.tree_indep.vkfft_app(
            actx,
            shape=tuple(int(d) for d in input_vec.shape),
            dtype=np.dtype(input_vec.dtype),
            inverse=bool(inverse),
            backend=backend,
        )
        evt, result = _sumpy_run_opencl_fft(
            actx, app, input_vec, inverse=bool(inverse), wait_for=wait_for
        )
        native_evt = get_native_event(evt)
        input_vec.add_event(native_evt)
        result.add_event(native_evt)
        return result

    def multipole_expansion_zeros(self, actx=None) -> FMMArray:
        """Return zeroed multipole-expansion storage."""
        return SumpyExpansionWrangler.multipole_expansion_zeros(
            self, self._actx if actx is None else actx
        )

    def local_expansion_zeros(self, actx=None) -> FMMArray:
        """Return zeroed local-expansion storage."""
        return SumpyExpansionWrangler.local_expansion_zeros(
            self, self._actx if actx is None else actx
        )

    def output_zeros(self, actx=None) -> FMMArray:
        """Return zeroed potential storage."""
        return SumpyExpansionWrangler.output_zeros(
            self, self._actx if actx is None else actx
        )

    def reorder_sources(self, source_array: FMMArray) -> FMMArray:
        """Return *source_array*, given in user order, in tree source order."""
        return SumpyExpansionWrangler.reorder_sources(self, source_array)

    def reorder_targets(self, target_array: FMMArray) -> FMMArray:
        """Return *target_array* permuted by the tree's target ordering."""
        if not hasattr(self, "_user_target_ids"):
            self._user_target_ids = inverse_id_map(
                self.queue, self.tree.sorted_target_ids
            )
        return target_array.with_queue(self.queue)[self._user_target_ids]

    def reorder_potentials(self, potentials: FMMArray) -> FMMArray:
        """Return *potentials*, given in tree order, in user target order."""
        return SumpyExpansionWrangler.reorder_potentials(self, potentials)

    def finalize_potentials(self, potentials: FMMArray) -> FMMArray:
        """Apply :mod:`sumpy`'s global scaling to reordered *potentials*."""
        return SumpyExpansionWrangler.finalize_potentials(
            self, self._actx, potentials
        )

    def _start_stage_timing(self):
        if not getattr(self, "_driver_collect_timings", True):
            return None
        return cl.enqueue_marker(self.queue)

    def _stage_timing(self, start_marker) -> SumpyTimingFuture | None:
        if start_marker is None:
            return None
        end_marker = cl.enqueue_marker(self.queue)
        return SumpyTimingFuture(
            self.queue, [], markers=(start_marker, end_marker)
        )

    def _timed_sumpy_stage(self, method, *args) -> StageResult:
        timing_start = self._start_stage_timing()
        return method(self, self._actx, *args), self._stage_timing(timing_start)

    @staticmethod
    def _normalize_optional_quad_order(
        order: Any, quad_order: int, name: str
    ) -> int | None:
        if order is None:
            return None
        if isinstance(order, bool) or not isinstance(order, (int, np.integer)):
            raise TypeError(
                f"{name} must be an integer >= quad_order ({quad_order}), "
                f"got {order!r}"
            )
        val = int(order)
        if val < int(quad_order):
            raise ValueError(
                f"{name} must be >= quad_order ({quad_order}), got {val}"
            )
        return val

    def _get_upsampled_source_device_payload(
        self, lists: BoxIndexArray, fine_q_order: int | None
    ):
        """Build and cache device-resident upsampled sources for *lists*."""
        if (
            fine_q_order is None
            or fine_q_order <= self.quad_order
            or int(lists.size) == 0
        ):
            return None
        reason = self._list4_upsampling_unsupported_reason()
        if reason is not None:
            logger.info(
                "Source box upsampling (order=%d) skipped: %s",
                fine_q_order,
                reason,
            )
            return None
        key = (_lists_cache_key(lists), int(fine_q_order))
        cached = self._source_upsampled_device_cache.get(key)
        if cached is not None:
            return cached

        def gather_coordinates(sources, indices):
            gather_dev = cl.array.to_device(self.queue, indices.reshape(-1))
            return np.stack(
                [
                    axis.with_queue(self.queue)[gather_dev]
                    .get()
                    .reshape(indices.shape)
                    for axis in sources
                ]
            )

        tree = self.tree
        upsampled, build_reason = build_list4_upsampled_sources(
            lists=to_host(self.queue, lists),
            sources=tree.sources,
            gather_coordinates=gather_coordinates,
            box_centers=to_host(self.queue, tree.box_centers),
            box_levels=to_host(self.queue, tree.box_levels),
            root_extent=tree.root_extent,
            box_source_starts=to_host(self.queue, tree.box_source_starts),
            box_source_counts_nonchild=to_host(
                self.queue, tree.box_source_counts_nonchild
            ),
            q_order=self.quad_order,
            fine_q_order=int(fine_q_order),
            compute_fine_sources=True,
        )
        if upsampled is None or len(upsampled.source_boxes) == 0:
            if upsampled is None:
                logger.warning(
                    "Source box upsampling (order=%d) fell back to coarse "
                    "quadrature: %s",
                    fine_q_order,
                    build_reason,
                )
            return None

        queue = self.queue
        payload = (
            upsampled,
            cl.array.to_device(queue, upsampled.gather),
            cl.array.to_device(queue, upsampled.matrix),
            {
                "sources": obj_array_1d(
                    [
                        cl.array.to_device(queue, upsampled.sources[i])
                        for i in range(upsampled.sources.shape[0])
                    ]
                ),
                "box_source_starts": cl.array.to_device(
                    queue, upsampled.box_source_starts
                ),
                "box_source_counts_nonchild": cl.array.to_device(
                    queue, upsampled.box_source_counts_nonchild
                ),
            },
        )
        if len(self._source_upsampled_device_cache) >= 8:
            self._source_upsampled_device_cache.clear()
        self._source_upsampled_device_cache[key] = payload
        return payload

    # --- Upward pass ---

    def _form_multipoles_sumpy_cached(
        self,
        actx: Any,
        level_start_source_box_nrs: BoxIndexArray,
        source_boxes: BoxIndexArray,
        src_weights: FMMArray,
    ) -> FMMArray:
        """Run Sumpy P2M with cached host level starts (no per-solve host sync)."""
        return _upward_list1.form_multipoles_sumpy_cached(
            self,
            actx,
            level_start_source_box_nrs,
            source_boxes,
            src_weights,
        )

    def form_multipoles(
        self,
        level_start_source_box_nrs: BoxIndexArray,
        source_boxes: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """P2M: form multipole expansions in *source_boxes*."""
        if (
            self._pde_conforming_active()
            and self._pde_conforming_engine is not None
            and (
                self.p2m_quadrature_order is None
                or self.p2m_quadrature_order <= self.quad_order
            )
            and level_start_source_box_nrs
            is self.traversal.level_start_source_box_nrs
            and source_boxes is self.traversal.source_boxes
        ):
            return self._pde_conforming_engine.form_multipoles(
                level_start_source_box_nrs, source_boxes, src_weights
            )
        return self._timed_sumpy_stage(
            getattr(
                type(self),
                "_form_multipoles_sumpy_cached",
                FPNDSumpyExpansionWrangler._form_multipoles_sumpy_cached,
            ),
            level_start_source_box_nrs,
            source_boxes,
            src_weights,
        )

    def _coarsen_multipoles_cached(
        self,
        actx: Any,
        level_start_source_parent_box_nrs: BoxIndexArray,
        source_parent_boxes: BoxIndexArray,
        mpoles: FMMArray,
    ) -> FMMArray:
        """Run Sumpy M2M with cached host level starts and per-level slices."""
        return _upward_list1.coarsen_multipoles_cached(
            self,
            actx,
            level_start_source_parent_box_nrs,
            source_parent_boxes,
            mpoles,
        )

    def coarsen_multipoles(
        self,
        level_start_source_parent_box_nrs: BoxIndexArray,
        source_parent_boxes: BoxIndexArray,
        mpoles: FMMArray,
    ) -> StageResult:
        """M2M: accumulate child multipole expansions into their parents."""
        return self._timed_sumpy_stage(
            getattr(
                type(self),
                "_coarsen_multipoles_cached",
                FPNDSumpyExpansionWrangler._coarsen_multipoles_cached,
            ),
            level_start_source_parent_box_nrs,
            source_parent_boxes,
            mpoles,
        )

    # --- List 1 near-field evaluation ---

    def eval_direct_single_out_kernel(
        self,
        out_pot: FMMArray,
        out_kernel,
        target_boxes: BoxIndexArray,
        neighbor_source_boxes_starts: BoxIndexArray,
        neighbor_source_boxes_lists: BoxIndexArray,
        mode_coefs: FMMArray,
        near_field_tables=None,
        list1_extra_kwargs=None,
    ) -> tuple[FMMArray, object]:
        """Near-field (List 1) contribution to *out_pot* for one target kernel."""
        return _upward_list1.eval_direct_single_out_kernel(
            self,
            out_pot,
            out_kernel,
            target_boxes,
            neighbor_source_boxes_starts,
            neighbor_source_boxes_lists,
            mode_coefs,
            near_field_tables=near_field_tables,
            list1_extra_kwargs=list1_extra_kwargs,
        )

    def eval_direct(
        self,
        target_boxes: BoxIndexArray,
        neighbor_source_boxes_starts: BoxIndexArray,
        neighbor_source_boxes_lists: BoxIndexArray,
        mode_coefs: FMMArray,
    ) -> StageResult:
        """Near-field stage: PDE-conforming compressed List 1 or table pass."""
        return _upward_list1.eval_direct(
            self,
            target_boxes,
            neighbor_source_boxes_starts,
            neighbor_source_boxes_lists,
            mode_coefs,
        )

    def eval_direct_batch(
        self,
        target_boxes: BoxIndexArray,
        neighbor_source_boxes_starts: BoxIndexArray,
        neighbor_source_boxes_lists: BoxIndexArray,
        mode_coefs_batch: Any,
        *,
        rhs_axis: int = 0,
    ) -> StageResult:
        """Batched multi-RHS List 1 via PDE-conforming or table GEMM kernels."""
        return _upward_list1.eval_direct_batch(
            self,
            target_boxes,
            neighbor_source_boxes_starts,
            neighbor_source_boxes_lists,
            mode_coefs_batch,
            rhs_axis=rhs_axis,
        )

    # --- Downward pass ---

    def _resolve_m2l_max_work_bytes(self) -> int:
        """Return per-buffer M2L workspace byte budget for preprocessed/FFT M2L."""
        return _downward.resolve_m2l_max_work_bytes(self)

    def _multipole_to_local_chunked(
        self,
        actx: Any,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        mpole_exps: FMMArray,
    ) -> FMMArray:
        """Level-by-level (and target-chunked on huge levels) preprocessed M2L."""
        return _downward.multipole_to_local_chunked(
            self,
            actx,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            mpole_exps,
        )

    def multipole_to_local(
        self,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        src_box_starts: BoxIndexArray,
        src_box_lists: BoxIndexArray,
        mpole_exps: FMMArray,
    ) -> StageResult:
        """M2L: translate List 2 multipole expansions into local expansions."""
        if (
            self.tree_indep.m2l_translation.use_preprocessing
            and self.supports_translation_classes
        ):
            return self._timed_sumpy_stage(
                getattr(
                    type(self),
                    "_multipole_to_local_chunked",
                    FPNDSumpyExpansionWrangler._multipole_to_local_chunked,
                ),
                level_start_target_box_nrs,
                target_boxes,
                src_box_starts,
                src_box_lists,
                mpole_exps,
            )
        return self._timed_sumpy_stage(
            SumpyExpansionWrangler.multipole_to_local,
            level_start_target_box_nrs,
            target_boxes,
            src_box_starts,
            src_box_lists,
            mpole_exps,
        )

    def eval_multipoles(
        self,
        target_boxes_by_source_level: BoxIndexArray,
        source_boxes_by_level: BoxIndexArray,
        mpole_exps: FMMArray,
    ) -> StageResult:
        """M2P: evaluate List 3 multipole expansions at targets."""
        if all(len(tb) == 0 for tb in target_boxes_by_source_level):
            timing_start = self._start_stage_timing()
            self._last_stage_zero = True
            out = (
                None
                if getattr(self, "_driver_skip_empty_stage_alloc", False)
                else self.output_zeros(self._actx)
            )
            return out, self._stage_timing(timing_start)
        self._last_stage_zero = False
        return self._timed_sumpy_stage(
            SumpyExpansionWrangler.eval_multipoles,
            target_boxes_by_source_level,
            source_boxes_by_level,
            mpole_exps,
        )

    def form_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """P2L: form local expansions from List 4 sources."""
        return _downward.form_locals(
            self,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            starts,
            lists,
            src_weights,
        )

    def _refine_locals_cached(
        self,
        actx: Any,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> FMMArray:
        """Run Sumpy L2L with cached host level starts and per-level slices."""
        return _downward.refine_locals_cached(
            self,
            actx,
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            local_exps,
        )

    def refine_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """L2L: push each parent's local expansion down to its children."""
        return self._timed_sumpy_stage(
            getattr(
                type(self),
                "_refine_locals_cached",
                FPNDSumpyExpansionWrangler._refine_locals_cached,
            ),
            level_start_target_or_target_parent_box_nrs,
            target_or_target_parent_boxes,
            local_exps,
        )

    def _eval_locals_sumpy_cached(
        self,
        actx: Any,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> FMMArray:
        """Run Sumpy L2P with cached host level starts (no per-solve host sync)."""
        return _downward.eval_locals_sumpy_cached(
            self,
            actx,
            level_start_target_box_nrs,
            target_boxes,
            local_exps,
        )

    def eval_locals(
        self,
        level_start_target_box_nrs: BoxIndexArray,
        target_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """L2P: evaluate local expansions at targets."""
        if (
            self._pde_conforming_active()
            and self._pde_conforming_engine is not None
            and level_start_target_box_nrs
            is self.traversal.level_start_target_box_nrs
            and target_boxes is self.traversal.target_boxes
        ):
            out_pot = self._pde_accumulate_pot
            self._pde_accumulate_pot = None
            return self._pde_conforming_engine.eval_locals(
                level_start_target_box_nrs,
                target_boxes,
                local_exps,
                out_pot=out_pot,
            )
        return self._timed_sumpy_stage(
            getattr(
                type(self),
                "_eval_locals_sumpy_cached",
                FPNDSumpyExpansionWrangler._eval_locals_sumpy_cached,
            ),
            level_start_target_box_nrs,
            target_boxes,
            local_exps,
        )

    def eval_direct_p2p(
        self,
        target_boxes: BoxIndexArray,
        source_box_starts: BoxIndexArray,
        source_box_lists: BoxIndexArray,
        src_weights: FMMArray,
    ) -> StageResult:
        """Evaluate close-list interactions directly via P2P."""
        return _downward.eval_direct_p2p(
            self,
            target_boxes,
            source_box_starts,
            source_box_lists,
            src_weights,
        )


class FPNDExpansionWrangler(FPNDSumpyExpansionWrangler):
    """Default volume FMM expansion wrangler."""
