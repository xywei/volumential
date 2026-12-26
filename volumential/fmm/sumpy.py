# SPDX-License-Identifier: MIT
"""The sumpy-based ``fpnd`` expansion wrangler.

``fpnd`` means: Far field by Particle approximation, Near field Directly from
precomputed interaction tables. This module owns the :mod:`sumpy` wrangler,
its tree-independent data container, and the default aliases
:class:`FPNDExpansionWrangler` and :class:`FPNDTreeIndependentDataForWrangler`.
"""

from __future__ import annotations

from dataclasses import replace
import inspect
import logging
import os
from typing import Any

import numpy as np
import pyopencl as cl
import pyopencl.array
from pytools import memoize_method
from pytools.obj_array import new_1d as obj_array_1d
from sumpy.array_context import PyOpenCLArrayContext
from sumpy.fmm import (
    SumpyExpansionWrangler,
    SumpyTreeIndependentDataForWrangler,
)
from sumpy.tools import to_complex_dtype

from volumential._runtime.device import (
    SumpyTimingFuture,
    _resolve_queue,
    inverse_id_map,
    to_host,
    tree_order_self_map,
)
from volumential._runtime.tensor_ops import gather_boxes, scatter_boxes
from volumential.fmm._base import _FPNDWranglerBase
from volumential.fmm.driver import (
    BoxIndexArray,
    FMMArray,
    StageResult,
    TreeIndependentDataForWranglerInterface,
)
from volumential.fmm.list4 import (
    _lists_cache_key,
    apply_geometry_groups,
    build_geometry_groups,
    build_list4_upsampled_sources,
)
from volumential.kernels.symmetry import (
    _derive_source_kernels_from_target_kernels,
    _target_kernels_include_source_derivatives,
)
from volumential.tables.list1 import apply_list1_tables, apply_list1_tables_batch

logger = logging.getLogger(__name__)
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


class FPNDSumpyTreeIndependentDataForWrangler(
    TreeIndependentDataForWranglerInterface, SumpyTreeIndependentDataForWrangler
):
    """Reusable tree-independent state for :class:`FPNDSumpyExpansionWrangler`.

    Decouples generated :mod:`sumpy` translation units and expansion factories
    from ephemeral :class:`pyopencl.CommandQueue` instances.
    """

    def __init__(
        self,
        cl_context,
        multipole_expansion_factory,
        local_expansion_factory,
        target_kernels,
        exclude_self=True,
        use_rscale=None,
        strength_usage=None,
        source_kernels=None,
        queue=None,
    ):
        target_has_source_derivatives = (
            _target_kernels_include_source_derivatives(target_kernels)
        )
        expansion_source_kernels = source_kernels
        if source_kernels is None:
            expansion_source_kernels = (
                _derive_source_kernels_from_target_kernels(
                    target_kernels,
                    require_single=not target_has_source_derivatives,
                )
            )
            if not target_has_source_derivatives:
                source_kernels = expansion_source_kernels

        owns_private_queue = queue is None
        if queue is None:
            queue = cl.CommandQueue(cl_context)
        actx = PyOpenCLArrayContext(queue)
        super_kwargs: dict[str, Any] = dict(
            target_kernels=target_kernels,
            exclude_self=exclude_self,
            strength_usage=strength_usage,
            source_kernels=source_kernels,
        )
        if use_rscale is not None:
            super_kwargs["use_rscale"] = use_rscale

        super().__init__(
            actx,
            multipole_expansion_factory,
            local_expansion_factory,
            **super_kwargs,
        )
        self.expansion_source_kernels = expansion_source_kernels
        self._owns_private_queue = owns_private_queue
        self._context_clones: dict[int, tuple[cl.Context, Any]] = {}
        self._fft_backend_cache: dict[tuple[Any, ...], Any] = {}
        self._loopy_fft_executor_cache: dict[tuple[Any, ...], Any] = {}
        self._vkfft_app_cache: dict[tuple[Any, ...], Any] = {}

    def _resolve_fft_backend(self, queue: cl.CommandQueue) -> Any:
        """Resolve and cache the :mod:`sumpy` FFT backend for *queue*."""
        explicit = getattr(self, "fft_backend", None)
        if explicit is not None:
            return explicit
        env_val = os.environ.get("SUMPY_FFT_BACKEND") or ""
        key = (
            queue.context,
            queue.device,
            int(getattr(queue, "properties", 0)),
            env_val,
        )
        backend = self._fft_backend_cache.get(key)
        if backend is None:
            from sumpy.tools import _get_fft_backend

            backend = _get_fft_backend(queue)
            self._fft_backend_cache[key] = backend
        return backend

    def loopy_fft_executor(
        self,
        actx: Any,
        n_fft: int,
        n_batch_dims: int,
        dtype: np.dtype[Any],
        inverse: bool,
    ) -> Any:
        """Return a cached compiled :mod:`loopy` FFT executor for *actx*.

        Because ``sumpy.tools.loopy_fft`` parameterizes batch axes as runtime
        loop bounds, a single compiled executor is shared across all FMM levels
        and chunk sizes with the same ``(n_fft, n_batch_dims, dtype, inverse)``,
        avoiding ``loopy.diagnostic.DirectCallUncachedWarning`` and
        per-solve OpenCL program rebuilds.
        """
        np_dtype = np.dtype(dtype)
        key = (
            actx.context,
            int(n_fft),
            int(n_batch_dims),
            np_dtype,
            bool(inverse),
        )
        executor = self._loopy_fft_executor_cache.get(key)
        if executor is None:
            from sumpy.tools import loopy_fft

            t_unit = loopy_fft(
                int(n_fft),
                n_batch_dims=int(n_batch_dims),
                inverse=bool(inverse),
                complex_dtype=np_dtype.type,
            )
            if hasattr(actx, "transform_loopy_program"):
                t_unit = actx.transform_loopy_program(t_unit)
            executor = t_unit.executor(actx.context)
            self._loopy_fft_executor_cache[key] = executor
        return executor

    def vkfft_app(
        self,
        actx: Any,
        shape: tuple[int, ...],
        dtype: np.dtype[Any],
        inverse: bool,
        backend: Any,
    ) -> Any:
        """Return a cached VkFFT app for ``(shape, dtype, inverse)`` on *actx*."""
        np_dtype = np.dtype(dtype)
        key = (actx.context, actx.queue, shape, np_dtype, bool(inverse), backend)
        app = self._vkfft_app_cache.get(key)
        if app is None:
            from sumpy.tools import get_opencl_fft_app

            sig = inspect.signature(get_opencl_fft_app)
            if "backend" in sig.parameters:
                app = get_opencl_fft_app(
                    actx,
                    shape=shape,
                    dtype=np_dtype,
                    inverse=bool(inverse),
                    backend=backend,
                )
            else:
                app = get_opencl_fft_app(actx, shape, np_dtype, bool(inverse))
            self._vkfft_app_cache[key] = app
        return app

    @memoize_method
    def m2l_preproc_postproc_nexprs(self, order: int) -> tuple[int, int]:
        """Return cached ``(n_preproc, n_postproc)`` M2L buffer widths for *order*."""
        mpole_expn = self.multipole_expansion(order)
        local_expn = self.local_expansion(order)
        m2l_trans = local_expn.m2l_translation
        return (
            int(m2l_trans.preprocess_multipole_nexprs(local_expn, mpole_expn)),
            int(m2l_trans.postprocess_local_nexprs(local_expn, mpole_expn)),
        )

    def _for_queue(self, queue):
        setup_queue = getattr(self._setup_actx, "queue", None)
        if queue is None or setup_queue is queue:
            return self

        if setup_queue is not None and setup_queue.context == queue.context:
            if getattr(self, "_owns_private_queue", False):
                self._setup_actx = PyOpenCLArrayContext(queue)
                self._owns_private_queue = False
            return self

        ctx_key = id(queue.context)
        cached = self._context_clones.get(ctx_key)
        if cached is not None and cached[0] == queue.context:
            return cached[1]

        ctor_kwargs: dict[str, Any] = dict(
            exclude_self=self.exclude_self,
            strength_usage=self.strength_usage,
            source_kernels=self.source_kernels,
            queue=queue,
        )
        use_rscale = getattr(self, "use_rscale", None)
        if use_rscale is not None:
            ctor_kwargs["use_rscale"] = use_rscale

        tree_indep = type(self)(
            queue.context,
            self.multipole_expansion_factory,
            self.local_expansion_factory,
            self.target_kernels,
            **ctor_kwargs,
        )
        self._context_clones[ctx_key] = (queue.context, tree_indep)
        return tree_indep

    def get_wrangler(
        self,
        queue,
        traversal,
        dtype,
        fmm_level_to_order,
        source_extra_kwargs=None,
        kernel_extra_kwargs=None,
        self_extra_kwargs=None,
        *args,
        **kwargs,
    ) -> FPNDSumpyExpansionWrangler:
        """Build a queue-bound :class:`FPNDSumpyExpansionWrangler` for *traversal*."""
        tree_indep = self._for_queue(queue)

        return FPNDSumpyExpansionWrangler(
            tree_indep=tree_indep,
            queue=queue,
            traversal=traversal,
            *args,
            dtype=dtype,
            fmm_level_to_order=fmm_level_to_order,
            source_extra_kwargs=source_extra_kwargs,
            kernel_extra_kwargs=kernel_extra_kwargs,
            self_extra_kwargs=self_extra_kwargs,
            **kwargs,
        )

    @memoize_method
    def p2m(self, tgt_order: int):
        """Return :mod:`sumpy`'s point-to-multipole translation for *tgt_order*."""
        from sumpy.p2e import P2EFromSingleBox

        return P2EFromSingleBox(
            kernels=self.expansion_source_kernels,
            expansion=self.multipole_expansion(tgt_order),
            strength_usage=self.strength_usage,
            name="p2m",
        )

    @memoize_method
    def p2l(self, tgt_order: int):
        """Return :mod:`sumpy`'s point-to-local translation for *tgt_order*."""
        from sumpy.p2e import P2EFromCSR

        return P2EFromCSR(
            kernels=self.expansion_source_kernels,
            expansion=self.local_expansion(tgt_order),
            strength_usage=self.strength_usage,
            name="p2l",
        )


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

        source_extra_kwargs = {} if source_extra_kwargs is None else source_extra_kwargs
        kernel_extra_kwargs = {} if kernel_extra_kwargs is None else kernel_extra_kwargs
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
        """Return ``True``: Sumpy wranglers support source-only target interpolation."""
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
                        "source-only tree is missing target count needed to rebuild target_to_source"
                    )
                self_extra["target_to_source"] = np.arange(
                    int(n_tgt), dtype=np.int32
                )

        ctor_kwargs: dict[str, Any] = dict(
            tree_indep=self.tree_indep,
            queue=queue,
            traversal=source_traversal,
            near_field_table=self.near_field_table,
            dtype=self.dtype,
            fmm_level_to_order=fmm_level_to_order,
            quad_order=self.quad_order,
            potential_kind=getattr(self, "potential_kind", 1),
            source_extra_kwargs=getattr(self, "source_extra_kwargs", None),
            kernel_extra_kwargs=getattr(self, "kernel_extra_kwargs", None),
            self_extra_kwargs=self_extra,
            list1_extra_kwargs=getattr(self, "list1_extra_kwargs", None),
        )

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
        self._source_only_fmm_context = (
            queue,
            id(tree),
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
        mpoles = self.multipole_expansion_zeros(actx)
        level_starts = self._host_level_starts(
            "p2m_level_starts", level_start_source_box_nrs
        )
        kwargs = dict(self.extra_kwargs)
        p2m_strengths = src_weights
        upsampled_payload = self._get_upsampled_source_device_payload(
            source_boxes, self.p2m_quadrature_order
        )
        if upsampled_payload is not None:
            upsampled, gather, matrix, source_kwargs = upsampled_payload
            upsampled_weights = [
                upsampled.upsample_device(actx, weights, gather, matrix)
                for weights in src_weights
            ]
            if isinstance(src_weights, np.ndarray):
                upsampled_weights = obj_array_1d(upsampled_weights)
            p2m_strengths = upsampled_weights
            kwargs.update(source_kwargs)
        else:
            kwargs.update(self.box_source_list_kwargs())
        for lev in range(self.tree.nlevels):
            start = int(level_starts[lev])
            stop = int(level_starts[lev + 1])
            if start == stop:
                continue
            p2m = self.tree_indep.p2m(self.level_orders[lev])
            level_start_ibox, mpoles_view = self.multipole_expansions_view(
                mpoles, lev
            )
            mpoles_res = p2m(
                actx,
                source_boxes=source_boxes[start:stop],
                centers=self.tree.box_centers,
                strengths=p2m_strengths,
                tgt_expansions=mpoles_view,
                tgt_base_ibox=level_start_ibox,
                rscale=self.level_to_rscale(lev),
                **kwargs,
            )
            assert mpoles_res is mpoles_view
        return mpoles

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
            FPNDSumpyExpansionWrangler._form_multipoles_sumpy_cached,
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
        cache = self._m2m_level_plan_cache
        if (
            cache is None
            or cache[0] is not level_start_source_parent_box_nrs
            or cache[1] is not source_parent_boxes
        ):
            level_starts = self._host_level_starts(
                "m2m_level_starts", level_start_source_parent_box_nrs
            )
            plan: list[tuple[int, int, Any, Any, float, float]] = []
            for source_level in range(self.tree.nlevels - 1, 2, -1):
                target_level = source_level - 1
                start = int(level_starts[target_level])
                stop = int(level_starts[target_level + 1])
                if start == stop:
                    continue
                m2m = self.tree_indep.m2m(
                    self.level_orders[source_level],
                    self.level_orders[target_level],
                )
                plan.append(
                    (
                        source_level,
                        target_level,
                        m2m,
                        source_parent_boxes[start:stop],
                        self.level_to_rscale(source_level),
                        self.level_to_rscale(target_level),
                    )
                )
            cache = (
                level_start_source_parent_box_nrs,
                source_parent_boxes,
                plan,
            )
            self._m2m_level_plan_cache = cache

        box_child_ids = self.tree.box_child_ids
        box_centers = self.tree.box_centers
        kernel_extra = self.kernel_extra_kwargs
        for (
            source_level,
            target_level,
            m2m,
            tgt_boxes_slice,
            src_rscale,
            tgt_rscale,
        ) in cache[2]:
            source_level_start_ibox, source_mpoles_view = (
                self.multipole_expansions_view(mpoles, source_level)
            )
            target_level_start_ibox, target_mpoles_view = (
                self.multipole_expansions_view(mpoles, target_level)
            )
            mpoles_res = m2m(
                actx,
                src_expansions=source_mpoles_view,
                src_base_ibox=source_level_start_ibox,
                tgt_expansions=target_mpoles_view,
                tgt_base_ibox=target_level_start_ibox,
                target_boxes=tgt_boxes_slice,
                box_child_ids=box_child_ids,
                centers=box_centers,
                src_rscale=src_rscale,
                tgt_rscale=tgt_rscale,
                **kernel_extra,
            )
            assert mpoles_res is target_mpoles_view
        return mpoles

    def coarsen_multipoles(
        self,
        level_start_source_parent_box_nrs: BoxIndexArray,
        source_parent_boxes: BoxIndexArray,
        mpoles: FMMArray,
    ) -> StageResult:
        """M2M: accumulate child multipole expansions into their parents."""
        return self._timed_sumpy_stage(
            FPNDSumpyExpansionWrangler._coarsen_multipoles_cached,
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
        repr_cache = getattr(self, "_kernel_repr_cache", None)
        if repr_cache is None:
            kname = repr(out_kernel)
        else:
            kname = repr_cache.get(out_kernel)
            if kname is None:
                kname = repr(out_kernel)
                repr_cache[out_kernel] = kname
        if near_field_tables is None:
            near_field_tables = self.near_field_table[kname]
        if list1_extra_kwargs is None:
            list1_extra_kwargs = self.list1_extra_kwargs

        table_root_extent = near_field_tables[0].source_box_extent
        table_starting_level = int(
            np.round(
                np.log(self.tree.root_extent / table_root_extent) / np.log(2)
            )
        )

        res, evt = apply_list1_tables(
            self,
            queue=self.queue,
            tree=self.tree,
            out_pot=out_pot,
            out_kernel=out_kernel,
            near_field_tables=near_field_tables,
            list1_extra_kwargs=list1_extra_kwargs,
            table_root_extent=table_root_extent,
            table_starting_level=table_starting_level,
            target_boxes=target_boxes,
            neighbor_source_boxes_starts=neighbor_source_boxes_starts,
            neighbor_source_boxes_lists=neighbor_source_boxes_lists,
            mode_coefs=mode_coefs,
        )
        assert res is out_pot
        return out_pot, evt

    def eval_direct(
        self,
        target_boxes: BoxIndexArray,
        neighbor_source_boxes_starts: BoxIndexArray,
        neighbor_source_boxes_lists: BoxIndexArray,
        mode_coefs: FMMArray,
    ) -> StageResult:
        """Near-field stage: PDE-conforming compressed List 1 or table-based pass."""
        if (
            self._pde_conforming_active()
            and self._pde_conforming_engine is not None
            and target_boxes is self.traversal.target_boxes
            and neighbor_source_boxes_starts
            is self.traversal.neighbor_source_boxes_starts
            and neighbor_source_boxes_lists
            is self.traversal.neighbor_source_boxes_lists
        ):
            return self._pde_conforming_engine.eval_direct(
                mode_coefs, defer_decode=bool(self._pde_defer_list1_decode)
            )
        timing_start = self._start_stage_timing()
        pot = self.output_zeros()
        for i, out_knl in enumerate(self.tree_indep.target_kernels):
            pot[i], _ = self.eval_direct_single_out_kernel(
                pot[i],
                out_knl,
                target_boxes,
                neighbor_source_boxes_starts,
                neighbor_source_boxes_lists,
                mode_coefs,
            )
        return pot, self._stage_timing(timing_start)

    def eval_direct_batch(
        self,
        target_boxes: BoxIndexArray,
        neighbor_source_boxes_starts: BoxIndexArray,
        neighbor_source_boxes_lists: BoxIndexArray,
        mode_coefs_batch: Any,
        *,
        rhs_axis: int = 0,
    ) -> StageResult:
        """Batched multi-RHS List 1 stage via PDE-conforming or table GEMM kernels."""
        if (
            self._pde_conforming_active()
            and self._pde_conforming_engine is not None
            and target_boxes is self.traversal.target_boxes
            and neighbor_source_boxes_starts
            is self.traversal.neighbor_source_boxes_starts
            and neighbor_source_boxes_lists
            is self.traversal.neighbor_source_boxes_lists
        ):
            return self._pde_conforming_engine.eval_direct_batch(
                mode_coefs_batch,
                defer_decode=bool(self._pde_defer_list1_decode),
                rhs_axis=rhs_axis,
            )
        timing_start = self._start_stage_timing()
        is_trailing = rhs_axis in (1, -1)
        is_dev = isinstance(mode_coefs_batch, cl.array.Array)
        shape = mode_coefs_batch.shape
        n_rhs = int(shape[1] if is_trailing else shape[0])
        ntargets = int(self.tree.ntargets)
        out_shape = (ntargets, n_rhs) if is_trailing else (n_rhs, ntargets)
        pot_arrs = [
            cl.array.zeros(self.queue, out_shape, dtype=self.dtype)
            if is_dev
            else np.zeros(out_shape, dtype=self.dtype)
            for _ in self.tree_indep.target_kernels
        ]
        pot = obj_array_1d(pot_arrs)
        repr_cache = getattr(self, "_kernel_repr_cache", None)
        for i, out_knl in enumerate(self.tree_indep.target_kernels):
            kname = (
                repr(out_knl)
                if repr_cache is None
                else repr_cache.setdefault(out_knl, repr(out_knl))
            )
            near_field_tables = self.near_field_table[kname]
            table_root_extent = near_field_tables[0].source_box_extent
            table_starting_level = int(
                np.round(
                    np.log(self.tree.root_extent / table_root_extent) / np.log(2)
                )
            )
            pot[i], _ = apply_list1_tables_batch(
                self,
                queue=self.queue,
                tree=self.tree,
                out_pot_batch=pot[i],
                out_kernel=out_knl,
                near_field_tables=near_field_tables,
                list1_extra_kwargs=self.list1_extra_kwargs,
                table_root_extent=table_root_extent,
                table_starting_level=table_starting_level,
                target_boxes=target_boxes,
                neighbor_source_boxes_starts=neighbor_source_boxes_starts,
                neighbor_source_boxes_lists=neighbor_source_boxes_lists,
                mode_coefs_batch=mode_coefs_batch,
                rhs_axis=rhs_axis,
            )
        return pot, self._stage_timing(timing_start)

    # --- Downward pass ---

    def _resolve_m2l_max_work_bytes(self) -> int:
        """Return per-buffer M2L workspace byte budget for preprocessed/FFT M2L."""
        if self.m2l_max_work_bytes is not None:
            return int(self.m2l_max_work_bytes)
        dev = getattr(self.queue, "device", None)
        raw_mem = getattr(dev, "global_mem_size", None)
        if isinstance(raw_mem, int) and not isinstance(raw_mem, bool) and raw_mem > 0:
            return min(4 * 1024**3, max(64 * 1024**2, raw_mem // 16))
        return 1024**3

    def _multipole_to_local_chunked(
        self,
        actx: Any,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        starts: BoxIndexArray,
        lists: BoxIndexArray,
        mpole_exps: FMMArray,
    ) -> FMMArray:
        """Level-by-level (and target-chunked on huge levels) preprocessed M2L.

        Avoids upstream :mod:`sumpy`'s upfront all-level FFT workspace allocation
        and bounds peak per-level M2L scratch memory by splitting massive levels
        (e.g. ``L = 8`` 3D grids with ``2M+`` boxes) into Morton-aligned target
        chunks with compact per-chunk unique source gathers.
        """
        local_exps = self.local_expansion_zeros(actx)
        use_fft = bool(self.tree_indep.m2l_translation.use_fft)
        preproc_dtype = np.dtype(self.preprocessed_mpole_dtype)
        preproc_itemsize = int(preproc_dtype.itemsize)
        budget_bytes = self._resolve_m2l_max_work_bytes()
        queue = actx.queue

        plan_cache = self._m2l_level_plan_cache
        if (
            plan_cache is None
            or plan_cache[0] is not level_start_target_or_target_parent_box_nrs
            or plan_cache[1] is not target_or_target_parent_boxes
            or plan_cache[2] is not starts
            or plan_cache[3] != budget_bytes
            or plan_cache[4] is not self.translation_classes_data
        ):
            level_start_target_box_nrs = self._host_level_starts(
                "m2l_level_starts",
                level_start_target_or_target_parent_box_nrs,
            )
            tr_classes = self.m2l_translation_class_level_start_box_nrs()
            level_plans: list[dict[str, Any]] = []
            for lev in range(self.tree.nlevels):
                start = int(level_start_target_box_nrs[lev])
                stop = int(level_start_target_box_nrs[lev + 1])
                if start == stop or tr_classes[lev] == tr_classes[lev + 1]:
                    continue

                box_start = int(self.tree_level_start_box_nrs[lev])
                box_stop = int(self.tree_level_start_box_nrs[lev + 1])
                n_level_boxes = box_stop - box_start
                if n_level_boxes <= 0:
                    continue

                order = self.level_orders[lev]
                nexprs_fn = getattr(
                    self.tree_indep, "m2l_preproc_postproc_nexprs", None
                )
                if nexprs_fn is not None:
                    n_preproc, n_postproc = nexprs_fn(order)
                else:
                    mpole_expn = self.tree_indep.multipole_expansion(order)
                    local_expn = self.tree_indep.local_expansion(order)
                    m2l_trans = local_expn.m2l_translation
                    n_preproc = int(
                        m2l_trans.preprocess_multipole_nexprs(
                            local_expn, mpole_expn
                        )
                    )
                    n_postproc = int(
                        m2l_trans.postprocess_local_nexprs(
                            local_expn, mpole_expn
                        )
                    )

                precompute_kwargs: dict[str, Any] = {}
                self._add_m2l_precompute_kwargs(precompute_kwargs, lev)
                if (
                    "m2l_translation_classes_dependent_data" in precompute_kwargs
                    and precompute_kwargs[
                        "m2l_translation_classes_dependent_data"
                    ].size
                    == 0
                ):
                    continue

                bytes_per_box = max(n_preproc, n_postproc, 1) * preproc_itemsize
                level_work_bytes = n_level_boxes * bytes_per_box
                level_plans.append(
                    {
                        "lev": lev,
                        "start": start,
                        "stop": stop,
                        "n_level_boxes": n_level_boxes,
                        "n_preproc": n_preproc,
                        "n_postproc": n_postproc,
                        "bytes_per_box": bytes_per_box,
                        "level_work_bytes": level_work_bytes,
                        "precompute_kwargs": precompute_kwargs,
                        "preprocess_mpole_kernel": (
                            self.tree_indep.m2l_preprocess_mpole_kernel(
                                order, order
                            )
                        ),
                        "m2l": self.tree_indep.m2l(
                            order, order, self.supports_translation_classes
                        ),
                        "postprocess_local_kernel": (
                            self.tree_indep.m2l_postprocess_local_kernel(
                                order, order
                            )
                        ),
                        "rscale": self.level_to_rscale(lev),
                        "tgt_boxes_slice": target_or_target_parent_boxes[
                            start:stop
                        ],
                        "starts_slice": starts[start : stop + 1],
                    }
                )
            plan_cache = (
                level_start_target_or_target_parent_box_nrs,
                target_or_target_parent_boxes,
                starts,
                budget_bytes,
                self.translation_classes_data,
                level_plans,
            )
            self._m2l_level_plan_cache = plan_cache

        for lp_entry in plan_cache[5]:
            lev = lp_entry["lev"]
            start = lp_entry["start"]
            stop = lp_entry["stop"]
            n_level_boxes = lp_entry["n_level_boxes"]
            n_preproc = lp_entry["n_preproc"]
            n_postproc = lp_entry["n_postproc"]
            bytes_per_box = lp_entry["bytes_per_box"]
            level_work_bytes = lp_entry["level_work_bytes"]
            precompute_kwargs = lp_entry["precompute_kwargs"]
            preprocess_mpole_kernel = lp_entry["preprocess_mpole_kernel"]
            m2l = lp_entry["m2l"]
            postprocess_local_kernel = lp_entry["postprocess_local_kernel"]
            rscale = lp_entry["rscale"]

            src_base_ibox, source_mpoles_view = self.multipole_expansions_view(
                mpole_exps, lev
            )
            tgt_base_ibox, target_locals_view = self.local_expansions_view(
                local_exps, lev
            )

            def _run_m2l_block(
                src_mpoles: Any,
                n_src_boxes: int,
                n_tgt_boxes: int,
                src_base: int,
                tgt_base: int,
                tgt_boxes_arg: Any,
                src_starts_arg: Any,
                src_lists_arg: Any,
                m2l_extra_kw: dict[str, Any],
                preproc_wait: list[Any] | None = None,
                *,
                _n_preproc: int = n_preproc,
                _n_postproc: int = n_postproc,
                _pre_knl: Any = preprocess_mpole_kernel,
                _m2l_knl: Any = m2l,
                _rscale: Any = rscale,
            ) -> Any:
                preproc = actx.np.zeros((n_src_boxes, _n_preproc), dtype=preproc_dtype)
                pp_kw = {"wait_for": preproc_wait} if preproc_wait else {}
                _pre_knl(
                    actx,
                    src_expansions=src_mpoles,
                    preprocessed_src_expansions=preproc,
                    src_rscale=_rscale,
                    **pp_kw,
                    **self.kernel_extra_kwargs,
                )
                preproc_fft = self.run_opencl_fft(actx, preproc, inverse=False) if use_fft else preproc
                if use_fft:
                    del preproc
                work = actx.np.zeros((n_tgt_boxes, _n_postproc), dtype=preproc_dtype)
                _m2l_knl(
                    actx,
                    src_expansions=preproc_fft,
                    src_base_ibox=src_base,
                    tgt_expansions=work,
                    tgt_base_ibox=tgt_base,
                    target_boxes=tgt_boxes_arg,
                    src_box_starts=src_starts_arg,
                    src_box_lists=src_lists_arg,
                    centers=self.tree.box_centers,
                    src_rscale=_rscale,
                    tgt_rscale=_rscale,
                    **m2l_extra_kw,
                    **self.kernel_extra_kwargs,
                )
                del preproc_fft
                if not use_fft:
                    return work
                local_ifft = self.run_opencl_fft(actx, work, inverse=True)
                del work
                return local_ifft

            if level_work_bytes <= budget_bytes:
                local_ifft = _run_m2l_block(
                    source_mpoles_view,
                    n_level_boxes,
                    n_level_boxes,
                    int(src_base_ibox),
                    int(tgt_base_ibox),
                    lp_entry["tgt_boxes_slice"],
                    lp_entry["starts_slice"],
                    lists,
                    precompute_kwargs,
                )
                postprocess_local_kernel(
                    actx,
                    tgt_expansions=target_locals_view,
                    tgt_expansions_before_postprocessing=local_ifft,
                    src_rscale=rscale,
                    tgt_rscale=rscale,
                    **self.kernel_extra_kwargs,
                )
                del local_ifft
                continue

            # Target-chunked path for massive levels exceeding budget_bytes.
            n_lev_tgts = stop - start
            max_tgt = max(1, budget_bytes // bytes_per_box)
            chunk_tgt = min(n_lev_tgts, 1 << (max_tgt.bit_length() - 1))
            cap_step = max(1, chunk_tgt // 4)

            starts_lev_host = np.asarray(actx.to_numpy(starts[start : stop + 1]), dtype=np.int64)
            tgt_boxes_lev_host = np.asarray(actx.to_numpy(target_or_target_parent_boxes[start:stop]), dtype=np.int64)
            src_box_dtype = np.dtype(lists.dtype)
            tgt_box_dtype = np.dtype(target_or_target_parent_boxes.dtype)
            starts_dtype = np.dtype(starts.dtype)
            ncoeff_src = int(source_mpoles_view.shape[1])
            ncoeff_tgt = int(target_locals_view.shape[1])

            seen = np.zeros(n_level_boxes, dtype=np.bool_)
            remap = np.empty(n_level_boxes, dtype=src_box_dtype)
            local_tgt_boxes_full = actx.from_numpy(np.arange(chunk_tgt, dtype=tgt_box_dtype))
            tr_lists_all = precompute_kwargs["m2l_translation_classes_lists"]
            chunk_precompute = {k: v for k, v in precompute_kwargs.items() if k != "m2l_translation_classes_lists"}

            for rel_c_start in range(0, n_lev_tgts, chunk_tgt):
                rel_c_stop = min(rel_c_start + chunk_tgt, n_lev_tgts)
                n_chunk_tgt = rel_c_stop - rel_c_start
                edge_start, edge_stop = int(starts_lev_host[rel_c_start]), int(starts_lev_host[rel_c_stop])
                if edge_start == edge_stop:
                    continue

                rel_src_edges = np.asarray(actx.to_numpy(lists[edge_start:edge_stop]), dtype=np.int64) - int(src_base_ibox)
                seen[rel_src_edges] = True
                uniq_rel_src = np.flatnonzero(seen)
                seen[uniq_rel_src] = False
                n_uniq_src = int(uniq_rel_src.size)
                remap[uniq_rel_src] = np.arange(n_uniq_src, dtype=src_box_dtype)

                remapped_lists_dev = actx.from_numpy(np.ascontiguousarray(remap[rel_src_edges], dtype=src_box_dtype))
                chunk_starts_dev = actx.from_numpy(
                    np.ascontiguousarray(starts_lev_host[rel_c_start : rel_c_stop + 1] - edge_start, dtype=starts_dtype)
                )
                src_cap = (((n_uniq_src + cap_step - 1) // cap_step) * cap_step) if use_fft else n_uniq_src
                src_mpoles_chunk = actx.np.zeros((src_cap, ncoeff_src), dtype=self.dtype)
                uniq_rel_src_dev = cl.array.to_device(queue, np.ascontiguousarray(uniq_rel_src, dtype=np.int32))
                _, g_evt = gather_boxes(queue, source_mpoles_view, uniq_rel_src_dev, out_dev=src_mpoles_chunk[:n_uniq_src])
                del uniq_rel_src_dev

                local_ifft = _run_m2l_block(
                    src_mpoles_chunk,
                    src_cap,
                    n_chunk_tgt,
                    0,
                    0,
                    local_tgt_boxes_full[:n_chunk_tgt],
                    chunk_starts_dev,
                    remapped_lists_dev,
                    {**chunk_precompute, "m2l_translation_classes_lists": tr_lists_all[edge_start:edge_stop]},
                    preproc_wait=[g_evt],
                )
                del src_mpoles_chunk, remapped_lists_dev, chunk_starts_dev

                tgt_rel_host = tgt_boxes_lev_host[rel_c_start:rel_c_stop] - int(tgt_base_ibox)
                is_contiguous = (
                    int(tgt_rel_host[-1]) - int(tgt_rel_host[0]) + 1 == n_chunk_tgt
                    and bool(np.all(np.diff(tgt_rel_host) == 1))
                )
                tgt_out = (
                    target_locals_view[int(tgt_rel_host[0]) : int(tgt_rel_host[0]) + n_chunk_tgt]
                    if is_contiguous
                    else actx.np.zeros((n_chunk_tgt, ncoeff_tgt), dtype=self.dtype)
                )
                postprocess_local_kernel(
                    actx,
                    tgt_expansions=tgt_out,
                    tgt_expansions_before_postprocessing=local_ifft,
                    src_rscale=rscale,
                    tgt_rscale=rscale,
                    **self.kernel_extra_kwargs,
                )
                if not is_contiguous:
                    tgt_rel_dev = cl.array.to_device(queue, np.ascontiguousarray(tgt_rel_host, dtype=np.int32))
                    scatter_boxes(queue, tgt_out, tgt_rel_dev, target_locals_view, accumulate=False)
                    del tgt_out, tgt_rel_dev
                del local_ifft

        return local_exps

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
                FPNDSumpyExpansionWrangler._multipole_to_local_chunked,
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
        """P2L: form local expansions from List 4 sources (with optional upsampling)."""
        timing_start = self._start_stage_timing()
        if len(lists) == 0:
            self._last_stage_zero = True
            out = (
                None
                if getattr(self, "_driver_skip_empty_stage_alloc", False)
                else self.local_expansion_zeros(self._actx)
            )
            return out, self._stage_timing(timing_start)
        self._last_stage_zero = False

        def gather_coordinates(sources, indices):
            gather = cl.array.to_device(self.queue, indices.reshape(-1))
            return np.stack(
                [
                    axis.with_queue(self.queue)[gather]
                    .get()
                    .reshape(indices.shape)
                    for axis in sources
                ]
            )

        upsampled = self._get_list4_upsampled_sources(
            lists,
            lambda ary: ary.get(self.queue),
            gather_coordinates,
            compute_fine_sources=not self.list4_precompute,
        )
        if upsampled is None:
            local_exps = SumpyExpansionWrangler.form_locals(
                self,
                self._actx,
                level_start_target_or_target_parent_box_nrs,
                target_or_target_parent_boxes,
                starts,
                lists,
                src_weights,
            )
            return local_exps, self._stage_timing(timing_start)

        if self.list4_precompute:
            arrays = (
                upsampled,
                target_or_target_parent_boxes,
                starts,
                lists,
                level_start_target_or_target_parent_box_nrs,
            )
            cache = self._list4_geometry_cache
            if cache is None or any(
                a is not b for a, b in zip(arrays, cache[0], strict=True)
            ):
                groups = build_geometry_groups(
                    self,
                    upsampled,
                    target_or_target_parent_boxes,
                    starts,
                    lists,
                    level_starts=self._actx.to_numpy(
                        level_start_target_or_target_parent_box_nrs
                    ),
                )
                self._list4_geometry_cache = arrays, groups
            (weights,) = src_weights
            result = apply_geometry_groups(
                self, self._list4_geometry_cache[1], weights
            )
            return result, self._stage_timing(timing_start)

        device = self._list4_upsampled_device
        if device is None or device[0] is not upsampled:
            queue = self.queue
            device = (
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
            self._list4_upsampled_device = device
        _, gather, matrix, source_kwargs = device

        upsampled_weights = [
            upsampled.upsample_device(self._actx, weights, gather, matrix)
            for weights in src_weights
        ]
        if isinstance(src_weights, np.ndarray):
            upsampled_weights = obj_array_1d(upsampled_weights)

        actx = self._actx
        local_exps = self.local_expansion_zeros(actx)
        level_starts = self._host_level_starts(
            "p2l_level_starts",
            level_start_target_or_target_parent_box_nrs,
        )
        kwargs = dict(self.extra_kwargs)
        kwargs.update(source_kwargs)

        for lev in range(self.tree.nlevels):
            start, stop = level_starts[lev : lev + 2]
            if start == stop:
                continue
            p2l = self.tree_indep.p2l(self.level_orders[lev])
            target_level_start_ibox, target_local_exps_view = (
                self.local_expansions_view(local_exps, lev)
            )
            result = p2l(
                actx,
                target_boxes=target_or_target_parent_boxes[start:stop],
                source_box_starts=starts[start : stop + 1],
                source_box_lists=lists,
                centers=self.tree.box_centers,
                strengths=upsampled_weights,
                tgt_expansions=target_local_exps_view,
                tgt_base_ibox=target_level_start_ibox,
                rscale=self.level_to_rscale(lev),
                **kwargs,
            )
            assert result is target_local_exps_view

        return local_exps, self._stage_timing(timing_start)

    def _refine_locals_cached(
        self,
        actx: Any,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> FMMArray:
        """Run Sumpy L2L with cached host level starts and per-level slices."""
        cache = self._l2l_level_plan_cache
        if (
            cache is None
            or cache[0] is not level_start_target_or_target_parent_box_nrs
            or cache[1] is not target_or_target_parent_boxes
        ):
            level_starts = self._host_level_starts(
                "l2l_level_starts",
                level_start_target_or_target_parent_box_nrs,
            )
            plan: list[tuple[int, int, Any, Any, float, float]] = []
            for target_lev in range(1, self.tree.nlevels):
                start = int(level_starts[target_lev])
                stop = int(level_starts[target_lev + 1])
                if start == stop:
                    continue
                source_lev = target_lev - 1
                l2l = self.tree_indep.l2l(
                    self.level_orders[source_lev],
                    self.level_orders[target_lev],
                )
                plan.append(
                    (
                        source_lev,
                        target_lev,
                        l2l,
                        target_or_target_parent_boxes[start:stop],
                        self.level_to_rscale(source_lev),
                        self.level_to_rscale(target_lev),
                    )
                )
            cache = (
                level_start_target_or_target_parent_box_nrs,
                target_or_target_parent_boxes,
                plan,
            )
            self._l2l_level_plan_cache = cache

        box_parent_ids = self.tree.box_parent_ids
        box_centers = self.tree.box_centers
        kernel_extra = self.kernel_extra_kwargs
        for (
            source_lev,
            target_lev,
            l2l,
            tgt_boxes_slice,
            src_rscale,
            tgt_rscale,
        ) in cache[2]:
            source_level_start_ibox, source_local_exps_view = (
                self.local_expansions_view(local_exps, source_lev)
            )
            target_level_start_ibox, target_local_exps_view = (
                self.local_expansions_view(local_exps, target_lev)
            )
            local_exps_res = l2l(
                actx,
                src_expansions=source_local_exps_view,
                src_base_ibox=source_level_start_ibox,
                tgt_expansions=target_local_exps_view,
                tgt_base_ibox=target_level_start_ibox,
                target_boxes=tgt_boxes_slice,
                box_parent_ids=box_parent_ids,
                centers=box_centers,
                src_rscale=src_rscale,
                tgt_rscale=tgt_rscale,
                **kernel_extra,
            )
            assert local_exps_res is target_local_exps_view
        return local_exps

    def refine_locals(
        self,
        level_start_target_or_target_parent_box_nrs: BoxIndexArray,
        target_or_target_parent_boxes: BoxIndexArray,
        local_exps: FMMArray,
    ) -> StageResult:
        """L2L: push each parent's local expansion down to its children."""
        return self._timed_sumpy_stage(
            FPNDSumpyExpansionWrangler._refine_locals_cached,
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
        pot = self.output_zeros(actx)
        level_starts = self._host_level_starts(
            "l2p_level_starts", level_start_target_box_nrs
        )
        kwargs = dict(self.kernel_extra_kwargs)
        kwargs.update(self.box_target_list_kwargs())
        for lev in range(self.tree.nlevels):
            start = int(level_starts[lev])
            stop = int(level_starts[lev + 1])
            if start == stop:
                continue
            l2p = self.tree_indep.l2p(self.level_orders[lev])
            source_level_start_ibox, source_local_exps_view = (
                self.local_expansions_view(local_exps, lev)
            )
            pot_res = l2p(
                actx,
                src_expansions=source_local_exps_view,
                src_base_ibox=source_level_start_ibox,
                target_boxes=target_boxes[start:stop],
                centers=self.tree.box_centers,
                result=pot,
                rscale=self.level_to_rscale(lev),
                **kwargs,
            )
            for pot_i, pot_res_i in zip(pot, pot_res, strict=True):
                assert pot_i is pot_res_i
        return pot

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
            FPNDSumpyExpansionWrangler._eval_locals_sumpy_cached,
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
        """Evaluate close-list interactions directly via P2P (with optional upsampling)."""
        timing_start = self._start_stage_timing()
        pot = self.output_zeros(self._actx)
        if int(source_box_lists.size) == 0:
            return pot, self._stage_timing(timing_start)

        kwargs = {
            **self.extra_kwargs,
            **self.self_extra_kwargs,
            **self.box_target_list_kwargs(),
        }
        p2p_strengths = src_weights
        max_nsources = self.max_nsources_in_one_box

        upsampled_payload = self._get_upsampled_source_device_payload(
            source_box_lists, self.close_quadrature_order
        )
        if upsampled_payload is not None:
            upsampled, gather, matrix, source_kwargs = upsampled_payload
            upsampled_weights = [
                upsampled.upsample_device(self._actx, weights, gather, matrix)
                for weights in src_weights
            ]
            if isinstance(src_weights, np.ndarray):
                upsampled_weights = obj_array_1d(upsampled_weights)
            p2p_strengths = upsampled_weights
            kwargs.update(source_kwargs)
            max_nsources = int(self.close_quadrature_order) ** self.tree.dimensions
            if self.tree_indep.exclude_self:
                if self._no_exclude_target_to_source_dev is None:
                    self._no_exclude_target_to_source_dev = cl.array.to_device(
                        self.queue,
                        np.full(self.tree.ntargets, -1, dtype=np.int32),
                    )
                kwargs["target_to_source"] = self._no_exclude_target_to_source_dev
        else:
            kwargs.update(self.box_source_list_kwargs())
            if isinstance(kwargs.get("target_to_source"), np.ndarray):
                kwargs["target_to_source"] = cl.array.to_device(
                    self.queue, kwargs["target_to_source"]
                )

        pot_res = self.tree_indep.p2p()(
            self._actx,
            target_boxes=target_boxes,
            source_box_starts=source_box_starts,
            source_box_lists=source_box_lists,
            strength=p2p_strengths,
            result=pot,
            max_nsources_in_one_box=max_nsources,
            max_ntargets_in_one_box=self.max_ntargets_in_one_box,
            **kwargs,
        )
        for pot_i, pot_res_i in zip(pot, pot_res, strict=True):
            assert pot_i is pot_res_i
        return pot, self._stage_timing(timing_start)


class FPNDTreeIndependentDataForWrangler(
    FPNDSumpyTreeIndependentDataForWrangler
):
    """Default tree-independent-data class."""


class FPNDExpansionWrangler(FPNDSumpyExpansionWrangler):
    """Default volume FMM expansion wrangler."""


__all__ = [
    "FPNDExpansionWrangler",
    "FPNDSumpyExpansionWrangler",
    "FPNDSumpyTreeIndependentDataForWrangler",
    "FPNDTreeIndependentDataForWrangler",
]
