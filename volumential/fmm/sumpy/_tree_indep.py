# SPDX-License-Identifier: MIT
"""Tree-independent data container for the sumpy-based ``fpnd`` wrangler."""

from __future__ import annotations

import inspect
import os
from collections import OrderedDict
from typing import Any

import numpy as np

import pyopencl as cl
from pytools import memoize_method
from sumpy.array_context import PyOpenCLArrayContext
from sumpy.fmm import SumpyTreeIndependentDataForWrangler

from volumential.fmm.driver import TreeIndependentDataForWranglerInterface
from volumential.fmm.sumpy._wrangler import FPNDSumpyExpansionWrangler
from volumential.kernels.symmetry import (
    _derive_source_kernels_from_target_kernels,
    _target_kernels_include_source_derivatives,
)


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
        super_kwargs: dict[str, Any] = {
            "target_kernels": target_kernels,
            "exclude_self": exclude_self,
            "strength_usage": strength_usage,
            "source_kernels": source_kernels,
        }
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
        self._context_clones: OrderedDict[cl.Context, Any] = OrderedDict()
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
        """Return cached ``(n_preproc, n_postproc)`` M2L widths for *order*."""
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

        ctx = queue.context
        cached = self._context_clones.get(ctx)
        if cached is not None:
            self._context_clones.move_to_end(ctx)
            return cached

        ctor_kwargs: dict[str, Any] = {
            "exclude_self": self.exclude_self,
            "strength_usage": self.strength_usage,
            "source_kernels": self.source_kernels,
            "queue": queue,
        }
        use_rscale = getattr(self, "use_rscale", None)
        if use_rscale is not None:
            ctor_kwargs["use_rscale"] = use_rscale

        tree_indep = type(self)(
            ctx,
            self.multipole_expansion_factory,
            self.local_expansion_factory,
            self.target_kernels,
            **ctor_kwargs,
        )
        self._context_clones[ctx] = tree_indep
        self._context_clones.move_to_end(ctx)
        while len(self._context_clones) > 8:
            self._context_clones.popitem(last=False)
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
        """Build a queue-bound :class:`FPNDSumpyExpansionWrangler`."""
        tree_indep = self._for_queue(queue)

        return FPNDSumpyExpansionWrangler(
            tree_indep,
            queue,
            traversal,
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


class FPNDTreeIndependentDataForWrangler(
    FPNDSumpyTreeIndependentDataForWrangler
):
    """Default tree-independent-data class."""
