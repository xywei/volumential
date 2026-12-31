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
    """Reusable tree-independent state for :class:`FPNDSumpyExpansionWrangler`."""

    def __init__(
        self, cl_context, multipole_expansion_factory, local_expansion_factory,
        target_kernels, exclude_self=True, use_rscale=None,
        strength_usage=None, source_kernels=None, queue=None,
    ):
        has_sd = _target_kernels_include_source_derivatives(target_kernels)
        expn_sk = source_kernels
        if source_kernels is None:
            expn_sk = _derive_source_kernels_from_target_kernels(
                target_kernels, require_single=not has_sd
            )
            if not has_sd:
                source_kernels = expn_sk
        owns_q = queue is None
        queue = cl.CommandQueue(cl_context) if queue is None else queue
        skw: dict[str, Any] = {
            "target_kernels": target_kernels, "exclude_self": exclude_self,
            "strength_usage": strength_usage, "source_kernels": source_kernels,
            **({"use_rscale": use_rscale} if use_rscale is not None else {}),
        }
        super().__init__(
            PyOpenCLArrayContext(queue), multipole_expansion_factory,
            local_expansion_factory, **skw,
        )
        self.expansion_source_kernels = expn_sk
        self._owns_private_queue = owns_q
        self._context_clones: OrderedDict[cl.Context, Any] = OrderedDict()
        self._fft_backend_cache: dict[tuple[Any, ...], Any] = {}
        self._loopy_fft_executor_cache: dict[tuple[Any, ...], Any] = {}
        self._vkfft_app_cache: dict[tuple[Any, ...], Any] = {}

    def _resolve_fft_backend(self, queue: cl.CommandQueue) -> Any:
        if (exp := getattr(self, "fft_backend", None)) is not None:
            return exp
        key = (
            queue.context, queue.device, int(getattr(queue, "properties", 0)),
            os.environ.get("SUMPY_FFT_BACKEND") or "",
        )
        if (be := self._fft_backend_cache.get(key)) is None:
            from sumpy.tools import _get_fft_backend

            be = self._fft_backend_cache[key] = _get_fft_backend(queue)
        return be

    def loopy_fft_executor(
        self, actx: Any, n_fft: int, n_batch_dims: int,
        dtype: np.dtype[Any], inverse: bool,
    ) -> Any:
        """Return a cached compiled :mod:`loopy` FFT executor for *actx*."""
        dt = np.dtype(dtype)
        key = (actx.context, int(n_fft), int(n_batch_dims), dt, bool(inverse))
        if (exe := self._loopy_fft_executor_cache.get(key)) is None:
            from sumpy.tools import loopy_fft

            tu = loopy_fft(
                int(n_fft), n_batch_dims=int(n_batch_dims),
                inverse=bool(inverse), complex_dtype=dt.type,
            )
            if hasattr(actx, "transform_loopy_program"):
                tu = actx.transform_loopy_program(tu)
            exe = self._loopy_fft_executor_cache[key] = tu.executor(actx.context)
        return exe

    def vkfft_app(
        self, actx: Any, shape: tuple[int, ...], dtype: np.dtype[Any],
        inverse: bool, backend: Any,
    ) -> Any:
        """Return a cached VkFFT app for ``(shape, dtype, inverse)`` on *actx*."""
        dt = np.dtype(dtype)
        key = (actx.context, actx.queue, shape, dt, bool(inverse), backend)
        if (app := self._vkfft_app_cache.get(key)) is None:
            from sumpy.tools import get_opencl_fft_app

            fn: Any = get_opencl_fft_app
            if "backend" in inspect.signature(fn).parameters:
                app = fn(
                    actx, shape=shape, dtype=dt, inverse=bool(inverse),
                    backend=backend,
                )
            else:
                app = fn(actx, shape, dt, bool(inverse))
            self._vkfft_app_cache[key] = app
        return app

    @memoize_method
    def m2l_preproc_postproc_nexprs(self, order: int) -> tuple[int, int]:
        """Return cached ``(n_preproc, n_postproc)`` M2L widths for *order*."""
        mp, lc = self.multipole_expansion(order), self.local_expansion(order)
        mt = lc.m2l_translation
        return (
            int(mt.preprocess_multipole_nexprs(lc, mp)),
            int(mt.postprocess_local_nexprs(lc, mp)),
        )

    def _for_queue(self, queue):
        sq = getattr(self._setup_actx, "queue", None)
        if queue is None or sq is queue:
            return self
        if sq is not None and sq.context == queue.context:
            if getattr(self, "_owns_private_queue", False):
                self._setup_actx = PyOpenCLArrayContext(queue)
                self._owns_private_queue = False
            return self
        ctx = queue.context
        if (c := self._context_clones.get(ctx)) is not None:
            self._context_clones.move_to_end(ctx)
            return c
        kw: dict[str, Any] = {
            "exclude_self": self.exclude_self, "strength_usage": self.strength_usage,
            "source_kernels": self.source_kernels, "queue": queue,
            **(
                {"use_rscale": ur}
                if (ur := getattr(self, "use_rscale", None)) is not None else {}
            ),
        }
        clone = type(self)(
            ctx, self.multipole_expansion_factory, self.local_expansion_factory,
            self.target_kernels, **kw,
        )
        self._context_clones[ctx] = clone
        self._context_clones.move_to_end(ctx)
        while len(self._context_clones) > 8:
            self._context_clones.popitem(last=False)
        return clone

    def get_wrangler(
        self, queue, traversal, dtype, fmm_level_to_order,
        source_extra_kwargs=None, kernel_extra_kwargs=None,
        self_extra_kwargs=None, *args, **kwargs,
    ) -> FPNDSumpyExpansionWrangler:
        """Build a queue-bound :class:`FPNDSumpyExpansionWrangler`."""
        return FPNDSumpyExpansionWrangler(
            self._for_queue(queue), queue, traversal, *args, dtype=dtype,
            fmm_level_to_order=fmm_level_to_order,
            source_extra_kwargs=source_extra_kwargs,
            kernel_extra_kwargs=kernel_extra_kwargs,
            self_extra_kwargs=self_extra_kwargs, **kwargs,
        )

    @memoize_method
    def p2m(self, tgt_order: int):
        """Return :mod:`sumpy`'s point-to-multipole translation for *tgt_order*."""
        from sumpy.p2e import P2EFromSingleBox

        return P2EFromSingleBox(
            kernels=self.expansion_source_kernels,
            expansion=self.multipole_expansion(tgt_order),
            strength_usage=self.strength_usage, name="p2m",
        )

    @memoize_method
    def p2l(self, tgt_order: int):
        """Return :mod:`sumpy`'s point-to-local translation for *tgt_order*."""
        from sumpy.p2e import P2EFromCSR

        return P2EFromCSR(
            kernels=self.expansion_source_kernels,
            expansion=self.local_expansion(tgt_order),
            strength_usage=self.strength_usage, name="p2l",
        )


class FPNDTreeIndependentDataForWrangler(FPNDSumpyTreeIndependentDataForWrangler):
    """Default tree-independent-data class."""
