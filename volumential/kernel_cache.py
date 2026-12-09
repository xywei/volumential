__copyright__ = "Copyright (C) 2018 Xiaoyu Wei"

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

__doc__ = """Disk-cached :mod:`loopy` kernel generation.

This module owns :class:`KernelCacheWrapper`, the mix-in that every
:mod:`volumential` operator with a generated :mod:`loopy` kernel inherits from.
It is re-exported by :mod:`volumential.tools` for backwards compatibility.
"""

import logging
from typing import Any

from pytools import memoize_method


logger = logging.getLogger(__name__)


def _host_cpu_count() -> int:
    """Return the number of logical cores of this host.

    Kernels split over host cores take this number as ``ncpus``. Callers
    resolve it before asking for a kernel and pass it on, so that it is part
    of the kernel's cache key.
    """
    import multiprocessing

    # NOTE: this counts logical cores, which may give suboptimal performance.
    return multiprocessing.cpu_count()


def _split_over_host_cpus(knl, ncpus=None, iname="bid"):
    """Split *iname* of *knl* into chunks of *ncpus* iterations.

    The inner loop of each chunk is tagged ``g.0``. *ncpus* defaults to
    ``_host_cpu_count()``; pass it explicitly when the kernel is cached, so
    the cache key records it. The default *iname* ``"bid"`` is the box loop
    of the box-specific operators.
    """
    import loopy as lp

    if ncpus is None:
        ncpus = _host_cpu_count()

    return lp.split_iname(
        knl, split_iname=iname, inner_length=ncpus, inner_tag="g.0"
    )


class KernelCacheWrapper:
    """Mix-in providing a disk-cached :mod:`loopy` kernel.

    Subclasses must implement :meth:`get_cache_key`, :meth:`get_kernel` and
    :meth:`get_optimized_kernel`, and set a ``name`` attribute used in log
    messages.
    """

    # FIXME: largely code duplication with sumpy.

    def __init__(self) -> None:
        self.name = "KernelCacheWrapper"
        raise RuntimeError("KernelCacheWrapper objects should not be constructed")

    def get_cache_key(self) -> tuple[Any, ...]:
        """Return a hashable key identifying the generated kernel."""
        raise NotImplementedError("Unimplemented cache key")

    def get_kernel(self):
        """Return the unoptimized :mod:`loopy` kernel."""
        raise NotImplementedError()

    def get_optimized_kernel(self):
        """Return the transformed (optimized) :mod:`loopy` kernel."""
        raise NotImplementedError()

    @memoize_method
    def get_cached_optimized_kernel(self, **kwargs):
        """Return the kernel for *kwargs*, using the on-disk code cache.

        *kwargs* are passed to :meth:`get_optimized_kernel` and are part of
        the cache key. The disk cache is used only when both
        :data:`volumential.CACHING_ENABLED` and sumpy's ``CACHING_ENABLED``
        are on, and the kernel is optimized only when both
        :data:`volumential.OPT_ENABLED` and sumpy's ``OPT_ENABLED`` are on;
        otherwise :meth:`get_kernel` is used. Kernels are stored in
        :data:`volumential.code_cache`. The switches are read when an object
        first builds the kernel for *kwargs*; it keeps that kernel in memory
        for later calls.
        """
        # Imported here: the package imports modules that import this one.
        import sumpy

        import volumential

        caching_enabled = bool(volumential.CACHING_ENABLED and sumpy.CACHING_ENABLED)
        opt_enabled = bool(volumential.OPT_ENABLED and sumpy.OPT_ENABLED)
        code_cache = volumential.code_cache

        cache_key = None
        if caching_enabled:
            import loopy.version
            from sumpy.version import KERNEL_VERSION as SUMPY_KERNEL_VERSION

            from volumential.version import KERNEL_VERSION

            cache_key = (
                self.get_cache_key()
                + tuple(sorted(kwargs.items()))
                + (loopy.version.DATA_MODEL_VERSION,)
                + (SUMPY_KERNEL_VERSION,)
                + (KERNEL_VERSION,)
                + (opt_enabled,)
            )

            try:
                result = code_cache[cache_key]
                logger.debug("%s: kernel cache hit [key=%s]", self.name, cache_key)
                return result
            except KeyError:
                pass

        logger.info("%s: kernel cache miss [key=%s]", self.name, cache_key)

        from pytools import MinRecursionLimit

        with MinRecursionLimit(3000):
            if opt_enabled:
                knl = self.get_optimized_kernel(**kwargs)
            else:
                knl = self.get_kernel()

        if caching_enabled:
            code_cache.store_if_not_present(cache_key, knl)

        return knl


# vim: filetype=pyopencl.python:fdm=marker
