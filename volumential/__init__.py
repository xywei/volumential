# SPDX-License-Identifier: MIT
"""Volumential computes 2D and 3D volume potentials using the fast multipole
method.

This module is the package entry point.  It owns

- the re-exported top-level names and subpackages listed in ``__all__``
  (:mod:`~volumential.kernels`, :mod:`~volumential.mesh`,
  :mod:`~volumential.tables`, :mod:`~volumential.fmm`,
  :mod:`~volumential.source`, :mod:`~volumential.extensions`),
- the package version metadata (``VERSION``, ``VERSION_TEXT``,
  :data:`volumential_version`),
- the persistent :data:`code_cache` used by generated :mod:`loopy` kernels, and
- the process-wide optimization and caching switches
  (:data:`OPT_ENABLED`, :data:`CACHING_ENABLED`, :func:`set_optimization_enabled`,
  :func:`set_caching_enabled` and :class:`CacheMode`).
"""

import os
from types import TracebackType

from pytools.persistent_dict import WriteOncePersistentDict

from volumential import extensions, fmm, kernels, mesh, source, tables
from volumential._runtime.device import create_fp64_context
from volumential.fmm.driver import drive_volume_fmm
from volumential.mesh import (
    MeshGen1D,
    MeshGen2D,
    MeshGen3D,
    build_geometry_info,
    interpolate_volume_potential,
)
from volumential.source import V, VolumePotentialSource, create_array_context
from volumential.tables import (
    DuffyBuildConfig,
    NearFieldInteractionTable,
    NearFieldInteractionTableManager,
)
from volumential.version import VERSION, VERSION_TEXT


#: The package version as a string, i.e.
#: :data:`volumential.version.VERSION_TEXT`.
volumential_version = VERSION_TEXT

__all__ = [
    "CACHING_ENABLED",
    "OPT_ENABLED",
    "VERSION",
    "VERSION_TEXT",
    "CacheMode",
    "DuffyBuildConfig",
    "MeshGen1D",
    "MeshGen2D",
    "MeshGen3D",
    "NearFieldInteractionTable",
    "NearFieldInteractionTableManager",
    "V",
    "VolumePotentialSource",
    "build_geometry_info",
    "code_cache",
    "create_array_context",
    "create_fp64_context",
    "drive_volume_fmm",
    "extensions",
    "fmm",
    "interpolate_volume_potential",
    "kernels",
    "mesh",
    "set_caching_enabled",
    "set_optimization_enabled",
    "source",
    "tables",
    "volumential_version",
]

#: Persistent cache for the generated :mod:`loopy` kernels, keyed by the
#: package version and the kernel revision.  Used when both
#: :data:`CACHING_ENABLED` and sumpy's ``CACHING_ENABLED`` are on.
code_cache = WriteOncePersistentDict(
    "volumential-code-cache-v0-" + VERSION_TEXT,
    safe_sync=False,
)

# {{{ optimization control

#: Whether generated :mod:`loopy` kernels are optimized.  Set from the
#: ``VOLUMENTIAL_NO_OPT`` environment variable at import time; change it
#: through :func:`set_optimization_enabled`.  Kernels are optimized only when
#: sumpy's ``OPT_ENABLED`` is on too.
OPT_ENABLED = True

OPT_ENABLED = "VOLUMENTIAL_NO_OPT" not in os.environ


def set_optimization_enabled(flag: bool) -> None:
    """Set whether the :mod:`loopy` kernels should be optimized."""
    global OPT_ENABLED
    OPT_ENABLED = flag


# }}}

# {{{ cache control


#: Whether generated :mod:`loopy` kernels may be read from and stored in
#: :data:`code_cache`.  Set from the ``VOLUMENTIAL_NO_CACHE`` and
#: ``CG_NO_CACHE`` environment variables at import time; change it through
#: :func:`set_caching_enabled` or the :class:`CacheMode` context manager.  The
#: cache is used only when sumpy's ``CACHING_ENABLED`` is on too.
CACHING_ENABLED = True

CACHING_ENABLED = (
    "VOLUMENTIAL_NO_CACHE" not in os.environ and "CG_NO_CACHE" not in os.environ
)


def set_caching_enabled(flag: bool) -> None:
    """Set whether generated :mod:`loopy` kernels may use :data:`code_cache`."""
    global CACHING_ENABLED
    CACHING_ENABLED = flag


class CacheMode:
    """A context manager for setting whether :mod:`volumential` is allowed to use
    disk caches.
    """

    def __init__(self, new_flag: bool) -> None:
        self.new_flag = new_flag

    def __enter__(self) -> None:
        global CACHING_ENABLED
        self.previous_mode = CACHING_ENABLED
        CACHING_ENABLED = self.new_flag

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        global CACHING_ENABLED
        CACHING_ENABLED = self.previous_mode
        del self.previous_mode


# }}}

# vim: filetype=pyopencl:fdm=marker
