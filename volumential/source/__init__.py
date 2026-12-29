# SPDX-License-Identifier: MIT
"""First-class :mod:`pytential` interoperability for volume potentials.

Requires the optional ``volumential[bie]`` (or ``volumential[inducer]``) extra.
Provides :class:`VolumePotentialSource`, a subclass of
:class:`pytential.source.LayerPotentialSourceBase` backed by a vertex-free
tensor-product :class:`meshmode.discretization.Discretization` over a
Volumential :class:`~volumential.mesh.tree.BoxTree`, together with the
symbolic volume-potential helper :func:`V`, the optemplate preprocessor
:class:`VolumePotentialPreprocessor`, and :func:`create_array_context`.

Use this package when mixing :class:`VolumePotentialSource` and
:class:`~pytential.qbx.QBXLayerPotentialSource` inside one
:class:`~pytential.collection.GeometryCollection`, composing standard
:mod:`pytential` symbolic expressions (``sym.IntG``, ``sym.S``, ``sym.grad``,
:func:`V`), and solving coupled volume-boundary integral equations with
``BoundExpression.scipy_op`` and ``pytential.linalg.gmres.gmres``.
"""


from __future__ import annotations

import contextlib
import os  # noqa: F401
from collections.abc import (  # noqa: F401
    Callable,
    Hashable,
    Iterable,
    Mapping,
    Sequence,
)
from typing import Any  # noqa: F401

import numpy as np  # noqa: F401
from arraycontext import PyOpenCLArrayContext  # noqa: F401

import pyopencl as cl  # noqa: F401
import pyopencl.array as cla  # noqa: F401
import pytential.symbolic.primitives as pp  # noqa: F401
from meshmode.discretization import Discretization  # noqa: F401
from pytential.collection import GeometryCollection  # noqa: F401
from pytential.symbolic.compiler import ComputePotential  # noqa: F401
from pytential.symbolic.execution import BoundExpression  # noqa: F401
from pytential.symbolic.primitives import IntG  # noqa: F401
from sumpy.kernel import ScalarKernel as Kernel  # noqa: F401

from volumential.mesh.meshgen import MeshGenBase  # noqa: F401
from volumential.mesh.tree import BoxTree  # noqa: F401
from volumential.source._discretization import (
    _boxtree_and_perms_from_discretization as _boxtree_and_perms_from_discretization,
    _build_discretization_from_boxtree as _build_discretization_from_boxtree,
    _factor_leaf_permutation as _factor_leaf_permutation,
    _local_axis_reversal_perm as _local_axis_reversal_perm,
    _TargetRoutingEntry as _TargetRoutingEntry,
)
from volumential.source._helpers import (
    _AXIS_SUFFIXES as _AXIS_SUFFIXES,
    _BACKEND_EXTRA_KWARGS as _BACKEND_EXTRA_KWARGS,
    _BDMK_EXTRA_KWARGS as _BDMK_EXTRA_KWARGS,
    _DEFAULT_DMK_EPS as _DEFAULT_DMK_EPS,
    _DMK_EPS_BACKENDS as _DMK_EPS_BACKENDS,
    _FMM_ORDER_BACKENDS as _FMM_ORDER_BACKENDS,
    _PYDMK_EXTRA_KWARGS as _PYDMK_EXTRA_KWARGS,
    _SUMPY_EXTRA_KWARGS as _SUMPY_EXTRA_KWARGS,
    _SUPPORTED_BACKENDS as _SUPPORTED_BACKENDS,
    _classify_sumpy_kernel as _classify_sumpy_kernel,
    _default_table_cache_dir as _default_table_cache_dir,
    _extract_real_kernel_param as _extract_real_kernel_param,
    _extract_windowed_parameter as _extract_windowed_parameter,
    _freeze_cache_key_value as _freeze_cache_key_value,
    _generic_table_cache_name as _generic_table_cache_name,
    _scalar_kernel_arg_value as _scalar_kernel_arg_value,
    _to_dmk_kernel as _to_dmk_kernel,
    create_array_context,
    logger as logger,
)
from volumential.source._symbolic import V, VolumePotentialPreprocessor
from volumential.source.volume_source import VolumePotentialSource
from volumential.tables.cache import NearFieldInteractionTableManager  # noqa: F401
from volumential.tables.table import (  # noqa: F401
    DuffyBuildConfig,
    NearFieldInteractionTable,
)


__all__ = [
    "V",
    "VolumePotentialPreprocessor",
    "VolumePotentialSource",
    "create_array_context",
]

for _export_name in __all__:
    _export_obj = globals().get(_export_name)
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj
