# SPDX-License-Identifier: MIT
"""The sumpy-based ``fpnd`` expansion wrangler.

``fpnd`` means: Far field by Particle approximation, Near field Directly from
precomputed interaction tables. This module owns the :mod:`sumpy` wrangler,
its tree-independent data container, and the default aliases
:class:`FPNDExpansionWrangler` and :class:`FPNDTreeIndependentDataForWrangler`.
"""

from __future__ import annotations

import contextlib

from volumential.fmm.sumpy._helpers import (
    _SUMPY_BASE_RUN_OPENCL_FFT as _SUMPY_BASE_RUN_OPENCL_FFT,
    _clone_source_side_tree_as_targets as _clone_source_side_tree_as_targets,
    logger as logger,
)
from volumential.fmm.sumpy._tree_indep import (
    FPNDSumpyTreeIndependentDataForWrangler,
    FPNDTreeIndependentDataForWrangler,
)
from volumential.fmm.sumpy._wrangler import (
    FPNDExpansionWrangler,
    FPNDSumpyExpansionWrangler,
)
from volumential.tables.list1 import (
    apply_list1_tables as apply_list1_tables,
    apply_list1_tables_batch as apply_list1_tables_batch,
)


__all__ = [
    "FPNDExpansionWrangler",
    "FPNDSumpyExpansionWrangler",
    "FPNDSumpyTreeIndependentDataForWrangler",
    "FPNDTreeIndependentDataForWrangler",
]

for _export_name, _export_obj in list(globals().items()):
    if _export_name.startswith("__"):
        continue
    if _export_obj is not None and getattr(_export_obj, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _export_obj.__module__ = __name__
del _export_name, _export_obj, contextlib
