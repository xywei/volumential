# SPDX-License-Identifier: MIT
"""The sumpy-based ``fpnd`` expansion wrangler."""

from __future__ import annotations

import contextlib

from volumential.fmm.sumpy._stages import (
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
    "FPNDExpansionWrangler", "FPNDSumpyExpansionWrangler",
    "FPNDSumpyTreeIndependentDataForWrangler", "FPNDTreeIndependentDataForWrangler",
]

for _n, _o in list(globals().items()):
    if not _n.startswith("__") and getattr(_o, "__module__", "").startswith(
        f"{__name__}."
    ):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o, contextlib
