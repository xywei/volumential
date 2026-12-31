# SPDX-License-Identifier: MIT
"""First-class :mod:`pytential` interoperability for volume potentials."""

from __future__ import annotations

import contextlib

from volumential.source._helpers import (
    _default_table_cache_dir as _default_table_cache_dir,
    _generic_table_cache_name as _generic_table_cache_name,
    create_array_context,
)
from volumential.source.volume_source import (
    V,
    VolumePotentialPreprocessor,
    VolumePotentialSource,
    _factor_leaf_permutation as _factor_leaf_permutation,
)


__all__ = [
    "V",
    "VolumePotentialPreprocessor",
    "VolumePotentialSource",
    "create_array_context",
]

for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
