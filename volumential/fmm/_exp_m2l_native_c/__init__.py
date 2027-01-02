# SPDX-License-Identifier: MIT
"""Loopty Native-C AVX-512 OpenMP CPU backend for 3D :mod:`exp_m2l`."""

from __future__ import annotations

from typing import Any

from volumential.fmm._exp_m2l_native_c import (
    _bundle,
    _executors,
    _kernels_m2l,
    _kernels_rsr,
    _mirrors,
)
from volumential.fmm._exp_m2l_native_c._executors import (
    flush_fp32_subnormals_native_c,
)


_SUBS = (_bundle, _executors, _kernels_m2l, _kernels_rsr, _mirrors)
_PUB_PFX = ("all_", "clear_", "exp_", "flush_", "run_")
__all__ = [
    n for n in sorted({
        k for m in (_bundle, _executors, _kernels_m2l, _kernels_rsr) for k in vars(m)
    })
    if n.startswith(_PUB_PFX)
]
_ = flush_fp32_subnormals_native_c


def __getattr__(name: str) -> Any:
    """Resolve public and internal re-exports from package submodules."""
    for mod in _SUBS:
        if hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
