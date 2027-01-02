# SPDX-License-Identifier: MIT
"""Loopty Native-C AVX-512 CPU execution engine for :mod:`volumential.dmk`."""

from __future__ import annotations

import contextlib
from typing import Any

import numpy as np

from volumential.dmk._native_c import _kernels as _k, _ops as _o


for _n in (
    "_alloc_buf", "_laplacian_knl", "_octant_knl", "_pw_axis_shift_knl",
    "_pw_axis_shift_symbol_knl", "_pw_colleague_knl", "_real_contract_knl",
    "_scaled_add_knl", "_sog_reduce_knl", "_sog_self_fused_knl",
    "_sog_sweep_knl", "_sym_pw_knl",
):
    globals()[_n] = getattr(_k, _n)
globals()["_run_chunked_sog_sweeps_native_c"] = _o._run_chunked_sog_sweeps_native_c
__all__ = [
    "box_dmk_apply_laplacian_tail_native_c", "box_dmk_csr_sog_native_c",
    "box_dmk_directional_sog_native_c", "box_dmk_sog_self_native_c",
    "dmk_real_contract_axis_native_c", "dmk_sym_proxy2pw_3d_native_c",
    "dmk_sym_pw2proxy_3d_native_c", "eval_box_dmk_local_native_c",
    "eval_dmk_solver_native_c", "pw_colleague_translate_native_c",
    "pw_directional_colleague_translate_native_c",
]
for _n in __all__:
    if hasattr(_o, _n):
        globals()[_n] = getattr(_o, _n)

def eval_dmk_solver_native_c(solver: Any, charges: Any, **kwargs: Any) -> Any:
    """Delegate to the unified :meth:`DMKBoxTreeSolver.evaluate` pipeline."""
    return solver.evaluate(charges, **kwargs)

def eval_box_dmk_local_native_c(
    local_eval: Any, solver: Any, charges_tree: np.ndarray,
    out_pot_tree: np.ndarray, **kwargs: Any,
) -> np.ndarray:
    """Delegate to the unified :meth:`BoxDMKLocalEvaluator.__call__` pipeline."""
    if "weights_tree" in kwargs:
        kwargs["weights_tree_dev"] = kwargs.pop("weights_tree")
    return local_eval(solver, charges_tree, out_pot_tree, None, **kwargs)

for _n in __all__:
    _o2 = globals().get(_n)
    if _o2 is not None and getattr(_o2, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o2.__module__ = __name__
del _n, _o2
