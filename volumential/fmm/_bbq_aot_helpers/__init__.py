# SPDX-License-Identifier: MIT
"""Verified Loopty v0.20.0 ``StageBundle`` helpers for Fast BBQ.

Replaces the legacy ``6,006 LOC`` raw ``"external-c-unverified"`` C99 bundle
with checked, multi-target Loopty v0.20.0 ``@kernel(non_polyhedral=True)``
templates compiled in a single disk-cached ``StageBundle`` (``0 LOC`` raw C99,
``0`` external C functions):

- **Spherical-harmonic, Bessel/Hankel & octree FMM**
  (:mod:`~volumential.fmm._bbq_aot_helpers._sh_primitives`,
  :mod:`~volumential.fmm._bbq_aot_helpers._sh_kernels`): generic
  ``Real | Complex`` LIR templates with immutable precomputed recurrence tables
  and thread-private ``local_scratch`` buffers.
- **Closest-point, polar/sinh singular quadrature & RRQR compression**
  (:mod:`~volumential.fmm._bbq_aot_helpers._quad_kernels`): cancellation-free
  barycentric Lagrange differentiation via
  :func:`loopty.special.barycentric_weights_and_diff_matrix`, projected
  Gauss-Newton with ``LIRBreak``, and generic ``Real | Complex`` quadrature and
  block-parallel RRQR kernels.
- **Runtime thread control**: delegates directly to
  :func:`loopty.runtime.num_threads` / :func:`loopty.runtime.set_num_threads`.
"""

from __future__ import annotations

import threading
from typing import Any

from volumential.fmm._bbq_aot_helpers._bundle import (
    _EXT_EXTRA_CFLAGS,
    compile_bbq_stage_bundle,
)
from volumential.fmm._bbq_aot_helpers._wrappers import BBQAOTHelpers


_BBQ_AOT_LOCK = threading.Lock()
_BBQ_AOT_STATE: dict[str, Any] = {"initialized": False, "handle": None}


def load_bbq_aot_helpers() -> BBQAOTHelpers | None:
    """Load (or compile once into disk cache) the Loopty Fast BBQ helpers."""
    if _BBQ_AOT_STATE["initialized"]:
        return _BBQ_AOT_STATE["handle"]
    with _BBQ_AOT_LOCK:
        if _BBQ_AOT_STATE["initialized"]:
            return _BBQ_AOT_STATE["handle"]
        bundle, omp = compile_bbq_stage_bundle()
        handle: BBQAOTHelpers | None = (
            BBQAOTHelpers(bundle, openmp=omp) if bundle is not None else None
        )
        _BBQ_AOT_STATE["handle"] = handle
        _BBQ_AOT_STATE["initialized"] = True
        return handle


def bbq_aot_helpers_available() -> bool:
    """Return ``True`` when the compiled Loopty BBQ StageBundle is ready."""
    return load_bbq_aot_helpers() is not None


def bbq_aot_helpers_info() -> dict[str, Any]:
    """Return sanitized metadata for the active Loopty BBQ backend."""
    h = load_bbq_aot_helpers()
    return {
        "available": h is not None,
        "compiler": "loopty_stage_bundle" if h is not None else None,
        "openmp": bool(h.openmp) if h is not None else False,
        "flags": list(_EXT_EXTRA_CFLAGS) if h is not None else [],
        "backend": "loopty_stage_bundle",
    }


__all__ = [
    "BBQAOTHelpers",
    "bbq_aot_helpers_available",
    "bbq_aot_helpers_info",
    "load_bbq_aot_helpers",
]
