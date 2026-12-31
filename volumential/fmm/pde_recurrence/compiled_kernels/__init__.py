# SPDX-License-Identifier: MIT
"""Loopty-compiled 2D & 3D PDE recurrence ``P2M`` / ``L2P`` kernels."""

from __future__ import annotations

import contextlib
from typing import Any

from volumential.fmm.pde_recurrence.compiled_kernels import (
    _compile,
    _eval,
    _kernels,
    _tables,
)
from volumential.fmm.pde_recurrence.compiled_kernels._tables import (
    KernelBackend as KernelBackend,
    ScatteredBoxChunks as ScatteredBoxChunks,
)


__all__ = [
    "MAX_FUSED_BESSEL_ORDER", "KernelBackend", "ScatteredBoxChunks",
    "affine_gauge_3d_loopty_kernel", "apply_2term_stencil_loopty_kernel",
    "l2p_anisotropic_3d", "l2p_helmholtz_2d", "l2p_helmholtz_3d",
    "l2p_laplace_2d", "l2p_laplace_2d_loopty_kernel", "l2p_laplace_3d",
    "l2p_laplace_3d_loopty_kernel", "l2p_laplace_3d_mrhs_loopty_kernel",
    "l2p_laplace_grad_3d", "l2p_stokes_3d", "l2p_weighted_2d_loopty_kernel",
    "l2p_weighted_3d_loopty_kernel", "l2p_yukawa_3d",
    "miller_bessel_2d_loopty_kernel", "miller_bessel_3d_loopty_kernel",
    "p2m_anisotropic_3d", "p2m_helmholtz_2d", "p2m_helmholtz_3d",
    "p2m_laplace_2d", "p2m_laplace_2d_loopty_kernel", "p2m_laplace_3d",
    "p2m_laplace_3d_loopty_kernel", "p2m_laplace_3d_mrhs_loopty_kernel",
    "p2m_laplace_dipole_3d", "p2m_stokes_3d", "p2m_weighted_2d_loopty_kernel",
    "p2m_weighted_3d_loopty_kernel", "p2m_yukawa_3d", "pack_csr_box_chunks",
    "stokes_3d_mode_slices",
]

for _m in (_tables, _kernels, _compile, _eval):
    for _k, _v in vars(_m).items():
        if (not _k.startswith("__") and _k not in globals()
                and (_k in __all__ or _k.startswith("_"))):
            globals()[_k] = _v
for _n in __all__:
    _o = globals().get(_n)
    if _o is not None and getattr(_o, "__module__", "").startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _m, _k, _v, _n, _o

def __getattr__(name: str) -> Any:
    """Resolve dynamic package attributes for static type checkers."""
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
