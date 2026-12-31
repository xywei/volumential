# SPDX-License-Identifier: MIT
"""Cached Loopty ``StageBundle`` native-C compilers for PDE recurrences."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from loopty import Schedule, StageBundle

from volumential._runtime import native_c_backend as _ncb
from volumential.fmm.pde_recurrence.compiled_kernels import (
    _kernels as _knl,
    _tables as _tbl,
)


def _resolve_backend(backend: _tbl.KernelBackend) -> Literal["loopty-c", "numpy"]:
    """Resolve ``"auto"`` to ``"loopty-c"`` when a C compiler is available."""
    if backend == "auto":
        return "loopty-c" if _ncb.native_c_available() else "numpy"
    if backend == "loopty-c" and not _ncb.native_c_available():
        return "numpy"
    return backend

def _default_vec_w(dtype: np.dtype[Any]) -> int:
    """Choose AVX-512 SIMD lane width: 8 for FP64, 16 for FP32."""
    return 16 if np.dtype(dtype) == np.dtype(np.float32) else 8

def _select_p2m_cap(order: int) -> int:
    """Select L1 scratch order capacity for tiled 3D ``P2M``."""
    return 36 if int(order) <= 36 else _tbl.MAX_FUSED_BESSEL_ORDER

def _sched_par_simd(knl: Any, par_loop: Any) -> Schedule:
    """Build a checked CPU schedule parallelizing *par_loop* and SIMD lanes."""
    sched = Schedule(knl)
    tags: dict[Any, str] = {par_loop: "threads"}
    for name in sched.loop_names():
        if name == "v" or name.startswith("v_"):
            tags[sched.loop(name)] = "lanes"
    return sched.tag(tags).with_host_isa()

def _compile_bundle(name: str, stages: Mapping[str, Schedule]) -> Any:
    """Compile *stages* in one ``cc`` invocation via :class:`StageBundle`."""
    caps = _ncb.probe_c_compiler()
    if caps is None:
        raise _ncb.NativeCUnavailableError(_ncb._NO_CC_MSG)
    with _ncb._with_volumential_cache_dir():
        return StageBundle(
            stages, name=name, openmp=True, opt_level=3, native=True,
            explicit_cc=caps.compiler, cache=True,
        ).compile()

@lru_cache(maxsize=4)
def _compile_apply_2term_stencil_c() -> Any:
    """Compile and cache the 2-term sparse stencil kernel."""
    spec = _knl.apply_2term_stencil_loopty_kernel.specialize(T_val=np.float64)
    return _ncb.compile_native_c_kernel(
        spec, lambda s: s.parallel(spec.b).with_host_isa()
    )

def _apply_sparse_right(
    mat: np.ndarray, stencil_t: _tbl._SparseStencil
) -> np.ndarray:
    """Compute ``mat @ op`` in :math:`O(N_{\\text{box}} p^2)` using ``op.T``."""
    c0, v0, c1, v1 = stencil_t
    if mat.shape[0] == 0:
        return np.zeros_like(mat, dtype=np.float64)
    if _resolve_backend("auto") == "loopty-c":
        mat_c = np.ascontiguousarray(mat, dtype=np.float64)
        out = np.empty_like(mat_c)
        _compile_apply_2term_stencil_c()(
            mat=mat_c, c0=c0, v0=v0, c1=c1, v1=v1, out=out
        )
        return out
    return mat[:, c0] * v0[None, :] + mat[:, c1] * v1[None, :]

_CORE_STAGES: tuple[tuple[str, Any, str, dict[str, Any]], ...] = (
    ("l2p_3d", _knl.l2p_laplace_3d_loopty_kernel, "pot.ch", {}),
    ("l2p_3d_w", _knl.l2p_weighted_3d_loopty_kernel, "pot.ch", {}),
    ("p2m_3d_mrhs", _knl.p2m_laplace_3d_mrhs_loopty_kernel, "mp.b", {}),
    ("l2p_3d_mrhs", _knl.l2p_laplace_3d_mrhs_loopty_kernel, "pot.ch", {}),
    ("miller_3d_h", _knl.miller_bessel_3d_loopty_kernel,
     "fn_out.ch", {"is_yukawa": 0}),
    ("miller_3d_y", _knl.miller_bessel_3d_loopty_kernel,
     "fn_out.ch", {"is_yukawa": 1}),
    ("affine_3d", _knl.affine_gauge_3d_loopty_kernel, "xt_out.ch", {}),
    ("p2m_2d", _knl.p2m_laplace_2d_loopty_kernel, "mp.b", {}),
    ("l2p_2d", _knl.l2p_laplace_2d_loopty_kernel, "pot.ch", {}),
    ("miller_2d", _knl.miller_bessel_2d_loopty_kernel, "fn_out.ch", {"h_cap": 96}),
    ("p2m_2d_w", _knl.p2m_weighted_2d_loopty_kernel, "mp.b", {}),
    ("l2p_2d_w", _knl.l2p_weighted_2d_loopty_kernel, "pot.ch", {}),
)

@lru_cache(maxsize=8)
def _core_bundle(dtype_str: str, vec_w: int) -> Any:
    """Compile all non-``p_cap`` 2D/3D PDE recurrence stages in one ``cc``."""
    dt, vw, stages = np.dtype(dtype_str), int(vec_w), {}
    for name, base, par_attr, extra in _CORE_STAGES:
        knl = base.specialize(T_val=dt, vec_w=vw, **extra)
        a_nm, l_nm = par_attr.split(".")
        stages[name] = _sched_par_simd(knl, getattr(getattr(knl, a_nm), l_nm))
    return _compile_bundle(f"pde_rec_core_{dt.name}_v{vw}", stages)

@lru_cache(maxsize=8)
def _p2m_3d_bundle(dtype_str: str, vec_w: int, p_cap: int = 36) -> Any:
    """Compile L1-tiled 3D Laplace & weighted P2M stages in one ``cc``."""
    dt, vw, pc = np.dtype(dtype_str), int(vec_w), int(p_cap)
    k0 = _knl.p2m_laplace_3d_loopty_kernel.specialize(T_val=dt, vec_w=vw, p_cap=pc)
    k1 = _knl.p2m_weighted_3d_loopty_kernel.specialize(T_val=dt, vec_w=vw, p_cap=pc)
    return _compile_bundle(
        f"pde_rec_p2m3d_{dt.name}_v{vw}_p{pc}",
        {"p2m_3d": _sched_par_simd(k0, k0.mp.b),
         "p2m_3d_w": _sched_par_simd(k1, k1.mp.b)},
    )

def _core_getter(key: str, doc: str) -> Callable[[str, int], Any]:
    """Build a typed stage handle accessor for *_core_bundle*."""
    def _get(dtype_str: str, vec_w: int) -> Any:
        """Return compiled stage handle from the core bundle."""
        return _core_bundle(dtype_str, vec_w)[key]
    _get.__doc__ = doc
    return _get

def _p2m3d_getter(key: str, doc: str) -> Callable[..., Any]:
    """Build a typed stage handle accessor for *_p2m_3d_bundle*."""
    def _get(dtype_str: str, vec_w: int, p_cap: int = 36) -> Any:
        """Return compiled 3D P2M stage handle from the P2M bundle."""
        return _p2m_3d_bundle(dtype_str, vec_w, p_cap)[key]
    _get.__doc__ = doc
    return _get

def _compile_miller_bessel_3d_c(dtype_str: str, vec_w: int, is_yukawa: int) -> Any:
    """Return compiled 3D Miller spherical Bessel stage handle."""
    key = "miller_3d_y" if int(is_yukawa) == 1 else "miller_3d_h"
    return _core_bundle(dtype_str, vec_w)[key]

_compile_p2m_laplace_3d_c = _p2m3d_getter("p2m_3d", "Compiled 3D Laplace P2M.")
_compile_p2m_weighted_3d_c = _p2m3d_getter("p2m_3d_w", "Compiled 3D weighted P2M.")
_compile_l2p_laplace_3d_c = _core_getter("l2p_3d", "Compiled 3D Laplace L2P.")
_compile_l2p_weighted_3d_c = _core_getter("l2p_3d_w", "Compiled 3D weighted L2P.")
_compile_p2m_laplace_3d_mrhs_c = _core_getter("p2m_3d_mrhs", "3D MRHS P2M.")
_compile_l2p_laplace_3d_mrhs_c = _core_getter("l2p_3d_mrhs", "3D MRHS L2P.")
_compile_affine_gauge_3d_c = _core_getter("affine_3d", "3D affine-gauge stage.")
_compile_p2m_laplace_2d_c = _core_getter("p2m_2d", "Compiled 2D Laplace P2M.")
_compile_l2p_laplace_2d_c = _core_getter("l2p_2d", "Compiled 2D Laplace L2P.")
_compile_miller_bessel_2d_c = _core_getter("miller_2d", "2D Miller Bessel stage.")
_compile_p2m_weighted_2d_c = _core_getter("p2m_2d_w", "Compiled 2D weighted P2M.")
_compile_l2p_weighted_2d_c = _core_getter("l2p_2d_w", "Compiled 2D weighted L2P.")
