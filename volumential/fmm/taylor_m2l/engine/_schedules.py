# SPDX-License-Identifier: MIT
"""Cached Loopty schedule wrappers and internal helpers for TaylorM2L engine."""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import (
    to_host as _runtime_to_host,
)
from volumential.fmm.taylor_m2l.kernels import (
    launch_2d,
    taylor_dense_matvec_complex_schedule,
    taylor_dense_matvec_schedule,
    taylor_e2e_sep_csr_schedule,
    taylor_e2e_sep_fp16_csr_schedule,
    taylor_e2t_bessel_radial_schedule,
    taylor_l2p_volume_schedule,
    taylor_list34_csr_schedule,
    taylor_m2m_apply_wh_schedule,
    taylor_sparse_apply_schedule,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array


def _is_cl_array(obj: Any) -> bool:
    """Return ``True`` if *obj* is a ``pyopencl`` array without importing it."""
    cla_mod = sys.modules.get("pyopencl.array")
    if cla_mod is None:
        return False
    arr_cls = getattr(cla_mod, "Array", None)
    return arr_cls is not None and isinstance(obj, arr_cls)


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for TaylorM2L OpenCL."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL TaylorM2L support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


def _engine_to_host(queue: Any, ary: Any) -> Any:
    """Resolve ``to_host`` via the engine package facade for monkeypatchability."""
    pkg = sys.modules.get("volumential.fmm.taylor_m2l.engine")
    fn = (
        getattr(pkg, "to_host", _runtime_to_host)
        if pkg is not None
        else _runtime_to_host
    )
    return fn(queue, ary)

logger = logging.getLogger(__name__)


# Cached accumulate=False / accumulate=True schedule wrappers
@lru_cache(maxsize=64)
def _m2m_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_m2m_apply_wh_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def _sparse_ow_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_sparse_apply_schedule(tk, wg, owg, accumulate=False)


@lru_cache(maxsize=64)
def _sparse_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_sparse_apply_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def _dense_ow_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_dense_matvec_schedule(tk, wg, owg, accumulate=False)


@lru_cache(maxsize=64)
def _dense_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_dense_matvec_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def _dense_cplx_ow_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_dense_matvec_complex_schedule(tk, wg, owg, accumulate=False)


@lru_cache(maxsize=64)
def _dense_cplx_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_dense_matvec_complex_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def _l2p_ow_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_l2p_volume_schedule(tk, wg, owg, accumulate=False)


@lru_cache(maxsize=64)
def _list34_ow_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_list34_csr_schedule(tk, wg, owg, accumulate=False)


@lru_cache(maxsize=64)
def _list34_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_list34_csr_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def _e2t_bessel_ow_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_e2t_bessel_radial_schedule(tk, wg, owg, accumulate=False)


@lru_cache(maxsize=64)
def _e2t_bessel_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1):
    return taylor_e2t_bessel_radial_schedule(tk, wg, owg, accumulate=True)



class _HostTimingFuture:
    """Zero-OpenCL wall-time future compatible with :class:`TimingRecorder`."""

    def __init__(self, elapsed_s: float) -> None:
        """Record elapsed host wall time in seconds."""
        self._elapsed_s = float(elapsed_s)

    def __call__(self) -> float:
        """Return recorded wall time in seconds."""
        return self._elapsed_s


class _SplitComplexLevel:
    """Split-complex SoA ``(re, im)`` expansion buffer for one tree level."""

    def __init__(self, re: pyopencl.array.Array, im: pyopencl.array.Array) -> None:
        """Store real and imaginary device arrays."""
        self.re = re
        self.im = im

    def __iadd__(self, other: _SplitComplexLevel) -> _SplitComplexLevel:
        """In-place complex addition."""
        self.re += other.re
        self.im += other.im
        return self

    def __add__(self, other: _SplitComplexLevel) -> _SplitComplexLevel:
        """Out-of-place complex addition."""
        return _SplitComplexLevel(self.re + other.re, self.im + other.im)


def _real_levels(levels: Any, is_complex: bool) -> list[list[Any]]:
    """Return per-level real arrays, for complex data the real parts first."""
    if not is_complex:
        return [list(levels)]
    return [[lv.re for lv in levels], [lv.im for lv in levels]]


def _any_pairs(infos: Any) -> bool:
    """Return whether any level of a List 3 has pairs."""
    counts = (int(getattr(inf, "count", 0)) for inf in infos if inf is not None)
    return any(n > 0 for n in counts)


class _LevelExpansionList(list):
    """Per-level expansion list supporting ``+`` and ``+=`` for native drivers."""

    def __iadd__(self, other: Any) -> _LevelExpansionList:
        """In-place level-wise addition."""
        for i in range(len(self)):
            self[i] += other[i]
        return self

    def __add__(self, other: Any) -> _LevelExpansionList:
        """Out-of-place level-wise addition."""
        out = _LevelExpansionList()
        for i in range(len(self)):
            out.append(self[i] + other[i])
        return out


class _TaylorTreeIndepProxy:
    """Minimal tree-independent metadata container expected by
    ``BasePDEConformingEngine``.
    """

    def __init__(self, target_kernels: Sequence[Any]) -> None:
        """Store *target_kernels* tuple."""
        self.target_kernels = tuple(target_kernels)


def _quantize_fp16_box_rows(
    queue: cl.CommandQueue,
    arr_dev: pyopencl.array.Array,
    allocator: Any,
) -> tuple[pyopencl.array.Array, pyopencl.array.Array]:
    """Per-box rescale *arr_dev* ``(n_b, n_exp)`` into IEEE-754 binary16 ``uint16`` +
    FP32 scale.
    """
    _, cla = _require_pyopencl()
    host = np.asarray(_engine_to_host(queue, arr_dev), dtype=np.float32)
    row_max = np.max(np.abs(host), axis=1)
    scales = np.where(
        row_max > 0.0,
        np.maximum(row_max / np.float32(32768.0), np.float32(1e-30)),
        np.float32(1.0),
    ).astype(np.float32)
    scaled = np.where(
        row_max[:, None] > 0.0, host / scales[:, None], np.float32(0.0)
    )
    bits = np.ascontiguousarray(scaled.astype(np.float16)).view(np.uint16)
    return (
        cla.to_device(queue, bits, allocator=allocator),
        cla.to_device(queue, np.ascontiguousarray(scales), allocator=allocator),
    )


def _run_sep_e2e_csr(
    queue: cl.CommandQueue,
    w_re: pyopencl.array.Array,
    w_im: pyopencl.array.Array,
    dec_pow: pyopencl.array.Array,
    u_re_pow: pyopencl.array.Array,
    u_im_pow: pyopencl.array.Array,
    v_re_pow: pyopencl.array.Array,
    v_im_pow: pyopencl.array.Array,
    cid_du_abs: pyopencl.array.Array,
    cid_du_sgn: pyopencl.array.Array,
    cid_dv_abs: pyopencl.array.Array,
    cid_dv_sgn: pyopencl.array.Array,
    cid_dd_idx: pyopencl.array.Array,
    pair_sbox_rows: Rows,
    pair_cid_rows: Rows,
    v_re: pyopencl.array.Array,
    v_im: pyopencl.array.Array,
    *,
    use_fp16_storage: bool,
    transform: str,
    allocator: Any,
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Launch separable 1D-factored E2E (FP64, FP32, or FP16-mixed)."""
    n_tgt, n_exp = int(v_re.shape[0]), int(v_re.shape[1])
    if use_fp16_storage:
        for ev in wait_for:
            ev.wait()
        wr_b, wr_s = _quantize_fp16_box_rows(queue, w_re, allocator)
        wi_b, wi_s = _quantize_fp16_box_rows(queue, w_im, allocator)
        evt = launch_2d(
            taylor_e2e_sep_fp16_csr_schedule,
            queue,
            transform,
            n_exp,
            n_tgt,
            (),
            {
                "w_re_bits": wr_b,
                "w_im_bits": wi_b,
                "w_re_scales": wr_s,
                "w_im_scales": wi_s,
                "dec_pow": dec_pow,
                "u_re_pow": u_re_pow,
                "u_im_pow": u_im_pow,
                "v_re_pow": v_re_pow,
                "v_im_pow": v_im_pow,
                "cid_du_abs": cid_du_abs,
                "cid_du_sgn": cid_du_sgn,
                "cid_dv_abs": cid_dv_abs,
                "cid_dv_sgn": cid_dv_sgn,
                "cid_dd_idx": cid_dd_idx,
                "pair_sbox": pair_sbox_rows,
                "pair_cid": pair_cid_rows,
                "v_re": v_re,
                "v_im": v_im,
            },
            wait_for=None,
        )
        evt.wait()
        del wr_b, wr_s, wi_b, wi_s
        return evt

    dt = np.dtype(v_re.dtype)
    return launch_2d(
        taylor_e2e_sep_csr_schedule,
        queue,
        transform,
        n_exp,
        n_tgt,
        (("T_val", dt), ("T_mat", dt), ("T_out", dt)),
        {
            "w_re": w_re,
            "w_im": w_im,
            "dec_pow": dec_pow,
            "u_re_pow": u_re_pow,
            "u_im_pow": u_im_pow,
            "v_re_pow": v_re_pow,
            "v_im_pow": v_im_pow,
            "cid_du_abs": cid_du_abs,
            "cid_du_sgn": cid_du_sgn,
            "cid_dv_abs": cid_dv_abs,
            "cid_dv_sgn": cid_dv_sgn,
            "cid_dd_idx": cid_dd_idx,
            "pair_sbox": pair_sbox_rows,
            "pair_cid": pair_cid_rows,
            "v_re": v_re,
            "v_im": v_im,
        },
        wait_for=wait_for,
    )
