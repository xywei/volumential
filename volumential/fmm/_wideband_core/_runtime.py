# SPDX-License-Identifier: MIT
"""Shared StageBundle compilation, OpenMP thread control, and buffer helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from loopty import Schedule, StageBundle
from loopty.runtime import set_num_threads


WIDEBAND_EXTRA_CFLAGS: tuple[str, ...] = (
    "-fno-wrapv",
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-fno-trapping-math",
)


@dataclass(frozen=True)
class VerifiedLooptyManifest:
    """Manifest descriptor for 100%-Loopty wideband bundles (zero external C)."""

    name: str
    artifacts: tuple[str, ...] = ("stage_bundle",)
    external_modules: tuple[Any, ...] = ()


def apply_num_threads(num_threads: int) -> None:
    """Configure Loopty's OpenMP runtime thread count when ``num_threads > 0``."""
    nt = int(num_threads)
    if nt > 0:
        set_num_threads(nt)


def distinct_grad_buffers(
    dim: int,
    pg: int,
    real_dtype: np.dtype,
    *grads: np.ndarray,
) -> tuple[np.ndarray, ...]:
    """Return caller gradient buffers when ``pg == 2`` or distinct 1-elem dummies."""
    if int(pg) == 2:
        return grads
    dt = np.dtype(real_dtype)
    return tuple(np.empty(1, dtype=dt) for _ in range(2 * dim))


def compile_wideband_stage_bundle(
    name: str,
    build_schedules: Callable[[bool], dict[str, Schedule]],
    *,
    extra_flags: tuple[str, ...] = WIDEBAND_EXTRA_CFLAGS,
) -> Any | None:
    """Compile a disk-cached Loopty ``StageBundle`` with OpenMP/ISA fallback."""
    for omp, native in ((True, True), (False, True), (False, False)):
        try:
            stages = build_schedules(omp)
            bundle = StageBundle(
                stages,
                name=name,
                openmp=omp,
                opt_level=3,
                native=native,
                extra_flags=extra_flags,
                cache=True,
            )
            return bundle.compile()
        except Exception:
            continue
    return None


def run_fft_235_batch(
    bundle: Any,
    in_r: np.ndarray,
    in_i: np.ndarray,
    out_r: np.ndarray,
    out_i: np.ndarray,
    sign: int,
    *,
    stage_name: str = "fft_235_batch",
) -> None:
    """Execute checked Loopty Stockham 2/3/4/5 batch FFT (in- or out-of-place)."""
    if in_r.size == 0:
        return
    in_r_2d = np.ascontiguousarray(in_r)
    in_i_2d = np.ascontiguousarray(in_i)
    if in_r_2d.ndim == 1:
        in_r_2d = in_r_2d[None, :]
        in_i_2d = in_i_2d[None, :]
        out_r_2d = out_r[None, :]
        out_i_2d = out_i[None, :]
    else:
        out_r_2d = out_r
        out_i_2d = out_i
    if np.shares_memory(in_r_2d, out_r_2d) or np.shares_memory(in_i_2d, out_i_2d):
        in_r_2d = np.array(in_r_2d, copy=True)
        in_i_2d = np.array(in_i_2d, copy=True)
    tmp_r = np.empty_like(out_r_2d)
    tmp_i = np.empty_like(out_i_2d)
    bundle[stage_name](
        in_r=in_r_2d,
        in_i=in_i_2d,
        out_r=out_r_2d,
        out_i=out_i_2d,
        tmp_r=tmp_r,
        tmp_i=tmp_i,
        sign=int(sign),
    )
