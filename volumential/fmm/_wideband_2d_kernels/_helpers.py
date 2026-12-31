# SPDX-License-Identifier: MIT
"""Compiled 100%-Loopty StageBundle facade for 2D wideband Helmholtz FMM.

Compiles all 9 checked Loopty ``@kernel(non_polyhedral=True)`` stages (Hankel,
List-1 P2P, direct, P2M, L2P, List-3, List-4, Rokhlin-7 tables, and Stockham
2/3/4/5 FFT) in **one** disk-cached :class:`~loopty.StageBundle` per precision
(``float64`` or ``float32``) with zero external C99 modules.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np
from loopty import Schedule

from ._eval_kernels import (
    build_rokhlin_tables_7_hat_2d_kernel,
    eval_cyl_exp_to_tgt_2d_kernel,
    eval_cyl_src_to_exp_2d_kernel,
    eval_direct_2d_kernel,
    eval_p2p_list1_2d_kernel,
)
from ._special_math import (
    ROKHLIN_BASE_DX,
    ROKHLIN_BASE_DY,
    WATSON_U2,
    WATSON_WE,
    hankel01_batch_2d_kernel,
)
from volumential.fmm._wideband_core import (
    WIDEBAND_EXTRA_CFLAGS,
    VerifiedLooptyManifest,
    apply_num_threads,
    build_fft_batch_schedule,
    compile_wideband_stage_bundle,
    run_fft_235_batch,
)


_EXT_LIB_LOCK = threading.Lock()
_BUNDLE_CACHE: dict[str, Wideband2DAOTHelpers | None] = {}
_EXT_EXTRA_CFLAGS_2D: tuple[str, ...] = WIDEBAND_EXTRA_CFLAGS


def _build_2d_schedules(
    real_dtype: np.dtype[Any], *, openmp: bool
) -> dict[str, Schedule]:
    """Build checked ``Schedule`` entries for all 7 2D LIR stages."""
    dt = np.dtype(real_dtype)
    p2p = Schedule(eval_p2p_list1_2d_kernel.specialize(T_e2d=dt))
    direct = Schedule(eval_direct_2d_kernel.specialize(T_e2d=dt))
    s2e = Schedule(eval_cyl_src_to_exp_2d_kernel.specialize(T_e2d=dt))
    e2t = Schedule(eval_cyl_exp_to_tgt_2d_kernel.specialize(T_e2d=dt))
    h01 = Schedule(hankel01_batch_2d_kernel)
    hat7 = Schedule(build_rokhlin_tables_7_hat_2d_kernel)
    if openmp:
        h01 = h01.parallelize_disjoint("i")
        p2p = p2p.parallelize_disjoint(
            "li",
            waive_reason="List-1 leaves own disjoint [tgt_start, tgt_end) slices",
        ).schedule_dynamic("li", policy="dynamic", chunk=4)
        direct = direct.parallelize_disjoint("i")
        s2e = s2e.parallelize_disjoint(
            "gi",
            waive_reason="Groups target distinct grp_tgt_loc level boxes",
        ).schedule_dynamic("gi", policy="dynamic", chunk=4)
        e2t = e2t.parallelize_disjoint(
            "gi",
            waive_reason=(
                "Target groups own disjoint [grp_tgt_start, grp_tgt_end) slices"
            ),
        ).schedule_dynamic("gi", policy="dynamic", chunk=4)
        hat7 = hat7.parallelize_disjoint("o").schedule_dynamic(
            "o", policy="dynamic", chunk=1
        )
    return {
        "hankel01_batch": h01,
        "eval_p2p_list1": p2p,
        "eval_direct": direct,
        "eval_cyl_src_to_exp": s2e,
        "eval_cyl_exp_to_tgt": e2t,
        "build_rokhlin_hat7": hat7,
        "fft_235_batch": build_fft_batch_schedule(dt, openmp=openmp),
    }


class Wideband2DAOTHelpers:
    """100%-Loopty compiled ``StageBundle`` handle for 2D wideband Helmholtz FMM."""

    def __init__(self, stage_bundle: Any, real_dtype: np.dtype[Any]) -> None:
        """Bind compiled Loopty :class:`~loopty.CompiledStageBundle`."""
        self._bundle = stage_bundle
        self._real_dtype = np.dtype(real_dtype)
        self._manifest = VerifiedLooptyManifest(
            name=f"volumential_wh2d_{self._real_dtype.name}"
        )

    @property
    def manifest(self) -> VerifiedLooptyManifest:
        """Return manifest descriptor (zero external C modules)."""
        return self._manifest

    @property
    def stage_bundle(self) -> Any:
        """Return the underlying compiled Loopty ``StageBundle``."""
        return self._bundle

    @property
    def real_dtype(self) -> np.dtype[Any]:
        """Return the specialized floating-point dtype (``float64``/``float32``)."""
        return self._real_dtype

    def fft_batch(
        self,
        in_r: np.ndarray,
        in_i: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray,
        sign: int,
        num_threads: int = 0,
    ) -> None:
        """Run checked Loopty Stockham 2/3/4/5 batch FFT."""
        apply_num_threads(num_threads)
        run_fft_235_batch(self._bundle, in_r, in_i, out_r, out_i, sign)

    def build_rokhlin_tables_7(
        self,
        l_ord: int,
        p_sig: int,
        h: float,
        kr: float,
        ki: float,
        active_orbit: np.ndarray,
        num_threads: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build 7 canonical D4-orbit Rokhlin tables in FP64 via Loopty bundle."""
        apply_num_threads(num_threads)
        that_r = np.zeros((7, p_sig), dtype=np.float64)
        that_i = np.zeros((7, p_sig), dtype=np.float64)
        self._bundle["build_rokhlin_hat7"](
            l_ord=int(l_ord),
            h=float(h),
            kr=float(kr),
            ki=float(ki),
            active_orbit=active_orbit,
            base_dx=ROKHLIN_BASE_DX,
            base_dy=ROKHLIN_BASE_DY,
            watson_u2=WATSON_U2,
            watson_we=WATSON_WE,
            that_r=that_r,
            that_i=that_i,
        )
        t7_r = np.zeros((7, p_sig), dtype=np.float64)
        t7_i = np.zeros((7, p_sig), dtype=np.float64)
        act_ids = np.flatnonzero(active_orbit != 0)
        if act_ids.size > 0:
            sub_in_r = np.ascontiguousarray(that_r[act_ids], dtype=np.float64)
            sub_in_i = np.ascontiguousarray(that_i[act_ids], dtype=np.float64)
            sub_out_r = np.empty_like(sub_in_r)
            sub_out_i = np.empty_like(sub_in_i)
            # Always run table IFFT in FP64 (using the FP64 bundle if self is FP32)
            f64_lib = (
                self
                if self._real_dtype == np.dtype(np.float64)
                else load_wideband_2d_aot_helpers("<f8")
            )
            assert f64_lib is not None
            run_fft_235_batch(
                f64_lib.stage_bundle, sub_in_r, sub_in_i, sub_out_r, sub_out_i, 1
            )
            t7_r[act_ids] = sub_out_r
            t7_i[act_ids] = sub_out_i
        return t7_r, t7_i

    def test_hankel01_batch_c(
        self,
        n: int,
        zr: np.ndarray,
        zi: np.ndarray,
        h0r: np.ndarray,
        h0i: np.ndarray,
        h1r: np.ndarray,
        h1i: np.ndarray,
    ) -> None:
        """Evaluate ``H_0^(1)(z)`` and ``H_1^(1)(z)`` via checked Loopty kernel."""
        n_int = int(n)
        if n_int <= 0:
            return
        self._bundle["hankel01_batch"](
            zr=zr[:n_int],
            zi=zi[:n_int],
            watson_u2=WATSON_U2,
            watson_we=WATSON_WE,
            h0r=h0r[:n_int],
            h0i=h0i[:n_int],
            h1r=h1r[:n_int],
            h1i=h1i[:n_int],
        )

    def test_fft_235_c(
        self,
        n: int,
        in_r: np.ndarray,
        in_i: np.ndarray,
        out_r: np.ndarray,
        out_i: np.ndarray,
        sign: int,
    ) -> int:
        """Run checked Loopty Stockham 2/3/4/5 1D FFT test entrypoint."""
        n_int = int(n)
        if n_int <= 0:
            return 0
        run_fft_235_batch(
            self._bundle,
            in_r[:n_int],
            in_i[:n_int],
            out_r[:n_int],
            out_i[:n_int],
            int(sign),
        )
        return 0


def load_wideband_2d_aot_helpers(
    real_dtype_str: str = "<f8",
) -> Wideband2DAOTHelpers | None:
    """Compile (cached) and return the 100%-Loopty 2D wideband ``StageBundle``."""
    dt = np.dtype(real_dtype_str)
    key = dt.str
    if key in _BUNDLE_CACHE:
        return _BUNDLE_CACHE[key]
    with _EXT_LIB_LOCK:
        if key in _BUNDLE_CACHE:
            return _BUNDLE_CACHE[key]
        bundle = compile_wideband_stage_bundle(
            f"volumential_wh2d_bundle_{dt.name}",
            lambda omp: _build_2d_schedules(dt, openmp=omp),
        )
        handle = Wideband2DAOTHelpers(bundle, dt) if bundle is not None else None
        _BUNDLE_CACHE[key] = handle
        return handle


def wideband_2d_aot_helpers_available() -> bool:
    """Return ``True`` if the compiled Loopty 2D wideband backend is available."""
    return load_wideband_2d_aot_helpers("<f8") is not None
