# SPDX-License-Identifier: MIT
"""Compiled 100%-Loopty StageBundle facade for 2D wideband Helmholtz FMM."""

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
    WidebandStageBundleBase,
    apply_num_threads,
    build_fft_batch_schedule,
    load_cached_wideband_bundle,
    run_fft_235_batch,
)


_EXT_LIB_LOCK = threading.Lock()
_BUNDLE_CACHE: dict[str, Wideband2DAOTHelpers | None] = {}
_EXT_EXTRA_CFLAGS_2D: tuple[str, ...] = WIDEBAND_EXTRA_CFLAGS


def _build_2d_schedules(
    real_dtype: np.dtype[Any], openmp: bool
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
            "li", waive_reason="List-1 leaves own disjoint target slices",
        ).schedule_dynamic("li", policy="dynamic", chunk=4)
        direct = direct.parallelize_disjoint("i")
        s2e = s2e.parallelize_disjoint(
            "gi", waive_reason="Groups target distinct grp_tgt_loc level boxes",
        ).schedule_dynamic("gi", policy="dynamic", chunk=4)
        e2t = e2t.parallelize_disjoint(
            "gi", waive_reason="Target groups own disjoint target slices",
        ).schedule_dynamic("gi", policy="dynamic", chunk=4)
        hat7 = hat7.parallelize_disjoint("o").schedule_dynamic(
            "o", policy="dynamic", chunk=1
        )
    return {
        "hankel01_batch": h01, "eval_p2p_list1": p2p, "eval_direct": direct,
        "eval_cyl_src_to_exp": s2e, "eval_cyl_exp_to_tgt": e2t,
        "build_rokhlin_hat7": hat7,
        "fft_235_batch": build_fft_batch_schedule(dt, openmp=openmp),
    }


class Wideband2DAOTHelpers(WidebandStageBundleBase):
    """100%-Loopty compiled ``StageBundle`` handle for 2D wideband Helmholtz FMM."""

    _manifest_prefix = "volumential_wh2d"

    def build_rokhlin_tables_7(
        self, l_ord: int, p_sig: int, h: float, kr: float, ki: float,
        active_orbit: np.ndarray, num_threads: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build 7 canonical D4-orbit Rokhlin tables in FP64 via Loopty bundle."""
        apply_num_threads(num_threads)
        that_r = np.zeros((7, p_sig), dtype=np.float64)
        that_i = np.zeros((7, p_sig), dtype=np.float64)
        self._bundle["build_rokhlin_hat7"](
            l_ord=int(l_ord), h=float(h), kr=float(kr), ki=float(ki),
            active_orbit=active_orbit, base_dx=ROKHLIN_BASE_DX,
            base_dy=ROKHLIN_BASE_DY, watson_u2=WATSON_U2,
            watson_we=WATSON_WE, that_r=that_r, that_i=that_i,
        )
        t7_r = np.zeros((7, p_sig), dtype=np.float64)
        t7_i = np.zeros((7, p_sig), dtype=np.float64)
        act_ids = np.flatnonzero(active_orbit != 0)
        if act_ids.size > 0:
            sub_in_r = np.ascontiguousarray(that_r[act_ids], dtype=np.float64)
            sub_in_i = np.ascontiguousarray(that_i[act_ids], dtype=np.float64)
            sub_out_r, sub_out_i = np.empty_like(sub_in_r), np.empty_like(sub_in_i)
            f64_lib = (
                self
                if self._real_dtype == np.dtype(np.float64)
                else load_wideband_2d_aot_helpers("<f8")
            )
            assert f64_lib is not None
            run_fft_235_batch(
                f64_lib.stage_bundle, sub_in_r, sub_in_i, sub_out_r, sub_out_i, 1
            )
            t7_r[act_ids], t7_i[act_ids] = sub_out_r, sub_out_i
        return t7_r, t7_i

    def test_hankel01_batch_c(
        self, n: int, zr: np.ndarray, zi: np.ndarray, h0r: np.ndarray,
        h0i: np.ndarray, h1r: np.ndarray, h1i: np.ndarray,
    ) -> None:
        """Evaluate ``H_0^(1)(z)`` and ``H_1^(1)(z)`` via checked Loopty kernel."""
        n_int = int(n)
        if n_int <= 0:
            return
        self._bundle["hankel01_batch"](
            zr=zr[:n_int], zi=zi[:n_int], watson_u2=WATSON_U2,
            watson_we=WATSON_WE, h0r=h0r[:n_int], h0i=h0i[:n_int],
            h1r=h1r[:n_int], h1i=h1i[:n_int],
        )

    def test_fft_235_c(
        self, n: int, in_r: np.ndarray, in_i: np.ndarray,
        out_r: np.ndarray, out_i: np.ndarray, sign: int,
    ) -> int:
        """Run checked Loopty Stockham 2/3/4/5 1D FFT test entrypoint."""
        return self._run_fft_1d_test(n, in_r, in_i, out_r, out_i, sign)


def load_wideband_2d_aot_helpers(
    real_dtype_str: str = "<f8",
) -> Wideband2DAOTHelpers | None:
    """Compile (cached) and return the 100%-Loopty 2D wideband ``StageBundle``."""
    return load_cached_wideband_bundle(
        _BUNDLE_CACHE, _EXT_LIB_LOCK, real_dtype_str,
        "volumential_wh2d_bundle", _build_2d_schedules, Wideband2DAOTHelpers,
    )


def wideband_2d_aot_helpers_available() -> bool:
    """Return ``True`` if the compiled Loopty 2D wideband backend is available."""
    return load_wideband_2d_aot_helpers("<f8") is not None
