# SPDX-License-Identifier: MIT
"""Compiled 100%-Loopty StageBundle facade for 3D wideband Helmholtz FMM."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from ._lir_high import build_high_schedules
from ._lir_low_sh import build_low_sh_schedules
from ._lir_low_trans import build_low_trans_schedules
from ._lir_p2p import build_p2p_schedules
from volumential.fmm._wideband_core import (
    WidebandStageBundleBase,
    apply_num_threads,
    build_fft_batch_schedule,
    load_cached_wideband_bundle,
)


_EXT_LIB_LOCK_3D = threading.Lock()
_BUNDLE_CACHE_3D: dict[str, Wideband3DAOTHelpers | None] = {}


def _build_3d_schedules(
    real_dtype: np.dtype[Any], openmp: bool
) -> dict[str, Any]:
    """Assemble all 16 checked Loopty LIR schedules for 3D wideband FMM."""
    dt = np.dtype(real_dtype)
    stages: dict[str, Any] = {}
    for fn in (
        build_p2p_schedules, build_low_sh_schedules,
        build_low_trans_schedules, build_high_schedules,
    ):
        stages.update(fn(dt, openmp=openmp))
    stages["fft_235_batch"] = build_fft_batch_schedule(dt, openmp=openmp)
    return stages


class Wideband3DAOTHelpers(WidebandStageBundleBase):
    """100%-Loopty compiled ``StageBundle`` handle for 3D wideband Helmholtz FMM."""

    _manifest_prefix = "volumential_wh3d"

    def run_m2l_pw_axis(
        self, *, n_boxes: int, p: int, use_rot: int, rot_r: np.ndarray,
        rot_i: np.ndarray, rot_off: np.ndarray, plan: Any,
        pos_csr: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        neg_csr: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        m_r: np.ndarray, m_i: np.ndarray, l_r: np.ndarray, l_i: np.ndarray,
        num_threads: int = 0,
    ) -> None:
        """Execute 3-stage 6-cone plane-wave M2L for one axis pair."""
        apply_num_threads(num_threads)
        nb = int(n_boxes)
        if nb <= 0 or plan.n_rad <= 0 or plan.n_dir <= 0:
            return
        p_i, n_rad, n_dir = int(p), int(plan.n_rad), int(plan.n_dir)
        rm = plan.ring_m[:n_rad]
        max_m = int(np.max(rm))
        dft_klim = np.minimum(np.int32(p_i), rm // 2).astype(np.int32)
        dft_off = np.zeros(n_rad + 1, dtype=np.int32)
        np.cumsum((dft_klim + 1) * rm, out=dft_off[1:])
        dft_sz = max(int(dft_off[n_rad]), 1)
        dft_c = np.zeros(dft_sz, dtype=np.float64)
        dft_s = np.zeros(dft_sz, dtype=np.float64)
        r_off = plan.ring_off[: n_rad + 1]
        self._bundle["eval_m2l_pw_dft_prep_3d_lir"](
            r_off, rm, dft_off, dft_klim,
            plan.cos_phi[:n_dir], plan.sin_phi[:n_dir], dft_c, dft_s,
        )
        wp_r = np.zeros((nb, n_dir), dtype=np.float64)
        wp_i = np.zeros((nb, n_dir), dtype=np.float64)
        wn_r = np.zeros((nb, n_dir), dtype=np.float64)
        wn_i = np.zeros((nb, n_dir), dtype=np.float64)
        self._bundle["eval_m2l_pw_m2e_3d_lir"](
            p_i, int(use_rot), max_m, 2 * p_i + 1, rot_r, rot_i, rot_off,
            r_off, rm, dft_off, dft_klim, dft_c, dft_s,
            plan.qm2e_r, plan.qm2e_i, m_r, m_i, wp_r, wp_i, wn_r, wn_i,
        )
        d32 = np.zeros(1, dtype=np.int32)
        p_ptr, p_src, p_uv, p_dw = pos_csr
        n_ptr, n_src, n_uv, n_dw = neg_csr
        self._bundle["eval_m2l_pw_e2el_3d_lir"](
            p_i, int(use_rot), max_m, rot_r, rot_i, rot_off,
            r_off, rm, dft_off, dft_klim, dft_c, dft_s,
            plan.qe2l_r, plan.qe2l_i, plan.t_uv_r, plan.t_uv_i,
            plan.t_w_r, plan.t_w_i, p_ptr[: nb + 1],
            p_src if p_src.size > 0 else d32, p_uv if p_uv.size > 0 else d32,
            p_dw if p_dw.size > 0 else d32, n_ptr[: nb + 1],
            n_src if n_src.size > 0 else d32, n_uv if n_uv.size > 0 else d32,
            n_dw if n_dw.size > 0 else d32, wp_r, wp_i, wn_r, wn_i, l_r, l_i,
        )

    def test_fft_235_3d_c(
        self, n: int, in_r: np.ndarray, in_i: np.ndarray,
        out_r: np.ndarray, out_i: np.ndarray, sign: int,
    ) -> int:
        """Run checked Loopty Stockham 2/3/4/5 1D FFT test entrypoint."""
        return self._run_fft_1d_test(n, in_r, in_i, out_r, out_i, sign)


def load_wideband_3d_aot_helpers(
    real_dtype_str: str = "<f8",
) -> Wideband3DAOTHelpers | None:
    """Compile (cached) and return the 100%-Loopty 3D wideband ``StageBundle``."""
    return load_cached_wideband_bundle(
        _BUNDLE_CACHE_3D, _EXT_LIB_LOCK_3D, real_dtype_str,
        "volumential_wh3d_bundle", _build_3d_schedules, Wideband3DAOTHelpers,
    )


def wideband_3d_aot_helpers_available() -> bool:
    """Return ``True`` if the compiled Loopty 3D wideband backend works."""
    return load_wideband_3d_aot_helpers("<f8") is not None
