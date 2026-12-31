# SPDX-License-Identifier: MIT
"""Compiled 100%-Loopty StageBundle facade for 3D wideband Helmholtz FMM.

Compiles all 16 checked Loopty ``@kernel(non_polyhedral=True)`` stages (List-1
P2P, direct, low-frequency SH P2M/L2P/List-3/List-4, coaxial M2M/L2L, 6-cone
PW M2L, high-frequency M2M/L2L/bridges/List-3/List-4, and Stockham 2/3/4/5
FFT) in **one** disk-cached :class:`~loopty.StageBundle` per precision
(``float64`` or ``float32``) with zero external C99 modules.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from ._lir_high import build_high_schedules
from ._lir_low_sh import build_low_sh_schedules
from ._lir_low_trans import build_low_trans_schedules
from ._lir_p2p import build_p2p_schedules
from volumential.fmm._wideband_core import (
    VerifiedLooptyManifest,
    apply_num_threads,
    build_fft_batch_schedule,
    compile_wideband_stage_bundle,
    run_fft_235_batch,
)


_EXT_LIB_LOCK_3D = threading.Lock()
_BUNDLE_CACHE_3D: dict[str, Wideband3DAOTHelpers | None] = {}


def _build_3d_schedules(
    real_dtype: np.dtype[Any], *, openmp: bool
) -> dict[str, Any]:
    """Assemble all 16 checked Loopty LIR schedules for 3D wideband FMM."""
    dt = np.dtype(real_dtype)
    stages: dict[str, Any] = {}
    stages.update(build_p2p_schedules(dt, openmp=openmp))
    stages.update(build_low_sh_schedules(dt, openmp=openmp))
    stages.update(build_low_trans_schedules(dt, openmp=openmp))
    stages.update(build_high_schedules(dt, openmp=openmp))
    stages["fft_235_batch"] = build_fft_batch_schedule(dt, openmp=openmp)
    return stages


class Wideband3DAOTHelpers:
    """100%-Loopty compiled ``StageBundle`` handle for 3D wideband Helmholtz FMM."""

    def __init__(self, stage_bundle: Any, real_dtype: np.dtype[Any]) -> None:
        """Bind compiled Loopty :class:`~loopty.CompiledStageBundle`."""
        self._bundle = stage_bundle
        self._real_dtype = np.dtype(real_dtype)
        self._manifest = VerifiedLooptyManifest(
            name=f"volumential_wh3d_{self._real_dtype.name}"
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

    def run_m2l_pw_axis(
        self,
        *,
        n_boxes: int,
        p: int,
        use_rot: int,
        rot_r: np.ndarray,
        rot_i: np.ndarray,
        rot_off: np.ndarray,
        plan: Any,
        pos_csr: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        neg_csr: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        m_r: np.ndarray,
        m_i: np.ndarray,
        l_r: np.ndarray,
        l_i: np.ndarray,
        num_threads: int = 0,
    ) -> None:
        """Execute 3-stage 6-cone plane-wave M2L for one axis pair."""
        apply_num_threads(num_threads)
        nb = int(n_boxes)
        if nb <= 0 or plan.n_rad <= 0 or plan.n_dir <= 0:
            return
        p_i = int(p)
        n_rad = int(plan.n_rad)
        n_dir = int(plan.n_dir)
        rm = plan.ring_m[:n_rad]
        max_m = int(np.max(rm))
        dft_klim = np.minimum(np.int32(p_i), rm // 2).astype(np.int32)
        dft_off = np.zeros(n_rad + 1, dtype=np.int32)
        np.cumsum((dft_klim + 1) * rm, out=dft_off[1:])
        dft_size = max(int(dft_off[n_rad]), 1)
        dft_c = np.zeros(dft_size, dtype=np.float64)
        dft_s = np.zeros(dft_size, dtype=np.float64)
        self._bundle["eval_m2l_pw_dft_prep_3d_lir"](
            plan.ring_off[: n_rad + 1],
            rm,
            dft_off,
            dft_klim,
            plan.cos_phi[:n_dir],
            plan.sin_phi[:n_dir],
            dft_c,
            dft_s,
        )
        wp_r = np.zeros((nb, n_dir), dtype=np.float64)
        wp_i = np.zeros((nb, n_dir), dtype=np.float64)
        wn_r = np.zeros((nb, n_dir), dtype=np.float64)
        wn_i = np.zeros((nb, n_dir), dtype=np.float64)
        self._bundle["eval_m2l_pw_m2e_3d_lir"](
            p_i,
            int(use_rot),
            max_m,
            2 * p_i + 1,
            rot_r,
            rot_i,
            rot_off,
            plan.ring_off[: n_rad + 1],
            rm,
            dft_off,
            dft_klim,
            dft_c,
            dft_s,
            plan.qm2e_r,
            plan.qm2e_i,
            m_r,
            m_i,
            wp_r,
            wp_i,
            wn_r,
            wn_i,
        )
        dummy_i32 = np.zeros(1, dtype=np.int32)
        p_ptr, p_src, p_uv, p_dw = pos_csr
        n_ptr, n_src, n_uv, n_dw = neg_csr
        self._bundle["eval_m2l_pw_e2el_3d_lir"](
            p_i,
            int(use_rot),
            max_m,
            rot_r,
            rot_i,
            rot_off,
            plan.ring_off[: n_rad + 1],
            rm,
            dft_off,
            dft_klim,
            dft_c,
            dft_s,
            plan.qe2l_r,
            plan.qe2l_i,
            plan.t_uv_r,
            plan.t_uv_i,
            plan.t_w_r,
            plan.t_w_i,
            p_ptr[: nb + 1],
            p_src if p_src.size > 0 else dummy_i32,
            p_uv if p_uv.size > 0 else dummy_i32,
            p_dw if p_dw.size > 0 else dummy_i32,
            n_ptr[: nb + 1],
            n_src if n_src.size > 0 else dummy_i32,
            n_uv if n_uv.size > 0 else dummy_i32,
            n_dw if n_dw.size > 0 else dummy_i32,
            wp_r,
            wp_i,
            wn_r,
            wn_i,
            l_r,
            l_i,
        )

    def test_fft_235_3d_c(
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


def load_wideband_3d_aot_helpers(
    real_dtype_str: str = "<f8",
) -> Wideband3DAOTHelpers | None:
    """Compile (cached) and return the 100%-Loopty 3D wideband ``StageBundle``."""
    dt = np.dtype(real_dtype_str)
    key = dt.str
    if key in _BUNDLE_CACHE_3D:
        return _BUNDLE_CACHE_3D[key]
    with _EXT_LIB_LOCK_3D:
        if key in _BUNDLE_CACHE_3D:
            return _BUNDLE_CACHE_3D[key]
        bundle = compile_wideband_stage_bundle(
            f"volumential_wh3d_bundle_{dt.name}",
            lambda omp: _build_3d_schedules(dt, openmp=omp),
        )
        handle = Wideband3DAOTHelpers(bundle, dt) if bundle is not None else None
        _BUNDLE_CACHE_3D[key] = handle
        return handle


def wideband_3d_aot_helpers_available() -> bool:
    """Return ``True`` if the compiled Loopty 3D wideband backend works."""
    return load_wideband_3d_aot_helpers("<f8") is not None
