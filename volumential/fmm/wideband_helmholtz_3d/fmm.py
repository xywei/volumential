# SPDX-License-Identifier: MIT
"""Top-level 3D wideband Helmholtz FMM evaluator and direct reference."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from volumential.fmm._wideband_core import (
    WidebandHelmholtzBase,
    apply_num_threads,
    distinct_grad_buffers,
    prepare_direct_inputs,
)
from volumential.fmm.wideband_helmholtz_3d._eval import _run_far_field_3d
from volumential.fmm.wideband_helmholtz_3d._setup import (
    _WidebandHelmholtz3DSetupBase,
)
from volumential.fmm.wideband_helmholtz_3d.specs import (
    _DUMMY_I32,
    _INV_4PI,
    Helmholtz3DNormalization,
    PointsLayout3D,
    WidebandHelmholtz3DConfig,
    WidebandHelmholtz3DResult,
    _load_c_lib,
    native_c_wideband_3d_kernel,
)


class WidebandHelmholtz3DFMM(WidebandHelmholtzBase, _WidebandHelmholtz3DSetupBase):
    """Reusable compiled Loopty 3D wideband Helmholtz FMM evaluator.

    Builds the adaptive 3D octree, exact List-1/2/3/4 interaction graphs, and
    frequency-adaptive level operators once in ``__init__``. Supports both
    ``complex128`` (``fp64``) and ``complex64`` (``fp32``) working precisions.
    """

    _dim: int = 3

    def __init__(
        self,
        sources: np.ndarray,
        *,
        targets: np.ndarray | None = None,
        config: WidebandHelmholtz3DConfig | None = None,
    ) -> None:
        """Initialize the 3D octree, Lists 1--4, and frequency-adaptive ops."""
        self._eval_lock = threading.Lock()
        super().__init__(sources, targets=targets, config=config)

    def evaluate(
        self,
        charges: np.ndarray | None = None,
        *,
        dipstr: np.ndarray | None = None,
        dipvec: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        pg: int = 1,
    ) -> WidebandHelmholtz3DResult:
        """Evaluate the 3D Helmholtz potential (and optional gradient)."""
        t_eval0 = time.perf_counter()
        bufs = self._prepare_eval_buffers(charges, dipstr, dipvec, dipoles, pg)
        if self._n_tgt == 0 or self._n_src == 0:
            return self._empty_eval_result(WidebandHelmholtz3DResult, pg, t_eval0)

        lib = self._lib
        if lib is None:
            raise RuntimeError(
                "Compiled Loopty 3D wideband StageBundle is unavailable."
            )

        rdt = self._rdt
        has_chg, cr, ci = bufs["has_chg"], bufs["cr"], bufs["ci"]
        has_dip = bufs["has_dip"]
        pxr, pxi, pyr, pyi, pzr, pzi = bufs["dip_ord"]
        pot_r, pot_i = bufs["pot_r"], bufs["pot_i"]
        gx_r, gx_i, gy_r, gy_i, gz_r, gz_i = bufs["grads"]

        nt = self._num_threads if self._cfg.use_native_c else 1
        use_par = self._cfg.use_native_c and (nt != 1)
        apply_num_threads(nt)
        kr, ki = self._k.real, self._k.imag
        is_real_k = ki == 0.0

        t_near0 = time.perf_counter()
        if self._l1_src_boxes.size > 0:
            gxr_b, gxi_b, gyr_b, gyi_b, gzr_b, gzi_b = distinct_grad_buffers(
                3, pg, rdt, gx_r, gx_i, gy_r, gy_i, gz_r, gz_i
            )
            lib.stage_bundle["eval_p2p_list1_3d_lir"](
                self._l1_tgt_leaves, self._l1_ptr, self._l1_src_boxes,
                self._src_start, self._src_end, self._tgt_start, self._tgt_end,
                self._sx_ord, self._sy_ord, self._sz_ord,
                self._tx_ord, self._ty_ord, self._tz_ord,
                1 if has_chg else 0, cr, ci,
                1 if has_dip else 0, pxr, pxi, pyr, pyi, pzr, pzi,
                kr, ki, 1 if self._same_src_tgt else 0, pg,
                pot_r, pot_i, gxr_b, gxi_b, gyr_b, gyi_b, gzr_b, gzi_b,
            )
        near_s = time.perf_counter() - t_near0

        stage_t: tuple[float, float, float, float, float, float, float] = (
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        peak_far_bytes = 0
        t_far0 = time.perf_counter()
        if self._max_level >= 2:
            *stage_list, peak_far_bytes = _run_far_field_3d(
                self, lib, has_chg=has_chg, cr=cr, ci=ci, has_dip=has_dip,
                pxr=pxr, pxi=pxi, pyr=pyr, pyi=pyi, pzr=pzr, pzi=pzi,
                kr=kr, ki=ki, is_real_k=is_real_k, nt=nt, use_par=use_par,
                pg=pg, pot_r=pot_r, pot_i=pot_i,
                gx_r=gx_r, gx_i=gx_i, gy_r=gy_r, gy_i=gy_i, gz_r=gz_r, gz_i=gz_i,
            )
            stage_t = tuple(stage_list)  # type: ignore[assignment]
        far_s = time.perf_counter() - t_far0

        pot_out, grad_out = self._finalize_outputs(pot_r, pot_i, bufs["grads"], pg)
        eval_s = time.perf_counter() - t_eval0
        low_lvls = [ell for ell, op in self._level_ops.items() if not op.is_high]
        high_lvls = [ell for ell, op in self._level_ops.items() if op.is_high]
        return WidebandHelmholtz3DResult(
            potential=pot_out,
            grad=grad_out,
            timings=self._assemble_timings(
                near_s=near_s, far_s=far_s, stage_times=stage_t, eval_s=eval_s
            ),
            stats=self._assemble_stats(
                low_lvls=low_lvls, high_lvls=high_lvls,
                level_orders={
                    ell: (
                        op.grid.L if (op.is_high and op.grid is not None) else op.p
                    )
                    for ell, op in self._level_ops.items()
                },
                level_sig_sizes={
                    ell: op.grid.n_dir
                    for ell, op in self._level_ops.items()
                    if op.is_high and op.grid is not None
                },
                peak_far_bytes=peak_far_bytes,
            ),
        )


def wideband_helmholtz_3d_fmm(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    tol: float = 1e-6,
    pg: int = 1,
    ncrit: int | None = None,
    max_level: int = 20,
    normalization: Helmholtz3DNormalization = "green",
    crossover_kh: float | None = None,
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout3D = "auto",
    dtype: np.dtype[Any] | type | str = "complex128",
) -> WidebandHelmholtz3DResult:
    """One-shot 3D wideband Helmholtz FMM (``complex128``/``complex64``)."""
    cfg = WidebandHelmholtz3DConfig(
        k=k, tol=tol, ncrit=ncrit, max_level=max_level,
        normalization=normalization, crossover_kh=crossover_kh,
        use_native_c=use_native_c, num_threads=num_threads,
        points_layout=points_layout, dtype=dtype,
    )
    return WidebandHelmholtz3DFMM(sources, targets=targets, config=cfg).evaluate(
        charges=charges, dipstr=dipstr, dipvec=dipvec, dipoles=dipoles, pg=pg
    )


def direct_helmholtz_3d(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    pg: int = 1,
    normalization: Helmholtz3DNormalization = "green",
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout3D = "auto",
    target_indices: np.ndarray | None = None,
    dtype: np.dtype[Any] | type | str = "complex128",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate the exact 3D Helmholtz direct sum via compiled Loopty."""
    if normalization not in ("green", "raw"):
        raise ValueError(f"Unsupported normalization {normalization!r}")
    prep: dict[str, Any] = prepare_direct_inputs(
        dim=3, sources=sources, charges=charges, targets=targets,
        dipstr=dipstr, dipvec=dipvec, dipoles=dipoles, k=k, pg=pg,
        points_layout=points_layout, target_indices=target_indices, dtype=dtype,
    )
    kc = prep["kc"]
    alpha = _INV_4PI if normalization == "green" else 1.0
    rdt, cdt, r_str = prep["rdt"], prep["cdt"], prep["r_str"]
    n_src, n_eval = prep["n_src"], prep["n_eval"]
    if n_eval == 0 or n_src == 0:
        return (
            np.zeros(n_eval, dtype=cdt),
            np.zeros((3, n_eval), dtype=cdt) if pg == 2 else None,
        )

    lib = _load_c_lib(r_str)
    if lib is None:
        raise RuntimeError(
            "Compiled Loopty 3D wideband StageBundle is unavailable."
        )
    sx, sy, sz = prep["s_coords"]
    tx, ty, tz = prep["t_coords"]
    has_chg, has_dip = prep["has_chg"], prep["has_dip"]
    cr, ci = prep["cr"], prep["ci"]
    pxr, pxi, pyr, pyi, pzr, pzi = prep["dip_parts"]
    self_skip = prep["self_skip"]

    pot_r, pot_i = np.zeros(n_eval, dtype=rdt), np.zeros(n_eval, dtype=rdt)
    gx_r = np.zeros(n_eval, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
    gx_i = np.zeros(n_eval, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
    gy_r = np.zeros(n_eval, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
    gy_i = np.zeros(n_eval, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
    gz_r = np.zeros(n_eval, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
    gz_i = np.zeros(n_eval, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
    nt = (int(num_threads) if num_threads is not None else 0) if use_native_c else 1
    apply_num_threads(nt)
    if has_chg and not has_dip:
        knl_kind = "direct_helmholtz" if pg == 1 else "direct_helmholtz_grad"
        knl = native_c_wideband_3d_kernel(
            knl_kind, dtype_str=r_str, parallel=(use_native_c and nt != 1),
            is_real_k=(kc.imag == 0.0),
        )
        base = (sx, sy, sz, tx, ty, tz, cr, ci, kc.real, kc.imag, pot_r, pot_i)
        if pg == 1:
            knl(*base)
        else:
            knl(*base, gx_r, gx_i, gy_r, gy_i, gz_r, gz_i)
    else:
        gxr_b, gxi_b, gyr_b, gyi_b, gzr_b, gzi_b = distinct_grad_buffers(
            3, pg, rdt, gx_r, gx_i, gy_r, gy_i, gz_r, gz_i
        )
        lib.stage_bundle["eval_direct_3d_lir"](
            sx, sy, sz, tx, ty, tz,
            1 if self_skip is not None else 0,
            self_skip if self_skip is not None else _DUMMY_I32,
            1 if has_chg else 0, cr, ci,
            1 if has_dip else 0, pxr, pxi, pyr, pyi, pzr, pzi,
            kc.real, kc.imag, pg, pot_r, pot_i,
            gxr_b, gxi_b, gyr_b, gyi_b, gzr_b, gzi_b,
        )
    pot = ((pot_r + 1j * pot_i) * alpha).astype(cdt, copy=False)
    if pg == 2:
        grad = np.empty((3, n_eval), dtype=cdt)
        grad[0] = (gx_r + 1j * gx_i) * alpha
        grad[1] = (gy_r + 1j * gy_i) * alpha
        grad[2] = (gz_r + 1j * gz_i) * alpha
        return pot, grad
    return pot, None
