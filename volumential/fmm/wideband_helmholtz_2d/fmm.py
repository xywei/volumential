# SPDX-License-Identifier: MIT
"""Top-level 2D wideband Helmholtz FMM evaluator and direct reference."""

from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np

from volumential.fmm._wideband_2d_kernels import WATSON_U2, WATSON_WE
from volumential.fmm._wideband_core import (
    WidebandHelmholtzBase,
    apply_num_threads,
    compute_bounding_box,
    distinct_grad_buffers,
    prepare_direct_inputs,
    resolve_wideband_dtype,
)
from volumential.fmm.wideband_helmholtz_2d._eval import _run_far_field_2d
from volumential.fmm.wideband_helmholtz_2d._setup import (
    _WidebandHelmholtz2DSetupBase,
)
from volumential.fmm.wideband_helmholtz_2d.specs import (
    Helmholtz2DNormalization,
    PointsLayout2D,
    WidebandHelmholtz2DConfig,
    WidebandHelmholtz2DResult,
    _auto_ncrit,
    _load_c_lib,
    _normalize_points_2d,
)


class WidebandHelmholtz2DFMM(WidebandHelmholtzBase, _WidebandHelmholtz2DSetupBase):
    """Compiled Loopty 2D wideband Helmholtz FMM (``complex128``/``complex64``)."""

    _dim = 2

    def __init__(
        self,
        sources: np.ndarray,
        targets: np.ndarray | None = None,
        config: WidebandHelmholtz2DConfig | None = None,
    ) -> None:
        self._config = config if config is not None else WidebandHelmholtz2DConfig()
        self._eval_lock = threading.Lock()
        self._k = complex(self._config.k)
        self._alpha = 0.25j if self._config.normalization == "green" else 1.0 + 0.0j
        self._cdt, self._rdt, self._c_str, self._r_str = resolve_wideband_dtype(
            self._config.dtype
        )
        self._num_threads = (
            int(self._config.num_threads)
            if self._config.num_threads is not None
            else 0
        )

        sx, sy = _normalize_points_2d(
            sources, self._config.points_layout, "sources", self._rdt
        )
        self._n_src = int(sx.size)
        if targets is None:
            self._same_src_tgt = True
            tx, ty, self._n_tgt = sx, sy, self._n_src
        else:
            self._same_src_tgt = False
            tx, ty = _normalize_points_2d(
                targets, self._config.points_layout, "targets", self._rdt
            )
            self._n_tgt = int(tx.size)

        self._lib = _load_c_lib(self._r_str)
        self._backend = (
            "c99_openmp"
            if (self._lib is not None and self._config.use_native_c)
            else "loopty_serial"
        )

        (root_cx, root_cy), root_side = compute_bounding_box(
            (sx, sy), (tx, ty),
            same_src_tgt=self._same_src_tgt, pad_rel=1e-12, min_span=0.0,
        )
        self._root_side = root_side
        kd = abs(self._k) * root_side
        self._ncrit = (
            int(self._config.ncrit)
            if self._config.ncrit is not None
            else _auto_ncrit(max(self._n_src, self._n_tgt), self._config.tol, kd)
        )

        t0 = time.perf_counter()
        self._build_tree(sx, sy, tx, ty, root_cx, root_cy, root_side)
        self._tree_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        self._build_level_operators()
        self._setup_s = time.perf_counter() - t1

    @property
    def config(self) -> WidebandHelmholtz2DConfig:
        """Return the active :class:`WidebandHelmholtz2DConfig`."""
        return self._config

    def evaluate(
        self,
        charges: np.ndarray | None = None,
        *,
        dipstr: np.ndarray | None = None,
        dipvec: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        pg: int = 1,
    ) -> WidebandHelmholtz2DResult:
        """Evaluate the 2D Helmholtz potential (and optionally gradient)."""
        t_start = time.perf_counter()
        bufs = self._prepare_eval_buffers(charges, dipstr, dipvec, dipoles, pg)
        if self._n_tgt == 0 or self._n_src == 0:
            return self._empty_eval_result(WidebandHelmholtz2DResult, pg, t_start)

        with self._eval_lock:
            lib = self._lib
            if lib is None:
                raise RuntimeError(
                    "Compiled Loopty 2D wideband StageBundle is unavailable."
                )
            nt = self._num_threads if self._config.use_native_c else 1
            par_flag = self._config.use_native_c and (nt != 1)
            apply_num_threads(nt)
            kr, ki = self._k.real, self._k.imag
            pot_r, pot_i = bufs["pot_r"], bufs["pot_i"]
            gx_r, gx_i, gy_r, gy_i = bufs["grads"]
            pxr, pxi, pyr, pyi = bufs["dip_ord"]

            t0 = time.perf_counter()
            if self._tgt_leaf_ids.size > 0 and self._l1_src_boxes.size > 0:
                gxr_b, gxi_b, gyr_b, gyi_b = distinct_grad_buffers(
                    2, pg, self._rdt, gx_r, gx_i, gy_r, gy_i
                )
                lib.stage_bundle["eval_p2p_list1"](
                    tgt_leaf_ids=self._tgt_leaf_ids, l1_ptr=self._l1_ptr,
                    l1_src_boxes=self._l1_src_boxes,
                    src_start=self._src_start, src_end=self._src_end,
                    tgt_start=self._tgt_start, tgt_end=self._tgt_end,
                    sx=self._sx_ord, sy=self._sy_ord,
                    tx=self._tx_ord, ty=self._ty_ord,
                    has_chg=1 if bufs["has_chg"] else 0,
                    cr=bufs["cr"], ci=bufs["ci"],
                    has_dip=1 if bufs["has_dip"] else 0,
                    pxr=pxr, pxi=pxi, pyr=pyr, pyi=pyi,
                    kr=float(kr), ki=float(ki),
                    same_src_tgt=1 if self._same_src_tgt else 0, pg=int(pg),
                    watson_u2=WATSON_U2, watson_we=WATSON_WE,
                    pot_r=pot_r, pot_i=pot_i,
                    gx_r=gxr_b, gx_i=gxi_b, gy_r=gyr_b, gy_i=gyi_b,
                )
            near_s = time.perf_counter() - t0

            t_far0 = time.perf_counter()
            if self._max_level >= 2:
                *stage_t, peak_bytes = _run_far_field_2d(
                    self, lib, has_chg=bufs["has_chg"],
                    cr_ord=bufs["cr"], ci_ord=bufs["ci"],
                    has_dip=bufs["has_dip"],
                    pxr_ord=pxr, pxi_ord=pxi, pyr_ord=pyr, pyi_ord=pyi,
                    kr=kr, ki=ki, nt=nt, par_flag=par_flag, pg=pg,
                    pot_r=pot_r, pot_i=pot_i,
                    gx_r=gx_r, gx_i=gx_i, gy_r=gy_r, gy_i=gy_i,
                )
            else:
                stage_t, peak_bytes = [0.0] * 7, 0
            far_s = time.perf_counter() - t_far0

        pot_out, grad_out = self._finalize_outputs(pot_r, pot_i, bufs["grads"], pg)
        eval_s = time.perf_counter() - t_start
        low_lvls = [ell for ell, op in self._level_ops.items() if not op.is_high]
        high_lvls = [ell for ell, op in self._level_ops.items() if op.is_high]
        return WidebandHelmholtz2DResult(
            potential=pot_out,
            grad=grad_out,
            timings=self._assemble_timings(
                near_s=near_s, far_s=far_s,
                stage_times=tuple(stage_t),  # type: ignore[arg-type]
                eval_s=eval_s,
            ),
            stats=self._assemble_stats(
                low_lvls=low_lvls, high_lvls=high_lvls,
                level_orders={ell: op.p for ell, op in self._level_ops.items()},
                level_sig_sizes={
                    ell: op.P_sig
                    for ell, op in self._level_ops.items() if op.is_high
                },
                peak_far_bytes=peak_bytes,
            ),
        )


def wideband_helmholtz_2d_fmm(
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
    max_level: int = 24,
    normalization: Helmholtz2DNormalization = "green",
    crossover_kh: float | None = None,
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout2D = "auto",
    dtype: np.dtype[Any] | type | str = "complex128",
) -> WidebandHelmholtz2DResult:
    """One-shot 2D wideband Helmholtz FMM evaluation."""
    cfg = WidebandHelmholtz2DConfig(
        k=k, tol=tol, ncrit=ncrit, max_level=max_level,
        normalization=normalization, crossover_kh=crossover_kh,
        use_native_c=use_native_c, num_threads=num_threads,
        points_layout=points_layout, dtype=dtype,
    )
    return WidebandHelmholtz2DFMM(sources, targets=targets, config=cfg).evaluate(
        charges=charges, dipstr=dipstr, dipvec=dipvec, dipoles=dipoles, pg=pg
    )


def direct_helmholtz_2d(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    pg: int = 1,
    normalization: Helmholtz2DNormalization = "green",
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout2D = "auto",
    target_indices: np.ndarray | None = None,
    dtype: np.dtype[Any] | type | str = "complex128",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate the exact 2D Helmholtz direct sum via compiled Loopty."""
    if normalization not in ("green", "hankel"):
        raise ValueError(f"unknown normalization={normalization!r}")
    inp = prepare_direct_inputs(
        dim=2, sources=sources, charges=charges, targets=targets,
        dipstr=dipstr, dipvec=dipvec, dipoles=dipoles, k=k, pg=pg,
        points_layout=points_layout, target_indices=target_indices, dtype=dtype,
    )
    alpha = 0.25j if normalization == "green" else 1.0 + 0.0j
    cdt, rdt = inp["cdt"], inp["rdt"]
    n_eval, n_src = inp["n_eval"], inp["n_src"]
    if n_eval == 0 or n_src == 0:
        return (
            np.zeros(n_eval, dtype=cdt),
            np.zeros((2, n_eval), dtype=cdt) if pg == 2 else None,
        )

    lib = _load_c_lib(inp["r_str"])
    if lib is None:
        raise RuntimeError(
            "Compiled Loopty 2D wideband StageBundle is unavailable."
        )
    nt = (int(num_threads) if num_threads is not None else 0) if use_native_c else 1
    apply_num_threads(nt)
    sx, sy = inp["s_coords"]
    tx, ty = inp["t_coords"]
    pxr, pxi, pyr, pyi = inp["dip_parts"]
    kc = inp["kc"]
    pot_r, pot_i = np.zeros(n_eval, dtype=rdt), np.zeros(n_eval, dtype=rdt)
    gxr = np.zeros(n_eval, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
    gxi = np.zeros(n_eval, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
    gyr = np.zeros(n_eval, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
    gyi = np.zeros(n_eval, dtype=rdt) if pg == 2 else np.empty(1, dtype=rdt)
    gxr_b, gxi_b, gyr_b, gyi_b = distinct_grad_buffers(
        2, pg, rdt, gxr, gxi, gyr, gyi
    )
    self_skip = inp["self_skip"]
    lib.stage_bundle["eval_direct"](
        sx=sx, sy=sy, tx=tx, ty=ty,
        has_self_skip=1 if self_skip is not None else 0,
        self_skip_idx=(
            np.ascontiguousarray(self_skip, dtype=np.int32)
            if self_skip is not None
            else np.empty(1, dtype=np.int32)
        ),
        has_chg=1 if inp["has_chg"] else 0, cr=inp["cr"], ci=inp["ci"],
        has_dip=1 if inp["has_dip"] else 0,
        pxr=pxr, pxi=pxi, pyr=pyr, pyi=pyi,
        kr=float(kc.real), ki=float(kc.imag), pg=int(pg),
        watson_u2=WATSON_U2, watson_we=WATSON_WE,
        pot_r=pot_r, pot_i=pot_i,
        gx_r=gxr_b, gx_i=gxi_b, gy_r=gyr_b, gy_i=gyi_b,
    )
    pot = ((pot_r + 1j * pot_i) * alpha).astype(cdt)
    if pg == 2:
        grad = np.empty((2, n_eval), dtype=cdt)
        grad[0] = ((gxr + 1j * gxi) * alpha).astype(cdt)
        grad[1] = ((gyr + 1j * gyi) * alpha).astype(cdt)
        return pot, grad
    return pot, None
