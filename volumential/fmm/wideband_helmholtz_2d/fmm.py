# SPDX-License-Identifier: MIT
"""Top-level 2D wideband Helmholtz FMM evaluator and direct reference."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from volumential.fmm._wideband_2d_kernels import WATSON_U2, WATSON_WE
from volumential.fmm._wideband_core import (
    WidebandVolumeFarFieldAdapterBase,
    distinct_grad_buffers,
    run_direct_helmholtz_common,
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
)


class WidebandHelmholtz2DFMM(_WidebandHelmholtz2DSetupBase):
    """Compiled Loopty 2D wideband Helmholtz FMM (``complex128``/``complex64``)."""

    _dim = 2

    def __init__(
        self, sources: np.ndarray, targets: np.ndarray | None = None,
        config: WidebandHelmholtz2DConfig | None = None,
    ) -> None:
        cfg = config if config is not None else WidebandHelmholtz2DConfig()
        alpha = 0.25j if cfg.normalization == "green" else 1.0 + 0.0j
        s_coords, t_coords, center, root_side = self._init_common_setup(
            sources, targets, cfg, alpha=alpha, load_lib=_load_c_lib,
            pts_dtype=None, pad_rel=1e-12, min_span=0.0,
            auto_ncrit=lambda ns, nt, tol, kd: _auto_ncrit(max(ns, nt), tol, kd),
        )
        self._root_side = root_side
        t0 = time.perf_counter()
        self._build_tree(s_coords, t_coords, center, root_side)
        self._tree_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        self._build_level_operators()
        self._setup_s = time.perf_counter() - t1

    @property
    def config(self) -> WidebandHelmholtz2DConfig:
        """Return the active :class:`WidebandHelmholtz2DConfig`."""
        return self._config

    def evaluate(
        self, charges: np.ndarray | None = None, *,
        dipstr: np.ndarray | None = None, dipvec: np.ndarray | None = None,
        dipoles: np.ndarray | None = None, pg: int = 1,
        include_near_field: bool | None = None,
    ) -> WidebandHelmholtz2DResult:
        """Evaluate the 2D Helmholtz potential (and optionally gradient).

        Set ``include_near_field=False`` (or configure
        :attr:`WidebandHelmholtz2DConfig.include_near_field` to ``False``) to
        skip List-1 P2P near pairs when a volume solver supplies near
        interactions from precomputed tables.
        """
        def _near(lib: Any, bufs: dict[str, Any], kr: float, ki: float) -> None:
            if self._tgt_leaf_ids.size == 0 or self._l1_src_boxes.size == 0:
                return
            pxr, pxi, pyr, pyi = bufs["dip_ord"]
            gxr, gxi, gyr, gyi = distinct_grad_buffers(
                2, pg, self._rdt, *bufs["grads"]
            )
            lib.stage_bundle["eval_p2p_list1"](
                tgt_leaf_ids=self._tgt_leaf_ids, l1_ptr=self._l1_ptr,
                l1_src_boxes=self._l1_src_boxes, src_start=self._src_start,
                src_end=self._src_end, tgt_start=self._tgt_start,
                tgt_end=self._tgt_end, sx=self._sx_ord, sy=self._sy_ord,
                tx=self._tx_ord, ty=self._ty_ord,
                has_chg=int(bufs["has_chg"]), cr=bufs["cr"], ci=bufs["ci"],
                has_dip=int(bufs["has_dip"]), pxr=pxr, pxi=pxi, pyr=pyr, pyi=pyi,
                kr=float(kr), ki=float(ki), same_src_tgt=int(self._same_src_tgt),
                pg=int(pg), watson_u2=WATSON_U2, watson_we=WATSON_WE,
                pot_r=bufs["pot_r"], pot_i=bufs["pot_i"],
                gx_r=gxr, gx_i=gxi, gy_r=gyr, gy_i=gyi,
            )

        def _far(
            lib: Any, bufs: dict[str, Any], kr: float, ki: float, nt: int, par: bool
        ) -> tuple[Any, ...]:
            pxr, pxi, pyr, pyi = bufs["dip_ord"]
            gxr, gxi, gyr, gyi = bufs["grads"]
            return _run_far_field_2d(
                self, lib, has_chg=bufs["has_chg"], cr_ord=bufs["cr"],
                ci_ord=bufs["ci"], has_dip=bufs["has_dip"], pxr_ord=pxr,
                pxi_ord=pxi, pyr_ord=pyr, pyi_ord=pyi, kr=kr, ki=ki, nt=nt,
                par_flag=par, pg=pg, pot_r=bufs["pot_r"], pot_i=bufs["pot_i"],
                gx_r=gxr, gx_i=gxi, gy_r=gyr, gy_i=gyi,
            )

        return self._evaluate_common(
            charges, dipstr, dipvec, dipoles, pg,
            include_near_field=include_near_field,
            result_cls=WidebandHelmholtz2DResult, run_near=_near, run_far=_far,
            level_orders=lambda: {ell: op.p for ell, op in self._level_ops.items()},
            level_sig_sizes=lambda: {
                ell: op.P_sig for ell, op in self._level_ops.items() if op.is_high
            },
        )


class WidebandVolumeFarFieldAdapter(WidebandVolumeFarFieldAdapterBase):
    """Drop-in 2D wideband Helmholtz far-field operator for volume solvers."""

    _solver: WidebandHelmholtz2DFMM

    def __init__(
        self,
        solver: WidebandHelmholtz2DFMM,
        *,
        weights: np.ndarray | None = None,
    ) -> None:
        """Wrap *solver* with optional quadrature *weights*."""
        super().__init__(solver, weights=weights)


def make_wideband_far_field_evaluator(
    sources: np.ndarray, *,
    weights: np.ndarray | None = None,
    targets: np.ndarray | None = None,
    k: complex = 1.0, tol: float = 1e-6, ncrit: int | None = None,
    max_level: int = 24, normalization: Helmholtz2DNormalization = "green",
    crossover_kh: float | None = None, use_native_c: bool = True,
    num_threads: int | None = None, points_layout: PointsLayout2D = "auto",
    dtype: np.dtype[Any] | type | str = "complex128",
    include_near_field: bool = False,
) -> WidebandVolumeFarFieldAdapter:
    """Create a reusable 2D wideband far-field evaluator for volume sources.

    By default ``include_near_field=False`` skips List-1 near-pair setup and
    P2P evaluation so volume-potential solvers can supply List-1 near
    interactions from precomputed tables.
    """
    cfg = WidebandHelmholtz2DConfig(
        k=k, tol=tol, ncrit=ncrit, max_level=max_level,
        normalization=normalization, crossover_kh=crossover_kh,
        use_native_c=use_native_c, num_threads=num_threads,
        points_layout=points_layout, dtype=dtype,
        include_near_field=include_near_field,
    )
    solver = WidebandHelmholtz2DFMM(sources, targets=targets, config=cfg)
    return WidebandVolumeFarFieldAdapter(solver, weights=weights)


def wideband_helmholtz_2d_fmm(
    sources: np.ndarray, charges: np.ndarray | None = None, *,
    targets: np.ndarray | None = None, dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None, dipoles: np.ndarray | None = None,
    k: complex = 1.0, tol: float = 1e-6, pg: int = 1, ncrit: int | None = None,
    max_level: int = 24, normalization: Helmholtz2DNormalization = "green",
    crossover_kh: float | None = None, use_native_c: bool = True,
    num_threads: int | None = None, points_layout: PointsLayout2D = "auto",
    dtype: np.dtype[Any] | type | str = "complex128",
    include_near_field: bool = True,
) -> WidebandHelmholtz2DResult:
    """One-shot 2D wideband Helmholtz FMM evaluation."""
    cfg = WidebandHelmholtz2DConfig(
        k=k, tol=tol, ncrit=ncrit, max_level=max_level, normalization=normalization,
        crossover_kh=crossover_kh, use_native_c=use_native_c,
        num_threads=num_threads, points_layout=points_layout, dtype=dtype,
        include_near_field=include_near_field,
    )
    return WidebandHelmholtz2DFMM(sources, targets=targets, config=cfg).evaluate(
        charges=charges, dipstr=dipstr, dipvec=dipvec, dipoles=dipoles, pg=pg
    )


def direct_helmholtz_2d(
    sources: np.ndarray, charges: np.ndarray | None = None, *,
    targets: np.ndarray | None = None, dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None, dipoles: np.ndarray | None = None,
    k: complex = 1.0, pg: int = 1, normalization: Helmholtz2DNormalization = "green",
    use_native_c: bool = True, num_threads: int | None = None,
    points_layout: PointsLayout2D = "auto",
    target_indices: np.ndarray | None = None,
    dtype: np.dtype[Any] | type | str = "complex128",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate the exact 2D Helmholtz direct sum via compiled Loopty."""
    def _run(
        lib: Any, inp: dict[str, Any], _nt: int,
        pot_r: np.ndarray, pot_i: np.ndarray, grads: tuple[np.ndarray, ...],
    ) -> None:
        sx, sy = inp["s_coords"]
        tx, ty = inp["t_coords"]
        pxr, pxi, pyr, pyi = inp["dip_parts"]
        kc, skip = inp["kc"], inp["self_skip"]
        gxr, gxi, gyr, gyi = distinct_grad_buffers(2, pg, inp["rdt"], *grads)
        lib.stage_bundle["eval_direct"](
            sx=sx, sy=sy, tx=tx, ty=ty, has_self_skip=int(skip is not None),
            self_skip_idx=(
                np.ascontiguousarray(skip, dtype=np.int32)
                if skip is not None
                else np.empty(1, dtype=np.int32)
            ),
            has_chg=int(inp["has_chg"]), cr=inp["cr"], ci=inp["ci"],
            has_dip=int(inp["has_dip"]), pxr=pxr, pxi=pxi, pyr=pyr, pyi=pyi,
            kr=float(kc.real), ki=float(kc.imag), pg=int(pg),
            watson_u2=WATSON_U2, watson_we=WATSON_WE,
            pot_r=pot_r, pot_i=pot_i, gx_r=gxr, gx_i=gxi, gy_r=gyr, gy_i=gyi,
        )

    return run_direct_helmholtz_common(
        dim=2, sources=sources, charges=charges, targets=targets, dipstr=dipstr,
        dipvec=dipvec, dipoles=dipoles, k=k, pg=pg, normalization=normalization,
        valid_normalizations=("green", "hankel"),
        alpha=0.25j if normalization == "green" else 1.0 + 0.0j,
        use_native_c=use_native_c, num_threads=num_threads,
        points_layout=points_layout, target_indices=target_indices, dtype=dtype,
        load_lib=_load_c_lib, run_kernel=_run,
    )
