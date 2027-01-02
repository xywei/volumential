# SPDX-License-Identifier: MIT
"""Top-level 3D wideband Helmholtz FMM evaluator and direct reference."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm._wideband_core import (
    WidebandVolumeFarFieldAdapterBase,
    distinct_grad_buffers,
    run_direct_helmholtz_common,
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


class WidebandHelmholtz3DFMM(_WidebandHelmholtz3DSetupBase):
    """Reusable compiled Loopty 3D wideband Helmholtz FMM evaluator."""

    _dim: int = 3

    def __init__(
        self, sources: np.ndarray, *, targets: np.ndarray | None = None,
        config: WidebandHelmholtz3DConfig | None = None,
    ) -> None:
        """Initialize the 3D octree, Lists 1--4, and frequency-adaptive ops."""
        self._setup_3d(sources, targets=targets, config=config)

    def evaluate(
        self, charges: np.ndarray | None = None, *,
        dipstr: np.ndarray | None = None, dipvec: np.ndarray | None = None,
        dipoles: np.ndarray | None = None, pg: int = 1,
        include_near_field: bool | None = None,
    ) -> WidebandHelmholtz3DResult:
        """Evaluate the 3D Helmholtz potential (and optional gradient).

        Set ``include_near_field=False`` (or configure
        :attr:`WidebandHelmholtz3DConfig.include_near_field` to ``False``) to
        skip List-1 P2P near pairs when a volume solver supplies near
        interactions from precomputed tables.
        """
        def _near(lib: Any, bufs: dict[str, Any], kr: float, ki: float) -> None:
            if self._l1_src_boxes.size == 0:
                return
            gb = distinct_grad_buffers(3, pg, self._rdt, *bufs["grads"])
            lib.stage_bundle["eval_p2p_list1_3d_lir"](
                self._l1_tgt_leaves, self._l1_ptr, self._l1_src_boxes,
                self._src_start, self._src_end, self._tgt_start, self._tgt_end,
                self._sx_ord, self._sy_ord, self._sz_ord,
                self._tx_ord, self._ty_ord, self._tz_ord,
                int(bufs["has_chg"]), bufs["cr"], bufs["ci"],
                int(bufs["has_dip"]), *bufs["dip_ord"],
                kr, ki, int(self._same_src_tgt), pg,
                bufs["pot_r"], bufs["pot_i"], *gb,
            )

        def _far(
            lib: Any, bufs: dict[str, Any], kr: float, ki: float, nt: int, par: bool
        ) -> tuple[Any, ...]:
            pxr, pxi, pyr, pyi, pzr, pzi = bufs["dip_ord"]
            gxr, gxi, gyr, gyi, gzr, gzi = bufs["grads"]
            return _run_far_field_3d(
                self, lib, has_chg=bufs["has_chg"], cr=bufs["cr"], ci=bufs["ci"],
                has_dip=bufs["has_dip"], pxr=pxr, pxi=pxi, pyr=pyr, pyi=pyi,
                pzr=pzr, pzi=pzi, kr=kr, ki=ki, is_real_k=(ki == 0.0), nt=nt,
                use_par=par, pg=pg, pot_r=bufs["pot_r"], pot_i=bufs["pot_i"],
                gx_r=gxr, gx_i=gxi, gy_r=gyr, gy_i=gyi, gz_r=gzr, gz_i=gzi,
            )

        return self._evaluate_common(
            charges, dipstr, dipvec, dipoles, pg,
            include_near_field=include_near_field,
            result_cls=WidebandHelmholtz3DResult, run_near=_near, run_far=_far,
            level_orders=lambda: {
                ell: (op.grid.L if (op.is_high and op.grid is not None) else op.p)
                for ell, op in self._level_ops.items()
            },
            level_sig_sizes=lambda: {
                ell: op.grid.n_dir
                for ell, op in self._level_ops.items()
                if op.is_high and op.grid is not None
            },
        )


class WidebandVolumeFarFieldAdapter(WidebandVolumeFarFieldAdapterBase):
    """Drop-in 3D wideband Helmholtz far-field operator for volume solvers."""

    _solver: WidebandHelmholtz3DFMM

    def __init__(
        self,
        solver: WidebandHelmholtz3DFMM,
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
    max_level: int = 20, normalization: Helmholtz3DNormalization = "green",
    crossover_kh: float | None = None, use_native_c: bool = True,
    num_threads: int | None = None, points_layout: PointsLayout3D = "auto",
    dtype: np.dtype[Any] | type | str = "complex128",
    include_near_field: bool = False,
) -> WidebandVolumeFarFieldAdapter:
    """Create a reusable 3D wideband far-field evaluator for volume sources.

    By default ``include_near_field=False`` skips List-1 near-pair setup and
    P2P evaluation so volume-potential solvers can supply List-1 near
    interactions from precomputed tables.
    """
    cfg = WidebandHelmholtz3DConfig(
        k=k, tol=tol, ncrit=ncrit, max_level=max_level,
        normalization=normalization, crossover_kh=crossover_kh,
        use_native_c=use_native_c, num_threads=num_threads,
        points_layout=points_layout, dtype=dtype,
        include_near_field=include_near_field,
    )
    solver = WidebandHelmholtz3DFMM(sources, targets=targets, config=cfg)
    return WidebandVolumeFarFieldAdapter(solver, weights=weights)


def wideband_helmholtz_3d_fmm(
    sources: np.ndarray, charges: np.ndarray | None = None, *,
    targets: np.ndarray | None = None, dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None, dipoles: np.ndarray | None = None,
    k: complex = 1.0, tol: float = 1e-6, pg: int = 1, ncrit: int | None = None,
    max_level: int = 20, normalization: Helmholtz3DNormalization = "green",
    crossover_kh: float | None = None, use_native_c: bool = True,
    num_threads: int | None = None, points_layout: PointsLayout3D = "auto",
    dtype: np.dtype[Any] | type | str = "complex128",
    include_near_field: bool = True,
) -> WidebandHelmholtz3DResult:
    """One-shot 3D wideband Helmholtz FMM (``complex128``/``complex64``)."""
    cfg = WidebandHelmholtz3DConfig(
        k=k, tol=tol, ncrit=ncrit, max_level=max_level, normalization=normalization,
        crossover_kh=crossover_kh, use_native_c=use_native_c,
        num_threads=num_threads, points_layout=points_layout, dtype=dtype,
        include_near_field=include_near_field,
    )
    return WidebandHelmholtz3DFMM(sources, targets=targets, config=cfg).evaluate(
        charges=charges, dipstr=dipstr, dipvec=dipvec, dipoles=dipoles, pg=pg
    )


def direct_helmholtz_3d(
    sources: np.ndarray, charges: np.ndarray | None = None, *,
    targets: np.ndarray | None = None, dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None, dipoles: np.ndarray | None = None,
    k: complex = 1.0, pg: int = 1, normalization: Helmholtz3DNormalization = "green",
    use_native_c: bool = True, num_threads: int | None = None,
    points_layout: PointsLayout3D = "auto",
    target_indices: np.ndarray | None = None,
    dtype: np.dtype[Any] | type | str = "complex128",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate the exact 3D Helmholtz direct sum via compiled Loopty."""
    def _run(
        lib: Any, inp: dict[str, Any], nt: int,
        pot_r: np.ndarray, pot_i: np.ndarray, grads: tuple[np.ndarray, ...],
    ) -> None:
        kc, skip = inp["kc"], inp["self_skip"]
        if inp["has_chg"] and not inp["has_dip"]:
            knl = native_c_wideband_3d_kernel(
                "direct_helmholtz" if pg == 1 else "direct_helmholtz_grad",
                dtype_str=inp["r_str"], parallel=(use_native_c and nt != 1),
                is_real_k=(kc.imag == 0.0),
            )
            base = (
                *inp["s_coords"], *inp["t_coords"], inp["cr"], inp["ci"],
                kc.real, kc.imag, pot_r, pot_i,
            )
            knl(*base) if pg == 1 else knl(*base, *grads)
        else:
            gb = distinct_grad_buffers(3, pg, inp["rdt"], *grads)
            lib.stage_bundle["eval_direct_3d_lir"](
                *inp["s_coords"], *inp["t_coords"], int(skip is not None),
                skip if skip is not None else _DUMMY_I32,
                int(inp["has_chg"]), inp["cr"], inp["ci"],
                int(inp["has_dip"]), *inp["dip_parts"],
                kc.real, kc.imag, pg, pot_r, pot_i, *gb,
            )

    return run_direct_helmholtz_common(
        dim=3, sources=sources, charges=charges, targets=targets, dipstr=dipstr,
        dipvec=dipvec, dipoles=dipoles, k=k, pg=pg, normalization=normalization,
        valid_normalizations=("green", "raw"),
        alpha=_INV_4PI if normalization == "green" else 1.0,
        use_native_c=use_native_c, num_threads=num_threads,
        points_layout=points_layout, target_indices=target_indices, dtype=dtype,
        load_lib=_load_c_lib, run_kernel=_run,
    )
