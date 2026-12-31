# SPDX-License-Identifier: MIT
"""Public AdaptiveNativeFMM evaluator class and one-shot wrapper."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np

from volumential.fmm.adaptive_native_fmm._far_field_3d import _run_m2l_3d_axis_step
from volumential.fmm.adaptive_native_fmm._helmholtz_3d import _eval_helmholtz_3d_fmm
from volumential.fmm.adaptive_native_fmm._native_2d import (
    _evaluate_bessel2d_c_impl,
    _evaluate_lap2d_c_impl,
)
from volumential.fmm.adaptive_native_fmm._native_3d_workspace import (
    _get_fmm3d_workspace_impl,
)
from volumential.fmm.adaptive_native_fmm._numpy_eval import _eval_adaptive_fmm_numpy
from volumential.fmm.adaptive_native_fmm.direct import build_adaptive_tree
from volumential.fmm.adaptive_native_fmm.runtime import (
    _AdaptiveTilePlan,
    _build_list34_tile_plan,
    _build_tile_plan,
    _gather_leaf_into,
    _List34TilePlan,
    _resolve_backend,
    _scatter_leaf_add,
    _unpack_tiled_into_1d,
)
from volumential.fmm.adaptive_native_fmm.types import (
    AdaptiveFMMResult,
    AdaptiveFMMTiming,
    AdaptiveKernelKind,
    KernelNormalization,
    _default_max_leaf_size,
    _infer_coord_dtype,
    _kernel_scale,
    _normalize_densities,
    _peak_rss_mb,
    _required_order_unclamped,
    _resolve_output_dtype,
    _select_order,
    _validate_kernel_params,
    _validate_tol,
)
from volumential.tree.adaptive import (
    AdaptiveTree,
    AdaptiveTreeConfig,
    Level3DConePlan as _Level3DConePlan,
    build_3d_cone_plans as _build_3d_cone_plans,
)
from volumential.tree.geometry import (
    PointsLayout,
    normalize_points as _normalize_points,
)


def _build_result(
    tree: AdaptiveTree,
    pot: np.ndarray,
    grad: np.ndarray | None,
    st: tuple[float, ...],
    *,
    t_all0: float,
    order: int,
    backend: str,
    out_dt: np.dtype[Any],
    squeezed: bool,
) -> AdaptiveFMMResult:
    """Cast/squeeze outputs and package :class:`AdaptiveFMMResult`."""
    p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s = st
    if pot.dtype != out_dt:
        pot = np.ascontiguousarray(pot, dtype=out_dt)
    if grad is not None and grad.dtype != out_dt:
        grad = np.ascontiguousarray(grad, dtype=out_dt)
    if squeezed:
        pot = pot[0]
        if grad is not None:
            grad = grad[0]
    timing = AdaptiveFMMTiming(
        tree_build_s=tree.tree_build_s, list_build_s=tree.list_build_s, p2m_s=p2m_s,
        m2m_s=m2m_s, m2l_s=m2l_s, list3_s=list3_s, list4_s=list4_s, l2l_s=l2l_s,
        l2p_s=l2p_s, near_list1_s=near_s,
        far_list234_s=p2m_s + m2m_s + m2l_s + list3_s + list4_s + l2l_s + l2p_s,
        total_s=time.perf_counter() - t_all0, peak_rss_mb=_peak_rss_mb(),
        n_boxes=tree.n_boxes, n_leaves=tree.n_leaves, max_depth=tree.max_depth,
        order=order, backend=backend,
    )
    return AdaptiveFMMResult(pot=pot, grad=grad, timing=timing)


class AdaptiveNativeFMM:
    r"""Reusable Loopty AOT & Native-C adaptive 2D/3D point FMM evaluator."""

    def __init__(
        self,
        sources: Any,
        targets: Any | None = None,
        *,
        kernel: AdaptiveKernelKind = "laplace",
        tol: float = 1.0e-6,
        kappa: float = 0.0,
        helmholtz_k: complex = 0.0,
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None,
        layout: PointsLayout = "auto",
        dtype: Any | None = None,
    ) -> None:
        cfg = AdaptiveTreeConfig() if config is None else config
        tol_f = _validate_tol(tol)
        kap_f, k_c = _validate_kernel_params(kernel, kappa, helmholtz_k)
        coord_dt = _infer_coord_dtype(sources, targets)
        explicit_dt = (
            _resolve_output_dtype(kernel, explicit_dtype=dtype)
            if dtype is not None
            else None
        )
        src_arr, dim = _normalize_points(sources, layout=layout, name="sources")

        self.dim: int = dim
        self.kernel: AdaptiveKernelKind = kernel
        self.tol: float = tol_f
        self.kappa: float = kap_f
        self.helmholtz_k: complex = k_c
        self.normalization: KernelNormalization = normalization
        self.scale: complex = _kernel_scale(dim, kernel, normalization)
        self.config: AdaptiveTreeConfig = cfg
        self.backend: Literal["c", "numpy"] = _resolve_backend(cfg.backend)
        self._coord_dtype: np.dtype[Any] = coord_dt
        self._explicit_dtype: np.dtype[Any] | None = explicit_dt

        leaf_sz = (
            cfg.max_leaf_size
            if cfg.max_leaf_size is not None
            else _default_max_leaf_size(dim, kernel, self.tol)
        )
        tgt_arr = (
            None
            if targets is None
            else _normalize_points(targets, dim=dim, layout=layout, name="targets")[
                0
            ]
        )
        self.tree: AdaptiveTree = build_adaptive_tree(
            src_arr, tgt_arr, max_leaf_size=leaf_sz, max_level=cfg.max_level,
            max_memory_bytes=cfg.max_memory_bytes, backend=self.backend,
            layout="dxN",
        )
        self._cone_plans_3d: list[_Level3DConePlan] | None = (
            _build_3d_cone_plans(self.tree)
            if (dim == 3 and self.backend == "c" and self.tree.n_boxes > 0)
            else None
        )
        self._tile_plan: _AdaptiveTilePlan | None = (
            _build_tile_plan(self.tree)
            if (
                self.backend == "c"
                and self.tree.n_boxes > 0
                and (
                    (dim == 3 and kernel != "helmholtz")
                    or (dim == 2 and kernel == "laplace")
                )
            )
            else None
        )
        self._l34_plan_cache: dict[tuple[int, int], _List34TilePlan] = {}
        self._lap2d_ws_cache: dict[
            tuple[int, int, int, int, int, int], dict[str, Any]
        ] = {}
        self._fmm3d_ws_cache: dict[
            tuple[int, int, int, int, int, int], dict[str, Any]
        ] = {}
        self._helm3d_classical_cache: dict[float, Any] = {}
        self._helm3d_wideband_cache: dict[float, Any] = {}

    def _get_l34_plan(self, l3_th: int, l4_th: int) -> _List34TilePlan:
        """Return cached List-3/List-4 tile plan for ``(l3_th, l4_th)``."""
        key = (int(l3_th), int(l4_th))
        cached = self._l34_plan_cache.get(key)
        if cached is None:
            assert self._tile_plan is not None
            cached = _build_list34_tile_plan(
                self.tree, self._tile_plan, int(l3_th), int(l4_th)
            )
            self._l34_plan_cache[key] = cached
        return cached

    def evaluate(
        self,
        charges: Any | None = None,
        dipoles: Any | None = None,
        *,
        pg: int = 1,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> AdaptiveFMMResult:
        """Evaluate potentials (``pg=1``) or potentials + gradients (``pg=2``)."""
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")
        if list3_p2p_threshold is not None and int(list3_p2p_threshold) < 0:
            raise ValueError(
                f"list3_p2p_threshold must be >= 0, got {list3_p2p_threshold!r}"
            )
        if list4_p2p_threshold is not None and int(list4_p2p_threshold) < 0:
            raise ValueError(
                f"list4_p2p_threshold must be >= 0, got {list4_p2p_threshold!r}"
            )

        t_all0 = time.perf_counter()
        tree = self.tree
        out_dt = _resolve_output_dtype(
            self.kernel, explicit_dtype=self._explicit_dtype,
            coord_dtype=self._coord_dtype, charges=charges, dipoles=dipoles,
        )
        q_in, d_in, nd, squeezed = _normalize_densities(
            self.dim, tree.n_src, charges, dipoles,
            is_complex=(self.kernel == "helmholtz"),
        )
        if tree.n_src == 0 or tree.n_tgt == 0:
            return _build_result(
                tree,
                np.zeros((nd, tree.n_tgt), dtype=out_dt),
                np.zeros((nd, self.dim, tree.n_tgt), dtype=out_dt)
                if pg == 2
                else None,
                (0.0,) * 8,
                t_all0=t_all0,
                order=0,
                backend=self.backend,
                out_dt=out_dt,
                squeezed=squeezed,
            )

        is_fp32 = out_dt in (np.dtype(np.float32), np.dtype(np.complex64))
        eval_tol = max(self.tol, 1.0e-7) if is_fp32 else self.tol

        if self.dim == 3 and self.kernel == "helmholtz":
            pot_out, grad_out, st_h3, order = _eval_helmholtz_3d_fmm(
                self, q_in, d_in, nd=nd, eval_tol=eval_tol, pg=pg,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
            )
            return _build_result(
                tree, pot_out, grad_out, st_h3, t_all0=t_all0, order=order,
                backend=self.backend, out_dt=out_dt, squeezed=squeezed,
            )

        h_lv2 = tree.root_extent / 4.0
        kh_max = (
            abs(self.helmholtz_k) * h_lv2
            if self.kernel == "helmholtz"
            else (self.kappa * h_lv2 if self.kernel == "yukawa" else 0.0)
        )
        has_far = (
            tree.list2_boxes.size > 0
            or tree.list3_boxes.size > 0
            or tree.list4_boxes.size > 0
        )
        if self.dim == 2 and self.kernel == "helmholtz" and has_far:
            req_ord = _required_order_unclamped(
                2,
                "helmholtz",
                eval_tol,
                kh_max=kh_max,
                has_dipoles=d_in is not None,
                pg=pg,
            )
            if req_ord > 64:
                raise ValueError(
                    "2D Helmholtz wavenumber exceeds low/mid-kH Graf multipole "
                    f"regime (|k|*h_lv2={kh_max:.3g}, "
                    f"required order={req_ord} > 64); "
                    "use WidebandHelmholtz2DFMM for high-frequency 2D problems"
                )
        order = _select_order(
            self.dim, self.kernel, eval_tol, kh_max=kh_max,
            has_dipoles=d_in is not None, pg=pg,
        )

        q_soa = (
            None if q_in is None else np.ascontiguousarray(q_in[:, tree.src_perm])
        )
        d_soa = (
            None if d_in is None else np.ascontiguousarray(d_in[:, :, tree.src_perm])
        )
        if self.backend == "numpy":
            pot_soa, grad_soa, tmap = _eval_adaptive_fmm_numpy(
                tree, q_soa, d_soa, kernel=self.kernel, order=order, tol=eval_tol,
                kappa=self.kappa, helmholtz_k=self.helmholtz_k, scale=self.scale,
                pg=pg,
            )
            st = (
                tmap["p2m_s"], tmap["m2m_s"], tmap["m2l_s"], tmap["list3_s"],
                tmap["list4_s"], tmap["l2l_s"], tmap["l2p_s"], tmap["near_list1_s"],
            )
        else:
            pot_soa, grad_soa, st = self._evaluate_c(
                q_soa, d_soa, nd=nd, order=order, pg=pg,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
            )

        pot_out = np.ascontiguousarray(pot_soa[:, tree.tgt_inv_perm], dtype=out_dt)
        grad_out = (
            None
            if grad_soa is None
            else np.ascontiguousarray(
                grad_soa[:, :, tree.tgt_inv_perm], dtype=out_dt
            )
        )
        return _build_result(
            tree, pot_out, grad_out, st, t_all0=t_all0, order=order,
            backend=self.backend, out_dt=out_dt, squeezed=squeezed,
        )

    def _evaluate_c(
        self, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *, nd: int,
        order: int, pg: int, list3_p2p_threshold: int | None,
        list4_p2p_threshold: int | None,
    ) -> tuple[np.ndarray, np.ndarray | None, tuple[float, ...]]:
        """Execute all near-field and far-field stages via Loopty kernels + AOT."""
        tree = self.tree
        has_chg, has_dip = int(q_soa is not None), int(d_soa is not None)
        if self.dim == 2:
            dflt = max(8, order // 2)
            l3_th = dflt if list3_p2p_threshold is None else int(list3_p2p_threshold)
            l4_th = dflt if list4_p2p_threshold is None else int(list4_p2p_threshold)
            fn = (
                _evaluate_lap2d_c_impl
                if self.kernel == "laplace"
                else _evaluate_bessel2d_c_impl
            )
            return fn(
                self, q_soa, d_soa, nd=nd, order=order, pg=pg, l3_th=l3_th,
                l4_th=l4_th,
            )

        n_sh = (order + 1) ** 2
        coeff_bytes = 2 * tree.n_boxes * nd * n_sh * 8
        if coeff_bytes > self.config.max_memory_bytes:
            raise MemoryError(
                f"3D expansion buffers ({coeff_bytes} B) exceed "
                f"max_memory_bytes={self.config.max_memory_bytes}"
            )
        dflt3 = max(16, n_sh // 4)
        l3_th = dflt3 if list3_p2p_threshold is None else int(list3_p2p_threshold)
        l4_th = dflt3 if list4_p2p_threshold is None else int(list4_p2p_threshold)
        assert self._tile_plan is not None
        plan = self._tile_plan
        ws = _get_fmm3d_workspace_impl(
            self, order, has_chg, has_dip, pg, l3_th, l4_th
        )
        l34, src_lp, tgt_lp = ws["l34"], plan.src_leaf_plan, plan.tgt_leaf_plan

        pot = np.zeros((nd, tree.n_tgt), dtype=np.float64)
        grad = np.zeros((nd, 3, tree.n_tgt), dtype=np.float64) if pg == 2 else None
        near_s = p2m_s = m2m_s = m2l_s = list3_s = list4_s = l2l_s = l2p_s = 0.0
        mp_d, mp_src, loc_d = ws["mp_d"], ws["mp_src"], ws["loc_d"]
        pot_t, gx_t, gy_t, gz_t = ws["pot_t"], ws["gx_t"], ws["gy_t"], ws["gz_t"]
        pot_v, gx_v, gy_v, gz_v = ws["pot_v"], ws["gx_v"], ws["gy_v"], ws["gz_v"]
        has_far = (
            tree.list2_boxes.size > 0
            or tree.list3_boxes.size > 0
            or tree.list4_boxes.size > 0
        )

        for d in range(nd):
            if q_soa is not None:
                qd = q_soa[d]
                np.multiply(qd[plan.stile_src_idx], plan.stile_valid, out=ws["q_t"])
                _gather_leaf_into(ws["q_src"], qd, src_lp)
                if l34.l3_has_p2p:
                    np.multiply(
                        qd[l34.l3_extra_src_idx], l34.l3_extra_valid,
                        out=ws["l3_q_t"],
                    )
            if d_soa is not None:
                for ax, tk, sk, l3k in (
                    (0, "dx_t", "dx_src", "l3_dx_t"),
                    (1, "dy_t", "dy_src", "l3_dy_t"),
                    (2, "dz_t", "dz_src", "l3_dz_t"),
                ):
                    dd = d_soa[d, ax]
                    np.multiply(dd[plan.stile_src_idx], plan.stile_valid, out=ws[tk])
                    _gather_leaf_into(ws[sk], dd, src_lp)
                    if l34.l3_has_p2p:
                        np.multiply(
                            dd[l34.l3_extra_src_idx], l34.l3_extra_valid, out=ws[l3k]
                        )

            for buf in (
                pot_t, gx_t, gy_t, gz_t, mp_d, loc_d, pot_v, gx_v, gy_v, gz_v,
            ):
                buf.fill(0.0)

            t0 = time.perf_counter()
            if ws["b_l1"] is not None:
                ws["b_l1"]()
            near_s += time.perf_counter() - t0
            if not has_far:
                _unpack_tiled_into_1d(pot[d], pot_t, plan)
                if pg == 2 and grad is not None:
                    for ax, gt in enumerate((gx_t, gy_t, gz_t)):
                        _unpack_tiled_into_1d(grad[d, ax], gt, plan)
                continue

            t0 = time.perf_counter()
            if ws["b_p2m_chg"] is not None:
                ws["b_p2m_chg"]()
            if ws["b_p2m_dip"] is not None:
                mx_p, my_p, mz_p, b_dx, b_dy, b_dz, b_df = ws["b_p2m_dip"]
                mx_p.fill(0.0)
                my_p.fill(0.0)
                mz_p.fill(0.0)
                b_dx()
                b_dy()
                b_dz()
                b_df()
            p2m_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            for b_m2m in ws["m2m_levels"]:
                mp_src[:] = mp_d
                b_m2m()
            m2m_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            for step in ws["m2l_steps"]:
                _run_m2l_3d_axis_step(step, mp_d, loc_d)
            m2l_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            if ws["b_l3_m2p"] is not None:
                ws["b_l3_pack"]()
                ws["b_l3_m2p"]()
                l3_tt, l3_offs = ws["l3_act_tt"], ws["l3_act_offs"]
                pot_t[l3_tt] += np.add.reduceat(ws["pot_p"], l3_offs, axis=0)
                if pg == 2 and grad is not None:
                    for gt, pk in ((gx_t, "gx_p"), (gy_t, "gy_p"), (gz_t, "gz_p")):
                        gt[l3_tt] += np.add.reduceat(ws[pk], l3_offs, axis=0)
            if ws["b_l3_p2p"] is not None:
                ws["b_l3_p2p"]()
            list3_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            if ws["b_l4_p2l"] is not None:
                l4_tb, l4_offs, loc_p = (
                    ws["l4_act_tboxes"], ws["l4_act_offs"], ws["loc_p"],
                )
                ws["b_l4_p2l"]()
                loc_d[l4_tb] += np.add.reduceat(loc_p, l4_offs, axis=0)
                if ws["b_l4_dip"] is not None:
                    mx_l, my_l, mz_l, b_lx, b_ly, b_lz, b_ldf = ws["b_l4_dip"]
                    for ml, bl in ((mx_l, b_lx), (my_l, b_ly), (mz_l, b_lz)):
                        bl()
                        ml[l4_tb] = np.add.reduceat(loc_p, l4_offs, axis=0)
                    b_ldf()
            if ws["b_l4_p2p"] is not None:
                ws["b_l4_p2p"]()
            list4_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            for valid_c, has_tgt, ch_out, b_l2l in ws["l2l_levels"]:
                b_l2l()
                loc_d[valid_c] += ch_out[has_tgt]
            l2l_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            if ws["b_l2p_pack"] is not None:
                ws["b_l2p_pack"]()
            if ws["b_l2p"] is not None:
                ws["b_l2p"]()
            _unpack_tiled_into_1d(pot[d], pot_t, plan)
            _scatter_leaf_add(pot[d], pot_v, tgt_lp)
            if pg == 2 and grad is not None:
                for ax, gt, gv in (
                    (0, gx_t, gx_v), (1, gy_t, gy_v), (2, gz_t, gz_v),
                ):
                    _unpack_tiled_into_1d(grad[d, ax], gt, plan)
                    _scatter_leaf_add(grad[d, ax], gv, tgt_lp)
            l2p_s += time.perf_counter() - t0

        return (
            pot, grad, (p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s),
        )


def adaptive_fmm_eval(
    sources: Any, *, targets: Any | None = None, charges: Any | None = None,
    dipoles: Any | None = None, kernel: AdaptiveKernelKind = "laplace",
    tol: float = 1.0e-6, kappa: float = 0.0, helmholtz_k: complex = 0.0,
    normalization: KernelNormalization = "green", pg: int = 1,
    config: AdaptiveTreeConfig | None = None, layout: PointsLayout = "auto",
    dtype: Any | None = None,
) -> AdaptiveFMMResult:
    """One-shot compiled adaptive 2D/3D FMM evaluation."""
    return AdaptiveNativeFMM(
        sources, targets, kernel=kernel, tol=tol, kappa=kappa,
        helmholtz_k=helmholtz_k, normalization=normalization, config=config,
        layout=layout, dtype=dtype,
    ).evaluate(charges=charges, dipoles=dipoles, pg=pg)
