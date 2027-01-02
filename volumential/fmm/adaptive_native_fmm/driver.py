# SPDX-License-Identifier: MIT
"""Public AdaptiveNativeFMM evaluator class and one-shot wrapper."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np

from volumential.fmm.adaptive_native_fmm._numpy_eval import _eval_adaptive_fmm_numpy
from volumential.fmm.adaptive_native_fmm.direct import build_adaptive_tree
from volumential.fmm.adaptive_native_fmm.runtime import _resolve_backend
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


_HELM3D_CLASSICAL_MAX_KH: float = 6.0
_HELM3D_CLASSICAL_MAX_ORDER: int = 37


def _build_result(
    tree: AdaptiveTree, pot: np.ndarray, grad: np.ndarray | None,
    st: tuple[float, ...], *, t_all0: float, order: int, backend: str,
    out_dt: np.dtype[Any], squeezed: bool,
) -> AdaptiveFMMResult:
    """Cast/squeeze outputs and package :class:`AdaptiveFMMResult`."""
    if pot.dtype != out_dt:
        pot = np.ascontiguousarray(pot, dtype=out_dt)
    if grad is not None and grad.dtype != out_dt:
        grad = np.ascontiguousarray(grad, dtype=out_dt)
    if squeezed:
        pot = pot[0]
        if grad is not None:
            grad = grad[0]
    timing = AdaptiveFMMTiming(
        tree.tree_build_s, tree.list_build_s, *st[:7], st[7], sum(st[:7]),
        time.perf_counter() - t_all0, _peak_rss_mb(), tree.n_boxes, tree.n_leaves,
        tree.max_depth, order, backend,
    )
    return AdaptiveFMMResult(pot=pot, grad=grad, timing=timing)


def _eval_helmholtz_3d_wideband(
    fmm_obj: AdaptiveNativeFMM, q_in: np.ndarray | None, d_in: np.ndarray | None,
    *, nd: int, eval_tol: float, pg: int,
) -> tuple[np.ndarray, np.ndarray | None, tuple[float, ...], int]:
    """Route high-k 3D Helmholtz to :class:`WidebandHelmholtz3DFMM`."""
    from volumential.fmm.wideband_helmholtz_3d import (
        WidebandHelmholtz3DConfig,
        WidebandHelmholtz3DFMM,
    )

    tree, wb_tol = fmm_obj.tree, max(float(eval_tol), 1.0e-12)
    wb = fmm_obj._helm3d_wideband_cache.get(wb_tol)
    if wb is None:
        src_o = np.ascontiguousarray(tree.src_soa[:, tree.src_inv_perm], np.float64)
        tgt_o = (
            None
            if tree.same_src_tgt
            else np.ascontiguousarray(tree.tgt_soa[:, tree.tgt_inv_perm], np.float64)
        )
        wb_cfg = WidebandHelmholtz3DConfig(
            k=fmm_obj.helmholtz_k, tol=wb_tol, ncrit=fmm_obj.config.max_leaf_size,
            max_level=min(int(fmm_obj.config.max_level), 20),
            normalization=fmm_obj.normalization,
            use_native_c=(fmm_obj.backend == "c"), points_layout="3xN",
        )
        wb = WidebandHelmholtz3DFMM(src_o, targets=tgt_o, config=wb_cfg)
        fmm_obj._helm3d_wideband_cache[wb_tol] = wb

    pot_out = np.zeros((nd, tree.n_tgt), dtype=np.complex128)
    grad_out = (
        np.zeros((nd, 3, tree.n_tgt), dtype=np.complex128) if pg == 2 else None
    )
    keys = (
        "p2m_s", "upward_s", "m2l_s", "list3_s", "list4_s",
        "downward_s", "l2p_s", "near_s",
    )
    st_acc, max_ord = [0.0] * 8, 0
    for d in range(nd):
        wb_res = wb.evaluate(
            charges=None if q_in is None else q_in[d],
            dipoles=None if d_in is None else d_in[d], pg=pg,
        )
        pot_out[d] = wb_res.potential
        if grad_out is not None and wb_res.grad is not None:
            grad_out[d] = wb_res.grad
        for i, k in enumerate(keys):
            st_acc[i] += float(wb_res.timings.get(k, 0.0))
        lvl_orders = wb_res.stats.get("level_orders", {})
        if lvl_orders:
            max_ord = max(max_ord, *(int(v) for v in lvl_orders.values()))
    return pot_out, grad_out, tuple(st_acc), max_ord


class AdaptiveNativeFMM:
    r"""Reusable Loopty AOT & Native-C adaptive 2D/3D point FMM evaluator."""

    def __init__(
        self, sources: Any, targets: Any | None = None, *,
        kernel: AdaptiveKernelKind = "laplace", tol: float = 1.0e-6,
        kappa: float = 0.0, helmholtz_k: complex = 0.0,
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None, layout: PointsLayout = "auto",
        dtype: Any | None = None,
    ) -> None:
        cfg = AdaptiveTreeConfig() if config is None else config
        tol_f = _validate_tol(tol)
        kap_f, k_c = _validate_kernel_params(kernel, kappa, helmholtz_k)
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
        self._coord_dtype: np.dtype[Any] = _infer_coord_dtype(sources, targets)
        self._explicit_dtype: np.dtype[Any] | None = (
            _resolve_output_dtype(kernel, explicit_dtype=dtype)
            if dtype is not None
            else None
        )
        leaf_sz = (
            cfg.max_leaf_size
            if cfg.max_leaf_size is not None
            else _default_max_leaf_size(dim, kernel, self.tol)
        )
        tgt_arr = (
            None
            if targets is None
            else _normalize_points(
                targets, dim=dim, layout=layout, name="targets"
            )[0]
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
        self._fmm3d_far_ws_cache: dict[Any, dict[str, Any]] = {}
        self._helm3d_wideband_cache: dict[float, Any] = {}

    def evaluate(
        self, charges: Any | None = None, dipoles: Any | None = None, *,
        pg: int = 1, list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> AdaptiveFMMResult:
        """Evaluate potentials (``pg=1``) or potentials + gradients (``pg=2``)."""
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")
        for nm, val in (
            ("list3_p2p_threshold", list3_p2p_threshold),
            ("list4_p2p_threshold", list4_p2p_threshold),
        ):
            if val is not None and int(val) < 0:
                raise ValueError(f"{nm} must be >= 0, got {val!r}")

        t_all0, tree = time.perf_counter(), self.tree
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
                tree, np.zeros((nd, tree.n_tgt), dtype=out_dt),
                np.zeros((nd, self.dim, tree.n_tgt), dtype=out_dt)
                if pg == 2
                else None,
                (0.0,) * 8, t_all0=t_all0, order=0, backend=self.backend,
                out_dt=out_dt, squeezed=squeezed,
            )

        is_fp32 = out_dt in (np.dtype(np.float32), np.dtype(np.complex64))
        eval_tol = max(self.tol, 1.0e-7) if is_fp32 else self.tol
        has_far = (
            tree.list2_boxes.size > 0
            or tree.list3_boxes.size > 0
            or tree.list4_boxes.size > 0
        )
        h_lv2 = tree.root_extent / 4.0
        kh_max = (
            abs(self.helmholtz_k) * h_lv2
            if self.kernel == "helmholtz"
            else (self.kappa * h_lv2 if self.kernel == "yukawa" else 0.0)
        )
        if self.dim == 3 and self.kernel == "helmholtz" and has_far:
            p_req = _required_order_unclamped(
                3, "helmholtz", eval_tol, kh_max=kh_max,
                has_dipoles=d_in is not None, pg=pg,
            )
            if (
                kh_max > _HELM3D_CLASSICAL_MAX_KH
                or p_req > _HELM3D_CLASSICAL_MAX_ORDER
            ):
                pot_out, grad_out, st_wb, order = _eval_helmholtz_3d_wideband(
                    self, q_in, d_in, nd=nd, eval_tol=eval_tol, pg=pg
                )
                return _build_result(
                    tree, pot_out, grad_out, st_wb, t_all0=t_all0, order=order,
                    backend=self.backend, out_dt=out_dt, squeezed=squeezed,
                )

        if self.dim == 2 and self.kernel == "helmholtz" and has_far:
            req_ord = _required_order_unclamped(
                2, "helmholtz", eval_tol, kh_max=kh_max,
                has_dipoles=d_in is not None, pg=pg,
            )
            if req_ord > 64:
                raise ValueError(
                    "2D Helmholtz wavenumber exceeds low/mid-kH Graf multipole "
                    f"regime (|k|*h_lv2={kh_max:.3g}, "
                    f"required order={req_ord} > 64); "
                    "use WidebandHelmholtz2DFMM for high-frequency 2D problems"
                )
        order = (
            _select_order(
                self.dim, self.kernel, eval_tol, kh_max=kh_max,
                has_dipoles=d_in is not None, pg=pg,
            )
            if has_far
            else 0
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
            from volumential.fmm.classical_kernels_native._scalar_native import (
                _evaluate_c_impl,
            )

            pot_soa, grad_soa, _, st = _evaluate_c_impl(
                self, q_soa, d_soa, nd=nd, order=order, pg=pg,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold, skip_list1=False,
                eval_tol=eval_tol,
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
