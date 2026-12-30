# SPDX-License-Identifier: MIT
"""Public AdaptiveNativeFMM evaluator class and one-shot wrapper."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np

from volumential.fmm.adaptive_native_fmm._helmholtz_3d import _eval_helmholtz_3d_fmm
from volumential.fmm.adaptive_native_fmm._native_2d import (
    _evaluate_bessel2d_c_impl,
    _evaluate_lap2d_c_impl,
    _get_lap2d_workspace_impl,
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
    _List34TilePlan,
    _resolve_backend,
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


class AdaptiveNativeFMM:
    r"""Reusable Loopty AOT & Native-C adaptive 2D/3D point FMM evaluator.

    Builds the adaptive quadtree/octree and exact List-1/2/3/4 interaction
    lists once on construction, then supports repeated evaluations across
    different charge/dipole vectors, ``nd >= 1`` multi-density batches, and
    ``pg in {1, 2}`` (potential or potential + gradient).

    Parameters
    ----------
    sources:
        Source coordinates of shape ``(dim, N_s)`` or ``(N_s, dim)``
        (``dim in {2, 3}``).
    targets:
        Optional target coordinates of shape ``(dim, N_t)`` or ``(N_t, dim)``.
        When ``None``, targets coincide with *sources* (excluding self-terms).
    kernel:
        ``'laplace'``, ``'yukawa'``, or ``'helmholtz'`` (2D low/mid-:math:`kH`,
        and 3D low-, mid-, and moderate/high-:math:`kD` via automatic upgrade
        from 6-cone Sommerfeld plane waves to Rokhlin wideband signatures).
    tol:
        Target relative tolerance in ``(0, 0.1]`` (e.g. ``1e-6``, ``1e-9``,
        ``1e-12``).
    kappa:
        Positive screening parameter for ``kernel='yukawa'``.
    helmholtz_k:
        Finite non-zero real or complex wavenumber
        (:math:`\\operatorname{Im} k \\ge 0`) for 2D or 3D
        ``kernel='helmholtz'``.
    normalization:
        ``'green'`` (PDE Green's function: ``-1/(2*pi) log r`` in 2D Laplace,
        ``1/(2*pi) K_0`` in 2D Yukawa, ``(i/4) H_0^(1)`` in 2D Helmholtz,
        ``1/(4*pi r)`` / ``exp(-kappa r)/(4*pi r)`` / ``exp(i k r)/(4*pi r)``
        in 3D) or ``'raw'``.
    config:
        Optional :class:`~volumential.tree.adaptive.AdaptiveTreeConfig`
        controlling leaf capacity, max depth, flat C arena memory budget, and
        backend selection.
    layout:
        Coordinate layout selector (``'auto'``, ``'dxN'``, or ``'Nxd'``).
    dtype:
        Optional explicit output dtype (``float32`` / ``float64`` for real
        kernels; ``complex64`` / ``complex128`` for Helmholtz). When ``None``,
        inferred from coordinate and density inputs via ``np.result_type``.
    """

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
        explicit_dt: np.dtype[Any] | None = (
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
            src_arr,
            tgt_arr,
            max_leaf_size=leaf_sz,
            max_level=cfg.max_level,
            max_memory_bytes=cfg.max_memory_bytes,
            backend=self.backend,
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
        """Evaluate potentials (``pg=1``) or potentials + gradients (``pg=2``).

        Parameters
        ----------
        charges:
            Optional charge strengths of shape ``(N_s,)`` or ``(nd, N_s)``.
        dipoles:
            Optional dipole vectors of shape ``(dim, N_s)`` or
            ``(nd, dim, N_s)``.
        pg:
            ``1`` for potential only, ``2`` for potential and gradient.
        list3_p2p_threshold:
            Optional source-count threshold below which List-3 boxes evaluate
            via exact P2P instead of M2P. Set to ``0`` to force pure M2P.
        list4_p2p_threshold:
            Optional target-count threshold below which List-4 leaf boxes
            evaluate via exact P2P instead of P2L. Set to ``0`` to force pure P2L.

        Returns
        -------
        AdaptiveFMMResult
            Evaluated potentials, optional gradients, and stage timings.
        """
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
        is_cplx = self.kernel == "helmholtz"
        out_dt = _resolve_output_dtype(
            self.kernel,
            explicit_dtype=self._explicit_dtype,
            coord_dtype=self._coord_dtype,
            charges=charges,
            dipoles=dipoles,
        )
        q_in, d_in, nd, squeezed = _normalize_densities(
            self.dim, tree.n_src, charges, dipoles, is_complex=is_cplx
        )

        if tree.n_src == 0 or tree.n_tgt == 0:
            pot_empty = np.zeros((nd, tree.n_tgt), dtype=out_dt)
            grad_empty = (
                np.zeros((nd, self.dim, tree.n_tgt), dtype=out_dt)
                if pg == 2
                else None
            )
            if squeezed:
                pot_empty = pot_empty[0]
                if grad_empty is not None:
                    grad_empty = grad_empty[0]
            timing_empty = AdaptiveFMMTiming(
                tree_build_s=tree.tree_build_s,
                list_build_s=tree.list_build_s,
                p2m_s=0.0,
                m2m_s=0.0,
                m2l_s=0.0,
                list3_s=0.0,
                list4_s=0.0,
                l2l_s=0.0,
                l2p_s=0.0,
                near_list1_s=0.0,
                far_list234_s=0.0,
                total_s=time.perf_counter() - t_all0,
                peak_rss_mb=_peak_rss_mb(),
                n_boxes=tree.n_boxes,
                n_leaves=tree.n_leaves,
                max_depth=tree.max_depth,
                order=0,
                backend=self.backend,
            )
            return AdaptiveFMMResult(
                pot=pot_empty, grad=grad_empty, timing=timing_empty
            )

        is_fp32_out = out_dt in (np.dtype(np.float32), np.dtype(np.complex64))
        eval_tol = max(self.tol, 1.0e-7) if is_fp32_out else self.tol

        if self.dim == 3 and self.kernel == "helmholtz":
            pot_out, grad_out, st_h3, order = _eval_helmholtz_3d_fmm(
                self,
                q_in,
                d_in,
                nd=nd,
                eval_tol=eval_tol,
                pg=pg,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
            )
            (
                p2m_s,
                m2m_s,
                m2l_s,
                list3_s,
                list4_s,
                l2l_s,
                l2p_s,
                near_s,
            ) = st_h3
            if pot_out.dtype != out_dt:
                pot_out = np.ascontiguousarray(pot_out, dtype=out_dt)
            if grad_out is not None and grad_out.dtype != out_dt:
                grad_out = np.ascontiguousarray(grad_out, dtype=out_dt)
            if squeezed:
                pot_out = pot_out[0]
                if grad_out is not None:
                    grad_out = grad_out[0]
            total_s = time.perf_counter() - t_all0
            far_s = p2m_s + m2m_s + m2l_s + list3_s + list4_s + l2l_s + l2p_s
            timing = AdaptiveFMMTiming(
                tree_build_s=tree.tree_build_s,
                list_build_s=tree.list_build_s,
                p2m_s=p2m_s,
                m2m_s=m2m_s,
                m2l_s=m2l_s,
                list3_s=list3_s,
                list4_s=list4_s,
                l2l_s=l2l_s,
                l2p_s=l2p_s,
                near_list1_s=near_s,
                far_list234_s=far_s,
                total_s=total_s,
                peak_rss_mb=_peak_rss_mb(),
                n_boxes=tree.n_boxes,
                n_leaves=tree.n_leaves,
                max_depth=tree.max_depth,
                order=order,
                backend=self.backend,
            )
            return AdaptiveFMMResult(pot=pot_out, grad=grad_out, timing=timing)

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
            self.dim,
            self.kernel,
            eval_tol,
            kh_max=kh_max,
            has_dipoles=d_in is not None,
            pg=pg,
        )

        q_soa = (
            None if q_in is None else np.ascontiguousarray(q_in[:, tree.src_perm])
        )
        d_soa = (
            None if d_in is None else np.ascontiguousarray(d_in[:, :, tree.src_perm])
        )

        if self.backend == "numpy":
            pot_soa, grad_soa, tmap = _eval_adaptive_fmm_numpy(
                tree,
                q_soa,
                d_soa,
                kernel=self.kernel,
                order=order,
                tol=eval_tol,
                kappa=self.kappa,
                helmholtz_k=self.helmholtz_k,
                scale=self.scale,
                pg=pg,
            )
            p2m_s = tmap["p2m_s"]
            m2m_s = tmap["m2m_s"]
            m2l_s = tmap["m2l_s"]
            list3_s = tmap["list3_s"]
            list4_s = tmap["list4_s"]
            l2l_s = tmap["l2l_s"]
            l2p_s = tmap["l2p_s"]
            near_s = tmap["near_list1_s"]
        else:
            pot_soa, grad_soa, st = self._evaluate_c(
                q_soa,
                d_soa,
                nd=nd,
                order=order,
                pg=pg,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
            )
            p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s = st

        pot_out = np.ascontiguousarray(pot_soa[:, tree.tgt_inv_perm], dtype=out_dt)
        grad_out = (
            None
            if grad_soa is None
            else np.ascontiguousarray(
                grad_soa[:, :, tree.tgt_inv_perm], dtype=out_dt
            )
        )
        if squeezed:
            pot_out = pot_out[0]
            if grad_out is not None:
                grad_out = grad_out[0]

        total_s = time.perf_counter() - t_all0
        far_s = p2m_s + m2m_s + m2l_s + list3_s + list4_s + l2l_s + l2p_s
        timing = AdaptiveFMMTiming(
            tree_build_s=tree.tree_build_s,
            list_build_s=tree.list_build_s,
            p2m_s=p2m_s,
            m2m_s=m2m_s,
            m2l_s=m2l_s,
            list3_s=list3_s,
            list4_s=list4_s,
            l2l_s=l2l_s,
            l2p_s=l2p_s,
            near_list1_s=near_s,
            far_list234_s=far_s,
            total_s=total_s,
            peak_rss_mb=_peak_rss_mb(),
            n_boxes=tree.n_boxes,
            n_leaves=tree.n_leaves,
            max_depth=tree.max_depth,
            order=order,
            backend=self.backend,
        )
        return AdaptiveFMMResult(pot=pot_out, grad=grad_out, timing=timing)

    def _get_lap2d_workspace(
        self,
        order: int,
        has_chg: int,
        has_dip: int,
        pg: int,
        l3_th: int,
        l4_th: int,
    ) -> dict[str, Any]:
        """Build or return cached pre-bound 2D Laplace kernel workspace."""
        return _get_lap2d_workspace_impl(
            self, order, has_chg, has_dip, pg, l3_th, l4_th
        )

    def _evaluate_lap2d_c(
        self,
        q_soa: np.ndarray | None,
        d_soa: np.ndarray | None,
        *,
        nd: int,
        order: int,
        pg: int,
        l3_th: int,
        l4_th: int,
    ) -> tuple[np.ndarray, np.ndarray | None, tuple[float, ...]]:
        """Execute 2D Laplace adaptive FMM via pre-bound Loopty Native-C kernels."""
        return _evaluate_lap2d_c_impl(
            self,
            q_soa,
            d_soa,
            nd=nd,
            order=order,
            pg=pg,
            l3_th=l3_th,
            l4_th=l4_th,
        )

    def _evaluate_bessel2d_c(
        self,
        q_soa: np.ndarray | None,
        d_soa: np.ndarray | None,
        *,
        nd: int,
        order: int,
        pg: int,
        l3_th: int,
        l4_th: int,
    ) -> tuple[np.ndarray, np.ndarray | None, tuple[float, ...]]:
        """Execute 2D Yukawa/Helmholtz FMM via Loopty AOT M2M/L2L/M2L + special C."""
        return _evaluate_bessel2d_c_impl(
            self,
            q_soa,
            d_soa,
            nd=nd,
            order=order,
            pg=pg,
            l3_th=l3_th,
            l4_th=l4_th,
        )

    def _evaluate_c(
        self,
        q_soa: np.ndarray | None,
        d_soa: np.ndarray | None,
        *,
        nd: int,
        order: int,
        pg: int,
        list3_p2p_threshold: int | None,
        list4_p2p_threshold: int | None,
    ) -> tuple[np.ndarray, np.ndarray | None, tuple[float, ...]]:
        """Execute all near-field and far-field stages via Loopty kernels + AOT."""
        tree = self.tree
        has_chg = 1 if q_soa is not None else 0
        has_dip = 1 if d_soa is not None else 0

        if self.dim == 2:
            l3_th = (
                int(list3_p2p_threshold)
                if list3_p2p_threshold is not None
                else max(8, order // 2)
            )
            l4_th = (
                int(list4_p2p_threshold)
                if list4_p2p_threshold is not None
                else max(8, order // 2)
            )
            if self.kernel == "laplace":
                return self._evaluate_lap2d_c(
                    q_soa,
                    d_soa,
                    nd=nd,
                    order=order,
                    pg=pg,
                    l3_th=l3_th,
                    l4_th=l4_th,
                )
            return self._evaluate_bessel2d_c(
                q_soa,
                d_soa,
                nd=nd,
                order=order,
                pg=pg,
                l3_th=l3_th,
                l4_th=l4_th,
            )

        # 3D Laplace & 3D Yukawa (pre-bound BoundNativeCKernel workspace)
        n_sh = (order + 1) ** 2
        coeff_bytes = 2 * tree.n_boxes * nd * n_sh * 8
        if coeff_bytes > self.config.max_memory_bytes:
            raise MemoryError(
                f"3D expansion buffers ({coeff_bytes} B) exceed "
                f"max_memory_bytes={self.config.max_memory_bytes}"
            )
        l3_th = (
            int(list3_p2p_threshold)
            if list3_p2p_threshold is not None
            else max(16, n_sh // 4)
        )
        l4_th = (
            int(list4_p2p_threshold)
            if list4_p2p_threshold is not None
            else max(16, n_sh // 4)
        )
        assert self._tile_plan is not None
        plan = self._tile_plan
        ws = self._get_fmm3d_workspace(order, has_chg, has_dip, pg, l3_th, l4_th)
        l34 = ws["l34"]
        src_lp = plan.src_leaf_plan
        tgt_lp = plan.tgt_leaf_plan

        pot = np.zeros((nd, tree.n_tgt), dtype=np.float64)
        grad = (
            np.zeros((nd, 3, tree.n_tgt), dtype=np.float64) if pg == 2 else None
        )

        near_s = p2m_s = m2m_s = m2l_s = list3_s = list4_s = l2l_s = l2p_s = 0.0
        mp_d = ws["mp_d"]
        mp_src = ws["mp_src"]
        loc_d = ws["loc_d"]
        pot_t = ws["pot_t"]
        gx_t = ws["gx_t"]
        gy_t = ws["gy_t"]
        gz_t = ws["gz_t"]
        pot_v = ws["pot_v"]
        gx_v = ws["gx_v"]
        gy_v = ws["gy_v"]
        gz_v = ws["gz_v"]

        for d in range(nd):
            if q_soa is not None:
                qd = q_soa[d]
                np.multiply(
                    qd[plan.stile_src_idx], plan.stile_valid, out=ws["q_t"]
                )
                if src_lp.is_contiguous:
                    ws["q_src"][:] = qd
                else:
                    assert src_lp.gather_idx is not None
                    ws["q_src"][:] = qd[src_lp.gather_idx]
                if l34.l3_has_p2p:
                    np.multiply(
                        qd[l34.l3_extra_src_idx],
                        l34.l3_extra_valid,
                        out=ws["l3_q_t"],
                    )
            if d_soa is not None:
                dx_d, dy_d, dz_d = d_soa[d, 0], d_soa[d, 1], d_soa[d, 2]
                np.multiply(
                    dx_d[plan.stile_src_idx], plan.stile_valid, out=ws["dx_t"]
                )
                np.multiply(
                    dy_d[plan.stile_src_idx], plan.stile_valid, out=ws["dy_t"]
                )
                np.multiply(
                    dz_d[plan.stile_src_idx], plan.stile_valid, out=ws["dz_t"]
                )
                if src_lp.is_contiguous:
                    ws["dx_src"][:] = dx_d
                    ws["dy_src"][:] = dy_d
                    ws["dz_src"][:] = dz_d
                else:
                    assert src_lp.gather_idx is not None
                    ws["dx_src"][:] = dx_d[src_lp.gather_idx]
                    ws["dy_src"][:] = dy_d[src_lp.gather_idx]
                    ws["dz_src"][:] = dz_d[src_lp.gather_idx]
                if l34.l3_has_p2p:
                    np.multiply(
                        dx_d[l34.l3_extra_src_idx],
                        l34.l3_extra_valid,
                        out=ws["l3_dx_t"],
                    )
                    np.multiply(
                        dy_d[l34.l3_extra_src_idx],
                        l34.l3_extra_valid,
                        out=ws["l3_dy_t"],
                    )
                    np.multiply(
                        dz_d[l34.l3_extra_src_idx],
                        l34.l3_extra_valid,
                        out=ws["l3_dz_t"],
                    )

            pot_t.fill(0.0)
            gx_t.fill(0.0)
            gy_t.fill(0.0)
            gz_t.fill(0.0)
            mp_d.fill(0.0)
            loc_d.fill(0.0)
            pot_v.fill(0.0)
            gx_v.fill(0.0)
            gy_v.fill(0.0)
            gz_v.fill(0.0)

            # Near-field List-1 (16x16 SIMD)
            t0 = time.perf_counter()
            if ws["b_l1"] is not None:
                ws["b_l1"]()
            near_s += time.perf_counter() - t0

            has_far = (
                tree.list2_boxes.size > 0
                or tree.list3_boxes.size > 0
                or tree.list4_boxes.size > 0
            )
            if not has_far:
                _unpack_tiled_into_1d(pot[d], pot_t, plan)
                if pg == 2 and grad is not None:
                    _unpack_tiled_into_1d(grad[d, 0], gx_t, plan)
                    _unpack_tiled_into_1d(grad[d, 1], gy_t, plan)
                    _unpack_tiled_into_1d(grad[d, 2], gz_t, plan)
                continue

            # 1. P2M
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

            # 2. M2M
            t0 = time.perf_counter()
            for b_m2m in ws["m2m_levels"]:
                mp_src[:] = mp_d
                b_m2m()
            m2m_s += time.perf_counter() - t0

            # 3. List-2 M2L (6-cone diagonal plane-wave)
            t0 = time.perf_counter()
            for step in ws["m2l_steps"]:
                step["m_sub"][:] = mp_d[step["act_s"]]
                if step["b_wrot_fwd"] is not None:
                    step["b_wrot_fwd"]()
                step["b_m2e_rad"]()
                n_ch_re = step["n_ch_re"]
                step["wp_re"][:] = step["wp"][:, :, :n_ch_re]
                step["wp_im"][:] = step["wp"][:, :, n_ch_re:]
                step["wn_re"][:] = step["wn"][:, :, :n_ch_re]
                step["wn_im"][:] = step["wn"][:, :, n_ch_re:]
                step["b_m2e_az"]()
                inv_h_f = step["inv_h"]
                for ch_step in step["chunks"]:
                    ch_step["b_e2e"]()
                    ch_step["b_e2l_az"]()
                    ch_step["b_e2l_rad"]()
                    if ch_step["b_wrot_bwd"] is not None:
                        ch_step["b_wrot_bwd"]()
                    loc_d[ch_step["act_t"]] += inv_h_f * ch_step["out_buf"]
            m2l_s += time.perf_counter() - t0

            # 4. List-3 M2P (+ P2P fallback)
            t0 = time.perf_counter()
            if ws["b_l3_m2p"] is not None:
                ws["b_l3_pack"]()
                ws["b_l3_m2p"]()
                l3_tt = ws["l3_act_tt"]
                l3_offs = ws["l3_act_offs"]
                pot_t[l3_tt] += np.add.reduceat(ws["pot_p"], l3_offs, axis=0)
                if pg == 2 and grad is not None:
                    gx_t[l3_tt] += np.add.reduceat(ws["gx_p"], l3_offs, axis=0)
                    gy_t[l3_tt] += np.add.reduceat(ws["gy_p"], l3_offs, axis=0)
                    gz_t[l3_tt] += np.add.reduceat(ws["gz_p"], l3_offs, axis=0)
            if ws["b_l3_p2p"] is not None:
                ws["b_l3_p2p"]()
            list3_s += time.perf_counter() - t0

            # 5. List-4 P2L (+ P2P fallback)
            t0 = time.perf_counter()
            if ws["b_l4_p2l"] is not None:
                l4_tb = ws["l4_act_tboxes"]
                l4_offs = ws["l4_act_offs"]
                loc_p = ws["loc_p"]
                ws["b_l4_p2l"]()
                loc_d[l4_tb] += np.add.reduceat(loc_p, l4_offs, axis=0)
                if ws["b_l4_dip"] is not None:
                    mx_l, my_l, mz_l, b_lx, b_ly, b_lz, b_ldf = ws["b_l4_dip"]
                    b_lx()
                    mx_l[l4_tb] = np.add.reduceat(loc_p, l4_offs, axis=0)
                    b_ly()
                    my_l[l4_tb] = np.add.reduceat(loc_p, l4_offs, axis=0)
                    b_lz()
                    mz_l[l4_tb] = np.add.reduceat(loc_p, l4_offs, axis=0)
                    b_ldf()
            if ws["b_l4_p2p"] is not None:
                ws["b_l4_p2p"]()
            list4_s += time.perf_counter() - t0

            # 6. L2L
            t0 = time.perf_counter()
            for valid_c, has_tgt, ch_out, b_l2l in ws["l2l_levels"]:
                b_l2l()
                loc_d[valid_c] += ch_out[has_tgt]
            l2l_s += time.perf_counter() - t0

            # 7. L2P
            t0 = time.perf_counter()
            if ws["b_l2p_pack"] is not None:
                ws["b_l2p_pack"]()
            if ws["b_l2p"] is not None:
                ws["b_l2p"]()
            _unpack_tiled_into_1d(pot[d], pot_t, plan)
            if tgt_lp.is_contiguous:
                pot[d] += pot_v
            else:
                assert tgt_lp.gather_idx is not None
                pot[d, tgt_lp.gather_idx] += pot_v
            if pg == 2 and grad is not None:
                _unpack_tiled_into_1d(grad[d, 0], gx_t, plan)
                _unpack_tiled_into_1d(grad[d, 1], gy_t, plan)
                _unpack_tiled_into_1d(grad[d, 2], gz_t, plan)
                if tgt_lp.is_contiguous:
                    grad[d, 0] += gx_v
                    grad[d, 1] += gy_v
                    grad[d, 2] += gz_v
                else:
                    assert tgt_lp.gather_idx is not None
                    grad[d, 0, tgt_lp.gather_idx] += gx_v
                    grad[d, 1, tgt_lp.gather_idx] += gy_v
                    grad[d, 2, tgt_lp.gather_idx] += gz_v
            l2p_s += time.perf_counter() - t0

        return (
            pot,
            grad,
            (p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s),
        )

    def _get_fmm3d_workspace(
        self,
        order: int,
        has_chg: int,
        has_dip: int,
        pg: int,
        l3_th: int,
        l4_th: int,
    ) -> dict[str, Any]:
        """Build or return cached pre-bound 3D FMM kernel workspace."""
        return _get_fmm3d_workspace_impl(
            self, order, has_chg, has_dip, pg, l3_th, l4_th
        )


def adaptive_fmm_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    charges: Any | None = None,
    dipoles: Any | None = None,
    kernel: AdaptiveKernelKind = "laplace",
    tol: float = 1.0e-6,
    kappa: float = 0.0,
    helmholtz_k: complex = 0.0,
    normalization: KernelNormalization = "green",
    pg: int = 1,
    config: AdaptiveTreeConfig | None = None,
    layout: PointsLayout = "auto",
    dtype: Any | None = None,
) -> AdaptiveFMMResult:
    """One-shot compiled adaptive 2D/3D FMM evaluation.

    Convenience wrapper constructing :class:`AdaptiveNativeFMM` and calling
    :meth:`AdaptiveNativeFMM.evaluate`.
    """
    fmm = AdaptiveNativeFMM(
        sources,
        targets,
        kernel=kernel,
        tol=tol,
        kappa=kappa,
        helmholtz_k=helmholtz_k,
        normalization=normalization,
        config=config,
        layout=layout,
        dtype=dtype,
    )
    return fmm.evaluate(charges=charges, dipoles=dipoles, pg=pg)
