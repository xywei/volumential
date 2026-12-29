# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Pillar 1: AdaptiveClassicalFMM (2D/3D Laplace, Yukawa, Helmholtz, pg=1..3)."""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np

from volumential.fmm.adaptive_native_fmm import (
    AdaptiveBackendMode,
    AdaptiveFMMTiming,
    AdaptiveKernelKind,
    AdaptiveTree,
    AdaptiveTreeConfig,
    KernelNormalization,
    PointsLayout,
    _build_3d_cone_plans,
    _default_max_leaf_size,
    _Level3DConePlan,
    _normalize_densities,
    _normalize_points,
    _peak_rss_mb,
    _resolve_backend,
    build_adaptive_tree,
)
from volumential.fmm.classical_kernels_native._numpy_eval_2d import (
    _eval_bessel2d_far_np,
    _eval_lap2d_far_np,
)
from volumential.fmm.classical_kernels_native._numpy_eval_3d import (
    _eval_fmm3d_far_np,
)
from volumential.fmm.classical_kernels_native._scalar_native import (
    _evaluate_c_impl,
    _get_fmm3d_far_workspace_impl,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _P2P_W,
    _f64,
    _get_classical_aot_lib,
    _pad_targets_w4,
)
from volumential.fmm.classical_kernels_native.types import (
    ClassicalScalarFMMResult,
    _kernel_scale_classical,
    _select_order_classical,
)
from volumential.kernels.greens import (
    direct_scalar_eval_numpy as _direct_scalar_numpy,
)


class AdaptiveClassicalFMM:
    """Reusable compiled C99+OpenMP adaptive 2D/3D scalar FMM with ``pg = 1, 2, 3``.

    Supports 2D and 3D Laplace, Yukawa, and low/mid-:math:`k` Helmholtz (real
    and complex wavenumbers with :math:`\\operatorname{Im} k \\ge 0`), charges,
    dipoles, charges + dipoles, ``nd >= 1`` multi-density batches, separate
    ``sources != targets``, and full symmetric Hessian evaluation (``pg = 3``)
    without polar/z-axis singularities.

    Parameters
    ----------
    sources:
        Source coordinates of shape ``(dim, N_s)`` or ``(N_s, dim)``.
    targets:
        Optional target coordinates of shape ``(dim, N_t)`` or ``(N_t, dim)``.
        When ``None``, targets coincide with *sources* (excluding self-terms).
    kernel:
        ``'laplace'``, ``'yukawa'``, or ``'helmholtz'``.
    tol:
        Target relative tolerance in ``(0, 0.1]``.
    kappa:
        Positive screening parameter for ``kernel='yukawa'``.
    helmholtz_k:
        Non-zero real or complex wavenumber (:math:`\\operatorname{Im} k \\ge 0`)
        for ``kernel='helmholtz'``.
    normalization:
        ``'green'`` or ``'raw'``.
    config:
        Optional :class:`~volumential.tree.adaptive.AdaptiveTreeConfig`.
    layout:
        Coordinate layout selector (``'auto'``, ``'dxN'``, or ``'Nxd'``).
    tree:
        Optional prebuilt :class:`~volumential.tree.adaptive.AdaptiveTree` to share across composite FMMs.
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
        tree: AdaptiveTree | None = None,
        cone_plans_3d: list[_Level3DConePlan] | None = None,
    ) -> None:
        cfg = AdaptiveTreeConfig() if config is None else config
        if kernel not in ("laplace", "yukawa", "helmholtz"):
            raise ValueError(
                f"unknown kernel={kernel!r}; expected 'laplace', 'yukawa', or 'helmholtz'"
            )
        if kernel == "yukawa" and (
            not math.isfinite(float(kappa)) or float(kappa) <= 0.0
        ):
            raise ValueError(f"kernel='yukawa' requires kappa > 0, got {kappa!r}")
        if kernel == "helmholtz":
            k_c = complex(helmholtz_k)
            if abs(k_c) == 0.0 or k_c.imag < 0.0:
                raise ValueError(
                    f"kernel='helmholtz' requires non-zero k with Im(k) >= 0, got {helmholtz_k!r}"
                )
        else:
            k_c = 0.0 + 0.0j

        self.kernel: AdaptiveKernelKind = kernel
        self.tol: float = float(tol)
        self.kappa: float = float(kappa) if kernel == "yukawa" else 0.0
        self.helmholtz_k: complex = k_c
        self.normalization: KernelNormalization = normalization
        self.config: AdaptiveTreeConfig = cfg
        self.backend: Literal["c", "numpy"] = _resolve_backend(cfg.backend)

        if tree is not None:
            self.tree: AdaptiveTree = tree
            self.dim: int = tree.dim
        else:
            src_arr, dim = _normalize_points(sources, layout=layout, name="sources")
            self.dim = dim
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
            self.tree = build_adaptive_tree(
                src_arr,
                tgt_arr,
                max_leaf_size=leaf_sz,
                max_level=cfg.max_level,
                max_memory_bytes=cfg.max_memory_bytes,
                backend=self.backend,
                layout="dxN",
            )

        self.scale: complex = _kernel_scale_classical(
            self.dim, kernel, normalization
        )
        if cone_plans_3d is not None:
            self._cone_plans_3d: list[_Level3DConePlan] | None = cone_plans_3d
        elif self.dim == 3 and self.backend == "c":
            self._cone_plans_3d = _build_3d_cone_plans(self.tree)
        else:
            self._cone_plans_3d = None
        self._fmm3d_far_ws_cache: dict[Any, dict[str, Any]] = {}

    def _get_fmm3d_far_workspace(self, order: int, nd: int) -> dict[str, Any]:
        """Build or return cached batched multi-``nd`` 3D real FMM far-field workspace."""
        return _get_fmm3d_far_workspace_impl(self, order, nd)

    def evaluate(
        self,
        charges: Any | None = None,
        dipoles: Any | None = None,
        *,
        pg: int = 1,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
        skip_list1: bool = False,
        _pre_permuted: bool = False,
        _extra_order: int = 0,
    ) -> ClassicalScalarFMMResult:
        """Evaluate potential (``pg=1``), gradient (``pg=2``), and Hessian (``pg=3``).

        Parameters
        ----------
        charges:
            Optional charge strengths of shape ``(N_s,)`` or ``(nd, N_s)``.
        dipoles:
            Optional dipole vectors of shape ``(dim, N_s)`` or ``(nd, dim, N_s)``.
        pg:
            ``1`` for potential, ``2`` for potential + gradient, ``3`` for
            potential + gradient + symmetric Hessian.
        list3_p2p_threshold:
            Optional List-3 P2P threshold (``0`` forces pure M2P).
        list4_p2p_threshold:
            Optional List-4 P2P threshold (``0`` forces pure P2L).
        skip_list1:
            When ``True``, skips List-1 near-field P2P (used by composite
            Stokes/Maxwell/Biharmonic engines with fused C99 List-1 P2P).
        _pre_permuted:
            Internal flag indicating *charges* / *dipoles* are already in leaf
            SoA order and outputs should be returned in leaf SoA order.

        Returns
        -------
        ClassicalScalarFMMResult
            Evaluated fields and stage timings.
        """
        if pg not in (1, 2, 3):
            raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
        t_all0 = time.perf_counter()
        tree = self.tree
        is_cplx = self.kernel == "helmholtz"
        q_in, d_in, nd, squeezed = _normalize_densities(
            self.dim, tree.n_src, charges, dipoles, is_complex=is_cplx
        )

        h_lv2 = tree.root_extent / 4.0
        kh_max = (
            abs(self.helmholtz_k) * h_lv2
            if self.kernel == "helmholtz"
            else (self.kappa * h_lv2 if self.kernel == "yukawa" else 0.0)
        )
        order = _select_order_classical(
            self.dim,
            self.kernel,
            self.tol,
            kh_max=kh_max,
            has_dipoles=d_in is not None,
            pg=pg,
        )
        if _extra_order > 0:
            max_ord = (
                68 if self.dim == 2 else (37 if self.kernel == "helmholtz" else 35)
            )
            order = min(max_ord, order + int(_extra_order))

        if _pre_permuted:
            q_soa = None if q_in is None else np.ascontiguousarray(q_in)
            d_soa = None if d_in is None else np.ascontiguousarray(d_in)
        else:
            q_soa = (
                None
                if q_in is None
                else np.ascontiguousarray(q_in[:, tree.src_perm])
            )
            d_soa = (
                None
                if d_in is None
                else np.ascontiguousarray(d_in[:, :, tree.src_perm])
            )

        if self.backend == "numpy":
            pot_soa, grad_soa, hess_soa, st = self._evaluate_numpy(
                q_soa, d_soa, nd=nd, order=order, pg=pg, skip_list1=skip_list1
            )
        else:
            pot_soa, grad_soa, hess_soa, st = self._evaluate_c(
                q_soa,
                d_soa,
                nd=nd,
                order=order,
                pg=pg,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
                skip_list1=skip_list1,
            )
        p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s = st

        if _pre_permuted:
            pot_out, grad_out, hess_out = pot_soa, grad_soa, hess_soa
        else:
            pot_out = np.ascontiguousarray(pot_soa[:, tree.tgt_inv_perm])
            grad_out = (
                None
                if grad_soa is None
                else np.ascontiguousarray(grad_soa[:, :, tree.tgt_inv_perm])
            )
            hess_out = (
                None
                if hess_soa is None
                else np.ascontiguousarray(hess_soa[:, :, tree.tgt_inv_perm])
            )
            if squeezed:
                pot_out = pot_out[0]
                if grad_out is not None:
                    grad_out = grad_out[0]
                if hess_out is not None:
                    hess_out = hess_out[0]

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
        return ClassicalScalarFMMResult(
            pot=pot_out, grad=grad_out, hess=hess_out, timing=timing
        )

    def _evaluate_numpy(
        self,
        q_soa: np.ndarray | None,
        d_soa: np.ndarray | None,
        *,
        nd: int,
        order: int,
        pg: int,
        skip_list1: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[float, ...]]:
        """Execute near-field and far-field stages in pure NumPy/SciPy."""
        tree = self.tree
        is_cplx = self.kernel == "helmholtz"
        dt = np.complex128 if is_cplx else np.float64
        n_h = 3 if self.dim == 2 else 6
        pot = np.zeros((nd, tree.n_tgt), dtype=dt)
        grad = np.zeros((nd, self.dim, tree.n_tgt), dtype=dt) if pg >= 2 else None
        hess = np.zeros((nd, n_h, tree.n_tgt), dtype=dt) if pg == 3 else None

        near_s = 0.0
        if not skip_list1:
            tn0 = time.perf_counter()
            for b in tree.leaf_boxes:
                bi = int(b)
                t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
                if t1 <= t0:
                    continue
                for ki in range(
                    int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
                ):
                    sb = int(tree.list1_boxes[ki])
                    s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                    if s1 <= s0:
                        continue
                    pb, gb, hb = _direct_scalar_numpy(
                        self.dim,
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0:t1],
                        None if q_soa is None else q_soa[:, s0:s1],
                        None if d_soa is None else d_soa[:, :, s0:s1],
                        kernel=self.kernel,
                        kappa=self.kappa,
                        helmholtz_k=self.helmholtz_k,
                        scale=self.scale,
                        pg=pg,
                    )
                    pot[:, t0:t1] += pb
                    if grad is not None and gb is not None:
                        grad[:, :, t0:t1] += gb
                    if hess is not None and hb is not None:
                        hess[:, :, t0:t1] += hb
            near_s = time.perf_counter() - tn0

        if self.dim == 2 and self.kernel == "laplace":
            tmap = _eval_lap2d_far_np(
                tree,
                q_soa,
                d_soa,
                order=order,
                scale=float(self.scale.real),
                pg=pg,
                pot=pot,
                grad=grad,
                hess=hess,
            )
        elif self.dim == 2:
            k_val = self.helmholtz_k if is_cplx else complex(self.kappa, 0.0)
            tmap = _eval_bessel2d_far_np(
                tree,
                q_soa,
                d_soa,
                is_helm=is_cplx,
                order=order,
                k_val=k_val,
                scale=self.scale,
                pg=pg,
                pot=pot,
                grad=grad,
                hess=hess,
            )
        else:
            tmap = _eval_fmm3d_far_np(
                tree,
                q_soa,
                d_soa,
                kernel=self.kernel,
                order=order,
                tol=self.tol,
                kappa=self.kappa,
                helmholtz_k=self.helmholtz_k,
                scale=float(self.scale.real),
                pg=pg,
                pot=pot,
                grad=grad,
                hess=hess,
            )
        return (
            pot,
            grad,
            hess,
            (
                tmap["p2m_s"],
                tmap["m2m_s"],
                tmap["m2l_s"],
                tmap["list3_s"],
                tmap["list4_s"],
                tmap["l2l_s"],
                tmap["l2p_s"],
                near_s,
            ),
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
        skip_list1: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[float, ...]]:
        """Execute all stages via verified Loopty AOT / Native-C kernels."""
        return _evaluate_c_impl(self, q_soa, d_soa, nd=nd, order=order, pg=pg, list3_p2p_threshold=list3_p2p_threshold, list4_p2p_threshold=list4_p2p_threshold, skip_list1=skip_list1)


def classical_fmm_eval(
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
) -> ClassicalScalarFMMResult:
    """One-shot convenience wrapper around :class:`AdaptiveClassicalFMM`."""
    fmm = AdaptiveClassicalFMM(
        sources,
        targets,
        kernel=kernel,
        tol=tol,
        kappa=kappa,
        helmholtz_k=helmholtz_k,
        normalization=normalization,
        config=config,
        layout=layout,
    )
    return fmm.evaluate(charges=charges, dipoles=dipoles, pg=pg)


def classical_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    charges: Any | None = None,
    dipoles: Any | None = None,
    kernel: AdaptiveKernelKind = "laplace",
    kappa: float = 0.0,
    helmholtz_k: complex = 0.0,
    normalization: KernelNormalization = "green",
    pg: int = 1,
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Evaluate exact direct pairwise summation for ``pg in {1, 2, 3}``.

    Supports 2D & 3D Laplace, Yukawa, and Helmholtz (real and complex
    :math:`\\operatorname{Im} k \\ge 0`) via compiled C99+OpenMP or pure
    NumPy/SciPy.
    """
    if pg not in (1, 2, 3):
        raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
    src_arr, dim = _normalize_points(sources, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=dim, layout=layout, name="targets")[0]
    )
    is_cplx = kernel == "helmholtz"
    q_in, d_in, nd, squeezed = _normalize_densities(
        dim, int(src_arr.shape[1]), charges, dipoles, is_complex=is_cplx
    )
    scale = _kernel_scale_classical(dim, kernel, normalization)
    resolved = _resolve_backend(backend)
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])

    if resolved == "numpy":
        pot, grad, hess = _direct_scalar_numpy(
            dim,
            src_arr,
            tgt_arr,
            q_in,
            d_in,
            kernel=kernel,
            kappa=float(kappa),
            helmholtz_k=complex(helmholtz_k),
            scale=scale,
            pg=pg,
        )
    else:
        aot_lib = _get_classical_aot_lib()
        has_chg = 1 if q_in is not None else 0
        has_dip = 1 if d_in is not None else 0
        if dim == 2:
            sx = np.ascontiguousarray(src_arr[0], dtype=np.float64)
            sy = np.ascontiguousarray(src_arr[1], dtype=np.float64)
            tx = np.ascontiguousarray(tgt_arr[0], dtype=np.float64)
            ty = np.ascontiguousarray(tgt_arr[1], dtype=np.float64)
            if is_cplx:
                k_c = complex(helmholtz_k)
                qr = None if q_in is None else np.ascontiguousarray(np.real(q_in), dtype=np.float64)
                qi = None if q_in is None else np.ascontiguousarray(np.imag(q_in), dtype=np.float64)
                dr = None if d_in is None else np.ascontiguousarray(np.real(d_in), dtype=np.float64)
                di = None if d_in is None else np.ascontiguousarray(np.imag(d_in), dtype=np.float64)
                pr = np.zeros((nd, n_tgt), dtype=np.float64)
                pi = np.zeros((nd, n_tgt), dtype=np.float64)
                gr = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
                gi = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
                hr = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
                hi = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
                aot_lib.classical_ext_direct_2d_helm(
                    nd, has_chg, has_dip, pg,
                    float(k_c.real), float(k_c.imag),
                    float(scale.real), float(scale.imag),
                    n_src, n_tgt,
                    sx, sy, tx, ty,
                    _f64(qr), _f64(qi), _f64(dr), _f64(di),
                    pr, pi, _f64(gr), _f64(gi), _f64(hr), _f64(hi),
                )
                pot = pr + 1j * pi
                grad = None if pg == 1 else (gr + 1j * gi)  # type: ignore[operator]
                hess = None if pg < 3 else (hr + 1j * hi)  # type: ignore[operator]
            elif kernel == "laplace":
                pot = np.zeros((nd, n_tgt), dtype=np.float64)
                grad = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
                hess = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
                if n_src > 0 and n_tgt > 0:
                    (tx_t, ty_t), n_tt = _pad_targets_w4(tgt_arr, 2)
                    src_den = np.zeros((nd, 3, n_src), dtype=np.float64)
                    if q_in is not None:
                        src_den[:, 0, :] = q_in
                    if d_in is not None:
                        src_den[:, 1, :] = d_in[:, 0, :]
                        src_den[:, 2, :] = d_in[:, 1, :]
                    out_t = np.zeros((nd, 6, n_tt, _P2P_W), dtype=np.float64)
                    aot_lib.classical_direct_2d_lap_pg3_f64(
                        tx_t, ty_t, sx, sy, src_den, float(scale.real), out_t
                    )
                    flat = out_t.reshape(nd, 6, n_tt * _P2P_W)[:, :, :n_tgt]
                    pot[:] = flat[:, 0, :]
                    if grad is not None:
                        grad[:] = flat[:, 1:3, :]
                    if hess is not None:
                        hess[:] = flat[:, 3:6, :]
            else:
                pot = np.zeros((nd, n_tgt), dtype=np.float64)
                grad = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
                hess = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
                aot_lib.classical_ext_direct_2d_yukawa(
                    1, nd, has_chg, has_dip, pg, float(kappa), float(scale.real),
                    n_src, n_tgt, sx, sy, tx, ty,
                    _f64(q_in), _f64(d_in), pot, _f64(grad), _f64(hess),
                )
        else:
            sx = np.ascontiguousarray(src_arr[0], dtype=np.float64)
            sy = np.ascontiguousarray(src_arr[1], dtype=np.float64)
            sz = np.ascontiguousarray(src_arr[2], dtype=np.float64)
            if is_cplx:
                k_c = complex(helmholtz_k)
                pot = np.zeros((nd, n_tgt), dtype=np.complex128)
                grad = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if pg >= 2 else None
                hess = np.zeros((nd, 6, n_tgt), dtype=np.complex128) if pg == 3 else None
                if n_src > 0 and n_tgt > 0:
                    (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tgt_arr, 3)
                    den_r = np.zeros((nd, 4, n_src), dtype=np.float64)
                    den_i = np.zeros((nd, 4, n_src), dtype=np.float64)
                    if q_in is not None:
                        den_r[:, 0, :] = np.real(q_in)
                        den_i[:, 0, :] = np.imag(q_in)
                    if d_in is not None:
                        den_r[:, 1:4, :] = np.real(d_in)
                        den_i[:, 1:4, :] = np.imag(d_in)
                    out_r = np.zeros((nd, 10, n_tt, _P2P_W), dtype=np.float64)
                    out_i = np.zeros((nd, 10, n_tt, _P2P_W), dtype=np.float64)
                    aot_lib.classical_direct_3d_helm_all_pg3_f64(
                        tx_t, ty_t, tz_t, sx, sy, sz, den_r, den_i,
                        float(k_c.real), float(k_c.imag), float(scale.real),
                        out_r, out_i,
                    )
                    fr = out_r.reshape(nd, 10, n_tt * _P2P_W)[:, :, :n_tgt]
                    fi = out_i.reshape(nd, 10, n_tt * _P2P_W)[:, :, :n_tgt]
                    pot[:] = fr[:, 0, :] + 1j * fi[:, 0, :]
                    if grad is not None:
                        grad[:] = fr[:, 1:4, :] + 1j * fi[:, 1:4, :]
                    if hess is not None:
                        hess[:] = fr[:, 4:10, :] + 1j * fi[:, 4:10, :]
            else:
                pot = np.zeros((nd, n_tgt), dtype=np.float64)
                grad = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg >= 2 else None
                hess = np.zeros((nd, 6, n_tgt), dtype=np.float64) if pg == 3 else None
                if n_src > 0 and n_tgt > 0:
                    (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tgt_arr, 3)
                    src_den = np.zeros((nd, 4, n_src), dtype=np.float64)
                    if q_in is not None:
                        src_den[:, 0, :] = q_in
                    if d_in is not None:
                        src_den[:, 1:4, :] = d_in
                    out_t = np.zeros((nd, 10, n_tt, _P2P_W), dtype=np.float64)
                    fn = (
                        aot_lib.classical_direct_3d_yuk_all_pg3_f64
                        if kernel == "yukawa"
                        else aot_lib.classical_direct_3d_lap_all_pg3_f64
                    )
                    fn_kwargs: dict[str, Any] = {
                        "tx": tx_t,
                        "ty": ty_t,
                        "tz": tz_t,
                        "sx": sx,
                        "sy": sy,
                        "sz": sz,
                        "src_den": src_den,
                        "scale": float(scale.real),
                        "out": out_t,
                    }
                    if kernel == "yukawa":
                        fn_kwargs["kappa"] = float(kappa)
                    fn(**fn_kwargs)
                    flat = out_t.reshape(nd, 10, n_tt * _P2P_W)[:, :, :n_tgt]
                    pot[:] = flat[:, 0, :]
                    if grad is not None:
                        grad[:] = flat[:, 1:4, :]
                    if hess is not None:
                        hess[:] = flat[:, 4:10, :]
    if squeezed:
        pot = pot[0]
        if grad is not None:
            grad = grad[0]
        if hess is not None:
            hess = hess[0]
    return pot, grad, hess
