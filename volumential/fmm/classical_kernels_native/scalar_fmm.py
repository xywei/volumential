# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Pillar 1: AdaptiveClassicalFMM (2D/3D Laplace, Yukawa, Helmholtz, pg=1..3)."""

from __future__ import annotations

import math
import time
from typing import Any, Literal

import numpy as np

from volumential.fmm._classical_kernels._lir_special import (
    BESSEL_K_TABLE,
    HANKEL_S2_TABLE,
    HANKEL_WS_TABLE,
)
from volumential.fmm.adaptive_native_fmm import (
    AdaptiveBackendMode,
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
    _unpack_scalar_out,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _EMPTY_I64,
    _f64,
    _f64_1d,
    _get_classical_aot_lib,
    _run_direct_cplx_tile,
    _run_direct_real_tile,
    _run_list1_pairs_np,
)
from volumential.fmm.classical_kernels_native.types import (
    ClassicalScalarFMMResult,
    _compose_timing,
    _kernel_scale_classical,
    _select_order_classical,
    _unpermute_opt,
)
from volumential.kernels.greens import (
    direct_scalar_eval_numpy as _direct_scalar_numpy,
)


class AdaptiveClassicalFMM:
    """Reusable compiled adaptive 2D/3D scalar FMM with ``pg = 1, 2, 3``.

    Supports 2D/3D Laplace, Yukawa, and low/mid-:math:`k` Helmholtz (real and
    complex wavenumbers with :math:`\\operatorname{Im} k \\ge 0`), charges,
    dipoles, ``nd >= 1`` multi-density batches, and full symmetric Hessian.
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
            raise ValueError(f"unknown kernel={kernel!r}; expected 'laplace', 'yukawa', or 'helmholtz'")
        if kernel == "yukawa" and (not math.isfinite(float(kappa)) or float(kappa) <= 0.0):
            raise ValueError(f"kernel='yukawa' requires kappa > 0, got {kappa!r}")
        if kernel == "helmholtz":
            k_c = complex(helmholtz_k)
            if abs(k_c) == 0.0 or k_c.imag < 0.0:
                raise ValueError(f"kernel='helmholtz' requires non-zero k with Im(k) >= 0, got {helmholtz_k!r}")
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
            leaf_sz = cfg.max_leaf_size if cfg.max_leaf_size is not None else _default_max_leaf_size(dim, kernel, self.tol)
            tgt_arr = None if targets is None else _normalize_points(targets, dim=dim, layout=layout, name="targets")[0]
            self.tree = build_adaptive_tree(
                src_arr, tgt_arr, max_leaf_size=leaf_sz, max_level=cfg.max_level,
                max_memory_bytes=cfg.max_memory_bytes, backend=self.backend, layout="dxN",
            )

        self.scale: complex = _kernel_scale_classical(self.dim, kernel, normalization)
        self._cone_plans_3d: list[_Level3DConePlan] | None = (
            cone_plans_3d if cone_plans_3d is not None else (_build_3d_cone_plans(self.tree) if (self.dim == 3 and self.backend == "c") else None)
        )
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
        """Evaluate potential (``pg=1``), gradient (``pg=2``), and Hessian (``pg=3``)."""
        if pg not in (1, 2, 3):
            raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
        t0, tree = time.perf_counter(), self.tree
        q_in, d_in, nd, squeezed = _normalize_densities(self.dim, tree.n_src, charges, dipoles, is_complex=(self.kernel == "helmholtz"))
        h_lv2 = tree.root_extent / 4.0
        kh_max = abs(self.helmholtz_k) * h_lv2 if self.kernel == "helmholtz" else (self.kappa * h_lv2 if self.kernel == "yukawa" else 0.0)
        order = _select_order_classical(self.dim, self.kernel, self.tol, kh_max=kh_max, has_dipoles=d_in is not None, pg=pg)
        if _extra_order > 0:
            order = min(68 if self.dim == 2 else (37 if self.kernel == "helmholtz" else 35), order + int(_extra_order))

        if _pre_permuted:
            q_soa = None if q_in is None else np.ascontiguousarray(q_in)
            d_soa = None if d_in is None else np.ascontiguousarray(d_in)
        else:
            q_soa = None if q_in is None else np.ascontiguousarray(q_in[:, tree.src_perm])
            d_soa = None if d_in is None else np.ascontiguousarray(d_in[:, :, tree.src_perm])

        if self.backend == "numpy":
            pot_soa, grad_soa, hess_soa, st = self._evaluate_numpy(q_soa, d_soa, nd=nd, order=order, pg=pg, skip_list1=skip_list1)
        else:
            pot_soa, grad_soa, hess_soa, st = self._evaluate_c(q_soa, d_soa, nd=nd, order=order, pg=pg, list3_p2p_threshold=list3_p2p_threshold, list4_p2p_threshold=list4_p2p_threshold, skip_list1=skip_list1)

        if _pre_permuted:
            pot_out, grad_out, hess_out = pot_soa, grad_soa, hess_soa
        else:
            pot_out = _unpermute_opt(pot_soa, tree.tgt_inv_perm, squeezed)
            assert pot_out is not None
            grad_out = _unpermute_opt(grad_soa, tree.tgt_inv_perm, squeezed)
            hess_out = _unpermute_opt(hess_soa, tree.tgt_inv_perm, squeezed)

        return ClassicalScalarFMMResult(
            pot=pot_out, grad=grad_out, hess=hess_out,
            timing=_compose_timing(tree, self.backend, st[7], time.perf_counter() - t0, stages=st[:7], order=order),
        )

    def _evaluate_numpy(
        self, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *, nd: int, order: int, pg: int, skip_list1: bool
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[float, ...]]:
        """Execute near-field and far-field stages in pure NumPy/SciPy."""
        tree, is_cplx = self.tree, self.kernel == "helmholtz"
        dt = np.complex128 if is_cplx else np.float64
        pot = np.zeros((nd, tree.n_tgt), dtype=dt)
        grad = np.zeros((nd, self.dim, tree.n_tgt), dtype=dt) if pg >= 2 else None
        hess = np.zeros((nd, 3 if self.dim == 2 else 6, tree.n_tgt), dtype=dt) if pg == 3 else None

        near_s = 0.0
        if not skip_list1:
            tn0 = time.perf_counter()

            def _accum_pair(t0: int, t1: int, s0: int, s1: int) -> None:
                pb, gb, hb = _direct_scalar_numpy(
                    self.dim, tree.src_soa[:, s0:s1], tree.tgt_soa[:, t0:t1],
                    None if q_soa is None else q_soa[:, s0:s1], None if d_soa is None else d_soa[:, :, s0:s1],
                    kernel=self.kernel, kappa=self.kappa, helmholtz_k=self.helmholtz_k, scale=self.scale, pg=pg,
                )
                pot[:, t0:t1] += pb
                if grad is not None and gb is not None:
                    grad[:, :, t0:t1] += gb
                if hess is not None and hb is not None:
                    hess[:, :, t0:t1] += hb

            _run_list1_pairs_np(tree, _accum_pair)
            near_s = time.perf_counter() - tn0

        if self.dim == 2 and self.kernel == "laplace":
            tm = _eval_lap2d_far_np(tree, q_soa, d_soa, order=order, scale=float(self.scale.real), pg=pg, pot=pot, grad=grad, hess=hess)
        elif self.dim == 2:
            tm = _eval_bessel2d_far_np(tree, q_soa, d_soa, is_helm=is_cplx, order=order, k_val=self.helmholtz_k if is_cplx else complex(self.kappa, 0.0), scale=self.scale, pg=pg, pot=pot, grad=grad, hess=hess)
        else:
            tm = _eval_fmm3d_far_np(tree, q_soa, d_soa, kernel=self.kernel, order=order, tol=self.tol, kappa=self.kappa, helmholtz_k=self.helmholtz_k, scale=float(self.scale.real), pg=pg, pot=pot, grad=grad, hess=hess)
        return pot, grad, hess, (tm["p2m_s"], tm["m2m_s"], tm["m2l_s"], tm["list3_s"], tm["list4_s"], tm["l2l_s"], tm["l2p_s"], near_s)

    def _evaluate_c(
        self, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *, nd: int, order: int, pg: int,
        list3_p2p_threshold: int | None, list4_p2p_threshold: int | None, skip_list1: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[float, ...]]:
        """Execute all stages via verified Loopty AOT / Native-C kernels."""
        return _evaluate_c_impl(self, q_soa, d_soa, nd=nd, order=order, pg=pg, list3_p2p_threshold=list3_p2p_threshold, list4_p2p_threshold=list4_p2p_threshold, skip_list1=skip_list1)


def classical_fmm_eval(
    sources: Any, *, targets: Any | None = None, charges: Any | None = None, dipoles: Any | None = None,
    kernel: AdaptiveKernelKind = "laplace", tol: float = 1.0e-6, kappa: float = 0.0, helmholtz_k: complex = 0.0,
    normalization: KernelNormalization = "green", pg: int = 1, config: AdaptiveTreeConfig | None = None, layout: PointsLayout = "auto",
) -> ClassicalScalarFMMResult:
    """One-shot convenience wrapper around :class:`AdaptiveClassicalFMM`."""
    return AdaptiveClassicalFMM(sources, targets, kernel=kernel, tol=tol, kappa=kappa, helmholtz_k=helmholtz_k, normalization=normalization, config=config, layout=layout).evaluate(charges=charges, dipoles=dipoles, pg=pg)


def classical_direct_eval(
    sources: Any, *, targets: Any | None = None, charges: Any | None = None, dipoles: Any | None = None,
    kernel: AdaptiveKernelKind = "laplace", kappa: float = 0.0, helmholtz_k: complex = 0.0,
    normalization: KernelNormalization = "green", pg: int = 1, backend: AdaptiveBackendMode = "auto", layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Evaluate exact direct pairwise summation for ``pg in {1, 2, 3}``."""
    if pg not in (1, 2, 3):
        raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
    src_arr, dim = _normalize_points(sources, layout=layout, name="sources")
    tgt_arr = src_arr if targets is None else _normalize_points(targets, dim=dim, layout=layout, name="targets")[0]
    is_cplx = kernel == "helmholtz"
    q_in, d_in, nd, squeezed = _normalize_densities(dim, int(src_arr.shape[1]), charges, dipoles, is_complex=is_cplx)
    scale = _kernel_scale_classical(dim, kernel, normalization)
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])

    if _resolve_backend(backend) == "numpy":
        pot, grad, hess = _direct_scalar_numpy(dim, src_arr, tgt_arr, q_in, d_in, kernel=kernel, kappa=float(kappa), helmholtz_k=complex(helmholtz_k), scale=scale, pg=pg)
    else:
        aot_lib = _get_classical_aot_lib()
        if dim == 2 and kernel != "laplace":
            has_chg, has_dip = (1 if q_in is not None else 0), (1 if d_in is not None else 0)
            out_r = np.zeros((nd, 6, n_tgt))
            out_i = np.zeros((nd, 6, n_tgt)) if is_cplx else np.empty(0)
            if n_src > 0 and n_tgt > 0:
                sx, sy, tx, ty = _f64(src_arr[0]), _f64(src_arr[1]), _f64(tgt_arr[0]), _f64(tgt_arr[1])
                e7 = (_EMPTY_I64,) * 7
                if is_cplx:
                    k_c = complex(helmholtz_k)
                    aot_lib.classical_p2p_2d_helm_f64(1, nd, has_chg, has_dip, pg, float(k_c.real), float(k_c.imag), float(scale.real), float(scale.imag), n_tgt, n_src, n_tgt, *e7, tx, ty, sx, sy, _f64_1d(None if q_in is None else np.real(q_in)), _f64_1d(None if q_in is None else np.imag(q_in)), _f64_1d(None if d_in is None else np.real(d_in)), _f64_1d(None if d_in is None else np.imag(d_in)), HANKEL_S2_TABLE, HANKEL_WS_TABLE, out_r.ravel(), out_i.ravel())
                else:
                    aot_lib.classical_p2p_2d_yuk_f64(1, nd, has_chg, has_dip, pg, float(kappa), float(scale.real), n_tgt, n_src, n_tgt, *e7, tx, ty, sx, sy, _f64_1d(q_in), _f64_1d(d_in), BESSEL_K_TABLE, out_r.ravel())
            pot, grad, hess = _unpack_scalar_out(out_r, out_i, 2, pg, is_cplx)
        elif is_cplx:
            k_c = complex(helmholtz_k)
            er = ([] if q_in is None else [(0, np.real(q_in))]) + ([] if d_in is None else [(1 + a, np.real(d_in[:, a, :])) for a in range(3)])
            ei = ([] if q_in is None else [(0, np.imag(q_in))]) + ([] if d_in is None else [(1 + a, np.imag(d_in[:, a, :])) for a in range(3)])
            fr, fi = _run_direct_cplx_tile(aot_lib.classical_direct_3d_helm_all_pg3_f64, 3, src_arr, tgt_arr, nd, 4, 10, er, ei, float(k_c.real), float(k_c.imag), float(scale.real))
            pot, grad, hess = _unpack_scalar_out(fr, fi, 3, pg, True)
        else:
            entries = ([] if q_in is None else [(0, q_in)]) + ([] if d_in is None else [(1 + a, d_in[:, a, :]) for a in range(dim)])
            if dim == 2:
                flat = _run_direct_real_tile(aot_lib.classical_direct_2d_lap_pg3_f64, 2, src_arr, tgt_arr, nd, 3, 6, entries, float(scale.real))
            elif kernel == "yukawa":
                flat = _run_direct_real_tile(aot_lib.classical_direct_3d_yuk_all_pg3_f64, 3, src_arr, tgt_arr, nd, 4, 10, entries, float(kappa), float(scale.real))
            else:
                flat = _run_direct_real_tile(aot_lib.classical_direct_3d_lap_all_pg3_f64, 3, src_arr, tgt_arr, nd, 4, 10, entries, float(scale.real))
            pot, grad, hess = _unpack_scalar_out(flat, flat, dim, pg, False)
    if squeezed:
        pot, grad, hess = pot[0], (None if grad is None else grad[0]), (None if hess is None else hess[0])
    return pot, grad, hess
