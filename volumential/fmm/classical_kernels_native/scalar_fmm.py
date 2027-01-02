# SPDX-License-Identifier: MIT
"""Pillar 1: AdaptiveClassicalFMM (2D/3D Laplace, Yukawa, Helmholtz, pg=1..3)."""

from __future__ import annotations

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
from volumential.fmm.adaptive_native_fmm._numpy_eval import (
    _eval_adaptive_fmm_numpy,
)
from volumential.fmm.adaptive_native_fmm.types import _validate_kernel_params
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
    _scalar_entries,
)
from volumential.fmm.classical_kernels_native.types import (
    ClassicalScalarFMMResult,
    _compose_timing,
    _kernel_scale_classical,
    _norm_src_tgt,
    _select_order_classical,
    _squeeze_tuple,
    _unpermute_opt,
)
from volumential.kernels.greens import (
    direct_scalar_eval_numpy as _direct_scalar_numpy,
)


def _direct_eval_c_core(
    dim: int, src_arr: np.ndarray, tgt_arr: np.ndarray,
    q_in: np.ndarray | None, d_in: np.ndarray | None, *, nd: int,
    kernel: AdaptiveKernelKind, kappa: float, helmholtz_k: complex,
    scale: complex, pg: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Shared Loopty AOT direct evaluator for 2D/3D scalar kernels."""
    aot_lib, is_cplx = _get_classical_aot_lib(), (kernel == "helmholtz")
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    if dim == 2 and kernel != "laplace":
        has_chg, has_dip = int(q_in is not None), int(d_in is not None)
        out_r = np.zeros((nd, 6, n_tgt))
        out_i = np.zeros((nd, 6, n_tgt)) if is_cplx else np.empty(0)
        if n_src > 0 and n_tgt > 0:
            sx, sy = _f64(src_arr[0]), _f64(src_arr[1])
            tx, ty = _f64(tgt_arr[0]), _f64(tgt_arr[1])
            e7 = (_EMPTY_I64,) * 7
            if is_cplx:
                k_c = complex(helmholtz_k)
                aot_lib.classical_p2p_2d_helm_f64(
                    1, nd, has_chg, has_dip, pg, float(k_c.real), float(k_c.imag),
                    float(scale.real), float(scale.imag), n_tgt, n_src, n_tgt, *e7,
                    tx, ty, sx, sy,
                    _f64_1d(None if q_in is None else np.real(q_in)),
                    _f64_1d(None if q_in is None else np.imag(q_in)),
                    _f64_1d(None if d_in is None else np.real(d_in)),
                    _f64_1d(None if d_in is None else np.imag(d_in)),
                    HANKEL_S2_TABLE, HANKEL_WS_TABLE, out_r.ravel(), out_i.ravel(),
                )
            else:
                aot_lib.classical_p2p_2d_yuk_f64(
                    1, nd, has_chg, has_dip, pg, float(kappa), float(scale.real),
                    n_tgt, n_src, n_tgt, *e7, tx, ty, sx, sy, _f64_1d(q_in),
                    _f64_1d(d_in), BESSEL_K_TABLE, out_r.ravel(),
                )
        return _unpack_scalar_out(out_r, out_i, 2, pg, is_cplx)
    if is_cplx:
        k_c = complex(helmholtz_k)
        qr = None if q_in is None else np.real(q_in)
        qi = None if q_in is None else np.imag(q_in)
        dr = None if d_in is None else np.real(d_in)
        di = None if d_in is None else np.imag(d_in)
        fr, fi = _run_direct_cplx_tile(
            aot_lib.classical_direct_3d_helm_all_pg3_f64, 3, src_arr, tgt_arr,
            nd, 4, 10, _scalar_entries(qr, dr, 3), _scalar_entries(qi, di, 3),
            float(k_c.real), float(k_c.imag), float(scale.real),
        )
        return _unpack_scalar_out(fr, fi, 3, pg, True)
    entries = _scalar_entries(q_in, d_in, dim)
    if dim == 2:
        flat = _run_direct_real_tile(
            aot_lib.classical_direct_2d_lap_pg3_f64, 2, src_arr, tgt_arr,
            nd, 3, 6, entries, float(scale.real),
        )
    elif kernel == "yukawa":
        flat = _run_direct_real_tile(
            aot_lib.classical_direct_3d_yuk_all_pg3_f64, 3, src_arr, tgt_arr,
            nd, 4, 10, entries, float(kappa), float(scale.real),
        )
    else:
        flat = _run_direct_real_tile(
            aot_lib.classical_direct_3d_lap_all_pg3_f64, 3, src_arr, tgt_arr,
            nd, 4, 10, entries, float(scale.real),
        )
    return _unpack_scalar_out(flat, flat, dim, pg, False)


class AdaptiveClassicalFMM:
    """Reusable compiled adaptive 2D/3D scalar FMM with ``pg = 1, 2, 3``."""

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
        kap_f, k_c = _validate_kernel_params(kernel, kappa, helmholtz_k)
        self.kernel: AdaptiveKernelKind = kernel
        self.tol: float = float(tol)
        self.kappa: float = kap_f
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
                src_arr, tgt_arr, max_leaf_size=leaf_sz, max_level=cfg.max_level,
                max_memory_bytes=cfg.max_memory_bytes, backend=self.backend,
                layout="dxN",
            )

        self.scale: complex = _kernel_scale_classical(
            self.dim, kernel, normalization
        )
        self._cone_plans_3d: list[_Level3DConePlan] | None = (
            cone_plans_3d
            if cone_plans_3d is not None
            else (
                _build_3d_cone_plans(self.tree)
                if (self.dim == 3 and self.backend == "c")
                else None
            )
        )
        self._fmm3d_far_ws_cache: dict[Any, dict[str, Any]] = {}

    def _get_fmm3d_far_workspace(self, order: int, nd: int) -> dict[str, Any]:
        """Build or return cached batched multi-``nd`` 3D far workspace."""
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
        """Evaluate potential (``pg=1``), gradient (``pg=2``), Hessian (``pg=3``)."""
        if pg not in (1, 2, 3):
            raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
        t0, tree = time.perf_counter(), self.tree
        q_in, d_in, nd, squeezed = _normalize_densities(
            self.dim, tree.n_src, charges, dipoles,
            is_complex=(self.kernel == "helmholtz"),
        )
        h_lv2 = tree.root_extent / 4.0
        kh_max = (
            abs(self.helmholtz_k) * h_lv2
            if self.kernel == "helmholtz"
            else (self.kappa * h_lv2 if self.kernel == "yukawa" else 0.0)
        )
        order = _select_order_classical(
            self.dim, self.kernel, self.tol, kh_max=kh_max,
            has_dipoles=d_in is not None, pg=pg,
        )
        if _extra_order > 0:
            cap_p = (
                68 if self.dim == 2 else (37 if self.kernel == "helmholtz" else 35)
            )
            order = min(cap_p, order + int(_extra_order))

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
            pot_soa, grad_soa, hess_soa, tm = _eval_adaptive_fmm_numpy(
                tree, q_soa, d_soa, kernel=self.kernel, order=order, tol=self.tol,
                kappa=self.kappa, helmholtz_k=self.helmholtz_k, scale=self.scale,
                pg=pg, skip_list1=skip_list1, return_hess=True,
            )
            st = (
                tm["p2m_s"], tm["m2m_s"], tm["m2l_s"], tm["list3_s"],
                tm["list4_s"], tm["l2l_s"], tm["l2p_s"], tm["near_list1_s"],
            )
        else:
            pot_soa, grad_soa, hess_soa, st = _evaluate_c_impl(
                self, q_soa, d_soa, nd=nd, order=order, pg=pg,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold, skip_list1=skip_list1,
            )

        if _pre_permuted:
            pot_out, grad_out, hess_out = pot_soa, grad_soa, hess_soa
        else:
            pot_out = _unpermute_opt(pot_soa, tree.tgt_inv_perm, squeezed)
            assert pot_out is not None
            grad_out = _unpermute_opt(grad_soa, tree.tgt_inv_perm, squeezed)
            hess_out = _unpermute_opt(hess_soa, tree.tgt_inv_perm, squeezed)

        return ClassicalScalarFMMResult(
            pot=pot_out, grad=grad_out, hess=hess_out,
            timing=_compose_timing(
                tree, self.backend, st[7], time.perf_counter() - t0,
                stages=st[:7], order=order,
            ),
        )


def classical_fmm_eval(
    sources: Any, *, targets: Any | None = None, charges: Any | None = None,
    dipoles: Any | None = None, kernel: AdaptiveKernelKind = "laplace",
    tol: float = 1.0e-6, kappa: float = 0.0, helmholtz_k: complex = 0.0,
    normalization: KernelNormalization = "green", pg: int = 1,
    config: AdaptiveTreeConfig | None = None, layout: PointsLayout = "auto",
) -> ClassicalScalarFMMResult:
    """One-shot convenience wrapper around :class:`AdaptiveClassicalFMM`."""
    return AdaptiveClassicalFMM(
        sources, targets, kernel=kernel, tol=tol, kappa=kappa,
        helmholtz_k=helmholtz_k, normalization=normalization, config=config,
        layout=layout,
    ).evaluate(charges=charges, dipoles=dipoles, pg=pg)


def classical_direct_eval(
    sources: Any, *, targets: Any | None = None, charges: Any | None = None,
    dipoles: Any | None = None, kernel: AdaptiveKernelKind = "laplace",
    kappa: float = 0.0, helmholtz_k: complex = 0.0,
    normalization: KernelNormalization = "green", pg: int = 1,
    backend: AdaptiveBackendMode = "auto", layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Evaluate exact direct pairwise summation for ``pg in {1, 2, 3}``."""
    if pg not in (1, 2, 3):
        raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
    src_arr, tgt_arr, dim = _norm_src_tgt(sources, targets, dim=None, layout=layout)
    is_cplx = kernel == "helmholtz"
    q_in, d_in, nd, squeezed = _normalize_densities(
        dim, int(src_arr.shape[1]), charges, dipoles, is_complex=is_cplx
    )
    scale = _kernel_scale_classical(dim, kernel, normalization)
    if _resolve_backend(backend) == "numpy":
        pot, grad, hess = _direct_scalar_numpy(
            dim, src_arr, tgt_arr, q_in, d_in, kernel=kernel, kappa=float(kappa),
            helmholtz_k=complex(helmholtz_k), scale=scale, pg=pg,
        )
    else:
        pot, grad, hess = _direct_eval_c_core(
            dim, src_arr, tgt_arr, q_in, d_in, nd=nd, kernel=kernel,
            kappa=float(kappa), helmholtz_k=complex(helmholtz_k),
            scale=scale, pg=pg,
        )
    return _squeeze_tuple((pot, grad, hess), squeezed)
