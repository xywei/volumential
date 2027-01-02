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
    _Level3DConePlan,
    _normalize_densities,
    _resolve_backend,
)
from volumential.fmm.adaptive_native_fmm._numpy_eval import (
    _eval_adaptive_fmm_numpy,
)
from volumential.fmm.adaptive_native_fmm.driver import (
    _init_scalar_tree_and_cones,
    _kh_max_lv2,
    _resolve_precision_tol,
)
from volumential.fmm.adaptive_native_fmm.types import _validate_kernel_params
from volumential.fmm.classical_kernels_native._scalar_native import (
    _evaluate_c_impl,
    _get_fmm3d_far_workspace_impl,
    _unpack_scalar_out,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _f64,
    _f64_1d,
    _get_classical_aot_lib,
    _get_classical_lir_stage,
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
        out_r = np.zeros((nd, 6, n_tgt))
        out_i = np.zeros((nd, 6, n_tgt)) if is_cplx else None
        if n_src > 0 and n_tgt > 0:
            k_c = complex(helmholtz_k)
            kr = float(k_c.real) if is_cplx else float(kappa)
            ki = float(k_c.imag) if is_cplx else 0.0
            opt_arrs = {
                "qr": None if q_in is None else _f64_1d(np.real(q_in)),
                "qi": (
                    None if (q_in is None or not is_cplx)
                    else _f64_1d(np.imag(q_in))
                ),
                "dr": None if d_in is None else _f64_1d(np.real(d_in)),
                "di": (
                    None if (d_in is None or not is_cplx)
                    else _f64_1d(np.imag(d_in))
                ),
                "out_i": None if out_i is None else out_i.ravel(),
            }
            fn = _get_classical_lir_stage(
                "p2p_2d_bessel",
                tgt_boxes=None, tgt_start=None, tgt_end=None,
                src_start=None, src_end=None, pair_offs=None, pair_src=None,
                **{k: (None if v is None else True) for k, v in opt_arrs.items()},
            )
            fn(
                is_helm=int(is_cplx), nd=nd, pg=pg, kr=kr, ki=ki,
                sc_r=float(scale.real), sc_i=float(scale.imag),
                n_work=n_tgt, n_src=n_src, n_tgt=n_tgt,
                tx=_f64(tgt_arr[0]), ty=_f64(tgt_arr[1]),
                sx=_f64(src_arr[0]), sy=_f64(src_arr[1]),
                k_tbl=BESSEL_K_TABLE, h_s2=HANKEL_S2_TABLE, h_ws=HANKEL_WS_TABLE,
                out_r=out_r.ravel(),
                **{k: v for k, v in opt_arrs.items() if v is not None},
            )
        return _unpack_scalar_out(out_r, out_i, 2, pg, is_cplx)
    if is_cplx:
        k_c = complex(helmholtz_k)
        fr, fi = _run_direct_cplx_tile(
            aot_lib.classical_direct_3d_helm_all_pg3_f64, 3, src_arr, tgt_arr,
            nd, 4, 10,
            _scalar_entries(
                None if q_in is None else np.real(q_in),
                None if d_in is None else np.real(d_in), 3,
            ),
            _scalar_entries(
                None if q_in is None else np.imag(q_in),
                None if d_in is None else np.imag(d_in), 3,
            ),
            float(k_c.real), float(k_c.imag), float(scale.real),
        )
        return _unpack_scalar_out(fr, fi, 3, pg, True)
    fn_args = (
        (aot_lib.classical_direct_2d_lap_pg3_f64, 3, 6, (float(scale.real),))
        if dim == 2
        else (
            (
                aot_lib.classical_direct_3d_yuk_all_pg3_f64, 4, 10,
                (float(kappa), float(scale.real)),
            )
            if kernel == "yukawa"
            else (
                aot_lib.classical_direct_3d_lap_all_pg3_f64, 4, 10,
                (float(scale.real),),
            )
        )
    )
    flat = _run_direct_real_tile(
        fn_args[0], dim, src_arr, tgt_arr, nd, fn_args[1], fn_args[2],
        _scalar_entries(q_in, d_in, dim), *fn_args[3],
    )
    return _unpack_scalar_out(flat, flat, dim, pg, False)


class AdaptiveClassicalFMM:
    """Reusable compiled adaptive 2D/3D scalar FMM with ``pg = 1, 2, 3``."""

    def __init__(
        self, sources: Any, targets: Any | None = None, *,
        kernel: AdaptiveKernelKind = "laplace", tol: float = 1.0e-6,
        kappa: float = 0.0, helmholtz_k: complex = 0.0,
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None, layout: PointsLayout = "auto",
        tree: AdaptiveTree | None = None,
        cone_plans_3d: list[_Level3DConePlan] | None = None,
        precision_budget: Any | None = None,
    ) -> None:
        cfg = AdaptiveTreeConfig() if config is None else config
        kap_f, k_c = _validate_kernel_params(kernel, kappa, helmholtz_k)
        self.kernel: AdaptiveKernelKind = kernel
        self.tol: float = float(_resolve_precision_tol(tol, precision_budget))
        self.kappa, self.helmholtz_k = kap_f, k_c
        self.normalization, self.config = normalization, cfg
        self.precision_budget = precision_budget
        self.backend: Literal["c", "numpy"] = _resolve_backend(cfg.backend)
        self.tree, self.dim, self._cone_plans_3d = _init_scalar_tree_and_cones(
            sources, targets, kernel=kernel, tol=self.tol, cfg=cfg,
            backend=self.backend, layout=layout, tree=tree,
            cone_plans_3d=cone_plans_3d,
        )
        self.scale: complex = _kernel_scale_classical(
            self.dim, kernel, normalization
        )
        self._fmm3d_far_ws_cache: dict[Any, dict[str, Any]] = {}

    def _get_fmm3d_far_workspace(self, order: int, nd: int) -> dict[str, Any]:
        """Build or return cached batched multi-``nd`` 3D far workspace."""
        return _get_fmm3d_far_workspace_impl(self, order, nd)

    def evaluate(
        self, charges: Any | None = None, dipoles: Any | None = None, *,
        pg: int = 1, list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None, skip_list1: bool = False,
        _pre_permuted: bool = False, _extra_order: int = 0,
    ) -> ClassicalScalarFMMResult:
        """Evaluate potential (``pg=1``), gradient (``pg=2``), Hessian (``pg=3``)."""
        if pg not in (1, 2, 3):
            raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
        t0, tree = time.perf_counter(), self.tree
        q_in, d_in, nd, squeezed = _normalize_densities(
            self.dim, tree.n_src, charges, dipoles,
            is_complex=(self.kernel == "helmholtz"),
        )
        order = _select_order_classical(
            self.dim, self.kernel, self.tol,
            kh_max=_kh_max_lv2(tree, self.kernel, self.kappa, self.helmholtz_k),
            has_dipoles=d_in is not None, pg=pg,
        )
        if _extra_order > 0:
            cap = 68 if self.dim == 2 else (37 if self.kernel == "helmholtz" else 35)
            order = min(cap, order + int(_extra_order))

        q_soa = (
            None if q_in is None else np.ascontiguousarray(
                q_in if _pre_permuted else q_in[:, tree.src_perm]
            )
        )
        d_soa = (
            None if d_in is None else np.ascontiguousarray(
                d_in if _pre_permuted else d_in[:, :, tree.src_perm]
            )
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
    precision_budget: Any | None = None,
) -> ClassicalScalarFMMResult:
    """One-shot convenience wrapper around :class:`AdaptiveClassicalFMM`."""
    return AdaptiveClassicalFMM(
        sources, targets, kernel=kernel, tol=tol, kappa=kappa,
        helmholtz_k=helmholtz_k, normalization=normalization, config=config,
        layout=layout, precision_budget=precision_budget,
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
    q_in, d_in, nd, squeezed = _normalize_densities(
        dim, int(src_arr.shape[1]), charges, dipoles,
        is_complex=(kernel == "helmholtz"),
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
