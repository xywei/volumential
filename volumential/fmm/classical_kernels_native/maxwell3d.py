# SPDX-License-Identifier: MIT
"""Pillar 3: 3D time-harmonic Maxwell FMM (emfmm3d parity + physical E, H)."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np

from volumential.fmm.adaptive_native_fmm import (
    AdaptiveBackendMode,
    AdaptiveTree,
    AdaptiveTreeConfig,
    KernelNormalization,
    PointsLayout,
    _resolve_backend,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _get_classical_aot_lib,
    _get_list1_tile_plan,
    _run_direct_cplx_tile,
    _run_list1_cplx_tile,
)
from volumential.fmm.classical_kernels_native.scalar_fmm import (
    AdaptiveClassicalFMM,
)
from volumential.fmm.classical_kernels_native.types import (
    _INV_4PI,
    ClassicalScalarFMMResult,
    MaxwellFMMResult,
    _check_nd_consistency,
    _compose_timing,
    _norm_scalar_field,
    _norm_src_tgt,
    _norm_vec_field,
    _squeeze_tuple,
    _unpermute_opt,
)
from volumential.kernels.greens import direct_scalar_eval_numpy


_CURL_PERM = (
    (0, 1, 2, 1), (0, 2, 1, -1), (1, 0, 2, -1),
    (1, 2, 0, 1), (2, 0, 1, 1), (2, 1, 0, -1),
)


def _norm_maxwell_fields(
    n_src: int, e_current: Any | None, h_current: Any | None,
    e_charge: Any | None, h_charge: Any | None, perm: np.ndarray | None = None,
) -> tuple[
    np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None,
    int, bool,
]:
    """Validate and optionally permute Maxwell currents and charges."""
    normed = [
        _norm_vec_field(e_current, 3, n_src, is_complex=True, name="e_current"),
        _norm_vec_field(h_current, 3, n_src, is_complex=True, name="h_current"),
        _norm_scalar_field(e_charge, n_src, is_complex=True, name="e_charge"),
        _norm_scalar_field(h_charge, n_src, is_complex=True, name="h_charge"),
    ]
    nd, squeezed = _check_nd_consistency(normed)
    vals = [
        None if a is None else (
            np.ascontiguousarray(a[..., perm]) if perm is not None else a
        )
        for a, _, _ in normed
    ]
    return vals[0], vals[1], vals[2], vals[3], nd, squeezed


def _unpack_maxwell_c(
    fr: np.ndarray, fi: np.ndarray, want_e: bool, want_h: bool, want_div: bool
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Unpack complex ``(E, H/curlE, divE)`` from 7-channel ``(fr, fi)``."""
    c = lambda s: np.ascontiguousarray(fr[:, s, :] + 1j * fi[:, s, :])  # noqa: E731
    return (
        c(slice(0, 3)) if want_e else None,
        c(slice(3, 6)) if want_h else None,
        c(6) if want_div else None,
    )


def _maxwell_pack_scalar(
    mode: int, nd: int, n_src: int, j_soa: np.ndarray | None,
    m_soa: np.ndarray | None, qe_soa: np.ndarray | None,
    qm_soa: np.ndarray | None, k_c: complex, *,
    want_e: bool, want_h: bool, want_div: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, int, int]:
    """Pack Maxwell currents/charges into scalar Helmholtz/Laplace densities."""
    is_static, cdt = abs(k_c) == 0.0, np.complex128
    off_h = (3 if want_e else 0) if mode == 0 else 3
    n_comp = (off_h + (3 if want_h else 0)) if mode == 0 else (4 if want_div else 3)
    q_p = np.zeros((nd, n_comp, n_src), cdt)
    d_p = np.zeros((nd, n_comp, 3, n_src), cdt)
    has_q = has_d = False
    if mode == 0:
        for active, off, cur, chg, curl_src, csgn in (
            (want_e, 0, j_soa, qe_soa, m_soa, 1.0),
            (want_h, off_h, m_soa, qm_soa, j_soa, -1.0),
        ):
            if not active:
                continue
            if cur is not None and not is_static:
                q_p[:, off : off + 3, :] += (1j * k_c) * cur
                has_q = True
            if chg is not None:
                for a in range(3):
                    d_p[:, off + a, a, :] += chg
                has_d = True
            if curl_src is not None:
                for c0, d0, s0, sg in _CURL_PERM:
                    d_p[:, off + c0, d0, :] += (csgn * sg) * curl_src[:, s0, :]
                has_d = True
    else:
        if j_soa is not None:
            q_p[:, 0:3, :] += j_soa
            has_q = True
            if want_div:
                d_p[:, 3, :, :] -= j_soa
                has_d = True
        if qe_soa is not None:
            for a in range(3):
                d_p[:, a, a, :] -= qe_soa
            has_d = True
            if want_div and not is_static:
                q_p[:, 3, :] -= (k_c * k_c) * qe_soa
                has_q = True
        if m_soa is not None:
            for c0, d0, s0, sg in _CURL_PERM:
                d_p[:, c0, d0, :] -= sg * m_soa[:, s0, :]
            has_d = True
    return (
        q_p.reshape(n_comp * nd, n_src) if has_q else None,
        d_p.reshape(n_comp * nd, 3, n_src) if has_d else None,
        n_comp, off_h,
    )


def _unpack_maxwell_scalar(
    mode: int, pot_f: np.ndarray, grad_f: np.ndarray | None, off_h: int,
    want_e: bool, want_h: bool, want_div: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Reconstruct ``(E, H/curlE, divE)`` from packed scalar outputs."""
    e_out = np.ascontiguousarray(pot_f[:, 0:3, :]) if want_e else None
    if mode == 0:
        return (
            e_out,
            np.ascontiguousarray(pot_f[:, off_h : off_h + 3, :])
            if want_h else None,
            None,
        )
    div_out = np.ascontiguousarray(pot_f[:, 3, :]) if want_div else None
    curl_out = (
        np.stack((
            grad_f[:, 2, 1, :] - grad_f[:, 1, 2, :],
            grad_f[:, 0, 2, :] - grad_f[:, 2, 0, :],
            grad_f[:, 1, 0, :] - grad_f[:, 0, 1, :],
        ), axis=1)
        if (want_h and grad_f is not None) else None
    )
    return e_out, curl_out, div_out


def _direct_maxwell3d_numpy(
    mode: int, src: np.ndarray, tgt: np.ndarray, j_cur: np.ndarray | None,
    m_cur: np.ndarray | None, q_e: np.ndarray | None, q_m: np.ndarray | None, *,
    helmholtz_k: complex, scale: float, want_e: bool, want_h_or_curl: bool,
    want_div: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Exact pure-NumPy 3D Maxwell via scalar Helmholtz/Laplace decomposition."""
    n_src, n_tgt, k_c = int(src.shape[1]), int(tgt.shape[1]), complex(helmholtz_k)
    nd = next(a.shape[0] for a in (j_cur, m_cur, q_e, q_m) if a is not None)
    q_f, d_f, n_comp, off_h = _maxwell_pack_scalar(
        mode, nd, n_src, j_cur, m_cur, q_e, q_m, k_c,
        want_e=want_e, want_h=want_h_or_curl, want_div=want_div,
    )
    pg = 2 if (mode == 1 and want_h_or_curl) else 1
    if q_f is None and d_f is None:
        pot_f = np.zeros((nd, n_comp, n_tgt), np.complex128)
        grad_f = (
            np.zeros((nd, n_comp, 3, n_tgt), np.complex128) if pg == 2 else None
        )
    elif abs(k_c) == 0.0:
        cat = lambda a: None if a is None else np.concatenate(  # noqa: E731
            [np.real(a), np.imag(a)]
        )
        pr, gr, _ = direct_scalar_eval_numpy(
            3, src, tgt, cat(q_f), cat(d_f), kernel="laplace", kappa=0.0,
            helmholtz_k=0.0, scale=scale, pg=pg, chunk=256,
        )
        m_n = n_comp * nd
        pot_f = (pr[:m_n] + 1j * pr[m_n:]).reshape(nd, n_comp, n_tgt)
        grad_f = (
            None if gr is None
            else (gr[:m_n] + 1j * gr[m_n:]).reshape(nd, n_comp, 3, n_tgt)
        )
    else:
        pc, gc, _ = direct_scalar_eval_numpy(
            3, src, tgt, q_f, d_f, kernel="helmholtz", kappa=0.0,
            helmholtz_k=k_c, scale=scale, pg=pg, chunk=256,
        )
        pot_f = pc.reshape(nd, n_comp, n_tgt)
        grad_f = None if gc is None else gc.reshape(nd, n_comp, 3, n_tgt)
    return _unpack_maxwell_scalar(
        mode, pot_f, grad_f, off_h, want_e, want_h_or_curl, want_div
    )


def _maxwell_entries(
    j_a: np.ndarray | None, m_a: np.ndarray | None,
    qe_a: np.ndarray | None, qm_a: np.ndarray | None,
) -> tuple[list[tuple[int, np.ndarray]], list[tuple[int, np.ndarray]]]:
    """Pack Maxwell source densities into ``(er_list, ei_list)`` for P2P."""
    pairs = [
        (b + a, v[:, a, :])
        for b, v in ((0, j_a), (3, m_a)) if v is not None for a in range(3)
    ] + [(s, sc) for s, sc in ((6, qe_a), (7, qm_a)) if sc is not None]
    return [(s, np.real(a)) for s, a in pairs], [(s, np.imag(a)) for s, a in pairs]


def _run_maxwell_direct_c(
    mode: int, src_arr: np.ndarray, tgt_arr: np.ndarray, nd: int,
    j_in: np.ndarray | None, m_in: np.ndarray | None, qe_in: np.ndarray | None,
    qm_in: np.ndarray | None, k_c: complex, scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run direct Maxwell AOT kernel (``mode=0`` or ``1``) returning ``(fr, fi)``."""
    aot = _get_classical_aot_lib()
    fn = (
        aot.classical_direct_maxwell3d_m0_f64 if mode == 0
        else aot.classical_direct_maxwell3d_m1_f64
    )
    return _run_direct_cplx_tile(
        fn, 3, src_arr, tgt_arr, nd, 8, 7,
        *_maxwell_entries(j_in, m_in, qe_in, qm_in),
        float(k_c.real), float(k_c.imag), scale,
    )


class AdaptiveMaxwell3DFMM:
    """Compiled 3D Maxwell FMM (``emfmm3d`` parity + physical ``(E, H)``)."""

    def __init__(
        self, sources: Any, targets: Any | None = None, *,
        helmholtz_k: complex = 1.0, tol: float = 1.0e-6,
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None, layout: PointsLayout = "auto",
        precision_budget: Any | None = None,
    ) -> None:
        k_c = complex(helmholtz_k)
        if k_c.imag < 0.0:
            raise ValueError(
                f"helmholtz_k must satisfy Im(k) >= 0, got {helmholtz_k!r}"
            )
        self.helmholtz_k, self.is_static = k_c, abs(k_c) == 0.0
        self.normalization = normalization
        self.scale: float = _INV_4PI if normalization == "green" else 1.0
        self._scalar_fmm = AdaptiveClassicalFMM(
            sources, targets, kernel="laplace" if self.is_static else "helmholtz",
            tol=tol, helmholtz_k=0.0 if self.is_static else k_c,
            normalization=normalization, config=config, layout=layout,
            precision_budget=precision_budget,
        )
        if self._scalar_fmm.dim != 3:
            raise ValueError(
                "AdaptiveMaxwell3DFMM requires 3D points, "
                f"got dim={self._scalar_fmm.dim}"
            )
        self.tree: AdaptiveTree = self._scalar_fmm.tree
        self.tol: float = self._scalar_fmm.tol
        self.backend: Literal["c", "numpy"] = self._scalar_fmm.backend

    def _eval_scalar_cplx_far(
        self, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *, pg: int,
        list3_p2p_threshold: int | None, list4_p2p_threshold: int | None,
        skip_list1: bool = True,
    ) -> ClassicalScalarFMMResult:
        """Run complex scalar far-field (real/imag split for static k=0)."""
        kw: dict[str, Any] = {
            "pg": pg, "list3_p2p_threshold": list3_p2p_threshold,
            "list4_p2p_threshold": list4_p2p_threshold,
            "skip_list1": skip_list1, "_pre_permuted": True,
        }
        if not self.is_static:
            return self._scalar_fmm.evaluate(charges=q_soa, dipoles=d_soa, **kw)
        nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
        cat = lambda a: None if a is None else np.ascontiguousarray(  # noqa: E731
            np.concatenate([np.real(a), np.imag(a)])
        )
        res_r = self._scalar_fmm.evaluate(
            charges=cat(q_soa), dipoles=cat(d_soa), **kw
        )
        return ClassicalScalarFMMResult(
            res_r.pot[:nd] + 1j * res_r.pot[nd:],
            None if res_r.grad is None else res_r.grad[:nd] + 1j * res_r.grad[nd:],
            None if res_r.hess is None else res_r.hess[:nd] + 1j * res_r.hess[nd:],
            res_r.timing,
        )

    def _eval_core(
        self, mode: int, e_current: Any | None, h_current: Any | None,
        e_charge: Any | None, h_charge: Any | None, *, want_e: bool, want_h: bool,
        want_div: bool, list3_p2p_threshold: int | None,
        list4_p2p_threshold: int | None,
    ) -> MaxwellFMMResult:
        """Shared evaluation core for physical ``(E, H)`` and ``emfmm3d``."""
        t0, tree, use_c = time.perf_counter(), self.tree, (self.backend == "c")
        j_s, m_s, qe_s, qm_s, nd, squeezed = _norm_maxwell_fields(
            tree.n_src, e_current, h_current, e_charge, h_charge, perm=tree.src_perm
        )
        if (
            mode == 0 and use_c and _get_list1_tile_plan(tree).is_all_to_all
            and not self.is_static
        ):
            tn0 = time.perf_counter()
            fr, fi = _run_maxwell_direct_c(
                0, tree.src_soa, tree.tgt_soa, nd, j_s, m_s, qe_s, qm_s,
                self.helmholtz_k, self.scale,
            )
            e_s, h_s, _ = _unpack_maxwell_c(fr, fi, want_e, want_h, False)
            return MaxwellFMMResult(
                _unpermute_opt(e_s, tree.tgt_inv_perm, squeezed),
                _unpermute_opt(h_s, tree.tgt_inv_perm, squeezed), None, None,
                _compose_timing(
                    tree, self.backend, time.perf_counter() - tn0,
                    time.perf_counter() - t0,
                ),
            )
        q_f, d_f, n_comp, off_h = _maxwell_pack_scalar(
            mode, nd, tree.n_src, j_s, m_s, qe_s, qm_s, self.helmholtz_k,
            want_e=want_e, want_h=want_h, want_div=want_div,
        )
        pg = 2 if (mode == 1 and want_h) else 1
        if q_f is not None or d_f is not None:
            far_res = self._eval_scalar_cplx_far(
                q_f, d_f, pg=pg, list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold, skip_list1=use_c,
            )
            pot_f, lt = far_res.pot.reshape(nd, n_comp, tree.n_tgt), far_res.timing
            grad_f = (
                None if far_res.grad is None
                else far_res.grad.reshape(nd, n_comp, 3, tree.n_tgt)
            )
        else:
            pot_f = np.zeros((nd, n_comp, tree.n_tgt), np.complex128)
            grad_f, lt = None, None
        e_soa, h_or_c, div_soa = _unpack_maxwell_scalar(
            mode, pot_f, grad_f, off_h, want_e, want_h, want_div
        )
        near_s = 0.0
        if use_c:
            tn0 = time.perf_counter()
            er, ei = _maxwell_entries(j_s, m_s, qe_s, qm_s)
            kr_f, ki_f = float(self.helmholtz_k.real), float(self.helmholtz_k.imag)
            res = _run_list1_cplx_tile(
                _get_list1_tile_plan(tree), "list1_maxwell3d", nd, 8, 7, er, ei,
                spec_kw={"mode": mode, "is_static": False, "is_real_k": ki_f == 0.0},
                call_kw={"kr": kr_f, "ki": ki_f, "scale": self.scale},
            )
            if res is not None:
                fr, fi = res
                if e_soa is not None:
                    e_soa += fr[:, 0:3, :] + 1j * fi[:, 0:3, :]
                if h_or_c is not None:
                    h_or_c += fr[:, 3:6, :] + 1j * fi[:, 3:6, :]
                if div_soa is not None:
                    div_soa += fr[:, 6, :] + 1j * fi[:, 6, :]
            near_s = time.perf_counter() - tn0
        return MaxwellFMMResult(
            _unpermute_opt(e_soa, tree.tgt_inv_perm, squeezed),
            _unpermute_opt(h_or_c, tree.tgt_inv_perm, squeezed)
            if mode == 0 else None,
            _unpermute_opt(h_or_c, tree.tgt_inv_perm, squeezed)
            if mode == 1 else None,
            _unpermute_opt(div_soa, tree.tgt_inv_perm, squeezed),
            _compose_timing(
                tree, self.backend, near_s, time.perf_counter() - t0, far=lt
            ),
        )

    def evaluate(
        self, e_current: Any | None = None, h_current: Any | None = None,
        e_charge: Any | None = None, h_charge: Any | None = None, *,
        compute_e: bool = True, compute_h: bool = True,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> MaxwellFMMResult:
        """Evaluate physical electromagnetic fields ``(E, H)``."""
        if not compute_e and not compute_h:
            raise ValueError("at least one of compute_e or compute_h must be True")
        return self._eval_core(
            0, e_current, h_current, e_charge, h_charge, want_e=compute_e,
            want_h=compute_h, want_div=False,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
        )

    def evaluate_em3d(
        self, h_current: Any | None = None, e_current: Any | None = None,
        e_charge: Any | None = None, *, compute_e: bool = True,
        compute_curl_e: bool = True, compute_div_e: bool = True,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> MaxwellFMMResult:
        """Evaluate FMM3D ``emfmm3d`` parity fields ``(E, curl E, div E)``."""
        if not (compute_e or compute_curl_e or compute_div_e):
            raise ValueError("at least one output flag must be True")
        return self._eval_core(
            1, e_current, h_current, e_charge, None, want_e=compute_e,
            want_h=compute_curl_e, want_div=compute_div_e,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
        )


def _maxwell3d_direct_common(
    mode: int, sources: Any, targets: Any | None, e_current: Any | None,
    h_current: Any | None, e_charge: Any | None, h_charge: Any | None,
    helmholtz_k: complex, normalization: KernelNormalization, want_e: bool,
    want_h: bool, want_div: bool, backend: AdaptiveBackendMode, layout: PointsLayout,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Shared direct pairwise 3D Maxwell driver for physical & ``emfmm3d``."""
    src_arr, tgt_arr, _ = _norm_src_tgt(sources, targets, dim=3, layout=layout)
    j_in, m_in, qe_in, qm_in, nd, squeezed = _norm_maxwell_fields(
        int(src_arr.shape[1]), e_current, h_current, e_charge, h_charge
    )
    sc, k_c = (_INV_4PI if normalization == "green" else 1.0), complex(helmholtz_k)
    if _resolve_backend(backend) == "numpy":
        out = _direct_maxwell3d_numpy(
            mode, src_arr, tgt_arr, j_in, m_in, qe_in, qm_in, helmholtz_k=k_c,
            scale=sc, want_e=want_e, want_h_or_curl=want_h, want_div=want_div,
        )
    else:
        fr, fi = _run_maxwell_direct_c(
            mode, src_arr, tgt_arr, nd, j_in, m_in, qe_in, qm_in, k_c, sc
        )
        out = _unpack_maxwell_c(fr, fi, want_e, want_h, want_div)
    return _squeeze_tuple(out, squeezed)


def maxwell3d_direct_eval(
    sources: Any, *, targets: Any | None = None, e_current: Any | None = None,
    h_current: Any | None = None, e_charge: Any | None = None,
    h_charge: Any | None = None, helmholtz_k: complex = 1.0,
    normalization: KernelNormalization = "green", compute_e: bool = True,
    compute_h: bool = True, backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Direct pairwise 3D Maxwell physical ``(E, H)`` evaluation."""
    e_out, h_out, _ = _maxwell3d_direct_common(
        0, sources, targets, e_current, h_current, e_charge, h_charge,
        helmholtz_k, normalization, compute_e, compute_h, False, backend, layout,
    )
    return e_out, h_out


def em3d_direct_eval(
    sources: Any, *, targets: Any | None = None, h_current: Any | None = None,
    e_current: Any | None = None, e_charge: Any | None = None,
    helmholtz_k: complex = 1.0, normalization: KernelNormalization = "green",
    compute_e: bool = True, compute_curl_e: bool = True,
    compute_div_e: bool = True, backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise FMM3D ``emfmm3d`` parity ``(E, curl E, div E)``."""
    return _maxwell3d_direct_common(
        1, sources, targets, e_current, h_current, e_charge, None, helmholtz_k,
        normalization, compute_e, compute_curl_e, compute_div_e, backend, layout,
    )
