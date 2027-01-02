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
    _run_list1_pairs_np,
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


_CURL_PERM = (
    (0, 1, 2, 1), (0, 2, 1, -1), (1, 0, 2, -1),
    (1, 2, 0, 1), (2, 0, 1, 1), (2, 1, 0, -1),
)


def _direct_maxwell3d_numpy(
    mode: int, src: np.ndarray, tgt: np.ndarray, j_cur: np.ndarray | None,
    m_cur: np.ndarray | None, q_e: np.ndarray | None, q_m: np.ndarray | None, *,
    helmholtz_k: complex, scale: float, want_e: bool, want_h_or_curl: bool,
    want_div: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 3D Maxwell direct evaluation (physical & em3d)."""
    n_tgt = int(tgt.shape[1])
    nd = next(a.shape[0] for a in (j_cur, m_cur, q_e, q_m) if a is not None)
    cdt = np.complex128
    e_out = np.zeros((nd, 3, n_tgt), dtype=cdt) if want_e else None
    h_out = np.zeros((nd, 3, n_tgt), dtype=cdt) if want_h_or_curl else None
    div_out = np.zeros((nd, n_tgt), dtype=cdt) if want_div else None
    k, is_static = complex(helmholtz_k), abs(helmholtz_k) == 0.0
    for i0 in range(0, n_tgt, 128):
        i1 = min(n_tgt, i0 + 128)
        rx, ry, rz = (tgt[a, i0:i1, None] - src[a, None, :] for a in range(3))
        r2 = rx * rx + ry * ry + rz * rz
        mask = r2 > 0.0
        r = np.sqrt(np.where(mask, r2, 1.0))
        ir = np.where(mask, 1.0 / r, 0.0)
        ir2 = ir * ir
        ir3, ir5 = ir2 * ir, ir2 * ir2 * ir
        if is_static:
            a0 = (scale * ir).astype(cdt)
            a1 = (-scale * ir3).astype(cdt)
            a2 = (3.0 * scale * ir5).astype(cdt)
        else:
            w = -1j * k * r
            em = np.where(mask, scale * np.exp(1j * k * r), 0.0 + 0.0j)
            a0, a1 = em * ir, -(1.0 + w) * em * ir3
            a2 = (3.0 + 3.0 * w + w * w) * em * ir5

        def _cross_a1(
            v: np.ndarray, a1m: np.ndarray = a1, x: np.ndarray = rx,
            y: np.ndarray = ry, z: np.ndarray = rz,
        ) -> np.ndarray:
            return np.stack((
                v[:, 2, :] @ (a1m * y).T - v[:, 1, :] @ (a1m * z).T,
                v[:, 0, :] @ (a1m * z).T - v[:, 2, :] @ (a1m * x).T,
                v[:, 1, :] @ (a1m * x).T - v[:, 0, :] @ (a1m * y).T,
            ), axis=1)

        if mode == 0:
            if j_cur is not None:
                if e_out is not None and not is_static:
                    e_out[:, :, i0:i1] += (1j * k) * np.einsum(
                        "ts,dks->dkt", a0, j_cur
                    )
                if h_out is not None:
                    h_out[:, :, i0:i1] += _cross_a1(j_cur)
            if m_cur is not None:
                if e_out is not None:
                    e_out[:, :, i0:i1] -= _cross_a1(m_cur)
                if h_out is not None and not is_static:
                    h_out[:, :, i0:i1] += (1j * k) * np.einsum(
                        "ts,dks->dkt", a0, m_cur
                    )
            for q_arr, dst in ((q_e, e_out), (q_m, h_out)):
                if q_arr is not None and dst is not None:
                    for a, ra in enumerate((rx, ry, rz)):
                        dst[:, a, i0:i1] -= q_arr @ (a1 * ra).T
        else:
            if j_cur is not None:
                if e_out is not None:
                    e_out[:, :, i0:i1] += np.einsum("ts,dks->dkt", a0, j_cur)
                if h_out is not None:
                    h_out[:, :, i0:i1] += _cross_a1(j_cur)
                if div_out is not None:
                    div_out[:, i0:i1] += sum(
                        j_cur[:, a, :] @ (a1 * ra).T
                        for a, ra in enumerate((rx, ry, rz))
                    )
            if m_cur is not None:
                if e_out is not None:
                    e_out[:, :, i0:i1] += _cross_a1(m_cur)
                if h_out is not None:
                    h_out[:, :, i0:i1] += np.einsum(
                        "ts,dks->dkt", a1 + (k * k) * a0, m_cur
                    )
                    for d in range(nd):
                        a2rm = a2 * (
                            rx * m_cur[d, 0, None, :]
                            + ry * m_cur[d, 1, None, :]
                            + rz * m_cur[d, 2, None, :]
                        )
                        for a, ra in enumerate((rx, ry, rz)):
                            h_out[d, a, i0:i1] += np.sum(a2rm * ra, axis=1)
            if q_e is not None:
                if e_out is not None:
                    for a, ra in enumerate((rx, ry, rz)):
                        e_out[:, a, i0:i1] += q_e @ (a1 * ra).T
                if div_out is not None and not is_static:
                    div_out[:, i0:i1] -= (k * k) * (q_e @ a0.T)
    return e_out, h_out, div_out


def _maxwell_entries(
    j_a: np.ndarray | None, m_a: np.ndarray | None,
    qe_a: np.ndarray | None, qm_a: np.ndarray | None,
) -> tuple[list[tuple[int, np.ndarray]], list[tuple[int, np.ndarray]]]:
    """Pack Maxwell source densities into ``(er_list, ei_list)`` for P2P."""
    pairs = [
        (b + a, v[:, a, :])
        for b, v in ((0, j_a), (3, m_a))
        if v is not None
        for a in range(3)
    ] + [(s, sc) for s, sc in ((6, qe_a), (7, qm_a)) if sc is not None]
    return [(s, np.real(a)) for s, a in pairs], [(s, np.imag(a)) for s, a in pairs]


def _run_maxwell_direct_c(
    mode: int, src_arr: np.ndarray, tgt_arr: np.ndarray, nd: int,
    j_in: np.ndarray | None, m_in: np.ndarray | None, qe_in: np.ndarray | None,
    qm_in: np.ndarray | None, k_c: complex, scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run direct Maxwell AOT kernel (``mode=0`` or ``1``) returning ``(fr, fi)``."""
    aot_lib = _get_classical_aot_lib()
    fn = (
        aot_lib.classical_direct_maxwell3d_m0_f64
        if mode == 0
        else aot_lib.classical_direct_maxwell3d_m1_f64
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
    ) -> None:
        k_c = complex(helmholtz_k)
        if k_c.imag < 0.0:
            raise ValueError(
                f"helmholtz_k must satisfy Im(k) >= 0, got {helmholtz_k!r}"
            )
        self.helmholtz_k = k_c
        self.is_static = abs(k_c) == 0.0
        self.normalization = normalization
        self.scale: float = _INV_4PI if normalization == "green" else 1.0
        self._scalar_fmm = AdaptiveClassicalFMM(
            sources, targets, kernel="laplace" if self.is_static else "helmholtz",
            tol=tol, helmholtz_k=0.0 if self.is_static else k_c,
            normalization=normalization, config=config, layout=layout,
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
    ) -> ClassicalScalarFMMResult:
        """Run complex scalar far-field (real/imag split for static k=0)."""
        kw: dict[str, Any] = {
            "pg": pg, "list3_p2p_threshold": list3_p2p_threshold,
            "list4_p2p_threshold": list4_p2p_threshold,
            "skip_list1": True, "_pre_permuted": True,
        }
        if not self.is_static:
            return self._scalar_fmm.evaluate(charges=q_soa, dipoles=d_soa, **kw)
        nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
        res_r = self._scalar_fmm.evaluate(
            charges=(
                None
                if q_soa is None
                else np.ascontiguousarray(
                    np.concatenate([np.real(q_soa), np.imag(q_soa)], axis=0)
                )
            ),
            dipoles=(
                None
                if d_soa is None
                else np.ascontiguousarray(
                    np.concatenate([np.real(d_soa), np.imag(d_soa)], axis=0)
                )
            ),
            **kw,
        )
        return ClassicalScalarFMMResult(
            res_r.pot[:nd] + 1j * res_r.pot[nd:],
            None if res_r.grad is None else res_r.grad[:nd] + 1j * res_r.grad[nd:],
            None if res_r.hess is None else res_r.hess[:nd] + 1j * res_r.hess[nd:],
            res_r.timing,
        )

    def _run_list1(
        self, mode: int, nd: int, j_soa: np.ndarray | None,
        m_soa: np.ndarray | None, qe_soa: np.ndarray | None,
        qm_soa: np.ndarray | None, e_soa: np.ndarray | None,
        h_or_c_soa: np.ndarray | None, div_soa: np.ndarray | None,
    ) -> float:
        """Accumulate Maxwell List-1 near-field P2P and return elapsed seconds."""
        tn0, tree = time.perf_counter(), self.tree
        if self.backend == "c":
            er, ei = _maxwell_entries(j_soa, m_soa, qe_soa, qm_soa)
            kr_f, ki_f = float(self.helmholtz_k.real), float(self.helmholtz_k.imag)
            res = _run_list1_cplx_tile(
                _get_list1_tile_plan(tree), "list1_maxwell3d", nd, 8, 7, er, ei,
                spec_kw={
                    "mode": mode, "is_static": False, "is_real_k": ki_f == 0.0,
                },
                call_kw={"kr": kr_f, "ki": ki_f, "scale": self.scale},
            )
            if res is not None:
                fr, fi = res
                if e_soa is not None:
                    e_soa += fr[:, 0:3, :] + 1j * fi[:, 0:3, :]
                if h_or_c_soa is not None:
                    h_or_c_soa += fr[:, 3:6, :] + 1j * fi[:, 3:6, :]
                if div_soa is not None:
                    div_soa += fr[:, 6, :] + 1j * fi[:, 6, :]
        else:
            def _accum(t0_b: int, t1_b: int, s0: int, s1: int) -> None:
                eb, hb, db = _direct_maxwell3d_numpy(
                    mode, tree.src_soa[:, s0:s1], tree.tgt_soa[:, t0_b:t1_b],
                    None if j_soa is None else j_soa[:, :, s0:s1],
                    None if m_soa is None else m_soa[:, :, s0:s1],
                    None if qe_soa is None else qe_soa[:, s0:s1],
                    None if qm_soa is None else qm_soa[:, s0:s1],
                    helmholtz_k=self.helmholtz_k, scale=self.scale,
                    want_e=e_soa is not None, want_h_or_curl=h_or_c_soa is not None,
                    want_div=div_soa is not None,
                )
                if e_soa is not None and eb is not None:
                    e_soa[:, :, t0_b:t1_b] += eb
                if h_or_c_soa is not None and hb is not None:
                    h_or_c_soa[:, :, t0_b:t1_b] += hb
                if div_soa is not None and db is not None:
                    div_soa[:, t0_b:t1_b] += db

            _run_list1_pairs_np(tree, _accum)
        return time.perf_counter() - tn0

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
        t0, tree = time.perf_counter(), self.tree
        normed = [
            _norm_vec_field(
                e_current, 3, tree.n_src, is_complex=True, name="e_current"
            ),
            _norm_vec_field(
                h_current, 3, tree.n_src, is_complex=True, name="h_current"
            ),
            _norm_scalar_field(
                e_charge, tree.n_src, is_complex=True, name="e_charge"
            ),
            _norm_scalar_field(
                h_charge, tree.n_src, is_complex=True, name="h_charge"
            ),
        ]
        nd, squeezed = _check_nd_consistency(normed)
        j_soa, m_soa, qe_soa, qm_soa = [
            None if a is None else np.ascontiguousarray(a[..., tree.src_perm])
            for a, _, _ in normed
        ]

        if (
            self.backend == "c"
            and _get_list1_tile_plan(tree).is_all_to_all
            and not self.is_static
        ):
            tn0 = time.perf_counter()
            fr, fi = _run_maxwell_direct_c(
                0, tree.src_soa, tree.tgt_soa, nd, j_soa, m_soa, qe_soa, qm_soa,
                self.helmholtz_k, self.scale,
            )
            return MaxwellFMMResult(
                _unpermute_opt(
                    (fr[:, 0:3, :] + 1j * fi[:, 0:3, :]) if compute_e else None,
                    tree.tgt_inv_perm, squeezed,
                ),
                _unpermute_opt(
                    (fr[:, 3:6, :] + 1j * fi[:, 3:6, :]) if compute_h else None,
                    tree.tgt_inv_perm, squeezed,
                ),
                None, None,
                _compose_timing(
                    tree, self.backend, time.perf_counter() - tn0,
                    time.perf_counter() - t0,
                ),
            )

        n_comp = (3 if compute_e else 0) + (3 if compute_h else 0)
        off_h = 3 if compute_e else 0
        q_pack = np.zeros((nd, n_comp, tree.n_src), dtype=np.complex128)
        d_pack = np.zeros((nd, n_comp, 3, tree.n_src), dtype=np.complex128)
        has_q = has_d = False
        for active, off, cur, chg, curl_src, curl_sgn in (
            (compute_e, 0, j_soa, qe_soa, m_soa, 1.0),
            (compute_h, off_h, m_soa, qm_soa, j_soa, -1.0),
        ):
            if not active:
                continue
            if cur is not None and not self.is_static:
                q_pack[:, off : off + 3, :] += (1j * self.helmholtz_k) * cur
                has_q = True
            if chg is not None:
                for a in range(3):
                    d_pack[:, off + a, a, :] += chg
                has_d = True
            if curl_src is not None:
                for c0, d0, s0, sg in _CURL_PERM:
                    d_pack[:, off + c0, d0, :] += (
                        (curl_sgn * sg) * curl_src[:, s0, :]
                    )
                has_d = True

        if has_q or has_d:
            far_res = self._eval_scalar_cplx_far(
                q_pack.reshape(n_comp * nd, tree.n_src) if has_q else None,
                d_pack.reshape(n_comp * nd, 3, tree.n_src) if has_d else None,
                pg=1, list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
            )
            pot_far, lt = far_res.pot.reshape(nd, n_comp, tree.n_tgt), far_res.timing
        else:
            pot_far, lt = np.zeros((nd, n_comp, tree.n_tgt), np.complex128), None

        e_soa = np.ascontiguousarray(pot_far[:, 0:3, :]) if compute_e else None
        h_soa = (
            np.ascontiguousarray(pot_far[:, off_h : off_h + 3, :])
            if compute_h
            else None
        )
        near_s = self._run_list1(
            0, nd, j_soa, m_soa, qe_soa, qm_soa, e_soa, h_soa, None
        )
        return MaxwellFMMResult(
            _unpermute_opt(e_soa, tree.tgt_inv_perm, squeezed),
            _unpermute_opt(h_soa, tree.tgt_inv_perm, squeezed), None, None,
            _compose_timing(
                tree, self.backend, near_s, time.perf_counter() - t0, far=lt
            ),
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
        t0, tree = time.perf_counter(), self.tree
        normed = [
            _norm_vec_field(
                h_current, 3, tree.n_src, is_complex=True, name="h_current"
            ),
            _norm_vec_field(
                e_current, 3, tree.n_src, is_complex=True, name="e_current"
            ),
            _norm_scalar_field(
                e_charge, tree.n_src, is_complex=True, name="e_charge"
            ),
        ]
        nd, squeezed = _check_nd_consistency(normed)
        m_soa, j_soa, qe_soa = [
            None if a is None else np.ascontiguousarray(a[..., tree.src_perm])
            for a, _, _ in normed
        ]

        n_comp = 4 if compute_div_e else 3
        q_pack = np.zeros((nd, n_comp, tree.n_src), dtype=np.complex128)
        d_pack = np.zeros((nd, n_comp, 3, tree.n_src), dtype=np.complex128)
        has_q = has_d = False
        if j_soa is not None:
            q_pack[:, 0:3, :] += j_soa
            has_q = True
            if compute_div_e:
                d_pack[:, 3, :, :] -= j_soa
                has_d = True
        if qe_soa is not None:
            for a in range(3):
                d_pack[:, a, a, :] -= qe_soa
            has_d = True
            if compute_div_e and not self.is_static:
                q_pack[:, 3, :] -= (self.helmholtz_k * self.helmholtz_k) * qe_soa
                has_q = True
        if m_soa is not None:
            for c0, d0, s0, sg in _CURL_PERM:
                d_pack[:, c0, d0, :] -= sg * m_soa[:, s0, :]
            has_d = True

        far_res = self._eval_scalar_cplx_far(
            q_pack.reshape(n_comp * nd, tree.n_src) if has_q else None,
            d_pack.reshape(n_comp * nd, 3, tree.n_src) if has_d else None,
            pg=2 if compute_curl_e else 1, list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
        )
        pot_f = far_res.pot.reshape(nd, n_comp, tree.n_tgt)
        e_soa = np.ascontiguousarray(pot_f[:, 0:3, :]) if compute_e else None
        div_soa = np.ascontiguousarray(pot_f[:, 3, :]) if compute_div_e else None
        curl_soa = None
        if compute_curl_e:
            assert far_res.grad is not None
            gf = far_res.grad.reshape(nd, n_comp, 3, tree.n_tgt)
            curl_soa = np.stack((
                gf[:, 2, 1, :] - gf[:, 1, 2, :],
                gf[:, 0, 2, :] - gf[:, 2, 0, :],
                gf[:, 1, 0, :] - gf[:, 0, 1, :],
            ), axis=1)
        near_s = self._run_list1(
            1, nd, j_soa, m_soa, qe_soa, None, e_soa, curl_soa, div_soa
        )
        return MaxwellFMMResult(
            _unpermute_opt(e_soa, tree.tgt_inv_perm, squeezed), None,
            _unpermute_opt(curl_soa, tree.tgt_inv_perm, squeezed),
            _unpermute_opt(div_soa, tree.tgt_inv_perm, squeezed),
            _compose_timing(
                tree, self.backend, near_s, time.perf_counter() - t0,
                far=far_res.timing,
            ),
        )


def _maxwell3d_direct_common(
    mode: int, sources: Any, targets: Any | None, e_current: Any | None,
    h_current: Any | None, e_charge: Any | None, h_charge: Any | None,
    helmholtz_k: complex, normalization: KernelNormalization, want_e: bool,
    want_h: bool, want_div: bool, backend: AdaptiveBackendMode, layout: PointsLayout,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Shared direct pairwise 3D Maxwell driver for physical & ``emfmm3d``."""
    src_arr, tgt_arr, _ = _norm_src_tgt(sources, targets, dim=3, layout=layout)
    n_src = int(src_arr.shape[1])
    normed = [
        _norm_vec_field(e_current, 3, n_src, is_complex=True, name="e_current"),
        _norm_vec_field(h_current, 3, n_src, is_complex=True, name="h_current"),
        _norm_scalar_field(e_charge, n_src, is_complex=True, name="e_charge"),
        _norm_scalar_field(h_charge, n_src, is_complex=True, name="h_charge"),
    ]
    nd, squeezed = _check_nd_consistency(normed)
    j_in, m_in, qe_in, qm_in = (a for a, _, _ in normed)
    sc, k_c = (_INV_4PI if normalization == "green" else 1.0), complex(helmholtz_k)
    if _resolve_backend(backend) == "numpy":
        e_out, h_out, d_out = _direct_maxwell3d_numpy(
            mode, src_arr, tgt_arr, j_in, m_in, qe_in, qm_in, helmholtz_k=k_c,
            scale=sc, want_e=want_e, want_h_or_curl=want_h, want_div=want_div,
        )
    else:
        fr, fi = _run_maxwell_direct_c(
            mode, src_arr, tgt_arr, nd, j_in, m_in, qe_in, qm_in, k_c, sc
        )
        e_out = (
            np.ascontiguousarray(fr[:, 0:3, :] + 1j * fi[:, 0:3, :])
            if want_e else None
        )
        h_out = (
            np.ascontiguousarray(fr[:, 3:6, :] + 1j * fi[:, 3:6, :])
            if want_h else None
        )
        d_out = (
            np.ascontiguousarray(fr[:, 6, :] + 1j * fi[:, 6, :])
            if want_div else None
        )
    return _squeeze_tuple((e_out, h_out, d_out), squeezed)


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
