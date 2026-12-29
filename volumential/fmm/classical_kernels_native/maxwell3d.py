# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Pillar 3: 3D time-harmonic Maxwell FMM (emfmm3d parity + physical E, H)."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np

from volumential.fmm.adaptive_native_fmm import (
    AdaptiveBackendMode,
    AdaptiveFMMTiming,
    AdaptiveTree,
    AdaptiveTreeConfig,
    KernelNormalization,
    PointsLayout,
    _normalize_points,
    _peak_rss_mb,
    _resolve_backend,
)
from volumential.fmm.classical_kernels_native.runtime import (
    _P2P_W,
    _get_classical_aot_lib,
    _get_classical_native_kernel,
    _get_list1_tile_plan,
    _pack_src_tiles,
    _pack_src_tiles_into,
    _pad_targets_w4,
)
from volumential.fmm.classical_kernels_native.scalar_fmm import AdaptiveClassicalFMM
from volumential.fmm.classical_kernels_native.types import (
    _INV_4PI,
    ClassicalScalarFMMResult,
    MaxwellFMMResult,
    _check_nd_consistency,
    _norm_scalar_field,
    _norm_vec_field,
)


def _direct_maxwell3d_numpy(
    mode: int,
    src: np.ndarray,
    tgt: np.ndarray,
    j_cur: np.ndarray | None,
    m_cur: np.ndarray | None,
    q_e: np.ndarray | None,
    q_m: np.ndarray | None,
    *,
    helmholtz_k: complex,
    scale: float,
    want_e: bool,
    want_h_or_curl: bool,
    want_div: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 3D Maxwell direct evaluation (physical & em3d)."""
    n_tgt = int(tgt.shape[1])
    nd = next(a.shape[0] for a in (j_cur, m_cur, q_e, q_m) if a is not None)
    e_out = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if want_e else None
    h_out = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if want_h_or_curl else None
    div_out = np.zeros((nd, n_tgt), dtype=np.complex128) if want_div else None
    k = complex(helmholtz_k)
    is_static = abs(k) == 0.0

    chunk = 128
    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        rx = tgt[0, i0:i1, None] - src[0, None, :]
        ry = tgt[1, i0:i1, None] - src[1, None, :]
        rz = tgt[2, i0:i1, None] - src[2, None, :]
        r2 = rx * rx + ry * ry + rz * rz
        mask = r2 > 0.0
        sr2 = np.where(mask, r2, 1.0)
        r = np.sqrt(sr2)
        ir = np.where(mask, 1.0 / r, 0.0)
        ir2 = ir * ir
        ir3 = ir2 * ir
        ir5 = ir3 * ir2
        if is_static:
            a0 = (scale * ir).astype(np.complex128)
            a1 = (-scale * ir3).astype(np.complex128)
            a2 = (3.0 * scale * ir5).astype(np.complex128)
        else:
            w = -1j * k * r
            em = np.where(mask, scale * np.exp(1j * k * r), 0.0 + 0.0j)
            a0 = em * ir
            a1 = -(1.0 + w) * em * ir3
            a2 = (3.0 + 3.0 * w + w * w) * em * ir5

        def _cross_a1(
            v: np.ndarray,
            a1_m: np.ndarray = a1,
            rx_m: np.ndarray = rx,
            ry_m: np.ndarray = ry,
            rz_m: np.ndarray = rz,
        ) -> np.ndarray:
            # sum_j A1 * (r x v_j), v shape (nd, 3, ns) -> (nd, 3, nt_chunk)
            c0 = (v[:, 2, :] @ (a1_m * ry_m).T) - (v[:, 1, :] @ (a1_m * rz_m).T)
            c1 = (v[:, 0, :] @ (a1_m * rz_m).T) - (v[:, 2, :] @ (a1_m * rx_m).T)
            c2 = (v[:, 1, :] @ (a1_m * rx_m).T) - (v[:, 0, :] @ (a1_m * ry_m).T)
            return np.stack((c0, c1, c2), axis=1)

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
            if q_e is not None and e_out is not None:
                e_out[:, 0, i0:i1] -= q_e @ (a1 * rx).T
                e_out[:, 1, i0:i1] -= q_e @ (a1 * ry).T
                e_out[:, 2, i0:i1] -= q_e @ (a1 * rz).T
            if q_m is not None and h_out is not None:
                h_out[:, 0, i0:i1] -= q_m @ (a1 * rx).T
                h_out[:, 1, i0:i1] -= q_m @ (a1 * ry).T
                h_out[:, 2, i0:i1] -= q_m @ (a1 * rz).T
        else:
            if j_cur is not None:
                if e_out is not None:
                    e_out[:, :, i0:i1] += np.einsum("ts,dks->dkt", a0, j_cur)
                if h_out is not None:
                    h_out[:, :, i0:i1] += _cross_a1(j_cur)
                if div_out is not None:
                    div_out[:, i0:i1] += (
                        j_cur[:, 0, :] @ (a1 * rx).T
                        + j_cur[:, 1, :] @ (a1 * ry).T
                        + j_cur[:, 2, :] @ (a1 * rz).T
                    )
            if m_cur is not None:
                if e_out is not None:
                    e_out[:, :, i0:i1] += _cross_a1(m_cur)
                if h_out is not None:
                    b_mat = a1 + (k * k) * a0
                    h_out[:, :, i0:i1] += np.einsum("ts,dks->dkt", b_mat, m_cur)
                    rv = (rx, ry, rz)
                    for d in range(nd):
                        rm = (
                            rx * m_cur[d, 0, None, :]
                            + ry * m_cur[d, 1, None, :]
                            + rz * m_cur[d, 2, None, :]
                        )
                        a2rm = a2 * rm
                        for a in range(3):
                            h_out[d, a, i0:i1] += np.sum(a2rm * rv[a], axis=1)
            if q_e is not None:
                if e_out is not None:
                    e_out[:, 0, i0:i1] += q_e @ (a1 * rx).T
                    e_out[:, 1, i0:i1] += q_e @ (a1 * ry).T
                    e_out[:, 2, i0:i1] += q_e @ (a1 * rz).T
                if div_out is not None and not is_static:
                    div_out[:, i0:i1] -= (k * k) * (q_e @ a0.T)
    return e_out, h_out, div_out


class AdaptiveMaxwell3DFMM:
    """Compiled C99+OpenMP 3D Maxwell FMM (FMM3D ``emfmm3d`` parity + ``(E, H)``).

    Evaluates 3D time-harmonic Maxwell electromagnetic potentials at real or
    complex wavenumber :math:`k` (:math:`\\operatorname{Im} k \\ge 0`), as well
    as the static limit :math:`k = 0`, using a single shared adaptive octree,
    batched scalar 3D Helmholtz/Laplace far-field evaluations, and a fused
    C99+OpenMP List-1 near-field P2P kernel.

    Parameters
    ----------
    sources:
        Source coordinates of shape ``(3, N_s)`` or ``(N_s, 3)``.
    targets:
        Optional target coordinates of shape ``(3, N_t)`` or ``(N_t, 3)``.
    helmholtz_k:
        Real or complex wavenumber (:math:`\\operatorname{Im} k \\ge 0`).
        Setting ``helmholtz_k=0`` selects the static 3D Laplace engine.
    tol:
        Target relative tolerance in ``(0, 0.1]``.
    normalization:
        ``'green'`` (:math:`e^{ikr}/(4\\pi r)`, matching FMM3D ``emfmm3d``) or
        ``'raw'`` (:math:`e^{ikr}/r`).
    config:
        Optional :class:`~volumential.tree.adaptive.AdaptiveTreeConfig`.
    layout:
        Coordinate layout selector.
    """

    def __init__(
        self,
        sources: Any,
        targets: Any | None = None,
        *,
        helmholtz_k: complex = 1.0,
        tol: float = 1.0e-6,
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None,
        layout: PointsLayout = "auto",
    ) -> None:
        k_c = complex(helmholtz_k)
        if k_c.imag < 0.0:
            raise ValueError(
                f"helmholtz_k must satisfy Im(k) >= 0, got {helmholtz_k!r}"
            )
        self.helmholtz_k: complex = k_c
        self.is_static: bool = abs(k_c) == 0.0
        self.normalization: KernelNormalization = normalization
        self.scale: float = _INV_4PI if normalization == "green" else 1.0
        self._scalar_fmm = AdaptiveClassicalFMM(
            sources,
            targets,
            kernel="laplace" if self.is_static else "helmholtz",
            tol=tol,
            helmholtz_k=0.0 if self.is_static else k_c,
            normalization=normalization,
            config=config,
            layout=layout,
        )
        if self._scalar_fmm.dim != 3:
            raise ValueError(
                f"AdaptiveMaxwell3DFMM requires 3D points, got dim={self._scalar_fmm.dim}"
            )
        self.tree: AdaptiveTree = self._scalar_fmm.tree
        self.tol: float = self._scalar_fmm.tol
        self.backend: Literal["c", "numpy"] = self._scalar_fmm.backend

    def _eval_scalar_cplx_far(
        self,
        q_soa: np.ndarray | None,
        d_soa: np.ndarray | None,
        *,
        pg: int,
        list3_p2p_threshold: int | None,
        list4_p2p_threshold: int | None,
    ) -> ClassicalScalarFMMResult:
        """Run complex scalar far-field (real/imag split for static k=0)."""
        if not self.is_static:
            return self._scalar_fmm.evaluate(
                charges=q_soa,
                dipoles=d_soa,
                pg=pg,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
                skip_list1=True,
                _pre_permuted=True,
            )
        # Static k=0: batch real and imaginary parts into one 2*nd real Laplace call
        nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
        q_ri = (
            None
            if q_soa is None
            else np.ascontiguousarray(
                np.concatenate([np.real(q_soa), np.imag(q_soa)], axis=0)
            )
        )
        d_ri = (
            None
            if d_soa is None
            else np.ascontiguousarray(
                np.concatenate([np.real(d_soa), np.imag(d_soa)], axis=0)
            )
        )
        res_r = self._scalar_fmm.evaluate(
            charges=q_ri,
            dipoles=d_ri,
            pg=pg,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
            skip_list1=True,
            _pre_permuted=True,
        )
        pot = res_r.pot[:nd] + 1j * res_r.pot[nd:]
        grad = (
            None if res_r.grad is None else (res_r.grad[:nd] + 1j * res_r.grad[nd:])
        )
        hess = (
            None if res_r.hess is None else (res_r.hess[:nd] + 1j * res_r.hess[nd:])
        )
        return ClassicalScalarFMMResult(
            pot=pot, grad=grad, hess=hess, timing=res_r.timing
        )

    def evaluate(
        self,
        e_current: Any | None = None,
        h_current: Any | None = None,
        e_charge: Any | None = None,
        h_charge: Any | None = None,
        *,
        compute_e: bool = True,
        compute_h: bool = True,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> MaxwellFMMResult:
        """Evaluate physical electromagnetic fields :math:`(\\mathbf{E}, \\mathbf{H})`.

        Computes:

        .. math::

            \\mathbf{E} = i k S_k[\\mathbf{J}] - \\nabla S_k[\\rho_e]
                          - \\nabla \\times S_k[\\mathbf{M}], \\qquad
            \\mathbf{H} = i k S_k[\\mathbf{M}] - \\nabla S_k[\\rho_m]
                          + \\nabla \\times S_k[\\mathbf{J}].

        Parameters
        ----------
        e_current:
            Electric current :math:`\\mathbf{J}`, shape ``(3, N_s)`` or ``(nd, 3, N_s)``.
        h_current:
            Magnetic current :math:`\\mathbf{M}`, shape ``(3, N_s)`` or ``(nd, 3, N_s)``.
        e_charge:
            Electric charge :math:`\\rho_e`, shape ``(N_s,)`` or ``(nd, N_s)``.
        h_charge:
            Magnetic charge :math:`\\rho_m`, shape ``(N_s,)`` or ``(nd, N_s)``.
        compute_e:
            Whether to return :math:`\\mathbf{E}`.
        compute_h:
            Whether to return :math:`\\mathbf{H}`.
        list3_p2p_threshold:
            Optional List-3 P2P threshold.
        list4_p2p_threshold:
            Optional List-4 P2P threshold.

        Returns
        -------
        MaxwellFMMResult
            Evaluated ``e_field``, ``h_field``, and stage timings.
        """
        if not compute_e and not compute_h:
            raise ValueError("at least one of compute_e or compute_h must be True")
        t0 = time.perf_counter()
        tree = self.tree
        j_in, nd_j, sq_j = _norm_vec_field(
            e_current, 3, tree.n_src, is_complex=True, name="e_current"
        )
        m_in, nd_m, sq_m = _norm_vec_field(
            h_current, 3, tree.n_src, is_complex=True, name="h_current"
        )
        qe_in, nd_qe, sq_qe = _norm_scalar_field(
            e_charge, tree.n_src, is_complex=True, name="e_charge"
        )
        qm_in, nd_qm, sq_qm = _norm_scalar_field(
            h_charge, tree.n_src, is_complex=True, name="h_charge"
        )
        nd, squeezed = _check_nd_consistency(
            [
                (j_in, nd_j, sq_j),
                (m_in, nd_m, sq_m),
                (qe_in, nd_qe, sq_qe),
                (qm_in, nd_qm, sq_qm),
            ]
        )

        j_soa = (
            None if j_in is None else np.ascontiguousarray(j_in[:, :, tree.src_perm])
        )
        m_soa = (
            None if m_in is None else np.ascontiguousarray(m_in[:, :, tree.src_perm])
        )
        qe_soa = (
            None if qe_in is None else np.ascontiguousarray(qe_in[:, tree.src_perm])
        )
        qm_soa = (
            None if qm_in is None else np.ascontiguousarray(qm_in[:, tree.src_perm])
        )

        n_comp = (3 if compute_e else 0) + (3 if compute_h else 0)
        q_pack = np.zeros((nd, n_comp, tree.n_src), dtype=np.complex128)
        d_pack = np.zeros((nd, n_comp, 3, tree.n_src), dtype=np.complex128)
        has_q = False
        has_d = False
        ik = 1j * self.helmholtz_k
        off_h = 3 if compute_e else 0

        if compute_e:
            if j_soa is not None and not self.is_static:
                q_pack[:, 0:3, :] += ik * j_soa
                has_q = True
            if qe_soa is not None:
                # -grad_x S[qe] = +qe * grad_y G
                d_pack[:, 0, 0, :] += qe_soa
                d_pack[:, 1, 1, :] += qe_soa
                d_pack[:, 2, 2, :] += qe_soa
                has_d = True
            if m_soa is not None:
                # -curl_x S[M]: component 0 is -(d_y M_z - d_z M_y) = +M_z d/dy_y - M_y d/dy_z
                d_pack[:, 0, 1, :] += m_soa[:, 2, :]
                d_pack[:, 0, 2, :] -= m_soa[:, 1, :]
                d_pack[:, 1, 0, :] -= m_soa[:, 2, :]
                d_pack[:, 1, 2, :] += m_soa[:, 0, :]
                d_pack[:, 2, 0, :] += m_soa[:, 1, :]
                d_pack[:, 2, 1, :] -= m_soa[:, 0, :]
                has_d = True
        if compute_h:
            if m_soa is not None and not self.is_static:
                q_pack[:, off_h : off_h + 3, :] += ik * m_soa
                has_q = True
            if qm_soa is not None:
                d_pack[:, off_h + 0, 0, :] += qm_soa
                d_pack[:, off_h + 1, 1, :] += qm_soa
                d_pack[:, off_h + 2, 2, :] += qm_soa
                has_d = True
            if j_soa is not None:
                # +curl_x S[J]: component 0 is +(d_y J_z - d_z J_y) = -J_z d/dy_y + J_y d/dy_z
                d_pack[:, off_h + 0, 1, :] -= j_soa[:, 2, :]
                d_pack[:, off_h + 0, 2, :] += j_soa[:, 1, :]
                d_pack[:, off_h + 1, 0, :] += j_soa[:, 2, :]
                d_pack[:, off_h + 1, 2, :] -= j_soa[:, 0, :]
                d_pack[:, off_h + 2, 0, :] -= j_soa[:, 1, :]
                d_pack[:, off_h + 2, 1, :] += j_soa[:, 0, :]
                has_d = True

        l1_plan_mx = _get_list1_tile_plan(tree) if self.backend == "c" else None
        if (
            l1_plan_mx is not None
            and l1_plan_mx.is_all_to_all
            and not self.is_static
        ):
            tn0 = time.perf_counter()
            aot_lib = _get_classical_aot_lib()
            (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tree.tgt_soa, 3)
            den_r = np.zeros((nd, 8, tree.n_src), dtype=np.float64)
            den_i = np.zeros((nd, 8, tree.n_src), dtype=np.float64)
            if j_soa is not None:
                den_r[:, 0:3, :] = np.real(j_soa)
                den_i[:, 0:3, :] = np.imag(j_soa)
            if m_soa is not None:
                den_r[:, 3:6, :] = np.real(m_soa)
                den_i[:, 3:6, :] = np.imag(m_soa)
            if qe_soa is not None:
                den_r[:, 6, :] = np.real(qe_soa)
                den_i[:, 6, :] = np.imag(qe_soa)
            if qm_soa is not None:
                den_r[:, 7, :] = np.real(qm_soa)
                den_i[:, 7, :] = np.imag(qm_soa)
            out_r = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            out_i = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            aot_lib.classical_direct_maxwell3d_m0_f64(
                tx_t, ty_t, tz_t,
                np.ascontiguousarray(tree.src_soa[0], dtype=np.float64),
                np.ascontiguousarray(tree.src_soa[1], dtype=np.float64),
                np.ascontiguousarray(tree.src_soa[2], dtype=np.float64),
                den_r, den_i,
                float(self.helmholtz_k.real), float(self.helmholtz_k.imag),
                self.scale, out_r, out_i,
            )
            fr = out_r.reshape(nd, 7, n_tt * _P2P_W)[:, :, : tree.n_tgt]
            fi = out_i.reshape(nd, 7, n_tt * _P2P_W)[:, :, : tree.n_tgt]
            e_soa = (
                np.ascontiguousarray(fr[:, 0:3, :] + 1j * fi[:, 0:3, :])
                if compute_e
                else None
            )
            h_soa = (
                np.ascontiguousarray(fr[:, 3:6, :] + 1j * fi[:, 3:6, :])
                if compute_h
                else None
            )
            near_s = time.perf_counter() - tn0
            e_out = None if e_soa is None else np.ascontiguousarray(e_soa[:, :, tree.tgt_inv_perm])
            h_out = None if h_soa is None else np.ascontiguousarray(h_soa[:, :, tree.tgt_inv_perm])
            if squeezed:
                if e_out is not None:
                    e_out = e_out[0]
                if h_out is not None:
                    h_out = h_out[0]
            timing = AdaptiveFMMTiming(
                tree.tree_build_s,
                tree.list_build_s,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                near_s,
                time.perf_counter() - t0,
                near_s,
                _peak_rss_mb(),
                tree.n_boxes,
                tree.n_leaves,
                tree.max_depth,
                0,
                self.backend,
            )
            return MaxwellFMMResult(
                e_field=e_out, h_field=h_out, curl_e=None, div_e=None, timing=timing
            )

        if has_q or has_d:
            far_res = self._eval_scalar_cplx_far(
                q_pack.reshape(n_comp * nd, tree.n_src) if has_q else None,
                d_pack.reshape(n_comp * nd, 3, tree.n_src) if has_d else None,
                pg=1,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
            )
            pot_far = far_res.pot.reshape(nd, n_comp, tree.n_tgt)
            lt = far_res.timing
        else:
            pot_far = np.zeros((nd, n_comp, tree.n_tgt), dtype=np.complex128)
            lt = AdaptiveFMMTiming(
                tree.tree_build_s,
                tree.list_build_s,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                _peak_rss_mb(),
                tree.n_boxes,
                tree.n_leaves,
                tree.max_depth,
                0,
                self.backend,
            )

        e_soa = np.ascontiguousarray(pot_far[:, 0:3, :]) if compute_e else None
        h_soa = (
            np.ascontiguousarray(pot_far[:, off_h : off_h + 3, :])
            if compute_h
            else None
        )

        # Fused List-1 P2P
        tn0 = time.perf_counter()
        if self.backend == "c":
            plan = _get_list1_tile_plan(tree)
            if plan.has_pairs:
                assert plan.tz is not None and plan.sz is not None
                er_list: list[tuple[int, np.ndarray]] = []
                ei_list: list[tuple[int, np.ndarray]] = []
                if j_soa is not None:
                    for ax in range(3):
                        er_list.append((ax, np.real(j_soa[:, ax, :])))
                        ei_list.append((ax, np.imag(j_soa[:, ax, :])))
                if m_soa is not None:
                    for ax in range(3):
                        er_list.append((3 + ax, np.real(m_soa[:, ax, :])))
                        ei_list.append((3 + ax, np.imag(m_soa[:, ax, :])))
                if qe_soa is not None:
                    er_list.append((6, np.real(qe_soa)))
                    ei_list.append((6, np.imag(qe_soa)))
                if qm_soa is not None:
                    er_list.append((7, np.real(qm_soa)))
                    ei_list.append((7, np.imag(qm_soa)))
                kr_f = float(self.helmholtz_k.real)
                ki_f = float(self.helmholtz_k.imag)
                bkey = ("list1_maxwell3d", nd, 0, kr_f, ki_f, float(self.scale))
                cached = plan.bound_cache.get(bkey)
                if cached is None:
                    den_r = np.zeros((nd, 8, plan.n_st, _P2P_W), dtype=np.float64)
                    den_i = np.zeros((nd, 8, plan.n_st, _P2P_W), dtype=np.float64)
                    out_r = np.zeros((nd, 7, plan.n_tt, _P2P_W), dtype=np.float64)
                    out_i = np.zeros((nd, 7, plan.n_tt, _P2P_W), dtype=np.float64)
                    kern = _get_classical_native_kernel(
                        "list1_maxwell3d",
                        mode=0,
                        is_static=False,
                        is_real_k=(ki_f == 0.0),
                        parallel=plan.n_tt >= 32,
                    )
                    bound = kern.bind(
                        tx=plan.tx, ty=plan.ty, tz=plan.tz,
                        sx=plan.sx, sy=plan.sy, sz=plan.sz,
                        den_r=den_r, den_i=den_i, nbr_tile=plan.nbr_tiles_rows,
                        kr=kr_f, ki=ki_f,
                        scale=self.scale, out_r=out_r, out_i=out_i,
                    )
                    cached = (den_r, den_i, out_r, out_i, bound)
                    plan.bound_cache[bkey] = cached
                den_r, den_i, out_r, out_i, bound = cached
                _pack_src_tiles_into(plan, den_r, er_list)
                _pack_src_tiles_into(plan, den_i, ei_list)
                out_r.fill(0.0)
                out_i.fill(0.0)
                bound()
                fr = out_r.reshape(nd, 7, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                fi = out_i.reshape(nd, 7, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                if e_soa is not None:
                    e_soa += fr[:, 0:3, :] + 1j * fi[:, 0:3, :]
                if h_soa is not None:
                    h_soa += fr[:, 3:6, :] + 1j * fi[:, 3:6, :]
        else:
            for b in tree.leaf_boxes:
                bi = int(b)
                t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
                if t1_b <= t0_b:
                    continue
                for ki in range(
                    int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
                ):
                    sb = int(tree.list1_boxes[ki])
                    s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                    if s1 <= s0:
                        continue
                    eb, hb, _ = _direct_maxwell3d_numpy(
                        0,
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0_b:t1_b],
                        None if j_soa is None else j_soa[:, :, s0:s1],
                        None if m_soa is None else m_soa[:, :, s0:s1],
                        None if qe_soa is None else qe_soa[:, s0:s1],
                        None if qm_soa is None else qm_soa[:, s0:s1],
                        helmholtz_k=self.helmholtz_k,
                        scale=self.scale,
                        want_e=compute_e,
                        want_h_or_curl=compute_h,
                        want_div=False,
                    )
                    if e_soa is not None and eb is not None:
                        e_soa[:, :, t0_b:t1_b] += eb
                    if h_soa is not None and hb is not None:
                        h_soa[:, :, t0_b:t1_b] += hb
        near_s = time.perf_counter() - tn0

        e_out = (
            None
            if e_soa is None
            else np.ascontiguousarray(e_soa[:, :, tree.tgt_inv_perm])
        )
        h_out = (
            None
            if h_soa is None
            else np.ascontiguousarray(h_soa[:, :, tree.tgt_inv_perm])
        )
        if squeezed:
            if e_out is not None:
                e_out = e_out[0]
            if h_out is not None:
                h_out = h_out[0]

        timing = AdaptiveFMMTiming(
            tree_build_s=tree.tree_build_s,
            list_build_s=tree.list_build_s,
            p2m_s=lt.p2m_s,
            m2m_s=lt.m2m_s,
            m2l_s=lt.m2l_s,
            list3_s=lt.list3_s,
            list4_s=lt.list4_s,
            l2l_s=lt.l2l_s,
            l2p_s=lt.l2p_s,
            near_list1_s=near_s,
            far_list234_s=lt.far_list234_s,
            total_s=time.perf_counter() - t0,
            peak_rss_mb=_peak_rss_mb(),
            n_boxes=tree.n_boxes,
            n_leaves=tree.n_leaves,
            max_depth=tree.max_depth,
            order=lt.order,
            backend=self.backend,
        )
        return MaxwellFMMResult(
            e_field=e_out, h_field=h_out, curl_e=None, div_e=None, timing=timing
        )

    def evaluate_em3d(
        self,
        h_current: Any | None = None,
        e_current: Any | None = None,
        e_charge: Any | None = None,
        *,
        compute_e: bool = True,
        compute_curl_e: bool = True,
        compute_div_e: bool = True,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> MaxwellFMMResult:
        """Evaluate FMM3D ``emfmm3d`` parity fields ``(E, curl E, div E)``.

        Computes:

        .. math::

            \\mathbf{E} = \\nabla \\times S_k[\\mathbf{M}] + S_k[\\mathbf{J}]
                          + \\nabla S_k[\\rho_e],

        along with :math:`\\nabla \\times \\mathbf{E}` and
        :math:`\\nabla \\cdot \\mathbf{E}`.
        """
        if not (compute_e or compute_curl_e or compute_div_e):
            raise ValueError("at least one output flag must be True")
        t0 = time.perf_counter()
        tree = self.tree
        m_in, nd_m, sq_m = _norm_vec_field(
            h_current, 3, tree.n_src, is_complex=True, name="h_current"
        )
        j_in, nd_j, sq_j = _norm_vec_field(
            e_current, 3, tree.n_src, is_complex=True, name="e_current"
        )
        qe_in, nd_qe, sq_qe = _norm_scalar_field(
            e_charge, tree.n_src, is_complex=True, name="e_charge"
        )
        nd, squeezed = _check_nd_consistency(
            [(m_in, nd_m, sq_m), (j_in, nd_j, sq_j), (qe_in, nd_qe, sq_qe)]
        )

        m_soa = (
            None if m_in is None else np.ascontiguousarray(m_in[:, :, tree.src_perm])
        )
        j_soa = (
            None if j_in is None else np.ascontiguousarray(j_in[:, :, tree.src_perm])
        )
        qe_soa = (
            None if qe_in is None else np.ascontiguousarray(qe_in[:, tree.src_perm])
        )

        n_comp = 4 if compute_div_e else 3
        q_pack = np.zeros((nd, n_comp, tree.n_src), dtype=np.complex128)
        d_pack = np.zeros((nd, n_comp, 3, tree.n_src), dtype=np.complex128)
        has_q = False
        has_d = False
        k2 = self.helmholtz_k * self.helmholtz_k

        if j_soa is not None:
            q_pack[:, 0:3, :] += j_soa
            has_q = True
            if compute_div_e:
                d_pack[:, 3, :, :] -= j_soa
                has_d = True
        if qe_soa is not None:
            d_pack[:, 0, 0, :] -= qe_soa
            d_pack[:, 1, 1, :] -= qe_soa
            d_pack[:, 2, 2, :] -= qe_soa
            has_d = True
            if compute_div_e and not self.is_static:
                q_pack[:, 3, :] -= k2 * qe_soa
                has_q = True
        if m_soa is not None:
            d_pack[:, 0, 1, :] -= m_soa[:, 2, :]
            d_pack[:, 0, 2, :] += m_soa[:, 1, :]
            d_pack[:, 1, 0, :] += m_soa[:, 2, :]
            d_pack[:, 1, 2, :] -= m_soa[:, 0, :]
            d_pack[:, 2, 0, :] -= m_soa[:, 1, :]
            d_pack[:, 2, 1, :] += m_soa[:, 0, :]
            has_d = True

        pg_h = 2 if compute_curl_e else 1
        far_res = self._eval_scalar_cplx_far(
            q_pack.reshape(n_comp * nd, tree.n_src) if has_q else None,
            d_pack.reshape(n_comp * nd, 3, tree.n_src) if has_d else None,
            pg=pg_h,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
        )
        pot_f = far_res.pot.reshape(nd, n_comp, tree.n_tgt)
        e_soa = np.ascontiguousarray(pot_f[:, 0:3, :]) if compute_e else None
        div_soa = np.ascontiguousarray(pot_f[:, 3, :]) if compute_div_e else None
        curl_soa: np.ndarray | None = None
        if compute_curl_e:
            assert far_res.grad is not None
            gf = far_res.grad.reshape(nd, n_comp, 3, tree.n_tgt)
            c_arr = np.empty((nd, 3, tree.n_tgt), dtype=np.complex128)
            c_arr[:, 0, :] = gf[:, 2, 1, :] - gf[:, 1, 2, :]
            c_arr[:, 1, :] = gf[:, 0, 2, :] - gf[:, 2, 0, :]
            c_arr[:, 2, :] = gf[:, 1, 0, :] - gf[:, 0, 1, :]
            curl_soa = c_arr

        tn0 = time.perf_counter()
        if self.backend == "c":
            plan = _get_list1_tile_plan(tree)
            if plan.has_pairs:
                assert plan.tz is not None and plan.sz is not None
                er_list: list[tuple[int, np.ndarray]] = []
                ei_list: list[tuple[int, np.ndarray]] = []
                if j_soa is not None:
                    for ax in range(3):
                        er_list.append((ax, np.real(j_soa[:, ax, :])))
                        ei_list.append((ax, np.imag(j_soa[:, ax, :])))
                if m_soa is not None:
                    for ax in range(3):
                        er_list.append((3 + ax, np.real(m_soa[:, ax, :])))
                        ei_list.append((3 + ax, np.imag(m_soa[:, ax, :])))
                if qe_soa is not None:
                    er_list.append((6, np.real(qe_soa)))
                    ei_list.append((6, np.imag(qe_soa)))
                den_r = _pack_src_tiles(plan, nd, 8, er_list)
                den_i = _pack_src_tiles(plan, nd, 8, ei_list)
                out_r = np.zeros((nd, 7, plan.n_tt, _P2P_W), dtype=np.float64)
                out_i = np.zeros((nd, 7, plan.n_tt, _P2P_W), dtype=np.float64)
                kern = _get_classical_native_kernel(
                    "list1_maxwell3d",
                    mode=1,
                    is_static=False,
                    is_real_k=(float(self.helmholtz_k.imag) == 0.0),
                )
                kern(
                    tx=plan.tx, ty=plan.ty, tz=plan.tz,
                    sx=plan.sx, sy=plan.sy, sz=plan.sz,
                    den_r=den_r, den_i=den_i, nbr_tile=plan.nbr_tiles_rows,
                    kr=float(self.helmholtz_k.real), ki=float(self.helmholtz_k.imag),
                    scale=self.scale, out_r=out_r, out_i=out_i,
                )
                fr = out_r.reshape(nd, 7, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                fi = out_i.reshape(nd, 7, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                if e_soa is not None:
                    e_soa += fr[:, 0:3, :] + 1j * fi[:, 0:3, :]
                if curl_soa is not None:
                    curl_soa += fr[:, 3:6, :] + 1j * fi[:, 3:6, :]
                if div_soa is not None:
                    div_soa += fr[:, 6, :] + 1j * fi[:, 6, :]
        else:
            for b in tree.leaf_boxes:
                bi = int(b)
                t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
                if t1_b <= t0_b:
                    continue
                for ki in range(
                    int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
                ):
                    sb = int(tree.list1_boxes[ki])
                    s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                    if s1 <= s0:
                        continue
                    eb, cb, db = _direct_maxwell3d_numpy(
                        1,
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0_b:t1_b],
                        None if j_soa is None else j_soa[:, :, s0:s1],
                        None if m_soa is None else m_soa[:, :, s0:s1],
                        None if qe_soa is None else qe_soa[:, s0:s1],
                        None,
                        helmholtz_k=self.helmholtz_k,
                        scale=self.scale,
                        want_e=compute_e,
                        want_h_or_curl=compute_curl_e,
                        want_div=compute_div_e,
                    )
                    if e_soa is not None and eb is not None:
                        e_soa[:, :, t0_b:t1_b] += eb
                    if curl_soa is not None and cb is not None:
                        curl_soa[:, :, t0_b:t1_b] += cb
                    if div_soa is not None and db is not None:
                        div_soa[:, t0_b:t1_b] += db
        near_s = time.perf_counter() - tn0

        e_out = (
            None
            if e_soa is None
            else np.ascontiguousarray(e_soa[:, :, tree.tgt_inv_perm])
        )
        curl_out = (
            None
            if curl_soa is None
            else np.ascontiguousarray(curl_soa[:, :, tree.tgt_inv_perm])
        )
        div_out = (
            None
            if div_soa is None
            else np.ascontiguousarray(div_soa[:, tree.tgt_inv_perm])
        )
        if squeezed:
            if e_out is not None:
                e_out = e_out[0]
            if curl_out is not None:
                curl_out = curl_out[0]
            if div_out is not None:
                div_out = div_out[0]

        lt = far_res.timing
        timing = AdaptiveFMMTiming(
            tree_build_s=tree.tree_build_s,
            list_build_s=tree.list_build_s,
            p2m_s=lt.p2m_s,
            m2m_s=lt.m2m_s,
            m2l_s=lt.m2l_s,
            list3_s=lt.list3_s,
            list4_s=lt.list4_s,
            l2l_s=lt.l2l_s,
            l2p_s=lt.l2p_s,
            near_list1_s=near_s,
            far_list234_s=lt.far_list234_s,
            total_s=time.perf_counter() - t0,
            peak_rss_mb=_peak_rss_mb(),
            n_boxes=tree.n_boxes,
            n_leaves=tree.n_leaves,
            max_depth=tree.max_depth,
            order=lt.order,
            backend=self.backend,
        )
        return MaxwellFMMResult(
            e_field=e_out,
            h_field=None,
            curl_e=curl_out,
            div_e=div_out,
            timing=timing,
        )


def maxwell3d_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    e_current: Any | None = None,
    h_current: Any | None = None,
    e_charge: Any | None = None,
    h_charge: Any | None = None,
    helmholtz_k: complex = 1.0,
    normalization: KernelNormalization = "green",
    compute_e: bool = True,
    compute_h: bool = True,
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Direct pairwise 3D Maxwell physical ``(E, H)`` evaluation."""
    src_arr, _ = _normalize_points(sources, dim=3, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=3, layout=layout, name="targets")[0]
    )
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    j_in, nd_j, sq_j = _norm_vec_field(
        e_current, 3, n_src, is_complex=True, name="e_current"
    )
    m_in, nd_m, sq_m = _norm_vec_field(
        h_current, 3, n_src, is_complex=True, name="h_current"
    )
    qe_in, nd_qe, sq_qe = _norm_scalar_field(
        e_charge, n_src, is_complex=True, name="e_charge"
    )
    qm_in, nd_qm, sq_qm = _norm_scalar_field(
        h_charge, n_src, is_complex=True, name="h_charge"
    )
    nd, squeezed = _check_nd_consistency(
        [
            (j_in, nd_j, sq_j),
            (m_in, nd_m, sq_m),
            (qe_in, nd_qe, sq_qe),
            (qm_in, nd_qm, sq_qm),
        ]
    )
    sc = _INV_4PI if normalization == "green" else 1.0
    k_c = complex(helmholtz_k)
    resolved = _resolve_backend(backend)
    if resolved == "numpy":
        e_out, h_out, _ = _direct_maxwell3d_numpy(
            0,
            src_arr,
            tgt_arr,
            j_in,
            m_in,
            qe_in,
            qm_in,
            helmholtz_k=k_c,
            scale=sc,
            want_e=compute_e,
            want_h_or_curl=compute_h,
            want_div=False,
        )
    else:
        aot_lib = _get_classical_aot_lib()
        e_out = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if compute_e else None
        h_out = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if compute_h else None
        if n_src > 0 and n_tgt > 0:
            (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tgt_arr, 3)
            den_r = np.zeros((nd, 8, n_src), dtype=np.float64)
            den_i = np.zeros((nd, 8, n_src), dtype=np.float64)
            if j_in is not None:
                den_r[:, 0:3, :] = np.real(j_in)
                den_i[:, 0:3, :] = np.imag(j_in)
            if m_in is not None:
                den_r[:, 3:6, :] = np.real(m_in)
                den_i[:, 3:6, :] = np.imag(m_in)
            if qe_in is not None:
                den_r[:, 6, :] = np.real(qe_in)
                den_i[:, 6, :] = np.imag(qe_in)
            if qm_in is not None:
                den_r[:, 7, :] = np.real(qm_in)
                den_i[:, 7, :] = np.imag(qm_in)
            out_r = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            out_i = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            aot_lib.classical_direct_maxwell3d_m0_f64(
                tx_t, ty_t, tz_t,
                np.ascontiguousarray(src_arr[0], dtype=np.float64),
                np.ascontiguousarray(src_arr[1], dtype=np.float64),
                np.ascontiguousarray(src_arr[2], dtype=np.float64),
                den_r, den_i, float(k_c.real), float(k_c.imag), sc, out_r, out_i,
            )
            fr = out_r.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            fi = out_i.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            if e_out is not None:
                e_out[:] = fr[:, 0:3, :] + 1j * fi[:, 0:3, :]
            if h_out is not None:
                h_out[:] = fr[:, 3:6, :] + 1j * fi[:, 3:6, :]
    if squeezed:
        if e_out is not None:
            e_out = e_out[0]
        if h_out is not None:
            h_out = h_out[0]
    return e_out, h_out


def em3d_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    h_current: Any | None = None,
    e_current: Any | None = None,
    e_charge: Any | None = None,
    helmholtz_k: complex = 1.0,
    normalization: KernelNormalization = "green",
    compute_e: bool = True,
    compute_curl_e: bool = True,
    compute_div_e: bool = True,
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise FMM3D ``emfmm3d`` parity ``(E, curl E, div E)`` evaluation."""
    src_arr, _ = _normalize_points(sources, dim=3, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=3, layout=layout, name="targets")[0]
    )
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    m_in, nd_m, sq_m = _norm_vec_field(
        h_current, 3, n_src, is_complex=True, name="h_current"
    )
    j_in, nd_j, sq_j = _norm_vec_field(
        e_current, 3, n_src, is_complex=True, name="e_current"
    )
    qe_in, nd_qe, sq_qe = _norm_scalar_field(
        e_charge, n_src, is_complex=True, name="e_charge"
    )
    nd, squeezed = _check_nd_consistency(
        [(m_in, nd_m, sq_m), (j_in, nd_j, sq_j), (qe_in, nd_qe, sq_qe)]
    )
    sc = _INV_4PI if normalization == "green" else 1.0
    k_c = complex(helmholtz_k)
    resolved = _resolve_backend(backend)
    if resolved == "numpy":
        e_out, curl_out, div_out = _direct_maxwell3d_numpy(
            1,
            src_arr,
            tgt_arr,
            j_in,
            m_in,
            qe_in,
            None,
            helmholtz_k=k_c,
            scale=sc,
            want_e=compute_e,
            want_h_or_curl=compute_curl_e,
            want_div=compute_div_e,
        )
    else:
        aot_lib = _get_classical_aot_lib()
        e_out = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if compute_e else None
        curl_out = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if compute_curl_e else None
        div_out = np.zeros((nd, n_tgt), dtype=np.complex128) if compute_div_e else None
        if n_src > 0 and n_tgt > 0:
            (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tgt_arr, 3)
            den_r = np.zeros((nd, 8, n_src), dtype=np.float64)
            den_i = np.zeros((nd, 8, n_src), dtype=np.float64)
            if j_in is not None:
                den_r[:, 0:3, :] = np.real(j_in)
                den_i[:, 0:3, :] = np.imag(j_in)
            if m_in is not None:
                den_r[:, 3:6, :] = np.real(m_in)
                den_i[:, 3:6, :] = np.imag(m_in)
            if qe_in is not None:
                den_r[:, 6, :] = np.real(qe_in)
                den_i[:, 6, :] = np.imag(qe_in)
            out_r = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            out_i = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            aot_lib.classical_direct_maxwell3d_m1_f64(
                tx_t, ty_t, tz_t,
                np.ascontiguousarray(src_arr[0], dtype=np.float64),
                np.ascontiguousarray(src_arr[1], dtype=np.float64),
                np.ascontiguousarray(src_arr[2], dtype=np.float64),
                den_r, den_i, float(k_c.real), float(k_c.imag), sc, out_r, out_i,
            )
            fr = out_r.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            fi = out_i.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            if e_out is not None:
                e_out[:] = fr[:, 0:3, :] + 1j * fi[:, 0:3, :]
            if curl_out is not None:
                curl_out[:] = fr[:, 3:6, :] + 1j * fi[:, 3:6, :]
            if div_out is not None:
                div_out[:] = fr[:, 6, :] + 1j * fi[:, 6, :]
    if squeezed:
        if e_out is not None:
            e_out = e_out[0]
        if curl_out is not None:
            curl_out = curl_out[0]
        if div_out is not None:
            div_out = div_out[0]
    return e_out, curl_out, div_out
