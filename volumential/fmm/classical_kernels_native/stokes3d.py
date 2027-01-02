# SPDX-License-Identifier: MIT
"""Pillars 2 & 4a: Dim-generic 2D/3D Stokeslet + Stresslet FMM."""

from __future__ import annotations

import math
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
    _run_direct_real_tile,
    _run_list1_pairs_np,
    _run_list1_real_tile,
)
from volumential.fmm.classical_kernels_native.scalar_fmm import (
    AdaptiveClassicalFMM,
)
from volumential.fmm.classical_kernels_native.types import (
    _INV_2PI,
    _INV_4PI,
    StokesFMMResult,
    _check_nd_consistency,
    _compose_timing,
    _norm_src_tgt,
    _norm_vec_field,
    _squeeze_tuple,
    _unpermute_opt,
)


def _stokes_coeffs(
    dim: int, visc: float, scale: float
) -> tuple[float, float, float, float]:
    """Return ``(c_f, c_fp, c_s, c_sp)`` Stokeslet/Stresslet prefactors."""
    if dim == 2:
        return (0.5 * scale / visc, scale, -2.0 * scale, 2.0 * scale * visc)
    return (1.0 / (8.0 * math.pi * visc), _INV_4PI, 3.0 * _INV_4PI, visc * _INV_2PI)


def _direct_stokes_numpy(
    dim: int, src: np.ndarray, tgt: np.ndarray, forces: np.ndarray | None,
    doublets: np.ndarray | None, normals: np.ndarray | None, *,
    visc: float, scale: float, pg: int, want_p: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 2D/3D Stokeslet + Stresslet direct summation."""
    n_tgt = int(tgt.shape[1])
    nd = int(forces.shape[0]) if forces is not None else int(doublets.shape[0])  # type: ignore[union-attr]
    vel = np.zeros((nd, dim, n_tgt))
    pres = np.zeros((nd, n_tgt)) if want_p else None
    grad = np.zeros((nd, dim, dim, n_tgt)) if pg == 2 else None
    c_f, c_fp, c_s, c_sp = _stokes_coeffs(dim, visc, scale)

    for i0 in range(0, n_tgt, 128):
        i1 = min(n_tgt, i0 + 128)
        rv = tuple(tgt[ax, i0:i1, None] - src[ax, None, :] for ax in range(dim))
        r2 = sum(r * r for r in rv)
        mask = r2 > 0.0
        sr2 = np.where(mask, r2, 1.0)
        if dim == 2:
            k0 = np.where(mask, -0.5 * np.log(sr2), 0.0)
            p1 = np.where(mask, 1.0 / sr2, 0.0)
            p2, p3 = p1 * p1, p1 * p1 * p1
            gf_c, sp_s, sp_d, gs_c = -2.0, 1.0, -2.0, -4.0
        else:
            ir = np.where(mask, 1.0 / np.sqrt(sr2), 0.0)
            ir2 = ir * ir
            k0, p1, p2, p3 = ir, ir * ir2, ir * ir2 * ir2, ir * ir2 * ir2 * ir2
            gf_c, sp_s, sp_d, gs_c = -3.0, -1.0, 3.0, -5.0

        if forces is not None:
            for d in range(nd):
                f = forces[d]
                rd = sum(rv[a] * f[a, None, :] for a in range(dim))
                rd1 = rd * p1
                for j in range(dim):
                    vel[d, j, i0:i1] += c_f * (
                        k0 @ f[j] + np.sum(rd1 * rv[j], axis=1)
                    )
                if pres is not None:
                    pres[d, i0:i1] += c_fp * np.sum(rd1, axis=1)
                if grad is not None:
                    t_g = gf_c * rd * p2
                    for a in range(dim):
                        for b in range(dim):
                            grad[d, a, b, i0:i1] += c_f * np.sum(
                                (-f[b, None, :] * rv[a] + f[a, None, :] * rv[b]) * p1
                                + (rd1 if a == b else 0.0)
                                + t_g * rv[a] * rv[b],
                                axis=1,
                            )
        if doublets is not None and normals is not None:
            for d in range(nd):
                m, n = doublets[d], normals[d]
                ad = sum(rv[a] * m[a, None, :] for a in range(dim))
                bd = sum(rv[a] * n[a, None, :] for a in range(dim))
                ab = ad * bd
                ab2 = ab * p2
                for j in range(dim):
                    vel[d, j, i0:i1] += c_s * np.sum(ab2 * rv[j], axis=1)
                if pres is not None:
                    pres[d, i0:i1] += c_sp * (
                        sp_s * (p1 @ np.sum(m * n, axis=0))
                        + sp_d * np.sum(ab2, axis=1)
                    )
                if grad is not None:
                    t_s = gs_c * ab * p3
                    for a in range(dim):
                        wa = m[a, None, :] * bd + n[a, None, :] * ad
                        for b in range(dim):
                            grad[d, a, b, i0:i1] += c_s * np.sum(
                                (wa * rv[b] + (ab if a == b else 0.0)) * p2
                                + t_s * rv[a] * rv[b],
                                axis=1,
                            )
    return vel, pres, grad


def _direct_stokes3d_numpy(
    src: np.ndarray, tgt: np.ndarray, forces: np.ndarray | None,
    doublets: np.ndarray | None, normals: np.ndarray | None, *,
    visc: float, pg: int, want_p: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 3D Stokeslet + Stresslet direct summation."""
    return _direct_stokes_numpy(
        3, src, tgt, forces, doublets, normals, visc=visc, scale=1.0,
        pg=pg, want_p=want_p,
    )


def _stokes_entries(
    dim: int, f: np.ndarray | None, m: np.ndarray | None, n: np.ndarray | None
) -> list[tuple[int, np.ndarray]]:
    """Pack Stokeslet force and Stresslet doublet/normal slices for P2P."""
    return ([] if f is None else [(a, f[:, a, :]) for a in range(dim)]) + (
        []
        if (m is None or n is None)
        else [(dim + a, m[:, a, :]) for a in range(dim)]
        + [(2 * dim + a, n[:, a, :]) for a in range(dim)]
    )


class _AdaptiveStokesFMMBase:
    """Shared dim-generic 2D/3D Stokeslet + Stresslet FMM engine."""

    _dim: int
    viscosity: float
    scale: float
    _lap_fmm: AdaptiveClassicalFMM
    tree: AdaptiveTree
    tol: float
    backend: Literal["c", "numpy"]

    def _init_stokes(
        self, dim: int, sources: Any, targets: Any | None, *, tol: float,
        viscosity: float, normalization: KernelNormalization,
        config: AdaptiveTreeConfig | None, layout: PointsLayout, cls_name: str,
    ) -> None:
        """Validate viscosity, build shared scalar Laplace FMM, and bind tree."""
        if not math.isfinite(float(viscosity)) or float(viscosity) <= 0.0:
            raise ValueError(f"viscosity must be positive, got {viscosity!r}")
        self._dim, self.viscosity = dim, float(viscosity)
        self.scale = (
            (_INV_2PI if normalization == "green" else 1.0) if dim == 2 else 1.0
        )
        self._lap_fmm = AdaptiveClassicalFMM(
            sources, targets, kernel="laplace", tol=tol,
            normalization="raw" if dim == 2 else "green", config=config,
            layout=layout,
        )
        if self._lap_fmm.dim != dim:
            raise ValueError(
                f"{cls_name} requires {dim}D points, got dim={self._lap_fmm.dim}"
            )
        self.tree = self._lap_fmm.tree
        self.tol = self._lap_fmm.tol
        self.backend = self._lap_fmm.backend

    def evaluate(
        self, forces: Any | None = None, doublets: Any | None = None,
        normals: Any | None = None, *, pg: int = 1, include_pressure: bool = True,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> StokesFMMResult:
        """Evaluate Stokes velocity, pressure, and velocity gradient."""
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")
        if (doublets is None) != (normals is None):
            raise ValueError(
                "doublets and normals must both be provided or both be None"
            )
        t0, dim, tree, sc = time.perf_counter(), self._dim, self.tree, self.scale
        n_lap = dim + 1
        normed = [
            _norm_vec_field(v, dim, tree.n_src, is_complex=False, name=nm)
            for v, nm in zip(
                (forces, doublets, normals),
                ("forces", "doublets", "normals"),
                strict=True,
            )
        ]
        nd, squeezed = _check_nd_consistency(normed)
        want_p = bool(include_pressure or pg == 2)
        f_soa, m_soa, n_soa = [
            None if a is None else np.ascontiguousarray(a[:, :, tree.src_perm])
            for a, _, _ in normed
        ]
        y0 = tree.src_soa - tree.root_center[:, None]
        x0 = tree.tgt_soa - tree.root_center[:, None]

        q_lap = np.zeros((nd, n_lap, tree.n_src)) if f_soa is not None else None
        d_lap = (
            np.zeros((nd, n_lap, dim, tree.n_src)) if m_soa is not None else None
        )
        if f_soa is not None:
            assert q_lap is not None
            fs = ((-0.5 if dim == 2 else 0.5) / self.viscosity) * f_soa
            q_lap[:, :dim, :] = fs
            q_lap[:, dim, :] = np.sum(fs * y0[None, :, :], axis=1)
        if m_soa is not None and n_soa is not None:
            assert d_lap is not None
            for li in range(dim):
                for ki in range(dim):
                    d_lap[:, li, ki, :] = 0.5 * (
                        m_soa[:, li, :] * n_soa[:, ki, :]
                        + n_soa[:, li, :] * m_soa[:, ki, :]
                    )
            my = np.sum(m_soa * y0[None, :, :], axis=1)
            ny = np.sum(n_soa * y0[None, :, :], axis=1)
            for ki in range(dim):
                d_lap[:, dim, ki, :] = 0.5 * (
                    m_soa[:, ki, :] * ny + n_soa[:, ki, :] * my
                )

        extra_ord = (
            0
            if dim == 2
            else ((2 if pg == 2 else 1) if m_soa is not None else int(pg == 2))
        )
        lap_res = self._lap_fmm.evaluate(
            charges=None if q_lap is None else q_lap.reshape(n_lap * nd, tree.n_src),
            dipoles=(
                None if d_lap is None else d_lap.reshape(n_lap * nd, dim, tree.n_src)
            ),
            pg=pg + 1, list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold, skip_list1=True,
            _pre_permuted=True, _extra_order=extra_ord,
        )
        pot_l = lap_res.pot.reshape(nd, n_lap, tree.n_tgt)
        assert lap_res.grad is not None
        grad_l = lap_res.grad.reshape(nd, n_lap, dim, tree.n_tgt)
        vel_soa = np.ascontiguousarray(
            sc * (
                pot_l[:, :dim, :]
                - np.einsum("kn,dkin->din", x0, grad_l[:, :dim, :, :])
                + grad_l[:, dim, :, :]
            )
        )
        pres_soa = (
            np.ascontiguousarray(
                (-2.0 * sc * self.viscosity)
                * sum(grad_l[:, a, a, :] for a in range(dim))
            )
            if want_p
            else None
        )
        grad_soa: np.ndarray | None = None
        if pg == 2:
            assert lap_res.hess is not None
            hl = lap_res.hess.reshape(nd, n_lap, 3 if dim == 2 else 6, tree.n_tgt)
            h_idx = ((0, 1), (1, 2)) if dim == 2 else (
                (0, 1, 2), (1, 3, 4), (2, 4, 5)
            )
            grad_soa = np.empty((nd, dim, dim, tree.n_tgt))
            for i in range(dim):
                for j in range(dim):
                    hi = h_idx[i][j]
                    grad_soa[:, i, j, :] = sc * (
                        grad_l[:, j, i, :] - grad_l[:, i, j, :]
                        - sum(x0[k][None, :] * hl[:, k, hi, :] for k in range(dim))
                        + hl[:, dim, hi, :]
                    )

        tn0 = time.perf_counter()
        if self.backend == "c":
            c_f, c_fp, c_s, c_sp = _stokes_coeffs(dim, self.viscosity, sc)
            n_out = 7 if dim == 2 else 13
            flat = _run_list1_real_tile(
                _get_list1_tile_plan(tree), f"list1_stokes{dim}d", nd, 3 * dim,
                n_out, _stokes_entries(dim, f_soa, m_soa, n_soa),
                spec_kw={"has_f": True, "has_s": True, "pg": 2, "want_p": True},
                call_kw={"c_f": c_f, "c_fp": c_fp, "c_s": c_s, "c_sp": c_sp},
            )
            if flat is not None:
                vel_soa += flat[:, :dim, :]
                if pres_soa is not None:
                    pres_soa += flat[:, dim, :]
                if grad_soa is not None:
                    grad_soa += flat[:, dim + 1 : n_out, :].reshape(
                        nd, dim, dim, tree.n_tgt
                    )
        else:
            def _accum(t0_b: int, t1_b: int, s0: int, s1: int) -> None:
                vb, pb, gb = _direct_stokes_numpy(
                    dim, tree.src_soa[:, s0:s1], tree.tgt_soa[:, t0_b:t1_b],
                    None if f_soa is None else f_soa[:, :, s0:s1],
                    None if m_soa is None else m_soa[:, :, s0:s1],
                    None if n_soa is None else n_soa[:, :, s0:s1],
                    visc=self.viscosity, scale=sc, pg=pg, want_p=want_p,
                )
                vel_soa[:, :, t0_b:t1_b] += vb
                if pres_soa is not None and pb is not None:
                    pres_soa[:, t0_b:t1_b] += pb
                if grad_soa is not None and gb is not None:
                    grad_soa[:, :, :, t0_b:t1_b] += gb

            _run_list1_pairs_np(tree, _accum)
        near_s = time.perf_counter() - tn0
        vel_out = _unpermute_opt(vel_soa, tree.tgt_inv_perm, squeezed)
        assert vel_out is not None
        return StokesFMMResult(
            vel=vel_out,
            pressure=_unpermute_opt(pres_soa, tree.tgt_inv_perm, squeezed),
            grad=_unpermute_opt(grad_soa, tree.tgt_inv_perm, squeezed),
            timing=_compose_timing(
                tree, self.backend, near_s, time.perf_counter() - t0,
                far=lap_res.timing,
            ),
        )


def _stokes_direct_eval(
    dim: int, sources: Any, *, targets: Any | None, forces: Any | None,
    doublets: Any | None, normals: Any | None, pg: int, include_pressure: bool,
    viscosity: float, normalization: KernelNormalization,
    backend: AdaptiveBackendMode, layout: PointsLayout,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Shared 2D/3D direct pairwise Stokeslet + Stresslet evaluation."""
    if pg not in (1, 2):
        raise ValueError(f"pg must be 1 or 2, got {pg!r}")
    if (doublets is None) != (normals is None):
        raise ValueError(
            "doublets and normals must both be provided or both be None"
        )
    src_arr, tgt_arr, _ = _norm_src_tgt(sources, targets, dim=dim, layout=layout)
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    normed = [
        _norm_vec_field(v, dim, n_src, is_complex=False, name=nm)
        for v, nm in zip(
            (forces, doublets, normals),
            ("forces", "doublets", "normals"),
            strict=True,
        )
    ]
    nd, squeezed = _check_nd_consistency(normed)
    f_in, m_in, n_in = (a for a, _, _ in normed)
    want_p = bool(include_pressure or pg == 2)
    sc = (_INV_2PI if normalization == "green" else 1.0) if dim == 2 else 1.0
    if _resolve_backend(backend) == "numpy":
        vel, pres, grad = _direct_stokes_numpy(
            dim, src_arr, tgt_arr, f_in, m_in, n_in, visc=float(viscosity),
            scale=sc, pg=pg, want_p=want_p,
        )
    else:
        aot_lib = _get_classical_aot_lib()
        n_out = 7 if dim == 2 else 13
        fn = (
            aot_lib.classical_direct_stokes2d_f64
            if dim == 2
            else aot_lib.classical_direct_stokes3d_f64
        )
        flat = _run_direct_real_tile(
            fn, dim, src_arr, tgt_arr, nd, 3 * dim, n_out,
            _stokes_entries(dim, f_in, m_in, n_in),
            *_stokes_coeffs(dim, float(viscosity), sc),
        )
        vel = np.ascontiguousarray(flat[:, :dim, :])
        pres = np.ascontiguousarray(flat[:, dim, :]) if want_p else None
        grad = (
            np.ascontiguousarray(
                flat[:, dim + 1 : n_out, :].reshape(nd, dim, dim, n_tgt)
            )
            if pg == 2 else None
        )
    return _squeeze_tuple((vel, pres, grad), squeezed)


class AdaptiveStokes3DFMM(_AdaptiveStokesFMMBase):
    """Compiled 3D Stokeslet + Stresslet FMM (FMM3D ``stfmm3d`` parity)."""

    def __init__(
        self, sources: Any, targets: Any | None = None, *, tol: float = 1.0e-6,
        viscosity: float = 1.0, config: AdaptiveTreeConfig | None = None,
        layout: PointsLayout = "auto",
    ) -> None:
        self._init_stokes(
            3, sources, targets, tol=tol, viscosity=viscosity,
            normalization="green", config=config, layout=layout,
            cls_name="AdaptiveStokes3DFMM",
        )


def stokes3d_direct_eval(
    sources: Any, *, targets: Any | None = None, forces: Any | None = None,
    doublets: Any | None = None, normals: Any | None = None, pg: int = 1,
    include_pressure: bool = True, viscosity: float = 1.0,
    backend: AdaptiveBackendMode = "auto", layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise 3D Stokeslet + Stresslet evaluation."""
    return _stokes_direct_eval(
        3, sources, targets=targets, forces=forces, doublets=doublets,
        normals=normals, pg=pg, include_pressure=include_pressure,
        viscosity=viscosity, normalization="green", backend=backend, layout=layout,
    )
