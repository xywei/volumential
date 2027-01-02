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
from volumential.kernels.greens import direct_scalar_eval_numpy


def _stokes_coeffs(
    dim: int, visc: float, scale: float
) -> tuple[float, float, float, float]:
    """Return ``(c_f, c_fp, c_s, c_sp)`` Stokeslet/Stresslet prefactors."""
    if dim == 2:
        return (0.5 * scale / visc, scale, -2.0 * scale, 2.0 * scale * visc)
    return (1.0 / (8.0 * math.pi * visc), _INV_4PI, 3.0 * _INV_4PI, visc * _INV_2PI)


def _stokes_pack_laplace(
    dim: int, y0: np.ndarray, f_soa: np.ndarray | None,
    m_soa: np.ndarray | None, n_soa: np.ndarray | None, visc: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Pack Stokeslet/Stresslet sources into ``dim + 1`` scalar Laplace densities."""
    nd = int(f_soa.shape[0]) if f_soa is not None else int(m_soa.shape[0])  # type: ignore[union-attr]
    n_src, n_lap = int(y0.shape[1]), dim + 1
    q_lap = np.zeros((nd, n_lap, n_src)) if f_soa is not None else None
    d_lap = np.zeros((nd, n_lap, dim, n_src)) if m_soa is not None else None
    if f_soa is not None and q_lap is not None:
        fs = ((-0.5 if dim == 2 else 0.5) / visc) * f_soa
        q_lap[:, :dim, :] = fs
        q_lap[:, dim, :] = np.sum(fs * y0[None, :, :], axis=1)
    if m_soa is not None and n_soa is not None and d_lap is not None:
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
    return q_lap, d_lap


def _stokes_unpack_laplace(
    dim: int, nd: int, x0: np.ndarray, pot: np.ndarray, grad: np.ndarray,
    hess: np.ndarray | None, *, sc: float, visc: float, pg: int, want_p: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Reconstruct Stokes ``(vel, pressure, grad)`` from scalar Laplace outputs."""
    n_tgt, n_lap = int(x0.shape[1]), dim + 1
    pot_l = pot.reshape(nd, n_lap, n_tgt)
    grad_l = grad.reshape(nd, n_lap, dim, n_tgt)
    vel = np.ascontiguousarray(sc * (
        pot_l[:, :dim, :] - np.einsum("kn,dkin->din", x0, grad_l[:, :dim, :, :])
        + grad_l[:, dim, :, :]
    ))
    pres = (
        np.ascontiguousarray(
            (-2.0 * sc * visc) * sum(grad_l[:, a, a, :] for a in range(dim))
        )
        if want_p else None
    )
    g_out: np.ndarray | None = None
    if pg == 2:
        assert hess is not None
        hl = hess.reshape(nd, n_lap, 3 if dim == 2 else 6, n_tgt)
        h_idx = ((0, 1), (1, 2)) if dim == 2 else ((0, 1, 2), (1, 3, 4), (2, 4, 5))
        g_out = np.empty((nd, dim, dim, n_tgt))
        for i in range(dim):
            for j in range(dim):
                hi = h_idx[i][j]
                g_out[:, i, j, :] = sc * (
                    grad_l[:, j, i, :] - grad_l[:, i, j, :]
                    - sum(x0[k][None, :] * hl[:, k, hi, :] for k in range(dim))
                    + hl[:, dim, hi, :]
                )
    return vel, pres, g_out


def _direct_stokes_numpy(
    dim: int, src: np.ndarray, tgt: np.ndarray, forces: np.ndarray | None,
    doublets: np.ndarray | None, normals: np.ndarray | None, *,
    visc: float, scale: float, pg: int, want_p: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Exact pure-NumPy 2D/3D Stokeslet + Stresslet via Laplace decomposition."""
    nd = int(forces.shape[0]) if forces is not None else int(doublets.shape[0])  # type: ignore[union-attr]
    n_src, n_lap = int(src.shape[1]), dim + 1
    c0 = np.mean(src, axis=1, keepdims=True) if n_src > 0 else np.zeros((dim, 1))
    q_l, d_l = _stokes_pack_laplace(dim, src - c0, forces, doublets, normals, visc)
    p_l, g_l, h_l = direct_scalar_eval_numpy(
        dim, src, tgt,
        None if q_l is None else q_l.reshape(n_lap * nd, n_src),
        None if d_l is None else d_l.reshape(n_lap * nd, dim, n_src),
        kernel="laplace", kappa=0.0, helmholtz_k=0.0,
        scale=1.0 if dim == 2 else _INV_4PI, pg=pg + 1, chunk=256,
    )
    assert g_l is not None
    return _stokes_unpack_laplace(
        dim, nd, tgt - c0, p_l, g_l, h_l, sc=scale, visc=visc, pg=pg, want_p=want_p
    )


def _direct_stokes3d_numpy(
    src: np.ndarray, tgt: np.ndarray, forces: np.ndarray | None,
    doublets: np.ndarray | None, normals: np.ndarray | None, *,
    visc: float, pg: int, want_p: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Exact pure-NumPy 3D Stokeslet + Stresslet direct summation."""
    return _direct_stokes_numpy(
        3, src, tgt, forces, doublets, normals, visc=visc, scale=1.0,
        pg=pg, want_p=want_p,
    )


def _stokes_entries(
    dim: int, f: np.ndarray | None, m: np.ndarray | None, n: np.ndarray | None
) -> list[tuple[int, np.ndarray]]:
    """Pack Stokeslet force and Stresslet doublet/normal slices for P2P."""
    return ([] if f is None else [(a, f[:, a, :]) for a in range(dim)]) + (
        [] if (m is None or n is None)
        else [(dim + a, m[:, a, :]) for a in range(dim)]
        + [(2 * dim + a, n[:, a, :]) for a in range(dim)]
    )


def _norm_stokes_fields(
    dim: int, n_src: int, forces: Any | None, doublets: Any | None,
    normals: Any | None, perm: np.ndarray | None = None,
) -> tuple[
    np.ndarray | None, np.ndarray | None, np.ndarray | None, int, bool
]:
    """Validate and optionally permute Stokes forces, doublets, and normals."""
    if (doublets is None) != (normals is None):
        raise ValueError(
            "doublets and normals must both be provided or both be None"
        )
    normed = [
        _norm_vec_field(v, dim, n_src, is_complex=False, name=nm)
        for v, nm in zip(
            (forces, doublets, normals), ("forces", "doublets", "normals"),
            strict=True,
        )
    ]
    nd, squeezed = _check_nd_consistency(normed)
    vals = [
        None if a is None else (
            np.ascontiguousarray(a[:, :, perm]) if perm is not None else a
        )
        for a, _, _ in normed
    ]
    return vals[0], vals[1], vals[2], nd, squeezed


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
        precision_budget: Any | None = None,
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
            layout=layout, precision_budget=precision_budget,
        )
        if self._lap_fmm.dim != dim:
            raise ValueError(
                f"{cls_name} requires {dim}D points, got dim={self._lap_fmm.dim}"
            )
        self.tree, self.tol, self.backend = (
            self._lap_fmm.tree, self._lap_fmm.tol, self._lap_fmm.backend
        )

    def evaluate(
        self, forces: Any | None = None, doublets: Any | None = None,
        normals: Any | None = None, *, pg: int = 1, include_pressure: bool = True,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> StokesFMMResult:
        """Evaluate Stokes velocity, pressure, and velocity gradient."""
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")
        t0, dim, tree, sc = time.perf_counter(), self._dim, self.tree, self.scale
        n_lap = dim + 1
        f_soa, m_soa, n_soa, nd, squeezed = _norm_stokes_fields(
            dim, tree.n_src, forces, doublets, normals, perm=tree.src_perm
        )
        want_p = bool(include_pressure or pg == 2)
        y0 = tree.src_soa - tree.root_center[:, None]
        x0 = tree.tgt_soa - tree.root_center[:, None]
        q_lap, d_lap = _stokes_pack_laplace(
            dim, y0, f_soa, m_soa, n_soa, self.viscosity
        )
        extra_ord = (
            0 if dim == 2
            else ((2 if pg == 2 else 1) if m_soa is not None else int(pg == 2))
        )
        use_c = self.backend == "c"
        lap_res = self._lap_fmm.evaluate(
            charges=None if q_lap is None else q_lap.reshape(n_lap * nd, tree.n_src),
            dipoles=(
                None if d_lap is None else d_lap.reshape(n_lap * nd, dim, tree.n_src)
            ),
            pg=pg + 1, list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold, skip_list1=use_c,
            _pre_permuted=True, _extra_order=extra_ord,
        )
        assert lap_res.grad is not None
        vel_soa, pres_soa, grad_soa = _stokes_unpack_laplace(
            dim, nd, x0, lap_res.pot, lap_res.grad, lap_res.hess,
            sc=sc, visc=self.viscosity, pg=pg, want_p=want_p,
        )
        near_s = 0.0
        if use_c:
            tn0 = time.perf_counter()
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
    src_arr, tgt_arr, _ = _norm_src_tgt(sources, targets, dim=dim, layout=layout)
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    f_in, m_in, n_in, nd, squeezed = _norm_stokes_fields(
        dim, n_src, forces, doublets, normals
    )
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
            aot_lib.classical_direct_stokes2d_f64 if dim == 2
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
        layout: PointsLayout = "auto", precision_budget: Any | None = None,
    ) -> None:
        self._init_stokes(
            3, sources, targets, tol=tol, viscosity=viscosity,
            normalization="green", config=config, layout=layout,
            cls_name="AdaptiveStokes3DFMM", precision_budget=precision_budget,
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
