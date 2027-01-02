# SPDX-License-Identifier: MIT
"""Canonical 2D/3D Sum-of-Gaussians types, expansion, 1D quadrature & packing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, NamedTuple

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import lstsq, svd
from scipy.special import erfc, exp1, gammainc, hankel1, j0

from volumential.kernels.registry import resolve_kernel
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)


KernelKind = str
ApplyBackend = Literal["auto", "c", "numpy"]
CANONICAL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = (
    (-1, 0, 0), (-1, -1, 0), (-1, -1, -1),
)
ALL_NONSELF_OFFSETS_3D: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
)
MAX_HELMHOLTZ_KH, _MAX_C_Q = 8.0, 64
_SUPPORTED_SOG_KERNELS = frozenset({"laplace", "yukawa", "helmholtz"})


def _validate_kernel_and_param(
    kernel: str, param: float
) -> tuple[str, float, np.dtype[Any]]:
    """Validate *kernel* and *param* via canonical registry."""
    msg = f"unsupported kernel={kernel!r}; expected laplace/yukawa/helmholtz"
    try:
        kind = resolve_kernel(str(kernel).lower().strip()).name
    except ValueError as exc:
        raise ValueError(msg) from exc
    if kind not in _SUPPORTED_SOG_KERNELS:
        raise ValueError(msg)
    pv = float(param)
    if not math.isfinite(pv) or pv < 0.0:
        raise ValueError(f"param must be finite and >= 0, got {param!r}")
    if kind == "laplace":
        if pv != 0.0:
            raise ValueError(f"laplace kernel requires param=0.0, got {param!r}")
        return "laplace", 0.0, np.dtype(np.float64)
    if pv <= 0.0:
        raise ValueError(f"{kind} kernel requires param > 0, got {param!r}")
    return kind, pv, np.dtype(np.complex128 if kind == "helmholtz" else np.float64)


@lru_cache(maxsize=64)
def _gl_first_derivative_1d(q_order: int) -> np.ndarray:
    """Return exact 1D first-derivative matrix on GL nodes in ``[-0.5, 0.5]``."""
    q = int(q_order)
    if q <= 1:
        return np.zeros((q, q), float)
    xi = 0.5 * leggauss(q)[0]
    bw, diff = barycentric_lagrange_weights(xi), xi[:, None] - xi[None]
    np.fill_diagonal(diff, 1.0)
    d1 = (bw[None] / bw[:, None]) / diff
    np.fill_diagonal(d1, 0.0)
    np.fill_diagonal(d1, -np.sum(d1, axis=1))
    return np.ascontiguousarray(d1, float)


@lru_cache(maxsize=64)
def _gl_second_derivative_1d(q_order: int) -> np.ndarray:
    """Return exact 1D second-derivative matrix on GL nodes in ``[-0.5, 0.5]``."""
    d1 = _gl_first_derivative_1d(int(q_order))
    return np.ascontiguousarray(d1 @ d1, float)


def _centrosymmetric_parity_blocks(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a centrosymmetric ``(q, q)`` matrix into exact even/odd blocks."""
    q = int(mat.shape[0])
    qh, qev = q // 2, (q + 1) // 2
    eb, ob = np.empty((qev, qev), mat.dtype), np.empty((qh, qh), mat.dtype)
    if qh > 0:
        rev = mat[:, q - 1 : q - 1 - qh : -1]
        eb[:, :qh], ob[:, :] = (
            0.5 * (mat[:qev, :qh] + rev[:qev]), 0.5 * (mat[:qh, :qh] - rev[:qh])
        )
    if q & 1:
        eb[:, qh] = mat[:qev, qh]
    return np.ascontiguousarray(eb), np.ascontiguousarray(ob)


def _apply_parity_1d_last(
    arr: np.ndarray, e_blk: np.ndarray, o_blk: np.ndarray
) -> np.ndarray:
    """Apply parity-folded centrosymmetric operator along the last axis."""
    q, qh = int(arr.shape[-1]), int(arr.shape[-1]) // 2
    dt = np.result_type(arr.dtype, e_blk.dtype)
    a, out = np.asarray(arr, dtype=dt), np.empty(arr.shape, dtype=dt)
    if qh > 0:
        lo, hi = a[..., :qh], a[..., q - 1 : q - 1 - qh : -1]
        ve = np.concatenate([lo + hi, a[..., qh : qh + 1]], -1) if q & 1 else lo + hi
        ye, yo = ve @ e_blk.T, (lo - hi) @ o_blk.T
        out[..., :qh], out[..., q - 1 : q - 1 - qh : -1] = (
            ye[..., :qh] + yo, ye[..., :qh] - yo,
        )
        if q & 1:
            out[..., qh] = ye[..., qh]
    else:
        out[..., 0] = a[..., 0] * e_blk[0, 0]
    return out


def _apply_laplacian_nd_numpy(
    arr_nd: np.ndarray, d2_e: np.ndarray, d2_o: np.ndarray, dim: int
) -> np.ndarray:
    """Apply exact 2D/3D box Laplacian via parity-folded ``D2``."""
    out = _apply_parity_1d_last(arr_nd, d2_e, d2_o)
    for ax in range(-dim, -1):
        out = out + np.swapaxes(
            _apply_parity_1d_last(np.swapaxes(arr_nd, ax, -1), d2_e, d2_o), ax, -1
        )
    return out


def _add_laplacian_tail_numpy(
    out_nd: np.ndarray, f_nd: np.ndarray, tail: tuple[float, float, float],
    d2_e: np.ndarray, d2_o: np.ndarray, dim: int,
) -> None:
    """Accumulate ``c0*f + c1*Lap(f) + c2*Lap^2(f)`` into *out_nd*."""
    c0, c1, c2 = tail
    if c0 != 0.0:
        out_nd += c0 * f_nd
    if c1 != 0.0 or c2 != 0.0:
        lap1 = _apply_laplacian_nd_numpy(f_nd, d2_e, d2_o, dim)
        if c1 != 0.0:
            out_nd += c1 * lap1
        if c2 != 0.0:
            out_nd += c2 * _apply_laplacian_nd_numpy(lap1, d2_e, d2_o, dim)


@dataclass(frozen=True)
class List1SOGConfig:
    """Configuration for a separable Sum-of-Gaussians 2D/3D List 1 table."""

    quad_order: int
    kernel: KernelKind = "laplace"
    param: float = 0.0
    box_extent: float = 1.0
    tol: float = 1.0e-10
    compress_offbox_svd: bool = True
    dim: int = 3

    def __post_init__(self) -> None:
        if isinstance(self.quad_order, bool) or int(self.quad_order) < 2:
            raise ValueError(f"quad_order must be >= 2, got {self.quad_order!r}")
        if isinstance(self.dim, bool) or int(self.dim) not in (2, 3):
            raise ValueError(f"dim must be 2 or 3, got {self.dim!r}")
        kind, pv, _ = _validate_kernel_and_param(self.kernel, self.param)
        h, tf = float(self.box_extent), float(self.tol)
        if not math.isfinite(h) or h <= 0.0:
            raise ValueError(f"box_extent must be > 0, got {self.box_extent!r}")
        if kind == "helmholtz" and pv * h > MAX_HELMHOLTZ_KH:
            raise ValueError(f"param * box_extent <= {MAX_HELMHOLTZ_KH} required")
        if not math.isfinite(tf) or not (0.0 < tf < 1.0):
            raise ValueError(f"tol must lie in (0, 1), got {self.tol!r}")


@dataclass(frozen=True)
class SOGKernelExpansion:
    """Sum-of-Gaussians expansion of a 2D/3D radial Green's function."""

    real_weights: np.ndarray
    real_alphas: np.ndarray
    complex_weights: np.ndarray
    complex_alphas: np.ndarray
    tail_moments: tuple[float, float, float]
    h_s: float
    t_max: float

    @property
    def n_real_terms(self) -> int:
        """Number of real Gaussian terms."""
        return int(self.real_weights.size)

    @property
    def n_complex_terms(self) -> int:
        """Number of complex Gaussian terms."""
        return int(self.complex_weights.size)

    @property
    def n_terms(self) -> int:
        """Total number of Gaussian terms (real + complex)."""
        return self.n_real_terms + self.n_complex_terms


class _PackedTermGroup(NamedTuple):
    """Compact packed 1D factors for one homogeneous term group."""

    is_complex: bool
    q: int
    q_ev: int
    q_od: int
    n_terms: int
    weights: np.ndarray
    e_blocks: np.ndarray
    o_blocks: np.ndarray
    off_mode: np.ndarray
    off_rank: np.ndarray
    off_u_pos: np.ndarray
    off_v_pos: np.ndarray
    off_d_pos: np.ndarray
    u_flat: np.ndarray
    v_flat: np.ndarray
    d_flat: np.ndarray

    @property
    def n_coupled(self) -> int:
        """Number of terms with active off-box neighbor couplings."""
        return int(np.sum(self.off_mode > 0))

    @property
    def n_self_only(self) -> int:
        """Number of terms that act only on the self box."""
        return int(np.sum(self.off_mode == 0))

    @property
    def nbytes(self) -> int:
        """Total array storage bytes held by this packed group."""
        return int(sum(a.nbytes for a in self[5:]))


@dataclass(frozen=True)
class SOGMemoryReport:
    """Memory footprint comparison of a List 1 SOG table vs dense tables."""

    quad_order: int
    n_q: int
    n_terms: int
    n_real_terms: int
    n_complex_terms: int
    n_coupled_terms: int
    n_self_only_terms: int
    sog_real_scalars: int
    sog_storage_scalars: int
    sog_total_bytes: int
    dense_26_neighbors_bytes: int
    dense_all_27_bytes: int
    total_compression_ratio: float


@dataclass(frozen=True)
class SOGFlopReport:
    """Counted real FLOP comparison of 3-stage SOG apply vs dense 27-box apply."""

    quad_order: int
    n_terms: int
    n_coupled_terms: int
    n_self_only_terms: int
    real_flops_per_box: int
    tail_flops_per_box: int
    total_flops_per_box: int
    dense_27_flops_per_box: int
    flops_speedup_vs_dense: float


def _compute_sog_memory_report(
    dim: int, q: int, dtype: np.dtype[Any], expansion: SOGKernelExpansion,
    real_grp: _PackedTermGroup, cplx_grp: _PackedTermGroup | None,
    d2_e: np.ndarray, d2_o: np.ndarray, extra_bytes: int = 0,
) -> SOGMemoryReport:
    """Build exact :class:`SOGMemoryReport` for List 1 table or Pareto engine."""
    n_q, n_nbr, isz = q**dim, 3**dim, int(dtype.itemsize)
    d1, cn = n_q * n_q * isz, cplx_grp.n_terms if cplx_grp else 0
    tb = (
        real_grp.nbytes + (cplx_grp.nbytes if cplx_grp else 0)
        + int(expansion.real_alphas.nbytes + expansion.complex_alphas.nbytes)
        + int(d2_e.nbytes + d2_o.nbytes) + 24 + int(extra_bytes)
    )
    return SOGMemoryReport(
        q, n_q, real_grp.n_terms + cn, real_grp.n_terms, cn,
        real_grp.n_coupled + (cplx_grp.n_coupled if cplx_grp else 0),
        real_grp.n_self_only + (cplx_grp.n_self_only if cplx_grp else 0),
        tb // 8, tb // isz, tb, (n_nbr - 1) * d1, n_nbr * d1,
        (n_nbr * d1) / max(tb, 1),
    )


def _compute_sog_flop_report(
    dim: int, q: int, dtype: np.dtype[Any], tail: tuple[float, float, float],
    real_grp: _PackedTermGroup, cplx_grp: _PackedTermGroup | None, *,
    input_is_complex: bool = False,
) -> SOGFlopReport:
    """Build exact :class:`SOGFlopReport` for ``dim``-stage separable apply."""
    n_q, nqr, qev, qod = q**dim, q ** (dim - 1), (q + 1) // 2, q // 2
    pf, pa = qev * qev + qod * qod, 4 * qod

    def _gf(grp: _PackedTermGroup | None, fm: int, ad: int) -> int:
        if grp is None:
            return 0
        acc = 0
        for m in range(grp.n_terms):
            md = int(grp.off_mode[m])
            off = (
                4 * nqr * int(grp.off_rank[m]) * q if md == 1
                else 2 * nqr * q * q if md == 2 else 0
            )
            acc += (dim * (nqr * pf + off) + n_q) * fm + (dim * nqr * pa) * ad
        return acc

    rfm, rad = (4, 2) if input_is_complex else (2, 1)
    sf = _gf(real_grp, rfm, rad) + _gf(cplx_grp, 8, 2)
    c0, c1, c2 = tail
    nl = int(c1 != 0.0 or c2 != 0.0) + int(c2 != 0.0)
    tf = (
        ((n_q if c0 != 0.0 else 0) + nl * (dim * nqr * pf + n_q)) * rfm
        + nl * (dim * nqr * pa + (dim - 1) * n_q) * rad
    )
    tot, cn = sf + tf, cplx_grp.n_terms if cplx_grp else 0
    dense = (3**dim) * n_q * n_q * (8 if dtype == np.complex128 else rfm)
    return SOGFlopReport(
        q, real_grp.n_terms + cn,
        real_grp.n_coupled + (cplx_grp.n_coupled if cplx_grp else 0),
        real_grp.n_self_only + (cplx_grp.n_self_only if cplx_grp else 0),
        sf, tf, tot, dense, dense / max(tot, 1),
    )


def _sog_t_max(q: int, tol: float, cross_level_margin: bool) -> float:
    """Return upper Gaussian frequency cutoff ``t_max`` for GL order *q*."""
    db = 0.5 * (1.0 - float(leggauss(q)[0][-1]))
    db *= 0.5 if cross_level_margin else 1.0
    return max(1.6 * math.sqrt(math.log(25.0 / tol)) / db, 50.0 * q)


def _sog_w(t: np.ndarray, hs: float, dim: int) -> np.ndarray:
    """Return 2D/3D Laplace trapezoidal SOG base weights for frequencies *t*."""
    return (
        (hs * t) / (2.0 * math.pi**1.5)
        if dim == 3 else np.full(t.size, hs / (2.0 * math.pi))
    )


def _trap_tail_moments(
    h_s: float, k_max: int, dim: int, p2_s: float
) -> tuple[float, float, float]:
    """Compute trapezoidal upper-tail moments ``(m0, m1, m2)`` for ``k > k_max``."""
    t_hi = np.exp(np.arange(k_max + 1, k_max + 221, dtype=np.float64) * h_s)
    a_hi = t_hi * t_hi
    mb = _sog_w(t_hi, h_s, dim) * np.exp(p2_s / a_hi) * (
        (math.pi / a_hi) ** (0.5 * dim)
    )
    return float(np.sum(mb)), float(np.sum(mb / (4.0 * a_hi))), float(
        np.sum(mb / (32.0 * a_hi * a_hi))
    )


def _hsvd_exponential_fit(
    f_samples: np.ndarray, u_max: float, tol: float, *,
    real_only: bool, sample_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit smooth uniform samples ``F(u_n)`` on ``[0, u_max]`` by exponentials."""
    n, lr = int(f_samples.size), int(f_samples.size) // 2
    u_m, sv, _ = svd(
        f_samples[np.arange(lr)[:, None] + np.arange(n - lr + 1)[None]],
        full_matrices=False,
    )
    dt = np.float64 if real_only else np.complex128
    if sv.size == 0 or float(sv[0]) == 0.0:
        return np.zeros(0, dt), np.zeros(0, dt)
    s0 = float(sv[0])
    r0 = max(1, min(int(np.sum(sv > s0 * max(float(tol), 2e-14))), lr - 1))
    rmax = max(1, min(int(np.sum(sv > s0 * 5e-15)), lr - 1))
    du, ug = float(u_max) / float(n - 1), np.linspace(0.0, float(u_max), n)
    rw = np.ones(n) if sample_weights is None else np.asarray(sample_weights, float)
    be, bc, bb = math.inf, None, None
    for rank in sorted({max(1, min(r, rmax)) for r in (r0 - 1, r0, r0 + 1)}):
        ur = u_m[:, :rank]
        p = np.linalg.eigvals(np.asarray(lstsq(ur[:-1], ur[1:])[0]))
        bt = -np.log(p[(np.abs(p) > 1e-12) & (np.abs(p) < 1.05)]) / du
        if real_only:
            ok = np.abs(np.imag(bt)) < 1e-5 * np.maximum(1.0, np.abs(bt))
            bt = np.sort(np.clip(np.real(bt[ok]), 0.0, None))
            if bt.size > 1:
                u = [float(bt[0])]
                for v in bt[1:]:
                    if abs(float(v) - u[-1]) > 1e-7 * max(1.0, abs(u[-1])):
                        u.append(float(v))
                bt = np.asarray(u, float)
        bt = np.asarray(bt, dt) if bt.size else np.zeros(1, dt)
        vand = np.exp(-np.outer(ug, bt))
        c = np.asarray(lstsq(vand * rw[:, None], f_samples * rw)[0])
        err = float(np.max(np.abs((vand @ c - f_samples) * rw)))
        if err < be:
            be, bc, bb = err, c, bt
    assert bc is not None and bb is not None
    return (
        np.ascontiguousarray(np.real(bc) if real_only else bc, dt),
        np.ascontiguousarray(np.real(bb) if real_only else bb, dt),
    )


class _UnitLaplaceSOGGrid(NamedTuple):
    """Parameter-independent unit-box width grid shared by Laplace & Yukawa."""

    dim: int
    h_s: float
    k_split: int
    k_max: int
    b_lo: np.ndarray
    a_mid: np.ndarray
    real_alphas: np.ndarray
    w_mid_lap: np.ndarray
    c_lo_lap: np.ndarray
    u_grid: np.ndarray
    vand_lo: np.ndarray
    a_lo_all: np.ndarray
    w_lo_lap: np.ndarray
    tail_lap: tuple[float, float, float]


@lru_cache(maxsize=64)
def _unit_laplace_sog_grid(
    dim: int, quad_order: int, tol: float, cross_level_margin: bool = False
) -> _UnitLaplaceSOGGrid:
    """Build and cache the parameter-independent unit-box Laplace/Yukawa grid."""
    rmax, umax = 2.0 * math.sqrt(float(dim)), 4.0 * float(dim)
    hs = (math.pi * math.pi) / (2.0 * math.log(25.0 / tol))
    kmax = math.ceil(math.log(_sog_t_max(quad_order, tol, cross_level_margin)) / hs)
    ksp = math.floor(math.log(1.0 / rmax) / hs)
    t_mid = np.exp(np.arange(ksp, kmax + 1, dtype=np.float64) * hs)
    a_mid, w_mid = t_mid * t_mid, _sog_w(t_mid, hs, dim)
    ug = np.linspace(0.0, umax, 121)
    t_lo = np.exp(np.arange(ksp - 220, ksp, dtype=np.float64) * hs)
    a_lo, w_lo = t_lo * t_lo, _sog_w(t_lo, hs, dim)
    if dim == 3:
        c_lo, b_lo = _hsvd_exponential_fit(
            np.exp(-np.outer(ug, a_lo)) @ w_lo, umax, tol * 0.05, real_only=True
        )
    else:
        cf, bf = _hsvd_exponential_fit(
            np.expm1(-np.outer(ug, a_lo)) @ w_lo, umax, tol * 0.01, real_only=True
        )
        ahr = np.exp(2.0 * np.arange(ksp, math.ceil(math.log(10.0) / hs) + 1) * hs)
        c0 = float(
            -(np.sum(np.exp(-ahr)) + np.sum(np.expm1(-a_lo))) * hs / (2.0 * math.pi)
        )
        if bf.size == 0 or float(bf[0]) > 1e-12:
            b_lo = np.concatenate([[0.0], bf]).astype(float)
            c_lo = np.concatenate([[c0], cf]).astype(float)
        else:
            b_lo, c_lo = bf.copy(), cf.copy()
            b_lo[0], c_lo[0] = 0.0, c_lo[0] + c0
    sn = (kmax + 1) * hs
    tail = (
        0.5 * hs * math.exp(-2.0 * sn) / (-math.expm1(-2.0 * hs)),
        0.125 * hs * math.exp(-4.0 * sn) / (-math.expm1(-4.0 * hs)),
        (1.0 / 64.0) * hs * math.exp(-6.0 * sn) / (-math.expm1(-6.0 * hs)),
    )
    return _UnitLaplaceSOGGrid(
        dim, hs, ksp, kmax, b_lo, a_mid,
        np.ascontiguousarray(np.concatenate([b_lo, a_mid])),
        w_mid, c_lo, ug, np.exp(-np.outer(ug, b_lo)), a_lo, w_lo, tail,
    )


def _yukawa_weights_on_unit_grid(
    grid: _UnitLaplaceSOGGrid, scaled_p: float
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Compute Yukawa unit-box weights and tail moments on the Laplace grid."""
    p2q = 0.25 * scaled_p * scaled_p
    w_mid = grid.w_mid_lap * np.exp(-p2q / grid.a_mid)
    if grid.dim == 2 and p2q < 1e-3:
        kl = math.floor(0.5 * math.log(max(p2q, 1e-30) / 40.0) / grid.h_s)
        km = max(grid.k_split - 800, min(grid.k_split - 220, kl))
        a_lo = np.exp(2.0 * np.arange(km, grid.k_split, dtype=np.float64) * grid.h_s)
        w_lo = (grid.h_s / (2.0 * math.pi)) * np.exp(-p2q / a_lo)
    else:
        a_lo, w_lo = grid.a_lo_all, grid.w_lo_lap * np.exp(-p2q / grid.a_lo_all)
    f_lo = np.exp(-np.outer(grid.u_grid, a_lo)) @ w_lo
    c_lo = np.asarray(
        lstsq(grid.vand_lo, f_lo, cond=1e-15, lapack_driver="gelsy")[0], float
    )
    return (
        np.ascontiguousarray(np.concatenate([c_lo, w_mid]), float),
        _trap_tail_moments(grid.h_s, grid.k_max, grid.dim, -p2q),
    )


def build_sog_kernel_expansion(
    kernel: KernelKind, param: float, quad_order: int, *,
    box_extent: float = 1.0, tol: float = 1.0e-10, dim: int = 3,
    cross_level_margin: bool = False,
) -> SOGKernelExpansion:
    """Construct a compact 2D/3D Sum-of-Gaussians expansion for List 1."""
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim!r}")
    kind, p_val, _ = _validate_kernel_and_param(kernel, param)
    q, h, tol_f = int(quad_order), float(box_extent), float(tol)
    if (
        q < 2 or not math.isfinite(h) or h <= 0.0
        or not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0)
    ):
        raise ValueError(f"Invalid SOG args: q={q}, h={h}, tol={tol_f}")
    sp, h2 = p_val * h, h * h
    if kind == "helmholtz" and sp > MAX_HELMHOLTZ_KH:
        raise ValueError(f"param * box_extent <= {MAX_HELMHOLTZ_KH} required")
    if kind in ("laplace", "yukawa"):
        grid = _unit_laplace_sog_grid(dim, q, tol_f, bool(cross_level_margin))
        if kind == "laplace":
            wu, tu = np.concatenate([grid.c_lo_lap, grid.w_mid_lap]), grid.tail_lap
            if dim == 2 and h != 1.0:
                wu = wu.copy()
                wu[0] -= math.log(h) / (2.0 * math.pi)
        else:
            wu, tu = _yukawa_weights_on_unit_grid(grid, sp)
        return SOGKernelExpansion(
            np.ascontiguousarray(h2 * wu), grid.real_alphas,
            np.zeros(0, np.complex128), np.zeros(0, np.complex128),
            (h2 * tu[0], h2 * tu[1], h2 * tu[2]),
            grid.h_s, math.exp(grid.k_max * grid.h_s),
        )
    umax, u0 = 4.0 * float(dim), (1.0e-3 if dim == 3 else 1.0e-4)
    hs = (math.pi * math.pi) / (
        2.0 * math.log((25.0 if dim == 3 else 1000.0) / tol_f)
    )
    kmax = math.ceil(math.log(_sog_t_max(q, tol_f, cross_level_margin)) / hs)
    tmin = max(0.85, (0.72 if dim == 3 else 0.65) * sp)
    kmin = math.floor(math.log(tmin) / hs)
    t_mid = np.exp(np.arange(kmin, kmax + 1, dtype=np.float64) * hs)
    a_mid, p2q = t_mid * t_mid, 0.25 * sp * sp
    w_mid = _sog_w(t_mid, hs, dim) * np.exp(p2q / a_mid)
    ug = np.linspace(u0, umax, max(181, math.ceil(18.0 * tmin * tmin) | 1))
    rg = np.sqrt(ug)
    k_hi = math.ceil(math.log(8.5 / math.sqrt(u0)) / hs)
    t_all = np.exp(np.arange(kmin, k_hi + 1, dtype=np.float64) * hs)
    a_all = t_all * t_all
    gs = np.exp(-np.outer(ug, a_all)) @ (
        _sog_w(t_all, hs, dim) * np.exp(p2q / a_all)
    )
    gex, swf = (
        (np.exp(1j * sp * rg) / (4.0 * math.pi * rg), 4.0 * math.pi * rg)
        if dim == 3 else (0.25j * hankel1(0, sp * rg), np.ones_like(rg))
    )
    hsvd_tol = max(tol_f * 1e-2, 2e-14) if dim == 3 else max(tol_f * 5e-3, 5e-15)
    cr, br = _hsvd_exponential_fit(
        gex - gs, umax - u0, hsvd_tol, real_only=False, sample_weights=swf,
    )
    tu = _trap_tail_moments(hs, kmax, dim, p2q)
    return SOGKernelExpansion(
        np.ascontiguousarray(h2 * w_mid), np.ascontiguousarray(a_mid),
        np.ascontiguousarray(h2 * cr * np.exp(br * u0), np.complex128),
        np.ascontiguousarray(br, np.complex128),
        (h2 * tu[0], h2 * tu[1], h2 * tu[2]), hs, math.exp(kmax * hs),
    )


def compute_heat_tail_gammas(
    t_min_phys: float, param: float, tail_order: int, *, is_helmholtz: bool = False
) -> np.ndarray:
    """Compute exact heat-semigroup tail coefficients ``gamma_n``."""
    if param == 0.0:
        return np.asarray([
            (t_min_phys ** (n + 1)) / math.factorial(n + 1)
            for n in range(tail_order + 1)
        ])
    p2, z = param * param, (param * param) * t_min_phys
    if not is_helmholtz and z >= 1.0e-3:
        return np.asarray([
            float(gammainc(n + 1, z)) / (p2 ** (n + 1))
            for n in range(tail_order + 1)
        ])
    ux, uw = leggauss(24)
    u, w = 0.5 * (ux + 1.0), 0.5 * uw
    fac = np.exp((z * u) if is_helmholtz else (-z * u))
    return np.asarray([
        (t_min_phys ** (n + 1) / math.factorial(n)) * float(np.sum(w * (u**n) * fac))
        for n in range(tail_order + 1)
    ])


def build_dmk_local_sog_expansion(
    dim: int, quad_order: int, sigma_over_b: float, param_b: float, tol: float, *,
    kernel: str = "laplace", cross_level_margin: bool = False,
) -> SOGKernelExpansion:
    """Build compact 2D/3D SOG expansion for DMK local residual ``G_local``."""
    q, kind = int(quad_order), str(kernel).lower().strip()
    is_h = kind == "helmholtz"
    if is_h and param_b > MAX_HELMHOLTZ_KH:
        raise ValueError(f"Helmholtz DMK requires k*h <= {MAX_HELMHOLTZ_KH}")
    tc = _sog_t_max(q, tol, cross_level_margin)
    t_min, t_max = 0.25 / (tc * tc), 0.5 * sigma_over_b * sigma_over_b
    if kind == "yukawa" and param_b > 0.0:
        t_max = min(t_max, math.log(100.0 / tol) / (param_b * param_b))
    elif is_h and param_b > 0.0:
        t_max = min(t_max, 1.5 / (param_b * param_b))
    t_min = min(t_min, t_max)
    gam = compute_heat_tail_gammas(t_min, param_b, 2, is_helmholtz=is_h)
    pref = (4.0 * math.pi) ** (-0.5 * dim)

    if t_max <= t_min * (1.0 + 1e-12):
        ra, rw, heff = np.zeros(0), np.zeros(0), 0.0
    else:
        s0, s1 = math.log(t_min), math.log(t_max)
        rt = np.concatenate([[0.0], np.geomspace(1e-4, math.sqrt(dim) * 1.5, 140)])
        rv = (4.0 * math.pi * rt * rt) if dim == 3 else (2.0 * math.pi * rt)
        sp2 = (param_b * param_b) if is_h else -(param_b * param_b)

        def _rule(mc: int) -> tuple[np.ndarray, np.ndarray]:
            sx, sw = leggauss(mc)
            t = np.exp(0.5 * (s1 - s0) * sx + 0.5 * (s1 + s0))
            w = pref * (0.5 * (s1 - s0) * sw) * (t ** (1.0 - 0.5 * dim))
            return 0.25 / t, (w * np.exp(sp2 * t) if param_b > 0.0 else w)

        ra, rw = _rule(112)
        vref = rw @ np.exp(-np.outer(ra, rt * rt))
        vn = max(float(np.trapezoid(vref * rv, rt)), 1e-300)
        for mc in range(8, 81, 2):
            ac, wc = _rule(mc)
            df = np.abs(wc @ np.exp(-np.outer(ac, rt * rt)) - vref)
            err = max(float(np.trapezoid(df * rv, rt)), float(np.max(df * rv * rt)))
            if err / vn <= 0.05 * tol:
                ra, rw = ac, wc
                break
        heff = (s1 - s0) / max(int(ra.size), 1)

    cw, ca = np.zeros(0, np.complex128), np.zeros(0, np.complex128)
    if is_h:
        u0, uml = 1e-4, 4.0 * float(dim)
        ug = np.linspace(u0, uml, max(161, math.ceil(16 * (1 + param_b**2)) | 1))
        rg = np.sqrt(ug)
        slo, shi = math.log(min(t_min, u0 / 100.0)), math.log(t_max)
        ed = np.linspace(slo, shi, max(4, math.ceil((shi - slo) / 2.5)) + 1)
        gx, gw = leggauss(32)
        he = 0.5 * (ed[1:, None] - ed[:-1, None])
        me = 0.5 * (ed[1:, None] + ed[:-1, None])
        tq, wq = np.exp((he * gx[None] + me).ravel()), (he * gw[None]).ravel()
        ws = pref * wq * (tq ** (1.0 - 0.5 * dim)) * np.exp(param_b**2 * tq)
        gs = np.exp(-np.outer(ug, 0.25 / tq)) @ ws
        s2 = 2.0 * sigma_over_b * sigma_over_b
        gl = (
            np.cos(param_b * rg) * erfc(rg / math.sqrt(s2)) / (4.0 * math.pi * rg)
            if dim == 3 else j0(param_b * rg) * exp1(ug / s2) / (4.0 * math.pi)
        )
        cr, br = _hsvd_exponential_fit(
            gl - gs, uml - u0, max(tol * 1e-2, 2e-14), real_only=False
        )
        cw = np.ascontiguousarray(cr * np.exp(br * u0), np.complex128)
        ca = np.ascontiguousarray(br, np.complex128)
    return SOGKernelExpansion(
        np.ascontiguousarray(rw, float), np.ascontiguousarray(ra, float),
        cw, ca, (float(gam[0]), float(gam[1]), float(gam[2])),
        heff, 1.0 / math.sqrt(max(4.0 * t_min, 1e-300)),
    )


def _integrate_1d_gaussian_row(
    xi: np.ndarray, bw: np.ndarray, gx: np.ndarray, gw: np.ndarray,
    alpha: complex | float, tx: float, sc_s: float, *, deriv: bool = False,
) -> np.ndarray:
    """Integrate ``exp(-alpha*(tx - sc_s*y)^2)`` against Lagrange basis."""
    re_a = float(np.real(alpha))
    im_a = float(np.imag(alpha)) if isinstance(alpha, complex) else 0.0
    ea = re_a * sc_s * sc_s
    sig, cy = (1.0 / math.sqrt(ea)) if ea > 1e-12 else 1e6, tx / sc_s
    lo, hi = max(-0.5, cy - 7.0 * sig), min(0.5, cy + 7.0 * sig)
    dt = np.complex128 if isinstance(alpha, complex) else np.float64
    if hi <= lo:
        return np.zeros(xi.size, dtype=dt)
    if ea > 1.5:
        pts = [p for p in (cy - 2.0 * sig, cy, cy + 2.0 * sig) if lo < p < hi]
        cuts = np.asarray([lo, *pts, hi], float)
    else:
        nc = max(1, math.ceil(abs(im_a) * sc_s * sc_s / 1.5)) + 1
        cuts = np.linspace(lo, hi, nc)
    mid = 0.5 * (cuts[:-1] + cuts[1:])[:, None]
    hlf = 0.5 * (cuts[1:] - cuts[:-1])[:, None]
    yq, wq = (mid + hlf * gx[None]).ravel(), (hlf * gw[None]).ravel() * sc_s
    df = tx - sc_s * yq
    gv = np.exp(-alpha * (df * df))
    if deriv:
        gv = (-2.0 * alpha) * df * gv
    return evaluate_lagrange_basis_1d_all(xi, yq, weights=bw) @ (gv * wq)


def build_1d_gaussian_mats(
    q_order: int, alphas: np.ndarray, shifts: tuple[float, ...],
    scale_t: float = 1.0, scale_s: float = 1.0, *,
    deriv: bool = False, use_c: bool = True,
) -> np.ndarray:
    """Build 1D Gaussian (or ``d/dx``) box-integral matrices ``(S, A, q, q)``."""
    q, aa = int(q_order), np.asarray(alphas)
    is_c = np.iscomplexobj(aa)
    out = np.zeros((len(shifts), int(aa.size), q, q),
                   np.complex128 if is_c else np.float64)
    if out.size == 0:
        return out
    xi = np.ascontiguousarray(0.5 * leggauss(q)[0], float)
    bw = np.ascontiguousarray(barycentric_lagrange_weights(xi), float)
    gxc, gwc = (np.ascontiguousarray(a) for a in leggauss(max(24, 2 * q + 10)))
    if not is_c and not deriv and use_c and q <= _MAX_C_Q:
        try:
            from volumential.fmm._pareto_kernels import native_c_pareto_kernel

            native_c_pareto_kernel(
                "build_1d_gauss_mats", "<f8", parallel=(len(shifts) > 1)
            )(
                np.ascontiguousarray(aa, float), np.ascontiguousarray(shifts, float),
                float(scale_t), float(scale_s), xi, bw, gxc, gwc, out,
            )
            return out
        except Exception:
            pass
    xf, wf = 0.5 * gxc, 0.5 * gwc * scale_s
    lf = evaluate_lagrange_basis_1d_all(xi, xf, weights=bw)
    s2 = scale_s * scale_s
    for is_i, sh in enumerate(shifts):
        for m in range(int(aa.size)):
            a = complex(aa[m]) if is_c else float(aa[m])
            ims = (abs(float(np.imag(a))) if is_c else 0.0) * s2
            if float(np.real(a)) * s2 <= 1.5 and ims <= 2.0:
                df = (sh + scale_t * xi[:, None]) - scale_s * xf[None]
                kv = np.exp(-a * (df * df))
                if deriv:
                    kv = (-2.0 * a) * df * kv
                out[is_i, m] = (kv * wf[None]) @ lf.T
            else:
                for i in range(q):
                    out[is_i, m, i] = _integrate_1d_gaussian_row(
                        xi, bw, gxc, gwc, a, sh + scale_t * float(xi[i]),
                        scale_s, deriv=deriv,
                    )
    return out


def _build_1d_gaussian_matrices(
    q_order: int, alphas: np.ndarray, *, deriv: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact 1D box-integral matrices ``(G_0, G_{+1})`` on ``[-0.5, 0.5]``."""
    ms = build_1d_gaussian_mats(q_order, alphas, (0.0, 1.0), 1.0, 1.0, deriv=deriv)
    return np.ascontiguousarray(ms[0]), np.ascontiguousarray(ms[1])


def _pack_term_group(
    q: int, weights: np.ndarray, g0: np.ndarray, gp: np.ndarray, *,
    svd_tol: float, compress_offbox_svd: bool,
) -> _PackedTermGroup:
    """Pack ``(G_0, G_{+1})`` into parity blocks and compressed off-box factors."""
    is_c = np.iscomplexobj(weights) or np.iscomplexobj(g0)
    dt = np.complex128 if is_c else np.float64
    wa = np.ascontiguousarray(weights, dt)
    nm, qev, qod = int(wa.size), (q + 1) // 2, q // 2
    eb, ob = np.zeros((nm, qev, qev), dt), np.zeros((nm, qod, qod), dt)
    mode, rka, ou, ov, od = (np.zeros(nm, np.int32) for _ in range(5))
    uch, vch, dch = [], [], []
    uc = vc = dc = 0
    for m in range(nm):
        eb[m], ob[m] = _centrosymmetric_parity_blocks(g0[m])
        spn = float(np.linalg.norm(gp[m], 2))
        ref = max(float(np.linalg.norm(g0[m], 2)), spn, 1e-30)
        if spn <= svd_tol * ref:
            continue
        if compress_offbox_svd:
            um, sm, vhm = svd(gp[m], full_matrices=False)
            rk = int(np.sum(sm > svd_tol * ref))
            if rk == 0:
                continue
            if 2 * rk < q:
                ss = np.sqrt(sm[:rk])
                mode[m], rka[m], ou[m], ov[m] = 1, rk, uc, vc
                uch.append(np.ascontiguousarray(um[:, :rk] * ss[None], dt).ravel())
                vch.append(np.ascontiguousarray(ss[:, None] * vhm[:rk], dt).ravel())
                uc, vc = uc + q * rk, vc + rk * q
                continue
        mode[m], rka[m], od[m] = 2, q, dc
        dch.append(np.ascontiguousarray(gp[m], dt).ravel())
        dc += q * q
    emp = np.zeros(0, dt)
    out_f = tuple(
        np.ascontiguousarray(np.concatenate(xs), dt) if xs else emp
        for xs in (uch, vch, dch)
    )
    return _PackedTermGroup(
        is_c, q, qev, qod, nm, wa, np.ascontiguousarray(eb, dt),
        np.ascontiguousarray(ob, dt), mode, rka, ou, ov, od, *out_f,
    )


def _reweight_packed_group(
    base_grp: _PackedTermGroup, new_weights: np.ndarray
) -> _PackedTermGroup:
    """Return a zero-copy view of *base_grp* with updated *new_weights*."""
    dt = np.complex128 if base_grp.is_complex else np.float64
    return base_grp._replace(weights=np.ascontiguousarray(new_weights, dt))


@lru_cache(maxsize=64)
def _cached_unit_laplace_packed_group(
    dim: int, quad_order: int, tol: float, compress_offbox_svd: bool,
    cross_level_margin: bool = False,
) -> tuple[_PackedTermGroup, np.ndarray, np.ndarray]:
    """Cache unit-box 1D factors shared by Laplace and all Yukawa parameters."""
    grid = _unit_laplace_sog_grid(dim, quad_order, tol, cross_level_margin)
    g0, gp = _build_1d_gaussian_matrices(quad_order, grid.real_alphas)
    grp = _pack_term_group(
        quad_order, np.concatenate([grid.c_lo_lap, grid.w_mid_lap]), g0, gp,
        svd_tol=0.001 * tol, compress_offbox_svd=compress_offbox_svd,
    )
    d2e, d2o = _centrosymmetric_parity_blocks(_gl_second_derivative_1d(quad_order))
    return grp, d2e, d2o


def sog_native_c_available() -> bool:
    """Return ``True`` when the compiled Loopty Native-C SOG kernels are usable."""
    try:
        from volumential._runtime.native_c_backend import native_c_available
    except ImportError:
        return False
    return native_c_available()
