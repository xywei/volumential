# SPDX-License-Identifier: MIT
"""Pareto-optimal compiled C99+OpenMP+AVX2+FMA 3D volume potential engines.

Provides high-throughput, low-memory (``< 500 MB`` peak RSS even at
``tol = 1e-10`` on adaptive multi-scale octrees) 3D Laplace and Yukawa volume
potential evaluators across high polynomial orders ``q = 4..16``:

1. :class:`FastSOGList1Engine` — High-throughput batched C99 + OpenMP +
   AVX2/FMA separable Sum-of-Gaussians (SOG) List-1 engine built on
   :mod:`volumential.fmm.list1_sog_table`. Uses compiled C99 1D box-integral
   quadrature (``< 30 ms`` setup, KB storage), L1-blocked ``4x12`` register-
   blocked AVX2+FMA GEMM micro-kernels (with portable C99 and pure-NumPy
   fallbacks), even/odd parity folding, low-rank off-box SVD factors, dual
   mode-parallel / L2-tiled box-parallel 3-stage separable sweeps on both
   uniform grids and sparse adaptive octree levels, and zero-OOM 1D separable
   cross-level SOG evaluation for touching and leaf-to-leaf adaptive pairs.
2. :class:`VolumeOctree3D` — Lightweight pure-host uniform and 2:1-graded
   adaptive 3D octree with exact List-1 (same-level sparse 3-stage topology
   and cross-level ``Delta ell = +/-1``), List-2, and MAC-safe adaptive
   List-3/List-4 interaction builders.
3. :class:`FastSOGVolumeFMM` — Uniform and adaptive 3D Laplace/Yukawa box
   code pairing :class:`FastSOGList1Engine` (same-level and cross-level
   List-1) with zero-JIT compiled C99+OpenMP 6-cone exponential List-2 M2L
   and zero-storage adaptive List-3/List-4 (1D separable cross-level SOG +
   compiled C99+OpenMP MAC-safe M2P/P2L).
4. :class:`FastNativeBoxDMK` — Compiled C99 + OpenMP + AVX2/FMA 3D
   Dual-Space Multilevel Kernel-Splitting (Box-DMK) on uniform and 2:1-graded
   adaptive Gauss--Legendre trees with cached ``< 50 ms`` setup, streaming
   leaf-proxy memory management (zero leaf proxy array allocation), real
   even/odd parity-folded half-spectrum 3D plane-wave transforms, 3-stage
   separable colleague plane-wave shifts, and :class:`FastSOGList1Engine`
   local evaluation (zero List-3/List-4).
5. :func:`select_pareto_volume_config` — Automatic Pareto-frontier
   ``(solver, quad_order, max_leaf_level)`` selector for target accuracy
   tolerances ``tol = 1e-3..1e-10`` on smooth uniform and multi-scale
   adaptive 3D volume problems.
"""

from __future__ import annotations

import itertools
import math
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erf, erfc, erfcinv, erfcx, gammainc

from volumential.fmm.list1_sog_table import (
    SOGFlopReport,
    SOGKernelExpansion,
    SOGMemoryReport,
    _centrosymmetric_parity_blocks,
    _gl_second_derivative_1d,
    _pack_term_group,
    _PackedTermGroup,
    build_sog_kernel_expansion,
)
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)


#: Supported constant-coefficient 3D elliptic PDE kernel families.
ParetoKernelKind = Literal["laplace", "yukawa"]

#: Execution backend selector (``"auto"`` uses compiled C99+OpenMP+AVX2).
ParetoBackend = Literal["auto", "c", "numpy"]

#: Solver family selector for Pareto-frontier volume evaluation.
ParetoSolverKind = Literal["sog_fmm", "native_dmk"]

_INV_4PI: float = 1.0 / (4.0 * math.pi)
_MAX_C_Q: int = 64
_MAX_C_SH_P: int = 48

#: Canonical 1D cross-level positive center shifts (in coarser-box units).
CROSS_LEVEL_SHIFTS_POS: tuple[float, ...] = (0.25, 0.75, 1.25)

#: Full 1D cross-level center shifts ``(-1.25, -0.75, -0.25, 0.25, 0.75, 1.25)``.
CROSS_LEVEL_SHIFTS_ALL: tuple[float, ...] = (-1.25, -0.75, -0.25, 0.25, 0.75, 1.25)

#: Map from quarter-unit integer shift ``{-5,-3,-1,1,3,5}`` to shift table index.
_SHIFT_Q4_TO_IDX: dict[int, int] = {-5: 0, -3: 1, -1: 2, 1: 3, 3: 4, 5: 5}


# ---------------------------------------------------------------------------
# 1. Public Configuration, Timing, and Diagnostic Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FastSOGList1Timing:
    """Wall-clock timing and throughput metrics for :class:`FastSOGList1Engine`."""

    setup_s: float
    apply_s: float
    total_flops: int
    attained_gflops: float
    backend_used: str


@dataclass(frozen=True)
class ParetoVolumeTiming:
    """Stage timings, memory, and throughput breakdown for Pareto volume solvers."""

    setup_s: float
    near_s: float
    far_s: float
    cross_level_s: float
    total_s: float
    counted_flops: int
    attained_gflops: float
    peak_rss_mb: float
    n_boxes: int
    n_leaves: int
    n_dof: int


@dataclass(frozen=True)
class ParetoVolumeConfig:
    """Pareto-optimal solver, order, and tree-depth configuration."""

    solver: ParetoSolverKind
    quad_order: int
    min_leaf_level: int
    max_leaf_level: int
    tol: float
    adaptive: bool
    kernel: ParetoKernelKind
    kappa: float
    domain: tuple[float, float]
    rationale: str


# ---------------------------------------------------------------------------
# 2. Lazy Loopty Native-C / AOT Kernel Dispatch & Cached Table Helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def pareto_native_c_available() -> bool:
    """Return ``True`` if Loopty compiled Native-C / AOT kernels are available."""
    try:
        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        native_c_pareto_kernel("sog_accum_modes", "<f8", parallel=False)
        return True
    except Exception:
        return False


def _as_ro_i32(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous, read-only ``int32`` copy for cached Loopty checks."""
    out = np.ascontiguousarray(arr, dtype=np.int32).copy()
    out.setflags(write=False)
    return out


def _as_ro_f64(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous, read-only ``float64`` copy for cached Loopty checks."""
    out = np.ascontiguousarray(arr, dtype=np.float64).copy()
    out.setflags(write=False)
    return out


_SplitNbrAxis = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]


def _split_nbr_table(nbr: np.ndarray) -> _SplitNbrAxis:
    """Split ``(n_dst, 3)`` neighbor table into ``Fin`` indices and 0/1 masks."""
    p_m = nbr[:, 0] >= 0
    s_m = nbr[:, 1] >= 0
    n_m = nbr[:, 2] >= 0
    p_idx = _as_ro_i32(np.where(p_m, nbr[:, 0], 0))
    s_idx = _as_ro_i32(np.where(s_m, nbr[:, 1], 0))
    n_idx = _as_ro_i32(np.where(n_m, nbr[:, 2], 0))
    p_sc = _as_ro_f64(p_m.astype(np.float64))
    s_sc = _as_ro_f64(s_m.astype(np.float64))
    n_sc = _as_ro_f64(n_m.astype(np.float64))
    return p_idx, p_sc, s_idx, s_sc, n_idx, n_sc


_SPLIT_TOPO_CACHE: dict[
    int,
    tuple[_SplitNbrAxis, _SplitNbrAxis, _SplitNbrAxis],
] = {}


def _get_split_topo(
    topology: SparseSweepTopology,
) -> tuple[_SplitNbrAxis, _SplitNbrAxis, _SplitNbrAxis]:
    """Return cached read-only split ``(x, y, z)`` neighbor tables for *topology*."""
    key = id(topology)
    cached = _SPLIT_TOPO_CACHE.get(key)
    if cached is not None:
        return cached
    tables = (
        _split_nbr_table(topology.x_nbr),
        _split_nbr_table(topology.y_nbr),
        _split_nbr_table(topology.z_nbr),
    )
    _SPLIT_TOPO_CACHE[key] = tables
    weakref.finalize(topology, _SPLIT_TOPO_CACHE.pop, key, None)
    return tables


def _build_sh_2d_tables(
    order: int,
    a_nm: np.ndarray,
    b_nm: np.ndarray,
    sec_c: np.ndarray,
    sub_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack flat 1D Schmidt recurrence tables into dense 2D Loopty lookup tables."""
    p = int(order)
    a_mat = np.zeros((p + 1, p + 1), dtype=np.float64)
    b_mat = np.zeros((p + 1, p + 1), dtype=np.float64)
    sh_cos = np.zeros((p + 1, p + 1), dtype=np.int32)
    sh_sin = np.zeros((p + 1, p + 1), dtype=np.int32)
    for m in range(p):
        a_mat[m + 1, m] = float(sub_c[m])
    for n in range(p + 1):
        sh_cos[n, 0] = n * n
        for m in range(1, n + 1):
            sh_cos[n, m] = n * n + 2 * m - 1
            sh_sin[n, m] = n * n + 2 * m
        for m in range(n - 1):
            idx_ab = n * (n + 1) + m
            a_mat[n, m] = float(a_nm[idx_ab])
            b_mat[n, m] = float(b_nm[idx_ab])
    sec_shift = np.ascontiguousarray(sec_c[1 : p + 1], dtype=np.float64)
    return (
        _as_ro_f64(a_mat),
        _as_ro_f64(b_mat),
        _as_ro_f64(sec_shift),
        _as_ro_i32(sh_cos),
        _as_ro_i32(sh_sin),
    )


def _read_vmhwm_mb() -> float:
    """Read Linux process peak resident set size (``VmHWM``) in MiB."""
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    return float(parts[1]) / 1024.0
    except OSError:
        pass
    try:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# 3. Sparse 3-Stage Separable Topology Builder (Uniform & Adaptive)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SparseSweepTopology:
    """Exact 3-stage separable ``X -> Y -> Z`` topology for a level's boxes.

    For any set of active boxes :math:`S_0` at a given tree level, constructs
    minimal intermediate box sets :math:`S_1, S_2` and neighbor index tables
    ``x_nbr (|S1|, 3)``, ``y_nbr (|S2|, 3)``, ``z_nbr (|S0|, 3)`` so a 3-stage
    separable sweep produces the exact same result as summing over all
    colleague pairs :math:`(t, s) \\in S_0 \\times S_0` with
    :math:`\\|t - s\\|_\\infty \\le 1` — with zero missed diagonal pairs and
    zero dense grid allocation.
    """

    n_s0: int
    n_s1: int
    n_s2: int
    x_nbr: np.ndarray  # (n_s1, 3) int32
    y_nbr: np.ndarray  # (n_s2, 3) int32
    z_nbr: np.ndarray  # (n_s0, 3) int32


def build_uniform_sweep_topology(
    nx: int, ny: int, nz: int, *, periodic: bool = False
) -> SparseSweepTopology:
    """Build the 3-stage separable topology for a uniform ``(nx, ny, nz)`` grid."""
    n_b = nx * ny * nz
    ar_x = np.arange(nx, dtype=np.int32)
    ar_y = np.arange(ny, dtype=np.int32)
    ar_z = np.arange(nz, dtype=np.int32)
    bx, by, bz = np.meshgrid(ar_x, ar_y, ar_z, indexing="ij")
    bx_f = bx.ravel()
    by_f = by.ravel()
    bz_f = bz.ravel()
    nyz = ny * nz
    self_id = np.arange(n_b, dtype=np.int32)

    def _axis_nbr(coord: np.ndarray, dim_n: int, stride: int) -> np.ndarray:
        out = np.empty((n_b, 3), dtype=np.int32)
        prev_c = coord - 1
        next_c = coord + 1
        if periodic:
            prev_c = np.where(prev_c < 0, dim_n - 1, prev_c)
            next_c = np.where(next_c >= dim_n, 0, next_c)
            out[:, 0] = self_id + (prev_c - coord) * stride
            out[:, 1] = self_id
            out[:, 2] = self_id + (next_c - coord) * stride
        else:
            out[:, 0] = np.where(prev_c >= 0, self_id - stride, -1)
            out[:, 1] = self_id
            out[:, 2] = np.where(next_c < dim_n, self_id + stride, -1)
        return np.ascontiguousarray(out, dtype=np.int32)

    return SparseSweepTopology(
        n_s0=n_b,
        n_s1=n_b,
        n_s2=n_b,
        x_nbr=_axis_nbr(bx_f, nx, nyz),
        y_nbr=_axis_nbr(by_f, ny, nz),
        z_nbr=_axis_nbr(bz_f, nz, 1),
    )


def build_sparse_sweep_topology(coords: np.ndarray) -> SparseSweepTopology:
    """Build exact 3-stage separable topology for arbitrary integer box *coords*.

    :arg coords: Integer array of shape ``(n_boxes, 3)`` with distinct
        ``(ix, iy, iz)`` box coordinates at a single octree level.
    :returns: :class:`SparseSweepTopology` with exact colleague path coverage.
    """
    pts = np.ascontiguousarray(coords, dtype=np.int64)
    n0 = int(pts.shape[0])
    if n0 == 0:
        empty = np.zeros((0, 3), dtype=np.int32)
        return SparseSweepTopology(0, 0, 0, empty, empty, empty)

    s0_map: dict[tuple[int, int, int], int] = {
        (int(pts[i, 0]), int(pts[i, 1]), int(pts[i, 2])): i for i in range(n0)
    }

    # S2: all (tx, ty, tz + dz) needed by Z-sweep into S0
    s2_map: dict[tuple[int, int, int], int] = {}
    s2_coords: list[tuple[int, int, int]] = []
    # Also track which (tx, ty, sz) actually receive nonzero input from S1:
    # A point (px, py, pz) in S2 is active iff there exists s in S0 with
    # |s_x - px| <= 1, |s_y - py| <= 1, s_z == pz.
    s1_map: dict[tuple[int, int, int], int] = {}
    s1_coords: list[tuple[int, int, int]] = []

    z_nbr = np.full((n0, 3), -1, dtype=np.int32)
    for ti in range(n0):
        tx, ty, tz = int(pts[ti, 0]), int(pts[ti, 1]), int(pts[ti, 2])
        for slot_z, dz in enumerate((-1, 0, 1)):
            sz = tz + dz
            # Check if any source exists at (tx + dx, ty + dy, sz)
            has_src_for_p2 = False
            for dy in (-1, 0, 1):
                sy = ty + dy
                for dx in (-1, 0, 1):
                    if (tx + dx, sy, sz) in s0_map:
                        has_src_for_p2 = True
                        break
                if has_src_for_p2:
                    break
            if not has_src_for_p2:
                continue
            key2 = (tx, ty, sz)
            id2 = s2_map.get(key2)
            if id2 is None:
                id2 = len(s2_coords)
                s2_map[key2] = id2
                s2_coords.append(key2)
            z_nbr[ti, slot_z] = id2

    n2 = len(s2_coords)
    y_nbr = np.full((n2, 3), -1, dtype=np.int32)
    for i2, (px, py, pz) in enumerate(s2_coords):
        for slot_y, dy in enumerate((-1, 0, 1)):
            sy = py + dy
            has_src_for_p1 = False
            for dx in (-1, 0, 1):
                if (px + dx, sy, pz) in s0_map:
                    has_src_for_p1 = True
                    break
            if not has_src_for_p1:
                continue
            key1 = (px, sy, pz)
            id1 = s1_map.get(key1)
            if id1 is None:
                id1 = len(s1_coords)
                s1_map[key1] = id1
                s1_coords.append(key1)
            y_nbr[i2, slot_y] = id1

    n1 = len(s1_coords)
    x_nbr = np.full((n1, 3), -1, dtype=np.int32)
    for i1, (px, py, pz) in enumerate(s1_coords):
        for slot_x, dx in enumerate((-1, 0, 1)):
            sid = s0_map.get((px + dx, py, pz))
            if sid is not None:
                x_nbr[i1, slot_x] = sid

    return SparseSweepTopology(
        n_s0=n0,
        n_s1=n1,
        n_s2=n2,
        x_nbr=np.ascontiguousarray(x_nbr, dtype=np.int32),
        y_nbr=np.ascontiguousarray(y_nbr, dtype=np.int32),
        z_nbr=np.ascontiguousarray(z_nbr, dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# 4. Fast Cached 1D Gaussian Matrix Builder & FastSOGList1Engine
# ---------------------------------------------------------------------------


def _build_1d_gauss_mats_fast(
    q: int,
    alphas: np.ndarray,
    shifts: tuple[float, ...],
    scale_t: float,
    scale_s: float,
    *,
    use_c: bool = True,
) -> np.ndarray:
    """Build 1D Gaussian box-integral matrices ``(n_shifts, n_alphas, q, q)``."""
    al_arr = np.ascontiguousarray(alphas, dtype=np.float64)
    sh_arr = np.ascontiguousarray(shifts, dtype=np.float64)
    n_s = int(sh_arr.size)
    n_a = int(al_arr.size)
    out = np.zeros((n_s, n_a, q, q), dtype=np.float64)
    if n_s == 0 or n_a == 0:
        return out

    xi_raw, _ = leggauss(q)
    xi = np.ascontiguousarray(0.5 * xi_raw, dtype=np.float64)
    bw = np.ascontiguousarray(barycentric_lagrange_weights(xi), dtype=np.float64)
    n_gl = max(24, 2 * q + 10)
    gx, gw = leggauss(n_gl)
    gx_c = np.ascontiguousarray(gx, dtype=np.float64)
    gw_c = np.ascontiguousarray(gw, dtype=np.float64)

    if use_c and q <= _MAX_C_Q and pareto_native_c_available():
        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        kern = native_c_pareto_kernel(
            "build_1d_gauss_mats", "<f8", parallel=(n_s > 1)
        )
        kern(
            al_arr,
            sh_arr,
            float(scale_t),
            float(scale_s),
            xi,
            bw,
            gx_c,
            gw_c,
            out,
        )
        return out

    # Pure-NumPy fallback
    for is_idx, sh in enumerate(shifts):
        for m in range(n_a):
            alpha = float(al_arr[m])
            eff_a = alpha * scale_s * scale_s
            sigma = (1.0 / math.sqrt(eff_a)) if eff_a > 1.0e-12 else 1.0e6
            r_cut = 6.5 * sigma
            for i in range(q):
                c_y = (sh + scale_t * float(xi[i])) / scale_s
                lo = max(-0.5, c_y - r_cut)
                hi = min(0.5, c_y + r_cut)
                if hi <= lo:
                    continue
                cuts = [lo]
                if eff_a > 1.5:
                    for p_cut in (c_y - 2.0 * sigma, c_y, c_y + 2.0 * sigma):
                        if lo < p_cut < hi:
                            cuts.append(p_cut)
                cuts.append(hi)
                a_arr = np.asarray(cuts[:-1], dtype=np.float64)
                b_arr = np.asarray(cuts[1:], dtype=np.float64)
                mid = 0.5 * (a_arr + b_arr)[:, None]
                half = 0.5 * (b_arr - a_arr)[:, None]
                y_q = (mid + half * gx_c[None, :]).ravel()
                w_q = (half * gw_c[None, :]).ravel() * scale_s
                diff = (sh + scale_t * float(xi[i])) - scale_s * y_q
                g_val = np.exp(-alpha * (diff * diff))
                l_vals = evaluate_lagrange_basis_1d_all(xi, y_q, weights=bw)
                out[is_idx, m, i, :] = l_vals @ (g_val * w_q)
    return out


@lru_cache(maxsize=64)
def _build_cached_sog_expansion(
    kernel: ParetoKernelKind,
    param_q: float,
    quad_order: int,
    tol: float,
    cross_level_margin: bool,
) -> SOGKernelExpansion:
    """Cached SOG kernel expansion on unit box ``h = 1.0``.

    When *cross_level_margin* is ``True``, extends ``t_max`` by ``2x`` so the
    large-:math:`\\alpha` tail also vanishes before the nearest face of a
    half-width fine box touching a unit coarse box.
    """
    exp = build_sog_kernel_expansion(
        kernel, param_q, quad_order, box_extent=1.0, tol=tol
    )
    if not cross_level_margin:
        return exp
    # Extend upper k_max by ceil(log(2) / h_s) for half-size fine boxes
    h_s = exp.h_s
    extra_k = math.ceil(math.log(2.0) / h_s)
    k_cur = round(math.log(exp.t_max) / h_s)
    ks_ext = np.arange(k_cur + 1, k_cur + extra_k + 1, dtype=np.float64)
    t_ext = np.exp(ks_ext * h_s)
    a_ext = t_ext * t_ext
    if kernel == "laplace":
        w_ext = (h_s * t_ext) / (2.0 * math.pi**1.5)
        s_next = (k_cur + extra_k + 1) * h_s
        c0 = 0.5 * h_s * math.exp(-2.0 * s_next) / (1.0 - math.exp(-2.0 * h_s))
        c1 = 0.125 * h_s * math.exp(-4.0 * s_next) / (1.0 - math.exp(-4.0 * h_s))
        c2 = (
            (1.0 / 64.0)
            * h_s
            * math.exp(-6.0 * s_next)
            / (1.0 - math.exp(-6.0 * h_s))
        )
    else:
        w_ext = (
            (h_s * t_ext)
            * np.exp(-0.25 * (param_q * param_q) / a_ext)
            / (2.0 * math.pi**1.5)
        )
        k_hi = np.arange(
            k_cur + extra_k + 1, k_cur + extra_k + 221, dtype=np.float64
        )
        t_hi = np.exp(k_hi * h_s)
        a_hi = t_hi * t_hi
        w_hi = (
            (h_s * t_hi)
            * np.exp(-0.25 * (param_q * param_q) / a_hi)
            / (2.0 * math.pi**1.5)
        )
        m_base = w_hi * (math.pi / a_hi) ** 1.5
        c0 = float(np.sum(m_base))
        c1 = float(np.sum(m_base / (4.0 * a_hi)))
        c2 = float(np.sum(m_base / (32.0 * a_hi * a_hi)))
    return SOGKernelExpansion(
        real_weights=np.ascontiguousarray(
            np.concatenate([exp.real_weights, w_ext]), dtype=np.float64
        ),
        real_alphas=np.ascontiguousarray(
            np.concatenate([exp.real_alphas, a_ext]), dtype=np.float64
        ),
        complex_weights=exp.complex_weights,
        complex_alphas=exp.complex_alphas,
        tail_moments=(c0, c1, c2),
        h_s=h_s,
        t_max=math.exp((k_cur + extra_k) * h_s),
    )


def _build_dmk_local_sog_expansion(
    quad_order: int,
    sigma_over_b: float,
    kappa_b: float,
    tol: float,
    *,
    cross_level_margin: bool = False,
) -> SOGKernelExpansion:
    """Build compact SOG expansion for DMK local residual :math:`G_{\\mathrm{loc}}`.

    Discretizes :math:`G_{\\mathrm{loc}}(r; \\sigma) = \\int_0^{\\sigma^2/2}
    (4\\pi t)^{-3/2} e^{-r^2/(4t) - \\kappa^2 t} dt` on a unit box ``b = 1``
    using log-scale Gauss--Legendre quadrature over :math:`[t_{\\min}, \\sigma^2/2]`
    plus exact analytic heat-semigroup tail moments ``(c0, c1, c2)`` over
    :math:`(0, t_{\\min}]`.
    """
    q = int(quad_order)
    xi_raw, _ = leggauss(q)
    d_bdy = 0.5 * (1.0 - float(xi_raw[-1]))
    if cross_level_margin:
        d_bdy *= 0.5
    x_cut = math.sqrt(math.log(25.0 / tol))
    t_max_inv = max(1.6 * x_cut / d_bdy, 50.0 * q)
    t_min = 0.25 / (t_max_inv * t_max_inv)
    t_max = 0.5 * sigma_over_b * sigma_over_b
    if kappa_b > 0.0:
        t_max = min(t_max, math.log(100.0 / tol) / (kappa_b * kappa_b))
    t_min = min(t_min, t_max)

    # Exact heat-semigroup tail moments on (0, t_min]
    if kappa_b == 0.0:
        c0 = t_min
        c1 = 0.5 * t_min * t_min
        c2 = (t_min**3) / 6.0
    else:
        lam2 = kappa_b * kappa_b
        z = lam2 * t_min
        if z >= 1.0e-3:
            c0 = float(gammainc(1, z)) / lam2
            c1 = float(gammainc(2, z)) / (lam2 * lam2)
            c2 = float(gammainc(3, z)) / (lam2 * lam2 * lam2)
        else:
            ux, uw = leggauss(24)
            u = 0.5 * (ux + 1.0)
            w = 0.5 * uw
            dec = np.exp(-z * u)
            c0 = t_min * float(np.sum(w * dec))
            c1 = (t_min**2) * float(np.sum(w * u * dec))
            c2 = 0.5 * (t_min**3) * float(np.sum(w * (u * u) * dec))

    if t_max <= t_min * (1.0 + 1.0e-12):
        return SOGKernelExpansion(
            real_weights=np.zeros(0, dtype=np.float64),
            real_alphas=np.zeros(0, dtype=np.float64),
            complex_weights=np.zeros(0, dtype=np.complex128),
            complex_alphas=np.zeros(0, dtype=np.complex128),
            tail_moments=(c0, c1, c2),
            h_s=0.0,
            t_max=1.0 / math.sqrt(max(4.0 * t_min, 1.0e-300)),
        )

    s_min = math.log(t_min)
    s_max = math.log(t_max)
    pref = (4.0 * math.pi) ** (-1.5)
    r_test = np.concatenate([[0.0], np.geomspace(1.0e-4, 2.5, 140)])
    r_vol_w = 4.0 * math.pi * (r_test * r_test)

    def _rule(m_c: int) -> tuple[np.ndarray, np.ndarray]:
        sx, sw = leggauss(m_c)
        s = 0.5 * (s_max - s_min) * sx + 0.5 * (s_max + s_min)
        t = np.exp(s)
        alphas = 0.25 / t
        weights = pref * (0.5 * (s_max - s_min) * sw) * (t ** (-0.5))
        if kappa_b > 0.0:
            weights = weights * np.exp(-(kappa_b * kappa_b) * t)
        return alphas, weights

    a_ref, w_ref = _rule(112)
    val_ref = w_ref @ np.exp(-np.outer(a_ref, r_test * r_test))
    vn = max(float(np.trapezoid(val_ref * r_vol_w, r_test)), 1.0e-300)

    chosen_a, chosen_w = a_ref, w_ref
    for m_c in range(8, 81, 2):
        ac, wc = _rule(m_c)
        val_c = wc @ np.exp(-np.outer(ac, r_test * r_test))
        diff = np.abs(val_c - val_ref)
        err = max(
            float(np.trapezoid(diff * r_vol_w, r_test)) / vn,
            float(np.max(diff * r_vol_w * r_test)) / vn,
        )
        if err <= 0.05 * tol:
            chosen_a, chosen_w = ac, wc
            break

    return SOGKernelExpansion(
        real_weights=np.ascontiguousarray(chosen_w, dtype=np.float64),
        real_alphas=np.ascontiguousarray(chosen_a, dtype=np.float64),
        complex_weights=np.zeros(0, dtype=np.complex128),
        complex_alphas=np.zeros(0, dtype=np.complex128),
        tail_moments=(c0, c1, c2),
        h_s=(s_max - s_min) / max(int(chosen_a.size), 1),
        t_max=1.0 / math.sqrt(max(4.0 * t_min, 1.0e-300)),
    )


@lru_cache(maxsize=64)
def _build_cached_packed_sog_group(
    kernel: ParetoKernelKind,
    param_unit: float,
    quad_order: int,
    tol: float,
    compress_offbox_svd: bool,
    cross_level_margin: bool,
) -> tuple[SOGKernelExpansion, _PackedTermGroup, np.ndarray, np.ndarray]:
    """Cached unit-box SOG expansion, packed 1D factors, and parity ``D2``."""
    unit_exp = _build_cached_sog_expansion(
        kernel, param_unit, quad_order, tol, cross_level_margin
    )
    mats_same = _build_1d_gauss_mats_fast(
        quad_order, unit_exp.real_alphas, (0.0, 1.0), 1.0, 1.0
    )
    grp = _pack_term_group(
        quad_order,
        unit_exp.real_weights,
        mats_same[0],
        mats_same[1],
        svd_tol=0.001 * tol,
        compress_offbox_svd=compress_offbox_svd,
    )
    d2 = _gl_second_derivative_1d(quad_order)
    d2_e, d2_o = _centrosymmetric_parity_blocks(d2)
    return unit_exp, grp, d2_e, d2_o


class FastSOGList1Engine:
    """High-throughput batched C99+OpenMP+AVX2+FMA separable SOG List-1 engine.

    Supports arbitrary high Gauss--Legendre orders ``q = 4, 6, 8, 10, 12, 16``
    (any ``q >= 2``) for 3D Laplace and Yukawa kernels with ``< 30 ms`` setup
    and KB-scale 1D factor storage, operating on both uniform 3D box grids and
    sparse adaptive octree levels as well as cross-level ``Delta ell = +/-1``
    adaptive pairs.
    """

    def __init__(
        self,
        quad_order: int,
        *,
        kernel: ParetoKernelKind = "laplace",
        kappa: float = 0.0,
        box_extent: float = 1.0,
        tol: float = 1.0e-10,
        compress_offbox_svd: bool = True,
        cross_level: bool = False,
        custom_expansion: SOGKernelExpansion | None = None,
    ) -> None:
        t0 = time.perf_counter()
        q = int(quad_order)
        if isinstance(quad_order, bool) or q < 2:
            raise ValueError(
                f"quad_order must be an integer >= 2, got {quad_order!r}"
            )
        kind = str(kernel).lower().strip()
        if kind not in ("laplace", "yukawa"):
            raise ValueError(
                f"FastSOGList1Engine supports 'laplace' or 'yukawa', got {kernel!r}"
            )
        kap = float(kappa)
        if kind == "laplace" and kap != 0.0:
            raise ValueError(f"laplace kernel requires kappa=0.0, got {kappa!r}")
        if kind == "yukawa" and (not math.isfinite(kap) or kap <= 0.0):
            raise ValueError(f"yukawa kernel requires kappa > 0, got {kappa!r}")
        h = float(box_extent)
        if not math.isfinite(h) or h <= 0.0:
            raise ValueError(f"box_extent must be positive, got {box_extent!r}")
        tol_f = float(tol)
        if not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0):
            raise ValueError(f"tol must lie in (0, 1), got {tol!r}")

        self.quad_order: int = q
        self.n_q: int = q**3
        self.kernel: ParetoKernelKind = "laplace" if kind == "laplace" else "yukawa"
        self.kappa: float = kap
        self.box_extent: float = h
        self.tol: float = tol_f
        self.compress_offbox_svd: bool = bool(compress_offbox_svd)

        if custom_expansion is not None:
            unit_exp = custom_expansion
            mats_same = _build_1d_gauss_mats_fast(
                q, unit_exp.real_alphas, (0.0, 1.0), 1.0, 1.0
            )
            unit_grp = _pack_term_group(
                q,
                unit_exp.real_weights,
                mats_same[0],
                mats_same[1],
                svd_tol=0.001 * tol_f,
                compress_offbox_svd=self.compress_offbox_svd,
            )
            d2 = _gl_second_derivative_1d(q)
            self._d2_e, self._d2_o = _centrosymmetric_parity_blocks(d2)
        else:
            param_unit = round(kap * h, 12) if self.kernel == "yukawa" else 0.0
            unit_exp, unit_grp, self._d2_e, self._d2_o = (
                _build_cached_packed_sog_group(
                    self.kernel,
                    param_unit,
                    q,
                    tol_f,
                    self.compress_offbox_svd,
                    bool(cross_level),
                )
            )
        self.unit_expansion: SOGKernelExpansion = unit_exp
        h2 = h * h
        self.expansion: SOGKernelExpansion = SOGKernelExpansion(
            real_weights=np.ascontiguousarray(
                h2 * unit_exp.real_weights, dtype=np.float64
            ),
            real_alphas=unit_exp.real_alphas,
            complex_weights=unit_exp.complex_weights,
            complex_alphas=unit_exp.complex_alphas,
            tail_moments=(
                h2 * unit_exp.tail_moments[0],
                h2 * unit_exp.tail_moments[1],
                h2 * unit_exp.tail_moments[2],
            ),
            h_s=unit_exp.h_s,
            t_max=unit_exp.t_max,
        )
        self._group: _PackedTermGroup = (
            unit_grp
            if h2 == 1.0
            else _PackedTermGroup(
                is_complex=unit_grp.is_complex,
                q=unit_grp.q,
                q_ev=unit_grp.q_ev,
                q_od=unit_grp.q_od,
                n_terms=unit_grp.n_terms,
                weights=np.ascontiguousarray(
                    h2 * unit_grp.weights, dtype=np.float64
                ),
                e_blocks=unit_grp.e_blocks,
                o_blocks=unit_grp.o_blocks,
                off_mode=unit_grp.off_mode,
                off_rank=unit_grp.off_rank,
                off_u_pos=unit_grp.off_u_pos,
                off_v_pos=unit_grp.off_v_pos,
                off_d_pos=unit_grp.off_d_pos,
                u_flat=unit_grp.u_flat,
                v_flat=unit_grp.v_flat,
                d_flat=unit_grp.d_flat,
            )
        )

        # Optional cross-level 1D tables (c2f and f2c) built lazily or upfront
        self._cross_c2f_mats: np.ndarray | None = None
        self._cross_c2f_act: np.ndarray | None = None
        self._cross_f2c_mats: np.ndarray | None = None
        self._cross_f2c_act: np.ndarray | None = None
        self._loopty_sog_groups: dict[str, Any] | None = None
        self._sog_ws_cache: dict[
            tuple[int, int, int],
            tuple[np.ndarray, np.ndarray],
        ] = {}
        if cross_level:
            self._ensure_cross_level_tables()

        self.setup_time_s: float = time.perf_counter() - t0
        self.last_timing: FastSOGList1Timing | None = None

    def _ensure_cross_level_tables(self) -> None:
        """Build 1D cross-level Gaussian tables ``(6, M, q, q)`` for c2f and f2c."""
        if self._cross_c2f_mats is not None:
            return
        q = self.quad_order
        alphas = self.unit_expansion.real_alphas
        n_m = int(alphas.size)
        # Positive shifts (+0.25, +0.75, +1.25); negative shifts by exact reversal!
        c2f_pos = _build_1d_gauss_mats_fast(
            q, alphas, CROSS_LEVEL_SHIFTS_POS, 0.5, 1.0
        )  # (3, M, q, q)
        f2c_pos = _build_1d_gauss_mats_fast(
            q, alphas, CROSS_LEVEL_SHIFTS_POS, 1.0, 0.5
        )  # (3, M, q, q)

        def _mirror_6(pos_mats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            full = np.empty((6, n_m, q, q), dtype=np.float64)
            # Indices: 0:-1.25, 1:-0.75, 2:-0.25, 3:+0.25, 4:+0.75, 5:+1.25
            full[3] = pos_mats[0]
            full[4] = pos_mats[1]
            full[5] = pos_mats[2]
            full[2] = pos_mats[0, :, ::-1, ::-1]
            full[1] = pos_mats[1, :, ::-1, ::-1]
            full[0] = pos_mats[2, :, ::-1, ::-1]
            max_abs = np.max(np.abs(full), axis=(2, 3))  # (6, M)
            ref_m = np.maximum(np.max(max_abs, axis=0), 1.0e-30)
            act = (max_abs > (1.0e-3 * self.tol) * ref_m[None, :]).astype(np.uint8)
            return np.ascontiguousarray(full), np.ascontiguousarray(act)

        self._cross_c2f_mats, self._cross_c2f_act = _mirror_6(c2f_pos)
        self._cross_f2c_mats, self._cross_f2c_act = _mirror_6(f2c_pos)

    @property
    def n_terms(self) -> int:
        """Total number of real Gaussian terms in this engine."""
        return self._group.n_terms

    def memory_report(self) -> SOGMemoryReport:
        """Return exact storage metrics for this SOG engine vs dense tables."""
        dense_one = self.n_q * self.n_q * 8
        tail_bytes = int(self._d2_e.nbytes + self._d2_o.nbytes) + 24
        alpha_bytes = int(self.expansion.real_alphas.nbytes)
        cross_bytes = 0
        if self._cross_c2f_mats is not None and self._cross_f2c_mats is not None:
            cross_bytes = int(
                self._cross_c2f_mats.nbytes + self._cross_f2c_mats.nbytes
            )
        total_bytes = self._group.nbytes + alpha_bytes + tail_bytes + cross_bytes
        return SOGMemoryReport(
            quad_order=self.quad_order,
            n_q=self.n_q,
            n_terms=self.n_terms,
            n_real_terms=self.n_terms,
            n_complex_terms=0,
            n_coupled_terms=self._group.n_coupled,
            n_self_only_terms=self._group.n_self_only,
            sog_real_scalars=total_bytes // 8,
            sog_storage_scalars=total_bytes // 8,
            sog_total_bytes=total_bytes,
            dense_26_neighbors_bytes=26 * dense_one,
            dense_all_27_bytes=27 * dense_one,
            total_compression_ratio=(27 * dense_one) / max(total_bytes, 1),
        )

    def flop_report(self) -> SOGFlopReport:
        """Return exact counted real FLOPs per box for 3-stage separable apply."""
        q = self.quad_order
        q2 = q * q
        q3 = q2 * q
        q_ev = (q + 1) // 2
        q_od = q // 2
        parity_fma = q_ev * q_ev + q_od * q_od
        parity_add = 4 * q_od
        acc = 0
        grp = self._group
        for m in range(grp.n_terms):
            axis_fma = q2 * parity_fma
            mode = int(grp.off_mode[m])
            if mode == 1:
                r = int(grp.off_rank[m])
                axis_fma += 2 * q2 * (2 * r * q)
            elif mode == 2:
                axis_fma += 2 * q2 * q2
            acc += (3 * axis_fma + q3) * 2 + (3 * q2 * parity_add)

        c0, c1, c2 = self.expansion.tail_moments
        tail_fma = 0
        tail_add = 0
        if c0 != 0.0:
            tail_fma += q3
        if c1 != 0.0 or c2 != 0.0:
            tail_fma += 3 * q2 * parity_fma + q3
            tail_add += 3 * q2 * parity_add + 2 * q3
        if c2 != 0.0:
            tail_fma += 3 * q2 * parity_fma + q3
            tail_add += 3 * q2 * parity_add + 2 * q3
        tail_flops = 2 * tail_fma + tail_add
        total_flops = acc + tail_flops
        dense_27 = 27 * q3 * q3 * 2
        return SOGFlopReport(
            quad_order=q,
            n_terms=self.n_terms,
            n_coupled_terms=grp.n_coupled,
            n_self_only_terms=grp.n_self_only,
            real_flops_per_box=acc,
            tail_flops_per_box=tail_flops,
            total_flops_per_box=total_flops,
            dense_27_flops_per_box=dense_27,
            flops_speedup_vs_dense=dense_27 / max(total_flops, 1),
        )

    def _apply_1d_axis_last_numpy(
        self, m: int, delta_axis: int, arr: np.ndarray
    ) -> np.ndarray | None:
        """Apply mode *m* along the last axis in pure NumPy."""
        grp = self._group
        q = self.quad_order
        if delta_axis == 0:
            q_half = q // 2
            e_blk = grp.e_blocks[m]
            o_blk = grp.o_blocks[m]
            out = np.empty_like(arr)
            lo = arr[..., :q_half]
            hi = arr[..., q - 1 : q - 1 - q_half : -1]
            ve_head = lo + hi
            vo = lo - hi
            ve = (
                np.concatenate([ve_head, arr[..., q_half : q_half + 1]], axis=-1)
                if (q & 1)
                else ve_head
            )
            ye = ve @ e_blk.T
            yo = vo @ o_blk.T
            out[..., :q_half] = ye[..., :q_half] + yo
            out[..., q - 1 : q - 1 - q_half : -1] = ye[..., :q_half] - yo
            if q & 1:
                out[..., q_half] = ye[..., q_half]
            return out

        mode = int(grp.off_mode[m])
        if mode == 0:
            return None
        if mode == 1:
            r = int(grp.off_rank[m])
            u_pos = int(grp.off_u_pos[m])
            v_pos = int(grp.off_v_pos[m])
            u_m = grp.u_flat[u_pos : u_pos + q * r].reshape(q, r)
            v_m = grp.v_flat[v_pos : v_pos + r * q].reshape(r, q)
            if delta_axis > 0:
                return (arr @ v_m.T) @ u_m.T
            return (arr[..., ::-1] @ v_m.T) @ u_m[::-1, :].T

        d_pos = int(grp.off_d_pos[m])
        gp = grp.d_flat[d_pos : d_pos + q * q].reshape(q, q)
        if delta_axis > 0:
            return arr @ gp.T
        return arr @ gp[::-1, ::-1].T

    def _apply_laplacian_numpy(self, f_boxes: np.ndarray) -> np.ndarray:
        """Apply exact 3D box Laplacian via parity-folded ``D2`` in NumPy."""
        q = self.quad_order
        q_half = q // 2

        def _d2_last(a: np.ndarray) -> np.ndarray:
            out = np.empty_like(a)
            lo = a[..., :q_half]
            hi = a[..., q - 1 : q - 1 - q_half : -1]
            ve_h = lo + hi
            vo = lo - hi
            ve = (
                np.concatenate([ve_h, a[..., q_half : q_half + 1]], axis=-1)
                if (q & 1)
                else ve_h
            )
            ye = ve @ self._d2_e.T
            yo = vo @ self._d2_o.T
            out[..., :q_half] = ye[..., :q_half] + yo
            out[..., q - 1 : q - 1 - q_half : -1] = ye[..., :q_half] - yo
            if q & 1:
                out[..., q_half] = ye[..., q_half]
            return out

        f3 = f_boxes.reshape(-1, q, q, q)
        lz = _d2_last(f3)
        ly = np.swapaxes(_d2_last(np.swapaxes(f3, -2, -1)), -2, -1)
        lx = np.swapaxes(_d2_last(np.swapaxes(f3, -3, -1)), -3, -1)
        return (lx + ly + lz).reshape(f_boxes.shape)

    def _apply_sparse_numpy(
        self,
        topology: SparseSweepTopology,
        f_s0: np.ndarray,
        out_s0: np.ndarray,
        *,
        out_scale: float = 1.0,
    ) -> None:
        """Pure-NumPy exact reference for sparse 3-stage separable SOG sweep."""
        q = self.quad_order
        n0, n1, n2 = topology.n_s0, topology.n_s1, topology.n_s2
        if n0 == 0:
            return
        f4 = f_s0.reshape(n0, q, q, q)
        acc = np.zeros((n0, q, q, q), dtype=np.float64)

        c0, c1, c2 = self.expansion.tail_moments
        if c0 != 0.0:
            acc += c0 * f4
        if c1 != 0.0 or c2 != 0.0:
            lap1 = self._apply_laplacian_numpy(f_s0).reshape(n0, q, q, q)
            if c1 != 0.0:
                acc += c1 * lap1
            if c2 != 0.0:
                acc += c2 * self._apply_laplacian_numpy(
                    lap1.reshape(n0, self.n_q)
                ).reshape(n0, q, q, q)

        grp = self._group
        for m in range(grp.n_terms):
            wm = float(grp.weights[m])
            if int(grp.off_mode[m]) == 0:
                t1 = self._apply_1d_axis_last_numpy(
                    m, 0, np.transpose(f4, (0, 2, 3, 1))
                )
                assert t1 is not None
                t2 = self._apply_1d_axis_last_numpy(
                    m, 0, np.transpose(t1, (0, 2, 3, 1))
                )
                assert t2 is not None
                t3 = self._apply_1d_axis_last_numpy(
                    m, 0, np.transpose(t2, (0, 2, 3, 1))
                )
                assert t3 is not None
                acc += wm * t3
                continue

            # Coupled 3-stage sweep
            def _stage(
                nbr: np.ndarray,
                n_dst: int,
                src: np.ndarray,
                term_idx: int,
            ) -> np.ndarray:
                # src has shape (n_src, q, q, q) with sweep axis at axis 1
                src_last = np.transpose(src, (0, 2, 3, 1))
                y_out = np.zeros((n_dst, q, q, q), dtype=np.float64)
                for col, d_ax in ((1, 0), (0, +1), (2, -1)):
                    mask = nbr[:, col] >= 0
                    if not np.any(mask):
                        continue
                    sub = self._apply_1d_axis_last_numpy(
                        term_idx, d_ax, src_last[nbr[mask, col]]
                    )
                    if sub is not None:
                        y_out[mask] += sub
                return y_out

            t1 = _stage(topology.x_nbr, n1, f4, m)
            t2 = _stage(topology.y_nbr, n2, t1, m)
            t3 = _stage(topology.z_nbr, n0, t2, m)
            acc += wm * t3

        out_s0 += out_scale * acc.reshape(n0, self.n_q)

    def _get_loopty_sog_groups(self) -> dict[str, Any]:
        """Pack SOG terms once into contiguous self, dense, and per-rank groups."""
        if self._loopty_sog_groups is not None:
            return self._loopty_sog_groups
        grp = self._group
        q = self.quad_order
        self_ids: list[int] = []
        dense_ids: list[int] = []
        lr_by_rank: dict[int, list[int]] = {}
        for m in range(grp.n_terms):
            mode = int(grp.off_mode[m])
            if mode == 0:
                self_ids.append(m)
            elif mode == 2:
                dense_ids.append(m)
            else:
                r = int(grp.off_rank[m])
                lr_by_rank.setdefault(r, []).append(m)

        packed: dict[str, Any] = {
            "self": None,
            "dense": None,
            "lowrank": [],
        }
        if self_ids:
            idx = np.asarray(self_ids, dtype=np.int64)
            packed["self"] = (
                _as_ro_f64(grp.e_blocks[idx]),
                _as_ro_f64(grp.o_blocks[idx]),
                _as_ro_f64(grp.weights[idx]),
            )
        if dense_ids:
            idx = np.asarray(dense_ids, dtype=np.int64)
            gp = np.empty((len(dense_ids), q, q), dtype=np.float64)
            gm = np.empty((len(dense_ids), q, q), dtype=np.float64)
            for ii, m in enumerate(dense_ids):
                d_pos = int(grp.off_d_pos[m])
                mat = grp.d_flat[d_pos : d_pos + q * q].reshape(q, q)
                gp[ii] = mat
                gm[ii] = mat[::-1, ::-1]
            packed["dense"] = (
                _as_ro_f64(grp.e_blocks[idx]),
                _as_ro_f64(grp.o_blocks[idx]),
                _as_ro_f64(gp),
                _as_ro_f64(gm),
                _as_ro_f64(grp.weights[idx]),
            )
        for rank in sorted(lr_by_rank):
            mids = lr_by_rank[rank]
            idx = np.asarray(mids, dtype=np.int64)
            up = np.empty((len(mids), q, rank), dtype=np.float64)
            vp = np.empty((len(mids), rank, q), dtype=np.float64)
            un = np.empty((len(mids), q, rank), dtype=np.float64)
            vn = np.empty((len(mids), rank, q), dtype=np.float64)
            for ii, m in enumerate(mids):
                u_pos = int(grp.off_u_pos[m])
                v_pos = int(grp.off_v_pos[m])
                u_m = grp.u_flat[u_pos : u_pos + q * rank].reshape(q, rank)
                v_m = grp.v_flat[v_pos : v_pos + rank * q].reshape(rank, q)
                up[ii] = u_m
                vp[ii] = v_m
                un[ii] = u_m[::-1, :]
                vn[ii] = v_m[:, ::-1]
            packed["lowrank"].append(
                (
                    rank,
                    _as_ro_f64(grp.e_blocks[idx]),
                    _as_ro_f64(grp.o_blocks[idx]),
                    _as_ro_f64(up),
                    _as_ro_f64(vp),
                    _as_ro_f64(un),
                    _as_ro_f64(vn),
                    _as_ro_f64(grp.weights[idx]),
                )
            )
        # Also pack a single zero-padded low-rank batch across all ranks so
        # mode-parallel runs launch 1 OpenMP region instead of 1 per rank.
        all_lr_ids = [m for r in sorted(lr_by_rank) for m in lr_by_rank[r]]
        if all_lr_ids:
            max_r = max(lr_by_rank)
            idx_a = np.asarray(all_lr_ids, dtype=np.int64)
            up_a = np.zeros((len(all_lr_ids), q, max_r), dtype=np.float64)
            vp_a = np.zeros((len(all_lr_ids), max_r, q), dtype=np.float64)
            un_a = np.zeros((len(all_lr_ids), q, max_r), dtype=np.float64)
            vn_a = np.zeros((len(all_lr_ids), max_r, q), dtype=np.float64)
            for ii, m in enumerate(all_lr_ids):
                r = int(grp.off_rank[m])
                u_pos = int(grp.off_u_pos[m])
                v_pos = int(grp.off_v_pos[m])
                u_m = grp.u_flat[u_pos : u_pos + q * r].reshape(q, r)
                v_m = grp.v_flat[v_pos : v_pos + r * q].reshape(r, q)
                up_a[ii, :, :r] = u_m
                vp_a[ii, :r, :] = v_m
                un_a[ii, :, :r] = u_m[::-1, :]
                vn_a[ii, :r, :] = v_m[:, ::-1]
            packed["lowrank_all"] = (
                max_r,
                _as_ro_f64(grp.e_blocks[idx_a]),
                _as_ro_f64(grp.o_blocks[idx_a]),
                _as_ro_f64(up_a),
                _as_ro_f64(vp_a),
                _as_ro_f64(un_a),
                _as_ro_f64(vn_a),
                _as_ro_f64(grp.weights[idx_a]),
            )
        else:
            packed["lowrank_all"] = None
        self._loopty_sog_groups = packed
        return packed

    def _apply_laplacian_loopty(self, f_boxes: np.ndarray) -> np.ndarray:
        """Apply exact 3D box Laplacian via Loopty parity-folded ``D2``."""
        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        q = self.quad_order
        q2 = q * q
        n0 = int(f_boxes.shape[0])
        suf = "odd" if (q & 1) else "even"
        k_rot = native_c_pareto_kernel(
            f"sog_parity_rot_{suf}", "<f8", accumulate=False, parallel=(n0 >= 4)
        )
        f4 = f_boxes.reshape(n0, q, q, q)
        t_x = np.empty((n0, q2, q), dtype=np.float64)
        k_rot(f4.reshape(n0, q, q2), self._d2_e, self._d2_o, t_x)
        lx = t_x.reshape(n0, q, q, q).transpose(0, 3, 1, 2)

        f_y = np.ascontiguousarray(f4.transpose(0, 2, 3, 1)).reshape(n0, q, q2)
        t_y = np.empty((n0, q2, q), dtype=np.float64)
        k_rot(f_y, self._d2_e, self._d2_o, t_y)
        ly = t_y.reshape(n0, q, q, q).transpose(0, 2, 3, 1)

        f_z = np.ascontiguousarray(f4.transpose(0, 3, 1, 2)).reshape(n0, q, q2)
        t_z = np.empty((n0, q2, q), dtype=np.float64)
        k_rot(f_z, self._d2_e, self._d2_o, t_z)
        lz = t_z.reshape(n0, q, q, q)
        return np.ascontiguousarray((lx + ly + lz).reshape(n0, self.n_q))

    def _apply_sparse_loopty(
        self,
        topology: SparseSweepTopology,
        f_s0: np.ndarray,
        out_s0: np.ndarray,
        *,
        out_scale: float = 1.0,
    ) -> None:
        """Execute 3-stage separable SOG List-1 sweep via Loopty Native-C kernels."""
        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        q = self.quad_order
        q2 = q * q
        q3 = self.n_q
        n0, n1, n2 = topology.n_s0, topology.n_s1, topology.n_s2
        suf = "odd" if (q & 1) else "even"
        f_flat = f_s0.reshape(n0, q, q2)

        # 1. Exact asymptotic tail moments (c0 * I + c1 * Lap + c2 * Lap^2)
        c0, c1, c2 = self.expansion.tail_moments
        if c0 != 0.0:
            out_s0 += (out_scale * c0) * f_s0
        if c1 != 0.0 or c2 != 0.0:
            lap1 = self._apply_laplacian_loopty(f_s0)
            if c1 != 0.0:
                out_s0 += (out_scale * c1) * lap1
            if c2 != 0.0:
                lap2 = self._apply_laplacian_loopty(lap1)
                out_s0 += (out_scale * c2) * lap2

        groups = self._get_loopty_sog_groups()
        (xp, xps, xs, xss, xn, xns), (yp, yps, ys, yss, yn, yns), (
            zp,
            zps,
            zs,
            zss,
            zn,
            zns,
        ) = _get_split_topo(topology)

        # Dual mode-parallel (low box count, avoids OpenMP barriers) vs
        # box-parallel (large octrees, keeps peak scratch memory tiny < 64 MB).
        use_mode_par = (
            (n0 <= 128)
            and (max(n1, n2) <= 256)
            and (max(n1, n2) * q3 * 192 <= 64_000_000)
        )
        k_accum = native_c_pareto_kernel(
            "sog_accum_modes", "<f8", parallel=(n0 >= 16)
        )

        # 2. Self-only Gaussian modes
        self_grp = groups["self"]
        if self_grp is not None:
            e_s, o_s, w_s = self_grp
            n_ms = int(w_s.size)
            if use_mode_par and n_ms >= 2:
                k_sx = native_c_pareto_kernel(
                    f"sog_self_batch_x_{suf}", "<f8", parallel=True
                )
                k_syz = native_c_pareto_kernel(
                    f"sog_self_batch_yz_{suf}", "<f8", parallel=True
                )
                bytes_per_ms = 2 * n0 * q3 * 8
                ms_blk = max(1, min(n_ms, 16_000_000 // max(bytes_per_ms, 1)))
                ones_s = np.ones(ms_blk, dtype=np.float64)
                b1_flat = np.empty(ms_blk * n0 * q3, dtype=np.float64)
                b2_flat = np.empty(ms_blk * n0 * q3, dtype=np.float64)
                for m0 in range(0, n_ms, ms_blk):
                    m1 = min(n_ms, m0 + ms_blk)
                    nm = m1 - m0
                    b1 = b1_flat[: nm * n0 * q3].reshape(nm, n0, q2, q)
                    b2 = b2_flat[: nm * n0 * q3].reshape(nm, n0, q2, q)
                    es_c = e_s[m0:m1]
                    os_c = o_s[m0:m1]
                    k_sx(f_flat, es_c, os_c, b1)
                    k_syz(
                        b1.reshape(nm, n0, q, q2),
                        es_c,
                        os_c,
                        ones_s[:nm],
                        b2,
                    )
                    k_syz(
                        b2.reshape(nm, n0, q, q2),
                        es_c,
                        os_c,
                        w_s[m0:m1],
                        b1,
                    )
                    k_accum(b1.reshape(nm, n0, q3), float(out_scale), out_s0)
            else:
                k_rot_w = native_c_pareto_kernel(
                    f"sog_parity_rot_{suf}",
                    "<f8",
                    accumulate=False,
                    parallel=(n0 >= 4),
                )
                k_rot_a = native_c_pareto_kernel(
                    f"sog_parity_rot_{suf}",
                    "<f8",
                    accumulate=True,
                    parallel=(n0 >= 4),
                )
                b1 = np.empty((n0, q2, q), dtype=np.float64)
                b2 = np.empty((n0, q2, q), dtype=np.float64)
                out_view = out_s0.reshape(n0, q2, q)
                for ii in range(n_ms):
                    sc = float(w_s[ii]) * float(out_scale)
                    k_rot_w(f_flat, e_s[ii], o_s[ii], b1)
                    k_rot_w(b1.reshape(n0, q, q2), e_s[ii], o_s[ii], b2)
                    k_rot_a(
                        b2.reshape(n0, q, q2),
                        np.ascontiguousarray(sc * e_s[ii]),
                        np.ascontiguousarray(sc * o_s[ii]),
                        out_view,
                    )

        # 3. Coupled dense modes (2-buffer ping-pong, single launch when <= 48 MB)
        dense_grp = groups["dense"]
        if dense_grp is not None:
            e_d, o_d, gp_d, gm_d, w_d = dense_grp
            n_md = int(w_d.size)
            if use_mode_par and n_md >= 2:
                k_dx = native_c_pareto_kernel(
                    f"sog_batch_dense_x_{suf}", "<f8", parallel=True
                )
                k_dyz = native_c_pareto_kernel(
                    f"sog_batch_dense_yz_{suf}", "<f8", parallel=True
                )
                n_s12 = max(n0, n1)
                bytes_per_m = (n_s12 + n2) * q3 * 8
                m_blk = max(1, min(n_md, 16_000_000 // max(bytes_per_m, 1)))
                ws_key = (m_blk, n_s12, n2)
                ws = self._sog_ws_cache.get(ws_key)
                if ws is None:
                    ws = (
                        np.empty(m_blk * n_s12 * q3, dtype=np.float64),
                        np.empty(m_blk * n2 * q3, dtype=np.float64),
                    )
                    if (
                        m_blk * bytes_per_m <= 16_000_000
                        and len(self._sog_ws_cache) < 2
                    ):
                        self._sog_ws_cache[ws_key] = ws
                t1_flat, t2_flat = ws
                ones_blk = np.ones(m_blk, dtype=np.float64)
                for m0 in range(0, n_md, m_blk):
                    m1 = min(n_md, m0 + m_blk)
                    nm = m1 - m0
                    t1 = t1_flat[: nm * n1 * q3].reshape(nm, n1, q2, q)
                    t2 = t2_flat[: nm * n2 * q3].reshape(nm, n2, q2, q)
                    t3 = t1_flat[: nm * n0 * q3].reshape(nm, n0, q2, q)
                    e_s_c = e_d[m0:m1]
                    o_s_c = o_d[m0:m1]
                    gp_c = gp_d[m0:m1]
                    gm_c = gm_d[m0:m1]
                    w_c = w_d[m0:m1]
                    k_dx(
                        f_flat,
                        xp,
                        xps,
                        xs,
                        xss,
                        xn,
                        xns,
                        e_s_c,
                        o_s_c,
                        gp_c,
                        gm_c,
                        t1,
                    )
                    k_dyz(
                        t1.reshape(nm, n1, q, q2),
                        yp,
                        yps,
                        ys,
                        yss,
                        yn,
                        yns,
                        e_s_c,
                        o_s_c,
                        gp_c,
                        gm_c,
                        ones_blk[:nm],
                        t2,
                    )
                    k_dyz(
                        t2.reshape(nm, n2, q, q2),
                        zp,
                        zps,
                        zs,
                        zss,
                        zn,
                        zns,
                        e_s_c,
                        o_s_c,
                        gp_c,
                        gm_c,
                        w_c,
                        t3,
                    )
                    k_accum(t3.reshape(nm, n0, q3), float(out_scale), out_s0)
            else:
                k_dw = native_c_pareto_kernel(
                    f"sog_stage_dense_{suf}",
                    "<f8",
                    accumulate=False,
                    parallel=(n0 >= 4),
                )
                k_da = native_c_pareto_kernel(
                    f"sog_stage_dense_{suf}",
                    "<f8",
                    accumulate=True,
                    parallel=(n0 >= 4),
                )
                t1 = np.empty((n1, q2, q), dtype=np.float64)
                t2 = np.empty((n2, q2, q), dtype=np.float64)
                out_view = out_s0.reshape(n0, q2, q)
                for ii in range(n_md):
                    sc = float(w_d[ii]) * float(out_scale)
                    k_dw(
                        f_flat,
                        xp,
                        xps,
                        xs,
                        xss,
                        xn,
                        xns,
                        e_d[ii],
                        o_d[ii],
                        gp_d[ii],
                        gm_d[ii],
                        1.0,
                        t1,
                    )
                    k_dw(
                        t1.reshape(n1, q, q2),
                        yp,
                        yps,
                        ys,
                        yss,
                        yn,
                        yns,
                        e_d[ii],
                        o_d[ii],
                        gp_d[ii],
                        gm_d[ii],
                        1.0,
                        t2,
                    )
                    k_da(
                        t2.reshape(n2, q, q2),
                        zp,
                        zps,
                        zs,
                        zss,
                        zn,
                        zns,
                        e_d[ii],
                        o_d[ii],
                        gp_d[ii],
                        gm_d[ii],
                        sc,
                        out_view,
                    )

        # 4. Coupled low-rank modes (single padded batch when mode-parallel!)
        lr_all = groups["lowrank_all"]
        if lr_all is not None and use_mode_par and int(lr_all[7].size) >= 2:
            _mr, e_l, o_l, up_l, vp_l, un_l, vn_l, w_l = lr_all
            n_ml = int(w_l.size)
            k_lx = native_c_pareto_kernel(
                f"sog_batch_lowrank_x_{suf}", "<f8", parallel=True
            )
            k_lyz = native_c_pareto_kernel(
                f"sog_batch_lowrank_yz_{suf}", "<f8", parallel=True
            )
            n_s12 = max(n0, n1)
            bytes_per_m = (n_s12 + n2) * q3 * 8
            m_blk = max(1, min(n_ml, 16_000_000 // max(bytes_per_m, 1)))
            ws_key = (m_blk, n_s12, n2)
            ws = self._sog_ws_cache.get(ws_key)
            if ws is None:
                ws = (
                    np.empty(m_blk * n_s12 * q3, dtype=np.float64),
                    np.empty(m_blk * n2 * q3, dtype=np.float64),
                )
                if (
                    m_blk * bytes_per_m <= 16_000_000
                    and len(self._sog_ws_cache) < 2
                ):
                    self._sog_ws_cache[ws_key] = ws
            t1_flat, t2_flat = ws
            ones_l = np.ones(m_blk, dtype=np.float64)
            for m0 in range(0, n_ml, m_blk):
                m1 = min(n_ml, m0 + m_blk)
                nm = m1 - m0
                t1 = t1_flat[: nm * n1 * q3].reshape(nm, n1, q2, q)
                t2 = t2_flat[: nm * n2 * q3].reshape(nm, n2, q2, q)
                t3 = t1_flat[: nm * n0 * q3].reshape(nm, n0, q2, q)
                k_lx(
                    f_flat,
                    xp,
                    xps,
                    xs,
                    xss,
                    xn,
                    xns,
                    e_l[m0:m1],
                    o_l[m0:m1],
                    up_l[m0:m1],
                    vp_l[m0:m1],
                    un_l[m0:m1],
                    vn_l[m0:m1],
                    t1,
                )
                k_lyz(
                    t1.reshape(nm, n1, q, q2),
                    yp,
                    yps,
                    ys,
                    yss,
                    yn,
                    yns,
                    e_l[m0:m1],
                    o_l[m0:m1],
                    up_l[m0:m1],
                    vp_l[m0:m1],
                    un_l[m0:m1],
                    vn_l[m0:m1],
                    ones_l[:nm],
                    t2,
                )
                k_lyz(
                    t2.reshape(nm, n2, q, q2),
                    zp,
                    zps,
                    zs,
                    zss,
                    zn,
                    zns,
                    e_l[m0:m1],
                    o_l[m0:m1],
                    up_l[m0:m1],
                    vp_l[m0:m1],
                    un_l[m0:m1],
                    vn_l[m0:m1],
                    w_l[m0:m1],
                    t3,
                )
                k_accum(t3.reshape(nm, n0, q3), float(out_scale), out_s0)
        else:
            for _rank, e_l, o_l, up_l, vp_l, un_l, vn_l, w_l in groups["lowrank"]:
                n_ml = int(w_l.size)
                k_lw = native_c_pareto_kernel(
                    f"sog_stage_lowrank_{suf}",
                    "<f8",
                    accumulate=False,
                    parallel=(n0 >= 4),
                )
                k_la = native_c_pareto_kernel(
                    f"sog_stage_lowrank_{suf}",
                    "<f8",
                    accumulate=True,
                    parallel=(n0 >= 4),
                )
                t1 = np.empty((n1, q2, q), dtype=np.float64)
                t2 = np.empty((n2, q2, q), dtype=np.float64)
                out_view = out_s0.reshape(n0, q2, q)
                for ii in range(n_ml):
                    sc = float(w_l[ii]) * float(out_scale)
                    k_lw(
                        f_flat,
                        xp,
                        xps,
                        xs,
                        xss,
                        xn,
                        xns,
                        e_l[ii],
                        o_l[ii],
                        up_l[ii],
                        vp_l[ii],
                        un_l[ii],
                        vn_l[ii],
                        1.0,
                        t1,
                    )
                    k_lw(
                        t1.reshape(n1, q, q2),
                        yp,
                        yps,
                        ys,
                        yss,
                        yn,
                        yns,
                        e_l[ii],
                        o_l[ii],
                        up_l[ii],
                        vp_l[ii],
                        un_l[ii],
                        vn_l[ii],
                        1.0,
                        t2,
                    )
                    k_la(
                        t2.reshape(n2, q, q2),
                        zp,
                        zps,
                        zs,
                        zss,
                        zn,
                        zns,
                        e_l[ii],
                        o_l[ii],
                        up_l[ii],
                        vp_l[ii],
                        un_l[ii],
                        vn_l[ii],
                        sc,
                        out_view,
                    )

    def apply_sparse_level(
        self,
        topology: SparseSweepTopology,
        f_s0: np.ndarray,
        *,
        out_s0: np.ndarray | None = None,
        out_scale: float = 1.0,
        backend: ParetoBackend = "auto",
    ) -> np.ndarray:
        """Apply List-1 SOG operator on an arbitrary sparse same-level box set.

        :arg topology: Precomputed :class:`SparseSweepTopology` for the level.
        :arg f_s0: Source nodal densities of shape ``(n_s0, q^3)``.
        :arg out_s0: Optional output buffer ``(n_s0, q^3)`` accumulated in-place.
        :arg out_scale: Multiplicative scale factor applied to the result (e.g.
            ``(h_level / box_extent)**2`` for Laplace level reuse).
        :arg backend: ``"auto"``, ``"c"``, or ``"numpy"``.
        :returns: Target potentials of shape ``(n_s0, q^3)``.
        """
        f_c = np.ascontiguousarray(f_s0, dtype=np.float64)
        if f_c.shape != (topology.n_s0, self.n_q):
            raise ValueError(
                f"Expected f_s0 shape {(topology.n_s0, self.n_q)}, got {f_c.shape}"
            )
        if out_s0 is None:
            out_arr = np.zeros((topology.n_s0, self.n_q), dtype=np.float64)
        else:
            out_arr = out_s0
            if out_arr.shape != (topology.n_s0, self.n_q):
                raise ValueError(
                    f"Expected out_s0 shape {(topology.n_s0, self.n_q)}, "
                    f"got {out_arr.shape}"
                )
        if topology.n_s0 == 0:
            return out_arr

        use_native = (
            backend in ("auto", "c")
            and self.quad_order <= _MAX_C_Q
            and pareto_native_c_available()
        )
        if backend == "c" and not use_native:
            raise RuntimeError(
                "Compiled Loopty Pareto backend requested but unavailable"
            )

        t0 = time.perf_counter()
        if use_native:
            self._apply_sparse_loopty(
                topology, f_c, out_arr, out_scale=out_scale
            )
            used = "c"
        else:
            self._apply_sparse_numpy(topology, f_c, out_arr, out_scale=out_scale)
            used = "numpy"
        dt = time.perf_counter() - t0
        flops = self.flop_report().total_flops_per_box * topology.n_s0
        self.last_timing = FastSOGList1Timing(
            setup_s=self.setup_time_s,
            apply_s=dt,
            total_flops=flops,
            attained_gflops=(flops / max(dt, 1.0e-12)) * 1.0e-9,
            backend_used=used,
        )
        return out_arr

    def apply_grid(
        self,
        f_grid: np.ndarray,
        *,
        periodic: bool = False,
        backend: ParetoBackend = "auto",
    ) -> np.ndarray:
        """Apply the 27-box List-1 operator on a uniform ``(nx, ny, nz, q^3)`` grid.

        :arg f_grid: Nodal densities of shape ``(nx, ny, nz, q^3)``.
        :arg periodic: If ``True``, wrap boundary boxes periodically.
        :arg backend: ``"auto"``, ``"c"``, or ``"numpy"``.
        :returns: Target potentials of shape ``(nx, ny, nz, q^3)``.
        """
        arr = np.ascontiguousarray(f_grid, dtype=np.float64)
        if arr.ndim != 4 or arr.shape[3] != self.n_q:
            raise ValueError(
                f"Expected f_grid shape (nx, ny, nz, {self.n_q}), got {arr.shape}"
            )
        nx, ny, nz, _ = arr.shape
        topo = build_uniform_sweep_topology(nx, ny, nz, periodic=periodic)
        out = self.apply_sparse_level(
            topo, arr.reshape(nx * ny * nz, self.n_q), backend=backend
        )
        return out.reshape(nx, ny, nz, self.n_q)

    def apply_cross_level(
        self,
        direction: Literal["c2f", "f2c"],
        tgt_leaf_ids: np.ndarray,
        group_starts: np.ndarray,
        pair_src_leaf: np.ndarray,
        pair_sx: np.ndarray,
        pair_sy: np.ndarray,
        pair_sz: np.ndarray,
        pair_scale: np.ndarray,
        f_leaves: np.ndarray,
        out_leaves: np.ndarray,
        *,
        backend: ParetoBackend = "auto",
    ) -> None:
        """Accumulate cross-level ``Delta ell = +/-1`` 1D separable SOG interactions.

        Uses zero stored 3D matrices — only the six ``q x q`` 1D shift tables
        for shifts ``(-1.25, -0.75, -0.25, +0.25, +0.75, +1.25)`` in coarser-box
        units.
        """
        n_grp = int(tgt_leaf_ids.size)
        if n_grp == 0 or self.n_terms == 0:
            return
        self._ensure_cross_level_tables()
        mats = self._cross_c2f_mats if direction == "c2f" else self._cross_f2c_mats
        act = self._cross_c2f_act if direction == "c2f" else self._cross_f2c_act
        assert mats is not None and act is not None

        use_native = (
            backend in ("auto", "c")
            and self.quad_order <= _MAX_C_Q
            and pareto_native_c_available()
        )
        if use_native:
            from loopty import Rows

            from volumential.fmm._pareto_kernels import native_c_pareto_kernel

            q = self.quad_order
            n_lv = int(f_leaves.shape[0])
            kern = native_c_pareto_kernel(
                "sog_cross_level", "<f8", parallel=True
            )
            kern(
                np.ascontiguousarray(tgt_leaf_ids, dtype=np.int32),
                Rows(
                    np.ascontiguousarray(pair_src_leaf, dtype=np.int32),
                    offsets=np.ascontiguousarray(group_starts, dtype=np.int32),
                ),
                Rows(
                    np.ascontiguousarray(pair_sx, dtype=np.int32),
                    offsets=np.ascontiguousarray(group_starts, dtype=np.int32),
                ),
                Rows(
                    np.ascontiguousarray(pair_sy, dtype=np.int32),
                    offsets=np.ascontiguousarray(group_starts, dtype=np.int32),
                ),
                Rows(
                    np.ascontiguousarray(pair_sz, dtype=np.int32),
                    offsets=np.ascontiguousarray(group_starts, dtype=np.int32),
                ),
                Rows(
                    np.ascontiguousarray(pair_scale, dtype=np.float64),
                    offsets=np.ascontiguousarray(group_starts, dtype=np.int32),
                ),
                self.unit_expansion.real_weights,
                mats,
                act,
                f_leaves.reshape(n_lv, q, q, q),
                out_leaves.reshape(n_lv, q, q, q),
            )
            return

        # Pure-NumPy fallback
        q = self.quad_order
        w_unit = self.unit_expansion.real_weights
        for g in range(n_grp):
            tl = int(tgt_leaf_ids[g])
            ob = out_leaves[tl].reshape(q, q, q)
            for ip in range(int(group_starts[g]), int(group_starts[g + 1])):
                sl = int(pair_src_leaf[ip])
                sx, sy, sz = int(pair_sx[ip]), int(pair_sy[ip]), int(pair_sz[ip])
                sc = float(pair_scale[ip])
                fb = f_leaves[sl].reshape(q, q, q)
                for m in range(self.n_terms):
                    if not (act[sx, m] and act[sy, m] and act[sz, m]):
                        continue
                    t1 = np.einsum("ij,jkl->ikl", mats[sx, m], fb)
                    t2 = np.einsum("ij,kjl->kil", mats[sy, m], t1)
                    t3 = np.einsum("ij,klj->kli", mats[sz, m], t2)
                    ob += (sc * float(w_unit[m])) * t3


# ---------------------------------------------------------------------------
# 5. Pure-Host Uniform & 2:1-Graded Adaptive 3D Octree
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrossLevelPairGroup:
    """CSR-grouped cross-level ``Delta ell = +/-1`` leaf-pair list."""

    tgt_leaf_ids: np.ndarray  # (n_groups,) int32
    group_starts: np.ndarray  # (n_groups + 1,) int32
    pair_src_leaf: np.ndarray  # (n_pairs,) int32
    pair_sx: np.ndarray  # (n_pairs,) int32 shift index in 0..5
    pair_sy: np.ndarray  # (n_pairs,) int32
    pair_sz: np.ndarray  # (n_pairs,) int32
    pair_coarse_level: np.ndarray  # (n_pairs,) int32 (level of coarser box)

    @property
    def n_pairs(self) -> int:
        """Total number of pairs in this group."""
        return int(self.pair_src_leaf.size)


@dataclass(frozen=True)
class CSRPairGroup:
    """CSR-grouped generic target-to-source interaction list."""

    tgt_ids: np.ndarray  # (n_groups,) int32
    group_starts: np.ndarray  # (n_groups + 1,) int32
    src_ids: np.ndarray  # (n_pairs,) int32

    @property
    def n_pairs(self) -> int:
        """Total number of pairs in this group."""
        return int(self.src_ids.size)


class VolumeOctree3D:
    """Lightweight pure-host uniform and 2:1-graded adaptive 3D octree.

    Stores level-sorted boxes ``0 .. n_boxes - 1`` on a cubic domain
    ``[a, b]^3``, enforces exact 2:1 level balance across touching leaves,
    and constructs all interaction lists needed by :class:`FastSOGVolumeFMM`
    and :class:`FastNativeBoxDMK`.
    """

    def __init__(
        self,
        *,
        domain: tuple[float, float],
        box_level: np.ndarray,
        box_coords: np.ndarray,
        box_parent: np.ndarray,
        box_children: np.ndarray,
        box_is_leaf: np.ndarray,
    ) -> None:
        a_dom, b_dom = float(domain[0]), float(domain[1])
        self.domain: tuple[float, float] = (a_dom, b_dom)
        self.root_origin: np.ndarray = np.array(
            [a_dom, a_dom, a_dom], dtype=np.float64
        )
        self.root_extent: float = b_dom - a_dom

        self.box_level: np.ndarray = np.ascontiguousarray(box_level, dtype=np.int32)
        self.box_coords: np.ndarray = np.ascontiguousarray(
            box_coords, dtype=np.int64
        )
        self.box_parent: np.ndarray = np.ascontiguousarray(
            box_parent, dtype=np.int32
        )
        self.box_children: np.ndarray = np.ascontiguousarray(
            box_children, dtype=np.int32
        )
        self.box_is_leaf: np.ndarray = np.ascontiguousarray(
            box_is_leaf, dtype=np.int32
        )

        self.n_boxes: int = int(self.box_level.size)
        self.max_level: int = int(np.max(self.box_level)) if self.n_boxes > 0 else 0
        self.n_levels: int = self.max_level + 1

        # Level ranges (boxes are sorted by level)
        counts = np.bincount(self.box_level, minlength=self.n_levels)
        starts = np.zeros(self.n_levels + 1, dtype=np.int32)
        np.cumsum(counts, out=starts[1:])
        self.level_starts: np.ndarray = starts

        self.box_h: np.ndarray = np.ascontiguousarray(
            self.root_extent * (0.5 ** self.box_level.astype(np.float64)),
            dtype=np.float64,
        )
        self.box_centers: np.ndarray = np.ascontiguousarray(
            self.root_origin[None, :]
            + (self.box_coords.astype(np.float64) + 0.5) * self.box_h[:, None],
            dtype=np.float64,
        )

        self.leaf_box_ids: np.ndarray = np.ascontiguousarray(
            np.flatnonzero(self.box_is_leaf == 1), dtype=np.int32
        )
        self.internal_box_ids: np.ndarray = np.ascontiguousarray(
            np.flatnonzero(self.box_is_leaf == 0), dtype=np.int32
        )
        self.n_leaves: int = int(self.leaf_box_ids.size)
        self.n_internal: int = int(self.internal_box_ids.size)
        self.min_leaf_level: int = (
            int(np.min(self.box_level[self.leaf_box_ids]))
            if self.n_leaves > 0
            else 0
        )
        self.is_uniform: bool = (
            self.n_leaves > 0
            and self.min_leaf_level == self.max_level
            and self.n_leaves == (1 << self.max_level) ** 3
        )

        self.box_to_leaf: np.ndarray = np.full(self.n_boxes, -1, dtype=np.int32)
        self.box_to_leaf[self.leaf_box_ids] = np.arange(
            self.n_leaves, dtype=np.int32
        )
        self.box_to_internal: np.ndarray = np.full(self.n_boxes, -1, dtype=np.int32)
        self.box_to_internal[self.internal_box_ids] = np.arange(
            self.n_internal, dtype=np.int32
        )

        self.leaf_levels: np.ndarray = np.ascontiguousarray(
            self.box_level[self.leaf_box_ids], dtype=np.int32
        )
        self.leaf_coords: np.ndarray = np.ascontiguousarray(
            self.box_coords[self.leaf_box_ids], dtype=np.int64
        )
        self.leaf_centers: np.ndarray = np.ascontiguousarray(
            self.box_centers[self.leaf_box_ids], dtype=np.float64
        )
        self.leaf_h: np.ndarray = np.ascontiguousarray(
            self.box_h[self.leaf_box_ids], dtype=np.float64
        )

        # Lookup table per level: (ix, iy, iz) -> box_id
        self._level_lookup: list[dict[tuple[int, int, int], int]] = []
        for lev in range(self.n_levels):
            b0, b1 = int(self.level_starts[lev]), int(self.level_starts[lev + 1])
            lut: dict[tuple[int, int, int], int] = {}
            for bid in range(b0, b1):
                lut[
                    (
                        int(self.box_coords[bid, 0]),
                        int(self.box_coords[bid, 1]),
                        int(self.box_coords[bid, 2]),
                    )
                ] = bid
            self._level_lookup.append(lut)

        # Cached interaction structures (built lazily on first access)
        self._same_level_leaf_topos: (
            dict[int, tuple[np.ndarray, SparseSweepTopology]] | None
        ) = None
        self._all_box_level_topos: dict[int, SparseSweepTopology] | None = None
        self._cross_list1_c2f: CrossLevelPairGroup | None = None
        self._cross_list1_f2c: CrossLevelPairGroup | None = None
        self._cross_list34_c2f: CrossLevelPairGroup | None = None
        self._cross_list34_f2c: CrossLevelPairGroup | None = None
        self._list3_m2p: CSRPairGroup | None = None
        self._list4_p2l: CSRPairGroup | None = None
        self._list34_p2p: CSRPairGroup | None = None

    @classmethod
    def from_leaves(
        cls,
        leaf_levels: np.ndarray,
        leaf_coords: np.ndarray,
        *,
        domain: tuple[float, float] = (-1.0, 1.0),
        enforce_2to1: bool = True,
    ) -> VolumeOctree3D:
        """Construct a level-sorted :class:`VolumeOctree3D` from leaf specs.

        :arg leaf_levels: 1D integer array of leaf levels.
        :arg leaf_coords: 2D integer array ``(n_leaves, 3)`` of leaf integer
            coordinates ``(ix, iy, iz)`` at each leaf's level.
        :arg domain: Cubic domain bounds ``(a, b)``.
        :arg enforce_2to1: If ``True``, subdivide any coarse leaf violating
            2:1 level balance across touching faces, edges, or vertices.
        :returns: Complete level-sorted :class:`VolumeOctree3D`.
        """
        lv_arr = np.asarray(leaf_levels, dtype=np.int32)
        co_arr = np.asarray(leaf_coords, dtype=np.int64)
        leaf_set: set[tuple[int, int, int, int]] = {
            (int(lv_arr[i]), int(co_arr[i, 0]), int(co_arr[i, 1]), int(co_arr[i, 2]))
            for i in range(int(lv_arr.size))
        }

        if enforce_2to1:
            # Bottom-up 2:1 balance: if a leaf exists at level L, every
            # colleague of its parent (at level L-1) must exist (not be
            # covered by an ancestor leaf at level <= L-2).
            max_l = max(k[0] for k in leaf_set)
            # Track by level
            by_lev: dict[int, set[tuple[int, int, int]]] = {
                lv: set() for lv in range(max_l + 1)
            }
            for lv, ix, iy, iz in leaf_set:
                by_lev[lv].add((ix, iy, iz))

            # Collect all active boxes (leaves + ancestors) top-down / bottom-up
            changed = True
            while changed:
                changed = False
                for lv in range(max_l, 1, -1):
                    # Active boxes at lv include leaves at lv and parents of lv+1.
                    # For every leaf at lv, its parent has colleagues at lv-1.
                    # No ancestor at <= lv-2 of any colleague may be a leaf.
                    to_split: list[tuple[int, int, int, int]] = []
                    # Check all boxes at level lv (leaves at lv)
                    for ix, iy, iz in list(by_lev[lv]):
                        px, py, pz = ix >> 1, iy >> 1, iz >> 1
                        nb_p = 1 << (lv - 1)
                        for dx in (-1, 0, 1):
                            nx = px + dx
                            if nx < 0 or nx >= nb_p:
                                continue
                            for dy in (-1, 0, 1):
                                ny = py + dy
                                if ny < 0 or ny >= nb_p:
                                    continue
                                for dz in (-1, 0, 1):
                                    nz = pz + dz
                                    if nz < 0 or nz >= nb_p:
                                        continue
                                    # Check whether an ancestor <= lv-2 is a leaf
                                    ax, ay, az = nx >> 1, ny >> 1, nz >> 1
                                    for a_lv in range(lv - 2, -1, -1):
                                        if (ax, ay, az) in by_lev[a_lv]:
                                            to_split.append((a_lv, ax, ay, az))
                                            break
                                        ax >>= 1
                                        ay >>= 1
                                        az >>= 1
                    if to_split:
                        changed = True
                        for a_lv, ax, ay, az in set(to_split):
                            if (ax, ay, az) in by_lev[a_lv]:
                                by_lev[a_lv].remove((ax, ay, az))
                                for ox in (0, 1):
                                    for oy in (0, 1):
                                        for oz in (0, 1):
                                            by_lev[a_lv + 1].add(
                                                (
                                                    2 * ax + ox,
                                                    2 * ay + oy,
                                                    2 * az + oz,
                                                )
                                            )
            leaf_set = {
                (lv, ix, iy, iz) for lv, s in by_lev.items() for (ix, iy, iz) in s
            }

        # Build complete set of internal ancestors up to root (0, 0, 0, 0)
        max_l = max(k[0] for k in leaf_set)
        all_by_lev: list[set[tuple[int, int, int]]] = [
            set() for _ in range(max_l + 1)
        ]
        leaf_only_by_lev: list[set[tuple[int, int, int]]] = [
            set() for _ in range(max_l + 1)
        ]
        for lv, ix, iy, iz in leaf_set:
            leaf_only_by_lev[lv].add((ix, iy, iz))
            all_by_lev[lv].add((ix, iy, iz))
            cx, cy, cz = ix, iy, iz
            for ancestor_lv in range(lv - 1, -1, -1):
                cx >>= 1
                cy >>= 1
                cz >>= 1
                all_by_lev[ancestor_lv].add((cx, cy, cz))

        # Sort each level lexicographically for deterministic ordering
        levels_list: list[int] = []
        coords_list: list[tuple[int, int, int]] = []
        is_leaf_list: list[int] = []
        key_to_id: dict[tuple[int, int, int, int], int] = {}
        for lv in range(max_l + 1):
            for c in sorted(all_by_lev[lv]):
                bid = len(levels_list)
                key_to_id[(lv, c[0], c[1], c[2])] = bid
                levels_list.append(lv)
                coords_list.append(c)
                is_leaf_list.append(1 if c in leaf_only_by_lev[lv] else 0)

        n_boxes = len(levels_list)
        box_parent = np.full(n_boxes, -1, dtype=np.int32)
        box_children = np.full((n_boxes, 8), -1, dtype=np.int32)
        for bid in range(1, n_boxes):
            lv = levels_list[bid]
            ix, iy, iz = coords_list[bid]
            pid = key_to_id[(lv - 1, ix >> 1, iy >> 1, iz >> 1)]
            box_parent[bid] = pid
            oct_idx = ((ix & 1) << 2) | ((iy & 1) << 1) | (iz & 1)
            box_children[pid, oct_idx] = bid

        return cls(
            domain=domain,
            box_level=np.asarray(levels_list, dtype=np.int32),
            box_coords=np.asarray(coords_list, dtype=np.int64),
            box_parent=box_parent,
            box_children=box_children,
            box_is_leaf=np.asarray(is_leaf_list, dtype=np.int32),
        )

    @classmethod
    def uniform(
        cls, level: int, *, domain: tuple[float, float] = (-1.0, 1.0)
    ) -> VolumeOctree3D:
        """Build an exact uniform ``(2^level)^3`` octree."""
        lv = int(level)
        if lv < 0 or lv > 8:
            raise ValueError(f"Uniform level must be in [0, 8], got {level!r}")
        nb = 1 << lv
        ar = np.arange(nb, dtype=np.int64)
        bx, by, bz = np.meshgrid(ar, ar, ar, indexing="ij")
        coords = np.column_stack((bx.ravel(), by.ravel(), bz.ravel()))
        levels = np.full(coords.shape[0], lv, dtype=np.int32)
        return cls.from_leaves(levels, coords, domain=domain, enforce_2to1=False)

    @classmethod
    def adaptive_from_function(
        cls,
        func: Callable[[np.ndarray], np.ndarray],
        quad_order: int,
        tol: float,
        *,
        domain: tuple[float, float] = (-1.0, 1.0),
        min_level: int = 1,
        max_level: int = 7,
        max_leaves: int = 8192,
    ) -> VolumeOctree3D:
        """Build a 2:1-balanced adaptive octree resolving *func* to *tol*.

        Evaluates *func* on each candidate leaf box's ``q^3`` Gauss--Legendre
        nodes, projects onto 1D Legendre polynomial modes along all 3 axes, and
        subdivides any box whose tail-mode polynomial error (weighted by the
        3D Laplace volume potential scaling ``h^2``) exceeds ``0.25 * tol``
        relative to the global source scale.
        """
        q = int(quad_order)
        xi_raw, w_raw = leggauss(q)
        xi_u = 0.5 * xi_raw
        # Orthonormal 1D Legendre transform on [-1, 1]:
        # V_leg[k, j] = sqrt((2k + 1) / 2) * P_k(xi_j) * w_j
        v_leg = np.zeros((q, q), dtype=np.float64)
        p_prev = np.ones(q, dtype=np.float64)
        v_leg[0] = math.sqrt(0.5) * p_prev * w_raw
        if q > 1:
            p_curr = xi_raw.copy()
            v_leg[1] = math.sqrt(1.5) * p_curr * w_raw
            for k in range(2, q):
                p_next = ((2 * k - 1) * xi_raw * p_curr - (k - 1) * p_prev) / float(
                    k
                )
                v_leg[k] = math.sqrt(k + 0.5) * p_next * w_raw
                p_prev, p_curr = p_curr, p_next

        # Also check on 2x-finer child midpoints / high-order Legendre tail
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        unit_pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))  # (q^3, 3)

        a_dom, b_dom = float(domain[0]), float(domain[1])
        root_ext = b_dom - a_dom
        nb0 = 1 << int(min_level)
        ar = np.arange(nb0, dtype=np.int64)
        bx, by, bz = np.meshgrid(ar, ar, ar, indexing="ij")
        active: list[tuple[int, int, int, int]] = [
            (int(min_level), int(x), int(y), int(z))
            for x, y, z in zip(bx.ravel(), by.ravel(), bz.ravel(), strict=True)
        ]

        # Estimate global potential scale from initial grid and refine iteratively
        global_scale = 0.0
        tail_mask = np.zeros((q, q, q), dtype=bool)
        for ix in range(q):
            for iy in range(q):
                for iz in range(q):
                    if max(ix, iy, iz) == q - 1:
                        tail_mask[ix, iy, iz] = True

        # Check interpolation error at 8 sub-box centers as an extra safeguard
        sub_offsets = np.array(
            [
                (sx, sy, sz)
                for sx in (-0.25, 0.25)
                for sy in (-0.25, 0.25)
                for sz in (-0.25, 0.25)
            ],
            dtype=np.float64,
        )
        bw = barycentric_lagrange_weights(xi_u)
        interp_sub = evaluate_lagrange_basis_1d_all(
            xi_u, np.array([-0.25, 0.25], dtype=np.float64), weights=bw
        ).T  # (2, q)

        for _pass in range(int(max_level) - int(min_level) + 1):
            if not active:
                break
            n_act = len(active)
            lvs = np.array([a[0] for a in active], dtype=np.int32)
            cs = np.array([(a[1], a[2], a[3]) for a in active], dtype=np.int64)
            hs = root_ext * (0.5 ** lvs.astype(np.float64))
            ctrs = a_dom + (cs.astype(np.float64) + 0.5) * hs[:, None]
            pts = (
                ctrs[:, None, :] + hs[:, None, None] * unit_pts[None, :, :]
            ).reshape(-1, 3)
            f_vals = np.asarray(func(pts.T), dtype=np.float64).reshape(
                n_act, q, q, q
            )

            # Evaluate true values at 8 sub-box centers vs polynomial interpolant
            pts_sub = (
                ctrs[:, None, :] + hs[:, None, None] * sub_offsets[None, :, :]
            ).reshape(-1, 3)
            f_sub_true = np.asarray(func(pts_sub.T), dtype=np.float64).reshape(
                n_act, 2, 2, 2
            )
            f_sub_interp = np.einsum(
                "ai,bj,ck,nijk->nabc", interp_sub, interp_sub, interp_sub, f_vals
            )
            sub_err = np.max(np.abs(f_sub_true - f_sub_interp), axis=(1, 2, 3))

            # Top-degree Legendre tail norm (scaled by 1/sqrt(8) on [-1, 1]^3)
            c1 = np.einsum("ai,nijk->najk", v_leg, f_vals)
            c2 = np.einsum("bj,najk->nabk", v_leg, c1)
            coeffs = np.einsum("ck,nabk->nabc", v_leg, c2)
            tail_norm = np.sqrt(
                np.sum(coeffs[:, tail_mask] ** 2, axis=1)
            ) / math.sqrt(8.0)
            # Physical 3D Laplace potential scale ~ max_b (0.19 h_b^2 ||f_b||)
            box_max = np.max(np.abs(f_vals), axis=(1, 2, 3))
            pot_scale = float(np.max(0.2 * (hs * hs) * box_max))
            global_scale = max(global_scale, pot_scale, 1.0e-30)

            err_est = 0.2 * (hs * hs) * np.maximum(tail_norm, sub_err)
            thresh_scale = 0.15 if float(tol) >= 5.0e-4 else 1.0
            thresh = thresh_scale * float(tol) * global_scale

            next_active: list[tuple[int, int, int, int]] = []
            split_any = False
            for idx, item in enumerate(active):
                lv, ix, iy, iz = item
                if (
                    lv < int(max_level)
                    and err_est[idx] > thresh
                    and (len(next_active) + (n_act - idx) + 7) <= int(max_leaves)
                ):
                    split_any = True
                    for ox in (0, 1):
                        for oy in (0, 1):
                            for oz in (0, 1):
                                next_active.append(
                                    (lv + 1, 2 * ix + ox, 2 * iy + oy, 2 * iz + oz)
                                )
                else:
                    next_active.append(item)
            active = next_active
            if not split_any:
                break

        lvs_out = np.array([a[0] for a in active], dtype=np.int32)
        cs_out = np.array([(a[1], a[2], a[3]) for a in active], dtype=np.int64)
        return cls.from_leaves(lvs_out, cs_out, domain=domain, enforce_2to1=True)

    def leaf_points_and_weights(
        self, quad_order: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return leaf GL coordinates ``(3, N)`` and quadrature weights ``(N,)``."""
        q = int(quad_order)
        xi_raw, w_raw = leggauss(q)
        xi_u = 0.5 * xi_raw
        w_u = 0.5 * w_raw
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        unit_pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
        unit_w = np.einsum("i,j,k->ijk", w_u, w_u, w_u).ravel()
        pts = (
            self.leaf_centers[:, None, :]
            + self.leaf_h[:, None, None] * unit_pts[None, :, :]
        )
        w = (self.leaf_h**3)[:, None] * unit_w[None, :]
        return (
            np.ascontiguousarray(pts.reshape(-1, 3).T, dtype=np.float64),
            np.ascontiguousarray(w.ravel(), dtype=np.float64),
        )

    def same_level_leaf_topologies(
        self,
    ) -> dict[int, tuple[np.ndarray, SparseSweepTopology]]:
        """Return ``{level: (leaf_ids, SparseSweepTopology)}`` per leaf level."""
        if self._same_level_leaf_topos is not None:
            return self._same_level_leaf_topos
        result: dict[int, tuple[np.ndarray, SparseSweepTopology]] = {}
        for lev in range(self.n_levels):
            mask = self.leaf_levels == lev
            if not np.any(mask):
                continue
            lids = np.ascontiguousarray(np.flatnonzero(mask), dtype=np.int32)
            nb = 1 << lev
            if lids.size == nb * nb * nb:
                topo = build_uniform_sweep_topology(nb, nb, nb, periodic=False)
            else:
                topo = build_sparse_sweep_topology(self.leaf_coords[lids])
            result[lev] = (lids, topo)
        self._same_level_leaf_topos = result
        return result

    def all_box_level_topologies(self) -> dict[int, SparseSweepTopology]:
        """Return ``{level: SparseSweepTopology}`` over ALL boxes at each level."""
        if self._all_box_level_topos is not None:
            return self._all_box_level_topos
        result: dict[int, SparseSweepTopology] = {}
        for lev in range(self.n_levels):
            b0, b1 = int(self.level_starts[lev]), int(self.level_starts[lev + 1])
            n_b = b1 - b0
            if n_b == 0:
                continue
            nb = 1 << lev
            if n_b == nb * nb * nb:
                result[lev] = build_uniform_sweep_topology(
                    nb, nb, nb, periodic=False
                )
            else:
                result[lev] = build_sparse_sweep_topology(self.box_coords[b0:b1])
        self._all_box_level_topos = result
        return result

    def _build_adaptive_lists(self, mac_rho: float = 0.36) -> None:
        """Build exact cross-level List-1 and MAC-safe adaptive List-3/List-4."""
        if self._cross_list1_c2f is not None:
            return

        c2f_l1: list[tuple[int, int, int, int, int, int]] = []
        f2c_l1: list[tuple[int, int, int, int, int, int]] = []
        c2f_l34: list[tuple[int, int, int, int, int, int]] = []
        f2c_l34: list[tuple[int, int, int, int, int, int]] = []
        m2p_pairs: list[tuple[int, int]] = []  # (tgt_leaf, src_box)
        p2l_pairs: list[tuple[int, int]] = []  # (tgt_box, src_leaf)
        p2p_pairs: list[tuple[int, int]] = []  # (tgt_leaf, src_leaf)

        def _min_dist_box_to_pt(
            b_ctr: np.ndarray, b_h: float, pt: np.ndarray
        ) -> float:
            half = 0.5 * b_h
            dx = max(0.0, abs(float(pt[0] - b_ctr[0])) - half)
            dy = max(0.0, abs(float(pt[1] - b_ctr[1])) - half)
            dz = max(0.0, abs(float(pt[2] - b_ctr[2])) - half)
            return math.sqrt(dx * dx + dy * dy + dz * dz)

        def _descend_list3(tgt_leaf: int, tgt_box: int, src_box: int) -> None:
            """Assign non-touching finer *src_box* -> coarse *tgt_leaf*."""
            r_s = 0.5 * math.sqrt(3.0) * float(self.box_h[src_box])
            d_min = _min_dist_box_to_pt(
                self.box_centers[tgt_box],
                float(self.box_h[tgt_box]),
                self.box_centers[src_box],
            )
            if d_min > 0.0 and (r_s / d_min) <= mac_rho:
                m2p_pairs.append((tgt_leaf, src_box))
                return
            if self.box_is_leaf[src_box] == 1:
                src_leaf = int(self.box_to_leaf[src_box])
                if int(self.box_level[src_box]) == int(self.box_level[tgt_box]) + 1:
                    h_c = float(self.box_h[tgt_box])
                    q4 = np.round(
                        4.0
                        * (self.box_centers[tgt_box] - self.box_centers[src_box])
                        / h_c
                    ).astype(int)
                    f2c_l34.append(
                        (
                            tgt_leaf,
                            src_leaf,
                            _SHIFT_Q4_TO_IDX[int(q4[0])],
                            _SHIFT_Q4_TO_IDX[int(q4[1])],
                            _SHIFT_Q4_TO_IDX[int(q4[2])],
                            int(self.box_level[tgt_box]),
                        )
                    )
                else:
                    p2p_pairs.append((tgt_leaf, src_leaf))
                return
            for ch in self.box_children[src_box]:
                if ch >= 0:
                    _descend_list3(tgt_leaf, tgt_box, int(ch))

        def _descend_list4(src_leaf: int, src_box: int, tgt_box: int) -> None:
            """Assign coarse *src_leaf* -> non-touching finer *tgt_box*."""
            r_t = 0.5 * math.sqrt(3.0) * float(self.box_h[tgt_box])
            d_min = _min_dist_box_to_pt(
                self.box_centers[src_box],
                float(self.box_h[src_box]),
                self.box_centers[tgt_box],
            )
            if d_min > 0.0 and (r_t / d_min) <= mac_rho:
                p2l_pairs.append((tgt_box, src_leaf))
                return
            if self.box_is_leaf[tgt_box] == 1:
                tgt_leaf = int(self.box_to_leaf[tgt_box])
                if int(self.box_level[tgt_box]) == int(self.box_level[src_box]) + 1:
                    h_c = float(self.box_h[src_box])
                    q4 = np.round(
                        4.0
                        * (self.box_centers[tgt_box] - self.box_centers[src_box])
                        / h_c
                    ).astype(int)
                    c2f_l34.append(
                        (
                            tgt_leaf,
                            src_leaf,
                            _SHIFT_Q4_TO_IDX[int(q4[0])],
                            _SHIFT_Q4_TO_IDX[int(q4[1])],
                            _SHIFT_Q4_TO_IDX[int(q4[2])],
                            int(self.box_level[src_box]),
                        )
                    )
                else:
                    p2p_pairs.append((tgt_leaf, src_leaf))
                return
            for ch in self.box_children[tgt_box]:
                if ch >= 0:
                    _descend_list4(src_leaf, src_box, int(ch))

        if not self.is_uniform:
            for c_leaf in range(self.n_leaves):
                c_box = int(self.leaf_box_ids[c_leaf])
                c_lev = int(self.box_level[c_box])
                if c_lev >= self.max_level:
                    continue
                cx, cy, cz = (
                    int(self.box_coords[c_box, 0]),
                    int(self.box_coords[c_box, 1]),
                    int(self.box_coords[c_box, 2]),
                )
                lut = self._level_lookup[c_lev]
                h_c = float(self.box_h[c_box])
                # Visit all 26 same-level colleagues of coarse leaf c_box
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            if dx == 0 and dy == 0 and dz == 0:
                                continue
                            col_box = lut.get((cx + dx, cy + dy, cz + dz))
                            if col_box is None or self.box_is_leaf[col_box] == 1:
                                continue
                            # col_box is subdivided -> inspect children at c_lev + 1
                            for ch in self.box_children[col_box]:
                                if ch < 0:
                                    continue
                                ch_i = int(ch)
                                # Shift = (ctr_ch - ctr_c) / h_c
                                # in {-1.25, -0.75, -0.25, 0.25, 0.75, 1.25}
                                q4_c2f = np.round(
                                    4.0
                                    * (
                                        self.box_centers[ch_i]
                                        - self.box_centers[c_box]
                                    )
                                    / h_c
                                ).astype(int)
                                max_q4 = int(np.max(np.abs(q4_c2f)))
                                if max_q4 <= 3:
                                    # Touching cross-level List-1 pair
                                    # (2:1 balance guarantees ch_i is a leaf)
                                    ch_leaf = int(self.box_to_leaf[ch_i])
                                    if ch_leaf < 0:
                                        raise RuntimeError(
                                            "2:1 balance violated: touching "
                                            "child is not a leaf"
                                        )
                                    c2f_l1.append(
                                        (
                                            ch_leaf,
                                            c_leaf,
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[0])],
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[1])],
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[2])],
                                            c_lev,
                                        )
                                    )
                                    f2c_l1.append(
                                        (
                                            c_leaf,
                                            ch_leaf,
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[0])],
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[1])],
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[2])],
                                            c_lev,
                                        )
                                    )
                                elif self.box_is_leaf[ch_i] == 1:
                                    # Non-touching leaf child -> List-3 / List-4
                                    ch_leaf = int(self.box_to_leaf[ch_i])
                                    c2f_l34.append(
                                        (
                                            ch_leaf,
                                            c_leaf,
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[0])],
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[1])],
                                            _SHIFT_Q4_TO_IDX[int(q4_c2f[2])],
                                            c_lev,
                                        )
                                    )
                                    f2c_l34.append(
                                        (
                                            c_leaf,
                                            ch_leaf,
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[0])],
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[1])],
                                            _SHIFT_Q4_TO_IDX[int(-q4_c2f[2])],
                                            c_lev,
                                        )
                                    )
                                else:
                                    _descend_list3(c_leaf, c_box, ch_i)
                                    _descend_list4(c_leaf, c_box, ch_i)

        def _pack_cross(
            rows: list[tuple[int, int, int, int, int, int]],
        ) -> CrossLevelPairGroup:
            if not rows:
                z = np.zeros(0, dtype=np.int32)
                return CrossLevelPairGroup(
                    z, np.zeros(1, dtype=np.int32), z, z, z, z, z
                )
            rows.sort(key=lambda r: r[0])
            tgts: list[int] = []
            starts: list[int] = [0]
            srcs: list[int] = []
            sxs: list[int] = []
            sys_: list[int] = []
            szs: list[int] = []
            clevs: list[int] = []
            prev_t = -1
            for t, s, sx, sy, sz, cl in rows:
                if t != prev_t:
                    if prev_t >= 0:
                        starts.append(len(srcs))
                    tgts.append(t)
                    prev_t = t
                srcs.append(s)
                sxs.append(sx)
                sys_.append(sy)
                szs.append(sz)
                clevs.append(cl)
            starts.append(len(srcs))
            return CrossLevelPairGroup(
                tgt_leaf_ids=np.ascontiguousarray(tgts, dtype=np.int32),
                group_starts=np.ascontiguousarray(starts, dtype=np.int32),
                pair_src_leaf=np.ascontiguousarray(srcs, dtype=np.int32),
                pair_sx=np.ascontiguousarray(sxs, dtype=np.int32),
                pair_sy=np.ascontiguousarray(sys_, dtype=np.int32),
                pair_sz=np.ascontiguousarray(szs, dtype=np.int32),
                pair_coarse_level=np.ascontiguousarray(clevs, dtype=np.int32),
            )

        def _pack_csr(rows: list[tuple[int, int]]) -> CSRPairGroup:
            if not rows:
                z = np.zeros(0, dtype=np.int32)
                return CSRPairGroup(z, np.zeros(1, dtype=np.int32), z)
            rows.sort(key=lambda r: r[0])
            tgts: list[int] = []
            starts: list[int] = [0]
            srcs: list[int] = []
            prev_t = -1
            for t, s in rows:
                if t != prev_t:
                    if prev_t >= 0:
                        starts.append(len(srcs))
                    tgts.append(t)
                    prev_t = t
                srcs.append(s)
            starts.append(len(srcs))
            return CSRPairGroup(
                tgt_ids=np.ascontiguousarray(tgts, dtype=np.int32),
                group_starts=np.ascontiguousarray(starts, dtype=np.int32),
                src_ids=np.ascontiguousarray(srcs, dtype=np.int32),
            )

        self._cross_list1_c2f = _pack_cross(c2f_l1)
        self._cross_list1_f2c = _pack_cross(f2c_l1)
        self._cross_list34_c2f = _pack_cross(c2f_l34)
        self._cross_list34_f2c = _pack_cross(f2c_l34)
        self._list3_m2p = _pack_csr(m2p_pairs)
        self._list4_p2l = _pack_csr(p2l_pairs)
        self._list34_p2p = _pack_csr(p2p_pairs)

    @property
    def cross_list1_c2f(self) -> CrossLevelPairGroup:
        """Touching coarse-to-fine List-1 pairs."""
        self._build_adaptive_lists()
        assert self._cross_list1_c2f is not None
        return self._cross_list1_c2f

    @property
    def cross_list1_f2c(self) -> CrossLevelPairGroup:
        """Touching fine-to-coarse List-1 pairs."""
        self._build_adaptive_lists()
        assert self._cross_list1_f2c is not None
        return self._cross_list1_f2c

    @property
    def cross_list34_c2f(self) -> CrossLevelPairGroup:
        """Leaf-to-leaf List-4 coarse-to-fine pairs (1D separable SOG)."""
        self._build_adaptive_lists()
        assert self._cross_list34_c2f is not None
        return self._cross_list34_c2f

    @property
    def cross_list34_f2c(self) -> CrossLevelPairGroup:
        """Leaf-to-leaf List-3 fine-to-coarse pairs (1D separable SOG)."""
        self._build_adaptive_lists()
        assert self._cross_list34_f2c is not None
        return self._cross_list34_f2c

    @property
    def list3_m2p(self) -> CSRPairGroup:
        """MAC-safe non-leaf List-3 M2P pairs."""
        self._build_adaptive_lists()
        assert self._list3_m2p is not None
        return self._list3_m2p

    @property
    def list4_p2l(self) -> CSRPairGroup:
        """MAC-safe non-leaf List-4 P2L pairs."""
        self._build_adaptive_lists()
        assert self._list4_p2l is not None
        return self._list4_p2l

    @property
    def list34_p2p(self) -> CSRPairGroup:
        """Smooth GL P2P fallback pairs (if any) for deep non-touching leaves."""
        self._build_adaptive_lists()
        assert self._list34_p2p is not None
        return self._list34_p2p


# ---------------------------------------------------------------------------
# 6. FastSOGVolumeFMM (Uniform & Adaptive Box Code with Zero-OOM List-3/4)
# ---------------------------------------------------------------------------


def _build_sparse_level_m2l_plan_safe(
    level: int,
    coords: np.ndarray,
    ops: Any,
    work_dtype: np.dtype[Any],
    *,
    use_merge_shift: bool = True,
) -> Any:
    """Build host 6-cone M2L plan supporting both shallow and deep adaptive levels.

    Delegates to ``volumential.fmm.fast_native_fmm._build_host_level_m2l_plan``
    for ``level <= 7`` and uses a sparse dictionary lookup for deeper levels.
    """
    from volumential.fmm.exp_m2l import canonical_list2_cone_tables
    from volumential.fmm.fast_native_fmm import (
        _build_host_level_m2l_plan,
        _HostDirectCone,
        _HostLevelM2LPlan,
    )

    nb = 1 << level
    if level <= 7:
        return _build_host_level_m2l_plan(
            level, coords, nb, ops, work_dtype, use_merge_shift=use_merge_shift
        )

    # Zero-OOM dictionary lookup for deep adaptive levels (level >= 8)
    n_lev = int(coords.shape[0])
    _, cone_lut, cid_lut = canonical_list2_cone_tables()
    lut: dict[tuple[int, int, int], int] = {
        (int(coords[i, 0]), int(coords[i, 1]), int(coords[i, 2])): i
        for i in range(n_lev)
    }
    offsets_by_cone: list[list[tuple[int, int, int, int]]] = [[] for _ in range(6)]
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                if max(abs(dx), abs(dy), abs(dz)) < 2:
                    continue
                packed = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                offsets_by_cone[int(cone_lut[packed])].append(
                    (dx, dy, dz, int(cid_lut[packed]))
                )

    direct_cones: list[_HostDirectCone] = []
    n_total_pairs = 0
    for cone_id in range(6):
        starts = np.zeros(n_lev + 1, dtype=np.int32)
        sboxes: list[int] = []
        cids: list[int] = []
        for ti in range(n_lev):
            tx, ty, tz = int(coords[ti, 0]), int(coords[ti, 1]), int(coords[ti, 2])
            tpx, tpy, tpz = tx >> 1, ty >> 1, tz >> 1
            for dx, dy, dz, cid in offsets_by_cone[cone_id]:
                sx, sy, sz = tx - dx, ty - dy, tz - dz
                if (
                    abs((sx >> 1) - tpx) <= 1
                    and abs((sy >> 1) - tpy) <= 1
                    and abs((sz >> 1) - tpz) <= 1
                ):
                    sid = lut.get((sx, sy, sz))
                    if sid is not None:
                        sboxes.append(sid)
                        cids.append(cid)
            starts[ti + 1] = len(sboxes)
        n_p = len(sboxes)
        n_total_pairs += n_p
        direct_cones.append(
            _HostDirectCone(
                starts_dev=starts,
                sbox_dev=np.ascontiguousarray(sboxes, dtype=np.int32),
                cid_dev=np.ascontiguousarray(cids, dtype=np.int32),
                n_pairs=n_p,
            )
        )

    return _HostLevelM2LPlan(
        level=level,
        n_src_lev=n_lev,
        n_tgt_lev=n_lev,
        ops=ops,
        direct_cones=tuple(direct_cones),
        merge_z_pos=None,
        merge_z_neg=None,
        merge_y_pos=None,
        merge_y_neg=None,
        n_total_pairs=n_total_pairs,
    )


def _build_sparse_hierarchy_plan_safe(
    parent_level: int,
    parent_coords: np.ndarray,
    child_coords: np.ndarray,
    *,
    order: int,
    root_extent: float,
    kappa: float,
    work_dtype: np.dtype[Any],
    use_rsr: bool,
) -> Any:
    """Build pure-host M2M/L2L plan without dense ``nb_p^3`` tables past level 7."""
    from volumential.fmm.exp_m2l import (
        _sh_mode_parities,
        build_exp_rsr_m2m_operators,
        build_octant_m2m_matrix,
    )
    from volumential.fmm.fast_native_fmm import (
        _build_host_hierarchy_plan,
        _HostHierarchyPlan,
    )

    if parent_level <= 7:
        return _build_host_hierarchy_plan(
            parent_level,
            parent_coords,
            child_coords,
            order=order,
            root_extent=root_extent,
            kappa=kappa,
            work_dtype=work_dtype,
            use_rsr=use_rsr,
        )

    n_ch = int(child_coords.shape[0])
    n_p_tot = int(parent_coords.shape[0])
    if n_ch == 0 or n_p_tot == 0:
        return None
    dt = np.dtype(work_dtype)
    p_lut: dict[tuple[int, int, int], int] = {
        (
            int(parent_coords[i, 0]),
            int(parent_coords[i, 1]),
            int(parent_coords[i, 2]),
        ): i
        for i in range(n_p_tot)
    }
    child_parents = np.array(
        [
            p_lut[
                (
                    int(child_coords[i, 0]) >> 1,
                    int(child_coords[i, 1]) >> 1,
                    int(child_coords[i, 2]) >> 1,
                )
            ]
            for i in range(n_ch)
        ],
        dtype=np.int32,
    )
    child_octs = (
        (1 - (child_coords[:, 0] & 1))
        | ((1 - (child_coords[:, 1] & 1)) << 1)
        | ((1 - (child_coords[:, 2] & 1)) << 2)
    ).astype(np.int32)
    uniq_parents, inv_p = np.unique(child_parents, return_inverse=True)
    n_par = int(uniq_parents.size)
    c_local = np.arange(n_ch, dtype=np.int32)
    c_ids = np.zeros((n_par, 8), dtype=np.int32)
    c_val = np.zeros((n_par, 8), dtype=dt)
    c_ids[inv_p, child_octs] = c_local
    c_val[inv_p, child_octs] = dt.type(1.0)
    b_child = float(root_extent) * (0.5 ** (parent_level + 1))
    n_sh = (int(order) + 1) ** 2
    if use_rsr:
        rsr_ops = build_exp_rsr_m2m_operators(
            int(order), kappa_b_child=float(kappa) * b_child
        )
        t_m2m_h = np.zeros((1, 1), dtype=dt)
        t_l2l_val_h = np.zeros((1, 1, 1), dtype=dt)
        t_l2l_row_h = np.zeros((1, 1, 1), dtype=np.int32)
    else:
        rsr_ops = None
        t_m2m_raw = build_octant_m2m_matrix(
            int(order), kappa_b_child=float(kappa) * b_child
        )
        t_m2m_h = np.ascontiguousarray(t_m2m_raw.T, dtype=dt)
        sh_pars = _sh_mode_parities(int(order))
        par_groups = [
            np.flatnonzero(sh_pars == kp).astype(np.int32) for kp in range(8)
        ]
        k_par_max = max(int(g.size) for g in par_groups)
        t_l2l_val_h = np.zeros((8, k_par_max, n_sh), dtype=dt)
        t_l2l_row_h = np.zeros((8, k_par_max, n_sh), dtype=np.int32)
        for mu in range(n_sh):
            p_mu = int(sh_pars[mu])
            for k in range(8):
                rows = par_groups[k ^ p_mu]
                nr = int(rows.size)
                if nr > 0:
                    t_l2l_val_h[k, :nr, mu] = t_m2m_raw[rows, mu].astype(
                        dt, copy=False
                    )
                    t_l2l_row_h[k, :nr, mu] = rows

    return _HostHierarchyPlan(
        parent_level=parent_level,
        child_level=parent_level + 1,
        n_parents=n_par,
        n_active_children=n_ch,
        child_ids_dev=c_ids,
        child_valid_dev=c_val,
        parent_local_ids_dev=np.ascontiguousarray(uniq_parents, dtype=np.int32),
        active_child_parent_dev=np.ascontiguousarray(inv_p, dtype=np.int32),
        active_child_oct_dev=np.ascontiguousarray(child_octs, dtype=np.int32),
        active_child_dst_dev=c_local,
        t_m2m_dev=t_m2m_h,
        t_l2l_val_dev=np.ascontiguousarray(t_l2l_val_h),
        t_l2l_row_dev=np.ascontiguousarray(t_l2l_row_h),
        use_rsr_m2m=use_rsr,
        rsr_ops=rsr_ops,
    )


class FastSOGVolumeFMM:
    """Pareto-optimal uniform & adaptive 3D volume box code (Laplace & Yukawa).

    Combines:

    - **Near-field same-level List-1**: :class:`FastSOGList1Engine` (compiled
      C99 + OpenMP + AVX2/FMA 3-stage separable parity-folded SOG sweeps).
    - **Cross-level touching List-1 & leaf-to-leaf List-3/List-4**: zero-OOM
      1D separable SOG cross-level tables (KB storage, zero dense 3D matrices).
    - **Far-field List-2**: zero-JIT compiled C99+OpenMP 6-cone exponential
      M2L and :math:`O(p^3)` cyclic RSR M2M/L2L (reusing operator builders
      from :mod:`volumential.fmm.exp_m2l` and
      :mod:`volumential.fmm.fast_native_fmm`).
    - **Non-leaf adaptive List-3/List-4**: zero-storage compiled C99+OpenMP
      MAC-safe M2P/P2L and smooth Gauss--Legendre P2P.
    """

    def __init__(
        self,
        tree: VolumeOctree3D,
        *,
        quad_order: int,
        kernel: ParetoKernelKind = "laplace",
        kappa: float = 0.0,
        tol: float = 1.0e-9,
        order: int | None = None,
        use_merge_shift: bool = True,
        backend: ParetoBackend = "auto",
    ) -> None:
        t0 = time.perf_counter()
        self.tree: VolumeOctree3D = tree
        self.quad_order: int = int(quad_order)
        self.n_q: int = self.quad_order**3
        self.kernel: ParetoKernelKind = kernel
        self.kappa: float = float(kappa)
        self.tol: float = float(tol)
        self.backend: ParetoBackend = backend
        self.n_leaves: int = tree.n_leaves
        self.n_dof: int = self.n_leaves * self.n_q

        # Unit Gauss-Legendre nodes and weights on [-0.5, 0.5]^3
        xi_raw, w_raw = leggauss(self.quad_order)
        xi_u = 0.5 * xi_raw
        w_u = 0.5 * w_raw
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        self._unit_pts = np.ascontiguousarray(
            np.column_stack((gx.ravel(), gy.ravel(), gz.ravel())), dtype=np.float64
        )
        self._unit_w = np.ascontiguousarray(
            np.einsum("i,j,k->ijk", w_u, w_u, w_u).ravel(), dtype=np.float64
        )

        # 1. Build FastSOGList1Engine(s)
        need_cross = not tree.is_uniform
        self._sog_by_level: dict[int, FastSOGList1Engine] = {}
        self._same_topos = tree.same_level_leaf_topologies()
        if self.kernel == "laplace":
            # Scale-invariant: ONE unit-box SOG engine serves ALL levels!
            self._unit_sog = FastSOGList1Engine(
                self.quad_order,
                kernel="laplace",
                kappa=0.0,
                box_extent=1.0,
                tol=self.tol,
                cross_level=need_cross,
            )
            for lev in self._same_topos:
                self._sog_by_level[lev] = self._unit_sog
        else:
            self._unit_sog = None
            active_levels = set(self._same_topos.keys())
            if need_cross:
                for grp in (
                    tree.cross_list1_c2f,
                    tree.cross_list1_f2c,
                    tree.cross_list34_c2f,
                    tree.cross_list34_f2c,
                ):
                    if grp.n_pairs > 0:
                        active_levels.update(
                            int(x) for x in np.unique(grp.pair_coarse_level)
                        )
            for lev in sorted(active_levels):
                h_l = tree.root_extent * (0.5**lev)
                self._sog_by_level[lev] = FastSOGList1Engine(
                    self.quad_order,
                    kernel="yukawa",
                    kappa=self.kappa,
                    box_extent=h_l,
                    tol=self.tol,
                    cross_level=need_cross,
                )

        # 2. Far-field ExpM2L hierarchy (only needed if tree.max_level >= 2)
        self._has_far: bool = tree.max_level >= 2
        self.order: int = 0
        self.n_sh: int = 0
        self._m2l_plans: dict[int, Any] = {}
        self._hier_plans: dict[int, Any] = {}
        self._p2m_mats: dict[int, np.ndarray] = {}
        self._l2p_mats_t: dict[int, np.ndarray] = {}
        self._scratch: Any = None
        self._wh_signs: np.ndarray = np.empty(0, dtype=np.float64)
        self._par_xor: np.ndarray = np.empty((0, 0), dtype=np.int32)
        self._a_nm: np.ndarray = np.empty(0, dtype=np.float64)
        self._b_nm: np.ndarray = np.empty(0, dtype=np.float64)
        self._sec_c: np.ndarray = np.empty(0, dtype=np.float64)
        self._sub_c: np.ndarray = np.empty(0, dtype=np.float64)

        if self._has_far:
            from volumential.fmm.exp_m2l import (
                eval_regular_solid_harmonics,
                select_exp_m2l_order,
            )
            from volumential.fmm.fast_native_fmm import _get_host_level_m2l_ops
            from volumential.fmm.pde_recurrence.recurrences import (
                laplace_3d_recurrence_tables,
            )

            max_kb = self.kappa * tree.root_extent * (0.5 ** min(2, tree.max_level))
            order_tol = (
                self.tol if self.tol <= 1.0e-9 else (0.05 * self.tol)
            )
            base_p = select_exp_m2l_order(order_tol, kappa_b=max_kb)
            if self.tol <= 2.0e-9:
                base_p = max(base_p, 25)
            if self.tol <= 2.0e-10:
                base_p = max(base_p, 27)
            if not tree.is_uniform:
                # Ensure MAC rho <= 0.36 converges below tol for List-3/4 M2P/P2L
                mac_p = math.ceil(math.log(0.1 * self.tol) / math.log(0.36))
                base_p = max(base_p, min(mac_p, _MAX_C_SH_P))
            self.order = int(base_p if order is None else order)
            self.n_sh = (self.order + 1) ** 2
            work_dt = np.dtype(np.float64)
            m2l_tol = max(1.0e-13, 0.25 * self.tol)

            # Build per-level ExpM2L & O(p^3) RSR plans for levels 2..max_level
            for lev in range(2, tree.n_levels):
                b0 = int(tree.level_starts[lev])
                b1 = int(tree.level_starts[lev + 1])
                if b1 <= b0:
                    continue
                b_l = tree.root_extent * (0.5**lev)
                ops = _get_host_level_m2l_ops(
                    self.order, b_l, self.kappa, m2l_tol, work_dt
                )
                self._m2l_plans[lev] = _build_sparse_level_m2l_plan_safe(
                    lev,
                    tree.box_coords[b0:b1],
                    ops,
                    work_dt,
                    use_merge_shift=use_merge_shift,
                )

            for plev in range(2, tree.max_level):
                pb0 = int(tree.level_starts[plev])
                pb1 = int(tree.level_starts[plev + 1])
                cb0 = int(tree.level_starts[plev + 1])
                cb1 = int(tree.level_starts[plev + 2])
                if pb1 > pb0 and cb1 > cb0:
                    hp = _build_sparse_hierarchy_plan_safe(
                        plev,
                        tree.box_coords[pb0:pb1],
                        tree.box_coords[cb0:cb1],
                        order=self.order,
                        root_extent=tree.root_extent,
                        kappa=self.kappa,
                        work_dtype=work_dt,
                        use_rsr=True,
                    )
                    if hp is not None:
                        self._hier_plans[plev] = hp

            # P2M & L2P matrices (one shared unit matrix for Laplace!)
            if self.kernel == "laplace":
                p2m_u, l2p_u = _cached_unit_laplace_p2m_l2p(
                    self.order, self.quad_order
                )
                for lev in self._same_topos:
                    self._p2m_mats[lev] = p2m_u
                    self._l2p_mats_t[lev] = l2p_u
            else:
                for lev in self._same_topos:
                    h_l = tree.root_extent * (0.5**lev)
                    r_mat = eval_regular_solid_harmonics(
                        self.order,
                        self._unit_pts[:, 0],
                        self._unit_pts[:, 1],
                        self._unit_pts[:, 2],
                        kappa_b=self.kappa * h_l,
                    )
                    self._p2m_mats[lev] = np.ascontiguousarray(
                        ((h_l**3) * self._unit_w)[:, None] * r_mat,
                        dtype=np.float64,
                    )
                    self._l2p_mats_t[lev] = np.ascontiguousarray(
                        r_mat.T, dtype=np.float64
                    )

            if not tree.is_uniform:
                a_nm, b_nm, _, sec_c, sub_c = laplace_3d_recurrence_tables(
                    self.order
                )
                self._a_nm = np.ascontiguousarray(a_nm, dtype=np.float64)
                self._b_nm = np.ascontiguousarray(b_nm, dtype=np.float64)
                self._sec_c = np.ascontiguousarray(sec_c, dtype=np.float64)
                self._sub_c = np.ascontiguousarray(sub_c, dtype=np.float64)
                (
                    self._a_mat_2d,
                    self._b_mat_2d,
                    self._sec_shift_2d,
                    self._sh_cos_2d,
                    self._sh_sin_2d,
                ) = _build_sh_2d_tables(
                    self.order, self._a_nm, self._b_nm, self._sec_c, self._sub_c
                )

        self._dmk_buf_pool: dict[
            tuple[str, tuple[int, ...]], np.ndarray
        ] = {}
        self.setup_time_s: float = time.perf_counter() - t0
        self.last_timing: ParetoVolumeTiming | None = None

    def _dmk_tmp(self, slot: str, shape: tuple[int, ...]) -> np.ndarray:
        """Return a reusable scratch buffer for small DMK tensors (<= 1 MiB)."""
        nbytes = 8
        for d in shape:
            nbytes *= d
        if nbytes <= 1_000_000:
            key = (slot, shape)
            arr = self._dmk_buf_pool.get(key)
            if arr is not None:
                return arr
            arr = np.empty(shape, dtype=np.float64)
            if len(self._dmk_buf_pool) < 12:
                self._dmk_buf_pool[key] = arr
            return arr
        return np.empty(shape, dtype=np.float64)

    def _apply_cross_group(
        self,
        direction: Literal["c2f", "f2c"],
        grp: CrossLevelPairGroup,
        f_leaves: np.ndarray,
        out_leaves: np.ndarray,
    ) -> int:
        """Apply a cross-level pair group via 1D separable SOG, returning FLOPs."""
        if grp.n_pairs == 0:
            return 0
        if self.kernel == "laplace":
            assert self._unit_sog is not None
            h_coarse = self.tree.root_extent * (
                0.5 ** grp.pair_coarse_level.astype(np.float64)
            )
            scales = np.ascontiguousarray(h_coarse * h_coarse, dtype=np.float64)
            self._unit_sog.apply_cross_level(
                direction,
                grp.tgt_leaf_ids,
                grp.group_starts,
                grp.pair_src_leaf,
                grp.pair_sx,
                grp.pair_sy,
                grp.pair_sz,
                scales,
                f_leaves,
                out_leaves,
                backend=self.backend,
            )
            return (
                grp.n_pairs
                * 6
                * (self.quad_order**4)
                * max(1, self._unit_sog.n_terms // 2)
            )

        # Yukawa: dispatch per distinct coarse level
        flops = 0
        for c_lev in np.unique(grp.pair_coarse_level):
            cl = int(c_lev)
            eng = self._sog_by_level[cl]
            h_c = self.tree.root_extent * (0.5**cl)
            # Filter pairs belonging to this coarse level
            rows: list[tuple[int, int, int, int, int]] = []
            for g in range(int(grp.tgt_leaf_ids.size)):
                tl = int(grp.tgt_leaf_ids[g])
                for ip in range(
                    int(grp.group_starts[g]), int(grp.group_starts[g + 1])
                ):
                    if int(grp.pair_coarse_level[ip]) == cl:
                        rows.append(
                            (
                                tl,
                                int(grp.pair_src_leaf[ip]),
                                int(grp.pair_sx[ip]),
                                int(grp.pair_sy[ip]),
                                int(grp.pair_sz[ip]),
                            )
                        )
            if not rows:
                continue
            tgts: list[int] = []
            starts: list[int] = [0]
            srcs, sxs, sys_, szs = [], [], [], []
            prev_t = -1
            for t, s, sx, sy, sz in rows:
                if t != prev_t:
                    if prev_t >= 0:
                        starts.append(len(srcs))
                    tgts.append(t)
                    prev_t = t
                srcs.append(s)
                sxs.append(sx)
                sys_.append(sy)
                szs.append(sz)
            starts.append(len(srcs))
            scales = np.full(len(srcs), h_c * h_c, dtype=np.float64)
            eng.apply_cross_level(
                direction,
                np.ascontiguousarray(tgts, dtype=np.int32),
                np.ascontiguousarray(starts, dtype=np.int32),
                np.ascontiguousarray(srcs, dtype=np.int32),
                np.ascontiguousarray(sxs, dtype=np.int32),
                np.ascontiguousarray(sys_, dtype=np.int32),
                np.ascontiguousarray(szs, dtype=np.int32),
                scales,
                f_leaves,
                out_leaves,
                backend=self.backend,
            )
            flops += len(srcs) * 6 * (self.quad_order**4) * max(1, eng.n_terms // 2)
        return flops

    def solve(self, f_leaves: np.ndarray) -> np.ndarray:
        """Evaluate the 3D volume potential on leaf densities *f_leaves*.

        :arg f_leaves: Nodal source values of shape ``(n_leaves, q^3)`` or
            flat ``(n_dof,)``.
        :returns: Volume potential matching the shape of *f_leaves*.
        """
        arr = np.asarray(f_leaves, dtype=np.float64)
        orig_shape = arr.shape
        if arr.ndim == 1 and arr.size == self.n_dof:
            f_2d = np.ascontiguousarray(
                arr.reshape(self.n_leaves, self.n_q), dtype=np.float64
            )
        elif arr.shape == (self.n_leaves, self.n_q):
            f_2d = np.ascontiguousarray(arr, dtype=np.float64)
        else:
            raise ValueError(
                f"Expected f_leaves shape {(self.n_leaves, self.n_q)} or "
                f"({self.n_dof},), got {arr.shape}"
            )

        t_tot0 = time.perf_counter()
        out = np.zeros((self.n_leaves, self.n_q), dtype=np.float64)
        counted_flops = 0

        # 1. Near-field same-level List-1 via FastSOGList1Engine
        t0 = time.perf_counter()
        for lev, (lids, topo) in self._same_topos.items():
            eng = self._sog_by_level[lev]
            h_l = self.tree.root_extent * (0.5**lev)
            out_scale = (h_l * h_l) if self.kernel == "laplace" else 1.0
            if lids.size == self.n_leaves:
                eng.apply_sparse_level(
                    topo, f_2d, out_s0=out, out_scale=out_scale, backend=self.backend
                )
            else:
                f_sub = np.ascontiguousarray(f_2d[lids], dtype=np.float64)
                u_sub = eng.apply_sparse_level(
                    topo, f_sub, out_scale=out_scale, backend=self.backend
                )
                out[lids] += u_sub
            counted_flops += eng.flop_report().total_flops_per_box * int(lids.size)
        if self._unit_sog is not None:
            self._unit_sog._sog_ws_cache.clear()
        for eng_l in self._sog_by_level.values():
            eng_l._sog_ws_cache.clear()
        t_near = time.perf_counter() - t0

        # 2. Cross-level List-1 & leaf-to-leaf List-3/List-4 (1D separable SOG)
        t0 = time.perf_counter()
        if not self.tree.is_uniform:
            counted_flops += self._apply_cross_group(
                "c2f", self.tree.cross_list1_c2f, f_2d, out
            )
            counted_flops += self._apply_cross_group(
                "f2c", self.tree.cross_list1_f2c, f_2d, out
            )
            counted_flops += self._apply_cross_group(
                "c2f", self.tree.cross_list34_c2f, f_2d, out
            )
            counted_flops += self._apply_cross_group(
                "f2c", self.tree.cross_list34_f2c, f_2d, out
            )
            if self.tree.list34_p2p.n_pairs > 0:
                p2p = self.tree.list34_p2p
                use_native_p2p = (
                    self.backend in ("auto", "c") and pareto_native_c_available()
                )
                if use_native_p2p:
                    from loopty import Rows

                    from volumential.fmm._pareto_kernels import (
                        native_c_pareto_kernel,
                    )

                    k_p2p = native_c_pareto_kernel(
                        "smooth_p2p",
                        "<f8",
                        is_yukawa=(self.kappa > 0.0),
                        parallel=True,
                    )
                    k_p2p(
                        np.ascontiguousarray(p2p.tgt_ids, dtype=np.int32),
                        Rows(
                            np.ascontiguousarray(p2p.src_ids, dtype=np.int32),
                            offsets=np.ascontiguousarray(
                                p2p.group_starts, dtype=np.int32
                            ),
                        ),
                        self._unit_pts,
                        self._unit_w,
                        self.tree.leaf_centers,
                        self.tree.leaf_h,
                        float(self.kappa),
                        f_2d,
                        out,
                    )
                else:
                    for g in range(int(p2p.tgt_ids.size)):
                        tl = int(p2p.tgt_ids[g])
                        t_pts = (
                            self.tree.leaf_centers[tl][None, :]
                            + self.tree.leaf_h[tl] * self._unit_pts
                        )
                        for ip in range(
                            int(p2p.group_starts[g]), int(p2p.group_starts[g + 1])
                        ):
                            sl = int(p2p.src_ids[ip])
                            s_pts = (
                                self.tree.leaf_centers[sl][None, :]
                                + self.tree.leaf_h[sl] * self._unit_pts
                            )
                            diff = t_pts[:, None, :] - s_pts[None, :, :]
                            r = np.sqrt(np.sum(diff * diff, axis=2))
                            g_k = (
                                (_INV_4PI / r)
                                if self.kappa == 0.0
                                else (_INV_4PI * np.exp(-self.kappa * r) / r)
                            )
                            w_s = (
                                (self.tree.leaf_h[sl] ** 3) * self._unit_w * f_2d[sl]
                            )
                            out[tl] += g_k @ w_s
                counted_flops += p2p.n_pairs * self.n_q * self.n_q * 12
        t_cross = time.perf_counter() - t0

        # 3. Far-field List-2 (+ non-leaf List-3 M2P & List-4 P2L)
        t0 = time.perf_counter()
        if self._has_far:
            use_native = (
                self.backend in ("auto", "c") and pareto_native_c_available()
            )
            if self.backend == "c" and not use_native:
                raise RuntimeError(
                    "Compiled Loopty Pareto backend requested but unavailable"
                )

            mpoles_all = np.zeros((self.tree.n_boxes, self.n_sh), dtype=np.float64)
            locals_all = np.zeros((self.tree.n_boxes, self.n_sh), dtype=np.float64)

            # 3a. P2M at every leaf level >= 2
            for lev, (lids, _) in self._same_topos.items():
                if lev < 2:
                    continue
                b_ids = self.tree.leaf_box_ids[lids]
                p2m_m = self._p2m_mats[lev]
                vol_scale = (
                    (self.tree.root_extent * (0.5**lev)) ** 3
                    if self.kernel == "laplace"
                    else 1.0
                )
                f_src = (
                    f_2d
                    if lids.size == self.n_leaves
                    else np.ascontiguousarray(f_2d[lids])
                )
                if use_native:
                    from volumential.fmm._pareto_kernels import (
                        native_c_pareto_kernel,
                    )

                    mp_sub = np.empty((int(lids.size), self.n_sh), dtype=np.float64)
                    k_mm = native_c_pareto_kernel(
                        "batched_matmul",
                        "<f8",
                        accumulate=False,
                        parallel=(lids.size >= 4),
                    )
                    k_mm(f_src, p2m_m, mp_sub)
                    if vol_scale != 1.0:
                        mp_sub *= vol_scale
                    mpoles_all[b_ids] = mp_sub
                else:
                    mpoles_all[b_ids] = (f_src @ p2m_m) * vol_scale
                counted_flops += 2 * int(lids.size) * self.n_q * self.n_sh

            # 3b. Upward O(p^3) RSR M2M from max_level - 1 down to 2
            for plev in range(self.tree.max_level - 1, 1, -1):
                hp = self._hier_plans.get(plev)
                if hp is None:
                    continue
                pb0, pb1 = (
                    int(self.tree.level_starts[plev]),
                    int(self.tree.level_starts[plev + 1]),
                )
                cb0, cb1 = (
                    int(self.tree.level_starts[plev + 1]),
                    int(self.tree.level_starts[plev + 2]),
                )
                mp_p = np.ascontiguousarray(mpoles_all[pb0:pb1])
                mp_c = np.ascontiguousarray(mpoles_all[cb0:cb1])
                self._run_rsr_m2m(hp, mp_c, mp_p, use_native)
                mpoles_all[pb0:pb1] = mp_p

            # 3c. List-2 zero-JIT 6-cone ExpM2L at levels 2..max_level
            for lev, plan in self._m2l_plans.items():
                b0, b1 = (
                    int(self.tree.level_starts[lev]),
                    int(self.tree.level_starts[lev + 1]),
                )
                mp_l = np.ascontiguousarray(mpoles_all[b0:b1])
                loc_l = np.zeros((b1 - b0, self.n_sh), dtype=np.float64)
                self._run_level_m2l(plan, mp_l, loc_l, use_native)
                locals_all[b0:b1] += loc_l
                counted_flops += int(plan.n_total_pairs) * self.n_sh * 8

            # 3d. Non-leaf adaptive List-3 M2P & List-4 P2L (zero stored matrices!)
            if not self.tree.is_uniform:
                l3 = self.tree.list3_m2p
                if l3.n_pairs > 0:
                    if use_native:
                        from loopty import Rows

                        from volumential.fmm._pareto_kernels import (
                            native_c_pareto_kernel,
                        )

                        k_m2p = native_c_pareto_kernel(
                            "sh_m2p",
                            "<f8",
                            is_yukawa=(self.kappa > 0.0),
                            parallel=True,
                        )
                        k_m2p(
                            np.ascontiguousarray(l3.tgt_ids, dtype=np.int32),
                            Rows(
                                np.ascontiguousarray(l3.src_ids, dtype=np.int32),
                                offsets=np.ascontiguousarray(
                                    l3.group_starts, dtype=np.int32
                                ),
                            ),
                            self._unit_pts,
                            self.tree.leaf_centers,
                            self.tree.leaf_h,
                            self.tree.box_centers,
                            self.tree.box_h,
                            float(self.kappa),
                            self._a_mat_2d,
                            self._b_mat_2d,
                            self._sec_shift_2d,
                            self._sh_cos_2d,
                            self._sh_sin_2d,
                            mpoles_all,
                            out,
                        )
                    else:
                        self._eval_m2p_numpy(l3, mpoles_all, out)
                    counted_flops += l3.n_pairs * self.n_q * self.n_sh * 4

                l4 = self.tree.list4_p2l
                if l4.n_pairs > 0:
                    if use_native:
                        from loopty import Rows

                        from volumential.fmm._pareto_kernels import (
                            native_c_pareto_kernel,
                        )

                        k_p2l = native_c_pareto_kernel(
                            "sh_p2l",
                            "<f8",
                            is_yukawa=(self.kappa > 0.0),
                            parallel=True,
                        )
                        k_p2l(
                            np.ascontiguousarray(l4.tgt_ids, dtype=np.int32),
                            Rows(
                                np.ascontiguousarray(l4.src_ids, dtype=np.int32),
                                offsets=np.ascontiguousarray(
                                    l4.group_starts, dtype=np.int32
                                ),
                            ),
                            self._unit_pts,
                            self._unit_w,
                            self.tree.leaf_centers,
                            self.tree.leaf_h,
                            self.tree.box_centers,
                            self.tree.box_h,
                            float(self.kappa),
                            self._a_mat_2d,
                            self._b_mat_2d,
                            self._sec_shift_2d,
                            self._sh_cos_2d,
                            self._sh_sin_2d,
                            f_2d,
                            locals_all,
                        )
                    else:
                        self._eval_p2l_numpy(l4, f_2d, locals_all)
                    counted_flops += l4.n_pairs * self.n_q * self.n_sh * 4

            # 3e. Downward O(p^3) RSR L2L from 2 to max_level - 1
            del mpoles_all
            for plev in range(2, self.tree.max_level):
                hp = self._hier_plans.get(plev)
                if hp is None:
                    continue
                pb0, pb1 = (
                    int(self.tree.level_starts[plev]),
                    int(self.tree.level_starts[plev + 1]),
                )
                cb0, cb1 = (
                    int(self.tree.level_starts[plev + 1]),
                    int(self.tree.level_starts[plev + 2]),
                )
                loc_p = np.ascontiguousarray(locals_all[pb0:pb1])
                loc_c = np.ascontiguousarray(locals_all[cb0:cb1])
                self._run_rsr_l2l(hp, loc_p, loc_c, use_native)
                locals_all[cb0:cb1] = loc_c

            # 3f. L2P at every leaf level >= 2
            for lev, (lids, _) in self._same_topos.items():
                if lev < 2:
                    continue
                b_ids = self.tree.leaf_box_ids[lids]
                l2p_t = self._l2p_mats_t[lev]
                loc_sub = np.ascontiguousarray(locals_all[b_ids])
                if use_native and lids.size == self.n_leaves:
                    from volumential.fmm._pareto_kernels import (
                        native_c_pareto_kernel,
                    )

                    k_mm_a = native_c_pareto_kernel(
                        "batched_matmul",
                        "<f8",
                        accumulate=True,
                        parallel=(lids.size >= 4),
                    )
                    k_mm_a(loc_sub, l2p_t, out)
                elif use_native:
                    from volumential.fmm._pareto_kernels import (
                        native_c_pareto_kernel,
                    )

                    u_sub = np.empty((int(lids.size), self.n_q), dtype=np.float64)
                    k_mm_w = native_c_pareto_kernel(
                        "batched_matmul",
                        "<f8",
                        accumulate=False,
                        parallel=(lids.size >= 4),
                    )
                    k_mm_w(loc_sub, l2p_t, u_sub)
                    out[lids] += u_sub
                elif lids.size == self.n_leaves:
                    out += loc_sub @ l2p_t
                else:
                    out[lids] += loc_sub @ l2p_t
                counted_flops += 2 * int(lids.size) * self.n_q * self.n_sh
        t_far = time.perf_counter() - t0

        t_tot = time.perf_counter() - t_tot0
        self.last_timing = ParetoVolumeTiming(
            setup_s=self.setup_time_s,
            near_s=t_near,
            far_s=t_far,
            cross_level_s=t_cross,
            total_s=t_tot,
            counted_flops=counted_flops,
            attained_gflops=(counted_flops / max(t_tot, 1.0e-12)) * 1.0e-9,
            peak_rss_mb=_read_vmhwm_mb(),
            n_boxes=self.tree.n_boxes,
            n_leaves=self.n_leaves,
            n_dof=self.n_dof,
        )
        return out.reshape(orig_shape)

    def _run_rsr_m2m(
        self, hp: Any, mp_c: np.ndarray, mp_p: np.ndarray, use_native: bool
    ) -> None:
        """Execute zero-JIT O(p^3) RSR M2M via Loopty Native-C or NumPy fallback."""
        if hp.n_parents == 0:
            return
        rsr = hp.rsr_ops
        if use_native and rsr.is_cyclic:
            from loopty import Rows

            from volumential.fmm._pareto_kernels import native_c_pareto_kernel

            n_par = int(hp.n_parents)
            n_sh = int(rsr.n_sh)
            c_ids = np.ascontiguousarray(
                hp.child_ids_dev, dtype=np.int32
            ).reshape(n_par, 8)
            c_val = np.ascontiguousarray(
                hp.child_valid_dev, dtype=np.float64
            ).reshape(n_par, 8)
            safe_ids = np.where(c_ids >= 0, c_ids, 0)
            half_pow = np.ascontiguousarray(rsr.half_pow, dtype=np.float64)
            sz_sign = np.ascontiguousarray(rsr.sz_sign, dtype=np.float64)
            sz_par = np.ascontiguousarray(rsr.sz_par, dtype=np.int32)
            tz_offs = np.ascontiguousarray(rsr.tz_offs, dtype=np.int32)
            tz_cols = Rows(
                np.ascontiguousarray(rsr.tz_cols, dtype=np.int32),
                offsets=tz_offs,
            )
            tz_vals = Rows(
                np.ascontiguousarray(rsr.tz_vals, dtype=np.float64),
                offsets=tz_offs,
            )
            c_offs = np.ascontiguousarray(rsr.c_offs, dtype=np.int32)
            c_cols = Rows(
                np.ascontiguousarray(rsr.c_cols, dtype=np.int32),
                offsets=c_offs,
            )
            c_vals = Rows(
                np.ascontiguousarray(rsr.c_vals, dtype=np.float64),
                offsets=c_offs,
            )
            k_col = native_c_pareto_kernel(
                "exp_rsr_collapse_step", "<f8", parallel=True
            )
            vp1 = np.ascontiguousarray(
                (c_val[:, :4, None] * half_pow[None, None, :])
                * mp_c[safe_ids[:, :4]],
                dtype=np.float64,
            ).reshape(4 * n_par, n_sh)
            vn1 = np.ascontiguousarray(
                (c_val[:, 4:, None] * half_pow[None, None, :])
                * mp_c[safe_ids[:, 4:]],
                dtype=np.float64,
            ).reshape(4 * n_par, n_sh)
            buf4 = np.empty((4 * n_par, n_sh), dtype=np.float64)
            k_col(
                vp1, vn1, sz_sign, sz_par, tz_cols, tz_vals, c_cols, c_vals, buf4
            )
            b4v = buf4.reshape(n_par, 4, n_sh)
            vp2 = np.ascontiguousarray(b4v[:, :2, :]).reshape(2 * n_par, n_sh)
            vn2 = np.ascontiguousarray(b4v[:, 2:, :]).reshape(2 * n_par, n_sh)
            buf2 = np.empty((2 * n_par, n_sh), dtype=np.float64)
            k_col(
                vp2, vn2, sz_sign, sz_par, tz_cols, tz_vals, c_cols, c_vals, buf2
            )
            b2v = buf2.reshape(n_par, 2, n_sh)
            res = np.empty((n_par, n_sh), dtype=np.float64)
            k_col(
                np.ascontiguousarray(b2v[:, 0, :]),
                np.ascontiguousarray(b2v[:, 1, :]),
                sz_sign,
                sz_par,
                tz_cols,
                tz_vals,
                c_cols,
                c_vals,
                res,
            )
            mp_p[hp.parent_local_ids_dev] += res
            return
        from volumential.fmm.exp_m2l import apply_exp_rsr_m2m_numpy

        apply_exp_rsr_m2m_numpy(
            rsr,
            mp_c,
            hp.child_ids_dev,
            hp.child_valid_dev,
            hp.parent_local_ids_dev,
            mp_p,
        )

    def _run_rsr_l2l(
        self, hp: Any, loc_p: np.ndarray, loc_c: np.ndarray, use_native: bool
    ) -> None:
        """Execute zero-JIT O(p^3) RSR L2L via Loopty Native-C or NumPy fallback."""
        if hp.n_parents == 0 or hp.n_active_children == 0:
            return
        rsr = hp.rsr_ops
        if use_native and rsr.is_cyclic:
            from loopty import Rows

            from volumential.fmm._pareto_kernels import native_c_pareto_kernel

            n_par = int(hp.n_parents)
            n_sh = int(rsr.n_sh)
            sz_sign = np.ascontiguousarray(rsr.sz_sign, dtype=np.float64)
            half_pow = np.ascontiguousarray(rsr.half_pow, dtype=np.float64)
            ct_offs = np.ascontiguousarray(rsr.ct_offs, dtype=np.int32)
            ct_cols = Rows(
                np.ascontiguousarray(rsr.ct_cols, dtype=np.int32),
                offsets=ct_offs,
            )
            ct_vals = Rows(
                np.ascontiguousarray(rsr.ct_vals, dtype=np.float64),
                offsets=ct_offs,
            )
            ev_offs = np.ascontiguousarray(rsr.tz_l2l_ev_offs, dtype=np.int32)
            ev_cols = Rows(
                np.ascontiguousarray(rsr.tz_l2l_ev_cols, dtype=np.int32),
                offsets=ev_offs,
            )
            ev_vals = Rows(
                np.ascontiguousarray(rsr.tz_l2l_ev_vals, dtype=np.float64),
                offsets=ev_offs,
            )
            od_offs = np.ascontiguousarray(rsr.tz_l2l_od_offs, dtype=np.int32)
            od_cols = Rows(
                np.ascontiguousarray(rsr.tz_l2l_od_cols, dtype=np.int32),
                offsets=od_offs,
            )
            od_vals = Rows(
                np.ascontiguousarray(rsr.tz_l2l_od_vals, dtype=np.float64),
                offsets=od_offs,
            )
            k_exp = native_c_pareto_kernel(
                "exp_rsr_expand_step", "<f8", parallel=True
            )
            lp = np.ascontiguousarray(
                loc_p[hp.parent_local_ids_dev], dtype=np.float64
            )
            b2p = np.empty((n_par, n_sh), dtype=np.float64)
            b2n = np.empty((n_par, n_sh), dtype=np.float64)
            k_exp(
                lp,
                sz_sign,
                ct_cols,
                ct_vals,
                ev_cols,
                ev_vals,
                od_cols,
                od_vals,
                b2p,
                b2n,
            )
            b2 = np.ascontiguousarray(np.stack([b2p, b2n], axis=1)).reshape(
                2 * n_par, n_sh
            )
            b4p = np.empty((2 * n_par, n_sh), dtype=np.float64)
            b4n = np.empty((2 * n_par, n_sh), dtype=np.float64)
            k_exp(
                b2,
                sz_sign,
                ct_cols,
                ct_vals,
                ev_cols,
                ev_vals,
                od_cols,
                od_vals,
                b4p,
                b4n,
            )
            b4 = np.ascontiguousarray(
                np.concatenate(
                    [b4p.reshape(n_par, 2, n_sh), b4n.reshape(n_par, 2, n_sh)],
                    axis=1,
                )
            ).reshape(4 * n_par, n_sh)
            b8p = np.empty((4 * n_par, n_sh), dtype=np.float64)
            b8n = np.empty((4 * n_par, n_sh), dtype=np.float64)
            k_exp(
                b4,
                sz_sign,
                ct_cols,
                ct_vals,
                ev_cols,
                ev_vals,
                od_cols,
                od_vals,
                b8p,
                b8n,
            )
            b8 = np.concatenate(
                [b8p.reshape(n_par, 4, n_sh), b8n.reshape(n_par, 4, n_sh)],
                axis=1,
            )
            c_ids = np.ascontiguousarray(
                hp.child_ids_dev, dtype=np.int32
            ).reshape(n_par, 8)
            c_val = np.ascontiguousarray(
                hp.child_valid_dev, dtype=np.float64
            ).reshape(n_par, 8)
            valid = c_val != 0.0
            loc_c[c_ids[valid]] += b8[valid] * half_pow[None, :]
            return
        from volumential.fmm.exp_m2l import apply_exp_rsr_l2l_numpy

        apply_exp_rsr_l2l_numpy(
            rsr,
            loc_p,
            hp.parent_local_ids_dev,
            hp.active_child_parent_dev,
            hp.active_child_oct_dev,
            hp.active_child_dst_dev,
            loc_c,
        )

    def _run_level_m2l(
        self, plan: Any, mp_lev: np.ndarray, loc_lev: np.ndarray, use_native: bool
    ) -> None:
        """Execute zero-JIT 6-cone ExpM2L via Loopty Native-C or NumPy."""
        if plan.n_total_pairs == 0 or mp_lev.shape[0] == 0:
            return
        ops = plan.ops
        n_b = int(mp_lev.shape[0])
        n_sh = int(ops.n_sh)
        n_ch = int(ops.n_ch)
        n_lam = int(ops.n_lam)
        inv_b = float(1.0 / (4.0 * math.pi * ops.box_extent))

        if not use_native:
            self._run_level_m2l_numpy(plan, mp_lev, loc_lev)
            return

        from loopty import Rows

        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        k_wig_w = native_c_pareto_kernel(
            "exp_wigner_rot", "<f8", accumulate=False, parallel=True
        )
        k_wig_a = native_c_pareto_kernel(
            "exp_wigner_rot", "<f8", accumulate=True, parallel=True
        )
        k_m2e_rad = native_c_pareto_kernel("exp_m2e_rad", "<f8", parallel=True)
        k_m2e_az = native_c_pareto_kernel("exp_m2e_az", "<f8", parallel=True)
        k_e2e_csr = native_c_pareto_kernel("exp_e2e_csr", "<f8", parallel=True)
        k_e2l_az = native_c_pareto_kernel("exp_e2l_az", "<f8", parallel=True)
        k_e2l_rad_a = native_c_pareto_kernel(
            "exp_e2l_rad", "<f8", accumulate=True, parallel=True
        )
        k_e2l_rad_w = native_c_pareto_kernel(
            "exp_e2l_rad", "<f8", accumulate=False, parallel=True
        )

        rot_tmp = np.empty((n_b, n_sh), dtype=np.float64)
        loc_rot = np.empty((n_b, n_sh), dtype=np.float64)
        c_pos = np.empty((n_b, n_lam, n_ch), dtype=np.float64)
        c_neg = np.empty((n_b, n_lam, n_ch), dtype=np.float64)
        # Reuse c_pos/c_neg in-place as d_pos/d_neg after k_m2e_az finishes
        d_pos = c_pos
        d_neg = c_neg

        w_col = np.ascontiguousarray(ops.w_col_dev, dtype=np.int32)
        rad_ev_val = np.ascontiguousarray(ops.rad_even_val_dev, dtype=np.float64)
        rad_ev_col = np.ascontiguousarray(ops.rad_even_col_dev, dtype=np.int32)
        rad_od_val = np.ascontiguousarray(ops.rad_odd_val_dev, dtype=np.float64)
        rad_od_col = np.ascontiguousarray(ops.rad_odd_col_dev, dtype=np.int32)
        ch_re_idx = np.ascontiguousarray(ops.ch_re_idx_dev, dtype=np.int32)
        ch_im_idx = np.ascontiguousarray(ops.ch_im_idx_dev, dtype=np.int32)
        ch_is_imag = np.ascontiguousarray(ops.ch_is_imag_dev, dtype=np.int32)
        rad_e2l_val = np.ascontiguousarray(ops.rad_e2l_val_dev, dtype=np.float64)
        sh_to_ch = np.ascontiguousarray(ops.sh_to_ch_dev, dtype=np.int32)
        sh_z_par = np.ascontiguousarray(ops.sh_z_par_dev, dtype=np.float64)

        for ax in range(3):
            cone_pos = 2 * ax
            cone_neg = 2 * ax + 1
            has_pos = plan.direct_cones[cone_pos].n_pairs > 0
            has_neg = plan.direct_cones[cone_neg].n_pairs > 0
            if not has_pos and not has_neg:
                continue

            if ax == 0:
                mp_frame = mp_lev
            else:
                w_fwd = np.ascontiguousarray(
                    ops.w_z2y_dev if ax == 1 else ops.w_z2x_dev, dtype=np.float64
                )
                k_wig_w(mp_lev, w_fwd, w_col, rot_tmp)
                mp_frame = rot_tmp

            k_m2e_rad(
                mp_frame,
                rad_ev_val,
                rad_ev_col,
                rad_od_val,
                rad_od_col,
                c_pos,
                c_neg,
            )

            n_exp_ax = int(ops.rule.mode_counts_by_axis[ax])
            ring_starts = np.ascontiguousarray(
                ops.ring_starts_dev[ax], dtype=np.int32
            )
            ring_modes = Rows(
                np.arange(n_exp_ax, dtype=np.int32), offsets=ring_starts
            )
            az_m2e_re = np.ascontiguousarray(
                ops.az_m2e_re_dev[ax], dtype=np.float64
            )
            az_m2e_im = np.ascontiguousarray(
                ops.az_m2e_im_dev[ax], dtype=np.float64
            )
            az_e2l = np.ascontiguousarray(ops.az_e2l_dev[ax], dtype=np.float64)

            w_re = np.empty((n_b, n_exp_ax), dtype=np.float64)
            w_im = np.empty((n_b, n_exp_ax), dtype=np.float64)
            v_re = np.empty((n_b, n_exp_ax), dtype=np.float64)
            v_im = np.empty((n_b, n_exp_ax), dtype=np.float64)

            for cone_id, c_buf, d_buf, is_act in (
                (cone_pos, c_pos, d_pos, has_pos),
                (cone_neg, c_neg, d_neg, has_neg),
            ):
                if not is_act:
                    d_buf.fill(0.0)
                    continue
                k_m2e_az(
                    c_buf,
                    ring_modes,
                    ch_re_idx,
                    ch_im_idx,
                    az_m2e_re,
                    az_m2e_im,
                    w_re,
                    w_im,
                )
                ms_z = (
                    plan.merge_z_pos
                    if cone_id == 0
                    else (plan.merge_z_neg if cone_id == 1 else None)
                )
                ms_y = (
                    plan.merge_y_pos
                    if cone_id == 2
                    else (plan.merge_y_neg if cone_id == 3 else None)
                )
                if ms_z is not None:
                    u_re = np.empty((ms_z.n_src_slabs, n_exp_ax), dtype=np.float64)
                    u_im = np.empty((ms_z.n_src_slabs, n_exp_ax), dtype=np.float64)
                    q_re = np.empty((ms_z.n_tgt_slabs, n_exp_ax), dtype=np.float64)
                    q_im = np.empty((ms_z.n_tgt_slabs, n_exp_ax), dtype=np.float64)
                    sc_z = np.ascontiguousarray(
                        ms_z.src_children_dev, dtype=np.int32
                    ).reshape(ms_z.n_src_slabs, 4)
                    sc_z = np.where(sc_z >= 0, sc_z, 0).astype(np.int32)
                    sv_z = np.ascontiguousarray(
                        ms_z.src_valid_dev, dtype=np.float64
                    ).reshape(ms_z.n_src_slabs, 4)
                    k_e2e_mrg = native_c_pareto_kernel(
                        "exp_e2e_merge", "<f8", parallel=True
                    )
                    k_e2e_mrg(
                        w_re,
                        w_im,
                        sc_z,
                        sv_z,
                        np.ascontiguousarray(ms_z.merge_re_dev, dtype=np.float64),
                        np.ascontiguousarray(ms_z.merge_im_dev, dtype=np.float64),
                        u_re,
                        u_im,
                    )
                    st_z = np.ascontiguousarray(
                        ms_z.slab_starts_dev, dtype=np.int32
                    )
                    k_e2e_csr(
                        u_re,
                        u_im,
                        np.ascontiguousarray(
                            ms_z.slab_phi_re_dev, dtype=np.float64
                        ),
                        np.ascontiguousarray(
                            ms_z.slab_phi_im_dev, dtype=np.float64
                        ),
                        Rows(
                            np.ascontiguousarray(
                                ms_z.slab_sbox_dev, dtype=np.int32
                            ),
                            offsets=st_z,
                        ),
                        Rows(
                            np.ascontiguousarray(
                                ms_z.slab_cid_dev, dtype=np.int32
                            ),
                            offsets=st_z,
                        ),
                        q_re,
                        q_im,
                    )
                    ts1 = np.ascontiguousarray(ms_z.tgt_slab1_dev, dtype=np.int32)
                    ts1 = np.where(ts1 >= 0, ts1, 0).astype(np.int32)
                    k_e2e_spz = native_c_pareto_kernel(
                        "exp_e2e_split_z", "<f8", parallel=True
                    )
                    k_e2e_spz(
                        q_re,
                        q_im,
                        np.ascontiguousarray(ms_z.tgt_slab0_dev, dtype=np.int32),
                        ts1,
                        np.ascontiguousarray(ms_z.tgt_has1_dev, dtype=np.float64),
                        np.ascontiguousarray(
                            ms_z.tgt_use_decay0_dev, dtype=np.int32
                        ),
                        np.ascontiguousarray(ms_z.tgt_xy_id_dev, dtype=np.int32),
                        np.ascontiguousarray(ms_z.decay_one_dev, dtype=np.float64),
                        np.ascontiguousarray(
                            ms_z.split_xy_re_dev, dtype=np.float64
                        ),
                        np.ascontiguousarray(
                            ms_z.split_xy_im_dev, dtype=np.float64
                        ),
                        v_re,
                        v_im,
                    )
                    del u_re, u_im, q_re, q_im
                elif ms_y is not None:
                    u_re = np.empty((ms_y.n_src_slabs, n_exp_ax), dtype=np.float64)
                    u_im = np.empty((ms_y.n_src_slabs, n_exp_ax), dtype=np.float64)
                    q_re = np.empty((ms_y.n_tgt_slabs, n_exp_ax), dtype=np.float64)
                    q_im = np.empty((ms_y.n_tgt_slabs, n_exp_ax), dtype=np.float64)
                    sc_y = np.ascontiguousarray(
                        ms_y.src_children_dev, dtype=np.int32
                    ).reshape(ms_y.n_src_slabs, 2)
                    sc_y = np.where(sc_y >= 0, sc_y, 0).astype(np.int32)
                    sv_y = np.ascontiguousarray(
                        ms_y.src_valid_dev, dtype=np.float64
                    ).reshape(ms_y.n_src_slabs, 2)
                    k_e2e_mrg = native_c_pareto_kernel(
                        "exp_e2e_merge", "<f8", parallel=True
                    )
                    k_e2e_mrg(
                        w_re,
                        w_im,
                        sc_y,
                        sv_y,
                        np.ascontiguousarray(ms_y.merge_re_dev, dtype=np.float64),
                        np.ascontiguousarray(ms_y.merge_im_dev, dtype=np.float64),
                        u_re,
                        u_im,
                    )
                    st_y = np.ascontiguousarray(
                        ms_y.slab_starts_dev, dtype=np.int32
                    )
                    k_e2e_csr(
                        u_re,
                        u_im,
                        np.ascontiguousarray(
                            ms_y.slab_phi_re_dev, dtype=np.float64
                        ),
                        np.ascontiguousarray(
                            ms_y.slab_phi_im_dev, dtype=np.float64
                        ),
                        Rows(
                            np.ascontiguousarray(
                                ms_y.slab_sbox_dev, dtype=np.int32
                            ),
                            offsets=st_y,
                        ),
                        Rows(
                            np.ascontiguousarray(
                                ms_y.slab_cid_dev, dtype=np.int32
                            ),
                            offsets=st_y,
                        ),
                        q_re,
                        q_im,
                    )
                    k_e2e_spy = native_c_pareto_kernel(
                        "exp_e2e_split_y", "<f8", parallel=True
                    )
                    k_e2e_spy(
                        q_re,
                        q_im,
                        np.ascontiguousarray(ms_y.tgt_slab_dev, dtype=np.int32),
                        np.ascontiguousarray(ms_y.tgt_x_id_dev, dtype=np.int32),
                        np.ascontiguousarray(
                            ms_y.split_x_re_dev, dtype=np.float64
                        ),
                        np.ascontiguousarray(
                            ms_y.split_x_im_dev, dtype=np.float64
                        ),
                        v_re,
                        v_im,
                    )
                    del u_re, u_im, q_re, q_im
                else:
                    csr_c = plan.direct_cones[cone_id]
                    st_d = np.ascontiguousarray(csr_c.starts_dev, dtype=np.int32)
                    k_e2e_csr(
                        w_re,
                        w_im,
                        np.ascontiguousarray(
                            ops.shift_re_dev[cone_id], dtype=np.float64
                        ),
                        np.ascontiguousarray(
                            ops.shift_im_dev[cone_id], dtype=np.float64
                        ),
                        Rows(
                            np.ascontiguousarray(csr_c.sbox_dev, dtype=np.int32),
                            offsets=st_d,
                        ),
                        Rows(
                            np.ascontiguousarray(csr_c.cid_dev, dtype=np.int32),
                            offsets=st_d,
                        ),
                        v_re,
                        v_im,
                    )
                k_e2l_az(v_re, v_im, ring_modes, az_e2l, ch_is_imag, d_buf)
            del w_re, w_im, v_re, v_im

            if ax == 0:
                k_e2l_rad_a(
                    d_pos,
                    d_neg,
                    rad_e2l_val,
                    sh_to_ch,
                    sh_z_par,
                    inv_b,
                    loc_lev,
                )
            else:
                k_e2l_rad_w(
                    d_pos,
                    d_neg,
                    rad_e2l_val,
                    sh_to_ch,
                    sh_z_par,
                    inv_b,
                    loc_rot,
                )
                w_inv = np.ascontiguousarray(
                    ops.w_y2z_dev if ax == 1 else ops.w_x2z_dev, dtype=np.float64
                )
                k_wig_a(loc_rot, w_inv, w_col, loc_lev)

    def _run_level_m2l_numpy(
        self, plan: Any, mp_lev: np.ndarray, loc_lev: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for 6-cone ExpM2L (zero external JIT)."""
        ops = plan.ops
        n_b = int(mp_lev.shape[0])
        n_lam = int(ops.n_lam)
        n_ch = int(ops.n_ch)
        inv_b = float(1.0 / (4.0 * math.pi * ops.box_extent))
        for ax in range(3):
            cone_pos, cone_neg = 2 * ax, 2 * ax + 1
            has_pos = plan.direct_cones[cone_pos].n_pairs > 0
            has_neg = plan.direct_cones[cone_neg].n_pairs > 0
            if not has_pos and not has_neg:
                continue
            if ax == 0:
                mp_f = mp_lev
            else:
                w_fwd = ops.w_z2y_dev if ax == 1 else ops.w_z2x_dev
                mp_f = np.sum(w_fwd[None, :, :] * mp_lev[:, ops.w_col_dev], axis=1)
            ev_s = np.einsum(
                "jrc,brc->bjc", ops.rad_even_val_dev, mp_f[:, ops.rad_even_col_dev]
            )
            od_s = np.einsum(
                "jrc,brc->bjc", ops.rad_odd_val_dev, mp_f[:, ops.rad_odd_col_dev]
            )
            c_pos = ev_s + od_s
            c_neg = ev_s - od_s
            d_pos = np.zeros((n_b, n_lam, n_ch), dtype=np.float64)
            d_neg = np.zeros((n_b, n_lam, n_ch), dtype=np.float64)
            n_exp = int(ops.rule.mode_counts_by_axis[ax])
            rs = ops.ring_starts_dev[ax]
            for cone_id, c_buf, d_buf, is_act in (
                (cone_pos, c_pos, d_pos, has_pos),
                (cone_neg, c_neg, d_neg, has_neg),
            ):
                if not is_act:
                    continue
                w_re = np.zeros((n_b, n_exp), dtype=np.float64)
                w_im = np.zeros((n_b, n_exp), dtype=np.float64)
                for j in range(n_lam):
                    m0, m1 = int(rs[j]), int(rs[j + 1])
                    w_re[:, m0:m1] = (
                        c_buf[:, j, ops.ch_re_idx_dev]
                        @ ops.az_m2e_re_dev[ax][:, m0:m1]
                    )
                    w_im[:, m0:m1] = (
                        c_buf[:, j, ops.ch_im_idx_dev]
                        @ ops.az_m2e_im_dev[ax][:, m0:m1]
                    )
                w_c = w_re + 1j * w_im
                csr_c = plan.direct_cones[cone_id]
                phi_c = ops.shift_re_dev[cone_id] + 1j * ops.shift_im_dev[cone_id]
                v_c = np.zeros((n_b, n_exp), dtype=np.complex128)
                for t in range(n_b):
                    j0, j1 = int(csr_c.starts_dev[t]), int(csr_c.starts_dev[t + 1])
                    if j1 > j0:
                        v_c[t] = np.sum(
                            w_c[csr_c.sbox_dev[j0:j1]] * phi_c[csr_c.cid_dev[j0:j1]],
                            axis=0,
                        )
                v_re, v_im = v_c.real, v_c.imag
                im_mask = ops.ch_is_imag_dev != 0
                for j in range(n_lam):
                    m0, m1 = int(rs[j]), int(rs[j + 1])
                    az_j = ops.az_e2l_dev[ax][m0:m1]
                    dr_r = v_re[:, m0:m1] @ az_j
                    dr_i = v_im[:, m0:m1] @ az_j
                    d_buf[:, j, :] = np.where(im_mask[None, :], dr_i, dr_r)
            comb = d_pos[:, :, ops.sh_to_ch_dev] + (
                ops.sh_z_par_dev[None, None, :] * d_neg[:, :, ops.sh_to_ch_dev]
            )
            loc_ax = inv_b * np.einsum("js,bjs->bs", ops.rad_e2l_val_dev, comb)
            if ax == 0:
                loc_lev += loc_ax
            else:
                w_inv = ops.w_y2z_dev if ax == 1 else ops.w_x2z_dev
                loc_lev += np.sum(
                    w_inv[None, :, :] * loc_ax[:, ops.w_col_dev], axis=1
                )

    def _eval_irregular_sh_numpy(
        self, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, kappa_b: float
    ) -> np.ndarray:
        """Pure-NumPy irregular Schmidt solid harmonics matching C99 kernel."""
        from volumential.fmm.exp_m2l import (
            _scaled_spherical_kn_ratio,
            eval_real_spherical_harmonics,
        )

        s_mat, r = eval_real_spherical_harmonics(self.order, dx, dy, dz)
        inv_r = np.where(r > 0.0, 1.0 / np.where(r > 0.0, r, 1.0), 0.0)
        out = s_mat.copy()
        rn1 = inv_r.copy()
        for n in range(self.order + 1):
            rad = (
                rn1 * _scaled_spherical_kn_ratio(n, kappa_b * r)
                if kappa_b > 0.0
                else rn1
            )
            out[..., n * n : (n + 1) ** 2] *= rad[..., None]
            rn1 = rn1 * inv_r
        return out

    def _eval_m2p_numpy(
        self, l3: CSRPairGroup, mpoles_all: np.ndarray, out: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for adaptive List-3 M2P."""
        for g in range(int(l3.tgt_ids.size)):
            tl = int(l3.tgt_ids[g])
            t_pts = (
                self.tree.leaf_centers[tl][None, :]
                + self.tree.leaf_h[tl] * self._unit_pts
            )
            for ip in range(int(l3.group_starts[g]), int(l3.group_starts[g + 1])):
                sb = int(l3.src_ids[ip])
                sh = float(self.tree.box_h[sb])
                d = (t_pts - self.tree.box_centers[sb][None, :]) / sh
                o_sh = self._eval_irregular_sh_numpy(
                    d[:, 0], d[:, 1], d[:, 2], self.kappa * sh
                )
                out[tl] += (_INV_4PI / sh) * (o_sh @ mpoles_all[sb])

    def _eval_p2l_numpy(
        self, l4: CSRPairGroup, f_2d: np.ndarray, locals_all: np.ndarray
    ) -> None:
        """Pure-NumPy fallback for adaptive List-4 P2L."""
        for g in range(int(l4.tgt_ids.size)):
            tb = int(l4.tgt_ids[g])
            th = float(self.tree.box_h[tb])
            for ip in range(int(l4.group_starts[g]), int(l4.group_starts[g + 1])):
                sl = int(l4.src_ids[ip])
                sh = float(self.tree.leaf_h[sl])
                s_pts = self.tree.leaf_centers[sl][None, :] + sh * self._unit_pts
                d = (s_pts - self.tree.box_centers[tb][None, :]) / th
                o_sh = self._eval_irregular_sh_numpy(
                    d[:, 0], d[:, 1], d[:, 2], self.kappa * th
                )
                qj = ((sh**3) * _INV_4PI / th) * self._unit_w * f_2d[sl]
                locals_all[tb] += qj @ o_sh


# ---------------------------------------------------------------------------
# 7. FastNativeBoxDMK (Compiled C99+OpenMP+AVX2+FMA 3D Box-DMK, Zero List-3/4)
# ---------------------------------------------------------------------------

_SQRT2: float = math.sqrt(2.0)
_INV_PI: float = 1.0 / math.pi
_INV_8PI: float = 1.0 / (8.0 * math.pi)
_INV_2PI_32: float = 1.0 / ((2.0 * math.pi) ** 1.5)
_DMK_GL32_X, _DMK_GL32_W = leggauss(32)
_DMK_CHEB_DEG: int = 24
_DMK_CHEB_THETA = (2.0 * np.arange(_DMK_CHEB_DEG, dtype=np.float64) + 1.0) * (
    math.pi / (2.0 * _DMK_CHEB_DEG)
)
_DMK_CHEB_X = np.cos(_DMK_CHEB_THETA)
_DMK_CHEB_COS_MAT_T = np.ascontiguousarray(
    np.cos(
        np.arange(_DMK_CHEB_DEG, dtype=np.float64)[:, None]
        * _DMK_CHEB_THETA[None, :]
    ).T
)


@dataclass(frozen=True)
class _ParetoDMKLevelSpec:
    """Fourier plane-wave and Gaussian-scale specification for one 3D DMK level."""

    level: int
    box_extent: float
    sigma_fine: float
    sigma_coarse: float
    n_pw: int
    k_max: float
    h_pw: float
    k_1d: np.ndarray
    w_1d: np.ndarray


@dataclass(frozen=True)
class _ParetoDMKPlanSpec:
    """Complete multilevel 3D DMK kernel-splitting plan across tree levels."""

    dim: int
    root_extent: float
    nlevels: int
    eps: float
    sigma_leaf: float
    sigma_root: float
    root_level: _ParetoDMKLevelSpec
    diff_levels: tuple[_ParetoDMKLevelSpec, ...]


def _pareto_root_window_params(
    sigma_root: float, r_trunc: float
) -> tuple[float, float, float]:
    """Return ``(r_mid, s_win, r_support)`` for the smooth 3D root taper."""
    beta_est = r_trunc / (math.sqrt(3.0) * sigma_root)
    beta_win = min(max(beta_est + 0.5, 6.0), 9.0)
    s_win = sigma_root
    r_mid = r_trunc + beta_win * s_win
    r_support = r_mid + beta_win * s_win
    return r_mid, s_win, r_support


def _pareto_smooth_even_window(
    r: np.ndarray, r_mid: float, s_win: float
) -> np.ndarray:
    """Evaluate the cancellation-free even ``erfc`` taper window."""
    inv = 1.0 / (_SQRT2 * s_win)
    return 0.5 * (erfc((r - r_mid) * inv) - erfc((r + r_mid) * inv))


def _pareto_make_trapezoidal_grid(
    h_pw: float, k_target: float
) -> tuple[int, float, np.ndarray, np.ndarray]:
    """Construct a symmetric odd-length 1D trapezoidal Fourier grid."""
    m = max(1, math.ceil(k_target / h_pw))
    n_pw = 2 * m + 1
    k_1d = np.arange(-m, m + 1, dtype=np.float64) * h_pw
    w_1d = np.full(n_pw, h_pw, dtype=np.float64)
    k_max = float(m * h_pw)
    return n_pw, k_max, k_1d, w_1d


def _pareto_select_dmk_plan(
    root_extent: float, nlevels: int, eps: float
) -> _ParetoDMKPlanSpec:
    """Select 3D scalar DMK splitting scales and Fourier plane-wave grids."""
    root_ext = float(root_extent)
    if not math.isfinite(root_ext) or root_ext <= 0.0:
        raise ValueError(
            f"root_extent must be finite and positive, got {root_extent!r}"
        )
    eps_val = float(eps)
    if not math.isfinite(eps_val) or not (0.0 < eps_val < 1.0):
        raise ValueError(f"eps must satisfy 0 < eps < 1, got {eps!r}")

    beta_x = _SQRT2 * float(erfcinv(0.2 * eps_val))
    beta_k = max(beta_x, 2.0)
    for _ in range(6):
        arg = (2.0 / (3.0 * beta_k * beta_k)) / (0.1 * eps_val)
        beta_k = math.sqrt(2.0 * math.log(max(arg, math.e)))

    sigma_root = root_ext / beta_x
    sigma_leaf = sigma_root / (2**nlevels)

    r_trunc = math.sqrt(3.0) * root_ext
    _, _, r_supp = _pareto_root_window_params(sigma_root, r_trunc)
    h_root = (2.0 * math.pi) / (root_ext + r_supp)
    n_pw_r, k_max_r, k_1d_r, w_1d_r = _pareto_make_trapezoidal_grid(
        h_root, beta_k / sigma_root
    )
    root_level = _ParetoDMKLevelSpec(
        level=-1,
        box_extent=root_ext,
        sigma_fine=sigma_root,
        sigma_coarse=math.inf,
        n_pw=n_pw_r,
        k_max=k_max_r,
        h_pw=h_root,
        k_1d=k_1d_r,
        w_1d=w_1d_r,
    )

    diff_list: list[_ParetoDMKLevelSpec] = []
    for lev in range(nlevels):
        b_lev = root_ext * (0.5**lev)
        sigma_coarse = sigma_root * (0.5**lev)
        sigma_fine = 0.5 * sigma_coarse
        h_pw = (2.0 * math.pi) / (3.0 * b_lev)
        n_pw, k_max, k_1d, w_1d = _pareto_make_trapezoidal_grid(
            h_pw, beta_k / sigma_fine
        )
        diff_list.append(
            _ParetoDMKLevelSpec(
                level=lev,
                box_extent=b_lev,
                sigma_fine=sigma_fine,
                sigma_coarse=sigma_coarse,
                n_pw=n_pw,
                k_max=k_max,
                h_pw=h_pw,
                k_1d=k_1d,
                w_1d=w_1d,
            )
        )

    return _ParetoDMKPlanSpec(
        dim=3,
        root_extent=root_ext,
        nlevels=nlevels,
        eps=eps_val,
        sigma_leaf=sigma_leaf,
        sigma_root=sigma_root,
        root_level=root_level,
        diff_levels=tuple(diff_list),
    )


def _pareto_laplace_diff_symbol(
    k2: np.ndarray, sigma_fine: float, sigma_coarse: float
) -> np.ndarray:
    """Evaluate ``(exp(-sf^2 k^2 / 2) - exp(-sc^2 k^2 / 2)) / k^2`` stably."""
    ds2 = 0.5 * (sigma_coarse * sigma_coarse - sigma_fine * sigma_fine)
    u = ds2 * k2
    small = u < 1e-5
    u_safe = np.where(small, 1.0, u)
    ratio = np.where(
        small,
        1.0 - u * (0.5 - u * ((1.0 / 6.0) - u / 24.0)),
        -np.expm1(-u) / u_safe,
    )
    return ds2 * np.exp(-0.5 * sigma_fine * sigma_fine * k2) * ratio


def _pareto_laplace_smooth_radial_3d(r: np.ndarray, sigma: float) -> np.ndarray:
    """Evaluate 3D smooth Laplace kernel ``W_sigma(r)`` stably down to ``r = 0``."""
    xi = r / (_SQRT2 * sigma)
    small = xi < 1e-4
    r_safe = np.where(small, 1.0, r)
    xi2 = xi * xi
    return np.where(
        small,
        (_INV_2PI_32 / sigma) * (1.0 - xi2 * ((1.0 / 3.0) - xi2 / 10.0)),
        erf(xi) * (_INV_4PI / r_safe),
    )


def _pareto_yukawa_smooth_radial_3d(
    lam: float, r: np.ndarray, sigma: float
) -> np.ndarray:
    """Evaluate 3D smooth Yukawa kernel ``W_sigma(r)`` stably down to ``r = 0``."""
    x = r / (_SQRT2 * sigma)
    c = lam * sigma / _SQRT2
    small = x < 1e-2
    ec2 = math.exp(-c * c)
    two_inv_sqrt_pi = 2.0 / math.sqrt(math.pi)
    fp0 = ec2 * (two_inv_sqrt_pi - 2.0 * c * float(erfcx(c)))
    f3 = 4.0 * c * c * fp0 - 2.0 * two_inv_sqrt_pi * ec2
    f5 = 4.0 * c * c * f3 + 12.0 * two_inv_sqrt_pi * ec2
    x2 = x * x
    w_small = (_INV_4PI / (_SQRT2 * sigma)) * (
        fp0 + x2 * (f3 / 6.0 + x2 * (f5 / 120.0))
    )
    r_safe = np.where(small, 1.0, r)
    x_safe = np.where(small, 1.0, x)
    gauss_fac = np.exp(-(x_safe * x_safe + c * c))
    v_minus = c - x_safe
    pos = v_minus >= 0.0
    t_minus = np.where(
        pos,
        gauss_fac * erfcx(np.where(pos, v_minus, 0.0)),
        np.exp(-lam * r_safe) * erfc(np.where(pos, 0.0, v_minus)),
    )
    t_plus = gauss_fac * erfcx(c + x_safe)
    return np.where(small, w_small, (_INV_8PI / r_safe) * (t_minus - t_plus))


def _pareto_composite_gl_nodes(
    breakpoints: list[float], k_max: float, sigma_scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build composite 32-point Gauss--Legendre radial quadrature nodes/weights."""
    pts_sorted = sorted(set(breakpoints))
    all_r: list[np.ndarray] = []
    all_w: list[np.ndarray] = []
    for a, b in itertools.pairwise(pts_sorted):
        length = b - a
        if length <= 0.0:
            continue
        n_osc = max(1, math.ceil(length * max(k_max, 1.0) / 20.0))
        n_scl = max(1, math.ceil(length / max(6.0 * sigma_scale, 1e-12)))
        n_sub = max(n_osc, min(n_scl, 64))
        edges = np.linspace(a, b, n_sub + 1)
        left, right = edges[:-1, None], edges[1:, None]
        mid = 0.5 * (right + left)
        half = 0.5 * (right - left)
        all_r.append((half * _DMK_GL32_X[None, :] + mid).ravel())
        all_w.append((half * _DMK_GL32_W[None, :]).ravel())
    return np.concatenate(all_r), np.concatenate(all_w)


def _pareto_chunked_sinc_transform(
    k_arr: np.ndarray, r_nodes: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Evaluate 3D isotropic radial FT ``sinc(k * r / pi) @ weights`` in chunks."""
    out = np.empty(k_arr.size, dtype=weights.dtype)
    for start in range(0, k_arr.size, 1024):
        kc = k_arr[start : start + 1024, None] * r_nodes[None, :]
        out[start : start + 1024] = np.sinc(kc * _INV_PI) @ weights
    return out


def _pareto_eval_cheb_table(
    k_flat: np.ndarray, k_hi: float, edges: np.ndarray, coeffs: np.ndarray
) -> np.ndarray:
    """Evaluate a piecewise degree-24 Chebyshev table on ``k_flat`` via Clenshaw."""
    n_panels = coeffs.shape[0]
    dk = k_hi / n_panels
    p_idx = np.clip((k_flat / dk).astype(np.int64), 0, n_panels - 1)
    u = 2.0 * (k_flat - edges[p_idx]) / dk - 1.0
    two_u = 2.0 * u
    b1 = np.zeros(k_flat.size, dtype=coeffs.dtype)
    b2 = np.zeros(k_flat.size, dtype=coeffs.dtype)
    for idx in range(_DMK_CHEB_DEG - 1, 0, -1):
        b0 = coeffs[p_idx, idx] + two_u * b1 - b2
        b2 = b1
        b1 = b0
    return coeffs[p_idx, 0] + u * b1 - b2


def _pareto_root_k_bucket(k_hi: float, r_supp: float) -> tuple[int, float]:
    """Return quantized panel count and upper bound ``k_hi_cap`` for caching."""
    n_min = max(1, math.ceil(max(k_hi, 0.0) * r_supp / 6.0))
    if n_min <= 16:
        n_panels = 1 << (n_min - 1).bit_length()
    else:
        step = 1 << max(2, (n_min - 1).bit_length() - 2)
        n_panels = ((n_min + step - 1) // step) * step
    return n_panels, (6.0 * n_panels) / r_supp


@lru_cache(maxsize=128)
def _cached_pareto_root_radial_quad(
    kernel: ParetoKernelKind, kappa: float, sig: float, rt: float, n_panels: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """Build and cache 3D radial nodes and weighted integrand for the root kernel."""
    r_mid, s_win, r_supp = _pareto_root_window_params(sig, rt)
    k_hi_cap = (6.0 * n_panels) / r_supp
    breaks = [0.0, min(6.0 * sig, rt), rt, r_mid, r_supp]
    r_nodes, w_nodes = _pareto_composite_gl_nodes(breaks, k_hi_cap, sig)
    eta = _pareto_smooth_even_window(r_nodes, r_mid, s_win)
    if kernel == "laplace":
        vals = _pareto_laplace_smooth_radial_3d(r_nodes, sig) * eta
    else:
        vals = _pareto_yukawa_smooth_radial_3d(kappa, r_nodes, sig) * eta
    weighted = (4.0 * math.pi) * w_nodes * (r_nodes * r_nodes) * vals
    return k_hi_cap, r_nodes, weighted


@lru_cache(maxsize=128)
def _cached_pareto_root_cheb_table(
    kernel: ParetoKernelKind, kappa: float, sig: float, rt: float, n_panels: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """Build and cache piecewise-Chebyshev 3D radial FT table for the root kernel."""
    k_hi_cap, r_nodes, weighted = _cached_pareto_root_radial_quad(
        kernel, kappa, sig, rt, n_panels
    )
    edges = np.linspace(0.0, k_hi_cap, n_panels + 1)
    a, b = edges[:-1, None], edges[1:, None]
    k_nodes = 0.5 * (b - a) * _DMK_CHEB_X[None, :] + 0.5 * (b + a)
    f_flat = _pareto_chunked_sinc_transform(k_nodes.ravel(), r_nodes, weighted)
    f_vals = f_flat.reshape(n_panels, _DMK_CHEB_DEG)
    coeffs = (2.0 / _DMK_CHEB_DEG) * (f_vals @ _DMK_CHEB_COS_MAT_T)
    coeffs[:, 0] *= 0.5
    return k_hi_cap, edges, coeffs


@lru_cache(maxsize=256)
def _cached_pareto_root_radial_direct(
    kernel: ParetoKernelKind,
    kappa: float,
    sig: float,
    rt: float,
    n_panels: int,
    u_k_bytes: bytes,
) -> np.ndarray:
    """Directly evaluate and cache 3D radial root FT on unique ``|k|`` nodes."""
    _, r_nodes, weighted = _cached_pareto_root_radial_quad(
        kernel, kappa, sig, rt, n_panels
    )
    u_k = np.frombuffer(u_k_bytes, dtype=np.float64)
    return _pareto_chunked_sinc_transform(u_k, r_nodes, weighted)


def _eval_pareto_root_fourier_3d(
    kernel: ParetoKernelKind,
    kappa: float,
    k_grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    sigma_root: float,
    r_trunc: float,
) -> np.ndarray:
    """Evaluate smoothly truncated 3D Laplace/Yukawa root Fourier symbol."""
    kx, ky, kz = k_grid
    kmag = np.sqrt(kx * kx + ky * ky + kz * kz)
    k_flat = kmag.ravel()
    if k_flat.size == 0:
        return np.empty(kmag.shape, dtype=np.float64)
    u_k, inv = np.unique(k_flat, return_inverse=True)
    _, _, r_supp = _pareto_root_window_params(sigma_root, r_trunc)
    n_panels, _ = _pareto_root_k_bucket(float(u_k[-1]), r_supp)
    if u_k.size <= min(384, n_panels * _DMK_CHEB_DEG):
        vals = _cached_pareto_root_radial_direct(
            kernel,
            kappa,
            sigma_root,
            r_trunc,
            n_panels,
            np.ascontiguousarray(u_k, dtype=np.float64).tobytes(),
        )
        return vals[inv].reshape(kmag.shape)
    k_hi_cap, edges, coeffs = _cached_pareto_root_cheb_table(
        kernel, kappa, sigma_root, r_trunc, n_panels
    )
    return _pareto_eval_cheb_table(u_k, k_hi_cap, edges, coeffs)[inv].reshape(
        kmag.shape
    )


def _eval_pareto_diff_fourier_3d(
    kernel: ParetoKernelKind,
    kappa: float,
    k_grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    sigma_fine: float,
    sigma_coarse: float,
) -> np.ndarray:
    """Evaluate 3D Laplace/Yukawa DMK difference Fourier symbol."""
    kx, ky, kz = k_grid
    k2 = kx * kx + ky * ky + kz * kz
    if kernel == "yukawa":
        k2 = k2 + kappa * kappa
    return _pareto_laplace_diff_symbol(k2, sigma_fine, sigma_coarse)


@lru_cache(maxsize=64)
def _cached_unit_laplace_p2m_l2p(
    order: int, quad_order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cached unit-cube Laplace ``(p2m_u, l2p_u)`` matrices for ``(order, q)``."""
    from volumential.fmm.exp_m2l import eval_regular_solid_harmonics

    xi_raw, w_raw = leggauss(int(quad_order))
    xi_u = 0.5 * xi_raw
    w_u = 0.5 * w_raw
    gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    uw = np.einsum("i,j,k->ijk", w_u, w_u, w_u).ravel()
    r_mat = eval_regular_solid_harmonics(
        int(order), pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=0.0
    )
    return (
        np.ascontiguousarray(uw[:, None] * r_mat, dtype=np.float64),
        np.ascontiguousarray(r_mat.T, dtype=np.float64),
    )


@lru_cache(maxsize=64)
def _select_dmk_proxy_order(
    k_max_times_b: float, sigma_fine_over_b: float, tol: float
) -> int:
    """Select smallest even GL proxy order ``P`` for kernel-weighted plane waves.

    Weights the Gauss--Legendre interpolation error of ``e^{i k x}`` on
    ``[-b/2, b/2]`` by the Gaussian Fourier damping ``exp(-0.5 * (sigma_f * k)^2)``
    of the DMK difference kernel, matching optimal prolate/Chebyshev proxy orders
    (``P = 14, 24, 34, 44, 50`` for ``tol = 1e-3..1e-10``).
    """
    kb_max = float(k_max_times_b)
    sf_b = float(sigma_fine_over_b)
    u_test = np.linspace(-1.0, 1.0, 65)
    kbs = np.linspace(0.0, kb_max, 25)[1:]
    damp = np.exp(-0.5 * (sf_b * kbs) ** 2)
    target = 0.3 * float(tol)
    for p_even in range(8, 74, 2):
        xi, _ = leggauss(p_even)
        bw = barycentric_lagrange_weights(xi)
        l_mat = evaluate_lagrange_basis_1d_all(xi, u_test, weights=bw).T
        worst = 0.0
        for kb, d_fac in zip(kbs, damp, strict=True):
            om = 0.5 * float(kb)
            ec = float(np.max(np.abs(l_mat @ np.cos(om * xi) - np.cos(om * u_test))))
            es = float(np.max(np.abs(l_mat @ np.sin(om * xi) - np.sin(om * u_test))))
            worst = max(worst, float(d_fac) * max(ec, es))
            if worst > target:
                break
        if worst <= target:
            return p_even
    return 72


@lru_cache(maxsize=64)
def _build_dmk_1d_transfer_mats(
    q: int, p_proxy: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached 1D GL proxy transfer matrices ``(den2pc, pc2pot, c2p0..p2c1)``.

    Uses exact dual-space quadrature adjoints so ``den2pc = pc2pot.T * diag(w_q)``
    and ``c2p = p2c.T``, preserving exact integral moments of every plane wave
    to degree ``P - 1``.
    """
    xi_q, _ = leggauss(q)
    xq = 0.5 * xi_q
    bw_q = barycentric_lagrange_weights(xq)
    xi_p, w_p = leggauss(p_proxy)
    xp = 0.5 * xi_p
    wp = 0.5 * w_p
    bw_p = barycentric_lagrange_weights(xp)

    # pc2pot: interpolate from proxy nodes xp to leaf GL nodes xq -> shape (q, P)
    pc2pot = np.ascontiguousarray(
        evaluate_lagrange_basis_1d_all(xp, xq, weights=bw_p).T, dtype=np.float64
    )
    # den2pc: exact polynomial interpolation q -> P weighted by GL weights wp.
    # Integrates f(y) * exp(-i k y) to < tol even for coarse leaves at high k*b.
    q2p = evaluate_lagrange_basis_1d_all(xq, xp, weights=bw_q).T  # (P, q)
    den2pc = np.ascontiguousarray(wp[:, None] * q2p, dtype=np.float64)

    # p2c_0: parent [-0.5, 0.5] -> left child [-0.5, 0.0] (nodes 0.5*xp - 0.25)
    p2c_0 = np.ascontiguousarray(
        evaluate_lagrange_basis_1d_all(xp, 0.5 * xp - 0.25, weights=bw_p).T,
        dtype=np.float64,
    )
    # p2c_1: parent [-0.5, 0.5] -> right child [0.0, 0.5] (nodes 0.5*xp + 0.25)
    p2c_1 = np.ascontiguousarray(
        evaluate_lagrange_basis_1d_all(xp, 0.5 * xp + 0.25, weights=bw_p).T,
        dtype=np.float64,
    )
    c2p_0 = np.ascontiguousarray(p2c_0.T, dtype=np.float64)
    c2p_1 = np.ascontiguousarray(p2c_1.T, dtype=np.float64)
    return den2pc, pc2pot, c2p_0, c2p_1, p2c_0, p2c_1


@lru_cache(maxsize=64)
def _build_dmk_sym_pw_mats(
    p_proxy: int, n_pw: int, h_pw_times_b: float
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Cached real parity-folded PW transforms and 1D colleague shift tables."""
    xi_p, _ = leggauss(p_proxy)
    xp_half = 0.5 * xi_p[: p_proxy // 2]  # (P/2,)
    m_half = n_pw // 2
    nh = m_half + 1
    k_half_b = np.arange(nh, dtype=np.float64) * float(h_pw_times_b)  # (nh,)
    k_full_b = np.arange(-m_half, m_half + 1, dtype=np.float64) * float(h_pw_times_b)

    ang = k_half_b[:, None] * xp_half[None, :]  # (nh, P/2)
    c_fwd = np.ascontiguousarray(np.cos(ang), dtype=np.float64)
    s_fwd = np.ascontiguousarray(np.sin(ang), dtype=np.float64)
    c_inv = np.ascontiguousarray(c_fwd.T, dtype=np.float64)
    s_inv = np.ascontiguousarray(s_fwd.T, dtype=np.float64)

    sh_full_re = np.ascontiguousarray(np.cos(k_full_b), dtype=np.float64)
    sh_full_im = np.ascontiguousarray(np.sin(k_full_b), dtype=np.float64)
    sh_half_re = np.ascontiguousarray(np.cos(k_half_b), dtype=np.float64)
    sh_half_im = np.ascontiguousarray(np.sin(k_half_b), dtype=np.float64)
    return (
        c_fwd,
        s_fwd,
        c_inv,
        s_inv,
        sh_full_re,
        sh_full_im,
        sh_half_re,
        sh_half_im,
    )


class FastNativeBoxDMK:
    """Compiled C99+OpenMP+AVX2+FMA 3D Box-DMK with cached ``< 50 ms`` setup.

    Implements true Dual-Space Multilevel Kernel-Splitting (DMK) on uniform
    and 2:1-graded adaptive 3D Gauss--Legendre octrees (``q = 4..16``, Laplace
    and Yukawa) with:

    - Zero List-3 and zero List-4 interactions (exact telescoping across all
      adaptive leaf levels).
    - Streaming leaf-proxy memory management (only internal boxes allocate
      ``P^3`` proxy arrays, keeping peak RSS well below ``500 MB`` even at
      ``tol = 1e-10``).
    - Real even/odd parity-folded half-spectrum 3D plane-wave transforms
      (``8x`` fewer FLOPs than naive complex 3D DFTs).
    - 3-stage separable 1D colleague plane-wave shifts.
    - :class:`FastSOGList1Engine` for all same-level and touching cross-level
      local residual Gaussians.
    """

    def __init__(
        self,
        tree: VolumeOctree3D,
        *,
        quad_order: int,
        kernel: ParetoKernelKind = "laplace",
        kappa: float = 0.0,
        tol: float = 1.0e-9,
        backend: ParetoBackend = "auto",
    ) -> None:
        t0 = time.perf_counter()
        self.tree: VolumeOctree3D = tree
        self.quad_order: int = int(quad_order)
        self.n_q: int = self.quad_order**3
        self.kernel: ParetoKernelKind = kernel
        self.kappa: float = float(kappa)
        self.tol: float = float(tol)
        self.backend: ParetoBackend = backend
        self.n_leaves: int = tree.n_leaves
        self.n_dof: int = self.n_leaves * self.n_q

        # Build DMK multilevel splitting schedule
        # Difference levels run 0 .. tree.max_level - 1 (n_diff = tree.max_level).
        # _pareto_select_dmk_plan applies a ~10x conservative safety margin;
        # calibrating eps_split = min(0.05, 10.0 * tol) keeps >= 5x margin
        # while trimming proxy_order and n_pw to the true Pareto frontier.
        if self.kernel == "yukawa" and (
            not math.isfinite(self.kappa) or self.kappa <= 0.0
        ):
            raise ValueError(
                f"Yukawa kernel requires finite kappa > 0, got {kappa!r}"
            )
        n_diff = max(0, tree.max_level)
        eps_split = min(0.05, 10.0 * self.tol)
        self.plan: _ParetoDMKPlanSpec = _pareto_select_dmk_plan(
            tree.root_extent, n_diff, eps=eps_split
        )

        # Select minimal even kernel-weighted proxy order P (14..50 for 1e-3..1e-10)
        p_root = _select_dmk_proxy_order(
            self.plan.root_level.k_max * self.plan.root_level.box_extent,
            self.plan.root_level.sigma_fine / self.plan.root_level.box_extent,
            self.tol,
        )
        if self.plan.diff_levels:
            d0 = self.plan.diff_levels[0]
            p_diff = _select_dmk_proxy_order(
                d0.k_max * d0.box_extent,
                d0.sigma_fine / d0.box_extent,
                self.tol,
            )
            self.proxy_order: int = max(p_root, p_diff)
        else:
            self.proxy_order = p_root
        self.n_p: int = self.proxy_order**3

        # Cached 1D proxy transfer matrices (shared across all levels!)
        (
            self._den2pc,
            self._pc2pot,
            self._c2p_0,
            self._c2p_1,
            self._p2c_0,
            self._p2c_1,
        ) = _build_dmk_1d_transfer_mats(self.quad_order, self.proxy_order)
        # Fused leaf<->parent 1D operators (5x faster upward/downward leaf passes!)
        self._leaf2p_0 = np.ascontiguousarray(
            self._c2p_0 @ self._den2pc, dtype=np.float64
        )
        self._leaf2p_1 = np.ascontiguousarray(
            self._c2p_1 @ self._den2pc, dtype=np.float64
        )
        self._p2leaf_0 = np.ascontiguousarray(
            self._pc2pot @ self._p2c_0, dtype=np.float64
        )
        self._p2leaf_1 = np.ascontiguousarray(
            self._pc2pot @ self._p2c_1, dtype=np.float64
        )

        def _make_fused_leaf_pw(
            pw_mats: tuple[np.ndarray, ...],
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
            if (self.quad_order & 1) != 0:
                return None
            c_f, s_f, c_i, s_i = pw_mats[0], pw_mats[1], pw_mats[2], pw_mats[3]
            ph = self.proxy_order // 2
            qh = self.quad_order // 2
            d_ev = self._den2pc[:ph, :qh] + self._den2pc[ph:, :qh][::-1, :]
            d_od = self._den2pc[:ph, :qh] - self._den2pc[ph:, :qh][::-1, :]
            m_ev = self._pc2pot[:qh, :ph] + self._pc2pot[:qh, ph:][:, ::-1]
            m_od = self._pc2pot[:qh, :ph] - self._pc2pot[:qh, ph:][:, ::-1]
            return (
                np.ascontiguousarray(c_f @ d_ev, dtype=np.float64),
                np.ascontiguousarray(s_f @ d_od, dtype=np.float64),
                np.ascontiguousarray(m_ev @ c_i, dtype=np.float64),
                np.ascontiguousarray(m_od @ s_i, dtype=np.float64),
            )

        # Cached PW transforms and real half-spectrum kernel FT tables
        self._root_pw_mats = _build_dmk_sym_pw_mats(
            self.proxy_order,
            self.plan.root_level.n_pw,
            self.plan.root_level.h_pw * self.plan.root_level.box_extent,
        )
        self._root_leaf_pw = _make_fused_leaf_pw(self._root_pw_mats)
        self._root_kft = self._build_half_kft(
            self.plan.root_level.k_1d,
            self.plan.root_level.h_pw,
            is_root=True,
            sigma_fine=self.plan.root_level.sigma_fine,
            sigma_coarse=math.inf,
        )

        self._diff_pw_mats: list[Any] = []
        self._diff_leaf_pw: list[Any] = []
        self._diff_kft: list[np.ndarray] = []
        for dspec in self.plan.diff_levels:
            pm = _build_dmk_sym_pw_mats(
                self.proxy_order,
                dspec.n_pw,
                dspec.h_pw * dspec.box_extent,
            )
            self._diff_pw_mats.append(pm)
            self._diff_leaf_pw.append(_make_fused_leaf_pw(pm))
            self._diff_kft.append(
                self._build_half_kft(
                    dspec.k_1d,
                    dspec.h_pw,
                    is_root=False,
                    sigma_fine=dspec.sigma_fine,
                    sigma_coarse=dspec.sigma_coarse,
                )
            )

        # Prebuild level metadata for streaming upward/downward and PW passes
        self._level_box_is_leaf: list[np.ndarray] = []
        self._level_box_slot: list[np.ndarray] = []
        self._level_int_ranges: list[tuple[int, int]] = []
        self._parent_level_meta: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for lev in range(tree.n_levels):
            b0, b1 = int(tree.level_starts[lev]), int(tree.level_starts[lev + 1])
            isl = np.ascontiguousarray(tree.box_is_leaf[b0:b1], dtype=np.int32)
            slot = np.where(
                isl == 1,
                tree.box_to_leaf[b0:b1],
                tree.box_to_internal[b0:b1],
            ).astype(np.int32)
            self._level_box_is_leaf.append(isl)
            self._level_box_slot.append(np.ascontiguousarray(slot, dtype=np.int32))
            int_mask = isl == 0
            if np.any(int_mask):
                i_ids = tree.box_to_internal[b0:b1][int_mask]
                self._level_int_ranges.append((int(i_ids[0]), int(i_ids[-1]) + 1))
            else:
                self._level_int_ranges.append((0, 0))

            if lev < tree.max_level:
                # Internal boxes at this level
                int_mask = isl == 0
                if np.any(int_mask):
                    p_boxes = np.arange(b0, b1, dtype=np.int32)[int_mask]
                    p_int_ids = np.ascontiguousarray(
                        tree.box_to_internal[p_boxes], dtype=np.int32
                    )
                    n_p_lev = int(p_boxes.size)
                    ch_isl = np.full((n_p_lev, 8), -1, dtype=np.int32)
                    ch_slot = np.full((n_p_lev, 8), -1, dtype=np.int32)
                    for ip, pb in enumerate(p_boxes):
                        for oct_i in range(8):
                            cb = int(tree.box_children[pb, oct_i])
                            if cb >= 0:
                                if tree.box_is_leaf[cb] == 1:
                                    ch_isl[ip, oct_i] = 1
                                    ch_slot[ip, oct_i] = int(tree.box_to_leaf[cb])
                                else:
                                    ch_isl[ip, oct_i] = 0
                                    ch_slot[ip, oct_i] = int(
                                        tree.box_to_internal[cb]
                                    )
                    self._parent_level_meta[lev] = (p_int_ids, ch_isl, ch_slot)

        self._all_topos = tree.all_box_level_topologies()
        self._same_topos = tree.same_level_leaf_topologies()

        # Build local SOG engines for exact telescoping residual G_loc(sigma_loc):
        # - For leaves at level ell == max_level: residual sigma = sigma_{max_level}
        #   => sigma / b_ell = sigma_root / root_extent = 1 / beta_x.
        # - For leaves at level ell < max_level: they participated in diff level ell,
        #   so their residual sigma = sigma_{ell+1} = 0.5 * (b_ell / beta_x)!
        # - For cross-level touching pair (coarse ell, fine ell+1): both participated
        #   up to diff level ell, so residual sigma = 0.5 * (b_ell / beta_x)!
        self._sigma_ratio_finest: float = self.plan.sigma_root / tree.root_extent
        self._local_sog_finest: dict[int, FastSOGList1Engine] = {}
        self._local_sog_coarse: dict[int, FastSOGList1Engine] = {}
        need_cross = not tree.is_uniform

        if self.kernel == "laplace":
            exp_fin = _build_dmk_local_sog_expansion(
                self.quad_order, self._sigma_ratio_finest, 0.0, self.tol
            )
            self._unit_local_finest = FastSOGList1Engine(
                self.quad_order,
                kernel="laplace",
                kappa=0.0,
                box_extent=1.0,
                tol=self.tol,
                cross_level=False,
                custom_expansion=exp_fin,
            )
            self._local_sog_finest[tree.max_level] = self._unit_local_finest

            if need_cross:
                exp_crs = _build_dmk_local_sog_expansion(
                    self.quad_order,
                    0.5 * self._sigma_ratio_finest,
                    0.0,
                    self.tol,
                    cross_level_margin=True,
                )
                self._unit_local_coarse: FastSOGList1Engine | None = (
                    FastSOGList1Engine(
                        self.quad_order,
                        kernel="laplace",
                        kappa=0.0,
                        box_extent=1.0,
                        tol=self.tol,
                        cross_level=True,
                        custom_expansion=exp_crs,
                    )
                )
                for lev in self._same_topos:
                    if lev < tree.max_level:
                        self._local_sog_coarse[lev] = self._unit_local_coarse
            else:
                self._unit_local_coarse = None
        else:
            self._unit_local_finest = None
            self._unit_local_coarse = None
            # Finest leaf level
            if tree.max_level in self._same_topos:
                h_max = tree.root_extent * (0.5**tree.max_level)
                exp_fin = _build_dmk_local_sog_expansion(
                    self.quad_order,
                    self._sigma_ratio_finest,
                    self.kappa * h_max,
                    self.tol,
                )
                self._local_sog_finest[tree.max_level] = FastSOGList1Engine(
                    self.quad_order,
                    kernel="yukawa",
                    kappa=self.kappa,
                    box_extent=h_max,
                    tol=self.tol,
                    cross_level=False,
                    custom_expansion=exp_fin,
                )
            # Coarser leaf levels and cross-level coarse levels
            coarse_levels = {lev for lev in self._same_topos if lev < tree.max_level}
            if need_cross:
                for grp in (tree.cross_list1_c2f, tree.cross_list1_f2c):
                    if grp.n_pairs > 0:
                        coarse_levels.update(
                            int(x) for x in np.unique(grp.pair_coarse_level)
                        )
            for lev in sorted(coarse_levels):
                h_l = tree.root_extent * (0.5**lev)
                exp_crs = _build_dmk_local_sog_expansion(
                    self.quad_order,
                    0.5 * self._sigma_ratio_finest,
                    self.kappa * h_l,
                    self.tol,
                    cross_level_margin=True,
                )
                self._local_sog_coarse[lev] = FastSOGList1Engine(
                    self.quad_order,
                    kernel="yukawa",
                    kappa=self.kappa,
                    box_extent=h_l,
                    tol=self.tol,
                    cross_level=True,
                    custom_expansion=exp_crs,
                )

        self._dmk_buf_pool: dict[
            tuple[str, tuple[int, ...]], np.ndarray
        ] = {}
        self.setup_time_s: float = time.perf_counter() - t0
        self.last_timing: ParetoVolumeTiming | None = None

    def _dmk_tmp(self, slot: str, shape: tuple[int, ...]) -> np.ndarray:
        """Return a reusable scratch buffer for small DMK tensors (<= 1 MiB)."""
        nbytes = 8
        for d in shape:
            nbytes *= d
        if nbytes <= 1_000_000:
            key = (slot, shape)
            arr = self._dmk_buf_pool.get(key)
            if arr is not None:
                return arr
            arr = np.empty(shape, dtype=np.float64)
            if len(self._dmk_buf_pool) < 12:
                self._dmk_buf_pool[key] = arr
            return arr
        return np.empty(shape, dtype=np.float64)

    def _build_half_kft(
        self,
        k_1d: np.ndarray,
        h_pw: float,
        *,
        is_root: bool,
        sigma_fine: float,
        sigma_coarse: float,
    ) -> np.ndarray:
        """Build real half-spectrum ``(npw, npw, nh)`` kernel FT table."""
        n_pw = int(k_1d.size)
        m_half = n_pw // 2
        k_half = k_1d[m_half:]  # k_z >= 0, length nh
        kx, ky, kz = np.meshgrid(k_1d, k_1d, k_half, indexing="ij")
        if is_root:
            r_trunc = math.sqrt(3.0) * self.tree.root_extent
            hat = np.asarray(
                _eval_pareto_root_fourier_3d(
                    self.kernel, self.kappa, (kx, ky, kz), sigma_fine, r_trunc
                ),
                dtype=np.float64,
            )
        else:
            hat = np.asarray(
                _eval_pareto_diff_fourier_3d(
                    self.kernel, self.kappa, (kx, ky, kz), sigma_fine, sigma_coarse
                ),
                dtype=np.float64,
            )
        # Fold (h_pw / (2*pi))^3 weight and half-spectrum factor (1 at kz=0, 2 else)
        q_scale = (float(h_pw) / (2.0 * math.pi)) ** 3
        kft = hat * q_scale
        kft[:, :, 1:] *= 2.0
        return np.ascontiguousarray(kft, dtype=np.float64)

    def _run_pw_level_numpy(
        self,
        lev: int,
        topo: SparseSweepTopology,
        pw_mats: tuple[np.ndarray, ...],
        kft: np.ndarray,
        f_2d: np.ndarray,
        int_pc: np.ndarray,
        int_pp: np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Pure-NumPy exact reference for one DMK plane-wave level."""
        _, _, _, _, sh_fr, sh_fi, sh_hr, sh_hi = pw_mats
        n_pw = int(sh_fr.size)
        nh = int(sh_hr.size)
        p_ord = self.proxy_order
        m_half = n_pw // 2
        # Build full complex 1D transform matrices (n_pw, P) and (nh, P)
        xi_p, _ = leggauss(p_ord)
        xp = 0.5 * xi_p
        # Reconstruct k*b from atan2 of shift? Use exact k_1d * b_lev!
        if lev == -1:
            k_1d_b = self.plan.root_level.k_1d * self.plan.root_level.box_extent
            b_lev = self.tree.root_extent
            isl = self._level_box_is_leaf[0]
            slot = self._level_box_slot[0]
        else:
            k_1d_b = (
                self.plan.diff_levels[lev].k_1d
                * self.plan.diff_levels[lev].box_extent
            )
            b_lev = self.tree.root_extent * (0.5**lev)
            isl = self._level_box_is_leaf[lev]
            slot = self._level_box_slot[lev]
        k_half_b = k_1d_b[m_half:]
        e_full = np.exp(-1j * np.outer(k_1d_b, xp))  # (npw, P)
        e_half = np.exp(-1j * np.outer(k_half_b, xp))  # (nh, P)
        e_full_inv = np.conj(e_full.T)  # (P, npw)
        e_half_inv = np.conj(e_half.T)  # (P, nh)

        sh_f = sh_fr + 1j * sh_fi
        sh_h = sh_hr + 1j * sh_hi

        n0, n1, n2 = topo.n_s0, topo.n_s1, topo.n_s2
        pw0 = np.empty((n0, n_pw, n_pw, nh), dtype=np.complex128)
        for b in range(n0):
            if isl[b] == 1:
                fb = f_2d[int(slot[b])].reshape(
                    self.quad_order, self.quad_order, self.quad_order
                )
                pc = (b_lev**3) * np.einsum(
                    "ai,bj,ck,ijk->abc", self._den2pc, self._den2pc, self._den2pc, fb
                )
            else:
                pc = int_pc[int(slot[b])].reshape(p_ord, p_ord, p_ord)
            t1 = np.einsum("ai,ijk->ajk", e_full, pc)
            t2 = np.einsum("bj,ajk->abk", e_full, t1)
            pw0[b] = np.einsum("ck,abk->abc", e_half, t2)

        # 3-stage colleague shift
        pw1 = np.zeros((n1, n_pw, n_pw, nh), dtype=np.complex128)
        for b in range(n1):
            ip, is_, in_ = (
                int(topo.x_nbr[b, 0]),
                int(topo.x_nbr[b, 1]),
                int(topo.x_nbr[b, 2]),
            )
            if is_ >= 0:
                pw1[b] += pw0[is_]
            if ip >= 0:
                pw1[b] += sh_f[:, None, None] * pw0[ip]
            if in_ >= 0:
                pw1[b] += np.conj(sh_f)[:, None, None] * pw0[in_]

        pw2 = np.zeros((n2, n_pw, n_pw, nh), dtype=np.complex128)
        for b in range(n2):
            ip, is_, in_ = (
                int(topo.y_nbr[b, 0]),
                int(topo.y_nbr[b, 1]),
                int(topo.y_nbr[b, 2]),
            )
            if is_ >= 0:
                pw2[b] += pw1[is_]
            if ip >= 0:
                pw2[b] += sh_f[None, :, None] * pw1[ip]
            if in_ >= 0:
                pw2[b] += np.conj(sh_f)[None, :, None] * pw1[in_]

        for b in range(n0):
            ip, is_, in_ = (
                int(topo.z_nbr[b, 0]),
                int(topo.z_nbr[b, 1]),
                int(topo.z_nbr[b, 2]),
            )
            loc = np.zeros((n_pw, n_pw, nh), dtype=np.complex128)
            if is_ >= 0:
                loc += pw2[is_]
            if ip >= 0:
                loc += sh_h[None, None, :] * pw2[ip]
            if in_ >= 0:
                loc += np.conj(sh_h)[None, None, :] * pw2[in_]
            loc *= kft
            t1 = np.einsum("ia,abc->ibc", e_full_inv, loc)
            t2 = np.einsum("jb,ibc->ijc", e_full_inv, t1)
            pp = np.real(np.einsum("kc,ijc->ijk", e_half_inv, t2))
            if isl[b] == 1:
                u_l = np.einsum(
                    "ai,bj,ck,ijk->abc", self._pc2pot, self._pc2pot, self._pc2pot, pp
                )
                out[int(slot[b])] += u_l.ravel()
            else:
                int_pp[int(slot[b])] += pp.ravel()

    def _run_dmk_upward_loopty(
        self,
        p_int_ids: np.ndarray,
        ch_isl: np.ndarray,
        ch_slot: np.ndarray,
        leaf_vol: float,
        f_2d: np.ndarray,
        int_buf: np.ndarray,
    ) -> None:
        """Execute DMK upward child->parent proxy pass via Loopty Native-C."""
        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        q = self.quad_order
        p_ord = self.proxy_order
        n_p_lev = int(p_int_ids.size)
        if n_p_lev == 0:
            return
        p_idx_2d = np.broadcast_to(p_int_ids[:, None], (n_p_lev, 8))
        oct_2d = np.broadcast_to(np.arange(8, dtype=np.int32)[None, :], (n_p_lev, 8))

        def _apply_octant_3d(
            m0: np.ndarray,
            m1: np.ndarray,
            src_3d: np.ndarray,
            octs: np.ndarray,
            scale: float,
            n_in: int,
            n_out: int,
        ) -> np.ndarray:
            nb = int(src_3d.shape[0])
            k_oct = native_c_pareto_kernel(
                "dmk_axis0_octant_select_rot", "<f8", parallel=(nb >= 4)
            )
            ux = np.ascontiguousarray((octs >> 2) & 1, dtype=np.int32)
            uy = np.ascontiguousarray((octs >> 1) & 1, dtype=np.int32)
            uz = np.ascontiguousarray(octs & 1, dtype=np.int32)
            t1 = self._dmk_tmp("u_t1", (nb, n_in * n_in, n_out))
            t2 = self._dmk_tmp("u_t2", (nb, n_in * n_out, n_out))
            t3 = self._dmk_tmp("u_t3", (nb, n_out * n_out, n_out))
            k_oct(
                m0, m1, ux, float(scale), src_3d.reshape(nb, n_in, n_in * n_in), t1
            )
            k_oct(m0, m1, uy, 1.0, t1.reshape(nb, n_in, n_in * n_out), t2)
            k_oct(m0, m1, uz, 1.0, t2.reshape(nb, n_in, n_out * n_out), t3)
            return t3.reshape(nb, n_out**3)

        # Stream in bounded chunks (<= ~16 MiB per chunk) so leaf proxy
        # scratch stays tiny even at high proxy_order P = 44..50.
        bytes_per_p3 = max(1, max(q, p_ord) ** 3 * 8)
        b_chunk = max(8, 4_000_000 // bytes_per_p3)

        # Leaf children (fused leaf->parent 1D operators)
        leaf_mask = ch_isl == 1
        if np.any(leaf_mask):
            l_slots = ch_slot[leaf_mask]
            l_octs = oct_2d[leaf_mask]
            l_pars = p_idx_2d[leaf_mask]
            n_lc = int(l_slots.size)
            all_l = (n_lc == n_p_lev * 8) and bool(np.all(leaf_mask))
            if all_l and n_lc <= b_chunk:
                l_src = np.ascontiguousarray(f_2d[l_slots], dtype=np.float64)
                l_res = _apply_octant_3d(
                    self._leaf2p_0,
                    self._leaf2p_1,
                    l_src,
                    l_octs,
                    leaf_vol,
                    q,
                    p_ord,
                )
                int_buf[p_int_ids] += l_res.reshape(n_p_lev, 8, self.n_p).sum(
                    axis=1
                )
            else:
                for c0 in range(0, n_lc, b_chunk):
                    c1 = min(n_lc, c0 + b_chunk)
                    l_src = np.ascontiguousarray(
                        f_2d[l_slots[c0:c1]], dtype=np.float64
                    )
                    l_res = _apply_octant_3d(
                        self._leaf2p_0,
                        self._leaf2p_1,
                        l_src,
                        l_octs[c0:c1],
                        leaf_vol,
                        q,
                        p_ord,
                    )
                    np.add.at(int_buf, l_pars[c0:c1], l_res)
                    del l_src, l_res

        # Internal children (c2p 1D operators)
        int_mask = ch_isl == 0
        if np.any(int_mask):
            i_slots = ch_slot[int_mask]
            i_octs = oct_2d[int_mask]
            i_pars = p_idx_2d[int_mask]
            n_ic = int(i_slots.size)
            all_i = (n_ic == n_p_lev * 8) and bool(np.all(int_mask))
            if all_i and n_ic <= b_chunk:
                i_src = np.ascontiguousarray(int_buf[i_slots], dtype=np.float64)
                i_res = _apply_octant_3d(
                    self._c2p_0,
                    self._c2p_1,
                    i_src,
                    i_octs,
                    1.0,
                    p_ord,
                    p_ord,
                )
                int_buf[p_int_ids] += i_res.reshape(n_p_lev, 8, self.n_p).sum(
                    axis=1
                )
            else:
                for c0 in range(0, n_ic, b_chunk):
                    c1 = min(n_ic, c0 + b_chunk)
                    i_src = np.ascontiguousarray(
                        int_buf[i_slots[c0:c1]], dtype=np.float64
                    )
                    i_res = _apply_octant_3d(
                        self._c2p_0,
                        self._c2p_1,
                        i_src,
                        i_octs[c0:c1],
                        1.0,
                        p_ord,
                        p_ord,
                    )
                    np.add.at(int_buf, i_pars[c0:c1], i_res)
                    del i_src, i_res

    def _run_dmk_downward_loopty(
        self,
        p_int_ids: np.ndarray,
        ch_isl: np.ndarray,
        ch_slot: np.ndarray,
        int_buf: np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Execute DMK downward parent->child proxy pass via Loopty Native-C."""
        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        q = self.quad_order
        p_ord = self.proxy_order
        n_p_lev = int(p_int_ids.size)
        if n_p_lev == 0:
            return
        p_idx_2d = np.broadcast_to(p_int_ids[:, None], (n_p_lev, 8))
        oct_2d = np.broadcast_to(np.arange(8, dtype=np.int32)[None, :], (n_p_lev, 8))

        def _apply_octant_3d(
            m0: np.ndarray,
            m1: np.ndarray,
            src_3d: np.ndarray,
            octs: np.ndarray,
            n_in: int,
            n_out: int,
        ) -> np.ndarray:
            nb = int(src_3d.shape[0])
            k_oct = native_c_pareto_kernel(
                "dmk_axis0_octant_select_rot", "<f8", parallel=(nb >= 4)
            )
            ux = np.ascontiguousarray((octs >> 2) & 1, dtype=np.int32)
            uy = np.ascontiguousarray((octs >> 1) & 1, dtype=np.int32)
            uz = np.ascontiguousarray(octs & 1, dtype=np.int32)
            t1 = self._dmk_tmp("d_t1", (nb, n_in * n_in, n_out))
            t2 = self._dmk_tmp("d_t2", (nb, n_in * n_out, n_out))
            t3 = self._dmk_tmp("d_t3", (nb, n_out * n_out, n_out))
            k_oct(m0, m1, ux, 1.0, src_3d.reshape(nb, n_in, n_in * n_in), t1)
            k_oct(m0, m1, uy, 1.0, t1.reshape(nb, n_in, n_in * n_out), t2)
            k_oct(m0, m1, uz, 1.0, t2.reshape(nb, n_in, n_out * n_out), t3)
            return t3.reshape(nb, n_out**3)

        # Stream in bounded chunks (<= ~16 MiB per chunk) for < 500 MB RSS
        bytes_per_p3 = max(1, max(q, p_ord) ** 3 * 8)
        b_chunk = max(8, 4_000_000 // bytes_per_p3)

        # Leaf children (fused parent->leaf 1D operators; leaf slots are distinct)
        leaf_mask = ch_isl == 1
        if np.any(leaf_mask):
            l_slots = ch_slot[leaf_mask]
            l_octs = oct_2d[leaf_mask]
            l_pars = p_idx_2d[leaf_mask]
            n_lc = int(l_slots.size)
            for c0 in range(0, n_lc, b_chunk):
                c1 = min(n_lc, c0 + b_chunk)
                p_src = np.ascontiguousarray(
                    int_buf[l_pars[c0:c1]], dtype=np.float64
                )
                out[l_slots[c0:c1]] += _apply_octant_3d(
                    self._p2leaf_0,
                    self._p2leaf_1,
                    p_src,
                    l_octs[c0:c1],
                    p_ord,
                    q,
                )
                del p_src

        # Internal children (p2c 1D operators; child slots are distinct)
        int_mask = ch_isl == 0
        if np.any(int_mask):
            i_slots = ch_slot[int_mask]
            i_octs = oct_2d[int_mask]
            i_pars = p_idx_2d[int_mask]
            n_ic = int(i_slots.size)
            for c0 in range(0, n_ic, b_chunk):
                c1 = min(n_ic, c0 + b_chunk)
                p_src = np.ascontiguousarray(
                    int_buf[i_pars[c0:c1]], dtype=np.float64
                )
                int_buf[i_slots[c0:c1]] += _apply_octant_3d(
                    self._p2c_0,
                    self._p2c_1,
                    p_src,
                    i_octs[c0:c1],
                    p_ord,
                    p_ord,
                )
                del p_src

    def _run_pw_level_loopty(
        self,
        topo: SparseSweepTopology,
        isl: np.ndarray,
        slot: np.ndarray,
        i0_l: int,
        leaf_vol: float,
        pw_mats: tuple[np.ndarray, ...],
        lf_mats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
        kft: np.ndarray,
        f_2d: np.ndarray,
        pc_lev: np.ndarray,
        int_buf: np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Execute one DMK plane-wave level pass via Loopty Native-C kernels."""
        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        c_f, s_f, c_i, s_i, sfr, sfi, shr, shi = pw_mats
        q = self.quad_order
        p_ord = self.proxy_order
        n_pw = int(sfr.size)
        nh = int(shr.size)
        n0, n1, n2 = topo.n_s0, topo.n_s1, topo.n_s2
        if n0 == 0:
            return

        def _fwd_batch(
            arr_3d: np.ndarray,
            n_ax: int,
            cz: np.ndarray,
            sz: np.ndarray,
            cf: np.ndarray,
            sf: np.ndarray,
            nh_s: int,
            scale: float,
        ) -> tuple[np.ndarray, np.ndarray]:
            nb = int(arr_3d.shape[0])
            k_z = native_c_pareto_kernel(
                "dmk_p2pw_z", "<f8", parallel=(nb >= 4)
            )
            k_ay = native_c_pareto_kernel(
                "dmk_p2pw_axis", "<f8", parallel=(nb * n_ax >= 8)
            )
            k_ax = native_c_pareto_kernel(
                "dmk_p2pw_axis", "<f8", parallel=(nb >= 4)
            )
            t1_r = self._dmk_tmp("f_t1r", (nb, n_ax * n_ax, nh_s))
            t1_i = self._dmk_tmp("f_t1i", (nb, n_ax * n_ax, nh_s))
            k_z(
                cz,
                sz,
                float(scale),
                arr_3d.reshape(nb, n_ax * n_ax, n_ax),
                t1_r,
                t1_i,
            )
            t2_r = self._dmk_tmp("f_t2r", (nb * n_ax, n_pw, nh_s))
            t2_i = self._dmk_tmp("f_t2i", (nb * n_ax, n_pw, nh_s))
            k_ay(
                cf,
                sf,
                t1_r.reshape(nb * n_ax, n_ax, nh_s),
                t1_i.reshape(nb * n_ax, n_ax, nh_s),
                t2_r,
                t2_i,
            )
            del t1_r, t1_i
            pw_r = self._dmk_tmp("f_pwr", (nb, n_pw, n_pw * nh_s))
            pw_i = self._dmk_tmp("f_pwi", (nb, n_pw, n_pw * nh_s))
            k_ax(
                cf,
                sf,
                t2_r.reshape(nb, n_ax, n_pw * nh_s),
                t2_i.reshape(nb, n_ax, n_pw * nh_s),
                pw_r,
                pw_i,
            )
            del t2_r, t2_i
            return pw_r.reshape(nb, n_pw, n_pw, nh_s), pw_i.reshape(
                nb, n_pw, n_pw, nh_s
            )

        def _bwd_batch(
            loc_r: np.ndarray,
            loc_i: np.ndarray,
            n_ax: int,
            czi: np.ndarray,
            szi: np.ndarray,
            ci: np.ndarray,
            si: np.ndarray,
            nh_s: int,
            dst_3d: np.ndarray | None = None,
            *,
            accumulate: bool = False,
        ) -> np.ndarray:
            nb = int(loc_r.shape[0])
            k_ax = native_c_pareto_kernel(
                "dmk_pw2p_axis", "<f8", parallel=(nb >= 4)
            )
            k_ay = native_c_pareto_kernel(
                "dmk_pw2p_axis", "<f8", parallel=(nb * n_ax >= 8)
            )
            k_z = native_c_pareto_kernel(
                "dmk_pw2p_z",
                "<f8",
                accumulate=accumulate,
                parallel=(nb >= 4),
            )
            b1_r = self._dmk_tmp("b_b1r", (nb, n_ax, n_pw * nh_s))
            b1_i = self._dmk_tmp("b_b1i", (nb, n_ax, n_pw * nh_s))
            k_ax(
                ci,
                si,
                loc_r.reshape(nb, n_pw, n_pw * nh_s),
                loc_i.reshape(nb, n_pw, n_pw * nh_s),
                b1_r,
                b1_i,
            )
            b2_r = self._dmk_tmp("b_b2r", (nb * n_ax, n_ax, nh_s))
            b2_i = self._dmk_tmp("b_b2i", (nb * n_ax, n_ax, nh_s))
            k_ay(
                ci,
                si,
                b1_r.reshape(nb * n_ax, n_pw, nh_s),
                b1_i.reshape(nb * n_ax, n_pw, nh_s),
                b2_r,
                b2_i,
            )
            del b1_r, b1_i
            if dst_3d is None:
                out_3d = np.empty((nb, n_ax * n_ax, n_ax), dtype=np.float64)
            else:
                out_3d = dst_3d.reshape(nb, n_ax * n_ax, n_ax)
            k_z(
                czi,
                szi,
                b2_r.reshape(nb, n_ax * n_ax, nh_s),
                b2_i.reshape(nb, n_ax * n_ax, nh_s),
                out_3d,
            )
            del b2_r, b2_i
            return out_3d.reshape(nb, n_ax**3)

        def _contract_3d(
            mat: np.ndarray, src_3d: np.ndarray, scale: float, n_in: int, n_out: int
        ) -> np.ndarray:
            nb = int(src_3d.shape[0])
            k_c = native_c_pareto_kernel(
                "dmk_axis0_contract_rot", "<f8", accumulate=False, parallel=(nb >= 4)
            )
            t1 = np.empty((nb, n_in * n_in, n_out), dtype=np.float64)
            t2 = np.empty((nb, n_in * n_out, n_out), dtype=np.float64)
            t3 = np.empty((nb, n_out * n_out, n_out), dtype=np.float64)
            k_c(mat, float(scale), src_3d.reshape(nb, n_in, n_in * n_in), t1)
            k_c(mat, 1.0, t1.reshape(nb, n_in, n_in * n_out), t2)
            k_c(mat, 1.0, t2.reshape(nb, n_in, n_out * n_out), t3)
            return t3.reshape(nb, n_out**3)

        leaf_idx = np.flatnonzero(isl == 1)
        int_idx = np.flatnonzero(isl == 0)
        all_int = int_idx.size == n0
        all_leaf = leaf_idx.size == n0
        int_contig = all_int and np.array_equal(
            slot - i0_l, np.arange(n0, dtype=np.int32)
        )
        leaf_contig = (
            all_leaf
            and lf_mats is not None
            and np.array_equal(slot, np.arange(n0, dtype=np.int32))
        )

        # Prepare hoisted source buffers once across all Z-frequency slabs
        src_int_buf: np.ndarray | None = None
        src_leaf_buf: np.ndarray | None = None
        src_leaf_pc_odd: np.ndarray | None = None
        if int_contig:
            src_int_buf = pc_lev
        elif int_idx.size > 0:
            rel_int = slot[int_idx] - i0_l
            if np.array_equal(rel_int, np.arange(int_idx.size, dtype=np.int32)):
                src_int_buf = pc_lev
            else:
                src_int_buf = np.ascontiguousarray(
                    pc_lev[rel_int], dtype=np.float64
                )
        if leaf_contig:
            src_leaf_buf = f_2d
        elif leaf_idx.size > 0:
            f_sub = np.ascontiguousarray(f_2d[slot[leaf_idx]], dtype=np.float64)
            if lf_mats is not None:
                src_leaf_buf = f_sub
            else:
                src_leaf_pc_odd = _contract_3d(
                    self._den2pc, f_sub, leaf_vol, q, p_ord
                )

        (xp, xps, xs, xss, xn, xns), (yp, yps, ys, yss, yn, yns), (
            zp,
            zps,
            zs,
            zss,
            zn,
            zns,
        ) = _get_split_topo(topo)
        k_sx = native_c_pareto_kernel(
            "dmk_pw_shift_x", "<f8", parallel=(n1 >= 4)
        )
        k_sy = native_c_pareto_kernel(
            "dmk_pw_shift_y", "<f8", parallel=(n2 >= 4)
        )
        k_sz = native_c_pareto_kernel(
            "dmk_pw_shift_z_mul", "<f8", parallel=(n0 >= 4)
        )

        # Stream over Z-frequency slabs so peak PW scratch stays <= ~16 MiB
        max_nb = max(n0, n1, n2, 1)
        bytes_per_kz = 32 * max_nb * n_pw * n_pw
        hz_chunk = max(1, min(nh, 4_000_000 // max(bytes_per_kz, 1)))
        int_b_chunk = max(4, 2_000_000 // max(1, p_ord**3 * 8))
        leaf_b_chunk = max(8, 1_000_000 // max(1, 16 * n_pw * n_pw))

        for kz0 in range(0, nh, hz_chunk):
            kz1 = min(nh, kz0 + hz_chunk)
            nh_s = kz1 - kz0
            cz_f = np.ascontiguousarray(c_f[kz0:kz1])
            sz_f = np.ascontiguousarray(s_f[kz0:kz1])
            cz_i = np.ascontiguousarray(c_i[:, kz0:kz1])
            sz_i = np.ascontiguousarray(s_i[:, kz0:kz1])
            if lf_mats is not None:
                lcz_f = np.ascontiguousarray(lf_mats[0][kz0:kz1])
                lsz_f = np.ascontiguousarray(lf_mats[1][kz0:kz1])
                lcz_i = np.ascontiguousarray(lf_mats[2][:, kz0:kz1])
                lsz_i = np.ascontiguousarray(lf_mats[3][:, kz0:kz1])
            else:
                lcz_f = lsz_f = lcz_i = lsz_i = cz_f

            # Stage 1: proxy / leaf -> PW slab
            if all_int:
                assert src_int_buf is not None
                pw0_r, pw0_i = _fwd_batch(
                    src_int_buf, p_ord, cz_f, sz_f, c_f, s_f, nh_s, 1.0
                )
            elif all_leaf and lf_mats is not None:
                assert src_leaf_buf is not None
                pw0_r, pw0_i = _fwd_batch(
                    src_leaf_buf,
                    q,
                    lcz_f,
                    lsz_f,
                    lf_mats[0],
                    lf_mats[1],
                    nh_s,
                    leaf_vol,
                )
            else:
                pw0_r = np.empty((n0, n_pw, n_pw, nh_s), dtype=np.float64)
                pw0_i = np.empty((n0, n_pw, n_pw, nh_s), dtype=np.float64)
                if src_int_buf is not None:
                    n_ii = int(int_idx.size)
                    for c0 in range(0, n_ii, int_b_chunk):
                        c1 = min(n_ii, c0 + int_b_chunk)
                        r_i, i_i = _fwd_batch(
                            src_int_buf[c0:c1],
                            p_ord,
                            cz_f,
                            sz_f,
                            c_f,
                            s_f,
                            nh_s,
                            1.0,
                        )
                        pw0_r[int_idx[c0:c1]] = r_i
                        pw0_i[int_idx[c0:c1]] = i_i
                        del r_i, i_i
                if src_leaf_buf is not None and lf_mats is not None:
                    n_li = int(leaf_idx.size)
                    for c0 in range(0, n_li, leaf_b_chunk):
                        c1 = min(n_li, c0 + leaf_b_chunk)
                        r_l, i_l = _fwd_batch(
                            src_leaf_buf[c0:c1],
                            q,
                            lcz_f,
                            lsz_f,
                            lf_mats[0],
                            lf_mats[1],
                            nh_s,
                            leaf_vol,
                        )
                        pw0_r[leaf_idx[c0:c1]] = r_l
                        pw0_i[leaf_idx[c0:c1]] = i_l
                        del r_l, i_l
                elif src_leaf_pc_odd is not None:
                    n_li = int(leaf_idx.size)
                    for c0 in range(0, n_li, int_b_chunk):
                        c1 = min(n_li, c0 + int_b_chunk)
                        r_l, i_l = _fwd_batch(
                            src_leaf_pc_odd[c0:c1],
                            p_ord,
                            cz_f,
                            sz_f,
                            c_f,
                            s_f,
                            nh_s,
                            1.0,
                        )
                        pw0_r[leaf_idx[c0:c1]] = r_l
                        pw0_i[leaf_idx[c0:c1]] = i_l
                        del r_l, i_l

            # Stage 2: 3-stage colleague PW shifts + kft multiply (freeing stages)
            pw1_r = self._dmk_tmp("s_pw1r", (n1, n_pw, n_pw * nh_s))
            pw1_i = self._dmk_tmp("s_pw1i", (n1, n_pw, n_pw * nh_s))
            k_sx(
                pw0_r.reshape(n0, n_pw, n_pw * nh_s),
                pw0_i.reshape(n0, n_pw, n_pw * nh_s),
                xp,
                xps,
                xs,
                xss,
                xn,
                xns,
                sfr,
                sfi,
                pw1_r,
                pw1_i,
            )
            del pw0_r, pw0_i
            pw2_r = self._dmk_tmp("s_pw2r", (n2, n_pw, n_pw, nh_s))
            pw2_i = self._dmk_tmp("s_pw2i", (n2, n_pw, n_pw, nh_s))
            k_sy(
                pw1_r.reshape(n1, n_pw, n_pw, nh_s),
                pw1_i.reshape(n1, n_pw, n_pw, nh_s),
                yp,
                yps,
                ys,
                yss,
                yn,
                yns,
                sfr,
                sfi,
                pw2_r,
                pw2_i,
            )
            del pw1_r, pw1_i
            loc_r = self._dmk_tmp("s_locr", (n0, n_pw * n_pw, nh_s))
            loc_i = self._dmk_tmp("s_loci", (n0, n_pw * n_pw, nh_s))
            shr_s = np.ascontiguousarray(shr[kz0:kz1])
            shi_s = np.ascontiguousarray(shi[kz0:kz1])
            kft_s = np.ascontiguousarray(kft[:, :, kz0:kz1]).reshape(
                n_pw * n_pw, nh_s
            )
            k_sz(
                pw2_r.reshape(n2, n_pw * n_pw, nh_s),
                pw2_i.reshape(n2, n_pw * n_pw, nh_s),
                zp,
                zps,
                zs,
                zss,
                zn,
                zns,
                shr_s,
                shi_s,
                kft_s,
                loc_r,
                loc_i,
            )
            del pw2_r, pw2_i

            # Stage 3: PW slab -> proxy / leaf potential accumulation
            if int_contig:
                _bwd_batch(
                    loc_r,
                    loc_i,
                    p_ord,
                    cz_i,
                    sz_i,
                    c_i,
                    s_i,
                    nh_s,
                    dst_3d=int_buf[i0_l : i0_l + n0],
                    accumulate=True,
                )
            elif leaf_contig and lf_mats is not None:
                _bwd_batch(
                    loc_r,
                    loc_i,
                    q,
                    lcz_i,
                    lsz_i,
                    lf_mats[2],
                    lf_mats[3],
                    nh_s,
                    dst_3d=out,
                    accumulate=True,
                )
            else:
                if int_idx.size > 0:
                    n_ii = int(int_idx.size)
                    for c0 in range(0, n_ii, int_b_chunk):
                        c1 = min(n_ii, c0 + int_b_chunk)
                        sub_i = int_idx[c0:c1]
                        lr_i = np.ascontiguousarray(loc_r[sub_i], dtype=np.float64)
                        li_i = np.ascontiguousarray(loc_i[sub_i], dtype=np.float64)
                        pp_i = _bwd_batch(
                            lr_i,
                            li_i,
                            p_ord,
                            cz_i,
                            sz_i,
                            c_i,
                            s_i,
                            nh_s,
                            accumulate=False,
                        )
                        int_buf[slot[sub_i]] += pp_i
                        del lr_i, li_i, pp_i
                if leaf_idx.size > 0:
                    n_li = int(leaf_idx.size)
                    for c0 in range(0, n_li, leaf_b_chunk):
                        c1 = min(n_li, c0 + leaf_b_chunk)
                        sub_l = leaf_idx[c0:c1]
                        lr_l = np.ascontiguousarray(loc_r[sub_l], dtype=np.float64)
                        li_l = np.ascontiguousarray(loc_i[sub_l], dtype=np.float64)
                        if lf_mats is not None:
                            u_l = _bwd_batch(
                                lr_l,
                                li_l,
                                q,
                                lcz_i,
                                lsz_i,
                                lf_mats[2],
                                lf_mats[3],
                                nh_s,
                                accumulate=False,
                            )
                        else:
                            pp_l = _bwd_batch(
                                lr_l,
                                li_l,
                                p_ord,
                                cz_i,
                                sz_i,
                                c_i,
                                s_i,
                                nh_s,
                                accumulate=False,
                            )
                            u_l = _contract_3d(self._pc2pot, pp_l, 1.0, p_ord, q)
                        out[slot[sub_l]] += u_l
                        del lr_l, li_l, u_l
            del loc_r, loc_i

    def solve(self, f_leaves: np.ndarray) -> np.ndarray:
        """Evaluate the 3D volume potential on leaf densities *f_leaves*.

        :arg f_leaves: Nodal source values of shape ``(n_leaves, q^3)`` or
            flat ``(n_dof,)``.
        :returns: Volume potential matching the shape of *f_leaves*.
        """
        arr = np.asarray(f_leaves, dtype=np.float64)
        orig_shape = arr.shape
        if arr.ndim == 1 and arr.size == self.n_dof:
            f_2d = np.ascontiguousarray(
                arr.reshape(self.n_leaves, self.n_q), dtype=np.float64
            )
        elif arr.shape == (self.n_leaves, self.n_q):
            f_2d = np.ascontiguousarray(arr, dtype=np.float64)
        else:
            raise ValueError(
                f"Expected f_leaves shape {(self.n_leaves, self.n_q)} or "
                f"({self.n_dof},), got {arr.shape}"
            )

        t_tot0 = time.perf_counter()
        out = np.zeros((self.n_leaves, self.n_q), dtype=np.float64)
        use_native = (
            self.backend in ("auto", "c") and pareto_native_c_available()
        )
        if self.backend == "c" and not use_native:
            raise RuntimeError(
                "Compiled Loopty Pareto backend requested but unavailable"
            )

        counted_flops = 0
        p_ord = self.proxy_order
        q = self.quad_order

        # 1. Far-field DMK: upward c2p -> root & diff PW passes -> downward p2c
        # Uses ONE shared internal proxy buffer (halving internal memory!)
        t_far0 = time.perf_counter()
        n_int = self.tree.n_internal
        int_buf = np.zeros((max(n_int, 1), self.n_p), dtype=np.float64)

        # 1a. Upward pass (streaming leaf den2pc + c2p into internal boxes)
        for plev in range(self.tree.max_level - 1, -1, -1):
            meta = self._parent_level_meta.get(plev)
            if meta is None:
                continue
            p_int_ids, ch_isl, ch_slot = meta
            leaf_vol = (self.tree.root_extent * (0.5 ** (plev + 1))) ** 3
            if use_native:
                self._run_dmk_upward_loopty(
                    p_int_ids, ch_isl, ch_slot, leaf_vol, f_2d, int_buf
                )
            else:
                for ip in range(int(p_int_ids.size)):
                    p_out = int_buf[int(p_int_ids[ip])].reshape(p_ord, p_ord, p_ord)
                    for oct_i in range(8):
                        kind = int(ch_isl[ip, oct_i])
                        if kind < 0:
                            continue
                        slot = int(ch_slot[ip, oct_i])
                        if kind == 1:
                            fb = f_2d[slot].reshape(q, q, q)
                            src_pc = leaf_vol * np.einsum(
                                "ai,bj,ck,ijk->abc",
                                self._den2pc,
                                self._den2pc,
                                self._den2pc,
                                fb,
                            )
                        else:
                            src_pc = int_buf[slot].reshape(p_ord, p_ord, p_ord)
                        mx = self._c2p_1 if (oct_i & 4) else self._c2p_0
                        my = self._c2p_1 if (oct_i & 2) else self._c2p_0
                        mz = self._c2p_1 if (oct_i & 1) else self._c2p_0
                        p_out += np.einsum("ai,bj,ck,ijk->abc", mx, my, mz, src_pc)
            n_ch_leaf = int(np.sum(ch_isl == 1))
            n_ch_int = int(np.sum(ch_isl == 0))
            counted_flops += (
                n_ch_leaf * 2 * (q**2 * p_ord * q + q * p_ord**2 * q + p_ord**3 * q)
            )
            counted_flops += n_ch_int * 6 * (p_ord**4)

        # 1b. Root-level PW pass (G_root(sigma_root) on root box 0)
        root_topo = self._all_topos[0]
        i0_0, i1_0 = self._level_int_ranges[0]
        pc_lev0 = (
            np.ascontiguousarray(int_buf[i0_0:i1_0].copy())
            if i1_0 > i0_0
            else np.zeros((1, self.n_p), dtype=np.float64)
        )
        if i1_0 > i0_0:
            int_buf[i0_0:i1_0] = 0.0
        if use_native:
            self._run_pw_level_loopty(
                root_topo,
                self._level_box_is_leaf[0],
                self._level_box_slot[0],
                i0_0,
                self.tree.root_extent**3,
                self._root_pw_mats,
                self._root_leaf_pw,
                self._root_kft,
                f_2d,
                pc_lev0,
                int_buf,
                out,
            )
        else:
            self._run_pw_level_numpy(
                -1,
                root_topo,
                self._root_pw_mats,
                self._root_kft,
                f_2d,
                pc_lev0,
                int_buf,
                out,
            )
        npw_r = self.plan.root_level.n_pw
        counted_flops += 2 * (
            p_ord**3 * npw_r + p_ord**2 * npw_r**2 + p_ord * npw_r**3
        )

        # 1c. Difference-level PW passes (levels 0 .. max_level - 1)
        for lev, dspec in enumerate(self.plan.diff_levels):
            topo = self._all_topos[lev]
            leaf_vol = (self.tree.root_extent * (0.5**lev)) ** 3
            i0_l, i1_l = self._level_int_ranges[lev]
            if lev == 0:
                pc_lev = pc_lev0
            else:
                pc_lev = (
                    np.ascontiguousarray(int_buf[i0_l:i1_l].copy())
                    if i1_l > i0_l
                    else np.zeros((1, self.n_p), dtype=np.float64)
                )
                if i1_l > i0_l:
                    int_buf[i0_l:i1_l] = 0.0
            if use_native:
                self._run_pw_level_loopty(
                    topo,
                    self._level_box_is_leaf[lev],
                    self._level_box_slot[lev],
                    i0_l,
                    leaf_vol,
                    self._diff_pw_mats[lev],
                    self._diff_leaf_pw[lev],
                    self._diff_kft[lev],
                    f_2d,
                    pc_lev,
                    int_buf,
                    out,
                )
            else:
                # Reconstruct full-index view for NumPy reference
                pc_full = np.zeros_like(int_buf)
                if i1_l > i0_l:
                    pc_full[i0_l:i1_l] = pc_lev
                self._run_pw_level_numpy(
                    lev,
                    topo,
                    self._diff_pw_mats[lev],
                    self._diff_kft[lev],
                    f_2d,
                    pc_full,
                    int_buf,
                    out,
                )
            if lev != 0:
                del pc_lev
            self._dmk_buf_pool.clear()
            npw_d = dspec.n_pw
            n_l_lev = int(np.sum(self._level_box_is_leaf[lev] == 1))
            n_i_lev = topo.n_s0 - n_l_lev
            counted_flops += (
                n_i_lev
                * 2
                * (p_ord**3 * npw_d + p_ord**2 * npw_d**2 + p_ord * npw_d**3)
            )
            counted_flops += (
                n_l_lev * 2 * (q**3 * npw_d + q**2 * npw_d**2 + q * npw_d**3)
            )
            counted_flops += topo.n_s0 * 18 * (npw_d * npw_d * ((npw_d + 1) // 2))

        # 1d. Downward pass (p2c + streaming leaf pc2pot)
        for plev in range(self.tree.max_level):
            meta = self._parent_level_meta.get(plev)
            if meta is None:
                continue
            p_int_ids, ch_isl, ch_slot = meta
            if use_native:
                self._run_dmk_downward_loopty(
                    p_int_ids, ch_isl, ch_slot, int_buf, out
                )
            else:
                for ip in range(int(p_int_ids.size)):
                    p_in = int_buf[int(p_int_ids[ip])].reshape(p_ord, p_ord, p_ord)
                    for oct_i in range(8):
                        kind = int(ch_isl[ip, oct_i])
                        if kind < 0:
                            continue
                        slot = int(ch_slot[ip, oct_i])
                        mx = self._p2c_1 if (oct_i & 4) else self._p2c_0
                        my = self._p2c_1 if (oct_i & 2) else self._p2c_0
                        mz = self._p2c_1 if (oct_i & 1) else self._p2c_0
                        ch_pp = np.einsum("ai,bj,ck,ijk->abc", mx, my, mz, p_in)
                        if kind == 1:
                            u_l = np.einsum(
                                "ai,bj,ck,ijk->abc",
                                self._pc2pot,
                                self._pc2pot,
                                self._pc2pot,
                                ch_pp,
                            )
                            out[slot] += u_l.ravel()
                        else:
                            int_buf[slot] += ch_pp.ravel()
            n_ch_leaf = int(np.sum(ch_isl == 1))
            n_ch_int = int(np.sum(ch_isl == 0))
            counted_flops += (
                n_ch_leaf
                * 2
                * (p_ord**2 * q * p_ord + p_ord * q**2 * p_ord + q**3 * p_ord)
            )
            counted_flops += n_ch_int * 6 * (p_ord**4)
        t_far = time.perf_counter() - t_far0
        # Release internal proxy buffers before local SOG residual allocation
        del int_buf, pc_lev0
        self._dmk_buf_pool.clear()

        # 2. Local List-1 residual (same-level via FastSOGList1Engine)
        t_near0 = time.perf_counter()
        for lev, (lids, topo) in self._same_topos.items():
            eng = (
                self._local_sog_finest[lev]
                if lev == self.tree.max_level
                else self._local_sog_coarse[lev]
            )
            h_l = self.tree.root_extent * (0.5**lev)
            out_scale = (h_l * h_l) if self.kernel == "laplace" else 1.0
            if lids.size == self.n_leaves:
                eng.apply_sparse_level(
                    topo, f_2d, out_s0=out, out_scale=out_scale, backend=self.backend
                )
            else:
                f_sub = np.ascontiguousarray(f_2d[lids], dtype=np.float64)
                u_sub = eng.apply_sparse_level(
                    topo, f_sub, out_scale=out_scale, backend=self.backend
                )
                out[lids] += u_sub
            counted_flops += eng.flop_report().total_flops_per_box * int(lids.size)
        t_near = time.perf_counter() - t_near0

        # 3. Touching cross-level List-1 residual (ZERO List-3, ZERO List-4!)
        t_cross0 = time.perf_counter()
        if not self.tree.is_uniform:
            cross_groups: tuple[
                tuple[Literal["c2f", "f2c"], CrossLevelPairGroup], ...
            ] = (
                ("c2f", self.tree.cross_list1_c2f),
                ("f2c", self.tree.cross_list1_f2c),
            )
            for direction, grp in cross_groups:
                if grp.n_pairs == 0:
                    continue
                if self.kernel == "laplace":
                    assert self._unit_local_coarse is not None
                    h_c = self.tree.root_extent * (
                        0.5 ** grp.pair_coarse_level.astype(np.float64)
                    )
                    scales = np.ascontiguousarray(h_c * h_c, dtype=np.float64)
                    self._unit_local_coarse.apply_cross_level(
                        direction,
                        grp.tgt_leaf_ids,
                        grp.group_starts,
                        grp.pair_src_leaf,
                        grp.pair_sx,
                        grp.pair_sy,
                        grp.pair_sz,
                        scales,
                        f_2d,
                        out,
                        backend=self.backend,
                    )
                    counted_flops += (
                        grp.n_pairs
                        * 6
                        * (q**4)
                        * max(1, self._unit_local_coarse.n_terms // 2)
                    )
                else:
                    for c_lev in np.unique(grp.pair_coarse_level):
                        cl = int(c_lev)
                        eng = self._local_sog_coarse[cl]
                        h_c = self.tree.root_extent * (0.5**cl)
                        rows: list[tuple[int, int, int, int, int]] = []
                        for g in range(int(grp.tgt_leaf_ids.size)):
                            tl = int(grp.tgt_leaf_ids[g])
                            for ip in range(
                                int(grp.group_starts[g]),
                                int(grp.group_starts[g + 1]),
                            ):
                                if int(grp.pair_coarse_level[ip]) == cl:
                                    rows.append(
                                        (
                                            tl,
                                            int(grp.pair_src_leaf[ip]),
                                            int(grp.pair_sx[ip]),
                                            int(grp.pair_sy[ip]),
                                            int(grp.pair_sz[ip]),
                                        )
                                    )
                        if not rows:
                            continue
                        tgts: list[int] = []
                        starts: list[int] = [0]
                        srcs, sxs, sys_, szs = [], [], [], []
                        prev_t = -1
                        for t, s, sx, sy, sz in rows:
                            if t != prev_t:
                                if prev_t >= 0:
                                    starts.append(len(srcs))
                                tgts.append(t)
                                prev_t = t
                            srcs.append(s)
                            sxs.append(sx)
                            sys_.append(sy)
                            szs.append(sz)
                        starts.append(len(srcs))
                        scales = np.full(len(srcs), h_c * h_c, dtype=np.float64)
                        eng.apply_cross_level(
                            direction,
                            np.ascontiguousarray(tgts, dtype=np.int32),
                            np.ascontiguousarray(starts, dtype=np.int32),
                            np.ascontiguousarray(srcs, dtype=np.int32),
                            np.ascontiguousarray(sxs, dtype=np.int32),
                            np.ascontiguousarray(sys_, dtype=np.int32),
                            np.ascontiguousarray(szs, dtype=np.int32),
                            scales,
                            f_2d,
                            out,
                            backend=self.backend,
                        )
                        counted_flops += (
                            len(srcs) * 6 * (q**4) * max(1, eng.n_terms // 2)
                        )
        t_cross = time.perf_counter() - t_cross0

        t_tot = time.perf_counter() - t_tot0
        self.last_timing = ParetoVolumeTiming(
            setup_s=self.setup_time_s,
            near_s=t_near,
            far_s=t_far,
            cross_level_s=t_cross,
            total_s=t_tot,
            counted_flops=counted_flops,
            attained_gflops=(counted_flops / max(t_tot, 1.0e-12)) * 1.0e-9,
            peak_rss_mb=_read_vmhwm_mb(),
            n_boxes=self.tree.n_boxes,
            n_leaves=self.n_leaves,
            n_dof=self.n_dof,
        )
        return out.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 8. Exact Analytical Gaussian Volume Potentials & Pareto Config Selector
# ---------------------------------------------------------------------------


def eval_gaussian_laplace_potential_3d(
    pts_3xn: np.ndarray,
    centers: np.ndarray,
    alphas: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact 3D free-space Laplace ``(f, u)`` for a sum of Gaussians.

    For each component :math:`f_k(x) = w_k e^{-\\alpha_k |x - c_k|^2}`, the
    exact free-space volume potential :math:`u_k(x) = \\int_{\\mathbb{R}^3}
    f_k(y) / (4\\pi |x - y|) \\, dy` is

    .. math::

        u_k(x) = w_k \\frac{\\sqrt{\\pi}}{4 \\alpha_k^{3/2}}
                 \\frac{\\operatorname{erf}(\\sqrt{\\alpha_k}\\, r_k)}{r_k},
        \\qquad u_k(c_k) = \\frac{w_k}{2 \\alpha_k},

    computed stably near :math:`r_k = 0` via the exact Taylor series.

    :arg pts_3xn: Evaluation coordinates of shape ``(3, N)``.
    :arg centers: Gaussian centers of shape ``(K, 3)``.
    :arg alphas: Positive Gaussian exponents of shape ``(K,)``.
    :arg weights: Optional component amplitudes of shape ``(K,)`` (default 1).
    :returns: ``(f, u)`` arrays of shape ``(N,)``.
    """
    pts = np.asarray(pts_3xn, dtype=np.float64)
    ctrs = np.atleast_2d(np.asarray(centers, dtype=np.float64))
    als = np.atleast_1d(np.asarray(alphas, dtype=np.float64))
    ws = (
        np.ones(als.size, dtype=np.float64)
        if weights is None
        else np.atleast_1d(np.asarray(weights, dtype=np.float64))
    )
    n_pts = int(pts.shape[1])
    f_tot = np.zeros(n_pts, dtype=np.float64)
    u_tot = np.zeros(n_pts, dtype=np.float64)
    sqrt_pi = math.sqrt(math.pi)

    for k in range(int(als.size)):
        a = float(als[k])
        w = float(ws[k])
        c = ctrs[k]
        dx = pts[0] - c[0]
        dy = pts[1] - c[1]
        dz = pts[2] - c[2]
        r2 = dx * dx + dy * dy + dz * dz
        f_tot += w * np.exp(-a * r2)

        r = np.sqrt(r2)
        sr = math.sqrt(a) * r
        small = sr < 1.0e-4
        val = np.empty(n_pts, dtype=np.float64)
        if np.any(small):
            sr2 = sr[small] ** 2
            # erf(x)/x = (2/sqrt(pi)) * (1 - x^2/3 + x^4/10 - x^6/42)
            val[small] = (w / (2.0 * a)) * (
                1.0 - sr2 / 3.0 + (sr2 * sr2) / 10.0 - (sr2 * sr2 * sr2) / 42.0
            )
        large = ~small
        if np.any(large):
            val[large] = (
                w * (sqrt_pi / (4.0 * (a**1.5))) * (erf(sr[large]) / r[large])
            )
        u_tot += val

    return f_tot, u_tot


def select_pareto_volume_config(
    tol: float,
    *,
    adaptive: bool = False,
    kernel: ParetoKernelKind = "laplace",
    kappa: float = 0.0,
    domain: tuple[float, float] = (-1.0, 1.0),
    solver: ParetoSolverKind | None = None,
) -> ParetoVolumeConfig:
    """Select Pareto-optimal ``(solver, quad_order, tree_levels)`` for *tol*.

    Favors high-order big-box discretizations (``q = 8..16``) to minimize
    total box count and maximize BLAS-3 / AVX2+FMA arithmetic throughput on
    both smooth uniform and multi-scale adaptive 3D volume problems.

    :arg tol: Target relative max-norm error in ``(0, 1)``.
    :arg adaptive: ``False`` for smooth uniform problems, ``True`` for
        localized multi-scale problems requiring adaptive refinement.
    :arg kernel: ``"laplace"`` or ``"yukawa"``.
    :arg kappa: Screening parameter (``0.0`` for Laplace, ``> 0`` for Yukawa).
    :arg domain: Cubic domain bounds ``(a, b)``.
    :arg solver: Optional explicit solver override (``"sog_fmm"`` or
        ``"native_dmk"``). Defaults to ``"sog_fmm"``, which avoids large
        ``P^3`` proxy grids at high accuracy.
    :returns: :class:`ParetoVolumeConfig` recommendation.
    """
    tol_f = float(tol)
    if not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")
    chosen_solver: ParetoSolverKind = "sog_fmm" if solver is None else solver

    if not adaptive:
        # Smooth uniform Pareto frontier: high-order big boxes (L=1 or L=2)
        if tol_f >= 5.0e-4:
            q, min_l, max_l = 8, 2, 2
            note = "L=2 (64 boxes) q=8 minimizes DOFs and List-1 FLOPs at 1e-3"
        elif tol_f >= 5.0e-6:
            q, min_l, max_l = 10, 2, 2
            note = "L=2 (64 boxes) q=10 hits 1e-5 with L3-resident SOG sweeps"
        elif tol_f >= 5.0e-8:
            q, min_l, max_l = 12, 2, 2
            note = "L=2 (64 boxes) q=12 achieves 1e-7 with minimal far-field work"
        elif tol_f >= 5.0e-10:
            q, min_l, max_l = 14, 2, 2
            note = "L=2 (64 boxes) q=14 achieves 1e-9 on high-throughput AVX2 sweeps"
        else:
            q, min_l, max_l = 16, 2, 2
            note = "L=2 (64 boxes) q=16 achieves <=1e-10 with compact 262k DOFs"
    elif tol_f >= 5.0e-4:
        q, min_l, max_l = 6, 1, 5
        note = "Adaptive q=6 (L=1..5) resolves sharp spikes cheaply at 1e-3"
    elif tol_f >= 5.0e-6:
        q, min_l, max_l = 8, 1, 6
        note = "Adaptive q=8 (L=1..6) balances local SOG and tree depth at 1e-5"
    elif tol_f >= 5.0e-8:
        q, min_l, max_l = 10, 1, 6
        note = "Adaptive q=10 (L=1..6) cuts box count sharply at 1e-7"
    elif tol_f >= 5.0e-10:
        q, min_l, max_l = 12, 1, 6
        note = "Adaptive q=12 (L=1..6) reaches 1e-9 with <300 MB RSS"
    else:
        q, min_l, max_l = 12, 1, 7
        note = "Adaptive q=12 (L=1..7) reaches <=1e-10 with zero-OOM SOG List-3/4"

    return ParetoVolumeConfig(
        solver=chosen_solver,
        quad_order=q,
        min_leaf_level=min_l,
        max_leaf_level=max_l,
        tol=tol_f,
        adaptive=bool(adaptive),
        kernel=kernel,
        kappa=float(kappa),
        domain=(float(domain[0]), float(domain[1])),
        rationale=note,
    )


__all__ = [
    "CROSS_LEVEL_SHIFTS_ALL",
    "CROSS_LEVEL_SHIFTS_POS",
    "CSRPairGroup",
    "CrossLevelPairGroup",
    "FastNativeBoxDMK",
    "FastSOGList1Engine",
    "FastSOGList1Timing",
    "FastSOGVolumeFMM",
    "ParetoBackend",
    "ParetoKernelKind",
    "ParetoSolverKind",
    "ParetoVolumeConfig",
    "ParetoVolumeTiming",
    "SparseSweepTopology",
    "VolumeOctree3D",
    "build_sparse_sweep_topology",
    "build_uniform_sweep_topology",
    "eval_gaussian_laplace_potential_3d",
    "pareto_native_c_available",
    "select_pareto_volume_config",
]
