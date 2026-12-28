# SPDX-License-Identifier: MIT
"""Compiled C99+OpenMP 2D wideband Helmholtz FMM (low- to high-frequency).

Provides a self-contained, pure-host 2D Helmholtz fast multipole method
(:class:`WidebandHelmholtz2DFMM` and :func:`wideband_helmholtz_2d_fmm`)
spanning seamlessly from deep sub-wavelength clusters (:math:`k D \\ll 1`)
to extreme high-frequency regimes (:math:`k D \\ge 10^5`):

1. **Adaptive 2D Quadtree & Exact Four-List Decomposition**:
   Builds a sparse adaptive quadtree and exact Carrier--Greengard--Rokhlin
   interaction lists (List 1 near-field P2P, List 2 same-level M2L, List 3
   finer-to-coarser M2P, and List 4 coarser-to-finer P2L) directly in
   compiled C99 for both uniform and adaptive point clouds
   (``sources == targets`` and ``sources != targets``).
2. **Low-Frequency Regime (:math:`k h \\lesssim k h_{\\mathrm{switch}}`)**:
   Uses :math:`r_{\\mathrm{scale}}`-normalized cylindrical Bessel/Hankel
   multipole and local expansions with Graf's addition theorem for M2M, M2L,
   and L2L, remaining completely immune to low-frequency diagonal breakdown
   and underflow/overflow down to :math:`k h \\to 0^+`.
3. **High-Frequency Regime (:math:`k h \\gtrsim k h_{\\mathrm{switch}}`)**:
   Uses Rokhlin's diagonalized far-field signature representation sampled on
   5-smooth equispaced angular grids :math:`P(k h, \\epsilon)` with compiled
   C99 mixed-radix 2/3/5 Stockham FFT interpolation/anterpolation for M2M
   and L2L, pure :math:`O(P)` pointwise complex multiply-add M2L using shared
   7-orbit :math:`D_4`-symmetric translation tables, and thread-local signature
   accumulation so peak memory stays minimal even at :math:`k D = 10^6`.
4. **Seamless Exact Crossover**:
   Connects low-frequency Bessel/Hankel levels and high-frequency signature
   levels via the exact Fourier identity
   :math:`\\widehat{S}_n = i^{-n} M_n` and
   :math:`\\widehat{L}_n = i^{-n} L_n` (with :math:`r_{\\mathrm{scale}} = 1`),
   automatically selecting the FP64-safe crossover threshold for any requested
   tolerance :math:`\\epsilon` and real or complex damped wavenumber
   :math:`k` (:math:`\\operatorname{Im} k \\ge 0`).
5. **Fast Compiled Near-Field & Reference Direct Evaluator**:
   Includes a portable C99 + OpenMP Hankel evaluator (:math:`H_0^{(1)}` and
   :math:`H_1^{(1)}`) using piecewise Chebyshev/asymptotic approximations for
   real arguments and power series plus Watson's non-oscillatory integral for
   complex arguments in the upper half-plane, supporting charges, dipoles,
   and potential/gradient outputs (``pg = 1, 2``), with a full pure-NumPy
   fallback.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.special import hankel1, hankel1e, jv, jve

from volumential.tree.adaptive import (
    adaptive_tree_to_pair_dict,
    build_adaptive_tree_numpy,
)
from volumential.tree.geometry import (
    canonical_list2_offsets_2d,
    normalize_points,
)


#: Supported 2D Helmholtz kernel normalizations.
Helmholtz2DNormalization = Literal["green", "hankel"]

#: Explicit layout selector for 2D point coordinate arrays.
PointsLayout2D = Literal["auto", "2xN", "Nx2"]

#: Maximum scratch bytes for chunked high-frequency Rokhlin signature buffers.
_SIG_CHUNK_BYTES: int = 4 * 1024 * 1024

#: Maximum persistent far-field workspace bytes for pre-bound Loopty kernels.
_MAX_PERSISTENT_WS_BYTES: int = 64 * 1024 * 1024


# ---------------------------------------------------------------------------
# 1. Verified Loopty AOT External Helpers & Native-C Loopty Kernels
# ---------------------------------------------------------------------------


def _rows(values: np.ndarray, *, offsets: np.ndarray) -> Any:
    """Lazily construct a :class:`loopty.Rows` wrapper without top-level import."""
    from loopty import Rows

    return Rows(values, offsets=offsets)


def _load_c_lib() -> Any | None:
    """Load the SHA-256 verified 2D wideband AOT helper library."""
    try:
        from volumential.fmm._wideband_2d_kernels import (
            load_wideband_2d_aot_helpers,
        )
    except ImportError:
        return None
    return load_wideband_2d_aot_helpers()


def wideband_helmholtz_2d_c_available() -> bool:
    """Return ``True`` when the compiled Loopty + AOT 2D backend is available."""
    try:
        from volumential.fmm._wideband_2d_kernels import (
            wideband_2d_aot_helpers_available,
        )
    except ImportError:
        return False
    return wideband_2d_aot_helpers_available()


def _make_readonly(*arrays: np.ndarray) -> None:
    """Mark fixed index arrays read-only for Loopty ``auto_checking_once``."""
    for arr in arrays:
        arr.setflags(write=False)


def _rokhlin_mode_tables(
    p: int, p_sig: int, rscale: float, *, inverse_scale: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build read-only ``(bins, scale_r, scale_i)`` for Bessel pack/unpack."""
    ns = np.arange(-p, p + 1, dtype=np.int32)
    bins = np.ascontiguousarray(np.where(ns >= 0, ns, p_sig + ns), dtype=np.int32)
    if inverse_scale:
        rot = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[ns & 3]
        sc = (rscale ** np.abs(ns)) * rot / float(p_sig)
    else:
        rot = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[(-ns) & 3]
        sc = (rscale ** np.abs(ns)) * rot
    sc_r = np.ascontiguousarray(sc.real, dtype=np.float64)
    sc_i = np.ascontiguousarray(sc.imag, dtype=np.float64)
    _make_readonly(bins, sc_r, sc_i)
    return bins, sc_r, sc_i


# ---------------------------------------------------------------------------
# 3. Canonical List-2 Offsets, Bandwidth Selection & Smooth FFT Helpers
# ---------------------------------------------------------------------------


def _build_canonical_list2_offsets() -> tuple[
    np.ndarray, dict[tuple[int, int], int]
]:
    """Return 40 canonical List-2 integer offsets ``(dx, dy)`` and inverse map."""
    arr = canonical_list2_offsets_2d()
    mapping = {(int(dx), int(dy)): i for i, (dx, dy) in enumerate(arr)}
    return arr, mapping


_CANONICAL_L2_OFFSETS, _CANONICAL_L2_MAP = _build_canonical_list2_offsets()

#: Seven canonical D4-orbit base offsets ``(a, b)``, ``a in {2, 3}, 0 <= b <= a``.
_CANONICAL_L2_BASE7: tuple[tuple[int, int], ...] = (
    (2, 0),
    (2, 1),
    (2, 2),
    (3, 0),
    (3, 1),
    (3, 2),
    (3, 3),
)


def _build_l2_d4_symmetry_map() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map each of the 40 canonical List-2 offsets to ``(base7, flip, rot_q)``."""
    base_idx = {ab: idx for idx, ab in enumerate(_CANONICAL_L2_BASE7)}
    off_base = np.empty(40, dtype=np.int32)
    off_flip = np.empty(40, dtype=np.int32)
    off_rotq = np.empty(40, dtype=np.int32)
    two_pi = 2.0 * math.pi
    half_pi = 0.5 * math.pi

    for oid in range(40):
        dx = int(_CANONICAL_L2_OFFSETS[oid, 0])
        dy = int(_CANONICAL_L2_OFFSETS[oid, 1])
        a, b = max(abs(dx), abs(dy)), min(abs(dx), abs(dy))
        b_id = base_idx[(a, b)]
        phi0 = math.atan2(float(b), float(a))
        phi = math.atan2(float(dy), float(dx))
        matched = False
        for flip in (0, 1):
            for rq in range(4):
                cand = (-phi0 if flip else phi0) + rq * half_pi
                diff = (phi - cand + math.pi) % two_pi - math.pi
                if abs(diff) < 1e-12:
                    off_base[oid] = b_id
                    off_flip[oid] = flip
                    off_rotq[oid] = rq
                    matched = True
                    break
            if matched:
                break
        if not matched:
            raise RuntimeError(f"Failed to map List-2 offset {(dx, dy)} under D4")
    return (
        np.ascontiguousarray(off_base, dtype=np.int32),
        np.ascontiguousarray(off_flip, dtype=np.int32),
        np.ascontiguousarray(off_rotq, dtype=np.int32),
    )


_L2_OFF_BASE, _L2_OFF_FLIP, _L2_OFF_ROTQ = _build_l2_d4_symmetry_map()


def _next_smooth_235_mult4(n: int) -> int:
    """Return a fast multiple-of-4 5-smooth FFT length ``2^a 3^b 5^c >= n``.

    Favors radix-4-rich factorizations (bounding the exponents of 3 and 5)
    within a few percent of ``n`` so large FFTs avoid deep radix-3 chains.
    """
    target = max(8, int(n))
    rem = target & 3
    if rem:
        target += 4 - rem
    best = 1 << max(30, target.bit_length() + 2)
    best_cost = float("inf")
    max_cand = int(target * 1.08) + 16
    p2 = 4
    a = 2
    while p2 < max_cand or p2 < best:
        p23 = p2
        b = 0
        while (p23 < max_cand or p23 < best) and b <= 4:
            p235 = p23
            c = 0
            while p235 < target and c < 3:
                p235 *= 5
                c += 1
            if p235 >= target:
                # Prefer smaller radix-4-heavy lengths (cost ~ n * weighted stages)
                n_r4 = a // 2
                n_r2 = a & 1
                cost = float(p235) * (1.0 * n_r4 + 1.15 * n_r2 + 1.35 * b + 1.6 * c)
                if p235 <= max_cand and cost < best_cost:
                    best = p235
                    best_cost = cost
                elif best_cost == float("inf") and p235 < best:
                    best = p235
            if p23 >= target:
                break
            p23 *= 3
            b += 1
        if p2 >= max_cand and best < (1 << max(30, target.bit_length() + 2)):
            break
        p2 *= 2
        a += 1
    return best


def _next_smooth_235_even(n: int) -> int:
    """Return the smallest even 5-smooth integer ``>= n`` (multiple of 4)."""
    return _next_smooth_235_mult4(n)


def _debye_eta(u: float) -> float:
    """Return Debye exponent ``eta(u) = arccosh(1/u) - sqrt(1 - u^2) > 0``."""
    t = math.sqrt(max(0.0, 1.0 - u * u))
    return math.log((1.0 + t) / u) - t


def _log_abs_jn_debye(n: int, x: float) -> float:
    """Overflow-free Debye uniform asymptotic estimate of ``log|J_n(x)|``."""
    if x <= 0.0:
        return 0.0 if n == 0 else -1e300
    nf = float(n)
    if nf <= x:
        denom = max(math.sqrt(max(0.0, x * x - nf * nf)), x ** (2.0 / 3.0))
        return 0.5 * math.log(2.0 / (math.pi * denom))
    u = x / nf
    eta = _debye_eta(u)
    t = math.sqrt(max(0.0, 1.0 - u * u))
    denom = max(nf * t, 0.5 * (nf ** (2.0 / 3.0)))
    return -nf * eta - 0.5 * math.log(2.0 * math.pi * denom)


def _log_abs_hn_ratio_debye(n: int, x: float) -> float:
    """Overflow-free Debye estimate of ``log|H_n^(1)(x) / H_0^(1)(x)|``."""
    if x <= 0.0:
        return 0.0 if n == 0 else 1e300
    nf = float(n)
    if nf <= x:
        denom = max(math.sqrt(max(0.0, x * x - nf * nf)), x ** (2.0 / 3.0))
        return 0.5 * math.log(x / denom)
    u = x / nf
    eta = _debye_eta(u)
    t = math.sqrt(max(0.0, 1.0 - u * u))
    denom = max(nf * t, 0.5 * (nf ** (2.0 / 3.0)))
    return nf * eta + 0.5 * math.log(x / denom)


def _log_abs_hankel1_ratio(n: int, z: complex) -> float:
    """Overflow-free ``log|H_n^(1)(z) / H_0^(1)(z)|`` via ``hankel1e`` + Debye."""
    h0 = abs(hankel1e(0, z))
    hn = abs(hankel1e(n, z))
    if math.isfinite(h0) and h0 > 0.0 and math.isfinite(hn) and hn > 0.0:
        return math.log(hn) - math.log(h0)
    return _log_abs_hn_ratio_debye(n, abs(z))


def _log_truncation_ratio(n: int, z_out: complex, z_in: complex) -> float:
    """Overflow-free ``log|H_n^(1)(z_out) J_n(z_in) / H_0^(1)(z_out)|``."""
    h0 = abs(hankel1e(0, z_out))
    hn = abs(hankel1e(n, z_out))
    jn = abs(jve(n, z_in))
    if (
        math.isfinite(h0)
        and h0 > 0.0
        and math.isfinite(hn)
        and hn > 0.0
        and math.isfinite(jn)
        and jn > 0.0
    ):
        return math.log(hn) - math.log(h0) + math.log(jn) + abs(z_in.imag)
    return (
        _log_abs_hn_ratio_debye(n, abs(z_out))
        + _log_abs_jn_debye(n, abs(z_in))
        + abs(z_in.imag)
    )


def _select_multipole_order(k: complex, h: float, tol: float) -> int:
    """Select minimal cylindrical multipole/local order ``p`` for box side ``h``."""
    kh = abs(k) * h
    target = max(tol * 0.05, 1e-15)
    # Small-kh geometric bound: ratio R / d_min = (sqrt(2)/2) / 1.5 = sqrt(2)/3
    if kh < 0.05:
        p = max(4, math.ceil(math.log(target) / math.log(math.sqrt(2.0) / 3.0)) + 1)
        return min(p, 64)

    r_box = 0.5 * math.sqrt(2.0) * h
    d_min = 1.5 * h
    z_out = k * d_min
    z_in = k * r_box
    log_target = math.log(target)

    # Overflow-free Debye bracket (valid up to arbitrary k*h without any ceiling)
    x_in = abs(z_in)
    x_out = abs(z_out)
    im_in = abs(z_in.imag)

    def _debye_log_err(n: int) -> float:
        return (
            _log_abs_hn_ratio_debye(n, x_out)
            + _log_abs_jn_debye(n, x_in)
            + im_in
        )

    min_p = max(4, math.ceil(x_in))
    lo_d = min_p
    if _debye_log_err(lo_d) < log_target:
        p_deb = lo_d
    else:
        step = max(16, math.ceil(6.0 * (x_in ** (1.0 / 3.0)) + 16.0))
        hi_d = lo_d + step
        while _debye_log_err(hi_d) >= log_target:
            lo_d = hi_d
            step *= 2
            hi_d = lo_d + step
        while hi_d - lo_d > 1:
            mid = (lo_d + hi_d) // 2
            if _debye_log_err(mid) < log_target:
                hi_d = mid
            else:
                lo_d = mid
        p_deb = hi_d

    # Refine tightly using scaled hankel1e/jve + Debye fallback (no upper cap,
    # while retaining the oscillatory bandwidth floor min_p = ceil(|z_in|)).
    lo = max(min_p, p_deb - max(8, math.ceil(1.5 * (x_in ** (1.0 / 3.0)) + 4.0)))
    hi = p_deb + max(8, math.ceil(1.5 * (x_in ** (1.0 / 3.0)) + 4.0))
    while lo > min_p and _log_truncation_ratio(lo, z_out, z_in) < log_target:
        hi = lo
        lo = max(min_p, lo - max(8, (hi - lo) * 2))
    while _log_truncation_ratio(hi, z_out, z_in) >= log_target:
        lo = hi
        hi = hi + max(16, math.ceil(2.0 * (x_in ** (1.0 / 3.0)) + 16.0))

    if _log_truncation_ratio(lo, z_out, z_in) < log_target:
        return max(min_p, lo)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _log_truncation_ratio(mid, z_out, z_in) < log_target:
            hi = mid
        else:
            lo = mid
    return max(min_p, hi)


def _select_rokhlin_params(
    k: complex,
    h: float,
    tol: float,
    p: int,
    crossover_kh: float | None,
) -> tuple[bool, int, int]:
    """Select Rokhlin diagonal M2L parameters ``(is_high, L, P)`` for side ``h``."""
    kh = abs(k) * h
    # Keep strongly damped levels in low-freq Graf mode (avoid exp(+Im(k)*r) growth)
    if k.imag * h > 2.2:
        return False, 0, 0

    min_kh = 1.5 if crossover_kh is None else float(crossover_kh)
    if kh < min_kh or p < 10:
        return False, 0, 0

    z_d = k * (2.0 * h)
    z_rho = k * (math.sqrt(2.0) * h)
    h0_e = abs(hankel1e(0, z_d))
    if h0_e == 0.0 or not math.isfinite(h0_e):
        return False, 0, 0

    target = max(tol * 0.05, 1e-15)
    log_target = math.log(target)

    lo = max(p, math.ceil(abs(z_rho)))
    hi_cap = 2 * p
    if _log_truncation_ratio(lo, z_d, z_rho) < log_target:
        l_rok = lo
    elif _log_truncation_ratio(hi_cap, z_d, z_rho) >= log_target:
        l_rok = hi_cap
    else:
        hi = hi_cap
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if _log_truncation_ratio(mid, z_d, z_rho) < log_target:
                hi = mid
            else:
                lo = mid
        l_rok = hi

    # Check FP64 cancellation safety in log space (overflow- and underflow-free)
    log_h_ratio = max(0.0, _log_abs_hankel1_ratio(l_rok, z_d))
    log_amp_ratio = log_h_ratio + math.sqrt(2.0) * max(k.imag, 0.0) * h
    log_thresh = math.log(tol) + math.log(0.12) - math.log(5e-16)
    if crossover_kh is None and log_amp_ratio > log_thresh:
        return False, 0, 0

    # Zero-aliasing signature grid size (multiple of 4 for D4 symmetry): P > L + 2*p
    p_sig = _next_smooth_235_mult4(l_rok + 2 * p + 4)
    return True, l_rok, p_sig


def _scaled_hankel_seq(p_max: int, z: complex, rscale: float) -> np.ndarray:
    """Compute ``w[q] = rscale^q * H_q^(1)(z)`` for ``q = 0..p_max`` safely."""
    if p_max < 0:
        return np.empty(0, dtype=np.complex128)
    # When rscale == 1 and |z| >= 0.5, scipy's Amos hankel1 is fast and exact
    if rscale == 1.0 and abs(z) >= 0.5:
        qs = np.arange(p_max + 1, dtype=np.float64)
        vals = hankel1(qs, z)
        if np.all(np.isfinite(vals)):
            return np.asarray(vals, dtype=np.complex128)

    out = np.empty(p_max + 1, dtype=np.complex128)
    h0 = complex(hankel1(0, z))
    out[0] = h0
    if p_max == 0:
        return out
    h1 = complex(hankel1(1, z))

    if z.imag == 0.0 and z.real > 0.0:
        # Real z > 0: J_n * rscale^n via scipy + Y_n via scaled upward recurrence
        x = z.real
        y = np.empty(p_max + 1, dtype=np.float64)
        y[0] = h0.imag
        y[1] = rscale * h1.imag
        c = 2.0 * rscale / x
        rs2 = rscale * rscale
        for n in range(1, p_max):
            y[n + 1] = (n * c) * y[n] - rs2 * y[n - 1]
        ns = np.arange(p_max + 1, dtype=np.float64)
        jvals = np.asarray(jv(ns, x), dtype=np.float64) * (rscale**ns)
        out = jvals + 1j * y
        return out

    # Complex z (Im(z) > 0): scaled upward recurrence
    out[1] = rscale * h1
    c = (2.0 * rscale) / z
    rs2 = rscale * rscale
    for n in range(1, p_max):
        out[n + 1] = (n * c) * out[n] - rs2 * out[n - 1]
    return out


def _scaled_bessel_seq(p_max: int, z: complex, rscale: float) -> np.ndarray:
    """Compute ``j[n] = J_n(z) / rscale^n`` for ``n = 0..p_max`` safely."""
    if abs(z) == 0.0:
        out = np.zeros(p_max + 1, dtype=np.complex128)
        out[0] = 1.0
        return out
    if rscale == 1.0:
        return np.asarray(
            jv(np.arange(p_max + 1, dtype=np.float64), z), dtype=np.complex128
        )

    # Miller backward recurrence directly in scaled variable
    n0 = max(p_max, math.ceil(abs(z)))
    delta = max(34, math.ceil(12.5 * ((n0 + 1.0) ** (1.0 / 3.0)) + 26.0))
    m_start = n0 + delta
    if m_start & 1:
        m_start += 1
    w = np.zeros(m_start + 2, dtype=np.complex128)
    w[m_start] = 1.0
    c = (2.0 * rscale) / z
    rs2 = rscale * rscale
    for n in range(m_start, 0, -1):
        val = (n * c) * w[n] - rs2 * w[n + 1]
        w[n - 1] = val
        if abs(val) > 1e100:
            w[n - 1 : m_start + 1] *= 1e-100
    if z.imag == 0.0 and z.real > 0.0:
        ks = np.arange(2, m_start + 1, 2)
        norm = w[0].real + 2.0 * np.sum((rscale**ks) * w[ks].real)
        return (w[: p_max + 1].real / norm).astype(np.complex128)
    ks = np.arange(1, m_start + 1)
    norm = w[0] + 2.0 * np.sum(((-1j * rscale) ** ks) * w[1 : m_start + 1])
    return w[: p_max + 1] * (np.exp(-1j * z) / norm)


# ---------------------------------------------------------------------------
# 4. Configuration, Result, and Per-Level Precomputed Operators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WidebandHelmholtz2DConfig:
    """Configuration for :class:`WidebandHelmholtz2DFMM`.

    Parameters
    ----------
    k:
        Helmholtz wavenumber (real positive or complex with
        ``Im(k) >= 0`` and ``|k| > 0``).
    tol:
        Target relative accuracy tolerance (e.g. ``1e-6``, ``1e-9``,
        ``1e-12``).
    ncrit:
        Maximum number of sources or targets per adaptive leaf box. If
        ``None``, selected automatically from problem size and tolerance.
    max_level:
        Maximum adaptive quadtree refinement depth.
    normalization:
        Kernel normalization: ``"green"`` for
        :math:`\\frac{i}{4} H_0^{(1)}(k r)` (matching Volumential PDEs and
        ``FMM2D``) or ``"hankel"`` for raw :math:`H_0^{(1)}(k r)`.
    crossover_kh:
        Optional manual override for the box-electrical-size threshold
        :math:`k h` above which Rokhlin diagonal translation is used. When
        ``None``, an FP64-safe crossover is chosen automatically per level.
    use_native_c:
        If ``True``, execute all tree, near-field, and far-field stages
        via the compiled C99+OpenMP backend (falling back to pure NumPy if
        no compiler is available). If ``False``, force the pure-NumPy path.
    num_threads:
        Optional OpenMP thread count override. ``None`` uses the runtime
        default (``OMP_NUM_THREADS``).
    points_layout:
        Coordinate array layout selector: ``"auto"``, ``"2xN"``, or
        ``"Nx2"``.
    """

    k: complex = 1.0
    tol: float = 1e-6
    ncrit: int | None = None
    max_level: int = 24
    normalization: Helmholtz2DNormalization = "green"
    crossover_kh: float | None = None
    use_native_c: bool = True
    num_threads: int | None = None
    points_layout: PointsLayout2D = "auto"

    def __post_init__(self) -> None:
        """Validate configuration parameters."""
        kc = complex(self.k)
        if not (math.isfinite(kc.real) and math.isfinite(kc.imag)):
            raise ValueError(f"k must be finite, got {self.k!r}")
        if abs(kc) == 0.0:
            raise ValueError("k must be nonzero for Helmholtz2D")
        if kc.imag < -1e-15:
            raise ValueError(
                f"Im(k) must be non-negative for outgoing Hankel kernel, got {kc!r}"
            )
        if kc.real < -1e-15:
            raise ValueError(f"Re(k) must be non-negative, got {kc!r}")
        if not (0.0 < self.tol < 1.0):
            raise ValueError(f"tol must be in (0, 1), got {self.tol!r}")
        if self.ncrit is not None and self.ncrit < 1:
            raise ValueError(f"ncrit must be >= 1, got {self.ncrit!r}")
        if self.max_level < 1 or self.max_level > 28:
            raise ValueError(f"max_level must be in [1, 28], got {self.max_level!r}")
        if self.normalization not in ("green", "hankel"):
            raise ValueError(f"unknown normalization={self.normalization!r}")
        if self.points_layout not in ("auto", "2xN", "Nx2"):
            raise ValueError(f"unknown points_layout={self.points_layout!r}")
        if self.num_threads is not None and self.num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {self.num_threads!r}")


@dataclass
class WidebandHelmholtz2DResult:
    """Output container returned by :meth:`WidebandHelmholtz2DFMM.evaluate`.

    Parameters
    ----------
    potential:
        Complex potential evaluated at all target locations, shape
        ``(n_targets,)``.
    grad:
        Complex gradient ``(du/dx, du/dy)`` of shape ``(2, n_targets)``
        when ``pg == 2``, or ``None`` when ``pg == 1``.
    timings:
        Wall-clock timing breakdown in seconds (``tree_s``, ``setup_s``,
        ``near_s``, ``far_s``, ``total_s``, and sub-stage timings).
    stats:
        Diagnostic metadata including box counts, level orders, signature
        grid sizes, crossover level, backend, and peak far-field bytes.
    """

    potential: np.ndarray
    grad: np.ndarray | None
    timings: dict[str, float]
    stats: dict[str, Any]


@dataclass
class _LevelOps:
    """Precomputed translation operators for a single quadtree level."""

    level: int
    h: float
    p: int
    rscale: float
    is_high: bool
    L_rokhlin: int
    P_sig: int
    # Low-frequency 40 canonical M2L matrices: (40, 2p+1, 2p+1) + transposed SIMD
    m2l_low_r: np.ndarray | None = None
    m2l_low_i: np.ndarray | None = None
    m2l_low_t_r: np.ndarray | None = None
    m2l_low_t_i: np.ndarray | None = None
    # High-frequency 7 canonical D4-orbit Rokhlin diagonal tables: (7, P_sig)
    T_high_r: np.ndarray | None = None
    T_high_i: np.ndarray | None = None
    # Mirrored 14-row quadrant layout (14, 4, P_sig // 4) for branchless SIMD D4 M2L
    T14_r: np.ndarray | None = None
    T14_i: np.ndarray | None = None
    # Precomputed Bessel <-> Fourier spectrum pack/unpack tables (read-only)
    pack_bins: np.ndarray | None = None
    pack_sc_r: np.ndarray | None = None
    pack_sc_i: np.ndarray | None = None
    unpack_bins: np.ndarray | None = None
    unpack_sc_r: np.ndarray | None = None
    unpack_sc_i: np.ndarray | None = None
    m2m_pack_bins: np.ndarray | None = None
    m2m_pack_sc_r: np.ndarray | None = None
    m2m_pack_sc_i: np.ndarray | None = None
    l2l_unpack_bins: np.ndarray | None = None
    l2l_unpack_sc_r: np.ndarray | None = None
    l2l_unpack_sc_i: np.ndarray | None = None
    # Precomputed read-only chunk plans for zero-overhead auto_checking_once
    m2l_d4_chunks: tuple[Any, ...] = ()
    m2m_hi_chunks: tuple[Any, ...] = ()
    l2l_hi_chunks: tuple[Any, ...] = ()
    # Upward/downward shift operators from child level ell+1 to parent level ell:
    # Low-to-low: (4, 2p_p+1, 2p_c+1) and transposed for unit-stride output SIMD
    m2m_low_r: np.ndarray | None = None
    m2m_low_i: np.ndarray | None = None
    m2m_low_t_r: np.ndarray | None = None
    m2m_low_t_i: np.ndarray | None = None
    l2l_low_r: np.ndarray | None = None
    l2l_low_i: np.ndarray | None = None
    l2l_low_t_r: np.ndarray | None = None
    l2l_low_t_i: np.ndarray | None = None
    # High-freq parent shifts: exp(-/+ i k d_q . s(theta)) of shape (4, P_sig)
    shift_up_r: np.ndarray | None = None
    shift_up_i: np.ndarray | None = None
    shift_dn_r: np.ndarray | None = None
    shift_dn_i: np.ndarray | None = None


def _normalize_points_2d(
    pts: np.ndarray,
    layout: PointsLayout2D,
    name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a 2D point cloud into contiguous FP64 ``(x, y)`` arrays."""
    coords, _ = normalize_points(pts, dim=2, layout=layout, name=name)
    return (
        np.ascontiguousarray(coords[0], dtype=np.float64),
        np.ascontiguousarray(coords[1], dtype=np.float64),
    )


def _normalize_dipoles_2d(
    n_src: int,
    dipstr: np.ndarray | None,
    dipvec: np.ndarray | None,
    dipoles: np.ndarray | None,
    layout: PointsLayout2D,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Normalize dipole inputs into contiguous ``(px_r, px_i, py_r, py_i)``."""
    if dipoles is not None and (dipstr is not None or dipvec is not None):
        raise ValueError(
            "Specify either 'dipoles' or ('dipstr', 'dipvec'), not both."
        )
    if dipoles is not None:
        arr = np.asarray(dipoles, dtype=np.complex128)
        if arr.ndim != 2:
            raise ValueError(f"dipoles must be a 2D array, got shape {arr.shape}")
        if layout == "2xN" or (
            layout == "auto" and arr.shape[0] == 2 and arr.shape[1] == n_src
        ):
            px, py = arr[0], arr[1]
        elif layout == "Nx2" or (
            layout == "auto" and arr.shape[1] == 2 and arr.shape[0] == n_src
        ):
            px, py = arr[:, 0], arr[:, 1]
        else:
            raise ValueError(
                f"dipoles shape {arr.shape} incompatible with n_src={n_src}"
            )
        return (
            np.ascontiguousarray(px.real, dtype=np.float64),
            np.ascontiguousarray(px.imag, dtype=np.float64),
            np.ascontiguousarray(py.real, dtype=np.float64),
            np.ascontiguousarray(py.imag, dtype=np.float64),
        )
    if dipstr is None and dipvec is None:
        return None
    if dipstr is None or dipvec is None:
        raise ValueError("Both 'dipstr' and 'dipvec' must be provided together.")
    ds = np.asarray(dipstr, dtype=np.complex128).ravel()
    if ds.shape[0] != n_src:
        raise ValueError(f"dipstr length {ds.shape[0]} != n_src={n_src}")
    vx, vy = _normalize_points_2d(dipvec, layout, "dipvec")
    if vx.shape[0] != n_src:
        raise ValueError(f"dipvec length {vx.shape[0]} != n_src={n_src}")
    px = ds * vx
    py = ds * vy
    return (
        np.ascontiguousarray(px.real, dtype=np.float64),
        np.ascontiguousarray(px.imag, dtype=np.float64),
        np.ascontiguousarray(py.real, dtype=np.float64),
        np.ascontiguousarray(py.imag, dtype=np.float64),
    )


def _auto_ncrit(n_total: int, tol: float, kd: float) -> int:
    """Choose a balanced leaf capacity ``ncrit`` for 2D wideband Helmholtz FMM."""
    if n_total <= 256:
        return max(16, n_total)
    # Tighter tolerances increase expansion order p, favouring larger leaves
    digits = max(3.0, -math.log10(max(tol, 1e-15)))
    base = round(24.0 + 4.5 * digits)
    if kd > 500.0:
        base = max(base, 64)
    return max(32, min(base, 128))


# ---------------------------------------------------------------------------
# 5. Pure-NumPy Fallback Tree & List Builder
# ---------------------------------------------------------------------------


def _build_tree_and_lists_numpy(
    sx: np.ndarray,
    sy: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    same_src_tgt: bool,
    root_cx: float,
    root_cy: float,
    root_side: float,
    ncrit: int,
    max_level: int,
) -> dict[str, Any]:
    """Pure-NumPy fallback builder for the adaptive quadtree and Lists 1--4."""
    src = np.vstack((sx, sy))
    tgt = None if same_src_tgt else np.vstack((tx, ty))
    tree = build_adaptive_tree_numpy(
        2,
        src,
        tgt,
        np.array([root_cx, root_cy], dtype=np.float64),
        float(root_side),
        int(ncrit),
        int(max_level),
    )
    return adaptive_tree_to_pair_dict(tree, key_style="wh2d")


# ---------------------------------------------------------------------------
# 6. WidebandHelmholtz2DFMM Solver Class
# ---------------------------------------------------------------------------


class WidebandHelmholtz2DFMM:
    """Compiled C99+OpenMP wideband 2D Helmholtz FMM evaluator.

    Constructs the adaptive 2D quadtree, exact interaction lists (Lists 1--4),
    and per-level low-frequency Graf and high-frequency Rokhlin diagonal
    translation operators once at initialization so repeated calls to
    :meth:`evaluate` with different charge or dipole vectors reuse the entire
    precomputation.

    Parameters
    ----------
    sources:
        2D source coordinates of shape ``(2, n_src)`` or ``(n_src, 2)``.
    targets:
        Optional 2D target coordinates of shape ``(2, n_tgt)`` or
        ``(n_tgt, 2)``. When ``None``, potentials are evaluated at
        ``sources`` with self-interactions excluded.
    config:
        Solver configuration (:class:`WidebandHelmholtz2DConfig`).
    """

    def __init__(
        self,
        sources: np.ndarray,
        targets: np.ndarray | None = None,
        config: WidebandHelmholtz2DConfig | None = None,
    ) -> None:
        self._config = config if config is not None else WidebandHelmholtz2DConfig()
        self._eval_lock = threading.Lock()
        self._k = complex(self._config.k)
        self._alpha = (
            (0.25j) if self._config.normalization == "green" else (1.0 + 0.0j)
        )
        self._num_threads = (
            int(self._config.num_threads)
            if self._config.num_threads is not None
            else 0
        )

        sx, sy = _normalize_points_2d(sources, self._config.points_layout, "sources")
        self._n_src = int(sx.shape[0])
        if targets is None:
            self._same_src_tgt = True
            tx, ty = sx, sy
            self._n_tgt = self._n_src
        else:
            self._same_src_tgt = False
            tx, ty = _normalize_points_2d(
                targets, self._config.points_layout, "targets"
            )
            self._n_tgt = int(tx.shape[0])

        self._lib = _load_c_lib() if self._config.use_native_c else None
        self._backend = "c99_openmp" if self._lib is not None else "numpy"

        # Bounding square
        if self._n_src == 0 and self._n_tgt == 0:
            root_cx, root_cy, root_side = 0.0, 0.0, 1.0
        else:
            all_x = sx if self._same_src_tgt else np.concatenate([sx, tx])
            all_y = sy if self._same_src_tgt else np.concatenate([sy, ty])
            xmin, xmax = float(np.min(all_x)), float(np.max(all_x))
            ymin, ymax = float(np.min(all_y)), float(np.max(all_y))
            span = max(xmax - xmin, ymax - ymin)
            if span == 0.0:
                span = 1.0
            root_side = span * (1.0 + 1e-12)
            root_cx = 0.5 * (xmin + xmax)
            root_cy = 0.5 * (ymin + ymax)

        self._root_side = root_side
        kd = abs(self._k) * root_side
        self._ncrit = (
            int(self._config.ncrit)
            if self._config.ncrit is not None
            else _auto_ncrit(max(self._n_src, self._n_tgt), self._config.tol, kd)
        )

        # Stage 1: Build adaptive quadtree + Lists 1..4
        t0 = time.perf_counter()
        self._build_tree(sx, sy, tx, ty, root_cx, root_cy, root_side)
        self._tree_s = time.perf_counter() - t0

        # Stage 2: Build per-level low-freq Graf & high-freq Rokhlin operators
        t1 = time.perf_counter()
        self._build_level_operators()
        self._setup_s = time.perf_counter() - t1
        self._bound_ws: dict[str, Any] | None = None
        self._bound_ws_built: bool = False

    @property
    def config(self) -> WidebandHelmholtz2DConfig:
        """Return the active :class:`WidebandHelmholtz2DConfig`."""
        return self._config

    @property
    def backend(self) -> str:
        """Return the active execution backend (``'c99_openmp'`` or ``'numpy'``)."""
        return self._backend

    def _build_tree(
        self,
        sx: np.ndarray,
        sy: np.ndarray,
        tx: np.ndarray,
        ty: np.ndarray,
        root_cx: float,
        root_cy: float,
        root_side: float,
    ) -> None:
        """Build the adaptive quadtree, reorder points, and assemble Lists 1--4."""
        if self._lib is not None and (self._n_src > 0 or self._n_tgt > 0):
            lib = self._lib
            src_perm = np.empty(max(1, self._n_src), dtype=np.int32)
            tgt_perm = np.empty(max(1, self._n_tgt), dtype=np.int32)
            n_boxes_arr = np.zeros(1, dtype=np.int32)
            max_lvl_arr = np.zeros(1, dtype=np.int32)
            lvl_start = np.zeros(self._config.max_level + 2, dtype=np.int32)
            lvl_end = np.zeros(self._config.max_level + 2, dtype=np.int32)
            boxes_handle_arr = np.zeros(1, dtype=np.int64)

            rc = lib.build_quadtree_2d_c(
                self._n_src,
                sx,
                sy,
                self._n_tgt,
                tx,
                ty,
                1 if self._same_src_tgt else 0,
                root_cx,
                root_cy,
                root_side,
                self._ncrit,
                self._config.max_level,
                src_perm,
                tgt_perm,
                n_boxes_arr,
                max_lvl_arr,
                lvl_start,
                lvl_end,
                boxes_handle_arr,
            )
            if rc != 0:
                raise MemoryError("AOT quadtree allocation failed")
            boxes_handle = int(boxes_handle_arr[0])
            try:
                n_boxes = int(n_boxes_arr[0])
                max_lvl = int(max_lvl_arr[0])
                level = np.empty(n_boxes, dtype=np.int32)
                ix = np.empty(n_boxes, dtype=np.int32)
                iy = np.empty(n_boxes, dtype=np.int32)
                parent = np.empty(n_boxes, dtype=np.int32)
                children = np.empty((n_boxes, 4), dtype=np.int32)
                src_start = np.empty(n_boxes, dtype=np.int32)
                src_end = np.empty(n_boxes, dtype=np.int32)
                tgt_start = np.empty(n_boxes, dtype=np.int32)
                tgt_end = np.empty(n_boxes, dtype=np.int32)
                is_leaf = np.empty(n_boxes, dtype=np.int32)
                cx = np.empty(n_boxes, dtype=np.float64)
                cy = np.empty(n_boxes, dtype=np.float64)
                side = np.empty(n_boxes, dtype=np.float64)

                lib.export_boxes_2d_c(
                    boxes_handle,
                    n_boxes,
                    level,
                    ix,
                    iy,
                    parent,
                    children,
                    src_start,
                    src_end,
                    tgt_start,
                    tgt_end,
                    is_leaf,
                    cx,
                    cy,
                    side,
                )

                lists_handle_arr = np.zeros(1, dtype=np.int64)
                rc_l = lib.build_lists_2d_c(boxes_handle, n_boxes, lists_handle_arr)
                lists_handle = int(lists_handle_arr[0])
                if rc_l != 0 or lists_handle == 0:
                    raise MemoryError("AOT interaction-list allocation failed")
                try:
                    n1_arr = np.zeros(1, dtype=np.int32)
                    n2_arr = np.zeros(1, dtype=np.int32)
                    n3_arr = np.zeros(1, dtype=np.int32)
                    n4_arr = np.zeros(1, dtype=np.int32)
                    lib.get_list_counts_2d_c(
                        lists_handle, n1_arr, n2_arr, n3_arr, n4_arr
                    )
                    n1_v = int(n1_arr[0])
                    n2_v = int(n2_arr[0])
                    n3_v = int(n3_arr[0])
                    n4_v = int(n4_arr[0])
                    l1_t = np.empty(max(1, n1_v), dtype=np.int32)
                    l1_s = np.empty(max(1, n1_v), dtype=np.int32)
                    l2_t = np.empty(max(1, n2_v), dtype=np.int32)
                    l2_s = np.empty(max(1, n2_v), dtype=np.int32)
                    l3_t = np.empty(max(1, n3_v), dtype=np.int32)
                    l3_s = np.empty(max(1, n3_v), dtype=np.int32)
                    l4_t = np.empty(max(1, n4_v), dtype=np.int32)
                    l4_s = np.empty(max(1, n4_v), dtype=np.int32)
                    lib.export_lists_2d_c(
                        lists_handle,
                        l1_t,
                        l1_s,
                        l2_t,
                        l2_s,
                        l3_t,
                        l3_s,
                        l4_t,
                        l4_s,
                    )
                    l1_t, l1_s = l1_t[:n1_v], l1_s[:n1_v]
                    l2_t, l2_s = l2_t[:n2_v], l2_s[:n2_v]
                    l3_t, l3_s = l3_t[:n3_v], l3_s[:n3_v]
                    l4_t, l4_s = l4_t[:n4_v], l4_s[:n4_v]
                finally:
                    lib.free_lists_2d_c(lists_handle)
            finally:
                lib.free_boxes_2d_c(boxes_handle)

            src_perm = src_perm[: self._n_src]
            tgt_perm = tgt_perm[: self._n_tgt]
            lvl_start = lvl_start[: max_lvl + 1]
            lvl_end = lvl_end[: max_lvl + 1]
        else:
            td = _build_tree_and_lists_numpy(
                sx,
                sy,
                tx,
                ty,
                self._same_src_tgt,
                root_cx,
                root_cy,
                root_side,
                self._ncrit,
                self._config.max_level,
            )
            n_boxes = td["n_boxes"]
            max_lvl = td["max_level"]
            lvl_start = td["lvl_start"]
            lvl_end = td["lvl_end"]
            level = td["level"]
            ix = td["ix"]
            iy = td["iy"]
            parent = td["parent"]
            children = td["children"]
            src_start = td["src_start"]
            src_end = td["src_end"]
            tgt_start = td["tgt_start"]
            tgt_end = td["tgt_end"]
            is_leaf = td["is_leaf"]
            cx = td["cx"]
            cy = td["cy"]
            side = td["side"]
            src_perm = td["src_perm"]
            tgt_perm = td["tgt_perm"]
            l1_t, l1_s = td["l1_t"], td["l1_s"]
            l2_t, l2_s = td["l2_t"], td["l2_s"]
            l3_t, l3_s = td["l3_t"], td["l3_s"]
            l4_t, l4_s = td["l4_t"], td["l4_s"]

        self._n_boxes = n_boxes
        self._max_level = max_lvl
        self._lvl_start = lvl_start
        self._lvl_end = lvl_end
        self._level = level
        self._ix = ix
        self._iy = iy
        self._parent = parent
        self._children = children
        self._src_start = src_start
        self._src_end = src_end
        self._tgt_start = tgt_start
        self._tgt_end = tgt_end
        self._is_leaf = is_leaf
        self._cx = cx
        self._cy = cy
        self._side = side
        self._src_perm = src_perm
        self._tgt_perm = tgt_perm
        self._n_leaves = int(np.sum(is_leaf))

        # Reorder coordinates into contiguous per-box slices
        self._sx_ord = np.ascontiguousarray(sx[src_perm], dtype=np.float64)
        self._sy_ord = np.ascontiguousarray(sy[src_perm], dtype=np.float64)
        if self._same_src_tgt:
            self._tx_ord = self._sx_ord
            self._ty_ord = self._sy_ord
        else:
            self._tx_ord = np.ascontiguousarray(tx[tgt_perm], dtype=np.float64)
            self._ty_ord = np.ascontiguousarray(ty[tgt_perm], dtype=np.float64)

        # Build target-leaf CSR for List 1 (P2P)
        tgt_leaves = np.flatnonzero((is_leaf == 1) & (tgt_end > tgt_start)).astype(
            np.int32
        )
        self._tgt_leaf_ids = np.ascontiguousarray(tgt_leaves, dtype=np.int32)
        if l1_t.size > 0 and tgt_leaves.size > 0:
            box_to_li = np.full(n_boxes, -1, dtype=np.int32)
            box_to_li[tgt_leaves] = np.arange(tgt_leaves.size, dtype=np.int32)
            li_idx = box_to_li[l1_t]
            order = np.argsort(li_idx, kind="stable")
            li_sorted = li_idx[order]
            self._l1_src_boxes = np.ascontiguousarray(l1_s[order], dtype=np.int32)
            cnts = np.bincount(li_sorted, minlength=tgt_leaves.size)
            self._l1_ptr = np.ascontiguousarray(
                np.concatenate(([0], np.cumsum(cnts, dtype=np.int32))),
                dtype=np.int32,
            )
        else:
            self._l1_src_boxes = np.empty(0, dtype=np.int32)
            self._l1_ptr = np.zeros(tgt_leaves.size + 1, dtype=np.int32)

        # Build per-level List-2 CSR (with canonical 0..39 offset IDs)
        self._l2_by_level: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        if l2_t.size > 0:
            l2_lvls = level[l2_t]
            dx_all = ix[l2_t] - ix[l2_s]
            dy_all = iy[l2_t] - iy[l2_s]
            # Vectorized canonical offset ID: raw = (dy+3)*7 + (dx+3)
            raw = (dy_all + 3) * 7 + (dx_all + 3)
            skip = np.where(
                raw > 32, 9, np.where(raw > 25, 6, np.where(raw > 18, 3, 0))
            )
            off_all = (raw - skip).astype(np.int32)

            for ell in range(2, max_lvl + 1):
                mask = l2_lvls == ell
                n_lvl = int(lvl_end[ell] - lvl_start[ell])
                if not np.any(mask):
                    self._l2_by_level[ell] = (
                        np.zeros(n_lvl + 1, dtype=np.int32),
                        np.empty(0, dtype=np.int32),
                        np.empty(0, dtype=np.int32),
                    )
                    continue
                b0 = int(lvl_start[ell])
                tl = l2_t[mask] - b0
                sl = l2_s[mask] - b0
                oids = off_all[mask]
                order = np.argsort(tl, kind="stable")
                tl_s = tl[order]
                cnts = np.bincount(tl_s, minlength=n_lvl)
                ptr = np.ascontiguousarray(
                    np.concatenate(([0], np.cumsum(cnts, dtype=np.int32))),
                    dtype=np.int32,
                )
                self._l2_by_level[ell] = (
                    ptr,
                    np.ascontiguousarray(sl[order], dtype=np.int32),
                    np.ascontiguousarray(oids[order], dtype=np.int32),
                )

        # Per-source-level grouped List-3 CSR (M2P: finer src -> coarser leaf)
        self._l3_by_src_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if l3_s.size > 0:
            l3_src_lvls = level[l3_s]
            for ell in range(2, max_lvl + 1):
                mask = l3_src_lvls == ell
                if not np.any(mask):
                    continue
                b0 = int(lvl_start[ell])
                tb = l3_t[mask]
                sl = l3_s[mask] - b0
                # Group by unique tgt_leaf box so OpenMP has zero race conditions
                uniq_tb, inv = np.unique(tb, return_inverse=True)
                order = np.argsort(inv, kind="stable")
                cnts = np.bincount(inv[order], minlength=uniq_tb.size)
                ptr = np.ascontiguousarray(
                    np.concatenate(([0], np.cumsum(cnts, dtype=np.int32))),
                    dtype=np.int32,
                )
                self._l3_by_src_level[ell] = (
                    np.ascontiguousarray(tgt_start[uniq_tb], dtype=np.int32),
                    np.ascontiguousarray(tgt_end[uniq_tb], dtype=np.int32),
                    ptr,
                    np.ascontiguousarray(sl[order], dtype=np.int32),
                )

        # Per-target-level grouped List-4 CSR (P2L: coarser leaf -> finer tgt)
        self._l4_by_tgt_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        if l4_t.size > 0:
            l4_tgt_lvls = level[l4_t]
            for ell in range(2, max_lvl + 1):
                mask = l4_tgt_lvls == ell
                if not np.any(mask):
                    continue
                b0 = int(lvl_start[ell])
                tl = l4_t[mask] - b0
                sb = l4_s[mask]
                uniq_tl, inv = np.unique(tl, return_inverse=True)
                order = np.argsort(inv, kind="stable")
                cnts = np.bincount(inv[order], minlength=uniq_tl.size)
                ptr = np.ascontiguousarray(
                    np.concatenate(([0], np.cumsum(cnts, dtype=np.int32))),
                    dtype=np.int32,
                )
                sb_ord = sb[order]
                self._l4_by_tgt_level[ell] = (
                    np.ascontiguousarray(uniq_tl, dtype=np.int32),
                    ptr,
                    np.ascontiguousarray(src_start[sb_ord], dtype=np.int32),
                    np.ascontiguousarray(src_end[sb_ord], dtype=np.int32),
                )

        # Per-level parent/child local index tables & leaf lists
        self._level_leaves_src: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._level_leaves_tgt: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._parent_children_loc: dict[int, np.ndarray] = {}
        self._child_parent_loc: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._level_has_src: dict[int, np.ndarray] = {}

        for ell in range(2, max_lvl + 1):
            b0, b1 = int(lvl_start[ell]), int(lvl_end[ell])
            boxes_ell = np.arange(b0, b1, dtype=np.int32)
            self._level_has_src[ell] = np.ascontiguousarray(
                (src_end[boxes_ell] > src_start[boxes_ell]).astype(np.int32),
                dtype=np.int32,
            )
            ls_mask = (is_leaf[boxes_ell] == 1) & (
                src_end[boxes_ell] > src_start[boxes_ell]
            )
            ls_loc = np.flatnonzero(ls_mask).astype(np.int32)
            ls_glb = boxes_ell[ls_loc]
            self._level_leaves_src[ell] = (
                np.ascontiguousarray(ls_loc, dtype=np.int32),
                np.ascontiguousarray(src_start[ls_glb], dtype=np.int32),
                np.ascontiguousarray(src_end[ls_glb], dtype=np.int32),
                np.ascontiguousarray(cx[ls_glb], dtype=np.float64),
                np.ascontiguousarray(cy[ls_glb], dtype=np.float64),
            )
            lt_mask = (is_leaf[boxes_ell] == 1) & (
                tgt_end[boxes_ell] > tgt_start[boxes_ell]
            )
            lt_loc = np.flatnonzero(lt_mask).astype(np.int32)
            lt_glb = boxes_ell[lt_loc]
            self._level_leaves_tgt[ell] = (
                np.ascontiguousarray(lt_loc, dtype=np.int32),
                np.ascontiguousarray(tgt_start[lt_glb], dtype=np.int32),
                np.ascontiguousarray(tgt_end[lt_glb], dtype=np.int32),
                np.ascontiguousarray(cx[lt_glb], dtype=np.float64),
                np.ascontiguousarray(cy[lt_glb], dtype=np.float64),
            )

        for ell in range(2, max_lvl):
            p0, p1 = int(lvl_start[ell]), int(lvl_end[ell])
            c0, c1 = int(lvl_start[ell + 1]), int(lvl_end[ell + 1])
            ch = children[p0:p1].copy()
            ch_loc = np.where(ch >= 0, ch - c0, -1).astype(np.int32)
            self._parent_children_loc[ell] = np.ascontiguousarray(
                ch_loc, dtype=np.int32
            )

            c_boxes = np.arange(c0, c1, dtype=np.int32)
            par_loc = np.ascontiguousarray(
                (parent[c_boxes] - p0).astype(np.int32), dtype=np.int32
            )
            # Determine child quadrant from (ix % 2) | ((iy % 2) << 1)
            quad = np.ascontiguousarray(
                ((ix[c_boxes] & 1) | ((iy[c_boxes] & 1) << 1)).astype(np.int32),
                dtype=np.int32,
            )
            self._child_parent_loc[ell + 1] = (par_loc, quad)

        # Build read-only Loopty CSR/index tables for zero-overhead checking
        self._l2_d4_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for ell, (ptr, sl, oids) in self._l2_by_level.items():
            ptr64 = np.ascontiguousarray(ptr, dtype=np.int64)
            trow = np.ascontiguousarray(
                (2 * _L2_OFF_BASE[oids] + _L2_OFF_FLIP[oids]).astype(np.int32),
                dtype=np.int32,
            )
            rotq = np.ascontiguousarray(
                _L2_OFF_ROTQ[oids].astype(np.int32), dtype=np.int32
            )
            _make_readonly(ptr, sl, oids, ptr64, trow, rotq)
            self._l2_d4_by_level[ell] = (ptr64, sl, trow, rotq)

        self._m2m_csr_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        self._l2l_active_by_level: dict[
            int, tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}
        for ell in range(2, max_lvl):
            ch_loc = self._parent_children_loc[ell]
            valid_mask = ch_loc >= 0
            p_rows, q_cols = np.nonzero(valid_mask)
            cnts = np.sum(valid_mask, axis=1, dtype=np.int64)
            pc_ptr = np.ascontiguousarray(
                np.concatenate(([0], np.cumsum(cnts, dtype=np.int64))),
                dtype=np.int64,
            )
            pc_child = np.ascontiguousarray(
                ch_loc[p_rows, q_cols], dtype=np.int32
            )
            pc_quad = np.ascontiguousarray(q_cols, dtype=np.int32)
            _make_readonly(pc_ptr, pc_child, pc_quad)
            self._m2m_csr_by_level[ell] = (pc_ptr, pc_child, pc_quad)

            par_loc, quad = self._child_parent_loc[ell + 1]
            act = np.flatnonzero(par_loc >= 0).astype(np.int32)
            act_par = np.ascontiguousarray(par_loc[act], dtype=np.int32)
            act_quad = np.ascontiguousarray(quad[act], dtype=np.int32)
            _make_readonly(act, act_par, act_quad)
            self._l2l_active_by_level[ell + 1] = (act, act_par, act_quad)

    def _build_level_operators(self) -> None:
        """Precompute low-frequency Graf and high-frequency Rokhlin tables."""
        self._level_ops: dict[int, _LevelOps] = {}
        if self._max_level < 2:
            return

        k = self._k
        tol = self._config.tol
        kabs = abs(k)

        # First pass: select (p, rscale, is_high, l_rok, p_sig) per level
        for ell in range(2, self._max_level + 1):
            h = self._root_side / float(1 << ell)
            p = _select_multipole_order(k, h, tol)
            is_high, l_rok, p_sig = _select_rokhlin_params(
                k, h, tol, p, self._config.crossover_kh
            )
            rscale = 1.0 if is_high else min(1.0, 0.5 * kabs * h)
            if rscale <= 0.0:
                rscale = 1.0
            self._level_ops[ell] = _LevelOps(
                level=ell,
                h=h,
                p=p,
                rscale=rscale,
                is_high=is_high,
                L_rokhlin=l_rok,
                P_sig=p_sig,
            )

        # Build M2L operators at each level ell >= 2
        for ell in range(2, self._max_level + 1):
            op = self._level_ops[ell]
            h = op.h
            p = op.p
            if op.is_high:
                # 7 canonical D4-orbit Rokhlin diagonal tables of length p_sig
                # (5.71x smaller & faster than 40 explicit offsets; build only
                # orbits active in this level's List 2).
                l_rok = op.L_rokhlin
                p_sig = op.P_sig
                op.pack_bins, op.pack_sc_r, op.pack_sc_i = _rokhlin_mode_tables(
                    p, p_sig, 1.0, inverse_scale=False
                )
                (
                    op.unpack_bins,
                    op.unpack_sc_r,
                    op.unpack_sc_i,
                ) = _rokhlin_mode_tables(
                    p, p_sig, 1.0, inverse_scale=True
                )
                l2_entry = self._l2_by_level.get(ell)
                if l2_entry is None or l2_entry[2].size == 0:
                    continue
                active_orbit = np.zeros(7, dtype=np.int32)
                active_orbit[_L2_OFF_BASE[l2_entry[2]]] = 1

                if self._lib is not None:
                    t7_r = np.zeros((7, p_sig), dtype=np.float64)
                    t7_i = np.zeros((7, p_sig), dtype=np.float64)
                    rc = self._lib.build_rokhlin_tables_7_c(
                        l_rok,
                        p_sig,
                        h,
                        k.real,
                        k.imag,
                        active_orbit,
                        self._num_threads,
                        t7_r,
                        t7_i,
                    )
                    if rc != 0:
                        raise MemoryError("AOT Rokhlin table build failed")
                    op.T_high_r = t7_r
                    op.T_high_i = t7_i
                else:
                    t7 = np.zeros((7, p_sig), dtype=np.complex128)
                    qs = np.arange(-l_rok, l_rok + 1, dtype=np.int32)
                    iq = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)[
                        qs & 3
                    ]
                    q_bins = np.where(qs >= 0, qs, p_sig + qs)
                    signs = np.where((np.arange(1, l_rok + 1) & 1) == 1, -1.0, 1.0)
                    for o_id, (dx, dy) in enumerate(_CANONICAL_L2_BASE7):
                        if not active_orbit[o_id]:
                            continue
                        d_len = h * math.hypot(float(dx), float(dy))
                        h_pos = _scaled_hankel_seq(l_rok, k * d_len, 1.0)
                        h_full = np.empty(2 * l_rok + 1, dtype=np.complex128)
                        h_full[l_rok:] = h_pos
                        h_full[:l_rok] = (signs * h_pos[1:])[::-1]
                        phi0 = math.atan2(float(dy), float(dx))
                        t_hat = np.zeros(p_sig, dtype=np.complex128)
                        t_hat[q_bins] = iq * h_full * np.exp(-1j * qs * phi0)
                        t7[o_id] = np.fft.ifft(t_hat) * float(p_sig)
                    op.T_high_r = np.ascontiguousarray(t7.real, dtype=np.float64)
                    op.T_high_i = np.ascontiguousarray(t7.imag, dtype=np.float64)

                # Build mirrored 14-row quadrant layout (14, 4, P_sig // 4)
                q_sig = p_sig // 4
                rev_idx = (-np.arange(p_sig, dtype=np.int32)) % p_sig
                t14_r = np.empty((14, 4, q_sig), dtype=np.float64)
                t14_i = np.empty((14, 4, q_sig), dtype=np.float64)
                for o_id in range(7):
                    t14_r[2 * o_id] = op.T_high_r[o_id].reshape(4, q_sig)
                    t14_i[2 * o_id] = op.T_high_i[o_id].reshape(4, q_sig)
                    t14_r[2 * o_id + 1] = op.T_high_r[o_id, rev_idx].reshape(
                        4, q_sig
                    )
                    t14_i[2 * o_id + 1] = op.T_high_i[o_id, rev_idx].reshape(
                        4, q_sig
                    )
                op.T14_r = np.ascontiguousarray(t14_r, dtype=np.float64)
                op.T14_i = np.ascontiguousarray(t14_i, dtype=np.float64)

                # Precompute read-only D4 M2L chunk plan for auto_checking_once
                l2_ptr64, l2_sl_ro, l2_trow, l2_rotq = self._l2_d4_by_level[ell]
                n_lvl = int(self._lvl_end[ell] - self._lvl_start[ell])
                ch_b = max(1, min(n_lvl, _SIG_CHUNK_BYTES // max(16 * p_sig, 1)))
                d4_chunks: list[Any] = []
                if self._lib is not None:
                    for cb0 in range(0, n_lvl, ch_b):
                        cb1 = min(n_lvl, cb0 + ch_b)
                        e0 = int(l2_ptr64[cb0])
                        e1 = int(l2_ptr64[cb1])
                        if e0 >= e1:
                            continue
                        if cb0 == 0 and cb1 == n_lvl:
                            ptr_u, sl_u, tr_u, rq_u = (
                                l2_ptr64,
                                l2_sl_ro,
                                l2_trow,
                                l2_rotq,
                            )
                        else:
                            ptr_u = np.ascontiguousarray(
                                l2_ptr64[cb0 : cb1 + 1] - e0, dtype=np.int64
                            )
                            sl_u = np.ascontiguousarray(
                                l2_sl_ro[e0:e1], dtype=np.int32
                            )
                            tr_u = np.ascontiguousarray(
                                l2_trow[e0:e1], dtype=np.int32
                            )
                            rq_u = np.ascontiguousarray(
                                l2_rotq[e0:e1], dtype=np.int32
                            )
                            _make_readonly(ptr_u, sl_u, tr_u, rq_u)
                        dst_b = np.arange(cb0, cb1, dtype=np.int32)
                        _make_readonly(dst_b)
                        d4_chunks.append(
                            (
                                cb0,
                                cb1,
                                e1 - e0,
                                _rows(sl_u, offsets=ptr_u),
                                _rows(tr_u, offsets=ptr_u),
                                _rows(rq_u, offsets=ptr_u),
                                dst_b,
                            )
                        )
                op.m2l_d4_chunks = tuple(d4_chunks)
            else:
                # 40 canonical low-frequency Graf M2L matrices (40, 2p+1, 2p+1)
                nterms = 2 * p + 1
                rs = op.rscale
                ns = np.arange(-p, p + 1, dtype=np.int32)
                abs_n = np.abs(ns)
                diff = ns[None, :] - ns[:, None]
                extra_exp = abs_n[:, None] + abs_n[None, :] - np.abs(diff)
                rs_pows = rs ** np.arange(0, 2 * p + 1, dtype=np.float64)
                rs_mat = rs_pows[extra_exp]

                dist_cache_low: dict[int, np.ndarray] = {}
                m2l_mats = np.zeros((40, nterms, nterms), dtype=np.complex128)
                qs = np.arange(-2 * p, 2 * p + 1, dtype=np.int32)
                diff_idx = diff + 2 * p

                for oid in range(40):
                    dx = int(_CANONICAL_L2_OFFSETS[oid, 0])
                    dy = int(_CANONICAL_L2_OFFSETS[oid, 1])
                    r2_int = dx * dx + dy * dy
                    if r2_int not in dist_cache_low:
                        d_len = h * math.sqrt(float(r2_int))
                        w_pos = _scaled_hankel_seq(2 * p, k * d_len, rs)
                        w_full = np.empty(4 * p + 1, dtype=np.complex128)
                        w_full[2 * p :] = w_pos
                        signs = np.where(
                            (np.arange(1, 2 * p + 1) & 1) == 1, -1.0, 1.0
                        )
                        w_full[: 2 * p] = (signs * w_pos[1:])[::-1]
                        dist_cache_low[r2_int] = w_full
                    w_full = dist_cache_low[r2_int]
                    phi_d = math.atan2(float(dy), float(dx))
                    h_ang = w_full * np.exp(1j * qs * phi_d)
                    m2l_mats[oid] = rs_mat * h_ang[diff_idx]

                op.m2l_low_r = np.ascontiguousarray(m2l_mats.real, dtype=np.float64)
                op.m2l_low_i = np.ascontiguousarray(m2l_mats.imag, dtype=np.float64)
                op.m2l_low_t_r = np.ascontiguousarray(
                    m2l_mats.real.transpose(0, 2, 1), dtype=np.float64
                )
                op.m2l_low_t_i = np.ascontiguousarray(
                    m2l_mats.imag.transpose(0, 2, 1), dtype=np.float64
                )

        # Build M2M / L2L shift operators between parent ell and child ell+1
        for ell in range(2, self._max_level):
            op_p = self._level_ops[ell]
            op_c = self._level_ops[ell + 1]
            hp = op_p.h
            d_vecs = [
                (-0.25 * hp, -0.25 * hp),
                (+0.25 * hp, -0.25 * hp),
                (-0.25 * hp, +0.25 * hp),
                (+0.25 * hp, +0.25 * hp),
            ]
            if op_p.is_high:
                p_sig_p = op_p.P_sig
                (
                    op_p.m2m_pack_bins,
                    op_p.m2m_pack_sc_r,
                    op_p.m2m_pack_sc_i,
                ) = _rokhlin_mode_tables(
                    op_c.p, p_sig_p, op_c.rscale, inverse_scale=False
                )
                (
                    op_p.l2l_unpack_bins,
                    op_p.l2l_unpack_sc_r,
                    op_p.l2l_unpack_sc_i,
                ) = _rokhlin_mode_tables(
                    op_c.p, p_sig_p, op_c.rscale, inverse_scale=True
                )
                if self._lib is not None:
                    from volumential.fmm._wideband_2d_kernels import (
                        ROKHLIN_CHILD_SX,
                        ROKHLIN_CHILD_SY,
                        native_c_wideband_2d_kernel,
                    )

                    if self._num_threads > 0:
                        self._lib.set_omp_threads_2d_c(self._num_threads)
                    up_r = np.empty((4, p_sig_p), dtype=np.float64)
                    up_i = np.empty((4, p_sig_p), dtype=np.float64)
                    dn_r = np.empty((4, p_sig_p), dtype=np.float64)
                    dn_i = np.empty((4, p_sig_p), dtype=np.float64)
                    k_sh = native_c_wideband_2d_kernel(
                        "build_rokhlin_shifts",
                        "<f8",
                        parallel=(self._num_threads != 1 and p_sig_p >= 256),
                        is_real_k=(k.imag == 0.0),
                    )
                    k_sh(
                        sx_q=ROKHLIN_CHILD_SX,
                        sy_q=ROKHLIN_CHILD_SY,
                        hp=float(hp),
                        dtheta=float((2.0 * math.pi) / float(p_sig_p)),
                        kr=float(k.real),
                        ki=float(k.imag),
                        up_r=up_r,
                        up_i=up_i,
                        dn_r=dn_r,
                        dn_i=dn_i,
                    )
                    op_p.shift_up_r = up_r
                    op_p.shift_up_i = up_i
                    op_p.shift_dn_r = dn_r
                    op_p.shift_dn_i = dn_i
                else:
                    theta = (2.0 * math.pi / float(p_sig_p)) * np.arange(
                        p_sig_p, dtype=np.float64
                    )
                    cs, sn = np.cos(theta), np.sin(theta)
                    sh_up = np.empty((4, p_sig_p), dtype=np.complex128)
                    sh_dn = np.empty((4, p_sig_p), dtype=np.complex128)
                    for q, (dx, dy) in enumerate(d_vecs):
                        phase = k * (dx * cs + dy * sn)
                        sh_up[q] = np.exp(-1j * phase)
                        sh_dn[q] = np.exp(+1j * phase)
                    op_p.shift_up_r = np.ascontiguousarray(
                        sh_up.real, dtype=np.float64
                    )
                    op_p.shift_up_i = np.ascontiguousarray(
                        sh_up.imag, dtype=np.float64
                    )
                    op_p.shift_dn_r = np.ascontiguousarray(
                        sh_dn.real, dtype=np.float64
                    )
                    op_p.shift_dn_i = np.ascontiguousarray(
                        sh_dn.imag, dtype=np.float64
                    )

                # Precompute read-only chunk plans for high-freq M2M and L2L
                pc_ptr, pc_child, pc_quad = self._m2m_csr_by_level[ell]
                n_lvl_p = int(self._lvl_end[ell] - self._lvl_start[ell])
                max_slots = max(4, _SIG_CHUNK_BYTES // max(16 * p_sig_p, 1))
                m2m_chunks: list[Any] = []
                if self._lib is not None and pc_child.size > 0:
                    pb0 = 0
                    while pb0 < n_lvl_p:
                        e0 = int(pc_ptr[pb0])
                        pb1 = pb0 + 1
                        while (
                            pb1 < n_lvl_p
                            and int(pc_ptr[pb1 + 1]) - e0 <= max_slots
                        ):
                            pb1 += 1
                        e1 = int(pc_ptr[pb1])
                        n_sl = e1 - e0
                        if n_sl > 0:
                            ch_sl = np.ascontiguousarray(
                                pc_child[e0:e1], dtype=np.int32
                            )
                            c_ptr_loc = np.ascontiguousarray(
                                pc_ptr[pb0 : pb1 + 1] - e0, dtype=np.int64
                            )
                            c_slots = np.arange(n_sl, dtype=np.int32)
                            c_quad = np.ascontiguousarray(
                                pc_quad[e0:e1], dtype=np.int32
                            )
                            _make_readonly(ch_sl, c_ptr_loc, c_slots, c_quad)
                            m2m_chunks.append(
                                (
                                    pb0,
                                    pb1,
                                    ch_sl,
                                    _rows(c_slots, offsets=c_ptr_loc),
                                    _rows(c_quad, offsets=c_ptr_loc),
                                )
                            )
                        pb0 = pb1
                op_p.m2m_hi_chunks = tuple(m2m_chunks)

                l2l_chunks: list[Any] = []
                if self._lib is not None and pc_child.size > 0:
                    has_ch = np.flatnonzero(np.diff(pc_ptr) > 0).astype(np.int32)
                    idx0 = 0
                    while idx0 < has_ch.size:
                        idx1 = idx0 + 1
                        c_cnt = int(
                            pc_ptr[has_ch[idx0] + 1] - pc_ptr[has_ch[idx0]]
                        )
                        while idx1 < has_ch.size:
                            add_c = int(
                                pc_ptr[has_ch[idx1] + 1] - pc_ptr[has_ch[idx1]]
                            )
                            if c_cnt + add_c > max_slots:
                                break
                            c_cnt += add_c
                            idx1 += 1
                        p_sub = np.ascontiguousarray(
                            has_ch[idx0:idx1], dtype=np.int32
                        )
                        pair_p_list: list[np.ndarray] = []
                        pair_c_list: list[np.ndarray] = []
                        pair_q_list: list[np.ndarray] = []
                        for loc_pi, p_id in enumerate(p_sub):
                            e0 = int(pc_ptr[p_id])
                            e1 = int(pc_ptr[p_id + 1])
                            pair_p_list.append(
                                np.full(e1 - e0, loc_pi, dtype=np.int32)
                            )
                            pair_c_list.append(pc_child[e0:e1])
                            pair_q_list.append(pc_quad[e0:e1])
                        pair_p = np.ascontiguousarray(
                            np.concatenate(pair_p_list), dtype=np.int32
                        )
                        pair_c = np.ascontiguousarray(
                            np.concatenate(pair_c_list), dtype=np.int32
                        )
                        pair_q = np.ascontiguousarray(
                            np.concatenate(pair_q_list), dtype=np.int32
                        )
                        _make_readonly(p_sub, pair_p, pair_c, pair_q)
                        l2l_chunks.append((p_sub, pair_p, pair_c, pair_q))
                        idx0 = idx1
                op_p.l2l_hi_chunks = tuple(l2l_chunks)
            else:
                # Low-to-low Graf M2M and L2L matrices
                p_p, p_c = op_p.p, op_c.p
                rs_p, rs_c = op_p.rscale, op_c.rscale
                d_len = 0.25 * math.sqrt(2.0) * hp
                q_max = p_p + p_c
                j_pos = _scaled_bessel_seq(q_max, k * d_len, rs_p)
                j_full = np.empty(2 * q_max + 1, dtype=np.complex128)
                j_full[q_max:] = j_pos
                signs = np.where((np.arange(1, q_max + 1) & 1) == 1, -1.0, 1.0)
                j_full[:q_max] = (signs * j_pos[1:])[::-1]

                ns_p = np.arange(-p_p, p_p + 1, dtype=np.int32)
                ns_c = np.arange(-p_c, p_c + 1, dtype=np.int32)
                rho = rs_c / rs_p

                # M2M: rho^|m| * rs_p^(|m|+|n-m|-|n|) * j_scaled * e^{-i(n-m)phi}
                diff_m2m = ns_p[:, None] - ns_c[None, :]
                exp_m2m = (
                    np.abs(ns_c)[None, :] + np.abs(diff_m2m) - np.abs(ns_p)[:, None]
                )
                scale_m2m = (rho ** np.abs(ns_c)[None, :]) * (rs_p**exp_m2m)

                # L2L: rho^|n| * rs_p^(|n|+|m-n|-|m|) * j_scaled * e^{+i(m-n)phi}
                diff_l2l = ns_p[None, :] - ns_c[:, None]
                exp_l2l = (
                    np.abs(ns_c)[:, None] + np.abs(diff_l2l) - np.abs(ns_p)[None, :]
                )
                scale_l2l = (rho ** np.abs(ns_c)[:, None]) * (rs_p**exp_l2l)

                m2m_mats = np.empty(
                    (4, 2 * p_p + 1, 2 * p_c + 1), dtype=np.complex128
                )
                l2l_mats = np.empty(
                    (4, 2 * p_c + 1, 2 * p_p + 1), dtype=np.complex128
                )
                qs_all = np.arange(-q_max, q_max + 1, dtype=np.int32)
                idx_m2m = diff_m2m + q_max
                idx_l2l = diff_l2l + q_max

                for q, (dx, dy) in enumerate(d_vecs):
                    phi_d = math.atan2(dy, dx)
                    j_neg = j_full * np.exp(-1j * qs_all * phi_d)
                    j_pos_ang = j_full * np.exp(+1j * qs_all * phi_d)
                    m2m_mats[q] = scale_m2m * j_neg[idx_m2m]
                    l2l_mats[q] = scale_l2l * j_pos_ang[idx_l2l]

                op_p.m2m_low_r = np.ascontiguousarray(
                    m2m_mats.real, dtype=np.float64
                )
                op_p.m2m_low_i = np.ascontiguousarray(
                    m2m_mats.imag, dtype=np.float64
                )
                op_p.m2m_low_t_r = np.ascontiguousarray(
                    m2m_mats.real.transpose(0, 2, 1), dtype=np.float64
                )
                op_p.m2m_low_t_i = np.ascontiguousarray(
                    m2m_mats.imag.transpose(0, 2, 1), dtype=np.float64
                )
                op_p.l2l_low_r = np.ascontiguousarray(
                    l2l_mats.real, dtype=np.float64
                )
                op_p.l2l_low_i = np.ascontiguousarray(
                    l2l_mats.imag, dtype=np.float64
                )
                op_p.l2l_low_t_r = np.ascontiguousarray(
                    l2l_mats.real.transpose(0, 2, 1), dtype=np.float64
                )
                op_p.l2l_low_t_i = np.ascontiguousarray(
                    l2l_mats.imag.transpose(0, 2, 1), dtype=np.float64
                )

    # -----------------------------------------------------------------------
    # Pure-NumPy Fallback Stage Helpers
    # -----------------------------------------------------------------------

    def _p2p_list1_numpy(
        self,
        has_chg: bool,
        chg: np.ndarray | None,
        has_dip: bool,
        px: np.ndarray | None,
        py: np.ndarray | None,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
    ) -> None:
        """Evaluate List-1 near-field P2P in pure NumPy/SciPy."""
        k = self._k
        for li, tb in enumerate(self._tgt_leaf_ids):
            ts, te = int(self._tgt_start[tb]), int(self._tgt_end[tb])
            p0, p1 = int(self._l1_ptr[li]), int(self._l1_ptr[li + 1])
            if ts >= te or p0 >= p1:
                continue
            tx_b = self._tx_ord[ts:te, None]
            ty_b = self._ty_ord[ts:te, None]
            for e in range(p0, p1):
                sb = int(self._l1_src_boxes[e])
                ss, se = int(self._src_start[sb]), int(self._src_end[sb])
                if ss >= se:
                    continue
                dx = tx_b - self._sx_ord[None, ss:se]
                dy = ty_b - self._sy_ord[None, ss:se]
                r = np.hypot(dx, dy)
                mask = r > 0.0
                if self._same_src_tgt and sb == int(tb):
                    np.fill_diagonal(mask, False)
                safe_r = np.where(mask, r, 1.0)
                z = k * safe_r
                h0 = np.where(mask, hankel1(0, z), 0.0)
                need_h1 = has_dip or (pg == 2)
                h1 = np.where(mask, hankel1(1, z), 0.0) if need_h1 else None
                inv_r = np.where(mask, 1.0 / safe_r, 0.0)
                rx = dx * inv_r
                ry = dy * inv_r

                if has_chg and chg is not None:
                    c_s = chg[None, ss:se]
                    pot[ts:te] += np.sum(h0 * c_s, axis=1)
                    if (
                        pg == 2
                        and gx is not None
                        and gy is not None
                        and h1 is not None
                    ):
                        f = (-k * h1) * c_s
                        gx[ts:te] += np.sum(f * rx, axis=1)
                        gy[ts:te] += np.sum(f * ry, axis=1)
                if has_dip and px is not None and py is not None and h1 is not None:
                    px_s = px[None, ss:se]
                    py_s = py[None, ss:se]
                    rdp = rx * px_s + ry * py_s
                    kh1 = k * h1
                    pot[ts:te] += np.sum(kh1 * rdp, axis=1)
                    if pg == 2 and gx is not None and gy is not None:
                        a = kh1 * inv_r
                        b = (k * k * h0 - 2.0 * a) * rdp
                        gx[ts:te] += np.sum(a * px_s + b * rx, axis=1)
                        gy[ts:te] += np.sum(a * py_s + b * ry, axis=1)

    def _p2m_level_numpy(
        self,
        ell: int,
        op: _LevelOps,
        has_chg: bool,
        chg: np.ndarray | None,
        has_dip: bool,
        px: np.ndarray | None,
        py: np.ndarray | None,
        m_buf: np.ndarray,
    ) -> None:
        """Pure-NumPy leaf P2M for one level."""
        ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
        if ls_loc.size == 0:
            return
        k = self._k
        p = op.p
        p1 = p + 1
        rs = op.rscale
        ns = np.arange(-p, p + 1, dtype=np.int32)
        rs_inv = 1.0 / rs
        scale_m = np.where(ns > 0, rs_inv, rs)
        scale_p = np.where(ns < 0, rs_inv, rs)
        signs = np.where((np.arange(1, p1 + 1) & 1) == 1, -1.0, 1.0)

        for idx_l in range(ls_loc.size):
            b_loc = int(ls_loc[idx_l])
            ss, se = int(s_starts[idx_l]), int(s_ends[idx_l])
            dx = self._sx_ord[ss:se] - bcx[idx_l]
            dy = self._sy_ord[ss:se] - bcy[idx_l]
            r = np.hypot(dx, dy)
            theta = np.arctan2(dy, dx)
            for j_rel in range(se - ss):
                j = ss + j_rel
                j_pos = _scaled_bessel_seq(p1, k * float(r[j_rel]), rs)
                em = np.exp(
                    -1j * np.arange(p1 + 1, dtype=np.float64) * float(theta[j_rel])
                )
                psi = np.empty(2 * p1 + 1, dtype=np.complex128)
                psi[p1:] = j_pos * em
                psi[:p1] = (signs * j_pos[1:] * np.conj(em[1:]))[::-1]
                if has_chg and chg is not None:
                    m_buf[b_loc] += chg[j] * psi[1 : 2 * p + 2]
                if has_dip and px is not None and py is not None:
                    dm = 0.5 * k * (px[j] - 1j * py[j])
                    dp = 0.5 * k * (px[j] + 1j * py[j])
                    m_buf[b_loc] += dm * (psi[0 : 2 * p + 1] * scale_m) - dp * (
                        psi[2 : 2 * p + 3] * scale_p
                    )

    def _l2p_level_numpy(
        self,
        ell: int,
        op: _LevelOps,
        l_buf: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
    ) -> None:
        """Pure-NumPy leaf L2P for one level."""
        lt_loc, t_starts, t_ends, bcx, bcy = self._level_leaves_tgt[ell]
        if lt_loc.size == 0:
            return
        k = self._k
        p = op.p
        p1 = p + 1 if pg == 2 else p
        rs = op.rscale
        ns = np.arange(-p, p + 1, dtype=np.int32)
        rs_inv = 1.0 / rs
        sm = np.where(ns > 0, rs_inv, rs)
        sp = np.where(ns < 0, rs_inv, rs)
        signs = np.where((np.arange(1, p1 + 1) & 1) == 1, -1.0, 1.0)

        for idx_l in range(lt_loc.size):
            b_loc = int(lt_loc[idx_l])
            ts, te = int(t_starts[idx_l]), int(t_ends[idx_l])
            lb = l_buf[b_loc]
            dx = self._tx_ord[ts:te] - bcx[idx_l]
            dy = self._ty_ord[ts:te] - bcy[idx_l]
            r = np.hypot(dx, dy)
            theta = np.arctan2(dy, dx)
            for i_rel in range(te - ts):
                i = ts + i_rel
                j_pos = _scaled_bessel_seq(p1, k * float(r[i_rel]), rs)
                ep = np.exp(
                    +1j * np.arange(p1 + 1, dtype=np.float64) * float(theta[i_rel])
                )
                phi = np.empty(2 * p1 + 1, dtype=np.complex128)
                phi[p1:] = j_pos * ep
                phi[:p1] = (signs * j_pos[1:] * np.conj(ep[1:]))[::-1]
                off = 1 if pg == 2 else 0
                pot[i] += np.dot(lb, phi[off : off + 2 * p + 1])
                if pg == 2 and gx is not None and gy is not None:
                    pm = phi[0 : 2 * p + 1] * sm
                    pp = phi[2 : 2 * p + 3] * sp
                    gx[i] += 0.5 * k * np.dot(lb, pm - pp)
                    gy[i] += 0.5j * k * np.dot(lb, pm + pp)

    def _list3_m2p_level_numpy(
        self,
        ell: int,
        op: _LevelOps,
        m_buf: np.ndarray,
        pg: int,
        pot: np.ndarray,
        gx: np.ndarray | None,
        gy: np.ndarray | None,
    ) -> None:
        """Pure-NumPy List-3 M2P for source boxes at level ``ell``."""
        if ell not in self._l3_by_src_level:
            return
        g_ts, g_te, g_ptr, pair_sl = self._l3_by_src_level[ell]
        b0 = int(self._lvl_start[ell])
        scx = self._cx[b0 : int(self._lvl_end[ell])]
        scy = self._cy[b0 : int(self._lvl_end[ell])]
        k = self._k
        p = op.p
        p1 = p + 1 if pg == 2 else p
        rs = op.rscale
        ns = np.arange(-p, p + 1, dtype=np.int32)
        rs_inv = 1.0 / rs
        sm = np.where(ns > 0, rs, rs_inv)
        sp = np.where(ns < 0, rs, rs_inv)
        signs = np.where((np.arange(1, p1 + 1) & 1) == 1, -1.0, 1.0)

        for gi in range(g_ts.size):
            ts, te = int(g_ts[gi]), int(g_te[gi])
            e0, e1 = int(g_ptr[gi]), int(g_ptr[gi + 1])
            for e in range(e0, e1):
                sl = int(pair_sl[e])
                mb = m_buf[sl]
                dx = self._tx_ord[ts:te] - scx[sl]
                dy = self._ty_ord[ts:te] - scy[sl]
                r = np.hypot(dx, dy)
                theta = np.arctan2(dy, dx)
                for i_rel in range(te - ts):
                    i = ts + i_rel
                    rv = float(r[i_rel])
                    if rv == 0.0:
                        continue
                    w_pos = _scaled_hankel_seq(p1, k * rv, rs)
                    ep = np.exp(
                        +1j
                        * np.arange(p1 + 1, dtype=np.float64)
                        * float(theta[i_rel])
                    )
                    chi = np.empty(2 * p1 + 1, dtype=np.complex128)
                    chi[p1:] = w_pos * ep
                    chi[:p1] = (signs * w_pos[1:] * np.conj(ep[1:]))[::-1]
                    off = 1 if pg == 2 else 0
                    pot[i] += np.dot(mb, chi[off : off + 2 * p + 1])
                    if pg == 2 and gx is not None and gy is not None:
                        cm = chi[0 : 2 * p + 1] * sm
                        cp = chi[2 : 2 * p + 3] * sp
                        gx[i] += 0.5 * k * np.dot(mb, cm - cp)
                        gy[i] += 0.5j * k * np.dot(mb, cm + cp)

    def _list4_p2l_level_numpy(
        self,
        ell: int,
        op: _LevelOps,
        has_chg: bool,
        chg: np.ndarray | None,
        has_dip: bool,
        px: np.ndarray | None,
        py: np.ndarray | None,
        l_buf: np.ndarray,
    ) -> None:
        """Pure-NumPy List-4 P2L for target boxes at level ``ell``."""
        if ell not in self._l4_by_tgt_level:
            return
        g_tl, g_ptr, p_ss, p_se = self._l4_by_tgt_level[ell]
        b0 = int(self._lvl_start[ell])
        tcx = self._cx[b0 : int(self._lvl_end[ell])]
        tcy = self._cy[b0 : int(self._lvl_end[ell])]
        k = self._k
        p = op.p
        p1 = p + 1 if has_dip else p
        rs = op.rscale
        ns = np.arange(-p, p + 1, dtype=np.int32)
        rs_inv = 1.0 / rs
        s1 = np.where(ns > 0, rs, rs_inv)
        s2 = np.where(ns < 0, rs, rs_inv)
        signs = np.where((np.arange(1, p1 + 1) & 1) == 1, -1.0, 1.0)
        idx_neg_n = p1 - ns

        for gi in range(g_tl.size):
            tl = int(g_tl[gi])
            e0, e1 = int(g_ptr[gi]), int(g_ptr[gi + 1])
            for e in range(e0, e1):
                ss, se = int(p_ss[e]), int(p_se[e])
                dx = tcx[tl] - self._sx_ord[ss:se]
                dy = tcy[tl] - self._sy_ord[ss:se]
                d = np.hypot(dx, dy)
                phi = np.arctan2(dy, dx)
                for j_rel in range(se - ss):
                    j = ss + j_rel
                    dv = float(d[j_rel])
                    if dv == 0.0:
                        continue
                    w_pos = _scaled_hankel_seq(p1, k * dv, rs)
                    ep = np.exp(
                        +1j * np.arange(p1 + 1, dtype=np.float64) * float(phi[j_rel])
                    )
                    chi = np.empty(2 * p1 + 1, dtype=np.complex128)
                    chi[p1:] = w_pos * ep
                    chi[:p1] = (signs * w_pos[1:] * np.conj(ep[1:]))[::-1]
                    if has_chg and chg is not None:
                        l_buf[tl] += chg[j] * chi[idx_neg_n]
                    if has_dip and px is not None and py is not None:
                        dm = 0.5 * k * (px[j] - 1j * py[j])
                        dp = 0.5 * k * (px[j] + 1j * py[j])
                        l_buf[tl] += dm * (chi[idx_neg_n + 1] * s1) - dp * (
                            chi[idx_neg_n - 1] * s2
                        )

    # -----------------------------------------------------------------------
    # Public Evaluation Method
    # -----------------------------------------------------------------------

    def evaluate(
        self,
        charges: np.ndarray | None = None,
        *,
        dipstr: np.ndarray | None = None,
        dipvec: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        pg: int = 1,
    ) -> WidebandHelmholtz2DResult:
        """Evaluate the 2D Helmholtz potential (and optionally gradient).

        Parameters
        ----------
        charges:
            Optional complex charge strengths of shape ``(n_src,)``.
        dipstr:
            Optional complex dipole strengths of shape ``(n_src,)`` (paired
            with ``dipvec``).
        dipvec:
            Optional real 2D dipole unit/orientation vectors of shape
            ``(2, n_src)`` or ``(n_src, 2)``.
        dipoles:
            Optional complex 2D dipole vectors ``dipstr * dipvec`` of shape
            ``(2, n_src)`` or ``(n_src, 2)``. Mutually exclusive with
            ``(dipstr, dipvec)``.
        pg:
            Output flag: ``1`` for potential only, ``2`` for potential and
            gradient :math:`(\\partial_x u, \\partial_y u)`.

        Returns
        -------
        WidebandHelmholtz2DResult
            Evaluated potentials, optional gradients, timings, and tree/FMM
            diagnostics.
        """
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")

        has_chg = charges is not None
        dip_norm = _normalize_dipoles_2d(
            self._n_src, dipstr, dipvec, dipoles, self._config.points_layout
        )
        has_dip = dip_norm is not None
        if not has_chg and not has_dip:
            raise ValueError(
                "At least one of 'charges' or dipoles must be provided."
            )

        if has_chg:
            chg_arr = np.asarray(charges, dtype=np.complex128).ravel()
            if chg_arr.shape[0] != self._n_src:
                raise ValueError(
                    f"charges length {chg_arr.shape[0]} != n_src={self._n_src}"
                )
            chg_ord = chg_arr[self._src_perm]
            cr_ord = np.ascontiguousarray(chg_ord.real, dtype=np.float64)
            ci_ord = np.ascontiguousarray(chg_ord.imag, dtype=np.float64)
        else:
            chg_ord = None
            cr_ord = np.empty(1, dtype=np.float64)
            ci_ord = np.empty(1, dtype=np.float64)

        if has_dip and dip_norm is not None:
            pxr_in, pxi_in, pyr_in, pyi_in = dip_norm
            pxr_ord = np.ascontiguousarray(pxr_in[self._src_perm], dtype=np.float64)
            pxi_ord = np.ascontiguousarray(pxi_in[self._src_perm], dtype=np.float64)
            pyr_ord = np.ascontiguousarray(pyr_in[self._src_perm], dtype=np.float64)
            pyi_ord = np.ascontiguousarray(pyi_in[self._src_perm], dtype=np.float64)
            px_ord = pxr_ord + 1j * pxi_ord
            py_ord = pyr_ord + 1j * pyi_ord
        else:
            pxr_ord = pxi_ord = pyr_ord = pyi_ord = np.empty(1, dtype=np.float64)
            px_ord = py_ord = None

        if self._n_tgt == 0 or self._n_src == 0:
            pot_empty = np.zeros(self._n_tgt, dtype=np.complex128)
            grad_empty = (
                np.zeros((2, self._n_tgt), dtype=np.complex128) if pg == 2 else None
            )
            return WidebandHelmholtz2DResult(
                potential=pot_empty,
                grad=grad_empty,
                timings={
                    "tree_s": self._tree_s,
                    "setup_s": self._setup_s,
                    "near_s": 0.0,
                    "far_s": 0.0,
                    "total_s": self._tree_s + self._setup_s,
                },
                stats={"n_boxes": self._n_boxes, "backend": self._backend},
            )

        with self._eval_lock:
            return self._evaluate_locked(
                has_chg,
                chg_ord,
                cr_ord,
                ci_ord,
                has_dip,
                px_ord,
                py_ord,
                pxr_ord,
                pxi_ord,
                pyr_ord,
                pyi_ord,
                pg,
            )

    def _get_or_build_bound_workspace(self) -> dict[str, Any] | None:
        """Lazily allocate reusable far-field buffers and pre-bind Loopty kernels."""
        if self._bound_ws_built:
            return self._bound_ws
        self._bound_ws_built = True
        if self._lib is None or self._max_level < 2:
            self._bound_ws = None
            return None

        # Estimate persistent memory footprint; skip binding if > 64 MB
        est_bytes = 0
        for ell in range(2, self._max_level + 1):
            op = self._level_ops[ell]
            n_lvl = int(self._lvl_end[ell] - self._lvl_start[ell])
            nterms = 2 * op.p + 1
            est_bytes += 4 * n_lvl * nterms * 8
            if op.is_high:
                est_bytes += 2 * n_lvl * op.P_sig * 8
        if est_bytes > _MAX_PERSISTENT_WS_BYTES:
            self._bound_ws = None
            return None

        from volumential.fmm._wideband_2d_kernels import (
            D4_QUADRANT_MAP,
            native_c_wideband_2d_kernel,
        )

        par_flag = self._num_threads != 1
        l_r: dict[int, np.ndarray] = {}
        l_i: dict[int, np.ndarray] = {}
        m_r: dict[int, np.ndarray] = {}
        m_i: dict[int, np.ndarray] = {}
        s_r: dict[int, np.ndarray] = {}
        s_i: dict[int, np.ndarray] = {}

        for ell in range(2, self._max_level + 1):
            op = self._level_ops[ell]
            n_lvl = int(self._lvl_end[ell] - self._lvl_start[ell])
            nterms = 2 * op.p + 1
            l_r[ell] = np.zeros((n_lvl, nterms), dtype=np.float64)
            l_i[ell] = np.zeros((n_lvl, nterms), dtype=np.float64)
            m_r[ell] = np.zeros((n_lvl, nterms), dtype=np.float64)
            m_i[ell] = np.zeros((n_lvl, nterms), dtype=np.float64)
            if op.is_high:
                s_r[ell] = np.zeros((n_lvl, op.P_sig), dtype=np.float64)
                s_i[ell] = np.zeros((n_lvl, op.P_sig), dtype=np.float64)

        m2m_low_fn: dict[int, Any] = {}
        m2l_low_fn: dict[int, Any] = {}
        l2l_low_fn: dict[int, Any] = {}
        m2m_hi_steps: dict[int, list[Any]] = {}
        m2s_steps: dict[int, list[Any]] = {}
        m2l_d4_steps: dict[int, list[Any]] = {}
        s2m_steps: dict[int, list[Any]] = {}
        l2l_hi_steps: dict[int, list[Any]] = {}

        for ell in range(2, self._max_level + 1):
            op = self._level_ops[ell]
            n_lvl = int(self._lvl_end[ell] - self._lvl_start[ell])
            nterms = 2 * op.p + 1
            if op.is_high:
                p_sig = op.P_sig
                q_sig = p_sig // 4
                # M2M to signature
                if ell < self._max_level and op.m2m_hi_chunks:
                    assert (
                        op.m2m_pack_bins is not None
                        and op.m2m_pack_sc_r is not None
                        and op.m2m_pack_sc_i is not None
                        and op.shift_up_r is not None
                        and op.shift_up_i is not None
                    )
                    steps_u: list[Any] = []
                    for (
                        pb0,
                        pb1,
                        ch_slice,
                        slots_rows,
                        quads_rows,
                    ) in op.m2m_hi_chunks:
                        n_sl = ch_slice.size
                        use_par = par_flag and (n_sl * p_sig >= 262144)
                        spec_r = np.empty((n_sl, p_sig), dtype=np.float64)
                        spec_i = np.empty((n_sl, p_sig), dtype=np.float64)
                        csig_r = np.empty((n_sl, p_sig), dtype=np.float64)
                        csig_i = np.empty((n_sl, p_sig), dtype=np.float64)
                        k_pack = native_c_wideband_2d_kernel(
                            "pack_bessel_to_spec", "<c16", parallel=use_par
                        )
                        k_shacc = native_c_wideband_2d_kernel(
                            "m2m_shift_accum", "<c16", parallel=use_par
                        )
                        b_pack = k_pack.bind(
                            src_boxes=ch_slice,
                            mode_bins=op.m2m_pack_bins,
                            mode_scale_re=op.m2m_pack_sc_r,
                            mode_scale_im=op.m2m_pack_sc_i,
                            m_in_re=m_r[ell + 1],
                            m_in_im=m_i[ell + 1],
                            spec_re=spec_r,
                            spec_im=spec_i,
                        )
                        b_shacc = k_shacc.bind(
                            child_slot=slots_rows,
                            child_quad=quads_rows,
                            shift_up_re=op.shift_up_r,
                            shift_up_im=op.shift_up_i,
                            child_sig_re=csig_r,
                            child_sig_im=csig_i,
                            parent_sig_re=s_r[ell][pb0:pb1],
                            parent_sig_im=s_i[ell][pb0:pb1],
                        )
                        steps_u.append(
                            (
                                b_pack,
                                (n_sl, p_sig, spec_r, spec_i, csig_r, csig_i),
                                b_shacc,
                            )
                        )
                    m2m_hi_steps[ell] = steps_u

                # Leaf M2S
                ls_loc = self._level_leaves_src[ell][0]
                if ls_loc.size > 0:
                    assert (
                        op.pack_bins is not None
                        and op.pack_sc_r is not None
                        and op.pack_sc_i is not None
                    )
                    steps_m2s: list[Any] = []
                    ch_sz = max(
                        1,
                        min(ls_loc.size, _SIG_CHUNK_BYTES // max(16 * p_sig, 1)),
                    )
                    for i0 in range(0, ls_loc.size, ch_sz):
                        i1 = min(ls_loc.size, i0 + ch_sz)
                        sub_loc = np.ascontiguousarray(ls_loc[i0:i1], dtype=np.int32)
                        _make_readonly(sub_loc)
                        nb_c = i1 - i0
                        use_par = par_flag and (nb_c * p_sig >= 262144)
                        spec_r = np.empty((nb_c, p_sig), dtype=np.float64)
                        spec_i = np.empty((nb_c, p_sig), dtype=np.float64)
                        out_r = np.empty((nb_c, p_sig), dtype=np.float64)
                        out_i = np.empty((nb_c, p_sig), dtype=np.float64)
                        b_pack = native_c_wideband_2d_kernel(
                            "pack_bessel_to_spec", "<c16", parallel=use_par
                        ).bind(
                            src_boxes=sub_loc,
                            mode_bins=op.pack_bins,
                            mode_scale_re=op.pack_sc_r,
                            mode_scale_im=op.pack_sc_i,
                            m_in_re=m_r[ell],
                            m_in_im=m_i[ell],
                            spec_re=spec_r,
                            spec_im=spec_i,
                        )
                        b_sadd = native_c_wideband_2d_kernel(
                            "s_sig_add_indexed", "<c16", parallel=use_par
                        ).bind(
                            dst_boxes=sub_loc,
                            add_sig_re=out_r,
                            add_sig_im=out_i,
                            dst_sig_re=s_r[ell],
                            dst_sig_im=s_i[ell],
                        )
                        steps_m2s.append(
                            (
                                b_pack,
                                (nb_c, p_sig, spec_r, spec_i, out_r, out_i),
                                b_sadd,
                            )
                        )
                    m2s_steps[ell] = steps_m2s

                # High-freq D4 M2L
                if op.m2l_d4_chunks:
                    assert (
                        op.T14_r is not None
                        and op.T14_i is not None
                        and op.unpack_bins is not None
                        and op.unpack_sc_r is not None
                        and op.unpack_sc_i is not None
                    )
                    sr_q = s_r[ell].reshape(n_lvl, 4, q_sig)
                    si_q = s_i[ell].reshape(n_lvl, 4, q_sig)
                    steps_m2l: list[Any] = []
                    for (
                        cb0,
                        cb1,
                        n_edges_c,
                        src_rows,
                        tr_rows,
                        rq_rows,
                        dst_b,
                    ) in op.m2l_d4_chunks:
                        nb_c = cb1 - cb0
                        use_par_d4 = par_flag and (
                            nb_c >= 4 and n_edges_c * p_sig >= 32768
                        )
                        use_par_u = par_flag and (nb_c * nterms >= 262144)
                        lsig_r = np.empty((nb_c, 4, q_sig), dtype=np.float64)
                        lsig_i = np.empty((nb_c, 4, q_sig), dtype=np.float64)
                        spec_r = np.empty((nb_c, p_sig), dtype=np.float64)
                        spec_i = np.empty((nb_c, p_sig), dtype=np.float64)
                        b_d4 = native_c_wideband_2d_kernel(
                            "m2l_high_d4", "<c16", parallel=use_par_d4
                        ).bind(
                            l2_src=src_rows,
                            l2_trow=tr_rows,
                            l2_rotq=rq_rows,
                            q_map=D4_QUADRANT_MAP,
                            t14_re=op.T14_r,
                            t14_im=op.T14_i,
                            s_sig_re=sr_q,
                            s_sig_im=si_q,
                            l_sig_re=lsig_r,
                            l_sig_im=lsig_i,
                        )
                        b_unp = native_c_wideband_2d_kernel(
                            "unpack_spec_add_bessel", "<c16", parallel=use_par_u
                        ).bind(
                            dst_boxes=dst_b,
                            mode_bins=op.unpack_bins,
                            mode_scale_re=op.unpack_sc_r,
                            mode_scale_im=op.unpack_sc_i,
                            spec_re=spec_r,
                            spec_im=spec_i,
                            out_re=l_r[ell],
                            out_im=l_i[ell],
                        )
                        steps_m2l.append(
                            (
                                b_d4,
                                (
                                    nb_c,
                                    p_sig,
                                    lsig_r.reshape(nb_c, p_sig),
                                    lsig_i.reshape(nb_c, p_sig),
                                    spec_r,
                                    spec_i,
                                ),
                                b_unp,
                            )
                        )
                    m2l_d4_steps[ell] = steps_m2l

                # S2M extraction
                need_m_cur = (ell > 2) or (ell in self._l3_by_src_level)
                if need_m_cur:
                    active = np.flatnonzero(self._level_has_src[ell]).astype(
                        np.int32
                    )
                    if active.size > 0:
                        assert (
                            op.unpack_bins is not None
                            and op.unpack_sc_r is not None
                            and op.unpack_sc_i is not None
                        )
                        steps_s2m: list[Any] = []
                        ch_sz = max(
                            1,
                            min(active.size, _SIG_CHUNK_BYTES // max(16 * p_sig, 1)),
                        )
                        is_all = active.size == n_lvl and np.array_equal(
                            active, np.arange(n_lvl, dtype=np.int32)
                        )
                        for i0 in range(0, active.size, ch_sz):
                            i1 = min(active.size, i0 + ch_sz)
                            sub_act = np.ascontiguousarray(
                                active[i0:i1], dtype=np.int32
                            )
                            _make_readonly(sub_act)
                            nb_c = i1 - i0
                            use_par_u = par_flag and (nb_c * nterms >= 262144)
                            in_r = (
                                s_r[ell][i0:i1]
                                if is_all
                                else np.empty((nb_c, p_sig), dtype=np.float64)
                            )
                            in_i = (
                                s_i[ell][i0:i1]
                                if is_all
                                else np.empty((nb_c, p_sig), dtype=np.float64)
                            )
                            spec_r = np.empty((nb_c, p_sig), dtype=np.float64)
                            spec_i = np.empty((nb_c, p_sig), dtype=np.float64)
                            b_unp = native_c_wideband_2d_kernel(
                                "unpack_spec_add_bessel", "<c16", parallel=use_par_u
                            ).bind(
                                dst_boxes=sub_act,
                                mode_bins=op.unpack_bins,
                                mode_scale_re=op.unpack_sc_r,
                                mode_scale_im=op.unpack_sc_i,
                                spec_re=spec_r,
                                spec_im=spec_i,
                                out_re=m_r[ell],
                                out_im=m_i[ell],
                            )
                            steps_s2m.append(
                                (
                                    None if is_all else sub_act,
                                    (nb_c, p_sig, in_r, in_i, spec_r, spec_i),
                                    b_unp,
                                )
                            )
                        s2m_steps[ell] = steps_s2m

                # High-freq L2L
                if ell < self._max_level and op.l2l_hi_chunks:
                    assert (
                        op.pack_bins is not None
                        and op.pack_sc_r is not None
                        and op.pack_sc_i is not None
                        and op.l2l_unpack_bins is not None
                        and op.l2l_unpack_sc_r is not None
                        and op.l2l_unpack_sc_i is not None
                        and op.shift_dn_r is not None
                        and op.shift_dn_i is not None
                    )
                    steps_d: list[Any] = []
                    for p_sub, pair_p, pair_c, pair_q in op.l2l_hi_chunks:
                        np_c = p_sub.size
                        n_pairs = pair_c.size
                        use_par_p = par_flag and (np_c * p_sig >= 262144)
                        use_par_c = par_flag and (n_pairs * p_sig >= 262144)
                        spec_r = np.empty((np_c, p_sig), dtype=np.float64)
                        spec_i = np.empty((np_c, p_sig), dtype=np.float64)
                        lsig_r = np.empty((np_c, p_sig), dtype=np.float64)
                        lsig_i = np.empty((np_c, p_sig), dtype=np.float64)
                        sh_r = np.empty((n_pairs, p_sig), dtype=np.float64)
                        sh_i = np.empty((n_pairs, p_sig), dtype=np.float64)
                        b_pack = native_c_wideband_2d_kernel(
                            "pack_bessel_to_spec", "<c16", parallel=use_par_p
                        ).bind(
                            src_boxes=p_sub,
                            mode_bins=op.pack_bins,
                            mode_scale_re=op.pack_sc_r,
                            mode_scale_im=op.pack_sc_i,
                            m_in_re=l_r[ell],
                            m_in_im=l_i[ell],
                            spec_re=spec_r,
                            spec_im=spec_i,
                        )
                        b_shmul = native_c_wideband_2d_kernel(
                            "l2l_shift_mul", "<c16", parallel=use_par_c
                        ).bind(
                            pair_par=pair_p,
                            pair_quad=pair_q,
                            shift_dn_re=op.shift_dn_r,
                            shift_dn_im=op.shift_dn_i,
                            parent_sig_re=lsig_r,
                            parent_sig_im=lsig_i,
                            shifted_re=sh_r,
                            shifted_im=sh_i,
                        )
                        b_unp = native_c_wideband_2d_kernel(
                            "unpack_spec_add_bessel", "<c16", parallel=use_par_c
                        ).bind(
                            dst_boxes=pair_c,
                            mode_bins=op.l2l_unpack_bins,
                            mode_scale_re=op.l2l_unpack_sc_r,
                            mode_scale_im=op.l2l_unpack_sc_i,
                            spec_re=sh_r,
                            spec_im=sh_i,
                            out_re=l_r[ell + 1],
                            out_im=l_i[ell + 1],
                        )
                        steps_d.append(
                            (
                                b_pack,
                                (np_c, p_sig, spec_r, spec_i, lsig_r, lsig_i),
                                b_shmul,
                                (n_pairs, p_sig, sh_r, sh_i),
                                b_unp,
                            )
                        )
                    l2l_hi_steps[ell] = steps_d
            else:
                # Low-frequency M2M, M2L, L2L
                if ell < self._max_level:
                    pc_ptr, pc_child, pc_quad = self._m2m_csr_by_level[ell]
                    if self._lib is not None and pc_child.size > 0:
                        assert (
                            op.m2m_low_t_r is not None and op.m2m_low_t_i is not None
                        )
                        op_c = self._level_ops[ell + 1]
                        use_par = par_flag and (
                            n_lvl >= 8
                            and pc_child.size * nterms * (2 * op_c.p + 1) >= 65536
                        )
                        m2m_low_fn[ell] = native_c_wideband_2d_kernel(
                            "m2m_low", "<c16", parallel=use_par
                        ).bind(
                            child_loc=_rows(pc_child, offsets=pc_ptr),
                            child_quad=_rows(pc_quad, offsets=pc_ptr),
                            mat_t_re=op.m2m_low_t_r,
                            mat_t_im=op.m2m_low_t_i,
                            mc_re=m_r[ell + 1],
                            mc_im=m_i[ell + 1],
                            mp_re=m_r[ell],
                            mp_im=m_i[ell],
                        )
                    act_ch, act_par, act_quad = self._l2l_active_by_level[ell + 1]
                    if act_ch.size > 0:
                        assert (
                            op.l2l_low_t_r is not None and op.l2l_low_t_i is not None
                        )
                        op_c = self._level_ops[ell + 1]
                        use_par = par_flag and (
                            act_ch.size >= 8
                            and act_ch.size * nterms * (2 * op_c.p + 1) >= 65536
                        )
                        l2l_low_fn[ell] = native_c_wideband_2d_kernel(
                            "l2l_low", "<c16", parallel=use_par
                        ).bind(
                            child_ids=act_ch,
                            child_parent=act_par,
                            child_quad=act_quad,
                            mat_t_re=op.l2l_low_t_r,
                            mat_t_im=op.l2l_low_t_i,
                            lp_re=l_r[ell],
                            lp_im=l_i[ell],
                            lc_re=l_r[ell + 1],
                            lc_im=l_i[ell + 1],
                        )
                l2_entry = self._l2_by_level.get(ell)
                if l2_entry is not None and l2_entry[1].size > 0:
                    assert op.m2l_low_t_r is not None and op.m2l_low_t_i is not None
                    l2_ptr64, l2_sl_ro, _, _ = self._l2_d4_by_level[ell]
                    use_par = par_flag and (
                        n_lvl >= 8 and l2_sl_ro.size * nterms * nterms >= 65536
                    )
                    m2l_low_fn[ell] = native_c_wideband_2d_kernel(
                        "m2l_low", "<c16", parallel=use_par
                    ).bind(
                        l2_src=_rows(l2_sl_ro, offsets=l2_ptr64),
                        l2_oid=_rows(l2_entry[2], offsets=l2_ptr64),
                        mat_t_re=op.m2l_low_t_r,
                        mat_t_im=op.m2l_low_t_i,
                        m_in_re=m_r[ell],
                        m_in_im=m_i[ell],
                        l_out_re=l_r[ell],
                        l_out_im=l_i[ell],
                    )

        self._bound_ws = {
            "l_r": l_r,
            "l_i": l_i,
            "m_r": m_r,
            "m_i": m_i,
            "s_r": s_r,
            "s_i": s_i,
            "m2m_low_fn": m2m_low_fn,
            "m2l_low_fn": m2l_low_fn,
            "l2l_low_fn": l2l_low_fn,
            "m2m_hi_steps": m2m_hi_steps,
            "m2s_steps": m2s_steps,
            "m2l_d4_steps": m2l_d4_steps,
            "s2m_steps": s2m_steps,
            "l2l_hi_steps": l2l_hi_steps,
            "est_bytes": est_bytes,
        }
        return self._bound_ws

    def _evaluate_locked(
        self,
        has_chg: bool,
        chg_ord: np.ndarray | None,
        cr_ord: np.ndarray,
        ci_ord: np.ndarray,
        has_dip: bool,
        px_ord: np.ndarray | None,
        py_ord: np.ndarray | None,
        pxr_ord: np.ndarray,
        pxi_ord: np.ndarray,
        pyr_ord: np.ndarray,
        pyi_ord: np.ndarray,
        pg: int,
    ) -> WidebandHelmholtz2DResult:
        """Execute near-field and streaming wideband far-field passes under lock."""
        t_eval_start = time.perf_counter()
        n_tgt = self._n_tgt
        kr, ki = self._k.real, self._k.imag
        nt = self._num_threads
        lib = self._lib

        pot_r = np.zeros(n_tgt, dtype=np.float64)
        pot_i = np.zeros(n_tgt, dtype=np.float64)
        gx_r = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gx_i = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_r = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_i = (
            np.zeros(n_tgt, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )

        par_flag = nt != 1
        if lib is not None and nt > 0:
            lib.set_omp_threads_2d_c(nt)

        # ---- 1. Near-Field List-1 P2P ----
        t0 = time.perf_counter()
        if lib is not None:
            if self._tgt_leaf_ids.size > 0 and self._l1_src_boxes.size > 0:
                lib.eval_p2p_list1_2d_c(
                    self._tgt_leaf_ids.size,
                    self._tgt_leaf_ids,
                    self._l1_ptr,
                    self._l1_src_boxes,
                    self._src_start,
                    self._src_end,
                    self._tgt_start,
                    self._tgt_end,
                    self._sx_ord,
                    self._sy_ord,
                    self._tx_ord,
                    self._ty_ord,
                    1 if has_chg else 0,
                    cr_ord,
                    ci_ord,
                    1 if has_dip else 0,
                    pxr_ord,
                    pxi_ord,
                    pyr_ord,
                    pyi_ord,
                    kr,
                    ki,
                    1 if self._same_src_tgt else 0,
                    pg,
                    nt,
                    pot_r,
                    pot_i,
                    gx_r,
                    gx_i,
                    gy_r,
                    gy_i,
                )
        else:
            pot_c = np.zeros(n_tgt, dtype=np.complex128)
            gx_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
            gy_c = np.zeros(n_tgt, dtype=np.complex128) if pg == 2 else None
            self._p2p_list1_numpy(
                has_chg, chg_ord, has_dip, px_ord, py_ord, pg, pot_c, gx_c, gy_c
            )
            pot_r[:] = pot_c.real
            pot_i[:] = pot_c.imag
            if pg == 2 and gx_c is not None and gy_c is not None:
                gx_r[:] = gx_c.real
                gx_i[:] = gx_c.imag
                gy_r[:] = gy_c.real
                gy_i[:] = gy_c.imag
        near_s = time.perf_counter() - t0

        # ---- 2. Streaming Wideband Far-Field Pass ----
        p2m_s = 0.0
        upward_s = 0.0
        m2l_s = 0.0
        downward_s = 0.0
        l2p_s = 0.0
        list3_s = 0.0
        list4_s = 0.0
        peak_far_bytes = 0
        cur_far_bytes = 0

        def _track_add(nbytes: int) -> None:
            nonlocal cur_far_bytes, peak_far_bytes
            cur_far_bytes += nbytes
            peak_far_bytes = max(peak_far_bytes, cur_far_bytes)

        def _track_sub(nbytes: int) -> None:
            nonlocal cur_far_bytes
            cur_far_bytes = max(0, cur_far_bytes - nbytes)

        t_far0 = time.perf_counter()

        ws = self._get_or_build_bound_workspace() if lib is not None else None
        if lib is not None and ws is not None and self._max_level >= 2:
            l_r_ws = ws["l_r"]
            l_i_ws = ws["l_i"]
            m_r_ws = ws["m_r"]
            m_i_ws = ws["m_i"]
            s_r_ws = ws["s_r"]
            s_i_ws = ws["s_i"]
            peak_far_bytes = int(ws["est_bytes"])

            # ===== UPWARD + M2L + LIST-3 (PRE-BOUND LOOPTY KERNELS) =====
            for ell in range(self._max_level, 1, -1):
                op = self._level_ops[ell]
                b0, b1 = int(self._lvl_start[ell]), int(self._lvl_end[ell])
                lr = l_r_ws[ell]
                li = l_i_ws[ell]
                mr = m_r_ws[ell]
                mi = m_i_ws[ell]
                lr.fill(0.0)
                li.fill(0.0)
                mr.fill(0.0)
                mi.fill(0.0)

                if op.is_high:
                    sr = s_r_ws[ell]
                    si = s_i_ws[ell]
                    sr.fill(0.0)
                    si.fill(0.0)

                    # (a) Child M2M into signature buffer
                    if ell in ws["m2m_hi_steps"]:
                        tu0 = time.perf_counter()
                        for b_pack, fft_args, b_shacc in ws["m2m_hi_steps"][ell]:
                            b_pack()
                            n_sl, p_sig_c, sp_r, sp_i, cs_r, cs_i = fft_args
                            rc = lib.fft_235_batch_2d_c(
                                n_sl, p_sig_c, sp_r, sp_i, cs_r, cs_i, 1, nt
                            )
                            if rc != 0:
                                raise MemoryError("AOT high-freq M2M FFT failed")
                            b_shacc()
                        upward_s += time.perf_counter() - tu0

                    # (b) Leaf P2M -> M2S -> add into sr/si
                    ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
                    if ls_loc.size > 0:
                        tp0 = time.perf_counter()
                        rc = lib.eval_p2m_level_2d_c(
                            ls_loc.size,
                            ls_loc,
                            s_starts,
                            s_ends,
                            bcx,
                            bcy,
                            self._sx_ord,
                            self._sy_ord,
                            1 if has_chg else 0,
                            cr_ord,
                            ci_ord,
                            1 if has_dip else 0,
                            pxr_ord,
                            pxi_ord,
                            pyr_ord,
                            pyi_ord,
                            kr,
                            ki,
                            op.rscale,
                            op.p,
                            nt,
                            mr,
                            mi,
                        )
                        if rc != 0:
                            raise MemoryError("AOT P2M allocation failed")
                        for b_pack, fft_args, b_sadd in ws["m2s_steps"][ell]:
                            b_pack()
                            nb_c, p_sig_c, sp_r, sp_i, out_r, out_i = fft_args
                            rc = lib.fft_235_batch_2d_c(
                                nb_c, p_sig_c, sp_r, sp_i, out_r, out_i, 1, nt
                            )
                            if rc != 0:
                                raise MemoryError("AOT M2S FFT failed")
                            b_sadd()
                        p2m_s += time.perf_counter() - tp0

                    # (c) High-frequency Rokhlin D4 diagonal M2L
                    if ell in ws["m2l_d4_steps"]:
                        tm0 = time.perf_counter()
                        for b_d4, fft_args, b_unp in ws["m2l_d4_steps"][ell]:
                            b_d4()
                            nb_c, p_sig_c, ls_r, ls_i, sp_r, sp_i = fft_args
                            rc = lib.fft_235_batch_2d_c(
                                nb_c, p_sig_c, ls_r, ls_i, sp_r, sp_i, -1, nt
                            )
                            if rc != 0:
                                raise MemoryError("AOT high-freq M2L FFT failed")
                            b_unp()
                        m2l_s += time.perf_counter() - tm0

                    # (d) Extract compact m_cur if parent or List-3 needs it
                    if ell in ws["s2m_steps"]:
                        tu1 = time.perf_counter()
                        mr.fill(0.0)
                        mi.fill(0.0)
                        for sub_act, fft_args, b_unp in ws["s2m_steps"][ell]:
                            nb_c, p_sig_c, in_r, in_i, sp_r, sp_i = fft_args
                            if sub_act is not None:
                                in_r[:] = sr[sub_act]
                                in_i[:] = si[sub_act]
                            rc = lib.fft_235_batch_2d_c(
                                nb_c, p_sig_c, in_r, in_i, sp_r, sp_i, -1, nt
                            )
                            if rc != 0:
                                raise MemoryError("AOT S2M FFT failed")
                            b_unp()
                        upward_s += time.perf_counter() - tu1

                    # (e) List-3 M2P for source boxes at this level
                    if ell in self._l3_by_src_level:
                        tl3 = time.perf_counter()
                        g_ts, g_te, g_ptr, pair_sl = self._l3_by_src_level[ell]
                        scx = np.ascontiguousarray(
                            self._cx[b0:b1], dtype=np.float64
                        )
                        scy = np.ascontiguousarray(
                            self._cy[b0:b1], dtype=np.float64
                        )
                        rc = lib.eval_list3_m2p_grouped_2d_c(
                            g_ts.size,
                            g_ts,
                            g_te,
                            g_ptr,
                            pair_sl,
                            scx,
                            scy,
                            self._tx_ord,
                            self._ty_ord,
                            kr,
                            ki,
                            op.rscale,
                            op.p,
                            pg,
                            nt,
                            mr,
                            mi,
                            pot_r,
                            pot_i,
                            gx_r,
                            gx_i,
                            gy_r,
                            gy_i,
                        )
                        if rc != 0:
                            raise MemoryError("AOT List-3 M2P failed")
                        list3_s += time.perf_counter() - tl3
                else:
                    # Low-frequency Bessel/Hankel level
                    ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
                    if ls_loc.size > 0:
                        tp0 = time.perf_counter()
                        rc = lib.eval_p2m_level_2d_c(
                            ls_loc.size,
                            ls_loc,
                            s_starts,
                            s_ends,
                            bcx,
                            bcy,
                            self._sx_ord,
                            self._sy_ord,
                            1 if has_chg else 0,
                            cr_ord,
                            ci_ord,
                            1 if has_dip else 0,
                            pxr_ord,
                            pxi_ord,
                            pyr_ord,
                            pyi_ord,
                            kr,
                            ki,
                            op.rscale,
                            op.p,
                            nt,
                            mr,
                            mi,
                        )
                        if rc != 0:
                            raise MemoryError("AOT P2M allocation failed")
                        p2m_s += time.perf_counter() - tp0

                    if ell in ws["m2m_low_fn"]:
                        tu0 = time.perf_counter()
                        ws["m2m_low_fn"][ell]()
                        upward_s += time.perf_counter() - tu0

                    if ell in ws["m2l_low_fn"]:
                        tm0 = time.perf_counter()
                        ws["m2l_low_fn"][ell]()
                        m2l_s += time.perf_counter() - tm0

                    if ell in self._l3_by_src_level:
                        tl3 = time.perf_counter()
                        g_ts, g_te, g_ptr, pair_sl = self._l3_by_src_level[ell]
                        scx = np.ascontiguousarray(
                            self._cx[b0:b1], dtype=np.float64
                        )
                        scy = np.ascontiguousarray(
                            self._cy[b0:b1], dtype=np.float64
                        )
                        rc = lib.eval_list3_m2p_grouped_2d_c(
                            g_ts.size,
                            g_ts,
                            g_te,
                            g_ptr,
                            pair_sl,
                            scx,
                            scy,
                            self._tx_ord,
                            self._ty_ord,
                            kr,
                            ki,
                            op.rscale,
                            op.p,
                            pg,
                            nt,
                            mr,
                            mi,
                            pot_r,
                            pot_i,
                            gx_r,
                            gx_i,
                            gy_r,
                            gy_i,
                        )
                        if rc != 0:
                            raise MemoryError("AOT List-3 M2P failed")
                        list3_s += time.perf_counter() - tl3

            # ===== DOWNWARD + LIST-4 + L2P (PRE-BOUND LOOPTY KERNELS) =====
            for ell in range(2, self._max_level + 1):
                op = self._level_ops[ell]
                b0, b1 = int(self._lvl_start[ell]), int(self._lvl_end[ell])
                lr = l_r_ws[ell]
                li = l_i_ws[ell]

                if ell in self._l4_by_tgt_level:
                    tl4 = time.perf_counter()
                    g_tl, g_ptr, p_ss, p_se = self._l4_by_tgt_level[ell]
                    tcx = np.ascontiguousarray(self._cx[b0:b1], dtype=np.float64)
                    tcy = np.ascontiguousarray(self._cy[b0:b1], dtype=np.float64)
                    rc = lib.eval_list4_p2l_grouped_2d_c(
                        g_tl.size,
                        g_tl,
                        g_ptr,
                        p_ss,
                        p_se,
                        tcx,
                        tcy,
                        self._sx_ord,
                        self._sy_ord,
                        1 if has_chg else 0,
                        cr_ord,
                        ci_ord,
                        1 if has_dip else 0,
                        pxr_ord,
                        pxi_ord,
                        pyr_ord,
                        pyi_ord,
                        kr,
                        ki,
                        op.rscale,
                        op.p,
                        nt,
                        lr,
                        li,
                    )
                    if rc != 0:
                        raise MemoryError("AOT List-4 P2L allocation failed")
                    list4_s += time.perf_counter() - tl4

                lt_loc, t_starts, t_ends, bcx, bcy = self._level_leaves_tgt[ell]
                if lt_loc.size > 0:
                    tlp = time.perf_counter()
                    rc = lib.eval_l2p_level_2d_c(
                        lt_loc.size,
                        lt_loc,
                        t_starts,
                        t_ends,
                        bcx,
                        bcy,
                        self._tx_ord,
                        self._ty_ord,
                        kr,
                        ki,
                        op.rscale,
                        op.p,
                        pg,
                        nt,
                        lr,
                        li,
                        pot_r,
                        pot_i,
                        gx_r,
                        gx_i,
                        gy_r,
                        gy_i,
                    )
                    if rc != 0:
                        raise MemoryError("AOT L2P allocation failed")
                    l2p_s += time.perf_counter() - tlp

                if ell < self._max_level:
                    td0 = time.perf_counter()
                    if op.is_high:
                        if ell in ws["l2l_hi_steps"]:
                            for (
                                b_pack,
                                ifft_args,
                                b_shmul,
                                fft_args,
                                b_unp,
                            ) in ws["l2l_hi_steps"][ell]:
                                b_pack()
                                np_c, p_sig_c, sp_r, sp_i, ls_r, ls_i = ifft_args
                                rc = lib.fft_235_batch_2d_c(
                                    np_c, p_sig_c, sp_r, sp_i, ls_r, ls_i, 1, nt
                                )
                                if rc != 0:
                                    raise MemoryError(
                                        "AOT high-freq L2L IFFT failed"
                                    )
                                b_shmul()
                                n_pairs, p_sig_c2, sh_r, sh_i = fft_args
                                rc = lib.fft_235_batch_2d_c(
                                    n_pairs,
                                    p_sig_c2,
                                    sh_r,
                                    sh_i,
                                    sh_r,
                                    sh_i,
                                    -1,
                                    nt,
                                )
                                if rc != 0:
                                    raise MemoryError(
                                        "AOT high-freq L2L FFT failed"
                                    )
                                b_unp()
                    elif ell in ws["l2l_low_fn"]:
                        ws["l2l_low_fn"][ell]()
                    downward_s += time.perf_counter() - td0
        elif self._max_level >= 2:
            # Compact local expansions l_modes[ell] stored as (n_lvl, 2*p+1)
            l_modes_r: dict[int, np.ndarray] = {}
            l_modes_i: dict[int, np.ndarray] = {}

            # Child compact multipole modes carried one level up
            m_child_r: np.ndarray | None = None
            m_child_i: np.ndarray | None = None
            m_child_bytes = 0

            # ===== UPWARD + M2L + LIST-3 STREAMING (ell = max_level .. 2) =====
            for ell in range(self._max_level, 1, -1):
                op = self._level_ops[ell]
                b0, b1 = int(self._lvl_start[ell]), int(self._lvl_end[ell])
                n_lvl = b1 - b0
                nterms = 2 * op.p + 1
                m_bytes = 2 * n_lvl * nterms * 8

                lr = np.zeros((n_lvl, nterms), dtype=np.float64)
                li = np.zeros((n_lvl, nterms), dtype=np.float64)
                _track_add(m_bytes)
                l_modes_r[ell] = lr
                l_modes_i[ell] = li

                if op.is_high:
                    p_sig = op.P_sig
                    s_bytes = 2 * n_lvl * p_sig * 8
                    sr = np.zeros((n_lvl, p_sig), dtype=np.float64)
                    si = np.zeros((n_lvl, p_sig), dtype=np.float64)
                    _track_add(s_bytes)

                    # (a) Child M2M into signature buffer (low->high and high->high)
                    if (
                        ell < self._max_level
                        and m_child_r is not None
                        and m_child_i is not None
                    ):
                        tu0 = time.perf_counter()
                        op_c = self._level_ops[ell + 1]
                        pc_loc = self._parent_children_loc[ell]
                        assert (
                            op.shift_up_r is not None and op.shift_up_i is not None
                        )
                        if lib is not None:
                            from volumential.fmm._wideband_2d_kernels import (
                                native_c_wideband_2d_kernel,
                            )

                            if op.m2m_hi_chunks:
                                assert (
                                    op.m2m_pack_bins is not None
                                    and op.m2m_pack_sc_r is not None
                                    and op.m2m_pack_sc_i is not None
                                )
                                for (
                                    pb0,
                                    pb1,
                                    ch_slice,
                                    slots_rows,
                                    quads_rows,
                                ) in op.m2m_hi_chunks:
                                    n_sl = ch_slice.size
                                    use_par = par_flag and (n_sl * p_sig >= 262144)
                                    k_pack = native_c_wideband_2d_kernel(
                                        "pack_bessel_to_spec",
                                        "<c16",
                                        parallel=use_par,
                                    )
                                    k_shacc = native_c_wideband_2d_kernel(
                                        "m2m_shift_accum",
                                        "<c16",
                                        parallel=use_par,
                                    )
                                    spec_r = np.empty(
                                        (n_sl, p_sig), dtype=np.float64
                                    )
                                    spec_i = np.empty(
                                        (n_sl, p_sig), dtype=np.float64
                                    )
                                    csig_r = np.empty(
                                        (n_sl, p_sig), dtype=np.float64
                                    )
                                    csig_i = np.empty(
                                        (n_sl, p_sig), dtype=np.float64
                                    )
                                    k_pack(
                                        src_boxes=ch_slice,
                                        mode_bins=op.m2m_pack_bins,
                                        mode_scale_re=op.m2m_pack_sc_r,
                                        mode_scale_im=op.m2m_pack_sc_i,
                                        m_in_re=m_child_r,
                                        m_in_im=m_child_i,
                                        spec_re=spec_r,
                                        spec_im=spec_i,
                                    )
                                    rc = lib.fft_235_batch_2d_c(
                                        n_sl,
                                        p_sig,
                                        spec_r,
                                        spec_i,
                                        csig_r,
                                        csig_i,
                                        1,
                                        nt,
                                    )
                                    if rc != 0:
                                        raise MemoryError(
                                            "AOT high-freq M2M FFT failed"
                                        )
                                    k_shacc(
                                        child_slot=slots_rows,
                                        child_quad=quads_rows,
                                        shift_up_re=op.shift_up_r,
                                        shift_up_im=op.shift_up_i,
                                        child_sig_re=csig_r,
                                        child_sig_im=csig_i,
                                        parent_sig_re=sr[pb0:pb1],
                                        parent_sig_im=si[pb0:pb1],
                                    )
                        else:
                            mc = m_child_r + 1j * m_child_i
                            ns_c = np.arange(-op_c.p, op_c.p + 1, dtype=np.int32)
                            rot_c = np.array([1.0, 1.0j, -1.0, -1.0j])[(-ns_c) & 3]
                            sc_c = (op_c.rscale ** np.abs(ns_c)) * rot_c
                            bins_c = np.where(ns_c >= 0, ns_c, p_sig + ns_c)
                            sh_up = op.shift_up_r + 1j * op.shift_up_i
                            sc_acc = np.zeros((n_lvl, p_sig), dtype=np.complex128)
                            for q in range(4):
                                ch_q = pc_loc[:, q]
                                valid = ch_q >= 0
                                if not np.any(valid):
                                    continue
                                spec = np.zeros(
                                    (int(np.sum(valid)), p_sig), dtype=np.complex128
                                )
                                spec[:, bins_c] = mc[ch_q[valid]] * sc_c[None, :]
                                sc_acc[valid] += (
                                    np.fft.ifft(spec, axis=1) * float(p_sig)
                                ) * sh_up[q][None, :]
                            sr += sc_acc.real
                            si += sc_acc.imag
                        upward_s += time.perf_counter() - tu0
                        m_child_r = None
                        m_child_i = None
                        _track_sub(m_child_bytes)
                        m_child_bytes = 0

                    # (b) Leaf P2M at this high-freq level -> M2S -> add into sr/si
                    ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
                    if ls_loc.size > 0:
                        tp0 = time.perf_counter()
                        mr_tmp = np.zeros((n_lvl, nterms), dtype=np.float64)
                        mi_tmp = np.zeros((n_lvl, nterms), dtype=np.float64)
                        if lib is not None:
                            from volumential.fmm._wideband_2d_kernels import (
                                native_c_wideband_2d_kernel,
                            )

                            rc = lib.eval_p2m_level_2d_c(
                                ls_loc.size,
                                ls_loc,
                                s_starts,
                                s_ends,
                                bcx,
                                bcy,
                                self._sx_ord,
                                self._sy_ord,
                                1 if has_chg else 0,
                                cr_ord,
                                ci_ord,
                                1 if has_dip else 0,
                                pxr_ord,
                                pxi_ord,
                                pyr_ord,
                                pyi_ord,
                                kr,
                                ki,
                                op.rscale,
                                op.p,
                                nt,
                                mr_tmp,
                                mi_tmp,
                            )
                            if rc != 0:
                                raise MemoryError("AOT P2M allocation failed")
                            assert (
                                op.pack_bins is not None
                                and op.pack_sc_r is not None
                                and op.pack_sc_i is not None
                            )
                            k_pack = native_c_wideband_2d_kernel(
                                "pack_bessel_to_spec", "<c16", parallel=par_flag
                            )
                            k_sadd = native_c_wideband_2d_kernel(
                                "s_sig_add_indexed", "<c16", parallel=par_flag
                            )
                            ch_sz = max(
                                1,
                                min(
                                    ls_loc.size,
                                    _SIG_CHUNK_BYTES // max(16 * p_sig, 1),
                                ),
                            )
                            for i0 in range(0, ls_loc.size, ch_sz):
                                i1 = min(ls_loc.size, i0 + ch_sz)
                                sub_loc = np.ascontiguousarray(
                                    ls_loc[i0:i1], dtype=np.int32
                                )
                                nb_c = i1 - i0
                                spec_r = np.empty((nb_c, p_sig), dtype=np.float64)
                                spec_i = np.empty((nb_c, p_sig), dtype=np.float64)
                                out_r = np.empty((nb_c, p_sig), dtype=np.float64)
                                out_i = np.empty((nb_c, p_sig), dtype=np.float64)
                                k_pack(
                                    src_boxes=sub_loc,
                                    mode_bins=op.pack_bins,
                                    mode_scale_re=op.pack_sc_r,
                                    mode_scale_im=op.pack_sc_i,
                                    m_in_re=mr_tmp,
                                    m_in_im=mi_tmp,
                                    spec_re=spec_r,
                                    spec_im=spec_i,
                                )
                                rc = lib.fft_235_batch_2d_c(
                                    nb_c,
                                    p_sig,
                                    spec_r,
                                    spec_i,
                                    out_r,
                                    out_i,
                                    1,
                                    nt,
                                )
                                if rc != 0:
                                    raise MemoryError("AOT M2S FFT failed")
                                k_sadd(
                                    dst_boxes=sub_loc,
                                    add_sig_re=out_r,
                                    add_sig_im=out_i,
                                    dst_sig_re=sr,
                                    dst_sig_im=si,
                                )
                        else:
                            m_tmp = np.zeros((n_lvl, nterms), dtype=np.complex128)
                            self._p2m_level_numpy(
                                ell,
                                op,
                                has_chg,
                                chg_ord,
                                has_dip,
                                px_ord,
                                py_ord,
                                m_tmp,
                            )
                            ns = np.arange(-op.p, op.p + 1, dtype=np.int32)
                            rot = np.array([1.0, 1.0j, -1.0, -1.0j])[(-ns) & 3]
                            bins = np.where(ns >= 0, ns, p_sig + ns)
                            spec = np.zeros(
                                (ls_loc.size, p_sig), dtype=np.complex128
                            )
                            spec[:, bins] = m_tmp[ls_loc] * rot[None, :]
                            s_add = np.fft.ifft(spec, axis=1) * float(p_sig)
                            sr[ls_loc] += s_add.real
                            si[ls_loc] += s_add.imag
                        p2m_s += time.perf_counter() - tp0

                    # (c) High-frequency Rokhlin diagonal M2L
                    tm0 = time.perf_counter()
                    l2_ptr, l2_sl, l2_oid = self._l2_by_level.get(
                        ell,
                        (
                            np.zeros(n_lvl + 1, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                        ),
                    )
                    if l2_sl.size > 0:
                        assert op.T_high_r is not None and op.T_high_i is not None
                        if lib is not None:
                            from volumential.fmm._wideband_2d_kernels import (
                                D4_QUADRANT_MAP,
                                native_c_wideband_2d_kernel,
                            )

                            assert (
                                op.T14_r is not None
                                and op.T14_i is not None
                                and op.unpack_bins is not None
                                and op.unpack_sc_r is not None
                                and op.unpack_sc_i is not None
                            )
                            q_sig = p_sig // 4
                            sr_q = sr.reshape(n_lvl, 4, q_sig)
                            si_q = si.reshape(n_lvl, 4, q_sig)
                            for (
                                cb0,
                                cb1,
                                n_edges_c,
                                src_rows,
                                tr_rows,
                                rq_rows,
                                dst_b,
                            ) in op.m2l_d4_chunks:
                                nb_c = cb1 - cb0
                                use_par_d4 = par_flag and (
                                    nb_c >= 4 and n_edges_c * p_sig >= 32768
                                )
                                use_par_u = par_flag and (nb_c * nterms >= 262144)
                                k_d4 = native_c_wideband_2d_kernel(
                                    "m2l_high_d4", "<c16", parallel=use_par_d4
                                )
                                k_unp = native_c_wideband_2d_kernel(
                                    "unpack_spec_add_bessel",
                                    "<c16",
                                    parallel=use_par_u,
                                )
                                lsig_r = np.empty(
                                    (nb_c, 4, q_sig), dtype=np.float64
                                )
                                lsig_i = np.empty(
                                    (nb_c, 4, q_sig), dtype=np.float64
                                )
                                k_d4(
                                    l2_src=src_rows,
                                    l2_trow=tr_rows,
                                    l2_rotq=rq_rows,
                                    q_map=D4_QUADRANT_MAP,
                                    t14_re=op.T14_r,
                                    t14_im=op.T14_i,
                                    s_sig_re=sr_q,
                                    s_sig_im=si_q,
                                    l_sig_re=lsig_r,
                                    l_sig_im=lsig_i,
                                )
                                spec_r = np.empty((nb_c, p_sig), dtype=np.float64)
                                spec_i = np.empty((nb_c, p_sig), dtype=np.float64)
                                rc = lib.fft_235_batch_2d_c(
                                    nb_c,
                                    p_sig,
                                    lsig_r.reshape(nb_c, p_sig),
                                    lsig_i.reshape(nb_c, p_sig),
                                    spec_r,
                                    spec_i,
                                    -1,
                                    nt,
                                )
                                if rc != 0:
                                    raise MemoryError("AOT high-freq M2L FFT failed")
                                k_unp(
                                    dst_boxes=dst_b,
                                    mode_bins=op.unpack_bins,
                                    mode_scale_re=op.unpack_sc_r,
                                    mode_scale_im=op.unpack_sc_i,
                                    spec_re=spec_r,
                                    spec_im=spec_i,
                                    out_re=lr,
                                    out_im=li,
                                )
                        else:
                            t7 = op.T_high_r + 1j * op.T_high_i
                            q_step = p_sig // 4
                            js = np.arange(p_sig, dtype=np.int32)
                            t_cache: dict[int, np.ndarray] = {}
                            s_c = sr + 1j * si
                            ns = np.arange(-op.p, op.p + 1, dtype=np.int32)
                            rot_p = np.array([1.0, 1.0j, -1.0, -1.0j])[ns & 3]
                            bins = np.where(ns >= 0, ns, p_sig + ns)
                            for b_loc in range(n_lvl):
                                e0, e1 = int(l2_ptr[b_loc]), int(l2_ptr[b_loc + 1])
                                if e0 >= e1:
                                    continue
                                lsig = np.zeros(p_sig, dtype=np.complex128)
                                for e in range(e0, e1):
                                    oid = int(l2_oid[e])
                                    t_vec = t_cache.get(oid)
                                    if t_vec is None:
                                        b7 = int(_L2_OFF_BASE[oid])
                                        flip = int(_L2_OFF_FLIP[oid])
                                        sh = int(_L2_OFF_ROTQ[oid]) * q_step
                                        idx_t = (
                                            (sh - js) % p_sig
                                            if flip
                                            else (js - sh) % p_sig
                                        )
                                        t_vec = t7[b7, idx_t]
                                        t_cache[oid] = t_vec
                                    lsig += t_vec * s_c[l2_sl[e]]
                                spec = np.fft.fft(lsig) / float(p_sig)
                                lm = rot_p * spec[bins]
                                lr[b_loc] += lm.real
                                li[b_loc] += lm.imag
                    m2l_s += time.perf_counter() - tm0

                    # (d) Extract compact m_cur if parent or List-3 needs it
                    need_m_cur = (ell > 2) or (ell in self._l3_by_src_level)
                    if need_m_cur:
                        mr_cur = np.zeros((n_lvl, nterms), dtype=np.float64)
                        mi_cur = np.zeros((n_lvl, nterms), dtype=np.float64)
                        _track_add(m_bytes)
                        tu1 = time.perf_counter()
                        has_src = self._level_has_src[ell]
                        if lib is not None:
                            from volumential.fmm._wideband_2d_kernels import (
                                native_c_wideband_2d_kernel,
                            )

                            active = np.flatnonzero(has_src).astype(np.int32)
                            if active.size > 0:
                                assert (
                                    op.unpack_bins is not None
                                    and op.unpack_sc_r is not None
                                    and op.unpack_sc_i is not None
                                )
                                k_unp = native_c_wideband_2d_kernel(
                                    "unpack_spec_add_bessel",
                                    "<c16",
                                    parallel=par_flag,
                                )
                                ch_sz = max(
                                    1,
                                    min(
                                        active.size,
                                        _SIG_CHUNK_BYTES // max(16 * p_sig, 1),
                                    ),
                                )
                                for i0 in range(0, active.size, ch_sz):
                                    i1 = min(active.size, i0 + ch_sz)
                                    sub_act = np.ascontiguousarray(
                                        active[i0:i1], dtype=np.int32
                                    )
                                    nb_c = i1 - i0
                                    in_r = np.ascontiguousarray(
                                        sr[sub_act], dtype=np.float64
                                    )
                                    in_i = np.ascontiguousarray(
                                        si[sub_act], dtype=np.float64
                                    )
                                    spec_r = np.empty(
                                        (nb_c, p_sig), dtype=np.float64
                                    )
                                    spec_i = np.empty(
                                        (nb_c, p_sig), dtype=np.float64
                                    )
                                    rc = lib.fft_235_batch_2d_c(
                                        nb_c,
                                        p_sig,
                                        in_r,
                                        in_i,
                                        spec_r,
                                        spec_i,
                                        -1,
                                        nt,
                                    )
                                    if rc != 0:
                                        raise MemoryError("AOT S2M FFT failed")
                                    k_unp(
                                        dst_boxes=sub_act,
                                        mode_bins=op.unpack_bins,
                                        mode_scale_re=op.unpack_sc_r,
                                        mode_scale_im=op.unpack_sc_i,
                                        spec_re=spec_r,
                                        spec_im=spec_i,
                                        out_re=mr_cur,
                                        out_im=mi_cur,
                                    )
                        else:
                            s_c = sr + 1j * si
                            ns = np.arange(-op.p, op.p + 1, dtype=np.int32)
                            rot_p = np.array([1.0, 1.0j, -1.0, -1.0j])[ns & 3]
                            bins = np.where(ns >= 0, ns, p_sig + ns)
                            active = np.flatnonzero(has_src)
                            if active.size > 0:
                                spec = np.fft.fft(s_c[active], axis=1) / float(p_sig)
                                mc = spec[:, bins] * rot_p[None, :]
                                mr_cur[active] = mc.real
                                mi_cur[active] = mc.imag
                        upward_s += time.perf_counter() - tu1
                    else:
                        mr_cur = None
                        mi_cur = None

                    del sr, si
                    _track_sub(s_bytes)

                    # (e) List-3 M2P for source boxes at this level
                    if (
                        ell in self._l3_by_src_level
                        and mr_cur is not None
                        and mi_cur is not None
                    ):
                        tl3 = time.perf_counter()
                        if lib is not None:
                            g_ts, g_te, g_ptr, pair_sl = self._l3_by_src_level[ell]
                            scx = np.ascontiguousarray(
                                self._cx[b0:b1], dtype=np.float64
                            )
                            scy = np.ascontiguousarray(
                                self._cy[b0:b1], dtype=np.float64
                            )
                            rc = lib.eval_list3_m2p_grouped_2d_c(
                                g_ts.size,
                                g_ts,
                                g_te,
                                g_ptr,
                                pair_sl,
                                scx,
                                scy,
                                self._tx_ord,
                                self._ty_ord,
                                kr,
                                ki,
                                op.rscale,
                                op.p,
                                pg,
                                nt,
                                mr_cur,
                                mi_cur,
                                pot_r,
                                pot_i,
                                gx_r,
                                gx_i,
                                gy_r,
                                gy_i,
                            )
                            if rc != 0:
                                raise MemoryError("AOT List-3 M2P failed")
                        else:
                            pot_c = pot_r + 1j * pot_i
                            gx_c = (gx_r + 1j * gx_i) if pg == 2 else None
                            gy_c = (gy_r + 1j * gy_i) if pg == 2 else None
                            self._list3_m2p_level_numpy(
                                ell, op, mr_cur + 1j * mi_cur, pg, pot_c, gx_c, gy_c
                            )
                            pot_r[:] = pot_c.real
                            pot_i[:] = pot_c.imag
                            if pg == 2 and gx_c is not None and gy_c is not None:
                                gx_r[:] = gx_c.real
                                gx_i[:] = gx_c.imag
                                gy_r[:] = gy_c.real
                                gy_i[:] = gy_c.imag
                        list3_s += time.perf_counter() - tl3

                    if ell > 2:
                        m_child_r, m_child_i = mr_cur, mi_cur
                        m_child_bytes = m_bytes
                    elif mr_cur is not None:
                        del mr_cur, mi_cur
                        _track_sub(m_bytes)
                else:
                    # Low-frequency Bessel/Hankel level
                    mr_cur = np.zeros((n_lvl, nterms), dtype=np.float64)
                    mi_cur = np.zeros((n_lvl, nterms), dtype=np.float64)
                    _track_add(m_bytes)

                    # (a) Leaf P2M
                    ls_loc, s_starts, s_ends, bcx, bcy = self._level_leaves_src[ell]
                    if ls_loc.size > 0:
                        tp0 = time.perf_counter()
                        if lib is not None:
                            rc = lib.eval_p2m_level_2d_c(
                                ls_loc.size,
                                ls_loc,
                                s_starts,
                                s_ends,
                                bcx,
                                bcy,
                                self._sx_ord,
                                self._sy_ord,
                                1 if has_chg else 0,
                                cr_ord,
                                ci_ord,
                                1 if has_dip else 0,
                                pxr_ord,
                                pxi_ord,
                                pyr_ord,
                                pyi_ord,
                                kr,
                                ki,
                                op.rscale,
                                op.p,
                                nt,
                                mr_cur,
                                mi_cur,
                            )
                            if rc != 0:
                                raise MemoryError("AOT P2M allocation failed")
                        else:
                            m_c = mr_cur + 1j * mi_cur
                            self._p2m_level_numpy(
                                ell,
                                op,
                                has_chg,
                                chg_ord,
                                has_dip,
                                px_ord,
                                py_ord,
                                m_c,
                            )
                            mr_cur[:] = m_c.real
                            mi_cur[:] = m_c.imag
                        p2m_s += time.perf_counter() - tp0

                    # (b) Child M2M (low-to-low Graf)
                    if (
                        ell < self._max_level
                        and m_child_r is not None
                        and m_child_i is not None
                    ):
                        tu0 = time.perf_counter()
                        op_c = self._level_ops[ell + 1]
                        pc_loc = self._parent_children_loc[ell]
                        assert op.m2m_low_r is not None and op.m2m_low_i is not None
                        if lib is not None:
                            from volumential.fmm._wideband_2d_kernels import (
                                native_c_wideband_2d_kernel,
                            )

                            pc_ptr, pc_child, pc_quad = self._m2m_csr_by_level[ell]
                            if self._lib is not None and pc_child.size > 0:
                                assert (
                                    op.m2m_low_t_r is not None
                                    and op.m2m_low_t_i is not None
                                )
                                use_par = par_flag and (
                                    n_lvl >= 8
                                    and pc_child.size * nterms * (2 * op_c.p + 1)
                                    >= 65536
                                )
                                k_m2m = native_c_wideband_2d_kernel(
                                    "m2m_low", "<c16", parallel=use_par
                                )
                                k_m2m(
                                    child_loc=_rows(pc_child, offsets=pc_ptr),
                                    child_quad=_rows(pc_quad, offsets=pc_ptr),
                                    mat_t_re=op.m2m_low_t_r,
                                    mat_t_im=op.m2m_low_t_i,
                                    mc_re=m_child_r,
                                    mc_im=m_child_i,
                                    mp_re=mr_cur,
                                    mp_im=mi_cur,
                                )
                        else:
                            mc = m_child_r + 1j * m_child_i
                            mats = op.m2m_low_r + 1j * op.m2m_low_i
                            mp = mr_cur + 1j * mi_cur
                            for q in range(4):
                                ch_q = pc_loc[:, q]
                                valid = ch_q >= 0
                                if np.any(valid):
                                    mp[valid] += mc[ch_q[valid]] @ mats[q].T
                            mr_cur[:] = mp.real
                            mi_cur[:] = mp.imag
                        upward_s += time.perf_counter() - tu0
                        m_child_r = None
                        m_child_i = None
                        _track_sub(m_child_bytes)
                        m_child_bytes = 0

                    # (c) Low-frequency Graf M2L
                    tm0 = time.perf_counter()
                    l2_ptr, l2_sl, l2_oid = self._l2_by_level.get(
                        ell,
                        (
                            np.zeros(n_lvl + 1, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                            np.empty(0, dtype=np.int32),
                        ),
                    )
                    if l2_sl.size > 0:
                        assert op.m2l_low_r is not None and op.m2l_low_i is not None
                        if lib is not None:
                            from volumential.fmm._wideband_2d_kernels import (
                                native_c_wideband_2d_kernel,
                            )

                            assert (
                                op.m2l_low_t_r is not None
                                and op.m2l_low_t_i is not None
                            )
                            l2_ptr64, l2_sl_ro, _, _ = self._l2_d4_by_level[ell]
                            use_par = par_flag and (
                                n_lvl >= 8
                                and l2_sl_ro.size * nterms * nterms >= 65536
                            )
                            k_m2l = native_c_wideband_2d_kernel(
                                "m2l_low", "<c16", parallel=use_par
                            )
                            k_m2l(
                                l2_src=_rows(l2_sl_ro, offsets=l2_ptr64),
                                l2_oid=_rows(l2_oid, offsets=l2_ptr64),
                                mat_t_re=op.m2l_low_t_r,
                                mat_t_im=op.m2l_low_t_i,
                                m_in_re=mr_cur,
                                m_in_im=mi_cur,
                                l_out_re=lr,
                                l_out_im=li,
                            )
                        else:
                            m_c = mr_cur + 1j * mi_cur
                            mats = op.m2l_low_r + 1j * op.m2l_low_i
                            l_c = lr + 1j * li
                            for b_loc in range(n_lvl):
                                e0, e1 = int(l2_ptr[b_loc]), int(l2_ptr[b_loc + 1])
                                for e in range(e0, e1):
                                    l_c[b_loc] += mats[l2_oid[e]] @ m_c[l2_sl[e]]
                            lr[:] = l_c.real
                            li[:] = l_c.imag
                    m2l_s += time.perf_counter() - tm0

                    # (d) List-3 M2P for source boxes at this level
                    if ell in self._l3_by_src_level:
                        tl3 = time.perf_counter()
                        if lib is not None:
                            g_ts, g_te, g_ptr, pair_sl = self._l3_by_src_level[ell]
                            scx = np.ascontiguousarray(
                                self._cx[b0:b1], dtype=np.float64
                            )
                            scy = np.ascontiguousarray(
                                self._cy[b0:b1], dtype=np.float64
                            )
                            rc = lib.eval_list3_m2p_grouped_2d_c(
                                g_ts.size,
                                g_ts,
                                g_te,
                                g_ptr,
                                pair_sl,
                                scx,
                                scy,
                                self._tx_ord,
                                self._ty_ord,
                                kr,
                                ki,
                                op.rscale,
                                op.p,
                                pg,
                                nt,
                                mr_cur,
                                mi_cur,
                                pot_r,
                                pot_i,
                                gx_r,
                                gx_i,
                                gy_r,
                                gy_i,
                            )
                            if rc != 0:
                                raise MemoryError("AOT List-3 M2P failed")
                        else:
                            pot_c = pot_r + 1j * pot_i
                            gx_c = (gx_r + 1j * gx_i) if pg == 2 else None
                            gy_c = (gy_r + 1j * gy_i) if pg == 2 else None
                            self._list3_m2p_level_numpy(
                                ell, op, mr_cur + 1j * mi_cur, pg, pot_c, gx_c, gy_c
                            )
                            pot_r[:] = pot_c.real
                            pot_i[:] = pot_c.imag
                            if pg == 2 and gx_c is not None and gy_c is not None:
                                gx_r[:] = gx_c.real
                                gx_i[:] = gx_c.imag
                                gy_r[:] = gy_c.real
                                gy_i[:] = gy_c.imag
                        list3_s += time.perf_counter() - tl3

                    if ell > 2:
                        m_child_r, m_child_i = mr_cur, mi_cur
                        m_child_bytes = m_bytes
                    else:
                        del mr_cur, mi_cur
                        _track_sub(m_bytes)

            # ===== DOWNWARD + LIST-4 + L2P STREAMING (ell = 2 .. max_level) =====
            for ell in range(2, self._max_level + 1):
                op = self._level_ops[ell]
                b0, b1 = int(self._lvl_start[ell]), int(self._lvl_end[ell])
                n_lvl = b1 - b0
                nterms = 2 * op.p + 1
                m_bytes = 2 * n_lvl * nterms * 8
                lr = l_modes_r[ell]
                li = l_modes_i[ell]

                # (a) List-4 P2L into l_modes[ell]
                if ell in self._l4_by_tgt_level:
                    tl4 = time.perf_counter()
                    if lib is not None:
                        g_tl, g_ptr, p_ss, p_se = self._l4_by_tgt_level[ell]
                        tcx = np.ascontiguousarray(self._cx[b0:b1], dtype=np.float64)
                        tcy = np.ascontiguousarray(self._cy[b0:b1], dtype=np.float64)
                        rc = lib.eval_list4_p2l_grouped_2d_c(
                            g_tl.size,
                            g_tl,
                            g_ptr,
                            p_ss,
                            p_se,
                            tcx,
                            tcy,
                            self._sx_ord,
                            self._sy_ord,
                            1 if has_chg else 0,
                            cr_ord,
                            ci_ord,
                            1 if has_dip else 0,
                            pxr_ord,
                            pxi_ord,
                            pyr_ord,
                            pyi_ord,
                            kr,
                            ki,
                            op.rscale,
                            op.p,
                            nt,
                            lr,
                            li,
                        )
                        if rc != 0:
                            raise MemoryError("AOT List-4 P2L allocation failed")
                    else:
                        l_c = lr + 1j * li
                        self._list4_p2l_level_numpy(
                            ell, op, has_chg, chg_ord, has_dip, px_ord, py_ord, l_c
                        )
                        lr[:] = l_c.real
                        li[:] = l_c.imag
                    list4_s += time.perf_counter() - tl4

                # (b) Leaf L2P at level ell
                lt_loc, t_starts, t_ends, bcx, bcy = self._level_leaves_tgt[ell]
                if lt_loc.size > 0:
                    tlp = time.perf_counter()
                    if lib is not None:
                        rc = lib.eval_l2p_level_2d_c(
                            lt_loc.size,
                            lt_loc,
                            t_starts,
                            t_ends,
                            bcx,
                            bcy,
                            self._tx_ord,
                            self._ty_ord,
                            kr,
                            ki,
                            op.rscale,
                            op.p,
                            pg,
                            nt,
                            lr,
                            li,
                            pot_r,
                            pot_i,
                            gx_r,
                            gx_i,
                            gy_r,
                            gy_i,
                        )
                        if rc != 0:
                            raise MemoryError("AOT L2P allocation failed")
                    else:
                        pot_c = pot_r + 1j * pot_i
                        gx_c = (gx_r + 1j * gx_i) if pg == 2 else None
                        gy_c = (gy_r + 1j * gy_i) if pg == 2 else None
                        self._l2p_level_numpy(
                            ell, op, lr + 1j * li, pg, pot_c, gx_c, gy_c
                        )
                        pot_r[:] = pot_c.real
                        pot_i[:] = pot_c.imag
                        if pg == 2 and gx_c is not None and gy_c is not None:
                            gx_r[:] = gx_c.real
                            gx_i[:] = gx_c.imag
                            gy_r[:] = gy_c.real
                            gy_i[:] = gy_c.imag
                    l2p_s += time.perf_counter() - tlp

                # (c) L2L down to child level ell + 1
                if ell < self._max_level:
                    td0 = time.perf_counter()
                    op_c = self._level_ops[ell + 1]
                    lcr = l_modes_r[ell + 1]
                    lci = l_modes_i[ell + 1]
                    if op.is_high:
                        pc_loc = self._parent_children_loc[ell]
                        assert (
                            op.shift_dn_r is not None and op.shift_dn_i is not None
                        )
                        if lib is not None:
                            from volumential.fmm._wideband_2d_kernels import (
                                native_c_wideband_2d_kernel,
                            )

                            if op.l2l_hi_chunks:
                                assert (
                                    op.pack_bins is not None
                                    and op.pack_sc_r is not None
                                    and op.pack_sc_i is not None
                                    and op.l2l_unpack_bins is not None
                                    and op.l2l_unpack_sc_r is not None
                                    and op.l2l_unpack_sc_i is not None
                                )
                                p_sig_p = op.P_sig
                                for (
                                    p_sub,
                                    pair_p,
                                    pair_c,
                                    pair_q,
                                ) in op.l2l_hi_chunks:
                                    np_c = p_sub.size
                                    n_pairs = pair_c.size
                                    use_par_p = par_flag and (
                                        np_c * p_sig_p >= 262144
                                    )
                                    use_par_c = par_flag and (
                                        n_pairs * p_sig_p >= 262144
                                    )
                                    k_pack = native_c_wideband_2d_kernel(
                                        "pack_bessel_to_spec",
                                        "<c16",
                                        parallel=use_par_p,
                                    )
                                    k_shmul = native_c_wideband_2d_kernel(
                                        "l2l_shift_mul",
                                        "<c16",
                                        parallel=use_par_c,
                                    )
                                    k_unp = native_c_wideband_2d_kernel(
                                        "unpack_spec_add_bessel",
                                        "<c16",
                                        parallel=use_par_c,
                                    )
                                    spec_r = np.empty(
                                        (np_c, p_sig_p), dtype=np.float64
                                    )
                                    spec_i = np.empty(
                                        (np_c, p_sig_p), dtype=np.float64
                                    )
                                    lsig_r = np.empty(
                                        (np_c, p_sig_p), dtype=np.float64
                                    )
                                    lsig_i = np.empty(
                                        (np_c, p_sig_p), dtype=np.float64
                                    )
                                    k_pack(
                                        src_boxes=p_sub,
                                        mode_bins=op.pack_bins,
                                        mode_scale_re=op.pack_sc_r,
                                        mode_scale_im=op.pack_sc_i,
                                        m_in_re=lr,
                                        m_in_im=li,
                                        spec_re=spec_r,
                                        spec_im=spec_i,
                                    )
                                    rc = lib.fft_235_batch_2d_c(
                                        np_c,
                                        p_sig_p,
                                        spec_r,
                                        spec_i,
                                        lsig_r,
                                        lsig_i,
                                        1,
                                        nt,
                                    )
                                    if rc != 0:
                                        raise MemoryError(
                                            "AOT high-freq L2L IFFT failed"
                                        )
                                    sh_r = np.empty(
                                        (n_pairs, p_sig_p), dtype=np.float64
                                    )
                                    sh_i = np.empty(
                                        (n_pairs, p_sig_p), dtype=np.float64
                                    )
                                    k_shmul(
                                        pair_par=pair_p,
                                        pair_quad=pair_q,
                                        shift_dn_re=op.shift_dn_r,
                                        shift_dn_im=op.shift_dn_i,
                                        parent_sig_re=lsig_r,
                                        parent_sig_im=lsig_i,
                                        shifted_re=sh_r,
                                        shifted_im=sh_i,
                                    )
                                    rc = lib.fft_235_batch_2d_c(
                                        n_pairs,
                                        p_sig_p,
                                        sh_r,
                                        sh_i,
                                        sh_r,
                                        sh_i,
                                        -1,
                                        nt,
                                    )
                                    if rc != 0:
                                        raise MemoryError(
                                            "AOT high-freq L2L FFT failed"
                                        )
                                    k_unp(
                                        dst_boxes=pair_c,
                                        mode_bins=op.l2l_unpack_bins,
                                        mode_scale_re=op.l2l_unpack_sc_r,
                                        mode_scale_im=op.l2l_unpack_sc_i,
                                        spec_re=sh_r,
                                        spec_im=sh_i,
                                        out_re=lcr,
                                        out_im=lci,
                                    )
                        else:
                            lp = lr + 1j * li
                            p_sig_p = op.P_sig
                            ns_p = np.arange(-op.p, op.p + 1, dtype=np.int32)
                            rot_neg = np.array([1.0, 1.0j, -1.0, -1.0j])[(-ns_p) & 3]
                            bins_p = np.where(ns_p >= 0, ns_p, p_sig_p + ns_p)
                            ns_c = np.arange(-op_c.p, op_c.p + 1, dtype=np.int32)
                            rot_pos = np.array([1.0, 1.0j, -1.0, -1.0j])[ns_c & 3]
                            sc_c = (
                                (op_c.rscale ** np.abs(ns_c))
                                * rot_pos
                                / float(p_sig_p)
                            )
                            bins_c = np.where(ns_c >= 0, ns_c, p_sig_p + ns_c)
                            sh_dn = op.shift_dn_r + 1j * op.shift_dn_i
                            has_ch = np.any(pc_loc >= 0, axis=1)
                            p_ids = np.flatnonzero(has_ch)
                            if p_ids.size > 0:
                                spec_p = np.zeros(
                                    (p_ids.size, p_sig_p), dtype=np.complex128
                                )
                                spec_p[:, bins_p] = lp[p_ids] * rot_neg[None, :]
                                lsig_p = np.fft.ifft(spec_p, axis=1) * float(p_sig_p)
                                for q in range(4):
                                    ch_q = pc_loc[p_ids, q]
                                    valid = ch_q >= 0
                                    if not np.any(valid):
                                        continue
                                    shifted = lsig_p[valid] * sh_dn[q][None, :]
                                    spec_c = (
                                        np.fft.fft(shifted, axis=1)[:, bins_c]
                                        * sc_c[None, :]
                                    )
                                    lcr[ch_q[valid]] += spec_c.real
                                    lci[ch_q[valid]] += spec_c.imag
                    else:
                        par_loc, quad = self._child_parent_loc[ell + 1]
                        assert op.l2l_low_r is not None and op.l2l_low_i is not None
                        if lib is not None:
                            from volumential.fmm._wideband_2d_kernels import (
                                native_c_wideband_2d_kernel,
                            )

                            act_ch, act_par, act_quad = self._l2l_active_by_level[
                                ell + 1
                            ]
                            if act_ch.size > 0:
                                assert (
                                    op.l2l_low_t_r is not None
                                    and op.l2l_low_t_i is not None
                                )
                                use_par = par_flag and (
                                    act_ch.size >= 8
                                    and act_ch.size * nterms * (2 * op_c.p + 1)
                                    >= 65536
                                )
                                k_l2l = native_c_wideband_2d_kernel(
                                    "l2l_low", "<c16", parallel=use_par
                                )
                                k_l2l(
                                    child_ids=act_ch,
                                    child_parent=act_par,
                                    child_quad=act_quad,
                                    mat_t_re=op.l2l_low_t_r,
                                    mat_t_im=op.l2l_low_t_i,
                                    lp_re=lr,
                                    lp_im=li,
                                    lc_re=lcr,
                                    lc_im=lci,
                                )
                        else:
                            lp = lr + 1j * li
                            mats = op.l2l_low_r + 1j * op.l2l_low_i
                            lc = lcr + 1j * lci
                            for q in range(4):
                                mask = quad == q
                                if np.any(mask):
                                    lc[mask] += lp[par_loc[mask]] @ mats[q].T
                            lcr[:] = lc.real
                            lci[:] = lc.imag
                    downward_s += time.perf_counter() - td0

                del l_modes_r[ell], l_modes_i[ell]
                _track_sub(m_bytes)

        far_s = time.perf_counter() - t_far0

        # ---- 3. Apply Normalization & Scatter Back to Original Target Order ----
        pot_ord = (pot_r + 1j * pot_i) * self._alpha
        pot_out = np.empty(n_tgt, dtype=np.complex128)
        pot_out[self._tgt_perm] = pot_ord

        grad_out: np.ndarray | None = None
        if pg == 2:
            grad_out = np.empty((2, n_tgt), dtype=np.complex128)
            grad_out[0, self._tgt_perm] = (gx_r + 1j * gx_i) * self._alpha
            grad_out[1, self._tgt_perm] = (gy_r + 1j * gy_i) * self._alpha

        eval_s = time.perf_counter() - t_eval_start
        low_lvls = [ell for ell, op in self._level_ops.items() if not op.is_high]
        high_lvls = [ell for ell, op in self._level_ops.items() if op.is_high]
        crossover_lvl = max(high_lvls) if high_lvls else None

        return WidebandHelmholtz2DResult(
            potential=pot_out,
            grad=grad_out,
            timings={
                "tree_s": self._tree_s,
                "setup_s": self._setup_s,
                "near_s": near_s,
                "far_s": far_s,
                "p2m_s": p2m_s,
                "upward_s": upward_s,
                "m2l_s": m2l_s,
                "downward_s": downward_s,
                "l2p_s": l2p_s,
                "list3_s": list3_s,
                "list4_s": list4_s,
                "eval_s": eval_s,
                "total_s": self._tree_s + self._setup_s + eval_s,
            },
            stats={
                "n_src": self._n_src,
                "n_tgt": self._n_tgt,
                "n_boxes": self._n_boxes,
                "n_leaves": self._n_leaves,
                "max_level": self._max_level,
                "ncrit": self._ncrit,
                "n_low_levels": len(low_lvls),
                "n_high_levels": len(high_lvls),
                "crossover_level": crossover_lvl,
                "backend": self._backend,
                "num_threads": self._num_threads,
                "level_orders": {ell: op.p for ell, op in self._level_ops.items()},
                "level_sig_sizes": {
                    ell: op.P_sig
                    for ell, op in self._level_ops.items()
                    if op.is_high
                },
                "peak_far_bytes": peak_far_bytes,
            },
        )


# ---------------------------------------------------------------------------
# 7. Convenience Top-Level FMM & Compiled C99+OpenMP Direct Reference
# ---------------------------------------------------------------------------


def wideband_helmholtz_2d_fmm(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    tol: float = 1e-6,
    pg: int = 1,
    ncrit: int | None = None,
    max_level: int = 24,
    normalization: Helmholtz2DNormalization = "green",
    crossover_kh: float | None = None,
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout2D = "auto",
) -> WidebandHelmholtz2DResult:
    """One-shot 2D wideband Helmholtz FMM evaluation.

    Constructs a :class:`WidebandHelmholtz2DFMM` instance and immediately
    evaluates the requested charge/dipole potential (and optional gradient).

    Parameters
    ----------
    sources:
        2D source coordinates of shape ``(2, n_src)`` or ``(n_src, 2)``.
    charges:
        Optional complex charge strengths of shape ``(n_src,)``.
    targets:
        Optional 2D target coordinates of shape ``(2, n_tgt)`` or
        ``(n_tgt, 2)``. When ``None``, evaluates at ``sources`` excluding
        self-interactions.
    dipstr:
        Optional complex dipole strengths of shape ``(n_src,)``.
    dipvec:
        Optional real 2D dipole orientation vectors.
    dipoles:
        Optional complex 2D dipole vectors ``dipstr * dipvec``.
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    tol:
        Target relative accuracy tolerance.
    pg:
        Output flag (``1`` potential only, ``2`` potential and gradient).
    ncrit:
        Optional maximum leaf point capacity.
    max_level:
        Maximum quadtree depth.
    normalization:
        ``"green"`` (:math:`\\frac{i}{4} H_0^{(1)}(k r)`) or ``"hankel"``
        (:math:`H_0^{(1)}(k r)`).
    crossover_kh:
        Optional manual low-to-high frequency crossover threshold.
    use_native_c:
        Use the compiled C99+OpenMP backend when available.
    num_threads:
        Optional OpenMP thread count.
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"2xN"``, ``"Nx2"``).

    Returns
    -------
    WidebandHelmholtz2DResult
        Evaluated potentials, optional gradients, timings, and diagnostics.
    """
    cfg = WidebandHelmholtz2DConfig(
        k=k,
        tol=tol,
        ncrit=ncrit,
        max_level=max_level,
        normalization=normalization,
        crossover_kh=crossover_kh,
        use_native_c=use_native_c,
        num_threads=num_threads,
        points_layout=points_layout,
    )
    solver = WidebandHelmholtz2DFMM(sources, targets=targets, config=cfg)
    return solver.evaluate(
        charges=charges,
        dipstr=dipstr,
        dipvec=dipvec,
        dipoles=dipoles,
        pg=pg,
    )


def direct_helmholtz_2d(
    sources: np.ndarray,
    charges: np.ndarray | None = None,
    *,
    targets: np.ndarray | None = None,
    dipstr: np.ndarray | None = None,
    dipvec: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex = 1.0,
    pg: int = 1,
    normalization: Helmholtz2DNormalization = "green",
    use_native_c: bool = True,
    num_threads: int | None = None,
    points_layout: PointsLayout2D = "auto",
    target_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate the exact 2D Helmholtz direct sum via compiled C99+OpenMP or NumPy.

    Parameters
    ----------
    sources:
        2D source coordinates of shape ``(2, n_src)`` or ``(n_src, 2)``.
    charges:
        Optional complex charge strengths of shape ``(n_src,)``.
    targets:
        Optional 2D target coordinates. When ``None``, evaluates at
        ``sources`` with self-interactions excluded.
    dipstr:
        Optional complex dipole strengths of shape ``(n_src,)``.
    dipvec:
        Optional real 2D dipole orientation vectors.
    dipoles:
        Optional complex 2D dipole vectors ``dipstr * dipvec``.
    k:
        Helmholtz wavenumber (real positive or complex with ``Im(k) >= 0``).
    pg:
        Output flag (``1`` potential only, ``2`` potential and gradient).
    normalization:
        ``"green"`` (:math:`\\frac{i}{4} H_0^{(1)}(k r)`) or ``"hankel"``.
    use_native_c:
        Use the compiled C99+OpenMP direct summation kernel when available.
    num_threads:
        Optional OpenMP thread count.
    points_layout:
        Coordinate array layout selector (``"auto"``, ``"2xN"``, ``"Nx2"``).
    target_indices:
        Optional 1D integer array of target indices to evaluate (useful for
        fast accuracy verification on large point clouds).

    Returns
    -------
    tuple[np.ndarray, np.ndarray | None]
        ``(potential, grad)`` evaluated at all targets (or the subset
        selected by ``target_indices``).
    """
    if pg not in (1, 2):
        raise ValueError(f"pg must be 1 or 2, got {pg!r}")
    kc = complex(k)
    if abs(kc) == 0.0:
        raise ValueError("k must be nonzero")
    alpha = (0.25j) if normalization == "green" else (1.0 + 0.0j)

    sx, sy = _normalize_points_2d(sources, points_layout, "sources")
    n_src = int(sx.shape[0])
    if targets is None:
        same_src_tgt = True
        tx_full, ty_full = sx, sy
        n_tgt_full = n_src
    else:
        same_src_tgt = False
        tx_full, ty_full = _normalize_points_2d(targets, points_layout, "targets")
        n_tgt_full = int(tx_full.shape[0])

    if target_indices is not None:
        tidx = np.ascontiguousarray(
            np.asarray(target_indices, dtype=np.int32).ravel()
        )
        tx = np.ascontiguousarray(tx_full[tidx], dtype=np.float64)
        ty = np.ascontiguousarray(ty_full[tidx], dtype=np.float64)
        self_skip = tidx if same_src_tgt else None
    else:
        tx, ty = tx_full, ty_full
        self_skip = np.arange(n_tgt_full, dtype=np.int32) if same_src_tgt else None
    n_eval = int(tx.shape[0])

    has_chg = charges is not None
    dip_norm = _normalize_dipoles_2d(n_src, dipstr, dipvec, dipoles, points_layout)
    has_dip = dip_norm is not None
    if not has_chg and not has_dip:
        raise ValueError("At least one of 'charges' or dipoles must be provided.")

    if has_chg:
        chg_arr = np.asarray(charges, dtype=np.complex128).ravel()
        cr = np.ascontiguousarray(chg_arr.real, dtype=np.float64)
        ci = np.ascontiguousarray(chg_arr.imag, dtype=np.float64)
    else:
        chg_arr = None
        cr = ci = np.empty(1, dtype=np.float64)

    if has_dip and dip_norm is not None:
        pxr, pxi, pyr, pyi = dip_norm
    else:
        pxr = pxi = pyr = pyi = np.empty(1, dtype=np.float64)

    if n_eval == 0 or n_src == 0:
        return (
            np.zeros(n_eval, dtype=np.complex128),
            np.zeros((2, n_eval), dtype=np.complex128) if pg == 2 else None,
        )

    lib = _load_c_lib() if use_native_c else None
    if lib is not None:
        pot_r = np.zeros(n_eval, dtype=np.float64)
        pot_i = np.zeros(n_eval, dtype=np.float64)
        gx_r = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gx_i = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_r = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        gy_i = (
            np.zeros(n_eval, dtype=np.float64)
            if pg == 2
            else np.empty(1, dtype=np.float64)
        )
        has_skip = 1 if self_skip is not None else 0
        skip_arr = (
            np.ascontiguousarray(self_skip, dtype=np.int32)
            if self_skip is not None
            else np.empty(1, dtype=np.int32)
        )
        nt = int(num_threads) if num_threads is not None else 0
        lib.eval_direct_2d_c(
            n_src,
            sx,
            sy,
            n_eval,
            tx,
            ty,
            has_skip,
            skip_arr,
            1 if has_chg else 0,
            cr,
            ci,
            1 if has_dip else 0,
            pxr,
            pxi,
            pyr,
            pyi,
            kc.real,
            kc.imag,
            pg,
            nt,
            pot_r,
            pot_i,
            gx_r,
            gx_i,
            gy_r,
            gy_i,
        )
        pot = (pot_r + 1j * pot_i) * alpha
        if pg == 2:
            grad = np.empty((2, n_eval), dtype=np.complex128)
            grad[0] = (gx_r + 1j * gx_i) * alpha
            grad[1] = (gy_r + 1j * gy_i) * alpha
            return pot, grad
        return pot, None

    # Pure-NumPy chunked direct reference
    pot = np.zeros(n_eval, dtype=np.complex128)
    grad = np.zeros((2, n_eval), dtype=np.complex128) if pg == 2 else None
    px_c = (pxr + 1j * pxi) if has_dip else None
    py_c = (pyr + 1j * pyi) if has_dip else None
    chunk = max(1, min(n_eval, 256))
    for s0 in range(0, n_eval, chunk):
        s1 = min(n_eval, s0 + chunk)
        dx = tx[s0:s1, None] - sx[None, :]
        dy = ty[s0:s1, None] - sy[None, :]
        r = np.hypot(dx, dy)
        mask = r > 0.0
        if self_skip is not None:
            rows = np.arange(s1 - s0)
            cols = self_skip[s0:s1]
            valid_skip = (cols >= 0) & (cols < n_src)
            mask[rows[valid_skip], cols[valid_skip]] = False
        safe_r = np.where(mask, r, 1.0)
        z = kc * safe_r
        h0 = np.where(mask, hankel1(0, z), 0.0)
        h1 = np.where(mask, hankel1(1, z), 0.0) if (has_dip or pg == 2) else None
        inv_r = np.where(mask, 1.0 / safe_r, 0.0)
        rx = dx * inv_r
        ry = dy * inv_r
        if has_chg and chg_arr is not None:
            pot[s0:s1] += np.sum(h0 * chg_arr[None, :], axis=1)
            if pg == 2 and grad is not None and h1 is not None:
                f = (-kc * h1) * chg_arr[None, :]
                grad[0, s0:s1] += np.sum(f * rx, axis=1)
                grad[1, s0:s1] += np.sum(f * ry, axis=1)
        if has_dip and px_c is not None and py_c is not None and h1 is not None:
            rdp = rx * px_c[None, :] + ry * py_c[None, :]
            kh1 = kc * h1
            pot[s0:s1] += np.sum(kh1 * rdp, axis=1)
            if pg == 2 and grad is not None:
                a = kh1 * inv_r
                b = (kc * kc * h0 - 2.0 * a) * rdp
                grad[0, s0:s1] += np.sum(a * px_c[None, :] + b * rx, axis=1)
                grad[1, s0:s1] += np.sum(a * py_c[None, :] + b * ry, axis=1)
    pot *= alpha
    if grad is not None:
        grad *= alpha
    return pot, grad


__all__ = [
    "Helmholtz2DNormalization",
    "PointsLayout2D",
    "WidebandHelmholtz2DConfig",
    "WidebandHelmholtz2DFMM",
    "WidebandHelmholtz2DResult",
    "direct_helmholtz_2d",
    "wideband_helmholtz_2d_c_available",
    "wideband_helmholtz_2d_fmm",
]
