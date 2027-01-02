# SPDX-License-Identifier: MIT
"""Order selection, Debye asymptotics, D4 symmetry, and Bessel/Hankel helpers."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import hankel1, hankel1e, jv, jve

from volumential.fmm.wideband_helmholtz_2d.specs import _make_readonly
from volumential.tree.geometry import canonical_list2_offsets_2d


def _rokhlin_mode_tables(
    p: int, p_sig: int, rscale: float, *, inverse_scale: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build read-only ``(bins, scale_r, scale_i)`` for Bessel pack/unpack."""
    ns = np.arange(-p, p + 1, dtype=np.int32)
    bins = np.ascontiguousarray(np.where(ns >= 0, ns, p_sig + ns), dtype=np.int32)
    ph = np.array([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex128)
    if inverse_scale:
        sc = (rscale ** np.abs(ns)) * ph[ns & 3] / float(p_sig)
    else:
        sc = (rscale ** np.abs(ns)) * ph[(-ns) & 3]
    sc_r = np.ascontiguousarray(sc.real, dtype=np.float64)
    sc_i = np.ascontiguousarray(sc.imag, dtype=np.float64)
    _make_readonly(bins, sc_r, sc_i)
    return bins, sc_r, sc_i


def _build_canonical_list2_offsets() -> tuple[
    np.ndarray, dict[tuple[int, int], int]
]:
    """Return 40 canonical List-2 integer offsets ``(dx, dy)`` and inverse map."""
    arr = canonical_list2_offsets_2d()
    return arr, {(int(dx), int(dy)): i for i, (dx, dy) in enumerate(arr)}


_CANONICAL_L2_OFFSETS, _CANONICAL_L2_MAP = _build_canonical_list2_offsets()
_CANONICAL_L2_BASE7: tuple[tuple[int, int], ...] = (
    (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (3, 3),
)


def _build_l2_d4_symmetry_map() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map each of the 40 canonical List-2 offsets to ``(base7, flip, rot_q)``."""
    base_idx = {ab: idx for idx, ab in enumerate(_CANONICAL_L2_BASE7)}
    off_base = np.empty(40, dtype=np.int32)
    off_flip = np.empty(40, dtype=np.int32)
    off_rotq = np.empty(40, dtype=np.int32)
    two_pi, half_pi = 2.0 * math.pi, 0.5 * math.pi
    for oid in range(40):
        dx = int(_CANONICAL_L2_OFFSETS[oid, 0])
        dy = int(_CANONICAL_L2_OFFSETS[oid, 1])
        a, b = max(abs(dx), abs(dy)), min(abs(dx), abs(dy))
        phi0, phi = math.atan2(float(b), float(a)), math.atan2(float(dy), float(dx))
        matched = False
        for flip in (0, 1):
            for rq in range(4):
                cand = (-phi0 if flip else phi0) + rq * half_pi
                if abs((phi - cand + math.pi) % two_pi - math.pi) < 1e-12:
                    off_base[oid], off_flip[oid], off_rotq[oid] = (
                        base_idx[(a, b)], flip, rq,
                    )
                    matched = True
                    break
            if matched:
                break
        if not matched:
            raise RuntimeError(f"Failed to map List-2 offset {(dx, dy)} under D4")
    return off_base, off_flip, off_rotq


_L2_OFF_BASE, _L2_OFF_FLIP, _L2_OFF_ROTQ = _build_l2_d4_symmetry_map()


def _next_smooth_235_mult4(n: int) -> int:
    """Return a fast multiple-of-4 5-smooth FFT length ``2^a 3^b 5^c >= n``."""
    target = max(8, int(n))
    rem = target & 3
    if rem:
        target += 4 - rem
    cap = 1 << max(30, target.bit_length() + 2)
    best, best_cost = cap, float("inf")
    max_cand = int(target * 1.08) + 16
    p2, a = 4, 2
    while p2 < max_cand or p2 < best:
        p23, b = p2, 0
        while (p23 < max_cand or p23 < best) and b <= 4:
            p235, c = p23, 0
            while p235 < target and c < 3:
                p235 *= 5
                c += 1
            if p235 >= target:
                cost = float(p235) * (
                    (a // 2) + 1.15 * (a & 1) + 1.35 * b + 1.6 * c
                )
                if p235 <= max_cand and cost < best_cost:
                    best, best_cost = p235, cost
                elif best_cost == float("inf") and p235 < best:
                    best = p235
            if p23 >= target:
                break
            p23 *= 3
            b += 1
        if p2 >= max_cand and best < cap:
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
    t = math.sqrt(max(0.0, 1.0 - u * u))
    denom = max(nf * t, 0.5 * (nf ** (2.0 / 3.0)))
    return -nf * _debye_eta(u) - 0.5 * math.log(2.0 * math.pi * denom)


def _log_abs_hn_ratio_debye(n: int, x: float) -> float:
    """Overflow-free Debye estimate of ``log|H_n^(1)(x) / H_0^(1)(x)|``."""
    if x <= 0.0:
        return 0.0 if n == 0 else 1e300
    nf = float(n)
    if nf <= x:
        denom = max(math.sqrt(max(0.0, x * x - nf * nf)), x ** (2.0 / 3.0))
        return 0.5 * math.log(x / denom)
    u = x / nf
    t = math.sqrt(max(0.0, 1.0 - u * u))
    denom = max(nf * t, 0.5 * (nf ** (2.0 / 3.0)))
    return nf * _debye_eta(u) + 0.5 * math.log(x / denom)


def _log_abs_hankel1_ratio(n: int, z: complex) -> float:
    """Overflow-free ``log|H_n^(1)(z) / H_0^(1)(z)|`` via ``hankel1e`` + Debye."""
    h0, hn = abs(hankel1e(0, z)), abs(hankel1e(n, z))
    if math.isfinite(h0) and h0 > 0.0 and math.isfinite(hn) and hn > 0.0:
        return math.log(hn) - math.log(h0)
    return _log_abs_hn_ratio_debye(n, abs(z))


def _log_truncation_ratio(n: int, z_out: complex, z_in: complex) -> float:
    """Overflow-free ``log|H_n^(1)(z_out) J_n(z_in) / H_0^(1)(z_out)|``."""
    h0, hn, jn = abs(hankel1e(0, z_out)), abs(hankel1e(n, z_out)), abs(jve(n, z_in))
    if (
        math.isfinite(h0) and h0 > 0.0 and math.isfinite(hn) and hn > 0.0
        and math.isfinite(jn) and jn > 0.0
    ):
        return math.log(hn) - math.log(h0) + math.log(jn) + abs(z_in.imag)
    return (
        _log_abs_hn_ratio_debye(n, abs(z_out))
        + _log_abs_jn_debye(n, abs(z_in))
        + abs(z_in.imag)
    )


def _select_multipole_order(k: complex, h: float, tol: float) -> int:
    """Select minimal cylindrical multipole/local order ``p`` for box side ``h``."""
    kh, target = abs(k) * h, max(tol * 0.05, 1e-15)
    if kh < 0.05:
        p = max(4, math.ceil(math.log(target) / math.log(math.sqrt(2.0) / 3.0)) + 1)
        return min(p, 64)
    z_out, z_in = k * (1.5 * h), k * (0.5 * math.sqrt(2.0) * h)
    log_t = math.log(target)
    x_in, x_out, im_in = abs(z_in), abs(z_out), abs(z_in.imag)

    def _deb(n: int) -> float:
        return _log_abs_hn_ratio_debye(n, x_out) + _log_abs_jn_debye(n, x_in) + im_in

    min_p = max(4, math.ceil(x_in))
    lo_d = min_p
    if _deb(lo_d) < log_t:
        p_deb = lo_d
    else:
        step = max(16, math.ceil(6.0 * (x_in ** (1.0 / 3.0)) + 16.0))
        hi_d = lo_d + step
        while _deb(hi_d) >= log_t:
            lo_d, step = hi_d, step * 2
            hi_d = lo_d + step
        while hi_d - lo_d > 1:
            mid = (lo_d + hi_d) // 2
            if _deb(mid) < log_t:
                hi_d = mid
            else:
                lo_d = mid
        p_deb = hi_d

    pad = max(8, math.ceil(1.5 * (x_in ** (1.0 / 3.0)) + 4.0))
    lo, hi = max(min_p, p_deb - pad), p_deb + pad
    while lo > min_p and _log_truncation_ratio(lo, z_out, z_in) < log_t:
        hi = lo
        lo = max(min_p, lo - max(8, (hi - lo) * 2))
    while _log_truncation_ratio(hi, z_out, z_in) >= log_t:
        lo = hi
        hi += max(16, math.ceil(2.0 * (x_in ** (1.0 / 3.0)) + 16.0))
    if _log_truncation_ratio(lo, z_out, z_in) < log_t:
        return max(min_p, lo)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _log_truncation_ratio(mid, z_out, z_in) < log_t:
            hi = mid
        else:
            lo = mid
    return max(min_p, hi)


def _select_rokhlin_params(
    k: complex, h: float, tol: float, p: int, crossover_kh: float | None, *,
    eps_mach: float = 5e-16,
) -> tuple[bool, int, int]:
    """Select Rokhlin diagonal M2L parameters ``(is_high, L, P)`` for side ``h``."""
    kh = abs(k) * h
    min_kh = 1.5 if crossover_kh is None else float(crossover_kh)
    if k.imag * h > 2.2 or kh < min_kh or p < 10:
        return False, 0, 0
    z_d, z_rho = k * (2.0 * h), k * (math.sqrt(2.0) * h)
    h0_e = abs(hankel1e(0, z_d))
    if h0_e == 0.0 or not math.isfinite(h0_e):
        return False, 0, 0
    log_t = math.log(max(tol * 0.05, 1e-15))
    lo, hi = max(p, math.ceil(abs(z_rho))), 2 * p
    if _log_truncation_ratio(lo, z_d, z_rho) < log_t:
        l_rok = lo
    elif _log_truncation_ratio(hi, z_d, z_rho) >= log_t:
        l_rok = hi
    else:
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if _log_truncation_ratio(mid, z_d, z_rho) < log_t:
                hi = mid
            else:
                lo = mid
        l_rok = hi
    log_amp = max(0.0, _log_abs_hankel1_ratio(l_rok, z_d)) + (
        math.sqrt(2.0) * max(k.imag, 0.0) * h
    )
    log_lim = math.log(tol) + math.log(0.12) - math.log(max(eps_mach, 5e-16))
    if crossover_kh is None and log_amp > log_lim:
        return False, 0, 0
    return True, l_rok, _next_smooth_235_mult4(l_rok + 2 * p + 4)


def _scaled_hankel_seq(p_max: int, z: complex, rscale: float) -> np.ndarray:
    """Compute ``w[q] = rscale^q * H_q^(1)(z)`` for ``q = 0..p_max`` safely."""
    if p_max < 0:
        return np.empty(0, dtype=np.complex128)
    if rscale == 1.0 and abs(z) >= 0.5:
        vals = hankel1(np.arange(p_max + 1, dtype=np.float64), z)
        if np.all(np.isfinite(vals)):
            return np.asarray(vals, dtype=np.complex128)
    out = np.empty(p_max + 1, dtype=np.complex128)
    h0 = complex(hankel1(0, z))
    out[0] = h0
    if p_max == 0:
        return out
    h1, rs2 = complex(hankel1(1, z)), rscale * rscale
    if z.imag == 0.0 and z.real > 0.0:
        x = z.real
        y = np.empty(p_max + 1, dtype=np.float64)
        y[0], y[1], c = h0.imag, rscale * h1.imag, 2.0 * rscale / x
        for n in range(1, p_max):
            y[n + 1] = (n * c) * y[n] - rs2 * y[n - 1]
        ns = np.arange(p_max + 1, dtype=np.float64)
        return np.asarray(jv(ns, x), dtype=np.float64) * (rscale**ns) + 1j * y
    out[1], c = rscale * h1, (2.0 * rscale) / z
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
    n0 = max(p_max, math.ceil(abs(z)))
    m_start = n0 + max(34, math.ceil(12.5 * ((n0 + 1.0) ** (1.0 / 3.0)) + 26.0))
    m_start += m_start & 1
    w = np.zeros(m_start + 2, dtype=np.complex128)
    w[m_start], c, rs2 = 1.0, (2.0 * rscale) / z, rscale * rscale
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
