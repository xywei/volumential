# SPDX-License-Identifier: MIT
"""2D corner fixed-band-of-powers density basis and RCIP-compatible operators.

Implements a universal fixed-band-of-powers boundary density basis on a 2D
corner zone :math:`t \\in (0, 1]`,

.. math::

   \\rho(t) = c_0 + \\sum_{i=1}^{m} c_i t^{\\beta_i} \\quad (\\text{Dirichlet}),
   \\qquad
   \\rho(t) = \\sum_{i=1}^{m} c_i t^{\\beta_i - 1} \\quad (\\text{Neumann}),

with exponents :math:`\\beta_i \\in [\\beta_{\\min}, \\beta_{\\max}]`
(default :math:`[1/2, 50]`) and collocation nodes :math:`t_j \\in (0, 1)`
derived from the singular functions of the truncated Laplace transform.
Because all non-zero straight-wedge Laplace density exponents satisfy
:math:`\\beta > 1/2` (Dirichlet double layer) or :math:`\\beta - 1 > -1/2`
(Neumann single layer) for every interior opening angle
:math:`0 < \\omega < 2\\pi`, one universal table serves every opening angle
without knowing the corner angle or searching for exponents.

Key capabilities
----------------

1. **Universal power-band basis** (:class:`PowerBandCornerBasis`,
   :func:`build_power_band_basis`, :func:`get_power_band_table`,
   :func:`generate_power_band_table`):
   forms the ill-conditioned collocation inverse :math:`B^{-1}` in extended
   decimal precision using Python's standard-library :mod:`decimal` module
   (requiring only ``numpy`` and ``scipy`` at runtime, with ``mpmath``
   optional for custom non-tabulated bands) and evaluates the universal
   interpolation matrix :math:`E(t) = f(t) B^{-1}` in vectorized double-double
   arithmetic.
2. **RCIP-compatible compressed corner operator** (:class:`CornerOptions`,
   :class:`CornerBlock`, :func:`build_power_band_corner_operator`,
   :func:`build_dyadic_rcip_corner_operator`):
   builds the compressed corner inverse :math:`R = W_c^{-1} M A_{bb}^{-1} P`
   on the standard 4-panel corner star (in both counterclockwise 2D polygon
   ordering and the ``[C+, C-, B+, B-]`` ordering of 3D edge RCIP), and
   supports plugging :math:`R_0 = R_{\\text{power\\_band}}` into
   :math:`m \\ge 0` outer dyadic RCIP shells with exact downward density
   reconstruction.
3. **Polygon / curved-arc Laplace BIE solver, corner value split, and
   near-corner gradient evaluation** (:class:`PolygonDomain2D`,
   :class:`ShiftedChebyshevSideFit`, :class:`CornerBVPSolution`,
   :func:`solve_polygon_laplace_power_band`, :func:`make_benchmark_polygon`):
   uses exact corner-relative coordinate offsets, solves interior Dirichlet
   and Neumann Laplace problems, and provides cancellation-free corner value
   splitting (:math:`\\rho = b_j + \\rho_1`) and optional ring projection to
   preserve near-corner gradient accuracy down to :math:`r = 10^{-12}` even at
   convex corners.

References
----------

- Z. Zhao and K. Serkh, *On the approximation of singular functions by
  series of powers*, arXiv:2308.10439.
- J. Hoskins, V. Rokhlin, and K. Serkh, *On the numerical solution of
  elliptic partial differential equations on polygonal domains*, SIAM Journal
  on Scientific Computing 41(4), A2552--A2578, 2019, doi:10.1137/18M1199034.
- J. Bremer, V. Rokhlin, and I. Sammis, *Universal quadratures for boundary
  integral equations on two-dimensional domains with corners*, Journal of
  Computational Physics 229(22), 8259--8280, 2010,
  doi:10.1016/j.jcp.2010.06.040; and J. Bremer and V. Rokhlin, 2010.
- K. Serkh and V. Rokhlin, *On the solution of elliptic partial differential
  equations on regions with corners*, Journal of Computational Physics 305,
  150--171, 2016.
- J. Hoskins and M. Rachh, arXiv:1907.10718 and arXiv:2001.05434.
- J. Helsing, *Solving integral equations on piecewise smooth boundaries
  using the RCIP method: a tutorial*, arXiv:1207.6737, and arXiv:2102.03504,
  arXiv:2411.05761.
- B. Beckermann and A. Townsend, *On the singular values of matrices with
  displacement structure*, arXiv:1609.09494.
- A. Gopal and L. N. Trefethen, *Solving Laplace problems with corner
  singularities via rational functions*, arXiv:1905.02960.
- R. Kress / arXiv:1310.6170 (subtraction of the corner density value).
"""

from __future__ import annotations

import decimal
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.linalg import lu_factor, lu_solve
from scipy.linalg.lapack import get_lapack_funcs


__all__ = [
    "BoundaryPoints2D",
    "CornerBVPSolution",
    "CornerBlock",
    "CornerOptions",
    "MixedCornerBVPSolution",
    "PolygonDomain2D",
    "PowerBandCornerBasis",
    "PowerBandTable",
    "ShiftedChebyshevSideFit",
    "build_dyadic_rcip_corner_operator",
    "build_power_band_basis",
    "build_power_band_corner_operator",
    "generate_power_band_table",
    "get_power_band_table",
    "make_benchmark_polygon",
    "select_dirichlet_constant_node",
    "solve_polygon_laplace_mixed",
    "solve_polygon_laplace_power_band",
]


# ---------------------------------------------------------------------------
# Vectorized double-double and stdlib-decimal high-precision linear algebra
# ---------------------------------------------------------------------------

_DEKKER_SPLIT = 134217729.0  # 2**27 + 1 (exact in IEEE 754 float64)
_DD_UNDERFLOW_GUARD = 1e-290


def _dd_two_sum(
    a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Error-free Knuth TwoSum transformation."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _dd_two_prod(
    a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Error-free Dekker TwoProd transformation for float64 arrays."""
    p = a * b
    ca = _DEKKER_SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _DEKKER_SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _dd_add(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Add two double-double arrays ``(a0, a1) + (b0, b1)``."""
    s0, s1 = _dd_two_sum(a0, b0)
    t0, t1 = _dd_two_sum(a1, b1)
    s1 = s1 + t0
    s0, s1 = _dd_two_sum(s0, s1)
    return _dd_two_sum(s0, s1 + t1)


def _dd_mul(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Multiply two double-double arrays ``(a0, a1) * (b0, b1)``."""
    p0, p1 = _dd_two_prod(a0, b0)
    return _dd_two_sum(p0, p1 + (a0 * b1 + a1 * b0))


def _dd_matmul(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Matrix product of two double-double arrays via compensated outer sums."""
    n_rows, n_inner = a0.shape
    n_cols = b0.shape[1]
    c0 = np.zeros((n_rows, n_cols), dtype=float)
    c1 = np.zeros((n_rows, n_cols), dtype=float)
    for k in range(n_inner):
        p0, p1 = _dd_mul(
            a0[:, k : k + 1],
            a1[:, k : k + 1],
            b0[k : k + 1, :],
            b1[k : k + 1, :],
        )
        c0, c1 = _dd_add(c0, c1, p0, p1)
    return c0, c1


def _decimal_to_dd(val: decimal.Decimal) -> tuple[float, float]:
    """Split a :class:`decimal.Decimal` into a double-double pair ``(hi, lo)``."""
    hi = float(val)
    if abs(hi) < _DD_UNDERFLOW_GUARD:
        return 0.0, 0.0
    lo = float(val - decimal.Decimal.from_float(hi))
    if abs(lo) < _DD_UNDERFLOW_GUARD:
        lo = 0.0
    return hi, lo


def _invert_collocation_decimal(
    nodes: Sequence[float] | np.ndarray,
    powers: Sequence[float] | np.ndarray,
    *,
    include_constant: bool,
    weight_exponent: float,
    power_shift: float,
    prec: int = 65,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert the weighted collocation matrix ``B`` in extended decimal precision.

    Builds ``B[j, i] = t_j**q * f_i(t_j)`` and computes ``B^{-1}`` via
    partial-pivoted LU in ``prec`` decimal digits using Python's standard
    :mod:`decimal` module, returning the inverse split into a double-double
    pair ``(inv_hi, inv_lo)``.
    """
    n_pts = len(nodes)
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        dec = decimal.Decimal
        one = dec(1)
        zero = dec(0)
        shifted_powers = [dec(repr(float(b) - power_shift)) for b in powers]
        q_dec = dec(repr(float(weight_exponent)))
        log_nodes = [dec(repr(float(x))).ln() for x in nodes]

        mat: list[list[decimal.Decimal]] = []
        for lx in log_nodes:
            row: list[decimal.Decimal] = []
            if include_constant:
                row.append(one if q_dec == zero else (q_dec * lx).exp())
            for b_dec in shifted_powers:
                row.append(((b_dec + q_dec) * lx).exp())
            mat.append(row)

        pivots = list(range(n_pts))
        for k in range(n_pts):
            piv = max(range(k, n_pts), key=lambda r: abs(mat[r][k]))
            if piv != k:
                mat[k], mat[piv] = mat[piv], mat[k]
                pivots[k], pivots[piv] = pivots[piv], pivots[k]
            diag = mat[k][k]
            if diag == zero:
                raise np.linalg.LinAlgError(
                    "Singular power-band collocation matrix."
                )
            row_k = mat[k]
            for i in range(k + 1, n_pts):
                row_i = mat[i]
                fac = row_i[k] / diag
                row_i[k] = fac
                for j in range(k + 1, n_pts):
                    row_i[j] -= fac * row_k[j]

        inv_hi = np.empty((n_pts, n_pts), dtype=float)
        inv_lo = np.empty((n_pts, n_pts), dtype=float)
        for col in range(n_pts):
            y = [one if pivots[i] == col else zero for i in range(n_pts)]
            for i in range(1, n_pts):
                acc = y[i]
                row_i = mat[i]
                for j in range(i):
                    acc -= row_i[j] * y[j]
                y[i] = acc
            for i in range(n_pts - 1, -1, -1):
                acc = y[i]
                row_i = mat[i]
                for j in range(i + 1, n_pts):
                    acc -= row_i[j] * y[j]
                y[i] = acc / row_i[i]
            for i in range(n_pts):
                inv_hi[i, col], inv_lo[i, col] = _decimal_to_dd(y[i])
    return inv_hi, inv_lo


def _eval_basis_dd(
    t_vals: np.ndarray,
    powers: Sequence[float] | np.ndarray,
    *,
    include_constant: bool,
    power_shift: float,
    prec: int = 45,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate unweighted basis functions ``f_i(t)`` as a double-double array."""
    t_arr = np.asarray(t_vals, dtype=float)
    n_basis = len(powers) + (1 if include_constant else 0)
    f_hi = np.empty((len(t_arr), n_basis), dtype=float)
    f_lo = np.empty((len(t_arr), n_basis), dtype=float)
    offset = 1 if include_constant else 0
    if include_constant:
        f_hi[:, 0] = 1.0
        f_lo[:, 0] = 0.0
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        dec = decimal.Decimal
        shifted = [dec(repr(float(b) - power_shift)) for b in powers]
        for i, tv in enumerate(t_arr):
            lt = dec(repr(float(tv))).ln()
            for j, b_dec in enumerate(shifted):
                f_hi[i, j + offset], f_lo[i, j + offset] = _decimal_to_dd(
                    (b_dec * lt).exp()
                )
    return f_hi, f_lo


def _eval_dyadic_fine_basis_dd(
    powers: Sequence[float] | np.ndarray,
    *,
    include_constant: bool,
    power_shift: float,
    n_fine_per_panel: int,
    n_fine_levels: int,
    prec: int = 45,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``f_i(t)`` on all dyadic fine panels using scaling recurrence.

    Evaluates ``exp(beta * log(u))`` on only ``2 * n_fine_per_panel`` reference
    nodes (for ``[0.5, 1]`` and ``[0, 0.5]``) and propagates inward by
    multiplying by ``2**(-beta)`` per dyadic shell in double-double arithmetic.
    """
    n_basis = len(powers) + (1 if include_constant else 0)
    gx, _ = leggauss(n_fine_per_panel)
    u_hi = 0.75 + 0.25 * gx
    u_lo = 0.25 + 0.25 * gx

    step_hi = np.empty(n_basis, dtype=float)
    step_lo = np.empty(n_basis, dtype=float)
    uh_hi = np.empty((n_fine_per_panel, n_basis), dtype=float)
    uh_lo = np.empty((n_fine_per_panel, n_basis), dtype=float)
    ul_hi = np.empty((n_fine_per_panel, n_basis), dtype=float)
    ul_lo = np.empty((n_fine_per_panel, n_basis), dtype=float)
    offset = 1 if include_constant else 0
    if include_constant:
        step_hi[0], step_lo[0] = 1.0, 0.0
        uh_hi[:, 0], uh_lo[:, 0] = 1.0, 0.0
        ul_hi[:, 0], ul_lo[:, 0] = 1.0, 0.0

    with decimal.localcontext() as ctx:
        ctx.prec = prec
        dec = decimal.Decimal
        ln2 = dec(2).ln()
        shifted = [dec(repr(float(b) - power_shift)) for b in powers]
        for j, b_dec in enumerate(shifted):
            step_hi[j + offset], step_lo[j + offset] = _decimal_to_dd(
                (-b_dec * ln2).exp()
            )
        for m in range(n_fine_per_panel):
            lh = dec(repr(float(u_hi[m]))).ln()
            ll = dec(repr(float(u_lo[m]))).ln()
            for j, b_dec in enumerate(shifted):
                uh_hi[m, j + offset], uh_lo[m, j + offset] = _decimal_to_dd(
                    (b_dec * lh).exp()
                )
                ul_hi[m, j + offset], ul_lo[m, j + offset] = _decimal_to_dd(
                    (b_dec * ll).exp()
                )

    n_panels = n_fine_levels + 1
    f_hi = np.empty((n_panels * n_fine_per_panel, n_basis), dtype=float)
    f_lo = np.empty((n_panels * n_fine_per_panel, n_basis), dtype=float)
    sc_hi = np.ones(n_basis, dtype=float)
    sc_lo = np.zeros(n_basis, dtype=float)

    for level in range(n_fine_levels):
        panel_idx = n_fine_levels - level
        sl = slice(
            panel_idx * n_fine_per_panel,
            (panel_idx + 1) * n_fine_per_panel,
        )
        f_hi[sl], f_lo[sl] = _dd_mul(
            uh_hi, uh_lo, sc_hi[None, :], sc_lo[None, :]
        )
        if level == n_fine_levels - 1:
            # sc is 2**(-(n_fine_levels - 1)); multiplying [0, 0.5] gives
            # the innermost tip panel [0, 2**(-n_fine_levels)].
            f_hi[:n_fine_per_panel], f_lo[:n_fine_per_panel] = _dd_mul(
                ul_hi, ul_lo, sc_hi[None, :], sc_lo[None, :]
            )
        sc_hi, sc_lo = _dd_mul(sc_hi, sc_lo, step_hi, step_lo)
        tiny = np.abs(sc_hi) < _DD_UNDERFLOW_GUARD
        if np.any(tiny):
            sc_hi[tiny] = 0.0
            sc_lo[tiny] = 0.0

    return f_hi, f_lo


# ---------------------------------------------------------------------------
# Gauss-Legendre rules and Lagrange interpolation
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _gauss_legendre_rule(
    n: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached Gauss-Legendre nodes, weights, and inverse Vandermonde."""
    x, w = leggauss(n)
    vander = legvander(x, n - 1)
    return x, w, np.linalg.inv(vander)


def _legendre_interp_matrix(n: int, t: np.ndarray) -> np.ndarray:
    """Lagrange interpolation matrix from ``n`` Gauss-Legendre nodes to ``t``."""
    _, _, inv_v = _gauss_legendre_rule(n)
    return legvander(np.asarray(t, dtype=float), n - 1) @ inv_v


def _gauss_unit_interval(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss-Legendre nodes and weights mapped to ``[0, 1]``."""
    x, w, _ = _gauss_legendre_rule(n)
    return 0.5 * (x + 1.0), 0.5 * w


# ---------------------------------------------------------------------------
# Universal Zhao-Serkh power-band tables and generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PowerBandTable:
    """Universal truncated-Laplace power exponents and collocation nodes.

    Parameters:
        gamma: Band ratio :math:`\\gamma = \\beta_{\\max} / \\beta_{\\min}`.
        tol: Truncation tolerance for the singular values of the truncated
            Laplace transform.
        powers: Normalized exponents :math:`p_i \\in [1, \\gamma]` (scale by
            :math:`\\beta_{\\min}` to obtain :math:`\\beta_i`).
        weights_w: Positive Laplace-domain nodes :math:`w_j` (map to spatial
            nodes via :math:`t_j = \\exp(-w_j / \\beta_{\\min})`).
        dirichlet_constant_node: Optional precomputed optimal extra node in
            :math:`(0, 1)` for the Dirichlet constant mode when
            :math:`\\beta_{\\min} = 1/2`.
    """

    gamma: float
    tol: float
    powers: tuple[float, ...]
    weights_w: tuple[float, ...]
    dirichlet_constant_node: float | None = None


def generate_power_band_table(
    gamma: float,
    tol: float,
    *,
    dps: int = 44,
) -> PowerBandTable:
    """Generate powers and nodes for ``[1, gamma]`` at tolerance ``tol``.

    Computes the singular functions of the truncated Laplace transform on
    :math:`[1, \\gamma]` following Zhao and Serkh (arXiv:2308.10439, practical
    version). Requires optional ``mpmath`` only when called directly for a
    non-tabulated ``(gamma, tol)`` pair.

    Parameters:
        gamma: Band ratio ``beta_max / beta_min`` (must be strictly ``> 1``).
        tol: Target singular-value tolerance (in ``(0, 1)``).
        dps: Working decimal precision for the eigenvalue and root solves.

    Returns:
        :class:`PowerBandTable` with ascending ``powers`` and ``weights_w``.
    """
    if gamma <= 1.0:
        raise ValueError(f"gamma must be > 1, got {gamma}")
    if not (0.0 < tol < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol}")
    try:
        import mpmath as mp
    except ImportError as exc:
        raise ImportError(
            "mpmath is required to generate custom non-tabulated power-band "
            "tables; use a standard (gamma, tol) pair or install mpmath."
        ) from exc

    with mp.workdps(dps):
        g_mp = mp.mpf(gamma)
        log_g = mp.log(g_mp)
        half_len = float(log_g) / 2.0
        rho = math.pi / (2.0 * half_len) + math.sqrt(
            1.0 + (math.pi / (2.0 * half_len)) ** 2
        )
        n_quad = int(1.2 * dps * math.log(10.0) / (2.0 * math.log(rho))) + 12

        x0 = leggauss(n_quad)[0]
        q_nodes: list[Any] = []
        q_weights: list[Any] = []
        eps_mp = mp.mpf(10) ** (-dps + 3)
        for z_init in x0:
            z = mp.mpf(float(z_init))
            for _ in range(8):
                p0, p1 = mp.mpf(1), z
                for j in range(2, n_quad + 1):
                    p0, p1 = p1, ((2 * j - 1) * z * p1 - (j - 1) * p0) / j
                dp = n_quad * (z * p1 - p0) / (z * z - 1)
                dz = p1 / dp
                z -= dz
                if abs(dz) < eps_mp:
                    break
            p0, p1 = mp.mpf(1), z
            for j in range(2, n_quad + 1):
                p0, p1 = p1, ((2 * j - 1) * z * p1 - (j - 1) * p0) / j
            dp = n_quad * (z * p1 - p0) / (z * z - 1)
            q_nodes.append(z)
            q_weights.append(2 / ((1 - z * z) * dp * dp))

        mu = [mp.exp(log_g * (1 + t) / 2) for t in q_nodes]
        sw = [
            mp.sqrt(log_g / 2 * w * m)
            for w, m in zip(q_weights, mu, strict=True)
        ]
        gram = mp.matrix(n_quad, n_quad)
        for i in range(n_quad):
            for j in range(i + 1):
                val = sw[i] * sw[j] / (mu[i] + mu[j])
                gram[i, j] = val
                gram[j, i] = val
        eigvals, eigvecs = mp.eigsy(gram)
        order = sorted(range(n_quad), key=lambda idx: -eigvals[idx])
        lam = [eigvals[idx] for idx in order]
        alpha = [mp.sqrt(ev) if ev > 0 else mp.mpf(0) for ev in lam]

        tol_mp = mp.mpf(tol)
        n_pow = next(
            (idx for idx, sval in enumerate(alpha) if sval <= tol_mp),
            None,
        )
        if n_pow is None or n_pow == 0:
            raise RuntimeError(
                f"Failed to locate truncation rank for gamma={gamma}, tol={tol}"
            )
        col_idx = order[n_pow]
        coef = [sw[k] * eigvecs[k, col_idx] for k in range(n_quad)]

        def _bisect_roots(
            fn: Callable[[Any], Any],
            grid: list[Any],
            count: int,
        ) -> list[Any]:
            brackets: list[int] = []
            vals: list[Any] = []
            for _ in range(4):
                vals = [fn(x) for x in grid]
                brackets = [
                    i
                    for i in range(len(grid) - 1)
                    if vals[i] * vals[i + 1] < 0
                ]
                if len(brackets) >= count:
                    break
                mids = [(a + b) / 2 for a, b in pairwise(grid)]
                grid = sorted(set(grid + mids))
            if len(brackets) != count:
                raise RuntimeError(
                    f"Expected {count} singular-function roots, "
                    f"found {len(brackets)}"
                )
            roots_out: list[Any] = []
            for idx in brackets:
                a_lo, b_hi, fa = grid[idx], grid[idx + 1], vals[idx]
                for _ in range(52):
                    mid = (a_lo + b_hi) / 2
                    fm = fn(mid)
                    if fa * fm <= 0:
                        b_hi = mid
                    else:
                        a_lo, fa = mid, fm
                roots_out.append((a_lo + b_hi) / 2)
            return roots_out

        m_ell = 1 - 1 / (g_mp * g_mp)
        kp = mp.ellipk(m_ell)

        def _dn_map(s: Any) -> Any:
            return g_mp * mp.ellipfun("dn", s, m=m_ell)

        def _u_fn(s: Any) -> Any:
            t_val = _dn_map(s)
            return (
                mp.fsum(
                    c / (t_val + m) for c, m in zip(coef, mu, strict=True)
                )
                / lam[n_pow]
            )

        s_grid = [
            kp * i / (12 * (n_pow + 1)) for i in range(12 * (n_pow + 1) + 1)
        ]
        s_roots = _bisect_roots(_u_fn, s_grid, n_pow)
        powers = tuple(sorted(float(_dn_map(s)) for s in s_roots))

        lo = mp.log(mp.mpf("1e-3") / g_mp / (n_pow + 1))
        hi = mp.log(4 * n_pow + 60)
        n_grid = 14 * (n_pow + 6)

        def _v_fn(y: Any) -> Any:
            w_val = mp.exp(y)
            return (
                mp.fsum(
                    c * mp.exp(-w_val * m)
                    for c, m in zip(coef, mu, strict=True)
                )
                / alpha[n_pow]
            )

        y_grid = [lo + (hi - lo) * i / n_grid for i in range(n_grid + 1)]
        y_roots = _bisect_roots(_v_fn, y_grid, n_pow)
        weights_w = tuple(sorted(float(mp.re(mp.exp(y))) for y in y_roots))

    return PowerBandTable(
        gamma=float(gamma),
        tol=float(tol),
        powers=powers,
        weights_w=weights_w,
        dirichlet_constant_node=None,
    )


def _canonical_tol_key(tol: float) -> str | None:
    """Map a numeric tolerance to its standard string key if exact."""
    for exp in (4, 6, 8, 10, 12, 13, 14, 15):
        target = 10.0 ** (-exp)
        if math.isclose(tol, target, rel_tol=1e-9, abs_tol=0.0):
            return f"1e-{exp}"
    return None


def get_power_band_table(
    gamma: float = 100.0,
    tol: float = 1e-15,
) -> PowerBandTable:
    """Return a universal Zhao-Serkh power-band table for ``(gamma, tol)``.

    Uses embedded precomputed tables for standard ratios
    ``gamma in {10, 20, 30, 50, 100}`` and standard tolerances
    ``1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-13, 1e-14, 1e-15`` with zero
    external dependencies. Falls back to :func:`generate_power_band_table`
    for custom parameters.

    Parameters:
        gamma: Band ratio ``beta_max / beta_min`` (default ``100.0``,
            corresponding to :math:`[1/2, 50]`).
        tol: Truncation tolerance (default ``1e-15``).

    Returns:
        :class:`PowerBandTable` with powers, Laplace nodes, and optional
        precomputed Dirichlet constant node.
    """
    tol_key = _canonical_tol_key(tol)
    g_int = round(gamma)
    if (
        tol_key is not None
        and math.isclose(gamma, float(g_int), rel_tol=1e-12, abs_tol=0.0)
        and (g_int, tol_key) in _STANDARD_ZHAO_SERKH_TABLES
    ):
        powers, weights_w, const_node = _STANDARD_ZHAO_SERKH_TABLES[
            (g_int, tol_key)
        ]
        return PowerBandTable(
            gamma=float(g_int),
            tol=float(tol),
            powers=powers,
            weights_w=weights_w,
            dirichlet_constant_node=const_node,
        )
    return generate_power_band_table(gamma=gamma, tol=tol)


def select_dirichlet_constant_node(
    nodes: Sequence[float] | np.ndarray,
    powers: Sequence[float] | np.ndarray,
    *,
    prec: int = 65,
) -> float:
    """Select the extra interpolation node for the Dirichlet constant mode.

    Evaluates 36 geometrically spaced candidates in
    ``[max(1e-26, min(nodes)**1.6), 0.9]``, skips candidates within
    ``|log(c / t_j)| < 0.05`` of any existing node, and picks the candidate
    minimizing the spectral 2-norm of the augmented interpolation matrix at
    60 geometric test points in ``[1e-28, 1]`` using an exact rank-1 Schur
    complement update from the base power matrix.

    Parameters:
        nodes: Existing sorted power-band interpolation nodes ``t_j``.
        powers: Positive power exponents ``beta_i``.
        prec: Working decimal precision for the base collocation inverse.

    Returns:
        Selected constant-mode node in ``(0, 1)``.
    """
    xs = sorted(float(x) for x in nodes)
    test_pts = np.geomspace(1e-28, 1.0, 60)
    cand_raw = np.geomspace(max(1e-26, xs[0] ** 1.6), 0.9, 36)
    candidates = [
        float(c)
        for c in cand_raw
        if min(abs(math.log(float(c) / v)) for v in xs) >= 0.05
    ]
    if not candidates:
        raise RuntimeError(
            "No valid Dirichlet constant-node candidates passed separation."
        )

    inv_hi, inv_lo = _invert_collocation_decimal(
        xs,
        powers,
        include_constant=False,
        weight_exponent=0.0,
        power_shift=0.0,
        prec=prec,
    )
    ft_hi, ft_lo = _eval_basis_dd(
        test_pts, powers, include_constant=False, power_shift=0.0
    )
    fc_hi, fc_lo = _eval_basis_dd(
        np.asarray(candidates, dtype=float),
        powers,
        include_constant=False,
        power_shift=0.0,
    )
    et_hi, _ = _dd_matmul(ft_hi, ft_lo, inv_hi, inv_lo)
    ec_hi, _ = _dd_matmul(fc_hi, fc_lo, inv_hi, inv_lo)

    rem_test = 1.0 - np.sum(et_hi, axis=1)
    rem_cand = 1.0 - np.sum(ec_hi, axis=1)

    best_norm = math.inf
    best_node = candidates[0]
    for idx, cand in enumerate(candidates):
        denom = float(rem_cand[idx])
        if abs(denom) < 1e-30:
            continue
        phi_c = rem_test / denom
        e_aug = np.column_stack(
            [phi_c, et_hi - phi_c[:, None] * ec_hi[idx : idx + 1, :]]
        )
        norm_val = float(np.linalg.norm(e_aug, 2))
        if norm_val < best_norm:
            best_norm = norm_val
            best_node = cand
    return best_node


# ---------------------------------------------------------------------------
# Universal 1D power-band corner basis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PowerBandCornerBasis:
    """Universal 1D fixed-band-of-powers density basis on ``(0, 1]``.

    Stores the collocation nodes, exponents, precomputed fine dyadic
    interpolation matrix :math:`E_{\\text{fine}}`, compressed far-action
    matrix :math:`F`, and extended-precision collocation inverse for
    evaluating :math:`E(t)` at arbitrary points :math:`t \\in (0, 1]`.

    Parameters:
        band: Power range ``(beta_min, beta_max)`` for Dirichlet densities.
        tol: Truncation tolerance used to build the basis.
        kind: Boundary condition kind (``"dirichlet"`` or ``"neumann"``).
        include_constant: Whether the constant basis function ``1`` is
            included (``True`` for standard Dirichlet, ``False`` for Neumann
            or split-off Dirichlet residual densities).
        weight_exponent: Unknown scaling exponent ``q`` (``0.0`` for
            Dirichlet, ``0.5`` for Neumann, so unknowns are ``t**q * rho``).
        power_shift: Exponent shift ``s`` (``0.0`` for Dirichlet, ``1.0`` for
            Neumann, so basis powers are ``beta_i - s``).
        powers: 1D array of Dirichlet-convention exponents ``beta_i``.
        nodes: 1D ascending array of collocation nodes ``t_j`` in ``(0, 1)``.
        constant_node: Extra node added for the constant mode, or ``None``.
        fine_edges: Dyadic fine panel edges ``[0, 2^-L, ..., 1]``.
        fine_nodes: Fine dyadic Gauss-Legendre quadrature nodes on ``(0, 1)``.
        fine_weights: Fine dyadic Gauss-Legendre quadrature weights.
        fine_interp: Interpolation matrix ``E(fine_nodes)`` mapping weighted
            unknowns ``t_j**q * rho(t_j)`` to unweighted density values
            ``rho(fine_nodes)``.
        far_nodes: Nodes of the compressed far-action rule on ``(0, 1)``.
        far_matrix: Far-action matrix ``F`` mapping weighted unknowns to
            quadrature strengths at ``far_nodes``.
        n_coarse: Coarse Gauss-Legendre panel order used for ``far_matrix``.
        n_fine_per_panel: Gauss-Legendre nodes per dyadic fine panel.
        n_fine_levels: Number of dyadic fine shells before the tip panel.
        lebesgue_norm: Maximum absolute row sum of ``t**q * E(t)`` across
            all fine nodes.
        inv_collocation_hi: High part of double-double collocation inverse.
        inv_collocation_lo: Low part of double-double collocation inverse.
    """

    band: tuple[float, float]
    tol: float
    kind: str
    include_constant: bool
    weight_exponent: float
    power_shift: float
    powers: np.ndarray
    nodes: np.ndarray
    constant_node: float | None
    fine_edges: np.ndarray
    fine_nodes: np.ndarray
    fine_weights: np.ndarray
    fine_interp: np.ndarray
    far_nodes: np.ndarray
    far_matrix: np.ndarray
    n_coarse: int
    n_fine_per_panel: int
    n_fine_levels: int
    lebesgue_norm: float
    inv_collocation_hi: np.ndarray
    inv_collocation_lo: np.ndarray

    @property
    def num_nodes(self) -> int:
        """Number of collocation unknowns per side of a corner."""
        return len(self.nodes)

    def interpolation_matrix(self, t: np.ndarray) -> np.ndarray:
        """Evaluate the interpolation matrix ``E(t)`` at arbitrary ``t``.

        Maps nodal weighted unknowns ``t_j**q * rho(t_j)`` to unweighted
        density values ``rho(t)`` to full IEEE-754 float64 precision.

        Parameters:
            t: 1D array of evaluation points in ``(0, 1]``.

        Returns:
            2D array of shape ``(len(t), self.num_nodes)``.
        """
        t_arr = np.asarray(t, dtype=float)
        if np.any(t_arr <= 0.0):
            raise ValueError("Evaluation points t must be strictly positive.")
        f_hi, f_lo = _eval_basis_dd(
            t_arr,
            self.powers,
            include_constant=self.include_constant,
            power_shift=self.power_shift,
        )
        e_hi, _ = _dd_matmul(
            f_hi, f_lo, self.inv_collocation_hi, self.inv_collocation_lo
        )
        return e_hi

    def expand_density(
        self,
        node_values: np.ndarray,
        t: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the unweighted density ``rho(t)`` from nodal unknowns.

        Parameters:
            node_values: 1D array of weighted unknowns ``t_j**q * rho(t_j)``
                of length ``self.num_nodes``.
            t: Optional 1D array of target points in ``(0, 1]``. When
                ``None``, evaluates on ``self.fine_nodes`` using the cached
                fine interpolation matrix.

        Returns:
            1D array of density values ``rho(t)``.
        """
        vals = np.asarray(node_values, dtype=float)
        if t is None:
            return self.fine_interp @ vals
        return self.interpolation_matrix(t) @ vals

    def coarse_prolongation_and_moments(
        self,
        n_coarse: int | None = None,
        *,
        single_panel: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return 1-side prolongation ``P``, moment matrix ``M``, and weights.

        When ``single_panel=False`` (default), maps the two coarse RCIP panels
        ``[0, 1/2]`` and ``[1/2, 1]`` on :math:`t \\in [0, 1]` (``2 * n_coarse``
        columns). When ``single_panel=True``, maps a single coarse panel on
        :math:`[0, 1]` (``n_coarse`` columns), used when coupling an inner
        power-band panel ``[0, 1/2]`` to an outer Gauss buffer panel
        ``[1/2, 1]``.

        Parameters:
            n_coarse: Coarse Gauss-Legendre panel order (defaults to
                ``self.n_coarse``).
            single_panel: If ``True``, use one coarse Gauss panel covering all
                of ``[0, 1]`` instead of splitting at ``1/2``.

        Returns:
            Tuple ``(p_side, m_side, w_coarse)``.
        """
        nc = self.n_coarse if n_coarse is None else int(n_coarse)
        _, gw, _ = _gauss_legendre_rule(nc)
        scale_t = self.nodes ** self.weight_exponent
        if single_panel:
            w_coarse = 0.5 * gw
            p_side = scale_t[:, None] * _legendre_interp_matrix(
                nc, 2.0 * self.nodes - 1.0
            )
            l_fine = _legendre_interp_matrix(nc, 2.0 * self.fine_nodes - 1.0)
            m_side = l_fine.T @ (self.fine_weights[:, None] * self.fine_interp)
            return p_side, m_side, w_coarse

        w_coarse = np.concatenate([0.25 * gw, 0.25 * gw])

        n_pts = self.num_nodes
        p_side = np.zeros((n_pts, 2 * nc), dtype=float)
        in_mask = self.nodes <= 0.5
        out_mask = ~in_mask
        if np.any(in_mask):
            p_side[in_mask, :nc] = (
                scale_t[in_mask, None]
                * _legendre_interp_matrix(nc, 4.0 * self.nodes[in_mask] - 1.0)
            )
        if np.any(out_mask):
            p_side[out_mask, nc:] = (
                scale_t[out_mask, None]
                * _legendre_interp_matrix(nc, 4.0 * self.nodes[out_mask] - 3.0)
            )

        m_side = np.zeros((2 * nc, n_pts), dtype=float)
        f_in = self.fine_nodes <= 0.5
        f_out = ~f_in
        l_in = _legendre_interp_matrix(nc, 4.0 * self.fine_nodes[f_in] - 1.0)
        m_side[:nc, :] = l_in.T @ (
            self.fine_weights[f_in, None] * self.fine_interp[f_in, :]
        )
        l_out = _legendre_interp_matrix(nc, 4.0 * self.fine_nodes[f_out] - 3.0)
        m_side[nc:, :] = l_out.T @ (
            self.fine_weights[f_out, None] * self.fine_interp[f_out, :]
        )
        return p_side, m_side, w_coarse


@lru_cache(maxsize=64)
def build_power_band_basis(
    band: tuple[float, float] = (0.5, 50.0),
    tol: float = 1e-15,
    *,
    kind: str = "dirichlet",
    n_coarse: int = 16,
    include_constant: bool | None = None,
    weight_exponent: float | None = None,
    n_fine_per_panel: int = 20,
    n_fine_levels: int = 95,
    far_levels: int = 3,
    decimal_prec: int = 65,
) -> PowerBandCornerBasis:
    """Build and cache a universal 1D power-band corner basis on ``(0, 1]``.

    Parameters:
        band: Tuple ``(beta_min, beta_max)`` with ``0 < beta_min < beta_max``
            (default ``(0.5, 50.0)``).
        tol: Target tolerance for the truncated Laplace power basis.
        kind: ``"dirichlet"`` (double layer, ``q = 0``, constant included by
            default) or ``"neumann"`` (single layer, ``q = 1 - beta_min``,
            powers shifted by ``-1``, no constant by default).
        n_coarse: Gauss-Legendre panel order for the compressed far-action
            quadrature matrix ``F``.
        include_constant: Override whether to include the constant mode ``1``.
            Defaults to ``True`` for ``"dirichlet"`` and ``False`` for
            ``"neumann"``. Setting ``include_constant=False`` for Dirichlet
            yields a zero-at-tip basis suited to corner-value-split residuals
            and mixed Dirichlet/Neumann corners.
        weight_exponent: Optional override for unknown scaling exponent ``q``
            in ``t**q * rho(t)``. Defaults to ``0.0`` for ``"dirichlet"`` and
            ``1.0 - beta_min`` for ``"neumann"`` (``0.5`` for ``beta_min=0.5``,
            ``0.75`` for mixed ``beta_min=0.25``).
        n_fine_per_panel: Gauss-Legendre nodes per fine dyadic panel
            (default ``20``).
        n_fine_levels: Number of dyadic fine shells down to
            ``2**(-n_fine_levels)`` (default ``95``).
        far_levels: Number of outer dyadic panels in the far-action rule
            (default ``3``, covering ``[1/8, 1/4], [1/4, 1/2], [1/2, 1]`` plus
            a moment-matched inner panel ``[0, 1/8]``).
        decimal_prec: Decimal digits used to invert the collocation matrix.

    Returns:
        Cached :class:`PowerBandCornerBasis` instance.
    """
    beta_min, beta_max = float(band[0]), float(band[1])
    if not (0.0 < beta_min < beta_max):
        raise ValueError(f"Invalid power band {band}; need 0 < min < max.")
    kind_norm = kind.lower()
    if kind_norm not in ("dirichlet", "neumann"):
        raise ValueError(f"kind must be 'dirichlet' or 'neumann', got {kind!r}")

    const_flag = (
        (kind_norm == "dirichlet")
        if include_constant is None
        else bool(include_constant)
    )
    if weight_exponent is None:
        weight_q = 0.0 if kind_norm == "dirichlet" else (1.0 - beta_min)
    else:
        weight_q = float(weight_exponent)
    power_shift = 0.0 if kind_norm == "dirichlet" else 1.0

    gamma = beta_max / beta_min
    table = get_power_band_table(gamma=gamma, tol=tol)
    powers = np.array([beta_min * p for p in table.powers], dtype=float)
    base_nodes = sorted(math.exp(-w / beta_min) for w in table.weights_w)

    const_node: float | None = None
    if const_flag:
        if (
            table.dirichlet_constant_node is not None
            and math.isclose(beta_min, 0.5, rel_tol=1e-12, abs_tol=0.0)
        ):
            const_node = float(table.dirichlet_constant_node)
        else:
            const_node = select_dirichlet_constant_node(
                base_nodes, powers, prec=decimal_prec
            )
        nodes = np.array(sorted([*base_nodes, const_node]), dtype=float)
    else:
        nodes = np.array(base_nodes, dtype=float)

    inv_hi, inv_lo = _invert_collocation_decimal(
        nodes,
        powers,
        include_constant=const_flag,
        weight_exponent=weight_q,
        power_shift=power_shift,
        prec=decimal_prec,
    )

    fx, fw, _ = _gauss_legendre_rule(n_fine_per_panel)
    fine_edges = np.concatenate(
        [
            np.array([0.0]),
            2.0 ** -np.arange(n_fine_levels, -1, -1, dtype=float),
        ]
    )
    fine_nodes = np.concatenate(
        [0.5 * (a + b) + 0.5 * (b - a) * fx for a, b in pairwise(fine_edges)]
    )
    fine_weights = np.concatenate(
        [0.5 * (b - a) * fw for a, b in pairwise(fine_edges)]
    )

    f_fine_hi, f_fine_lo = _eval_dyadic_fine_basis_dd(
        powers,
        include_constant=const_flag,
        power_shift=power_shift,
        n_fine_per_panel=n_fine_per_panel,
        n_fine_levels=n_fine_levels,
    )
    fine_interp, _ = _dd_matmul(f_fine_hi, f_fine_lo, inv_hi, inv_lo)

    gx, gw, _ = _gauss_legendre_rule(n_coarse)
    far_edges = [2.0 ** (-far_levels)] + [
        2.0 ** (-j) for j in range(far_levels - 1, -1, -1)
    ]
    t_outer = np.concatenate(
        [0.5 * (a + b) + 0.5 * (b - a) * gx for a, b in pairwise(far_edges)]
    )
    w_outer = np.concatenate(
        [0.5 * (b - a) * gw for a, b in pairwise(far_edges)]
    )
    t_inner = far_edges[0] * 0.5 * (gx + 1.0)
    far_nodes = np.concatenate([t_outer, t_inner])

    f_out_hi, f_out_lo = _eval_basis_dd(
        t_outer,
        powers,
        include_constant=const_flag,
        power_shift=power_shift,
    )
    e_outer, _ = _dd_matmul(f_out_hi, f_out_lo, inv_hi, inv_lo)
    inner_mask = fine_nodes < far_edges[0]
    l_inner = _legendre_interp_matrix(
        n_coarse, 2.0 * fine_nodes[inner_mask] / far_edges[0] - 1.0
    )
    f_inner = l_inner.T @ (
        fine_weights[inner_mask, None] * fine_interp[inner_mask, :]
    )
    far_matrix = np.vstack([w_outer[:, None] * e_outer, f_inner])

    lebesgue = float(
        np.max(
            np.sum(
                np.abs((fine_nodes ** weight_q)[:, None] * fine_interp),
                axis=1,
            )
        )
    )
    return PowerBandCornerBasis(
        band=(beta_min, beta_max),
        tol=float(tol),
        kind=kind_norm,
        include_constant=const_flag,
        weight_exponent=weight_q,
        power_shift=power_shift,
        powers=powers,
        nodes=nodes,
        constant_node=const_node,
        fine_edges=fine_edges,
        fine_nodes=fine_nodes,
        fine_weights=fine_weights,
        fine_interp=fine_interp,
        far_nodes=far_nodes,
        far_matrix=far_matrix,
        n_coarse=int(n_coarse),
        n_fine_per_panel=int(n_fine_per_panel),
        n_fine_levels=int(n_fine_levels),
        lebesgue_norm=lebesgue,
        inv_collocation_hi=inv_hi,
        inv_collocation_lo=inv_lo,
    )


# ---------------------------------------------------------------------------
# RCIP-compatible corner options, compressed operator R, and dyadic recursion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CornerOptions:
    """Configuration for a 2D corner discretization and RCIP interface.

    Parameters:
        basis: Corner basis choice: ``"power_band"`` or ``"dyadic_rcip"``.
        band: Power range ``(beta_min, beta_max)`` for Dirichlet densities
            (default ``(0.5, 50.0)``).
        power_tol: Truncation tolerance for the power-band table.
        kind: Boundary condition kind (``"dirichlet"`` or ``"neumann"``).
        n_coarse: Gauss-Legendre order per coarse panel (default ``16``).
        split_corner_value: Whether to subtract the corner density constant
            when evaluating near-corner gradients.
        project_rings: Whether to project out the constant mode on every
            dyadic ring during backward recursion unwinding.
        outer_shells: Number of outer dyadic RCIP shells wrapped around the
            terminal power-band block (``0`` replaces the entire dyadic tail;
            ``m > 0`` places the power-band block on ``[0, H * 2**-m]`` and
            runs ``m`` outer Gauss-Legendre shells).
        include_constant: Optional override for the Dirichlet constant mode
            in the power-band basis.
    """

    basis: str = "power_band"
    band: tuple[float, float] = (0.5, 50.0)
    power_tol: float = 1e-15
    kind: str = "dirichlet"
    n_coarse: int = 16
    split_corner_value: bool = True
    project_rings: bool = True
    outer_shells: int = 0
    include_constant: bool | None = None


@dataclass(frozen=True)
class _DyadicShellLevel:
    """One 6-panel dyadic RCIP shell step for downward density unwinding."""

    u_mat: np.ndarray
    v_mat: np.ndarray
    x_mat: np.ndarray
    r_prev: np.ndarray
    scale_factor: float


def _rcip_prolong_restrict_1d(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return 1-panel coarse-to-2-half interpolation and moment restriction."""
    x, w, _ = _gauss_legendre_rule(n)
    interp_mat = _legendre_interp_matrix(
        n, np.concatenate([0.5 * (x - 1.0), 0.5 * (x + 1.0)])
    )
    w_fine = 0.5 * np.concatenate([w, w])
    restrict_mat = (w_fine[:, None] * interp_mat) / w[None, :]
    return interp_mat, restrict_mat


def _rcip_step_ccw(
    r_prev: np.ndarray,
    u_mat: np.ndarray,
    v_mat: np.ndarray,
    d_oo: np.ndarray,
    interp_1d: np.ndarray,
    restrict_1d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Perform one Helsing RCIP block step in CCW 4-panel star ordering.

    Star panels are ordered ``[side1_out, side1_in, side0_in, side0_out]``,
    with 6-panel refined blocks split into inner 4 panels ``1..4`` and outer
    2 panels ``0, 5``.
    """
    n = interp_1d.shape[1]
    m = 2 * n
    va = v_mat @ r_prev
    x_mat = np.linalg.inv(d_oo - va @ u_mat)
    au = r_prev @ u_mat

    w_au = np.vstack([restrict_1d.T @ au[:m], restrict_1d.T @ au[m:]])
    va_p = np.hstack([va[:, :m] @ interp_1d, va[:, m:] @ interp_1d])
    g_mat = w_au @ x_mat

    r_left = np.vstack([restrict_1d.T @ r_prev[:m], restrict_1d.T @ r_prev[m:]])
    r_center = np.hstack(
        [r_left[:, :m] @ interp_1d, r_left[:, m:] @ interp_1d]
    )

    r_next = np.empty((4 * n, 4 * n), dtype=float)
    inner = np.r_[n : 3 * n]
    outer = np.r_[0:n, 3 * n : 4 * n]
    r_next[np.ix_(inner, inner)] = r_center + g_mat @ va_p
    r_next[np.ix_(inner, outer)] = -g_mat
    r_next[np.ix_(outer, inner)] = -x_mat @ va_p
    r_next[np.ix_(outer, outer)] = x_mat
    return r_next, x_mat


def _wedge_opposite_kernel(
    r_tgt: np.ndarray,
    r_src: np.ndarray,
    opening_angle: float,
    kind: str,
) -> np.ndarray:
    """Evaluate opposite-side straight-wedge kernel ``K~`` without weights.

    For Dirichlet (``K~ = -2K``) returns ``+r_t * sin(om) / (pi * |d|^2)``;
    for Neumann (``K~ = 2K'``) returns ``-r_s * sin(om) / (pi * |d|^2)``.
    """
    sin_om = math.sin(opening_angle)
    cos_om = math.cos(opening_angle)
    rt = r_tgt[:, None]
    rs = r_src[None, :]
    r2 = rt * rt + rs * rs - 2.0 * rt * rs * cos_om
    if kind == "dirichlet":
        return (sin_om / math.pi) * (rt / r2)
    return -(sin_om / math.pi) * (rs / r2)


def _wedge_6panel_blocks_ccw(
    opening_angle: float,
    n_coarse: int,
    kind: str,
    *,
    aspect_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 6-panel straight-wedge blocks ``(k_in, u, v, d_oo)`` in CCW order.

    Panels on side 1 (scaled by ``aspect_ratio``) run CW-to-CCW from outer to
    tip: ``[1, 2], [1/2, 1], [0, 1/2]`` (reversed nodes). Panels on side 0
    (unit scale) run from tip to outer: ``[0, 1/2], [1/2, 1], [1, 2]``.
    """
    gx, gw, _ = _gauss_legendre_rule(n_coarse)
    # 6 panels in CCW order: (branch, r_lo, r_hi, scale)
    specs = [
        (1, 1.0, 2.0, aspect_ratio),
        (1, 0.5, 1.0, aspect_ratio),
        (1, 0.0, 0.5, aspect_ratio),
        (0, 0.0, 0.5, 1.0),
        (0, 0.5, 1.0, 1.0),
        (0, 1.0, 2.0, 1.0),
    ]
    r_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    b_list: list[int] = []
    for branch, a, b, scale in specs:
        sgn = 1.0 if branch == 0 else -1.0
        r_p = scale * (0.5 * (a + b) + 0.5 * (b - a) * sgn * gx)
        w_p = scale * 0.5 * (b - a) * gw
        r_list.append(r_p)
        w_list.append(w_p)
        b_list.append(branch)

    n_tot = 6 * n_coarse
    k_full = np.zeros((n_tot, n_tot), dtype=float)
    for i in range(6):
        sl_i = slice(i * n_coarse, (i + 1) * n_coarse)
        for j in range(6):
            if b_list[i] == b_list[j]:
                continue
            sl_j = slice(j * n_coarse, (j + 1) * n_coarse)
            k_full[sl_i, sl_j] = (
                _wedge_opposite_kernel(
                    r_list[i], r_list[j], opening_angle, kind
                )
                * w_list[j][None, :]
            )
    inner = np.r_[n_coarse : 5 * n_coarse]
    outer = np.r_[0:n_coarse, 5 * n_coarse : 6 * n_coarse]
    k_in = k_full[np.ix_(inner, inner)]
    u_mat = k_full[np.ix_(inner, outer)]
    v_mat = k_full[np.ix_(outer, inner)]
    d_oo = np.eye(2 * n_coarse, dtype=float) + k_full[np.ix_(outer, outer)]
    return k_in, u_mat, v_mat, d_oo


def _ccw_to_rcip3d_permutation(n_coarse: int) -> np.ndarray:
    """Return index permutation from CCW star order to ``[C+, C-, B+, B-]``.

    CCW star panels are ``[side1_out(rev), side1_in(rev), side0_in, side0_out]``.
    ``rcip_3d`` ordering (matching ``WedgeRCIPBlock.r_cb`` in
    :mod:`volumential.fmm.recursive_3d_rcip`) is
    ``[side0_in(asc), side1_in(asc), side0_out(asc), side1_out(asc)]``.
    """
    n = n_coarse
    idx_s0_in = np.arange(2 * n, 3 * n)
    idx_s1_in = np.arange(n, 2 * n)[::-1]
    idx_s0_out = np.arange(3 * n, 4 * n)
    idx_s1_out = np.arange(0, n)[::-1]
    return np.concatenate([idx_s0_in, idx_s1_in, idx_s0_out, idx_s1_out])


@dataclass(frozen=True)
class CornerBlock:
    """Compressed corner operator ``R`` and expansion handle for a 2D corner.

    Provides the shared interface between ``basis="power_band"``, hybrid
    power-band-in-dyadic-recursion, and ``basis="dyadic_rcip"`` on a 4-panel
    corner zone :math:`[0, H]` on both incident sides.

    Parameters:
        opening_angle: Interior opening angle :math:`\\omega \\in (0, 2\\pi)`.
        kind: ``"dirichlet"`` or ``"neumann"``.
        basis_type: ``"power_band"``, ``"hybrid_power_band_rcip"``, or
            ``"dyadic_rcip"``.
        n_coarse: Gauss-Legendre order per coarse star panel.
        panel_ordering: ``"ccw"`` (2D polygon counterclockwise star) or
            ``"rcip_3d"`` (``[C+, C-, B+, B-]`` ordering for 3D edge RCIP).
        aspect_ratio: Ratio ``H_side1 / H_side0`` (default ``1.0``).
        prolongation: Matrix ``P`` mapping coarse star values (``4*n_coarse``)
            to inner band RHS values (``2*num_nodes``), or ``None`` for pure
            dyadic RCIP.
        compressed_inverse: Compressed inverse matrix ``R`` of shape
            ``(4*n_coarse, 4*n_coarse)``.
        inner_matrix: 2-side power-band system matrix ``A_bb = I + K_bb``
            (ordered ``[side 1, side 0]``), or ``None`` for pure dyadic RCIP.
        inner_lu: LU factorization of ``inner_matrix`` for fast expansion.
        power_basis: Underlying :class:`PowerBandCornerBasis`, if applicable.
        outer_shells: Number of outer dyadic shells above the terminal block.
        coupled_star_lu: LU factorization of the coupled inner-band + outer-Gauss
            4-panel star system for exact power-band/hybrid expansion.
        rcip_levels: Outer dyadic shell records for exact downward unwinding.
        rcip_fixed_blocks: Tuple ``(u, v, r_star, x_star)`` for pure
            fixed-point dyadic RCIP unwinding.
    """

    opening_angle: float
    kind: str
    basis_type: str
    n_coarse: int
    panel_ordering: str
    aspect_ratio: float
    prolongation: np.ndarray | None
    compressed_inverse: np.ndarray
    inner_matrix: np.ndarray | None
    inner_lu: tuple[np.ndarray, np.ndarray] | None
    power_basis: PowerBandCornerBasis | None
    outer_shells: int
    coupled_star_lu: tuple[np.ndarray, np.ndarray] | None = None
    rcip_levels: tuple[_DyadicShellLevel, ...] | None = None
    rcip_fixed_blocks: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ] | None = None

    def expand(
        self,
        coarse_rhs: np.ndarray,
        *,
        corner_radius: float = 1.0,
        project_rings: bool = False,
        deep_levels: int = 45,
    ) -> list[tuple[int, float, float, np.ndarray]]:
        """Expand coarse star RHS values into fine panel density samples.

        Parameters:
            coarse_rhs: 1D array of length ``4 * n_coarse`` in
                ``self.panel_ordering`` containing the right-hand side on the
                4 coarse star panels.
            corner_radius: Physical corner zone length ``H`` on side 0
                (side 1 has length ``aspect_ratio * H``).
            project_rings: If ``True``, subtract the corner-extrapolated
                constant mode from the inner RHS after each dyadic shell step
                (relevant when ``outer_shells > 0`` or ``dyadic_rcip``).
            deep_levels: Number of downward shells to unwind for pure
                fixed-point ``dyadic_rcip``.

        Returns:
            List of ``(branch, r_lo, r_hi, values)`` tuples, where
            ``branch in (0, 1)`` (0 = leaving side, 1 = arriving side),
            ``[r_lo, r_hi]`` is the panel's radial interval, and ``values``
            contains the density at Gauss-Legendre nodes ordered in
            counterclockwise boundary orientation (ascending ``r`` on branch 0,
            descending ``r`` on branch 1).
        """
        y = np.asarray(coarse_rhs, dtype=float).copy()
        n = self.n_coarse
        if self.panel_ordering == "rcip_3d":
            perm = _ccw_to_rcip3d_permutation(n)
            y_ccw = np.empty_like(y)
            y_ccw[perm] = y
            y = y_ccw

        interp_1d, _ = _rcip_prolong_restrict_1d(n)
        ev_tip_s1 = _legendre_interp_matrix(n, np.array([1.0]))[0]
        ev_tip_s0 = _legendre_interp_matrix(n, np.array([-1.0]))[0]

        def _project_ccw(vec: np.ndarray) -> np.ndarray:
            out = vec.copy()
            c1 = float(ev_tip_s1 @ out[n : 2 * n])
            c0 = float(ev_tip_s0 @ out[2 * n : 3 * n])
            out[: 2 * n] -= c1
            out[2 * n :] -= c0
            return out

        panels_out: list[tuple[int, float, float, np.ndarray]] = []
        h_cur = float(corner_radius)
        h_scale_1 = self.aspect_ratio

        if self.basis_type == "dyadic_rcip":
            if project_rings:
                y = _project_ccw(y)
            if self.rcip_levels is not None:
                for lvl in reversed(self.rcip_levels):
                    p_vec = np.concatenate(
                        [
                            interp_1d @ y[n : 2 * n],
                            interp_1d @ y[2 * n : 3 * n],
                        ]
                    )
                    q_vec = np.concatenate([y[:n], y[3 * n :]])
                    w_out = lvl.x_mat @ (
                        q_vec - lvl.v_mat @ (lvl.r_prev @ p_vec)
                    )
                    y = p_vec - lvl.u_mat @ w_out
                    if project_rings:
                        y = _project_ccw(y)
                    panels_out.append(
                        (1, 0.5 * h_cur * h_scale_1, h_cur * h_scale_1, w_out[:n])
                    )
                    panels_out.append((0, 0.5 * h_cur, h_cur, w_out[n:]))
                    h_cur *= 0.5
                r_base = (
                    self.rcip_levels[0].r_prev
                    if self.rcip_levels
                    else self.compressed_inverse
                )
                tip_vals = r_base @ y
            else:
                assert self.rcip_fixed_blocks is not None
                u_mat, v_mat, r_star, x_star = self.rcip_fixed_blocks
                for _ in range(deep_levels):
                    p_vec = np.concatenate(
                        [
                            interp_1d @ y[n : 2 * n],
                            interp_1d @ y[2 * n : 3 * n],
                        ]
                    )
                    q_vec = np.concatenate([y[:n], y[3 * n :]])
                    w_out = x_star @ (q_vec - v_mat @ (r_star @ p_vec))
                    y = p_vec - u_mat @ w_out
                    if project_rings:
                        y = _project_ccw(y)
                    panels_out.append(
                        (1, 0.5 * h_cur * h_scale_1, h_cur * h_scale_1, w_out[:n])
                    )
                    panels_out.append((0, 0.5 * h_cur, h_cur, w_out[n:]))
                    h_cur *= 0.5
                tip_vals = r_star @ y
            panels_out.extend(
                [
                    (
                        1,
                        0.5 * h_cur * h_scale_1,
                        h_cur * h_scale_1,
                        tip_vals[:n],
                    ),
                    (
                        1,
                        0.0,
                        0.5 * h_cur * h_scale_1,
                        tip_vals[n : 2 * n],
                    ),
                    (0, 0.0, 0.5 * h_cur, tip_vals[2 * n : 3 * n]),
                    (0, 0.5 * h_cur, h_cur, tip_vals[3 * n :]),
                ]
            )
            return panels_out

        # Power-band (outer_shells == 0) or hybrid (outer_shells > 0)
        if self.rcip_levels:
            if project_rings:
                y = _project_ccw(y)
            for lvl in reversed(self.rcip_levels):
                p_vec = np.concatenate(
                    [
                        interp_1d @ y[n : 2 * n],
                        interp_1d @ y[2 * n : 3 * n],
                    ]
                )
                q_vec = np.concatenate([y[:n], y[3 * n :]])
                w_out = lvl.x_mat @ (
                    q_vec - lvl.v_mat @ (lvl.r_prev @ p_vec)
                )
                y = p_vec - lvl.u_mat @ w_out
                if project_rings:
                    y = _project_ccw(y)
                panels_out.append(
                    (1, 0.5 * h_cur * h_scale_1, h_cur * h_scale_1, w_out[:n])
                )
                panels_out.append((0, 0.5 * h_cur, h_cur, w_out[n:]))
                h_cur *= 0.5

        assert self.power_basis is not None
        assert self.prolongation is not None
        assert self.coupled_star_lu is not None
        pb = self.power_basis
        p_ccw = self.prolongation
        if self.panel_ordering == "rcip_3d":
            perm = _ccw_to_rcip3d_permutation(n)
            p_ccw = np.empty_like(self.prolongation)
            p_ccw[:, perm] = self.prolongation

        # Solve coupled inner-band [0, H/2] + outer-Gauss [H/2, H] system:
        # unknowns are [band_s1, band_s0, outer_s1, outer_s0].
        sol_vec = lu_solve(self.coupled_star_lu, p_ccw @ y)
        n_b = pb.num_nodes
        y_band_s1 = sol_vec[:n_b]
        y_band_s0 = sol_vec[n_b : 2 * n_b]
        y_out_s1 = sol_vec[2 * n_b : 2 * n_b + n]
        y_out_s0 = sol_vec[2 * n_b + n :]

        panels_out.append(
            (1, 0.5 * h_cur * h_scale_1, h_cur * h_scale_1, y_out_s1)
        )
        panels_out.append((0, 0.5 * h_cur, h_cur, y_out_s0))

        h_in = 0.5 * h_cur
        rho_s1 = pb.fine_interp @ y_band_s1
        rho_s0 = pb.fine_interp @ y_band_s0
        nf = pb.n_fine_per_panel
        edges = pb.fine_edges
        for q in range(len(edges) - 1):
            a_e = float(edges[q])
            b_e = float(edges[q + 1])
            sl = slice(q * nf, (q + 1) * nf)
            # Branch 1 runs CCW in decreasing r, so reverse panel node order.
            panels_out.append(
                (
                    1,
                    h_in * h_scale_1 * a_e,
                    h_in * h_scale_1 * b_e,
                    rho_s1[sl][::-1],
                )
            )
            panels_out.append((0, h_in * a_e, h_in * b_e, rho_s0[sl]))
        return panels_out


def build_power_band_corner_operator(
    opening_angle: float,
    options: CornerOptions | None = None,
    *,
    panel_ordering: str = "ccw",
    aspect_ratio: float = 1.0,
) -> CornerBlock:
    """Build the power-band compressed corner operator ``R`` for a 2D wedge.

    Forms the 2-side power-band corner system :math:`A_{bb} = I + K_{bb}` on
    a straight wedge of opening angle ``opening_angle`` and compresses it onto
    the 4-panel coarse RCIP star via

    .. math::

       R = W_c^{-1} M A_{bb}^{-1} P.

    When ``options.outer_shells > 0``, initializes the dyadic RCIP recursion
    with :math:`R_0 = R_{\\text{power\\_band}}` and wraps ``outer_shells``
    Gauss-Legendre dyadic shells around it (Use 2).

    Parameters:
        opening_angle: Interior corner opening angle in radians
            (``0 < opening_angle < 2*pi``).
        options: :class:`CornerOptions` controlling the band, tolerance,
            boundary condition kind, coarse panel order, and outer shells.
        panel_ordering: ``"ccw"`` for 2D polygon CCW star ordering
            ``[side1_out, side1_in, side0_in, side0_out]``, or ``"rcip_3d"``
            for ``[C+, C-, B+, B-]`` ordering matching 3D edge RCIP.
        aspect_ratio: Positive ratio ``H_side1 / H_side0`` (default ``1.0``).

    Returns:
        :class:`CornerBlock` ready to plug into a coarse BIE or RCIP solver.
    """
    if not (0.0 < opening_angle < 2.0 * math.pi):
        raise ValueError(
            f"opening_angle must lie in (0, 2*pi), got {opening_angle}"
        )
    if aspect_ratio <= 0.0:
        raise ValueError(f"aspect_ratio must be positive, got {aspect_ratio}")
    if panel_ordering not in ("ccw", "rcip_3d"):
        raise ValueError(
            f"panel_ordering must be 'ccw' or 'rcip_3d', got {panel_ordering!r}"
        )

    opts = CornerOptions() if options is None else options
    pb = build_power_band_basis(
        band=opts.band,
        tol=opts.power_tol,
        kind=opts.kind,
        n_coarse=opts.n_coarse,
        include_constant=opts.include_constant,
    )
    n_b = pb.num_nodes
    nc = opts.n_coarse
    scale_t = pb.nodes ** pb.weight_exponent

    # 2-side power-band block on the inner panel [0, 1/2]
    # Ordered [side 1 (length 0.5*aspect_ratio), side 0 (length 0.5)]
    r_t1 = 0.5 * aspect_ratio * pb.nodes
    r_s1 = 0.5 * aspect_ratio * pb.fine_nodes
    w_s1 = 0.5 * aspect_ratio * pb.fine_weights
    r_t0 = 0.5 * pb.nodes
    r_s0 = 0.5 * pb.fine_nodes
    w_s0 = 0.5 * pb.fine_weights

    k_10 = (
        scale_t[:, None]
        * (
            _wedge_opposite_kernel(r_t1, r_s0, opening_angle, opts.kind)
            * w_s0[None, :]
        )
        @ pb.fine_interp
    )
    k_01 = (
        scale_t[:, None]
        * (
            _wedge_opposite_kernel(r_t0, r_s1, opening_angle, opts.kind)
            * w_s1[None, :]
        )
        @ pb.fine_interp
    )

    a_bb = np.eye(2 * n_b, dtype=float)
    a_bb[:n_b, n_b:] = k_10
    a_bb[n_b:, :n_b] = k_01
    lu_bb = lu_factor(a_bb)

    # Couple the inner power-band panels [0, 1/2] with the outer Gauss buffer
    # panels [1/2, 1] so every column of the 4-panel coarse prolongation P is
    # smooth on its panel and R matches dyadic RCIP entry-for-entry.
    p_in_1d, m_in_1d, w_in_1d = pb.coarse_prolongation_and_moments(
        nc, single_panel=True
    )
    wm_in_1d = m_in_1d / w_in_1d[:, None]
    gx, gw, _ = _gauss_legendre_rule(nc)
    r_o1 = aspect_ratio * (0.75 - 0.25 * gx)
    w_o1 = aspect_ratio * 0.25 * gw
    r_o0 = 0.75 + 0.25 * gx
    w_o0 = 0.25 * gw

    k_io = np.zeros((2 * n_b, 2 * nc), dtype=float)
    k_io[:n_b, nc:] = (
        scale_t[:, None]
        * _wedge_opposite_kernel(r_t1, r_o0, opening_angle, opts.kind)
        * w_o0[None, :]
    )
    k_io[n_b:, :nc] = (
        scale_t[:, None]
        * _wedge_opposite_kernel(r_t0, r_o1, opening_angle, opts.kind)
        * w_o1[None, :]
    )

    k_oi = np.zeros((2 * nc, 2 * n_b), dtype=float)
    k_oi[:nc, n_b:] = (
        _wedge_opposite_kernel(r_o1, r_s0, opening_angle, opts.kind)
        * w_s0[None, :]
    ) @ pb.fine_interp
    k_oi[nc:, :n_b] = (
        _wedge_opposite_kernel(r_o0, r_s1, opening_angle, opts.kind)
        * w_s1[None, :]
    ) @ pb.fine_interp

    k_oo = np.zeros((2 * nc, 2 * nc), dtype=float)
    k_oo[:nc, nc:] = (
        _wedge_opposite_kernel(r_o1, r_o0, opening_angle, opts.kind)
        * w_o0[None, :]
    )
    k_oo[nc:, :nc] = (
        _wedge_opposite_kernel(r_o0, r_o1, opening_angle, opts.kind)
        * w_o1[None, :]
    )

    a_star = np.block(
        [[a_bb, k_io], [k_oi, np.eye(2 * nc, dtype=float) + k_oo]]
    )
    lu_star = lu_factor(a_star)

    # Map CCW 4-panel RHS [o1, i1, i0, o0] -> [band_s1, band_s0, o1, o0]
    p_ccw = np.zeros((2 * n_b + 2 * nc, 4 * nc), dtype=float)
    p_ccw[:n_b, nc : 2 * nc] = p_in_1d[:, ::-1]
    p_ccw[n_b : 2 * n_b, 2 * nc : 3 * nc] = p_in_1d
    p_ccw[2 * n_b : 2 * n_b + nc, :nc] = np.eye(nc, dtype=float)
    p_ccw[2 * n_b + nc :, 3 * nc :] = np.eye(nc, dtype=float)

    # Compress [band_s1, band_s0, o1, o0] -> CCW 4-panel [o1, i1, i0, o0]
    wm_ccw = np.zeros((4 * nc, 2 * n_b + 2 * nc), dtype=float)
    wm_ccw[:nc, 2 * n_b : 2 * n_b + nc] = np.eye(nc, dtype=float)
    wm_ccw[nc : 2 * nc, :n_b] = wm_in_1d[::-1, :]
    wm_ccw[2 * nc : 3 * nc, n_b : 2 * n_b] = wm_in_1d
    wm_ccw[3 * nc :, 2 * n_b + nc :] = np.eye(nc, dtype=float)

    r_ccw = wm_ccw @ lu_solve(lu_star, p_ccw)

    levels_list: list[_DyadicShellLevel] = []
    if opts.outer_shells > 0:
        interp_1d, restrict_1d = _rcip_prolong_restrict_1d(nc)
        _, u_mat, v_mat, d_oo = _wedge_6panel_blocks_ccw(
            opening_angle, nc, opts.kind, aspect_ratio=aspect_ratio
        )
        r_cur = r_ccw
        for step_idx in range(opts.outer_shells):
            r_next, x_mat = _rcip_step_ccw(
                r_cur, u_mat, v_mat, d_oo, interp_1d, restrict_1d
            )
            levels_list.append(
                _DyadicShellLevel(
                    u_mat=u_mat,
                    v_mat=v_mat,
                    x_mat=x_mat,
                    r_prev=r_cur,
                    scale_factor=2.0 ** (step_idx + 1 - opts.outer_shells),
                )
            )
            r_cur = r_next
        r_ccw = r_cur

    if panel_ordering == "rcip_3d":
        perm = _ccw_to_rcip3d_permutation(nc)
        r_out = r_ccw[np.ix_(perm, perm)]
        p_out = p_ccw[:, perm]
    else:
        r_out = r_ccw
        p_out = p_ccw

    btype = (
        "hybrid_power_band_rcip" if opts.outer_shells > 0 else "power_band"
    )
    return CornerBlock(
        opening_angle=float(opening_angle),
        kind=opts.kind.lower(),
        basis_type=btype,
        n_coarse=nc,
        panel_ordering=panel_ordering,
        aspect_ratio=float(aspect_ratio),
        prolongation=p_out,
        compressed_inverse=r_out,
        inner_matrix=a_bb,
        inner_lu=lu_bb,
        power_basis=pb,
        outer_shells=int(opts.outer_shells),
        coupled_star_lu=lu_star,
        rcip_levels=tuple(levels_list) if levels_list else None,
    )


def build_dyadic_rcip_corner_operator(
    opening_angle: float,
    *,
    kind: str = "dirichlet",
    n_coarse: int = 16,
    n_levels: int | None = None,
    panel_ordering: str = "ccw",
    aspect_ratio: float = 1.0,
    max_fixed_point_steps: int = 400,
) -> CornerBlock:
    """Build a reference dyadic RCIP compressed corner operator ``R``.

    Constructs the scale-invariant Helsing RCIP compressed inverse on the exact
    same 4-panel corner star as :func:`build_power_band_corner_operator` so
    both bases can be compared directly on ``R`` and swapped by one option.

    Parameters:
        opening_angle: Interior corner opening angle in radians.
        kind: ``"dirichlet"`` or ``"neumann"``.
        n_coarse: Gauss-Legendre order per coarse star panel.
        n_levels: Fixed number of dyadic recursion steps, or ``None`` to
            iterate to the wedge fixed point :math:`R^*`.
        panel_ordering: ``"ccw"`` or ``"rcip_3d"``.
        aspect_ratio: Positive ratio ``H_side1 / H_side0``.
        max_fixed_point_steps: Maximum iterations for fixed-point convergence.

    Returns:
        :class:`CornerBlock` with ``basis_type="dyadic_rcip"``.
    """
    kind_norm = kind.lower()
    if kind_norm not in ("dirichlet", "neumann"):
        raise ValueError(f"kind must be 'dirichlet' or 'neumann', got {kind!r}")
    if panel_ordering not in ("ccw", "rcip_3d"):
        raise ValueError(
            f"panel_ordering must be 'ccw' or 'rcip_3d', got {panel_ordering!r}"
        )

    interp_1d, restrict_1d = _rcip_prolong_restrict_1d(n_coarse)
    k_in, u_mat, v_mat, d_oo = _wedge_6panel_blocks_ccw(
        opening_angle, n_coarse, kind_norm, aspect_ratio=aspect_ratio
    )
    r_cur = np.linalg.inv(np.eye(4 * n_coarse, dtype=float) + k_in)

    levels_list: list[_DyadicShellLevel] | None = None
    fixed_blocks: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ] | None = None

    if n_levels is not None:
        levels_list = []
        for idx in range(n_levels):
            r_next, x_mat = _rcip_step_ccw(
                r_cur, u_mat, v_mat, d_oo, interp_1d, restrict_1d
            )
            levels_list.append(
                _DyadicShellLevel(
                    u_mat=u_mat,
                    v_mat=v_mat,
                    x_mat=x_mat,
                    r_prev=r_cur,
                    scale_factor=2.0 ** (idx + 1 - n_levels),
                )
            )
            r_cur = r_next
    else:
        old_diff = 1.0
        x_last = np.eye(2 * n_coarse, dtype=float)
        for _ in range(max_fixed_point_steps):
            r_next, x_last = _rcip_step_ccw(
                r_cur, u_mat, v_mat, d_oo, interp_1d, restrict_1d
            )
            diff = float(
                np.linalg.norm(r_next - r_cur)
                / max(np.linalg.norm(r_next), 1e-300)
            )
            r_cur = r_next
            if diff < 4e-16 or (diff < 1e-13 and diff > 0.75 * old_diff):
                break
            old_diff = diff
        fixed_blocks = (u_mat, v_mat, r_cur, x_last)

    if panel_ordering == "rcip_3d":
        perm = _ccw_to_rcip3d_permutation(n_coarse)
        r_out = r_cur[np.ix_(perm, perm)]
    else:
        r_out = r_cur

    return CornerBlock(
        opening_angle=float(opening_angle),
        kind=kind_norm,
        basis_type="dyadic_rcip",
        n_coarse=n_coarse,
        panel_ordering=panel_ordering,
        aspect_ratio=float(aspect_ratio),
        prolongation=None,
        compressed_inverse=r_out,
        inner_matrix=None,
        inner_lu=None,
        power_basis=None,
        outer_shells=int(n_levels or 0),
        rcip_levels=tuple(levels_list) if levels_list is not None else None,
        rcip_fixed_blocks=fixed_blocks,
    )


# ---------------------------------------------------------------------------
# 2D polygon / circular-arc domain with exact corner-relative offsets
# ---------------------------------------------------------------------------


def _sinc_rad(x: np.ndarray) -> np.ndarray:
    """Compute ``sin(x) / x`` accurately near ``x = 0``."""
    return np.sinc(x / math.pi)


class PolygonDomain2D:
    """2D piecewise-smooth domain with straight or constant-curvature sides.

    Every boundary point is parameterized by ``(corner, branch, r)``, where
    ``branch = 0`` moves counterclockwise along the side leaving ``corner`` and
    ``branch = 1`` moves clockwise along the side arriving at ``corner``.
    Displacements between points sharing a corner are always computed from
    their corner-relative offsets to avoid catastrophic cancellation near tips.

    Parameters:
        name: Human-readable domain identifier.
        vertices: Sequence of complex vertex coordinates in counterclockwise
            order.
        curvatures: Optional signed curvatures (positive for convex outward
            circular arcs; zero for straight sides).
    """

    def __init__(
        self,
        name: str,
        vertices: Sequence[complex],
        curvatures: Sequence[float] | None = None,
    ) -> None:
        self.name = name
        self.vertices = np.asarray(vertices, dtype=complex)
        self.num_vertices = len(self.vertices)
        next_v = np.roll(self.vertices, -1)
        chords = next_v - self.vertices
        self.curvatures = (
            np.zeros(self.num_vertices, dtype=float)
            if curvatures is None
            else np.asarray(curvatures, dtype=float)
        )
        half_angles = np.arcsin(self.curvatures * np.abs(chords) / 2.0)
        safe_kap = np.where(self.curvatures == 0.0, 1.0, self.curvatures)
        self.side_lengths = np.where(
            self.curvatures == 0.0,
            np.abs(chords),
            2.0 * half_angles / safe_kap,
        )
        phi0 = np.angle(chords) - half_angles
        phi1 = np.angle(chords) + half_angles
        self.tangent_out = np.exp(1j * phi0)
        self.tangent_in = -np.exp(1j * np.roll(phi1, 1))
        self.opening_angles = np.mod(
            np.angle(self.tangent_in / self.tangent_out), 2.0 * math.pi
        )
        self.diameter = float(
            max(
                abs(a - b)
                for a in self.vertices
                for b in self.vertices
            )
        )
        self.shorter_side = np.minimum(
            self.side_lengths, np.roll(self.side_lengths, 1)
        )
        self.is_straight = bool(np.all(self.curvatures == 0.0))

    def boundary_points(
        self,
        corner: int | np.ndarray,
        branch: int | np.ndarray,
        r: np.ndarray,
        *,
        flatten_curvature: bool = False,
    ) -> BoundaryPoints2D:
        """Construct vectorized boundary points with exact corner offsets."""
        return BoundaryPoints2D(
            self, corner, branch, r, flatten_curvature=flatten_curvature
        )


class BoundaryPoints2D:
    """Vectorized boundary samples carrying exact corner-relative offsets.

    Parameters:
        domain: Parent :class:`PolygonDomain2D`.
        corner: Corner index (or array of indices).
        branch: Side branch ``0`` (leaving) or ``1`` (arriving).
        r: Arc-length distance(s) from the corner.
        flatten_curvature: If ``True``, project onto the straight tangent wedge.
    """

    def __init__(
        self,
        domain: PolygonDomain2D,
        corner: int | np.ndarray,
        branch: int | np.ndarray,
        r: np.ndarray,
        *,
        flatten_curvature: bool = False,
    ) -> None:
        r_arr = np.asarray(r, dtype=float)
        cor_arr = np.broadcast_to(np.asarray(corner), r_arr.shape).astype(int)
        br_arr = np.broadcast_to(np.asarray(branch), r_arr.shape).astype(int)
        self.domain = domain
        self.corner = cor_arr
        self.branch = br_arr
        self.r = r_arr
        self.side = np.where(
            br_arr == 0, cor_arr, (cor_arr - 1) % domain.num_vertices
        )
        kap = (
            np.zeros(r_arr.shape, dtype=float)
            if flatten_curvature
            else domain.curvatures[self.side]
        )
        self.curvature = kap
        sgn = np.where(br_arr == 0, 1.0, -1.0)
        unit_dir = np.where(
            br_arr == 0,
            domain.tangent_out[cor_arr],
            domain.tangent_in[cor_arr],
        )
        self.offset = (
            unit_dir
            * r_arr
            * np.exp(0.5j * sgn * kap * r_arr)
            * _sinc_rad(0.5 * kap * r_arr)
        )
        self.z = domain.vertices[cor_arr] + self.offset
        self.tangent = sgn * unit_dir * np.exp(1j * sgn * kap * r_arr)
        self.normal = -1j * self.tangent
        self.arc_s = np.where(
            br_arr == 0, r_arr, domain.side_lengths[self.side] - r_arr
        )

    def __len__(self) -> int:
        return len(self.r)


@dataclass(frozen=True)
class _BoundaryPanel:
    """Single boundary panel ``[r_lo, r_hi]`` on a corner branch."""

    corner: int
    branch: int
    r_lo: float
    r_hi: float

    @property
    def length(self) -> float:
        """Arc length of the panel."""
        return self.r_hi - self.r_lo

    def map_r(self, xi: np.ndarray) -> np.ndarray:
        """Map reference nodes ``xi in [-1, 1]`` to CCW-ordered radii."""
        sgn = 1.0 if self.branch == 0 else -1.0
        return 0.5 * (self.r_lo + self.r_hi) + 0.5 * self.length * sgn * xi


def _boundary_displacements(
    x_pts: BoundaryPoints2D, y_pts: BoundaryPoints2D
) -> tuple[np.ndarray, np.ndarray]:
    """Return cancellation-free ``x - y`` and same-side mask."""
    disp = x_pts.z[:, None] - y_pts.z[None, :]
    same_corner = x_pts.corner[:, None] == y_pts.corner[None, :]
    disp = np.where(
        same_corner, x_pts.offset[:, None] - y_pts.offset[None, :], disp
    )
    same_side = x_pts.side[:, None] == y_pts.side[None, :]
    return disp, same_side


def _bie_kernel_matrix(
    x_pts: BoundaryPoints2D,
    y_pts: BoundaryPoints2D,
    kind: str,
) -> np.ndarray:
    """Evaluate unweighted BIE kernel ``-2K`` (Dirichlet) or ``2K'`` (Neumann)."""
    disp, same_side = _boundary_displacements(x_pts, y_pts)
    r2 = np.where(same_side, 1.0, np.real(disp * np.conj(disp)))
    nu = y_pts.normal[None, :] if kind == "dirichlet" else x_pts.normal[:, None]
    val = -np.real(disp * np.conj(nu)) / (math.pi * r2)
    kap_y = np.broadcast_to(y_pts.curvature[None, :], disp.shape)
    same_val = (kap_y / (2.0 * math.pi)) * (1.0 if kind == "dirichlet" else -1.0)
    return np.where(same_side, same_val, val)


def _panel_points(
    domain: PolygonDomain2D,
    panels: Sequence[_BoundaryPanel],
    order: int,
    *,
    flatten_curvature: bool = False,
) -> tuple[BoundaryPoints2D, np.ndarray]:
    """Assemble Gauss-Legendre points and weights for a list of panels."""
    gx, gw, _ = _gauss_legendre_rule(order)
    corners = np.repeat([p.corner for p in panels], order)
    branches = np.repeat([p.branch for p in panels], order)
    radii = np.concatenate([p.map_r(gx) for p in panels])
    weights = np.concatenate([0.5 * p.length * gw for p in panels])
    pts = BoundaryPoints2D(
        domain, corners, branches, radii, flatten_curvature=flatten_curvature
    )
    return pts, weights


def _coarse_polygon_mesh(
    domain: PolygonDomain2D,
    panels_per_shortest_side: int = 4,
) -> tuple[list[_BoundaryPanel], list[int], np.ndarray]:
    """Partition ``domain`` into 4-panel corner stars and middle panels."""
    h_corner = domain.shorter_side / float(panels_per_shortest_side)
    panels: list[_BoundaryPanel] = []
    star_starts: list[int] = []
    for c in range(domain.num_vertices):
        star_starts.append(len(panels))
        hc = float(h_corner[c])
        panels.extend(
            [
                _BoundaryPanel(c, 1, hc, 2.0 * hc),
                _BoundaryPanel(c, 1, 0.0, hc),
                _BoundaryPanel(c, 0, 0.0, hc),
                _BoundaryPanel(c, 0, hc, 2.0 * hc),
            ]
        )
        c_next = (c + 1) % domain.num_vertices
        side_len = float(domain.side_lengths[c])
        a_mid = 2.0 * hc
        b_mid = side_len - 2.0 * float(h_corner[c_next])
        if b_mid - a_mid > 1e-12 * side_len:
            h_max = max(hc, float(h_corner[c_next]))
            n_mid = max(1, math.ceil((b_mid - a_mid) / h_max * (1.0 - 1e-12)))
            edges = np.linspace(a_mid, b_mid, n_mid + 1)
            for u, v in pairwise(edges):
                if 0.5 * (u + v) <= 0.5 * side_len:
                    panels.append(_BoundaryPanel(c, 0, float(u), float(v)))
                else:
                    panels.append(
                        _BoundaryPanel(
                            c_next,
                            1,
                            float(side_len - v),
                            float(side_len - u),
                        )
                    )
    return panels, star_starts, h_corner


def make_benchmark_polygon(name: str) -> PolygonDomain2D:
    """Construct standard 2D benchmark polygonal and circular-arc domains.

    Supported names:

    - ``"L"``: standard L-shape with a 270-degree re-entrant corner at
      ``(1, 1)``.
    - ``"T"``: thin triangle with a 20-degree acute corner at the origin.
    - ``"H"``: non-convex 6-gon with a 338-degree slit-like corner at ``0``.
    - ``"L_symmetric"``: origin-centered L-shape with a 270-degree corner at
      ``0`` and a 90-degree convex corner at ``-1 + 1j``.
    - ``"lens"``: curved 60-degree circular-arc lens with vertices ``[-1, 1]``.

    Parameters:
        name: Benchmark domain name.

    Returns:
        :class:`PolygonDomain2D` instance.
    """
    if name == "L":
        return PolygonDomain2D(
            "L", [0.0, 2.0, 2.0 + 1j, 1.0 + 1j, 1.0 + 2j, 2j]
        )
    if name == "T":
        return PolygonDomain2D(
            "T", [0.0, 1.0, 0.9 * np.exp(1j * math.pi / 9.0)]
        )
    if name == "H":
        return PolygonDomain2D(
            "H",
            [
                0.0,
                0.9,
                0.7 + 1j,
                -1.0 + 0.8j,
                -0.5 - 1j,
                0.7 * np.exp(5.9j),
            ],
        )
    if name == "L_symmetric":
        return PolygonDomain2D(
            "L_symmetric",
            [0.0, 1.0, 1.0 + 1j, -1.0 + 1j, -1.0 - 1j, -1j],
        )
    if name == "lens":
        kap = math.sin(math.pi / 3.0)
        return PolygonDomain2D("lens", [-1.0, 1.0], [kap, kap])
    raise ValueError(f"Unknown benchmark polygon {name!r}")


# ---------------------------------------------------------------------------
# Cancellation-free side polynomial fit for corner value splitting
# ---------------------------------------------------------------------------


def _shifted_chebyshev_and_diff(
    r: np.ndarray, degree: int
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``T_k(2r - 1)`` and ``T_k(2r - 1) - T_k(-1)`` stably.

    Uses the trigonometric identity
    :math:`T_k(2r - 1) - T_k(-1) = -2(-1)^k \\sin^2(k \\arcsin\\sqrt{r})`
    to avoid subtractive cancellation as :math:`r \\to 0`.
    """
    psi = np.arcsin(np.sqrt(np.clip(np.asarray(r, dtype=float), 0.0, 1.0)))[
        :, None
    ]
    k = np.arange(degree + 1, dtype=float)[None, :]
    sign = 1.0 - 2.0 * (np.arange(degree + 1) % 2)
    val = sign * np.cos(2.0 * k * psi)
    diff = -2.0 * sign * (np.sin(k * psi) ** 2)
    return val, diff


class ShiftedChebyshevSideFit:
    """Cancellation-free polynomial fit of boundary data on a corner side.

    Fits smooth boundary data :math:`g(r)` on :math:`r \\in (0, 1]` in the
    shifted Chebyshev basis :math:`T_k(2r - 1)` with holdout degree selection
    and evaluates :math:`g(r) - g(0)` without subtractive cancellation as
    :math:`r \\to 0`.

    Parameters:
        r_samples: 1D sample coordinates in ``(0, 1]``.
        values: 1D boundary data values at ``r_samples``.
        max_degree: Maximum Chebyshev polynomial degree (default ``24``).
    """

    def __init__(
        self,
        r_samples: np.ndarray,
        values: np.ndarray,
        *,
        max_degree: int = 24,
    ) -> None:
        r_arr = np.asarray(r_samples, dtype=float)
        g_arr = np.asarray(values, dtype=float)
        d_cap = min(max_degree, max(1, len(r_arr) // 2 - 1))
        basis, _ = _shifted_chebyshev_and_diff(r_arr, d_cap)
        even_idx = np.arange(0, len(r_arr), 2)
        odd_idx = np.arange(1, len(r_arr), 2)
        residuals: list[float] = []
        for deg in range(d_cap + 1):
            coef, *_ = np.linalg.lstsq(
                basis[even_idx, : deg + 1], g_arr[even_idx], rcond=None
            )
            err = float(
                np.max(np.abs(basis[odd_idx, : deg + 1] @ coef - g_arr[odd_idx]))
            )
            residuals.append(err)
        self.degree = int(np.argmin(residuals))
        self.holdout_error = residuals[self.degree]
        self.coefficients, *_ = np.linalg.lstsq(
            basis[:, : self.degree + 1], g_arr, rcond=None
        )

    def difference_from_tip(self, r: np.ndarray) -> np.ndarray:
        """Evaluate ``g(r) - g(0)`` without subtractive cancellation."""
        _, diff_mat = _shifted_chebyshev_and_diff(
            np.asarray(r, dtype=float), self.degree
        )
        return diff_mat @ self.coefficients


# ---------------------------------------------------------------------------
# GMRES helper, near-corner evaluator, and polygon Laplace solver
# ---------------------------------------------------------------------------


def _mgs_gmres(
    matvec: Callable[[np.ndarray], np.ndarray],
    rhs: np.ndarray,
    *,
    tol: float = 1e-15,
    maxiter: int = 250,
) -> tuple[np.ndarray, int, float]:
    """Unrestarted modified Gram-Schmidt GMRES for real linear systems."""
    n = len(rhs)
    beta = float(np.linalg.norm(rhs))
    if beta == 0.0:
        return np.zeros(n, dtype=float), 0, 0.0
    m_cap = min(maxiter, n)
    q_basis = np.empty((m_cap + 1, n), dtype=float)
    q_basis[0] = rhs / beta
    hessenberg = np.zeros((m_cap + 1, m_cap), dtype=float)
    old_res = 1.0
    y_sol = np.zeros(1, dtype=float)
    res = 1.0
    last_k = 0
    for k in range(m_cap):
        last_k = k
        v = matvec(q_basis[k])
        for _ in range(2):
            for j in range(k + 1):
                c = float(np.dot(q_basis[j], v))
                hessenberg[j, k] += c
                v = v - c * q_basis[j]
        h_next = float(np.linalg.norm(v))
        hessenberg[k + 1, k] = h_next
        e1 = np.zeros(k + 2, dtype=float)
        e1[0] = beta
        y_sol, *_ = np.linalg.lstsq(
            hessenberg[: k + 2, : k + 1], e1, rcond=None
        )
        res = float(
            np.linalg.norm(hessenberg[: k + 2, : k + 1] @ y_sol - e1) / beta
        )
        if res < tol or h_next < 1e-300 or (res < 1e-13 and res > 0.5 * old_res):
            break
        old_res = res
        q_basis[k + 1] = v / h_next
    return q_basis[: last_k + 1].T @ y_sol, last_k + 1, res


def _evaluate_panel_potential_and_grad(
    domain: PolygonDomain2D,
    panels: Sequence[tuple[_BoundaryPanel, np.ndarray]],
    kind: str,
    targets_z: np.ndarray,
    *,
    corner_indices: np.ndarray | None = None,
    corner_offsets: np.ndarray | None = None,
    compute_gradient: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate Laplace layer potential and optional gradient via adaptive panels.

    Uses exact corner-relative displacements whenever a target carries a
    matching corner index, and adaptively subdivides any panel whose distance
    to a target is smaller than the panel length.
    """
    z_arr = np.asarray(targets_z, dtype=complex)
    n_tgt = len(z_arr)
    cor_t = (
        np.full(n_tgt, -1, dtype=int)
        if corner_indices is None
        else np.asarray(corner_indices, dtype=int)
    )
    off_t = (
        np.zeros(n_tgt, dtype=complex)
        if corner_offsets is None
        else np.asarray(corner_offsets, dtype=complex)
    )

    pot = np.zeros(n_tgt, dtype=float)
    grad_cplx = np.zeros(n_tgt, dtype=complex) if compute_gradient else None

    def _disp_mask(
        mask: np.ndarray, y_pts: BoundaryPoints2D
    ) -> np.ndarray:
        return np.where(
            (cor_t[mask, None] == y_pts.corner[None, :]),
            off_t[mask, None] - y_pts.offset[None, :],
            z_arr[mask, None] - y_pts.z[None, :],
        )

    def _eval_kern(
        mask: np.ndarray, y_pts: BoundaryPoints2D, weights_v: np.ndarray
    ) -> None:
        disp = _disp_mask(mask, y_pts)
        if kind == "dirichlet":
            r2 = np.real(disp * np.conj(disp))
            k_val = np.real(disp * np.conj(y_pts.normal[None, :])) / (
                2.0 * math.pi * r2
            )
            pot[mask] += k_val @ weights_v
            if grad_cplx is not None:
                # f'(z) = -(1/(2*pi*i)) int rho(w)/(w - z)^2 dw, dw = tau ds
                # w - z = -disp, so (w - z)^2 = disp^2.
                k_grad = (
                    -y_pts.tangent[None, :]
                    / (2j * math.pi * disp * disp)
                )
                grad_cplx[mask] += k_grad @ weights_v
        else:
            k_val = -np.log(np.abs(disp)) / (2.0 * math.pi)
            pot[mask] += k_val @ weights_v
            if grad_cplx is not None:
                # f'(z) = -(1/(2*pi)) int rho(y) / (z - y) ds
                k_grad = -1.0 / (2.0 * math.pi * disp)
                grad_cplx[mask] += k_grad @ weights_v

    # Group panels by quadrature order so well-separated panels are evaluated
    # in vectorized batches rather than one Python call per fine panel.
    order_groups: dict[int, list[tuple[_BoundaryPanel, np.ndarray]]] = {}
    for panel, vals in panels:
        order_groups.setdefault(len(vals), []).append((panel, vals))

    chunk_size = 128
    for n_p, grp in order_groups.items():
        gx, gw, _ = _gauss_legendre_rule(n_p)
        ne = max(n_p, 20)
        xe, we, _ = _gauss_legendre_rule(ne)
        n_grp = len(grp)
        for start in range(0, n_grp, chunk_size):
            chunk = grp[start : start + chunk_size]
            c_len = len(chunk)
            c_panels = [p for p, _ in chunk]
            c_lens = np.array([p.length for p in c_panels], dtype=float)
            c_vals = np.concatenate([v for _, v in chunk])

            y_chunk, w_chunk = _panel_points(domain, c_panels, n_p)
            all_mask = np.ones(n_tgt, dtype=bool)
            disp_q = _disp_mask(all_mask, y_chunk).reshape(n_tgt, c_len, n_p)
            d_min = np.min(np.abs(disp_q), axis=2)

            # Also check panel endpoints [-1, 1] to match probe_xi = [-1, gx, 1]
            ep_cor = np.repeat([p.corner for p in c_panels], 2)
            ep_br = np.repeat([p.branch for p in c_panels], 2)
            ep_r = np.empty(2 * c_len, dtype=float)
            ep_r[0::2] = [p.r_lo for p in c_panels]
            ep_r[1::2] = [p.r_hi for p in c_panels]
            y_ep = BoundaryPoints2D(domain, ep_cor, ep_br, ep_r)
            d_ep = np.min(
                np.abs(_disp_mask(all_mask, y_ep).reshape(n_tgt, c_len, 2)),
                axis=2,
            )
            d_min = np.minimum(d_min, d_ep)
            far_mat = d_min >= c_lens[None, :]

            all_far_cols = np.all(far_mat, axis=0)
            if np.any(all_far_cols):
                far_col_idx = np.nonzero(all_far_cols)[0]
                node_idx = (
                    far_col_idx[:, None] * n_p + np.arange(n_p)[None, :]
                ).ravel()
                w_vec = c_vals[node_idx] * w_chunk[node_idx]
                disp_f = disp_q[:, far_col_idx, :].reshape(
                    n_tgt, len(far_col_idx) * n_p
                )
                if kind == "dirichlet":
                    r2_f = np.real(disp_f * np.conj(disp_f))
                    ny_f = y_chunk.normal[node_idx][None, :]
                    pot += (
                        np.real(disp_f * np.conj(ny_f)) / (2.0 * math.pi * r2_f)
                    ) @ w_vec
                    if grad_cplx is not None:
                        ty_f = y_chunk.tangent[node_idx][None, :]
                        grad_cplx += (
                            -ty_f / (2j * math.pi * disp_f * disp_f)
                        ) @ w_vec
                else:
                    pot += (-np.log(np.abs(disp_f)) / (2.0 * math.pi)) @ w_vec
                    if grad_cplx is not None:
                        grad_cplx += (-1.0 / (2.0 * math.pi * disp_f)) @ w_vec

            mixed_cols = np.nonzero(~all_far_cols)[0]
            for col in mixed_cols:
                panel, vals = chunk[int(col)]
                far = far_mat[:, int(col)]
                if np.any(far):
                    y_far = BoundaryPoints2D(
                        domain, panel.corner, panel.branch, panel.map_r(gx)
                    )
                    _eval_kern(far, y_far, vals * gw * (0.5 * panel.length))

                near_idx = np.nonzero(~far)[0]
                stack: list[tuple[float, float, np.ndarray]] = [
                    (-1.0, 1.0, near_idx)
                ]
                while stack:
                    a_xi, b_xi, idx_sub = stack.pop()
                    seg_len = 0.5 * (b_xi - a_xi) * panel.length
                    xi_chk = np.linspace(a_xi, b_xi, 9)
                    y_chk = BoundaryPoints2D(
                        domain, panel.corner, panel.branch, panel.map_r(xi_chk)
                    )
                    sub_mask = np.zeros(n_tgt, dtype=bool)
                    sub_mask[idx_sub] = True
                    dd = np.min(np.abs(_disp_mask(sub_mask, y_chk)), axis=1)
                    if seg_len > 1e-14 * panel.length:
                        ok = dd >= 0.999 * seg_len
                    else:
                        ok = np.ones(len(idx_sub), dtype=bool)
                    if np.any(ok):
                        xi_eval = 0.5 * (a_xi + b_xi) + 0.5 * (b_xi - a_xi) * xe
                        y_eval = BoundaryPoints2D(
                            domain,
                            panel.corner,
                            panel.branch,
                            panel.map_r(xi_eval),
                        )
                        v_eval = _legendre_interp_matrix(n_p, xi_eval) @ vals
                        ok_mask = np.zeros(n_tgt, dtype=bool)
                        ok_mask[idx_sub[ok]] = True
                        _eval_kern(
                            ok_mask, y_eval, v_eval * we * (0.5 * seg_len)
                        )
                    if np.any(~ok):
                        mid_xi = 0.5 * (a_xi + b_xi)
                        rem = idx_sub[~ok]
                        stack.append((a_xi, mid_xi, rem))
                        stack.append((mid_xi, b_xi, rem))

    if grad_cplx is None:
        return pot, None
    # u = Re(f), f'(z) = u_x - i u_y => grad u = (Re f', -Im f')
    grad_xy = np.column_stack([np.real(grad_cplx), -np.imag(grad_cplx)])
    return pot, grad_xy


def _dirichlet_kernel_diff_from_corner(
    domain: PolygonDomain2D,
    corner_idx: int,
    tgt_branch: int,
    tgt_r: np.ndarray,
    src_panel: _BoundaryPanel,
    src_order: int,
) -> np.ndarray:
    """Evaluate ``K~(x, y) - K~(V_j, y)`` for Dirichlet without cancellation.

    Uses the exact complex identity
    :math:`\\operatorname{Im}[(z - z_0) / ((w - z)(w - z_0))]` on straight
    source panels so no digits are lost as ``tgt_r -> 0``.
    """
    src_side = (
        src_panel.corner
        if src_panel.branch == 0
        else (src_panel.corner - 1) % domain.num_vertices
    )
    tgt_side = (
        corner_idx
        if tgt_branch == 0
        else (corner_idx - 1) % domain.num_vertices
    )
    if src_side == tgt_side:
        return np.zeros((len(tgt_r), src_order), dtype=float)

    gx, gw, _ = _gauss_legendre_rule(src_order)
    y_pts = BoundaryPoints2D(
        domain,
        src_panel.corner,
        src_panel.branch,
        src_panel.map_r(gx),
    )
    w_src = 0.5 * src_panel.length * gw
    x_pts = BoundaryPoints2D(domain, corner_idx, tgt_branch, tgt_r)

    # Exact displacements: d = x - y, d0 = V_j - y, dz = x - V_j = x_pts.offset
    v_j = domain.vertices[corner_idx]
    d0 = (
        -y_pts.offset[None, :]
        if src_panel.corner == corner_idx
        else (v_j - y_pts.z)[None, :]
    )
    dz = x_pts.offset[:, None]
    d = d0 + dz
    # K~ = -2K = -(1/pi) Re((x - y) conj(nu_y)) / |x - y|^2
    # Since tau_y = i * nu_y, nu_y = -i * tau_y,
    # -(1/pi) Re(d * conj(nu_y)) / |d|^2 = -(1/pi) Re(conj(nu_y) / conj(d))
    # = -(1/pi) Re(nu_y / d) = -(1/pi) Re(-i tau_y / d) = -(1/pi) Im(tau_y / d).
    # Difference: -(1/pi) Im(tau_y * (1/d - 1/d0))
    #           = +(1/pi) Im(tau_y * dz / (d * d0)).
    diff_k = (
        np.imag(y_pts.tangent[None, :] * dz / (d * d0)) / math.pi
    )
    return diff_k * w_src[None, :]


class CornerBVPSolution:
    """Solved 2D boundary integral density supporting field and gradient queries.

    Parameters:
        domain: Underlying :class:`PolygonDomain2D`.
        kind: ``"dirichlet"`` or ``"neumann"``.
        panels: List of ``(_BoundaryPanel, density_values)`` pairs covering
            the entire boundary.
        corner_radii: Corner zone lengths ``H_c`` for each corner.
        options: :class:`CornerOptions` used for the solve.
        boundary_data: Original boundary data callable ``data(BoundaryPoints2D)``.
        corner_blocks: Optional list of :class:`CornerBlock` per corner (when
            solved via compressed coarse RCIP or hybrid mode).
        coarse_star_rhs: Optional list of coarse star RHS arrays per corner.
    """

    def __init__(
        self,
        domain: PolygonDomain2D,
        kind: str,
        panels: list[tuple[_BoundaryPanel, np.ndarray]],
        corner_radii: np.ndarray,
        options: CornerOptions,
        boundary_data: Callable[[BoundaryPoints2D], np.ndarray],
        *,
        corner_blocks: list[CornerBlock] | None = None,
        coarse_star_rhs: list[np.ndarray] | None = None,
    ) -> None:
        self.domain = domain
        self.kind = kind
        self.panels = panels
        self.corner_radii = np.asarray(corner_radii, dtype=float)
        self.options = options
        self.boundary_data = boundary_data
        self.corner_blocks = corner_blocks
        self.coarse_star_rhs = coarse_star_rhs

    def evaluate_field(
        self,
        targets_z: np.ndarray,
        *,
        corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the interior harmonic potential ``u(z)`` at targets."""
        pot, _ = _evaluate_panel_potential_and_grad(
            self.domain,
            self.panels,
            self.kind,
            targets_z,
            corner_indices=corner_indices,
            corner_offsets=corner_offsets,
            compute_gradient=False,
        )
        return pot

    def split_corner_density(
        self,
        corner_idx: int,
        *,
        exact_data_diff: Callable[[int, np.ndarray], np.ndarray] | None = None,
        drop_constant_in_split: bool = True,
        project_rings: bool | None = None,
    ) -> tuple[float, list[tuple[_BoundaryPanel, np.ndarray]], float]:
        """Compute corner-value-split density ``rho = b_j + rho_1`` at corner ``j``.

        Subtracts the corner density constant ``b_j`` from all exterior panels
        and re-solves the local corner block for the tip-vanishing residual
        ``rho_1`` from cancellation-free boundary differences ``g(r) - g(0)``
        and closed-form kernel differences ``K~(x, y) - K~(V_j, y)``.

        Parameters:
            corner_idx: Index ``j`` of the corner to split.
            exact_data_diff: Optional callable ``(branch, r) -> g(r) - g(0)``.
                When ``None``, constructs a :class:`ShiftedChebyshevSideFit`
                on each incident side of corner ``j``.
            drop_constant_in_split: If ``True`` (default), solves the local
                power-band block for ``rho_1`` with the constant mode dropped
                so ``rho_1(0) = 0`` holds structurally. If ``False``, keeps the
                constant mode and reports the residual corner jump.
            project_rings: Override for ring projection when unwinding outer
                dyadic shells (defaults to ``self.options.project_rings``).

        Returns:
            Tuple ``(corner_const_b, shifted_panels, tip_residual)`` where
            ``u(z) = D[shifted_panels](z) - corner_const_b`` and
            ``grad u(z) = grad D[shifted_panels](z)``.
        """
        if self.kind != "dirichlet":
            return 0.0, list(self.panels), 0.0

        dom = self.domain
        h_j = float(self.corner_radii[corner_idx])
        own_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
        far_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
        for panel, vals in self.panels:
            if panel.corner == corner_idx and panel.r_hi <= h_j * (1.0 + 1e-9):
                own_panels.append((panel, vals))
            else:
                far_panels.append((panel, vals))

        # Pre-batch far panels by quadrature order for fast vectorized sums
        far_groups: list[tuple[BoundaryPoints2D, np.ndarray, np.ndarray]] = []
        far_by_order: dict[int, list[tuple[_BoundaryPanel, np.ndarray]]] = {}
        for panel, vals in far_panels:
            far_by_order.setdefault(len(vals), []).append((panel, vals))
        for n_p, grp in far_by_order.items():
            y_grp, w_grp = _panel_points(dom, [p for p, _ in grp], n_p)
            v_grp = np.concatenate([v for _, v in grp])
            far_groups.append((y_grp, w_grp, v_grp))

        # Step 1: determine corner density constant b_j from corner row
        # (I + K~) rho = -2 g => b_j = (2 g(V_j) + c0) / (-2 + c1)
        c0 = np.zeros(2, dtype=float)
        c1 = np.zeros(2, dtype=float)
        zero_r = np.array([0.0], dtype=float)
        for y_grp, w_grp, v_grp in far_groups:
            for br in (0, 1):
                tgt_side = (
                    corner_idx
                    if br == 0
                    else (corner_idx - 1) % dom.num_vertices
                )
                valid = (y_grp.side != tgt_side) & (y_grp.corner != corner_idx)
                if not np.any(valid):
                    continue
                x_tip = BoundaryPoints2D(dom, corner_idx, br, zero_r)
                k_row = _bie_kernel_matrix(x_tip, y_grp, "dirichlet")[0] * w_grp
                k_row = np.where(valid, k_row, 0.0)
                c0[br] += float(k_row @ v_grp)
                c1[br] += float(np.sum(k_row))

        x_v = BoundaryPoints2D(dom, corner_idx, 0, zero_r)
        g_corner = float(self.boundary_data(x_v)[0])
        b_const = float(np.mean((2.0 * g_corner + c0) / (-2.0 + c1)))

        # Step 2: build cancellation-free side polynomial fits if needed
        side_fits: dict[int, ShiftedChebyshevSideFit] = {}
        if exact_data_diff is None:
            r_u, _ = _gauss_unit_interval(60)
            for br in (0, 1):
                pts_fit = BoundaryPoints2D(dom, corner_idx, br, h_j * r_u)
                side_fits[br] = ShiftedChebyshevSideFit(
                    r_u, self.boundary_data(pts_fit)
                )

        def _g_diff(br: int, r_vals: np.ndarray) -> np.ndarray:
            if exact_data_diff is not None:
                return np.asarray(exact_data_diff(br, r_vals), dtype=float)
            return side_fits[br].difference_from_tip(r_vals / h_j)

        v_j = dom.vertices[corner_idx]

        def _far_diff_rhs(br: int, r_vals: np.ndarray) -> np.ndarray:
            rhs_vec = -2.0 * _g_diff(br, r_vals)
            tgt_side = (
                corner_idx if br == 0 else (corner_idx - 1) % dom.num_vertices
            )
            x_pts = BoundaryPoints2D(dom, corner_idx, br, r_vals)
            dz = x_pts.offset[:, None]
            for y_grp, w_grp, v_grp in far_groups:
                diff_side = y_grp.side != tgt_side
                if not np.any(diff_side):
                    continue
                d0 = np.where(
                    y_grp.corner == corner_idx,
                    -y_grp.offset,
                    v_j - y_grp.z,
                )[None, :]
                d = d0 + dz
                safe_d = np.where(diff_side[None, :], d, 1.0)
                safe_d0 = np.where(diff_side[None, :], d0, 1.0)
                diff_k = (
                    np.imag(
                        y_grp.tangent[None, :] * dz / (safe_d * safe_d0)
                    )
                    / math.pi
                )
                diff_k = np.where(diff_side[None, :], diff_k, 0.0)
                rhs_vec -= diff_k @ (w_grp * (v_grp - b_const))
            return rhs_vec

        # Step 3: re-solve local corner block for rho_1
        om_j = float(dom.opening_angles[corner_idx])
        proj_flag = (
            self.options.project_rings
            if project_rings is None
            else bool(project_rings)
        )
        shifted_far = [(p, v - b_const) for p, v in far_panels]
        local_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
        tip_res = 0.0

        if (
            self.options.basis == "power_band"
            and self.options.outer_shells == 0
        ):
            # Direct power-band local solve (optionally dropping the constant)
            local_opts = CornerOptions(
                basis="power_band",
                band=self.options.band,
                power_tol=self.options.power_tol,
                kind="dirichlet",
                n_coarse=self.options.n_coarse,
                outer_shells=0,
                include_constant=not drop_constant_in_split,
            )
            blk = build_power_band_corner_operator(om_j, local_opts)
            assert blk.power_basis is not None
            assert blk.inner_lu is not None
            pb = blk.power_basis
            r_nodes = h_j * pb.nodes
            rhs_s1 = _far_diff_rhs(1, r_nodes)
            rhs_s0 = _far_diff_rhs(0, r_nodes)
            y_band = lu_solve(blk.inner_lu, np.concatenate([rhs_s1, rhs_s0]))
            n_b = pb.num_nodes
            rho_s1 = pb.fine_interp @ y_band[:n_b]
            rho_s0 = pb.fine_interp @ y_band[n_b:]
            tip_res = float(max(abs(rho_s1[0]), abs(rho_s0[0])))
            nf = pb.n_fine_per_panel
            edges = pb.fine_edges
            for q in range(len(edges) - 1):
                sl = slice(q * nf, (q + 1) * nf)
                a_e = float(h_j * edges[q])
                b_e = float(h_j * edges[q + 1])
                local_panels.append(
                    (_BoundaryPanel(corner_idx, 1, a_e, b_e), rho_s1[sl][::-1])
                )
                local_panels.append(
                    (_BoundaryPanel(corner_idx, 0, a_e, b_e), rho_s0[sl])
                )
        else:
            # Hybrid (outer_shells > 0) or dyadic RCIP coarse-star local solve
            nc = self.options.n_coarse
            hc = 0.5 * h_j
            star_panels = [
                _BoundaryPanel(corner_idx, 1, hc, 2.0 * hc),
                _BoundaryPanel(corner_idx, 1, 0.0, hc),
                _BoundaryPanel(corner_idx, 0, 0.0, hc),
                _BoundaryPanel(corner_idx, 0, hc, 2.0 * hc),
            ]
            gx, _, _ = _gauss_legendre_rule(nc)
            rhs_star = np.concatenate(
                [_far_diff_rhs(p.branch, p.map_r(gx)) for p in star_panels]
            )
            if self.options.basis == "power_band":
                local_opts = CornerOptions(
                    basis="power_band",
                    band=self.options.band,
                    power_tol=self.options.power_tol,
                    kind="dirichlet",
                    n_coarse=nc,
                    outer_shells=self.options.outer_shells,
                    include_constant=not drop_constant_in_split,
                )
                blk = build_power_band_corner_operator(om_j, local_opts)
            else:
                blk = build_dyadic_rcip_corner_operator(
                    om_j, kind="dirichlet", n_coarse=nc
                )
            expanded = blk.expand(
                rhs_star,
                corner_radius=h_j,
                project_rings=proj_flag,
            )
            for br, r_lo, r_hi, vals in expanded:
                local_panels.append(
                    (_BoundaryPanel(corner_idx, br, r_lo, r_hi), vals)
                )
            tip_vals = [
                abs(vals[0] if p.branch == 0 else vals[-1])
                for p, vals in local_panels
                if p.r_lo == 0.0
            ]
            tip_res = float(max(tip_vals)) if tip_vals else 0.0

        return b_const, shifted_far + local_panels, tip_res

    def evaluate_field_and_gradient(
        self,
        targets_z: np.ndarray,
        *,
        corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None,
        split_corner: int | None = None,
        exact_data_diff: Callable[[int, np.ndarray], np.ndarray] | None = None,
        drop_constant_in_split: bool = True,
        project_rings: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``u(z)`` and ``grad u(z)`` with optional corner value split.

        Parameters:
            targets_z: 1D complex array of interior target points.
            corner_indices: Optional integer corner index per target (``-1``
                for interior points away from corners).
            corner_offsets: Optional complex offset ``z - V_j`` per target.
            split_corner: Corner index ``j`` at which to apply the corner value
                split ``rho = b_j + rho_1`` (for Dirichlet problems), or
                ``None`` for plain evaluation.
            exact_data_diff: Optional cancellation-free ``g(r) - g(0)``
                callable for ``split_corner``.
            drop_constant_in_split: Whether to drop the constant mode from the
                local power-band basis when solving for ``rho_1``.
            project_rings: Override ring projection during dyadic unwinding.

        Returns:
            Tuple ``(u, grad_xy)`` where ``u`` has shape ``(M,)`` and
            ``grad_xy`` has shape ``(M, 2)`` containing ``(du/dx, du/dy)``.
        """
        if split_corner is not None and self.kind == "dirichlet":
            b_const, use_panels, _ = self.split_corner_density(
                split_corner,
                exact_data_diff=exact_data_diff,
                drop_constant_in_split=drop_constant_in_split,
                project_rings=project_rings,
            )
            pot, grad_xy = _evaluate_panel_potential_and_grad(
                self.domain,
                use_panels,
                self.kind,
                targets_z,
                corner_indices=corner_indices,
                corner_offsets=corner_offsets,
                compute_gradient=True,
            )
            assert grad_xy is not None
            return pot - b_const, grad_xy

        pot, grad_xy = _evaluate_panel_potential_and_grad(
            self.domain,
            self.panels,
            self.kind,
            targets_z,
            corner_indices=corner_indices,
            corner_offsets=corner_offsets,
            compute_gradient=True,
        )
        assert grad_xy is not None
        return pot, grad_xy


def _build_curved_corner_operator_hybrid(
    domain: PolygonDomain2D,
    corner_idx: int,
    h_corner: float,
    options: CornerOptions,
) -> CornerBlock:
    """Build hybrid power-band + curved outer dyadic RCIP shells for a corner.

    Places the straight-wedge power-band operator :math:`R_0` on the innermost
    zone :math:`[0, 2 h 2^{-m}]` and advances ``m = options.outer_shells``
    true curved dyadic shells up to :math:`[0, 2 h]`.
    """
    nc = options.n_coarse
    om = float(domain.opening_angles[corner_idx])
    base_opts = CornerOptions(
        basis="power_band",
        band=options.band,
        power_tol=options.power_tol,
        kind=options.kind,
        n_coarse=nc,
        outer_shells=0,
        include_constant=options.include_constant,
    )
    base_blk = build_power_band_corner_operator(om, base_opts)
    r_cur = base_blk.compressed_inverse
    m_shells = options.outer_shells
    if m_shells == 0:
        return base_blk

    interp_1d, restrict_1d = _rcip_prolong_restrict_1d(nc)
    levels_list: list[_DyadicShellLevel] = []
    for step_idx in range(1, m_shells + 1):
        scale = h_corner * (2.0 ** (step_idx - m_shells))
        six_panels = [
            _BoundaryPanel(corner_idx, 1, scale, 2.0 * scale),
            _BoundaryPanel(corner_idx, 1, 0.5 * scale, scale),
            _BoundaryPanel(corner_idx, 1, 0.0, 0.5 * scale),
            _BoundaryPanel(corner_idx, 0, 0.0, 0.5 * scale),
            _BoundaryPanel(corner_idx, 0, 0.5 * scale, scale),
            _BoundaryPanel(corner_idx, 0, scale, 2.0 * scale),
        ]
        pts_all, w_all = _panel_points(domain, six_panels, nc)
        k_full = (
            _bie_kernel_matrix(pts_all, pts_all, options.kind.lower())
            * w_all[None, :]
        )
        inner = np.r_[nc : 5 * nc]
        outer = np.r_[0:nc, 5 * nc : 6 * nc]
        u_mat = k_full[np.ix_(inner, outer)]
        v_mat = k_full[np.ix_(outer, inner)]
        d_oo = np.eye(2 * nc, dtype=float) + k_full[np.ix_(outer, outer)]
        r_next, x_mat = _rcip_step_ccw(
            r_cur, u_mat, v_mat, d_oo, interp_1d, restrict_1d
        )
        levels_list.append(
            _DyadicShellLevel(
                u_mat=u_mat,
                v_mat=v_mat,
                x_mat=x_mat,
                r_prev=r_cur,
                scale_factor=2.0 ** (step_idx - m_shells),
            )
        )
        r_cur = r_next

    return CornerBlock(
        opening_angle=om,
        kind=options.kind.lower(),
        basis_type="hybrid_power_band_rcip",
        n_coarse=nc,
        panel_ordering="ccw",
        aspect_ratio=1.0,
        prolongation=base_blk.prolongation,
        compressed_inverse=r_cur,
        inner_matrix=base_blk.inner_matrix,
        inner_lu=base_blk.inner_lu,
        power_basis=base_blk.power_basis,
        outer_shells=m_shells,
        coupled_star_lu=base_blk.coupled_star_lu,
        rcip_levels=tuple(levels_list),
    )


def solve_polygon_laplace_power_band(
    domain: PolygonDomain2D,
    boundary_data: Callable[[BoundaryPoints2D], np.ndarray],
    *,
    options: CornerOptions | None = None,
    panels_per_shortest_side: int = 4,
    use_compressed_coarse: bool = False,
    gmres_tol: float = 1e-15,
    deep_rcip_levels: int = 45,
) -> tuple[CornerBVPSolution, dict[str, Any]]:
    """Solve an interior 2D Laplace BVP using power-band or dyadic RCIP.

    Supports three unified modes controlled by ``options`` and
    ``use_compressed_coarse``:

    1. **Direct power-band BIE** (``basis="power_band"``, ``outer_shells=0``,
       ``use_compressed_coarse=False``): assembles the direct coupled system in
       the power-band collocation unknowns on every corner side plus middle
       Gauss-Legendre panels (with exact far-action matrix ``F``).
    2. **Compressed-coarse power-band / hybrid recursion**
       (``basis="power_band"`` with ``use_compressed_coarse=True`` or
       ``outer_shells > 0``): plugs each corner's compressed operator
       :math:`R` into the coarse RCIP system :math:`(I + K_{\\text{outer}} R) y = b`
       and unwinds ``outer_shells`` dyadic shells into the terminal power-band
       block.
    3. **Reference dyadic RCIP** (``basis="dyadic_rcip"``): solves the exact
       same coarse system using Helsing's dyadic fixed-point RCIP operator
       :math:`R^*`.

    Parameters:
        domain: 2D polygon or circular-arc domain.
        boundary_data: Callable mapping :class:`BoundaryPoints2D` to Dirichlet
            boundary values ``g`` or outward Neumann fluxes ``h``.
        options: :class:`CornerOptions` configuration.
        panels_per_shortest_side: Coarse panel subdivision factor ``p``
            (default ``4``, so corner zone is ``H = 2 * shortest_side / p``).
        use_compressed_coarse: If ``True``, solve via the coarse compressed
            ``R`` formulation even when ``outer_shells == 0``.
        gmres_tol: Relative residual tolerance for GMRES (falls back to LU if
            GMRES residual exceeds ``3e-14``).
        deep_rcip_levels: Number of downward shells unwound for pure
            fixed-point ``dyadic_rcip``.

    Returns:
        Tuple ``(solution, info)`` where ``info`` contains unknown count,
        GMRES iteration count, residual, solver mode, and basis diagnostics.
    """
    opts = CornerOptions() if options is None else options
    kind = opts.kind.lower()
    if kind not in ("dirichlet", "neumann"):
        raise ValueError(f"Unsupported kind {opts.kind!r}")
    nc = opts.n_coarse
    coarse_panels, star_starts, h_corner = _coarse_polygon_mesh(
        domain, panels_per_shortest_side
    )
    corner_radii = 2.0 * h_corner

    if (
        opts.basis == "power_band"
        and opts.outer_shells == 0
        and not use_compressed_coarse
    ):
        return _solve_direct_power_band(
            domain,
            boundary_data,
            opts,
            coarse_panels,
            star_starts,
            h_corner,
            corner_radii,
            gmres_tol=gmres_tol,
        )

    # Compressed-coarse RCIP formulation (power-band Use 1/Use 2 or dyadic RCIP)
    blocks: list[CornerBlock] = []
    memo: dict[tuple[Any, ...], CornerBlock] = {}
    for c in range(domain.num_vertices):
        om_key = round(float(domain.opening_angles[c]), 11)
        is_flat_c = (
            domain.curvatures[c] == 0.0
            and domain.curvatures[(c - 1) % domain.num_vertices] == 0.0
        )
        if opts.basis == "power_band":
            if is_flat_c:
                key: tuple[Any, ...] = ("pb", om_key, opts.outer_shells)
                if key not in memo:
                    memo[key] = build_power_band_corner_operator(
                        float(domain.opening_angles[c]), opts
                    )
                blocks.append(memo[key])
            else:
                blocks.append(
                    _build_curved_corner_operator_hybrid(
                        domain, c, float(h_corner[c]), opts
                    )
                )
        elif opts.basis == "dyadic_rcip":
            if is_flat_c:
                key = ("rcip", om_key)
                if key not in memo:
                    memo[key] = build_dyadic_rcip_corner_operator(
                        float(domain.opening_angles[c]),
                        kind=kind,
                        n_coarse=nc,
                    )
                blocks.append(memo[key])
            else:
                # Curved dyadic RCIP: start from flat fixed-point R*, run
                # outer curved shells.
                m_curved = max(opts.outer_shells, 24)
                base_r = build_dyadic_rcip_corner_operator(
                    float(domain.opening_angles[c]), kind=kind, n_coarse=nc
                ).compressed_inverse
                interp_1d, restrict_1d = _rcip_prolong_restrict_1d(nc)
                lvls: list[_DyadicShellLevel] = []
                r_cur = base_r
                hc = float(h_corner[c])
                for step_idx in range(1, m_curved + 1):
                    sc = hc * (2.0 ** (step_idx - m_curved))
                    six = [
                        _BoundaryPanel(c, 1, sc, 2.0 * sc),
                        _BoundaryPanel(c, 1, 0.5 * sc, sc),
                        _BoundaryPanel(c, 1, 0.0, 0.5 * sc),
                        _BoundaryPanel(c, 0, 0.0, 0.5 * sc),
                        _BoundaryPanel(c, 0, 0.5 * sc, sc),
                        _BoundaryPanel(c, 0, sc, 2.0 * sc),
                    ]
                    pts_s, w_s = _panel_points(domain, six, nc)
                    kf = _bie_kernel_matrix(pts_s, pts_s, kind) * w_s[None, :]
                    inn = np.r_[nc : 5 * nc]
                    out = np.r_[0:nc, 5 * nc : 6 * nc]
                    u_m = kf[np.ix_(inn, out)]
                    v_m = kf[np.ix_(out, inn)]
                    d_o = np.eye(2 * nc) + kf[np.ix_(out, out)]
                    r_next, x_m = _rcip_step_ccw(
                        r_cur, u_m, v_m, d_o, interp_1d, restrict_1d
                    )
                    lvls.append(
                        _DyadicShellLevel(
                            u_m,
                            v_m,
                            x_m,
                            r_cur,
                            2.0 ** (step_idx - m_curved),
                        )
                    )
                    r_cur = r_next
                blocks.append(
                    CornerBlock(
                        opening_angle=float(domain.opening_angles[c]),
                        kind=kind,
                        basis_type="dyadic_rcip",
                        n_coarse=nc,
                        panel_ordering="ccw",
                        aspect_ratio=1.0,
                        prolongation=None,
                        compressed_inverse=r_cur,
                        inner_matrix=None,
                        inner_lu=None,
                        power_basis=None,
                        outer_shells=m_curved,
                        rcip_levels=tuple(lvls),
                    )
                )
        else:
            raise ValueError(f"Unknown basis {opts.basis!r}")

    star_owner: dict[int, int] = {
        idx: c
        for c, start in enumerate(star_starts)
        for idx in range(start, start + 4)
    }
    pts_all, w_all = _panel_points(domain, coarse_panels, nc)
    k_outer = _bie_kernel_matrix(pts_all, pts_all, kind) * w_all[None, :]
    for _c, start in enumerate(star_starts):
        sl_c = slice(start * nc, (start + 4) * nc)
        k_outer[sl_c, sl_c] = 0.0
    if kind == "neumann":
        k_outer = k_outer + w_all[None, :]

    n_tot = len(coarse_panels) * nc
    rhs = 2.0 * boundary_data(pts_all) * (-1.0 if kind == "dirichlet" else 1.0)
    star_slices = [slice(s * nc, (s + 4) * nc) for s in star_starts]

    def _apply_r(vec: np.ndarray) -> np.ndarray:
        out = vec.copy()
        for sl_c, blk in zip(star_slices, blocks, strict=True):
            out[sl_c] = blk.compressed_inverse @ vec[sl_c]
        return out

    y_sol, n_its, res = _mgs_gmres(
        lambda v: v + k_outer @ _apply_r(v), rhs, tol=gmres_tol
    )
    how = "gmres"
    if res > 3e-14:
        r_mat = np.eye(n_tot, dtype=float)
        for sl_c, blk in zip(star_slices, blocks, strict=True):
            r_mat[sl_c, sl_c] = blk.compressed_inverse
        y_sol = np.linalg.solve(np.eye(n_tot) + k_outer @ r_mat, rhs)
        how = "lu"
        res = float(
            np.linalg.norm(y_sol + k_outer @ _apply_r(y_sol) - rhs)
            / max(np.linalg.norm(rhs), 1e-300)
        )

    sol_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
    star_rhs_list: list[np.ndarray] = []
    for c, (sl_c, blk) in enumerate(zip(star_slices, blocks, strict=True)):
        y_c = y_sol[sl_c].copy()
        star_rhs_list.append(y_c)
        expanded = blk.expand(
            y_c,
            corner_radius=float(corner_radii[c]),
            project_rings=False,
            deep_levels=deep_rcip_levels,
        )
        for br, r_lo, r_hi, vals in expanded:
            sol_panels.append((_BoundaryPanel(c, br, r_lo, r_hi), vals))
    for p_idx, panel in enumerate(coarse_panels):
        if p_idx not in star_owner:
            sol_panels.append(
                (panel, y_sol[p_idx * nc : (p_idx + 1) * nc].copy())
            )

    sol = CornerBVPSolution(
        domain=domain,
        kind=kind,
        panels=sol_panels,
        corner_radii=corner_radii,
        options=opts,
        boundary_data=boundary_data,
        corner_blocks=blocks,
        coarse_star_rhs=star_rhs_list,
    )
    info = {
        "basis": opts.basis,
        "mode": (
            "hybrid_power_band_rcip"
            if (opts.basis == "power_band" and opts.outer_shells > 0)
            else (
                "compressed_power_band"
                if opts.basis == "power_band"
                else "dyadic_rcip"
            )
        ),
        "unknowns": n_tot,
        "gmres_iters": n_its if how == "gmres" else 0,
        "solver": how,
        "residual": res,
        "outer_shells": opts.outer_shells,
    }
    return sol, info


def _solve_direct_power_band(
    domain: PolygonDomain2D,
    boundary_data: Callable[[BoundaryPoints2D], np.ndarray],
    opts: CornerOptions,
    coarse_panels: list[_BoundaryPanel],
    star_starts: list[int],
    h_corner: np.ndarray,
    corner_radii: np.ndarray,
    *,
    gmres_tol: float = 1e-15,
) -> tuple[CornerBVPSolution, dict[str, Any]]:
    """Assemble and solve the direct power-band boundary integral system."""
    kind = opts.kind.lower()
    nc = opts.n_coarse
    pb = build_power_band_basis(
        band=opts.band,
        tol=opts.power_tol,
        kind=kind,
        n_coarse=nc,
        include_constant=opts.include_constant,
    )
    n_p = pb.num_nodes
    star_set = {
        idx for s in star_starts for idx in range(s, s + 4)
    }
    mid_panels = [
        p for idx, p in enumerate(coarse_panels) if idx not in star_set
    ]
    n_mid = len(mid_panels) * nc
    n_branches = 2 * domain.num_vertices
    n_tot = n_branches * n_p + n_mid

    branch_pts = [
        BoundaryPoints2D(domain, c, br, float(corner_radii[c]) * pb.nodes)
        for c in range(domain.num_vertices)
        for br in (0, 1)
    ]
    sl_br = [slice(i * n_p, (i + 1) * n_p) for i in range(n_branches)]
    sl_mid = slice(n_branches * n_p, n_tot)
    scale_x = pb.nodes ** pb.weight_exponent

    sys_mat = np.zeros((n_tot, n_tot), dtype=float)
    rhs = np.zeros(n_tot, dtype=float)
    ones_vec = np.zeros(n_tot, dtype=float)

    if n_mid > 0:
        x_mid, w_mid = _panel_points(domain, mid_panels, nc)
        sw_mid = np.sqrt(w_mid)
        k_mm = _bie_kernel_matrix(x_mid, x_mid, kind) * w_mid[None, :]
        sys_mat[sl_mid, sl_mid] = sw_mid[:, None] * k_mm / sw_mid[None, :]
        rhs[sl_mid] = (
            2.0
            * boundary_data(x_mid)
            * (-1.0 if kind == "dirichlet" else 1.0)
            * sw_mid
        )
        ones_vec[sl_mid] = sw_mid
    else:
        x_mid = None
        sw_mid = np.empty(0, dtype=float)

    memo_self: dict[tuple[Any, ...], np.ndarray] = {}
    nf = pb.n_fine_per_panel
    edges = pb.fine_edges
    for i in range(n_branches):
        c_i, br_i = i // 2, i % 2
        h_i = float(corner_radii[c_i])
        rhs[sl_br[i]] = (
            2.0
            * boundary_data(branch_pts[i])
            * (-1.0 if kind == "dirichlet" else 1.0)
            * scale_x
        )
        yq_pts = BoundaryPoints2D(domain, c_i, br_i, h_i * pb.far_nodes)
        ones_vec[sl_br[i]] = h_i * np.sum(pb.far_matrix, axis=0)

        for j in range(n_branches):
            if j // 2 == c_i:
                side_i = int(branch_pts[i].side[0])
                is_curved = domain.curvatures[side_i] != 0.0
                if j == i and not is_curved:
                    continue
                if domain.is_straight:
                    m_key: tuple[Any, ...] = (
                        round(float(domain.opening_angles[c_i]), 11),
                    )
                else:
                    m_key = (c_i, br_i, j)
                if m_key not in memo_self:
                    fine_panels = [
                        _BoundaryPanel(
                            c_i,
                            br_i,
                            h_i * float(edges[q]),
                            h_i * float(edges[q + 1]),
                        )
                        for q in range(len(edges) - 1)
                    ]
                    y_f, w_f = _panel_points(domain, fine_panels, nf)
                    k_f = (
                        _bie_kernel_matrix(branch_pts[j], y_f, kind)
                        * w_f[None, :]
                    )
                    e_mat = (
                        pb.fine_interp
                        if br_i == 0
                        else pb.fine_interp.reshape(-1, nf, n_p)[
                            :, ::-1, :
                        ].reshape(-1, n_p)
                    )
                    memo_self[m_key] = scale_x[:, None] * (k_f @ e_mat)
                sys_mat[sl_br[j], sl_br[i]] = memo_self[m_key]
            else:
                k_far = (
                    _bie_kernel_matrix(branch_pts[j], yq_pts, kind) * h_i
                )
                sys_mat[sl_br[j], sl_br[i]] = (
                    scale_x[:, None] * (k_far @ pb.far_matrix)
                )

        if n_mid > 0:
            assert x_mid is not None
            k_mf = _bie_kernel_matrix(x_mid, yq_pts, kind) * h_i
            sys_mat[sl_mid, sl_br[i]] = (
                sw_mid[:, None] * (k_mf @ pb.far_matrix)
            )

    if n_mid > 0:
        assert x_mid is not None
        for j in range(n_branches):
            k_bm = _bie_kernel_matrix(branch_pts[j], x_mid, kind) * (
                sw_mid[None, :]
            )
            sys_mat[sl_br[j], sl_mid] = scale_x[:, None] * k_bm

    if kind == "neumann":
        row_scale = np.concatenate(
            [np.tile(scale_x, n_branches), sw_mid]
        )
        sys_mat += row_scale[:, None] * ones_vec[None, :]

    sys_mat[np.diag_indices(n_tot)] += 1.0
    y_sol, n_its, res = _mgs_gmres(
        lambda v: sys_mat @ v, rhs, tol=gmres_tol
    )
    how = "gmres"
    if res > 3e-14:
        y_sol = np.linalg.solve(sys_mat, rhs)
        how = "lu"
        res = float(
            np.linalg.norm(sys_mat @ y_sol - rhs)
            / max(np.linalg.norm(rhs), 1e-300)
        )

    sol_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
    for i in range(n_branches):
        c_i, br_i = i // 2, i % 2
        h_i = float(corner_radii[c_i])
        rho_fine = pb.fine_interp @ y_sol[sl_br[i]]
        for q in range(len(edges) - 1):
            sl = slice(q * nf, (q + 1) * nf)
            vals = rho_fine[sl] if br_i == 0 else rho_fine[sl][::-1]
            sol_panels.append(
                (
                    _BoundaryPanel(
                        c_i, br_i, h_i * float(edges[q]), h_i * float(edges[q + 1])
                    ),
                    vals,
                )
            )
    if n_mid > 0:
        y_mid = y_sol[sl_mid] / sw_mid
        for idx, panel in enumerate(mid_panels):
            sol_panels.append((panel, y_mid[idx * nc : (idx + 1) * nc]))

    sol = CornerBVPSolution(
        domain=domain,
        kind=kind,
        panels=sol_panels,
        corner_radii=corner_radii,
        options=opts,
        boundary_data=boundary_data,
    )
    info = {
        "basis": "power_band",
        "mode": "direct_power_band",
        "unknowns": n_tot,
        "nodes_per_side": n_p,
        "gmres_iters": n_its if how == "gmres" else 0,
        "solver": how,
        "residual": res,
        "lebesgue_norm": pb.lebesgue_norm,
        "outer_shells": 0,
    }
    return sol, info


# ---------------------------------------------------------------------------
# Mixed Dirichlet / Neumann 2D Laplace solver (power-band & dyadic RCIP)
# ---------------------------------------------------------------------------


def _eval_mixed_harmonic_basis(
    v_mix: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate smooth Lagrange harmonic basis ``phi_m(z)`` and ``f_m'(z)``.

    Constructs ``M = len(v_mix)`` harmonic functions ``phi_m(z) = Re(L_m(z))``
    with ``phi_m(v_mix[k]) = delta_mk`` so the double-layer density vanishes at
    every mixed Dirichlet/Neumann corner while matching exact corner traces.
    """
    z_arr = np.asarray(z, dtype=complex)
    m_cnt = len(v_mix)
    phi = np.empty((len(z_arr), m_cnt), dtype=float)
    dphi = np.empty((len(z_arr), m_cnt), dtype=complex)
    if m_cnt == 1:
        phi[:, 0] = 1.0
        dphi[:, 0] = 0.0 + 0.0j
        return phi, dphi
    for i in range(m_cnt):
        denom = 1.0 + 0.0j
        for j in range(m_cnt):
            if j != i:
                denom *= complex(v_mix[i] - v_mix[j])
        li = np.ones(len(z_arr), dtype=complex)
        dli = np.zeros(len(z_arr), dtype=complex)
        for j in range(m_cnt):
            if j != i:
                dz = z_arr - v_mix[j]
                dli = dli * dz + li
                li = li * dz
        phi[:, i] = np.real(li / denom)
        dphi[:, i] = dli / denom
    return phi, dphi


def _mixed_ds_kernel_matrix(
    x_pts: BoundaryPoints2D,
    y_pts: BoundaryPoints2D,
    x_is_d: np.ndarray,
    y_is_d: np.ndarray,
) -> np.ndarray:
    """Evaluate scaled mixed D+S kernel matrix without quadrature weights.

    Dirichlet rows carry factor ``-2`` (matching ``(I - 2K) rho_D - 2S rho_N``)
    and Neumann rows carry factor ``+2`` (matching
    ``(I + 2K') rho_N + 2T rho_D``), where ``T = d(D)/dn_x`` acts strictly
    between distinct Dirichlet and Neumann sides.
    """
    disp, same_side = _boundary_displacements(x_pts, y_pts)
    r2 = np.where(same_side, 1.0, np.real(disp * np.conj(disp)))
    kap_y = np.broadcast_to(y_pts.curvature[None, :], disp.shape)

    k_dd = np.where(
        same_side,
        kap_y / (2.0 * math.pi),
        -np.real(disp * np.conj(y_pts.normal[None, :])) / (math.pi * r2),
    )
    k_dn = np.where(same_side, 0.0, np.log(np.sqrt(r2)) / math.pi)
    k_nn = np.where(
        same_side,
        -kap_y / (2.0 * math.pi),
        -np.real(disp * np.conj(x_pts.normal[:, None])) / (math.pi * r2),
    )
    safe_d2 = np.where(same_side, 1.0 + 0.0j, disp * disp)
    k_nd = np.where(
        same_side,
        0.0,
        np.real(
            x_pts.normal[:, None]
            * (-y_pts.tangent[None, :] / (1j * math.pi * safe_d2))
        ),
    )
    xd = x_is_d[:, None]
    yd = y_is_d[None, :]
    return np.where(xd, np.where(yd, k_dd, k_dn), np.where(yd, k_nd, k_nn))


class MixedCornerBVPSolution:
    """Solved 2D mixed Dirichlet/Neumann Laplace BIE solution.

    Represents the interior harmonic field as

    .. math::

       u(z) = \\sum_{m=1}^{M} a_m \\phi_m(z)
            + \\mathcal{D}_{\\Gamma_D}[\\rho_D](z)
            + \\mathcal{S}_{\\Gamma_N}[\\rho_N](z),

    with exact corner-relative evaluation for both field and gradient down to
    :math:`r = 10^{-12}`.

    Parameters:
        domain: Underlying :class:`PolygonDomain2D`.
        side_kinds: Per-side boundary condition tuple (``"dirichlet"`` or
            ``"neumann"``).
        dirichlet_panels: List of ``(_BoundaryPanel, density_values)`` on
            Dirichlet sides.
        neumann_panels: List of ``(_BoundaryPanel, density_values)`` on
            Neumann sides.
        mixed_corners: Indices of corners where boundary condition kind changes.
        harmonic_coeffs: Coefficients ``a_m`` of the corner-trace harmonic
            basis ``phi_m(z)``.
        options: :class:`CornerOptions` used for the solve.
    """

    def __init__(
        self,
        domain: PolygonDomain2D,
        side_kinds: tuple[str, ...],
        dirichlet_panels: list[tuple[_BoundaryPanel, np.ndarray]],
        neumann_panels: list[tuple[_BoundaryPanel, np.ndarray]],
        mixed_corners: tuple[int, ...],
        harmonic_coeffs: np.ndarray,
        options: CornerOptions,
    ) -> None:
        self.domain = domain
        self.side_kinds = side_kinds
        self.dirichlet_panels = dirichlet_panels
        self.neumann_panels = neumann_panels
        self.mixed_corners = mixed_corners
        self.harmonic_coeffs = np.asarray(harmonic_coeffs, dtype=float)
        self.options = options

    def evaluate_field(
        self,
        targets_z: np.ndarray,
        *,
        corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the interior harmonic potential ``u(z)`` at targets."""
        z_arr = np.asarray(targets_z, dtype=complex)
        v_mix = self.domain.vertices[list(self.mixed_corners)]
        phi, _ = _eval_mixed_harmonic_basis(v_mix, z_arr)
        pot = phi @ self.harmonic_coeffs
        if self.dirichlet_panels:
            p_d, _ = _evaluate_panel_potential_and_grad(
                self.domain,
                self.dirichlet_panels,
                "dirichlet",
                z_arr,
                corner_indices=corner_indices,
                corner_offsets=corner_offsets,
                compute_gradient=False,
            )
            pot = pot + p_d
        if self.neumann_panels:
            p_n, _ = _evaluate_panel_potential_and_grad(
                self.domain,
                self.neumann_panels,
                "neumann",
                z_arr,
                corner_indices=corner_indices,
                corner_offsets=corner_offsets,
                compute_gradient=False,
            )
            pot = pot + p_n
        return pot

    def evaluate_field_and_gradient(
        self,
        targets_z: np.ndarray,
        *,
        corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``u(z)`` and ``grad u(z)`` at interior targets.

        Parameters:
            targets_z: 1D complex array of interior target points.
            corner_indices: Optional integer corner index per target (``-1``
                for interior points away from corners).
            corner_offsets: Optional complex offset ``z - V_j`` per target.

        Returns:
            Tuple ``(u, grad_xy)`` with ``u`` of shape ``(M,)`` and
            ``grad_xy`` of shape ``(M, 2)``.
        """
        z_arr = np.asarray(targets_z, dtype=complex)
        v_mix = self.domain.vertices[list(self.mixed_corners)]
        phi, dphi = _eval_mixed_harmonic_basis(v_mix, z_arr)
        pot = phi @ self.harmonic_coeffs
        df_base = dphi @ self.harmonic_coeffs
        grad_xy = np.column_stack([np.real(df_base), -np.imag(df_base)])
        if self.dirichlet_panels:
            p_d, g_d = _evaluate_panel_potential_and_grad(
                self.domain,
                self.dirichlet_panels,
                "dirichlet",
                z_arr,
                corner_indices=corner_indices,
                corner_offsets=corner_offsets,
                compute_gradient=True,
            )
            assert g_d is not None
            pot = pot + p_d
            grad_xy = grad_xy + g_d
        if self.neumann_panels:
            p_n, g_n = _evaluate_panel_potential_and_grad(
                self.domain,
                self.neumann_panels,
                "neumann",
                z_arr,
                corner_indices=corner_indices,
                corner_offsets=corner_offsets,
                compute_gradient=True,
            )
            assert g_n is not None
            pot = pot + p_n
            grad_xy = grad_xy + g_n
        return pot, grad_xy


def solve_polygon_laplace_mixed(
    domain: PolygonDomain2D,
    side_kinds: Sequence[str],
    dirichlet_data: Callable[[BoundaryPoints2D], np.ndarray],
    neumann_data: Callable[[BoundaryPoints2D], np.ndarray],
    *,
    options: CornerOptions | None = None,
    panels_per_shortest_side: int = 4,
    mixed_band: tuple[float, float] = (0.25, 25.0),
    deep_rcip_levels: int = 24,
) -> tuple[MixedCornerBVPSolution, dict[str, Any]]:
    """Solve a 2D interior mixed Dirichlet/Neumann Laplace BVP.

    Uses the augmented mixed layer representation

    .. math::

       u(z) = \\sum_{m=1}^{M} a_m \\phi_m(z)
            + \\mathcal{D}_{\\Gamma_D}[\\rho_D](z)
            + \\mathcal{S}_{\\Gamma_N}[\\rho_N](z),

    enforcing :math:`\\rho_D(V_m) = 0` at every mixed Dirichlet/Neumann corner
    :math:`V_m` (eliminating the :math:`1/r` hypersingular endpoint term) while
    matching exact corner traces :math:`u(V_m) = g(V_m)` via the smooth
    harmonic basis :math:`\\phi_m`.

    Supports both ``basis="power_band"`` (with optional ``outer_shells >= 0``
    dyadic Gauss-Legendre shells wrapped around each corner's power-band tip)
    and ``basis="dyadic_rcip"`` (dyadically graded panels down to
    ``2**(-deep_rcip_levels)``) for head-to-head comparison of accuracy,
    gradient fidelity, DOF count, conditioning, and runtime.

    Parameters:
        domain: 2D polygon or circular-arc domain.
        side_kinds: Per-side boundary condition types (``"dirichlet"`` or
            ``"neumann"``), length equal to ``domain.num_vertices``. Must
            include at least one Dirichlet side and one Neumann side.
        dirichlet_data: Callable mapping :class:`BoundaryPoints2D` to Dirichlet
            values ``g`` on Dirichlet sides.
        neumann_data: Callable mapping :class:`BoundaryPoints2D` to outward
            normal fluxes ``h = du/dn`` on Neumann sides.
        options: :class:`CornerOptions` controlling ``basis``, ``band``,
            ``power_tol``, ``n_coarse``, and ``outer_shells``.
        panels_per_shortest_side: Coarse mesh factor ``p`` (default ``4``).
        mixed_band: Power band ``(beta_min, beta_max)`` used on mixed corners
            (default ``(0.25, 25.0)``, covering every mixed opening angle
            ``0 < omega < 2*pi`` since ``pi / (2*omega) > 1/4``).
        deep_rcip_levels: Number of dyadic shells per corner when
            ``basis="dyadic_rcip"`` (default ``24``).

    Returns:
        Tuple ``(solution, info)`` where ``info`` records DOF count, condition
        number estimate, residual, solver mode, and mixed corner indices.
    """
    nv = domain.num_vertices
    if len(side_kinds) != nv:
        raise ValueError(
            f"side_kinds length ({len(side_kinds)}) must match "
            f"domain.num_vertices ({nv})"
        )
    sk = tuple(k.lower() for k in side_kinds)
    for k in sk:
        if k not in ("dirichlet", "neumann"):
            raise ValueError(
                f"Each side kind must be 'dirichlet' or 'neumann', got {k!r}"
            )
    if "dirichlet" not in sk or "neumann" not in sk:
        raise ValueError(
            "solve_polygon_laplace_mixed requires at least one 'dirichlet' "
            "and one 'neumann' side."
        )

    opts = CornerOptions() if options is None else options
    nc = opts.n_coarse
    coarse_panels, star_starts, h_corner = _coarse_polygon_mesh(
        domain, panels_per_shortest_side
    )
    corner_radii = 2.0 * h_corner
    mixed_corners = tuple(
        c for c in range(nv) if sk[(c - 1) % nv] != sk[c]
    )
    mixed_set = set(mixed_corners)
    v_mix = domain.vertices[list(mixed_corners)]
    m_mix = len(mixed_corners)

    star_set = {idx for s in star_starts for idx in range(s, s + 4)}
    base_mid_panels = [
        p for idx, p in enumerate(coarse_panels) if idx not in star_set
    ]

    if opts.basis == "dyadic_rcip":
        # Pure dyadic graded panel discretization for direct comparison
        all_panels: list[_BoundaryPanel] = list(base_mid_panels)
        n_lvl = max(int(deep_rcip_levels), 2)
        for c in range(nv):
            h_c = float(corner_radii[c])
            edges_c = [0.0] + [
                h_c * (2.0 ** (-k)) for k in range(n_lvl, -1, -1)
            ]
            for br in (1, 0):
                segs = list(pairwise(edges_c))
                if br == 1:
                    segs = list(reversed(segs))
                for a_e, b_e in segs:
                    all_panels.append(_BoundaryPanel(c, br, a_e, b_e))

        pts, w = _panel_points(domain, all_panels, nc)
        sw = np.sqrt(w)
        n_p_tot = len(w)
        n_tot = n_p_tot + m_mix
        is_d = np.array([sk[int(s)] == "dirichlet" for s in pts.side])

        k_mat = _mixed_ds_kernel_matrix(pts, pts, is_d, is_d) * w[None, :]
        a_sys = np.zeros((n_tot, n_tot), dtype=float)
        a_sys[:n_p_tot, :n_p_tot] = (
            np.eye(n_p_tot, dtype=float)
            + sw[:, None] * k_mat / sw[None, :]
        )
        phi_p, dphi_p = _eval_mixed_harmonic_basis(v_mix, pts.z)
        a_sys[:n_p_tot, n_p_tot:] = (
            np.where(
                is_d[:, None],
                -2.0 * phi_p,
                2.0 * np.real(dphi_p * pts.normal[:, None]),
            )
            * sw[:, None]
        )

        rhs = np.zeros(n_tot, dtype=float)
        g_vals = dirichlet_data(pts)
        h_vals = neumann_data(pts)
        rhs[:n_p_tot] = np.where(is_d, -2.0 * g_vals, 2.0 * h_vals) * sw

        for m_idx, c_m in enumerate(mixed_corners):
            row = n_p_tot + m_idx
            x_v = BoundaryPoints2D(domain, c_m, 0, np.array([0.0]))
            rhs[row] = -2.0 * float(dirichlet_data(x_v)[0])
            a_sys[row, row] = -2.0
            xv_d = np.array([True])
            k_row = _mixed_ds_kernel_matrix(x_v, pts, xv_d, is_d)[0]
            # Handle incident Neumann branch directly from exact corner offset
            inc_n = (pts.corner == c_m) & (~is_d)
            if np.any(inc_n):
                k_row[inc_n] = np.log(np.abs(pts.offset[inc_n])) / math.pi
            a_sys[row, :n_p_tot] = k_row * sw

        # Column equilibration + LU with fast O(n^2) LAPACK 1-norm rcond
        col_norm = np.linalg.norm(a_sys, axis=0)
        col_norm = np.where(col_norm > 0.0, col_norm, 1.0)
        a_eq = a_sys / col_norm[None, :]
        lu_eq, piv_eq = lu_factor(a_eq)
        anorm = float(np.linalg.norm(a_eq, 1))
        gecon_d: Any = get_lapack_funcs("gecon", (lu_eq,))
        rcond_val, _ = gecon_d(lu_eq, anorm)
        cond_est = (
            (1.0 / float(rcond_val)) if float(rcond_val) > 0.0 else math.inf
        )
        sol_eq = lu_solve((lu_eq, piv_eq), rhs)
        sol_vec = sol_eq / col_norm
        res = float(
            np.linalg.norm(a_sys @ sol_vec - rhs)
            / max(np.linalg.norm(rhs), 1e-300)
        )
        rho_all = sol_vec[:n_p_tot] / sw
        a_coef = sol_vec[n_p_tot:]
        d_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
        n_panels: list[tuple[_BoundaryPanel, np.ndarray]] = []
        for idx_p, pan in enumerate(all_panels):
            side_p = (
                pan.corner
                if pan.branch == 0
                else (pan.corner - 1) % nv
            )
            vals_p = rho_all[idx_p * nc : (idx_p + 1) * nc].copy()
            if sk[side_p] == "dirichlet":
                d_panels.append((pan, vals_p))
            else:
                n_panels.append((pan, vals_p))
        sol = MixedCornerBVPSolution(
            domain=domain,
            side_kinds=sk,
            dirichlet_panels=d_panels,
            neumann_panels=n_panels,
            mixed_corners=mixed_corners,
            harmonic_coeffs=a_coef,
            options=opts,
        )
        info: dict[str, Any] = {
            "basis": "dyadic_rcip",
            "mode": "mixed_dyadic_rcip",
            "unknowns": n_tot,
            "mixed_corners": mixed_corners,
            "condition_number": cond_est,
            "residual": res,
            "outer_shells": n_lvl,
        }
        return sol, info

    if opts.basis != "power_band":
        raise ValueError(f"Unknown basis {opts.basis!r}")

    # Power-band (m=0) or hybrid m outer dyadic shells + power-band tip on
    # [0, H * 2^(-m)] for every corner!
    m_shells = max(0, int(opts.outer_shells))
    tip_scale = 2.0 ** (-m_shells)
    tol_pb = float(opts.power_tol)
    dec_prec = 75 if tol_pb <= 1e-13 else 65
    pb_d_pure = build_power_band_basis(
        band=opts.band,
        tol=tol_pb,
        kind="dirichlet",
        n_coarse=nc,
        include_constant=True,
        decimal_prec=dec_prec,
    )
    pb_n_pure = build_power_band_basis(
        band=opts.band,
        tol=tol_pb,
        kind="neumann",
        n_coarse=nc,
        include_constant=False,
        decimal_prec=dec_prec,
    )
    pb_d_mix = build_power_band_basis(
        band=mixed_band,
        tol=tol_pb,
        kind="dirichlet",
        n_coarse=nc,
        include_constant=False,
        decimal_prec=dec_prec,
    )
    pb_n_mix = build_power_band_basis(
        band=mixed_band,
        tol=tol_pb,
        kind="neumann",
        n_coarse=nc,
        include_constant=False,
        decimal_prec=dec_prec,
    )

    # Outer dyadic Gauss-Legendre shells + middle panels
    gauss_panels: list[_BoundaryPanel] = list(base_mid_panels)
    if m_shells > 0:
        for c in range(nv):
            h_c = float(corner_radii[c])
            outer_edges = [
                h_c * (2.0 ** (-k)) for k in range(m_shells, -1, -1)
            ]
            for br in (1, 0):
                segs = list(pairwise(outer_edges))
                if br == 1:
                    segs = list(reversed(segs))
                for a_e, b_e in segs:
                    gauss_panels.append(_BoundaryPanel(c, br, a_e, b_e))

    n_branches = 2 * nv
    pbs: list[PowerBandCornerBasis] = []
    br_is_d: list[bool] = []
    for i in range(n_branches):
        c_i, br_i = i // 2, i % 2
        s_i = c_i if br_i == 0 else (c_i - 1) % nv
        is_d_i = sk[s_i] == "dirichlet"
        br_is_d.append(is_d_i)
        if c_i in mixed_set:
            pbs.append(pb_d_mix if is_d_i else pb_n_mix)
        else:
            pbs.append(pb_d_pure if is_d_i else pb_n_pure)

    sl_br: list[slice] = []
    off = 0
    for pb_i in pbs:
        sl_br.append(slice(off, off + pb_i.num_nodes))
        off += pb_i.num_nodes
    n_gauss = len(gauss_panels) * nc
    sl_gauss = slice(off, off + n_gauss)
    off += n_gauss
    sl_aug = slice(off, off + m_mix)
    n_tot = off + m_mix

    tip_radii = corner_radii * tip_scale
    branch_pts = [
        BoundaryPoints2D(
            domain, i // 2, i % 2, float(tip_radii[i // 2]) * pbs[i].nodes
        )
        for i in range(n_branches)
    ]

    a_sys = np.zeros((n_tot, n_tot), dtype=float)
    rhs = np.zeros(n_tot, dtype=float)

    if n_gauss > 0:
        x_g, w_g = _panel_points(domain, gauss_panels, nc)
        sw_g = np.sqrt(w_g)
        g_is_d = np.array([sk[int(s)] == "dirichlet" for s in x_g.side])
        k_gg = _mixed_ds_kernel_matrix(x_g, x_g, g_is_d, g_is_d) * w_g[None, :]
        a_sys[sl_gauss, sl_gauss] = (
            sw_g[:, None] * k_gg / sw_g[None, :]
        )
        phi_g, dphi_g = _eval_mixed_harmonic_basis(v_mix, x_g.z)
        a_sys[sl_gauss, sl_aug] = (
            np.where(
                g_is_d[:, None],
                -2.0 * phi_g,
                2.0 * np.real(dphi_g * x_g.normal[:, None]),
            )
            * sw_g[:, None]
        )
        rhs[sl_gauss] = (
            np.where(
                g_is_d, -2.0 * dirichlet_data(x_g), 2.0 * neumann_data(x_g)
            )
            * sw_g
        )
    else:
        x_g = None
        sw_g = np.empty(0, dtype=float)
        g_is_d = np.empty(0, dtype=bool)

    for i in range(n_branches):
        c_i, br_i = i // 2, i % 2
        h_i = float(tip_radii[c_i])
        pb_i = pbs[i]
        sx_i = pb_i.nodes ** pb_i.weight_exponent
        phi_i, dphi_i = _eval_mixed_harmonic_basis(v_mix, branch_pts[i].z)
        if br_is_d[i]:
            rhs[sl_br[i]] = -2.0 * dirichlet_data(branch_pts[i]) * sx_i
            a_sys[sl_br[i], sl_aug] = -2.0 * phi_i * sx_i[:, None]
        else:
            rhs[sl_br[i]] = 2.0 * neumann_data(branch_pts[i]) * sx_i
            a_sys[sl_br[i], sl_aug] = (
                2.0
                * np.real(dphi_i * branch_pts[i].normal[:, None])
                * sx_i[:, None]
            )

        yq_pts = BoundaryPoints2D(domain, c_i, br_i, h_i * pb_i.far_nodes)
        yi_d_far = np.full(len(yq_pts), br_is_d[i], dtype=bool)
        nf = pb_i.n_fine_per_panel
        edges_pb = pb_i.fine_edges
        fine_panels_i: list[_BoundaryPanel] | None = None
        y_f_i: BoundaryPoints2D | None = None
        w_f_i: np.ndarray | None = None
        e_m_i: np.ndarray | None = None

        def _ensure_fine(
            _c: int = c_i,
            _br: int = br_i,
            _h: float = h_i,
            _pb: PowerBandCornerBasis = pb_i,
            _nf: int = nf,
            _edges: np.ndarray = edges_pb,
        ) -> tuple[BoundaryPoints2D, np.ndarray, np.ndarray]:
            nonlocal fine_panels_i, y_f_i, w_f_i, e_m_i
            if y_f_i is None:
                fine_panels_i = [
                    _BoundaryPanel(
                        _c,
                        _br,
                        _h * float(_edges[q]),
                        _h * float(_edges[q + 1]),
                    )
                    for q in range(len(_edges) - 1)
                ]
                y_f_i, w_f_i = _panel_points(domain, fine_panels_i, _nf)
                e_m_i = (
                    _pb.fine_interp
                    if _br == 0
                    else _pb.fine_interp.reshape(-1, _nf, _pb.num_nodes)[
                        :, ::-1, :
                    ].reshape(-1, _pb.num_nodes)
                )
            assert y_f_i is not None and w_f_i is not None and e_m_i is not None
            return y_f_i, w_f_i, e_m_i

        for j in range(n_branches):
            sx_j = pbs[j].nodes ** pbs[j].weight_exponent
            xj_d = np.full(len(branch_pts[j]), br_is_d[j], dtype=bool)
            if j // 2 == c_i:
                side_i = int(branch_pts[i].side[0])
                if j == i and domain.curvatures[side_i] == 0.0:
                    continue
                y_f, w_f, e_m = _ensure_fine()
                yi_d_f = np.full(len(y_f), br_is_d[i], dtype=bool)
                k_f = (
                    _mixed_ds_kernel_matrix(
                        branch_pts[j], y_f, xj_d, yi_d_f
                    )
                    * w_f[None, :]
                )
                a_sys[sl_br[j], sl_br[i]] = sx_j[:, None] * (k_f @ e_m)
            else:
                k_far = (
                    _mixed_ds_kernel_matrix(
                        branch_pts[j], yq_pts, xj_d, yi_d_far
                    )
                    * h_i
                )
                a_sys[sl_br[j], sl_br[i]] = sx_j[:, None] * (
                    k_far @ pb_i.far_matrix
                )

        if n_gauss > 0:
            assert x_g is not None
            # Use fine rule for outer dyadic shells sharing the same corner c_i
            same_c_g = x_g.corner == c_i
            if np.any(same_c_g):
                y_f, w_f, e_m = _ensure_fine()
                yi_d_f = np.full(len(y_f), br_is_d[i], dtype=bool)
                k_gf = (
                    _mixed_ds_kernel_matrix(x_g, y_f, g_is_d, yi_d_f)
                    * w_f[None, :]
                )
                a_sys[sl_gauss, sl_br[i]] = sw_g[:, None] * (k_gf @ e_m)
            else:
                k_gf = (
                    _mixed_ds_kernel_matrix(x_g, yq_pts, g_is_d, yi_d_far)
                    * h_i
                )
                a_sys[sl_gauss, sl_br[i]] = sw_g[:, None] * (
                    k_gf @ pb_i.far_matrix
                )

    if n_gauss > 0:
        assert x_g is not None
        for j in range(n_branches):
            sx_j = pbs[j].nodes ** pbs[j].weight_exponent
            xj_d = np.full(len(branch_pts[j]), br_is_d[j], dtype=bool)
            a_sys[sl_br[j], sl_gauss] = sx_j[:, None] * (
                _mixed_ds_kernel_matrix(branch_pts[j], x_g, xj_d, g_is_d)
                * sw_g[None, :]
            )

    # Augmented corner trace rows: -2 a_m - 2 D_D(V_m) - 2 S_N(V_m) = -2 g(V_m)
    for m_idx, c_m in enumerate(mixed_corners):
        row = sl_aug.start + m_idx
        x_v = BoundaryPoints2D(domain, c_m, 0, np.array([0.0]))
        rhs[row] = -2.0 * float(dirichlet_data(x_v)[0])
        a_sys[row, sl_aug.start + m_idx] = -2.0
        xv_d = np.array([True])
        if n_gauss > 0:
            assert x_g is not None
            k_vg = _mixed_ds_kernel_matrix(x_v, x_g, xv_d, g_is_d)[0]
            inc_n_g = (x_g.corner == c_m) & (~g_is_d)
            if np.any(inc_n_g):
                k_vg[inc_n_g] = np.log(np.abs(x_g.offset[inc_n_g])) / math.pi
            a_sys[row, sl_gauss] = k_vg * sw_g
        for i in range(n_branches):
            c_i, br_i = i // 2, i % 2
            h_i = float(tip_radii[c_i])
            pb_i = pbs[i]
            if c_i == c_m:
                side_i = int(branch_pts[i].side[0])
                if br_is_d[i] and domain.curvatures[side_i] == 0.0:
                    continue
                nf = pb_i.n_fine_per_panel
                edges_pb = pb_i.fine_edges
                f_pans = [
                    _BoundaryPanel(
                        c_i,
                        br_i,
                        h_i * float(edges_pb[q]),
                        h_i * float(edges_pb[q + 1]),
                    )
                    for q in range(len(edges_pb) - 1)
                ]
                y_f, w_f = _panel_points(domain, f_pans, nf)
                e_m = (
                    pb_i.fine_interp
                    if br_i == 0
                    else pb_i.fine_interp.reshape(-1, nf, pb_i.num_nodes)[
                        :, ::-1, :
                    ].reshape(-1, pb_i.num_nodes)
                )
                if br_is_d[i]:
                    k_v = (y_f.curvature / (2.0 * math.pi)) * w_f
                else:
                    k_v = (np.log(np.abs(y_f.offset)) / math.pi) * w_f
                a_sys[row, sl_br[i]] = k_v @ e_m
            else:
                yq_pts = BoundaryPoints2D(
                    domain, c_i, br_i, h_i * pb_i.far_nodes
                )
                yi_d_far = np.full(len(yq_pts), br_is_d[i], dtype=bool)
                k_far = (
                    _mixed_ds_kernel_matrix(x_v, yq_pts, xv_d, yi_d_far)[0]
                    * h_i
                )
                a_sys[row, sl_br[i]] = k_far @ pb_i.far_matrix

    for k in range(sl_aug.start):
        a_sys[k, k] += 1.0

    # Column-equilibrated LU with fast O(n^2) LAPACK 1-norm rcond
    col_norm = np.linalg.norm(a_sys, axis=0)
    col_norm = np.where(col_norm > 0.0, col_norm, 1.0)
    a_eq = a_sys / col_norm[None, :]
    lu_eq, piv_eq = lu_factor(a_eq)
    anorm = float(np.linalg.norm(a_eq, 1))
    gecon_p: Any = get_lapack_funcs("gecon", (lu_eq,))
    rcond_val, _ = gecon_p(lu_eq, anorm)
    cond_est = (1.0 / float(rcond_val)) if float(rcond_val) > 0.0 else math.inf
    sol_eq = lu_solve((lu_eq, piv_eq), rhs)
    sol_vec = sol_eq / col_norm
    res = float(
        np.linalg.norm(a_sys @ sol_vec - rhs)
        / max(np.linalg.norm(rhs), 1e-300)
    )

    d_panels = []
    n_panels = []
    for i in range(n_branches):
        c_i, br_i = i // 2, i % 2
        h_i = float(tip_radii[c_i])
        pb_i = pbs[i]
        nf = pb_i.n_fine_per_panel
        edges_pb = pb_i.fine_edges
        rho_f = pb_i.fine_interp @ sol_vec[sl_br[i]]
        target_list = d_panels if br_is_d[i] else n_panels
        for q in range(len(edges_pb) - 1):
            sl = slice(q * nf, (q + 1) * nf)
            vals = rho_f[sl] if br_i == 0 else rho_f[sl][::-1]
            target_list.append(
                (
                    _BoundaryPanel(
                        c_i,
                        br_i,
                        h_i * float(edges_pb[q]),
                        h_i * float(edges_pb[q + 1]),
                    ),
                    vals,
                )
            )
    if n_gauss > 0:
        y_g = sol_vec[sl_gauss] / sw_g
        for idx_p, pan in enumerate(gauss_panels):
            side_p = (
                pan.corner
                if pan.branch == 0
                else (pan.corner - 1) % nv
            )
            vals_p = y_g[idx_p * nc : (idx_p + 1) * nc].copy()
            if sk[side_p] == "dirichlet":
                d_panels.append((pan, vals_p))
            else:
                n_panels.append((pan, vals_p))

    sol = MixedCornerBVPSolution(
        domain=domain,
        side_kinds=sk,
        dirichlet_panels=d_panels,
        neumann_panels=n_panels,
        mixed_corners=mixed_corners,
        harmonic_coeffs=sol_vec[sl_aug].copy(),
        options=opts,
    )
    info = {
        "basis": "power_band",
        "mode": (
            "mixed_hybrid_power_band"
            if m_shells > 0
            else "mixed_power_band"
        ),
        "unknowns": n_tot,
        "mixed_corners": mixed_corners,
        "condition_number": cond_est,
        "residual": res,
        "outer_shells": m_shells,
    }
    return sol, info


# ---------------------------------------------------------------------------
# Precomputed universal Zhao-Serkh power-band tables (gamma in 10..100)
# ---------------------------------------------------------------------------

_TableEntry = tuple[tuple[float, ...], tuple[float, ...], float]

_STANDARD_ZHAO_SERKH_TABLES: dict[tuple[int, str], _TableEntry] = {
    (10, '1e-4'): (
        (
            1.055253800272802, 1.302038303718701, 1.791430959467005,
            2.6028580302686013, 3.8419306330618626, 5.582129719905726,
            7.680265604659546, 9.476393259531328,
        ),
        (
            0.020093967934687058, 0.10808334364908793, 0.27616071866596187,
            0.5445117631420933, 0.9512039048700454, 1.566786363361836,
            2.5283418218425053, 4.1615743736231785,
        ),
        1.6462048740987214e-06,
    ),
    (10, '1e-6'): (
        (
            1.0300807823278442, 1.1617377939619191, 1.4120061279854677,
            1.804457552116666, 2.373514350269581, 3.16227766016838,
            4.213161803240925, 5.54183166474035, 7.082122238567877,
            8.607794333604845, 9.707976472875597,
        ),
        (
            0.014823269078321126, 0.07897416387730573, 0.19810272961700467,
            0.37929469641780783, 0.6344538124174496, 0.9826286521633788,
            1.4538713561627068, 2.095896427522706, 2.987125380098714,
            4.269718050556575, 6.278924896353776,
        ),
        1.8789369571934604e-09,
    ),
    (10, '1e-8'): (
        (
            1.018891643333687, 1.1008201334467467, 1.2534883652204245,
            1.4861262831254451, 1.8122834646888437, 2.249819077928779,
            2.820164930681546, 3.5458919055430247, 4.444801850114174,
            5.517900590522095, 6.728903265857853, 7.9777365929052815,
            9.084136178259461, 9.814586335482389,
        ),
        (
            0.011746329787513308, 0.062320819307048726, 0.15511267350194194,
            0.29344266683108944, 0.48257669261071173, 0.7303683829518018,
            1.0482230107424666, 1.4525389326391875, 1.9668813290818536,
            2.6254296296342146, 3.479080270566287, 4.608312954724514,
            6.157707794279474, 8.473189311464617,
        ),
        1.676679449283764e-12,
    ),
    (10, '1e-10'): (
        (
            1.011593578236566, 1.0615687870350679, 1.1534591856320398,
            1.2907208415644753, 1.4783985784300564, 1.7231904708984187,
            2.0334409651271232, 2.4189845010780213, 2.8906822503171683,
            3.459390944439774, 4.133966131466943, 4.917772471144662,
            5.803189008343521, 6.764075768132311, 7.747608683438518,
            8.669574203026945, 9.42002074865984, 9.885392923739431,
        ),
        (
            0.009201465568992638, 0.048687661752359425, 0.12058003544506532,
            0.22641714140267016, 0.36853959674972736, 0.5502694689471009,
            0.7761547345271445, 1.0523108006400232, 1.3868900914472992,
            1.7907239413224334, 2.27820897469418, 2.8685732220193425,
            3.5878056712832223, 4.471894735779542, 5.57296973941924,
            6.972828169823323, 8.819691928350808, 11.474479293959483,
        ),
        1.1309158002979206e-16,
    ),
    (10, '1e-12'): (
        (
            1.0085802501653087, 1.0454734208126968, 1.1129310819552165,
            1.212842829244584, 1.347953508535116, 1.521902433566024,
            1.7392419075628978, 2.0054227104584434, 2.3267110352303773,
            2.709978803678624, 3.1622776601683795, 3.690065762295128,
            4.2979123099443495, 4.986479881697351, 5.74963146674199,
            6.570723444188628, 7.418653489664838, 8.245091415701797,
            8.985282343298229, 9.565044697383621, 9.914927442175252,
        ),
        (
            0.007915726670320514, 0.041838166580999835, 0.10340717510165547,
            0.19358946490502388, 0.31382762494907723, 0.46612594883490777,
            0.6531583591524842, 0.8784145064438981, 1.1463943630849815,
            1.4628641067482229, 1.8351906832979918, 2.2727809296965233,
            2.7876682574659197, 3.3953256637452536, 4.115859522912096,
            4.975902641361556, 6.011902737954767, 7.276475929883049,
            8.852475662375797, 10.891228542708394, 13.764754071113297,
        ),
        7.42229888758265e-20,
    ),
    (10, '1e-13'): (
        (
            1.0071805142681012, 1.0380190369624525, 1.0942587122340077,
            1.177222442512716, 1.2888260064992907, 1.4316058863490353,
            1.6087353876785262, 1.8240274447746252, 2.0819093154754253,
            2.387345103690528, 2.745669344986797, 3.162277660168379,
            3.642099154531693, 4.18875343348613, 4.80328318129284,
            5.482373649940113, 6.216062676678249, 6.985162673159009,
            7.758999236182393, 8.494571322184067, 9.138606700772144,
            9.633734684927289, 9.92870677930739,
        ),
        (
            0.007241277938515685, 0.03825380148178418, 0.09445980085238832,
            0.17659562352114366, 0.2857491808034692, 0.4234168010212392,
            0.5915703675895636, 0.7927466218070716, 1.0301642650421596,
            1.30787536905454, 1.6309593938200857, 2.0057710099043957,
            2.4402581393789387, 2.9443767014708397, 3.5306484424014997,
            4.2149477372271, 5.0176828801716775, 5.965704920324965,
            7.095659840968146, 8.46049018549172, 10.143838476495853,
            12.299188018266127, 15.305760792903257,
        ),
        5.357178882215027e-22,
    ),
    (10, '1e-14'): (
        (
            1.0060973993664708, 1.032260489562101, 1.079876835765913,
            1.1499005028693081, 1.2437090978949794, 1.3631239671822992,
            1.5104224762862573, 1.6883445981895908, 1.9000872194969303,
            2.149275352677912, 2.43989396487824, 2.7761566527453465,
            3.162277660168379, 3.602102204899346, 4.098538766007004,
            4.652730971646046, 5.262916300572567, 5.922961468128594,
            6.620664189656025, 7.33608992340653, 8.040465424692435,
            8.696404580263541, 9.260315314484362, 9.687477241565388,
            9.93939553595596,
        ),
        (
            0.006672785901630275, 0.03523665306666535, 0.08694693671134,
            0.16237808642300014, 0.2623715929422258, 0.3880757219131654,
            0.5409891925432105, 0.7230183450579044, 0.9365511370762777,
            1.1845515455685292, 1.470678757810176, 1.7994367196199599,
            2.1763614965589735, 2.6082572286865875, 3.1034976283144333,
            3.6724215733943617, 4.327873194769626, 5.085978347229204,
            5.967330653864941, 6.998929775588189, 8.217602632769507,
            9.676647126279757, 11.460549095310146, 13.724976278671999,
            16.856165385956068,
        ),
        3.752089920210169e-24,
    ),
    (10, '1e-15'): (
        (
            1.0056455414063803, 1.0298606069806577, 1.0738941699293572,
            1.1385643304991557, 1.2250506953794313, 1.334911770096103,
            1.4700955006997252, 1.6329460223354968, 1.8262021361204173,
            2.0529800739371993, 2.3167294172420245, 2.621146008491428,
            2.9700190817614627, 3.3669817346995585, 3.8151251275602887,
            4.31642984527067, 4.870967880765656, 5.475845089768646,
            6.123901135260827, 6.802279168421557, 7.491131791638993,
            8.162927491668194, 8.782990764883632, 9.31190454331065,
            9.710051954815489, 9.943861518060478,
        ),
        (
            0.006420762483370175, 0.033900210864479426, 0.08362416952635321,
            0.1561039621307478, 0.2520857022248732, 0.37258411227717475,
            0.5189182695086697, 0.6927580274605383, 0.8961837588583356,
            1.131762132738535, 1.4026412002025406, 1.712668865242486,
            2.06654002273925, 2.469979663429255, 2.9299728600438133,
            3.4550591828356834, 4.055721295477129, 4.744919952269595,
            5.538869633373616, 6.458230812211532, 7.53006522478147,
            8.791291558495189, 10.295397325528873, 12.12730566202706,
            14.443779150502905, 17.634488661218857,
        ),
        3.108883345899397e-25,
    ),
    (20, '1e-4'): (
        (
            1.0628387532164856, 1.345763186576105, 1.9174051228005589,
            2.896021584425237, 4.472135954999579, 6.906025876174306,
            10.430763828766679, 14.861455714867683, 18.81752988350649,
        ),
        (
            0.010672176406212779, 0.0575510722829438, 0.14777223600490083,
            0.29361749706911633, 0.518368966568061, 0.864354219995885,
            1.4074329581404519, 2.2889809777063572, 3.834918623143898,
        ),
        4.682213479884603e-06,
    ),
    (20, '1e-6'): (
        (
            1.0309680080061534, 1.1667297997741477, 1.4258475619292703,
            1.83522998401221, 2.436619103952849, 3.2893388803935064,
            4.472135954999579, 6.080249170802183, 8.208094555096709,
            10.897816717377117, 14.02674488774846, 17.141929522903713,
            19.3992440547977,
        ),
        (
            0.0074909744335583785, 0.039915989456750366, 0.10015473160865287,
            0.19183100807789966, 0.3210065881391377, 0.49728260878400066,
            0.7354769723637252, 1.058089026795705, 1.4989420365584418,
            2.1091758479268523, 2.9694986733677475, 4.2228490541188055,
            6.2036289701569185,
        ),
        2.390859996626748e-09,
    ),
    (20, '1e-8'): (
        (
            1.0183937817435595, 1.0981718218965, 1.2468957659693698,
            1.4737945955145002, 1.7927975770230336, 2.2232242034553567,
            2.7905563323360947, 3.527109417406011, 4.472135954999579,
            5.670365626113427, 7.167029659371592, 8.995943804909917,
            11.155749124343581, 13.570412091936069, 16.039833116645053,
            18.212086306731837, 19.638768773468588,
        ),
        (
            0.00577300747145644, 0.0306202269619448, 0.07617078038683678,
            0.14398011276886516, 0.23649730399613628, 0.3573377975795646,
            0.5116750219158825, 0.7067883017379379, 0.9528024955431176,
            1.263666744791844, 1.6584686916255502, 2.1633312797412936,
            2.814516268294234, 3.6642779502464324, 4.793715473827658,
            6.347542982970956, 8.671949682544122,
        ),
        8.876143967322863e-13,
    ),
    (20, '1e-10'): (
        (
            1.0121746441112975, 1.0646976954813683, 1.1614566517615554,
            1.3064404288419147, 1.5055711446647948, 1.7669212416670763,
            2.1009663054783956, 2.5208656885746055, 3.0427259991333586,
            3.6857556073291975, 4.472135954999579, 5.426295753367262,
            6.5730532442607315, 7.933782466335511, 9.519429201624416,
            11.319123641940122, 13.283995293661704, 15.308773028196061,
            17.219755872650474, 18.78467482824564, 19.75943590007657,
        ),
        (
            0.004696657052476029, 0.024855030323209574, 0.06157241776444422,
            0.11566157979835805, 0.18835988686426317, 0.2814236583223204,
            0.39725507256285253, 0.5390751253655999, 0.7111521519285967,
            0.9190954024688265, 1.1702241732134857, 1.4740283638085356,
            1.8427533978284047, 2.292183411510134, 2.8427800577851707,
            3.5214982351456414, 4.36495689219018, 5.425561276854329,
            6.7850120326671854, 8.59090229479896, 11.202042535841262,
        ),
        2.704252065194408e-16,
    ),
    (20, '1e-12'): (
        (
            1.0086500331368216, 1.0458542438111178, 1.1139281998057629,
            1.21487209825585, 1.3516233201871812, 1.528141108954687,
            1.749501340857901, 2.0220075006913034, 2.353311473156998,
            2.752530674255328, 3.2303369622814206, 3.798974636044199,
            4.472135954999579, 5.264578449732853, 6.191304570862796,
            7.2660407337370785, 8.498662513708709, 9.891160143155853,
            11.431828906282874, 13.087796593392376, 14.797021996653827,
            16.462638354040156, 17.954478577243513, 19.12312362678715,
            19.828482965297276,
        ),
        (
            0.003958828729094496, 0.02092372708192856, 0.0517129266400348,
            0.09680599002307702, 0.15691747133686365, 0.23303804047372872,
            0.3264853098941422, 0.4389714380551766, 0.5726909558113574,
            0.7304321814369695, 0.9157155459155976, 1.1329621705668316,
            1.3876967659523791, 1.6867916600179957, 2.0387655971228456,
            2.4541646974810107, 2.946077415734295, 3.5308774427657137,
            4.229365680184493, 5.068641075439558, 6.085397134025215,
            7.3323026845271695, 8.892096028146272, 10.915802410922929,
            13.774715851479261,
        ),
        7.189424559977402e-20,
    ),
    (20, '1e-13'): (
        (
            1.0074362111511468, 1.0393862054347538, 1.0977089375193663,
            1.1838798911197472, 1.3000566413620755, 1.4491354334022852,
            1.6348122193423622, 1.8616548224965974, 2.1351836930045947,
            2.461955420466313, 2.849638496958791, 3.3070633829725677,
            3.84421725031475, 4.47213595499958, 5.2026195965804165,
            6.047661530461178, 7.0184341000953365, 8.123623942878643,
            9.366875583363196, 10.743130121822867, 12.233820963269668,
            13.801332531800654, 15.383945101842567, 16.893605635182663,
            18.219766020304586, 19.242125684777985, 19.85237355836853,
        ),
        (
            0.0036705637132456634, 0.019391663952581333, 0.04788823517182056,
            0.08954092424077868, 0.14491220182519374, 0.21477542718996195,
            0.3001489606216276, 0.40234100665507033, 0.5230074035714868,
            0.6642244880704736, 0.8285791658334318, 1.0192782585391718,
            1.2402792543427743, 1.4964452136180324, 1.7937285662999565,
            2.139393027040756, 2.542291294886967, 3.013230464988286,
            3.565480477922187, 4.215521296027279, 4.9842012236186015,
            5.898640182677539, 6.995586735539389, 8.327919038280065,
            9.979009517456152, 12.10169265054398, 15.073339083761491,
        ),
        1.1270480673276992e-21,
    ),
    (20, '1e-14'): (
        (
            1.0064611220525974, 1.0341982169812995, 1.0847347336209614,
            1.1591832719418012, 1.2591646501352443, 1.386847219989111,
            1.5449873656914936, 1.7369775906272333, 1.9669012395525378,
            2.239591172542953, 2.5606875768388546, 2.936686815862569,
            3.374968144035742, 3.883777454524345, 4.472135954999579,
            5.149625650332079, 5.925981860108542, 6.810395950964067,
            7.810402245435117, 8.930201299771563, 10.168278710602634,
            11.514253325961377, 12.945089677836009, 14.421199185990387,
            15.883546284317815, 17.253527103179362, 18.43768746413959,
            19.338652563507218, 19.87160712100989,
        ),
        (
            0.0034214498144567312, 0.018069244889641997, 0.04459399214565303,
            0.0833031396769318, 0.13464769395137244, 0.199243568555596,
            0.27789521586781835, 0.37162633537173684, 0.4817191452834921,
            0.6097635976877193, 0.7577179429768467, 0.9279820219087245,
            1.1234846162849685, 1.3477862759248707, 1.605199565582077,
            1.9009301225796802, 2.2412449289460064, 2.6336795502568506,
            3.087304746999121, 3.6130864984681494, 4.224395854777932,
            4.937764932398229, 5.774063115623622, 6.7604321946778745,
            7.933701483320572, 9.347003552982507, 11.084397059350994,
            13.300551572664162, 16.37878123501236,
        ),
        1.7286784015443012e-23,
    ),
    (20, '1e-15'): (
        (
            1.0056660153513253, 1.029973055439978, 1.0741915826588533,
            1.1391766770186444, 1.226169780398626, 1.3368270023180437,
            1.4732467221637824, 1.638002384667104, 1.8341802184610652,
            2.065420584398047, 2.3359606166436513, 2.6506742708709154,
            3.015103548380916, 3.4354711658890715, 3.9186598263511905,
            4.47213595499958, 5.103785703854458, 5.821617773591229,
            6.63327135505506, 7.545249984046031, 8.561788181487557,
            9.683257807672554, 10.904053919402003, 12.209994434205088,
            13.575458678520366, 14.960798940566141, 16.310954909929382,
            17.55653921246201, 18.618652689956605, 19.41798369808472,
            19.887318150065042,
        ),
        (
            0.0032040148161795986, 0.016916095273894934, 0.04172638803981864,
            0.0778869752935815, 0.12576523099024822, 0.1858600516515941,
            0.25881868404480857, 0.34545834002215686, 0.446793640637917,
            0.5640708053374842, 0.6988095303665182, 0.852853501733944,
            1.02843045193014, 1.2282226444749025, 1.4554487731568184,
            1.7139586973356253, 2.008343496859608, 2.344065391159547,
            2.7276155512047473, 3.1667132656268038, 3.6705681922608044,
            4.250240444771489, 4.919155276583609, 5.693869391024691,
            6.595265099892237, 7.650516325910205, 8.89655948930101,
            10.386819129714077, 12.20607791199652, 14.510849082280082,
            17.690251143679536,
        ),
        2.600811898866846e-25,
    ),
    (30, '1e-4'): (
        (
            1.0614558554555855, 1.3379383664128874, 1.8958837030913602,
            2.850934314804525, 4.3960729131053515, 6.824272616262917,
            10.522866080854254, 15.8237554081419, 22.422557535615216,
            28.26306892162157,
        ),
        (
            0.007030810475337794, 0.037891991187844844, 0.0971787647027695,
            0.19270655039597914, 0.3391493626668182, 0.5627480717726302,
            0.9089609738740703, 1.455688037185943, 2.344670779465454,
            3.9015356645488284,
        ),
        3.7832991932500308e-06,
    ),
    (30, '1e-6'): (
        (
            1.0320789777764732, 1.1728680245465177, 1.4422613288424364,
            1.8695946140487059, 2.5009708171140823, 3.4034683202295413,
            4.67011902320351, 6.423819146994937, 8.814537753057945,
            11.995341886722839, 16.046259319839084, 20.800668644480744,
            25.57832541440399, 29.067542936135045,
        ),
        (
            0.005079140984558959, 0.027074619496364968, 0.06798202167907778,
            0.13035065430886414, 0.21845907158275724, 0.3391017769517233,
            0.5027682516803301, 0.7253142957079476, 1.0302637368259113,
            1.452176464983771, 2.0424897951874526, 2.881867574823334,
            4.112977340626528, 6.069328990821877,
        ),
        3.6744852922171093e-09,
    ),
    (30, '1e-8'): (
        (
            1.0176972917534106, 1.0944157443361242, 1.23728018805169,
            1.4549012420097176, 1.7603117897707508, 2.1716978891589127,
            2.7133314192123166, 3.4166855693801184, 4.321607578724339,
            5.47722557505166, 6.9418612063928915, 8.780439227084871,
            11.056518856332353, 13.814076142800344, 17.04243542214017,
            20.619956278654154, 24.246731087838842, 27.41188634690018,
            29.478313682364636,
        ),
        (
            0.0037724241297026825, 0.020003628217365604, 0.049735878842856185,
            0.09394036220020048, 0.15413954957453857, 0.2325687392403101,
            0.33240522837523123, 0.45808451817882795, 0.6157176950342156,
            0.8136222157489724, 1.0629853876552868, 1.3787155307280456,
            1.780625368473616, 2.2952621878892305, 2.9590382540363134,
            3.8241771960968043, 4.9716934023115344, 6.5463696402685745,
            8.895297832039631,
        ),
        4.3433813010550366e-13,
    ),
    (30, '1e-10'): (
        (
            1.012174812776295, 1.064701852197735, 1.1614828845955099,
            1.3065393177283167, 1.5058584012016976, 1.767638224097811,
            2.1025925373130083, 2.524327073445533, 3.049777621279827,
            3.6996801807775554, 4.499006091057173, 5.477225575051662,
            6.668139449651338, 8.108809014322679, 9.836782783988893,
            11.884355365666645, 14.268099723372112, 16.971798635612654,
            19.922191871466502, 22.961421514785393, 25.829050430172803,
            28.17690223612802, 29.63914891115792,
        ),
        (
            0.003128922168687352, 0.016558266746576688, 0.041018217220774304,
            0.07704851215134949, 0.12547044679937025, 0.1874489093047747,
            0.26457545338252253, 0.35898084671879504, 0.47348241887696657,
            0.6117706180496285, 0.7786381562577334, 0.9802554198841992,
            1.2245007174286435, 1.5213679561063336, 1.883501333416521,
            2.326950191344373, 2.8723104617599517, 3.5465671543796167,
            4.386300496240945, 5.443839151548984, 6.800790179473709,
            8.604645271904793, 11.21409361690314,
        ),
        2.601951951194445e-16,
    ),
    (30, '1e-12'): (
        (
            1.0082725742690875, 1.043843202258213, 1.108887039882531,
            1.2052456374454603, 1.3356247679059954, 1.5036766875377912,
            1.7140955527797956, 1.9727355433210205, 2.2867519402304395,
            2.664763009368753, 3.117027046511519, 3.655622873509624,
            4.294611756916923, 5.050141668005974, 5.940427412177007,
            6.985497571854279, 8.206535804717227, 9.624555562831924,
            11.258036791461842, 13.119044296941475, 15.207309515747971,
            17.50194144739958, 19.951097365966195, 22.461398381398894,
            24.89119152804862, 27.05415332762661, 28.73994861977266,
            29.75385899169921,
        ),
        (
            0.002579181868374527, 0.013629865414291049, 0.03367728986695581,
            0.063018940294006, 0.1020968039254402, 0.15152180350510455,
            0.2121034582651542, 0.2848890704006577, 0.37121427841603666,
            0.4727666477465859, 0.5916637501106179, 0.7305468258191101,
            0.892690829957743, 1.0821318981173902, 1.303814748898688,
            1.5637660720796438, 1.869306109799988, 2.229319743381771,
            2.654621418373592, 3.1584687910352702, 3.7573172670377653,
            4.471982103606211, 5.329534309431469, 6.3666276846612755,
            7.63592366590321, 9.220269281173103, 11.271132818004551,
            14.161469247156372,
        ),
        2.0854825534591348e-20,
    ),
    (30, '1e-13'): (
        (
            1.0072220184761491, 1.0382471045079509, 1.0948627975559542,
            1.1784701559527229, 1.2911194600995994, 1.4355671252109468,
            1.6153391977652984, 1.8348097640635541, 2.0992948532521996,
            2.4151611077357518, 2.7899469305633287, 3.2324911921180046,
            3.753060189237125, 4.363456407604643, 5.077081301195065,
            5.908906755725671, 6.87528353617007, 7.9934769194570325,
            9.28076774753508, 10.752892706078315, 12.42153159220315,
            14.290512813635685, 16.350468908318312, 18.571950734249974,
            20.897664395589796, 23.23565009057004, 25.456732907883264,
            27.400693554451344, 28.894855444087835, 29.784892952784862,
        ),
        (
            0.0024098524975558143, 0.012730225943781027, 0.03143279931757319,
            0.05875939818453673, 0.09506669672286903, 0.14084417958848455,
            0.19673490821706247, 0.2635626790333046, 0.3423668355944118,
            0.43444587706284304, 0.5414109144198973, 0.6652498307558231,
            0.808402752811192, 0.9738493135363694, 1.1652084974255859,
            1.3868530400942376, 1.6440428199955643, 1.9430856896639124,
            2.29153988085889, 2.6984799936246078, 3.17486049407669,
            3.734031098142415, 4.392496839064668, 5.171092263109477,
            6.09690215697028, 7.206638912877504, 8.553172629918283,
            10.219951324410495, 12.360113665867122, 15.352150809975399,
        ),
        4.618128119022418e-22,
    ),
    (30, '1e-14'): (
        (
            1.0063596369815153, 1.0336595357192657, 1.083393405585105,
            1.1566464128131961, 1.2550008918286404, 1.380577048293714,
            1.5360763682241318, 1.7248350243712567, 1.9508879067275877,
            2.2190430831701247, 2.5349657431720085, 2.9052694662776353,
            3.3376106673404013, 3.840778879624743, 4.424770537269393,
            5.100826252654509, 5.881400093639294, 6.780012601176274,
            7.8109156866981895, 8.988465998613826, 10.326064534880263,
            11.834479452357778, 13.519340939132197, 15.37761339159762,
            17.39296777727233, 19.530278976092315, 21.730043996514116,
            23.90436548318903, 25.937053595345514, 27.690772202732752,
            29.0230960614364, 29.810416572332215,
        ),
        (
            0.0022613978007830792, 0.011942305131053092, 0.02947070922714655,
            0.0550459881428002, 0.08896029891129631, 0.13161220411188604,
            0.18352158760567375, 0.24534896354441477, 0.3179200717109823,
            0.40225654771673924, 0.49961342410070847, 0.6115241233981114,
            0.7398534462131052, 0.8868588983721666, 1.055260676974057,
            1.2483209567921754, 1.4699340391760223, 1.724730664012139,
            2.0182024542347063, 2.3568561203664165, 2.748411983989795,
            3.202068577950103, 3.7288668680375983, 4.342208652571119,
            5.058623239304832, 5.898954828014518, 6.8903088278974804,
            8.069479130765682, 9.489580345410305, 11.234701049681862,
            13.459666998311707, 16.548391187174282,
        ),
        1.004615960781156e-23,
    ),
    (30, '1e-15'): (
        (
            1.0056430204882583, 1.029851612440736, 1.0738919878086781,
            1.1386179415316735, 1.225270403402751, 1.3355074367615105,
            1.4714346348932255, 1.635642343531401, 1.8312502930150019,
            2.061959643813615, 2.3321120584238404, 2.646754822563098,
            3.011710085642345, 3.4336447822142695, 3.920135462300808,
            4.479718718787819, 5.121912633020711, 5.857186982572002,
            6.696849039691, 7.65279676901583, 8.73707150937546, 9.96111815111896,
            11.334635057337202, 12.863875855208914, 14.54926632051571,
            16.382249938432764, 18.341418048171278, 20.38826549857374,
            22.46337172988523, 24.484391295738238, 26.347731671647363,
            27.93577039457782, 29.13041028202146, 29.83165933517288,
        ),
        (
            0.002130180136847154, 0.01124646124715989, 0.027740580081909667,
            0.051778960583489714, 0.08360402948782053, 0.12354485206593482,
            0.172028089915847, 0.22959204037543499, 0.2969044113622612,
            0.3747843829606139, 0.46422949837853905, 0.5664478858500481,
            0.682896224420103, 0.815323748702242, 0.9658224961533388,
            1.136884034714746, 1.33146320685036, 1.5530501370263161,
            1.8057529875579965, 2.0943957607647645, 2.4246378602003835,
            2.8031253057338374, 3.237688003172999, 3.737604552630217,
            4.313968148162209, 4.980208745312341, 5.752867114371023,
            6.652796096396306, 7.707132734866975, 8.952774543541837,
            10.443110603944373, 12.262899319077171, 14.56865811592645,
            17.749604001522176,
        ),
        2.1509175530931663e-25,
    ),
    (50, '1e-4'): (
        (
            1.062804883627461, 1.3457281079232553, 1.9183818440943294,
            2.903477252360108, 4.5100320270409044, 7.071067811865474,
            11.086395772849023, 17.22073074943405, 26.063632823633746,
            37.15460775888871, 47.0453239068162,
        ),
        (
            0.004262946201840142, 0.022985758843965955, 0.05900445453290327,
            0.11717790566885802, 0.20664659320312415, 0.3437330124622973,
            0.5564299232416366, 0.8912692079699657, 1.4262058431535927,
            2.3025946872268586, 3.8455306462480556,
        ),
        4.52588206646443e-06,
    ),
    (50, '1e-6'): (
        (
            1.0303509308666237, 1.163370724740147, 1.4171367075706125,
            1.8179662670257564, 2.4072514463109433, 3.245542101963318,
            4.418168802142419, 6.042361462856008, 8.274910448069551,
            11.316905767781995, 15.405746845728366, 20.770576366928278,
            27.503260597789527, 35.28241116957209, 42.978561293235316,
            48.52715565360359,
        ),
        (
            0.0029631671581457947, 0.015785015223224053, 0.03958597781400799,
            0.07575799774832742, 0.12661753927996927, 0.195806758301674,
            0.2888864006202681, 0.4141569055145971, 0.5837322671566747,
            0.814941602396868, 1.1323377882064392, 1.5709726522062262,
            2.182367957163804, 3.047062265227311, 4.307649539014678,
            6.298483853638233,
        ),
        1.7649414293035316e-09,
    ),
    (50, '1e-8'): (
        (
            1.0178397251887144, 1.0951887792881285, 1.2392840679965909,
            1.4589205117942983, 1.767446323987716, 2.1835705130740406,
            2.73244260594729, 3.4470538765731575, 4.369971728654443,
            5.5553572105908815, 7.071067811865476, 9.000321330314938,
            11.441721618504724, 14.505140270597346, 18.298646014072773,
            22.89827587459485, 28.289402241755155, 34.271915156300025,
            40.345874921824254, 45.65422961372919, 49.12364762608343,
        ),
        (
            0.0022717222555953312, 0.012046527998774538, 0.029954129861694722,
            0.05658345057394355, 0.09285801671514585, 0.14013407213141515,
            0.2003393817956773, 0.2761636513766723, 0.37130723515108793,
            0.49079144566616867, 0.6413336169472205, 0.8318022888696106,
            1.0738003557354356, 1.3824735377328186, 1.777709025527263,
            2.286019220614023, 2.9437284879486705, 3.802956482710917,
            4.94460842435692, 6.513327211988865, 8.855889084776631,
        ),
        4.927152020375425e-13,
    ),
    (50, '1e-10'): (
        (
            1.0117312588973506, 1.062326728946431, 1.1554757509064701,
            1.294923450208465, 1.4862454698789738, 1.737080637671921,
            2.05742681333891, 2.4600203271267675, 2.960807233180259,
            3.5795109469808644, 4.340292866195795, 5.2724852531835165,
            6.411341095581196, 7.798680378191209, 9.48319390173924,
            11.519959952339413, 13.968388626433022, 16.88728649392485,
            20.32503530505317, 24.302201019173626, 28.78392569444056,
            33.64181826846647, 38.61232105415242, 43.27221922292616,
            47.06649907000627, 49.420238388693456,
        ),
        (
            0.0018421736895708135, 0.009747169902147025, 0.024138376018591496,
            0.04532088286765993, 0.07375763591498248, 0.11010313608686273,
            0.15524813411733945, 0.21037987856567045, 0.27706055416210346,
            0.3573258625886181, 0.45380472426355195, 0.5698603003698506,
            0.7097531987888682, 0.8788314973186232, 1.0837599259394761,
            1.332811166611183, 1.6362546872576829, 2.0068960178337907,
            2.460852382951845, 3.0187201997854043, 3.707442153307914,
            4.563537155531802, 5.639285339249246, 7.01632063440471,
            8.842405936523438, 11.477436768985502,
        ),
        1.1202633898311857e-16,
    ),
    (50, '1e-12'): (
        (
            1.0082980078638684, 1.0439795443085729, 1.1092327510271465,
            1.2059174138360391, 1.3367688483568567, 1.5054845684426752,
            1.7168269055334788, 1.9767528104937764, 2.2925738195275547,
            2.6731485098600523, 3.12910909855639, 3.6731223075937796,
            4.320181518996768, 5.087921492416862, 5.996936787412021,
            7.0710678118654755, 8.337589968424115, 9.827195658290126,
            11.57358777174969, 13.612397250325822, 15.978989042941146,
            18.704535051297114, 21.809548540645824, 25.29400729042617,
            29.12349511697758, 33.21189804802962, 37.40362446466307,
            41.46220912504227, 45.07620240540152, 47.89365871446742,
            49.588514119875725,
        ),
        (
            0.0015493302252966778, 0.008187582927251297, 0.02023042883178492,
            0.03785685596156363, 0.06133279230144472, 0.09102578483992459,
            0.12742280233355352, 0.1711537197879958, 0.22302154597663154,
            0.2840403160254345, 0.3554813779245315, 0.43892848582640664,
            0.5363417719346634, 0.6501305409556353, 0.7832352742241225,
            0.939220587036164, 1.1223832334180184, 1.3378822940245496,
            1.5919020532438792, 1.8918620394873074, 2.2466946743466836,
            2.667221669480971, 3.1666803547672533, 3.761489389111808,
            4.47241922884232, 5.326493341535416, 6.360317660319954,
            7.6265048058252525, 9.20784679848408, 11.25573349126348,
            14.14294471597182,
        ),
        2.2128444486120054e-20,
    ),
    (50, '1e-13'): (
        (
            1.0073356331452927, 1.0388525009650813, 1.0963809556330433,
            1.1813718958609098, 1.2959511872555196, 1.4429814414885405,
            1.6261325942181426, 1.8499706800498585, 2.120066880400804,
            2.443128435099365, 2.827152734898613, 3.2816052842312966,
            3.817620915476055, 4.448225194420723, 5.188568677961228,
            6.056159479795014, 7.0710678118654755, 8.256057352322626,
            9.636568985272982, 11.240438110622978, 13.097162108816931,
            15.236445479978652, 17.685638056549177, 20.4655634479431,
            23.584161642366386, 27.02745537494273, 30.747800134982473,
            34.65048029198584, 38.581700060699596, 42.32367485224721,
            45.604586383143, 48.13002803915918, 49.63588932507093,
        ),
        (
            0.0014567183644344504, 0.007695508685345978, 0.019002621552452907,
            0.03552635932684849, 0.05748560032319615, 0.08518089656317987,
            0.11900735743248263, 0.15947149423126195, 0.20721278527368822,
            0.2630306280791837, 0.3279172530884043, 0.4030969964092176,
            0.49007209185285827, 0.5906749440078772, 0.7071268617365457,
            0.8421036871333765, 0.9988098143733507, 1.1810637360640284,
            1.3934002605192357, 1.641196715542377, 1.9308329854403488,
            2.2698989313212765, 2.6674691148033536, 3.134476209033591,
            3.6842353936947454, 4.333211252142491, 5.102195949908392,
            6.0182305698444996, 7.117978612097989, 8.454244671381149,
            10.11036616356604, 12.239244920158262, 15.218672330703802,
        ),
        7.078914576982055e-22,
    ),
    (50, '1e-14'): (
        (
            1.0061781719758238, 1.03269533058087, 1.0809878701022528,
            1.1520832275096689, 1.2474793631774543, 1.3691838954761024,
            1.5197561121878356, 1.7023593584662586, 1.9208250902335036,
            2.1797294987574047, 2.4844835282387447, 2.841436937135065,
            3.257996669702781, 3.742759066750843, 4.305654148119494,
            4.958098033730121, 5.713146071314363, 6.58563372453993,
            7.592283763624128, 8.751745426403394, 10.08451217782468,
            11.612637308976067, 13.359128682415003, 15.346854238669733,
            17.59673049454108, 20.12490702059317, 22.938626113241774,
            26.030480471244672, 29.371001928198943, 32.90001573214282,
            36.518104080251135, 40.0808233593901, 43.39964232278555,
            46.253988026036225, 48.416990490192326, 49.69298817307416,
        ),
        (
            0.0013368617144881312, 0.007059403925962628, 0.017418732376893273,
            0.03252913209944911, 0.052557803141767334, 0.0777325143500693,
            0.10834984962515441, 0.14478584413411477, 0.18750949179064727,
            0.23709953499615424, 0.29426491992876214, 0.3598692332631772,
            0.43495932153482164, 0.5207981548070348, 0.6189018881752222,
            0.7310810884910098, 0.8594863359511028, 1.0066589592990418,
            1.1755885162320459, 1.369779688921698, 1.5933324099558894,
            1.8510402708195162, 2.1485138367749945, 2.4923379142290933,
            2.8902758983781585, 3.351541342118743, 3.8871690673499617,
            4.510539825881322, 5.23815275280638, 6.0908188211193695,
            7.095615055570456, 8.289324451025802, 9.72509213050666,
            11.487131824308328, 13.730636761536987, 16.84073931216775,
        ),
        3.9419535800293875e-24,
    ),
    (50, '1e-15'): (
        (
            1.0055523928534575, 1.0293706494399757, 1.0726946660831231,
            1.136353768301025, 1.2215535176749384, 1.3299054778392514,
            1.4634576939895945, 1.6247324702560113, 1.8167724255131703,
            2.043195460660578, 2.308259223367376, 2.6169355843942435,
            2.9749954650281003, 3.389104008009087, 3.8669254673339513,
            4.417236161908705, 5.050042182406714, 5.77669595095642,
            6.610001766146055, 7.5642944992966905, 8.655466797022912,
            9.900907397207392, 11.319295180811615, 12.9301690509366,
            14.753161862793425, 16.806748308615564, 19.106316677479004,
            21.66134526565786, 24.47147175230836, 27.521333601194918,
            30.774297255302244, 34.165661368517505, 37.59665693026314,
            40.9314854212595, 44.00038209470239, 46.611586298430886,
            48.57336861819624, 49.723913299151846,
        ),
        (
            0.001267349602562929, 0.00669084003180842, 0.01650260154862732,
            0.030799900664894943, 0.04972429258469687, 0.07346776993596461,
            0.10227902799504544, 0.13647147127680428, 0.17643332854874022,
            0.22264017679381926, 0.27567016291367813, 0.3362221788352656,
            0.4051371794924922, 0.4834227398125483, 0.5722808508253739,
            0.6731389024934822, 0.7876838557216754, 0.9178998330123448,
            1.066109792473398, 1.235022573435244, 1.4277873415667917,
            1.6480582463810969, 1.9000729477052147, 2.188749727227262,
            2.519809490858612, 2.8999315662617655, 3.336956533029749,
            3.8401566048197595, 4.4206065477334935, 5.091710163585206,
            5.869978162841797, 6.776233257630599, 7.83758704261306,
            9.090923584345493, 10.58964409943168, 12.41857471955634,
            14.734439368201585, 17.92714351368418,
        ),
        1.218679726136783e-25,
    ),
    (100, '1e-4'): (
        (
            1.0680637142875662, 1.3760529845124785, 2.005435930660024,
            3.1031365997282436, 4.924546289852149, 7.890456754039224,
            12.673537555200303, 20.30643923605038, 32.22545859204441,
            49.864470099071305, 72.6716202976944, 93.62737321968035,
        ),
        (
            0.002218610073088042, 0.011986472319320377, 0.03088948948802358,
            0.061731797472867354, 0.1098700778882681, 0.18499583685600202,
            0.303836034762821, 0.4941343306221106, 0.8014841229859042,
            1.3028544531529032, 2.1390429444377888, 3.6343806787889235,
        ),
        8.89502726074325e-06,
    ),
    (100, '1e-6'): (
        (
            1.0308855259719265, 1.1663151584990996, 1.424963246896295,
            1.8341972371206696, 2.4372157917510844, 3.297586411469043,
            4.505785776018351, 6.188281808158046, 8.519631478120953,
            11.737596896861962, 16.159574353606434, 22.19368717710487,
            30.3252098723475, 41.0304251016494, 54.51976372888906,
            70.17724858364556, 85.74011858740425, 97.00398102468192,
        ),
        (
            0.0014943451988412894, 0.007961997122300448, 0.01997436885695502,
            0.03824710472970094, 0.06397358817578651, 0.09903395335286336,
            0.14630301694837236, 0.2100730936418559, 0.2965968711359335,
            0.4147717425077412, 0.5770631934841418, 0.8008655834720275,
            1.1106034198285089, 1.5411352452349687, 2.1438089551657367,
            2.999034547943264, 4.24927757671592, 6.228493427344098,
        ),
        2.2079994281953007e-09,
    ),
    (100, '1e-8'): (
        (
            1.0191037637081748, 1.1020257408806857, 1.2568867255132539,
            1.4938266279919652, 1.8283097773334092, 2.2821503512925,
            2.88491829588347, 3.6758254735081173, 4.706188839549579,
            6.042571825163044, 7.770681041684222, 9.999999999999998,
            12.868884910289143, 16.549244741050593, 21.248616111539377,
            27.204773654436448, 34.66302672858756, 43.818322462130865,
            54.69532638273699, 66.9421726230856, 79.5616645240363,
            90.74198205214773, 98.12543487832264,
        ),
        (
            0.0011752355845943432, 0.006234891322517974, 0.01551632665839897,
            0.029347596670790156, 0.048246356014421336, 0.0729783004371918,
            0.10464032018984837, 0.14477444334275347, 0.19551578885092646,
            0.2597751348372941, 0.3414563945452863, 0.4457169250106244,
            0.5792957361695079, 0.7509530641190049, 0.9720794133872845,
            1.2575560850406073, 1.6270084746643425, 2.1067319393457926,
            2.7329002062882166, 3.5575373502499836, 4.661427332876889,
            6.1887878810534325, 8.48448029826797,
        ),
        1.6171804363430458e-12,
    ),
    (100, '1e-10'): (
        (
            1.0121089868400264, 1.0643513850476451, 1.1606062542981437,
            1.304874262691072, 1.5031225292514194, 1.7635457729379203,
            2.096903526400868, 2.5169594207623334, 3.0410393691825455,
            3.690727552462251, 4.492721056337388, 5.479863893118903,
            6.692376386821074, 8.179281800986633, 10.000000000000002,
            12.22601231173346, 14.942375356670683, 18.248628424069178,
            22.25822586045955, 27.09492873113473, 32.88349404923382,
            39.73047764501191, 47.68936612531733, 56.70394357465887,
            66.52817588317414, 76.6357363764442, 86.16186551611618,
            93.95393420333977, 98.80358864534612,
        ),
        (
            0.0009356563534522566, 0.004951334823568857, 0.012264730778273699,
            0.023035950990872665, 0.03750844107032114, 0.05602716314232914,
            0.07906283029104721, 0.1072445879721004, 0.14140250585763675,
            0.18262079488903998, 0.2323020234711542, 0.2922420546897918,
            0.36471565302713366, 0.45257452088801337, 0.5593630007815829,
            0.689460601940652, 0.848263522827457, 1.0424198827945068,
            1.280137814432215, 1.571595018317089, 1.929497001412902,
            2.3698670893186122, 2.913222894656362, 3.5864463719493473,
            4.426008729613835, 5.484136364228368, 6.842352819330896,
            8.648107979172973, 11.260178985751692,
        ),
        2.245186819397674e-16,
    ),
    (100, '1e-12'): (
        (
            1.0083565075073986, 1.0442917494898363, 1.1100178708556072,
            1.2074241013180633, 1.3392907524992925, 1.5093792004060904,
            1.722539461331675, 1.9848474393568645, 2.3037761042231444,
            2.688404989362245, 3.1496730118205756, 3.700680176455597,
            4.357044027606434, 5.137316470884408, 6.063465336183692,
            7.16142200142764, 8.461690235058931, 10.000000000000002,
            11.817969840786017, 13.963707205086482, 16.492219293025496,
            19.465415566034736, 22.951340258761526, 27.02205952198146,
            31.749327509460404, 37.19677667453014, 43.406995938835365,
            50.38170592718313, 58.05382242023714, 66.2524036193791,
            74.66638578171832, 82.8209407869503, 90.08863967471038,
            95.75868051131555, 99.17127450012144,
        ),
        (
            0.0007772733755439384, 0.004107653908899811, 0.010149821253286903,
            0.018994163109080035, 0.03077501329228071, 0.04567809304950399,
            0.0639495489489726, 0.08590787218348285, 0.11195922872770926,
            0.14261665053488676, 0.17852342473068114, 0.2204808337537293,
            0.2694801912161408, 0.3267390015273036, 0.39374121581282734,
            0.472282109122619, 0.5645192516315314, 0.6730321452226874,
            0.8008940235780105, 0.9517599722079061, 1.1299761873937177,
            1.3407163586807291, 1.5901533793037956, 1.8856785225011343,
            2.2361869534024588, 2.652460061146112, 3.1476957845003053,
            3.7382766391976285, 4.444941059500893, 5.2946840685257275,
            6.324084373199372, 7.585723054885842, 9.162343393187106,
            11.205233482323651, 14.08687102663966,
        ),
        2.6477615227480655e-20,
    ),
    (100, '1e-13'): (
        (
            1.0074878363208228, 1.039663160049401, 1.0984121647424656,
            1.1852492473746552, 1.3023954372366366, 1.4528448237492335,
            1.6404415058676902, 1.8699771708834776, 2.14731221719803,
            2.4795232706068293, 2.8750803312161564, 3.344057188600795,
            3.8983790386851043, 4.552111298891644, 5.321793244356073,
            6.226818942258222, 7.2898654974114745, 8.537363961083997,
            9.999999999999998, 11.713217388391968, 13.71767421984789,
            16.059564430459243, 18.79065860103699, 21.967828428173135,
            25.65168728019051, 29.903794809753702, 34.781636851760624,
            40.330333328763786, 46.56984634050437, 53.476588675547646,
            60.95919887561385, 68.83047546808093, 76.78159577414941,
            84.37043956914674, 91.04050666030822, 96.18499899068112,
            99.25678146664607,
        ),
        (
            0.0007357654012831758, 0.003887085608395095, 0.009599357238421466,
            0.017949025629478622, 0.02904903025916696, 0.04305460077813301,
            0.06017003295254006, 0.08065755561933126, 0.10484868311149956,
            0.1331583939772824, 0.16610241720206553, 0.20431779747419224,
            0.24858676486983575, 0.299863805073413, 0.3593058071224909,
            0.4283053658037206, 0.5085277973963377, 0.6019531305566664,
            0.7109250733175863, 0.8382095471709127, 0.9870658023108291,
            1.1613335791328292, 1.3655405687757662, 1.6050358800117828,
            1.8861577276022792, 2.216447727211098, 2.6049311344777335,
            3.062494252437421, 3.602411319705019, 4.24111236897683,
            4.999360575176704, 5.904170232433506, 6.992172611310348,
            8.316118345944863, 9.95923169574905, 12.074137649412021,
            15.037755750309271,
        ),
        1.262973109143162e-21,
    ),
    (100, '1e-14'): (
        (
            1.006418472647552, 1.033972986027224, 1.0841792496302882,
            1.1581481268844325, 1.2575014230309305, 1.3844157810434934,
            1.5416708732169415, 1.7327099743042358, 1.9617146844363855,
            2.2336953632820067, 2.5545990273951062, 2.9314366933882057,
            3.372432356286313, 3.8871959295368406, 4.486922475733185,
            5.184619822317315, 5.995366021159336, 6.936596818510633,
            8.028420953678056, 9.29395708785671, 10.759679548193516,
            12.455749465178087, 14.416291247192762, 16.679548779352558,
            19.287817318744896, 22.28699081404555, 25.725484851471073,
            29.652188520133564, 34.11296591379507, 39.14508653906785,
            44.76886223780681, 50.97581253449744, 57.71306305324103,
            64.86468787681906, 72.23263514420915, 79.52277283231378,
            86.34474095210331, 92.23567047063537, 96.71432556881815,
            99.362246140945,
        ),
        (
            0.0006812034231438515, 0.003597453241940118, 0.008877905392462476,
            0.016583052312156666, 0.026801558638963136, 0.039654400477782153,
            0.05529940276435553, 0.07393710691716204, 0.09581823099989872,
            0.12125294603610982, 0.15062217042116435, 0.18439103681993926,
            0.22312460943137155, 0.267505838695046, 0.3183556699349291,
            0.3766552245853963, 0.4435701029914489, 0.520477143773666,
            0.6089943832714674, 0.7110153955867409, 0.8287495582657894,
            0.9647700495838571, 1.1220716128808121, 1.3041404634089067,
            1.515039323647176, 1.7595116206269379, 2.043110581153636,
            2.3723616754434014, 2.7549712253074037, 3.2001011808809157,
            3.7187422897697395, 4.324239482629396, 5.033063320332121,
            5.8659999068083115, 6.850097405504235, 8.022090624415561,
            9.435025796708779, 11.172895623178993, 13.39035090397863,
            16.470836582073822,
        ),
        1.2876000718278673e-23,
    ),
    (100, '1e-15'): (
        (
            1.0055629030175741, 1.029426606741206, 1.0728347958057647,
            1.1366211251142624, 1.2219978154885813, 1.330585968773453,
            1.464446863165964, 1.6261209411169242, 1.8186756488908897,
            2.045763029433561, 2.3116880587328112, 2.6214888471207227,
            2.9810299567536376, 3.397110194992282, 3.877586307278778,
            4.431513977267982, 5.0693073921260146, 5.802918263597225,
            6.646034483559096, 7.61429734457984, 8.725534184935182, 10.0,
            11.460616379528041, 13.133188195124006, 15.046566527359907,
            17.232708691990105, 19.726560704392604, 22.565651493589506,
            25.789238994445036, 29.436784284304686, 33.54545289739413,
            38.146261850335044, 43.25843169982743, 48.881516852755134,
            54.98506567731552, 61.496040959483366, 68.28516794649114,
            75.15485834574146, 81.83320684580588, 87.98006458831846,
            93.2109961300182, 97.14145655955407, 99.44678716757743,
        ),
        (
            0.0006341785768935204, 0.003348088228055181, 0.008257920012221124,
            0.015412407954866102, 0.024882478850212473, 0.036764332375470554,
            0.05118258006047988, 0.06829425551847414, 0.08829387832368879,
            0.11141971959124222, 0.1379614097633743, 0.1682690099058555,
            0.20276363073146816, 0.24194963101472322, 0.28642837053147485,
            0.3369134540753171, 0.39424741250334705, 0.4594198532383614,
            0.5335872886864677, 0.6180950976920787, 0.7145023425455244,
            0.8246103958675536, 0.9504965017815431, 1.0945535290622026,
            1.2595373366767773, 1.4486234462862646, 1.665475184656022,
            1.9143262140606832, 2.200081542521808, 2.528442915949961,
            2.906067317477028, 3.34077179874022, 3.841805242411877,
            4.420220152718873, 5.089399608621098, 5.865835281974744,
            6.770332385058953, 7.8299860837004305, 9.08166414336817,
            10.578749742809041, 12.406045110913283, 14.72023303336695,
            17.911113691807035,
        ),
        1.2828235039742286e-25,
    ),
}
