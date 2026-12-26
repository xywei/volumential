# SPDX-License-Identifier: MIT
"""Regression tests for xywei/volumential#438: closed-form shifted-PDE basis.

Verifies that :func:`~volumential.fmm.directional_fmm.build_shifted_pde_basis`
retains the complete exact shifted-PDE polynomial space of Dennis et al.
(*Optics Letters* 36(22), 4452--4454, 2011; arXiv:1108.5906) without silent
mode loss at low frequency and high order (such as ``kH = 4`` with
``p = 12, 14``), and validates the opt-in ``total_degree=True`` basis option.
"""

from __future__ import annotations

import decimal
import math
from decimal import Decimal

import numpy as np
import pytest
from scipy.special import hankel1e

from volumential.fmm.directional_fmm import (
    ParabolicDirectionalFMMConfig,
    ParabolicDirectionalFMMEngine,
    build_shifted_pde_basis,
    compare_envelope_vs_chebyshev,
    direct_reference_potential,
    eval_shifted_pde_basis,
    legendre_diff_matrix_1d,
    shifted_pde_operator_matrix,
)


# ---------------------------------------------------------------------------
# Independent 60-digit Decimal Closed-Form Reference (Dennis et al., 2011)
# ---------------------------------------------------------------------------


def _c_add(
    a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]
) -> tuple[Decimal, Decimal]:
    return (a[0] + b[0], a[1] + b[1])


def _c_sub(
    a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]
) -> tuple[Decimal, Decimal]:
    return (a[0] - b[0], a[1] - b[1])


def _c_mul(
    a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]
) -> tuple[Decimal, Decimal]:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _c_div(
    a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]
) -> tuple[Decimal, Decimal]:
    den = b[0] * b[0] + b[1] * b[1]
    return (
        (a[0] * b[0] + a[1] * b[1]) / den,
        (a[1] * b[0] - a[0] * b[1]) / den,
    )


def _c_pow(a: tuple[Decimal, Decimal], exp: int) -> tuple[Decimal, Decimal]:
    res = (Decimal(1), Decimal(0))
    base = a
    e = exp
    while e > 0:
        if e & 1:
            res = _c_mul(res, base)
        base = _c_mul(base, base)
        e >>= 1
    return res


def _monomial_to_ortho_legendre_decimal(n: int) -> list[list[Decimal]]:
    """Return exact ``T[k][m] = <phi_k, xi^m>`` on ``[-1/2, 1/2]`` in Decimal."""
    zero = Decimal(0)
    two = Decimal(2)
    t_mat = [[zero] * n for _ in range(n)]
    t_mat[0][0] = Decimal(1)
    a_coeff = [
        Decimal(k + 1) / Decimal((2 * k + 1) * (2 * k + 3)).sqrt()
        for k in range(n)
    ]
    for m in range(1, n):
        for k in range(m + 1):
            val = zero
            if k > 0:
                val += (a_coeff[k - 1] / two) * t_mat[k - 1][m - 1]
            if k + 1 < m:
                val += (a_coeff[k] / two) * t_mat[k + 1][m - 1]
            t_mat[k][m] = val
    return t_mat


def _reverse_bessel_axial_legendre_decimal(
    nz: int,
    max_m: int,
    alpha: complex,
) -> list[list[tuple[Decimal, Decimal]]]:
    """Compute exact Dennis et al. reverse-Bessel polynomials ``q_m(z)`` in Legendre.

    Uses the explicit closed-form reverse-Bessel factorial sum:

    .. math::

        q_m(z) = \\frac{1}{m!} \\sum_{j=1}^{m} (-1)^j
        \\frac{(2 m - j - 1)!}{(m - j)! (j - 1)!}
        \\frac{z^j}{(2 \\alpha)^{2 m - j}},

    which satisfies ``(d^2/dz^2 + 2 alpha d/dz) q_m = -q_{m-1}`` and
    ``q_m(0) = 0`` for ``m >= 1``.
    """
    zero = Decimal(0)
    c0 = (zero, zero)
    tz = _monomial_to_ortho_legendre_decimal(nz)
    two_a = (Decimal(str(2.0 * alpha.real)), Decimal(str(2.0 * alpha.imag)))

    q_z: list[list[tuple[Decimal, Decimal]]] = [[c0] * nz for _ in range(max_m + 1)]
    q_z[0][0] = (Decimal(1), zero)
    for m in range(1, max_m + 1):
        coeffs: list[tuple[Decimal, Decimal]] = [c0] * (m + 1)
        m_fac = math.factorial(m)
        for j in range(1, m + 1):
            num = math.factorial(2 * m - j - 1)
            den = m_fac * math.factorial(m - j) * math.factorial(j - 1)
            scalar = Decimal((-1) ** j * num) / Decimal(den)
            denom_pow = _c_pow(two_a, 2 * m - j)
            coeffs[j] = _c_div((scalar, zero), denom_pow)
        for kz in range(min(m + 1, nz)):
            acc = c0
            for j in range(max(1, kz), m + 1):
                tz_val = tz[kz][j]
                if tz_val != zero:
                    acc = _c_add(acc, (coeffs[j][0] * tz_val, coeffs[j][1] * tz_val))
            q_z[m][kz] = acc
    return q_z


def _mgs_decimal_complex(
    cols: list[list[tuple[Decimal, Decimal]]],
) -> np.ndarray:
    """Two-pass Modified Gram-Schmidt in high-precision complex Decimal."""
    zero = Decimal(0)
    c0 = (zero, zero)
    q_cols: list[list[tuple[Decimal, Decimal]]] = []
    for col in cols:
        w = list(col)
        for _ in range(2):
            for q in q_cols:
                dot = c0
                for qi, wi in zip(q, w, strict=True):
                    # conj(qi) * wi
                    dot = _c_add(dot, _c_mul((qi[0], -qi[1]), wi))
                w = [
                    _c_sub(wi, _c_mul(dot, qi))
                    for qi, wi in zip(q, w, strict=True)
                ]
        nrm_sq = zero
        for wi in w:
            nrm_sq += wi[0] * wi[0] + wi[1] * wi[1]
        nrm = nrm_sq.sqrt()
        q_cols.append([(wi[0] / nrm, wi[1] / nrm) for wi in w])
    n_rows = len(cols[0])
    n_cols = len(cols)
    out = np.empty((n_rows, n_cols), dtype=np.complex128)
    for c_idx, q in enumerate(q_cols):
        for r_idx, val in enumerate(q):
            out[r_idx, c_idx] = complex(float(val[0]), float(val[1]))
    return out


def _exact_dennis_basis_2d(
    order: int,
    alpha: complex,
    *,
    total_degree: bool = False,
    dps: int = 64,
) -> np.ndarray:
    """Build independent exact orthonormal 2D reverse-Bessel shifted-PDE basis."""
    with decimal.localcontext() as ctx:
        ctx.prec = dps
        zero = Decimal(0)
        c0 = (zero, zero)
        nx = (order + 1) if total_degree else (2 * order + 1)
        nz = (order // 2 + 1) if total_degree else (order + 1)
        tx = _monomial_to_ortho_legendre_decimal(nx)
        q_z = _reverse_bessel_axial_legendre_decimal(nz, nz - 1, alpha)

        q_full = np.zeros((nx * nz, nx), dtype=np.complex128)
        col_offset = 0
        for par in (0, 1):
            idx = list(range(par, nx, 2))
            m_blk = len(idx)
            if m_blk == 0:
                continue
            cols: list[list[tuple[Decimal, Decimal]]] = []
            for n in idx:
                vec = [c0] * (m_blk * nz)
                for m in range(n // 2 + 1):
                    fac = Decimal(math.factorial(n) // math.factorial(n - 2 * m))
                    deg_x = n - 2 * m
                    for a, kx in enumerate(idx):
                        if kx > deg_x:
                            break
                        tx_val = tx[kx][deg_x]
                        if tx_val == zero:
                            continue
                        coeff_x = fac * tx_val
                        base = a * nz
                        for kz in range(min(m + 1, nz)):
                            qzm = q_z[m][kz]
                            if qzm != c0:
                                vec[base + kz] = _c_add(
                                    vec[base + kz],
                                    (coeff_x * qzm[0], coeff_x * qzm[1]),
                                )
                cols.append(vec)
            q_blk = _mgs_decimal_complex(cols)
            full_idx = (
                np.asarray(idx, dtype=np.int32)[:, None] * nz
                + np.arange(nz, dtype=np.int32)[None, :]
            ).ravel()
            q_full[full_idx, col_offset : col_offset + m_blk] = q_blk
            col_offset += m_blk
        return q_full


def _exact_dennis_basis_3d(
    order: int,
    alpha: complex,
    *,
    total_degree: bool = False,
    dps: int = 64,
) -> np.ndarray:
    """Build independent exact orthonormal 3D reverse-Bessel shifted-PDE basis."""
    with decimal.localcontext() as ctx:
        ctx.prec = dps
        zero = Decimal(0)
        c0 = (zero, zero)
        n1 = order + 1
        max_m = (order // 2) if total_degree else (2 * (order // 2))
        nz = (order // 2 + 1) if total_degree else n1
        t1 = _monomial_to_ortho_legendre_decimal(n1)
        q_z = _reverse_bessel_axial_legendre_decimal(nz, max_m, alpha)

        n_modes = ((order + 1) * (order + 2) // 2) if total_degree else (n1 * n1)
        q_full = np.zeros((n1 * n1 * nz, n_modes), dtype=np.complex128)
        col_offset = 0
        for px in (0, 1):
            ix = list(range(px, n1, 2))
            mx = len(ix)
            for py in (0, 1):
                iy = list(range(py, n1, 2))
                my = len(iy)
                pairs = [
                    (a_deg, b_deg)
                    for a_deg in ix
                    for b_deg in iy
                    if (not total_degree) or (a_deg + b_deg <= order)
                ]
                m_blk = len(pairs)
                if m_blk == 0:
                    continue
                cols: list[list[tuple[Decimal, Decimal]]] = []
                for a_deg, b_deg in pairs:
                    vec = [c0] * (mx * my * nz)
                    m_hi = a_deg // 2 + b_deg // 2
                    for m in range(m_hi + 1):
                        # (d_xx + d_yy)^m (x^a y^b) expanded via binomial theorem
                        j_lo = max(0, m - b_deg // 2)
                        j_hi = min(m, a_deg // 2)
                        for j in range(j_lo, j_hi + 1):
                            dx_deg = a_deg - 2 * j
                            dy_deg = b_deg - 2 * (m - j)
                            binom = math.comb(m, j)
                            fac = Decimal(
                                binom
                                * (math.factorial(a_deg) // math.factorial(dx_deg))
                                * (math.factorial(b_deg) // math.factorial(dy_deg))
                            )
                            for a_idx, kx in enumerate(ix):
                                if kx > dx_deg:
                                    break
                                tx_val = t1[kx][dx_deg]
                                if tx_val == zero:
                                    continue
                                for b_idx, ky in enumerate(iy):
                                    if ky > dy_deg:
                                        break
                                    ty_val = t1[ky][dy_deg]
                                    if ty_val == zero:
                                        continue
                                    coeff_xy = fac * tx_val * ty_val
                                    base = (a_idx * my + b_idx) * nz
                                    for kz in range(min(m + 1, nz)):
                                        qzm = q_z[m][kz]
                                        if qzm != c0:
                                            term = (
                                                coeff_xy * qzm[0],
                                                coeff_xy * qzm[1],
                                            )
                                            vec[base + kz] = _c_add(
                                                vec[base + kz], term
                                            )
                    cols.append(vec)
                q_blk = _mgs_decimal_complex(cols)
                grid = (
                    np.asarray(ix, dtype=np.int32)[:, None, None] * (n1 * nz)
                    + np.asarray(iy, dtype=np.int32)[None, :, None] * nz
                    + np.arange(nz, dtype=np.int32)[None, None, :]
                ).ravel()
                q_full[grid, col_offset : col_offset + m_blk] = q_blk
                col_offset += m_blk
        return q_full


# ---------------------------------------------------------------------------
# 1. Exact Span Equivalence Against Closed-Form Dennis et al. (2011)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "order,alpha,total_degree",
    [
        # Issue #438 failing cases: 2D kH = 4 at p = 12, 14
        (12, 1j * 4.0, False),
        (14, 1j * 4.0, False),
        # Very low frequency exercising dual (-A_z)^j x-integration closed form
        (12, 1j * 0.5, False),
        (12, 1j * 1.0, False),
        # Moderate & high frequency
        (12, 1j * 8.0, False),
        (14, 1j * 16.0, False),
        # Real Yukawa shift (must remain float64 with exact span)
        (12, -4.0, False),
        (12, -0.5, False),
        # 2D total_degree=True
        (6, 1j * 4.0, True),
        (12, 1j * 4.0, True),
    ],
)
def test_2d_exact_span_matches_closed_form_dennis(
    order: int,
    alpha: complex | float,
    total_degree: bool,
) -> None:
    """Verify 2D basis matches exact reverse-Bessel span with zero missing modes."""
    basis = build_shifted_pde_basis(2, order, alpha, total_degree=total_degree)
    expected_modes = (order + 1) if total_degree else (2 * order + 1)
    assert basis.n_modes == expected_modes
    assert basis.total_degree is total_degree
    assert abs(basis.condition_number - 1.0) < 1e-12
    assert basis.residual < 1e-14

    if abs(complex(alpha).imag) == 0.0:
        assert basis.Q_loc.dtype == np.float64
        assert basis.Q_src.dtype == np.float64
    else:
        assert basis.Q_loc.dtype == np.complex128
        assert basis.Q_src.dtype == np.complex128

    # Check exact PDE residual on explicit operator matrix for both +alpha and -alpha
    l_loc = shifted_pde_operator_matrix(2, order, alpha, total_degree=total_degree)
    l_src = shifted_pde_operator_matrix(2, order, -alpha, total_degree=total_degree)
    assert np.linalg.norm(l_loc @ basis.Q_loc) / np.linalg.norm(l_loc) < 1e-14
    assert np.linalg.norm(l_src @ basis.Q_src) / np.linalg.norm(l_src) < 1e-14

    # Independent 64-digit closed-form reverse-Bessel subspace overlap check:
    # before #438 fix, sigma_min dropped to 0.37 (p=12) and 0.23 (p=14) at kH=4!
    q_exact = _exact_dennis_basis_2d(
        order, complex(alpha), total_degree=total_degree, dps=64
    )
    overlap_sv = np.linalg.svd(
        q_exact.conj().T @ basis.Q_loc, compute_uv=False
    )
    assert float(overlap_sv[-1]) > 1.0 - 1e-11, (
        f"Missing mode in 2D (p={order}, alpha={alpha}, td={total_degree}): "
        f"min overlap sv={overlap_sv[-1]:.6e}"
    )


@pytest.mark.parametrize(
    "order,alpha,total_degree",
    [
        (6, 1j * 4.0, False),
        (8, 1j * 4.0, False),
        (6, -4.0, False),
        (6, 1j * 4.0, True),
        (8, 1j * 4.0, True),
        (10, 1j * 4.0, True),
    ],
)
def test_3d_exact_span_matches_closed_form_dennis(
    order: int,
    alpha: complex | float,
    total_degree: bool,
) -> None:
    """Verify 3D basis matches exact 64-digit reverse-Bessel span."""
    basis = build_shifted_pde_basis(3, order, alpha, total_degree=total_degree)
    expected_modes = (
        ((order + 1) * (order + 2) // 2) if total_degree else (order + 1) ** 2
    )
    assert basis.n_modes == expected_modes
    assert abs(basis.condition_number - 1.0) < 1e-12
    assert basis.residual < 1e-14

    q_exact = _exact_dennis_basis_3d(
        order, complex(alpha), total_degree=total_degree, dps=64
    )
    overlap_sv = np.linalg.svd(
        q_exact.conj().T @ basis.Q_loc, compute_uv=False
    )
    assert float(overlap_sv[-1]) > 1.0 - 1e-11, (
        f"Missing mode in 3D (p={order}, alpha={alpha}, td={total_degree}): "
        f"min overlap sv={overlap_sv[-1]:.6e}"
    )


# ---------------------------------------------------------------------------
# 2. High-Order 2D & 3D Regression (kH = 4, 8, 16; p = 12, 14) & Wedge Accuracy
# ---------------------------------------------------------------------------


def test_2d_kh4_wedge_expansion_accuracy_regression() -> None:
    """Verify 2D kH=4 p=12, 14 whole-wedge errors drop from ~1e-3 to < 1e-8."""
    rng = np.random.default_rng(438)
    pts = rng.uniform(-0.5, 0.5, size=(500, 2))
    kh = 4.0
    r_dist = max(3.0, 1.5 * kh)
    angles = np.linspace(-math.pi / 8.0, math.pi / 8.0, 9)

    errs: dict[int, float] = {}
    for order in (12, 14):
        basis = build_shifted_pde_basis(2, order, 1j * kh)
        assert basis.n_modes == 2 * order + 1
        assert basis.residual < 1e-14
        phi = eval_shifted_pde_basis(basis, pts, role="loc")
        worst = 0.0
        for theta in angles:
            src = np.array([r_dist * math.sin(theta), -r_dist * math.cos(theta)])
            diff = pts - src[None, :]
            dist = np.linalg.norm(diff, axis=1)
            excess = dist - diff[:, 1]
            v_true = 0.25j * hankel1e(0, kh * dist) * np.exp(1j * kh * excess)
            coeff, *_ = np.linalg.lstsq(phi, v_true, rcond=None)
            err = float(
                np.linalg.norm(phi @ coeff - v_true) / np.linalg.norm(v_true)
            )
            worst = max(worst, err)
        errs[order] = worst

    # Before #438 fix, errors plateaued at ~4.4e-3 (p=12) and ~1.9e-3 (p=14).
    assert errs[12] < 1e-8, f"2D kH=4 p=12 wedge err={errs[12]:.2e}"
    assert errs[14] < 1e-9, f"2D kH=4 p=14 wedge err={errs[14]:.2e}"
    assert errs[14] < 0.1 * errs[12]


@pytest.mark.parametrize("kh", [4.0, 8.0, 16.0])
@pytest.mark.parametrize("order", [12, 14])
@pytest.mark.parametrize("total_degree", [False, True])
def test_3d_high_order_exactness_and_full_dimension(
    kh: float,
    order: int,
    total_degree: bool,
) -> None:
    """Verify 3D kH=4, 8, 16 at p=12, 14 keep full dimension and <1e-14 residual."""
    alpha = 1j * kh
    basis = build_shifted_pde_basis(3, order, alpha, total_degree=total_degree)
    expected_modes = (
        ((order + 1) * (order + 2) // 2) if total_degree else (order + 1) ** 2
    )
    assert basis.n_modes == expected_modes
    assert basis.Q_loc.shape[1] == expected_modes
    assert basis.Q_src.shape == basis.Q_loc.shape
    assert abs(basis.condition_number - 1.0) < 1e-12
    assert basis.residual < 1e-14

    # Independent matrix-free check of L Q_loc and L_src Q_src
    nx, ny, nz = basis.tensor_shape
    d1 = legendre_diff_matrix_1d(nx)
    d2 = d1 @ d1
    dz = legendre_diff_matrix_1d(nz)
    az_loc = dz @ dz + 2.0 * alpha * dz
    az_src = dz @ dz - 2.0 * alpha * dz
    norm_l = math.sqrt(
        2.0 * nx * nz * float(np.sum(d2 * d2))
        + nx * ny * float(np.sum(np.abs(az_loc) ** 2))
    )
    for q_mat, az in ((basis.Q_loc, az_loc), (basis.Q_src, az_src)):
        q4 = q_mat.reshape(nx, ny, nz, -1)
        lq = (
            np.einsum("ia,ajks->ijks", d2, q4)
            + np.einsum("jb,ibks->ijks", d2, q4)
            + np.einsum("kc,ijcs->ijks", az, q4)
        )
        assert float(np.linalg.norm(lq)) / norm_l < 1e-14

    if total_degree:
        # Verify EVERY coefficient strictly above total degree p is identically 0
        q4 = basis.Q_loc.reshape(nx, ny, nz, -1)
        gx, gy, gz = np.meshgrid(
            np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
        )
        above = (gx + gy + gz) > order
        assert float(np.max(np.abs(q4[above]))) < 1e-14


def test_3d_kh4_p12_p14_wedge_spectral_convergence() -> None:
    """Verify 3D kH=4 p=14 improves cleanly over p=12 without mode-loss plateau."""
    rng = np.random.default_rng(1438)
    pts = rng.uniform(-0.5, 0.5, size=(900, 3))
    kh = 4.0
    r_dist = max(3.0, 1.5 * kh)
    # Off-axis source inside a 3D cone wedge
    src = np.array([0.35 * r_dist, -0.25 * r_dist, -0.90 * r_dist])
    diff = pts - src[None, :]
    dist = np.linalg.norm(diff, axis=1)
    excess = dist - diff[:, 2]
    v_true = np.exp(1j * kh * excess) / (4.0 * math.pi * dist)
    v_norm = float(np.linalg.norm(v_true))

    errs: dict[int, float] = {}
    for order in (12, 14):
        basis = build_shifted_pde_basis(3, order, 1j * kh)
        phi = eval_shifted_pde_basis(basis, pts, role="loc")
        coeff, *_ = np.linalg.lstsq(phi, v_true, rcond=None)
        errs[order] = float(np.linalg.norm(phi @ coeff - v_true) / v_norm)

    assert errs[12] < 1e-7, f"3D kH=4 p=12 err={errs[12]:.2e}"
    assert errs[14] < 1e-8, f"3D kH=4 p=14 err={errs[14]:.2e}"
    assert errs[14] < 0.25 * errs[12], (
        f"3D kH=4 p=14 failed to converge cleanly over p=12: "
        f"p12={errs[12]:.2e}, p14={errs[14]:.2e}"
    )


# ---------------------------------------------------------------------------
# 3. 3D total_degree=True Option & End-to-End Integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kh", [16.0, 32.0, 64.0])
def test_3d_total_degree_fewer_modes_better_accuracy_in_cone(kh: float) -> None:
    """Verify 3D total_degree=True beats tensor basis with fewer DOF in cones."""
    # p=8 total-degree (45 modes) vs p=6 tensor (49 modes)
    res_ten = compare_envelope_vs_chebyshev(
        3, 6, wavenumber=kh, c_par=1.5, n_pts=600, seed=42, total_degree=False
    )
    res_tot = compare_envelope_vs_chebyshev(
        3, 8, wavenumber=kh, c_par=1.5, n_pts=600, seed=42, total_degree=True
    )
    assert res_tot["pde_modes"] == 45
    assert res_ten["pde_modes"] == 49
    assert int(res_tot["pde_modes"]) < int(res_ten["pde_modes"])
    assert float(res_tot["err_shifted_pde"]) < float(res_ten["err_shifted_pde"])


def test_3d_engine_with_total_degree_option() -> None:
    """Verify ParabolicDirectionalFMMEngine works with total_degree=True."""
    rng = np.random.default_rng(4380)
    k_val = 2.0 * math.pi * 6.0
    cfg = ParabolicDirectionalFMMConfig(
        dim=3,
        kernel_type="helmholtz",
        wavenumber=k_val,
        n_levels=3,
        domain_size=1.0,
        order=8,
        order_iso=10,
        kh_switch=math.pi,
        c_par=0.65,
        cone_refinement_shift=1,
        total_degree=True,
        backend="numpy",
    )
    eng = ParabolicDirectionalFMMEngine(cfg)
    diag = eng.diagnostics()
    dir_levels = [lv for lv in diag["levels"] if lv["regime"] == "directional"]
    assert dir_levels
    for lv in dir_levels:
        assert lv["n_modes"] == 45  # (8 + 1) * (8 + 2) // 2

    src = rng.uniform(-0.46, 0.46, size=(120, 3))
    tgt = rng.uniform(-0.46, 0.46, size=(60, 3))
    q = rng.normal(size=120) + 1j * rng.normal(size=120)
    u_fmm = eng.evaluate(src, q, targets=tgt)
    u_ref = direct_reference_potential(
        src, q, targets=tgt, kernel_type="helmholtz", wavenumber=k_val
    )
    rel_l2 = float(np.linalg.norm(u_fmm - u_ref) / np.linalg.norm(u_ref))
    assert rel_l2 < 3e-3, f"3D total_degree=True FMM rel_L2={rel_l2:.2e}"


# ---------------------------------------------------------------------------
# 4. Edge Cases & Rank-Loss Refusal Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim,expected_modes", [(2, 2), (3, 3)])
def test_order_one_total_degree_edge_case(dim: int, expected_modes: int) -> None:
    """Verify order=1 with total_degree=True has nz=1 and exact zero residual."""
    basis = build_shifted_pde_basis(dim, 1, 1j * 4.0, total_degree=True)
    assert basis.n_modes == expected_modes
    assert basis.tensor_shape[-1] == 1
    assert basis.residual == 0.0
    assert abs(basis.condition_number - 1.0) < 1e-12
    l_mat = shifted_pde_operator_matrix(dim, 1, 1j * 4.0, total_degree=True)
    assert float(np.linalg.norm(l_mat @ basis.Q_loc)) == 0.0


def test_extreme_degenerate_3d_refuses_silent_rank_loss() -> None:
    """Verify extreme unphysical 3D (|alpha| -> 0, high p) raises ValueError."""
    with pytest.raises(ValueError, match="106-bit conditioning"):
        build_shifted_pde_basis(3, 14, 1e-6j)
    # Tiny shift whose squared magnitude would underflow float64 must still
    # raise ValueError rather than ZeroDivisionError.
    with pytest.raises(ValueError, match="106-bit conditioning"):
        build_shifted_pde_basis(3, 2, 1e-200j)


def test_config_preserves_positional_backend_slot() -> None:
    """Verify 13th positional arg of ParabolicDirectionalFMMConfig is backend."""
    cfg = ParabolicDirectionalFMMConfig(
        2,
        "helmholtz",
        8.0,
        3,
        1.0,
        None,
        6,
        None,
        math.pi,
        1.0 / math.pi,
        0,
        None,
        "numpy",
    )
    assert cfg.backend == "numpy"
    assert cfg.total_degree is False
