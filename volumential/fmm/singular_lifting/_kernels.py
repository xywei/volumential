# SPDX-License-Identifier: MIT
"""Free-space Green's functions and iterated / polyharmonic radial kernels."""

from __future__ import annotations

import math

import numpy as np

from volumential.fmm.singular_lifting._types import _safe_log_s


# ---------------------------------------------------------------------------
# Free-space Green's functions and polyharmonic / iterated kernels
# ---------------------------------------------------------------------------


def laplace_green_2d(r: np.ndarray | float) -> np.ndarray:
    """Evaluate 2D Laplace Green's function :math:`G(r) = \\frac{1}{2\\pi}\\log r`.

    Satisfies :math:`\\Delta G = \\delta` in :math:`\\mathbb{R}^2`.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    return (1.0 / (2.0 * np.pi)) * np.log(r_arr)


def laplace_iterated_kernel_2d(
    r: np.ndarray | float, order: int = 1
) -> np.ndarray:
    """Evaluate 2D polyharmonic iterated kernel :math:`H^{(m)}(r)`.

    Satisfies :math:`\\Delta H^{(m)} = H^{(m-1)}` with
    :math:`H^{(0)}(r) = G_{2\\mathrm{D}}(r) = \\frac{1}{2\\pi}\\log r`:

    .. math::

        H^{(m)}(r) = \\frac{r^{2m}}{2\\pi\\,4^m (m!)^2}
                     \\left(\\log r - \\mathcal{H}_m\\right),

    where :math:`\\mathcal{H}_m = \\sum_{j=1}^m 1/j` is the *m*-th harmonic
    number.
    """
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}.")
    r_arr = np.asarray(r, dtype=np.float64)
    if order == 0:
        return laplace_green_2d(r_arr)
    harmonic_num = sum(1.0 / j for j in range(1, order + 1))
    denom = 2.0 * np.pi * (4.0**order) * (math.factorial(order) ** 2)
    out = np.zeros_like(r_arr, dtype=np.float64)
    mask = r_arr > 0.0
    rm = r_arr[mask]
    out[mask] = (rm ** (2 * order) / denom) * (np.log(rm) - harmonic_num)
    return out


def laplace_green_3d(r: np.ndarray | float) -> np.ndarray:
    """Evaluate 3D Laplace Green's function :math:`G(r) = -\\frac{1}{4\\pi r}`.

    Satisfies :math:`\\Delta G = \\delta` in :math:`\\mathbb{R}^3`.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    return -1.0 / (4.0 * np.pi * r_arr)


def laplace_iterated_kernel_3d(
    r: np.ndarray | float, order: int = 1
) -> np.ndarray:
    """Evaluate 3D polyharmonic iterated kernel :math:`H^{(m)}(r)`.

    Satisfies :math:`\\Delta H^{(m)} = H^{(m-1)}` with
    :math:`H^{(0)}(r) = G_{3\\mathrm{D}}(r) = -\\frac{1}{4\\pi r}`:

    .. math::

        H^{(m)}(r) = -\\frac{r^{2m - 1}}{4\\pi\\,(2m)!}.
    """
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}.")
    r_arr = np.asarray(r, dtype=np.float64)
    if order == 0:
        return laplace_green_3d(r_arr)
    denom = 4.0 * np.pi * math.factorial(2 * order)
    return -(r_arr ** (2 * order - 1)) / denom


def helmholtz_green_3d(
    r: np.ndarray | float, wavenumber: complex | float
) -> np.ndarray:
    """Evaluate 3D Helmholtz Green's function :math:`G_k(r) = -e^{ikr}/(4\\pi r)`.

    Satisfies :math:`(\\Delta + k^2) G_k = \\delta` in :math:`\\mathbb{R}^3`.
    """
    r_arr = np.asarray(r, dtype=np.float64)
    k = complex(wavenumber)
    return -np.exp(1j * k * r_arr) / (4.0 * np.pi * r_arr)


def helmholtz_iterated_kernel_3d(
    r: np.ndarray | float, wavenumber: complex | float
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D Helmholtz iterated kernel :math:`H_k(r)` and :math:`H_k'(r)`.

    For :math:`k \\neq 0`,

    .. math::

        H_k(r) = \\frac{i e^{ikr}}{8\\pi k}, \\qquad
        H_k'(r) = -\\frac{e^{ikr}}{8\\pi},

    satisfies :math:`(\\Delta + k^2) H_k = G_k = -\\frac{e^{ikr}}{4\\pi r}`
    everywhere in :math:`\\mathbb{R}^3`.

    Returns
    -------
    h_val : numpy.ndarray
        Values of :math:`H_k(r)`.
    dh_dr : numpy.ndarray
        Radial derivative :math:`H_k'(r)`.
    """
    k = complex(wavenumber)
    if k == 0.0:
        raise ValueError("wavenumber must be nonzero for Helmholtz kernel.")
    r_arr = np.asarray(r, dtype=np.float64)
    exp_ikr = np.exp(1j * k * r_arr)
    h_val = (1j / (8.0 * np.pi * k)) * exp_ikr
    dh_dr = (-1.0 / (8.0 * np.pi)) * exp_ikr
    return h_val, dh_dr


def _polyharmonic_radial_jet_2d(
    s: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return radial jet of :math:`f_m(s) = H_{2\\mathrm{D}}^{(m)}(\\sqrt{s})`."""
    log_s = _safe_log_s(s)
    c1 = 1.0 / (16.0 * np.pi)
    c2 = 1.0 / (256.0 * np.pi)
    c3 = 1.0 / (9216.0 * np.pi)

    f1 = c1 * s * (log_s - 2.0)
    f1_p = np.where(s > 0.0, c1 * (log_s - 1.0), 0.0)

    f2 = c2 * (s**2) * (log_s - 3.0)
    f2_p = c2 * s * (2.0 * log_s - 5.0)
    f2_pp = np.where(s > 0.0, c2 * (2.0 * log_s - 3.0), 0.0)

    f3_p = c3 * (s**2) * (3.0 * log_s - 10.0)
    f3_pp = c3 * s * (6.0 * log_s - 17.0)
    f3_ppp = np.where(s > 0.0, c3 * (6.0 * log_s - 11.0), 0.0)

    return {
        "f1": f1,
        "f1_p": f1_p,
        "f2": f2,
        "f2_p": f2_p,
        "f2_pp": f2_pp,
        "f3_p": f3_p,
        "f3_pp": f3_pp,
        "f3_ppp": f3_ppp,
    }


def _polyharmonic_radial_jet_3d(
    s: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return radial jet of :math:`f_m(s) = H_{3\\mathrm{D}}^{(m)}(\\sqrt{s})`."""
    r = np.sqrt(s)
    inv_r = np.zeros_like(r)
    mask = r > 0.0
    inv_r[mask] = 1.0 / r[mask]

    f1 = -r / (8.0 * np.pi)
    f1_p = -inv_r / (16.0 * np.pi)

    f2 = -(r**3) / (96.0 * np.pi)
    f2_p = -r / (64.0 * np.pi)
    f2_pp = -inv_r / (128.0 * np.pi)

    f3_p = -(r**3) / (1152.0 * np.pi)
    f3_pp = -r / (768.0 * np.pi)
    f3_ppp = -inv_r / (1536.0 * np.pi)

    return {
        "f1": f1,
        "f1_p": f1_p,
        "f2": f2,
        "f2_p": f2_p,
        "f2_pp": f2_pp,
        "f3_p": f3_p,
        "f3_pp": f3_pp,
        "f3_ppp": f3_ppp,
    }
