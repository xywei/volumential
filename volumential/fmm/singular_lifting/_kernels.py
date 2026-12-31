# SPDX-License-Identifier: MIT
"""Free-space Green's functions and iterated / polyharmonic radial kernels."""

from __future__ import annotations

import math

import numpy as np

from volumential.fmm.singular_lifting._types import _safe_log_s


def laplace_green_2d(r: np.ndarray | float) -> np.ndarray:
    """Evaluate 2D Laplace Green's function :math:`G(r) = (2\\pi)^{-1}\\log r`."""
    return (1.0 / (2.0 * np.pi)) * np.log(np.asarray(r, dtype=np.float64))


def laplace_iterated_kernel_2d(r: np.ndarray | float, order: int = 1) -> np.ndarray:
    """Evaluate 2D polyharmonic iterated kernel :math:`H^{(m)}(r)`."""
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
    """Evaluate 3D Laplace Green's function :math:`G(r) = -\\frac{1}{4\\pi r}`."""
    return -1.0 / (4.0 * np.pi * np.asarray(r, dtype=np.float64))


def laplace_iterated_kernel_3d(r: np.ndarray | float, order: int = 1) -> np.ndarray:
    """Evaluate 3D polyharmonic iterated kernel :math:`H^{(m)}(r)`."""
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}.")
    r_arr = np.asarray(r, dtype=np.float64)
    if order == 0:
        return laplace_green_3d(r_arr)
    return -(r_arr ** (2 * order - 1)) / (4.0 * np.pi * math.factorial(2 * order))


def helmholtz_green_3d(
    r: np.ndarray | float, wavenumber: complex | float
) -> np.ndarray:
    """Evaluate 3D Helmholtz Green's function :math:`G_k(r) = -e^{ikr}/(4\\pi r)`."""
    r_arr = np.asarray(r, dtype=np.float64)
    return -np.exp(1j * complex(wavenumber) * r_arr) / (4.0 * np.pi * r_arr)


def helmholtz_iterated_kernel_3d(
    r: np.ndarray | float, wavenumber: complex | float
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D Helmholtz iterated kernel :math:`H_k(r)` and :math:`H_k'(r)`."""
    k = complex(wavenumber)
    if k == 0.0:
        raise ValueError("wavenumber must be nonzero for Helmholtz kernel.")
    exp_ikr = np.exp(1j * k * np.asarray(r, dtype=np.float64))
    return (1j / (8.0 * np.pi * k)) * exp_ikr, (-1.0 / (8.0 * np.pi)) * exp_ikr


def _polyharmonic_radial_jet_2d(s: np.ndarray) -> dict[str, np.ndarray]:
    """Return radial jet of :math:`f_m(s) = H_{2\\mathrm{D}}^{(m)}(\\sqrt{s})`."""
    ls = _safe_log_s(s)
    c1, c2, c3 = 1.0 / (16.0 * np.pi), 1.0 / (256.0 * np.pi), 1.0 / (9216.0 * np.pi)
    pos = s > 0.0
    return {
        "f1": c1 * s * (ls - 2.0),
        "f1_p": np.where(pos, c1 * (ls - 1.0), 0.0),
        "f2": c2 * (s**2) * (ls - 3.0),
        "f2_p": c2 * s * (2.0 * ls - 5.0),
        "f2_pp": np.where(pos, c2 * (2.0 * ls - 3.0), 0.0),
        "f3_p": c3 * (s**2) * (3.0 * ls - 10.0),
        "f3_pp": c3 * s * (6.0 * ls - 17.0),
        "f3_ppp": np.where(pos, c3 * (6.0 * ls - 11.0), 0.0),
    }


def _polyharmonic_radial_jet_3d(s: np.ndarray) -> dict[str, np.ndarray]:
    """Return radial jet of :math:`f_m(s) = H_{3\\mathrm{D}}^{(m)}(\\sqrt{s})`."""
    r = np.sqrt(s)
    inv_r = np.where(r > 0.0, 1.0 / np.where(r > 0.0, r, 1.0), 0.0)
    return {
        "f1": -r / (8.0 * np.pi),
        "f1_p": -inv_r / (16.0 * np.pi),
        "f2": -(r**3) / (96.0 * np.pi),
        "f2_p": -r / (64.0 * np.pi),
        "f2_pp": -inv_r / (128.0 * np.pi),
        "f3_p": -(r**3) / (1152.0 * np.pi),
        "f3_pp": -r / (768.0 * np.pi),
        "f3_ppp": -inv_r / (1536.0 * np.pi),
    }
