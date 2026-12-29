# SPDX-License-Identifier: MIT
"""Real spherical/solid harmonics, Wigner axis rotations, and octant M2M."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.special import roots_legendre, spherical_in

from volumential.fmm.pde_recurrence import (
    KernelBackend,
    ScatteredBoxChunks,
    eval_laplace_3d,
    l2p_laplace_3d,
    l2p_yukawa_3d,
    p2m_laplace_3d,
    p2m_yukawa_3d,
    reduced_spherical_bessel_i,
)


def _sh_mode_parities(order: int) -> np.ndarray:
    """Return 3-bit ``(x, y, z)`` octant parity codes ``0..7`` for real harmonics."""
    p = int(order)
    n_sh = (p + 1) ** 2
    pars = np.empty(n_sh, dtype=np.int32)
    for n in range(p + 1):
        base = n * n
        pars[base] = (n & 1) << 2  # m = 0: x even, y even, z parity = n%2
        for k in range(1, n + 1):
            pz = (n - k) & 1
            px_cos = k & 1
            px_sin = (k - 1) & 1
            # cos(k phi): y even (bit 1 = 0); sin(k phi): y odd (bit 1 = 1)
            pars[base + 2 * k - 1] = px_cos | (pz << 2)
            pars[base + 2 * k] = px_sin | (1 << 1) | (pz << 2)
    return pars


def _walsh_hadamard_8() -> np.ndarray:
    """Return the exact ``8 x 8`` 3D Walsh--Hadamard octant sign matrix."""
    wh = np.empty((8, 8), dtype=np.float64)
    for k in range(8):
        for c in range(8):
            wh[k, c] = -1.0 if ((k & c).bit_count() & 1) else 1.0
    return wh


def eval_real_spherical_harmonics(
    order: int, x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Schmidt-normalized real spherical harmonics :math:`S_n^m` and radii.

    Backed by Wave-14d's trig-free Cartesian 3-term solid-harmonic recurrence
    (:func:`~volumential.fmm.pde_recurrence.recurrences.eval_laplace_3d` with
    ``normalization="schmidt"``), avoiding ``lpmv``/``math.factorial(2*p)``
    overflow past :math:`p = 85`.

    Basis ordering for degree ``n in 0..order`` (total ``(order + 1)**2``):
    ``idx(n, 0) = n**2``; for ``k in 1..n``: ``idx(n, +k) = n**2 + 2*k - 1``
    (:math:`\\cos(k\\phi)`) and ``idx(n, -k) = n**2 + 2*k`` (:math:`\\sin(k\\phi)`).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(S, r)`` where ``S`` has shape ``(*x.shape, (order + 1)**2)`` and
        ``r`` has shape ``x.shape``.
    """
    p = int(order)
    xa, ya, za = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    orig_shape = xa.shape
    r = np.sqrt(xa * xa + ya * ya + za * za)
    n_modes = (p + 1) ** 2
    if xa.size == 0:
        return np.empty((*orig_shape, n_modes), dtype=np.float64), r
    safe_r = np.where(r > 0.0, r, 1.0)
    ux = np.where(r > 0.0, xa / safe_r, 0.0)
    uy = np.where(r > 0.0, ya / safe_r, 0.0)
    uz = np.where(r > 0.0, za / safe_r, 1.0)
    unit_pts = np.column_stack((ux.ravel(), uy.ravel(), uz.ravel()))
    s_flat = eval_laplace_3d(unit_pts, p, radius=1.0, normalization="schmidt")
    assert isinstance(s_flat, np.ndarray)
    return np.ascontiguousarray(
        s_flat.reshape((*orig_shape, n_modes)), dtype=np.float64
    ), r


def _scaled_spherical_in_ratio(n: int, gr: np.ndarray) -> np.ndarray:
    """Compute :math:`(2n+1)!!\\, i_n(x) / x^n` stably for all :math:`x \\ge 0`.

    Avoids ``gamma**n`` underflow for small positive screening parameters by
    using the exact ascending power series for ``x <= 1e-2`` and ``scipy``
    ``spherical_in`` for ``x > 1e-2``.
    """
    x = np.asarray(gr, dtype=np.float64)
    out = np.empty_like(x)
    small = x <= 1.0e-2
    if np.any(small):
        xs = x[small]
        x2 = xs * xs
        a1 = 1.0 / float(2 * (2 * n + 3))
        a2 = a1 / float(4 * (2 * n + 5))
        a3 = a2 / float(6 * (2 * n + 7))
        out[small] = 1.0 + x2 * (a1 + x2 * (a2 + x2 * a3))
    large = ~small
    if np.any(large):
        xl = x[large]
        df = 1.0
        for j in range(1, n + 1):
            df *= float(2 * j + 1)
        out[large] = df * spherical_in(n, xl) / np.power(xl, n)
    return out


def _scaled_spherical_kn_ratio(n: int, gr: np.ndarray) -> np.ndarray:
    """Compute :math:`\\frac{2}{\\pi} \\frac{x^{n+1}}{(2n-1)!!} k_n(x)` stably.

    Uses the exact finite polynomial representation
    :math:`e^{-x} \\sum_{k=0}^n c_{n,k} x^k` with :math:`c_{n,0} = 1` and
    :math:`c_{n,k} = c_{n,k-1} \\frac{2(n-k+1)}{k(2n-k+1)}`, which is exact and
    free of overflow or underflow for every :math:`x \\ge 0`.
    """
    x = np.asarray(gr, dtype=np.float64)
    poly = np.ones_like(x)
    term = np.ones_like(x)
    for k in range(1, n + 1):
        term = term * x * (float(2 * (n - k + 1)) / float(k * (2 * n - k + 1)))
        poly = poly + term
    return np.exp(-x) * poly


def eval_regular_solid_harmonics(
    order: int,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    kappa_b: float = 0.0,
) -> np.ndarray:
    """Evaluate normalized regular solid harmonics :math:`R_{n,m}` (Laplace &
    Yukawa).

    Uses Wave-14d's trig-free Cartesian 3-term solid-harmonic recurrence
    (:func:`~volumential.fmm.pde_recurrence.recurrences.eval_laplace_3d` with
    ``normalization="schmidt"``) and Miller downward spherical Bessel ratios
    (:func:`~volumential.fmm.pde_recurrence.recurrences.reduced_spherical_bessel_i`)
    for overflow-free high-order evaluation past :math:`p = 85`.

    For Laplace (``kappa_b == 0``), :math:`R_{n,m}(\\mathbf{x}) = r^n S_n^m`.
    For Yukawa (``kappa_b > 0``),
    :math:`R_{n,m}(\\mathbf{x}) = \\frac{(2n+1)!!}{\\gamma^n} i_n(\\gamma r) S_n^m`,
    which reduces smoothly to :math:`r^n S_n^m` as :math:`\\gamma \\to 0`.
    """
    p = int(order)
    gamma = float(kappa_b)
    xa, ya, za = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
        np.asarray(z, dtype=np.float64),
    )
    orig_shape = xa.shape
    n_modes = (p + 1) ** 2
    if xa.size == 0:
        return np.empty((*orig_shape, n_modes), dtype=np.float64)
    pts = np.column_stack((xa.ravel(), ya.ravel(), za.ravel()))
    vals = eval_laplace_3d(pts, p, radius=1.0, normalization="schmidt")
    assert isinstance(vals, np.ndarray)
    if gamma == 0.0:
        return np.ascontiguousarray(
            vals.reshape((*orig_shape, n_modes)), dtype=np.float64
        )

    out = np.array(vals, dtype=np.float64, copy=True)
    r = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2 + pts[:, 2] ** 2)
    fn = reduced_spherical_bessel_i(p, abs(gamma) * r)
    for n in range(p + 1):
        out[:, n * n : (n + 1) ** 2] *= fn[:, n : n + 1]
    return np.ascontiguousarray(
        out.reshape((*orig_shape, n_modes)), dtype=np.float64
    )


def p2m_particles_exp(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    box_extents: np.ndarray | float,
    sources: np.ndarray,
    charges: np.ndarray,
    order: int,
    *,
    kappa: float = 0.0,
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Form Schmidt-normalized 3D :mod:`~volumential.fmm.exp_m2l` multipoles
    from scattered particles in :math:`O(p^2)` per particle via Wave-14d's
    AVX-512 solid-harmonic recurrence.

    Evaluates
    :math:`M_{b, n, m} = \\sum_{i \\in b} q_i R_{n,m}((\\mathbf{x}_i
    - \\mathbf{c}_b) / b_b; \\kappa b_b)`
    matching :func:`eval_regular_solid_harmonics` exactly.
    """
    p = int(order)
    kap = float(kappa)
    starts = np.asarray(box_starts, dtype=np.int64)
    radii = np.broadcast_to(
        np.asarray(box_extents, dtype=np.float64), (int(starts.shape[0]),)
    )
    if kap == 0.0:
        return p2m_laplace_3d(
            box_starts,
            box_ends,
            centers,
            radii,
            sources,
            charges,
            p,
            normalization="schmidt",
            backend=backend,
            chunks=chunks,
        )
    if kap < 0.0:
        raise ValueError(f"kappa must be >= 0, got {kappa!r}")
    return p2m_yukawa_3d(
        box_starts,
        box_ends,
        centers,
        radii,
        sources,
        charges,
        p,
        kap,
        normalization="schmidt",
        backend=backend,
        chunks=chunks,
    )


def l2p_particles_exp(
    box_starts: np.ndarray,
    box_ends: np.ndarray,
    centers: np.ndarray,
    box_extents: np.ndarray | float,
    targets: np.ndarray,
    locals_arr: np.ndarray,
    order: int,
    *,
    kappa: float = 0.0,
    backend: KernelBackend = "auto",
    chunks: ScatteredBoxChunks | None = None,
) -> np.ndarray:
    """Evaluate Schmidt-normalized 3D :mod:`~volumential.fmm.exp_m2l` local
    expansions at scattered targets in :math:`O(p^2)` per target via Wave-14d's
    AVX-512 solid-harmonic recurrence.

    Evaluates
    :math:`u(\\mathbf{x}_i) = \\sum_{n,m} L_{b, n, m} R_{n,m}((\\mathbf{x}_i
    - \\mathbf{c}_b) / b_b; \\kappa b_b)`
    matching :func:`eval_regular_solid_harmonics` exactly.
    """
    p = int(order)
    kap = float(kappa)
    starts = np.asarray(box_starts, dtype=np.int64)
    radii = np.broadcast_to(
        np.asarray(box_extents, dtype=np.float64), (int(starts.shape[0]),)
    )
    if kap == 0.0:
        return l2p_laplace_3d(
            box_starts,
            box_ends,
            centers,
            radii,
            targets,
            locals_arr,
            p,
            normalization="schmidt",
            backend=backend,
            chunks=chunks,
        )
    if kap < 0.0:
        raise ValueError(f"kappa must be >= 0, got {kappa!r}")
    return l2p_yukawa_3d(
        box_starts,
        box_ends,
        centers,
        radii,
        targets,
        locals_arr,
        p,
        kap,
        normalization="schmidt",
        backend=backend,
        chunks=chunks,
    )


def eval_singular_solid_harmonics(
    order: int,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    kappa_b: float = 0.0,
) -> np.ndarray:
    """Evaluate normalized singular solid harmonics :math:`K_{n,m}` (Laplace &
    Yukawa).

    Satisfies the exact addition theorem
    :math:`\\frac{e^{-\\gamma |\\mathbf{x}_t - \\mathbf{x}_s|}}{|\\mathbf{x}_t -
    \\mathbf{x}_s|} = \\sum_{n,m} R_{n,m}(\\mathbf{x}_s) K_{n,m}(\\mathbf{x}_t)`
    for :math:`|\\mathbf{x}_s| < |\\mathbf{x}_t|`.
    """
    p = int(order)
    gamma = float(kappa_b)
    s_vals, r = eval_real_spherical_harmonics(p, x, y, z)
    out = np.empty_like(s_vals)
    inv_r = 1.0 / r
    if gamma == 0.0:
        rp = inv_r.copy()
        for n in range(p + 1):
            out[..., n * n : (n + 1) ** 2] = (
                s_vals[..., n * n : (n + 1) ** 2] * rp[..., None]
            )
            rp = rp * inv_r
        return out

    gr = gamma * r
    rp = inv_r.copy()
    for n in range(p + 1):
        hat_kn = rp * _scaled_spherical_kn_ratio(n, gr)
        out[..., n * n : (n + 1) ** 2] = (
            s_vals[..., n * n : (n + 1) ** 2] * hat_kn[..., None]
        )
        rp = rp * inv_r
    return out


@lru_cache(maxsize=32)
def build_wigner_axis_rotations(
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact block-diagonal Wigner axis-rotation matrices for ``z -> y`` and
    ``z -> x``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(w_z2y, w_z2x, w_y2z, w_x2z)`` of shape ``((order+1)**2, (order+1)**2)``
        where ``w_y2z = w_z2y.T`` and ``w_x2z = w_z2x.T`` (exact orthogonal
        matrices with block-diagonal degree structure).
    """
    p = int(order)
    n_sh = (p + 1) ** 2
    # Exact spherical quadrature on S^2 for polynomials up to degree 2*p+2
    n_th = p + 2
    n_ph = 2 * p + 3
    u_gl, w_gl = roots_legendre(n_th)
    ph = 2.0 * math.pi * np.arange(n_ph, dtype=np.float64) / n_ph
    sin_th = np.sqrt(np.maximum(1.0 - u_gl * u_gl, 0.0))
    uu = np.repeat(u_gl, n_ph)
    ss = np.repeat(sin_th, n_ph)
    pp = np.tile(ph, n_th)
    ww = np.repeat(w_gl, n_ph) * (2.0 * math.pi / n_ph)
    pts = np.vstack([ss * np.cos(pp), ss * np.sin(pp), uu])
    s_orig, _ = eval_real_spherical_harmonics(p, pts[0], pts[1], pts[2])

    # Cyclic right-handed coordinate maps:
    # z -> y: (u, v, d) = (z, x, y)
    # z -> x: (u, v, d) = (y, z, x)
    rot_y_pts = np.vstack([pts[2], pts[0], pts[1]])
    rot_x_pts = np.vstack([pts[1], pts[2], pts[0]])
    s_y, _ = eval_real_spherical_harmonics(
        p, rot_y_pts[0], rot_y_pts[1], rot_y_pts[2]
    )
    s_x, _ = eval_real_spherical_harmonics(
        p, rot_x_pts[0], rot_x_pts[1], rot_x_pts[2]
    )

    w_z2y = np.zeros((n_sh, n_sh), dtype=np.float64)
    w_z2x = np.zeros((n_sh, n_sh), dtype=np.float64)
    for n in range(p + 1):
        sl = slice(n * n, (n + 1) ** 2)
        norm_n = (2 * n + 1) / (4.0 * math.pi)
        w_z2y[sl, sl] = norm_n * ((s_y[:, sl].T * ww[None, :]) @ s_orig[:, sl])
        w_z2x[sl, sl] = norm_n * ((s_x[:, sl].T * ww[None, :]) @ s_orig[:, sl])

    w_y2z = np.ascontiguousarray(w_z2y.T)
    w_x2z = np.ascontiguousarray(w_z2x.T)
    return w_z2y, w_z2x, w_y2z, w_x2z


def _pack_wigner_block_diag(
    order: int, w_mat: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pack block-diagonal Wigner rotation into coalesced ``(2*p+1, n_sh)``
    arrays."""
    p = int(order)
    n_sh = (p + 1) ** 2
    n_bw = 2 * p + 1
    w_val = np.zeros((n_bw, n_sh), dtype=np.float64)
    w_col = np.zeros((n_bw, n_sh), dtype=np.int32)
    for n in range(p + 1):
        s0 = n * n
        width = 2 * n + 1
        for r in range(s0, s0 + width):
            for k in range(width):
                w_val[k, r] = w_mat[r, s0 + k]
                w_col[k, r] = s0 + k
            for k in range(width, n_bw):
                w_col[k, r] = s0
    return np.ascontiguousarray(w_val), np.ascontiguousarray(w_col)
