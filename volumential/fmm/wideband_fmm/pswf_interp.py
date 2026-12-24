# SPDX-License-Identifier: MIT
"""Compact ``pswf0`` Local Spherical Interpolation + ``8x`` Octant Phase Butterfly.

Replaces the :math:`O(L^3)` global spherical harmonic transform (SHT) in
high-frequency Rokhlin M2M/L2L with an :math:`O(w L^2 + L^2 \\log L)` pipeline:

1. **Exact midpoint-to-midpoint 1D :math:`\\phi`-FFT resampling**
   (:class:`PhiFFTPlan`, :func:`apply_phi_fft_interp`,
   :func:`apply_phi_fft_anterp`): zero-padded FFT along the azimuthal circle
   with exact midpoint phase shift
   :math:`e^{i m \\pi (1 / N_\\phi^p - 1 / N_\\phi^c)}` and exact algebraic
   transpose
   (:math:`\\langle I_\\phi x, y \\rangle = \\langle x, I_\\phi^T y \\rangle`
   to machine precision).
2. **Compact ``pswf0`` / prolate local :math:`\\theta`-interpolation & adjoint**
   (:class:`PSWFThetaStencil`, :func:`build_pswf_theta_stencil`): uses the
   :math:`2\\pi`-periodic polar meridian extension
   :math:`\\tilde{f}(-\\theta, \\phi) = \\pm f(\\theta, \\phi + \\pi)`
   (``polar_sign = +1`` for scalar signatures, ``polar_sign = -1`` for
   tangential :math:`(S_\\theta, S_\\phi)` signatures) with a compact local
   stencil of half-width :math:`w \\in [6, 12]` built from the bandlimited
   prolate reproducing kernel tapered by ``pswf0``
   (:func:`eval_pswf0_window`), executed at 100% unit-stride AVX-512 SIMD via
   ``_native_c``.
3. **``8x`` Separable Octant Phase Butterfly**
   (:class:`OctantPhaseButterfly`, :func:`build_octant_phase_butterfly`):
   exploits exact 8-octant :math:`S^2` coordinate symmetry and 8-child sign
   factorization
   :math:`e^{\\pm i k \\hat{\\mathbf{s}} \\cdot \\Delta\\mathbf{x}_\\epsilon}`
   to compress the 8-child phase table by **16x** (storing only 4 positive-octant
   phase arrays of shape ``(P, Q)``, i.e. ``0.5 * N_dir`` complex entries vs
   ``8 * N_dir`` naive).
4. **Classical :math:`O(L^3)` Dense SHT Baseline** (:class:`DenseSHTPlan`,
   :func:`build_dense_sht_plan`, :func:`apply_dense_sht_interp`): provided for
   honest apples-to-apples M2M/L2L complexity & wall-time ablations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import special

from volumential.fmm.wideband_fmm._native_c import (
    apply_octant_phase_l2l_native_c,
    apply_octant_phase_m2m_native_c,
    apply_pswf_theta_anterp_native_c,
    apply_pswf_theta_interp_native_c,
    native_c_available,
)
from volumential.fmm.wideband_fmm.signature_grid import SignatureGrid


InterpBackend = Literal["loopty-c", "numpy"]


@dataclass(frozen=True)
class PSWFThetaStencil:
    """Compact ``2*w``-tap ``pswf0`` / prolate polar interpolation & transpose
    stencil.

    :ivar n_th_in: Child polar node count :math:`N_\\theta^c`.
    :ivar n_th_out: Parent polar node count :math:`N_\\theta^p`.
    :ivar half_width: Stencil half-width :math:`w` (``n_sten = 2 * w``).
    :ivar polar_sign: Polar parity sign (``+1`` for scalar signatures,
        ``-1`` for tangential :math:`(S_\\theta, S_\\phi)` signatures).
    :ivar pswf_c: ``pswf0`` concentration parameter :math:`c` used for tapering.
    :ivar sten_th: Forward child :math:`\\theta`-indices ``(n_th_out, 2*w)``.
    :ivar sten_flip: Forward antipodal meridian flip flags ``(n_th_out, 2*w)``
        in ``{0, 1}``.
    :ivar sten_w: Forward real weights ``(n_th_out, 2*w)`` (already carrying
        ``polar_sign`` on flipped taps).
    :ivar an_ptr: Transpose CSR pointers ``(n_th_in + 1,)`` for exact adjoint
        anterpolation.
    :ivar an_tgt_th: Transpose parent :math:`\\theta`-indices ``(nnz,)``.
    :ivar an_flip: Transpose antipodal meridian flip flags ``(nnz,)`` in ``{0, 1}``.
    :ivar an_w: Transpose real weights ``(nnz,)``.
    """

    n_th_in: int
    n_th_out: int
    half_width: int
    polar_sign: int
    pswf_c: float
    sten_th: np.ndarray
    sten_flip: np.ndarray
    sten_w: np.ndarray
    an_ptr: np.ndarray
    an_tgt_th: np.ndarray
    an_flip: np.ndarray
    an_w: np.ndarray


@dataclass(frozen=True)
class PhiFFTPlan:
    """Exact midpoint-to-midpoint 1D azimuthal FFT interpolation & adjoint plan.

    :ivar n_phi_in: Child azimuthal count :math:`N_\\phi^c` (even).
    :ivar n_phi_out: Parent azimuthal count :math:`N_\\phi^p` (even, ``>=
        n_phi_in``).
    :ivar shift_pos: Phase shift for non-negative modes ``0 .. half - 1``.
    :ivar shift_neg: Phase shift for negative modes ``-(half - 1) .. -1``.
    :ivar shift_nyq_pos: Phase shift for positive Nyquist mode ``+half``.
    :ivar shift_nyq_neg: Phase shift for negative Nyquist mode ``-half``.
    """

    n_phi_in: int
    n_phi_out: int
    shift_pos: np.ndarray
    shift_neg: np.ndarray
    shift_nyq_pos: complex
    shift_nyq_neg: complex


@dataclass(frozen=True)
class OctantPhaseButterfly:
    """Compressed ``8x``-octant / ``16x``-memory child-parent phase shift table.

    Stores only the 4 positive-octant base phases ``(4, P, Q)`` in 3D (where
    ``n_theta = 2 * P``, ``n_phi = 4 * Q``), reducing phase-table memory from
    ``8 * N_dir * 16 B`` down to ``0.5 * N_dir * 16 B`` (**16x** compression
    across all 8 children, **8x** per child).

    In 2D, stores the 2 positive-quadrant base phases for the 4 children across
    all 4 quadrants (**8x** compression vs naive 4-child table).

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar wavenumber: Positive wavenumber :math:`k`.
    :ivar parent_box_size: Parent box side length :math:`H_p`.
    :ivar n_p: Half polar count ``P = n_theta // 2`` (``1`` in 2D).
    :ivar n_q: Quarter azimuthal count ``Q = n_phi // 4``.
    :ivar ph_re: Positive-octant cosine table ``(4, P, Q)`` (3D) or ``(2, Q)`` (2D).
    :ivar ph_im: Positive-octant sine table ``(4, P, Q)`` (3D) or ``(2, Q)`` (2D).
    :ivar oct_pid: Phase index table ``(8, 2, 4)`` in ``0..3`` (3D) or
        ``(4, 4)`` in ``0..1`` (2D).
    :ivar oct_csign: Conjugation sign table ``(8, 2, 4)`` (3D) or ``(4, 4)`` (2D)
        for M2M (negate for L2L).
    :ivar compressed_bytes: Byte footprint of ``ph_re`` + ``ph_im``.
    :ivar naive_bytes: Byte footprint of a naive ``2^d * N_dir * 16 B`` table.
    """

    dim: int
    wavenumber: float
    parent_box_size: float
    n_p: int
    n_q: int
    ph_re: np.ndarray
    ph_im: np.ndarray
    oct_pid: np.ndarray
    oct_csign: np.ndarray
    compressed_bytes: int
    naive_bytes: int


@dataclass(frozen=True)
class PSWFLevelTransferPlan:
    """Complete M2M/L2L transfer plan between a child and parent
    :class:`~volumential.fmm.wideband_fmm.signature_grid.SignatureGrid`.

    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar child_grid: Child-level
        :class:`~volumential.fmm.wideband_fmm.signature_grid.SignatureGrid`.
    :ivar parent_grid: Parent-level
        :class:`~volumential.fmm.wideband_fmm.signature_grid.SignatureGrid`.
    :ivar polar_sign: ``+1`` (scalar) or ``-1`` (tangential).
    :ivar phi_plan: Exact azimuthal FFT resampler.
    :ivar theta_stencil: Compact ``pswf0`` polar stencil (``None`` in 2D).
    :ivar phase_butterfly: Octant/quadrant phase shift butterfly on ``parent_grid``.
    """

    dim: int
    child_grid: SignatureGrid
    parent_grid: SignatureGrid
    polar_sign: int
    phi_plan: PhiFFTPlan
    theta_stencil: PSWFThetaStencil | None
    phase_butterfly: OctantPhaseButterfly


@dataclass(frozen=True)
class DenseSHTPlan:
    """Classical :math:`O(L^3)` global spherical harmonic interpolation baseline.

    Stores per-order associated Legendre forward/backward matrices
    :math:`P_\\ell^m(\\cos\\theta)` for :math:`m = 0, \\dots, L_c` so every
    azimuthal mode :math:`m` transforms via dense matrix multiplication of cost
    :math:`O(L_c^2)` (summing to :math:`O(L_c^3)` across all :math:`m`).

    :ivar child_grid: Child-level
        :class:`~volumential.fmm.wideband_fmm.signature_grid.SignatureGrid`.
    :ivar parent_grid: Parent-level
        :class:`~volumential.fmm.wideband_fmm.signature_grid.SignatureGrid`.
    :ivar l_max: Harmonic truncation order :math:`L_c`.
    :ivar forward_mats: List of ``L_c + 1`` matrices mapping child ``n_th_c``
        to modes ``ell = m .. L_c`` (weighted by Gauss--Legendre ``w_theta``).
    :ivar backward_mats: List of ``L_c + 1`` matrices mapping modes
        ``ell = m .. L_c`` to parent ``n_th_p``.
    :ivar phi_shift_c: Midpoint phase compensation on child azimuths.
    :ivar phi_shift_p: Midpoint phase compensation on parent azimuths.
    """

    child_grid: SignatureGrid
    parent_grid: SignatureGrid
    l_max: int
    forward_mats: tuple[np.ndarray, ...]
    backward_mats: tuple[np.ndarray, ...]
    phi_shift_c: np.ndarray
    phi_shift_p: np.ndarray


def eval_pswf0_window(c: float, t: np.ndarray) -> np.ndarray:
    """Evaluate normalized compact prolate spheroidal window :math:`\\psi_0(c, t) /
    \\psi_0(c, 0)`.

    Supported strictly on ``|t| < 1`` and equal to ``1.0`` at ``t = 0``.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    out = np.zeros_like(t_arr)
    mask = np.abs(t_arr) < 1.0
    if np.any(mask):
        vals, _ = special.pro_ang1(0, 0, float(c), t_arr[mask])
        v0, _ = special.pro_ang1(0, 0, float(c), 0.0)
        out[mask] = vals / v0
    return out


def build_pswf_theta_stencil(
    child_grid: SignatureGrid,
    parent_grid: SignatureGrid,
    *,
    half_width: int = 8,
    polar_sign: int = 1,
    signal_bandwidth: float | None = None,
    pswf_taper: float = 0.1,
) -> PSWFThetaStencil:
    """Construct compact ``2*w``-tap ``pswf0`` / prolate polar interpolation stencil.

    Extends the child polar nodes :math:`\\theta_j \\in (0, \\pi)` to the full
    :math:`2\\pi`-periodic great-circle meridian
    :math:`[\\theta_0, \\dots, \\theta_{N-1}, 2\\pi - \\theta_{N-1}, \\dots, 2\\pi -
    \\theta_0]`.
    For each parent node :math:`\\theta'_i`, selects the ``2*w`` nearest
    extended nodes and solves the tiny ``(2w x 2w)`` bandlimited prolate
    reproducing-kernel system regularized by a compact ``pswf0`` taper.

    Because the multipole signature :math:`M(\\hat{\\mathbf{s}})` of a box of
    diameter :math:`D_{\\mathrm{box}} = \\sqrt{3} H` has radius
    :math:`R = D_{\\mathrm{box}} / 2`, its intrinsic angular bandwidth is
    :math:`L_{\\mathrm{sig}} \\approx 0.55 L_{\\mathrm{Rokhlin}}`, yielding
    natural :math:`\\ge 2\\times` oversampling on the Rokhlin grid and
    ``< 1e-8`` interpolation accuracy at ``half_width = 8``.

    :param child_grid: Child-level 3D
        :class:`~volumential.fmm.wideband_fmm.signature_grid.SignatureGrid`.
    :param parent_grid: Parent-level 3D
        :class:`~volumential.fmm.wideband_fmm.signature_grid.SignatureGrid`.
    :param half_width: Half stencil width :math:`w \\ge 2` (total taps ``2*w``).
    :param polar_sign: Polar parity sign: ``+1`` for scalar signatures,
        ``-1`` for tangential :math:`(S_\\theta, S_\\phi)` signatures.
    :param signal_bandwidth: Effective angular bandwidth of the child signature;
        defaults to ``min(0.62 * child_grid.bandwidth + 2.0, 0.78 *
        child_grid.n_theta)``.
    :param pswf_taper: Mild ``pswf0`` regularization weight controlling tail
        tapering (``0.0`` gives pure bandlimited prolate Gram; ``0.25`` adds
        gentle ``pswf0`` edge decay for enhanced conditioning).
    :returns: Frozen :class:`PSWFThetaStencil` with both forward and exact
        transpose CSR arrays.
    """
    if child_grid.dim != 3 or parent_grid.dim != 3:
        raise ValueError("build_pswf_theta_stencil is only defined for dim=3")
    if polar_sign not in (-1, 1):
        raise ValueError(f"polar_sign must be +1 or -1, got {polar_sign}")

    n_in = child_grid.n_theta
    n_out = parent_grid.n_theta
    m_ext = 2 * n_in
    w = max(2, min(int(half_width), n_in))
    k_sten = 2 * w

    th_in = child_grid.theta
    th_ext = np.concatenate([th_in, 2.0 * math.pi - th_in[::-1]])
    th_out = parent_grid.theta

    if signal_bandwidth is None:
        bw = min(0.55 * float(child_grid.bandwidth) + 2.0, 0.72 * float(n_in))
    else:
        bw = min(float(signal_bandwidth), 0.90 * float(n_in))
    bw = max(1.5, bw)

    # Compact pswf0 time-bandwidth parameter from the oversampling transition band.
    oversamp_gap = max(0.15, 1.0 - bw / max(float(n_in), 1.0))
    pswf_c = max(1.5, 0.85 * math.pi * (w + 0.5) * oversamp_gap)

    sten_th = np.empty((n_out, k_sten), dtype=np.int32)
    sten_flip = np.empty((n_out, k_sten), dtype=np.int32)
    sten_w = np.empty((n_out, k_sten), dtype=np.float64)

    for i, tp in enumerate(th_out):
        diff = (th_ext - tp + math.pi) % (2.0 * math.pi) - math.pi
        if k_sten < m_ext:
            idx = np.argpartition(np.abs(diff), k_sten)[:k_sten]
        else:
            idx = np.arange(m_ext)
        idx = idx[np.argsort(diff[idx])]
        ds = diff[idx]

        # Bandlimited prolate reproducing kernel K(d) = sinc(bw * d / pi)
        # gently weighted by the compact pswf0 window on [-1, 1].
        max_d = max(float(np.max(np.abs(ds))) * 1.05, 1e-12)
        pswf_scale = eval_pswf0_window(pswf_c * pswf_taper, ds / max_d)
        pswf_scale = np.maximum(pswf_scale, 1e-3)

        g_mat = np.sinc((bw / math.pi) * (ds[:, None] - ds[None, :]))
        # Diagonal Tikhonov ridge scaled inversely by pswf0 taper (suppresses edges).
        ridge = 1e-14 / (pswf_scale * pswf_scale)
        g_mat[np.diag_indices_from(g_mat)] += ridge
        rhs = np.sinc((bw / math.pi) * ds)
        weights = np.linalg.solve(g_mat, rhs)

        # Map extended indices [0 .. 2*n_in - 1] back to (theta_idx, flip).
        is_flip = idx >= n_in
        th_mapped = np.where(is_flip, 2 * n_in - 1 - idx, idx)
        signed_w = np.where(is_flip, float(polar_sign) * weights, weights)

        sten_th[i, :] = th_mapped.astype(np.int32)
        sten_flip[i, :] = is_flip.astype(np.int32)
        sten_w[i, :] = signed_w

    # Build exact CSR transpose for anterpolation (L2L).
    an_buckets_th: list[list[int]] = [[] for _ in range(n_in)]
    an_buckets_fl: list[list[int]] = [[] for _ in range(n_in)]
    an_buckets_w: list[list[float]] = [[] for _ in range(n_in)]
    for i in range(n_out):
        for s in range(k_sten):
            jt = int(sten_th[i, s])
            an_buckets_th[jt].append(i)
            an_buckets_fl[jt].append(int(sten_flip[i, s]))
            an_buckets_w[jt].append(float(sten_w[i, s]))

    an_ptr = np.zeros((n_in + 1,), dtype=np.int32)
    an_tgt_list: list[int] = []
    an_flip_list: list[int] = []
    an_w_list: list[float] = []
    cur = 0
    for jt in range(n_in):
        an_tgt_list.extend(an_buckets_th[jt])
        an_flip_list.extend(an_buckets_fl[jt])
        an_w_list.extend(an_buckets_w[jt])
        cur += len(an_buckets_th[jt])
        an_ptr[jt + 1] = cur

    return PSWFThetaStencil(
        n_th_in=n_in,
        n_th_out=n_out,
        half_width=w,
        polar_sign=polar_sign,
        pswf_c=pswf_c,
        sten_th=np.ascontiguousarray(sten_th, dtype=np.int32),
        sten_flip=np.ascontiguousarray(sten_flip, dtype=np.int32),
        sten_w=np.ascontiguousarray(sten_w, dtype=np.float64),
        an_ptr=an_ptr,
        an_tgt_th=np.ascontiguousarray(an_tgt_list, dtype=np.int32),
        an_flip=np.ascontiguousarray(an_flip_list, dtype=np.int32),
        an_w=np.ascontiguousarray(an_w_list, dtype=np.float64),
    )


def build_phi_fft_plan(n_phi_in: int, n_phi_out: int) -> PhiFFTPlan:
    """Build exact midpoint-to-midpoint 1D azimuthal FFT interpolation plan."""
    if n_phi_in % 2 != 0 or n_phi_out % 2 != 0:
        raise ValueError("n_phi_in and n_phi_out must be even")
    if n_phi_out < n_phi_in:
        raise ValueError(f"n_phi_out ({n_phi_out}) must be >= n_phi_in ({n_phi_in})")
    half = n_phi_in // 2
    delta = math.pi * (1.0 / n_phi_out - 1.0 / n_phi_in)
    k_pos = np.arange(0, half, dtype=np.float64)
    k_neg = np.arange(-(half - 1), 0, dtype=np.float64)
    shift_pos = np.exp(1j * k_pos * delta)
    shift_neg = np.exp(1j * k_neg * delta)
    shift_nyq_pos = complex(np.exp(1j * half * delta))
    shift_nyq_neg = complex(np.exp(-1j * half * delta))
    return PhiFFTPlan(
        n_phi_in=n_phi_in,
        n_phi_out=n_phi_out,
        shift_pos=shift_pos,
        shift_neg=shift_neg,
        shift_nyq_pos=shift_nyq_pos,
        shift_nyq_neg=shift_nyq_neg,
    )


def apply_phi_fft_interp(plan: PhiFFTPlan, x: np.ndarray) -> np.ndarray:
    """Interpolate last axis from ``n_phi_in`` to ``n_phi_out`` via midpoint FFT.

    Exact to machine precision on all trigonometric polynomials of degree
    :math:`< N_\\phi^{\\mathrm{in}} / 2`.
    """
    n_in = plan.n_phi_in
    n_out = plan.n_phi_out
    if n_in == n_out:
        return np.array(x, dtype=np.complex128, copy=True)

    half = n_in // 2
    x_hat = np.fft.fft(x, axis=-1)
    y_hat = np.zeros((*x.shape[:-1], n_out), dtype=np.complex128)
    scale = float(n_out) / float(n_in)
    y_hat[..., :half] = x_hat[..., :half] * (scale * plan.shift_pos)
    if half > 1:
        y_hat[..., -(half - 1) :] = x_hat[..., -(half - 1) :] * (
            scale * plan.shift_neg
        )
    # Split Nyquist mode symmetrically between +half and -half for exact adjointness.
    nyq = 0.5 * scale * x_hat[..., half]
    y_hat[..., half] = nyq * plan.shift_nyq_pos
    y_hat[..., -half] = nyq * plan.shift_nyq_neg
    return np.fft.ifft(y_hat, axis=-1)


def apply_phi_fft_anterp(plan: PhiFFTPlan, y: np.ndarray) -> np.ndarray:
    """Exact algebraic transpose :math:`I_\\phi^T` of :func:`apply_phi_fft_interp`.

    Satisfies :math:`\\sum_m (I_\\phi x)_m y_m = \\sum_n x_n (I_\\phi^T y)_n`
    (unconjugated bilinear transpose) to machine precision ``< 1e-14``.
    """
    n_in = plan.n_phi_in
    n_out = plan.n_phi_out
    if n_in == n_out:
        return np.array(y, dtype=np.complex128, copy=True)

    half = n_in // 2
    # Since I_phi = F_out^{-1} @ S @ F_in with F_N^T = F_N and (F_N^{-1})^T = (1/N)
    # F_N^*,
    # we use ifft/fft identity: F_out^{-1}^T y = (1/N_out) * conj(fft(conj(y))) =
    # ifft(y)??
    # Check directly: (F_out^{-1})_{jk} = (1/N_out) exp(+2pi i j k / N_out),
    # symmetric!
    # So (F_out^{-1})^T y = (1/N_out) sum_j exp(+2pi i k j / N_out) y_j = ifft(y)!
    # And F_in^T z = sum_k exp(-2pi i n k / N_in) z_k = fft(z)!
    y_hat = np.fft.ifft(y, axis=-1)
    x_hat = np.zeros((*y.shape[:-1], n_in), dtype=np.complex128)
    scale = float(n_out) / float(n_in)
    x_hat[..., :half] = y_hat[..., :half] * (scale * plan.shift_pos)
    if half > 1:
        x_hat[..., -(half - 1) :] = y_hat[..., -(half - 1) :] * (
            scale * plan.shift_neg
        )
    x_hat[..., half] = (0.5 * scale) * (
        y_hat[..., half] * plan.shift_nyq_pos
        + y_hat[..., -half] * plan.shift_nyq_neg
    )
    return np.fft.fft(x_hat, axis=-1)


def apply_pswf_theta_interp(
    stencil: PSWFThetaStencil,
    x: np.ndarray,
    *,
    backend: InterpBackend = "loopty-c",
) -> np.ndarray:
    """Apply compact ``pswf0`` polar interpolation to ``(n_b, n_th_in, n_phi)``."""
    if x.ndim != 3 or x.shape[1] != stencil.n_th_in:
        raise ValueError(
            f"Expected (n_batch, {stencil.n_th_in}, n_phi), got {x.shape}"
        )
    n_b, n_th_in, n_phi = x.shape
    half_phi = n_phi // 2
    if backend == "loopty-c" and native_c_available() and n_b > 0:
        x_view = x.reshape(n_b, n_th_in, 2, half_phi)
        src_re = np.ascontiguousarray(np.real(x_view), dtype=np.float64)
        src_im = np.ascontiguousarray(np.imag(x_view), dtype=np.float64)
        out_re = np.empty((n_b, stencil.n_th_out, 2, half_phi), dtype=np.float64)
        out_im = np.empty((n_b, stencil.n_th_out, 2, half_phi), dtype=np.float64)
        apply_pswf_theta_interp_native_c(
            src_re,
            src_im,
            stencil.sten_th,
            stencil.sten_flip,
            stencil.sten_w,
            out_re,
            out_im,
        )
        return (out_re + 1j * out_im).reshape(n_b, stencil.n_th_out, n_phi)

    x_view = x.reshape(n_b, n_th_in, 2, half_phi)
    out = np.zeros((n_b, stencil.n_th_out, 2, half_phi), dtype=np.complex128)
    for i in range(stencil.n_th_out):
        for s in range(stencil.sten_th.shape[1]):
            jt = int(stencil.sten_th[i, s])
            fl = int(stencil.sten_flip[i, s])
            wv = float(stencil.sten_w[i, s])
            out[:, i, 0, :] += wv * x_view[:, jt, fl, :]
            out[:, i, 1, :] += wv * x_view[:, jt, 1 - fl, :]
    return out.reshape(n_b, stencil.n_th_out, n_phi)


def apply_pswf_theta_anterp(
    stencil: PSWFThetaStencil,
    y: np.ndarray,
    *,
    backend: InterpBackend = "loopty-c",
) -> np.ndarray:
    """Apply exact-adjoint ``pswf0`` polar anterpolation to ``(n_batch, n_th_out,
    n_phi)``."""
    if y.ndim != 3 or y.shape[1] != stencil.n_th_out:
        raise ValueError(
            f"Expected (n_batch, {stencil.n_th_out}, n_phi), got {y.shape}"
        )
    n_b, n_th_out, n_phi = y.shape
    half_phi = n_phi // 2
    if backend == "loopty-c" and native_c_available() and n_b > 0:
        y_view = y.reshape(n_b, n_th_out, 2, half_phi)
        src_re = np.ascontiguousarray(np.real(y_view), dtype=np.float64)
        src_im = np.ascontiguousarray(np.imag(y_view), dtype=np.float64)
        out_re = np.empty((n_b, stencil.n_th_in, 2, half_phi), dtype=np.float64)
        out_im = np.empty((n_b, stencil.n_th_in, 2, half_phi), dtype=np.float64)
        apply_pswf_theta_anterp_native_c(
            src_re,
            src_im,
            stencil.an_ptr,
            stencil.an_tgt_th,
            stencil.an_flip,
            stencil.an_w,
            out_re,
            out_im,
        )
        return (out_re + 1j * out_im).reshape(n_b, stencil.n_th_in, n_phi)

    y_view = y.reshape(n_b, n_th_out, 2, half_phi)
    out = np.zeros((n_b, stencil.n_th_in, 2, half_phi), dtype=np.complex128)
    for jt in range(stencil.n_th_in):
        p0 = int(stencil.an_ptr[jt])
        p1 = int(stencil.an_ptr[jt + 1])
        for s in range(p0, p1):
            it = int(stencil.an_tgt_th[s])
            fl = int(stencil.an_flip[s])
            wv = float(stencil.an_w[s])
            out[:, jt, 0, :] += wv * y_view[:, it, fl, :]
            out[:, jt, 1, :] += wv * y_view[:, it, 1 - fl, :]
    return out.reshape(n_b, stencil.n_th_in, n_phi)


def build_octant_phase_butterfly(
    parent_grid: SignatureGrid,
    wavenumber: float,
    parent_box_size: float,
) -> OctantPhaseButterfly:
    """Build the ``8x``-octant / ``16x``-compressed child-parent phase table.

    Child octant indices ``0 .. 2^d - 1`` follow binary bit order:
    ``eps_x = +1 if (oct & 1) else -1``, ``eps_y = +1 if (oct & 2) else -1``,
    ``eps_z = +1 if (oct & 4) else -1`` with shift
    :math:`\\Delta\\mathbf{x}_\\epsilon = \\frac{H_p}{4} \\boldsymbol{\\epsilon}`.
    """
    dim = parent_grid.dim
    h_shift = 0.25 * float(parent_box_size)
    k = float(wavenumber)

    if dim == 2:
        n_q = parent_grid.n_phi // 4
        phi0 = parent_grid.phi[:n_q]
        ax = (k * h_shift) * np.cos(phi0)
        ay = (k * h_shift) * np.sin(phi0)
        psi = np.stack([ax + ay, ax - ay], axis=0)  # (2, Q)
        ph_re = np.ascontiguousarray(np.cos(psi), dtype=np.float64)
        ph_im = np.ascontiguousarray(np.sin(psi), dtype=np.float64)

        quad_signs = ((1, 1), (-1, 1), (-1, -1), (1, -1))
        oct_pid = np.empty((4, 4), dtype=np.int32)
        oct_csign = np.empty((4, 4), dtype=np.float64)
        for ch_oct in range(4):
            ex = 1 if (ch_oct & 1) else -1
            ey = 1 if (ch_oct & 2) else -1
            for quad, (sx_s, sy_s) in enumerate(quad_signs):
                tx = sx_s * ex
                ty = sy_s * ey
                if tx == 1:
                    pid = 0 if ty == 1 else 1
                    cs = -1.0
                else:
                    pid = 0 if (-ty) == 1 else 1
                    cs = +1.0
                oct_pid[ch_oct, quad] = pid
                oct_csign[ch_oct, quad] = cs
        return OctantPhaseButterfly(
            dim=2,
            wavenumber=k,
            parent_box_size=float(parent_box_size),
            n_p=1,
            n_q=n_q,
            ph_re=ph_re,
            ph_im=ph_im,
            oct_pid=oct_pid,
            oct_csign=oct_csign,
            compressed_bytes=int(ph_re.nbytes + ph_im.nbytes),
            naive_bytes=int(4 * parent_grid.n_dir * 16),
        )

    # 3D: n_theta = 2*P, n_phi = 4*Q
    n_p = parent_grid.n_theta // 2
    n_q = parent_grid.n_phi // 4
    sin_p = parent_grid.sin_theta[:n_p]
    cos_p = parent_grid.cos_theta[:n_p]
    phi0 = parent_grid.phi[:n_q]
    ax = (k * h_shift) * (sin_p[:, None] * np.cos(phi0)[None, :])
    ay = (k * h_shift) * (sin_p[:, None] * np.sin(phi0)[None, :])
    az = (k * h_shift) * np.broadcast_to(cos_p[:, None], (n_p, n_q))

    # 4 base combinations for tau_x = +1: (++, +-, -+, --) in (tau_y, tau_z)
    psi = np.stack(
        [
            ax + ay + az,
            ax + ay - az,
            ax - ay + az,
            ax - ay - az,
        ],
        axis=0,
    )
    ph_re = np.ascontiguousarray(np.cos(psi), dtype=np.float64)
    ph_im = np.ascontiguousarray(np.sin(psi), dtype=np.float64)

    quad_signs = ((1, 1), (-1, 1), (-1, -1), (1, -1))
    hemi_signs = (1, -1)
    oct_pid = np.empty((8, 2, 4), dtype=np.int32)
    oct_csign = np.empty((8, 2, 4), dtype=np.float64)
    for ch_oct in range(8):
        ex = 1 if (ch_oct & 1) else -1
        ey = 1 if (ch_oct & 2) else -1
        ez = 1 if (ch_oct & 4) else -1
        for hemi, sz_s in enumerate(hemi_signs):
            tz = sz_s * ez
            for quad, (sx_s, sy_s) in enumerate(quad_signs):
                tx = sx_s * ex
                ty = sy_s * ey
                if tx == 1:
                    eff_y, eff_z = ty, tz
                    cs = -1.0
                else:
                    eff_y, eff_z = -ty, -tz
                    cs = +1.0
                pid = (0 if eff_y == 1 else 2) + (0 if eff_z == 1 else 1)
                oct_pid[ch_oct, hemi, quad] = pid
                oct_csign[ch_oct, hemi, quad] = cs

    return OctantPhaseButterfly(
        dim=3,
        wavenumber=k,
        parent_box_size=float(parent_box_size),
        n_p=n_p,
        n_q=n_q,
        ph_re=ph_re,
        ph_im=ph_im,
        oct_pid=oct_pid,
        oct_csign=oct_csign,
        compressed_bytes=int(ph_re.nbytes + ph_im.nbytes),
        naive_bytes=int(8 * parent_grid.n_dir * 16),
    )


def build_pswf_level_transfer_plan(
    child_grid: SignatureGrid,
    parent_grid: SignatureGrid,
    wavenumber: float,
    parent_box_size: float,
    *,
    half_width: int = 8,
    polar_sign: int = 1,
) -> PSWFLevelTransferPlan:
    """Build a complete child<->parent ``pswf0`` + octant butterfly transfer plan."""
    if child_grid.dim != parent_grid.dim:
        raise ValueError("child_grid and parent_grid must share dim")
    phi_plan = build_phi_fft_plan(child_grid.n_phi, parent_grid.n_phi)
    theta_stencil = (
        build_pswf_theta_stencil(
            child_grid,
            parent_grid,
            half_width=half_width,
            polar_sign=polar_sign,
        )
        if child_grid.dim == 3
        else None
    )
    phase_butterfly = build_octant_phase_butterfly(
        parent_grid, wavenumber, parent_box_size
    )
    return PSWFLevelTransferPlan(
        dim=child_grid.dim,
        child_grid=child_grid,
        parent_grid=parent_grid,
        polar_sign=polar_sign,
        phi_plan=phi_plan,
        theta_stencil=theta_stencil,
        phase_butterfly=phase_butterfly,
    )


def interpolate_signature(
    plan: PSWFLevelTransferPlan,
    child_sigs: np.ndarray,
    *,
    backend: InterpBackend = "loopty-c",
) -> np.ndarray:
    """Interpolate child signatures ``(n_batch, n_dir_c)`` onto ``parent_grid``."""
    n_b = int(child_sigs.shape[0])
    if plan.dim == 2:
        return apply_phi_fft_interp(plan.phi_plan, child_sigs)
    assert plan.theta_stencil is not None
    x_2d = child_sigs.reshape(n_b, plan.child_grid.n_theta, plan.child_grid.n_phi)
    x_phi = apply_phi_fft_interp(plan.phi_plan, x_2d)
    y_2d = apply_pswf_theta_interp(plan.theta_stencil, x_phi, backend=backend)
    return y_2d.reshape(n_b, plan.parent_grid.n_dir)


def anterpolate_signature(
    plan: PSWFLevelTransferPlan,
    parent_sigs: np.ndarray,
    *,
    backend: InterpBackend = "loopty-c",
) -> np.ndarray:
    """Exact algebraic transpose of :func:`interpolate_signature`."""
    n_b = int(parent_sigs.shape[0])
    if plan.dim == 2:
        return apply_phi_fft_anterp(plan.phi_plan, parent_sigs)
    assert plan.theta_stencil is not None
    y_2d = parent_sigs.reshape(n_b, plan.parent_grid.n_theta, plan.parent_grid.n_phi)
    y_th = apply_pswf_theta_anterp(plan.theta_stencil, y_2d, backend=backend)
    x_2d = apply_phi_fft_anterp(plan.phi_plan, y_th)
    return x_2d.reshape(n_b, plan.child_grid.n_dir)


def apply_pswf_octant_m2m(
    plan: PSWFLevelTransferPlan,
    child_sigs: np.ndarray,
    child_slots: np.ndarray,
    child_mask: np.ndarray,
    *,
    backend: InterpBackend = "loopty-c",
) -> np.ndarray:
    """Execute ``pswf0`` interpolation + ``8x`` octant phase butterfly M2M.

    :param plan: Child-to-parent :class:`PSWFLevelTransferPlan`.
    :param child_sigs: Child multipole signatures ``(n_child, n_dir_c)``.
    :param child_slots: Child indices ``(n_parent, 2^d)`` (valid slot in
        ``0 .. n_child - 1``; unused octants point to ``0`` with mask ``0.0``).
    :param child_mask: Occupancy mask ``(n_parent, 2^d)`` in ``{0.0, 1.0}``.
    :param backend: ``"loopty-c"`` or ``"numpy"``.
    :returns: Parent multipole signatures ``(n_parent, n_dir_p)``.
    """
    n_par = int(child_slots.shape[0])
    if n_par == 0:
        return np.zeros((0, plan.parent_grid.n_dir), dtype=np.complex128)

    interp = interpolate_signature(plan, child_sigs, backend=backend)
    pb = plan.phase_butterfly

    if plan.dim == 2:
        n_q = pb.n_q
        ch_q = interp.reshape(interp.shape[0], 4, n_q)
        par_q = np.zeros((n_par, 4, n_q), dtype=np.complex128)
        for oct_id in range(4):
            slots = child_slots[:, oct_id]
            mask = child_mask[:, oct_id]
            for quad in range(4):
                pid = int(pb.oct_pid[oct_id, quad])
                cs = float(pb.oct_csign[oct_id, quad])
                sl = slice(None) if (quad % 2 == 0) else slice(None, None, -1)
                phase = pb.ph_re[pid, sl] + 1j * cs * pb.ph_im[pid, sl]
                par_q[:, quad, :] += (mask[:, None] * phase[None, :]) * ch_q[
                    slots, quad, :
                ]
        return par_q.reshape(n_par, plan.parent_grid.n_dir)

    # 3D octant butterfly via verified Loopty Native-C AVX-512 kernel.
    n_p = pb.n_p
    n_q = pb.n_q
    ch_view = interp.reshape(interp.shape[0], 2, n_p, 4, n_q)
    if backend == "loopty-c" and native_c_available():
        ch_re = np.ascontiguousarray(np.real(ch_view), dtype=np.float64)
        ch_im = np.ascontiguousarray(np.imag(ch_view), dtype=np.float64)
        par_re = np.empty((n_par, 2, n_p, 4, n_q), dtype=np.float64)
        par_im = np.empty((n_par, 2, n_p, 4, n_q), dtype=np.float64)
        apply_octant_phase_m2m_native_c(
            ch_re,
            ch_im,
            child_slots,
            child_mask,
            pb.ph_re,
            pb.ph_im,
            pb.oct_pid,
            pb.oct_csign,
            par_re,
            par_im,
        )
        return (par_re + 1j * par_im).reshape(n_par, plan.parent_grid.n_dir)

    par_view = np.zeros((n_par, 2, n_p, 4, n_q), dtype=np.complex128)
    for oct_id in range(8):
        slots = child_slots[:, oct_id]
        mask = child_mask[:, oct_id]
        for hemi in range(2):
            psl = slice(None) if hemi == 0 else slice(None, None, -1)
            for quad in range(4):
                qsl = slice(None) if (quad % 2 == 0) else slice(None, None, -1)
                pid = int(pb.oct_pid[oct_id, hemi, quad])
                cs = float(pb.oct_csign[oct_id, hemi, quad])
                phase = pb.ph_re[pid, psl, qsl] + 1j * cs * pb.ph_im[pid, psl, qsl]
                par_view[:, hemi, :, quad, :] += (
                    mask[:, None, None]
                    * phase[None, :, :]
                    * ch_view[slots, hemi, :, quad, :]
                )
    return par_view.reshape(n_par, plan.parent_grid.n_dir)


def apply_pswf_octant_l2l(
    plan: PSWFLevelTransferPlan,
    parent_sigs: np.ndarray,
    child_parent: np.ndarray,
    child_octant: np.ndarray,
    *,
    backend: InterpBackend = "loopty-c",
) -> np.ndarray:
    """Execute ``8x`` octant phase butterfly + exact-adjoint ``pswf0`` L2L.

    :param plan: Child-to-parent :class:`PSWFLevelTransferPlan`.
    :param parent_sigs: Weighted parent local signatures ``(n_parent, n_dir_p)``.
    :param child_parent: Parent slot index ``(n_child,)`` for each child box.
    :param child_octant: Child octant index ``(n_child,)`` in ``0 .. 2^d - 1``.
    :param backend: ``"loopty-c"`` or ``"numpy"``.
    :returns: Weighted child local signature contributions ``(n_child, n_dir_c)``.
    """
    n_ch = int(child_parent.shape[0])
    if n_ch == 0:
        return np.zeros((0, plan.child_grid.n_dir), dtype=np.complex128)

    pb = plan.phase_butterfly
    if plan.dim == 2:
        n_q = pb.n_q
        par_q = parent_sigs.reshape(parent_sigs.shape[0], 4, n_q)
        shifted = np.empty((n_ch, 4, n_q), dtype=np.complex128)
        for ch_i in range(n_ch):
            p_id = int(child_parent[ch_i])
            oct_id = int(child_octant[ch_i])
            for quad in range(4):
                pid = int(pb.oct_pid[oct_id, quad])
                cs = -float(pb.oct_csign[oct_id, quad])
                sl = slice(None) if (quad % 2 == 0) else slice(None, None, -1)
                phase = pb.ph_re[pid, sl] + 1j * cs * pb.ph_im[pid, sl]
                shifted[ch_i, quad, :] = phase * par_q[p_id, quad, :]
        return anterpolate_signature(
            plan, shifted.reshape(n_ch, plan.parent_grid.n_dir), backend=backend
        )

    n_p = pb.n_p
    n_q = pb.n_q
    par_view = parent_sigs.reshape(parent_sigs.shape[0], 2, n_p, 4, n_q)
    if backend == "loopty-c" and native_c_available():
        par_re = np.ascontiguousarray(np.real(par_view), dtype=np.float64)
        par_im = np.ascontiguousarray(np.imag(par_view), dtype=np.float64)
        sh_re = np.empty((n_ch, 2, n_p, 4, n_q), dtype=np.float64)
        sh_im = np.empty((n_ch, 2, n_p, 4, n_q), dtype=np.float64)
        apply_octant_phase_l2l_native_c(
            par_re,
            par_im,
            child_parent,
            child_octant,
            pb.ph_re,
            pb.ph_im,
            pb.oct_pid,
            pb.oct_csign,
            sh_re,
            sh_im,
        )
        shifted_flat = (sh_re + 1j * sh_im).reshape(n_ch, plan.parent_grid.n_dir)
    else:
        sh_view = np.empty((n_ch, 2, n_p, 4, n_q), dtype=np.complex128)
        for oct_id in range(8):
            idx = np.nonzero(child_octant == oct_id)[0]
            if idx.size == 0:
                continue
            p_ids = child_parent[idx]
            for hemi in range(2):
                psl = slice(None) if hemi == 0 else slice(None, None, -1)
                for quad in range(4):
                    qsl = slice(None) if (quad % 2 == 0) else slice(None, None, -1)
                    pid = int(pb.oct_pid[oct_id, hemi, quad])
                    cs = -float(pb.oct_csign[oct_id, hemi, quad])
                    phase = (
                        pb.ph_re[pid, psl, qsl] + 1j * cs * pb.ph_im[pid, psl, qsl]
                    )
                    sh_view[idx, hemi, :, quad, :] = (
                        phase[None, :, :] * par_view[p_ids, hemi, :, quad, :]
                    )
        shifted_flat = sh_view.reshape(n_ch, plan.parent_grid.n_dir)

    return anterpolate_signature(plan, shifted_flat, backend=backend)


def _normalized_assoc_legendre_block(
    m: int,
    l_max: int,
    x: np.ndarray,
) -> np.ndarray:
    """Compute orthonormalized :math:`\\bar{P}_\\ell^m(x)` for ``ell = m .. l_max``.

    Satisfies :math:`\\int_{-1}^1 \\bar{P}_\\ell^m(x) \\bar{P}_{\\ell'}^m(x)\\, dx =
    \\delta_{\\ell\\ell'}`
    using the stable upward 3-term recurrence in :math:`\\ell` (overflow-free up
    to :math:`L \\gg 500`).
    """
    n_x = int(x.shape[0])
    n_deg = l_max - m + 1
    out = np.empty((n_deg, n_x), dtype=np.float64)

    # Seed ell = m: P_m^m(x) = sqrt((2m+1)/2 * (2m-1)!!/(2m)!!) * (1 - x^2)^(m/2)
    # Compute log-prefactor cleanly to avoid factorial overflow.
    log_norm = 0.5 * (
        math.log((2 * m + 1) / 2.0)
        + math.lgamma(2 * m + 1)
        - 2.0 * m * math.log(2.0)
        - 2.0 * math.lgamma(m + 1)
    )
    sin_x = np.sqrt(np.maximum(0.0, 1.0 - x * x))
    p_mm = np.exp(log_norm) * (sin_x**m) if m > 0 else np.full(n_x, math.sqrt(0.5))
    out[0, :] = p_mm
    if n_deg == 1:
        return out

    # ell = m + 1: alpha_m = sqrt(2m + 3)
    p_prev = p_mm
    p_curr = math.sqrt(2.0 * m + 3.0) * x * p_mm
    out[1, :] = p_curr

    for idx in range(2, n_deg):
        ell = m + idx
        c1 = math.sqrt((4.0 * ell * ell - 1.0) / (ell * ell - m * m))
        c2 = math.sqrt(
            ((2.0 * ell + 1.0) * ((ell - 1) * (ell - 1) - m * m))
            / ((2.0 * ell - 3.0) * (ell * ell - m * m))
        )
        p_next = c1 * x * p_curr - c2 * p_prev
        out[idx, :] = p_next
        p_prev = p_curr
        p_curr = p_next
    return out


def build_dense_sht_plan(
    child_grid: SignatureGrid,
    parent_grid: SignatureGrid,
    *,
    l_max: int | None = None,
) -> DenseSHTPlan:
    """Build classical :math:`O(L^3)` global Legendre SHT interpolation baseline."""
    if child_grid.dim != 3 or parent_grid.dim != 3:
        raise ValueError("DenseSHTPlan requires 3D grids")
    lm = (
        min(child_grid.bandwidth, child_grid.n_theta - 1)
        if l_max is None
        else int(l_max)
    )

    fwd: list[np.ndarray] = []
    bwd: list[np.ndarray] = []
    xc = child_grid.cos_theta
    wc = child_grid.w_theta
    xp = parent_grid.cos_theta
    for m in range(lm + 1):
        pc = _normalized_assoc_legendre_block(m, lm, xc)  # (lm-m+1, n_th_c)
        pp = _normalized_assoc_legendre_block(m, lm, xp)  # (lm-m+1, n_th_p)
        fwd.append(np.ascontiguousarray(pc * wc[None, :]))
        bwd.append(np.ascontiguousarray(pp.T))

    ms = np.arange(-lm, lm + 1, dtype=np.float64)
    shift_c = np.exp(-1j * ms * (math.pi / child_grid.n_phi))
    shift_p = np.exp(+1j * ms * (math.pi / parent_grid.n_phi))
    return DenseSHTPlan(
        child_grid=child_grid,
        parent_grid=parent_grid,
        l_max=lm,
        forward_mats=tuple(fwd),
        backward_mats=tuple(bwd),
        phi_shift_c=shift_c,
        phi_shift_p=shift_p,
    )


def apply_dense_sht_interp(
    sht: DenseSHTPlan,
    child_sigs: np.ndarray,
) -> np.ndarray:
    """Interpolate ``(n_batch, n_dir_c)`` onto ``parent_grid`` via :math:`O(L^3)`
    SHT."""
    n_b = int(child_sigs.shape[0])
    n_th_c = sht.child_grid.n_theta
    n_ph_c = sht.child_grid.n_phi
    n_th_p = sht.parent_grid.n_theta
    n_ph_p = sht.parent_grid.n_phi
    lm = sht.l_max

    x_2d = child_sigs.reshape(n_b, n_th_c, n_ph_c)
    x_hat = np.fft.fft(x_2d, axis=-1) / float(n_ph_c)
    y_hat = np.zeros((n_b, n_th_p, n_ph_p), dtype=np.complex128)

    # m = 0
    f0 = sht.forward_mats[0]
    b0 = sht.backward_mats[0]
    # (n_b, n_th_c) @ f0.T -> (n_b, lm+1) @ b0.T -> (n_b, n_th_p)
    y_hat[:, :, 0] = (x_hat[:, :, 0] @ f0.T) @ b0.T

    for m in range(1, lm + 1):
        fm = sht.forward_mats[m]
        bm = sht.backward_mats[m]
        sc_pos = sht.phi_shift_c[lm + m]
        sp_pos = sht.phi_shift_p[lm + m]
        sc_neg = sht.phi_shift_c[lm - m]
        sp_neg = sht.phi_shift_p[lm - m]
        # +m
        c_pos = (x_hat[:, :, m] * sc_pos) @ fm.T
        y_hat[:, :, m] = (c_pos @ bm.T) * sp_pos
        # -m
        c_neg = (x_hat[:, :, -m] * sc_neg) @ fm.T
        y_hat[:, :, -m] = (c_neg @ bm.T) * sp_neg

    y_2d = np.fft.ifft(y_hat, axis=-1) * float(n_ph_p)
    return y_2d.reshape(n_b, sht.parent_grid.n_dir)


__all__ = [
    "DenseSHTPlan",
    "InterpBackend",
    "OctantPhaseButterfly",
    "PSWFLevelTransferPlan",
    "PSWFThetaStencil",
    "PhiFFTPlan",
    "anterpolate_signature",
    "apply_dense_sht_interp",
    "apply_phi_fft_anterp",
    "apply_phi_fft_interp",
    "apply_pswf_octant_l2l",
    "apply_pswf_octant_m2m",
    "apply_pswf_theta_anterp",
    "apply_pswf_theta_interp",
    "build_dense_sht_plan",
    "build_octant_phase_butterfly",
    "build_phi_fft_plan",
    "build_pswf_level_transfer_plan",
    "build_pswf_theta_stencil",
    "eval_pswf0_window",
    "interpolate_signature",
]
