# SPDX-License-Identifier: MIT
"""Cone geometry, canonical List-2 tables, and Taylor M2L quadrature rules."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.taylor_m2l.operators._ggq_high import (
    _PRECOMPUTED_LAPLACE_GGQ_HIGH,
)
from volumential.fmm.taylor_m2l.operators._ggq_low import (
    _PRECOMPUTED_LAPLACE_GGQ_LOW,
)


#: Canonical names of the 6 half-space directional cones in 3D.
CONE_NAMES: tuple[str, ...] = ("+z", "-z", "+y", "-y", "+x", "-x")

# Axis-pair index for each 3D cone: 0 -> ±z, 1 -> ±y, 2 -> ±x.
CONE_AXIS: tuple[int, ...] = (0, 0, 1, 1, 2, 2)

# Sign (+1 or -1) of the primary axis displacement for each 3D cone.
CONE_SIGN: tuple[int, ...] = (1, -1, 1, -1, 1, -1)

#: Euler--Mascheroni constant used in the exact 2D Laplace exponential integral.
_EULER_GAMMA: float = 0.5772156649015328606


def cone_names_for_dim(dim: int) -> tuple[str, ...]:
    """Return canonical :math:`2d` half-space cone names for ``dim in (1, 2, 3)``."""
    d = int(dim)
    if d == 1:
        return ("+x", "-x")
    if d == 2:
        return ("+y", "-y", "+x", "-x")
    if d == 3:
        return CONE_NAMES
    raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")


# Precomputed optimal generalized Gaussian radial quadrature (lam, w) and
# half-circle azimuthal ring counts (Hz, Hy, Hx) for 3D Laplace (tol = 10^-k,
# k=2..12).
_PRECOMPUTED_LAPLACE_GGQ: dict[
    int,
    tuple[
        tuple[float, ...],
        tuple[float, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
    ],
] = {
    **_PRECOMPUTED_LAPLACE_GGQ_LOW,
    **_PRECOMPUTED_LAPLACE_GGQ_HIGH,
}


def classify_list2_offset(*offset: int) -> int:
    """Classify canonical List-2 offset into a :math:`2d`-cone index ``0..2d-1``.

    - ``dim=1`` (``(dx,)``): 2 cones ``("+x", "-x")`` partitioning all 4
      offsets with sizes ``(2, 2)``.
    - ``dim=2`` (``(dx, dy)``): 4 cones ``("+y", "-y", "+x", "-x")``
      partitioning all 40 offsets with sizes ``(14, 14, 6, 6)``.
    - ``dim=3`` (``(dx, dy, dz)``): 6 cones ``("+z", "-z", "+y", "-y", "+x",
      "-x")`` partitioning all 316 offsets with sizes
      ``(98, 98, 42, 42, 18, 18)``.
    """
    d = len(offset)
    if d == 1:
        dx = int(offset[0])
        if abs(dx) < 2 or abs(dx) > 3:
            raise ValueError(f"({dx},) is not a valid 1D List-2 offset")
        return 0 if dx > 0 else 1
    if d == 2:
        dx, dy = int(offset[0]), int(offset[1])
        adx, ady = abs(dx), abs(dy)
        if max(adx, ady) < 2 or max(adx, ady) > 3:
            raise ValueError(f"({dx}, {dy}) is not a valid 2D List-2 offset")
        if ady >= 2:
            return 0 if dy > 0 else 1
        return 2 if dx > 0 else 3
    if d == 3:
        dx, dy, dz = int(offset[0]), int(offset[1]), int(offset[2])
        adx, ady, adz = abs(dx), abs(dy), abs(dz)
        if max(adx, ady, adz) < 2 or max(adx, ady, adz) > 3:
            raise ValueError(f"({dx}, {dy}, {dz}) is not a valid 3D List-2 offset")
        if adz >= 2:
            return 0 if dz > 0 else 1
        if ady >= 2:
            return 2 if dy > 0 else 3
        return 4 if dx > 0 else 5
    raise ValueError(f"expected 1D, 2D, or 3D offset, got length {d}")


def offset_to_local_frame(cone_id: int, *offset: int) -> tuple[int, ...]:
    """Map global offset into local cone coordinates with primary axis last."""
    d = len(offset)
    if d == 1:
        dx = int(offset[0])
        if cone_id == 0:
            return (dx,)
        if cone_id == 1:
            return (-dx,)
        raise ValueError(f"invalid 1D cone_id={cone_id}")
    if d == 2:
        dx, dy = int(offset[0]), int(offset[1])
        if cone_id == 0:
            return (dx, dy)
        if cone_id == 1:
            return (dx, -dy)
        if cone_id == 2:
            return (dy, dx)
        if cone_id == 3:
            return (dy, -dx)
        raise ValueError(f"invalid 2D cone_id={cone_id}")
    if d == 3:
        dx, dy, dz = int(offset[0]), int(offset[1]), int(offset[2])
        if cone_id == 0:
            return (dx, dy, dz)
        if cone_id == 1:
            return (dx, dy, -dz)
        if cone_id == 2:
            return (dz, dx, dy)
        if cone_id == 3:
            return (dz, dx, -dy)
        if cone_id == 4:
            return (dy, dz, dx)
        if cone_id == 5:
            return (dy, dz, -dx)
        raise ValueError(f"invalid 3D cone_id={cone_id}")
    raise ValueError(f"expected 1D, 2D, or 3D offset, got length {d}")


@lru_cache(maxsize=4)
def canonical_list2_cone_tables(
    dim: int = 3,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """Return ``(cone_local_offsets, cone_lut, cid_lut)`` for all List-2 offsets
    in dimension ``dim in (1, 2, 3)``.
    """
    d = int(dim)
    if d not in (1, 2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")
    n_cones = 2 * d
    cone_lists: list[list[tuple[int, ...]]] = [[] for _ in range(n_cones)]
    lut_size = 7**d
    cone_lut = np.full(lut_size, -1, dtype=np.int32)
    cid_lut = np.full(lut_size, -1, dtype=np.int32)

    if d == 1:
        for dx in range(-3, 4):
            if abs(dx) < 2:
                continue
            c = classify_list2_offset(dx)
            loc = offset_to_local_frame(c, dx)
            cid = len(cone_lists[c])
            cone_lists[c].append(loc)
            key = dx + 3
            cone_lut[key] = c
            cid_lut[key] = cid
    elif d == 2:
        for dy in range(-3, 4):
            for dx in range(-3, 4):
                if max(abs(dx), abs(dy)) < 2:
                    continue
                c = classify_list2_offset(dx, dy)
                loc = offset_to_local_frame(c, dx, dy)
                cid = len(cone_lists[c])
                cone_lists[c].append(loc)
                key = (dx + 3) * 7 + (dy + 3)
                cone_lut[key] = c
                cid_lut[key] = cid
    else:
        for dz in range(-3, 4):
            for dy in range(-3, 4):
                for dx in range(-3, 4):
                    if max(abs(dx), abs(dy), abs(dz)) < 2:
                        continue
                    c = classify_list2_offset(dx, dy, dz)
                    loc = offset_to_local_frame(c, dx, dy, dz)
                    cid = len(cone_lists[c])
                    cone_lists[c].append(loc)
                    key = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                    cone_lut[key] = c
                    cid_lut[key] = cid

    cone_offs = tuple(
        np.ascontiguousarray(lst, dtype=np.int32) for lst in cone_lists
    )
    for arr in (*cone_offs, cone_lut, cid_lut):
        arr.setflags(write=False)
    return cone_offs, cone_lut, cid_lut


def select_taylor_m2l_order(
    tol: float,
    *,
    kind: str = "laplace",
    param_b: float = 0.0,
    dim: int = 3,
) -> int:
    """Select PDE-compressed Cartesian Taylor expansion order :math:`p` for target
    *tol* in dimension ``dim in (1, 2, 3)``.
    """
    d = int(dim)
    if d not in (1, 2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")
    tol_f = max(float(tol), 1e-13)
    k = max(2, min(12, math.ceil(-math.log10(tol_f))))
    if d == 1 and kind in ("laplace", "biharmonic"):
        return 4
    # Standard FMM convergence rate ~ (sqrt(d)/4)^p for volume integrals:
    # k=2 -> p=6, k=3 -> p=8, k=5 -> p=11, k=6 -> p=13, k=9 -> p=18, k=10 -> p=20
    p_base = {
        2: 6,
        3: 8,
        4: 10,
        5: 11,
        6: 13,
        7: 15,
        8: 17,
        9: 18,
        10: 20,
        11: 22,
        12: 24,
    }.get(k, max(6, math.ceil(2.0 * k)))
    if kind == "helmholtz" and param_b > 0.0:
        # Excess bandwidth for oscillatory Helmholtz waves
        p_base += math.ceil(1.8 * float(param_b))
    elif kind == "yukawa" and param_b > 0.5:
        p_base += min(4, math.ceil(0.35 * float(param_b)))
    return min(p_base, 24)


@dataclass(frozen=True)
class TaylorQuadratureRule:
    """Directional exponential quadrature rule for 1D, 2D, or 3D kernels.

    Stores radial nodes ``lam``, axial decay rates ``s_decay``, radial weights
    ``rad_weights``, analytic monopole constant ``bih_const_c``, per-axis
    half-circle azimuthal ring counts and CSR offsets, 1D azimuthal angles, and
    separable 1D exponential step factors for all ``dim`` coordinate axis pairs.
    """

    kind: str
    tol: float
    kappa_b: float
    lam: np.ndarray
    s_decay: np.ndarray
    rad_weights: np.ndarray
    bih_const_c: float
    ring_counts_by_axis: tuple[np.ndarray, ...]
    ring_of_mode_by_axis: tuple[np.ndarray, ...]
    ring_starts_by_axis: tuple[np.ndarray, ...]
    phi_mode_by_axis: tuple[np.ndarray, ...]
    cos_phi_by_axis: tuple[np.ndarray, ...]
    sin_phi_by_axis: tuple[np.ndarray, ...]
    d1_step_by_axis: tuple[np.ndarray, ...]
    cu_step_by_axis: tuple[np.ndarray, ...]
    su_step_by_axis: tuple[np.ndarray, ...]
    cv_step_by_axis: tuple[np.ndarray, ...]
    sv_step_by_axis: tuple[np.ndarray, ...]
    s_mode_by_axis: tuple[np.ndarray, ...]
    lam_mode_by_axis: tuple[np.ndarray, ...]
    k_u_by_axis: tuple[np.ndarray, ...]
    k_v_by_axis: tuple[np.ndarray, ...]
    weight_mode_by_axis: tuple[np.ndarray, ...]
    mode_counts_by_axis: tuple[int, ...]
    dim: int = 3

    @property
    def n_lam(self) -> int:
        """Number of radial quadrature nodes."""
        return int(self.lam.size)

    @property
    def avg_mode_count(self) -> float:
        """Average directional mode count across the :math:`2d` cones."""
        return float(sum(self.mode_counts_by_axis)) / float(
            max(len(self.mode_counts_by_axis), 1)
        )


def _build_laplace_2d_radial_nodes(
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Construct verified 1D radial nodes ``(lam, s, w, C_const)`` for 2D Laplace.

    Uses the exact identity
    :math:`-\\ln r = \\gamma_E + \\ln \\Lambda + \\int_0^\\Lambda
    \\frac{e^{-\\lambda y}\\cos(\\lambda x) - 1}{\\lambda}\\,d\\lambda
    + O(e^{-\\Lambda y} / (\\Lambda y))`
    with composite Gauss--Legendre quadrature on ``[0, Lambda]``.
    """
    n_digits = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    l_max = max(8.0, -math.log(max(tol, 1e-13)) + 3.5)
    edges = [0.0, 0.5, 2.0, 5.5]
    while edges[-1] < l_max:
        edges.append(min(l_max, edges[-1] + 5.5))
    edges = [e for e in edges if e < l_max] + [l_max]
    n_per = max(5, min(16, n_digits + 3))
    t_gl, w_gl = leggauss(n_per)
    lams, ws = [], []
    for a, b in pairwise(edges):
        lams.append(0.5 * (b - a) * t_gl + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * w_gl)
    lam = np.concatenate(lams)
    w_raw = np.concatenate(ws)
    w_eff = w_raw / lam
    c_const = _EULER_GAMMA + math.log(l_max) - float(np.sum(w_eff))
    return lam, lam.copy(), w_eff, c_const


def _build_yukawa_2d_radial_nodes(
    tol: float, kappa_b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct verified 1D radial nodes ``(lam, s, w)`` for 2D Yukawa
    :math:`K_0(\\kappa_b r) = \\operatorname{Re}\\int_0^\\infty
    \\frac{e^{-s(\\lambda)y + i\\lambda x}}{s(\\lambda)}\\,d\\lambda`.

    Uses the analytic hyperbolic-sine substitution :math:`\\lambda =
    \\kappa_b \\sinh u`, :math:`s(\\lambda) = \\kappa_b \\cosh u`, so
    :math:`d\\lambda / s(\\lambda) = du` removes the :math:`\\kappa_b \\to 0`
    near-origin singularity uniformly across all :math:`\\kappa_b > 0`.
    """
    kb = float(kappa_b)
    s_max = kb + max(3.0, -math.log(max(tol, 1e-13)) + 4.5)
    u_max = math.acosh(max(s_max / kb, 1.0 + 1e-15))
    n_digits = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    edges = [0.0]
    u = 0.0
    while u < u_max - 1e-12:
        u_step_u = u + 1.5
        u_step_lam = math.asinh(math.sinh(u) + 2.5 / kb)
        nxt = min(u_max, u_step_u, u_step_lam)
        edges.append(nxt)
        u = nxt
    n_per = max(6, min(18, n_digits + 4))
    t_gl, w_gl = leggauss(n_per)
    us, ws = [], []
    for a, b in pairwise(edges):
        us.append(0.5 * (b - a) * t_gl + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * w_gl)
    u_arr = np.concatenate(us)
    w_eff = np.concatenate(ws)
    lam = kb * np.sinh(u_arr)
    s_dec = kb * np.cosh(u_arr)
    return lam, s_dec, w_eff


def _build_yukawa_radial_nodes(
    tol: float, kappa_b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct verified radial nodes ``(lam, s, w)`` for 3D Yukawa."""
    s_max = max(float(kappa_b) + 2.0, -math.log(max(tol, 1e-13)) + 2.5)
    lam_max = math.sqrt(max(s_max * s_max - kappa_b * kappa_b, 1.0))
    n_digits = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    # Composite Gauss-Legendre in lam with fine panel near 0 for smooth s(lam)
    edges = [0.0]
    cur = 0.0
    step = min(1.5, lam_max / 3.0)
    while cur < lam_max - 1e-12:
        nxt = min(lam_max, cur + step)
        edges.append(nxt)
        cur = nxt
        step = min(step * 1.6, 5.0)
    n_per = max(5, min(14, n_digits + 2))
    lams, ws = [], []
    t_gl, w_gl = leggauss(n_per)
    for a, b in pairwise(edges):
        lams.append(0.5 * (b - a) * t_gl + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * w_gl)
    lam = np.concatenate(lams)
    w_raw = np.concatenate(ws)
    s_dec = np.sqrt(lam * lam + kappa_b * kappa_b)
    # 3D Yukawa Sommerfeld weight: (lam / s) * dlam
    w_eff = w_raw * (lam / s_dec)
    return lam, s_dec, w_eff


def _build_biharmonic_radial_nodes(
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Construct verified radial nodes ``(lam, s, w_bih, C_const)`` for 3D
    Biharmonic.
    """
    n_digits = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    l_max = max(10.0, -math.log(max(tol, 1e-13)) + 4.0)
    edges = [0.0, 1.5, 4.5, 10.0]
    while edges[-1] < l_max:
        edges.append(min(l_max, edges[-1] + 6.5))
    edges = [e for e in edges if e < l_max] + [l_max]
    n_per = max(6, min(16, n_digits + 4))
    lams, ws = [], []
    t_gl, w_gl = leggauss(n_per)
    for a, b in pairwise(edges):
        lams.append(0.5 * (b - a) * t_gl + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * w_gl)
    lam = np.concatenate(lams)
    w_raw = np.concatenate(ws)
    w_over_l2 = w_raw / (lam * lam)
    c_const = (1.0 / l_max) + float(np.sum(w_over_l2))
    # Integral is: r = C_const - sum (w_k/lam_k^2) * Re[(1+lam*z) e^{-lam*z +
    # i*lam*(x c + y s)}]
    return lam, lam.copy(), -w_over_l2, c_const


def _pick_azimuthal_ring_counts(
    lam: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose half-circle azimuthal ring counts ``(Hz, Hy, Hx)`` guaranteeing ``<
    tol``.
    """
    # Maximum transverse radius rho_max in each cone (worst-case corner in [-1,
    # 1]^2):
    #   z-cone: |du|, |dv| <= 3 -> |u|, |v| <= 4 -> rho_max = sqrt(32) = 5.657
    #   y-cone: |du| <= 1 (|u|<=2), |dv| <= 3 (|v|<=4) -> rho_max = sqrt(20) = 4.472
    #   x-cone: |du|, |dv| <= 1 -> |u|, |v| <= 2 -> rho_max = sqrt(8) = 2.828
    # Trapezoidal rule on [0, pi) with H nodes aliases J_{2H}(lam * rho_max);
    # J_M(x) < tol safely when M >= e/2 * x + C(tol) (verified with margin).
    n_digits = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    margin = 1.6 + 0.45 * n_digits
    counts: list[np.ndarray] = []
    for rho_max in (math.sqrt(32.0), math.sqrt(20.0), math.sqrt(8.0)):
        # 2*H >= 1.38 * lam * rho_max + 2 * margin
        h = np.maximum(2, np.ceil(0.69 * lam * rho_max + margin).astype(np.int32))
        counts.append(h)
    return counts[0], counts[1], counts[2]


@lru_cache(maxsize=64)
def _build_taylor_quadrature_cached(
    kind: str, tol_key: float, kappa_b_key: float, dim: int = 3
) -> TaylorQuadratureRule:
    """Build and cache a dimension-generic :class:`TaylorQuadratureRule`."""
    d = int(dim)
    if d not in (1, 2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")
    tol = float(tol_key)
    kappa_b = float(kappa_b_key)
    bih_const_c = 0.0

    if d == 1:
        if kind != "yukawa":
            raise ValueError(
                f"1D exponential quadrature supports yukawa only, got kind={kind!r}"
            )
        lam = np.array([0.0], dtype=np.float64)
        s_dec = np.array([kappa_b], dtype=np.float64)
        w_rad = np.array([1.0], dtype=np.float64)
        h_axes: tuple[np.ndarray, ...] = (np.ones(1, dtype=np.int32),)
    elif d == 2:
        if kind in ("laplace", "laplace_2ch"):
            lam, s_dec, w_rad, bih_const_c = _build_laplace_2d_radial_nodes(tol)
        elif kind == "yukawa":
            lam, s_dec, w_rad = _build_yukawa_2d_radial_nodes(tol, kappa_b)
        elif kind == "helmholtz":
            from volumential.fmm.taylor_m2l._helmholtz_exp import (
                build_helmholtz_evanescent_radial_nodes,
            )

            lam, s_dec, w_rad = build_helmholtz_evanescent_radial_nodes(
                tol, kappa_b, dim=2
            )
        else:
            raise ValueError(
                f"2D exponential quadrature supports "
                f"laplace/laplace_2ch/yukawa/helmholtz, "
                f"got {kind!r}"
            )
        ones_h = np.ones(int(lam.size), dtype=np.int32)
        h_axes = (ones_h, ones_h.copy())
    elif kind == "laplace":
        k_int = max(2, min(12, math.ceil(-math.log10(max(tol, 1e-14)))))
        lam_t, w_t, hz_t, hy_t, hx_t = _PRECOMPUTED_LAPLACE_GGQ[k_int]
        lam = np.asarray(lam_t, dtype=np.float64)
        s_dec = lam.copy()
        w_rad = np.asarray(w_t, dtype=np.float64)
        h_axes = (
            np.asarray(hz_t, dtype=np.int32),
            np.asarray(hy_t, dtype=np.int32),
            np.asarray(hx_t, dtype=np.int32),
        )
    elif kind == "yukawa":
        lam, s_dec, w_rad = _build_yukawa_radial_nodes(tol, kappa_b)
        h_axes = _pick_azimuthal_ring_counts(lam, tol)
    elif kind == "helmholtz":
        from volumential.fmm.taylor_m2l._helmholtz_exp import (
            build_helmholtz_evanescent_radial_nodes,
        )

        lam, s_dec, w_rad = build_helmholtz_evanescent_radial_nodes(
            tol, kappa_b, dim=3
        )
        h_axes = _pick_azimuthal_ring_counts(lam, tol)
    elif kind == "biharmonic":
        lam, s_dec, w_rad, bih_const_c = _build_biharmonic_radial_nodes(tol)
        h_axes = _pick_azimuthal_ring_counts(lam, tol)
    elif kind == "biharmonic_smooth":
        from volumential.fmm.taylor_m2l._lifting import (
            build_biharmonic_smooth_radial_nodes,
        )

        lam, s_dec, w_rad, h_axes = build_biharmonic_smooth_radial_nodes(tol)
    else:
        raise ValueError(f"exponential quadrature not supported for kind={kind!r}")

    n_lam = int(lam.size)
    ring_of_list: list[np.ndarray] = []
    ring_starts_list: list[np.ndarray] = []
    phi_list: list[np.ndarray] = []
    cos_phi_list: list[np.ndarray] = []
    sin_phi_list: list[np.ndarray] = []
    d1_list: list[np.ndarray] = []
    cu_list: list[np.ndarray] = []
    su_list: list[np.ndarray] = []
    cv_list: list[np.ndarray] = []
    sv_list: list[np.ndarray] = []
    s_mode_list: list[np.ndarray] = []
    lam_mode_list: list[np.ndarray] = []
    ku_list: list[np.ndarray] = []
    kv_list: list[np.ndarray] = []
    wm_list: list[np.ndarray] = []
    mode_counts: list[int] = []

    for h_arr in h_axes:
        starts = np.zeros(n_lam + 1, dtype=np.int32)
        np.cumsum(h_arr, out=starts[1:])
        n_exp = int(starts[-1])
        mode_counts.append(n_exp)

        if d < 3:
            # In 1D and 2D there is no azimuthal angle (phi = 0, cos=1, sin=0).
            ring_of = np.arange(n_lam, dtype=np.int32)
            phi_m = np.zeros(n_lam, dtype=np.float64)
            cos_p = np.ones(n_lam, dtype=np.float64)
            sin_p = np.zeros(n_lam, dtype=np.float64)
            s_m = s_dec.copy()
            lam_m = lam.copy()
            ku_m = lam.copy() if d == 2 else np.zeros(n_lam, dtype=np.float64)
            kv_m = np.zeros(n_lam, dtype=np.float64)
            w_m = w_rad.copy()
        else:
            ring_of = np.empty(n_exp, dtype=np.int32)
            phi_m = np.empty(n_exp, dtype=np.float64)
            cos_p = np.empty(n_exp, dtype=np.float64)
            sin_p = np.empty(n_exp, dtype=np.float64)
            s_m = np.empty(n_exp, dtype=np.float64)
            lam_m = np.empty(n_exp, dtype=np.float64)
            ku_m = np.empty(n_exp, dtype=np.float64)
            kv_m = np.empty(n_exp, dtype=np.float64)
            w_m = np.empty(n_exp, dtype=np.float64)

            for k in range(n_lam):
                hk = int(h_arr[k])
                i0, i1 = int(starts[k]), int(starts[k + 1])
                alphas = (np.arange(hk, dtype=np.float64) + 0.5) * (
                    math.pi / float(hk)
                )
                c_a = np.cos(alphas)
                s_a = np.sin(alphas)
                ring_of[i0:i1] = k
                phi_m[i0:i1] = alphas
                cos_p[i0:i1] = c_a
                sin_p[i0:i1] = s_a
                s_m[i0:i1] = s_dec[k]
                lam_m[i0:i1] = lam[k]
                ku_m[i0:i1] = lam[k] * c_a
                kv_m[i0:i1] = lam[k] * s_a
                w_m[i0:i1] = w_rad[k] / float(hk)

        ring_of_list.append(ring_of)
        ring_starts_list.append(starts)
        phi_list.append(phi_m)
        cos_phi_list.append(cos_p)
        sin_phi_list.append(sin_p)
        d1_list.append(np.exp(-s_m))
        cu_list.append(np.cos(ku_m))
        su_list.append(np.sin(ku_m))
        cv_list.append(np.cos(kv_m))
        sv_list.append(np.sin(kv_m))
        s_mode_list.append(s_m)
        lam_mode_list.append(lam_m)
        ku_list.append(ku_m)
        kv_list.append(kv_m)
        wm_list.append(w_m)

    for grp in (
        h_axes,
        ring_of_list,
        ring_starts_list,
        phi_list,
        cos_phi_list,
        sin_phi_list,
        d1_list,
        cu_list,
        su_list,
        cv_list,
        sv_list,
        s_mode_list,
        lam_mode_list,
        ku_list,
        kv_list,
        wm_list,
    ):
        for arr in grp:
            arr.setflags(write=False)
    for arr in (lam, s_dec, w_rad):
        arr.setflags(write=False)

    return TaylorQuadratureRule(
        kind=kind,
        tol=tol,
        kappa_b=kappa_b,
        lam=lam,
        s_decay=s_dec,
        rad_weights=w_rad,
        bih_const_c=bih_const_c,
        ring_counts_by_axis=tuple(h_axes),
        ring_of_mode_by_axis=tuple(ring_of_list),
        ring_starts_by_axis=tuple(ring_starts_list),
        phi_mode_by_axis=tuple(phi_list),
        cos_phi_by_axis=tuple(cos_phi_list),
        sin_phi_by_axis=tuple(sin_phi_list),
        d1_step_by_axis=tuple(d1_list),
        cu_step_by_axis=tuple(cu_list),
        su_step_by_axis=tuple(su_list),
        cv_step_by_axis=tuple(cv_list),
        sv_step_by_axis=tuple(sv_list),
        s_mode_by_axis=tuple(s_mode_list),
        lam_mode_by_axis=tuple(lam_mode_list),
        k_u_by_axis=tuple(ku_list),
        k_v_by_axis=tuple(kv_list),
        weight_mode_by_axis=tuple(wm_list),
        mode_counts_by_axis=tuple(mode_counts),
        dim=d,
    )


def build_taylor_quadrature(
    tol: float,
    *,
    kind: str = "laplace",
    kappa_b: float = 0.0,
    dim: int = 3,
) -> TaylorQuadratureRule:
    """Return the cached :class:`TaylorQuadratureRule` for ``(kind, tol,
    kappa_b, dim)``."""
    tol_key = float(f"{float(tol):.6g}")
    kb_f = float(kappa_b)
    if kind == "helmholtz":
        # Preserve full FP64 wavenumber precision and tiny positive kb > 0.
        kb_key = kb_f
    else:
        kb_key = 0.0 if abs(kb_f) < 1e-14 else float(f"{kb_f:.10g}")
    return _build_taylor_quadrature_cached(kind, tol_key, kb_key, int(dim))
