# SPDX-License-Identifier: MIT
"""Six-cone List-2 partitioning and Laplace/Yukawa exponential M2L quadrature."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import j0, jv, roots_legendre

from volumential.fmm.exp_m2l._ggq_high import _PRECOMPUTED_LAPLACE_GGQ_HIGH
from volumential.fmm.exp_m2l._ggq_low import _PRECOMPUTED_LAPLACE_GGQ_LOW


#: Canonical names of the 6 half-space directional cones.
CONE_NAMES: tuple[str, ...] = ("+z", "-z", "+y", "-y", "+x", "-x")

# Axis-pair index for each of the 6 cones: 0 -> ±z, 1 -> ±y, 2 -> ±x.
_CONE_AXIS: tuple[int, ...] = (0, 0, 1, 1, 2, 2)
# Sign (+1 or -1) of the primary axis displacement for each cone.
_CONE_SIGN: tuple[int, ...] = (1, -1, 1, -1, 1, -1)

# Precomputed optimal generalized Gaussian radial quadrature (lam, w) and
# half-circle azimuthal ring counts (Hz, Hy, Hx) for 3D Laplace across
# tol = 10^(-k) for k in 2..12. Verified < tol on all corners of all 316
# canonical List-2 displacement boxes.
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


def classify_list2_offset(dx: int, dy: int, dz: int) -> int:
    """Map a 3D List-2 box displacement ``(dx, dy, dz)`` to its cone ID in ``0..5``.

    Uses the disjoint hierarchical Cheng--Greengard--Rokhlin (1999) 6-cone
    partition:

    - ``0`` (``+z``): ``dz >= 2``
    - ``1`` (``-z``): ``dz <= -2``
    - ``2`` (``+y``): ``|dz| <= 1`` and ``dy >= 2``
    - ``3`` (``-y``): ``|dz| <= 1`` and ``dy <= -2``
    - ``4`` (``+x``): ``|dz| <= 1``, ``|dy| <= 1``, and ``dx >= 2``
    - ``5`` (``-x``): ``|dz| <= 1``, ``|dy| <= 1``, and ``dx <= -2``

    Parameters
    ----------
    dx, dy, dz:
        Integer coordinate difference ``coord[tgt] - coord[src]`` in
        ``{-3, ..., 3}`` with ``max(|dx|, |dy|, |dz|) >= 2``.

    Returns
    -------
    int
        Cone index in ``0..5`` indexing
        :data:`~volumential.fmm.exp_m2l.quadrature.CONE_NAMES`.
    """
    if dz >= 2:
        return 0
    if dz <= -2:
        return 1
    if dy >= 2:
        return 2
    if dy <= -2:
        return 3
    if dx >= 2:
        return 4
    if dx <= -2:
        return 5
    raise ValueError(
        f"offset ({dx}, {dy}, {dz}) is not well-separated "
        "(List 2 requires max|d| >= 2)"
    )


def _offset_to_local_frame(
    dx: int, dy: int, dz: int, cone_id: int
) -> tuple[int, int, int]:
    """Rotate integer List-2 offset ``(dx, dy, dz)`` into ``(du, dv, dd)`` with ``dd
    >= 2``.

    Uses cyclic right-handed axis permutations:
    - ``±z``: ``(u, v, d) = (x, y, ±z)``
    - ``±y``: ``(u, v, d) = (z, x, ±y)``
    - ``±x``: ``(u, v, d) = (y, z, ±x)``
    """
    if cone_id == 0:
        return dx, dy, dz
    if cone_id == 1:
        return dx, dy, -dz
    if cone_id == 2:
        return dz, dx, dy
    if cone_id == 3:
        return dz, dx, -dy
    if cone_id == 4:
        return dy, dz, dx
    if cone_id == 5:
        return dy, dz, -dx
    raise ValueError(f"invalid cone_id={cone_id!r}")


@lru_cache(maxsize=1)
def canonical_list2_cone_tables() -> tuple[
    tuple[np.ndarray, ...], np.ndarray, np.ndarray
]:
    """Build canonical 6-cone offset tables and direct 343-entry lookup tables.

    Returns
    -------
    tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]
        ``(cone_local_offsets, cone_id_lut, local_cid_lut)`` where:

        - ``cone_local_offsets[d]`` has shape ``(n_cids[d], 3)`` storing
          local-frame integer offsets ``(du, dv, dd)`` with ``dd in {2, 3}``;
        - ``cone_id_lut`` has shape ``(343,)`` mapping packed
          ``((dx+3)*7 + (dy+3))*7 + (dz+3)`` to cone ID ``0..5`` (``-1`` if not List
          2);
        - ``local_cid_lut`` has shape ``(343,)`` mapping the same packed key to
          the offset index inside ``cone_local_offsets[cone_id]`` (``-1`` if not List
          2).
    """
    cone_lists: list[list[tuple[int, int, int]]] = [[] for _ in range(6)]
    cone_lut = np.full(343, -1, dtype=np.int32)
    cid_lut = np.full(343, -1, dtype=np.int32)

    for dx in range(-3, 4):
        for dy in range(-3, 4):
            for dz in range(-3, 4):
                if max(abs(dx), abs(dy), abs(dz)) < 2:
                    continue
                cone = classify_list2_offset(dx, dy, dz)
                local_off = _offset_to_local_frame(dx, dy, dz, cone)
                key = ((dx + 3) * 7 + (dy + 3)) * 7 + (dz + 3)
                cone_lut[key] = cone
                cid_lut[key] = len(cone_lists[cone])
                cone_lists[cone].append(local_off)

    cone_arrays = tuple(
        np.ascontiguousarray(lst, dtype=np.int32) for lst in cone_lists
    )
    return cone_arrays, cone_lut, cid_lut


@dataclass(frozen=True)
class ExpM2LQuadratureRule:
    """Discretized 6-directional exponential M2L quadrature rule on a unit box.

    Stores radial decay nodes :math:`s_k = t_k + \\gamma` (with
    :math:`\\gamma = \\kappa b \\ge 0`), tangential wavenumbers
    :math:`k_{\\perp,k} = \\sqrt{s_k^2 - \\gamma^2}`, radial quadrature weights
    :math:`w_k`, per-axis-pair half-circle azimuthal ring counts
    :math:`H_k^{(a)}` (exploiting real-kernel conjugate symmetry), flattened
    exponential mode coordinates, and precomputed complex phase-shift tables
    for all 6 cones.
    """

    tol: float
    kappa_b: float
    n_lam: int
    s_nodes: np.ndarray
    k_tan_nodes: np.ndarray
    weights: np.ndarray
    n_phi_half_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    mode_counts_by_axis: tuple[int, int, int]
    ring_of_mode_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    ring_starts_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    s_mode_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    k_u_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    k_v_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    alpha_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    weight_mode_by_axis: tuple[np.ndarray, np.ndarray, np.ndarray]
    shift_re_by_cone: tuple[np.ndarray, ...]
    shift_im_by_cone: tuple[np.ndarray, ...]

    @property
    def avg_mode_count(self) -> float:
        """Return average exponential mode count :math:`S_e` across the 6 cones."""
        return float(sum(self.mode_counts_by_axis)) / 3.0

    @property
    def max_mode_count(self) -> int:
        """Return maximum exponential mode count across the 6 cones."""
        return int(max(self.mode_counts_by_axis))

    def eval_greens_approx(
        self, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, cone_id: int
    ) -> np.ndarray:
        """Evaluate the directional exponential Green's approximation at offsets.

        Parameters
        ----------
        dx, dy, dz:
            1D arrays of dimensionless point differences ``(x_t - x_s) / b``
            lying inside cone *cone_id*.
        cone_id:
            Cone index in ``0..5`` (``+z, -z, +y, -y, +x, -x``).

        Returns
        -------
        np.ndarray
            Approximation to :math:`e^{-\\kappa_b r} / r` at each point.
        """
        ax = _CONE_AXIS[cone_id]
        if cone_id == 0:
            u, v, d = dx, dy, dz
        elif cone_id == 1:
            u, v, d = dx, dy, -dz
        elif cone_id == 2:
            u, v, d = dz, dx, dy
        elif cone_id == 3:
            u, v, d = dz, dx, -dy
        elif cone_id == 4:
            u, v, d = dy, dz, dx
        elif cone_id == 5:
            u, v, d = dy, dz, -dx
        else:
            raise ValueError(f"invalid cone_id={cone_id!r}")

        s_m = self.s_mode_by_axis[ax]
        ku = self.k_u_by_axis[ax]
        kv = self.k_v_by_axis[ax]
        wm = self.weight_mode_by_axis[ax]
        return (
            np.exp(-d[:, None] * s_m[None, :])
            * np.cos(u[:, None] * ku[None, :] + v[:, None] * kv[None, :])
        ) @ wm


def _build_yukawa_radial_rule(
    tol: float, kappa_b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute verified radial quadrature ``(s_nodes, k_tan_nodes, weights)`` for
    Yukawa.
    """
    gamma = float(kappa_b)
    rmax = 4.0 * math.sqrt(2.0)
    bdy_z = np.concatenate(
        [
            np.ones(36),
            np.linspace(1.0, 4.0, 20),
            np.full(24, 4.0),
            np.linspace(1.0, 4.0, 20),
        ]
    )
    bdy_rho = np.concatenate(
        [
            np.linspace(0.0, rmax, 36),
            np.full(20, rmax),
            np.linspace(0.0, rmax, 24),
            np.zeros(20),
        ]
    )
    bdy_r = np.sqrt(bdy_z * bdy_z + bdy_rho * bdy_rho)
    exact = np.exp(-gamma * bdy_r) / bdy_r

    t_max = math.log(12.0 / tol) + 3.0
    # Split [0, t_max] into 2 panels (finer near t=0 when gamma is large)
    t_split = min(0.5 * t_max, max(1.0, 4.0 / max(gamma, 1.0)))

    for n_tot in range(10, 128, 2):
        n1 = max(4, n_tot // 3)
        n2 = n_tot - n1
        x1, w1 = roots_legendre(n1)
        x2, w2 = roots_legendre(n2)
        t1 = 0.5 * t_split * (x1 + 1.0)
        wt1 = 0.5 * t_split * w1
        t2 = 0.5 * (t_max - t_split) * x2 + 0.5 * (t_max + t_split)
        wt2 = 0.5 * (t_max - t_split) * w2
        t_nodes = np.concatenate([t1, t2])
        w_nodes = np.concatenate([wt1, wt2])
        s_nodes = t_nodes + gamma
        k_tan = np.sqrt(np.maximum(t_nodes * (t_nodes + 2.0 * gamma), 0.0))
        approx = (
            np.exp(-bdy_z[:, None] * s_nodes[None, :])
            * j0(bdy_rho[:, None] * k_tan[None, :])
        ) @ w_nodes
        err = float(np.max(np.abs(approx - exact) / np.maximum(exact, 1e-300)))
        if err < 0.5 * tol:
            return (
                np.ascontiguousarray(s_nodes, dtype=np.float64),
                np.ascontiguousarray(k_tan, dtype=np.float64),
                np.ascontiguousarray(w_nodes, dtype=np.float64),
            )

    # Fallback: high-order 2-panel Gauss-Legendre
    x1, w1 = roots_legendre(48)
    x2, w2 = roots_legendre(80)
    t_nodes = np.concatenate(
        [
            0.5 * t_split * (x1 + 1.0),
            0.5 * (t_max - t_split) * x2 + 0.5 * (t_max + t_split),
        ]
    )
    w_nodes = np.concatenate([0.5 * t_split * w1, 0.5 * (t_max - t_split) * w2])
    s_nodes = t_nodes + gamma
    k_tan = np.sqrt(np.maximum(t_nodes * (t_nodes + 2.0 * gamma), 0.0))
    return (
        np.ascontiguousarray(s_nodes, dtype=np.float64),
        np.ascontiguousarray(k_tan, dtype=np.float64),
        np.ascontiguousarray(w_nodes, dtype=np.float64),
    )


def _pick_azimuthal_rings_yukawa(
    s_nodes: np.ndarray,
    k_tan: np.ndarray,
    weights: np.ndarray,
    tol: float,
    kappa_b: float,
    rho_max: float,
) -> np.ndarray:
    """Select minimal half-circle trapezoidal ring counts ``H_k`` for Yukawa."""
    gamma = float(kappa_b)
    n_lam = int(s_nodes.size)
    rgrid = np.linspace(0.2, rho_max, 28)
    r3 = np.sqrt(1.0 + rgrid * rgrid)
    inv_exact = r3 * np.exp(gamma * r3)
    hs = np.empty(n_lam, dtype=np.int32)
    thresh = 0.25 * tol / math.sqrt(max(n_lam, 1))
    for i in range(n_lam):
        sk = float(s_nodes[i])
        kk = float(k_tan[i])
        wk = float(weights[i])
        decay = math.exp(-sk)
        chosen = 96
        for h_val in range(1, 140):
            m_val = 2 * h_val
            # Avoid landing near an isolated zero of J_M by scanning rgrid
            err = (
                2.0
                * wk
                * decay
                * float(np.max(np.abs(jv(m_val, kk * rgrid)) * inv_exact))
            )
            if err < thresh:
                chosen = h_val
                break
        hs[i] = chosen
    # Enforce monotone non-decreasing ring counts for numerical safety
    return np.maximum.accumulate(hs)


@lru_cache(maxsize=64)
def _build_exp_m2l_quadrature_cached(
    tol_key: float, kappa_b_key: float
) -> ExpM2LQuadratureRule:
    """Cached implementation of :func:`build_exp_m2l_quadrature`."""
    tol = float(tol_key)
    gamma = float(kappa_b_key)

    if gamma == 0.0:
        exp_k = math.ceil(-math.log10(tol) - 1e-12)
        exp_k = max(2, min(12, exp_k))
        lam_t, w_t, hz_t, hy_t, hx_t = _PRECOMPUTED_LAPLACE_GGQ[exp_k]
        s_nodes = np.asarray(lam_t, dtype=np.float64)
        k_tan = s_nodes.copy()
        weights = np.asarray(w_t, dtype=np.float64)
        h_by_ax = (
            np.asarray(hz_t, dtype=np.int32),
            np.asarray(hy_t, dtype=np.int32),
            np.asarray(hx_t, dtype=np.int32),
        )
    else:
        s_nodes, k_tan, weights = _build_yukawa_radial_rule(tol, gamma)
        h_by_ax = (
            _pick_azimuthal_rings_yukawa(
                s_nodes, k_tan, weights, tol, gamma, 4.0 * math.sqrt(2.0)
            ),
            _pick_azimuthal_rings_yukawa(
                s_nodes, k_tan, weights, tol, gamma, math.sqrt(20.0)
            ),
            _pick_azimuthal_rings_yukawa(
                s_nodes, k_tan, weights, tol, gamma, 2.0 * math.sqrt(2.0)
            ),
        )

    n_lam = int(s_nodes.size)
    mode_counts: list[int] = []
    ring_of_mode: list[np.ndarray] = []
    ring_starts: list[np.ndarray] = []
    s_mode: list[np.ndarray] = []
    k_u: list[np.ndarray] = []
    k_v: list[np.ndarray] = []
    alpha_ax: list[np.ndarray] = []
    w_mode: list[np.ndarray] = []

    for ax in range(3):
        hs = h_by_ax[ax]
        starts = np.zeros(n_lam + 1, dtype=np.int32)
        np.cumsum(hs, out=starts[1:])
        n_exp = int(starts[-1])
        mode_counts.append(n_exp)
        ring_starts.append(starts)

        rm = np.empty(n_exp, dtype=np.int32)
        sm = np.empty(n_exp, dtype=np.float64)
        ku_a = np.empty(n_exp, dtype=np.float64)
        kv_a = np.empty(n_exp, dtype=np.float64)
        al_a = np.empty(n_exp, dtype=np.float64)
        wm_a = np.empty(n_exp, dtype=np.float64)
        for j in range(n_lam):
            p0, p1 = int(starts[j]), int(starts[j + 1])
            hj = int(hs[j])
            angs = math.pi * (np.arange(hj, dtype=np.float64) + 0.5) / hj
            rm[p0:p1] = j
            sm[p0:p1] = s_nodes[j]
            al_a[p0:p1] = angs
            ku_a[p0:p1] = k_tan[j] * np.cos(angs)
            kv_a[p0:p1] = k_tan[j] * np.sin(angs)
            # Half-circle conjugate symmetry: (2 / (2*H)) * Re(...) = (1/H) * Re(...)
            wm_a[p0:p1] = weights[j] / float(hj)

        ring_of_mode.append(rm)
        s_mode.append(sm)
        k_u.append(ku_a)
        k_v.append(kv_a)
        alpha_ax.append(al_a)
        w_mode.append(wm_a)

    cone_offsets, _, _ = canonical_list2_cone_tables()
    shift_re_list: list[np.ndarray] = []
    shift_im_list: list[np.ndarray] = []
    for cone_id in range(6):
        ax = _CONE_AXIS[cone_id]
        offs = cone_offsets[cone_id].astype(np.float64)
        du = offs[:, 0:1]
        dv = offs[:, 1:2]
        dd = offs[:, 2:3]
        decay = np.exp(-dd * s_mode[ax][None, :])
        phase = du * k_u[ax][None, :] + dv * k_v[ax][None, :]
        shift_re_list.append(
            np.ascontiguousarray(decay * np.cos(phase), dtype=np.float64)
        )
        shift_im_list.append(
            np.ascontiguousarray(decay * np.sin(phase), dtype=np.float64)
        )

    for arr in (
        s_nodes,
        k_tan,
        weights,
        *ring_of_mode,
        *ring_starts,
        *s_mode,
        *k_u,
        *k_v,
        *alpha_ax,
        *w_mode,
        *shift_re_list,
        *shift_im_list,
    ):
        arr.setflags(write=False)

    return ExpM2LQuadratureRule(
        tol=tol,
        kappa_b=gamma,
        n_lam=n_lam,
        s_nodes=s_nodes,
        k_tan_nodes=k_tan,
        weights=weights,
        n_phi_half_by_axis=h_by_ax,
        mode_counts_by_axis=(mode_counts[0], mode_counts[1], mode_counts[2]),
        ring_of_mode_by_axis=(ring_of_mode[0], ring_of_mode[1], ring_of_mode[2]),
        ring_starts_by_axis=(ring_starts[0], ring_starts[1], ring_starts[2]),
        s_mode_by_axis=(s_mode[0], s_mode[1], s_mode[2]),
        k_u_by_axis=(k_u[0], k_u[1], k_u[2]),
        k_v_by_axis=(k_v[0], k_v[1], k_v[2]),
        alpha_by_axis=(alpha_ax[0], alpha_ax[1], alpha_ax[2]),
        weight_mode_by_axis=(w_mode[0], w_mode[1], w_mode[2]),
        shift_re_by_cone=tuple(shift_re_list),
        shift_im_by_cone=tuple(shift_im_list),
    )


def build_exp_m2l_quadrature(
    tol: float, *, kappa_b: float = 0.0
) -> ExpM2LQuadratureRule:
    """Build or retrieve the 6-directional exponential quadrature rule for *tol*.

    Parameters
    ----------
    tol:
        Target relative Green's function tolerance in ``(0, 0.1]``
        (e.g. ``1e-3``, ``1e-6``, ``1e-9``, ``1e-12``).
    kappa_b:
        Dimensionless Yukawa screening parameter :math:`\\kappa b \\ge 0`
        (``0.0`` for 3D Laplace).

    Returns
    -------
    ExpM2LQuadratureRule
        Verified 6-directional exponential quadrature rule.
    """
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {tol!r}")
    gamma = float(kappa_b)
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"kappa_b must be non-negative and finite, got {kappa_b!r}")
    gamma_key = 0.0 if gamma == 0.0 else float(f"{gamma:.12g}")
    return _build_exp_m2l_quadrature_cached(tol_f, gamma_key)


def select_exp_m2l_order(tol: float, *, kappa_b: float = 0.0) -> int:
    """Select spherical-harmonic expansion order :math:`p` achieving relative error
    ``< tol``.

    Calibrated to the measured 3D cubic-box List-2 multipole/local convergence
    rate (~``0.525``--``0.577`` per harmonic degree across ``tol = 1e-2 .. 1e-12``,
    capped at ``p = 36`` so ``(p + 1)^2 = 1369`` stays within the compiled SH
    buckets while reaching ``< 1e-12`` on order-16 volume grids).

    Notes
    -----
    The ``0.525`` geometric base (giving ``p = 16, 19, 23, 27, 30, 34, 36`` for
    ``tol = 1e-6 .. 1e-12``) is intentionally tighter than the older heuristic
    ``0.305`` rate (which picked ``p = 22`` at ``1e-11`` and ``p = 24`` at
    ``1e-12``): on resolved 3D ``8^3`` volume grids, ``p = 22`` yields
    ``~1.5e-10`` L2 / ``~1.9e-9`` Linf far-field error (missing ``1e-11``) and
    ``p = 24`` yields ``~4.8e-11`` L2 / ``~7.5e-10`` Linf (missing ``1e-12``),
    whereas the calibrated orders satisfy both L2 and Linf ``< tol`` with margin.
    """
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {tol!r}")
    # Measured 3D volume FMM List-2 error scales as ~0.02 * (0.525)^p across
    # p = 4..36 (1e-2->4, 1e-3->5, 1e-4->9, 1e-5->12, 1e-6->16, 1e-7->19,
    # 1e-8->23, 1e-9->27, 1e-10->30, 1e-11->34, 1e-12->36).
    base_p = math.ceil(math.log(50.0 * tol_f) / math.log(0.525))
    extra = math.ceil(0.35 * max(0.0, float(kappa_b)))
    return max(4, min(36, base_p + extra))
