# SPDX-License-Identifier: MIT
"""Cone geometry, canonical List-2 tables, and Taylor M2L quadrature rules."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.taylor_m2l.operators._ggq_tables import (
    _PRECOMPUTED_LAPLACE_GGQ,
)


#: Canonical names of the 6 half-space directional cones in 3D.
CONE_NAMES: tuple[str, ...] = ("+z", "-z", "+y", "-y", "+x", "-x")
CONE_AXIS: tuple[int, ...] = (0, 0, 1, 1, 2, 2)
CONE_SIGN: tuple[int, ...] = (1, -1, 1, -1, 1, -1)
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


def classify_list2_offset(*offset: int) -> int:
    """Classify canonical List-2 offset into a :math:`2d`-cone index ``0..2d-1``."""
    d = len(offset)
    if d not in (1, 2, 3):
        raise ValueError(f"expected 1D, 2D, or 3D offset, got length {d}")
    vals = [int(v) for v in offset]
    m_abs = max(abs(v) for v in vals)
    if m_abs < 2 or m_abs > 3:
        raise ValueError(f"{tuple(vals)} is not a valid {d}D List-2 offset")
    for ax in range(d):
        v = vals[d - 1 - ax]
        if abs(v) >= 2:
            return 2 * ax + (0 if v > 0 else 1)
    raise ValueError(f"{tuple(vals)} is not a valid {d}D List-2 offset")


def offset_to_local_frame(cone_id: int, *offset: int) -> tuple[int, ...]:
    """Map global offset into local cone coordinates with primary axis last."""
    d = len(offset)
    if d not in (1, 2, 3):
        raise ValueError(f"expected 1D, 2D, or 3D offset, got length {d}")
    if not (0 <= cone_id < 2 * d):
        raise ValueError(f"invalid {d}D cone_id={cone_id}")
    vals = [int(v) for v in offset]
    ax, sgn = cone_id // 2, (1 if (cone_id & 1) == 0 else -1)
    # Cyclic shift putting primary axis (d - 1 - ax) last, then apply sign.
    rot = vals[d - ax :] + vals[: d - ax]
    rot[-1] *= sgn
    return tuple(rot)


@lru_cache(maxsize=4)
def canonical_list2_cone_tables(
    dim: int = 3,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, np.ndarray]:
    """Return ``(cone_local_offsets, cone_lut, cid_lut)`` for List-2 offsets."""
    d = int(dim)
    if d not in (1, 2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")
    cone_lists: list[list[tuple[int, ...]]] = [[] for _ in range(2 * d)]
    cone_lut = np.full(7**d, -1, dtype=np.int32)
    cid_lut = np.full(7**d, -1, dtype=np.int32)
    for rev in itertools.product(range(-3, 4), repeat=d):
        off = rev[::-1]
        if max(abs(v) for v in off) < 2:
            continue
        c = classify_list2_offset(*off)
        cid = len(cone_lists[c])
        cone_lists[c].append(offset_to_local_frame(c, *off))
        key = 0
        for v in off:
            key = key * 7 + (v + 3)
        cone_lut[key], cid_lut[key] = c, cid
    cone_offs = tuple(np.ascontiguousarray(lst, np.int32) for lst in cone_lists)
    for arr in (*cone_offs, cone_lut, cid_lut):
        arr.setflags(write=False)
    return cone_offs, cone_lut, cid_lut


def select_taylor_m2l_order(
    tol: float, *, kind: str = "laplace", param_b: float = 0.0, dim: int = 3
) -> int:
    """Select PDE-compressed Cartesian Taylor expansion order for target *tol*."""
    d = int(dim)
    if d not in (1, 2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")
    k = max(2, min(12, math.ceil(-math.log10(max(float(tol), 1e-13)))))
    if d == 1 and kind in ("laplace", "biharmonic"):
        return 4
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
        p_base += math.ceil(1.8 * float(param_b))
    elif kind == "yukawa" and param_b > 0.5:
        p_base += min(4, math.ceil(0.35 * float(param_b)))
    return min(p_base, 24)


@dataclass(frozen=True)
class TaylorQuadratureRule:
    """Directional exponential quadrature rule for 1D, 2D, or 3D kernels."""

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
        return float(sum(self.mode_counts_by_axis)) / max(
            len(self.mode_counts_by_axis), 1
        )


def _composite_gl(edges: list[float], n_per: int) -> tuple[np.ndarray, np.ndarray]:
    """Build composite Gauss--Legendre nodes and weights over panel *edges*."""
    t_gl, w_gl = leggauss(n_per)
    xs = [0.5 * (b - a) * t_gl + 0.5 * (a + b) for a, b in pairwise(edges)]
    ws = [0.5 * (b - a) * w_gl for a, b in pairwise(edges)]
    return np.concatenate(xs), np.concatenate(ws)


def _build_laplace_2d_radial_nodes(
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Construct verified 1D radial nodes ``(lam, s, w, C_const)`` for 2D Laplace."""
    n_dig = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    l_max = max(8.0, -math.log(max(tol, 1e-13)) + 3.5)
    edges = [0.0, 0.5, 2.0, 5.5]
    while edges[-1] < l_max:
        edges.append(min(l_max, edges[-1] + 5.5))
    edges = [e for e in edges if e < l_max] + [l_max]
    lam, w_raw = _composite_gl(edges, max(5, min(16, n_dig + 3)))
    w_eff = w_raw / lam
    return (
        lam,
        lam.copy(),
        w_eff,
        _EULER_GAMMA + math.log(l_max) - float(np.sum(w_eff)),
    )


def _build_yukawa_2d_radial_nodes(
    tol: float, kappa_b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct verified 1D radial nodes ``(lam, s, w)`` for 2D Yukawa."""
    kb = float(kappa_b)
    s_max = kb + max(3.0, -math.log(max(tol, 1e-13)) + 4.5)
    u_max = math.acosh(max(s_max / kb, 1.0 + 1e-15))
    n_dig = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    edges, u = [0.0], 0.0
    while u < u_max - 1e-12:
        u = min(u_max, u + 1.5, math.asinh(math.sinh(u) + 2.5 / kb))
        edges.append(u)
    u_arr, w_eff = _composite_gl(edges, max(6, min(18, n_dig + 4)))
    return kb * np.sinh(u_arr), kb * np.cosh(u_arr), w_eff


def _build_yukawa_radial_nodes(
    tol: float, kappa_b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct verified radial nodes ``(lam, s, w)`` for 3D Yukawa."""
    s_max = max(float(kappa_b) + 2.0, -math.log(max(tol, 1e-13)) + 2.5)
    lam_max = math.sqrt(max(s_max * s_max - kappa_b * kappa_b, 1.0))
    n_dig = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    edges, cur, step = [0.0], 0.0, min(1.5, lam_max / 3.0)
    while cur < lam_max - 1e-12:
        cur = min(lam_max, cur + step)
        edges.append(cur)
        step = min(step * 1.6, 5.0)
    lam, w_raw = _composite_gl(edges, max(5, min(14, n_dig + 2)))
    s_dec = np.sqrt(lam * lam + kappa_b * kappa_b)
    return lam, s_dec, w_raw * (lam / s_dec)


def _build_biharmonic_radial_nodes(
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Construct verified radial nodes ``(lam, s, w_bih, C_const)`` for 3D Biharm."""
    n_dig = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    l_max = max(10.0, -math.log(max(tol, 1e-13)) + 4.0)
    edges = [0.0, 1.5, 4.5, 10.0]
    while edges[-1] < l_max:
        edges.append(min(l_max, edges[-1] + 6.5))
    edges = [e for e in edges if e < l_max] + [l_max]
    lam, w_raw = _composite_gl(edges, max(6, min(16, n_dig + 4)))
    w_l2 = w_raw / (lam * lam)
    return lam, lam.copy(), -w_l2, (1.0 / l_max) + float(np.sum(w_l2))


def _pick_azimuthal_ring_counts(
    lam: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose half-circle azimuthal ring counts ``(Hz, Hy, Hx)``."""
    margin = 1.6 + 0.45 * max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    c = [
        np.maximum(2, np.ceil(0.69 * lam * r_m + margin).astype(np.int32))
        for r_m in (math.sqrt(32.0), math.sqrt(20.0), math.sqrt(8.0))
    ]
    return c[0], c[1], c[2]


@lru_cache(maxsize=64)
def _build_taylor_quadrature_cached(
    kind: str, tol_key: float, kappa_b_key: float, dim: int = 3
) -> TaylorQuadratureRule:
    """Build and cache a dimension-generic :class:`TaylorQuadratureRule`."""
    d, tol, kb, bih_c = int(dim), float(tol_key), float(kappa_b_key), 0.0
    if d not in (1, 2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 1, 2, or 3")
    if d == 1:
        if kind != "yukawa":
            raise ValueError(
                f"1D exponential quadrature supports yukawa only, got kind={kind!r}"
            )
        lam, s_dec, w_rad = (np.array([0.0]), np.array([kb]), np.array([1.0]))
        h_axes: tuple[np.ndarray, ...] = (np.ones(1, dtype=np.int32),)
    elif d == 2:
        if kind in ("laplace", "laplace_2ch"):
            lam, s_dec, w_rad, bih_c = _build_laplace_2d_radial_nodes(tol)
        elif kind == "yukawa":
            lam, s_dec, w_rad = _build_yukawa_2d_radial_nodes(tol, kb)
        elif kind == "helmholtz":
            from volumential.fmm.taylor_m2l._helmholtz_exp import (
                build_helmholtz_evanescent_radial_nodes,
            )

            lam, s_dec, w_rad = build_helmholtz_evanescent_radial_nodes(
                tol, kb, dim=2
            )
        else:
            raise ValueError(f"2D exponential quadrature unsupported for {kind!r}")
        ones_h = np.ones(int(lam.size), dtype=np.int32)
        h_axes = (ones_h, ones_h.copy())
    elif kind == "laplace":
        k_i = max(2, min(12, math.ceil(-math.log10(max(tol, 1e-14)))))
        lam_t, w_t, hz_t, hy_t, hx_t = _PRECOMPUTED_LAPLACE_GGQ[k_i]
        lam = np.asarray(lam_t, dtype=np.float64)
        s_dec, w_rad = lam.copy(), np.asarray(w_t, dtype=np.float64)
        h_axes = tuple(np.asarray(x, dtype=np.int32) for x in (hz_t, hy_t, hx_t))
    elif kind == "yukawa":
        lam, s_dec, w_rad = _build_yukawa_radial_nodes(tol, kb)
        h_axes = _pick_azimuthal_ring_counts(lam, tol)
    elif kind == "helmholtz":
        from volumential.fmm.taylor_m2l._helmholtz_exp import (
            build_helmholtz_evanescent_radial_nodes,
        )

        lam, s_dec, w_rad = build_helmholtz_evanescent_radial_nodes(tol, kb, dim=3)
        h_axes = _pick_azimuthal_ring_counts(lam, tol)
    elif kind == "biharmonic":
        lam, s_dec, w_rad, bih_c = _build_biharmonic_radial_nodes(tol)
        h_axes = _pick_azimuthal_ring_counts(lam, tol)
    elif kind == "biharmonic_smooth":
        from volumential.fmm.taylor_m2l._lifting import (
            build_biharmonic_smooth_radial_nodes,
        )

        lam, s_dec, w_rad, h_axes = build_biharmonic_smooth_radial_nodes(tol)
    else:
        raise ValueError(f"exponential quadrature not supported for kind={kind!r}")

    n_lam = int(lam.size)
    cols: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "ring_of",
            "starts",
            "phi",
            "c_phi",
            "s_phi",
            "d1",
            "cu",
            "su",
            "cv",
            "sv",
            "s_m",
            "lam_m",
            "ku",
            "kv",
            "wm",
        )
    }
    mode_counts: list[int] = []
    for h_arr in h_axes:
        starts = np.zeros(n_lam + 1, dtype=np.int32)
        np.cumsum(h_arr, out=starts[1:])
        n_exp = int(starts[-1])
        mode_counts.append(n_exp)
        if d < 3:
            ring_of = np.arange(n_lam, dtype=np.int32)
            phi_m = np.zeros(n_lam, dtype=np.float64)
            cos_p, sin_p = np.ones(n_lam, np.float64), np.zeros(n_lam, np.float64)
            s_m, lam_m = s_dec.copy(), lam.copy()
            ku_m = lam.copy() if d == 2 else np.zeros(n_lam, np.float64)
            kv_m, w_m = np.zeros(n_lam, np.float64), w_rad.copy()
        else:
            ring_of = np.repeat(np.arange(n_lam, dtype=np.int32), h_arr)
            phi_m = np.concatenate(
                [
                    (np.arange(int(hk), dtype=np.float64) + 0.5)
                    * (math.pi / int(hk))
                    for hk in h_arr
                ]
            )
            cos_p, sin_p = np.cos(phi_m), np.sin(phi_m)
            s_m, lam_m = s_dec[ring_of], lam[ring_of]
            ku_m, kv_m = lam_m * cos_p, lam_m * sin_p
            w_m = (w_rad / h_arr.astype(np.float64))[ring_of]
        for k, v in (
            ("ring_of", ring_of),
            ("starts", starts),
            ("phi", phi_m),
            ("c_phi", cos_p),
            ("s_phi", sin_p),
            ("d1", np.exp(-s_m)),
            ("cu", np.cos(ku_m)),
            ("su", np.sin(ku_m)),
            ("cv", np.cos(kv_m)),
            ("sv", np.sin(kv_m)),
            ("s_m", s_m),
            ("lam_m", lam_m),
            ("ku", ku_m),
            ("kv", kv_m),
            ("wm", w_m),
        ):
            v.setflags(write=False)
            cols[k].append(v)

    for arr in (*h_axes, lam, s_dec, w_rad):
        arr.setflags(write=False)

    return TaylorQuadratureRule(
        kind=kind,
        tol=tol,
        kappa_b=kb,
        lam=lam,
        s_decay=s_dec,
        rad_weights=w_rad,
        bih_const_c=bih_c,
        ring_counts_by_axis=tuple(h_axes),
        ring_of_mode_by_axis=tuple(cols["ring_of"]),
        ring_starts_by_axis=tuple(cols["starts"]),
        phi_mode_by_axis=tuple(cols["phi"]),
        cos_phi_by_axis=tuple(cols["c_phi"]),
        sin_phi_by_axis=tuple(cols["s_phi"]),
        d1_step_by_axis=tuple(cols["d1"]),
        cu_step_by_axis=tuple(cols["cu"]),
        su_step_by_axis=tuple(cols["su"]),
        cv_step_by_axis=tuple(cols["cv"]),
        sv_step_by_axis=tuple(cols["sv"]),
        s_mode_by_axis=tuple(cols["s_m"]),
        lam_mode_by_axis=tuple(cols["lam_m"]),
        k_u_by_axis=tuple(cols["ku"]),
        k_v_by_axis=tuple(cols["kv"]),
        weight_mode_by_axis=tuple(cols["wm"]),
        mode_counts_by_axis=tuple(mode_counts),
        dim=d,
    )


def build_taylor_quadrature(
    tol: float, *, kind: str = "laplace", kappa_b: float = 0.0, dim: int = 3
) -> TaylorQuadratureRule:
    """Return the cached :class:`TaylorQuadratureRule`."""
    kb_f = float(kappa_b)
    kb_k = (
        kb_f
        if kind == "helmholtz"
        else (0.0 if abs(kb_f) < 1e-14 else float(f"{kb_f:.10g}"))
    )
    return _build_taylor_quadrature_cached(
        kind, float(f"{float(tol):.6g}"), kb_k, int(dim)
    )
