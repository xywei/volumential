# SPDX-License-Identifier: MIT
"""Non-classical 3D PDE kernel specs, factories, and a priori error bounds."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation


DEFAULT_ANISOTROPIC_EIGENVALUES: tuple[float, float, float] = (1.0, 4.0, 9.0)
DEFAULT_ADVECTION_DRIFT: tuple[float, float, float] = (1.2, -0.8, 1.5)
DEFAULT_MODIFIED_BIHARMONIC_KAPPA: float = 2.0
DEFAULT_NAVIER_MU: float = 1.0
DEFAULT_NAVIER_NU: float = 0.3

_ISOTROPIC_MAC_RATIO: float = 4.0 / math.sqrt(3.0)
_UNIT_CORNERS: np.ndarray = np.array(
    list(itertools.product((-0.5, 0.5), repeat=3)), dtype=np.float64
)
_BIH_TERMS: dict[tuple[int, int, int], float] = {
    (4, 0, 0): 1.0, (0, 4, 0): 1.0, (0, 0, 4): 1.0,
    (2, 2, 0): 2.0, (2, 0, 2): 2.0, (0, 2, 2): 2.0,
}


def _default_rotation_3d() -> np.ndarray:
    """Return a deterministic non-axis-aligned proper rotation in SO(3)."""
    rot = Rotation.from_euler("ZYX", (0.7, 0.6, 0.5)).as_matrix()
    return np.ascontiguousarray(rot, dtype=np.float64)


def _metric_norm(vec: np.ndarray, metric_inv: np.ndarray | None) -> float:
    """Return Euclidean or ``metric_inv``-weighted norm of 3-vector *vec*."""
    return (
        float(np.linalg.norm(vec)) if metric_inv is None
        else math.sqrt(float(vec @ metric_inv @ vec))
    )


@dataclass(frozen=True)
class NonClassicalPDESpec:
    """Descriptor for a constant-coefficient 3D non-classical PDE and kernel."""

    name: str
    pde_order: int
    n_components: int
    is_homogeneous: bool
    homogeneity_power: int
    is_self_adjoint: bool
    kernel_eval: Callable[[np.ndarray], np.ndarray]
    pde_terms_phys: dict[tuple[int, int, int], float] | None = None
    metric_inv: np.ndarray | None = None
    mac_ratio: float = _ISOTROPIC_MAC_RATIO
    mu: float = DEFAULT_NAVIER_MU
    nu: float = DEFAULT_NAVIER_NU
    is_isotropic: bool = False
    metadata: dict[str, Any] | None = None

    def is_inversion_symmetric(self) -> bool:
        """Return whether the PDE and kernel are inversion-symmetric."""
        even = self.pde_terms_phys is not None and all(
            (sum(b) & 1) == 0 for b in self.pde_terms_phys
        )
        return self.is_self_adjoint and (self.is_isotropic or even)

    def box_circumradius_metric(self) -> float:
        """Return the unit-box circumradius in the PDE metric."""
        if self.metric_inv is None:
            return 0.5 * math.sqrt(3.0)
        q = np.sum((_UNIT_CORNERS @ self.metric_inv) * _UNIT_CORNERS, axis=1)
        return float(np.sqrt(np.max(q)))

    def is_well_separated(self, offset: np.ndarray) -> bool:
        """Return whether integer displacement *offset* is admissible."""
        off = np.asarray(offset, dtype=np.float64)
        return float(np.max(np.abs(off))) >= 2.0 and (
            self.metric_inv is None or _metric_norm(off, self.metric_inv)
            >= self.mac_ratio * self.box_circumradius_metric() - 1e-12
        )

    def tightest_admissible_offset(self) -> np.ndarray:
        """Return the closest admissible integer List-2 offset."""
        if self.metric_inv is None:
            return np.array([2.0, 0.0, 0.0], dtype=np.float64)
        r_a = self.box_circumradius_metric()
        emin = float(np.min(np.linalg.eigvalsh(self.metric_inv)))
        k = max(3, math.ceil(self.mac_ratio * r_a / math.sqrt(emin)) + 2)
        thresh = self.mac_ratio * r_a - 1e-12
        g2 = np.mgrid[-k : k + 1, -k : k + 1].reshape(2, -1).T.astype(np.float64)
        best_d, best_off = math.inf, np.array([2.0, 0.0, 0.0], dtype=np.float64)
        slab = np.empty((len(g2), 3), dtype=np.float64)
        slab[:, 1:] = g2
        for ix in range(-k, k + 1):
            slab[:, 0] = float(ix)
            da = np.sqrt(np.sum((slab @ self.metric_inv) * slab, axis=1))
            ok = (np.max(np.abs(slab), axis=1) >= 2.0) & (da >= thresh)
            if np.any(ok):
                idx = int(np.argmin(da[ok]))
                d_val = float(da[ok][idx])
                if d_val < best_d:
                    best_d, best_off = d_val, slab[ok][idx].copy()
        return best_off

    def analytic_singularity_distance(
        self, offset: Sequence[float] | np.ndarray
    ) -> tuple[float, float]:
        """Return ``(d_sing_exact, d_sing_metric_lower)`` for *offset*."""
        off = np.asarray(offset, dtype=np.float64)
        r_a, m_inv = self.box_circumradius_metric(), self.metric_inv
        d_low = max(_metric_norm(off, m_inv) - r_a, 1e-12)
        if m_inv is None:
            d_ex = float(np.linalg.norm(off - np.clip(off, -0.5, 0.5)))
            return max(d_ex, d_low), d_low

        def _obj(u: np.ndarray) -> tuple[float, np.ndarray]:
            """Quadratic metric distance and gradient on the unit cube."""
            diff = off - u
            mv = m_inv @ diff
            return float(diff @ mv), -2.0 * mv

        res = minimize(
            _obj, np.clip(off, -0.5, 0.5), method="L-BFGS-B", jac=True,
            bounds=[(-0.5, 0.5)] * 3, options={"ftol": 1e-15, "gtol": 1e-14},
        )
        return max(math.sqrt(max(float(res.fun), 0.0)), d_low), d_low

    def admissibility_ratio_rho(self) -> float:
        """Return the worst-case geometric admissibility ratio ``rho``."""
        if self.metric_inv is None:
            return math.sqrt(3.0) / 3.0
        r_a = self.box_circumradius_metric()
        d_min = _metric_norm(self.tightest_admissible_offset(), self.metric_inv)
        iso = (0.5 * math.sqrt(3.0)) / (2.0 - 0.5 * math.sqrt(3.0))
        return float(min(
            0.95, (math.sqrt(3.0) / 3.0) * (r_a / max(d_min - r_a, 1e-12)) / iso
        ))


def _eval_kernel_block_matrix(
    pde: NonClassicalPDESpec, tgt_pts: np.ndarray, src_pts: np.ndarray
) -> np.ndarray:
    """Evaluate kernel matrix ``(n_tgt * dc, n_src * dc)`` between point sets."""
    g_raw = pde.kernel_eval(tgt_pts[:, None, :] - src_pts[None, :, :])
    dc = pde.n_components
    if dc == 1:
        return np.ascontiguousarray(g_raw, dtype=np.float64)
    nt, ns = tgt_pts.shape[0], src_pts.shape[0]
    return np.ascontiguousarray(
        g_raw.transpose(0, 2, 1, 3).reshape(nt * dc, ns * dc), dtype=np.float64
    )


def _select_order(
    pde: NonClassicalPDESpec, tol: float, named: dict[str, tuple[int, int, int]],
    ord4: tuple[int, int, int], vec3: tuple[int, int, int],
    default: tuple[int, int, int],
) -> int:
    """Select calibrated expansion order for *pde* and tolerance *tol*."""
    tier = 0 if float(tol) >= 1e-6 else (1 if float(tol) >= 1e-9 else 2)
    if pde.name in named:
        return named[pde.name][tier]
    if pde.pde_order == 4:
        return ord4[tier]
    return vec3[tier] if pde.n_components == 3 else default[tier]


def make_anisotropic_diffusion_pde(
    eigenvalues: Sequence[float] = DEFAULT_ANISOTROPIC_EIGENVALUES,
    rotation: np.ndarray | None = None, *, mac_ratio: float = _ISOTROPIC_MAC_RATIO,
) -> NonClassicalPDESpec:
    """Create the 3D rotated anisotropic diffusion PDE specification."""
    eigs = np.asarray(eigenvalues, dtype=np.float64)
    if eigs.shape != (3,) or np.any(eigs <= 0.0):
        raise ValueError(f"eigenvalues must be 3 positive numbers, got {eigs!r}")
    qr = _default_rotation_3d() if rotation is None else np.asarray(rotation, float)
    if qr.shape != (3, 3) or float(np.linalg.norm(qr.T @ qr - np.eye(3))) > 1e-10:
        raise ValueError("rotation must be an orthogonal 3x3 matrix")
    am = np.ascontiguousarray((qr * eigs) @ qr.T)
    ai = np.ascontiguousarray((qr / eigs) @ qr.T)
    pref = 1.0 / (4.0 * math.pi * math.sqrt(float(np.prod(eigs))))

    def _eval(d: np.ndarray) -> np.ndarray:
        """Evaluate rotated anisotropic diffusion Green's function."""
        return pref / np.sqrt(np.sum((d @ ai) * d, axis=-1))

    terms = {
        (2, 0, 0): float(am[0, 0]), (0, 2, 0): float(am[1, 1]),
        (0, 0, 2): float(am[2, 2]), (1, 1, 0): float(2 * am[0, 1]),
        (1, 0, 1): float(2 * am[0, 2]), (0, 1, 1): float(2 * am[1, 2]),
    }
    meta = {
        "eigenvalues": [float(v) for v in eigs], "tensor_A": am.tolist(),
        "condition_number_A": float(np.max(eigs) / np.min(eigs)),
    }
    return NonClassicalPDESpec(
        "anisotropic_diffusion_3d", 2, 1, True, -1, True, _eval,
        terms, ai, float(mac_ratio), metadata=meta,
    )


def make_advection_diffusion_pde(
    drift: Sequence[float] = DEFAULT_ADVECTION_DRIFT,
) -> NonClassicalPDESpec:
    """Create the 3D advection--diffusion PDE specification."""
    bv = np.asarray(drift, dtype=np.float64)
    if bv.shape != (3,):
        raise ValueError(f"drift must have length 3, got {drift!r}")
    bn, inv_4pi = float(np.linalg.norm(bv)), 0.25 / math.pi

    def _eval(d: np.ndarray) -> np.ndarray:
        """Evaluate 3D advection--diffusion Green's function."""
        r = np.linalg.norm(d, axis=-1)
        return inv_4pi * np.exp(d @ bv - bn * r) / r

    terms = {
        (2, 0, 0): 1.0, (0, 2, 0): 1.0, (0, 0, 2): 1.0,
        (1, 0, 0): float(-2 * bv[0]), (0, 1, 0): float(-2 * bv[1]),
        (0, 0, 1): float(-2 * bv[2]),
    }
    return NonClassicalPDESpec(
        "advection_diffusion_3d", 2, 1, False, 0, bn == 0.0, _eval, terms,
        is_isotropic=(bn == 0.0),
        metadata={"drift": [float(v) for v in bv], "drift_norm": bn},
    )


def make_biharmonic_pde() -> NonClassicalPDESpec:
    """Create the 3D biharmonic PDE specification."""
    c_bih = -1.0 / (8.0 * math.pi)

    def _eval(d: np.ndarray) -> np.ndarray:
        """Evaluate 3D biharmonic Green's function ``-r / (8 pi)``."""
        return c_bih * np.linalg.norm(d, axis=-1)

    return NonClassicalPDESpec(
        "biharmonic_3d", 4, 1, True, 1, True, _eval, dict(_BIH_TERMS),
        is_isotropic=True, metadata={"order": 4},
    )


def make_modified_biharmonic_pde(
    kappa: float = DEFAULT_MODIFIED_BIHARMONIC_KAPPA,
) -> NonClassicalPDESpec:
    """Create the 3D modified biharmonic (Brinkman-like) PDE specification."""
    kap = float(kappa)
    if not math.isfinite(kap) or kap <= 0.0:
        raise ValueError(f"kappa must be finite and > 0, got {kappa!r}")
    pref, k2 = 1.0 / (4.0 * math.pi * kap * kap), kap * kap

    def _eval(d: np.ndarray) -> np.ndarray:
        """Evaluate 3D modified biharmonic Green's function stably."""
        r = np.linalg.norm(d, axis=-1)
        return (-pref) * np.expm1(-kap * r) / r

    terms = {**_BIH_TERMS, (2, 0, 0): -k2, (0, 2, 0): -k2, (0, 0, 2): -k2}
    return NonClassicalPDESpec(
        "modified_biharmonic_3d", 4, 1, False, 0, True, _eval, terms,
        is_isotropic=True, metadata={"kappa": kap},
    )


def make_navier_elasticity_pde(
    mu: float = DEFAULT_NAVIER_MU, nu: float = DEFAULT_NAVIER_NU
) -> NonClassicalPDESpec:
    """Create the 3D Navier linear elasticity (Kelvinlet) PDE specification."""
    mu_f, nu_f = float(mu), float(nu)
    if not math.isfinite(mu_f) or mu_f <= 0.0:
        raise ValueError(f"mu must be finite and > 0, got {mu!r}")
    if not (-1.0 < nu_f < 0.5):
        raise ValueError(f"Poisson ratio nu must lie in (-1, 0.5), got {nu!r}")
    c_k = 1.0 / (16.0 * math.pi * mu_f * (1.0 - nu_f))
    c_iso, eye3 = 3.0 - 4.0 * nu_f, np.eye(3, dtype=np.float64)

    def _eval(d: np.ndarray) -> np.ndarray:
        """Evaluate 3x3 Kelvinlet elasticity fundamental solution."""
        r2 = np.sum(d * d, axis=-1)
        ir = 1.0 / np.sqrt(r2)
        return c_k * (
            c_iso * eye3 * ir[..., None, None]
            + d[..., :, None] * d[..., None, :] * (ir / r2)[..., None, None]
        )

    lam_v = float(2.0 * mu_f * nu_f / (1.0 - 2.0 * nu_f))
    return NonClassicalPDESpec(
        "navier_elasticity_3d", 2, 3, True, -1, True, _eval, mu=mu_f, nu=nu_f,
        is_isotropic=True, metadata={"mu": mu_f, "nu": nu_f, "lambda": lam_v},
    )


def basis_dimension_comparison(
    pde: NonClassicalPDESpec, order: int, p_ki: int
) -> dict[str, int | float]:
    """Compare basis dimensions across full polynomial, PDE, and KIFMM bases."""
    p, m, dc, pk = int(order), int(pde.pde_order), int(pde.n_components), int(p_ki)
    n_full = dc * math.comb(p + 3, 3)
    n_pde = n_full - dc * (math.comb(p - m + 3, 3) if p >= m else 0)
    n_ki = dc * (
        6 * (pk - 1) ** 2 + 2
        + (6 * (max(3, pk - 2) - 1) ** 2 + 2 if m == 4 else 0)
    )
    return {
        "order": p, "p_ki": pk, "pde_order": m, "n_components": dc,
        "n_full_poly": n_full, "n_pde_basis": n_pde, "n_kifmm": n_ki,
        "poly_to_pde_ratio": float(n_full) / max(float(n_pde), 1.0),
        "kifmm_to_pde_ratio": float(n_ki) / max(float(n_pde), 1.0),
    }


def _kernel_modulus_bound(
    pde: NonClassicalPDESpec, r_lo: float, r_hi: float, *,
    upper: bool, fallback_pts: np.ndarray | None = None,
) -> float:
    """Return closed-form upper (Cauchy) or lower (real) kernel modulus bound."""
    lo, hi = max(float(r_lo), 1e-300), max(float(r_hi), float(r_lo), 1e-300)
    rad, meta = (lo if upper else hi), (pde.metadata or {})
    if pde.name == "anisotropic_diffusion_3d":
        eigs = meta.get("eigenvalues", DEFAULT_ANISOTROPIC_EIGENVALUES)
        return float(1.0 / (4.0 * math.pi * math.sqrt(float(np.prod(eigs))) * rad))
    if pde.name == "advection_diffusion_3d":
        bn = float(meta.get("drift_norm", 0.0))
        return float(math.exp((2 if upper else -2) * bn * hi) / (4 * math.pi * rad))
    if pde.name == "biharmonic_3d":
        return float((hi if upper else lo) / (8.0 * math.pi))
    if pde.name == "modified_biharmonic_3d":
        kap = float(meta.get("kappa", DEFAULT_MODIFIED_BIHARMONIC_KAPPA))
        num = (1.0 + math.exp(kap * hi)) if upper else (-math.expm1(-kap * lo))
        return float(num / (4.0 * math.pi * kap * kap * rad))
    if pde.name == "navier_elasticity_3d":
        c_k = 1.0 / (16.0 * math.pi * pde.mu * (1.0 - pde.nu))
        if upper:
            t1 = math.sqrt(3.0) * abs(3.0 - 4.0 * pde.nu) / lo
            return float(c_k * (t1 + hi * hi / lo**3))
        frob = math.sqrt(2.0 * (3.0 - 4.0 * pde.nu) ** 2 + (4.0 - 4.0 * pde.nu) ** 2)
        return float(c_k * frob / hi)
    vals = pde.kernel_eval(
        np.array([[lo, 0.0, 0.0]]) if fallback_pts is None else fallback_pts
    )
    if upper:
        return max(float(np.linalg.norm(vals)), 1e-300)
    norms = (
        np.abs(vals) if pde.n_components == 1
        else np.linalg.norm(vals.reshape(vals.shape[0], -1), axis=1)
    )
    return max(float(np.min(norms)), 1e-300)


def a_priori_error_bound(
    pde: NonClassicalPDESpec, order: int, *,
    offset: Sequence[float] | np.ndarray | None = None,
    box_extent: float = 0.25, constant: float | None = None,
) -> dict[str, Any]:
    """Return a non-tautological Cauchy-remainder analytic error upper bound."""
    p, be = int(order), float(box_extent)
    off = (
        pde.tightest_admissible_offset() if offset is None
        else np.asarray(offset, dtype=np.float64)
    )
    r_a = pde.box_circumradius_metric()
    d_sing, d_low = pde.analytic_singularity_distance(off)
    rho_a = d_sing / max(r_a, 1e-300)
    if rho_a <= 1.0:
        raise ValueError(f"Offset {off.tolist()} not admissible (rho={rho_a:.4f})")
    dn = _metric_norm(off, pde.metric_inv)
    g_min = _kernel_modulus_bound(
        pde, be * max(dn - 2.0 * r_a, 1e-12), be * (dn + 2.0 * r_a),
        upper=False, fallback_pts=be * (off[None] + 2.0 * _UNIT_CORNERS),
    )
    eps = 1e-4 * (rho_a - 1.0)
    best = min(
        (
            (2.0 * mg / (g_min * (rf**p) * (rf - 1.0)), rf, mg)
            for rf in map(float, np.linspace(1.0 + eps, rho_a - eps, 128))
            for mg in (_kernel_modulus_bound(
                pde, be * (d_sing - rf * r_a), be * (dn + (1 + rf) * r_a),
                upper=True,
            ),)
        ),
        key=lambda t: t[0],
    )
    bound = float(best[0] * (1.0 if constant is None else float(constant)))
    m = int(pde.pde_order)
    n_pde = int(pde.n_components) * (
        math.comb(p + 3, 3) - (math.comb(p - m + 3, 3) if p >= m else 0)
    )
    return {
        "order": p, "n_pde_basis": n_pde, "offset": [float(v) for v in off],
        "box_extent": be, "box_circumradius_metric": r_a, "d_sing": d_sing,
        "d_sing_metric_lower": d_low, "rho_analytic": rho_a,
        "analytic_decay_factor": 1.0 / rho_a, "rho": 1.0 / rho_a,
        "optimal_contour_radius": best[1], "max_contour_modulus": best[2],
        "min_real_modulus": g_min, "analytic_bound": bound, "error_bound": bound,
    }
