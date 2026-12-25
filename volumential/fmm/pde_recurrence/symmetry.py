# SPDX-License-Identifier: MIT
"""Symbolic PDE symmetry detector and basis selector for Wave-14d.

Detects whether a constant-coefficient scalar PDE or isotropic vector PDE
system admits an exact affine-gauge reduction to a rotational :math:`L^2(B^d)`
recurrence basis:

- **2nd-order scalar elliptic / convection--diffusion**:
  :math:`P(\\partial) = \\nabla\\cdot(A\\nabla) + 2\\mathbf{b}\\cdot\\nabla + c`
  with symmetric positive-definite :math:`A = L L^T \\succ 0` reduces under
  :math:`\\tilde{\\mathbf{x}} = L^{-1}\\mathbf{x}` and gauge
  :math:`u(\\mathbf{x}) = e^{-\\tilde{\\mathbf{b}}\\cdot\\tilde{\\mathbf{x}}}
  v(\\tilde{\\mathbf{x}})` (with :math:`\\tilde{\\mathbf{b}} = L^{-1}\\mathbf{b}`,
  :math:`\\tilde{c} = c - \\mathbf{b}^T A^{-1} \\mathbf{b}`) to isotropic
  Laplace (:math:`|\\tilde{c}| \\le \\mathrm{tol}`), Helmholtz
  (:math:`\\tilde{c} > 0`, :math:`k = \\sqrt{\\tilde{c}}`), or Yukawa
  (:math:`\\tilde{c} < 0`, :math:`\\kappa = \\sqrt{-\\tilde{c}}`).
- **Higher-order affine-isotropic scalar PDEs**:
  Even-degree :math:`2m \\ge 4` operators whose symbol in
  :math:`\\tilde{\\boldsymbol{\\xi}} = L^T \\boldsymbol{\\xi}` (after optional
  exponential gauge shift) is strictly a univariate polynomial
  :math:`Q(\\|\\tilde{\\boldsymbol{\\xi}}\\|^2)` reduce to polyharmonic
  Almansi--Jacobi recurrences (:math:`\\Delta^m`) or multi-Helmholtz /
  screened-biharmonic sums (:math:`\\prod_j (\\Delta - r_j)^{m_j}`).
- **Isotropic vector PDE systems**:
  2D Goursat / 3D Lamb Stokes, 3D Papkovich--Neuber Navier elasticity, and
  3D time-harmonic Debye Maxwell systems.
- **Non-symmetric PDEs** (orthotropic plates, competing-metric operators,
  hyperbolic/indefinite or degenerate PDEs) cleanly return
  ``has_recurrence=False, family="none", recommended_basis="legendre"``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


SymmetryFamily = Literal[
    "laplace",
    "helmholtz",
    "yukawa",
    "polyharmonic",
    "multi_helmholtz",
    "stokes",
    "navier",
    "maxwell",
    "none",
]

BasisChoice = Literal["recurrence", "legendre"]

DomainChoice = Literal["cube", "ball"]

_CANONICAL_STRING_ALIASES: dict[str, str] = {
    "laplace": "laplace",
    "laplacian": "laplace",
    "harmonic": "laplace",
    "helmholtz": "helmholtz",
    "yukawa": "yukawa",
    "screened_laplace": "yukawa",
    "modified_helmholtz": "yukawa",
    "biharmonic": "biharmonic",
    "screened_biharmonic": "screened_biharmonic",
    "modified_biharmonic": "screened_biharmonic",
    "polyharmonic": "polyharmonic",
    "stokes": "stokes",
    "stokeslet": "stokes",
    "navier": "navier",
    "elasticity": "navier",
    "linear_elasticity": "navier",
    "maxwell": "maxwell",
    "convection_diffusion": "convection_diffusion",
    "advection_diffusion": "convection_diffusion",
}


@dataclass(frozen=True)
class PDESymmetryResult:
    """Result of symbolic PDE symmetry analysis.

    Encapsulates the detected canonical recurrence family, spatial dimension,
    whether an exact :math:`L^2(B^d)` recurrence reduction exists, optional SPD
    affine coordinate map :math:`L = Q\\Lambda^{1/2}Q^T` (:math:`L L^T = A`),
    transformed drift vector :math:`\\tilde{\\mathbf{b}} = L^{-1}\\mathbf{b}`,
    effective wavenumber or higher-order root multiplicities, field component
    count, recommended basis (``"recurrence"`` or ``"legendre"``), explanation,
    and physical parameters (Poisson ratio / viscosity).
    """

    family: SymmetryFamily
    dim: int
    has_recurrence: bool
    affine_matrix: np.ndarray | None
    drift_vector: np.ndarray | None
    effective_wavenumber: float | tuple[tuple[complex, int], ...] | None
    vector_components: int
    recommended_basis: BasisChoice
    reason: str
    poisson_ratio: float | None = None
    viscosity: float | None = None

    @property
    def k(self) -> float | None:
        """Helmholtz or Maxwell wavenumber :math:`k > 0`, if applicable."""
        if self.family == "helmholtz" and isinstance(
            self.effective_wavenumber, (int, float)
        ):
            return math.sqrt(max(float(self.effective_wavenumber), 0.0))
        if self.family == "maxwell" and isinstance(
            self.effective_wavenumber, (int, float)
        ):
            return float(self.effective_wavenumber)
        return None

    @property
    def kappa(self) -> float | None:
        """Yukawa screening parameter :math:`\\kappa > 0`, if applicable."""
        if self.family == "yukawa" and isinstance(
            self.effective_wavenumber, (int, float)
        ):
            return math.sqrt(max(-float(self.effective_wavenumber), 0.0))
        return None

    @property
    def polyharmonic_order(self) -> int | None:
        """Order :math:`m` for polyharmonic :math:`\\Delta^m u = 0`."""
        if (
            self.family == "polyharmonic"
            and isinstance(self.effective_wavenumber, tuple)
            and len(self.effective_wavenumber) == 1
        ):
            return int(self.effective_wavenumber[0][1])
        return None

    @property
    def inv_affine_matrix(self) -> np.ndarray | None:
        """Inverse coordinate map :math:`L^{-1}` (or ``None`` if isotropic)."""
        if self.affine_matrix is None:
            return None
        return np.linalg.inv(self.affine_matrix)


def _validate_dim(dim: int) -> int:
    """Validate that spatial dimension is 2 or 3."""
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"dim must be 2 or 3 for recurrence basis, got {dim!r}")
    return d


def _to_real_or_complex_scalar(val: Any) -> float | complex:
    """Convert a numeric, SymPy, or Pymbolic scalar coefficient."""
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val)
    if isinstance(val, (complex, np.complexfloating)):
        c = complex(val)
        return float(c.real) if abs(c.imag) <= 1e-15 * max(1.0, abs(c.real)) else c
    try:
        c = complex(val)
    except TypeError as exc:
        raise ValueError(
            f"PDE coefficient {val!r} has unresolved free symbols; "
            "pass numeric values via params={...}."
        ) from exc
    return float(c.real) if abs(c.imag) <= 1e-15 * max(1.0, abs(c.real)) else c


def _clean_terms_dict(
    raw: Mapping[Any, Any],
    dim: int | None = None,
    *,
    tol: float = 1e-14,
) -> tuple[dict[tuple[int, ...], complex], int]:
    """Validate and clean a multi-index PDE dictionary."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"Expected Mapping for PDE terms, got {type(raw).__name__}")
    inferred_dim = None if dim is None else _validate_dim(dim)
    acc: dict[tuple[int, ...], complex] = {}
    for raw_alpha, raw_coeff in raw.items():
        if isinstance(raw_alpha, (str, bytes)) or not isinstance(
            raw_alpha, Sequence
        ):
            raise TypeError(
                f"Multi-index key must be a sequence of ints, got {raw_alpha!r}"
            )
        alpha = tuple(int(a) for a in raw_alpha)
        if any(a < 0 for a in alpha):
            raise ValueError(f"Multi-index entries must be >= 0, got {alpha!r}")
        if inferred_dim is None:
            inferred_dim = _validate_dim(len(alpha))
        elif len(alpha) != inferred_dim:
            raise ValueError(
                f"Multi-index {alpha!r} length {len(alpha)} != dim={inferred_dim}"
            )
        c = complex(_to_real_or_complex_scalar(raw_coeff))
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            raise ValueError(
                f"Non-finite PDE coefficient for {alpha!r}: {raw_coeff!r}"
            )
        acc[alpha] = acc.get(alpha, 0.0j) + c

    if inferred_dim is None:
        raise ValueError("Cannot infer dimension from empty PDE term dictionary.")

    max_abs = max((abs(v) for v in acc.values()), default=0.0)
    if max_abs == 0.0:
        return {}, inferred_dim
    cleaned = {a: v for a, v in acc.items() if abs(v) > tol * max_abs}
    return cleaned, inferred_dim


def _parse_sumpy_or_kernel_object(
    pde: Any,
    dim: int | None,
    params: Mapping[Any, float | complex] | None,
) -> tuple[str | dict[tuple[int, ...], complex], int, dict[str, Any]]:
    """Extract PDE terms or canonical vector family from a kernel object."""
    cls_name = type(pde).__name__.lower()
    k_dim = getattr(pde, "dim", dim)
    extra: dict[str, Any] = {}

    if "stokes" in cls_name:
        d = _validate_dim(k_dim if k_dim is not None else 3)
        mu_raw = (params or {}).get("mu", getattr(pde, "viscosity", 1.0))
        extra["viscosity"] = float(np.real(mu_raw))
        return "stokes", d, extra
    if "navier" in cls_name or "elastic" in cls_name:
        d = _validate_dim(k_dim if k_dim is not None else 3)
        nu_raw = (params or {}).get("nu", 0.25)
        extra["poisson_ratio"] = float(np.real(nu_raw))
        return "navier", d, extra
    if "maxwell" in cls_name:
        d = _validate_dim(k_dim if k_dim is not None else 3)
        k_raw = (params or {}).get("k", 1.0)
        extra["k"] = float(np.real(k_raw))
        return "maxwell", d, extra

    diff_op = pde.get_pde_as_diff_op() if hasattr(pde, "get_pde_as_diff_op") else pde
    if hasattr(diff_op, "eqs"):
        import sympy as sp

        eqs = diff_op.eqs
        if len(eqs) != 1:
            raise ValueError(
                f"Scalar PDE extraction expects 1 equation, got {len(eqs)}"
            )
        subs_map: dict[Any, Any] = {}
        if params:
            for kp, vp in params.items():
                subs_map[sp.Symbol(str(kp))] = vp
                subs_map[kp] = vp
        raw_terms: dict[tuple[int, ...], complex] = {}
        for deriv_id, coeff_expr in eqs[0].items():
            mi = tuple(int(bi) for bi in deriv_id.mi)
            c_eval = coeff_expr
            if subs_map and hasattr(c_eval, "subs"):
                c_eval = c_eval.subs(subs_map)
            raw_terms[mi] = raw_terms.get(mi, 0.0j) + complex(
                _to_real_or_complex_scalar(c_eval)
            )
        inferred = int(getattr(diff_op, "dim", len(next(iter(raw_terms)))))
        cleaned, d = _clean_terms_dict(raw_terms, dim=inferred)
        return cleaned, d, extra

    raise TypeError(f"Unsupported PDE/kernel object of type {type(pde).__name__}")


def _parse_symbolic_expr_to_terms(
    expr: Any,
    dim: int | None,
    diff_vars: Sequence[Any] | None,
    params: Mapping[Any, float | complex] | None,
) -> tuple[dict[tuple[int, ...], complex], int]:
    """Parse a SymPy or Pymbolic polynomial into multi-index PDE terms."""
    import sympy as sp

    sym_expr = expr
    sym_vars: list[Any] | None = None

    if not isinstance(sym_expr, sp.Basic):
        try:
            from pymbolic.interop.sympy import PymbolicToSympyMapper

            mapper = PymbolicToSympyMapper()
            sym_expr = mapper(expr)
            if diff_vars is not None:
                sym_vars = [
                    sp.Symbol(v)
                    if isinstance(v, str)
                    else (v if isinstance(v, sp.Basic) else mapper(v))
                    for v in diff_vars
                ]
        except Exception as exc:
            raise TypeError(
                f"Unsupported symbolic PDE expression of type {type(expr).__name__}"
            ) from exc
    elif diff_vars is not None:
        sym_vars = [sp.Symbol(v) if isinstance(v, str) else v for v in diff_vars]

    if params:
        subs_dict: dict[Any, Any] = {}
        for kp, vp in params.items():
            subs_dict[sp.Symbol(str(kp))] = vp
            if isinstance(kp, sp.Basic):
                subs_dict[kp] = vp
        sym_expr = sym_expr.subs(subs_dict)

    if sym_vars is None:
        free_by_name = {str(getattr(s, "name", s)): s for s in sym_expr.free_symbols}
        candidate_groups: tuple[tuple[str, str, str], ...] = (
            ("dx", "dy", "dz"),
            ("xi_x", "xi_y", "xi_z"),
            ("x", "y", "z"),
        )
        matched_group: tuple[str, str, str] | None = None
        for grp in candidate_groups:
            if any(nm in free_by_name for nm in grp):
                matched_group = grp
                break
        if matched_group is None:
            raise ValueError(
                "Could not infer differential variables; pass diff_vars=(...) "
                "or use (dx, dy[, dz]), (xi_x, xi_y[, xi_z]), or (x, y[, z])."
            )
        target_dim = dim
        if target_dim is None:
            target_dim = 3 if matched_group[2] in free_by_name else 2
        d = _validate_dim(target_dim)
        sym_vars = [
            free_by_name.get(matched_group[i], sp.Symbol(matched_group[i]))
            for i in range(d)
        ]

    d = _validate_dim(len(sym_vars))
    expanded = sp.expand(sym_expr)
    poly = sp.Poly(expanded, *sym_vars)
    raw_terms: dict[tuple[int, ...], complex] = {}
    for monom, coeff in poly.terms():
        alpha = tuple(int(bi) for bi in monom)
        raw_terms[alpha] = complex(_to_real_or_complex_scalar(coeff))
    return _clean_terms_dict(raw_terms, dim=d)


def _spd_sqrt_and_iso_check(
    a_mat: np.ndarray,
    *,
    tol: float,
) -> tuple[bool, np.ndarray | None, float, np.ndarray | None]:
    """Check whether real symmetric *a_mat* is SPD and compute :math:`L = A^{1/2}`.

    Returns ``(is_spd, l_mat, iso_scale, a_norm)`` where:

    - ``is_spd`` is ``True`` iff *a_mat* is symmetric and strictly positive
      definite (all eigenvalues ``> tol * max_eig``).
    - If *a_mat* is isotropic (:math:`A = \\alpha I`), ``l_mat`` is ``None``,
      ``iso_scale`` is :math:`\\alpha`, and ``a_norm`` is :math:`I`.
    - Otherwise, ``iso_scale`` is ``1.0``, ``l_mat`` is the symmetric SPD square
      root :math:`Q \\Lambda^{1/2} Q^T` satisfying :math:`L L^T = A`, and
      ``a_norm`` is ``a_mat``.
    """
    a_sym = 0.5 * (a_mat + a_mat.T)
    if float(np.max(np.abs(a_mat - a_sym))) > tol * max(
        1.0, float(np.max(np.abs(a_mat)))
    ):
        return False, None, 1.0, None
    eigvals, eigvecs = np.linalg.eigh(a_sym)
    max_ev = float(np.max(eigvals))
    min_ev = float(np.min(eigvals))
    if max_ev <= 0.0 or min_ev <= tol * max_ev:
        return False, None, 1.0, None

    mean_ev = float(np.mean(eigvals))
    if float(np.max(np.abs(a_sym - mean_ev * np.eye(a_mat.shape[0])))) <= (
        tol * max_ev
    ):
        return True, None, mean_ev, np.eye(a_mat.shape[0], dtype=np.float64)

    sqrt_ev = np.sqrt(eigvals)
    l_mat = (eigvecs * sqrt_ev[None, :]) @ eigvecs.T
    l_mat = 0.5 * (l_mat + l_mat.T)
    return True, np.ascontiguousarray(l_mat, dtype=np.float64), 1.0, a_sym


def _compose_linear_poly(
    terms: Mapping[tuple[int, ...], complex],
    mat: np.ndarray,
    shift: np.ndarray | None = None,
) -> dict[tuple[int, ...], complex]:
    """Compute exact multivariate polynomial
    :math:`\\tilde{P}(\\tilde{\\boldsymbol{\\xi}}) =
    P(M \\tilde{\\boldsymbol{\\xi}} + \\mathbf{s})`.
    """
    d = int(mat.shape[0])
    s_vec = (
        np.zeros(d, dtype=np.float64)
        if shift is None
        else np.asarray(shift, dtype=np.float64)
    )

    # Precompute linear forms L_i(xi_tilde) = sum_j M[i, j] * xi_tilde_j + s[i]
    lin_forms: list[dict[tuple[int, ...], complex]] = []
    zero_mi = (0,) * d
    for i in range(d):
        lf: dict[tuple[int, ...], complex] = {}
        if abs(s_vec[i]) > 0.0:
            lf[zero_mi] = complex(s_vec[i])
        for j in range(d):
            if abs(mat[i, j]) > 0.0:
                ej = tuple(1 if k == j else 0 for k in range(d))
                lf[ej] = complex(mat[i, j])
        lin_forms.append(lf)

    def _mul_poly(
        p1: dict[tuple[int, ...], complex], p2: dict[tuple[int, ...], complex]
    ) -> dict[tuple[int, ...], complex]:
        out: dict[tuple[int, ...], complex] = {}
        for a1, c1 in p1.items():
            for a2, c2 in p2.items():
                key = tuple(a1[k] + a2[k] for k in range(d))
                out[key] = out.get(key, 0.0j) + c1 * c2
        return out

    # Cache powers of each linear form
    max_exp = [max((a[i] for a in terms), default=0) for i in range(d)]
    pow_cache: list[list[dict[tuple[int, ...], complex]]] = []
    for i in range(d):
        pows: list[dict[tuple[int, ...], complex]] = [{zero_mi: 1.0 + 0.0j}]
        for _ in range(max_exp[i]):
            pows.append(_mul_poly(pows[-1], lin_forms[i]))
        pow_cache.append(pows)

    result: dict[tuple[int, ...], complex] = {}
    for alpha, coeff in terms.items():
        if abs(coeff) == 0.0:
            continue
        term_poly: dict[tuple[int, ...], complex] = {zero_mi: coeff}
        for i in range(d):
            if alpha[i] > 0:
                term_poly = _mul_poly(term_poly, pow_cache[i][alpha[i]])
        for k_mi, v_c in term_poly.items():
            result[k_mi] = result.get(k_mi, 0.0j) + v_c
    return result


def _norm_sq_power_poly(dim: int, j: int) -> dict[tuple[int, ...], float]:
    """Return exact expansion of :math:`(\\sum_{i=0}^{d-1} \\xi_i^2)^j`."""
    out: dict[tuple[int, ...], float] = {}
    fact_j = math.factorial(j)
    if dim == 2:
        for k0 in range(j + 1):
            k1 = j - k0
            coeff = float(fact_j // (math.factorial(k0) * math.factorial(k1)))
            out[(2 * k0, 2 * k1)] = coeff
    else:
        for k0 in range(j + 1):
            for k1 in range(j - k0 + 1):
                k2 = j - k0 - k1
                coeff = float(
                    fact_j
                    // (math.factorial(k0) * math.factorial(k1) * math.factorial(k2))
                )
                out[(2 * k0, 2 * k1, 2 * k2)] = coeff
    return out


def _cluster_roots(
    roots: np.ndarray,
    *,
    poly_desc: np.ndarray | None = None,
    tol: float = 1e-12,
) -> tuple[tuple[complex, int], ...]:
    """Cluster polynomial roots into ``(root, multiplicity)`` pairs.

    When *poly_desc* (monic polynomial coefficients, highest degree first) is
    provided, candidate merges and snap-to-zero simplifications are accepted
    only when the reconstructed monic polynomial matches *poly_desc* within
    ``max(10 * tol, 1e-11) * max(1, ||poly_desc||_inf)``.
    """
    if roots.size == 0:
        return ()

    def _cluster_at(ctol: float) -> tuple[tuple[complex, int], ...]:
        used = np.zeros(roots.size, dtype=bool)
        clusters: list[tuple[complex, int]] = []
        for i in range(roots.size):
            if used[i]:
                continue
            used[i] = True
            members = [complex(roots[i])]
            scale = max(1.0, abs(roots[i]))
            for j in range(i + 1, roots.size):
                if not used[j] and abs(roots[j] - roots[i]) <= ctol * scale:
                    used[j] = True
                    members.append(complex(roots[j]))
            mean_r = sum(members) / len(members)
            re = 0.0 if abs(mean_r.real) <= ctol else float(mean_r.real)
            im = 0.0 if abs(mean_r.imag) <= ctol else float(mean_r.imag)
            clusters.append((complex(re, im), len(members)))
        clusters.sort(key=lambda item: (abs(item[0]), item[0].real, item[0].imag))
        return tuple(clusters)

    if poly_desc is None:
        return _cluster_at(max(tol, 1e-6))

    poly_scale = max(1.0, float(np.max(np.abs(poly_desc))))
    recon_tol = max(10.0 * tol, 1e-11) * poly_scale
    for ctol in (1e-6, 1e-8, 1e-10, max(tol, 1e-12), 0.0):
        cand = _cluster_at(ctol)
        expanded = [r for r, mult in cand for _ in range(mult)]
        recon = np.poly(expanded)
        if float(np.max(np.abs(recon - poly_desc))) <= recon_tol:
            return cand
    return _cluster_at(0.0)


def _detect_second_order_scalar(
    terms: dict[tuple[int, ...], complex],
    dim: int,
    *,
    tol: float,
) -> PDESymmetryResult:
    """Classify a 2nd-order constant-coefficient scalar PDE."""
    if any(abs(v.imag) > tol * max(1.0, abs(v.real)) for v in terms.values()):
        return PDESymmetryResult(
            family="none",
            dim=dim,
            has_recurrence=False,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=1,
            recommended_basis="legendre",
            reason=(
                "Complex-coefficient 2nd-order PDE has no real SPD principal symbol."
            ),
        )

    a_mat = np.zeros((dim, dim), dtype=np.float64)
    b_vec = np.zeros(dim, dtype=np.float64)
    c_val = 0.0

    for alpha, coeff_c in terms.items():
        coeff = float(coeff_c.real)
        deg = sum(alpha)
        if deg == 2:
            nz = [i for i, a in enumerate(alpha) if a > 0]
            if len(nz) == 1:
                i = nz[0]
                a_mat[i, i] += coeff
            else:
                i, j = nz[0], nz[1]
                a_mat[i, j] += 0.5 * coeff
                a_mat[j, i] += 0.5 * coeff
        elif deg == 1:
            i = next(idx for idx, a in enumerate(alpha) if a == 1)
            b_vec[i] += 0.5 * coeff
        elif deg == 0:
            c_val += coeff

    # Normalize overall sign so trace(A) > 0
    if float(np.trace(a_mat)) < 0.0:
        a_mat = -a_mat
        b_vec = -b_vec
        c_val = -c_val

    is_spd, l_mat, iso_scale, a_norm = _spd_sqrt_and_iso_check(a_mat, tol=tol)
    if not is_spd or a_norm is None:
        return PDESymmetryResult(
            family="none",
            dim=dim,
            has_recurrence=False,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=1,
            recommended_basis="legendre",
            reason=(
                "Principal 2nd-order symbol is not strictly positive definite "
                "(non-elliptic)."
            ),
        )

    if l_mat is None:
        # Isotropic A = iso_scale * I: normalize PDE by dividing by iso_scale
        b_tilde = b_vec / iso_scale
        c_norm = c_val / iso_scale
        c_tilde = float(c_norm - float(np.dot(b_tilde, b_tilde)))
        c_ref = abs(c_norm)
    else:
        l_inv = np.linalg.inv(l_mat)
        b_tilde = l_inv @ b_vec
        c_tilde = float(c_val - float(np.dot(b_tilde, b_tilde)))
        c_ref = abs(c_val)

    b_norm_val = float(np.linalg.norm(b_tilde))
    drift_out: np.ndarray | None = (
        None
        if b_norm_val <= tol * max(1.0, math.sqrt(c_ref))
        else np.ascontiguousarray(b_tilde, dtype=np.float64)
    )

    c_scale = max(1.0, c_ref, b_norm_val * b_norm_val)
    if abs(c_tilde) <= tol * c_scale:
        family: SymmetryFamily = "laplace"
        c_eff = 0.0
        desc = "Laplace (c_tilde = 0)"
    elif c_tilde > 0.0:
        family = "helmholtz"
        c_eff = c_tilde
        desc = f"Helmholtz (k = {math.sqrt(c_tilde):.6g})"
    else:
        family = "yukawa"
        c_eff = c_tilde
        desc = f"Yukawa (kappa = {math.sqrt(-c_tilde):.6g})"

    qualifiers: list[str] = []
    if l_mat is not None:
        qualifiers.append("anisotropic affine reduction")
    if drift_out is not None:
        qualifiers.append("exponential drift gauge")
    suffix = f" via {', '.join(qualifiers)}" if qualifiers else ""
    return PDESymmetryResult(
        family=family,
        dim=dim,
        has_recurrence=True,
        affine_matrix=l_mat,
        drift_vector=drift_out,
        effective_wavenumber=c_eff,
        vector_components=1,
        recommended_basis="recurrence",
        reason=f"2nd-order elliptic PDE reduces to {desc}{suffix}.",
    )


def _detect_higher_order_scalar(
    terms: dict[tuple[int, ...], complex],
    dim: int,
    degree: int,
    *,
    tol: float,
) -> PDESymmetryResult:
    """Classify a higher-order even-degree scalar PDE for affine isotropy."""
    if degree < 4 or (degree & 1) != 0:
        return PDESymmetryResult(
            family="none",
            dim=dim,
            has_recurrence=False,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=1,
            recommended_basis="legendre",
            reason=f"Scalar PDE of degree {degree} cannot be isotropic.",
        )

    if any(abs(v.imag) > tol * max(1.0, abs(v.real)) for v in terms.values()):
        return PDESymmetryResult(
            family="none",
            dim=dim,
            has_recurrence=False,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=1,
            recommended_basis="legendre",
            reason="Complex-coefficient higher-order PDE has no real SPD metric.",
        )

    m = degree // 2
    max_coeff = max((abs(float(v.real)) for v in terms.values()), default=0.0)
    if max_coeff == 0.0:
        return PDESymmetryResult(
            family="none",
            dim=dim,
            has_recurrence=False,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=1,
            recommended_basis="legendre",
            reason="Higher-order operator is identically zero.",
        )
    real_terms = {
        a: complex(float(v.real) / max_coeff, 0.0) for a, v in terms.items()
    }

    # Normalize overall sign using pure x_0^(2m) term
    e0_key = tuple(degree if i == 0 else 0 for i in range(dim))
    c_e0 = float(real_terms.get(e0_key, 0.0j).real)
    if abs(c_e0) <= tol:
        return PDESymmetryResult(
            family="none",
            dim=dim,
            has_recurrence=False,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=1,
            recommended_basis="legendre",
            reason="Principal higher-order symbol vanishes on coordinate axis.",
        )
    if c_e0 < 0.0:
        real_terms = {a: -v for a, v in real_terms.items()}

    # Extract candidate SPD metric A from P_{2m}(xi) = (xi^T A xi)^m
    a_mat = np.zeros((dim, dim), dtype=np.float64)
    for i in range(dim):
        ei_key = tuple(degree if k == i else 0 for k in range(dim))
        ci = float(real_terms.get(ei_key, 0.0j).real)
        if ci <= tol:
            return PDESymmetryResult(
                family="none",
                dim=dim,
                has_recurrence=False,
                affine_matrix=None,
                drift_vector=None,
                effective_wavenumber=None,
                vector_components=1,
                recommended_basis="legendre",
                reason="Higher-order principal part is not positive along all axes.",
            )
        a_mat[i, i] = ci ** (1.0 / m)

    for i in range(dim):
        for j in range(i + 1, dim):
            key_ij = tuple(
                (degree - 1) if k == i else (1 if k == j else 0) for k in range(dim)
            )
            key_ji = tuple(
                (degree - 1) if k == j else (1 if k == i else 0) for k in range(dim)
            )
            c_ij = float(real_terms.get(key_ij, 0.0j).real)
            c_ji = float(real_terms.get(key_ji, 0.0j).real)
            est_ij = c_ij / (2.0 * m * (a_mat[i, i] ** (m - 1)))
            est_ji = c_ji / (2.0 * m * (a_mat[j, j] ** (m - 1)))
            scale_ij = max(1.0, abs(est_ij), abs(est_ji), a_mat[i, i], a_mat[j, j])
            if abs(est_ij - est_ji) > 1e-8 * scale_ij:
                return PDESymmetryResult(
                    family="none",
                    dim=dim,
                    has_recurrence=False,
                    affine_matrix=None,
                    drift_vector=None,
                    effective_wavenumber=None,
                    vector_components=1,
                    recommended_basis="legendre",
                    reason="Principal symbol is not a power of a quadratic form.",
                )
            a_mat[i, j] = 0.5 * (est_ij + est_ji)
            a_mat[j, i] = a_mat[i, j]

    is_spd, l_mat, iso_scale, _ = _spd_sqrt_and_iso_check(a_mat, tol=tol)
    if not is_spd:
        return PDESymmetryResult(
            family="none",
            dim=dim,
            has_recurrence=False,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=1,
            recommended_basis="legendre",
            reason=(
                "Extracted higher-order metric A is not strictly positive definite."
            ),
        )

    # Map P(xi) -> P_tilde(xi_tilde) = P(L^{-T} xi_tilde)
    if l_mat is None:
        # Divide polynomial by iso_scale**m so leading coeff is 1
        norm_factor = iso_scale**m
        p_tilde = {a: v / norm_factor for a, v in real_terms.items()}
    else:
        l_inv_t = np.linalg.inv(l_mat).T
        p_tilde = _compose_linear_poly(real_terms, l_inv_t)

    # Optional exponential drift extraction from degree (2m - 1):
    # if P_tilde(xi) = Q(||xi + b_tilde||^2), coeff of xi_i^{2m-1} is 2m * b_tilde_i
    b_tilde = np.zeros(dim, dtype=np.float64)
    for i in range(dim):
        key_dm1 = tuple((degree - 1) if k == i else 0 for k in range(dim))
        b_tilde[i] = float(p_tilde.get(key_dm1, 0.0j).real) / (2.0 * m)
    if float(np.linalg.norm(b_tilde)) > tol:
        p_tilde = _compose_linear_poly(
            p_tilde, np.eye(dim, dtype=np.float64), shift=-b_tilde
        )
        drift_out: np.ndarray | None = np.ascontiguousarray(
            b_tilde, dtype=np.float64
        )
    else:
        drift_out = None

    # Verify EVERY homogeneous component is strictly q_j * ||xi_tilde||^{2j}
    max_coeff = max((abs(v) for v in p_tilde.values()), default=1.0)
    check_tol = max(tol, 1e-10) * max_coeff
    q_coeffs = np.zeros(m + 1, dtype=np.float64)  # q_coeffs[j] is coeff of s^j

    for j in range(m + 1):
        key_j = tuple(2 * j if k == 0 else 0 for k in range(dim))
        q_coeffs[j] = float(p_tilde.get(key_j, 0.0j).real)

    # Build expected isotropic polynomial sum_{j=0}^m q_j (sum xi_i^2)^j
    expected: dict[tuple[int, ...], float] = {}
    for j in range(m + 1):
        if abs(q_coeffs[j]) <= check_tol:
            q_coeffs[j] = 0.0
            continue
        for alpha, mult in _norm_sq_power_poly(dim, j).items():
            expected[alpha] = expected.get(alpha, 0.0) + q_coeffs[j] * mult

    all_keys = set(p_tilde.keys()) | set(expected.keys())
    for alpha in all_keys:
        diff = abs(p_tilde.get(alpha, 0.0j) - expected.get(alpha, 0.0))
        if diff > check_tol:
            return PDESymmetryResult(
                family="none",
                dim=dim,
                has_recurrence=False,
                affine_matrix=None,
                drift_vector=None,
                effective_wavenumber=None,
                vector_components=1,
                recommended_basis="legendre",
                reason=(
                    "Higher-order PDE is not rotationally invariant in the "
                    "principal-symbol metric (anisotropic/competing metrics)."
                ),
            )

    # Factor Q(s) = sum_{j=0}^m q_j s^j (highest degree first for np.roots)
    poly_desc = q_coeffs[::-1].copy()
    if abs(poly_desc[0]) <= check_tol:
        return PDESymmetryResult(
            family="none",
            dim=dim,
            has_recurrence=False,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=1,
            recommended_basis="legendre",
            reason="Degenerate leading univariate polynomial Q(s).",
        )
    poly_desc /= poly_desc[0]
    raw_roots = np.roots(poly_desc)
    clustered = _cluster_roots(raw_roots, poly_desc=poly_desc, tol=tol)

    root_tol = max(tol, 1e-10)
    if len(clustered) == 1 and abs(clustered[0][0]) <= root_tol:
        family: SymmetryFamily = "polyharmonic"
        desc = f"polyharmonic Delta^{m}"
    else:
        # Verify evaluator supports every root (real roots, simple if nonzero)
        unsupported_reason: str | None = None
        for r_val, r_mult in clustered:
            if abs(r_val.imag) > root_tol * max(1.0, abs(r_val.real)):
                unsupported_reason = (
                    f"Higher-order isotropic symbol has complex root {r_val!r} "
                    "not supported by real Bessel recurrence."
                )
                break
            if abs(r_val.real) > root_tol and r_mult > 1:
                unsupported_reason = (
                    f"Higher-order isotropic symbol has repeated nonzero root "
                    f"({r_val.real:g}, mult={r_mult}) not supported by "
                    "real Bessel recurrence."
                )
                break
        if unsupported_reason is not None:
            return PDESymmetryResult(
                family="none",
                dim=dim,
                has_recurrence=False,
                affine_matrix=None,
                drift_vector=None,
                effective_wavenumber=None,
                vector_components=1,
                recommended_basis="legendre",
                reason=unsupported_reason,
            )
        family = "multi_helmholtz"
        desc = f"multi-Helmholtz/screened operator of order {degree}"

    qualifiers: list[str] = []
    if l_mat is not None:
        qualifiers.append("anisotropic affine reduction")
    if drift_out is not None:
        qualifiers.append("exponential drift gauge")
    suffix = f" via {', '.join(qualifiers)}" if qualifiers else ""
    return PDESymmetryResult(
        family=family,
        dim=dim,
        has_recurrence=True,
        affine_matrix=l_mat,
        drift_vector=drift_out,
        effective_wavenumber=clustered,
        vector_components=1,
        recommended_basis="recurrence",
        reason=f"Higher-order PDE reduces to {desc}{suffix}.",
    )


def _detect_from_canonical_string(
    name: str,
    dim: int,
    *,
    k: float | None = None,
    kappa: float | None = None,
    polyharmonic_order: int = 2,
    drift: Sequence[float] | None = None,
    anisotropy: np.ndarray | None = None,
    poisson_ratio: float = 0.25,
    viscosity: float = 1.0,
    tol: float = 1e-12,
) -> PDESymmetryResult:
    """Resolve a canonical PDE family string into a :class:`PDESymmetryResult`."""
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    canon = _CANONICAL_STRING_ALIASES.get(key)
    if canon is None:
        return PDESymmetryResult(
            family="none",
            dim=dim,
            has_recurrence=False,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=1,
            recommended_basis="legendre",
            reason=f"Unknown canonical PDE name {name!r}; falling back to Legendre.",
        )

    l_mat: np.ndarray | None = None
    iso_scale = 1.0
    if anisotropy is not None:
        a_arr = np.asarray(anisotropy, dtype=np.float64)
        if a_arr.shape != (dim, dim):
            raise ValueError(
                f"anisotropy must have shape {(dim, dim)}, got {a_arr.shape}"
            )
        is_spd, l_mat, iso_scale, _ = _spd_sqrt_and_iso_check(a_arr, tol=tol)
        if not is_spd:
            return PDESymmetryResult(
                family="none",
                dim=dim,
                has_recurrence=False,
                affine_matrix=None,
                drift_vector=None,
                effective_wavenumber=None,
                vector_components=1,
                recommended_basis="legendre",
                reason="Provided anisotropy tensor is not strictly SPD.",
            )

    if canon == "laplace":
        return PDESymmetryResult(
            family="laplace",
            dim=dim,
            has_recurrence=True,
            affine_matrix=l_mat,
            drift_vector=None,
            effective_wavenumber=0.0,
            vector_components=1,
            recommended_basis="recurrence",
            reason="Canonical Laplace PDE admits exact solid-harmonic recurrence.",
        )

    if canon == "helmholtz":
        k_val = 1.0 if k is None else float(k)
        if k_val < 0.0:
            raise ValueError(f"Helmholtz wavenumber k must be >= 0, got {k_val!r}")
        if k_val <= tol:
            return PDESymmetryResult(
                family="laplace",
                dim=dim,
                has_recurrence=True,
                affine_matrix=l_mat,
                drift_vector=None,
                effective_wavenumber=0.0,
                vector_components=1,
                recommended_basis="recurrence",
                reason="Helmholtz with k = 0 reduces to Laplace.",
            )
        c_eff_h = (k_val * k_val) / iso_scale if l_mat is None else (k_val * k_val)
        return PDESymmetryResult(
            family="helmholtz",
            dim=dim,
            has_recurrence=True,
            affine_matrix=l_mat,
            drift_vector=None,
            effective_wavenumber=c_eff_h,
            vector_components=1,
            recommended_basis="recurrence",
            reason=(
                f"Canonical Helmholtz PDE (k={math.sqrt(c_eff_h):g}) admits "
                "Bessel-harmonic recurrence."
            ),
        )

    if canon == "yukawa":
        kap = 1.0 if kappa is None else float(kappa)
        if kap < 0.0:
            raise ValueError(f"Yukawa kappa must be >= 0, got {kap!r}")
        if kap <= tol:
            return PDESymmetryResult(
                family="laplace",
                dim=dim,
                has_recurrence=True,
                affine_matrix=l_mat,
                drift_vector=None,
                effective_wavenumber=0.0,
                vector_components=1,
                recommended_basis="recurrence",
                reason="Yukawa with kappa = 0 reduces to Laplace.",
            )
        c_eff_y = -((kap * kap) / iso_scale if l_mat is None else (kap * kap))
        return PDESymmetryResult(
            family="yukawa",
            dim=dim,
            has_recurrence=True,
            affine_matrix=l_mat,
            drift_vector=None,
            effective_wavenumber=c_eff_y,
            vector_components=1,
            recommended_basis="recurrence",
            reason=(
                f"Canonical Yukawa PDE (kappa={math.sqrt(-c_eff_y):g}) admits "
                "modified-Bessel recurrence."
            ),
        )

    if canon == "convection_diffusion":
        if drift is None:
            b_raw = np.zeros(dim, dtype=np.float64)
            b_raw[0] = 1.0
        else:
            b_raw = np.asarray(drift, dtype=np.float64)
            if b_raw.shape != (dim,):
                raise ValueError(f"drift must have length {dim}, got {b_raw.shape}")
        c_zero = 0.0
        if k is not None:
            c_zero = float(k) ** 2
        elif kappa is not None:
            c_zero = -(float(kappa) ** 2)
        if l_mat is None:
            b_tilde = b_raw / iso_scale
            c_tilde = float((c_zero / iso_scale) - float(np.dot(b_tilde, b_tilde)))
        else:
            b_tilde = np.linalg.solve(l_mat, b_raw)
            c_tilde = float(c_zero - float(np.dot(b_tilde, b_tilde)))
        drift_out = (
            None
            if float(np.linalg.norm(b_tilde)) <= tol
            else np.ascontiguousarray(b_tilde, dtype=np.float64)
        )
        if abs(c_tilde) <= tol:
            fam: SymmetryFamily = "laplace"
            c_eff = 0.0
        elif c_tilde > 0.0:
            fam = "helmholtz"
            c_eff = c_tilde
        else:
            fam = "yukawa"
            c_eff = c_tilde
        return PDESymmetryResult(
            family=fam,
            dim=dim,
            has_recurrence=True,
            affine_matrix=l_mat,
            drift_vector=drift_out,
            effective_wavenumber=c_eff,
            vector_components=1,
            recommended_basis="recurrence",
            reason=(
                f"Convection-diffusion reduces to {fam} via exponential drift gauge."
            ),
        )

    if canon == "biharmonic":
        return PDESymmetryResult(
            family="polyharmonic",
            dim=dim,
            has_recurrence=True,
            affine_matrix=l_mat,
            drift_vector=None,
            effective_wavenumber=((0.0 + 0.0j, 2),),
            vector_components=1,
            recommended_basis="recurrence",
            reason="Biharmonic PDE admits Almansi-Jacobi L2(B^d) recurrence.",
        )

    if canon == "polyharmonic":
        m_ord = int(polyharmonic_order)
        if m_ord < 1:
            raise ValueError(f"polyharmonic_order must be >= 1, got {m_ord!r}")
        if m_ord == 1:
            return PDESymmetryResult(
                family="laplace",
                dim=dim,
                has_recurrence=True,
                affine_matrix=l_mat,
                drift_vector=None,
                effective_wavenumber=0.0,
                vector_components=1,
                recommended_basis="recurrence",
                reason="Polyharmonic order 1 is Laplace.",
            )
        return PDESymmetryResult(
            family="polyharmonic",
            dim=dim,
            has_recurrence=True,
            affine_matrix=l_mat,
            drift_vector=None,
            effective_wavenumber=((0.0 + 0.0j, m_ord),),
            vector_components=1,
            recommended_basis="recurrence",
            reason=(
                f"Polyharmonic Delta^{m_ord} admits Almansi-Jacobi L2(B^d) "
                "recurrence."
            ),
        )

    if canon == "screened_biharmonic":
        kap = 1.0 if kappa is None else float(kappa)
        if kap <= tol:
            return PDESymmetryResult(
                family="polyharmonic",
                dim=dim,
                has_recurrence=True,
                affine_matrix=l_mat,
                drift_vector=None,
                effective_wavenumber=((0.0 + 0.0j, 2),),
                vector_components=1,
                recommended_basis="recurrence",
                reason="Screened biharmonic with kappa=0 reduces to biharmonic.",
            )
        root_sb = (kap * kap) / iso_scale if l_mat is None else (kap * kap)
        return PDESymmetryResult(
            family="multi_helmholtz",
            dim=dim,
            has_recurrence=True,
            affine_matrix=l_mat,
            drift_vector=None,
            effective_wavenumber=((0.0 + 0.0j, 1), (complex(root_sb, 0.0), 1)),
            vector_components=1,
            recommended_basis="recurrence",
            reason=(
                f"Screened biharmonic (kappa={kap:g}) decomposes into "
                "Laplace + Yukawa recurrences."
            ),
        )

    if canon == "stokes":
        if viscosity <= 0.0:
            raise ValueError(f"Stokes viscosity must be > 0, got {viscosity!r}")
        return PDESymmetryResult(
            family="stokes",
            dim=dim,
            has_recurrence=True,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=dim + 1,
            recommended_basis="recurrence",
            reason=("2D Goursat" if dim == 2 else "3D Lamb 3-potential")
            + " Stokes recurrence basis (velocity + pressure).",
            viscosity=float(viscosity),
        )

    if canon == "navier":
        if dim != 3:
            return PDESymmetryResult(
                family="none",
                dim=dim,
                has_recurrence=False,
                affine_matrix=None,
                drift_vector=None,
                effective_wavenumber=None,
                vector_components=dim,
                recommended_basis="legendre",
                reason=(
                    "Papkovich-Neuber / Lamb Navier recurrence is implemented "
                    "for 3D."
                ),
            )
        if not (-1.0 < poisson_ratio < 0.5):
            raise ValueError(
                f"Poisson ratio must satisfy -1 < nu < 0.5, got {poisson_ratio!r}"
            )
        return PDESymmetryResult(
            family="navier",
            dim=3,
            has_recurrence=True,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=3,
            recommended_basis="recurrence",
            reason=(
                f"3D Navier elasticity (nu={poisson_ratio:g}) admits "
                "Papkovich-Neuber / Lamb recurrence."
            ),
            poisson_ratio=float(poisson_ratio),
        )

    # canon == "maxwell"
    if dim != 3:
        return PDESymmetryResult(
            family="none",
            dim=dim,
            has_recurrence=False,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=dim,
            recommended_basis="legendre",
            reason="Debye vector spherical wave recurrence for Maxwell is 3D.",
        )
    k_val = 1.0 if k is None else float(k)
    if k_val < 0.0:
        raise ValueError(f"Maxwell wavenumber k must be >= 0, got {k_val!r}")
    return PDESymmetryResult(
        family="maxwell",
        dim=3,
        has_recurrence=True,
        affine_matrix=None,
        drift_vector=None,
        effective_wavenumber=k_val,
        vector_components=3,
        recommended_basis="recurrence",
        reason=(
            f"3D time-harmonic Maxwell (k={k_val:g}) admits Debye M/N recurrence."
        ),
    )


def detect_pde_symmetry(
    pde: Any,
    *,
    dim: int | None = None,
    diff_vars: Sequence[Any] | None = None,
    params: Mapping[Any, float | complex] | None = None,
    k: float | None = None,
    kappa: float | None = None,
    polyharmonic_order: int = 2,
    drift: Sequence[float] | None = None,
    anisotropy: np.ndarray | None = None,
    poisson_ratio: float = 0.25,
    viscosity: float = 1.0,
    tol: float = 1e-12,
) -> PDESymmetryResult:
    """Detect rotational/affine-gauge PDE symmetry and recurrence reduction.

    Parameters
    ----------
    pde:
        One of:

        - A canonical string (``"laplace"``, ``"helmholtz"``, ``"yukawa"``,
          ``"biharmonic"``, ``"screened_biharmonic"``, ``"polyharmonic"``,
          ``"stokes"``, ``"navier"``, ``"maxwell"``,
          ``"convection_diffusion"``).
        - A multi-index polynomial dict ``{(alpha_0, ..., alpha_{d-1}): coeff}``
          representing :math:`P(\\partial) u = \\sum_\\alpha c_\\alpha
          \\partial^\\alpha u = 0`.
        - A SymPy or Pymbolic polynomial expression in ``(dx, dy[, dz])``,
          ``(xi_x, xi_y[, xi_z])``, ``(x, y[, z])``, or explicit *diff_vars*.
        - A :mod:`sumpy` or :mod:`volumential` kernel object.
    dim:
        Spatial dimension (``2`` or ``3``). Inferred from *pde* when omitted
        (defaults to ``3`` for canonical strings).
    diff_vars:
        Explicit differential variable tuple for SymPy/Pymbolic expressions.
    params:
        Numeric parameter substitutions for symbolic expressions or kernels.
    k:
        Wavenumber for canonical ``"helmholtz"`` or ``"maxwell"`` strings.
    kappa:
        Screening parameter for ``"yukawa"`` or ``"screened_biharmonic"``.
    polyharmonic_order:
        Order :math:`m` for canonical ``"polyharmonic"`` (:math:`\\Delta^m`).
    drift:
        Drift vector :math:`\\mathbf{b}` for ``"convection_diffusion"``.
    anisotropy:
        Optional SPD diffusion matrix :math:`A` for canonical scalar strings.
    poisson_ratio:
        Poisson ratio :math:`\\nu` for 3D ``"navier"``.
    viscosity:
        Dynamic viscosity :math:`\\mu` for ``"stokes"``.
    tol:
        Numerical tolerance for symmetry and SPD checks.

    Returns
    -------
    PDESymmetryResult
        Typed classification, affine/gauge transformation parameters, and basis
        recommendation.
    """
    if isinstance(pde, PDESymmetryResult):
        return pde

    if isinstance(pde, str):
        d = _validate_dim(3 if dim is None else dim)
        return _detect_from_canonical_string(
            pde,
            d,
            k=k,
            kappa=kappa,
            polyharmonic_order=polyharmonic_order,
            drift=drift,
            anisotropy=anisotropy,
            poisson_ratio=poisson_ratio,
            viscosity=viscosity,
            tol=tol,
        )

    if isinstance(pde, Mapping):
        terms, d = _clean_terms_dict(pde, dim=dim, tol=tol)
    elif (
        hasattr(pde, "get_pde_as_diff_op")
        or hasattr(pde, "eqs")
        or (
            any(
                tag in type(pde).__name__.lower()
                for tag in ("stokes", "navier", "elastic", "maxwell")
            )
            and not hasattr(pde, "free_symbols")
        )
    ):
        parsed, d, extra = _parse_sumpy_or_kernel_object(pde, dim, params)
        if isinstance(parsed, str):
            return _detect_from_canonical_string(
                parsed,
                d,
                k=extra.get("k", k),
                kappa=kappa,
                poisson_ratio=extra.get("poisson_ratio", poisson_ratio),
                viscosity=extra.get("viscosity", viscosity),
                tol=tol,
            )
        terms = parsed
    else:
        terms, d = _parse_symbolic_expr_to_terms(pde, dim, diff_vars, params)

    if not terms:
        return PDESymmetryResult(
            family="none",
            dim=d,
            has_recurrence=False,
            affine_matrix=None,
            drift_vector=None,
            effective_wavenumber=None,
            vector_components=1,
            recommended_basis="legendre",
            reason="Zero PDE operator has no elliptic recurrence.",
        )

    degree = max(sum(alpha) for alpha in terms)
    if degree == 2:
        return _detect_second_order_scalar(terms, d, tol=tol)
    if degree >= 4 and (degree & 1) == 0:
        return _detect_higher_order_scalar(terms, d, degree, tol=tol)

    return PDESymmetryResult(
        family="none",
        dim=d,
        has_recurrence=False,
        affine_matrix=None,
        drift_vector=None,
        effective_wavenumber=None,
        vector_components=1,
        recommended_basis="legendre",
        reason=(
            f"Scalar PDE of degree {degree} does not admit rotational recurrence."
        ),
    )


def select_pde_basis(
    pde: Any,
    order: int,
    dim: int = 3,
    domain: DomainChoice = "cube",
    tol: float = 1e-12,
    **kwargs: Any,
) -> BasisChoice:
    """Select ``"recurrence"`` vs ``"legendre"`` basis for a PDE and order.

    Returns ``"recurrence"`` when :func:`detect_pde_symmetry` finds an exact
    recurrence reduction and either ``domain == "ball"``, ``dim == 2``, or
    ``order <= 36`` (above which cube-corner conditioning favors orthonormal
    Legendre); otherwise returns ``"legendre"``.
    """
    p = int(order)
    if p < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    if domain not in ("cube", "ball"):
        raise ValueError(f"domain must be 'cube' or 'ball', got {domain!r}")
    sym = detect_pde_symmetry(pde, dim=dim, tol=tol, **kwargs)
    if sym.has_recurrence and (domain == "ball" or sym.dim == 2 or p <= 36):
        return "recurrence"
    return "legendre"


__all__ = [
    "BasisChoice",
    "DomainChoice",
    "PDESymmetryResult",
    "SymmetryFamily",
    "detect_pde_symmetry",
    "select_pde_basis",
]
