# SPDX-License-Identifier: MIT
"""Symbolic PDE symmetry detector and basis selector for Wave-14d."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np


SymmetryFamily = Literal[
    "laplace", "helmholtz", "yukawa", "polyharmonic",
    "multi_helmholtz", "stokes", "navier", "maxwell", "none",
]
BasisChoice = Literal["recurrence", "legendre"]
DomainChoice = Literal["cube", "ball"]
_Arr = np.ndarray
_MI = tuple[int, ...]
_Terms = dict[_MI, complex]
_Roots = tuple[tuple[complex, int], ...]

_CANONICAL_STRING_ALIASES: dict[str, str] = {
    a: f for f, ks in (
        ("laplace", "laplace laplacian harmonic"), ("helmholtz", "helmholtz"),
        ("yukawa", "yukawa screened_laplace modified_helmholtz"),
        ("biharmonic", "biharmonic"), ("polyharmonic", "polyharmonic"),
        ("screened_biharmonic", "screened_biharmonic modified_biharmonic"),
        ("stokes", "stokes stokeslet"), ("maxwell", "maxwell"),
        ("navier", "navier elasticity linear_elasticity"),
        ("convection_diffusion", "convection_diffusion advection_diffusion"),
    ) for a in ks.split()}

@dataclass(frozen=True)
class PDESymmetryResult:
    """Result of symbolic PDE symmetry analysis."""

    family: SymmetryFamily
    dim: int
    has_recurrence: bool
    affine_matrix: _Arr | None
    drift_vector: _Arr | None
    effective_wavenumber: float | _Roots | None
    vector_components: int
    recommended_basis: BasisChoice
    reason: str
    poisson_ratio: float | None = None
    viscosity: float | None = None

    @property
    def k(self) -> float | None:
        """Helmholtz or Maxwell wavenumber :math:`k > 0`, if applicable."""
        ew = self.effective_wavenumber
        if isinstance(ew, (int, float)):
            if self.family == "helmholtz":
                return math.sqrt(max(float(ew), 0.0))
            return float(ew) if self.family == "maxwell" else None
        return None

    @property
    def kappa(self) -> float | None:
        """Yukawa screening parameter :math:`\\kappa > 0`, if applicable."""
        ew = self.effective_wavenumber
        return (math.sqrt(max(-float(ew), 0.0)) if self.family == "yukawa"
                and isinstance(ew, (int, float)) else None)

    @property
    def polyharmonic_order(self) -> int | None:
        """Order :math:`m` for polyharmonic :math:`\\Delta^m u = 0`."""
        ew = self.effective_wavenumber
        return (int(ew[0][1]) if self.family == "polyharmonic"
                and isinstance(ew, tuple) and len(ew) == 1 else None)

    @property
    def inv_affine_matrix(self) -> _Arr | None:
        """Inverse coordinate map :math:`L^{-1}` (or ``None`` if isotropic)."""
        am = self.affine_matrix
        return None if am is None else np.linalg.inv(am)

def _mk(
    family: SymmetryFamily, dim: int, reason: str, *, affine: _Arr | None = None,
    drift: _Arr | None = None, eff_k: float | _Roots | None = None, vec: int = 1,
    nu: float | None = None, mu: float | None = None,
) -> PDESymmetryResult:
    """Construct a :class:`PDESymmetryResult` for *family* (or ``"none"``)."""
    ok = family != "none"
    return PDESymmetryResult(family, dim, ok, affine, drift, eff_k, vec,
                             "recurrence" if ok else "legendre", reason, nu, mu)

def _vdim(dim: int) -> int:
    """Validate that spatial dimension is 2 or 3."""
    if int(dim) not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim!r}")
    return int(dim)

def _ax(dim: int, axis: int, deg: int) -> _MI:
    """Return multi-index with *deg* at *axis* and zeros elsewhere."""
    return tuple(deg if k == axis else 0 for k in range(dim))

def _has_imag(terms: _Terms, tol: float) -> bool:
    """Return True if any coefficient has a non-negligible imaginary part."""
    return any(abs(v.imag) > tol * max(1.0, abs(v.real)) for v in terms.values())

def _to_scalar(val: Any) -> float | complex:
    """Convert a numeric, SymPy, or Pymbolic scalar coefficient."""
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val)
    try:
        c = complex(val)
    except TypeError as exc:
        raise ValueError(f"Free symbols in {val!r}; pass params={{...}}.") from exc
    return float(c.real) if abs(c.imag) <= 1e-15 * max(1.0, abs(c.real)) else c

def _clean_terms_dict(
    raw: Mapping[Any, Any], dim: int | None = None, *, tol: float = 1e-14
) -> tuple[_Terms, int]:
    """Validate and clean a multi-index PDE dictionary."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"Expected Mapping for PDE terms, got {type(raw).__name__}")
    inf, acc = None if dim is None else _vdim(dim), {}
    for ra, rc in raw.items():
        if isinstance(ra, (str, bytes)) or not isinstance(ra, Sequence):
            raise TypeError(f"Multi-index must be int sequence, got {ra!r}")
        a = tuple(int(x) for x in ra)
        inf = _vdim(len(a)) if inf is None else inf
        if any(x < 0 for x in a) or len(a) != inf:
            raise ValueError(f"Invalid multi-index {a!r} for dim={inf}")
        c = complex(_to_scalar(rc))
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            raise ValueError(f"Non-finite coefficient for {a!r}: {rc!r}")
        acc[a] = acc.get(a, 0.0j) + c
    if inf is None:
        raise ValueError("Cannot infer dimension from empty PDE term dictionary.")
    mx = max((abs(v) for v in acc.values()), default=0.0)
    return ({a: v for a, v in acc.items() if abs(v) > tol * mx}
            if mx > 0.0 else {}), inf

def _sympy_subs(params: Mapping[Any, float | complex] | None) -> dict[Any, Any]:
    """Build a SymPy substitution dictionary for Symbol and string keys."""
    if not params:
        return {}
    import sympy as sp

    return {ks: vp for kp, vp in params.items() for ks in (sp.Symbol(str(kp)), kp)}

def _parse_sumpy_or_kernel_object(
    pde: Any, dim: int | None, params: Mapping[Any, float | complex] | None
) -> tuple[str | _Terms, int, dict[str, Any]]:
    """Extract PDE terms or canonical vector family from a kernel object."""
    cn, pm, kd = type(pde).__name__.lower(), params or {}, getattr(pde, "dim", dim)
    for tags, fam, pk, ak, dflt, ok in (
        (("stokes",), "stokes", "mu", "viscosity", 1.0, "viscosity"),
        (("navier", "elastic"), "navier", "nu", "", 0.25, "poisson_ratio"),
        (("maxwell",), "maxwell", "k", "", 1.0, "k"),
    ):
        if any(t in cn for t in tags):
            fb = getattr(pde, ak, dflt) if ak else dflt
            return fam, _vdim(3 if kd is None else kd), {
                ok: float(np.real(pm.get(pk, fb)))}
    op = pde.get_pde_as_diff_op() if hasattr(pde, "get_pde_as_diff_op") else pde
    if not hasattr(op, "eqs") or len(op.eqs) != 1:
        raise ValueError(f"Unsupported PDE object {type(pde).__name__}")
    subs, raw = _sympy_subs(pm), {}
    for did, ce in op.eqs[0].items():
        mi = tuple(int(bi) for bi in did.mi)
        cv = ce.subs(subs) if subs and hasattr(ce, "subs") else ce
        raw[mi] = raw.get(mi, 0.0j) + complex(_to_scalar(cv))
    return (*_clean_terms_dict(
        raw, dim=int(getattr(op, "dim", len(next(iter(raw)))))), {})

def _parse_symbolic_expr_to_terms(
    expr: Any, dim: int | None, diff_vars: Sequence[Any] | None,
    params: Mapping[Any, float | complex] | None,
) -> tuple[_Terms, int]:
    """Parse a SymPy or Pymbolic polynomial into multi-index PDE terms."""
    import sympy as sp

    se, mp = expr, None
    if not isinstance(se, sp.Basic):
        try:
            from pymbolic.interop.sympy import PymbolicToSympyMapper

            mp = PymbolicToSympyMapper()
            se = mp(expr)
        except Exception as exc:
            raise TypeError(f"Unsupported PDE expr {type(expr).__name__}") from exc
    se = se.subs(_sympy_subs(params)) if params else se
    if diff_vars is not None:
        sv = [sp.Symbol(v) if isinstance(v, str)
              else (v if isinstance(v, sp.Basic) or mp is None else mp(v))
              for v in diff_vars]
    else:
        fm = {str(getattr(s, "name", s)): s for s in se.free_symbols}
        grp = next((g for g in (("dx", "dy", "dz"), ("xi_x", "xi_y", "xi_z"),
                                ("x", "y", "z")) if any(n in fm for n in g)), None)
        if grp is None:
            raise ValueError("Cannot infer diff_vars; pass diff_vars=(...).")
        d = _vdim((3 if grp[2] in fm else 2) if dim is None else dim)
        sv = [fm.get(grp[i], sp.Symbol(grp[i])) for i in range(d)]
    return _clean_terms_dict(
        {tuple(int(b) for b in m): complex(_to_scalar(c))
         for m, c in sp.Poly(sp.expand(se), *sv).terms()}, dim=_vdim(len(sv)))

def _spd_sqrt_and_iso_check(
    a_mat: _Arr, *, tol: float
) -> tuple[bool, _Arr | None, float]:
    """Check whether symmetric *a_mat* is SPD and compute :math:`L=A^{1/2}`."""
    a_sym = 0.5 * (a_mat + a_mat.T)
    if float(np.max(np.abs(a_mat - a_sym))) > tol * max(
        1.0, float(np.max(np.abs(a_mat)))):
        return False, None, 1.0
    ev, vec = np.linalg.eigh(a_sym)
    mx, mn, mev = float(np.max(ev)), float(np.min(ev)), float(np.mean(ev))
    if mx <= 0.0 or mn <= tol * mx:
        return False, None, 1.0
    if float(np.max(np.abs(a_sym - mev * np.eye(a_mat.shape[0])))) <= tol * mx:
        return True, None, mev
    lm = (vec * np.sqrt(ev)[None]) @ vec.T
    return True, np.ascontiguousarray(0.5 * (lm + lm.T)), 1.0

def _compose_linear_poly(
    terms: _Terms, mat: _Arr, shift: _Arr | None = None
) -> _Terms:
    """Compute polynomial :math:`P(M\\tilde{\\boldsymbol{\\xi}}+\\mathbf{s})`."""
    d, z = int(mat.shape[0]), (0,) * int(mat.shape[0])

    def _mul(p1: _Terms, p2: _Terms) -> _Terms:
        """Multiply two *d*-dimensional multi-index polynomials."""
        out: _Terms = {}
        for a1, c1 in p1.items():
            for a2, c2 in p2.items():
                k = tuple(a1[i] + a2[i] for i in range(d))
                out[k] = out.get(k, 0.0j) + c1 * c2
        return out

    sv = np.zeros(d) if shift is None else np.asarray(shift, np.float64)
    pows: list[list[_Terms]] = []
    for i in range(d):
        lf = {_ax(d, j, 1): complex(mat[i, j])
              for j in range(d) if abs(mat[i, j]) > 0}
        if abs(sv[i]) > 0.0:
            lf[z] = complex(sv[i])
        ps: list[_Terms] = [{z: 1.0 + 0.0j}]
        for _ in range(max((a[i] for a in terms), default=0)):
            ps.append(_mul(ps[-1], lf))
        pows.append(ps)
    res: _Terms = {}
    for a, c in terms.items():
        if abs(c) > 0.0:
            tp: _Terms = {z: c}
            for i, ai in enumerate(a):
                tp = _mul(tp, pows[i][ai]) if ai > 0 else tp
            for k, vc in tp.items():
                res[k] = res.get(k, 0.0j) + vc
    return res

def _norm_sq_power_poly(dim: int, j: int) -> dict[_MI, float]:
    """Return exact expansion of :math:`(\\sum_{i=0}^{d-1} \\xi_i^2)^j`."""
    if dim == 2:
        return {(2 * k, 2 * (j - k)): float(math.comb(j, k)) for k in range(j + 1)}
    return {(2 * k0, 2 * k1, 2 * (j - k0 - k1)):
            float(math.comb(j, k0) * math.comb(j - k0, k1))
            for k0 in range(j + 1) for k1 in range(j - k0 + 1)}

def _cluster_roots(
    roots: _Arr, *, poly_desc: _Arr | None = None, tol: float = 1e-12
) -> _Roots:
    """Cluster polynomial roots into ``(root, multiplicity)`` pairs."""
    if roots.size == 0:
        return ()

    def _at(ct: float) -> _Roots:
        """Group roots within relative tolerance *ct*."""
        used, cl = np.zeros(roots.size, dtype=bool), []
        for i in range(roots.size):
            if not used[i]:
                mi = [j for j in range(i, roots.size) if not used[j]
                      and abs(roots[j] - roots[i]) <= ct * max(1.0, abs(roots[i]))]
                used[mi] = True
                mr = complex(np.mean(roots[mi]))
                cl.append((complex(0.0 if abs(mr.real) <= ct else mr.real,
                                   0.0 if abs(mr.imag) <= ct else mr.imag), len(mi)))
        return tuple(sorted(cl, key=lambda x: (abs(x[0]), x[0].real, x[0].imag)))

    if poly_desc is None:
        return _at(max(tol, 1e-6))
    rtol = max(10.0 * tol, 1e-11) * max(1.0, float(np.max(np.abs(poly_desc))))
    for ct in (1e-6, 1e-8, 1e-10, max(tol, 1e-12), 0.0):
        cand = _at(ct)
        if float(np.max(np.abs(
            np.poly([r for r, m in cand for _ in range(m)]) - poly_desc
        ))) <= rtol:
            return cand
    return _at(0.0)

def _reduce_2nd_order(
    b_vec: _Arr, c_val: float, l_mat: _Arr | None, iso_sc: float, dim: int,
    tol: float, prefix: str,
) -> PDESymmetryResult:
    """Apply affine/drift gauge reduction for a 2nd-order elliptic operator."""
    b_t, c_n = ((b_vec / iso_sc, c_val / iso_sc) if l_mat is None
                else (np.linalg.solve(l_mat, b_vec), c_val))
    c_t, c_ref, bn = (
        float(c_n - float(np.dot(b_t, b_t))), abs(c_n), float(np.linalg.norm(b_t)))
    drift = (None if bn <= tol * max(1.0, math.sqrt(c_ref))
             else np.ascontiguousarray(b_t, np.float64))
    if abs(c_t) <= tol * max(1.0, c_ref, bn * bn):
        fam: SymmetryFamily = "laplace"
        c_eff, desc = 0.0, "Laplace"
    elif c_t > 0.0:
        fam, c_eff, desc = "helmholtz", c_t, f"Helmholtz (k={math.sqrt(c_t):.6g})"
    else:
        fam, c_eff, desc = "yukawa", c_t, f"Yukawa (kappa={math.sqrt(-c_t):.6g})"
    return _mk(fam, dim, f"{prefix} -> {desc}.", affine=l_mat, drift=drift,
               eff_k=c_eff)

def _detect_second_order_scalar(
    terms: _Terms, dim: int, *, tol: float
) -> PDESymmetryResult:
    """Classify a 2nd-order constant-coefficient scalar PDE."""
    if _has_imag(terms, tol):
        return _mk("none", dim, "Complex 2nd-order PDE has no real SPD.")
    a_mat, b_vec, c_val = np.zeros((dim, dim)), np.zeros(dim), 0.0
    for alpha, cc in terms.items():
        cf, deg = float(cc.real), sum(alpha)
        if deg == 2:
            nz = [i for i, a in enumerate(alpha) if a > 0]
            if len(nz) == 1:
                a_mat[nz[0], nz[0]] += cf
            else:
                a_mat[nz[0], nz[1]] = a_mat[nz[1], nz[0]] = (
                    a_mat[nz[0], nz[1]] + 0.5 * cf)
        elif deg == 1:
            b_vec[alpha.index(1)] += 0.5 * cf
        elif deg == 0:
            c_val += cf
    if float(np.trace(a_mat)) < 0.0:
        a_mat, b_vec, c_val = -a_mat, -b_vec, -c_val
    ok, l_mat, iso_sc = _spd_sqrt_and_iso_check(a_mat, tol=tol)
    return (_reduce_2nd_order(b_vec, c_val, l_mat, iso_sc, dim, tol, "2nd-order PDE")
            if ok else _mk("none", dim, "Principal 2nd-order symbol is not SPD."))

def _detect_higher_order_scalar(
    terms: _Terms, dim: int, degree: int, *, tol: float
) -> PDESymmetryResult:
    """Classify a higher-order even-degree scalar PDE for affine isotropy."""
    if degree < 4 or (degree & 1) != 0 or _has_imag(terms, tol):
        return _mk("none", dim, f"Degree {degree} or complex PDE unsupported.")
    m, max_c = degree // 2, max((abs(v.real) for v in terms.values()), default=0.0)
    if max_c == 0.0:
        return _mk("none", dim, "Higher-order operator is identically zero.")
    r_t = {a: complex(v.real / max_c, 0.0) for a, v in terms.items()}
    a_mat = np.zeros((dim, dim))
    for i in range(dim):
        ci = float(r_t.get(_ax(dim, i, degree), 0.0j).real)
        if i == 0 and ci < -tol:
            r_t, ci = {a: -v for a, v in r_t.items()}, -ci
        if ci <= tol:
            return _mk("none", dim, "Principal part not positive along axes.")
        a_mat[i, i] = ci ** (1.0 / m)
    for i in range(dim):
        for j in range(i + 1, dim):
            e_ij = float(r_t.get(tuple((degree - 1) if k == i else int(k == j)
                for k in range(dim)), 0.0j).real) / (2 * m * a_mat[i, i] ** (m - 1))
            e_ji = float(r_t.get(tuple((degree - 1) if k == j else int(k == i)
                for k in range(dim)), 0.0j).real) / (2 * m * a_mat[j, j] ** (m - 1))
            if abs(e_ij - e_ji) > 1e-8 * max(
                1.0, abs(e_ij), abs(e_ji), a_mat[i, i], a_mat[j, j]):
                return _mk("none", dim, "Principal symbol not quadratic power.")
            a_mat[i, j] = a_mat[j, i] = 0.5 * (e_ij + e_ji)
    ok, l_mat, iso_sc = _spd_sqrt_and_iso_check(a_mat, tol=tol)
    if not ok:
        return _mk("none", dim, "Extracted higher-order metric A is not SPD.")
    p_t = ({a: v / (iso_sc**m) for a, v in r_t.items()} if l_mat is None
           else _compose_linear_poly(r_t, np.linalg.inv(l_mat).T))
    b_t = np.array([float(p_t.get(_ax(dim, i, degree - 1), 0.0j).real) / (2 * m)
                    for i in range(dim)])
    drift = (np.ascontiguousarray(b_t, np.float64)
             if float(np.linalg.norm(b_t)) > tol else None)
    if drift is not None:
        p_t = _compose_linear_poly(p_t, np.eye(dim), shift=-b_t)
    ctol = max(tol, 1e-10) * max((abs(v) for v in p_t.values()), default=1.0)
    q_c = np.array([float(p_t.get(_ax(dim, 0, 2 * j), 0.0j).real)
                    for j in range(m + 1)])
    q_c[np.abs(q_c) <= ctol] = 0.0
    exp_d: dict[_MI, float] = {}
    for j in range(m + 1):
        for a, mult in (_norm_sq_power_poly(dim, j).items() if q_c[j] != 0 else ()):
            exp_d[a] = exp_d.get(a, 0.0) + q_c[j] * mult
    if any(abs(p_t.get(a, 0.0j) - exp_d.get(a, 0.0)) > ctol
           for a in (set(p_t) | set(exp_d))):
        return _mk("none", dim, "Higher-order PDE not rotationally invariant.")
    p_desc = q_c[::-1]
    if abs(p_desc[0]) <= ctol:
        return _mk("none", dim, "Degenerate leading polynomial Q(s).")
    p_desc = p_desc / p_desc[0]
    cl, rtol = _cluster_roots(np.roots(p_desc), poly_desc=p_desc, tol=tol), max(
        tol, 1e-10)
    if len(cl) == 1 and abs(cl[0][0]) <= rtol:
        return _mk("polyharmonic", dim, f"Higher-order -> Delta^{m}.",
                   affine=l_mat, drift=drift, eff_k=cl)
    for rv, rm in cl:
        if abs(rv.imag) > rtol * max(1.0, abs(rv.real)) or (
            abs(rv.real) > rtol and rm > 1):
            return _mk("none", dim, f"Unsupported root ({rv!r}, mult={rm}).")
    return _mk("multi_helmholtz", dim, f"Higher-order -> multi-Helmholtz {degree}.",
               affine=l_mat, drift=drift, eff_k=cl)

def _detect_from_canonical_string(
    name: str, dim: int, *, k: float | None = None, kappa: float | None = None,
    polyharmonic_order: int = 2, drift: Sequence[float] | None = None,
    anisotropy: _Arr | None = None, poisson_ratio: float = 0.25,
    viscosity: float = 1.0, tol: float = 1e-12,
) -> PDESymmetryResult:
    """Resolve a canonical PDE family string into a :class:`PDESymmetryResult`."""
    canon = _CANONICAL_STRING_ALIASES.get(
        name.strip().lower().replace("-", "_").replace(" ", "_"))
    if canon is None:
        return _mk("none", dim, f"Unknown canonical PDE {name!r}.")
    l_mat, iso_sc = None, 1.0
    if anisotropy is not None:
        a_arr = np.asarray(anisotropy, np.float64)
        if a_arr.shape != (dim, dim):
            raise ValueError(f"anisotropy must have shape {(dim, dim)}")
        ok, l_mat, iso_sc = _spd_sqrt_and_iso_check(a_arr, tol=tol)
        if not ok:
            return _mk("none", dim, "Anisotropy tensor is not strictly SPD.")
    if canon in ("laplace", "helmholtz", "yukawa", "convection_diffusion"):
        b_raw, c0 = np.zeros(dim, np.float64), 0.0
        if canon in ("helmholtz", "yukawa"):
            val = float(1.0 if (p0 := k if canon == "helmholtz" else kappa) is None
                        else p0)
            if val < 0.0:
                raise ValueError(f"{canon} param must be >= 0, got {val!r}")
            c0 = (val * val) if canon == "helmholtz" else -(val * val)
        elif canon == "convection_diffusion":
            b_raw = (np.eye(1, dim)[0] if drift is None
                     else np.asarray(drift, float))
            if b_raw.shape != (dim,):
                raise ValueError(f"drift must have length {dim}")
            c0 = ((float(k) ** 2) if k is not None
                  else (-(float(kappa) ** 2) if kappa is not None else 0.0))
        return _reduce_2nd_order(b_raw, c0, l_mat, iso_sc, dim, tol, f"PDE {canon}")
    if canon in ("biharmonic", "polyharmonic"):
        m_ord = 2 if canon == "biharmonic" else int(polyharmonic_order)
        if m_ord < 1:
            raise ValueError(f"polyharmonic_order must be >= 1, got {m_ord!r}")
        return (_mk("laplace", dim, "Delta^1.", affine=l_mat, eff_k=0.0)
                if m_ord == 1 else _mk("polyharmonic", dim, f"Delta^{m_ord}.",
                                       affine=l_mat, eff_k=((0.0j, m_ord),)))
    if canon == "screened_biharmonic":
        kap = 1.0 if kappa is None else float(kappa)
        if kap <= tol:
            return _mk("polyharmonic", dim, "Zero-kappa screened biharmonic.",
                       affine=l_mat, eff_k=((0.0j, 2),))
        rsb = (kap * kap) / (iso_sc if l_mat is None else 1.0)
        return _mk("multi_helmholtz", dim, f"Screened biharmonic ({kap:g}).",
                   affine=l_mat, eff_k=((0.0j, 1), (complex(rsb, 0.0), 1)))
    if canon == "stokes":
        if viscosity <= 0.0:
            raise ValueError(f"Stokes viscosity must be > 0, got {viscosity!r}")
        return _mk("stokes", dim, f"{dim}D Stokes.", vec=dim + 1,
                   mu=float(viscosity))
    if dim != 3:
        return _mk("none", dim, f"{canon} is 3D-only.", vec=dim)
    if canon == "navier":
        if not (-1.0 < poisson_ratio < 0.5):
            raise ValueError(f"Poisson ratio out of (-1, 0.5): {poisson_ratio!r}")
        return _mk("navier", 3, f"3D Navier ({poisson_ratio:g}).",
                   vec=3, nu=float(poisson_ratio))
    kv = 1.0 if k is None else float(k)
    if kv < 0.0:
        raise ValueError(f"Maxwell k must be >= 0, got {kv!r}")
    return _mk("maxwell", 3, f"3D Maxwell (k={kv:g}).", eff_k=kv, vec=3)

def detect_pde_symmetry(
    pde: Any, *, dim: int | None = None, diff_vars: Sequence[Any] | None = None,
    params: Mapping[Any, float | complex] | None = None, k: float | None = None,
    kappa: float | None = None, polyharmonic_order: int = 2,
    drift: Sequence[float] | None = None, anisotropy: _Arr | None = None,
    poisson_ratio: float = 0.25, viscosity: float = 1.0, tol: float = 1e-12,
) -> PDESymmetryResult:
    """Detect rotational/affine-gauge PDE symmetry and recurrence reduction."""
    if isinstance(pde, PDESymmetryResult):
        return pde
    skw: dict[str, Any] = {
        "k": k, "kappa": kappa, "polyharmonic_order": polyharmonic_order,
        "drift": drift, "anisotropy": anisotropy, "poisson_ratio": poisson_ratio,
        "viscosity": viscosity, "tol": tol}
    if isinstance(pde, str):
        return _detect_from_canonical_string(pde, _vdim(3 if dim is None else dim),
                                             **skw)
    if isinstance(pde, Mapping):
        terms, d = _clean_terms_dict(pde, dim=dim, tol=tol)
    elif (hasattr(pde, "get_pde_as_diff_op") or hasattr(pde, "eqs")
          or (any(t in type(pde).__name__.lower()
                  for t in ("stokes", "navier", "elastic", "maxwell"))
              and not hasattr(pde, "free_symbols"))):
        parsed, d, ex = _parse_sumpy_or_kernel_object(pde, dim, params)
        if isinstance(parsed, str):
            return _detect_from_canonical_string(parsed, d, **{**skw, **ex})
        terms = parsed
    else:
        terms, d = _parse_symbolic_expr_to_terms(pde, dim, diff_vars, params)
    if not terms:
        return _mk("none", d, "Zero PDE operator has no elliptic recurrence.")
    deg = max(sum(a) for a in terms)
    if deg == 2:
        return _detect_second_order_scalar(terms, d, tol=tol)
    if deg >= 4 and (deg & 1) == 0:
        return _detect_higher_order_scalar(terms, d, deg, tol=tol)
    return _mk("none", d, f"Degree {deg} PDE has no rotational recurrence.")

def select_pde_basis(
    pde: Any, order: int, dim: int = 3, domain: DomainChoice = "cube",
    tol: float = 1e-12, **kwargs: Any,
) -> BasisChoice:
    """Select ``"recurrence"`` vs ``"legendre"`` basis for a PDE and order."""
    p = int(order)
    if p < 0 or domain not in ("cube", "ball"):
        raise ValueError(f"Invalid order={order!r} or domain={domain!r}")
    sym = detect_pde_symmetry(pde, dim=dim, tol=tol, **kwargs)
    return ("recurrence" if sym.has_recurrence
            and (domain == "ball" or sym.dim == 2 or p <= 36) else "legendre")

__all__ = [
    "BasisChoice", "DomainChoice", "PDESymmetryResult",
    "SymmetryFamily", "detect_pde_symmetry", "select_pde_basis",
]
