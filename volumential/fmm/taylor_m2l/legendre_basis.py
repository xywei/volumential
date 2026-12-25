# SPDX-License-Identifier: MIT
"""Orthonormal PDE-conforming Legendre basis and Spherical Bessel M2L projection.

Implements Wave-14a's unconditionally well-conditioned (:math:`\\kappa_2(Q) = 1`)
orthonormal Legendre polynomial basis on :math:`[-\\tfrac{1}{2}, \\tfrac{1}{2}]^d`
for :math:`d \\in \\{1, 2, 3\\}`:

1. **Orthonormal Tensor Legendre & Exact Differentiation**:
   :math:`\\hat{P}_n(u) = \\sqrt{2n + 1}\\, P_n(2u)` with exact sparse
   upper-triangular differentiation matrices :math:`D_x, D_y, D_z`.
2. **Parity-Blocked Constant-Coefficient PDE Nullspace**:
   Computes :math:`Q = \\ker(\\Pi_{\\mathbb{P}_{p-m}} \\mathcal{L}(D_x, D_y, D_z))`
   via automatic reflection-parity-blocked Householder QR for arbitrary
   constant-coefficient linear PDEs
   :math:`\\mathcal{L}(\\partial) = \\sum c_{\\boldsymbol{\\beta}}
   \\partial^{\\boldsymbol{\\beta}}`
   (including fast specialized paths for Laplace, Yukawa, Helmholtz, Biharmonic,
   and shifted-PDE envelopes :math:`\\Delta + 2\\mathbf{a}\\cdot\\nabla`, plus
   arbitrary anisotropic elliptic, convection--diffusion, modified biharmonic,
   and symbolic SymPy/Pymbolic/:mod:`sumpy` PDEs), achieving
   :math:`\\kappa_2(Q) = 1.000` and strictly unitary axis swaps
   (:math:`\\|W^H W - I\\| < 10^{-13}`) even at :math:`p = 48, kb = 40`.
3. **Spherical Bessel / 1D-FFT-Bessel Plane-Wave Projection + :math:`L_z`
   Azimuthal Decoupling**:
   Projects orthonormal Legendre modes directly onto directional exponential
   rings using closed-form spherical Bessel transforms (:math:`j_a(\\lambda/2)`,
   :math:`i_g(s/2)`) in 1D/2D and 1D-FFT-Bessel in 3D, with exact
   :math:`L_z = x\\partial_y - y\\partial_x` azimuthal block-decoupling
   (:math:`O(n_\\lambda p^2)` radial T2E/E2T without matrix inversion) for
   axisymmetric homogeneous PDEs.
4. **Resonance-Free 2-Shell Collocation M2L / M2P / P2L & Per-Level Adaptive
   Order :math:`p(L)`**:
   Builds derivative-free, monomial-free M2L, M2P, and P2L operators for
   arbitrary kernels (including intermediate-frequency Helmholtz up to large
   :math:`kb`) and supports rectangular :math:`p_{\\text{child}} \\to
   p_{\\text{parent}}` Walsh--Hadamard M2M/L2L across tree levels.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.linalg import lapack as scipy_lapack, qr as scipy_qr
from scipy.special import spherical_in, spherical_jn

from volumential.fmm.taylor_m2l.basis import (
    DEFAULT_RHO,
    ParsedTaylorKernel,
    _canonical_full_multi_indices,
    _check_taylor_dim,
    _quantize_sigma,
    eval_kernel_direct,
    pack_sparse_block_verified,
)
from volumential.fmm.taylor_m2l.operators import (
    SVDConePairOps,
    SVDOperators,
    TaylorQuadratureRule,
    _canonical_quadrant_offsets,
    _compress_cone_pair_svd,
    _rotate_parsed_kernel_for_axis,
    build_taylor_quadrature,
    canonical_list2_cone_tables,
    select_taylor_m2l_order,
    symbolic_kernel_axis_refl_signs,
)


# ---------------------------------------------------------------------------
# 1. Exact 1D Orthonormal Legendre Operators on [-1/2, 1/2]
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def legendre_diff_matrix_1d(order: int) -> np.ndarray:
    """Return exact upper-triangular 1D differentiation matrix on
    :math:`\\hat{P}_n(u) = \\sqrt{2n + 1}\\, P_n(2u)` for :math:`u \\in
    [-\\tfrac{1}{2}, \\tfrac{1}{2}]`.
    """
    p = int(order)
    d_mat = np.zeros((p + 1, p + 1), dtype=np.float64)
    for n in range(1, p + 1):
        s_n = math.sqrt(2.0 * n + 1.0)
        for k in range(n - 1, -1, -2):
            d_mat[k, n] = 2.0 * s_n * math.sqrt(2.0 * k + 1.0)
    d_mat.setflags(write=False)
    return d_mat


@lru_cache(maxsize=256)
def legendre_diff_power_1d(order: int, deriv: int) -> np.ndarray:
    """Return exact 1D differentiation matrix power :math:`D_1^{\\text{deriv}}`
    on :math:`\\hat{P}_n(u)` over :math:`[-\\tfrac{1}{2}, \\tfrac{1}{2}]`.
    """
    p = int(order)
    k = int(deriv)
    if k < 0:
        raise ValueError(f"deriv must be >= 0, got {deriv!r}")
    if k == 0:
        eye = np.eye(p + 1, dtype=np.float64)
        eye.setflags(write=False)
        return eye
    if k == 1:
        return legendre_diff_matrix_1d(p)
    if k > p:
        z = np.zeros((p + 1, p + 1), dtype=np.float64)
        z.setflags(write=False)
        return z
    prev = legendre_diff_power_1d(p, k - 1)
    d1 = legendre_diff_matrix_1d(p)
    out = np.ascontiguousarray(d1 @ prev, dtype=np.float64)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=128)
def legendre_coord_matrix_1d(order: int) -> np.ndarray:
    """Return exact symmetric tridiagonal multiplication-by-:math:`u` matrix on
    :math:`\\hat{P}_n(u)` over :math:`[-\\tfrac{1}{2}, \\tfrac{1}{2}]`.
    """
    p = int(order)
    x_mat = np.zeros((p + 1, p + 1), dtype=np.float64)
    for n in range(p):
        val = float(n + 1) / (2.0 * math.sqrt((2.0 * n + 1.0) * (2.0 * n + 3.0)))
        x_mat[n + 1, n] = val
        x_mat[n, n + 1] = val
    x_mat.setflags(write=False)
    return x_mat


@lru_cache(maxsize=256)
def legendre_shift_matrix_1d(
    order_child: int,
    order_parent: int,
    half_sign: float = 1.0,
) -> np.ndarray:
    """Return exact 1D child-to-parent shift matrix ``S`` of shape
    ``(order_child + 1, order_parent + 1)``.

    Entry ``S[k, n]`` equals
    :math:`\\int_{-1/2}^{1/2} \\hat{P}_k(u)\\, \\hat{P}_n(\\tfrac{1}{2} u +
    \\tfrac{1}{4}\\,\\text{half\\_sign})\\, du`, computed to machine precision
    via Gauss--Legendre quadrature.
    """
    pc = int(order_child)
    pp = int(order_parent)
    sgn = 1.0 if float(half_sign) >= 0.0 else -1.0
    q = max(pc, pp) + 2
    t_gl, w_gl = leggauss(q)
    w_u = 0.5 * w_gl
    s_c = np.sqrt(2.0 * np.arange(pc + 1, dtype=np.float64) + 1.0)
    s_p = np.sqrt(2.0 * np.arange(pp + 1, dtype=np.float64) + 1.0)
    v_c = legvander(t_gl, pc) * s_c[None, :]
    v_p = legvander(0.5 * t_gl + 0.5 * sgn, pp) * s_p[None, :]
    s_1d = np.ascontiguousarray((v_c.T * w_u[None, :]) @ v_p, dtype=np.float64)
    # Zero sub-roundoff strictly lower entries (degree conservation)
    for k in range(pc + 1):
        for n in range(min(k, pp + 1)):
            s_1d[k, n] = 0.0
    s_1d.setflags(write=False)
    return s_1d


def legendre_exp_moments_1d(
    order: int,
    rate_s: float,
    *,
    with_weighted: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute exact 1D Legendre--exponential moments on
    :math:`[-\\tfrac{1}{2}, \\tfrac{1}{2}]`.

    Returns ``(e0, e1)`` where
    :math:`e_0[g] = \\int_{-1/2}^{1/2} \\hat{P}_g(z)\\, e^{s z}\\, dz =
    \\sqrt{2g + 1}\\, i_g(s/2)` and, when ``with_weighted=True``,
    :math:`e_1[g] = \\int_{-1/2}^{1/2} \\hat{P}_g(z)\\, (-s z)\\, e^{s z}\\, dz`.
    Uses :func:`scipy.special.spherical_in` for small/moderate :math:`|s|` and
    high-order Gauss--Legendre quadrature fallback if any entry overflows or is
    non-finite.
    """
    p = int(order)
    s = float(rate_s)
    n_vec = np.arange(p + 1, dtype=np.int32)
    s2 = np.sqrt(2.0 * n_vec.astype(np.float64) + 1.0)
    half_s = 0.5 * s

    if abs(half_s) < 1e-14:
        e0 = np.zeros(p + 1, dtype=np.float64)
        e0[0] = 1.0
        if not with_weighted:
            return e0, None
        e1 = np.zeros(p + 1, dtype=np.float64)
        return e0, e1

    # Modified spherical Bessel i_g(s/2) is exact and backward-stable for real s
    if s >= 0.0:
        ig = np.asarray(spherical_in(n_vec, half_s), dtype=np.float64)
    else:
        sgn_g = np.where((n_vec & 1) == 0, 1.0, -1.0)
        ig = sgn_g * np.asarray(spherical_in(n_vec, -half_s), dtype=np.float64)
    e0 = s2 * ig

    if not np.all(np.isfinite(e0)):
        q = max(p + 16, math.ceil(abs(s)) + 16)
        t_gl, w_gl = leggauss(q)
        z_gl = 0.5 * t_gl
        v_gl = legvander(t_gl, p) * s2[None, :]
        exp_z = np.exp(s * z_gl)
        e0 = (0.5 * w_gl * exp_z) @ v_gl

    if not with_weighted:
        return np.ascontiguousarray(e0, dtype=np.float64), None

    # Weighted moment: int P_hat_g(z) * (-s*z) * e^{s*z} dz using exact 1D X1
    # Need degree p+1 moment so boundary term at g=p is exact!
    e0_ext, _ = legendre_exp_moments_1d(p + 1, s, with_weighted=False)
    x1_ext = legendre_coord_matrix_1d(p + 1)
    e1 = (-s) * (x1_ext[: p + 1, :] @ e0_ext)
    return (
        np.ascontiguousarray(e0, dtype=np.float64),
        np.ascontiguousarray(e1, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# 2. Orthonormal PDE-Conforming Legendre Basis (1D, 2D, 3D + Shifted-PDE)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LegendreBasisSpec:
    """Orthonormal PDE-conforming :math:`d`-D Legendre basis specification.

    Stores the strictly orthonormal nullspace basis :math:`Q \\in
    \\mathbb{C}^{N_{\\text{full}} \\times N_{\\text{modes}}}` (real when
    ``is_complex=False``) spanning
    :math:`\\ker(\\Pi_{\\mathbb{P}_{p - m}} \\mathcal{L}(D_x, D_y, D_z))`
    inside the orthonormal tensor Legendre space :math:`\\mathbb{P}_p([-1/2,
    1/2]^d)`, where :math:`Q^H Q = I` (:math:`\\kappa_2(Q) = 1.000`).
    """

    order: int
    pde_order: int
    sigma_b: float
    shift_vec: tuple[complex, ...] | None
    full_ids: tuple[tuple[int, ...], ...]
    full_idx: dict[tuple[int, ...], int]
    q_mat: np.ndarray
    parities: np.ndarray
    degrees: np.ndarray
    b_norms: np.ndarray
    is_complex: bool = False
    rho: float = DEFAULT_RHO
    dim: int = 3
    basis_kind: str = "legendre"
    pde_terms: tuple[tuple[tuple[int, ...], complex], ...] | None = None
    parity_axes: tuple[int, ...] | None = None

    @property
    def n_full(self) -> int:
        """Number of uncompressed :math:`d`-D tensor Legendre modes."""
        return len(self.full_ids)

    @property
    def n_modes(self) -> int:
        """Number of PDE-conforming orthonormal Legendre basis modes."""
        return int(self.q_mat.shape[1])

    @property
    def has_full_orthant_parity(self) -> bool:
        """Whether every coordinate axis preserves reflection parity
        (enabling :math:`2^d`-reduced Walsh--Hadamard M2M/L2L)."""
        if self.parity_axes is None:
            return self.shift_vec is None
        return len(self.parity_axes) == self.dim


def normalize_pde_terms(
    pde_terms: Mapping[tuple[int, ...], float | complex],
    dim: int | None = None,
    *,
    box_extent: float = 1.0,
) -> dict[tuple[int, ...], float | complex]:
    """Validate, clean, and scale a constant-coefficient PDE mapping
    ``beta -> c_beta`` from physical coordinates to dimensionless box
    coordinates of side length *box_extent* via ``c_beta * box_extent**(-|beta|)``.
    """
    b_ext = float(box_extent)
    if not math.isfinite(b_ext) or b_ext <= 0.0:
        raise ValueError(f"box_extent must be finite and > 0, got {box_extent!r}")
    if not isinstance(pde_terms, Mapping):
        raise TypeError(
            f"pde_terms must be a Mapping, got {type(pde_terms).__name__}"
        )

    inferred_dim = None if dim is None else _check_taylor_dim(dim)
    cleaned: dict[tuple[int, ...], complex] = {}
    for raw_beta, raw_coeff in pde_terms.items():
        if not isinstance(raw_beta, Sequence) or isinstance(raw_beta, (str, bytes)):
            raise TypeError(
                f"PDE multi-index key must be a tuple of ints, got {raw_beta!r}"
            )
        beta = tuple(int(bi) for bi in raw_beta)
        if any(bi < 0 for bi in beta):
            raise ValueError(f"PDE multi-index entries must be >= 0, got {beta!r}")
        if inferred_dim is None:
            inferred_dim = _check_taylor_dim(len(beta))
        elif len(beta) != inferred_dim:
            raise ValueError(
                f"PDE multi-index {beta!r} length {len(beta)} does not match "
                f"dim={inferred_dim}"
            )
        c_val = complex(raw_coeff)
        if not (math.isfinite(c_val.real) and math.isfinite(c_val.imag)):
            raise ValueError(
                f"PDE coefficient for {beta!r} must be finite, got {raw_coeff!r}"
            )
        if abs(c_val) == 0.0:
            continue
        scaled = c_val * (b_ext ** (-sum(beta)))
        cleaned[beta] = cleaned.get(beta, 0.0j) + scaled

    out: dict[tuple[int, ...], float | complex] = {}
    for beta in sorted(cleaned):
        c_val = cleaned[beta]
        if abs(c_val) == 0.0:
            continue
        if abs(c_val.imag) <= 1e-15 * max(1.0, abs(c_val.real)):
            out[beta] = float(c_val.real)
        else:
            out[beta] = c_val
    return out


def pde_order_from_terms(
    pde_terms: Mapping[tuple[int, ...], float | complex],
) -> int:
    """Return total PDE order
    :math:`m = \\max_{\\boldsymbol{\\beta}} |\\boldsymbol{\\beta}|` for nonzero
    terms in *pde_terms*.
    """
    return max(
        (sum(beta) for beta, c in pde_terms.items() if abs(c) > 0.0), default=0
    )


def adjoint_pde_terms(
    pde_terms: Mapping[tuple[int, ...], float | complex],
) -> dict[tuple[int, ...], float | complex]:
    """Return the formal adjoint PDE terms
    :math:`\\mathcal{L}^*(\\partial) = \\sum_{\\boldsymbol{\\beta}}
    (-1)^{|\\boldsymbol{\\beta}|} c_{\\boldsymbol{\\beta}}
    \\partial^{\\boldsymbol{\\beta}}`.

    For a translation-invariant Green's function :math:`G(\\mathbf{y} -
    \\mathbf{x})` satisfying :math:`\\mathcal{L}_{\\mathbf{y}} G = 0`, the
    dependence on source coordinate :math:`\\mathbf{x}` satisfies
    :math:`\\mathcal{L}^*_{\\mathbf{x}} G = 0`.
    """
    out: dict[tuple[int, ...], float | complex] = {}
    for beta, coeff in pde_terms.items():
        if abs(coeff) == 0.0:
            continue
        sgn = -1.0 if (sum(beta) & 1) else 1.0
        out[beta] = sgn * coeff
    return out


def is_self_adjoint_pde(
    pde_terms: Mapping[tuple[int, ...], float | complex],
) -> bool:
    """Return whether :math:`\\ker(\\mathcal{L}^*) = \\ker(\\mathcal{L})`
    (i.e. all nonzero derivative orders :math:`|\\boldsymbol{\\beta}|` share
    the same parity).
    """
    par_set = {sum(beta) & 1 for beta, c in pde_terms.items() if abs(c) > 0.0}
    return len(par_set) <= 1


def detect_pde_parity_axes(
    pde_terms: Mapping[tuple[int, ...], float | complex],
    dim: int,
) -> tuple[tuple[int, ...], int]:
    """Detect axes along which :math:`\\mathcal{L}(\\partial)` preserves
    reflection parity.

    An axis :math:`j` preserves reflection parity iff all nonzero terms in
    *pde_terms* share the same parity of :math:`\\beta_j` (either all even or
    all odd). Returns ``(parity_axes, flip_mask)``, where bit ``bit_i`` of
    ``flip_mask`` is ``1`` when all nonzero terms have odd :math:`\\beta_j`
    along ``j = parity_axes[bit_i]``.
    """
    d = _check_taylor_dim(dim)
    nz_betas = [beta for beta, c in pde_terms.items() if abs(c) > 0.0]
    if not nz_betas:
        return tuple(range(d)), 0
    parity_axes: list[int] = []
    flip_mask = 0
    for ax in range(d):
        par_set = {int(beta[ax]) & 1 for beta in nz_betas}
        if len(par_set) <= 1:
            bit_i = len(parity_axes)
            parity_axes.append(ax)
            if par_set == {1}:
                flip_mask |= 1 << bit_i
    return tuple(parity_axes), flip_mask


def _to_scalar_coeff(val: Any) -> float | complex:
    """Convert a numeric or evaluated SymPy/Pymbolic constant into float/complex."""
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val)
    if isinstance(val, (complex, np.complexfloating)):
        c = complex(val)
        return float(c.real) if abs(c.imag) == 0.0 else c
    try:
        c = complex(val)
    except TypeError as exc:
        raise ValueError(
            f"PDE coefficient {val!r} contains unresolved free symbols; "
            "pass numeric values via params={...}."
        ) from exc
    return float(c.real) if abs(c.imag) == 0.0 else c


def parse_symbolic_pde(
    expr: Any,
    diff_vars: Sequence[Any] | None = None,
    *,
    box_extent: float = 1.0,
    params: Mapping[Any, float | complex] | None = None,
) -> dict[tuple[int, ...], float | complex]:
    """Parse a constant-coefficient linear PDE into box-scaled multi-index terms
    ``{beta: c_beta * box_extent**(-sum(beta))}``.

    Supports four input representations:

    1. A ``Mapping[tuple[int, ...], float | complex]`` of multi-index terms.
    2. A :mod:`sumpy` kernel exposing ``get_pde_as_diff_op()`` or a
       ``LinearPDESystemOperator`` exposing ``eqs`` (substituting *params*
       for symbolic kernel parameters such as ``k`` or ``lam``).
    3. A Pymbolic polynomial expression in *diff_vars* (converted via
       ``PymbolicToSympyMapper``).
    4. A SymPy polynomial expression in *diff_vars* (e.g. ``(dx, dy, dz)``).
    """
    if isinstance(expr, Mapping):
        return normalize_pde_terms(expr, box_extent=box_extent)

    import sympy as sp

    # 1. sumpy kernel or LinearPDESystemOperator
    diff_op = (
        expr.get_pde_as_diff_op() if hasattr(expr, "get_pde_as_diff_op") else expr
    )
    if hasattr(diff_op, "eqs"):
        eqs = diff_op.eqs
        if len(eqs) != 1:
            raise ValueError(
                f"parse_symbolic_pde expects a scalar PDE (1 equation), "
                f"got {len(eqs)} equations"
            )
        eq0 = eqs[0]
        subs_map: dict[Any, Any] = {}
        if params:
            for k_p, v_p in params.items():
                subs_map[sp.Symbol(str(k_p))] = v_p
                subs_map[k_p] = v_p
        raw_terms: dict[tuple[int, ...], float | complex] = {}
        for deriv_id, coeff_expr in eq0.items():
            mi = tuple(int(bi) for bi in deriv_id.mi)
            c_eval = coeff_expr
            if subs_map and hasattr(c_eval, "subs"):
                c_eval = c_eval.subs(subs_map)
            raw_terms[mi] = raw_terms.get(mi, 0.0) + _to_scalar_coeff(c_eval)
        return normalize_pde_terms(
            raw_terms,
            dim=int(getattr(diff_op, "dim", len(next(iter(raw_terms))))),
            box_extent=box_extent,
        )

    # 2. Pymbolic -> SymPy conversion if needed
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

    # Substitute optional numeric parameters
    if params:
        subs_dict: dict[Any, Any] = {}
        for k_p, v_p in params.items():
            subs_dict[sp.Symbol(str(k_p))] = v_p
            if isinstance(k_p, sp.Basic):
                subs_dict[k_p] = v_p
        sym_expr = sym_expr.subs(subs_dict)

    if sym_vars is None:
        free_by_name = {str(getattr(s, "name", s)): s for s in sym_expr.free_symbols}
        if any(nm in free_by_name for nm in ("dx", "dy", "dz")):
            if "dz" in free_by_name:
                sym_vars = [
                    free_by_name.get("dx", sp.Symbol("dx")),
                    free_by_name.get("dy", sp.Symbol("dy")),
                    free_by_name["dz"],
                ]
            elif "dy" in free_by_name:
                sym_vars = [
                    free_by_name.get("dx", sp.Symbol("dx")),
                    free_by_name["dy"],
                ]
            else:
                sym_vars = [free_by_name["dx"]]
        else:
            raise ValueError(
                "diff_vars must be provided for symbolic PDE expressions "
                "not using canonical (dx, dy, dz) variable names"
            )

    d = _check_taylor_dim(len(sym_vars))
    poly = sp.Poly(sp.expand(sym_expr), *sym_vars)
    terms_dict: dict[tuple[int, ...], float | complex] = {}
    for monom, coeff in poly.terms():
        beta = tuple(int(bi) for bi in monom)
        terms_dict[beta] = _to_scalar_coeff(coeff)
    return normalize_pde_terms(terms_dict, dim=d, box_extent=box_extent)


def _quantize_pde_terms(
    pde_terms: Mapping[tuple[int, ...], float | complex], dim: int
) -> tuple[tuple[tuple[int, ...], complex], ...]:
    """Normalize and quantize *pde_terms* into an immutable hashable key."""
    cleaned = normalize_pde_terms(pde_terms, dim=dim, box_extent=1.0)
    if not cleaned:
        return ()
    max_abs = max(abs(c) for c in cleaned.values())
    if max_abs <= 0.0:
        return ()
    out: list[tuple[tuple[int, ...], complex]] = []
    for beta in sorted(cleaned):
        c = complex(cleaned[beta])
        re = 0.0 if abs(c.real) < 1e-15 * max_abs else float(f"{c.real:.12g}")
        im = 0.0 if abs(c.imag) < 1e-15 * max_abs else float(f"{c.imag:.12g}")
        if re == 0.0 and im == 0.0:
            continue
        out.append((beta, complex(re, im)))
    return tuple(out)


def _rotate_pde_terms(
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...],
    axis_pair: int,
    dim: int,
) -> tuple[tuple[tuple[int, ...], complex], ...]:
    """Permute PDE multi-indices from global frame into *axis_pair* cone frame."""
    if axis_pair == 0 or dim == 1 or not pde_terms_key:
        return pde_terms_key
    if dim == 2:
        # Local frame (u, d) = (y, x): global x -> slot 1, global y -> slot 0
        rotated = [((b[1], b[0]), c) for b, c in pde_terms_key]
    elif axis_pair == 1:
        # Local frame (u, v, d) = (z, x, y): x -> 1, y -> 2, z -> 0
        rotated = [((b[2], b[0], b[1]), c) for b, c in pde_terms_key]
    elif axis_pair == 2:
        # Local frame (u, v, d) = (y, z, x): x -> 2, y -> 0, z -> 1
        rotated = [((b[1], b[2], b[0]), c) for b, c in pde_terms_key]
    else:
        raise ValueError(f"invalid axis_pair={axis_pair} for dim={dim}")
    rotated.sort(key=lambda item: item[0])
    return tuple(rotated)


def _quantize_shift_vec(
    shift_vec: Sequence[float | complex] | None, dim: int
) -> tuple[complex, ...] | None:
    """Normalize and quantize an optional shift vector for LRU caching."""
    if shift_vec is None:
        return None
    if len(shift_vec) != dim:
        raise ValueError(
            f"shift_vec length {len(shift_vec)} does not match dim={dim}"
        )
    out: list[complex] = []
    any_nz = False
    for val in shift_vec:
        c = complex(val)
        re = 0.0 if abs(c.real) < 1e-15 else float(f"{c.real:.12g}")
        im = 0.0 if abs(c.imag) < 1e-15 else float(f"{c.imag:.12g}")
        if re != 0.0 or im != 0.0:
            any_nz = True
        out.append(complex(re, im))
    return tuple(out) if any_nz else None


def _qr_nullspace_trailing(l_blk: np.ndarray, nf: int) -> np.ndarray:
    """Compute the trailing *nf* orthonormal nullspace columns of ``l_blk``
    ``(mr, nb)`` (with ``nf = nb - mr``) via fast LAPACK ``geqrf + ormqr``.

    Avoids forming the full ``nb x nb`` Householder ``Q`` matrix, yielding a
    3--5x speedup over ``np.linalg.qr(..., mode='complete')`` while maintaining
    machine-precision orthogonality even at :math:`p = 48`.
    """
    mr, nb = int(l_blk.shape[0]), int(l_blk.shape[1])
    is_cplx = np.iscomplexobj(l_blk)
    dt = np.complex128 if is_cplx else np.float64
    if mr == 0:
        return np.eye(nb, dtype=dt)
    # Row-normalize so every PDE row contributes uniformly to Householder QR
    row_norms = np.linalg.norm(l_blk, axis=1, keepdims=True)
    l_norm = l_blk / np.maximum(row_norms, 1e-300)
    a_t = np.asfortranarray(l_norm.conj().T, dtype=dt)  # (nb, mr)

    # Raw QR + ormqr/unmqr applied only to the trailing [0; I_nf] block
    qr_raw: Any = scipy_qr(a_t, mode="raw", check_finite=False)
    h_mat, tau = qr_raw[0]
    c_rhs = np.zeros((nb, nf), dtype=dt, order="F")
    c_rhs[mr:, :] = np.eye(nf, dtype=dt)
    if is_cplx:
        unmqr: Any = scipy_lapack.get_lapack_funcs("unmqr", (h_mat, tau, c_rhs))
        _, work_res, _ = unmqr("L", "N", h_mat, tau, c_rhs, lwork=-1)
        lwork = max(int(np.real(work_res[0])), 1)
        q_null, _, info = unmqr("L", "N", h_mat, tau, c_rhs, lwork=lwork)
    else:
        ormqr: Any = scipy_lapack.get_lapack_funcs("ormqr", (h_mat, tau, c_rhs))
        _, work_res, _ = ormqr("L", "N", h_mat, tau, c_rhs, lwork=-1)
        lwork = max(int(np.real(work_res[0])), 1)
        q_null, _, info = ormqr("L", "N", h_mat, tau, c_rhs, lwork=lwork)
    if info != 0:
        # Fallback to full Householder QR if LAPACK workspace query fails
        q_full, _ = np.linalg.qr(a_t, mode="complete")
        return np.ascontiguousarray(q_full[:, mr:], dtype=dt)
    return np.ascontiguousarray(q_null, dtype=dt)


def _align_constant_mode_first(q_blk: np.ndarray) -> np.ndarray:
    """Rotate orthonormal block ``q_blk`` (in ``par=0`` where ``e_0`` lies in
    ``span(q_blk)``) so column 0 is exactly ``e_0 = [1, 0, ..., 0]^T``.
    """
    nf = int(q_blk.shape[1])
    if nf == 0:
        return q_blk
    # Project e_0 into q_blk coordinates: u = q_blk^H e_0 = q_blk[0, :].conj()
    u = q_blk[0, :].conj().copy()
    nrm = float(np.linalg.norm(u))
    if abs(nrm - 1.0) > 1e-10:
        return q_blk
    # Householder reflection H mapping u -> [1, 0, ..., 0]^T in C^nf
    alpha = u[0]
    phase = 1.0 if abs(alpha) < 1e-30 else (alpha / abs(alpha))
    v = u.copy()
    v[0] = v[0] + phase * nrm
    vnrm2 = float(np.real(np.vdot(v, v)))
    if vnrm2 < 1e-30:
        out = q_blk.copy()
        out[:, 0] *= phase.conjugate()
        return out
    # Apply right-multiplication by H = I - 2 v v^H / ||v||^2
    q_rot = q_blk - (2.0 / vnrm2) * np.outer(q_blk @ v, v.conj())
    # Fix global phase so q_rot[0, 0] == +1.0
    if abs(q_rot[0, 0]) > 1e-30:
        q_rot[:, 0] *= np.conj(q_rot[0, 0]) / abs(q_rot[0, 0])
    # Clean roundoff on column 0
    q_rot[0, 0] = 1.0
    q_rot[1:, 0] = 0.0
    q_rot[0, 1:] = 0.0
    return q_rot


def _assemble_pde_block_rows(
    ids_arr: np.ndarray,
    row_mask: np.ndarray,
    col_mask: np.ndarray,
    p: int,
    d: int,
    pde_order: int,
    sigma_b: float,
    shift_vec: tuple[complex, ...] | None,
    d1: np.ndarray,
    d2: np.ndarray,
    d4: np.ndarray | None,
    is_complex: bool,
) -> np.ndarray:
    """Assemble PDE constraint submatrix ``L_blk (mr, nb)`` for one parity block."""
    dt = np.complex128 if is_complex else np.float64
    mr = int(row_mask.size)
    nb = int(col_mask.size)
    l_blk = np.zeros((mr, nb), dtype=dt)
    c_ids = ids_arr[col_mask]
    r_ids = ids_arr[row_mask]

    if d == 1:
        c_map_1 = {int(c_ids[j, 0]): j for j in range(nb)}
        a0 = shift_vec[0] if shift_vec is not None else 0.0j
        for i in range(mr):
            a = int(r_ids[i, 0])
            if pde_order == 2:
                if sigma_b != 0.0:
                    l_blk[i, c_map_1[a]] -= sigma_b
                for a2 in range(a + 2, p + 1, 2):
                    j = c_map_1.get(a2)
                    if j is not None:
                        l_blk[i, j] += d2[a, a2]
                if a0 != 0.0:
                    a0_val = a0 if is_complex else float(a0.real)
                    for a2 in range(a + 1, p + 1, 2):
                        j = c_map_1.get(a2)
                        if j is not None:
                            l_blk[i, j] += 2.0 * a0_val * d1[a, a2]
            else:
                assert d4 is not None
                for a2 in range(a + 4, p + 1, 2):
                    j = c_map_1.get(a2)
                    if j is not None:
                        l_blk[i, j] += d4[a, a2]
        return l_blk

    if d == 2:
        c_map_2 = {(int(c_ids[j, 0]), int(c_ids[j, 1])): j for j in range(nb)}
        ax_sh = shift_vec[0] if shift_vec is not None else 0.0j
        ay_sh = shift_vec[1] if shift_vec is not None else 0.0j
        for i in range(mr):
            a, b = int(r_ids[i, 0]), int(r_ids[i, 1])
            if pde_order == 2:
                if sigma_b != 0.0:
                    l_blk[i, c_map_2[(a, b)]] -= sigma_b
                for a2 in range(a + 2, p - b + 1, 2):
                    j = c_map_2.get((a2, b))
                    if j is not None:
                        l_blk[i, j] += d2[a, a2]
                for b2 in range(b + 2, p - a + 1, 2):
                    j = c_map_2.get((a, b2))
                    if j is not None:
                        l_blk[i, j] += d2[b, b2]
                if ax_sh != 0.0:
                    sh_v = ax_sh if is_complex else float(ax_sh.real)
                    for a2 in range(a + 1, p - b + 1, 2):
                        j = c_map_2.get((a2, b))
                        if j is not None:
                            l_blk[i, j] += 2.0 * sh_v * d1[a, a2]
                if ay_sh != 0.0:
                    sh_v = ay_sh if is_complex else float(ay_sh.real)
                    for b2 in range(b + 1, p - a + 1, 2):
                        j = c_map_2.get((a, b2))
                        if j is not None:
                            l_blk[i, j] += 2.0 * sh_v * d1[b, b2]
            else:
                assert d4 is not None
                for a2 in range(a + 4, p - b + 1, 2):
                    j = c_map_2.get((a2, b))
                    if j is not None:
                        l_blk[i, j] += d4[a, a2]
                for b2 in range(b + 4, p - a + 1, 2):
                    j = c_map_2.get((a, b2))
                    if j is not None:
                        l_blk[i, j] += d4[b, b2]
                for a2 in range(a + 2, p - b - 1, 2):
                    da = 2.0 * d2[a, a2]
                    for b2 in range(b + 2, p - a2 + 1, 2):
                        j = c_map_2.get((a2, b2))
                        if j is not None:
                            l_blk[i, j] += da * d2[b, b2]
        return l_blk

    # 3D
    c_map_3 = {
        (int(c_ids[j, 0]), int(c_ids[j, 1]), int(c_ids[j, 2])): j for j in range(nb)
    }
    sh0 = shift_vec[0] if shift_vec is not None else 0.0j
    sh1 = shift_vec[1] if shift_vec is not None else 0.0j
    sh2 = shift_vec[2] if shift_vec is not None else 0.0j
    for i in range(mr):
        a, b, g = int(r_ids[i, 0]), int(r_ids[i, 1]), int(r_ids[i, 2])
        if pde_order == 2:
            if sigma_b != 0.0:
                l_blk[i, c_map_3[(a, b, g)]] -= sigma_b
            for a2 in range(a + 2, p - b - g + 1, 2):
                j = c_map_3.get((a2, b, g))
                if j is not None:
                    l_blk[i, j] += d2[a, a2]
            for b2 in range(b + 2, p - a - g + 1, 2):
                j = c_map_3.get((a, b2, g))
                if j is not None:
                    l_blk[i, j] += d2[b, b2]
            for g2 in range(g + 2, p - a - b + 1, 2):
                j = c_map_3.get((a, b, g2))
                if j is not None:
                    l_blk[i, j] += d2[g, g2]
            if sh0 != 0.0:
                sv = sh0 if is_complex else float(sh0.real)
                for a2 in range(a + 1, p - b - g + 1, 2):
                    j = c_map_3.get((a2, b, g))
                    if j is not None:
                        l_blk[i, j] += 2.0 * sv * d1[a, a2]
            if sh1 != 0.0:
                sv = sh1 if is_complex else float(sh1.real)
                for b2 in range(b + 1, p - a - g + 1, 2):
                    j = c_map_3.get((a, b2, g))
                    if j is not None:
                        l_blk[i, j] += 2.0 * sv * d1[b, b2]
            if sh2 != 0.0:
                sv = sh2 if is_complex else float(sh2.real)
                for g2 in range(g + 1, p - a - b + 1, 2):
                    j = c_map_3.get((a, b, g2))
                    if j is not None:
                        l_blk[i, j] += 2.0 * sv * d1[g, g2]
        else:
            assert d4 is not None
            for a2 in range(a + 4, p - b - g + 1, 2):
                j = c_map_3.get((a2, b, g))
                if j is not None:
                    l_blk[i, j] += d4[a, a2]
            for b2 in range(b + 4, p - a - g + 1, 2):
                j = c_map_3.get((a, b2, g))
                if j is not None:
                    l_blk[i, j] += d4[b, b2]
            for g2 in range(g + 4, p - a - b + 1, 2):
                j = c_map_3.get((a, b, g2))
                if j is not None:
                    l_blk[i, j] += d4[g, g2]
            for a2 in range(a + 2, p - b - g - 1, 2):
                da = 2.0 * d2[a, a2]
                for b2 in range(b + 2, p - a2 - g + 1, 2):
                    j = c_map_3.get((a2, b2, g))
                    if j is not None:
                        l_blk[i, j] += da * d2[b, b2]
                for g2 in range(g + 2, p - a2 - b + 1, 2):
                    j = c_map_3.get((a2, b, g2))
                    if j is not None:
                        l_blk[i, j] += da * d2[g, g2]
            for b2 in range(b + 2, p - a - g - 1, 2):
                db = 2.0 * d2[b, b2]
                for g2 in range(g + 2, p - a - b2 + 1, 2):
                    j = c_map_3.get((a, b2, g2))
                    if j is not None:
                        l_blk[i, j] += db * d2[g, g2]
    return l_blk


def _assemble_general_pde_block_rows(
    ids_arr: np.ndarray,
    row_mask: np.ndarray,
    col_mask: np.ndarray,
    p: int,
    d: int,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...],
    is_complex: bool,
) -> np.ndarray:
    """Assemble arbitrary constant-coefficient PDE constraint submatrix
    ``L_blk (mr, nb)`` for one reflection-parity block using cached 1D
    differentiation powers :func:`legendre_diff_power_1d`.
    """
    dt = np.complex128 if is_complex else np.float64
    mr = int(row_mask.size)
    nb = int(col_mask.size)
    l_blk = np.zeros((mr, nb), dtype=dt)
    if mr == 0 or nb == 0 or not pde_terms_key:
        return l_blk

    r_ids = ids_arr[row_mask]
    c_ids = ids_arr[col_mask]
    max_abs = max(abs(c) for _, c in pde_terms_key)
    inv_scale = 1.0 / max(max_abs, 1e-300)

    # Pre-fetch all needed 1D differentiation matrix powers
    needed_k = {int(b) for beta, _ in pde_terms_key for b in beta if b > 0}
    d_pows = {k: legendre_diff_power_1d(p, k) for k in needed_k}
    norm_terms = [
        (
            beta,
            (c * inv_scale) if is_complex else float(c.real * inv_scale),
        )
        for beta, c in pde_terms_key
    ]

    # Chunk rows so peak temporary working memory stays <= 16 MB
    chunk = max(1, 2_000_000 // max(nb, 1))
    for r0 in range(0, mr, chunk):
        r1 = min(mr, r0 + chunk)
        r_sub = r_ids[r0:r1]
        for beta, coeff in norm_terms:
            b0 = beta[0]
            if b0 == 0:
                term = (r_sub[:, 0:1] == c_ids[None, :, 0]).astype(np.float64)
            else:
                term = d_pows[b0][np.ix_(r_sub[:, 0], c_ids[:, 0])]
            for ax in range(1, d):
                ba = beta[ax]
                if ba == 0:
                    term = term * (r_sub[:, ax : ax + 1] == c_ids[None, :, ax])
                else:
                    term = term * d_pows[ba][np.ix_(r_sub[:, ax], c_ids[:, ax])]
            l_blk[r0:r1] += coeff * term
    return l_blk


@lru_cache(maxsize=256)
def _build_legendre_basis_general_cached(
    order: int,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...],
    dim: int = 3,
) -> LegendreBasisSpec:
    """Build and cache a :class:`LegendreBasisSpec` for an arbitrary
    constant-coefficient linear PDE
    :math:`\\mathcal{L}(\\partial) = \\sum c_{\\boldsymbol{\\beta}}
    \\partial^{\\boldsymbol{\\beta}}`.
    """
    d = _check_taylor_dim(dim)
    p = int(order)
    full_ids = _canonical_full_multi_indices(p, dim=d)
    full_idx = {mi: i for i, mi in enumerate(full_ids)}
    ids_arr = np.asarray(full_ids, dtype=np.int32)
    degs_full = np.sum(ids_arr, axis=1).astype(np.int32)
    n_full = len(full_ids)

    terms_dict = dict(pde_terms_key)
    pde_order = pde_order_from_terms(terms_dict)
    is_complex = any(abs(c.imag) > 0.0 for _, c in pde_terms_key)
    dt = np.complex128 if is_complex else np.float64
    sym_axes, flip_mask = detect_pde_parity_axes(terms_dict, d)

    if pde_order == 0 or p < pde_order:
        q_mat = np.eye(n_full, dtype=dt)
        parities = np.zeros(n_full, dtype=np.int32)
        for ax in sym_axes:
            parities |= (ids_arr[:, ax] & 1) << ax
        b_norms = np.ones(n_full, dtype=np.float64)
        for arr in (q_mat, parities, degs_full, b_norms):
            arr.setflags(write=False)
        return LegendreBasisSpec(
            order=p,
            pde_order=int(pde_order),
            sigma_b=0.0,
            shift_vec=None,
            full_ids=full_ids,
            full_idx=full_idx,
            q_mat=q_mat,
            parities=parities,
            degrees=degs_full,
            b_norms=b_norms,
            is_complex=is_complex,
            dim=d,
            pde_terms=pde_terms_key,
            parity_axes=sym_axes,
        )

    n_blocks = 1 << len(sym_axes)
    blk_codes = np.zeros(n_full, dtype=np.int32)
    for bit_i, ax in enumerate(sym_axes):
        blk_codes |= (ids_arr[:, ax] & 1) << bit_i

    n_modes = int(np.sum(degs_full > p - pde_order))
    q_mat = np.zeros((n_full, n_modes), dtype=dt)
    q_pars = np.zeros(n_modes, dtype=np.int32)
    q_degs = np.zeros(n_modes, dtype=np.int32)
    has_zero_term = abs(terms_dict.get((0,) * d, 0.0j)) > 0.0

    col_off = 0
    for code in range(n_blocks):
        col_mask = np.flatnonzero(blk_codes == code)
        row_code = code ^ flip_mask
        row_pool = np.flatnonzero(blk_codes == row_code)
        row_mask = row_pool[degs_full[row_pool] <= p - pde_order]
        nb = int(col_mask.size)
        mr = int(row_mask.size)
        nf = nb - mr
        if nf <= 0:
            continue
        if mr == 0:
            q_blk = np.eye(nb, dtype=dt)
        else:
            l_blk = _assemble_general_pde_block_rows(
                ids_arr, row_mask, col_mask, p, d, pde_terms_key, is_complex
            )
            q_blk = _qr_nullspace_trailing(l_blk, nf)
            if (
                code == 0
                and flip_mask == 0
                and not has_zero_term
                and int(col_mask[0]) == 0
            ):
                q_blk = _align_constant_mode_first(q_blk)

        q_mat[col_mask, col_off : col_off + nf] = q_blk
        par_val = 0
        for bit_i, ax in enumerate(sym_axes):
            if (code >> bit_i) & 1:
                par_val |= 1 << ax
        q_pars[col_off : col_off + nf] = par_val
        col_degs = degs_full[col_mask]
        for j in range(nf):
            nz_j = np.abs(q_blk[:, j]) > 1e-12
            q_degs[col_off + j] = int(np.max(col_degs[nz_j])) if np.any(nz_j) else 0
        col_off += nf

    b_norms = np.ones(n_modes, dtype=np.float64)
    for arr in (q_mat, q_pars, q_degs, b_norms):
        arr.setflags(write=False)

    return LegendreBasisSpec(
        order=p,
        pde_order=int(pde_order),
        sigma_b=0.0,
        shift_vec=None,
        full_ids=full_ids,
        full_idx=full_idx,
        q_mat=q_mat,
        parities=q_pars,
        degrees=q_degs,
        b_norms=b_norms,
        is_complex=is_complex,
        dim=d,
        pde_terms=pde_terms_key,
        parity_axes=sym_axes,
    )


@lru_cache(maxsize=256)
def _build_legendre_basis_cached(
    order: int,
    pde_order: int,
    sigma_key: float,
    shift_key: tuple[complex, ...] | None,
    dim: int = 3,
) -> LegendreBasisSpec:
    """Build and cache a dimension-generic :class:`LegendreBasisSpec`."""
    d = _check_taylor_dim(dim)
    p = int(order)
    full_ids = _canonical_full_multi_indices(p, dim=d)
    full_idx = {mi: i for i, mi in enumerate(full_ids)}
    ids_arr = np.asarray(full_ids, dtype=np.int32)
    degs_full = np.sum(ids_arr, axis=1).astype(np.int32)
    n_full = len(full_ids)

    is_complex = shift_key is not None and any(abs(c.imag) > 0.0 for c in shift_key)
    dt = np.complex128 if is_complex else np.float64

    if pde_order == 0 or p < pde_order:
        q_mat = np.eye(n_full, dtype=dt)
        parities = np.zeros(n_full, dtype=np.int32)
        for ax in range(d):
            parities |= (ids_arr[:, ax] & 1) << ax
        b_norms = np.ones(n_full, dtype=np.float64)
        for arr in (q_mat, parities, degs_full, b_norms):
            arr.setflags(write=False)
        return LegendreBasisSpec(
            order=p,
            pde_order=int(pde_order),
            sigma_b=sigma_key,
            shift_vec=shift_key,
            full_ids=full_ids,
            full_idx=full_idx,
            q_mat=q_mat,
            parities=parities,
            degrees=degs_full,
            b_norms=b_norms,
            is_complex=is_complex,
            dim=d,
            parity_axes=tuple(range(d)),
        )

    # Axes retaining exact parity symmetry (all axes with shift_vec[ax] == 0)
    sym_axes = tuple(
        ax for ax in range(d) if shift_key is None or shift_key[ax] == 0.0
    )
    n_blocks = 1 << len(sym_axes)
    blk_codes = np.zeros(n_full, dtype=np.int32)
    full_par = np.zeros(n_full, dtype=np.int32)
    for ax in range(d):
        full_par |= (ids_arr[:, ax] & 1) << ax
    for bit_i, ax in enumerate(sym_axes):
        blk_codes |= (ids_arr[:, ax] & 1) << bit_i

    n_modes = int(np.sum(degs_full > p - pde_order))
    q_mat = np.zeros((n_full, n_modes), dtype=dt)
    q_pars = np.zeros(n_modes, dtype=np.int32)
    q_degs = np.zeros(n_modes, dtype=np.int32)

    d1 = legendre_diff_matrix_1d(p)
    d2 = d1 @ d1
    d4 = (d2 @ d2) if pde_order == 4 else None

    col_off = 0
    for code in range(n_blocks):
        col_mask = np.flatnonzero(blk_codes == code)
        row_mask = col_mask[degs_full[col_mask] <= p - pde_order]
        nb = int(col_mask.size)
        mr = int(row_mask.size)
        nf = nb - mr
        if nf == 0:
            continue
        if mr == 0:
            q_blk = np.eye(nb, dtype=dt)
        else:
            l_blk = _assemble_pde_block_rows(
                ids_arr,
                row_mask,
                col_mask,
                p,
                d,
                pde_order,
                sigma_key,
                shift_key,
                d1,
                d2,
                d4,
                is_complex,
            )
            q_blk = _qr_nullspace_trailing(l_blk, nf)
            # Ensure constant e_0 = [1, 0, ...] is mode 0 for Laplace/Biharmonic
            if (
                code == 0
                and sigma_key == 0.0
                and shift_key is None
                and int(col_mask[0]) == 0
            ):
                q_blk = _align_constant_mode_first(q_blk)

        q_mat[col_mask, col_off : col_off + nf] = q_blk
        # Store exact full parity bitmask when all axes are parity-symmetric,
        # otherwise store the transverse parity bitmask over sym_axes.
        par_val = 0
        for bit_i, ax in enumerate(sym_axes):
            if (code >> bit_i) & 1:
                par_val |= 1 << ax
        q_pars[col_off : col_off + nf] = par_val
        # Effective polynomial degree per mode
        col_degs = degs_full[col_mask]
        for j in range(nf):
            nz_j = np.abs(q_blk[:, j]) > 1e-12
            q_degs[col_off + j] = int(np.max(col_degs[nz_j])) if np.any(nz_j) else 0
        col_off += nf

    b_norms = np.ones(n_modes, dtype=np.float64)
    for arr in (q_mat, q_pars, q_degs, b_norms):
        arr.setflags(write=False)

    return LegendreBasisSpec(
        order=p,
        pde_order=int(pde_order),
        sigma_b=sigma_key,
        shift_vec=shift_key,
        full_ids=full_ids,
        full_idx=full_idx,
        q_mat=q_mat,
        parities=q_pars,
        degrees=q_degs,
        b_norms=b_norms,
        is_complex=is_complex,
        dim=d,
        parity_axes=sym_axes,
    )


def build_legendre_basis(
    order: int,
    *,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    shift_vec: Sequence[float | complex] | None = None,
    pde_terms: Mapping[tuple[int, ...], float | complex] | None = None,
    box_extent: float = 1.0,
    dim: int = 3,
) -> LegendreBasisSpec:
    """Return the cached orthonormal PDE-conforming :class:`LegendreBasisSpec`.

    Supports fast specialized paths for Laplace (``pde_order=2, sigma_b=0``),
    Yukawa (``sigma_b=+(kb)^2``), Helmholtz (``sigma_b=-(kb)^2``), Biharmonic
    (``pde_order=4``), non-PDE (``pde_order=0``), and shifted-PDE envelopes
    :math:`(\\Delta - \\sigma_b + 2\\mathbf{a}\\cdot\\nabla) u = 0` via
    *shift_vec* :math:`\\mathbf{a}`, as well as **arbitrary constant-coefficient
    linear PDEs** :math:`\\sum c_{\\boldsymbol{\\beta}}
    \\partial^{\\boldsymbol{\\beta}} u = 0` via *pde_terms* (scaled by
    ``box_extent**(-sum(beta))`` when ``box_extent != 1.0``).
    """
    d = _check_taylor_dim(dim)
    if int(order) < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    if pde_terms is not None:
        scaled = normalize_pde_terms(pde_terms, dim=d, box_extent=box_extent)
        terms_key = _quantize_pde_terms(scaled, d)
        return _build_legendre_basis_general_cached(int(order), terms_key, d)
    if int(pde_order) not in (0, 2, 4):
        raise ValueError(f"pde_order must be 0, 2, or 4, got {pde_order!r}")
    shift_key = _quantize_shift_vec(shift_vec, d)
    if shift_key is not None and int(pde_order) != 2:
        raise ValueError("shift_vec is only supported for pde_order=2")
    return _build_legendre_basis_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_b), shift_key, d
    )


def build_legendre_pde_basis(
    order: int,
    *,
    pde_terms: Mapping[tuple[int, ...], float | complex] | None = None,
    pde_expr: Any = None,
    diff_vars: Sequence[Any] | None = None,
    params: Mapping[Any, float | complex] | None = None,
    box_extent: float = 1.0,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    shift_vec: Sequence[float | complex] | None = None,
    dim: int | None = None,
) -> LegendreBasisSpec:
    """Build an orthonormal PDE-conforming :class:`LegendreBasisSpec` from
    explicit multi-index *pde_terms*, a symbolic *pde_expr* (SymPy, Pymbolic,
    or :mod:`sumpy` kernel), or built-in ``(pde_order, sigma_b, shift_vec)``
    parameters.
    """
    if pde_terms is not None and pde_expr is not None:
        raise ValueError("Specify at most one of pde_terms or pde_expr")
    resolved_terms: dict[tuple[int, ...], float | complex] | None = None
    inferred_dim = dim
    if pde_expr is not None:
        resolved_terms = parse_symbolic_pde(
            pde_expr, diff_vars, box_extent=box_extent, params=params
        )
        if inferred_dim is None:
            if resolved_terms:
                inferred_dim = len(next(iter(resolved_terms)))
            elif diff_vars is not None:
                inferred_dim = len(diff_vars)
            else:
                inferred_dim = int(getattr(pde_expr, "dim", 3))
    elif pde_terms is not None:
        resolved_terms = normalize_pde_terms(
            pde_terms, dim=inferred_dim, box_extent=box_extent
        )
        if inferred_dim is None:
            if resolved_terms:
                inferred_dim = len(next(iter(resolved_terms)))
            elif pde_terms:
                inferred_dim = len(next(iter(pde_terms)))
            else:
                inferred_dim = 3
    elif inferred_dim is None:
        inferred_dim = 3 if shift_vec is None else len(shift_vec)

    d = _check_taylor_dim(inferred_dim)
    if resolved_terms is not None:
        return build_legendre_basis(
            order, pde_terms=resolved_terms, box_extent=1.0, dim=d
        )
    return build_legendre_basis(
        order,
        pde_order=pde_order,
        sigma_b=sigma_b,
        shift_vec=shift_vec,
        dim=d,
    )


def eval_legendre_basis(
    basis: LegendreBasisSpec,
    x: np.ndarray,
    y: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate orthonormal PDE-conforming Legendre basis :math:`B(\\mathbf{u})`
    at dimensionless coordinates :math:`\\mathbf{u} \\in [-\\tfrac{1}{2},
    \\tfrac{1}{2}]^d`.
    """
    d = basis.dim
    if d == 1:
        coords_1d = [np.asarray(x, dtype=np.float64).ravel()]
    elif d == 2:
        if y is None:
            arr = np.asarray(x, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError("2D eval_legendre_basis requires (x, y) or (N, 2)")
            coords_1d = [arr[:, 0], arr[:, 1]]
        else:
            coords_1d = [
                np.asarray(x, dtype=np.float64).ravel(),
                np.asarray(y, dtype=np.float64).ravel(),
            ]
    elif y is None or z is None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError("3D eval_legendre_basis requires (x, y, z) or (N, 3)")
        coords_1d = [arr[:, 0], arr[:, 1], arr[:, 2]]
    else:
        coords_1d = [
            np.asarray(x, dtype=np.float64).ravel(),
            np.asarray(y, dtype=np.float64).ravel(),
            np.asarray(z, dtype=np.float64).ravel(),
        ]

    p = basis.order
    s2 = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    v_axes = [legvander(2.0 * c, p) * s2[None, :] for c in coords_1d]
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    phi = v_axes[0][:, fi[:, 0]]
    for ax in range(1, d):
        phi = phi * v_axes[ax][:, fi[:, ax]]
    return np.ascontiguousarray(phi @ basis.q_mat)


# ---------------------------------------------------------------------------
# 3. Strictly Orthogonal Axis Swaps & Rectangular Orthant M2M / L2L
# ---------------------------------------------------------------------------


@lru_cache(maxsize=256)
def _build_legendre_axis_swaps_cached(
    order: int, pde_order: int, sigma_key: float, dim: int = 3
) -> tuple[np.ndarray, ...]:
    """Build and cache strictly orthogonal Legendre axis-swap matrices."""
    d = _check_taylor_dim(dim)
    if d == 1:
        return ()
    basis = _build_legendre_basis_cached(order, pde_order, sigma_key, None, d)
    q_mat = basis.q_mat
    full_idx = basis.full_idx
    full_ids = basis.full_ids

    if d == 2:
        perm_y2x = np.asarray(
            [full_idx[(ay, ax)] for (ax, ay) in full_ids], dtype=np.int32
        )
        w_y2x = np.ascontiguousarray(q_mat.conj().T @ q_mat[perm_y2x, :])
        w_y2x.setflags(write=False)
        return (w_y2x, w_y2x)

    # 3D cyclic permutations:
    #   z2y: (x', y', z') = (z, x, y) => Phi(z, x, y)[a,b,g] = Phi(x, y, z)[b,g,a]
    #   z2x: (x', y', z') = (y, z, x) => Phi(y, z, x)[a,b,g] = Phi(x, y, z)[g,a,b]
    perm_z2y = np.asarray(
        [full_idx[(ay, az, ax)] for (ax, ay, az) in full_ids], dtype=np.int32
    )
    perm_z2x = np.asarray(
        [full_idx[(az, ax, ay)] for (ax, ay, az) in full_ids], dtype=np.int32
    )
    w_z2y = np.ascontiguousarray(q_mat.conj().T @ q_mat[perm_z2y, :])
    w_z2x = np.ascontiguousarray(q_mat.conj().T @ q_mat[perm_z2x, :])
    for arr in (w_z2y, w_z2x):
        arr.setflags(write=False)
    return (w_z2y, w_z2x, w_z2x, w_z2y)


@lru_cache(maxsize=256)
def _build_legendre_axis_swaps_general_cached(
    order: int,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...],
    dim: int = 3,
) -> tuple[np.ndarray, ...]:
    """Build strictly unitary Legendre axis-swap matrices mapping a general
    (possibly anisotropic) PDE basis to its rotated per-axis cone bases.
    """
    d = _check_taylor_dim(dim)
    if d == 1:
        return ()
    bas0 = _build_legendre_basis_general_cached(order, pde_terms_key, d)
    q0 = bas0.q_mat
    full_idx = bas0.full_idx
    full_ids = bas0.full_ids

    if d == 2:
        terms_1 = _rotate_pde_terms(pde_terms_key, 1, 2)
        bas1 = _build_legendre_basis_general_cached(order, terms_1, 2)
        perm_y2x = np.asarray(
            [full_idx[(ay, ax)] for (ax, ay) in full_ids], dtype=np.int32
        )
        w_y2x = np.ascontiguousarray(bas1.q_mat.conj().T @ q0[perm_y2x, :])
        w_x2y = np.ascontiguousarray(w_y2x.conj().T)
        w_y2x.setflags(write=False)
        w_x2y.setflags(write=False)
        return (w_y2x, w_x2y)

    terms_1 = _rotate_pde_terms(pde_terms_key, 1, 3)
    terms_2 = _rotate_pde_terms(pde_terms_key, 2, 3)
    bas1 = _build_legendre_basis_general_cached(order, terms_1, 3)
    bas2 = _build_legendre_basis_general_cached(order, terms_2, 3)
    perm_z2y = np.asarray(
        [full_idx[(ay, az, ax)] for (ax, ay, az) in full_ids], dtype=np.int32
    )
    perm_z2x = np.asarray(
        [full_idx[(az, ax, ay)] for (ax, ay, az) in full_ids], dtype=np.int32
    )
    w_z2y = np.ascontiguousarray(bas1.q_mat.conj().T @ q0[perm_z2y, :])
    w_z2x = np.ascontiguousarray(bas2.q_mat.conj().T @ q0[perm_z2x, :])
    w_y2z = np.ascontiguousarray(w_z2y.conj().T)
    w_x2z = np.ascontiguousarray(w_z2x.conj().T)
    for arr in (w_z2y, w_z2x, w_y2z, w_x2z):
        arr.setflags(write=False)
    return (w_z2y, w_z2x, w_y2z, w_x2z)


def build_legendre_axis_swaps(
    order: int,
    *,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    pde_terms: Mapping[tuple[int, ...], float | complex] | None = None,
    box_extent: float = 1.0,
    dim: int = 3,
) -> tuple[np.ndarray, ...]:
    """Return strictly unitary Legendre axis-swap matrices satisfying
    :math:`W^H W = I` to machine precision even at :math:`p = 48` and for
    anisotropic constant-coefficient PDEs.
    """
    d = _check_taylor_dim(dim)
    if pde_terms is not None:
        scaled = normalize_pde_terms(pde_terms, dim=d, box_extent=box_extent)
        terms_key = _quantize_pde_terms(scaled, d)
        swaps = _build_legendre_axis_swaps_general_cached(int(order), terms_key, d)
        return tuple(arr.copy() for arr in swaps)
    swaps = _build_legendre_axis_swaps_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_b), d
    )
    return tuple(arr.copy() for arr in swaps)


def _compute_legendre_m2m_for_signs(
    basis_parent: LegendreBasisSpec,
    basis_child: LegendreBasisSpec,
    half_signs: tuple[float, ...],
) -> np.ndarray:
    """Compute exact Legendre M2M matrix ``(n_modes_parent, n_modes_child)``
    for one child orthant specified by *half_signs* in ``{-1.0, +1.0}^d``.

    Satisfies ``T_l2l = T_m2m.T`` (exact for both real and complex bases via
    ``T_m2m = Q_parent.T @ S_full.T @ Q_child.conj()``).
    """
    d = basis_parent.dim
    if basis_child.dim != d or len(half_signs) != d:
        raise ValueError(
            f"dimension mismatch: parent={d}, child={basis_child.dim}, "
            f"half_signs={len(half_signs)}"
        )
    pp = basis_parent.order
    pc = basis_child.order
    is_cplx = basis_parent.is_complex or basis_child.is_complex
    dt = np.complex128 if is_cplx else np.float64
    s_axes = [legendre_shift_matrix_1d(pc, pp, half_sign=s) for s in half_signs]

    qc_conj = np.asarray(basis_child.q_mat.conj(), dtype=dt)
    qp = np.asarray(basis_parent.q_mat, dtype=dt)
    n_mc = basis_child.n_modes
    fi_c = np.asarray(basis_child.full_ids, dtype=np.int32)
    fi_p = np.asarray(basis_parent.full_ids, dtype=np.int32)

    if d == 1:
        sq = s_axes[0].T @ qc_conj
        t_m2m = qp.T @ sq
    elif d == 2:
        tc = np.zeros((pc + 1, pc + 1, n_mc), dtype=dt)
        tc[fi_c[:, 0], fi_c[:, 1], :] = qc_conj
        t1 = np.einsum("ai,abm->ibm", s_axes[0], tc, optimize=True)
        t2 = np.einsum("bj,ibm->ijm", s_axes[1], t1, optimize=True)
        sq = t2[fi_p[:, 0], fi_p[:, 1], :]
        t_m2m = qp.T @ sq
    else:
        tc = np.zeros((pc + 1, pc + 1, pc + 1, n_mc), dtype=dt)
        tc[fi_c[:, 0], fi_c[:, 1], fi_c[:, 2], :] = qc_conj
        t1 = np.einsum("ai,abgm->ibgm", s_axes[0], tc, optimize=True)
        t2 = np.einsum("bj,ibgm->ijgm", s_axes[1], t1, optimize=True)
        t3 = np.einsum("gk,ijgm->ijkm", s_axes[2], t2, optimize=True)
        sq = t3[fi_p[:, 0], fi_p[:, 1], fi_p[:, 2], :]
        t_m2m = qp.T @ sq
    return np.ascontiguousarray(t_m2m, dtype=dt)


def build_legendre_all_orthant_m2m(
    basis_parent: LegendreBasisSpec,
    basis_child: LegendreBasisSpec,
) -> np.ndarray:
    """Return exact Legendre M2M matrices of shape
    ``(2**dim, n_modes_parent, n_modes_child)`` across all child orthants.

    Follows the FMM octant-bit convention where bit ``ax`` of ``oct_id`` is
    ``0`` for the ``+1/4`` half and ``1`` for the ``-1/4`` half along axis
    ``ax``. Used as the general M2M/L2L fallback whenever mixed derivatives
    or convection break full :math:`B_d` orthant reflection parity.
    """
    d = basis_parent.dim
    n_orth = 1 << d
    is_cplx = basis_parent.is_complex or basis_child.is_complex
    dt = np.complex128 if is_cplx else np.float64
    out = np.empty((n_orth, basis_parent.n_modes, basis_child.n_modes), dtype=dt)
    for oct_id in range(n_orth):
        signs = tuple(-1.0 if ((oct_id >> ax) & 1) else 1.0 for ax in range(d))
        out[oct_id] = _compute_legendre_m2m_for_signs(
            basis_parent, basis_child, signs
        )
    return np.ascontiguousarray(out, dtype=dt)


@lru_cache(maxsize=256)
def _build_legendre_octant_m2m_cached(
    order_parent: int,
    order_child: int,
    pde_order: int,
    sigma_child_key: float,
    dim: int = 3,
) -> np.ndarray:
    """Build and cache canonical ``(+, ..., +)`` orthant Legendre M2M matrix
    ``T_m2m`` of shape ``(n_modes_parent, n_modes_child)`` (``L2L = T_m2m.T``).

    Supports both uniform orders (``order_parent == order_child``) and
    rectangular per-level adaptive orders (``order_parent != order_child``)
    via fast separable 1D tensor contractions.
    """
    d = _check_taylor_dim(dim)
    pp = int(order_parent)
    pc = int(order_child)
    basis_c = _build_legendre_basis_cached(pc, pde_order, sigma_child_key, None, d)
    basis_p = _build_legendre_basis_cached(
        pp, pde_order, _quantize_sigma(4.0 * sigma_child_key), None, d
    )
    s1 = legendre_shift_matrix_1d(pc, pp, half_sign=1.0)  # (pc+1, pp+1)

    # Apply S_full^T to Q_child via fast separable 1D contractions:
    # We want T_m2m = Q_parent^T @ (S_full^T @ Q_child), where
    # (S_full^T @ v)[a_p, ...] = sum_{a_c} S1[a_c, a_p] * ... * v[a_c, ...].
    qc = basis_c.q_mat
    qp = basis_p.q_mat
    n_mc = basis_c.n_modes

    fi_c = np.asarray(basis_c.full_ids, dtype=np.int32)
    fi_p = np.asarray(basis_p.full_ids, dtype=np.int32)

    if d == 1:
        sq = s1.T @ qc  # (pp+1, n_mc)
        t_m2m = qp.T @ sq
    elif d == 2:
        # Embed Q_child into (pc+1, pc+1, n_mc)
        tc = np.zeros((pc + 1, pc + 1, n_mc), dtype=np.float64)
        tc[fi_c[:, 0], fi_c[:, 1], :] = qc
        t1 = np.einsum("ai,abm->ibm", s1, tc, optimize=True)
        t2 = np.einsum("bj,ibm->ijm", s1, t1, optimize=True)
        sq = t2[fi_p[:, 0], fi_p[:, 1], :]
        t_m2m = qp.T @ sq
    else:
        tc = np.zeros((pc + 1, pc + 1, pc + 1, n_mc), dtype=np.float64)
        tc[fi_c[:, 0], fi_c[:, 1], fi_c[:, 2], :] = qc
        t1 = np.einsum("ai,abgm->ibgm", s1, tc, optimize=True)
        t2 = np.einsum("bj,ibgm->ijgm", s1, t1, optimize=True)
        t3 = np.einsum("gk,ijgm->ijkm", s1, t2, optimize=True)
        sq = t3[fi_p[:, 0], fi_p[:, 1], fi_p[:, 2], :]
        t_m2m = qp.T @ sq

    t_m2m = np.ascontiguousarray(t_m2m, dtype=np.float64)
    t_m2m.setflags(write=False)
    return t_m2m


def build_legendre_octant_m2m(
    order: int,
    *,
    order_child: int | None = None,
    pde_order: int = 2,
    sigma_child: float = 0.0,
    pde_terms_phys: Mapping[tuple[int, ...], float | complex] | None = None,
    box_extent_child: float = 1.0,
    dim: int = 3,
) -> np.ndarray:
    """Return canonical ``(+, ..., +)`` orthant Legendre M2M matrix
    :math:`T_{\\text{M2M}}` of shape ``(n_modes_parent, n_modes_child)``.

    When *order_child* is ``None``, defaults to *order* (square M2M). When
    *pde_terms_phys* is provided, builds the child basis at *box_extent_child*
    and parent basis at ``2 * box_extent_child``. The transpose ``T_m2m.T`` is
    the exact canonical orthant L2L matrix.
    """
    d = _check_taylor_dim(dim)
    pp = int(order)
    pc = pp if order_child is None else int(order_child)
    if pde_terms_phys is not None:
        b_c = float(box_extent_child)
        bas_c = build_legendre_basis(
            pc, pde_terms=pde_terms_phys, box_extent=b_c, dim=d
        )
        bas_p = build_legendre_basis(
            pp, pde_terms=pde_terms_phys, box_extent=2.0 * b_c, dim=d
        )
        return _compute_legendre_m2m_for_signs(
            bas_p, bas_c, tuple(1.0 for _ in range(d))
        )
    return _build_legendre_octant_m2m_cached(
        pp, pc, int(pde_order), _quantize_sigma(sigma_child), d
    ).copy()


# ---------------------------------------------------------------------------
# 4. Azimuthal L_z Block-Decoupling (O(n_lam * p^2) Radial T2E/E2T)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LegendreLzDecoupling:
    """Exact :math:`L_z = x\\partial_y - y\\partial_x` azimuthal block-decoupling
    for 3D axisymmetric homogeneous PDEs (Laplace and Biharmonic).

    Stores per-harmonic cube-orthonormal basis ``psi_mat`` and the 8-block
    parity-diagonal transformation ``a_mat = Q^T @ psi_mat``. Neither T2E
    (``M_lz = A^T @ M_Q``) nor E2T (``L_Q = A @ L_lz``) ever inverts ``a_mat``.
    """

    psi_mat: np.ndarray
    a_mat: np.ndarray
    mode_m: np.ndarray
    mode_cs: np.ndarray
    mode_pz: np.ndarray


@lru_cache(maxsize=64)
def build_legendre_lz_decoupling(
    order: int, *, pde_order: int = 2
) -> LegendreLzDecoupling:
    """Compute exact :math:`L_z` azimuthal eigenspace decoupling for 3D
    Laplace (``pde_order=2``) or Biharmonic (``pde_order=4``).
    """
    if pde_order not in (2, 4):
        raise ValueError(
            f"L_z decoupling requires pde_order in (2, 4), got {pde_order}"
        )
    p = int(order)
    basis = build_legendre_basis(p, pde_order=pde_order, sigma_b=0.0, dim=3)
    q_mat = basis.q_mat
    q_pars = basis.parities
    full_ids = basis.full_ids
    full_idx = basis.full_idx
    d1 = legendre_diff_matrix_1d(p)
    x1 = legendre_coord_matrix_1d(p)

    # Apply sparse L_z = x D_y - y D_x directly to Q
    lz_q_full = np.zeros_like(q_mat)
    for row_i, (a, b, g) in enumerate(full_ids):
        for a2 in (a - 1, a + 1):
            if 0 <= a2 <= p:
                xa = x1[a, a2]
                if xa != 0.0:
                    for b2 in range(b + 1, p - a2 - g + 1, 2):
                        lz_q_full[row_i] += (
                            xa * d1[b, b2] * q_mat[full_idx[(a2, b2, g)]]
                        )
        for b2 in (b - 1, b + 1):
            if 0 <= b2 <= p:
                yb = x1[b, b2]
                if yb != 0.0:
                    for a2 in range(a + 1, p - b2 - g + 1, 2):
                        lz_q_full[row_i] -= (
                            yb * d1[a, a2] * q_mat[full_idx[(a2, b2, g)]]
                        )

    lz_q = q_mat.T @ lz_q_full
    lz2_q = lz_q @ lz_q

    psi_cols: list[np.ndarray] = []
    psi_m: list[int] = []
    psi_cs: list[int] = []
    psi_pz: list[int] = []

    for pz in (0, 1):
        for px in (0, 1):
            for py in (0, 1):
                par = px | (py << 1) | (pz << 2)
                sec_idx = np.flatnonzero(q_pars == par)
                if sec_idx.size == 0:
                    continue
                m_sec = lz2_q[np.ix_(sec_idx, sec_idx)]
                cs = 1 if py == 1 else 0
                if px == 0 and py == 0:
                    m_start = 0
                elif px == 1 and py == 1:
                    m_start = 2
                else:
                    m_start = 1

                # Exact mode count per (m, cs, pz) for pde_order in (2, 4):
                # 2nd-order: deg n = m..p with (n - m) % 2 == pz
                # 4th-order: harmonic(p) + r^2 * harmonic(p - 2)
                for m in range(m_start, p + 1, 2):
                    cnt_2 = ((p - m - pz) // 2 + 1) if (p - m >= pz) else 0
                    cnt_4 = (
                        (((p - 2 - m - pz) // 2 + 1) if (p - 2 - m >= pz) else 0)
                        if pde_order == 4
                        else 0
                    )
                    cnt = cnt_2 + cnt_4
                    if cnt == 0:
                        continue
                    a_m = m_sec + float(m * m) * np.eye(
                        sec_idx.size, dtype=np.float64
                    )
                    _, _, vt_m = np.linalg.svd(a_m)
                    u_m = vt_m[-cnt:, :].T
                    psi_blk = q_mat[:, sec_idx] @ u_m
                    psi_cols.append(psi_blk)
                    psi_m.extend([m] * cnt)
                    psi_cs.extend([cs] * cnt)
                    psi_pz.extend([pz] * cnt)

    psi_mat = np.ascontiguousarray(np.hstack(psi_cols), dtype=np.float64)
    a_mat = np.ascontiguousarray(q_mat.T @ psi_mat, dtype=np.float64)
    mode_m = np.ascontiguousarray(psi_m, dtype=np.int32)
    mode_cs = np.ascontiguousarray(psi_cs, dtype=np.int32)
    mode_pz = np.ascontiguousarray(psi_pz, dtype=np.int32)
    for arr in (psi_mat, a_mat, mode_m, mode_cs, mode_pz):
        arr.setflags(write=False)

    return LegendreLzDecoupling(
        psi_mat=psi_mat,
        a_mat=a_mat,
        mode_m=mode_m,
        mode_cs=mode_cs,
        mode_pz=mode_pz,
    )


# ---------------------------------------------------------------------------
# 5. Spherical Bessel / 1D-FFT-Bessel Plane-Wave Exponential M2L Operators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LegendreBesselExpOperators:
    """Compact well-conditioned Spherical Bessel / 1D-FFT-Bessel M2L operators
    for one tree level in 1D, 2D, or 3D.

    Feeds directly into the existing ``(n_boxes, n_lam, 2, n_m)`` azimuthal
    Goertzel--Clenshaw / Reinsch kernels and CGR99 merge-shift E2E kernels,
    with zero monomials and zero ``c2f``/``f2c`` conditioning blow-up.
    """

    basis: LegendreBasisSpec
    rule: TaylorQuadratureRule
    n_gamma: int
    n_m: int
    use_lz_decoupling: bool
    # Radial T2E Bessel tables:
    #   w_ev0, w_od0: (n_sec_ev, n_lam, 2 * n_m) and (n_sec_od, n_lam, 2 * n_m)
    #   idx_ev, idx_od: (n_sec_ev, 2 * n_m) and (n_sec_od, 2 * n_m) in Fin[n_modes]
    # For Biharmonic (n_gamma == 4), w_ev1, w_od1 hold the second channel.
    w_ev0: np.ndarray
    w_od0: np.ndarray
    w_ev1: np.ndarray | None
    w_od1: np.ndarray | None
    idx_ev: np.ndarray
    idx_od: np.ndarray
    # Radial E2T Bessel tables:
    #   e2t_w0 (and e2t_w1 for Biharmonic): (n_ch_per_mode, n_lam, n_modes)
    #   e2t_ch: (n_ch_per_mode, n_modes) in Fin[2 * n_m] (n_ch_per_mode == 1 for Lz!)
    #   e2t_pz_sgn: (n_modes,) in {+1.0, -1.0}
    e2t_w0: np.ndarray
    e2t_w1: np.ndarray | None
    e2t_ch: np.ndarray
    e2t_pz_sgn: np.ndarray
    # Packed sparse axis pre/post transforms (fused with L_z A^T / A when enabled)
    # Per axis ax in 0..dim-1: None if identity (no-op on ax=0 when not L_z)
    pre_val_by_axis: tuple[np.ndarray | None, ...]
    pre_col_by_axis: tuple[np.ndarray | None, ...]
    post_val_by_axis: tuple[np.ndarray | None, ...]
    post_col_by_axis: tuple[np.ndarray | None, ...]
    # Physical prefactor & monopole C_const
    global_scale: float
    monopole_b_norm: float
    monopole_const: float = 0.0
    dim: int = 3

    @property
    def table_bytes_f64(self) -> int:
        """Total bytes of all Bessel operator tables stored in FP64."""
        total = (
            self.w_ev0.nbytes
            + self.w_od0.nbytes
            + self.idx_ev.nbytes
            + self.idx_od.nbytes
            + self.e2t_w0.nbytes
            + self.e2t_ch.nbytes
            + self.e2t_pz_sgn.nbytes
        )
        if self.w_ev1 is not None and self.w_od1 is not None:
            total += self.w_ev1.nbytes + self.w_od1.nbytes
        if self.e2t_w1 is not None:
            total += self.e2t_w1.nbytes
        for grp in (
            self.pre_val_by_axis,
            self.pre_col_by_axis,
            self.post_val_by_axis,
            self.post_col_by_axis,
        ):
            for arr in grp:
                if arr is not None:
                    total += arr.nbytes
        for ax in range(self.dim):
            total += (
                self.rule.phi_mode_by_axis[ax].nbytes
                + self.rule.d1_step_by_axis[ax].nbytes
                + self.rule.cu_step_by_axis[ax].nbytes
                + self.rule.su_step_by_axis[ax].nbytes
                + self.rule.cv_step_by_axis[ax].nbytes
                + self.rule.sv_step_by_axis[ax].nbytes
            )
        return int(total)


def _pack_bessel_t2e_e2t_tables(
    r0: np.ndarray,
    r1: np.ndarray | None,
    mode_pz: np.ndarray,
    mode_channels: list[list[int]],
    n_ch_p: int,
    n_modes: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
]:
    """Pack dense per-ring Bessel projections ``r0 (n_lam, n_ch_p, n_modes)``
    (and optional ``r1``) into compact parity-blocked T2E and E2T kernel tables.
    """
    n_lam = int(r0.shape[0])
    is_bih = r1 is not None

    # For T2E: for each channel c, collect even-z and odd-z contributing modes
    ch_ev_modes: list[list[int]] = [[] for _ in range(n_ch_p)]
    ch_od_modes: list[list[int]] = [[] for _ in range(n_ch_p)]
    for mu in range(n_modes):
        is_odd = int(mode_pz[mu]) != 0
        for c in mode_channels[mu]:
            if is_odd:
                ch_od_modes[c].append(mu)
            else:
                ch_ev_modes[c].append(mu)

    n_sec_ev = max((len(lst) for lst in ch_ev_modes), default=1)
    n_sec_od = max((len(lst) for lst in ch_od_modes), default=1)
    n_sec_ev = max(n_sec_ev, 1)
    n_sec_od = max(n_sec_od, 1)

    w_ev0 = np.zeros((n_sec_ev, n_lam, n_ch_p), dtype=np.float64)
    w_od0 = np.zeros((n_sec_od, n_lam, n_ch_p), dtype=np.float64)
    w_ev1 = np.zeros((n_sec_ev, n_lam, n_ch_p), dtype=np.float64) if is_bih else None
    w_od1 = np.zeros((n_sec_od, n_lam, n_ch_p), dtype=np.float64) if is_bih else None
    idx_ev = np.zeros((n_sec_ev, n_ch_p), dtype=np.int32)
    idx_od = np.zeros((n_sec_od, n_ch_p), dtype=np.int32)

    for c in range(n_ch_p):
        ev_list = ch_ev_modes[c]
        for k, mu in enumerate(ev_list):
            w_ev0[k, :, c] = r0[:, c, mu]
            if is_bih and w_ev1 is not None and r1 is not None:
                w_ev1[k, :, c] = r1[:, c, mu]
            idx_ev[k, c] = mu
        od_list = ch_od_modes[c]
        for k, mu in enumerate(od_list):
            w_od0[k, :, c] = r0[:, c, mu]
            if is_bih and w_od1 is not None and r1 is not None:
                w_od1[k, :, c] = r1[:, c, mu]
            idx_od[k, c] = mu

    # For E2T: for each mode mu, collect its contributing channels
    n_ch_pm = max((len(lst) for lst in mode_channels), default=1)
    n_ch_pm = max(n_ch_pm, 1)
    e2t_w0 = np.zeros((n_ch_pm, n_lam, n_modes), dtype=np.float64)
    e2t_w1 = (
        np.zeros((n_ch_pm, n_lam, n_modes), dtype=np.float64) if is_bih else None
    )
    e2t_ch = np.zeros((n_ch_pm, n_modes), dtype=np.int32)
    for mu in range(n_modes):
        for k, c in enumerate(mode_channels[mu]):
            e2t_w0[k, :, mu] = r0[:, c, mu]
            if is_bih and e2t_w1 is not None and r1 is not None:
                e2t_w1[k, :, mu] = r1[:, c, mu]
            e2t_ch[k, mu] = c
    e2t_pz_sgn = np.where(mode_pz != 0, -1.0, 1.0).astype(np.float64)

    return (
        np.ascontiguousarray(w_ev0),
        np.ascontiguousarray(w_od0),
        np.ascontiguousarray(w_ev1) if w_ev1 is not None else None,
        np.ascontiguousarray(w_od1) if w_od1 is not None else None,
        np.ascontiguousarray(idx_ev),
        np.ascontiguousarray(idx_od),
        np.ascontiguousarray(e2t_w0),
        np.ascontiguousarray(e2t_w1) if e2t_w1 is not None else None,
        np.ascontiguousarray(e2t_ch),
        np.ascontiguousarray(e2t_pz_sgn),
    )


@lru_cache(maxsize=64)
def _build_legendre_bessel_exp_ops_cached(
    order: int,
    kind: str,
    tol_key: float,
    box_extent_key: float,
    param_key: float,
    dim: int = 3,
) -> LegendreBesselExpOperators:
    """Build and cache :class:`LegendreBesselExpOperators` for 1D, 2D, or 3D."""
    d = _check_taylor_dim(dim)
    p = int(order)
    pde_order = 4 if kind == "biharmonic" else 2
    n_gamma = pde_order
    kb = param_key * box_extent_key if kind == "yukawa" else 0.0
    sigma_b = kb * kb if kind == "yukawa" else 0.0

    basis = build_legendre_basis(p, pde_order=pde_order, sigma_b=sigma_b, dim=d)
    rule = build_taylor_quadrature(tol_key, kind=kind, kappa_b=kb, dim=d)
    n_lam = rule.n_lam
    n_modes = basis.n_modes
    ids_arr = np.asarray(basis.full_ids, dtype=np.int32)
    n_vec = np.arange(p + 1, dtype=np.int32)
    s2 = np.sqrt(2.0 * n_vec.astype(np.float64) + 1.0)
    is_bih = kind == "biharmonic"

    use_lz = d == 3 and kind in ("laplace", "biharmonic")

    if d == 1:
        # 1D Yukawa: n_m = 3 (Goertzel-Clenshaw compatible), channel 0 active
        n_m = 3
        n_ch_p = 2 * n_m
        r0 = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64)
        for j in range(n_lam):
            e0, _ = legendre_exp_moments_1d(p, float(rule.s_decay[j]))
            r0[j, 0, :] = e0 @ basis.q_mat
        mode_pz = (basis.parities & 1).astype(np.int32)
        mode_channels = [[0] for _ in range(n_modes)]
        r1 = None
        lz_a: np.ndarray | None = None
    elif d == 2:
        # 2D Laplace/Yukawa: exact closed-form j_a(lam/2) * i_g(s/2)
        # Channels: m=0 (cs=0, even x, real) and m=1 (cs=0, odd x, imag); m=2 pad
        n_m = 3
        n_ch_p = 2 * n_m
        r0 = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64)
        # (-i)^a real/imag sign:
        #   a even -> (-1)^(a//2) in channel 0
        #   a odd  -> -(-1)^((a-1)//2) in channel 1
        a_sign = np.where(
            (n_vec & 1) == 0,
            np.where(((n_vec >> 1) & 1) == 0, 1.0, -1.0),
            np.where((((n_vec - 1) >> 1) & 1) == 0, -1.0, 1.0),
        )
        full_a = ids_arr[:, 0]
        full_g = ids_arr[:, 1]
        for j in range(n_lam):
            lj = float(rule.lam[j])
            sj = float(rule.s_decay[j])
            ja = (
                s2
                * np.asarray(spherical_jn(n_vec, 0.5 * lj), dtype=np.float64)
                * a_sign
            )
            ig, _ = legendre_exp_moments_1d(p, sj)
            vec_full = ja[full_a] * ig[full_g]
            proj_j = vec_full @ basis.q_mat  # (n_modes,)
            even_x = (basis.parities & 1) == 0
            r0[j, 0, even_x] = proj_j[even_x]
            r0[j, 1, ~even_x] = proj_j[~even_x]
        mode_pz = ((basis.parities >> 1) & 1).astype(np.int32)
        mode_channels = [
            [0 if (int(basis.parities[mu]) & 1) == 0 else 1] for mu in range(n_modes)
        ]
        r1 = None
        lz_a = None
    else:
        # 3D: 1D-FFT-Bessel projection (L_z-decoupled O(n_lam p^2) for
        # Laplace/Biharmonic, parity-blocked 4-sector for Yukawa)
        if use_lz:
            lz_dec = build_legendre_lz_decoupling(p, pde_order=pde_order)
            proj_basis = lz_dec.psi_mat
            lz_a = lz_dec.a_mat
            n_m = p + 1
            mode_pz = lz_dec.mode_pz
            mode_channels = [
                [int(lz_dec.mode_cs[mu]) * n_m + int(lz_dec.mode_m[mu])]
                for mu in range(n_modes)
            ]
        else:
            proj_basis = basis.q_mat
            lz_a = None
            m_max = max(p, math.ceil(1.2 * float(np.max(rule.lam)) + 10))
            n_m = m_max + 1
            mode_pz = ((basis.parities >> 2) & 1).astype(np.int32)
            # Map each (px, py) parity sector to its disjoint Fourier channels
            sec_chs: dict[tuple[int, int], list[int]] = {
                (0, 0): list(range(0, n_m, 2)),
                (1, 1): [n_m + m for m in range(2, n_m, 2)],
                (1, 0): list(range(1, n_m, 2)),
                (0, 1): [n_m + m for m in range(1, n_m, 2)],
            }
            mode_channels = [
                sec_chs[
                    (int(basis.parities[mu]) & 1, (int(basis.parities[mu]) >> 1) & 1)
                ]
                for mu in range(n_modes)
            ]

        n_ch_p = 2 * n_m
        n_phi = 1
        while n_phi < 2 * n_m + 32:
            n_phi *= 2
        phi = np.arange(n_phi, dtype=np.float64) * (2.0 * math.pi / float(n_phi))
        c_phi = np.cos(phi)
        s_phi = np.sin(phi)

        ab_pairs = [(a, n - a) for n in range(p + 1) for a in range(n + 1)]
        ab_idx = {ab: i for i, ab in enumerate(ab_pairs)}
        n_ab = len(ab_pairs)
        ab_arr = np.asarray(ab_pairs, dtype=np.int32)
        full_ab = np.asarray(
            [ab_idx[(int(a), int(b))] for a, b, _ in ids_arr], dtype=np.int32
        )
        full_g = ids_arr[:, 2]
        ab_sum = ab_arr[:, 0] + ab_arr[:, 1]
        ab_sign = np.where(
            (ab_sum & 1) == 0,
            np.where(((ab_sum >> 1) & 1) == 0, 1.0, -1.0),
            np.where((((ab_sum - 1) >> 1) & 1) == 0, -1.0, 1.0),
        )

        r0 = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64)
        r1 = np.zeros((n_lam, n_ch_p, n_modes), dtype=np.float64) if is_bih else None

        for j in range(n_lam):
            lj = float(rule.lam[j])
            sj = float(rule.s_decay[j])
            e0_z, e1_z = legendre_exp_moments_1d(p, sj, with_weighted=is_bih)
            ja = (
                np.asarray(
                    spherical_jn(n_vec[None, :], (0.5 * lj) * c_phi[:, None]),
                    dtype=np.float64,
                )
                * s2[None, :]
            )
            jb = (
                np.asarray(
                    spherical_jn(n_vec[None, :], (0.5 * lj) * s_phi[:, None]),
                    dtype=np.float64,
                )
                * s2[None, :]
            )
            b_phi = ja[:, ab_arr[:, 0]] * jb[:, ab_arr[:, 1]] * ab_sign[None, :]

            def _project_ring(
                z_mom: np.ndarray,
                out_ring: np.ndarray,
                b_mat: np.ndarray = b_phi,
            ) -> None:
                g_ab = np.zeros((n_ab, n_modes), dtype=np.float64)
                np.add.at(g_ab, full_ab, proj_basis * z_mom[full_g, None])
                f_phi = b_mat @ g_ab
                fft_c = np.fft.rfft(f_phi, axis=0) / float(n_phi)
                if use_lz:
                    for mu in range(n_modes):
                        ch = mode_channels[mu][0]
                        cs_i = ch // n_m
                        m_i = ch % n_m
                        if m_i == 0:
                            out_ring[ch, mu] = float(fft_c[0, mu].real)
                        elif cs_i == 0:
                            out_ring[ch, mu] = 2.0 * float(fft_c[m_i, mu].real)
                        else:
                            out_ring[ch, mu] = -2.0 * float(fft_c[m_i, mu].imag)
                else:
                    out_ring[0, :] = fft_c[0, :].real
                    out_ring[1:n_m, :] = 2.0 * fft_c[1:n_m, :].real
                    out_ring[n_m + 1 : 2 * n_m, :] = -2.0 * fft_c[1:n_m, :].imag

            _project_ring(e0_z, r0[j])
            if is_bih and e1_z is not None and r1 is not None:
                _project_ring(e1_z, r1[j])

    (
        w_ev0,
        w_od0,
        w_ev1,
        w_od1,
        idx_ev,
        idx_od,
        e2t_w0,
        e2t_w1,
        e2t_ch,
        e2t_pz_sgn,
    ) = _pack_bessel_t2e_e2t_tables(r0, r1, mode_pz, mode_channels, n_ch_p, n_modes)

    # Build verified sparse pre/post axis-swap (+ L_z transform) matrices
    pre_vals: list[np.ndarray | None] = []
    pre_cols: list[np.ndarray | None] = []
    post_vals: list[np.ndarray | None] = []
    post_cols: list[np.ndarray | None] = []

    if d == 1:
        pre_mats: list[np.ndarray | None] = [None]
        post_mats: list[np.ndarray | None] = [None]
    elif d == 2:
        w_y2x, _ = build_legendre_axis_swaps(
            p, pde_order=pde_order, sigma_b=sigma_b, dim=2
        )
        pre_mats = [None, w_y2x]
        post_mats = [None, w_y2x.T]
    else:
        w_z2y, w_z2x, _, _ = build_legendre_axis_swaps(
            p, pde_order=pde_order, sigma_b=sigma_b, dim=3
        )
        if use_lz and lz_a is not None:
            pre_mats = [lz_a.T, lz_a.T @ w_z2y, lz_a.T @ w_z2x]
            post_mats = [lz_a, w_z2y.T @ lz_a, w_z2x.T @ lz_a]
        else:
            pre_mats = [None, w_z2y, w_z2x]
            post_mats = [None, w_z2y.T, w_z2x.T]

    for ax, (pm, qm) in enumerate(zip(pre_mats, post_mats, strict=True)):
        if pm is None:
            pre_vals.append(None)
            pre_cols.append(None)
        else:
            pv, pc = pack_sparse_block_verified(
                pm,
                tol=1e-14,
                mode="relative",
                allow_dropped_columns=False,
                name=f"legendre_pre_ax{ax}",
            )
            pv.setflags(write=False)
            pc.setflags(write=False)
            pre_vals.append(pv)
            pre_cols.append(pc)
        if qm is None:
            post_vals.append(None)
            post_cols.append(None)
        else:
            qv, qc = pack_sparse_block_verified(
                qm,
                tol=1e-14,
                mode="relative",
                allow_dropped_columns=False,
                name=f"legendre_post_ax{ax}",
            )
            qv.setflags(write=False)
            qc.setflags(write=False)
            post_vals.append(qv)
            post_cols.append(qc)

    if d == 1:
        global_scale = 0.5 / float(param_key)
        monopole_const = 0.0
    elif d == 2:
        global_scale = 1.0 / (2.0 * math.pi)
        monopole_const = (
            rule.bih_const_c - math.log(float(box_extent_key))
            if kind == "laplace"
            else 0.0
        )
    elif kind in ("laplace", "yukawa"):
        global_scale = 1.0 / (4.0 * math.pi * box_extent_key)
        monopole_const = 0.0
    else:
        global_scale = -box_extent_key / (8.0 * math.pi)
        monopole_const = rule.bih_const_c

    for arr in (w_ev0, w_od0, idx_ev, idx_od, e2t_w0, e2t_ch, e2t_pz_sgn):
        arr.setflags(write=False)
    for arr_opt in (w_ev1, w_od1, e2t_w1):
        if arr_opt is not None:
            arr_opt.setflags(write=False)

    return LegendreBesselExpOperators(
        basis=basis,
        rule=rule,
        n_gamma=n_gamma,
        n_m=n_m,
        use_lz_decoupling=use_lz,
        w_ev0=w_ev0,
        w_od0=w_od0,
        w_ev1=w_ev1,
        w_od1=w_od1,
        idx_ev=idx_ev,
        idx_od=idx_od,
        e2t_w0=e2t_w0,
        e2t_w1=e2t_w1,
        e2t_ch=e2t_ch,
        e2t_pz_sgn=e2t_pz_sgn,
        pre_val_by_axis=tuple(pre_vals),
        pre_col_by_axis=tuple(pre_cols),
        post_val_by_axis=tuple(post_vals),
        post_col_by_axis=tuple(post_cols),
        global_scale=global_scale,
        monopole_b_norm=1.0,
        monopole_const=float(monopole_const),
        dim=d,
    )


def build_legendre_bessel_exp_operators(
    order: int,
    *,
    kind: str = "laplace",
    tol: float = 1e-9,
    box_extent: float = 1.0,
    kappa: float = 0.0,
    dim: int = 3,
) -> LegendreBesselExpOperators:
    """Return cached :class:`LegendreBesselExpOperators` for ``(order, kind,
    tol, box_extent, kappa, dim)``.
    """
    return _build_legendre_bessel_exp_ops_cached(
        int(order),
        kind,
        float(f"{float(tol):.6g}"),
        float(f"{float(box_extent):.12g}"),
        0.0 if abs(float(kappa)) < 1e-14 else float(f"{float(kappa):.10g}"),
        int(dim),
    )


# ---------------------------------------------------------------------------
# 6. Resonance-Free 2-Shell Collocation M2L / M2P / P2L & Legendre SVD Ops
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _collocation_nodes_and_pinv(
    order: int,
    pde_order: int,
    sigma_key: float,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build symmetric collocation nodes and pseudoinverse ``(pts, V_pinv)``
    for derivative-free M2L / M2P / P2L in :class:`LegendreBasisSpec`.

    - ``pde_order == 0`` (non-PDE): tensor Gauss--Legendre volume nodes
      (orthogonal, :math:`\\kappa_2(V) = 1.000`).
    - ``pde_order == 2, 4`` in 2D/3D: symmetric 2-shell Gauss--Legendre faces
      at :math:`r = 0.5` and :math:`r = 0.31`, avoiding interior Dirichlet
      Helmholtz resonances and achieving :math:`\\kappa_2(V) = O(10)`.
    - ``dim == 1``: Gauss--Legendre nodes on :math:`[-1/2, 1/2]`.
    """
    basis = _build_legendre_basis_cached(order, pde_order, sigma_key, None, dim)
    p = int(order)
    d = int(dim)

    if d == 1:
        q = max(p + 2, 4)
        t_gl, w_gl = leggauss(q)
        pts = (0.5 * t_gl)[:, None]
        w_sqrt = np.sqrt(0.5 * w_gl)
        v_mat = eval_legendre_basis(basis, pts) * w_sqrt[:, None]
        # Exact orthonormal quadrature: V^T V = I => V^+ = V^T
        v_pinv = np.ascontiguousarray(v_mat.T * w_sqrt[None, :], dtype=np.float64)
        pts = np.ascontiguousarray(pts, dtype=np.float64)
        pts.setflags(write=False)
        v_pinv.setflags(write=False)
        return pts, v_pinv

    if pde_order == 0:
        q = p + 1
        t_gl, w_gl = leggauss(q)
        u_1d = 0.5 * t_gl
        w_1d = 0.5 * w_gl
        if d == 2:
            gx, gy = np.meshgrid(u_1d, u_1d, indexing="ij")
            wx, wy = np.meshgrid(w_1d, w_1d, indexing="ij")
            pts = np.column_stack([gx.ravel(), gy.ravel()])
            w_all = (wx * wy).ravel()
        else:
            gx, gy, gz = np.meshgrid(u_1d, u_1d, u_1d, indexing="ij")
            wx, wy, wz = np.meshgrid(w_1d, w_1d, w_1d, indexing="ij")
            pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
            w_all = (wx * wy * wz).ravel()
        v_raw = eval_legendre_basis(basis, pts)
        v_pinv = np.ascontiguousarray(v_raw.T * w_all[None, :], dtype=np.float64)
        pts = np.ascontiguousarray(pts, dtype=np.float64)
        pts.setflags(write=False)
        v_pinv.setflags(write=False)
        return pts, v_pinv

    # PDE-conforming 2-shell symmetric Gauss-Legendre face nodes
    pts_list: list[np.ndarray] = []
    if d == 2:
        m_out = max(p + 2, 6)
        m_in = max(p // 2 + 3, 5) if (sigma_key != 0.0 or pde_order == 4) else 0
        for m_s, rad in ((m_out, 0.5), (m_in, 0.31)):
            if m_s <= 0:
                continue
            t_gl, _ = leggauss(m_s)
            u_s = rad * t_gl
            for sgn in (-rad, rad):
                pts_list.append(np.column_stack([np.full(m_s, sgn), u_s]))
                pts_list.append(np.column_stack([u_s, np.full(m_s, sgn)]))
    else:
        m_out = max((2 * p) // 3 + 3, 6)
        if pde_order == 4:
            m_in = max(p // 2 + 3, 5)
        elif sigma_key != 0.0:
            m_in = max(p // 3 + 3, 4)
        else:
            m_in = 0
        for m_s, rad in ((m_out, 0.5), (m_in, 0.31)):
            if m_s <= 0:
                continue
            t_gl, _ = leggauss(m_s)
            u_s = rad * t_gl
            g1, g2 = np.meshgrid(u_s, u_s, indexing="ij")
            g1_f, g2_f = g1.ravel(), g2.ravel()
            for ax in range(3):
                for sgn in (-rad, rad):
                    arr = np.empty((g1_f.size, 3), dtype=np.float64)
                    if ax == 0:
                        arr[:, 0], arr[:, 1], arr[:, 2] = sgn, g1_f, g2_f
                    elif ax == 1:
                        arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, sgn, g2_f
                    else:
                        arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, g2_f, sgn
                    pts_list.append(arr)

    pts = np.ascontiguousarray(np.vstack(pts_list), dtype=np.float64)
    v_mat = eval_legendre_basis(basis, pts)
    v_pinv = np.ascontiguousarray(np.linalg.pinv(v_mat), dtype=np.float64)
    pts.setflags(write=False)
    v_pinv.setflags(write=False)
    return pts, v_pinv


@lru_cache(maxsize=128)
def _collocation_nodes_and_pinv_general(
    order: int,
    pde_order: int,
    sigma_key: float,
    shift_key: tuple[complex, ...] | None,
    pde_terms_key: tuple[tuple[tuple[int, ...], complex], ...] | None,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build symmetric collocation nodes and pseudoinverse ``(pts, V_pinv)``
    for any :class:`LegendreBasisSpec` (including arbitrary constant-coefficient
    PDEs and shifted envelopes).

    Uses 2-shell symmetric Gauss--Legendre faces for 2nd/4th-order PDEs in
    2D/3D and automatically falls back to exact orthonormal tensor
    Gauss--Legendre volume nodes (:math:`\\kappa_2(V) = 1.000`) whenever the
    PDE order or operator structure requires interior degrees of freedom.
    """
    if pde_terms_key is None and shift_key is None:
        return _collocation_nodes_and_pinv(order, pde_order, sigma_key, dim)
    if pde_terms_key is not None:
        basis = _build_legendre_basis_general_cached(order, pde_terms_key, dim)
    else:
        basis = _build_legendre_basis_cached(
            order, pde_order, sigma_key, shift_key, dim
        )

    p = int(order)
    d = int(dim)
    dt = np.complex128 if basis.is_complex else np.float64

    def _volume_gl_nodes() -> tuple[np.ndarray, np.ndarray]:
        q = max(p + 1, 2)
        t_gl, w_gl = leggauss(q)
        u_1d = 0.5 * t_gl
        w_1d = 0.5 * w_gl
        if d == 1:
            pts_v = u_1d[:, None]
            w_all = w_1d
        elif d == 2:
            gx, gy = np.meshgrid(u_1d, u_1d, indexing="ij")
            wx, wy = np.meshgrid(w_1d, w_1d, indexing="ij")
            pts_v = np.column_stack([gx.ravel(), gy.ravel()])
            w_all = (wx * wy).ravel()
        else:
            gx, gy, gz = np.meshgrid(u_1d, u_1d, u_1d, indexing="ij")
            wx, wy, wz = np.meshgrid(w_1d, w_1d, w_1d, indexing="ij")
            pts_v = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
            w_all = (wx * wy * wz).ravel()
        v_raw = eval_legendre_basis(basis, pts_v)
        # Exact orthonormal quadrature: V^H diag(w) V = Q^H Q = I
        v_pinv_v = np.ascontiguousarray(v_raw.conj().T * w_all[None, :], dtype=dt)
        pts_v = np.ascontiguousarray(pts_v, dtype=np.float64)
        pts_v.setflags(write=False)
        v_pinv_v.setflags(write=False)
        return pts_v, v_pinv_v

    if d == 1 or basis.pde_order not in (2, 4):
        return _volume_gl_nodes()

    # 2-shell symmetric Gauss-Legendre face collocation (always includes inner
    # shell for general PDEs to avoid resonances and support order-4 operators)
    pts_list: list[np.ndarray] = []
    if d == 2:
        m_out = max(p + 2, 6)
        m_in = max(p // 2 + 3, 5)
        for m_s, rad in ((m_out, 0.5), (m_in, 0.31)):
            t_gl, _ = leggauss(m_s)
            u_s = rad * t_gl
            for sgn in (-rad, rad):
                pts_list.append(np.column_stack([np.full(m_s, sgn), u_s]))
                pts_list.append(np.column_stack([u_s, np.full(m_s, sgn)]))
    else:
        m_out = max((2 * p) // 3 + 3, 6)
        m_in = max(p // 2 + 3, 5) if basis.pde_order == 4 else max(p // 3 + 3, 4)
        for m_s, rad in ((m_out, 0.5), (m_in, 0.31)):
            t_gl, _ = leggauss(m_s)
            u_s = rad * t_gl
            g1, g2 = np.meshgrid(u_s, u_s, indexing="ij")
            g1_f, g2_f = g1.ravel(), g2.ravel()
            for ax in range(3):
                for sgn in (-rad, rad):
                    arr = np.empty((g1_f.size, 3), dtype=np.float64)
                    if ax == 0:
                        arr[:, 0], arr[:, 1], arr[:, 2] = sgn, g1_f, g2_f
                    elif ax == 1:
                        arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, sgn, g2_f
                    else:
                        arr[:, 0], arr[:, 1], arr[:, 2] = g1_f, g2_f, sgn
                    pts_list.append(arr)

    pts = np.ascontiguousarray(np.vstack(pts_list), dtype=np.float64)
    if pts.shape[0] < basis.n_modes:
        return _volume_gl_nodes()
    v_mat = eval_legendre_basis(basis, pts)
    u_svd, s_svd, vh_svd = np.linalg.svd(v_mat, full_matrices=False)
    if s_svd.size < basis.n_modes or float(s_svd[-1]) < 1e-6 * max(
        float(s_svd[0]), 1e-300
    ):
        return _volume_gl_nodes()
    v_pinv = np.ascontiguousarray(
        (vh_svd.conj().T / s_svd[None, :]) @ u_svd.conj().T, dtype=dt
    )
    pts.setflags(write=False)
    v_pinv.setflags(write=False)
    return pts, v_pinv


def _collocation_for_basis(
    basis: LegendreBasisSpec,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached ``(pts, V_pinv)`` for *basis*."""
    return _collocation_nodes_and_pinv_general(
        basis.order,
        basis.pde_order,
        _quantize_sigma(basis.sigma_b),
        basis.shift_vec,
        basis.pde_terms,
        basis.dim,
    )


def _resolve_source_basis(basis: LegendreBasisSpec) -> LegendreBasisSpec:
    """Return the formal-adjoint source basis matching target *basis*."""
    if basis.pde_terms is not None:
        terms_d = dict(basis.pde_terms)
        if not is_self_adjoint_pde(terms_d):
            adj_key = _quantize_pde_terms(adjoint_pde_terms(terms_d), basis.dim)
            return _build_legendre_basis_general_cached(
                basis.order, adj_key, basis.dim
            )
    elif basis.shift_vec is not None:
        neg_shift = tuple(-c for c in basis.shift_vec)
        return _build_legendre_basis_cached(
            basis.order,
            basis.pde_order,
            _quantize_sigma(basis.sigma_b),
            neg_shift,
            basis.dim,
        )
    return basis


def build_legendre_m2l_matrices(
    parsed: ParsedTaylorKernel,
    basis: LegendreBasisSpec,
    d_arr: np.ndarray,
    *,
    source_basis: LegendreBasisSpec | None = None,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact M2L matrices ``T_all (M, n_modes_tgt, n_modes_src)`` in the
    orthonormal :class:`LegendreBasisSpec` with zero monomials and zero
    high-order derivatives.

    Satisfies :math:`G(b(\\mathbf{d}_m + \\mathbf{v} - \\mathbf{u})) \\approx
    \\mathbf{B}_{\\text{tgt}}(\\mathbf{v})^T\\, T_{\\text{all}}[m]\\,
    \\mathbf{B}_{\\text{src}}(\\mathbf{u})`. For non-self-adjoint PDEs (such as
    convection--diffusion :math:`\\Delta + \\mathbf{v}\\cdot\\nabla - \\sigma`),
    when *source_basis* is ``None``, automatically uses the formal adjoint basis
    :math:`\\ker(\\mathcal{L}^*)` on the source side.
    """
    if parsed.dim != basis.dim:
        raise ValueError(
            f"parsed.dim={parsed.dim} does not match basis.dim={basis.dim}"
        )
    src_basis = (
        _resolve_source_basis(basis) if source_basis is None else source_basis
    )
    if src_basis.dim != basis.dim:
        raise ValueError(
            f"source_basis.dim={src_basis.dim} does not match basis.dim={basis.dim}"
        )
    d_f64 = np.ascontiguousarray(d_arr, dtype=np.float64)
    m_offs = int(d_f64.shape[0])
    pts_t, v_pinv_t = _collocation_for_basis(basis)
    if src_basis is basis:
        pts_s, v_pinv_s = pts_t, v_pinv_t
    else:
        pts_s, v_pinv_s = _collocation_for_basis(src_basis)
    dt = (
        np.complex128
        if (parsed.is_complex or basis.is_complex or src_basis.is_complex)
        else np.float64
    )
    t_all = np.empty((m_offs, basis.n_modes, src_basis.n_modes), dtype=dt)
    b_ext = float(box_extent)
    delta_pts = pts_t[:, None, :] - pts_s[None, :, :]  # (Ns_t, Ns_s, d)
    v_pinv_s_t = v_pinv_s.T
    for m_i in range(m_offs):
        disp = b_ext * (d_f64[m_i][None, None, :] + delta_pts)
        g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
        t_all[m_i] = (v_pinv_t @ g_mat) @ v_pinv_s_t
    return np.ascontiguousarray(t_all)


def eval_legendre_m2p_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: LegendreBasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build derivative-free M2P matrix ``(N_pts, n_modes)`` mapping Legendre
    multipoles to target displacements *w_pts* (in dimensionless box units).
    """
    pts, v_pinv = _collocation_for_basis(basis)
    w_f64 = np.ascontiguousarray(w_pts, dtype=np.float64)
    disp = float(box_extent) * (w_f64[:, None, :] - pts[None, :, :])
    dt = np.complex128 if (parsed.is_complex or basis.is_complex) else np.float64
    g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
    return np.ascontiguousarray(g_mat @ v_pinv.T)


def eval_legendre_p2l_kernel_mat(
    parsed: ParsedTaylorKernel,
    basis: LegendreBasisSpec,
    w_pts: np.ndarray,
    box_extent: float,
) -> np.ndarray:
    """Build derivative-free P2L matrix ``(n_modes, N_pts)`` mapping source
    displacements *w_pts* (in dimensionless box units) to Legendre locals.
    """
    pts, v_pinv = _collocation_for_basis(basis)
    w_f64 = np.ascontiguousarray(w_pts, dtype=np.float64)
    disp = float(box_extent) * (pts[:, None, :] - w_f64[None, :, :])
    dt = np.complex128 if (parsed.is_complex or basis.is_complex) else np.float64
    g_mat = np.asarray(eval_kernel_direct(parsed, disp), dtype=dt)
    return np.ascontiguousarray(v_pinv @ g_mat)


def _compress_cone_pair_svd_unblocked(
    t_all: np.ndarray,
    tol: float,
) -> SVDConePairOps:
    """Compress full signed cone M2L matrices ``t_all (n_offs, n_m, n_m)``
    via unblocked SVD (used when mixed derivatives or convection break
    axis-reflection parity).
    """
    _, n_modes, _ = t_all.shape
    is_cplx = np.iscomplexobj(t_all)
    dt = np.complex128 if is_cplx else np.float64

    m_left = t_all.transpose(1, 0, 2).reshape(n_modes, -1)
    r_left = np.asarray(np.linalg.qr(m_left.conj().T, mode="r"))
    u_raw, su, _ = np.linalg.svd(r_left.conj().T, full_matrices=False)

    m_right = t_all.transpose(2, 0, 1).reshape(n_modes, -1).conj()
    r_right = np.asarray(np.linalg.qr(m_right.conj().T, mode="r"))
    v_raw, sv, _ = np.linalg.svd(r_right.conj().T, full_matrices=False)

    thresh_u = 0.025 * float(tol) * max(float(su[0]) if su.size else 0.0, 1e-300)
    thresh_v = 0.025 * float(tol) * max(float(sv[0]) if sv.size else 0.0, 1e-300)
    r_u = max(1, int(np.sum(su > thresh_u)))
    r_v = max(1, int(np.sum(sv > thresh_v)))
    rank = max(r_u, r_v)

    u_mat = np.zeros((n_modes, rank), dtype=dt)
    v_mat = np.zeros((n_modes, rank), dtype=dt)
    u_mat[:, :r_u] = u_raw[:, :r_u]
    v_mat[:, :r_v] = v_raw[:, :r_v]

    c_quad = np.ascontiguousarray(
        u_mat.conj().T[None, :, :] @ t_all @ v_mat[None, :, :], dtype=dt
    )
    t_rec = u_mat[None, :, :] @ c_quad @ v_mat.conj().T[None, :, :]
    max_rel_err = float(
        np.max(
            np.linalg.norm(t_all - t_rec, axis=(1, 2))
            / np.maximum(np.linalg.norm(t_all, axis=(1, 2)), 1e-300)
        )
    )
    ones_r = np.ones(rank, dtype=np.float64)
    u_sx = ones_r.copy()
    u_sy = ones_r.copy()
    u_sz = ones_r.copy()
    v_sx = ones_r.copy()
    v_sy = ones_r.copy()
    v_sz = ones_r.copy()
    for arr in (u_mat, v_mat, c_quad, u_sx, u_sy, u_sz, v_sx, v_sy, v_sz):
        arr.setflags(write=False)
    return SVDConePairOps(
        rank=rank,
        u_mat=u_mat,
        v_mat=v_mat,
        c_quad=c_quad,
        u_sgn_x=u_sx,
        u_sgn_y=u_sy,
        u_sgn_z=u_sz,
        v_sgn_x=v_sx,
        v_sgn_y=v_sy,
        v_sgn_z=v_sz,
        max_rel_err=max_rel_err,
    )


def _kernel_has_axis_refl_symmetry(parsed: ParsedTaylorKernel) -> bool:
    """Return whether *parsed* has definite even/odd symmetry along every axis."""
    if parsed.is_isotropic or parsed.kind in ("stokeslet", "elasticity"):
        return True
    if parsed.dim == 1:
        return parsed.is_isotropic
    try:
        symbolic_kernel_axis_refl_signs(parsed)
    except ValueError:
        return False
    return True


@lru_cache(maxsize=64)
def _build_legendre_svd_ops_cached(
    order: int,
    parsed: ParsedTaylorKernel,
    tol_key: float,
    box_extent_key: float,
    pde_terms_phys_key: tuple[tuple[tuple[int, ...], complex], ...] | None = None,
) -> SVDOperators:
    """Build and cache :class:`SVDOperators` in the orthonormal Legendre basis."""
    d = parsed.dim
    p = int(order)
    sigma_b = parsed.sigma_at_extent(box_extent_key)
    if pde_terms_phys_key is not None:
        scaled_0 = normalize_pde_terms(
            dict(pde_terms_phys_key), dim=d, box_extent=box_extent_key
        )
        scaled_key_0 = _quantize_pde_terms(scaled_0, d)
        basis = _build_legendre_basis_general_cached(p, scaled_key_0, d)
        if not is_self_adjoint_pde(scaled_0):
            adj_key_0: tuple[tuple[tuple[int, ...], complex], ...] | None = (
                _quantize_pde_terms(adjoint_pde_terms(scaled_0), d)
            )
        else:
            adj_key_0 = scaled_key_0
    else:
        scaled_key_0 = None
        adj_key_0 = None
        basis = build_legendre_basis(
            p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=d
        )

    use_full_signed = False
    if pde_terms_phys_key is not None:
        use_full_signed = (
            (not basis.has_full_orthant_parity)
            or (adj_key_0 != scaled_key_0)
            or (not _kernel_has_axis_refl_symmetry(parsed))
        )
    elif d == 1 and not parsed.is_isotropic:
        use_full_signed = False
    elif (
        not parsed.is_isotropic
        and parsed.kind == "symbolic"
        and d in (2, 3)
        and not _kernel_has_axis_refl_symmetry(parsed)
    ):
        use_full_signed = True

    q_offs = _canonical_quadrant_offsets(d)
    if use_full_signed:
        cone_offs, _, _ = canonical_list2_cone_tables(d)
        cps_full: list[SVDConePairOps] = []
        for ax in range(d):
            pk_ax = _rotate_parsed_kernel_for_axis(parsed, ax)
            if scaled_key_0 is not None:
                bas_tgt_ax = _build_legendre_basis_general_cached(
                    p, _rotate_pde_terms(scaled_key_0, ax, d), d
                )
                assert adj_key_0 is not None
                bas_src_ax = (
                    bas_tgt_ax
                    if adj_key_0 == scaled_key_0
                    else _build_legendre_basis_general_cached(
                        p, _rotate_pde_terms(adj_key_0, ax, d), d
                    )
                )
            else:
                bas_tgt_ax = basis
                bas_src_ax = basis
            offs_pos = cone_offs[2 * ax].astype(np.float64)
            offs_neg = cone_offs[2 * ax + 1].astype(np.float64).copy()
            offs_neg[:, -1] *= -1.0
            all_offs = np.ascontiguousarray(np.vstack([offs_pos, offs_neg]))
            t_all = build_legendre_m2l_matrices(
                pk_ax,
                bas_tgt_ax,
                all_offs,
                source_basis=bas_src_ax,
                box_extent=box_extent_key,
            )
            cps_full.append(_compress_cone_pair_svd_unblocked(t_all, tol_key))
        cone_pairs: tuple[SVDConePairOps, ...] = tuple(cps_full)
    elif d == 1 and not parsed.is_isotropic:
        q_offs = np.ascontiguousarray([[2], [3], [-2], [-3]], dtype=np.int32)
        t_quad = build_legendre_m2l_matrices(
            parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
        )
        cp0 = _compress_cone_pair_svd(t_quad, basis, tol_key)  # type: ignore[arg-type]
        cone_pairs = (cp0,)
    elif parsed.is_isotropic and scaled_key_0 is None:
        t_quad = build_legendre_m2l_matrices(
            parsed, basis, q_offs.astype(np.float64), box_extent=box_extent_key
        )
        cp0 = _compress_cone_pair_svd(t_quad, basis, tol_key)  # type: ignore[arg-type]
        cone_pairs = tuple(cp0 for _ in range(d))
    else:
        if parsed.kind == "symbolic" and d in (2, 3):
            symbolic_kernel_axis_refl_signs(parsed)
        cps: list[SVDConePairOps] = []
        for ax in range(d):
            pk_ax = _rotate_parsed_kernel_for_axis(parsed, ax)
            if scaled_key_0 is not None:
                bas_ax = _build_legendre_basis_general_cached(
                    p, _rotate_pde_terms(scaled_key_0, ax, d), d
                )
            else:
                bas_ax = basis
            t_quad_ax = build_legendre_m2l_matrices(
                pk_ax, bas_ax, q_offs.astype(np.float64), box_extent=box_extent_key
            )
            cps.append(_compress_cone_pair_svd(t_quad_ax, bas_ax, tol_key))  # type: ignore[arg-type]
        cone_pairs = tuple(cps)

    dummy_v = np.zeros((1, 1), dtype=np.float64)
    dummy_c = np.zeros((1, 1), dtype=np.int32)
    if d == 3:
        if scaled_key_0 is not None:
            assert adj_key_0 is not None
            w_tgt_z2y, w_tgt_z2x, _, _ = _build_legendre_axis_swaps_general_cached(
                p, scaled_key_0, 3
            )
            if adj_key_0 == scaled_key_0:
                w_src_z2y, w_src_z2x = w_tgt_z2y, w_tgt_z2x
            else:
                w_src_z2y, w_src_z2x, _, _ = (
                    _build_legendre_axis_swaps_general_cached(p, adj_key_0, 3)
                )
        else:
            w_tgt_z2y, w_tgt_z2x, _, _ = build_legendre_axis_swaps(
                p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=3
            )
            w_src_z2y, w_src_z2x = w_tgt_z2y, w_tgt_z2x
        sw_z2y_v, sw_z2y_c = pack_sparse_block_verified(
            w_src_z2y,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="leg_svd_z2y",
        )
        sw_z2x_v, sw_z2x_c = pack_sparse_block_verified(
            w_src_z2x,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="leg_svd_z2x",
        )
        sw_y2z_tv, sw_y2z_tc = pack_sparse_block_verified(
            w_tgt_z2y.T,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="leg_svd_y2z_t",
        )
        sw_x2z_tv, sw_x2z_tc = pack_sparse_block_verified(
            w_tgt_z2x.T,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="leg_svd_x2z_t",
        )
    elif d == 2:
        if scaled_key_0 is not None:
            assert adj_key_0 is not None
            w_tgt_y2x, _ = _build_legendre_axis_swaps_general_cached(
                p, scaled_key_0, 2
            )
            if adj_key_0 == scaled_key_0:
                w_src_y2x = w_tgt_y2x
            else:
                w_src_y2x, _ = _build_legendre_axis_swaps_general_cached(
                    p, adj_key_0, 2
                )
        else:
            w_tgt_y2x, _ = build_legendre_axis_swaps(
                p, pde_order=parsed.pde_order, sigma_b=sigma_b, dim=2
            )
            w_src_y2x = w_tgt_y2x
        sw_z2y_v, sw_z2y_c = pack_sparse_block_verified(
            w_src_y2x,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="leg_svd_y2x",
        )
        sw_y2z_tv, sw_y2z_tc = pack_sparse_block_verified(
            w_tgt_y2x.T,
            tol=1e-14,
            mode="relative",
            allow_dropped_columns=False,
            name="leg_svd_x2y_t",
        )
        sw_z2x_v, sw_z2x_c = dummy_v.copy(), dummy_c.copy()
        sw_x2z_tv, sw_x2z_tc = dummy_v.copy(), dummy_c.copy()
    else:
        sw_z2y_v, sw_z2y_c = dummy_v.copy(), dummy_c.copy()
        sw_z2x_v, sw_z2x_c = dummy_v.copy(), dummy_c.copy()
        sw_y2z_tv, sw_y2z_tc = dummy_v.copy(), dummy_c.copy()
        sw_x2z_tv, sw_x2z_tc = dummy_v.copy(), dummy_c.copy()

    for arr in (
        q_offs,
        sw_z2y_v,
        sw_z2y_c,
        sw_z2x_v,
        sw_z2x_c,
        sw_y2z_tv,
        sw_y2z_tc,
        sw_x2z_tv,
        sw_x2z_tc,
    ):
        arr.setflags(write=False)

    return SVDOperators(
        basis=basis,  # type: ignore[arg-type]
        parsed=parsed,
        tol=tol_key,
        is_complex=parsed.is_complex or basis.is_complex,
        cone_pair_ops=cone_pairs,
        swap_z2y_val=sw_z2y_v,
        swap_z2y_col=sw_z2y_c,
        swap_z2x_val=sw_z2x_v,
        swap_z2x_col=sw_z2x_c,
        swap_y2z_t_val=sw_y2z_tv,
        swap_y2z_t_col=sw_y2z_tc,
        swap_x2z_t_val=sw_x2z_tv,
        swap_x2z_t_col=sw_x2z_tc,
        quad_offsets=q_offs,
        dim=d,
        full_signed_cones=use_full_signed,
    )


def build_legendre_svd_operators(
    order: int,
    parsed: ParsedTaylorKernel,
    *,
    tol: float = 1e-9,
    box_extent: float = 1.0,
    pde_terms_phys: Mapping[tuple[int, ...], float | complex] | None = None,
) -> SVDOperators:
    """Return cached
    :class:`~volumential.fmm.taylor_m2l.operators.SVDOperators` constructed in
    the orthonormal :class:`LegendreBasisSpec` (supporting arbitrary
    constant-coefficient PDEs via *pde_terms_phys*).
    """
    terms_key = (
        _quantize_pde_terms(pde_terms_phys, parsed.dim)
        if pde_terms_phys is not None
        else None
    )
    eff_ext = (
        1.0
        if (parsed.is_homogeneous and terms_key is None)
        else float(f"{float(box_extent):.12g}")
    )
    return _build_legendre_svd_ops_cached(
        int(order), parsed, float(f"{float(tol):.6g}"), eff_ext, terms_key
    )


# ---------------------------------------------------------------------------
# 7. Per-Level Adaptive Order p(L) & Basis Auto-Switch Policy
# ---------------------------------------------------------------------------


def select_adaptive_orders_by_level(
    nlevels: int,
    root_extent: float,
    *,
    tol: float,
    kind: str = "laplace",
    param: float = 0.0,
    dim: int = 3,
    min_order: int = 4,
    max_order: int = 48,
) -> tuple[int, ...]:
    """Select per-level expansion orders :math:`p(L)` for ``L = 0..nlevels-1``.

    Uses the Helmholtz excess-bandwidth law
    :math:`p(L) \\approx p_0(\\varepsilon) + \\lceil c_1 k H_L +
    c_2 (k H_L)^{1/3} \\log_{10}(1/\\varepsilon) \\rceil` so fine leaves keep
    small :math:`p` while coarse levels scale smoothly with optical box size
    :math:`k H_L`.
    """
    nlev = int(nlevels)
    if nlev < 1:
        raise ValueError(f"nlevels must be >= 1, got {nlevels!r}")
    d = _check_taylor_dim(dim)
    tol_f = max(float(tol), 1e-13)
    log_eps = max(2.0, -math.log10(tol_f))
    p_lap = select_taylor_m2l_order(tol_f, kind="laplace", param_b=0.0, dim=d)

    orders: list[int] = []
    for lev in range(nlev):
        # Levels 0 and 1 never participate in M2L; cap them to level 2's order
        eff_lev = max(lev, min(2, nlev - 1))
        h_l = float(root_extent) * (0.5**eff_lev)
        kb = abs(float(param)) * h_l
        if kind == "helmholtz" and kb > 0.0:
            # Rokhlin excess-bandwidth rule for box circumradius R = sqrt(d)/2 * H_L
            kr = 0.5 * math.sqrt(float(d)) * kb
            extra = math.ceil(1.15 * kr + 0.35 * (kr ** (1.0 / 3.0)) * log_eps)
            p_l = p_lap + extra
        elif kind == "yukawa" and kb > 0.5:
            p_l = p_lap + min(8, math.ceil(0.35 * kb))
        else:
            p_l = p_lap
        orders.append(max(int(min_order), min(int(max_order), int(p_l))))
    return tuple(orders)


#: Default switch order :math:`p^*` above which ``basis="auto"`` selects
#: ``"legendre"`` over ``"monomial"`` (calibrated empirically on 3D AVX-512 CPU:
#: at :math:`p \ge 18`, monomial swap conditioning exceeds :math:`5\times 10^6`
#: while Legendre delivers 75x--850x higher accuracy at ~1% wall-clock overhead).
AUTO_LEGENDRE_ORDER_THRESHOLD: int = 18

#: Default dimensionless wavenumber :math:`kb^*` above which ``basis="auto"``
#: selects ``"legendre"`` over ``"monomial"`` (calibrated across 2D/3D Helmholtz
#: :math:`kH \in [0, 16]`).
AUTO_LEGENDRE_KB_THRESHOLD: float = 3.0


def resolve_basis_kind(
    basis: str,
    *,
    max_order: int,
    max_param_b: float = 0.0,
    tol: float = 1e-9,
    has_adaptive_orders: bool = False,
    has_custom_pde: bool = False,
    pde: Any = None,
    dim: int = 3,
    pde_kwargs: dict[str, Any] | None = None,
) -> str:
    """Resolve ``basis in ('monomial', 'legendre', 'recurrence', 'auto')``
    into a concrete basis kind.

    When ``basis == "auto"`` and a 2D/3D *pde* descriptor is supplied,
    delegates to :func:`~volumential.fmm.pde_recurrence.symmetry.select_pde_basis`
    to choose ``"recurrence"`` for symmetric PDEs up to :math:`p \\le 36` in 3D
    (or any :math:`p` in 2D) and ``"legendre"`` for non-symmetric PDEs or
    :math:`p > 36` in 3D. When *pde* is ``None`` (or ``dim == 1``), preserves
    the legacy monomial/Legendre heuristic for backward compatibility.
    """
    b = str(basis).strip().lower()
    if b in ("monomial", "legendre", "recurrence"):
        return b
    if b != "auto":
        raise ValueError(
            f"unknown basis={basis!r}; expected 'monomial', 'legendre', "
            f"'recurrence', or 'auto'"
        )
    if pde is not None and int(dim) in (2, 3):
        from volumential.fmm.pde_recurrence.symmetry import select_pde_basis

        return select_pde_basis(
            pde,
            order=int(max_order),
            dim=int(dim),
            domain="cube",
            **(pde_kwargs or {}),
        )
    if (
        has_custom_pde
        or has_adaptive_orders
        or int(max_order) >= AUTO_LEGENDRE_ORDER_THRESHOLD
        or float(max_param_b) >= AUTO_LEGENDRE_KB_THRESHOLD
        or float(tol) < 1e-10
    ):
        return "legendre"
    return "monomial"


__all__ = [
    "AUTO_LEGENDRE_KB_THRESHOLD",
    "AUTO_LEGENDRE_ORDER_THRESHOLD",
    "LegendreBasisSpec",
    "LegendreBesselExpOperators",
    "LegendreLzDecoupling",
    "adjoint_pde_terms",
    "build_legendre_all_orthant_m2m",
    "build_legendre_axis_swaps",
    "build_legendre_basis",
    "build_legendre_bessel_exp_operators",
    "build_legendre_lz_decoupling",
    "build_legendre_m2l_matrices",
    "build_legendre_octant_m2m",
    "build_legendre_pde_basis",
    "build_legendre_svd_operators",
    "detect_pde_parity_axes",
    "eval_legendre_basis",
    "eval_legendre_m2p_kernel_mat",
    "eval_legendre_p2l_kernel_mat",
    "is_self_adjoint_pde",
    "legendre_coord_matrix_1d",
    "legendre_diff_matrix_1d",
    "legendre_diff_power_1d",
    "legendre_exp_moments_1d",
    "legendre_shift_matrix_1d",
    "normalize_pde_terms",
    "parse_symbolic_pde",
    "pde_order_from_terms",
    "resolve_basis_kind",
    "select_adaptive_orders_by_level",
]
