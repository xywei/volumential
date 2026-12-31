# SPDX-License-Identifier: MIT
"""1D orthonormal Legendre operators, basis spec, and symbolic PDE term algebra."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.special import spherical_in

from volumential.fmm.taylor_m2l.basis import DEFAULT_RHO, _check_taylor_dim


@lru_cache(maxsize=128)
def legendre_diff_matrix_1d(order: int) -> np.ndarray:
    """Return exact upper-triangular 1D differentiation matrix on
    :math:`\\hat{P}_n(u) = \\sqrt{2n + 1}\\, P_n(2u)` over ``[-1/2, 1/2]``.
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
    """Return exact 1D differentiation matrix power :math:`D_1^{\\text{deriv}}`."""
    p, k = int(order), int(deriv)
    if k < 0:
        raise ValueError(f"deriv must be >= 0, got {deriv!r}")
    if k == 0:
        out = np.eye(p + 1, dtype=np.float64)
    elif k == 1:
        return legendre_diff_matrix_1d(p)
    elif k > p:
        out = np.zeros((p + 1, p + 1), dtype=np.float64)
    else:
        out = np.ascontiguousarray(
            legendre_diff_matrix_1d(p) @ legendre_diff_power_1d(p, k - 1),
            dtype=np.float64,
        )
    out.setflags(write=False)
    return out


@lru_cache(maxsize=128)
def legendre_coord_matrix_1d(order: int) -> np.ndarray:
    """Return exact symmetric tridiagonal multiplication-by-:math:`u` matrix."""
    p = int(order)
    x_mat = np.zeros((p + 1, p + 1), dtype=np.float64)
    if p > 0:
        n = np.arange(p, dtype=np.float64)
        vals = (n + 1.0) / (2.0 * np.sqrt((2.0 * n + 1.0) * (2.0 * n + 3.0)))
        idx = np.arange(p)
        x_mat[idx + 1, idx] = x_mat[idx, idx + 1] = vals
    x_mat.setflags(write=False)
    return x_mat


@lru_cache(maxsize=256)
def legendre_shift_matrix_1d(
    order_child: int, order_parent: int, half_sign: float = 1.0
) -> np.ndarray:
    """Return exact 1D child-to-parent shift matrix ``(pc + 1, pp + 1)``."""
    pc, pp = int(order_child), int(order_parent)
    sgn = 1.0 if float(half_sign) >= 0.0 else -1.0
    t_gl, w_gl = leggauss(max(pc, pp) + 2)
    s_c = np.sqrt(2.0 * np.arange(pc + 1, dtype=np.float64) + 1.0)
    s_p = np.sqrt(2.0 * np.arange(pp + 1, dtype=np.float64) + 1.0)
    v_c = legvander(t_gl, pc) * s_c[None, :]
    v_p = legvander(0.5 * t_gl + 0.5 * sgn, pp) * s_p[None, :]
    s_1d = np.triu(np.ascontiguousarray((v_c.T * (0.5 * w_gl)[None, :]) @ v_p))
    s_1d.setflags(write=False)
    return s_1d


def legendre_exp_moments_1d(
    order: int, rate_s: float, *, with_weighted: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute exact 1D Legendre--exponential moments on ``[-1/2, 1/2]``."""
    p, s = int(order), float(rate_s)
    n_vec = np.arange(p + 1, dtype=np.int32)
    s2 = np.sqrt(2.0 * n_vec.astype(np.float64) + 1.0)
    half_s = 0.5 * s
    if abs(half_s) < 1e-14:
        e0 = np.zeros(p + 1, dtype=np.float64)
        e0[0] = 1.0
        return e0, (np.zeros(p + 1, dtype=np.float64) if with_weighted else None)

    if s >= 0.0:
        ig = np.asarray(spherical_in(n_vec, half_s), dtype=np.float64)
    else:
        sgn_g = np.where((n_vec & 1) == 0, 1.0, -1.0)
        ig = sgn_g * np.asarray(spherical_in(n_vec, -half_s), dtype=np.float64)
    e0 = s2 * ig
    if not np.all(np.isfinite(e0)):
        t_gl, w_gl = leggauss(max(p + 16, math.ceil(abs(s)) + 16))
        e0 = (0.5 * w_gl * np.exp(0.5 * s * t_gl)) @ (
            legvander(t_gl, p) * s2[None, :]
        )
    e0 = np.ascontiguousarray(e0, dtype=np.float64)
    if not with_weighted:
        return e0, None
    e0_ext, _ = legendre_exp_moments_1d(p + 1, s, with_weighted=False)
    e1 = (-s) * (legendre_coord_matrix_1d(p + 1)[: p + 1, :] @ e0_ext)
    return e0, np.ascontiguousarray(e1, dtype=np.float64)


@dataclass(frozen=True)
class LegendreBasisSpec:
    """Orthonormal PDE-conforming :math:`d`-D Legendre basis specification."""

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
        """Whether every coordinate axis preserves reflection parity."""
        if self.parity_axes is None:
            return self.shift_vec is None
        return len(self.parity_axes) == self.dim


def normalize_pde_terms(
    pde_terms: Mapping[tuple[int, ...], float | complex],
    dim: int | None = None,
    *,
    box_extent: float = 1.0,
) -> dict[tuple[int, ...], float | complex]:
    """Validate, clean, and scale a constant-coefficient PDE term mapping."""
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
                f"PDE multi-index {beta!r} length {len(beta)} != dim={inferred_dim}"
            )
        c_val = complex(raw_coeff)
        if not (math.isfinite(c_val.real) and math.isfinite(c_val.imag)):
            raise ValueError(
                f"PDE coefficient for {beta!r} must be finite, got {raw_coeff!r}"
            )
        if abs(c_val) > 0.0:
            cleaned[beta] = cleaned.get(beta, 0.0j) + c_val * (b_ext ** (-sum(beta)))
    out: dict[tuple[int, ...], float | complex] = {}
    for beta in sorted(cleaned):
        c_val = cleaned[beta]
        if abs(c_val) > 0.0:
            out[beta] = (
                float(c_val.real)
                if abs(c_val.imag) <= 1e-15 * max(1.0, abs(c_val.real))
                else c_val
            )
    return out


def pde_order_from_terms(
    pde_terms: Mapping[tuple[int, ...], float | complex],
) -> int:
    """Return total PDE order :math:`\\max |\\boldsymbol{\\beta}|`."""
    return max(
        (sum(beta) for beta, c in pde_terms.items() if abs(c) > 0.0), default=0
    )


def adjoint_pde_terms(
    pde_terms: Mapping[tuple[int, ...], float | complex],
) -> dict[tuple[int, ...], float | complex]:
    """Return formal adjoint PDE terms :math:`(-1)^{|\\beta|} c_\\beta`."""
    return {
        beta: (-1.0 if (sum(beta) & 1) else 1.0) * coeff
        for beta, coeff in pde_terms.items()
        if abs(coeff) > 0.0
    }


def is_self_adjoint_pde(
    pde_terms: Mapping[tuple[int, ...], float | complex],
) -> bool:
    """Return whether :math:`\\ker(\\mathcal{L}^*) = \\ker(\\mathcal{L})`."""
    return len({sum(beta) & 1 for beta, c in pde_terms.items() if abs(c) > 0.0}) <= 1


def detect_pde_parity_axes(
    pde_terms: Mapping[tuple[int, ...], float | complex], dim: int
) -> tuple[tuple[int, ...], int]:
    """Detect axes along which :math:`\\mathcal{L}(\\partial)` preserves parity."""
    d = _check_taylor_dim(dim)
    nz_betas = [beta for beta, c in pde_terms.items() if abs(c) > 0.0]
    if not nz_betas:
        return tuple(range(d)), 0
    parity_axes: list[int] = []
    flip_mask = 0
    for ax in range(d):
        par_set = {int(beta[ax]) & 1 for beta in nz_betas}
        if len(par_set) <= 1:
            if par_set == {1}:
                flip_mask |= 1 << len(parity_axes)
            parity_axes.append(ax)
    return tuple(parity_axes), flip_mask


def _to_scalar_coeff(val: Any) -> float | complex:
    """Convert a numeric or evaluated SymPy/Pymbolic constant into float/complex."""
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val)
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
    """Parse a constant-coefficient linear PDE into box-scaled multi-index terms."""
    if isinstance(expr, Mapping):
        return normalize_pde_terms(expr, box_extent=box_extent)
    import sympy as sp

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
        subs_map = {
            k: v
            for kp, v in (params or {}).items()
            for k in (sp.Symbol(str(kp)), kp)
        }
        raw_terms: dict[tuple[int, ...], float | complex] = {}
        for deriv_id, coeff_expr in eqs[0].items():
            mi = tuple(int(bi) for bi in deriv_id.mi)
            c_eval = (
                coeff_expr.subs(subs_map)
                if subs_map and hasattr(coeff_expr, "subs")
                else coeff_expr
            )
            raw_terms[mi] = raw_terms.get(mi, 0.0) + _to_scalar_coeff(c_eval)
        return normalize_pde_terms(
            raw_terms,
            dim=int(getattr(diff_op, "dim", len(next(iter(raw_terms))))),
            box_extent=box_extent,
        )

    sym_expr, sym_vars = expr, None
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
        for k_p, v_p in params.items():
            subs_dict[sp.Symbol(str(k_p))] = v_p
            if isinstance(k_p, sp.Basic):
                subs_dict[k_p] = v_p
        sym_expr = sym_expr.subs(subs_dict)

    if sym_vars is None:
        fbn = {str(getattr(s, "name", s)): s for s in sym_expr.free_symbols}
        if "dz" in fbn:
            sym_vars = [
                fbn.get("dx", sp.Symbol("dx")),
                fbn.get("dy", sp.Symbol("dy")),
                fbn["dz"],
            ]
        elif "dy" in fbn:
            sym_vars = [fbn.get("dx", sp.Symbol("dx")), fbn["dy"]]
        elif "dx" in fbn:
            sym_vars = [fbn["dx"]]
        else:
            raise ValueError(
                "diff_vars must be provided for symbolic PDE expressions "
                "not using canonical (dx, dy, dz) variable names"
            )

    d = _check_taylor_dim(len(sym_vars))
    poly = sp.Poly(sp.expand(sym_expr), *sym_vars)
    terms_dict = {
        tuple(int(bi) for bi in monom): _to_scalar_coeff(coeff)
        for monom, coeff in poly.terms()
    }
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
        if re != 0.0 or im != 0.0:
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
        rotated = [((b[1], b[0]), c) for b, c in pde_terms_key]
    elif axis_pair == 1:
        rotated = [((b[2], b[0], b[1]), c) for b, c in pde_terms_key]
    elif axis_pair == 2:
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
    out = [
        complex(
            0.0
            if abs(complex(v).real) < 1e-15
            else float(f"{complex(v).real:.12g}"),
            0.0
            if abs(complex(v).imag) < 1e-15
            else float(f"{complex(v).imag:.12g}"),
        )
        for v in shift_vec
    ]
    return tuple(out) if any(c != 0.0j for c in out) else None
