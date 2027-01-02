# SPDX-License-Identifier: MIT
"""1D orthonormal Legendre operators, basis spec, and PDE term algebra."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import make_dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy.special import spherical_in

from volumential.fmm.taylor_m2l import basis as _tb


@lru_cache(maxsize=128)
def legendre_diff_matrix_1d(order: int) -> np.ndarray:
    """Return exact upper-triangular 1D differentiation matrix on ``[-1/2, 1/2]``."""
    p = int(order)
    dm = np.zeros((p + 1, p + 1))
    for n in range(1, p + 1):
        sn = math.sqrt(2.0 * n + 1.0)
        for k in range(n - 1, -1, -2):
            dm[k, n] = 2.0 * sn * math.sqrt(2.0 * k + 1.0)
    _tb._freeze(dm)
    return dm

@lru_cache(maxsize=256)
def legendre_diff_power_1d(order: int, deriv: int) -> np.ndarray:
    """Return exact 1D differentiation matrix power :math:`D_1^{\\text{deriv}}`."""
    p, k = int(order), int(deriv)
    if k < 0:
        raise ValueError(f"deriv must be >= 0, got {deriv!r}")
    if k == 1:
        return legendre_diff_matrix_1d(p)
    out = (
        np.eye(p + 1) if k == 0 else (
            np.zeros((p + 1, p + 1)) if k > p else np.ascontiguousarray(
                legendre_diff_matrix_1d(p) @ legendre_diff_power_1d(p, k - 1)
            )
        )
    )
    _tb._freeze(out)
    return out

@lru_cache(maxsize=128)
def legendre_coord_matrix_1d(order: int) -> np.ndarray:
    """Return exact symmetric tridiagonal multiplication-by-:math:`u` matrix."""
    p = int(order)
    xm = np.zeros((p + 1, p + 1))
    if p > 0:
        n, idx = np.arange(p, dtype=float), np.arange(p)
        xm[idx + 1, idx] = xm[idx, idx + 1] = (
            (n + 1.0) / (2.0 * np.sqrt((2.0 * n + 1.0) * (2.0 * n + 3.0)))
        )
    _tb._freeze(xm)
    return xm

@lru_cache(maxsize=256)
def legendre_shift_matrix_1d(
    order_child: int, order_parent: int, half_sign: float = 1.0
) -> np.ndarray:
    """Return exact 1D child-to-parent shift matrix ``(pc + 1, pp + 1)``."""
    pc, pp = int(order_child), int(order_parent)
    sgn = 1.0 if float(half_sign) >= 0.0 else -1.0
    t, w = leggauss(max(pc, pp) + 2)
    vc = legvander(t, pc) * np.sqrt(2.0 * np.arange(pc + 1) + 1.0)[None]
    vp = legvander(0.5 * t + 0.5 * sgn, pp) * np.sqrt(
        2.0 * np.arange(pp + 1) + 1.0
    )[None]
    s1 = np.triu(np.ascontiguousarray((vc.T * (0.5 * w)[None]) @ vp))
    _tb._freeze(s1)
    return s1

def legendre_exp_moments_1d(
    order: int, rate_s: float, *, with_weighted: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute exact 1D Legendre--exponential moments on ``[-1/2, 1/2]``."""
    p, s = int(order), float(rate_s)
    nv = np.arange(p + 1, dtype=np.int32)
    s2 = np.sqrt(2.0 * nv.astype(float) + 1.0)
    if abs(hs := 0.5 * s) < 1e-14:
        e0 = np.zeros(p + 1)
        e0[0] = 1.0
        return e0, (np.zeros(p + 1) if with_weighted else None)
    ig = (
        np.asarray(spherical_in(nv, hs), float) if s >= 0.0
        else np.where((nv & 1) == 0, 1.0, -1.0)
        * np.asarray(spherical_in(nv, -hs), float)
    )
    e0 = s2 * ig
    if not np.all(np.isfinite(e0)):
        t, w = leggauss(max(p + 16, math.ceil(abs(s)) + 16))
        e0 = (0.5 * w * np.exp(0.5 * s * t)) @ (legvander(t, p) * s2[None])
    e0 = np.ascontiguousarray(e0, float)
    if not with_weighted:
        return e0, None
    e0x, _ = legendre_exp_moments_1d(p + 1, s, with_weighted=False)
    return e0, np.ascontiguousarray(
        (-s) * (legendre_coord_matrix_1d(p + 1)[: p + 1] @ e0x), float
    )

class LegendreBasisSpec(make_dataclass("_LegBasisBase", [
    ("order", int), ("pde_order", int), ("sigma_b", float),
    ("shift_vec", Any), ("full_ids", tuple[tuple[int, ...], ...]),
    ("full_idx", dict[tuple[int, ...], int]), ("q_mat", np.ndarray),
    ("parities", np.ndarray), ("degrees", np.ndarray), ("b_norms", np.ndarray),
    ("is_complex", bool, False), ("rho", float, _tb.DEFAULT_RHO),
    ("dim", int, 3), ("basis_kind", str, "legendre"),
    ("pde_terms", Any, None), ("parity_axes", Any, None),
], frozen=True)):
    """Orthonormal PDE-conforming :math:`d`-D Legendre basis specification."""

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
        return (self.shift_vec is None if self.parity_axes is None
                else len(self.parity_axes) == self.dim)

def normalize_pde_terms(
    pde_terms: Mapping[tuple[int, ...], float | complex],
    dim: int | None = None, *, box_extent: float = 1.0,
) -> dict[tuple[int, ...], float | complex]:
    """Validate, clean, and scale a constant-coefficient PDE term mapping."""
    if not math.isfinite(be := float(box_extent)) or be <= 0.0:
        raise ValueError(f"box_extent must be finite > 0, got {box_extent!r}")
    if not isinstance(pde_terms, Mapping):
        raise TypeError(f"pde_terms must be Mapping, got {type(pde_terms).__name__}")
    di = None if dim is None else _tb._check_taylor_dim(dim)
    cl: dict[tuple[int, ...], complex] = {}
    for rb, rc in pde_terms.items():
        if not isinstance(rb, Sequence) or isinstance(rb, (str, bytes)):
            raise TypeError(f"PDE key must be ints, got {rb!r}")
        b = tuple(int(bi) for bi in rb)
        di = _tb._check_taylor_dim(len(b)) if di is None else di
        if any(bi < 0 for bi in b) or len(b) != di:
            raise ValueError(f"invalid PDE multi-index {b!r} for dim={di}")
        cv = complex(rc)
        if not (math.isfinite(cv.real) and math.isfinite(cv.imag)):
            raise ValueError(f"PDE coeff for {b!r} non-finite: {rc!r}")
        if abs(cv) > 0.0:
            cl[b] = cl.get(b, 0.0j) + cv * (be ** (-sum(b)))
    return {
        b: (float(c.real) if abs(c.imag) <= 1e-15 * max(1.0, abs(c.real)) else c)
        for b in sorted(cl) if abs(c := cl[b]) > 0.0
    }

def pde_order_from_terms(
    pde_terms: Mapping[tuple[int, ...], float | complex],
) -> int:
    """Return total PDE order :math:`\\max |\\boldsymbol{\\beta}|`."""
    return max((sum(b) for b, c in pde_terms.items() if abs(c) > 0.0), default=0)

def adjoint_pde_terms(
    pde_terms: Mapping[tuple[int, ...], float | complex],
) -> dict[tuple[int, ...], float | complex]:
    """Return formal adjoint PDE terms :math:`(-1)^{|\\beta|} c_\\beta`."""
    return {
        b: (-1.0 if (sum(b) & 1) else 1.0) * c
        for b, c in pde_terms.items() if abs(c) > 0.0
    }

def is_self_adjoint_pde(
    pde_terms: Mapping[tuple[int, ...], float | complex],
) -> bool:
    """Return whether :math:`\\ker(\\mathcal{L}^*) = \\ker(\\mathcal{L})`."""
    return len({sum(b) & 1 for b, c in pde_terms.items() if abs(c) > 0.0}) <= 1

def detect_pde_parity_axes(
    pde_terms: Mapping[tuple[int, ...], float | complex], dim: int
) -> tuple[tuple[int, ...], int]:
    """Detect axes along which :math:`\\mathcal{L}(\\partial)` preserves parity."""
    d = _tb._check_taylor_dim(dim)
    if not (nz := [b for b, c in pde_terms.items() if abs(c) > 0.0]):
        return tuple(range(d)), 0
    axes, fm = [], 0
    for ax in range(d):
        if len(ps := {int(b[ax]) & 1 for b in nz}) <= 1:
            fm |= (1 << len(axes)) if ps == {1} else 0
            axes.append(ax)
    return tuple(axes), fm

def _to_scalar_coeff(val: Any) -> float | complex:
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(val)
    try:
        c = complex(val)
    except TypeError as exc:
        raise ValueError(f"Unresolved PDE coeff {val!r}; pass params.") from exc
    return float(c.real) if abs(c.imag) == 0.0 else c

def parse_symbolic_pde(
    expr: Any, diff_vars: Sequence[Any] | None = None, *,
    box_extent: float = 1.0, params: Mapping[Any, float | complex] | None = None,
) -> dict[tuple[int, ...], float | complex]:
    """Parse a constant-coefficient PDE into box-scaled multi-index terms."""
    if isinstance(expr, Mapping):
        return normalize_pde_terms(expr, box_extent=box_extent)
    import sympy as sp

    subs = {
        k: v for kp, v in (params or {}).items() for k in (sp.Symbol(str(kp)), kp)
    }
    op = expr.get_pde_as_diff_op() if hasattr(expr, "get_pde_as_diff_op") else expr
    if hasattr(op, "eqs"):
        if len(op.eqs) != 1:
            raise ValueError(f"parse_symbolic_pde expects 1 eq, got {len(op.eqs)}")
        raw: dict[tuple[int, ...], float | complex] = {}
        for d_id, ce in op.eqs[0].items():
            mi = tuple(int(bi) for bi in d_id.mi)
            cv = ce.subs(subs) if subs and hasattr(ce, "subs") else ce
            raw[mi] = raw.get(mi, 0.0) + _to_scalar_coeff(cv)
        dim_op = int(getattr(op, "dim", len(next(iter(raw)))))
        return normalize_pde_terms(raw, dim=dim_op, box_extent=box_extent)
    mp: Any = None
    if not isinstance(se := expr, sp.Basic):
        try:
            from pymbolic.interop.sympy import PymbolicToSympyMapper

            mp = PymbolicToSympyMapper()
            se = mp(expr)
        except Exception as exc:
            raise TypeError(f"Unsupported PDE {type(expr).__name__}") from exc
    sv = None if diff_vars is None else [
        sp.Symbol(v) if isinstance(v, str)
        else (v if isinstance(v, sp.Basic) or mp is None else mp(v))
        for v in diff_vars
    ]
    if subs:
        se = se.subs({k: v for k, v in subs.items() if isinstance(k, sp.Basic)})
    if sv is None:
        fbn = {str(getattr(s, "name", s)): s for s in se.free_symbols}
        ns = next(
            (t for k, t in (("dz", ("dx", "dy", "dz")), ("dy", ("dx", "dy")),
                            ("dx", ("dx",))) if k in fbn), (),
        )
        if not ns:
            raise ValueError("diff_vars required unless using (dx, dy, dz)")
        sv = [fbn.get(n, sp.Symbol(n)) for n in ns]
    terms = {
        tuple(int(bi) for bi in m): _to_scalar_coeff(c)
        for m, c in sp.Poly(sp.expand(se), *sv).terms()
    }
    return normalize_pde_terms(
        terms, dim=_tb._check_taylor_dim(len(sv)), box_extent=box_extent
    )

def _quantize_pde_terms(
    pde_terms: Mapping[tuple[int, ...], float | complex], dim: int
) -> tuple[tuple[tuple[int, ...], complex], ...]:
    cl = normalize_pde_terms(pde_terms, dim=dim, box_extent=1.0)
    if not cl or (ma := max(abs(c) for c in cl.values())) <= 0.0:
        return ()
    eps = 1e-15 * ma
    return tuple(
        (b, complex(re, im)) for b in sorted(cl)
        for re, im in [(_tb._quantize(complex(cl[b]).real, eps=eps),
                        _tb._quantize(complex(cl[b]).imag, eps=eps))]
        if re != 0.0 or im != 0.0
    )

def _rotate_pde_terms(
    key: tuple[tuple[tuple[int, ...], complex], ...], axis_pair: int, dim: int
) -> tuple[tuple[tuple[int, ...], complex], ...]:
    if axis_pair == 0 or dim == 1 or not key:
        return key
    if dim == 2:
        perm: tuple[int, ...] = (1, 0)
    elif axis_pair in (1, 2):
        perm = (2, 0, 1) if axis_pair == 1 else (1, 2, 0)
    else:
        raise ValueError(f"invalid axis_pair={axis_pair} for dim={dim}")
    return tuple(sorted(
        ((tuple(b[i] for i in perm), c) for b, c in key), key=lambda x: x[0]
    ))

def _quantize_shift_vec(
    shift_vec: Sequence[float | complex] | None, dim: int
) -> tuple[complex, ...] | None:
    if shift_vec is None:
        return None
    if len(shift_vec) != dim:
        raise ValueError(f"shift_vec length {len(shift_vec)} != dim={dim}")
    out = tuple(
        complex(_tb._quantize(complex(v).real), _tb._quantize(complex(v).imag))
        for v in shift_vec
    )
    return out if any(out) else None
