# SPDX-License-Identifier: MIT
"""Symbolic constant-coefficient differential operator algebra and lifted kernels."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# 1. Symbolic Constant-Coefficient Differential Operator Algebra
# ---------------------------------------------------------------------------


def _canonicalize_diff_terms(
    dim: int,
    terms: Sequence[tuple[tuple[int, ...], float]],
) -> tuple[tuple[tuple[int, ...], float], ...]:
    """Merge duplicate multi-indices, validate dimension, and drop zeros."""
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"SymbolicDiffOp supports dim in (2, 3), got dim={dim!r}")
    acc: dict[tuple[int, ...], float] = {}
    for alpha, coeff in terms:
        if len(alpha) != d:
            raise ValueError(
                f"multi-index {alpha!r} length does not match dim={d}"
            )
        if any(int(a) < 0 for a in alpha):
            raise ValueError(f"multi-index exponents must be >= 0, got {alpha!r}")
        key = tuple(int(a) for a in alpha)
        acc[key] = acc.get(key, 0.0) + float(coeff)
    return tuple(
        sorted(
            ((k, v) for k, v in acc.items() if v != 0.0),
            key=lambda kv: (sum(kv[0]), kv[0]),
        )
    )


@dataclass(frozen=True)
class SymbolicDiffOp:
    """Immutable constant-coefficient differential operator
    :math:`D(\\nabla) = \\sum_{\\boldsymbol{\\alpha}} c_{\\boldsymbol{\\alpha}}
    \\partial^{\\boldsymbol{\\alpha}}` in 2D or 3D.
    """

    dim: int
    terms: tuple[tuple[tuple[int, ...], float], ...]

    def __post_init__(self) -> None:
        """Canonicalize dimension and multi-index terms."""
        canon = _canonicalize_diff_terms(self.dim, self.terms)
        object.__setattr__(self, "dim", int(self.dim))
        object.__setattr__(self, "terms", canon)

    @property
    def order(self) -> int:
        """Maximum derivative order :math:`\\max |\\boldsymbol{\\alpha}|`."""
        return max((sum(a) for a, _ in self.terms), default=0)

    @property
    def min_order(self) -> int:
        """Minimum derivative order :math:`\\min |\\boldsymbol{\\alpha}|`."""
        return min((sum(a) for a, _ in self.terms), default=0)

    @property
    def is_zero(self) -> bool:
        """Return ``True`` when the operator has no nonzero terms."""
        return len(self.terms) == 0

    def __add__(self, other: SymbolicDiffOp) -> SymbolicDiffOp:
        """Sum two differential operators of matching dimension."""
        if self.dim != other.dim:
            raise ValueError(
                f"cannot add dim={self.dim} and dim={other.dim} operators"
            )
        return SymbolicDiffOp(self.dim, (*self.terms, *other.terms))

    def __sub__(self, other: SymbolicDiffOp) -> SymbolicDiffOp:
        """Subtract two differential operators of matching dimension."""
        return self + ((-1.0) * other)

    def __neg__(self) -> SymbolicDiffOp:
        """Negate all term coefficients."""
        return (-1.0) * self

    def __mul__(self, scalar: float) -> SymbolicDiffOp:
        """Scale operator coefficients by *scalar*."""
        sc = float(scalar)
        return SymbolicDiffOp(
            self.dim, tuple((a, sc * c) for a, c in self.terms)
        )

    def __rmul__(self, scalar: float) -> SymbolicDiffOp:
        """Left-multiply operator coefficients by *scalar*."""
        return self.__mul__(scalar)

    def __matmul__(self, other: SymbolicDiffOp) -> SymbolicDiffOp:
        """Compose two constant-coefficient differential operators."""
        if self.dim != other.dim:
            raise ValueError(
                f"cannot compose dim={self.dim} and dim={other.dim} operators"
            )
        out: list[tuple[tuple[int, ...], float]] = []
        for a1, c1 in self.terms:
            for a2, c2 in other.terms:
                out.append(
                    (
                        tuple(x + y for x, y in zip(a1, a2, strict=True)),
                        c1 * c2,
                    )
                )
        return SymbolicDiffOp(self.dim, tuple(out))

    def diff(self, axis: int, order: int = 1) -> SymbolicDiffOp:
        """Compose with :math:`\\partial_{\\text{axis}}^{\\text{order}}`."""
        return diff_op_partial(self.dim, axis, order) @ self

    def apply_to_sympy_expr(self, expr: Any, coords: Sequence[Any]) -> Any:
        """Apply :math:`D(\\nabla)` symbolically to a SymPy expression."""
        import sympy as sp

        if self.is_zero:
            return sp.Integer(0)
        total: Any = sp.Integer(0)
        for alpha, coeff in self.terms:
            cur = expr
            for ax, deg in enumerate(alpha):
                if deg > 0:
                    cur = sp.diff(cur, coords[ax], deg)
            total = total + float(coeff) * cur
        return total


def diff_op_identity(dim: int) -> SymbolicDiffOp:
    """Return the identity differential operator :math:`I` in *dim* dimensions."""
    return SymbolicDiffOp(int(dim), (((0,) * int(dim), 1.0),))


def diff_op_partial(dim: int, axis: int, order: int = 1) -> SymbolicDiffOp:
    """Return :math:`\\partial_{\\text{axis}}^{\\text{order}}` in *dim*."""
    d = int(dim)
    ax = int(axis)
    if not (0 <= ax < d):
        raise ValueError(f"axis={ax} out of range for dim={d}")
    deg = int(order)
    if deg < 0:
        raise ValueError(f"order must be >= 0, got {order!r}")
    alpha = tuple(deg if i == ax else 0 for i in range(d))
    return SymbolicDiffOp(d, ((alpha, 1.0),))


def diff_op_gradient(dim: int) -> tuple[SymbolicDiffOp, ...]:
    """Return the gradient operator tuple :math:`(\\partial_0, \\dots,
    \\partial_{d-1})`."""
    d = int(dim)
    return tuple(diff_op_partial(d, ax, 1) for ax in range(d))


def diff_op_hessian(dim: int) -> tuple[tuple[SymbolicDiffOp, ...], ...]:
    """Return the :math:`d \\times d` Hessian operator matrix
    :math:`(\\partial_i \\partial_j)`."""
    d = int(dim)
    return tuple(
        tuple(diff_op_partial(d, i, 1) @ diff_op_partial(d, j, 1) for j in range(d))
        for i in range(d)
    )


def diff_op_laplacian(dim: int) -> SymbolicDiffOp:
    """Return the Laplacian operator :math:`\\Delta = \\sum_a \\partial_a^2`."""
    d = int(dim)
    return SymbolicDiffOp(
        d,
        tuple(
            (tuple(2 if j == i else 0 for j in range(d)), 1.0) for i in range(d)
        ),
    )


def diff_op_stokeslet_biharmonic(
    dim: int, icomp: int, jcomp: int
) -> SymbolicDiffOp:
    """Return the biharmonic Stokeslet differential operator
    :math:`\\delta_{ij}\\Delta - \\partial_i\\partial_j`."""
    d = int(dim)
    ic, jc = int(icomp), int(jcomp)
    d_ij = diff_op_partial(d, ic, 1) @ diff_op_partial(d, jc, 1)
    if ic == jc:
        return diff_op_laplacian(d) - d_ij
    return -d_ij


def diff_op_kelvin_biharmonic(
    dim: int, icomp: int, jcomp: int, *, nu: float = 0.25
) -> SymbolicDiffOp:
    """Return the biharmonic Kelvin / Navier elasticity differential operator
    :math:`\\delta_{ij}\\Delta - \\frac{1}{2(1-\\nu)}\\partial_i\\partial_j`."""
    d = int(dim)
    ic, jc = int(icomp), int(jcomp)
    c_d2 = 1.0 / (2.0 * (1.0 - float(nu)))
    d_ij = diff_op_partial(d, ic, 1) @ diff_op_partial(d, jc, 1)
    if ic == jc:
        return diff_op_laplacian(d) - c_d2 * d_ij
    return (-c_d2) * d_ij


def diff_op_stresslet_biharmonic(
    dim: int, icomp: int, jcomp: int, kcomp: int
) -> SymbolicDiffOp:
    """Return the 3rd-order biharmonic Stresslet operator
    :math:`\\partial_i\\partial_j\\partial_k - \\tfrac{1}{2}(\\delta_{ij}
    \\partial_k + \\delta_{ik}\\partial_j + \\delta_{jk}\\partial_i)\\Delta`."""
    d = int(dim)
    ic, jc, kc = int(icomp), int(jcomp), int(kcomp)
    di = diff_op_partial(d, ic, 1)
    dj = diff_op_partial(d, jc, 1)
    dk = diff_op_partial(d, kc, 1)
    lap = diff_op_laplacian(d)
    op = di @ dj @ dk
    if ic == jc:
        op = op - 0.5 * (dk @ lap)
    if ic == kc:
        op = op - 0.5 * (dj @ lap)
    if jc == kc:
        op = op - 0.5 * (di @ lap)
    return op


# ---------------------------------------------------------------------------
# 2. Optional User-Facing Lifted Kernel Wrapper for Arbitrary D(nabla) G
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiftedKernel:
    """Hashable kernel descriptor applying an arbitrary :class:`SymbolicDiffOp`
    to a scalar base kernel (2D/3D Laplace, 2D/3D Yukawa, or 3D Biharmonic).
    """

    base_kernel: Any
    diff_op: SymbolicDiffOp
    scale: float = 1.0
    name: str = ""

    @property
    def dim(self) -> int:
        """Spatial dimension matching *base_kernel* and *diff_op*."""
        return int(self.diff_op.dim)

    @property
    def is_complex_valued(self) -> bool:
        """Whether the wrapped base kernel is complex-valued."""
        return bool(getattr(self.base_kernel, "is_complex_valued", False))

    def get_base_kernel(self) -> Any:
        """Return the underlying scalar base kernel."""
        return self.base_kernel

    def get_expression(self, dist_vec: Any) -> Any:
        """Return the base kernel symbolic expression."""
        return self.base_kernel.get_expression(dist_vec)

    def get_global_scaling_const(self) -> Any:
        """Return the combined scaling constant."""
        return float(self.scale) * self.base_kernel.get_global_scaling_const()

    def postprocess_at_target(self, expr: Any, dist_vec: Any) -> Any:
        """Apply :attr:`diff_op` symbolically to *expr*."""
        inner = self.base_kernel.postprocess_at_target(expr, dist_vec)
        return self.diff_op.apply_to_sympy_expr(inner, dist_vec)
