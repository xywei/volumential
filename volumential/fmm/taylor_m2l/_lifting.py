# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Symbolic plane-wave differential-operator lifting for ``TaylorM2L``.

In the diagonal ``monomial_exp`` plane-wave basis, every constant-coefficient
differential operator :math:`D(\\nabla) = \\sum_{\\boldsymbol{\\alpha}}
c_{\\boldsymbol{\\alpha}} \\partial^{\\boldsymbol{\\alpha}}` acting on a
scalar Green's function (2D/3D Laplace, 2D/3D Yukawa, 3D Biharmonic, or the
2D 2-channel biharmonic Stokes/Kelvin/Stresslet representation) lifts to exact
pointwise multiplication in exponential space:

- **1-channel (2nd-order PDE)**:
  :math:`\\hat{V}_{\\mu} \\mapsto D_{\\text{cone}}(i\\mathbf{k}_{\\perp,\\mu},
  -s\\,s_{\\mu})\\, \\hat{V}_{\\mu}`.
- **2-channel (4th-order Biharmonic / Stokeslet / Kelvin / Stresslet)**:
  axial differentiation acts as the exact upper-triangular :math:`2\\times 2`
  Jordan block

  .. math::

      \\mathcal{D}_w = (-s\\lambda)
      \\begin{pmatrix} 1 & -1 \\\\ 0 & 1 \\end{pmatrix},

  yielding exact symbolic :math:`2\\times 2` upper-triangular channel lifting
  :math:`(V_0, V_1) \\mapsto (S_{00} V_0 + S_{01} V_1,\\; S_{11} V_1)` across
  all :math:`2d` cones while sharing a single scalar ``T2E``/``E2E`` basis and
  quadrature table across all vector/tensor components.
"""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Real,
    Schedule,
    dims,
    kernel,
    scratch,
)
from numpy.polynomial.legendre import leggauss

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.device import collect_events, to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    NativeCKernel,
    compile_native_c_schedule,
    zero_array_native_c,
)
from volumential._runtime.schedule import parallel_2d
from volumential.fmm.taylor_m2l.kernels import (
    launch_1d,
    launch_2d,
    taylor_biharmonic_monopole_csr_schedule,
)


# Symbolic dimensions and polymorphic floating dtypes for lifting kernels
n_boxes, n_exp, n_src_comp, n_out_comp = dims(
    "n_boxes n_exp n_src_comp n_out_comp"
)
T_val = DType("T_val", default=Real, kind="floating")
T_mat = DType("T_mat", default=Real, kind="floating")
T_out = DType("T_out", default=Real, kind="floating")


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


# ---------------------------------------------------------------------------
# 3. Plane-Wave Symbol Evaluation (1-Channel & 2-Channel Upper-Triangular)
# ---------------------------------------------------------------------------


def _global_to_local_perm(dim: int, axis_pair: int) -> tuple[int, ...]:
    """Return mapping ``global_axis -> local_axis`` for cone *axis_pair*."""
    if dim == 2:
        return (0, 1) if axis_pair == 0 else (1, 0)
    if axis_pair == 0:
        return (0, 1, 2)
    if axis_pair == 1:
        return (1, 2, 0)
    return (2, 0, 1)


def _mul_2ch(
    a: tuple[np.ndarray, np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multiply two :math:`2\\times 2` upper-triangular complex symbol arrays."""
    return (
        a[0] * b[0],
        a[0] * b[1] + a[1] * b[2],
        a[2] * b[2],
    )


def _local_deriv_1ch(
    dim: int,
    local_axis: int,
    s_cone: float,
    ku: np.ndarray,
    kv: np.ndarray,
    s_dec: np.ndarray,
) -> np.ndarray:
    """Return 1-channel plane-wave eigenvalue for local axis derivative."""
    if dim == 2:
        if local_axis == 0:
            return (1j * ku).astype(np.complex128)
        return (-s_cone * s_dec).astype(np.complex128)
    if local_axis == 0:
        return (1j * ku).astype(np.complex128)
    if local_axis == 1:
        return (1j * kv).astype(np.complex128)
    return (-s_cone * s_dec).astype(np.complex128)


def _local_deriv_2ch(
    dim: int,
    local_axis: int,
    s_cone: float,
    ku: np.ndarray,
    kv: np.ndarray,
    lam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return :math:`2\\times 2` upper-triangular Jordan symbol for local
    derivative acting on 4th-order Biharmonic ``(V0, V1)`` modes."""
    z = np.zeros_like(lam, dtype=np.complex128)
    if dim == 2:
        if local_axis == 0:
            v = (1j * ku).astype(np.complex128)
            return v, z, v
        v = (-s_cone * lam).astype(np.complex128)
        return v, -v, v
    if local_axis == 0:
        v = (1j * ku).astype(np.complex128)
        return v, z, v
    if local_axis == 1:
        v = (1j * kv).astype(np.complex128)
        return v, z, v
    v = (-s_cone * lam).astype(np.complex128)
    return v, -v, v


def _eval_diff_op_1ch_cone(
    diff_op: SymbolicDiffOp,
    cone_id: int,
    ku: np.ndarray,
    kv: np.ndarray,
    s_dec: np.ndarray,
    box_extent: float,
    ref_order: int,
) -> np.ndarray:
    """Evaluate 1-channel dimensionless symbol for *diff_op* in *cone_id*.

    Pulls out ``box_extent ** (-ref_order)`` into ``global_scale`` so the
    per-mode symbol stays :math:`O(1)` in FP32 and FP64.
    """
    d = diff_op.dim
    ax = cone_id // 2
    s_cone = 1.0 if (cone_id % 2 == 0) else -1.0
    g2l = _global_to_local_perm(d, ax)
    d_loc = tuple(
        _local_deriv_1ch(d, la, s_cone, ku, kv, s_dec) for la in range(d)
    )
    out = np.zeros_like(s_dec, dtype=np.complex128)
    inv_b = 1.0 / float(box_extent)
    for alpha, coeff in diff_op.terms:
        deg = sum(alpha)
        b_rel = inv_b ** (deg - ref_order) if deg != ref_order else 1.0
        term = np.full_like(s_dec, float(coeff) * b_rel, dtype=np.complex128)
        for g_ax, pwr in enumerate(alpha):
            if pwr > 0:
                term = term * (d_loc[g2l[g_ax]] ** pwr)
        out = out + term
    return out


def _eval_diff_op_2ch_cone(
    diff_op: SymbolicDiffOp,
    cone_id: int,
    ku: np.ndarray,
    kv: np.ndarray,
    lam: np.ndarray,
    box_extent: float,
    ref_order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 2-channel upper-triangular dimensionless symbol for *diff_op*
    in *cone_id*."""
    d = diff_op.dim
    ax = cone_id // 2
    s_cone = 1.0 if (cone_id % 2 == 0) else -1.0
    g2l = _global_to_local_perm(d, ax)
    d_loc = tuple(_local_deriv_2ch(d, la, s_cone, ku, kv, lam) for la in range(d))
    z = np.zeros_like(lam, dtype=np.complex128)
    ones = np.ones_like(lam, dtype=np.complex128)
    acc00 = z.copy()
    acc01 = z.copy()
    acc11 = z.copy()
    inv_b = 1.0 / float(box_extent)
    for alpha, coeff in diff_op.terms:
        deg = sum(alpha)
        b_rel = inv_b ** (deg - ref_order) if deg != ref_order else 1.0
        cur = (ones.copy(), z.copy(), ones.copy())
        for g_ax, pwr in enumerate(alpha):
            for _ in range(pwr):
                cur = _mul_2ch(cur, d_loc[g2l[g_ax]])
        sc = float(coeff) * b_rel
        acc00 = acc00 + sc * cur[0]
        acc01 = acc01 + sc * cur[1]
        acc11 = acc11 + sc * cur[2]
    return acc00, acc01, acc11


@dataclass(frozen=True)
class ConeLiftingSymbol:
    """Dimensionless plane-wave lifting symbol arrays for one directional cone."""

    s00_re: np.ndarray
    s00_im: np.ndarray
    s01_re: np.ndarray | None
    s01_im: np.ndarray | None
    s11_re: np.ndarray | None
    s11_im: np.ndarray | None
    monopole_const: float = 0.0

    @property
    def nbytes(self) -> int:
        """Total FP64 storage bytes of this cone symbol."""
        total = self.s00_re.nbytes + self.s00_im.nbytes
        if self.s01_re is not None and self.s01_im is not None:
            total += self.s01_re.nbytes + self.s01_im.nbytes
        if self.s11_re is not None and self.s11_im is not None:
            total += self.s11_re.nbytes + self.s11_im.nbytes
        return int(total)


@dataclass(frozen=True)
class PlaneWaveLiftingSpec:
    """Complete specification for symbolically lifting a scalar ``monomial_exp``
    operator into a vector/tensor or derivative kernel.
    """

    dim: int
    base_kind: str
    n_channels: int
    pde_order: int
    deriv_order: int
    mode_kind: str
    kappa: float = 0.0
    mu: float = 1.0
    nu: float = 0.5
    tensor_comps: tuple[int, ...] = ()
    diff_op: SymbolicDiffOp | None = None
    scale: float = 1.0
    label: str = ""

    @property
    def needs_monopole(self) -> bool:
        """Whether any cone carries a nonzero analytic monopole constant."""
        if self.mode_kind in ("stokeslet_2d", "elasticity_2d"):
            return (
                len(self.tensor_comps) == 2
                and self.tensor_comps[0] == self.tensor_comps[1]
            )
        if self.mode_kind == "diff_op_1ch" and self.dim == 2:
            return (
                self.base_kind == "laplace"
                and self.diff_op is not None
                and any(sum(a) == 0 for a, _ in self.diff_op.terms)
            )
        if self.mode_kind == "diff_op_2ch_bih" and self.dim == 3:
            return self.diff_op is not None and any(
                sum(a) == 0 for a, _ in self.diff_op.terms
            )
        return False

    @property
    def effective_tol_factor(self) -> float:
        """Quadrature tolerance tightening factor for derivative amplification."""
        if self.dim == 3 and self.base_kind == "laplace" and self.deriv_order >= 2:
            return 0.1
        if self.dim == 3 and self.base_kind == "laplace" and self.deriv_order == 1:
            return 0.5
        return 1.0

    def global_scale(self, box_extent: float) -> float:
        """Return physical prefactor at *box_extent* so cone symbols stay O(1)."""
        b = float(box_extent)
        if self.mode_kind == "stokeslet_3d":
            return float(self.scale) / (8.0 * math.pi * float(self.mu) * b)
        if self.mode_kind == "elasticity_3d":
            return float(self.scale) / (8.0 * math.pi * float(self.mu) * b)
        if self.mode_kind == "stresslet_3d":
            return -float(self.scale) / (4.0 * math.pi * b * b)
        if self.mode_kind == "stokeslet_2d":
            return -float(self.scale) / (4.0 * math.pi * float(self.mu))
        if self.mode_kind == "elasticity_2d":
            return -float(self.scale) / (
                8.0 * math.pi * (1.0 - float(self.nu)) * float(self.mu)
            )
        if self.mode_kind == "stresslet_2d":
            return float(self.scale) / (math.pi * b)
        if self.mode_kind == "diff_op_1ch":
            ref_ord = self.deriv_order
            if self.dim == 2:
                return float(self.scale) / (2.0 * math.pi * (b**ref_ord))
            return float(self.scale) / (4.0 * math.pi * (b ** (1 + ref_ord)))
        if self.mode_kind == "diff_op_2ch_bih":
            ref_ord = self.deriv_order
            # Base 3D Biharmonic is -b / (8*pi) * R; order k scales b^(1-k)
            if self.base_kind == "biharmonic_smooth":
                # Smooth quadrature omits the (-1/lam^2) factor, so flip sign:
                return float(self.scale) * (b ** (1 - ref_ord)) / (8.0 * math.pi)
            return -float(self.scale) * (b ** (1 - ref_ord)) / (8.0 * math.pi)
        raise ValueError(f"unknown mode_kind={self.mode_kind!r}")

    def eval_cone_symbol(
        self,
        rule: Any,
        cone_id: int,
        box_extent: float,
    ) -> ConeLiftingSymbol:
        """Evaluate exact dimensionless plane-wave symbol arrays for *cone_id*."""
        ax = cone_id // 2
        s_cone = 1.0 if (cone_id % 2 == 0) else -1.0
        ku = np.asarray(rule.k_u_by_axis[ax], dtype=np.float64)
        kv = np.asarray(rule.k_v_by_axis[ax], dtype=np.float64)
        lam = np.asarray(rule.lam_mode_by_axis[ax], dtype=np.float64)
        s_dec = np.asarray(rule.s_mode_by_axis[ax], dtype=np.float64)
        b = float(box_extent)

        if self.mode_kind in ("stokeslet_3d", "elasticity_3d"):
            ic, jc = self.tensor_comps
            op = (
                diff_op_stokeslet_biharmonic(3, ic, jc)
                if self.mode_kind == "stokeslet_3d"
                else diff_op_kelvin_biharmonic(3, ic, jc, nu=self.nu)
            )
            s00, s01, s11 = _eval_diff_op_2ch_cone(op, cone_id, ku, kv, lam, b, 2)
            inv_l2 = 1.0 / (lam * lam)
            return _pack_cone_sym_2ch(
                s00 * inv_l2, s01 * inv_l2, s11 * inv_l2, 0.0
            )

        if self.mode_kind == "stresslet_3d":
            ic, jc, kc = self.tensor_comps
            op = diff_op_stresslet_biharmonic(3, ic, jc, kc)
            s00, s01, s11 = _eval_diff_op_2ch_cone(op, cone_id, ku, kv, lam, b, 3)
            inv_l2 = 1.0 / (lam * lam)
            return _pack_cone_sym_2ch(
                s00 * inv_l2, s01 * inv_l2, s11 * inv_l2, 0.0
            )

        if self.mode_kind in ("stokeslet_2d", "elasticity_2d"):
            ic, jc = self.tensor_comps
            nu_eff = 0.5 if self.mode_kind == "stokeslet_2d" else float(self.nu)
            g2l = _global_to_local_perm(2, ax)
            li, lj = g2l[ic], g2l[jc]
            ones = np.ones_like(lam, dtype=np.complex128)
            c_lap = float(rule.bih_const_c) - math.log(b)
            if li == 1 and lj == 1:
                s00 = ones
                s01 = (2.0 - 4.0 * nu_eff) * ones
                s11 = ones
                m_const = (3.0 - 4.0 * nu_eff) * c_lap
            elif li == 0 and lj == 0:
                s00 = -ones
                s01 = (4.0 - 4.0 * nu_eff) * ones
                s11 = -ones
                m_const = (3.0 - 4.0 * nu_eff) * c_lap + 1.0
            else:
                f = -1j * s_cone
                s00 = f * ones
                s01 = -f * ones
                s11 = f * ones
                m_const = 0.0
            return _pack_cone_sym_2ch(s00, s01, s11, m_const)

        if self.mode_kind == "stresslet_2d":
            ic, jc, kc = self.tensor_comps
            g2l = _global_to_local_perm(2, ax)
            cnt_w = sum(1 for x in (ic, jc, kc) if g2l[x] == 1)
            # 2D Laplace quadrature weight is w_gl / lam, so multiply by lam
            sc = lam.astype(np.complex128)
            z = np.zeros_like(sc)
            if cnt_w == 3:
                return _pack_cone_sym_2ch(
                    0.5 * s_cone * sc, z, 0.5 * s_cone * sc, 0.0
                )
            if cnt_w == 2:
                return _pack_cone_sym_2ch(-0.5j * sc, 0.5j * sc, -0.5j * sc, 0.0)
            if cnt_w == 1:
                return _pack_cone_sym_2ch(
                    -0.5 * s_cone * sc, s_cone * sc, -0.5 * s_cone * sc, 0.0
                )
            return _pack_cone_sym_2ch(0.5j * sc, -1.5j * sc, 0.5j * sc, 0.0)

        if self.mode_kind == "diff_op_1ch":
            assert self.diff_op is not None
            s00 = _eval_diff_op_1ch_cone(
                self.diff_op, cone_id, ku, kv, s_dec, b, self.deriv_order
            )
            m_const = 0.0
            if self.dim == 2 and self.base_kind == "laplace":
                c0 = sum(c for a, c in self.diff_op.terms if sum(a) == 0)
                if abs(c0) > 0.0:
                    m_const = (
                        c0
                        * (b**self.deriv_order)
                        * (float(rule.bih_const_c) - math.log(b))
                    )
            return _pack_cone_sym_1ch(s00, m_const)

        if self.mode_kind == "diff_op_2ch_bih":
            assert self.diff_op is not None
            s00, s01, s11 = _eval_diff_op_2ch_cone(
                self.diff_op, cone_id, ku, kv, lam, b, self.deriv_order
            )
            if self.base_kind == "biharmonic_smooth":
                inv_l2 = 1.0 / (lam * lam)
                return _pack_cone_sym_2ch(
                    s00 * inv_l2, s01 * inv_l2, s11 * inv_l2, 0.0
                )
            c0 = sum(c for a, c in self.diff_op.terms if sum(a) == 0)
            m_const = (
                c0 * (b**self.deriv_order) * float(rule.bih_const_c)
                if abs(c0) > 0.0
                else 0.0
            )
            return _pack_cone_sym_2ch(s00, s01, s11, m_const)

        raise ValueError(f"unknown mode_kind={self.mode_kind!r}")


def _pack_cone_sym_1ch(
    s00: np.ndarray, monopole_const: float
) -> ConeLiftingSymbol:
    """Pack a 1-channel complex symbol into contiguous read-only real/imag arrays."""
    sr = np.ascontiguousarray(np.real(s00), dtype=np.float64)
    si = np.ascontiguousarray(np.imag(s00), dtype=np.float64)
    sr.setflags(write=False)
    si.setflags(write=False)
    return ConeLiftingSymbol(
        s00_re=sr,
        s00_im=si,
        s01_re=None,
        s01_im=None,
        s11_re=None,
        s11_im=None,
        monopole_const=float(monopole_const),
    )


def _pack_cone_sym_2ch(
    s00: np.ndarray,
    s01: np.ndarray,
    s11: np.ndarray,
    monopole_const: float,
) -> ConeLiftingSymbol:
    """Pack a 2-channel upper-triangular complex symbol into read-only arrays."""
    arrs = [
        np.ascontiguousarray(np.real(s00), dtype=np.float64),
        np.ascontiguousarray(np.imag(s00), dtype=np.float64),
        np.ascontiguousarray(np.real(s01), dtype=np.float64),
        np.ascontiguousarray(np.imag(s01), dtype=np.float64),
        np.ascontiguousarray(np.real(s11), dtype=np.float64),
        np.ascontiguousarray(np.imag(s11), dtype=np.float64),
    ]
    for a in arrs:
        a.setflags(write=False)
    return ConeLiftingSymbol(
        s00_re=arrs[0],
        s00_im=arrs[1],
        s01_re=arrs[2],
        s01_im=arrs[3],
        s11_re=arrs[4],
        s11_im=arrs[5],
        monopole_const=float(monopole_const),
    )


# ---------------------------------------------------------------------------
# 4. Built-In Lifting Spec Constructors & Automatic Kernel Resolution
# ---------------------------------------------------------------------------


def lifting_spec_stokeslet(
    dim: int, icomp: int, jcomp: int, *, mu: float = 1.0
) -> PlaneWaveLiftingSpec:
    """Build exact plane-wave lifting spec for 2D or 3D Stokeslet
    :math:`S_{ij}`."""
    d = int(dim)
    ic, jc = int(icomp), int(jcomp)
    if d not in (2, 3):
        raise ValueError(f"Stokeslet lifting requires dim in (2, 3), got {dim!r}")
    if not (0 <= ic < d and 0 <= jc < d):
        raise ValueError(f"component ({ic}, {jc}) out of range for dim={d}")
    return PlaneWaveLiftingSpec(
        dim=d,
        base_kind="laplace_2ch" if d == 2 else "biharmonic_smooth",
        n_channels=2,
        pde_order=4,
        deriv_order=2,
        mode_kind="stokeslet_2d" if d == 2 else "stokeslet_3d",
        mu=float(mu),
        nu=0.5,
        tensor_comps=(ic, jc),
        label=f"stokeslet_{d}d_{ic}{jc}",
    )


def lifting_spec_kelvin_elasticity(
    dim: int,
    icomp: int,
    jcomp: int,
    *,
    mu: float = 1.0,
    nu: float = 0.25,
) -> PlaneWaveLiftingSpec:
    """Build exact plane-wave lifting spec for 2D or 3D Kelvin / Navier
    elasticity :math:`K_{ij}(\\mu, \\nu)`."""
    d = int(dim)
    ic, jc = int(icomp), int(jcomp)
    if d not in (2, 3):
        raise ValueError(f"Elasticity lifting requires dim in (2, 3), got {dim!r}")
    if not (0 <= ic < d and 0 <= jc < d):
        raise ValueError(f"component ({ic}, {jc}) out of range for dim={d}")
    if abs(float(nu) - 0.5) < 1e-14:
        return lifting_spec_stokeslet(d, ic, jc, mu=mu)
    return PlaneWaveLiftingSpec(
        dim=d,
        base_kind="laplace_2ch" if d == 2 else "biharmonic_smooth",
        n_channels=2,
        pde_order=4,
        deriv_order=2,
        mode_kind="elasticity_2d" if d == 2 else "elasticity_3d",
        mu=float(mu),
        nu=float(nu),
        tensor_comps=(ic, jc),
        label=f"kelvin_{d}d_{ic}{jc}_nu{nu:g}",
    )


def lifting_spec_stresslet(
    dim: int, icomp: int, jcomp: int, kcomp: int
) -> PlaneWaveLiftingSpec:
    """Build exact plane-wave lifting spec for 2D or 3D Stresslet
    :math:`T_{ijk}`."""
    d = int(dim)
    ic, jc, kc = int(icomp), int(jcomp), int(kcomp)
    if d not in (2, 3):
        raise ValueError(f"Stresslet lifting requires dim in (2, 3), got {dim!r}")
    if not (0 <= ic < d and 0 <= jc < d and 0 <= kc < d):
        raise ValueError(f"component ({ic}, {jc}, {kc}) out of range for dim={d}")
    return PlaneWaveLiftingSpec(
        dim=d,
        base_kind="laplace_2ch" if d == 2 else "biharmonic_smooth",
        n_channels=2,
        pde_order=4,
        deriv_order=3,
        mode_kind="stresslet_2d" if d == 2 else "stresslet_3d",
        tensor_comps=(ic, jc, kc),
        label=f"stresslet_{d}d_{ic}{jc}{kc}",
    )


def lifting_spec_from_diff_op(
    diff_op: SymbolicDiffOp,
    *,
    base_kind: str = "laplace",
    kappa: float = 0.0,
    scale: float = 1.0,
    label: str = "",
) -> PlaneWaveLiftingSpec:
    """Build exact plane-wave lifting spec for arbitrary :math:`D(\\nabla) G`."""
    d = diff_op.dim
    bk = base_kind.strip().lower()
    if bk in ("laplace", "yukawa"):
        return PlaneWaveLiftingSpec(
            dim=d,
            base_kind=bk,
            n_channels=1,
            pde_order=2,
            deriv_order=diff_op.order,
            mode_kind="diff_op_1ch",
            kappa=float(kappa) if bk == "yukawa" else 0.0,
            diff_op=diff_op,
            scale=float(scale),
            label=label or f"{bk}_{d}d_diff{diff_op.order}",
        )
    if bk == "biharmonic" and d == 3:
        use_smooth = diff_op.min_order >= 2
        return PlaneWaveLiftingSpec(
            dim=3,
            base_kind="biharmonic_smooth" if use_smooth else "biharmonic",
            n_channels=2,
            pde_order=4,
            deriv_order=diff_op.order,
            mode_kind="diff_op_2ch_bih",
            diff_op=diff_op,
            scale=float(scale),
            label=label or f"biharmonic_3d_diff{diff_op.order}",
        )
    raise ValueError(
        f"unsupported lifting base_kind={base_kind!r} in dim={d}; expected "
        "'laplace', 'yukawa', or 3D 'biharmonic'"
    )


def _extract_sumpy_axis_deriv_chain(
    kernel_obj: Any,
) -> tuple[Any, SymbolicDiffOp] | None:
    """Unwrap nested ``AxisTargetDerivative`` / ``AxisSourceDerivative`` layers."""
    import sumpy.kernel as sk

    d = int(getattr(kernel_obj, "dim", 0))
    if d not in (2, 3):
        return None
    alpha = [0] * d
    sign = 1.0
    cur = kernel_obj
    n_deriv = 0
    while isinstance(cur, (sk.AxisTargetDerivative, sk.AxisSourceDerivative)):
        ax = int(cur.axis)
        alpha[ax] += 1
        if isinstance(cur, sk.AxisSourceDerivative):
            sign = -sign
        cur = cur.inner_kernel
        n_deriv += 1
    if n_deriv == 0:
        return None
    return cur, SymbolicDiffOp(d, ((tuple(alpha), sign),))


def resolve_lifting_spec(parsed: Any) -> PlaneWaveLiftingSpec | None:
    """Resolve a :class:`ParsedTaylorKernel` into a :class:`PlaneWaveLiftingSpec`
    when exact symbolic plane-wave lifting applies, else return ``None``."""
    d = int(parsed.dim)
    if d not in (2, 3):
        return None
    kind = str(parsed.kind)
    if kind == "stokeslet":
        ic, jc = parsed.tensor_comps
        return lifting_spec_stokeslet(d, ic, jc, mu=parsed.mu)
    if kind == "elasticity":
        ic, jc = parsed.tensor_comps
        return lifting_spec_kelvin_elasticity(d, ic, jc, mu=parsed.mu, nu=parsed.nu)
    if kind == "stresslet":
        ic, jc, kc = parsed.tensor_comps
        return lifting_spec_stresslet(d, ic, jc, kc)

    knl = parsed.kernel
    if isinstance(knl, LiftedKernel):
        base_name = type(knl.base_kernel).__name__.lower()
        kkw = dict(parsed.kernel_extra_kwargs)
        if "laplace" in base_name:
            return lifting_spec_from_diff_op(
                knl.diff_op, base_kind="laplace", scale=knl.scale, label=knl.name
            )
        if "yukawa" in base_name:
            lam_name = str(getattr(knl.base_kernel, "yukawa_lambda_name", "lam"))
            kap = float(kkw.get(lam_name, kkw.get("lam", parsed.param)))
            return lifting_spec_from_diff_op(
                knl.diff_op,
                base_kind="yukawa",
                kappa=kap,
                scale=knl.scale,
                label=knl.name,
            )
        if "biharmonic" in base_name and d == 3:
            return lifting_spec_from_diff_op(
                knl.diff_op,
                base_kind="biharmonic",
                scale=knl.scale,
                label=knl.name,
            )
        return None

    unwrapped = _extract_sumpy_axis_deriv_chain(knl)
    if unwrapped is None:
        return None
    base_knl, diff_op = unwrapped
    base_name = type(base_knl).__name__.lower()
    kkw = dict(parsed.kernel_extra_kwargs)
    if "laplace" in base_name:
        return lifting_spec_from_diff_op(diff_op, base_kind="laplace")
    if "yukawa" in base_name:
        lam_name = str(getattr(base_knl, "yukawa_lambda_name", "lam"))
        kap = float(kkw.get(lam_name, kkw.get("lam", parsed.param)))
        if kap > 0.0:
            return lifting_spec_from_diff_op(
                diff_op, base_kind="yukawa", kappa=kap
            )
    if "biharmonic" in base_name and d == 3:
        return lifting_spec_from_diff_op(diff_op, base_kind="biharmonic")
    return None


# ---------------------------------------------------------------------------
# 5. Smooth Zero-Pole 3D Radial Quadrature for Lifted 4th-Order Operators
# ---------------------------------------------------------------------------


def build_biharmonic_smooth_radial_nodes(
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Construct compact 1-panel Gauss--Legendre radial nodes and decay-aware
    azimuthal ring counts for zero-pole lifted 3D 4th-order operators
    (Stokeslet, Kelvin Elasticity, Stresslet, and order :math:`\\ge 2`
    derivatives of :math:`r`).

    Because every symbol entry cancels the :math:`1/\\lambda^2` pole at
    :math:`\\lambda = 0`, the radial integrand is entire on :math:`[0, \\infty)`,
    achieving spectral Gauss--Legendre convergence with zero monopole
    cancellation even in FP32.
    """
    tol_f = max(float(tol), 1e-13)
    n_digits = max(2, math.ceil(-math.log10(tol_f)))
    # Ensure tail L * exp(-L * 1.0) < tol / 50 (covers Stresslet O(lam) too)
    l_max = max(
        11.0,
        -math.log(tol_f) + 1.2 * math.log(max(2.0, -math.log(tol_f))) + 2.0,
    )
    n_gl = max(14, math.ceil(1.05 * l_max + 1.6 * n_digits) + 2)
    t_gl, w_gl = leggauss(n_gl)
    lam = np.ascontiguousarray(0.5 * l_max * (t_gl + 1.0), dtype=np.float64)
    w_rad = np.ascontiguousarray(0.5 * l_max * w_gl, dtype=np.float64)
    s_dec = lam.copy()

    # Pure-algebraic decay-aware azimuthal ring counts (zero special functions):
    # At ring lam_k, exp(-lam_k * 1.0) already attenuates aliasing, while
    # angular derivative harmonics shift Bessel index by at most 3.
    log10_e = math.log10(math.e)
    counts: list[np.ndarray] = []
    for rho_max in (math.sqrt(32.0), math.sqrt(20.0), math.sqrt(8.0)):
        eff_digits = np.maximum(
            0.5, float(n_digits) - lam * log10_e + 3.4
        )
        h = np.maximum(
            2,
            np.ceil(0.69 * lam * rho_max + 3.5 + 0.45 * eff_digits).astype(
                np.int32
            ),
        )
        counts.append(h)
    return lam, s_dec, w_rad, tuple(counts)


# ---------------------------------------------------------------------------
# 6. Formally Verified Real-Polymorphic Loopty Lifting Kernels & Schedules
# ---------------------------------------------------------------------------


@kernel
def taylor_exp_lift_1ch_kernel(
    v_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    sym_re: Arr[Fin[n_exp], T_mat],
    sym_im: Arr[Fin[n_exp], T_mat],
    out_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    out_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply 1-channel complex plane-wave lifting symbol per exponential mode."""
    for b in out_re.dom:
        for mu in out_re.dom[b]:
            vr = v_re[b, mu]
            vi = v_im[b, mu]
            sr = sym_re[mu]
            si = sym_im[mu]
            rr = sr * vr - si * vi
            ri = sr * vi + si * vr
            if accumulate:
                out_re[b, mu] += rr
                out_im[b, mu] += ri
            else:
                out_re[b, mu] = rr
                out_im[b, mu] = ri


@kernel
def taylor_exp_lift_2ch_kernel(
    v0_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v0_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v1_re: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    v1_im: Arr[Fin[n_boxes], Fin[n_exp], T_val],
    s00_re: Arr[Fin[n_exp], T_mat],
    s00_im: Arr[Fin[n_exp], T_mat],
    s01_re: Arr[Fin[n_exp], T_mat],
    s01_im: Arr[Fin[n_exp], T_mat],
    s11_re: Arr[Fin[n_exp], T_mat],
    s11_im: Arr[Fin[n_exp], T_mat],
    o0_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    o0_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    o1_re: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    o1_im: Arr[Fin[n_boxes], Fin[n_exp], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Apply 2-channel upper-triangular complex Biharmonic lifting symbol."""
    for b in o0_re.dom:
        for mu in o0_re.dom[b]:
            a0r = v0_re[b, mu]
            a0i = v0_im[b, mu]
            a1r = v1_re[b, mu]
            a1i = v1_im[b, mu]
            m00r = s00_re[mu]
            m00i = s00_im[mu]
            m01r = s01_re[mu]
            m01i = s01_im[mu]
            m11r = s11_re[mu]
            m11i = s11_im[mu]
            r0r = (m00r * a0r - m00i * a0i) + (m01r * a1r - m01i * a1i)
            r0i = (m00r * a0i + m00i * a0r) + (m01r * a1i + m01i * a1r)
            r1r = m11r * a1r - m11i * a1i
            r1i = m11r * a1i + m11i * a1r
            if accumulate:
                o0_re[b, mu] += r0r
                o0_im[b, mu] += r0i
                o1_re[b, mu] += r1r
                o1_im[b, mu] += r1i
            else:
                o0_re[b, mu] = r0r
                o0_im[b, mu] = r0i
                o1_re[b, mu] = r1r
                o1_im[b, mu] = r1i


@kernel
def taylor_exp_lift_1ch_vec_kernel(
    v_re: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    v_im: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    sym_re: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    sym_im: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    out_re: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
    out_im: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
):
    """Contract multi-component 1-channel plane waves across shared E2E modes."""
    for i in out_re.dom:
        for b in out_re.dom[i]:
            for mu in out_re.dom[i, b]:
                acc = scratch(Fin[2], dtype=T_out)
                acc[0] = 0.0
                acc[1] = 0.0
                for j in v_re.dom:
                    vr = v_re[j, b, mu]
                    vi = v_im[j, b, mu]
                    sr = sym_re[i, j, mu]
                    si = sym_im[i, j, mu]
                    acc[0] += sr * vr - si * vi
                    acc[1] += sr * vi + si * vr
                out_re[i, b, mu] = acc[0]
                out_im[i, b, mu] = acc[1]


@kernel
def taylor_exp_lift_2ch_vec_kernel(
    v0_re: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    v0_im: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    v1_re: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    v1_im: Arr[Fin[n_src_comp], Fin[n_boxes], Fin[n_exp], T_val],
    s00_re: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s00_im: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s01_re: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s01_im: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s11_re: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    s11_im: Arr[Fin[n_out_comp], Fin[n_src_comp], Fin[n_exp], T_mat],
    o0_re: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
    o0_im: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
    o1_re: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
    o1_im: Arr[Fin[n_out_comp], Fin[n_boxes], Fin[n_exp], T_out],
):
    """Contract multi-component 2-channel Biharmonic plane waves across shared
    E2E modes."""
    for i in o0_re.dom:
        for b in o0_re.dom[i]:
            for mu in o0_re.dom[i, b]:
                acc = scratch(Fin[4], dtype=T_out)
                acc[0] = 0.0
                acc[1] = 0.0
                acc[2] = 0.0
                acc[3] = 0.0
                for j in v0_re.dom:
                    a0r = v0_re[j, b, mu]
                    a0i = v0_im[j, b, mu]
                    a1r = v1_re[j, b, mu]
                    a1i = v1_im[j, b, mu]
                    m00r = s00_re[i, j, mu]
                    m00i = s00_im[i, j, mu]
                    m01r = s01_re[i, j, mu]
                    m01i = s01_im[i, j, mu]
                    m11r = s11_re[i, j, mu]
                    m11i = s11_im[i, j, mu]
                    acc[0] += (m00r * a0r - m00i * a0i) + (
                        m01r * a1r - m01i * a1i
                    )
                    acc[1] += (m00r * a0i + m00i * a0r) + (
                        m01r * a1i + m01i * a1r
                    )
                    acc[2] += m11r * a1r - m11i * a1i
                    acc[3] += m11r * a1i + m11i * a1r
                o0_re[i, b, mu] = acc[0]
                o0_im[i, b, mu] = acc[1]
                o1_re[i, b, mu] = acc[2]
                o1_im[i, b, mu] = acc[3]


@lru_cache(maxsize=64)
def taylor_exp_lift_1ch_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_exp_lift_1ch_kernel``."""
    sched = parallel_2d(
        taylor_exp_lift_1ch_kernel,
        taylor_exp_lift_1ch_kernel.loops.b,
        taylor_exp_lift_1ch_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def taylor_exp_lift_2ch_schedule(
    transform_kind: str = "auto",
    wg_size: int = 1,
    outer_wg_size: int = 1,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_exp_lift_2ch_kernel``."""
    sched = parallel_2d(
        taylor_exp_lift_2ch_kernel,
        taylor_exp_lift_2ch_kernel.loops.b,
        taylor_exp_lift_2ch_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )
    return sched.specialize(accumulate=bool(accumulate))


@lru_cache(maxsize=64)
def _lift_1ch_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1) -> Schedule:
    """Cached ``accumulate=True`` OpenCL schedule for 1-channel lifting."""
    return taylor_exp_lift_1ch_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def _lift_2ch_acc_sched(tk: str = "auto", wg: int = 1, owg: int = 1) -> Schedule:
    """Cached ``accumulate=True`` OpenCL schedule for 2-channel lifting."""
    return taylor_exp_lift_2ch_schedule(tk, wg, owg, accumulate=True)


@lru_cache(maxsize=64)
def taylor_exp_lift_1ch_vec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_exp_lift_1ch_vec_kernel``."""
    return parallel_2d(
        taylor_exp_lift_1ch_vec_kernel,
        taylor_exp_lift_1ch_vec_kernel.loops.b,
        taylor_exp_lift_1ch_vec_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_exp_lift_1ch_vec_kernel.loops.i
            if transform_kind == "gpu"
            else None
        ),
    )


@lru_cache(maxsize=64)
def taylor_exp_lift_2ch_vec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``taylor_exp_lift_2ch_vec_kernel``."""
    return parallel_2d(
        taylor_exp_lift_2ch_vec_kernel,
        taylor_exp_lift_2ch_vec_kernel.loops.b,
        taylor_exp_lift_2ch_vec_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
        extra_group_loop=(
            taylor_exp_lift_2ch_vec_kernel.loops.i
            if transform_kind == "gpu"
            else None
        ),
    )


def _build_lift_1ch_c_sched(dt: np.dtype[Any]) -> Schedule:
    """Build checked Native-C AVX/SIMD schedule for 1-channel lifting."""
    k = taylor_exp_lift_1ch_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=False
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.mu).with_host_isa()


def _build_lift_2ch_c_sched(dt: np.dtype[Any]) -> Schedule:
    """Build checked Native-C AVX/SIMD schedule for 2-channel lifting."""
    k = taylor_exp_lift_2ch_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt, accumulate=False
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.mu).with_host_isa()


def _build_lift_1ch_vec_c_sched(dt: np.dtype[Any]) -> Schedule:
    """Build checked Native-C AVX/SIMD schedule for vector 1-channel lifting."""
    k = taylor_exp_lift_1ch_vec_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .interchange(k.b, k.i)
        .parallel(k.b)
        .simd(k.mu)
        .with_host_isa()
    )


def _build_lift_2ch_vec_c_sched(dt: np.dtype[Any]) -> Schedule:
    """Build checked Native-C AVX/SIMD schedule for vector 2-channel lifting."""
    k = taylor_exp_lift_2ch_vec_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .interchange(k.b, k.i)
        .parallel(k.b)
        .simd(k.mu)
        .with_host_isa()
    )


@lru_cache(maxsize=8)
def _lift_1ch_c_knl(dt_str: str) -> NativeCKernel:
    """Return cached compiled Native-C 1-channel lifting kernel."""
    return compile_native_c_schedule(_build_lift_1ch_c_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _lift_2ch_c_knl(dt_str: str) -> NativeCKernel:
    """Return cached compiled Native-C 2-channel lifting kernel."""
    return compile_native_c_schedule(_build_lift_2ch_c_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _lift_1ch_vec_c_knl(dt_str: str) -> NativeCKernel:
    """Return cached compiled Native-C vector 1-channel lifting kernel."""
    return compile_native_c_schedule(
        _build_lift_1ch_vec_c_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _lift_2ch_vec_c_knl(dt_str: str) -> NativeCKernel:
    """Return cached compiled Native-C vector 2-channel lifting kernel."""
    return compile_native_c_schedule(
        _build_lift_2ch_vec_c_sched(np.dtype(dt_str))
    )


def all_lifting_native_c_schedules(
    dtype: Any = np.float64,
) -> tuple[Schedule, ...]:
    """Return all checked Native-C lifting schedules for formal verification."""
    dt = np.dtype(dtype)
    return (
        _build_lift_1ch_c_sched(dt),
        _build_lift_2ch_c_sched(dt),
        _build_lift_1ch_vec_c_sched(dt),
        _build_lift_2ch_vec_c_sched(dt),
    )


def clear_lifting_native_c_cache() -> None:
    """Release cached compiled Native-C lifting kernels."""
    _lift_1ch_c_knl.cache_clear()
    _lift_2ch_c_knl.cache_clear()
    _lift_1ch_vec_c_knl.cache_clear()
    _lift_2ch_vec_c_knl.cache_clear()


# ---------------------------------------------------------------------------
# 7. Device & Host Lifting Operator Bundles + Thin Dispatch Hooks
# ---------------------------------------------------------------------------


@dataclass
class MonomialLiftingDeviceOps:
    """Device- and host-resident per-cone symbolic lifting tables for one level."""

    spec: PlaneWaveLiftingSpec
    work_dtype: np.dtype[Any]
    global_scale: float
    cone_symbols: tuple[ConeLiftingSymbol, ...]
    monopole_const_by_cone: tuple[float, ...]
    # Device arrays indexed by cone_id in 0..2d-1
    s00_re_dev: tuple[cla.Array, ...]
    s00_im_dev: tuple[cla.Array, ...]
    s01_re_dev: tuple[cla.Array | None, ...]
    s01_im_dev: tuple[cla.Array | None, ...]
    s11_re_dev: tuple[cla.Array | None, ...]
    s11_im_dev: tuple[cla.Array | None, ...]
    # Contiguous host arrays in work_dtype for Native-C dispatch
    s00_re_host: tuple[np.ndarray, ...]
    s00_im_host: tuple[np.ndarray, ...]
    s01_re_host: tuple[np.ndarray | None, ...]
    s01_im_host: tuple[np.ndarray | None, ...]
    s11_re_host: tuple[np.ndarray | None, ...]
    s11_im_host: tuple[np.ndarray | None, ...]

    @property
    def table_bytes_f64(self) -> int:
        """Total FP64 bytes of all cone lifting symbol arrays."""
        return int(sum(cs.nbytes for cs in self.cone_symbols))


def upload_monomial_lifting_ops(
    queue: cl.CommandQueue,
    spec: PlaneWaveLiftingSpec,
    rule: Any,
    box_extent: float,
    work_dtype: np.dtype[Any],
) -> MonomialLiftingDeviceOps:
    """Evaluate and upload per-cone lifting symbols for *spec* on *queue*."""
    dt = np.dtype(work_dtype)
    n_cones = 2 * spec.dim
    cone_syms: list[ConeLiftingSymbol] = []
    mono_consts: list[float] = []
    s00_r_d: list[cla.Array] = []
    s00_i_d: list[cla.Array] = []
    s01_r_d: list[cla.Array | None] = []
    s01_i_d: list[cla.Array | None] = []
    s11_r_d: list[cla.Array | None] = []
    s11_i_d: list[cla.Array | None] = []
    s00_r_h: list[np.ndarray] = []
    s00_i_h: list[np.ndarray] = []
    s01_r_h: list[np.ndarray | None] = []
    s01_i_h: list[np.ndarray | None] = []
    s11_r_h: list[np.ndarray | None] = []
    s11_i_h: list[np.ndarray | None] = []

    for c_id in range(n_cones):
        cs = spec.eval_cone_symbol(rule, c_id, box_extent)
        cone_syms.append(cs)
        mono_consts.append(cs.monopole_const)

        a00r = np.ascontiguousarray(cs.s00_re, dtype=dt)
        a00i = np.ascontiguousarray(cs.s00_im, dtype=dt)
        s00_r_h.append(a00r)
        s00_i_h.append(a00i)
        s00_r_d.append(cla.to_device(queue, a00r))
        s00_i_d.append(cla.to_device(queue, a00i))

        if (
            cs.s01_re is not None
            and cs.s01_im is not None
            and cs.s11_re is not None
            and cs.s11_im is not None
        ):
            a01r = np.ascontiguousarray(cs.s01_re, dtype=dt)
            a01i = np.ascontiguousarray(cs.s01_im, dtype=dt)
            a11r = np.ascontiguousarray(cs.s11_re, dtype=dt)
            a11i = np.ascontiguousarray(cs.s11_im, dtype=dt)
            s01_r_h.append(a01r)
            s01_i_h.append(a01i)
            s11_r_h.append(a11r)
            s11_i_h.append(a11i)
            s01_r_d.append(cla.to_device(queue, a01r))
            s01_i_d.append(cla.to_device(queue, a01i))
            s11_r_d.append(cla.to_device(queue, a11r))
            s11_i_d.append(cla.to_device(queue, a11i))
        else:
            s01_r_h.append(None)
            s01_i_h.append(None)
            s11_r_h.append(None)
            s11_i_h.append(None)
            s01_r_d.append(None)
            s01_i_d.append(None)
            s11_r_d.append(None)
            s11_i_d.append(None)

    return MonomialLiftingDeviceOps(
        spec=spec,
        work_dtype=dt,
        global_scale=spec.global_scale(box_extent),
        cone_symbols=tuple(cone_syms),
        monopole_const_by_cone=tuple(mono_consts),
        s00_re_dev=tuple(s00_r_d),
        s00_im_dev=tuple(s00_i_d),
        s01_re_dev=tuple(s01_r_d),
        s01_im_dev=tuple(s01_i_d),
        s11_re_dev=tuple(s11_r_d),
        s11_im_dev=tuple(s11_i_d),
        s00_re_host=tuple(s00_r_h),
        s00_im_host=tuple(s00_i_h),
        s01_re_host=tuple(s01_r_h),
        s01_im_host=tuple(s01_i_h),
        s11_re_host=tuple(s11_r_h),
        s11_im_host=tuple(s11_i_h),
    )


def apply_cone_lifting_opencl(
    queue: cl.CommandQueue,
    lifting_ops: MonomialLiftingDeviceOps,
    cone_id: int,
    transform: str,
    dt: np.dtype[Any],
    v0_re: cla.Array,
    v0_im: cla.Array,
    out0_re: cla.Array,
    out0_im: cla.Array,
    *,
    v1_re: cla.Array | None = None,
    v1_im: cla.Array | None = None,
    out1_re: cla.Array | None = None,
    out1_im: cla.Array | None = None,
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Apply per-cone symbolic lifting on OpenCL between E2E and E2T."""
    n_b, n_exp_ax = int(v0_re.shape[0]), int(v0_re.shape[1])
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    if lifting_ops.spec.n_channels == 1:
        return launch_2d(
            taylor_exp_lift_1ch_schedule,
            queue,
            transform,
            n_exp_ax,
            n_b,
            spec_3,
            {
                "v_re": v0_re,
                "v_im": v0_im,
                "sym_re": lifting_ops.s00_re_dev[cone_id],
                "sym_im": lifting_ops.s00_im_dev[cone_id],
                "out_re": out0_re,
                "out_im": out0_im,
            },
            wait_for=wait_for,
        )
    assert (
        v1_re is not None
        and v1_im is not None
        and out1_re is not None
        and out1_im is not None
    )
    s01r = lifting_ops.s01_re_dev[cone_id]
    s01i = lifting_ops.s01_im_dev[cone_id]
    s11r = lifting_ops.s11_re_dev[cone_id]
    s11i = lifting_ops.s11_im_dev[cone_id]
    assert (
        s01r is not None
        and s01i is not None
        and s11r is not None
        and s11i is not None
    )
    return launch_2d(
        taylor_exp_lift_2ch_schedule,
        queue,
        transform,
        n_exp_ax,
        n_b,
        spec_3,
        {
            "v0_re": v0_re,
            "v0_im": v0_im,
            "v1_re": v1_re,
            "v1_im": v1_im,
            "s00_re": lifting_ops.s00_re_dev[cone_id],
            "s00_im": lifting_ops.s00_im_dev[cone_id],
            "s01_re": s01r,
            "s01_im": s01i,
            "s11_re": s11r,
            "s11_im": s11i,
            "o0_re": out0_re,
            "o0_im": out0_im,
            "o1_re": out1_re,
            "o1_im": out1_im,
        },
        wait_for=wait_for,
    )


def apply_cone_lifting_native_c(
    lifting_ops: MonomialLiftingDeviceOps,
    cone_id: int,
    dt_str: str,
    v0_re: np.ndarray,
    v0_im: np.ndarray,
    out0_re: np.ndarray,
    out0_im: np.ndarray,
    *,
    v1_re: np.ndarray | None = None,
    v1_im: np.ndarray | None = None,
    out1_re: np.ndarray | None = None,
    out1_im: np.ndarray | None = None,
) -> None:
    """Apply per-cone symbolic lifting on Native-C AVX-512 between E2E and E2T."""
    if lifting_ops.spec.n_channels == 1:
        _lift_1ch_c_knl(dt_str)(
            v_re=v0_re,
            v_im=v0_im,
            sym_re=lifting_ops.s00_re_host[cone_id],
            sym_im=lifting_ops.s00_im_host[cone_id],
            out_re=out0_re,
            out_im=out0_im,
        )
        return
    assert (
        v1_re is not None
        and v1_im is not None
        and out1_re is not None
        and out1_im is not None
    )
    s01r = lifting_ops.s01_re_host[cone_id]
    s01i = lifting_ops.s01_im_host[cone_id]
    s11r = lifting_ops.s11_re_host[cone_id]
    s11i = lifting_ops.s11_im_host[cone_id]
    assert (
        s01r is not None
        and s01i is not None
        and s11r is not None
        and s11i is not None
    )
    _lift_2ch_c_knl(dt_str)(
        v0_re=v0_re,
        v0_im=v0_im,
        v1_re=v1_re,
        v1_im=v1_im,
        s00_re=lifting_ops.s00_re_host[cone_id],
        s00_im=lifting_ops.s00_im_host[cone_id],
        s01_re=s01r,
        s01_im=s01i,
        s11_re=s11r,
        s11_im=s11i,
        o0_re=out0_re,
        o0_im=out0_im,
        o1_re=out1_re,
        o1_im=out1_im,
    )


def apply_cone_monopole_opencl(
    queue: cl.CommandQueue,
    lifting_ops: MonomialLiftingDeviceOps,
    plan_lv: Any,
    mdev: Any,
    mp_lev: cla.Array,
    loc_lev: cla.Array,
    *,
    transform: str,
    dt: np.dtype[Any],
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Apply per-cone analytic monopole constants (2D Stokeslet/Elasticity) on
    OpenCL."""
    evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    b_norm_sq = float(mdev.ops.monopole_b_norm) ** 2
    for c_id, c_const in enumerate(lifting_ops.monopole_const_by_cone):
        if abs(c_const) <= 0.0:
            continue
        csr_c = plan_lv.direct_cones[c_id]
        if csr_c.n_pairs == 0 or csr_c.pair_sbox_rows is None:
            continue
        const_sc = dt.type(lifting_ops.global_scale * c_const * b_norm_sq)
        evt = launch_1d(
            taylor_biharmonic_monopole_csr_schedule,
            queue,
            transform,
            spec_3,
            {
                "mpole": mp_lev,
                "pair_sbox": csr_c.pair_sbox_rows,
                "zero_mode": mdev.zero_mode_dev,
                "const_scale": const_sc,
                "loc": loc_lev,
            },
            wait_for=[evt],
        )
    return evt


def apply_cone_monopole_native_c(
    lifting_ops: MonomialLiftingDeviceOps,
    plan_lv: Any,
    mh: Any,
    mp_lev: np.ndarray,
    loc_lev: np.ndarray,
    *,
    dt_str: str,
    monopole_knl: NativeCKernel,
) -> None:
    """Apply per-cone analytic monopole constants (2D Stokeslet/Elasticity) on
    Native-C."""
    _ = dt_str
    b_norm_sq = float(mh.ops.monopole_b_norm) ** 2
    for c_id, c_const in enumerate(lifting_ops.monopole_const_by_cone):
        if abs(c_const) <= 0.0:
            continue
        csr_c = plan_lv.direct_cones[c_id]
        if csr_c.n_pairs == 0 or csr_c.pair_sbox_rows is None:
            continue
        const_sc = float(lifting_ops.global_scale * c_const * b_norm_sq)
        monopole_knl(
            mpole=mp_lev,
            pair_sbox=csr_c.pair_sbox_rows,
            zero_mode=mh.zero_mode,
            const_scale=const_sc,
            loc=loc_lev,
        )


# ---------------------------------------------------------------------------
# 8. Shared-T2E/E2E Vector/Tensor Lifted TaylorM2L Engine
# ---------------------------------------------------------------------------


@dataclass
class _VectorConeLiftingTables:
    """Packed ``(n_out, n_src, n_exp)`` symbol tensors for one level."""

    global_scale: float
    monopole_const_by_cone: tuple[np.ndarray, ...]  # each (n_out, n_src)
    # Per-cone 0-offset 1D OpenCL symbol arrays indexed [cone_id][i][j]
    s00_re_dev_grid: tuple[tuple[tuple[cla.Array, ...], ...], ...]
    s00_im_dev_grid: tuple[tuple[tuple[cla.Array, ...], ...], ...]
    s01_re_dev_grid: tuple[tuple[tuple[cla.Array, ...], ...] | None, ...]
    s01_im_dev_grid: tuple[tuple[tuple[cla.Array, ...], ...] | None, ...]
    s11_re_dev_grid: tuple[tuple[tuple[cla.Array, ...], ...] | None, ...]
    s11_im_dev_grid: tuple[tuple[tuple[cla.Array, ...], ...] | None, ...]
    # Contiguous 3D (n_out, n_src, n_exp) host tensors for fused Native-C
    s00_re_host: tuple[np.ndarray, ...]
    s00_im_host: tuple[np.ndarray, ...]
    s01_re_host: tuple[np.ndarray | None, ...]
    s01_im_host: tuple[np.ndarray | None, ...]
    s11_re_host: tuple[np.ndarray | None, ...]
    s11_im_host: tuple[np.ndarray | None, ...]
    table_bytes_f64: int


def _build_vector_lifting_tables(
    queue: cl.CommandQueue,
    specs_grid: tuple[tuple[PlaneWaveLiftingSpec, ...], ...],
    rule: Any,
    box_extent: float,
    work_dtype: np.dtype[Any],
) -> _VectorConeLiftingTables:
    """Build packed ``(n_out, n_src, n_exp)`` lifting tensors for a level."""
    n_out = len(specs_grid)
    n_src = len(specs_grid[0])
    spec0 = specs_grid[0][0]
    n_cones = 2 * spec0.dim
    n_ch = spec0.n_channels
    dt = np.dtype(work_dtype)
    ref_scale = spec0.global_scale(box_extent)
    if abs(ref_scale) < 1e-300:
        ref_scale = 1.0

    s00_rd: list[tuple[tuple[cla.Array, ...], ...]] = []
    s00_id: list[tuple[tuple[cla.Array, ...], ...]] = []
    s01_rd: list[tuple[tuple[cla.Array, ...], ...] | None] = []
    s01_id: list[tuple[tuple[cla.Array, ...], ...] | None] = []
    s11_rd: list[tuple[tuple[cla.Array, ...], ...] | None] = []
    s11_id: list[tuple[tuple[cla.Array, ...], ...] | None] = []
    s00_rh: list[np.ndarray] = []
    s00_ih: list[np.ndarray] = []
    s01_rh: list[np.ndarray | None] = []
    s01_ih: list[np.ndarray | None] = []
    s11_rh: list[np.ndarray | None] = []
    s11_ih: list[np.ndarray | None] = []
    mono_list: list[np.ndarray] = []
    total_f64 = 0

    for c_id in range(n_cones):
        ax = c_id // 2
        n_exp_ax = int(rule.mode_counts_by_axis[ax])
        a00r = np.zeros((n_out, n_src, n_exp_ax), dtype=np.float64)
        a00i = np.zeros((n_out, n_src, n_exp_ax), dtype=np.float64)
        a01r = (
            np.zeros((n_out, n_src, n_exp_ax), dtype=np.float64)
            if n_ch == 2
            else None
        )
        a01i = (
            np.zeros((n_out, n_src, n_exp_ax), dtype=np.float64)
            if n_ch == 2
            else None
        )
        a11r = (
            np.zeros((n_out, n_src, n_exp_ax), dtype=np.float64)
            if n_ch == 2
            else None
        )
        a11i = (
            np.zeros((n_out, n_src, n_exp_ax), dtype=np.float64)
            if n_ch == 2
            else None
        )
        m_mat = np.zeros((n_out, n_src), dtype=np.float64)

        for i in range(n_out):
            for j in range(n_src):
                sp_ij = specs_grid[i][j]
                rel_sc = sp_ij.global_scale(box_extent) / ref_scale
                cs = sp_ij.eval_cone_symbol(rule, c_id, box_extent)
                a00r[i, j] = rel_sc * cs.s00_re
                a00i[i, j] = rel_sc * cs.s00_im
                m_mat[i, j] = rel_sc * cs.monopole_const
                if n_ch == 2:
                    assert (
                        a01r is not None
                        and a01i is not None
                        and a11r is not None
                        and a11i is not None
                        and cs.s01_re is not None
                        and cs.s01_im is not None
                        and cs.s11_re is not None
                        and cs.s11_im is not None
                    )
                    a01r[i, j] = rel_sc * cs.s01_re
                    a01i[i, j] = rel_sc * cs.s01_im
                    a11r[i, j] = rel_sc * cs.s11_re
                    a11i[i, j] = rel_sc * cs.s11_im

        total_f64 += a00r.nbytes + a00i.nbytes
        b00r = np.ascontiguousarray(a00r, dtype=dt)
        b00i = np.ascontiguousarray(a00i, dtype=dt)
        s00_rh.append(b00r)
        s00_ih.append(b00i)
        s00_rd.append(
            tuple(
                tuple(
                    cla.to_device(queue, np.ascontiguousarray(b00r[i, j]))
                    for j in range(n_src)
                )
                for i in range(n_out)
            )
        )
        s00_id.append(
            tuple(
                tuple(
                    cla.to_device(queue, np.ascontiguousarray(b00i[i, j]))
                    for j in range(n_src)
                )
                for i in range(n_out)
            )
        )
        mono_list.append(m_mat)

        if n_ch == 2:
            assert (
                a01r is not None
                and a01i is not None
                and a11r is not None
                and a11i is not None
            )
            total_f64 += a01r.nbytes + a01i.nbytes + a11r.nbytes + a11i.nbytes
            b01r = np.ascontiguousarray(a01r, dtype=dt)
            b01i = np.ascontiguousarray(a01i, dtype=dt)
            b11r = np.ascontiguousarray(a11r, dtype=dt)
            b11i = np.ascontiguousarray(a11i, dtype=dt)
            s01_rh.append(b01r)
            s01_ih.append(b01i)
            s11_rh.append(b11r)
            s11_ih.append(b11i)
            s01_rd.append(
                tuple(
                    tuple(
                        cla.to_device(queue, np.ascontiguousarray(b01r[i, j]))
                        for j in range(n_src)
                    )
                    for i in range(n_out)
                )
            )
            s01_id.append(
                tuple(
                    tuple(
                        cla.to_device(queue, np.ascontiguousarray(b01i[i, j]))
                        for j in range(n_src)
                    )
                    for i in range(n_out)
                )
            )
            s11_rd.append(
                tuple(
                    tuple(
                        cla.to_device(queue, np.ascontiguousarray(b11r[i, j]))
                        for j in range(n_src)
                    )
                    for i in range(n_out)
                )
            )
            s11_id.append(
                tuple(
                    tuple(
                        cla.to_device(queue, np.ascontiguousarray(b11i[i, j]))
                        for j in range(n_src)
                    )
                    for i in range(n_out)
                )
            )
        else:
            s01_rh.append(None)
            s01_ih.append(None)
            s11_rh.append(None)
            s11_ih.append(None)
            s01_rd.append(None)
            s01_id.append(None)
            s11_rd.append(None)
            s11_id.append(None)

    return _VectorConeLiftingTables(
        global_scale=ref_scale,
        monopole_const_by_cone=tuple(mono_list),
        s00_re_dev_grid=tuple(s00_rd),
        s00_im_dev_grid=tuple(s00_id),
        s01_re_dev_grid=tuple(s01_rd),
        s01_im_dev_grid=tuple(s01_id),
        s11_re_dev_grid=tuple(s11_rd),
        s11_im_dev_grid=tuple(s11_id),
        s00_re_host=tuple(s00_rh),
        s00_im_host=tuple(s00_ih),
        s01_re_host=tuple(s01_rh),
        s01_im_host=tuple(s01_ih),
        s11_re_host=tuple(s11_rh),
        s11_im_host=tuple(s11_ih),
        table_bytes_f64=int(total_f64),
    )


class VectorLiftedTaylorM2LEngine:
    """Multi-component vector/tensor ``TaylorM2L`` far-field solver sharing ONE
    scalar ``T2E``/``E2E`` basis and table across all output/source components.

    Computes

    .. math::

        u_i(\\mathbf{x}) = \\sum_{j=0}^{n_{\\text{src}}-1}
        \\int_{\\Omega_{\\text{far}}} K_{ij}(\\mathbf{x} - \\mathbf{y})\\,
        f_j(\\mathbf{y})\\, d\\mathbf{y}, \\qquad i = 0, \\dots,
        n_{\\text{out}} - 1,

    running ``T2E`` and ``E2E`` only ``n_src`` times (not ``n_out * n_src``
    times), applying the exact :math:`n_{\\text{out}} \\times n_{\\text{src}}`
    plane-wave lifting symbol contraction in exponential space, and running
    ``E2T`` only ``n_out`` times — supporting both OpenCL and
    ``backend="loopty-c"`` (Native-C AVX-512) on uniform and 2:1-balanced
    adaptive trees in 2D and 3D.
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree_or_plan: Any,
        *,
        quad_order: int,
        kernels_grid: Sequence[Sequence[Any]],
        specs_grid: Sequence[Sequence[PlaneWaveLiftingSpec]],
        config: Any | None = None,
        dtype: Any = np.float64,
        kernel_extra_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the shared-``T2E``/``E2E`` vector lifted engine."""
        from volumential.fmm.taylor_m2l.basis import parse_taylor_kernel
        from volumential.fmm.taylor_m2l.engine import (
            TaylorM2LConfig,
            TaylorM2LFarFieldEngine,
        )

        self.n_out: int = len(specs_grid)
        self.n_src: int = len(specs_grid[0])
        if self.n_out < 1 or self.n_src < 1:
            raise ValueError("specs_grid must be non-empty")
        self.specs_grid: tuple[tuple[PlaneWaveLiftingSpec, ...], ...] = tuple(
            tuple(row) for row in specs_grid
        )
        self.kernels_grid: tuple[tuple[Any, ...], ...] = tuple(
            tuple(row) for row in kernels_grid
        )
        if len(self.kernels_grid) != self.n_out or any(
            len(r) != self.n_src for r in self.specs_grid
        ) or any(len(r) != self.n_src for r in self.kernels_grid):
            raise ValueError(
                "specs_grid and kernels_grid must be rectangular with identical "
                "shape (n_out, n_src)"
            )
        spec0 = self.specs_grid[0][0]
        self.dim: int = spec0.dim
        self.n_channels: int = spec0.n_channels
        for i in range(self.n_out):
            for j in range(self.n_src):
                sp_ij = self.specs_grid[i][j]
                if (
                    sp_ij.dim != spec0.dim
                    or sp_ij.n_channels != spec0.n_channels
                    or sp_ij.base_kind != spec0.base_kind
                    or sp_ij.pde_order != spec0.pde_order
                    or abs(sp_ij.kappa - spec0.kappa) > 1e-14
                ):
                    raise ValueError(
                        f"specs_grid[{i}][{j}] ({sp_ij.label!r}) is incompatible "
                        f"with anchor spec {spec0.label!r}: expected "
                        f"(dim={spec0.dim}, n_channels={spec0.n_channels}, "
                        f"base_kind={spec0.base_kind!r}, "
                        f"pde_order={spec0.pde_order}, kappa={spec0.kappa}), got "
                        f"(dim={sp_ij.dim}, n_channels={sp_ij.n_channels}, "
                        f"base_kind={sp_ij.base_kind!r}, "
                        f"pde_order={sp_ij.pde_order}, kappa={sp_ij.kappa})"
                    )
        anchor_parsed = parse_taylor_kernel(
            self.kernels_grid[0][0],
            kernel_extra_kwargs=kernel_extra_kwargs,
        )
        for i in range(self.n_out):
            for j in range(self.n_src):
                pk_ij = parse_taylor_kernel(
                    self.kernels_grid[i][j],
                    kernel_extra_kwargs=kernel_extra_kwargs,
                )
                if (
                    pk_ij.dim != anchor_parsed.dim
                    or pk_ij.pde_order != anchor_parsed.pde_order
                    or abs(
                        pk_ij.sigma_at_extent(1.0)
                        - anchor_parsed.sigma_at_extent(1.0)
                    )
                    > 1e-14
                ):
                    raise ValueError(
                        f"kernels_grid[{i}][{j}] has basis "
                        f"(dim={pk_ij.dim}, pde_order={pk_ij.pde_order}, "
                        f"sigma={pk_ij.sigma_at_extent(1.0)}) incompatible with "
                        f"anchor basis (dim={anchor_parsed.dim}, "
                        f"pde_order={anchor_parsed.pde_order}, "
                        f"sigma={anchor_parsed.sigma_at_extent(1.0)})"
                    )

        cfg = TaylorM2LConfig(m2l_mode="monomial_exp") if config is None else config
        # Anchor engine provides tree, traversal, basis, P2M/M2M/L2L/L2P, and
        # the single shared scalar MonomialLevelDeviceOps per level!
        self._anchor = TaylorM2LFarFieldEngine(
            queue,
            tree_or_plan,
            quad_order=quad_order,
            config=cfg,
            dtype=dtype,
            kernel=self.kernels_grid[0][0],
            kernel_extra_kwargs=kernel_extra_kwargs,
        )
        self.queue = self._anchor.queue
        self.config = self._anchor.config
        self.backend = self._anchor.backend
        self._use_native_c = self._anchor._use_native_c
        self.dtype = self._anchor.dtype
        self.work_dtype = self._anchor.work_dtype
        self.order = self._anchor.order
        self.n_modes = self._anchor.n_modes
        self.nlevels = self._anchor.nlevels

        # Component engines (reusing the same NativeFMMPlan!) are created ONLY
        # for adaptive List-3 / List-4 when the tree has adaptive levels.
        self._comp_engines: dict[tuple[int, int], TaylorM2LFarFieldEngine] = {
            (0, 0): self._anchor
        }
        self._vec_tables_by_lev: dict[int, _VectorConeLiftingTables] = {}
        self._nc_scratch: HostScratchPool = HostScratchPool()

        # Pre-build reference lifting tables at ref_lev for telemetry
        ref_lev = min(2, max(0, self.nlevels - 1))
        self._ref_vec_tables = self._get_vec_tables(ref_lev)

    def _get_comp_engine(self, i: int, j: int) -> Any:
        """Return lazily constructed component engine for adaptive List-3/4."""
        eng = self._comp_engines.get((i, j))
        if eng is None:
            from volumential.fmm.taylor_m2l.engine import TaylorM2LFarFieldEngine

            eng = TaylorM2LFarFieldEngine(
                self.queue,
                self._anchor.native_plan,
                quad_order=self._anchor.quad_order,
                config=self.config,
                dtype=self.dtype,
                kernel=self.kernels_grid[i][j],
                kernel_extra_kwargs=self._anchor.kernel_extra_kwargs,
            )
            self._comp_engines[(i, j)] = eng
        return eng

    def _get_vec_tables(self, level: int) -> _VectorConeLiftingTables:
        """Build or retrieve cached per-level packed lifting symbol tables."""
        hit = self._vec_tables_by_lev.get(level)
        if hit is not None:
            return hit
        plan_lv = self._anchor._get_m2l_level_plan(level)
        assert plan_lv.monomial_ops is not None
        b_l = self._anchor._root_extent * (0.5**level)
        tbl = _build_vector_lifting_tables(
            self.queue,
            self.specs_grid,
            plan_lv.monomial_ops.ops.rule,
            b_l,
            self.work_dtype,
        )
        self._vec_tables_by_lev[level] = tbl
        return tbl

    def memory_metrics(self) -> dict[str, Any]:
        """Return shared scalar + vector lifting table telemetry."""
        base = dict(self._anchor.memory_metrics())
        scale_dt = float(self.work_dtype.itemsize) / 8.0
        # Subtract single-component anchor symbol bytes and add full tensor bytes
        anchor_sym = (
            self._anchor._ref_mono_ops.lifting_ops.table_bytes_f64
            if (
                self._anchor._ref_mono_ops is not None
                and self._anchor._ref_mono_ops.lifting_ops is not None
            )
            else 0
        )
        vec_sym = self._ref_vec_tables.table_bytes_f64
        delta = round((vec_sym - anchor_sym) * scale_dt)
        base["table_bytes_total"] = int(base.get("table_bytes_total", 0)) + delta
        base["vector_lifting_symbol_bytes"] = round(vec_sym * scale_dt)
        base["n_out_components"] = self.n_out
        base["n_src_components"] = self.n_src
        base["shared_e2e_passes"] = self.n_src
        base["naive_e2e_passes"] = self.n_out * self.n_src
        return base

    def _run_level_vec_m2l_opencl(
        self,
        level: int,
        mp_list: Sequence[cla.Array],
        loc_list: Sequence[cla.Array],
        wait_for: Sequence[cl.Event],
    ) -> cl.Event:
        """Run shared-``T2E``/``E2E`` vector lifted M2L on OpenCL for *level*."""
        from volumential.fmm.taylor_m2l.engine import (
            _run_sep_e2e_csr,
            _sparse_acc_sched,
            _sparse_ow_sched,
        )
        from volumential.fmm.taylor_m2l.kernels import (
            taylor_e2e_biharmonic_sep_csr_schedule,
            taylor_e2e_merge_schedule,
            taylor_e2e_split_y_schedule,
            taylor_e2e_split_z_schedule,
            taylor_e2t_azimuthal_rec_schedule,
            taylor_e2t_biharmonic_radial_horner_schedule,
            taylor_e2t_radial_horner_schedule,
            taylor_t2e_azimuthal_rec_schedule,
            taylor_t2e_biharmonic_radial_horner_schedule,
            taylor_t2e_radial_horner_schedule,
        )

        plan_lv = self._anchor._get_m2l_level_plan(level)
        if not plan_lv.has_work:
            return cl.enqueue_marker(self.queue, wait_for=list(wait_for) or None)
        assert plan_lv.monomial_ops is not None
        mdev = plan_lv.monomial_ops
        ops = mdev.ops
        vtbl = self._get_vec_tables(level)
        queue = self.queue
        alloc = self._anchor._mem_pool
        tf = self.config.transform
        dt = self.work_dtype
        n_b = plan_lv.n_src_lev
        n_modes = self.n_modes
        n_gamma = ops.n_gamma
        n_m = ops.n_m
        n_ch_p = 2 * n_m
        n_rad = ops.n_rad_slots
        n_lam = ops.rule.n_lam
        n_f = n_gamma * n_rad * n_ch_p
        is_bih = self.n_channels == 2
        spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
        one = dt.type(1.0)
        g_scale = dt.type(vtbl.global_scale)
        n_jm = n_lam * n_m

        evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)
        rot_tmp = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
        loc_rot = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=alloc)
        f_buf = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=alloc)
        f_loc = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=alloc)
        f_buf_4d = f_buf.reshape((n_b, n_gamma, n_rad, n_ch_p))
        f_loc_5d = f_loc.reshape((n_b, n_gamma, n_rad, 2, n_m))

        c_pos0_l = [
            cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
            for _ in range(self.n_src)
        ]
        c_neg0_l = [
            cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
            for _ in range(self.n_src)
        ]
        c_pos1_l = (
            [
                cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
                for _ in range(self.n_src)
            ]
            if is_bih
            else None
        )
        c_neg1_l = (
            [
                cla.empty(queue, (n_b, n_lam, n_ch_p), dtype=dt, allocator=alloc)
                for _ in range(self.n_src)
            ]
            if is_bih
            else None
        )

        for ax in range(self.dim):
            cone_pos = 2 * ax
            cone_neg = 2 * ax + 1
            has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
            has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
            if not has_pos and not has_neg:
                continue

            # Step 1a-c: Shared scalar T2E radial across n_src source components
            for j in range(self.n_src):
                if ax == 0:
                    mp_frame = mp_list[j]
                else:
                    sw_v = (
                        mdev.swap_z2y_val_dev if ax == 1 else mdev.swap_z2x_val_dev
                    )
                    sw_c = (
                        mdev.swap_z2y_col_dev if ax == 1 else mdev.swap_z2x_col_dev
                    )
                    evt = launch_2d(
                        _sparse_ow_sched,
                        queue,
                        tf,
                        n_modes,
                        n_b,
                        spec_3,
                        {
                            "inp": mp_list[j],
                            "w_val": sw_v,
                            "w_col": sw_c,
                            "scale": one,
                            "out": rot_tmp,
                        },
                        wait_for=[evt],
                    )
                    mp_frame = rot_tmp

                evt = launch_2d(
                    _sparse_ow_sched,
                    queue,
                    tf,
                    n_f,
                    n_b,
                    spec_3,
                    {
                        "inp": mp_frame,
                        "w_val": mdev.c2f_val_dev,
                        "w_col": mdev.c2f_col_dev,
                        "scale": one,
                        "out": f_buf,
                    },
                    wait_for=[evt],
                )
                if not is_bih:
                    evt = launch_2d(
                        taylor_t2e_radial_horner_schedule,
                        queue,
                        tf,
                        n_ch_p,
                        n_b,
                        spec_3,
                        {
                            "f_buf": f_buf_4d,
                            "lam_pows": mdev.lam_pows_dev,
                            "s_rho": mdev.s_rho_dev,
                            "ch_bits_lsb": mdev.ch_bits_lsb_dev,
                            "c_pos": c_pos0_l[j],
                            "c_neg": c_neg0_l[j],
                        },
                        wait_for=[evt],
                    )
                else:
                    assert c_pos1_l is not None and c_neg1_l is not None
                    evt = launch_2d(
                        taylor_t2e_biharmonic_radial_horner_schedule,
                        queue,
                        tf,
                        n_ch_p,
                        n_b,
                        spec_3,
                        {
                            "f_buf": f_buf_4d,
                            "lam_pows": mdev.lam_pows_dev,
                            "s_rho": mdev.s_rho_dev,
                            "ch_bits_lsb": mdev.ch_bits_lsb_dev,
                            "c_pos0": c_pos0_l[j],
                            "c_neg0": c_neg0_l[j],
                            "c_pos1": c_pos1_l[j],
                            "c_neg1": c_neg1_l[j],
                        },
                        wait_for=[evt],
                    )

            n_exp_ax = ops.rule.mode_counts_by_axis[ax]
            w0_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            w0_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
            v0_re_src = [
                cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                for _ in range(self.n_src)
            ]
            v0_im_src = [
                cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                for _ in range(self.n_src)
            ]
            o0_re_out = [
                cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                for _ in range(self.n_out)
            ]
            o0_im_out = [
                cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                for _ in range(self.n_out)
            ]
            if is_bih:
                w1_re: cla.Array | None = cla.empty(
                    queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc
                )
                w1_im: cla.Array | None = cla.empty(
                    queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc
                )
                v1_re_src: list[cla.Array] | None = [
                    cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                    for _ in range(self.n_src)
                ]
                v1_im_src: list[cla.Array] | None = [
                    cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                    for _ in range(self.n_src)
                ]
                o1_re_out: list[cla.Array] | None = [
                    cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                    for _ in range(self.n_out)
                ]
                o1_im_out: list[cla.Array] | None = [
                    cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=alloc)
                    for _ in range(self.n_out)
                ]
            else:
                w1_re = w1_im = v1_re_src = v1_im_src = o1_re_out = o1_im_out = None

            d_pos0_out = [
                cla.empty(queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc)
                for _ in range(self.n_out)
            ]
            d_neg0_out = [
                cla.empty(queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc)
                for _ in range(self.n_out)
            ]
            d_pos1_out = (
                [
                    cla.empty(
                        queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
                    )
                    for _ in range(self.n_out)
                ]
                if is_bih
                else None
            )
            d_neg1_out = (
                [
                    cla.empty(
                        queue, (n_b, 2, n_lam, n_m), dtype=dt, allocator=alloc
                    )
                    for _ in range(self.n_out)
                ]
                if is_bih
                else None
            )

            for cone_id, c0_list, c1_list, d0_list, d1_list, is_active in (
                (cone_pos, c_pos0_l, c_pos1_l, d_pos0_out, d_pos1_out, has_pos),
                (cone_neg, c_neg0_l, c_neg1_l, d_neg0_out, d_neg1_out, has_neg),
            ):
                if not is_active:
                    fills: list[cla.Array] = []
                    for i in range(self.n_out):
                        d0_list[i].fill(0, queue=queue)
                        fills.append(d0_list[i])
                        if is_bih and d1_list is not None:
                            d1_list[i].fill(0, queue=queue)
                            fills.append(d1_list[i])
                    evt = cl.enqueue_marker(
                        queue, wait_for=collect_events([evt], *fills)
                    )
                    continue

                # Step 1d + Step 2: ONE scalar T2E & E2E per source component j
                for j in range(self.n_src):
                    v0r_j = v0_re_src[j]
                    v0i_j = v0_im_src[j]
                    evt = launch_2d(
                        taylor_t2e_azimuthal_rec_schedule,
                        queue,
                        tf,
                        n_exp_ax,
                        n_b,
                        spec_3,
                        {
                            "c_ring": c0_list[j].reshape((n_b, n_lam, 2, n_m)),
                            "ring_of_mode": mdev.ring_of_mode_dev[ax],
                            "cos_phi": mdev.cos_phi_dev[ax],
                            "sin_phi": mdev.sin_phi_dev[ax],
                            "c2_mode": mdev.c2_mode_dev[ax],
                            "s2_mode": mdev.s2_mode_dev[ax],
                            "sgn2_mode": mdev.sgn2_mode_dev[ax],
                            "coef2_mode": mdev.coef2_mode_dev[ax],
                            "even_m_rev": mdev.even_m_rev_dev,
                            "odd_m_rev": mdev.odd_m_rev_dev,
                            "zero_m": mdev.zero_m_dev,
                            "w_re": w0_re,
                            "w_im": w0_im,
                        },
                        wait_for=[evt],
                    )
                    if is_bih:
                        assert (
                            c1_list is not None
                            and w1_re is not None
                            and w1_im is not None
                            and v1_re_src is not None
                            and v1_im_src is not None
                        )
                        evt = launch_2d(
                            taylor_t2e_azimuthal_rec_schedule,
                            queue,
                            tf,
                            n_exp_ax,
                            n_b,
                            spec_3,
                            {
                                "c_ring": c1_list[j].reshape((n_b, n_lam, 2, n_m)),
                                "ring_of_mode": mdev.ring_of_mode_dev[ax],
                                "cos_phi": mdev.cos_phi_dev[ax],
                                "sin_phi": mdev.sin_phi_dev[ax],
                                "c2_mode": mdev.c2_mode_dev[ax],
                                "s2_mode": mdev.s2_mode_dev[ax],
                                "sgn2_mode": mdev.sgn2_mode_dev[ax],
                                "coef2_mode": mdev.coef2_mode_dev[ax],
                                "even_m_rev": mdev.even_m_rev_dev,
                                "odd_m_rev": mdev.odd_m_rev_dev,
                                "zero_m": mdev.zero_m_dev,
                                "w_re": w1_re,
                                "w_im": w1_im,
                            },
                            wait_for=[evt],
                        )
                        csr_c = plan_lv.direct_cones[cone_id]
                        assert (
                            csr_c.pair_sbox_rows is not None
                            and csr_c.pair_cid_rows is not None
                        )
                        evt = launch_2d(
                            taylor_e2e_biharmonic_sep_csr_schedule,
                            queue,
                            tf,
                            n_exp_ax,
                            n_b,
                            spec_3,
                            {
                                "w0_re": w0_re,
                                "w0_im": w0_im,
                                "w1_re": w1_re,
                                "w1_im": w1_im,
                                "f_dd_pow": mdev.f_dd_pow_dev[ax],
                                "dec_pow": mdev.dec_pow_dev[ax],
                                "u_re_pow": mdev.u_re_pow_dev[ax],
                                "u_im_pow": mdev.u_im_pow_dev[ax],
                                "v_re_pow": mdev.v_re_pow_dev[ax],
                                "v_im_pow": mdev.v_im_pow_dev[ax],
                                "cid_du_abs": mdev.cid_du_abs_dev[cone_id],
                                "cid_du_sgn": mdev.cid_du_sgn_dev[cone_id],
                                "cid_dv_abs": mdev.cid_dv_abs_dev[cone_id],
                                "cid_dv_sgn": mdev.cid_dv_sgn_dev[cone_id],
                                "cid_dd_idx": mdev.cid_dd3_dev[cone_id],
                                "pair_sbox": csr_c.pair_sbox_rows,
                                "pair_cid": csr_c.pair_cid_rows,
                                "v0_re": v0r_j,
                                "v0_im": v0i_j,
                                "v1_re": v1_re_src[j],
                                "v1_im": v1_im_src[j],
                            },
                            wait_for=[evt],
                        )
                    else:
                        ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
                        ms_y = (
                            plan_lv.merge_y[cone_id - 2]
                            if 2 <= cone_id < 4
                            else None
                        )
                        if ms_z is not None:
                            u_re = cla.empty(
                                queue,
                                (ms_z.n_src_slabs, n_exp_ax),
                                dtype=dt,
                                allocator=alloc,
                            )
                            u_im = cla.empty(
                                queue,
                                (ms_z.n_src_slabs, n_exp_ax),
                                dtype=dt,
                                allocator=alloc,
                            )
                            q_re = cla.empty(
                                queue,
                                (ms_z.n_tgt_slabs, n_exp_ax),
                                dtype=dt,
                                allocator=alloc,
                            )
                            q_im = cla.empty(
                                queue,
                                (ms_z.n_tgt_slabs, n_exp_ax),
                                dtype=dt,
                                allocator=alloc,
                            )
                            evt = launch_2d(
                                taylor_e2e_merge_schedule,
                                queue,
                                tf,
                                n_exp_ax,
                                ms_z.n_src_slabs,
                                spec_3,
                                {
                                    "w_re": w0_re,
                                    "w_im": w0_im,
                                    "slab_children": ms_z.src_children_dev,
                                    "slab_valid": ms_z.src_valid_dev,
                                    "sh_re": ms_z.merge_re_dev,
                                    "sh_im": ms_z.merge_im_dev,
                                    "u_re": u_re,
                                    "u_im": u_im,
                                },
                                wait_for=[evt],
                            )
                            evt = _run_sep_e2e_csr(
                                queue,
                                u_re,
                                u_im,
                                mdev.dec_pow_dev[ax],
                                mdev.u_re_pow_dev[ax],
                                mdev.u_im_pow_dev[ax],
                                mdev.v_re_pow_dev[ax],
                                mdev.v_im_pow_dev[ax],
                                ms_z.slab_du_abs_dev,
                                ms_z.slab_du_sgn_dev,
                                ms_z.slab_dv_abs_dev,
                                ms_z.slab_dv_sgn_dev,
                                ms_z.slab_dd3_dev,
                                ms_z.slab_sbox_rows,
                                ms_z.slab_cid_rows,
                                q_re,
                                q_im,
                                use_fp16_storage=False,
                                transform=tf,
                                allocator=alloc,
                                wait_for=[evt],
                            )
                            evt = launch_2d(
                                taylor_e2e_split_z_schedule,
                                queue,
                                tf,
                                n_exp_ax,
                                n_b,
                                spec_3,
                                {
                                    "q_re": q_re,
                                    "q_im": q_im,
                                    "tgt_slab0": ms_z.tgt_slab0_dev,
                                    "tgt_slab1": ms_z.tgt_slab1_dev,
                                    "tgt_has1": ms_z.tgt_has1_dev,
                                    "tgt_use_decay0": ms_z.tgt_use_decay0_dev,
                                    "tgt_xy_id": ms_z.tgt_xy_id_dev,
                                    "decay_one": ms_z.decay_one_dev,
                                    "xy_re": ms_z.split_xy_re_dev,
                                    "xy_im": ms_z.split_xy_im_dev,
                                    "v_re": v0r_j,
                                    "v_im": v0i_j,
                                },
                                wait_for=[evt],
                            )
                            del u_re, u_im, q_re, q_im
                        elif ms_y is not None:
                            u_re = cla.empty(
                                queue,
                                (ms_y.n_src_slabs, n_exp_ax),
                                dtype=dt,
                                allocator=alloc,
                            )
                            u_im = cla.empty(
                                queue,
                                (ms_y.n_src_slabs, n_exp_ax),
                                dtype=dt,
                                allocator=alloc,
                            )
                            q_re = cla.empty(
                                queue,
                                (ms_y.n_tgt_slabs, n_exp_ax),
                                dtype=dt,
                                allocator=alloc,
                            )
                            q_im = cla.empty(
                                queue,
                                (ms_y.n_tgt_slabs, n_exp_ax),
                                dtype=dt,
                                allocator=alloc,
                            )
                            evt = launch_2d(
                                taylor_e2e_merge_schedule,
                                queue,
                                tf,
                                n_exp_ax,
                                ms_y.n_src_slabs,
                                spec_3,
                                {
                                    "w_re": w0_re,
                                    "w_im": w0_im,
                                    "slab_children": ms_y.src_children_dev,
                                    "slab_valid": ms_y.src_valid_dev,
                                    "sh_re": ms_y.merge_re_dev,
                                    "sh_im": ms_y.merge_im_dev,
                                    "u_re": u_re,
                                    "u_im": u_im,
                                },
                                wait_for=[evt],
                            )
                            evt = _run_sep_e2e_csr(
                                queue,
                                u_re,
                                u_im,
                                mdev.dec_pow_dev[ax],
                                mdev.u_re_pow_dev[ax],
                                mdev.u_im_pow_dev[ax],
                                mdev.v_re_pow_dev[ax],
                                mdev.v_im_pow_dev[ax],
                                ms_y.slab_du_abs_dev,
                                ms_y.slab_du_sgn_dev,
                                ms_y.slab_dv_abs_dev,
                                ms_y.slab_dv_sgn_dev,
                                ms_y.slab_dd3_dev,
                                ms_y.slab_sbox_rows,
                                ms_y.slab_cid_rows,
                                q_re,
                                q_im,
                                use_fp16_storage=False,
                                transform=tf,
                                allocator=alloc,
                                wait_for=[evt],
                            )
                            evt = launch_2d(
                                taylor_e2e_split_y_schedule,
                                queue,
                                tf,
                                n_exp_ax,
                                n_b,
                                spec_3,
                                {
                                    "q_re": q_re,
                                    "q_im": q_im,
                                    "tgt_slab": ms_y.tgt_slab_dev,
                                    "tgt_x_id": ms_y.tgt_x_id_dev,
                                    "x_re": ms_y.split_x_re_dev,
                                    "x_im": ms_y.split_x_im_dev,
                                    "v_re": v0r_j,
                                    "v_im": v0i_j,
                                },
                                wait_for=[evt],
                            )
                            del u_re, u_im, q_re, q_im
                        else:
                            csr_c = plan_lv.direct_cones[cone_id]
                            assert (
                                csr_c.pair_sbox_rows is not None
                                and csr_c.pair_cid_rows is not None
                            )
                            evt = _run_sep_e2e_csr(
                                queue,
                                w0_re,
                                w0_im,
                                mdev.dec_pow_dev[ax],
                                mdev.u_re_pow_dev[ax],
                                mdev.u_im_pow_dev[ax],
                                mdev.v_re_pow_dev[ax],
                                mdev.v_im_pow_dev[ax],
                                mdev.cid_du_abs_dev[cone_id],
                                mdev.cid_du_sgn_dev[cone_id],
                                mdev.cid_dv_abs_dev[cone_id],
                                mdev.cid_dv_sgn_dev[cone_id],
                                mdev.cid_dd3_dev[cone_id],
                                csr_c.pair_sbox_rows,
                                csr_c.pair_cid_rows,
                                v0r_j,
                                v0i_j,
                                use_fp16_storage=False,
                                transform=tf,
                                allocator=alloc,
                                wait_for=[evt],
                            )

                # Step 2b: Symbolic vector lifting contraction across (i, j)
                if not is_bih:
                    s00r_g = vtbl.s00_re_dev_grid[cone_id]
                    s00i_g = vtbl.s00_im_dev_grid[cone_id]
                    for i in range(self.n_out):
                        for j in range(self.n_src):
                            sched_fn = (
                                _lift_1ch_acc_sched
                                if j > 0
                                else taylor_exp_lift_1ch_schedule
                            )
                            evt = launch_2d(
                                sched_fn,
                                queue,
                                tf,
                                n_exp_ax,
                                n_b,
                                spec_3,
                                {
                                    "v_re": v0_re_src[j],
                                    "v_im": v0_im_src[j],
                                    "sym_re": s00r_g[i][j],
                                    "sym_im": s00i_g[i][j],
                                    "out_re": o0_re_out[i],
                                    "out_im": o0_im_out[i],
                                },
                                wait_for=[evt],
                            )
                else:
                    assert (
                        v1_re_src is not None
                        and v1_im_src is not None
                        and o1_re_out is not None
                        and o1_im_out is not None
                    )
                    s00r_g = vtbl.s00_re_dev_grid[cone_id]
                    s00i_g = vtbl.s00_im_dev_grid[cone_id]
                    s01r_g = vtbl.s01_re_dev_grid[cone_id]
                    s01i_g = vtbl.s01_im_dev_grid[cone_id]
                    s11r_g = vtbl.s11_re_dev_grid[cone_id]
                    s11i_g = vtbl.s11_im_dev_grid[cone_id]
                    assert (
                        s01r_g is not None
                        and s01i_g is not None
                        and s11r_g is not None
                        and s11i_g is not None
                    )
                    for i in range(self.n_out):
                        for j in range(self.n_src):
                            sched_fn = (
                                _lift_2ch_acc_sched
                                if j > 0
                                else taylor_exp_lift_2ch_schedule
                            )
                            evt = launch_2d(
                                sched_fn,
                                queue,
                                tf,
                                n_exp_ax,
                                n_b,
                                spec_3,
                                {
                                    "v0_re": v0_re_src[j],
                                    "v0_im": v0_im_src[j],
                                    "v1_re": v1_re_src[j],
                                    "v1_im": v1_im_src[j],
                                    "s00_re": s00r_g[i][j],
                                    "s00_im": s00i_g[i][j],
                                    "s01_re": s01r_g[i][j],
                                    "s01_im": s01i_g[i][j],
                                    "s11_re": s11r_g[i][j],
                                    "s11_im": s11i_g[i][j],
                                    "o0_re": o0_re_out[i],
                                    "o0_im": o0_im_out[i],
                                    "o1_re": o1_re_out[i],
                                    "o1_im": o1_im_out[i],
                                },
                                wait_for=[evt],
                            )

                # Step 3a: Adjoint azimuthal E2T once per output component i
                for i in range(self.n_out):
                    evt = launch_2d(
                        taylor_e2t_azimuthal_rec_schedule,
                        queue,
                        tf,
                        n_jm,
                        n_b,
                        spec_3,
                        {
                            "v_re": o0_re_out[i],
                            "v_im": o0_im_out[i],
                            "ring_mode_rev_idx": mdev.ring_mode_rev_idx_dev[ax],
                            "ring_valid": mdev.ring_valid_dev[ax],
                            "jm_ring": mdev.jm_ring_dev,
                            "jm_is_odd": mdev.jm_is_odd_dev,
                            "reinsch_coeff": mdev.e2t_reinsch_coeff_dev[ax],
                            "reinsch_sgn": mdev.e2t_reinsch_sgn_dev[ax],
                            "cos_out_scale": mdev.e2t_cos_out_scale_dev[ax],
                            "sin_out_scale": mdev.e2t_sin_out_scale_dev[ax],
                            "d_out": d0_list[i].reshape((n_b, 2, n_jm)),
                        },
                        wait_for=[evt],
                    )
                    if is_bih:
                        assert (
                            o1_re_out is not None
                            and o1_im_out is not None
                            and d1_list is not None
                        )
                        evt = launch_2d(
                            taylor_e2t_azimuthal_rec_schedule,
                            queue,
                            tf,
                            n_jm,
                            n_b,
                            spec_3,
                            {
                                "v_re": o1_re_out[i],
                                "v_im": o1_im_out[i],
                                "ring_mode_rev_idx": mdev.ring_mode_rev_idx_dev[ax],
                                "ring_valid": mdev.ring_valid_dev[ax],
                                "jm_ring": mdev.jm_ring_dev,
                                "jm_is_odd": mdev.jm_is_odd_dev,
                                "reinsch_coeff": mdev.e2t_reinsch_coeff_dev[ax],
                                "reinsch_sgn": mdev.e2t_reinsch_sgn_dev[ax],
                                "cos_out_scale": mdev.e2t_cos_out_scale_dev[ax],
                                "sin_out_scale": mdev.e2t_sin_out_scale_dev[ax],
                                "d_out": d1_list[i].reshape((n_b, 2, n_jm)),
                            },
                            wait_for=[evt],
                        )

            del w0_re, w0_im, v0_re_src, v0_im_src, o0_re_out, o0_im_out
            if is_bih:
                del w1_re, w1_im, v1_re_src, v1_im_src, o1_re_out, o1_im_out

            # Step 3b-c: Radial E2T + F2C + inverse swap once per output i
            for i in range(self.n_out):
                if not is_bih:
                    evt = launch_2d(
                        taylor_e2t_radial_horner_schedule,
                        queue,
                        tf,
                        n_m,
                        n_b,
                        spec_3,
                        {
                            "d_pos": d_pos0_out[i],
                            "d_neg": d_neg0_out[i],
                            "lam_pows": mdev.lam_pows_dev,
                            "s_rho": mdev.s_rho_dev,
                            "m_bits_lsb": mdev.m_bits_lsb_dev,
                            "r_valid_m": mdev.r_valid_m_dev,
                            "f_loc": f_loc_5d,
                        },
                        wait_for=[evt],
                    )
                else:
                    assert d_pos1_out is not None and d_neg1_out is not None
                    evt = launch_2d(
                        taylor_e2t_biharmonic_radial_horner_schedule,
                        queue,
                        tf,
                        n_m,
                        n_b,
                        spec_3,
                        {
                            "d_pos0": d_pos0_out[i],
                            "d_neg0": d_neg0_out[i],
                            "d_pos1": d_pos1_out[i],
                            "d_neg1": d_neg1_out[i],
                            "lam_pows": mdev.lam_pows_dev,
                            "s_rho": mdev.s_rho_dev,
                            "m_bits_lsb": mdev.m_bits_lsb_dev,
                            "r_valid_m": mdev.r_valid_m_dev,
                            "f_loc": f_loc_5d,
                        },
                        wait_for=[evt],
                    )
                if ax == 0:
                    evt = launch_2d(
                        _sparse_acc_sched,
                        queue,
                        tf,
                        n_modes,
                        n_b,
                        spec_3,
                        {
                            "inp": f_loc,
                            "w_val": mdev.f2c_val_dev,
                            "w_col": mdev.f2c_col_dev,
                            "scale": g_scale,
                            "out": loc_list[i],
                        },
                        wait_for=[evt],
                    )
                else:
                    evt = launch_2d(
                        _sparse_ow_sched,
                        queue,
                        tf,
                        n_modes,
                        n_b,
                        spec_3,
                        {
                            "inp": f_loc,
                            "w_val": mdev.f2c_val_dev,
                            "w_col": mdev.f2c_col_dev,
                            "scale": g_scale,
                            "out": loc_rot,
                        },
                        wait_for=[evt],
                    )
                    sw_tv = (
                        mdev.swap_y2z_t_val_dev
                        if ax == 1
                        else mdev.swap_x2z_t_val_dev
                    )
                    sw_tc = (
                        mdev.swap_y2z_t_col_dev
                        if ax == 1
                        else mdev.swap_x2z_t_col_dev
                    )
                    evt = launch_2d(
                        _sparse_acc_sched,
                        queue,
                        tf,
                        n_modes,
                        n_b,
                        spec_3,
                        {
                            "inp": loc_rot,
                            "w_val": sw_tv,
                            "w_col": sw_tc,
                            "scale": one,
                            "out": loc_list[i],
                        },
                        wait_for=[evt],
                    )

            del d_pos0_out, d_neg0_out
            if is_bih:
                del d_pos1_out, d_neg1_out

        # Per-cone analytic monopole constants (2D Stokeslet / Elasticity)
        b_norm_sq = float(ops.monopole_b_norm) ** 2
        for c_id, m_mat in enumerate(vtbl.monopole_const_by_cone):
            csr_c = plan_lv.direct_cones[c_id]
            if csr_c.n_pairs == 0 or csr_c.pair_sbox_rows is None:
                continue
            for i in range(self.n_out):
                for j in range(self.n_src):
                    mc = float(m_mat[i, j])
                    if abs(mc) <= 0.0:
                        continue
                    const_sc = dt.type(vtbl.global_scale * mc * b_norm_sq)
                    evt = launch_1d(
                        taylor_biharmonic_monopole_csr_schedule,
                        queue,
                        tf,
                        spec_3,
                        {
                            "mpole": mp_list[j],
                            "pair_sbox": csr_c.pair_sbox_rows,
                            "zero_mode": mdev.zero_mode_dev,
                            "const_scale": const_sc,
                            "loc": loc_list[i],
                        },
                        wait_for=[evt],
                    )

        del rot_tmp, loc_rot, f_buf, f_loc, c_pos0_l, c_neg0_l
        if is_bih:
            del c_pos1_l, c_neg1_l
        for arr in loc_list:
            arr.add_event(evt)
        return evt

    def _run_level_vec_m2l_native_c(
        self,
        level: int,
        mp_list: Sequence[np.ndarray],
        loc_list: Sequence[np.ndarray],
    ) -> None:
        """Run shared-``T2E``/``E2E`` vector lifted M2L on Native-C AVX-512."""
        from volumential.fmm.taylor_m2l._native_c import (
            _bih_monopole_knl,
            _e2e_bih_sep_knl,
            _e2e_merge_knl,
            _e2e_split_y_knl,
            _e2e_split_z_knl,
            _e2t_azimuthal_knl,
            _e2t_radial_knl,
            _mirror_level_m2l_plan,
            _run_sep_e2e_csr_native_c,
            _sparse_apply_knl,
            _t2e_azimuthal_knl,
            _t2e_radial_knl,
        )

        plan_lv_dev = self._anchor._get_m2l_level_plan(level)
        plan_lv = _mirror_level_m2l_plan(self.queue, plan_lv_dev)
        if not plan_lv.has_work or plan_lv.n_src_lev == 0:
            return
        assert plan_lv.monomial_ops is not None
        mh = plan_lv.monomial_ops
        ops = mh.ops
        vtbl = self._get_vec_tables(level)
        dt = np.dtype(mh.work_dtype)
        dt_str = dt.str
        n_b = plan_lv.n_src_lev
        n_modes = self.n_modes
        n_gamma = ops.n_gamma
        n_m = ops.n_m
        n_ch_p = 2 * n_m
        n_rad = ops.n_rad_slots
        n_lam = ops.rule.n_lam
        n_f = n_gamma * n_rad * n_ch_p
        is_bih = self.n_channels == 2
        one = 1.0
        g_scale = float(vtbl.global_scale)
        sp = self._nc_scratch

        sparse_ow = _sparse_apply_knl(dt_str, False)
        sparse_acc = _sparse_apply_knl(dt_str, True)
        t2e_rad = _t2e_radial_knl(dt_str, is_bih)
        t2e_az = _t2e_azimuthal_knl(dt_str)
        e2t_az = _e2t_azimuthal_knl(dt_str)
        e2t_rad = _e2t_radial_knl(dt_str, is_bih)

        rot_tmp = sp.get("vec_rot_tmp", (n_b, n_modes), dt)
        loc_rot = sp.get("vec_loc_rot", (n_b, n_modes), dt)
        f_buf = sp.get("vec_f_buf", (n_b, n_f), dt)
        f_loc = sp.get("vec_f_loc", (n_b, n_f), dt)
        f_buf_4d = f_buf.reshape((n_b, n_gamma, n_rad, n_ch_p))
        f_loc_5d = f_loc.reshape((n_b, n_gamma, n_rad, 2, n_m))

        c_pos0_l = [
            sp.get(f"vec_cp0_{j}", (n_b, n_lam, n_ch_p), dt)
            for j in range(self.n_src)
        ]
        c_neg0_l = [
            sp.get(f"vec_cn0_{j}", (n_b, n_lam, n_ch_p), dt)
            for j in range(self.n_src)
        ]
        c_pos1_l = (
            [
                sp.get(f"vec_cp1_{j}", (n_b, n_lam, n_ch_p), dt)
                for j in range(self.n_src)
            ]
            if is_bih
            else None
        )
        c_neg1_l = (
            [
                sp.get(f"vec_cn1_{j}", (n_b, n_lam, n_ch_p), dt)
                for j in range(self.n_src)
            ]
            if is_bih
            else None
        )

        for ax in range(self.dim):
            cone_pos = 2 * ax
            cone_neg = 2 * ax + 1
            has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
            has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
            if not has_pos and not has_neg:
                continue

            for j in range(self.n_src):
                if ax == 0:
                    mp_frame = mp_list[j]
                else:
                    sw_v = mh.swap_z2y_val if ax == 1 else mh.swap_z2x_val
                    sw_c = mh.swap_z2y_col if ax == 1 else mh.swap_z2x_col
                    sparse_ow(
                        inp=mp_list[j],
                        w_val=sw_v,
                        w_col=sw_c,
                        scale=one,
                        out=rot_tmp,
                    )
                    mp_frame = rot_tmp
                sparse_ow(
                    inp=mp_frame,
                    w_val=mh.c2f_val,
                    w_col=mh.c2f_col,
                    scale=one,
                    out=f_buf,
                )
                if not is_bih:
                    t2e_rad(
                        f_buf=f_buf_4d,
                        lam_pows=mh.lam_pows,
                        s_rho=mh.s_rho,
                        ch_bits_lsb=mh.ch_bits_lsb,
                        c_pos=c_pos0_l[j],
                        c_neg=c_neg0_l[j],
                    )
                else:
                    assert c_pos1_l is not None and c_neg1_l is not None
                    t2e_rad(
                        f_buf=f_buf_4d,
                        lam_pows=mh.lam_pows,
                        s_rho=mh.s_rho,
                        ch_bits_lsb=mh.ch_bits_lsb,
                        c_pos0=c_pos0_l[j],
                        c_neg0=c_neg0_l[j],
                        c_pos1=c_pos1_l[j],
                        c_neg1=c_neg1_l[j],
                    )

            n_exp_ax = ops.rule.mode_counts_by_axis[ax]
            w0_re = sp.get("vec_w0_re", (n_b, n_exp_ax), dt)
            w0_im = sp.get("vec_w0_im", (n_b, n_exp_ax), dt)
            v0_re_src = sp.get("vec_v0_re_src", (self.n_src, n_b, n_exp_ax), dt)
            v0_im_src = sp.get("vec_v0_im_src", (self.n_src, n_b, n_exp_ax), dt)
            o0_re_out = sp.get("vec_o0_re_out", (self.n_out, n_b, n_exp_ax), dt)
            o0_im_out = sp.get("vec_o0_im_out", (self.n_out, n_b, n_exp_ax), dt)
            if is_bih:
                w1_re: np.ndarray | None = sp.get("vec_w1_re", (n_b, n_exp_ax), dt)
                w1_im: np.ndarray | None = sp.get("vec_w1_im", (n_b, n_exp_ax), dt)
                v1_re_src: np.ndarray | None = sp.get(
                    "vec_v1_re_src", (self.n_src, n_b, n_exp_ax), dt
                )
                v1_im_src: np.ndarray | None = sp.get(
                    "vec_v1_im_src", (self.n_src, n_b, n_exp_ax), dt
                )
                o1_re_out: np.ndarray | None = sp.get(
                    "vec_o1_re_out", (self.n_out, n_b, n_exp_ax), dt
                )
                o1_im_out: np.ndarray | None = sp.get(
                    "vec_o1_im_out", (self.n_out, n_b, n_exp_ax), dt
                )
            else:
                w1_re = w1_im = v1_re_src = v1_im_src = o1_re_out = o1_im_out = None

            d_pos0_out = [
                sp.get(f"vec_dp0_{i}", (n_b, 2, n_lam, n_m), dt)
                for i in range(self.n_out)
            ]
            d_neg0_out = [
                sp.get(f"vec_dn0_{i}", (n_b, 2, n_lam, n_m), dt)
                for i in range(self.n_out)
            ]
            d_pos1_out = (
                [
                    sp.get(f"vec_dp1_{i}", (n_b, 2, n_lam, n_m), dt)
                    for i in range(self.n_out)
                ]
                if is_bih
                else None
            )
            d_neg1_out = (
                [
                    sp.get(f"vec_dn1_{i}", (n_b, 2, n_lam, n_m), dt)
                    for i in range(self.n_out)
                ]
                if is_bih
                else None
            )

            for cone_id, c0_list, c1_list, d0_list, d1_list, is_active in (
                (cone_pos, c_pos0_l, c_pos1_l, d_pos0_out, d_pos1_out, has_pos),
                (cone_neg, c_neg0_l, c_neg1_l, d_neg0_out, d_neg1_out, has_neg),
            ):
                if not is_active:
                    for i in range(self.n_out):
                        zero_array_native_c(d0_list[i])
                        if is_bih and d1_list is not None:
                            zero_array_native_c(d1_list[i])
                    continue

                for j in range(self.n_src):
                    v0r_j = v0_re_src[j]
                    v0i_j = v0_im_src[j]
                    t2e_az(
                        c_flat=c0_list[j],
                        ring_of_mode=mh.ring_of_mode[ax],
                        az_re_t=mh.az_t2e_re_t[ax],
                        az_im_t=mh.az_t2e_im_t[ax],
                        w_re=w0_re,
                        w_im=w0_im,
                    )
                    if is_bih:
                        assert (
                            c1_list is not None
                            and w1_re is not None
                            and w1_im is not None
                            and v1_re_src is not None
                            and v1_im_src is not None
                        )
                        t2e_az(
                            c_flat=c1_list[j],
                            ring_of_mode=mh.ring_of_mode[ax],
                            az_re_t=mh.az_t2e_re_t[ax],
                            az_im_t=mh.az_t2e_im_t[ax],
                            w_re=w1_re,
                            w_im=w1_im,
                        )
                        csr_c = plan_lv.direct_cones[cone_id]
                        assert (
                            csr_c.pair_sbox_rows is not None
                            and csr_c.pair_cid_rows is not None
                        )
                        _e2e_bih_sep_knl(dt_str)(
                            w0_re=w0_re,
                            w0_im=w0_im,
                            w1_re=w1_re,
                            w1_im=w1_im,
                            f_dd_pow=mh.f_dd_pow[ax],
                            dec_pow=mh.dec_pow[ax],
                            u_re_pow=mh.u_re_pow[ax],
                            u_im_pow=mh.u_im_pow[ax],
                            v_re_pow=mh.v_re_pow[ax],
                            v_im_pow=mh.v_im_pow[ax],
                            cid_du_abs=mh.cid_du_abs[cone_id],
                            cid_du_sgn=mh.cid_du_sgn[cone_id],
                            cid_dv_abs=mh.cid_dv_abs[cone_id],
                            cid_dv_sgn=mh.cid_dv_sgn[cone_id],
                            cid_dd_idx=mh.cid_dd3[cone_id],
                            pair_sbox=csr_c.pair_sbox_rows,
                            pair_cid=csr_c.pair_cid_rows,
                            v0_re=v0r_j,
                            v0_im=v0i_j,
                            v1_re=v1_re_src[j],
                            v1_im=v1_im_src[j],
                        )
                    else:
                        ms_z = plan_lv.merge_z[cone_id] if cone_id < 2 else None
                        ms_y = (
                            plan_lv.merge_y[cone_id - 2]
                            if 2 <= cone_id < 4
                            else None
                        )
                        if ms_z is not None:
                            u_re = sp.get(
                                "vec_ms_u_re", (ms_z.n_src_slabs, n_exp_ax), dt
                            )
                            u_im = sp.get(
                                "vec_ms_u_im", (ms_z.n_src_slabs, n_exp_ax), dt
                            )
                            q_re = sp.get(
                                "vec_ms_q_re", (ms_z.n_tgt_slabs, n_exp_ax), dt
                            )
                            q_im = sp.get(
                                "vec_ms_q_im", (ms_z.n_tgt_slabs, n_exp_ax), dt
                            )
                            _e2e_merge_knl(dt_str)(
                                w_re=w0_re,
                                w_im=w0_im,
                                slab_children=ms_z.src_children,
                                slab_valid=ms_z.src_valid,
                                sh_re=ms_z.merge_re,
                                sh_im=ms_z.merge_im,
                                u_re=u_re,
                                u_im=u_im,
                            )
                            _run_sep_e2e_csr_native_c(
                                u_re,
                                u_im,
                                mh.dec_pow[ax],
                                mh.u_re_pow[ax],
                                mh.u_im_pow[ax],
                                mh.v_re_pow[ax],
                                mh.v_im_pow[ax],
                                ms_z.slab_du_abs,
                                ms_z.slab_du_sgn,
                                ms_z.slab_dv_abs,
                                ms_z.slab_dv_sgn,
                                ms_z.slab_dd3,
                                ms_z.slab_sbox_rows,
                                ms_z.slab_cid_rows,
                                q_re,
                                q_im,
                                use_fp16_storage=False,
                            )
                            _e2e_split_z_knl(dt_str)(
                                q_re=q_re,
                                q_im=q_im,
                                tgt_slab0=ms_z.tgt_slab0,
                                tgt_slab1=ms_z.tgt_slab1,
                                tgt_has1=ms_z.tgt_has1,
                                tgt_use_decay0=ms_z.tgt_use_decay0,
                                tgt_xy_id=ms_z.tgt_xy_id,
                                decay_one=ms_z.decay_one,
                                xy_re=ms_z.split_xy_re,
                                xy_im=ms_z.split_xy_im,
                                v_re=v0r_j,
                                v_im=v0i_j,
                            )
                        elif ms_y is not None:
                            u_re = sp.get(
                                "vec_ms_u_re", (ms_y.n_src_slabs, n_exp_ax), dt
                            )
                            u_im = sp.get(
                                "vec_ms_u_im", (ms_y.n_src_slabs, n_exp_ax), dt
                            )
                            q_re = sp.get(
                                "vec_ms_q_re", (ms_y.n_tgt_slabs, n_exp_ax), dt
                            )
                            q_im = sp.get(
                                "vec_ms_q_im", (ms_y.n_tgt_slabs, n_exp_ax), dt
                            )
                            _e2e_merge_knl(dt_str)(
                                w_re=w0_re,
                                w_im=w0_im,
                                slab_children=ms_y.src_children,
                                slab_valid=ms_y.src_valid,
                                sh_re=ms_y.merge_re,
                                sh_im=ms_y.merge_im,
                                u_re=u_re,
                                u_im=u_im,
                            )
                            _run_sep_e2e_csr_native_c(
                                u_re,
                                u_im,
                                mh.dec_pow[ax],
                                mh.u_re_pow[ax],
                                mh.u_im_pow[ax],
                                mh.v_re_pow[ax],
                                mh.v_im_pow[ax],
                                ms_y.slab_du_abs,
                                ms_y.slab_du_sgn,
                                ms_y.slab_dv_abs,
                                ms_y.slab_dv_sgn,
                                ms_y.slab_dd3,
                                ms_y.slab_sbox_rows,
                                ms_y.slab_cid_rows,
                                q_re,
                                q_im,
                                use_fp16_storage=False,
                            )
                            _e2e_split_y_knl(dt_str)(
                                q_re=q_re,
                                q_im=q_im,
                                tgt_slab=ms_y.tgt_slab,
                                tgt_x_id=ms_y.tgt_x_id,
                                x_re=ms_y.split_x_re,
                                x_im=ms_y.split_x_im,
                                v_re=v0r_j,
                                v_im=v0i_j,
                            )
                        else:
                            csr_c = plan_lv.direct_cones[cone_id]
                            assert (
                                csr_c.pair_sbox_rows is not None
                                and csr_c.pair_cid_rows is not None
                            )
                            _run_sep_e2e_csr_native_c(
                                w0_re,
                                w0_im,
                                mh.dec_pow[ax],
                                mh.u_re_pow[ax],
                                mh.u_im_pow[ax],
                                mh.v_re_pow[ax],
                                mh.v_im_pow[ax],
                                mh.cid_du_abs[cone_id],
                                mh.cid_du_sgn[cone_id],
                                mh.cid_dv_abs[cone_id],
                                mh.cid_dv_sgn[cone_id],
                                mh.cid_dd3[cone_id],
                                csr_c.pair_sbox_rows,
                                csr_c.pair_cid_rows,
                                v0r_j,
                                v0i_j,
                                use_fp16_storage=False,
                            )

                # ONE vectorized lifting contraction across all (i, j)
                if not is_bih:
                    _lift_1ch_vec_c_knl(dt_str)(
                        v_re=v0_re_src,
                        v_im=v0_im_src,
                        sym_re=vtbl.s00_re_host[cone_id],
                        sym_im=vtbl.s00_im_host[cone_id],
                        out_re=o0_re_out,
                        out_im=o0_im_out,
                    )
                else:
                    assert (
                        v1_re_src is not None
                        and v1_im_src is not None
                        and o1_re_out is not None
                        and o1_im_out is not None
                    )
                    s01r = vtbl.s01_re_host[cone_id]
                    s01i = vtbl.s01_im_host[cone_id]
                    s11r = vtbl.s11_re_host[cone_id]
                    s11i = vtbl.s11_im_host[cone_id]
                    assert (
                        s01r is not None
                        and s01i is not None
                        and s11r is not None
                        and s11i is not None
                    )
                    _lift_2ch_vec_c_knl(dt_str)(
                        v0_re=v0_re_src,
                        v0_im=v0_im_src,
                        v1_re=v1_re_src,
                        v1_im=v1_im_src,
                        s00_re=vtbl.s00_re_host[cone_id],
                        s00_im=vtbl.s00_im_host[cone_id],
                        s01_re=s01r,
                        s01_im=s01i,
                        s11_re=s11r,
                        s11_im=s11i,
                        o0_re=o0_re_out,
                        o0_im=o0_im_out,
                        o1_re=o1_re_out,
                        o1_im=o1_im_out,
                    )

                for i in range(self.n_out):
                    e2t_az(
                        v_re=o0_re_out[i],
                        v_im=o0_im_out[i],
                        ring_mode_idx=mh.ring_mode_rows[ax],
                        az_cos_re=mh.az_e2t_cos_re[ax],
                        az_cos_im=mh.az_e2t_cos_im[ax],
                        az_sin_re=mh.az_e2t_sin_re[ax],
                        az_sin_im=mh.az_e2t_sin_im[ax],
                        d_out=d0_list[i],
                    )
                    if is_bih:
                        assert (
                            o1_re_out is not None
                            and o1_im_out is not None
                            and d1_list is not None
                        )
                        e2t_az(
                            v_re=o1_re_out[i],
                            v_im=o1_im_out[i],
                            ring_mode_idx=mh.ring_mode_rows[ax],
                            az_cos_re=mh.az_e2t_cos_re[ax],
                            az_cos_im=mh.az_e2t_cos_im[ax],
                            az_sin_re=mh.az_e2t_sin_re[ax],
                            az_sin_im=mh.az_e2t_sin_im[ax],
                            d_out=d1_list[i],
                        )

            for i in range(self.n_out):
                if not is_bih:
                    e2t_rad(
                        d_pos=d_pos0_out[i],
                        d_neg=d_neg0_out[i],
                        lam_pows=mh.lam_pows,
                        s_rho=mh.s_rho,
                        m_bits_lsb=mh.m_bits_lsb,
                        r_valid_m=mh.r_valid_m,
                        f_loc=f_loc_5d,
                    )
                else:
                    assert d_pos1_out is not None and d_neg1_out is not None
                    e2t_rad(
                        d_pos0=d_pos0_out[i],
                        d_neg0=d_neg0_out[i],
                        d_pos1=d_pos1_out[i],
                        d_neg1=d_neg1_out[i],
                        lam_pows=mh.lam_pows,
                        s_rho=mh.s_rho,
                        m_bits_lsb=mh.m_bits_lsb,
                        r_valid_m=mh.r_valid_m,
                        f_loc=f_loc_5d,
                    )
                if ax == 0:
                    sparse_acc(
                        inp=f_loc,
                        w_val=mh.f2c_val,
                        w_col=mh.f2c_col,
                        scale=g_scale,
                        out=loc_list[i],
                    )
                else:
                    sparse_ow(
                        inp=f_loc,
                        w_val=mh.f2c_val,
                        w_col=mh.f2c_col,
                        scale=g_scale,
                        out=loc_rot,
                    )
                    sw_tv = (
                        mh.swap_y2z_t_val if ax == 1 else mh.swap_x2z_t_val
                    )
                    sw_tc = (
                        mh.swap_y2z_t_col if ax == 1 else mh.swap_x2z_t_col
                    )
                    sparse_acc(
                        inp=loc_rot,
                        w_val=sw_tv,
                        w_col=sw_tc,
                        scale=one,
                        out=loc_list[i],
                    )

        b_norm_sq = float(ops.monopole_b_norm) ** 2
        mono_knl = _bih_monopole_knl(dt_str)
        for c_id, m_mat in enumerate(vtbl.monopole_const_by_cone):
            csr_c = plan_lv.direct_cones[c_id]
            if csr_c.n_pairs == 0 or csr_c.pair_sbox_rows is None:
                continue
            for i in range(self.n_out):
                for j in range(self.n_src):
                    mc = float(m_mat[i, j])
                    if abs(mc) <= 0.0:
                        continue
                    const_sc = float(vtbl.global_scale * mc * b_norm_sq)
                    mono_knl(
                        mpole=mp_list[j],
                        pair_sbox=csr_c.pair_sbox_rows,
                        zero_mode=mh.zero_mode,
                        const_scale=const_sc,
                        loc=loc_list[i],
                    )

    def solve_far_field(
        self,
        source_weights: Sequence[Any],
        *,
        timing_out: dict[str, float] | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Evaluate the full far-field vector/tensor potential (List 2 + 3 + 4)
        sharing ONE scalar ``T2E``/``E2E`` pass per source component.

        Parameters
        ----------
        source_weights:
            Sequence of length ``n_src`` of quadrature-weighted source arrays
            (in user order, matching ``tree.nsources``).
        timing_out:
            Optional dictionary populated with stage timings in seconds.

        Returns
        -------
        tuple of :class:`numpy.ndarray`
            ``n_out`` host arrays of far-field potentials in user target order.
        """
        if len(source_weights) != self.n_src:
            raise ValueError(
                f"expected {self.n_src} source weight arrays, got "
                f"{len(source_weights)}"
            )
        w = self._anchor
        trav = w.traversal
        t_total = time.perf_counter()

        # 1. Reorder source weights and run P2M + M2M once per source j
        t_up = time.perf_counter()
        sw_tree: list[Any] = []
        mpoles_src: list[Any] = []
        for j in range(self.n_src):
            sw_j = source_weights[j]
            if not self._use_native_c and not isinstance(sw_j, cla.Array):
                sw_j = cla.to_device(
                    self.queue, np.ascontiguousarray(sw_j, dtype=self.dtype)
                )
            elif self._use_native_c and isinstance(sw_j, cla.Array):
                sw_j = np.ascontiguousarray(
                    to_host(self.queue, sw_j), dtype=self.dtype
                )
            elif self._use_native_c:
                sw_j = np.ascontiguousarray(sw_j, dtype=self.dtype)
            sw_ordered = w.reorder_sources(sw_j)
            sw_tree.append(sw_ordered)
            mp_j, _ = w.form_multipoles(
                trav.level_start_source_box_nrs,
                trav.source_boxes,
                (sw_ordered,),
            )
            mp_j, _ = w.coarsen_multipoles(
                trav.level_start_source_parent_box_nrs,
                trav.source_parent_boxes,
                mp_j,
            )
            mpoles_src.append(mp_j)
        if not self._use_native_c:
            self.queue.finish()
        t_up_s = time.perf_counter() - t_up

        # 2. Shared-T2E/E2E Vector Lifted List-2 M2L across all levels
        t_m2l = time.perf_counter()
        locals_out = [w.local_expansion_zeros() for _ in range(self.n_out)]
        lstarts = trav._structural_host[
            "level_start_target_or_target_parent_box_nrs"
        ]
        if self._use_native_c:
            for lev in range(2, self.nlevels):
                if int(lstarts[lev + 1]) <= int(lstarts[lev]):
                    continue
                self._run_level_vec_m2l_native_c(
                    lev,
                    [mpoles_src[j][lev] for j in range(self.n_src)],
                    [locals_out[i][lev] for i in range(self.n_out)],
                )
        else:
            evt = cl.enqueue_marker(self.queue)
            for lev in range(2, self.nlevels):
                if int(lstarts[lev + 1]) <= int(lstarts[lev]):
                    continue
                evt = self._run_level_vec_m2l_opencl(
                    lev,
                    [mpoles_src[j][lev] for j in range(self.n_src)],
                    [locals_out[i][lev] for i in range(self.n_out)],
                    [evt],
                )
            evt.wait()
            w._mem_pool.free_held()
        t_m2l_s = time.perf_counter() - t_m2l

        # 3. Adaptive List 4 (P2L) and List 3 (M2P) if tree has non-empty lists
        l3_pairs = w.native_plan.traversal_plan.query_list3_pairs(queue=None)
        l4_pairs = w.native_plan.traversal_plan.query_list4_pairs(queue=None)
        has_l3 = int(l3_pairs[0].size) > 0
        has_l4 = int(l4_pairs[0].size) > 0

        if has_l4:
            for i in range(self.n_out):
                for j in range(self.n_src):
                    eng_ij = self._get_comp_engine(i, j)
                    loc_l4, _ = eng_ij.form_locals(
                        trav.level_start_target_or_target_parent_box_nrs,
                        trav.target_or_target_parent_boxes,
                        trav.from_sep_bigger_starts,
                        trav.from_sep_bigger_lists,
                        (sw_tree[j],),
                    )
                    locals_out[i] += loc_l4

        # 4. Downward L2L + L2P once per output component i (+ List 3 if any)
        t_dn = time.perf_counter()
        results: list[np.ndarray] = []
        for i in range(self.n_out):
            loc_i, _ = w.refine_locals(
                trav.level_start_target_or_target_parent_box_nrs,
                trav.target_or_target_parent_boxes,
                locals_out[i],
            )
            pot_i, _ = w.eval_locals(
                trav.level_start_target_box_nrs,
                trav.target_boxes,
                loc_i,
            )
            pot_arr = pot_i[0]
            if has_l3:
                for j in range(self.n_src):
                    eng_ij = self._get_comp_engine(i, j)
                    p3_ij, _ = eng_ij.eval_multipoles(
                        trav.target_boxes_sep_smaller_by_source_level,
                        trav.from_sep_smaller_by_level,
                        mpoles_src[j],
                    )
                    pot_arr = pot_arr + p3_ij[0]
            pot_user = w.reorder_potentials(pot_arr)
            if isinstance(pot_user, cla.Array):
                results.append(
                    np.ascontiguousarray(to_host(self.queue, pot_user))
                )
            else:
                results.append(np.ascontiguousarray(pot_user))
        if not self._use_native_c:
            self.queue.finish()
        t_dn_s = time.perf_counter() - t_dn

        if timing_out is not None:
            timing_out["upward_s"] = t_up_s
            timing_out["m2l_s"] = t_m2l_s
            timing_out["downward_s"] = t_dn_s
            timing_out["total_s"] = time.perf_counter() - t_total

        return tuple(results)


def make_stokeslet_vector_solver(
    queue: cl.CommandQueue,
    tree_or_plan: Any,
    *,
    quad_order: int,
    dim: int,
    mu: float = 1.0,
    config: Any | None = None,
    dtype: Any = np.float64,
) -> VectorLiftedTaylorM2LEngine:
    """Create a shared-``T2E``/``E2E`` 2D or 3D vector Stokeslet solver."""
    import sumpy.kernel as sk

    d = int(dim)
    stokes_cls = (
        sk.StokesletComponentKernel
        if hasattr(sk, "StokesletComponentKernel")
        else sk.StokesletKernel
    )
    k_grid = tuple(
        tuple(stokes_cls(d, i, j) for j in range(d)) for i in range(d)
    )
    s_grid = tuple(
        tuple(lifting_spec_stokeslet(d, i, j, mu=mu) for j in range(d))
        for i in range(d)
    )
    return VectorLiftedTaylorM2LEngine(
        queue,
        tree_or_plan,
        quad_order=quad_order,
        kernels_grid=k_grid,
        specs_grid=s_grid,
        config=config,
        dtype=dtype,
        kernel_extra_kwargs={"mu": float(mu)},
    )


def make_kelvin_vector_solver(
    queue: cl.CommandQueue,
    tree_or_plan: Any,
    *,
    quad_order: int,
    dim: int,
    mu: float = 1.0,
    nu: float = 0.25,
    config: Any | None = None,
    dtype: Any = np.float64,
) -> VectorLiftedTaylorM2LEngine:
    """Create a shared-``T2E``/``E2E`` 2D or 3D Kelvin elasticity solver."""
    import sumpy.kernel as sk

    d = int(dim)
    elas_cls = (
        sk.ElasticityComponentKernel
        if hasattr(sk, "ElasticityComponentKernel")
        else sk.ElasticityKernel
    )
    k_grid = tuple(
        tuple(elas_cls(d, i, j) for j in range(d)) for i in range(d)
    )
    s_grid = tuple(
        tuple(
            lifting_spec_kelvin_elasticity(d, i, j, mu=mu, nu=nu)
            for j in range(d)
        )
        for i in range(d)
    )
    return VectorLiftedTaylorM2LEngine(
        queue,
        tree_or_plan,
        quad_order=quad_order,
        kernels_grid=k_grid,
        specs_grid=s_grid,
        config=config,
        dtype=dtype,
        kernel_extra_kwargs={"mu": float(mu), "nu": float(nu)},
    )


def make_laplace_gradient_solver(
    queue: cl.CommandQueue,
    tree_or_plan: Any,
    *,
    quad_order: int,
    dim: int,
    config: Any | None = None,
    dtype: Any = np.float64,
) -> VectorLiftedTaylorM2LEngine:
    """Create a shared-``T2E``/``E2E`` 2D or 3D Laplace gradient solver
    computing :math:`\\nabla G_{\\text{Lap}}` with ONE scalar ``T2E``/``E2E``."""
    import sumpy.kernel as sk

    d = int(dim)
    base = sk.LaplaceKernel(d)
    grad_ops = diff_op_gradient(d)
    k_grid = tuple((sk.AxisTargetDerivative(i, base),) for i in range(d))
    s_grid = tuple(
        (lifting_spec_from_diff_op(grad_ops[i], base_kind="laplace"),)
        for i in range(d)
    )
    return VectorLiftedTaylorM2LEngine(
        queue,
        tree_or_plan,
        quad_order=quad_order,
        kernels_grid=k_grid,
        specs_grid=s_grid,
        config=config,
        dtype=dtype,
    )


def make_laplace_hessian_solver(
    queue: cl.CommandQueue,
    tree_or_plan: Any,
    *,
    quad_order: int,
    dim: int,
    config: Any | None = None,
    dtype: Any = np.float64,
) -> VectorLiftedTaylorM2LEngine:
    """Create a shared-``T2E``/``E2E`` 2D or 3D Laplace Hessian solver
    computing all unique :math:`\\partial_i\\partial_j G_{\\text{Lap}}`
    (:math:`i \\le j`) with ONE scalar ``T2E``/``E2E``."""
    import sumpy.kernel as sk

    d = int(dim)
    base = sk.LaplaceKernel(d)
    hess_ops = diff_op_hessian(d)
    pairs = [(i, j) for i in range(d) for j in range(i, d)]
    k_grid = tuple(
        (sk.AxisTargetDerivative(i, sk.AxisTargetDerivative(j, base)),)
        for i, j in pairs
    )
    s_grid = tuple(
        (lifting_spec_from_diff_op(hess_ops[i][j], base_kind="laplace"),)
        for i, j in pairs
    )
    return VectorLiftedTaylorM2LEngine(
        queue,
        tree_or_plan,
        quad_order=quad_order,
        kernels_grid=k_grid,
        specs_grid=s_grid,
        config=config,
        dtype=dtype,
    )


def clear_lifting_compiled_cache() -> None:
    """Release all cached lifting schedules and Native-C binaries."""
    clear_lifting_native_c_cache()
    with contextlib.suppress(Exception):
        taylor_exp_lift_1ch_schedule.cache_clear()
        taylor_exp_lift_2ch_schedule.cache_clear()
        _lift_1ch_acc_sched.cache_clear()
        _lift_2ch_acc_sched.cache_clear()
        taylor_exp_lift_1ch_vec_schedule.cache_clear()
        taylor_exp_lift_2ch_vec_schedule.cache_clear()


__all__ = [
    "ConeLiftingSymbol",
    "LiftedKernel",
    "MonomialLiftingDeviceOps",
    "PlaneWaveLiftingSpec",
    "SymbolicDiffOp",
    "VectorLiftedTaylorM2LEngine",
    "all_lifting_native_c_schedules",
    "apply_cone_lifting_native_c",
    "apply_cone_lifting_opencl",
    "apply_cone_monopole_native_c",
    "apply_cone_monopole_opencl",
    "build_biharmonic_smooth_radial_nodes",
    "clear_lifting_compiled_cache",
    "clear_lifting_native_c_cache",
    "diff_op_gradient",
    "diff_op_hessian",
    "diff_op_identity",
    "diff_op_kelvin_biharmonic",
    "diff_op_laplacian",
    "diff_op_partial",
    "diff_op_stokeslet_biharmonic",
    "diff_op_stresslet_biharmonic",
    "lifting_spec_from_diff_op",
    "lifting_spec_kelvin_elasticity",
    "lifting_spec_stokeslet",
    "lifting_spec_stresslet",
    "make_kelvin_vector_solver",
    "make_laplace_gradient_solver",
    "make_laplace_hessian_solver",
    "make_stokeslet_vector_solver",
    "resolve_lifting_spec",
    "taylor_exp_lift_1ch_kernel",
    "taylor_exp_lift_1ch_schedule",
    "taylor_exp_lift_1ch_vec_kernel",
    "taylor_exp_lift_1ch_vec_schedule",
    "taylor_exp_lift_2ch_kernel",
    "taylor_exp_lift_2ch_schedule",
    "taylor_exp_lift_2ch_vec_kernel",
    "taylor_exp_lift_2ch_vec_schedule",
    "upload_monomial_lifting_ops",
]
