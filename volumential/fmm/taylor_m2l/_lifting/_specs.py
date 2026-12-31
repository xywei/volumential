# SPDX-License-Identifier: MIT
"""Differential operator algebra, plane-wave lifting symbols, and spec builders."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss


@dataclass(frozen=True)
class SymbolicDiffOp:
    """Immutable constant-coefficient differential operator in 2D or 3D."""

    dim: int
    terms: tuple[tuple[tuple[int, ...], float], ...]

    def __post_init__(self) -> None:
        d = int(self.dim)
        if d not in (2, 3):
            raise ValueError(f"SymbolicDiffOp requires dim in (2, 3), got {d!r}")
        acc: dict[tuple[int, ...], float] = {}
        for alpha, coeff in self.terms:
            if len(alpha) != d or any(int(a) < 0 for a in alpha):
                raise ValueError(f"invalid multi-index {alpha!r} for dim={d}")
            k = tuple(int(a) for a in alpha)
            acc[k] = acc.get(k, 0.0) + float(coeff)
        canon = tuple(sorted(((k, v) for k, v in acc.items() if v != 0.0),
                             key=lambda kv: (sum(kv[0]), kv[0])))
        object.__setattr__(self, "dim", d)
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
        return not self.terms

    def __add__(self, other: SymbolicDiffOp) -> SymbolicDiffOp:
        if self.dim != other.dim:
            raise ValueError(f"dim mismatch: {self.dim} vs {other.dim}")
        return SymbolicDiffOp(self.dim, (*self.terms, *other.terms))

    def __sub__(self, other: SymbolicDiffOp) -> SymbolicDiffOp:
        return self + ((-1.0) * other)

    def __neg__(self) -> SymbolicDiffOp:
        return (-1.0) * self

    def __mul__(self, scalar: float) -> SymbolicDiffOp:
        sc = float(scalar)
        return SymbolicDiffOp(self.dim, tuple((a, sc * c) for a, c in self.terms))

    def __rmul__(self, scalar: float) -> SymbolicDiffOp:
        return self.__mul__(scalar)

    def __matmul__(self, other: SymbolicDiffOp) -> SymbolicDiffOp:
        if self.dim != other.dim:
            raise ValueError(f"dim mismatch: {self.dim} vs {other.dim}")
        return SymbolicDiffOp(self.dim, tuple(
            (tuple(x + y for x, y in zip(a1, a2, strict=True)), c1 * c2)
            for a1, c1 in self.terms for a2, c2 in other.terms
        ))

    def diff(self, axis: int, order: int = 1) -> SymbolicDiffOp:
        """Compose with :math:`\\partial_{\\text{axis}}^{\\text{order}}`."""
        return diff_op_partial(self.dim, axis, order) @ self

    def apply_to_sympy_expr(self, expr: Any, coords: Sequence[Any]) -> Any:
        """Apply :math:`D(\\nabla)` symbolically to a SymPy expression."""
        import sympy as sp

        tot: Any = sp.Integer(0)
        for alpha, coeff in self.terms:
            cur = expr
            for ax, deg in enumerate(alpha):
                cur = sp.diff(cur, coords[ax], deg) if deg > 0 else cur
            tot = tot + float(coeff) * cur
        return tot


def diff_op_identity(dim: int) -> SymbolicDiffOp:
    """Return the identity differential operator :math:`I` in *dim* dimensions."""
    return SymbolicDiffOp(int(dim), (((0,) * int(dim), 1.0),))


def diff_op_partial(dim: int, axis: int, order: int = 1) -> SymbolicDiffOp:
    """Return :math:`\\partial_{\\text{axis}}^{\\text{order}}` in *dim*."""
    d, ax, deg = int(dim), int(axis), int(order)
    if not (0 <= ax < d) or deg < 0:
        raise ValueError(f"invalid partial axis={ax}, order={deg} for dim={d}")
    al = tuple(deg if i == ax else 0 for i in range(d))
    return SymbolicDiffOp(d, ((al, 1.0),))


def diff_op_gradient(dim: int) -> tuple[SymbolicDiffOp, ...]:
    """Return the gradient operator tuple :math:`(\\partial_0, \\dots)`."""
    return tuple(diff_op_partial(int(dim), ax, 1) for ax in range(int(dim)))


def diff_op_hessian(dim: int) -> tuple[tuple[SymbolicDiffOp, ...], ...]:
    """Return the :math:`d \\times d` Hessian operator matrix."""
    g = diff_op_gradient(dim)
    return tuple(tuple(di @ dj for dj in g) for di in g)


def diff_op_laplacian(dim: int) -> SymbolicDiffOp:
    """Return the Laplacian operator :math:`\\Delta = \\sum_a \\partial_a^2`."""
    d = int(dim)
    ts = tuple((tuple(2 if j == i else 0 for j in range(d)), 1.0) for i in range(d))
    return SymbolicDiffOp(d, ts)


def diff_op_kelvin_biharmonic(
    dim: int, icomp: int, jcomp: int, *, nu: float = 0.25
) -> SymbolicDiffOp:
    """Return biharmonic Kelvin / Navier elasticity differential operator."""
    d, ic, jc, c = int(dim), int(icomp), int(jcomp), 1.0 / (2.0 * (1.0 - float(nu)))
    d_ij = diff_op_partial(d, ic, 1) @ diff_op_partial(d, jc, 1)
    return (diff_op_laplacian(d) - c * d_ij) if ic == jc else ((-c) * d_ij)


def diff_op_stokeslet_biharmonic(
    dim: int, icomp: int, jcomp: int
) -> SymbolicDiffOp:
    """Return biharmonic Stokeslet differential operator."""
    return diff_op_kelvin_biharmonic(dim, icomp, jcomp, nu=0.5)


def diff_op_stresslet_biharmonic(
    dim: int, icomp: int, jcomp: int, kcomp: int
) -> SymbolicDiffOp:
    """Return the 3rd-order biharmonic Stresslet differential operator."""
    d, ic, jc, kc = int(dim), int(icomp), int(jcomp), int(kcomp)
    di, dj, dk = (diff_op_partial(d, c, 1) for c in (ic, jc, kc))
    lap, op = diff_op_laplacian(d), di @ dj @ dk
    for eq, d_o in ((ic == jc, dk), (ic == kc, dj), (jc == kc, di)):
        op = op - 0.5 * (d_o @ lap) if eq else op
    return op


@dataclass(frozen=True)
class LiftedKernel:
    """Hashable wrapper applying a :class:`SymbolicDiffOp` to a base kernel."""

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
        return self.diff_op.apply_to_sympy_expr(
            self.base_kernel.postprocess_at_target(expr, dist_vec), dist_vec
        )


def _global_to_local_perm(dim: int, axis_pair: int) -> tuple[int, ...]:
    p = ((0, 1), (1, 0)) if dim == 2 else ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    return p[axis_pair]


def _mul_2ch(a: Any, b: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (a[0] * b[0], a[0] * b[1] + a[1] * b[2], a[2] * b[2])


def _local_deriv_1ch(
    d: int, la: int, s_c: float, ku: np.ndarray, kv: np.ndarray, s_dec: np.ndarray
) -> np.ndarray:
    v = -s_c * s_dec if la == d - 1 else 1j * (ku if la == 0 else kv)
    return v.astype(np.complex128)


def _local_deriv_2ch(
    d: int, la: int, s_c: float, ku: np.ndarray, kv: np.ndarray, lam: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = _local_deriv_1ch(d, la, s_c, ku, kv, lam)
    return v, (-v if la == d - 1 else np.zeros_like(v)), v


def _eval_diff_op_cone(
    diff_op: SymbolicDiffOp, cone_id: int, ku: np.ndarray, kv: np.ndarray,
    rad: np.ndarray, box_extent: float, ref_order: int, *, two_ch: bool,
) -> Any:
    d, s_c = diff_op.dim, 1.0 if cone_id % 2 == 0 else -1.0
    g2l, inv_b = _global_to_local_perm(d, cone_id // 2), 1.0 / float(box_extent)
    z, o = np.zeros_like(rad, np.complex128), np.ones_like(rad, np.complex128)
    fn: Any = _local_deriv_2ch if two_ch else _local_deriv_1ch
    d_loc: Any = tuple(fn(d, la, s_c, ku, kv, rad) for la in range(d))
    acc: Any = (z.copy(), z.copy(), z.copy()) if two_ch else z.copy()
    for alpha, coeff in diff_op.terms:
        deg = sum(alpha)
        sc = float(coeff) * (inv_b ** (deg - ref_order) if deg != ref_order else 1.0)
        if not two_ch:
            t = np.full_like(z, sc)
            for g_ax, pwr in enumerate(alpha):
                t = t * (d_loc[g2l[g_ax]] ** pwr) if pwr > 0 else t
            acc = acc + t
        else:
            cur: Any = (o.copy(), z.copy(), o.copy())
            for g_ax, pwr in enumerate(alpha):
                for _ in range(pwr):
                    cur = _mul_2ch(cur, d_loc[g2l[g_ax]])
            acc = tuple(a + sc * c for a, c in zip(acc, cur, strict=True))
    return acc


class ConeLiftingSymbol(SimpleNamespace):
    """Dimensionless plane-wave lifting symbol arrays for one directional cone."""

    @property
    def nbytes(self) -> int:
        """Total FP64 storage bytes of this cone symbol."""
        ks = ("s00_re", "s00_im", "s01_re", "s01_im", "s11_re", "s11_im")
        return int(sum(a.nbytes for k in ks if (a := getattr(self, k)) is not None))


def _pack_sym(
    mc: float, s00: np.ndarray,
    s01: np.ndarray | None = None, s11: np.ndarray | None = None,
) -> ConeLiftingSymbol:
    def _ro(a: np.ndarray) -> np.ndarray:
        out = np.ascontiguousarray(a, np.float64)
        out.setflags(write=False)
        return out

    return ConeLiftingSymbol(
        s00_re=_ro(np.real(s00)), s00_im=_ro(np.imag(s00)),
        s01_re=None if s01 is None else _ro(np.real(s01)),
        s01_im=None if s01 is None else _ro(np.imag(s01)),
        s11_re=None if s11 is None else _ro(np.real(s11)),
        s11_im=None if s11 is None else _ro(np.imag(s11)),
        monopole_const=float(mc),
    )


@dataclass(frozen=True)
class PlaneWaveLiftingSpec:
    """Complete specification for symbolic plane-wave lifting in ``monomial_exp``."""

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
            tc = self.tensor_comps
            return len(tc) == 2 and tc[0] == tc[1]
        op = self.diff_op
        hz = op is not None and any(sum(a) == 0 for a, _ in op.terms)
        return hz and (
            (self.mode_kind == "diff_op_1ch" and self.dim == 2
             and self.base_kind == "laplace")
            or (self.mode_kind == "diff_op_2ch_bih" and self.dim == 3)
        )

    @property
    def effective_tol_factor(self) -> float:
        """Quadrature tolerance tightening factor for derivative amplification."""
        if self.dim == 3 and self.base_kind == "laplace" and self.deriv_order >= 1:
            return 0.1 if self.deriv_order >= 2 else 0.5
        return 1.0

    def global_scale(self, box_extent: float) -> float:
        """Return physical prefactor at *box_extent* so cone symbols stay O(1)."""
        b, sc, mu = float(box_extent), float(self.scale), float(self.mu)
        nu, mk, p, d_o = float(self.nu), self.mode_kind, math.pi, self.deriv_order
        scales = {
            "stokeslet_3d": sc / (8.0 * p * mu * b),
            "elasticity_3d": sc / (8.0 * p * mu * b),
            "stresslet_3d": -sc / (4.0 * p * b * b),
            "stokeslet_2d": -sc / (4.0 * p * mu),
            "elasticity_2d": -sc / (8.0 * p * (1.0 - nu) * mu),
            "stresslet_2d": sc / (p * b),
            "diff_op_1ch": sc / ((2.0 if self.dim == 2 else 4.0 * b) * p * (b**d_o)),
            "diff_op_2ch_bih": (
                (1.0 if self.base_kind == "biharmonic_smooth" else -1.0)
                * sc * (b ** (1 - d_o)) / (8.0 * p)
            ),
        }
        if mk not in scales:
            raise ValueError(f"unknown mode_kind={mk!r}")
        return scales[mk]

    def eval_cone_symbol(
        self, rule: Any, cone_id: int, box_extent: float
    ) -> ConeLiftingSymbol:
        """Evaluate exact dimensionless plane-wave symbol arrays for *cone_id*."""
        ax, b, s_c = cone_id // 2, float(box_extent), 1.0 if cone_id % 2 == 0 else -1
        ku, kv, lam, s_dec = (
            np.asarray(getattr(rule, k)[ax], np.float64) for k in
            ("k_u_by_axis", "k_v_by_axis", "lam_mode_by_axis", "s_mode_by_axis")
        )
        mk, tc = self.mode_kind, self.tensor_comps
        if mk in ("stokeslet_3d", "elasticity_3d", "stresslet_3d"):
            op, ro = (
                (diff_op_stresslet_biharmonic(3, *tc), 3) if mk == "stresslet_3d"
                else (diff_op_stokeslet_biharmonic(3, *tc), 2)
                if mk == "stokeslet_3d"
                else (diff_op_kelvin_biharmonic(3, *tc, nu=self.nu), 2)
            )
            s = _eval_diff_op_cone(op, cone_id, ku, kv, lam, b, ro, two_ch=True)
            return _pack_sym(0.0, *(x / (lam * lam) for x in s))
        if mk in ("stokeslet_2d", "elasticity_2d"):
            nu_e = 0.5 if mk == "stokeslet_2d" else float(self.nu)
            li, lj = (_global_to_local_perm(2, ax)[c] for c in tc)
            ones = np.ones_like(lam, np.complex128)
            if li == lj:
                sgn, off = (1.0, 2.0) if li == 1 else (-1.0, 4.0)
                mc = (3.0 - 4.0 * nu_e) * (float(rule.bih_const_c) - math.log(b))
                return _pack_sym(
                    mc + (0.0 if li == 1 else 1.0),
                    sgn * ones, (off - 4.0 * nu_e) * ones, sgn * ones,
                )
            f = -1j * s_c
            return _pack_sym(0.0, f * ones, -f * ones, f * ones)
        if mk == "stresslet_2d":
            cw = sum(_global_to_local_perm(2, ax)[x] == 1 for x in tc)
            tbl = ((0.5j, -1.5j), (-0.5 * s_c, s_c), (-0.5j, 0.5j), (0.5 * s_c, 0.0))
            c0, c1 = tbl[cw]
            sc = lam.astype(np.complex128)
            return _pack_sym(0.0, c0 * sc, c1 * sc, c0 * sc)
        if mk in ("diff_op_1ch", "diff_op_2ch_bih"):
            assert self.diff_op is not None
            c0 = sum(c for a, c in self.diff_op.terms if sum(a) == 0)
            b_d = c0 * (b**self.deriv_order)
            if mk == "diff_op_1ch":
                s00 = _eval_diff_op_cone(
                    self.diff_op, cone_id, ku, kv, s_dec, b, self.deriv_order,
                    two_ch=False,
                )
                use_m = self.dim == 2 and self.base_kind == "laplace" and abs(c0) > 0
                mc = b_d * (float(rule.bih_const_c) - math.log(b)) if use_m else 0.0
                return _pack_sym(mc, s00)
            s = _eval_diff_op_cone(
                self.diff_op, cone_id, ku, kv, lam, b, self.deriv_order, two_ch=True
            )
            if self.base_kind == "biharmonic_smooth":
                return _pack_sym(0.0, *(x / (lam * lam) for x in s))
            return _pack_sym(b_d * float(rule.bih_const_c) if abs(c0) else 0.0, *s)
        raise ValueError(f"unknown mode_kind={mk!r}")


def _tensor_spec(
    name: str, dim: int, comps: tuple[int, ...], pfx: str, d_ord: int,
    *, mu: float = 1.0, nu: float = 0.5, label: str,
) -> PlaneWaveLiftingSpec:
    d = int(dim)
    if d not in (2, 3) or any(not (0 <= c < d) for c in comps):
        raise ValueError(f"{name} lifting invalid dim={dim!r} / comps={comps}")
    return PlaneWaveLiftingSpec(
        d, "laplace_2ch" if d == 2 else "biharmonic_smooth", 2, 4, d_ord,
        f"{pfx}_{d}d", mu=float(mu), nu=float(nu), tensor_comps=comps, label=label,
    )


def lifting_spec_stokeslet(
    dim: int, icomp: int, jcomp: int, *, mu: float = 1.0
) -> PlaneWaveLiftingSpec:
    """Build exact plane-wave lifting spec for 2D or 3D Stokeslet."""
    ic, jc = int(icomp), int(jcomp)
    return _tensor_spec("Stokeslet", dim, (ic, jc), "stokeslet", 2, mu=mu, nu=0.5,
                        label=f"stokeslet_{int(dim)}d_{ic}{jc}")


def lifting_spec_kelvin_elasticity(
    dim: int, icomp: int, jcomp: int, *, mu: float = 1.0, nu: float = 0.25
) -> PlaneWaveLiftingSpec:
    """Build exact plane-wave lifting spec for 2D or 3D Kelvin elasticity."""
    ic, jc = int(icomp), int(jcomp)
    if abs(float(nu) - 0.5) < 1e-14:
        return lifting_spec_stokeslet(dim, ic, jc, mu=mu)
    return _tensor_spec("Elasticity", dim, (ic, jc), "elasticity", 2, mu=mu, nu=nu,
                        label=f"kelvin_{int(dim)}d_{ic}{jc}_nu{nu:g}")


def lifting_spec_stresslet(
    dim: int, icomp: int, jcomp: int, kcomp: int
) -> PlaneWaveLiftingSpec:
    """Build exact plane-wave lifting spec for 2D or 3D Stresslet."""
    ic, jc, kc = int(icomp), int(jcomp), int(kcomp)
    return _tensor_spec("Stresslet", dim, (ic, jc, kc), "stresslet", 3,
                        label=f"stresslet_{int(dim)}d_{ic}{jc}{kc}")


def lifting_spec_from_diff_op(
    diff_op: SymbolicDiffOp, *, base_kind: str = "laplace",
    kappa: float = 0.0, scale: float = 1.0, label: str = "",
) -> PlaneWaveLiftingSpec:
    """Build exact plane-wave lifting spec for arbitrary :math:`D(\\nabla) G`."""
    d, bk = diff_op.dim, base_kind.strip().lower()
    if bk in ("laplace", "yukawa"):
        return PlaneWaveLiftingSpec(
            d, bk, 1, 2, diff_op.order, "diff_op_1ch",
            kappa=float(kappa) if bk == "yukawa" else 0.0, diff_op=diff_op,
            scale=float(scale), label=label or f"{bk}_{d}d_diff{diff_op.order}",
        )
    if bk == "biharmonic" and d == 3:
        b_k = "biharmonic_smooth" if diff_op.min_order >= 2 else "biharmonic"
        return PlaneWaveLiftingSpec(
            3, b_k, 2, 4, diff_op.order, "diff_op_2ch_bih", diff_op=diff_op,
            scale=float(scale), label=label or f"biharmonic_3d_diff{diff_op.order}",
        )
    raise ValueError(f"unsupported lifting base_kind={base_kind!r} in dim={d}")


def _extract_sumpy_axis_deriv_chain(
    kernel_obj: Any,
) -> tuple[Any, SymbolicDiffOp] | None:
    import sumpy.kernel as sk

    d = int(getattr(kernel_obj, "dim", 0))
    if d not in (2, 3):
        return None
    alpha, sign, cur, n_d = [0] * d, 1.0, kernel_obj, 0
    while isinstance(cur, (sk.AxisTargetDerivative, sk.AxisSourceDerivative)):
        alpha[int(cur.axis)] += 1
        sign = -sign if isinstance(cur, sk.AxisSourceDerivative) else sign
        cur, n_d = cur.inner_kernel, n_d + 1
    return (cur, SymbolicDiffOp(d, ((tuple(alpha), sign),))) if n_d > 0 else None


def resolve_lifting_spec(parsed: Any) -> PlaneWaveLiftingSpec | None:
    """Resolve a :class:`ParsedTaylorKernel` into a lifting spec if supported."""
    d, kind = int(parsed.dim), str(parsed.kind)
    if d not in (2, 3):
        return None
    if kind == "stokeslet":
        return lifting_spec_stokeslet(d, *parsed.tensor_comps, mu=parsed.mu)
    if kind == "elasticity":
        return lifting_spec_kelvin_elasticity(
            d, *parsed.tensor_comps, mu=parsed.mu, nu=parsed.nu
        )
    if kind == "stresslet":
        return lifting_spec_stresslet(d, *parsed.tensor_comps)
    knl = parsed.kernel
    if isinstance(knl, LiftedKernel):
        base, op, sc, lb = knl.base_kernel, knl.diff_op, knl.scale, knl.name
        rpk = False
    elif (u := _extract_sumpy_axis_deriv_chain(knl)) is not None:
        base, op, sc, lb, rpk = u[0], u[1], 1.0, "", True
    else:
        return None
    bn, kkw = type(base).__name__.lower(), dict(parsed.kernel_extra_kwargs)
    if "laplace" in bn:
        return lifting_spec_from_diff_op(op, scale=sc, label=lb)
    if "yukawa" in bn:
        ln = str(getattr(base, "yukawa_lambda_name", "lam"))
        kap = float(kkw.get(ln, kkw.get("lam", parsed.param)))
        if not rpk or kap > 0.0:
            return lifting_spec_from_diff_op(
                op, base_kind="yukawa", kappa=kap, scale=sc, label=lb
            )
    if "biharmonic" in bn and d == 3:
        return lifting_spec_from_diff_op(
            op, base_kind="biharmonic", scale=sc, label=lb
        )
    return None


def build_biharmonic_smooth_radial_nodes(
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Construct compact 1-panel GL radial nodes for zero-pole 3D 4th-order."""
    tol_f = max(float(tol), 1e-13)
    n_dig, lp = max(2, math.ceil(-math.log10(tol_f))), -math.log(tol_f)
    l_max = max(11.0, lp + 1.2 * math.log(max(2.0, lp)) + 2.0)
    t_gl, w_gl = leggauss(max(14, math.ceil(1.05 * l_max + 1.6 * n_dig) + 2))
    lam = np.ascontiguousarray(0.5 * l_max * (t_gl + 1.0), np.float64)
    w_rad = np.ascontiguousarray(0.5 * l_max * w_gl, np.float64)
    eff = np.maximum(0.5, float(n_dig) - lam * math.log10(math.e) + 3.4)
    cts = tuple(
        np.maximum(2, np.ceil(0.69 * lam * math.sqrt(r2) + 3.5 + 0.45 * eff)).astype(
            np.int32
        ) for r2 in (32.0, 20.0, 8.0)
    )
    return lam, lam.copy(), w_rad, cts
