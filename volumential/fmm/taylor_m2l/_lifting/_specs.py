# SPDX-License-Identifier: MIT
"""Plane-wave lifting symbol evaluation, spec builders, and radial nodes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.taylor_m2l._lifting._diff_ops import (
    LiftedKernel,
    SymbolicDiffOp,
    diff_op_kelvin_biharmonic,
    diff_op_stokeslet_biharmonic,
    diff_op_stresslet_biharmonic,
)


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
