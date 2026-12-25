# SPDX-License-Identifier: MIT
"""Universal symbolic PDE-compressed Cartesian Taylor basis and tree operators.

Provides the dimension-generic (:math:`d \\in \\{1, 2, 3\\}`) mathematical core
of Wave-11:

- **Canonical PDE-Compressed Cartesian Taylor Basis** (:class:`TaylorBasisSpec`):
  Compresses :math:`d`-dimensional Cartesian Taylor expansions of order
  :math:`p` by eliminating derivatives along the last coordinate axis via the
  exact constant-coefficient PDE recurrence:

  - ``dim=1``: 2 modes for 2nd-order ODEs (1D Laplace, Yukawa, Helmholtz),
    4 modes for 4th-order ODEs (1D Biharmonic :math:`|x|^3`), and :math:`p + 1`
    modes for arbitrary smooth non-PDE kernels.
  - ``dim=2``: :math:`2p + 1` modes for 2nd-order PDEs (2D Laplace
    :math:`\\ln r`, 2D Yukawa :math:`K_0(\\kappa r)`, 2D Helmholtz
    :math:`H_0^{(1)}(kr)`), :math:`4p - 2` modes (exact :math:`\\binom{p+2}{2}
    - \\binom{p-2}{2}` for :math:`p \\ge 4`) for 4th-order PDEs (2D Biharmonic
    :math:`r^2 \\ln r`, 2D Stokeslet), and :math:`\\binom{p+2}{2}` modes for
    arbitrary symbolic kernels.
  - ``dim=3``: :math:`(p + 1)^2` modes for 2nd-order PDEs, :math:`(p + 1)^2 +
    (p - 1)^2` modes for 4th-order PDEs (:math:`p \\ge 4`), and
    :math:`\\binom{p + 3}{3}` modes for arbitrary symbolic :mod:`sumpy`
    kernels.

- **Equilibrated Exact Basis Scaling**: Normalizes each basis function by its
  :math:`L^2([-\\tfrac{1}{2}, \\tfrac{1}{2}]^d)` norm while preserving exact
  :math:`B_d` orthant parity :math:`\\{\\pm 1\\}^d`.
- **Exact :math:`O(N^d)` Multivariate Taylor Derivative Recurrence**
  (:func:`eval_kernel_taylor_derivatives`): Evaluates exact scaled derivatives
  :math:`D^{\\boldsymbol{\\alpha}} G_b(\\mathbf{d}) / \\boldsymbol{\\alpha}!`
  for 1D, 2D, and 3D Laplace, Yukawa, Helmholtz, Biharmonic, Stokeslet,
  Elasticity, and arbitrary symbolic kernels.
- **:math:`2^d`-Reduced Orthant Butterfly M2M/L2L**
  (:func:`build_taylor_octant_m2m`, :func:`walsh_hadamard`): Exact canonical
  ``(+, ..., +)`` child-to-parent shift matrix with zero matrix inversion.
- **Exact Degree-Block Cartesian Axis Swaps** (:func:`build_taylor_axis_swaps`):
  Maps the canonical primary-axis cone frame to transverse axis cones with zero
  Wigner :math:`d`-matrices or special functions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss


#: Default box half-extent scale (0.5).
DEFAULT_RHO: float = 0.5


@dataclass(frozen=True)
class SymbolicKernel1D:
    """Lightweight 1D kernel descriptor compatible with :func:`parse_taylor_kernel`.

    Supports both built-in 1D Green's functions (``"laplace"``, ``"yukawa"``,
    ``"helmholtz"``, ``"biharmonic"``) and arbitrary symbolic 1D smooth kernels
    given as a SymPy expression in *var* (for example ``1 / (1 + x**2)``).
    """

    expr: Any = None
    var: Any = None
    kind: str = "symbolic"
    is_complex_valued: bool = False
    name: str = "symbolic_1d"

    @property
    def dim(self) -> int:
        """Spatial dimension (always ``1``)."""
        return 1

    def get_expression(self, dist_vec: Any) -> Any:
        """Return symbolic kernel expression evaluated at 1D vector *dist_vec*."""
        if self.expr is None:
            raise ValueError(
                f"SymbolicKernel1D({self.name!r}) has no symbolic expression"
            )
        if self.var is None:
            free = sorted(self.expr.free_symbols, key=lambda s: s.name)
            if len(free) == 1:
                return self.expr.subs({free[0]: dist_vec[0]})
            return self.expr
        return self.expr.subs({self.var: dist_vec[0]})

    def get_global_scaling_const(self) -> float:
        """Return global scaling constant (``1.0`` for symbolic expressions)."""
        return 1.0

    def postprocess_at_target(self, expr: Any, dist_vec: Any) -> Any:
        """Identity postprocessing hook matching :mod:`sumpy` kernels."""
        _ = dist_vec
        return expr


@dataclass(frozen=True)
class ParsedTaylorKernel:
    """Normalized metadata describing a 1D, 2D, or 3D kernel for Taylor FMM.

    Encodes the original kernel object, canonical kernel family
    (``"laplace"``, ``"yukawa"``, ``"helmholtz"``, ``"biharmonic"``,
    ``"stokeslet"``, ``"elasticity"``, or ``"symbolic"``), annihilating PDE
    order (``2``, ``4``, or ``0``), complexity/homogeneity/isotropy flags,
    wavenumber or screening parameter, elasticity/Stokeslet material constants,
    tensor component indices, immutable ``kernel_extra_kwargs``, and spatial
    dimension ``dim in (1, 2, 3)``.
    """

    kernel: Any
    kind: str
    pde_order: int
    is_complex: bool
    is_homogeneous: bool
    homogeneity_power: int
    is_isotropic: bool
    param: float
    mu: float
    nu: float
    tensor_comps: tuple[int, ...]
    kernel_extra_kwargs: tuple[tuple[str, Any], ...]
    dim: int = 3
    pde_shift_sign: int = 0

    def sigma_at_extent(self, box_extent: float) -> float:
        """Return dimensionless 2nd-order PDE shift :math:`\\sigma_b` at
        *box_extent*.
        """
        if self.kind == "yukawa" or self.pde_shift_sign > 0:
            kb = self.param * float(box_extent)
            return kb * kb
        if self.kind == "helmholtz" or self.pde_shift_sign < 0:
            kb = self.param * float(box_extent)
            return -(kb * kb)
        return 0.0

    def extent_scale(self, box_extent: float) -> float:
        """Return overall scale factor of :math:`G(b\\mathbf{r})` at *box_extent*."""
        if self.homogeneity_power != 0:
            return float(box_extent) ** int(self.homogeneity_power)
        if self.dim == 3 and self.kind in ("yukawa", "helmholtz"):
            return 1.0 / float(box_extent)
        return 1.0

    def param_at_extent(self, box_extent: float) -> float:
        """Return dimensionless wavenumber :math:`\\kappa b` or :math:`k b`."""
        return self.param * float(box_extent)


def _check_taylor_dim(dim: int) -> int:
    """Validate that *dim* is 1, 2, or 3 and return it as an ``int``."""
    d = int(dim)
    if d not in (1, 2, 3):
        raise ValueError(f"TaylorM2L supports dim in (1, 2, 3), got dim={dim!r}")
    return d


def _parse_1d_kernel(
    kernel: Any,
    *,
    kernel_type: str | None,
    kappa: float,
    helmholtz_k: float,
    kkw: dict[str, Any],
) -> ParsedTaylorKernel:
    """Resolve a 1D built-in or symbolic kernel into :class:`ParsedTaylorKernel`."""
    import sympy as sp

    if isinstance(kernel, sp.Basic):
        kernel = SymbolicKernel1D(
            expr=kernel,
            kind="symbolic",
            is_complex_valued=bool(getattr(kernel, "has", lambda *_: False)(sp.I)),
            name=str(kernel),
        )

    if kernel is None:
        kt = (kernel_type or "laplace").strip().lower()
        if kt == "laplace":
            kernel = SymbolicKernel1D(kind="laplace", name="laplace_1d")
        elif kt == "yukawa":
            kap = float(kkw.get("lam", kappa))
            if kap <= 0.0:
                raise ValueError(
                    f"Yukawa kernel requires positive kappa/lam, got {kap!r}"
                )
            kkw.setdefault("lam", kap)
            kernel = SymbolicKernel1D(kind="yukawa", name="yukawa_1d")
        elif kt == "helmholtz":
            kv = float(kkw.get("k", helmholtz_k))
            if kv <= 0.0:
                raise ValueError(f"Helmholtz kernel requires positive k, got {kv!r}")
            kkw.setdefault("k", kv)
            kernel = SymbolicKernel1D(
                kind="helmholtz", is_complex_valued=True, name="helmholtz_1d"
            )
        elif kt == "biharmonic":
            kernel = SymbolicKernel1D(kind="biharmonic", name="biharmonic_1d")
        else:
            raise ValueError(f"unknown 1D kernel_type={kernel_type!r}")

    kind_attr = str(getattr(kernel, "kind", "")).strip().lower()
    knl_name = type(kernel).__name__.lower()
    if kind_attr == "laplace" or ("laplace" in knl_name and kind_attr == ""):
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="laplace",
            pde_order=2,
            is_complex=False,
            is_homogeneous=True,
            homogeneity_power=1,
            is_isotropic=True,
            param=0.0,
            mu=1.0,
            nu=0.0,
            tensor_comps=(),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
            dim=1,
        )
    if kind_attr == "yukawa" or ("yukawa" in knl_name and kind_attr == ""):
        kap = float(kkw.get("lam", kappa))
        if kap <= 0.0:
            raise ValueError(
                f"Yukawa kernel requires positive kappa/lam, got {kap!r}"
            )
        kkw.setdefault("lam", kap)
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="yukawa",
            pde_order=2,
            is_complex=False,
            is_homogeneous=False,
            homogeneity_power=0,
            is_isotropic=True,
            param=kap,
            mu=1.0,
            nu=0.0,
            tensor_comps=(),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
            dim=1,
        )
    if kind_attr == "helmholtz" or ("helmholtz" in knl_name and kind_attr == ""):
        kv = float(kkw.get("k", helmholtz_k))
        if kv <= 0.0:
            raise ValueError(f"Helmholtz kernel requires positive k, got {kv!r}")
        kkw.setdefault("k", kv)
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="helmholtz",
            pde_order=2,
            is_complex=True,
            is_homogeneous=False,
            homogeneity_power=0,
            is_isotropic=True,
            param=kv,
            mu=1.0,
            nu=0.0,
            tensor_comps=(),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
            dim=1,
        )
    if kind_attr == "biharmonic" or ("biharmonic" in knl_name and kind_attr == ""):
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="biharmonic",
            pde_order=4,
            is_complex=False,
            is_homogeneous=True,
            homogeneity_power=3,
            is_isotropic=True,
            param=0.0,
            mu=1.0,
            nu=0.0,
            tensor_comps=(),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
            dim=1,
        )

    is_cplx = bool(getattr(kernel, "is_complex_valued", False))
    is_even_1d = False
    if getattr(kernel, "expr", None) is not None:
        try:
            x_chk = sp.Symbol("_chk_x_1d", real=True)
            ex_pos = kernel.get_expression((x_chk,))
            ex_neg = kernel.get_expression((-x_chk,))
            is_even_1d = bool(sp.simplify(ex_pos - ex_neg) == 0)
        except Exception:
            is_even_1d = False
    return ParsedTaylorKernel(
        kernel=kernel,
        kind="symbolic",
        pde_order=0,
        is_complex=is_cplx,
        is_homogeneous=False,
        homogeneity_power=0,
        is_isotropic=is_even_1d,
        param=0.0,
        mu=1.0,
        nu=0.0,
        tensor_comps=(),
        kernel_extra_kwargs=tuple(sorted(kkw.items())),
        dim=1,
    )


def parse_taylor_kernel(
    kernel: Any = None,
    *,
    kernel_type: str | None = None,
    kappa: float = 0.0,
    helmholtz_k: float = 0.0,
    kernel_extra_kwargs: dict[str, Any] | None = None,
    dim: int | None = None,
) -> ParsedTaylorKernel:
    """Resolve a 1D, 2D, or 3D kernel or string specification into
    :class:`ParsedTaylorKernel`.
    """
    import sympy as sp

    import sumpy.kernel as sk

    kkw = dict(kernel_extra_kwargs or {})

    if dim is None:
        if kernel is not None and not isinstance(kernel, sp.Basic):
            dim_resolved = _check_taylor_dim(int(getattr(kernel, "dim", 3)))
        elif isinstance(kernel, sp.Basic):
            dim_resolved = 1
        else:
            dim_resolved = 3
    else:
        dim_resolved = _check_taylor_dim(dim)

    if kernel is not None and not isinstance(kernel, sp.Basic):
        k_dim_attr = getattr(kernel, "dim", None)
        if k_dim_attr is not None:
            k_dim_check = _check_taylor_dim(int(k_dim_attr))
            if k_dim_check != dim_resolved:
                raise ValueError(
                    f"kernel dim={k_dim_check} does not match requested "
                    f"dim={dim_resolved}"
                )

    if dim_resolved == 1:
        return _parse_1d_kernel(
            kernel,
            kernel_type=kernel_type,
            kappa=kappa,
            helmholtz_k=helmholtz_k,
            kkw=kkw,
        )

    if kernel is None:
        kt = (kernel_type or "laplace").strip().lower()
        if kt == "laplace":
            kernel = sk.LaplaceKernel(dim_resolved)
        elif kt == "yukawa":
            kap = float(kkw.get("lam", kappa))
            if kap <= 0.0:
                raise ValueError(
                    f"Yukawa kernel requires positive kappa/lam, got {kap!r}"
                )
            kernel = sk.YukawaKernel(dim_resolved)
            kkw.setdefault("lam", kap)
        elif kt == "helmholtz":
            kv = float(kkw.get("k", helmholtz_k))
            if kv <= 0.0:
                raise ValueError(f"Helmholtz kernel requires positive k, got {kv!r}")
            kernel = sk.HelmholtzKernel(dim_resolved)
            kkw.setdefault("k", kv)
        elif kt == "biharmonic":
            kernel = sk.BiharmonicKernel(dim_resolved)
        elif kt.startswith("stokeslet"):
            ic, jc = 0, 0
            if "_" in kt:
                parts = kt.split("_", 1)[1]
                if len(parts) == 2 and parts.isdigit():
                    ic, jc = int(parts[0]), int(parts[1])
            stokes_cls = (
                sk.StokesletComponentKernel
                if hasattr(sk, "StokesletComponentKernel")
                else sk.StokesletKernel
            )
            kernel = stokes_cls(dim_resolved, ic, jc)
            kkw.setdefault("mu", 1.0)
        elif kt.startswith(("elasticity", "kelvin")):
            ic, jc = 0, 0
            if "_" in kt:
                parts = kt.split("_", 1)[1]
                if len(parts) == 2 and parts.isdigit():
                    ic, jc = int(parts[0]), int(parts[1])
            elas_cls = (
                sk.ElasticityComponentKernel
                if hasattr(sk, "ElasticityComponentKernel")
                else sk.ElasticityKernel
            )
            kernel = elas_cls(dim_resolved, ic, jc)
            kkw.setdefault("mu", 1.0)
            kkw.setdefault("nu", 0.25)
        elif kt.startswith("stresslet"):
            ic, jc, kc = 0, 0, 0
            if "_" in kt:
                parts = kt.split("_", 1)[1]
                if len(parts) == 3 and parts.isdigit():
                    ic, jc, kc = int(parts[0]), int(parts[1]), int(parts[2])
            stress_cls = (
                sk.StressletComponentKernel
                if hasattr(sk, "StressletComponentKernel")
                else sk.StressletKernel
            )
            kernel = stress_cls(dim_resolved, ic, jc, kc)
            kkw.setdefault("mu", 1.0)
        else:
            raise ValueError(f"unknown kernel_type={kernel_type!r}")

    k_dim = _check_taylor_dim(int(getattr(kernel, "dim", dim_resolved)))
    if k_dim != dim_resolved:
        raise ValueError(
            f"kernel dim={k_dim} does not match requested dim={dim_resolved}"
        )

    knl_name = type(kernel).__name__.lower()
    get_base = getattr(kernel, "get_base_kernel", None)
    base_knl = get_base() if callable(get_base) else kernel
    has_deriv = base_knl != kernel

    if not has_deriv and (
        isinstance(kernel, sk.LaplaceKernel)
        or knl_name in ("laplacekernel", "laplace")
    ):
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="laplace",
            pde_order=2,
            is_complex=False,
            is_homogeneous=(k_dim == 3),
            homogeneity_power=(-1 if k_dim == 3 else 0),
            is_isotropic=True,
            param=0.0,
            mu=1.0,
            nu=0.0,
            tensor_comps=(),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
            dim=k_dim,
        )
    if not has_deriv and (
        isinstance(kernel, sk.YukawaKernel) or knl_name in ("yukawakernel", "yukawa")
    ):
        lam_name = str(getattr(kernel, "yukawa_lambda_name", "lam"))
        kap = float(kkw.get(lam_name, kkw.get("lam", kappa)))
        if kap <= 0.0:
            raise ValueError(
                f"Yukawa kernel requires positive {lam_name}, got {kap!r}"
            )
        kkw.setdefault(lam_name, kap)
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="yukawa",
            pde_order=2,
            is_complex=False,
            is_homogeneous=False,
            homogeneity_power=0,
            is_isotropic=True,
            param=kap,
            mu=1.0,
            nu=0.0,
            tensor_comps=(),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
            dim=k_dim,
        )
    if not has_deriv and (
        isinstance(kernel, sk.HelmholtzKernel)
        or knl_name in ("helmholtzkernel", "helmholtz")
    ):
        k_name = str(getattr(kernel, "helmholtz_k_name", "k"))
        kv = float(kkw.get(k_name, kkw.get("k", helmholtz_k)))
        if kv <= 0.0:
            raise ValueError(
                f"Helmholtz kernel requires positive {k_name}, got {kv!r}"
            )
        kkw.setdefault(k_name, kv)
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="helmholtz",
            pde_order=2,
            is_complex=True,
            is_homogeneous=False,
            homogeneity_power=0,
            is_isotropic=True,
            param=kv,
            mu=1.0,
            nu=0.0,
            tensor_comps=(),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
            dim=k_dim,
        )
    if not has_deriv and (
        isinstance(kernel, sk.BiharmonicKernel)
        or knl_name in ("biharmonickernel", "biharmonic")
    ):
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="biharmonic",
            pde_order=4,
            is_complex=False,
            is_homogeneous=(k_dim == 3),
            homogeneity_power=(1 if k_dim == 3 else 0),
            is_isotropic=True,
            param=0.0,
            mu=1.0,
            nu=0.0,
            tensor_comps=(),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
            dim=k_dim,
        )
    if not has_deriv and "stokeslet" in knl_name:
        ic = int(getattr(kernel, "icomp", 0))
        jc = int(getattr(kernel, "jcomp", 0))
        mu_name = str(getattr(kernel, "viscosity_mu_name", "mu"))
        mu_val = float(kkw.get(mu_name, kkw.get("mu", 1.0)))
        kkw.setdefault(mu_name, mu_val)
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="stokeslet",
            pde_order=4,
            is_complex=False,
            is_homogeneous=(k_dim == 3),
            homogeneity_power=(-1 if k_dim == 3 else 0),
            is_isotropic=False,
            param=0.0,
            mu=mu_val,
            nu=0.0,
            tensor_comps=(ic, jc),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
            dim=k_dim,
        )
    if not has_deriv and ("elasticity" in knl_name or "kelvin" in knl_name):
        ic = int(getattr(kernel, "icomp", 0))
        jc = int(getattr(kernel, "jcomp", 0))
        mu_val = float(kkw.get("mu", 1.0))
        nu_val = float(kkw.get("nu", 0.25))
        kkw.setdefault("mu", mu_val)
        kkw.setdefault("nu", nu_val)
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="elasticity",
            pde_order=4,
            is_complex=False,
            is_homogeneous=(k_dim == 3),
            homogeneity_power=(-1 if k_dim == 3 else 0),
            is_isotropic=False,
            param=0.0,
            mu=mu_val,
            nu=nu_val,
            tensor_comps=(ic, jc),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
            dim=k_dim,
        )
    if not has_deriv and "stresslet" in knl_name:
        ic = int(getattr(kernel, "icomp", 0))
        jc = int(getattr(kernel, "jcomp", 0))
        kc = int(getattr(kernel, "kcomp", 0))
        mu_val = float(kkw.get("mu", 1.0))
        kkw.setdefault("mu", mu_val)
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="stresslet",
            pde_order=4,
            is_complex=False,
            is_homogeneous=True,
            homogeneity_power=-(k_dim - 1),
            is_isotropic=False,
            param=0.0,
            mu=mu_val,
            nu=0.0,
            tensor_comps=(ic, jc, kc),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
            dim=k_dim,
        )

    # Preserve annihilating PDE order for constant-coefficient derivatives of
    # Laplace / Yukawa / Biharmonic kernels (including LiftedKernel wrappers).
    base_name = type(base_knl).__name__.lower()
    deriv_pde_order = 0
    deriv_param = 0.0
    deriv_shift_sign = 0
    if has_deriv and k_dim in (2, 3):
        if "laplace" in base_name:
            deriv_pde_order = 2
        elif "yukawa" in base_name:
            lam_name = str(getattr(base_knl, "yukawa_lambda_name", "lam"))
            kap = float(kkw.get(lam_name, kkw.get("lam", kappa)))
            if kap > 0.0:
                kkw.setdefault(lam_name, kap)
                deriv_pde_order = 2
                deriv_param = kap
                deriv_shift_sign = 1
        elif "biharmonic" in base_name:
            deriv_pde_order = 4

    # YukawaKernel inherits is_complex_valued=True from HelmholtzKernel in sumpy
    # even though exp(-lam * r) / (4*pi*r) and all its derivatives are real.
    is_cplx = (
        False
        if deriv_shift_sign > 0
        else bool(getattr(kernel, "is_complex_valued", False))
    )
    return ParsedTaylorKernel(
        kernel=kernel,
        kind="symbolic",
        pde_order=deriv_pde_order,
        is_complex=is_cplx,
        is_homogeneous=False,
        homogeneity_power=0,
        is_isotropic=False,
        param=deriv_param,
        mu=1.0,
        nu=0.0,
        tensor_comps=(),
        kernel_extra_kwargs=tuple(sorted(kkw.items())),
        dim=k_dim,
        pde_shift_sign=deriv_shift_sign,
    )


@dataclass(frozen=True)
class TaylorBasisSpec:
    """Canonical PDE-compressed :math:`d`-D Cartesian Taylor basis specification.

    For a box of side length :math:`b` in dimension :math:`d \\in \\{1, 2, 3\\}`,
    basis function :math:`\\tilde{B}_{\\mu}(\\mathbf{u})` on dimensionless
    coordinates :math:`\\mathbf{u} \\in [-\\tfrac{1}{2}, \\tfrac{1}{2}]^d` is
    defined via the exact PDE projection :math:`P \\in
    \\mathbb{R}^{N_{\\text{full}} \\times N_{\\text{comp}}}`:

    .. math::

        \\tilde{B}_{\\mu}(\\mathbf{u}) = \\frac{1}{s_{\\mu}}
        \\sum_{\\boldsymbol{\\alpha} \\in \\mathcal{I}_{\\text{full}}}
        P_{\\boldsymbol{\\alpha}, \\mu}\\,
        \\frac{(\\mathbf{u}/\\rho)^{\\boldsymbol{\\alpha}}}{\\boldsymbol{\\alpha}!},

    where :math:`s_{\\mu} = \\|B_{\\mu}\\|_{L^2([-1/2, 1/2]^d)}` equilibrates
    every basis mode to unit :math:`L^2` norm while preserving exact
    :math:`B_d` orthant parity.
    """

    order: int
    pde_order: int
    sigma_b: float
    rho: float
    full_ids: tuple[tuple[int, ...], ...]
    comp_ids: tuple[tuple[int, ...], ...]
    full_idx: dict[tuple[int, ...], int]
    comp_idx: dict[tuple[int, ...], int]
    proj_mat: np.ndarray
    b_norms: np.ndarray
    parities: np.ndarray
    degrees: np.ndarray
    dim: int = 3

    @property
    def n_full(self) -> int:
        """Number of uncompressed :math:`d`-D Taylor monomials
        :math:`\\binom{p+d}{d}`."""
        return len(self.full_ids)

    @property
    def n_modes(self) -> int:
        """Number of PDE-compressed Taylor basis modes."""
        return len(self.comp_ids)


def _canonical_full_multi_indices(
    order: int, dim: int = 3
) -> tuple[tuple[int, ...], ...]:
    """Return *dim*-D multi-indices ordered by total degree ``n = 0..order``."""
    d = _check_taylor_dim(dim)
    if d == 1:
        return tuple((a,) for a in range(order + 1))
    if d == 2:
        return tuple((a, n - a) for n in range(order + 1) for a in range(n + 1))
    return tuple(
        (a, b, n - a - b)
        for n in range(order + 1)
        for a in range(n + 1)
        for b in range(n - a + 1)
    )


def _quantize_sigma(sigma_b: float) -> float:
    """Round *sigma_b* to 12 significant digits for deterministic LRU caching."""
    val = float(sigma_b)
    if abs(val) < 1e-15:
        return 0.0
    return float(f"{val:.12g}")


@lru_cache(maxsize=256)
def _build_taylor_basis_cached(
    order: int, pde_order: int, sigma_key: float, rho: float, dim: int = 3
) -> TaylorBasisSpec:
    """Build and cache a dimension-generic :class:`TaylorBasisSpec`."""
    d = _check_taylor_dim(dim)
    p = int(order)
    full_ids = _canonical_full_multi_indices(p, dim=d)
    if pde_order in (2, 4):
        comp_ids = tuple(mi for mi in full_ids if mi[d - 1] < pde_order)
    else:
        comp_ids = full_ids
    full_idx = {mi: i for i, mi in enumerate(full_ids)}
    comp_idx = {mi: i for i, mi in enumerate(comp_ids)}

    n_full = len(full_ids)
    n_comp = len(comp_ids)
    proj = np.zeros((n_full, n_comp), dtype=np.float64)

    if pde_order == 0:
        np.fill_diagonal(proj, 1.0)
    else:
        sig_rho2 = sigma_key * rho * rho
        if d == 1:
            for a in range(p + 1):
                row = full_idx[(a,)]
                if a < pde_order:
                    proj[row, comp_idx[(a,)]] = 1.0
                elif pde_order == 2 and sig_rho2 != 0.0:
                    proj[row] = sig_rho2 * proj[full_idx[(a - 2,)]]
                # For 1D Laplace (pde_order=2, sigma=0) and 1D Biharmonic
                # (pde_order=4), higher derivatives vanish identically.
        elif d == 2:
            for b in range(p + 1):
                for n in range(b, p + 1):
                    a = n - b
                    row = full_idx[(a, b)]
                    if b < pde_order:
                        proj[row, comp_idx[(a, b)]] = 1.0
                    elif pde_order == 2:
                        proj[row] = -proj[full_idx[(a + 2, b - 2)]]
                        if sig_rho2 != 0.0:
                            proj[row] += sig_rho2 * proj[full_idx[(a, b - 2)]]
                    elif pde_order == 4:
                        proj[row] = (
                            -2.0 * proj[full_idx[(a + 2, b - 2)]]
                            - proj[full_idx[(a + 4, b - 4)]]
                        )
        else:
            for g in range(p + 1):
                for n in range(g, p + 1):
                    for a in range(n - g + 1):
                        b = n - g - a
                        row = full_idx[(a, b, g)]
                        if g < pde_order:
                            proj[row, comp_idx[(a, b, g)]] = 1.0
                        elif pde_order == 2:
                            proj[row] = (
                                -proj[full_idx[(a + 2, b, g - 2)]]
                                - proj[full_idx[(a, b + 2, g - 2)]]
                            )
                            if sig_rho2 != 0.0:
                                proj[row] += sig_rho2 * proj[full_idx[(a, b, g - 2)]]
                        elif pde_order == 4:
                            proj[row] = (
                                -2.0 * proj[full_idx[(a + 2, b, g - 2)]]
                                - 2.0 * proj[full_idx[(a, b + 2, g - 2)]]
                                - proj[full_idx[(a + 4, b, g - 4)]]
                                - 2.0 * proj[full_idx[(a + 2, b + 2, g - 4)]]
                                - proj[full_idx[(a, b + 4, g - 4)]]
                            )

    # Exact L2([-1/2, 1/2]^d) norm of each compressed basis function via GL
    q_norm = max(p + 1, 4)
    xi_1d, wi_1d = leggauss(q_norm)
    xi_u = 0.5 * xi_1d
    wi_u = 0.5 * wi_1d
    u_sc = xi_u / rho
    inv_f = np.array(
        [1.0 / math.factorial(k) for k in range(p + 1)], dtype=np.float64
    )
    phi_1d = np.vstack([(u_sc**k) * inv_f[k] for k in range(p + 1)])  # (p+1, q_norm)
    g1d = (phi_1d * wi_u[None, :]) @ phi_1d.T  # (p+1, p+1)

    fi = np.asarray(full_ids, dtype=np.int32)
    b_norms = np.empty(n_comp, dtype=np.float64)
    for mu in range(n_comp):
        col = proj[:, mu]
        nz = np.flatnonzero(col)
        c_nz = col[nz]
        gram_sub = g1d[np.ix_(fi[nz, 0], fi[nz, 0])]
        for ax in range(1, d):
            idx_ax = fi[nz, ax]
            gram_sub = gram_sub * g1d[np.ix_(idx_ax, idx_ax)]
        nrm2 = float(c_nz @ gram_sub @ c_nz)
        b_norms[mu] = math.sqrt(max(nrm2, 1e-300))

    ci = np.asarray(comp_ids, dtype=np.int32)
    parities = np.zeros(n_comp, dtype=np.int32)
    for ax in range(d):
        parities |= (ci[:, ax] & 1) << ax
    degrees = np.sum(ci, axis=1).astype(np.int32)

    for arr in (proj, b_norms, parities, degrees):
        arr.setflags(write=False)

    return TaylorBasisSpec(
        order=p,
        pde_order=int(pde_order),
        sigma_b=sigma_key,
        rho=float(rho),
        full_ids=full_ids,
        comp_ids=comp_ids,
        full_idx=full_idx,
        comp_idx=comp_idx,
        proj_mat=proj,
        b_norms=b_norms,
        parities=parities,
        degrees=degrees,
        dim=d,
    )


def build_taylor_basis(
    order: int,
    *,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    rho: float = DEFAULT_RHO,
    dim: int = 3,
) -> TaylorBasisSpec:
    """Return the cached canonical PDE-compressed :class:`TaylorBasisSpec`."""
    d = _check_taylor_dim(dim)
    if int(order) < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    if int(pde_order) not in (0, 2, 4):
        raise ValueError(f"pde_order must be 0, 2, or 4, got {pde_order!r}")
    return _build_taylor_basis_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_b), float(rho), d
    )


def eval_taylor_basis(
    basis: Any,
    x: np.ndarray,
    y: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate equilibrated PDE-compressed Taylor or orthonormal Legendre basis
    :math:`\\tilde{B}(\\mathbf{u})`.

    Parameters
    ----------
    basis:
        Canonical :class:`TaylorBasisSpec` or
        :class:`~volumential.fmm.taylor_m2l.legendre_basis.LegendreBasisSpec`
        (``dim in (1, 2, 3)``).
    x:
        1D array of dimensionless :math:`x`-coordinates in :math:`[-1/2, 1/2]`
        of length ``N`` (or array of shape ``(N, dim)`` if *y* and *z* are
        ``None`` and ``basis.dim > 1``).
    y, z:
        Optional 1D coordinate arrays for ``dim >= 2`` and ``dim == 3``.

    Returns
    -------
    np.ndarray
        Array of shape ``(N, basis.n_modes)`` with entry ``(i, mu) =
        B_tilde_mu(u_i)``.
    """
    if getattr(basis, "is_so3", False):
        from volumential.fmm.taylor_m2l.rsr_m2m import eval_so3_basis

        return eval_so3_basis(basis, x, y, z)
    if getattr(basis, "basis_kind", "monomial") == "recurrence":
        from volumential.fmm.taylor_m2l.recurrence_basis import (
            eval_recurrence_basis,
        )

        return eval_recurrence_basis(basis, x, y, z)
    if getattr(basis, "basis_kind", "monomial") == "legendre":
        from volumential.fmm.taylor_m2l.legendre_basis import eval_legendre_basis

        return eval_legendre_basis(basis, x, y, z)
    d = basis.dim
    if d == 1:
        coords_1d = [np.asarray(x, dtype=np.float64).ravel() / basis.rho]
    elif d == 2:
        if y is None:
            arr = np.asarray(x, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError("2D eval_taylor_basis requires (x, y) or (N, 2)")
            coords_1d = [arr[:, 0] / basis.rho, arr[:, 1] / basis.rho]
        else:
            coords_1d = [
                np.asarray(x, dtype=np.float64).ravel() / basis.rho,
                np.asarray(y, dtype=np.float64).ravel() / basis.rho,
            ]
    elif y is None or z is None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError("3D eval_taylor_basis requires (x, y, z) or (N, 3)")
        coords_1d = [
            arr[:, 0] / basis.rho,
            arr[:, 1] / basis.rho,
            arr[:, 2] / basis.rho,
        ]
    else:
        coords_1d = [
            np.asarray(x, dtype=np.float64).ravel() / basis.rho,
            np.asarray(y, dtype=np.float64).ravel() / basis.rho,
            np.asarray(z, dtype=np.float64).ravel() / basis.rho,
        ]

    p = basis.order
    inv_f = np.array(
        [1.0 / math.factorial(k) for k in range(p + 1)], dtype=np.float64
    )
    pows = [np.vstack([(c**k) * inv_f[k] for k in range(p + 1)]) for c in coords_1d]
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    psi = pows[0][fi[:, 0]]
    for ax in range(1, d):
        psi = psi * pows[ax][fi[:, ax]]
    raw = (basis.proj_mat.T @ psi).T  # (N, n_modes)
    return np.ascontiguousarray(raw / basis.b_norms[None, :])


def walsh_hadamard(dim: int) -> np.ndarray:
    """Return the symmetric :math:`2^d \\times 2^d` :math:`B_d` Walsh--Hadamard
    orthant sign matrix for ``dim in (1, 2, 3)``.
    """
    d = _check_taylor_dim(dim)
    n_orth = 1 << d
    idx = np.arange(n_orth, dtype=np.int32)
    bits = idx[:, None] & idx[None, :]
    pop = np.zeros_like(bits)
    for ax in range(d):
        pop += (bits >> ax) & 1
    return np.where((pop & 1) == 0, 1.0, -1.0).astype(np.float64)


def walsh_hadamard_8() -> np.ndarray:
    """Return the symmetric 8x8 3D Walsh--Hadamard octant sign matrix."""
    return walsh_hadamard(3)


@lru_cache(maxsize=256)
def _build_full_binomial_shift_cached(
    order: int, rho: float, dim: int = 3
) -> np.ndarray:
    """Build exact full-Taylor child-to-parent shift ``S_full`` for orthant
    ``(+, ..., +)``.
    """
    d = _check_taylor_dim(dim)
    p = int(order)
    full_ids = _canonical_full_multi_indices(p, dim=d)
    s_1d = np.zeros((p + 1, p + 1), dtype=np.float64)
    shift_sc = 0.25 / float(rho)
    for a in range(p + 1):
        for k in range(a + 1):
            s_1d[a, k] = (0.5**k) * (shift_sc ** (a - k)) / math.factorial(a - k)

    fi = np.asarray(full_ids, dtype=np.int32)
    s_full = s_1d[fi[:, 0][:, None], fi[:, 0][None, :]]
    for ax in range(1, d):
        s_full = s_full * s_1d[fi[:, ax][:, None], fi[:, ax][None, :]]
    s_full = np.ascontiguousarray(s_full)
    s_full.setflags(write=False)
    return s_full


@lru_cache(maxsize=256)
def _build_taylor_octant_m2m_cached(
    order: int,
    pde_order: int,
    sigma_child_key: float,
    rho: float,
    dim: int = 3,
) -> np.ndarray:
    """Cached canonical ``(+, ..., +)`` orthant M2M matrix ``T_m2m`` (``L2L =
    T_m2m.T``).
    """
    d = _check_taylor_dim(dim)
    basis_c = _build_taylor_basis_cached(order, pde_order, sigma_child_key, rho, d)
    basis_p = _build_taylor_basis_cached(
        order, pde_order, 4.0 * sigma_child_key, rho, d
    )
    s_full = _build_full_binomial_shift_cached(order, rho, d)
    comp_rows = np.asarray(
        [basis_c.full_idx[mi] for mi in basis_c.comp_ids], dtype=np.int32
    )
    a_unscaled = basis_p.proj_mat.T @ s_full[:, comp_rows]  # (n_modes, n_modes)
    t_m2m = (a_unscaled / basis_p.b_norms[:, None]) * basis_c.b_norms[None, :]
    t_m2m = np.ascontiguousarray(t_m2m, dtype=np.float64)
    t_m2m.setflags(write=False)
    return t_m2m


def build_taylor_octant_m2m(
    order: int,
    *,
    pde_order: int = 2,
    sigma_child: float = 0.0,
    rho: float = DEFAULT_RHO,
    dim: int = 3,
) -> np.ndarray:
    """Return canonical ``(+, ..., +)`` orthant M2M matrix :math:`T_{\\text{M2M}}`.

    Satisfies :math:`\\tilde{\\mathbf{B}}^{(p)}(\\tfrac{1}{2}\\mathbf{u}_c +
    (\\tfrac{1}{4}, \\dots, \\tfrac{1}{4})) = T_{\\text{M2M}}
    \\tilde{\\mathbf{B}}^{(c)}(\\mathbf{u}_c)` to machine precision; the adjoint
    ``T_m2m.T`` is the exact canonical ``(+, ..., +)`` orthant L2L matrix.
    """
    d = _check_taylor_dim(dim)
    return _build_taylor_octant_m2m_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_child), float(rho), d
    ).copy()


@lru_cache(maxsize=256)
def _build_taylor_axis_swaps_cached(
    order: int, pde_order: int, sigma_key: float, rho: float, dim: int = 3
) -> tuple[np.ndarray, ...]:
    """Cached exact Cartesian axis-swap matrices for ``dim in (1, 2, 3)``."""
    d = _check_taylor_dim(dim)
    if d == 1:
        return ()
    basis = _build_taylor_basis_cached(order, pde_order, sigma_key, rho, d)
    full_idx = basis.full_idx
    comp_ids = basis.comp_ids
    inv_b = 1.0 / basis.b_norms

    if d == 2:
        # Swap (x, y) <-> (y, x): psi_(a, b)(y, x) = psi_(b, a)(x, y)
        rows_y2x = np.asarray(
            [full_idx[(ay, ax)] for (ax, ay) in comp_ids], dtype=np.int32
        )
        w_y2x_raw = basis.proj_mat[rows_y2x, :].T
        w_y2x = np.ascontiguousarray(
            (w_y2x_raw * inv_b[:, None]) * basis.b_norms[None, :]
        )
        w_y2x.setflags(write=False)
        return (w_y2x, w_y2x)

    # 3D cyclic permutations:
    #   z2y: (x', y', z') = (z, x, y), z2x: (x', y', z') = (y, z, x)
    rows_z2y = np.asarray(
        [full_idx[(az, ax, ay)] for (ax, ay, az) in comp_ids], dtype=np.int32
    )
    rows_z2x = np.asarray(
        [full_idx[(ay, az, ax)] for (ax, ay, az) in comp_ids], dtype=np.int32
    )
    w_z2y_raw = basis.proj_mat[rows_z2y, :].T
    w_z2x_raw = basis.proj_mat[rows_z2x, :].T
    w_z2y = np.ascontiguousarray(
        (w_z2y_raw * inv_b[:, None]) * basis.b_norms[None, :]
    )
    w_z2x = np.ascontiguousarray(
        (w_z2x_raw * inv_b[:, None]) * basis.b_norms[None, :]
    )
    w_y2z = w_z2x
    w_x2z = w_z2y
    for arr in (w_z2y, w_z2x):
        arr.setflags(write=False)
    return (w_z2y, w_z2x, w_y2z, w_x2z)


def build_taylor_axis_swaps(
    order: int,
    *,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    rho: float = DEFAULT_RHO,
    dim: int = 3,
) -> tuple[np.ndarray, ...]:
    """Return exact Cartesian axis-swap matrices for ``dim in (1, 2, 3)``.

    - ``dim == 3``: returns ``(W_z2y, W_z2x, W_y2z, W_x2z)`` where
      :math:`\\tilde{\\mathbf{B}}(z, x, y) = W_{z\\to y}
      \\tilde{\\mathbf{B}}(x, y, z)` and :math:`\\tilde{\\mathbf{B}}(y, z, x)
      = W_{z\\to x} \\tilde{\\mathbf{B}}(x, y, z)`.
    - ``dim == 2``: returns ``(W_y2x, W_x2y)`` where
      :math:`\\tilde{\\mathbf{B}}(y, x) = W_{y\\to x}
      \\tilde{\\mathbf{B}}(x, y)` and :math:`W_{x\\to y} = W_{y\\to x}`
      (:math:`W_{y\\to x}^2 = I`).
    - ``dim == 1``: returns ``()`` (no transverse axes).
    """
    d = _check_taylor_dim(dim)
    swaps = _build_taylor_axis_swaps_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_b), float(rho), d
    )
    return tuple(arr.copy() for arr in swaps)


@dataclass(frozen=True)
class FallbackConditioningReport:
    """Lightweight conditioning report matching ``loopty.ConditioningReport``
    when running on ``loopty<0.16``.
    """

    name: str
    ok: bool
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    dynamic_range: float
    min_col_norm: float
    max_col_norm: float
    dead_columns: tuple[int, ...]
    dead_rows: tuple[int, ...]
    cond_2: float | None
    max_col_rel_err: float = 0.0
    frobenius_rel_err: float = 0.0


def _pack_sparse_verified_fallback(
    mat: np.ndarray,
    *,
    tol: float = 1e-14,
    mode: Literal[
        "structural", "relative", "row_relative", "frobenius"
    ] = "relative",
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    name: str = "operator",
) -> tuple[np.ndarray, np.ndarray]:
    """Column-relative verified sparse packing fallback for ``loopty<0.16``.

    Matches ``loopty.pack_sparse_verified`` semantics: never applies an absolute
    magnitude threshold, preserves small-norm columns (e.g. ``1/p!`` at
    :math:`p \\ge 18`), and raises :class:`ValueError` if any nonzero column
    would be silently dropped or exceed ``tol``.
    """
    if mode not in ("structural", "relative", "row_relative", "frobenius"):
        raise ValueError(
            f"unknown mode {mode!r}; expected 'structural', 'relative', "
            f"'row_relative', or 'frobenius'"
        )
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")

    arr = np.asarray(mat)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}")
    n_rows, n_cols = arr.shape
    if n_rows == 0 or n_cols == 0:
        return (
            np.zeros((1, max(n_rows, 1)), dtype=arr.dtype),
            np.zeros((1, max(n_rows, 1)), dtype=np.int32),
        )
    work = np.asarray(
        arr, dtype=np.complex128 if np.iscomplexobj(arr) else np.float64
    )
    col_norms = np.linalg.norm(work, axis=0)
    row_norms = np.linalg.norm(work, axis=1)
    frob_norm = float(np.linalg.norm(work))
    keep = arr != 0

    if mode != "structural" and tol_f > 0.0:
        sq = np.abs(work) ** 2
        if mode == "relative":
            for j in range(n_cols):
                cn = float(col_norms[j])
                if cn == 0.0:
                    keep[:, j] = False
                    continue
                cand_rows = np.flatnonzero(keep[:, j])
                if cand_rows.size == 0:
                    continue
                budget_sq = (tol_f * cn) ** 2
                order = cand_rows[np.argsort(sq[cand_rows, j], kind="mergesort")]
                acc_sq = 0.0
                dropped: list[int] = []
                for r in order:
                    e = float(sq[r, j])
                    if acc_sq + e <= budget_sq:
                        keep[r, j] = False
                        acc_sq += e
                        dropped.append(int(r))
                    else:
                        break
                while dropped:
                    if float(np.linalg.norm(work[~keep[:, j], j])) <= tol_f * cn:
                        break
                    keep[dropped.pop(), j] = True
        elif mode == "row_relative":
            for i in range(n_rows):
                rn = float(row_norms[i])
                if rn == 0.0:
                    keep[i, :] = False
                    continue
                cand_cols = np.flatnonzero(keep[i, :])
                if cand_cols.size == 0:
                    continue
                budget_sq = (tol_f * rn) ** 2
                order = cand_cols[np.argsort(sq[i, cand_cols], kind="mergesort")]
                acc_sq = 0.0
                dropped = []
                for c in order:
                    e = float(sq[i, c])
                    if acc_sq + e <= budget_sq:
                        keep[i, c] = False
                        acc_sq += e
                        dropped.append(int(c))
                    else:
                        break
                while dropped:
                    if float(np.linalg.norm(work[i, ~keep[i, :]])) <= tol_f * rn:
                        break
                    keep[i, dropped.pop()] = True
        elif mode == "frobenius" and frob_norm > 0.0:
            cand_flat = np.flatnonzero(keep.ravel())
            if cand_flat.size > 0:
                sq_flat = sq.ravel()
                order = cand_flat[np.argsort(sq_flat[cand_flat], kind="mergesort")]
                keep_flat = keep.ravel()
                budget_sq = (tol_f * frob_norm) ** 2
                acc_sq = 0.0
                dropped = []
                for idx_f in order:
                    e = float(sq_flat[idx_f])
                    if acc_sq + e <= budget_sq:
                        keep_flat[idx_f] = False
                        acc_sq += e
                        dropped.append(int(idx_f))
                    else:
                        break
                while dropped:
                    if float(np.linalg.norm(work[~keep])) <= tol_f * frob_norm:
                        break
                    keep_flat[dropped.pop()] = True

    hat = np.where(keep, work, 0.0)
    hat_col_norms = np.linalg.norm(hat, axis=0)
    hat_row_norms = np.linalg.norm(hat, axis=1)
    dropped_cols = tuple(
        int(j)
        for j in range(n_cols)
        if col_norms[j] > 0.0 and hat_col_norms[j] == 0.0
    )
    dropped_rows = tuple(
        int(i)
        for i in range(n_rows)
        if row_norms[i] > 0.0 and hat_row_norms[i] == 0.0
    )
    if dropped_cols and not allow_dropped_columns:
        raise ValueError(
            f"pack_sparse_block_verified({name!r}, mode={mode!r}, tol={tol_f:.3e}) "
            f"refused: {len(dropped_cols)} nonzero column(s) dropped"
        )
    if dropped_rows and not allow_dropped_rows:
        raise ValueError(
            f"pack_sparse_block_verified({name!r}, mode={mode!r}, tol={tol_f:.3e}) "
            f"refused: {len(dropped_rows)} nonzero row(s) dropped"
        )
    diff = work - hat
    nz_cols = col_norms > 0.0
    max_col_rel = (
        float(np.max(np.linalg.norm(diff[:, nz_cols], axis=0) / col_norms[nz_cols]))
        if np.any(nz_cols)
        else 0.0
    )
    if mode == "relative" and max_col_rel > tol_f * (1.0 + 1e-12):
        raise ValueError(
            f"pack_sparse_block_verified({name!r}) exceeded tol={tol_f:.3e}: "
            f"max_col_rel_err={max_col_rel:.3e}"
        )

    row_counts = np.sum(keep, axis=1)
    k_max = max(int(np.max(row_counts)), 1)
    vals = np.zeros((k_max, n_rows), dtype=arr.dtype)
    cols = np.zeros((k_max, n_rows), dtype=np.int32)
    for r in range(n_rows):
        c_idx = np.flatnonzero(keep[r])
        if c_idx.size > 0:
            vals[: c_idx.size, r] = arr[r, c_idx]
            cols[: c_idx.size, r] = c_idx.astype(np.int32)
    return np.ascontiguousarray(vals), np.ascontiguousarray(cols)


def pack_sparse_block_verified(
    mat: np.ndarray,
    *,
    tol: float = 1e-14,
    mode: Literal[
        "structural", "relative", "row_relative", "frobenius"
    ] = "relative",
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    name: str = "operator",
) -> tuple[np.ndarray, np.ndarray]:
    """Pack a sparse ``(n_out, n_in)`` matrix into verified ``(k_max, n_out)``
    ``(vals, cols)`` arrays using ``loopty.pack_sparse_verified`` when available.

    Uses column-relative compression by default (``mode="relative"``,
    ``allow_dropped_columns=False``) so small-norm high-degree modes (such as
    ``1/p!`` at :math:`p \\ge 18`) are never silently zeroed out. Falls back to
    an identical column-relative verified packer on ``loopty<0.16``.
    """
    arr = np.asarray(mat)
    n_out, n_in = arr.shape
    if n_out == 0 or n_in == 0:
        return (
            np.zeros((1, max(n_out, 1)), dtype=arr.dtype),
            np.zeros((1, max(n_out, 1)), dtype=np.int32),
        )
    try:
        import loopty

        pack_fn = getattr(loopty, "pack_sparse_verified", None)
    except Exception:
        pack_fn = None

    if callable(pack_fn):
        packed: Any = pack_fn(
            arr,
            tol=tol,
            mode=mode,
            allow_dropped_columns=allow_dropped_columns,
            allow_dropped_rows=allow_dropped_rows,
            name=name,
        )
        max_nnz = int(packed.val.shape[1])
        if max_nnz == 0:
            return (
                np.zeros((1, n_out), dtype=arr.dtype),
                np.zeros((1, n_out), dtype=np.int32),
            )
        return (
            np.ascontiguousarray(packed.val.T, dtype=arr.dtype),
            np.ascontiguousarray(packed.col.T, dtype=np.int32),
        )

    return _pack_sparse_verified_fallback(
        arr,
        tol=tol,
        mode=mode,
        allow_dropped_columns=allow_dropped_columns,
        allow_dropped_rows=allow_dropped_rows,
        name=name,
    )


def equilibrate_operator_pair_verified(
    b_mat: np.ndarray,
    a_mat: np.ndarray,
    *,
    radix2: bool = True,
    norm: Literal["l2", "linf", "l1"] = "l2",
    name: str = "operator_pair",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equilibrate a two-stage matrix product ``B @ A`` using exact diagonal
    scaling ``(B @ diag(d), diag(1/d) @ A, d)``.

    Delegates to ``loopty.equilibrate_operator_pair`` when available (``loopty``
    ``>= 0.16`` / ``#858``), and falls back to the identical geometric-mean
    radix-2 equilibration on ``loopty 0.15.x``.
    """
    try:
        import loopty

        eq_fn = getattr(loopty, "equilibrate_operator_pair", None)
    except Exception:
        eq_fn = None

    if callable(eq_fn):
        eq: Any = eq_fn(b_mat, a_mat, radix2=radix2, norm=norm, name=name)
        return (
            np.asarray(eq.B_scaled),
            np.asarray(eq.A_scaled),
            np.asarray(eq.scale, dtype=np.float64),
        )

    b_arr = np.asarray(b_mat)
    a_arr = np.asarray(a_mat)
    if b_arr.ndim != 2 or a_arr.ndim != 2 or b_arr.shape[1] != a_arr.shape[0]:
        raise ValueError(
            f"incompatible shapes for {name}: B={b_arr.shape}, A={a_arr.shape}"
        )
    k = int(b_arr.shape[1])
    ord_val: int | float = {"l2": 2, "l1": 1, "linf": np.inf}[norm]
    b_norms = np.linalg.norm(b_arr, ord=ord_val, axis=0)
    a_norms = np.linalg.norm(a_arr, ord=ord_val, axis=1)
    d = np.ones(k, dtype=np.float64)
    inv_d = np.ones(k, dtype=np.float64)
    both_nz = (a_norms > 0.0) & (b_norms > 0.0)
    if np.any(both_nz):
        log2_ratio = 0.5 * (np.log2(a_norms[both_nz]) - np.log2(b_norms[both_nz]))
        if radix2:
            exp_i = np.clip(np.rint(log2_ratio).astype(np.int64), -500, 500)
            d[both_nz] = np.ldexp(1.0, exp_i)
            inv_d[both_nz] = np.ldexp(1.0, -exp_i)
        else:
            d[both_nz] = np.exp2(log2_ratio)
            inv_d[both_nz] = np.exp2(-log2_ratio)
    b_scaled = np.ascontiguousarray(b_arr * d[None, :], dtype=b_arr.dtype)
    a_scaled = np.ascontiguousarray(a_arr * inv_d[:, None], dtype=a_arr.dtype)
    return b_scaled, a_scaled, d


def audit_operator_conditioning(
    matrix_or_tables: Any,
    *,
    name: str = "operator",
    dynamic_range_warn: float = 1e8,
    dynamic_range_fail: float = 1e12,
    compute_svd_cond: bool = True,
) -> Any:
    """Audit operator conditioning via ``loopty.check_conditioning`` (with
    clean fallback on ``loopty<0.16``).
    """
    try:
        import loopty

        chk_fn = getattr(loopty, "check_conditioning", None)
    except Exception:
        chk_fn = None

    if callable(chk_fn):
        return chk_fn(
            matrix_or_tables,
            name=name,
            dynamic_range_warn=dynamic_range_warn,
            dynamic_range_fail=dynamic_range_fail,
            compute_svd_cond=compute_svd_cond,
        )

    arr = np.asarray(matrix_or_tables)
    work = np.asarray(
        arr, dtype=np.complex128 if np.iscomplexobj(arr) else np.float64
    )
    if work.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {work.shape}")
    col_norms = np.linalg.norm(work, axis=0)
    row_norms = np.linalg.norm(work, axis=1)
    nz_cols = col_norms[col_norms > 0.0]
    min_cn = float(np.min(nz_cols)) if nz_cols.size > 0 else 0.0
    max_cn = float(np.max(nz_cols)) if nz_cols.size > 0 else 0.0
    dyn = max_cn / min_cn if min_cn > 0.0 else 1.0
    dead_cols = tuple(int(j) for j in range(work.shape[1]) if col_norms[j] == 0.0)
    dead_rows = tuple(int(i) for i in range(work.shape[0]) if row_norms[i] == 0.0)
    cond_2: float | None = None
    if compute_svd_cond and work.size > 0:
        svals = np.linalg.svd(work, compute_uv=False)
        nz_s = svals[svals > 0.0]
        cond_2 = float(nz_s[0] / nz_s[-1]) if nz_s.size > 0 else math.inf
    warns: list[str] = []
    errs: list[str] = []
    if dyn > dynamic_range_fail:
        errs.append(f"{name}: dynamic_range={dyn:.3e} > {dynamic_range_fail:.3e}")
    elif dyn > dynamic_range_warn:
        warns.append(f"{name}: dynamic_range={dyn:.3e} > {dynamic_range_warn:.3e}")
    return FallbackConditioningReport(
        name=name,
        ok=len(errs) == 0,
        warnings=tuple(warns),
        errors=tuple(errs),
        dynamic_range=dyn,
        min_col_norm=min_cn,
        max_col_norm=max_cn,
        dead_columns=dead_cols,
        dead_rows=dead_rows,
        cond_2=cond_2,
    )


def audit_sparse_pack(
    dense: np.ndarray,
    vals: np.ndarray,
    cols: np.ndarray,
    *,
    tol: float = 1e-14,
    name: str = "sparse_operator",
    allow_dropped_columns: bool = False,
) -> Any:
    """Verify ``(k_max, n_out)`` packed sparse tables against *dense* via
    ``loopty.check_sparse_pack`` (with fallback on ``loopty<0.16``).
    """
    try:
        import loopty

        chk_fn = getattr(loopty, "check_sparse_pack", None)
    except Exception:
        chk_fn = None

    if callable(chk_fn):
        return chk_fn(
            dense,
            vals.T,
            cols.T,
            tol=tol,
            name=name,
            allow_dropped_columns=allow_dropped_columns,
        )

    dense_arr = np.asarray(dense)
    work = np.asarray(
        dense_arr,
        dtype=np.complex128 if np.iscomplexobj(dense_arr) else np.float64,
    )
    n_rows, n_cols = work.shape
    hat = np.zeros_like(work)
    k_max = int(vals.shape[0])
    for k in range(k_max):
        v_k = vals[k]
        c_k = cols[k]
        for r in range(n_rows):
            if v_k[r] != 0:
                hat[r, int(c_k[r])] += v_k[r]
    col_norms = np.linalg.norm(work, axis=0)
    hat_col_norms = np.linalg.norm(hat, axis=0)
    dropped = tuple(
        int(j)
        for j in range(n_cols)
        if col_norms[j] > 0.0 and hat_col_norms[j] == 0.0
    )
    diff = work - hat
    nz_cols = col_norms > 0.0
    max_col_rel = (
        float(np.max(np.linalg.norm(diff[:, nz_cols], axis=0) / col_norms[nz_cols]))
        if np.any(nz_cols)
        else 0.0
    )
    frob = float(np.linalg.norm(work))
    frob_rel = float(np.linalg.norm(diff) / frob) if frob > 0.0 else 0.0
    nz_vals = col_norms[nz_cols]
    min_cn = float(np.min(nz_vals)) if nz_vals.size > 0 else 0.0
    max_cn = float(np.max(nz_vals)) if nz_vals.size > 0 else 0.0
    dyn = max_cn / min_cn if min_cn > 0.0 else 1.0
    errs: list[str] = []
    if dropped and not allow_dropped_columns:
        errs.append(f"{name}: {len(dropped)} nonzero columns dropped")
    if max_col_rel > float(tol) * (1.0 + 1e-12):
        errs.append(f"{name}: max_col_rel_err={max_col_rel:.3e} > tol={tol:.3e}")
    return FallbackConditioningReport(
        name=name,
        ok=len(errs) == 0,
        warnings=(),
        errors=tuple(errs),
        dynamic_range=dyn,
        min_col_norm=min_cn,
        max_col_norm=max_cn,
        dead_columns=dropped,
        dead_rows=(),
        cond_2=None,
        max_col_rel_err=max_col_rel,
        frobenius_rel_err=frob_rel,
    )


def pack_sparse_block_matrix(
    mat: np.ndarray, *, tol: float = 1e-14
) -> tuple[np.ndarray, np.ndarray]:
    """Pack a structurally sparse ``(n_out, n_in)`` matrix into ``(k_max, n_out)``
    value/col arrays using column-relative verified compression.
    """
    return pack_sparse_block_verified(
        mat,
        tol=tol,
        mode="relative",
        allow_dropped_columns=False,
        name="sparse_block",
    )


# ---------------------------------------------------------------------------
# Exact Multivariate Taylor Derivative Recurrences (1D, 2D, and 3D)
# ---------------------------------------------------------------------------


def _taylor_power_r_batch(
    d_arr: np.ndarray, max_deg: int, power_s: float, scale: float
) -> np.ndarray:
    """Compute exact 3D Taylor coefficients ``D^(a,b,g) (scale * r^s) / (a!b!g!)``
    in :math:`O(N^3)`.
    """
    m_pts = int(d_arr.shape[0])
    dx = np.ascontiguousarray(d_arr[:, 0], dtype=np.float64)
    dy = np.ascontiguousarray(d_arr[:, 1], dtype=np.float64)
    dz = np.ascontiguousarray(d_arr[:, 2], dtype=np.float64)
    r2 = dx * dx + dy * dy + dz * dz
    r = np.sqrt(r2)
    inv_r2 = 1.0 / r2

    f_arr = np.zeros(
        (max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=np.float64
    )
    f_arr[0, 0, 0] = scale * (r**power_s)
    s = float(power_s)

    for n in range(1, max_deg + 1):
        for a in range(n + 1):
            for b in range(n - a + 1):
                g = n - a - b
                if a >= 1:
                    acc = (s - 2.0 * (a - 1)) * dx * f_arr[a - 1, b, g]
                    if a >= 2:
                        acc = acc + (s - (a - 2)) * f_arr[a - 2, b, g]
                    if b >= 1:
                        acc = acc - (2.0 * a) * dy * f_arr[a, b - 1, g]
                    if b >= 2:
                        acc = acc - float(a) * f_arr[a, b - 2, g]
                    if g >= 1:
                        acc = acc - (2.0 * a) * dz * f_arr[a, b, g - 1]
                    if g >= 2:
                        acc = acc - float(a) * f_arr[a, b, g - 2]
                    f_arr[a, b, g] = acc * (inv_r2 / float(a))
                elif b >= 1:
                    acc = (s - 2.0 * (b - 1)) * dy * f_arr[a, b - 1, g]
                    if b >= 2:
                        acc = acc + (s - (b - 2)) * f_arr[a, b - 2, g]
                    if g >= 1:
                        acc = acc - (2.0 * b) * dz * f_arr[a, b, g - 1]
                    if g >= 2:
                        acc = acc - float(b) * f_arr[a, b, g - 2]
                    f_arr[a, b, g] = acc * (inv_r2 / float(b))
                else:
                    acc = (s - 2.0 * (g - 1)) * dz * f_arr[a, b, g - 1]
                    if g >= 2:
                        acc = acc + (s - (g - 2)) * f_arr[a, b, g - 2]
                    f_arr[a, b, g] = acc * (inv_r2 / float(g))
    return f_arr


def _taylor_exp_over_r_batch(
    d_arr: np.ndarray, max_deg: int, alpha: float | complex
) -> np.ndarray:
    """Compute exact 3D Taylor coefficients ``D^(a,b,g) (exp(alpha*r)/(4*pi*r)) /
    (a!b!g!)``.
    """
    m_pts = int(d_arr.shape[0])
    dx = np.ascontiguousarray(d_arr[:, 0], dtype=np.float64)
    dy = np.ascontiguousarray(d_arr[:, 1], dtype=np.float64)
    dz = np.ascontiguousarray(d_arr[:, 2], dtype=np.float64)
    r2 = dx * dx + dy * dy + dz * dz
    r = np.sqrt(r2)
    inv_r2 = 1.0 / r2

    is_c = isinstance(alpha, complex) and alpha.imag != 0.0
    dt = np.complex128 if is_c else np.float64
    f_arr = np.zeros((max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    g_arr = np.zeros((max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    scale = 1.0 / (4.0 * math.pi)
    g_arr[0, 0, 0] = scale * np.exp(alpha * r)
    f_arr[0, 0, 0] = g_arr[0, 0, 0] / r

    for n in range(1, max_deg + 1):
        for a in range(n + 1):
            for b in range(n - a + 1):
                g = n - a - b
                if a >= 1:
                    g_acc = dx * f_arr[a - 1, b, g]
                    if a >= 2:
                        g_acc = g_acc + f_arr[a - 2, b, g]
                    g_arr[a, b, g] = (alpha / float(a)) * g_acc
                    acc = (
                        alpha * dx * g_arr[a - 1, b, g]
                        - (2 * a - 1) * dx * f_arr[a - 1, b, g]
                    )
                    if a >= 2:
                        acc = (
                            acc
                            + alpha * g_arr[a - 2, b, g]
                            - (a - 1) * f_arr[a - 2, b, g]
                        )
                    if b >= 1:
                        acc = acc - (2 * a) * dy * f_arr[a, b - 1, g]
                    if b >= 2:
                        acc = acc - a * f_arr[a, b - 2, g]
                    if g >= 1:
                        acc = acc - (2 * a) * dz * f_arr[a, b, g - 1]
                    if g >= 2:
                        acc = acc - a * f_arr[a, b, g - 2]
                    f_arr[a, b, g] = acc * (inv_r2 / float(a))
                elif b >= 1:
                    g_acc = dy * f_arr[a, b - 1, g]
                    if b >= 2:
                        g_acc = g_acc + f_arr[a, b - 2, g]
                    g_arr[a, b, g] = (alpha / float(b)) * g_acc
                    acc = (
                        alpha * dy * g_arr[a, b - 1, g]
                        - (2 * b - 1) * dy * f_arr[a, b - 1, g]
                    )
                    if b >= 2:
                        acc = (
                            acc
                            + alpha * g_arr[a, b - 2, g]
                            - (b - 1) * f_arr[a, b - 2, g]
                        )
                    if g >= 1:
                        acc = acc - (2 * b) * dz * f_arr[a, b, g - 1]
                    if g >= 2:
                        acc = acc - b * f_arr[a, b, g - 2]
                    f_arr[a, b, g] = acc * (inv_r2 / float(b))
                else:
                    g_acc = dz * f_arr[a, b, g - 1]
                    if g >= 2:
                        g_acc = g_acc + f_arr[a, b, g - 2]
                    g_arr[a, b, g] = (alpha / float(g)) * g_acc
                    acc = (
                        alpha * dz * g_arr[a, b, g - 1]
                        - (2 * g - 1) * dz * f_arr[a, b, g - 1]
                    )
                    if g >= 2:
                        acc = (
                            acc
                            + alpha * g_arr[a, b, g - 2]
                            - (g - 1) * f_arr[a, b, g - 2]
                        )
                    f_arr[a, b, g] = acc * (inv_r2 / float(g))
    return f_arr


def _deriv_shift_taylor(
    f_arr: np.ndarray, max_deg: int, ax1: int, ax2: int
) -> np.ndarray:
    """Compute 3D Taylor coefficients of :math:`\\partial_{ax1}\\partial_{ax2} F`
    from *f_arr*.
    """
    m_pts = int(f_arr.shape[3])
    out = np.zeros((max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=f_arr.dtype)
    for n in range(max_deg + 1):
        for a in range(n + 1):
            for b in range(n - a + 1):
                g = n - a - b
                idx = [a, b, g]
                fac = 1.0
                idx[ax1] += 1
                fac *= float(idx[ax1])
                idx[ax2] += 1
                fac *= float(idx[ax2])
                out[a, b, g] = fac * f_arr[idx[0], idx[1], idx[2]]
    return out


def _taylor_log_r_2d_batch(
    d_arr: np.ndarray, max_deg: int, box_extent: float
) -> np.ndarray:
    """Compute exact 2D Taylor coefficients ``D^(a,b) ln(b*r) / (a!b!)``."""
    m_pts = int(d_arr.shape[0])
    dx = np.ascontiguousarray(d_arr[:, 0], dtype=np.float64)
    dy = np.ascontiguousarray(d_arr[:, 1], dtype=np.float64)
    z = dx + 1j * dy
    inv_z = 1.0 / z
    out = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=np.float64)
    out[0, 0] = np.log(float(box_extent) * np.hypot(dx, dy))

    inv_z_pow = np.ones(m_pts, dtype=np.complex128)
    for n in range(1, max_deg + 1):
        inv_z_pow = inv_z_pow * inv_z
        sgn = 1.0 if (n & 1) else -1.0
        base = (sgn / float(n)) * inv_z_pow
        for a in range(n + 1):
            b = n - a
            binom = float(math.comb(n, a))
            out[a, b] = binom * np.real((1j**b) * base)
    return out


def _taylor_r2_log_r_2d_batch(
    d_arr: np.ndarray, max_deg: int, box_extent: float
) -> np.ndarray:
    """Compute exact 2D Taylor coefficients ``D^(a,b) (r^2 * ln(b*r)) / (a!b!)``."""
    m_pts = int(d_arr.shape[0])
    dx = np.ascontiguousarray(d_arr[:, 0], dtype=np.float64)
    dy = np.ascontiguousarray(d_arr[:, 1], dtype=np.float64)
    r2 = dx * dx + dy * dy
    log_arr = _taylor_log_r_2d_batch(d_arr, max_deg, box_extent)
    out = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=np.float64)
    for n in range(max_deg + 1):
        for a in range(n + 1):
            b = n - a
            acc = r2 * log_arr[a, b]
            if a >= 1:
                acc = acc + 2.0 * dx * log_arr[a - 1, b]
            if b >= 1:
                acc = acc + 2.0 * dy * log_arr[a, b - 1]
            if a >= 2:
                acc = acc + log_arr[a - 2, b]
            if b >= 2:
                acc = acc + log_arr[a, b - 2]
            out[a, b] = acc
    return out


def _deriv_shift_taylor_2d(
    f_arr: np.ndarray, max_deg: int, ax1: int, ax2: int
) -> np.ndarray:
    """Compute 2D Taylor coefficients of :math:`\\partial_{ax1}\\partial_{ax2} F`."""
    m_pts = int(f_arr.shape[2])
    out = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=f_arr.dtype)
    for n in range(max_deg + 1):
        for a in range(n + 1):
            b = n - a
            idx = [a, b]
            fac = 1.0
            idx[ax1] += 1
            fac *= float(idx[ax1])
            idx[ax2] += 1
            fac *= float(idx[ax2])
            out[a, b] = fac * f_arr[idx[0], idx[1]]
    return out


def _taylor_bessel_2d_batch(
    d_arr: np.ndarray, max_deg: int, param_b: float, *, is_helmholtz: bool
) -> np.ndarray:
    """Compute exact 2D Taylor coefficients of Yukawa ``K_0(kb*r)/(2*pi)`` or
    Helmholtz ``(i/4)*H_0^(1)(kb*r)`` in :math:`O(N^2)`.
    """
    from scipy.special import hankel1, k0, k1

    m_pts = int(d_arr.shape[0])
    dx = np.ascontiguousarray(d_arr[:, 0], dtype=np.float64)
    dy = np.ascontiguousarray(d_arr[:, 1], dtype=np.float64)
    r2 = dx * dx + dy * dy
    r = np.sqrt(r2)
    inv_r2 = 1.0 / r2

    kb = float(param_b)
    sigma = -(kb * kb) if is_helmholtz else (kb * kb)
    dt = np.complex128 if is_helmholtz else np.float64
    f_arr = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    g_arr = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=dt)

    if is_helmholtz:
        f_arr[0, 0] = (0.25j) * hankel1(0, kb * r)
        g_arr[0, 0] = (-0.25j * kb) * hankel1(1, kb * r) / r
    else:
        inv_2pi = 1.0 / (2.0 * math.pi)
        f_arr[0, 0] = inv_2pi * k0(kb * r)
        g_arr[0, 0] = (-kb * inv_2pi) * k1(kb * r) / r

    for n in range(1, max_deg + 1):
        for a in range(n + 1):
            b = n - a
            if a >= 1:
                f_acc = dx * g_arr[a - 1, b]
                if a >= 2:
                    f_acc = f_acc + g_arr[a - 2, b]
                f_arr[a, b] = f_acc / float(a)

                s_term = dx * f_arr[a - 1, b]
                if a >= 2:
                    s_term = s_term + f_arr[a - 2, b]
                g_acc = (sigma / float(a)) * s_term - 2.0 * dx * g_arr[a - 1, b]
                if a >= 2:
                    g_acc = g_acc - g_arr[a - 2, b]
                if b >= 1:
                    g_acc = g_acc - 2.0 * dy * g_arr[a, b - 1]
                if b >= 2:
                    g_acc = g_acc - g_arr[a, b - 2]
                g_arr[a, b] = g_acc * inv_r2
            else:
                f_acc = dy * g_arr[0, b - 1]
                if b >= 2:
                    f_acc = f_acc + g_arr[0, b - 2]
                f_arr[0, b] = f_acc / float(b)

                s_term = dy * f_arr[0, b - 1]
                if b >= 2:
                    s_term = s_term + f_arr[0, b - 2]
                g_acc = (sigma / float(b)) * s_term - 2.0 * dy * g_arr[0, b - 1]
                if b >= 2:
                    g_acc = g_acc - g_arr[0, b - 2]
                g_arr[0, b] = g_acc * inv_r2
    return f_arr


def _eval_sympy_taylor_jet_1d(
    expr: Any, x_sym: Any, dx: np.ndarray, max_deg: int, dt: Any
) -> np.ndarray | None:
    """Evaluate exact 1D truncated Taylor jet ``[f^(n)(dx)/n!]`` via forward AD.

    Avoids SymPy symbolic expression swell at high degrees (e.g. ``max_deg=40``
    for ``1 / (1 + x**2)`` or ``exp(-x**2)``). Returns ``None`` if *expr*
    contains an unsupported operator so the caller can fall back to ``sp.diff``.
    """
    import sympy as sp

    m_pts = int(dx.size)
    n_tot = max_deg + 1

    def _const_jet(val: complex | float) -> np.ndarray:
        out = np.zeros((n_tot, m_pts), dtype=dt)
        out[0] = val
        return out

    def _mul_jets(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        out = np.zeros((n_tot, m_pts), dtype=dt)
        for n in range(n_tot):
            acc = np.zeros(m_pts, dtype=dt)
            for k in range(n + 1):
                acc += a[k] * b[n - k]
            out[n] = acc
        return out

    def _pow_jet(a: np.ndarray, exp_val: float) -> np.ndarray | None:
        n_int = round(exp_val)
        if exp_val >= 0.0 and float(n_int) == exp_val:
            res = _const_jet(1.0)
            base_j = a
            while n_int > 0:
                if n_int & 1:
                    res = _mul_jets(res, base_j)
                n_int >>= 1
                if n_int > 0:
                    base_j = _mul_jets(base_j, base_j)
            return res
        if bool(np.any(np.abs(a[0]) < 1e-300)):
            return None
        out = np.zeros((n_tot, m_pts), dtype=dt)
        out[0] = a[0] ** exp_val
        inv_a0 = 1.0 / a[0]
        for n in range(1, n_tot):
            acc = np.zeros(m_pts, dtype=dt)
            for k in range(1, n + 1):
                acc += (exp_val * float(k) - float(n - k)) * a[k] * out[n - k]
            out[n] = (inv_a0 / float(n)) * acc
        return out

    def _eval(node: Any) -> np.ndarray | None:
        if node == x_sym:
            out = np.zeros((n_tot, m_pts), dtype=dt)
            out[0] = dx
            if max_deg >= 1:
                out[1] = 1.0
            return out
        if not node.has(x_sym):
            return _const_jet(complex(node) if dt == np.complex128 else float(node))
        if isinstance(node, sp.Add):
            acc = np.zeros((n_tot, m_pts), dtype=dt)
            for arg in node.args:
                sub = _eval(arg)
                if sub is None:
                    return None
                acc += sub
            return acc
        if isinstance(node, sp.Mul):
            acc = _const_jet(1.0)
            for arg in node.args:
                sub = _eval(arg)
                if sub is None:
                    return None
                acc = _mul_jets(acc, sub)
            return acc
        if isinstance(node, sp.Pow):
            base, expo = node.args
            if not expo.has(x_sym):
                sub = _eval(base)
                if sub is None:
                    return None
                return _pow_jet(sub, float(expo))
            return None
        if isinstance(node, sp.exp):
            a = _eval(node.args[0])
            if a is None:
                return None
            out = np.zeros((n_tot, m_pts), dtype=dt)
            out[0] = np.exp(a[0])
            for n in range(1, n_tot):
                acc = np.zeros(m_pts, dtype=dt)
                for k in range(1, n + 1):
                    acc += float(k) * a[k] * out[n - k]
                out[n] = acc / float(n)
            return out
        if isinstance(node, sp.log):
            a = _eval(node.args[0])
            if a is None or bool(np.any(np.abs(a[0]) < 1e-300)):
                return None
            out = np.zeros((n_tot, m_pts), dtype=dt)
            out[0] = np.log(a[0])
            inv_a0 = 1.0 / a[0]
            for n in range(1, n_tot):
                acc = float(n) * a[n]
                for k in range(1, n):
                    acc -= float(k) * out[k] * a[n - k]
                out[n] = (inv_a0 / float(n)) * acc
            return out
        if isinstance(node, (sp.sin, sp.cos)):
            a = _eval(node.args[0])
            if a is None:
                return None
            s_arr = np.zeros((n_tot, m_pts), dtype=dt)
            c_arr = np.zeros((n_tot, m_pts), dtype=dt)
            s_arr[0] = np.sin(a[0])
            c_arr[0] = np.cos(a[0])
            for n in range(1, n_tot):
                s_acc = np.zeros(m_pts, dtype=dt)
                c_acc = np.zeros(m_pts, dtype=dt)
                for k in range(1, n + 1):
                    s_acc += float(k) * a[k] * c_arr[n - k]
                    c_acc -= float(k) * a[k] * s_arr[n - k]
                s_arr[n] = s_acc / float(n)
                c_arr[n] = c_acc / float(n)
            return s_arr if isinstance(node, sp.sin) else c_arr
        return None

    return _eval(expr)


def _eval_kernel_taylor_derivatives_1d(
    parsed: ParsedTaylorKernel,
    d_f64: np.ndarray,
    max_deg: int,
    b_ext: float,
) -> np.ndarray:
    """Evaluate 1D scaled Taylor derivatives ``D^a G_b(d) / a!`` of shape
    ``(max_deg+1, M)``.
    """
    dx = np.ascontiguousarray(
        d_f64[:, 0] if d_f64.ndim == 2 else d_f64.ravel(), dtype=np.float64
    )
    m_pts = int(dx.size)
    abs_x = np.abs(dx)
    sgn_x = np.where(dx >= 0.0, 1.0, -1.0)
    kind = parsed.kind

    if kind == "laplace":
        out = np.zeros((max_deg + 1, m_pts), dtype=np.float64)
        out[0] = -0.5 * b_ext * abs_x
        if max_deg >= 1:
            out[1] = -0.5 * b_ext * sgn_x
        return out
    if kind == "biharmonic":
        out = np.zeros((max_deg + 1, m_pts), dtype=np.float64)
        b3 = b_ext**3
        out[0] = (b3 / 12.0) * (abs_x**3)
        if max_deg >= 1:
            out[1] = (b3 / 4.0) * sgn_x * (abs_x * abs_x)
        if max_deg >= 2:
            out[2] = (b3 / 4.0) * abs_x
        if max_deg >= 3:
            out[3] = (b3 / 12.0) * sgn_x
        return out
    if kind == "yukawa":
        kb = parsed.param_at_extent(b_ext)
        out = np.zeros((max_deg + 1, m_pts), dtype=np.float64)
        base = (0.5 / parsed.param) * np.exp(-kb * abs_x)
        rate = -sgn_x * kb
        out[0] = base
        for a in range(1, max_deg + 1):
            out[a] = out[a - 1] * (rate / float(a))
        return out
    if kind == "helmholtz":
        kb = parsed.param_at_extent(b_ext)
        out_c = np.zeros((max_deg + 1, m_pts), dtype=np.complex128)
        base_c = (0.5j / parsed.param) * np.exp(1j * kb * abs_x)
        rate_c = 1j * sgn_x * kb
        out_c[0] = base_c
        for a in range(1, max_deg + 1):
            out_c[a] = out_c[a - 1] * (rate_c / float(a))
        return out_c

    import sympy as sp

    x_sym = sp.Symbol("d0", real=True)
    expr: Any = (
        parsed.kernel.get_expression((x_sym,))
        * parsed.kernel.get_global_scaling_const()
    )
    expr = parsed.kernel.postprocess_at_target(expr, (x_sym,))
    subs: dict[Any, Any] = {}
    for k_name, k_val in parsed.kernel_extra_kwargs:
        subs[sp.Symbol(k_name)] = k_val
        subs[sp.Symbol(f"_spatial_constant_{k_name}")] = k_val
    if subs:
        expr = expr.subs(subs)
    expr_b: Any = expr.subs({x_sym: float(b_ext) * x_sym})
    dt = np.complex128 if parsed.is_complex else np.float64
    jet = _eval_sympy_taylor_jet_1d(expr_b, x_sym, dx, max_deg, dt)
    if jet is not None:
        return jet
    f_out = np.zeros((max_deg + 1, m_pts), dtype=dt)
    cur = expr_b
    for a in range(max_deg + 1):
        if a > 0:
            cur = sp.diff(cur, x_sym) / a
        fn = sp.lambdify((x_sym,), cur, "numpy")
        val = fn(dx)
        f_out[a] = np.broadcast_to(np.asarray(val, dtype=dt), (m_pts,))
    return f_out


def _apply_sumpy_source_derivs(kernel_obj: Any, expr: Any, d_sym: Any) -> Any:
    """Apply any wrapped ``AxisSourceDerivative`` layers as ``-d/dr_axis``."""
    import sympy as sp

    import sumpy.kernel as sk

    cur = kernel_obj
    out = expr
    while isinstance(cur, sk.KernelWrapper):
        if isinstance(cur, sk.AxisSourceDerivative):
            out = -sp.diff(out, d_sym[int(cur.axis)])
        cur = cur.inner_kernel
    return out


def _try_eval_deriv_chain_taylor(
    parsed: ParsedTaylorKernel,
    d_f64: np.ndarray,
    max_deg: int,
    b_ext: float,
) -> np.ndarray | None:
    """Fast analytical Taylor derivatives for derivative-wrapped or
    ``LiftedKernel`` scalar kernels (2D and 3D), avoiding slow ``sympy.diff``
    loops on adaptive List 3 / List 4 plans.
    """
    from volumential.fmm.taylor_m2l._lifting import (
        LiftedKernel,
        _extract_sumpy_axis_deriv_chain,
    )

    knl = parsed.kernel
    dim = parsed.dim
    if isinstance(knl, LiftedKernel):
        base_knl = knl.base_kernel
        terms = knl.diff_op.terms
        scale = float(knl.scale)
    else:
        unwrapped = _extract_sumpy_axis_deriv_chain(knl)
        if unwrapped is None:
            return None
        base_knl, diff_op = unwrapped
        terms = diff_op.terms
        scale = 1.0

    base_parsed = parse_taylor_kernel(
        base_knl, kernel_extra_kwargs=dict(parsed.kernel_extra_kwargs)
    )
    if base_parsed.kind not in ("laplace", "biharmonic", "yukawa", "helmholtz"):
        return None
    max_ord = max((sum(alpha) for alpha, _ in terms), default=0)
    f_base = eval_kernel_taylor_derivatives(
        base_parsed, d_f64, max_deg + max_ord, box_extent=b_ext
    )
    m_pts = int(d_f64.shape[0])
    out = np.zeros(((max_deg + 1,) * dim) + (m_pts,), dtype=f_base.dtype)
    idx_1d = np.arange(max_deg + 1, dtype=np.float64)
    for alpha, coeff in terms:
        ord_a = sum(alpha)
        factor = float(coeff) * scale / (b_ext**ord_a)
        slc: list[Any] = []
        w_prod: Any = np.float64(factor)
        for ax in range(dim):
            ka = int(alpha[ax])
            slc.append(slice(ka, max_deg + 1 + ka))
            if ka > 0:
                p_1d = np.ones(max_deg + 1, dtype=np.float64)
                for j in range(1, ka + 1):
                    p_1d = p_1d * (idx_1d + float(j))
                shape = [1] * (dim + 1)
                shape[ax] = max_deg + 1
                w_prod = w_prod * p_1d.reshape(shape)
        slc.append(slice(None))
        out = out + w_prod * f_base[tuple(slc)]
    return out


def _eval_kernel_taylor_derivatives_2d(
    parsed: ParsedTaylorKernel,
    d_f64: np.ndarray,
    max_deg: int,
    b_ext: float,
) -> np.ndarray:
    """Evaluate 2D scaled Taylor derivatives ``D^(a,b) G_b(d) / (a!b!)`` of
    shape ``(max_deg+1, max_deg+1, M)``.
    """
    kind = parsed.kind
    if kind == "laplace":
        return (-1.0 / (2.0 * math.pi)) * _taylor_log_r_2d_batch(
            d_f64, max_deg, b_ext
        )
    if kind == "biharmonic":
        return ((b_ext * b_ext) / (8.0 * math.pi)) * _taylor_r2_log_r_2d_batch(
            d_f64, max_deg, b_ext
        )
    if kind == "yukawa":
        return _taylor_bessel_2d_batch(
            d_f64, max_deg, parsed.param_at_extent(b_ext), is_helmholtz=False
        )
    if kind == "helmholtz":
        return _taylor_bessel_2d_batch(
            d_f64, max_deg, parsed.param_at_extent(b_ext), is_helmholtz=True
        )
    if kind in ("stokeslet", "elasticity"):
        ic, jc = parsed.tensor_comps
        nu_eff = 0.5 if kind == "stokeslet" else float(parsed.nu)
        # K_ij = (-1/(8*pi*(1-nu)*mu)) * (-(3-4*nu)*delta_ij ln(b*r) + r_i r_j/r^2)
        #      = (-1/(8*pi*(1-nu)*mu)) * (0.5 d_i d_j (r^2 ln(b*r))
        #                                 - (4-4*nu) delta_ij ln(b*r) - 0.5 d_ij)
        f_bih = _taylor_r2_log_r_2d_batch(d_f64, max_deg + 2, b_ext)
        out = 0.5 * _deriv_shift_taylor_2d(f_bih, max_deg, ic, jc)
        if ic == jc:
            out = out - (4.0 - 4.0 * nu_eff) * _taylor_log_r_2d_batch(
                d_f64, max_deg, b_ext
            )
            out[0, 0] = out[0, 0] - 0.5
        return out * (-1.0 / (8.0 * math.pi * (1.0 - nu_eff) * parsed.mu))
    if kind == "stresslet":
        ic, jc, kc = parsed.tensor_comps
        # T_ijk = (1/(pi*b)) * r_i r_j r_k / r^4
        # Using r_i r_j / r^2 = 0.5 d_i d_j (r^2 ln r) - delta_ij (ln r + 0.5)
        # and d_k(r_i r_j / r^2) = (d_ik r_j + d_jk r_i)/r^2 - 2 r_i r_j r_k/r^4:
        # 2 r_i r_j r_k / r^4 = delta_ik d_j(ln r) + delta_jk d_i(ln r)
        #                       - d_k(0.5 d_i d_j (r^2 ln r) - delta_ij ln r)
        f_bih = _taylor_r2_log_r_2d_batch(d_f64, max_deg + 3, b_ext)
        f_ij = 0.5 * _deriv_shift_taylor_2d(f_bih, max_deg + 1, ic, jc)
        m_pts = int(d_f64.shape[0])
        out = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=np.float64)
        idx = np.arange(max_deg + 1, dtype=np.float64)
        if kc == 0:
            out = -(idx[:, None, None] + 1.0) * f_ij[1 : max_deg + 2, : max_deg + 1]
        else:
            out = -(idx[None, :, None] + 1.0) * f_ij[: max_deg + 1, 1 : max_deg + 2]
        if len({ic, jc, kc}) < 3:
            f_log = _taylor_log_r_2d_batch(d_f64, max_deg + 1, b_ext)
            for ax_d in (
                ([kc] if ic == jc else [])
                + ([jc] if ic == kc else [])
                + ([ic] if jc == kc else [])
            ):
                if ax_d == 0:
                    out = (
                        out
                        + (idx[:, None, None] + 1.0)
                        * f_log[1 : max_deg + 2, : max_deg + 1]
                    )
                else:
                    out = (
                        out
                        + (idx[None, :, None] + 1.0)
                        * f_log[: max_deg + 1, 1 : max_deg + 2]
                    )
        return out * (0.5 / (math.pi * b_ext))

    fast_lifted = _try_eval_deriv_chain_taylor(parsed, d_f64, max_deg, b_ext)
    if fast_lifted is not None:
        return fast_lifted

    import sympy as sp

    import sumpy.symbolic as sym

    d_sym: Any = sym.make_sym_vector("d", 2)
    expr: Any = (
        parsed.kernel.get_expression(d_sym)
        * parsed.kernel.get_global_scaling_const()
    )
    expr = parsed.kernel.postprocess_at_target(expr, d_sym)
    expr = _apply_sumpy_source_derivs(parsed.kernel, expr, d_sym)
    subs: dict[Any, Any] = {}
    for k_name, k_val in parsed.kernel_extra_kwargs:
        subs[sym.Symbol(k_name)] = k_val
        subs[sym.Symbol(f"_spatial_constant_{k_name}")] = k_val
    if subs:
        expr = expr.subs(subs)
    expr_b: Any = expr.subs({d_sym[a]: float(b_ext) * d_sym[a] for a in range(2)})
    m_pts = int(d_f64.shape[0])
    dt = np.complex128 if parsed.is_complex else np.float64
    f_out = np.zeros((max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    cache_expr: dict[tuple[int, int], Any] = {(0, 0): expr_b}
    for n in range(max_deg + 1):
        for a in range(n + 1):
            b = n - a
            if n > 0:
                if a >= 1:
                    cache_expr[(a, b)] = (
                        sp.diff(cache_expr[(a - 1, b)], d_sym[0]) / a
                    )
                else:
                    cache_expr[(a, b)] = (
                        sp.diff(cache_expr[(a, b - 1)], d_sym[1]) / b
                    )
            fn = sp.lambdify((d_sym[0], d_sym[1]), cache_expr[(a, b)], "numpy")
            val = fn(d_f64[:, 0], d_f64[:, 1])
            f_out[a, b] = np.broadcast_to(np.asarray(val, dtype=dt), (m_pts,))
    return f_out


def eval_kernel_taylor_derivatives(
    parsed: ParsedTaylorKernel,
    d_arr: np.ndarray,
    max_deg: int,
    *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Evaluate scaled Taylor derivatives ``D^alpha G_b(d) / alpha!`` for
    ``|alpha| <= max_deg`` in 1D, 2D, or 3D.

    Returns an array of shape ``(max_deg+1,) * dim + (M,)`` evaluated at
    dimensionless displacements ``d_arr`` of shape ``(M, dim)`` for a box of
    extent ``box_extent``.
    """
    d_f64 = np.ascontiguousarray(d_arr, dtype=np.float64)
    b_ext = float(box_extent)
    if parsed.dim == 1:
        return _eval_kernel_taylor_derivatives_1d(parsed, d_f64, max_deg, b_ext)
    if parsed.dim == 2:
        return _eval_kernel_taylor_derivatives_2d(parsed, d_f64, max_deg, b_ext)

    kind = parsed.kind
    if kind == "laplace":
        return _taylor_power_r_batch(
            d_f64, max_deg, -1.0, 1.0 / (4.0 * math.pi * b_ext)
        )
    if kind == "biharmonic":
        return _taylor_power_r_batch(d_f64, max_deg, 1.0, -b_ext / (8.0 * math.pi))
    if kind == "yukawa":
        kb = parsed.param_at_extent(b_ext)
        return _taylor_exp_over_r_batch(d_f64, max_deg, -kb) * (1.0 / b_ext)
    if kind == "helmholtz":
        kb = parsed.param_at_extent(b_ext)
        return _taylor_exp_over_r_batch(d_f64, max_deg, 1j * kb) * (1.0 / b_ext)
    if kind in ("stokeslet", "elasticity"):
        ic, jc = parsed.tensor_comps
        f_r = _taylor_power_r_batch(d_f64, max_deg + 2, 1.0, 1.0)
        d2_r = _deriv_shift_taylor(f_r, max_deg, ic, jc)
        coeff_d2 = 1.0 if kind == "stokeslet" else 1.0 / (2.0 * (1.0 - parsed.nu))
        out = -coeff_d2 * d2_r
        if ic == jc:
            f_invr = _taylor_power_r_batch(d_f64, max_deg, -1.0, 1.0)
            out = out + 2.0 * f_invr
        return out * (-1.0 / (8.0 * math.pi * parsed.mu * b_ext))
    if kind == "stresslet":
        ic, jc, kc = parsed.tensor_comps
        # T_ijk = (1/(4*pi*b^2)) * (d_i d_j d_k r - (delta_ij d_k + delta_ik d_j
        #                            + delta_jk d_i)(1/r))
        f_r = _taylor_power_r_batch(d_f64, max_deg + 3, 1.0, 1.0)
        d2_r = _deriv_shift_taylor(f_r, max_deg + 1, ic, jc)
        idx = np.arange(max_deg + 1, dtype=np.float64)
        s0 = slice(0, max_deg + 1)
        s1 = slice(1, max_deg + 2)
        if kc == 0:
            out = (idx[:, None, None, None] + 1.0) * d2_r[s1, s0, s0]
        elif kc == 1:
            out = (idx[None, :, None, None] + 1.0) * d2_r[s0, s1, s0]
        else:
            out = (idx[None, None, :, None] + 1.0) * d2_r[s0, s0, s1]
        if len({ic, jc, kc}) < 3:
            f_invr = _taylor_power_r_batch(d_f64, max_deg + 1, -1.0, 1.0)
            for ax_d in (
                ([kc] if ic == jc else [])
                + ([jc] if ic == kc else [])
                + ([ic] if jc == kc else [])
            ):
                if ax_d == 0:
                    out = out - (idx[:, None, None, None] + 1.0) * f_invr[s1, s0, s0]
                elif ax_d == 1:
                    out = out - (idx[None, :, None, None] + 1.0) * f_invr[s0, s1, s0]
                else:
                    out = out - (idx[None, None, :, None] + 1.0) * f_invr[s0, s0, s1]
        return out * (1.0 / (4.0 * math.pi * b_ext * b_ext))

    fast_lifted = _try_eval_deriv_chain_taylor(parsed, d_f64, max_deg, b_ext)
    if fast_lifted is not None:
        return fast_lifted

    import sympy as sp

    import sumpy.symbolic as sym

    d_sym: Any = sym.make_sym_vector("d", 3)
    expr: Any = (
        parsed.kernel.get_expression(d_sym)
        * parsed.kernel.get_global_scaling_const()
    )
    expr = parsed.kernel.postprocess_at_target(expr, d_sym)
    expr = _apply_sumpy_source_derivs(parsed.kernel, expr, d_sym)
    subs: dict[Any, Any] = {}
    for k_name, k_val in parsed.kernel_extra_kwargs:
        subs[sym.Symbol(k_name)] = k_val
        subs[sym.Symbol(f"_spatial_constant_{k_name}")] = k_val
    if subs:
        expr = expr.subs(subs)
    expr_b: Any = expr.subs({d_sym[a]: float(b_ext) * d_sym[a] for a in range(3)})
    m_pts = int(d_f64.shape[0])
    dt = np.complex128 if parsed.is_complex else np.float64
    f_out = np.zeros((max_deg + 1, max_deg + 1, max_deg + 1, m_pts), dtype=dt)
    cache_expr: dict[tuple[int, int, int], Any] = {(0, 0, 0): expr_b}
    for n in range(max_deg + 1):
        for a in range(n + 1):
            for b in range(n - a + 1):
                g = n - a - b
                if n > 0:
                    if a >= 1:
                        cache_expr[(a, b, g)] = (
                            sp.diff(cache_expr[(a - 1, b, g)], d_sym[0]) / a
                        )
                    elif b >= 1:
                        cache_expr[(a, b, g)] = (
                            sp.diff(cache_expr[(a, b - 1, g)], d_sym[1]) / b
                        )
                    else:
                        cache_expr[(a, b, g)] = (
                            sp.diff(cache_expr[(a, b, g - 1)], d_sym[2]) / g
                        )
                fn = sp.lambdify(
                    (d_sym[0], d_sym[1], d_sym[2]), cache_expr[(a, b, g)], "numpy"
                )
                f_out[a, b, g] = fn(d_f64[:, 0], d_f64[:, 1], d_f64[:, 2])
    return f_out


@lru_cache(maxsize=64)
def _symbolic_kernel_callable(
    kernel: Any,
    dim: int,
    kernel_extra_kwargs: tuple[tuple[str, Any], ...],
) -> Any:
    """Compile and cache a vectorized NumPy evaluator for a symbolic kernel."""
    import sympy as sp

    if dim == 1:
        x_sym = sp.Symbol("d0", real=True)
        expr: Any = (
            kernel.get_expression((x_sym,)) * kernel.get_global_scaling_const()
        )
        expr = kernel.postprocess_at_target(expr, (x_sym,))
        subs: dict[Any, Any] = {}
        for k_name, k_val in kernel_extra_kwargs:
            subs[sp.Symbol(k_name)] = k_val
            subs[sp.Symbol(f"_spatial_constant_{k_name}")] = k_val
        if subs:
            expr = expr.subs(subs)
        return sp.lambdify((x_sym,), expr, "numpy")

    import sumpy.symbolic as sym

    d_sym: Any = sym.make_sym_vector("d", dim)
    expr = kernel.get_expression(d_sym) * kernel.get_global_scaling_const()
    expr = kernel.postprocess_at_target(expr, d_sym)
    subs = {}
    for k_name, k_val in kernel_extra_kwargs:
        subs[sym.Symbol(k_name)] = k_val
        subs[sym.Symbol(f"_spatial_constant_{k_name}")] = k_val
    if subs:
        expr = expr.subs(subs)
    return sp.lambdify(tuple(d_sym[ax] for ax in range(dim)), expr, "numpy")


def eval_kernel_direct(
    parsed: ParsedTaylorKernel,
    diff: np.ndarray,
) -> np.ndarray:
    """Evaluate the physical free-space kernel :math:`G(\\mathbf{r})` at
    displacements *diff* ``(..., dim)`` in 1D, 2D, or 3D.
    """
    kind = parsed.kind
    d_arr = np.asarray(diff, dtype=np.float64)

    if parsed.dim == 1:
        x = d_arr[..., 0] if (d_arr.ndim >= 1 and d_arr.shape[-1] == 1) else d_arr
        r = np.abs(x)
        if kind == "laplace":
            return -0.5 * r
        if kind == "biharmonic":
            return (1.0 / 12.0) * (r**3)
        if kind == "yukawa":
            return (0.5 / parsed.param) * np.exp(-parsed.param * r)
        if kind == "helmholtz":
            return (0.5j / parsed.param) * np.exp(1j * parsed.param * r)
        fn = _symbolic_kernel_callable(parsed.kernel, 1, parsed.kernel_extra_kwargs)
        return np.asarray(fn(x))

    if parsed.dim == 2:
        from scipy.special import hankel1, k0

        x = d_arr[..., 0]
        y = d_arr[..., 1]
        r2 = x * x + y * y
        r = np.sqrt(r2)
        if kind == "laplace":
            return (-1.0 / (2.0 * math.pi)) * np.log(r)
        if kind == "biharmonic":
            return (1.0 / (8.0 * math.pi)) * r2 * np.log(r)
        if kind == "yukawa":
            return (1.0 / (2.0 * math.pi)) * k0(parsed.param * r)
        if kind == "helmholtz":
            return (0.25j) * hankel1(0, parsed.param * r)
        if kind in ("stokeslet", "elasticity"):
            ic, jc = parsed.tensor_comps
            coords = (x, y)
            delta = 1.0 if ic == jc else 0.0
            nu_eff = 0.5 if kind == "stokeslet" else float(parsed.nu)
            return (-1.0 / (8.0 * math.pi * (1.0 - nu_eff) * parsed.mu)) * (
                -(3.0 - 4.0 * nu_eff) * delta * np.log(r)
                + (coords[ic] * coords[jc]) / r2
            )
        if kind == "stresslet":
            ic, jc, kc = parsed.tensor_comps
            coords = (x, y)
            return (
                (1.0 / math.pi) * (coords[ic] * coords[jc] * coords[kc]) / (r2 * r2)
            )
        fn = _symbolic_kernel_callable(parsed.kernel, 2, parsed.kernel_extra_kwargs)
        return np.asarray(fn(x, y))

    x = d_arr[..., 0]
    y = d_arr[..., 1]
    z = d_arr[..., 2]
    r = np.sqrt(x * x + y * y + z * z)
    if kind == "laplace":
        return 1.0 / (4.0 * math.pi * r)
    if kind == "biharmonic":
        return -r / (8.0 * math.pi)
    if kind == "yukawa":
        return np.exp(-parsed.param * r) / (4.0 * math.pi * r)
    if kind == "helmholtz":
        return np.exp(1j * parsed.param * r) / (4.0 * math.pi * r)
    if kind in ("stokeslet", "elasticity"):
        ic, jc = parsed.tensor_comps
        coords = (x, y, z)
        delta = 1.0 if ic == jc else 0.0
        if kind == "stokeslet":
            return (-1.0 / (8.0 * math.pi * parsed.mu)) * (
                delta / r + (coords[ic] * coords[jc]) / (r**3)
            )
        coeff = 1.0 / (2.0 * (1.0 - parsed.nu))
        return (-1.0 / (8.0 * math.pi * parsed.mu)) * (
            (2.0 - coeff) * delta / r + coeff * (coords[ic] * coords[jc]) / (r**3)
        )
    if kind == "stresslet":
        ic, jc, kc = parsed.tensor_comps
        coords = (x, y, z)
        return (
            (3.0 / (4.0 * math.pi)) * (coords[ic] * coords[jc] * coords[kc]) / (r**5)
        )
    fn = _symbolic_kernel_callable(parsed.kernel, 3, parsed.kernel_extra_kwargs)
    return np.asarray(fn(x, y, z))


def build_taylor_m2l_matrices(
    parsed: ParsedTaylorKernel,
    basis: TaylorBasisSpec,
    d_arr: np.ndarray,
    *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact equilibrated PDE-compressed M2L matrices ``T_all (M, n_modes,
    n_modes)`` in 1D, 2D, or 3D.

    For each displacement ``d_arr[m]``, the matrix ``T_all[m]`` satisfies

    .. math::

        G(b(\\mathbf{d}_m + \\mathbf{v} - \\mathbf{u}))
        \\approx \\tilde{\\mathbf{B}}(\\mathbf{v})^T\\, T_{\\text{all}}[m]\\,
        \\tilde{\\mathbf{B}}(\\mathbf{u})

    to Taylor order :math:`p = \\text{basis.order}`.
    """
    if parsed.dim != basis.dim:
        raise ValueError(
            f"parsed.dim={parsed.dim} does not match basis.dim={basis.dim}"
        )
    d = basis.dim
    p = basis.order
    f_arr = eval_kernel_taylor_derivatives(
        parsed, d_arr, 2 * p, box_extent=box_extent
    )
    ci = np.asarray(basis.comp_ids, dtype=np.int32)
    degs = basis.degrees
    facts = np.array([math.factorial(k) for k in range(2 * p + 1)], dtype=np.float64)

    idx_axes = tuple(ci[:, ax][:, None] + ci[:, ax][None, :] for ax in range(d))
    fact_prod = facts[idx_axes[0]]
    for ax in range(1, d):
        fact_prod = fact_prod * facts[idx_axes[ax]]

    mult = (
        ((-1.0) ** degs[None, :])
        * (basis.rho ** (degs[:, None] + degs[None, :]))
        * fact_prod
        * basis.b_norms[:, None]
        * basis.b_norms[None, :]
    )
    f_sel = f_arr[(*idx_axes, slice(None))]
    t_all = np.transpose(f_sel, (2, 0, 1)) * mult[None, :, :]
    return np.ascontiguousarray(t_all)


__all__ = [
    "DEFAULT_RHO",
    "FallbackConditioningReport",
    "ParsedTaylorKernel",
    "SymbolicKernel1D",
    "TaylorBasisSpec",
    "audit_operator_conditioning",
    "audit_sparse_pack",
    "build_taylor_axis_swaps",
    "build_taylor_basis",
    "build_taylor_m2l_matrices",
    "build_taylor_octant_m2m",
    "equilibrate_operator_pair_verified",
    "eval_kernel_direct",
    "eval_kernel_taylor_derivatives",
    "eval_taylor_basis",
    "pack_sparse_block_matrix",
    "pack_sparse_block_verified",
    "parse_taylor_kernel",
    "walsh_hadamard",
    "walsh_hadamard_8",
]
