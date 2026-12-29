# SPDX-License-Identifier: MIT
"""Symbolic kernel descriptors and PDE classification for Cartesian Taylor M2L."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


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


