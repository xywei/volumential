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
    given as a SymPy expression in *var*.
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
            return (
                self.expr.subs({free[0]: dist_vec[0]})
                if len(free) == 1
                else self.expr
            )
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
    """Normalized metadata describing a 1D, 2D, or 3D kernel for Taylor FMM."""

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
        """Return dimensionless 2nd-order PDE shift :math:`\\sigma_b`."""
        kb = self.param * float(box_extent)
        if self.kind == "yukawa" or self.pde_shift_sign > 0:
            return kb * kb
        if self.kind == "helmholtz" or self.pde_shift_sign < 0:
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


def _make_parsed(
    kernel: Any,
    kind: str,
    dim: int,
    kkw: dict[str, Any],
    *,
    pde_order: int = 0,
    is_complex: bool = False,
    is_homogeneous: bool = False,
    homogeneity_power: int = 0,
    is_isotropic: bool = True,
    param: float = 0.0,
    mu: float = 1.0,
    nu: float = 0.0,
    tensor_comps: tuple[int, ...] = (),
    pde_shift_sign: int = 0,
) -> ParsedTaylorKernel:
    """Construct a normalized :class:`ParsedTaylorKernel` record."""
    return ParsedTaylorKernel(
        kernel=kernel,
        kind=kind,
        pde_order=pde_order,
        is_complex=is_complex,
        is_homogeneous=is_homogeneous,
        homogeneity_power=homogeneity_power,
        is_isotropic=is_isotropic,
        param=param,
        mu=mu,
        nu=nu,
        tensor_comps=tensor_comps,
        kernel_extra_kwargs=tuple(sorted(kkw.items())),
        dim=dim,
        pde_shift_sign=pde_shift_sign,
    )


def _req_positive(val: float, label: str) -> float:
    """Validate a strictly positive scalar parameter."""
    out = float(val)
    if out <= 0.0:
        raise ValueError(f"{label} requires positive value, got {out!r}")
    return out


def _parse_comp_suffix(kt: str, n: int) -> tuple[int, ...]:
    """Parse trailing ``_ijk`` tensor component digits from *kt*."""
    if "_" in kt:
        parts = kt.split("_", 1)[1]
        if len(parts) == n and parts.isdigit():
            return tuple(int(c) for c in parts)
    return (0,) * n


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
        if kt not in ("laplace", "yukawa", "helmholtz", "biharmonic"):
            raise ValueError(f"unknown 1D kernel_type={kernel_type!r}")
        if kt == "yukawa":
            kkw.setdefault("lam", _req_positive(kkw.get("lam", kappa), "Yukawa"))
        elif kt == "helmholtz":
            kkw.setdefault(
                "k", _req_positive(kkw.get("k", helmholtz_k), "Helmholtz")
            )
        kernel = SymbolicKernel1D(
            kind=kt, is_complex_valued=(kt == "helmholtz"), name=f"{kt}_1d"
        )

    kind_attr = str(getattr(kernel, "kind", "")).strip().lower()
    knl_name = type(kernel).__name__.lower()
    matched = kind_attr or next(
        (
            k
            for k in ("laplace", "yukawa", "helmholtz", "biharmonic")
            if k in knl_name
        ),
        "",
    )
    if matched == "laplace":
        return _make_parsed(
            kernel,
            "laplace",
            1,
            kkw,
            pde_order=2,
            is_homogeneous=True,
            homogeneity_power=1,
        )
    if matched == "yukawa":
        kap = _req_positive(kkw.get("lam", kappa), "Yukawa")
        kkw.setdefault("lam", kap)
        return _make_parsed(kernel, "yukawa", 1, kkw, pde_order=2, param=kap)
    if matched == "helmholtz":
        kv = _req_positive(kkw.get("k", helmholtz_k), "Helmholtz")
        kkw.setdefault("k", kv)
        return _make_parsed(
            kernel, "helmholtz", 1, kkw, pde_order=2, is_complex=True, param=kv
        )
    if matched == "biharmonic":
        return _make_parsed(
            kernel,
            "biharmonic",
            1,
            kkw,
            pde_order=4,
            is_homogeneous=True,
            homogeneity_power=3,
        )

    is_even_1d = False
    if getattr(kernel, "expr", None) is not None:
        try:
            x_chk = sp.Symbol("_chk_x_1d", real=True)
            ex_p = kernel.get_expression((x_chk,))
            ex_n = kernel.get_expression((-x_chk,))
            is_even_1d = bool(sp.simplify(ex_p - ex_n) == 0)
        except (TypeError, ValueError, AttributeError):
            is_even_1d = False
    return _make_parsed(
        kernel,
        "symbolic",
        1,
        kkw,
        is_complex=bool(getattr(kernel, "is_complex_valued", False)),
        is_isotropic=is_even_1d,
    )


def _instantiate_sumpy_kernel(
    sk: Any, kt: str, dim: int, kappa: float, helmholtz_k: float, kkw: dict[str, Any]
) -> Any:
    """Instantiate a 2D/3D :mod:`sumpy` kernel from string *kt*."""
    if kt == "laplace":
        return sk.LaplaceKernel(dim)
    if kt == "yukawa":
        kkw.setdefault("lam", _req_positive(kkw.get("lam", kappa), "Yukawa"))
        return sk.YukawaKernel(dim)
    if kt == "helmholtz":
        kkw.setdefault("k", _req_positive(kkw.get("k", helmholtz_k), "Helmholtz"))
        return sk.HelmholtzKernel(dim)
    if kt == "biharmonic":
        return sk.BiharmonicKernel(dim)
    if kt.startswith("stokeslet"):
        cls = getattr(sk, "StokesletComponentKernel", sk.StokesletKernel)
        kkw.setdefault("mu", 1.0)
        return cls(dim, *_parse_comp_suffix(kt, 2))
    if kt.startswith(("elasticity", "kelvin")):
        cls = getattr(sk, "ElasticityComponentKernel", sk.ElasticityKernel)
        kkw.setdefault("mu", 1.0)
        kkw.setdefault("nu", 0.25)
        return cls(dim, *_parse_comp_suffix(kt, 2))
    if kt.startswith("stresslet"):
        cls = getattr(sk, "StressletComponentKernel", sk.StressletKernel)
        kkw.setdefault("mu", 1.0)
        return cls(dim, *_parse_comp_suffix(kt, 3))
    raise ValueError(f"unknown kernel_type={kt!r}")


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
            dim_r = _check_taylor_dim(int(getattr(kernel, "dim", 3)))
        else:
            dim_r = 1 if isinstance(kernel, sp.Basic) else 3
    else:
        dim_r = _check_taylor_dim(dim)

    if kernel is not None and not isinstance(kernel, sp.Basic):
        k_dim_attr = getattr(kernel, "dim", None)
        if k_dim_attr is not None and _check_taylor_dim(int(k_dim_attr)) != dim_r:
            raise ValueError(
                f"kernel dim={k_dim_attr} does not match requested dim={dim_r}"
            )

    if dim_r == 1:
        return _parse_1d_kernel(
            kernel,
            kernel_type=kernel_type,
            kappa=kappa,
            helmholtz_k=helmholtz_k,
            kkw=kkw,
        )

    if kernel is None:
        kernel = _instantiate_sumpy_kernel(
            sk,
            (kernel_type or "laplace").strip().lower(),
            dim_r,
            kappa,
            helmholtz_k,
            kkw,
        )

    k_dim = _check_taylor_dim(int(getattr(kernel, "dim", dim_r)))
    if k_dim != dim_r:
        raise ValueError(f"kernel dim={k_dim} does not match requested dim={dim_r}")

    knl_name = type(kernel).__name__.lower()
    get_base = getattr(kernel, "get_base_kernel", None)
    base_knl = get_base() if callable(get_base) else kernel
    has_deriv = base_knl != kernel

    if not has_deriv:
        if isinstance(kernel, sk.LaplaceKernel) or knl_name in (
            "laplacekernel",
            "laplace",
        ):
            return _make_parsed(
                kernel,
                "laplace",
                k_dim,
                kkw,
                pde_order=2,
                is_homogeneous=(k_dim == 3),
                homogeneity_power=(-1 if k_dim == 3 else 0),
            )
        if isinstance(kernel, sk.YukawaKernel) or knl_name in (
            "yukawakernel",
            "yukawa",
        ):
            lam_name = str(getattr(kernel, "yukawa_lambda_name", "lam"))
            kap = _req_positive(
                kkw.get(lam_name, kkw.get("lam", kappa)), f"Yukawa {lam_name}"
            )
            kkw.setdefault(lam_name, kap)
            return _make_parsed(kernel, "yukawa", k_dim, kkw, pde_order=2, param=kap)
        if isinstance(kernel, sk.HelmholtzKernel) or knl_name in (
            "helmholtzkernel",
            "helmholtz",
        ):
            k_name = str(getattr(kernel, "helmholtz_k_name", "k"))
            kv = _req_positive(
                kkw.get(k_name, kkw.get("k", helmholtz_k)), f"Helmholtz {k_name}"
            )
            kkw.setdefault(k_name, kv)
            return _make_parsed(
                kernel,
                "helmholtz",
                k_dim,
                kkw,
                pde_order=2,
                is_complex=True,
                param=kv,
            )
        if isinstance(kernel, sk.BiharmonicKernel) or knl_name in (
            "biharmonickernel",
            "biharmonic",
        ):
            return _make_parsed(
                kernel,
                "biharmonic",
                k_dim,
                kkw,
                pde_order=4,
                is_homogeneous=(k_dim == 3),
                homogeneity_power=(1 if k_dim == 3 else 0),
            )
        if "stokeslet" in knl_name:
            mu_n = str(getattr(kernel, "viscosity_mu_name", "mu"))
            mu_v = float(kkw.get(mu_n, kkw.get("mu", 1.0)))
            kkw.setdefault(mu_n, mu_v)
            return _make_parsed(
                kernel,
                "stokeslet",
                k_dim,
                kkw,
                pde_order=4,
                is_homogeneous=(k_dim == 3),
                homogeneity_power=(-1 if k_dim == 3 else 0),
                is_isotropic=False,
                mu=mu_v,
                tensor_comps=(
                    int(getattr(kernel, "icomp", 0)),
                    int(getattr(kernel, "jcomp", 0)),
                ),
            )
        if "elasticity" in knl_name or "kelvin" in knl_name:
            mu_v = float(kkw.get("mu", 1.0))
            nu_v = float(kkw.get("nu", 0.25))
            kkw.setdefault("mu", mu_v)
            kkw.setdefault("nu", nu_v)
            return _make_parsed(
                kernel,
                "elasticity",
                k_dim,
                kkw,
                pde_order=4,
                is_homogeneous=(k_dim == 3),
                homogeneity_power=(-1 if k_dim == 3 else 0),
                is_isotropic=False,
                mu=mu_v,
                nu=nu_v,
                tensor_comps=(
                    int(getattr(kernel, "icomp", 0)),
                    int(getattr(kernel, "jcomp", 0)),
                ),
            )
        if "stresslet" in knl_name:
            mu_v = float(kkw.get("mu", 1.0))
            kkw.setdefault("mu", mu_v)
            return _make_parsed(
                kernel,
                "stresslet",
                k_dim,
                kkw,
                pde_order=4,
                is_homogeneous=True,
                homogeneity_power=-(k_dim - 1),
                is_isotropic=False,
                mu=mu_v,
                tensor_comps=(
                    int(getattr(kernel, "icomp", 0)),
                    int(getattr(kernel, "jcomp", 0)),
                    int(getattr(kernel, "kcomp", 0)),
                ),
            )

    base_name = type(base_knl).__name__.lower()
    d_pde, d_param, d_sign = 0, 0.0, 0
    if has_deriv and k_dim in (2, 3):
        if "laplace" in base_name:
            d_pde = 2
        elif "yukawa" in base_name:
            lam_n = str(getattr(base_knl, "yukawa_lambda_name", "lam"))
            kap = float(kkw.get(lam_n, kkw.get("lam", kappa)))
            if kap > 0.0:
                kkw.setdefault(lam_n, kap)
                d_pde, d_param, d_sign = 2, kap, 1
        elif "biharmonic" in base_name:
            d_pde = 4

    is_cplx = (
        False if d_sign > 0 else bool(getattr(kernel, "is_complex_valued", False))
    )
    return _make_parsed(
        kernel,
        "symbolic",
        k_dim,
        kkw,
        pde_order=d_pde,
        is_complex=is_cplx,
        is_isotropic=False,
        param=d_param,
        pde_shift_sign=d_sign,
    )
