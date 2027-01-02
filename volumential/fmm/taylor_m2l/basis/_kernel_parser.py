# SPDX-License-Identifier: MIT
"""Symbolic kernel descriptors and PDE classification for Taylor M2L."""

from __future__ import annotations

import contextlib
import importlib
from dataclasses import dataclass, make_dataclass
from typing import Any


DEFAULT_RHO: float = 0.5
_BUILTIN_1D = ("laplace", "yukawa", "helmholtz", "biharmonic")

def _bind_subpackage(
    pkg_globals: dict[str, Any], pkg_name: str, submods: tuple[str, ...],
    public_all: list[str], extra: dict[str, Any] | None = None,
) -> None:
    pub, mod_t = set(public_all), type(importlib)
    for sub in submods:
        mod = importlib.import_module(f"{pkg_name}.{sub}")
        pkg_globals[sub] = mod
        for name, obj in vars(mod).items():
            if name.startswith("__") or isinstance(obj, mod_t):
                continue
            m = getattr(obj, "__module__", "")
            if name in pub or m.startswith(f"{pkg_name}."):
                pkg_globals[name] = obj
                if name in pub and m.startswith(f"{pkg_name}."):
                    with contextlib.suppress(AttributeError, TypeError):
                        obj.__module__ = pkg_name
            elif name.startswith("_"):
                pkg_globals.setdefault(name, obj)
    if extra:
        pkg_globals.update(extra)

@dataclass(frozen=True)
class SymbolicKernel1D:
    """Lightweight 1D kernel descriptor for :func:`parse_taylor_kernel`."""

    expr: Any = None
    var: Any = None
    kind: str = "symbolic"
    is_complex_valued: bool = False
    name: str = "symbolic_1d"
    dim: int = 1

    def get_expression(self, dist_vec: Any) -> Any:
        """Return symbolic kernel expression evaluated at *dist_vec*."""
        if self.expr is None:
            raise ValueError(f"SymbolicKernel1D({self.name!r}) has no expr")
        if self.var is not None:
            return self.expr.subs({self.var: dist_vec[0]})
        fs = sorted(self.expr.free_symbols, key=lambda s: s.name)
        return self.expr.subs({fs[0]: dist_vec[0]}) if len(fs) == 1 else self.expr
    def get_global_scaling_const(self) -> float:
        """Return global scaling constant (``1.0`` for symbolic kernels)."""
        return 1.0
    def postprocess_at_target(self, expr: Any, dist_vec: Any) -> Any:
        """Identity postprocessing hook matching :mod:`sumpy` kernels."""
        _ = dist_vec
        return expr

class ParsedTaylorKernel(make_dataclass("_ParsedBase", [
    ("kernel", Any), ("kind", str), ("pde_order", int, 0),
    ("is_complex", bool, False), ("is_homogeneous", bool, False),
    ("homogeneity_power", int, 0), ("is_isotropic", bool, True),
    ("param", float, 0.0), ("mu", float, 1.0), ("nu", float, 0.0),
    ("tensor_comps", tuple[int, ...], ()),
    ("kernel_extra_kwargs", tuple[tuple[str, Any], ...], ()),
    ("dim", int, 3), ("pde_shift_sign", int, 0),
], frozen=True)):
    """Normalized metadata describing a 1D, 2D, or 3D kernel for Taylor FMM."""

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
        return (
            1.0 / float(box_extent)
            if (self.dim == 3 and self.kind in ("yukawa", "helmholtz")) else 1.0
        )
    def param_at_extent(self, box_extent: float) -> float:
        """Return dimensionless wavenumber :math:`\\kappa b` or :math:`k b`."""
        return self.param * float(box_extent)

def _check_taylor_dim(dim: int) -> int:
    if (d := int(dim)) not in (1, 2, 3):
        raise ValueError(f"TaylorM2L supports dim in (1, 2, 3), got {dim!r}")
    return d

def _make_parsed(
    kernel: Any, kind: str, dim: int, kkw: dict[str, Any], **kw: Any
) -> ParsedTaylorKernel:
    return ParsedTaylorKernel(
        kernel=kernel, kind=kind, dim=dim,
        kernel_extra_kwargs=tuple(sorted(kkw.items())), **kw,
    )

def _param_kv(
    kkw: dict[str, Any], kind: str, kappa: float, hk: float, attr: str = ""
) -> float:
    k0, dflt, lbl = (("k", hk, "Helmholtz") if kind == "helmholtz"
                     else ("lam", kappa, "Yukawa"))
    if (pv := float(kkw.get(kn := attr or k0, kkw.get(k0, dflt)))) <= 0.0:
        raise ValueError(f"{lbl} {kn} requires positive value, got {pv!r}")
    kkw.setdefault(kn, pv)
    return pv

def _parse_1d_kernel(
    kernel: Any, kt: str | None, kappa: float, hk: float, kkw: dict[str, Any],
) -> ParsedTaylorKernel:
    import sympy as sp

    if isinstance(kernel, sp.Basic):
        kernel = SymbolicKernel1D(
            expr=kernel, name=str(kernel),
            is_complex_valued=bool(getattr(kernel, "has", lambda *_: False)(sp.I)),
        )
    elif kernel is None:
        if (kt_l := (kt or "laplace").strip().lower()) not in _BUILTIN_1D:
            raise ValueError(f"unknown 1D kernel_type={kt!r}")
        if kt_l in ("yukawa", "helmholtz"):
            _param_kv(kkw, kt_l, kappa, hk)
        kernel = SymbolicKernel1D(
            kind=kt_l, is_complex_valued=(kt_l == "helmholtz"), name=f"{kt_l}_1d"
        )
    kn = type(kernel).__name__.lower()
    m = str(getattr(kernel, "kind", "")).strip().lower() or next(
        (k for k in _BUILTIN_1D if k in kn), ""
    )
    if m in ("laplace", "biharmonic"):
        b = m == "biharmonic"
        return _make_parsed(
            kernel, m, 1, kkw, pde_order=(4 if b else 2),
            is_homogeneous=True, homogeneity_power=(3 if b else 1),
        )
    if m in ("yukawa", "helmholtz"):
        return _make_parsed(
            kernel, m, 1, kkw, pde_order=2, is_complex=(m == "helmholtz"),
            param=_param_kv(kkw, m, kappa, hk),
        )
    is_even = False
    if getattr(kernel, "expr", None) is not None:
        with contextlib.suppress(TypeError, ValueError, AttributeError):
            xc = sp.Symbol("_chk_x_1d", real=True)
            df = kernel.get_expression((xc,)) - kernel.get_expression((-xc,))
            is_even = bool(sp.simplify(df) == 0)
    return _make_parsed(
        kernel, "symbolic", 1, kkw, is_isotropic=is_even,
        is_complex=bool(getattr(kernel, "is_complex_valued", False)),
    )

def _instantiate_sumpy_kernel(
    sk: Any, kt: str, dim: int, kappa: float, hk: float, kkw: dict[str, Any]
) -> Any:
    if kt in _BUILTIN_1D:
        if kt in ("yukawa", "helmholtz"):
            _param_kv(kkw, kt, kappa, hk)
        return {
            "laplace": sk.LaplaceKernel, "biharmonic": sk.BiharmonicKernel,
            "yukawa": sk.YukawaKernel, "helmholtz": sk.HelmholtzKernel,
        }[kt](dim)
    for prefs, c1, c2, nc, ex in (
        (("stokeslet",), "StokesletComponentKernel", "StokesletKernel", 2,
         {"mu": 1.0}),
        (("elasticity", "kelvin"), "ElasticityComponentKernel", "ElasticityKernel",
         2, {"mu": 1.0, "nu": 0.25}),
        (("stresslet",), "StressletComponentKernel", "StressletKernel", 3,
         {"mu": 1.0}),
    ):
        if any(kt.startswith(p) for p in prefs):
            for ek, ev in ex.items():
                kkw.setdefault(ek, ev)
            suf = kt.split("_", 1)[1] if "_" in kt else ""
            cs = tuple(int(c) for c in suf) if (
                len(suf) == nc and suf.isdigit()
            ) else (0,) * nc
            return getattr(sk, c1, getattr(sk, c2))(dim, *cs)
    raise ValueError(f"unknown kernel_type={kt!r}")

def parse_taylor_kernel(
    kernel: Any = None, *, kernel_type: str | None = None, kappa: float = 0.0,
    helmholtz_k: float = 0.0, kernel_extra_kwargs: dict[str, Any] | None = None,
    dim: int | None = None,
) -> ParsedTaylorKernel:
    """Resolve a 1D/2D/3D kernel or string into :class:`ParsedTaylorKernel`."""
    import sympy as sp

    import sumpy.kernel as sk

    kkw, is_sym = dict(kernel_extra_kwargs or {}), isinstance(kernel, sp.Basic)
    kdim = None if (kernel is None or is_sym) else getattr(kernel, "dim", None)
    dim_r = _check_taylor_dim(
        dim if dim is not None else (
            int(kdim) if kdim is not None else (1 if is_sym else 3)
        )
    )
    if kdim is not None and int(kdim) != dim_r:
        raise ValueError(
            f"kernel dim={kdim} does not match requested dim={dim_r}"
        )
    if dim_r == 1:
        return _parse_1d_kernel(kernel, kernel_type, kappa, helmholtz_k, kkw)
    if kernel is None:
        kernel = _instantiate_sumpy_kernel(
            sk, (kernel_type or "laplace").strip().lower(),
            dim_r, kappa, helmholtz_k, kkw,
        )
    if (kd := _check_taylor_dim(int(getattr(kernel, "dim", dim_r)))) != dim_r:
        raise ValueError(f"kernel dim={kd} != requested dim={dim_r}")
    kn, gb = type(kernel).__name__.lower(), getattr(kernel, "get_base_kernel", None)
    base_k = gb() if callable(gb) else kernel
    has_d, is3 = (base_k != kernel), (kd == 3)
    if not has_d:
        for cls, nm, po, hp, attr in (
            (sk.LaplaceKernel, "laplace", 2, -1, ""),
            (sk.BiharmonicKernel, "biharmonic", 4, 1, ""),
            (sk.YukawaKernel, "yukawa", 2, 0, "yukawa_lambda_name"),
            (sk.HelmholtzKernel, "helmholtz", 2, 0, "helmholtz_k_name"),
        ):
            if isinstance(kernel, cls) or kn in (f"{nm}kernel", nm):
                if attr:
                    an = str(getattr(kernel, attr, ""))
                    pv = _param_kv(kkw, nm, kappa, helmholtz_k, an)
                    return _make_parsed(
                        kernel, nm, kd, kkw, pde_order=2,
                        is_complex=(nm == "helmholtz"), param=pv,
                    )
                return _make_parsed(
                    kernel, nm, kd, kkw, pde_order=po, is_homogeneous=is3,
                    homogeneity_power=(hp if is3 else 0),
                )
        for keys, kind, hnu, comps, hom, hp in (
            (("stokeslet",), "stokeslet", False, ("icomp", "jcomp"), is3, -int(is3)),
            (("elasticity", "kelvin"), "elasticity", True, ("icomp", "jcomp"),
             is3, -int(is3)),
            (("stresslet",), "stresslet", False, ("icomp", "jcomp", "kcomp"),
             True, 1 - kd),
        ):
            if any(k in kn for k in keys):
                mn = str(getattr(kernel, "viscosity_mu_name", "mu"))
                mu_v = float(kkw.get(mn, kkw.get("mu", 1.0)))
                kkw.setdefault(mn, mu_v)
                nu_v = float(kkw.get("nu", 0.25)) if hnu else 0.0
                if hnu:
                    kkw.setdefault("nu", nu_v)
                return _make_parsed(
                    kernel, kind, kd, kkw, pde_order=4, is_homogeneous=hom,
                    homogeneity_power=hp, is_isotropic=False, mu=mu_v, nu=nu_v,
                    tensor_comps=tuple(int(getattr(kernel, c, 0)) for c in comps),
                )
    bn, d_pde, d_param, d_sign = type(base_k).__name__.lower(), 0, 0.0, 0
    if has_d and kd in (2, 3):
        if "laplace" in bn:
            d_pde = 2
        elif "yukawa" in bn:
            ln = str(getattr(base_k, "yukawa_lambda_name", "lam"))
            if (kap := float(kkw.get(ln, kkw.get("lam", kappa)))) > 0.0:
                kkw.setdefault(ln, kap)
                d_pde, d_param, d_sign = 2, kap, 1
        elif "biharmonic" in bn:
            d_pde = 4
    is_c = False if d_sign > 0 else bool(getattr(kernel, "is_complex_valued", False))
    return _make_parsed(
        kernel, "symbolic", kd, kkw, pde_order=d_pde, is_complex=is_c,
        is_isotropic=False, param=d_param, pde_shift_sign=d_sign,
    )
