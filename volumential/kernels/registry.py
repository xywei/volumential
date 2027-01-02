# SPDX-License-Identifier: MIT
"""Canonical kernel registry and solver capability matrix for Volumential."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np


_INV_2PI, _INV_4PI, _INV_8PI = (
    1.0 / (2.0 * math.pi), 1.0 / (4.0 * math.pi), 1.0 / (8.0 * math.pi)
)
#: Valid canonical spatial dimensions supported across Volumential.
VALID_DIMS: tuple[int, ...] = (1, 2, 3)

#: Valid tree topologies recognized by :class:`SolverCapability`.
VALID_TREES: frozenset[str] = frozenset({"uniform", "adaptive"})

#: Valid precision mode labels recognized by :class:`SolverCapability`.
VALID_PRECISIONS: frozenset[str] = frozenset(
    {"auto", "fp64", "fp32", "fp16", "fp16_mixed", "mixed"}
)

#: Valid evaluation output kinds recognized by :class:`SolverCapability`.
VALID_OUTPUTS: frozenset[str] = frozenset({"pot", "grad", "hess"})
_PRECISION_ALIASES: Mapping[str, str] = MappingProxyType({
    "auto": "auto", "fp64": "fp64", "float64": "fp64", "double": "fp64",
    "fp32": "fp32", "float32": "fp32", "single": "fp32",
    "fp16": "fp16", "float16": "fp16", "half": "fp16",
    "fp16_mixed": "fp16_mixed", "mixed": "mixed",
})
_COMPLEX_OUTPUT_KERNELS: frozenset[str] = frozenset({"helmholtz", "maxwell"})

class UnsupportedCapabilityError(ValueError):
    """Raised when a requested kernel, dimension, or solver cell is unsupported."""

    def __init__(
        self, message: str, *, solver: str | None = None, axis: str | None = None,
        value: Any = None, supported: Sequence[Any] | None = None,
        reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.solver, self.axis, self.value, self.reason = solver, axis, value, reason
        self.supported = () if supported is None else tuple(supported)

def _tok(raw: str) -> str:
    return "_".join(str(raw).strip().lower().replace("-", "_").split())

def _is_dim(dim: Any) -> bool:
    return isinstance(dim, (int, np.integer)) and not isinstance(dim, bool)

def _err(msg: str, ax: str, val: Any, sup: Sequence[Any] | None = None,
         solver: str | None = None) -> UnsupportedCapabilityError:
    return UnsupportedCapabilityError(msg, solver=solver, axis=ax, value=val,
                                      supported=sup)

def _normalize_precision(precision: str) -> str:
    sup = sorted(VALID_PRECISIONS)
    if not isinstance(precision, str) or (
        res := _PRECISION_ALIASES.get(_tok(precision))
    ) is None:
        raise _err(f"Bad precision {precision!r}", "precision", precision, sup)
    return res

def _validate_aniso(param: Any, dim: int) -> tuple[np.ndarray, np.ndarray, float]:
    if param is None:
        return (eye := np.eye(dim, dtype=np.float64)), eye, 1.0
    if np.iscomplexobj(arr := np.asarray(param)):
        raise _err(f"Tensor must be real ({arr.dtype})", "param", param)
    mat = np.asarray(arr, dtype=np.float64)
    mat = (mat.reshape(1, 1) if mat.ndim == 0 and dim == 1 else
           np.diag(mat) if mat.ndim == 1 and mat.shape == (dim,) else mat)
    if mat.ndim != 2 or mat.shape != (dim, dim):
        raise _err(f"Tensor shape {mat.shape} != ({dim}, {dim})", "param", param)
    if not (np.all(np.isfinite(mat)) and np.allclose(mat, mat.T, 1e-12, 1e-12)):
        raise _err("Tensor must be finite and symmetric", "param", param)
    sym = 0.5 * (mat + mat.T)
    eigs = np.linalg.eigvalsh(sym)
    if float(np.min(eigs)) <= 0.0:
        raise _err("Tensor must be SPD", "param", param)
    return sym, np.linalg.inv(sym), math.sqrt(float(np.prod(eigs)))

def _extract_elasticity(
    param: Any, *, mu: float = 1.0, nu: float = 0.3
) -> tuple[float, float]:
    mv, nv = float(mu), float(nu)
    if isinstance(param, Mapping):
        mv, nv = float(param.get("mu", mv)), float(param.get("nu", nv))
    elif isinstance(param, (tuple, list)):
        if len(param) != 2:
            raise _err(f"Expected (mu, nu), got {param!r}", "param", param)
        mv, nv = float(param[0]), float(param[1])
    elif param is not None:
        if isinstance(param, (complex, np.complexfloating)) and param.imag != 0:
            raise _err(f"Elasticity nu must be real: {param!r}", "param", param)
        nv = float(np.real(param))
    if not math.isfinite(mv) or mv <= 0.0:
        raise _err(f"Elasticity mu must be > 0: {mv!r}", "param", mv)
    if not math.isfinite(nv) or not (-1.0 < nv < 0.5):
        raise _err(f"Elasticity nu not in (-1, 0.5): {nv!r}", "param", nv)
    return mv, nv

def _validate_scalar_param(val: Any, label: str, *, complex_ok: bool = False) -> Any:
    try:
        c = None if isinstance(val, bool) else complex(val)
    except (TypeError, ValueError) as exc:
        raise _err(f"{label} must be numeric: {val!r}", "param", val) from exc
    if c is None or not (math.isfinite(c.real) and math.isfinite(c.imag)):
        raise _err(f"{label} must be finite numeric: {val!r}", "param", val)
    if complex_ok:
        if c.imag < 0.0 or (c.imag == 0.0 and c.real <= 0.0):
            raise _err(f"{label} requires Im(k)>=0, Re(k)>0 if real", "param", val)
        return c
    if c.imag != 0.0 or c.real <= 0.0:
        raise _err(f"{label} must be positive real: {val!r}", "param", val)
    return float(c.real)

def _validate_param(
    spec: KernelSpec, dim_i: int, param: Any, *, mu: float = 1.0, nu: float = 0.3
) -> Any:
    if spec.requires_positive_param:
        if param is None:
            raise _err(f"{spec.name!r} requires {spec.parameter_name!r}", "param",
                       None)
        return _validate_scalar_param(
            param, f"{spec.name} {spec.parameter_name}",
            complex_ok=(spec.name != "yukawa"),
        )
    if spec.name == "anisotropic_diffusion":
        return _validate_aniso(param, dim_i)
    if spec.name == "stokes":
        return _validate_scalar_param(mu if param is None else param, "Stokes mu")
    if spec.name == "elasticity":
        return _extract_elasticity(param, mu=mu, nu=nu)
    if param is not None:
        try:
            c = None if isinstance(param, bool) else complex(param)
        except (TypeError, ValueError):
            c = None
        if c is None or not (math.isfinite(c.real) and math.isfinite(c.imag)) or c:
            raise _err(f"{spec.name!r} is parameter-free", "param", param)
    return None

@dataclass(frozen=True)
class KernelSpec:
    """Canonical specification for a free-space PDE kernel family."""

    name: str
    aliases: tuple[str, ...]
    valid_dims: tuple[int, ...]
    is_vector: bool
    parameter_name: str | None = None
    requires_positive_param: bool = False
    is_complex_capable: bool = False
    description: str = ""

    def component_count(self, dim: int) -> int:
        """Return the number of coupled PDE components in dimension *dim*."""
        if not _is_dim(dim) or int(dim) not in self.valid_dims:
            raise _err(f"{self.name!r} rejects dim={dim!r}", "dim", dim,
                       self.valid_dims)
        return int(dim) if self.is_vector else 1

    def default_dtype(
        self, param: Any = None, precision: str = "fp64"
    ) -> np.dtype[Any]:
        """Return the canonical NumPy working dtype for *(param, precision)*."""
        fp64 = _normalize_precision(precision) in ("auto", "fp64")
        cplx = (
            isinstance(param, (complex, np.complexfloating)) and param.imag != 0.0
        ) or (isinstance(param, np.ndarray) and np.iscomplexobj(param))
        if cplx and not self.is_complex_capable:
            raise _err(f"{self.name!r} rejects complex param", "param", param)
        is_c = self.name in _COMPLEX_OUTPUT_KERNELS or cplx
        return np.dtype(
            (np.complex128 if fp64 else np.complex64) if is_c
            else (np.float64 if fp64 else np.float32)
        )

    def fundamental_solution_numpy(
        self, r_vec: Any, dim: int | None = None, param: Any = None, *,
        mu: float = 1.0, nu: float = 0.3, diag_tol_sq: float = 1e-28,
    ) -> np.ndarray:
        """Evaluate the exact 1D/2D/3D free-space fundamental solution in NumPy."""
        from volumential.kernels import greens

        arr = np.asarray(r_vec, dtype=np.float64)
        if dim is not None and not _is_dim(dim):
            raise _err(f"dim must be int: {dim!r}", "dim", dim, self.valid_dims)
        dim_i = (
            (1 if arr.ndim == 0 else int(arr.shape[-1])) if dim is None else int(dim)
        )
        if dim_i == 1 and (arr.ndim == 0 or arr.shape[-1] != 1):
            arr = arr.reshape(1) if arr.ndim == 0 else arr[..., None]
        if arr.ndim == 0 or arr.shape[-1] != dim_i:
            raise ValueError(f"Expected last axis {dim_i}, got {arr.shape}")
        if dim_i not in self.valid_dims:
            raise _err(f"{self.name!r} rejects dim={dim_i!r}", "dim", dim_i,
                       self.valid_dims)
        pv, tol_sq = _validate_param(self, dim_i, param, mu=mu, nu=nu), float(
            diag_tol_sq
        )
        if self.name in ("laplace", "yukawa", "helmholtz", "anisotropic_diffusion"):
            aniso = self.name == "anisotropic_diffusion"
            ai, ap = (
                (pv[1], (_INV_4PI if dim_i == 3 else 1.0) / pv[2])
                if aniso and pv is not None else (None, None)
            )
            return greens._eval_scalar_greens(
                arr, dim=dim_i, family=self.name,
                param=0.0 if aniso or pv is None else pv,
                aniso_metric_inv=ai, aniso_prefactor=ap, diag_tol_sq=tol_sq,
            )
        if self.name in ("stokes", "elasticity"):
            f, mv, nv = (("stokes", pv, 0.0) if self.name == "stokes"
                         else ("navier_elasticity", pv[0], pv[1]))
            return greens._eval_vector_sl_greens(arr, dim_i, f, mv, nv, tol_sq)
        r2 = np.sum(arr * arr, axis=-1)
        nz = r2 > tol_sq
        sr2 = np.where(nz, r2, 1.0)
        r = np.sqrt(sr2)
        if self.name == "biharmonic":
            return ((np.abs(arr[..., 0]) ** 3) / 12.0 if dim_i == 1 else
                    np.where(nz, _INV_8PI * (sr2 * np.log(r) if dim_i == 2 else -r),
                             0.0))
        rr, w = arr[..., :, None] * arr[..., None, :], pv * r
        iw2 = np.where(nz, 1.0 / (w * w), 0.0j)
        gk = np.where(nz, _INV_4PI * np.exp(1j * w) / r, 0.0j)
        ce = gk * (1 + (1j * w - 1) * iw2)
        cr = gk * (-1 - (3j * w - 3) * iw2) / sr2
        e3 = np.eye(3, dtype=np.complex128)
        return ce[..., None, None] * e3 + cr[..., None, None] * rr

_CANONICAL_KERNEL_LIST: tuple[KernelSpec, ...] = tuple(
    KernelSpec(*r) for r in (
        ("laplace", ("poisson", "harmonic"), (1, 2, 3), False, None, False, False,
         "Scalar Laplace."),
        ("yukawa", ("modified_helmholtz", "screened_laplace", "screened_poisson"),
         (1, 2, 3), False, "kappa", True, False, "Scalar Yukawa."),
        ("helmholtz", ("wave", "acoustic"), (1, 2, 3), False, "k", True, True,
         "Outgoing Helmholtz."),
        ("biharmonic", ("bilaplacian",), (1, 2, 3), False, None, False, False,
         "Scalar biharmonic."),
        ("anisotropic_diffusion",
         ("anisotropic", "aniso_laplace", "anisotropic_laplace"), (1, 2, 3), False,
         "tensor", False, False, "Anisotropic diffusion."),
        ("stokes", ("stokeslet", "stresslet", "stokes_velocity"), (2, 3), True,
         "mu", False, False, "Incompressible Stokeslet (2D/3D)."),
        ("elasticity",
         ("navier_elasticity", "navier", "kelvin", "kelvinlet", "linear_elasticity"),
         (2, 3), True, "nu", False, False, "Isotropic Navier Kelvinlet (2D/3D)."),
        ("maxwell", ("electromagnetic", "em", "maxwell_dyadic", "maxwell_efie"),
         (3,), True, "k", True, True, "3D outgoing Maxwell electric dyadic."),
    )
)
#: Immutable mapping from canonical kernel name to its :class:`KernelSpec`.
CANONICAL_KERNELS: Mapping[str, KernelSpec] = MappingProxyType(
    {s.name: s for s in _CANONICAL_KERNEL_LIST}
)

#: Ordered tuple of canonical kernel identifiers.
CANONICAL_KERNEL_NAMES: tuple[str, ...] = tuple(CANONICAL_KERNELS)
_ALIAS_TO_CANONICAL: Mapping[str, str] = MappingProxyType({
    a: s.name for s in _CANONICAL_KERNEL_LIST for a in (s.name, *s.aliases)
})

def resolve_kernel(name: str | KernelSpec) -> KernelSpec:
    """Resolve a canonical kernel name, alias, or :class:`KernelSpec`."""
    if isinstance(name, KernelSpec):
        if name.name in CANONICAL_KERNELS:
            return CANONICAL_KERNELS[name.name]
        raise _err(f"Unknown {name.name!r}", "kernel", name.name,
                   CANONICAL_KERNEL_NAMES)
    if not isinstance(name, str) or (
        canon := _ALIAS_TO_CANONICAL.get(_tok(name))
    ) is None:
        raise _err(f"Unsupported {name!r}", "kernel", name, CANONICAL_KERNEL_NAMES)
    return CANONICAL_KERNELS[canon]

def list_kernels(
    dim: int | None = None, *, is_vector: bool | None = None
) -> tuple[KernelSpec, ...]:
    """Return canonical :class:`KernelSpec` entries filtered by *dim* and rank."""
    if dim is not None and not _is_dim(dim):
        raise _err(f"dim must be int or None: {dim!r}", "dim", dim, VALID_DIMS)
    return tuple(
        s for s in _CANONICAL_KERNEL_LIST
        if (dim is None or int(dim) in s.valid_dims)
        and (is_vector is None or s.is_vector is bool(is_vector))
    )

def validate_kernel_dim(
    name: str | KernelSpec, dim: int, param: Any = None
) -> KernelSpec:
    """Validate that *(name, dim, param)* is mathematically well-posed."""
    spec = resolve_kernel(name)
    if not _is_dim(dim) or int(dim) not in spec.valid_dims:
        raise _err(f"{spec.name!r} rejects dim={dim!r}", "dim", dim, spec.valid_dims)
    _validate_param(spec, int(dim), param)
    return spec

@dataclass(frozen=True)
class SolverCapability:
    """Declarative capability specification for a Volumential solver or builder."""

    name: str
    kernels: frozenset[str]
    dims: frozenset[int]
    trees: frozenset[str] = frozenset({"uniform"})
    precisions: frozenset[str] = frozenset({"fp64"})
    outputs: frozenset[str] = frozenset({"pot"})
    exclusions: tuple[tuple[str, int], ...] = ()
    module_path: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"Solver name must be non-empty: {self.name!r}")
        nk = frozenset(resolve_kernel(k).name for k in self.kernels)
        nd = frozenset(int(d) for d in self.dims if _is_dim(d))
        nt = frozenset(_tok(t) for t in self.trees)
        np_ = frozenset(_normalize_precision(p) for p in self.precisions)
        no = frozenset(_tok(o) for o in self.outputs)
        ne = tuple(sorted({(resolve_kernel(k).name, int(d))
                           for k, d in self.exclusions}))
        if not (nk and nd and len(nd) == len(self.dims) and nd <= set(VALID_DIMS)
                and nt and nt <= VALID_TREES and np_ and no and no <= VALID_OUTPUTS
                and all(d in VALID_DIMS for _, d in ne)):
            raise ValueError(f"Invalid capability sets for {self.name!r}")
        for k, v in (("kernels", nk), ("dims", nd), ("trees", nt),
                     ("precisions", np_), ("outputs", no), ("exclusions", ne)):
            object.__setattr__(self, k, v)

    def _reject(self, ax: str, val: Any, sup: Sequence[Any]):
        s = tuple(sup)
        return _err(f"Solver {self.name!r} rejects {ax}={val!r}; supported: {s}",
                    ax, val, s, self.name)

    def require(
        self, kernel: str | KernelSpec, dim: int, *, tree: str | None = None,
        precision: str | None = None, output: str | None = None, param: Any = None,
    ) -> KernelSpec:
        """Assert that this solver supports the requested capability cell."""
        spec, dim_i = validate_kernel_dim(kernel, dim, param=param), int(dim)
        if spec.name not in self.kernels:
            raise self._reject("kernel", spec.name, sorted(self.kernels))
        if dim_i not in self.dims:
            raise self._reject("dim", dim_i, sorted(self.dims))
        if (spec.name, dim_i) in self.exclusions:
            ok = [d for d in sorted(self.dims)
                  if d in spec.valid_dims and (spec.name, d) not in self.exclusions]
            raise self._reject("kernel_dim", (spec.name, dim_i), ok)
        for ax, val, fn, sup in (
            ("tree", tree, _tok, self.trees),
            ("precision", precision, _normalize_precision, self.precisions),
            ("output", output, _tok, self.outputs),
        ):
            if val is not None and fn(val) not in sup:
                raise self._reject(ax, val, sorted(sup))
        return spec

    def supports(
        self, kernel: str | KernelSpec, dim: int, *, tree: str | None = None,
        precision: str | None = None, output: str | None = None, param: Any = None,
    ) -> bool:
        """Return ``True`` if :meth:`require` succeeds for the given cell."""
        try:
            self.require(kernel, dim, tree=tree, precision=precision,
                         output=output, param=param)
            return True
        except UnsupportedCapabilityError:
            return False

    def supported_cells(
        self, *, kernels: Sequence[str] | None = None,
        dims: Sequence[int] | None = None, trees: Sequence[str] | None = None,
        precisions: Sequence[str] | None = None,
    ) -> tuple[tuple[str, int, str, str], ...]:
        """Return all supported ``(kernel, dim, tree, precision)`` cells."""
        ks = (sorted(self.kernels) if kernels is None
              else [resolve_kernel(k).name for k in kernels])
        ds = sorted(self.dims) if dims is None else dims
        ts = sorted(self.trees) if trees is None else trees
        ps = (sorted(self.precisions) if precisions is None
              else [_normalize_precision(p) for p in precisions])
        return tuple(
            (k, d, tr, pr) for k in ks for d in ds
            if k in self.kernels and d in self.dims
            and d in CANONICAL_KERNELS[k].valid_dims
            and (k, d) not in self.exclusions
            for tr in ts if tr in self.trees for pr in ps if pr in self.precisions
        )

_SOLVER_CAPABILITIES: dict[str, SolverCapability] = {}

def register_solver_capability(
    name: str, cap: SolverCapability, *, overwrite: bool = False
) -> SolverCapability:
    """Register a :class:`SolverCapability` in the global capability matrix."""
    if not isinstance(cap, SolverCapability):
        raise TypeError(f"Expected SolverCapability, got {type(cap).__name__}")
    if (key := _tok(name)) != _tok(cap.name):
        raise ValueError(f"Key {name!r} does not match {cap.name!r}")
    if key in _SOLVER_CAPABILITIES and not overwrite:
        raise ValueError(f"Solver capability {key!r} is already registered")
    _SOLVER_CAPABILITIES[key] = cap
    return cap

def get_solver_capability(name: str) -> SolverCapability:
    """Return the registered :class:`SolverCapability` for *name*."""
    if (cap := _SOLVER_CAPABILITIES.get(_tok(name))) is None:
        raise _err(f"Unknown solver {name!r}", "solver", name,
                   tuple(sorted(_SOLVER_CAPABILITIES)), name)
    return cap

def capability_matrix() -> dict[str, SolverCapability]:
    """Return a deterministic copy of the registered solver capability matrix."""
    return {k: _SOLVER_CAPABILITIES[k] for k in sorted(_SOLVER_CAPABILITIES)}

_U, _UA = ("uniform",), ("uniform", "adaptive")
_P64, _P32 = ("fp64",), ("auto", "fp64", "fp32")
_P16 = ("auto", "fp64", "fp32", "fp16_mixed")
_LY, _LYH = ("laplace", "yukawa"), ("laplace", "yukawa", "helmholtz")
_PG, _PGH, _P = ("pot", "grad"), ("pot", "grad", "hess"), ("pot",)
_BIE = (*_LYH, "anisotropic_diffusion", "stokes", "elasticity")
_SOLVER_ROWS = (
    ("fast_native_fmm", _LY, (3,), _U, _P16, _P, "fmm", "3D FMM."),
    ("adaptive_native_fmm", _LYH, (2, 3), _UA, _P32, _PG, "fmm", "2D/3D FMM."),
    ("box_dmk", _LY, (2, 3), _UA, (*_P16, "fp16"), _P, "dmk", "Box-DMK."),
    ("pde_conforming", (*_LYH, "biharmonic"), (2, 3), _UA,
     (*_P16, "fp16", "mixed"), _PGH, "fmm", "PDE-conforming FMM."),
    ("unified_boxcode", _LYH, (1, 2, 3), _U, _P16, _PG, "fmm", "Box-code."),
    ("cutcell_local_fit", _LYH, (2, 3), _UA, _P64, _PG, "fmm", "Cut-cell."),
    ("octree_bie_multigrid", _BIE, (2, 3), _UA, _P64, _P, "fmm", "BIE MG."),
    ("fast_volume_pareto", _LY, (3,), _UA, _P32, _P, "fmm", "Pareto FMM."),
    ("tables_identity", ("laplace", "biharmonic"), (2, 3), _UA, _P64, _PGH,
     "tables.identity", "Identity table builder."),
    ("tables_windowed_rke", ("yukawa", "helmholtz"), (2, 3), _UA, _P64, _P,
     "tables.windowed_rke", "Windowed RKE builder."),
    ("tables_duffy", CANONICAL_KERNEL_NAMES, (1, 2, 3), _UA, _P64, _PGH,
     "tables.duffy", "Duffy quadrature."),
)
for _nm, _ks, _ds, _ts, _ps, _os, _mod, _nt in _SOLVER_ROWS:
    _mp = f"volumential.{_mod}" if "." in _mod else f"volumential.{_mod}.{_nm}"
    register_solver_capability(_nm, SolverCapability(
        _nm, frozenset(_ks), frozenset(_ds), frozenset(_ts), frozenset(_ps),
        frozenset(_os), (), _mp, _nt,
    ))

__all__ = [
    "CANONICAL_KERNELS", "CANONICAL_KERNEL_NAMES", "VALID_DIMS", "VALID_OUTPUTS",
    "VALID_PRECISIONS", "VALID_TREES", "KernelSpec", "SolverCapability",
    "UnsupportedCapabilityError", "capability_matrix", "get_solver_capability",
    "list_kernels", "register_solver_capability", "resolve_kernel",
    "validate_kernel_dim",
]
