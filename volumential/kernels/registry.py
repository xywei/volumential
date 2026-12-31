# SPDX-License-Identifier: MIT
"""Canonical kernel registry and solver capability matrix for Volumential.

Provides the single library-wide declarative source of truth for:

- :data:`CANONICAL_KERNELS` and :class:`KernelSpec` covering the eight
  canonical free-space PDE families (scalar ``laplace``, ``yukawa``,
  ``helmholtz``, ``biharmonic``, ``anisotropic_diffusion``, and vector/tensor
  ``stokes``, ``elasticity``, ``maxwell``) with exact 1D/2D/3D analytical
  fundamental solutions in pure NumPy/SciPy.
- :func:`resolve_kernel`, :func:`list_kernels`, and
  :func:`validate_kernel_dim` for uniform alias normalization and parameter /
  dimension validation.
- :class:`SolverCapability`, :exc:`UnsupportedCapabilityError`,
  :func:`register_solver_capability`, :func:`get_solver_capability`, and
  :func:`capability_matrix` for pure-metadata capability declarations across
  Volumential's pure-CPU solvers and table builders.

This module belongs to Layer 1 (:mod:`volumential.kernels`) and performs zero
upward or optional-backend imports (no ``pyopencl``, ``sumpy``, ``loopy``, or
solver packages are imported at module load time).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np


_INV_2PI: float = 1.0 / (2.0 * math.pi)
_INV_4PI: float = 1.0 / (4.0 * math.pi)
_INV_8PI: float = 1.0 / (8.0 * math.pi)
_INV_16PI: float = 1.0 / (16.0 * math.pi)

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

_PRECISION_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "auto": "auto",
        "fp64": "fp64",
        "float64": "fp64",
        "double": "fp64",
        "fp32": "fp32",
        "float32": "fp32",
        "single": "fp32",
        "fp16": "fp16",
        "float16": "fp16",
        "half": "fp16",
        "fp16_mixed": "fp16_mixed",
        "mixed": "mixed",
    }
)

_COMPLEX_OUTPUT_KERNELS: frozenset[str] = frozenset({"helmholtz", "maxwell"})


class UnsupportedCapabilityError(ValueError):
    """Raised when a requested kernel, dimension, or solver cell is unsupported.

    Subclasses :exc:`ValueError` so existing callers catching ``ValueError``
    remain backwards compatible while newer callers can inspect structured
    fields describing the failing capability axis.
    """

    def __init__(
        self,
        message: str,
        *,
        solver: str | None = None,
        axis: str | None = None,
        value: Any = None,
        supported: Sequence[Any] | None = None,
        reason: str | None = None,
    ) -> None:
        super().__init__(message)
        self.solver = solver
        self.axis = axis
        self.value = value
        self.supported = tuple(supported) if supported is not None else ()
        self.reason = reason


def _normalize_token(raw: str) -> str:
    """Normalize a user-supplied identifier token to lowercase snake_case."""
    return "_".join(str(raw).strip().lower().replace("-", "_").split())


def _is_valid_int_dim(dim: Any) -> bool:
    """Return ``True`` if *dim* is a plain integer (excluding ``bool``)."""
    return isinstance(dim, (int, np.integer)) and not isinstance(dim, bool)


def _param_err(msg: str, value: Any) -> UnsupportedCapabilityError:
    """Construct a parameter-axis :exc:`UnsupportedCapabilityError`."""
    return UnsupportedCapabilityError(msg, axis="param", value=value)


def _normalize_precision(precision: str) -> str:
    """Normalize a precision label to a member of :data:`VALID_PRECISIONS`."""
    if not isinstance(precision, str):
        raise UnsupportedCapabilityError(
            f"Precision must be a string, got {precision!r}",
            axis="precision",
            value=precision,
            supported=sorted(VALID_PRECISIONS),
        )
    resolved = _PRECISION_ALIASES.get(_normalize_token(precision))
    if resolved is None:
        raise UnsupportedCapabilityError(
            f"Unsupported precision {precision!r}; "
            f"expected {sorted(VALID_PRECISIONS)}",
            axis="precision",
            value=precision,
            supported=sorted(VALID_PRECISIONS),
        )
    return resolved


def _validate_anisotropic_tensor(
    param: Any, dim: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Validate an SPD diffusion tensor ``A`` and return ``(A, A_inv, sqrt_det)``."""
    if param is None:
        eye = np.eye(dim, dtype=np.float64)
        return eye, eye, 1.0
    arr = np.asarray(param)
    if np.iscomplexobj(arr):
        raise _param_err(f"Anisotropic tensor must be real, got {arr.dtype}", param)
    mat = np.asarray(arr, dtype=np.float64)
    if mat.ndim == 0 and dim == 1:
        mat = mat.reshape(1, 1)
    elif mat.ndim == 1 and mat.shape == (dim,):
        mat = np.diag(mat)
    elif mat.ndim != 2 or mat.shape != (dim, dim):
        raise _param_err(
            f"Anisotropic tensor must have shape ({dim}, {dim}), got {mat.shape}",
            param,
        )
    if not np.all(np.isfinite(mat)):
        raise _param_err("Anisotropic tensor entries must be finite", param)
    if not np.allclose(mat, mat.T, rtol=1e-12, atol=1e-12):
        raise _param_err("Anisotropic tensor must be symmetric", param)
    sym = 0.5 * (mat + mat.T)
    eigvals = np.linalg.eigvalsh(sym)
    min_eig = float(np.min(eigvals))
    if min_eig <= 0.0:
        raise _param_err(
            f"Anisotropic tensor must be positive definite (min eig {min_eig:.3e})",
            param,
        )
    return sym, np.linalg.inv(sym), math.sqrt(float(np.prod(eigvals)))


def _extract_elasticity_params(
    param: Any, *, mu: float = 1.0, nu: float = 0.3
) -> tuple[float, float]:
    """Extract and validate ``(mu, nu)`` for isotropic linear elasticity."""
    mu_val, nu_val = float(mu), float(nu)
    if param is not None:
        if isinstance(param, Mapping):
            mu_val = float(param.get("mu", mu_val))
            nu_val = float(param.get("nu", nu_val))
        elif isinstance(param, (tuple, list)):
            if len(param) != 2:
                raise _param_err(
                    f"Elasticity tuple must be (mu, nu), got {param!r}", param
                )
            mu_val, nu_val = float(param[0]), float(param[1])
        else:
            if isinstance(param, (complex, np.complexfloating)) and param.imag != 0:
                raise _param_err(
                    f"Elasticity Poisson ratio must be real, got {param!r}", param
                )
            nu_val = float(np.real(param))
    if not math.isfinite(mu_val) or mu_val <= 0.0:
        raise _param_err(
            f"Elasticity shear modulus mu must be > 0, got {mu_val!r}", mu_val
        )
    if not math.isfinite(nu_val) or not (-1.0 < nu_val < 0.5):
        raise _param_err(
            f"Elasticity Poisson ratio nu must lie in (-1, 0.5), got {nu_val!r}",
            nu_val,
        )
    return mu_val, nu_val


def _validate_positive_real(value: Any, label: str) -> float:
    """Validate that *value* is a finite, strictly positive real scalar."""
    if isinstance(value, bool):
        raise _param_err(f"{label} must be > 0, got bool {value!r}", value)
    if isinstance(value, (complex, np.complexfloating)):
        if value.imag != 0.0:
            raise _param_err(f"{label} must be real-valued, got {value!r}", value)
        value = value.real
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise _param_err(
            f"{label} must be positive real, got {value!r}", value
        ) from exc
    if not math.isfinite(val) or val <= 0.0:
        raise _param_err(f"{label} must be finite and > 0, got {value!r}", value)
    return val


def _validate_outgoing_wavenumber(value: Any, label: str) -> complex:
    """Validate a nonzero finite wavenumber with nonnegative imaginary part."""
    if isinstance(value, bool):
        raise _param_err(f"{label} must be a wavenumber, got bool {value!r}", value)
    try:
        cval = complex(value)
    except (TypeError, ValueError) as exc:
        raise _param_err(
            f"{label} must be a real or complex wavenumber, got {value!r}", value
        ) from exc
    if not (math.isfinite(cval.real) and math.isfinite(cval.imag)):
        raise _param_err(f"{label} must be finite, got {value!r}", value)
    if cval.imag < 0.0 or (cval.imag == 0.0 and cval.real <= 0.0):
        raise _param_err(
            f"{label} must satisfy Im(k) >= 0 and Re(k) > 0 if real, got {value!r}",
            value,
        )
    return cval


@dataclass(frozen=True)
class KernelSpec:
    """Canonical specification for a free-space PDE kernel family.

    Parameters
    ----------
    name:
        Canonical lowercase kernel identifier (for example ``"laplace"``).
    aliases:
        Tuple of normalized alternative names mapping to this kernel.
    valid_dims:
        Spatial dimensions in which the free-space PDE is well-posed.
    is_vector:
        ``True`` for vector/tensor PDEs (Stokes, elasticity, Maxwell),
        ``False`` for scalar PDEs.
    parameter_name:
        Primary PDE parameter name (``"kappa"``, ``"k"``, ``"tensor"``,
        ``"mu"``, ``"nu"``) or ``None`` for parameter-free kernels.
    requires_positive_param:
        ``True`` when callers must supply a positive (or outgoing nonzero
        complex) parameter value.
    is_complex_capable:
        ``True`` when the kernel admits complex-valued potentials or wavenumbers.
    description:
        Short mathematical summary of the governing PDE.
    """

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
        if not _is_valid_int_dim(dim) or int(dim) not in self.valid_dims:
            raise UnsupportedCapabilityError(
                f"Kernel {self.name!r} does not support dim={dim!r}; "
                f"valid dimensions are {self.valid_dims}",
                axis="dim",
                value=dim,
                supported=self.valid_dims,
            )
        return int(dim) if self.is_vector else 1

    def default_dtype(
        self, param: Any = None, precision: str = "fp64"
    ) -> np.dtype[Any]:
        """Return the canonical NumPy working dtype for *(param, precision)*."""
        use_fp64 = _normalize_precision(precision) in ("auto", "fp64")
        param_is_complex = (
            isinstance(param, (complex, np.complexfloating)) and param.imag != 0.0
        ) or (isinstance(param, np.ndarray) and np.iscomplexobj(param))
        if param_is_complex and not self.is_complex_capable:
            raise _param_err(
                f"Kernel {self.name!r} rejects complex params, got {param!r}",
                param,
            )
        if self.name in _COMPLEX_OUTPUT_KERNELS or param_is_complex:
            return np.dtype(np.complex128 if use_fp64 else np.complex64)
        return np.dtype(np.float64 if use_fp64 else np.float32)

    def fundamental_solution_numpy(
        self,
        r_vec: Any,
        dim: int | None = None,
        param: Any = None,
        *,
        mu: float = 1.0,
        nu: float = 0.3,
        diag_tol_sq: float = 1e-28,
    ) -> np.ndarray:
        """Evaluate the exact 1D/2D/3D free-space fundamental solution in NumPy."""
        arr = np.asarray(r_vec, dtype=np.float64)
        if dim is None:
            dim_i = 1 if arr.ndim == 0 else int(arr.shape[-1])
            if arr.ndim == 0:
                arr = arr.reshape(1)
        else:
            if not _is_valid_int_dim(dim):
                raise UnsupportedCapabilityError(
                    f"dim must be an integer, got {dim!r}",
                    axis="dim",
                    value=dim,
                    supported=self.valid_dims,
                )
            dim_i = int(dim)
            if dim_i == 1 and arr.ndim == 0:
                arr = arr.reshape(1)
            elif dim_i == 1 and arr.ndim >= 1 and arr.shape[-1] != 1:
                arr = arr[..., None]

        if arr.ndim == 0 or arr.shape[-1] != dim_i:
            raise ValueError(
                f"Expected displacement last axis {dim_i}, got shape {arr.shape}"
            )
        validate_kernel_dim(self.name, dim_i, param=param)

        r2 = np.sum(arr * arr, axis=-1)
        nz = r2 > float(diag_tol_sq)
        safe_r2 = np.where(nz, r2, 1.0)
        r = np.sqrt(safe_r2)

        if self.name == "laplace":
            if dim_i == 1:
                return -0.5 * np.abs(arr[..., 0])
            if dim_i == 2:
                return np.where(nz, -_INV_2PI * np.log(r), 0.0)
            return np.where(nz, _INV_4PI / r, 0.0)

        if self.name == "yukawa":
            kappa = _validate_positive_real(param, "Yukawa parameter kappa")
            if dim_i == 1:
                return (0.5 / kappa) * np.exp(-kappa * np.abs(arr[..., 0]))
            if dim_i == 2:
                from scipy.special import kn

                return np.where(nz, _INV_2PI * kn(0, kappa * r), 0.0)
            return np.where(nz, _INV_4PI * np.exp(-kappa * r) / r, 0.0)

        if self.name == "helmholtz":
            k_val = _validate_outgoing_wavenumber(param, "Helmholtz wavenumber k")
            if dim_i == 1:
                return (0.5j / k_val) * np.exp(1j * k_val * np.abs(arr[..., 0]))
            if dim_i == 2:
                from scipy.special import hankel1

                return np.where(nz, 0.25j * hankel1(0, k_val * r), 0.0 + 0.0j)
            return np.where(nz, _INV_4PI * np.exp(1j * k_val * r) / r, 0.0 + 0.0j)

        if self.name == "biharmonic":
            if dim_i == 1:
                r1 = np.abs(arr[..., 0])
                return (r1 * r1 * r1) / 12.0
            if dim_i == 2:
                return np.where(nz, _INV_8PI * safe_r2 * np.log(r), 0.0)
            return np.where(nz, -_INV_8PI * r, 0.0)

        if self.name == "anisotropic_diffusion":
            _, inv_a, sqrt_det = _validate_anisotropic_tensor(param, dim_i)
            quad = np.einsum("...i,ij,...j->...", arr, inv_a, arr)
            q_nz = quad > float(diag_tol_sq)
            r_a = np.sqrt(np.where(q_nz, quad, 1.0))
            if dim_i == 1:
                return -0.5 * np.where(q_nz, r_a / sqrt_det, 0.0)
            if dim_i == 2:
                return np.where(q_nz, -(_INV_2PI / sqrt_det) * np.log(r_a), 0.0)
            return np.where(q_nz, (_INV_4PI / sqrt_det) / r_a, 0.0)

        if self.name in ("stokes", "elasticity"):
            if self.name == "stokes":
                mu_val = _validate_positive_real(
                    mu if param is None else param, "Stokes viscosity mu"
                )
                kap = 1.0
                pref = (_INV_4PI if dim_i == 2 else _INV_8PI) / mu_val
            else:
                mu_val, nu_val = _extract_elasticity_params(param, mu=mu, nu=nu)
                kap = 3.0 - 4.0 * nu_val
                pref = (_INV_8PI if dim_i == 2 else _INV_16PI) / (
                    mu_val * (1.0 - nu_val)
                )
            eye = np.eye(dim_i, dtype=np.float64)
            rr = arr[..., :, None] * arr[..., None, :]
            if dim_i == 2:
                c_eye = np.where(nz, -kap * np.log(r), 0.0)
                c_rr = np.where(nz, 1.0 / safe_r2, 0.0)
            else:
                inv_r = np.where(nz, 1.0 / r, 0.0)
                c_eye = kap * inv_r
                c_rr = inv_r / safe_r2
            return pref * (c_eye[..., None, None] * eye + c_rr[..., None, None] * rr)

        # Maxwell 3D electric dyadic Green's function: (I + k^{-2} grad grad) g_k
        k_val = _validate_outgoing_wavenumber(param, "Maxwell wavenumber k")
        eye3 = np.eye(3, dtype=np.complex128)
        rr = arr[..., :, None] * arr[..., None, :]
        w = k_val * r
        inv_w2 = np.where(nz, 1.0 / (w * w), 0.0 + 0.0j)
        g_k = np.where(nz, _INV_4PI * np.exp(1j * w) / r, 0.0 + 0.0j)
        c_eye = g_k * (1.0 + (1j * w - 1.0) * inv_w2)
        c_rr = g_k * (-1.0 - (3.0j * w - 3.0) * inv_w2) / safe_r2
        return c_eye[..., None, None] * eye3 + c_rr[..., None, None] * rr


_CANONICAL_KERNEL_LIST: tuple[KernelSpec, ...] = (
    KernelSpec(
        "laplace", ("poisson", "harmonic"), (1, 2, 3), False, None, False, False,
        "Scalar Laplace fundamental solution: -Delta G = delta.",
    ),
    KernelSpec(
        "yukawa",
        ("modified_helmholtz", "screened_laplace", "screened_poisson"),
        (1, 2, 3), False, "kappa", True, False,
        "Scalar Yukawa fundamental solution: (-Delta + kappa^2) G = delta.",
    ),
    KernelSpec(
        "helmholtz", ("wave", "acoustic"), (1, 2, 3), False, "k", True, True,
        "Outgoing scalar Helmholtz Green's function: (-Delta - k^2) G = delta.",
    ),
    KernelSpec(
        "biharmonic", ("bilaplacian",), (1, 2, 3), False, None, False, False,
        "Scalar biharmonic fundamental solution: Delta^2 G = delta.",
    ),
    KernelSpec(
        "anisotropic_diffusion",
        ("anisotropic", "aniso_laplace", "anisotropic_laplace"),
        (1, 2, 3), False, "tensor", False, False,
        "Anisotropic diffusion: -div(A grad G) = delta for SPD tensor A.",
    ),
    KernelSpec(
        "stokes",
        ("stokeslet", "stresslet", "stokes_velocity"),
        (2, 3), True, "mu", False, False,
        "Incompressible Stokeslet tensor in 2D/3D.",
    ),
    KernelSpec(
        "elasticity",
        ("navier_elasticity", "navier", "kelvin", "kelvinlet", "linear_elasticity"),
        (2, 3), True, "nu", False, False,
        "Isotropic Navier linear-elasticity Kelvinlet tensor in 2D/3D.",
    ),
    KernelSpec(
        "maxwell",
        ("electromagnetic", "em", "maxwell_dyadic", "maxwell_efie"),
        (3,), True, "k", True, True,
        "3D outgoing Maxwell electric dyadic Green's function.",
    ),
)

#: Immutable mapping from canonical kernel name to its :class:`KernelSpec`.
CANONICAL_KERNELS: Mapping[str, KernelSpec] = MappingProxyType(
    {spec.name: spec for spec in _CANONICAL_KERNEL_LIST}
)

#: Ordered tuple of canonical kernel identifiers.
CANONICAL_KERNEL_NAMES: tuple[str, ...] = tuple(CANONICAL_KERNELS)

_ALIAS_TO_CANONICAL: Mapping[str, str] = MappingProxyType(
    {
        alias: spec.name
        for spec in _CANONICAL_KERNEL_LIST
        for alias in (spec.name, *spec.aliases)
    }
)


def resolve_kernel(name: str | KernelSpec) -> KernelSpec:
    """Resolve a canonical kernel name, alias, or :class:`KernelSpec`."""
    if isinstance(name, KernelSpec):
        if name.name in CANONICAL_KERNELS:
            return CANONICAL_KERNELS[name.name]
        raise UnsupportedCapabilityError(
            f"Unknown KernelSpec {name.name!r}; expected {CANONICAL_KERNEL_NAMES}",
            axis="kernel",
            value=name.name,
            supported=CANONICAL_KERNEL_NAMES,
        )
    if not isinstance(name, str):
        raise UnsupportedCapabilityError(
            f"Kernel name must be a string or KernelSpec, got {name!r}",
            axis="kernel",
            value=name,
            supported=CANONICAL_KERNEL_NAMES,
        )
    canonical = _ALIAS_TO_CANONICAL.get(_normalize_token(name))
    if canonical is None:
        raise UnsupportedCapabilityError(
            f"Unsupported kernel {name!r}; supported kernels are "
            f"{CANONICAL_KERNEL_NAMES}",
            axis="kernel",
            value=name,
            supported=CANONICAL_KERNEL_NAMES,
        )
    return CANONICAL_KERNELS[canonical]


def list_kernels(
    dim: int | None = None, *, is_vector: bool | None = None
) -> tuple[KernelSpec, ...]:
    """Return canonical :class:`KernelSpec` entries filtered by *dim* and rank."""
    specs = _CANONICAL_KERNEL_LIST
    if dim is not None:
        if not _is_valid_int_dim(dim):
            raise UnsupportedCapabilityError(
                f"dim filter must be an integer or None, got {dim!r}",
                axis="dim",
                value=dim,
                supported=VALID_DIMS,
            )
        dim_i = int(dim)
        specs = tuple(spec for spec in specs if dim_i in spec.valid_dims)
    if is_vector is not None:
        flag = bool(is_vector)
        specs = tuple(spec for spec in specs if spec.is_vector is flag)
    return specs


def validate_kernel_dim(
    name: str | KernelSpec, dim: int, param: Any = None
) -> KernelSpec:
    """Validate that *(name, dim, param)* is mathematically well-posed."""
    spec = resolve_kernel(name)
    if not _is_valid_int_dim(dim) or int(dim) not in spec.valid_dims:
        raise UnsupportedCapabilityError(
            f"Kernel {spec.name!r} does not support dim={dim!r}; "
            f"valid dimensions are {spec.valid_dims}",
            axis="dim",
            value=dim,
            supported=spec.valid_dims,
        )
    dim_i = int(dim)
    if spec.requires_positive_param:
        if param is None:
            raise _param_err(
                f"Kernel {spec.name!r} requires parameter {spec.parameter_name!r}",
                param,
            )
        if spec.name == "yukawa":
            _validate_positive_real(param, "Yukawa parameter kappa")
        else:
            _validate_outgoing_wavenumber(param, f"{spec.name} wavenumber k")
    elif spec.name == "anisotropic_diffusion" and param is not None:
        _validate_anisotropic_tensor(param, dim_i)
    elif spec.name == "stokes" and param is not None:
        _validate_positive_real(param, "Stokes viscosity mu")
    elif spec.name == "elasticity" and param is not None:
        _extract_elasticity_params(param)
    elif param is not None:
        if isinstance(param, bool):
            raise _param_err(f"Kernel {spec.name!r} is parameter-free", param)
        try:
            cval = complex(param)
        except (TypeError, ValueError) as exc:
            raise _param_err(
                f"Kernel {spec.name!r} is parameter-free, got {param!r}", param
            ) from exc
        if not (math.isfinite(cval.real) and math.isfinite(cval.imag)) or cval != 0j:
            raise _param_err(
                f"Kernel {spec.name!r} takes no nonzero parameter, got {param!r}",
                param,
            )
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
        """Validate and canonicalize all capability sets at construction."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"Solver name must be non-empty, got {self.name!r}")
        norm_kernels = frozenset(resolve_kernel(k).name for k in self.kernels)
        norm_dims = frozenset(int(d) for d in self.dims if _is_valid_int_dim(d))
        if not norm_kernels or len(norm_dims) != len(self.dims) or not norm_dims:
            raise ValueError(f"Invalid kernels or dims for solver {self.name!r}")
        if not norm_dims.issubset(VALID_DIMS):
            raise ValueError(f"Invalid dims {sorted(norm_dims)} for {self.name!r}")
        norm_trees = frozenset(_normalize_token(t) for t in self.trees)
        norm_precs = frozenset(_normalize_precision(p) for p in self.precisions)
        norm_outs = frozenset(_normalize_token(o) for o in self.outputs)
        if not norm_trees or not norm_trees.issubset(VALID_TREES):
            raise ValueError(f"Invalid trees {sorted(norm_trees)} for {self.name!r}")
        if not norm_precs:
            raise ValueError(f"Solver {self.name!r} must declare >= 1 precision")
        if not norm_outs or not norm_outs.issubset(VALID_OUTPUTS):
            raise ValueError(
                f"Invalid outputs {sorted(norm_outs)} for {self.name!r}"
            )
        norm_excl = tuple(
            sorted({(resolve_kernel(k).name, int(d)) for k, d in self.exclusions})
        )
        if any(d_ex not in VALID_DIMS for _, d_ex in norm_excl):
            raise ValueError(f"Invalid exclusion dims in {self.name!r}")
        for attr, val in (
            ("kernels", norm_kernels),
            ("dims", norm_dims),
            ("trees", norm_trees),
            ("precisions", norm_precs),
            ("outputs", norm_outs),
            ("exclusions", norm_excl),
        ):
            object.__setattr__(self, attr, val)

    def _reject(
        self, axis: str, value: Any, supported: Sequence[Any]
    ) -> UnsupportedCapabilityError:
        """Build an actionable :exc:`UnsupportedCapabilityError` for this solver."""
        sup = tuple(supported)
        return UnsupportedCapabilityError(
            f"Solver {self.name!r} does not support {axis}={value!r}; "
            f"supported {axis} values are {sup}",
            solver=self.name,
            axis=axis,
            value=value,
            supported=sup,
        )

    def require(
        self,
        kernel: str | KernelSpec,
        dim: int,
        *,
        tree: str | None = None,
        precision: str | None = None,
        output: str | None = None,
        param: Any = None,
    ) -> KernelSpec:
        """Assert that this solver supports the requested capability cell."""
        spec = validate_kernel_dim(kernel, dim, param=param)
        dim_i = int(dim)
        if spec.name not in self.kernels:
            raise self._reject("kernel", spec.name, sorted(self.kernels))
        if dim_i not in self.dims:
            raise self._reject("dim", dim_i, sorted(self.dims))
        if (spec.name, dim_i) in self.exclusions:
            allowed = [
                d
                for d in sorted(self.dims)
                if d in spec.valid_dims and (spec.name, d) not in self.exclusions
            ]
            raise self._reject("kernel_dim", (spec.name, dim_i), allowed)
        if tree is not None and _normalize_token(tree) not in self.trees:
            raise self._reject("tree", tree, sorted(self.trees))
        if precision is not None:
            norm_p = _normalize_precision(precision)
            if norm_p not in self.precisions:
                raise self._reject("precision", precision, sorted(self.precisions))
        if output is not None and _normalize_token(output) not in self.outputs:
            raise self._reject("output", output, sorted(self.outputs))
        return spec

    def supports(
        self,
        kernel: str | KernelSpec,
        dim: int,
        *,
        tree: str | None = None,
        precision: str | None = None,
        output: str | None = None,
        param: Any = None,
    ) -> bool:
        """Return ``True`` if :meth:`require` succeeds for the given cell."""
        try:
            self.require(
                kernel,
                dim,
                tree=tree,
                precision=precision,
                output=output,
                param=param,
            )
        except UnsupportedCapabilityError:
            return False
        return True

    def supported_cells(
        self,
        *,
        kernels: Sequence[str] | None = None,
        dims: Sequence[int] | None = None,
        trees: Sequence[str] | None = None,
        precisions: Sequence[str] | None = None,
    ) -> tuple[tuple[str, int, str, str], ...]:
        """Return all supported ``(kernel, dim, tree, precision)`` cells."""
        k_iter = (
            tuple(resolve_kernel(k).name for k in kernels)
            if kernels is not None
            else tuple(sorted(self.kernels))
        )
        d_iter = tuple(dims) if dims is not None else tuple(sorted(self.dims))
        t_iter = tuple(trees) if trees is not None else tuple(sorted(self.trees))
        p_iter = (
            tuple(_normalize_precision(p) for p in precisions)
            if precisions is not None
            else tuple(sorted(self.precisions))
        )
        return tuple(
            (k_name, d, tr, pr)
            for k_name in k_iter
            for d in d_iter
            if (
                k_name in self.kernels
                and d in self.dims
                and d in CANONICAL_KERNELS[k_name].valid_dims
                and (k_name, d) not in self.exclusions
            )
            for tr in t_iter
            if tr in self.trees
            for pr in p_iter
            if pr in self.precisions
        )


_SOLVER_CAPABILITIES: dict[str, SolverCapability] = {}


def register_solver_capability(
    name: str, cap: SolverCapability, *, overwrite: bool = False
) -> SolverCapability:
    """Register a :class:`SolverCapability` in the global capability matrix."""
    if not isinstance(cap, SolverCapability):
        raise TypeError(f"Expected SolverCapability, got {type(cap).__name__}")
    key = _normalize_token(name)
    if key != _normalize_token(cap.name):
        raise ValueError(
            f"Registration key {name!r} does not match capability name {cap.name!r}"
        )
    if key in _SOLVER_CAPABILITIES and not overwrite:
        raise ValueError(
            f"Solver capability {key!r} is already registered; "
            "pass overwrite=True to replace it"
        )
    _SOLVER_CAPABILITIES[key] = cap
    return cap


def get_solver_capability(name: str) -> SolverCapability:
    """Return the registered :class:`SolverCapability` for *name*."""
    key = _normalize_token(name)
    cap = _SOLVER_CAPABILITIES.get(key)
    if cap is None:
        known = tuple(sorted(_SOLVER_CAPABILITIES))
        raise UnsupportedCapabilityError(
            f"Unknown solver {name!r}; registered solvers are {known}",
            solver=name,
            axis="solver",
            value=name,
            supported=known,
        )
    return cap


def capability_matrix() -> dict[str, SolverCapability]:
    """Return a deterministic copy of the registered solver capability matrix."""
    return {k: _SOLVER_CAPABILITIES[k] for k in sorted(_SOLVER_CAPABILITIES)}


def _cap(
    name: str,
    kernels: Iterable[str],
    dims: Iterable[int],
    trees: Iterable[str],
    precisions: Iterable[str],
    outputs: Iterable[str],
    module_path: str,
    notes: str,
    exclusions: tuple[tuple[str, int], ...] = (),
) -> SolverCapability:
    """Construct a :class:`SolverCapability` from concise metadata literals."""
    return SolverCapability(
        name=name,
        kernels=frozenset(kernels),
        dims=frozenset(dims),
        trees=frozenset(trees),
        precisions=frozenset(precisions),
        outputs=frozenset(outputs),
        exclusions=exclusions,
        module_path=module_path,
        notes=notes,
    )


_U = ("uniform",)
_UA = ("uniform", "adaptive")
_P_FP64 = ("fp64",)
_P_AUTO32 = ("auto", "fp64", "fp32")

_INITIAL_SOLVER_CAPABILITIES: tuple[SolverCapability, ...] = (
    _cap(
        "fast_native_fmm", ("laplace", "yukawa"), (3,), _U,
        ("auto", "fp64", "fp32", "fp16_mixed"), ("pot",),
        "volumential.fmm.fast_native_fmm",
        "Pure-CPU 3D native point and volume FMM.",
    ),
    _cap(
        "adaptive_native_fmm", ("laplace", "yukawa", "helmholtz"), (2, 3), _UA,
        _P_AUTO32, ("pot", "grad"),
        "volumential.fmm.adaptive_native_fmm",
        "Pure-CPU adaptive 2D/3D point FMM with exact Lists 1-4.",
        exclusions=(("helmholtz", 3),),
    ),
    _cap(
        "box_dmk", ("laplace", "yukawa"), (2, 3), _UA,
        ("auto", "fp64", "fp32", "fp16", "fp16_mixed"), ("pot",),
        "volumential.dmk.box_dmk",
        "Table-free Box-DMK volume potential solver.",
    ),
    _cap(
        "pde_conforming", ("laplace", "yukawa", "helmholtz", "biharmonic"),
        (2, 3), _UA, ("auto", "fp64", "fp32", "fp16", "fp16_mixed", "mixed"),
        ("pot", "grad", "hess"),
        "volumential.fmm.pde_conforming",
        "PDE-conforming volume FMM engine.",
    ),
    _cap(
        "unified_boxcode", ("laplace", "yukawa", "helmholtz"), (1, 2, 3), _U,
        ("auto", "fp64", "fp32", "fp16_mixed"), ("pot", "grad"),
        "volumential.fmm.unified_boxcode",
        "Unified windowed proxy box-code solver in 1D/2D/3D.",
    ),
    _cap(
        "cutcell_local_fit", ("laplace", "yukawa", "helmholtz"), (2, 3), _UA,
        _P_FP64, ("pot", "grad"),
        "volumential.fmm.cutcell_local_fit",
        "Cut-cell local polynomial extension and adaptive octree BVP solver.",
    ),
    _cap(
        "octree_bie_multigrid",
        (
            "laplace", "yukawa", "helmholtz",
            "anisotropic_diffusion", "stokes", "elasticity",
        ),
        (2, 3), _UA, _P_FP64, ("pot",),
        "volumential.fmm.octree_bie_multigrid",
        "Octree BIE multigrid preconditioner and solver.",
        exclusions=(
            ("anisotropic_diffusion", 2), ("stokes", 2), ("elasticity", 2)
        ),
    ),
    _cap(
        "fast_volume_pareto", ("laplace", "yukawa"), (3,), _UA,
        _P_AUTO32, ("pot",),
        "volumential.fmm.fast_volume_pareto",
        "3D SOG/DMK Pareto volume potential engine.",
    ),
    _cap(
        "tables_identity", ("laplace", "biharmonic"), (2, 3), _UA,
        _P_FP64, ("pot", "grad", "hess"),
        "volumential.tables.identity",
        "Dimension-reducing identity near-field table builder.",
    ),
    _cap(
        "tables_windowed_rke", ("yukawa", "helmholtz"), (2, 3), _UA,
        _P_FP64, ("pot",),
        "volumential.tables.windowed_rke",
        "Windowed reduced kernel expansion (RKE) screened table builder.",
    ),
    _cap(
        "tables_duffy", CANONICAL_KERNEL_NAMES, (1, 2, 3), _UA,
        _P_FP64, ("pot", "grad", "hess"),
        "volumential.tables.duffy",
        "General-dimension Duffy radial-desingularization quadrature.",
    ),
)

for _initial_cap in _INITIAL_SOLVER_CAPABILITIES:
    register_solver_capability(_initial_cap.name, _initial_cap)


__all__ = [
    "CANONICAL_KERNELS",
    "CANONICAL_KERNEL_NAMES",
    "VALID_DIMS",
    "VALID_OUTPUTS",
    "VALID_PRECISIONS",
    "VALID_TREES",
    "KernelSpec",
    "SolverCapability",
    "UnsupportedCapabilityError",
    "capability_matrix",
    "get_solver_capability",
    "list_kernels",
    "register_solver_capability",
    "resolve_kernel",
    "validate_kernel_dim",
]
