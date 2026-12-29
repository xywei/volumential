# SPDX-License-Identifier: MIT
"""Unified 3D PDE specifications and constants for target-specific expansions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import special

from volumential.kernels.greens import eval_vector_sl_greens_3d


try:
    from volumential.fmm.nonclassical_pde_fmm import (
        DEFAULT_ADVECTION_DRIFT,
        DEFAULT_ANISOTROPIC_EIGENVALUES,
        DEFAULT_MODIFIED_BIHARMONIC_KAPPA,
        DEFAULT_NAVIER_MU,
        DEFAULT_NAVIER_NU,
        _default_rotation_3d,
    )
except ImportError:
    DEFAULT_ANISOTROPIC_EIGENVALUES: tuple[float, float, float] = (1.0, 4.0, 9.0)
    DEFAULT_ADVECTION_DRIFT: tuple[float, float, float] = (1.2, -0.8, 1.5)
    DEFAULT_MODIFIED_BIHARMONIC_KAPPA: float = 2.0
    DEFAULT_NAVIER_MU: float = 1.0
    DEFAULT_NAVIER_NU: float = 0.3

    def _default_rotation_3d() -> np.ndarray:
        """Return a deterministic non-axis-aligned proper rotation in SO(3)."""
        a, b, c = 0.7, 0.6, 0.5
        ca, sa = math.cos(a), math.sin(a)
        cb, sb = math.cos(b), math.sin(b)
        cc, sc = math.cos(c), math.sin(c)
        rz = np.array(
            [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
        )
        ry = np.array(
            [[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float64
        )
        rx = np.array(
            [[1.0, 0.0, 0.0], [0.0, cc, -sc], [0.0, sc, cc]], dtype=np.float64
        )
        return np.ascontiguousarray(rz @ ry @ rx, dtype=np.float64)


#: Supported 3D PDE family identifiers.
UniversalPDEKind = Literal[
    "laplace",
    "yukawa",
    "helmholtz",
    "biharmonic",
    "modified_biharmonic",
    "anisotropic_diffusion",
    "advection_diffusion",
    "stokes",
    "navier_elasticity",
    "fractional_laplacian",
    "windowed_rke_erf",
]

#: Continuous symmetry class determining whether 1D zonal collapse applies.
PDESymmetryKind = Literal[
    "isotropic",
    "affine_isotropic",
    "gauge_isotropic",
    "non_reducible",
]

#: Selected local-expansion execution strategy.
LocalExpansionStrategy = Literal["target_specific", "shared_ball"]

#: Ordered tuple of all supported PDE kernels in this module.
ALL_UNIVERSAL_PDE_KINDS: tuple[UniversalPDEKind, ...] = (
    "laplace",
    "yukawa",
    "helmholtz",
    "biharmonic",
    "modified_biharmonic",
    "anisotropic_diffusion",
    "advection_diffusion",
    "stokes",
    "navier_elasticity",
    "fractional_laplacian",
    "windowed_rke_erf",
)

#: Default screening parameter for 3D Yukawa.
DEFAULT_YUKAWA_KAPPA: float = 2.0

#: Default wavenumber for 3D Helmholtz.
DEFAULT_HELMHOLTZ_WAVENUMBER: float = 2.5

#: Default fractional order :math:`s \\in (0, 3/2)` for 3D fractional Laplacian.
DEFAULT_FRACTIONAL_S: float = 0.5

#: Default Gaussian smoothing length :math:`\\sigma` for the windowed RKE kernel.
DEFAULT_WINDOWED_RKE_SIGMA: float = 0.55

_INV_4PI: float = 1.0 / (4.0 * math.pi)
_INV_8PI: float = 1.0 / (8.0 * math.pi)



# ---------------------------------------------------------------------------
# 3. Unified PDE Specifications Across All 9 Families
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UniversalPDESpec:
    """Specification for any of the 3D PDE families supported by the universal layer.

    Encapsulates physical parameters, symmetry class, exact free-space
    Green's function (monopole and normal dipole), whitening map for rotated
    anisotropic diffusion, gauge drift for advection--diffusion, and Lamé
    constants for Stokes / Navier linear elasticity.
    """

    kind: UniversalPDEKind
    kappa: float = DEFAULT_YUKAWA_KAPPA
    wavenumber: float = DEFAULT_HELMHOLTZ_WAVENUMBER
    aniso_eigenvalues: tuple[float, float, float] = DEFAULT_ANISOTROPIC_EIGENVALUES
    aniso_rotation: np.ndarray | None = None
    drift: tuple[float, float, float] = DEFAULT_ADVECTION_DRIFT
    mu: float = DEFAULT_NAVIER_MU
    nu: float = DEFAULT_NAVIER_NU
    fractional_s: float = DEFAULT_FRACTIONAL_S
    sigma: float = DEFAULT_WINDOWED_RKE_SIGMA

    def __post_init__(self) -> None:
        if self.kind not in ALL_UNIVERSAL_PDE_KINDS:
            raise ValueError(f"Unsupported PDE kind: {self.kind!r}")
        if self.kind in ("yukawa", "modified_biharmonic") and self.kappa <= 0.0:
            raise ValueError(f"{self.kind} requires kappa > 0, got {self.kappa}")
        if self.kind == "helmholtz" and self.wavenumber <= 0.0:
            raise ValueError(
                f"helmholtz requires wavenumber > 0, got {self.wavenumber}"
            )
        if self.kind == "anisotropic_diffusion" and (
            len(self.aniso_eigenvalues) != 3
            or any(v <= 0.0 for v in self.aniso_eigenvalues)
        ):
            raise ValueError(
                "aniso_eigenvalues must be 3 positive numbers, "
                f"got {self.aniso_eigenvalues!r}"
            )
        if self.kind in ("stokes", "navier_elasticity") and self.mu <= 0.0:
            raise ValueError(f"{self.kind} requires mu > 0, got {self.mu}")
        if self.kind == "navier_elasticity" and not (-1.0 < self.nu < 0.5):
            raise ValueError(
                f"navier_elasticity requires nu in (-1, 0.5), got {self.nu}"
            )
        if self.kind == "fractional_laplacian" and not (
            0.0 < self.fractional_s < 1.5
        ):
            raise ValueError(
                "fractional_laplacian requires s in (0, 1.5), "
                f"got {self.fractional_s}"
            )
        if self.kind == "windowed_rke_erf" and self.sigma <= 0.0:
            raise ValueError(
                f"windowed_rke_erf requires sigma > 0, got {self.sigma}"
            )

    @property
    def is_complex(self) -> bool:
        """Whether potentials are complex-valued (``True`` for 3D Helmholtz)."""
        return self.kind == "helmholtz"

    @property
    def is_vector(self) -> bool:
        """Whether the PDE is a coupled 3-component vector system."""
        return self.kind in ("stokes", "navier_elasticity")

    @property
    def n_components(self) -> int:
        """Number of vector components (``3`` for Stokes/Navier, else ``1``)."""
        return 3 if self.is_vector else 1

    @property
    def symmetry(self) -> PDESymmetryKind:
        """Continuous symmetry classification driving zonal reduction."""
        if self.kind == "anisotropic_diffusion":
            return "affine_isotropic"
        if self.kind == "advection_diffusion":
            return "gauge_isotropic"
        return "isotropic"

    @property
    def whitening_matrix(self) -> np.ndarray:
        """Symmetric :math:`A^{-1/2}` whitening matrix for anisotropic diffusion."""
        eigs = np.asarray(self.aniso_eigenvalues, dtype=np.float64)
        q_rot = (
            _default_rotation_3d()
            if self.aniso_rotation is None
            else np.ascontiguousarray(self.aniso_rotation, dtype=np.float64)
        )
        return np.ascontiguousarray(
            q_rot @ np.diag(1.0 / np.sqrt(eigs)) @ q_rot.T, dtype=np.float64
        )

    @property
    def det_a_sqrt(self) -> float:
        """Return :math:`\\sqrt{\\det A}` for anisotropic diffusion."""
        eigs = self.aniso_eigenvalues
        return math.sqrt(float(eigs[0] * eigs[1] * eigs[2]))

    @property
    def c1_c2(self) -> tuple[float, float]:
        """Return ``(c1, c2)`` isotropic tensor weights for Stokes/Kelvinlet."""
        if self.kind == "stokes":
            c = 1.0 / (8.0 * math.pi * self.mu)
            return c, c
        c2 = 1.0 / (16.0 * math.pi * self.mu * (1.0 - self.nu))
        c1 = (3.0 - 4.0 * self.nu) * c2
        return c1, c2

    @property
    def fractional_lambda(self) -> float:
        """Gegenbauer parameter :math:`\\lambda = 3/2 - s`."""
        return 1.5 - float(self.fractional_s)

    @property
    def fractional_prefactor(self) -> float:
        """Normalization :math:`c_s = \\Gamma(3/2-s)/(4^s \\pi^{3/2} \\Gamma(s))`."""
        s = float(self.fractional_s)
        lam = 1.5 - s
        return float(math.gamma(lam) / ((4.0**s) * (math.pi**1.5) * math.gamma(s)))

    def radial_kernel_scalar(self, r: np.ndarray) -> np.ndarray:
        """Evaluate the underlying 1D radial scalar kernel :math:`G(r)`."""
        dist = np.asarray(r, dtype=np.float64)
        if self.kind == "laplace":
            return _INV_4PI / dist
        if self.kind == "yukawa":
            return _INV_4PI * np.exp(-self.kappa * dist) / dist
        if self.kind == "helmholtz":
            return _INV_4PI * np.exp(1j * self.wavenumber * dist) / dist
        if self.kind == "biharmonic":
            return -_INV_8PI * dist
        if self.kind == "modified_biharmonic":
            kap = self.kappa
            return (-_INV_4PI / (kap * kap)) * np.expm1(-kap * dist) / dist
        if self.kind == "anisotropic_diffusion":
            return (_INV_4PI / self.det_a_sqrt) / dist
        if self.kind == "advection_diffusion":
            kap = float(np.linalg.norm(self.drift))
            return _INV_4PI * np.exp(-kap * dist) / dist
        if self.kind == "fractional_laplacian":
            return self.fractional_prefactor * np.power(
                dist, -2.0 * self.fractional_lambda
            )
        if self.kind == "windowed_rke_erf":
            sig = self.sigma
            u = dist / sig
            small = dist < 1e-4 * sig
            d_safe = np.where(small, 1.0, dist)
            u2 = np.where(small, u * u, 0.0)
            lim = (1.0 / (2.0 * (math.pi**1.5) * sig)) * (
                1.0 - u2 / 3.0 + 0.1 * u2 * u2 - (u2**3) / 42.0
            )
            return np.where(small, lim, _INV_4PI * special.erf(u) / d_safe)
        raise ValueError(
            f"PDE {self.kind!r} is a 3x3 vector kernel; use tensor_kernel_eval"
        )

    def tensor_kernel_eval(self, disp: np.ndarray) -> np.ndarray:
        """Evaluate the :math:`3 \\times 3` Green's tensor for Stokes/Kelvinlet."""
        if not self.is_vector:
            raise ValueError(f"PDE {self.kind!r} is scalar, not a 3x3 tensor")
        return eval_vector_sl_greens_3d(
            disp,
            family=self.kind,
            mu=float(self.mu),
            nu=float(self.nu),
            diag_tol_sq=0.0,
        )


def make_universal_pde_spec(
    kind: UniversalPDEKind, **kwargs: Any
) -> UniversalPDESpec:
    """Construct a :class:`UniversalPDESpec` with canonical defaults."""
    return UniversalPDESpec(kind=kind, **kwargs)


def make_all_default_pde_specs() -> dict[UniversalPDEKind, UniversalPDESpec]:
    """Return a dictionary of default specifications for all supported PDEs."""
    return {kind: UniversalPDESpec(kind=kind) for kind in ALL_UNIVERSAL_PDE_KINDS}

