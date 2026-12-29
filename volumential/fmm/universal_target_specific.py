# SPDX-License-Identifier: MIT
"""Universal / Automatic Target-Specific O(p) Local Expansion Layer for 3D PDEs.

Provides a unified, compiled C99+OpenMP (with pure-NumPy fallback)
target-specific :math:`O(p)` local expansion layer across Volumential's
entire 3D orthonormal-sphere PDE family, together with an automatic
formula-free 1D meridian zonal extractor (:class:`AutomaticZonalExtractor`),
exact apples-to-apples compiled :math:`O(p^2)` orthonormal sphere local
expansion baselines, an explicit complexity regime selector
(:func:`select_local_expansion_strategy`), and an honest non-reducible
anisotropic control case (:func:`eval_nonreducible_cubic_kernel`).

For any :math:`O(3)`-invariant scalar kernel
:math:`G(\\|\\mathbf{u} - \\mathbf{v}\\|)` (or any PDE reducible to one by an
exact affine whitening map or exponential gauge transform), the spherical
harmonic addition theorem yields the exact algebraic identity

.. math::

    \\sum_{\\ell=0}^{p} g_{\\ell}(r, R)
    \\left[
        \\frac{4\\pi}{2\\ell + 1}
        \\sum_{m=-\\ell}^{\\ell} Y_{\\ell m}(\\hat{\\mathbf{u}})
        \\, Y_{\\ell m}(\\hat{\\mathbf{v}})
    \\right]
    \\equiv
    \\sum_{\\ell=0}^{p} g_{\\ell}(r, R)\\, P_{\\ell}(\\hat{\\mathbf{u}} \\cdot
    \\hat{\\mathbf{v}}),

collapsing the :math:`O(p^2)` local expansion to :math:`O(p)` per
source--target pair with zero extra approximation error.

Supported PDE families
----------------------
1. **3D Laplace** (:math:`\\Delta u = 0`): pole-free scaled Legendre
   :math:`S_\\ell = (r/R)^\\ell P_\\ell(t)`.
2. **3D Yukawa** (:math:`(-\\Delta + \\kappa^2) u = 0`): unconditionally
   stable continued-fraction spherical Bessel ratio
   :math:`(2\\ell+1) i_\\ell(\\kappa r) \\tilde{k}_\\ell(\\kappa R) P_\\ell(t)`.
3. **3D Helmholtz** (:math:`(\\Delta + k^2) u = 0`): Miller-downward
   :math:`j_\\ell` and upward :math:`y_\\ell` giving full-FP64
   :math:`(2\\ell+1) j_\\ell(k r) h_\\ell^{(1)}(k R) P_\\ell(t)`.
4. **3D Biharmonic** (:math:`\\Delta^2 u = 0`): exact 2-mode Almansi/Legendre
   recurrence.
5. **3D Modified Biharmonic / Brinkman**
   (:math:`\\Delta(\\Delta - \\kappa^2) u = 0`): exact Laplace minus Yukawa.
6. **Rotated 3D Anisotropic Diffusion**
   (:math:`-\\nabla \\cdot (A \\nabla u) = 0`): exact whitening
   :math:`\\tilde{\\mathbf{x}} = A^{-1/2} \\mathbf{x}` to :math:`O(p)` Laplace.
7. **3D Advection--Diffusion**
   (:math:`-\\Delta u + 2\\mathbf{b} \\cdot \\nabla u = 0`): exact gauge
   factor :math:`e^{\\mathbf{b} \\cdot (\\mathbf{x} - \\mathbf{y})}` to
   :math:`O(p)` Yukawa with :math:`\\kappa = \\|\\mathbf{b}\\|`.
8. **3D Stokes (Stokeslet) & 3D Navier Linear Elasticity (Kelvinlet)**:
   exact symmetric, divergence-free/Navier-nullspace :math:`3 \\times 3`
   zonal tensor recurrence from :math:`S_\\ell, D_\\ell, E_\\ell` using 4
   scalar accumulators.
9. **Black-Box Radial Kernels**:
   **Fractional Laplacian** (:math:`G_s(r) = c_s r^{2s - 3}`, exact
   :math:`O(p)` Gegenbauer recurrence :math:`C_\\ell^{(3/2-s)}(t)`) and
   **Windowed RKE / DMK Smooth Kernel**
   (:math:`\\operatorname{erf}(r/\\sigma)/(4\\pi r)`,
   extracted formula-free via :class:`AutomaticZonalExtractor` with zero
   runtime quadrature).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from scipy import special

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._universal_ts_kernels import (
    cached_l_tables as _cached_l_tables,
    load_universal_ts_aot_helpers as _load_uts_aot_helpers,
    make_uts_rows as _make_uts_rows,
    native_c_universal_ts_kernel as _uts_kernel,
    universal_ts_aot_helpers_available as _uts_aot_available,
)
from volumential.kernels.greens import eval_vector_sl_greens_3d
from volumential.kernels.special_functions import (
    cheb_diff_matrix as _cheb_diff_matrix,
    cheb_nodes_and_transform as _cheb_nodes_and_transform,
    eval_cheb_vander as _eval_cheb_vander,
)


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
# 1. Loopty Native-C & Verified AOT Backend Helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _cached_uts_src_tgt_rows(
    n_balls: int,
    n_src_shared: int,
    s_off_bytes: bytes | None,
    t_off_bytes: bytes,
    nt: int,
) -> tuple[Any, Any]:
    """Memoize immutable Loopty Rows CSR index tables across repeated calls."""
    t_off = np.frombuffer(t_off_bytes, dtype=np.int64)
    tgt_idx = np.arange(nt, dtype=np.int32)
    tgt_rows = _make_uts_rows(t_off, tgt_idx)
    if s_off_bytes is not None:
        s_off = np.frombuffer(s_off_bytes, dtype=np.int64)
        n_s = int(s_off[-1])
        src_idx = np.arange(n_s, dtype=np.int32)
        src_rows = _make_uts_rows(s_off, src_idx)
    else:
        s_off_exp = np.arange(
            0, (n_balls + 1) * n_src_shared, n_src_shared, dtype=np.int64
        )
        src_idx = np.tile(np.arange(n_src_shared, dtype=np.int32), n_balls)
        src_rows = _make_uts_rows(s_off_exp, src_idx)
    return src_rows, tgt_rows


def _build_uts_src_tgt_rows(
    n_balls: int,
    n_src_shared: int,
    s_off: np.ndarray | None,
    t_off: np.ndarray,
    nt: int,
) -> tuple[Any, Any]:
    """Construct (or retrieve cached) Loopty Rows CSR indices for balls."""
    if n_balls <= 4096:
        t_b = np.ascontiguousarray(t_off, dtype=np.int64).tobytes()
        s_b = (
            None
            if s_off is None
            else np.ascontiguousarray(s_off, dtype=np.int64).tobytes()
        )
        return _cached_uts_src_tgt_rows(
            int(n_balls), int(n_src_shared), s_b, t_b, int(nt)
        )
    tgt_idx = np.arange(nt, dtype=np.int32)
    tgt_rows = _make_uts_rows(t_off, tgt_idx)
    if s_off is not None:
        n_s = int(s_off[-1])
        src_idx = np.arange(n_s, dtype=np.int32)
        src_rows = _make_uts_rows(s_off, src_idx)
    else:
        s_off_exp = np.arange(
            0, (n_balls + 1) * n_src_shared, n_src_shared, dtype=np.int64
        )
        src_idx = np.tile(np.arange(n_src_shared, dtype=np.int32), n_balls)
        src_rows = _make_uts_rows(s_off_exp, src_idx)
    return src_rows, tgt_rows


@lru_cache(maxsize=16)
def _cached_uts_bound_plan(
    kind: str,
    parallel: bool,
    has_ord1: bool,
    n_balls: int,
    n_src_shared: int,
    n_src: int,
    nt: int,
    n_rec: int,
    s_off_bytes: bytes | None,
    t_off_bytes: bytes,
    scalars: tuple[tuple[str, float], ...],
) -> tuple[dict[str, np.ndarray], np.ndarray, Any]:
    """Bind one Loopty polynomial TS kernel onto reusable staging buffers."""
    src_rows, tgt_rows = _cached_uts_src_tgt_rows(
        n_balls, n_src_shared, s_off_bytes, t_off_bytes, nt
    )
    l_vals, inv_l, inv_2lp3, inv_2lm1 = _cached_l_tables(n_rec)
    bufs: dict[str, np.ndarray] = {
        "centers": np.empty((n_balls, 3), dtype=np.float64),
        "sources": np.empty((n_src, 3), dtype=np.float64),
        "targets": np.empty((nt, 3), dtype=np.float64),
    }
    is_vec = kind == "ts_elasticity_3d"
    if is_vec:
        bufs["forces"] = np.empty((n_src, 3), dtype=np.float64)
        out_buf = np.empty((nt, 3), dtype=np.float64)
    else:
        bufs["charges"] = np.empty(n_src, dtype=np.float64)
        out_buf = np.empty(nt, dtype=np.float64)
        if kind.endswith("_full"):
            bufs["normals"] = np.empty((n_src, 3), dtype=np.float64)
            bufs["dipoles"] = np.empty(n_src, dtype=np.float64)
    kw: dict[str, Any] = {
        **bufs,
        "src_idx": src_rows,
        "tgt_idx": tgt_rows,
        "l_vals": l_vals,
        "inv_l": inv_l,
        "out": out_buf,
    }
    if kind in (
        "ts_biharmonic_3d_mono",
        "ts_biharmonic_3d_full",
        "ts_elasticity_3d",
    ):
        kw["inv_2lp3"] = inv_2lp3
        kw["inv_2lm1"] = inv_2lm1
    for sk, sv in scalars:
        kw[sk] = sv
    kern = _uts_kernel(kind, "<f8", parallel=parallel, has_ord1=has_ord1)
    return bufs, out_buf, kern.bind(**kw)


def _run_uts_poly_kernel(
    kind: str,
    *,
    parallel: bool,
    has_ord1: bool,
    n_balls: int,
    n_src_shared: int,
    s_off: np.ndarray | None,
    t_off: np.ndarray,
    n_rec: int,
    centers: np.ndarray,
    sources: np.ndarray,
    targets: np.ndarray,
    charges: np.ndarray | None = None,
    forces: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    scalars: tuple[tuple[str, float], ...] = (),
) -> np.ndarray:
    """Execute a Loopty polynomial TS kernel via cached bound plan or direct."""
    n_src = int(sources.shape[0])
    nt = int(targets.shape[0])
    if n_balls <= 4096 and n_src <= 131072 and nt <= 131072:
        t_b = np.ascontiguousarray(t_off, dtype=np.int64).tobytes()
        s_b = (
            None
            if s_off is None
            else np.ascontiguousarray(s_off, dtype=np.int64).tobytes()
        )
        bufs, out_buf, fn = _cached_uts_bound_plan(
            kind,
            bool(parallel),
            bool(has_ord1),
            int(n_balls),
            int(n_src_shared),
            n_src,
            nt,
            int(n_rec),
            s_b,
            t_b,
            scalars,
        )
        np.copyto(bufs["centers"], centers)
        np.copyto(bufs["sources"], sources)
        np.copyto(bufs["targets"], targets)
        if forces is not None:
            np.copyto(bufs["forces"], forces)
        if charges is not None:
            np.copyto(bufs["charges"], charges)
        if normals is not None and "normals" in bufs:
            np.copyto(bufs["normals"], normals)
        if dipoles is not None and "dipoles" in bufs:
            np.copyto(bufs["dipoles"], dipoles)
        fn()
        return out_buf.copy()

    src_rows, tgt_rows = _build_uts_src_tgt_rows(
        n_balls, n_src_shared, s_off, t_off, nt
    )
    l_vals, inv_l, inv_2lp3, inv_2lm1 = _cached_l_tables(n_rec)
    out = (
        np.zeros((nt, 3), dtype=np.float64)
        if kind == "ts_elasticity_3d"
        else np.zeros(nt, dtype=np.float64)
    )
    kw: dict[str, Any] = {
        "centers": centers,
        "sources": sources,
        "src_idx": src_rows,
        "targets": targets,
        "tgt_idx": tgt_rows,
        "l_vals": l_vals,
        "inv_l": inv_l,
        "out": out,
    }
    if forces is not None:
        kw["forces"] = forces
    if charges is not None:
        kw["charges"] = charges
    if normals is not None and kind.endswith("_full"):
        kw["normals"] = normals
    if dipoles is not None and kind.endswith("_full"):
        kw["dipoles"] = dipoles
    if kind in (
        "ts_biharmonic_3d_mono",
        "ts_biharmonic_3d_full",
        "ts_elasticity_3d",
    ):
        kw["inv_2lp3"] = inv_2lp3
        kw["inv_2lm1"] = inv_2lm1
    for sk, sv in scalars:
        kw[sk] = sv
    kern = _uts_kernel(kind, "<f8", parallel=parallel, has_ord1=has_ord1)
    kern(**kw)
    return out


def _set_uts_omp_threads(n_threads: int) -> None:
    """Configure OpenMP thread count for compiled Loopty/AOT runs."""
    aot = _load_uts_aot_helpers()
    if aot is not None and "set_omp_threads_uts_c" in aot.external_function_names:
        aot["set_omp_threads_uts_c"](max(1, int(n_threads)))


def universal_ts_c_available() -> bool:
    """Return True when the Loopty Native-C and AOT helpers are ready."""
    return bool(native_c_available() and _uts_aot_available())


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


# ---------------------------------------------------------------------------
# 4. Automatic Formula-Free Zonal Extractor (Scalar & 3x3 Isotropic Vector)
# ---------------------------------------------------------------------------


def _choose_meridian_quadrature(order: int, r_max: float, r_min_src: float) -> int:
    """Select Gauss--Legendre meridian quadrature order for machine precision."""
    ratio = r_min_src / max(r_max, 1e-12)
    if ratio > 1.05:
        n_q = max(
            2 * order + 32,
            min(256, math.ceil(26.0 / math.log(ratio)) + 16),
        )
    else:
        n_q = max(2 * order + 48, 128)
    return int(n_q)


@dataclass(frozen=True)
class ScalarZonalTable:
    """Compressed piecewise-Chebyshev zonal table for a scalar radial kernel.

    Stores formula-free extracted Legendre coefficients :math:`g_\\ell(r, R)`
    and their spectral radial derivatives :math:`\\partial_R g_\\ell(r, R)` on
    ``[0, r_max] x [R_min, R_max]`` so runtime evaluation performs zero
    quadrature and runs in pure :math:`O(p)` per source--target pair.  Also
    carries separable SVD factors for exact :math:`O(p^2)` shared-ball
    orthonormal-sphere evaluation.
    """

    order: int
    r_max: float
    r_min_src: float
    r_max_src: float
    panel_edges: np.ndarray  # (K, 2)
    coeffs: np.ndarray  # (K, p+1, n_r, n_src)
    dcoeffs_dr: np.ndarray  # (K, p+1, n_r, n_src)
    svd_ranks: np.ndarray  # (p+1,) int32
    svd_u: np.ndarray  # (p+1, max_rank, n_r)
    svd_v: np.ndarray  # (p+1, max_rank, K, n_R)
    svd_dv: np.ndarray  # (p+1, max_rank, K, n_R)
    meridian_quad_order: int

    @property
    def n_panels(self) -> int:
        """Number of radial panels covering ``[R_min, R_max]``."""
        return int(self.panel_edges.shape[0])

    @property
    def max_svd_rank(self) -> int:
        """Maximum separable radial SVD rank across all modes :math:`\\ell`."""
        return int(self.svd_u.shape[1])


@dataclass(frozen=True)
class VectorZonalTable:
    """Compressed 5-invariant Chebyshev zonal table for a 3x3 isotropic kernel.

    Stores the extracted Legendre coefficients of the five :math:`O(3)`-equivariant
    tensor invariants multiplying
    :math:`(I, \\hat{\\mathbf{u}}\\otimes\\hat{\\mathbf{u}},
    \\hat{\\mathbf{v}}\\otimes\\hat{\\mathbf{v}},
    \\hat{\\mathbf{u}}\\otimes\\hat{\\mathbf{v}},
    \\hat{\\mathbf{v}}\\otimes\\hat{\\mathbf{u}})`.
    """

    order: int
    r_max: float
    r_min_src: float
    r_max_src: float
    panel_edges: np.ndarray  # (K, 2)
    coeffs: np.ndarray  # (5, K, p+1, n_r, n_R)
    meridian_quad_order: int


class AutomaticZonalExtractor:
    """Formula-free 1D meridian zonal extractor and radial Chebyshev compressor.

    Given any :math:`O(3)`-invariant scalar kernel :math:`G(r)` or any
    :math:`O(3)`-equivariant :math:`3 \\times 3` vector kernel
    :math:`K(\\mathbf{r})`, pins the target on the north pole
    :math:`(0, 0, r)` and samples the source along the meridian
    :math:`(R\\sin\\theta_j, 0, R\\cos\\theta_j)` on Gauss--Legendre nodes
    :math:`t_j = \\cos\\theta_j` to extract exact Legendre zonal coefficients
    without hand-derived addition theorems.
    """

    @staticmethod
    def extract_scalar_zonal_coeffs(
        kernel_fn: Callable[[np.ndarray], np.ndarray],
        r: float | np.ndarray,
        r_src: float | np.ndarray,
        order: int,
        *,
        n_quad: int | None = None,
    ) -> np.ndarray:
        """Extract Legendre zonal coefficients :math:`g_\\ell(r, R)` on a meridian.

        Parameters
        ----------
        kernel_fn:
            Callable mapping scalar distance array ``d`` to kernel values ``G(d)``.
        r:
            Target radius or 1D array of target radii.
        r_src:
            Source radius or 1D array of source radii (broadcastable with ``r``).
        order:
            Maximum Legendre degree :math:`p`.
        n_quad:
            Optional Gauss--Legendre meridian quadrature order.

        Returns
        -------
        np.ndarray
            Extracted zonal coefficients of shape ``(*bcast_shape, p + 1)``.
        """
        r_arr, r_src_arr = np.broadcast_arrays(
            np.asarray(r, dtype=np.float64),
            np.asarray(r_src, dtype=np.float64),
        )
        r_max_v = float(np.max(r_arr)) if r_arr.size else 0.0
        r_min_v = float(np.min(r_src_arr)) if r_src_arr.size else 1.0
        nq = (
            int(n_quad)
            if n_quad is not None
            else _choose_meridian_quadrature(order, r_max_v, r_min_v)
        )
        t_gl, w_gl = leggauss(nq)
        v_leg = legvander(t_gl, order)  # (nq, p+1)
        scales = 0.5 * (2.0 * np.arange(order + 1, dtype=np.float64) + 1.0)
        m_leg = (w_gl[:, None] * v_leg) * scales[None, :]  # (nq, p+1)

        d2 = np.maximum(
            r_arr[..., None] ** 2
            + r_src_arr[..., None] ** 2
            - 2.0 * r_arr[..., None] * r_src_arr[..., None] * t_gl,
            0.0,
        )
        g_vals = kernel_fn(np.sqrt(d2))
        return np.asarray(g_vals @ m_leg)

    @staticmethod
    def extract_vector_zonal_coeffs(
        tensor_kernel_fn: Callable[[np.ndarray], np.ndarray],
        r: float,
        r_src: float,
        order: int,
        *,
        n_quad: int | None = None,
    ) -> np.ndarray:
        """Extract 5-invariant Legendre zonal coefficients for a 3x3 kernel.

        Returns an array of shape ``(5, order + 1)`` corresponding to the five
        :math:`O(3)`-equivariant tensor invariants
        :math:`(I, \\hat{\\mathbf{u}}\\otimes\\hat{\\mathbf{u}},
        \\hat{\\mathbf{v}}\\otimes\\hat{\\mathbf{v}},
        \\hat{\\mathbf{u}}\\otimes\\hat{\\mathbf{v}},
        \\hat{\\mathbf{v}}\\otimes\\hat{\\mathbf{u}})`.
        """
        nq = (
            int(n_quad)
            if n_quad is not None
            else _choose_meridian_quadrature(order, float(r), float(r_src))
        )
        t_gl, w_gl = leggauss(nq)
        s_gl = np.sqrt(np.maximum(1.0 - t_gl * t_gl, 1e-30))
        v_leg = legvander(t_gl, order)
        scales = 0.5 * (2.0 * np.arange(order + 1, dtype=np.float64) + 1.0)
        m_leg = (w_gl[:, None] * v_leg) * scales[None, :]  # (nq, p+1)

        # Target at north pole (0, 0, r), source on meridian (R sin, 0, R cos)
        disp = np.empty((nq, 3), dtype=np.float64)
        disp[:, 0] = -float(r_src) * s_gl
        disp[:, 1] = 0.0
        disp[:, 2] = float(r) - float(r_src) * t_gl

        k_mat = np.asarray(tensor_kernel_fn(disp), dtype=np.float64)  # (nq, 3, 3)
        a0 = k_mat[:, 1, 1]
        a2 = (k_mat[:, 0, 0] - a0) / (s_gl * s_gl)
        a4 = k_mat[:, 0, 2] / s_gl - t_gl * a2
        a3 = k_mat[:, 2, 0] / s_gl - t_gl * a2
        a1 = k_mat[:, 2, 2] - a0 - (t_gl * t_gl) * a2 - t_gl * (a3 + a4)
        invs = np.stack([a0, a1, a2, a3, a4], axis=0)  # (5, nq)
        return np.ascontiguousarray(invs @ m_leg, dtype=np.float64)

    @staticmethod
    def build_scalar_table(
        kernel_fn: Callable[[np.ndarray], np.ndarray],
        order: int,
        r_max: float,
        r_min_src: float,
        r_max_src: float,
        *,
        n_r: int | None = None,
        d_r_src: int = 11,
        max_panels: int = 32,
        tol: float = 1e-13,
        svd_tol: float = 1e-14,
    ) -> ScalarZonalTable:
        """Build a zero-runtime-quadrature piecewise-Chebyshev scalar zonal table.

        Adaptively splits ``[r_min_src, r_max_src]`` into Chebyshev panels of
        degree ``d_r_src`` until the trailing Chebyshev coefficients drop below
        ``tol``, also precomputing spectral :math:`\\partial_R` derivative
        tables for automatic normal-dipole evaluation and separable radial SVD
        factors for exact :math:`O(p^2)` shared-ball evaluation.
        """
        p = int(order)
        if p < 0 or p > 60:
            raise ValueError(f"order must lie in [0, 60], got {p}")
        rm = float(r_max)
        ra0 = float(r_min_src)
        rb0 = float(r_max_src)
        if rm <= 0.0 or ra0 <= 0.0 or rb0 <= ra0:
            raise ValueError(
                f"Invalid radial domain: r_max={rm}, "
                f"r_min_src={ra0}, r_max_src={rb0}"
            )
        nr = int(n_r) if n_r is not None else max(p + 12, 24)
        n_src_nodes = int(d_r_src) + 1
        nq = _choose_meridian_quadrature(p, rm, ra0)

        t_gl, w_gl = leggauss(nq)
        v_leg = legvander(t_gl, p)
        scales = 0.5 * (2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
        m_leg = (scales[:, None] * v_leg.T) * w_gl[None, :]  # (p+1, nq)

        xr_ref, w_r = _cheb_nodes_and_transform(nr)
        r_nodes = 0.5 * rm * (xr_ref + 1.0)
        x_src_ref, w_src = _cheb_nodes_and_transform(n_src_nodes)
        d_cheb = _cheb_diff_matrix(n_src_nodes)

        def _eval_panel(ra: float, rb: float) -> tuple[np.ndarray, np.ndarray]:
            src_nodes = 0.5 * (rb - ra) * x_src_ref + 0.5 * (rb + ra)
            rr = r_nodes[:, None, None]
            rr_s = src_nodes[None, :, None]
            tt = t_gl[None, None, :]
            d2 = np.maximum(rr * rr + rr_s * rr_s - 2.0 * rr * rr_s * tt, 0.0)
            vals = np.asarray(kernel_fn(np.sqrt(d2)), dtype=np.float64)
            g = np.einsum("lq,abq->lab", m_leg, vals)  # (p+1, nr, n_src_nodes)
            c_mat = np.einsum("ia,lab,jb->lij", w_r, g, w_src)
            scale_d = 2.0 / (rb - ra)
            dc_mat = scale_d * np.einsum("ij,laj->lai", d_cheb, c_mat)
            return c_mat, dc_mat

        queue: list[tuple[float, float]] = [(ra0, rb0)]
        edges_list: list[tuple[float, float]] = []
        coeffs_list: list[np.ndarray] = []
        dcoeffs_list: list[np.ndarray] = []

        while queue:
            ra, rb = queue.pop(0)
            c_mat, dc_mat = _eval_panel(ra, rb)
            norm_all = float(np.max(np.abs(c_mat))) + 1e-300
            tail = float(np.max(np.abs(c_mat[:, :, -2:]))) / norm_all
            if tail > tol and len(edges_list) + len(queue) + 2 <= max_panels:
                rmid = 0.5 * (ra + rb)
                queue.insert(0, (rmid, rb))
                queue.insert(0, (ra, rmid))
            else:
                edges_list.append((ra, rb))
                coeffs_list.append(c_mat)
                dcoeffs_list.append(dc_mat)

        panel_edges = np.ascontiguousarray(edges_list, dtype=np.float64)
        coeffs = np.ascontiguousarray(
            np.stack(coeffs_list, axis=0), dtype=np.float64
        )
        dcoeffs = np.ascontiguousarray(
            np.stack(dcoeffs_list, axis=0), dtype=np.float64
        )
        k_cnt = panel_edges.shape[0]

        # Build separable SVD factors for each mode l across r and R nodes
        # in Chebyshev coefficient space: M_l has shape (nr, K * n_src_nodes).
        u_list: list[np.ndarray] = []
        v_list: list[np.ndarray] = []
        dv_list: list[np.ndarray] = []
        ranks = np.empty(p + 1, dtype=np.int32)
        for ell in range(p + 1):
            # Transpose (K, nr, n_src) -> (nr, K * n_src)
            mat_l = np.transpose(coeffs[:, ell, :, :], (1, 0, 2)).reshape(
                nr, k_cnt * n_src_nodes
            )
            u_svd, s_svd, vt_svd = np.linalg.svd(mat_l, full_matrices=False)
            if s_svd[0] == 0.0:
                rk = 1
            else:
                rk = int(np.sum(s_svd > svd_tol * s_svd[0]))
                rk = max(1, rk)
            ranks[ell] = rk
            u_fac = u_svd[:, :rk].T  # (rk, nr)
            v_fac = (s_svd[:rk, None] * vt_svd[:rk, :]).reshape(
                rk, k_cnt, n_src_nodes
            )
            # Spectral R-derivative of each panel of v_fac
            dv_fac = np.empty_like(v_fac)
            for kp in range(k_cnt):
                scale_d = 2.0 / (panel_edges[kp, 1] - panel_edges[kp, 0])
                dv_fac[:, kp, :] = scale_d * (v_fac[:, kp, :] @ d_cheb.T)
            u_list.append(u_fac)
            v_list.append(v_fac)
            dv_list.append(dv_fac)

        max_rk = int(np.max(ranks))
        svd_u = np.zeros((p + 1, max_rk, nr), dtype=np.float64)
        svd_v = np.zeros((p + 1, max_rk, k_cnt, n_src_nodes), dtype=np.float64)
        svd_dv = np.zeros((p + 1, max_rk, k_cnt, n_src_nodes), dtype=np.float64)
        for ell in range(p + 1):
            rk = int(ranks[ell])
            svd_u[ell, :rk, :] = u_list[ell]
            svd_v[ell, :rk, :, :] = v_list[ell]
            svd_dv[ell, :rk, :, :] = dv_list[ell]

        return ScalarZonalTable(
            order=p,
            r_max=rm,
            r_min_src=ra0,
            r_max_src=rb0,
            panel_edges=panel_edges,
            coeffs=coeffs,
            dcoeffs_dr=dcoeffs,
            svd_ranks=ranks,
            svd_u=np.ascontiguousarray(svd_u, dtype=np.float64),
            svd_v=np.ascontiguousarray(svd_v, dtype=np.float64),
            svd_dv=np.ascontiguousarray(svd_dv, dtype=np.float64),
            meridian_quad_order=nq,
        )

    @staticmethod
    def build_vector_table(
        tensor_kernel_fn: Callable[[np.ndarray], np.ndarray],
        order: int,
        r_max: float,
        r_min_src: float,
        r_max_src: float,
        *,
        n_r: int | None = None,
        d_r_src: int = 11,
        max_panels: int = 32,
        tol: float = 1e-13,
    ) -> VectorZonalTable:
        """Build a zero-quadrature 5-invariant table for a 3x3 isotropic kernel."""
        p = int(order)
        rm = float(r_max)
        ra0 = float(r_min_src)
        rb0 = float(r_max_src)
        nr = int(n_r) if n_r is not None else max(p + 12, 24)
        n_src_nodes = int(d_r_src) + 1
        nq = _choose_meridian_quadrature(p, rm, ra0)

        t_gl, w_gl = leggauss(nq)
        s_gl = np.sqrt(np.maximum(1.0 - t_gl * t_gl, 1e-30))
        v_leg = legvander(t_gl, p)
        scales = 0.5 * (2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
        m_leg = (scales[:, None] * v_leg.T) * w_gl[None, :]

        xr_ref, w_r = _cheb_nodes_and_transform(nr)
        r_nodes = 0.5 * rm * (xr_ref + 1.0)
        x_src_ref, w_src = _cheb_nodes_and_transform(n_src_nodes)

        def _eval_panel(ra: float, rb: float) -> np.ndarray:
            src_nodes = 0.5 * (rb - ra) * x_src_ref + 0.5 * (rb + ra)
            # disp shape (nr, n_src_nodes, nq, 3)
            rr = r_nodes[:, None, None]
            rr_s = src_nodes[None, :, None]
            disp = np.empty((nr, n_src_nodes, nq, 3), dtype=np.float64)
            disp[..., 0] = -rr_s * s_gl[None, None, :]
            disp[..., 1] = 0.0
            disp[..., 2] = rr - rr_s * t_gl[None, None, :]
            k_mat = np.asarray(tensor_kernel_fn(disp), dtype=np.float64)
            a0 = k_mat[..., 1, 1]
            a2 = (k_mat[..., 0, 0] - a0) / (s_gl[None, None, :] ** 2)
            a4 = k_mat[..., 0, 2] / s_gl[None, None, :] - t_gl[None, None, :] * a2
            a3 = k_mat[..., 2, 0] / s_gl[None, None, :] - t_gl[None, None, :] * a2
            a1 = (
                k_mat[..., 2, 2]
                - a0
                - (t_gl[None, None, :] ** 2) * a2
                - t_gl[None, None, :] * (a3 + a4)
            )
            invs = np.stack([a0, a1, a2, a3, a4], axis=0)  # (5, nr, n_src, nq)
            g = np.einsum("lq,vabq->vlab", m_leg, invs)
            return np.einsum("ia,vlab,jb->vlij", w_r, g, w_src)

        queue: list[tuple[float, float]] = [(ra0, rb0)]
        edges_list: list[tuple[float, float]] = []
        coeffs_list: list[np.ndarray] = []

        while queue:
            ra, rb = queue.pop(0)
            c_mat = _eval_panel(ra, rb)
            norm_all = float(np.max(np.abs(c_mat))) + 1e-300
            tail = float(np.max(np.abs(c_mat[:, :, :, -2:]))) / norm_all
            if tail > tol and len(edges_list) + len(queue) + 2 <= max_panels:
                rmid = 0.5 * (ra + rb)
                queue.insert(0, (rmid, rb))
                queue.insert(0, (ra, rmid))
            else:
                edges_list.append((ra, rb))
                coeffs_list.append(c_mat)

        panel_edges = np.ascontiguousarray(edges_list, dtype=np.float64)
        # Stack to (K, 5, p+1, nr, n_src) then transpose to (5, K, p+1, nr, n_src)
        coeffs = np.ascontiguousarray(
            np.transpose(np.stack(coeffs_list, axis=0), (1, 0, 2, 3, 4)),
            dtype=np.float64,
        )
        return VectorZonalTable(
            order=p,
            r_max=rm,
            r_min_src=ra0,
            r_max_src=rb0,
            panel_edges=panel_edges,
            coeffs=coeffs,
            meridian_quad_order=nq,
        )

    @staticmethod
    def evaluate_scalar(
        table: ScalarZonalTable,
        sources: np.ndarray,
        charges: np.ndarray | None,
        targets: np.ndarray,
        centers: np.ndarray,
        *,
        normals: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        src_offsets: np.ndarray | None = None,
        tgt_offsets: np.ndarray | None = None,
        n_threads: int = 1,
        use_c: bool = True,
    ) -> np.ndarray:
        """Evaluate a precomputed :class:`ScalarZonalTable` in pure :math:`O(p)`."""
        c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
            _normalize_batched_inputs(
                sources, targets, centers, src_offsets, tgt_offsets
            )
        )
        q_arr = (
            None
            if charges is None
            else np.ascontiguousarray(charges, dtype=np.float64).ravel()
        )
        n_arr = (
            None
            if normals is None
            else np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
        )
        d_arr = (
            None
            if dipoles is None
            else np.ascontiguousarray(dipoles, dtype=np.float64).ravel()
        )
        out = np.zeros(t_arr.shape[0], dtype=np.float64)
        aot = _load_uts_aot_helpers() if use_c else None
        if aot is not None:
            aot["ts_auto_zonal_scalar_3d"](
                n_balls,
                table.order,
                table.n_panels,
                int(table.coeffs.shape[2]),
                int(table.coeffs.shape[3]),
                float(table.r_max),
                np.ascontiguousarray(table.panel_edges, dtype=np.float64),
                np.ascontiguousarray(table.coeffs, dtype=np.float64),
                np.ascontiguousarray(table.dcoeffs_dr, dtype=np.float64),
                c_arr,
                s_arr,
                q_arr,
                n_arr,
                d_arr,
                s_off,
                n_src_shared,
                t_arr,
                t_off,
                max(1, int(n_threads)),
                out,
            )
            return out

        return _numpy_auto_zonal_scalar(
            table, c_arr, s_arr, q_arr, n_arr, d_arr, s_off, t_arr, t_off
        )

    @staticmethod
    def evaluate_scalar_shared_ball(
        table: ScalarZonalTable,
        sources: np.ndarray,
        charges: np.ndarray | None,
        targets: np.ndarray,
        centers: np.ndarray,
        *,
        normals: np.ndarray | None = None,
        dipoles: np.ndarray | None = None,
        src_offsets: np.ndarray | None = None,
        tgt_offsets: np.ndarray | None = None,
        n_threads: int = 1,
        use_c: bool = True,
    ) -> np.ndarray:
        """Evaluate :class:`ScalarZonalTable` via :math:`O(p^2)` sphere expansion."""
        c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
            _normalize_batched_inputs(
                sources, targets, centers, src_offsets, tgt_offsets
            )
        )
        q_arr = (
            None
            if charges is None
            else np.ascontiguousarray(charges, dtype=np.float64).ravel()
        )
        n_arr = (
            None
            if normals is None
            else np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
        )
        d_arr = (
            None
            if dipoles is None
            else np.ascontiguousarray(dipoles, dtype=np.float64).ravel()
        )
        out = np.zeros(t_arr.shape[0], dtype=np.float64)
        aot = _load_uts_aot_helpers() if use_c else None
        if aot is not None:
            aot["sb_auto_zonal_scalar_3d"](
                n_balls,
                table.order,
                table.n_panels,
                int(table.coeffs.shape[2]),
                int(table.coeffs.shape[3]),
                table.max_svd_rank,
                float(table.r_max),
                np.ascontiguousarray(table.panel_edges, dtype=np.float64),
                np.ascontiguousarray(table.svd_ranks, dtype=np.int32),
                np.ascontiguousarray(table.svd_u, dtype=np.float64),
                np.ascontiguousarray(table.svd_v, dtype=np.float64),
                np.ascontiguousarray(table.svd_dv, dtype=np.float64),
                c_arr,
                s_arr,
                q_arr,
                n_arr,
                d_arr,
                s_off,
                n_src_shared,
                t_arr,
                t_off,
                max(1, int(n_threads)),
                out,
            )
            return out

        return _numpy_auto_zonal_scalar(
            table, c_arr, s_arr, q_arr, n_arr, d_arr, s_off, t_arr, t_off
        )

    @staticmethod
    def evaluate_vector(
        table: VectorZonalTable,
        sources: np.ndarray,
        forces: np.ndarray,
        targets: np.ndarray,
        centers: np.ndarray,
        *,
        src_offsets: np.ndarray | None = None,
        tgt_offsets: np.ndarray | None = None,
        n_threads: int = 1,
        use_c: bool = True,
    ) -> np.ndarray:
        """Evaluate a precomputed :class:`VectorZonalTable` in pure :math:`O(p)`."""
        c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
            _normalize_batched_inputs(
                sources, targets, centers, src_offsets, tgt_offsets
            )
        )
        f_arr = np.ascontiguousarray(forces, dtype=np.float64).reshape(-1, 3)
        out = np.zeros((t_arr.shape[0], 3), dtype=np.float64)
        aot = _load_uts_aot_helpers() if use_c else None
        if aot is not None:
            aot["ts_auto_zonal_vector_3d"](
                n_balls,
                table.order,
                int(table.panel_edges.shape[0]),
                int(table.coeffs.shape[3]),
                int(table.coeffs.shape[4]),
                float(table.r_max),
                np.ascontiguousarray(table.panel_edges, dtype=np.float64),
                np.ascontiguousarray(table.coeffs, dtype=np.float64),
                c_arr,
                s_arr,
                f_arr,
                s_off,
                n_src_shared,
                t_arr,
                t_off,
                max(1, int(n_threads)),
                out,
            )
            return out

        return _numpy_auto_zonal_vector(
            table, c_arr, s_arr, f_arr, s_off, t_arr, t_off
        )


# ---------------------------------------------------------------------------
# 5. Internal Input Normalization, Gegenbauer Matrix & Pure-NumPy Fallback
# ---------------------------------------------------------------------------


def _normalize_batched_inputs(
    sources: np.ndarray,
    targets: np.ndarray,
    centers: np.ndarray,
    src_offsets: np.ndarray | None,
    tgt_offsets: np.ndarray | None,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, int, int
]:
    """Normalize single-ball or multi-ball inputs into CSR C-contiguous arrays."""
    s_arr = np.ascontiguousarray(sources, dtype=np.float64).reshape(-1, 3)
    c_raw = np.asarray(centers, dtype=np.float64)
    if c_raw.ndim == 1:
        c_arr = np.ascontiguousarray(c_raw.reshape(1, 3), dtype=np.float64)
    else:
        c_arr = np.ascontiguousarray(c_raw, dtype=np.float64).reshape(-1, 3)
    n_balls = int(c_arr.shape[0])

    t_raw = np.asarray(targets, dtype=np.float64)
    if t_raw.ndim == 1:
        t_arr = np.ascontiguousarray(t_raw.reshape(1, 3), dtype=np.float64)
    elif t_raw.ndim == 3:
        # (n_balls, M, 3)
        if t_raw.shape[0] != n_balls:
            raise ValueError(
                f"targets leading dim {t_raw.shape[0]} != n_balls {n_balls}"
            )
        m_per = int(t_raw.shape[1])
        t_arr = np.ascontiguousarray(t_raw.reshape(-1, 3), dtype=np.float64)
        if tgt_offsets is None:
            tgt_offsets = np.arange(0, (n_balls + 1) * m_per, m_per, dtype=np.int32)
    else:
        t_arr = np.ascontiguousarray(t_raw, dtype=np.float64).reshape(-1, 3)

    if tgt_offsets is None:
        if n_balls == 1:
            t_off = np.array([0, t_arr.shape[0]], dtype=np.int32)
        elif t_arr.shape[0] % n_balls == 0:
            step = t_arr.shape[0] // n_balls
            t_off = np.arange(0, t_arr.shape[0] + 1, step, dtype=np.int32)
        else:
            raise ValueError(
                "tgt_offsets is required when targets.shape[0] "
                "is not divisible by n_balls"
            )
    else:
        t_off = np.ascontiguousarray(tgt_offsets, dtype=np.int32).ravel()

    s_off = (
        None
        if src_offsets is None
        else np.ascontiguousarray(src_offsets, dtype=np.int32).ravel()
    )
    return c_arr, s_arr, t_arr, s_off, t_off, n_balls, int(s_arr.shape[0])


def _gegenbauer_to_legendre_matrix(order: int, lam: float) -> np.ndarray:
    """Compute exact connection matrix ``Gamma[l, k]`` for Gegenbauer to Legendre."""
    p = int(order)
    t_gl, w_gl = leggauss(p + 2)
    v_leg = legvander(t_gl, p)
    c_mat = np.zeros((p + 2, p + 1), dtype=np.float64)
    c_mat[:, 0] = 1.0
    if p >= 1:
        c_mat[:, 1] = 2.0 * lam * t_gl
    for ell in range(2, p + 1):
        c_mat[:, ell] = (
            2.0 * (ell + lam - 1.0) * t_gl * c_mat[:, ell - 1]
            - (ell + 2.0 * lam - 2.0) * c_mat[:, ell - 2]
        ) / float(ell)
    scales = 0.5 * (2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    gam = ((w_gl[:, None] * c_mat).T @ v_leg) * scales[None, :]
    gam[np.abs(gam) < 1e-14 * (float(np.max(np.abs(gam))) + 1.0)] = 0.0
    return np.ascontiguousarray(gam, dtype=np.float64)


def _auto_build_table_for_data(
    spec: UniversalPDESpec,
    order: int,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    t_arr: np.ndarray,
    s_off: np.ndarray | None,
    t_off: np.ndarray,
) -> ScalarZonalTable:
    """Build a :class:`ScalarZonalTable` enclosing the given ball geometry."""
    r_max = 0.0
    r_min_src = float("inf")
    r_max_src = 0.0
    for b in range(c_arr.shape[0]):
        c = c_arr[b]
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        if t1 > t0:
            rm = float(np.max(np.linalg.norm(t_arr[t0:t1] - c, axis=1)))
            r_max = max(r_max, rm)
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        if s1 > s0:
            rs = np.linalg.norm(s_arr[s0:s1] - c, axis=1)
            r_min_src = min(r_min_src, float(np.min(rs)))
            r_max_src = max(r_max_src, float(np.max(rs)))
    r_max = max(r_max * 1.01, 1e-3)
    r_min_src = max(r_min_src * 0.99, 1e-6)
    r_max_src = max(r_max_src * 1.01, r_min_src + 1e-3)
    return AutomaticZonalExtractor.build_scalar_table(
        spec.radial_kernel_scalar, order, r_max, r_min_src, r_max_src
    )


def _numpy_auto_zonal_scalar(
    table: ScalarZonalTable,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    q_arr: np.ndarray | None,
    n_arr: np.ndarray | None,
    d_arr: np.ndarray | None,
    s_off: np.ndarray | None,
    t_arr: np.ndarray,
    t_off: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy fallback for :meth:`AutomaticZonalExtractor.evaluate_scalar`."""
    has_dip = n_arr is not None and d_arr is not None
    p = table.order
    out = np.zeros(t_arr.shape[0], dtype=np.float64)
    n_r = int(table.coeffs.shape[2])
    n_src_cheb = int(table.coeffs.shape[3])

    for b in range(c_arr.shape[0]):
        c = c_arr[b]
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        vs = s_arr[s0:s1] - c[None, :]
        rs_src = np.linalg.norm(vs, axis=1)
        v_hat = vs / rs_src[:, None]
        k_idx = np.clip(
            np.searchsorted(table.panel_edges[:, 1], rs_src, side="right"),
            0,
            table.n_panels - 1,
        )
        ra = table.panel_edges[k_idx, 0]
        rb = table.panel_edges[k_idx, 1]
        x_src = (2.0 * rs_src - (ra + rb)) / (rb - ra)
        tr_src = _eval_cheb_vander(x_src, n_src_cheb)

        for it in range(t0, t1):
            u = t_arr[it] - c
            r = float(np.linalg.norm(u))
            u_hat = u / r if r > 1e-15 else np.zeros(3)
            xr = np.array([2.0 * r / table.r_max - 1.0])
            tr_t = _eval_cheb_vander(xr, n_r)[0]
            a_tab = np.einsum("klab,a->klb", table.coeffs, tr_t)
            da_tab = (
                np.einsum("klab,a->klb", table.dcoeffs_dr, tr_t) if has_dip else None
            )

            t_cos = v_hat @ u_hat
            p_mat = legvander(t_cos, p)
            gl = np.einsum("jlb,jb->jl", a_tab[k_idx], tr_src)
            val = np.zeros(rs_src.shape[0], dtype=np.float64)
            if q_arr is not None:
                val += q_arr[s0:s1] * np.sum(gl * p_mat, axis=1)
            if has_dip:
                assert n_arr is not None and d_arr is not None and da_tab is not None
                ns = n_arr[s0:s1]
                nv = np.sum(ns * v_hat, axis=1)
                nu_perp = (ns @ u_hat - t_cos * nv) / rs_src
                pp = np.zeros_like(p_mat)
                if p >= 1:
                    pp[:, 1] = 1.0
                for ell in range(2, p + 1):
                    pp[:, ell] = t_cos * pp[:, ell - 1] + ell * p_mat[:, ell - 1]
                dgl = np.einsum("jlb,jb->jl", da_tab[k_idx], tr_src)
                dip_k = np.sum(
                    dgl * nv[:, None] * p_mat + gl * nu_perp[:, None] * pp, axis=1
                )
                val += d_arr[s0:s1] * dip_k
            out[it] = float(np.sum(val))
    return out


def _numpy_auto_zonal_vector(
    table: VectorZonalTable,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    f_arr: np.ndarray,
    s_off: np.ndarray | None,
    t_arr: np.ndarray,
    t_off: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy fallback for :meth:`AutomaticZonalExtractor.evaluate_vector`."""
    p = table.order
    out = np.zeros((t_arr.shape[0], 3), dtype=np.float64)
    n_r = int(table.coeffs.shape[3])
    n_src_cheb = int(table.coeffs.shape[4])
    n_panels = int(table.panel_edges.shape[0])

    for b in range(c_arr.shape[0]):
        c = c_arr[b]
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        vs = s_arr[s0:s1] - c[None, :]
        fs = f_arr[s0:s1]
        rs_src = np.linalg.norm(vs, axis=1)
        v_hat = vs / rs_src[:, None]
        k_idx = np.clip(
            np.searchsorted(table.panel_edges[:, 1], rs_src, side="right"),
            0,
            n_panels - 1,
        )
        ra = table.panel_edges[k_idx, 0]
        rb = table.panel_edges[k_idx, 1]
        tr_src = _eval_cheb_vander(
            (2.0 * rs_src - (ra + rb)) / (rb - ra), n_src_cheb
        )

        for it in range(t0, t1):
            u = t_arr[it] - c
            r = float(np.linalg.norm(u))
            u_hat = u / r if r > 1e-15 else np.zeros(3)
            tr_t = _eval_cheb_vander(np.array([2.0 * r / table.r_max - 1.0]), n_r)[0]
            a_tab = np.einsum("vklab,a->vklb", table.coeffs, tr_t)
            t_cos = v_hat @ u_hat
            p_mat = legvander(t_cos, p)
            al = np.einsum(
                "vjlb,jb,jl->vj", a_tab[:, k_idx], tr_src, p_mat
            )  # (5, Ns)
            uf = fs @ u_hat
            vf = np.sum(fs * v_hat, axis=1)
            cu = al[1] * uf + al[3] * vf
            cv = al[4] * uf + al[2] * vf
            vec = (
                al[0][:, None] * fs
                + cu[:, None] * u_hat[None, :]
                + cv[:, None] * v_hat
            )
            out[it] = np.sum(vec, axis=0)
    return out


def _numpy_ts_fallback(
    spec: UniversalPDESpec,
    order: int,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    q_arr: np.ndarray | None,
    n_arr: np.ndarray | None,
    d_arr: np.ndarray | None,
    s_off: np.ndarray | None,
    t_arr: np.ndarray,
    t_off: np.ndarray,
    zonal_table: ScalarZonalTable | None,
) -> np.ndarray:
    """Pure-NumPy fallback implementing all 9 PDE O(p) target-specific evaluators."""
    if spec.kind == "windowed_rke_erf":
        tbl = (
            zonal_table
            if zonal_table is not None
            else _auto_build_table_for_data(
                spec, order, c_arr, s_arr, t_arr, s_off, t_off
            )
        )
        return _numpy_auto_zonal_scalar(
            tbl, c_arr, s_arr, q_arr, n_arr, d_arr, s_off, t_arr, t_off
        )

    has_dip = n_arr is not None and d_arr is not None
    out_dtype = np.complex128 if spec.is_complex else np.float64
    out_shape = (t_arr.shape[0], 3) if spec.is_vector else (t_arr.shape[0],)
    out = np.zeros(out_shape, dtype=out_dtype)

    use_aniso = spec.kind == "anisotropic_diffusion"
    m_mat = spec.whitening_matrix if use_aniso else None
    drift_vec = (
        np.asarray(spec.drift, dtype=np.float64)
        if spec.kind == "advection_diffusion"
        else None
    )

    for b in range(c_arr.shape[0]):
        c = c_arr[b]
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        vs = s_arr[s0:s1] - c[None, :]
        ns = n_arr[s0:s1] if n_arr is not None else None
        if use_aniso and m_mat is not None:
            vs = vs @ m_mat.T
            if ns is not None:
                ns = ns @ m_mat.T

        r2_src = np.sum(vs * vs, axis=1)
        r_src = np.sqrt(r2_src)
        inv_r_src = 1.0 / r_src
        inv_r2_src = 1.0 / r2_src
        v_hat = vs * inv_r_src[:, None]

        for it in range(t0, t1):
            u = t_arr[it] - c
            if use_aniso and m_mat is not None:
                u = m_mat @ u
            r2 = float(u @ u)
            r = math.sqrt(r2)
            u_hat = u / r if r > 1e-15 else np.zeros(3)
            t_cos = v_hat @ u_hat
            alpha = (vs @ u) * inv_r2_src
            rho2 = r2 * inv_r2_src

            if spec.kind in ("laplace", "anisotropic_diffusion"):
                pref = _INV_4PI / (spec.det_a_sqrt if use_aniso else 1.0)
                s_arr_l = np.zeros((order + 1, r_src.shape[0]))
                s_arr_l[0] = 1.0
                if order >= 1:
                    s_arr_l[1] = alpha
                for ell in range(2, order + 1):
                    s_arr_l[ell] = (
                        (2 * ell - 1) * alpha * s_arr_l[ell - 1]
                        - (ell - 1) * rho2 * s_arr_l[ell - 2]
                    ) / ell
                val = np.zeros(r_src.shape[0])
                if q_arr is not None:
                    val += q_arr[s0:s1] * inv_r_src * np.sum(s_arr_l, axis=0)
                if has_dip and ns is not None and d_arr is not None:
                    d_arr_l = np.zeros((order + 2, r_src.shape[0]))
                    d_arr_l[1] = 1.0
                    for ell in range(2, order + 2):
                        d_arr_l[ell] = (
                            alpha * d_arr_l[ell - 1] + ell * s_arr_l[ell - 1]
                        )
                    nu = ns @ u
                    nv = np.sum(ns * vs, axis=1)
                    val += (
                        d_arr[s0:s1]
                        * (inv_r_src * inv_r2_src)
                        * (
                            np.sum(d_arr_l[: order + 1], axis=0) * nu
                            - np.sum(d_arr_l[1 : order + 2], axis=0) * nv
                        )
                    )
                out[it] = pref * float(np.sum(val))

            elif spec.kind in ("yukawa", "advection_diffusion"):
                kap = (
                    float(np.linalg.norm(drift_vec))
                    if drift_vec is not None
                    else float(spec.kappa)
                )
                p_mat = legvander(t_cos, order)
                il_r = np.array(
                    [
                        float(special.spherical_in(ell, kap * r))
                        for ell in range(order + 1)
                    ]
                )
                kl_src = np.stack(
                    [
                        (2.0 / math.pi) * special.spherical_kn(ell, kap * r_src)
                        for ell in range(order + 2)
                    ],
                    axis=1,
                )
                w_l = (
                    (2.0 * np.arange(order + 1) + 1.0)[None, :]
                    * il_r[None, :]
                    * kl_src[:, : order + 1]
                )
                sum_m = np.sum(w_l * p_mat, axis=1)
                g_u = (
                    math.exp(float(drift_vec @ u)) if drift_vec is not None else 1.0
                )
                g_v = (
                    np.exp(-(vs @ drift_vec))
                    if drift_vec is not None
                    else np.ones_like(r_src)
                )
                val = np.zeros(r_src.shape[0])
                if q_arr is not None:
                    val += q_arr[s0:s1] * sum_m
                if has_dip and ns is not None and d_arr is not None:
                    pp = np.zeros_like(p_mat)
                    if order >= 1:
                        pp[:, 1] = 1.0
                    for ell in range(2, order + 1):
                        pp[:, ell] = t_cos * pp[:, ell - 1] + ell * p_mat[:, ell - 1]
                    nv = np.sum(ns * v_hat, axis=1)
                    nu_perp = (ns @ u_hat - t_cos * nv) * inv_r_src
                    ls = np.arange(order + 1, dtype=np.float64)[None, :]
                    dkl = (ls * inv_r_src[:, None]) * kl_src[
                        :, : order + 1
                    ] - kap * kl_src[:, 1 : order + 2]
                    sum_d = np.sum(
                        (2.0 * ls + 1.0)
                        * il_r[None, :]
                        * (
                            dkl * nv[:, None] * p_mat
                            + kl_src[:, : order + 1] * nu_perp[:, None] * pp
                        ),
                        axis=1,
                    )
                    bn = ns @ drift_vec if drift_vec is not None else 0.0
                    val += d_arr[s0:s1] * (sum_d - bn * sum_m)
                out[it] = (kap * _INV_4PI) * g_u * float(np.sum(g_v * val))

            elif spec.kind == "helmholtz":
                k_w = float(spec.wavenumber)
                p_mat = legvander(t_cos, order)
                jl_r = np.array(
                    [
                        float(special.spherical_jn(ell, k_w * r))
                        for ell in range(order + 1)
                    ]
                )
                hl_src = np.stack(
                    [
                        special.spherical_jn(ell, k_w * r_src)
                        + 1j * special.spherical_yn(ell, k_w * r_src)
                        for ell in range(order + 2)
                    ],
                    axis=1,
                )
                ls = np.arange(order + 1, dtype=np.float64)[None, :]
                sum_m = np.sum(
                    (2.0 * ls + 1.0)
                    * jl_r[None, :]
                    * hl_src[:, : order + 1]
                    * p_mat,
                    axis=1,
                )
                val_c = np.zeros(r_src.shape[0], dtype=np.complex128)
                if q_arr is not None:
                    val_c += q_arr[s0:s1] * sum_m
                if has_dip and ns is not None and d_arr is not None:
                    pp = np.zeros_like(p_mat)
                    if order >= 1:
                        pp[:, 1] = 1.0
                    for ell in range(2, order + 1):
                        pp[:, ell] = t_cos * pp[:, ell - 1] + ell * p_mat[:, ell - 1]
                    nv = np.sum(ns * v_hat, axis=1)
                    nu_perp = (ns @ u_hat - t_cos * nv) * inv_r_src
                    dhl = (ls * inv_r_src[:, None]) * hl_src[
                        :, : order + 1
                    ] - k_w * hl_src[:, 1 : order + 2]
                    sum_d = np.sum(
                        (2.0 * ls + 1.0)
                        * jl_r[None, :]
                        * (
                            dhl * nv[:, None] * p_mat
                            + hl_src[:, : order + 1] * nu_perp[:, None] * pp
                        ),
                        axis=1,
                    )
                    val_c += d_arr[s0:s1] * sum_d
                out[it] = (1j * k_w * _INV_4PI) * complex(np.sum(val_c))

            elif spec.kind == "biharmonic":
                s_l = np.zeros((order + 1, r_src.shape[0]))
                s_l[0] = 1.0
                if order >= 1:
                    s_l[1] = alpha
                for ell in range(2, order + 1):
                    s_l[ell] = (
                        (2 * ell - 1) * alpha * s_l[ell - 1]
                        - (ell - 1) * rho2 * s_l[ell - 2]
                    ) / ell
                ls = np.arange(order + 1, dtype=np.float64)[:, None]
                c_hi = rho2[None, :] / (2.0 * ls + 3.0)
                c_lo = 1.0 / (2.0 * ls - 1.0)
                val = np.zeros(r_src.shape[0])
                if q_arr is not None:
                    val += q_arr[s0:s1] * r_src * np.sum((c_hi - c_lo) * s_l, axis=0)
                if has_dip and ns is not None and d_arr is not None:
                    d_l = np.zeros((order + 2, r_src.shape[0]))
                    d_l[1] = 1.0
                    for ell in range(2, order + 2):
                        d_l[ell] = alpha * d_l[ell - 1] + ell * s_l[ell - 1]
                    nu = ns @ u
                    nv = np.sum(ns * vs, axis=1)
                    s_du = np.sum((c_hi - c_lo) * d_l[: order + 1], axis=0)
                    s_dv = np.sum(
                        c_hi * d_l[1 : order + 2]
                        - c_lo * (d_l[1 : order + 2] - 2.0 * s_l),
                        axis=0,
                    )
                    val += d_arr[s0:s1] * inv_r_src * (s_du * nu - s_dv * nv)
                out[it] = -_INV_8PI * float(np.sum(val))

            elif spec.kind == "modified_biharmonic":
                lap_spec = UniversalPDESpec(kind="laplace")
                yuk_spec = UniversalPDESpec(kind="yukawa", kappa=spec.kappa)
                v_lap = _numpy_ts_fallback(
                    lap_spec,
                    order,
                    c_arr[b : b + 1],
                    s_arr[s0:s1],
                    None if q_arr is None else q_arr[s0:s1],
                    None if n_arr is None else n_arr[s0:s1],
                    None if d_arr is None else d_arr[s0:s1],
                    None,
                    t_arr[it : it + 1],
                    np.array([0, 1], dtype=np.int32),
                    None,
                )[0]
                v_yuk = _numpy_ts_fallback(
                    yuk_spec,
                    order,
                    c_arr[b : b + 1],
                    s_arr[s0:s1],
                    None if q_arr is None else q_arr[s0:s1],
                    None if n_arr is None else n_arr[s0:s1],
                    None if d_arr is None else d_arr[s0:s1],
                    None,
                    t_arr[it : it + 1],
                    np.array([0, 1], dtype=np.int32),
                    None,
                )[0]
                out[it] = (v_lap - v_yuk) / (spec.kappa * spec.kappa)

            elif spec.kind in ("stokes", "navier_elasticity"):
                assert q_arr is not None
                fs = q_arr.reshape(-1, 3)[s0:s1]
                c1, c2 = spec.c1_c2
                s_l = np.zeros((order + 3, r_src.shape[0]))
                d_l = np.zeros((order + 3, r_src.shape[0]))
                e_l = np.zeros((order + 3, r_src.shape[0]))
                s_l[0] = 1.0
                s_l[1] = alpha
                for ell in range(2, order + 3):
                    s_l[ell] = (
                        (2 * ell - 1) * alpha * s_l[ell - 1]
                        - (ell - 1) * rho2 * s_l[ell - 2]
                    ) / ell
                d_l[1] = 1.0
                for ell in range(2, order + 3):
                    d_l[ell] = alpha * d_l[ell - 1] + ell * s_l[ell - 1]
                for ell in range(2, order + 3):
                    e_l[ell] = alpha * e_l[ell - 1] + (ell + 1) * d_l[ell - 1]

                a_i = np.zeros(r_src.shape[0])
                a_vv = np.zeros(r_src.shape[0])
                a_uv = np.zeros(r_src.shape[0])
                a_uu = np.zeros(r_src.shape[0])
                for ell in range(order + 1):
                    dm1 = d_l[ell - 1] if ell >= 1 else 0.0
                    em1 = e_l[ell - 1] if ell >= 1 else 0.0
                    em2 = e_l[ell - 2] if ell >= 2 else 0.0
                    coef = c2 / (2 * ell + 3)
                    a_i += (c1 + c2) * s_l[ell] - coef * (
                        2.0 * s_l[ell] - rho2 * dm1
                    )
                    a_vv -= coef * (rho2 * e_l[ell])
                    a_uv -= coef * (2.0 * d_l[ell] - rho2 * em1)
                    a_uu -= coef * (rho2 * em2 - 4.0 * dm1)
                for ell in range(2, order + 3):
                    coef = c2 / (2 * ell - 1)
                    a_i -= coef * d_l[ell - 1]
                    a_vv += coef * e_l[ell]
                    a_uv -= coef * e_l[ell - 1]
                    a_uu += coef * e_l[ell - 2]
                a_i *= inv_r_src
                inv_r3_src = inv_r_src * inv_r2_src
                a_vv *= inv_r3_src
                a_uv *= inv_r3_src
                a_uu *= inv_r3_src
                uf = fs @ u
                vf = np.sum(fs * vs, axis=1)
                cu = a_uu * uf + a_uv * vf
                cv = a_uv * uf + a_vv * vf
                out[it] = np.sum(
                    a_i[:, None] * fs + cu[:, None] * u[None, :] + cv[:, None] * vs,
                    axis=0,
                )

            elif spec.kind == "fractional_laplacian":
                lam = spec.fractional_lambda
                c_s = spec.fractional_prefactor
                s_l = np.zeros((order + 1, r_src.shape[0]))
                s_l[0] = 1.0
                if order >= 1:
                    s_l[1] = 2.0 * lam * alpha
                for ell in range(2, order + 1):
                    s_l[ell] = (
                        2.0 * (ell + lam - 1.0) * alpha * s_l[ell - 1]
                        - (ell + 2.0 * lam - 2.0) * rho2 * s_l[ell - 2]
                    ) / ell
                r_pow = np.power(r2_src, -lam)
                val = np.zeros(r_src.shape[0])
                if q_arr is not None:
                    val += q_arr[s0:s1] * r_pow * np.sum(s_l, axis=0)
                if has_dip and ns is not None and d_arr is not None:
                    d_l = np.zeros((order + 2, r_src.shape[0]))
                    d_l[1] = 2.0 * lam
                    for ell in range(2, order + 2):
                        d_l[ell] = (
                            alpha * d_l[ell - 1]
                            + (ell - 1 + 2.0 * lam) * s_l[ell - 1]
                        )
                    nu = ns @ u
                    nv = np.sum(ns * vs, axis=1)
                    val += (
                        d_arr[s0:s1]
                        * (r_pow * inv_r2_src)
                        * (
                            np.sum(d_l[: order + 1], axis=0) * nu
                            - np.sum(d_l[1 : order + 2], axis=0) * nv
                        )
                    )
                out[it] = c_s * float(np.sum(val))

    return out


# ---------------------------------------------------------------------------
# 6. Public Evaluators: O(p) Target-Specific, O(p^2) Shared-Ball, and Direct
# ---------------------------------------------------------------------------


def evaluate_target_specific(
    spec: UniversalPDESpec,
    sources: np.ndarray,
    strengths: np.ndarray | None,
    targets: np.ndarray,
    centers: np.ndarray,
    order: int,
    *,
    normals: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    src_offsets: np.ndarray | None = None,
    tgt_offsets: np.ndarray | None = None,
    n_threads: int = 1,
    use_c: bool = True,
    zonal_table: ScalarZonalTable | None = None,
) -> np.ndarray:
    """Evaluate the universal :math:`O(p)` target-specific local expansion.

    Parameters
    ----------
    spec:
        :class:`UniversalPDESpec` selecting one of the 9 PDE families.
    sources:
        Source coordinates of shape ``(N_s, 3)``.
    strengths:
        Monopole source charges of shape ``(N_s,)`` (complex allowed for
        Helmholtz) or force vectors ``(N_s, 3)`` for Stokes / Navier elasticity.
        May be ``None`` for pure double-layer scalar evaluation.
    targets:
        Target coordinates of shape ``(M, 3)``, ``(B, M, 3)``, or CSR flat
        ``(N_t, 3)`` paired with ``tgt_offsets``.
    centers:
        Ball center ``(3,)`` or centers ``(B, 3)``.
    order:
        Expansion order :math:`p \\ge 0`.
    normals:
        Optional source unit normals ``(N_s, 3)`` for normal-dipole evaluation.
    dipoles:
        Optional scalar dipole densities ``(N_s,)``.
    src_offsets:
        Optional CSR source offsets ``(B + 1,)`` (``None`` shares all sources).
    tgt_offsets:
        Optional CSR target offsets ``(B + 1,)``.
    n_threads:
        OpenMP thread count (default ``1``).
    use_c:
        Use compiled C99+OpenMP backend when available (default ``True``).
    zonal_table:
        Optional precomputed :class:`ScalarZonalTable` for ``windowed_rke_erf``.

    Returns
    -------
    np.ndarray
        Evaluated potential of shape ``(N_t,)`` (scalar) or ``(N_t, 3)`` (vector).
    """
    p = int(order)
    if p < 0 or p > 60:
        raise ValueError(f"order must lie in [0, 60], got {p}")
    c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
        _normalize_batched_inputs(
            sources, targets, centers, src_offsets, tgt_offsets
        )
    )
    nt = int(t_arr.shape[0])
    nt_threads = max(1, int(n_threads))

    if spec.kind == "windowed_rke_erf":
        tbl = (
            zonal_table
            if zonal_table is not None
            else _auto_build_table_for_data(
                spec, p, c_arr, s_arr, t_arr, s_off, t_off
            )
        )
        return AutomaticZonalExtractor.evaluate_scalar(
            tbl,
            s_arr,
            strengths,
            t_arr,
            c_arr,
            normals=normals,
            dipoles=dipoles,
            src_offsets=s_off,
            tgt_offsets=t_off,
            n_threads=nt_threads,
            use_c=use_c,
        )

    use_loopty = bool(use_c and native_c_available())
    aot = _load_uts_aot_helpers() if use_c else None
    is_poly_kind = spec.kind in (
        "laplace",
        "anisotropic_diffusion",
        "biharmonic",
        "stokes",
        "navier_elasticity",
        "fractional_laplacian",
    ) or (
        spec.kind == "advection_diffusion"
        and float(np.linalg.norm(np.asarray(spec.drift, dtype=np.float64))) <= 1e-15
    )

    if (is_poly_kind and not use_loopty) or (not is_poly_kind and aot is None):
        q_fb = (
            None
            if strengths is None
            else np.asarray(
                strengths, dtype=np.complex128 if spec.is_complex else np.float64
            )
        )
        n_fb = (
            None
            if normals is None
            else np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        )
        d_fb = (
            None
            if dipoles is None
            else np.asarray(
                dipoles, dtype=np.complex128 if spec.is_complex else np.float64
            ).ravel()
        )
        return _numpy_ts_fallback(
            spec, p, c_arr, s_arr, q_fb, n_fb, d_fb, s_off, t_arr, t_off, zonal_table
        )

    n_arr = (
        None
        if normals is None
        else np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
    )
    par = nt_threads > 1 and n_balls >= 2
    if par and is_poly_kind:
        _set_uts_omp_threads(nt_threads)

    if spec.is_vector:
        if strengths is None:
            raise ValueError(
                f"{spec.kind} requires force strengths of shape (N_s, 3)"
            )
        f_arr = np.ascontiguousarray(strengths, dtype=np.float64).reshape(-1, 3)
        if nt == 0 or s_arr.shape[0] == 0:
            return np.zeros((nt, 3), dtype=np.float64)
        c1, c2 = spec.c1_c2
        return _run_uts_poly_kernel(
            "ts_elasticity_3d",
            parallel=par,
            has_ord1=(p >= 1),
            n_balls=n_balls,
            n_src_shared=n_src_shared,
            s_off=s_off,
            t_off=t_off,
            n_rec=p + 1,
            centers=c_arr,
            sources=s_arr,
            targets=t_arr,
            forces=f_arr,
            scalars=(("c1", float(c1)), ("c2", float(c2)), ("ord_f", float(p))),
        )

    if spec.is_complex:
        assert aot is not None
        qr = (
            None
            if strengths is None
            else np.ascontiguousarray(np.real(strengths), dtype=np.float64).ravel()
        )
        qi = (
            None
            if strengths is None
            else np.ascontiguousarray(np.imag(strengths), dtype=np.float64).ravel()
        )
        dr = (
            None
            if dipoles is None
            else np.ascontiguousarray(np.real(dipoles), dtype=np.float64).ravel()
        )
        di = (
            None
            if dipoles is None
            else np.ascontiguousarray(np.imag(dipoles), dtype=np.float64).ravel()
        )
        out_re = np.zeros(nt, dtype=np.float64)
        out_im = np.zeros(nt, dtype=np.float64)
        aot["ts_helmholtz_3d"](
            n_balls,
            p,
            float(spec.wavenumber),
            c_arr,
            s_arr,
            qr,
            qi,
            n_arr,
            dr,
            di,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            nt_threads,
            out_re,
            out_im,
        )
        return out_re + 1j * out_im

    q_arr = (
        None
        if strengths is None
        else np.ascontiguousarray(strengths, dtype=np.float64).ravel()
    )
    d_arr = (
        None
        if dipoles is None
        else np.ascontiguousarray(dipoles, dtype=np.float64).ravel()
    )
    out = np.zeros(nt, dtype=np.float64)
    if nt == 0 or s_arr.shape[0] == 0:
        return out

    has_dip = n_arr is not None and d_arr is not None

    if spec.kind in ("laplace", "anisotropic_diffusion") or (
        spec.kind == "advection_diffusion"
        and float(np.linalg.norm(np.asarray(spec.drift, dtype=np.float64))) <= 1e-15
    ):
        if spec.kind == "anisotropic_diffusion":
            m_mat = spec.whitening_matrix
            c_use = np.ascontiguousarray(c_arr @ m_mat.T, dtype=np.float64)
            s_use = np.ascontiguousarray(s_arr @ m_mat.T, dtype=np.float64)
            t_use = np.ascontiguousarray(t_arr @ m_mat.T, dtype=np.float64)
            n_use = (
                None
                if n_arr is None
                else np.ascontiguousarray(n_arr @ m_mat.T, dtype=np.float64)
            )
            pref = _INV_4PI / spec.det_a_sqrt
        else:
            c_use, s_use, t_use, n_use = c_arr, s_arr, t_arr, n_arr
            pref = _INV_4PI
        q_use = (
            np.zeros(s_arr.shape[0], dtype=np.float64) if q_arr is None else q_arr
        )
        return _run_uts_poly_kernel(
            "ts_laplace_3d_full" if has_dip else "ts_laplace_3d_mono",
            parallel=par,
            has_ord1=(p >= 1),
            n_balls=n_balls,
            n_src_shared=n_src_shared,
            s_off=s_off,
            t_off=t_off,
            n_rec=max(0, p - 1),
            centers=c_use,
            sources=s_use,
            targets=t_use,
            charges=q_use,
            normals=n_use if has_dip else None,
            dipoles=d_arr if has_dip else None,
            scalars=(("prefactor", float(pref)),),
        )
    elif spec.kind == "yukawa":
        assert aot is not None
        aot["ts_yukawa_3d"](
            n_balls,
            p,
            float(spec.kappa),
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            None,
            nt_threads,
            out,
        )
    elif spec.kind == "advection_diffusion":
        assert aot is not None
        b_vec = np.ascontiguousarray(spec.drift, dtype=np.float64)
        b_norm = float(np.linalg.norm(b_vec))
        aot["ts_yukawa_3d"](
            n_balls,
            p,
            b_norm,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            b_vec,
            nt_threads,
            out,
        )
    elif spec.kind == "biharmonic":
        q_use = (
            np.zeros(s_arr.shape[0], dtype=np.float64) if q_arr is None else q_arr
        )
        return _run_uts_poly_kernel(
            "ts_biharmonic_3d_full" if has_dip else "ts_biharmonic_3d_mono",
            parallel=par,
            has_ord1=(p >= 1),
            n_balls=n_balls,
            n_src_shared=n_src_shared,
            s_off=s_off,
            t_off=t_off,
            n_rec=max(0, p - 1),
            centers=c_arr,
            sources=s_arr,
            targets=t_arr,
            charges=q_use,
            normals=n_arr if has_dip else None,
            dipoles=d_arr if has_dip else None,
        )
    elif spec.kind == "modified_biharmonic":
        assert aot is not None
        aot["ts_modified_biharmonic_3d"](
            n_balls,
            p,
            float(spec.kappa),
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            nt_threads,
            out,
        )
    elif spec.kind == "fractional_laplacian":
        q_use = (
            np.zeros(s_arr.shape[0], dtype=np.float64) if q_arr is None else q_arr
        )
        return _run_uts_poly_kernel(
            "ts_fractional_laplacian_3d_full"
            if has_dip
            else "ts_fractional_laplacian_3d_mono",
            parallel=par,
            has_ord1=(p >= 1),
            n_balls=n_balls,
            n_src_shared=n_src_shared,
            s_off=s_off,
            t_off=t_off,
            n_rec=max(0, p - 1),
            centers=c_arr,
            sources=s_arr,
            targets=t_arr,
            charges=q_use,
            normals=n_arr if has_dip else None,
            dipoles=d_arr if has_dip else None,
            scalars=(
                ("lam", float(spec.fractional_lambda)),
                ("c_s", float(spec.fractional_prefactor)),
            ),
        )
    return out


def evaluate_shared_ball(
    spec: UniversalPDESpec,
    sources: np.ndarray,
    strengths: np.ndarray | None,
    targets: np.ndarray,
    centers: np.ndarray,
    order: int,
    *,
    normals: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    src_offsets: np.ndarray | None = None,
    tgt_offsets: np.ndarray | None = None,
    n_threads: int = 1,
    use_c: bool = True,
    zonal_table: ScalarZonalTable | None = None,
) -> np.ndarray:
    """Evaluate the full :math:`O(p^2)` orthonormal sphere local expansion baseline.

    Algebraically identical (to floating-point roundoff, :math:`\\le 10^{-12}`)
    to :func:`evaluate_target_specific` across all 9 PDE families while forming
    explicit :math:`O((p+1)^2)` ball-centered spherical-harmonic local moments
    (P2L in :math:`O(N_s p^2)` followed by L2P in :math:`O(M p^2)`).
    """
    p = int(order)
    if p < 0 or p > 60:
        raise ValueError(f"order must lie in [0, 60], got {p}")
    c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
        _normalize_batched_inputs(
            sources, targets, centers, src_offsets, tgt_offsets
        )
    )
    nt = int(t_arr.shape[0])
    nt_threads = max(1, int(n_threads))

    if spec.kind == "windowed_rke_erf":
        tbl = (
            zonal_table
            if zonal_table is not None
            else _auto_build_table_for_data(
                spec, p, c_arr, s_arr, t_arr, s_off, t_off
            )
        )
        return AutomaticZonalExtractor.evaluate_scalar_shared_ball(
            tbl,
            s_arr,
            strengths,
            t_arr,
            c_arr,
            normals=normals,
            dipoles=dipoles,
            src_offsets=s_off,
            tgt_offsets=t_off,
            n_threads=nt_threads,
            use_c=use_c,
        )

    aot = _load_uts_aot_helpers() if use_c else None
    if aot is None:
        return evaluate_target_specific(
            spec,
            sources,
            strengths,
            targets,
            centers,
            p,
            normals=normals,
            dipoles=dipoles,
            src_offsets=src_offsets,
            tgt_offsets=tgt_offsets,
            n_threads=nt_threads,
            use_c=False,
            zonal_table=zonal_table,
        )

    n_arr = (
        None
        if normals is None
        else np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
    )

    if spec.is_vector:
        if strengths is None:
            raise ValueError(
                f"{spec.kind} requires force strengths of shape (N_s, 3)"
            )
        f_arr = np.ascontiguousarray(strengths, dtype=np.float64).reshape(-1, 3)
        out = np.zeros((nt, 3), dtype=np.float64)
        c1, c2 = spec.c1_c2
        aot["sb_elasticity_3d"](
            n_balls,
            p,
            float(c1),
            float(c2),
            c_arr,
            s_arr,
            f_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            nt_threads,
            out,
        )
        return out

    if spec.is_complex:
        qr = (
            None
            if strengths is None
            else np.ascontiguousarray(np.real(strengths), dtype=np.float64).ravel()
        )
        qi = (
            None
            if strengths is None
            else np.ascontiguousarray(np.imag(strengths), dtype=np.float64).ravel()
        )
        dr = (
            None
            if dipoles is None
            else np.ascontiguousarray(np.real(dipoles), dtype=np.float64).ravel()
        )
        di = (
            None
            if dipoles is None
            else np.ascontiguousarray(np.imag(dipoles), dtype=np.float64).ravel()
        )
        out_re = np.zeros(nt, dtype=np.float64)
        out_im = np.zeros(nt, dtype=np.float64)
        aot["sb_helmholtz_3d"](
            n_balls,
            p,
            float(spec.wavenumber),
            c_arr,
            s_arr,
            qr,
            qi,
            n_arr,
            dr,
            di,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            nt_threads,
            out_re,
            out_im,
        )
        return out_re + 1j * out_im

    q_arr = (
        None
        if strengths is None
        else np.ascontiguousarray(strengths, dtype=np.float64).ravel()
    )
    d_arr = (
        None
        if dipoles is None
        else np.ascontiguousarray(dipoles, dtype=np.float64).ravel()
    )
    out = np.zeros(nt, dtype=np.float64)

    if spec.kind == "laplace":
        aot["sb_laplace_3d"](
            n_balls,
            p,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            None,
            _INV_4PI,
            nt_threads,
            out,
        )
    elif spec.kind == "anisotropic_diffusion":
        m_mat = spec.whitening_matrix
        aot["sb_laplace_3d"](
            n_balls,
            p,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            m_mat,
            _INV_4PI / spec.det_a_sqrt,
            nt_threads,
            out,
        )
    elif spec.kind == "yukawa":
        aot["sb_yukawa_3d"](
            n_balls,
            p,
            float(spec.kappa),
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            None,
            nt_threads,
            out,
        )
    elif spec.kind == "advection_diffusion":
        b_vec = np.ascontiguousarray(spec.drift, dtype=np.float64)
        b_norm = float(np.linalg.norm(b_vec))
        if b_norm <= 1e-15:
            aot["sb_laplace_3d"](
                n_balls,
                p,
                c_arr,
                s_arr,
                q_arr,
                n_arr,
                d_arr,
                s_off,
                n_src_shared,
                t_arr,
                t_off,
                None,
                _INV_4PI,
                nt_threads,
                out,
            )
        else:
            aot["sb_yukawa_3d"](
                n_balls,
                p,
                b_norm,
                c_arr,
                s_arr,
                q_arr,
                n_arr,
                d_arr,
                s_off,
                n_src_shared,
                t_arr,
                t_off,
                b_vec,
                nt_threads,
                out,
            )
    elif spec.kind == "biharmonic":
        aot["sb_biharmonic_3d"](
            n_balls,
            p,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            nt_threads,
            out,
        )
    elif spec.kind == "modified_biharmonic":
        out_lap = np.zeros(nt, dtype=np.float64)
        out_yuk = np.zeros(nt, dtype=np.float64)
        aot["sb_laplace_3d"](
            n_balls,
            p,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            None,
            _INV_4PI,
            nt_threads,
            out_lap,
        )
        aot["sb_yukawa_3d"](
            n_balls,
            p,
            float(spec.kappa),
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            None,
            nt_threads,
            out_yuk,
        )
        out[:] = (out_lap - out_yuk) / (spec.kappa * spec.kappa)
    elif spec.kind == "fractional_laplacian":
        gam = _gegenbauer_to_legendre_matrix(p, spec.fractional_lambda)
        aot["sb_fractional_laplacian_3d"](
            n_balls,
            p,
            spec.fractional_lambda,
            spec.fractional_prefactor,
            gam,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            nt_threads,
            out,
        )
    return out


def evaluate_direct(
    spec: UniversalPDESpec,
    sources: np.ndarray,
    strengths: np.ndarray | None,
    targets: np.ndarray,
    *,
    normals: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    src_offsets: np.ndarray | None = None,
    tgt_offsets: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate exact direct :math:`O(N_s N_t)` Green's function reference."""
    s_arr = np.asarray(sources, dtype=np.float64).reshape(-1, 3)
    t_arr = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    nt = t_arr.shape[0]
    n_balls = 1 if tgt_offsets is None else (len(tgt_offsets) - 1)
    t_off = (
        np.array([0, nt], dtype=np.int32)
        if tgt_offsets is None
        else np.asarray(tgt_offsets, dtype=np.int32)
    )
    s_off = None if src_offsets is None else np.asarray(src_offsets, dtype=np.int32)
    has_dip = normals is not None and dipoles is not None
    n_arr = (
        None
        if normals is None
        else np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    )

    out_dtype = np.complex128 if spec.is_complex else np.float64
    out_shape = (nt, 3) if spec.is_vector else (nt,)
    out = np.zeros(out_shape, dtype=out_dtype)

    for b in range(n_balls):
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        if t1 <= t0 or s1 <= s0:
            continue
        disp = t_arr[t0:t1, None, :] - s_arr[None, s0:s1, :]  # (Mt, Ns, 3)
        if spec.is_vector:
            assert strengths is not None
            fs = np.asarray(strengths, dtype=np.float64).reshape(-1, 3)[s0:s1]
            k_mat = spec.tensor_kernel_eval(disp)  # (Mt, Ns, 3, 3)
            out[t0:t1] = np.einsum("ijab,jb->ia", k_mat, fs)
            continue

        q_b = (
            None
            if strengths is None
            else np.asarray(strengths, dtype=out_dtype).ravel()[s0:s1]
        )
        d_b = (
            None
            if dipoles is None
            else np.asarray(dipoles, dtype=out_dtype).ravel()[s0:s1]
        )
        n_b = None if n_arr is None else n_arr[s0:s1]

        if spec.kind == "anisotropic_diffusion":
            m_mat = spec.whitening_matrix
            disp_w = np.einsum("ab,ijb->ija", m_mat, disp)
            r = np.linalg.norm(disp_w, axis=-1)
            pref = _INV_4PI / spec.det_a_sqrt
            res = np.zeros(t1 - t0, dtype=np.float64)
            if q_b is not None:
                res += (pref / r) @ q_b
            if has_dip and n_b is not None and d_b is not None:
                nw = n_b @ m_mat.T
                nd = np.einsum("jb,ijb->ij", nw, disp_w)
                res += (pref * nd / (r**3)) @ d_b
            out[t0:t1] = res
            continue

        r = np.linalg.norm(disp, axis=-1)
        nd = (
            np.einsum("jb,ijb->ij", n_b, disp)
            if (has_dip and n_b is not None)
            else None
        )
        res = np.zeros(t1 - t0, dtype=out_dtype)

        if spec.kind == "laplace":
            if q_b is not None:
                res += (_INV_4PI / r) @ q_b
            if nd is not None and d_b is not None:
                res += (_INV_4PI * nd / (r**3)) @ d_b
        elif spec.kind == "yukawa":
            kap = float(spec.kappa)
            ek = np.exp(-kap * r)
            if q_b is not None:
                res += (_INV_4PI * ek / r) @ q_b
            if nd is not None and d_b is not None:
                res += (_INV_4PI * ek * (1.0 + kap * r) * nd / (r**3)) @ d_b
        elif spec.kind == "helmholtz":
            kw = float(spec.wavenumber)
            ek = np.exp(1j * kw * r)
            if q_b is not None:
                res += (_INV_4PI * ek / r) @ q_b
            if nd is not None and d_b is not None:
                res += (_INV_4PI * ek * (1.0 - 1j * kw * r) * nd / (r**3)) @ d_b
        elif spec.kind == "biharmonic":
            if q_b is not None:
                res += (-_INV_8PI * r) @ q_b
            if nd is not None and d_b is not None:
                res += (_INV_8PI * nd / r) @ d_b
        elif spec.kind == "modified_biharmonic":
            kap = float(spec.kappa)
            inv_k2 = 1.0 / (kap * kap)
            if q_b is not None:
                res += (-_INV_4PI * inv_k2 * np.expm1(-kap * r) / r) @ q_b
            if nd is not None and d_b is not None:
                ek = np.exp(-kap * r)
                k_dip = (
                    _INV_4PI * inv_k2 * (1.0 - ek * (1.0 + kap * r)) * nd / (r**3)
                )
                res += k_dip @ d_b
        elif spec.kind == "advection_diffusion":
            b_vec = np.asarray(spec.drift, dtype=np.float64)
            bnorm = float(np.linalg.norm(b_vec))
            bdotd = np.einsum("a,ija->ij", b_vec, disp)
            g_val = _INV_4PI * np.exp(bdotd - bnorm * r) / r
            if q_b is not None:
                res += g_val @ q_b
            if nd is not None and n_b is not None and d_b is not None:
                bn = n_b @ b_vec
                # n_y . grad_y (exp(b.(x-y) - |b|r)/(4pi r))
                k_dip = g_val * ((1.0 + bnorm * r) * nd / (r * r) - bn[None, :])
                res += k_dip @ d_b
        elif spec.kind == "fractional_laplacian":
            lam = spec.fractional_lambda
            c_s = spec.fractional_prefactor
            if q_b is not None:
                res += (c_s * np.power(r, -2.0 * lam)) @ q_b
            if nd is not None and d_b is not None:
                res += (2.0 * lam * c_s * np.power(r, -2.0 * lam - 2.0) * nd) @ d_b
        elif spec.kind == "windowed_rke_erf":
            sig = float(spec.sigma)
            if q_b is not None:
                res += spec.radial_kernel_scalar(r) @ q_b
            if nd is not None and d_b is not None:
                # d/dy_a (erf(r/sig)/(4pi r)) = -(x_a - y_a)/r * dG/dr
                u = r / sig
                gauss = (2.0 / (math.sqrt(math.pi) * sig)) * np.exp(-(u * u))
                dg_dr = _INV_4PI * (gauss * r - special.erf(u)) / (r * r)
                res += (-dg_dr * nd / r) @ d_b
        out[t0:t1] = res

    return out


# ---------------------------------------------------------------------------
# 7. Explicit Regime Selector & Non-Reducible Control Case
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrategyRecommendation:
    """Detailed complexity and regime recommendation for local expansion dispatch."""

    strategy: LocalExpansionStrategy
    crossover_targets: float
    est_ts_work: float
    est_sb_work: float
    pde_symmetry: PDESymmetryKind
    reason: str


def select_local_expansion_strategy(
    n_sources: int,
    n_targets_per_ball: int,
    order: int,
    pde_symmetry: PDESymmetryKind = "isotropic",
    *,
    mode_cost_ratio: float = 1.25,
) -> LocalExpansionStrategy:
    """Select between ``"target_specific"`` and ``"shared_ball"`` local strategies.

    Compares :math:`O(N_s M p)` target-specific work against
    :math:`O((N_s + M) p^2)` shared-ball work and continuous symmetry class.

    Parameters
    ----------
    n_sources:
        Number of near sources :math:`N_s` contributing to the local ball.
    n_targets_per_ball:
        Number of targets :math:`M` sharing the same local ball center.
    order:
        Expansion order :math:`p \\ge 0`.
    pde_symmetry:
        Symmetry class: ``"isotropic"``, ``"affine_isotropic"``,
        ``"gauge_isotropic"``, or ``"non_reducible"``.
    mode_cost_ratio:
        Ratio :math:`\\gamma = c_{\\text{SB}} / c_{\\text{TS}}` of per-mode
        shared-ball work to per-mode target-specific work (default ``1.25``).

    Returns
    -------
    str
        ``"target_specific"`` when 1D zonal collapse is valid and cheaper than
        shared-ball P2L+L2P, or ``"shared_ball"`` otherwise.
    """
    return analyze_local_expansion_strategy(
        n_sources,
        n_targets_per_ball,
        order,
        pde_symmetry,
        mode_cost_ratio=mode_cost_ratio,
    ).strategy


def analyze_local_expansion_strategy(
    n_sources: int,
    n_targets_per_ball: int,
    order: int,
    pde_symmetry: PDESymmetryKind = "isotropic",
    *,
    mode_cost_ratio: float = 1.25,
) -> StrategyRecommendation:
    """Return a full :class:`StrategyRecommendation` with crossover analysis."""
    ns = int(n_sources)
    mt = int(n_targets_per_ball)
    p = int(order)
    gamma = float(mode_cost_ratio)
    if ns < 0 or mt < 0 or p < 0:
        raise ValueError(
            "n_sources, n_targets_per_ball, and order must be >= 0, "
            f"got {(ns, mt, p)}"
        )
    if pde_symmetry not in (
        "isotropic",
        "affine_isotropic",
        "gauge_isotropic",
        "non_reducible",
    ):
        raise ValueError(f"Unknown pde_symmetry: {pde_symmetry!r}")

    p1 = float(p + 1)
    w_ts = float(ns * mt) * p1
    w_sb = gamma * float(ns + mt) * (p1 * p1)

    if pde_symmetry == "non_reducible":
        return StrategyRecommendation(
            strategy="shared_ball",
            crossover_targets=0.0,
            est_ts_work=float("inf"),
            est_sb_work=w_sb,
            pde_symmetry=pde_symmetry,
            reason=(
                "PDE lacks continuous SO(3) symmetry (even after affine/gauge "
                "reduction); 1D zonal collapse fails, routing to shared_ball."
            ),
        )

    if ns == 0 or mt == 0:
        return StrategyRecommendation(
            strategy="target_specific",
            crossover_targets=gamma * p1,
            est_ts_work=0.0,
            est_sb_work=w_sb,
            pde_symmetry=pde_symmetry,
            reason="Degenerate empty source or target set.",
        )

    # Exact crossover M* where N_s * M * (p+1) = gamma * (N_s + M) * (p+1)^2
    denom = float(ns) - gamma * p1
    m_star = float("inf") if denom <= 0.0 else (gamma * p1 * float(ns) / denom)
    if w_ts <= w_sb:
        return StrategyRecommendation(
            strategy="target_specific",
            crossover_targets=m_star,
            est_ts_work=w_ts,
            est_sb_work=w_sb,
            pde_symmetry=pde_symmetry,
            reason=(
                f"Target-specific O(N_s*M*p) work ({w_ts:.3e}) <= shared-ball "
                f"O((N_s+M)*p^2) work ({w_sb:.3e}); M={mt} <= M*={m_star:.2f}."
            ),
        )
    return StrategyRecommendation(
        strategy="shared_ball",
        crossover_targets=m_star,
        est_ts_work=w_ts,
        est_sb_work=w_sb,
        pde_symmetry=pde_symmetry,
        reason=(
            f"Shared-ball O((N_s+M)*p^2) work ({w_sb:.3e}) < target-specific "
            f"O(N_s*M*p) work ({w_ts:.3e}); M={mt} > M*={m_star:.2f}."
        ),
    )


def eval_nonreducible_cubic_kernel(
    disp: np.ndarray, *, beta: float = 0.5
) -> np.ndarray:
    """Evaluate the honest non-reducible cubic/orthotropic control kernel.

    .. math::

        G_{\\mathrm{cubic}}(\\mathbf{r}) =
        \\frac{1}{4\\pi \\sqrt{r^2 + \\beta \\frac{r_x^4 + r_y^4 + r_z^4}{r^2}}}.

    Because the quartic invariant :math:`r_x^4 + r_y^4 + r_z^4` has only
    discrete octahedral symmetry :math:`O_h` and cannot be whitened into an
    :math:`SO(3)`-invariant quadratic norm by any linear map
    :math:`M \\in GL(3)`, this kernel has **no** 1D zonal collapse and serves
    as a rigorous negative control proving that non-reducible kernels route
    automatically to ``"shared_ball"``.
    """
    d = np.asarray(disp, dtype=np.float64)
    dx = d[..., 0]
    dy = d[..., 1]
    dz = d[..., 2]
    r2 = dx * dx + dy * dy + dz * dz
    q4 = dx**4 + dy**4 + dz**4
    eff = np.sqrt(r2 + float(beta) * q4 / r2)
    return _INV_4PI / eff


def check_zonal_reducibility(
    kernel_3d_fn: Callable[[np.ndarray], np.ndarray],
    *,
    r_test: float = 0.35,
    r_src_test: float = 1.2,
    n_rotations: int = 8,
    tol: float = 1e-10,
    seed: int = 0,
) -> dict[str, Any]:
    """Probe whether an arbitrary 3D kernel is :math:`SO(3)`-invariant.

    Tests :math:`G(Q\\mathbf{u} - Q\\mathbf{v}) = G(\\mathbf{u} - \\mathbf{v})`
    across deterministic random rotations :math:`Q \\in SO(3)` and returns a
    dictionary with keys ``is_zonal_reducible``, ``max_rotational_rel_err``,
    and ``recommended_symmetry``.
    """
    rng = np.random.default_rng(int(seed))
    t_gl, _ = leggauss(16)
    s_gl = np.sqrt(1.0 - t_gl * t_gl)
    u0 = np.array([0.0, 0.0, float(r_test)], dtype=np.float64)
    v0 = np.stack(
        [float(r_src_test) * s_gl, np.zeros_like(t_gl), float(r_src_test) * t_gl],
        axis=1,
    )
    ref = np.asarray(kernel_3d_fn(u0[None, :] - v0))
    ref_norm = float(np.max(np.abs(ref))) + 1e-300

    max_rel = 0.0
    for _ in range(int(n_rotations)):
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_mat) < 0.0:
            q_mat[:, 0] *= -1.0
        u_rot = u0 @ q_mat.T
        v_rot = v0 @ q_mat.T
        val = np.asarray(kernel_3d_fn(u_rot[None, :] - v_rot))
        rel = float(np.max(np.abs(val - ref))) / ref_norm
        max_rel = max(max_rel, rel)

    reducible = max_rel <= float(tol)
    sym: PDESymmetryKind = "isotropic" if reducible else "non_reducible"
    return {
        "is_zonal_reducible": reducible,
        "max_rotational_rel_err": max_rel,
        "recommended_symmetry": sym,
    }


def evaluate_nonreducible_cubic_shared_ball(
    sources: np.ndarray,
    charges: np.ndarray,
    targets: np.ndarray,
    center: np.ndarray,
    radius: float,
    order: int,
    *,
    beta: float = 0.5,
) -> np.ndarray:
    """Evaluate the cubic kernel via 3D tensor-Legendre shared-ball projection.

    Demonstrates that while 1D zonal collapse fails with :math:`O(1)` error on
    :func:`eval_nonreducible_cubic_kernel`, a full 3D orthonormal Cartesian
    Legendre ball expansion converges exponentially in ``order``.
    """
    p = int(order)
    c = np.asarray(center, dtype=np.float64).reshape(3)
    s_arr = np.asarray(sources, dtype=np.float64).reshape(-1, 3)
    q_arr = np.asarray(charges, dtype=np.float64).ravel()
    t_arr = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    rad = float(radius)

    # 3D Gauss-Legendre tensor grid on [-rad, rad]^3 for exact orthonormal projection
    n1d = p + 1
    xi, wi = leggauss(n1d)
    v1d = legvander(xi, p)  # (n1d, n1d)
    scales = np.sqrt(0.5 * (2.0 * np.arange(n1d, dtype=np.float64) + 1.0))
    q_mat = v1d * scales[None, :]  # (n1d, n1d), Q^T diag(w) Q = I
    proj_1d = q_mat.T * wi[None, :]  # (n1d, n1d)

    gx, gy, gz = np.meshgrid(rad * xi, rad * xi, rad * xi, indexing="ij")
    grid_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1) + c[None, :]

    # Evaluate exact field on the 3D tensor grid (P2L)
    disp = grid_pts[:, None, :] - s_arr[None, :, :]
    vals_grid = (eval_nonreducible_cubic_kernel(disp, beta=beta) @ q_arr).reshape(
        n1d, n1d, n1d
    )
    # Project onto 3D orthonormal Legendre tensor coefficients
    coeffs = np.einsum("ai,bj,ck,ijk->abc", proj_1d, proj_1d, proj_1d, vals_grid)

    # Evaluate at arbitrary targets inside [-rad, rad]^3 (L2P)
    u = (t_arr - c[None, :]) / rad
    px = legvander(u[:, 0], p) * scales[None, :]
    py = legvander(u[:, 1], p) * scales[None, :]
    pz = legvander(u[:, 2], p) * scales[None, :]
    return np.einsum("ma,mb,mc,abc->m", px, py, pz, coeffs)


# ---------------------------------------------------------------------------
# 8. Off-Grid Curved Triaxial Ellipsoid Surface Helper
# ---------------------------------------------------------------------------


def sample_triaxial_ellipsoid_surface(
    n_theta: int = 32,
    n_phi: int = 64,
    axes: tuple[float, float, float] = (1.0, 0.8, 0.6),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a smooth closed 3D triaxial ellipsoid with spectral quadrature weights.

    Returns ``(points, weights, normals)`` of shapes ``(N, 3)``, ``(N,)``, and
    ``(N, 3)`` using Gauss--Legendre quadrature in :math:`\\cos\\theta` and
    periodic trapezoidal quadrature in :math:`\\phi`.
    """
    a, b, c = float(axes[0]), float(axes[1]), float(axes[2])
    mu_gl, w_mu = leggauss(int(n_theta))
    sin_th = np.sqrt(np.maximum(1.0 - mu_gl * mu_gl, 0.0))
    phi = np.linspace(0.0, 2.0 * math.pi, int(n_phi), endpoint=False)
    dphi = 2.0 * math.pi / float(n_phi)

    s_g, p_g = np.meshgrid(sin_th, phi, indexing="ij")
    c_g, _ = np.meshgrid(mu_gl, phi, indexing="ij")
    w_g, _ = np.meshgrid(w_mu, np.full_like(phi, dphi), indexing="ij")

    cos_p = np.cos(p_g)
    sin_p = np.sin(p_g)
    x = a * s_g * cos_p
    y = b * s_g * sin_p
    z = c * c_g

    # Surface area element dS = |r_theta x r_phi| dtheta dphi
    # With mu = cos(theta), dtheta = dmu / sin(theta), so |r_th x r_ph| / sin(theta)
    # is strictly smooth and pole-free:
    nx_raw = (b * c) * s_g * cos_p
    ny_raw = (a * c) * s_g * sin_p
    nz_raw = (a * b) * c_g
    jac = np.sqrt(nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw)

    pts = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    wts = (jac * w_g).ravel()
    nrm = np.stack(
        [(nx_raw / jac).ravel(), (ny_raw / jac).ravel(), (nz_raw / jac).ravel()],
        axis=1,
    )
    return (
        np.ascontiguousarray(pts, dtype=np.float64),
        np.ascontiguousarray(wts, dtype=np.float64),
        np.ascontiguousarray(nrm, dtype=np.float64),
    )


def evaluate_ellipsoid_offgrid_close(
    spec: UniversalPDESpec,
    order: int = 16,
    *,
    n_targets: int = 64,
    offset_dist: float = 0.02,
    center_shift: float = 0.08,
    well_sep_ratio: float = 4.2,
    n_theta: int = 28,
    n_phi: int = 56,
    axes: tuple[float, float, float] = (1.0, 0.8, 0.6),
    n_threads: int = 1,
    seed: int = 123,
) -> dict[str, Any]:
    """Benchmark close off-surface local-ball evaluation near a curved 3D ellipsoid.

    Places ``n_targets`` arbitrary off-grid exterior query targets at distance
    ``offset_dist`` from a curved triaxial ellipsoid surface.  For each target
    ``x_i``, places a local expansion ball center ``c_i`` shifted outward by
    ``center_shift`` along the surface normal and splits the curved surface
    quadrature nodes in the PDE's natural metric into:

    - a small local near cap (``||y - c_i||_M < well_sep_ratio * ||x_i - c_i||_M``)
      evaluated directly, and
    - the remaining well-separated curved surface (the vast majority of nodes,
      strictly satisfying ``r / R <= 1 / well_sep_ratio``) evaluated via:

      1. Compiled :math:`O(p)` universal target-specific local expansion,
      2. Compiled :math:`O(p^2)` full orthonormal sphere local expansion, and
      3. Exact direct summation.
    """
    import time

    pts, wts, nrms = sample_triaxial_ellipsoid_surface(n_theta, n_phi, axes=axes)
    sigma_scalar = (
        1.0
        + 0.4 * np.cos(2.0 * pts[:, 0] - 0.5 * pts[:, 1])
        + 0.3 * np.sin(1.7 * pts[:, 2] + 0.6 * pts[:, 0])
    )
    if spec.is_vector:
        strengths = np.stack(
            [
                wts * sigma_scalar,
                wts * (0.6 * np.sin(1.5 * pts[:, 1]) - 0.2 * pts[:, 2]),
                wts * (0.5 * np.cos(1.3 * pts[:, 0] + pts[:, 2])),
            ],
            axis=1,
        )
    elif spec.is_complex:
        strengths = wts * (sigma_scalar + 0.3j * np.sin(1.4 * pts[:, 0] - pts[:, 2]))
    else:
        strengths = wts * sigma_scalar

    rng = np.random.default_rng(int(seed))
    idx = rng.choice(pts.shape[0], size=int(n_targets), replace=False)
    x_surf = pts[idx]
    n_surf = nrms[idx]
    targets = x_surf + float(offset_dist) * n_surf
    centers = targets + float(center_shift) * n_surf

    # Build per-target CSR lists for well-separated curved-surface sources and
    # the local near cap (metric-aware for rotated anisotropic diffusion).
    use_aniso = spec.kind == "anisotropic_diffusion"
    m_mat = spec.whitening_matrix if use_aniso else None
    far_src_list: list[np.ndarray] = []
    far_str_list: list[np.ndarray] = []
    far_offsets = [0]

    out_dtype = np.complex128 if spec.is_complex else np.float64
    near_shape = (int(n_targets), 3) if spec.is_vector else (int(n_targets),)
    val_near = np.zeros(near_shape, dtype=out_dtype)
    n_near_counts: list[int] = []
    n_far_counts: list[int] = []

    for i in range(int(n_targets)):
        u_i = targets[i] - centers[i]
        vs_i = pts - centers[i][None, :]
        if use_aniso and m_mat is not None:
            r_i = float(np.linalg.norm(m_mat @ u_i))
            r_src_i = np.linalg.norm(vs_i @ m_mat.T, axis=1)
        else:
            r_i = float(np.linalg.norm(u_i))
            r_src_i = np.linalg.norm(vs_i, axis=1)
        far_mask = r_src_i >= float(well_sep_ratio) * r_i
        near_mask = ~far_mask
        n_far = int(np.sum(far_mask))
        n_near = int(np.sum(near_mask))
        n_far_counts.append(n_far)
        n_near_counts.append(n_near)
        far_src_list.append(pts[far_mask])
        far_str_list.append(strengths[far_mask])
        far_offsets.append(far_offsets[-1] + n_far)
        if n_near > 0:
            val_near[i] = evaluate_direct(
                spec, pts[near_mask], strengths[near_mask], targets[i : i + 1]
            )[0]

    far_sources = np.ascontiguousarray(np.vstack(far_src_list), dtype=np.float64)
    far_strengths = np.ascontiguousarray(
        np.vstack(far_str_list) if spec.is_vector else np.concatenate(far_str_list)
    )
    s_off = np.asarray(far_offsets, dtype=np.int32)
    t_off = np.arange(0, int(n_targets) + 1, dtype=np.int32)

    # Warm-up & timed local-expansion runs (pure local stage)
    val_far_ts = evaluate_target_specific(
        spec,
        far_sources,
        far_strengths,
        targets,
        centers,
        order,
        src_offsets=s_off,
        tgt_offsets=t_off,
        n_threads=n_threads,
    )
    t0 = time.perf_counter()
    val_far_ts = evaluate_target_specific(
        spec,
        far_sources,
        far_strengths,
        targets,
        centers,
        order,
        src_offsets=s_off,
        tgt_offsets=t_off,
        n_threads=n_threads,
    )
    t_ts_ms = (time.perf_counter() - t0) * 1e3

    val_far_sb = evaluate_shared_ball(
        spec,
        far_sources,
        far_strengths,
        targets,
        centers,
        order,
        src_offsets=s_off,
        tgt_offsets=t_off,
        n_threads=n_threads,
    )
    t0 = time.perf_counter()
    val_far_sb = evaluate_shared_ball(
        spec,
        far_sources,
        far_strengths,
        targets,
        centers,
        order,
        src_offsets=s_off,
        tgt_offsets=t_off,
        n_threads=n_threads,
    )
    t_sb_ms = (time.perf_counter() - t0) * 1e3

    val_total_ts = val_near + val_far_ts
    val_total_sb = val_near + val_far_sb
    val_ex = evaluate_direct(spec, pts, strengths, targets)

    ref_norm = float(np.linalg.norm(val_ex)) + 1e-300
    err_ts_vs_sb = float(np.linalg.norm(val_far_ts - val_far_sb)) / (
        float(np.linalg.norm(val_far_sb)) + 1e-300
    )
    err_ts_vs_ex = float(np.linalg.norm(val_total_ts - val_ex)) / ref_norm
    max_rel_ts_vs_ex = float(np.max(np.abs(val_total_ts - val_ex))) / (
        float(np.max(np.abs(val_ex))) + 1e-300
    )
    max_rel_sb_vs_ex = float(np.max(np.abs(val_total_sb - val_ex))) / (
        float(np.max(np.abs(val_ex))) + 1e-300
    )

    return {
        "pde": spec.kind,
        "order": int(order),
        "n_surface_sources": int(pts.shape[0]),
        "avg_n_far_local": float(np.mean(n_far_counts)),
        "avg_n_near_direct": float(np.mean(n_near_counts)),
        "far_fraction": float(np.mean(n_far_counts) / pts.shape[0]),
        "n_targets": int(n_targets),
        "offset_dist": float(offset_dist),
        "center_shift": float(center_shift),
        "well_sep_ratio": float(well_sep_ratio),
        "ts_time_ms": float(t_ts_ms),
        "sb_time_ms": float(t_sb_ms),
        "speedup_ts_vs_sb": float(t_sb_ms / max(t_ts_ms, 1e-12)),
        "rel_err_ts_vs_sb": float(err_ts_vs_sb),
        "rel_l2_err_ts_vs_exact": float(err_ts_vs_ex),
        "max_rel_err_ts_vs_exact": float(max_rel_ts_vs_ex),
        "max_rel_err_sb_vs_exact": float(max_rel_sb_vs_ex),
    }


__all__ = [
    "ALL_UNIVERSAL_PDE_KINDS",
    "DEFAULT_FRACTIONAL_S",
    "DEFAULT_HELMHOLTZ_WAVENUMBER",
    "DEFAULT_WINDOWED_RKE_SIGMA",
    "DEFAULT_YUKAWA_KAPPA",
    "AutomaticZonalExtractor",
    "LocalExpansionStrategy",
    "PDESymmetryKind",
    "ScalarZonalTable",
    "StrategyRecommendation",
    "UniversalPDEKind",
    "UniversalPDESpec",
    "VectorZonalTable",
    "analyze_local_expansion_strategy",
    "check_zonal_reducibility",
    "eval_nonreducible_cubic_kernel",
    "evaluate_direct",
    "evaluate_ellipsoid_offgrid_close",
    "evaluate_nonreducible_cubic_shared_ball",
    "evaluate_shared_ball",
    "evaluate_target_specific",
    "make_all_default_pde_specs",
    "make_universal_pde_spec",
    "sample_triaxial_ellipsoid_surface",
    "select_local_expansion_strategy",
    "universal_ts_c_available",
]
