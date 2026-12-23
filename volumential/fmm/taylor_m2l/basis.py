# SPDX-License-Identifier: MIT
"""Universal symbolic PDE-compressed Cartesian Taylor basis and tree operators.

Provides the kernel-independent mathematical core of Wave-11:

- **Canonical PDE-Compressed Cartesian Taylor Basis** (:class:`TaylorBasisSpec`):
  Compresses 3D Cartesian Taylor expansions of order :math:`p` by eliminating
  :math:`\\partial_z^{\\gamma}` via the exact constant-coefficient PDE recurrence:

  - 2nd-order PDEs (Laplace, Yukawa, Helmholtz): :math:`\\gamma \\in \\{0, 1\\}`,
    giving :math:`(p + 1)^2` modes.
  - 4th-order PDEs (Biharmonic, Stokeslet, Elasticity): :math:`\\gamma \\in
    \\{0, 1, 2, 3\\}`, giving :math:`(p + 1)^2 + (p - 1)^2` modes for
    :math:`p \\ge 4`.
  - Arbitrary symbolic :mod:`sumpy` kernels without a built-in PDE recurrence:
    full Cartesian Taylor with :math:`\\binom{p + 3}{3}` modes.

- **Equilibrated Exact Basis Scaling**: Normalizes each basis function by its
  :math:`L^2([-\\tfrac{1}{2}, \\tfrac{1}{2}]^3)` norm while preserving exact
  3D octant parity :math:`((-1)^\\alpha, (-1)^\\beta, (-1)^\\gamma) \\in \\{\\pm
  1\\}^3`.
- **Exact :math:`O(N^3)` Multivariate Taylor Derivative Recurrence**
  (:func:`eval_kernel_taylor_derivatives`): Evaluates exact scaled derivatives
  :math:`D^{\\boldsymbol{\\alpha}} G_b(\\mathbf{d}) / \\boldsymbol{\\alpha}!` for
  Laplace, Yukawa, Helmholtz, Biharmonic, Stokeslet, Elasticity, and arbitrary
  symbolic :mod:`sumpy` kernels.
- **8x-Reduced Octant Butterfly M2M/L2L** (:func:`build_taylor_octant_m2m`):
  Exact canonical ``(+, +, +)`` child-to-parent shift matrix with zero matrix
  inversion.
- **Exact Degree-Block Cartesian Axis Swaps** (:func:`build_taylor_axis_swaps`):
  Maps the canonical :math:`+z`-cone frame to :math:`\\pm y` and :math:`\\pm x`
  cones with zero Wigner :math:`d`-matrices or special functions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss


#: Default box half-extent scale (0.5).
DEFAULT_RHO: float = 0.5


@dataclass(frozen=True)
class ParsedTaylorKernel:
    """Normalized metadata describing a 3D kernel for Cartesian Taylor FMM.

    Encodes the original :mod:`sumpy` kernel object, canonical kernel family
    (``"laplace"``, ``"yukawa"``, ``"helmholtz"``, ``"biharmonic"``,
    ``"stokeslet"``, ``"elasticity"``, or ``"symbolic"``), annihilating PDE
    order (``2``, ``4``, or ``0``), complexity/homogeneity/isotropy flags,
    wavenumber or screening parameter, elasticity/Stokeslet material constants,
    tensor component indices, and immutable ``kernel_extra_kwargs``.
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

    def sigma_at_extent(self, box_extent: float) -> float:
        """Return dimensionless 2nd-order PDE shift :math:`\\sigma_b` at
        *box_extent*.
        """
        if self.kind == "yukawa":
            kb = self.param * float(box_extent)
            return kb * kb
        if self.kind == "helmholtz":
            kb = self.param * float(box_extent)
            return -(kb * kb)
        return 0.0

    def extent_scale(self, box_extent: float) -> float:
        """Return overall scale factor of :math:`G(b\\mathbf{r})` at *box_extent*."""
        if self.homogeneity_power == -1:
            return 1.0 / float(box_extent)
        if self.homogeneity_power == 1:
            return float(box_extent)
        if self.kind in ("yukawa", "helmholtz"):
            return 1.0 / float(box_extent)
        return 1.0

    def param_at_extent(self, box_extent: float) -> float:
        """Return dimensionless wavenumber :math:`\\kappa b` or :math:`k b`."""
        return self.param * float(box_extent)


def parse_taylor_kernel(
    kernel: Any = None,
    *,
    kernel_type: str | None = None,
    kappa: float = 0.0,
    helmholtz_k: float = 0.0,
    kernel_extra_kwargs: dict[str, Any] | None = None,
) -> ParsedTaylorKernel:
    """Resolve a :mod:`sumpy` kernel or string specification into
    :class:`ParsedTaylorKernel`.
    """
    import sumpy.kernel as sk

    kkw = dict(kernel_extra_kwargs or {})
    if kernel is None:
        kt = (kernel_type or "laplace").strip().lower()
        if kt == "laplace":
            kernel = sk.LaplaceKernel(3)
        elif kt == "yukawa":
            kap = float(kkw.get("lam", kappa))
            if kap <= 0.0:
                raise ValueError(
                    f"Yukawa kernel requires positive kappa/lam, got {kap!r}"
                )
            kernel = sk.YukawaKernel(3)
            kkw.setdefault("lam", kap)
        elif kt == "helmholtz":
            kv = float(kkw.get("k", helmholtz_k))
            if kv <= 0.0:
                raise ValueError(f"Helmholtz kernel requires positive k, got {kv!r}")
            kernel = sk.HelmholtzKernel(3)
            kkw.setdefault("k", kv)
        elif kt == "biharmonic":
            kernel = sk.BiharmonicKernel(3)
        elif kt.startswith("stokeslet"):
            ic, jc = 0, 0
            if "_" in kt:
                parts = kt.split("_", 1)[1]
                if len(parts) == 2 and parts.isdigit():
                    ic, jc = int(parts[0]), int(parts[1])
            kernel = sk.StokesletComponentKernel(3, ic, jc)
            kkw.setdefault("mu", 1.0)
        else:
            raise ValueError(f"unknown kernel_type={kernel_type!r}")

    if int(getattr(kernel, "dim", 3)) != 3:
        raise ValueError(
            f"TaylorM2L supports 3D kernels only, got "
            f"dim={getattr(kernel, 'dim', None)}"
        )

    knl_name = type(kernel).__name__.lower()
    base_knl = (
        kernel.get_base_kernel() if hasattr(kernel, "get_base_kernel") else kernel
    )
    has_deriv = base_knl != kernel

    if not has_deriv and "laplace" in knl_name:
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="laplace",
            pde_order=2,
            is_complex=False,
            is_homogeneous=True,
            homogeneity_power=-1,
            is_isotropic=True,
            param=0.0,
            mu=1.0,
            nu=0.0,
            tensor_comps=(),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
        )
    if not has_deriv and "yukawa" in knl_name:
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
        )
    if not has_deriv and "helmholtz" in knl_name:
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
        )
    if not has_deriv and "biharmonic" in knl_name:
        return ParsedTaylorKernel(
            kernel=kernel,
            kind="biharmonic",
            pde_order=4,
            is_complex=False,
            is_homogeneous=True,
            homogeneity_power=1,
            is_isotropic=True,
            param=0.0,
            mu=1.0,
            nu=0.0,
            tensor_comps=(),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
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
            is_homogeneous=True,
            homogeneity_power=-1,
            is_isotropic=False,
            param=0.0,
            mu=mu_val,
            nu=0.0,
            tensor_comps=(ic, jc),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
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
            is_homogeneous=True,
            homogeneity_power=-1,
            is_isotropic=False,
            param=0.0,
            mu=mu_val,
            nu=nu_val,
            tensor_comps=(ic, jc),
            kernel_extra_kwargs=tuple(sorted(kkw.items())),
        )

    is_cplx = bool(getattr(kernel, "is_complex_valued", False))
    return ParsedTaylorKernel(
        kernel=kernel,
        kind="symbolic",
        pde_order=0,
        is_complex=is_cplx,
        is_homogeneous=False,
        homogeneity_power=0,
        is_isotropic=False,
        param=0.0,
        mu=1.0,
        nu=0.0,
        tensor_comps=(),
        kernel_extra_kwargs=tuple(sorted(kkw.items())),
    )


@dataclass(frozen=True)
class TaylorBasisSpec:
    """Canonical PDE-compressed 3D Cartesian Taylor basis specification.

    For a box of side length :math:`b`, basis function
    :math:`\\tilde{B}_{\\mu}(\\mathbf{u})`
    on dimensionless coordinates :math:`\\mathbf{u} \\in [-\\tfrac{1}{2},
    \\tfrac{1}{2}]^3`
    is defined via the exact PDE projection :math:`P \\in
    \\mathbb{R}^{N_{\\text{full}} \\times N_{\\text{comp}}}`:

    .. math::

        \\tilde{B}_{\\mu}(\\mathbf{u}) = \\frac{1}{s_{\\mu}}
        \\sum_{\\boldsymbol{\\alpha} \\in \\mathcal{I}_{\\text{full}}}
        P_{\\boldsymbol{\\alpha}, \\mu}\\,
        \\frac{(\\mathbf{u}/\\rho)^{\\boldsymbol{\\alpha}}}{\\boldsymbol{\\alpha}!},

    where :math:`s_{\\mu} = \\|B_{\\mu}\\|_{L^2([-1/2, 1/2]^3)}` equilibrates every
    basis mode to unit :math:`L^2` norm while preserving exact 3D octant parity.
    """

    order: int
    pde_order: int
    sigma_b: float
    rho: float
    full_ids: tuple[tuple[int, int, int], ...]
    comp_ids: tuple[tuple[int, int, int], ...]
    full_idx: dict[tuple[int, int, int], int]
    comp_idx: dict[tuple[int, int, int], int]
    proj_mat: np.ndarray
    b_norms: np.ndarray
    parities: np.ndarray
    degrees: np.ndarray

    @property
    def n_full(self) -> int:
        """Number of uncompressed 3D Taylor monomials :math:`\\binom{p+3}{3}`."""
        return len(self.full_ids)

    @property
    def n_modes(self) -> int:
        """Number of PDE-compressed Taylor basis modes."""
        return len(self.comp_ids)


def _canonical_full_multi_indices(order: int) -> tuple[tuple[int, int, int], ...]:
    """Return 3D multi-indices ``(a, b, g)`` ordered by total degree ``n =
    0..order``.
    """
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
    order: int, pde_order: int, sigma_key: float, rho: float
) -> TaylorBasisSpec:
    """Build and cache a :class:`TaylorBasisSpec`."""
    p = int(order)
    full_ids = _canonical_full_multi_indices(p)
    if pde_order in (2, 4):
        comp_ids = tuple(mi for mi in full_ids if mi[2] < pde_order)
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

    # Exact L2([-1/2, 1/2]^3) norm of each compressed basis function via GL
    # quadrature
    q_norm = max(p + 1, 4)
    xi_1d, wi_1d = leggauss(q_norm)
    xi_u = 0.5 * xi_1d
    wi_u = 0.5 * wi_1d
    # Compute 1D Gram matrix G_1d[k, m] = int_{-1/2}^{1/2} ((u/rho)^k / k!)
    # ((u/rho)^m / m!) du
    u_sc = xi_u / rho
    inv_f = np.array(
        [1.0 / math.factorial(k) for k in range(p + 1)], dtype=np.float64
    )
    phi_1d = np.vstack([(u_sc**k) * inv_f[k] for k in range(p + 1)])  # (p+1, q_norm)
    g1d = (phi_1d * wi_u[None, :]) @ phi_1d.T  # (p+1, p+1)

    # Exact separable 3D Gram evaluation: ||B_mu||^2 = sum_{i,j} P_{i,mu} P_{j,mu}
    # G(a_i,a_j) G(b_i,b_j) G(g_i,g_j)
    fi = np.asarray(full_ids, dtype=np.int32)
    b_norms = np.empty(n_comp, dtype=np.float64)
    for mu in range(n_comp):
        col = proj[:, mu]
        nz = np.flatnonzero(col)
        c_nz = col[nz]
        a_nz, b_nz, g_nz = fi[nz, 0], fi[nz, 1], fi[nz, 2]
        gram_sub = (
            g1d[np.ix_(a_nz, a_nz)]
            * g1d[np.ix_(b_nz, b_nz)]
            * g1d[np.ix_(g_nz, g_nz)]
        )
        nrm2 = float(c_nz @ gram_sub @ c_nz)
        b_norms[mu] = math.sqrt(max(nrm2, 1e-300))

    ci = np.asarray(comp_ids, dtype=np.int32)
    parities = (
        (ci[:, 0] & 1) | ((ci[:, 1] & 1) << 1) | ((ci[:, 2] & 1) << 2)
    ).astype(np.int32)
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
    )


def build_taylor_basis(
    order: int,
    *,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    rho: float = DEFAULT_RHO,
) -> TaylorBasisSpec:
    """Return the cached canonical PDE-compressed :class:`TaylorBasisSpec`."""
    if int(order) < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    if int(pde_order) not in (0, 2, 4):
        raise ValueError(f"pde_order must be 0, 2, or 4, got {pde_order!r}")
    return _build_taylor_basis_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_b), float(rho)
    )


def eval_taylor_basis(
    basis: TaylorBasisSpec,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """Evaluate equilibrated PDE-compressed Taylor basis
    :math:`\\tilde{B}(\\mathbf{u})`.

    Parameters
    ----------
    basis:
        Canonical :class:`TaylorBasisSpec`.
    x, y, z:
        1D arrays of dimensionless coordinates in :math:`[-1/2, 1/2]` of length
        ``N``.

    Returns
    -------
    np.ndarray
        Array of shape ``(N, basis.n_modes)`` with entry ``(i, mu) = B_tilde_mu(x_i,
        y_i, z_i)``.
    """
    xa = np.asarray(x, dtype=np.float64).ravel() / basis.rho
    ya = np.asarray(y, dtype=np.float64).ravel() / basis.rho
    za = np.asarray(z, dtype=np.float64).ravel() / basis.rho
    p = basis.order
    inv_f = np.array(
        [1.0 / math.factorial(k) for k in range(p + 1)], dtype=np.float64
    )
    px = np.vstack([(xa**k) * inv_f[k] for k in range(p + 1)])
    py = np.vstack([(ya**k) * inv_f[k] for k in range(p + 1)])
    pz = np.vstack([(za**k) * inv_f[k] for k in range(p + 1)])
    fi = np.asarray(basis.full_ids, dtype=np.int32)
    psi = px[fi[:, 0]] * py[fi[:, 1]] * pz[fi[:, 2]]  # (n_full, N)
    raw = (basis.proj_mat.T @ psi).T  # (N, n_modes)
    return np.ascontiguousarray(raw / basis.b_norms[None, :])


def walsh_hadamard_8() -> np.ndarray:
    """Return the symmetric 8x8 3D Walsh--Hadamard octant sign matrix."""
    idx = np.arange(8, dtype=np.int32)
    bits = idx[:, None] & idx[None, :]
    pop = (bits & 1) + ((bits >> 1) & 1) + ((bits >> 2) & 1)
    return np.where((pop & 1) == 0, 1.0, -1.0).astype(np.float64)


@lru_cache(maxsize=256)
def _build_full_binomial_shift_cached(order: int, rho: float) -> np.ndarray:
    """Build exact full-Taylor child-to-parent shift ``S_full`` for octant
    ``(+,+,+)``.
    """
    p = int(order)
    full_ids = _canonical_full_multi_indices(p)
    # psi_alpha(0.5*u_c + 0.25) = prod_ax ((0.5*u_c_ax + 0.25)/rho)^a / a!
    #   = sum_{k <= a} (0.5^k / k!) (u_c/rho)^k * ((0.25/rho)^(a-k) / (a-k)!)
    #   = sum_{k <= a} [0.5^k * (0.25/rho)^(a-k) / (a-k)!] * psi_k(u_c)
    s_1d = np.zeros((p + 1, p + 1), dtype=np.float64)
    shift_sc = 0.25 / float(rho)
    for a in range(p + 1):
        for k in range(a + 1):
            s_1d[a, k] = (0.5**k) * (shift_sc ** (a - k)) / math.factorial(a - k)

    fi = np.asarray(full_ids, dtype=np.int32)
    # S_full[row_p, col_c] = s_1d[a_p, a_c] * s_1d[b_p, b_c] * s_1d[g_p, g_c]
    s_full = (
        s_1d[fi[:, 0][:, None], fi[:, 0][None, :]]
        * s_1d[fi[:, 1][:, None], fi[:, 1][None, :]]
        * s_1d[fi[:, 2][:, None], fi[:, 2][None, :]]
    )
    s_full = np.ascontiguousarray(s_full)
    s_full.setflags(write=False)
    return s_full


@lru_cache(maxsize=256)
def _build_taylor_octant_m2m_cached(
    order: int,
    pde_order: int,
    sigma_child_key: float,
    rho: float,
) -> np.ndarray:
    """Cached canonical ``(+, +, +)`` octant M2M matrix ``T_m2m`` (``L2L =
    T_m2m.T``).
    """
    basis_c = _build_taylor_basis_cached(order, pde_order, sigma_child_key, rho)
    basis_p = _build_taylor_basis_cached(
        order, pde_order, 4.0 * sigma_child_key, rho
    )
    s_full = _build_full_binomial_shift_cached(order, rho)
    # Exact PDE-compressed shift: A_unscaled = P_p.T @ S_full @ R.T (zero inversion!)
    comp_rows = np.asarray(
        [basis_c.full_idx[mi] for mi in basis_c.comp_ids], dtype=np.int32
    )
    a_unscaled = basis_p.proj_mat.T @ s_full[:, comp_rows]  # (n_modes, n_modes)
    # Apply equilibration: B_tilde_p = diag(1/b_p) B_p = diag(1/b_p) A_unscaled
    # diag(b_c) B_tilde_c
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
) -> np.ndarray:
    """Return canonical ``(+, +, +)`` octant M2M matrix :math:`T_{\\text{M2M}}`.

    Satisfies :math:`\\tilde{\\mathbf{B}}^{(p)}(\\tfrac{1}{2}\\mathbf{u}_c +
    (\\tfrac{1}{4}, \\tfrac{1}{4}, \\tfrac{1}{4})) = T_{\\text{M2M}}
    \\tilde{\\mathbf{B}}^{(c)}(\\mathbf{u}_c)` to machine precision; the adjoint
    ``T_m2m.T`` is the exact canonical ``(+, +, +)`` octant L2L matrix.
    """
    return _build_taylor_octant_m2m_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_child), float(rho)
    ).copy()


@lru_cache(maxsize=256)
def _build_taylor_axis_swaps_cached(
    order: int, pde_order: int, sigma_key: float, rho: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached exact Cartesian axis-swap matrices ``(W_z2y, W_z2x, W_y2z, W_x2z)``."""
    basis = _build_taylor_basis_cached(order, pde_order, sigma_key, rho)
    full_idx = basis.full_idx
    comp_ids = basis.comp_ids
    # Cyclic permutations matching canonical_list2_cone_tables:
    #   z2y: (x', y', z') = (z, x, y) -> monomial (a, b, g) in (x',y',z') is (b, g,
    # a) in (x,y,z)
    #   z2x: (x', y', z') = (y, z, x) -> monomial (a, b, g) in (x',y',z') is (g, a,
    # b) in (x,y,z)
    # Wait: verify carefully!
    #   psi_(a,b,g)(z, x, y) = z^a x^b y^g / (a!b!g!) = psi_(b, g, a)(x, y, z)
    #   (Pi_z2y @ psi)(x,y,z) = psi(z, x, y), so row (a,b,g) of Pi_z2y picks column
    # (b, g, a) of psi!
    #   Therefore (Pi_z2y @ R.T)[(a,b,g), col_mu] = 1 iff (b, g, a) ==
    # comp_ids[col_mu]!
    #   Wait: in W_z2y = P.T @ Pi_z2y @ R.T:
    #   For each comp_idx col_mu = (ax, ay, az):
    #     row_src in Pi_z2y that hits (ax, ay, az) satisfies (b, g, a) = (ax, ay, az)
    #     ==> a = az, b = ax, g = ay!
    #   And for z2x: psi_(a,b,g)(y, z, x) = y^a z^b x^g / (a!b!g!) = psi_(g, a, b)(x,
    # y, z)
    #     ==> (g, a, b) = (ax, ay, az) ==> a = ay, b = az, g = ax!
    n_modes = basis.n_modes
    rows_z2y = np.asarray(
        [full_idx[(az, ax, ay)] for (ax, ay, az) in comp_ids], dtype=np.int32
    )
    rows_z2x = np.asarray(
        [full_idx[(ay, az, ax)] for (ax, ay, az) in comp_ids], dtype=np.int32
    )
    # P.T @ Pi_z2y @ R.T has column mu equal to P[rows_z2y[mu], :]^T!
    w_z2y_raw = basis.proj_mat[rows_z2y, :].T  # (n_modes, n_modes)
    w_z2x_raw = basis.proj_mat[rows_z2x, :].T  # (n_modes, n_modes)
    # Equilibrate: B_tilde(z, x, y) = diag(1/b) B(z, x, y) = diag(1/b) W_raw diag(b)
    # B_tilde(x, y, z)
    inv_b = 1.0 / basis.b_norms
    w_z2y = np.ascontiguousarray(
        (w_z2y_raw * inv_b[:, None]) * basis.b_norms[None, :]
    )
    w_z2x = np.ascontiguousarray(
        (w_z2x_raw * inv_b[:, None]) * basis.b_norms[None, :]
    )
    # Inverse swaps: y2z is z2x, x2z is z2y (since cyclic permutations of order 3
    # satisfy C^2 = C^-1!)
    w_y2z = w_z2x
    w_x2z = w_z2y

    # Note: for local-expansion pullback, L_xyz += W_z2y.T @ L_zxy!
    # Return (W_z2y, W_z2x, W_y2z, W_x2z) where:
    #   M_zxy = W_z2y @ M_xyz,   M_yzx = W_z2x @ M_xyz,
    #   L_xyz += W_z2y.T @ L_zxy, L_xyz += W_z2x.T @ L_yzx.
    # Also W_y2z @ W_z2y == I and W_x2z @ W_z2x == I!
    _ = n_modes
    for arr in (w_z2y, w_z2x):
        arr.setflags(write=False)
    return w_z2y, w_z2x, w_y2z, w_x2z


def build_taylor_axis_swaps(
    order: int,
    *,
    pde_order: int = 2,
    sigma_b: float = 0.0,
    rho: float = DEFAULT_RHO,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return exact Cartesian axis-swap matrices ``(W_z2y, W_z2x, W_y2z, W_x2z)``.

    Satisfies:

    - :math:`\\tilde{\\mathbf{B}}(z, x, y) = W_{z\\to y} \\tilde{\\mathbf{B}}(x, y,
      z)`
    - :math:`\\tilde{\\mathbf{B}}(y, z, x) = W_{z\\to x} \\tilde{\\mathbf{B}}(x, y,
      z)`
    - :math:`W_{y\\to z} W_{z\\to y} = I` and :math:`W_{x\\to z} W_{z\\to x} = I`.

    For homogeneous PDEs (Laplace, Biharmonic, Stokes, Elasticity), these maps
    are strictly degree-block-diagonal with zero special functions.
    """
    w1, w2, w3, w4 = _build_taylor_axis_swaps_cached(
        int(order), int(pde_order), _quantize_sigma(sigma_b), float(rho)
    )
    return w1.copy(), w2.copy(), w3.copy(), w4.copy()


def pack_sparse_block_matrix(
    mat: np.ndarray, *, tol: float = 1e-14
) -> tuple[np.ndarray, np.ndarray]:
    """Pack a structurally sparse ``(n_out, n_in)`` matrix into ``(k_max, n_out)``
    value/col arrays.
    """
    n_out, n_in = mat.shape
    if n_out == 0 or n_in == 0:
        return (
            np.zeros((1, max(n_out, 1)), dtype=mat.dtype),
            np.zeros((1, max(n_out, 1)), dtype=np.int32),
        )
    row_max = np.max(np.abs(mat), axis=1, keepdims=True)
    nz_mask = np.abs(mat) > (tol * np.maximum(row_max, 1e-300))
    row_counts = np.sum(nz_mask, axis=1)
    k_max = max(int(np.max(row_counts)), 1)
    vals = np.zeros((k_max, n_out), dtype=mat.dtype)
    cols = np.zeros((k_max, n_out), dtype=np.int32)
    for r in range(n_out):
        c_idx = np.flatnonzero(nz_mask[r])
        if c_idx.size > 0:
            vals[: c_idx.size, r] = mat[r, c_idx]
            cols[: c_idx.size, r] = c_idx.astype(np.int32)
    return np.ascontiguousarray(vals), np.ascontiguousarray(cols)


def _taylor_power_r_batch(
    d_arr: np.ndarray, max_deg: int, power_s: float, scale: float
) -> np.ndarray:
    """Compute exact 3D Taylor coefficients ``D^(a,b,g) (scale * r^s) / (a!b!g!)`` in
    :math:`O(N^3)`.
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
    """Compute Taylor coefficients of :math:`\\partial_{ax1}\\partial_{ax2} F` from
    *f_arr*.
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


def eval_kernel_taylor_derivatives(
    parsed: ParsedTaylorKernel,
    d_arr: np.ndarray,
    max_deg: int,
    *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Evaluate scaled Taylor derivatives ``D^(a,b,g) G_b(d) / (a!b!g!)`` for ``a+b+g
    <= max_deg``.

    Returns an array of shape ``(max_deg+1, max_deg+1, max_deg+1, M)`` evaluated
    at dimensionless displacements ``d_arr`` of shape ``(M, 3)`` for a box of
    extent ``box_extent``.
    """
    d_f64 = np.ascontiguousarray(d_arr, dtype=np.float64)
    b_ext = float(box_extent)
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
        # S_ij = (-1/(8*pi*mu*b)) * (2*delta_ij / r - d_i d_j r)
        # E_ij = (-1/(8*pi*mu*b)) * (2*delta_ij / r - (1/(2*(1-nu))) d_i d_j r)
        f_r = _taylor_power_r_batch(d_f64, max_deg + 2, 1.0, 1.0)
        d2_r = _deriv_shift_taylor(f_r, max_deg, ic, jc)
        coeff_d2 = 1.0 if kind == "stokeslet" else 1.0 / (2.0 * (1.0 - parsed.nu))
        out = -coeff_d2 * d2_r
        if ic == jc:
            f_invr = _taylor_power_r_batch(d_f64, max_deg, -1.0, 1.0)
            out = out + 2.0 * f_invr
        return out * (-1.0 / (8.0 * math.pi * parsed.mu * b_ext))

    # Generic symbolic sumpy kernel fallback via exact symbolic differentiation
    import sympy as sp

    import sumpy.symbolic as sym

    d_sym: Any = sym.make_sym_vector("d", 3)
    expr: Any = (
        parsed.kernel.get_expression(d_sym)
        * parsed.kernel.get_global_scaling_const()
    )
    expr = parsed.kernel.postprocess_at_target(expr, d_sym)
    subs: dict[Any, Any] = {}
    for k_name, k_val in parsed.kernel_extra_kwargs:
        subs[sym.Symbol(k_name)] = k_val
        subs[sym.Symbol(f"_spatial_constant_{k_name}")] = k_val
    if subs:
        expr = expr.subs(subs)
    # Substitute d -> b_ext * d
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


def eval_kernel_direct(
    parsed: ParsedTaylorKernel,
    diff: np.ndarray,
) -> np.ndarray:
    """Evaluate the physical 3D free-space kernel :math:`G(\\mathbf{r})` at
    displacements *diff* ``(..., 3)``.
    """
    x = diff[..., 0]
    y = diff[..., 1]
    z = diff[..., 2]
    r = np.sqrt(x * x + y * y + z * z)
    kind = parsed.kind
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
        # Navier-Cauchy Kelvinlet matching sumpy/volumential convention
        c1 = (3.0 - 4.0 * parsed.nu) if False else 1.0
        _ = c1
        coeff = 1.0 / (2.0 * (1.0 - parsed.nu))
        return (-1.0 / (8.0 * math.pi * parsed.mu)) * (
            (2.0 - coeff) * delta / r + coeff * (coords[ic] * coords[jc]) / (r**3)
        )
    import sympy as sp

    import sumpy.symbolic as sym

    d_sym: Any = sym.make_sym_vector("d", 3)
    expr: Any = (
        parsed.kernel.get_expression(d_sym)
        * parsed.kernel.get_global_scaling_const()
    )
    expr = parsed.kernel.postprocess_at_target(expr, d_sym)
    subs: dict[Any, Any] = {}
    for k_name, k_val in parsed.kernel_extra_kwargs:
        subs[sym.Symbol(k_name)] = k_val
        subs[sym.Symbol(f"_spatial_constant_{k_name}")] = k_val
    if subs:
        expr = expr.subs(subs)
    fn = sp.lambdify((d_sym[0], d_sym[1], d_sym[2]), expr, "numpy")
    return np.asarray(fn(x, y, z))


def build_taylor_m2l_matrices(
    parsed: ParsedTaylorKernel,
    basis: TaylorBasisSpec,
    d_arr: np.ndarray,
    *,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Build exact equilibrated PDE-compressed M2L matrices ``T_all (M, n_modes,
    n_modes)``.

    For each displacement ``d_arr[m]``, the matrix ``T_all[m]`` satisfies

    .. math::

        G(b(\\mathbf{d}_m + \\mathbf{v} - \\mathbf{u}))
        \\approx \\tilde{\\mathbf{B}}(\\mathbf{v})^T\\, T_{\\text{all}}[m]\\,
        \\tilde{\\mathbf{B}}(\\mathbf{u})

    to Taylor order :math:`p = \\text{basis.order}`.
    """
    p = basis.order
    f_arr = eval_kernel_taylor_derivatives(
        parsed, d_arr, 2 * p, box_extent=box_extent
    )
    ci = np.asarray(basis.comp_ids, dtype=np.int32)
    degs = basis.degrees
    facts = np.array([math.factorial(k) for k in range(2 * p + 1)], dtype=np.float64)

    ia = ci[:, 0][:, None] + ci[:, 0][None, :]
    ib = ci[:, 1][:, None] + ci[:, 1][None, :]
    ig = ci[:, 2][:, None] + ci[:, 2][None, :]
    mult = (
        ((-1.0) ** degs[None, :])
        * (basis.rho ** (degs[:, None] + degs[None, :]))
        * facts[ia]
        * facts[ib]
        * facts[ig]
        * basis.b_norms[:, None]
        * basis.b_norms[None, :]
    )
    t_all = np.transpose(f_arr[ia, ib, ig, :], (2, 0, 1)) * mult[None, :, :]
    return np.ascontiguousarray(t_all)


__all__ = [
    "DEFAULT_RHO",
    "ParsedTaylorKernel",
    "TaylorBasisSpec",
    "build_taylor_axis_swaps",
    "build_taylor_basis",
    "build_taylor_m2l_matrices",
    "build_taylor_octant_m2m",
    "eval_kernel_direct",
    "eval_kernel_taylor_derivatives",
    "eval_taylor_basis",
    "pack_sparse_block_matrix",
    "parse_taylor_kernel",
    "walsh_hadamard_8",
]
