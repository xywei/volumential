"""Parameter selection and level specifications for DMK kernel splitting.

Implements the multilevel Gaussian splitting schedule and Fourier plane-wave
trapezoidal quadrature sizing of Dual-Space Multilevel Kernel-Splitting
(DMK, Jiang & Greengard 2024):

- Level :math:`\\ell \\in \\{0, \\dots, L-1\\}` has box extent
  :math:`b_\\ell = L_{\\mathrm{root}} \\cdot 2^{-\\ell}`, coarse splitting
  width :math:`\\sigma_{\\mathrm{coarse}} = b_\\ell / \\beta`, and fine
  splitting width :math:`\\sigma_{\\mathrm{fine}} = \\sigma_{\\mathrm{coarse}} / 2`.
- Thus :math:`\\sigma_{\\mathrm{root}} = L_{\\mathrm{root}} / \\beta
  = 2^L \\sigma_{\\mathrm{leaf}}`, and the multilevel decomposition telescopes
  identically:

  .. math::

      G_{\\mathrm{root}}(\\sigma_{\\mathrm{root}})
      + \\sum_{\\ell=0}^{L-1} D_\\ell(\\sigma_\\ell, 2\\sigma_\\ell)
      + G_{\\mathrm{local}}(\\sigma_{\\mathrm{leaf}})
      = G.

- At difference level :math:`\\ell`, :math:`|D_\\ell(r)| < \\varepsilon` for
  all non-colleague distances :math:`r \\ge b_\\ell`, so a periodic Fourier box
  of period :math:`L_{\\mathrm{per}} = 3 b_\\ell`
  (:math:`h_{\\mathrm{pw}} = 2\\pi / (3 b_\\ell)`) eliminates aliasing on the
  entire colleague region :math:`[-2 b_\\ell, 2 b_\\ell]^d`.
- At the root level, the smooth even taper window makes
  :math:`\\hat{G}_{\\mathrm{root}}(\\mathbf{k})` entire at
  :math:`\\mathbf{k} = \\mathbf{0}` with super-exponential spectral decay and
  period :math:`L_{\\mathrm{per,root}} = L_{\\mathrm{root}} + r_{\\mathrm{support}}`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import erfcinv

from volumential.dmk.kernels import (
    DMKKernel,
    _root_window_params,
    _validate_dim,
    _validate_positive,
)


@dataclass(frozen=True)
class DMKLevelSpec:
    """Fourier plane-wave and Gaussian-scale specification for one DMK level.

    Holds the tree ``level`` index (``0 .. nlevels - 1`` for difference levels
    or ``-1`` for the root level), ``box_extent`` :math:`b_\\ell`, Gaussian
    splitting widths ``sigma_fine`` and ``sigma_coarse``, symmetric odd-length
    plane-wave grid size ``n_pw``, maximum frequency ``k_max``, uniform grid
    spacing ``h_pw``, 1D Fourier nodes ``k_1d``, and trapezoidal weights
    ``w_1d``.
    """

    level: int
    box_extent: float
    sigma_fine: float
    sigma_coarse: float
    n_pw: int
    k_max: float
    h_pw: float
    k_1d: np.ndarray
    w_1d: np.ndarray


@dataclass(frozen=True)
class DMKPlanSpec:
    """Complete multilevel DMK kernel-splitting plan across all tree levels.

    Stores spatial dimension ``dim``, ``root_extent``, number of difference
    levels ``nlevels``, accuracy tolerance ``eps``, leaf/root Gaussian widths
    ``sigma_leaf`` and ``sigma_root``, the smooth ``root_level`` specification,
    and the tuple of per-level ``diff_levels``.
    """

    dim: int
    root_extent: float
    nlevels: int
    eps: float
    sigma_leaf: float
    sigma_root: float
    root_level: DMKLevelSpec
    diff_levels: tuple[DMKLevelSpec, ...]


def _select_cutoff_betas(eps: float, derivative_order: int) -> tuple[float, float]:
    """Return ``(beta_spatial, beta_spectral)`` cutoffs achieving accuracy *eps*.

    For scalar kernels (``derivative_order == 0``), solves
    ``erfc(beta_x / sqrt(2)) = 0.5 * eps`` for the spatial cutoff and accounts
    for the ``2 / (3 * beta_k**2)`` decay prefactor of
    :math:`\\hat{D}_\\ell(k) / \\hat{D}_\\ell(0)` for the spectral cutoff.
    For derivative kernels (Stokes ``p = 2``, Maxwell ``p = 3``), includes the
    polynomial prefactor :math:`\\beta^p`.
    """
    if derivative_order <= 0:
        beta_x = math.sqrt(2.0) * float(erfcinv(0.2 * eps))
        beta_k = max(beta_x, 2.0)
        for _ in range(6):
            arg = (2.0 / (3.0 * beta_k * beta_k)) / (0.1 * eps)
            beta_k = math.sqrt(2.0 * math.log(max(arg, math.e)))
        return beta_x, beta_k

    poly_power = 2 if derivative_order == 1 else 3
    beta = math.sqrt(2.0 * math.log(10.0 / eps))
    for _ in range(5):
        beta = math.sqrt(
            2.0 * math.log(8.0 * (beta**poly_power) / eps)
        )
    return beta, beta


def _make_trapezoidal_grid(
    h_pw: float, k_target: float
) -> tuple[int, float, np.ndarray, np.ndarray]:
    """Construct a symmetric odd-length 1D trapezoidal Fourier grid."""
    m = max(1, math.ceil(k_target / h_pw))
    n_pw = 2 * m + 1
    k_1d = np.arange(-m, m + 1, dtype=np.float64) * h_pw
    w_1d = np.full(n_pw, h_pw, dtype=np.float64)
    k_max = float(m * h_pw)
    return n_pw, k_max, k_1d, w_1d


def select_dmk_parameters(
    dim: int,
    kernel: DMKKernel,
    root_extent: float,
    nlevels: int,
    eps: float = 1e-6,
) -> DMKPlanSpec:
    """Select DMK splitting scales and Fourier plane-wave grids for *kernel*.

    Parameters
    ----------
    dim:
        Spatial dimension (2 or 3). Must match ``kernel.dim``.
    kernel:
        A :class:`~volumential.dmk.kernels.DMKKernel` instance.
    root_extent:
        Side length :math:`L_{\\mathrm{root}} > 0` of the root bounding box.
    nlevels:
        Number of difference levels (``nlevels >= 0``).
    eps:
        Target splitting and plane-wave quadrature accuracy (``0 < eps < 1``).

    Returns
    -------
    DMKPlanSpec
        Complete multilevel splitting and plane-wave specification satisfying
        exact telescoping ``sigma_root == sigma_leaf * 2**nlevels``.
    """
    dim = _validate_dim(dim)
    if getattr(kernel, "dim", None) != dim:
        raise ValueError(
            f"kernel.dim ({getattr(kernel, 'dim', None)!r}) does not match "
            f"dim ({dim})"
        )
    root_ext = _validate_positive(root_extent, "root_extent")
    if not isinstance(nlevels, int) or isinstance(nlevels, bool) or nlevels < 0:
        raise ValueError(f"nlevels must be a non-negative int, got {nlevels!r}")
    eps_val = float(eps)
    if not math.isfinite(eps_val) or not (0.0 < eps_val < 1.0):
        raise ValueError(f"eps must satisfy 0 < eps < 1, got {eps!r}")

    deriv_order = int(getattr(kernel, "derivative_order", 0))
    k0 = float(getattr(kernel, "wavenumber", 0.0))
    beta_x, beta_k = _select_cutoff_betas(eps_val, deriv_order)

    sigma_root = root_ext / beta_x
    sigma_leaf = sigma_root / (2**nlevels)

    # Root level: smooth window on r <= r_trunc = sqrt(dim) * root_extent,
    # vanishing for r >= r_supp, so period root_extent + r_supp avoids aliasing.
    r_trunc = math.sqrt(dim) * root_ext
    _, _, r_supp = _root_window_params(dim, sigma_root, r_trunc)
    l_per_root = root_ext + r_supp
    h_root = (2.0 * math.pi) / l_per_root
    k_target_root = k0 + beta_k / sigma_root
    n_pw_r, k_max_r, k_1d_r, w_1d_r = _make_trapezoidal_grid(
        h_root, k_target_root
    )
    root_level = DMKLevelSpec(
        level=-1,
        box_extent=root_ext,
        sigma_fine=sigma_root,
        sigma_coarse=math.inf,
        n_pw=n_pw_r,
        k_max=k_max_r,
        h_pw=h_root,
        k_1d=k_1d_r,
        w_1d=w_1d_r,
    )

    # Difference levels 0 .. nlevels - 1.
    diff_list: list[DMKLevelSpec] = []
    for lev in range(nlevels):
        b_lev = root_ext * (0.5**lev)
        sigma_coarse = sigma_root * (0.5**lev)
        sigma_fine = 0.5 * sigma_coarse
        # Colleague displacements reach 2*b_lev and D_l(r) < eps for r >= b_lev,
        # so periodic box period 3*b_lev eliminates aliasing across colleagues.
        h_pw = (2.0 * math.pi) / (3.0 * b_lev)
        k_target = k0 + beta_k / sigma_fine
        n_pw, k_max, k_1d, w_1d = _make_trapezoidal_grid(h_pw, k_target)
        diff_list.append(
            DMKLevelSpec(
                level=lev,
                box_extent=b_lev,
                sigma_fine=sigma_fine,
                sigma_coarse=sigma_coarse,
                n_pw=n_pw,
                k_max=k_max,
                h_pw=h_pw,
                k_1d=k_1d,
                w_1d=w_1d,
            )
        )

    return DMKPlanSpec(
        dim=dim,
        root_extent=root_ext,
        nlevels=nlevels,
        eps=eps_val,
        sigma_leaf=sigma_leaf,
        sigma_root=sigma_root,
        root_level=root_level,
        diff_levels=tuple(diff_list),
    )
