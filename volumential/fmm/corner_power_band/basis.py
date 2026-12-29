# SPDX-License-Identifier: MIT
"""Universal Zhao-Serkh power-band tables and 1D corner density basis."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.corner_power_band._dd_linalg import (
    _dd_matmul,
    _eval_basis_dd,
    _eval_dyadic_fine_basis_dd,
    _gauss_legendre_rule,
    _invert_collocation_decimal,
    _legendre_interp_matrix,
)
from volumential.fmm.corner_power_band._tables_data import (
    _STANDARD_ZHAO_SERKH_TABLES,
)


# ---------------------------------------------------------------------------
# Universal Zhao-Serkh power-band tables and generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PowerBandTable:
    """Universal truncated-Laplace power exponents and collocation nodes.

    Parameters:
        gamma: Band ratio :math:`\\gamma = \\beta_{\\max} / \\beta_{\\min}`.
        tol: Truncation tolerance for the singular values of the truncated
            Laplace transform.
        powers: Normalized exponents :math:`p_i \\in [1, \\gamma]` (scale by
            :math:`\\beta_{\\min}` to obtain :math:`\\beta_i`).
        weights_w: Positive Laplace-domain nodes :math:`w_j` (map to spatial
            nodes via :math:`t_j = \\exp(-w_j / \\beta_{\\min})`).
        dirichlet_constant_node: Optional precomputed optimal extra node in
            :math:`(0, 1)` for the Dirichlet constant mode when
            :math:`\\beta_{\\min} = 1/2`.
    """

    gamma: float
    tol: float
    powers: tuple[float, ...]
    weights_w: tuple[float, ...]
    dirichlet_constant_node: float | None = None


def generate_power_band_table(
    gamma: float,
    tol: float,
    *,
    dps: int = 44,
) -> PowerBandTable:
    """Generate powers and nodes for ``[1, gamma]`` at tolerance ``tol``.

    Computes the singular functions of the truncated Laplace transform on
    :math:`[1, \\gamma]` following Zhao and Serkh (arXiv:2308.10439, practical
    version). Requires optional ``mpmath`` only when called directly for a
    non-tabulated ``(gamma, tol)`` pair.

    Parameters:
        gamma: Band ratio ``beta_max / beta_min`` (must be strictly ``> 1``).
        tol: Target singular-value tolerance (in ``(0, 1)``).
        dps: Working decimal precision for the eigenvalue and root solves.

    Returns:
        :class:`PowerBandTable` with ascending ``powers`` and ``weights_w``.
    """
    if gamma <= 1.0:
        raise ValueError(f"gamma must be > 1, got {gamma}")
    if not (0.0 < tol < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol}")
    try:
        import mpmath as mp
    except ImportError as exc:
        raise ImportError(
            "mpmath is required to generate custom non-tabulated power-band "
            "tables; use a standard (gamma, tol) pair or install mpmath."
        ) from exc

    with mp.workdps(dps):
        g_mp = mp.mpf(gamma)
        log_g = mp.log(g_mp)
        half_len = float(log_g) / 2.0
        rho = math.pi / (2.0 * half_len) + math.sqrt(
            1.0 + (math.pi / (2.0 * half_len)) ** 2
        )
        n_quad = int(1.2 * dps * math.log(10.0) / (2.0 * math.log(rho))) + 12

        x0 = leggauss(n_quad)[0]
        q_nodes: list[Any] = []
        q_weights: list[Any] = []
        eps_mp = mp.mpf(10) ** (-dps + 3)
        for z_init in x0:
            z = mp.mpf(float(z_init))
            for _ in range(8):
                p0, p1 = mp.mpf(1), z
                for j in range(2, n_quad + 1):
                    p0, p1 = p1, ((2 * j - 1) * z * p1 - (j - 1) * p0) / j
                dp = n_quad * (z * p1 - p0) / (z * z - 1)
                dz = p1 / dp
                z -= dz
                if abs(dz) < eps_mp:
                    break
            p0, p1 = mp.mpf(1), z
            for j in range(2, n_quad + 1):
                p0, p1 = p1, ((2 * j - 1) * z * p1 - (j - 1) * p0) / j
            dp = n_quad * (z * p1 - p0) / (z * z - 1)
            q_nodes.append(z)
            q_weights.append(2 / ((1 - z * z) * dp * dp))

        mu = [mp.exp(log_g * (1 + t) / 2) for t in q_nodes]
        sw = [
            mp.sqrt(log_g / 2 * w * m)
            for w, m in zip(q_weights, mu, strict=True)
        ]
        gram = mp.matrix(n_quad, n_quad)
        for i in range(n_quad):
            for j in range(i + 1):
                val = sw[i] * sw[j] / (mu[i] + mu[j])
                gram[i, j] = val
                gram[j, i] = val
        eigvals, eigvecs = mp.eigsy(gram)
        order = sorted(range(n_quad), key=lambda idx: -eigvals[idx])
        lam = [eigvals[idx] for idx in order]
        alpha = [mp.sqrt(ev) if ev > 0 else mp.mpf(0) for ev in lam]

        tol_mp = mp.mpf(tol)
        n_pow = next(
            (idx for idx, sval in enumerate(alpha) if sval <= tol_mp),
            None,
        )
        if n_pow is None or n_pow == 0:
            raise RuntimeError(
                f"Failed to locate truncation rank for gamma={gamma}, tol={tol}"
            )
        col_idx = order[n_pow]
        coef = [sw[k] * eigvecs[k, col_idx] for k in range(n_quad)]

        def _bisect_roots(
            fn: Callable[[Any], Any],
            grid: list[Any],
            count: int,
        ) -> list[Any]:
            brackets: list[int] = []
            vals: list[Any] = []
            for _ in range(4):
                vals = [fn(x) for x in grid]
                brackets = [
                    i
                    for i in range(len(grid) - 1)
                    if vals[i] * vals[i + 1] < 0
                ]
                if len(brackets) >= count:
                    break
                mids = [(a + b) / 2 for a, b in pairwise(grid)]
                grid = sorted(set(grid + mids))
            if len(brackets) != count:
                raise RuntimeError(
                    f"Expected {count} singular-function roots, "
                    f"found {len(brackets)}"
                )
            roots_out: list[Any] = []
            for idx in brackets:
                a_lo, b_hi, fa = grid[idx], grid[idx + 1], vals[idx]
                for _ in range(52):
                    mid = (a_lo + b_hi) / 2
                    fm = fn(mid)
                    if fa * fm <= 0:
                        b_hi = mid
                    else:
                        a_lo, fa = mid, fm
                roots_out.append((a_lo + b_hi) / 2)
            return roots_out

        m_ell = 1 - 1 / (g_mp * g_mp)
        kp = mp.ellipk(m_ell)

        def _dn_map(s: Any) -> Any:
            return g_mp * mp.ellipfun("dn", s, m=m_ell)

        def _u_fn(s: Any) -> Any:
            t_val = _dn_map(s)
            return (
                mp.fsum(
                    c / (t_val + m) for c, m in zip(coef, mu, strict=True)
                )
                / lam[n_pow]
            )

        s_grid = [
            kp * i / (12 * (n_pow + 1)) for i in range(12 * (n_pow + 1) + 1)
        ]
        s_roots = _bisect_roots(_u_fn, s_grid, n_pow)
        powers = tuple(sorted(float(_dn_map(s)) for s in s_roots))

        lo = mp.log(mp.mpf("1e-3") / g_mp / (n_pow + 1))
        hi = mp.log(4 * n_pow + 60)
        n_grid = 14 * (n_pow + 6)

        def _v_fn(y: Any) -> Any:
            w_val = mp.exp(y)
            return (
                mp.fsum(
                    c * mp.exp(-w_val * m)
                    for c, m in zip(coef, mu, strict=True)
                )
                / alpha[n_pow]
            )

        y_grid = [lo + (hi - lo) * i / n_grid for i in range(n_grid + 1)]
        y_roots = _bisect_roots(_v_fn, y_grid, n_pow)
        weights_w = tuple(sorted(float(mp.re(mp.exp(y))) for y in y_roots))

    return PowerBandTable(
        gamma=float(gamma),
        tol=float(tol),
        powers=powers,
        weights_w=weights_w,
        dirichlet_constant_node=None,
    )


def _canonical_tol_key(tol: float) -> str | None:
    """Map a numeric tolerance to its standard string key if exact."""
    for exp in (4, 6, 8, 10, 12, 13, 14, 15):
        target = 10.0 ** (-exp)
        if math.isclose(tol, target, rel_tol=1e-9, abs_tol=0.0):
            return f"1e-{exp}"
    return None


def get_power_band_table(
    gamma: float = 100.0,
    tol: float = 1e-15,
) -> PowerBandTable:
    """Return a universal Zhao-Serkh power-band table for ``(gamma, tol)``.

    Uses embedded precomputed tables for standard ratios
    ``gamma in {10, 20, 30, 50, 100}`` and standard tolerances
    ``1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 1e-13, 1e-14, 1e-15`` with zero
    external dependencies. Falls back to :func:`generate_power_band_table`
    for custom parameters.

    Parameters:
        gamma: Band ratio ``beta_max / beta_min`` (default ``100.0``,
            corresponding to :math:`[1/2, 50]`).
        tol: Truncation tolerance (default ``1e-15``).

    Returns:
        :class:`PowerBandTable` with powers, Laplace nodes, and optional
        precomputed Dirichlet constant node.
    """
    tol_key = _canonical_tol_key(tol)
    g_int = round(gamma)
    if (
        tol_key is not None
        and math.isclose(gamma, float(g_int), rel_tol=1e-12, abs_tol=0.0)
        and (g_int, tol_key) in _STANDARD_ZHAO_SERKH_TABLES
    ):
        powers, weights_w, const_node = _STANDARD_ZHAO_SERKH_TABLES[
            (g_int, tol_key)
        ]
        return PowerBandTable(
            gamma=float(g_int),
            tol=float(tol),
            powers=powers,
            weights_w=weights_w,
            dirichlet_constant_node=const_node,
        )
    return generate_power_band_table(gamma=gamma, tol=tol)


def select_dirichlet_constant_node(
    nodes: Sequence[float] | np.ndarray,
    powers: Sequence[float] | np.ndarray,
    *,
    prec: int = 65,
) -> float:
    """Select the extra interpolation node for the Dirichlet constant mode.

    Evaluates 36 geometrically spaced candidates in
    ``[max(1e-26, min(nodes)**1.6), 0.9]``, skips candidates within
    ``|log(c / t_j)| < 0.05`` of any existing node, and picks the candidate
    minimizing the spectral 2-norm of the augmented interpolation matrix at
    60 geometric test points in ``[1e-28, 1]`` using an exact rank-1 Schur
    complement update from the base power matrix.

    Parameters:
        nodes: Existing sorted power-band interpolation nodes ``t_j``.
        powers: Positive power exponents ``beta_i``.
        prec: Working decimal precision for the base collocation inverse.

    Returns:
        Selected constant-mode node in ``(0, 1)``.
    """
    xs = sorted(float(x) for x in nodes)
    test_pts = np.geomspace(1e-28, 1.0, 60)
    cand_raw = np.geomspace(max(1e-26, xs[0] ** 1.6), 0.9, 36)
    candidates = [
        float(c)
        for c in cand_raw
        if min(abs(math.log(float(c) / v)) for v in xs) >= 0.05
    ]
    if not candidates:
        raise RuntimeError(
            "No valid Dirichlet constant-node candidates passed separation."
        )

    inv_hi, inv_lo = _invert_collocation_decimal(
        xs,
        powers,
        include_constant=False,
        weight_exponent=0.0,
        power_shift=0.0,
        prec=prec,
    )
    ft_hi, ft_lo = _eval_basis_dd(
        test_pts, powers, include_constant=False, power_shift=0.0
    )
    fc_hi, fc_lo = _eval_basis_dd(
        np.asarray(candidates, dtype=float),
        powers,
        include_constant=False,
        power_shift=0.0,
    )
    et_hi, _ = _dd_matmul(ft_hi, ft_lo, inv_hi, inv_lo)
    ec_hi, _ = _dd_matmul(fc_hi, fc_lo, inv_hi, inv_lo)

    rem_test = 1.0 - np.sum(et_hi, axis=1)
    rem_cand = 1.0 - np.sum(ec_hi, axis=1)

    best_norm = math.inf
    best_node = candidates[0]
    for idx, cand in enumerate(candidates):
        denom = float(rem_cand[idx])
        if abs(denom) < 1e-30:
            continue
        phi_c = rem_test / denom
        e_aug = np.column_stack(
            [phi_c, et_hi - phi_c[:, None] * ec_hi[idx : idx + 1, :]]
        )
        norm_val = float(np.linalg.norm(e_aug, 2))
        if norm_val < best_norm:
            best_norm = norm_val
            best_node = cand
    return best_node


# ---------------------------------------------------------------------------
# Universal 1D power-band corner basis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PowerBandCornerBasis:
    """Universal 1D fixed-band-of-powers density basis on ``(0, 1]``.

    Stores the collocation nodes, exponents, precomputed fine dyadic
    interpolation matrix :math:`E_{\\text{fine}}`, compressed far-action
    matrix :math:`F`, and extended-precision collocation inverse for
    evaluating :math:`E(t)` at arbitrary points :math:`t \\in (0, 1]`.

    Parameters:
        band: Power range ``(beta_min, beta_max)`` for Dirichlet densities.
        tol: Truncation tolerance used to build the basis.
        kind: Boundary condition kind (``"dirichlet"`` or ``"neumann"``).
        include_constant: Whether the constant basis function ``1`` is
            included (``True`` for standard Dirichlet, ``False`` for Neumann
            or split-off Dirichlet residual densities).
        weight_exponent: Unknown scaling exponent ``q`` (``0.0`` for
            Dirichlet, ``0.5`` for Neumann, so unknowns are ``t**q * rho``).
        power_shift: Exponent shift ``s`` (``0.0`` for Dirichlet, ``1.0`` for
            Neumann, so basis powers are ``beta_i - s``).
        powers: 1D array of Dirichlet-convention exponents ``beta_i``.
        nodes: 1D ascending array of collocation nodes ``t_j`` in ``(0, 1)``.
        constant_node: Extra node added for the constant mode, or ``None``.
        fine_edges: Dyadic fine panel edges ``[0, 2^-L, ..., 1]``.
        fine_nodes: Fine dyadic Gauss-Legendre quadrature nodes on ``(0, 1)``.
        fine_weights: Fine dyadic Gauss-Legendre quadrature weights.
        fine_interp: Interpolation matrix ``E(fine_nodes)`` mapping weighted
            unknowns ``t_j**q * rho(t_j)`` to unweighted density values
            ``rho(fine_nodes)``.
        far_nodes: Nodes of the compressed far-action rule on ``(0, 1)``.
        far_matrix: Far-action matrix ``F`` mapping weighted unknowns to
            quadrature strengths at ``far_nodes``.
        n_coarse: Coarse Gauss-Legendre panel order used for ``far_matrix``.
        n_fine_per_panel: Gauss-Legendre nodes per dyadic fine panel.
        n_fine_levels: Number of dyadic fine shells before the tip panel.
        lebesgue_norm: Maximum absolute row sum of ``t**q * E(t)`` across
            all fine nodes.
        inv_collocation_hi: High part of double-double collocation inverse.
        inv_collocation_lo: Low part of double-double collocation inverse.
    """

    band: tuple[float, float]
    tol: float
    kind: str
    include_constant: bool
    weight_exponent: float
    power_shift: float
    powers: np.ndarray
    nodes: np.ndarray
    constant_node: float | None
    fine_edges: np.ndarray
    fine_nodes: np.ndarray
    fine_weights: np.ndarray
    fine_interp: np.ndarray
    far_nodes: np.ndarray
    far_matrix: np.ndarray
    n_coarse: int
    n_fine_per_panel: int
    n_fine_levels: int
    lebesgue_norm: float
    inv_collocation_hi: np.ndarray
    inv_collocation_lo: np.ndarray

    @property
    def num_nodes(self) -> int:
        """Number of collocation unknowns per side of a corner."""
        return len(self.nodes)

    def interpolation_matrix(self, t: np.ndarray) -> np.ndarray:
        """Evaluate the interpolation matrix ``E(t)`` at arbitrary ``t``.

        Maps nodal weighted unknowns ``t_j**q * rho(t_j)`` to unweighted
        density values ``rho(t)`` to full IEEE-754 float64 precision.

        Parameters:
            t: 1D array of evaluation points in ``(0, 1]``.

        Returns:
            2D array of shape ``(len(t), self.num_nodes)``.
        """
        t_arr = np.asarray(t, dtype=float)
        if np.any(t_arr <= 0.0):
            raise ValueError("Evaluation points t must be strictly positive.")
        f_hi, f_lo = _eval_basis_dd(
            t_arr,
            self.powers,
            include_constant=self.include_constant,
            power_shift=self.power_shift,
        )
        e_hi, _ = _dd_matmul(
            f_hi, f_lo, self.inv_collocation_hi, self.inv_collocation_lo
        )
        return e_hi

    def expand_density(
        self,
        node_values: np.ndarray,
        t: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the unweighted density ``rho(t)`` from nodal unknowns.

        Parameters:
            node_values: 1D array of weighted unknowns ``t_j**q * rho(t_j)``
                of length ``self.num_nodes``.
            t: Optional 1D array of target points in ``(0, 1]``. When
                ``None``, evaluates on ``self.fine_nodes`` using the cached
                fine interpolation matrix.

        Returns:
            1D array of density values ``rho(t)``.
        """
        vals = np.asarray(node_values, dtype=float)
        if t is None:
            return self.fine_interp @ vals
        return self.interpolation_matrix(t) @ vals

    def coarse_prolongation_and_moments(
        self,
        n_coarse: int | None = None,
        *,
        single_panel: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return 1-side prolongation ``P``, moment matrix ``M``, and weights.

        When ``single_panel=False`` (default), maps the two coarse RCIP panels
        ``[0, 1/2]`` and ``[1/2, 1]`` on :math:`t \\in [0, 1]` (``2 * n_coarse``
        columns). When ``single_panel=True``, maps a single coarse panel on
        :math:`[0, 1]` (``n_coarse`` columns), used when coupling an inner
        power-band panel ``[0, 1/2]`` to an outer Gauss buffer panel
        ``[1/2, 1]``.

        Parameters:
            n_coarse: Coarse Gauss-Legendre panel order (defaults to
                ``self.n_coarse``).
            single_panel: If ``True``, use one coarse Gauss panel covering all
                of ``[0, 1]`` instead of splitting at ``1/2``.

        Returns:
            Tuple ``(p_side, m_side, w_coarse)``.
        """
        nc = self.n_coarse if n_coarse is None else int(n_coarse)
        _, gw, _ = _gauss_legendre_rule(nc)
        scale_t = self.nodes ** self.weight_exponent
        if single_panel:
            w_coarse = 0.5 * gw
            p_side = scale_t[:, None] * _legendre_interp_matrix(
                nc, 2.0 * self.nodes - 1.0
            )
            l_fine = _legendre_interp_matrix(nc, 2.0 * self.fine_nodes - 1.0)
            m_side = l_fine.T @ (self.fine_weights[:, None] * self.fine_interp)
            return p_side, m_side, w_coarse

        w_coarse = np.concatenate([0.25 * gw, 0.25 * gw])

        n_pts = self.num_nodes
        p_side = np.zeros((n_pts, 2 * nc), dtype=float)
        in_mask = self.nodes <= 0.5
        out_mask = ~in_mask
        if np.any(in_mask):
            p_side[in_mask, :nc] = (
                scale_t[in_mask, None]
                * _legendre_interp_matrix(nc, 4.0 * self.nodes[in_mask] - 1.0)
            )
        if np.any(out_mask):
            p_side[out_mask, nc:] = (
                scale_t[out_mask, None]
                * _legendre_interp_matrix(nc, 4.0 * self.nodes[out_mask] - 3.0)
            )

        m_side = np.zeros((2 * nc, n_pts), dtype=float)
        f_in = self.fine_nodes <= 0.5
        f_out = ~f_in
        l_in = _legendre_interp_matrix(nc, 4.0 * self.fine_nodes[f_in] - 1.0)
        m_side[:nc, :] = l_in.T @ (
            self.fine_weights[f_in, None] * self.fine_interp[f_in, :]
        )
        l_out = _legendre_interp_matrix(nc, 4.0 * self.fine_nodes[f_out] - 3.0)
        m_side[nc:, :] = l_out.T @ (
            self.fine_weights[f_out, None] * self.fine_interp[f_out, :]
        )
        return p_side, m_side, w_coarse


@lru_cache(maxsize=64)
def build_power_band_basis(
    band: tuple[float, float] = (0.5, 50.0),
    tol: float = 1e-15,
    *,
    kind: str = "dirichlet",
    n_coarse: int = 16,
    include_constant: bool | None = None,
    weight_exponent: float | None = None,
    n_fine_per_panel: int = 20,
    n_fine_levels: int = 95,
    far_levels: int = 3,
    decimal_prec: int = 65,
) -> PowerBandCornerBasis:
    """Build and cache a universal 1D power-band corner basis on ``(0, 1]``.

    Parameters:
        band: Tuple ``(beta_min, beta_max)`` with ``0 < beta_min < beta_max``
            (default ``(0.5, 50.0)``).
        tol: Target tolerance for the truncated Laplace power basis.
        kind: ``"dirichlet"`` (double layer, ``q = 0``, constant included by
            default) or ``"neumann"`` (single layer, ``q = 1 - beta_min``,
            powers shifted by ``-1``, no constant by default).
        n_coarse: Gauss-Legendre panel order for the compressed far-action
            quadrature matrix ``F``.
        include_constant: Override whether to include the constant mode ``1``.
            Defaults to ``True`` for ``"dirichlet"`` and ``False`` for
            ``"neumann"``. Setting ``include_constant=False`` for Dirichlet
            yields a zero-at-tip basis suited to corner-value-split residuals
            and mixed Dirichlet/Neumann corners.
        weight_exponent: Optional override for unknown scaling exponent ``q``
            in ``t**q * rho(t)``. Defaults to ``0.0`` for ``"dirichlet"`` and
            ``1.0 - beta_min`` for ``"neumann"`` (``0.5`` for ``beta_min=0.5``,
            ``0.75`` for mixed ``beta_min=0.25``).
        n_fine_per_panel: Gauss-Legendre nodes per fine dyadic panel
            (default ``20``).
        n_fine_levels: Number of dyadic fine shells down to
            ``2**(-n_fine_levels)`` (default ``95``).
        far_levels: Number of outer dyadic panels in the far-action rule
            (default ``3``, covering ``[1/8, 1/4], [1/4, 1/2], [1/2, 1]`` plus
            a moment-matched inner panel ``[0, 1/8]``).
        decimal_prec: Decimal digits used to invert the collocation matrix.

    Returns:
        Cached :class:`PowerBandCornerBasis` instance.
    """
    beta_min, beta_max = float(band[0]), float(band[1])
    if not (0.0 < beta_min < beta_max):
        raise ValueError(f"Invalid power band {band}; need 0 < min < max.")
    kind_norm = kind.lower()
    if kind_norm not in ("dirichlet", "neumann"):
        raise ValueError(f"kind must be 'dirichlet' or 'neumann', got {kind!r}")

    const_flag = (
        (kind_norm == "dirichlet")
        if include_constant is None
        else bool(include_constant)
    )
    if weight_exponent is None:
        weight_q = 0.0 if kind_norm == "dirichlet" else (1.0 - beta_min)
    else:
        weight_q = float(weight_exponent)
    power_shift = 0.0 if kind_norm == "dirichlet" else 1.0

    gamma = beta_max / beta_min
    table = get_power_band_table(gamma=gamma, tol=tol)
    powers = np.array([beta_min * p for p in table.powers], dtype=float)
    base_nodes = sorted(math.exp(-w / beta_min) for w in table.weights_w)

    const_node: float | None = None
    if const_flag:
        if (
            table.dirichlet_constant_node is not None
            and math.isclose(beta_min, 0.5, rel_tol=1e-12, abs_tol=0.0)
        ):
            const_node = float(table.dirichlet_constant_node)
        else:
            const_node = select_dirichlet_constant_node(
                base_nodes, powers, prec=decimal_prec
            )
        nodes = np.array(sorted([*base_nodes, const_node]), dtype=float)
    else:
        nodes = np.array(base_nodes, dtype=float)

    inv_hi, inv_lo = _invert_collocation_decimal(
        nodes,
        powers,
        include_constant=const_flag,
        weight_exponent=weight_q,
        power_shift=power_shift,
        prec=decimal_prec,
    )

    fx, fw, _ = _gauss_legendre_rule(n_fine_per_panel)
    fine_edges = np.concatenate(
        [
            np.array([0.0]),
            2.0 ** -np.arange(n_fine_levels, -1, -1, dtype=float),
        ]
    )
    fine_nodes = np.concatenate(
        [0.5 * (a + b) + 0.5 * (b - a) * fx for a, b in pairwise(fine_edges)]
    )
    fine_weights = np.concatenate(
        [0.5 * (b - a) * fw for a, b in pairwise(fine_edges)]
    )

    f_fine_hi, f_fine_lo = _eval_dyadic_fine_basis_dd(
        powers,
        include_constant=const_flag,
        power_shift=power_shift,
        n_fine_per_panel=n_fine_per_panel,
        n_fine_levels=n_fine_levels,
    )
    fine_interp, _ = _dd_matmul(f_fine_hi, f_fine_lo, inv_hi, inv_lo)

    gx, gw, _ = _gauss_legendre_rule(n_coarse)
    far_edges = [2.0 ** (-far_levels)] + [
        2.0 ** (-j) for j in range(far_levels - 1, -1, -1)
    ]
    t_outer = np.concatenate(
        [0.5 * (a + b) + 0.5 * (b - a) * gx for a, b in pairwise(far_edges)]
    )
    w_outer = np.concatenate(
        [0.5 * (b - a) * gw for a, b in pairwise(far_edges)]
    )
    t_inner = far_edges[0] * 0.5 * (gx + 1.0)
    far_nodes = np.concatenate([t_outer, t_inner])

    f_out_hi, f_out_lo = _eval_basis_dd(
        t_outer,
        powers,
        include_constant=const_flag,
        power_shift=power_shift,
    )
    e_outer, _ = _dd_matmul(f_out_hi, f_out_lo, inv_hi, inv_lo)
    inner_mask = fine_nodes < far_edges[0]
    l_inner = _legendre_interp_matrix(
        n_coarse, 2.0 * fine_nodes[inner_mask] / far_edges[0] - 1.0
    )
    f_inner = l_inner.T @ (
        fine_weights[inner_mask, None] * fine_interp[inner_mask, :]
    )
    far_matrix = np.vstack([w_outer[:, None] * e_outer, f_inner])

    lebesgue = float(
        np.max(
            np.sum(
                np.abs((fine_nodes ** weight_q)[:, None] * fine_interp),
                axis=1,
            )
        )
    )
    return PowerBandCornerBasis(
        band=(beta_min, beta_max),
        tol=float(tol),
        kind=kind_norm,
        include_constant=const_flag,
        weight_exponent=weight_q,
        power_shift=power_shift,
        powers=powers,
        nodes=nodes,
        constant_node=const_node,
        fine_edges=fine_edges,
        fine_nodes=fine_nodes,
        fine_weights=fine_weights,
        fine_interp=fine_interp,
        far_nodes=far_nodes,
        far_matrix=far_matrix,
        n_coarse=int(n_coarse),
        n_fine_per_panel=int(n_fine_per_panel),
        n_fine_levels=int(n_fine_levels),
        lebesgue_norm=lebesgue,
        inv_collocation_hi=inv_hi,
        inv_collocation_lo=inv_lo,
    )
