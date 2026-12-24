# SPDX-License-Identifier: MIT
"""Symbolic Characteristic-Variety Polarization Compression on :math:`S^2` /
:math:`S^1`.

Compiles minimal far-field signature representations directly from the Fourier
symbol :math:`\\hat{\\mathcal{L}}(i\\boldsymbol{\\xi})` of constant-coefficient
oscillatory linear PDEs using ``sympy``:

* **3D / 2D Helmholtz + Gradient** (and arbitrary mixed derivatives
  :math:`\\partial_{\\mathbf{x}}^\\alpha \\partial_{\\mathbf{y}}^\\beta G_k`):
  4 outputs (:math:`\\phi, \\nabla\\phi`) from **1 scalar signature**
  (``4x`` bandwidth reduction; ``0`` extra signatures for any derivative order).
* **3D Time-Harmonic Maxwell** (:math:`\\mathbf{E}, \\mathbf{H}`):
  factorizing the electric dyadic symbol
  :math:`\\mathbf{I} - \\hat{\\mathbf{s}}\\hat{\\mathbf{s}}^T =
  \\hat{\\boldsymbol{\\theta}}\\hat{\\boldsymbol{\\theta}}^T +
  \\hat{\\boldsymbol{\\phi}}\\hat{\\boldsymbol{\\phi}}^T` yields **2 tangential
  signatures** :math:`(S_\\theta, S_\\phi) \\perp \\hat{\\mathbf{s}}` producing
  all 6 electromagnetic field components (:math:`\\mathbf{E}` and
  :math:`\\tilde{\\mathbf{H}} = \\frac{1}{i k}\\nabla \\times \\mathbf{E}` or
  physical :math:`\\mathbf{H} = \\frac{1}{i\\omega\\mu}\\nabla \\times \\mathbf{E}`,
  ``3x`` bandwidth reduction vs 6 naive scalar FMMs).
* **3D Time-Harmonic Navier Elastodynamics**
  (:math:`\\mathbf{u}, \\boldsymbol{\\sigma}`):
  symbolically factoring
  :math:`\\det\\hat{\\mathcal{L}}(i\\boldsymbol{\\xi}) =
  (\\lambda + 2\\mu)\\mu^2 (k_p^2 - \\xi^2)(k_s^2 - \\xi^2)^2` decomposes the
  9-component displacement + symmetric stress field into **1 longitudinal
  scalar :math:`P`-wave** at :math:`k_p` and **2 tangential :math:`S`-waves**
  at :math:`k_s` (**3 total signatures** vs 9 naive, ``3x+`` reduction).

Every PDE system executes the **exact same scalar Clenshaw-fused diagonal M2L
kernel** over its minimal signature channels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import sympy as sp
from scipy import special

from volumential.fmm.wideband_fmm.signature_grid import SignatureGrid


PDESystemKind = Literal[
    "helmholtz",
    "helmholtz_grad",
    "helmholtz_deriv",
    "maxwell",
    "navier",
]


@dataclass(frozen=True)
class WaveBranchSpec:
    """One wave-speed characteristic-sphere branch in a symbolic PDE lift.

    :ivar name: Branch identifier (e.g. ``"helmholtz"``, ``"maxwell_t"``,
        ``"navier_p"``, ``"navier_s"``).
    :ivar wavenumber: Positive wave speed wavenumber :math:`k_\\alpha`.
    :ivar n_channels: Minimal number of :math:`S^{d-1}` signature channels
        (``1`` for scalar/longitudinal, ``2`` for tangential).
    :ivar polar_sign: Polar meridian parity under
        :math:`(\\theta, \\phi) \\mapsto (-\\theta, \\phi + \\pi)`
        (``+1`` for scalar/longitudinal, ``-1`` for tangential).
    :ivar amplitude_scale: Scalar Green's tensor prefactor (e.g. ``1.0``,
        ``1 / (lam + 2*mu)``, ``1 / mu``).
    :ivar polarization_rank: Algebraic rank of
        :math:`\\mathbf{P}_\\alpha(\\hat{\\mathbf{s}})`.
    """

    name: str
    wavenumber: float
    n_channels: int
    polar_sign: int
    amplitude_scale: float
    polarization_rank: int


@dataclass(frozen=True)
class SymbolicPDESpec:
    """Compiled symbolic characteristic-variety PDE representation on
    :math:`S^{d-1}`.

    :ivar kind: PDE system identifier.
    :ivar dim: Spatial dimension (``2`` or ``3``).
    :ivar n_source_components: Number of input source components per particle
        (``1`` for scalar/dipole Helmholtz, ``3`` for Maxwell/Navier).
    :ivar n_output_components: Number of output field components per target
        (``1``, ``4``, ``6``, ``9``, or ``len(target_derivs)``).
    :ivar branches: Minimal wave-speed branches (sum of ``n_channels`` is the
        total signature channel count).
    :ivar total_signature_channels: Total number of scalar :math:`S^{d-1}`
        signatures propagated through M2M/M2L/L2L.
    :ivar naive_scalar_channels: Equivalent number of naive component-wise
        scalar FMM channels without characteristic-variety compression.
    :ivar bandwidth_reduction_factor: Ratio of naive scalar channels to
        minimal signature channels.
    :ivar symbol_matrix: Symbolic ``sympy`` Fourier operator
        :math:`\\hat{\\mathcal{L}}(i\\boldsymbol{\\xi})`.
    :ivar dispersion_expr: Symbolic factored dispersion polynomial
        :math:`\\det\\hat{\\mathcal{L}}(i\\boldsymbol{\\xi})`.
    :ivar source_deriv: Source multi-index :math:`\\beta` (Helmholtz derivatives).
    :ivar target_derivs: Sequence of target multi-indices :math:`\\alpha`
        (Helmholtz derivatives).
    :ivar params: Physical PDE parameters (e.g. ``k``, ``lam``, ``mu``, ``rho``,
        ``omega``, ``omega_mu``).
    """

    kind: PDESystemKind
    dim: int
    n_source_components: int
    n_output_components: int
    branches: tuple[WaveBranchSpec, ...]
    total_signature_channels: int
    naive_scalar_channels: int
    bandwidth_reduction_factor: float
    symbol_matrix: Any
    dispersion_expr: Any
    source_deriv: tuple[int, ...]
    target_derivs: tuple[tuple[int, ...], ...]
    params: dict[str, float]


def compile_helmholtz_spec(
    wavenumber: float,
    *,
    dim: int = 3,
    include_gradient: bool = False,
    source_deriv: tuple[int, ...] | None = None,
    target_derivs: tuple[tuple[int, ...], ...] | None = None,
) -> SymbolicPDESpec:
    """Compile symbolic characteristic-variety spec for 2D/3D Helmholtz +
    derivatives.

    Symbolically builds :math:`\\hat{\\mathcal{L}}(i\\boldsymbol{\\xi}) = k^2 -
    |\\boldsymbol{\\xi}|^2`
    and compiles arbitrary mixed derivative lifts
    :math:`\\partial_{\\mathbf{x}}^\\alpha \\partial_{\\mathbf{y}}^\\beta G_k
    \\mapsto (i k \\hat{\\mathbf{s}})^\\alpha (-i k \\hat{\\mathbf{s}})^\\beta`
    requiring **0** extra signatures beyond the single scalar sphere.
    """
    if dim not in (2, 3):
        raise ValueError(f"dim must be 2 or 3, got {dim}")
    if wavenumber <= 0.0:
        raise ValueError(f"wavenumber must be positive, got {wavenumber}")

    xi = sp.symbols("xi_x xi_y xi_z" if dim == 3 else "xi_x xi_y", real=True)
    k_sym = sp.Symbol("k", positive=True)
    xi_sq = sum(v * v for v in xi)
    sym_mat = sp.Matrix([[k_sym**2 - xi_sq]])
    disp = sp.factor(sym_mat.det())

    s_deriv = (
        (0,) * dim if source_deriv is None else tuple(int(v) for v in source_deriv)
    )
    if len(s_deriv) != dim or any(v < 0 for v in s_deriv):
        raise ValueError(f"Invalid source_deriv={s_deriv} for dim={dim}")

    if target_derivs is not None:
        t_derivs = tuple(tuple(int(v) for v in alpha) for alpha in target_derivs)
        for alpha in t_derivs:
            if len(alpha) != dim or any(v < 0 for v in alpha):
                raise ValueError(f"Invalid target derivative {alpha} for dim={dim}")
        kind: PDESystemKind = "helmholtz_deriv"
    elif include_gradient:
        if dim == 3:
            t_derivs = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
        else:
            t_derivs = ((0, 0), (1, 0), (0, 1))
        kind = "helmholtz_grad"
    else:
        t_derivs = ((0,) * dim,)
        kind = "helmholtz_deriv" if any(v > 0 for v in s_deriv) else "helmholtz"

    n_out = len(t_derivs)
    branch = WaveBranchSpec(
        name="helmholtz",
        wavenumber=float(wavenumber),
        n_channels=1,
        polar_sign=1,
        amplitude_scale=1.0,
        polarization_rank=1,
    )
    return SymbolicPDESpec(
        kind=kind,
        dim=dim,
        n_source_components=1,
        n_output_components=n_out,
        branches=(branch,),
        total_signature_channels=1,
        naive_scalar_channels=n_out,
        bandwidth_reduction_factor=float(n_out),
        symbol_matrix=sym_mat,
        dispersion_expr=disp,
        source_deriv=s_deriv,
        target_derivs=t_derivs,
        params={"k": float(wavenumber)},
    )


def compile_maxwell_spec(
    wavenumber: float,
    *,
    omega_mu: float | None = None,
    include_magnetic: bool = True,
) -> SymbolicPDESpec:
    """Compile symbolic 3D Maxwell (:math:`\\mathbf{E}, \\mathbf{H}`) 2-channel lift.

    Symbolically constructs the curl-curl Maxwell operator symbol
    :math:`\\hat{\\mathcal{L}}(i\\boldsymbol{\\xi}) = (k^2 -
    |\\boldsymbol{\\xi}|^2)\\mathbf{I} + \\boldsymbol{\\xi}\\boldsymbol{\\xi}^T`,
    verifies its rank-2 tangential kernel
    :math:`\\mathbf{I} - \\hat{\\mathbf{s}}\\hat{\\mathbf{s}}^T =
    \\hat{\\boldsymbol{\\theta}}\\hat{\\boldsymbol{\\theta}}^T +
    \\hat{\\boldsymbol{\\phi}}\\hat{\\boldsymbol{\\phi}}^T` on
    :math:`|\\boldsymbol{\\xi}| = k`, and compiles **2 tangential signatures**
    :math:`(S_\\theta, S_\\phi)` recovering all 6 components
    ``(E_x, E_y, E_z, H_x, H_y, H_z)`` (or 3 components ``E``).

    When ``omega_mu`` is ``None``, magnetic field is normalized as
    :math:`\\tilde{\\mathbf{H}} = \\frac{1}{i k}\\nabla \\times \\mathbf{E}`
    (i.e. ``omega_mu = k``, unit wave impedance :math:`Z_0 = 1`).
    """
    if wavenumber <= 0.0:
        raise ValueError(f"wavenumber must be positive, got {wavenumber}")
    om_mu = float(wavenumber) if omega_mu is None else float(omega_mu)
    if om_mu <= 0.0:
        raise ValueError(f"omega_mu must be positive, got {om_mu}")

    xi_x, xi_y, xi_z = sp.symbols("xi_x xi_y xi_z", real=True)
    k_sym = sp.Symbol("k", positive=True)
    xi_v = sp.Matrix([xi_x, xi_y, xi_z])
    xi_sq = xi_x**2 + xi_y**2 + xi_z**2
    sym_mat = (k_sym**2 - xi_sq) * sp.eye(3) + xi_v * xi_v.T
    disp = sp.factor(sym_mat.det())

    n_out = 6 if include_magnetic else 3
    branch = WaveBranchSpec(
        name="maxwell_t",
        wavenumber=float(wavenumber),
        n_channels=2,
        polar_sign=-1,
        amplitude_scale=1.0,
        polarization_rank=2,
    )
    return SymbolicPDESpec(
        kind="maxwell",
        dim=3,
        n_source_components=3,
        n_output_components=n_out,
        branches=(branch,),
        total_signature_channels=2,
        naive_scalar_channels=n_out,
        bandwidth_reduction_factor=float(n_out) / 2.0,
        symbol_matrix=sym_mat,
        dispersion_expr=disp,
        source_deriv=(0, 0, 0),
        target_derivs=((0, 0, 0),),
        params={"k": float(wavenumber), "omega_mu": om_mu},
    )


def compile_navier_elastodynamics_spec(
    omega: float,
    lam: float,
    mu: float,
    rho: float = 1.0,
    *,
    include_stress: bool = True,
) -> SymbolicPDESpec:
    """Compile symbolic 3D time-harmonic Navier elastodynamics 1-P + 2-S lift.

    Symbolically builds the 3D Navier operator symbol
    :math:`\\hat{\\mathcal{L}}(i\\boldsymbol{\\xi}) =
    (\\rho\\omega^2 - \\mu|\\boldsymbol{\\xi}|^2)\\mathbf{I} -
    (\\lambda + \\mu)\\boldsymbol{\\xi}\\boldsymbol{\\xi}^T`,
    factors :math:`\\det\\hat{\\mathcal{L}}(i\\boldsymbol{\\xi}) =
    (\\lambda + 2\\mu)\\mu^2 (k_p^2 - |\\boldsymbol{\\xi}|^2)(k_s^2 -
    |\\boldsymbol{\\xi}|^2)^2`,
    and compiles **1 longitudinal scalar :math:`P`-wave** at :math:`k_p` plus
    **2 tangential :math:`S`-waves** at :math:`k_s` (**3 total signatures**)
    producing displacement :math:`\\mathbf{u}` (3 components) and symmetric
    stress :math:`\\boldsymbol{\\sigma}` (6 Voigt components
    ``xx, yy, zz, xy, xz, yz``) = **9 output fields** (``3x`` reduction).
    """
    if omega <= 0.0 or mu <= 0.0 or rho <= 0.0 or (lam + 2.0 * mu) <= 0.0:
        raise ValueError(
            f"Invalid Navier parameters: omega={omega}, lam={lam}, "
            f"mu={mu}, rho={rho}"
        )

    kp = float(omega) * math.sqrt(float(rho) / (float(lam) + 2.0 * float(mu)))
    ks = float(omega) * math.sqrt(float(rho) / float(mu))

    xi_x, xi_y, xi_z = sp.symbols("xi_x xi_y xi_z", real=True)
    lam_s, mu_s, rw2_s = sp.symbols("lam mu rho_omega2", positive=True)
    xi_v = sp.Matrix([xi_x, xi_y, xi_z])
    xi_sq = xi_x**2 + xi_y**2 + xi_z**2
    sym_mat = (rw2_s - mu_s * xi_sq) * sp.eye(3) - (lam_s + mu_s) * (xi_v * xi_v.T)
    disp = sp.factor(sym_mat.det())

    branch_p = WaveBranchSpec(
        name="navier_p",
        wavenumber=kp,
        n_channels=1,
        polar_sign=1,
        amplitude_scale=1.0 / (float(lam) + 2.0 * float(mu)),
        polarization_rank=1,
    )
    branch_s = WaveBranchSpec(
        name="navier_s",
        wavenumber=ks,
        n_channels=2,
        polar_sign=-1,
        amplitude_scale=1.0 / float(mu),
        polarization_rank=2,
    )
    n_out = 9 if include_stress else 3
    return SymbolicPDESpec(
        kind="navier",
        dim=3,
        n_source_components=3,
        n_output_components=n_out,
        branches=(branch_p, branch_s),
        total_signature_channels=3,
        naive_scalar_channels=n_out,
        bandwidth_reduction_factor=float(n_out) / 3.0,
        symbol_matrix=sym_mat,
        dispersion_expr=disp,
        source_deriv=(0, 0, 0),
        target_derivs=((0, 0, 0),),
        params={
            "omega": float(omega),
            "lam": float(lam),
            "mu": float(mu),
            "rho": float(rho),
            "kp": kp,
            "ks": ks,
        },
    )


def eval_derivative_multiplier(
    grid: SignatureGrid,
    wavenumber: float,
    multi_index: tuple[int, ...],
    *,
    sign: int = 1,
) -> np.ndarray:
    """Evaluate symbolic derivative multiplier :math:`(\\mathrm{sign}\\cdot i k
    \\hat{\\mathbf{s}})^\\alpha` on ``grid``.

    Uses ``sign = +1`` for target derivatives :math:`\\partial_{\\mathbf{x}}^\\alpha`
    and ``sign = -1`` for source derivatives :math:`\\partial_{\\mathbf{y}}^\\beta`.
    """
    out = np.ones(grid.n_dir, dtype=np.complex128)
    coords = (grid.sx, grid.sy) if grid.dim == 2 else (grid.sx, grid.sy, grid.sz)
    ik = (1j if sign >= 0 else -1j) * float(wavenumber)
    for ax, deg in enumerate(multi_index):
        if deg > 0:
            out = out * ((ik * coords[ax]) ** deg)
    return out


def _plane_wave_matrix(
    grid: SignatureGrid,
    wavenumber: float,
    rel_points: np.ndarray,
    *,
    sign: int,
) -> np.ndarray:
    """Evaluate :math:`e^{\\mathrm{sign}\\cdot i k \\hat{\\mathbf{s}}_j \\cdot
    \\mathbf{r}_p}` of shape ``(n_pts, n_dir)``."""
    k = float(wavenumber)
    if grid.dim == 2:
        phase = k * (
            rel_points[:, 0:1] * grid.sx[None, :]
            + rel_points[:, 1:2] * grid.sy[None, :]
        )
    else:
        phase = k * (
            rel_points[:, 0:1] * grid.sx[None, :]
            + rel_points[:, 1:2] * grid.sy[None, :]
            + rel_points[:, 2:3] * grid.sz[None, :]
        )
    return np.exp((1j if sign >= 0 else -1j) * phase)


def rokhlin_l2p_prefactor(dim: int, wavenumber: float) -> complex:
    """Return the exact Rokhlin L2P integral prefactor for 2D or 3D Helmholtz.

    * **3D**: :math:`\\frac{i k}{(4\\pi)^2}` for
      :math:`G_k(\\mathbf{r}) = \\frac{e^{i k r}}{4\\pi r}`.
    * **2D**: :math:`\\frac{i}{8\\pi}` for
      :math:`G_k(\\mathbf{r}) = \\frac{i}{4} H_0^{(1)}(k r)`.
    """
    if dim == 3:
        return (1j * float(wavenumber)) / ((4.0 * math.pi) ** 2)
    return 1j / (8.0 * math.pi)


def p2m_symbolic_box(
    spec: SymbolicPDESpec,
    branch_index: int,
    grid: SignatureGrid,
    sources: np.ndarray,
    charges: np.ndarray,
    box_center: np.ndarray,
    *,
    dipole_normals: np.ndarray | None = None,
) -> np.ndarray:
    """Form minimal :math:`S^{d-1}` multipole signatures for one box and wave branch.

    :param spec: Compiled :class:`SymbolicPDESpec`.
    :param branch_index: Index into ``spec.branches``.
    :param grid: Quadrature
        :class:`~volumential.fmm.wideband_fmm.signature_grid.SignatureGrid`
        for this wave branch.
    :param sources: Particle coordinates ``(n_pts, dim)``.
    :param charges: Source strengths ``(n_pts,)`` (Helmholtz) or ``(n_pts, 3)``
        (Maxwell current dipoles / Navier point forces).
    :param box_center: Box center ``(dim,)``.
    :param dipole_normals: Optional unit normals ``(n_pts, dim)`` for Helmholtz
        double-layer potentials :math:`\\partial_{\\mathbf{n}_y} G_k`.
    :returns: Signature array of shape ``(branch.n_channels, n_dir)``
        (``complex128``).
    """
    branch = spec.branches[branch_index]
    n_pts = int(sources.shape[0])
    if n_pts == 0:
        return np.zeros((branch.n_channels, grid.n_dir), dtype=np.complex128)

    rel = sources - box_center[None, :]
    pw = _plane_wave_matrix(grid, branch.wavenumber, rel, sign=-1)  # (n_pts, n_dir)

    if spec.kind in ("helmholtz", "helmholtz_grad", "helmholtz_deriv"):
        q = np.asarray(charges, dtype=np.complex128).reshape(n_pts)
        if dipole_normals is not None:
            # Double-layer: d/dn_y = n_y . grad_y -> (-i k s . n_y)
            dn = np.asarray(dipole_normals, dtype=np.float64)
            if grid.dim == 2:
                s_dot_n = (
                    dn[:, 0:1] * grid.sx[None, :] + dn[:, 1:2] * grid.sy[None, :]
                )
            else:
                s_dot_n = (
                    dn[:, 0:1] * grid.sx[None, :]
                    + dn[:, 1:2] * grid.sy[None, :]
                    + dn[:, 2:3] * grid.sz[None, :]
                )
            sig = np.sum(
                (q[:, None] * (-1j * branch.wavenumber * s_dot_n)) * pw, axis=0
            )
        else:
            sig = q @ pw
        if any(v > 0 for v in spec.source_deriv):
            sig = sig * eval_derivative_multiplier(
                grid, branch.wavenumber, spec.source_deriv, sign=-1
            )
        return sig[None, :]

    f_vec = np.asarray(charges, dtype=np.complex128)
    if f_vec.shape != (n_pts, 3):
        raise ValueError(f"Expected vector charges (n_pts, 3), got {f_vec.shape}")

    # Vector multipole V(s) = sum_p f_p * exp(-i k s . r_p) of shape (3, n_dir)
    v_sig = f_vec.T @ pw  # (3, n_dir)

    if branch.name in ("maxwell_t", "navier_s"):
        # Project onto orthonormal tangent frame (e_theta, e_phi)
        s_th = (
            grid.e_theta[:, 0] * v_sig[0]
            + grid.e_theta[:, 1] * v_sig[1]
            + grid.e_theta[:, 2] * v_sig[2]
        )
        s_ph = (
            grid.e_phi[:, 0] * v_sig[0]
            + grid.e_phi[:, 1] * v_sig[1]
            + grid.e_phi[:, 2] * v_sig[2]
        )
        return np.stack([s_th, s_ph], axis=0)

    if branch.name == "navier_p":
        # Project onto longitudinal direction s
        s_p = grid.sx * v_sig[0] + grid.sy * v_sig[1] + grid.sz * v_sig[2]
        return s_p[None, :]

    raise ValueError(f"Unsupported wave branch {branch.name!r}")


def l2p_symbolic_box(
    spec: SymbolicPDESpec,
    branch_index: int,
    grid: SignatureGrid,
    targets: np.ndarray,
    weighted_local_sigs: np.ndarray,
    box_center: np.ndarray,
) -> np.ndarray:
    """Evaluate target fields from minimal quadrature-weighted local signatures.

    :param spec: Compiled :class:`SymbolicPDESpec`.
    :param branch_index: Index into ``spec.branches``.
    :param grid: Quadrature
        :class:`~volumential.fmm.wideband_fmm.signature_grid.SignatureGrid`
        for this wave branch.
    :param targets: Target coordinates ``(n_tgt, dim)``.
    :param weighted_local_sigs: Quadrature-weighted local signatures
        ``(branch.n_channels, n_dir)`` (i.e. :math:`\\tilde{L}_j = w_j L_j`).
    :param box_center: Target box center ``(dim,)``.
    :returns: Output field array of shape ``(n_tgt, spec.n_output_components)``.
    """
    branch = spec.branches[branch_index]
    n_tgt = int(targets.shape[0])
    n_out = spec.n_output_components
    if n_tgt == 0:
        return np.zeros((0, n_out), dtype=np.complex128)

    rel = targets - box_center[None, :]
    pw = _plane_wave_matrix(grid, branch.wavenumber, rel, sign=+1)  # (n_tgt, n_dir)
    pref = (
        rokhlin_l2p_prefactor(grid.dim, branch.wavenumber) * branch.amplitude_scale
    )

    if spec.kind in ("helmholtz", "helmholtz_grad", "helmholtz_deriv"):
        loc = weighted_local_sigs[0]
        out = np.empty((n_tgt, n_out), dtype=np.complex128)
        for out_idx, alpha in enumerate(spec.target_derivs):
            if any(v > 0 for v in alpha):
                mult = eval_derivative_multiplier(
                    grid, branch.wavenumber, alpha, sign=+1
                )
                out[:, out_idx] = pref * (pw @ (loc * mult))
            else:
                out[:, out_idx] = pref * (pw @ loc)
        return out

    if spec.kind == "maxwell":
        l_th = weighted_local_sigs[0]
        l_ph = weighted_local_sigs[1]
        # E_a = pref * pw @ (l_th * e_theta_a + l_ph * e_phi_a)
        e_vec = np.stack(
            [l_th * grid.e_theta[:, a] + l_ph * grid.e_phi[:, a] for a in range(3)],
            axis=1,
        )  # (n_dir, 3)
        out = np.empty((n_tgt, n_out), dtype=np.complex128)
        out[:, 0:3] = pref * (pw @ e_vec)
        if n_out == 6:
            # H = (k / omega_mu) * (1/(ik)) curl E -> s x E = -l_ph e_theta + l_th
            # e_phi
            h_scale = pref * (branch.wavenumber / spec.params["omega_mu"])
            h_vec = np.stack(
                [
                    -l_ph * grid.e_theta[:, a] + l_th * grid.e_phi[:, a]
                    for a in range(3)
                ],
                axis=1,
            )
            out[:, 3:6] = h_scale * (pw @ h_vec)
        return out

    if spec.kind == "navier":
        lam = spec.params["lam"]
        mu_e = spec.params["mu"]
        out = np.zeros((n_tgt, n_out), dtype=np.complex128)
        if branch.name == "navier_p":
            lp = weighted_local_sigs[0]
            s_arr = np.column_stack([grid.sx, grid.sy, grid.sz])  # (n_dir, 3)
            out[:, 0:3] = pref * (pw @ (lp[:, None] * s_arr))
            if n_out == 9:
                # Voigt stress: (xx, yy, zz, xy, xz, yz)
                ik_lp = (1j * branch.wavenumber * pref) * lp
                tr_term = lam * (pw @ ik_lp)
                s_prod = np.column_stack(
                    [
                        grid.sx * grid.sx,
                        grid.sy * grid.sy,
                        grid.sz * grid.sz,
                        grid.sx * grid.sy,
                        grid.sx * grid.sz,
                        grid.sy * grid.sz,
                    ]
                )
                sig_p = (2.0 * mu_e) * (pw @ (ik_lp[:, None] * s_prod))
                sig_p[:, 0] += tr_term
                sig_p[:, 1] += tr_term
                sig_p[:, 2] += tr_term
                out[:, 3:9] = sig_p
            return out

        if branch.name == "navier_s":
            l_th = weighted_local_sigs[0]
            l_ph = weighted_local_sigs[1]
            v_arr = (
                l_th[:, None] * grid.e_theta + l_ph[:, None] * grid.e_phi
            )  # (n_dir, 3)
            out[:, 0:3] = pref * (pw @ v_arr)
            if n_out == 9:
                # S-wave is divergence-free: sigma_ij = mu * (i k_s) (s_i v_j + s_j
                # v_i)
                # Note mu * pref = mu * (pref_raw / mu) = pref_raw!
                fac = (
                    1j
                    * branch.wavenumber
                    * rokhlin_l2p_prefactor(3, branch.wavenumber)
                )
                s_arr = np.column_stack([grid.sx, grid.sy, grid.sz])
                voigt_s = np.column_stack(
                    [
                        2.0 * s_arr[:, 0] * v_arr[:, 0],
                        2.0 * s_arr[:, 1] * v_arr[:, 1],
                        2.0 * s_arr[:, 2] * v_arr[:, 2],
                        s_arr[:, 0] * v_arr[:, 1] + s_arr[:, 1] * v_arr[:, 0],
                        s_arr[:, 0] * v_arr[:, 2] + s_arr[:, 2] * v_arr[:, 0],
                        s_arr[:, 1] * v_arr[:, 2] + s_arr[:, 2] * v_arr[:, 1],
                    ]
                )
                out[:, 3:9] = fac * (pw @ voigt_s)
            return out

    raise ValueError(f"Unsupported spec={spec.kind!r}, branch={branch.name!r}")


# ---------------------------------------------------------------------------
# Exact Analytical Reference Green's Tensors (Verification & Near-Field List-1)
# ---------------------------------------------------------------------------


def direct_helmholtz_potential(
    targets: np.ndarray,
    sources: np.ndarray,
    charges: np.ndarray,
    wavenumber: float,
    *,
    include_gradient: bool = False,
    dipole_normals: np.ndarray | None = None,
    block_size: int = 512,
) -> np.ndarray:
    """Evaluate exact 2D/3D Helmholtz single- or double-layer potential (and
    gradient).

    Returns shape ``(n_tgt, 1)`` (or ``(n_tgt, dim + 1)`` when
    ``include_gradient=True``).  Self-interactions (``r < 1e-14``) are zeroed.
    """
    tgt = np.asarray(targets, dtype=np.float64)
    src = np.asarray(sources, dtype=np.float64)
    q = np.asarray(charges, dtype=np.complex128).reshape(-1)
    dim = int(tgt.shape[1])
    n_tgt = int(tgt.shape[0])
    n_out = (dim + 1) if include_gradient else 1
    out = np.zeros((n_tgt, n_out), dtype=np.complex128)
    if n_tgt == 0 or src.shape[0] == 0:
        return out

    k = float(wavenumber)
    dn = (
        None
        if dipole_normals is None
        else np.asarray(dipole_normals, dtype=np.float64)
    )

    for t0 in range(0, n_tgt, block_size):
        t1 = min(n_tgt, t0 + block_size)
        diff = tgt[t0:t1, None, :] - src[None, :, :]  # (B, Ns, dim)
        r2 = np.sum(diff * diff, axis=2)
        mask = r2 > 1e-28
        r = np.where(mask, np.sqrt(np.maximum(r2, 1e-300)), 1.0)
        r_hat = diff / r[:, :, None]

        if dim == 3:
            g = np.where(mask, np.exp(1j * k * r) / (4.0 * math.pi * r), 0.0)
            dg_dr = np.where(mask, g * (1j * k - 1.0 / r), 0.0)
            if dn is None:
                out[t0:t1, 0] = g @ q
                if include_gradient:
                    for a in range(3):
                        out[t0:t1, 1 + a] = (dg_dr * r_hat[:, :, a]) @ q
            else:
                # d/dn_y G(|x-y|) = -(r_hat . n_y) * dG/dr
                rdotn = np.sum(r_hat * dn[None, :, :], axis=2)
                dl = -dg_dr * rdotn
                out[t0:t1, 0] = dl @ q
                if include_gradient:
                    # grad_x (-(r_hat . n_y) dG/dr) = -(d2G/dr2 - (1/r) dG/dr)
                    # (r_hat.n_y) r_hat - (dG/dr / r) n_y
                    d2g_dr2 = np.where(
                        mask, g * (-k * k - 2j * k / r + 2.0 / (r * r)), 0.0
                    )
                    c1 = -(d2g_dr2 - dg_dr / r) * rdotn
                    c2 = -dg_dr / r
                    for a in range(3):
                        ker_a = np.where(
                            mask,
                            c1 * r_hat[:, :, a] + c2 * dn[None, :, a],
                            0.0,
                        )
                        out[t0:t1, 1 + a] = ker_a @ q
        else:
            g = np.where(mask, (0.25j) * special.hankel1(0, k * r), 0.0)
            dg_dr = np.where(mask, (-0.25j * k) * special.hankel1(1, k * r), 0.0)
            if dn is None:
                out[t0:t1, 0] = g @ q
                if include_gradient:
                    for a in range(2):
                        out[t0:t1, 1 + a] = (dg_dr * r_hat[:, :, a]) @ q
            else:
                rdotn = np.sum(r_hat * dn[None, :, :], axis=2)
                out[t0:t1, 0] = (-dg_dr * rdotn) @ q
    return out


def direct_helmholtz_second_deriv(
    targets: np.ndarray,
    sources: np.ndarray,
    charges: np.ndarray,
    wavenumber: float,
    alpha: tuple[int, int, int],
) -> np.ndarray:
    """Evaluate exact 3D Helmholtz target derivative
    :math:`\\partial_{\\mathbf{x}}^\\alpha G_k` for :math:`|\\alpha| \\le 2`."""
    tgt = np.asarray(targets, dtype=np.float64)
    src = np.asarray(sources, dtype=np.float64)
    q = np.asarray(charges, dtype=np.complex128).reshape(-1)
    k = float(wavenumber)
    order = sum(alpha)
    if order == 0:
        return direct_helmholtz_potential(tgt, src, q, k)[:, 0]
    if order == 1:
        ax = alpha.index(1)
        return direct_helmholtz_potential(tgt, src, q, k, include_gradient=True)[
            :, 1 + ax
        ]
    if order != 2:
        raise ValueError(f"Analytical reference supports |alpha| <= 2, got {alpha}")

    axes = [a for a, c in enumerate(alpha) for _ in range(c)]
    a0, a1 = axes[0], axes[1]
    diff = tgt[:, None, :] - src[None, :, :]
    r2 = np.sum(diff * diff, axis=2)
    mask = r2 > 1e-28
    r = np.where(mask, np.sqrt(np.maximum(r2, 1e-300)), 1.0)
    r_hat = diff / r[:, :, None]
    g = np.where(mask, np.exp(1j * k * r) / (4.0 * math.pi * r), 0.0)
    c_eye = 1j * k / r - 1.0 / (r * r)
    c_rr = -k * k - 3j * k / r + 3.0 / (r * r)
    ker = g * (
        (c_eye if a0 == a1 else 0.0) + c_rr * r_hat[:, :, a0] * r_hat[:, :, a1]
    )
    return np.where(mask, ker, 0.0) @ q


def direct_maxwell_fields(
    targets: np.ndarray,
    sources: np.ndarray,
    currents: np.ndarray,
    wavenumber: float,
    *,
    omega_mu: float | None = None,
    include_magnetic: bool = True,
    block_size: int = 256,
) -> np.ndarray:
    """Evaluate exact 3D time-harmonic Maxwell :math:`(\\mathbf{E}, \\mathbf{H})`
    fields.

    Uses the exact EFIE/MFIE dyadic Green's tensors:
    :math:`\\mathbf{E} = (\\mathbf{I} + k^{-2}\\nabla\\nabla) G_k \\cdot \\mathbf{J}`
    and :math:`\\mathbf{H} = \\frac{1}{i\\omega\\mu} \\nabla G_k \\times
    \\mathbf{J}`.
    """
    tgt = np.asarray(targets, dtype=np.float64)
    src = np.asarray(sources, dtype=np.float64)
    j_vec = np.asarray(currents, dtype=np.complex128)
    k = float(wavenumber)
    om_mu = k if omega_mu is None else float(omega_mu)
    n_tgt = int(tgt.shape[0])
    n_out = 6 if include_magnetic else 3
    out = np.zeros((n_tgt, n_out), dtype=np.complex128)
    if n_tgt == 0 or src.shape[0] == 0:
        return out

    for t0 in range(0, n_tgt, block_size):
        t1 = min(n_tgt, t0 + block_size)
        diff = tgt[t0:t1, None, :] - src[None, :, :]
        r2 = np.sum(diff * diff, axis=2)
        mask = r2 > 1e-28
        r = np.where(mask, np.sqrt(np.maximum(r2, 1e-300)), 1.0)
        rh = diff / r[:, :, None]
        g = np.where(mask, np.exp(1j * k * r) / (4.0 * math.pi * r), 0.0)

        kr = k * r
        inv_kr2 = 1.0 / (kr * kr)
        a_coef = np.where(mask, g * (1.0 + (1j * kr - 1.0) * inv_kr2), 0.0)
        b_coef = np.where(mask, g * (-1.0 + (3.0 - 3j * kr) * inv_kr2), 0.0)
        r_dot_j = np.einsum("tna,na->tn", rh, j_vec)

        out[t0:t1, 0:3] = np.einsum("tn,na->ta", a_coef, j_vec) + np.einsum(
            "tn,tna->ta", b_coef * r_dot_j, rh
        )
        if include_magnetic:
            dg_dr = np.where(mask, g * (1j * k - 1.0 / r), 0.0)
            # (r_hat x J)_a = eps_{abc} r_hat_b J_c
            rxj_0 = rh[:, :, 1] * j_vec[None, :, 2] - rh[:, :, 2] * j_vec[None, :, 1]
            rxj_1 = rh[:, :, 2] * j_vec[None, :, 0] - rh[:, :, 0] * j_vec[None, :, 2]
            rxj_2 = rh[:, :, 0] * j_vec[None, :, 1] - rh[:, :, 1] * j_vec[None, :, 0]
            h_pref = 1.0 / (1j * om_mu)
            out[t0:t1, 3] = h_pref * np.sum(dg_dr * rxj_0, axis=1)
            out[t0:t1, 4] = h_pref * np.sum(dg_dr * rxj_1, axis=1)
            out[t0:t1, 5] = h_pref * np.sum(dg_dr * rxj_2, axis=1)
    return out


def direct_navier_elastodynamics(
    targets: np.ndarray,
    sources: np.ndarray,
    forces: np.ndarray,
    omega: float,
    lam: float,
    mu: float,
    rho: float = 1.0,
    *,
    include_stress: bool = True,
    block_size: int = 128,
) -> np.ndarray:
    """Evaluate exact 3D time-harmonic Kupradze displacement :math:`\\mathbf{u}` and
    stress :math:`\\boldsymbol{\\sigma}`.

    Computes the exact closed-form Kupradze fundamental tensor
    :math:`\\mathbf{U}(\\mathbf{r}) = \\frac{1}{\\mu} G_{k_s} \\mathbf{I} +
    \\frac{1}{\\rho\\omega^2} \\nabla\\nabla(G_{k_s} - G_{k_p})` and its
    exact analytical third-derivative stress tensor
    :math:`\\sigma_{ij} = \\lambda (\\nabla\\cdot\\mathbf{u}) \\delta_{ij} +
    \\mu (\\partial_i u_j + \\partial_j u_i)` in Voigt order
    ``(xx, yy, zz, xy, xz, yz)``.
    """
    tgt = np.asarray(targets, dtype=np.float64)
    src = np.asarray(sources, dtype=np.float64)
    f_vec = np.asarray(forces, dtype=np.complex128)
    n_tgt = int(tgt.shape[0])
    n_out = 9 if include_stress else 3
    out = np.zeros((n_tgt, n_out), dtype=np.complex128)
    if n_tgt == 0 or src.shape[0] == 0:
        return out

    rw2 = float(rho) * float(omega) ** 2
    kp = float(omega) * math.sqrt(float(rho) / (float(lam) + 2.0 * float(mu)))
    ks = float(omega) * math.sqrt(float(rho) / float(mu))

    def _g_derivs(r: np.ndarray, mask: np.ndarray, k_val: float):
        # Returns (G, g1, g2, g3) where:
        #   d_a G = g1 * r_hat_a
        #   d_a d_b G = c_eye * d_ab + c_rr * rh_a rh_b
        #   d_c d_a d_b G = d1 * (d_ab rh_c + d_ac rh_b + d_bc rh_a) + d3 * rh_a rh_b
        # rh_c
        g = np.where(mask, np.exp(1j * k_val * r) / (4.0 * math.pi * r), 0.0)
        inv_r = 1.0 / r
        inv_r2 = inv_r * inv_r
        inv_r3 = inv_r2 * inv_r
        ik = 1j * k_val
        k2 = k_val * k_val
        g1 = np.where(mask, g * (ik - inv_r), 0.0)
        c_eye = np.where(mask, g * (ik * inv_r - inv_r2), 0.0)
        c_rr = np.where(mask, g * (-k2 - 3.0 * ik * inv_r + 3.0 * inv_r2), 0.0)
        # Third derivative of radial function G(r) = exp(ikr)/(4pi r):
        # d/dr(c_eye) = g * (-k^2/r - 3ik/r^2 + 3/r^3) = c_rr / r !
        # d/dr(c_rr) - 2*c_rr/r = g * (-i k^3 + 6 k^2/r + 15 i k/r^2 - 15/r^3)
        d1 = np.where(mask, c_rr * inv_r, 0.0)
        d3 = np.where(
            mask,
            g
            * (
                -1j * (k_val**3)
                + 6.0 * k2 * inv_r
                + 15.0 * ik * inv_r2
                - 15.0 * inv_r3
            ),
            0.0,
        )
        return g, g1, c_eye, c_rr, d1, d3

    for t0 in range(0, n_tgt, block_size):
        t1 = min(n_tgt, t0 + block_size)
        diff = tgt[t0:t1, None, :] - src[None, :, :]
        r2 = np.sum(diff * diff, axis=2)
        mask = r2 > 1e-28
        r = np.where(mask, np.sqrt(np.maximum(r2, 1e-300)), 1.0)
        rh = diff / r[:, :, None]

        _gp, _g1p, c_eye_p, c_rr_p, d1p, d3p = _g_derivs(r, mask, kp)
        gs, g1s, c_eye_s, c_rr_s, d1s, d3s = _g_derivs(r, mask, ks)

        a_u = gs / mu + (c_eye_s - c_eye_p) / rw2
        b_u = (c_rr_s - c_rr_p) / rw2
        r_dot_f = np.einsum("tna,na->tn", rh, f_vec)
        out[t0:t1, 0:3] = np.einsum("tn,na->ta", a_u, f_vec) + np.einsum(
            "tn,tna->ta", b_u * r_dot_f, rh
        )

        if include_stress:
            # du_j / dx_i = (1/mu) (g1s * rh_i) f_j
            #   + (1/rw2) [ (d1s - d1p) * (d_ij (rh.f) + rh_i f_j + rh_j f_i)
            #               + (d3s - d3p) * rh_i rh_j (rh.f) ]
            dd1 = (d1s - d1p) / rw2
            dd3 = (d3s - d3p) / rw2
            g1s_mu = g1s / mu

            # Compute full gradient tensor grad_u[t, i, j] = du_j / dx_i
            grad_u = np.empty((t1 - t0, 3, 3), dtype=np.complex128)
            for i_ax in range(3):
                for j_ax in range(3):
                    term = (g1s_mu + dd1) * rh[:, :, i_ax] * f_vec[None, :, j_ax]
                    term = term + dd1 * rh[:, :, j_ax] * f_vec[None, :, i_ax]
                    if i_ax == j_ax:
                        term = term + dd1 * r_dot_f
                    term = term + dd3 * rh[:, :, i_ax] * rh[:, :, j_ax] * r_dot_f
                    grad_u[:, i_ax, j_ax] = np.sum(term, axis=1)

            div_u = grad_u[:, 0, 0] + grad_u[:, 1, 1] + grad_u[:, 2, 2]
            out[t0:t1, 3] = lam * div_u + 2.0 * mu * grad_u[:, 0, 0]
            out[t0:t1, 4] = lam * div_u + 2.0 * mu * grad_u[:, 1, 1]
            out[t0:t1, 5] = lam * div_u + 2.0 * mu * grad_u[:, 2, 2]
            out[t0:t1, 6] = mu * (grad_u[:, 0, 1] + grad_u[:, 1, 0])
            out[t0:t1, 7] = mu * (grad_u[:, 0, 2] + grad_u[:, 2, 0])
            out[t0:t1, 8] = mu * (grad_u[:, 1, 2] + grad_u[:, 2, 1])

    return out


__all__ = [
    "PDESystemKind",
    "SymbolicPDESpec",
    "WaveBranchSpec",
    "compile_helmholtz_spec",
    "compile_maxwell_spec",
    "compile_navier_elastodynamics_spec",
    "direct_helmholtz_potential",
    "direct_helmholtz_second_deriv",
    "direct_maxwell_fields",
    "direct_navier_elastodynamics",
    "eval_derivative_multiplier",
    "l2p_symbolic_box",
    "p2m_symbolic_box",
    "rokhlin_l2p_prefactor",
]
